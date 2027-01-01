"""Training loop for the MoE models.

Built for the two places this actually runs:
  * Kaggle -- 2x T4 (fp16, no bf16) or 1x P100, session killed at 9-12h,
    so there is a wall-clock budget and every checkpoint must be resumable.
  * A local / cloud box with 2 GPUs -- torchrun DDP, same code path.

Differences from gpt/trainer.py that matter at this scale: mixed precision,
gradient accumulation, LR schedule with warmup, memory-mapped data, DDP-aware
evaluation, MoE routing telemetry, and a time budget.
"""

import json
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import Config
from .data import TokenDataset
from .moe_layer import SparseMoE


def is_ddp() -> bool:
    return "RANK" in os.environ


def resolve_device() -> str:
    if is_ddp():
        return f"cuda:{os.environ['LOCAL_RANK']}"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _make_grad_scaler(enabled: bool):
    """torch.amp.GradScaler("cuda", ...) only exists from torch 2.4; the repo
    currently pins an older torch locally and Kaggle ships a newer one."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def resolve_dtype(requested: str) -> torch.dtype:
    """T4 / P100 (Kaggle's usual cards) have no bf16 support, so 'auto' must
    fall back to fp16 there rather than silently running fp32."""
    if requested == "float32":
        return torch.float32
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float16":
        return torch.float16
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class Trainer:
    def __init__(self, model, cfg: Config, sample_fn=None):
        self.cfg = cfg
        # Optional callable(model, iter) -> str, supplied by the entrypoint,
        # which is the only place that knows about the tokenizer.
        self.sample_fn = sample_fn
        self.tcfg = cfg.train
        self.start_iter = 0
        self.best_val_loss = float("inf")

        # ---- distributed setup ------------------------------------------
        self.ddp = is_ddp()
        if self.ddp:
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
            self.rank = dist.get_rank()
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.world_size = dist.get_world_size()
            self.device = resolve_device()
            torch.cuda.set_device(self.device)
        else:
            self.rank, self.local_rank, self.world_size = 0, 0, 1
            self.device = resolve_device()
        self.is_main = self.rank == 0

        torch.manual_seed(self.tcfg.seed + self.rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # ---- precision ----------------------------------------------------
        self.amp_dtype = resolve_dtype(self.tcfg.dtype)
        use_amp = self.device.startswith("cuda") and self.amp_dtype != torch.float32
        self.autocast = (torch.autocast("cuda", dtype=self.amp_dtype) if use_amp else nullcontext())
        # GradScaler is only needed for fp16; bf16 has fp32's exponent range.
        self.scaler = _make_grad_scaler(enabled=(self.amp_dtype == torch.float16))

        # ---- paths ----------------------------------------------------------
        self.out_dir = self.tcfg.out_dir
        self.model_path = os.path.join(self.out_dir, "model.safetensors")
        self.state_path = os.path.join(self.out_dir, "train_state.pt")
        if self.is_main:
            os.makedirs(self.out_dir, exist_ok=True)

        # ---- data --------------------------------------------------------------
        self.train_ds, self.val_ds = self._build_datasets()

        # ---- model ----------------------------------------------------------------
        if self.tcfg.resume and os.path.exists(self.model_path):
            self._load_weights(model)
        model = model.to(self.device)
        self.raw_model = model

        if self.tcfg.compile:
            model = torch.compile(model)
        if self.ddp:
            # In principle the router can send an expert nothing on a given step,
            # leaving its params without a grad, which DDP rejects unless told to
            # expect it. In practice a step carries enough tokens that every
            # expert is hit: measured over a 5400-step run at 122,880 tokens/step
            # with 8 experts, DDP reported "did not find any unused parameters"
            # on every rank, and the flag's extra autograd-graph traversal cost
            # 5-10% of step time for nothing.
            # Set this back to True if you cut tokens/step or raise num_experts
            # far enough that an expert can be starved; the symptom is a DDP
            # RuntimeError naming parameters that got no gradient.
            self.model = DDP(model, device_ids=[self.local_rank], find_unused_parameters=False)
        else:
            self.model = model

        # ---- optimiser ------------------------------------------------------------
        self.optimizer = self._build_optimizer()
        if self.tcfg.resume and os.path.exists(self.state_path):
            self._load_train_state()

        # ---- extras -----------------------------------------------------------------
        self._hf_api = None
        if self.tcfg.push_to_hub and self.is_main:
            from huggingface_hub import HfApi
            from huggingface_hub.utils import disable_progress_bars
            # Upload progress bars redraw with carriage returns thousands of
            # times per push. On Kaggle that floods the captured log and the
            # interleaved `iter`/`[eval]` prints get dropped -- a 3,795-iter
            # run looked like it died at iter 1,200. The bars carry nothing we
            # need; the training log does.
            disable_progress_bars()
            self._hf_api = HfApi(token=self.tcfg.hf_token)
            self._hf_api.create_repo(repo_id=self.tcfg.hf_repo_id,
                                     private=self.tcfg.hf_private, exist_ok=True)

        self.metrics = None
        if self.tcfg.metrics_port and self.is_main:
            import metrics as metrics_mod  # gpt/metrics.py, on sys.path via the launcher
            metrics_mod.start(self.tcfg.metrics_port)
            self.metrics = metrics_mod

        if self.is_main:
            self._write_config()

    # ---- setup helpers ---------------------------------------------------------
    def _build_datasets(self):
        """(train, val). A subclass overrides this to train on something other
        than a flat token stream -- SFTTrainer swaps in masked instruction
        examples here and inherits the rest of the loop unchanged.

        Whatever is returned must expose get_batch(batch_size, device,
        generator) -> (x, y) with y holding -100 wherever the position must
        not contribute to the loss.
        """
        return (TokenDataset(self.tcfg.data_dir, "train", self.tcfg.block_size),
                TokenDataset(self.tcfg.data_dir, "val", self.tcfg.block_size))

    def _build_optimizer(self):
        groups = self.raw_model.param_groups(self.tcfg.weight_decay)
        betas = (self.tcfg.beta1, self.tcfg.beta2)
        if self.tcfg.optimizer == "adamw8bit":
            # Halves optimiser-state memory (8 bytes/param -> 2), which is what
            # makes the 1B config fit a 16 GB T4 at all.
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(groups, lr=self.tcfg.lr, betas=betas)
        fused = self.device.startswith("cuda")
        return torch.optim.AdamW(groups, lr=self.tcfg.lr, betas=betas, fused=fused)

    def _write_config(self):
        with open(os.path.join(self.out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(self.cfg.to_dict(), f, indent=2)

    # ---- schedule --------------------------------------------------------------
    def lr_at(self, it: int) -> float:
        t = self.tcfg
        if it < t.warmup_iters:
            return t.lr * (it + 1) / max(t.warmup_iters, 1)
        if t.lr_schedule == "constant":
            return t.lr
        progress = (it - t.warmup_iters) / max(t.max_iters - t.warmup_iters, 1)
        progress = min(max(progress, 0.0), 1.0)
        return t.min_lr + 0.5 * (t.lr - t.min_lr) * (1 + math.cos(math.pi * progress))

    # ---- checkpointing -----------------------------------------------------------
    def _load_weights(self, model):
        state = load_file(self.model_path, device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if self.is_main and (missing or unexpected):
            print(f"load_state_dict: {len(missing)} missing, {len(unexpected)} unexpected keys")

    def _load_train_state(self):
        state = torch.load(self.state_path, map_location=self.device, weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])
        self.start_iter = state.get("iter", 0) + 1
        self.best_val_loss = state.get("best_val_loss", float("inf"))
        if self.is_main:
            print(f"resumed at iter {self.start_iter} (best val {self.best_val_loss:.4f})")

    def save_checkpoint(self, iter_num, val_loss, tag="last"):
        if not self.is_main:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        state_dict = {k: v.detach().contiguous().cpu() for k, v in self.raw_model.state_dict().items()}
        save_file(state_dict, self.model_path,
                  metadata={"iter": str(iter_num), "val_loss": f"{val_loss:.6f}"})
        torch.save({
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else None,
            "iter": iter_num,
            "best_val_loss": self.best_val_loss,
        }, self.state_path)

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            save_file(state_dict, os.path.join(self.out_dir, "model_best.safetensors"),
                      metadata={"iter": str(iter_num), "val_loss": f"{val_loss:.6f}"})

        if self.tcfg.push_to_hub and self._hf_api and iter_num % self.tcfg.push_interval == 0:
            self.push_to_hub(iter_num, val_loss)

    def push_to_hub(self, iter_num, val_loss):
        # model_best.safetensors belongs here as much as model.safetensors.
        # Leaving it out published the FINAL step of every run, which after a
        # few epochs is the most overfit point in it -- a 15-epoch SFT run
        # peaked at val 2.52 around iter 1,700 and shipped iter 3,794 instead.
        # The best checkpoint then existed only on the training box and died
        # with the session.
        names = ["model.safetensors", "model_best.safetensors", "config.json"]
        if self.tcfg.push_state:
            names.append("train_state.pt")
        for name in names:
            path = os.path.join(self.out_dir, name)
            if os.path.exists(path):
                self._hf_api.upload_file(
                    path_or_fileobj=path, path_in_repo=name,
                    repo_id=self.tcfg.hf_repo_id,
                    commit_message=f"iter {iter_num}, val loss {val_loss:.4f}",
                )

    # ---- evaluation ----------------------------------------------------------------
    @torch.no_grad()
    def estimate_loss(self):
        self.model.eval()
        out = {}
        for split, ds in (("train", self.train_ds), ("val", self.val_ds)):
            losses = torch.zeros(self.tcfg.eval_iters, device=self.device)
            for k in range(self.tcfg.eval_iters):
                xb, yb = ds.get_batch(self.tcfg.batch_size, self.device)
                with self.autocast:
                    _, loss = self.raw_model(xb, yb)
                losses[k] = loss.detach()
            mean = losses.mean()
            if self.ddp:
                # Average across ranks so every process agrees on the number it
                # checkpoints against -- otherwise "best" differs per rank.
                dist.all_reduce(mean, op=dist.ReduceOp.AVG)
            out[split] = mean.item()
        self.model.train()
        return out

    def expert_load(self):
        """Per-expert token share, averaged over MoE layers. ~1/num_experts
        everywhere means routing is healthy; a spike means collapse."""
        loads = [b.ffn.last_load for b in self.raw_model.blocks
                 if isinstance(b.ffn, SparseMoE) and b.ffn.last_load is not None]
        if not loads:
            return None
        return torch.stack(loads).mean(dim=0)

    # ---- the loop ---------------------------------------------------------------------
    def train(self):
        t = self.tcfg
        self.model.train()
        start = time.time()
        last_log = start
        tokens_per_step = (t.batch_size * t.block_size * t.grad_accum_steps * self.world_size)
        stop_reason = "max_iters"

        if self.is_main:
            print(f"tokens/step {tokens_per_step:,} | world {self.world_size} | "
                  f"amp {self.amp_dtype} | device {self.device}")

        for it in range(self.start_iter, t.max_iters):
            lr = self.lr_at(it)
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            # ---- evaluate / checkpoint -------------------------------------
            if it % t.eval_interval == 0 or it == t.max_iters - 1:
                losses = self.estimate_loss()
                if self.is_main:
                    load = self.expert_load()
                    load_str = ""
                    if load is not None:
                        # Each token activates top_k of num_experts, so a
                        # balanced router gives every expert top_k/num_experts --
                        # not 1/num_experts, which understated the target by a
                        # factor of top_k and made healthy routing look broken.
                        ideal = self.cfg.model.top_k / len(load)
                        load_str = (f" | expert load min {load.min():.3f} "
                                    f"max {load.max():.3f} (ideal {ideal:.3f})")
                    print(f"[eval] iter {it}: train {losses['train']:.4f} "
                          f"val {losses['val']:.4f} | lr {lr:.2e} | "
                          f"{(time.time() - start) / 60:.1f}min{load_str}")
                    if self.metrics:
                        self.metrics.step.set(it)
                        self.metrics.loss_train.set(losses["train"])
                        self.metrics.loss_val.set(losses["val"])
                    self.save_checkpoint(it, losses["val"])
            elif it > self.start_iter and it % t.save_interval == 0:
                self.save_checkpoint(it, self.best_val_loss)

            # ---- one optimiser step over grad_accum_steps micro-batches ------
            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for micro in range(t.grad_accum_steps):
                xb, yb = self.train_ds.get_batch(t.batch_size, self.device)
                if self.ddp:
                    # Only sync gradients on the final micro-batch; the earlier
                    # ones just accumulate locally. Saves (accum-1) all-reduces.
                    self.model.require_backward_grad_sync = (micro == t.grad_accum_steps - 1)
                with self.autocast:
                    _, loss = self.model(xb, yb)
                    loss = loss / t.grad_accum_steps
                self.scaler.scale(loss).backward()
                accum_loss += loss.item()

            if t.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # ---- logging ------------------------------------------------------
            if self.is_main and it % t.log_interval == 0:
                now = time.time()
                dt = (now - last_log) / max(t.log_interval, 1)
                last_log = now
                aux = float(self.raw_model.last_aux_loss)
                print(f"iter {it:>6} | loss {accum_loss:.4f} (aux {aux:.4f}) | "
                      f"lr {lr:.2e} | {dt * 1000:.0f}ms/step | "
                      f"{tokens_per_step / max(dt, 1e-6):,.0f} tok/s")
                if self.metrics:
                    self.metrics.step_seconds.set(dt)
                    self.metrics.tokens_per_sec.set(tokens_per_step / max(dt, 1e-6))

            # ---- periodic sample -------------------------------------------------
            if (self.is_main and self.sample_fn and t.sample_interval
                    and it > 0 and it % t.sample_interval == 0):
                try:
                    print(f"--- sample @ iter {it} ---\n{self.sample_fn(self.raw_model, it)}\n---")
                except Exception as exc:
                    # A bad prompt or a missing tokenizer must not kill a
                    # multi-hour run.
                    print(f"sampling failed at iter {it}: {exc}")
                self.model.train()

            # ---- wall-clock budget ------------------------------------------------
            if t.max_hours > 0 and (time.time() - start) > t.max_hours * 3600:
                if self.is_main:
                    print(f"time budget of {t.max_hours}h reached at iter {it} -- checkpointing")
                    self.save_checkpoint(it, self.best_val_loss)
                stop_reason = "time_budget"
                break

        if self.is_main:
            print(f"finished ({stop_reason}) after {(time.time() - start) / 60:.1f} min; "
                  f"best val loss {self.best_val_loss:.4f}")
            if self.tcfg.push_to_hub and self._hf_api:
                self.push_to_hub(t.max_iters, self.best_val_loss)
        if self.ddp:
            dist.barrier()
            dist.destroy_process_group()
        return self.raw_model
