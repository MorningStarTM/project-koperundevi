r"""Instruction-tune a pretrained Koperundevi MoE checkpoint.

    # Kaggle, 2x T4, starting from the pretrained model on the Hub
    !torchrun --nproc_per_node=2 scripts/sft_moe.py \
        --sft-data /kaggle/input/tamil-sft/instructions.jsonl \
        --tokenizer /kaggle/working/tokenizer_16k.json \
        --init-from ErnestBeckham/koperundevi-moe-0p1b \
        --model-config configs/model/moe_0p1b.yaml \
        --train-config configs/train/sft_t4x2.yaml \
        --out /kaggle/working/runs/sft_v1 \
        --hf-repo ErnestBeckham/koperundevi-moe-0p1b-sft

    # local, from a directory
    python scripts/sft_moe.py --sft-data data/sft/tamil_instruct.jsonl \
        --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
        --init-from checkpoints/moe --out checkpoints/moe-sft

--init-from takes either a local run directory (holding model.safetensors)
or a Hugging Face repo id, which is downloaded. It is required: fine-tuning
a randomly initialised model is not fine-tuning, and silently doing it would
waste a session before the loss curve made it obvious.

Data is JSONL, one {"prompt": ..., "response": ...} per line. Use
--prompt-key / --response-key for other spellings (instruction/output etc.).
"""

import argparse
import json
import os
import shutil
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "gpt"))

from moe.config import load_config               # noqa: E402
from moe.model import MoETransformer             # noqa: E402
from moe.sft_data import EOS_ID                  # noqa: E402
from moe.sft_trainer import SFTTrainer           # noqa: E402
from moe.trainer import resolve_device           # noqa: E402

DEFAULT_MODEL_CONFIG = "configs/model/moe_0p1b.yaml"
DEFAULT_TRAIN_CONFIG = "configs/train/sft_t4x2.yaml"


def force_utf8_stdout():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def rank():
    return int(os.environ.get("RANK", "0"))


def world_size():
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main():
    return rank() == 0


def log(msg):
    if is_main():
        print(msg, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # ---- data ------------------------------------------------------------
    ap.add_argument("--sft-data", required=True, nargs="+",
                    help="JSONL file(s) of {prompt, response} objects")
    ap.add_argument("--sft-val-data", nargs="+", default=None,
                    help="held-out JSONL; omit to split --sft-data")
    ap.add_argument("--val-fraction", type=float, default=None,
                    help="fraction of --sft-data held out (default 0.02)")
    ap.add_argument("--tokenizer", required=True,
                    help="the SAME tokenizer the base model was pretrained with")
    ap.add_argument("--prompt-key", default=None)
    ap.add_argument("--response-key", default=None)
    ap.add_argument("--context-key", default=None,
                    help="optional JSON key appended to the prompt")
    ap.add_argument("--max-examples", type=int, default=None,
                    help="cap example count; useful for a smoke test")
    ap.add_argument("--no-mask-prompt", dest="mask_prompt", action="store_false",
                    default=None,
                    help="also train on prompt tokens (default: response only)")

    # ---- where to start from ------------------------------------------------
    ap.add_argument("--init-from", required=True,
                    help="local dir with model.safetensors, or an HF repo id")
    ap.add_argument("--init-weights", default="model_best.safetensors",
                    help="which file inside --init-from (default model_best.safetensors)")

    # ---- model / schedule ------------------------------------------------------
    ap.add_argument("--model-config", default=None,
                    help=f"architecture YAML (default: taken from --init-from, "
                         f"else {DEFAULT_MODEL_CONFIG})")
    ap.add_argument("--train-config", default=None,
                    help=f"optimisation YAML (default {DEFAULT_TRAIN_CONFIG})")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    # Mutually exclusive on purpose: --epochs computes max_iters from the
    # example count, so accepting both means one silently wins and a run
    # meant to be 10 steps long quietly becomes 4,000.
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--epochs", type=float, default=None,
                        help="set max_iters from the data size (recommended)")
    budget.add_argument("--max-iters", type=int, default=None,
                        help="fix the step count directly")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None, dest="grad_accum_steps")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup-iters", type=int, default=None)
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"],
                    default=None)

    # ---- eval / logging ---------------------------------------------------------
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--eval-iters", type=int, default=None)
    ap.add_argument("--log-interval", type=int, default=None)
    ap.add_argument("--save-interval", type=int, default=None)
    ap.add_argument("--sample-interval", type=int, default=None)
    ap.add_argument("--sample-prompt", default=None)

    # ---- hub ----------------------------------------------------------------------
    ap.add_argument("--hf-repo", default=None, dest="hf_repo_id")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--hf-public", dest="hf_private", action="store_false", default=True)
    ap.add_argument("--push-interval", type=int, default=None)
    ap.add_argument("--no-resume", dest="resume", action="store_false", default=True)

    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="section.key=value")
    ap.add_argument("--dry-run", action="store_true",
                    help="load data and model, print the budget, do not train")
    return ap.parse_args()


def resolve_hf_token(args):
    if args.hf_token:
        return args.hf_token
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
        os.environ["HF_TOKEN"] = token
        return token
    except Exception:
        return None


def fetch_base_checkpoint(args, token):
    """Return a local directory holding the base model's weights + config.json.

    Accepts a local path or an HF repo id. Only rank 0 downloads; the others
    wait on the file, the same pattern resolve_tokens() uses in the
    pretraining launcher, because the process group does not exist yet.
    """
    if os.path.isdir(args.init_from):
        return args.init_from

    local = os.path.join(args.out, "base")
    weights = os.path.join(local, args.init_weights)

    if is_main():
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

        os.makedirs(local, exist_ok=True)
        wanted = [args.init_weights, "config.json"]
        for name in wanted:
            try:
                src = hf_hub_download(repo_id=args.init_from, filename=name, token=token)
                shutil.copy(src, os.path.join(local, name))
                print(f"init: pulled {name} from {args.init_from}", flush=True)
            except (EntryNotFoundError, RepositoryNotFoundError) as exc:
                if name == args.init_weights:
                    raise SystemExit(
                        f"init: {args.init_from} has no {name} "
                        f"({type(exc).__name__}). Pass --init-weights with the "
                        f"filename that is actually there.")
                print(f"init: no {name} on the Hub; using --model-config instead",
                      flush=True)
    else:
        import time
        deadline = time.time() + 3600
        while not os.path.exists(weights):
            if time.time() > deadline:
                raise SystemExit(f"rank {rank()}: timed out waiting for {weights}")
            time.sleep(5)
        time.sleep(2)

    return local


def pick_model_config(args, base_dir):
    """Prefer the architecture the base checkpoint was actually trained with.

    A fine-tune whose n_layer or n_embed disagrees with its base checkpoint
    loads almost nothing (load_state_dict is called with strict=False, so it
    fails quietly) and trains from near-scratch while looking fine. Reading
    config.json out of the checkpoint removes the chance to get this wrong.
    """
    if args.model_config:
        return args.model_config, None
    cfg_path = os.path.join(base_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            return None, json.load(f)["model"]
    return DEFAULT_MODEL_CONFIG, None


def build_config(args, base_dir, token):
    model_cfg_path, model_raw = pick_model_config(args, base_dir)
    train_cfg = args.train_config or DEFAULT_TRAIN_CONFIG

    def abspath(p):
        return p if os.path.isabs(p) else os.path.join(REPO, p)

    # load_config needs a model YAML; when the architecture came from the
    # checkpoint's config.json we feed it the default and overwrite after.
    cfg = load_config(abspath(model_cfg_path or DEFAULT_MODEL_CONFIG),
                      abspath(train_cfg), args.overrides)

    if model_raw is not None:
        from moe.config import ModelArgs, _build
        cfg.model = _build(ModelArgs, model_raw, "config.json from --init-from")

    cfg.train.out_dir = args.out
    cfg.train.tokenizer = args.tokenizer
    cfg.train.resume = args.resume
    cfg.train.sft_data = ",".join(args.sft_data)
    cfg.train.sft_init_from = args.init_from
    if args.sft_val_data:
        cfg.train.sft_val_data = ",".join(args.sft_val_data)

    simple = {
        "val_fraction": "sft_val_fraction", "prompt_key": "sft_prompt_key",
        "response_key": "sft_response_key", "context_key": "sft_context_key",
        "max_examples": "sft_max_examples", "mask_prompt": "sft_mask_prompt",
        "max_iters": "max_iters", "max_hours": "max_hours",
        "batch_size": "batch_size", "grad_accum_steps": "grad_accum_steps",
        "lr": "lr", "min_lr": "min_lr", "warmup_iters": "warmup_iters",
        "dtype": "dtype", "eval_interval": "eval_interval",
        "eval_iters": "eval_iters", "log_interval": "log_interval",
        "save_interval": "save_interval", "sample_interval": "sample_interval",
        "sample_prompt": "sample_prompt", "push_interval": "push_interval",
    }
    for flag, field in simple.items():
        value = getattr(args, flag, None)
        if value is not None:
            setattr(cfg.train, field, value)

    if args.hf_repo_id:
        cfg.train.push_to_hub = True
        cfg.train.hf_repo_id = args.hf_repo_id
        cfg.train.hf_token = token
        cfg.train.hf_private = args.hf_private
    else:
        cfg.train.push_to_hub = False

    cfg.model.__post_init__()
    if cfg.train.block_size != cfg.model.block_size:
        cfg.train.block_size = cfg.model.block_size
    return cfg


def load_base_weights(model, base_dir, filename):
    from safetensors.torch import load_file

    path = os.path.join(base_dir, filename)
    if not os.path.exists(path):
        # Fall back to the other conventional name before giving up.
        alt = "model.safetensors" if filename != "model.safetensors" else "model_best.safetensors"
        if os.path.exists(os.path.join(base_dir, alt)):
            path = os.path.join(base_dir, alt)
        else:
            raise SystemExit(f"init: no weights at {path}")

    state = load_file(path, device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)

    loaded = len(state) - len(unexpected)
    total = len(list(model.state_dict()))
    if loaded == 0:
        raise SystemExit(
            f"init: {path} matched none of the model's parameters. The "
            f"architecture in --model-config almost certainly disagrees with "
            f"the checkpoint.")
    if missing or unexpected:
        log(f"init: {loaded}/{total} tensors loaded "
            f"({len(missing)} missing, {len(unexpected)} unexpected)")
        # tie_embeddings shares one tensor between tok_emb and lm_head, so a
        # tied checkpoint legitimately reports lm_head as missing.
        if len(missing) > 0.1 * total:
            log("init: WARNING -- more than 10% of tensors did not load. "
                "Check --model-config against the base checkpoint.")
    else:
        log(f"init: all {total} tensors loaded from {os.path.basename(path)}")
    return model


def set_iters_from_epochs(cfg, n_examples, epochs):
    per_step = cfg.train.batch_size * cfg.train.grad_accum_steps * world_size()
    steps_per_epoch = max(1, n_examples // per_step)
    cfg.train.max_iters = max(1, int(steps_per_epoch * epochs))
    log(f"epochs {epochs} x {steps_per_epoch:,} steps/epoch "
        f"-> max_iters {cfg.train.max_iters:,}")


def build_sampler(cfg):
    """Sample with the SFT prompt template applied, so what is printed is what
    the model will actually be asked at inference. Sampling a bare prompt
    would show the model out of the format it is being trained into and make a
    healthy run look broken."""
    if not cfg.train.sample_interval or not os.path.exists(cfg.train.tokenizer):
        return None
    from bpe import BPETokenizer

    tok = BPETokenizer()
    tok.load(cfg.train.tokenizer)
    prompt = cfg.train.sample_prompt or "தமிழ் இலக்கியம் பற்றி சுருக்கமாக கூறு."
    text = cfg.train.sft_prompt_template.format(prompt=prompt, response="")
    prompt_ids = tok.encode(text) or [EOS_ID]

    def sample(model, _iter):
        device = next(model.parameters()).device
        was_training = model.training
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=120, temperature=0.8,
                             top_k=50, eos_id=EOS_ID)
        if was_training:
            model.train()
        # Strip the NUL used as EOS so the console shows clean text.
        return tok.decode(out[0].tolist()).replace("\x00", "")

    return sample


def main():
    force_utf8_stdout()
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    if not os.path.exists(args.tokenizer):
        raise SystemExit(f"--tokenizer {args.tokenizer} does not exist")

    token = resolve_hf_token(args)
    base_dir = fetch_base_checkpoint(args, token)
    cfg = build_config(args, base_dir, token)

    model = MoETransformer(cfg.model)
    load_base_weights(model, base_dir, args.init_weights)

    log(f"run:    {args.run_name or os.path.basename(os.path.normpath(args.out))}")
    log(f"base:   {args.init_from} ({args.init_weights})")
    log(f"device: {resolve_device()} | world size {world_size()}")
    log(f"model:  {model.param_report()}")

    if args.epochs is not None:
        # Needs the example count, which means tokenizing first. The dataset
        # is cached, so SFTTrainer's own load a moment later is free.
        from moe.sft_data import load_sft_data
        train_ds, _ = load_sft_data(cfg.train, cfg.train.tokenizer,
                                    cache_dir=os.path.join(args.out, "sft_cache"),
                                    verbose=is_main())
        set_iters_from_epochs(cfg, len(train_ds), args.epochs)

    if args.dry_run:
        from moe.sft_data import load_sft_data
        train_ds, val_ds = load_sft_data(cfg.train, cfg.train.tokenizer,
                                         cache_dir=os.path.join(args.out, "sft_cache"),
                                         verbose=True)
        x, y = train_ds.get_batch(2, "cpu")
        logits, loss = model(x, y)
        n_sup = int((y != -100).sum())
        log(f"dry run ok -- x {tuple(x.shape)} y {tuple(y.shape)} | "
            f"{n_sup}/{y.numel()} supervised positions | loss {loss.item():.4f}")
        return

    if is_main() and args.run_name:
        with open(os.path.join(args.out, "run_name.txt"), "w", encoding="utf-8") as f:
            f.write(args.run_name + "\n")

    trainer = SFTTrainer(model, cfg,
                         sample_fn=build_sampler(cfg) if is_main() else None)
    trained = trainer.train()

    if trainer.is_main:
        sampler = build_sampler(cfg)
        if sampler:
            try:
                print(f"--- final sample ---\n{sampler(trained, cfg.train.max_iters)}",
                      flush=True)
            except Exception as exc:
                print(f"final sampling failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
