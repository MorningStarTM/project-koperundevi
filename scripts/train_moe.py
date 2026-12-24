r"""Train a Koperundevi MoE model. Single entrypoint, runs anywhere.

    # Kaggle, 2x T4
    !torchrun --nproc_per_node=2 scripts/train_moe.py \
        --data /kaggle/input/tamil-literature/data_tamil.txt \
        --tokenizer /kaggle/input/tamil-tokenizer/tokenizer_16k.json \
        --model-size 0.5b --max-iters 20000 --max-hours 11 \
        --run-name moe_0p5b_v1 --out /kaggle/working/runs/moe_0p5b_v1 \
        --hf-repo ErnestBeckham/koperundevi-moe

    # Kaggle, 1x P100 (or any single GPU) -- same command, no torchrun
    !python scripts/train_moe.py --data ... --model-size 0.5b ...

    # local
    python scripts/train_moe.py --data data/data_tamil.txt \
        --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
        --model-size 0.5b --out checkpoints/moe

--data takes raw .txt file(s) or an already-prepared token directory; raw text
is tokenized once into <out>/tokens and reused on every later run.

Architecture comes from configs/model/*.yaml and optimisation defaults from
configs/train/*.yaml; the flags below override either, and --set reaches any
field those files expose.
"""

import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
# gpt/ holds bpe.py and metrics.py, which this script reuses rather than forks.
sys.path.insert(0, os.path.join(REPO, "gpt"))

from moe.config import load_config            # noqa: E402
from moe.model import MoETransformer          # noqa: E402
from moe.trainer import Trainer, resolve_device  # noqa: E402

MODEL_CONFIGS = {
    "0.5b": "configs/model/moe_0p5b.yaml",
    "1b": "configs/model/moe_1b.yaml",
    "debug": "configs/model/moe_debug.yaml",
}


def force_utf8_stdout():
    """Windows consoles default to cp1252, which cannot print Tamil -- a
    generated sample would otherwise raise UnicodeEncodeError mid-run."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # ---- what to train ---------------------------------------------------
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--model-size", choices=sorted(MODEL_CONFIGS), default="0.5b",
                      help="shorthand for a configs/model/*.yaml (default: 0.5b)")
    size.add_argument("--model-config", help="path to a model YAML, instead of --model-size")
    ap.add_argument("--train-config", default=None,
                    help="path to a train YAML (default: auto by GPU count)")

    # ---- data ---------------------------------------------------------------
    ap.add_argument("--data", nargs="+", required=True,
                    help="raw .txt file(s), or a directory holding train.bin/val.bin/meta.json")
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer JSON from gpt/train_tokenizer.py. Required "
                         "only when --data is raw text that still needs "
                         "encoding; with a prepared token dir it is optional "
                         "and used solely to decode periodic samples.")
    ap.add_argument("--val-fraction", type=float, default=0.005)
    ap.add_argument("--retokenize", action="store_true", help="rebuild token .bin files even if present")

    # ---- output ----------------------------------------------------------------
    ap.add_argument("--out", required=True, help="run directory for checkpoints, config and tokens")
    ap.add_argument("--run-name", default=None, help="label written to <out>/run_name.txt and shown in the log")

    # ---- schedule / batch ---------------------------------------------------------
    ap.add_argument("--max-iters", type=int, default=None, help="optimiser steps")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop and checkpoint after this long (Kaggle kills a session at 9-12h)")
    ap.add_argument("--batch-size", type=int, default=None, help="micro-batch PER GPU")
    ap.add_argument("--grad-accum", type=int, default=None, dest="grad_accum_steps")
    ap.add_argument("--block-size", type=int, default=None, help="context length")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup-iters", type=int, default=None)

    # ---- precision / memory -----------------------------------------------------------
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default=None)
    ap.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default=None,
                    help="adamw8bit needs bitsandbytes; halves optimiser memory")
    ap.add_argument("--grad-checkpoint", action="store_true", default=None,
                    help="recompute activations in backward (~30%% slower, much less memory)")
    ap.add_argument("--compile", action="store_true", default=None, dest="compile_model")

    # ---- eval / logging -------------------------------------------------------------------
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--eval-iters", type=int, default=None)
    ap.add_argument("--log-interval", type=int, default=None)
    ap.add_argument("--sample-interval", type=int, default=None,
                    help=">0: print a generated sample every N steps")
    ap.add_argument("--sample-prompt", default=None)
    ap.add_argument("--save-interval", type=int, default=None)

    # ---- resume -----------------------------------------------------------------------------
    ap.add_argument("--no-resume", dest="resume", action="store_false", default=True,
                    help="ignore any checkpoint in --out and start from step 0")
    ap.add_argument("--resume-from-hub", action="store_true",
                    help="download the last checkpoint from --hf-repo into --out first; "
                         "this is how a run spans several Kaggle sessions")

    # ---- Hugging Face Hub ----------------------------------------------------------------------
    ap.add_argument("--hf-repo", default=None, dest="hf_repo_id",
                    help="push checkpoints here; omit to keep the run local")
    ap.add_argument("--hf-token", default=None, help="falls back to HF_TOKEN / Kaggle secret")
    ap.add_argument("--hf-public", dest="hf_private", action="store_false", default=True)
    ap.add_argument("--push-interval", type=int, default=None)
    ap.add_argument("--no-push-state", dest="push_state", action="store_false", default=True,
                    help="do not upload optimiser state (smaller pushes, but a cross-session "
                         "resume then restarts Adam's moments)")

    # ---- escape hatch -------------------------------------------------------------------------------
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="section.key=value",
                    help="override any config field directly, e.g. --set model.n_layer=8")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the model, print the budget, do not train")
    return ap.parse_args()


# ---- distributed helpers ------------------------------------------------------
def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main() -> bool:
    return rank() == 0


def log(msg):
    if is_main():
        print(msg, flush=True)


# ---- data preparation ---------------------------------------------------------------
def resolve_tokens(args):
    """Return the directory holding train.bin/val.bin/meta.json, tokenizing the
    raw text first if needed. Only rank 0 tokenizes; the others wait for it."""
    if len(args.data) == 1 and os.path.isdir(args.data[0]):
        token_dir = args.data[0]
        if not os.path.exists(os.path.join(token_dir, "meta.json")):
            raise SystemExit(f"--data {token_dir} is a directory but has no meta.json")
        log(f"data: using prepared tokens at {token_dir}")
        return token_dir

    for path in args.data:
        if not os.path.exists(path):
            raise SystemExit(f"--data {path} does not exist")

    token_dir = os.path.join(args.out, "tokens")
    meta = os.path.join(token_dir, "meta.json")

    if os.path.exists(meta) and not args.retokenize:
        log(f"data: reusing tokens at {token_dir}")
        return token_dir

    if not args.tokenizer:
        raise SystemExit(
            "--data is raw text, so --tokenizer is required to encode it. "
            "(It is optional only when --data is a directory of prepared "
            "tokens containing meta.json.)")

    if is_main():
        from moe.prepare_data import main as prepare_main
        argv = sys.argv
        sys.argv = ["prepare_data",
                    "--input", *args.data,
                    "--tokenizer", args.tokenizer,
                    "--out-dir", token_dir,
                    "--val-fraction", str(args.val_fraction)]
        try:
            prepare_main()
        finally:
            sys.argv = argv
    else:
        # The process group is not up yet (Trainer creates it), so the ranks
        # sync on the artefact itself rather than on a barrier.
        deadline = time.time() + 6 * 3600
        while not os.path.exists(meta):
            if time.time() > deadline:
                raise SystemExit(f"rank {rank()}: timed out waiting for {meta}")
            time.sleep(10)
        time.sleep(5)   # let rank 0 finish flushing the .bin files

    return token_dir


def fetch_hub_checkpoint(args, token):
    """Pull the previous session's checkpoint so a Kaggle run continues instead
    of restarting from step 0."""
    if not (args.resume_from_hub and args.hf_repo_id and is_main()):
        return
    import shutil

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    os.makedirs(args.out, exist_ok=True)
    for name in ("model.safetensors", "train_state.pt", "config.json"):
        try:
            src = hf_hub_download(repo_id=args.hf_repo_id, filename=name, token=token)
            shutil.copy(src, os.path.join(args.out, name))
            print(f"resume: pulled {name} from {args.hf_repo_id}", flush=True)
        except (EntryNotFoundError, RepositoryNotFoundError) as exc:
            print(f"resume: no {name} on the Hub ({type(exc).__name__}); "
                  f"starting fresh", flush=True)
            break


def resolve_hf_token(args):
    if args.hf_token:
        return args.hf_token
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:                                    # Kaggle Add-ons -> Secrets -> HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
        os.environ["HF_TOKEN"] = token
        return token
    except Exception:
        return None                         # huggingface-cli login cache, or no push


# ---- config assembly ------------------------------------------------------------------------
def pick_train_config(args):
    if args.train_config:
        return args.train_config
    n_gpu = torch.cuda.device_count()
    if n_gpu >= 2:
        return "configs/train/kaggle_t4x2.yaml"
    if n_gpu == 1:
        return "configs/train/kaggle_p100.yaml"
    return "configs/train/debug.yaml"


def build_config(args, token_dir, token):
    model_cfg = args.model_config or MODEL_CONFIGS[args.model_size]
    train_cfg = pick_train_config(args)
    cfg = load_config(os.path.join(REPO, model_cfg) if not os.path.isabs(model_cfg) else model_cfg,
                      os.path.join(REPO, train_cfg) if not os.path.isabs(train_cfg) else train_cfg,
                      args.overrides)

    # Paths always come from the CLI -- the YAMLs' paths are only defaults.
    cfg.train.data_dir = token_dir
    cfg.train.tokenizer = args.tokenizer
    cfg.train.out_dir = args.out
    cfg.train.resume = args.resume

    flag_to_field = {
        "max_iters": "max_iters", "max_hours": "max_hours", "batch_size": "batch_size",
        "grad_accum_steps": "grad_accum_steps", "lr": "lr", "min_lr": "min_lr",
        "warmup_iters": "warmup_iters", "dtype": "dtype", "optimizer": "optimizer",
        "eval_interval": "eval_interval", "eval_iters": "eval_iters",
        "log_interval": "log_interval", "sample_interval": "sample_interval",
        "sample_prompt": "sample_prompt", "save_interval": "save_interval",
        "push_interval": "push_interval",
    }
    for flag, field in flag_to_field.items():
        value = getattr(args, flag)
        if value is not None:
            setattr(cfg.train, field, value)

    if args.compile_model is not None:
        cfg.train.compile = args.compile_model
    if args.grad_checkpoint is not None:
        cfg.model.grad_checkpoint = args.grad_checkpoint
    if args.block_size is not None:
        cfg.model.block_size = args.block_size
        cfg.train.block_size = args.block_size

    if args.hf_repo_id:
        cfg.train.push_to_hub = True
        cfg.train.hf_repo_id = args.hf_repo_id
        cfg.train.hf_token = token
        cfg.train.hf_private = args.hf_private
        cfg.train.push_state = args.push_state
    else:
        cfg.train.push_to_hub = False

    # The tokenizer that produced the data decides vocab_size; a mismatch here
    # is a silent accuracy bug, so read it rather than trust the YAML.
    with open(os.path.join(token_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta["vocab_size"] != cfg.model.vocab_size:
        log(f"vocab_size {cfg.model.vocab_size} (yaml) -> {meta['vocab_size']} (from data)")
        cfg.model.vocab_size = meta["vocab_size"]

    cfg.model.__post_init__()
    return cfg, model_cfg, train_cfg


def build_sampler(cfg):
    """callable(model, iter) -> decoded text, or None. A sample is nice to
    have; a missing tokenizer must not block training."""
    if not cfg.train.sample_interval or not os.path.exists(cfg.train.tokenizer):
        return None
    from bpe import BPETokenizer
    tok = BPETokenizer()
    tok.load(cfg.train.tokenizer)
    prompt_ids = tok.encode(cfg.train.sample_prompt) or [0]

    def sample(model, _iter):
        device = next(model.parameters()).device
        was_training = model.training
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=100, temperature=0.8, top_k=50)
        if was_training:
            model.train()
        return tok.decode(out[0].tolist())

    return sample


def main():
    force_utf8_stdout()
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    token = resolve_hf_token(args)
    if args.hf_repo_id and not token:
        log(f"warning: --hf-repo {args.hf_repo_id} given but no HF token found "
            f"(--hf-token / HF_TOKEN / Kaggle secret); pushes will fail")

    fetch_hub_checkpoint(args, token)
    token_dir = resolve_tokens(args)
    cfg, model_cfg, train_cfg = build_config(args, token_dir, token)

    model = MoETransformer(cfg.model)

    log(f"run:    {args.run_name or os.path.basename(os.path.normpath(args.out))}")
    log(f"config: {model_cfg} + {train_cfg}")
    log(f"device: {resolve_device()} | world size {world_size()}")
    log(f"model:  {model.param_report()}")

    if args.dry_run:
        x = torch.randint(0, cfg.model.vocab_size, (2, min(64, cfg.model.block_size)))
        logits, loss = model(x, x)
        log(f"dry run ok -- logits {tuple(logits.shape)}, loss {loss.item():.4f}, "
            f"aux {float(model.last_aux_loss):.4f}")
        return

    if is_main() and args.run_name:
        with open(os.path.join(args.out, "run_name.txt"), "w", encoding="utf-8") as f:
            f.write(args.run_name + "\n")

    trainer = Trainer(model, cfg, sample_fn=build_sampler(cfg) if is_main() else None)
    trained = trainer.train()

    if trainer.is_main:
        sampler = build_sampler(cfg)
        if sampler:
            try:
                print(f"--- final sample ---\n{sampler(trained, cfg.train.max_iters)}", flush=True)
            except Exception as exc:
                print(f"final sampling failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
