"""Sample from a trained MoE checkpoint.

    python -m moe.generate --checkpoint checkpoints/moe \
        --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
        --prompt "தமிழ் இலக்கியம்" --max-new-tokens 200
"""

import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpt"))

from .config import ModelArgs, _build  # noqa: E402
from .model import MoETransformer      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="dir holding model.safetensors + config.json")
    ap.add_argument("--weights", default="model.safetensors", help="or model_best.safetensors")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(os.path.join(args.checkpoint, "config.json"), "r", encoding="utf-8") as f:
        margs = _build(ModelArgs, json.load(f)["model"], "config.json")

    model = MoETransformer(margs)
    state = load_file(os.path.join(args.checkpoint, args.weights), device="cpu")
    model.load_state_dict(state, strict=False)
    model = model.to(args.device).eval()
    print(f"loaded: {model.param_report()}")

    from bpe import BPETokenizer
    tok = BPETokenizer()
    tok.load(args.tokenizer)

    ids = tok.encode(args.prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=args.device)
    out = model.generate(idx, args.max_new_tokens,
                         temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
