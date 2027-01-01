r"""Check that a GGUF export computes the same thing as the PyTorch model.

    python scripts/verify_gguf.py \
        --checkpoint checkpoints/moe-sft \
        --gguf koperundevi-0p1b-f16.gguf \
        --tokenizer checkpoints/tokenizer/tokenizer_16k.json

Run this before you trust a single generation out of llama.cpp. A permuted
expert axis, a transposed projection or an off-by-one in the vocab does not
crash -- it produces fluent, confident, wrong Tamil, and you cannot tell by
reading the output. Comparing logits is the only way to know.

The comparison is deliberately on token ids, not text: llama.cpp's own
tokenizer must NOT be used on Tamil here (its pre-tokenizer splits combining
marks off, unlike gpt/bpe.py), so this script tokenizes in Python and feeds
ids to both sides -- which is also exactly how inference is meant to run.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "gpt"))

PROMPTS = [
    "தமிழ் இலக்கியம்",
    "### வினா:\nசங்க இலக்கியம் என்றால் என்ன?\n\n### பதில்:\n",
    "நின்ற சொல்லர், நீடு தோறு இனியர்",
    "கணினி என்பது",
]


def load_torch(checkpoint, weights):
    from safetensors.torch import load_file
    from moe.config import ModelArgs, _build
    from moe.model import MoETransformer

    with open(os.path.join(checkpoint, "config.json"), "r", encoding="utf-8") as f:
        margs = _build(ModelArgs, json.load(f)["model"], "config.json")
    model = MoETransformer(margs)
    model.load_state_dict(load_file(os.path.join(checkpoint, weights), device="cpu"),
                          strict=False)
    return model.eval(), margs


def torch_logits(model, ids):
    """Next-token logits for the final position, fp32, as a numpy vector."""
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids], dtype=torch.long))
    return logits[0, -1].float().numpy()


def gguf_logits(llm, ids):
    llm.reset()
    llm.eval(ids)
    return np.asarray(llm.scores[len(ids) - 1], dtype=np.float32)


def compare(a, b, label, top_n=10):
    """Report agreement three ways, because each catches a different bug."""
    a32, b32 = a.astype(np.float64), b.astype(np.float64)

    # 1. argmax: what actually changes generated text at temperature 0.
    same_argmax = int(a32.argmax()) == int(b32.argmax())

    # 2. top-n overlap: catches a model that is close but reordering.
    ta = set(np.argsort(-a32)[:top_n].tolist())
    tb = set(np.argsort(-b32)[:top_n].tolist())
    overlap = len(ta & tb)

    # 3. correlation on the whole vector: catches a systematic shift that
    #    leaves the ordering intact, e.g. a wrong norm epsilon.
    corr = float(np.corrcoef(a32, b32)[0, 1])
    max_abs = float(np.max(np.abs(a32 - b32)))

    ok = same_argmax and overlap >= top_n - 1 and corr > 0.999
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print(f"        argmax {'match' if same_argmax else 'DIFFER'} "
          f"(torch {a32.argmax()}, gguf {b32.argmax()}) | "
          f"top{top_n} overlap {overlap}/{top_n} | "
          f"corr {corr:.6f} | max|diff| {max_abs:.4f}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--weights", default="model_best.safetensors")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n-ctx", type=int, default=1024)
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    from bpe import BPETokenizer
    tok = BPETokenizer()
    tok.load(args.tokenizer)

    model, margs = load_torch(args.checkpoint, args.weights)
    print(f"torch: {model.param_report()}")

    from llama_cpp import Llama
    llm = Llama(model_path=args.gguf, n_ctx=args.n_ctx, logits_all=True,
                verbose=False)
    print(f"gguf:  loaded {os.path.basename(args.gguf)}\n")

    results = []
    for p in PROMPTS:
        ids = tok.encode(p)
        if not ids:
            continue
        ids = ids[:args.n_ctx - 1]
        a = torch_logits(model, ids)
        b = gguf_logits(llm, ids)
        if a.shape != b.shape:
            print(f"  FAIL  vocab size differs: torch {a.shape} vs gguf {b.shape}")
            results.append(False)
            continue
        results.append(compare(a, b, f"{len(ids):4d} tok | {p[:40]!r}"))

    print()
    if all(results) and results:
        print("ALL PASS -- the GGUF computes the same function as PyTorch.")
        print("Remember: tokenize in Python, feed ids. Do not call "
              "llama.cpp's tokenizer on Tamil.")
        return 0

    print("FAILURES -- do not use this GGUF. Likely causes, in order:")
    print("  * expert tensors stacked on the wrong axis "
          "(scripts/export_gguf.py stack_experts)")
    print("  * a projection needing transposition")
    print("  * norm_topk_prob / expert_used_count mismatch")
    print("  * fp16 rounding, if corr is ~0.999x and argmax still matches -- "
          "re-export with --outtype f32 to rule it out")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
