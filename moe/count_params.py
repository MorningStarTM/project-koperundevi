"""Print the parameter budget for a model config without allocating weights.

    python -m moe.count_params --model-config configs/model/moe_0p5b.yaml
    python -m moe.count_params --all

Analytical, so it answers "is this really 0.5B?" in milliseconds and needs no
GPU. Cross-checked against a real instantiation by tests/test_moe.py.
"""

import argparse
import glob

from .config import ModelArgs, _build, _load_yaml


def count(a: ModelArgs):
    d, ff = a.n_embed, a.d_ff
    head = a.head_dim

    emb = a.vocab_size * d
    head_out = 0 if a.tie_embeddings else a.vocab_size * d

    attn = d * (a.n_head * head) + 2 * d * (a.n_kv_head * head) + (a.n_head * head) * d
    expert = 3 * d * ff
    dense = 3 * d * a.dense_d_ff
    router = d * a.num_experts * (2 if a.router_noisy else 1)
    norms = 2 * d

    total = emb + head_out + d  # + final norm
    active = total
    moe_layers = 0
    for i in range(a.n_layer):
        total += attn + norms
        active += attn + norms
        if i % a.moe_every_n == 0:
            moe_layers += 1
            total += router + expert * (a.num_experts + a.n_shared_experts)
            active += router + expert * (a.top_k + a.n_shared_experts)
        else:
            total += dense
            active += dense
    return {
        "total": total, "active": active, "moe_layers": moe_layers,
        "embedding": emb + head_out, "per_expert": expert,
    }


def report(name: str, a: ModelArgs):
    c = count(a)
    print(f"\n=== {name} ===")
    print(f"  d_model {a.n_embed}  layers {a.n_layer}  heads {a.n_head}/{a.n_kv_head}kv  "
          f"ctx {a.block_size}  vocab {a.vocab_size}")
    print(f"  experts {a.num_experts} (top-{a.top_k}, +{a.n_shared_experts} shared)  "
          f"d_ff {a.d_ff}  MoE layers {c['moe_layers']}/{a.n_layer}")
    print(f"  TOTAL params   {c['total'] / 1e9:.3f}B  ({c['total']:,})")
    print(f"  ACTIVE / token {c['active'] / 1e9:.3f}B  ({c['active'] / c['total']:.0%} of total)")
    print(f"  embedding {c['embedding'] / 1e6:.1f}M | one expert {c['per_expert'] / 1e6:.1f}M")
    # Steady-state training memory, excluding activations:
    #   fp16 weights 2 + fp16 grads 2 + fp32 master 4 + optimiser state
    #   AdamW: 4 (m) + 4 (v) = 8     AdamW8bit: 1 + 1 = 2
    base = c["total"] * 8
    print(f"  train memory (no activations): AdamW "
          f"{(base + c['total'] * 8) / 2**30:.1f} GiB | AdamW8bit "
          f"{(base + c['total'] * 2) / 2**30:.1f} GiB | inference fp16 "
          f"{c['total'] * 2 / 2**30:.1f} GiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-config")
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="report every configs/model/*.yaml")
    args = ap.parse_args()

    paths = sorted(glob.glob("configs/model/*.yaml")) if args.all else [args.model_config]
    if not paths or paths == [None]:
        ap.error("pass --model-config PATH or --all")

    for path in paths:
        raw = _load_yaml(path)
        raw.pop("train_defaults", None)
        margs = _build(ModelArgs, raw, path)
        if args.vocab_size:
            margs.vocab_size = args.vocab_size
        report(path, margs)


if __name__ == "__main__":
    main()
