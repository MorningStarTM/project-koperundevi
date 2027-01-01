r"""Export a Koperundevi MoE checkpoint to GGUF for llama.cpp.

    python scripts/export_gguf.py \
        --checkpoint checkpoints/moe-sft \
        --weights model_best.safetensors \
        --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
        --out koperundevi-0p1b-f16.gguf

Then quantize and run with llama.cpp as usual:

    llama-quantize koperundevi-0p1b-f16.gguf koperundevi-0p1b-q4_k_m.gguf Q4_K_M

WHY THIS MAPS ONTO llama.cpp's "llama" ARCHITECTURE
---------------------------------------------------
llama.cpp runs Mixtral as arch "llama" with expert_count > 0, and at inference
this model is architecturally identical to Mixtral:

    RMSNorm, pre-norm blocks                  same
    q/k/v/o_proj, no bias, grouped-query      same
    SwiGLU experts (gate/up/down)             same (w1/w3/w2)
    router = Linear(n_embed, n_expert), nobias same
    softmax -> top-k -> renormalise           same, given norm_topk_prob
    RoPE                                      same

The noisy router looks like a difference and is not: moe/router.py gates the
noise behind `and self.training`, so inference is plain softmax top-k. The
load-balancing and z-losses are training-only terms that never touch logits.

WHAT THIS DOES NOT SOLVE
------------------------
llama.cpp does not read a pre-tokenizer regex from the file; it stores a NAME
and looks the regex up in its own C++ source. This project's pattern folds
\p{M} into the letter class so Tamil combining marks stay attached to their
consonant, and no built-in llama.cpp pre-tokenizer does that. So:

    DO NOT call llama.cpp's tokenizer on Tamil text.

Tokenize in Python with gpt/bpe.py, feed the ids in, decode in Python. The
vocab written here exists so llama.cpp can size its embedding table and so
detokenisation works; `tokenizer.ggml.pre` is set to "default" and is wrong on
purpose, because nothing should be calling it. Fixing it properly means adding
an enum + regex to llama.cpp's src/llama-vocab.h and rebuilding.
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


def bytes_to_unicode():
    """GPT-2's byte <-> printable-codepoint map.

    GGUF stores tokens as UTF-8 strings, but a byte-level BPE vocabulary
    contains tokens like b"\\x00" and b"\\x80" that are not valid UTF-8 on
    their own. GPT-2's fix, which llama.cpp expects for model type "gpt2", is
    to remap every byte to a distinct printable codepoint.
    """
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\u00a1"), ord("\u00ac") + 1))
          + list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


B2U = bytes_to_unicode()


def to_gguf_token(raw: bytes) -> str:
    return "".join(B2U[b] for b in raw)


def load_tokenizer(path):
    from bpe import BPETokenizer
    tok = BPETokenizer()
    tok.load(path)
    return tok


def vocab_and_merges(tok):
    """(tokens, merges) in the form llama.cpp's gpt2 BPE loader wants.

    Merges must come out in merge order: in BPE the index IS the priority, so
    a reordered list is a different tokenizer, not a cosmetic difference.
    """
    n = max(tok.vocab) + 1
    missing = [i for i in range(n) if i not in tok.vocab]
    if missing:
        raise SystemExit(f"tokenizer vocab has holes at ids {missing[:5]}...")

    tokens = [to_gguf_token(tok.vocab[i]) for i in range(n)]
    merges = [f"{to_gguf_token(tok.vocab[a])} {to_gguf_token(tok.vocab[b])}"
              for (a, b), _ in sorted(tok.merges.items(), key=lambda kv: kv[1])]
    return tokens, merges


def stack_experts(state, prefix, n_expert, which):
    """experts.{i}.{which}_proj.weight for i in 0..n-1  ->  one 3-D tensor.

    llama.cpp stores Mixtral experts stacked on a leading expert axis rather
    than as N separate tensors, which is what lets it do one batched matmul
    instead of a loop.
    """
    mats = []
    for i in range(n_expert):
        key = f"{prefix}.experts.{i}.{which}_proj.weight"
        if key not in state:
            raise SystemExit(f"missing {key}")
        mats.append(state[key])
    return torch.stack(mats, dim=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True,
                    help="run dir holding config.json and the weights")
    ap.add_argument("--weights", default="model_best.safetensors")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--outtype", choices=["f32", "f16"], default="f16",
                    help="f16 halves the file and is what you quantize from")
    args = ap.parse_args()

    import gguf
    from safetensors.torch import load_file

    with open(os.path.join(args.checkpoint, "config.json"), "r", encoding="utf-8") as f:
        margs = json.load(f)["model"]

    n_layer = margs["n_layer"]
    n_embed = margs["n_embed"]
    n_head = margs["n_head"]
    n_kv_head = margs["n_kv_head"] or n_head
    n_expert = margs["num_experts"]
    top_k = margs["top_k"]
    d_ff = margs["d_ff"]
    head_dim = n_embed // n_head

    if margs.get("n_shared_experts", 0):
        raise SystemExit(
            "n_shared_experts > 0: llama.cpp's 'llama' arch has no always-on "
            "expert. Export would silently drop them. Use DEEPSEEK2 arch "
            "instead, or train with n_shared_experts=0.")
    if margs.get("moe_every_n", 1) != 1:
        raise SystemExit(
            "moe_every_n != 1 means some layers are dense FFNs; llama.cpp "
            "expects every layer to have the same shape. Not supported here.")
    if not margs.get("norm_topk_prob", True):
        raise SystemExit(
            "norm_topk_prob=false: llama.cpp always renormalises the top-k "
            "gates for this arch, so the export would compute different "
            "outputs than PyTorch.")

    state = load_file(os.path.join(args.checkpoint, args.weights), device="cpu")
    print(f"loaded {len(state)} tensors from {args.weights}")

    writer = gguf.GGUFWriter(args.out, "llama")
    writer.add_name(os.path.basename(os.path.normpath(args.checkpoint)))
    writer.add_context_length(margs["block_size"])
    writer.add_embedding_length(n_embed)
    writer.add_block_count(n_layer)
    writer.add_feed_forward_length(d_ff)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_kv_head)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(margs.get("rope_theta", 10000.0))
    writer.add_layer_norm_rms_eps(margs.get("norm_eps", 1e-5))
    writer.add_expert_count(n_expert)
    writer.add_expert_used_count(top_k)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if args.outtype == "f16"
                         else gguf.LlamaFileType.ALL_F32)

    # ---- tokenizer -------------------------------------------------------
    tok = load_tokenizer(args.tokenizer)
    tokens, merges = vocab_and_merges(tok)
    if len(tokens) != margs["vocab_size"]:
        raise SystemExit(
            f"tokenizer has {len(tokens)} tokens but the model was trained "
            f"with vocab_size {margs['vocab_size']}. Wrong tokenizer.")

    writer.add_tokenizer_model("gpt2")
    # Deliberately "default", and deliberately not to be used -- see the
    # module docstring. Tokenize in Python.
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    writer.add_token_types([gguf.TokenType.NORMAL] * len(tokens))
    writer.add_token_merges(merges)
    # Token id 0 is byte 0x00, which moe/sft_data.py repurposes as EOS/PAD
    # because UTF-8 text can never contain it.
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    print(f"vocab {len(tokens):,} tokens, {len(merges):,} merges")

    # ---- tensors ---------------------------------------------------------
    dt = np.float16 if args.outtype == "f16" else np.float32

    def put(name, tensor, force_f32=False):
        arr = tensor.detach().cpu().to(torch.float32).numpy()
        writer.add_tensor(name, arr.astype(np.float32 if force_f32 else dt))

    # Norms stay fp32: they are tiny, and rounding a per-channel scale is one
    # of the few places fp16 conversion visibly moves outputs.
    put("token_embd.weight", state["tok_emb.weight"])
    put("output_norm.weight", state["ln_f.weight"], force_f32=True)

    # tie_embeddings shares one tensor, so a tied checkpoint has no lm_head.
    out_w = state.get("lm_head.weight", state["tok_emb.weight"])
    put("output.weight", out_w)

    for i in range(n_layer):
        p = f"blocks.{i}"
        put(f"blk.{i}.attn_norm.weight", state[f"{p}.ln1.weight"], force_f32=True)
        put(f"blk.{i}.attn_q.weight", state[f"{p}.attn.q_proj.weight"])
        put(f"blk.{i}.attn_k.weight", state[f"{p}.attn.k_proj.weight"])
        put(f"blk.{i}.attn_v.weight", state[f"{p}.attn.v_proj.weight"])
        put(f"blk.{i}.attn_output.weight", state[f"{p}.attn.o_proj.weight"])

        put(f"blk.{i}.ffn_norm.weight", state[f"{p}.ln2.weight"], force_f32=True)
        put(f"blk.{i}.ffn_gate_inp.weight", state[f"{p}.ffn.router.gate.weight"],
            force_f32=True)

        ffn = f"{p}.ffn"
        put(f"blk.{i}.ffn_gate_exps.weight", stack_experts(state, ffn, n_expert, "gate"))
        put(f"blk.{i}.ffn_up_exps.weight", stack_experts(state, ffn, n_expert, "up"))
        put(f"blk.{i}.ffn_down_exps.weight", stack_experts(state, ffn, n_expert, "down"))

    # The noise head is training-only (moe/router.py gates it behind
    # self.training) and has no llama.cpp equivalent. Dropping it is correct,
    # but say so rather than letting it vanish quietly.
    dropped = [k for k in state if ".noise." in k]
    if dropped:
        print(f"dropped {len(dropped)} training-only router noise tensors")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size = os.path.getsize(args.out) / 1e6
    print(f"wrote {args.out} ({size:.1f} MB, {args.outtype})")
    print("\nNEXT: verify before trusting it --")
    print("  python scripts/verify_gguf.py --checkpoint %s --gguf %s --tokenizer %s"
          % (args.checkpoint, args.out, args.tokenizer))


if __name__ == "__main__":
    main()
