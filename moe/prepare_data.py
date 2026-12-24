"""Encode raw text -> train.bin / val.bin + meta.json for TokenDataset.

    python -m moe.prepare_data \
        --input data/data_tamil.txt data/literature.txt \
        --tokenizer checkpoints/tokenizer/tokenizer_16k.json \
        --out-dir data/tokens --val-fraction 0.005

Reads the input in character chunks so a multi-GB corpus never has to be
resident whole, and appends to the .bin as it goes.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpt"))
from bpe import BPETokenizer  # noqa: E402


def iter_chunks(paths, chunk_chars):
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            carry = ""
            while True:
                piece = f.read(chunk_chars)
                if not piece:
                    if carry:
                        yield carry
                    break
                piece = carry + piece
                # Split on the last newline so a BPE merge is never cut
                # mid-word at a chunk boundary.
                cut = piece.rfind("\n")
                if cut == -1:
                    carry, out = "", piece
                else:
                    out, carry = piece[:cut + 1], piece[cut + 1:]
                yield out


_WORKER_TOK = None


def _worker_init(tokenizer_path):
    """Each process loads the tokenizer once and keeps its own piece cache."""
    global _WORKER_TOK
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "gpt"))
    from bpe import BPETokenizer
    _WORKER_TOK = BPETokenizer()
    _WORKER_TOK.load(tokenizer_path)


def _worker_encode(chunk):
    return _WORKER_TOK.encode(chunk), len(chunk.encode("utf-8"))


def encoded_chunks(paths, chunk_chars, tokenizer_path, workers, tok):
    """Yield (ids, utf8_bytes) per chunk, in corpus order.

    workers <= 1 encodes in this process. Otherwise a pool encodes chunks in
    parallel; imap preserves order, so the token stream is identical either
    way. Each worker holds one chunk in and one out, so peak memory is
    bounded by ~2 * workers * chunk_chars.
    """
    chunks = iter_chunks(paths, chunk_chars)
    if workers <= 1:
        for chunk in chunks:
            yield tok.encode(chunk), len(chunk.encode("utf-8"))
        return

    with mp.Pool(workers, initializer=_worker_init,
                 initargs=(tokenizer_path,)) as pool:
        for ids, nbytes in pool.imap(_worker_encode, chunks, chunksize=1):
            yield ids, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="raw .txt file(s)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-dir", default="data/tokens")
    ap.add_argument("--val-fraction", type=float, default=0.005)
    ap.add_argument("--chunk-chars", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=0,
                    help="encoder processes; 0 = one per CPU core, 1 = no pool")
    args = ap.parse_args()

    if args.workers <= 0:
        args.workers = os.cpu_count() or 1

    tok = BPETokenizer()
    tok.load(args.tokenizer)
    vocab_size = tok.vocab_size
    dtype = np.uint16 if vocab_size <= 65536 else np.uint32
    print(f"tokenizer vocab {vocab_size} -> storing as {np.dtype(dtype).name}")
    print(f"encoding with {args.workers} worker(s)")

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")

    total_chars = sum(os.path.getsize(p) for p in args.input)
    done_chars = 0
    n_train = n_val = 0
    start = time.time()

    with open(train_path, "wb") as ftrain, open(val_path, "wb") as fval:
        for raw_ids, nbytes in encoded_chunks(
                args.input, args.chunk_chars, args.tokenizer,
                args.workers, tok):
            done_chars += nbytes
            ids = np.asarray(raw_ids, dtype=dtype)
            if len(ids) == 0:
                continue
            # Contiguous tail of each chunk goes to val, so the split is a set
            # of held-out windows rather than one block from a single document.
            n_hold = int(len(ids) * args.val_fraction)
            if n_hold:
                ids[:-n_hold].tofile(ftrain)
                ids[-n_hold:].tofile(fval)
                n_train += len(ids) - n_hold
                n_val += n_hold
            else:
                ids.tofile(ftrain)
                n_train += len(ids)

            pct = min(done_chars / max(total_chars, 1), 1.0)
            elapsed = time.time() - start
            eta = elapsed / pct - elapsed if pct > 0.001 else 0.0
            print(f"  {pct:6.1%} | train {n_train:,} val {n_val:,} tokens | "
                  f"{elapsed / 60:.0f}m elapsed, {eta / 60:.0f}m left   ",
                  end="\r", flush=True)

    print()
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "dtype": np.dtype(dtype).name,
            "vocab_size": vocab_size,
            "tokenizer": os.path.basename(args.tokenizer),
            "train_tokens": n_train,
            "val_tokens": n_val,
            "sources": args.input,
        }, f, indent=2)

    print(f"wrote {n_train:,} train / {n_val:,} val tokens to {args.out_dir}")


if __name__ == "__main__":
    main()
