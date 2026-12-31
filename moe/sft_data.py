"""Instruction-tuning data for the MoE models.

Pretraining (moe/data.py) draws a random window out of one flat token stream:
every token is a target, and example boundaries do not exist. SFT is a
different shape of problem and needs three things that stream cannot give:

  1. Examples, not windows. A prompt and its response belong together, and a
     batch row must not straddle two unrelated conversations.
  2. Prompt masking. The model should be scored on what it is supposed to
     *write*, not on the instruction it was *given*. Training on prompt tokens
     spends capacity memorising inputs and measurably hurts response quality,
     so prompt positions get label -100, which MoETransformer.forward already
     passes to cross_entropy as ignore_index.
  3. A stop signal. Byte-level BPE has no special tokens, so there is no </s>
     to learn. Byte 0x00 is token id 0 and never occurs in real Tamil text
     (or any UTF-8 text), which makes it a free, zero-cost EOS -- see EOS_ID.

Data format is JSONL, one object per line:

    {"prompt": "...", "response": "..."}

Key names are configurable (sft_prompt_key / sft_response_key) so the usual
instruction-dataset spellings -- instruction/output, question/answer -- work
without a conversion pass. An optional third key supplies extra input context
that is appended to the prompt.
"""

import hashlib
import json
import os

import numpy as np
import torch

# Token id 0 is byte 0x00 in the byte-level BPE base vocabulary. UTF-8 text
# cannot contain a NUL byte, so this id is structurally absent from every
# corpus the tokenizer has ever seen -- which makes it safe to repurpose as
# both EOS and PAD without touching vocab_size or the embedding table.
EOS_ID = 0
PAD_ID = 0

# Labels at this value are skipped by cross_entropy (see model.forward).
IGNORE_INDEX = -100


class SFTExample:
    """One tokenized (prompt, response) pair, already masked.

    input_ids and labels are the same length. labels[i] is IGNORE_INDEX
    wherever position i must not contribute to the loss.
    """

    __slots__ = ("input_ids", "labels", "n_prompt", "n_response")

    def __init__(self, prompt_ids, response_ids, mask_prompt=True):
        self.input_ids = list(prompt_ids) + list(response_ids)
        if mask_prompt:
            self.labels = ([IGNORE_INDEX] * len(prompt_ids)) + list(response_ids)
        else:
            self.labels = list(self.input_ids)
        self.n_prompt = len(prompt_ids)
        self.n_response = len(response_ids)

    def __len__(self):
        return len(self.input_ids)


def read_jsonl(path, prompt_key, response_key, context_key=None, limit=0):
    """Yield (prompt, response) strings from a JSONL file.

    Lines that are blank, unparseable, or missing either key are skipped and
    counted rather than raised on: instruction corpora assembled from several
    sources routinely carry a handful of broken rows, and losing a multi-hour
    run to one of them at example 40,000 is not a trade worth making.
    """
    skipped = 0
    kept = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            prompt = obj.get(prompt_key)
            response = obj.get(response_key)
            if not isinstance(prompt, str) or not isinstance(response, str):
                skipped += 1
                continue
            prompt, response = prompt.strip(), response.strip()
            if not prompt or not response:
                skipped += 1
                continue
            if context_key:
                extra = obj.get(context_key)
                if isinstance(extra, str) and extra.strip():
                    prompt = f"{prompt}\n\n{extra.strip()}"
            yield prompt, response
            kept += 1
            if limit and kept >= limit:
                break
    if skipped:
        print(f"  {os.path.basename(path)}: skipped {skipped} unusable line(s)")


class SFTDataset:
    """Tokenized, masked, padded instruction examples.

    Exposes get_batch(batch_size, device, generator) so it is a drop-in for
    TokenDataset and the existing Trainer loop needs no special case. Unlike
    TokenDataset, which samples random offsets with replacement forever, this
    walks a shuffled permutation and reshuffles at each epoch boundary -- an
    SFT set is small enough that "seen twice before some example is seen once"
    is a real risk, and epochs are the unit people reason about here.
    """

    def __init__(self, examples, block_size, pad_id=PAD_ID, seed=1337, name="sft"):
        if not examples:
            raise ValueError(f"{name}: no usable examples")
        self.examples = examples
        self.block_size = block_size
        self.pad_id = pad_id
        self.name = name
        self.epoch = 0
        self._rng = np.random.default_rng(seed)
        self._order = self._rng.permutation(len(examples))
        self._cursor = 0

        self.n_tokens = sum(len(e) for e in examples)
        self.n_supervised = sum(
            sum(1 for t in e.labels if t != IGNORE_INDEX) for e in examples)

    def __len__(self):
        return len(self.examples)

    @property
    def supervised_fraction(self):
        return self.n_supervised / max(self.n_tokens, 1)

    def report(self):
        lens = [len(e) for e in self.examples]
        return (f"{self.name}: {len(self.examples):,} examples | "
                f"{self.n_tokens:,} tokens, {self.n_supervised:,} supervised "
                f"({self.supervised_fraction:.1%}) | "
                f"len median {int(np.median(lens))} max {max(lens)}")

    def _next_indices(self, n):
        """n example indices, walking the shuffled order and reshuffling at the
        end of each pass."""
        out = []
        while len(out) < n:
            if self._cursor >= len(self._order):
                self._order = self._rng.permutation(len(self.examples))
                self._cursor = 0
                self.epoch += 1
            take = min(n - len(out), len(self._order) - self._cursor)
            out.extend(self._order[self._cursor:self._cursor + take].tolist())
            self._cursor += take
        return out

    def get_batch(self, batch_size, device, generator=None):
        """(x, y) of shape (batch_size, L), right-padded to the longest row.

        Padding goes on the right, which is what makes an attention mask
        unnecessary: attention here is causal, so a real token at position i
        can only see positions <= i, and every pad sits strictly after every
        real token in its row. The pads themselves do attend to real tokens,
        but their labels are IGNORE_INDEX, so they contribute nothing to the
        loss and their outputs are discarded.

        Rows are padded to the batch maximum rather than to block_size: SFT
        examples vary a lot in length, and padding a batch of 400-token
        examples out to 1024 would spend 60% of the step on nothing.
        """
        idxs = self._next_indices(batch_size)
        rows = [self.examples[i] for i in idxs]
        width = max(len(r) for r in rows)

        x = np.full((batch_size, width), self.pad_id, dtype=np.int64)
        y = np.full((batch_size, width), IGNORE_INDEX, dtype=np.int64)
        for r, ex in enumerate(rows):
            n = len(ex)
            x[r, :n] = ex.input_ids
            y[r, :n] = ex.labels

        # Standard next-token shift: predict position i+1 from position i.
        # Done here rather than at build time so an example's stored ids stay
        # readable and the same example can be re-shifted if block_size moves.
        xt = torch.from_numpy(x[:, :-1]).contiguous()
        yt = torch.from_numpy(y[:, 1:]).contiguous()

        if device.startswith("cuda"):
            xt = xt.pin_memory().to(device, non_blocking=True)
            yt = yt.pin_memory().to(device, non_blocking=True)
        else:
            xt, yt = xt.to(device), yt.to(device)
        return xt, yt


# ---- building examples ---------------------------------------------------------


def _cache_key(paths, tcfg, tokenizer_path):
    """Fingerprint everything that changes the tokenized output.

    Includes each source file's size and mtime, the templates, the key names
    and the tokenizer's own bytes -- retraining the tokenizer renumbers every
    id, so a cache built against the old one is silently wrong, not merely
    stale.
    """
    h = hashlib.sha256()
    for p in sorted(paths):
        st = os.stat(p)
        h.update(f"{os.path.abspath(p)}|{st.st_size}|{int(st.st_mtime)}".encode())
    for part in (tcfg.sft_prompt_template, tcfg.sft_response_template,
                 tcfg.sft_prompt_key, tcfg.sft_response_key,
                 tcfg.sft_context_key, str(tcfg.sft_mask_prompt),
                 str(tcfg.sft_append_eos), str(tcfg.block_size),
                 str(tcfg.sft_max_examples)):
        h.update(str(part).encode())
    if tokenizer_path and os.path.exists(tokenizer_path):
        with open(tokenizer_path, "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()[:16]


def build_examples(paths, tok, tcfg, verbose=True):
    """Tokenize every JSONL row into an SFTExample.

    Returns (examples, stats). Examples longer than block_size are dropped,
    not truncated: a truncated response teaches the model to stop mid-sentence,
    which is a worse failure than never seeing the example at all.
    """
    prompt_tpl = tcfg.sft_prompt_template
    response_tpl = tcfg.sft_response_template

    if prompt_tpl and not prompt_tpl[-1].isspace():
        # The prompt and response halves are tokenized separately so the mask
        # boundary is exact. BPE merges only within a pre-tokenizer piece, and
        # the piece pattern breaks on whitespace -- so a prompt ending in
        # whitespace guarantees separate-then-concatenate equals
        # tokenize-the-whole-string. Without it the two can differ at the seam.
        print("warning: sft_prompt_template does not end in whitespace; the "
              "prompt/response token boundary may not match what a single "
              "encode() of the full text would produce")

    examples = []
    n_dropped = 0
    n_seen = 0
    limit = tcfg.sft_max_examples

    for path in paths:
        for prompt, response in read_jsonl(path, tcfg.sft_prompt_key,
                                           tcfg.sft_response_key,
                                           tcfg.sft_context_key or None,
                                           limit=limit):
            n_seen += 1
            prompt_text = prompt_tpl.format(prompt=prompt, response=response)
            response_text = response_tpl.format(prompt=prompt, response=response)

            prompt_ids = tok.encode(prompt_text)
            response_ids = tok.encode(response_text)
            if tcfg.sft_append_eos:
                response_ids = response_ids + [EOS_ID]

            # +1 because get_batch shifts by one to form (x, y).
            if len(prompt_ids) + len(response_ids) > tcfg.block_size + 1:
                n_dropped += 1
                continue
            if not response_ids:
                n_dropped += 1
                continue

            examples.append(SFTExample(prompt_ids, response_ids,
                                       mask_prompt=tcfg.sft_mask_prompt))
            if limit and len(examples) >= limit:
                break
        if limit and len(examples) >= limit:
            break

    if verbose:
        print(f"  tokenized {len(examples):,} of {n_seen:,} examples "
              f"({n_dropped:,} dropped as longer than block_size "
              f"{tcfg.block_size})")
    return examples, {"seen": n_seen, "kept": len(examples), "dropped": n_dropped}


def _save_cache(path, examples):
    """Flat arrays + offsets, so load is one read rather than N pickles."""
    ids = np.concatenate([np.asarray(e.input_ids, dtype=np.int32) for e in examples])
    labels = np.concatenate([np.asarray(e.labels, dtype=np.int32) for e in examples])
    lengths = np.asarray([len(e) for e in examples], dtype=np.int32)
    n_prompt = np.asarray([e.n_prompt for e in examples], dtype=np.int32)
    np.savez(path, ids=ids, labels=labels, lengths=lengths, n_prompt=n_prompt)


def _load_cache(path):
    z = np.load(path)
    ids, labels, lengths = z["ids"], z["labels"], z["lengths"]
    n_prompt = z["n_prompt"]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    out = []
    for i, n in enumerate(lengths):
        a, b = offsets[i], offsets[i + 1]
        ex = SFTExample.__new__(SFTExample)
        ex.input_ids = ids[a:b].tolist()
        ex.labels = labels[a:b].tolist()
        ex.n_prompt = int(n_prompt[i])
        ex.n_response = int(n) - int(n_prompt[i])
        out.append(ex)
    return out


def load_sft_data(tcfg, tokenizer_path, cache_dir=None, verbose=True):
    """Build train/val SFTDatasets from tcfg.

    Tokenizing is pure-Python BPE and costs real minutes on a large
    instruction set, so the result is cached under cache_dir and keyed to the
    inputs; a rerun with the same data, templates and tokenizer loads in under
    a second. Delete the cache dir to force a rebuild.
    """
    paths = [p for p in str(tcfg.sft_data).split(",") if p.strip()]
    paths = [p.strip() for p in paths]
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"sft_data: {p} does not exist")
    if not paths:
        raise ValueError("sft_data is empty")

    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        key = _cache_key(paths, tcfg, tokenizer_path)
        cache_path = os.path.join(cache_dir, f"sft_{key}.npz")

    if cache_path and os.path.exists(cache_path):
        if verbose:
            print(f"sft: loading cached tokens from {cache_path}")
        examples = _load_cache(cache_path)
    else:
        if verbose:
            print(f"sft: tokenizing {len(paths)} file(s)")
        examples, _ = build_examples(paths, _load_tokenizer(tokenizer_path), tcfg,
                                     verbose=verbose)
        if cache_path:
            _save_cache(cache_path, examples)
            if verbose:
                print(f"sft: cached tokens to {cache_path}")

    if not examples:
        raise ValueError(
            "sft: every example was dropped -- check sft_prompt_key / "
            "sft_response_key match the JSONL, and that block_size is large "
            "enough for your examples")

    # Held-out split. Shuffled with a fixed seed before slicing so the split
    # does not inherit whatever ordering the source file happened to have
    # (instruction sets are very often grouped by task).
    rng = np.random.default_rng(tcfg.seed)
    order = rng.permutation(len(examples))
    shuffled = [examples[i] for i in order]

    if tcfg.sft_val_data:
        val_paths = [p.strip() for p in str(tcfg.sft_val_data).split(",") if p.strip()]
        val_cache = None
        if cache_dir:
            val_cache = os.path.join(
                cache_dir, f"sft_val_{_cache_key(val_paths, tcfg, tokenizer_path)}.npz")
        if val_cache and os.path.exists(val_cache):
            val_examples = _load_cache(val_cache)
        else:
            val_examples, _ = build_examples(val_paths, _load_tokenizer(tokenizer_path),
                                             tcfg, verbose=verbose)
            if val_cache and val_examples:
                _save_cache(val_cache, val_examples)
        train_examples = shuffled
    else:
        n_val = max(1, int(len(shuffled) * tcfg.sft_val_fraction))
        n_val = min(n_val, max(1, len(shuffled) // 10))
        val_examples = shuffled[:n_val]
        train_examples = shuffled[n_val:]

    train_ds = SFTDataset(train_examples, tcfg.block_size, seed=tcfg.seed, name="train")
    val_ds = SFTDataset(val_examples, tcfg.block_size, seed=tcfg.seed + 1, name="val")

    if verbose:
        print(f"  {train_ds.report()}")
        print(f"  {val_ds.report()}")
    return train_ds, val_ds


def _load_tokenizer(path):
    from bpe import BPETokenizer   # gpt/ is on sys.path via the launcher
    tok = BPETokenizer()
    tok.load(path)
    return tok
