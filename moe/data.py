"""Memory-mapped token streams.

Pretraining at this scale cannot keep the corpus as a Python list of ints
(the existing gpt/train_gpt.py does, which costs ~28 bytes per token). Tokens
live on disk as a flat binary array and np.memmap pages them in on demand, so
RAM use is independent of corpus size -- the thing that matters on Kaggle,
where you get 13-30 GB of RAM and no swap.
"""

import json
import os

import numpy as np
import torch


class TokenDataset:
    def __init__(self, data_dir: str, split: str, block_size: int):
        self.path = os.path.join(data_dir, f"{split}.bin")
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"{self.path} not found -- run `python -m moe.prepare_data` first."
            )
        meta_path = os.path.join(data_dir, "meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.dtype = np.dtype(self.meta["dtype"])
        self.vocab_size = self.meta["vocab_size"]
        self.block_size = block_size
        self.n_tokens = os.path.getsize(self.path) // self.dtype.itemsize
        if self.n_tokens <= block_size + 1:
            raise ValueError(f"{self.path} holds only {self.n_tokens} tokens; need > block_size+1")

    def _memmap(self):
        # Re-opened per batch on purpose: holding one memmap across a long run
        # leaks page-cache references (a known np.memmap issue in dataloaders).
        return np.memmap(self.path, dtype=self.dtype, mode="r")

    def get_batch(self, batch_size: int, device: str, generator=None):
        data = self._memmap()
        high = self.n_tokens - self.block_size - 1
        ix = torch.randint(high, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(data[i:i + self.block_size].astype(np.int64)) for i in ix.tolist()])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + self.block_size].astype(np.int64)) for i in ix.tolist()])
        if device.startswith("cuda"):
            # pin + non_blocking lets the H2D copy overlap the previous step
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y
