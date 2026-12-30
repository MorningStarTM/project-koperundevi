"""Supervised fine-tuning loop.

Deliberately thin. Everything that was hard to get right in moe/trainer.py --
mixed precision, gradient accumulation with DDP sync skipping, the LR
schedule, resumable checkpoints, the wall-clock budget, MoE routing telemetry
-- applies unchanged to SFT. Forking that loop to add prompt masking would
mean maintaining two copies of it, and the copies would drift.

So SFTTrainer overrides exactly two things:

  * _build_datasets, to supply masked instruction examples instead of a flat
    token stream (the hook exists in Trainer for this purpose).
  * the epoch / supervised-token reporting, which is the one piece of
    telemetry pretraining has no concept of.

What is NOT inherited, and matters:

  Pretraining measures progress in iterations because the corpus is
  effectively infinite. An SFT set is small -- often a few thousand examples
  -- and the useful knob is epochs, usually 2 to 4. Past that the model stops
  generalising and starts reciting the training set, which shows up as val
  loss rising while train loss keeps falling. SFTTrainer prints the epoch at
  every eval so that turn is visible when it happens.
"""

import os

from .sft_data import load_sft_data
from .trainer import Trainer


class SFTTrainer(Trainer):
    def __init__(self, model, cfg, sample_fn=None):
        # Set before super().__init__ because Trainer calls _build_datasets
        # during construction.
        self._sft_cache_dir = os.path.join(cfg.train.out_dir, "sft_cache")
        super().__init__(model, cfg, sample_fn=sample_fn)

        if self.is_main:
            t = self.tcfg
            steps_per_epoch = max(1, len(self.train_ds) // self._examples_per_step())
            print(f"sft: {len(self.train_ds):,} train examples | "
                  f"{self._examples_per_step()} examples/step | "
                  f"{steps_per_epoch:,} steps/epoch | "
                  f"{t.max_iters / max(steps_per_epoch, 1):.2f} epochs at "
                  f"max_iters {t.max_iters:,}")
            if t.max_iters / max(steps_per_epoch, 1) > 5:
                print("  warning: more than ~5 epochs over an instruction set "
                      "usually overfits; watch for val loss rising while train "
                      "loss falls")

    def _examples_per_step(self):
        t = self.tcfg
        return t.batch_size * t.grad_accum_steps * self.world_size

    def _build_datasets(self):
        # Every rank tokenizes independently rather than sharing through rank
        # 0. The cache makes the second and later ranks cheap, and the
        # alternative -- a filesystem barrier before the process group is up --
        # is the fragile part of resolve_tokens() in the pretraining launcher
        # and not worth repeating for data that fits in memory.
        return load_sft_data(
            self.tcfg,
            tokenizer_path=self.tcfg.tokenizer,
            cache_dir=self._sft_cache_dir,
            verbose=(self.rank == 0),
        )

    def estimate_loss(self):
        losses = super().estimate_loss()
        if self.is_main:
            # Surfaced through the same print the base loop already makes;
            # stored here so train() can show it without re-deriving.
            self._last_epoch = getattr(self.train_ds, "epoch", 0)
        return losses

    def train(self):
        if self.is_main:
            print(f"sft: training on responses only "
                  f"({self.train_ds.supervised_fraction:.1%} of tokens supervised)"
                  if self.tcfg.sft_mask_prompt else
                  "sft: training on prompt AND response (sft_mask_prompt=false)")
        return super().train()
