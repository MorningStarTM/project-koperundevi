"""MoE decoder-only transformer (the 0.5B / 1B Koperundevi models)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelArgs
from .layers import CausalSelfAttention, RMSNorm, build_rope_cache
from .moe_layer import DenseFFN, SparseMoE


class Block(nn.Module):
    """Pre-norm block: attention, then either a sparse MoE or a dense FFN."""

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.ln1 = RMSNorm(args.n_embed, args.norm_eps)
        self.attn = CausalSelfAttention(args)
        self.ln2 = RMSNorm(args.n_embed, args.norm_eps)
        self.is_moe = (layer_idx % args.moe_every_n) == 0
        self.ffn = SparseMoE(args) if self.is_moe else DenseFFN(args)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.ffn(self.ln2(x))
        return x


class MoETransformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.tok_emb = nn.Embedding(args.vocab_size, args.n_embed)
        self.drop = nn.Dropout(args.dropout)
        self.blocks = nn.ModuleList([Block(args, i) for i in range(args.n_layer)])
        self.ln_f = RMSNorm(args.n_embed, args.norm_eps)
        self.lm_head = nn.Linear(args.n_embed, args.vocab_size, bias=False)
        if args.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(args.block_size, args.head_dim, args.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-2 style scaled init on the residual output projections: keeps the
        # residual stream variance from growing with depth.
        scale = 1.0 / math.sqrt(2 * args.n_layer)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 * scale)

        self.last_aux_loss = torch.zeros(())

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ---- parameter accounting -------------------------------------------
    def num_params(self, trainable_only: bool = False) -> int:
        ps = self.parameters()
        return sum(p.numel() for p in ps if (p.requires_grad or not trainable_only))

    def num_active_params(self) -> int:
        """Params that actually take part in a forward pass for one token --
        the number that governs FLOPs and inference cost, as opposed to the
        total that governs memory."""
        total = self.num_params()
        per_expert = sum(p.numel() for p in self.blocks[0].ffn.experts[0].parameters()) \
            if isinstance(self.blocks[0].ffn, SparseMoE) else 0
        skipped = 0
        for block in self.blocks:
            if isinstance(block.ffn, SparseMoE):
                skipped += per_expert * (self.args.num_experts - self.args.top_k)
        return total - skipped

    def param_report(self) -> str:
        total, active = self.num_params(), self.num_active_params()
        return (f"total params {total / 1e6:.1f}M ({total:,}) | "
                f"active per token {active / 1e6:.1f}M ({active / total:.0%})")

    # ---- forward -----------------------------------------------------------
    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.args.block_size, f"sequence length {T} > block_size {self.args.block_size}"

        x = self.drop(self.tok_emb(idx))
        cos, sin = self.rope_cos, self.rope_sin

        for block in self.blocks:
            if self.args.grad_checkpoint and self.training:
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)

        x = self.ln_f(x)

        if targets is None:
            # Inference: only the last position matters, so skip the rest of
            # the (T, vocab_size) projection entirely.
            logits = self.lm_head(x[:, -1:, :])
            self.last_aux_loss = torch.zeros((), device=idx.device)
            return logits, None

        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            ignore_index=-100,
        )

        aux = torch.zeros((), device=idx.device, dtype=torch.float32)
        n_moe = 0
        for block in self.blocks:
            if block.ffn.last_aux_loss is not None:
                aux = aux + block.ffn.last_aux_loss.float()
                n_moe += 1
        if n_moe:
            aux = aux / n_moe
        self.last_aux_loss = aux

        return logits, loss + aux.to(loss.dtype)

    # ---- optimiser groups ---------------------------------------------------
    def param_groups(self, weight_decay: float):
        """No weight decay on 1-D params (norms, biases) -- decaying them just
        shrinks the gains and hurts."""
        decay, no_decay = [], []
        seen = set()
        for _, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (decay if p.dim() >= 2 else no_decay).append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    # ---- generation -----------------------------------------------------------
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.args.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float() / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if eos_id is not None and (next_id == eos_id).all():
                break
        return idx
