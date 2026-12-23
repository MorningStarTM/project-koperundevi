"""The sparse mixture-of-experts feed-forward layer."""

import torch
import torch.nn as nn

from .config import ModelArgs
from .layers import SwiGLU
from .router import NoisyTopkRouter


class SparseMoE(nn.Module):
    """Replaces the FFN in a transformer block.

    Every token picks `top_k` of `num_experts` experts; only those experts run
    on that token. Optional shared experts run on every token and give the
    model a stable "always available" pathway (DeepSeek-MoE trick) which makes
    early training much less spiky.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.num_experts
        self.top_k = args.top_k
        self.router = NoisyTopkRouter(args)
        self.experts = nn.ModuleList(
            [SwiGLU(args.n_embed, args.d_ff, args.dropout) for _ in range(args.num_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [SwiGLU(args.n_embed, args.d_ff, args.dropout) for _ in range(args.n_shared_experts)]
        )

        # Filled in on every forward; the trainer reads them for logging.
        self.last_aux_loss = None
        self.last_load = None

    def forward(self, x):
        B, T, C = x.shape
        flat_x = x.view(-1, C)

        route = self.router(flat_x)
        self.last_aux_loss = route.aux_loss
        self.last_load = route.load

        out = torch.zeros_like(flat_x)
        # torch.where over the (N, k) index matrix gives, for each expert, the
        # token rows that selected it AND which of their k slots it occupies --
        # so a token that picked the same expert twice is impossible, and
        # index_add_ handles the scatter-back without a mask per slot.
        for i, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(route.indices == i)
            if token_idx.numel() == 0:
                continue
            y = expert(flat_x[token_idx]) * route.weights[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, y.to(out.dtype))

        for expert in self.shared_experts:
            out = out + expert(flat_x)

        return out.view(B, T, C)


class DenseFFN(nn.Module):
    """Used for the non-MoE layers when moe_every_n > 1. Interleaving dense
    layers cuts total parameters and tends to stabilise the first few
    thousand steps."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.net = SwiGLU(args.n_embed, args.dense_d_ff, args.dropout)
        self.last_aux_loss = None
        self.last_load = None

    def forward(self, x):
        return self.net(x)
