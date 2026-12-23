"""Shared building blocks: RMSNorm, rotary embeddings, attention, SwiGLU.

These are the "dense" parts of the network -- everything that is NOT the
mixture-of-experts feed-forward lives here.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelArgs


class RMSNorm(nn.Module):
    """Cheaper than LayerNorm (no mean subtraction, no bias) and what every
    modern LLM uses."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def build_rope_cache(block_size: int, head_dim: int, theta: float, device=None):
    """Precompute cos/sin for rotary position embeddings -> (T, head_dim)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(block_size, device=device).float()
    freqs = torch.outer(t, inv_freq)                 # (T, head_dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)          # (T, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    """q, k: (B, n_head, T, head_dim); cos/sin: (T, head_dim)."""
    cos = cos[None, None, :, :].to(q.dtype)
    sin = sin[None, None, :, :].to(q.dtype)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class CausalSelfAttention(nn.Module):
    """Fused-QKV causal attention with RoPE and optional grouped-query heads.

    Uses F.scaled_dot_product_attention, so PyTorch picks FlashAttention /
    memory-efficient kernels where available. The per-head Python loop in the
    reference implementation is ~n_head times slower and allocates the full
    (B, T, T) matrix -- unusable at 0.5B/1B scale.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_head = args.n_head
        self.n_kv_head = args.n_kv_head
        self.head_dim = args.head_dim
        self.n_rep = self.n_head // self.n_kv_head
        self.attn_dropout = args.attn_dropout

        self.q_proj = nn.Linear(args.n_embed, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.n_embed, self.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.n_embed, self.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, args.n_embed, bias=False)
        self.resid_dropout = nn.Dropout(args.dropout)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos[:T], sin[:T])

        if self.n_rep > 1:                       # grouped-query attention
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.resid_dropout(self.o_proj(out))


class SwiGLU(nn.Module):
    """One expert (or one dense FFN). SwiGLU beats ReLU-MLP at equal params,
    which is why the width is 3 matrices of d_ff rather than 2 of 4*d."""

    def __init__(self, n_embed: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.gate_proj = nn.Linear(n_embed, d_ff, bias=False)
        self.up_proj = nn.Linear(n_embed, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, n_embed, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
