"""Top-k routing plus the two auxiliary losses that keep it healthy.

Without a load-balancing loss a sparse MoE collapses: the router learns to
send everything to a couple of experts and the rest never get gradients.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelArgs


@dataclass
class RouterOutput:
    weights: torch.Tensor      # (N, top_k) gate value per selected expert
    indices: torch.Tensor      # (N, top_k) expert ids
    aux_loss: torch.Tensor     # scalar: load-balancing + z-loss
    load: torch.Tensor         # (num_experts,) fraction of tokens per expert (no grad)


class NoisyTopkRouter(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.num_experts
        self.top_k = args.top_k
        self.noisy = args.router_noisy
        self.norm_topk_prob = args.norm_topk_prob
        self.aux_coef = args.router_aux_loss_coef
        self.z_coef = args.router_z_loss_coef

        self.gate = nn.Linear(args.n_embed, args.num_experts, bias=False)
        self.noise = nn.Linear(args.n_embed, args.num_experts, bias=False) if args.router_noisy else None

    def forward(self, x_flat: torch.Tensor) -> RouterOutput:
        # Route in fp32: softmax over experts is the one place where fp16
        # under/overflow turns into dead experts.
        logits = self.gate(x_flat).float()

        routing_logits = logits
        if self.noisy and self.training:
            scale = F.softplus(self.noise(x_flat).float())
            routing_logits = logits + torch.randn_like(logits) * scale

        probs = F.softmax(routing_logits, dim=-1)                 # (N, E)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)  # (N, k)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)

        aux_loss = x_flat.new_zeros(())
        # Switch-Transformer load balancing: push the product of
        # (tokens dispatched to expert i) x (mean router prob of expert i)
        # towards uniform. Computed from the clean probs, not the noisy ones.
        clean_probs = F.softmax(logits, dim=-1)
        one_hot = F.one_hot(indices, self.num_experts).sum(dim=1).float()  # (N, E)
        frac_tokens = one_hot.mean(dim=0)                                  # f_i
        mean_prob = clean_probs.mean(dim=0)                                # P_i
        if self.aux_coef > 0:
            balance = self.num_experts * torch.sum(frac_tokens * mean_prob) / self.top_k
            aux_loss = aux_loss + self.aux_coef * balance.to(aux_loss.dtype)
        if self.z_coef > 0:
            z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
            aux_loss = aux_loss + self.z_coef * z_loss.to(aux_loss.dtype)

        return RouterOutput(
            weights=weights.to(x_flat.dtype),
            indices=indices,
            aux_loss=aux_loss,
            load=frac_tokens.detach(),
        )
