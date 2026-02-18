from __future__ import annotations

import torch
from torch import nn

from project.models.common import ConditionalGaussianHead, MambaLikeEncoder


class ConvExpert(nn.Module):
    def __init__(self, input_dim: int, regime_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = MambaLikeEncoder(input_dim, hidden_dim)
        self.head = ConditionalGaussianHead(hidden_dim, regime_dim)

    def forward(self, x: torch.Tensor, r: torch.Tensor):
        h = self.encoder(x)
        return self.head(h, r)


class MoEGenerator(nn.Module):
    def __init__(self, input_dim: int, regime_dim: int, n_experts: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.experts = nn.ModuleList([ConvExpert(input_dim, regime_dim, hidden_dim) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor, r: torch.Tensor, gate_weights: torch.Tensor):
        mus, sigmas = [], []
        for expert in self.experts:
            mu, sigma = expert(x, r)
            mus.append(mu)
            sigmas.append(sigma)
        mu_stack = torch.stack(mus, dim=-1)
        sigma_stack = torch.stack(sigmas, dim=-1)
        mix_mu = (mu_stack * gate_weights).sum(dim=-1)
        mix_sigma = (sigma_stack * gate_weights).sum(dim=-1).clamp_min(1e-4)
        return mix_mu, mix_sigma


def moe_aux_load_balance_loss(gate_weights: torch.Tensor, alpha_aux: float = 0.01) -> torch.Tensor:
    # gate_weights: [B, K]
    k = gate_weights.shape[-1]
    top = torch.argmax(gate_weights, dim=-1)
    f = torch.stack([(top == i).float().mean() for i in range(k)])
    p_bar = gate_weights.mean(dim=0)
    return alpha_aux * k * torch.sum(f * p_bar)
