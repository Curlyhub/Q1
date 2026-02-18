from __future__ import annotations

import torch
from torch import nn


class MambaLikeEncoder(nn.Module):
    """Lightweight temporal encoder placeholder using Conv1d + GRU for sequence context."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        return out[:, -1, :]


class ConditionalGaussianHead(nn.Module):
    def __init__(self, hidden_dim: int, regime_dim: int, out_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + regime_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.mu = nn.Linear(hidden_dim // 2, out_dim)
        self.log_sigma = nn.Linear(hidden_dim // 2, out_dim)

    def forward(self, h: torch.Tensor, r: torch.Tensor):
        z = self.net(torch.cat([h, r], dim=-1))
        mu = self.mu(z)
        sigma = torch.exp(self.log_sigma(z)).clamp_min(1e-5)
        return mu.squeeze(-1), sigma.squeeze(-1)
