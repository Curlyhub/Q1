from __future__ import annotations

import torch
from torch import nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.emb = nn.Embedding(256, dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.emb(t.clamp(0, 255))


class ResidualDiffusionModel(nn.Module):
    def __init__(self, cond_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.t_emb = TimeEmbedding(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(cond_dim + hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, noisy: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        te = self.t_emb(t)
        inp = torch.cat([noisy.unsqueeze(-1), cond, te], dim=-1)
        return self.net(inp).squeeze(-1)


def diffusion_loss(model: ResidualDiffusionModel, residual: torch.Tensor, cond: torch.Tensor, t_steps: int = 50):
    bsz = residual.shape[0]
    t = torch.randint(1, t_steps + 1, (bsz,), device=residual.device)
    alpha_bar = 1.0 - (t.float() / (t_steps + 1.0))
    noise = torch.randn_like(residual)
    noisy = alpha_bar.sqrt() * residual + (1 - alpha_bar).sqrt() * noise
    pred_noise = model(noisy, t, cond)
    return torch.nn.functional.mse_loss(pred_noise, noise)
