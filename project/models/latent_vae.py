from __future__ import annotations

import torch
from torch import nn

from project.models.common import MambaLikeEncoder


class LatentVAE(nn.Module):
    def __init__(self, input_dim: int, regime_dim: int, hidden_dim: int = 128, latent_dim: int = 32):
        super().__init__()
        self.encoder = MambaLikeEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.posterior = nn.Linear(hidden_dim + regime_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim + regime_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode(self, x: torch.Tensor, r: torch.Tensor):
        h = self.encoder(x)
        p = torch.relu(self.posterior(torch.cat([h, r], dim=-1)))
        return h, self.mu(p), self.logvar(p)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, h: torch.Tensor, r: torch.Tensor):
        return self.decoder(torch.cat([z, h, r], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor, r: torch.Tensor):
        h, mu, logvar = self.encode(x, r)
        z = self.reparameterize(mu, logvar)
        pred = self.decode(z, h, r)
        return pred, mu, logvar


def elbo_loss(pred: torch.Tensor, target: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    recon = torch.nn.functional.mse_loss(pred, target)
    kl = 0.5 * torch.mean(torch.sum(mu.pow(2) + logvar.exp() - logvar - 1, dim=-1))
    return recon + kl, recon, kl
