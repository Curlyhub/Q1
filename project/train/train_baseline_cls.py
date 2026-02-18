from __future__ import annotations

import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from project.data.features import INPUT_FEATURES, REGIME_FEATURES
from project.data.loader import SequenceDataset, build_dataset_frame, normalize_features, read_market_data, temporal_split
from project.models.common import MambaLikeEncoder


class BaselineClassifier(nn.Module):
    def __init__(self, in_dim: int, regime_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.enc = MambaLikeEncoder(in_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim + regime_dim, 3)

    def forward(self, x: torch.Tensor, r: torch.Tensor):
        h = self.enc(x)
        return self.head(torch.cat([h, r], dim=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()

    raw = read_market_data(args.csv)
    frame = build_dataset_frame(raw)
    tr, va, te = temporal_split(frame)
    tr, va, te, _, _ = normalize_features(tr, va, te)
    ds = SequenceDataset(tr)

    sampler = WeightedRandomSampler(weights=ds.weights[ds.seq_len - 1 :], num_samples=len(ds), replacement=True)
    dl = DataLoader(ds, batch_size=256, sampler=sampler)

    model = BaselineClassifier(len(INPUT_FEATURES), len(REGIME_FEATURES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    class_counts = torch.bincount(torch.tensor(tr["label"].values), minlength=3).float().clamp_min(1)
    class_w = (1.0 / (3.0 * class_counts))
    class_w = class_w / class_w.sum()
    loss_fn = nn.CrossEntropyLoss(weight=class_w)

    model.train()
    for _ in range(args.epochs):
        for b in dl:
            opt.zero_grad()
            logits = model(b["x"].float(), b["r"].float())
            loss = loss_fn(logits, b["label"].long())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


if __name__ == "__main__":
    main()
