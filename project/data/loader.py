from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from project.data.features import (
    INPUT_FEATURES,
    REGIME_FEATURES,
    compute_features,
    compute_regime_features,
    compute_regime_sampling_weights,
    compute_trading_labels,
)


@dataclass(slots=True)
class SplitConfig:
    train_frac: float = 0.70
    val_frac: float = 0.15


@dataclass(slots=True)
class SequenceConfig:
    seq_len: int = 100


def read_market_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported format: {path.suffix}")


def filter_slot_synced(df: pd.DataFrame, max_slot_diff: int = 1) -> pd.DataFrame:
    if "slot_diff" not in df.columns:
        return df
    return df[df["slot_diff"].abs() <= max_slot_diff].copy()


def temporal_split(df: pd.DataFrame, cfg: SplitConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = cfg or SplitConfig()
    n = len(df)
    i_train = int(n * cfg.train_frac)
    i_val = int(n * (cfg.train_frac + cfg.val_frac))
    return df.iloc[:i_train].copy(), df.iloc[i_train:i_val].copy(), df.iloc[i_val:].copy()


def normalize_features(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, clip_sigma: float = 5.0):
    mu = train[INPUT_FEATURES].mean()
    sigma = train[INPUT_FEATURES].std().replace(0.0, 1.0)

    def _norm(split: pd.DataFrame) -> pd.DataFrame:
        out = split.copy()
        clipped = out[INPUT_FEATURES].clip(lower=mu - clip_sigma * sigma, upper=mu + clip_sigma * sigma, axis=1)
        out.loc[:, INPUT_FEATURES] = (clipped - mu) / sigma
        return out

    return _norm(train), _norm(val), _norm(test), mu, sigma


def build_dataset_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = compute_features(raw)
    df = compute_regime_features(df)
    df = compute_trading_labels(df)
    return df


class SequenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, seq_len: int = 100):
        self.seq_len = seq_len
        self.frame = frame.reset_index(drop=True)
        self.x = self.frame[INPUT_FEATURES].to_numpy(np.float32)
        self.r = self.frame[REGIME_FEATURES].to_numpy(np.float32)
        self.delta = self.frame["delta_h"].to_numpy(np.float32)
        self.label = self.frame["label"].to_numpy(np.int64)
        self.weights = compute_regime_sampling_weights(self.frame["basis_bps"].to_numpy())

    def __len__(self) -> int:
        return max(0, len(self.frame) - self.seq_len)

    def __getitem__(self, idx: int):
        end = idx + self.seq_len
        return {
            "x": torch.from_numpy(self.x[idx:end]),
            "r": torch.from_numpy(self.r[end - 1]),
            "delta_h": torch.tensor(self.delta[end - 1]),
            "label": torch.tensor(self.label[end - 1]),
            "weight": torch.tensor(self.weights[end - 1]),
        }
