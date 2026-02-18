from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

INPUT_FEATURES = [
    "basis_bps",
    "basis_ma_20",
    "basis_ma_50",
    "basis_ma_100",
    "basis_std_20",
    "basis_std_50",
    "basis_momentum_10",
    "basis_momentum_20",
    "perp_spread_bps",
    "spot_spread_bps",
    "impact_bps",
    "funding_rate",
    "pyth_conf_bps",
    "log_return",
    "volatility_20",
]

REGIME_FEATURES = [
    "volatility_regime",
    "spread_regime",
    "funding_regime",
    "volume_regime",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
]


@dataclass(slots=True)
class LabelConfig:
    pred_horizon: int = 10
    threshold_bps: float = 25.0


def _percentile_rank(series: pd.Series, window: int) -> pd.Series:
    def _rank(window_values: np.ndarray) -> float:
        if len(window_values) == 0:
            return 0.0
        current = window_values[-1]
        return float((window_values <= current).sum()) / float(len(window_values))

    return series.rolling(window=window, min_periods=10).apply(_rank, raw=True).fillna(0.5)


def compute_derived_quantities(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["spot_mid"] = (out["spot_buy"] + out["spot_sell"]) / 2.0
    out["basis_bps"] = (out["perp_mark"] - out["spot_mid"]) / out["perp_mark"] * 10_000.0
    out["perp_spread_bps"] = (out["perp_spread"].fillna(0.0) / out["perp_mark"]) * 10_000.0
    out["spot_spread_bps"] = ((out["spot_buy"] - out["spot_sell"]) / out["spot_mid"]) * 10_000.0
    out["funding_rate"] = out.get("funding_rate_8h", 0.0)
    out["funding_rate"] = out["funding_rate"].fillna(0.0)
    out["pyth_conf_bps"] = (out.get("pyth_conf", 0.0).fillna(0.0) / out["perp_mark"]) * 10_000.0
    out["log_return"] = np.log(out["perp_mark"] / out["perp_mark"].shift(1)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    out = compute_derived_quantities(df)
    out["basis_ma_20"] = out["basis_bps"].rolling(20, min_periods=1).mean()
    out["basis_ma_50"] = out["basis_bps"].rolling(50, min_periods=1).mean()
    out["basis_ma_100"] = out["basis_bps"].rolling(100, min_periods=1).mean()
    out["basis_std_20"] = out["basis_bps"].rolling(20, min_periods=2).std().fillna(0.0)
    out["basis_std_50"] = out["basis_bps"].rolling(50, min_periods=2).std().fillna(0.0)
    out["basis_momentum_10"] = out["basis_bps"] - out["basis_bps"].shift(10)
    out["basis_momentum_20"] = out["basis_bps"] - out["basis_bps"].shift(20)
    out["basis_momentum_10"] = out["basis_momentum_10"].fillna(0.0)
    out["basis_momentum_20"] = out["basis_momentum_20"].fillna(0.0)
    out["volatility_20"] = out["basis_std_20"]
    for col in INPUT_FEATURES:
        out[col] = out[col].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def compute_regime_features(df: pd.DataFrame, percentile_window: int = 500, funding_scale: float = 760.0) -> pd.DataFrame:
    out = df.copy()
    out["volatility_regime"] = _percentile_rank(out["basis_std_20"], percentile_window)
    out["spread_regime"] = _percentile_rank(out["spot_spread_bps"], percentile_window)
    out["funding_regime"] = np.tanh(out["funding_rate"] * funding_scale)
    out["volume_regime"] = (out["spot_spread_bps"] - out["spot_spread_bps"].shift(10)).abs().fillna(0.0)

    timestamp = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    hours = timestamp.dt.hour.fillna(0).astype(int)
    days = timestamp.dt.dayofweek.fillna(0).astype(int)

    out["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    out["day_sin"] = np.sin(2 * np.pi * days / 7.0)
    out["day_cos"] = np.cos(2 * np.pi * days / 7.0)

    for col in REGIME_FEATURES:
        out[col] = out[col].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def compute_trading_labels(df: pd.DataFrame, config: LabelConfig | None = None) -> pd.DataFrame:
    cfg = config or LabelConfig()
    out = df.copy()
    out["delta_h"] = out["basis_bps"].shift(-cfg.pred_horizon) - out["basis_bps"]

    delta = out["delta_h"].fillna(0.0)
    labels = np.zeros(len(out), dtype=np.int64)
    labels[delta >= cfg.threshold_bps] = 1
    labels[delta <= -cfg.threshold_bps] = 2
    out["label"] = labels
    return out


def compute_regime_sampling_weights(basis_abs: Iterable[float]) -> np.ndarray:
    basis_abs = np.abs(np.asarray(list(basis_abs), dtype=np.float32))
    w = np.ones_like(basis_abs)
    w[basis_abs <= 2.0] = 0.5
    w[(basis_abs > 2.0) & (basis_abs <= 5.0)] = 1.0
    w[(basis_abs > 5.0) & (basis_abs <= 15.0)] = 4.0
    w[basis_abs > 15.0] = 8.0
    return w
