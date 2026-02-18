from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def compute_handcrafted_phi(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["rolling_vol"] = df["basis_bps"].rolling(20, min_periods=2).std().fillna(0.0)
    out["rolling_kurt"] = df["basis_bps"].rolling(50, min_periods=5).kurt().fillna(0.0)
    out["drawdown"] = df["basis_bps"].rolling(20, min_periods=1).max() - df["basis_bps"]
    out["acf_lag1"] = df["basis_bps"].rolling(50, min_periods=3).corr(df["basis_bps"].shift(1)).fillna(0.0)
    out["hurst"] = 0.5 + np.tanh(df["basis_momentum_20"].fillna(0.0) / 50.0) * 0.25
    p90 = df["spot_spread_bps"].rolling(500, min_periods=20).quantile(0.9).replace(0.0, 1.0).fillna(1.0)
    out["spread_stress"] = (df["spot_spread_bps"] / p90).fillna(0.0)
    out["funding_sign"] = np.sign(df["funding_rate"].fillna(0.0))
    return out.fillna(0.0)


class ClassicalGate:
    def __init__(self, model: str = "rf"):
        self.model = RandomForestClassifier(n_estimators=200, random_state=42) if model == "rf" else LogisticRegression(max_iter=2000)

    def fit(self, phi: np.ndarray, y: np.ndarray):
        self.model.fit(phi, y)
        return self

    def predict_proba(self, phi: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(phi)
