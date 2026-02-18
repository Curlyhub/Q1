from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


class OODDetector:
    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.iso = IsolationForest(contamination=contamination, random_state=random_state)
        self.calibration_scores: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray):
        self.iso.fit(embeddings)
        return self

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        # higher means more ood
        return -self.iso.score_samples(embeddings)

    def calibrate_conformal(self, embeddings: np.ndarray):
        self.calibration_scores = self.score(embeddings)

    def conformal_pvalue(self, embeddings: np.ndarray) -> np.ndarray:
        if self.calibration_scores is None:
            raise RuntimeError("call calibrate_conformal first")
        s = self.score(embeddings)
        return np.array([(self.calibration_scores >= v).mean() for v in s], dtype=np.float32)
