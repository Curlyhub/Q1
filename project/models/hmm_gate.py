from __future__ import annotations

import numpy as np

try:
    from hmmlearn.hmm import GaussianHMM
except Exception:  # pragma: no cover
    GaussianHMM = None


class HMMGate:
    def __init__(self, n_states: int = 4, covariance_type: str = "full", random_state: int = 42):
        self.n_states = n_states
        self.model = GaussianHMM(n_components=n_states, covariance_type=covariance_type, random_state=random_state) if GaussianHMM else None

    def fit(self, observations: np.ndarray):
        if self.model is None:
            raise RuntimeError("hmmlearn is not installed")
        self.model.fit(observations)
        return self

    def posterior(self, observations: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("hmmlearn is not installed")
        return self.model.predict_proba(observations)
