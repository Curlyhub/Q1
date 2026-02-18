from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, precision_recall_curve


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))


def pr_curve_binary(y_true: np.ndarray, y_score: np.ndarray, positive_label: int):
    yt = (y_true == positive_label).astype(np.int32)
    return precision_recall_curve(yt, y_score)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        acc = (pred[m] == y_true[m]).mean()
        c = conf[m].mean()
        ece += (m.sum() / len(y_true)) * abs(acc - c)
    return float(ece)


def multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    n, k = probs.shape
    onehot = np.zeros((n, k), dtype=np.float32)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def pit_values(samples: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    # samples: [N, S]
    return (samples <= y_true[:, None]).mean(axis=1)


def binary_brier_from_class(probs: np.ndarray, y_true: np.ndarray, class_idx: int) -> float:
    yt = (y_true == class_idx).astype(np.int32)
    return float(brier_score_loss(yt, probs[:, class_idx]))
