"""Score -> P(match) calibration (Platt/logistic on logit-transformed score), fitted on DEV networks only."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression


def _x(s):
    s = np.clip(np.asarray(s, float), 1e-4, 1 - 1e-4)
    return np.log(s / (1 - s)).reshape(-1, 1)


class Calibrator:
    def __init__(self):
        self.lr = LogisticRegression(C=1.0)

    def fit(self, scores, labels):
        self.lr.fit(_x(scores), np.asarray(labels, int))
        return self

    def __call__(self, M):
        M = np.asarray(M, float)
        return self.lr.predict_proba(_x(M.ravel()))[:, 1].reshape(M.shape)

    def params(self):
        return {"coef": float(self.lr.coef_[0, 0]), "intercept": float(self.lr.intercept_[0])}


def bayes_update(p, match: bool, eps: float):
    """Posterior after a verdict from an oracle with symmetric error rate eps."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    lo = np.log(p / (1 - p)) + (1 if match else -1) * np.log((1 - eps) / eps)
    return float(1 / (1 + np.exp(-lo)))
