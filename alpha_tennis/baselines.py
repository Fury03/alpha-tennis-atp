"""Reference models the Elo model has to beat.

If the surface Elo does not beat a ranking-based model, it is not adding
anything a bookmaker's intern couldn't. If it does not get close to the
Pinnacle closing price, there is no betting edge to discuss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

UNRANKED = 2000.0  # Sackmann leaves rank blank for unranked players


def rank_feature(rank_a, rank_b) -> np.ndarray:
    """log(rank_b) - log(rank_a). Positive when player_a is ranked better.
    Logs because the gap between #1 and #10 matters more than #110 vs #120."""
    ra = pd.to_numeric(pd.Series(rank_a), errors="coerce").fillna(UNRANKED).clip(lower=1)
    rb = pd.to_numeric(pd.Series(rank_b), errors="coerce").fillna(UNRANKED).clip(lower=1)
    return (np.log(rb) - np.log(ra)).to_numpy()


class RankLogistic:
    """One-parameter logistic model: P(a wins) = sigmoid(beta * x).

    No intercept: the alphabetical framing means player_a is a random side,
    so at x = 0 the probability should be exactly 0.5. Fitted with Newton's
    method, which converges in a handful of steps for one parameter.
    """

    def __init__(self) -> None:
        self.beta: float | None = None

    def fit(self, x, y, n_iter: int = 50) -> "RankLogistic":
        x, y = np.asarray(x, float), np.asarray(y, float)
        beta = 0.0
        for _ in range(n_iter):
            p = 1.0 / (1.0 + np.exp(-beta * x))
            grad = np.sum((y - p) * x)
            hess = -np.sum(p * (1 - p) * x * x)
            if hess == 0:
                break
            step = grad / hess
            beta -= step
            if abs(step) < 1e-10:
                break
        self.beta = float(beta)
        return self

    def predict(self, x) -> np.ndarray:
        if self.beta is None:
            raise RuntimeError("fit() first")
        return 1.0 / (1.0 + np.exp(-self.beta * np.asarray(x, float)))
