"""Walk-forward evaluation with a chronological train / validation / test split.

Timeline (default: 12 months validation, 6 months test):

    |------------ train ------------|---- validation ----|-- test --|
    ratings warm up, nothing scored   pick hyperparameters  scored ONCE

Ratings keep updating through validation and test, because that is what
happens in live use: yesterday's results feed today's prediction. Only the
hyperparameter CHOICE is frozen at the end of validation. Every prediction
is made from ratings as they stood before the match, so there is no
look-ahead.

The May version had a single 6-month test window and no validation window.
The defaults (K=24/32, weight 0.7) were chosen by hand, so there was no
leakage then. But any tuning against that window would have leaked, and
this split is what makes tuning legitimate.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .config import DEFAULT_PARAMS, SURFACE_MAP, TUNING_GRID, EloParams
from .elo import EloEngine
from .metrics import brier_score


def assign_splits(dates: pd.Series, val_months: int = 12, test_months: int = 6) -> pd.Series:
    """Label each date 'train', 'val' or 'test' by position on the timeline."""
    dates = pd.to_datetime(dates)
    test_start = dates.max() - pd.DateOffset(months=test_months)
    val_start = test_start - pd.DateOffset(months=val_months)
    split = np.where(dates > test_start, "test", np.where(dates > val_start, "val", "train"))
    return pd.Series(split, index=dates.index, name="split")


def walk_forward(sym: pd.DataFrame, params: EloParams = DEFAULT_PARAMS) -> pd.DataFrame:
    """Run Elo through every match in order, recording PRE-match ratings.

    `sym` must be cleaned, chronologically sorted and symmetrized.
    Returns one row per match with both raw ratings for each player, so any
    surface_weight can be applied afterwards without re-running (the weight
    only affects prediction, never updates).
    """
    engine = EloEngine(params)
    n = len(sym)
    ra_o, rb_o, ra_s, rb_s = (np.empty(n) for _ in range(4))
    na, nb = np.empty(n, dtype=int), np.empty(n, dtype=int)

    cols = zip(sym["player_a"], sym["player_b"], sym["surface"],
               sym["winner_name"], sym["loser_name"])
    for i, (a, b, surface, w, l) in enumerate(cols):
        key = SURFACE_MAP.get(surface, "hard")
        pa, pb = engine._get(a), engine._get(b)
        ra_o[i], rb_o[i] = pa.overall, pb.overall
        ra_s[i], rb_s[i] = pa.get_surface(key), pb.get_surface(key)
        na[i], nb[i] = pa.n_matches, pb.n_matches
        engine.update(w, l, surface)  # result applied only AFTER recording

    return pd.DataFrame({
        "ra_overall": ra_o, "rb_overall": rb_o,
        "ra_surface": ra_s, "rb_surface": rb_s,
        "n_prior_a": na, "n_prior_b": nb,
    }, index=sym.index)


def blend_probability(states: pd.DataFrame, surface_weight: float) -> np.ndarray:
    w = surface_weight
    ra = w * states["ra_surface"] + (1 - w) * states["ra_overall"]
    rb = w * states["rb_surface"] + (1 - w) * states["rb_overall"]
    return (1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))).to_numpy()


def tune(sym: pd.DataFrame, score_mask: np.ndarray, grid: dict = TUNING_GRID,
         start_elo: float = 1500.0, verbose: bool = True) -> pd.DataFrame:
    """Grid search scored by Brier on rows where score_mask is True
    (the validation window). Returns every combination, best first."""
    y = sym.loc[score_mask, "a_won"].to_numpy()
    results = []
    for k_o, k_s in itertools.product(grid["k_overall"], grid["k_surface"]):
        states = walk_forward(sym, EloParams(k_o, k_s, 0.7, start_elo))
        for w in grid["surface_weight"]:
            p = blend_probability(states.loc[score_mask], w)
            results.append({"k_overall": k_o, "k_surface": k_s,
                            "surface_weight": w, "val_brier": brier_score(p, y)})
        if verbose:
            best = min(r["val_brier"] for r in results[-len(grid["surface_weight"]):])
            print(f"[tune] k_overall={k_o:>4} k_surface={k_s:>4}  best val Brier={best:.4f}")
    return pd.DataFrame(results).sort_values("val_brier").reset_index(drop=True)
