"""Men vs women: like-for-like comparison of predictability and model skill.

Headline Brier scores are not comparable between tours. The test sets hold
different mixes of events (men: many Challengers; women: ITF events), and
men's Slams are best-of-5, which makes favourites much safer. Everything
here is broken down so the comparisons line up.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .backtest import assign_splits, blend_probability, tune, walk_forward
from .baselines import RankLogistic, rank_feature
from .config import EloParams
from .data import clean_matches, load_sackmann, symmetrize
from .metrics import brier_score

# Common tier names across tours. ATP "A" covers both 250 and 500 events.
TIERS = ["Slam", "1000", "250/500", "Challenger/125", "ITF $60k+", "Qualifying", "Other"]


def tier(level: str, round_: str, tour: str) -> str:
    level, round_ = str(level), str(round_)
    if re.fullmatch(r"Q\d", round_):  # Q1-Q4; NOT "QF" (quarter-final)
        return "Qualifying"
    if level == "G":
        return "Slam"
    if level in ("M", "PM"):
        return "1000"
    if level in ("A", "P", "I"):
        return "250/500"
    if level == "C":
        return "Challenger/125"
    if level[:1].isdigit():
        return "ITF $60k+"
    return "Other"


def gap_bucket(gap: pd.Series) -> pd.Series:
    """Bucket the absolute pre-match Elo gap (effective ratings)."""
    bins = [0, 25, 50, 100, 150, 200, 300, 2000]
    labels = ["0-25", "25-50", "50-100", "100-150", "150-200", "200-300", "300+"]
    return pd.cut(gap.abs(), bins=bins, labels=labels, include_lowest=True)


def build_tour_frame(tour: str, data_dir: str, years: range,
                     val_months: int = 12, test_months: int = 6,
                     grid: dict | None = None) -> tuple[pd.DataFrame, EloParams]:
    """Tune on validation, then return every TEST match with predictions
    and the columns needed for breakdowns."""
    m = symmetrize(clean_matches(load_sackmann(tour, years, data_dir, verbose=False),
                                 verbose=False))
    m["split"] = assign_splits(m["tourney_date"], val_months, test_months)
    val = (m["split"] == "val").to_numpy()
    res = tune(m, val, **({"grid": grid} if grid else {}), verbose=False)
    best = res.iloc[0]
    params = EloParams(float(best.k_overall), float(best.k_surface), float(best.surface_weight))

    states = walk_forward(m, params)
    w = params.surface_weight
    ra = w * states["ra_surface"] + (1 - w) * states["ra_overall"]
    rb = w * states["rb_surface"] + (1 - w) * states["rb_overall"]

    x = rank_feature(m["rank_a"], m["rank_b"])
    train = (m["split"] == "train").to_numpy()
    rank_model = RankLogistic().fit(x[train], m.loc[train, "a_won"])

    out = pd.DataFrame({
        "tour": tour.upper(),
        "date": m["tourney_date"],
        "tier": [tier(l, r, tour) for l, r in zip(m["tourney_level"], m["round"])],
        "best_of": pd.to_numeric(m.get("best_of"), errors="coerce"),
        "surface": m["surface"],
        "a_won": m["a_won"],
        "p_elo": blend_probability(states, w),
        "p_rank": rank_model.predict(x),
        "elo_gap": (ra - rb).to_numpy(),
        "rank_a": pd.to_numeric(m["rank_a"], errors="coerce"),
        "rank_b": pd.to_numeric(m["rank_b"], errors="coerce"),
        "n_prior_min": np.minimum(states["n_prior_a"], states["n_prior_b"]),
        "split": m["split"],
    })
    out = out[out["split"] == "test"].drop(columns="split").reset_index(drop=True)
    # Favourite = side the Elo model prefers; did they win?
    out["fav_won"] = np.where(out["p_elo"] >= 0.5, out["a_won"], 1 - out["a_won"])
    # Higher-ranked player lost (both ranked)?
    both = out["rank_a"].notna() & out["rank_b"].notna() & (out["rank_a"] != out["rank_b"])
    a_better = out["rank_a"] < out["rank_b"]
    out["rank_upset"] = np.where(both, np.where(a_better, 1 - out["a_won"], out["a_won"]), np.nan)
    return out, params


def bootstrap_brier_ci(p, y, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(p), size=(n_boot, len(p)))
    b = ((p[idx] - y[idx]) ** 2).mean(axis=1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(lo), float(hi)


def summarize(df: pd.DataFrame, by: list[str], min_n: int = 100) -> pd.DataFrame:
    """Per-group: n, Brier (Elo and rank), Elo skill over rank, favourite win
    rate, ranking-upset rate, mean |Elo gap|."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        if len(g) < min_n:
            continue
        key = key if isinstance(key, tuple) else (key,)
        b_elo, b_rank = brier_score(g["p_elo"], g["a_won"]), brier_score(g["p_rank"], g["a_won"])
        lo, hi = bootstrap_brier_ci(g["p_elo"], g["a_won"])
        rows.append({**dict(zip(by, key)), "n": len(g),
                     "brier_elo": b_elo, "brier_elo_ci": f"{lo:.4f}-{hi:.4f}",
                     "brier_rank": b_rank, "elo_gain_vs_rank": b_rank - b_elo,
                     "fav_win_rate": g["fav_won"].mean(),
                     "rank_upset_rate": g["rank_upset"].mean(),
                     "mean_abs_gap": g["elo_gap"].abs().mean()})
    return pd.DataFrame(rows)


def favourite_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Favourite win rate by Elo-gap bucket. The like-for-like test of 'is one
    tour more random': for the SAME rating gap, how often does the favourite win?"""
    d = df.assign(gap=gap_bucket(df["elo_gap"]))
    return (d.groupby(["tour", "gap"], observed=True)
              .agg(n=("fav_won", "size"), fav_win_rate=("fav_won", "mean"),
                   model_expected=("p_elo", lambda p: np.maximum(p, 1 - p).mean()))
              .reset_index())
