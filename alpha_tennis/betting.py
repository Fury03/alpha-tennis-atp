"""Vig removal, edge, fractional Kelly and hypothetical PnL."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EDGE_THRESHOLD, KELLY_FRAC


def vig_free(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Implied probabilities of a two-way market with the margin removed
    proportionally: p_i = (1/o_i) / (1/o_a + 1/o_b)."""
    if pd.isna(odds_a) or pd.isna(odds_b) or odds_a <= 1.0 or odds_b <= 1.0:
        return (np.nan, np.nan)
    ia, ib = 1.0 / odds_a, 1.0 / odds_b
    return (ia / (ia + ib), ib / (ia + ib))


def kelly_fraction(p_model: float, odds: float, fraction: float = KELLY_FRAC) -> float:
    """Fractional Kelly stake as a share of bankroll.
    Full Kelly = (p*o - 1) / (o - 1); a negative value means no bet."""
    if pd.isna(odds) or pd.isna(p_model) or odds <= 1.0:
        return 0.0
    full = (p_model * odds - 1.0) / (odds - 1.0)
    return max(0.0, full * fraction)


def choose_bet(p_a_model: float, odds_a: float, odds_b: float,
               edge_threshold: float = EDGE_THRESHOLD,
               min_odds: float = 1.0, max_odds: float = np.inf) -> dict | None:
    """Return the bet on whichever side has edge >= threshold, or None.

    In a vig-free two-way market edge_b == -edge_a, so at most one side can
    clear a positive threshold.
    """
    pa_m, _ = vig_free(odds_a, odds_b)
    if pd.isna(pa_m) or pd.isna(p_a_model):
        return None
    edge_a = p_a_model - pa_m
    if edge_a >= 0:
        side, odds, edge, p = "A", odds_a, edge_a, p_a_model
    else:
        side, odds, edge, p = "B", odds_b, -edge_a, 1 - p_a_model
    if edge < edge_threshold or not (min_odds <= odds <= max_odds):
        return None
    return {"bet_side": side, "bet_odds": odds, "bet_edge": edge,
            "bet_p_model": p, "stake_frac": kelly_fraction(p, odds)}


def compute_edges(log: pd.DataFrame, prob_col: str = "p_model",
                  edge_threshold: float = EDGE_THRESHOLD) -> pd.DataFrame:
    """Add market probability, edge, bet and PnL columns to a prediction log
    that already has odds_a / odds_b / a_won."""
    out = log.copy()
    p_market, edge_a, bets = [], [], []
    for p, oa, ob in zip(out[prob_col], out["odds_a"], out["odds_b"]):
        pa_m, _ = vig_free(oa, ob)
        p_market.append(pa_m)
        edge_a.append(p - pa_m if not pd.isna(pa_m) else np.nan)
        bets.append(choose_bet(p, oa, ob, edge_threshold))

    out["p_market"] = p_market
    out["edge_a"] = edge_a
    for col in ["bet_side", "bet_odds", "bet_edge", "bet_p_model", "stake_frac"]:
        out[col] = [b[col] if b else (None if col == "bet_side" else np.nan) for b in bets]
    out["stake_frac"] = out["stake_frac"].fillna(0.0)

    won = np.where(out["bet_side"] == "A", out["a_won"] == 1,
                   np.where(out["bet_side"] == "B", out["a_won"] == 0, False))
    out["pnl_units"] = np.where(
        out["bet_side"].isna(), 0.0,
        np.where(won, out["stake_frac"] * (out["bet_odds"] - 1.0), -out["stake_frac"]))
    return out


def bootstrap_roi_ci(stakes, pnls, n_boot: int = 2000, seed: int = 0,
                     level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for ROI = sum(pnl) / sum(stake).
    Resamples whole bets. If the interval contains 0, the backtest has not
    shown an edge, whatever the point estimate says."""
    stakes, pnls = np.asarray(stakes, float), np.asarray(pnls, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stakes), size=(n_boot, len(stakes)))
    s = stakes[idx].sum(axis=1)
    rois = np.divide(pnls[idx].sum(axis=1), s, out=np.zeros(n_boot), where=s > 0)
    lo, hi = np.quantile(rois, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def summarize_bets(log: pd.DataFrame) -> dict:
    bets = log[log["bet_side"].notna()]
    if bets.empty:
        return {"n_bets": 0}
    staked = bets["stake_frac"].sum()
    pnl = bets["pnl_units"].sum()
    lo, hi = bootstrap_roi_ci(bets["stake_frac"], bets["pnl_units"])
    return {
        "roi_ci95_low": lo,
        "roi_ci95_high": hi,
        "n_bets": int(len(bets)),
        "win_rate": float((bets["pnl_units"] > 0).mean()),
        "mean_edge": float(bets["bet_edge"].mean()),
        "mean_odds": float(bets["bet_odds"].mean()),
        "total_staked": float(staked),
        "total_pnl": float(pnl),
        "roi": float(pnl / staked) if staked > 0 else 0.0,
    }
