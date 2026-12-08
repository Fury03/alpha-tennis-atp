"""Loading, cleaning and ordering Sackmann match data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import LOWER_TIER_FILE, MIN_ITF_LEVEL, PANDEMIC_END, PANDEMIC_START, ROUND_ORDER

REQUIRED_COLUMNS = ["tourney_date", "winner_name", "loser_name", "surface"]


def load_sackmann(tour: str = "atp",
                  years: range = range(2015, 2027),
                  data_dir: str | Path = ".",
                  include_qual_chall: bool = True,
                  verbose: bool = True) -> pd.DataFrame:
    """Load per-year Sackmann CSVs: main tour plus (by default) the second
    tier: qual_chall for ATP, qual_itf for WTA.

    Men's Futures and women's ITF events below MIN_ITF_LEVEL are excluded:
    noisy data and no liquid betting market.
    """
    patterns = [f"{tour}_matches_{{y}}.csv"]
    if include_qual_chall:
        patterns.append(f"{tour}_matches_{LOWER_TIER_FILE.get(tour, 'qual_chall')}_{{y}}.csv")

    frames = []
    for y in years:
        for pat in patterns:
            path = Path(data_dir) / pat.format(y=y)
            if path.exists():
                frames.append(pd.read_csv(path, low_memory=False))
            elif verbose:
                print(f"[warn] missing {path}, skipping")

    if not frames:
        raise FileNotFoundError(f"No {tour}_matches_*.csv files in {data_dir}")

    df = pd.concat(frames, ignore_index=True)
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str),
                                        format="%Y%m%d", errors="coerce")
    df = drop_small_itf(df)
    return df.drop_duplicates(subset=["tourney_date", "winner_name", "loser_name"])


def drop_small_itf(df: pd.DataFrame, min_level: int = MIN_ITF_LEVEL) -> pd.DataFrame:
    """Drop ITF events whose prize level (numeric tourney_level, e.g. '15',
    '25', '50+H') is below min_level. Letter levels are kept."""
    if "tourney_level" not in df.columns:
        return df
    prize = pd.to_numeric(df["tourney_level"].astype(str).str.extract(r"^(\d+)")[0],
                          errors="coerce")
    return df[~(prize < min_level)]


def clean_matches(matches: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Drop rows that would corrupt the rating signal.

    - missing date / names / surface
    - retirements, walkovers, defaults (the loser didn't really lose)
    - the 2020 pandemic window
    Then sort into true playing order (see `sort_chronologically`).
    """
    n0 = len(matches)
    df = matches.dropna(subset=REQUIRED_COLUMNS)

    if "score" in df.columns:
        score = df["score"].astype(str)
        bad = score.str.contains(r"RET|W/O|DEF|Walkover", case=False, na=False)
        df = df[~bad]

    in_pandemic = (df["tourney_date"] >= PANDEMIC_START) & (df["tourney_date"] <= PANDEMIC_END)
    df = df[~in_pandemic]

    if verbose:
        print(f"[clean] kept {len(df):,}/{n0:,} matches after filtering")
    return sort_chronologically(df)


def sort_chronologically(matches: pd.DataFrame) -> pd.DataFrame:
    """Order by tournament date, then tournament, then round.

    The May version sorted on tourney_date alone. Because every match in a
    tournament shares that date, the order inside an event was whatever the
    CSV happened to hold. The sort was not stable, so a final could be
    processed before its semi-finals. Round order fixes that.
    """
    df = matches.copy()
    df["_round_ord"] = df["round"].map(ROUND_ORDER).fillna(4) if "round" in df.columns else 0
    keys = ["tourney_date"]
    if "tourney_id" in df.columns:
        keys.append("tourney_id")
    keys.append("_round_ord")
    if "match_num" in df.columns:
        keys.append("match_num")
    df = df.sort_values(keys, kind="mergesort").drop(columns="_round_ord")
    return df.reset_index(drop=True)


def symmetrize(matches: pd.DataFrame) -> pd.DataFrame:
    """Relabel winner/loser as player_a/player_b in alphabetical order.

    Sackmann rows are always (winner, loser). If you predicted P(column 1
    wins) you would be right 100% of the time without knowing anything.
    Alphabetical framing makes the label independent of the outcome.
    Adds: player_a, player_b, a_won, and (when present) rank_a, rank_b.
    """
    df = matches.copy()
    a_is_winner = (df["winner_name"] < df["loser_name"]).to_numpy()
    df["player_a"] = np.where(a_is_winner, df["winner_name"], df["loser_name"])
    df["player_b"] = np.where(a_is_winner, df["loser_name"], df["winner_name"])
    df["a_won"] = a_is_winner.astype(int)
    if {"winner_rank", "loser_rank"} <= set(df.columns):
        df["rank_a"] = np.where(a_is_winner, df["winner_rank"], df["loser_rank"])
        df["rank_b"] = np.where(a_is_winner, df["loser_rank"], df["winner_rank"])
    return df
