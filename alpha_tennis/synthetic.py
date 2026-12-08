"""Synthetic Sackmann-shaped data with KNOWN true win probabilities.

Used by the tests and by `scripts/backtest.py --demo`. Because the true
probability of every match is known, we can check things real data can't
show: that the model learns real skill, that surface ratings pick up surface
specialists, and that the pipeline has no look-ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FIRST = ["Adam", "Boris", "Carlos", "Diego", "Emil", "Felix", "Goran", "Hugo",
         "Ivan", "Jan", "Karl", "Luca", "Marco", "Nico", "Oscar", "Pablo"]
LAST = ["Abel", "Brandt", "Costa", "Dimitrov", "Engel", "Faria", "Garin", "Holm",
        "Ilic", "Jensen", "Kovac", "Lopez", "Moreau", "Novak", "Olsen", "Petrov",
        "Quinn", "Rossi", "Silva", "Tanaka", "Ulrich", "Varga", "Weber", "Young"]
SURFACES = ["Hard", "Clay", "Grass"]
SURFACE_PROBS = [0.55, 0.33, 0.12]
ROUNDS = {32: ["R32", "R16", "QF", "SF", "F"], 16: ["R16", "QF", "SF", "F"]}


def make_players(n: int, rng: np.random.Generator) -> pd.DataFrame:
    names = [f"{FIRST[i % len(FIRST)]} {LAST[i // len(FIRST) % len(LAST)]}{'' if i < len(FIRST) * len(LAST) else i}"
             for i in range(n)]
    base = rng.normal(0, 1.0, n)
    return pd.DataFrame({
        "name": names,
        "Hard": base + rng.normal(0, 0.3, n),
        "Clay": base + rng.normal(0, 0.6, n),   # clay specialists exist
        "Grass": base + rng.normal(0, 0.5, n),
        "base": base,
    }).set_index("name")


def generate_matches(n_players: int = 96, start: str = "2018-01-01", weeks: int = 260,
                     seed: int = 7) -> pd.DataFrame:
    """One tournament per week. Returns Sackmann-like rows plus p_true_winner."""
    rng = np.random.default_rng(seed)
    players = make_players(n_players, rng)
    names = players.index.to_numpy()
    true_rank = players["base"].rank(ascending=False).to_numpy()
    rows = []
    for wk in range(weeks):
        date = pd.Timestamp(start) + pd.Timedelta(weeks=wk)
        surface = rng.choice(SURFACES, p=SURFACE_PROBS)
        draw_size = 32 if wk % 3 else 16
        level = "A" if draw_size == 32 else "C"
        entrants = list(rng.choice(names, size=draw_size, replace=False))
        tid = f"{date.year}-{wk:04d}"
        match_num = 0
        for rnd in ROUNDS[draw_size]:
            nxt = []
            for i in range(0, len(entrants), 2):
                a, b = entrants[i], entrants[i + 1]
                diff = players.at[a, surface] - players.at[b, surface]
                p_a = 1.0 / (1.0 + np.exp(-diff))
                a_wins = rng.random() < p_a
                w, l = (a, b) if a_wins else (b, a)
                p_w = p_a if a_wins else 1 - p_a
                ia, il = np.where(names == w)[0][0], np.where(names == l)[0][0]
                match_num += 1
                rows.append({
                    "tourney_id": tid, "tourney_name": f"Event {wk}",
                    "tourney_date": int(date.strftime("%Y%m%d")),
                    "tourney_level": level, "surface": surface, "round": rnd,
                    "match_num": match_num, "winner_name": w, "loser_name": l,
                    "winner_rank": max(1, int(true_rank[ia] + rng.normal(0, 8))),
                    "loser_rank": max(1, int(true_rank[il] + rng.normal(0, 8))),
                    "score": "6-4 3-1 RET" if rng.random() < 0.02 else "6-4 6-4",
                    "p_true_winner": p_w,
                })
                nxt.append(w)
            entrants = nxt
    df = pd.DataFrame(rows)
    # Shuffle row order WITHIN each tournament so tests prove the sort works.
    return (df.sample(frac=1, random_state=seed)
              .sort_values("tourney_id", kind="mergesort")
              .reset_index(drop=True))


def to_tennis_data_name(name: str) -> str:
    """'Carlos Costa' -> 'Costa C.' (tennis-data.co.uk style)."""
    first, *rest = name.split()
    return f"{' '.join(rest)} {first[0]}."


def generate_odds(matches: pd.DataFrame, margin: float = 0.03, noise: float = 0.03,
                  seed: int = 11) -> pd.DataFrame:
    """Closing odds from a sharp-ish book: true prob + small noise + margin.
    Dates are spread across the tournament week like real match dates."""
    rng = np.random.default_rng(seed)
    out = []
    round_day = {"R32": 1, "R16": 2, "QF": 4, "SF": 5, "F": 6}
    for r in matches.itertuples():
        p = float(np.clip(r.p_true_winner + rng.normal(0, noise), 0.03, 0.97))
        start = pd.to_datetime(str(r.tourney_date), format="%Y%m%d")
        out.append({
            "Date": (start + pd.Timedelta(days=round_day.get(r.round, 0))).strftime("%d/%m/%Y"),
            "Winner": to_tennis_data_name(r.winner_name),
            "Loser": to_tennis_data_name(r.loser_name),
            "PSW": round(1 / (p * (1 + margin)), 3),
            "PSL": round(1 / ((1 - p) * (1 + margin)), 3),
        })
    return pd.DataFrame(out)
