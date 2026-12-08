"""Central configuration. Every tunable number lives here, with the reason for it."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class EloParams:
    """Hyperparameters of the surface-weighted Elo model.

    k_surface > k_overall because a player gets roughly a third as many
    updates on any one surface, so that rating has to move faster to keep up.
    surface_weight blends the two ratings at PREDICTION time only.
    """

    k_overall: float = 24.0
    k_surface: float = 32.0
    surface_weight: float = 0.7
    start_elo: float = 1500.0

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_PARAMS = EloParams()

# Small, deliberate grid searched on the VALIDATION window only.
# Kept small on purpose: a big grid on a short window is how you overfit.
#
# History: the first grid (k_overall up to 32) chose its upper edge on real
# ATP data, a sign the optimum was outside it, so the k_overall range was
# widened. Validation still prefers the largest K, which suggests replacing
# fixed K with a K that shrinks as a player's match count grows.
TUNING_GRID = {
    "k_overall": [24.0, 32.0, 48.0, 64.0],
    "k_surface": [24.0, 32.0, 48.0],
    "surface_weight": [0.0, 0.3, 0.5, 0.7],
}

# Minimum edge over the vig-free market price to log a hypothetical bet.
EDGE_THRESHOLD = 0.03

# Fractional Kelly. Quarter-Kelly because the edge estimate itself is noisy.
KELLY_FRAC = 0.25

# Betting universe: ATP 250/500 ("A") and Challengers ("C").
# Grand Slams (G) and Masters (M) are too sharply priced; D/F are noisy.
ALLOWED_BETTING_LEVELS = frozenset({"A", "C"})

# Per-tour versions. Sackmann's WTA level codes: G = Slam, PM = 1000,
# P = 500, I = 250, C = WTA 125; numbers are ITF prize money in $k.
BETTING_LEVELS = {"atp": frozenset({"A", "C"}), "wta": frozenset({"I", "C"})}

# Second-tier file per tour: Challengers + qualifying (ATP) or
# ITF + WTA 125 + qualifying (WTA).
LOWER_TIER_FILE = {"atp": "qual_chall", "wta": "qual_itf"}

# ITF events below this prize level ($k) are dropped, the women's equivalent
# of leaving out men's Futures: weak fields, thin data, no real market.
MIN_ITF_LEVEL = 60

# Carpet is rare in modern tennis; treat it as hard.
SURFACE_MAP = {"Hard": "hard", "Clay": "clay", "Grass": "grass", "Carpet": "hard"}
SURFACES = ("hard", "clay", "grass")

# Pandemic bubble window: no crowds, odd scheduling, out-of-distribution.
PANDEMIC_START = pd.Timestamp("2020-03-01")
PANDEMIC_END = pd.Timestamp("2020-09-30")

# Round order inside a tournament. Sackmann's tourney_date is the tournament
# START date, so every match of an event shares it; round order is what puts
# a final after its semi-finals.
ROUND_ORDER = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3,
    "RR": 4, "BR": 4,
    "R128": 5, "R64": 6, "R32": 7, "R16": 8,
    "QF": 9, "SF": 10, "F": 11,
}

# tennis-data.co.uk dates each match on the day it was played, Sackmann on the
# tournament start. A match can be played up to ~2 weeks after the start date
# (Slams, 96-draw Masters), so the odds join must search that far forward.
ODDS_DATE_WINDOW_BEFORE = pd.Timedelta(days=1)
ODDS_DATE_WINDOW_AFTER = pd.Timedelta(days=16)
