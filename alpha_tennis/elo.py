"""Surface-weighted Elo with two independent update streams."""

from __future__ import annotations

from dataclasses import dataclass

from .config import DEFAULT_PARAMS, SURFACE_MAP, EloParams


def expected_score(ra: float, rb: float) -> float:
    """Elo expected score of A against B: 1 / (1 + 10^((Rb - Ra) / 400))."""
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def surface_key(surface: str) -> str:
    return SURFACE_MAP.get(surface, "hard")


@dataclass
class PlayerRating:
    overall: float = 1500.0
    hard: float = 1500.0
    clay: float = 1500.0
    grass: float = 1500.0
    n_matches: int = 0

    def get_surface(self, key: str) -> float:
        return getattr(self, key)

    def set_surface(self, key: str, value: float) -> None:
        setattr(self, key, value)


class EloEngine:
    """Overall and per-surface ratings for every player.

    The two streams are updated INDEPENDENTLY, each with its own expected
    score. A clay match moves clay ratings and overall ratings, never hard or
    grass ratings. That keeps a clay specialist's clay strength from leaking
    into their hard-court number.
    """

    def __init__(self, params: EloParams = DEFAULT_PARAMS) -> None:
        self.params = params
        self.ratings: dict[str, PlayerRating] = {}

    def _get(self, name: str) -> PlayerRating:
        if name not in self.ratings:
            s = self.params.start_elo
            self.ratings[name] = PlayerRating(s, s, s, s, 0)
        return self.ratings[name]

    def effective_rating(self, name: str, surface: str) -> float:
        """Blended rating, used for prediction only (never for updates)."""
        r = self._get(name)
        w = self.params.surface_weight
        return w * r.get_surface(surface_key(surface)) + (1 - w) * r.overall

    def predict(self, player_a: str, player_b: str, surface: str) -> float:
        """P(player_a beats player_b) on this surface, from current ratings."""
        return expected_score(self.effective_rating(player_a, surface),
                              self.effective_rating(player_b, surface))

    def update(self, winner: str, loser: str, surface: str) -> None:
        """Post-match update. Zero-sum within each stream."""
        rw, rl = self._get(winner), self._get(loser)
        key = surface_key(surface)
        p = self.params

        ew = expected_score(rw.overall, rl.overall)
        delta = p.k_overall * (1.0 - ew)
        rw.overall += delta
        rl.overall -= delta

        rw_s, rl_s = rw.get_surface(key), rl.get_surface(key)
        ew_s = expected_score(rw_s, rl_s)
        delta_s = p.k_surface * (1.0 - ew_s)
        rw.set_surface(key, rw_s + delta_s)
        rl.set_surface(key, rl_s - delta_s)

        rw.n_matches += 1
        rl.n_matches += 1

    def to_dict(self) -> dict:
        """Plain-dict state for saving. Avoids pickling classes, so a saved
        file keeps loading after the code is refactored."""
        return {
            "params": self.params.as_dict(),
            "ratings": {n: vars(r).copy() for n, r in self.ratings.items()},
        }

    @classmethod
    def from_dict(cls, state: dict) -> "EloEngine":
        engine = cls(EloParams(**state["params"]))
        engine.ratings = {n: PlayerRating(**r) for n, r in state["ratings"].items()}
        return engine
