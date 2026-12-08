import json

import pytest

from alpha_tennis.config import EloParams
from alpha_tennis.elo import EloEngine, expected_score


def test_expected_score_basics():
    assert expected_score(1500, 1500) == pytest.approx(0.5)
    assert expected_score(1900, 1500) == pytest.approx(1 / 1.1)  # 400 points = 10:1 odds
    assert expected_score(1600, 1500) + expected_score(1500, 1600) == pytest.approx(1.0)


def test_new_players_are_even():
    assert EloEngine().predict("A", "B", "Hard") == pytest.approx(0.5)


def test_prediction_is_symmetric():
    e = EloEngine()
    for _ in range(5):
        e.update("A", "B", "Clay")
    assert e.predict("A", "B", "Clay") + e.predict("B", "A", "Clay") == pytest.approx(1.0)


def test_updates_are_zero_sum_per_stream():
    e = EloEngine()
    e.update("A", "B", "Clay")
    a, b = e.ratings["A"], e.ratings["B"]
    assert a.overall + b.overall == pytest.approx(3000)
    assert a.clay + b.clay == pytest.approx(3000)


def test_first_update_moves_by_half_k():
    p = EloParams(k_overall=24, k_surface=32)
    e = EloEngine(p)
    e.update("A", "B", "Clay")
    assert e.ratings["A"].overall == pytest.approx(1500 + 12)
    assert e.ratings["A"].clay == pytest.approx(1500 + 16)


def test_clay_match_does_not_touch_other_surfaces():
    e = EloEngine()
    e.update("A", "B", "Clay")
    for surf in ("hard", "grass"):
        assert getattr(e.ratings["A"], surf) == 1500
        assert getattr(e.ratings["B"], surf) == 1500


def test_carpet_counts_as_hard():
    e = EloEngine()
    e.update("A", "B", "Carpet")
    assert e.ratings["A"].hard > 1500


def test_surface_weight_zero_ignores_surface():
    e = EloEngine(EloParams(surface_weight=0.0))
    for _ in range(10):
        e.update("A", "B", "Clay")
    assert e.predict("A", "B", "Clay") == pytest.approx(e.predict("A", "B", "Grass"))


def test_surface_specialist_is_favoured_on_their_surface():
    e = EloEngine()
    for _ in range(10):
        e.update("Clay Guy", "Grass Guy", "Clay")
        e.update("Grass Guy", "Clay Guy", "Grass")
    assert e.predict("Clay Guy", "Grass Guy", "Clay") > 0.6
    assert e.predict("Clay Guy", "Grass Guy", "Grass") < 0.4


def test_state_round_trips_through_json():
    e = EloEngine(EloParams(k_overall=20))
    e.update("A", "B", "Grass")
    restored = EloEngine.from_dict(json.loads(json.dumps(e.to_dict())))
    assert restored.params == e.params
    assert restored.predict("A", "B", "Grass") == pytest.approx(e.predict("A", "B", "Grass"))
    assert restored.ratings["A"].n_matches == 1
