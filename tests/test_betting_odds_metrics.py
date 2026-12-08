import numpy as np
import pandas as pd
import pytest

from alpha_tennis.betting import (bootstrap_roi_ci, choose_bet, compute_edges, kelly_fraction,
                                  summarize_bets, vig_free)
from alpha_tennis.metrics import accuracy, brier_score, calibration_table, log_loss
from alpha_tennis.odds import attach_odds, name_keys, parse_dates


def test_parse_dates_iso_is_not_read_day_first():
    assert parse_dates(pd.Series(["2019-09-01"]))[0] == pd.Timestamp("2019-09-01")
    assert parse_dates(pd.Series(["01/09/2019"]))[0] == pd.Timestamp("2019-09-01")

# ---------- betting ----------


def test_vig_free_removes_margin():
    pa, pb = vig_free(1.91, 1.91)
    assert pa == pytest.approx(0.5) and pa + pb == pytest.approx(1.0)
    pa, pb = vig_free(1.5, 2.6)
    assert pa + pb == pytest.approx(1.0) and pa > pb


def test_vig_free_rejects_bad_odds():
    assert np.isnan(vig_free(np.nan, 2.0)[0])
    assert np.isnan(vig_free(1.0, 2.0)[0])


def test_kelly():
    assert kelly_fraction(0.55, 2.0, fraction=1.0) == pytest.approx(0.10)
    assert kelly_fraction(0.55, 2.0) == pytest.approx(0.025)
    assert kelly_fraction(0.40, 2.0) == 0.0


def test_choose_bet_picks_side_with_edge():
    assert choose_bet(0.60, 2.0, 2.0)["bet_side"] == "A"
    assert choose_bet(0.40, 2.0, 2.0)["bet_side"] == "B"
    assert choose_bet(0.51, 2.0, 2.0) is None              # below threshold
    assert choose_bet(0.60, 2.0, 2.0, max_odds=1.8) is None  # outside odds band


def test_compute_edges_pnl():
    log = pd.DataFrame({"p_model": [0.60, 0.40, 0.50], "odds_a": [2.0, 2.0, 2.0],
                        "odds_b": [2.0, 2.0, 2.0], "a_won": [1, 1, 0]})
    out = compute_edges(log)
    stake = kelly_fraction(0.60, 2.0)
    assert out.loc[0, "pnl_units"] == pytest.approx(stake)    # bet A, A won
    assert out.loc[1, "pnl_units"] == pytest.approx(-stake)   # bet B, A won
    assert out.loc[2, "pnl_units"] == 0.0                     # no bet
    assert summarize_bets(out)["n_bets"] == 2


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    stakes = np.full(300, 0.02)
    pnls = np.where(rng.random(300) < 0.5, 0.02, -0.02)
    lo, hi = bootstrap_roi_ci(stakes, pnls)
    assert lo < pnls.sum() / stakes.sum() < hi

# ---------- metrics ----------


def test_metrics_reference_values():
    y = np.array([1, 0, 1, 0])
    assert brier_score(np.full(4, 0.5), y) == pytest.approx(0.25)
    assert log_loss(np.full(4, 0.5), y) == pytest.approx(np.log(2))
    assert accuracy(np.array([0.7, 0.3, 0.4, 0.5]), y) == pytest.approx((1 + 1 + 0 + 0.5) / 4)


def test_calibration_table_counts():
    t = calibration_table([0.05, 0.15, 0.95, 0.95], [0, 0, 1, 1], n_bins=10)
    assert t["count"].sum() == 4

# ---------- odds name matching ----------


@pytest.mark.parametrize("sackmann, tennis_data", [
    ("Novak Djokovic", "Djokovic N."),
    ("Alex De Minaur", "De Minaur A."),
    ("Felix Auger Aliassime", "Auger-Aliassime F."),
    ("Roberto Bautista Agut", "Bautista Agut R."),
    ("Alejandro Davidovich Fokina", "Davidovich Fokina A."),
    ("Stan Wawrinka", "Wawrinka S."),
])
def test_name_keys_match_across_sources(sackmann, tennis_data):
    assert name_keys(sackmann)[0] == name_keys(tennis_data)[0]


def test_name_keys_short_key_fallback():
    # Two-word first name: full keys differ, short keys agree.
    assert name_keys("Juan Martin del Potro")[1] == name_keys("Del Potro J.M.")[1]


def test_name_keys_strip_accents():
    assert name_keys("Tomás Martín Etcheverry")[1] == name_keys("Etcheverry T.")[1]


def test_attach_odds_uses_tournament_week_window():
    start = pd.Timestamp("2025-06-02")
    log = pd.DataFrame({"date": [start, start], "player_a": ["Alex De Minaur", "Carlos Alcaraz"],
                        "player_b": ["Novak Djokovic", "Jannik Sinner"]})
    odds = pd.DataFrame({
        # QF played 4 days after tournament start: the old +/-1 day join missed this
        "Date": [start + pd.Timedelta(days=4), start + pd.Timedelta(days=30)],
        "Winner": ["Djokovic N.", "Alcaraz C."], "Loser": ["De Minaur A.", "Sinner J."],
        "odds_winner": [1.40, 1.9], "odds_loser": [3.10, 2.0],
    })
    out = attach_odds(log, odds, verbose=False)
    # De Minaur is player_a and the LOSER, so odds_a takes the loser price.
    assert out.loc[0, "odds_a"] == 3.10 and out.loc[0, "odds_b"] == 1.40
    assert np.isnan(out.loc[1, "odds_a"])  # 30 days later: outside window
