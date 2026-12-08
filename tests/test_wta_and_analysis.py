import numpy as np
import pandas as pd

from alpha_tennis.analysis import favourite_curve, gap_bucket, tier
from alpha_tennis.config import BETTING_LEVELS
from alpha_tennis.data import drop_small_itf, load_sackmann


def test_tier_mapping_lines_up_across_tours():
    assert tier("G", "R64", "atp") == tier("G", "R128", "wta") == "Slam"
    assert tier("M", "R32", "atp") == tier("PM", "R32", "wta") == "1000"
    assert tier("A", "R32", "atp") == tier("I", "R32", "wta") == tier("P", "QF", "wta") == "250/500"
    assert tier("C", "SF", "atp") == tier("C", "SF", "wta") == "Challenger/125"
    assert tier("60", "R32", "wta") == "ITF $60k+"
    assert tier("G", "Q2", "atp") == "Qualifying"


def test_betting_levels_per_tour():
    assert BETTING_LEVELS["atp"] == {"A", "C"}
    assert BETTING_LEVELS["wta"] == {"I", "C"}


def test_small_itf_events_dropped():
    df = pd.DataFrame({"tourney_level": ["15", "25", "50+H", "60", "100", "I", "C", "G"]})
    assert list(drop_small_itf(df)["tourney_level"]) == ["60", "100", "I", "C", "G"]


def test_wta_loader_reads_qual_itf_files(tmp_path):
    row = dict(tourney_date=20250106, winner_name="A B", loser_name="C D",
               surface="Hard", score="6-1 6-1", round="R32")
    pd.DataFrame([{**row, "tourney_level": "I"}]).to_csv(tmp_path / "wta_matches_2025.csv", index=False)
    pd.DataFrame([{**row, "winner_name": "E F", "tourney_level": "C"},
                  {**row, "winner_name": "G H", "tourney_level": "15"}]).to_csv(
        tmp_path / "wta_matches_qual_itf_2025.csv", index=False)
    df = load_sackmann("wta", range(2025, 2026), tmp_path, verbose=False)
    assert sorted(df["tourney_level"]) == ["C", "I"]   # $15k ITF row dropped


def test_favourite_curve_and_buckets():
    assert str(gap_bucket(pd.Series([-120.0]))[0]) == "100-150"
    df = pd.DataFrame({"tour": ["ATP"] * 4, "elo_gap": [10, -10, 400, -400],
                       "p_elo": [0.51, 0.49, 0.9, 0.1], "fav_won": [1, 0, 1, 1]})
    c = favourite_curve(df).set_index("gap")
    assert c.loc["0-25", "fav_win_rate"] == 0.5 and c.loc["300+", "fav_win_rate"] == 1.0
    np.testing.assert_allclose(c.loc["300+", "model_expected"], 0.9)


def test_quarter_final_is_not_qualifying():
    assert tier("A", "QF", "atp") == "250/500"
    assert tier("A", "Q3", "atp") == "Qualifying"
