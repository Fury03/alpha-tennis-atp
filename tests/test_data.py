import pandas as pd

from alpha_tennis.config import ROUND_ORDER
from alpha_tennis.data import clean_matches, symmetrize


def _rows(**cols):
    return pd.DataFrame(cols)


def test_symmetrize_label_independent_of_outcome():
    df = _rows(winner_name=["Zed", "Abe"], loser_name=["Abe", "Bob"])
    s = symmetrize(df)
    assert list(s["player_a"]) == ["Abe", "Abe"]
    assert list(s["player_b"]) == ["Zed", "Bob"]
    assert list(s["a_won"]) == [0, 1]


def test_symmetrize_carries_ranks_with_players():
    df = _rows(winner_name=["Zed"], loser_name=["Abe"], winner_rank=[5], loser_rank=[50])
    s = symmetrize(df).iloc[0]
    assert (s.player_a, s.rank_a, s.rank_b) == ("Abe", 50, 5)


def test_player_a_wins_about_half_the_time(sym_synthetic):
    # If a_won were far from 0.5 the framing would be leaking the result.
    assert 0.45 < sym_synthetic["a_won"].mean() < 0.55


def test_clean_drops_retirements_walkovers_and_pandemic():
    d = pd.Timestamp
    df = _rows(
        tourney_date=[d("2019-01-07"), d("2019-01-07"), d("2019-01-07"), d("2020-05-01"), d("2021-01-04")],
        winner_name=["A", "B", "C", "D", "E"], loser_name=["Z", "Y", "X", "W", "V"],
        surface=["Hard"] * 5,
        score=["6-4 6-4", "6-4 2-0 RET", "W/O", "6-1 6-1", "7-6 7-6"],
    )
    out = clean_matches(df, verbose=False)
    assert list(out["winner_name"]) == ["A", "E"]


def test_clean_drops_missing_fields():
    df = _rows(tourney_date=[pd.Timestamp("2019-01-07")] * 2, winner_name=["A", None],
               loser_name=["B", "C"], surface=["Hard", "Hard"], score=["6-4 6-4"] * 2)
    assert len(clean_matches(df, verbose=False)) == 1


def test_rounds_processed_in_playing_order(sym_synthetic):
    # The generator shuffles rows inside each tournament; cleaning must
    # restore round order so a final never precedes its semi-final.
    for _, g in sym_synthetic.groupby("tourney_id", sort=False):
        order = g["round"].map(ROUND_ORDER).to_numpy()
        assert (order[1:] >= order[:-1]).all()


def test_winner_of_semi_appears_before_final(sym_synthetic):
    for _, g in sym_synthetic.groupby("tourney_id", sort=False):
        if not (g["round"] == "F").any():  # final was a retirement, so cleaned out
            continue
        final = g[g["round"] == "F"].index[0]
        semis = g[g["round"] == "SF"].index
        assert (semis < final).all()
