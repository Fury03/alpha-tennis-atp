import numpy as np
import pandas as pd
import pytest

from alpha_tennis.backtest import assign_splits, blend_probability, tune, walk_forward
from alpha_tennis.baselines import RankLogistic, rank_feature
from alpha_tennis.config import DEFAULT_PARAMS
from alpha_tennis.elo import EloEngine
from alpha_tennis.metrics import brier_score


def test_splits_are_chronological_and_ordered():
    dates = pd.Series(pd.date_range("2020-01-01", "2023-12-31", freq="7D"))
    split = assign_splits(dates, val_months=12, test_months=6)
    assert dates[split == "train"].max() < dates[split == "val"].min()
    assert dates[split == "val"].max() < dates[split == "test"].min()
    assert dates[split == "test"].min() >= dates.max() - pd.DateOffset(months=6)


def test_walk_forward_matches_engine_predictions(sym_synthetic):
    """The vectorized blend must equal calling EloEngine.predict before each update."""
    states = walk_forward(sym_synthetic, DEFAULT_PARAMS)
    p_vec = blend_probability(states, DEFAULT_PARAMS.surface_weight)
    e = EloEngine(DEFAULT_PARAMS)
    p_loop = []
    for r in sym_synthetic.itertuples():
        p_loop.append(e.predict(r.player_a, r.player_b, r.surface))
        e.update(r.winner_name, r.loser_name, r.surface)
    np.testing.assert_allclose(p_vec, p_loop)


def test_no_lookahead_future_results_do_not_change_past_predictions(sym_synthetic):
    """Flip the result of every match after a cutoff. Predictions up to and
    including the first flipped match must not change."""
    cut = len(sym_synthetic) // 2
    tampered = sym_synthetic.copy()
    w = tampered.loc[cut:, "winner_name"].copy()
    tampered.loc[cut:, "winner_name"] = tampered.loc[cut:, "loser_name"]
    tampered.loc[cut:, "loser_name"] = w
    tampered.loc[cut:, "a_won"] = 1 - tampered.loc[cut:, "a_won"]

    p1 = blend_probability(walk_forward(sym_synthetic), 0.7)
    p2 = blend_probability(walk_forward(tampered), 0.7)
    np.testing.assert_allclose(p1[: cut + 1], p2[: cut + 1])
    assert not np.allclose(p1[cut + 1:], p2[cut + 1:])


def test_first_match_of_everyone_is_a_coin_flip(sym_synthetic):
    states = walk_forward(sym_synthetic)
    p = blend_probability(states, 0.7)
    first = (states["n_prior_a"] == 0) & (states["n_prior_b"] == 0)
    np.testing.assert_allclose(p[first.to_numpy()], 0.5)


def test_elo_learns_real_skill(sym_synthetic):
    """On synthetic data with known truth, Elo must beat a coin flip clearly
    and land reasonably close to the true probabilities."""
    states = walk_forward(sym_synthetic)
    late = (sym_synthetic.index > len(sym_synthetic) * 0.6)
    y = sym_synthetic.loc[late, "a_won"]
    p_elo = blend_probability(states, 0.7)[late]
    p_true = np.where(sym_synthetic["a_won"] == 1, sym_synthetic["p_true_winner"],
                      1 - sym_synthetic["p_true_winner"])[late]
    assert brier_score(p_elo, y) < 0.22
    assert brier_score(p_elo, y) - brier_score(p_true, y) < 0.02


def test_tuning_only_reads_validation_rows(sym_synthetic):
    """Changing outcomes OUTSIDE the scored window after it must not change
    the tuning result."""
    split = assign_splits(sym_synthetic["tourney_date"], val_months=12, test_months=6)
    val_mask = (split == "val").to_numpy()
    grid = {"k_overall": [16.0, 32.0], "k_surface": [32.0], "surface_weight": [0.0, 0.7]}
    base = tune(sym_synthetic, val_mask, grid, verbose=False)

    tampered = sym_synthetic.copy()
    test_rows = split == "test"
    tampered.loc[test_rows, "a_won"] = 1 - tampered.loc[test_rows, "a_won"]
    w = tampered.loc[test_rows, "winner_name"].copy()
    tampered.loc[test_rows, "winner_name"] = tampered.loc[test_rows, "loser_name"]
    tampered.loc[test_rows, "loser_name"] = w
    again = tune(tampered, val_mask, grid, verbose=False)
    pd.testing.assert_frame_equal(base, again)


def test_rank_logistic_recovers_known_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.5, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-0.8 * x))).astype(float)
    m = RankLogistic().fit(x, y)
    assert m.beta == pytest.approx(0.8, abs=0.05)
    assert m.predict([0.0])[0] == pytest.approx(0.5)


def test_rank_feature_handles_missing_ranks():
    x = rank_feature([1, None], [10, 5])
    assert x[0] == pytest.approx(np.log(10))
    assert x[1] < 0  # unranked player_a is the underdog
