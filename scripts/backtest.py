"""Train / validate / test the surface Elo model and compare it with baselines.

Usage:
  # Real data (Sackmann CSVs in data/tennis_atp, odds from combine_odds.py)
  python scripts/backtest.py --data-dir data/tennis_atp --odds data/odds_atp.csv \
      --val-months 12 --test-months 6 --tune --filter-levels

  # No data yet? Run the whole pipeline on synthetic matches:
  python scripts/backtest.py --demo --tune

Outputs (in --out-dir, default outputs/):
  test_predictions.csv   one row per test match, every model's probability
  comparison.csv         Brier / log-loss / accuracy per model
  tuning.csv             validation score for every hyperparameter combo
  calibration.png        reliability diagram for the chosen model on test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpha_tennis.backtest import assign_splits, blend_probability, tune, walk_forward
from alpha_tennis.baselines import RankLogistic, rank_feature
from alpha_tennis.betting import compute_edges, summarize_bets
from alpha_tennis.config import BETTING_LEVELS, DEFAULT_PARAMS, EDGE_THRESHOLD, EloParams
from alpha_tennis.data import clean_matches, load_sackmann, symmetrize
from alpha_tennis.metrics import calibration_plot, score_all
from alpha_tennis.odds import attach_odds, load_odds
from alpha_tennis.synthetic import generate_matches, generate_odds


def build_comparison(test: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    y = test["a_won"].to_numpy()
    rows = [{"model": m, **score_all(test[m].to_numpy(), y)} for m in models]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tour", choices=["atp", "wta"], default="atp")
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--data-dir", default=None, help="default: data/tennis_{tour}")
    ap.add_argument("--no-challengers", action="store_true",
                    help="Skip *_qual_chall_* files")
    ap.add_argument("--odds", default=None, help="Combined tennis-data odds CSV")
    ap.add_argument("--book", default="auto",
                    help="Odds source: auto (Pinnacle > Betfair Exchange > average), PS, BFE, Avg, B365, Max")
    ap.add_argument("--val-months", type=int, default=12)
    ap.add_argument("--test-months", type=int, default=6)
    ap.add_argument("--tune", action="store_true",
                    help="Grid-search hyperparameters on the validation window")
    ap.add_argument("--filter-levels", action="store_true",
                    help="Score only the betting universe: ATP 250/500 + Challengers, or WTA 250 + 125")
    ap.add_argument("--edge", type=float, default=EDGE_THRESHOLD)
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--demo", action="store_true", help="Use synthetic data")
    args = ap.parse_args()

    args.data_dir = args.data_dir or f"data/tennis_{args.tour}"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- data ----------
    if args.demo:
        raw = generate_matches()
        odds = generate_odds(raw).rename(columns={"PSW": "odds_winner", "PSL": "odds_loser"})
        raw["tourney_date"] = pd.to_datetime(raw["tourney_date"].astype(str), format="%Y%m%d")
        odds["Date"] = pd.to_datetime(odds["Date"], dayfirst=True)
        print("[demo] synthetic data: true probabilities known, see p_true column")
    else:
        raw = load_sackmann(args.tour, range(args.start, args.end + 1), args.data_dir,
                            include_qual_chall=not args.no_challengers)
        odds = load_odds(args.odds, args.book) if args.odds else None

    matches = symmetrize(clean_matches(raw))
    matches["split"] = assign_splits(matches["tourney_date"], args.val_months, args.test_months)
    counts = matches["split"].value_counts()
    print(f"[split] train={counts.get('train', 0):,}  val={counts.get('val', 0):,}  "
          f"test={counts.get('test', 0):,}")
    for s in ["val", "test"]:
        d = matches.loc[matches["split"] == s, "tourney_date"]
        print(f"[split] {s:<4} {d.min().date()} -> {d.max().date()}")

    score_rows = matches["split"].isin(["val", "test"])
    if args.filter_levels and "tourney_level" in matches.columns:
        score_rows &= matches["tourney_level"].isin(BETTING_LEVELS[args.tour])
    val_mask = (score_rows & (matches["split"] == "val")).to_numpy()
    test_mask = (score_rows & (matches["split"] == "test")).to_numpy()

    # ---------- hyperparameters: chosen on validation only ----------
    params = DEFAULT_PARAMS
    if args.tune:
        results = tune(matches, val_mask)
        results.to_csv(out / "tuning.csv", index=False)
        best = results.iloc[0]
        params = EloParams(float(best.k_overall), float(best.k_surface),
                           float(best.surface_weight))
        print(f"[tune] chosen on validation: {params}")

    # ---------- walk forward with chosen and default params ----------
    states = walk_forward(matches, params)
    default_states = states if params == DEFAULT_PARAMS else walk_forward(matches, DEFAULT_PARAMS)

    preds = matches[["tourney_date", "tourney_level", "tourney_name", "surface",
                     "player_a", "player_b", "a_won", "split"]].copy() \
        if "tourney_level" in matches.columns else matches[["tourney_date", "surface",
                     "player_a", "player_b", "a_won", "split"]].copy()
    preds = preds.rename(columns={"tourney_date": "date"})
    preds["elo_surface"] = blend_probability(states, params.surface_weight)
    preds["elo_default"] = blend_probability(default_states, DEFAULT_PARAMS.surface_weight)
    preds["elo_overall_only"] = blend_probability(states, 0.0)
    preds["coin"] = 0.5
    preds["n_prior_min"] = np.minimum(states["n_prior_a"], states["n_prior_b"])
    if "p_true_winner" in matches.columns:
        preds["p_true"] = np.where(matches["a_won"] == 1, matches["p_true_winner"],
                                   1 - matches["p_true_winner"])

    models = ["coin", "elo_overall_only", "elo_default", "elo_surface"]
    if "rank_a" in matches.columns:
        x = rank_feature(matches["rank_a"], matches["rank_b"])
        train_mask = (matches["split"] == "train").to_numpy()
        rank_model = RankLogistic().fit(x[train_mask], matches.loc[train_mask, "a_won"])
        preds["rank_logistic"] = rank_model.predict(x)
        models.insert(1, "rank_logistic")
        print(f"[baseline] rank logistic fitted on train only, beta={rank_model.beta:.3f}")
    if "p_true" in preds.columns:
        models.append("p_true")

    test = preds[test_mask].copy()

    # ---------- comparison on all test rows ----------
    comparison = build_comparison(test, models)
    comparison.insert(0, "subset", "all_test")

    # ---------- comparison vs market on the rows that have odds ----------
    bets_summary = None
    if odds is not None and len(test):
        test = attach_odds(test, odds)
        has_odds = test["odds_a"].notna() & test["odds_b"].notna()
        if has_odds.any():
            sub = test[has_odds].copy()
            ia, ib = 1 / sub["odds_a"], 1 / sub["odds_b"]
            sub["market"] = ia / (ia + ib)
            test.loc[has_odds, "market"] = sub["market"]
            print("[odds] sources used: " + ", ".join(
                f"{k}={v:,}" for k, v in sub["odds_source"].value_counts().items()))
            cmp_odds = build_comparison(sub, models + ["market"])
            cmp_odds.insert(0, "subset", "test_with_odds")
            comparison = pd.concat([comparison, cmp_odds], ignore_index=True)

            test = compute_edges(test, prob_col="elo_surface", edge_threshold=args.edge)
            bets_summary = summarize_bets(test)

    # ---------- report ----------
    pd.set_option("display.width", 140)
    print("\n" + "=" * 78)
    print(f"TEST RESULTS  (scored once; params {params.as_dict()})")
    print("=" * 78)
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    cold = test["n_prior_min"] < 10
    if cold.any():
        print(f"\n[note] {cold.mean():.1%} of test rows involve a player with <10 prior "
              f"matches (rating still near start value).")

    if bets_summary is not None:
        print("\nHYPOTHETICAL BETS (elo_surface vs vig-free closing market, "
              f"edge >= {args.edge:.0%}, quarter-Kelly)")
        for k, v in bets_summary.items():
            print(f"  {k:<13} {v:.4f}" if isinstance(v, float) else f"  {k:<13} {v}")
        lo, hi = bets_summary.get("roi_ci95_low"), bets_summary.get("roi_ci95_high")
        if lo is not None and lo <= 0 <= hi:
            print("  VERDICT: 95% interval for ROI includes 0, so no edge is demonstrated.")
        if bets_summary.get("n_bets", 0) < 500:
            print("  NOTE: under 500 bets. Read Brier vs market above instead.")

    calibration_plot(test["elo_surface"], test["a_won"], out / "calibration.png",
                     title="Calibration: surface Elo, test window")
    test.to_csv(out / "test_predictions.csv", index=False)
    comparison.to_csv(out / "comparison.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(
        {**vars(args), "chosen_params": params.as_dict()}, indent=2, default=str))
    print(f"\n[out] wrote results to {out}/")


if __name__ == "__main__":
    main()
