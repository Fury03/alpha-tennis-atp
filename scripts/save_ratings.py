"""Train on all available history and save the final ratings for live use.

Usage:
  python scripts/save_ratings.py --data-dir data/tennis_atp --out outputs/ratings_atp.json
  # use hyperparameters picked by backtest.py --tune:
  python scripts/save_ratings.py --params-from outputs/run_config.json

Saved as JSON rather than pickle: readable, diff-able, safe to load, and it
does not break when classes are renamed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpha_tennis.config import DEFAULT_PARAMS, EloParams
from alpha_tennis.data import clean_matches, load_sackmann
from alpha_tennis.elo import EloEngine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tour", choices=["atp", "wta"], default="atp")
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--data-dir", default=None, help="default: data/tennis_{tour}")
    ap.add_argument("--params-from", default=None,
                    help="run_config.json written by backtest.py (uses chosen_params)")
    ap.add_argument("--out", default=None, help="default: outputs/ratings_{tour}.json")
    args = ap.parse_args()
    args.data_dir = args.data_dir or f"data/tennis_{args.tour}"
    args.out = args.out or f"outputs/ratings_{args.tour}.json"

    params = DEFAULT_PARAMS
    if args.params_from:
        params = EloParams(**json.loads(Path(args.params_from).read_text())["chosen_params"])
    print(f"[train] {args.tour} {args.start}-{args.end} with {params}")

    matches = clean_matches(load_sackmann(args.tour, range(args.start, args.end + 1),
                                          args.data_dir))
    engine = EloEngine(params)
    for w, l, s in zip(matches["winner_name"], matches["loser_name"], matches["surface"]):
        engine.update(w, l, s)

    state = engine.to_dict()
    state["meta"] = {"tour": args.tour, "n_matches": len(matches),
                     "last_tourney_date": str(matches["tourney_date"].max().date())}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(state))
    print(f"[out] {len(engine.ratings):,} players -> {args.out}")

    # Sanity check: the top of this list should be names you recognise.
    top = sorted(engine.ratings.items(), key=lambda kv: kv[1].overall, reverse=True)[:10]
    print("\n[sanity] top 10 by overall rating")
    for name, r in top:
        print(f"  {name:32s} overall={r.overall:5.0f}  hard={r.hard:5.0f}  "
              f"clay={r.clay:5.0f}  grass={r.grass:5.0f}  n={r.n_matches}")


if __name__ == "__main__":
    main()
