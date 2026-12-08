"""Price upcoming (not yet started) matches against live Pinnacle odds.

Setup:
  pip install requests rapidfuzz
  export ODDS_API_KEY=...            # free tier at https://the-odds-api.com
  python scripts/save_ratings.py     # creates outputs/ratings_atp.json

Usage:
  python scripts/predict_today.py --tour atp --hours-ahead 24
  python scripts/predict_today.py --edge 0.02 --min-odds 1.5 --max-odds 4.0

Pre-match only: anything whose start time has passed is dropped.
Output is for paper trading. It is not a betting signal.

Name overrides: put {"Odds API name": "Sackmann name"} in
name_overrides.json for players the fuzzy matcher gets wrong.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpha_tennis.betting import choose_bet, vig_free
from alpha_tennis.config import EDGE_THRESHOLD
from alpha_tennis.elo import EloEngine

ODDS_API_BASE = "https://api.the-odds-api.com/v4/sports"
SLAM_FEEDS = ["french_open", "us_open", "wimbledon", "australian_open"]

CLAY_WORDS = ["french", "roland garros", "madrid", "rome", "italian", "monte carlo",
              "hamburg", "munich", "barcelona", "estoril", "geneva", "lyon", "bastad",
              "gstaad", "kitzbuhel", "umag", "buenos aires", "rio", "santiago",
              "houston", "marrakech", "bucharest", "cordoba", "strasbourg", "rabat",
              "palermo", "parma", "prague", "iasi"]
GRASS_WORDS = ["wimbledon", "queen", "halle", "eastbourne", "s-hertogenbosch",
               "hertogenbosch", "mallorca", "newport", "stuttgart", "berlin",
               "bad homburg", "nottingham", "birmingham"]


def fetch_odds(tour: str, api_key: str) -> list[dict]:
    import requests

    feeds = [f"tennis_{tour}"] + [f"tennis_{tour}_{s}" for s in SLAM_FEEDS]
    matches = []
    for sport in feeds:
        r = requests.get(f"{ODDS_API_BASE}/{sport}/odds", timeout=15, params={
            "apiKey": api_key, "regions": "eu", "markets": "h2h",
            "bookmakers": "pinnacle", "oddsFormat": "decimal"})
        if r.status_code in (404, 422):
            continue  # feed not active right now
        if r.status_code != 200:
            print(f"[warn] {sport}: HTTP {r.status_code} {r.text[:200]}")
            continue
        data = r.json()
        if data:
            print(f"[odds] {sport}: {len(data)} events")
            matches.extend(data)
        if (left := r.headers.get("x-requests-remaining")) is not None:
            print(f"[api] requests remaining: {left}")
    return matches


def parse_odds(events: list[dict], now: pd.Timestamp) -> pd.DataFrame:
    """Flatten the API response, keeping only events that have not started."""
    rows, started = [], 0
    for e in events:
        start = pd.to_datetime(e["commence_time"], utc=True)
        if start <= now:
            started += 1
            continue
        for bm in e.get("bookmakers", [])[:1]:
            h2h = next((m for m in bm.get("markets", []) if m.get("key") == "h2h"), None)
            if not h2h or len(h2h.get("outcomes", [])) != 2:
                continue
            prices = {o["name"]: o["price"] for o in h2h["outcomes"]}
            a, b = e["home_team"], e["away_team"]
            if a in prices and b in prices:
                rows.append({"commence_time": start, "sport_title": e.get("sport_title", ""),
                             "player_a": a, "player_b": b,
                             "odds_a": prices[a], "odds_b": prices[b]})
    if started:
        print(f"[filter] dropped {started} events that already started")
    return pd.DataFrame(rows)


def build_matcher(names: list[str], overrides: dict[str, str]):
    """Exact -> override -> fuzzy full name (>= 88) -> unique surname.

    The May version fell back to "best last-name match >= 90" even when two
    players share a surname (Zverev, Cerundolo, Bryan), which can silently
    price the wrong brother. Here a surname match is used only when exactly
    one player has that surname.
    """
    from rapidfuzz import fuzz, process

    name_set = set(names)
    by_surname: dict[str, list[str]] = {}
    for n in names:
        by_surname.setdefault(n.split()[-1].lower(), []).append(n)

    def match(name: str) -> str | None:
        if name in name_set:
            return name
        if name in overrides:
            return overrides[name]
        # Fuzzy, but only if the winner is clearly ahead of the runner-up.
        top = process.extract(name, names, scorer=fuzz.WRatio, limit=2)
        if top and top[0][1] >= 88 and (len(top) == 1 or top[0][1] - top[1][1] >= 5):
            return top[0][0]
        # Surname (+ first initial if given) must identify exactly one player.
        parts = name.replace(".", " ").split()
        cands = by_surname.get(parts[-1].lower(), []) if parts else []
        if len(parts) >= 2:
            cands = [c for c in cands if c[0].lower() == parts[0][0].lower()]
        return cands[0] if len(cands) == 1 else None

    return match


def infer_surface(title: str) -> str:
    t = (title or "").lower()
    if any(w in t for w in CLAY_WORDS):
        return "Clay"
    if any(w in t for w in GRASS_WORDS):
        return "Grass"
    return "Hard"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tour", choices=["atp", "wta"], default="atp")
    ap.add_argument("--ratings", default=None, help="default: outputs/ratings_{tour}.json")
    ap.add_argument("--overrides", default="name_overrides.json")
    ap.add_argument("--edge", type=float, default=EDGE_THRESHOLD)
    ap.add_argument("--min-odds", type=float, default=1.30)
    ap.add_argument("--max-odds", type=float, default=5.00)
    ap.add_argument("--hours-ahead", type=float, default=24.0)
    ap.add_argument("--surface", default=None, help="Force a surface for every match")
    ap.add_argument("--tz", default="Africa/Lagos")
    ap.add_argument("--out", default="outputs/today_predictions.csv")
    args = ap.parse_args()
    args.ratings = args.ratings or f"outputs/ratings_{args.tour}.json"

    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        sys.exit("ERROR: set the ODDS_API_KEY environment variable")
    if not Path(args.ratings).exists():
        sys.exit(f"ERROR: {args.ratings} not found. Run scripts/save_ratings.py first.")

    state = json.loads(Path(args.ratings).read_text())
    engine = EloEngine.from_dict(state)
    print(f"[ratings] {len(engine.ratings):,} players, last tournament "
          f"{state['meta']['last_tourney_date']}")
    overrides = json.loads(Path(args.overrides).read_text()) if Path(args.overrides).exists() else {}

    now = pd.Timestamp.now(tz="UTC")
    df = parse_odds(fetch_odds(args.tour, api_key), now)
    if df.empty:
        sys.exit("[done] no upcoming matches with Pinnacle odds")
    df = df[df["commence_time"] <= now + pd.Timedelta(hours=args.hours_ahead)].copy()
    print(f"[filter] {len(df)} matches start within {args.hours_ahead:g}h")

    match = build_matcher(list(engine.ratings), overrides)
    df["matched_a"] = df["player_a"].map(match)
    df["matched_b"] = df["player_b"].map(match)
    bad = df["matched_a"].isna() | df["matched_b"].isna()
    if bad.any():
        print(f"[warn] {bad.sum()} matches with unmatched names (add to {args.overrides}):")
        for r in df[bad].itertuples():
            print(f"        {r.player_a} -> {r.matched_a}   |   {r.player_b} -> {r.matched_b}")
    df = df[~bad].copy()
    if df.empty:
        sys.exit("[done] nothing left after name matching")

    df["surface"] = [args.surface or infer_surface(t) for t in df["sport_title"]]
    df["p_model"] = [engine.predict(a, b, s)
                     for a, b, s in zip(df["matched_a"], df["matched_b"], df["surface"])]
    df["n_prior_min"] = [min(engine.ratings[a].n_matches, engine.ratings[b].n_matches)
                         for a, b in zip(df["matched_a"], df["matched_b"])]
    df["p_market"] = [vig_free(oa, ob)[0] for oa, ob in zip(df["odds_a"], df["odds_b"])]
    df["edge_a"] = df["p_model"] - df["p_market"]
    bets = [choose_bet(p, oa, ob, args.edge, args.min_odds, args.max_odds)
            for p, oa, ob in zip(df["p_model"], df["odds_a"], df["odds_b"])]
    for col in ["bet_side", "bet_odds", "bet_edge", "stake_frac"]:
        df[col] = [b[col] if b else np.nan for b in bets]
    df["start_local"] = df["commence_time"].dt.tz_convert(args.tz).dt.strftime("%a %d %b %H:%M")

    df = df.sort_values("edge_a", key=np.abs, ascending=False)
    cols = ["start_local", "player_a", "player_b", "surface", "odds_a", "odds_b",
            "p_model", "p_market", "edge_a", "n_prior_min"]
    with pd.option_context("display.width", 200, "display.max_rows", None,
                           "display.float_format", lambda x: f"{x:.3f}"):
        print(df[cols].to_string(index=False))

    flagged = df[df["bet_side"].notna()]
    print(f"\nFLAGGED (edge >= {args.edge:.0%}, odds {args.min_odds}-{args.max_odds}, {args.tz})")
    if flagged.empty:
        print("  none")
    for r in flagged.itertuples():
        pick, opp = (r.player_a, r.player_b) if r.bet_side == "A" else (r.player_b, r.player_a)
        thin = "  [thin history]" if r.n_prior_min < 20 else ""
        print(f"  {r.start_local}  {pick} vs {opp}  odds={r.bet_odds:.2f}  "
              f"edge={r.bet_edge:+.1%}  quarter-Kelly={r.stake_frac:.2%}{thin}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["commence_time"]).assign(commence_utc=df["commence_time"]).to_csv(args.out, index=False)
    print(f"\n[out] {args.out}  (paper trading only)")


if __name__ == "__main__":
    main()
