import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("rapidfuzz")
from predict_today import build_matcher, infer_surface, parse_odds  # noqa: E402


def test_matcher_refuses_ambiguous_surnames():
    m = build_matcher(["Alexander Zverev", "Mischa Zverev", "Carlos Alcaraz"], {})
    assert m("Carlos Alcaraz Garfia") == "Carlos Alcaraz"
    assert m("Zverev") is None                  # which one? refuse to guess
    assert m("A. Zverev") == "Alexander Zverev"  # initial disambiguates


def test_matcher_overrides_win():
    m = build_matcher(["Alexander Zverev"], {"Sascha Zverev": "Alexander Zverev"})
    assert m("Sascha Zverev") == "Alexander Zverev"


def test_surface_inference():
    assert infer_surface("ATP Geneva") == "Clay"
    assert infer_surface("ATP Halle") == "Grass"
    assert infer_surface("ATP Doha") == "Hard"


def test_parse_odds_drops_started_matches():
    now = pd.Timestamp("2026-05-20T12:00Z")
    book = [{"markets": [{"key": "h2h", "outcomes": [{"name": "A", "price": 1.8},
                                                     {"name": "B", "price": 2.1}]}]}]
    events = [{"commence_time": "2026-05-20T10:00:00Z", "home_team": "A", "away_team": "B",
               "bookmakers": book},
              {"commence_time": "2026-05-20T15:00:00Z", "home_team": "A", "away_team": "B",
               "bookmakers": book}]
    df = parse_odds(events, now)
    assert len(df) == 1 and df.iloc[0]["odds_b"] == 2.1


def test_combine_odds_reads_uk_dates(tmp_path):
    src = tmp_path / "raw.csv"
    pd.DataFrame({"Date": ["05/06/2025", "13/06/2025"], "Winner": ["A B.", "C D."],
                  "Loser": ["E F.", "G H."], "PSW": [1.5, 1.8], "PSL": [2.6, 2.0]}).to_csv(src, index=False)
    out = tmp_path / "odds.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "combine_odds.py"), str(src),
                    "--out", str(out)], check=True, capture_output=True)
    assert list(pd.read_csv(out)["Date"]) == ["2025-06-05", "2025-06-13"]


def test_backtest_demo_runs_end_to_end(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "backtest.py"), "--demo",
                        "--out-dir", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    cmp = pd.read_csv(tmp_path / "comparison.csv")
    allt = cmp[cmp["subset"] == "all_test"].set_index("model")["brier"]
    assert allt["elo_surface"] < allt["rank_logistic"] < allt["coin"]
