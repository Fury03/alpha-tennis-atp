"""Combine yearly tennis-data.co.uk spreadsheets into one CSV.

Download the yearly files from http://www.tennis-data.co.uk/alldata.php, then:
  python scripts/combine_odds.py data/odds/2025.xlsx data/odds/2026.xlsx \
      --out data/odds_atp.csv

Dates are written as ISO (YYYY-MM-DD) so nothing downstream has to guess
day-first vs month-first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEY_COLUMNS = ["Date", "Winner", "Loser", "PSW", "PSL"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help=".xlsx / .xls / .csv files from tennis-data")
    ap.add_argument("--out", default="data/odds_atp.csv")
    args = ap.parse_args()

    frames = []
    for f in args.files:
        print(f"loading {f}")
        path = Path(f)
        df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # .xlsx files hold real dates. CSV exports hold UK-style strings
    # (05/06/2025 = 5 June), which pandas would otherwise read month-first.
    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        print(f"[warn] missing columns {missing}. Use load_odds(winner_col=..., "
              f"loser_col=...) with B365W/B365L or AvgW/AvgL instead.")
    else:
        n_ps = df[["PSW", "PSL"]].notna().all(axis=1).mean()
        print(f"Pinnacle odds present on {n_ps:.1%} of rows")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"combined {len(df):,} rows -> {args.out}")


if __name__ == "__main__":
    main()
