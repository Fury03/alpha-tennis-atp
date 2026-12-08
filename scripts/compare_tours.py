"""Compare men's (ATP) and women's (WTA) predictability and model skill.

Each tour is tuned on its own validation window, then scored on its own
6-month test window. Results are broken down by event tier, best-of format,
surface and pre-match rating gap so the comparisons are like for like.

Usage:
  python scripts/compare_tours.py --atp-dir data/tennis_atp --wta-dir data/tennis_wta

Outputs (outputs/compare/): report.md, tiers.csv, favourite_curve.csv,
compare_tours.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpha_tennis.analysis import TIERS, build_tour_frame, favourite_curve, summarize
from alpha_tennis.metrics import calibration_table


def fmt(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".4f") if len(df) else "_none_"


def plot(curve: pd.DataFrame, tiers: pd.DataFrame, calib: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"ATP": "#2a6fdb", "WTA": "#d9534f"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    for tour, g in curve.groupby("tour"):
        ax.plot(g["gap"].astype(str), g["fav_win_rate"], "o-", color=colors[tour], label=f"{tour} actual")
        ax.plot(g["gap"].astype(str), g["model_expected"], "--", color=colors[tour], alpha=0.5,
                label=f"{tour} model expected")
    ax.set_title("Favourite win rate by pre-match Elo gap")
    ax.set_xlabel("|Elo gap|")
    ax.set_ylabel("favourite won")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    t = tiers.pivot(index="tier", columns="tour", values="brier_elo")
    t = t.reindex([x for x in TIERS if x in t.index])
    xs = range(len(t))
    for i, tour in enumerate(t.columns):
        ax.bar([x + (i - 0.5) * 0.38 for x in xs], t[tour], width=0.38,
               color=colors[tour], label=tour)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(t.index, rotation=30, ha="right")
    ax.set_ylim(0.15, 0.26)
    ax.axhline(0.25, color="k", lw=0.8, ls=":")
    ax.set_title("Brier by event tier (lower = more predictable)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for tour, c in calib.items():
        ax.plot(c["predicted"], c["actual"], "o-", color=colors[tour], label=tour)
    ax.set_title("Calibration on test window")
    ax.set_xlabel("predicted")
    ax.set_ylabel("observed")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atp-dir", default="data/tennis_atp")
    ap.add_argument("--wta-dir", default="data/tennis_wta")
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--out-dir", default="outputs/compare")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    years = range(args.start, args.end + 1)

    frames, params = [], {}
    for tour, d in (("atp", args.atp_dir), ("wta", args.wta_dir)):
        print(f"[{tour}] tuning on validation and scoring test...")
        f, p = build_tour_frame(tour, d, years)
        frames.append(f)
        params[tour.upper()] = p
        print(f"[{tour}] {len(f):,} test matches, params {p.as_dict()}")
    df = pd.concat(frames, ignore_index=True)

    overall = summarize(df, ["tour"])
    tiers = summarize(df, ["tour", "tier"])
    tiers["tier"] = pd.Categorical(tiers["tier"], TIERS)
    tiers = tiers.sort_values(["tier", "tour"])
    best_of = summarize(df, ["tour", "best_of"])
    surface = summarize(df, ["tour", "surface"])
    shared = df[df["tier"].isin(["Slam", "1000", "250/500", "Challenger/125"]) & (df["best_of"] == 3)]
    like_for_like = summarize(shared, ["tour"])
    curve = favourite_curve(df)
    calib = {t: calibration_table(g["p_elo"], g["a_won"]) for t, g in df.groupby("tour")}

    tiers.to_csv(out / "tiers.csv", index=False)
    curve.to_csv(out / "favourite_curve.csv", index=False)
    plot(curve, tiers, calib, out / "compare_tours.png")

    report = [
        "# ATP vs WTA: predictability and model skill\n",
        "Each tour tuned on its own validation window, scored once on its own "
        "6-month test window.\n",
        "## Chosen parameters\n",
        *[f"- {t}: {p.as_dict()}" for t, p in params.items()], "",
        "## Overall (different event mixes, so not directly comparable)\n", fmt(overall), "",
        "## Like for like: best-of-3, tour-level and Challenger/125 events only\n",
        fmt(like_for_like), "",
        "## By event tier\n", fmt(tiers), "",
        "## By match format\n", fmt(best_of), "",
        "## By surface\n", fmt(surface), "",
        "## Favourite win rate by pre-match Elo gap\n", fmt(curve), "",
    ]
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report))
    print(f"[out] {out}/")


if __name__ == "__main__":
    main()
