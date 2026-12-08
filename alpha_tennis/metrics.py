"""Scoring rules and calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def brier_score(p, y) -> float:
    """Mean squared error of probabilities. 0 = perfect, 0.25 = always saying 0.5."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(p, y) -> float:
    """How often the side given > 50% won. An exact 0.5 gets half credit,
    so a coin flip scores 0.5 rather than 0."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    hit = ((p > 0.5) & (y == 1)) | ((p < 0.5) & (y == 0))
    return float(np.mean(np.where(p == 0.5, 0.5, hit)))


def score_all(p, y) -> dict:
    return {"n": int(len(y)), "brier": brier_score(p, y),
            "log_loss": log_loss(p, y), "accuracy": accuracy(p, y)}


def calibration_table(p, y, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed win rate per probability bin."""
    df = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return (df.groupby("bin", observed=True)
              .agg(predicted=("p", "mean"), actual=("y", "mean"), count=("y", "size"))
              .reset_index())


def calibration_plot(p, y, save_path: str | Path, title: str = "Calibration",
                     n_bins: int = 10) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = calibration_table(p, y, n_bins)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    sizes = table["count"] / max(table["count"].sum(), 1) * 1200 + 30
    ax.scatter(table["predicted"], table["actual"], s=sizes, alpha=0.75)
    for _, r in table.iterrows():
        ax.annotate(f"n={int(r['count'])}", (r["predicted"], r["actual"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Predicted P(player_a wins)")
    ax.set_ylabel("Observed win rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)
    return table
