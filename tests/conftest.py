import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpha_tennis.data import clean_matches, symmetrize  # noqa: E402
from alpha_tennis.synthetic import generate_matches  # noqa: E402


@pytest.fixture(scope="session")
def raw_synthetic() -> pd.DataFrame:
    df = generate_matches(n_players=64, weeks=150, seed=3)
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d")
    return df


@pytest.fixture(scope="session")
def sym_synthetic(raw_synthetic) -> pd.DataFrame:
    return symmetrize(clean_matches(raw_synthetic, verbose=False))
