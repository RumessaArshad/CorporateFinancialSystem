import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "students"))
sys.path.insert(0, str(ROOT / "students" / "student_1"))
sys.path.insert(0, str(ROOT / "shared"))


@pytest.fixture
def polish_like_df():
    rng = np.random.default_rng(42)
    n = 200
    data = {f"Attr{i}": rng.normal(0, 1, n) for i in range(1, 65)}
    data["Attr37"] = rng.normal(0, 1, n)
    df = pd.DataFrame(data)
    df["class"] = (rng.random(n) < 0.04).astype(int)
    df.loc[df.sample(20, random_state=1).index, "Attr1"] = np.nan
    return df


@pytest.fixture
def cashflow_series():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=36, freq="MS")
    trend = np.linspace(100_000, 150_000, 36)
    season = 10_000 * np.sin(np.arange(36) * 2 * np.pi / 12)
    values = trend + season + rng.normal(0, 2_000, 36)
    return pd.Series(values, index=idx, name="net_cash_flow")
