import numpy as np
import pandas as pd

from student_1.preprocess import preprocess


def _raw(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=["Attr1", "Attr2", "Attr3", "Attr4"])
    df["Attr37"] = rng.normal(size=n)
    df.loc[rng.choice(n, 10, replace=False), "Attr1"] = np.nan  # small gap, should be imputed
    df["Attr9"] = rng.normal(size=n)
    df.loc[:79, "Attr9"] = np.nan  # 40% missing, should be dropped
    y = np.zeros(n, dtype=int)
    y[:20] = 1  # 10% bankrupt
    df["class"] = y
    return df


def test_attr37_dropped():
    train, test, _ = preprocess(raw=_raw())
    assert "Attr37" not in train.columns
    assert "Attr37" not in test.columns


def test_sparse_column_dropped():
    train, test, _ = preprocess(raw=_raw())
    assert "Attr9" not in train.columns


def test_no_nans_after_imputation():
    train, test, _ = preprocess(raw=_raw())
    assert not train.isna().any().any()
    assert not test.isna().any().any()


def test_split_sizes_and_stratification():
    train, test, _ = preprocess(raw=_raw())
    assert len(train) + len(test) == 200
    assert len(test) == 40
    assert abs(train["class_"].mean() - test["class_"].mean()) < 0.02
