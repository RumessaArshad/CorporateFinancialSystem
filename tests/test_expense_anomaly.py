import numpy as np
import pandas as pd
from student_1.expense_anomaly import add_features, FEATURES, TRAIN_MONTHS


def _ledger():
    rng = np.random.default_rng(0)
    rows = []
    for company in [1, 2]:
        for m in range(TRAIN_MONTHS + 6):
            for cat in ["travel", "rent"]:
                rows.append({
                    "company_id": company,
                    "category": cat,
                    "month_idx": m,
                    "amount": float(rng.lognormal(8, 0.3)),
                    "is_anomaly": 0,
                })
    return pd.DataFrame(rows)


def test_add_features_keeps_row_count_and_adds_features():
    df = _ledger()
    out, stats = add_features(df)
    assert len(out) == len(df)
    assert all(f in out.columns for f in FEATURES)


def test_add_features_returns_stats_per_company_category():
    df = _ledger()
    _, stats = add_features(df)
    assert len(stats) == 4  # 2 companies x 2 categories


def test_reusing_stats_gives_same_features():
    df = _ledger()
    out1, stats = add_features(df)
    out2, _ = add_features(df, stats=stats)
    assert np.allclose(out1[FEATURES].values, out2[FEATURES].values)


def test_large_expense_gets_high_z_score():
    df = _ledger()
    df.loc[df.index[0], "amount"] *= 100
    out, _ = add_features(df)
    assert out.loc[out.index[0], "z_log_amount"] > 3


