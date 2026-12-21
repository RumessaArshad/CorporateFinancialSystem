import pandas as pd

from student_1.financial_health import fit_bounds, score_ratios, learn_cutoffs, assign_category

SIX = ["Attr1", "Attr7", "Attr4", "Attr46", "Attr2", "Attr6"]


def _sample():
    return pd.DataFrame({c: [0.2, 0.5, 0.8, 0.4] for c in SIX})


def test_scores_within_0_100():
    df = _sample()
    scores = score_ratios(df, fit_bounds(df))["health_score"]
    assert scores.between(0, 100).all()


def test_debt_ratio_inverted():
    df = _sample()
    bounds = fit_bounds(df)
    low_debt = df.copy()
    low_debt["Attr2"] = 0.1
    high_debt = df.copy()
    high_debt["Attr2"] = 0.9
    s_low = score_ratios(low_debt, bounds)["health_score"]
    s_high = score_ratios(high_debt, bounds)["health_score"]
    assert (s_high < s_low).all()


def test_categories_valid():
    df = _sample()
    scores = score_ratios(df, fit_bounds(df))["health_score"]
    cutoffs = learn_cutoffs(scores)
    cats = assign_category(scores, cutoffs)
    assert set(cats.unique()) <= {"High", "Medium", "Low"}
