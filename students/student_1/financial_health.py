"""Financial health assessment: ratio-based score (0-100) and risk category.

Pipeline:
1. Scale each selected ratio to 0-1 using 1st and 99th percentile limits learned from training data.
2. Invert ratios where lower is better (for example, debt ratio).
3. Combine the scaled ratios into a weighted health score from 0 to 100.
4. Split companies into High, Medium and Low risk using tercile cut-offs learned from training data.
"""
from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("data/processed")

# column: (readable name, direction, weight)
# direction +1 = higher value is healthier, -1 = lower value is healthier
RATIOS = {
    "Attr1": ("roa", 1, 1.0),
    "Attr7": ("ebit_ta", 1, 1.0),
    "Attr4": ("current_ratio", 1, 1.0),
    "Attr46": ("quick_ratio", 1, 1.0),
    "Attr2": ("debt_ratio", -1, 1.0),
    "Attr6": ("retained_earnings_ta", 1, 1.0),
}

CATEGORY_LABELS = ["High", "Medium", "Low"]


def fit_bounds(train: pd.DataFrame) -> dict:
    """Learn 1st and 99th percentile limits from training data only (prevents data leakage)."""
    return {
        col: (train[col].quantile(0.01), train[col].quantile(0.99))
        for col in RATIOS
    }


def score_ratios(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """Return scaled ratios and the weighted health score (0-100, higher is healthier)."""
    out = pd.DataFrame(index=df.index)
    total_weight = sum(weight for _, _, weight in RATIOS.values())
    weighted_sum = pd.Series(0.0, index=df.index)

    for col, (name, direction, weight) in RATIOS.items():
        lo, hi = bounds[col]
        scaled = ((df[col] - lo) / (hi - lo)).clip(0, 1)
        if direction == -1:
            scaled = 1 - scaled
        out[name] = scaled * 100
        weighted_sum += scaled * weight

    out["health_score"] = weighted_sum / total_weight * 100
    return out


def learn_cutoffs(train_scores: pd.Series) -> list:
    """Learn tercile cut-offs (33rd and 66th percentile) from training scores only."""
    return train_scores.quantile([0.33, 0.66]).tolist()


def assign_category(scores: pd.Series, cuts: list) -> pd.Series:
    """Map scores to risk categories. Low score = High risk."""
    return pd.cut(
        scores,
        bins=[-float("inf"), cuts[0], cuts[1], float("inf")],
        labels=CATEGORY_LABELS,
    )


def run() -> None:
    train = pd.read_csv(PROCESSED_DIR / "polish_year1_train.csv")
    test = pd.read_csv(PROCESSED_DIR / "polish_year1_test.csv")

    bounds = fit_bounds(train)
    train_scored = score_ratios(train, bounds)
    cuts = learn_cutoffs(train_scored["health_score"])
    print(f"Score cut-offs learned from training data: {[round(c, 2) for c in cuts]}")

    for split_name, df in [("train", train), ("test", test)]:
        scored = score_ratios(df, bounds)
        scored["risk_category"] = assign_category(scored["health_score"], cuts)
        scored["class_"] = df["class_"].values

        out_path = PROCESSED_DIR / f"polish_year1_health_{split_name}.csv"
        scored.to_csv(out_path, index=False)

        print(f"\n{split_name.upper()} risk category summary:")
        summary = scored.groupby("risk_category", observed=True)["class_"].agg(
            companies="count", bankrupt_rate="mean"
        )
        summary["bankrupt_rate"] = (summary["bankrupt_rate"] * 100).round(2)
        print(summary)

    print(f"\nSaved scored files to {PROCESSED_DIR}")


if __name__ == "__main__":
    run()
