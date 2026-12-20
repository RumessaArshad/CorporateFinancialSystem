# students/student_1/expense_anomaly.py
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

SYNTH_DIR = Path("data/synthetic")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
TRAIN_MONTHS = 30
CONTAMINATION = 0.02
RANDOM_STATE = 42
FEATURES = ["z_log_amount", "log_ratio_to_median"]


def add_features(df: pd.DataFrame, stats: pd.DataFrame | None = None):
    """Compare each expense with its company-category history (learned from training months only)."""
    df = df.copy()
    df["log_amount"] = np.log1p(df["amount"])

    if stats is None:
        train = df[df["month_idx"] < TRAIN_MONTHS]
        stats = (
            train.groupby(["company_id", "category"])["log_amount"]
            .agg(median_log="median", mean_log="mean", std_log="std")
            .reset_index()
        )
        stats["std_log"] = stats["std_log"].fillna(0) + 1e-6

    df = df.merge(stats, on=["company_id", "category"], how="left")
    df["z_log_amount"] = (df["log_amount"] - df["mean_log"]) / df["std_log"]
    df["log_ratio_to_median"] = df["log_amount"] - df["median_log"]
    return df, stats


def run() -> None:
    df = pd.read_csv(SYNTH_DIR / "monthly_expenses.csv")
    months = sorted(df["month"].unique())
    df["month_idx"] = df["month"].map({m: i for i, m in enumerate(months)})

    df, stats = add_features(df)
    train = df[df["month_idx"] < TRAIN_MONTHS]
    test = df[df["month_idx"] >= TRAIN_MONTHS]

    model = IsolationForest(
        n_estimators=300,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(train[FEATURES])

    X_test = test[FEATURES]
    y_test = test["is_anomaly"]
    pred = (model.predict(X_test) == -1).astype(int)
    score = -model.score_samples(X_test)

    results = pd.DataFrame([{
        "holdout_rows": len(test),
        "holdout_anomalies": int(y_test.sum()),
        "roc_auc": roc_auc_score(y_test, score),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "flagged": int(pred.sum()),
    }])

    df["anomaly_score"] = -model.score_samples(df[FEATURES])
    df["predicted_anomaly"] = (model.predict(df[FEATURES]) == -1).astype(int)

    MODELS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "stats": stats, "features": FEATURES}, MODELS_DIR / "expense_anomaly_iforest.joblib")
    results.to_csv(PROCESSED_DIR / "expense_anomaly_results.csv", index=False)
    df.to_csv(PROCESSED_DIR / "expense_anomaly_flags.csv", index=False)

    pd.set_option("display.width", 200)
    print("Holdout results (last 6 months):")
    print(results.round(4).to_string(index=False))

    per_category = test.assign(pred=pred).groupby("category").apply(
        lambda g: pd.Series({
            "anomalies": g["is_anomaly"].sum(),
            "recall": recall_score(g["is_anomaly"], g["pred"], zero_division=0),
        }),
        include_groups=False,
    )
    print("\nPer-category recall on holdout:")
    print(per_category.round(3).to_string())


if __name__ == "__main__":
    run()
