# students/student_1/risk_prediction.py
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
TARGET = "class_"
RANDOM_STATE = 42


def get_models() -> dict:
    """Return the four classifiers. Scaling is applied where the algorithm needs it."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "svm": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
        ),
    }


def evaluate(model, X, y) -> dict:
    """Compute imbalance-friendly metrics on a given split."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def run() -> None:
    train = pd.read_csv(PROCESSED_DIR / "polish_year1_train.csv")
    test = pd.read_csv(PROCESSED_DIR / "polish_year1_test.csv")

    feature_cols = [c for c in train.columns if c.startswith("Attr")]
    X_train, y_train = train[feature_cols], train[TARGET]
    X_test, y_test = test[feature_cols], test[TARGET]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for name, model in get_models().items():
        print(f"Training {name} ...")
        # Model selection uses only training data (5-fold CV, PR-AUC because classes are imbalanced)
        cv_pr_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="average_precision").mean()

        model.fit(X_train, y_train)
        test_metrics = evaluate(model, X_test, y_test)

        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

        results.append({"model": name, "cv_pr_auc": cv_pr_auc, **test_metrics})

    results_df = pd.DataFrame(results).sort_values("cv_pr_auc", ascending=False)
    results_df.to_csv(PROCESSED_DIR / "risk_model_results.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nTest set results (sorted by CV PR-AUC):")
    print(results_df.round(4).to_string(index=False))

    best = results_df.iloc[0]["model"]
    print(f"\nBest model by CV PR-AUC: {best}")


if __name__ == "__main__":
    run()
