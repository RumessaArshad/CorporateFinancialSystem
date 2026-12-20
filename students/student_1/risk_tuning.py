# students/student_1/risk_tuning.py
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
TARGET = "class_"
RANDOM_STATE = 42


def load_data():
    train = pd.read_csv(PROCESSED_DIR / "polish_year1_train.csv")
    test = pd.read_csv(PROCESSED_DIR / "polish_year1_test.csv")
    feature_cols = [c for c in train.columns if c.startswith("Attr")]
    return (
        train[feature_cols], train[TARGET],
        test[feature_cols], test[TARGET],
    )


def tune_svm(X_train, y_train, cv):
    """Grid search SVM hyperparameters on training data only, optimising PR-AUC."""
    pipe = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
    )
    param_grid = {
        "svc__C": [0.1, 1, 10],
        "svc__gamma": ["scale", 0.01, 0.1],
    }
    search = GridSearchCV(pipe, param_grid, cv=cv, scoring="average_precision", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"SVM best params: {search.best_params_}  CV PR-AUC: {search.best_score_:.4f}")
    return search.best_estimator_


def best_threshold(model, X_train, y_train, cv) -> float:
    """Choose the threshold that maximises F1 on out-of-fold training predictions."""
    oof_proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[np.argmax(f1)])


def evaluate(model, X, y, threshold: float) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 4),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def run() -> None:
    X_train, y_train, X_test, y_test = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "svm_tuned": tune_svm(X_train, y_train, cv),
    }

    rows = []
    MODELS_DIR.mkdir(exist_ok=True)
    for name, model in models.items():
        print(f"\nTuning threshold for {name} ...")
        model.fit(X_train, y_train)
        thr = best_threshold(model, X_train, y_train, cv)

        default_metrics = evaluate(model, X_test, y_test, 0.5)
        tuned_metrics = evaluate(model, X_test, y_test, thr)

        rows.append({"model": name, "threshold_type": "default_0.5", **default_metrics})
        rows.append({"model": name, "threshold_type": "cv_tuned", **tuned_metrics})

        joblib.dump({"model": model, "threshold": thr}, MODELS_DIR / f"{name}_tuned.joblib")

    results = pd.DataFrame(rows)
    results.to_csv(PROCESSED_DIR / "risk_model_tuned_results.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nTest set results:")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
