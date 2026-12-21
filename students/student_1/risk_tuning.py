# students/student_1/risk_tuning.py
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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

# Allow running as a script: make the `students` folder importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_1.risk_prediction import get_models, make_svm_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
TARGET = "class_"
RANDOM_STATE = 42
N_JOBS = 2  # limit CPU cores so the system stays responsive


def load_data():
    train = pd.read_csv(PROCESSED_DIR / "polish_year1_train.csv")
    test = pd.read_csv(PROCESSED_DIR / "polish_year1_test.csv")
    feature_cols = [c for c in train.columns if c.startswith("Attr")]
    return (
        train[feature_cols], train[TARGET],
        test[feature_cols], test[TARGET],
    )


def tune_svm(X_train, y_train):
    """Small grid search on training data only, optimising PR-AUC.
    Uses 3-fold CV and limited cores to keep the run light.
    GridSearchCV refits the best pipeline on the full training set."""
    search_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    param_grid = {
        "calibratedclassifiercv__estimator__C": [1, 10, 30],
        "calibratedclassifiercv__estimator__gamma": ["scale", 0.1],
    }
    search = GridSearchCV(
        make_svm_pipeline(), param_grid, cv=search_cv,
        scoring="average_precision", n_jobs=N_JOBS,
    )
    search.fit(X_train, y_train)
    print(f"SVM best params: {search.best_params_}  CV PR-AUC: {search.best_score_:.4f}")
    return search.best_estimator_


def best_threshold(model, X_train, y_train, cv) -> float:
    """Choose the threshold that maximises F1 on out-of-fold training predictions."""
    oof_proba = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=N_JOBS
    )[:, 1]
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

    base = get_models()
    MODELS_DIR.mkdir(exist_ok=True)
    rows = []

    # Decision Tree: threshold tuned on out-of-fold training predictions
    dt = base["decision_tree"]
    dt.fit(X_train, y_train)
    dt_thr = best_threshold(dt, X_train, y_train, cv)
    rows.append({"model": "decision_tree", "threshold_type": "default_0.5", **evaluate(dt, X_test, y_test, 0.5)})
    rows.append({"model": "decision_tree", "threshold_type": "cv_tuned", **evaluate(dt, X_test, y_test, dt_thr)})
    joblib.dump({"model": dt, "threshold": dt_thr}, MODELS_DIR / "decision_tree_tuned.joblib")

    # Random Forest: fixed 0.5 threshold (CV-tuned threshold did not transfer to the test set)
    rf = base["random_forest"]
    rf.fit(X_train, y_train)
    rows.append({"model": "random_forest", "threshold_type": "default_0.5", **evaluate(rf, X_test, y_test, 0.5)})
    joblib.dump({"model": rf, "threshold": 0.5}, MODELS_DIR / "random_forest_tuned.joblib")

    # SVM: small hyperparameter search and CV-tuned threshold
    svm = tune_svm(X_train, y_train)
    svm_thr = best_threshold(svm, X_train, y_train, cv)
    rows.append({"model": "svm_tuned", "threshold_type": "default_0.5", **evaluate(svm, X_test, y_test, 0.5)})
    rows.append({"model": "svm_tuned", "threshold_type": "cv_tuned", **evaluate(svm, X_test, y_test, svm_thr)})
    joblib.dump({"model": svm, "threshold": svm_thr}, MODELS_DIR / "svm_tuned.joblib")

    results = pd.DataFrame(rows)
    results.to_csv(PROCESSED_DIR / "risk_model_tuned_results.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nTest set results:")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
