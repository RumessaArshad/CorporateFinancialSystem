# students/student_1/cashflow_forecast.py
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

SYNTH_DIR = Path("data/synthetic")
PROCESSED_DIR = Path("data/processed")
TRAIN_MONTHS = 30
HORIZON = 6
SEASON = 12

warnings.filterwarnings("ignore")


def forecast_naive(train: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(train[-1], horizon)


def forecast_seasonal_naive(train: np.ndarray, horizon: int) -> np.ndarray:
    return np.array([train[-SEASON + (h % SEASON)] for h in range(horizon)])


def forecast_ets(train: np.ndarray, horizon: int) -> np.ndarray:
    """Holt-Winters additive trend and seasonality, with naive fallback if fitting fails."""
    try:
        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=SEASON,
            initialization_method="estimated",
        ).fit()
        return np.asarray(model.forecast(horizon))
    except Exception:
        return forecast_naive(train, horizon)


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = actual - pred
    return {
        "mae": np.mean(np.abs(err)),
        "rmse": np.sqrt(np.mean(err ** 2)),
    }


def run() -> None:
    df = pd.read_csv(SYNTH_DIR / "monthly_cashflow.csv")
    models = {
        "naive": forecast_naive,
        "seasonal_naive": forecast_seasonal_naive,
        "ets": forecast_ets,
    }

    rows = []
    for company_id, group in df.groupby("company_id"):
        series = group.sort_values("month")["net_cashflow"].to_numpy()
        train, actual = series[:TRAIN_MONTHS], series[TRAIN_MONTHS:TRAIN_MONTHS + HORIZON]

        for name, func in models.items():
            pred = func(train, HORIZON)
            rows.append({"company_id": company_id, "model": name, **metrics(actual, pred)})

    results = pd.DataFrame(rows)
    summary = results.groupby("model")[["mae", "rmse"]].mean().sort_values("mae")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(PROCESSED_DIR / "cashflow_forecast_results.csv", index=False)

    print("Average error per company over 6-month holdout (in currency units):")
    print(summary.round(0).to_string())
    print(f"\nSaved to {PROCESSED_DIR / 'cashflow_forecast_results.csv'}")


if __name__ == "__main__":
    run()
