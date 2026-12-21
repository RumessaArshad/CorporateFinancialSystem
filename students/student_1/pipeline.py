"""Run all Student 1 steps in order and verify each step's outputs."""
from pathlib import Path

import generate_synthetic
import generate_expenses
import cashflow_forecast
import expense_anomaly
import risk_prediction

STEPS = [
    ("generate_synthetic", generate_synthetic.run, [Path("data/synthetic/monthly_cashflow.csv")]),
    ("generate_expenses", generate_expenses.run, [Path("data/synthetic/monthly_expenses.csv")]),
    ("cashflow_forecast", cashflow_forecast.run, [Path("data/processed/cashflow_forecast_results.csv")]),
    ("expense_anomaly", expense_anomaly.run, [
        Path("data/processed/expense_anomaly_results.csv"),
        Path("data/processed/expense_anomaly_flags.csv"),
    ]),
    ("risk_prediction", risk_prediction.run, [
        Path("data/processed/risk_model_results.csv"),
        Path("data/processed/risk_model_tuned_results.csv"),
    ]),
]


def run_student1_pipeline() -> None:
    for name, step, outputs in STEPS:
        print(f"-> {name}")
        step()
        missing = [str(p) for p in outputs if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{name} ke output nahi bane: {missing}")
    print("Student 1 pipeline complete.")


if __name__ == "__main__":
    run_student1_pipeline()
