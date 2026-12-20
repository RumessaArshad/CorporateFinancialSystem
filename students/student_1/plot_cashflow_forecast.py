# students/student_1/plot_cashflow_forecast.py
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from cashflow_forecast import (  # noqa: E402
    HORIZON,
    SYNTH_DIR,
    TRAIN_MONTHS,
    forecast_ets,
    forecast_naive,
    forecast_seasonal_naive,
)

REPORTS_DIR = Path("reports")
COMPANY_ID = 0


def run() -> None:
    df = pd.read_csv(SYNTH_DIR / "monthly_cashflow.csv")
    group = df[df["company_id"] == COMPANY_ID].sort_values("month")
    series = group["net_cashflow"].to_numpy()
    months = group["month"].tolist()

    train = series[:TRAIN_MONTHS]
    actual = series[TRAIN_MONTHS:TRAIN_MONTHS + HORIZON]
    test_months = months[TRAIN_MONTHS:TRAIN_MONTHS + HORIZON]

    forecasts = {
        "Naive": forecast_naive(train, HORIZON),
        "Seasonal naive": forecast_seasonal_naive(train, HORIZON),
        "ETS (Holt-Winters)": forecast_ets(train, HORIZON),
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(months[:TRAIN_MONTHS], train, color="gray", label="Training data")
    ax.plot(test_months, actual, color="black", marker="o", label="Actual (holdout)")
    for label, pred in forecasts.items():
        ax.plot(test_months, pred, linestyle="--", marker="x", label=label)

    ax.axhline(0, color="red", linewidth=0.8, alpha=0.5)
    ax.set_title(f"Net cash-flow forecast: company {COMPANY_ID} (synthetic)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Net cash-flow")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()

    REPORTS_DIR.mkdir(exist_ok=True)
    out_path = REPORTS_DIR / f"cashflow_forecast_company_{COMPANY_ID}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    run()
