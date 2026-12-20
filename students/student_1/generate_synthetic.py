# students/student_1/generate_synthetic.py
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
SYNTH_DIR = Path("data/synthetic")
N_COMPANIES = 500
N_MONTHS = 36
START_DATE = "2024-01-01"
RANDOM_STATE = 42


def generate_company_cashflow(row: pd.Series, company_id: int, months, rng) -> list:
    """Simulate monthly inflows and outflows for one company."""
    roa = np.clip(row["Attr1"], -0.5, 0.5)
    liquidity = np.clip(row["Attr4"], 0, 5)
    bankrupt = int(row["class_"])

    base_revenue = rng.lognormal(mean=13, sigma=0.6)
    monthly_growth = 0.005 + 0.02 * roa
    volatility = 0.05 + 0.05 / (1 + liquidity)
    fixed_overhead = base_revenue * 0.10
    cost_ratio = 0.85 - 0.5 * roa + 0.10 * bankrupt

    records = []
    for t, month in enumerate(months):
        seasonal = 1 + 0.15 * np.sin(2 * np.pi * t / 12)
        inflow = base_revenue * (1 + monthly_growth) ** t * seasonal
        inflow *= 1 + rng.normal(0, volatility)
        inflow = max(inflow, 0.0)

        variable_cost = inflow * (cost_ratio + rng.normal(0, 0.05))
        outflow = max(variable_cost + fixed_overhead, 0.0)

        records.append({
            "company_id": company_id,
            "month": month.strftime("%Y-%m"),
            "cash_inflow": round(inflow, 2),
            "cash_outflow": round(outflow, 2),
            "net_cashflow": round(inflow - outflow, 2),
        })
    return records


def run() -> None:
    train = pd.read_csv(PROCESSED_DIR / "polish_year1_train.csv")
    companies = train.sample(N_COMPANIES, random_state=RANDOM_STATE).reset_index(drop=True)

    rng = np.random.default_rng(RANDOM_STATE)
    months = pd.date_range(START_DATE, periods=N_MONTHS, freq="MS")

    records = []
    for company_id, row in companies.iterrows():
        records.extend(generate_company_cashflow(row, company_id, months, rng))

    cashflow = pd.DataFrame(records)
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SYNTH_DIR / "monthly_cashflow.csv"
    cashflow.to_csv(out_path, index=False)

    negative_share = (cashflow["net_cashflow"] < 0).mean()
    print(f"Companies: {cashflow['company_id'].nunique()}")
    print(f"Months per company: {cashflow.groupby('company_id').size().iloc[0]}")
    print(f"Negative net cash-flow months: {negative_share:.2%}")
    print(cashflow.describe().round(2).to_string())
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    run()
