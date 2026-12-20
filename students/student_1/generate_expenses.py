# students/student_1/generate_expenses.py
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
SYNTH_DIR = Path("data/synthetic")
N_COMPANIES = 500
N_MONTHS = 36
START_DATE = "2024-01-01"
ANOMALY_RATE = 0.02
RANDOM_STATE = 42

# category: share of company's monthly revenue
CATEGORIES = {
    "rent": 0.10,
    "salaries": 0.40,
    "utilities": 0.03,
    "supplies": 0.07,
}


def generate_company_expenses(company_id: int, months, rng) -> list:
    """Simulate normal monthly expenses by category for one company."""
    base_revenue = rng.lognormal(mean=13, sigma=0.6)
    records = []
    for month in months:
        for category, share in CATEGORIES.items():
            amount = base_revenue * share * (1 + rng.normal(0, 0.05))
            records.append({
                "company_id": company_id,
                "month": month.strftime("%Y-%m"),
                "category": category,
                "amount": round(max(amount, 0.0), 2),
            })
    return records


def inject_anomalies(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Multiply randomly chosen expenses by a large factor and label them."""
    df = df.copy()
    df["is_anomaly"] = 0
    mask = rng.random(len(df)) < ANOMALY_RATE
    factors = rng.uniform(2.5, 5.0, size=mask.sum())
    df.loc[mask, "amount"] = (df.loc[mask, "amount"] * factors).round(2)
    df.loc[mask, "is_anomaly"] = 1
    return df


def run() -> None:
    train = pd.read_csv(PROCESSED_DIR / "polish_year1_train.csv")
    companies = train.sample(N_COMPANIES, random_state=RANDOM_STATE).reset_index(drop=True)

    rng = np.random.default_rng(RANDOM_STATE)
    months = pd.date_range(START_DATE, periods=N_MONTHS, freq="MS")

    records = []
    for company_id in range(len(companies)):
        records.extend(generate_company_expenses(company_id, months, rng))

    expenses = pd.DataFrame(records)
    expenses = inject_anomalies(expenses, rng)

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SYNTH_DIR / "monthly_expenses.csv"
    expenses.to_csv(out_path, index=False)

    print(f"Rows: {len(expenses)}")
    print(f"Anomalies: {expenses['is_anomaly'].sum()} ({expenses['is_anomaly'].mean():.2%})")
    print(expenses.groupby("category")["amount"].describe().round(0).to_string())
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    run()
