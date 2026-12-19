"""Clean the Polish bankruptcy data: impute missing values and save processed splits."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from download_data import load_year

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
MAX_MISSING_PCT = 30.0  # drop columns with more missing values than this


def preprocess(year: int = 1, test_size: float = 0.2, random_state: int = 42):
    df = load_year(year)

    # 1. Drop columns with too many missing values (none expected for year 1)
    missing_pct = df.isna().mean() * 100
    too_sparse = missing_pct[missing_pct > MAX_MISSING_PCT].index.difference(["class"])
    df = df.drop(columns=too_sparse)
    print(f"Dropped columns: {list(too_sparse)}")

    # 2. Stratified split so both splits keep the same bankruptcy ratio
    X = df.drop(columns="class")
    y = df["class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # 3. Fit imputer on training data only to avoid data leakage
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns)

    # 4. Save processed splits and the fitted imputer
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train = X_train.assign(class_=y_train.values)
    test = X_test.assign(class_=y_test.values)
    train.to_csv(PROCESSED_DIR / f"polish_year{year}_train.csv", index=False)
    test.to_csv(PROCESSED_DIR / f"polish_year{year}_test.csv", index=False)
    joblib.dump(imputer, MODELS_DIR / f"imputer_year{year}.joblib")

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print("Train bankrupt share:", round(y_train.mean() * 100, 2), "%")
    print("Test bankrupt share:", round(y_test.mean() * 100, 2), "%")


if __name__ == "__main__":
    preprocess(year=1)
