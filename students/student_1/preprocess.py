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
DROP_COLS = ["Attr37"]  # dropped explicitly, as decided in the project
TARGET = "class"


def preprocess(year: int = 1, test_size: float = 0.2, random_state: int = 42, raw: pd.DataFrame | None = None):
    """Return (train, test, imputer). Pass `raw` to use a DataFrame instead of loading the ARFF file."""
    df = load_year(year) if raw is None else raw.copy()

    # 1. Drop Attr37 and any column with too many missing values
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    missing_pct = df.isna().mean() * 100
    too_sparse = missing_pct[missing_pct > MAX_MISSING_PCT].index.difference([TARGET])
    df = df.drop(columns=too_sparse)
    print(f"Dropped columns: {list(too_sparse)}")

    # 2. Stratified split so both splits keep the same bankruptcy ratio
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # 3. Fit imputer on training data only to avoid data leakage
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)

    train = X_train_imp.assign(class_=y_train.values)
    test = X_test_imp.assign(class_=y_test.values)
    return train, test, imputer


def save_splits(train: pd.DataFrame, test: pd.DataFrame, imputer, year: int = 1) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / f"polish_year{year}_train.csv", index=False)
    test.to_csv(PROCESSED_DIR / f"polish_year{year}_test.csv", index=False)
    joblib.dump(imputer, MODELS_DIR / f"imputer_year{year}.joblib")


def main(year: int = 1) -> None:
    train, test, imputer = preprocess(year=year)
    save_splits(train, test, imputer, year=year)
    print(f"Train: {train.shape}, Test: {test.shape}")
    print("Train bankrupt share:", round(train["class_"].mean() * 100, 2), "%")
    print("Test bankrupt share:", round(test["class_"].mean() * 100, 2), "%")


if __name__ == "__main__":
    main(year=1)
