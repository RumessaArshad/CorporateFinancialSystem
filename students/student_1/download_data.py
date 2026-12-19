
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from scipy.io import arff

URL = "https://archive.ics.uci.edu/static/public/365/polish+companies+bankruptcy+data.zip"
RAW_DIR = Path("data/raw/polish")


def download_and_extract() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading dataset...")
    with urllib.request.urlopen(URL) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(RAW_DIR)
    print(f"Extracted files to {RAW_DIR}")


def load_year(year: int) -> pd.DataFrame:
    """Load one forecast horizon (1 to 5 years) as a DataFrame."""
    data, _meta = arff.loadarff(RAW_DIR / f"{year}year.arff")
    df = pd.DataFrame(data)
    # Class labels are stored as bytes like b'0' and b'1'
    df["class"] = df["class"].str.decode("utf-8").astype(int)
    return df


if __name__ == "__main__":
    download_and_extract()
    df = load_year(1)
    print(df.shape)
    print(df["class"].value_counts())
