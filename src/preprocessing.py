"""Feature preparation for Falcon 9 recovery-attempt classification."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = PROCESSED_DIR / "falcon9_landings.csv"

# BoosterSerial is retained for traceability, but excluded from FEATURES to
# avoid memorizing individual boosters and overstating generalization.
FEATURES = ["FlightNumber", "Reused", "FlightProven", "LandingLocation", "LandingType"]
TARGET = "LandingSuccess"
NUMERIC_FEATURES = ["FlightNumber"]
CATEGORICAL_FEATURES = ["LandingLocation", "LandingType"]
BOOLEAN_FEATURES = ["Reused", "FlightProven"]


def clean_launch_data(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Clean recovery records; optionally persist the result.

    Missing predictor values are retained for pipeline imputation. Only records
    without a valid binary target are removed. Tests should pass save=False so
    synthetic fixtures never overwrite the user's processed dataset.
    """
    clean = df.copy()
    clean[TARGET] = pd.to_numeric(clean[TARGET], errors="coerce")
    clean = clean.dropna(subset=[TARGET])
    clean[TARGET] = clean[TARGET].astype(int)
    clean = clean[clean[TARGET].isin([0, 1])].copy()

    clean["FlightNumber"] = pd.to_numeric(clean["FlightNumber"], errors="coerce")
    for col in BOOLEAN_FEATURES:
        clean[col] = clean[col].map({True: 1, False: 0, 1: 1, 0: 0})

    if "LandingID" in clean.columns:
        clean = clean.drop_duplicates(subset=["LandingID"])

    clean = clean.reset_index(drop=True)
    if save:
        clean.to_csv(DATA_PATH, index=False)
    return clean


def load_processed_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Run python -m src.main first.")
    return pd.read_csv(DATA_PATH)
