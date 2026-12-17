"""Feature preparation for Falcon 9 recovery-attempt classification."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = PROCESSED_DIR / "falcon9_landings.csv"

# BoosterSerial and FlightProven are retained for audit/traceability only.
# FlightProven is a launcher-level status in the API and may reflect later
# booster history rather than the state known at the specific recovery attempt.
FEATURES = ["FlightNumber", "Reused", "LandingLocation", "LandingType"]
TARGET = "LandingSuccess"
NUMERIC_FEATURES = ["FlightNumber"]
CATEGORICAL_FEATURES = ["LandingLocation", "LandingType"]
BOOLEAN_FEATURES = ["Reused"]


def clean_launch_data(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Clean records without dropping rows for missing predictor or ID fields.

    Duplicate removal is applied only to non-null LandingID values. Pandas
    treats all null IDs as duplicates under drop_duplicates, which previously
    collapsed otherwise valid records into a single row.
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
        has_id = clean["LandingID"].notna()
        identified = clean.loc[has_id].drop_duplicates(subset=["LandingID"], keep="first")
        unidentified = clean.loc[~has_id]
        clean = pd.concat([identified, unidentified], ignore_index=True)

    clean = clean.reset_index(drop=True)
    if save:
        clean.to_csv(DATA_PATH, index=False)
    return clean


def load_processed_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Run python -m src.main first.")
    return pd.read_csv(DATA_PATH)
