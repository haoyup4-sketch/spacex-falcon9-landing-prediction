"""Feature preparation for Falcon 9 landing classification."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = PROCESSED_DIR / "falcon9_landings.csv"
FEATURES = ["FlightNumber","PayloadMass","Orbit","LaunchSite","Flights","GridFins",
            "Reused","Legs","Block","ReusedCount","Year","Month"]
TARGET = "LandingSuccess"
NUMERIC_FEATURES = ["FlightNumber","PayloadMass","Flights","Block","ReusedCount","Year","Month"]
CATEGORICAL_FEATURES = ["Orbit","LaunchSite"]
BOOLEAN_FEATURES = ["GridFins","Reused","Legs"]

def clean_launch_data(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy().dropna(subset=[TARGET])
    for col in NUMERIC_FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    for col in BOOLEAN_FEATURES:
        clean[col] = clean[col].map({True:1, False:0, 1:1, 0:0})
    clean[TARGET] = clean[TARGET].astype(int)
    clean = clean[clean[TARGET].isin([0,1])]
    clean = clean.drop_duplicates(subset=["FlightNumber"])
    clean.to_csv(DATA_PATH, index=False)
    return clean

def load_processed_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Run python -m src.main first.")
    return pd.read_csv(DATA_PATH)
