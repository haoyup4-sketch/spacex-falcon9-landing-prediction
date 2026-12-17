"""Collect SpaceX API data and optionally scrape a supplementary Wikipedia table."""
from __future__ import annotations
import argparse
import json
from io import StringIO
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://api.spacexdata.com/v4"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Falcon9-Landing-Analysis/1.0 (educational project)"}

def get_json(path: str):
    response = requests.get(f"{BASE_URL}/{path.lstrip('/')}", headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()

def fetch_api_data() -> dict:
    endpoints = {
        "launches": "launches/past",
        "rockets": "rockets",
        "launchpads": "launchpads",
        "payloads": "payloads",
        "cores": "cores",
    }
    data = {}
    for name, endpoint in endpoints.items():
        print(f"Downloading {name}...")
        data[name] = get_json(endpoint)
        with (RAW_DIR / f"{name}.json").open("w", encoding="utf-8") as f:
            json.dump(data[name], f, ensure_ascii=False, indent=2)
    return data

def _lookup(items):
    return {item.get("id"): item for item in items if item.get("id")}

def build_launch_dataframe(data: dict) -> pd.DataFrame:
    rockets = _lookup(data["rockets"])
    pads = _lookup(data["launchpads"])
    payloads = _lookup(data["payloads"])
    core_records = _lookup(data.get("cores", []))
    rows = []
    for launch in data["launches"]:
        rocket = rockets.get(launch.get("rocket"), {})
        if rocket.get("name") != "Falcon 9":
            continue
        cores = launch.get("cores") or []
        if not cores:
            continue
        core = cores[0]
        outcome = core.get("landing_success")
        if outcome is None:
            continue
        core_detail = core_records.get(core.get("core"), {})
        payload_rows = [payloads.get(pid, {}) for pid in (launch.get("payloads") or [])]
        masses = [p.get("payload_mass_kg") for p in payload_rows]
        masses = [float(m) for m in masses if m is not None]
        pad = pads.get(launch.get("launchpad"), {})
        date = pd.to_datetime(launch.get("date_utc"), errors="coerce", utc=True)
        flight_count = core.get("flight")
        rows.append({
            "FlightNumber": launch.get("flight_number"),
            "Date": launch.get("date_utc"),
            "Year": date.year if pd.notna(date) else None,
            "Month": date.month if pd.notna(date) else None,
            "BoosterVersion": rocket.get("name"),
            "PayloadMass": sum(masses) if masses else None,
            "Orbit": next((p.get("orbit") for p in payload_rows if p.get("orbit")), None),
            "LaunchSite": pad.get("name"),
            "Latitude": pad.get("latitude"),
            "Longitude": pad.get("longitude"),
            "Flights": flight_count,
            "GridFins": core.get("gridfins"),
            "Reused": core.get("reused"),
            "Legs": core.get("legs"),
            "Block": core_detail.get("block"),
            "ReusedCount": core_detail.get("reuse_count", max((flight_count or 1) - 1, 0)),
            "LandingSuccess": int(bool(outcome)),
            "LandingType": core.get("landing_type"),
            "MissionName": launch.get("name"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No Falcon 9 launches with known first-core landing outcomes were returned.")
    return df.sort_values("FlightNumber").reset_index(drop=True)

def scrape_wikipedia_table() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_Falcon_9_and_Falcon_Heavy_launches"
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    tables = soup.select("table.wikitable")
    if not tables:
        raise ValueError("No Wikipedia launch-history table found; page layout may have changed.")
    frames = pd.read_html(StringIO(str(tables[0])))
    if not frames:
        raise ValueError("Could not parse the launch-history table.")
    return frames[0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scrape", action="store_true", help="Scrape a supplementary Wikipedia table.")
    args = parser.parse_args()
    if args.scrape:
        df = scrape_wikipedia_table()
        path = RAW_DIR / "wikipedia_launch_history.csv"
        df.to_csv(path, index=False)
        print(f"Saved supplementary scrape: {path}")

if __name__ == "__main__":
    main()
