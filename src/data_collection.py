"""Collect Falcon 9 first-stage landing records from Launch Library 2."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from io import StringIO

BASE_URL = "https://ll.thespacedevs.com/2.2.0"
LANDINGS_URL = f"{BASE_URL}/landings/"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Falcon9-Landing-Analysis/1.0 (educational research project)"}

# Launch Library 2 launcher configuration IDs:
# 14 = Falcon 9 v1.1, 164 = Falcon 9 Block 5, 169 = Falcon 9 v1.0.
FALCON_9_CONFIG_IDS = {14, 164, 169}
RAW_DATA_PATH = RAW_DIR / "falcon9_landings_api.json"


def deduplicate_landing_records(landings: list[dict]) -> tuple[list[dict], int]:
    """Remove exact duplicate records by ID and reject conflicting versions.

    Records without an ID are retained because they cannot be safely matched.
    Repeated IDs are removed only when their complete JSON content is identical.
    """
    unique = []
    seen = {}
    duplicates_removed = 0
    for landing in landings:
        landing_id = landing.get("id")
        if landing_id is None:
            unique.append(landing)
            continue
        fingerprint = json.dumps(landing, sort_keys=True, ensure_ascii=False, default=str)
        if landing_id in seen:
            if seen[landing_id] != fingerprint:
                raise ValueError(
                    f"Conflicting Launch Library 2 records share LandingID {landing_id}; "
                    "refusing to discard either record."
                )
            duplicates_removed += 1
            continue
        seen[landing_id] = fingerprint
        unique.append(landing)
    return unique, duplicates_removed



def get_json(url: str, params: dict | None = None) -> dict:
    """GET JSON with bounded retries for transient server errors and rate limits."""
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=45)
            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", "60"))
                if retry_after > 120:
                    raise RuntimeError(
                        f"Launch Library 2 rate limit reached. Retry after about "
                        f"{retry_after} seconds, then run the command again."
                    )
                print(f"Rate limited; waiting {retry_after} seconds before retrying...")
                time.sleep(retry_after)
                continue
            if response.status_code in {500, 502, 503, 504, 522, 524} and attempt < 3:
                wait = 2 ** attempt
                print(f"Temporary API error ({response.status_code}); retrying in {wait}s...")
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unable to retrieve JSON after repeated attempts.")


def fetch_api_data() -> dict:
    """Fetch all Falcon 9 landing records, following API pagination links."""
    params = {
        "launcher_config__ids": ",".join(str(x) for x in sorted(FALCON_9_CONFIG_IDS)),
        "limit": 100,
        "mode": "detailed",
        "format": "json",
    }
    url = LANDINGS_URL
    landings = []
    visited = set()
    page = 0

    while url:
        if url in visited:
            raise RuntimeError("API pagination returned a repeated URL; stopping safely.")
        visited.add(url)
        page += 1
        if page > 30:
            raise RuntimeError("Stopped after 30 API pages to avoid an unbounded download.")
        print(f"Downloading Falcon 9 landing records (page {page})...")
        payload = get_json(url, params=params if page == 1 else None)
        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError("Unexpected Launch Library 2 response: 'results' is not a list.")
        landings.extend(results)
        url = payload.get("next")
        params = None

    if not landings:
        raise ValueError("Launch Library 2 returned no landing records for the Falcon 9 configurations.")

    landings, duplicates_removed = deduplicate_landing_records(landings)
    if duplicates_removed:
        print(f"Removed {duplicates_removed} exact duplicate landing records by LandingID.")

    with RAW_DATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(landings, file, ensure_ascii=False, indent=2)
    print(f"Saved {len(landings)} raw landing records to {RAW_DATA_PATH}")
    return {"landings": landings}


def load_cached_api_data() -> dict:
    """Load a previously downloaded API payload without making network requests."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cached raw data not found at {RAW_DATA_PATH}. Run without "
            "--use-cached-raw once to download the source records."
        )
    with RAW_DATA_PATH.open("r", encoding="utf-8") as file:
        landings = json.load(file)
    if not isinstance(landings, list) or not landings:
        raise ValueError(f"Cached raw data at {RAW_DATA_PATH} is empty or invalid.")
    print(f"Loaded {len(landings)} cached raw landing records from {RAW_DATA_PATH}")
    return {"landings": landings}


def build_landing_dataframe(data: dict) -> pd.DataFrame:
    """Create one row per unique documented Falcon 9 recovery attempt with a known outcome."""
    landings, duplicates_removed = deduplicate_landing_records(data.get("landings", []))
    if duplicates_removed:
        print(f"Removed {duplicates_removed} exact duplicate landing records by LandingID.")

    rows = []
    for landing in landings:
        firststage = landing.get("firststage") or {}
        launcher = firststage.get("launcher") or {}
        config = launcher.get("launcher_config") or {}

        config_id = config.get("id")
        if config_id is not None and config_id not in FALCON_9_CONFIG_IDS:
            continue
        # The endpoint is already filtered to Falcon 9 configurations. This fallback
        # also supports API responses that omit nested configuration details.
        if config_id is None and not launcher.get("serial_number"):
            continue

        # Restrict the target to actual recovery attempts with a recorded binary outcome.
        # No-attempt/expended records have success=null and are not mislabeled.
        if landing.get("attempt") is not True or not isinstance(landing.get("success"), bool):
            continue

        landing_type = landing.get("landing_type") or {}
        location = landing.get("landing_location") or {}
        rows.append({
            "LandingID": landing.get("id"),
            "FlightNumber": firststage.get("launcher_flight_number"),
            "Reused": firststage.get("reused"),
            "FlightProven": launcher.get("flight_proven"),
            "BoosterSerial": launcher.get("serial_number"),
            "LandingLocation": location.get("name"),
            "LandingType": landing_type.get("name"),
            "LandingSuccess": int(landing["success"]),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            "No Falcon 9 recovery attempts with known outcomes were returned. "
            "Check the API response or its configuration filters."
        )
    return df.sort_values(["LandingID"]).reset_index(drop=True)


def scrape_wikipedia_table() -> pd.DataFrame:
    """Optional supplementary scrape; not mixed into the supervised dataset."""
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
    import argparse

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
