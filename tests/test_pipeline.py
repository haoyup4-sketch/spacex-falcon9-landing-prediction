import unittest
import pandas as pd

from src.data_collection import build_launch_dataframe
from src.preprocessing import clean_launch_data, FEATURES, TARGET

class PipelineTests(unittest.TestCase):
    def sample_api_payload(self):
        return {
            "launches": [
                {
                    "id": "launch-1", "flight_number": 10,
                    "date_utc": "2020-01-01T00:00:00.000Z",
                    "rocket": "rocket-1", "launchpad": "pad-1",
                    "payloads": ["payload-1"], "name": "Test mission",
                    "cores": [{
                        "core": "core-1", "flight": 2, "gridfins": True,
                        "reused": True, "legs": True, "landing_success": True,
                        "landing_type": "ASDS"
                    }]
                },
                {
                    "id": "launch-2", "flight_number": 11,
                    "date_utc": "2020-02-01T00:00:00.000Z",
                    "rocket": "rocket-1", "launchpad": "pad-1",
                    "payloads": ["payload-1"], "name": "Unknown outcome",
                    "cores": [{"core": "core-1", "flight": 3, "landing_success": None}]
                },
                {
                    "id": "launch-3", "flight_number": 12,
                    "date_utc": "2020-03-01T00:00:00.000Z",
                    "rocket": "rocket-2", "launchpad": "pad-1",
                    "payloads": [], "name": "Other rocket",
                    "cores": [{"core": "core-2", "flight": 1, "landing_success": False}]
                }
            ],
            "rockets": [
                {"id": "rocket-1", "name": "Falcon 9"},
                {"id": "rocket-2", "name": "Falcon Heavy"}
            ],
            "launchpads": [
                {"id": "pad-1", "name": "Test Launch Site", "latitude": 1.0, "longitude": 2.0}
            ],
            "payloads": [
                {"id": "payload-1", "payload_mass_kg": 500, "orbit": "LEO"}
            ],
            "cores": [
                {"id": "core-1", "block": 5, "reuse_count": 2}
            ]
        }

    def test_builder_filters_unknown_outcomes_and_non_falcon9(self):
        df = build_launch_dataframe(self.sample_api_payload())
        self.assertEqual(len(df), 1)
        self.assertEqual(int(df.iloc[0]["LandingSuccess"]), 1)
        self.assertEqual(df.iloc[0]["PayloadMass"], 500)
        self.assertEqual(df.iloc[0]["Block"], 5)

    def test_cleaning_preserves_binary_target_and_model_features(self):
        raw = build_launch_dataframe(self.sample_api_payload())
        clean = clean_launch_data(raw)
        self.assertTrue(set(clean[TARGET].unique()).issubset({0, 1}))
        self.assertTrue(set(FEATURES).issubset(clean.columns))

if __name__ == "__main__":
    unittest.main()
