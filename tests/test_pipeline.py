import unittest

import pandas as pd

from src.data_collection import build_landing_dataframe
from src.preprocessing import clean_launch_data, FEATURES, TARGET


class PipelineTests(unittest.TestCase):
    def sample_api_payload(self):
        return {
            "landings": [
                {
                    "id": 101,
                    "attempt": True,
                    "success": True,
                    "landing_type": {"name": "ASDS"},
                    "landing_location": {"name": "Autonomous Spaceport Drone Ship"},
                    "firststage": {
                        "reused": False,
                        "launcher_flight_number": 2,
                        "launcher": {
                            "serial_number": "B1051",
                            "flight_proven": True,
                            "launcher_config": {"id": 164, "name": "Falcon 9"},
                        },
                    },
                },
                {
                    "id": 102,
                    "attempt": True,
                    "success": False,
                    "landing_type": {"name": "RTLS"},
                    "landing_location": {"name": "Landing Zone 1"},
                    "firststage": {
                        "reused": True,
                        "launcher_flight_number": 5,
                        "launcher": {
                            "serial_number": "B1048",
                            "flight_proven": True,
                            "launcher_config": {"id": 14, "name": "Falcon 9"},
                        },
                    },
                },
                {
                    "id": 103,
                    "attempt": False,
                    "success": None,
                    "landing_type": {"name": "Expended"},
                    "landing_location": {"name": "Atlantic Ocean"},
                    "firststage": {
                        "reused": False,
                        "launcher_flight_number": 1,
                        "launcher": {
                            "serial_number": "B0003",
                            "flight_proven": True,
                            "launcher_config": {"id": 169, "name": "Falcon 9"},
                        },
                    },
                },
                {
                    "id": 104,
                    "attempt": True,
                    "success": True,
                    "landing_type": {"name": "ASDS"},
                    "landing_location": {"name": "Drone Ship"},
                    "firststage": {
                        "reused": False,
                        "launcher_flight_number": 1,
                        "launcher": {
                            "serial_number": "B1052",
                            "flight_proven": True,
                            "launcher_config": {"id": 161, "name": "Falcon Heavy"},
                        },
                    },
                },
            ]
        }

    def test_builder_keeps_only_known_falcon9_recovery_attempts(self):
        df = build_landing_dataframe(self.sample_api_payload())
        self.assertEqual(len(df), 2)
        self.assertEqual(df["LandingSuccess"].tolist(), [1, 0])
        self.assertEqual(df.iloc[0]["BoosterSerial"], "B1051")

    def test_cleaning_preserves_binary_target_and_model_features(self):
        raw = build_landing_dataframe(self.sample_api_payload())
        clean = clean_launch_data(raw)
        self.assertTrue(set(clean[TARGET].unique()).issubset({0, 1}))
        self.assertTrue(set(FEATURES).issubset(clean.columns))


if __name__ == "__main__":
    unittest.main()
