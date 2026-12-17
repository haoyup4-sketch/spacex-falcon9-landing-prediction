import unittest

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

    def test_builder_removes_exact_duplicate_landing_ids(self):
        payload = self.sample_api_payload()
        payload["landings"].append(dict(payload["landings"][0]))
        df = build_landing_dataframe(payload)
        self.assertEqual(len(df), 2)
        self.assertEqual(df["LandingID"].nunique(), 2)

    def test_builder_rejects_conflicting_records_with_same_landing_id(self):
        payload = self.sample_api_payload()
        conflicting = dict(payload["landings"][0])
        conflicting["success"] = False
        payload["landings"].append(conflicting)
        with self.assertRaisesRegex(ValueError, "Conflicting.*LandingID 101"):
            build_landing_dataframe(payload)

    def test_cleaning_preserves_binary_target_and_model_features(self):
        raw = build_landing_dataframe(self.sample_api_payload())
        clean = clean_launch_data(raw, save=False)
        self.assertTrue(set(clean[TARGET].unique()).issubset({0, 1}))
        self.assertTrue(set(FEATURES).issubset(clean.columns))
        self.assertEqual(len(clean), 2)

    def test_potentially_time_leaking_fields_are_excluded_from_features(self):
        self.assertNotIn("FlightProven", FEATURES)
        self.assertNotIn("BoosterSerial", FEATURES)
        self.assertEqual(
            FEATURES,
            ["FlightNumber", "Reused", "LandingLocation", "LandingType"],
        )

    def test_missing_predictor_is_retained_for_pipeline_imputation(self):
        raw = build_landing_dataframe(self.sample_api_payload())
        raw.loc[0, "FlightNumber"] = None
        clean = clean_launch_data(raw, save=False)
        self.assertEqual(len(clean), 2)
        self.assertEqual(clean["FlightNumber"].isna().sum(), 1)

    def test_rows_with_missing_landing_ids_are_not_collapsed(self):
        raw = build_landing_dataframe(self.sample_api_payload())
        raw.loc[:, "LandingID"] = None
        clean = clean_launch_data(raw, save=False)
        self.assertEqual(len(clean), 2)
        self.assertEqual(clean["LandingID"].isna().sum(), 2)


if __name__ == "__main__":
    unittest.main()
