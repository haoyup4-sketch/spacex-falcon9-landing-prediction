"""Run the Falcon 9 first-stage recovery prediction workflow."""
import argparse

from src.analysis import run_eda, run_sql_analysis
from src.data_collection import build_landing_dataframe, fetch_api_data
from src.modeling import compare_models
from src.preprocessing import DATA_PATH, clean_launch_data, load_processed_data


def main():
    parser = argparse.ArgumentParser(description="Falcon 9 first-stage recovery prediction")
    parser.add_argument(
        "--skip-collection", action="store_true",
        help="Use the previously saved processed CSV instead of calling the API.",
    )
    args = parser.parse_args()

    if args.skip_collection:
        df = load_processed_data()
    else:
        print("\n[1/4] Collecting Falcon 9 recovery-attempt data from Launch Library 2")
        raw = fetch_api_data()
        landing_records = build_landing_dataframe(raw)
        print(f"Prepared {len(landing_records)} recovery attempts with known outcomes.")
        df = clean_launch_data(landing_records)

    print("\n[2/4] Exploratory data analysis")
    run_eda(df)

    print("\n[3/4] SQL analysis")
    print(run_sql_analysis(df).to_string(index=False))

    print("\n[4/4] Machine learning")
    metrics, best = compare_models(df)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nBest model by F1 score (tie-break: accuracy): {best}")
    print(f"Processed data: {DATA_PATH}")
    print("Generated artifacts: results/")


if __name__ == "__main__":
    main()
