"""Run the full SpaceX Falcon 9 landing prediction workflow."""
import argparse
from src.analysis import create_launch_map, run_eda, run_sql_analysis
from src.data_collection import build_launch_dataframe, fetch_api_data
from src.modeling import compare_models
from src.preprocessing import DATA_PATH, clean_launch_data, load_processed_data

def main():
    parser = argparse.ArgumentParser(description="Falcon 9 landing success analysis")
    parser.add_argument("--skip-collection", action="store_true",
                        help="Use the previously saved processed CSV.")
    args = parser.parse_args()
    if args.skip_collection:
        df = load_processed_data()
    else:
        print("\n[1/5] Collecting public SpaceX API data")
        raw = fetch_api_data()
        launches = build_launch_dataframe(raw)
        print(f"Collected {len(launches)} Falcon 9 launches with known landing outcomes.")
        df = clean_launch_data(launches)
    print("\n[2/5] Exploratory data analysis")
    run_eda(df)
    print("\n[3/5] SQL analysis")
    print(run_sql_analysis(df).to_string(index=False))
    print("\n[4/5] Geospatial visualization")
    create_launch_map(df)
    print("\n[5/5] Machine learning")
    metrics, best = compare_models(df)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nBest model by F1 score (tie-break: accuracy): {best}")
    print(f"Processed data: {DATA_PATH}")
    print("Generated artifacts: results/")

if __name__ == "__main__":
    main()
