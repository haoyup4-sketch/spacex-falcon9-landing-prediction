"""Run the Falcon 9 recovery probability and prediction workflow."""
import argparse

from src.analysis import run_eda, run_sql_analysis
from src.data_collection import (
    build_landing_dataframe, fetch_api_data, load_cached_api_data,
)
from src.modeling import compare_models
from src.preprocessing import DATA_PATH, TARGET, clean_launch_data, load_processed_data
from src.statistical_analysis import run_statistical_analysis


def main():
    parser = argparse.ArgumentParser(
        description="Mathematical and statistical analysis of Falcon 9 recovery outcomes"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--skip-collection", action="store_true",
        help="Use the previously saved processed CSV without rebuilding it.",
    )
    modes.add_argument(
        "--use-cached-raw", action="store_true",
        help="Rebuild the processed dataset from the saved raw API JSON without network access.",
    )
    args = parser.parse_args()

    if args.skip_collection:
        df = load_processed_data()
    else:
        if args.use_cached_raw:
            print("\n[1/5] Rebuilding dataset from cached Launch Library 2 records")
            raw = load_cached_api_data()
        else:
            print("\n[1/5] Collecting Falcon 9 recovery-attempt data from Launch Library 2")
            raw = fetch_api_data()

        landing_records = build_landing_dataframe(raw)
        print(f"Prepared {len(landing_records)} recovery attempts with known outcomes.")
        df = clean_launch_data(landing_records)

    print(f"\nDataset size: {len(df)} recovery attempts")
    print("Target distribution:")
    print(df[TARGET].value_counts(dropna=False).sort_index().to_string())

    print("\n[2/5] Exploratory data analysis")
    run_eda(df)

    print("\n[3/5] SQL group analysis")
    print(run_sql_analysis(df).to_string(index=False))

    print("\n[4/5] Probability, statistical inference, and mathematical modeling")
    stats = run_statistical_analysis(df)
    low, high = stats["ci95"]
    print(
        f"Overall recovery success rate: {stats['success_rate']:.3%} "
        f"(95% Wilson CI: {low:.3%} to {high:.3%})"
    )
    print(f"Observed attempts: {stats['attempts']} | "
          f"successes: {stats['successes']} | failures: {stats['failures']}")
    if not stats["tests"].empty:
        print("\nStatistical tests:")
        print(stats["tests"][["Test", "PValue", "Effect"]].to_string(
            index=False, float_format=lambda x: f"{x:.4g}"
        ))
    print("\nLogistic regression coefficients (largest absolute effects first):")
    print(stats["coefficients"].head(10).to_string(index=False))

    print("\n[5/5] Supplementary machine-learning comparison")
    metrics, best = compare_models(df)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nBest supplementary ML model by Macro-F1: {best}")
    print(f"Processed data: {DATA_PATH}")
    print("Generated artifacts: results/")


if __name__ == "__main__":
    main()
