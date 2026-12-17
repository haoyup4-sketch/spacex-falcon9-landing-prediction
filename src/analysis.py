"""Exploratory and SQL analysis for Falcon 9 recovery attempts."""
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def run_eda(df: pd.DataFrame):
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="LandingSuccess", ax=ax)
    ax.set(
        title="Falcon 9 First-Stage Recovery Attempt Outcomes",
        xlabel="Recovery success (0 = No, 1 = Yes)",
        ylabel="Attempt count",
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "landing_outcomes.png", dpi=160)
    plt.close(fig)

    rates = df.groupby("LandingType")["LandingSuccess"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    rates.plot(kind="barh", ax=ax)
    ax.set(
        title="Observed Recovery Success Rate by Landing Type",
        xlabel="Observed success rate",
        ylabel="Landing type",
        xlim=(0, 1),
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "success_rate_by_landing_type.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x="FlightNumber", hue="LandingSuccess", bins=15, multiple="dodge", ax=ax)
    ax.set(
        title="Booster Flight Number by Recovery Outcome",
        xlabel="Flight number of the first-stage booster",
        ylabel="Attempt count",
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "booster_flight_number_distribution.png", dpi=160)
    plt.close(fig)


def run_sql_analysis(df: pd.DataFrame) -> pd.DataFrame:
    with sqlite3.connect(":memory:") as con:
        df.to_sql("landings", con, index=False, if_exists="replace")
        query = """SELECT LandingType, COUNT(*) AS attempt_count,
                   ROUND(AVG(LandingSuccess), 3) AS recovery_success_rate
                   FROM landings GROUP BY LandingType ORDER BY attempt_count DESC"""
        summary = pd.read_sql_query(query, con)
    summary.to_csv(RESULTS / "sql_success_rate_by_landing_type.csv", index=False)
    return summary
