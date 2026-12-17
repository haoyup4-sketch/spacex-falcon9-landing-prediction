"""Exploratory, SQL, and geospatial analysis."""
import sqlite3
from pathlib import Path
import folium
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
    fig, ax = plt.subplots(figsize=(7,5))
    sns.countplot(data=df, x="LandingSuccess", ax=ax)
    ax.set(title="Falcon 9 First-Stage Landing Outcomes",
           xlabel="Landing success (0 = No, 1 = Yes)", ylabel="Launch count")
    fig.tight_layout()
    fig.savefig(RESULTS / "landing_outcomes.png", dpi=160)
    plt.close(fig)

    rates = df.groupby("LaunchSite", dropna=False)["LandingSuccess"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9,5))
    rates.plot(kind="barh", ax=ax)
    ax.set(title="Landing Success Rate by Launch Site", xlabel="Observed success rate",
           ylabel="Launch site", xlim=(0,1))
    fig.tight_layout()
    fig.savefig(RESULTS / "landing_rate_by_site.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,5))
    sns.histplot(data=df, x="PayloadMass", hue="LandingSuccess", bins=20, kde=True, ax=ax)
    ax.set(title="Payload Mass Distribution by Landing Outcome", xlabel="Total payload mass (kg)")
    fig.tight_layout()
    fig.savefig(RESULTS / "payload_mass_distribution.png", dpi=160)
    plt.close(fig)

def run_sql_analysis(df: pd.DataFrame) -> pd.DataFrame:
    with sqlite3.connect(":memory:") as con:
        df.to_sql("launches", con, index=False, if_exists="replace")
        query = """SELECT LaunchSite, COUNT(*) AS launch_count,
                   ROUND(AVG(LandingSuccess), 3) AS landing_success_rate
                   FROM launches GROUP BY LaunchSite ORDER BY launch_count DESC"""
        summary = pd.read_sql_query(query, con)
    summary.to_csv(RESULTS / "sql_landing_rate_by_site.csv", index=False)
    return summary

def create_launch_map(df: pd.DataFrame):
    sites = df.dropna(subset=["Latitude","Longitude"]).drop_duplicates("LaunchSite")
    if sites.empty:
        print("Skipping Folium map: launch-site coordinates are unavailable.")
        return
    center = [sites["Latitude"].mean(), sites["Longitude"].mean()]
    map_view = folium.Map(location=center, zoom_start=3, tiles="CartoDB positron")
    for _, site in sites.iterrows():
        group = df[df["LaunchSite"] == site["LaunchSite"]]
        rate = group["LandingSuccess"].mean()
        popup = (f"<b>{site['LaunchSite']}</b><br>Launches: {len(group)}"
                 f"<br>Observed landing success rate: {rate:.1%}")
        folium.CircleMarker(
            [site["Latitude"],site["Longitude"]], radius=8,
            color="green" if rate >= .5 else "red", fill=True, fill_opacity=.75,
            popup=folium.Popup(popup, max_width=280)
        ).add_to(map_view)
    map_view.save(RESULTS / "launch_sites_map.html")
