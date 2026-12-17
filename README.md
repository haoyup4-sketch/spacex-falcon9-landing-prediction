# SpaceX Falcon 9 First-Stage Landing Prediction

An end-to-end data science project investigating whether historical Falcon 9 mission characteristics can help predict first-stage landing success.

**Research question:** Can information available about a Falcon 9 mission help predict whether its first stage will land successfully?

This is an independent educational analysis, not affiliated with SpaceX or IBM. It follows the broad workflow of the IBM Applied Data Science Capstone while keeping the pipeline reproducible.

## Workflow

1. **Data collection:** retrieve historical launches, rocket, payload, and launch-site records from the public SpaceX API.
2. **Web scraping:** optionally collect a supplementary Falcon 9 launch-history table from Wikipedia. It is stored separately and is not silently mixed into the modeling data.
3. **Data wrangling:** filter Falcon 9 missions, derive a first-stage landing label, aggregate payload mass, and prepare features.
4. **EDA:** examine outcomes by launch site, orbit, payload mass, and booster flight number.
5. **SQL:** load the prepared data into SQLite and run aggregation queries.
6. **Geospatial analysis:** create an interactive Folium map of launch sites and observed outcomes.
7. **Machine learning:** compare Logistic Regression, SVM, Decision Tree, and KNN classifiers.

## Repository structure

```text
spacex-falcon9-landing-prediction/
├── data/raw/                 # Downloaded API JSON and optional scrape
├── data/processed/           # Model-ready dataset
├── results/                  # Generated charts, metrics, map, predictions
├── notebooks/                # Space for exploratory notebooks
├── src/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── analysis.py
│   ├── modeling.py
│   └── main.py
├── requirements.txt
└── README.md
```

## Quick start

Python 3.10+ is recommended.

```bash
git clone https://github.com/haoyup4-sketch/spacex-falcon9-landing-prediction.git
cd spacex-falcon9-landing-prediction
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate       # Windows
pip install -r requirements.txt
python -m src.main
```

The complete workflow downloads data, prepares the dataset, performs EDA and SQL analysis, creates a map, and evaluates the classifiers. An internet connection is required for fresh collection.

After the first successful run, the processed CSV is saved to `data/processed/falcon9_landings.csv`. Reuse it without downloading again:

```bash
python -m src.main --skip-collection
```

Optional supplementary web scraping:

```bash
python -m src.data_collection --scrape
```

Wikipedia may change its page structure or restrict automated requests. Scraping failure does not stop the primary API workflow.

## Data and target definition

Primary source: [SpaceX API](https://github.com/r-spacex/SpaceX-API). The pipeline retrieves launch records and supporting rocket, payload, and launch-site metadata.

The binary target, `LandingSuccess`, comes from the first recorded core's `landing_success` field:

- `1` — the first-stage core is recorded as having landed successfully.
- `0` — the first-stage core is recorded as not having landed successfully.

Records with unknown landing outcomes are excluded from supervised training rather than being mislabeled as failures.

Features include flight number, payload mass, orbit, launch site, booster flight number, grid fins, reuse indicators, landing legs, and launch year/month. Missing values are imputed inside the modeling pipeline.

**Limitations:** these are observational historical records; predictive associations do not establish causation. A random train/test split does not guarantee performance on future missions. A chronological holdout is a valuable next step.

## Model evaluation

All preprocessing is fitted inside a scikit-learn pipeline to reduce data leakage. A stratified 80/20 train/test split is used. The project reports accuracy, precision, recall, F1-score, and confusion matrices.

Test accuracy is calculated at runtime and saved in `results/model_metrics.csv`. **No accuracy figure is hard-coded in this README.** Results may vary with the live API data and package versions.

## Tests

Run the lightweight unit tests with the standard library:

```bash
python -m unittest discover -s tests -v
```

The tests validate API-response transformation, exclusion of unknown/non-Falcon-9 records, and basic preprocessing behavior. They do not require a live API request.

## Generated outputs

- `results/landing_outcomes.png`
- `results/landing_rate_by_site.png`
- `results/payload_mass_distribution.png`
- `results/model_comparison.png`
- `results/confusion_matrix_*.png`
- `results/launch_sites_map.html`
- `results/model_metrics.csv`
- `results/test_predictions.csv`
- `results/best_model.joblib`
- `data/processed/falcon9_landings.csv`

Generated data and model artifacts are excluded from Git by default; reproduce them by running the pipeline.

## Technologies

Python · Requests · BeautifulSoup · Pandas · NumPy · SQLite · Matplotlib · Seaborn · Folium · Scikit-learn · Joblib

## References

- [SpaceX API](https://github.com/r-spacex/SpaceX-API)
- [IBM Applied Data Science Capstone](https://www.coursera.org/learn/applied-data-science-capstone)
- [scikit-learn documentation](https://scikit-learn.org/stable/)

## License

MIT License. See LICENSE.
