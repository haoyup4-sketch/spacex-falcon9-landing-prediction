# SpaceX Falcon 9 First-Stage Recovery Prediction

An end-to-end data science project exploring whether booster and planned recovery characteristics help predict the outcome of a Falcon 9 first-stage recovery attempt.

**Research question:** Among documented Falcon 9 first-stage recovery attempts, can pre-recovery characteristics help predict whether the booster recovery succeeds?

This is an independent educational project inspired by the workflow of the IBM Applied Data Science Capstone. It is not affiliated with SpaceX, IBM, or The Space Devs.

## Workflow

1. **Data collection:** retrieve Falcon 9 first-stage landing/recovery records from The Space Devs' Launch Library 2 API.
2. **Data wrangling:** remove exact duplicate landing records by `LandingID`; retain documented recovery attempts with a known binary outcome and exclude records with no attempt or unknown outcome.
3. **EDA:** examine recovery outcomes by landing type and booster flight number.
4. **SQL:** load the prepared data into SQLite and compare observed recovery rates by landing type.
5. **Machine learning:** compare Logistic Regression, SVM, Decision Tree, and KNN classifiers against a majority-class baseline.
6. **Evaluation:** report accuracy, balanced accuracy, precision, recall, specificity, positive-class F1, macro-F1, and confusion matrices on a stratified holdout set.

## Repository structure

```text
spacex-falcon9-landing-prediction/
├── data/raw/                 # Downloaded Launch Library 2 JSON
├── data/processed/           # Model-ready dataset
├── results/                  # Generated charts, metrics, predictions, model
├── notebooks/                # Space for exploratory notebooks
├── src/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── analysis.py
│   ├── modeling.py
│   └── main.py
├── tests/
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
# .venv\\Scripts\\activate       # Windows
pip install -r requirements.txt
python -m src.main
```

The pipeline downloads paginated landing records from Launch Library 2, prepares the dataset, performs EDA and SQL analysis, and evaluates four classifiers plus a majority-class baseline. An internet connection is required for fresh collection.

The raw API response is saved to `data/raw/falcon9_landings_api.json`. You can rebuild the processed dataset and rerun the analysis from that cached response without making another API request:

```bash
python -m src.main --use-cached-raw
```

After the first successful run, the processed CSV is saved to `data/processed/falcon9_landings.csv`. Reuse it without another API request or rebuilding:

```bash
python -m src.main --skip-collection
```

Optional supplementary web scraping:

```bash
python -m src.data_collection --scrape
```

The Wikipedia scrape is saved separately and is not silently mixed into the supervised dataset.

## Data source and target definition

Primary source: [The Space Devs — Launch Library 2](https://thespacedevs.com/llapi), using the [landing records endpoint](https://ll.thespacedevs.com/2.2.0/landings/?format=api).

The data collector filters Falcon 9 launcher configurations (Falcon 9 v1.0, v1.1, and Block 5) and uses the landing record's `attempt` and `success` fields.

- `LandingSuccess = 1`: the documented first-stage recovery attempt is recorded as successful.
- `LandingSuccess = 0`: the documented recovery attempt is recorded as unsuccessful.
- Records with no recovery attempt or an unknown outcome are excluded.

**Scope clarification:** this dataset models the outcome of a documented recovery attempt. It does not classify every Falcon 9 launch as a recovery success/failure, because launches with no attempted recovery and unknown outcomes are excluded.

Model predictors are booster flight number, whether the booster had flown before, planned landing location, and landing type. `BoosterSerial` and `FlightProven` are retained for traceability but excluded from model inputs. `FlightProven` is a launcher-level status and the source record does not establish that it represents the state at the historical recovery event; using it could introduce future-information leakage. Booster serial is excluded to reduce the risk of memorizing individual vehicles. The target itself and post-outcome aggregate statistics are not used as predictors.

Rows with missing predictor values are retained; missing numeric and categorical values are imputed within the training pipeline. Only records without a valid binary target are excluded. Duplicate removal is performed by `LandingID` only when the complete source JSON records are identical. If the same ID has conflicting source records, collection stops with an error rather than silently choosing one. Records with missing IDs are retained because they cannot be safely matched.

### Dataset audit (cached source snapshot)

The cached Launch Library 2 snapshot used during project validation contained 673 raw records and 533 unique non-null landing IDs. The full-JSON audit found 136 repeated IDs (140 extra records) and no conflicting versions. After filtering to documented Falcon 9 recovery attempts with known outcomes, 616 rows remained before deduplication; these represented 494 unique landing IDs (122 repeated rows removed). Therefore, the validated modeling dataset contains 494 unique recovery attempts, not 616 independent observations. These counts describe the cached snapshot and may change when the source API is refreshed.

## Model evaluation

Preprocessing is fitted inside scikit-learn pipelines to reduce data leakage. A stratified 80/20 train/test split is used with a fixed random seed. The project compares four machine-learning classifiers with a `DummyClassifier` majority-class baseline.

Accuracy alone can be misleading when successful recoveries greatly outnumber unsuccessful attempts. Therefore, model comparison also reports balanced accuracy, specificity, macro-F1, and a confusion matrix. The best machine-learning model is selected by macro-F1, then balanced accuracy, then positive-class F1 and accuracy; the baseline is a benchmark and is never selected as the best machine-learning model.

**Why there is no chronological holdout:** the landing records inspected for this snapshot do not contain the date of the specific recovery event. The launcher-level `last_launch_date` is not a valid substitute because it may refer to a later flight. The available `launcher_flight_number` is booster-specific, not a global launch sequence. A chronological evaluation is therefore omitted rather than constructed from an unreliable proxy. The current random holdout measures interpolation within the observed dataset, not performance on future launches.

With only 11 unsuccessful cases, minority-class metrics are highly sensitive to a small number of predictions. Treat the models as exploratory comparisons, not operationally reliable predictors.

All metrics are calculated at runtime and saved in `results/model_metrics.csv`. **No accuracy figure is hard-coded in this README.** Results may vary as the source dataset is updated.

## Tests

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

The tests validate Falcon 9 configuration filtering, exclusion of no-attempt/unknown outcomes, binary target preparation, preservation of rows with missing predictors and missing landing IDs, duplicate handling, and leakage-conscious model feature definitions. They do not require a live API request.

## Generated outputs

- `results/landing_outcomes.png`
- `results/success_rate_by_landing_type.png`
- `results/booster_flight_number_distribution.png`
- `results/model_comparison.png`
- `results/confusion_matrix_*.png`
- `results/model_metrics.csv`
- `results/test_predictions.csv`
- `results/best_model_report.txt`
- `results/best_model.joblib`
- `data/processed/falcon9_landings.csv`

Generated data and model artifacts are excluded from Git by default; reproduce them by running the pipeline.

## Technologies

Python · Requests · BeautifulSoup · Pandas · NumPy · SQLite · Matplotlib · Seaborn · Scikit-learn · Joblib

## References

- [The Space Devs — Launch Library 2](https://thespacedevs.com/llapi)
- [Launch Library 2 landing API documentation](https://ll.thespacedevs.com/2.2.0/landings/?format=api)
- [IBM Applied Data Science Capstone](https://www.coursera.org/learn/applied-data-science-capstone)
- [scikit-learn documentation](https://scikit-learn.org/stable/)

## License

MIT License. See LICENSE.
