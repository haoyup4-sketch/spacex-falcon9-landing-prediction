# Mathematical and Statistical Analysis of SpaceX Falcon 9 Recovery Outcomes

A quantitative study of documented Falcon 9 first-stage recovery attempts, using probability theory, statistical inference, logistic regression, and supplementary machine-learning comparisons.

**Primary research question:** What measurable relationships exist between booster/recovery characteristics and the observed probability of a successful first-stage recovery attempt?

This is an independent educational project. It is not affiliated with SpaceX, The Space Devs, or IBM.

## Mathematical focus

The project is organized around four connected mathematical ideas:

1. **Probability and estimation:** estimate the overall and conditional recovery success probabilities. Report Wilson score confidence intervals rather than presenting sample proportions as exact population probabilities.
2. **Statistical inference:** use Fisher's exact test for the association between booster reuse status and recovery outcome, and a Mann-Whitney U test to compare booster flight numbers across outcomes. A bootstrap interval estimates the difference in observed success rates between reused and non-reused boosters.
3. **Mathematical modeling:** fit a regularized logistic regression model,
   \\(P(Y=1\\mid X)=\\frac{1}{1+e^{-\\left(\\beta_0+\\beta^T X\\right)}}\\),
   and report coefficients on the log-odds scale and their exponentiated odds ratios. Coefficients describe conditional associations, not causal effects.
4. **Model evaluation:** compare several classifiers with a majority-class baseline as a secondary exercise. Because unsuccessful recoveries are rare, accuracy is not treated as the main measure of model quality.

## Workflow

1. Collect paginated landing/recovery records from The Space Devs' Launch Library 2 API.
2. Deduplicate exact records by landing ID and retain only documented recovery attempts with known binary outcomes.
3. Prepare numerical, categorical, and binary predictors while retaining missing predictor values for pipeline imputation.
4. Perform exploratory visualization and SQLite group summaries.
5. Estimate success probabilities and Wilson confidence intervals.
6. Conduct statistical tests and bootstrap uncertainty analysis.
7. Fit and interpret a logistic regression model.
8. Compare supplementary classifiers and export evaluation metrics.

## Repository structure

\`\`\`text
spacex-falcon9-landing-prediction/
├── data/raw/                 # Downloaded Launch Library 2 JSON
├── data/processed/           # Prepared analysis dataset
├── results/                  # Generated tables, charts, and model artifacts
├── src/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── analysis.py
│   ├── statistical_analysis.py
│   ├── modeling.py
│   └── main.py
├── tests/
├── requirements.txt
└── README.md
\`\`\`

## Quick start

Python 3.10+ is recommended.

\`\`\`bash
git clone https://github.com/haoyup4-sketch/spacex-falcon9-landing-prediction.git
cd spacex-falcon9-landing-prediction
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
python -m src.main
\`\`\`

The first run downloads the source records. To rebuild the dataset and rerun all analyses from the saved raw API response without another network request:

\`\`\`bash
python -m src.main --use-cached-raw
\`\`\`

To reuse the processed CSV:

\`\`\`bash
python -m src.main --skip-collection
\`\`\`

## Data source and target definition

Primary source: [The Space Devs — Launch Library 2](https://thespacedevs.com/llapi), using the [landing records endpoint](https://ll.thespacedevs.com/2.2.0/landings/?format=api).

The collector filters Falcon 9 launcher configurations (IDs 14, 164, and 169) and uses each landing record's \`attempt\` and \`success\` fields.

- \`LandingSuccess = 1\`: the documented first-stage recovery attempt is recorded as successful.
- \`LandingSuccess = 0\`: the documented recovery attempt is recorded as unsuccessful.
- Records without an actual recovery attempt or with an unknown outcome are excluded.

This project analyzes documented recovery attempts, not every Falcon 9 launch.

### Predictors

The model uses booster flight number, whether the booster had flown before, planned landing location, and landing type. \`BoosterSerial\` and \`FlightProven\` are retained for traceability but excluded from model inputs. \`FlightProven\` is a launcher-level status and may reflect later booster history, creating potential future-information leakage. Booster serial is excluded to reduce vehicle memorization.

Missing predictor values are imputed inside model pipelines. Records are not discarded solely because a predictor is missing.

### Dataset audit

The cached Launch Library 2 snapshot used during project validation contained 673 raw records and 533 unique non-null landing IDs. The full-JSON audit found 136 repeated IDs (140 extra records) and no conflicting versions. After filtering to documented Falcon 9 recovery attempts with known outcomes, 616 rows remained before deduplication; these represented 494 unique landing IDs. Therefore, the validated modeling dataset contains 494 unique recovery attempts, not 616 independent observations. These counts describe that cached snapshot and may change when the API is refreshed.

## Statistical methods

### Binomial probability estimation

For \\(x\\) successful outcomes among \\(n\\) documented attempts, the sample success rate is \\(\\hat p=x/n\\). A 95% Wilson score interval is calculated for the overall rate and each reported subgroup. This interval is preferable to a simple normal approximation when proportions are close to zero or one.

### Hypothesis testing

- **Fisher's exact test:** tests the association between booster reuse status and recovery outcome using a 2×2 contingency table. The test is used instead of relying on a large-sample chi-square approximation for a sparse outcome.
- **Mann-Whitney U test:** compares the distribution of booster flight numbers between successful and unsuccessful attempts without assuming normally distributed values.
- **Bootstrap interval:** resamples observations within reused and non-reused groups to estimate a percentile interval for the difference in their observed success rates.

P-values are evidence about association under the test assumptions; they do not establish causation. Small subgroup counts are flagged in the exported table and should not support strong conclusions.

### Logistic regression

A regularized logistic regression estimates the conditional probability of a successful recovery. Numerical predictors are standardized and categorical predictors are one-hot encoded. Coefficients are reported on the log-odds scale; exponentiated coefficients are odds ratios. Because the data contain very few unsuccessful outcomes, coefficient estimates are exploratory and may be sensitive to the sample and regularization.

## Validated analysis snapshot

The following results were produced by a successful cached-data run of the full five-stage pipeline. They describe the 494 documented recovery attempts in the validated snapshot, not all Falcon 9 launches.

### Probability estimate

| Measure | Result |
|---|---:|
| Documented recovery attempts | 494 |
| Successful recoveries | 483 |
| Unsuccessful recoveries | 11 |
| Observed success rate | 97.773% |
| 95% Wilson score interval | 96.057%–98.752% |

### Statistical inference

| Analysis | Result | Interpretation |
|---|---:|---|
| Fisher's exact test: reuse status vs. outcome | p = 3.529 × 10⁻⁶ | Evidence of an association in this dataset |
| Bootstrap difference in success rates (reused minus non-reused) | 0.1662 | Estimated difference in observed proportions |
| Mann–Whitney U: flight number by outcome | p = 0.0002729 | Evidence of a distributional difference |
| Spearman rank correlation: flight number and binary outcome | ρ = 0.164 | Weak positive rank association |

The tests do not establish causal effects. In particular, only 11 unsuccessful outcomes were observed, so estimates involving failures are sensitive to a small number of records.

### Logistic regression

The fitted regularized logistic regression reported an odds ratio of **4.489** for `Reused=1` versus `Reused=0`, conditional on the other included predictors. This is an odds ratio, not a probability ratio, and it should be interpreted as an exploratory conditional association rather than a causal effect. The model's other categorical odds ratios are relative to their omitted reference categories; rare categories have especially unstable estimates.

### Supplementary classifier comparison

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Decision Tree | 0.848 | 0.678 | 0.517 |
| Majority-class baseline | 0.980 | 0.500 | 0.495 |
| KNN | 0.980 | 0.500 | 0.495 |
| Logistic Regression | 0.798 | 0.652 | 0.489 |
| SVM | 0.768 | 0.637 | 0.474 |

The Decision Tree had the highest Macro-F1, but its improvement over the majority-class baseline was modest (0.022). The baseline's high accuracy is largely a consequence of the imbalanced outcome distribution. These results do not support claiming strong predictive performance.

## Important limitations

The validated snapshot contains 494 unique recovery attempts but only 11 unsuccessful outcomes. Consequently, statistical power for failure-related comparisons is limited, confidence intervals may be wide, and model metrics can change substantially with only a few predictions.

The landing records inspected for this snapshot do not provide a reliable date for each specific recovery event. The launcher-level \`last_launch_date\` may refer to a later flight, while \`launcher_flight_number\` is booster-specific rather than a global chronological index. A chronological holdout is therefore not constructed from these fields. The random holdout in the supplementary classifier comparison measures interpolation within the observed data, not performance on future launches.

Observed group differences should not be interpreted as causal effects. Landing type and landing location are also related operational choices, so their separate coefficients do not necessarily represent independent causal influences.

## Generated outputs

The pipeline writes the following analysis artifacts to \`results/\`:

- \`overall_success_rate.csv\` — overall estimate and Wilson interval.
- \`success_rate_by_group_with_ci.csv\` — conditional rates and intervals for reuse status, landing type, and location.
- \`statistical_tests.csv\` — Fisher and Mann-Whitney test results, with bootstrap effect interval where applicable.
- \`logistic_regression_coefficients.csv\` — logistic coefficients and odds ratios.
- \`success_rate_confidence_intervals.png\` — uncertainty visualization for selected groups.
- \`logistic_regression_coefficients.png\` — coefficient visualization.
- \`model_metrics.csv\`, \`confusion_matrix_*.png\`, \`test_predictions.csv\` — supplementary classifier evaluation.
- Existing EDA charts and SQL summary.

All values are calculated from the current dataset at runtime; no model result is hard-coded into this README.

## Tests

Run:

\`\`\`bash
python -m unittest discover -s tests -v
\`\`\`

Tests cover data filtering, duplicate handling, target preparation, leakage-conscious features, and core statistical calculations.

## Technologies

Python · Pandas · NumPy · SciPy · SQLite · Matplotlib · Seaborn · Scikit-learn · Joblib

## References

- [The Space Devs — Launch Library 2](https://thespacedevs.com/llapi)
- [Launch Library 2 landing API](https://ll.thespacedevs.com/2.2.0/landings/?format=api)
- [SciPy statistical functions](https://docs.scipy.org/doc/scipy/reference/stats.html)
- [scikit-learn documentation](https://scikit-learn.org/stable/)

## License

MIT License. See LICENSE.
