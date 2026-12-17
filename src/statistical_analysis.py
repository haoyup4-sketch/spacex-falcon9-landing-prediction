"""Probability, statistical inference, and interpretable mathematical modeling."""
from pathlib import Path
import inspect

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, norm, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    FEATURES, TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES, BOOLEAN_FEATURES,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
Z_975 = norm.ppf(0.975)


def wilson_interval(successes: int, total: int, z: float = Z_975) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half_width = (
        z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
        / denominator
    )
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def _rate_row(label: str, successes: int, total: int, variable: str) -> dict:
    low, high = wilson_interval(successes, total)
    return {
        "Variable": variable,
        "Group": label,
        "Attempts": total,
        "Successes": successes,
        "Failures": total - successes,
        "SuccessRate": successes / total if total else np.nan,
        "CI95_Lower": low,
        "CI95_Upper": high,
        "SmallSampleWarning": total < 10,
    }


def _bootstrap_difference(group_a: np.ndarray, group_b: np.ndarray,
                          repetitions: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI for p(group_a) - p(group_b), resampling within groups."""
    rng = np.random.default_rng(seed)
    differences = np.empty(repetitions)
    for i in range(repetitions):
        a = rng.choice(group_a, size=len(group_a), replace=True)
        b = rng.choice(group_b, size=len(group_b), replace=True)
        differences[i] = a.mean() - b.mean()
    low, high = np.quantile(differences, [0.025, 0.975])
    return float(low), float(high)


def _fit_logistic_model(df: pd.DataFrame) -> pd.DataFrame:
    """Fit an interpretable, L2-regularized logistic model and export odds ratios."""
    x = df[FEATURES].copy()
    y = df[TARGET].astype(int)

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    boolean = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("boolean", boolean, BOOLEAN_FEATURES),
    ], remainder="drop")

    # scikit-learn 1.10 deprecates C in favor of alpha=1/C.
    # Keep compatibility with older supported versions.
    logistic_parameters = inspect.signature(LogisticRegression).parameters
    if "alpha" in logistic_parameters:
        logistic_model = LogisticRegression(alpha=1.0, max_iter=5000)
    else:
        logistic_model = LogisticRegression(C=1.0, max_iter=5000)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("logistic", logistic_model),
    ])
    pipeline.fit(x, y)

    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pipeline.named_steps["logistic"].coef_[0]
    output = pd.DataFrame({
        "Feature": names,
        "Coefficient": coefficients,
        "OddsRatio": np.exp(np.clip(coefficients, -20, 20)),
    })
    output["InterpretationNote"] = output["Feature"].map(
        lambda name: (
            "Odds ratio per one-standard-deviation increase; numeric predictor standardized."
            if name == "numeric__FlightNumber"
            else "Odds ratio for Reused=1 versus Reused=0, conditional on other predictors."
            if name == "boolean__Reused"
            else "Odds ratio versus the omitted reference category; conditional association, not causation."
        )
    )
    output.to_csv(RESULTS / "logistic_regression_coefficients.csv", index=False)
    return output.sort_values("Coefficient", key=lambda s: s.abs(), ascending=False)


def run_statistical_analysis(df: pd.DataFrame) -> dict:
    """Run binomial inference, group comparisons, and logistic modeling."""
    data = df.copy()
    data[TARGET] = data[TARGET].astype(int)
    n = len(data)
    successes = int(data[TARGET].sum())
    overall = pd.DataFrame([_rate_row("All documented attempts", successes, n, "Overall")])
    overall.to_csv(RESULTS / "overall_success_rate.csv", index=False)

    group_rows = []
    for variable in ["Reused", "LandingType", "LandingLocation"]:
        if variable not in data.columns:
            continue
        values = data[variable].astype("object").where(data[variable].notna(), "Unknown")
        for group, frame in data.groupby(values, dropna=False):
            group_rows.append(_rate_row(
                str(group), int(frame[TARGET].sum()), len(frame), variable
            ))
    groups = pd.DataFrame(group_rows)
    groups.to_csv(RESULTS / "success_rate_by_group_with_ci.csv", index=False)

    tests = []
    if "Reused" in data.columns:
        table = pd.crosstab(data["Reused"], data[TARGET]).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0
        )
        if (table.sum(axis=0) > 0).all() and (table.sum(axis=1) > 0).all():
            odds_ratio, p_value = fisher_exact(table.to_numpy())
            reused = data.loc[data["Reused"] == 1, TARGET].to_numpy()
            not_reused = data.loc[data["Reused"] == 0, TARGET].to_numpy()
            if len(reused) and len(not_reused):
                ci_low, ci_high = _bootstrap_difference(reused, not_reused)
                difference = float(reused.mean() - not_reused.mean())
            else:
                ci_low = ci_high = difference = np.nan
            tests.append({
                "Test": "Fisher exact test: Reused vs recovery outcome",
                "Statistic": odds_ratio,
                "PValue": p_value,
                "Effect": difference,
                "EffectCI95_Lower": ci_low,
                "EffectCI95_Upper": ci_high,
                "Note": "Effect is success-rate difference (Reused=1 minus Reused=0); bootstrap CI.",
            })

    if "FlightNumber" in data.columns:
        successful = pd.to_numeric(
            data.loc[data[TARGET] == 1, "FlightNumber"], errors="coerce"
        ).dropna()
        unsuccessful = pd.to_numeric(
            data.loc[data[TARGET] == 0, "FlightNumber"], errors="coerce"
        ).dropna()
        if len(successful) and len(unsuccessful):
            statistic, p_value = mannwhitneyu(
                successful, unsuccessful, alternative="two-sided", method="auto"
            )
            rho, spearman_p = spearmanr(
                pd.to_numeric(data["FlightNumber"], errors="coerce"),
                data[TARGET],
                nan_policy="omit",
            )
            tests.append({
                "Test": "Mann-Whitney U: FlightNumber by outcome",
                "Statistic": statistic,
                "PValue": p_value,
                "Effect": rho,
                "EffectCI95_Lower": np.nan,
                "EffectCI95_Upper": np.nan,
                "Note": f"Effect column is Spearman rho ({rho:.4f}); separate Spearman p={spearman_p:.4g}.",
            })

    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(RESULTS / "statistical_tests.csv", index=False)

    coefficients = _fit_logistic_model(data)

    # Plot Wilson intervals for descriptive groups; small groups remain visible but flagged.
    plot_groups = groups[groups["Variable"].isin(["LandingType", "Reused"])].copy()
    if not plot_groups.empty:
        plot_groups["Label"] = plot_groups["Variable"] + ": " + plot_groups["Group"]
        plot_groups = plot_groups.sort_values("SuccessRate")
        errors = np.vstack([
            plot_groups["SuccessRate"] - plot_groups["CI95_Lower"],
            plot_groups["CI95_Upper"] - plot_groups["SuccessRate"],
        ])
        fig, ax = plt.subplots(figsize=(9, max(4, 0.42 * len(plot_groups))))
        ax.errorbar(
            plot_groups["SuccessRate"], plot_groups["Label"],
            xerr=errors, fmt="o", capsize=3,
        )
        ax.set_xlim(0, 1)
        ax.set_xlabel("Observed recovery success rate (95% Wilson interval)")
        ax.set_title("Recovery Success Rates with Statistical Uncertainty")
        fig.tight_layout()
        fig.savefig(RESULTS / "success_rate_confidence_intervals.png", dpi=160)
        plt.close(fig)

    if not coefficients.empty:
        chart = coefficients.head(12).sort_values("Coefficient")
        fig, ax = plt.subplots(figsize=(9, max(4, 0.38 * len(chart))))
        ax.barh(chart["Feature"], chart["Coefficient"])
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Logistic regression coefficient (log-odds scale)")
        ax.set_title("Interpretable Logistic Regression Coefficients")
        fig.tight_layout()
        fig.savefig(RESULTS / "logistic_regression_coefficients.png", dpi=160)
        plt.close(fig)

    summary = {
        "attempts": n,
        "successes": successes,
        "failures": n - successes,
        "success_rate": successes / n if n else np.nan,
        "ci95": wilson_interval(successes, n),
        "groups": groups,
        "tests": tests_df,
        "coefficients": coefficients,
    }
    return summary
