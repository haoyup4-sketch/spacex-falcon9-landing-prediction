"""Leakage-conscious model comparison for binary recovery-attempt classification."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, ConfusionMatrixDisplay, classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    FEATURES, TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES, BOOLEAN_FEATURES,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    boolean = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("boolean", boolean, BOOLEAN_FEATURES),
    ], remainder="drop")


def compare_models(df: pd.DataFrame):
    X, y = df[FEATURES].copy(), df[TARGET].astype(int)
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("Need at least two classes with at least two records per class.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    classifiers = {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVM": SVC(kernel="rbf", class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    rows, fitted = [], {}
    predictions = {}
    for name, clf in classifiers.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        predictions[name] = pred

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "BalancedAccuracy": balanced_accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "Specificity": recall_score(y_test, pred, pos_label=0, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "MacroF1": f1_score(y_test, pred, average="macro", zero_division=0),
        })
        if name != "Majority-class baseline":
            fitted[name] = pipe

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["Unsuccessful recovery", "Successful recovery"],
            cmap="Blues", colorbar=False, ax=ax,
        )
        ax.set_title(f"{name} — Test Confusion Matrix")
        fig.tight_layout()
        fig.savefig(
            RESULTS / f"confusion_matrix_{name.lower().replace(' ', '_').replace('-', '_')}.png",
            dpi=160,
        )
        plt.close(fig)

    metrics = pd.DataFrame(rows).sort_values(
        ["MacroF1", "BalancedAccuracy", "F1", "Accuracy"], ascending=False
    )
    metrics.to_csv(RESULTS / "model_metrics.csv", index=False)

    # Select only among actual ML classifiers; keep the baseline as a benchmark.
    model_metrics = metrics[metrics["Model"] != "Majority-class baseline"]
    best = str(model_metrics.iloc[0]["Model"])
    best_model = fitted[best]
    joblib.dump(best_model, RESULTS / "best_model.joblib")

    best_pred = predictions[best]
    pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": best_pred}).to_csv(
        RESULTS / "test_predictions.csv", index=False
    )
    report = classification_report(
        y_test, best_pred,
        labels=[0, 1],
        target_names=["Unsuccessful recovery", "Successful recovery"],
        zero_division=0,
    )
    (RESULTS / "best_model_report.txt").write_text(report, encoding="utf-8")
    (RESULTS / "logistic_regression_report.txt").write_text(
        classification_report(y_test, predictions["Logistic Regression"], zero_division=0),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    metrics.set_index("Model")[[
        "Accuracy", "BalancedAccuracy", "F1", "MacroF1"
    ]].plot(kind="bar", ax=ax, ylim=(0, 1), rot=15)
    ax.set(
        title="Classifier Performance vs. Majority-Class Baseline",
        ylabel="Score",
        xlabel="",
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=160)
    plt.close(fig)

    return metrics, best
