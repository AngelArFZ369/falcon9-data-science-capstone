"""Compare Falcon 9 landing classifiers on the IBM Skills Network course snapshot."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


DATASET_ROOT = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/"
)
ROOT = Path(__file__).resolve().parent
LABELS = ["Did not land", "Landed"]


def load_snapshot():
    tables = []
    for name in ("dataset_part_2.csv", "dataset_part_3.csv"):
        paths = (ROOT / name, ROOT / "data" / name, ROOT.parent / "data" / name)
        source = next((path for path in paths if path.is_file()), DATASET_ROOT + name)
        tables.append(pd.read_csv(source))
    labels, features = tables
    if not (labels.FlightNumber.to_numpy() == features.FlightNumber.to_numpy()).all():
        raise ValueError("The feature and label flight numbers are not aligned.")
    if not labels.Class.isin([0, 1]).all() or features.isna().any().any():
        raise ValueError("The course snapshot has invalid label or feature values.")
    return labels, features


def classifiers():
    return [
        ("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression()), {
            "logisticregression__C": [0.01, 0.1, 1],
            "logisticregression__solver": ["lbfgs"],
        }),
        ("Support vector machine", make_pipeline(StandardScaler(), SVC()), {
            "svc__kernel": ["linear", "rbf", "poly", "sigmoid"],
            "svc__C": np.logspace(-3, 3, 5),
            "svc__gamma": np.logspace(-3, 3, 5),
        }),
        ("Decision tree", DecisionTreeClassifier(random_state=42), {
            "criterion": ["gini", "entropy"],
            "splitter": ["best", "random"],
            "max_depth": list(range(2, 19, 2)),
            "max_features": ["sqrt"],
            "min_samples_leaf": [1, 2, 4],
            "min_samples_split": [2, 5, 10],
        }),
        ("K-nearest neighbors", make_pipeline(StandardScaler(), KNeighborsClassifier()), {
            "kneighborsclassifier__n_neighbors": list(range(1, 11)),
            "kneighborsclassifier__p": [1, 2],
        }),
    ]


def compare_models(features, labels, train, test):
    x_train, x_test = features.iloc[train].to_numpy(), features.iloc[test].to_numpy()
    y_train, y_test = labels.iloc[train].to_numpy(), labels.iloc[test].to_numpy()
    folds = StratifiedKFold(n_splits=10)
    rows = []
    for name, classifier, grid in classifiers() + [
        ("Majority baseline", DummyClassifier(strategy="most_frequent"), {})
    ]:
        search = GridSearchCV(classifier, grid, cv=folds, scoring="accuracy", error_score="raise")
        search.fit(x_train, y_train)
        prediction = search.predict(x_test)
        rows.append({
            "name": name,
            "cv_accuracy": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, prediction)),
            "balanced_test_accuracy": float(balanced_accuracy_score(y_test, prediction)),
            "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
            "best_params": search.best_params_,
        })
    best_score = max(row["cv_accuracy"] for row in rows[:-1])
    tied = [row["name"] for row in rows[:-1] if np.isclose(row["cv_accuracy"], best_score)]
    return {
        "feature_count": features.shape[1],
        "selected_by_cv": tied[0],
        "cv_ties": tied,
        "models": rows,
    }


def run_analysis():
    labels, features = load_snapshot()
    train, test = train_test_split(np.arange(len(labels)), test_size=0.2, random_state=2)
    leakage_risks = [
        column for column in features
        if column == "FlightNumber"
        or column.startswith(("LandingPad_", "Serial_", "GridFins_", "Legs_"))
    ]
    primary = compare_models(features.drop(columns=leakage_risks), labels.Class, train, test)
    reference = compare_models(features, labels.Class, train, test)
    return {
        "sample_size": len(labels),
        "train_size": len(train),
        "test_size": len(test),
        "test_class_counts": [int(labels.Class.iloc[test].eq(index).sum()) for index in range(2)],
        "labels": LABELS,
        "matrix_order": "Rows = observed, columns = predicted, in the displayed label order.",
        "scikit_learn": sklearn.__version__,
        "split": "80/20 random split, random_state=2; tuning on 10 stratified training folds.",
        "primary": primary,
        "lab_reference": reference,
        "sources": [DATASET_ROOT + f"dataset_part_{part}.csv" for part in (2, 3)],
        "takeaway": (
            "The reduced set removes flight and booster identifiers, landing-pad fields, "
            "and recovery hardware flags. The full lab set is a retrospective sensitivity check. "
            "A single 18-flight holdout cannot establish future performance."
        ),
    }


def metric_table(result, scenario):
    table = pd.DataFrame(result[scenario]["models"]).set_index("name")
    return table[["cv_accuracy", "test_accuracy", "balanced_test_accuracy"]].mul(100).round(2)


def plot_selected_confusion(result):
    primary = result["primary"]
    best = next(row for row in primary["models"] if row["name"] == primary["selected_by_cv"])
    matrix = np.asarray(best["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.4, 4.5), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for (row, column), value in np.ndenumerate(matrix):
        color = "white" if value > matrix.max() / 2 else "#132438"
        ax.text(column, row, str(value), ha="center", va="center", fontsize=24, color=color)
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set(xlabel="Predicted", ylabel="Observed", title=f"{best['name']}: held-out launches")
    return fig


def write_results(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig = plot_selected_confusion(result)
    fig.savefig(directory / "confusion_matrix.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    result = run_analysis()
    write_results(result, ROOT)
    print("Primary features (percent):\n", metric_table(result, "primary").to_string())
    print("\nFull lab features (percent):\n", metric_table(result, "lab_reference").to_string())
