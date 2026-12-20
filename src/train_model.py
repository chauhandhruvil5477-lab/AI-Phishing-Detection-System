"""Train and evaluate Machine Learning models for URL-based phishing detection.

Workflow:
1. Load data/PhiUSIIL_Phishing_URL_Dataset.csv (read-only; never modified).
2. Remove duplicate URLs (and any conflicting-label URLs) before splitting.
3. Extract the 19 safe URL-only features using src/feature_extraction.py.
4. Perform a stratified 80/20 train/test split (preventing data leakage).
5. Train Logistic Regression, Decision Tree, and Random Forest.
6. Compare Accuracy, Precision, Recall, and F1-score (Phishing class = 0).
7. Save the best model to models/ and evaluation results/charts to report/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

# Use a non-interactive backend so charts save cleanly without opening windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Resolve project paths relative to this script so it works from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_PATH = PROJECT_ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "report"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from feature_extraction import FEATURE_COLUMNS, extract_url_features  # noqa: E402

# In PhiUSIIL_Phishing_URL_Dataset.csv:
#   0 = Phishing (positive class we want to catch!)
#   1 = Legitimate (safe website)
PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_and_deduplicate_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load only URL and label columns (read-only) and remove duplicate URLs."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, usecols=["URL", "label"])
    original_rows = len(df)

    # Drop any blank URL or missing label rows if present in another dataset.
    df = df.dropna(subset=["URL", "label"]).copy()
    df["URL"] = df["URL"].astype(str).str.strip()
    df = df[df["URL"] != ""].copy()
    df["label"] = df["label"].astype(int)
    rows_after_blank_drop = len(df)

    # Build a case-insensitive key for duplicate detection without altering original CSV.
    df["_url_key"] = df["URL"].str.lower()

    # Safety check: drop all occurrences of any URL that has conflicting labels (both 0 and 1).
    label_counts = df.groupby("_url_key")["label"].nunique()
    conflicting_keys = label_counts[label_counts > 1].index
    conflicting_rows_removed = int(df["_url_key"].isin(conflicting_keys).sum())
    if conflicting_rows_removed > 0:
        df = df[~df["_url_key"].isin(conflicting_keys)].copy()

    # Keep the first occurrence of each remaining duplicate URL.
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_url_key"], keep="first").drop(columns=["_url_key"])
    df = df.reset_index(drop=True)
    duplicate_rows_removed = before_dedup - len(df)

    stats = {
        "original_rows": original_rows,
        "blank_rows_removed": original_rows - rows_after_blank_drop,
        "conflicting_label_rows_removed": conflicting_rows_removed,
        "duplicate_rows_removed": duplicate_rows_removed,
        "unique_rows_kept": len(df),
    }
    return df, stats


def build_feature_matrix(urls: pd.Series) -> pd.DataFrame:
    """Extract the 19 safe URL-only features for every URL string."""
    records = [extract_url_features(url) for url in urls]
    return pd.DataFrame(records, columns=FEATURE_COLUMNS)


def build_models() -> dict[str, object]:
    """Define the three beginner-friendly classification models."""
    return {
        # Logistic Regression benefits from feature scaling.
        # Wrapping StandardScaler inside a Pipeline ensures the scaler is fit
        # ONLY on training data (zero data leakage) and saved inside the model.
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def save_model_comparison_chart(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart comparing all models on the four key metrics."""
    metrics = ["Accuracy", "Precision (Phishing)", "Recall (Phishing)", "F1-score (Phishing)"]
    plot_df = results_df.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score",
    )

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5.5))
    ax = sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette="Set2")

    # Zoom slightly so close differences between strong models remain visible.
    min_score = float(plot_df["Score"].min())
    y_min = max(0.0, min(0.85, np.floor((min_score - 0.05) * 20) / 20))
    ax.set_ylim(y_min, 1.03)
    ax.set_title("Model Performance Comparison (URL-Only Features)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score (0.0 to 1.0)")
    ax.set_xlabel("")
    ax.legend(title="Model", loc="lower right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_confusion_matrix_chart(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Save a clear confusion matrix heatmap with counts and row percentages."""
    row_sums = cm.sum(axis=1, keepdims=True)
    percentages = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    ) * 100
    labels = np.array(
        [
            [f"{count:,}\n({pct:.2f}%)" for count, pct in zip(row_c, row_p)]
            for row_c, row_p in zip(cm, percentages)
        ]
    )

    class_names = ["Phishing (0)", "Legitimate (1)"]
    plt.figure(figsize=(6.5, 5.5))
    ax = sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 12, "fontweight": "bold"},
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_feature_importance_chart(model: object, model_name: str, output_path: Path) -> bool:
    """Save top feature importances if the best model provides them."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return False

    fi_df = (
        pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": importances})
        .sort_values("Importance", ascending=True)
    )

    plt.figure(figsize=(8.5, 6.5))
    plt.barh(fi_df["Feature"], fi_df["Importance"], color="#2a9d8f")
    plt.title(f"Feature Importance — {model_name}", fontsize=13, fontweight="bold")
    plt.xlabel("Relative Importance Score")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return True


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AI-BASED PHISHING DETECTION SYSTEM — MODEL TRAINING")
    print("=" * 70)

    # 1–3. Load dataset (read-only) and remove duplicate URLs BEFORE splitting.
    print(f"\n[1/6] Loading dataset (read-only): {DATA_PATH}")
    df, clean_stats = load_and_deduplicate_dataset(DATA_PATH)
    print(f"      Original rows:                   {clean_stats['original_rows']:,}")
    print(f"      Blank rows removed:              {clean_stats['blank_rows_removed']:,}")
    print(f"      Conflicting-label rows removed:  {clean_stats['conflicting_label_rows_removed']:,}")
    print(f"      Duplicate URL rows removed:      {clean_stats['duplicate_rows_removed']:,}")
    print(f"      Unique URLs kept:                {clean_stats['unique_rows_kept']:,}")

    phishing_count = int((df["label"] == PHISHING_LABEL).sum())
    legit_count = int((df["label"] == LEGITIMATE_LABEL).sum())
    print(f"      Class balance -> Phishing (0): {phishing_count:,} | Legitimate (1): {legit_count:,}")

    # 4–5. Extract the 19 safe URL-only features using src/feature_extraction.py.
    print(f"\n[2/6] Extracting {len(FEATURE_COLUMNS)} safe URL-only features...")
    t0 = time.perf_counter()
    X = build_feature_matrix(df["URL"])
    y = df["label"]
    extract_seconds = time.perf_counter() - t0
    print(f"      Feature matrix shape: {X.shape} (done in {extract_seconds:.1f}s)")

    # 6. Stratified train/test split (keeps the same phishing/legitimate ratio in both sets).
    print(f"\n[3/6] Splitting data ({int((1 - TEST_SIZE) * 100)}% train / {int(TEST_SIZE * 100)}% test, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"      Training rows: {len(X_train):,} | Testing rows: {len(X_test):,}")

    # 7–8. Train and evaluate all three models.
    print("\n[4/6] Training and evaluating models...")
    models = build_models()
    results_rows: list[dict[str, object]] = []
    trained_models: dict[str, object] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    classification_reports: dict[str, str] = {}

    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - start

        y_pred = model.predict(X_test)

        # Positive class = Phishing (0), because catching phishing is our primary goal.
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=PHISHING_LABEL, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=[PHISHING_LABEL, LEGITIMATE_LABEL])
        cls_report = classification_report(
            y_test,
            y_pred,
            labels=[PHISHING_LABEL, LEGITIMATE_LABEL],
            target_names=["Phishing (0)", "Legitimate (1)"],
            digits=4,
            zero_division=0,
        )

        trained_models[name] = model
        confusion_matrices[name] = cm
        classification_reports[name] = cls_report
        results_rows.append(
            {
                "Model": name,
                "Accuracy": round(float(acc), 6),
                "Precision (Phishing)": round(float(prec), 6),
                "Recall (Phishing)": round(float(rec), 6),
                "F1-score (Phishing)": round(float(f1), 6),
                "Train Time (s)": round(float(train_sec), 2),
            }
        )
        print(
            f"      - {name:<20} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
            f"Rec: {rec:.4f} | F1: {f1:.4f} | Time: {train_sec:.2f}s"
        )

    results_df = pd.DataFrame(results_rows).sort_values(
        by=["F1-score (Phishing)", "Accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    best_row = results_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_model = trained_models[best_model_name]
    best_cm = confusion_matrices[best_model_name]

    print("\n" + "=" * 70)
    print("MODEL COMPARISON TABLE (Positive Class = Phishing [0])")
    print("=" * 70)
    print(results_df.to_string(index=False))

    print("\n" + "=" * 70)
    print(f"BEST MODEL SELECTED: {best_model_name}")
    print("=" * 70)
    print(classification_reports[best_model_name])

    tn_or_tp = best_cm[0, 0]
    fn = best_cm[0, 1]
    fp = best_cm[1, 0]
    tn = best_cm[1, 1]
    print("Confusion Matrix Breakdown (Best Model):")
    print(f"  - True Phishing caught (Actual 0, Pred 0):      {tn_or_tp:,}")
    print(f"  - Phishing missed (Actual 0, Pred 1):           {fn:,}")
    print(f"  - False alarms (Actual 1, Pred 0):              {fp:,}")
    print(f"  - True Legitimate allowed (Actual 1, Pred 1):   {tn:,}")

    # 9–10. Save best model and metadata inside models/.
    print("\n[5/6] Saving best model to models/...")
    best_model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, best_model_path)

    metadata = {
        "best_model_name": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "label_mapping": {"0": "Phishing", "1": "Legitimate"},
        "positive_class_for_metrics": 0,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "dataset_file": DATA_PATH.name,
        "deduplication_stats": clean_stats,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model_metrics": {
            "accuracy": float(best_row["Accuracy"]),
            "precision_phishing": float(best_row["Precision (Phishing)"]),
            "recall_phishing": float(best_row["Recall (Phishing)"]),
            "f1_phishing": float(best_row["F1-score (Phishing)"]),
        },
        "all_models_results": results_rows,
    }
    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"      Saved model:    {best_model_path}")
    print(f"      Saved metadata: {metadata_path}")

    # 11. Save evaluation tables, summary text, and charts inside report/.
    print("\n[6/6] Saving evaluation results and charts to report/...")
    csv_report_path = REPORT_DIR / "model_evaluation_results.csv"
    results_df.to_csv(csv_report_path, index=False)

    comparison_chart_path = REPORT_DIR / "model_comparison.png"
    save_model_comparison_chart(results_df, comparison_chart_path)

    cm_chart_path = REPORT_DIR / "confusion_matrix.png"
    save_confusion_matrix_chart(best_cm, best_model_name, cm_chart_path)

    fi_chart_path = REPORT_DIR / "feature_importance.png"
    fi_saved = save_feature_importance_chart(best_model, best_model_name, fi_chart_path)

    summary_lines = [
        "AI-Based Phishing Detection System — Evaluation Summary",
        "=" * 60,
        f"Dataset: {DATA_PATH.name} (read-only; original unchanged)",
        f"Original rows: {clean_stats['original_rows']:,}",
        f"Duplicate URL rows removed: {clean_stats['duplicate_rows_removed']:,}",
        f"Conflicting-label rows removed: {clean_stats['conflicting_label_rows_removed']:,}",
        f"Unique URLs used: {clean_stats['unique_rows_kept']:,}",
        f"Train / Test split: {len(X_train):,} / {len(X_test):,} (80/20 stratified)",
        f"Features used: {len(FEATURE_COLUMNS)} URL-only features",
        f"Label mapping: 0 = Phishing (positive class), 1 = Legitimate",
        "",
        "Model Comparison:",
        results_df.to_string(index=False),
        "",
        f"Best Model: {best_model_name}",
        "",
        "Classification Report (Best Model):",
        classification_reports[best_model_name],
        "Confusion Matrix (rows=Actual [0,1], cols=Predicted [0,1]):",
        str(best_cm),
        "",
    ]
    summary_path = REPORT_DIR / "evaluation_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"      Saved CSV table:         {csv_report_path}")
    print(f"      Saved summary text:      {summary_path}")
    print(f"      Saved comparison chart:  {comparison_chart_path}")
    print(f"      Saved confusion matrix:  {cm_chart_path}")
    if fi_saved:
        print(f"      Saved feature chart:     {fi_chart_path}")

    print("\nTraining and evaluation complete!")


if __name__ == "__main__":
    main()
