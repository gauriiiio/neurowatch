from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    average_precision_score,
    roc_auc_score,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "all_features.csv"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

TEST_PATIENT = "chb04"
TARGET = "label"

METADATA_COLUMNS = [
    "patient_id",
    "recording_id",
    "start_seconds",
    "end_seconds",
    "split",
    TARGET,
]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    required = set(METADATA_COLUMNS)
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    # Keep the held-out patient completely separate from training.
    train_df = df[df["patient_id"] != TEST_PATIENT].copy()
    test_df = df[df["patient_id"] == TEST_PATIENT].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Training or test data is empty.")

    feature_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    X_train = train_df[feature_columns]
    y_train = train_df[TARGET].astype(int)

    X_test = test_df[feature_columns]
    y_test = test_df[TARGET].astype(int)

    print("Training windows:", len(train_df))
    print("Test windows:", len(test_df))
    print("EEG features:", len(feature_columns))

    print("\nTraining labels:")
    print(y_train.value_counts().sort_index())

    print("\nTest labels:")
    print(y_test.value_counts().sort_index())

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    # Compare multiple classification thresholds.
    print("\n=== THRESHOLD ANALYSIS ===", flush=True)

    for threshold in [0.50, 0.30, 0.20, 0.10, 0.05, 0.01]:
        threshold_predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            threshold_predictions,
            labels=[0, 1],
        ).ravel()

        sensitivity = (
            tp / (tp + fn) if (tp + fn) else 0
        )

        precision = (
            tp / (tp + fp) if (tp + fp) else 0
        )

        false_positive_rate = (
            fp / (fp + tn) if (fp + tn) else 0
        )

        print(
            f"Threshold={threshold:.2f} | "
            f"Sensitivity={sensitivity:.3f} | "
            f"Precision={precision:.3f} | "
            f"FPR={false_positive_rate:.3f} | "
            f"TP={tp}, FP={fp}, FN={fn}, TN={tn}",
            flush=True,
        )

    # Use the default 0.50 threshold for baseline reporting.
    predictions = (probabilities >= 0.50).astype(int)

    print("\n=== HELD-OUT PATIENT RESULTS ===")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Non-seizure", "Seizure"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y_test, predictions), 4),
    )

    if y_test.nunique() == 2:
        print(
            "Average precision:",
            round(average_precision_score(y_test, probabilities), 4),
        )

        print(
            "ROC-AUC:",
            round(roc_auc_score(y_test, probabilities), 4),
        )
    else:
        print(
            "ROC-AUC and average precision unavailable: "
            "test set contains only one class."
        )

    # Save model and feature-column names.
    model_path = MODEL_DIR / "random_forest.joblib"

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
        },
        model_path,
    )

    # Save held-out predictions for further analysis.
    output = test_df[
        [
            "patient_id",
            "recording_id",
            "start_seconds",
            "end_seconds",
            TARGET,
        ]
    ].copy()

    output["predicted_label"] = predictions
    output["seizure_probability"] = probabilities

    output_path = RESULTS_DIR / "held_out_predictions.csv"
    output.to_csv(output_path, index=False)

    print(f"\nSaved model: {model_path}")
    print(f"Saved test predictions: {output_path}")


if __name__ == "__main__":
    main()