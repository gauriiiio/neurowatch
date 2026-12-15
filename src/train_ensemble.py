from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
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


def evaluate_model(name, y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    print(f"\n{'=' * 18} {name} {'=' * 18}")
    print(classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["Non-seizure", "Seizure"],
        zero_division=0,
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_true, predictions, labels=[0, 1]))
    print("Accuracy:", round(accuracy_score(y_true, predictions), 4))
    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y_true, predictions), 4),
    )
    print("Sensitivity:", round(recall_score(y_true, predictions, zero_division=0), 4))
    print("Precision:", round(precision_score(y_true, predictions, zero_division=0), 4))
    print("F1:", round(f1_score(y_true, predictions, zero_division=0), 4))

    if len(np.unique(y_true)) == 2:
        print("ROC-AUC:", round(roc_auc_score(y_true, probabilities), 4))
        print(
            "Average precision:",
            round(average_precision_score(y_true, probabilities), 4),
        )

    return predictions


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    missing = set(METADATA_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    train_df = df[df["patient_id"] != TEST_PATIENT].copy()
    test_df = df[df["patient_id"] == TEST_PATIENT].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Training or held-out test data is empty.")

    feature_columns = [
        c for c in df.columns if c not in METADATA_COLUMNS
    ]

    X_train = train_df[feature_columns].astype(float)
    X_test = test_df[feature_columns].astype(float)
    y_train = train_df[TARGET].astype(int).to_numpy()
    y_test = test_df[TARGET].astype(int).to_numpy()

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training data must contain both classes.")

    print("Training windows:", len(train_df))
    print("Held-out windows:", len(test_df))
    print("Feature count:", len(feature_columns))
    print("Training labels:", dict(pd.Series(y_train).value_counts()))
    print("Test labels:", dict(pd.Series(y_test).value_counts()))

    # Random Forest baseline
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Random Forest...", flush=True)
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test)[:, 1]

    # Scale features using training data only.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ANN baseline
    ann = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=150,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )

    print("\nTraining ANN...", flush=True)
    ann.fit(X_train_scaled, y_train)
    ann_prob = ann.predict_proba(X_test_scaled)[:, 1]

    # Soft-voting ensemble: average probabilities.
    ensemble_prob = (rf_prob + ann_prob) / 2

    rf_pred = evaluate_model("RANDOM FOREST", y_test, rf_prob)
    ann_pred = evaluate_model("ANN", y_test, ann_prob)
    ensemble_pred = evaluate_model("ENSEMBLE", y_test, ensemble_prob)

    # Save trained models and required feature/scaling information.
    joblib.dump(
        {
            "model": rf,
            "feature_columns": feature_columns,
        },
        MODEL_DIR / "random_forest.joblib",
    )

    joblib.dump(
        {
            "model": ann,
            "scaler": scaler,
            "feature_columns": feature_columns,
        },
        MODEL_DIR / "ann_model.joblib",
    )

    joblib.dump(
        {
            "random_forest": rf,
            "ann": ann,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "ensemble_method": "mean_probability",
            "threshold": 0.5,
        },
        MODEL_DIR / "ensemble_model.joblib",
    )

    # Export aligned predictions for comparison and further analysis.
    output = test_df[
        ["patient_id", "recording_id", "start_seconds", "end_seconds", TARGET]
    ].copy()

    output["rf_probability"] = rf_prob
    output["rf_prediction"] = rf_pred
    output["ann_probability"] = ann_prob
    output["ann_prediction"] = ann_pred
    output["ensemble_probability"] = ensemble_prob
    output["ensemble_prediction"] = ensemble_pred

    output.to_csv(RESULTS_DIR / "ensemble_predictions.csv", index=False)

    print("\nSaved models in:", MODEL_DIR)
    print("Saved comparison predictions:", RESULTS_DIR / "ensemble_predictions.csv")


if __name__ == "__main__":
    main()