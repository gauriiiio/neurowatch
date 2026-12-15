from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src import evaluate_grouped as evaluation

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "all_features.csv"
MANIFEST_PATH = PROJECT_DIR / "data" / "recordings.csv"
MODEL_PATH = PROJECT_DIR / "models" / "ann_smoothed_final.joblib"
PREDICTIONS_PATH = PROJECT_DIR / "results" / "final_chb04_predictions.csv"
METRICS_PATH = PROJECT_DIR / "results" / "final_chb04_metrics.csv"
THRESHOLD = 0.69


def trailing_mean3(values):
    values = np.asarray(values, dtype=float)
    smoothed = np.empty_like(values)
    for index in range(len(values)):
        smoothed[index] = np.mean(values[max(0, index - 2) : index + 1])
    return smoothed


def main():
    data = pd.read_csv(DATA_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)
    train = data[data["patient_id"] != evaluation.TEST_PATIENT].copy()
    test = data[data["patient_id"] == evaluation.TEST_PATIENT].copy()
    if train.empty or test.empty or test["patient_id"].nunique() != 1:
        raise ValueError("Expected development data and one held-out CHB04 patient.")

    feature_columns = [
        column for column in data.columns
        if column not in evaluation.METADATA_COLUMNS
    ]
    X_train = train[feature_columns].astype(float)
    y_train = train[evaluation.TARGET].astype(int).to_numpy()
    X_test = test[feature_columns].astype(float)
    y_test = test[evaluation.TARGET].astype(int).to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = MLPClassifier(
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
    model.fit(X_train_scaled, y_train)
    raw_probabilities = model.predict_proba(X_test_scaled)[:, 1]

    output = test[
        ["patient_id", "recording_id", "start_seconds", "end_seconds", evaluation.TARGET]
    ].copy()
    output["ann_probability"] = raw_probabilities
    output["ann_trailing_mean3_probability"] = np.nan
    for _, recording in output.groupby("recording_id", sort=False):
        output.loc[recording.index, "ann_trailing_mean3_probability"] = trailing_mean3(
            recording["ann_probability"].to_numpy()
        )
    smoothed = output["ann_trailing_mean3_probability"].to_numpy()
    output["predicted_label"] = (smoothed >= THRESHOLD).astype(int)

    test_annotations = manifest[
        manifest["patient_id"] == evaluation.TEST_PATIENT
    ]
    annotation_lookup = {
        row.recording_id: evaluation.parse_intervals(pd.Series(row._asdict()))
        for row in test_annotations.itertuples(index=False)
    }
    evaluation.THRESHOLD = THRESHOLD
    metrics = {
        "model": "ann_trailing_mean3",
        "threshold": THRESHOLD,
        **evaluation.window_metrics(y_test, smoothed),
        **evaluation.event_metrics(test, smoothed, annotation_lookup),
    }

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "postprocessing": "trailing_mean_3_windows",
            "threshold": THRESHOLD,
        },
        MODEL_PATH,
    )
    output.to_csv(PREDICTIONS_PATH, index=False)
    pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)
    print("Final held-out evaluation (CHB04, once):")
    print(pd.DataFrame([metrics]).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print("Threshold and smoothing were selected using development patients only.")


if __name__ == "__main__":
    main()
