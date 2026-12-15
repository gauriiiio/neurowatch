from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "all_features.csv"
MANIFEST_PATH = PROJECT_DIR / "data" / "recordings.csv"
RESULTS_DIR = PROJECT_DIR / "results"
TEST_PATIENT = "chb04"
TARGET = "label"
THRESHOLD = 0.5
METADATA_COLUMNS = [
    "patient_id", "recording_id", "start_seconds", "end_seconds", "split", TARGET
]


def parse_intervals(row):
    starts = row["seizure_start_seconds"]
    ends = row["seizure_end_seconds"]
    if pd.isna(starts) and pd.isna(ends):
        return []
    if pd.isna(starts) or pd.isna(ends):
        raise ValueError(f"Incomplete seizure intervals for {row['recording_id']}")
    starts = [float(value) for value in str(starts).split(";")]
    ends = [float(value) for value in str(ends).split(";")]
    if len(starts) != len(ends):
        raise ValueError(f"Mismatched seizure intervals for {row['recording_id']}")
    return list(zip(starts, ends))


def window_metrics(y_true, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        "sensitivity": recall_score(y_true, predictions, zero_division=0),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "F2": fbeta_score(y_true, predictions, beta=2, zero_division=0),
        "average_precision": average_precision_score(y_true, probabilities),
    }


def event_metrics(frame, probabilities, annotation_lookup):
    frame = frame.copy()
    frame["prediction"] = (probabilities >= THRESHOLD).astype(int)
    detected = 0
    seizure_count = 0
    delays = []
    false_alarm_count = 0
    total_seconds = 0.0

    for recording_id, recording in frame.groupby("recording_id", sort=False):
        recording = recording.sort_values("start_seconds")
        intervals = annotation_lookup[recording_id]
        seizure_count += len(intervals)
        total_seconds += float((recording["end_seconds"] - recording["start_seconds"]).sum())
        midpoints = (recording["start_seconds"].to_numpy() + recording["end_seconds"].to_numpy()) / 2
        predicted = recording["prediction"].to_numpy().astype(bool)
        starts = recording["start_seconds"].to_numpy()
        ends = recording["end_seconds"].to_numpy()

        for seizure_start, seizure_end in intervals:
            in_seizure = (midpoints >= seizure_start) & (midpoints < seizure_end)
            hits = np.flatnonzero(predicted & in_seizure)
            if hits.size:
                detected += 1
                delays.append(max(0.0, float(ends[hits[0]] - seizure_start)))

        # Count each contiguous run of positive windows outside seizure intervals
        # as one false alarm. Adjacent windows in a detected seizure run are not
        # counted as separate alarms.
        run_start = None
        for index, is_positive in enumerate(predicted):
            if is_positive and run_start is None:
                run_start = index
            is_last = index == len(predicted) - 1
            if run_start is not None and (not is_positive or is_last):
                run_end = index if (is_positive and is_last) else index - 1
                run_midpoints = midpoints[run_start : run_end + 1]
                overlaps_seizure = any(
                    np.any((run_midpoints >= seizure_start) & (run_midpoints < seizure_end))
                    for seizure_start, seizure_end in intervals
                )
                if not overlaps_seizure:
                    false_alarm_count += 1
                run_start = None

    hours = total_seconds / 3600.0
    return {
        "seizures_detected": detected,
        "seizures_total": seizure_count,
        "false_alarms_per_hour": false_alarm_count / hours if hours else np.nan,
        "mean_detection_delay_seconds": float(np.mean(delays)) if delays else np.nan,
    }


def build_models():
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "ann": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=150,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        ),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    annotations = pd.read_csv(MANIFEST_PATH)
    required = set(METADATA_COLUMNS)
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Feature data is missing columns: {sorted(missing)}")

    development = data[data["patient_id"] != TEST_PATIENT].copy()
    patients = sorted(development["patient_id"].unique())
    if len(patients) < 3:
        raise ValueError("Need at least three development patients for grouped evaluation.")

    feature_columns = [column for column in data.columns if column not in METADATA_COLUMNS]
    annotation_lookup = {}
    for row in annotations.itertuples(index=False):
        subset = annotations[
            (annotations["patient_id"] == row.patient_id)
            & (annotations["recording_id"] == row.recording_id)
        ]
        annotation_lookup[row.recording_id] = parse_intervals(subset.iloc[0])

    prediction_frames = []
    metric_rows = []

    for held_out_patient in patients:
        train = development[development["patient_id"] != held_out_patient]
        validation = development[development["patient_id"] == held_out_patient]
        X_train = train[feature_columns].astype(float)
        y_train = train[TARGET].astype(int).to_numpy()
        X_validation = validation[feature_columns].astype(float)
        y_validation = validation[TARGET].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2 or len(np.unique(y_validation)) < 2:
            raise ValueError(f"Both classes are required in fold {held_out_patient}.")

        fold_output = validation[
            ["patient_id", "recording_id", "start_seconds", "end_seconds", TARGET]
        ].copy()
        fold_output["fold_patient"] = held_out_patient

        models = build_models()
        probabilities_by_model = {}
        for name, model in models.items():
            if name == "ann":
                scaler = StandardScaler()
                x_train_model = scaler.fit_transform(X_train)
                x_validation_model = scaler.transform(X_validation)
            else:
                x_train_model = X_train
                x_validation_model = X_validation
            model.fit(x_train_model, y_train)
            probabilities = model.predict_proba(x_validation_model)[:, 1]
            probabilities_by_model[name] = probabilities
            fold_output[f"{name}_probability"] = probabilities
            fold_output[f"{name}_prediction"] = (probabilities >= THRESHOLD).astype(int)
            metric_rows.append({
                "held_out_patient": held_out_patient,
                "model": name,
                **window_metrics(y_validation, probabilities),
                **event_metrics(validation, probabilities, annotation_lookup),
            })

        ensemble_probabilities = np.mean(np.column_stack(list(probabilities_by_model.values())), axis=1)
        fold_output["ensemble_probability"] = ensemble_probabilities
        fold_output["ensemble_prediction"] = (ensemble_probabilities >= THRESHOLD).astype(int)
        metric_rows.append({
            "held_out_patient": held_out_patient,
            "model": "ensemble",
            **window_metrics(y_validation, ensemble_probabilities),
            **event_metrics(validation, ensemble_probabilities, annotation_lookup),
        })
        prediction_frames.append(fold_output)
        print(f"Finished patient-held-out fold: {held_out_patient}", flush=True)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(RESULTS_DIR / "grouped_cv_predictions.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS_DIR / "grouped_cv_metrics.csv", index=False)
    print(f"\nSaved predictions: {RESULTS_DIR / 'grouped_cv_predictions.csv'}")
    print(f"Saved fold metrics: {RESULTS_DIR / 'grouped_cv_metrics.csv'}")
    print(f"\nGrouped CV metrics at threshold {THRESHOLD:.2f}:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nCHB04 was excluded from every fit and validation fold.")


if __name__ == "__main__":
    main()
