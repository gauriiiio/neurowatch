from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score

from src import evaluate_grouped as evaluation

PROJECT_DIR = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = PROJECT_DIR / "results" / "grouped_cv_predictions.csv"
MANIFEST_PATH = PROJECT_DIR / "data" / "recordings.csv"
OUTPUT_PATH = PROJECT_DIR / "results" / "temporal_smoothing_sweep.csv"
FALSE_ALARM_CAP = 1.0  # Provisional validation target; change if the project has a set limit.
THRESHOLDS = np.round(np.arange(0.0, 1.001, 0.01), 2)
MODELS = ["random_forest", "ann", "ensemble"]


def trailing_mean3(frame, probability_column):
    values = frame[probability_column].to_numpy(dtype=float)
    smoothed = np.empty_like(values)
    for index in range(len(values)):
        smoothed[index] = np.mean(values[max(0, index - 2) : index + 1])
    return smoothed


def summarize_events(frame, scores, annotation_lookup, threshold):
    evaluation.THRESHOLD = threshold
    total_duration_hours = 0.0
    false_alarm_count = 0.0
    seizures_detected = 0
    seizures_total = 0
    delay_sum = 0.0

    scored = frame.copy()
    scored["_score"] = scores
    for _, patient in scored.groupby("patient_id"):
        metrics = evaluation.event_metrics(
            patient,
            patient["_score"].to_numpy(),
            annotation_lookup,
        )
        patient_hours = (
            (patient["end_seconds"] - patient["start_seconds"]).sum() / 3600.0
        )
        total_duration_hours += patient_hours
        false_alarm_count += metrics["false_alarms_per_hour"] * patient_hours
        seizures_detected += metrics["seizures_detected"]
        seizures_total += metrics["seizures_total"]
        if metrics["seizures_detected"] and np.isfinite(metrics["mean_detection_delay_seconds"]):
            delay_sum += metrics["mean_detection_delay_seconds"] * metrics["seizures_detected"]

    return {
        "seizures_detected": seizures_detected,
        "seizures_total": seizures_total,
        "false_alarms_per_hour": false_alarm_count / total_duration_hours,
        "mean_detection_delay_seconds": (
            delay_sum / seizures_detected if seizures_detected else np.nan
        ),
    }


def main():
    predictions = pd.read_csv(PREDICTIONS_PATH)
    predictions = predictions.sort_values(
        ["patient_id", "recording_id", "start_seconds"]
    ).reset_index(drop=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    manifest = manifest[manifest["patient_id"] != evaluation.TEST_PATIENT]
    annotation_lookup = {
        row.recording_id: evaluation.parse_intervals(pd.Series(row._asdict()))
        for row in manifest.itertuples(index=False)
    }

    true_labels = predictions[evaluation.TARGET].astype(int).to_numpy()
    rows = []

    for model_name in MODELS:
        probability_column = f"{model_name}_probability"
        smooth_column = f"{model_name}_trailing_mean3"
        predictions[smooth_column] = np.nan

        for _, recording in predictions.groupby("recording_id", sort=False):
            predictions.loc[recording.index, smooth_column] = trailing_mean3(
                recording, probability_column
            )

        for method, score_column in [
            ("raw", probability_column),
            ("trailing_mean_3_windows", smooth_column),
        ]:
            scores = predictions[score_column].to_numpy(dtype=float)
            for threshold in THRESHOLDS:
                binary = (scores >= threshold).astype(int)
                event_summary = summarize_events(
                    predictions, scores, annotation_lookup, float(threshold)
                )
                rows.append({
                    "model": model_name,
                    "method": method,
                    "threshold": float(threshold),
                    "sensitivity": recall_score(true_labels, binary, zero_division=0),
                    "precision": precision_score(true_labels, binary, zero_division=0),
                    "F2": fbeta_score(true_labels, binary, beta=2, zero_division=0),
                    "average_precision": average_precision_score(true_labels, scores),
                    **event_summary,
                })

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved validation-only sweep: {OUTPUT_PATH}")
    print(f"Temporary false-alarm cap: {FALSE_ALARM_CAP:.1f} per hour")
    print("Best feasible setting for each model and method:")
    feasible = results[results["false_alarms_per_hour"] <= FALSE_ALARM_CAP]
    if feasible.empty:
        print("No tested setting met the cap.")
        return
    best = (
        feasible.sort_values(
            ["seizures_detected", "F2", "precision", "false_alarms_per_hour"],
            ascending=[False, False, False, True],
        )
        .groupby(["model", "method"], as_index=False)
        .first()
    )
    print(best[[
        "model", "method", "threshold", "seizures_detected", "seizures_total",
        "false_alarms_per_hour", "sensitivity", "precision", "F2",
        "mean_detection_delay_seconds",
    ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nCHB04 was not used for model fitting, threshold choice, or scoring.")


if __name__ == "__main__":
    main()
