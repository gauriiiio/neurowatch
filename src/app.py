from pathlib import Path
import tempfile

import joblib
import mne
import numpy as np
import pandas as pd
import shap

from flask import Flask, render_template, request, jsonify, send_file


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = PROJECT_DIR / "data" / "templates"
MODEL_DIR = PROJECT_DIR / "models"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))

WINDOW_SECONDS = 5
LOW_CUTOFF = 0.5
HIGH_CUTOFF = 40.0
SHAP_TOP_FEATURES = 5

app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

rf_bundle = joblib.load(MODEL_DIR / "random_forest.joblib")
ensemble_bundle = joblib.load(MODEL_DIR / "ensemble_model.joblib")

rf_model = rf_bundle["model"]
ann_model = ensemble_bundle["ann"]
scaler = ensemble_bundle["scaler"]

FEATURE_COLUMNS = list(ensemble_bundle["feature_columns"])
RF_FEATURE_COLUMNS = list(rf_bundle["feature_columns"])

THRESHOLD = float(ensemble_bundle.get("threshold", 0.5))


# Verify that both models expect the features supplied by the app.
if list(FEATURE_COLUMNS) != list(RF_FEATURE_COLUMNS):
    raise ValueError(
        "Random Forest and ensemble feature columns differ. "
        "Check the saved model bundles before running the dashboard."
    )

if hasattr(rf_model, "n_features_in_"):
    if rf_model.n_features_in_ != len(FEATURE_COLUMNS):
        raise ValueError(
            "Random Forest input dimension does not match its feature list."
        )


# ============================================================
# INITIALISE SHAP
# ============================================================

try:
    rf_explainer = shap.TreeExplainer(rf_model)
    SHAP_AVAILABLE = True
    print("SHAP TreeExplainer initialised for Random Forest.")
except Exception:
    rf_explainer = None
    SHAP_AVAILABLE = False
    app.logger.exception(
        "SHAP initialisation failed. Predictions remain available."
    )


# Store the latest analysis in memory.
latest_results = None
latest_summary = None
latest_explanations = None


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(data):
    """Calculate four time-domain features per EEG channel."""
    features = {}

    for channel_index, signal in enumerate(data):
        prefix = f"ch{channel_index:02d}"

        features[f"{prefix}_mean"] = float(np.mean(signal))
        features[f"{prefix}_std"] = float(np.std(signal))

        features[f"{prefix}_rms"] = float(
            np.sqrt(np.mean(np.square(signal)))
        )

        features[f"{prefix}_line_length"] = float(
            np.mean(np.abs(np.diff(signal)))
        )

    return features


# ============================================================
# SHAP EXPLANATION
# ============================================================

def explain_rf_window(feature_row):
    """
    Explain one Random Forest prediction.

    Returns the five largest positive and negative feature
    contributions for the seizure class when available.

    SHAP values explain model behaviour, not medical causality.
    """

    if not SHAP_AVAILABLE or rf_explainer is None:
        return {
            "available": False,
            "message": "SHAP explanation is unavailable.",
            "model": "Random Forest",
            "positive_contributions": [],
            "negative_contributions": [],
        }

    # Keep the exact feature order used by the saved RF model.
    input_df = pd.DataFrame(
        [feature_row],
        columns=RF_FEATURE_COLUMNS,
    )

    try:
        explanation = rf_explainer(input_df)
        values = np.asarray(explanation.values)

        # Handle common SHAP binary-classification output formats.
        if values.ndim == 3:
            if values.shape[1] == len(RF_FEATURE_COLUMNS):
                # Samples x features x classes
                if values.shape[2] < 2:
                    raise ValueError(
                        f"Unexpected SHAP output shape: {values.shape}"
                    )
                contributions = values[0, :, 1]

            elif values.shape[2] == len(RF_FEATURE_COLUMNS):
                # Samples x classes x features
                if values.shape[1] < 2:
                    raise ValueError(
                        f"Unexpected SHAP output shape: {values.shape}"
                    )
                contributions = values[0, 1, :]

            else:
                raise ValueError(
                    f"Unexpected SHAP output shape: {values.shape}"
                )

        elif values.ndim == 2:
            # Binary models may return samples x features.
            contributions = values[0, :]

        else:
            raise ValueError(
                f"Unexpected SHAP output dimensions: {values.shape}"
            )

        if len(contributions) != len(RF_FEATURE_COLUMNS):
            raise ValueError(
                "SHAP contribution count does not match RF feature count."
            )

        feature_values = input_df.iloc[0].to_dict()

        items = []

        for name, contribution in zip(
            RF_FEATURE_COLUMNS,
            contributions,
        ):
            items.append({
                "feature": str(name),
                "value": float(feature_values[name]),
                "shap_value": float(contribution),
            })

        # Positive values increase the explained class output;
        # negative values decrease it. Confirmed for the class
        # output selected by the handling above.
        positive = sorted(
            [item for item in items if item["shap_value"] > 0],
            key=lambda item: item["shap_value"],
            reverse=True,
        )[:SHAP_TOP_FEATURES]

        negative = sorted(
            [item for item in items if item["shap_value"] < 0],
            key=lambda item: item["shap_value"],
        )[:SHAP_TOP_FEATURES]

        return {
            "available": True,
            "model": "Random Forest",
            "explained_class": "Seizure class (class index 1)",
            "positive_contributions": positive,
            "negative_contributions": negative,
            "note": (
                "SHAP values describe contributions to the model output; "
                "they do not establish medical causality."
            ),
        }

    except Exception:
        app.logger.exception("Failed to explain Random Forest prediction.")

        return {
            "available": False,
            "message": "SHAP calculation failed for this window.",
            "model": "Random Forest",
            "positive_contributions": [],
            "negative_contributions": [],
        }


# ============================================================
# EDF ANALYSIS
# ============================================================

def analyze_edf(file_path):
    """Generate RF, ANN, ensemble predictions, and one RF explanation."""

    raw = mne.io.read_raw_edf(
        file_path,
        preload=True,
        verbose="ERROR",
    )

    raw.pick("eeg")

    if len(raw.ch_names) < 23:
        raise ValueError(
            f"Expected at least 23 EEG channels; found {len(raw.ch_names)}."
        )

    # Preserve the current training pipeline's first-23-channel rule.
    raw.pick(raw.ch_names[:23])

    raw.filter(
        l_freq=LOW_CUTOFF,
        h_freq=HIGH_CUTOFF,
        verbose="ERROR",
    )

    data = raw.get_data()
    sampling_rate = float(raw.info["sfreq"])
    samples_per_window = int(WINDOW_SECONDS * sampling_rate)

    if samples_per_window <= 0:
        raise ValueError("Invalid sampling rate.")

    number_of_windows = data.shape[1] // samples_per_window

    if number_of_windows == 0:
        raise ValueError(
            "Recording is shorter than one five-second window."
        )

    records = []

    for window_index in range(number_of_windows):
        start = window_index * samples_per_window
        end = start + samples_per_window
        window = data[:, start:end]

        if not np.isfinite(window).all():
            raise ValueError(
                "The recording contains non-finite values."
            )

        records.append(extract_features(window))

    feature_df = pd.DataFrame(records)

    missing = [
        column for column in FEATURE_COLUMNS
        if column not in feature_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing {len(missing)} expected features: {missing[:8]}"
        )

    feature_df = feature_df[FEATURE_COLUMNS]

    if not np.isfinite(feature_df.to_numpy(dtype=float)).all():
        raise ValueError(
            "Extracted features contain non-finite values."
        )

    # Random Forest probabilities.
    rf_probability = rf_model.predict_proba(feature_df)[:, 1]

    # ANN probabilities using the training-fitted scaler.
    ann_scaled_features = scaler.transform(feature_df)
    ann_probability = ann_model.predict_proba(
        ann_scaled_features
    )[:, 1]

    # Soft-voting ensemble.
    ensemble_probability = (rf_probability + ann_probability) / 2

    rf_predictions = (rf_probability >= THRESHOLD).astype(int)
    ann_predictions = (ann_probability >= THRESHOLD).astype(int)
    ensemble_predictions = (
        ensemble_probability >= THRESHOLD
    ).astype(int)

    results = pd.DataFrame({
        "window": np.arange(number_of_windows),
        "start_seconds": (
            np.arange(number_of_windows) * WINDOW_SECONDS
        ),
        "end_seconds": (
            (np.arange(number_of_windows) + 1) * WINDOW_SECONDS
        ),

        "rf_probability": rf_probability,
        "rf_prediction": rf_predictions,

        "ann_probability": ann_probability,
        "ann_prediction": ann_predictions,

        "ensemble_probability": ensemble_probability,
        "ensemble_prediction": ensemble_predictions,

        "seizure_probability": ensemble_probability,
        "flagged_for_review": ensemble_predictions,
    })

    # Explain the window with the highest RF probability.
    # This is explicitly an RF explanation, not an ensemble explanation.
    explanation_index = int(np.argmax(rf_probability))

    explanation = explain_rf_window(
        feature_df.iloc[explanation_index].to_dict()
    )

    explanation["window"] = explanation_index
    explanation["start_seconds"] = (
        explanation_index * WINDOW_SECONDS
    )
    explanation["end_seconds"] = (
        (explanation_index + 1) * WINDOW_SECONDS
    )
    explanation["rf_probability"] = float(
        rf_probability[explanation_index]
    )

    summary = {
        "duration_seconds": int(
            number_of_windows * WINDOW_SECONDS
        ),
        "windows_analyzed": int(number_of_windows),
        "flagged_windows": int(ensemble_predictions.sum()),
        "threshold": THRESHOLD,
        "max_probability": round(
            float(ensemble_probability.max()), 4
        ),
        "mean_probability": round(
            float(ensemble_probability.mean()), 4
        ),
        "channel_count": len(raw.ch_names),
        "sampling_rate": sampling_rate,

        "rf_flagged_windows": int(rf_predictions.sum()),
        "rf_max_probability": round(
            float(rf_probability.max()), 4
        ),

        "ann_flagged_windows": int(ann_predictions.sum()),
        "ann_max_probability": round(
            float(ann_probability.max()), 4
        ),

        "ensemble_flagged_windows": int(
            ensemble_predictions.sum()
        ),
        "ensemble_max_probability": round(
            float(ensemble_probability.max()), 4
        ),

        "shap_available": bool(explanation["available"]),
        "shap_explained_model": "Random Forest",
        "shap_explained_window": explanation_index,
    }

    return results, summary, explanation


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def index():
    template_path = TEMPLATE_DIR / "index.html"

    print("TEMPLATE PATH:", template_path)
    print("TEMPLATE EXISTS:", template_path.exists())
    print(
        "SHAP PANEL IN FILE:",
        'id="shapPanel"' in template_path.read_text(encoding="utf-8")
    )

    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    global latest_results, latest_summary, latest_explanations

    uploaded_file = request.files.get("edf_file")

    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({
            "error": "Please select an EDF file."
        }), 400

    if not uploaded_file.filename.lower().endswith(".edf"):
        return jsonify({
            "error": "Only .edf files are accepted."
        }), 400

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".edf",
            delete=False,
        ) as temp_file:
            uploaded_file.save(temp_file)
            temporary_path = Path(temp_file.name)

        results, summary, explanation = analyze_edf(
            str(temporary_path)
        )

        latest_results = results
        latest_summary = summary
        latest_explanations = explanation

        return jsonify({
            "summary": summary,
            "results": results.to_dict(orient="records"),
            "shap_explanation": explanation,
        })

    except Exception as exc:
        app.logger.exception("EDF analysis failed")

        return jsonify({
            "error": str(exc)
        }), 400

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


@app.route("/api/explanation", methods=["GET"])
def get_explanation():
    if latest_explanations is None:
        return jsonify({
            "error": "Analyze an EEG recording first."
        }), 400

    return jsonify({
        "shap_explanation": latest_explanations
    })


@app.route("/api/download", methods=["GET"])
def download_results():
    if latest_results is None:
        return jsonify({
            "error": "Analyze a recording first."
        }), 400

    output_path = PROJECT_DIR / "results" / "demo_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latest_results.to_csv(output_path, index=False)

    return send_file(
        output_path,
        as_attachment=True,
        download_name="neurowatch_model_comparison.csv",
    )


if __name__ == "__main__":
    print("NeuroWatch — EEG Seizure Review")
    print("SHAP enabled:", SHAP_AVAILABLE)
    print("Open http://127.0.0.1:5001 in your browser.")

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False,
    )