from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import shap


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "random_forest.joblib"
DATA_PATH = ROOT / "data" / "processed" / "all_features.csv"
OUTPUT_PATH = ROOT / "shap_feature_importance.csv"

SAMPLE_SIZE = 20
RANDOM_STATE = 42


# Columns that describe recordings, labels, or dataset splits,
# rather than numerical EEG features.
METADATA_NAMES = {
    "label",
    "target",
    "seizure",
    "patient_id",
    "recording_id",
    "file_id",
    "relative_path",
    "split",
    "partition",
    "dataset_split",
    "fold",
    "window_start",
    "window_end",
    "window_start_seconds",
    "window_end_seconds",
    "start_time",
    "end_time",
    "seizure_start_seconds",
    "seizure_end_seconds",
}


def stop(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def main():
    # --------------------------------------------------------
    # 1. Check files
    # --------------------------------------------------------

    if not MODEL_PATH.exists():
        stop(f"Random Forest model not found: {MODEL_PATH}")

    if not DATA_PATH.exists():
        stop(f"Processed dataset not found: {DATA_PATH}")

    print("Loading saved Random Forest bundle...")
    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict):
        stop("Expected a model bundle containing 'model' and "
             "'feature_columns'.")

    if "model" not in bundle or "feature_columns" not in bundle:
        stop(f"Unexpected bundle keys: {list(bundle.keys())}")

    model = bundle["model"]
    saved_features = list(bundle["feature_columns"])

    expected_count = getattr(model, "n_features_in_", None)

    if expected_count is None:
        stop("The loaded model does not expose n_features_in_.")

    print(f"Model type: {type(model).__name__}")
    print(f"Model expects {expected_count} features.")
    print(f"Bundle contains {len(saved_features)} feature names.")

    if len(saved_features) != expected_count:
        stop(
            "The saved feature list and model input size disagree. "
            "We need to inspect the training script."
        )

    # --------------------------------------------------------
    # 2. Load the processed dataset
    # --------------------------------------------------------

    print("\nLoading processed CSV...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    print(f"Dataset shape: {df.shape}")
    print(f"Dataset columns: {len(df.columns)}")

    # Check that every saved feature name exists.
    missing = [c for c in saved_features if c not in df.columns]

    if missing:
        stop(
            "These saved model features are missing from the CSV:\n"
            + "\n".join(map(str, missing))
        )

    # --------------------------------------------------------
    # 3. Identify metadata mistakenly included in feature list
    # --------------------------------------------------------

    print("\nChecking saved feature columns...")

    non_numeric_features = []

    for col in saved_features:
        converted = pd.to_numeric(df[col], errors="coerce")

        # A column containing non-null values that cannot be
        # converted to numbers is not a usable numeric feature.
        invalid = df[col].notna() & converted.isna()

        if invalid.any():
            examples = df.loc[invalid, col].astype(str).unique()[:3]
            non_numeric_features.append((col, examples.tolist()))

    if non_numeric_features:
        print("Found non-numeric columns in the saved feature list:")

        for col, examples in non_numeric_features:
            print(f"  - {col}: example values {examples}")

        print(
            "\nThese columns cannot be passed to the Random Forest "
            "as numerical EEG features."
        )

        stop(
            "The saved feature list appears to contain metadata or "
            "a feature-schema mismatch. I will not silently remove "
            "columns or substitute other columns, because that could "
            "make the SHAP explanation incorrect. The training code "
            "must be checked to recover the exact 92 features and order."
        )

    # Convert the verified features to numeric values.
    X = df.loc[:, saved_features].apply(
        pd.to_numeric,
        errors="raise"
    )

    if X.shape[1] != expected_count:
        stop(
            f"Expected {expected_count} features, found {X.shape[1]}."
        )

    if X.isna().any().any():
        stop(
            "The feature data contains missing values. "
            "We need to use the same missing-value handling as training."
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        stop("The feature data contains infinite or invalid values.")

    print(f"Verified feature matrix: {X.shape}")

    # --------------------------------------------------------
    # 4. Select a small sample
    # --------------------------------------------------------

    if len(X) == 0:
        stop("The processed dataset contains no rows.")

    X_sample = X.sample(
        n=min(SAMPLE_SIZE, len(X)),
        random_state=RANDOM_STATE
    )

    print(f"Explaining {len(X_sample)} windows.")

    # --------------------------------------------------------
    # 5. Calculate SHAP values
    # --------------------------------------------------------

    print("\nCreating SHAP TreeExplainer...")

    try:
        explainer = shap.TreeExplainer(model)

        print("Calculating SHAP values...")
        explanation = explainer(X_sample)

        values = np.asarray(explanation.values)

    except Exception as exc:
        stop(
            f"SHAP calculation failed: {type(exc).__name__}: {exc}"
        )

    # --------------------------------------------------------
    # 6. Extract the positive-class explanation
    # --------------------------------------------------------

    # For binary classification, SHAP may return:
    #   (samples, features)
    # or, in some versions/configurations:
    #   (samples, features, classes)

    if values.ndim == 3:
        if values.shape[1] == expected_count:
            # samples x features x classes
            if values.shape[2] < 2:
                stop("SHAP output has no positive-class dimension.")
            positive_values = values[:, :, 1]

        elif values.shape[2] == expected_count:
            # Less common alternate layout.
            if values.shape[1] < 2:
                stop("SHAP output has no positive-class dimension.")
            positive_values = values[:, 1, :]

        else:
            stop(f"Unexpected SHAP output shape: {values.shape}")

    elif values.ndim == 2:
        positive_values = values

    else:
        stop(f"Unexpected SHAP output dimensions: {values.shape}")

    if positive_values.shape[1] != expected_count:
        stop(
            f"SHAP returned {positive_values.shape[1]} feature values, "
            f"but the model expects {expected_count}."
        )

    # --------------------------------------------------------
    # 7. Rank features by mean absolute SHAP value
    # --------------------------------------------------------

    importance = pd.Series(
        np.abs(positive_values).mean(axis=0),
        index=X_sample.columns,
        name="mean_absolute_shap"
    ).sort_values(ascending=False)

    print("\nSHAP calculation successful!")
    print("\nTop 10 features by mean absolute SHAP value:\n")
    print(importance.head(10).to_string())

    importance.to_csv(OUTPUT_PATH, header=True)

    print(f"\nSaved feature importance to:\n{OUTPUT_PATH}")
    print(
        "\nInterpretation: this ranks features by the average "
        "magnitude of their SHAP contributions in the sampled windows. "
        "It does not establish medical causality."
    )


if __name__ == "__main__":
    main()