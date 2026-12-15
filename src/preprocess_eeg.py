from pathlib import Path

import mne
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_DIR / "data" / "recordings.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

WINDOW_SECONDS = 5
LOW_CUTOFF = 0.5
HIGH_CUTOFF = 40.0


def extract_features(window, channel_names):
    """Extract four features from each EEG channel."""
    features = {}

    for channel_index, signal in enumerate(window):
        signal = np.asarray(signal, dtype=np.float64)
        prefix = f"ch{channel_index:02d}"

        features[f"{prefix}_mean"] = float(np.mean(signal))
        features[f"{prefix}_std"] = float(np.std(signal))
        features[f"{prefix}_rms"] = float(
            np.sqrt(np.mean(signal**2))
        )
        features[f"{prefix}_line_length"] = float(
            np.mean(np.abs(np.diff(signal)))
        )

    return features


def label_window(start, end, seizure_intervals):
    """Label a window by whether its midpoint lies in a seizure."""
    midpoint = (start + end) / 2

    for seizure_start, seizure_end in seizure_intervals:
        if seizure_start <= midpoint < seizure_end:
            return 1

    return 0


def parse_intervals(row):
    """Read one or more seizure intervals from a manifest row."""
    start = row["seizure_start_seconds"]
    end = row["seizure_end_seconds"]

    if pd.isna(start) and pd.isna(end):
        return []

    if pd.isna(start) or pd.isna(end):
        raise ValueError(
            f"Incomplete seizure interval for {row['recording_id']}"
        )

    starts = [float(value) for value in str(start).split(";")]
    ends = [float(value) for value in str(end).split(";")]

    if len(starts) != len(ends):
        raise ValueError(
            f"Mismatched seizure intervals for {row['recording_id']}"
        )

    intervals = list(zip(starts, ends))

    for seizure_start, seizure_end in intervals:
        if seizure_start < 0 or seizure_end <= seizure_start:
            raise ValueError(
                f"Invalid seizure interval for {row['recording_id']}"
            )

    return intervals


def process_recording(row):
    patient_id = str(row["patient_id"])
    recording_id = str(row["recording_id"])
    edf_path = PROJECT_DIR / str(row["relative_path"])

    if not edf_path.is_file():
        raise FileNotFoundError(f"Missing EDF file: {edf_path}")

    seizure_intervals = parse_intervals(row)

    print(f"\nProcessing {recording_id}...")

    raw = mne.io.read_raw_edf(
        edf_path,
        preload=True,
        verbose="ERROR",
    )

    # CHB-MIT uses bipolar EEG channel labels such as FP1-F7.
    # Select channels identified as EEG by MNE.
    eeg_picks = mne.pick_types(
    raw.info,
    eeg=True,
    exclude=[],
)

    if len(eeg_picks) == 0:
        raise ValueError(f"No EEG channels found in {recording_id}")

        raw.pick(eeg_picks)

    # Use a consistent set of 23 EEG channels across recordings.
    # Keep the first 23 channels for this initial experiment.
    if len(raw.ch_names) < 23:
        raise ValueError(
        f"{recording_id} has only {len(raw.ch_names)} EEG channels."
    )

    raw.pick(raw.ch_names[:23])

    sfreq = float(raw.info["sfreq"])
    window_samples = int(round(WINDOW_SECONDS * sfreq))

    if window_samples <= 0:
        raise ValueError("Invalid window length.")

    if HIGH_CUTOFF >= sfreq / 2:
        raise ValueError(
            f"Filter cutoff exceeds Nyquist frequency for {recording_id}"
        )

    # Filter the continuous recording before splitting it into windows.
    raw.filter(
        l_freq=LOW_CUTOFF,
        h_freq=HIGH_CUTOFF,
        picks="all",
        verbose="ERROR",
    )

    rows = []

    for start_sample in range(
        0,
        raw.n_times - window_samples + 1,
        window_samples,
    ):
        end_sample = start_sample + window_samples

        start_seconds = start_sample / sfreq
        end_seconds = end_sample / sfreq

        window, _ = raw[:, start_sample:end_sample]

        if not np.isfinite(window).all():
            continue

        record = extract_features(window, raw.ch_names)

        record.update(
            {
                "patient_id": patient_id,
                "recording_id": recording_id,
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "label": label_window(
                    start_seconds,
                    end_seconds,
                    seizure_intervals,
                ),
                "split": str(row["split"]),
            }
        )

        rows.append(record)

    if not rows:
        raise ValueError(f"No valid windows from {recording_id}")

    df = pd.DataFrame(rows)

    output_path = OUTPUT_DIR / f"{recording_id}_features.csv"
    df.to_csv(output_path, index=False)

    print(f"  Windows: {len(df)}")
    print(f"  Seizure-labelled: {int(df['label'].sum())}")
    print(f"  Non-seizure: {int((df['label'] == 0).sum())}")
    print(f"  Saved: {output_path.name}")

    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {
        "patient_id",
        "recording_id",
        "relative_path",
        "seizure_start_seconds",
        "seizure_end_seconds",
        "split",
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing)}"
        )

    if manifest["recording_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate recording IDs.")

    processed = []

    for _, row in manifest.iterrows():
        processed.append(process_recording(row))

    combined = pd.concat(processed, ignore_index=True)

    combined_path = OUTPUT_DIR / "all_features.csv"
    combined.to_csv(combined_path, index=False)

    print("\n===== COMBINED DATASET =====")
    print(f"Total windows: {len(combined)}")
    print(f"Seizure-labelled: {int(combined['label'].sum())}")
    print(f"Non-seizure: {int((combined['label'] == 0).sum())}")
    print(f"Patients: {sorted(combined['patient_id'].unique())}")
    print(f"Recordings: {sorted(combined['recording_id'].unique())}")
    print(f"Saved: {combined_path}")


if __name__ == "__main__":
    main()