from pathlib import Path
import re
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
SUMMARY_DIR = PROJECT_DIR / "data" / "summaries"
OUTPUT_PATH = PROJECT_DIR / "data" / "recordings.csv"

COLUMNS = [
    "patient_id",
    "recording_id",
    "relative_path",
    "seizure_start_seconds",
    "seizure_end_seconds",
    "has_seizure",
    "split",
]


def parse_summary(summary_path):
    text = summary_path.read_text(errors="replace")
    recordings = {}
    current_file = None
    current_seizure_start = None

    for line in text.splitlines():
        file_match = re.search(
            r"File Name:\s*(chb\d+_\d+\+?\.edf)",
            line,
            re.IGNORECASE,
        )

        if file_match:
            current_file = file_match.group(1)
            recordings[current_file] = []
            current_seizure_start = None
            continue

        if current_file is None:
            continue

        start_match = re.search(
            r"Seizure\s+\d+\s+Start Time:\s*(\d+)\s*seconds",
            line,
            re.IGNORECASE,
        )

        if start_match:
            current_seizure_start = int(start_match.group(1))
            continue

        end_match = re.search(
            r"Seizure\s+\d+\s+End Time:\s*(\d+)\s*seconds",
            line,
            re.IGNORECASE,
        )

        if end_match and current_seizure_start is not None:
            seizure_end = int(end_match.group(1))

            if seizure_end > current_seizure_start:
                recordings[current_file].append(
                    (current_seizure_start, seizure_end)
                )

            current_seizure_start = None

    return recordings


def main():
    rows = []
    missing_summaries = []

    # Index summary annotations by patient and recording filename.
    annotations_by_patient = {}

    for summary_path in sorted(SUMMARY_DIR.glob("chb*-summary.txt")):
        patient_id = summary_path.name.split("-")[0]
        annotations_by_patient[patient_id] = parse_summary(summary_path)

    # Iterate over files actually downloaded to the local machine.
    for patient_dir in sorted(RAW_DIR.glob("chb*")):
        if not patient_dir.is_dir():
            continue

        patient_id = patient_dir.name
        patient_annotations = annotations_by_patient.get(patient_id)

        if patient_annotations is None:
            missing_summaries.append(patient_id)
            patient_annotations = {}

        for edf_path in sorted(patient_dir.glob("*.edf")):
            # Exclude suspiciously small/incomplete downloads.
            if edf_path.stat().st_size < 1_000_000:
                print(f"Skipping incomplete/small file: {edf_path}")
                continue

            intervals = patient_annotations.get(edf_path.name, [])

            rows.append({
                "patient_id": patient_id,
                "recording_id": edf_path.stem,
                "relative_path": str(
                    edf_path.relative_to(PROJECT_DIR)
                ),
                "seizure_start_seconds": ";".join(
                    str(start) for start, _ in intervals
                ),
                "seizure_end_seconds": ";".join(
                    str(end) for _, end in intervals
                ),
                "has_seizure": int(bool(intervals)),
                "split": "development",
            })

    df = pd.DataFrame(rows, columns=COLUMNS)

    if df.empty:
        raise RuntimeError(
            "No eligible EDF files found. Check data/raw."
        )

    # A file must not silently be treated as seizure-free if its
    # annotation source is unavailable.
    for row in df.itertuples(index=False):
        patient_annotations = annotations_by_patient.get(row.patient_id)

        if patient_annotations is None:
            raise RuntimeError(
                f"Missing summary file for {row.patient_id}; "
                "cannot verify seizure annotations."
            )

        if row.recording_id not in {
            Path(filename).stem for filename in patient_annotations
        }:
            raise RuntimeError(
                f"No annotation entry for {row.recording_id}. "
                "Check its filename against the summary."
            )

    df = df.sort_values(
        ["patient_id", "recording_id"]
    ).reset_index(drop=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved manifest: {OUTPUT_PATH}")
    print(f"Downloaded recordings included: {len(df)}")
    print(f"Patients represented: {df['patient_id'].nunique()}")
    print(f"Recordings with seizures: {int(df['has_seizure'].sum())}")
    print(f"Recordings without seizures: {int((df['has_seizure'] == 0).sum())}")

    print("\nManifest:")
    print(df.to_string(index=False))

    if missing_summaries:
        print(
            "\nWARNING: Summary files missing for:",
            ", ".join(missing_summaries),
        )


if __name__ == "__main__":
    main()