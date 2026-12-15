from pathlib import Path
import re
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
SUMMARY_DIR = PROJECT_DIR / "data" / "summaries"
MANIFEST_PATH = PROJECT_DIR / "data" / "recordings.csv"

PATIENTS = ["chb01", "chb02", "chb03", "chb04", "chb05"]


def get_seizure_intervals(summary_path, recording_id):
    """Return all seizure intervals for a recording, in seconds."""
    text = summary_path.read_text(errors="ignore")

    sections = re.split(r"(?=File Name:\s*)", text)

    for section in sections:
        match = re.search(r"File Name:\s*(\S+)", section)

        if not match or match.group(1) != recording_id:
            continue

        starts = re.findall(
            r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s+seconds",
            section,
            re.IGNORECASE,
        )

        ends = re.findall(
            r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s+seconds",
            section,
            re.IGNORECASE,
        )

        if len(starts) != len(ends):
            raise ValueError(
                f"Mismatched seizure start/end annotations in {recording_id}"
            )

        return list(zip(map(int, starts), map(int, ends)))

    return None


def main():
    rows = []

    for patient in PATIENTS:
        patient_dir = RAW_DIR / patient
        summary_path = SUMMARY_DIR / f"{patient}-summary.txt"

        if not patient_dir.exists():
            print(f"Skipping {patient}: no local directory")
            continue

        if not summary_path.exists():
            print(f"Skipping {patient}: summary file missing")
            continue

        for edf_path in sorted(patient_dir.glob("*.edf")):
            # Ignore obviously incomplete/small downloads.
            if edf_path.stat().st_size < 1_000_000:
                print(f"Skipping small/incomplete file: {edf_path.name}")
                continue

            intervals = get_seizure_intervals(summary_path, edf_path.name)

            if intervals is None:
                print(f"Skipping: no matching annotation for {edf_path.name}")
                continue

            split = "held_out" if patient == "chb04" else "development"

            rows.append({
                "patient_id": patient,
                "recording_id": edf_path.stem,
                "relative_path": str(edf_path.relative_to(PROJECT_DIR)),
                "seizure_start_seconds": ";".join(
                    str(start) for start, _ in intervals
                ),
                "seizure_end_seconds": ";".join(
                    str(end) for _, end in intervals
                ),
                "split": split,
            })

    manifest = pd.DataFrame(rows)

    if manifest.empty:
        raise RuntimeError(
            "No recordings found. Check data/raw and data/summaries."
        )

    manifest.to_csv(MANIFEST_PATH, index=False)

    print(f"\nSaved manifest: {MANIFEST_PATH}")
    print(f"Total recordings: {len(manifest)}")
    print(f"Patients: {manifest['patient_id'].nunique()}")

    print("\nRecordings per patient:")
    print(manifest.groupby("patient_id").size().to_string())

    print("\nRecordings with annotated seizures:")
    print(
        manifest.assign(
            has_seizure=manifest["seizure_start_seconds"].ne("")
        ).groupby("patient_id")["has_seizure"].sum().to_string()
    )

    print("\nManifest preview:")
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()