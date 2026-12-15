from pathlib import Path
import re
import urllib.request

BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def get_text(url):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "EEG-Seizure-Research/1.0"},
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def main():
    # Inspect the metadata already downloaded.
    seizure_list = DATA_DIR / "RECORDS-WITH-SEIZURES"

    recordings = [
        line.strip()
        for line in seizure_list.read_text().splitlines()
        if line.strip()
    ]

    print(f"Seizure-list entries: {len(recordings)}")

    # Fetch the official annotation summary.
    summary_url = BASE_URL + "RECORDS-WITH-SEIZURES"
    try:
        official_entries = [
            line.strip()
            for line in get_text(summary_url).splitlines()
            if line.strip()
        ]
        print(f"Online seizure-list entries: {len(official_entries)}")
        print(
            "Local list matches online list:",
            set(recordings) == set(official_entries),
        )
    except Exception as exc:
        print("Could not compare online metadata:", exc)

    # Download the small annotation summary, not any EEG recordings.
    summary_path = DATA_DIR / "RECORDS-WITH-SEIZURES"

    # Inspect the main SHA256SUMS file for file sizes only if available.
    # File sizes are not included in a SHA256 checksum list, so we
    # deliberately do not infer them from this file.
    print("\nFirst 15 seizure-containing recordings:")
    for recording in recordings[:15]:
        print(recording)

    # Show seizure-related annotation filenames listed in the dataset.
    # This is only a quick check; exact seizure times will be read from
    # the selected recordings' accompanying summary annotations.
    print("\nNext step: select recordings and inspect their annotations.")
    print("No EDF files were downloaded.")


if __name__ == "__main__":
    main()