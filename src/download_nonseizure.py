from pathlib import Path
import re
import urllib.request
import time

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
SUMMARY_DIR = PROJECT_DIR / "data" / "summaries"

BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"

# Download a small number of seizure-free recordings.
# Include recordings from both development and held-out patients.
TARGET_FILES = [
    "chb01/chb01_02.edf",
    "chb01/chb01_07.edf",
    "chb02/chb02_01.edf",
    "chb03/chb03_05.edf",
    "chb04/chb04_01.edf",
    "chb04/chb04_02.edf",
]


def summary_has_seizure(summary_path, filename):
    text = summary_path.read_text(errors="ignore")
    sections = re.split(r"(?=File Name:\s*)", text)

    for section in sections:
        match = re.search(r"File Name:\s*(\S+)", section)

        if not match or match.group(1) != filename:
            continue

        count_match = re.search(
            r"Number of Seizures in File:\s*(\d+)",
            section,
            re.IGNORECASE,
        )

        if not count_match:
            return None

        return int(count_match.group(1)) > 0

    return None


def download_file(relative_path):
    destination = RAW_DIR / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 1_000_000:
        print(f"Already downloaded: {relative_path}")
        return True

    url = BASE_URL + relative_path

    try:
        print(f"Downloading: {relative_path}")

        request = urllib.request.Request(
            url,
            headers={"User-Agent": "EEG-Research-Project"},
        )

        with urllib.request.urlopen(request, timeout=60) as response:
            with open(destination, "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        if destination.stat().st_size <= 1_000_000:
            print(f"Download appears incomplete: {relative_path}")
            destination.unlink(missing_ok=True)
            return False

        print(f"Downloaded: {relative_path}")
        return True

    except Exception as exc:
        print(f"Download failed: {relative_path}: {exc}")
        if destination.exists() and destination.stat().st_size <= 1_000_000:
            destination.unlink(missing_ok=True)
        return False


def main():
    successful = 0

    for relative_path in TARGET_FILES:
        patient = relative_path.split("/")[0]
        filename = relative_path.split("/")[-1]
        summary_path = SUMMARY_DIR / f"{patient}-summary.txt"

        if not summary_path.exists():
            print(f"Missing summary: {summary_path}")
            continue

        has_seizure = summary_has_seizure(summary_path, filename)

        if has_seizure is None:
            print(f"No annotation entry found: {filename}")
            continue

        if has_seizure:
            print(f"Skipping seizure-containing recording: {filename}")
            continue

        if download_file(relative_path):
            successful += 1

        time.sleep(1)

    print(f"\nFinished. Successfully available recordings: {successful}")


if __name__ == "__main__":
    main()