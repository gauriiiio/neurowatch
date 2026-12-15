from pathlib import Path
import urllib.request

BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

SELECTED_FILES = [
    # Patient 1
    "chb01/chb01_03.edf",
    "chb01/chb01_04.edf",
    "chb01/chb01_15.edf",
    "chb01/chb01_16.edf",
    "chb01/chb01_18.edf",
    "chb01/chb01_21.edf",
    "chb01/chb01_26.edf",

    # Patient 2
    "chb02/chb02_16.edf",
    "chb02/chb02_16+.edf",
    "chb02/chb02_19.edf",

    # Patient 3
    "chb03/chb03_01.edf",
    "chb03/chb03_02.edf",
    "chb03/chb03_03.edf",
    "chb03/chb03_04.edf",
    "chb03/chb03_34.edf",
    "chb03/chb03_35.edf",
    "chb03/chb03_36.edf",

    # Patient 4
    "chb04/chb04_05.edf",
    "chb04/chb04_08.edf",
    "chb04/chb04_28.edf",
]

def download_file(relative_path):
    destination = RAW_DIR / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already downloaded: {relative_path}")
        return

    url = BASE_URL + relative_path
    print(f"Downloading: {relative_path}")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "EEG-Seizure-Research/1.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with destination.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        print(
            f"Saved: {relative_path} "
            f"({destination.stat().st_size / (1024 * 1024):.1f} MB)"
        )

    except Exception as exc:
        if destination.exists():
            destination.unlink()
        print(f"Download failed for {relative_path}: {exc}")

def main():
    for filename in SELECTED_FILES:
        download_file(filename)

    print("\nDownload batch finished.")

if __name__ == "__main__":
    main()
