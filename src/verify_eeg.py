from pathlib import Path
import mne

PROJECT_DIR = Path(__file__).resolve().parent.parent
EDF_PATH = PROJECT_DIR / "data" / "raw" / "chb01" / "chb01_15.edf"


def main():
    if not EDF_PATH.exists():
        raise FileNotFoundError(f"EEG file not found: {EDF_PATH}")

    print("Loading EEG header...")

    raw = mne.io.read_raw_edf(
        EDF_PATH,
        preload=False,
        verbose="ERROR",
    )

    print("\n===== EEG RECORDING DETAILS =====")
    print(f"File: {EDF_PATH.name}")
    print(f"Sampling frequency: {raw.info['sfreq']} Hz")
    print(f"Number of channels: {len(raw.ch_names)}")
    print(f"Duration: {raw.times[-1] / 60:.2f} minutes")
    print(f"Number of samples: {raw.n_times}")

    print("\nChannel names:")
    for channel in raw.ch_names:
        print(f"  {channel}")

    print("\n===== FIRST 10 SECONDS =====")
    data, times = raw.get_data(
        start=0,
        stop=int(10 * raw.info["sfreq"]),
        return_times=True,
    )

    print(f"Data shape: {data.shape}")
    print(f"Time samples: {len(times)}")
    print(f"All values finite: {bool(data.shape[1] and __import__('numpy').isfinite(data).all())}")

    print("\nEEG file verification completed.")


if __name__ == "__main__":
    main()