"""
download_data.py — Download and extract the RAVDESS speech emotion dataset.

Downloads the Audio_Speech_Actors_01-24.zip from Zenodo, extracts it into
data/ravdess/, deletes the zip, and prints the emotion distribution.

Usage:
    python download_data.py
"""

import os
import sys
import zipfile
import glob
import requests
from collections import Counter
from tqdm import tqdm

# ─── Constants ───────────────────────────────────────────────────────────────
RAVDESS_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
DATA_DIR = os.path.join("data", "ravdess")
ZIP_PATH = os.path.join("data", "Audio_Speech_Actors_01-24.zip")

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def dataset_exists() -> bool:
    """Check whether the RAVDESS data directory already contains .wav files."""
    if not os.path.isdir(DATA_DIR):
        return False
    wav_files = glob.glob(os.path.join(DATA_DIR, "**", "*.wav"), recursive=True)
    return len(wav_files) > 0


def download_file(url: str, dest: str, max_retries: int = 5) -> None:
    """Download a file from *url* to *dest* with resume support and retries."""
    import time

    os.makedirs(os.path.dirname(dest), exist_ok=True)

    for attempt in range(1, max_retries + 1):
        try:
            # Check how much we already have for resume
            downloaded = 0
            if os.path.isfile(dest):
                downloaded = os.path.getsize(dest)

            headers = {}
            if downloaded > 0:
                headers["Range"] = f"bytes={downloaded}-"
                print(f"Resuming download from {downloaded / 1024 / 1024:.1f} MB …")

            response = requests.get(url, stream=True, timeout=60, headers=headers)
            response.raise_for_status()

            total = int(response.headers.get("content-length", 0)) + downloaded
            mode = "ab" if downloaded > 0 else "wb"

            with open(dest, mode) as f, tqdm(
                desc=f"Downloading (attempt {attempt}/{max_retries})",
                total=total,
                initial=downloaded,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in response.iter_content(chunk_size=65536):
                    f.write(chunk)
                    bar.update(len(chunk))

            # Verify we got the full file
            final_size = os.path.getsize(dest)
            if total > 0 and final_size < total:
                raise IOError(f"Incomplete: got {final_size}/{total} bytes")

            print("Download complete ✓")
            return

        except (requests.exceptions.RequestException, IOError) as e:
            print(f"\nAttempt {attempt} failed: {e}")
            if attempt < max_retries:
                wait = 5 * attempt
                print(f"Retrying in {wait}s …")
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"Download failed after {max_retries} attempts. "
                    f"Try downloading manually:\n  {url}\n"
                    f"Save to: {dest}"
                ) from e


def extract_zip(src: str, dest: str) -> None:
    """Extract *src* zip into *dest* directory."""
    os.makedirs(dest, exist_ok=True)
    print(f"Extracting to {dest} ...")
    with zipfile.ZipFile(src, "r") as zf:
        zf.extractall(dest)
    print("Extraction complete.")


def print_emotion_distribution() -> None:
    """Print a text bar chart of emotion counts from the RAVDESS filenames."""
    wav_files = glob.glob(os.path.join(DATA_DIR, "**", "*.wav"), recursive=True)
    counter: Counter = Counter()
    for path in wav_files:
        fname = os.path.basename(path)
        parts = fname.split("-")
        if len(parts) >= 3:
            emotion_code = parts[2]
            emotion_name = EMOTION_MAP.get(emotion_code, "unknown")
            counter[emotion_name] += 1

    print(f"\n{'='*50}")
    print(f" RAVDESS Emotion Distribution  ({sum(counter.values())} files)")
    print(f"{'='*50}")
    max_count = max(counter.values()) if counter else 1
    bar_width = 30
    for emotion in sorted(counter.keys()):
        count = counter[emotion]
        bar_len = int((count / max_count) * bar_width)
        bar = "#" * bar_len + "." * (bar_width - bar_len)
        print(f"  {emotion:<12s} |{bar}| {count}")
    print(f"{'='*50}\n")


def main() -> None:
    if dataset_exists():
        print("RAVDESS dataset already exists — skipping download.")
    else:
        print("Downloading RAVDESS dataset …")
        download_file(RAVDESS_URL, ZIP_PATH)
        extract_zip(ZIP_PATH, DATA_DIR)
        # Clean up zip
        if os.path.isfile(ZIP_PATH):
            os.remove(ZIP_PATH)
            print("Deleted zip file.")

    print_emotion_distribution()


if __name__ == "__main__":
    main()
