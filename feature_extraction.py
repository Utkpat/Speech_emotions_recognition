"""
feature_extraction.py — Extract audio features from RAVDESS .wav files.

For each file, produces 3 augmented variants (original, time-stretch, noise).
Extracts MFCC, MFCC-Δ, MFCC-Δ², Mel-spectrogram, Chroma, ZCR, and RMS,
concatenated into a (128, 262) feature matrix per sample.

Outputs:
    data/features/X.npy   — shape (N, 128, 262), float32
    data/features/y.npy   — shape (N,),           int32
    data/features/meta.csv
    models/scaler.pkl      — fitted StandardScaler

Usage:
    python feature_extraction.py
"""

import os
import glob
import pickle
import numpy as np
import pandas as pd
import librosa
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# ─── Config Constants ────────────────────────────────────────────────────────
SR = 22050
MAX_LEN = 128
HOP_LENGTH = 512
N_MFCC = 40
N_MELS = 128

EMOTION_LABELS = sorted(
    ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
)
LABEL_TO_INT = {label: idx for idx, label in enumerate(EMOTION_LABELS)}

EMOTION_CODE_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

DATA_DIR = os.path.join("data", "ravdess")
FEATURES_DIR = os.path.join("data", "features")
MODELS_DIR = "models"


def augment_signal(y: np.ndarray) -> list:
    """Return three variants: original, time-stretched, noise-added."""
    variants = [y]

    # Time stretch by a random factor in [0.9, 1.1]
    stretch_factor = np.random.uniform(0.9, 1.1)
    y_stretch = librosa.effects.time_stretch(y, rate=stretch_factor)
    variants.append(y_stretch)

    # Add Gaussian noise
    noise = np.random.normal(0, 0.005, len(y))
    y_noisy = y + noise
    variants.append(y_noisy)

    return variants


def extract_features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Extract and concatenate audio features into shape (MAX_LEN, 262).

    Features (columns):
        MFCC          → 40
        MFCC delta    → 40
        MFCC delta²   → 40
        Mel spec (dB) → 128
        Chroma STFT   → 12
        ZCR           → 1
        RMS           → 1
        Total         → 262
    """
    # MFCC and deltas  (n_mfcc × T) → transpose later
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # Mel spectrogram in dB
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Chroma STFT
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=HOP_LENGTH)

    # Zero-crossing rate & RMS
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)

    # Stack along feature axis → shape (262, T)
    features = np.concatenate(
        [mfcc, mfcc_delta, mfcc_delta2, mel_db, chroma, zcr, rms], axis=0
    )

    # Transpose to (T, 262)
    features = features.T

    # Pad or truncate to MAX_LEN
    if features.shape[0] < MAX_LEN:
        pad_width = MAX_LEN - features.shape[0]
        features = np.pad(features, ((0, pad_width), (0, 0)), mode="constant")
    else:
        features = features[:MAX_LEN]

    return features.astype(np.float32)


def parse_emotion(filepath: str) -> str:
    """Parse the emotion label from a RAVDESS filename (field index 2)."""
    fname = os.path.basename(filepath)
    parts = fname.split("-")
    code = parts[2]
    return EMOTION_CODE_MAP[code]


def main() -> None:
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    wav_files = sorted(
        glob.glob(os.path.join(DATA_DIR, "**", "*.wav"), recursive=True)
    )
    if not wav_files:
        print("ERROR: No .wav files found in", DATA_DIR)
        print("Run  python download_data.py  first.")
        return

    print(f"Found {len(wav_files)} .wav files. Extracting features …")

    all_features = []
    all_labels = []
    meta_rows = []

    np.random.seed(42)

    for fpath in tqdm(wav_files, desc="Processing"):
        emotion = parse_emotion(fpath)
        label_int = LABEL_TO_INT[emotion]

        y, _ = librosa.load(fpath, sr=SR)
        y, _ = librosa.effects.trim(y, top_db=20)

        variants = augment_signal(y)
        for variant in variants:
            feat = extract_features(variant, SR)
            all_features.append(feat)
            all_labels.append(label_int)
            meta_rows.append({"file": os.path.basename(fpath), "emotion": emotion})

    X = np.array(all_features, dtype=np.float32)
    y_arr = np.array(all_labels, dtype=np.int32)

    print(f"Feature matrix shape: {X.shape}")  # (N, 128, 262)
    print(f"Labels shape:         {y_arr.shape}")

    # Fit and save StandardScaler
    print("Fitting StandardScaler …")
    n_samples, n_frames, n_feats = X.shape
    X_flat = X.reshape(-1, n_feats)
    scaler = StandardScaler()
    X_flat = scaler.fit_transform(X_flat)
    X = X_flat.reshape(n_samples, n_frames, n_feats).astype(np.float32)

    # Save
    np.save(os.path.join(FEATURES_DIR, "X.npy"), X)
    np.save(os.path.join(FEATURES_DIR, "y.npy"), y_arr)
    pd.DataFrame(meta_rows).to_csv(
        os.path.join(FEATURES_DIR, "meta.csv"), index=False
    )
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    print("Saved X.npy, y.npy, meta.csv, and scaler.pkl [OK]")


if __name__ == "__main__":
    main()
