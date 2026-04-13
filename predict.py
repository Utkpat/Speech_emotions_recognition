"""
predict.py — Run inference on a single .wav file using the trained SER model.

Loads the model and scaler once at module level (lazy), exposes
`predict_emotion(audio_path)` which returns emotion, confidence, and all
class probabilities.

Usage:
    python predict.py path/to/audio.wav
"""

import os
import sys
import pickle
import numpy as np
import librosa

# ─── Config Constants (must match feature_extraction.py) ─────────────────────
SR = 22050
MAX_LEN = 128
HOP_LENGTH = 512
N_MFCC = 40
N_MELS = 128

EMOTION_LABELS = sorted(
    ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
)

MODEL_PATH = os.path.join("models", "best_model.keras")
SCALER_PATH = os.path.join("models", "scaler.pkl")

# ─── Lazy-loaded globals ─────────────────────────────────────────────────────
_model = None
_scaler = None


def _load_artifacts():
    """Load model and scaler on first call."""
    global _model, _scaler
    if _model is None:
        import tensorflow as tf

        # Suppress TF info logs during inference
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            try:
                tf.config.experimental.set_memory_growth(gpus[0], True)
            except RuntimeError:
                pass
        _model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    if _scaler is None:
        with open(SCALER_PATH, "rb") as f:
            _scaler = pickle.load(f)
        print(f"Scaler loaded from {SCALER_PATH}")


def extract_features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Extract features identical to feature_extraction.py.

    Returns shape (MAX_LEN, 262).
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)

    features = np.concatenate(
        [mfcc, mfcc_delta, mfcc_delta2, mel_db, chroma, zcr, rms], axis=0
    )
    features = features.T  # (T, 262)

    if features.shape[0] < MAX_LEN:
        pad_width = MAX_LEN - features.shape[0]
        features = np.pad(features, ((0, pad_width), (0, 0)), mode="constant")
    else:
        features = features[:MAX_LEN]

    return features.astype(np.float32)


def predict_emotion(audio_path: str) -> dict:
    """
    Predict the emotion of an audio file.

    Args:
        audio_path: Path to a .wav audio file.

    Returns:
        dict with keys 'emotion', 'confidence', 'all_probs'.
    """
    _load_artifacts()

    y, _ = librosa.load(audio_path, sr=SR)
    y, _ = librosa.effects.trim(y, top_db=20)

    feat = extract_features(y, SR)

    # Scale using the same scaler as training
    n_frames, n_feats = feat.shape
    feat_flat = _scaler.transform(feat.reshape(-1, n_feats))
    feat = feat_flat.reshape(1, n_frames, n_feats).astype(np.float32)

    probs = _model.predict(feat, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    all_probs = {label: float(probs[i]) for i, label in enumerate(EMOTION_LABELS)}

    return {
        "emotion": EMOTION_LABELS[pred_idx],
        "confidence": float(probs[pred_idx]),
        "all_probs": all_probs,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_wav>")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not os.path.isfile(audio_path):
        print(f"File not found: {audio_path}")
        sys.exit(1)

    result = predict_emotion(audio_path)

    print(f"\n{'='*50}")
    print(f"  Predicted Emotion : {result['emotion'].upper()}")
    print(f"  Confidence        : {result['confidence']*100:.1f}%")
    print(f"{'='*50}")
    print("  Probabilities:")

    sorted_probs = sorted(result["all_probs"].items(), key=lambda x: x[1], reverse=True)
    max_prob = max(p for _, p in sorted_probs)
    bar_width = 25
    for label, prob in sorted_probs:
        bar_len = int((prob / max(max_prob, 1e-9)) * bar_width)
        bar = "█" * bar_len + "░" * (bar_width - bar_len)
        print(f"    {label:<12s} |{bar}| {prob*100:5.1f}%")
    print()


if __name__ == "__main__":
    main()
