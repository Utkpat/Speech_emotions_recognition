# 🎙️ Speech Emotion Recognition (SER)

A deep-learning pipeline that identifies **8 human emotions** from speech signals using a hybrid **Conv1D + Bidirectional LSTM** architecture trained on the [RAVDESS](https://zenodo.org/record/1188976) dataset.

---
## Screenshot  
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/e7a8f68d-b6ea-4ef6-8c6a-3fc13bf485c2" />


## 🚀 Quick Start (One-Command Setup)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download RAVDESS dataset (~250 MB)
python download_data.py

# 3. Extract features (creates data/features/ and models/scaler.pkl)
python feature_extraction.py

# 4. Train the model (saves to models/best_model.keras)
python train_model.py

# 5. Launch the Gradio web app
python app.py
```

---

## 🏗️ Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                      Input: (128, 262)                           │
│   128 time frames × 262 features per frame                      │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌────────────────────────────────────────────────────────┐     │
│   │  Conv1D(64, k=5, padding='same', ReLU)                 │     │
│   │  BatchNormalization                                    │     │
│   │  MaxPooling1D(2)              → (64, 64)               │     │
│   │  Dropout(0.3)                                          │     │
│   └────────────────────────────────────────────────────────┘     │
│                          ↓                                       │
│   ┌────────────────────────────────────────────────────────┐     │
│   │  Conv1D(128, k=3, padding='same', ReLU)                │     │
│   │  BatchNormalization                                    │     │
│   │  MaxPooling1D(2)              → (32, 128)              │     │
│   │  Dropout(0.3)                                          │     │
│   └────────────────────────────────────────────────────────┘     │
│                          ↓                                       │
│   ┌────────────────────────────────────────────────────────┐     │
│   │  Bidirectional LSTM(128, return_sequences=True)         │     │
│   │                               → (32, 256)              │     │
│   └────────────────────────────────────────────────────────┘     │
│                          ↓                                       │
│   ┌────────────────────────────────────────────────────────┐     │
│   │  Bidirectional LSTM(64)       → (128,)                 │     │
│   │  Dropout(0.4)                                          │     │
│   └────────────────────────────────────────────────────────┘     │
│                          ↓                                       │
│   ┌────────────────────────────────────────────────────────┐     │
│   │  Dense(64, ReLU, L2=1e-4)                              │     │
│   │  Dropout(0.4)                                          │     │
│   └────────────────────────────────────────────────────────┘     │
│                          ↓                                       │
│   ┌────────────────────────────────────────────────────────┐     │
│   │  Dense(8, Softmax)            → 8 emotion classes      │     │
│   └────────────────────────────────────────────────────────┘     │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📊 Feature Table

| Feature            | Dimensions | Purpose                                                    |
|--------------------|:----------:|------------------------------------------------------------|
| MFCC               |     40     | Captures timbral / spectral envelope of speech             |
| MFCC Delta (Δ)     |     40     | Temporal dynamics — velocity of spectral change            |
| MFCC Delta² (Δ²)   |     40     | Acceleration of spectral change                            |
| Mel Spectrogram dB |    128     | Full frequency representation on perceptual Mel scale      |
| Chroma STFT        |     12     | Harmonic / pitch-class content                             |
| Zero-Crossing Rate |      1     | Noisiness & percussive quality indicator                   |
| RMS Energy         |      1     | Loudness / intensity over time                             |
| **Total**          |  **262**   | Concatenated per frame → shape `(128, 262)` per sample     |

---

## 🎭 Dataset: RAVDESS

| Property        | Value                                                        |
|-----------------|--------------------------------------------------------------|
| Full Name       | Ryerson Audio-Visual Database of Emotional Speech and Song   |
| Source           | [Zenodo](https://zenodo.org/record/1188976)                  |
| Total Files     | 7,356 (speech + song; we use **1,440 speech files**)         |
| Actors           | 24 professional actors (12 male, 12 female)                  |
| Emotions         | 8 — neutral, calm, happy, sad, angry, fearful, disgust, surprised |
| Sample Rate     | 48 kHz (resampled to 22,050 Hz during feature extraction)    |

### RAVDESS Filename Convention

```
03-01-06-01-02-01-12.wav
 │  │  │  │  │  │  └─ Actor ID (01–24)
 │  │  │  │  │  └──── Repetition (01 or 02)
 │  │  │  │  └─────── Statement ("Kids are talking" / "Dogs are sitting")
 │  │  │  └────────── Emotional intensity (01=normal, 02=strong)
 │  │  └───────────── Emotion code (01–08, see map below)
 │  └──────────────── Vocal channel (01=speech, 02=song)
 └─────────────────── Modality (01=AV, 02=video, 03=audio)
```

**Emotion codes:** 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised

---

## 📂 Project Structure

```
ser_project/
├── requirements.txt          # Pinned dependencies
├── download_data.py          # Download & extract RAVDESS
├── feature_extraction.py     # Audio → feature matrix pipeline
├── train_model.py            # Model training, evaluation, plots
├── predict.py                # Single-file inference API
├── app.py                    # Gradio web UI
├── README.md                 # This file
├── data/
│   ├── ravdess/              # Raw .wav files (24 actor folders)
│   └── features/
│       ├── X.npy             # Feature matrices
│       ├── y.npy             # Integer labels
│       └── meta.csv          # File–emotion mapping
└── models/
    ├── best_model.keras      # Trained Keras model
    ├── scaler.pkl            # Fitted StandardScaler
    ├── training_history.png  # Loss & accuracy curves
    └── confusion_matrix.png  # Validation confusion matrix
```

---

## 🔧 Augmentation Pipeline

Each raw audio file produces **3 training samples**:

1. **Original** — trimmed silence only
2. **Time Stretch** — randomly stretched by factor ∈ [0.9, 1.1]
3. **Noise Injection** — additive Gaussian noise (σ = 0.005)

This triples the effective dataset size: **1,440 × 3 = 4,320 samples**.

---

## 💡 Tips to Improve Accuracy

| Technique                      | Expected Gain | Effort  |
|--------------------------------|:-------------:|:-------:|
| Add CREMA-D + TESS datasets   |   +5–8 %      | Medium  |
| Pitch shifting augmentation    |   +2–3 %      | Low     |
| Spectrogram-based CNN (2D)     |   +3–5 %      | Medium  |
| Attention mechanism after LSTM |   +2–4 %      | Medium  |
| Class weights for imbalance    |   +1–2 %      | Low     |
| Mixup / SpecAugment            |   +2–3 %      | Low     |
| Pre-trained wav2vec2 backbone  |   +8–12 %     | High    |
| Ensemble (CNN + LSTM + xform)  |   +4–6 %      | High    |
| Hyperparameter tuning (Optuna) |   +2–4 %      | Medium  |
| 5-fold stratified CV           |   more robust  | Low     |

---

## ⚙️ System Requirements

- **Python** 3.10+
- **CUDA** 12.x + cuDNN 8.x (for GPU acceleration)
- **GPU** NVIDIA RTX 3050 or higher recommended
- **RAM** 8 GB minimum (16 GB recommended for feature extraction)
- **Disk** ~1.5 GB (dataset + features + model)

---

## 📜 License

This project uses the RAVDESS dataset, which is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The code in this repository is provided for educational and hackathon purposes.
