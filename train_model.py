"""
train_model.py — Train a Conv1D + BiLSTM model for Speech Emotion Recognition.

Architecture: Conv1D → BN → Pool → Conv1D → BN → Pool → BiLSTM → BiLSTM → Dense → Softmax
Saves the best model, training curves, confusion matrix, and classification report.

Usage:
    python train_model.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers, callbacks

# ─── GPU Memory Growth ───────────────────────────────────────────────────────
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"GPU detected: {gpus[0].name}")
    except RuntimeError as e:
        print(f"GPU config error: {e}")
else:
    print("No GPU detected — training on CPU.")

# ─── Config Constants ────────────────────────────────────────────────────────
MAX_LEN = 128
N_FEATURES = 262
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
RANDOM_STATE = 42

EMOTION_LABELS = sorted(
    ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
)

FEATURES_DIR = os.path.join("data", "features")
MODELS_DIR = "models"


def build_model(input_shape: tuple, num_classes: int) -> Model:
    """Build the Conv1D + Bidirectional LSTM classification model."""
    inp = layers.Input(shape=input_shape, name="audio_input")

    # Block 1
    x = layers.Conv1D(64, kernel_size=5, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.3)(x)

    # Block 2
    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.3)(x)

    # BiLSTM layers
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.4)(x)

    # Dense head
    x = layers.Dense(
        64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)
    )(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax", name="emotion_output")(x)

    model = Model(inputs=inp, outputs=out, name="SER_Model")
    return model


def plot_training_history(history, save_path: str) -> None:
    """Save training & validation loss / accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history.history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Loss", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history.history["accuracy"], label="Train Acc", linewidth=2)
    axes[1].plot(history.history["val_accuracy"], label="Val Acc", linewidth=2)
    axes[1].set_title("Accuracy", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved training history plot -> {save_path}")


def plot_confusion_matrix(y_true, y_pred, labels, save_path: str) -> None:
    """Save a seaborn confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix -> {save_path}")


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Load features
    X = np.load(os.path.join(FEATURES_DIR, "X.npy"))
    y = np.load(os.path.join(FEATURES_DIR, "y.npy"))
    print(f"Loaded X: {X.shape}, y: {y.shape}")

    # Train / validation split (stratified)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape[0]} samples | Val: {X_val.shape[0]} samples")

    # Build & compile
    model = build_model(
        input_shape=(MAX_LEN, N_FEATURES), num_classes=len(EMOTION_LABELS)
    )
    model.summary()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # Train
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=1,
    )

    # Evaluate
    y_pred = np.argmax(model.predict(X_val), axis=1)
    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(classification_report(y_val, y_pred, target_names=EMOTION_LABELS))

    # Save plots
    plot_training_history(
        history, os.path.join(MODELS_DIR, "training_history.png")
    )
    plot_confusion_matrix(
        y_val, y_pred, EMOTION_LABELS, os.path.join(MODELS_DIR, "confusion_matrix.png")
    )

    print("\nTraining complete [OK]")


if __name__ == "__main__":
    main()
