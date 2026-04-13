"""
app.py — Gradio web interface for Speech Emotion Recognition.

Provides a Blocks UI where users can upload audio or record from a microphone.
Displays the predicted emotion with emoji, confidence, and a styled bar chart
of all eight emotion probabilities.

Usage:
    python app.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from predict import predict_emotion

# ─── Constants ───────────────────────────────────────────────────────────────
EMOTION_EMOJI = {
    "angry": "😠",
    "calm": "😌",
    "disgust": "🤢",
    "fearful": "😨",
    "happy": "😄",
    "neutral": "😐",
    "sad": "😢",
    "surprised": "😲",
}

EMOTION_COLORS = {
    "angry": "#e74c3c",
    "calm": "#1abc9c",
    "disgust": "#8e44ad",
    "fearful": "#e67e22",
    "happy": "#f1c40f",
    "neutral": "#95a5a6",
    "sad": "#3498db",
    "surprised": "#2ecc71",
}


def make_bar_chart(all_probs: dict) -> plt.Figure:
    """Create a horizontal bar chart of emotion probabilities."""
    sorted_items = sorted(all_probs.items(), key=lambda x: x[1])
    labels = [f"{EMOTION_EMOJI.get(k, '')} {k}" for k, _ in sorted_items]
    values = [v * 100 for _, v in sorted_items]
    colors = [EMOTION_COLORS.get(k, "#777") for k, _ in sorted_items]

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#1a1a1a")
    ax.set_facecolor("#1a1a1a")

    bars = ax.barh(labels, values, color=colors, edgecolor="none", height=0.6)

    # Value labels
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            color="white",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Probability (%)", color="white", fontsize=11)
    ax.tick_params(axis="y", colors="white", labelsize=11)
    ax.tick_params(axis="x", colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#444")
    ax.spines["left"].set_color("#444")
    ax.set_title("Emotion Probabilities", color="white", fontsize=13, pad=12)

    plt.tight_layout()
    return fig


def analyze_audio(audio_path: str):
    """Process uploaded/recorded audio and return results."""
    if audio_path is None:
        return "⚠️ Please upload or record an audio file.", None

    result = predict_emotion(audio_path)
    emotion = result["emotion"]
    confidence = result["confidence"]
    emoji = EMOTION_EMOJI.get(emotion, "🎤")

    md = (
        f"## {emoji} **{emotion.upper()}**\n\n"
        f"**Confidence:** {confidence * 100:.1f}%"
    )

    fig = make_bar_chart(result["all_probs"])

    return md, fig


def build_app() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    with gr.Blocks(
        theme=gr.themes.Soft(),
        title="Speech Emotion Recognition",
    ) as demo:
        gr.Markdown(
            """
            # 🎙️ Speech Emotion Recognition
            Upload an audio file or record from your microphone to detect the
            emotion expressed in speech. The model recognises **8 emotions**:
            angry, calm, disgust, fearful, happy, neutral, sad, and surprised.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Audio Input",
                )
                submit_btn = gr.Button("Analyze Emotion", variant="primary")

            with gr.Column(scale=1):
                result_md = gr.Markdown(label="Result")
                result_plot = gr.Plot(label="Probabilities")

        submit_btn.click(
            fn=analyze_audio,
            inputs=[audio_input],
            outputs=[result_md, result_plot],
        )

    return demo


def main() -> None:
    demo = build_app()
    demo.launch(share=True)


if __name__ == "__main__":
    main()
