"""Streamlit UI for Modality-Adaptive Multimodal Emotion-to-Sentiment Derivation.

Automatically detects uploaded modalities and routes appropriately:
- Static image only -> VisualEncoder + visual_head (bypasses BiLSTM & transitions)
- Video only -> VisualEncoder + temporal BiLSTM & transition pipeline
- Audio only -> AudioEncoder + audio_head
- Text only -> TextEncoder + text_head
- Multiple modalities -> Available encoders + MultimodalFusion
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from inference import load_model_from_pkl, run_multimodal_inference  # noqa: E402
from sentiment_derivation.emotion.emotion_classifier import DEFAULT_EMOTION_NAMES  # noqa: E402


st.set_page_config(
    page_title="Modality-Adaptive Sentiment Derivation",
    page_icon="🎭",
    layout="wide",
)


@st.cache_resource
def get_cached_model(pkl_path: str, config_path: str):
    return load_model_from_pkl(
        pkl_path=Path(pkl_path),
        model_config_path=Path(config_path),
        device="cpu",
    )


def main() -> None:
    st.title("Modality-Adaptive Multimodal Sentiment Derivation")
    st.caption(
        "Supports independent unimodal predictions (static image, video, audio, text) and multimodal fusion."
    )

    adaptive_pkl = PROJECT_ROOT / "checkpoints" / "best_adaptive_model_new.pkl"
    baseline_pkl = PROJECT_ROOT / "checkpoints" / "best_baseline_model_old.pkl"
    default_pkl = adaptive_pkl if adaptive_pkl.exists() else baseline_pkl
    default_cfg = PROJECT_ROOT / "configs" / "model.yaml"

    with st.sidebar:
        st.header("Model Checkpoint")
        pkl_path = st.text_input("PKL Model Path", value=str(default_pkl))
        cfg_path = st.text_input("Model Config Path", value=str(default_cfg))

        try:
            model, calibrator, meta = get_cached_model(pkl_path, cfg_path)
            st.success(f"Loaded `.pkl` model (best epoch: {meta.get('best_epoch')})")
            st.write(f"Composite Val Score: `{meta.get('best_composite_score')}`")
            st.write(f"Text Encoder Active: `{meta.get('has_text_encoder')}`")
            if meta.get("missing_keys"):
                st.warning(
                    "Checkpoint is pre-adaptive (missing unimodal head weights); "
                    "run `python scripts/train.py` to generate `best_adaptive_model_new.pkl`."
                )
        except Exception as exc:
            st.error(f"Failed to load model: {exc}")
            st.stop()

    st.subheader("1. Provide Multimodal Inputs")
    col_v, col_i, col_a, col_t = st.columns(4)

    with col_v:
        uploaded_video = st.file_uploader(
            "Video Clip",
            type=["mp4", "avi", "mov", "mkv"],
            help="Uniformly samples 16 frames and extracts audio automatically when available.",
        )
    with col_i:
        uploaded_images = st.file_uploader(
            "Image(s)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            help="Single image bypasses BiLSTM & transitions; multiple images form a sequence.",
        )
    with col_a:
        uploaded_audio = st.file_uploader(
            "Audio Clip",
            type=["wav", "mp3", "m4a", "ogg", "flac"],
            help="Supports independent audio-only prediction or fusion with visual/text inputs.",
        )
    with col_t:
        text_input = st.text_area(
            "Optional Text / Transcript",
            placeholder="Type spoken text or caption (optional)...",
            height=115,
        )

    analyze_clicked = st.button("Derive Sentiment", type="primary", use_container_width=True)

    if not analyze_clicked:
        st.info("Upload a video, image(s), audio clip, or enter text above and click **Derive Sentiment**.")
        return

    if not (uploaded_video or uploaded_images or uploaded_audio or text_input.strip()):
        st.warning("Please provide at least one input (image, video, audio, or text).")
        return

    with st.spinner("Detecting modalities, routing encoders & deriving sentiment..."):
        try:
            result = run_multimodal_inference(
                model=model,
                calibrator=calibrator,
                branch_calibrators=meta.get("branch_calibrators"),
                video_bytes=uploaded_video.read() if uploaded_video else None,
                video_suffix=Path(uploaded_video.name).suffix if uploaded_video else ".mp4",
                image_bytes_list=[img.read() for img in uploaded_images] if uploaded_images else None,
                audio_bytes=uploaded_audio.read() if uploaded_audio else None,
                audio_suffix=Path(uploaded_audio.name).suffix if uploaded_audio else ".wav",
                text_input=text_input,
                device="cpu",
            )
        except Exception as exc:
            st.error(f"Inference error: {exc}")
            return

    for note in result["notes"]:
        st.info(note)

    st.divider()
    st.subheader("2. Derived Sentiment Prediction")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Sentiment", result["sentiment"])
    m2.metric(
        "Sentiment Probability Margin",
        f"{result['sentiment_probability_margin']:.2%}",
        help="Difference between the two highest sentiment probabilities (p_top1 - p_top2), NOT the winning class probability.",
    )
    m3.metric("Continuous Polarity [-1, +1]", f"{result['sentiment_score']:+.4f}")
    m4.metric("Estimated Valence [1, 7]", f"{result['valence']:.2f} / 7.0")

    used = result["modalities_used"]
    st.caption(
        f"Active Route: **`{result['active_route']}`** | "
        f"Emotion Calibrator: **`{result['calibrator_source']}`** | "
        f"Temporal Bypassed: `{result['temporal_bypassed']}` | "
        f"Visual: `{used['video_or_image']}` | Audio: `{used['audio']}` | Text: `{used['text']}`"
    )
    st.caption(
        "Note: **Sentiment Probability Margin** is the gap between the top two sentiment classes (`p_top1 - p_top2`), "
        "not the winning class probability shown in the bar chart. `sentiment_probabilities`, `polarity`, and `valence` "
        "come from separate parallel heads and can sit near neutral on borderline inputs."
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Sentiment Class Probabilities (3-Class Softmax, sums to 100%)**")
        prob_df = pd.DataFrame(
            {
                "Sentiment": list(result["sentiment_probabilities"].keys()),
                "Probability": list(result["sentiment_probabilities"].values()),
            }
        ).set_index("Sentiment")
        st.bar_chart(prob_df)

    with c_right:
        st.markdown("**Per-Emotion Probabilities, Confidence & Uncertainty**")
        st.caption(
            "Independent multi-label sigmoid probabilities (do NOT sum to 100%). "
            "Probabilities are temperature-calibrated; `confidence = |2p - 1|` and `uncertainty = 1 - |2p - 1|` "
            "are computed directly from those calibrated probabilities."
        )
        emo_df = pd.DataFrame(result["emotions"])
        st.dataframe(emo_df, use_container_width=True, hide_index=True)

    if result["unimodal_rows"]:
        st.subheader("3. Independent Modality Branch Predictions")
        st.dataframe(pd.DataFrame(result["unimodal_rows"]), use_container_width=True, hide_index=True)

    if not result["temporal_bypassed"] and result["emotion_sequence"].shape[0] > 1:
        st.subheader("4. Temporal Dynamics & Uncertainty Gate Saliency (16 Steps)")
        t_steps = [f"t{i+1:02d}" for i in range(result["emotion_sequence"].shape[0])]
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("**Emotion Trajectory Across Time Steps**")
            traj_df = pd.DataFrame(
                result["emotion_sequence"], columns=list(DEFAULT_EMOTION_NAMES), index=t_steps
            )
            st.line_chart(traj_df)

        if result["gate_saliency"] is not None:
            with t_col2:
                st.markdown("**Gate Saliency & Temporal Attention Weights**")
                attn_df = pd.DataFrame(
                    {
                        "Uncertainty Gate Saliency": result["gate_saliency"],
                        "Transition Attention": result["transition_attention"],
                        "Latent Sentiment Attention": result["sentiment_attention"],
                    },
                    index=t_steps,
                )
                st.line_chart(attn_df)
    else:
        st.info("Temporal BiLSTM and TransitionAnalyzer were bypassed (static/unimodal non-sequential route).")

    if result["preview_frames"]:
        st.subheader("5. Visual Input Preview")
        sample_idxs = np.linspace(
            0, len(result["preview_frames"]) - 1, min(4, len(result["preview_frames"])), dtype=int
        )
        cols = st.columns(len(sample_idxs))
        for col, idx in zip(cols, sample_idxs):
            col.image(
                result["preview_frames"][int(idx)],
                caption=f"Frame {int(idx)+1}",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
