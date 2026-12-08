# Streamlit App — Multimodal Sentiment Derivation

Standalone UI folder built on top of `checkpoints/best_adaptive_model_new.pkl` (with fallback to `checkpoints/best_baseline_model_old.pkl`).

## Run Locally

From the repository root:

```powershell
.\venv\Scripts\streamlit run streamlit_app/app.py
```

## Supported Inputs
- **Video** (`.mp4`, `.avi`, `.mov`, `.mkv`): uniformly samples 16 frames and extracts 16 kHz mono audio automatically when `ffmpeg` is available.
- **Image(s)** (`.png`, `.jpg`, `.jpeg`, `.webp`): accepts a single image or a frame sequence.
- **Audio** (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`): computes 64-band normalized Log-Mel spectrograms.
- **Text** *(optional)*: tokenized via DistilBERT when `transformers` is available *(note: the EmoReact baseline `.pkl` was trained on video + audio without transcripts)*.
