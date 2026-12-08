# Multimodal Sentiment Derivation — Codebase Reference & End-to-End Run Guide

This document provides a complete folder-by-folder, file-by-file breakdown of the repository—including what each file does, whether it needs to be executed directly, and how to run it—followed by the step-by-step end-to-end execution workflow.

---

## Part 1: Complete Folder & File Reference

### 1. Root Directory (`/`)

| File | What It Does | Need to Run? | How / Command |
| :--- | :--- | :--- | :--- |
| `AGENTS.md` | Authoritative project rules, canonical 10-stage architecture, module contracts, dataset rules, and team guidelines. | No (documentation) | Read for architecture & contribution rules. |
| `README.md` | Main project overview, completed phases, directory tree, and quickstart commands. | No (documentation) | — |
| `pyproject.toml` | Package build metadata, dependency declarations (`torch`, `numpy`, `PyYAML`, optional extras), and pytest `pythonpath = ["src"]`. | No (config) | Installed via `.\venv\Scripts\pip install -e .` (one-time). |
| `requirements.txt` | Compatibility pip file pointing to `-e .`. | No (config) | Installed via `.\venv\Scripts\pip install -r requirements.txt`. |
| `.gitignore` | Prevents committing `venv/`, datasets (`datasets/`, `data/raw/`, `data/processed/feature_cache/`), large media, and checkpoints (`*.pt`, `*.pkl`, `*.pth`, `*.bin`). | No (git config) | — |
| `.env`, `.env.example` | Empty environment variable placeholders (`0` bytes). | No | — |
| `CONTRIBUTING.md`, `LICENSE` | Empty template placeholders (`0` bytes). | No | — |

---

### 2. Configuration Files (`configs/`)

| File | What It Does | Need to Run? | How / Command |
| :--- | :--- | :--- | :--- |
| `configs/data.yaml` | Defines `EmoReact_V_1.0` dataset paths, 8 emotion label columns, continuous valence bounds (`1.0`–`7.0`), video specs (`16` frames, `224x224`), and 16 kHz Log-Mel audio settings. | No (YAML config) | Loaded automatically by `scripts/prepare_data.py`. |
| `configs/model.yaml` | Defines architecture hyperparameters for all stages (ResNet-18, `target_steps=16`, Fusion heads, Emotion/Context branches, Affective State, BiLSTM/Transitions, Gate, Latent Mapper, Sentiment Head, Unimodal Heads). | No (YAML config) | Loaded automatically by `train.py`, `evaluate.py`, `predict.py`, `streamlit_app`. |
| `configs/training.yaml` | Defines seed, device, AdamW/Cosine LR schedule, modality dropout probabilities, visual/audio/text augmentation settings, focal loss / `sqrt` class-imbalance weights, and checkpoint paths. | No (YAML config) | Loaded automatically by `scripts/train.py`, `evaluate.py`, `calibrate_checkpoint.py`. |
| `configs/experiment.yaml` | Empty placeholder (`0` bytes). | No | — |

---

### 3. Production Package (`src/sentiment_derivation/`)

> None of the files inside `src/sentiment_derivation/` are run directly; they are Python library modules imported by `scripts/`, `tests/`, `notebooks/`, and `streamlit_app/`.

#### `src/sentiment_derivation/` (Package Root)
* `__init__.py` — Declares package version (`0.1.0`) and metadata. *(Not run directly.)*

#### `src/sentiment_derivation/data/` (Preprocessing, Dataset & DataLoader)
* `__init__.py` — Exposes preprocessing functions and lazy-loads PyTorch `ManifestDataset` / `dataloader` utilities. *(Not run directly.)*
* `preprocessing.py` — Validates raw `EmoReact_V_1.0` annotations & MP4 files, extracts 16 kHz mono WAV audio via `ffmpeg`, samples uniform RGB frames, and builds/loads `processed_manifest.json` without fabricating labels. *(Invoked via `scripts/prepare_data.py`.)*
* `transforms.py` — Defines `VideoClipTransform` and `get_frame_transform` (resizing to `224x224`, optional training flip, ImageNet normalization) preserving `[B, T, C, H, W]`. *(Not run directly.)*
* `dataset.py` — Defines `ManifestDataset` (PyTorch `Dataset` reading manifest splits, enforcing split-leakage validation, decoding video frames, audio spectrograms, and optional text tokens). *(Not run directly.)*
* `dataloader.py` — Defines `collate_manifest_samples` (pads variable-length audio/text and emits boolean `modality_mask`) and `create_dataloader` (deterministic validation/test ordering). *(Not run directly.)*

#### `src/sentiment_derivation/encoders/` (Stage 2 Modality Encoders)
* `video_encoder.py` — Defines `VideoEncoder` using pretrained ResNet-18 (`512`-dim per frame, supports `freeze`/`unfreeze` and `[B, T, 512]` sequence output). *(Not run directly.)*
* `audio_encoder.py` — Defines `AudioPreprocessor` (requires `torchaudio`) and `AudioEncoder` (lightweight 2D-CNN mapping `[B, 1, 64, T_mel]` Log-Mel spectrograms to `[B, 16, 128]`, safely excluding `audio_available=False` rows from BatchNorm). *(Not run directly.)*
* `text_encoder.py` — Defines `TextPreprocessor` and `TextEncoder` (DistilBERT + projection + adaptive pooling to `[B, 16, 128]`; requires `transformers`, includes placeholder fallback when missing). *(Not run directly.)*

#### `src/sentiment_derivation/fusion/` (Stage 3 Alignment & Fusion)
* `alignment.py` — Defines `ModalityAligner` and `AlignedModalities`, projecting video/audio/text to `128`-dim, resampling sequence length to `16`, and masking missing modalities (`allow_missing_video` supported for adaptive routing). *(Not run directly.)*
* `multimodal_fusion.py` — Defines `MultimodalFusion` (learned cross-modal multi-head attention across available modalities at each time step, zeroing unavailable modality attention weights). *(Not run directly.)*

#### `src/sentiment_derivation/temporal/` (Stages 4–6 Temporal Dynamics)
* `__init__.py` — Exports temporal classes. *(Not run directly.)*
* `temporal_encoder.py` — Defines `TemporalEncoder` and `TemporalEncoderOutput` (1-layer BiLSTM `128 -> 128` with residual connection and LayerNorm over sequence steps). *(Not run directly.)*
* `transition_analyzer.py` — Defines `TransitionAnalyzer` and `TransitionOutput`, computing emotion velocity ($\Delta E_t$), EMA persistence ($P_t$), Softmax temporal attention ($\alpha_t$), and 128-dim composite transition embeddings across Emotion, Affect, and Confidence streams. *(Not run directly.)*

#### `src/sentiment_derivation/emotion/` (Stage 4 Parallel Emotion & Affect Branches)
* `__init__.py` — Exports emotion and affective classes. *(Not run directly.)*
* `emotion_classifier.py` — Defines `EmotionClassifier`, `EmotionOutput`, and `MultimodalEmotionPipeline` with isolated Emotion vs. Context branches, 8 multi-label sigmoid probabilities (`Curiosity`..`Frustration`), and independent per-emotion confidence/uncertainty. *(Not run directly.)*
* `affective_state.py` — Defines `AffectiveStateEstimator` and `AffectiveStateOutput`, predicting bounded continuous valence (`[1.0, 7.0]`), `64`-dim `affective_state` embeddings, and `valence_confidence`. *(Not run directly.)*

#### `src/sentiment_derivation/uncertainty/` (Stages 4 & 7 Calibration, Uncertainty & Gating)
* `__init__.py` — Exports calibration, uncertainty, and gating utilities. *(Not run directly.)*
* `calibration.py` — Defines `MultiLabelTemperatureCalibrator` (validation-only NLL/BCE temperature optimization), `compute_binary_ece`, `compute_multilabel_ece`, `compute_brier_score`, `compute_calibrated_emotion_stats`, and `select_branch_calibrator`. *(Not run directly.)*
* `certainty_estimator.py` — Defines `UncertaintyEstimator` and `UncertaintyOutput` supporting margin (`|2p - 1|`), Shannon binary entropy, and MC-Dropout epistemic/aleatoric uncertainty decomposition. *(Not run directly.)*
* `uncertainty_gate.py` — Defines `UncertaintyAwareGate` and `UncertaintyGateOutput` modulating context embeddings via learned gates $g_t$ and residual prior with `enabled=False` ablation toggle. *(Not run directly.)*

#### `src/sentiment_derivation/sentiment/` (Stages 8–9 Latent Mapping & Sentiment Head)
* `__init__.py` — Exports latent mapper, sentiment head, and ground-truth mapping utilities. *(Not run directly.)*
* `latent_mapper.py` — Defines `LatentSentimentMapper` and `LatentSentimentOutput`, fusing gated context, emotion dynamics, transition embeddings, and affective state via temporal attention pooling into `128`-dim `latent_representation`. *(Not run directly.)*
* `sentiment_head.py` — Defines `SentimentHead`, `SentimentOutput`, `SentimentDerivationPipeline`, and `valence_to_sentiment_label` (maps EmoReact `[1, 7]` valence to `Negative`, `Neutral`, `Positive` and `[-1, 1]` polarity). *(Not run directly.)*

#### `src/sentiment_derivation/integration/` (Phase 9 End-to-End Model & Routing)
* `__init__.py` — Exports `MultimodalSentimentModel`, `MultimodalModelOutput`, `MultimodalSentimentPipeline`, `UnimodalPredictionHead`, `UnimodalPredictionOutput`. *(Not run directly.)*
* `unimodal_heads.py` — Defines lightweight `UnimodalPredictionHead` for independent `visual`, `audio`, and `text` emotion/valence/sentiment predictions. *(Not run directly.)*
* `model.py` — Defines `MultimodalSentimentModel` unifying Stages 2–9 with modality-aware automatic routing (`static_image` bypassing BiLSTM & transitions, `video_only`, `audio_only`, `text_only`, and `multimodal_fusion`). *(Not run directly.)*
* `pipeline.py` — Defines `MultimodalSentimentPipeline` for single-sample (`predict`) and batched (`predict_batch`) inference with device management and formatted output dictionaries. *(Not run directly.)*

#### `src/sentiment_derivation/training/` (Phases 10–11 Training, Augmentation, Losses & Metrics)
* `__init__.py` — Exports training, loss, metric, and augmentation components. *(Not run directly.)*
* `augmentations.py` — Defines `ModalityAugmenter` (pixel & feature visual degradations, audio noise/gain/SpecAugment masking, text token masking/drop) and `ModalityDropout`. *(Not run directly.)*
* `losses.py` — Defines `MultiTaskSentimentLoss`, `multilabel_focal_bce_with_logits`, `multiclass_focal_cross_entropy`, `compute_emotion_pos_weights`, `compute_sentiment_class_weights`, and active-masked unimodal auxiliary losses. *(Not run directly.)*
* `metrics.py` — Computes Stage 4 Emotion F1/AUROC/Hamming, Valence MAE/RMSE/$r$, Stage 6 ECE/Brier, and Stage 9 Sentiment Accuracy/Macro-F1/Confusion Matrix/Polarity metrics without external ML dependencies. *(Not run directly.)*
* `trainer.py` — Implements `StandardWavLogMelExtractor`, `extract_and_cache_split_features`, `CachedMultimodalDataset`, `MultimodalTrainer`, `fit_branch_calibrators` (validation-only), and `evaluate_model` (including Uncertainty Gate ablation and unimodal branch evaluations). *(Not run directly.)*

#### `src/sentiment_derivation/utils/` (Shared Utilities)
* `config.py` — `load_config` and `validate_required_sections` for YAML configs. *(Not run directly.)*
* `logger.py` — `configure_logging` for formatted console logging. *(Not run directly.)*
* `seed.py` — `set_seed` for reproducible Python, NumPy, and PyTorch RNG state. *(Not run directly.)*

---

### 4. Runnable CLI Scripts (`scripts/`)

| File | What It Does | Need to Run? | How / Command |
| :--- | :--- | :--- | :--- |
| `scripts/prepare_data.py` | Audits `EmoReact_V_1.0`, generates `data/processed/processed_manifest.json` & `preprocessing_summary.json`, and extracts 16 kHz mono WAV audio when `--extract-audio` is passed. | **Yes** *(already run once; re-run only if raw data changes)* | `.\venv\Scripts\python scripts/prepare_data.py --extract-audio` |
| `scripts/train.py` | Caches features, trains `MultimodalSentimentModel` with modality dropout/augmentations/focal & aux losses, fits validation branch calibrators, saves `checkpoints/best_adaptive_model_new.{pt,pkl}`, and exports metrics reports. | **Yes** *(already run; re-run when retraining)* | `.\venv\Scripts\python scripts/train.py --training-config configs/training.yaml --model-config configs/model.yaml` |
| `scripts/calibrate_checkpoint.py` | Post-hoc fits validation-only branch calibrators (`multimodal_fusion`, `video_only`, `static_image`, `audio_only`) onto an existing checkpoint without modifying model weights. | **Optional** *(already applied to `best_adaptive_model_new`)* | `.\venv\Scripts\python scripts/calibrate_checkpoint.py --checkpoint checkpoints/best_adaptive_model_new.pt` |
| `scripts/evaluate.py` | Evaluates a saved checkpoint on `train`, `val`, or `test` splits (including unimodal branches & Uncertainty Gate ablation) and writes `experiments/results/evaluation_<split>.json`. | **Yes** *(whenever checking metrics without retraining)* | `.\venv\Scripts\python scripts/evaluate.py --checkpoint checkpoints/best_adaptive_model_new.pt --split test` |
| `scripts/predict.py` | Runs quick CLI inference on synthetic demo tensors or saved `.pt` feature files. | **Optional** *(for quick CLI smoke inference)* | `.\venv\Scripts\python scripts/predict.py --demo` |

---

### 5. Interactive Web App (`streamlit_app/`)

| File | What It Does | Need to Run? | How / Command |
| :--- | :--- | :--- | :--- |
| `streamlit_app/app.py` | Web UI accepting Video, Image(s), Audio, and optional Text; routes inputs automatically, displays Sentiment, Probability Margin, Polarity, Valence, Calibrated Emotion table, and 16-step temporal charts. | **Yes** *(to use the interactive app)* | `.\venv\Scripts\streamlit run streamlit_app/app.py` |
| `streamlit_app/inference.py` | Loads `.pkl` checkpoints and branch calibrators, decodes uploaded media into model tensors, runs modality-aware routing, and guarantees calibrated probability/confidence/uncertainty consistency. | No (imported by `app.py`) | — |
| `streamlit_app/README.md` | Quickstart instructions and supported input formats for the UI. | No (documentation) | — |

---

### 6. Data, Datasets, Checkpoints & Experiments (`data/`, `datasets/`, `checkpoints/`, `experiments/`)

| Folder / File | What It Does | Need to Run? |
| :--- | :--- | :--- |
| `datasets/EmoReact_V_1.0/` | Original unmodified dataset (`Data/` MP4s, `Labels/` `.text`, `Visual_features/` OpenFace, `ReadMe.txt`). | No (raw dataset) |
| `data/README.md` | Dataset layout, split counts, and modality contracts. | No (documentation) |
| `data/processed/processed_manifest.json` | Canonical manifest mapping all 1,102 clips across `train`/`val`/`test` (`generated by prepare_data.py`). | No (generated data) |
| `data/processed/preprocessing_summary.json` | Split counts, emotion frequencies, `pos_weight` stats, valence stats, and video resolution profile. | No (generated stats) |
| `data/processed/audio/{train,val,test}/*.wav` | Extracted 16 kHz mono PCM audio files (`generated by prepare_data.py --extract-audio`). | No (generated data) |
| `data/processed/feature_cache/{train,val,test}_cache.pt` | Cached frozen ResNet-18 `[N, 16, 512]` features + Log-Mel spectrograms (`generated by train.py`). | No (generated cache) |
| `checkpoints/README.md` | Checkpoint policy, schema, and Colab persistence guide. | No (documentation) |
| `checkpoints/best_baseline_model_old.{pt,pkl}` | Saved historical baseline model weights and validation multimodal calibrator. | No (model artifact) |
| `checkpoints/best_adaptive_model_new.{pt,pkl}` | Saved modality-adaptive model weights, branch calibrators, and training history. | No (model artifact) |
| `checkpoints/backups/*` | Local backup copies of adaptive checkpoints. | No (backup artifact) |
| `experiments/README.md` | Experimental protocol and notebook catalog. | No (documentation) |
| `experiments/results/baseline_evaluation_report_old.json`, `training_history_old.json` | Saved metrics & epoch history for the initial baseline model. | No (metrics report) |
| `experiments/results/adaptive_evaluation_report_new.json`, `adaptive_training_history_new.json` | Saved metrics (val/test + unimodal branches + baseline comparison) & epoch history for the adaptive model. | No (metrics report) |
| `experiments/results/evaluation_test.json` | Latest test-split evaluation report from `scripts/evaluate.py` (with per-branch calibration). | No (metrics report) |

---

### 7. Experiment Notebooks (`notebooks/`)

> Launch any notebook with `.\venv\Scripts\jupyter notebook notebooks/` (optional interactive exploration & visualization; not required for CLI training/inference).

| File | Purpose | Need to Run? |
| :--- | :--- | :--- |
| `notebooks/01_dataset_exploration.ipynb` | Phase 1 EmoReact dataset inspection, class imbalance, and valence profiling. | Optional (interactive) |
| `notebooks/02_video_experiments.ipynb` | Phase 2 uniform frame sampling & ResNet-18 visual feature experiments. | Optional (interactive) |
| `notebooks/03_audio_experiments.ipynb` | Phase 3 16 kHz WAV preprocessing, Log-Mel spectrograms & 2D-CNN experiments. | Optional (interactive) |
| `notebooks/04_text_experiments.ipynb` | Phase 3 text absence audit & DistilBERT encoding experiments. | Optional (interactive) |
| `notebooks/05_emotion_experiments.ipynb` | Phase 5 Emotion/Context parallel branches & affective valence experiments. | Optional (interactive) |
| `notebooks/06_uncertainty_experiments.ipynb` | Phase 6 temperature calibration, ECE curves, MC-Dropout & gate ablation. | Optional (interactive) |
| `notebooks/07_temporal_experiments.ipynb` | Phase 7 BiLSTM, $\Delta E_t$ velocity, persistence EMA & temporal attention plots. | Optional (interactive) |
| `notebooks/08_sentiment_experiments.ipynb` | Phases 8–9 latent sentiment mapping, polarity & full pipeline walkthrough. | Optional (interactive) |
| `notebooks/09_training_and_evaluation.ipynb` | Phases 10–11 training curves, `.pkl` loading, per-emotion charts & confusion matrix. | Optional (interactive) |

---

### 8. Tests (`tests/`)

> Run the full automated suite with `.\venv\Scripts\python -m pytest -q`, or any single file with `.\venv\Scripts\python -m pytest tests/<file>.py -v`.

| File | What It Tests |
| :--- | :--- |
| `tests/test_config.py`, `test_logger.py`, `test_seed.py` | Utility config loading, logging handler isolation, and deterministic seeding. |
| `tests/test_data.py`, `test_dataset.py`, `test_audio_extraction.py`, `test_preprocessing_edge_cases.py`, `test_transforms.py` | Manifest validation, leakage checks, `ManifestDataset` / `DataLoader`, WAV extraction, edge cases, and video transforms. |
| `tests/test_video_encoder.py`, `test_audio_encoder.py`, `test_text_encoder.py`, `test_missing_audio_batchnorm.py`, `test_encoder_integration.py` | ResNet-18, 2D-CNN (with missing-audio BatchNorm isolation), mocked DistilBERT, and encoder-to-aligner contracts. |
| `tests/test_encoders.py` | Empty placeholder (`0` bytes). |
| `tests/test_alignment.py`, `test_fusion.py`, `test_phase4_integration.py` | `ModalityAligner` shape/mask contracts, `MultimodalFusion` attention masking, and gradient flow. |
| `tests/test_emotion.py`, `test_uncertainty.py`, `test_phase6_integration.py` | `EmotionClassifier`, `AffectiveStateEstimator`, temperature calibration, ECE/Brier, `UncertaintyEstimator`, and `UncertaintyAwareGate`. |
| `tests/test_temporal.py`, `test_sentiment.py` | `TemporalEncoder`, `TransitionAnalyzer`, `LatentSentimentMapper`, `SentimentHead`, and valence-to-sentiment thresholds. |
| `tests/test_integration.py`, `test_training.py`, `test_modality_adaptive.py`, `test_calibration_consistency.py` | End-to-end `MultimodalSentimentModel`, `MultimodalTrainer`, losses/metrics, modality routing (static image BiLSTM bypass, audio/video/text-only, fusion), augmentations/dropout, branch calibration, and `.pkl` checkpoint weight preservation. |

---

### 9. Documentation, Reports & Misc (`docs/`, `reports/`, `misc/`, `others/`)

| Folder / File | What It Does | Need to Run? |
| :--- | :--- | :--- |
| `docs/architecture/module_interfaces.md` | Canonical tensor shapes, contracts, and output schemas across Stages 1–9. | No (documentation) |
| `docs/PROJECT_GUIDE.md` | This comprehensive file-by-file reference & run guide. | No (documentation) |
| `docs/architecture/{data_flow.md, system_architecture.md}`, `docs/decisions/ADR-001-model-architecture.md`, `docs/research/{evaluation_strategy.md, methodology.md, problem_statement.md}` | Empty documentation placeholders (`0` bytes). | No |
| `reports/phase_0/` .. `reports/phase_6/`, `reports/final_audit/`, `reports/testing/` | Historical phase audit reports, bug fix logs, module inventory CSV, and validation reports. | No (historical reports) |
| `misc/file structure.txt` | Early snapshot of repository tree structure. | No |
| `others/dataset exploration sanyal.ipynb`, `prompts.txt`, `Proposed Multimodal Sentiment Architecture.png` | Reference research notebook, prompt archive, and architecture diagram image. | No |

---

## Part 2: Step-by-Step End-to-End Execution Workflow

Follow these steps in order from the project root (`C:\Niladri\empty\coding\projects\Multimodal-Sentiment-Derivation`).

### Step 1: Activate Virtual Environment & Verify Installation
* **Purpose**: Ensures Python 3.10, PyTorch, Streamlit, OpenCV, SciPy, and the `sentiment_derivation` package are available in `.\venv\`.
* **Command**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  .\venv\Scripts\pip install -e .
  ```

### Step 2: Validate Dataset & Extract Audio *(Skip if `data/processed/processed_manifest.json` & `audio/` already exist)*
* **Purpose**: Validates all 1,102 `EmoReact_V_1.0` clips, records class imbalance stats, extracts 16 kHz mono WAV audio via `ffmpeg`, and writes `processed_manifest.json`.
* **Command**:
  ```powershell
  .\venv\Scripts\python scripts/prepare_data.py --extract-audio
  ```

### Step 3: Run the Automated Test Suite
* **Purpose**: Verifies tensor contracts, missing-modality handling, modality-aware routing, calibration math, and loss gradients before training or inference.
* **Command**:
  ```powershell
  .\venv\Scripts\python -m pytest -q
  ```

### Step 4: Train the Modality-Adaptive Model *(Skip if `checkpoints/best_adaptive_model_new.pkl` already exists)*
* **Purpose**: Caches frozen ResNet-18 visual features & Log-Mel audio spectrograms (`data/processed/feature_cache/`), trains all multimodal + unimodal heads with modality dropout & focal/auxiliary losses, fits validation branch calibrators, saves `.pt`/`.pkl` checkpoints, and exports evaluation reports.
* **Command**:
  ```powershell
  .\venv\Scripts\python scripts/train.py --training-config configs/training.yaml --model-config configs/model.yaml
  ```

### Step 5: *(Optional)* Attach Validation Branch Calibrators to an Existing Checkpoint
* **Purpose**: Fits per-branch temperature calibrators (`multimodal_fusion`, `video_only`, `static_image`, `audio_only`) strictly on `val_cache.pt` without retraining or modifying `model_state_dict` weights.
* **Command**:
  ```powershell
  .\venv\Scripts\python scripts/calibrate_checkpoint.py --checkpoint checkpoints/best_adaptive_model_new.pt
  ```

### Step 6: Evaluate Checkpoints & Generate Metrics Reports
* **Purpose**: Measures Multimodal Fusion + individual unimodal branches + Uncertainty Gate ablation on held-out `test` (or `val`) splits, saving JSON results to `experiments/results/evaluation_<split>.json`.
* **Command**:
  ```powershell
  .\venv\Scripts\python scripts/evaluate.py --checkpoint checkpoints/best_adaptive_model_new.pt --split test
  ```
* **Inspect Saved Reports**: Check [`experiments/results/evaluation_test.json`](file:///c:/Niladri/empty/coding/projects/Multimodal-Sentiment-Derivation/experiments/results/evaluation_test.json) and [`experiments/results/adaptive_evaluation_report_new.json`](file:///c:/Niladri/empty/coding/projects/Multimodal-Sentiment-Derivation/experiments/results/adaptive_evaluation_report_new.json).

### Step 7: Run Inference (CLI or Interactive Streamlit Web App)
* **Option A — Interactive Multimodal UI** *(Upload images, videos, audio clips, or text using `best_adaptive_model_new.pkl`)*:
  ```powershell
  .\venv\Scripts\streamlit run streamlit_app/app.py
  ```
  Then open **http://localhost:8501** in your browser.
* **Option B — Command-Line Smoke / Feature Inference**:
  ```powershell
  .\venv\Scripts\python scripts/predict.py --demo
  ```

### Step 8: *(Optional)* Inspect Training Curves & Stage Experiments in Jupyter
* **Purpose**: Explore interactive plots (loss/accuracy convergence, confusion matrices, ECE reliability curves, $\Delta E_t$ temporal trajectories).
* **Command**:
  ```powershell
  .\venv\Scripts\jupyter notebook notebooks/09_training_and_evaluation.ipynb
  ```
