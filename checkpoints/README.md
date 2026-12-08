# Model Checkpoints Documentation

This directory manages trained model weights, optimization states, and periodic experiment checkpoints for the **Multimodal Emotion-to-Sentiment Derivation and Mapping** system.

---

## 1. Version Control & Git Commit Policy

> [!CAUTION]
> **Do Not Commit Checkpoints to Git**:
> In accordance with [`AGENTS.md`](file:///c:/Niladri/empty/coding/projects/Multimodal-Sentiment-Derivation/AGENTS.md) Section 9 (*Model Training and Resource Management*), **binary weight files (`*.pt`, `*.pth`, `*.bin`, `*.ckpt`) must never be committed to the Git repository**.

This directory is monitored by `.gitignore` to prevent accidental inclusion of large binary weights. For external sharing or persistent archival, use Google Drive mounts (in Colab) or an approved external artifact registry (e.g., Hugging Face Hub or S3).

---

## 2. Checkpoint Storage Structure

When running training scripts or experimental workflows, checkpoints are saved locally under this directory following this organization:

```text
checkpoints/
├── README.md                           # This documentation file
├── best_baseline_model_old.pt          # Historical baseline PyTorch checkpoint
├── best_baseline_model_old.pkl         # Historical baseline CPU pickle bundle
├── best_adaptive_model_new.pt          # Modality-adaptive PyTorch checkpoint
└── best_adaptive_model_new.pkl         # Modality-adaptive CPU pickle bundle (with branch calibrators)
```

---

## 3. Standard Checkpoint Schema

All saved adaptive checkpoints include the model weights, validation-fitted calibrators, and training metadata:

```python
checkpoint = {
    "best_epoch": best_epoch,
    "best_composite_score": best_composite_score,
    "model_state_dict": model.state_dict(),
    "calibrator_state_dict": calibrator.state_dict(),          # Primary multimodal calibrator
    "branch_calibrators_state_dict": {                         # Modality-specific val calibrators
        "multimodal_fusion": ...,
        "video_only": ...,
        "static_image": ...,
        "audio_only": ...,
    },
    "branch_calibration_status": branch_calibration_status,    # Fitted / skipped status per branch
    "history": history,
}
torch.save(checkpoint, "checkpoints/best_adaptive_model_new.pt")
```

To attach or refresh `branch_calibrators_state_dict` on an existing checkpoint strictly using the validation split (without altering model weights):

```powershell
.\venv\Scripts\python scripts/calibrate_checkpoint.py --checkpoint checkpoints/best_adaptive_model_new.pt
```

---

## 4. Checkpoint Loading Guidelines

To restore a checkpoint for inference or continued training:

```python
import torch
from sentiment_derivation.sentiment import SentimentDerivationPipeline

checkpoint_path = "checkpoints/pipeline/pipeline_best.pt"
checkpoint = torch.load(checkpoint_path, map_location="cpu")

# Restore model weights
model = SentimentDerivationPipeline.from_config(checkpoint["config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print(f"Loaded checkpoint from Epoch {checkpoint['epoch']} with Val Loss {checkpoint['metrics']['val_loss']:.4f}")
```

---

## 5. Google Colab Persistence Protocol

When executing in Google Colab:
1. Mount Google Drive at the beginning of training:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. Symlink or copy saved checkpoints from `checkpoints/` to `/content/drive/MyDrive/Multimodal-Sentiment-Derivation/checkpoints/` at the end of each validation epoch to guard against runtime disconnections.
