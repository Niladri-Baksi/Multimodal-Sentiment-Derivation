"""Post-hoc validation-only branch calibration utility for saved checkpoints.

Loads an existing model checkpoint (``.pt`` and/or ``.pkl``), evaluates validation
logits across all available modality routes (``multimodal_fusion``, ``video_only``,
``static_image``, ``audio_only``, and ``text_only`` when present), fits separate
:class:`MultiLabelTemperatureCalibrator` instances strictly on the validation split,
and writes ``branch_calibrators_state_dict`` and ``branch_calibration_status`` back
without altering ``model_state_dict``, ``best_epoch``, ``best_composite_score``, or
``history``.
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentiment_derivation.integration.model import MultimodalSentimentModel  # noqa: E402
from sentiment_derivation.training import (  # noqa: E402
    CachedMultimodalDataset,
    extract_and_cache_split_features,
    fit_branch_calibrators,
)
from sentiment_derivation.utils.config import load_config  # noqa: E402
from sentiment_derivation.utils.logger import configure_logging  # noqa: E402

logger = logging.getLogger("calibrate_checkpoint")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and attach validation-only modality branch calibrators to a checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "best_adaptive_model_new.pt"),
        help="Path to target .pt checkpoint (paired .pkl is updated alongside it).",
    )
    parser.add_argument(
        "--training-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "training.yaml"),
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "model.yaml"),
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=10,
        help="Minimum validation samples required to fit a branch calibrator.",
    )
    return parser.parse_args()


def calibrate_checkpoint_file(
    checkpoint_pt_path: Path,
    model_cfg: Dict[str, Any],
    val_loader: DataLoader[Dict[str, Any]],
    *,
    device: torch.device,
    neutral_margin: float = 0.25,
    min_samples: int = 10,
    lr: float = 0.05,
    max_iter: int = 100,
    load_encoders: bool = True,
) -> Dict[str, Any]:
    """Attach branch_calibrators_state_dict to .pt (and paired .pkl) without changing model weights."""
    if not checkpoint_pt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_pt_path}")

    pt_payload = torch.load(checkpoint_pt_path, map_location="cpu", weights_only=False)
    model = MultimodalSentimentModel.from_config(model_cfg, load_encoders=load_encoders).to(device)
    model.load_state_dict(pt_payload["model_state_dict"])
    model.eval()

    branch_calibrators, branch_status = fit_branch_calibrators(
        model=model,
        val_loader=val_loader,
        device=device,
        min_samples=min_samples,
        neutral_margin=neutral_margin,
        lr=lr,
        max_iter=max_iter,
    )

    branch_states = {
        branch: cal.state_dict() for branch, cal in branch_calibrators.items()
    }
    cpu_branch_states = {
        branch: {k: v.detach().cpu() for k, v in state.items()}
        for branch, state in branch_states.items()
    }

    # Update primary calibrator_state_dict only if multimodal_fusion was fitted (otherwise keep existing)
    primary_cal = branch_calibrators.get("multimodal_fusion")

    # Preserve model_state_dict, best_epoch, best_composite_score, and history identically
    updated_pt = dict(pt_payload)
    if primary_cal is not None:
        updated_pt["calibrator_state_dict"] = primary_cal.state_dict()
    updated_pt["branch_calibrators_state_dict"] = branch_states
    updated_pt["branch_calibration_status"] = branch_status
    torch.save(updated_pt, checkpoint_pt_path)
    logger.info("Updated .pt checkpoint with branch calibrators -> %s", checkpoint_pt_path)

    pkl_path = checkpoint_pt_path.with_suffix(".pkl")
    if pkl_path.exists():
        with pkl_path.open("rb") as f:
            pkl_payload = pickle.load(f)
    else:
        pkl_payload = {
            "best_epoch": pt_payload.get("best_epoch"),
            "best_composite_score": pt_payload.get("best_composite_score"),
            "model_state_dict": {
                k: v.detach().cpu() for k, v in pt_payload["model_state_dict"].items()
            },
            "calibrator_state_dict": {
                k: v.detach().cpu()
                for k, v in pt_payload.get("calibrator_state_dict", {}).items()
            },
            "history": pt_payload.get("history", []),
        }

    if primary_cal is not None:
        pkl_payload["calibrator_state_dict"] = {
            k: v.detach().cpu() for k, v in primary_cal.state_dict().items()
        }
    pkl_payload["branch_calibrators_state_dict"] = cpu_branch_states
    pkl_payload["branch_calibration_status"] = branch_status

    with pkl_path.open("wb") as f:
        pickle.dump(pkl_payload, f)
    logger.info("Updated .pkl checkpoint with branch calibrators -> %s", pkl_path)

    return branch_status


def main() -> None:
    configure_logging(name="calibrate_checkpoint", level="INFO")
    configure_logging(name="sentiment_derivation", level="INFO")
    args = parse_args()

    train_cfg = load_config(args.training_config)
    model_cfg = load_config(args.model_config)

    pref = str(train_cfg.get("device", "auto"))
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if pref == "auto"
        else torch.device(pref)
    )

    paths_cfg = train_cfg.get("paths", {})
    data_cfg = train_cfg.get("data", {})
    sent_cfg = train_cfg.get("sentiment_mapping", {})
    cal_cfg = train_cfg.get("calibration", {})

    manifest_path = PROJECT_ROOT / paths_cfg.get("manifest_path", "data/processed/processed_manifest.json")
    cache_dir = PROJECT_ROOT / paths_cfg.get("feature_cache_dir", "data/processed/feature_cache")

    val_cache = extract_and_cache_split_features(
        manifest_path=manifest_path,
        split="val",
        cache_dir=cache_dir,
        num_frames=int(data_cfg.get("num_frames", 16)),
        image_size=tuple(data_cfg.get("image_size", [224, 224])),
        batch_size=int(data_cfg.get("batch_size", 32)),
        device=device,
    )
    val_ds = CachedMultimodalDataset(val_cache)
    val_loader = DataLoader(
        val_ds,
        batch_size=int(data_cfg.get("eval_batch_size", 64)),
        shuffle=False,
    )

    status = calibrate_checkpoint_file(
        checkpoint_pt_path=Path(args.checkpoint),
        model_cfg=model_cfg,
        val_loader=val_loader,
        device=device,
        neutral_margin=float(sent_cfg.get("neutral_margin", 0.25)),
        min_samples=int(args.min_samples),
        lr=float(cal_cfg.get("lr", 0.05)),
        max_iter=int(cal_cfg.get("max_iter", 100)),
        load_encoders=True,
    )

    print("\nBranch Calibration Summary (Validation Split Only):")
    for branch, info in status.items():
        if info["status"] == "fitted":
            print(
                f"  - {branch:<18}: fitted on {info['val_samples']} val samples | "
                f"ECE={info['calibrated_macro_ece']:.4f} Brier={info['calibrated_macro_brier']:.4f}"
            )
        else:
            print(f"  - {branch:<18}: {info['status']} (val_samples={info['val_samples']})")


if __name__ == "__main__":
    main()
