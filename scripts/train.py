"""Execution script for Phase 10 Training & Phase 11 Evaluation on EmoReact.

Main entry point to:
1. Load model and training configs (`configs/model.yaml`, `configs/training.yaml`).
2. Extract/load cached frozen ResNet-18 visual features & Log-Mel spectrograms
   across train, val, and test splits (`data/processed/feature_cache/`).
3. Train `MultimodalSentimentModel` with multi-task emotion, valence, and sentiment losses.
4. Fit `MultiLabelTemperatureCalibrator` strictly on validation logits.
5. Save best checkpoint to `checkpoints/best_baseline_model.pt`.
6. Evaluate all canonical modules on `val` and `test` splits and persist metrics reports
   to `experiments/results/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentiment_derivation.integration.model import MultimodalSentimentModel  # noqa: E402
from sentiment_derivation.training import (  # noqa: E402
    CachedMultimodalDataset,
    MultiTaskSentimentLoss,
    MultimodalTrainer,
    compute_emotion_pos_weights,
    compute_sentiment_class_weights,
    evaluate_model,
    extract_and_cache_split_features,
)
from sentiment_derivation.utils.config import load_config  # noqa: E402
from sentiment_derivation.utils.logger import configure_logging  # noqa: E402
from sentiment_derivation.utils.seed import set_seed  # noqa: E402

logger = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 10 & 11: Train and Evaluate Multimodal Sentiment Model"
    )
    parser.add_argument(
        "--training-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "training.yaml"),
        help="Path to training YAML config",
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "model.yaml"),
        help="Path to model YAML config",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of training epochs",
    )
    parser.add_argument(
        "--force-cache",
        action="store_true",
        help="Re-extract cached ResNet-18 + Log-Mel features even if cache files exist",
    )
    return parser.parse_args()


def _resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def main() -> None:
    configure_logging(name="train", level="INFO")
    configure_logging(name="sentiment_derivation", level="INFO")
    args = parse_args()

    train_cfg = load_config(args.training_config)
    model_cfg = load_config(args.model_config)

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    device = _resolve_device(str(train_cfg.get("device", "auto")))
    logger.info("Using compute device: %s (seed=%d)", device, seed)

    paths_cfg = train_cfg.get("paths", {})
    data_cfg = train_cfg.get("data", {})
    opt_cfg = train_cfg.get("optimization", {})
    loss_cfg = train_cfg.get("loss_weights", {})
    sent_cfg = train_cfg.get("sentiment_mapping", {})
    cal_cfg = train_cfg.get("calibration", {})

    manifest_path = PROJECT_ROOT / paths_cfg.get("manifest_path", "data/processed/processed_manifest.json")
    cache_dir = PROJECT_ROOT / paths_cfg.get("feature_cache_dir", "data/processed/feature_cache")
    ckpt_dir = PROJECT_ROOT / paths_cfg.get("checkpoint_dir", "checkpoints")
    ckpt_path = ckpt_dir / paths_cfg.get("best_checkpoint_name", "best_baseline_model.pt")
    results_dir = PROJECT_ROOT / paths_cfg.get("results_dir", "experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract / Load Feature Caches for Train, Val, Test
    cache_files = {}
    for split in ("train", "val", "test"):
        cache_files[split] = extract_and_cache_split_features(
            manifest_path=manifest_path,
            split=split,
            cache_dir=cache_dir,
            num_frames=int(data_cfg.get("num_frames", 16)),
            image_size=tuple(data_cfg.get("image_size", [224, 224])),
            batch_size=int(data_cfg.get("batch_size", 32)),
            device=device,
            force=args.force_cache,
        )

    train_ds = CachedMultimodalDataset(cache_files["train"])
    val_ds = CachedMultimodalDataset(cache_files["val"])
    test_ds = CachedMultimodalDataset(cache_files["test"])

    batch_size = int(data_cfg.get("batch_size", 32))
    eval_bs = int(data_cfg.get("eval_batch_size", 64))

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False)

    # 2. Initialize Model (with trainable AudioEncoder + frozen visual backbone handled by cache)
    model = MultimodalSentimentModel.from_config(model_cfg, load_encoders=True)

    # 3. Compute class weights from train split only (prevent leakage)
    pos_weight = None
    if loss_cfg.get("use_pos_weight", True):
        pos_weight = compute_emotion_pos_weights(
            train_ds.emotion_labels,
            max_pos_weight=float(loss_cfg.get("max_pos_weight", 10.0)),
        )
    neutral_margin = float(sent_cfg.get("neutral_margin", 0.25))
    sent_class_weights = compute_sentiment_class_weights(
        train_ds.valence,
        neutral_margin=neutral_margin,
    )

    loss_fn = MultiTaskSentimentLoss.from_config(
        train_cfg,
        pos_weight=pos_weight,
        sentiment_class_weights=sent_class_weights,
    )

    # Only optimize trainable parameters (ResNet-18 frozen; AudioEncoder + downstream heads trainable)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = float(opt_cfg.get("learning_rate", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    num_epochs = int(args.epochs if args.epochs is not None else opt_cfg.get("num_epochs", 25))
    scheduler = None
    if opt_cfg.get("scheduler", "cosine") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(num_epochs, 1),
            eta_min=float(opt_cfg.get("min_lr", 1e-5)),
        )

    trainer = MultimodalTrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        grad_clip_norm=float(opt_cfg.get("grad_clip_norm", 1.0)),
        neutral_margin=neutral_margin,
    )

    logger.info(
        "Starting training for %d epochs on %d train / %d val samples...",
        num_epochs,
        len(train_ds),
        len(val_ds),
    )
    train_result = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        early_stopping_patience=int(opt_cfg.get("early_stopping_patience", 7)),
        checkpoint_path=ckpt_path,
    )

    # 4. Evaluate Best Model on Validation and Held-Out Test Splits
    calibrator = train_result["calibrator"]
    n_bins = int(cal_cfg.get("n_bins", 10))

    val_report = evaluate_model(
        model=model,
        dataloader=val_loader,
        device=device,
        calibrator=calibrator,
        run_gate_ablation=True,
        neutral_margin=neutral_margin,
        n_bins=n_bins,
    )
    test_report = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        calibrator=calibrator,
        run_gate_ablation=True,
        neutral_margin=neutral_margin,
        n_bins=n_bins,
    )

    full_report = {
        "best_epoch": train_result["best_epoch"],
        "best_val_composite_score": train_result["best_composite_score"],
        "split_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "validation_metrics": val_report,
        "test_metrics": test_report,
    }

    history_path = results_dir / "training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(train_result["history"], f, indent=2)

    report_path = results_dir / "baseline_evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    logger.info("Saved training history -> %s", history_path)
    logger.info("Saved full evaluation report -> %s", report_path)

    # Print crisp console summary
    s9 = test_report["stage9_sentiment"]
    s4_e = test_report["stage4_emotion"]
    s4_v = test_report["stage4_valence"]
    s6 = test_report["stage6_uncertainty"]
    s7 = test_report["stage7_uncertainty_gate"]

    print("\n" + "=" * 68)
    print("       EMOREACT TEST SET EVALUATION REPORT (BEST EPOCH =", train_result["best_epoch"], ")")
    print("=" * 68)
    print(f"  [Stage 9] Sentiment 3-Class Accuracy : {s9['accuracy']:.4f}")
    print(f"  [Stage 9] Sentiment Macro F1         : {s9['macro_f1']:.4f} (Weighted: {s9['weighted_f1']:.4f})")
    print(f"  [Stage 9] Polarity MAE / Pearson r   : {s9.get('polarity_mae', 0.0):.4f} / {s9.get('polarity_pearson_r', 0.0):.4f}")
    print(f"  [Stage 4] Emotion Macro F1 / AUROC   : {s4_e['macro_f1']:.4f} / {s4_e['macro_auroc']}")
    print(f"  [Stage 4] Valence MAE / Pearson r    : {s4_v['mae']:.4f} / {s4_v['pearson_r']:.4f}")
    print(
        f"  [Stage 6] Macro ECE (Uncal -> Cal)   : "
        f"{s6['uncalibrated_macro_ece']:.4f} -> {s6.get('calibrated_macro_ece', s6['macro_ece']):.4f}"
    )
    if "ablation_ungated_sentiment" in s7:
        ab = s7["ablation_ungated_sentiment"]
        print(
            f"  [Stage 7] Uncertainty Gate Ablation  : "
            f"Gated Acc={s9['accuracy']:.4f} vs Ungated={ab['accuracy']:.4f} "
            f"(delta={ab['accuracy_delta_with_gate']:+.4f})"
        )
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()
