"""Execution script for Modality-Adaptive Training & Evaluation on EmoReact.

Main entry point to:
1. Load model and training configs (`configs/model.yaml`, `configs/training.yaml`).
2. Extract/load cached frozen ResNet-18 visual features & Log-Mel spectrograms.
3. Compute smoothed sqrt class-imbalance weights on the train split only.
4. Train `MultimodalSentimentModel` with modality dropout, quality augmentations,
   focal imbalance losses, and auxiliary unimodal losses (`visual`, `audio`, `text`).
5. Fit `MultiLabelTemperatureCalibrator` strictly on validation logits.
6. Evaluate Multimodal Fusion + Independent Unimodal Branches (`video_only`,
   `static_image`, `audio_only`) on validation and held-out test splits, and compare
   against `experiments/results/baseline_evaluation_report.json` when available.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentiment_derivation.integration.model import MultimodalSentimentModel  # noqa: E402
from sentiment_derivation.training import (  # noqa: E402
    AugmentationConfig,
    CachedMultimodalDataset,
    ModalityAugmenter,
    ModalityDropout,
    ModalityDropoutConfig,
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
        description="Modality-Adaptive Multimodal Training & Evaluation on EmoReact"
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


def _compare_with_baseline(
    adaptive_test: Dict[str, Any],
    baseline_path: Path,
) -> Dict[str, Any]:
    """Compare measured adaptive test metrics against saved baseline metrics."""
    if not baseline_path.is_file():
        return {"available": False, "reason": f"Baseline report not found at {baseline_path}"}
    with baseline_path.open("r", encoding="utf-8") as f:
        baseline = json.load(f)
    base_test = baseline.get("test_metrics", {})
    if not base_test:
        return {"available": False, "reason": "Baseline report has no test_metrics section."}

    b_sent = base_test["stage9_sentiment"]
    a_sent = adaptive_test["stage9_sentiment"]
    b_emo = base_test["stage4_emotion"]
    a_emo = adaptive_test["stage4_emotion"]
    b_val = base_test["stage4_valence"]
    a_val = adaptive_test["stage4_valence"]

    return {
        "available": True,
        "baseline_report": str(baseline_path),
        "multimodal_sentiment_accuracy": {
            "baseline": b_sent["accuracy"],
            "adaptive": a_sent["accuracy"],
            "delta": round(a_sent["accuracy"] - b_sent["accuracy"], 4),
        },
        "multimodal_sentiment_macro_f1": {
            "baseline": b_sent["macro_f1"],
            "adaptive": a_sent["macro_f1"],
            "delta": round(a_sent["macro_f1"] - b_sent["macro_f1"], 4),
        },
        "multimodal_emotion_macro_f1": {
            "baseline": b_emo["macro_f1"],
            "adaptive": a_emo["macro_f1"],
            "delta": round(a_emo["macro_f1"] - b_emo["macro_f1"], 4),
        },
        "multimodal_emotion_macro_auroc": {
            "baseline": b_emo["macro_auroc"],
            "adaptive": a_emo["macro_auroc"],
            "delta": (
                round(a_emo["macro_auroc"] - b_emo["macro_auroc"], 4)
                if a_emo["macro_auroc"] is not None and b_emo["macro_auroc"] is not None
                else None
            ),
        },
        "multimodal_valence_mae": {
            "baseline": b_val["mae"],
            "adaptive": a_val["mae"],
            "delta": round(a_val["mae"] - b_val["mae"], 4),
        },
    }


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
    imb_cfg = train_cfg.get("class_imbalance", {})
    sent_cfg = train_cfg.get("sentiment_mapping", {})
    cal_cfg = train_cfg.get("calibration", {})

    manifest_path = PROJECT_ROOT / paths_cfg.get("manifest_path", "data/processed/processed_manifest.json")
    cache_dir = PROJECT_ROOT / paths_cfg.get("feature_cache_dir", "data/processed/feature_cache")
    ckpt_dir = PROJECT_ROOT / paths_cfg.get("checkpoint_dir", "checkpoints")
    ckpt_path = ckpt_dir / paths_cfg.get("best_checkpoint_name", "best_adaptive_model_new.pt")
    baseline_path = PROJECT_ROOT / paths_cfg.get("baseline_report_path", "experiments/results/baseline_evaluation_report_old.json")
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

    # 2. Initialize Model (retains existing encoders, fusion, BiLSTM, transitions, gate & unimodal heads)
    model = MultimodalSentimentModel.from_config(model_cfg, load_encoders=True)

    # 3. Compute smoothed class weights strictly from train split (prevent leakage)
    pos_weight = None
    if imb_cfg.get("use_pos_weight", True):
        pos_weight = compute_emotion_pos_weights(
            train_ds.emotion_labels,
            max_pos_weight=float(imb_cfg.get("max_pos_weight", 4.0)),
            smoothing=str(imb_cfg.get("pos_weight_smoothing", "sqrt")),
        )
    neutral_margin = float(sent_cfg.get("neutral_margin", 0.25))
    sent_class_weights = compute_sentiment_class_weights(
        train_ds.valence,
        neutral_margin=neutral_margin,
        smoothing=str(imb_cfg.get("sentiment_smoothing", "sqrt")),
        max_weight=float(imb_cfg.get("max_sentiment_weight", 2.5)),
    )

    loss_fn = MultiTaskSentimentLoss.from_config(
        train_cfg,
        pos_weight=pos_weight,
        sentiment_class_weights=sent_class_weights,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = float(opt_cfg.get("learning_rate", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 2e-4))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    num_epochs = int(args.epochs if args.epochs is not None else opt_cfg.get("num_epochs", 25))
    scheduler = None
    if opt_cfg.get("scheduler", "cosine") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(num_epochs, 1),
            eta_min=float(opt_cfg.get("min_lr", 1e-5)),
        )

    modality_dropout = ModalityDropout(ModalityDropoutConfig.from_config(train_cfg))
    augmenter = ModalityAugmenter(AugmentationConfig.from_config(train_cfg))

    trainer = MultimodalTrainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        grad_clip_norm=float(opt_cfg.get("grad_clip_norm", 1.0)),
        neutral_margin=neutral_margin,
        modality_dropout=modality_dropout,
        augmenter=augmenter,
    )

    logger.info(
        "Starting modality-adaptive training for %d epochs (%d train / %d val)...",
        num_epochs,
        len(train_ds),
        len(val_ds),
    )
    train_result = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        early_stopping_patience=int(opt_cfg.get("early_stopping_patience", 8)),
        checkpoint_path=ckpt_path,
    )

    # 4. Evaluate Multimodal + Unimodal Branches on Val and Test (with branch calibrators)
    calibrator = train_result["calibrator"]
    branch_calibrators = train_result.get("branch_calibrators")
    n_bins = int(cal_cfg.get("n_bins", 10))

    val_report = evaluate_model(
        model=model,
        dataloader=val_loader,
        device=device,
        calibrator=calibrator,
        branch_calibrators=branch_calibrators,
        run_gate_ablation=True,
        evaluate_unimodal_branches=True,
        neutral_margin=neutral_margin,
        n_bins=n_bins,
    )
    test_report = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        calibrator=calibrator,
        branch_calibrators=branch_calibrators,
        run_gate_ablation=True,
        evaluate_unimodal_branches=True,
        neutral_margin=neutral_margin,
        n_bins=n_bins,
    )
    comparison = _compare_with_baseline(test_report, baseline_path)

    full_report = {
        "best_epoch": train_result["best_epoch"],
        "best_val_composite_score": train_result["best_composite_score"],
        "split_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "branch_calibration_status": train_result.get("branch_calibration_status", {}),
        "dataset_supervision_note": (
            "EmoReact_V_1.0 supplies clip-level annotations only (8 binary emotions + continuous valence) "
            "and 0 text transcripts. Visual and audio unimodal heads are therefore weakly supervised by "
            "clip-level labels during modality-adaptive training."
        ),
        "validation_metrics": val_report,
        "test_metrics": test_report,
        "baseline_comparison": comparison,
    }

    history_path = results_dir / "adaptive_training_history_new.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(train_result["history"], f, indent=2)

    report_path = results_dir / "adaptive_evaluation_report_new.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    logger.info("Saved adaptive training history -> %s", history_path)
    logger.info("Saved adaptive evaluation report -> %s", report_path)

    s9 = test_report["stage9_sentiment"]
    s4_e = test_report["stage4_emotion"]
    s4_v = test_report["stage4_valence"]
    s6 = test_report["stage6_uncertainty"]
    mod_eval = test_report.get("modality_specific_evaluation", {})

    print("\n" + "=" * 72)
    print(f"    MODALITY-ADAPTIVE TEST REPORT (BEST EPOCH = {train_result['best_epoch']})")
    print("=" * 72)
    print(f"  [Multimodal V+A] Sentiment Acc / Macro F1 : {s9['accuracy']:.4f} / {s9['macro_f1']:.4f}")
    print(f"  [Multimodal V+A] Emotion Macro F1 / AUROC : {s4_e['macro_f1']:.4f} / {s4_e['macro_auroc']}")
    print(f"  [Multimodal V+A] Valence MAE / Pearson r  : {s4_v['mae']:.4f} / {s4_v['pearson_r']:.4f}")
    print(
        f"  [Stage 6 Calib]  Macro ECE (Uncal -> Cal) : "
        f"{s6['uncalibrated_macro_ece']:.4f} -> {s6.get('calibrated_macro_ece', s6['macro_ece']):.4f}"
    )
    for route_name in ("video_only", "static_image", "audio_only"):
        if route_name in mod_eval:
            r_s = mod_eval[route_name]["sentiment"]
            print(
                f"  [{route_name:<14}] Sentiment Acc={r_s['accuracy']:.4f} F1={r_s['macro_f1']:.4f} | "
                f"EmoF1={mod_eval[route_name]['emotion_macro_f1']:.4f}"
            )
    if comparison.get("available"):
        print("-" * 72)
        print(
            f"  Baseline Diff -> Acc: {comparison['multimodal_sentiment_accuracy']['delta']:+.4f} | "
            f"Macro F1: {comparison['multimodal_sentiment_macro_f1']['delta']:+.4f} | "
            f"Emo F1: {comparison['multimodal_emotion_macro_f1']['delta']:+.4f}"
        )
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
