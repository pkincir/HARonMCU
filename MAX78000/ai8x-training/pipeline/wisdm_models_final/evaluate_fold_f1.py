#!/usr/bin/env python3
"""Evaluate final WISDM checkpoints with held-out-group and subject-wise macro-F1.

This compares the original PyTorch float32 KD checkpoints against the final
ai8x QAT/q8 checkpoints used for MAX78000 deployment. WISDM uses 5
GroupShuffleSplit folds, so the script writes both fold-level metrics and
subject-level metrics. The subject summary averages each subject over the folds
where that subject appears in the held-out test group.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


TRAIN_ROOT = Path(
    os.environ.get("TRAIN_ROOT", Path(__file__).resolve().parents[2])
)
SSL_ROOT = Path(os.environ.get("SSL_ROOT", TRAIN_ROOT.parent / "Training"))
FINAL_ROOT = TRAIN_ROOT / "pipeline" / "wisdm_models_final"
SRC_CKPT_ROOT = SSL_ROOT / "student" / "checkpoints"

CLASSES = [
    "catch",
    "chips",
    "clapping",
    "dribbling",
    "drinking",
    "folding",
    "jogging",
    "kicking",
    "pasta",
    "sandwich",
    "sitting",
    "soup",
    "stairs",
    "standing",
    "teeth",
    "typing",
    "walking",
    "writing",
]

TEST_SUBJECTS = [
    ["1603", "1604", "1608", "1612", "1627", "1628", "1638", "1644", "1646", "1649"],
    ["1600", "1602", "1610", "1612", "1620", "1622", "1624", "1632", "1646", "1649"],
    ["1603", "1613", "1620", "1621", "1623", "1629", "1631", "1636", "1647", "1649"],
    ["1602", "1604", "1607", "1613", "1615", "1619", "1625", "1632", "1641", "1650"],
    ["1606", "1607", "1609", "1612", "1619", "1621", "1640", "1645", "1646", "1650"],
]

STAGE_LABELS = {
    "float": "Float32 PyTorch",
    "qat": "Post-QAT ai8x",
    "q8": "Int8 q8 ai8x",
}


@dataclass(frozen=True)
class ModelConfig:
    name: str
    label: str
    ssl_name: str
    ai8x_class: str
    source_stem: str


MODEL_CONFIGS = {
    "tiny": ModelConfig(
        name="tiny",
        label="Tiny",
        ssl_name="tiny",
        ai8x_class="AI85HARTinyStudent",
        source_stem=(
            "distill_tiny_sraw_trraw_aug_cv-groupshuffle5x-test0.2_"
            "val-groupshuffle0.125_T2.0_a0.3_seed42_18-05-2026_23-02-17_"
            "wisdm_5fold_kd_T2.0_a0.3_w5_p15"
        ),
    ),
    "small": ModelConfig(
        name="small",
        label="Small",
        ssl_name="small",
        ai8x_class="AI85HARSmallStudent",
        source_stem=(
            "distill_small_sraw_trraw_aug_cv-groupshuffle5x-test0.2_"
            "val-groupshuffle0.125_T4.0_a0.3_seed42_19-05-2026_00-07-02_"
            "wisdm_5fold_kd_T4.0_a0.3_w0_p15"
        ),
    ),
    "resnet": ModelConfig(
        name="resnet",
        label="ResNet",
        ssl_name="resnet",
        ai8x_class="AI85HARResNetStudent",
        source_stem=(
            "distill_resnet_sraw_trraw_aug_cv-groupshuffle5x-test0.2_"
            "val-groupshuffle0.125_T4.0_a0.3_seed42_18-05-2026_21-18-07_"
            "wisdm_5fold_kd_T4_a0p3_warmup5_pat15"
        ),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute WISDM held-out-group F1 for final checkpoints."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_CONFIGS),
        default=sorted(MODEL_CONFIGS),
        help="Models to evaluate.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["float", "qat", "q8"],
        default=["float", "q8"],
        help="Checkpoint stages to evaluate. Default compares PyTorch float32 vs q8.",
    )
    parser.add_argument(
        "--recipe",
        default="qat60",
        help="Pipeline recipe for ai8x checkpoints, e.g. qat60 or minqat.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=list(range(len(TEST_SUBJECTS))),
        help="WISDM folds to evaluate. Default: 0 1 2 3 4.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=TRAIN_ROOT / "data" / "wisdm_30hz_clean",
        help="Directory containing WISDM X.npy, Y.npy, and pid.npy.",
    )
    parser.add_argument(
        "--src-ckpt-root",
        type=Path,
        default=SRC_CKPT_ROOT,
        help="Directory with source PyTorch KD .pt checkpoints.",
    )
    parser.add_argument(
        "--final-root",
        type=Path,
        default=FINAL_ROOT,
        help="Final WISDM deployment directory containing trained/q8 and trained/qat.",
    )
    parser.add_argument(
        "--ssl-root",
        type=Path,
        default=SSL_ROOT,
        help="ssl-wearables root, used to import student.models.",
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        default=TRAIN_ROOT,
        help="ai8x-training root, used to import ai8x and models/ai85net-har.py.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for CSV and markdown result tables.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--input-scale-g",
        type=float,
        default=1.5,
        help="Raw +/-g range mapped to [0, 1] before ai8x.normalize.",
    )
    parser.add_argument(
        "--write-predictions",
        action="store_true",
        help="Also write one row per evaluated sample.",
    )
    return parser.parse_args()


def validate_folds(folds: list[int]) -> list[int]:
    bad = [fold for fold in folds if fold < 0 or fold >= len(TEST_SUBJECTS)]
    if bad:
        raise ValueError(f"Unsupported folds {bad}; expected values in 0..4")
    return folds


def load_arrays(
    data_root: Path,
    input_scale_g: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_raw = np.load(data_root / "X.npy").astype("f4")
    y_raw = np.load(data_root / "Y.npy")
    pid = np.asarray([str(s) for s in np.load(data_root / "pid.npy")])

    mapping = {label: idx for idx, label in enumerate(CLASSES)}
    y = np.asarray([mapping[str(label)] for label in y_raw], dtype=np.int64)

    x_raw = np.transpose(x_raw, (0, 2, 1))
    x01 = np.clip((x_raw + input_scale_g) / (2.0 * input_scale_g), 0.0, 1.0)
    x_int = np.clip(np.round((x01 - 0.5) * 256.0), -128.0, 127.0)
    x_ai8x_float = x_int / 128.0

    return x_raw.astype("f4"), x_ai8x_float.astype("f4"), x_int.astype("f4"), y, pid


def test_indices_for_fold(pid: np.ndarray, fold: int) -> np.ndarray:
    return np.where(np.isin(pid, TEST_SUBJECTS[fold]))[0]


def subject_indices_within_fold(
    sample_idx: np.ndarray,
    pid: np.ndarray,
    subject: str,
) -> np.ndarray:
    return np.where(pid[sample_idx] == subject)[0]


def clean_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint payload is not a state dict: {type(payload)}")

    if all(str(key).startswith("module.") for key in payload):
        return {str(key)[7:]: value for key, value in payload.items()}
    return dict(payload)


def source_checkpoint_path(
    config: ModelConfig,
    fold: int,
    src_ckpt_root: Path,
) -> Path:
    ckpt = src_ckpt_root / f"{config.source_stem}_fold{fold}_group{fold}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    return ckpt


def qat_checkpoint_path(
    config: ModelConfig,
    fold: int,
    recipe: str,
    final_root: Path,
) -> Path:
    return (
        final_root
        / "trained"
        / "qat"
        / f"har-wisdm-final-{config.name}-{recipe}-fold{fold}-qat-best.pth.tar"
    )


def q8_checkpoint_path(
    config: ModelConfig,
    fold: int,
    recipe: str,
    final_root: Path,
) -> Path:
    return (
        final_root
        / "trained"
        / "q8"
        / f"har-wisdm-final-{config.name}-{recipe}-fold{fold}-q8.pth.tar"
    )


def build_ssl_model(config: ModelConfig, ssl_root: Path) -> torch.nn.Module:
    if str(ssl_root) not in sys.path:
        sys.path.insert(0, str(ssl_root))
    from student.models import build_student  # pylint: disable=import-outside-toplevel

    return build_student(config.ssl_name, num_classes=len(CLASSES))


def load_ai8x_module(train_root: Path):
    if str(train_root) not in sys.path:
        sys.path.insert(0, str(train_root))
    import ai8x  # pylint: disable=import-outside-toplevel

    spec = importlib.util.spec_from_file_location(
        "ai85net_har", train_root / "models" / "ai85net-har.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {train_root / 'models' / 'ai85net-har.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return ai8x, module


def build_ai8x_model(
    config: ModelConfig,
    stage: str,
    train_root: Path,
) -> torch.nn.Module:
    ai8x, har_module = load_ai8x_module(train_root)
    q8_mode = stage == "q8"
    ai8x.set_device(85, simulate=q8_mode, round_avg=False, verbose=False)

    model_kwargs: dict[str, object] = {
        "num_classes": len(CLASSES),
        "num_channels": 3,
        "dimensions": (300, 1),
        "bias": True,
    }
    if q8_mode:
        model_kwargs.update(
            {
                "weight_bits": 8,
                "bias_bits": 8,
                "quantize_activation": True,
            }
        )

    model_cls: Callable[..., torch.nn.Module] = getattr(
        har_module, config.ai8x_class
    )
    model = model_cls(**model_kwargs)
    ai8x.fuse_bn_layers(model)
    return model


def predict_batches(
    model: torch.nn.Module,
    inputs: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    preds: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).float()
            logits = model(batch)
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for true_idx, pred_idx in zip(y_true, y_pred):
        cm[int(true_idx), int(pred_idx)] += 1
    return cm


def metrics_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, object]:
    per_class = f1_score(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        average=None,
        zero_division=0,
    )
    return {
        "n": int(len(y_true)),
        "top1": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class_f1": per_class.astype(float),
        "cm": confusion_matrix(y_true, y_pred),
    }


def evaluate_stage_fold(
    config: ModelConfig,
    stage: str,
    fold: int,
    x_raw: np.ndarray,
    x_ai8x_float: np.ndarray,
    x_int: np.ndarray,
    y: np.ndarray,
    pid: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    idx = test_indices_for_fold(pid, fold)
    y_true = y[idx]

    if stage == "float":
        ckpt = source_checkpoint_path(config, fold, args.src_ckpt_root)
        model = build_ssl_model(config, args.ssl_root)
        model.load_state_dict(clean_state_dict(torch.load(ckpt, map_location="cpu")))
        inputs = x_raw[idx]
    else:
        model = build_ai8x_model(config, stage, args.train_root)
        ckpt = (
            q8_checkpoint_path(config, fold, args.recipe, args.final_root)
            if stage == "q8"
            else qat_checkpoint_path(config, fold, args.recipe, args.final_root)
        )
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        model.load_state_dict(
            clean_state_dict(torch.load(ckpt, map_location="cpu")),
            strict=True,
        )
        inputs = x_int[idx] if stage == "q8" else x_ai8x_float[idx]

    y_pred = predict_batches(model, inputs, args.batch_size)
    metrics = metrics_from_predictions(y_true, y_pred)
    metrics["source"] = str(ckpt)
    return metrics, idx, y_true, y_pred


def pooled_metrics_from_confusion(cm: np.ndarray) -> dict[str, float | int]:
    y_true: list[int] = []
    y_pred: list[int] = []
    for true_idx in range(len(CLASSES)):
        for pred_idx in range(len(CLASSES)):
            count = int(cm[true_idx, pred_idx])
            y_true.extend([true_idx] * count)
            y_pred.extend([pred_idx] * count)
    y_true_np = np.asarray(y_true, dtype=np.int64)
    y_pred_np = np.asarray(y_pred, dtype=np.int64)
    return {
        "pooled_n": int(len(y_true_np)),
        "pooled_top1": float(accuracy_score(y_true_np, y_pred_np)),
        "pooled_balanced_acc": float(balanced_accuracy_score(y_true_np, y_pred_np)),
        "pooled_macro_f1": float(
            f1_score(y_true_np, y_pred_np, average="macro", zero_division=0)
        ),
        "pooled_weighted_f1": float(
            f1_score(y_true_np, y_pred_np, average="weighted", zero_division=0)
        ),
    }


def summarize(stage_metrics: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for metric in ["top1", "balanced_acc", "macro_f1", "weighted_f1"]:
        values = np.asarray([float(row[metric]) for row in stage_metrics])
        summary[f"mean_{metric}"] = float(values.mean())
        summary[f"std_{metric}"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0

    cm = sum(
        (row["cm"] for row in stage_metrics),
        np.zeros((len(CLASSES), len(CLASSES)), dtype=int),
    )
    summary.update(pooled_metrics_from_confusion(cm))
    summary["pooled_confusion"] = json.dumps(cm.tolist(), separators=(",", ":"))
    return summary


def summarize_scalar_rows(
    rows: list[dict[str, object]],
    metrics: list[str],
    prefix: str,
) -> dict[str, float | int]:
    summary: dict[str, float | int] = {f"{prefix}_n": len(rows)}
    for metric in metrics:
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        summary[f"{prefix}_mean_{metric}"] = float(values.mean()) if len(values) else 0.0
        summary[f"{prefix}_std_{metric}"] = (
            float(values.std(ddof=1)) if len(values) > 1 else 0.0
        )
    return summary


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt_pct(value: object) -> str:
    return f"{100.0 * float(value):.2f}"


def write_markdown_table(
    path: Path,
    per_fold_rows: list[dict[str, object]],
    summary_rows: list[dict[str, object]],
    folds: list[int],
) -> None:
    fold_columns = [f"group{fold}" for fold in folds]
    by_key = {
        (str(row["model"]), str(row["stage"])): row
        for row in summary_rows
    }
    fold_lookup = {
        (str(row["model"]), str(row["stage"]), str(row["fold"])): row
        for row in per_fold_rows
    }

    headers = [
        "Model",
        "Checkpoint",
        *fold_columns,
        "Mean macro-F1",
        "Std",
        "Pooled macro-F1",
    ]
    lines = [
        "# WISDM Held-Out-Group Macro-F1",
        "",
        "Values are percentages. Mean and std are computed across the 5 group-shuffle folds.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    ordered_keys = [
        (MODEL_CONFIGS[model].label, stage)
        for model in sorted(MODEL_CONFIGS)
        for stage in ["float", "qat", "q8"]
        if any(
            row["model"] == MODEL_CONFIGS[model].label and row["stage"] == stage
            for row in summary_rows
        )
    ]
    for model_label, stage in ordered_keys:
        summary = by_key[(model_label, stage)]
        cells = [model_label, STAGE_LABELS[stage]]
        for fold in folds:
            row = fold_lookup.get((model_label, stage, str(fold)))
            cells.append(fmt_pct(row["macro_f1"]) if row else "")
        cells.extend(
            [
                fmt_pct(summary["mean_macro_f1"]),
                fmt_pct(summary["std_macro_f1"]),
                fmt_pct(summary["pooled_macro_f1"]),
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.folds = validate_folds(args.folds)
    if args.out_dir is None:
        args.out_dir = args.final_root / "results" / f"fold_f1_{args.recipe}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    x_raw, x_ai8x_float, x_int, y, pid = load_arrays(args.data_root, args.input_scale_g)

    per_fold_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    subject_rows: list[dict[str, object]] = []
    subject_mean_rows: list[dict[str, object]] = []
    subject_summary_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for model_name in args.models:
        config = MODEL_CONFIGS[model_name]
        for stage in args.stages:
            stage_metrics: list[dict[str, object]] = []
            stage_subject_rows: list[dict[str, object]] = []
            for fold in args.folds:
                metrics, sample_idx, y_true, y_pred = evaluate_stage_fold(
                    config, stage, fold, x_raw, x_ai8x_float, x_int, y, pid, args
                )
                row = {
                    "model": config.label,
                    "model_key": config.name,
                    "stage": stage,
                    "stage_label": STAGE_LABELS[stage],
                    "recipe": args.recipe,
                    "fold": fold,
                    "test_subjects": "|".join(TEST_SUBJECTS[fold]),
                    "n": metrics["n"],
                    "top1": metrics["top1"],
                    "balanced_acc": metrics["balanced_acc"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                    "source": metrics["source"],
                    "confusion": json.dumps(
                        metrics["cm"].tolist(), separators=(",", ":")
                    ),
                }
                for class_idx, class_name in enumerate(CLASSES):
                    row[f"f1_{class_name}"] = float(
                        metrics["per_class_f1"][class_idx]
                    )
                per_fold_rows.append(row)
                stage_metrics.append(metrics)

                sample_subjects = np.asarray([str(pid[int(idx)]) for idx in sample_idx])
                for subject in TEST_SUBJECTS[fold]:
                    subject_mask = sample_subjects == subject
                    if not np.any(subject_mask):
                        continue
                    subject_metrics = metrics_from_predictions(
                        y_true[subject_mask],
                        y_pred[subject_mask],
                    )
                    subject_row = {
                        "model": config.label,
                        "model_key": config.name,
                        "stage": stage,
                        "stage_label": STAGE_LABELS[stage],
                        "recipe": args.recipe,
                        "fold": fold,
                        "subject": subject,
                        "n": subject_metrics["n"],
                        "top1": subject_metrics["top1"],
                        "balanced_acc": subject_metrics["balanced_acc"],
                        "macro_f1": subject_metrics["macro_f1"],
                        "weighted_f1": subject_metrics["weighted_f1"],
                    }
                    for class_idx, class_name in enumerate(CLASSES):
                        subject_row[f"f1_{class_name}"] = float(
                            subject_metrics["per_class_f1"][class_idx]
                        )
                    subject_rows.append(subject_row)
                    stage_subject_rows.append(subject_row)

                if args.write_predictions:
                    for idx, true_idx, pred_idx in zip(sample_idx, y_true, y_pred):
                        prediction_rows.append(
                            {
                                "model": config.label,
                                "stage": stage,
                                "recipe": args.recipe,
                                "fold": fold,
                                "sample_index": int(idx),
                                "subject": str(pid[int(idx)]),
                                "true_idx": int(true_idx),
                                "true_label": CLASSES[int(true_idx)],
                                "pred_idx": int(pred_idx),
                                "pred_label": CLASSES[int(pred_idx)],
                            }
                        )

                print(
                    f"{config.label:6s} {STAGE_LABELS[stage]:15s} "
                    f"{args.recipe:6s} fold{fold}: "
                    f"macro-F1={fmt_pct(metrics['macro_f1'])}% "
                    f"top1={fmt_pct(metrics['top1'])}%"
                )

            summary = summarize(stage_metrics)
            subject_fold_summary = summarize_scalar_rows(
                stage_subject_rows,
                ["top1", "balanced_acc", "macro_f1", "weighted_f1"],
                "subject_fold",
            )

            stage_subject_mean_rows: list[dict[str, object]] = []
            for subject in sorted({str(row["subject"]) for row in stage_subject_rows}):
                rows_for_subject = [
                    row for row in stage_subject_rows if str(row["subject"]) == subject
                ]
                subject_mean_row = {
                    "model": config.label,
                    "model_key": config.name,
                    "stage": stage,
                    "stage_label": STAGE_LABELS[stage],
                    "recipe": args.recipe,
                    "subject": subject,
                    "folds": " ".join(str(row["fold"]) for row in rows_for_subject),
                    "n_folds": len(rows_for_subject),
                }
                for metric in ["top1", "balanced_acc", "macro_f1", "weighted_f1"]:
                    values = np.asarray(
                        [float(row[metric]) for row in rows_for_subject],
                        dtype=np.float64,
                    )
                    subject_mean_row[metric] = float(values.mean())
                    subject_mean_row[f"std_{metric}"] = (
                        float(values.std(ddof=1)) if len(values) > 1 else 0.0
                    )
                subject_mean_rows.append(subject_mean_row)
                stage_subject_mean_rows.append(subject_mean_row)

            unique_subject_summary = summarize_scalar_rows(
                stage_subject_mean_rows,
                ["top1", "balanced_acc", "macro_f1", "weighted_f1"],
                "unique_subject",
            )
            subject_summary_rows.append(
                {
                    "model": config.label,
                    "model_key": config.name,
                    "stage": stage,
                    "stage_label": STAGE_LABELS[stage],
                    "recipe": args.recipe,
                    **subject_fold_summary,
                    **unique_subject_summary,
                }
            )

            summary_row = {
                "model": config.label,
                "model_key": config.name,
                "stage": stage,
                "stage_label": STAGE_LABELS[stage],
                "recipe": args.recipe,
                "folds": " ".join(str(fold) for fold in args.folds),
                **summary,
            }
            summary_rows.append(summary_row)
            print(
                f"{config.label:6s} {STAGE_LABELS[stage]:15s} {args.recipe:6s} "
                f"summary: mean macro-F1={fmt_pct(summary['mean_macro_f1'])} +/- "
                f"{fmt_pct(summary['std_macro_f1'])}% "
                f"(pooled={fmt_pct(summary['pooled_macro_f1'])}%)"
            )
            print(
                f"{config.label:6s} {STAGE_LABELS[stage]:15s} {args.recipe:6s} "
                f"subject-wise: mean macro-F1="
                f"{fmt_pct(unique_subject_summary['unique_subject_mean_macro_f1'])} +/- "
                f"{fmt_pct(unique_subject_summary['unique_subject_std_macro_f1'])}% "
                f"over {unique_subject_summary['unique_subject_n']} subjects"
            )

    per_fold_fields = [
        "model",
        "model_key",
        "stage",
        "stage_label",
        "recipe",
        "fold",
        "test_subjects",
        "n",
        "top1",
        "balanced_acc",
        "macro_f1",
        "weighted_f1",
        *[f"f1_{class_name}" for class_name in CLASSES],
        "source",
        "confusion",
    ]
    summary_fields = [
        "model",
        "model_key",
        "stage",
        "stage_label",
        "recipe",
        "folds",
        "mean_top1",
        "std_top1",
        "mean_balanced_acc",
        "std_balanced_acc",
        "mean_macro_f1",
        "std_macro_f1",
        "mean_weighted_f1",
        "std_weighted_f1",
        "pooled_n",
        "pooled_top1",
        "pooled_balanced_acc",
        "pooled_macro_f1",
        "pooled_weighted_f1",
        "pooled_confusion",
    ]
    subject_fields = [
        "model",
        "model_key",
        "stage",
        "stage_label",
        "recipe",
        "fold",
        "subject",
        "n",
        "top1",
        "balanced_acc",
        "macro_f1",
        "weighted_f1",
        *[f"f1_{class_name}" for class_name in CLASSES],
    ]
    subject_mean_fields = [
        "model",
        "model_key",
        "stage",
        "stage_label",
        "recipe",
        "subject",
        "folds",
        "n_folds",
        "top1",
        "std_top1",
        "balanced_acc",
        "std_balanced_acc",
        "macro_f1",
        "std_macro_f1",
        "weighted_f1",
        "std_weighted_f1",
    ]
    subject_summary_fields = [
        "model",
        "model_key",
        "stage",
        "stage_label",
        "recipe",
        "subject_fold_n",
        "subject_fold_mean_top1",
        "subject_fold_std_top1",
        "subject_fold_mean_balanced_acc",
        "subject_fold_std_balanced_acc",
        "subject_fold_mean_macro_f1",
        "subject_fold_std_macro_f1",
        "subject_fold_mean_weighted_f1",
        "subject_fold_std_weighted_f1",
        "unique_subject_n",
        "unique_subject_mean_top1",
        "unique_subject_std_top1",
        "unique_subject_mean_balanced_acc",
        "unique_subject_std_balanced_acc",
        "unique_subject_mean_macro_f1",
        "unique_subject_std_macro_f1",
        "unique_subject_mean_weighted_f1",
        "unique_subject_std_weighted_f1",
    ]

    per_fold_path = args.out_dir / "wisdm_fold_f1_per_fold.csv"
    summary_path = args.out_dir / "wisdm_fold_f1_summary.csv"
    table_path = args.out_dir / "wisdm_fold_f1_table.md"
    subject_path = args.out_dir / "wisdm_subject_f1_per_subject_fold.csv"
    subject_mean_path = args.out_dir / "wisdm_subject_f1_unique_subject_means.csv"
    subject_summary_path = args.out_dir / "wisdm_subject_f1_summary.csv"
    write_csv(per_fold_path, per_fold_rows, per_fold_fields)
    write_csv(summary_path, summary_rows, summary_fields)
    write_csv(subject_path, subject_rows, subject_fields)
    write_csv(subject_mean_path, subject_mean_rows, subject_mean_fields)
    write_csv(subject_summary_path, subject_summary_rows, subject_summary_fields)
    write_markdown_table(table_path, per_fold_rows, summary_rows, args.folds)

    if args.write_predictions:
        write_csv(
            args.out_dir / "wisdm_fold_f1_predictions.csv",
            prediction_rows,
            [
                "model",
                "stage",
                "recipe",
                "fold",
                "sample_index",
                "subject",
                "true_idx",
                "true_label",
                "pred_idx",
                "pred_label",
            ],
        )

    print(f"\nWrote per-fold metrics: {per_fold_path}")
    print(f"Wrote summary metrics:  {summary_path}")
    print(f"Wrote subject metrics: {subject_path}")
    print(f"Wrote subject means:   {subject_mean_path}")
    print(f"Wrote subject summary: {subject_summary_path}")
    print(f"Wrote markdown table:   {table_path}")


if __name__ == "__main__":
    main()
