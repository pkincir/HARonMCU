#!/usr/bin/env python3
"""Evaluate ported ADL KD checkpoints with the plain PyTorch student models.

The checkpoints in ``pipeline/adl_models_final/pretrained`` were ported from
``student.models`` checkpoints into an ai8x-style state dict. This script maps
those tensors back into the original PyTorch student architectures, then runs a
fresh LOSO test pass on ADL and writes subject-wise macro-F1 reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics
from sklearn import preprocessing


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SUBMISSION_ROOT = REPO_ROOT.parent
AI8X_TRAINING_ROOT = Path(
    os.environ.get(
        "AI8X_TRAINING_ROOT",
        SUBMISSION_ROOT / "MAX78000" / "ai8x-training",
    )
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from student.models import build_student  # noqa: E402


SUBJECTS = ["f1", "f2", "f3", "m1", "m2", "m3", "m4"]
MODEL_LABELS = {"tiny": "Tiny", "small": "Small", "resnet": "ResNet"}
CKPT_RE = re.compile(r"har_adl_final_(?P<model>tiny|small|resnet)_kd_fold(?P<fold>\d+)\.pth\.tar$")


CONV_MAPS = {
    "tiny": {
        "conv1": ("features.0.0", "features.0.1"),
        "conv2": ("features.2.0", "features.2.1"),
        "conv3": ("features.4.0", "features.4.1"),
        "conv4": ("features.6.0", "features.6.1"),
    },
    "small": {
        "conv1": ("features.0.0", "features.0.1"),
        "conv2": ("features.1.0", "features.1.1"),
        "conv3": ("features.3.0", "features.3.1"),
        "conv4": ("features.4.0", "features.4.1"),
        "conv5": ("features.6.0", "features.6.1"),
        "conv6": ("features.7.0", "features.7.1"),
        "conv7": ("features.9.0", "features.9.1"),
    },
    "resnet": {
        "stem": ("features.0.0", "features.0.1"),
        "res1.conv1": ("features.1.conv1", "features.1.bn1"),
        "res1.conv2": ("features.1.conv2", "features.1.bn2"),
        "conv2": ("features.3.0", "features.3.1"),
        "res2.conv1": ("features.4.conv1", "features.4.bn1"),
        "res2.conv2": ("features.4.conv2", "features.4.bn2"),
        "res3.conv1": ("features.6.conv1", "features.6.bn1"),
        "res3.conv2": ("features.6.conv2", "features.6.bn2"),
        "conv4": ("features.8.0", "features.8.1"),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ADL KD checkpoints subject-wise using plain PyTorch."
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=AI8X_TRAINING_ROOT / "pipeline" / "adl_models_final" / "pretrained",
        help="Directory containing har_adl_final_<model>_kd_fold*.pth.tar.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data" / "adl_30hz_clean",
        help="Directory containing ADL X.npy, Y.npy, pid.npy.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "adl_kd_pretrained_subjectwise",
        help="Directory for CSV/Markdown outputs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["tiny", "small", "resnet"],
        default=["tiny", "small", "resnet"],
        help="Models to evaluate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda", "auto"],
        default="auto",
        help="Evaluation device.",
    )
    parser.add_argument(
        "--write-predictions",
        action="store_true",
        help="Write one prediction row per ADL sample.",
    )
    return parser.parse_args()


def select_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_adl_ai8x(X: np.ndarray) -> np.ndarray:
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    X = (X + 1.5) / 3.0
    X = np.clip(X, 0.0, 1.0)
    X = np.round((X - 0.5) * 256.0)
    X = np.clip(X, -128.0, 127.0) / 128.0
    return X.astype("f4")


def load_adl(data_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    X_raw = np.load(data_root / "X.npy")
    y_raw = np.load(data_root / "Y.npy")
    pid = np.load(data_root / "pid.npy")

    encoder = preprocessing.LabelEncoder()
    y = encoder.fit_transform(y_raw).astype(np.int64)
    classes = [str(label) for label in encoder.classes_]
    return preprocess_adl_ai8x(X_raw), y, pid, classes


def checkpoint_path(ckpt_dir: Path, model: str, fold: int) -> Path:
    path = ckpt_dir / f"har_adl_final_{model}_kd_fold{fold}.pth.tar"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload in {path}: {type(payload)}")
    return {str(key): value for key, value in payload.items()}


def add_conv_bn(
    out: dict[str, torch.Tensor],
    state: dict[str, torch.Tensor],
    source: str,
    conv_target: str,
    bn_target: str,
) -> None:
    out[f"{conv_target}.weight"] = state[f"{source}.op.weight"]
    bias = state.get(f"{source}.op.bias")
    if bias is not None and float(bias.abs().max()) > 1e-7:
        raise ValueError(
            f"{source}.op.bias is non-zero, but the plain PyTorch conv has no bias"
        )

    for name in ["weight", "bias", "running_mean", "running_var", "num_batches_tracked"]:
        out[f"{bn_target}.{name}"] = state[f"{source}.bn.{name}"]


def remap_state_dict(model_name: str, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    mapped: dict[str, torch.Tensor] = {}
    for source, (conv_target, bn_target) in CONV_MAPS[model_name].items():
        add_conv_bn(mapped, state, source, conv_target, bn_target)

    mapped["classifier.weight"] = state["fc.op.weight"]
    mapped["classifier.bias"] = state["fc.op.bias"]
    return mapped


def load_plain_model(
    model_name: str,
    ckpt_path_value: Path,
    num_classes: int,
    device: torch.device,
) -> torch.nn.Module:
    model = build_student(model_name, num_classes=num_classes).to(device)
    mapped = remap_state_dict(model_name, checkpoint_state(ckpt_path_value))
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"State mapping issue for {ckpt_path_value}: "
            f"missing={missing}, unexpected={unexpected}"
        )
    model.eval()
    return model


def predict(model: torch.nn.Module, X: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start : start + batch_size]).to(device, dtype=torch.float)
            logits = model(batch)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64)


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, object]:
    row: dict[str, object] = {
        "n": int(len(y_true)),
        "top1_acc": float(metrics.accuracy_score(y_true, y_pred)),
        "balanced_acc": float(metrics.balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(metrics.f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    per_class = metrics.f1_score(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        average=None,
        zero_division=0,
    )
    for idx, name in enumerate(classes):
        row[f"f1_{name}"] = float(per_class[idx])
    row["confusion"] = json.dumps(
        metrics.confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist(),
        separators=(",", ":"),
    )
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_table(path: Path, rows: list[dict[str, object]], summaries: list[dict[str, object]]) -> None:
    by_subject = {(row["model_key"], row["subject"]): row for row in rows}
    by_model = {row["model_key"]: row for row in summaries}
    lines = [
        "# ADL KD Pretrained Subject-Wise Macro-F1",
        "",
        "Evaluated by loading the checkpoint tensors into the plain PyTorch student models.",
        "",
        "| Model | " + " | ".join(SUBJECTS) + " | Mean | Std | Pooled |",
        "| " + " | ".join(["---"] * (len(SUBJECTS) + 4)) + " |",
    ]
    for model_key in ["tiny", "small", "resnet"]:
        if model_key not in by_model:
            continue
        cells = [MODEL_LABELS[model_key]]
        for subject in SUBJECTS:
            row = by_subject.get((model_key, subject))
            cells.append(f"{float(row['macro_f1']):.3f}" if row else "")
        summary = by_model[model_key]
        cells.extend(
            [
                f"{float(summary['mean_macro_f1']):.3f}",
                f"{float(summary['std_macro_f1']):.3f}",
                f"{float(summary['pooled_macro_f1']):.3f}",
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    X, y, pid, classes = load_adl(args.data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    print(f"Device: {device}")
    print(f"Data: {args.data_root} X={X.shape} classes={classes}")
    print(f"Checkpoints: {args.ckpt_dir}")

    for model_name in args.models:
        model_rows: list[dict[str, object]] = []
        pooled_true: list[int] = []
        pooled_pred: list[int] = []
        for fold, subject in enumerate(SUBJECTS):
            path = checkpoint_path(args.ckpt_dir, model_name, fold)
            model = load_plain_model(model_name, path, len(classes), device)

            idx = np.where(pid == subject)[0]
            y_true = y[idx]
            y_pred = predict(model, X[idx], args.batch_size, device)
            pooled_true.extend(y_true.tolist())
            pooled_pred.extend(y_pred.tolist())

            row = {
                "model": MODEL_LABELS[model_name],
                "model_key": model_name,
                "fold": fold,
                "subject": subject,
                "checkpoint": str(path),
                **metric_row(y_true, y_pred, classes),
            }
            rows.append(row)
            model_rows.append(row)

            if args.write_predictions:
                for sample_idx, true_idx, pred_idx in zip(idx, y_true, y_pred):
                    prediction_rows.append(
                        {
                            "model": MODEL_LABELS[model_name],
                            "model_key": model_name,
                            "fold": fold,
                            "subject": subject,
                            "sample_index": int(sample_idx),
                            "true_idx": int(true_idx),
                            "true_label": classes[int(true_idx)],
                            "pred_idx": int(pred_idx),
                            "pred_label": classes[int(pred_idx)],
                        }
                    )

            print(
                f"{MODEL_LABELS[model_name]:6s} fold{fold} {subject}: "
                f"macro-F1={row['macro_f1']:.4f} top1={row['top1_acc']:.4f}"
            )

        f1s = np.asarray([float(row["macro_f1"]) for row in model_rows])
        pooled_true_np = np.asarray(pooled_true, dtype=np.int64)
        pooled_pred_np = np.asarray(pooled_pred, dtype=np.int64)
        summary = {
            "model": MODEL_LABELS[model_name],
            "model_key": model_name,
            "folds": "0 1 2 3 4 5 6",
            "mean_macro_f1": float(f1s.mean()),
            "std_macro_f1": float(f1s.std(ddof=1)),
            "pooled_macro_f1": float(
                metrics.f1_score(pooled_true_np, pooled_pred_np, average="macro", zero_division=0)
            ),
            "pooled_top1_acc": float(metrics.accuracy_score(pooled_true_np, pooled_pred_np)),
            "pooled_balanced_acc": float(
                metrics.balanced_accuracy_score(pooled_true_np, pooled_pred_np)
            ),
        }
        summaries.append(summary)
        print(
            f"{MODEL_LABELS[model_name]:6s} summary: "
            f"mean macro-F1={summary['mean_macro_f1']:.4f} +/- "
            f"{summary['std_macro_f1']:.4f}, pooled={summary['pooled_macro_f1']:.4f}"
        )

    per_subject_path = args.out_dir / "adl_kd_pretrained_subjectwise.csv"
    summary_path = args.out_dir / "adl_kd_pretrained_summary.csv"
    table_path = args.out_dir / "adl_kd_pretrained_subjectwise.md"
    write_csv(per_subject_path, rows)
    write_csv(summary_path, summaries)
    write_table(table_path, rows, summaries)
    if args.write_predictions:
        write_csv(args.out_dir / "adl_kd_pretrained_predictions.csv", prediction_rows)

    print(f"\nWrote subject metrics: {per_subject_path}")
    print(f"Wrote summary metrics: {summary_path}")
    print(f"Wrote markdown table:  {table_path}")


if __name__ == "__main__":
    main()
