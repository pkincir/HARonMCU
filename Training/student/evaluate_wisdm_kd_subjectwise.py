#!/usr/bin/env python3
"""Evaluate WISDM KD student checkpoints subject-wise.

This script loads the latest matching HARNet10-teacher KD checkpoint set for
each student model, runs a fresh PyTorch inference pass on the WISDM test
subjects recorded in each fold's args JSON, and writes subject-wise macro-F1
reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics
from sklearn import preprocessing


HERE = Path(__file__).resolve().parent
SSL_ROOT = HERE.parent
PROJECT_ROOT = SSL_ROOT.parent
if str(SSL_ROOT) not in sys.path:
    sys.path.insert(0, str(SSL_ROOT))

from student.models import build_student  # noqa: E402


MODEL_LABELS = {"tiny": "Tiny", "small": "Small", "resnet": "ResNet"}
DEFAULT_TEACHER_GLOB = "18-05-2026_17:01:49tmp_fold*.pt"
FOLD_RE = re.compile(r"_fold(?P<fold>\d+)_")
RUN_TS_RE = re.compile(r"_(?P<ts>\d{2}-\d{2}-\d{4}_\d{2}-\d{2}-\d{2})(?:_|$)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load WISDM KD checkpoints and report subject-wise F1."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=SSL_ROOT / "student" / "checkpoints",
        help="Directory containing student checkpoint .pt files and args JSON.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="WISDM data directory. Defaults to the data_root stored in the run args.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SSL_ROOT / "student" / "reports" / "wisdm_kd_subjectwise",
        help="Directory for generated CSV/Markdown outputs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["tiny", "small", "resnet"],
        default=["tiny", "small", "resnet"],
        help="Student models to evaluate.",
    )
    parser.add_argument(
        "--run-reports",
        nargs="+",
        type=Path,
        default=None,
        help=(
            "Optional report CSV paths or stems for exact runs to evaluate. "
            "The matching *_args.json and fold checkpoints are loaded from "
            "--checkpoint-dir. Pass one path per requested model."
        ),
    )
    parser.add_argument(
        "--kd-mode",
        choices=["online", "offline", "any"],
        default="online",
        help="Which KD checkpoint family to select. Default matches the latest runs.",
    )
    parser.add_argument(
        "--teacher-ckpt-glob",
        default=DEFAULT_TEACHER_GLOB,
        help="Teacher checkpoint glob recorded in args JSON; identifies HARNet10 runs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Evaluation device.",
    )
    parser.add_argument(
        "--write-predictions",
        action="store_true",
        help="Write one prediction row per evaluated WISDM window.",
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


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_path(path_value: str | Path, base: Path = SSL_ROOT) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    for prefix in [base, PROJECT_ROOT, Path.cwd()]:
        candidate = prefix / path
        if candidate.exists():
            return candidate
    return base / path


def run_timestamp(payload: dict, path: Path) -> float:
    tag = str(payload.get("run_tag", path.stem))
    match = RUN_TS_RE.search(tag)
    if match:
        try:
            return datetime.strptime(match.group("ts"), "%d-%m-%Y_%H-%M-%S").timestamp()
        except ValueError:
            pass
    return path.stat().st_mtime


def is_matching_run(payload: dict, path: Path, model: str, args: argparse.Namespace) -> bool:
    if "_fold" in path.stem:
        return False
    run_args = payload.get("args", {})
    if run_args.get("model") != model:
        return False
    if "wisdm" not in str(run_args.get("data_root", "")).lower():
        return False
    if args.teacher_ckpt_glob and run_args.get("teacher_ckpt_glob") != args.teacher_ckpt_glob:
        return False

    online_kd = bool(run_args.get("online_kd", False))
    if args.kd_mode == "online" and not online_kd:
        return False
    if args.kd_mode == "offline" and online_kd:
        return False

    prefix = "distillonline_" if online_kd else "distill_"
    return str(payload.get("run_tag", path.stem)).startswith(prefix)


def discover_run(model: str, args: argparse.Namespace) -> tuple[Path, dict]:
    candidates: list[tuple[float, Path, dict]] = []
    for path in args.checkpoint_dir.glob(f"*{model}*wisdm*_args.json"):
        payload = load_json(path)
        if is_matching_run(payload, path, model, args):
            candidates.append((run_timestamp(payload, path), path, payload))

    if not candidates:
        raise FileNotFoundError(
            f"No matching WISDM KD run args found for model={model} in "
            f"{args.checkpoint_dir}"
        )

    candidates.sort(key=lambda item: item[0])
    _, path, payload = candidates[-1]
    return path, payload


def run_tag_from_report(path: Path) -> str:
    name = path.name
    if name.endswith(".csv"):
        name = name[:-4]
    return name


def discover_explicit_runs(args: argparse.Namespace) -> dict[str, tuple[Path, dict]]:
    if not args.run_reports:
        return {}

    runs: dict[str, tuple[Path, dict]] = {}
    for report_path in args.run_reports:
        run_tag = run_tag_from_report(report_path)
        args_path = args.checkpoint_dir / f"{run_tag}_args.json"
        if not args_path.exists():
            raise FileNotFoundError(
                f"Could not find args JSON for {report_path}: {args_path}"
            )
        payload = load_json(args_path)
        model = payload.get("args", {}).get("model")
        if model not in MODEL_LABELS:
            raise ValueError(f"Could not determine model from {args_path}")
        if model in runs:
            raise ValueError(f"Multiple explicit runs were provided for model={model}")
        runs[model] = (args_path, payload)

    missing = [model for model in args.models if model not in runs]
    if missing:
        raise ValueError(
            "--run-reports was provided, but no explicit run was given for "
            f"models: {missing}"
        )
    return runs


def fold_index(path: Path) -> int:
    match = FOLD_RE.search(path.name)
    if not match:
        raise ValueError(f"Could not parse fold index from checkpoint: {path}")
    return int(match.group("fold"))


def discover_fold_checkpoints(run_payload: dict, checkpoint_dir: Path) -> list[tuple[int, Path, Path, dict]]:
    run_tag = run_payload["run_tag"]
    paths = sorted(checkpoint_dir.glob(f"{run_tag}_fold*_*.pt"), key=fold_index)
    if not paths:
        raise FileNotFoundError(f"No fold checkpoints found for run_tag={run_tag}")

    folds = []
    for ckpt_path in paths:
        fold = fold_index(ckpt_path)
        fold_args_path = ckpt_path.with_name(f"{ckpt_path.stem}_args.json")
        if not fold_args_path.exists():
            raise FileNotFoundError(f"Missing fold args JSON: {fold_args_path}")
        folds.append((fold, ckpt_path, fold_args_path, load_json(fold_args_path)))
    return folds


def preprocess_input(X: np.ndarray, input_scale: str) -> np.ndarray:
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    if input_scale == "raw":
        return X
    if input_scale == "ai8x":
        X = (X + 1.5) / 3.0
        X = np.clip(X, 0.0, 1.0)
        X = np.round((X - 0.5) * 256.0)
        X = np.clip(X, -128.0, 127.0) / 128.0
        return X.astype("f4")
    raise ValueError(f"Unsupported input scale: {input_scale}")


def load_wisdm(data_root: Path, input_scale: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    X_raw = np.load(data_root / "X.npy")
    y_raw = np.load(data_root / "Y.npy")
    pid = np.load(data_root / "pid.npy")

    encoder = preprocessing.LabelEncoder()
    y = encoder.fit_transform(y_raw).astype(np.int64)
    classes = [str(label) for label in encoder.classes_]
    return preprocess_input(X_raw, input_scale), y, pid.astype(str), classes


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload in {path}: {type(payload)}")
    return {
        str(key).removeprefix("module."): value
        for key, value in payload.items()
        if torch.is_tensor(value)
    }


def load_model(model_name: str, ckpt_path: Path, num_classes: int, device: torch.device) -> torch.nn.Module:
    model = build_student(model_name, num_classes=num_classes).to(device)
    missing, unexpected = model.load_state_dict(checkpoint_state(ckpt_path), strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Could not load {ckpt_path}: missing={missing}, unexpected={unexpected}"
        )
    model.eval()
    return model


def predict(model: torch.nn.Module, X: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size]).to(device, dtype=torch.float)
            logits = model(batch)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64)


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, object]:
    labels = list(range(len(classes)))
    row: dict[str, object] = {
        "n": int(len(y_true)),
        "top1_acc": float(metrics.accuracy_score(y_true, y_pred)),
        "balanced_acc": float(metrics.balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(metrics.precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_recall": float(metrics.recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_f1": float(metrics.f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_f1_all_classes": float(metrics.f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "kappa": float(metrics.cohen_kappa_score(y_true, y_pred)),
    }
    per_class = metrics.f1_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    for idx, class_name in enumerate(classes):
        row[f"f1_{class_name}"] = float(per_class[idx])
    row["confusion"] = json.dumps(
        metrics.confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        separators=(",", ":"),
    )
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary_rows: list[dict[str, object]]) -> None:
    lines = [
        "# WISDM KD Subject-Wise F1",
        "",
        "Loaded PyTorch student checkpoints and evaluated WISDM held-out subjects.",
        "",
        "| Model | Run | Fold-subject mean F1 | Fold-subject std | Subject mean F1 | Subject std | Pooled F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["run_tag"]),
                    f"{float(row['mean_fold_subject_macro_f1']):.3f}",
                    f"{float(row['std_fold_subject_macro_f1']):.3f}",
                    f"{float(row['mean_subject_macro_f1']):.3f}",
                    f"{float(row['std_subject_macro_f1']):.3f}",
                    f"{float(row['pooled_macro_f1']):.3f}",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    explicit_runs = discover_explicit_runs(args)
    run_infos = {}
    input_scales = set()
    data_roots = set()
    for model_name in args.models:
        if explicit_runs:
            run_args_path, payload = explicit_runs[model_name]
        else:
            run_args_path, payload = discover_run(model_name, args)
        run_infos[model_name] = (run_args_path, payload)
        run_args = payload.get("args", {})
        input_scales.add(run_args.get("student_input_scale") or run_args.get("input_scale") or "raw")
        data_roots.add(str(args.data_root or resolve_path(run_args.get("data_root", ""))))

    if len(input_scales) != 1:
        raise ValueError(f"Selected runs use multiple student input scales: {sorted(input_scales)}")
    if len(data_roots) != 1:
        raise ValueError(f"Selected runs use multiple data roots: {sorted(data_roots)}")

    input_scale = next(iter(input_scales))
    data_root = Path(next(iter(data_roots)))
    X, y, pid, classes = load_wisdm(data_root, input_scale)

    fold_subject_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    subject_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    print(f"Device: {device}")
    print(f"Data: {data_root} X={X.shape} classes={len(classes)}")
    print(f"Input scale: {input_scale}")

    for model_name in args.models:
        run_args_path, payload = run_infos[model_name]
        run_tag = payload["run_tag"]
        folds = discover_fold_checkpoints(payload, args.checkpoint_dir)
        pooled_true: list[int] = []
        pooled_pred: list[int] = []
        by_subject_true: dict[str, list[int]] = {}
        by_subject_pred: dict[str, list[int]] = {}
        by_subject_folds: dict[str, list[int]] = {}

        print(f"\n{MODEL_LABELS[model_name]}: {run_tag}")
        print(f"  run args: {run_args_path}")

        for fold, ckpt_path, fold_args_path, fold_payload in folds:
            test_subjects = [str(subject) for subject in fold_payload.get("test_subjects", [])]
            if not test_subjects:
                raise ValueError(f"Missing test_subjects in {fold_args_path}")
            test_mask = np.isin(pid, test_subjects)
            if not np.any(test_mask):
                raise ValueError(
                    f"No WISDM rows matched fold {fold} subjects: {test_subjects}"
                )

            model = load_model(model_name, ckpt_path, len(classes), device)
            fold_idx = np.where(test_mask)[0]
            fold_true = y[fold_idx]
            fold_pred = predict(model, X[fold_idx], args.batch_size, device)

            pooled_true.extend(fold_true.tolist())
            pooled_pred.extend(fold_pred.tolist())
            fold_row = {
                "model": MODEL_LABELS[model_name],
                "model_key": model_name,
                "run_tag": run_tag,
                "fold": fold,
                "test_subjects": "|".join(test_subjects),
                "checkpoint": str(ckpt_path),
                **metric_row(fold_true, fold_pred, classes),
            }
            fold_rows.append(fold_row)
            print(
                f"  fold{fold}: group macro-F1={fold_row['macro_f1']:.4f}, "
                f"subjects={len(test_subjects)}"
            )

            fold_pid = pid[fold_idx]
            for subject in sorted(np.unique(fold_pid), key=lambda value: int(value)):
                subject_mask = fold_pid == subject
                subject_true = fold_true[subject_mask]
                subject_pred = fold_pred[subject_mask]
                by_subject_true.setdefault(subject, []).extend(subject_true.tolist())
                by_subject_pred.setdefault(subject, []).extend(subject_pred.tolist())
                by_subject_folds.setdefault(subject, []).append(fold)

                subject_row = {
                    "model": MODEL_LABELS[model_name],
                    "model_key": model_name,
                    "run_tag": run_tag,
                    "fold": fold,
                    "subject": subject,
                    "checkpoint": str(ckpt_path),
                    **metric_row(subject_true, subject_pred, classes),
                }
                fold_subject_rows.append(subject_row)

                if args.write_predictions:
                    for sample_index, true_idx, pred_idx in zip(
                        fold_idx[subject_mask], subject_true, subject_pred
                    ):
                        prediction_rows.append(
                            {
                                "model": MODEL_LABELS[model_name],
                                "model_key": model_name,
                                "run_tag": run_tag,
                                "fold": fold,
                                "subject": subject,
                                "sample_index": int(sample_index),
                                "y_true": int(true_idx),
                                "y_true_label": classes[int(true_idx)],
                                "y_pred": int(pred_idx),
                                "y_pred_label": classes[int(pred_idx)],
                                "correct": int(true_idx == pred_idx),
                            }
                        )

        for subject in sorted(by_subject_true, key=lambda value: int(value)):
            subject_true = np.asarray(by_subject_true[subject], dtype=np.int64)
            subject_pred = np.asarray(by_subject_pred[subject], dtype=np.int64)
            folds_for_subject = sorted(by_subject_folds[subject])
            subject_rows.append(
                {
                    "model": MODEL_LABELS[model_name],
                    "model_key": model_name,
                    "run_tag": run_tag,
                    "subject": subject,
                    "folds": "|".join(str(fold) for fold in folds_for_subject),
                    "test_appearances": len(folds_for_subject),
                    **metric_row(subject_true, subject_pred, classes),
                }
            )

        fold_subject_f1 = np.asarray(
            [
                float(row["macro_f1"])
                for row in fold_subject_rows
                if row["model_key"] == model_name
            ],
            dtype=np.float64,
        )
        subject_f1 = np.asarray(
            [
                float(row["macro_f1"])
                for row in subject_rows
                if row["model_key"] == model_name
            ],
            dtype=np.float64,
        )
        pooled_true_np = np.asarray(pooled_true, dtype=np.int64)
        pooled_pred_np = np.asarray(pooled_pred, dtype=np.int64)
        summary = {
            "model": MODEL_LABELS[model_name],
            "model_key": model_name,
            "run_tag": run_tag,
            "run_args": str(run_args_path),
            "num_folds": len(folds),
            "num_fold_subject_rows": int(len(fold_subject_f1)),
            "num_unique_subjects_tested": int(len(subject_f1)),
            "mean_fold_subject_macro_f1": float(fold_subject_f1.mean()),
            "std_fold_subject_macro_f1": float(fold_subject_f1.std(ddof=1)),
            "mean_subject_macro_f1": float(subject_f1.mean()),
            "std_subject_macro_f1": float(subject_f1.std(ddof=1)),
            "pooled_macro_f1": float(metrics.f1_score(
                pooled_true_np, pooled_pred_np, average="macro", zero_division=0
            )),
            "pooled_top1_acc": float(metrics.accuracy_score(pooled_true_np, pooled_pred_np)),
            "pooled_balanced_acc": float(metrics.balanced_accuracy_score(pooled_true_np, pooled_pred_np)),
        }
        summary_rows.append(summary)
        print(
            f"  subject mean macro-F1={summary['mean_subject_macro_f1']:.4f} +/- "
            f"{summary['std_subject_macro_f1']:.4f}; pooled={summary['pooled_macro_f1']:.4f}"
        )

    write_csv(args.out_dir / "wisdm_kd_subjectwise_by_fold_subject.csv", fold_subject_rows)
    write_csv(args.out_dir / "wisdm_kd_subjectwise_by_subject.csv", subject_rows)
    write_csv(args.out_dir / "wisdm_kd_subjectwise_by_fold.csv", fold_rows)
    write_csv(args.out_dir / "wisdm_kd_subjectwise_model_summary.csv", summary_rows)
    write_markdown(args.out_dir / "wisdm_kd_subjectwise.md", summary_rows)
    if args.write_predictions:
        write_csv(args.out_dir / "wisdm_kd_subjectwise_predictions.csv", prediction_rows)

    print(f"\nWrote reports to: {args.out_dir}")


if __name__ == "__main__":
    main()
