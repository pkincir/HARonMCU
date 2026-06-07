"""
Evaluate new teacher checkpoints with the paper-style WISDM subject-wise F1.

This script reconstructs the same subject-wise GroupShuffleSplit protocol used
by downstream_task_evaluation.py for WISDM:

    GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)

For each fold, it loads the corresponding checkpoint, predicts the held-out
test windows, computes macro-F1 separately for each held-out subject, and then
reports mean +/- std over all held-out subjects across completed folds.

Example from ssl-wearables/:

    python -m student.evaluate_teacher_subjectwise \
      --model isplinception \
      --data-root ../dataset/downstream/wisdm_30hz_clean \
      --ckpt-pattern '04-06-2026_10:32:12tmp_fold{fold}.pt' \
      --ckpt-pattern '04-06-2026_16:30:21tmp_fold{fold}.pt' \
      --output reports/ispl_ssl_cap24_ft_all_pat15_subjectwise.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys

import numpy as np
import torch
from sklearn import metrics
from sklearn import preprocessing
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sslearning.data.data_loader import NormalDataset
from student.teachers import TEACHER_REGISTRY, build_teacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(TEACHER_REGISTRY), required=True)
    parser.add_argument(
        "--data-root",
        required=True,
        help="Directory containing X.npy, Y.npy, and pid.npy.",
    )
    parser.add_argument(
        "--ckpt-pattern",
        action="append",
        required=True,
        help=(
            "Checkpoint pattern containing '{fold}', e.g. "
            "'04-06-2026_10:32:12tmp_fold{fold}.pt'. Can be repeated "
            "to combine resumed runs."
        ),
    )
    parser.add_argument("--output", default="")
    parser.add_argument("--predictions-output", default="")
    parser.add_argument("--num-splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--channel-axis",
        choices=["auto", "first", "last"],
        default="auto",
        help="Axis layout of X.npy before conversion to (N, 3, T).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Use cpu if evaluating while another MPS job is training.",
    )
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if any fold checkpoint is missing.",
    )
    return parser.parse_args()


def select_device(spec: str) -> str:
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalize_x_layout(X: np.ndarray, channel_axis: str) -> np.ndarray:
    X = X.astype("f4")
    if X.ndim != 3:
        raise ValueError(f"Expected X with 3 dimensions, got {X.shape}")

    if channel_axis == "first":
        return X
    if channel_axis == "last":
        return np.transpose(X, (0, 2, 1))

    if X.shape[1] == 3 and X.shape[2] != 3:
        return X
    if X.shape[2] == 3 and X.shape[1] != 3:
        return np.transpose(X, (0, 2, 1))
    raise ValueError(
        f"Could not infer channel axis for X shape {X.shape}; pass "
        "--channel-axis first or last."
    )


def resolve_ckpt(patterns: list[str], fold: int) -> str | None:
    for pattern in patterns:
        path = pattern.format(fold=fold)
        if os.path.exists(path):
            return path
    return None


def load_checkpoint_into(model: torch.nn.Module, ckpt_path: str, device: str) -> None:
    loaded = torch.load(ckpt_path, map_location=device)
    if isinstance(loaded, dict) and "state_dict" in loaded:
        state_dict = loaded["state_dict"]
    elif isinstance(loaded, dict) and "model_state_dict" in loaded:
        state_dict = loaded["model_state_dict"]
    elif isinstance(loaded, dict) and "mtl_state_dict" in loaded:
        raise ValueError(
            f"{ckpt_path} looks like an SSL pretraining checkpoint. "
            "Pass the downstream fine-tuned fold checkpoint instead."
        )
    elif isinstance(loaded, dict):
        state_dict = loaded
    else:
        raise TypeError(f"Unsupported checkpoint format: {type(loaded)}")

    if state_dict and next(iter(state_dict)).startswith("module."):
        state_dict = {
            key.partition("module.")[2]: value
            for key, value in state_dict.items()
        }
    model.load_state_dict(state_dict)


def predict(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true, y_pred, pids = [], [], []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch, pid_batch in loader:
            X_batch = X_batch.to(device, dtype=torch.float)
            logits = model(X_batch)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_true.extend(y_batch.numpy().tolist())
            y_pred.extend(preds.tolist())
            pids.extend([str(pid) for pid in pid_batch])
    return np.asarray(y_true), np.asarray(y_pred), np.asarray(pids)


def write_csv(path: str, rows: list[dict]) -> None:
    if not path or not rows:
        return
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    data_root = pathlib.Path(args.data_root)

    X = normalize_x_layout(np.load(data_root / "X.npy"), args.channel_axis)
    Y_raw = np.load(data_root / "Y.npy")
    P = np.load(data_root / "pid.npy")

    label_encoder = preprocessing.LabelEncoder()
    Y = label_encoder.fit_transform(Y_raw).astype(np.int64)
    classes = [str(item) for item in label_encoder.classes_]
    num_classes = int(Y.max() + 1)

    folds = list(
        GroupShuffleSplit(
            n_splits=args.num_splits,
            test_size=args.test_size,
            random_state=args.seed,
        ).split(X, Y, groups=P)
    )

    subject_rows = []
    prediction_rows = []
    fold_rows = []

    print(f"Device: {device}")
    print(f"X shape: {X.shape}, classes: {classes}")

    for fold_idx, (_, test_idx) in enumerate(folds):
        ckpt_path = resolve_ckpt(args.ckpt_pattern, fold_idx)
        if ckpt_path is None:
            msg = f"Missing checkpoint for fold {fold_idx}"
            if args.strict:
                raise FileNotFoundError(msg)
            print(f"{msg}; skipping")
            continue

        model = build_teacher(
            args.model,
            num_classes=num_classes,
            input_len=X.shape[2],
        ).to(device)
        load_checkpoint_into(model, ckpt_path, device)

        test_dataset = NormalDataset(
            X[test_idx],
            Y[test_idx],
            pid=P[test_idx],
            name="test",
            isLabel=True,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        y_true, y_pred, pid_test = predict(model, test_loader, device)

        fold_f1 = metrics.f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
        fold_rows.append({
            "fold": fold_idx,
            "checkpoint": ckpt_path,
            "n_test": int(len(y_true)),
            "n_subjects": int(len(np.unique(pid_test))),
            "fold_macro_f1": fold_f1,
        })

        for pid in sorted(np.unique(pid_test), key=str):
            mask = pid_test == pid
            precision = metrics.precision_score(
                y_true[mask], y_pred[mask], average="macro", zero_division=0
            )
            recall = metrics.recall_score(
                y_true[mask], y_pred[mask], average="macro", zero_division=0
            )
            f1 = metrics.f1_score(
                y_true[mask], y_pred[mask], average="macro", zero_division=0
            )
            kappa = metrics.cohen_kappa_score(y_true[mask], y_pred[mask])
            subject_rows.append({
                "fold": fold_idx,
                "pid": pid,
                "n": int(mask.sum()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "kappa": kappa,
                "checkpoint": ckpt_path,
            })

        for local_idx, (true, pred, pid) in enumerate(zip(y_true, y_pred, pid_test)):
            prediction_rows.append({
                "fold": fold_idx,
                "local_index": local_idx,
                "pid": pid,
                "y_true": int(true),
                "y_true_label": classes[int(true)],
                "y_pred": int(pred),
                "y_pred_label": classes[int(pred)],
                "correct": int(true == pred),
            })

        subject_f1s = [
            row["f1"] for row in subject_rows if row["fold"] == fold_idx
        ]
        print(
            f"fold {fold_idx}: fold_macro_f1={fold_f1:.4f}, "
            f"subjectwise_mean_f1={np.mean(subject_f1s):.4f}, "
            f"subjects={len(subject_f1s)}, ckpt={ckpt_path}"
        )

    if not subject_rows:
        raise RuntimeError("No folds were evaluated")

    f1s = np.asarray([row["f1"] for row in subject_rows], dtype=float)
    fold_f1s = np.asarray([row["fold_macro_f1"] for row in fold_rows], dtype=float)

    print()
    print(
        "Table-3-style subject-wise macro-F1: "
        f"{f1s.mean():.4f} +/- {f1s.std():.4f} "
        f"(n_subject_evals={len(f1s)})"
    )
    print(
        "Fold-level macro-F1: "
        f"{fold_f1s.mean():.4f} +/- {fold_f1s.std():.4f} "
        f"(n_folds={len(fold_f1s)})"
    )

    write_csv(args.output, subject_rows)
    if args.predictions_output:
        write_csv(args.predictions_output, prediction_rows)

    if args.output:
        summary_path = str(pathlib.Path(args.output).with_suffix(".summary.json"))
        pathlib.Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "model": args.model,
                    "data_root": str(data_root),
                    "ckpt_pattern": args.ckpt_pattern,
                    "num_splits": args.num_splits,
                    "test_size": args.test_size,
                    "seed": args.seed,
                    "n_subject_evals": int(len(f1s)),
                    "subjectwise_macro_f1_mean": float(f1s.mean()),
                    "subjectwise_macro_f1_std": float(f1s.std()),
                    "fold_macro_f1_mean": float(fold_f1s.mean()),
                    "fold_macro_f1_std": float(fold_f1s.std()),
                    "folds": fold_rows,
                },
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")


if __name__ == "__main__":
    main()
