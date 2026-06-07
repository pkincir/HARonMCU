#!/usr/bin/env python3
"""Pure PyTorch fine-tuning audit for the final ADL checkpoints.

This script answers one narrow question:

    If we take the original ssl-wearables float32 student checkpoints and apply
    the same supervised fine-tuning recipe used by the ai8x QAT stage, do we
    reproduce the large post-QAT F1 jump without using ai8x quantization?

It intentionally mirrors the deployment pipeline rather than the original KD
training script:

* source init: distill_pelin_adl/student .pt checkpoints
* split: outer LOSO test subject, fixed inner validation subject m1 or f2
* input scale: ai8x q8-grid float values
* objective: hard-label weighted CE only
* optimizer: Adam, lr=1e-4, weight_decay=1e-4
* selection: highest validation Top1 by default, like ai8x train.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset


TRAIN_ROOT = Path(
    os.environ.get("TRAIN_ROOT", Path(__file__).resolve().parents[2])
)
SSL_ROOT = Path(os.environ.get("SSL_ROOT", TRAIN_ROOT.parent / "Training"))
FINAL_ROOT = TRAIN_ROOT / "pipeline" / "adl_models_final"
SRC_CKPT_ROOT = SSL_ROOT / "student" / "checkpoints" / "distill_pelin_adl"

SUBJECTS = ["f1", "f2", "f3", "m1", "m2", "m3", "m4"]
CLASSES = ["climb_stairs", "drink_glass", "getup_bed", "pour_water", "walk"]


@dataclass(frozen=True)
class FoldData:
    fold: int
    test_subject: str
    val_subject: str
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x.astype("f4", copy=False))
        self.y = torch.from_numpy(y.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune distill_pelin_adl checkpoints in pure PyTorch."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["tiny", "small", "resnet"],
        default=["small"],
        help="Student models to fine-tune. Default: small.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=list(range(len(SUBJECTS))),
        help="LOSO folds to run. Default: 0 1 2 3 4 5 6.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=TRAIN_ROOT / "data" / "adl_30hz_clean",
        help="Directory containing X.npy, Y.npy, and pid.npy.",
    )
    parser.add_argument(
        "--src-ckpt-root",
        type=Path,
        default=SRC_CKPT_ROOT,
        help="Directory with distill_pelin_adl float32 student checkpoints.",
    )
    parser.add_argument(
        "--ssl-root",
        type=Path,
        default=SSL_ROOT,
        help="ssl-wearables repository root, used to import student.models.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FINAL_ROOT / "results" / "pytorch_finetune_from_distill",
        help="Output directory for checkpoints, histories, and CSV summaries.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help="Default auto chooses cuda, then mps, then cpu.",
    )
    parser.add_argument(
        "--select-by",
        choices=["val_top1", "val_loss", "val_macro_f1"],
        default="val_top1",
        help="Checkpoint selection policy. val_top1 mirrors ai8x train.py.",
    )
    parser.add_argument(
        "--eval-initial",
        action="store_true",
        help="Only evaluate source checkpoints, then exit without training.",
    )
    parser.add_argument(
        "--no-save-checkpoints",
        action="store_true",
        help="Write metrics/history only, not best model .pt files.",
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_arrays(data_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_raw = np.load(data_root / "X.npy").astype("f4")
    y_raw = np.load(data_root / "Y.npy")
    pid = np.load(data_root / "pid.npy")

    y = np.asarray([CLASSES.index(label) for label in y_raw], dtype=np.int64)

    x = np.transpose(x_raw, (0, 2, 1))
    x = np.clip((x + 1.5) / 3.0, 0.0, 1.0)
    x = np.round((x - 0.5) * 256.0)
    x = np.clip(x, -128.0, 127.0) / 128.0
    return x.astype("f4"), y, pid


def build_fold(pid: np.ndarray, fold: int) -> FoldData:
    if fold < 0 or fold >= len(SUBJECTS):
        raise ValueError(f"Unsupported fold={fold}; expected 0..6")

    test_subject = SUBJECTS[fold]
    train_pool = np.where(pid != test_subject)[0]
    test_indices = np.where(pid == test_subject)[0]

    pool_subjects = set(str(subject) for subject in np.unique(pid[train_pool]))
    val_subject = "m1" if "m1" in pool_subjects else "f2"
    val_indices = train_pool[pid[train_pool] == val_subject]
    train_indices = train_pool[pid[train_pool] != val_subject]

    if len(set(pid[train_indices]).intersection(set(pid[test_indices]))):
        raise RuntimeError(f"Fold {fold} train/test subject leakage")
    if len(set(pid[val_indices]).intersection(set(pid[test_indices]))):
        raise RuntimeError(f"Fold {fold} val/test subject leakage")

    return FoldData(
        fold=fold,
        test_subject=test_subject,
        val_subject=val_subject,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
    )


def class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = float(len(y)) / counts
    return torch.tensor(weights, dtype=torch.float32)


def source_checkpoint_path(model_name: str, fold: int, src_ckpt_root: Path) -> Path:
    subject = SUBJECTS[fold]
    matches = sorted(src_ckpt_root.glob(f"distill_{model_name}_*_fold{fold}_{subject}.pt"))
    if len(matches) != 1:
        details = "\n".join(f"  {path}" for path in matches) or "  <none>"
        raise FileNotFoundError(
            f"Expected one source checkpoint for {model_name} fold{fold} "
            f"({subject}), found {len(matches)}:\n{details}"
        )
    return matches[0]


def import_build_student(ssl_root: Path):
    if str(ssl_root) not in sys.path:
        sys.path.insert(0, str(ssl_root))
    from student.models import build_student  # pylint: disable=import-outside-toplevel

    return build_student


def clean_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint payload is not a state dict: {type(payload)}")
    return {
        str(key)[7:] if str(key).startswith("module.") else str(key): value
        for key, value in payload.items()
    }


def load_source_model(model_name: str, fold: int, args: argparse.Namespace, device: torch.device):
    build_student = import_build_student(args.ssl_root)
    model = build_student(model_name, num_classes=len(CLASSES))
    ckpt = torch.load(
        source_checkpoint_path(model_name, fold, args.src_ckpt_root),
        map_location="cpu",
    )
    model.load_state_dict(clean_state_dict(ckpt), strict=True)
    return model.to(device)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        ArrayDataset(x[indices], y[indices]),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
    )


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    losses: list[float] = []
    y_true_all: list[int] = []
    y_pred_all: list[int] = []

    with torch.no_grad():
        for inputs, target in loader:
            inputs = inputs.to(device=device, dtype=torch.float32)
            target = target.to(device=device, dtype=torch.long)
            logits = model(inputs)
            losses.append(float(criterion(logits, target).item()))
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            y_pred_all.extend(preds.astype(int).tolist())
            y_true_all.extend(target.detach().cpu().numpy().astype(int).tolist())

    y_true = np.asarray(y_true_all, dtype=np.int64)
    y_pred = np.asarray(y_pred_all, dtype=np.int64)
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "top1": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def is_better(candidate: dict[str, float], incumbent: dict[str, float] | None, select_by: str) -> bool:
    if incumbent is None:
        return True
    if select_by == "val_loss":
        return candidate["val_loss"] < incumbent["val_loss"]
    if select_by == "val_macro_f1":
        if candidate["val_macro_f1"] != incumbent["val_macro_f1"]:
            return candidate["val_macro_f1"] > incumbent["val_macro_f1"]
        return candidate["val_top1"] > incumbent["val_top1"]
    if candidate["val_top1"] != incumbent["val_top1"]:
        return candidate["val_top1"] > incumbent["val_top1"]
    return candidate["epoch"] > incumbent["epoch"]


def train_one_fold(
    model_name: str,
    fold_data: FoldData,
    x: np.ndarray,
    y: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, object], list[dict[str, object]], dict[str, torch.Tensor]]:
    model = load_source_model(model_name, fold_data.fold, args, device)

    weights = class_weights(y[fold_data.train_indices], len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    train_loader = make_loader(
        x,
        y,
        fold_data.train_indices,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed + fold_data.fold,
    )
    val_loader = make_loader(
        x,
        y,
        fold_data.val_indices,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    test_loader = make_loader(
        x,
        y,
        fold_data.test_indices,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    history: list[dict[str, object]] = []
    best_metrics: dict[str, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    initial_val = evaluate(model, val_loader, criterion, device)
    initial_test = evaluate(model, test_loader, criterion, device)
    history.append(
        {
            "model": model_name,
            "fold": fold_data.fold,
            "epoch": -1,
            "train_loss": "",
            "val_loss": initial_val["loss"],
            "val_top1": initial_val["top1"],
            "val_balanced_acc": initial_val["balanced_acc"],
            "val_macro_f1": initial_val["macro_f1"],
            "test_loss": initial_test["loss"],
            "test_top1": initial_test["top1"],
            "test_balanced_acc": initial_test["balanced_acc"],
            "test_macro_f1": initial_test["macro_f1"],
        }
    )

    if args.eval_initial:
        best_metrics = history[-1].copy()
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    else:
        for epoch in range(args.epochs):
            model.train()
            train_losses: list[float] = []
            for inputs, target in train_loader:
                inputs = inputs.to(device=device, dtype=torch.float32)
                target = target.to(device=device, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = criterion(logits, target)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))

            val_stats = evaluate(model, val_loader, criterion, device)
            test_stats = evaluate(model, test_loader, criterion, device)
            row: dict[str, object] = {
                "model": model_name,
                "fold": fold_data.fold,
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_stats["loss"],
                "val_top1": val_stats["top1"],
                "val_balanced_acc": val_stats["balanced_acc"],
                "val_macro_f1": val_stats["macro_f1"],
                "test_loss": test_stats["loss"],
                "test_top1": test_stats["top1"],
                "test_balanced_acc": test_stats["balanced_acc"],
                "test_macro_f1": test_stats["macro_f1"],
            }
            history.append(row)

            candidate = {
                "epoch": float(epoch),
                "val_loss": float(row["val_loss"]),
                "val_top1": float(row["val_top1"]),
                "val_macro_f1": float(row["val_macro_f1"]),
            }
            if is_better(candidate, best_metrics, args.select_by):
                best_metrics = candidate
                best_state = deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError(f"No best state selected for {model_name} fold{fold_data.fold}")

    model.load_state_dict(best_state)
    best_test = evaluate(model, test_loader, criterion, device)
    best_val = evaluate(model, val_loader, criterion, device)
    best_epoch = int(best_metrics["epoch"]) if best_metrics is not None else -1

    row = {
        "model": model_name,
        "fold": fold_data.fold,
        "test_subject": fold_data.test_subject,
        "val_subject": fold_data.val_subject,
        "n_train": int(len(fold_data.train_indices)),
        "n_val": int(len(fold_data.val_indices)),
        "n_test": int(len(fold_data.test_indices)),
        "select_by": args.select_by,
        "best_epoch": best_epoch,
        "val_loss": best_val["loss"],
        "val_top1": best_val["top1"],
        "val_balanced_acc": best_val["balanced_acc"],
        "val_macro_f1": best_val["macro_f1"],
        "test_loss": best_test["loss"],
        "test_top1": best_test["top1"],
        "test_balanced_acc": best_test["balanced_acc"],
        "test_macro_f1": best_test["macro_f1"],
        "initial_test_top1": initial_test["top1"],
        "initial_test_macro_f1": initial_test["macro_f1"],
    }
    return row, history, {key: value.detach().cpu() for key, value in best_state.items()}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out_rows: list[dict[str, object]] = []
    for model_name in sorted({str(row["model"]) for row in rows}):
        model_rows = [row for row in rows if row["model"] == model_name]
        f1s = np.asarray([float(row["test_macro_f1"]) for row in model_rows])
        accs = np.asarray([float(row["test_top1"]) for row in model_rows])
        init_f1s = np.asarray([float(row["initial_test_macro_f1"]) for row in model_rows])
        out_rows.append(
            {
                "model": model_name,
                "select_by": model_rows[0]["select_by"],
                "folds": " ".join(str(row["fold"]) for row in model_rows),
                "mean_macro_f1": float(f1s.mean()),
                "std_macro_f1": float(f1s.std()),
                "mean_top1": float(accs.mean()),
                "std_top1": float(accs.std()),
                "initial_mean_macro_f1": float(init_f1s.mean()),
                "initial_std_macro_f1": float(init_f1s.std()),
            }
        )
    return out_rows


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    x, y, pid = load_arrays(args.data_root)
    rows: list[dict[str, object]] = []
    all_history: list[dict[str, object]] = []

    print(f"Device: {device}")
    print(f"Data: {args.data_root}")
    print(f"Output: {args.out_dir}")
    print(f"Selection: {args.select_by}")

    for model_name in args.models:
        for fold in args.folds:
            fold_data = build_fold(pid, fold)
            print(
                f"\n{model_name} fold{fold} test={fold_data.test_subject} "
                f"val={fold_data.val_subject}"
            )
            row, history, best_state = train_one_fold(
                model_name=model_name,
                fold_data=fold_data,
                x=x,
                y=y,
                args=args,
                device=device,
            )
            rows.append(row)
            all_history.extend(history)
            print(
                "  initial F1={initial:.2f}% -> best epoch {epoch} "
                "test F1={f1:.2f}% top1={top1:.2f}%".format(
                    initial=100.0 * float(row["initial_test_macro_f1"]),
                    epoch=row["best_epoch"],
                    f1=100.0 * float(row["test_macro_f1"]),
                    top1=100.0 * float(row["test_top1"]),
                )
            )

            if not args.no_save_checkpoints:
                ckpt_path = (
                    args.out_dir
                    / f"{model_name}_fold{fold}_best_by_{args.select_by}.pt"
                )
                torch.save(best_state, ckpt_path)

    per_fold_path = args.out_dir / f"per_fold_best_by_{args.select_by}.csv"
    history_path = args.out_dir / f"history_best_by_{args.select_by}.csv"
    summary_path = args.out_dir / f"summary_best_by_{args.select_by}.csv"
    args_path = args.out_dir / f"args_best_by_{args.select_by}.json"

    write_csv(per_fold_path, rows)
    write_csv(history_path, all_history)
    summary_rows = summarize(rows)
    write_csv(summary_path, summary_rows)
    write_json(
        args_path,
        {
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "classes": CLASSES,
            "subjects": SUBJECTS,
        },
    )

    print(f"\nWrote: {per_fold_path}")
    print(f"Wrote: {summary_path}")
    for row in summary_rows:
        print(
            "{model}: mean macro-F1={mean:.2f} +/- {std:.2f}% "
            "(initial {initial:.2f} +/- {initial_std:.2f}%)".format(
                model=row["model"],
                mean=100.0 * float(row["mean_macro_f1"]),
                std=100.0 * float(row["std_macro_f1"]),
                initial=100.0 * float(row["initial_mean_macro_f1"]),
                initial_std=100.0 * float(row["initial_std_macro_f1"]),
            )
        )


if __name__ == "__main__":
    main()
