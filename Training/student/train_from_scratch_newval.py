"""
Train a student network from scratch on ADL/OPPO (no SSL pretraining, no distillation).

Establishes the lower-bound baseline that distillation must beat. Uses the
same LOSO protocol and class-weighted CE loss as the teacher pipeline so the
F1 numbers are directly comparable to the teacher's report.

Usage (from ssl-wearables/):
    python -m student.train_from_scratch --model small
    python -m student.train_from_scratch --model tiny --patience 5
    python -m student.train_from_scratch --model tiny \
        --data-root ../dataset/downstream/oppo_33hz_w10_o5 \
        --dataset-name oppo --input-scale ai8x --no-augmentation

Outputs:
    student/checkpoints/from_scratch_<model>_<input_scale>_<ts>_fold{0..6}.pt
    student/checkpoints/from_scratch_<model>_<input_scale>_<ts>_fold{0..6}_history.csv
    student/checkpoints/from_scratch_<model>_<input_scale>_<ts>_args.json
    student/checkpoints/from_scratch_<model>_<input_scale>_<ts>_fold{0..6}_args.json
        per-epoch columns: epoch, train_loss, val_loss, val_acc
    reports/from_scratch_<model>_<input_scale>_<ts>.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import pathlib
import re
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import metrics
from sklearn import preprocessing
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

# Make the repo root importable when running as `python -m student.train_from_scratch`
HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sslearning.data.data_loader import NormalDataset
from sslearning.data.datautils import RandomSwitchAxis, RotationAxis
from student.models import STUDENT_REGISTRY, audit, build_student, count_parameters
from student.teachers import TEACHER_REGISTRY, build_teacher


TAG_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
MODEL_CHOICES = list(STUDENT_REGISTRY) + list(TEACHER_REGISTRY)
SELECT_BY_CHOICES = ["val_loss", "val_acc", "val_f1"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_CHOICES, default="small",
                   help="Student or teacher architecture to train from scratch")
    p.add_argument("--data-root", default="data/adl_30hz_clean",
                   help="Directory containing X.npy, Y.npy, pid.npy")
    p.add_argument("--dataset-name", default="auto",
                   help="Dataset tag/metadata hint. Use 'oppo' for "
                        "Opportunity. 'auto' infers from --data-root.")
    p.add_argument("--channel-axis", choices=["auto", "first", "last"],
                   default="auto",
                   help="Axis layout of X.npy. ADL/OPPO files are usually "
                        "(N, T, 3), i.e. 'last'.")
    p.add_argument("--input-scale", choices=["raw", "ai8x"], default="raw",
                   help="Input scaling after transpose: 'raw' keeps historical "
                        "[-1.5, 1.5] g values; 'ai8x' matches the ai8x float "
                        "pipeline used before QAT/deployment.")
    p.add_argument("--input-range-g", type=float, default=None,
                   help="Symmetric clipping/scaling range for --input-scale "
                        "ai8x. Defaults to 1.5g for ADL and 3.0g for OPPO.")
    p.add_argument("--class-weighting", choices=["inverse", "none"], default="inverse",
                   help="Activity CE weighting. 'inverse' preserves the "
                        "historical weighted-loss setup; 'none' disables "
                        "class weights, useful for highly imbalanced OPPO.")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--ckpt-dir", default="student/checkpoints")
    p.add_argument("--run-label", default="",
                   help="Optional short label inserted into artifact names.")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Higher than teacher fine-tuning (1e-4) since we train from random init")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--num-epoch", type=int, default=200)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--select-by", choices=SELECT_BY_CHOICES, default="val_loss",
                   help="Metric used for checkpoint selection and early "
                        "stopping. val_loss preserves the historical script; "
                        "val_acc is closest to ai8x train.py Top1 selection.")
    p.add_argument("--no-early-stop", action="store_true",
                   help="Run all epochs while still saving the best checkpoint "
                        "according to --select-by.")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augmentation", action="store_true")
    p.add_argument("--init-ckpt-dir", default="",
                   help="Optional directory with per-fold checkpoint initializers. "
                        "When set, the model starts from the matched checkpoint "
                        "instead of random init.")
    p.add_argument("--init-ckpt-glob",
                   default="distill_{model}_*_fold{fold}_{subject}.pt",
                   help="Glob, relative to --init-ckpt-dir, used to find the "
                        "initializer. Available fields: {model}, {fold}, "
                        "{subject}.")
    p.add_argument("--cv-policy", choices=["loso", "group-shuffle"],
                   default="loso",
                   help="'loso' leaves one subject out per fold. "
                        "'group-shuffle' uses subject-wise random splits, "
                        "matching the paper protocol for datasets with >=10 "
                        "subjects such as Capture-24.")
    p.add_argument("--folds", nargs="+", type=int, default=None,
                   help="Optional outer fold indices to run. Default runs all "
                        "folds produced by --cv-policy.")
    p.add_argument("--num-splits", type=int, default=5,
                   help="Number of outer splits for --cv-policy group-shuffle.")
    p.add_argument("--test-size", type=float, default=0.2,
                   help="Held-out test fraction for group-shuffle CV.")
    p.add_argument("--val-size", type=float, default=0.125,
                   help="Validation fraction of the outer train pool for "
                        "group-shuffle CV. With test-size=0.2, 0.125 gives "
                        "the paper's approximate 7:1:2 train/val/test split.")
    p.add_argument("--val-seed", type=int, default=41,
                   help="Random seed for the group-shuffle validation split. "
                        "Default 41 matches downstream_task_evaluation.py.")
    p.add_argument("--val-policy", choices=["inner-first", "fixed-subject"],
                   default="inner-first",
                   help="'inner-first' preserves historical inner-LOSO[0] "
                        "validation. 'fixed-subject' holds out --val-subject "
                        "when it is not the test subject, otherwise "
                        "--val-fallback-subject.")
    p.add_argument("--val-subject", default="m1",
                   help="Validation subject for --val-policy fixed-subject.")
    p.add_argument("--val-fallback-subject", default="f2",
                   help="Validation subject used when --val-subject is test.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def select_device(spec: str) -> str:
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_any(name: str, num_classes: int, input_len: int = 300) -> nn.Module:
    if name in TEACHER_REGISTRY:
        return build_teacher(name, num_classes=num_classes, input_len=input_len)
    return build_student(name, num_classes=num_classes, input_len=input_len)


def audit_any(name: str, num_classes: int, input_shape: tuple[int, int, int]) -> None:
    model = build_any(name, num_classes=num_classes, input_len=input_shape[-1])
    if name in STUDENT_REGISTRY:
        audit(model, input_shape=input_shape)
        return

    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(*input_shape))
    print(f"Model: {model.__class__.__name__}")
    print(f"  Parameters: {count_parameters(model):,}")
    print(f"  Input:      {input_shape}")
    print(f"  Output:     {tuple(logits.shape)}")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def infer_dataset_name(args: argparse.Namespace) -> str:
    if args.dataset_name and args.dataset_name != "auto":
        return clean_tag_component(args.dataset_name.lower())

    root = str(args.data_root).lower()
    if "oppo" in root or "opportunity" in root:
        return "oppo"
    if "adl" in root:
        return "adl"
    return "generic"


def default_input_range_g(dataset_name: str) -> float:
    if dataset_name == "oppo":
        return 3.0
    return 1.5


def label_to_str(value) -> str:
    if hasattr(value, "item"):
        value = value.item()
    return str(value)


def preprocess_input(
    X: np.ndarray,
    input_scale: str,
    channel_axis: str,
    input_range_g: float,
) -> np.ndarray:
    """Convert raw windows to the CNN tensor layout and selected numeric scale."""
    if X.ndim != 3:
        raise ValueError(f"Expected X.npy with shape (N, T, C) or (N, C, T); got {X.shape}")

    X = X.astype("f4")
    if channel_axis == "auto":
        if X.shape[1] == 3 and X.shape[2] != 3:
            pass
        elif X.shape[2] == 3 and X.shape[1] != 3:
            X = np.transpose(X, (0, 2, 1))
        else:
            raise ValueError(
                "Could not infer channel axis for X.npy shape "
                f"{X.shape}; pass --channel-axis first or last."
            )
    elif channel_axis == "last":
        X = np.transpose(X, (0, 2, 1))  # (N, T, 3) -> (N, 3, T)

    if input_scale == "raw":
        return X

    if input_scale == "ai8x":
        # Match ai8x-training/datasets/adl.py followed by ai8x.normalize in
        # float mode: raw [-range, range] -> [0, 1] -> rounded [-1, 127/128].
        X = (X + input_range_g) / (2.0 * input_range_g)
        X = np.clip(X, 0.0, 1.0)
        X = np.round((X - 0.5) * 256.0)
        X = np.clip(X, -128.0, 127.0) / 128.0
        return X.astype("f4")

    raise ValueError(f"Unsupported input scale: {input_scale}")


def write_run_args(path: str, args: argparse.Namespace, **extra) -> None:
    payload = {"args": vars(args), **extra}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def validation_tag(args: argparse.Namespace) -> str:
    if args.cv_policy == "group-shuffle":
        return f"val-groupshuffle{args.val_size:g}"
    if args.val_policy == "inner-first":
        return "val-innerfirst"
    return f"val-{args.val_subject}-fb{args.val_fallback_subject}"


def augmentation_tag(args: argparse.Namespace) -> str:
    return "noaug" if args.no_augmentation else "aug"


def init_tag(args: argparse.Namespace) -> str:
    return "initckpt" if args.init_ckpt_dir else "scratchinit"


def clean_tag_component(value: str) -> str:
    return TAG_SAFE_RE.sub("-", value.strip()).strip("-")


def cross_validation_tag(args: argparse.Namespace) -> str:
    if args.cv_policy == "loso":
        return "cv-loso"
    return f"cv-groupshuffle{args.num_splits}x-test{args.test_size:g}"


def selected_folds_tag(args: argparse.Namespace) -> str:
    if args.folds is None:
        return "folds-all"
    return "folds-" + "-".join(str(fold) for fold in args.folds)


def make_outer_folds(X: np.ndarray, Y: np.ndarray, P: np.ndarray,
                     args: argparse.Namespace):
    if args.cv_policy == "loso":
        return list(LeaveOneGroupOut().split(X, Y, groups=P))

    splitter = GroupShuffleSplit(
        n_splits=args.num_splits,
        test_size=args.test_size,
        random_state=args.seed,
    )
    return list(splitter.split(X, Y, groups=P))


def split_train_val(P_pool: np.ndarray, args: argparse.Namespace,
                    fold_idx: int = 0):
    """Return train/val indices relative to the outer train pool."""
    if args.cv_policy == "group-shuffle":
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=args.val_size,
            random_state=args.val_seed,
        )
        train_idx, val_idx = next(splitter.split(P_pool, groups=P_pool))
        val_subjects = sorted(label_to_str(s) for s in np.unique(P_pool[val_idx]))
        return train_idx, val_idx, "|".join(val_subjects)

    if args.val_policy == "inner-first":
        inner_folds = list(LeaveOneGroupOut().split(P_pool, groups=P_pool))
        train_idx, val_idx = inner_folds[0]
        val_subject = str(np.unique(P_pool[val_idx])[0])
        return train_idx, val_idx, val_subject

    P_pool_str = np.array([label_to_str(subject) for subject in P_pool])
    remaining = set(np.unique(P_pool_str))
    if str(args.val_subject) in remaining:
        val_subject = str(args.val_subject)
    elif str(args.val_fallback_subject) in remaining:
        val_subject = str(args.val_fallback_subject)
    else:
        val_subject = sorted(remaining)[0]

    val_idx = np.where(P_pool_str == val_subject)[0]
    train_idx = np.where(P_pool_str != val_subject)[0]
    return train_idx, val_idx, val_subject


def get_class_weights(y: np.ndarray, num_classes: int) -> list[float]:
    """Inverse-frequency weights, matching downstream_task_evaluation.get_class_weights."""
    counter = collections.Counter(y.tolist())
    n = len(y)
    weights = [0.0] * num_classes
    for idx in range(num_classes):
        count = counter.get(idx, 1)
        weights[idx] = 1.0 / (count / n)
    return weights


def clean_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint payload is not a state dict: {type(payload)}")
    return {
        str(key)[7:] if str(key).startswith("module.") else str(key): value
        for key, value in payload.items()
    }


def init_checkpoint_for_fold(args: argparse.Namespace, fold_idx: int,
                             test_subject: str) -> str:
    if not args.init_ckpt_dir:
        return ""

    pattern = args.init_ckpt_glob.format(
        model=args.model,
        fold=fold_idx,
        subject=test_subject,
    )
    root = pathlib.Path(args.init_ckpt_dir)
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        details = "\n".join(f"  {path}" for path in matches) or "  <none>"
        raise FileNotFoundError(
            f"Expected one init checkpoint for fold {fold_idx} "
            f"({test_subject}), found {len(matches)} with pattern "
            f"{root / pattern}:\n{details}"
        )
    return str(matches[0])


def load_initializer(model: nn.Module, ckpt_path: str, device: str) -> None:
    if not ckpt_path:
        return
    payload = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(clean_state_dict(payload), strict=True)


def is_better_epoch(candidate: dict, incumbent, select_by: str) -> bool:
    if incumbent is None:
        return True

    if select_by == "val_loss":
        if candidate["val_loss"] != incumbent["val_loss"]:
            return candidate["val_loss"] < incumbent["val_loss"]
        return candidate["epoch"] > incumbent["epoch"]

    if select_by == "val_acc":
        if candidate["val_acc"] != incumbent["val_acc"]:
            return candidate["val_acc"] > incumbent["val_acc"]
        if candidate["val_loss"] != incumbent["val_loss"]:
            return candidate["val_loss"] < incumbent["val_loss"]
        return candidate["epoch"] > incumbent["epoch"]

    if candidate["val_f1"] != incumbent["val_f1"]:
        return candidate["val_f1"] > incumbent["val_f1"]
    if candidate["val_loss"] != incumbent["val_loss"]:
        return candidate["val_loss"] < incumbent["val_loss"]
    return candidate["epoch"] > incumbent["epoch"]


def make_loaders(X_train, Y_train, X_val, Y_val, X_test, Y_test, P_test,
                 args: argparse.Namespace):
    augment = None
    if not args.no_augmentation:
        augment = transforms.Compose([RandomSwitchAxis(), RotationAxis()])

    train_ds = NormalDataset(X_train, Y_train, name="train",
                             isLabel=True, transform=augment)
    val_ds = NormalDataset(X_val, Y_val, name="val", isLabel=True)
    test_ds = NormalDataset(X_test, Y_test, pid=P_test, name="test", isLabel=True)

    return (
        DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                   num_workers=args.num_workers),
        DataLoader(val_ds, batch_size=args.batch_size,
                   num_workers=args.num_workers),
        DataLoader(test_ds, batch_size=args.batch_size,
                   num_workers=args.num_workers),
    )


# ---------------------------------------------------------------------------
# Train / eval one fold
# ---------------------------------------------------------------------------

def evaluate_loader(model, loader, loss_fn, device):
    model.eval()
    losses, y_true_all, y_pred_all, pid_all = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                X, y, pid = batch
                pid_all.extend(list(pid))
            else:
                X, y = batch
            X = X.to(device, dtype=torch.float)
            y = y.to(device, dtype=torch.long)
            logits = model(X)
            losses.append(loss_fn(logits, y).item())
            preds = torch.argmax(logits, 1).cpu().numpy()
            y_true_all.extend(y.cpu().numpy().tolist())
            y_pred_all.extend(preds.tolist())

    y_true = np.array(y_true_all)
    y_pred = np.array(y_pred_all)
    return {
        "loss": float(np.mean(losses)),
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
        "kappa": float(metrics.cohen_kappa_score(y_true, y_pred)),
        "y_true": y_true,
        "y_pred": y_pred,
        "pid": np.array(pid_all),
    }


def train_one_fold(model, train_loader, val_loader, class_weights, ckpt_path,
                   history_path, args, device, test_loader=None):
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    if args.class_weighting == "inverse":
        w = torch.FloatTensor(class_weights).to(device)
    else:
        w = None
    loss_fn = nn.CrossEntropyLoss(weight=w)

    history_rows = []
    best_row = None
    epochs_without_improvement = 0

    bar = tqdm(range(args.num_epoch), desc="Epochs", unit="epoch", leave=False)
    for epoch in bar:
        # ----- train -----
        model.train()
        train_losses = []
        for X, y in train_loader:
            X = X.to(device, dtype=torch.float)
            y = y.to(device, dtype=torch.long)
            logits = model(X)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # ----- validate / test diagnostics -----
        val_stats = evaluate_loader(model, val_loader, loss_fn, device)
        test_stats = None
        if test_loader is not None:
            test_stats = evaluate_loader(model, test_loader, loss_fn, device)

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_stats["loss"],
            "val_acc": val_stats["top1_acc"],
            "val_balanced_acc": val_stats["balanced_acc"],
            "val_f1": val_stats["macro_f1"],
        }
        if test_stats is not None:
            row.update({
                "test_loss": test_stats["loss"],
                "test_acc": test_stats["top1_acc"],
                "test_balanced_acc": test_stats["balanced_acc"],
                "test_f1": test_stats["macro_f1"],
            })
        history_rows.append(row)

        if is_better_epoch(row, best_row, args.select_by):
            best_row = row
            epochs_without_improvement = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1

        bar.set_postfix(
            train_loss=f"{np.mean(train_losses):.4f}",
            val_loss=f"{val_stats['loss']:.4f}",
            val_acc=f"{val_stats['top1_acc']:.4f}",
        )
        if (
            not args.no_early_stop
            and args.patience > 0
            and epochs_without_improvement >= args.patience
        ):
            tqdm.write(
                f"  Early stop at epoch {epoch} "
                f"({args.select_by} stopped improving)"
            )
            break

    if history_rows:
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_rows[0].keys())
            writer.writeheader()
            writer.writerows(history_rows)
    return best_row


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_confusions(path: str, fold_payloads: list[dict], classes: list[str]) -> None:
    labels = list(range(len(classes)))
    aggregate_true, aggregate_pred = [], []
    payload = {"classes": classes, "folds": []}
    for item in fold_payloads:
        y_true = item["y_true"].astype(int)
        y_pred = item["y_pred"].astype(int)
        aggregate_true.extend(y_true.tolist())
        aggregate_pred.extend(y_pred.tolist())
        payload["folds"].append({
            "fold": item["fold"],
            "test_subject": item["test_subject"],
            "val_subject": item["val_subject"],
            "confusion": metrics.confusion_matrix(
                y_true, y_pred, labels=labels
            ).astype(int).tolist(),
        })
    payload["aggregate"] = metrics.confusion_matrix(
        aggregate_true, aggregate_pred, labels=labels
    ).astype(int).tolist()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    print(f"Device: {device}")
    dataset_name = infer_dataset_name(args)
    input_range_g = (
        args.input_range_g
        if args.input_range_g is not None
        else default_input_range_g(dataset_name)
    )

    # ---- load data ----
    X = np.load(os.path.join(args.data_root, "X.npy"))
    Y_raw = np.load(os.path.join(args.data_root, "Y.npy"))
    P = np.load(os.path.join(args.data_root, "pid.npy"))

    le = preprocessing.LabelEncoder()
    le.fit(Y_raw)
    Y = le.transform(Y_raw).astype(np.int64)
    num_classes = int(Y.max() + 1)
    class_names = [label_to_str(c) for c in le.classes_]

    X = preprocess_input(X, args.input_scale, args.channel_axis, input_range_g)
    print(f"X shape: {X.shape}, num_classes: {num_classes}, classes: {class_names}")
    print(f"Dataset: {dataset_name}")
    print(f"Input scale: {args.input_scale} (range_g={input_range_g:g})")
    print(f"Subjects: {[label_to_str(s) for s in np.unique(P)]}")

    # ---- audit the architecture once ----
    print("\nArchitecture audit:")
    audit_any(args.model, num_classes=num_classes,
              input_shape=(1, X.shape[1], X.shape[2]))
    print()

    # ---- prepare output dirs ----
    pathlib.Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    cv_tag = cross_validation_tag(args)
    folds_tag = selected_folds_tag(args)
    val_tag = validation_tag(args)
    aug_tag = augmentation_tag(args)
    selection_tag = f"sel-{args.select_by}"
    initializer_tag = init_tag(args)
    run_tag = (
        f"from_scratch_{args.model}_{args.input_scale}_{initializer_tag}_"
        f"{aug_tag}_{cv_tag}_{folds_tag}_{val_tag}_{selection_tag}_"
        f"seed{args.seed}_{timestamp}"
    )
    if dataset_name != "adl":
        run_tag = run_tag.replace("from_scratch_", f"from_scratch_{dataset_name}_", 1)
    if args.run_label:
        run_tag = f"{run_tag}_{clean_tag_component(args.run_label)}"
    report_path = os.path.join(args.report_dir, f"{run_tag}.csv")
    predictions_path = os.path.join(args.report_dir, f"{run_tag}_predictions.csv")
    confusion_path = os.path.join(args.report_dir, f"{run_tag}_confusion.json")
    run_args_path = os.path.join(args.ckpt_dir, f"{run_tag}_args.json")
    write_run_args(
        run_args_path,
        args,
        script=__file__,
        run_tag=run_tag,
        report_path=report_path,
        predictions_path=predictions_path,
        confusion_path=confusion_path,
        dataset_name=dataset_name,
        input_range_g=input_range_g,
        input_shape=list(X.shape),
        classes=class_names,
    )

    # ---- outer CV loop ----
    folds = make_outer_folds(X, Y, P, args)
    selected_folds = set(args.folds) if args.folds is not None else None
    if selected_folds is not None:
        invalid = sorted(fold for fold in selected_folds if fold < 0 or fold >= len(folds))
        if invalid:
            raise ValueError(
                f"Unsupported fold indices {invalid}; valid range is 0..{len(folds) - 1}"
            )
    print(f"CV policy: {args.cv_policy} ({len(folds)} folds)")
    report_rows = []
    prediction_rows = []
    confusion_payloads = []
    for fold_idx, (train_idxs, test_idxs) in enumerate(
        tqdm(folds, desc="Folds", unit="fold")
    ):
        if selected_folds is not None and fold_idx not in selected_folds:
            continue

        X_pool, Y_pool, P_pool = X[train_idxs], Y[train_idxs], P[train_idxs]
        X_test, Y_test, P_test = X[test_idxs], Y[test_idxs], P[test_idxs]

        inner_tr, inner_va, val_subject = split_train_val(P_pool, args, fold_idx)
        X_tr, Y_tr = X_pool[inner_tr], Y_pool[inner_tr]
        X_va, Y_va = X_pool[inner_va], Y_pool[inner_va]
        P_tr, P_va = P_pool[inner_tr], P_pool[inner_va]
        test_subjects = sorted(label_to_str(s) for s in np.unique(P_test))
        test_subject = test_subjects[0] if len(test_subjects) == 1 else f"group{fold_idx}"
        train_subjects = sorted(label_to_str(s) for s in np.unique(P_tr))
        fold_tag = f"fold{fold_idx}_{test_subject}"
        init_ckpt_path = init_checkpoint_for_fold(args, fold_idx, test_subject)

        train_loader, val_loader, test_loader = make_loaders(
            X_tr, Y_tr, X_va, Y_va, X_test, Y_test, P_test, args
        )
        class_weights = get_class_weights(Y_tr, num_classes)

        # Build a fresh model per fold
        model = build_any(
            args.model, num_classes=num_classes, input_len=X.shape[2]
        ).to(device)
        load_initializer(model, init_ckpt_path, device)
        ckpt_path = os.path.join(
            args.ckpt_dir,
            f"{run_tag}_{fold_tag}.pt",
        )
        history_path = os.path.join(
            args.ckpt_dir,
            f"{run_tag}_{fold_tag}_history.csv",
        )
        fold_args_path = os.path.join(args.ckpt_dir, f"{run_tag}_{fold_tag}_args.json")
        write_run_args(
            fold_args_path,
            args,
            script=__file__,
            run_tag=run_tag,
            fold=fold_idx,
            test_subject=test_subject,
            test_subjects=test_subjects,
            val_subject=val_subject,
            train_subjects=train_subjects,
            n_train=int(len(Y_tr)),
            n_val=int(len(Y_va)),
            n_test=int(len(Y_test)),
            checkpoint_path=ckpt_path,
            init_checkpoint=init_ckpt_path,
            history_path=history_path,
            report_path=report_path,
            predictions_path=predictions_path,
            confusion_path=confusion_path,
            dataset_name=dataset_name,
            input_range_g=input_range_g,
            input_shape=list(X.shape),
            classes=class_names,
        )

        best_epoch = train_one_fold(
            model, train_loader, val_loader, class_weights,
            ckpt_path, history_path, args, device, test_loader=test_loader
        )

        # Reload best epoch's weights and evaluate on held-out subject
        model = build_any(
            args.model, num_classes=num_classes, input_len=X.shape[2]
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        if args.class_weighting == "inverse":
            weight = torch.FloatTensor(class_weights).to(device)
        else:
            weight = None
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        test_stats = evaluate_loader(model, test_loader, loss_fn, device)
        report_rows.append({
            "fold": fold_idx,
            "test_subject": test_subject,
            "test_subjects": "|".join(test_subjects),
            "val_subject": val_subject,
            "train_subjects": "|".join(train_subjects),
            "n_train": int(len(Y_tr)),
            "n_val": int(len(Y_va)),
            "n_test": int(len(Y_test)),
            "select_by": args.select_by,
            "init_checkpoint": init_ckpt_path,
            "best_epoch": int(best_epoch["epoch"]) if best_epoch else "",
            "best_val_loss": best_epoch["val_loss"] if best_epoch else "",
            "best_val_acc": best_epoch["val_acc"] if best_epoch else "",
            "best_val_f1": best_epoch["val_f1"] if best_epoch else "",
            "top1_acc": test_stats["top1_acc"],
            "balanced_acc": test_stats["balanced_acc"],
            "precision": test_stats["macro_precision"],
            "recall": test_stats["macro_recall"],
            "f1": test_stats["macro_f1"],
            "kappa": test_stats["kappa"],
        })
        for local_idx, (true, pred, pid) in enumerate(zip(
            test_stats["y_true"], test_stats["y_pred"], test_stats["pid"]
        )):
            prediction_rows.append({
                "fold": fold_idx,
                "test_subject": test_subject,
                "val_subject": val_subject,
                "local_index": local_idx,
                "pid": str(pid),
                "y_true": int(true),
                "y_true_label": class_names[int(true)],
                "y_pred": int(pred),
                "y_pred_label": class_names[int(pred)],
                "correct": int(true == pred),
            })
        confusion_payloads.append({
            "fold": fold_idx,
            "test_subject": test_subject,
            "val_subject": val_subject,
            "y_true": test_stats["y_true"],
            "y_pred": test_stats["y_pred"],
        })

    # ---- save report ----
    write_csv(report_path, report_rows)
    write_csv(predictions_path, prediction_rows)
    write_confusions(confusion_path, confusion_payloads, class_names)

    f1s = np.array([r["f1"] for r in report_rows])
    accs = np.array([r["top1_acc"] for r in report_rows])
    print(f"\nReport: {report_path}")
    print(f"Mean F1: {f1s.mean():.4f} +/- {f1s.std():.4f}")
    print(f"Mean top1: {accs.mean():.4f} +/- {accs.std():.4f}")
    print(f"Per-fold F1: {[f'{x:.4f}' for x in f1s]}")


if __name__ == "__main__":
    main()
