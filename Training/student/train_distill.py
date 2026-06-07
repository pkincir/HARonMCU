"""
Train a student network with offline soft-label knowledge distillation.

Before each fold's student training, the matched teacher checkpoint is run
once over the training split (no augmentation) to cache logits as a tensor.
Student training then reads logits directly from the DataLoader with zero
teacher overhead per batch. The teacher is freed from memory after the
precomputation step.

Loss per training step:
    L = α · T² · KL_div(log_softmax(student/T), softmax(teacher_cached/T))
      + (1 − α) · CrossEntropy_weighted(student, hard_labels)

Val loss uses CE only — keeps early stopping teacher-free and directly
comparable to from-scratch baselines.

Augmentation note:
    RandomSwitchAxis / RotationAxis are applied to student inputs but the
    cached teacher logits were computed on the original (un-augmented) samples.
    This mismatch is a known approximation. For ADL accelerometer activities
    the soft-label class ranking is largely axis-invariant, so the effect is
    minor in practice.

Online KD:
    Pass --online-kd to keep the teacher loaded and run it on every augmented
    training batch. This removes the augmentation/logit-cache mismatch while
    preserving the same CV, reporting, and early-stopping protocol.

Usage (from ssl-wearables/, with ssl_env active):
    python -m student.train_distill --model small
    python -m student.train_distill --model resnet --T 4.0 --alpha 0.5
    python -m student.train_distill --model small  --T 2.0 --alpha 0.3

Outputs:
    student/checkpoints/distill_<model>_<input_scale>_T<T>_a<alpha>_<ts>_fold{0..6}.pt
    student/checkpoints/distill_<model>_<input_scale>_T<T>_a<alpha>_<ts>_fold{0..6}_history.csv
    student/checkpoints/distill_<model>_<input_scale>_T<T>_a<alpha>_<ts>_args.json
    student/checkpoints/distill_<model>_<input_scale>_T<T>_a<alpha>_<ts>_fold{0..6}_args.json
    reports/distill_<model>_<input_scale>_T<T>_a<alpha>_<ts>.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import pathlib
import re
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn import metrics
from sklearn import preprocessing
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sslearning.data.data_loader import NormalDataset
from sslearning.data.datautils import RandomSwitchAxis, RotationAxis
from sslearning.models.accNet import Resnet
from sslearning.pytorchtools import EarlyStopping

from student.models import audit, build_student
from student.teachers import TEACHER_REGISTRY, build_teacher


TEACHER_FOLD_RE = re.compile(r"fold(\d+)")
TAG_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
TEACHER_ARCH_CHOICES = ["resnet"] + list(TEACHER_REGISTRY)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["tiny", "fast", "fasttiny", "small", "resnet"], default="small")
    p.add_argument("--T", type=float, default=4.0,
                   help="Distillation temperature (higher = softer distributions)")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Weight on the soft KD term (1-alpha goes to hard CE)")
    p.add_argument("--online-kd", action="store_true",
                   help="Run teacher on each augmented training batch instead "
                        "of caching logits on clean inputs. Slower, but teacher "
                        "and student see the same augmented input.")
    p.add_argument("--ce-warmup-epochs", type=int, default=0,
                   help="Train with hard-label CE only for this many initial "
                        "epochs before enabling KD. Default 0 preserves the "
                        "original KD behavior.")
    p.add_argument("--teacher-ckpt-dir", default=".",
                   help="Directory containing *tmp_fold*.pt teacher checkpoints")
    p.add_argument("--teacher-ckpt-glob", default="*tmp_fold*.pt",
                   help="Glob, relative to --teacher-ckpt-dir, used to find "
                        "per-fold teacher checkpoints.")
    p.add_argument("--teacher-arch", choices=TEACHER_ARCH_CHOICES, default="resnet",
                   help="Teacher checkpoint architecture.")
    p.add_argument("--teacher-resnet-version", type=int, default=1,
                   help="ResNet teacher version used when --teacher-arch resnet.")
    p.add_argument("--data-root", default="data/adl_30hz_clean")
    p.add_argument("--student-input-scale", choices=["raw", "ai8x"], default=None,
                   help="Student input scale. Use ai8x for deployment-aligned KD.")
    p.add_argument("--teacher-input-scale", choices=["raw", "ai8x"], default="raw",
                   help="Teacher input scale for cached logits. Existing HARNet10 "
                        "teacher checkpoints expect raw.")
    p.add_argument("--input-scale", choices=["raw", "ai8x"], default=None,
                   help="Legacy alias for --student-input-scale.")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--ckpt-dir", default="student/checkpoints")
    p.add_argument("--run-label", default="",
                   help="Optional short label inserted into artifact names.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--num-epoch", type=int, default=200)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augmentation", action="store_true")
    p.add_argument("--cv-policy", choices=["loso", "group-shuffle"],
                   default="loso",
                   help="'loso' leaves one subject out per fold. "
                        "'group-shuffle' uses subject-wise random splits, "
                        "matching the paper protocol for datasets with >=10 "
                        "subjects such as Capture-24.")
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
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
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
    args = p.parse_args()
    if (
        args.input_scale is not None
        and args.student_input_scale is not None
        and args.input_scale != args.student_input_scale
    ):
        raise ValueError(
            "--input-scale is a legacy alias for --student-input-scale; "
            "do not pass conflicting values."
        )
    if args.student_input_scale is None:
        args.student_input_scale = args.input_scale or "raw"
    if args.online_kd and args.student_input_scale != args.teacher_input_scale:
        raise ValueError(
            "--online-kd feeds the same augmented tensor to teacher and "
            "student, so --student-input-scale and --teacher-input-scale must "
            "match. Use raw/raw for the current WISDM teacher checkpoints."
        )
    return args


def select_device(spec: str) -> str:
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def teacher_fold_index(path: str) -> int:
    match = TEACHER_FOLD_RE.search(os.path.basename(path))
    if not match:
        raise ValueError(f"Could not parse fold index from teacher checkpoint: {path}")
    return int(match.group(1))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def preprocess_adl_input(X: np.ndarray, input_scale: str) -> np.ndarray:
    """Convert ADL data to the CNN input tensor and selected numeric scale."""
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))  # (N, 300, 3) -> (N, 3, 300)

    if input_scale == "raw":
        return X

    if input_scale == "ai8x":
        # Match ai8x-training/datasets/adl.py followed by ai8x.normalize in
        # float mode: raw [-1.5, 1.5] -> [0, 1] -> rounded [-1, 127/128].
        X = (X + 1.5) / 3.0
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


def clean_tag_component(value: str) -> str:
    return TAG_SAFE_RE.sub("-", value.strip()).strip("-")


def label_to_str(value) -> str:
    if hasattr(value, "item"):
        value = value.item()
    return str(value)


def cross_validation_tag(args: argparse.Namespace) -> str:
    if args.cv_policy == "loso":
        return "cv-loso"
    return f"cv-groupshuffle{args.num_splits}x-test{args.test_size:g}"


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
        val_subject = label_to_str(np.unique(P_pool[val_idx])[0])
        return train_idx, val_idx, val_subject

    remaining = set(label_to_str(subject) for subject in np.unique(P_pool))
    if args.val_subject in remaining:
        val_subject = args.val_subject
    elif args.val_fallback_subject in remaining:
        val_subject = args.val_fallback_subject
    else:
        val_subject = sorted(remaining)[0]

    P_pool_str = np.array([label_to_str(subject) for subject in P_pool])
    val_idx = np.where(P_pool_str == val_subject)[0]
    train_idx = np.where(P_pool_str != val_subject)[0]
    return train_idx, val_idx, val_subject


class DistillDataset(Dataset):
    """Training dataset that serves (augmented_sample, hard_label, teacher_logit).

    teacher_logits is a (N, C) float32 array precomputed on the un-augmented
    training set. Augmentation is applied to the sample only; logits are fixed.
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray, teacher_logits: np.ndarray,
                 transform=None):
        self.X = torch.from_numpy(X)                           # (N, 3, 300)
        self.Y = Y                                              # (N,) int64 numpy
        self.T = torch.from_numpy(teacher_logits.astype("f4")) # (N, C)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        sample = self.X[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, self.Y[idx], self.T[idx]


class OnlineDistillDataset(Dataset):
    """Training dataset for online consistent-augmentation KD."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, transform=None):
        self.X = torch.from_numpy(X)
        self.Y = Y
        self.transform = transform

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        sample = self.X[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, self.Y[idx]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def get_class_weights(y: np.ndarray, num_classes: int) -> list[float]:
    counter = collections.Counter(y.tolist())
    n = len(y)
    weights = [0.0] * num_classes
    for idx in range(num_classes):
        count = counter.get(idx, 1)
        weights[idx] = 1.0 / (count / n)
    return weights


def make_loaders(X_train, Y_train, teacher_logits_train,
                 X_val, Y_val, X_test, Y_test, P_test,
                 args: argparse.Namespace):
    augment = None
    if not args.no_augmentation:
        augment = transforms.Compose([RandomSwitchAxis(), RotationAxis()])

    train_ds = DistillDataset(X_train, Y_train, teacher_logits_train,
                              transform=augment)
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


def make_online_loaders(X_train, Y_train,
                        X_val, Y_val, X_test, Y_test, P_test,
                        args: argparse.Namespace):
    augment = None
    if not args.no_augmentation:
        augment = transforms.Compose([RandomSwitchAxis(), RotationAxis()])

    train_ds = OnlineDistillDataset(X_train, Y_train, transform=augment)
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
# Teacher
# ---------------------------------------------------------------------------

def load_teacher(
    ckpt_path: str,
    num_classes: int,
    device: str,
    arch: str = "resnet",
    resnet_version: int = 1,
) -> nn.Module:
    if arch == "resnet":
        model = Resnet(
            output_size=num_classes,
            is_eva=True,
            resnet_version=resnet_version,
            epoch_len=10,
        )
    else:
        model = build_teacher(arch, num_classes=num_classes)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def precompute_teacher_logits(teacher: nn.Module, X: np.ndarray,
                               device: str, batch_size: int) -> np.ndarray:
    """Run teacher forward pass once over X (un-augmented). Returns (N, C) float32."""
    teacher.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size]).to(device, dtype=torch.float)
            chunks.append(teacher(batch).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Distillation loss
# ---------------------------------------------------------------------------

def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_labels: torch.Tensor,
    class_weights: torch.Tensor,
    T: float,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (total_loss, kd_loss_scalar, ce_loss_scalar) for history logging."""
    soft_student = F.log_softmax(student_logits / T, dim=1)
    soft_teacher = F.softmax(teacher_logits / T, dim=1)
    kd = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (T * T)
    ce = F.cross_entropy(student_logits, hard_labels, weight=class_weights)
    total = alpha * kd + (1.0 - alpha) * ce
    return total, kd.detach(), ce.detach()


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


def train_one_fold(student, train_loader, val_loader, class_weights,
                   ckpt_path, history_path, args, device, test_loader=None):
    optimizer = optim.Adam(student.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    w = torch.FloatTensor(class_weights).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=w)  # val uses CE only

    early_stop = EarlyStopping(patience=args.patience, path=ckpt_path, verbose=False)
    history_rows = []

    bar = tqdm(range(args.num_epoch), desc="Epochs", unit="epoch", leave=False)
    for epoch in bar:
        # ----- train -----
        student.train()
        train_losses, kd_losses, ce_losses = [], [], []
        effective_alpha = 0.0 if epoch < args.ce_warmup_epochs else args.alpha
        for X, y, t_logits in train_loader:
            X = X.to(device, dtype=torch.float)
            y = y.to(device, dtype=torch.long)
            t_logits = t_logits.to(device, dtype=torch.float)

            s_logits = student(X)
            loss, kd_loss, ce_loss = distillation_loss(
                s_logits, t_logits, y, w, T=args.T, alpha=effective_alpha
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            kd_losses.append(kd_loss.item())
            ce_losses.append(ce_loss.item())

        # ----- validate / test diagnostics -----
        val_stats = evaluate_loader(student, val_loader, ce_fn, device)
        test_stats = None
        if test_loader is not None:
            test_stats = evaluate_loader(student, test_loader, ce_fn, device)

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "kd_loss": float(np.mean(kd_losses)),
            "ce_loss": float(np.mean(ce_losses)),
            "effective_alpha": float(effective_alpha),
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

        early_stop(val_stats["loss"], student)
        bar.set_postfix(
            train=f"{np.mean(train_losses):.4f}",
            kd=f"{np.mean(kd_losses):.4f}",
            ce=f"{np.mean(ce_losses):.4f}",
            val=f"{val_stats['loss']:.4f}",
            acc=f"{val_stats['top1_acc']:.4f}",
        )
        if early_stop.early_stop:
            tqdm.write(
                f"  Early stop at epoch {epoch} "
                f"(val_loss {val_stats['loss']:.4f})"
            )
            break

    if history_rows:
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_rows[0].keys())
            writer.writeheader()
            writer.writerows(history_rows)
    if history_rows:
        return min(history_rows, key=lambda row: row["val_loss"])
    return None


def train_one_fold_online(student, teacher, train_loader, val_loader,
                          class_weights, ckpt_path, history_path, args,
                          device, test_loader=None):
    optimizer = optim.Adam(student.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    w = torch.FloatTensor(class_weights).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=w)
    teacher.eval()

    early_stop = EarlyStopping(patience=args.patience, path=ckpt_path, verbose=False)
    history_rows = []

    bar = tqdm(range(args.num_epoch), desc="Epochs", unit="epoch", leave=False)
    for epoch in bar:
        student.train()
        teacher.eval()
        train_losses, kd_losses, ce_losses = [], [], []
        effective_alpha = 0.0 if epoch < args.ce_warmup_epochs else args.alpha
        for X, y in train_loader:
            X = X.to(device, dtype=torch.float)
            y = y.to(device, dtype=torch.long)

            with torch.no_grad():
                t_logits = teacher(X)
            s_logits = student(X)
            loss, kd_loss, ce_loss = distillation_loss(
                s_logits, t_logits, y, w, T=args.T, alpha=effective_alpha
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            kd_losses.append(kd_loss.item())
            ce_losses.append(ce_loss.item())

        val_stats = evaluate_loader(student, val_loader, ce_fn, device)
        test_stats = None
        if test_loader is not None:
            test_stats = evaluate_loader(student, test_loader, ce_fn, device)

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "kd_loss": float(np.mean(kd_losses)),
            "ce_loss": float(np.mean(ce_losses)),
            "effective_alpha": float(effective_alpha),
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

        early_stop(val_stats["loss"], student)
        bar.set_postfix(
            train=f"{np.mean(train_losses):.4f}",
            kd=f"{np.mean(kd_losses):.4f}",
            ce=f"{np.mean(ce_losses):.4f}",
            val=f"{val_stats['loss']:.4f}",
            acc=f"{val_stats['top1_acc']:.4f}",
        )
        if early_stop.early_stop:
            tqdm.write(
                f"  Early stop at epoch {epoch} "
                f"(val_loss {val_stats['loss']:.4f})"
            )
            break

    if history_rows:
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_rows[0].keys())
            writer.writeheader()
            writer.writerows(history_rows)
    if history_rows:
        return min(history_rows, key=lambda row: row["val_loss"])
    return None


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

    # ---- discover teacher checkpoints ----
    teacher_paths = sorted(
        glob.glob(os.path.join(args.teacher_ckpt_dir, args.teacher_ckpt_glob)),
        key=teacher_fold_index,
    )
    if not teacher_paths:
        raise FileNotFoundError(
            f"Expected teacher checkpoints matching '{args.teacher_ckpt_glob}' "
            f"in '{args.teacher_ckpt_dir}', found none."
        )
    parsed_teacher_folds = [teacher_fold_index(path) for path in teacher_paths]
    if parsed_teacher_folds != list(range(len(teacher_paths))):
        raise ValueError(
            "Teacher checkpoints must have contiguous fold indices starting "
            "at fold0; found "
            f"{parsed_teacher_folds}"
        )
    print(f"Teacher checkpoints ({len(teacher_paths)}):")
    for p in teacher_paths:
        print(f"  {p}")

    # ---- load data ----
    X_raw = np.load(os.path.join(args.data_root, "X.npy"))
    Y_raw = np.load(os.path.join(args.data_root, "Y.npy"))
    P = np.load(os.path.join(args.data_root, "pid.npy"))

    le = preprocessing.LabelEncoder()
    le.fit(Y_raw)
    Y = le.transform(Y_raw).astype(np.int64)
    num_classes = int(Y.max() + 1)

    X_student = preprocess_adl_input(X_raw, args.student_input_scale)
    X_teacher = preprocess_adl_input(X_raw, args.teacher_input_scale)
    print(
        f"X shape: {X_student.shape}, num_classes: {num_classes}, "
        f"classes: {list(le.classes_)}"
    )
    print(f"Student input scale: {args.student_input_scale}")
    print(f"Teacher input scale: {args.teacher_input_scale}")
    print(f"Teacher architecture: {args.teacher_arch}")
    if args.teacher_arch == "resnet":
        print(f"Teacher ResNet version: {args.teacher_resnet_version}")
    if args.teacher_input_scale != "raw":
        print("WARNING: Most current teacher checkpoints were trained on raw "
              "inputs. Non-raw teacher input scale should be an intentional "
              "scale-ablation setting.")
    print(f"Subjects: {list(np.unique(P))}")

    mode = "online" if args.online_kd else "offline"
    print(f"\nDistillation: mode={mode}, T={args.T}, alpha={args.alpha}")
    print("\nArchitecture audit:")
    audit(build_student(args.model, num_classes=num_classes),
          input_shape=(1, X_student.shape[1], X_student.shape[2]))
    print()

    # ---- prepare output dirs ----
    pathlib.Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    cv_tag = cross_validation_tag(args)
    val_tag = validation_tag(args)
    aug_tag = augmentation_tag(args)
    scale_tag = f"s{args.student_input_scale}_tr{args.teacher_input_scale}"
    teacher_tag = f"teacher{args.teacher_arch}"
    if args.teacher_arch == "resnet":
        teacher_tag = f"{teacher_tag}v{args.teacher_resnet_version}"
    prefix = "distillonline" if args.online_kd else "distill"
    run_tag = (
        f"{prefix}_{args.model}_{teacher_tag}_{scale_tag}_{aug_tag}_{cv_tag}_{val_tag}_"
        f"T{args.T}_a{args.alpha}_seed{args.seed}_{timestamp}"
    )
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
        input_shape=list(X_student.shape),
        classes=list(le.classes_),
        teacher_paths=teacher_paths,
    )

    # ---- outer CV loop ----
    folds = make_outer_folds(X_student, Y, P, args)
    if len(teacher_paths) != len(folds):
        raise ValueError(
            f"Found {len(teacher_paths)} teacher checkpoints, but "
            f"{args.cv_policy} produced {len(folds)} student folds. The "
            "teacher and student must use the same split policy and fold count."
        )
    print(f"CV policy: {args.cv_policy} ({len(folds)} folds)")
    report_rows = []
    prediction_rows = []
    confusion_payloads = []
    for fold_idx, (train_idxs, test_idxs) in enumerate(
        tqdm(folds, desc="Folds", unit="fold")
    ):
        X_pool = X_student[train_idxs]
        X_teacher_pool = X_teacher[train_idxs]
        Y_pool, P_pool = Y[train_idxs], P[train_idxs]
        X_test, Y_test, P_test = X_student[test_idxs], Y[test_idxs], P[test_idxs]

        inner_tr, inner_va, val_subject = split_train_val(P_pool, args, fold_idx)
        X_tr, Y_tr = X_pool[inner_tr], Y_pool[inner_tr]
        X_va, Y_va = X_pool[inner_va], Y_pool[inner_va]
        X_teacher_tr = X_teacher_pool[inner_tr]
        P_tr, P_va = P_pool[inner_tr], P_pool[inner_va]
        test_subjects = sorted(label_to_str(s) for s in np.unique(P_test))
        test_subject = test_subjects[0] if len(test_subjects) == 1 else f"group{fold_idx}"
        train_subjects = sorted(label_to_str(s) for s in np.unique(P_tr))
        fold_tag = f"fold{fold_idx}_{test_subject}"

        tqdm.write(f"\nFold {fold_idx}: loading teacher {os.path.basename(teacher_paths[fold_idx])}")
        teacher = load_teacher(
            teacher_paths[fold_idx],
            num_classes,
            device,
            arch=args.teacher_arch,
            resnet_version=args.teacher_resnet_version,
        )

        class_weights = get_class_weights(Y_tr, num_classes)
        if args.online_kd:
            tqdm.write(
                f"Fold {fold_idx}: online KD enabled; teacher will run on "
                "each augmented batch."
            )
            train_loader, val_loader, test_loader = make_online_loaders(
                X_tr, Y_tr, X_va, Y_va, X_test, Y_test, P_test, args
            )
        else:
            # ---- precompute teacher logits on training split (once, no augmentation) ----
            tqdm.write(
                f"Fold {fold_idx}: precomputing teacher logits on "
                f"{len(X_tr)} training samples..."
            )
            teacher_logits_tr = precompute_teacher_logits(
                teacher, X_teacher_tr, device, args.batch_size
            )
            del teacher  # free teacher memory before student training
            tqdm.write(
                f"Fold {fold_idx}: teacher logits cached, "
                f"shape={teacher_logits_tr.shape}"
            )
            train_loader, val_loader, test_loader = make_loaders(
                X_tr, Y_tr, teacher_logits_tr,
                X_va, Y_va, X_test, Y_test, P_test, args
            )

        student = build_student(args.model, num_classes=num_classes).to(device)
        ckpt_path = os.path.join(args.ckpt_dir, f"{run_tag}_{fold_tag}.pt")
        history_path = os.path.join(args.ckpt_dir, f"{run_tag}_{fold_tag}_history.csv")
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
            teacher_path=teacher_paths[fold_idx],
            checkpoint_path=ckpt_path,
            history_path=history_path,
            report_path=report_path,
            predictions_path=predictions_path,
            confusion_path=confusion_path,
            input_shape=list(X_student.shape),
            classes=list(le.classes_),
        )

        if args.online_kd:
            best_epoch = train_one_fold_online(
                student, teacher, train_loader, val_loader, class_weights,
                ckpt_path, history_path, args, device, test_loader=test_loader
            )
            del teacher
        else:
            best_epoch = train_one_fold(
                student, train_loader, val_loader, class_weights,
                ckpt_path, history_path, args, device, test_loader=test_loader
            )

        student = build_student(args.model, num_classes=num_classes).to(device)
        student.load_state_dict(torch.load(ckpt_path, map_location=device))
        ce_fn = nn.CrossEntropyLoss(
            weight=torch.FloatTensor(class_weights).to(device)
        )
        test_stats = evaluate_loader(student, test_loader, ce_fn, device)
        report_rows.append({
            "fold": fold_idx,
            "test_subject": test_subject,
            "test_subjects": "|".join(test_subjects),
            "val_subject": val_subject,
            "train_subjects": "|".join(train_subjects),
            "n_train": int(len(Y_tr)),
            "n_val": int(len(Y_va)),
            "n_test": int(len(Y_test)),
            "best_epoch": int(best_epoch["epoch"]) if best_epoch else "",
            "best_val_loss": best_epoch["val_loss"] if best_epoch else "",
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
                "y_true_label": str(le.classes_[int(true)]),
                "y_pred": int(pred),
                "y_pred_label": str(le.classes_[int(pred)]),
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
    write_confusions(confusion_path, confusion_payloads, list(le.classes_))

    f1s = np.array([r["f1"] for r in report_rows])
    accs = np.array([r["top1_acc"] for r in report_rows])
    print(f"\nReport: {report_path}")
    print(f"Mean F1: {f1s.mean():.4f} +/- {f1s.std():.4f}")
    print(f"Mean top1: {accs.mean():.4f} +/- {accs.std():.4f}")
    print(f"Per-fold F1: {[f'{x:.4f}' for x in f1s]}")


if __name__ == "__main__":
    main()
