"""
Train a student network with ONLINE knowledge distillation under consistent
augmentation. The teacher stays loaded for the entire fold and runs on every
batch, on the SAME augmented sample the student sees. There is no logit cache.

This isolates the "augmentation/teacher-logit mismatch" hypothesis from the
"augmentation itself corrupts signal" hypothesis. In the offline path
(train_distill.py) the teacher saw un-augmented X while the student saw
augmented X — a mismatch. Here both see the same augmented X.

Loss per training step (identical to the offline path):
    L = α · T² · KL_div(log_softmax(student/T), softmax(teacher(x_aug)/T))
      + (1 − α) · CrossEntropy_weighted(student, hard_labels)

Val loss uses CE only — keeps early stopping teacher-free and directly
comparable to from-scratch / offline-KD baselines.

Cost note:
    The 10.5M-param teacher runs a forward pass per batch (no_grad). Expected
    ~2-3x wall-clock per epoch vs. the offline path. Memory overhead is the
    teacher itself (~44 MB on device).

Usage (from ssl-wearables/, with ssl_env active):
    python -m student.train_distill_onlineaug --model resnet --T 2.0 --alpha 0.3
    python -m student.train_distill_onlineaug --model small  --T 4.0 --alpha 0.5
    python -m student.train_distill_onlineaug --model tiny   --T 2.0 --alpha 0.5

Note: do NOT pass --no-augmentation; with augmentation off, online KD reduces
to a slower equivalent of offline NOAUG distillation. A soft warning is emitted.

Outputs (note the distillonline_ prefix to avoid colliding with offline runs):
    student/checkpoints/distillonline_<model>_<input_scale>_T<T>_a<alpha>_<ts>_fold{0..6}.pt
    student/checkpoints/distillonline_<model>_<input_scale>_T<T>_a<alpha>_<ts>_fold{0..6}_history.csv
    student/checkpoints/distillonline_<model>_<input_scale>_T<T>_a<alpha>_<ts>_args.json
    student/checkpoints/distillonline_<model>_<input_scale>_T<T>_a<alpha>_<ts>_fold{0..6}_args.json
    reports/distillonline_<model>_<input_scale>_T<T>_a<alpha>_<ts>.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import pathlib
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn import preprocessing
from sklearn.model_selection import LeaveOneGroupOut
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
from sslearning.scores import classification_report, classification_scores

from student.models import audit, build_student


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["tiny", "small", "resnet"], default="small")
    p.add_argument("--T", type=float, default=4.0,
                   help="Distillation temperature (higher = softer distributions)")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Weight on the soft KD term (1-alpha goes to hard CE)")
    p.add_argument("--teacher-ckpt-dir", default=".",
                   help="Directory containing *tmp_fold*.pt teacher checkpoints")
    p.add_argument("--data-root", default="data/adl_30hz_clean")
    p.add_argument("--input-scale", choices=["raw", "ai8x"], default="raw",
                   help="Input scaling after transpose: 'raw' keeps historical "
                        "[-1.5, 1.5] g values; 'ai8x' matches the ai8x float "
                        "pipeline used before QAT/deployment. Existing teacher "
                        "checkpoints expect 'raw'.")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--ckpt-dir", default="student/checkpoints")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--num-epoch", type=int, default=200)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augmentation", action="store_true")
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


class DistillDataset(Dataset):
    """Training dataset for online consistent-augmentation KD.

    Returns (augmented_sample, hard_label). Teacher logits are computed on this
    augmented sample inside the training loop, so both teacher and student see
    the SAME augmented X. No cached logits.
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray, transform=None):
        self.X = torch.from_numpy(X)   # (N, 3, 300)
        self.Y = Y                     # (N,) int64 numpy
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


def make_loaders(X_train, Y_train,
                 X_val, Y_val, X_test, Y_test, P_test,
                 args: argparse.Namespace):
    augment = None
    if not args.no_augmentation:
        augment = transforms.Compose([RandomSwitchAxis(), RotationAxis()])

    train_ds = DistillDataset(X_train, Y_train, transform=augment)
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

def load_teacher(ckpt_path: str, num_classes: int, device: str) -> nn.Module:
    model = Resnet(output_size=num_classes, is_eva=True, resnet_version=1, epoch_len=10)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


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

def train_one_fold(student, teacher, train_loader, val_loader, class_weights,
                   ckpt_path, history_path, args, device):
    optimizer = optim.Adam(student.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    w = torch.FloatTensor(class_weights).to(device)
    ce_fn = nn.CrossEntropyLoss(weight=w)  # val uses CE only
    teacher.eval()

    early_stop = EarlyStopping(patience=args.patience, path=ckpt_path, verbose=False)
    history_rows = []

    bar = tqdm(range(args.num_epoch), desc="Epochs", unit="epoch", leave=False)
    for epoch in bar:
        # ----- train -----
        student.train()
        train_losses, kd_losses, ce_losses = [], [], []
        for X, y in train_loader:
            X = X.to(device, dtype=torch.float)
            y = y.to(device, dtype=torch.long)

            with torch.no_grad():
                t_logits = teacher(X)              # teacher sees same augmented X

            s_logits = student(X)
            loss, kd_loss, ce_loss = distillation_loss(
                s_logits, t_logits, y, w, T=args.T, alpha=args.alpha
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            kd_losses.append(kd_loss.item())
            ce_losses.append(ce_loss.item())

        # ----- validate (CE only — teacher-free, comparable to from-scratch) -----
        student.eval()
        val_losses, val_correct, val_total = [], 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device, dtype=torch.float)
                y = y.to(device, dtype=torch.long)
                logits = student(X)
                val_losses.append(ce_fn(logits, y).item())
                val_correct += (torch.argmax(logits, 1) == y).sum().item()
                val_total += y.numel()
        val_loss = float(np.mean(val_losses))
        val_acc = val_correct / max(val_total, 1)

        history_rows.append({
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "kd_loss": float(np.mean(kd_losses)),
            "ce_loss": float(np.mean(ce_losses)),
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        early_stop(val_loss, student)
        bar.set_postfix(
            train=f"{np.mean(train_losses):.4f}",
            kd=f"{np.mean(kd_losses):.4f}",
            ce=f"{np.mean(ce_losses):.4f}",
            val=f"{val_loss:.4f}",
            acc=f"{val_acc:.4f}",
        )
        if early_stop.early_stop:
            tqdm.write(f"  Early stop at epoch {epoch} (val_loss {val_loss:.4f})")
            break

    if history_rows:
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_rows[0].keys())
            writer.writeheader()
            writer.writerows(history_rows)


def evaluate_fold(model, test_loader, device):
    model.eval()
    y_true_all, y_pred_all, pid_all = [], [], []
    with torch.no_grad():
        for X, y, pid in test_loader:
            X = X.to(device, dtype=torch.float)
            logits = model(X)
            preds = torch.argmax(logits, 1).cpu().numpy()
            y_true_all.extend(y.numpy().tolist())
            y_pred_all.extend(preds.tolist())
            pid_all.extend(list(pid))

    y_true = np.array(y_true_all)
    y_pred = np.array(y_pred_all)
    pids = np.array(pid_all)

    results = []
    for current in np.unique(pids):
        mask = pids == current
        results.append(classification_scores(y_true[mask], y_pred[mask]))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    print(f"Device: {device}")

    if args.no_augmentation:
        print("WARNING: --no-augmentation passed to the online-KD script. With "
              "augmentation off, this run is equivalent to offline NOAUG KD but "
              "much slower. Consider using train_distill.py instead.")

    # ---- discover teacher checkpoints ----
    teacher_paths = sorted(
        glob.glob(os.path.join(args.teacher_ckpt_dir, "*tmp_fold*.pt"))
    )
    if len(teacher_paths) != 7:
        raise FileNotFoundError(
            f"Expected 7 teacher checkpoints matching '*tmp_fold*.pt' in "
            f"'{args.teacher_ckpt_dir}', found {len(teacher_paths)}:\n"
            + "\n".join(f"  {p}" for p in teacher_paths)
        )
    print(f"Teacher checkpoints ({len(teacher_paths)}):")
    for p in teacher_paths:
        print(f"  {p}")

    # ---- load data ----
    X = np.load(os.path.join(args.data_root, "X.npy"))
    Y_raw = np.load(os.path.join(args.data_root, "Y.npy"))
    P = np.load(os.path.join(args.data_root, "pid.npy"))

    le = preprocessing.LabelEncoder()
    le.fit(Y_raw)
    Y = le.transform(Y_raw).astype(np.int64)
    num_classes = int(Y.max() + 1)

    X = preprocess_adl_input(X, args.input_scale)
    print(f"X shape: {X.shape}, num_classes: {num_classes}, classes: {list(le.classes_)}")
    print(f"Input scale: {args.input_scale}")
    if args.input_scale == "ai8x":
        print("WARNING: Existing HARNet10 teacher checkpoints were trained on raw "
              "ADL inputs. Use --input-scale ai8x only with matching ai8x-scale "
              "teacher checkpoints, or for an intentional scale-ablation run.")
    print(f"Subjects: {list(np.unique(P))}")

    print(f"\nDistillation: T={args.T}, alpha={args.alpha}")
    print("\nArchitecture audit:")
    audit(build_student(args.model, num_classes=num_classes))
    print()

    # ---- prepare output dirs ----
    pathlib.Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    run_tag = f"distillonline_{args.model}_{args.input_scale}_T{args.T}_a{args.alpha}_{timestamp}"
    report_path = os.path.join(args.report_dir, f"{run_tag}.csv")
    run_args_path = os.path.join(args.ckpt_dir, f"{run_tag}_args.json")
    write_run_args(
        run_args_path,
        args,
        script=__file__,
        run_tag=run_tag,
        report_path=report_path,
        input_shape=list(X.shape),
        classes=list(le.classes_),
        teacher_paths=teacher_paths,
    )

    # ---- LOSO outer loop ----
    folds = list(LeaveOneGroupOut().split(X, Y, groups=P))
    all_results = []
    for fold_idx, (train_idxs, test_idxs) in enumerate(
        tqdm(folds, desc="Folds", unit="fold")
    ):
        X_pool, Y_pool, P_pool = X[train_idxs], Y[train_idxs], P[train_idxs]
        X_test, Y_test, P_test = X[test_idxs], Y[test_idxs], P[test_idxs]

        inner_folds = list(LeaveOneGroupOut().split(X_pool, Y_pool, groups=P_pool))
        inner_tr, inner_va = inner_folds[0]
        X_tr, Y_tr = X_pool[inner_tr], Y_pool[inner_tr]
        X_va, Y_va = X_pool[inner_va], Y_pool[inner_va]

        # ---- load teacher and KEEP IT LOADED for the whole fold ----
        tqdm.write(f"\nFold {fold_idx}: loading teacher {os.path.basename(teacher_paths[fold_idx])}")
        teacher = load_teacher(teacher_paths[fold_idx], num_classes, device)
        tqdm.write(f"Fold {fold_idx}: teacher loaded; will run on every batch alongside student.")

        class_weights = get_class_weights(Y_tr, num_classes)
        train_loader, val_loader, test_loader = make_loaders(
            X_tr, Y_tr, X_va, Y_va, X_test, Y_test, P_test, args
        )

        student = build_student(args.model, num_classes=num_classes).to(device)
        ckpt_path = os.path.join(args.ckpt_dir, f"{run_tag}_fold{fold_idx}.pt")
        history_path = os.path.join(args.ckpt_dir, f"{run_tag}_fold{fold_idx}_history.csv")
        fold_args_path = os.path.join(args.ckpt_dir, f"{run_tag}_fold{fold_idx}_args.json")
        write_run_args(
            fold_args_path,
            args,
            script=__file__,
            run_tag=run_tag,
            fold=fold_idx,
            held_out_subject=str(np.unique(P_test)[0]),
            teacher_path=teacher_paths[fold_idx],
            checkpoint_path=ckpt_path,
            history_path=history_path,
            report_path=report_path,
            input_shape=list(X.shape),
            classes=list(le.classes_),
        )

        train_one_fold(student, teacher, train_loader, val_loader, class_weights,
                       ckpt_path, history_path, args, device)

        student = build_student(args.model, num_classes=num_classes).to(device)
        student.load_state_dict(torch.load(ckpt_path, map_location=device))
        all_results.extend(evaluate_fold(student, test_loader, device))

        del teacher  # free teacher memory before next fold

    # ---- save report ----
    classification_report(all_results, report_path)

    f1s = np.array([r[3] for r in all_results])
    print(f"\nReport: {report_path}")
    print(f"Mean F1: {f1s.mean():.4f} +/- {f1s.std():.4f}")
    print(f"Per-fold F1: {[f'{x:.4f}' for x in f1s]}")


if __name__ == "__main__":
    main()
