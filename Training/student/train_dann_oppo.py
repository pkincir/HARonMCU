"""
Train Tiny/Small/ResNet students on OPPO with domain-adversarial training.

This is a LOSO subject-generalization experiment for Opportunity/OPPO. The
activity classifier is trained on labelled source subjects, while a domain head
tries to predict the source subject from the learned feature vector through a
gradient-reversal layer. The held-out test subject is never used, labelled or
unlabelled, so the protocol remains comparable to the paper's subject-wise
evaluation.

Usage (from ssl-wearables/):
    python -m student.train_dann_oppo --model tiny --input-scale ai8x
    python -m student.train_dann_oppo --model small --domain-weight 0.05
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import metrics
from sklearn import preprocessing
from sklearn.model_selection import LeaveOneGroupOut
from torch.autograd import Function
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sslearning.data.data_loader import NormalDataset
from sslearning.data.datautils import RandomSwitchAxis, RotationAxis
from sslearning.pytorchtools import EarlyStopping

from student.models import audit, build_student
from student.train_from_scratch import (
    augmentation_tag,
    clean_tag_component,
    default_input_range_g,
    evaluate_loader,
    get_class_weights,
    label_to_str,
    preprocess_input,
    select_device,
    split_train_val,
    validation_tag,
    write_confusions,
    write_csv,
    write_run_args,
)


class GradientReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, coeff: float) -> torch.Tensor:
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.coeff * grad_output, None


def grad_reverse(x: torch.Tensor, coeff: float) -> torch.Tensor:
    return GradientReverse.apply(x, coeff)


class DANNStudent(nn.Module):
    def __init__(self, student: nn.Module, num_domains: int, domain_hidden: int = 64):
        super().__init__()
        self.features = student.features
        self.classifier = student.classifier
        feature_dim = self.classifier.in_features
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, domain_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(domain_hidden, num_domains),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return torch.flatten(h, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.extract_features(x)
        return self.classifier(h)

    def forward_dann(self, x: torch.Tensor, grl_coeff: float):
        h = self.extract_features(x)
        class_logits = self.classifier(h)
        domain_logits = self.domain_classifier(grad_reverse(h, grl_coeff))
        return class_logits, domain_logits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["tiny", "fast", "fasttiny", "small", "resnet"],
                   default="tiny")
    p.add_argument("--data-root", default="../dataset/downstream/oppo_33hz_w10_o5",
                   help="OPPO directory containing X.npy, Y.npy, pid.npy")
    p.add_argument("--channel-axis", choices=["auto", "first", "last"], default="auto")
    p.add_argument("--input-scale", choices=["raw", "ai8x"], default="ai8x")
    p.add_argument("--input-range-g", type=float, default=None,
                   help="Defaults to 3.0g for OPPO.")
    p.add_argument("--class-weighting", choices=["inverse", "none"], default="inverse",
                   help="Activity CE weighting. 'inverse' matches the baseline; "
                        "'none' helps test whether rare-class overweighting causes collapse.")
    p.add_argument("--domain-weight", type=float, default=0.1,
                   help="Multiplier for the domain-adversarial loss.")
    p.add_argument("--grl-lambda", type=float, default=1.0,
                   help="Maximum gradient-reversal coefficient.")
    p.add_argument("--grl-schedule", choices=["sigmoid", "constant"], default="sigmoid")
    p.add_argument("--domain-hidden", type=int, default=64)
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--ckpt-dir", default="student/checkpoints")
    p.add_argument("--run-label", default="")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--num-epoch", type=int, default=200)
    p.add_argument("--patience", type=int, default=5,
                   help="Paper used patience 5 for downstream early stopping.")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augmentation", action="store_true")
    p.add_argument("--val-policy", choices=["inner-first", "fixed-subject"],
                   default="inner-first")
    p.add_argument("--val-subject", default="1")
    p.add_argument("--val-fallback-subject", default="2")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def grl_coeff_for_epoch(epoch: int, num_epoch: int, args: argparse.Namespace) -> float:
    if args.grl_schedule == "constant":
        return args.grl_lambda
    progress = epoch / max(num_epoch - 1, 1)
    return float(args.grl_lambda * (2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0))


def make_loaders(X_train, Y_train, D_train, X_val, Y_val, X_test, Y_test, P_test,
                 args: argparse.Namespace):
    augment = None
    if not args.no_augmentation:
        augment = transforms.Compose([RandomSwitchAxis(), RotationAxis()])

    train_ds = NormalDataset(X_train, Y_train, pid=D_train, name="train",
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


def train_one_fold(model, train_loader, val_loader, class_weights, ckpt_path,
                   history_path, args, device, test_loader=None):
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    if args.class_weighting == "inverse":
        activity_weight = torch.FloatTensor(class_weights).to(device)
    else:
        activity_weight = None
    activity_loss_fn = nn.CrossEntropyLoss(weight=activity_weight)
    domain_loss_fn = nn.CrossEntropyLoss()
    early_stop = EarlyStopping(patience=args.patience, path=ckpt_path,
                               verbose=False)
    history_rows = []

    bar = tqdm(range(args.num_epoch), desc="Epochs", unit="epoch", leave=False)
    for epoch in bar:
        model.train()
        class_losses, domain_losses, total_losses, domain_correct, domain_total = [], [], [], 0, 0
        grl_coeff = grl_coeff_for_epoch(epoch, args.num_epoch, args)

        for X, y, domain_y in train_loader:
            X = X.to(device, dtype=torch.float)
            y = y.to(device, dtype=torch.long)
            domain_y = domain_y.to(device, dtype=torch.long)

            class_logits, domain_logits = model.forward_dann(X, grl_coeff)
            class_loss = activity_loss_fn(class_logits, y)
            domain_loss = domain_loss_fn(domain_logits, domain_y)
            loss = class_loss + args.domain_weight * domain_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            class_losses.append(class_loss.item())
            domain_losses.append(domain_loss.item())
            total_losses.append(loss.item())
            domain_correct += (torch.argmax(domain_logits, 1) == domain_y).sum().item()
            domain_total += domain_y.numel()

        val_stats = evaluate_loader(model, val_loader, activity_loss_fn, device)
        test_stats = evaluate_loader(model, test_loader, activity_loss_fn, device) if test_loader else None

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(total_losses)),
            "train_class_loss": float(np.mean(class_losses)),
            "train_domain_loss": float(np.mean(domain_losses)),
            "train_domain_acc": float(domain_correct / max(domain_total, 1)),
            "grl_coeff": grl_coeff,
            "domain_weight": args.domain_weight,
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

        early_stop(val_stats["loss"], model)
        bar.set_postfix(
            loss=f"{np.mean(total_losses):.4f}",
            dom_acc=f"{row['train_domain_acc']:.3f}",
            val_loss=f"{val_stats['loss']:.4f}",
            val_f1=f"{val_stats['macro_f1']:.3f}",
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
        return min(history_rows, key=lambda row: row["val_loss"])
    return None


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    input_range_g = args.input_range_g if args.input_range_g is not None else default_input_range_g("oppo")
    print(f"Device: {device}")

    X = np.load(os.path.join(args.data_root, "X.npy"))
    Y_raw = np.load(os.path.join(args.data_root, "Y.npy"))
    P = np.load(os.path.join(args.data_root, "pid.npy"))

    le = preprocessing.LabelEncoder()
    Y = le.fit_transform(Y_raw).astype(np.int64)
    num_classes = int(Y.max() + 1)
    class_names = [label_to_str(c) for c in le.classes_]
    X = preprocess_input(X, args.input_scale, args.channel_axis, input_range_g)

    print(f"X shape: {X.shape}, num_classes: {num_classes}, classes: {class_names}")
    print(f"Subjects: {[label_to_str(s) for s in np.unique(P)]}")
    print(f"Input scale: {args.input_scale} (range_g={input_range_g:g})")
    print(f"DANN: domain_weight={args.domain_weight}, grl_lambda={args.grl_lambda}, "
          f"schedule={args.grl_schedule}, class_weighting={args.class_weighting}")

    print("\nArchitecture audit:")
    audit(build_student(args.model, num_classes=num_classes),
          input_shape=(1, X.shape[1], X.shape[2]))
    print()

    pathlib.Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    run_tag = (
        f"dann_oppo_{args.model}_{args.input_scale}_{augmentation_tag(args)}_"
        f"{validation_tag(args)}_dw{args.domain_weight:g}_grl{args.grl_lambda:g}_"
        f"cw-{args.class_weighting}_seed{args.seed}_{timestamp}"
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
        dataset_name="oppo",
        input_range_g=input_range_g,
        input_shape=list(X.shape),
        classes=class_names,
    )

    folds = list(LeaveOneGroupOut().split(X, Y, groups=P))
    report_rows, prediction_rows, confusion_payloads = [], [], []
    for fold_idx, (train_idxs, test_idxs) in enumerate(
        tqdm(folds, desc="Folds", unit="fold")
    ):
        X_pool, Y_pool, P_pool = X[train_idxs], Y[train_idxs], P[train_idxs]
        X_test, Y_test, P_test = X[test_idxs], Y[test_idxs], P[test_idxs]

        inner_tr, inner_va, val_subject = split_train_val(P_pool, args)
        X_tr, Y_tr, P_tr = X_pool[inner_tr], Y_pool[inner_tr], P_pool[inner_tr]
        X_va, Y_va = X_pool[inner_va], Y_pool[inner_va]
        test_subject = label_to_str(np.unique(P_test)[0])
        train_subjects = sorted(label_to_str(s) for s in np.unique(P_tr))

        domain_le = preprocessing.LabelEncoder()
        D_tr = domain_le.fit_transform([label_to_str(s) for s in P_tr]).astype(np.int64)
        domain_names = [label_to_str(c) for c in domain_le.classes_]
        num_domains = len(domain_names)

        train_loader, val_loader, test_loader = make_loaders(
            X_tr, Y_tr, D_tr, X_va, Y_va, X_test, Y_test, P_test, args
        )
        class_weights = get_class_weights(Y_tr, num_classes)
        base_model = build_student(args.model, num_classes=num_classes)
        model = DANNStudent(
            base_model, num_domains=num_domains, domain_hidden=args.domain_hidden
        ).to(device)

        fold_tag = f"fold{fold_idx}_{test_subject}"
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
            val_subject=val_subject,
            train_subjects=train_subjects,
            domain_subjects=domain_names,
            n_train=int(len(Y_tr)),
            n_val=int(len(Y_va)),
            n_test=int(len(Y_test)),
            checkpoint_path=ckpt_path,
            history_path=history_path,
            report_path=report_path,
            predictions_path=predictions_path,
            confusion_path=confusion_path,
            dataset_name="oppo",
            input_range_g=input_range_g,
            input_shape=list(X.shape),
            classes=class_names,
        )

        best_epoch = train_one_fold(
            model, train_loader, val_loader, class_weights,
            ckpt_path, history_path, args, device, test_loader=test_loader
        )

        model = DANNStudent(
            build_student(args.model, num_classes=num_classes),
            num_domains=num_domains,
            domain_hidden=args.domain_hidden,
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        if args.class_weighting == "inverse":
            loss_fn = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))
        else:
            loss_fn = nn.CrossEntropyLoss()
        test_stats = evaluate_loader(model, test_loader, loss_fn, device)

        report_rows.append({
            "fold": fold_idx,
            "test_subject": test_subject,
            "val_subject": val_subject,
            "train_subjects": "|".join(train_subjects),
            "domain_subjects": "|".join(domain_names),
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
                "pid": label_to_str(pid),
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
