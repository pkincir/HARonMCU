"""
Self-supervised MTL pretraining for the new teacher architectures.

This is a small, explicit-CLI counterpart to the repo's hydra-based mtl.py. It
reuses the existing SSL_dataset pretext machinery but swaps in the teacher
encoders from student.teachers:

    raw (B, 3, 300) -> teacher.encode(...) -> four binary SSL heads

The saved checkpoint includes:
    - mtl_state_dict: full SSL model, including pretext heads
    - encoder_state_dict: teacher encoder/body weights with the supervised head
      removed, intended for later WISDM fine-tuning

Example, from ssl-wearables/:

    python -m student.train_teacher_ssl_mtl --model isplinception \
      --ssl-root ../dataset/ssl/ssl_capture_24 \
      --batch-subject-num 2 --num-sample-per-subject 256 \
      --num-epoch 100 --patience 10 --run-label cap24_b2_s256
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sslearning.data.data_loader import SSL_dataset, subject_collate, worker_init_fn
from sslearning.data.datautils import RandomSwitchAxisTimeSeries, RotationAxisTimeSeries

from student.teachers import TEACHER_REGISTRY, build_teacher


TAG_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
TASKS = ("time_reversal", "scale", "permutation", "time_warped")


class TeacherMTL(nn.Module):
    """Teacher encoder with four binary pretext heads."""

    def __init__(self, teacher_name: str, input_len: int = 300):
        super().__init__()
        self.encoder = build_teacher(
            teacher_name, num_classes=2, input_len=input_len
        )
        feature_dim = self.encoder.head.in_features
        self.aot_h = nn.Linear(feature_dim, 2)
        self.scale_h = nn.Linear(feature_dim, 2)
        self.permute_h = nn.Linear(feature_dim, 2)
        self.time_w_h = nn.Linear(feature_dim, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        z = self.encoder.encode(x)
        return (
            self.aot_h(z),
            self.scale_h(z),
            self.permute_h(z),
            self.time_w_h(z),
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(TEACHER_REGISTRY), required=True)
    p.add_argument("--ssl-root", default="../dataset/ssl/ssl_capture_24",
                   help="Root with data/train and data/test subdirectories.")
    p.add_argument("--train-data-root", default=None)
    p.add_argument("--test-data-root", default=None)
    p.add_argument("--train-file-list", default=None)
    p.add_argument("--test-file-list", default=None)
    p.add_argument("--ckpt-dir", default="student/checkpoints/teacher_ssl_mtl")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--run-label", default="")

    p.add_argument("--tasks", default="all",
                   help="Comma-separated subset of time_reversal,scale,"
                        "permutation,time_warped, or 'all'.")
    p.add_argument("--positive-ratio", type=float, default=0.5)
    p.add_argument("--augmentation", choices=["all", "axis", "rotation", "none"],
                   default="all")
    p.add_argument("--shuffle-labels", action="store_true",
                   help="Shuffle generated pretext windows within a subject, "
                        "matching SSL_dataset's optional shuffle path.")

    p.add_argument("--batch-subject-num", type=int, default=2,
                   help="Number of subject files sampled per optimizer step.")
    p.add_argument("--num-sample-per-subject", type=int, default=256,
                   help="Windows sampled from each subject per optimizer step.")
    p.add_argument("--sample-rate", type=int, default=30)
    p.add_argument("--epoch-len", type=int, default=10)
    p.add_argument("--ratio2keep", type=float, default=1.0)
    p.add_argument("--weighted-sample", action=argparse.BooleanOptionalAction,
                   default=True)

    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size-note", default="",
                   help="Optional free-form note saved in args JSON.")
    p.add_argument("--num-epoch", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"],
                   default="auto")
    return p.parse_args()


def select_device(spec: str) -> str:
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clean_tag_component(value: str) -> str:
    return TAG_SAFE_RE.sub("-", value.strip()).strip("-")


def parse_tasks(spec: str) -> set[str]:
    if spec == "all":
        return set(TASKS)
    tasks = {item.strip() for item in spec.split(",") if item.strip()}
    unknown = tasks - set(TASKS)
    if unknown:
        raise ValueError(f"Unknown SSL task(s): {sorted(unknown)}")
    if not tasks:
        raise ValueError("At least one SSL task must be enabled")
    return tasks


def build_ssl_cfg(args: argparse.Namespace) -> SimpleNamespace:
    enabled = parse_tasks(args.tasks)
    return SimpleNamespace(
        data=SimpleNamespace(
            ratio2keep=args.ratio2keep,
            weighted_sample=args.weighted_sample,
            data_name="ssl_capture24",
        ),
        dataloader=SimpleNamespace(
            num_sample_per_subject=args.num_sample_per_subject,
            sample_rate=args.sample_rate,
            epoch_len=args.epoch_len,
        ),
        task=SimpleNamespace(
            time_reversal="time_reversal" in enabled,
            scale="scale" in enabled,
            permutation="permutation" in enabled,
            time_warped="time_warped" in enabled,
            positive_ratio=args.positive_ratio,
        ),
    )


def resolve_paths(args: argparse.Namespace) -> None:
    ssl_root = pathlib.Path(args.ssl_root)
    train_root = pathlib.Path(args.train_data_root) if args.train_data_root else ssl_root / "data" / "train"
    test_root = pathlib.Path(args.test_data_root) if args.test_data_root else ssl_root / "data" / "test"
    args.train_data_root = str(train_root)
    args.test_data_root = str(test_root)
    args.train_file_list = args.train_file_list or str(train_root / "file_list.csv")
    args.test_file_list = args.test_file_list or str(test_root / "file_list.csv")


def make_transform(name: str):
    if name == "all":
        return transforms.Compose([RandomSwitchAxisTimeSeries(), RotationAxisTimeSeries()])
    if name == "axis":
        return RandomSwitchAxisTimeSeries()
    if name == "rotation":
        return RotationAxisTimeSeries()
    return None


def ensure_local_file_list(file_list_path: str, data_root: str) -> None:
    """Create or refresh file_list.csv when it points at another machine."""
    path = pathlib.Path(file_list_path)
    needs_refresh = not path.exists()
    if not needs_refresh:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            first = next(reader, None)
        if first is None or not pathlib.Path(first["file_list"]).exists():
            needs_refresh = True

    if not needs_refresh:
        return

    npy_files = sorted(pathlib.Path(data_root).glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {data_root}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file_list"])
        writer.writeheader()
        for npy_path in npy_files:
            writer.writerow({"file_list": str(npy_path.resolve())})
    print(f"Refreshed file list: {path} ({len(npy_files)} files)")


def make_loaders(args: argparse.Namespace, cfg: SimpleNamespace):
    ensure_local_file_list(args.train_file_list, args.train_data_root)
    ensure_local_file_list(args.test_file_list, args.test_data_root)
    train_ds = SSL_dataset(
        args.train_data_root,
        args.train_file_list,
        cfg,
        transform=make_transform(args.augmentation),
        shuffle=args.shuffle_labels,
        is_epoch_data=False,
    )
    val_ds = SSL_dataset(
        args.test_data_root,
        args.test_file_list,
        cfg,
        transform=None,
        shuffle=False,
        is_epoch_data=False,
    )
    pin = args.device == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_subject_num,
        collate_fn=subject_collate,
        shuffle=True,
        pin_memory=pin,
        worker_init_fn=worker_init_fn,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_subject_num,
        collate_fn=subject_collate,
        shuffle=False,
        pin_memory=pin,
        worker_init_fn=worker_init_fn,
        num_workers=args.num_workers,
    )
    return train_loader, val_loader


def enabled_task_items(cfg: SimpleNamespace, outputs: tuple[torch.Tensor, ...],
                       targets: tuple[torch.Tensor, ...]):
    names = TASKS
    enabled = (
        cfg.task.time_reversal,
        cfg.task.scale,
        cfg.task.permutation,
        cfg.task.time_warped,
    )
    return [
        (name, out, target)
        for name, is_enabled, out, target in zip(names, enabled, outputs, targets)
        if is_enabled
    ]


def compute_loss_and_acc(
    cfg: SimpleNamespace,
    outputs: tuple[torch.Tensor, ...],
    targets: tuple[torch.Tensor, ...],
    loss_fn: nn.Module,
) -> tuple[torch.Tensor, dict[str, float]]:
    items = enabled_task_items(cfg, outputs, targets)
    losses = []
    accs = {}
    for name, out, target in items:
        losses.append(loss_fn(out, target))
        pred = torch.argmax(out, dim=1)
        accs[f"{name}_acc"] = float((pred == target).float().mean().detach().cpu())
    total = sum(losses) / len(losses)
    accs["avg_acc"] = float(np.mean(list(accs.values()))) if accs else 0.0
    return total, accs


def run_epoch(model, loader, cfg, optimizer, device: str, train: bool) -> dict:
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    rows = []
    for batch in tqdm(loader, desc="train" if train else "val", leave=False):
        x, aot_y, scale_y, permute_y, time_w_y = batch
        x = x.to(device, dtype=torch.float)
        targets = (
            aot_y.to(device, dtype=torch.long),
            scale_y.to(device, dtype=torch.long),
            permute_y.to(device, dtype=torch.long),
            time_w_y.to(device, dtype=torch.long),
        )
        with torch.set_grad_enabled(train):
            outputs = model(x)
            loss, accs = compute_loss_and_acc(cfg, outputs, targets, loss_fn)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        row = {"loss": float(loss.detach().cpu()), **accs}
        rows.append(row)
    if not rows:
        return {"loss": float("nan"), "avg_acc": float("nan")}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def encoder_state_without_head(model: TeacherMTL) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu()
        for key, value in model.encoder.state_dict().items()
        if not key.startswith("head.")
    }


def save_checkpoint(path: str, model: TeacherMTL, args: argparse.Namespace,
                    cfg: SimpleNamespace, epoch: int, val_loss: float) -> None:
    torch.save(
        {
            "arch": args.model,
            "epoch": epoch,
            "val_loss": val_loss,
            "args": vars(args),
            "tasks": {
                "time_reversal": cfg.task.time_reversal,
                "scale": cfg.task.scale,
                "permutation": cfg.task.permutation,
                "time_warped": cfg.task.time_warped,
            },
            "mtl_state_dict": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
            "encoder_state_dict": encoder_state_without_head(model),
        },
        path,
    )


def write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def write_history(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    resolve_paths(args)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    args.device = device

    cfg = build_ssl_cfg(args)
    pathlib.Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.report_dir).mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    run_tag = (
        f"ssl_mtl_{args.model}_cap24_tasks-{clean_tag_component(args.tasks)}_"
        f"bs{args.batch_subject_num}_n{args.num_sample_per_subject}_seed{args.seed}_"
        f"{timestamp}"
    )
    if args.run_label:
        run_tag = f"{run_tag}_{clean_tag_component(args.run_label)}"

    ckpt_path = os.path.join(args.ckpt_dir, f"{run_tag}.pt")
    args_path = os.path.join(args.ckpt_dir, f"{run_tag}_args.json")
    history_path = os.path.join(args.report_dir, f"{run_tag}_history.csv")
    summary_path = os.path.join(args.report_dir, f"{run_tag}_summary.json")

    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Train root: {args.train_data_root}")
    print(f"Val root: {args.test_data_root}")
    print(f"Tasks: {args.tasks}")
    print(
        "True batch size: "
        f"{args.batch_subject_num * args.num_sample_per_subject} windows "
        f"({args.batch_subject_num} subjects x {args.num_sample_per_subject})"
    )
    print(f"Checkpoint: {ckpt_path}")

    write_json(
        args_path,
        {
            "args": vars(args),
            "checkpoint": ckpt_path,
            "history": history_path,
            "summary": summary_path,
        },
    )

    train_loader, val_loader = make_loaders(args, cfg)
    model = TeacherMTL(
        args.model,
        input_len=args.sample_rate * args.epoch_len,
    ).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {params:,}")

    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_loss = float("inf")
    stale_epochs = 0
    history_rows = []
    for epoch in tqdm(range(args.num_epoch), desc="epochs", unit="epoch"):
        train_stats = run_epoch(model, train_loader, cfg, optimizer, device, train=True)
        val_stats = run_epoch(model, val_loader, cfg, optimizer, device, train=False)
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": v for k, v in val_stats.items()},
        }
        history_rows.append(row)
        write_history(history_path, history_rows)

        val_loss = val_stats["loss"]
        print(
            f"epoch={epoch} train_loss={train_stats['loss']:.4f} "
            f"val_loss={val_loss:.4f} val_avg_acc={val_stats['avg_acc']:.4f}"
        )
        if val_loss < best_loss:
            best_loss = val_loss
            stale_epochs = 0
            save_checkpoint(ckpt_path, model, args, cfg, epoch, val_loss)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    write_json(
        summary_path,
        {
            "run_tag": run_tag,
            "checkpoint": ckpt_path,
            "history": history_path,
            "best_val_loss": best_loss,
            "epochs_run": len(history_rows),
            "args": vars(args),
        },
    )
    print(f"Best val loss: {best_loss:.4f}")
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved history: {history_path}")


if __name__ == "__main__":
    main()
