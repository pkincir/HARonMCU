"""
Plot per-epoch curves saved by train_distill.py.

Usage (from ssl-wearables/):
    python -m student.plot_distill_curves --per-fold
    python -m student.plot_distill_curves --smooth-window 7 --per-fold
"""
from __future__ import annotations

import argparse
import csv
import html
import math
import re
from dataclasses import dataclass
from pathlib import Path


HISTORY_RE = re.compile(
    r"^distill_(?P<model>tiny|fasttiny|fast|small|resnet)_"
    r"(?:(?P<descriptor>.+?)_)?"
    r"(?P<timestamp>\d{2}-\d{2}-\d{4}_\d{2}-\d{2}-\d{2})"
    r"(?:_(?P<run_label>.+?))?"
    r"_fold(?P<fold>\d+)(?:_[A-Za-z0-9]+)?_history\.csv$"
)

FOLD_COLORS = [
    "#1b6ca8",
    "#d1495b",
    "#2a9d8f",
    "#f4a261",
    "#6d597a",
    "#5f8f29",
    "#8f5a2a",
]

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RunKey:
    relative_dir: str
    model: str
    descriptor: str
    timestamp: str

    @property
    def label(self) -> str:
        prefix = f"{self.relative_dir}/" if self.relative_dir else ""
        middle = f"_{self.descriptor}" if self.descriptor else ""
        return f"{prefix}distill_{self.model}{middle}_{self.timestamp}"

    @property
    def stem(self) -> str:
        safe_dir = self.relative_dir.replace("/", "__")
        prefix = f"{safe_dir}__" if safe_dir else ""
        middle = f"_{self.descriptor}" if self.descriptor else ""
        return f"{prefix}distill_{self.model}{middle}_{self.timestamp}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-root", default="student/checkpoints")
    parser.add_argument("--out-dir", default="student/plots/distill_curves")
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--per-fold", action="store_true")
    return parser.parse_args()


def read_history(path: Path) -> list[dict[str, float]]:
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            parsed = {}
            for key, value in row.items():
                if value is None or value == "":
                    continue
                try:
                    parsed[key] = float(value)
                except ValueError:
                    continue
            rows.append(parsed)
    return rows


def discover_runs(root: Path) -> dict[RunKey, dict[int, list[dict[str, float]]]]:
    runs: dict[RunKey, dict[int, list[dict[str, float]]]] = {}
    for path in sorted(root.rglob("distill_*_history.csv")):
        match = HISTORY_RE.match(path.name)
        if not match:
            continue
        relative_dir = str(path.parent.relative_to(root))
        if relative_dir == ".":
            relative_dir = ""
        descriptor = "_".join(
            part for part in (match.group("descriptor"), match.group("run_label")) if part
        )
        key = RunKey(
            relative_dir=relative_dir,
            model=match.group("model"),
            descriptor=descriptor,
            timestamp=match.group("timestamp"),
        )
        runs.setdefault(key, {})[int(match.group("fold"))] = read_history(path)
    return runs


def metric_values(rows: list[dict[str, float]], metric: str) -> list[float]:
    return [row[metric] for row in rows if metric in row and math.isfinite(row[metric])]


def has_metric(folds: dict[int, list[dict[str, float]]], metric: str) -> bool:
    return any(metric in row for rows in folds.values() for row in rows)


def loss_scale(values: list[float]) -> tuple[float, float]:
    max_value = max(values) if values else 1.0
    if max_value <= 0.0:
        max_value = 1.0
    return 0.0, max_value * 1.2


def smoothed_rows(rows: list[dict[str, float]], metrics: list[str], window: int):
    if window <= 1:
        return [dict(row) for row in rows]
    radius = window // 2
    output = []
    for idx, row in enumerate(rows):
        smoothed = dict(row)
        neighborhood = rows[max(0, idx - radius): min(len(rows), idx + radius + 1)]
        for metric in metrics:
            values = metric_values(neighborhood, metric)
            if values:
                smoothed[metric] = sum(values) / len(values)
        output.append(smoothed)
    return output


def points_for(
    rows: list[dict[str, float]],
    metric: str,
    x0: float,
    y0: float,
    width: float,
    height: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> str:
    pts = []
    for row in rows:
        if metric not in row:
            continue
        x = x0 + (row["epoch"] / max(x_max, 1.0)) * width
        y = y0 + height - ((row[metric] - y_min) / (y_max - y_min)) * height
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def axis_svg(x0, y0, width, height, title, x_max, y_min, y_max) -> list[str]:
    lines = [
        f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" '
        'fill="#ffffff" stroke="#d8dee6"/>',
        f'<text x="{x0}" y="{y0 - 14}" class="panel-title">{html.escape(title)}</text>',
    ]
    for i in range(5):
        frac = i / 4
        x = x0 + frac * width
        epoch = frac * x_max
        lines.append(
            f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + height}" class="grid"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{y0 + height + 22}" '
            f'class="tick" text-anchor="middle">{epoch:.0f}</text>'
        )
        y = y0 + frac * height
        value = y_max - frac * (y_max - y_min)
        lines.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + width}" y2="{y:.1f}" class="grid"/>'
        )
        lines.append(
            f'<text x="{x0 - 10}" y="{y + 4:.1f}" '
            f'class="tick" text-anchor="end">{value:.2f}</text>'
        )
    lines.append(
        f'<text x="{x0 + width / 2:.1f}" y="{y0 + height + 48}" '
        'class="axis-label" text-anchor="middle">epoch</text>'
    )
    return lines


def add_polyline(lines, rows, metric, css_class, color, x0, y0, width, height, x_max, y_min, y_max):
    pts = points_for(rows, metric, x0, y0, width, height, x_max, y_min, y_max)
    if pts:
        lines.append(f'<polyline points="{pts}" class="{css_class}" stroke="{color}"/>')


def render_svg(key: RunKey, folds: dict[int, list[dict[str, float]]], smooth_window: int,
               title_suffix: str = "") -> str:
    all_rows = [row for rows in folds.values() for row in rows]
    max_epoch = max(row["epoch"] for row in all_rows)
    loss_metrics = [
        metric
        for metric in ("train_loss", "kd_loss", "ce_loss", "val_loss", "test_loss")
        if has_metric(folds, metric)
    ]
    acc_metrics = [metric for metric in ("val_acc", "test_acc") if has_metric(folds, metric)]
    f1_metrics = [metric for metric in ("val_f1", "test_f1") if has_metric(folds, metric)]
    bal_metrics = [
        metric
        for metric in ("val_balanced_acc", "test_balanced_acc")
        if has_metric(folds, metric)
    ]
    all_metrics = loss_metrics + acc_metrics + f1_metrics + bal_metrics

    loss_min, loss_max = loss_scale(
        [value for metric in loss_metrics for value in metric_values(all_rows, metric)]
    )
    metric_min, metric_max = 0.0, 1.0

    width, height = 1360, 1040
    left_x, right_x = 92, 735
    top_y, bottom_y = 130, 585
    panel_w, panel_h = 520, 320
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        ".title { font-size: 23px; font-weight: 700; fill: #1f2937; }",
        ".subtitle { font-size: 13px; fill: #5b6675; }",
        ".panel-title { font-size: 16px; font-weight: 650; fill: #263241; }",
        ".tick, .axis-label, .legend { font-size: 12px; fill: #5b6675; }",
        ".grid { stroke: #edf1f5; stroke-width: 1; }",
        ".raw { fill: none; stroke-width: 1.1; opacity: 0.18; }",
        ".smooth { fill: none; stroke-width: 2.35; opacity: 0.92; }",
        ".kd { stroke-dasharray: 8 4; }",
        ".ce { stroke-dasharray: 2 4; }",
        ".test { stroke-dasharray: 2 5; }",
        "</style>",
        f'<text x="46" y="48" class="title">{html.escape(key.label + title_suffix)}</text>',
        '<text x="46" y="75" class="subtitle">'
        f"Faint lines: raw per-epoch values. Strong lines: moving average, window={smooth_window}. "
        f"Folds present: {', '.join(str(f) for f in sorted(folds))}."
        "</text>",
    ]
    lines.extend(axis_svg(left_x, top_y, panel_w, panel_h, "Loss Components", max_epoch, loss_min, loss_max))
    lines.extend(axis_svg(right_x, top_y, panel_w, panel_h, "Accuracy", max_epoch, metric_min, metric_max))
    lines.extend(axis_svg(left_x, bottom_y, panel_w, panel_h, "F1", max_epoch, metric_min, metric_max))
    lines.extend(axis_svg(right_x, bottom_y, panel_w, panel_h, "Balanced Accuracy", max_epoch, metric_min, metric_max))

    for fold, rows in sorted(folds.items()):
        color = FOLD_COLORS[fold % len(FOLD_COLORS)]
        smooth = smoothed_rows(rows, all_metrics, smooth_window)
        for metric in loss_metrics:
            cls = "kd" if metric == "kd_loss" else "ce" if metric == "ce_loss" else "test" if metric.startswith("test_") else ""
            add_polyline(lines, rows, metric, f"raw {cls}", color, left_x, top_y, panel_w, panel_h, max_epoch, loss_min, loss_max)
            add_polyline(lines, smooth, metric, f"smooth {cls}", color, left_x, top_y, panel_w, panel_h, max_epoch, loss_min, loss_max)
        for metric in acc_metrics:
            cls = "test" if metric.startswith("test_") else ""
            add_polyline(lines, rows, metric, f"raw {cls}", color, right_x, top_y, panel_w, panel_h, max_epoch, metric_min, metric_max)
            add_polyline(lines, smooth, metric, f"smooth {cls}", color, right_x, top_y, panel_w, panel_h, max_epoch, metric_min, metric_max)
        for metric in f1_metrics:
            cls = "test" if metric.startswith("test_") else ""
            add_polyline(lines, rows, metric, f"raw {cls}", color, left_x, bottom_y, panel_w, panel_h, max_epoch, metric_min, metric_max)
            add_polyline(lines, smooth, metric, f"smooth {cls}", color, left_x, bottom_y, panel_w, panel_h, max_epoch, metric_min, metric_max)
        for metric in bal_metrics:
            cls = "test" if metric.startswith("test_") else ""
            add_polyline(lines, rows, metric, f"raw {cls}", color, right_x, bottom_y, panel_w, panel_h, max_epoch, metric_min, metric_max)
            add_polyline(lines, smooth, metric, f"smooth {cls}", color, right_x, bottom_y, panel_w, panel_h, max_epoch, metric_min, metric_max)

    legend_x, legend_y = 92, 970
    for idx, fold in enumerate(sorted(folds)):
        x = legend_x + idx * 132
        color = FOLD_COLORS[fold % len(FOLD_COLORS)]
        lines.append(
            f'<line x1="{x}" y1="{legend_y}" x2="{x + 26}" y2="{legend_y}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        lines.append(f'<text x="{x + 34}" y="{legend_y + 4}" class="legend">fold {fold}</text>')

    sample_x, sample_y = 930, 970
    samples = [("solid", ""), ("test", "test"), ("kd", "kd_loss"), ("ce", "ce_loss")]
    for idx, (cls, label) in enumerate(samples):
        x = sample_x + idx * 105
        lines.append(
            f'<line x1="{x}" y1="{sample_y}" x2="{x + 32}" y2="{sample_y}" '
            f'class="smooth {cls}" stroke="#263241"/>'
        )
        lines.append(f'<text x="{x + 40}" y="{sample_y + 4}" class="legend">{label or "val/train"}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def write_index(out_dir: Path, title: str, written: list[tuple[str, str]]) -> None:
    items = "\n".join(
        f'<li><a href="{html.escape(filename)}">{html.escape(label)}</a></li>'
        for label, filename in sorted(written)
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #1f2937; }}
    h1 {{ font-size: 28px; margin-bottom: 8px; }}
    p {{ color: #5b6675; }}
    li {{ margin: 8px 0; }}
    a {{ color: #1b6ca8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p>Generated from train_distill.py history CSVs.</p>
  <ul>
    {items}
  </ul>
</body>
</html>
"""
    (out_dir / "index.html").write_text(page)


def main() -> None:
    args = parse_args()
    history_root = Path(args.history_root)
    if not history_root.exists():
        fallback = HERE / "checkpoints"
        if args.history_root == "student/checkpoints" and fallback.exists():
            history_root = fallback

    out_dir = Path(args.out_dir)
    if args.out_dir == "student/plots/distill_curves":
        out_dir = HERE / "plots" / "distill_curves"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(history_root)
    if not runs:
        raise SystemExit(f"No distill history CSVs found under {history_root}")

    written = []
    per_fold_written = []
    per_fold_dir = out_dir / "per_fold"
    for key, folds in sorted(runs.items(), key=lambda item: item[0].label):
        filename = f"{key.stem}.svg"
        (out_dir / filename).write_text(render_svg(key, folds, args.smooth_window))
        written.append((key.label, filename))
        if args.per_fold:
            per_fold_dir.mkdir(parents=True, exist_ok=True)
            for fold, rows in sorted(folds.items()):
                fold_filename = f"{key.stem}_fold{fold}.svg"
                fold_label = f"{key.label} fold {fold}"
                (per_fold_dir / fold_filename).write_text(
                    render_svg(key, {fold: rows}, args.smooth_window, title_suffix=f" fold {fold}")
                )
                per_fold_written.append((fold_label, fold_filename))

    write_index(out_dir, "Distillation Training Curves", written)
    if args.per_fold:
        write_index(per_fold_dir, "Distillation Per-Fold Training Curves", per_fold_written)
    print(f"Wrote {len(written)} SVG plots to {out_dir}")
    if args.per_fold:
        print(f"Wrote {len(per_fold_written)} per-fold SVG plots to {per_fold_dir}")
        print(f"Per-fold index: {per_fold_dir / 'index.html'}")
    print(f"Index: {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
