"""
Visualize ADL samples exactly as train_from_scratch.py feeds them to the CNN.

The training script loads raw windows as (N, 300, 3), casts to float32, and
transposes to (N, 3, 300). This utility plots selected samples in that CNN
layout, with an optional panel showing the train-time augmentation pipeline.

Usage (from ssl-wearables/):
    python -m student.visualize_cnn_samples
    python -m student.visualize_cnn_samples --indices 0 10 42
    python -m student.visualize_cnn_samples --label walk --num-samples 8
    python -m student.visualize_cnn_samples --format svg
    python -m student.visualize_cnn_samples --augment --seed 7
"""
from __future__ import annotations

import argparse
import html
import random
import sys
from pathlib import Path

import numpy as np

# Make the repo root importable when running as `python -m student...`
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CHANNELS = ("x", "y", "z")
CHANNEL_COLORS = ("#1b6ca8", "#d1495b", "#2a9d8f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="data/adl_30hz_clean",
        help="Directory containing X.npy, Y.npy, and pid.npy.",
    )
    parser.add_argument(
        "--out-dir",
        default="student/plots/cnn_samples",
        help="Directory where plots are written.",
    )
    parser.add_argument(
        "--format",
        choices=["jpg", "svg"],
        default="jpg",
        help="Output image format.",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="*",
        help="Explicit sample indices to plot. Overrides --num-samples sampling.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=6,
        help="Number of samples to plot when --indices is not provided.",
    )
    parser.add_argument("--label", help="Only sample windows with this raw label.")
    parser.add_argument("--subject", help="Only sample windows from this pid.")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Also plot RandomSwitchAxis + RotationAxis output used for train batches.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate", type=float, default=30.0)
    return parser.parse_args()


def label_encode_like_sklearn(labels: np.ndarray) -> tuple[np.ndarray, dict[object, int]]:
    classes = sorted(set(labels.tolist()))
    mapping = {label: idx for idx, label in enumerate(classes)}
    encoded = np.array([mapping[label] for label in labels], dtype=np.int64)
    return encoded, mapping


def select_indices(
    y_raw: np.ndarray,
    pid: np.ndarray,
    args: argparse.Namespace,
) -> list[int]:
    if args.indices:
        return args.indices

    mask = np.ones(len(y_raw), dtype=bool)
    if args.label is not None:
        mask &= y_raw == args.label
    if args.subject is not None:
        mask &= pid == args.subject

    candidates = np.flatnonzero(mask)
    if len(candidates) == 0:
        raise ValueError("No samples match the requested --label/--subject filters.")

    rng = np.random.default_rng(args.seed)
    count = min(args.num_samples, len(candidates))
    return sorted(rng.choice(candidates, size=count, replace=False).tolist())


def to_cnn_layout(raw_sample: np.ndarray) -> np.ndarray:
    # train_from_scratch.py does this at dataset scale:
    # X = X.astype("f4"); X = np.transpose(X, (0, 2, 1))
    return raw_sample.astype("f4").T


def augment_cnn_sample(cnn_sample: np.ndarray, seed: int) -> np.ndarray:
    try:
        import torch
        from torchvision import transforms

        from sslearning.data.datautils import RandomSwitchAxis, RotationAxis
    except ImportError as exc:
        raise SystemExit(
            "--augment needs the training augmentation dependencies "
            "(torch, torchvision, transforms3d). Run without --augment for the "
            "plain CNN input view, or install the missing package in this env."
        ) from exc

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    transform = transforms.Compose([RandomSwitchAxis(), RotationAxis()])
    augmented = transform(torch.from_numpy(cnn_sample.copy()))
    if isinstance(augmented, torch.Tensor):
        augmented = augmented.detach().cpu().numpy()
    return np.asarray(augmented, dtype=np.float32)


def polyline_points(
    values: np.ndarray,
    seconds: np.ndarray,
    x0: float,
    y0: float,
    width: float,
    height: float,
    y_lim: tuple[float, float],
) -> str:
    y_min, y_max = y_lim
    points = []
    for t, value in zip(seconds, values):
        x = x0 + (float(t) / max(float(seconds[-1]), 1e-6)) * width
        y = y0 + height - ((float(value) - y_min) / (y_max - y_min)) * height
        points.append(f"{x:.1f},{y:.1f}")
    return " ".join(points)


def axis_lines(
    x0: float,
    y0: float,
    width: float,
    height: float,
    title: str,
    y_lim: tuple[float, float],
) -> list[str]:
    y_min, y_max = y_lim
    lines = [
        f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" '
        'fill="#ffffff" stroke="#d8dee6"/>',
        f'<text x="{x0}" y="{y0 - 16}" class="panel-title">{html.escape(title)}</text>',
    ]
    for i in range(6):
        frac = i / 5
        x = x0 + frac * width
        lines.append(
            f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + height}" class="grid"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{y0 + height + 22}" class="tick" text-anchor="middle">'
            f"{frac * 10:.0f}</text>"
        )
    for i in range(5):
        frac = i / 4
        y = y0 + frac * height
        value = y_max - frac * (y_max - y_min)
        lines.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + width}" y2="{y:.1f}" class="grid"/>'
        )
        lines.append(
            f'<text x="{x0 - 10}" y="{y + 4:.1f}" class="tick" text-anchor="end">'
            f"{value:.2f}</text>"
        )
    lines.append(
        f'<text x="{x0 + width / 2:.1f}" y="{y0 + height + 48}" '
        'class="axis-label" text-anchor="middle">time (s)</text>'
    )
    lines.append(
        f'<text x="{x0 - 54}" y="{y0 + height / 2:.1f}" class="axis-label" '
        'text-anchor="middle" transform="rotate(-90 '
        f"{x0 - 54} {y0 + height / 2:.1f})\">accel (g)</text>"
    )
    return lines


def draw_panel_lines(
    sample: np.ndarray,
    seconds: np.ndarray,
    x0: float,
    y0: float,
    width: float,
    height: float,
    y_lim: tuple[float, float],
    labels: tuple[str, str, str],
) -> list[str]:
    lines = []
    for channel_idx, (label, color) in enumerate(zip(labels, CHANNEL_COLORS)):
        points = polyline_points(
            sample[channel_idx],
            seconds,
            x0,
            y0,
            width,
            height,
            y_lim,
        )
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        legend_x = x0 + width - 220 + channel_idx * 72
        lines.append(
            f'<line x1="{legend_x}" y1="{y0 - 20}" x2="{legend_x + 18}" '
            f'y2="{y0 - 20}" stroke="{color}" stroke-width="2.4"/>'
        )
        lines.append(
            f'<text x="{legend_x + 24}" y="{y0 - 16}" class="legend">{html.escape(label)}</text>'
        )
    return lines


def draw_sample(
    raw_sample: np.ndarray,
    cnn_sample: np.ndarray,
    augmented_sample: np.ndarray | None,
    title: str,
    out_path: Path,
    sample_rate: float,
) -> None:
    panel_count = 3 if augmented_sample is not None else 2
    seconds = np.arange(cnn_sample.shape[1]) / sample_rate
    y_min = min(float(np.min(cnn_sample)), float(np.min(raw_sample)))
    y_max = max(float(np.max(cnn_sample)), float(np.max(raw_sample)))
    if augmented_sample is not None:
        y_min = min(y_min, float(np.min(augmented_sample)))
        y_max = max(y_max, float(np.max(augmented_sample)))
    pad = max((y_max - y_min) * 0.08, 0.05)
    y_lim = (y_min - pad, y_max + pad)
    width = 1160
    panel_height = 210
    panel_gap = 100
    x0 = 96
    y0 = 120
    plot_width = 1000
    svg_height = y0 + panel_count * panel_height + (panel_count - 1) * panel_gap + 80
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{svg_height}" viewBox="0 0 {width} {svg_height}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        ".title { font-size: 22px; font-weight: 700; fill: #1f2937; }",
        ".subtitle { font-size: 13px; fill: #5b6675; }",
        ".panel-title { font-size: 15px; font-weight: 650; fill: #263241; }",
        ".tick, .axis-label, .legend { font-size: 12px; fill: #5b6675; }",
        ".grid { stroke: #edf1f5; stroke-width: 1; }",
        "</style>",
        f'<text x="46" y="48" class="title">{html.escape(title)}</text>',
        '<text x="46" y="74" class="subtitle">'
        "Training preprocessing: X.astype('f4'), then transpose (300, 3) -> (3, 300)."
        "</text>",
    ]

    raw_as_channels = raw_sample.T
    panels = [
        (raw_as_channels, f"raw X.npy sample: shape {raw_sample.shape}", CHANNELS),
        (
            cnn_sample,
            f"CNN input tensor passed to Conv1d: shape {cnn_sample.shape}",
            ("ch0 (x)", "ch1 (y)", "ch2 (z)"),
        ),
    ]
    if augmented_sample is not None:
        panels.append(
            (
                augmented_sample,
                "train augmentation output: RandomSwitchAxis + RotationAxis",
                ("ch0", "ch1", "ch2"),
            )
        )

    for panel_idx, (sample, panel_title, labels) in enumerate(panels):
        panel_y = y0 + panel_idx * (panel_height + panel_gap)
        lines.extend(axis_lines(x0, panel_y, plot_width, panel_height, panel_title, y_lim))
        lines.extend(
            draw_panel_lines(
                sample,
                seconds,
                x0,
                panel_y,
                plot_width,
                panel_height,
                y_lim,
                labels,
            )
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))


def pixel_points(
    values: np.ndarray,
    seconds: np.ndarray,
    x0: int,
    y0: int,
    width: int,
    height: int,
    y_lim: tuple[float, float],
) -> list[tuple[int, int]]:
    y_min, y_max = y_lim
    points = []
    for t, value in zip(seconds, values):
        x = x0 + (float(t) / max(float(seconds[-1]), 1e-6)) * width
        y = y0 + height - ((float(value) - y_min) / (y_max - y_min)) * height
        points.append((round(x), round(y)))
    return points


def draw_axis_jpg(draw, font, x0, y0, width, height, title, y_lim):
    grid = (237, 241, 245)
    border = (216, 222, 230)
    text = (38, 50, 65)
    tick = (91, 102, 117)
    y_min, y_max = y_lim

    draw.rectangle((x0, y0, x0 + width, y0 + height), fill=(255, 255, 255), outline=border)
    draw.text((x0, y0 - 24), title, fill=text, font=font)
    for i in range(6):
        frac = i / 5
        x = x0 + round(frac * width)
        draw.line((x, y0, x, y0 + height), fill=grid, width=1)
        label = f"{frac * 10:.0f}"
        bbox = draw.textbbox((0, 0), label, font=font)
        draw.text((x - (bbox[2] - bbox[0]) / 2, y0 + height + 8), label, fill=tick, font=font)
    for i in range(5):
        frac = i / 4
        y = y0 + round(frac * height)
        value = y_max - frac * (y_max - y_min)
        draw.line((x0, y, x0 + width, y), fill=grid, width=1)
        label = f"{value:.2f}"
        bbox = draw.textbbox((0, 0), label, font=font)
        draw.text((x0 - 12 - (bbox[2] - bbox[0]), y - 7), label, fill=tick, font=font)
    draw.text((x0 + width / 2 - 24, y0 + height + 36), "time (s)", fill=tick, font=font)
    draw.text((x0 - 72, y0 + height / 2 - 8), "accel (g)", fill=tick, font=font)


def draw_panel_jpg(draw, font, sample, seconds, x0, y0, width, height, y_lim, labels):
    for channel_idx, (label, color) in enumerate(zip(labels, CHANNEL_COLORS)):
        rgb = hex_to_rgb(color)
        points = pixel_points(sample[channel_idx], seconds, x0, y0, width, height, y_lim)
        draw.line(points, fill=rgb, width=2, joint="curve")
        legend_x = x0 + width - 220 + channel_idx * 72
        draw.line((legend_x, y0 - 20, legend_x + 18, y0 - 20), fill=rgb, width=3)
        draw.text((legend_x + 24, y0 - 28), label, fill=(91, 102, 117), font=font)


def draw_sample_jpg(
    raw_sample: np.ndarray,
    cnn_sample: np.ndarray,
    augmented_sample: np.ndarray | None,
    title: str,
    out_path: Path,
    sample_rate: float,
) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise SystemExit("JPG output needs Pillow. Use --format svg or install pillow.") from exc

    panel_count = 3 if augmented_sample is not None else 2
    seconds = np.arange(cnn_sample.shape[1]) / sample_rate
    y_min = min(float(np.min(cnn_sample)), float(np.min(raw_sample)))
    y_max = max(float(np.max(cnn_sample)), float(np.max(raw_sample)))
    if augmented_sample is not None:
        y_min = min(y_min, float(np.min(augmented_sample)))
        y_max = max(y_max, float(np.max(augmented_sample)))
    pad = max((y_max - y_min) * 0.08, 0.05)
    y_lim = (y_min - pad, y_max + pad)

    width = 1160
    panel_height = 210
    panel_gap = 100
    x0 = 96
    y0 = 120
    plot_width = 1000
    image_height = y0 + panel_count * panel_height + (panel_count - 1) * panel_gap + 80

    image = Image.new("RGB", (width, image_height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    except OSError:
        title_font = ImageFont.load_default()
        font = ImageFont.load_default()

    draw.text((46, 42), title, fill=(31, 41, 55), font=title_font)
    draw.text(
        (46, 70),
        "Training preprocessing: X.astype('f4'), then transpose (300, 3) -> (3, 300).",
        fill=(91, 102, 117),
        font=font,
    )

    panels = [
        (raw_sample.T, f"raw X.npy sample: shape {raw_sample.shape}", CHANNELS),
        (
            cnn_sample,
            f"CNN input tensor passed to Conv1d: shape {cnn_sample.shape}",
            ("ch0 (x)", "ch1 (y)", "ch2 (z)"),
        ),
    ]
    if augmented_sample is not None:
        panels.append(
            (
                augmented_sample,
                "train augmentation output: RandomSwitchAxis + RotationAxis",
                ("ch0", "ch1", "ch2"),
            )
        )

    for panel_idx, (sample, panel_title, labels) in enumerate(panels):
        panel_y = y0 + panel_idx * (panel_height + panel_gap)
        draw_axis_jpg(draw, font, x0, panel_y, plot_width, panel_height, panel_title, y_lim)
        draw_panel_jpg(draw, font, sample, seconds, x0, panel_y, plot_width, panel_height, y_lim, labels)

    image.save(out_path, quality=94, subsampling=0)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_raw = np.load(data_root / "X.npy")
    Y_raw = np.load(data_root / "Y.npy", allow_pickle=True)
    P = np.load(data_root / "pid.npy", allow_pickle=True)
    Y, label_to_id = label_encode_like_sklearn(Y_raw)

    indices = select_indices(Y_raw, P, args)
    print(f"Loaded X.npy {X_raw.shape} {X_raw.dtype}")
    print(f"CNN batch layout after train_from_scratch.py preprocessing: {(len(X_raw), 3, X_raw.shape[1])} float32")
    print(f"Label encoding: {label_to_id}")
    print(f"Plotting indices: {indices}")

    for idx in indices:
        raw_sample = X_raw[idx]
        cnn_sample = to_cnn_layout(raw_sample)
        augmented_sample = None
        if args.augment:
            augmented_sample = augment_cnn_sample(cnn_sample, seed=args.seed + idx)

        label = str(Y_raw[idx])
        subject = str(P[idx])
        title = f"idx {idx} | label {label} -> {Y[idx]} | pid {subject}"
        suffix = "_aug" if args.augment else ""
        out_path = out_dir / f"sample_{idx:04d}_{label}_{subject}{suffix}.{args.format}"
        draw = draw_sample_jpg if args.format == "jpg" else draw_sample
        draw(
            raw_sample=raw_sample,
            cnn_sample=cnn_sample,
            augmented_sample=augmented_sample,
            title=title,
            out_path=out_path,
            sample_rate=args.sample_rate,
        )
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
