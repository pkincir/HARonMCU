#!/usr/bin/env python3
"""Send ADL samples to the HAR Tiny UART demo firmware."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("This script needs numpy. Install the packages in requirements-demo.txt.") from exc

try:
    import serial
except ImportError:
    serial = None


SAMPLE_BYTES = 900
DEFAULT_SAMPLES_DIR = "samples/adl_train_save_samples"
ADL_CLASSES = [
    "climb_stairs",
    "drink_glass",
    "getup_bed",
    "pour_water",
    "walk",
]
WISDM_CLASSES = [
    "catch",
    "chips",
    "clapping",
    "dribbling",
    "drinking",
    "folding",
    "jogging",
    "kicking",
    "pasta",
    "sandwich",
    "sitting",
    "soup",
    "stairs",
    "standing",
    "teeth",
    "typing",
    "walking",
    "writing",
]
PHYPHOX_DEMO_CLASSES = ["squatting", "standing", "walking"]
LABEL_SETS = {
    "adl": ADL_CLASSES,
    "wisdm": WISDM_CLASSES,
}
DEFAULT_FOLD_COUNTS = {
    "adl": 7,
    "wisdm": 5,
}
DEFAULT_FOLD_PROJECT_TEMPLATES = {
    "adl": (
        "synthed_net/"
        "har-adl-final-{model}-fold{fold}/har-adl-final-{model}-fold{fold}"
    ),
    "wisdm": (
        "synthed_net/"
        "har-wisdm-final-{model}-{variant}-fold{fold}/"
        "har-wisdm-final-{model}-{variant}-fold{fold}"
    ),
}
CLASSES = ADL_CLASSES
G_MPS2 = 9.80665


def open_serial(port_name: str, baud: int, timeout: float = 2):
    if serial is None:
        raise SystemExit("This script needs pyserial for UART I/O. Install pyserial in the active conda env.")
    return serial.Serial(port_name, baud, timeout=timeout)


@dataclass
class LivePacket:
    t: np.ndarray
    xyz: np.ndarray
    phone_ts: float
    received_at: float


@dataclass
class ReplayFrame:
    phase: str
    elapsed_s: float
    revealed_samples: int
    sample: np.ndarray


def load_sample(path: Path, index: int | None) -> np.ndarray:
    arr = np.load(path)

    if index is not None:
        arr = arr[index]
    elif arr.ndim == 3:
        arr = arr[0]

    arr = np.asarray(arr)
    if arr.shape != (3, 300):
        raise SystemExit(f"Expected sample shape (3, 300), got {arr.shape}")

    if arr.dtype.kind == "f":
        arr = np.rint(arr * 256.0 / 3.0)

    arr = np.clip(arr, -128, 127).astype(np.int8, copy=False)
    return arr


def set_classes(class_names: list[str]) -> None:
    global CLASSES  # pylint: disable=global-statement
    CLASSES = list(class_names)


def parse_ts(ts_field) -> float:
    if isinstance(ts_field, dict):
        return float(ts_field.get("now", 0.0))
    if isinstance(ts_field, (int, float)):
        return float(ts_field)
    return 0.0


def parse_phyphox_payload(payload: bytes) -> LivePacket | None:
    try:
        p = json.loads(payload)
    except json.JSONDecodeError:
        return None

    x = np.asarray(p.get("x", []), dtype=np.float32)
    y = np.asarray(p.get("y", []), dtype=np.float32)
    z = np.asarray(p.get("z", []), dtype=np.float32)
    n = min(len(x), len(y), len(z))
    if n == 0:
        return None

    t = np.asarray(p.get("t", []), dtype=np.float32)
    if len(t) < n:
        t = np.arange(n, dtype=np.float32)
    else:
        t = t[-n:]

    xyz = np.stack([x[-n:], y[-n:], z[-n:]], axis=1).astype(np.float32)
    return LivePacket(
        t=t.astype(np.float32),
        xyz=xyz,
        phone_ts=parse_ts(p.get("ts")),
        received_at=time.time(),
    )


def unit_to_g(xyz: np.ndarray, units: str) -> tuple[np.ndarray, str]:
    if units == "g":
        return xyz, "g"
    if units == "mps2":
        return xyz / G_MPS2, "mps2"

    mag = np.linalg.norm(xyz, axis=1)
    median_mag = float(np.median(mag)) if len(mag) else 0.0
    if median_mag > 3.0:
        return xyz / G_MPS2, "mps2(auto)"
    return xyz, "g(auto)"


def apply_axis_mapping(xyz: np.ndarray, order: str, signs: str) -> np.ndarray:
    order = order.lower()
    if sorted(order) != ["x", "y", "z"]:
        raise ValueError("--axis-order must be a permutation of xyz")
    if len(signs) != 3 or any(ch not in "+-" for ch in signs):
        raise ValueError("--axis-signs must contain three characters from '+-'")

    idx = [{"x": 0, "y": 1, "z": 2}[ch] for ch in order]
    out = xyz[:, idx].copy()
    sign = np.asarray([1.0 if ch == "+" else -1.0 for ch in signs], dtype=np.float32)
    return out * sign


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    kernel = np.ones(k, dtype=np.float32) / float(k)
    cols = [np.convolve(x[:, i], kernel, mode="same") for i in range(x.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def make_phyphox_uart_sample(packet: LivePacket, args: argparse.Namespace) -> tuple[np.ndarray, str]:
    t = packet.t.astype(np.float32)
    xyz = packet.xyz.astype(np.float32)

    if len(t) != len(xyz):
        n = min(len(t), len(xyz))
        t = t[-n:]
        xyz = xyz[-n:]

    order = np.argsort(t)
    t = t[order]
    xyz = xyz[order]

    if len(t) < 2:
        raise ValueError("Need at least two samples before inference")

    end_t = float(t[-1])
    start_t = end_t - float(args.window_seconds)
    keep = t >= start_t
    t = t[keep]
    xyz = xyz[keep]
    if len(t) < 2:
        raise ValueError(f"Need at least two samples in the newest {args.window_seconds:g}s")

    xyz, unit_label = unit_to_g(xyz, args.units)
    xyz = apply_axis_mapping(xyz, args.axis_order, args.axis_signs)
    xyz = moving_average(xyz, args.smooth_samples)

    target_len = int(round(args.window_seconds * args.target_hz))
    if target_len != 300:
        raise ValueError("UART firmware expects 300 samples; use 10s at 30Hz")

    target_t = np.linspace(start_t, end_t, target_len, endpoint=False, dtype=np.float32)
    resampled = np.empty((target_len, 3), dtype=np.float32)
    for axis in range(3):
        resampled[:, axis] = np.interp(target_t, t, xyz[:, axis]).astype(np.float32)

    sample_g = np.transpose(resampled, (1, 0))
    scaled = (sample_g + args.input_range_g) / (2.0 * args.input_range_g)
    scaled = np.clip(scaled, 0.0, 1.0)
    sample = np.rint((scaled - 0.5) * 256.0)
    sample = np.clip(sample, -128, 127).astype(np.int8, copy=False)
    return sample, unit_label


def emit(line: str, transcript: list[str] | None = None) -> None:
    print(line)
    if transcript is not None:
        transcript.append(line)


def read_until_ready(
    port: serial.Serial,
    timeout_s: float,
    transcript: list[str],
    verbose: bool = True,
) -> bool:
    deadline = time.monotonic() + timeout_s

    while time.monotonic() < deadline:
        line = port.readline().decode("utf-8", errors="replace").strip()
        if line:
            if verbose:
                emit(f"< {line}", transcript)
            else:
                transcript.append(f"< {line}")
        if line.startswith("READY"):
            return True

    return False


def record_serial(line: str, transcript: list[str], verbose: bool) -> None:
    if verbose:
        emit(line, transcript)
    else:
        transcript.append(line)


def parse_list_field(line: str, key: str) -> list[int] | None:
    marker = f"{key}="
    start = line.find(marker)
    if start < 0:
        return None

    start += len(marker)
    end = line.find(" ", start)
    field = line[start:] if end < 0 else line[start:end]
    try:
        return [int(item) for item in field.split(",")]
    except ValueError:
        return None


def parse_scalar_field(line: str, key: str) -> str | None:
    marker = f"{key}="
    start = line.find(marker)
    if start < 0:
        return None

    start += len(marker)
    end = line.find(" ", start)
    return line[start:] if end < 0 else line[start:end]


def parse_result_line(line: str) -> dict[str, object] | None:
    if not line.startswith("RESULT"):
        return None

    pred_text = parse_scalar_field(line, "pred")
    if pred_text is None:
        return None

    try:
        pred = int(pred_text)
    except ValueError:
        return None

    label = parse_scalar_field(line, "label")
    logits = parse_list_field(line, "logits") or []
    probs_x10pct = parse_list_field(line, "probs_x10pct") or []
    confidence = 0.0
    if 0 <= pred < len(probs_x10pct):
        confidence = probs_x10pct[pred] / 10.0

    return {
        "pred": pred,
        "label": label or f"class_{pred}",
        "logits": logits,
        "probs_x10pct": probs_x10pct,
        "confidence": confidence,
    }


def topk_summary(result: dict[str, object], k: int) -> str:
    probs = result.get("probs_x10pct")
    if not isinstance(probs, list) or not probs:
        label = str(result.get("label", "unknown"))
        return f"{label} {float(result.get('confidence', 0.0)):.1f}%"

    ranked = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)[:k]
    parts = []
    for idx, prob_x10 in ranked:
        label = CLASSES[idx] if idx < len(CLASSES) else f"class_{idx}"
        parts.append(f"{label} {prob_x10 / 10.0:.1f}%")
    return " | ".join(parts)


def live_status_line(
    frame: ReplayFrame,
    result: dict[str, object] | None,
    threshold: float,
    topk: int,
) -> str:
    prefix = f"[{frame.phase:6s} {frame.elapsed_s:6.2f}s {frame.revealed_samples:3d}/300]"
    if result is None:
        return f"{prefix} no RESULT"

    confidence = float(result.get("confidence", 0.0))
    if confidence < threshold:
        if frame.phase == "idle":
            return f"{prefix} waiting"
        return f"{prefix} waiting/conf<{threshold:.1f}%"

    return f"{prefix} {topk_summary(result, topk)}"


class LiveReplayPlotter:
    def __init__(self, args: argparse.Namespace, sample_path: Path, reference_sample: np.ndarray):
        try:
            import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
        except ImportError as exc:
            raise SystemExit(
                "Live plotting needs matplotlib. Install matplotlib in the active conda env "
                "or run without --plot-live/--plot-save."
            ) from exc

        self.args = args
        self.plt = plt
        self.scale = 1.0 if args.plot_units == "int8" else (2.0 * args.input_range_g / 256.0)
        self.unit_label = "int8" if args.plot_units == "int8" else "g"

        if args.replay_alignment == "rolling":
            self.time_axis = np.linspace(-args.window_seconds, 0.0, reference_sample.shape[1], endpoint=False)
        else:
            self.time_axis = np.linspace(0.0, args.window_seconds, reference_sample.shape[1], endpoint=False)

        y_limit = float(args.plot_y_limit)
        if y_limit <= 0:
            y_limit = max(
                1.0 if args.plot_units == "int8" else args.input_range_g,
                float(np.max(np.abs(reference_sample.astype(np.float32) * self.scale))) * 1.15,
            )

        self.plt.ion()
        self.fig, (self.ax, self.pred_ax) = self.plt.subplots(
            2,
            1,
            figsize=(11.5, 7.0),
            gridspec_kw={"height_ratios": [3.2, 1.1]},
        )
        manager = getattr(self.fig.canvas, "manager", None)
        if manager is not None and hasattr(manager, "set_window_title"):
            manager.set_window_title("HAR Live Replay")
        self.fig.suptitle(f"HAR live replay: {sample_path.name}", fontsize=13)

        colors = ["#d55e00", "#009e73", "#0072b2"]
        axis_labels = ["x", "y", "z"]
        self.lines = []
        for color, label in zip(colors, axis_labels):
            (line,) = self.ax.plot(self.time_axis, np.zeros_like(self.time_axis), lw=1.8, color=color, label=label)
            self.lines.append(line)

        self.ax.set_xlim(float(self.time_axis[0]), float(self.time_axis[-1]))
        self.ax.set_ylim(-y_limit, y_limit)
        self.ax.set_ylabel(f"accel ({self.unit_label})")
        self.ax.set_xlabel("window time (s)")
        self.ax.grid(True, alpha=0.25)
        self.ax.legend(loc="upper right", ncol=3, frameon=False)
        self.status_text = self.ax.text(
            0.02,
            0.95,
            "idle / waiting",
            transform=self.ax.transAxes,
            ha="left",
            va="top",
            fontsize=16,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )
        self.progress_text = self.ax.text(
            0.02,
            0.84,
            "",
            transform=self.ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color="#333333",
        )
        self.revealed_span = None
        self.cursor = self.ax.axvline(self.time_axis[0], color="#444444", lw=1.2, ls="--")

        self.pred_ax.set_xlim(0, 100)
        self.pred_ax.set_xlabel("probability (%)")
        self.pred_ax.grid(True, axis="x", alpha=0.25)
        self.pred_positions = np.arange(max(1, self.args.topk))
        self.pred_bars = self.pred_ax.barh(
            self.pred_positions,
            np.zeros_like(self.pred_positions, dtype=np.float32),
            color="#0072b2",
        )
        self.pred_ax.set_ylim(-0.5, len(self.pred_positions) - 0.5)
        self.pred_ax.invert_yaxis()
        self.pred_ax.set_yticks(self.pred_positions)
        self.pred_ax.set_yticklabels([""] * len(self.pred_positions))
        self.pred_wait_text = self.pred_ax.text(
            0.5,
            0.5,
            "waiting",
            ha="center",
            va="center",
            transform=self.pred_ax.transAxes,
        )
        self.last_visible_result: dict[str, object] | None = None
        self.fold_choice: int | str | None = None
        self.fold_buttons = []
        self.fold_title = None

        bottom = 0.20 if self.args.fold_buttons else 0.0
        self.fig.tight_layout(rect=[0, bottom, 1, 0.96])
        self.fig.subplots_adjust(left=0.14)
        if self.args.fold_buttons:
            self.add_fold_controls()

    def set_source(self, sample_path: Path, reference_sample: np.ndarray) -> None:
        self.fig.suptitle(f"HAR live replay: {sample_path.name}", fontsize=13)
        if self.args.plot_y_limit <= 0:
            y_limit = max(
                1.0 if self.args.plot_units == "int8" else self.args.input_range_g,
                float(np.max(np.abs(reference_sample.astype(np.float32) * self.scale))) * 1.15,
            )
            self.ax.set_ylim(-y_limit, y_limit)

    def add_fold_controls(self) -> None:
        try:
            from matplotlib.widgets import Button  # pylint: disable=import-outside-toplevel
        except ImportError as exc:
            raise SystemExit(
                "Fold buttons need matplotlib widgets. Install matplotlib in the active conda env."
            ) from exc

        fold_count = infer_fold_count(self.args)
        self.fold_title = self.fig.text(
            0.5,
            0.155,
            "Choose a fold",
            ha="center",
            va="center",
            fontsize=10,
        )

        gap = 0.008
        usable = 0.68
        button_w = min(0.085, (usable - gap * (fold_count - 1)) / max(1, fold_count))
        total_w = button_w * fold_count + gap * (fold_count - 1)
        start_x = 0.5 - total_w / 2.0
        for fold in range(fold_count):
            ax = self.fig.add_axes([start_x + fold * (button_w + gap), 0.055, button_w, 0.055])
            button = Button(ax, f"fold{fold}")
            button.on_clicked(lambda _event, selected=fold: self.set_fold_choice(selected))
            self.fold_buttons.append(button)

        back_ax = self.fig.add_axes([0.035, 0.055, 0.105, 0.055])
        back = Button(back_ax, "back")
        back.on_clicked(lambda _event: self.set_fold_choice("back"))
        self.fold_buttons.append(back)

        quit_ax = self.fig.add_axes([0.86, 0.055, 0.105, 0.055])
        quit_button = Button(quit_ax, "quit")
        quit_button.on_clicked(lambda _event: self.set_fold_choice("quit"))
        self.fold_buttons.append(quit_button)

        self.fig.canvas.mpl_connect("key_press_event", self.on_fold_key)

    def set_fold_choice(self, choice: int | str) -> None:
        self.fold_choice = choice

    def on_fold_key(self, event) -> None:
        if event.key in {"q", "escape"}:
            self.set_fold_choice("quit")
        elif event.key in {"b", "backspace"}:
            self.set_fold_choice("back")
        elif event.key is not None and event.key.isdigit():
            fold = int(event.key)
            if fold < infer_fold_count(self.args):
                self.set_fold_choice(fold)

    def choose_fold(self, sample_path: Path, active_fold: int | None = None) -> int | str | None:
        self.fold_choice = None
        active_text = "no active fold yet" if active_fold is None else f"active fold{active_fold}"
        if self.fold_title is not None:
            self.fold_title.set_text(
                f"{active_text}; click fold to switch/replay {sample_path.name}; back selects another sample"
            )
        self.fig.canvas.draw_idle()
        while self.fold_choice is None and self.plt.fignum_exists(self.fig.number):
            self.plt.pause(0.05)
        return self.fold_choice

    def threshold_for(self, frame: ReplayFrame) -> float:
        if frame.phase == "idle":
            return float(self.args.idle_confidence_threshold)
        return float(self.args.prediction_confidence_threshold)

    def visible_result(self, frame: ReplayFrame, result: dict[str, object] | None) -> dict[str, object] | None:
        if result is None:
            return None
        if float(result.get("confidence", 0.0)) < self.threshold_for(frame):
            return None
        return result

    def update_window(self, frame: ReplayFrame) -> None:
        y = frame.sample.astype(np.float32) * self.scale
        for axis, line in enumerate(self.lines):
            line.set_ydata(y[axis])

        if self.revealed_span is not None:
            self.revealed_span.remove()
            self.revealed_span = None

        revealed_s = frame.revealed_samples / float(self.args.target_hz)
        if self.args.replay_alignment == "rolling":
            cursor_x = -revealed_s
            span_start, span_end = cursor_x, 0.0
        else:
            cursor_x = revealed_s
            span_start, span_end = 0.0, cursor_x

        self.cursor.set_xdata([cursor_x, cursor_x])
        if frame.phase == "replay" and frame.revealed_samples > 0:
            self.revealed_span = self.ax.axvspan(
                span_start,
                span_end,
                facecolor="#e8f4ff",
                alpha=0.45,
                zorder=0,
            )

        self.progress_text.set_text(
            f"{frame.phase} | elapsed {frame.elapsed_s:.2f}s | revealed {frame.revealed_samples}/300"
        )

    def show_pending_prediction(self, status: str, panel_text: str) -> None:
        self.status_text.set_text(status)
        for bar in self.pred_bars:
            bar.set_width(0)
            bar.set_color("#0072b2")
        self.pred_ax.set_yticklabels([""] * len(self.pred_positions))
        self.pred_wait_text.set_text(panel_text)
        self.pred_wait_text.set_visible(True)

    def draw_prediction(self, result: dict[str, object]) -> None:
        label = str(result.get("label", "unknown"))
        confidence = float(result.get("confidence", 0.0))
        self.status_text.set_text(f"{label}  {confidence:.1f}%")
        self.pred_wait_text.set_visible(False)

        probs = result.get("probs_x10pct")
        if not isinstance(probs, list) or not probs:
            self.pred_bars[0].set_width(confidence)
            self.pred_bars[0].set_color("#009e73")
            for bar in self.pred_bars[1:]:
                bar.set_width(0)
                bar.set_color("#0072b2")
            self.pred_ax.set_yticklabels([label] + [""] * (len(self.pred_positions) - 1))
            return

        ranked = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)[: len(self.pred_positions)]
        labels: list[str] = []
        values: list[float] = []
        for idx, prob_x10 in ranked:
            labels.append(CLASSES[idx] if idx < len(CLASSES) else f"class_{idx}")
            values.append(prob_x10 / 10.0)

        while len(labels) < len(self.pred_positions):
            labels.append("")
            values.append(0.0)

        for idx, (bar, value) in enumerate(zip(self.pred_bars, values)):
            bar.set_width(value)
            bar.set_color("#009e73" if idx == 0 else "#0072b2")
        self.pred_ax.set_yticklabels(labels)

    def update_prediction(self, frame: ReplayFrame, result: dict[str, object] | None) -> None:
        visible = self.visible_result(frame, result)

        if visible is None:
            if self.last_visible_result is not None:
                self.draw_prediction(self.last_visible_result)
            elif frame.phase == "idle":
                self.show_pending_prediction("idle / waiting", "waiting")
            else:
                self.show_pending_prediction("streaming...", "prediction pending")
            return

        self.last_visible_result = visible
        self.draw_prediction(visible)

    def redraw(self) -> None:
        self.fig.canvas.draw_idle()
        self.plt.pause(float(self.args.plot_pause))

    def update_window_only(self, frame: ReplayFrame) -> None:
        self.update_window(frame)
        if frame.phase != "idle" and self.last_visible_result is None:
            self.status_text.set_text("streaming...")
            self.pred_wait_text.set_text("prediction pending")
        self.redraw()

    def update(self, frame: ReplayFrame, result: dict[str, object] | None) -> None:
        self.update_window(frame)
        self.update_prediction(frame, result)
        self.redraw()

    def finish(self) -> None:
        if self.args.plot_save:
            save_path = Path(self.args.plot_save).expanduser()
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.fig.savefig(save_path, dpi=160)
        if self.args.plot_hold:
            input("Press Enter to close the replay plot...")


def infer_fold_count(args: argparse.Namespace) -> int:
    if args.fold_count is not None:
        return args.fold_count
    return DEFAULT_FOLD_COUNTS[args.label_set]


def fold_project_dir(args: argparse.Namespace, fold: int) -> Path:
    template = args.fold_project_template or DEFAULT_FOLD_PROJECT_TEMPLATES[args.label_set]
    formatted = template.format(
        fold=fold,
        model=args.fold_model,
        label_set=args.label_set,
        variant=args.fold_variant,
    )
    path = Path(formatted).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def flash_fold_project(args: argparse.Namespace, fold: int) -> None:
    project_dir = fold_project_dir(args, fold)
    if args.skip_flash or args.dry_run:
        action = "dry-run flash target" if args.dry_run else "skip flash"
        print(f"[fold{fold}] {action}: {project_dir}")
        return
    if not project_dir.is_dir():
        raise SystemExit(f"Fold project directory does not exist: {project_dir}")

    cmd = shlex.split(args.flash_command)
    if not cmd:
        raise SystemExit("--flash-command cannot be empty")

    print(f"\n[fold{fold}] flashing {project_dir}")
    print(f"[fold{fold}] command: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=project_dir, check=True, timeout=args.flash_timeout)
    if args.flash_settle_seconds > 0:
        print(f"[fold{fold}] waiting {args.flash_settle_seconds:g}s for board reset")
        time.sleep(args.flash_settle_seconds)


def probability_table(line: str) -> str | None:
    logits = parse_list_field(line, "logits")
    probs_x10pct = parse_list_field(line, "probs_x10pct")
    if logits is None or probs_x10pct is None:
        return None

    lines = ["", "Classification results:"]
    for idx, (logit, prob_x10) in enumerate(zip(logits, probs_x10pct)):
        label = CLASSES[idx] if idx < len(CLASSES) else f"class_{idx}"
        lines.append(f"[{logit:7d}] -> Class {idx} {label:>13}: {prob_x10 / 10.0:.1f}%")
    return "\n".join(lines) + "\n"


def print_probability_table(line: str, transcript: list[str] | None = None) -> None:
    table = probability_table(line)
    if table is not None:
        emit(table, transcript)


def write_log(log_path: Path | None, sample_path: Path, transcript: list[str]) -> None:
    if log_path is None:
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"=== {datetime.now().isoformat(timespec='seconds')} ===\n")
        f.write(f"sample: {sample_path}\n")
        for line in transcript:
            f.write(line)
            if not line.endswith("\n"):
                f.write("\n")
        f.write("\n")


def write_named_log(log_path: Path | None, sample_name: str, transcript: list[str]) -> None:
    if log_path is None:
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"=== {datetime.now().isoformat(timespec='seconds')} ===\n")
        f.write(f"sample: {sample_name}\n")
        for line in transcript:
            f.write(line)
            if not line.endswith("\n"):
                f.write("\n")
        f.write("\n")


def send_sample(
    port: serial.Serial,
    sample_path: Path,
    index: int | None,
    ready_timeout: float,
    result_timeout: float,
    log_path: Path | None,
) -> bool:
    transcript: list[str] = []
    sample = load_sample(sample_path, index)
    payload = b"ADL1" + sample.tobytes(order="C")
    if len(payload) != SAMPLE_BYTES + 4:
        raise AssertionError(len(payload))

    emit(f"> Sending: {sample_path}", transcript)
    ready_seen = read_until_ready(port, ready_timeout, transcript)
    if not ready_seen:
        emit(f"< no READY seen after {ready_timeout:.1f}s; sending sample anyway", transcript)

    port.write(payload)
    port.flush()

    deadline = time.monotonic() + result_timeout
    while time.monotonic() < deadline:
        line = port.readline().decode("utf-8", errors="replace").strip()
        if line:
            emit(f"< {line}", transcript)
        if line.startswith("RESULT"):
            print_probability_table(line, transcript)
            write_log(log_path, sample_path, transcript)
            return True

    emit(f"< no RESULT seen after {result_timeout:.1f}s", transcript)
    write_log(log_path, sample_path, transcript)
    return False


def send_sample_array(
    port: serial.Serial,
    sample: np.ndarray,
    sample_name: str,
    ready_timeout: float,
    result_timeout: float,
    log_path: Path | None,
) -> bool:
    transcript: list[str] = []
    sample = np.asarray(sample)
    if sample.shape != (3, 300):
        raise ValueError(f"Expected sample shape (3, 300), got {sample.shape}")
    sample = np.clip(sample, -128, 127).astype(np.int8, copy=False)

    payload = b"ADL1" + sample.tobytes(order="C")
    if len(payload) != SAMPLE_BYTES + 4:
        raise AssertionError(len(payload))

    emit(f"> Sending: {sample_name}", transcript)
    ready_seen = read_until_ready(port, ready_timeout, transcript)
    if not ready_seen:
        emit(f"< no READY seen after {ready_timeout:.1f}s; sending sample anyway", transcript)

    port.write(payload)
    port.flush()

    deadline = time.monotonic() + result_timeout
    while time.monotonic() < deadline:
        line = port.readline().decode("utf-8", errors="replace").strip()
        if line:
            emit(f"< {line}", transcript)
        if line.startswith("RESULT"):
            print_probability_table(line, transcript)
            write_named_log(log_path, sample_name, transcript)
            return True

    emit(f"< no RESULT seen after {result_timeout:.1f}s", transcript)
    write_named_log(log_path, sample_name, transcript)
    return False


def replay_window(full_sample: np.ndarray, revealed_samples: int, alignment: str) -> np.ndarray:
    revealed_samples = max(0, min(int(revealed_samples), full_sample.shape[1]))
    window = np.zeros_like(full_sample, dtype=np.int8)
    if revealed_samples == 0:
        return window

    revealed = full_sample[:, :revealed_samples]
    if alignment == "rolling":
        window[:, -revealed_samples:] = revealed
    elif alignment == "prefix":
        window[:, :revealed_samples] = revealed
    else:
        raise ValueError(f"Unknown replay alignment {alignment!r}")
    return window


def replay_frames(sample: np.ndarray, args: argparse.Namespace) -> list[ReplayFrame]:
    if args.interval <= 0:
        raise SystemExit("--interval must be positive")
    if args.idle_seconds < 0:
        raise SystemExit("--idle-seconds must be non-negative")

    expected_len = int(round(args.window_seconds * args.target_hz))
    if expected_len != sample.shape[1]:
        raise SystemExit(
            f"Sample has {sample.shape[1]} time steps, but "
            f"--window-seconds * --target-hz gives {expected_len}."
        )

    frames: list[ReplayFrame] = []
    zero = np.zeros_like(sample, dtype=np.int8)

    idle_count = int(np.ceil(args.idle_seconds / args.interval))
    for idx in range(idle_count):
        remaining = args.idle_seconds - idx * args.interval
        frames.append(ReplayFrame("idle", -remaining, 0, zero))

    replay_count = int(np.ceil(args.window_seconds / args.interval))
    last_elapsed = None
    for idx in range(replay_count + 1):
        elapsed = min(idx * args.interval, args.window_seconds)
        if last_elapsed is not None and abs(elapsed - last_elapsed) < 1e-9:
            continue
        revealed = int(round(elapsed * args.target_hz))
        frames.append(
            ReplayFrame(
                "replay",
                elapsed,
                max(0, min(revealed, sample.shape[1])),
                replay_window(sample, revealed, args.replay_alignment),
            )
        )
        last_elapsed = elapsed

    return frames


def send_live_window(
    port: serial.Serial,
    frame: ReplayFrame,
    sample_name: str,
    args: argparse.Namespace,
    log_path: Path | None,
) -> tuple[bool, dict[str, object] | None]:
    transcript: list[str] = []
    sample = np.clip(frame.sample, -128, 127).astype(np.int8, copy=False)
    payload = b"ADL1" + sample.tobytes(order="C")
    if len(payload) != SAMPLE_BYTES + 4:
        raise AssertionError(len(payload))

    transcript.append(f"> Sending: {sample_name}")
    ready_seen = read_until_ready(port, args.ready_timeout, transcript, verbose=args.verbose_serial)
    if not ready_seen:
        record_serial(
            f"< no READY seen after {args.ready_timeout:.1f}s; sending window anyway",
            transcript,
            args.verbose_serial,
        )

    port.write(payload)
    port.flush()

    deadline = time.monotonic() + args.result_timeout
    while time.monotonic() < deadline:
        line = port.readline().decode("utf-8", errors="replace").strip()
        if line:
            record_serial(f"< {line}", transcript, args.verbose_serial)
        if line.startswith("RESULT"):
            result = parse_result_line(line)
            threshold = (
                args.idle_confidence_threshold
                if frame.phase == "idle"
                else args.prediction_confidence_threshold
            )
            print(live_status_line(frame, result, threshold, args.topk))
            write_named_log(log_path, sample_name, transcript)
            return True, result

    print(live_status_line(frame, None, 0.0, args.topk))
    record_serial(f"< no RESULT seen after {args.result_timeout:.1f}s", transcript, args.verbose_serial)
    write_named_log(log_path, sample_name, transcript)
    return False, None


def print_replay_header(sample_path: Path, frames: list[ReplayFrame], args: argparse.Namespace) -> None:
    print(f"Replay sample: {sample_path}")
    print(
        f"Frames: {len(frames)} interval={args.interval:g}s "
        f"idle={args.idle_seconds:g}s alignment={args.replay_alignment}"
    )


def get_replay_plotter(
    args: argparse.Namespace,
    plotter: LiveReplayPlotter | None,
    sample_path: Path,
    sample: np.ndarray,
) -> LiveReplayPlotter | None:
    if not args.plot_live and not args.plot_save and not args.fold_buttons:
        return None
    if plotter is None:
        return LiveReplayPlotter(args, sample_path, sample)
    plotter.set_source(sample_path, sample)
    return plotter


def dry_run_replay_sample(
    sample_path: Path,
    sample: np.ndarray,
    args: argparse.Namespace,
    plotter: LiveReplayPlotter | None,
) -> None:
    frames = replay_frames(sample, args)
    print_replay_header(sample_path, frames, args)
    if plotter is not None:
        plotter.set_source(sample_path, sample)

    for frame in frames:
        nonzero = int(np.count_nonzero(frame.sample))
        print(
            f"[dry-run {frame.phase:6s} {frame.elapsed_s:6.2f}s "
            f"{frame.revealed_samples:3d}/300] nonzero={nonzero:4d} "
            f"min={int(frame.sample.min()):4d} max={int(frame.sample.max()):4d}"
        )
        if plotter is not None:
            plotter.update(frame, None)


def replay_sample_over_uart(
    port,
    sample_path: Path,
    sample: np.ndarray,
    args: argparse.Namespace,
    log_path: Path | None,
    plotter: LiveReplayPlotter | None,
) -> tuple[int, int]:
    frames = replay_frames(sample, args)
    print_replay_header(sample_path, frames, args)
    if plotter is not None:
        plotter.set_source(sample_path, sample)

    next_send = time.monotonic()
    ok_count = 0
    for idx, frame in enumerate(frames):
        if idx > 0:
            next_send += args.interval
            sleep_s = next_send - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)

        if plotter is not None:
            plotter.update_window_only(frame)

        sample_name = (
            f"replay_live_{idx:04d} phase={frame.phase} "
            f"elapsed={frame.elapsed_s:.3f}s revealed={frame.revealed_samples}/300 "
            f"source={sample_path}"
        )
        ok, result = send_live_window(port, frame, sample_name, args, log_path)
        ok_count += int(ok)
        if plotter is not None:
            plotter.update(frame, result)

    print(f"Replay complete: {ok_count}/{len(frames)} windows returned RESULT")
    return ok_count, len(frames)


def run_fold_button_replay(
    args: argparse.Namespace,
    log_path: Path | None,
    samples_dir: Path | None,
    samples: list[Path],
) -> int:
    plotter = None
    total_ok = 0
    total_frames = 0
    ran_any = False
    active_fold: int | None = None

    try:
        while True:
            if args.sample is not None:
                sample_path = Path(args.sample).expanduser()
            else:
                assert samples_dir is not None
                sample_path = choose_sample(samples, samples_dir, args.limit)
                if sample_path is None:
                    break

            sample = load_sample(sample_path, args.index)
            plotter = get_replay_plotter(args, plotter, sample_path, sample)
            if plotter is None:
                raise SystemExit("--fold-buttons requires the integrated matplotlib replay plot")

            if active_fold is not None:
                print(f"\n[fold{active_fold}] replaying selected sample without reflashing")
                if args.dry_run:
                    dry_run_replay_sample(sample_path, sample, args, plotter)
                    ran_any = True
                else:
                    with open_serial(args.port, args.baud, timeout=2) as port:
                        time.sleep(0.2)
                        ok_count, frame_count = replay_sample_over_uart(
                            port,
                            sample_path,
                            sample,
                            args,
                            log_path,
                            plotter,
                        )
                    total_ok += ok_count
                    total_frames += frame_count
                    ran_any = True

            while True:
                choice = plotter.choose_fold(sample_path, active_fold)
                if choice in {None, "quit"}:
                    return 0 if (not ran_any or total_ok == total_frames) else 1
                if choice == "back":
                    break

                fold = int(choice)
                if args.dry_run:
                    print(f"\n[fold{fold}] dry-run selected")
                    flash_fold_project(args, fold)
                    dry_run_replay_sample(sample_path, sample, args, plotter)
                    active_fold = fold
                    ran_any = True
                    continue

                if active_fold == fold:
                    print(f"\n[fold{fold}] already active; replaying without reflashing")
                else:
                    try:
                        flash_fold_project(args, fold)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                        print(f"[fold{fold}] flash failed: {exc}")
                        continue
                    active_fold = fold
                with open_serial(args.port, args.baud, timeout=2) as port:
                    time.sleep(0.2)
                    ok_count, frame_count = replay_sample_over_uart(
                        port,
                        sample_path,
                        sample,
                        args,
                        log_path,
                        plotter,
                    )
                total_ok += ok_count
                total_frames += frame_count
                ran_any = True

            if args.sample is not None:
                break
    finally:
        if plotter is not None:
            plotter.finish()

    if ran_any:
        print(f"Fold replay session complete: {total_ok}/{total_frames} windows returned RESULT")
    return 0 if (not ran_any or total_ok == total_frames) else 1


def run_replay_live(args: argparse.Namespace, log_path: Path | None) -> int:
    set_classes(args.classes or LABEL_SETS[args.label_set])

    samples_dir = None
    samples: list[Path] = []
    if args.sample is None:
        samples_dir = Path(args.samples_dir).expanduser()
        samples = list_samples(samples_dir)
        print(f"Loaded {len(samples)} samples from {samples_dir}")

    if args.fold_buttons:
        return run_fold_button_replay(args, log_path, samples_dir, samples)

    plotter = None
    total_ok = 0
    total_frames = 0
    ran_any = False

    try:
        if args.dry_run:
            while True:
                if args.sample is not None:
                    sample_path = Path(args.sample).expanduser()
                else:
                    assert samples_dir is not None
                    sample_path = choose_sample(samples, samples_dir, args.limit)
                    if sample_path is None:
                        break

                sample = load_sample(sample_path, args.index)
                plotter = get_replay_plotter(args, plotter, sample_path, sample)
                dry_run_replay_sample(sample_path, sample, args, plotter)
                ran_any = True
                if args.sample is not None:
                    break
            return 0

        with open_serial(args.port, args.baud, timeout=2) as port:
            time.sleep(0.2)
            while True:
                if args.sample is not None:
                    sample_path = Path(args.sample).expanduser()
                else:
                    assert samples_dir is not None
                    sample_path = choose_sample(samples, samples_dir, args.limit)
                    if sample_path is None:
                        break

                sample = load_sample(sample_path, args.index)
                plotter = get_replay_plotter(args, plotter, sample_path, sample)
                ok_count, frame_count = replay_sample_over_uart(
                    port,
                    sample_path,
                    sample,
                    args,
                    log_path,
                    plotter,
                )
                total_ok += ok_count
                total_frames += frame_count
                ran_any = True
                if args.sample is not None:
                    break
    finally:
        if plotter is not None:
            plotter.finish()

    if not ran_any:
        return 0
    if args.sample is None:
        print(f"Replay session complete: {total_ok}/{total_frames} windows returned RESULT")
    return 0 if total_ok == total_frames else 1


def mqtt_client():
    try:
        import paho.mqtt.client as mqtt  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise SystemExit(
            "Live phyphox mode needs paho-mqtt. Run from the ssl_env/phyphox environment "
            "or install paho-mqtt in the active environment."
        ) from exc

    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    return mqtt.Client()


def run_phyphox_live(args: argparse.Namespace, log_path: Path | None) -> int:
    set_classes(args.classes or PHYPHOX_DEMO_CLASSES)

    latest = {"packet": None}
    lock = Lock()
    stats = {"msgs": 0, "t0": time.time(), "sent": 0, "ok": 0}

    def on_connect(client, userdata, flags, rc, properties=None):
        print(f"connected to MQTT broker rc={rc}; subscribing to {args.topic!r}")
        client.subscribe(args.topic, qos=0)

    def on_message(client, userdata, msg):
        packet = parse_phyphox_payload(msg.payload)
        if packet is None:
            return
        with lock:
            latest["packet"] = packet
        stats["msgs"] += 1

    client = mqtt_client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.broker_host, args.broker_port, keepalive=60)
    client.loop_start()

    print("waiting for phyphox samples...")
    try:
        with open_serial(args.port, args.baud, timeout=2) as port:
            time.sleep(0.2)
            while True:
                time.sleep(args.interval)
                with lock:
                    packet = latest["packet"]
                if packet is None:
                    continue

                try:
                    sample, unit_label = make_phyphox_uart_sample(packet, args)
                except Exception as exc:  # keep live demo running through short packets
                    print(f"window skipped: {exc}")
                    continue

                stats["sent"] += 1
                elapsed = max(1e-6, time.time() - stats["t0"])
                sample_age = time.time() - packet.received_at
                sample_name = (
                    f"phyphox_live_{stats['sent']:05d} "
                    f"phone_ts={packet.phone_ts:.3f} units={unit_label} "
                    f"age={sample_age:.2f}s mqtt_hz={stats['msgs'] / elapsed:.2f}"
                )
                ok = send_sample_array(
                    port,
                    sample,
                    sample_name,
                    args.ready_timeout,
                    args.result_timeout,
                    log_path,
                )
                stats["ok"] += int(ok)
    except KeyboardInterrupt:
        print("\nstopping phyphox UART bridge")
        return 0
    finally:
        client.loop_stop()
        client.disconnect()


def list_samples(samples_dir: Path) -> list[Path]:
    samples = sorted(path for path in samples_dir.rglob("*.npy") if path.is_file())
    if not samples:
        raise SystemExit(f"No .npy files found under {samples_dir}")
    return samples


def filter_samples(samples: list[Path], samples_dir: Path, query: str) -> list[Path]:
    terms = query.lower().split()
    if not terms:
        return samples
    return [
        path for path in samples
        if all(term in str(path.relative_to(samples_dir)).lower() for term in terms)
    ]


def choose_sample(samples: list[Path], samples_dir: Path, limit: int) -> Path | None:
    query = ""
    while True:
        if not query:
            query = input("\nFilter samples, enter a .npy path, or q to quit: ").strip()
        if query.lower() in {"q", "quit", "exit"}:
            return None

        candidate = Path(query).expanduser()
        if candidate.is_file():
            return candidate

        matches = filter_samples(samples, samples_dir, query)
        query = ""
        if not matches:
            print("No matches.")
            continue

        shown = matches[:limit]
        for idx, path in enumerate(shown):
            print(f"[{idx:3d}] {path.relative_to(samples_dir)}")
        if len(matches) > len(shown):
            print(f"... {len(matches) - len(shown)} more matches. Type a narrower filter.")

        choice = input("Select number, new filter, or q: ").strip()
        if choice.lower() in {"q", "quit", "exit"}:
            return None
        if choice.isdigit() and int(choice) < len(shown):
            return shown[int(choice)]
        query = choice


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=None, help="Serial device, for example /dev/cu.usbmodem102")
    parser.add_argument("--sample", default=None, help="Path to .npy sample or batch of samples")
    parser.add_argument("--samples-dir", default=DEFAULT_SAMPLES_DIR,
                        help="Directory to browse interactively when --sample is omitted")
    parser.add_argument("--index", type=int, default=None, help="Index to use if --sample is a batch")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--ready-timeout", type=float, default=5.0,
                        help="Seconds to wait for READY before sending anyway")
    parser.add_argument("--result-timeout", type=float, default=10.0,
                        help="Seconds to wait for RESULT after sending a sample")
    parser.add_argument("--monitor", action="store_true",
                        help="Keep printing serial output after a one-shot send")
    parser.add_argument("--log", default="uart_sample_results.log",
                        help="Append sample filename, MCU reply, and screen output to this log")
    parser.add_argument("--no-log", action="store_true", help="Disable transcript logging")
    parser.add_argument("--limit", type=int, default=30, help="Interactive match display limit")
    parser.add_argument("--classes", nargs="+", default=None,
                        help="Class labels for printed probabilities. Overrides --label-set.")
    parser.add_argument("--label-set", choices=sorted(LABEL_SETS), default="adl",
                        help="Named class-label set for printed probabilities")
    parser.add_argument("--replay-live", action="store_true",
                        help="Replay a saved 10s sample as live UART inference windows")
    parser.add_argument("--dry-run", action="store_true",
                        help="For --replay-live, print the replay windows without opening UART")
    parser.add_argument("--idle-seconds", type=float, default=3.0,
                        help="Seconds of zero-window pre-roll before replay starts")
    parser.add_argument("--replay-alignment", choices=["rolling", "prefix"], default="rolling",
                        help="rolling fills the newest part of the 10s window; prefix fills from t=0")
    parser.add_argument("--idle-confidence-threshold", type=float, default=101.0,
                        help="Show idle predictions only at or above this confidence; 101 hides them")
    parser.add_argument("--prediction-confidence-threshold", type=float, default=0.0,
                        help="Hide replay predictions below this confidence")
    parser.add_argument("--topk", type=int, default=3,
                        help="Number of live probabilities to print")
    parser.add_argument("--verbose-serial", action="store_true",
                        help="Print raw READY/RESULT serial lines during --replay-live")
    parser.add_argument("--plot-live", action="store_true",
                        help="Show a live plot of the 10s UART window and current prediction")
    parser.add_argument("--plot-save", default=None,
                        help="Save the final replay plot to this image path")
    parser.add_argument("--plot-units", choices=["g", "int8"], default="g",
                        help="Units for the plotted UART window")
    parser.add_argument("--plot-y-limit", type=float, default=0.0,
                        help="Absolute y-axis limit for the replay plot; 0 chooses automatically")
    parser.add_argument("--plot-pause", type=float, default=0.001,
                        help="Matplotlib pause duration after plot updates")
    parser.add_argument("--plot-hold", action="store_true",
                        help="Wait for Enter before closing the replay plot")
    parser.add_argument("--fold-buttons", action="store_true",
                        help="Show fold buttons; click a fold to flash it and replay the selected sample")
    parser.add_argument("--fold-model", choices=["tiny", "small", "resnet"], default="tiny",
                        help="Model family used by --fold-buttons synthesized projects")
    parser.add_argument("--fold-variant", default="minqat",
                        help="Fold project variant for templates that use {variant}, e.g. WISDM minqat")
    parser.add_argument("--fold-count", type=int, default=None,
                        help="Number of fold buttons; defaults to 7 for ADL and 5 for WISDM")
    parser.add_argument("--fold-project-template", default=None,
                        help="Project directory template with {fold}, {model}, {label_set}, {variant}")
    parser.add_argument("--flash-command", default="make flash.openocd",
                        help="Command run inside the selected fold project")
    parser.add_argument("--flash-timeout", type=float, default=180.0,
                        help="Seconds before a fold flash command times out")
    parser.add_argument("--flash-settle-seconds", type=float, default=2.0,
                        help="Seconds to wait after flashing before opening UART")
    parser.add_argument("--skip-flash", action="store_true",
                        help="Use fold buttons to replay without running the flash command")
    parser.add_argument("--phyphox-live", action="store_true",
                        help="Bridge live phyphox MQTT accelerometer windows to the UART firmware")
    parser.add_argument("--broker-host", default="127.0.0.1")
    parser.add_argument("--broker-port", type=int, default=1883)
    parser.add_argument("--topic", default="phyphox/accel")
    parser.add_argument("--window-seconds", type=float, default=10.0)
    parser.add_argument("--target-hz", type=float, default=30.0)
    parser.add_argument("--input-range-g", type=float, default=1.5)
    parser.add_argument("--units", choices=["auto", "g", "mps2"], default="auto",
                        help="Units in MQTT x/y/z arrays")
    parser.add_argument("--axis-order", default="xyz",
                        help="Reorder phone axes before inference, e.g. xyz, xzy, yxz")
    parser.add_argument("--axis-signs", default="+++",
                        help="Per-axis signs after reordering, e.g. '+-+' or '--+'")
    parser.add_argument("--smooth-samples", type=int, default=3,
                        help="Moving-average length before resampling; use 1 to disable")
    parser.add_argument("--interval", type=float, default=0.5,
                        help="Seconds between live UART inference updates")
    args = parser.parse_args()

    if args.dry_run and not args.replay_live:
        parser.error("--dry-run is only supported with --replay-live")
    if (args.plot_live or args.plot_save) and not args.replay_live:
        parser.error("--plot-live/--plot-save are only supported with --replay-live")
    if args.fold_buttons and not args.replay_live:
        parser.error("--fold-buttons is only supported with --replay-live")
    if args.replay_live and args.phyphox_live:
        parser.error("Choose only one live mode: --replay-live or --phyphox-live")
    if not args.dry_run and args.port is None:
        parser.error("--port is required unless --dry-run is used with --replay-live")
    if args.topk < 1:
        parser.error("--topk must be at least 1")
    if args.plot_pause < 0:
        parser.error("--plot-pause must be non-negative")
    if args.fold_count is not None and args.fold_count < 1:
        parser.error("--fold-count must be at least 1")
    if args.flash_timeout <= 0:
        parser.error("--flash-timeout must be positive")
    if args.flash_settle_seconds < 0:
        parser.error("--flash-settle-seconds must be non-negative")

    log_path = None if args.no_log else Path(args.log)

    if not args.phyphox_live:
        set_classes(args.classes or LABEL_SETS[args.label_set])

    if args.replay_live:
        return run_replay_live(args, log_path)

    if args.phyphox_live:
        return run_phyphox_live(args, log_path)

    with open_serial(args.port, args.baud, timeout=2) as port:
        time.sleep(0.2)
        if args.sample is not None:
            ok = send_sample(
                port,
                Path(args.sample).expanduser(),
                args.index,
                args.ready_timeout,
                args.result_timeout,
                log_path,
            )
            if args.monitor:
                while True:
                    line = port.readline().decode("utf-8", errors="replace").strip()
                    if line:
                        print(f"< {line}")
            return 0 if ok else 1

        samples_dir = Path(args.samples_dir).expanduser()
        samples = list_samples(samples_dir)
        print(f"Loaded {len(samples)} samples from {samples_dir}")
        while True:
            sample_path = choose_sample(samples, samples_dir, args.limit)
            if sample_path is None:
                return 0
            send_sample(
                port,
                sample_path,
                args.index,
                args.ready_timeout,
                args.result_timeout,
                log_path,
            )


if __name__ == "__main__":
    sys.exit(main())
