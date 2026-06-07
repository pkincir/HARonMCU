#!/usr/bin/env python3
"""Send one ADL sample to the Coral Micro HAR UART demo."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import serial
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
SSL_ROOT = HERE.parents[1]
if str(SSL_ROOT) not in sys.path:
    sys.path.insert(0, str(SSL_ROOT))

SUBJECTS = ["f1", "f2", "f3", "m1", "m2", "m3", "m4"]
RESULT_RE = re.compile(
    r"RESULT pred=(?P<pred>-?\d+) q=(?P<q>[-,\d]+).*?(?:us=(?P<us>\d+)|ticks=(?P<ticks>\d+))"
)
ERROR_PREFIXES = ("ERROR ", "ERR ")


def preprocess_ai8x(X: np.ndarray) -> np.ndarray:
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    X = (X + 1.5) / 3.0
    X = np.clip(X, 0.0, 1.0)
    X = np.round((X - 0.5) * 256.0)
    X = np.clip(X, -128.0, 127.0) / 128.0
    return X.astype("f4")


def to_model_input(X_nct: np.ndarray, input_shape: list[int] | tuple[int, ...]) -> np.ndarray:
    x_ntc = np.transpose(X_nct, (0, 2, 1))
    shape = tuple(int(v) for v in input_shape)
    if shape == (1, 1, 300, 3):
        return x_ntc[:, None, :, :].astype("f4")
    if shape == (1, 8, 300, 3):
        return np.repeat(x_ntc[:, None, :, :], 8, axis=1).astype("f4")
    if shape == (1, 300, 1, 3):
        return x_ntc[:, :, None, :].astype("f4")
    raise ValueError(f"Unsupported model input shape: {shape}")


def quantize_input(x: np.ndarray, input_details: dict) -> np.ndarray:
    dtype = input_details["dtype"]
    if dtype == np.float32:
        return x.astype("f4")
    scale, zero_point = input_details["quantization"]
    if scale == 0:
        raise ValueError("Quantized input has zero scale")
    q = np.round(x / scale + zero_point)
    info = np.iinfo(dtype)
    return np.clip(q, info.min, info.max).astype(dtype)


def load_sample(data_root: Path, fold: int, sample_index: int) -> tuple[np.ndarray, int, str]:
    X_raw = np.load(data_root / "X.npy")
    y_raw = np.load(data_root / "Y.npy")
    pid = np.load(data_root / "pid.npy")
    y = LabelEncoder().fit_transform(y_raw).astype(np.int64)

    subject = SUBJECTS[fold]
    fold_indices = np.flatnonzero(pid == subject)
    if sample_index < 0 or sample_index >= len(fold_indices):
        raise ValueError(
            f"sample-index must be in [0, {len(fold_indices) - 1}] for fold {fold}/{subject}"
        )
    dataset_index = int(fold_indices[sample_index])
    sample = preprocess_ai8x(X_raw[dataset_index : dataset_index + 1])
    return sample, int(y[dataset_index]), subject


def run_desktop_tflite(model_path: Path, sample: np.ndarray) -> tuple[int, list[int], bytes]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    model_sample = to_model_input(sample, input_details["shape"])
    q_sample = quantize_input(model_sample, input_details)
    interpreter.set_tensor(input_details["index"], q_sample)
    interpreter.invoke()
    out = interpreter.get_tensor(output_details["index"])
    return int(np.argmax(out[0])), [int(v) for v in out[0].tolist()], q_sample.tobytes()


def read_result(port: serial.Serial, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw = port.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            print(f"board: {line}")
        if line.startswith("RESULT "):
            return line
    raise TimeoutError(f"Timed out waiting for RESULT after {timeout_s:.1f}s")


def read_until_prefix(port: serial.Serial, prefix: str, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw = port.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            print(f"board: {line}")
        if line.startswith(prefix):
            return True
    return False


def wait_for_ready(port: serial.Serial, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw = port.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            print(f"board: {line}")
        if line.startswith("READY "):
            return True
        if line.startswith("WAIT "):
            return True
        if line.startswith(ERROR_PREFIXES):
            raise RuntimeError(f"Board reported startup error: {line}")
    return False


def drain_lines(port: serial.Serial) -> None:
    while port.in_waiting:
        raw = port.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if line:
            print(f"board: {line}")


def send_payload(port: serial.Serial, payload: bytes, chunk_bytes: int, chunk_delay_s: float) -> None:
    if chunk_bytes <= 0:
        port.write(payload)
        port.flush()
        return

    for start in range(0, len(payload), chunk_bytes):
        port.write(payload[start : start + chunk_bytes])
        port.flush()
        if chunk_delay_s > 0:
            time.sleep(chunk_delay_s)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/cu.usbmodem2101")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--model-path", type=Path, default=HERE / "models/tiny_scratch_fold0_int8.tflite")
    parser.add_argument("--data-root", type=Path, default=SSL_ROOT / "data/adl_30hz_clean")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--chunk-bytes", type=int, default=0)
    parser.add_argument("--chunk-delay-s", type=float, default=0.0)
    parser.add_argument("--ack-timeout-s", type=float, default=5.0)
    parser.add_argument("--ready-timeout-s", type=float, default=10.0)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument(
        "--packaged-sample",
        action="store_true",
        help="Send command S so the board runs the sample bundled in flash.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=1,
        help="Run the command N times and report latency statistics.",
    )
    args = parser.parse_args()

    sample, target, subject = load_sample(args.data_root, args.fold, args.sample_index)
    expected_pred, expected_q, payload = run_desktop_tflite(args.model_path, sample)
    print(
        f"sample fold={args.fold}/{subject} sample_index={args.sample_index} "
        f"target={target} payload_bytes={len(payload)}"
    )
    print(f"desktop_tflite pred={expected_pred} q={expected_q}")

    with serial.Serial(args.port, args.baud, timeout=0.25, write_timeout=2.0) as ser:
        time.sleep(0.5)
        if not wait_for_ready(ser, args.ready_timeout_s):
            print(
                f"warning: did not see READY after {args.ready_timeout_s:.1f}s; "
                "sending command anyway"
            )

        us_samples: list[int] = []
        last_pred = None
        last_q: list[int] = []
        for i in range(args.iters):
            if args.packaged_sample:
                if i == 0:
                    print("sending packaged sample command: S")
                ser.write(b"S")
                ser.flush()
            else:
                if i == 0:
                    print(
                        f"sending input command: I, payload_bytes={len(payload)}, "
                        f"chunk_bytes={args.chunk_bytes}"
                    )
                ser.write(b"I")
                ser.flush()
                got_ack = read_until_prefix(ser, "GOT_CMD", args.ack_timeout_s)
                if not got_ack:
                    print("warning: no GOT_CMD ack before payload; sending payload anyway")
                time.sleep(args.chunk_delay_s)
                send_payload(ser, payload, args.chunk_bytes, args.chunk_delay_s)
            ser.flush()
            line = read_result(ser, args.timeout_s)
            match = RESULT_RE.search(line)
            if not match:
                raise RuntimeError(f"Could not parse board result line: {line}")
            last_pred = int(match.group("pred"))
            last_q = [int(v) for v in match.group("q").split(",")]
            us_str = match.group("us")
            if us_str is not None:
                us_samples.append(int(us_str))
            elif match.group("ticks") is not None:
                us_samples.append(int(match.group("ticks")) * 1000)

    if last_pred is None:
        raise RuntimeError("No RESULT received")
    print(f"board_result pred={last_pred} q={last_q}")
    print(
        f"pred_match={last_pred == expected_pred} "
        f"q_match={last_q == expected_q}"
    )
    if us_samples:
        arr = np.asarray(us_samples, dtype=np.int64)
        print(
            f"latency_us n={len(arr)} min={arr.min()} median={int(np.median(arr))} "
            f"mean={arr.mean():.1f} max={arr.max()} stdev={arr.std(ddof=1) if len(arr) > 1 else 0:.1f}"
        )


if __name__ == "__main__":
    main()
