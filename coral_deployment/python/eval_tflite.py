#!/usr/bin/env python3
"""Evaluate HAR TFLite models on a LOSO held-out test fold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
SSL_ROOT = HERE.parents[1]
if str(SSL_ROOT) not in sys.path:
    sys.path.insert(0, str(SSL_ROOT))

SUBJECTS = ["f1", "f2", "f3", "m1", "m2", "m3", "m4"]


def preprocess_ai8x(X: np.ndarray) -> np.ndarray:
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    X = (X + 1.5) / 3.0
    X = np.clip(X, 0.0, 1.0)
    X = np.round((X - 0.5) * 256.0)
    X = np.clip(X, -128.0, 127.0) / 128.0
    return X.astype("f4")


def to_keras_input(X_nct: np.ndarray) -> np.ndarray:
    return np.transpose(X_nct, (0, 2, 1))[:, None, :, :].astype("f4")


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


def run_tflite(model_path: Path, X: np.ndarray) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    preds: list[int] = []
    for i in range(len(X)):
        sample = quantize_input(X[i : i + 1], input_details)
        interpreter.set_tensor(input_details["index"], sample)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details["index"])
        preds.append(int(np.argmax(out[0])))
    return np.asarray(preds, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--data-root", type=Path, default=SSL_ROOT / "data/adl_30hz_clean")
    args = parser.parse_args()

    X_raw = np.load(args.data_root / "X.npy")
    y_raw = np.load(args.data_root / "Y.npy")
    pid = np.load(args.data_root / "pid.npy")
    y = LabelEncoder().fit_transform(y_raw).astype(np.int64)

    subject = SUBJECTS[args.fold]
    test_mask = pid == subject
    X = to_keras_input(preprocess_ai8x(X_raw[test_mask]))
    y_test = y[test_mask]

    y_pred = run_tflite(args.model_path, X)
    print(f"model: {args.model_path}")
    print(f"fold: {args.fold} subject: {subject} n={len(y_test)}")
    print(f"top1: {accuracy_score(y_test, y_pred):.6f}")
    print(f"balanced_acc: {balanced_accuracy_score(y_test, y_pred):.6f}")
    print(f"macro_f1: {f1_score(y_test, y_pred, average='macro', zero_division=0):.6f}")


if __name__ == "__main__":
    main()
