#!/usr/bin/env python3
"""Export, EdgeTPU-compile, and eval a multi-fold from-scratch checkpoint set.

Reads checkpoints `student/checkpoints/<cfg_str>_fold{0..6}.pt`, exports each
to int8 tflite via export_tflite.py, compiles to edgetpu via the
coral-edgetpu-compiler Docker image, verifies single-op, then evaluates the
int8 tflite on the matching held-out subject.

Outputs:
    student/coral/models_7fold/<model>_scratch_fold{N}_{float,int8,int8_edgetpu}.tflite
    reports/<cfg_str>_tflite_eval.csv
"""

from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

SUBJECTS = ["f1", "f2", "f3", "m1", "m2", "m3", "m4"]
PY = "/opt/anaconda3/envs/ssl_env/bin/python"
DOCKER_IMG = "coral-edgetpu-compiler"

# tflite schema for the op-list check.
sys.path.insert(0, "/opt/anaconda3/envs/ssl_env/lib/python3.10/site-packages/tensorflow/lite/python")
from schema_py_generated import Model  # noqa: E402


def preprocess_ai8x(X):
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    X = (X + 1.5) / 3.0
    X = np.clip(X, 0.0, 1.0)
    X = np.round((X - 0.5) * 256.0)
    X = np.clip(X, -128.0, 127.0) / 128.0
    return X.astype("f4")


def preprocess_raw(X):
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    return X.astype("f4")


def preprocess(X, input_scale):
    return preprocess_raw(X) if input_scale == "raw" else preprocess_ai8x(X)


def to_keras_input(X_nct):
    return np.transpose(X_nct, (0, 2, 1))[:, None, :, :].astype("f4")


def op_list(tflite_path: Path) -> list[str]:
    mdl = Model.GetRootAsModel(tflite_path.read_bytes(), 0)
    sg = mdl.Subgraphs(0)
    codes = [(mdl.OperatorCodes(i).BuiltinCode(),
              mdl.OperatorCodes(i).CustomCode().decode() if mdl.OperatorCodes(i).CustomCode() else None)
             for i in range(mdl.OperatorCodesLength())]
    ops = []
    for j in range(sg.OperatorsLength()):
        c = codes[sg.Operators(j).OpcodeIndex()]
        ops.append(f"custom:{c[1]}" if c[1] else f"builtin:{c[0]}")
    return ops


def eval_tflite_on_fold(tflite_path: Path, X_raw: np.ndarray, y: np.ndarray, input_scale: str = "ai8x") -> dict:
    """Evaluate int8 tflite. X_raw is (N,300,3) as stored in <dataset>/X.npy."""
    X = to_keras_input(preprocess(X_raw, input_scale))
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    preds = []
    for i in range(len(X)):
        x = X[i:i+1]
        if inp["dtype"] != np.float32:
            scale, zp = inp["quantization"]
            q = np.round(x / scale + zp)
            info = np.iinfo(inp["dtype"])
            x = np.clip(q, info.min, info.max).astype(inp["dtype"])
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        preds.append(int(np.argmax(interp.get_tensor(out["index"])[0])))

    preds = np.asarray(preds)
    return {
        "n": len(y),
        "top1": accuracy_score(y, preds),
        "balanced_acc": balanced_accuracy_score(y, preds),
        "macro_f1": f1_score(y, preds, average="macro", zero_division=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny", choices=["tiny", "small", "resnet"])
    ap.add_argument("--cfg-str", required=True,
                    help="prefix of checkpoint files (before _fold{N}.pt)")
    ap.add_argument("--data-root", type=Path, default=REPO_ROOT / "data/adl_30hz_clean")
    ap.add_argument("--out-dir", type=Path, default=HERE / "models_7fold")
    ap.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "student/checkpoints",
                    help="Directory holding the per-fold checkpoints.")
    ap.add_argument("--num-classes", type=int, default=5)
    ap.add_argument("--input-scale", choices=["ai8x", "raw"], default="ai8x")
    ap.add_argument("--num-folds", type=int, default=7)
    ap.add_argument("--name", default="scratch",
                    help="Infix for output filenames: <model>_<name>_fold<N>_int8.tflite. "
                         "Use 'kd' for KD checkpoints to avoid the _scratch_ misnomer.")
    ap.add_argument("--test-from-args", action="store_true",
                    help="Derive each fold's test set from the fold's _args.json "
                         "'test_subjects' (WISDM group folds), masking pid in that list. "
                         "Otherwise use the ADL LOSO subject SUBJECTS[fold].")
    args = ap.parse_args()

    ckpt_dir = args.ckpt_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load full dataset once. X.npy is stored as (N,300,3).
    X_raw = np.load(args.data_root / "X.npy")
    Y_raw = np.load(args.data_root / "Y.npy", allow_pickle=True)
    P = np.load(args.data_root / "pid.npy", allow_pickle=True)
    Y = LabelEncoder().fit_transform(Y_raw).astype(np.int64)

    rows = []
    for fold in range(args.num_folds):
        ckpt = ckpt_dir / f"{args.cfg_str}_fold{fold}.pt"
        if not ckpt.exists():
            # KD checkpoints carry a fold suffix: _fold{N}_{subject}.pt / _fold{N}_group{N}.pt
            matches = sorted(ckpt_dir.glob(f"{args.cfg_str}_fold{fold}_*.pt"))
            if len(matches) == 1:
                ckpt = matches[0]
            elif len(matches) > 1:
                print(f"!! AMBIGUOUS fold {fold}: {[m.name for m in matches]}", file=sys.stderr)
                continue
        if not ckpt.exists():
            print(f"!! MISSING {ckpt}", file=sys.stderr)
            continue

        # Determine this fold's test-set mask over pid (P).
        if args.test_from_args:
            fold_args = json.loads(Path(str(ckpt).replace(".pt", "_args.json")).read_text())
            test_ids = [str(s) for s in fold_args["test_subjects"]]
            mask = np.isin(P.astype(str), test_ids)
            label = f"group{fold}({len(test_ids)} pids)"
        else:
            subject = SUBJECTS[fold]
            mask = (P == subject)
            label = subject
        print(f"\n================ FOLD {fold} (test={label}) ================")

        # 1. Export to float + int8 tflite via existing exporter
        subprocess.run(
            [PY, str(HERE / "export_tflite.py"),
             "--model", args.model, "--fold", str(fold),
             "--checkpoint", str(ckpt), "--out-dir", str(args.out_dir),
             "--num-classes", str(args.num_classes), "--input-scale", args.input_scale,
             "--data-root", str(args.data_root)],
            check=True,
        )
        int8_path = args.out_dir / f"{args.model}_{args.name}_fold{fold}_int8.tflite"

        # 2. EdgeTPU compile
        subprocess.run(
            ["docker", "run", "--rm", "-v", f"{args.out_dir}:/work",
             DOCKER_IMG, "edgetpu_compiler", "-s", "-o", "/work",
             f"/work/{int8_path.name}"],
            check=True, stdout=subprocess.DEVNULL,
        )
        edgetpu_path = args.out_dir / f"{args.model}_{args.name}_fold{fold}_int8_edgetpu.tflite"

        ops = op_list(edgetpu_path)
        ops_str = ",".join(ops)
        single_op = ops == ["custom:edgetpu-custom-op"]
        print(f"fold {fold} edgetpu ops: {ops_str}  single_op={single_op}")

        # 3. Eval int8 on this fold's held-out test windows
        ev = eval_tflite_on_fold(int8_path, X_raw[mask], Y[mask], args.input_scale)
        print(f"fold {fold} eval: top1={ev['top1']:.4f}  balanced_acc={ev['balanced_acc']:.4f}  macro_f1={ev['macro_f1']:.4f}")

        rows.append({
            "fold": fold,
            "test_subject": label,
            "n": ev["n"],
            "top1": ev["top1"],
            "balanced_acc": ev["balanced_acc"],
            "macro_f1": ev["macro_f1"],
            "edgetpu_kb": round(edgetpu_path.stat().st_size / 1024, 1),
            "edgetpu_ops": ops_str,
            "edgetpu_single_op": single_op,
        })

    df = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "reports" / f"{args.cfg_str}_tflite_eval.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print()
    print(df.to_string(index=False))
    if len(df) >= 2:
        print()
        for metric in ["top1", "balanced_acc", "macro_f1"]:
            print(f"{metric:<14} mean={df[metric].mean():.4f}  std={df[metric].std(ddof=0):.4f}  (n={len(df)})")
    print(f"\nCSV: {out_csv}")


if __name__ == "__main__":
    main()
