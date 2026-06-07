#!/usr/bin/env python3
"""Export HAR PyTorch student checkpoints to Keras and TFLite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

HERE = Path(__file__).resolve().parent
SSL_ROOT = HERE.parents[1]
if str(SSL_ROOT) not in sys.path:
    sys.path.insert(0, str(SSL_ROOT))

from student import models as torch_models  # noqa: E402
from student.coral.keras_models import build_model  # noqa: E402


SCRATCH_TAGS = {
    "tiny": "from_scratch_tiny_ai8x_noaug_val-m1-fbf2_seed42_08-05-2026_17-02-13_m1val_ai8x_noaug",
    "small": "from_scratch_small_ai8x_noaug_val-m1-fbf2_seed42_08-05-2026_20-28-42_m1val_ai8x_noaug",
    "resnet": "from_scratch_resnet_ai8x_noaug_val-m1-fbf2_seed42_08-05-2026_21-17-51_m1val_ai8x_noaug",
}
SUBJECTS = ["f1", "f2", "f3", "m1", "m2", "m3", "m4"]


def preprocess_ai8x(X: np.ndarray) -> np.ndarray:
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    X = (X + 1.5) / 3.0
    X = np.clip(X, 0.0, 1.0)
    X = np.round((X - 0.5) * 256.0)
    X = np.clip(X, -128.0, 127.0) / 128.0
    return X.astype("f4")


def preprocess_raw(X: np.ndarray) -> np.ndarray:
    # WISDM students trained with student_input_scale="raw": float32 + channels-first,
    # no rescaling (matches train_distill.preprocess_adl_input raw branch).
    X = X.astype("f4")
    X = np.transpose(X, (0, 2, 1))
    return X.astype("f4")


def preprocess(X: np.ndarray, input_scale: str) -> np.ndarray:
    if input_scale == "ai8x":
        return preprocess_ai8x(X)
    if input_scale == "raw":
        return preprocess_raw(X)
    raise ValueError(f"Unsupported input_scale: {input_scale}")


def to_keras_input(X_nct: np.ndarray, layout: str = "time_width") -> np.ndarray:
    x_ntc = np.transpose(X_nct, (0, 2, 1))
    if layout == "time_width":
        return x_ntc[:, None, :, :].astype("f4")
    if layout == "time_width_h8":
        return np.repeat(x_ntc[:, None, :, :], 8, axis=1).astype("f4")
    if layout == "time_height":
        return x_ntc[:, :, None, :].astype("f4")
    raise ValueError(f"Unsupported layout: {layout}")


def torch_model(name: str, num_classes: int = 5):
    classes = {
        "tiny": torch_models.TinyStudent,
        "small": torch_models.SmallStudent,
        "resnet": torch_models.ResNetStudent,
    }
    if name not in classes:
        raise ValueError(name)
    model = classes[name](num_classes=num_classes)
    model.eval()
    return model


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Unsupported checkpoint format: {type(obj)!r}")


def set_conv(layer: tf.keras.layers.Conv2D, sd: dict[str, torch.Tensor], key: str, layout: str) -> None:
    weight = sd[f"{key}.weight"].detach().cpu().numpy()
    weight = np.transpose(weight, (2, 1, 0))
    if layout in {"time_width", "time_width_h8"}:
        weight = weight[None, :, :, :]
    elif layout == "time_height":
        weight = weight[:, None, :, :]
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    layer.set_weights([weight])


def set_bn(layer: tf.keras.layers.BatchNormalization, sd: dict[str, torch.Tensor], key: str) -> None:
    layer.set_weights(
        [
            sd[f"{key}.weight"].detach().cpu().numpy(),
            sd[f"{key}.bias"].detach().cpu().numpy(),
            sd[f"{key}.running_mean"].detach().cpu().numpy(),
            sd[f"{key}.running_var"].detach().cpu().numpy(),
        ]
    )


def set_dense(layer: tf.keras.layers.Dense, sd: dict[str, torch.Tensor], key: str) -> None:
    weight = sd[f"{key}.weight"].detach().cpu().numpy().T
    bias = sd[f"{key}.bias"].detach().cpu().numpy()
    layer.set_weights([weight, bias])


def set_conv_bn_relu(
    keras_model: tf.keras.Model,
    sd: dict[str, torch.Tensor],
    kprefix: str,
    tprefix: str,
    layout: str,
) -> None:
    set_conv(keras_model.get_layer(f"{kprefix}_conv"), sd, f"{tprefix}.0", layout)
    set_bn(keras_model.get_layer(f"{kprefix}_bn"), sd, f"{tprefix}.1")


def set_res_block(
    keras_model: tf.keras.Model,
    sd: dict[str, torch.Tensor],
    kprefix: str,
    tprefix: str,
    layout: str,
) -> None:
    set_conv(keras_model.get_layer(f"{kprefix}_conv1"), sd, f"{tprefix}.conv1", layout)
    set_bn(keras_model.get_layer(f"{kprefix}_bn1"), sd, f"{tprefix}.bn1")
    set_conv(keras_model.get_layer(f"{kprefix}_conv2"), sd, f"{tprefix}.conv2", layout)
    set_bn(keras_model.get_layer(f"{kprefix}_bn2"), sd, f"{tprefix}.bn2")


def copy_weights(name: str, keras_model: tf.keras.Model, sd: dict[str, torch.Tensor], layout: str) -> None:
    if name == "tiny":
        for idx in [0, 2, 4, 6]:
            set_conv_bn_relu(keras_model, sd, f"features_{idx}", f"features.{idx}", layout)
    elif name == "small":
        for idx in [0, 1, 3, 4, 6, 7, 9]:
            set_conv_bn_relu(keras_model, sd, f"features_{idx}", f"features.{idx}", layout)
    elif name == "resnet":
        set_conv_bn_relu(keras_model, sd, "features_0", "features.0", layout)
        set_res_block(keras_model, sd, "features_1", "features.1", layout)
        set_conv_bn_relu(keras_model, sd, "features_3", "features.3", layout)
        set_res_block(keras_model, sd, "features_4", "features.4", layout)
        set_res_block(keras_model, sd, "features_6", "features.6", layout)
        set_conv_bn_relu(keras_model, sd, "features_8", "features.8", layout)
    else:
        raise ValueError(name)
    set_dense(keras_model.get_layer("classifier"), sd, "classifier")


def representative_dataset(X: np.ndarray, limit: int):
    count = min(limit, len(X))
    for i in range(count):
        yield [X[i : i + 1]]


def convert_float(keras_model: tf.keras.Model, out_path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)


def convert_int8(
    keras_model: tf.keras.Model,
    rep_X: np.ndarray,
    out_path: Path,
    io_type: str = "int8",
) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(rep_X, 128)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    if io_type == "int8":
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    elif io_type == "uint8":
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
    else:
        raise ValueError(f"Unsupported io_type: {io_type}")
    out_path.write_bytes(converter.convert())


def default_checkpoint(model: str, fold: int) -> Path:
    subject = SUBJECTS[fold]
    return SSL_ROOT / "student/checkpoints" / f"{SCRATCH_TAGS[model]}_fold{fold}_{subject}.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tiny", "small", "resnet"], required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, default=SSL_ROOT / "data/adl_30hz_clean")
    parser.add_argument("--out-dir", type=Path, default=HERE / "models")
    parser.add_argument("--rep-samples", type=int, default=128)
    parser.add_argument("--io-type", choices=["int8", "uint8"], default="int8")
    parser.add_argument(
        "--layout",
        choices=["time_width", "time_height", "time_width_h8"],
        default="time_width",
    )
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--input-scale", choices=["ai8x", "raw"], default="ai8x")
    args = parser.parse_args()

    ckpt = args.checkpoint or default_checkpoint(args.model, args.fold)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    X_raw = np.load(args.data_root / "X.npy")
    X_pre = preprocess(X_raw, args.input_scale)
    X_keras = to_keras_input(X_pre, args.layout)

    sd = load_state_dict(ckpt)
    torch_net = torch_model(args.model, num_classes=args.num_classes)
    torch_net.load_state_dict(sd)
    torch_net.eval()

    keras_net = build_model(args.model, num_classes=args.num_classes, layout=args.layout)
    copy_weights(args.model, keras_net, sd, args.layout)

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_pre), size=min(32, len(X_pre)), replace=False)
    with torch.no_grad():
        torch_logits = torch_net(torch.from_numpy(X_pre[sample_idx])).numpy()
    keras_logits = np.concatenate(
        [keras_net.predict(X_keras[i : i + 1], verbose=0) for i in sample_idx],
        axis=0,
    )
    max_abs = float(np.max(np.abs(torch_logits - keras_logits)))
    print(f"PyTorch/Keras max abs logit diff: {max_abs:.8f}")
    if max_abs > 1e-4:
        raise RuntimeError("Keras copied-weight model does not match PyTorch closely enough")

    layout_suffix = "" if args.layout == "time_width" else f"_{args.layout}"
    stem = f"{args.model}_scratch_fold{args.fold}{layout_suffix}"
    convert_float(keras_net, args.out_dir / f"{stem}_float.tflite")
    quant_suffix = "int8" if args.io_type == "int8" else "uint8"
    convert_int8(keras_net, X_keras, args.out_dir / f"{stem}_{quant_suffix}.tflite", args.io_type)
    np.save(args.out_dir / f"{stem}_keras_input.npy", X_keras.astype("f4"))
    print(f"Wrote {args.out_dir / f'{stem}_float.tflite'}")
    print(f"Wrote {args.out_dir / f'{stem}_{quant_suffix}.tflite'}")


if __name__ == "__main__":
    main()
