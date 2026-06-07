#!/usr/bin/env python3
"""Export TinyStudent zero-padded to 64 channels throughout.

Root cause of the tiny EdgeTPU Invoke hang: the compiled program is below the
Coral Micro TPU runtime's ~30-35 KiB minimum-size threshold (see bisection).
Padding every conv to 64 channels with ZERO weights (and identity-zero BN on
the padded channels) grows the program above the threshold (~42 KiB, like the
known-good probe W) while leaving the network NUMERICALLY IDENTICAL: padded
channels are exactly 0 everywhere and downstream weights for them are 0.
"""
from __future__ import annotations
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
from student.coral import keras_models as K  # noqa: E402
from student.coral.export_tflite import (  # noqa: E402
    convert_float, convert_int8, load_state_dict, preprocess, to_keras_input,
)

LAYOUT = "time_width"
PAD = 64


def padded64_tiny(num_classes=5):
    inputs = tf.keras.Input(batch_shape=K._input_shape(LAYOUT), name="input")
    x = K._conv_bn_relu(inputs, PAD, 5, "features_0", LAYOUT)
    x = K._max_pool(x, 2, "features_1", LAYOUT)
    x = K._conv_bn_relu(x, PAD, 5, "features_2", LAYOUT)
    x = K._max_pool(x, 5, "features_3", LAYOUT)
    x = K._conv_bn_relu(x, PAD, 3, "features_4", LAYOUT)
    x = K._max_pool(x, 5, "features_5", LAYOUT)
    x = K._conv_bn_relu(x, PAD, 3, "features_6", LAYOUT)
    x = K._avg_pool(x, 6, "features_7", LAYOUT)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    out = tf.keras.layers.Dense(num_classes, name="classifier")(x)
    return tf.keras.Model(inputs, out, name="har_tiny_pad64")


def set_padded_conv(net, sd, kname, tkey, in_real, out_real):
    w = sd[f"{tkey}.weight"].detach().cpu().numpy()      # (out_real,in_real,k)
    w = np.transpose(w, (2, 1, 0))[None, :, :, :]        # (1,k,in_real,out_real)
    shape = net.get_layer(kname).get_weights()[0].shape  # (1,k,in_pad,out_pad)
    wp = np.zeros(shape, dtype=w.dtype)
    wp[:, :, :in_real, :out_real] = w
    net.get_layer(kname).set_weights([wp])


def set_padded_bn(net, sd, kname, tkey, out_real):
    def pad(key, fill):
        a = sd[f"{tkey}.{key}"].detach().cpu().numpy()
        o = np.full(PAD, fill, dtype=a.dtype)
        o[:out_real] = a
        return o
    net.get_layer(kname).set_weights(
        [pad("weight", 0.0), pad("bias", 0.0), pad("running_mean", 0.0), pad("running_var", 1.0)]
    )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=SSL_ROOT / "data/adl_30hz_clean")
    ap.add_argument("--out-dir", type=Path, default=HERE / "models_adl_kd_tiny_pad64")
    ap.add_argument("--num-classes", type=int, default=5)
    ap.add_argument("--input-scale", choices=["ai8x", "raw"], default="ai8x")
    ap.add_argument("--fold", type=int, default=0,
                    help="Fold index used in the output filename stem.")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    X_raw = np.load(args.data_root / "X.npy")
    X_pre = preprocess(X_raw, args.input_scale)
    X_keras = to_keras_input(X_pre, LAYOUT)

    sd = load_state_dict(args.checkpoint)
    torch_net = torch_models.TinyStudent(num_classes=args.num_classes).eval()
    torch_net.load_state_dict(sd)

    net = padded64_tiny(args.num_classes)
    # real tiny output channels: features.0=16, .2=32, .4=32, .6=32; inputs: 3,16,32,32
    set_padded_conv(net, sd, "features_0_conv", "features.0.0", 3, 16)
    set_padded_bn(net, sd, "features_0_bn", "features.0.1", 16)
    set_padded_conv(net, sd, "features_2_conv", "features.2.0", 16, 32)
    set_padded_bn(net, sd, "features_2_bn", "features.2.1", 32)
    set_padded_conv(net, sd, "features_4_conv", "features.4.0", 32, 32)
    set_padded_bn(net, sd, "features_4_bn", "features.4.1", 32)
    set_padded_conv(net, sd, "features_6_conv", "features.6.0", 32, 32)
    set_padded_bn(net, sd, "features_6_bn", "features.6.1", 32)
    # classifier dense: real (5,32) -> keras kernel (64,5)
    cw = sd["classifier.weight"].detach().cpu().numpy().T  # (32,5)
    kshape = net.get_layer("classifier").get_weights()[0].shape  # (64,5)
    cwp = np.zeros(kshape, dtype=cw.dtype)
    cwp[:32, :] = cw
    net.get_layer("classifier").set_weights([cwp, sd["classifier.bias"].detach().cpu().numpy()])

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_pre), size=min(32, len(X_pre)), replace=False)
    with torch.no_grad():
        t = torch_net(torch.from_numpy(X_pre[idx])).numpy()
    k = np.concatenate([net.predict(X_keras[i:i + 1], verbose=0) for i in idx], axis=0)
    diff = float(np.max(np.abs(t - k)))
    print(f"PyTorch/pad64-Keras max abs logit diff: {diff:.8f}")
    if diff > 1e-4:
        raise RuntimeError("pad64 model does not match PyTorch")

    stem = f"tiny_pad64_fold{args.fold}"
    convert_float(net, args.out_dir / f"{stem}_float.tflite")
    convert_int8(net, X_keras, args.out_dir / f"{stem}_int8.tflite", "int8")
    print(f"Wrote {args.out_dir / f'{stem}_int8.tflite'}")


if __name__ == "__main__":
    main()
