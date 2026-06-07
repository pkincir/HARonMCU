#!/usr/bin/env python3
"""Build dummy-weight HAR architectures to bisect the tiny EdgeTPU Invoke hang.

The hang is weight-independent, so we probe architecture variants with random
weights and only care whether the compiled model runs vs hangs on-device.

Pooling schedule is fixed (300 ->/2 150 ->/5 30 ->/5 6 ->avg6 1). A spec is a
list of stages: (n_convs, width, kernel, pool_type, pool_size).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
SSL_ROOT = HERE.parents[1]
if str(SSL_ROOT) not in sys.path:
    sys.path.insert(0, str(SSL_ROOT))

from student.coral import keras_models as K  # noqa: E402
from student.coral.export_tflite import convert_int8, preprocess_ai8x, to_keras_input  # noqa: E402

LAYOUT = "time_width"

SPECS = {
    # name: [(n_convs, width, kernel, pool_type, pool_size), ...]
    "A_small":      [(2, 32, 5, "max", 2), (2, 64, 5, "max", 5), (2, 64, 3, "max", 5), (1, 64, 3, "avg", 6)],
    "E_padtiny":    [(1, 32, 5, "max", 2), (1, 32, 5, "max", 5), (1, 32, 3, "max", 5), (1, 32, 3, "avg", 6)],
    "W_tinydepth_wide":   [(1, 32, 5, "max", 2), (1, 64, 5, "max", 5), (1, 64, 3, "max", 5), (1, 64, 3, "avg", 6)],
    "D_smalldepth_narrow":[(2, 32, 5, "max", 2), (2, 32, 5, "max", 5), (2, 32, 3, "max", 5), (1, 32, 3, "avg", 6)],
    # mid-size probes to bisect the 29->42 KiB hang threshold (depth 4, 1 conv/stage):
    "M_mid48":      [(1, 32, 5, "max", 2), (1, 48, 5, "max", 5), (1, 48, 3, "max", 5), (1, 48, 3, "avg", 6)],
    "M_stage2wide": [(1, 32, 5, "max", 2), (1, 64, 5, "max", 5), (1, 32, 3, "max", 5), (1, 32, 3, "avg", 6)],
}


def build(spec, num_classes=5):
    inputs = tf.keras.Input(batch_shape=K._input_shape(LAYOUT), name="input")
    x = inputs
    idx = 0
    for (n_convs, width, kernel, pool, psize) in spec:
        for _ in range(n_convs):
            x = K._conv_bn_relu(x, width, kernel, f"features_{idx}", LAYOUT)
            idx += 1
        if pool == "max":
            x = K._max_pool(x, psize, f"features_{idx}", LAYOUT)
        else:
            x = K._avg_pool(x, psize, f"features_{idx}", LAYOUT)
        idx += 1
    x = tf.keras.layers.Flatten(name="flatten")(x)
    out = tf.keras.layers.Dense(num_classes, name="classifier")(x)
    return tf.keras.Model(inputs, out, name="probe")


def main():
    name = sys.argv[1]
    out_dir = HERE / "models_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    X = np.load(SSL_ROOT / "data/adl_30hz_clean/X.npy")
    Xk = to_keras_input(preprocess_ai8x(X), LAYOUT)
    tf.random.set_seed(0)
    m = build(SPECS[name])
    n_conv = sum(s[0] for s in SPECS[name])
    print(f"{name}: convs={n_conv} widths={[s[1] for s in SPECS[name]]}")
    convert_int8(m, Xk, out_dir / f"{name}_int8.tflite", "int8")
    print(f"Wrote {out_dir / f'{name}_int8.tflite'}")


if __name__ == "__main__":
    main()
