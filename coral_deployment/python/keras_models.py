"""Keras equivalents of the HAR student PyTorch models.

Conv1d is represented as Conv2D. The default layout uses height=1 and
width=time:

    PyTorch input: (N, C, T)
    Keras input:   (N, 1, T, C)

The optional "time_height" layout uses height=time and width=1:

    Keras input:   (N, T, 1, C)
"""

from __future__ import annotations

import tensorflow as tf


def _kernel(k: int, layout: str) -> tuple[int, int]:
    if layout == "time_width":
        return (1, k)
    if layout == "time_height":
        return (k, 1)
    raise ValueError(f"Unsupported layout: {layout}")


def _pool(width: int, layout: str) -> tuple[int, int]:
    if layout in {"time_width", "time_width_h8"}:
        return (1, width)
    if layout == "time_height":
        return (width, 1)
    raise ValueError(f"Unsupported layout: {layout}")


def _conv_bn_relu(x, out_ch: int, k: int, name: str, layout: str):
    x = tf.keras.layers.Conv2D(
        out_ch,
        kernel_size=_kernel(k, layout),
        padding="same",
        use_bias=False,
        name=f"{name}_conv",
    )(x)
    x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=f"{name}_bn")(x)
    return tf.keras.layers.ReLU(name=f"{name}_relu")(x)


def _res_block(x, channels: int, k: int, name: str, layout: str):
    identity = x
    y = tf.keras.layers.Conv2D(
        channels,
        kernel_size=_kernel(k, layout),
        padding="same",
        use_bias=False,
        name=f"{name}_conv1",
    )(x)
    y = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=f"{name}_bn1")(y)
    y = tf.keras.layers.ReLU(name=f"{name}_relu1")(y)
    y = tf.keras.layers.Conv2D(
        channels,
        kernel_size=_kernel(k, layout),
        padding="same",
        use_bias=False,
        name=f"{name}_conv2",
    )(y)
    y = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=f"{name}_bn2")(y)
    y = tf.keras.layers.Add(name=f"{name}_add")([y, identity])
    return tf.keras.layers.ReLU(name=f"{name}_relu2")(y)


def _max_pool(x, width: int, name: str, layout: str):
    return tf.keras.layers.MaxPooling2D(
        pool_size=_pool(width, layout),
        strides=_pool(width, layout),
        padding="valid",
        name=name,
    )(x)


def _avg_pool(x, width: int, name: str, layout: str):
    if layout == "time_width_h8":
        return tf.keras.layers.AveragePooling2D(
            pool_size=(8, width),
            strides=(8, width),
            padding="valid",
            name=name,
        )(x)
    return tf.keras.layers.AveragePooling2D(
        pool_size=_pool(width, layout),
        strides=_pool(width, layout),
        padding="valid",
        name=name,
    )(x)


def _input_shape(layout: str) -> tuple[int, int, int, int]:
    if layout == "time_width":
        return (1, 1, 300, 3)
    if layout == "time_width_h8":
        return (1, 8, 300, 3)
    if layout == "time_height":
        return (1, 300, 1, 3)
    raise ValueError(f"Unsupported layout: {layout}")


def tiny(num_classes: int = 5, layout: str = "time_width") -> tf.keras.Model:
    inputs = tf.keras.Input(batch_shape=_input_shape(layout), name="input")
    x = _conv_bn_relu(inputs, 16, 5, "features_0", layout)
    x = _max_pool(x, 2, "features_1", layout)
    x = _conv_bn_relu(x, 32, 5, "features_2", layout)
    x = _max_pool(x, 5, "features_3", layout)
    x = _conv_bn_relu(x, 32, 3, "features_4", layout)
    x = _max_pool(x, 5, "features_5", layout)
    x = _conv_bn_relu(x, 32, 3, "features_6", layout)
    x = _avg_pool(x, 6, "features_7", layout)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    outputs = tf.keras.layers.Dense(num_classes, name="classifier")(x)
    return tf.keras.Model(inputs, outputs, name="har_tiny")


def small(num_classes: int = 5, layout: str = "time_width") -> tf.keras.Model:
    inputs = tf.keras.Input(batch_shape=_input_shape(layout), name="input")
    x = _conv_bn_relu(inputs, 32, 5, "features_0", layout)
    x = _conv_bn_relu(x, 32, 5, "features_1", layout)
    x = _max_pool(x, 2, "features_2", layout)
    x = _conv_bn_relu(x, 64, 5, "features_3", layout)
    x = _conv_bn_relu(x, 64, 5, "features_4", layout)
    x = _max_pool(x, 5, "features_5", layout)
    x = _conv_bn_relu(x, 64, 3, "features_6", layout)
    x = _conv_bn_relu(x, 64, 3, "features_7", layout)
    x = _max_pool(x, 5, "features_8", layout)
    x = _conv_bn_relu(x, 64, 3, "features_9", layout)
    x = _avg_pool(x, 6, "features_10", layout)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    outputs = tf.keras.layers.Dense(num_classes, name="classifier")(x)
    return tf.keras.Model(inputs, outputs, name="har_small")


def resnet(num_classes: int = 5, layout: str = "time_width") -> tf.keras.Model:
    inputs = tf.keras.Input(batch_shape=_input_shape(layout), name="input")
    x = _conv_bn_relu(inputs, 32, 5, "features_0", layout)
    x = _res_block(x, 32, 3, "features_1", layout)
    x = _max_pool(x, 2, "features_2", layout)
    x = _conv_bn_relu(x, 64, 3, "features_3", layout)
    x = _res_block(x, 64, 3, "features_4", layout)
    x = _max_pool(x, 5, "features_5", layout)
    x = _res_block(x, 64, 3, "features_6", layout)
    x = _max_pool(x, 5, "features_7", layout)
    x = _conv_bn_relu(x, 64, 3, "features_8", layout)
    x = _avg_pool(x, 6, "features_9", layout)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    outputs = tf.keras.layers.Dense(num_classes, name="classifier")(x)
    return tf.keras.Model(inputs, outputs, name="har_resnet")


def build_model(name: str, num_classes: int = 5, layout: str = "time_width") -> tf.keras.Model:
    if name == "tiny":
        return tiny(num_classes, layout)
    if name == "small":
        return small(num_classes, layout)
    if name == "resnet":
        return resnet(num_classes, layout)
    raise ValueError(f"Unsupported model: {name}")
