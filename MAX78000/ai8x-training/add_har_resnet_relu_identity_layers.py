#!/usr/bin/env python3
"""Insert identity Conv1d layers used to materialize post-residual ReLUs.

The MAX78000 synthesis flow allows residual adds as passthrough/eltwise layers,
but passthrough layers cannot also apply an activation.  The matching YAML uses
1x1 identity Conv1d layers after each residual add, so the quantized checkpoint
needs identity weights for those layers in the same order.
"""

from __future__ import annotations

import argparse
import copy
from collections import OrderedDict

import torch


IDENTITY_LAYERS = (
    ("res1.relu_Conv_1", 32, "conv2."),
    ("res2.relu_Conv_1", 64, "res3.conv1."),
    ("res3.relu_Conv_1", 64, "conv4."),
)


def identity_conv1d(channels: int) -> torch.Tensor:
    weight = torch.zeros((channels, channels, 1), dtype=torch.float32)
    for channel in range(channels):
        weight[channel, channel, 0] = 64.0
    return weight


def layer_entries(name: str, channels: int) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (
            (f"{name}.output_shift", torch.tensor([1.0])),
            (f"{name}.weight_bits", torch.tensor([8.0])),
            (f"{name}.bias_bits", torch.tensor([8.0])),
            (f"{name}.quantize_activation", torch.tensor([1.0])),
            (f"{name}.adjust_output_shift", torch.tensor([0.0])),
            (f"{name}.shift_quantile", torch.tensor([1.0])),
            (f"{name}.op.weight", identity_conv1d(channels)),
        )
    )


def insert_before_anchor(
    state_dict: OrderedDict[str, torch.Tensor],
    name: str,
    channels: int,
    anchor_prefix: str,
) -> OrderedDict[str, torch.Tensor]:
    new_state = OrderedDict()
    inserted = False

    for key, value in state_dict.items():
        clean_key = key.replace("module.", "")
        if clean_key.startswith(f"{name}."):
            continue

        if not inserted and clean_key.startswith(anchor_prefix):
            new_state.update(layer_entries(name, channels))
            inserted = True

        new_state[clean_key] = value

    if not inserted:
        raise RuntimeError(f"Could not find insertion anchor {anchor_prefix!r}")

    return new_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_checkpoint")
    parser.add_argument("output_checkpoint")
    args = parser.parse_args()

    checkpoint = torch.load(args.input_checkpoint, map_location="cpu")
    patched = copy.deepcopy(checkpoint)

    state = patched["state_dict"]
    for name, channels, anchor in IDENTITY_LAYERS:
        state = insert_before_anchor(state, name, channels, anchor)

    patched["state_dict"] = state
    torch.save(patched, args.output_checkpoint)


if __name__ == "__main__":
    main()
