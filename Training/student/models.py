"""
Candidate student networks for the MAX78000 Feather board.

All architectures here obey the MAX78000 hardware constraints:
- Conv1d: kernel length 1-9, stride 1, groups=1, zero padding
- Activations: ReLU only
- Downsampling: MaxPool1d / AvgPool1d (stride 1-16, kernel 1-16, no padding)
- Skip connections: element-wise add (residual)
- Channels kept <=64 to avoid the >64-channel weight-memory sharing penalty
- Final Linear: <=1024 in, <=1024 out

Default input: (batch, 3, 300)  -- 3-axis accelerometer, 10s window @ 30 Hz.
Output: (batch, num_classes) logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv_bn_relu(in_ch: int, out_ch: int, k: int) -> nn.Sequential:
    """Conv1d + BN + ReLU. Zero padding (k must be odd)."""
    pad = k // 2
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=pad, bias=False),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True),
    )


def _final_pool_len(input_len: int) -> int:
    if input_len % 50 != 0:
        raise ValueError(
            f"input_len={input_len} is incompatible with the student pooling "
            "schedule; expected a multiple of 50"
        )
    pool_len = input_len // 50
    if pool_len < 1:
        raise ValueError("input_len is too short for the student pooling schedule")
    return pool_len


class StudentResBlock(nn.Module):
    """Residual block: Conv-BN-ReLU-Conv-BN + skip + ReLU.

    Post-activation (ResNet-V1) ordering -- maps cleanly onto
    ai8x.FusedConv1dBNReLU when we later port to QAT.

    Skip is identity (no projection); requires same channel count
    in and out.
    """

    def __init__(self, channels: int, k: int = 3):
        super().__init__()
        pad = k // 2
        self.conv1 = nn.Conv1d(channels, channels, k, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, k, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return self.relu(out)


class TinyStudent(nn.Module):
    """Minimum-viable student. ~9 K params.

    Use this as a sanity-floor baseline -- if a from-scratch tiny
    student hits >0.5 F1 on ADL, the dataset is doable; if not,
    something is wrong with the data pipeline.

    Trace (input 3x300):
      Conv(3->16, k=5)         -> (16, 300)
      MaxPool /2               -> (16, 150)
      Conv(16->32, k=5)        -> (32, 150)
      MaxPool /5               -> (32, 30)
      Conv(32->32, k=3)        -> (32, 30)
      MaxPool /5               -> (32, 6)
      Conv(32->32, k=3)        -> (32, 6)
      AvgPool /6               -> (32, 1)
      Flatten -> Linear(32->C)
    """

    def __init__(self, num_classes: int = 5, input_len: int = 300):
        super().__init__()
        final_pool = _final_pool_len(input_len)
        self.features = nn.Sequential(
            _conv_bn_relu(3, 16, k=5),
            nn.MaxPool1d(2, stride=2),

            _conv_bn_relu(16, 32, k=5),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(32, 32, k=3),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(32, 32, k=3),
            nn.AvgPool1d(final_pool),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class SmallStudent(nn.Module):
    """Recommended default. ~75 K params, ~73 KiB at 8-bit.

    Plain CNN, two convs per stage, channels capped at 64. Mirrors
    the teacher's 4-stage downsampling pattern (300 -> 150 -> 30 -> 6 -> 1)
    so distillation has matching temporal granularity at each stage if
    we want to add intermediate-layer hints later.

    Trace (input 3x300):
      Conv(3->32, k=5)         -> (32, 300)
      Conv(32->32, k=5)        -> (32, 300)
      MaxPool /2               -> (32, 150)

      Conv(32->64, k=5)        -> (64, 150)
      Conv(64->64, k=5)        -> (64, 150)
      MaxPool /5               -> (64, 30)

      Conv(64->64, k=3)        -> (64, 30)
      Conv(64->64, k=3)        -> (64, 30)
      MaxPool /5               -> (64, 6)

      Conv(64->64, k=3)        -> (64, 6)
      AvgPool /6               -> (64, 1)
      Flatten -> Linear(64->C)
    """

    def __init__(self, num_classes: int = 5, input_len: int = 300):
        super().__init__()
        final_pool = _final_pool_len(input_len)
        self.features = nn.Sequential(
            _conv_bn_relu(3, 32, k=5),
            _conv_bn_relu(32, 32, k=5),
            nn.MaxPool1d(2, stride=2),

            _conv_bn_relu(32, 64, k=5),
            _conv_bn_relu(64, 64, k=5),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(64, 64, k=3),
            _conv_bn_relu(64, 64, k=3),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(64, 64, k=3),
            nn.AvgPool1d(final_pool),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class ResNetStudent(nn.Module):
    """Residual student. ~80 K params.

    Same downsampling schedule as SmallStudent but each stage has a
    StudentResBlock for an identity skip connection (element-wise add
    is supported on MAX78000). Useful if SmallStudent under-fits.

    Trace (input 3x300):
      Conv(3->32, k=5)         -> (32, 300)
      ResBlock(32, k=3)        -> (32, 300)
      MaxPool /2               -> (32, 150)

      Conv(32->64, k=3)        -> (64, 150)
      ResBlock(64, k=3)        -> (64, 150)
      MaxPool /5               -> (64, 30)

      ResBlock(64, k=3)        -> (64, 30)
      MaxPool /5               -> (64, 6)

      Conv(64->64, k=3)        -> (64, 6)
      AvgPool /6               -> (64, 1)
      Flatten -> Linear(64->C)
    """

    def __init__(self, num_classes: int = 5, input_len: int = 300):
        super().__init__()
        final_pool = _final_pool_len(input_len)
        self.features = nn.Sequential(
            _conv_bn_relu(3, 32, k=5),
            StudentResBlock(32, k=3),
            nn.MaxPool1d(2, stride=2),

            _conv_bn_relu(32, 64, k=3),
            StudentResBlock(64, k=3),
            nn.MaxPool1d(5, stride=5),

            StudentResBlock(64, k=3),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(64, 64, k=3),
            nn.AvgPool1d(final_pool),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class FastStudent(nn.Module):
    """Speed-oriented student. ~17 K params.

    This model is designed to reduce MAX78000 inference cycles rather than
    minimize parameter count. It performs only one convolution at the full
    300-sample temporal resolution, then aggressively downsamples before using
    wider 64-channel layers. The channel widths still stay <=64 and all ops
    follow the same MAX78000-safe Conv1d/BN/ReLU/pool pattern.

    Trace (input 3x300):
      Conv(3->32, k=5)         -> (32, 300)
      MaxPool /5               -> (32, 60)
      Conv(32->64, k=3)        -> (64, 60)
      MaxPool /5               -> (64, 12)
      Conv(64->64, k=3)        -> (64, 12)
      AvgPool /12              -> (64, 1)
      Flatten -> Linear(64->C)
    """

    def __init__(self, num_classes: int = 5, input_len: int = 300):
        super().__init__()
        self.features = nn.Sequential(
            _conv_bn_relu(3, 32, k=5),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(32, 64, k=3),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(64, 64, k=3),
            nn.AvgPool1d(12),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class FastTinyStudent(nn.Module):
    """Smaller speed-oriented student. ~5 K params.

    This is a narrower version of FastStudent intended to challenge TinyStudent
    on MAX78000 cycles and memory. It keeps the same aggressive temporal
    downsampling but halves the channel widths so the mid-resolution 60-sample
    stage is cheaper.

    Trace (input 3x300):
      Conv(3->16, k=5)         -> (16, 300)
      MaxPool /5               -> (16, 60)
      Conv(16->32, k=3)        -> (32, 60)
      MaxPool /5               -> (32, 12)
      Conv(32->32, k=3)        -> (32, 12)
      AvgPool /12              -> (32, 1)
      Flatten -> Linear(32->C)
    """

    def __init__(self, num_classes: int = 5, input_len: int = 300):
        super().__init__()
        self.features = nn.Sequential(
            _conv_bn_relu(3, 16, k=5),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(16, 32, k=3),
            nn.MaxPool1d(5, stride=5),

            _conv_bn_relu(32, 32, k=3),
            nn.AvgPool1d(12),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


STUDENT_REGISTRY = {
    "tiny": TinyStudent,
    "fast": FastStudent,
    "fasttiny": FastTinyStudent,
    "small": SmallStudent,
    "resnet": ResNetStudent,
}


def build_student(name: str, num_classes: int = 5, input_len: int = 300) -> nn.Module:
    if name not in STUDENT_REGISTRY:
        raise ValueError(
            f"Unknown student '{name}'. Choose from {list(STUDENT_REGISTRY)}"
        )
    return STUDENT_REGISTRY[name](num_classes=num_classes, input_len=input_len)


# ---------------------------------------------------------------------------
# Budget audit
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_int8_weight_memory_kib(model: nn.Module) -> float:
    """Estimate int8 weight memory cost (KiB), with the MAX78000 >64-channel
    sharing penalty applied to Conv1d/Linear kernels.

    The accelerator has 64 processors. When in_channels or out_channels
    exceeds 64, weight memory is shared across processor groups -- the
    effective cost is multiplied by ceil(max(in,out)/64).

    BatchNorm parameters are folded into the preceding conv at QAT time,
    so they are not counted separately here.
    """
    total_bytes = 0
    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            in_ch, out_ch = m.in_channels, m.out_channels
            k = m.kernel_size[0]
            base_bytes = in_ch * out_ch * k
            penalty = max(1, -(-max(in_ch, out_ch) // 64))  # ceil division
            total_bytes += base_bytes * penalty
            if m.bias is not None:
                total_bytes += out_ch
        elif isinstance(m, nn.Linear):
            in_f, out_f = m.in_features, m.out_features
            base_bytes = in_f * out_f
            penalty = max(1, -(-max(in_f, out_f) // 64))
            total_bytes += base_bytes * penalty
            if m.bias is not None:
                total_bytes += out_f
    return total_bytes / 1024.0


def audit(model: nn.Module, input_shape=(1, 3, 300)) -> dict:
    """Run a forward pass with intermediate-tensor inspection. Returns a
    dict of headline numbers and prints a human-readable report.
    """
    model.eval()
    params = count_parameters(model)
    weight_kib = estimate_int8_weight_memory_kib(model)

    # Walk the top-level features Sequential and record output shapes
    shapes = []
    x = torch.zeros(*input_shape)
    if hasattr(model, "features"):
        h = x
        for i, layer in enumerate(model.features):
            h = layer(h)
            shapes.append((i, layer.__class__.__name__, tuple(h.shape)))
        h = torch.flatten(h, 1)
        shapes.append((len(model.features), "Flatten", tuple(h.shape)))
        out = model.classifier(h)
        shapes.append((len(model.features) + 1, "Linear", tuple(out.shape)))

    max_tensor_kib = 0.0
    for _, _, shp in shapes:
        # int8 byte cost = product of all dims except batch
        elems = 1
        for d in shp[1:]:
            elems *= d
        max_tensor_kib = max(max_tensor_kib, elems / 1024.0)

    print(f"Model: {model.__class__.__name__}")
    print(f"  Parameters:        {params:,}")
    print(f"  Int8 weights:      {weight_kib:7.2f} KiB / 432 KiB budget")
    print(f"  Max tensor (int8): {max_tensor_kib:7.2f} KiB / 32  KiB budget")
    print("  Layer trace:")
    for i, cls, shp in shapes:
        print(f"    [{i:2d}] {cls:20s} -> {shp}")
    return {
        "params": params,
        "weight_kib": weight_kib,
        "max_tensor_kib": max_tensor_kib,
        "shapes": shapes,
    }


if __name__ == "__main__":
    for name in STUDENT_REGISTRY:
        print("=" * 60)
        m = build_student(name, num_classes=5)
        audit(m)
        print()
