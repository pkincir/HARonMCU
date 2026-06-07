"""Teacher architectures for WISDM distillation experiments.

Teachers only need to obey the training/distillation API:
    forward((B, 3, 300)) -> logits (B, num_classes)

They are intentionally not constrained by the MAX78000 accelerator rules; only
the final student models in ``student.models`` need to satisfy those.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionModule(nn.Module):
    """1D Inception block with multi-scale temporal kernels."""

    def __init__(
        self,
        in_ch: int,
        nf: int = 80,
        bottleneck: int = 32,
        kernels: tuple[int, ...] = (9, 19, 39),
    ):
        super().__init__()
        if any(k % 2 == 0 for k in kernels):
            raise ValueError(f"Expected odd kernel sizes, got {kernels}")

        self.use_bottleneck = in_ch > 1
        branch_ch = bottleneck if self.use_bottleneck else in_ch
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_ch, branch_ch, kernel_size=1, bias=False)
        else:
            self.bottleneck = nn.Identity()

        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    branch_ch,
                    nf,
                    kernel_size=k,
                    padding=k // 2,
                    bias=False,
                )
                for k in kernels
            ]
        )
        self.pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_ch, nf, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(nf * (len(kernels) + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        branches = [conv(z) for conv in self.convs]
        branches.append(self.pool_conv(self.pool(x)))
        return F.relu(self.bn(torch.cat(branches, dim=1)))


class ISPLInception(nn.Module):
    """Inception-style 1D CNN teacher for accelerometer windows."""

    def __init__(
        self,
        num_classes: int = 18,
        input_len: int = 300,
        in_ch: int = 3,
        nf: int = 80,
        depth: int = 6,
        kernels: tuple[int, ...] = (9, 19, 39),
    ):
        super().__init__()
        del input_len  # Length is preserved by stride-1 convolutions and GAP.

        out_ch = nf * (len(kernels) + 1)
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()

        ch = in_ch
        residual_ch = in_ch
        for depth_idx in range(depth):
            self.blocks.append(InceptionModule(ch, nf=nf, kernels=kernels))
            ch = out_ch
            if depth_idx % 3 == 2:
                self.shortcuts.append(
                    nn.Sequential(
                        nn.Conv1d(residual_ch, out_ch, kernel_size=1, bias=False),
                        nn.BatchNorm1d(out_ch),
                    )
                )
                residual_ch = out_ch
            else:
                self.shortcuts.append(nn.Identity())

        self.head = nn.Linear(out_ch, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        for block, shortcut in zip(self.blocks, self.shortcuts):
            x = block(x)
            if not isinstance(shortcut, nn.Identity):
                x = F.relu(x + shortcut(residual))
                residual = x
        return x.mean(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


class STFTFront(nn.Module):
    """Convert raw accelerometer windows into log-magnitude spectrograms."""

    def __init__(self, n_fft: int = 64, hop: int = 15, log: bool = True):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.log = log
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, time = x.shape
        window = self.window.to(device=x.device, dtype=x.dtype)
        spec = torch.stft(
            x.reshape(batch * channels, time),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=window,
            center=True,
            return_complex=True,
        ).abs()
        if self.log:
            spec = torch.log1p(spec)
        return spec.reshape(batch, channels, spec.shape[-2], spec.shape[-1])


class SpecResNet(nn.Module):
    """2D CNN over per-axis STFT spectrograms."""

    def __init__(
        self,
        num_classes: int = 18,
        input_len: int = 300,
        width: int = 48,
        n_fft: int = 64,
        hop: int = 15,
    ):
        super().__init__()
        del input_len  # STFT handles the sequence length dynamically.

        self.front = STFTFront(n_fft=n_fft, hop=hop)
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.Sequential(
            self._block(width, width, stride=1),
            self._block(width, 2 * width, stride=2),
            self._block(2 * width, 4 * width, stride=2),
            self._block(4 * width, 8 * width, stride=2),
        )
        self.head = nn.Linear(8 * width, num_classes)

    @staticmethod
    def _block(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.front(x)
        x = self.stem(x)
        x = self.stages(x)
        return x.mean(dim=(-2, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


TEACHER_REGISTRY = {
    "isplinception": ISPLInception,
    "specresnet": SpecResNet,
}


def build_teacher(
    name: str,
    num_classes: int = 18,
    input_len: int = 300,
) -> nn.Module:
    if name not in TEACHER_REGISTRY:
        raise ValueError(
            f"Unknown teacher '{name}'. Choose from {list(TEACHER_REGISTRY)}"
        )
    return TEACHER_REGISTRY[name](num_classes=num_classes, input_len=input_len)
