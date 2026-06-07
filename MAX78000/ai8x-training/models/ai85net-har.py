###################################################################################################
#
# HAR student networks for AI85 (MAX78000).
#
# Ports of TinyStudent, FastStudent, FastTinyStudent, and ResNetStudent from
# ssl-wearables/student/models.py to ai8x quantization-aware modules.
#
# Topology is kept identical (channels, kernel sizes, downsampling schedule) so
# float checkpoints from the original models can be remapped key-by-key (see
# port_har_checkpoint.py) and used to warm-start QAT.
#
# MAX78000 hardware compliance:
#   - Conv1d kernel sizes 3 and 5 (within 1-9 limit), stride=1, groups=1
#   - Padding 0/1/2 only
#   - Activations: ReLU (or none) only
#   - Channels capped at 64 to avoid the >64-channel weight-memory penalty
#   - Skip connections via ai8x.Add (element-wise add)
#   - BN on every conv -- folded into the conv at QAT/quantize time, which is
#     why ai8x asserts bias=True whenever batchnorm='Affine'
#
###################################################################################################
"""
HAR student networks: ai85hartiny, ai85harsmall, ai85harfast,
ai85harfasttiny, and ai85harresnet.
"""
import torch.nn as nn

import ai8x


class _StudentResBlock(nn.Module):
    """Residual block matching ssl-wearables/student/models.py:StudentResBlock.

    Float math:
        out = ReLU(BN(conv1(x)))
        out = BN(conv2(out))
        out = out + x
        return ReLU(out)

    The post-add ReLU is kept as a standalone nn.ReLU so float math is preserved
    bit-for-bit during QAT training. At synthesis time it must fuse into either
    the eltwise op or the next layer's activation -- inspect the yamlwriter
    output before trusting the synthesized graph.
    """

    def __init__(self, channels, k=3, **kwargs):
        super().__init__()
        pad = k // 2
        # conv1: Conv -> BN -> ReLU (bias required by ai8x when BN='Affine').
        self.conv1 = ai8x.FusedConv1dBNReLU(
            channels, channels, k, padding=pad, stride=1, bias=True, **kwargs,
        )
        # conv2: Conv -> BN, no activation (ReLU happens after the eltwise add).
        self.conv2 = ai8x.Conv1d(
            channels, channels, k, padding=pad, stride=1,
            batchnorm='Affine', activation=None, bias=True, **kwargs,
        )
        self.add = ai8x.Add()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.add(out, identity)
        return self.relu(out)


class AI85HARTinyStudent(nn.Module):
    """~9.3 K params, ~9 KiB int8 weights.

    Mirrors ssl-wearables/student/models.py:TinyStudent.
    Trace (input 3 x 300):
      Conv(3->16,  k=5)        -> (16, 300)
      MaxPool /2               -> (16, 150)
      Conv(16->32, k=5)        -> (32, 150)
      MaxPool /5               -> (32,  30)
      Conv(32->32, k=3)        -> (32,  30)
      MaxPool /5               -> (32,   6)
      Conv(32->32, k=3)        -> (32,   6)
      AvgPool /6               -> (32,   1)
      Linear(32 -> num_classes)
    """

    def __init__(self, num_classes=5, num_channels=3,
                 dimensions=(300, 1),  # pylint: disable=unused-argument
                 bias=True,            # pylint: disable=unused-argument
                 **kwargs):
        super().__init__()

        self.conv1 = ai8x.FusedConv1dBNReLU(num_channels, 16, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.pool1 = ai8x.MaxPool1d(2, stride=2, **kwargs)

        self.conv2 = ai8x.FusedConv1dBNReLU(16, 32, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.pool2 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv3 = ai8x.FusedConv1dBNReLU(32, 32, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.pool3 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv4 = ai8x.FusedConv1dBNReLU(32, 32, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.gap = ai8x.AvgPool1d(6, **kwargs)

        self.fc = ai8x.Linear(32, num_classes, bias=True, wide=True, **kwargs)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.conv3(x)
        x = self.pool3(x)
        x = self.conv4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class AI85HARSmallStudent(nn.Module):
    """~74 K params plain CNN student.

    Mirrors ssl-wearables/student/models.py:SmallStudent.
    Trace (input 3 x 300):
      Conv(3->32,  k=5)       -> (32, 300)
      Conv(32->32, k=5)       -> (32, 300)
      MaxPool /2              -> (32, 150)
      Conv(32->64, k=5)       -> (64, 150)
      Conv(64->64, k=5)       -> (64, 150)
      MaxPool /5              -> (64,  30)
      Conv(64->64, k=3)       -> (64,  30)
      Conv(64->64, k=3)       -> (64,  30)
      MaxPool /5              -> (64,   6)
      Conv(64->64, k=3)       -> (64,   6)
      AvgPool /6              -> (64,   1)
      Linear(64 -> num_classes)
    """

    def __init__(self, num_classes=5, num_channels=3,
                 dimensions=(300, 1),  # pylint: disable=unused-argument
                 bias=True,            # pylint: disable=unused-argument
                 **kwargs):
        super().__init__()

        self.conv1 = ai8x.FusedConv1dBNReLU(num_channels, 32, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.conv2 = ai8x.FusedConv1dBNReLU(32, 32, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.pool1 = ai8x.MaxPool1d(2, stride=2, **kwargs)

        self.conv3 = ai8x.FusedConv1dBNReLU(32, 64, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.conv4 = ai8x.FusedConv1dBNReLU(64, 64, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.pool2 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv5 = ai8x.FusedConv1dBNReLU(64, 64, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.conv6 = ai8x.FusedConv1dBNReLU(64, 64, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.pool3 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv7 = ai8x.FusedConv1dBNReLU(64, 64, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.gap = ai8x.AvgPool1d(6, **kwargs)

        self.fc = ai8x.Linear(64, num_classes, bias=True, wide=True, **kwargs)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool2(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.pool3(x)
        x = self.conv7(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class AI85HARFastStudent(nn.Module):
    """~17 K params speed-oriented student.

    Mirrors ssl-wearables/student/models.py:FastStudent.
    Trace (input 3 x 300):
      Conv(3->32, k=5)         -> (32, 300)
      MaxPool /5               -> (32,  60)
      Conv(32->64, k=3)        -> (64,  60)
      MaxPool /5               -> (64,  12)
      Conv(64->64, k=3)        -> (64,  12)
      AvgPool /12              -> (64,   1)
      Linear(64 -> num_classes)
    """

    def __init__(self, num_classes=5, num_channels=3,
                 dimensions=(300, 1),  # pylint: disable=unused-argument
                 bias=True,            # pylint: disable=unused-argument
                 **kwargs):
        super().__init__()

        self.conv1 = ai8x.FusedConv1dBNReLU(num_channels, 32, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.pool1 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv2 = ai8x.FusedConv1dBNReLU(32, 64, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.pool2 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv3 = ai8x.FusedConv1dBNReLU(64, 64, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.gap = ai8x.AvgPool1d(12, **kwargs)

        self.fc = ai8x.Linear(64, num_classes, bias=True, wide=True, **kwargs)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.conv3(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class AI85HARFastTinyStudent(nn.Module):
    """~5 K params narrow speed-oriented student.

    Mirrors ssl-wearables/student/models.py:FastTinyStudent.
    Trace (input 3 x 300):
      Conv(3->16, k=5)         -> (16, 300)
      MaxPool /5               -> (16,  60)
      Conv(16->32, k=3)        -> (32,  60)
      MaxPool /5               -> (32,  12)
      Conv(32->32, k=3)        -> (32,  12)
      AvgPool /12              -> (32,   1)
      Linear(32 -> num_classes)
    """

    def __init__(self, num_classes=5, num_channels=3,
                 dimensions=(300, 1),  # pylint: disable=unused-argument
                 bias=True,            # pylint: disable=unused-argument
                 **kwargs):
        super().__init__()

        self.conv1 = ai8x.FusedConv1dBNReLU(num_channels, 16, 5, padding=2, stride=1,
                                            bias=True, **kwargs)
        self.pool1 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv2 = ai8x.FusedConv1dBNReLU(16, 32, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.pool2 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv3 = ai8x.FusedConv1dBNReLU(32, 32, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.gap = ai8x.AvgPool1d(12, **kwargs)

        self.fc = ai8x.Linear(32, num_classes, bias=True, wide=True, **kwargs)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.conv3(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class AI85HARResNetStudent(nn.Module):
    """~75 K params, ~73 KiB int8 weights.

    Mirrors ssl-wearables/student/models.py:ResNetStudent.
    Trace (input 3 x 300):
      Conv(3->32, k=5)         -> (32, 300)   stem
      ResBlock(32, k=3)        -> (32, 300)   res1
      MaxPool /2               -> (32, 150)
      Conv(32->64, k=3)        -> (64, 150)   conv2
      ResBlock(64, k=3)        -> (64, 150)   res2
      MaxPool /5               -> (64,  30)
      ResBlock(64, k=3)        -> (64,  30)   res3
      MaxPool /5               -> (64,   6)
      Conv(64->64, k=3)        -> (64,   6)   conv4
      AvgPool /6               -> (64,   1)
      Linear(64 -> num_classes)
    """

    def __init__(self, num_classes=5, num_channels=3,
                 dimensions=(300, 1),  # pylint: disable=unused-argument
                 bias=True,            # pylint: disable=unused-argument
                 **kwargs):
        super().__init__()

        self.stem = ai8x.FusedConv1dBNReLU(num_channels, 32, 5, padding=2, stride=1,
                                           bias=True, **kwargs)
        self.res1 = _StudentResBlock(32, k=3, **kwargs)
        self.pool1 = ai8x.MaxPool1d(2, stride=2, **kwargs)

        self.conv2 = ai8x.FusedConv1dBNReLU(32, 64, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.res2 = _StudentResBlock(64, k=3, **kwargs)
        self.pool2 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.res3 = _StudentResBlock(64, k=3, **kwargs)
        self.pool3 = ai8x.MaxPool1d(5, stride=5, **kwargs)

        self.conv4 = ai8x.FusedConv1dBNReLU(64, 64, 3, padding=1, stride=1,
                                            bias=True, **kwargs)
        self.gap = ai8x.AvgPool1d(6, **kwargs)

        self.fc = ai8x.Linear(64, num_classes, bias=True, wide=True, **kwargs)

    def forward(self, x):
        x = self.stem(x)
        x = self.res1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.res2(x)
        x = self.pool2(x)
        x = self.res3(x)
        x = self.pool3(x)
        x = self.conv4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def ai85hartiny(pretrained=False, **kwargs):
    """Construct an AI85HARTinyStudent model."""
    assert not pretrained
    return AI85HARTinyStudent(**kwargs)


def ai85harsmall(pretrained=False, **kwargs):
    """Construct an AI85HARSmallStudent model."""
    assert not pretrained
    return AI85HARSmallStudent(**kwargs)


def ai85harfast(pretrained=False, **kwargs):
    """Construct an AI85HARFastStudent model."""
    assert not pretrained
    return AI85HARFastStudent(**kwargs)


def ai85harfasttiny(pretrained=False, **kwargs):
    """Construct an AI85HARFastTinyStudent model."""
    assert not pretrained
    return AI85HARFastTinyStudent(**kwargs)


def ai85harresnet(pretrained=False, **kwargs):
    """Construct an AI85HARResNetStudent model."""
    assert not pretrained
    return AI85HARResNetStudent(**kwargs)


models = [
    {'name': 'ai85hartiny', 'min_input': 1, 'dim': 1},
    {'name': 'ai85harsmall', 'min_input': 1, 'dim': 1},
    {'name': 'ai85harfast', 'min_input': 1, 'dim': 1},
    {'name': 'ai85harfasttiny', 'min_input': 1, 'dim': 1},
    {'name': 'ai85harresnet', 'min_input': 1, 'dim': 1},
]
