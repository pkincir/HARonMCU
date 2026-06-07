#!/usr/bin/env python3
"""
Port a float HAR student checkpoint (saved by ssl-wearables/student/train_*.py)
into a Distiller/ai8x-compatible checkpoint that can be loaded with:

    python train.py ... --exp-load-weights-from <output_path>

The source checkpoint is a plain `state_dict` from `student.models.TinyStudent`,
`student.models.SmallStudent`, `student.models.FastStudent`, `student.models.FastTinyStudent`, or
`student.models.ResNetStudent`. Its keys (`features.0.0.weight`,
`features.1.bn1.running_mean`, `classifier.weight`, ...) need to be remapped to
ai8x's `<layer>.op.<weight|bias>` and `<layer>.bn.<...>` naming convention.

The script builds a fresh ai8x model so ai8x-specific buffers
(`output_shift`, `weight_bits`, etc.) are present in the output state_dict
with their default values -- otherwise distiller's `load_lean_checkpoint`
would raise a "missing X state keys" error.

Input scale shift
-----------------
Historical float models were trained on raw [-1.5, 1.5]g samples. The ai8x
pipeline rescales those to [0, 1] (then ai8x.normalize maps to [-1, 1]), so
the stem/conv1 sees inputs scaled by ~2/3 vs the original. To compensate
without re-training, the first conv's weights can be multiplied by
`--first-conv-scale`.

For the final deployment-aligned ssl-wearables runs trained with
`--input-scale ai8x` or `--student-input-scale ai8x`, pass
`--first-conv-scale 1.0`.

Usage
-----
    python port_har_checkpoint.py \
        --src-arch resnet \
        --src-ckpt ../ssl-wearables/student/checkpoints/multiseed/seed2/distill_resnet_T2.0_a0.3_<ts>_fold0.pt \
        --dst pretrained/har_resnet_fold0.pth.tar

Then run training with:

    python train.py \
        --arch ai85harresnet --dataset adl_fold0 \
        --data ../ssl-wearables/data \
        --device 85 --use-bias \
        --qat-policy policies/qat_policy_har.yaml \
        --optimizer Adam --lr 1e-4 --epochs 60 -b 50 \
        --exp-load-weights-from pretrained/har_resnet_fold0.pth.tar \
        --confusion --param-hist
"""
import argparse
import importlib.util
import os
from typing import Dict

import torch

import ai8x


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--src-arch', choices=['tiny', 'small', 'fast', 'fasttiny', 'resnet'],
                   required=True,
                   help='source architecture from ssl-wearables/student/models.py')
    p.add_argument('--src-ckpt', required=True,
                   help='path to source .pt file (raw state_dict)')
    p.add_argument('--dst', required=True,
                   help='output path (.pth.tar) for the ai8x-compatible checkpoint')
    p.add_argument('--num-classes', type=int, default=5)
    p.add_argument('--device', type=int, default=85,
                   help='ai8x target device id (85 = MAX78000)')
    p.add_argument('--first-conv-scale', type=float, default=1.5,
                   help='scale factor applied to the first conv weights to compensate '
                        'for the [-1.5, 1.5] -> [-1, 1] input rescale; pass 1.0 to skip')
    p.add_argument('--start-epoch', type=int, default=0,
                   help='value written into the checkpoint header (only matters for '
                        '--resume-from; for --exp-load-weights-from this is ignored '
                        'unless qat_policy.start_epoch is checked against it)')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Key mappings: source (ssl-wearables) -> destination (ai8x)
# ---------------------------------------------------------------------------

def _bn_keys(prefix_src, prefix_dst):
    """BN tensor names are identical between Sequential[BN] and an ai8x layer's
    .bn submodule."""
    pairs = []
    for name in ('weight', 'bias', 'running_mean', 'running_var',
                 'num_batches_tracked'):
        pairs.append((f'{prefix_src}.{name}', f'{prefix_dst}.bn.{name}'))
    return pairs


def _conv_bn_relu_block_keys(src_prefix, dst_prefix):
    """Maps a `nn.Sequential(Conv1d, BN, ReLU)` block (src) to an
    ai8x.FusedConv1dBNReLU layer (dst).

    Source layout: <src_prefix>.0.weight (Conv), <src_prefix>.1.<*> (BN).
    Dest layout:   <dst_prefix>.op.weight (Conv),  <dst_prefix>.bn.<*> (BN).
    """
    pairs = [(f'{src_prefix}.0.weight', f'{dst_prefix}.op.weight')]
    pairs += _bn_keys(f'{src_prefix}.1', dst_prefix)
    return pairs


def _resblock_keys(src_prefix, dst_prefix):
    """Maps a `StudentResBlock` (src) to an ai8x `_StudentResBlock` (dst)."""
    pairs = [
        (f'{src_prefix}.conv1.weight', f'{dst_prefix}.conv1.op.weight'),
        (f'{src_prefix}.conv2.weight', f'{dst_prefix}.conv2.op.weight'),
    ]
    pairs += _bn_keys(f'{src_prefix}.bn1', f'{dst_prefix}.conv1')
    pairs += _bn_keys(f'{src_prefix}.bn2', f'{dst_prefix}.conv2')
    return pairs


def tiny_key_map():
    """Source TinyStudent.features layout (from student/models.py):
        features.0  = _conv_bn_relu(3, 16, k=5)
        features.1  = MaxPool1d(2, 2)        (no params)
        features.2  = _conv_bn_relu(16, 32, k=5)
        features.3  = MaxPool1d(5, 5)
        features.4  = _conv_bn_relu(32, 32, k=3)
        features.5  = MaxPool1d(5, 5)
        features.6  = _conv_bn_relu(32, 32, k=3)
        features.7  = AvgPool1d(6)
        classifier  = Linear(32 -> num_classes)
    Dest AI85HARTinyStudent: conv1, pool1, conv2, pool2, conv3, pool3,
        conv4, gap, fc.
    """
    pairs = []
    pairs += _conv_bn_relu_block_keys('features.0', 'conv1')
    pairs += _conv_bn_relu_block_keys('features.2', 'conv2')
    pairs += _conv_bn_relu_block_keys('features.4', 'conv3')
    pairs += _conv_bn_relu_block_keys('features.6', 'conv4')
    pairs += [
        ('classifier.weight', 'fc.op.weight'),
        ('classifier.bias',   'fc.op.bias'),
    ]
    return pairs


def small_key_map():
    """Source SmallStudent.features layout:
        features.0  = _conv_bn_relu(3, 32, k=5)
        features.1  = _conv_bn_relu(32, 32, k=5)
        features.2  = MaxPool1d(2, 2)
        features.3  = _conv_bn_relu(32, 64, k=5)
        features.4  = _conv_bn_relu(64, 64, k=5)
        features.5  = MaxPool1d(5, 5)
        features.6  = _conv_bn_relu(64, 64, k=3)
        features.7  = _conv_bn_relu(64, 64, k=3)
        features.8  = MaxPool1d(5, 5)
        features.9  = _conv_bn_relu(64, 64, k=3)
        features.10 = AvgPool1d(6)
        classifier  = Linear(64 -> num_classes)
    Dest AI85HARSmallStudent: conv1, conv2, pool1, conv3, conv4, pool2,
        conv5, conv6, pool3, conv7, gap, fc.
    """
    pairs = []
    pairs += _conv_bn_relu_block_keys('features.0', 'conv1')
    pairs += _conv_bn_relu_block_keys('features.1', 'conv2')
    pairs += _conv_bn_relu_block_keys('features.3', 'conv3')
    pairs += _conv_bn_relu_block_keys('features.4', 'conv4')
    pairs += _conv_bn_relu_block_keys('features.6', 'conv5')
    pairs += _conv_bn_relu_block_keys('features.7', 'conv6')
    pairs += _conv_bn_relu_block_keys('features.9', 'conv7')
    pairs += [
        ('classifier.weight', 'fc.op.weight'),
        ('classifier.bias',   'fc.op.bias'),
    ]
    return pairs


def fast_key_map():
    """Source FastStudent.features layout:
        features.0 = _conv_bn_relu(3, 32, k=5)
        features.1 = MaxPool1d(5, 5)
        features.2 = _conv_bn_relu(32, 64, k=3)
        features.3 = MaxPool1d(5, 5)
        features.4 = _conv_bn_relu(64, 64, k=3)
        features.5 = AvgPool1d(12)
        classifier = Linear(64 -> num_classes)
    Dest AI85HARFastStudent: conv1, pool1, conv2, pool2, conv3, gap, fc.
    """
    pairs = []
    pairs += _conv_bn_relu_block_keys('features.0', 'conv1')
    pairs += _conv_bn_relu_block_keys('features.2', 'conv2')
    pairs += _conv_bn_relu_block_keys('features.4', 'conv3')
    pairs += [
        ('classifier.weight', 'fc.op.weight'),
        ('classifier.bias',   'fc.op.bias'),
    ]
    return pairs


def fasttiny_key_map():
    """Source FastTinyStudent.features layout:
        features.0 = _conv_bn_relu(3, 16, k=5)
        features.1 = MaxPool1d(5, 5)
        features.2 = _conv_bn_relu(16, 32, k=3)
        features.3 = MaxPool1d(5, 5)
        features.4 = _conv_bn_relu(32, 32, k=3)
        features.5 = AvgPool1d(12)
        classifier = Linear(32 -> num_classes)
    Dest AI85HARFastTinyStudent: conv1, pool1, conv2, pool2, conv3, gap, fc.
    """
    pairs = []
    pairs += _conv_bn_relu_block_keys('features.0', 'conv1')
    pairs += _conv_bn_relu_block_keys('features.2', 'conv2')
    pairs += _conv_bn_relu_block_keys('features.4', 'conv3')
    pairs += [
        ('classifier.weight', 'fc.op.weight'),
        ('classifier.bias',   'fc.op.bias'),
    ]
    return pairs


def resnet_key_map():
    """Source ResNetStudent.features layout:
        features.0 = _conv_bn_relu(3, 32, k=5)        stem
        features.1 = StudentResBlock(32, k=3)         res1
        features.2 = MaxPool1d(2, 2)
        features.3 = _conv_bn_relu(32, 64, k=3)       conv2
        features.4 = StudentResBlock(64, k=3)         res2
        features.5 = MaxPool1d(5, 5)
        features.6 = StudentResBlock(64, k=3)         res3
        features.7 = MaxPool1d(5, 5)
        features.8 = _conv_bn_relu(64, 64, k=3)       conv4
        features.9 = AvgPool1d(6)
        classifier = Linear(64 -> num_classes)
    """
    pairs = []
    pairs += _conv_bn_relu_block_keys('features.0', 'stem')
    pairs += _resblock_keys('features.1', 'res1')
    pairs += _conv_bn_relu_block_keys('features.3', 'conv2')
    pairs += _resblock_keys('features.4', 'res2')
    pairs += _resblock_keys('features.6', 'res3')
    pairs += _conv_bn_relu_block_keys('features.8', 'conv4')
    pairs += [
        ('classifier.weight', 'fc.op.weight'),
        ('classifier.bias',   'fc.op.bias'),
    ]
    return pairs


# ---------------------------------------------------------------------------
# Core port logic
# ---------------------------------------------------------------------------

def build_ai8x_model(arch, num_classes, device):
    """Instantiate the ai8x model so we can fetch its full default state_dict
    (including ai8x-specific buffers like output_shift, weight_bits, etc.).

    Uses spec_from_file_location because the model file is named
    `ai85net-har.py` -- the hyphen is not a valid identifier so a normal
    `import` won't work. The ai8x train.py harness uses pydoc.locate which
    walks the filesystem differently.
    """
    ai8x.set_device(device, simulate=False, round_avg=False, verbose=False)
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        'ai85net_har', os.path.join(here, 'models', 'ai85net-har.py'),
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cls_by_arch = {
        'tiny': m.AI85HARTinyStudent,
        'small': m.AI85HARSmallStudent,
        'fast': m.AI85HARFastStudent,
        'fasttiny': m.AI85HARFastTinyStudent,
        'resnet': m.AI85HARResNetStudent,
    }
    cls = cls_by_arch[arch]
    return cls(num_classes=num_classes, num_channels=3, dimensions=(300, 1), bias=True)


def remap_state_dict(src_sd: Dict[str, torch.Tensor], arch: str,
                     dst_template: Dict[str, torch.Tensor],
                     first_conv_scale: float):
    """Build a destination state_dict by overriding the template (which holds
    ai8x defaults for every key) with remapped tensors from the source ckpt.
    """
    key_maps = {
        'tiny': tiny_key_map,
        'small': small_key_map,
        'fast': fast_key_map,
        'fasttiny': fasttiny_key_map,
        'resnet': resnet_key_map,
    }
    pairs = key_maps[arch]()
    out = dict(dst_template)        # start from defaults; override below

    # Strip "module." DataParallel prefix if present
    src_sd = {(k[7:] if k.startswith('module.') else k): v for k, v in src_sd.items()}

    first_conv_dst = 'stem.op.weight' if arch == 'resnet' else 'conv1.op.weight'
    used_src_keys = set()
    for src_k, dst_k in pairs:
        if src_k not in src_sd:
            raise KeyError(f'Source checkpoint missing expected key: {src_k}')
        if dst_k not in out:
            raise KeyError(f'Destination model has no key: {dst_k}')
        t = src_sd[src_k].clone()
        if dst_k == first_conv_dst and first_conv_scale != 1.0:
            t = t * float(first_conv_scale)
        if t.shape != out[dst_k].shape:
            raise ValueError(
                f'Shape mismatch for {src_k} -> {dst_k}: '
                f'{tuple(t.shape)} vs {tuple(out[dst_k].shape)}'
            )
        out[dst_k] = t.to(out[dst_k].dtype)
        used_src_keys.add(src_k)

    # Sanity-report unused source keys (should all be num_batches_tracked etc.
    # already covered, or empty)
    unused = sorted(set(src_sd) - used_src_keys)
    if unused:
        print('  [info] source keys not consumed (expected to be empty):')
        for k in unused:
            print(f'    {k}')

    # Zero out the conv biases that ai8x added but the float model did not
    # have (the float convs were bias=False because BN supplied the offset).
    # Leaving them at PyTorch's random init would inject noise into a "warm
    # start"; QAT's BN-fold step will re-derive a proper bias.
    bias_keys_added_by_ai8x = [
        k for k in out if k.endswith('.op.bias') and k != 'fc.op.bias'
    ]
    for k in bias_keys_added_by_ai8x:
        out[k] = torch.zeros_like(out[k])

    return out


def main():
    args = parse_args()
    print(f'Loading source: {args.src_ckpt}')
    src_sd = torch.load(args.src_ckpt, map_location='cpu')
    if isinstance(src_sd, dict) and 'state_dict' in src_sd:
        src_sd = src_sd['state_dict']

    print(f'Building target ai8x model: {args.src_arch} (num_classes={args.num_classes})')
    dst_model = build_ai8x_model(args.src_arch, args.num_classes, args.device)
    dst_template = dst_model.state_dict()

    print(f'Remapping {len(src_sd)} source tensors '
          f'(first-conv-scale={args.first_conv_scale})')
    new_sd = remap_state_dict(src_sd, args.src_arch, dst_template,
                              args.first_conv_scale)

    # Sanity load to make sure the dest model accepts the remapped state_dict
    missing, unexpected = dst_model.load_state_dict(new_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f'Load mismatch: missing={missing}, unexpected={unexpected}')
    print('  [ok] state_dict loads cleanly into the ai8x model')

    arch_names = {
        'tiny': 'ai85hartiny',
        'small': 'ai85harsmall',
        'fast': 'ai85harfast',
        'fasttiny': 'ai85harfasttiny',
        'resnet': 'ai85harresnet',
    }
    arch_name = arch_names[args.src_arch]
    checkpoint = {
        'epoch': args.start_epoch,
        'state_dict': new_sd,
        'arch': arch_name,
        'extras': {
            'best_top1': 0.0,
            'note': f'Ported from {args.src_ckpt} via port_har_checkpoint.py; '
                    f'first-conv-scale={args.first_conv_scale}',
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)) or '.', exist_ok=True)
    torch.save(checkpoint, args.dst)
    print(f'Wrote: {args.dst}')


if __name__ == '__main__':
    main()
