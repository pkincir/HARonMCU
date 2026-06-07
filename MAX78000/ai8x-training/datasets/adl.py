###################################################################################################
#
# ADL tri-axial accelerometer dataset for the ai8x training framework.
#
# Mirrors ssl-wearables/student/train_from_scratch.py with --no-augmentation:
# the student README documents that RandomSwitchAxis + RotationAxis are harmful
# on this 300-sample-per-fold corpus, so no augmentation is applied here.
#
###################################################################################################
"""
ADL (Activities of Daily Living) dataset, LOSO-aware.

Registers 7 dataset entries: 'adl_fold0' .. 'adl_fold6'. Each one corresponds
to one held-out test subject (LOSO outer split) plus the fixed validation split
used by the final ssl-wearables/student ai8x runs: m1 is validation unless m1
is the held-out test subject, in which case f2 is validation. The validation
indices are encoded via the train dataset's .valid_indices attribute --
distiller.apputils.get_data_loaders reads this attribute and carves out the
val_loader from the same train_dataset object.

Raw files (ssl-wearables/data/adl_30hz_clean/):
    X.npy   : (635, 300, 3) float64, [-1.5, 1.5] g, 10 s window @ 30 Hz
    Y.npy   : (635,) str, one of {climb_stairs, drink_glass, getup_bed,
              pour_water, walk}
    pid.npy : (635,) str, one of {f1, f2, f3, m1, m2, m3, m4}

Pipeline:
    (N, 300, 3) float64 -> float32 -> transpose to (N, 3, 300)
    -> rescale [-1.5, 1.5] to [0, 1] (so ai8x.normalize maps it to [-1, 1] in
       float mode, or [-128, 127] in --8-bit-mode)
    -> ai8x.normalize
"""
import functools
import os

import numpy as np
import torch
from torch.utils.data import Dataset

import ai8x


ADL_CLASSES = ['climb_stairs', 'drink_glass', 'getup_bed', 'pour_water', 'walk']

# LOSO order is alphabetical by subject id, matching
# sklearn.model_selection.LeaveOneGroupOut applied to pid.npy.
ADL_SUBJECTS = ['f1', 'f2', 'f3', 'm1', 'm2', 'm3', 'm4']

ADL_INPUT_SCALE = 1.5  # raw values lie in [-ADL_INPUT_SCALE, +ADL_INPUT_SCALE]

# Fold-specific inverse-frequency weights for the fixed validation policy.
# These match ssl-wearables/student/train_from_scratch.py:get_class_weights:
# weight[class] = n_train / count(class). The ai8x train.py criterion reads
# the dataset entry's "weight" field before constructing the DataLoaders, so
# these are listed statically for the fixed ADL dataset and fold policy.
ADL_CLASS_WEIGHTS = [
    [8.6206896552, 5.2083333333, 3.4722222222, 6.5789473684, 3.9682539683],
    [8.6481481481, 6.1447368421, 6.7681159420, 6.7681159420, 2.3467336683],
    [9.0555555556, 5.3736263736, 7.0869565217, 6.1898734177, 2.4948979592],
    [8.6481481481, 6.1447368421, 6.7681159420, 6.7681159420, 2.3467336683],
    [9.2941176471, 5.2087912088, 6.1558441558, 5.9250000000, 2.7085714286],
    [8.1403508772, 6.0259740260, 6.2702702703, 7.2500000000, 2.4166666667],
    [8.7454545455, 5.2282608696, 7.5156250000, 6.4133333333, 2.4666666667],
]


def _label_to_idx(labels):
    mapping = {c: i for i, c in enumerate(ADL_CLASSES)}
    return np.asarray([mapping[s] for s in labels], dtype=np.int64)


def _load_arrays(data_dir):
    """Read X/Y/pid from <data_dir>/adl_30hz_clean/ and apply the standard reshape."""
    root = os.path.join(data_dir, 'adl_30hz_clean')
    X = np.load(os.path.join(root, 'X.npy')).astype(np.float32)
    Y_raw = np.load(os.path.join(root, 'Y.npy'))
    P = np.load(os.path.join(root, 'pid.npy'))

    X = np.transpose(X, (0, 2, 1))                 # (N, 300, 3) -> (N, 3, 300)
    # Map [-1.5, 1.5] -> [0, 1] for ai8x.normalize
    X = (X + ADL_INPUT_SCALE) / (2.0 * ADL_INPUT_SCALE)
    np.clip(X, 0.0, 1.0, out=X)

    Y = _label_to_idx(Y_raw)
    return X, Y, P


def _outer_loso(P, fold):
    held_out = ADL_SUBJECTS[fold]
    train_pool = np.where(P != held_out)[0]
    test = np.where(P == held_out)[0]
    return train_pool, test


def _inner_val_indices(P_pool):
    """Hold out m1 as val, falling back to f2 when m1 is the test subject."""
    remaining = set(np.unique(P_pool).tolist())
    val_subject = 'm1' if 'm1' in remaining else 'f2'
    if val_subject not in remaining:
        raise ValueError(f'Validation subject {val_subject} is not in train pool: {remaining}')
    return np.where(P_pool == val_subject)[0]


class ADLDataset(Dataset):
    """In-memory ADL dataset.

    The full data is small (635 samples * 3 * 300 * 4B ~= 2.3 MiB) so it lives
    on the device tensor cache directly. ai8x.normalize is applied once at
    construction time -- the op is element-wise and identical for every sample,
    so per-batch cost is just an indexing lookup.
    """

    def __init__(self, X, Y, args, valid_indices=None):
        norm = ai8x.normalize(args=args)
        # Apply normalize on the batched tensor; all ops are element-wise.
        Xt = norm(torch.from_numpy(X).float())
        self.data = Xt.contiguous()
        self.targets = torch.from_numpy(Y).long()
        if valid_indices is not None and len(valid_indices) > 0:
            self.valid_indices = [int(i) for i in valid_indices]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], int(self.targets[idx])


def adl_get_datasets(data, fold, load_train=False, load_test=False):
    """Build (train_dataset, test_dataset) for one LOSO fold."""
    data_dir, args = data
    X, Y, P = _load_arrays(data_dir)

    train_pool_idx, test_idx = _outer_loso(P, fold)

    train_dataset = None
    if load_train:
        X_pool = X[train_pool_idx]
        Y_pool = Y[train_pool_idx]
        P_pool = P[train_pool_idx]
        valid_idx = _inner_val_indices(P_pool)
        train_dataset = ADLDataset(X_pool, Y_pool, args, valid_indices=valid_idx)

    test_dataset = None
    if load_test:
        test_dataset = ADLDataset(X[test_idx], Y[test_idx], args)

    return train_dataset, test_dataset


def _make_loader(fold):
    @functools.wraps(adl_get_datasets)
    def _loader(data, load_train=False, load_test=False):
        return adl_get_datasets(data, fold=fold, load_train=load_train, load_test=load_test)
    return _loader


datasets = [
    {
        'name': f'adl_fold{i}',
        'input': (3, 300),
        'output': ADL_CLASSES,
        'loader': _make_loader(i),
        'weight': ADL_CLASS_WEIGHTS[i],
    }
    for i in range(len(ADL_SUBJECTS))
]
