###################################################################################################
#
# WISDM tri-axial accelerometer dataset for the ai8x training framework.
#
###################################################################################################
"""
WISDM group-shuffle folds used by the final ssl-wearables KD runs.

Registers 5 dataset entries: ``wisdm_fold0`` .. ``wisdm_fold4``. These folds
match the saved KD reports/checkpoints:

    cv_policy=group-shuffle, num_splits=5, test_size=0.2,
    val_size=0.125, seed=42, val_seed=41

The source WISDM KD students were trained with raw inputs. For MAX78000/QAT we
use the same deployment-aligned preprocessing as the HAR ADL path:

    raw (N, 300, 3) -> (N, 3, 300)
    -> map [-1.5, 1.5] g to [0, 1]
    -> ai8x.normalize

When porting raw checkpoints, use ``--first-conv-scale 1.5`` so the first
convolution sees approximately the same scale before QAT fine-tuning.
"""
import functools
import os

import numpy as np
import torch
from torch.utils.data import Dataset

import ai8x


WISDM_CLASSES = [
    'catch',
    'chips',
    'clapping',
    'dribbling',
    'drinking',
    'folding',
    'jogging',
    'kicking',
    'pasta',
    'sandwich',
    'sitting',
    'soup',
    'stairs',
    'standing',
    'teeth',
    'typing',
    'walking',
    'writing',
]

WISDM_INPUT_SCALE = 1.5

WISDM_TEST_SUBJECTS = [
    ['1603', '1604', '1608', '1612', '1627', '1628', '1638', '1644', '1646', '1649'],
    ['1600', '1602', '1610', '1612', '1620', '1622', '1624', '1632', '1646', '1649'],
    ['1603', '1613', '1620', '1621', '1623', '1629', '1631', '1636', '1647', '1649'],
    ['1602', '1604', '1607', '1613', '1615', '1619', '1625', '1632', '1641', '1650'],
    ['1606', '1607', '1609', '1612', '1619', '1621', '1640', '1645', '1646', '1650'],
]

WISDM_VAL_SUBJECTS = [
    ['1607', '1610', '1619', '1632', '1635'],
    ['1603', '1621', '1641', '1643', '1644'],
    ['1605', '1617', '1643', '1644', '1645'],
    ['1601', '1617', '1629', '1630', '1638'],
    ['1608', '1620', '1623', '1636', '1648'],
]

# Fold-specific inverse-frequency weights from the group-shuffle training set.
# These match ssl-wearables/student/train_distill.py:get_class_weights:
# weight[class] = n_train / count(class).
WISDM_CLASS_WEIGHTS = [
    [18.1114313160, 17.9050332384, 17.9220532319, 17.9904580153, 18.2164251208,
     18.0940499040, 17.9220532319, 17.8372753075, 17.8204158790, 17.9220532319,
     18.0940499040, 18.0940499040, 18.1637764933, 18.0421052632, 17.8372753075,
     17.8541666667, 18.0076408787, 18.1812921890],
    [18.0477554919, 17.9278937381, 18.0133460439, 18.0650095602, 18.1517771374,
     17.9619771863, 17.9449192783, 17.8432483475, 18.0305343511, 17.9961904762,
     17.9278937381, 18.1517771374, 18.1867179981, 17.9961904762, 17.8770104068,
     17.9449192783, 18.0133460439, 17.9278937381],
    [18.0564053537, 17.9023696682, 17.9534220532, 17.9363722697, 18.1431316042,
     18.0736842105, 17.9193548387, 17.9363722697, 18.1257197697, 17.9876190476,
     17.8854166667, 18.0564053537, 18.0219465649, 18.0219465649, 17.8854166667,
     17.9534220532, 18.0219465649, 18.1257197697],
    [18.1047070125, 17.9153992395, 17.8306527909, 18.0009551098, 18.2980582524,
     18.0009551098, 17.9324452902, 17.9495238095, 18.1745419479, 17.9837786260,
     18.0699904123, 17.9666348904, 18.0873320537, 18.0699904123, 17.8475378788,
     17.8475378788, 17.8306527909, 18.1047070125],
    [18.2013487476, 17.9250474383, 17.9420702754, 18.1488952930, 18.1488952930,
     18.1314779271, 17.9762131304, 17.9420702754, 17.9080568720, 17.8910984848,
     17.8910984848, 18.0448901624, 17.9933333333, 18.0104861773, 17.8741721854,
     17.9762131304, 17.8741721854, 18.1314779271],
]


def _label_to_idx(labels):
    mapping = {c: i for i, c in enumerate(WISDM_CLASSES)}
    return np.asarray([mapping[str(s)] for s in labels], dtype=np.int64)


def _load_arrays(data_dir):
    """Read X/Y/pid from <data_dir>/wisdm_30hz_clean/ and apply the standard reshape."""
    root = os.path.join(data_dir, 'wisdm_30hz_clean')
    X = np.load(os.path.join(root, 'X.npy')).astype(np.float32)
    Y_raw = np.load(os.path.join(root, 'Y.npy'))
    P = np.asarray([str(s) for s in np.load(os.path.join(root, 'pid.npy'))])

    X = np.transpose(X, (0, 2, 1))
    X = (X + WISDM_INPUT_SCALE) / (2.0 * WISDM_INPUT_SCALE)
    np.clip(X, 0.0, 1.0, out=X)

    Y = _label_to_idx(Y_raw)
    return X, Y, P


def _fold_indices(P, fold):
    test_subjects = WISDM_TEST_SUBJECTS[fold]
    val_subjects = WISDM_VAL_SUBJECTS[fold]
    test_mask = np.isin(P, test_subjects)
    val_mask = np.isin(P, val_subjects)
    if np.any(test_mask & val_mask):
        raise ValueError(f'Fold {fold} has overlapping test and validation subjects')
    train_mask = ~(test_mask | val_mask)
    train_pool_idx = np.where(train_mask | val_mask)[0]
    test_idx = np.where(test_mask)[0]
    return train_pool_idx, test_idx


def _inner_val_indices(P_pool, fold):
    return np.where(np.isin(P_pool, WISDM_VAL_SUBJECTS[fold]))[0]


class WISDMDataset(Dataset):
    """In-memory WISDM dataset."""

    def __init__(self, X, Y, args, valid_indices=None):
        norm = ai8x.normalize(args=args)
        Xt = norm(torch.from_numpy(X).float())
        self.data = Xt.contiguous()
        self.targets = torch.from_numpy(Y).long()
        if valid_indices is not None and len(valid_indices) > 0:
            self.valid_indices = [int(i) for i in valid_indices]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], int(self.targets[idx])


def wisdm_get_datasets(data, fold, load_train=False, load_test=False):
    """Build (train_dataset, test_dataset) for one WISDM group-shuffle fold."""
    data_dir, args = data
    X, Y, P = _load_arrays(data_dir)

    train_pool_idx, test_idx = _fold_indices(P, fold)

    train_dataset = None
    if load_train:
        X_pool = X[train_pool_idx]
        Y_pool = Y[train_pool_idx]
        P_pool = P[train_pool_idx]
        valid_idx = _inner_val_indices(P_pool, fold)
        train_dataset = WISDMDataset(X_pool, Y_pool, args, valid_indices=valid_idx)

    test_dataset = None
    if load_test:
        test_dataset = WISDMDataset(X[test_idx], Y[test_idx], args)

    return train_dataset, test_dataset


def _make_loader(fold):
    @functools.wraps(wisdm_get_datasets)
    def _loader(data, load_train=False, load_test=False):
        return wisdm_get_datasets(data, fold=fold, load_train=load_train, load_test=load_test)
    return _loader


datasets = [
    {
        'name': f'wisdm_fold{i}',
        'input': (3, 300),
        'output': WISDM_CLASSES,
        'loader': _make_loader(i),
        'weight': WISDM_CLASS_WEIGHTS[i],
    }
    for i in range(len(WISDM_TEST_SUBJECTS))
]
