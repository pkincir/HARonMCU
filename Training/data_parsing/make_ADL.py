import numpy as np
from tqdm import tqdm
import pandas as pd
import os
import glob
import argparse
from pathlib import Path
from .utils import resize

DEVICE_HZ = 32  # Hz
WINDOW_SEC = 10  # seconds
WINDOW_OVERLAP_SEC = 5  # seconds
WINDOW_LEN = int(DEVICE_HZ * WINDOW_SEC)  # device ticks
WINDOW_OVERLAP_LEN = int(DEVICE_HZ * WINDOW_OVERLAP_SEC)  # device ticks
WINDOW_STEP_LEN = WINDOW_LEN - WINDOW_OVERLAP_LEN  # device ticks
WINDOW_TOL = 0.01  # 1%
TARGET_HZ = 30  # Hz
TARGET_WINDOW_LEN = int(TARGET_HZ * WINDOW_SEC)
OUTDIR = "adl_30hz_w10/"
DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "ADL_HMP_ROOT",
        Path(__file__).resolve().parents[1] / "data" / "HMP_Dataset",
    )
)

LABEL_NAMES = [
    "brush_teeth",
    "climb_stairs",
    "comb_hair",
    "descend_stairs",
    "drink_glass",
    "eat_meat",
    "eat_soup",
    "getup_bed",
    "liedown_bed",
    "pour_water",
    "sitdown_chair",
    "standup_chair",
    "use_telephone",
    "walk",
]

def is_good_quality(w):
    """Window quality check"""

    if w.isna().any().any():
        return False

    if len(w) != WINDOW_LEN:
        return False

    return True


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare ADL/HMP windows.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to the HMP_Dataset directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(OUTDIR),
        help="Output directory for X.npy, Y.npy, and pid.npy.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = args.dataset_root
    X, Y, P = [], [], []
    for folder_name in os.listdir(dataset_root):
        print(folder_name)
        if folder_name.lower() in LABEL_NAMES or folder_name.endswith("MODEL"):
            print(folder_name)
            label_name = (
                folder_name[:-6]
                if folder_name.endswith("MODEL")
                else folder_name
            )
            label_name = label_name.lower()
            datafiles = str(dataset_root / folder_name / "*.txt")
            for filename in tqdm(glob.glob(datafiles)):
                pid = filename.split(".")[-2].split("-")[-1]
                data = pd.read_csv(filename, delimiter=" ", header=None)
                data = data / 63 * 3 - 1.5

                if len(data) >= WINDOW_LEN:
                    for i in range(0, len(data), WINDOW_STEP_LEN):
                        window = data.iloc[i : i + WINDOW_LEN]
                        if not is_good_quality(window):
                            continue
                        X.append(window)
                        Y.append(label_name)
                        P.append(pid)
                else:
                    print("discarded!", folder_name, filename, len(data))

    X = np.asarray(X)
    Y = np.asarray(Y)
    P = np.asarray(P)
    X = resize(X, TARGET_WINDOW_LEN)
    df = pd.DataFrame({"y": Y, "pid": P})
    print(df.groupby("pid")["y"].unique())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "X", X)
    np.save(args.out_dir / "Y", Y)
    np.save(args.out_dir / "pid", P)

    print(f"Saved in {args.out_dir}")
    print("X shape:", X.shape)
    print("Y distribution:", len(set(Y)))
    print(pd.Series(Y).value_counts())
    print("User distribution:", len(set(P)))
    print(pd.Series(P).value_counts())

if __name__ == "__main__":
    main()
