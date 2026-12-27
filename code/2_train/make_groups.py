"""STEP 4. Make the starting groups with K-means on the codes of the trained head. No labels are read.

Goes in:       the trained head (step 3) and the fold's 1,000,000 patches (step 2).
Comes out:     work_folder/foldF/runR/start_centres.npy (384 groups) and guide_centres.npy (96 groups, only a guide for naming)
Run:           python make_groups.py FOLD RUN
Note:          needs about 4 GB of memory for the codes, and the same again on the GPU.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from head import encoder
from kmeans import KMeans
from project import GROUPS, GUIDE_GROUPS, GUIDE_WEIGHT, POSITION_WEIGHT, fold_folder, np, run_folder, seed_of, training_patients


def collect(fold, encode, width):
    """Vectors and positions of the fold's 1,000,000 patches."""
    ids, start = np.load(fold_folder(fold) / 'grouping_patches.npy'), 0
    X = np.empty((len(ids), width + 2), np.float32)
    for c in training_patients(fold):
        k, y = encode(c)
        lo, hi = np.searchsorted(ids, [start, start + len(y)])
        at = ids[lo:hi] - start
        X[lo:hi, :-2], X[lo:hi, -2:] = y[at], k.xy.reshape(-1, 2)[at]
        start += len(y)
    return X


if __name__ == '__main__':
    fold, run = int(sys.argv[1]), int(sys.argv[2])
    X = collect(fold, encoder(fold, run), 768)
    xy = X[:, -2:].copy()
    for name, k, weight in (('start_centres', GROUPS, POSITION_WEIGHT), ('guide_centres', GUIDE_GROUPS, GUIDE_WEIGHT)):
        X[:, -2:] = xy * np.float32(weight)
        np.save(run_folder(fold, run) / f'{name}.npy', KMeans(X).fit(k, seed_of(fold)))      # the same seed for all three trainings
    print('grouped', fold, run)
