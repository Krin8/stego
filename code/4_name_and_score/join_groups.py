"""OPTIONAL. Join the 384 groups into fewer groups, for the side test in docs/RESULTS.md. No labels are read.

What it does:  joins the most similar groups step by step (Ward's rule on the group centres, weighted by group size).
Goes in:       patch maps with 384 groups (step 7 or a K-means baseline) and their centres.
Comes out:     work_folder/maps/METHOD_joinedN with the same files but N groups; continue with steps 8 to 10
Run:           python join_groups.py METHOD N        (N = 256, 192, 128, 96, 64 or 32 in our test)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from project import GROUPS, WORK, Patient, calibration_patients, np, patients


def ward(C, size, target):
    """Returns the new group number of every old group."""
    C, n, label, alive = C.astype(np.float64).copy(), size.astype(np.float64).copy(), np.arange(len(C)), np.ones(len(C), bool)
    d = ((C[:, None] - C[None])**2).sum(-1) * (n[:, None] * n[None] / (n[:, None] + n[None]))
    np.fill_diagonal(d, np.inf)
    while alive.sum() > target:
        i, j = sorted(np.unravel_index(d.argmin(), d.shape))
        C[i], n[i] = (n[i] * C[i] + n[j] * C[j]) / (n[i] + n[j]), n[i] + n[j]
        alive[j], label[label == j] = False, i
        d[j] = d[:, j] = np.inf
        v = ((C - C[i])**2).sum(1) * n * n[i] / (n + n[i])
        v[~alive] = v[i] = np.inf
        d[i] = d[:, i] = v
    return np.unique(label, return_inverse=True)[1]


if __name__ == '__main__':
    method, target, who = sys.argv[1], int(sys.argv[2]), patients()
    body = {c: Patient(c).body.reshape(-1, 28, 28) for c in calibration_patients()}
    for fold in range(5):
        src, dst = WORK / f'maps/{method}/fold{fold}', WORK / f'maps/{method}_joined{target}/fold{fold}'
        dst.mkdir(parents=True, exist_ok=True)
        run = method.removeprefix('stego_run')
        C = np.load(WORK / f'fold{fold}/run{run}/centres.npy' if method.startswith('stego_run') else src / 'centres.npy')
        maps = {p.stem: np.load(p) for p in src.glob('*.npz')}
        size = sum(np.bincount(maps[c]['384'][b], minlength=GROUPS) for c, b in body.items() if who[c]['fold'] != fold)
        new = ward(C, np.maximum(size, 1), target)
        for c, z in maps.items():
            np.savez_compressed(dst / f'{c}.npz', **{'384': new[z['384']].astype(np.uint16), '96': z['96']})
        middle = np.zeros((GROUPS, C.shape[1]))              # direction of each joined group, for the rule "sure groups first"
        unit = C / np.linalg.norm(C, axis=1, keepdims=True)
        np.add.at(middle, new, unit * np.maximum(size, 1)[:, None])
        middle[target:] = 1.
        np.save(dst / 'centres.npy', middle)
        print('joined', method, 'fold', fold, 'into', target)
