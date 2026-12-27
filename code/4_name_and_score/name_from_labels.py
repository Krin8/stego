"""STEP 9a. Name the groups with the help of organ masks. THIS STEP READS LABELS.

What it does:  gives each group the organ name that raises the mean IoU most, one group at a time, until nothing helps.
Goes in:       drawn maps (step 8) and the masks of the calibration patients of the OTHER four folds. No evaluation patient.
Comes out:     work_folder/names/METHOD_labels.json: per fold, organ -> list of groups
Run:           python name_from_labels.py METHOD
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from labels import organ_labels
from project import GROUPS, ORGANS, WORK, calibration_patients, np, patients, save_json


def best_names(H):
    """H: patients x (groups + 1) x labels, counted pixels. Returns the label of every group (0 = no organ)."""
    H, organs = np.stack(H).astype(float), list(ORGANS.values())
    k, T, P, n = H.shape[1] - 1, H.sum(1), H.sum(2), len(organs)
    name, hit, size = np.zeros(k + 1, int), np.zeros((n, len(H))), np.zeros((n, len(H)))

    def iou(a, b, j):
        u = b + T[:, [j]] - a
        return np.divide(a, u, out=np.ones_like(a), where=u > 0).mean(0)
    now = np.array([iou(hit[q][:, None], size[q][:, None], j)[0] for q, j in enumerate(organs)])
    gains = lambda q, j: iou(hit[q][:, None] + H[:, :k, j], size[q][:, None] + P[:, :k], j) - now[q]
    gain = np.stack([gains(q, j) for q, j in enumerate(organs)], 1)
    while True:
        w = np.where((name[:k] > 0)[:, None], -1., gain)
        i, q = np.unravel_index(w.argmax(), w.shape)
        if w[i, q] <= 1e-13:
            return name
        j = organs[q]
        name[i] = j
        hit[q] += H[:, i, j]
        size[q] += P[:, i]
        now[q] = iou(hit[q][:, None], size[q][:, None], j)[0]
        gain[:, q] = gains(q, j)


if __name__ == '__main__':
    method, who, out = sys.argv[1], patients(), []
    truth = {c: organ_labels(c) for c in calibration_patients()}
    for fold in range(5):
        H = []
        for c in truth:
            if who[c]['fold'] != fold:
                ids = np.load(WORK / f'drawn/{method}/fold{fold}/{c}.npy')
                H.append(np.bincount((ids.astype('i4') * 16 + truth[c]).ravel(), minlength=(GROUPS + 1) * 16).reshape(GROUPS + 1, 16))
        n = best_names(H)
        out.append({o: np.flatnonzero(n == j).tolist() for o, j in ORGANS.items()})
    (WORK / 'names').mkdir(exist_ok=True)
    save_json(WORK / f'names/{method}_labels.json', out)
    print('named', method, [{o: len(g) for o, g in x.items()} for x in out])
