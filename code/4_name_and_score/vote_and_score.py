"""STEP 10. Name the pixels, vote, clean up and score. THIS STEP READS LABELS (only to compute the scores).

What it does:  turns groups into organs, lets three trainings vote (all three differ: the first decides), keeps the largest 3D piece
               per organ and computes the IoU on every third slice at full resolution.
Goes in:       drawn maps (step 8), names (step 9) and the masks of the patients to score.
Comes out:     work_folder/scores/METHOD_RULE_ROLE.csv, one line per patient, and the averages on screen
Run:           python vote_and_score.py ROLE RULE METHOD [METHOD METHOD]
Example:       python vote_and_score.py evaluation coarse stego_run1 stego_run2 stego_run3        (three methods = vote)
"""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from project import GROUPS, ORGANS, WORK, np, patients, read_json
from scipy import ndimage as ndi


def organ_map(method, rule, fold, name):
    n, table = read_json(WORK / f'names/{method}_{rule}.json')[fold], np.zeros(GROUPS + 1, np.uint8)
    for o, groups in n.items():
        table[groups] = ORGANS[o]
    return table[np.load(WORK / f'drawn/{method}/fold{fold}/{name}.npy')]


def vote(a, b, c):
    return np.where((b == c) & (b != a), b, a)


def largest_piece(x):
    out, box = np.zeros_like(x), ndi.find_objects(x.astype(np.uint8))
    if box:
        lab, n = ndi.label(x[box[0]], structure=np.ones((3, 3, 3), bool))
        s = np.bincount(lab.ravel())
        s[0] = 0
        out[box[0]] = lab == s.argmax()
    return out


def iou(p, g):
    t = int((p & g).sum())
    return 100 * t / (int(p.sum()) + int(g.sum()) - t)


def interval(d):
    """99% interval of a mean over patients: 10,000 random redraws of the patients."""
    d = np.asarray(d)[~np.isnan(d)]
    w = np.random.default_rng(20261112).integers(0, len(d), (10000, len(d)))
    return float(d.mean()), *map(float, np.percentile(d[w].mean(1), [.5, 99.5]))


if __name__ == '__main__':
    from labels import organ_labels
    role, rule, methods, rows = sys.argv[1], sys.argv[2], sys.argv[3:], []
    if len(methods) not in (1, 3):
        raise SystemExit('give one method, or three for a vote')
    for c, p in patients().items():
        if p['role'] == role:
            m = [organ_map(q, rule, p['fold'], c) for q in methods]
            y, t = vote(*m) if len(m) == 3 else m[0], organ_labels(c)
            rows.append([c] + [iou(largest_piece(y == j), t == j) if (t == j).any() else np.nan for j in ORGANS.values()])
    (WORK / 'scores').mkdir(exist_ok=True)
    name = methods[0] if len(methods) == 1 else 'vote_' + methods[0]
    with open(WORK / f'scores/{name}_{rule}_{role}.csv', 'w', newline='') as f:
        csv.writer(f).writerows([['patient', *ORGANS]] + rows)
    X = np.array([r[1:] for r in rows], float)
    print(name, rule, role, len(rows), 'patients', {o: round(float(np.nanmean(X[:, i])), 2) for i, o in enumerate(ORGANS)}, 'mean of 4: %.2f, 99%% interval %.2f to %.2f' % interval(np.nanmean(X, 1)))
