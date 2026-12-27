"""The comparison: BiomedCLIP + K-means, without any training. No labels are read.

What it does:  groups the frozen tokens with K-means and writes patch maps in the same format as step 7, so that steps 8 to 10 work on them.
Goes in:       prepared patients (step 1) and the fold's files (step 2).
Comes out:     work_folder/maps/kmeans_VARIANT_startS/foldF/NAME.npz and centres.npy
Run:           python kmeans_baseline.py FOLD START VARIANT [NAME ...]          START is 1, 2 or 3 (three random starts, for a vote)
VARIANT:       plain            tokens and position
               formula          + the 3D formula
               formula_inputs   + the 3D formula and the head's two new inputs (surrounding patches, 4 x 4 brightness grid)
               bodymap          + the 3D formula, the body map and the adapting step
               formula_strong, bodymap_strong   the same with a stronger position weight (STRONG below)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from head import RING
from kmeans import KMeans
from project import GROUPS, GUIDE_GROUPS, GUIDE_WEIGHT, POSITION_WEIGHT, WORK, Patient, calibration_patients, distances, fold_folder, np, patients, seed_of, training_patients
from spatial import BodyMap, membership_width, memberships, neighbour_weights, neighbour_widths, solve, winner

NEW = (slice(768, 1280), slice(1280, 1296))
# Stronger position weights per fold, for 384 and 96 groups. They give position the same share as it has in the codes of an earlier STEGO head
# of ours: 0.7 (or 0.5) x sqrt(variance of its codes / variance of the frozen tokens). That head is not in this repository, so the numbers are listed.
STRONG = ((0.8708238898219721, 0.6220170641585515), (0.8764306504540571, 0.6260218931814694), (0.8728304210697045, 0.6234503007640747),
          (0.874954504402704, 0.6249675031447885), (0.8801811132900983, 0.6287007952072131))


def token_encoder(fold, new_inputs):
    p = np.load(fold_folder(fold) / 'token_directions.npz')
    m, V = p['m'], p['V'][:, :64]

    def encode(name):
        k = Patient(name)
        y = k.flat_tokens()
        if new_inputs:
            t = ((y - m) @ V).reshape(-1, 784, 64)
            y = np.concatenate((y, t[:, RING].reshape(len(y), 512), k.grid.reshape(-1, 16).astype(np.float32)), 1).astype(np.float32)
        return k, y
    return encode


def scaled(x, factors):
    x = x.copy()
    for block, f in zip(NEW, factors or ()):
        x[:, block] *= np.float32(f)
    return x


def centres_for(fold, start, encode, new_inputs, weights):
    """K-means centres for 384 and 96 groups, and the factors of the two new input blocks."""
    ids, at = np.load(fold_folder(fold) / 'grouping_patches.npy'), 0
    X, xy = np.empty((len(ids), 1296 if new_inputs else 768), np.float16 if new_inputs else np.float32), np.empty((len(ids), 2), np.float32)
    for c in training_patients(fold):
        k, y = encode(c)
        lo, hi = np.searchsorted(ids, [at, at + len(y)])
        X[lo:hi], xy[lo:hi] = y[ids[lo:hi] - at], k.xy.reshape(-1, 2)[ids[lo:hi] - at]
        at += len(y)
    out = {}
    if new_inputs:
        m1 = m2 = 0.
        for i in range(0, len(X), 100000):
            a = X[i:i + 100000, 768:].astype(np.float64)
            m1, m2 = m1 + a.sum(0), m2 + (a * a).sum(0)
        var = m2 / len(X) - (m1 / len(X))**2
        var = [var[:512].sum(), var[512:].sum()]
    for g, w in zip((GROUPS, GUIDE_GROUPS), weights):
        factors = [float(np.sqrt(w**2 * xy.var(0, dtype=np.float64).sum() / v)) for v in var] if new_inputs else None      # each block varies as much as the weighted position
        full = np.empty((len(X), X.shape[1] + 2), np.float32)
        for i in range(0, len(X), 50000):
            full[i:i + 50000, :-2] = scaled(X[i:i + 50000].astype(np.float32), factors)
        full[:, -2:] = xy * np.float32(w)
        out[g] = KMeans(full).fit(g, seed_of(fold, start)), factors, w
    return out


if __name__ == '__main__':
    fold, start, variant = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    if variant not in ('plain', 'formula', 'formula_inputs', 'bodymap', 'formula_strong', 'bodymap_strong'):
        raise SystemExit('unknown variant ' + variant)
    train, own = training_patients(fold), [c for c, p in patients().items() if p['fold'] == fold]
    encode, plain = token_encoder(fold, variant == 'formula_inputs'), token_encoder(fold, False)
    out = WORK / f'maps/kmeans_{variant}_start{start}/fold{fold}'
    out.mkdir(parents=True, exist_ok=True)
    weights = STRONG[fold] if variant.endswith('_strong') else (POSITION_WEIGHT, GUIDE_WEIGHT)
    made, runs, maps = centres_for(fold, start, encode, variant == 'formula_inputs', weights), {}, {}
    np.save(out / 'centres.npy', made[GROUPS][0])
    widths = neighbour_widths(plain, train) if variant != 'plain' else None
    for g, (C, f, w) in made.items():
        runs[g] = lambda name, f=f: (lambda k, y: (k, scaled(y, f)))(*encode(name))
        t = membership_width(runs[g], train, C, w, g) if variant != 'plain' else None
        maps[g] = BodyMap(runs[g], train, own, C, w, g, t) if variant.startswith('bodymap') else (C, w, t)
    for c in sys.argv[4:] or sorted(set(own) | set(calibration_patients())):
        k, u = plain(c)
        W, z = neighbour_weights(k, u, widths) if variant != 'plain' else None, {}
        for g, m in maps.items():
            y = runs[g](c)[1]
            if variant.startswith('bodymap'):
                z[str(g)] = winner(solve(m.adapted(k, y, keep_shift=g == GROUPS), W))
            else:
                d = distances(y, k.positions(g), m[1], m[0])
                z[str(g)] = winner(-d) if variant == 'plain' else winner(solve(memberships(d, m[2]), W))
        np.savez_compressed(out / f'{c}.npz', **z)
        print('grouped', c, variant, 'fold', fold, 'start', start, flush=True)
