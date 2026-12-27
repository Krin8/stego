"""STEP 9b. Name the groups without labels, from anatomy: position, brightness, size and shape. No labels are read.

What it does:  "coarse": rules on the 96-group map give a rough liver and spleen area; 384 groups mostly inside get that name;
               the kidneys are named directly. "sure": groups that fit an organ very well come first and similar groups join them.
               STEGO uses "coarse". K-means may use either; "sure" suits it better.
Goes in:       patch maps (step 7) of the calibration patients of the other four folds, and their images.
Comes out:     work_folder/names/METHOD_coarse.json or METHOD_sure.json: per fold, organ -> list of groups
Run:           python name_from_anatomy.py METHOD coarse        or        python name_from_anatomy.py METHOD sure
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from project import GROUPS, GUIDE_GROUPS, WORK, Patient, calibration_patients, np, patients, save_json
from scipy import ndimage as ndi

# organ: centre (mm to the patient's left of the spine, in front of the spine, below the lung base), full size in mm, volume in mL
ANATOMY = {'liver': ((-60, 45, 20), (220, 120, 160), 1550), 'spleen': ((95, -10, 10), (60, 90, 100), 210),
           'right kidney': ((-55, -5, 80), (60, 40, 110), 175), 'left kidney': ((55, -5, 65), (60, 40, 110), 175)}
ORDER = ('liver', 'spleen', 'right kidney', 'left kidney')
TIE = {'spleen': 1, 'right kidney': 2, 'left kidney': 3, 'liver': 6}       # fixed order for exact ties
KIDNEYS = ('right kidney', 'left kidney')
PERSON, HU_STEP, SURE = 20., 30., .5       # mm between people; HU that count as one step; "fits very well"
CENTRE = {o: np.array(a[0]) for o, a in ANATOMY.items()}
RADIUS = {o: np.sqrt((np.array(a[1]) / 2)**2 + PERSON**2) for o, a in ANATOMY.items()}
TOUCH = np.ones((3, 3, 3))


def off_centre(pos, o):
    return (((pos - CENTRE[o]) / RADIUS[o])**2).sum(-1)


def biggest(x):
    lab, _ = ndi.label(x, TOUCH)
    return lab, np.bincount(lab.ravel())[1:].argmax() + 1


class View:
    """One patient seen from its own landmarks: spine and base of the right lung."""

    def __init__(self, name):
        k = Patient(name)
        mm, xy, b, n = k.mm, k.xy, k.body, k.n
        hu = 400 * k.brightness[..., 0] - 150
        pixel = np.array([abs(mm[1, 0, 0] - mm[0, 0, 0]), abs(mm[0, 28, 1] - mm[0, 0, 1]), abs(mm[0, 1, 2] - mm[0, 0, 2])])
        lab, big = biggest((b & (hu < -120) & (xy[..., 1] > .5) & (xy[..., 0] < .5)).reshape(n, 28, 28))      # air in the right back half
        area = (lab == big).sum((1, 2)) * pixel[1] * pixel[2] / 100
        base = mm[np.flatnonzero(area >= 10).min(), 0, 0]                                                      # lowest slice with 10 square cm of lung
        spine = b & (hu > 150) & (abs(xy[..., 0] - .5) < .12) & (xy[..., 1] > .45)
        ok = [i for i in range(n) if spine[i].any() and abs(mm[i, 0, 0] - base) < 150]
        sx, sy = (np.median([np.median(mm[i, spine[i], a]) for i in ok]) for a in (2, 1))
        self.pos = np.stack([mm[..., 2] - sx, sy - mm[..., 1], base - mm[..., 0]], -1)
        q = hu[b & (off_centre(self.pos, 'liver') <= .25)]
        h = ndi.gaussian_filter1d(np.histogram(q[(q > 0) & (q < 200)], 40, (0, 200))[0].astype(float), 1)
        self.hu, self.body, self.volume = hu, b, pixel.prod() / 1000
        self.relative = hu - (2.5 + 5 * h.argmax())                                                            # against the usual brightness in the liver area


class Groups:
    """What the groups of one map look like over the naming patients."""

    def __init__(self, views, maps, count):
        self.V, self.I, self.count = views, maps, count
        body = lambda a: np.concatenate([a[c][views[c].body] for c in maps])
        self.flat = np.concatenate([maps[c].reshape(-1, 784)[views[c].body] for c in maps])
        self.pos, self.rel, self.hu = (body({c: getattr(v, a) for c, v in views.items()}) for a in ('pos', 'relative', 'hu'))
        total = np.bincount(np.concatenate([m.ravel() for m in maps.values()]), minlength=count)[:count]
        self.inside = np.bincount(self.flat, minlength=count)[:count]
        self.usable = (self.inside > total / 2) & (self.inside > 0)                                            # not mostly outside the body

    def fit(self, g):
        """How well a soft-tissue group fits each organ (0 = perfectly), or None."""
        w = self.flat == g
        if not 0 < np.median(self.hu[w]) < 200:
            return None
        p, b = np.median(self.pos[w], 0), np.median(self.rel[w])
        out = {}
        for o in ORDER:
            q, t = off_centre(p, o), (min(b, 0) if o in KIDNEYS else b) / HU_STEP
            out[o] = (q, q + t * t)
        return out

    def size(self, g):
        return np.mean([(self.I[c] == g).sum() * self.V[c].volume for c in self.I])

    def fill(self, o, ranked):
        """Add groups in this order until the organ's volume is reached; a group must mostly join the one big piece."""
        R, V, target, out = {c: np.zeros(m.shape, bool) for c, m in self.I.items()}, 0., ANATOMY[o][2], []
        for g in ranked:
            v = self.size(g)
            if out:
                a = t = 0
                for c, m in self.I.items():
                    w = m == g
                    if w.any():
                        lab, big = biggest(R[c] | w)
                        a, t = a + (lab[w] == big).sum(), t + w.sum()
                if a <= t / 2:
                    continue
            if abs(V + v - target) >= abs(V - target) and (out or not self.first_always):
                break
            V += v
            out.append(int(g))
            for c, m in self.I.items():
                R[c] |= m == g
        return out

    first_always = False


def by_anatomy(G):
    """Rules on position, brightness, size and shape."""
    found = []
    for g in np.flatnonzero(G.usable):
        f = G.fit(g)
        r = [(s, TIE[o], o) for o, (q, s) in f.items() if q <= 1] if f else []
        if r:
            found.append((*min(r), int(g)))
    return {o: G.fill(o, [g for _, _, q, g in sorted(found) if q == o]) for o in ORDER}


def coarse_to_fine(G, G96):
    guide, kidney, out = by_anatomy(G96), by_anatomy(G), {o: [] for o in ORDER}
    share = {o: np.bincount(np.concatenate([G.I[c].reshape(-1, 784)[G.V[c].body & np.isin(G96.I[c].reshape(-1, 784), guide[o])] for c in G.I]), minlength=G.count)[:G.count] / np.maximum(G.inside, 1)
             for o in ('spleen', 'liver')}
    kidney = {g: o for o in KIDNEYS for g in kidney[o]}
    for g in np.flatnonzero(G.usable):
        g = int(g)
        o = max(('liver', 'spleen'), key=lambda q: share[q][g])
        mostly = share[o][g] > .5
        if g in kidney:                                     # fits a kidney and the liver or spleen area: the larger share wins
            near = (off_centre(G.pos[G.flat == g], kidney[g]) <= 1).sum() / G.inside[g]
            out[o if mostly and share[o][g] > near else kidney[g]].append(g)
        elif mostly:
            out[o].append(g)
    return out


def sure_first(G, centres):
    C = centres.astype(float)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    soft, core, fits = [], {o: [] for o in ORDER}, {}
    for g in np.flatnonzero(G.usable):
        f = G.fit(g)
        if f is None:
            continue
        soft.append(int(g))
        s, _, o = min((v[1], TIE[o], o) for o, v in f.items())
        fits.setdefault(o, []).append((s, int(g)))
        if s <= SURE:
            core[o].append((s, int(g)))
    core = {o: [g for _, g in sorted(core[o])] or ([min(fits[o])[1]] if o in fits else []) for o in ORDER}
    used, like = {g for x in core.values() for g in x}, {o: (C @ C[core[o]].T).max(1) if core[o] else np.full(G.count, -9.) for o in ORDER}
    G.first_always = True
    return {o: G.fill(o, core[o] + sorted((g for g in soft if g not in used and max(ORDER, key=lambda q: like[q][g]) == o), key=lambda g: -like[o][g])) for o in ORDER}


if __name__ == '__main__':
    method, rule, who, out = sys.argv[1], sys.argv[2], patients(), []
    views = {c: View(c) for c in calibration_patients()}
    for fold in range(5):
        cs = [c for c in views if who[c]['fold'] != fold]
        z, V = {c: np.load(WORK / f'maps/{method}/fold{fold}/{c}.npz') for c in cs}, {c: views[c] for c in cs}
        G = Groups(V, {c: z[c]['384'] for c in cs}, GROUPS)
        if rule == 'coarse':
            out.append(coarse_to_fine(G, Groups(V, {c: z[c]['96'] for c in cs}, GUIDE_GROUPS)))
        else:
            out.append(sure_first(G, np.load(WORK / f'maps/{method}/fold{fold}/centres.npy')))
    (WORK / 'names').mkdir(exist_ok=True)
    save_json(WORK / f'names/{method}_{rule}.json', out)
    print('named', method, rule, [{o: len(g) for o, g in x.items()} for x in out])
