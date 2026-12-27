"""The 3D formula, the body map and the adapting step. Imported by segmentation and the K-means baselines; not run by itself."""
import numpy as np
from project import WORK, distances, join
from scipy import ndimage as ndi
from scipy import sparse

# ---------------------------------------------------------------- memberships and the 3D formula
SHARE = .8        # how much a patch listens to its neighbours
STEPS = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]


def memberships(d, t):
    e = np.exp(-(d - d.min(1, keepdims=True)) / np.float32(t))
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def neighbours(n):
    """All pairs of touching patches in 3D (26 neighbours), listed from both sides."""
    G, I, J = np.arange(n * 784).reshape(n, 28, 28), [], []
    for d in STEPS:
        a, b = zip(*[(slice(max(0, -q), m - max(0, q)), slice(max(0, q), m - max(0, -q))) for q, m in zip(d, (n, 28, 28))])
        I.append(G[a].ravel())
        J.append(G[b].ravel())
    return np.concatenate(I), np.concatenate(J)


def pair_differences(u, B, mm, I, J):
    c = np.concatenate([np.einsum('ij,ij->i', u[I[i:i + 200000]], u[J[i:i + 200000]]) for i in range(0, len(I), 200000)])
    return 1 - c, np.abs(B[I] - B[J]), np.linalg.norm(mm[I] - mm[J], axis=1)


def neighbour_weights(k, u, w):
    """Sparse matrix W; its rows sum to 1. w: widths s (code), b (brightness), r (mm)."""
    I, J = neighbours(k.n)
    c, b, r = pair_differences(u, k.brightness[..., 0].ravel(), k.mm.reshape(-1, 3), I, J)
    v = np.exp(-np.maximum(c, 0) / w['s'] - b**2 / (2 * w['b']**2) - r**2 / (2 * w['r']**2)).astype(np.float32) + 1e-12
    W = sparse.csr_matrix((v, (I, J)), shape=(len(u),) * 2, dtype=np.float32)
    return sparse.diags((1 / np.asarray(W.sum(1)).ravel()).astype(np.float32)).dot(W).tocsr()


def solve(P, W, a=SHARE):
    """(1 - a)(I - aW)^-1 P, solved step by step (Chebyshev iteration)."""
    b, X0 = (1 - a) * P, P.copy()
    X, w = a * (W @ X0) + b, 1.
    for i in range(1, 200):
        w = 1 / (1 - a * a / 2) if i == 1 else 1 / (1 - a * a * w / 4)
        N = w * (a * (W @ X) + b - X0) + X0
        e = float(np.abs(N - X).max())
        X0, X = X, N
        if e < 2e-6:
            return X
    raise RuntimeError('the 3D formula did not settle')


def winner(P):
    return P.argmax(1).astype(np.uint16).reshape(-1, 28, 28)


def membership_width(encode, train, centres, weight, groups, scale=None):
    """t: median gap between the nearest and the second-nearest centre, on every tenth training patient."""
    gap = []
    for c in train[::10]:
        k, y = encode(c)
        d = np.partition(distances(y, k.positions(groups), weight, centres)[k.body.reshape(-1)], 1, axis=1)[:, :2]
        gap.append(d[:, 1] - d[:, 0])
    return float(np.median(np.concatenate(gap)))


def neighbour_widths(encode, train):
    """s, b, r: medians over touching body patches of every tenth training patient."""
    q = dict(s=[], b=[], r=[])
    for c in train[::10]:
        k, u = encode(c)
        I, J = neighbours(k.n)
        ok = k.body.reshape(-1)[I] & k.body.reshape(-1)[J]
        for name, v in zip('sbr', pair_differences(u, k.brightness[..., 0].ravel(), k.mm.reshape(-1, 3), I[ok], J[ok])):
            q[name].append(v)
    return {name: float(np.median(np.concatenate(v))) for name, v in q.items()}


# ---------------------------------------------------------------- height in the body
STEP, OFFSETS, STRETCHES, GRID = 5., np.arange(-600, 601, 5.), (.85, .925, 1., 1.075, 1.15), np.arange(-1000, 1001, 5.)


def _place(X, Z, T, W):
    """Best stretch and shift of one patient on a template T (seen W times per height)."""
    ok, r = W >= max(1, .1 * W.max()), []
    for s in STRETCHES:
        h = s * (Z - Z.mean())
        for o in OFFSETS:
            i = np.round((h + o + 1000) / STEP).astype(int)
            k = (i >= 0) & (i < len(W))
            k[k] &= ok[i[k]]
            if k.mean() >= .6:
                r.append((((X[k] - T[i[k]])**2).mean() + .5 * (1 - k.mean()) * 2 + .02 * abs(s - 1) / .15, s, o))
    return min(r)[1:] if r else None


def _template(X, Z, rounds=12):
    """One common body, built from the training patients."""
    order = sorted(sorted(X), key=lambda c: -np.ptp(Z[c]))
    T, W = np.zeros((len(GRID), X[order[0]].shape[1])), np.zeros(len(GRID))

    def put(T, W, c, s, o):
        h = s * (Z[c] - Z[c].mean()) + o
        g = GRID[(GRID >= h.min()) & (GRID <= h.max())]
        i, j = np.searchsorted(GRID, g), np.argsort(h)
        T[i] += np.stack([np.interp(g, h[j], X[c][j, d]) for d in range(X[c].shape[1])], 1)
        W[i] += 1
    mean = lambda T, W: T / np.maximum(W, 1)[:, None]
    par = {order[0]: (1., 0.)}
    put(T, W, order[0], 1., 0.)
    for c in order[1:]:
        b = _place(X[c], Z[c], mean(T, W), W)
        if b:
            par[c] = b
            put(T, W, c, *b)
    for _ in range(rounds):
        T, W = np.zeros_like(T), np.zeros_like(W)
        for c, p in par.items():
            put(T, W, c, *p)
        M = mean(T, W)
        new = {c: _place(X[c], Z[c], M, W) or par.get(c, (1., 0.)) for c in sorted(X)}
        done, par = new == par, new
        if done:
            break
    return par, mean(T, W), W


def body_heights(train, others):
    """Height (mm) of every slice in a common body, from image content only. The template uses the training patients."""
    from project import read_json
    P, Z = {}, {}
    for c in train + others:
        d = WORK / 'patients' / c
        i = read_json(d / 'info.json')
        P[c], Z[c] = np.load(d / 'body_profile.npy'), np.array(i['slices']) * float(i['spacing_zyx'][0])
    A = np.concatenate([P[c] for c in train])
    X = {c: (P[c] - A.mean(0)) / A.std(0) for c in P}
    par, T, W = _template({c: X[c] for c in train}, {c: Z[c] for c in train})
    par = dict(par)
    for c in others:
        par[c] = _place(X[c], Z[c], T, W)
        if par[c] is None:
            raise RuntimeError(f'{c} does not fit the body template')
    return {c: p[0] * (Z[c] - Z[c].mean()) + p[1] for c, p in par.items()}


# ---------------------------------------------------------------- body map and adapting to the patient
NX, MM = 20, 20.


class BodyMap:
    """Where in the body each group usually lies, learned from the training patients without labels."""

    def __init__(self, encode, train, others, centres, weight, groups, t):
        self.centres, self.weight, self.groups, self.t = centres, weight, groups, t
        self.heights = body_heights(train, others)
        self.low = min(self.heights[c].min() for c in train)
        self.nh = int((max(self.heights[c].max() for c in train) - self.low) // MM) + 1
        size = NX * NX * self.nh
        A, self.n, mu = np.zeros((groups, size), np.float32), np.zeros(groups), 0.
        for c in train:
            k, y = encode(c)
            b = np.flatnonzero(k.body.reshape(-1))
            T = sparse.csr_matrix((np.full(len(b), 1 / len(b), np.float32), (self.places(k)[b], np.arange(len(b)))), shape=(size, len(b)))
            m = memberships(self.distances(k, y), t)[b]
            A += (T @ m).T
            self.n += m.sum(0) / len(train)
            mu = mu + (m.T @ join(y, k.positions(groups), weight)[b]).astype(np.float64) / len(train)
        self.member_mean = mu / np.maximum(self.n[:, None], 1e-9)

        def share(u):
            w = ndi.gaussian_filter(u.astype(np.float64), (0, 1, 1, 1), mode='constant')
            return .999 * w / np.maximum(w.sum((1, 2, 3), keepdims=True), 1e-12) + .001 / w[0].size
        a = A.reshape(groups, NX, NX, self.nh)
        self.ratio = (share(a) / share(a.sum(0, keepdims=True))).reshape(groups, -1).astype(np.float32)

    def distances(self, k, y, centres=None):
        return distances(y, k.positions(self.groups), self.weight, self.centres if centres is None else centres)

    def places(self, k):
        p, h = np.clip((k.xy.reshape(-1, 2) * NX).astype(int), 0, NX - 1), np.repeat(self.heights[k.name], 784)
        return (p[:, 0] * NX + p[:, 1]) * self.nh + np.clip(np.floor((h - self.low) / MM).astype(int), 0, self.nh - 1)

    def adapted(self, k, y, keep_shift=True, rounds=3):
        """Memberships of a new patient after the body map and three label-free adapting rounds.

        keep_shift: a centre moves by how far this patient's members lie from the training patients' members (384 groups).
        Without it, the centre moves towards this patient's members themselves (used for the 96-group guide).
        """
        body, place = k.body.reshape(-1), self.places(k)

        def member(centres):
            P = memberships(self.distances(k, y, centres), self.t)
            P[body] *= self.ratio[:, place[body]].T
            return P / P.sum(1, keepdims=True)
        C0, n, J, P = self.centres.astype(np.float64), self.n[:, None], join(y, k.positions(self.groups), self.weight)[body], member(None)
        for _ in range(rounds):
            M = P[body]
            w = M.sum(0)[:, None]
            C = (C0 + (M.T @ J - w * self.member_mean) / np.maximum(n + w, 1e-9)) if keep_shift else (n * C0 + M.T @ J) / np.maximum(n + w, 1e-9)
            P = member(C.astype(np.float32))
        return P
