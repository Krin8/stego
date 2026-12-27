"""K-means with greedy k-means++ on the GPU (or processor), after the rules of scikit-learn. Imported; not run by itself."""
import numpy as np
import torch

B = 25000        # patches per block


class KMeans:
    """X: (1,000,000, D) patches whose last two columns are the weighted position."""

    def __init__(self, X):
        self.N, self.D = X.shape
        if self.N != 1_000_000:
            raise ValueError('this version groups exactly 1,000,000 patches')
        self.dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
        m1, m2 = np.zeros(self.D - 2), np.zeros(self.D - 2)
        for i in range(0, self.N, 50000):
            d = np.asarray(X[i:i + 50000, :-2]).astype(np.float64)
            m1 += d.sum(0)
            m2 += np.einsum('ij,ij->j', d, d)
        mean, var = m1 / self.N, m2 / self.N - (m1 / self.N)**2
        p = np.asarray(X[:, -2:])
        pm = p.mean(0, dtype=np.float64)
        self.X, m = torch.empty((self.N, self.D), device=self.dev), torch.from_numpy(mean.astype(np.float32)).to(self.dev)
        for i in range(0, self.N, 50000):
            self.X[i:i + 50000, :-2] = torch.from_numpy(np.ascontiguousarray(X[i:i + 50000, :-2])).to(self.dev) - m
        self.X[:, -2:] = torch.from_numpy(p - pm.astype(np.float32)).to(self.dev)
        self.mean = np.r_[mean, pm]
        self.tol = float(np.r_[var, p.var(0, dtype=np.float64)].mean()) * 1e-4
        self.xx = torch.cat([(self.X[i:i + B]**2).sum(1) for i in range(0, self.N, B)])

    def dist(self, C, i):
        return (self.xx[i:i + B, None] + (C * C).sum(1)[None] - 2 * (self.X[i:i + B] @ C.T)).clamp(min=0)

    def start(self, k, rs):
        X, N = self.X, self.N
        C, trials = torch.empty((k, self.D), device=self.dev), 2 + int(np.log(k))
        C[0] = X[int(rs.choice(N, p=np.full(N, 1 / N)))]
        near = torch.cat([self.dist(C[:1], i)[:, 0] for i in range(0, N, B)])
        for c in range(1, k):
            cum = np.cumsum(near.cpu().numpy(), dtype=np.float64)
            Q = X[torch.from_numpy(np.minimum(np.searchsorted(cum, rs.uniform(size=trials) * cum[-1]), N - 1)).to(self.dev)]
            d = torch.cat([torch.minimum(near[i:i + B, None], self.dist(Q, i)) for i in range(0, N, B)])
            b = int(d.view(1000, 1000, trials).sum(1).cpu().numpy().sum(0, dtype=np.float64).argmin())
            near, C[c] = d[:, b].clone(), Q[b]
        return C

    def step(self, C, update):
        k, dev, lab, dm, sums, cnt = len(C), self.dev, [], [], [], []
        for i in range(0, self.N, B):
            d, a = self.dist(C, i).min(1)
            lab.append(a)
            dm.append(d)
            if update:
                x = self.X[i:i + B]
                if k <= 192:
                    H = torch.zeros((k, len(x)), device=dev)
                    H.scatter_(0, a[None], 1.)
                    sums.append(H @ x)
                    cnt.append(H.sum(1))
                else:
                    sums.append(torch.zeros((k, self.D), device=dev).index_add_(0, a, x))
                    cnt.append(torch.zeros(k, device=dev).index_add_(0, a, torch.ones(len(x), device=dev)))
        lab, dm = torch.cat(lab), torch.cat(dm)
        if not update:
            return lab, float(dm.view(1000, 1000).sum(1).cpu().numpy().sum(dtype=np.float64)), None
        S, W = torch.stack(sums).cpu().numpy().sum(0, dtype=np.float64), torch.stack(cnt).cpu().numpy().sum(0, dtype=np.float64)
        empty = np.flatnonzero(W == 0)
        if len(empty):                                  # an empty group restarts at the worst-fitting patch
            ln, far = lab.cpu().numpy(), np.argsort(-dm.cpu().numpy())[:len(empty)]
            for e, q in zip(empty, far):
                v = self.X[int(q)].cpu().numpy()
                S[ln[q]] -= v
                W[ln[q]] -= 1
                S[e], W[e] = v, 1
        return lab, None, torch.from_numpy((S / W[:, None]).astype(np.float32)).to(dev)

    @torch.inference_mode()
    def fit(self, k, seed, tries=3, rounds=100):
        rs, best = np.random.RandomState(seed), None
        for _ in range(tries):
            C, old = self.start(k, rs), None
            for _r in range(rounds):
                lab, _, new = self.step(C, True)
                shift, C = float(((new - C)**2).sum()), new
                if (old is not None and bool((lab == old).all())) or shift <= self.tol:
                    break
                old = lab
            lab, inertia, _ = self.step(C, False)
            if best is None or inertia < best[1]:
                best = (C.cpu().numpy() + self.mean.astype(np.float32), inertia)
        return best[0].astype(np.float32)
