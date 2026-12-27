"""STEP 6. Train the 384 groups themselves. The head stays fixed. No labels are read, and no group number is used as an answer.

What it does:  moves the 384 group centres so that patches which belong together share groups (docs/METHOD.md, step 8).
Goes in:       head (step 3), starting groups (step 4) and widths (step 5).
Comes out:     work_folder/foldF/runR/centres.npy and groups.json
Run:           python train_groups.py FOLD RUN
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from head import Rarity, describe, draw_sample, load_head
from project import F, GROUPS, POSITION_WEIGHT, Patient, np, read_json, run_folder, save_json, seed_of, torch, training_patients

UPDATES, SLICES, LEARNING_RATE, REACH = 100, 16, .001, 25.


def whole_slice(k, z, extra):
    q = np.flatnonzero(k.body[z])
    x, y, c = describe(k, np.full(len(q), z), q, extra), q // 28, q % 28
    x['pos'] = torch.from_numpy(k.positions(GROUPS).reshape(k.n, 784, 2)[z, q].astype(np.float32))
    x['touch'] = torch.from_numpy(np.abs(y[:, None] - y) + np.abs(c[:, None] - c) == 1)
    return x


def memberships(S, pos, C, t):
    J = torch.cat((S, POSITION_WEIGHT * pos), 1)
    return -((J**2).sum(1, keepdim=True) - 2 * J @ C.T + (C**2).sum(1)[None]) / t          # before the softmax


def group_loss(L, x, t, rarity):
    """o = overlap of two patches' memberships: 1 = same groups, 0 = no shared group."""
    r = (.5 * F.log_softmax(L, 1)).exp()
    o, off = r @ r.T, ~torch.eye(len(r), dtype=torch.bool)
    A, b, w = x['average'] @ x['average'].T, t['b'], rarity(x['average']).sqrt()
    W, d = w[:, None] * w[None], torch.cdist(x['mm'], x['mm'])
    edge = (x['edge'] >= t['edge_high']) | (x['contrast'] >= t['contrast_high'])
    plain = (x['edge'] <= t['edge_low']) & (x['contrast'] <= t['contrast_low'])
    close = torch.exp(-d**2 / 3200) * torch.exp(-(x['hu'][:, None] - x['hu'][None])**2 / 1800)
    pull = (A - b).clamp(min=0) * close * (off & ~((d <= 40) & (A >= b) & edge)) * W
    push = (b - A).clamp(0, .2) * torch.exp(-d**2 / (2 * REACH**2)) * off * W
    mean = lambda w_, v: (w_ * v).sum() / w_.sum().clamp(min=1e-8)
    return torch.stack((mean(pull, 1 - o), mean(push, o), mean((x['touch'] & plain) * W, 1 - o), mean((x['touch'] & edge) * W, o)))


def train(fold, run):
    d, names = run_folder(fold, run), training_patients(fold)
    head, r, extra = load_head(fold, run)
    t, seed, width = r['thresholds'], seed_of(fold, run), read_json(d / 'widths.json')['t_384']
    ks = {c: Patient(c) for c in names}
    rows = [(c, z) for c in names for z in range(ks[c].n)]
    g = np.random.default_rng(seed + 7)
    rarity = Rarity([draw_sample(ks[rows[i][0]], rows[i][1], g, extra) for i in g.choice(len(rows), 40, replace=False)], t['b'])
    C0 = torch.from_numpy(np.load(d / 'start_centres.npy').astype(np.float32))
    C = C0.clone().requires_grad_()
    opt = torch.optim.Adam([C], lr=LEARNING_RATE)
    g = np.random.default_rng(seed + 21)
    order, cur = g.permutation(len(rows)), 0
    slices = lambda chosen: [x for x in (whole_slice(ks[rows[i][0]], rows[i][1], extra) for i in chosen) if len(x['average']) > 32]
    cat = lambda xs, k: torch.cat([x[k] for x in xs])
    codes = lambda xs: head(cat(xs, 'tokens5'), cat(xs, 'xy'), cat(xs, 'extra'))
    check = slices(np.random.default_rng(seed + 23).choice(len(rows), 24, replace=False))
    entropy = lambda l: -(F.softmax(l, 1) * F.log_softmax(l, 1)).sum(1).mean()
    losses = []
    for _ in range(UPDATES):
        if cur + SLICES > len(order):
            order, cur = g.permutation(len(rows)), 0
        xs = slices(order[cur:cur + SLICES])
        cur += SLICES
        with torch.no_grad():
            S = codes(xs)
            L0 = memberships(S, cat(xs, 'pos'), C0, width)
            p0 = F.softmax(L0, 1).mean(0)
        L = memberships(S, cat(xs, 'pos'), C, width)
        e = torch.stack([group_loss(l, x, t, rarity) for l, x in zip(L.split([len(x['average']) for x in xs]), xs)]).mean(0)
        p = F.softmax(L, 1).mean(0)
        keep = ((C - C0)**2).sum(1).mean() / 2                                             # stay near the start
        guard = (p0 * (p0.clamp(min=1e-12) / p.clamp(min=1e-12)).log()).sum()              # keep the group sizes
        blur = (entropy(L) - entropy(L0)).clamp(min=0)                                     # do not get vaguer
        loss = e[0] + .5 * e[1] + e[2] + .5 * e[3] + keep + guard + blur
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            raise SystemExit('the loss is not finite')
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        S = codes(check)
        used, before = (len(memberships(S, cat(check, 'pos'), c, width).argmax(1).unique()) for c in (C, C0))
    if used < .9 * before:
        raise SystemExit(f'too many groups went out of use: {before} -> {used}')
    np.save(d / 'centres.npy', C.detach().numpy().astype(np.float32))
    save_json(d / 'groups.json', dict(fold=fold, run=run, used_before=before, used_after=used, losses=losses))
    print('groups trained', fold, run, 'in use', before, '->', used)


if __name__ == '__main__':
    train(int(sys.argv[1]), int(sys.argv[2]))
