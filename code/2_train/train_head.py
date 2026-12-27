"""STEP 3. Train the STEGO head. No labels are read.

What it does:  learns, from pairs of patches, which frozen BiomedCLIP tokens should move together and which apart (docs/METHOD.md, step 6).
Goes in:       prepared patients of the other four folds (step 1) and the fold's token directions (step 2).
Comes out:     work_folder/foldF/runR/head.pt and head.json (thresholds, checks, loss per update)
Run:           python train_head.py FOLD RUN        (RUN is 1, 2 or 3)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from head import ExtraInputs, Head, Rarity, draw_sample
from project import WORK, Patient, average_five, np, run_folder, save_json, seed_of, torch, training_patients

UPDATES, SAMPLES, LEARNING_RATE = 100, 16, .0005
NEAR = 40.            # mm


def pair_loss(S, x, t, rarity):
    """Losses inside one sample. S: codes, x: description of the patches, t: thresholds."""
    off = ~torch.eye(len(S), dtype=torch.bool)
    c, A, b = S @ S.T, x['average'] @ x['average'].T, t['b']
    w = rarity(x['average']).sqrt()
    W = w[:, None] * w[None]
    d = torch.cdist(x['mm'], x['mm'])
    near = (d <= NEAR) & off
    smooth = (near & (x['edge'] <= t['edge_low']) & (x['contrast'] <= t['contrast_low'])) * W
    alike = near & (A >= b) & ((x['edge'] >= t['edge_high']) | (x['contrast'] >= t['contrast_high']))
    close = torch.exp(-d**2 / (2 * 40.**2)) * torch.exp(-(x['hu'][:, None] - x['hu'][None])**2 / (2 * 30.**2))
    pull, push = (A - b).clamp(min=0) * close * (off & ~alike) * W, (b - A).clamp(0, .2) * off * W
    alike = alike * W
    return ((pull * (1 - c)).sum() / pull.sum().clamp(min=1e-8)
            + .5 * ((push * c.clamp(min=0)).sum() / push.sum().clamp(min=1e-8))
            + (1 - (S * x['tokens5'][:, 2]).sum(1)).mean()                      # keep: stay close to the frozen token
            + (smooth * (1 - c)).sum() / smooth.sum().clamp(min=1)
            + .5 * ((alike * c.clamp(min=0)).sum() / alike.sum().clamp(min=1)))


def cross_loss(S, S2, x, x2, b, rarity):
    """The same pull and push between slices of two patients."""
    A, c = x['average'] @ x2['average'].T, S @ S2.T
    W = (rarity(x['average'])[:, None] * rarity(x2['average'])[None]).sqrt()
    pull = (A - b).clamp(min=0) * torch.exp(-torch.cdist(x['xy'], x2['xy'])**2 / (2 * .1**2)) * W
    push = (b - A).clamp(0, .2) * W
    return (pull * (1 - c)).sum() / pull.sum().clamp(min=1e-8) + .5 * ((push * c.clamp(min=0)).sum() / push.sum().clamp(min=1e-8))


def partner_finder(train, rows):
    """For a slice: one of the five other patients with the most similar slice, drawn at random."""
    at, D = {r: i for i, r in enumerate(rows)}, {c: np.load(WORK / 'patients' / c / 'quarter_tokens.npy') for c in train}
    has = {c: (np.abs(D[c]).sum(2) > 0).astype(np.float32) for c in train}

    def pick(i, rng):
        c, z = rows[i]
        best = []
        for d in train:
            if d != c:
                s = np.einsum('hd,zhd->z', D[c][z], D[d]) / np.maximum(1, has[d] @ has[c][z])
                best.append((-float(s.max()), d, int(s.argmax())))
        _, d, y = sorted(best)[:5][int(rng.integers(5))]
        return at[d, y]
    return pick


def code_health(s):
    """Signs of a collapsed head: all codes alike, dead numbers, few directions used."""
    n, c, e = len(s), s @ s.T, torch.linalg.eigvalsh(torch.cov(s.T)).clamp(min=0)
    return dict(mean_pair_cosine=float((c.sum() - c.trace()) / (n * (n - 1))), directions_used=float(e.sum()**2 / (e**2).sum()), dead_numbers=int((s.std(0) < 1e-6).sum()), finite=bool(torch.isfinite(s).all()))


def train(fold, run):
    seed, names = seed_of(fold, run), training_patients(fold)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    ks = {c: Patient(c) for c in names}
    x = np.concatenate([k.brightness[k.body] for k in ks.values()])
    x = x[np.sort(np.random.default_rng(seed + 3).choice(len(x), 20000, replace=False))].astype(np.float64)
    mean, sd = x.mean(0).astype(np.float32), x.std(0).astype(np.float32)
    extra, rows = ExtraInputs(fold, mean, sd), [(c, r) for c in names for r in range(ks[c].n)]
    sample = lambda i, rng: draw_sample(ks[rows[i][0]], rows[i][1], rng, extra)
    model = Head()
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    run_head = lambda m, xs: m(*(torch.cat([x[k] for x in xs]) for k in ('tokens5', 'xy', 'extra')))
    rng = np.random.default_rng(seed)
    order, cur = rng.permutation(len(rows)), 0

    # fixed samples to watch for collapse
    r = np.random.default_rng(seed + 2)
    watch = [sample(i, r) for i in r.choice(len(rows), 8, replace=False)]

    # thresholds from 200 random samples
    r, a, e, b, upper = np.random.default_rng(seed + 1), [], [], [], np.triu_indices(256, 1)
    for i in r.choice(len(rows), 200, replace=False):
        x = sample(i, r)
        near = (torch.cdist(x['mm'], x['mm']).numpy() <= NEAR)[upper]
        a.append((x['average'] @ x['average'].T).numpy()[upper])
        e.append(x['edge'].numpy()[upper][near])
        b.append(x['contrast'].numpy()[upper][near])
    e, b, p = np.concatenate(e), np.concatenate(b), lambda v, q: float(np.percentile(v, q))
    t = dict(b=p(np.concatenate(a), 80), edge_low=p(e, 30), edge_high=p(e, 70), contrast_low=p(b, 30), contrast_high=p(b, 70))
    pick, r5, r6, a = partner_finder(names, rows), np.random.default_rng(seed + 5), np.random.default_rng(seed + 6), []
    for i in r6.choice(len(rows), 200, replace=False):
        x, y = sample(i, r6), sample(pick(i, r6), r6)
        a.append((x['average'] @ y['average'].T).numpy().ravel())
    t['b_cross'] = p(np.concatenate(a), 80)
    r = np.random.default_rng(seed + 7)
    rarity = Rarity([sample(i, r) for i in r.choice(len(rows), 40, replace=False)], t['b'])

    model.train()
    losses = []
    for _ in range(UPDATES):
        if cur + SAMPLES > len(order):
            order, cur = rng.permutation(len(rows)), 0
        chosen = order[cur:cur + SAMPLES]
        cur += SAMPLES
        xs = [sample(i, rng) for i in chosen]
        s = run_head(model, xs).split(256)
        loss = torch.stack([pair_loss(y, x, t, rarity) for y, x in zip(s, xs)]).mean()
        ps = [sample(pick(i, r5), r5) for i in chosen]
        s2 = run_head(model, ps).split(256)
        loss = loss + torch.stack([cross_loss(y, y2, x, x2, t['b_cross'], rarity) for y, y2, x, x2 in zip(s, s2, xs, ps)]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            raise SystemExit('the loss is not finite')
        opt.step()
        losses.append(float(loss.detach()))

    model.eval()
    with torch.no_grad():
        h = code_health(run_head(model, watch))
    if not h['finite'] or h['dead_numbers'] or h['mean_pair_cosine'] > .95 or h['directions_used'] < 2:
        raise SystemExit(f'the head collapsed: {h}')
    d = run_folder(fold, run)
    torch.save(model.state_dict(), d / 'head.pt')
    save_json(d / 'head.json', dict(fold=fold, run=run, seed=seed, updates=UPDATES, thresholds=t, brightness_scale=[mean.tolist(), sd.tolist()], health=h, losses=losses))
    print('trained', fold, run, h)


if __name__ == '__main__':
    train(int(sys.argv[1]), int(sys.argv[2]))
