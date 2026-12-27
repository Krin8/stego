"""The STEGO head and its inputs. Imported by the training and segmentation steps; not run by itself."""
import numpy as np
import torch
import torch.nn.functional as F
from project import Patient, average_five, five_slices, fold_folder, read_json, run_folder, unit

_y, _x = np.divmod(np.arange(784), 28)
RING = np.stack([np.clip(_y + a, 0, 27) * 28 + np.clip(_x + b, 0, 27) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], 1)   # the 8 patches around each patch


class Head(torch.nn.Module):
    """code = normalise(frozen token + R(inputs)). R starts at zero, so training starts from the frozen token."""

    def __init__(self):
        super().__init__()
        self.drop, self.a, self.b = torch.nn.Dropout(.1), torch.nn.Linear(3862 + 528, 768), torch.nn.Linear(768, 768)
        torch.nn.init.zeros_(self.b.weight)
        torch.nn.init.zeros_(self.b.bias)

    def forward(self, tokens5, xy, extra):
        r = self.b(F.relu(self.a(self.drop(torch.cat((tokens5.flatten(1), xy, extra), 1)))))
        return F.normalize(tokens5[:, 2] + r, dim=1)


class ExtraInputs:
    """Brightness of five slices (20 numbers), the 8 surrounding patches (512) and the 4 x 4 brightness grid (16)."""

    def __init__(self, fold, mean, sd):
        p = np.load(fold_folder(fold) / 'token_directions.npz')
        self.m, self.V = torch.from_numpy(p['m']), torch.from_numpy(p['V'][:, :64].copy())
        self.mean, self.sd = mean, sd

    def __call__(self, k, z, q):
        z, q = np.asarray(z), np.asarray(q)
        five = ((k.brightness[five_slices(z, k.n), q[:, None]] - self.mean) / self.sd).reshape(len(q), 20).astype(np.float32)
        u, where = np.unique(z, return_inverse=True)
        t = torch.stack([(unit(k.tokens[s]) - self.m) @ self.V for s in u])
        around = t[torch.from_numpy(where)[:, None], torch.from_numpy(RING[q])].flatten(1)
        grid = (np.asarray(k.grid[z, q], np.float32) - self.mean[0]) / self.sd[0]
        return torch.cat((torch.from_numpy(five), around, torch.from_numpy(grid.astype(np.float32))), 1)


def line_edge(k, z, q):
    """Strongest brightness edge on the straight line between every two patches."""
    i, j = np.triu_indices(len(z), 1)
    t = np.linspace(0, 1, 17, dtype=np.float32)[None, :, None]
    p = k.centres_yx[z[i], q[i]][:, None] * (1 - t) + k.centres_yx[z[j], q[j]][:, None] * t
    s = np.where(np.arange(17)[None] < 8.5, z[i][:, None], z[j][:, None])      # first half in one slice, second half in the other
    b = np.array(k.boxes, np.float32)[s]
    yx = np.clip(np.rint((p + .5 - b[..., :2]) * 448 / b[..., 2:3] - .5), 0, 447).astype(np.int64)
    u, where = np.unique(s, return_inverse=True)
    m = np.stack([k.edges[x] for x in u])[where.reshape(s.shape), yx[..., 0], yx[..., 1]].max(1)
    E = np.zeros((len(z), len(z)), np.float32)
    E[i, j] = E[j, i] = m
    return torch.from_numpy(E)


def describe(k, z, q, extra):
    """Everything the losses need about the patches (z, q) of patient k."""
    u = k.five_tokens(z, q)
    m = torch.from_numpy(k.brightness[z, q, 0])
    return dict(tokens5=u, xy=torch.from_numpy(k.xy[z, q]), extra=extra(k, z, q), average=average_five(u), mm=torch.from_numpy(k.mm[z, q]),
                hu=torch.from_numpy(k.hu[z, q]), edge=line_edge(k, z, q), contrast=(m[:, None] - m[None]).abs())


def draw_sample(k, row, rng, extra):
    """One training sample: 256 random body patches from a slice and its two nearest slices."""
    rows = np.array(sorted(range(k.n), key=lambda r: (abs(r - row), r))[:3])
    pool = np.argwhere(k.body[rows])
    p = pool[np.sort(rng.choice(len(pool), 256, replace=False))]
    return describe(k, rows[p[:, 0]], p[:, 1], extra)


class Rarity:
    """Weight of a patch by how rare its tissue is (1/3 to 3)."""

    def __init__(self, samples, b):
        self.b, self.bank = b, torch.cat([x['average'] for x in samples])
        n = torch.cat([(q @ self.bank.T >= b).float().mean(1) for q in self.bank.split(1024)]).clamp(min=1 / len(self.bank))
        self.median = (1 / n).median()

    def __call__(self, a):
        n = (a @ self.bank.T >= self.b).float().mean(1).clamp(min=1 / len(self.bank))
        return ((1 / n) / self.median).clamp(1 / 3, 3)


def load_head(fold, run):
    """The trained head, its thresholds and its input maker."""
    d = run_folder(fold, run)
    r, m = read_json(d / 'head.json'), Head().eval()
    m.load_state_dict(torch.load(d / 'head.pt', weights_only=True))
    return m, r, ExtraInputs(fold, *(np.array(x, np.float32) for x in r['brightness_scale']))


def encoder(fold, run):
    """Function: patient name -> (Patient, codes of all its patches)."""
    m, _, extra = load_head(fold, run)

    @torch.inference_mode()
    def encode(name):
        k, out = Patient(name), []
        u, all_q = unit(k.tokens[:]), np.arange(784)
        for z in range(k.n):
            out.append(m(u[five_slices(z, k.n)].permute(1, 0, 2), torch.from_numpy(k.xy[z]), extra(k, np.full(784, z), all_q)))
        return k, torch.cat(out).numpy()
    return encode
