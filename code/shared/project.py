"""Shared settings, folders and small maths. Imported by every step; not run by itself.

Settings come from the environment variable STEGO_CONFIG, which names a JSON file (see config.example.json).
"""
import json
import os
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
import torch
import torch.nn.functional as F

CONFIG = json.loads(Path(os.environ.get('STEGO_CONFIG', 'config.json')).read_text())
WORK = Path(CONFIG['work_folder']).expanduser()
torch.set_num_threads(int(CONFIG.get('threads', 4)))

GROUPS, POSITION_WEIGHT = 384, .7            # the main groups
GUIDE_GROUPS, GUIDE_WEIGHT = 96, .5          # a coarse second map; only helps naming without labels
ORGANS = {'liver': 6, 'spleen': 1, 'right kidney': 2, 'left kidney': 3}      # AMOS label numbers
RUNS = (1, 2, 3)                             # three trainings, for the vote


def patients():
    """The patient list: name -> dict(fold, role). Role is 'calibration' or 'evaluation'."""
    out = {}
    for line in Path(CONFIG['patients_csv']).expanduser().read_text().split('\n')[1:]:
        if line.strip():
            name, fold, role = [x.strip() for x in line.split(',')]
            out[name] = dict(fold=int(fold), role=role)
    return dict(sorted(out.items()))


def training_patients(fold):
    return [c for c, p in patients().items() if p['fold'] != fold]


def calibration_patients():
    return [c for c, p in patients().items() if p['role'] == 'calibration']


def seed_of(fold, run=1):
    return 20261111 + 1000 * fold + 100 * (run - 1)


def fold_folder(fold):
    p = WORK / f'fold{fold}'
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_folder(fold, run):
    p = WORK / f'fold{fold}' / f'run{run}'
    p.mkdir(parents=True, exist_ok=True)
    return p


def unit(a):
    """Scale every vector to length 1."""
    return F.normalize(torch.from_numpy(np.asarray(a, np.float32)), dim=-1)


def five_slices(z, n):
    """Slice numbers z-2 ... z+2; the first and last slice are repeated at the ends."""
    return np.clip(np.asarray(z)[..., None] + np.arange(-2, 3), 0, n - 1)


SLICE_WEIGHTS = torch.tensor([1., 2., 3., 2., 1.])


def average_five(u):
    """(N, 5, 768) tokens -> (N, 768) weighted average of length 1."""
    return F.normalize((u * SLICE_WEIGHTS[None, :, None]).sum(1), dim=-1)


class Patient:
    """One prepared patient (made by 1_prepare/prepare_patient.py). Holds no labels."""

    def __init__(self, name):
        d = WORK / 'patients' / name
        self.name, self.info = name, json.loads((d / 'info.json').read_text())
        self.tokens = np.load(d / 'tokens.npy', mmap_mode='r')              # slices x 784 x 768, frozen BiomedCLIP
        self.n = len(self.tokens)
        self.geometry = np.load(d / 'geometry.npy')                         # in body, x, y, mean HU, pixels
        self.body = self.geometry[..., 0] > 0
        self.hu = self.geometry[..., 3]
        self.xy = np.load(d / 'positions.npy').reshape(self.n, 784, 2).astype(np.float32)
        self.brightness = np.load(d / 'brightness.npy')                     # mean, SD, 10th and 90th percentile
        self.grid = np.load(d / 'brightness_grid.npy', mmap_mode='r')       # 4 x 4 grid inside each patch
        self.edges = np.load(d / 'edges.npy', mmap_mode='r')                # brightness gradient, 448 x 448
        self.boxes = self.info['boxes']
        centres = np.load(d / 'centres_xy.npy')
        self.centres_yx = centres[..., ::-1].astype(np.float32)
        s = self.info['spacing_zyx']
        z = np.array(self.info['slices'], np.float32) * s[0]
        self.mm = np.stack((np.broadcast_to(z[:, None], centres.shape[:2]), centres[..., 1] * s[1], centres[..., 0] * s[2]), -1).astype(np.float32)

    def positions(self, groups):
        """Position in the body (0 to 1). The 384-group maps use 0, 0 outside the body, as in the scored version."""
        return (self.xy if groups == GUIDE_GROUPS else self.geometry[..., 1:3]).reshape(-1, 2)

    def five_tokens(self, z, q):
        return unit(self.tokens[five_slices(z, self.n), np.asarray(q)[:, None]])

    def flat_tokens(self):
        """All tokens of the patient, length 1, as (slices * 784, 768)."""
        out = []
        for i in range(0, self.n, 8):       # normalised eight slices at a time, which fixes the rounding
            t = torch.from_numpy(np.stack([np.asarray(x, np.float32).reshape(28, 28, 768).transpose(2, 0, 1).copy() for x in self.tokens[i:i + 8]]))
            out.append(F.normalize(t, dim=1).permute(0, 2, 3, 1).contiguous().numpy().reshape(-1, 768))
        return np.concatenate(out)


def join(code, xy, weight):
    """Code and weighted position side by side."""
    X = np.empty((len(code), code.shape[1] + 2), np.float32)
    X[:, :-2] = code
    X[:, -2:] = np.asarray(xy, np.float32) * np.float32(weight)
    return X


def distances(code, xy, weight, centres):
    """Squared distance of every patch to every group centre."""
    out = []
    for i in range(0, len(code), 6272):
        x = join(code[i:i + 6272], xy[i:i + 6272], weight)
        out.append(np.maximum(0.0, np.sum(x * x, axis=1, keepdims=True) + np.sum(centres * centres, axis=1)[None, :] - 2.0 * (x @ centres.T)))
    return np.concatenate(out)


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text())
