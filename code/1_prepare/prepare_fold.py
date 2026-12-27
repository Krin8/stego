"""STEP 2. Prepare what all trainings of one fold share. No labels are read.

What it does:  finds the 64 main directions of the frozen tokens and draws the 1,000,000 training patches for the grouping.
Goes in:       the prepared patients of the other four folds (step 1).
Comes out:     work_folder/foldF/token_directions.npz and grouping_patches.npy
Run:           python prepare_fold.py FOLD
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from project import Patient, fold_folder, np, seed_of, training_patients, unit

fold = int(sys.argv[1])
r, X, flat, start = np.random.default_rng(seed_of(fold) + 31), [], [], 0
for c in training_patients(fold):
    k = Patient(c)
    p = np.argwhere(k.body)
    p = p[np.sort(r.choice(len(p), min(2000, len(p)), replace=False))]
    X.append(unit(k.tokens[p[:, 0], p[:, 1]]).numpy())
    flat.append(np.flatnonzero(k.body) + start)
    start += k.body.size
X = np.concatenate(X).astype(np.float64)
m = X.mean(0)
U = np.linalg.eigh(np.cov((X - m).T))[1][:, ::-1]
U = U * np.sign(U[abs(U).argmax(0), np.arange(768)])
np.savez(fold_folder(fold) / 'token_directions.npz', m=m.astype(np.float32), V=U[:, :128].astype(np.float32))
flat = np.concatenate(flat)
np.save(fold_folder(fold) / 'grouping_patches.npy', np.sort(np.random.default_rng(seed_of(fold)).choice(flat, 1_000_000, replace=False)))
print('fold', fold, 'prepared from', len(X), 'patches')
