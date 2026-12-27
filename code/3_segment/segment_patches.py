"""STEP 7. Give every patch of new patients one of the 384 groups. No labels are read.

What it does:  body map, adapting to the patient, then the 3D formula (docs/METHOD.md, steps 9 to 11).
Goes in:       head, trained groups and widths of one training (steps 3 to 6).
Comes out:     work_folder/maps/stego_runR/foldF/NAME.npz with the maps "384" and "96" (28 x 28 patches per slice)
Run:           python segment_patches.py FOLD RUN [NAME ...]
Patients:      all patients of this fold, and the calibration patients of the other folds (only to name the groups later).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from head import encoder
from project import GROUPS, GUIDE_GROUPS, GUIDE_WEIGHT, POSITION_WEIGHT, WORK, calibration_patients, np, patients, read_json, run_folder, training_patients
from spatial import BodyMap, neighbour_weights, solve, winner

fold, run = int(sys.argv[1]), int(sys.argv[2])
d, encode, train = run_folder(fold, run), encoder(fold, run), training_patients(fold)
own = [c for c, p in patients().items() if p['fold'] == fold]
w, out = read_json(d / 'widths.json'), WORK / f'maps/stego_run{run}/fold{fold}'
out.mkdir(parents=True, exist_ok=True)
maps = {'384': BodyMap(encode, train, own, np.load(d / 'centres.npy'), POSITION_WEIGHT, GROUPS, w['t_384']),
        '96': BodyMap(encode, train, own, np.load(d / 'guide_centres.npy'), GUIDE_WEIGHT, GUIDE_GROUPS, w['t_96'])}
for c in sys.argv[3:] or sorted(set(own) | set(calibration_patients())):
    k, y = encode(c)
    W = neighbour_weights(k, y, w)
    np.savez_compressed(out / f'{c}.npz', **{g: winner(solve(m.adapted(k, y, keep_shift=g == '384'), W)) for g, m in maps.items()})
    print('segmented', c, 'fold', fold, 'run', run, flush=True)
