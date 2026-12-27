"""STEP 5. Measure how sharp memberships and neighbour weights should be. No labels are read.

Goes in:       head (step 3) and starting groups (step 4).
Comes out:     work_folder/foldF/runR/widths.json with t_384, t_96 (memberships) and s, b, r (3D formula)
Run:           python measure_widths.py FOLD RUN
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from head import encoder
from project import GROUPS, GUIDE_GROUPS, GUIDE_WEIGHT, POSITION_WEIGHT, np, run_folder, save_json, training_patients
from spatial import membership_width, neighbour_widths

fold, run = int(sys.argv[1]), int(sys.argv[2])
d, encode, train = run_folder(fold, run), encoder(fold, run), training_patients(fold)
w = neighbour_widths(encode, train)
w['t_384'] = membership_width(encode, train, np.load(d / 'start_centres.npy'), POSITION_WEIGHT, GROUPS)
w['t_96'] = membership_width(encode, train, np.load(d / 'guide_centres.npy'), GUIDE_WEIGHT, GUIDE_GROUPS)
save_json(d / 'widths.json', w)
print('widths', fold, run, w)
