"""Reads the organ masks. Used ONLY by naming from labels and by scoring; no training or segmentation step imports this file."""
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from project import CONFIG, ORGANS
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '1_prepare'))


def organ_labels(name):
    """Every third slice of the mask; 6 liver, 1 spleen, 2 right kidney, 3 left kidney, 0 all else."""
    from prepare_patient import upright
    t = upright(nib.load(Path(CONFIG['label_folder']).expanduser() / f'{name}.nii.gz'))[0][::3].astype(np.uint8)
    return np.where(np.isin(t, list(ORGANS.values())), t, 0).astype(np.uint8)
