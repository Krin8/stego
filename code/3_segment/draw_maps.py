"""STEP 8. Enlarge the 28 x 28 maps to the full 512 x 512 slices. No labels are read.

What it does:  enlarges every group's area smoothly, sharpens it along the CT's edges (guided filter), and takes the strongest group.
Goes in:       patch maps (step 7, or the K-means baselines) and the windowed slices (step 1).
Comes out:     work_folder/drawn/METHOD/foldF/NAME.npy with one group number per pixel; 384 means outside the body box
Run:           python draw_maps.py METHOD FOLD [NAME ...]         METHOD is a folder name in work_folder/maps, e.g. stego_run1
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from project import F, GROUPS, WORK, np, read_json, torch
from scipy import ndimage as ndi

SIZE, SMOOTH = 17, .01


def enlarge(grid, box, shape, mode, outside):
    y, x, s = box
    h, w = shape
    a = F.interpolate(torch.from_numpy(np.asarray(grid, np.float32).copy())[None, None], size=(s, s), mode=mode, **(dict(align_corners=False) if mode == 'bilinear' else {}))[0, 0].numpy()
    out = np.full((h, w), outside, np.float32)
    ya, xa, yb, xb = max(0, y), max(0, x), min(h, y + s), min(w, x + s)
    out[ya:yb, xa:xb] = a[ya - y:yb - y, xa - x:xb - x]
    return out


def draw(ids, window, box, groups=GROUPS):
    im = window.astype(np.float32) / 65535.
    mean = ndi.uniform_filter(im, SIZE)
    var = ndi.uniform_filter(im * im, SIZE) - mean * mean + SMOOTH
    (y0, x0, s), (h, w) = box, im.shape
    top, out = np.zeros_like(im), np.zeros(im.shape, np.uint16)

    def span(hit, o, n):                    # only the part of the slice that this group can reach
        i = np.flatnonzero(hit)
        return slice(max(0, int(o + (i[0] - .5) * s / 28) - 19), min(n, int(o + (i[-1] + 1.5) * s / 28) + 20))
    for j in np.unique(ids).tolist():
        m = ids == j
        q = (span(m.any(1), y0, h), span(m.any(0), x0, w))
        if q[0].start >= q[0].stop or q[1].start >= q[1].stop:
            continue
        x, i, a = enlarge(m, box, im.shape, 'bilinear', 0)[q], im[q], mean[q]
        p = ndi.uniform_filter(x, SIZE)
        c = (ndi.uniform_filter(i * x, SIZE) - a * p) / var[q]
        y = np.clip(ndi.uniform_filter(c, SIZE) * i + ndi.uniform_filter(p - c * a, SIZE), 0, 1)
        t = y > top[q]
        np.copyto(top[q], y, where=t)
        out[q][t] = j
    out[enlarge(np.arange(784).reshape(28, 28), box, im.shape, 'nearest', 784) == 784] = groups
    return out


if __name__ == '__main__':
    method, fold = sys.argv[1], int(sys.argv[2])
    src, dst = WORK / f'maps/{method}/fold{fold}', WORK / f'drawn/{method}/fold{fold}'
    dst.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[3:] or sorted(p.stem for p in src.glob('*.npz')):
        w, boxes = np.load(WORK / 'patients' / c / 'window.npy', mmap_mode='r'), read_json(WORK / 'patients' / c / 'info.json')['boxes']
        np.save(dst / f'{c}.npy', np.stack([draw(i, a, b) for i, a, b in zip(np.load(src / f'{c}.npz')['384'], w, boxes, strict=True)]))
        print('drawn', method, c, flush=True)
