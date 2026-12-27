"""STEP 1. Prepare CT scans for the method. No labels are read.

What it does:  takes every third slice, runs the frozen BiomedCLIP image encoder and measures brightness, edges and positions.
Goes in:       CT scans (image_folder/NAME.nii.gz) and the BiomedCLIP files (biomedclip_folder), both from the config file.
Comes out:     work_folder/patients/NAME/ with tokens, positions, brightness and the windowed slices.
Run:           python prepare_patient.py NAME [NAME ...]      or      python prepare_patient.py all
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared'))
from project import CONFIG, F, WORK, np, patients, save_json, torch, unit
import nibabel as nib
from scipy import ndimage as ndi
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
LOW, HIGH = -150., 250.      # brightness window in HU


def body_box(im):
    """Square around the body, 10% larger than its longer side: top, left, side."""
    lab, n = ndi.label(im > .05, structure=np.ones((3, 3), int))
    if not n:
        return [0, 0, max(im.shape)]
    count = np.bincount(lab.ravel())
    count[0] = 0
    yy, xx = np.where(ndi.binary_fill_holes(lab == count.argmax()))
    side = int(np.ceil(max(yy.max() - yy.min() + 1, xx.max() - xx.min() + 1) * 1.1))
    return [int(np.floor((yy.min() + yy.max() + 1 - side) / 2)), int(np.floor((xx.min() + xx.max() + 1 - side) / 2)), side]


def crop(im, box):
    y, x, s = box
    h, w = im.shape
    out = np.zeros((s, s), np.float32)
    ya, xa, yb, xb = max(0, y), max(0, x), min(h, y + s), min(w, x + s)
    out[ya - y:yb - y, xa - x:xb - x] = im[ya:yb, xa:xb]
    return out


def body_mask(hu):
    yy, xx = np.ogrid[-5:6, -5:6]
    lab, n = ndi.label(ndi.binary_opening(hu > -500, structure=xx**2 + yy**2 <= 25), structure=np.ones((3, 3), int))
    if not n:
        raise ValueError('no body found in a slice')
    count = np.bincount(lab.ravel())
    count[0] = 0
    return ndi.binary_fill_holes(lab == count.argmax())


def measure_patches(hu, box):
    """Per patch: in body, x, y, mean HU, body pixels; the patch centre in pixels; and x, y also outside the body."""
    body, (y0, x0, side) = body_mask(hu), box
    ys, xs = np.where(body)
    gy, gx = np.mgrid[:28, :28]
    cy, cx = y0 + (gy.ravel() + .5) * side / 28 - .5, x0 + (gx.ravel() + .5) * side / 28 - .5
    ix, iy = np.floor(cx + .5).astype(int), np.floor(cy + .5).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < 512) & (iy < 512)
    ok[ok] = body[iy[ok], ix[ok]]
    g = np.zeros((784, 5), np.float32)
    for t in np.flatnonzero(ok):
        r, c = divmod(int(t), 28)
        ya, yb = max(0, int(np.ceil(y0 + r * side / 28 - .5))), min(512, int(np.ceil(y0 + (r + 1) * side / 28 - .5)))
        xa, xb = max(0, int(np.ceil(x0 + c * side / 28 - .5))), min(512, int(np.ceil(x0 + (c + 1) * side / 28 - .5)))
        v = hu[ya:yb, xa:xb][body[ya:yb, xa:xb]]
        g[t] = [1, (cx[t] - xs.min()) / max(1, xs.max() - xs.min()), (cy[t] - ys.min()) / max(1, ys.max() - ys.min()), v.mean(), len(v)]
    xy = np.stack(((x0 + (gx + .5) * side / 28 - .5 - xs.min()) / max(1, xs.max() - xs.min()), (y0 + (gy + .5) * side / 28 - .5 - ys.min()) / max(1, ys.max() - ys.min())), -1).astype('f4')
    return g, np.stack([cx, cy], 1).astype(np.float32), xy


def load_encoder():
    """The image part of BiomedCLIP, frozen, from local files."""
    from open_clip import create_model_and_transforms
    from open_clip.factory import _MODEL_CONFIGS
    from timm.layers import Format
    d = Path(CONFIG['biomedclip_folder']).expanduser()
    c = json.loads((d / 'open_clip_config.json').read_text())
    _MODEL_CONFIGS['biomedclip_local'] = c['model_cfg']
    m = create_model_and_transforms('biomedclip_local', pretrained=str(d / 'open_clip_pytorch_model.bin'), **{f'image_{k}': v for k, v in c['preprocess_cfg'].items()})[0].visual.trunk
    m.dynamic_img_size, m.patch_embed.strict_img_size, m.patch_embed.flatten, m.patch_embed.output_fmt = True, False, False, Format.NHWC
    return m.cpu().eval().requires_grad_(False)


@torch.inference_mode()
def encode(net, window, box):
    t = torch.from_numpy(np.array(crop(window, box), np.float32)).unsqueeze(0).repeat(3, 1, 1)
    t = TF.normalize(TF.resize(t, [448, 448], interpolation=InterpolationMode.BILINEAR, antialias=True), MEAN, STD)
    f = net.get_intermediate_layers(t[None], n=1, norm=True)[0]                # last block, after the final LayerNorm
    return F.normalize(f.reshape(1, 28, 28, 768).permute(0, 3, 1, 2), dim=1)[0].permute(1, 2, 0).contiguous().numpy().reshape(784, 768).astype(np.float16)


def upright(im):
    """Reorder the axes to (head-foot, front-back, side) without resampling: slices go up, rows to the back, columns to the patient's left."""
    R = im.affine[:3, :3]
    axes = [int(np.abs(R[j]).argmax()) for j in (2, 1, 0)]
    a = im.get_fdata(dtype=np.float32).transpose(axes)
    for j, (row, want) in enumerate(((2, 1), (1, -1), (0, -1))):
        if np.sign(R[row, axes[j]]) != want:
            a = np.flip(a, j)
    return np.ascontiguousarray(a), np.linalg.norm(R, axis=0)[axes]


def body_profile(slices):
    """Five shares per slice, used to estimate the height in the body."""
    o = []
    for a in slices:
        a = np.asarray(a[::4, ::4], np.float32) / 65535.
        lab, n = ndi.label(a > .05)
        if not n:
            o.append([0] * 5)
            continue
        m = ndi.binary_fill_holes(lab == np.bincount(lab.ravel())[1:].argmax() + 1)
        ys, xs, v = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)), a[m]
        o.append([(v < .05).mean(), (v > .97).mean(), ((v > .35) & (v < .75)).mean(), (v < .3).mean(), (np.ptp(ys) + 1) / (np.ptp(xs) + 1)])
    return ndi.gaussian_filter1d(np.array(o, np.float64), 1, axis=0)


def quarter_tokens(tokens, geometry, positions):
    """Mean frozen token in four quarters of the body, per slice; used to find similar slices of other patients."""
    xy = positions.reshape(len(tokens), 784, 2)
    quarter, D = (xy[..., 0] >= .5) * 2 + (xy[..., 1] >= .5), np.zeros((len(tokens), 4, 768), np.float32)
    for z in range(len(tokens)):
        u = unit(tokens[z]).numpy()
        for h in range(4):
            m = (geometry[z, :, 0] > 0) & (quarter[z] == h)
            if m.any():
                v = u[m].mean(0)
                D[z, h] = v / np.linalg.norm(v)
    return D


def prepare(name, net):
    im = nib.load(Path(CONFIG['image_folder']).expanduser() / f'{name}.nii.gz')
    volume, spacing = upright(im)
    if volume.shape[1:] != (512, 512):
        raise ValueError('only 512 x 512 scans were used in this project')
    zs, o = list(range(0, len(volume), 3)), {k: [] for k in ('tokens', 'geometry', 'centres_xy', 'positions', 'window', 'brightness', 'brightness_grid', 'edges')}
    boxes = []
    for z in zs:
        hu = volume[z]
        w = np.rint(np.clip((hu - LOW) / (HIGH - LOW), 0, 1).astype(np.float32) * 65535).astype(np.uint16)
        im01 = w.astype(np.float32) / 65535.
        box = body_box(im01)
        g, centres, xy = measure_patches(hu, box)
        a = F.interpolate(torch.from_numpy(crop(im01, box))[None, None], size=(448, 448), mode='bilinear', antialias=True, align_corners=False)[0, 0].numpy()
        q = a.reshape(28, 16, 28, 16).transpose(0, 2, 1, 3).reshape(784, 256)
        boxes.append(box)
        for k, v in dict(tokens=encode(net, im01, box), geometry=g, centres_xy=centres, positions=xy, window=w,
                         brightness=np.stack((q.mean(1), q.std(1), *np.percentile(q, (10, 90), axis=1)), 1).astype(np.float32),
                         brightness_grid=a.reshape(28, 4, 4, 28, 4, 4).mean((2, 5)).transpose(0, 2, 1, 3).reshape(784, 16).astype(np.float16),
                         edges=ndi.gaussian_gradient_magnitude(a, 2).astype(np.float16)).items():
            o[k].append(v)
    o = {k: np.stack(v) for k, v in o.items()}
    o['body_profile'], o['quarter_tokens'] = body_profile(o['window']), quarter_tokens(o['tokens'], o['geometry'], o['positions'])
    d = WORK / 'patients' / name
    d.mkdir(parents=True, exist_ok=True)
    for k, v in o.items():
        np.save(d / f'{k}.npy', v)
    save_json(d / 'info.json', dict(slices=zs, boxes=boxes, spacing_zyx=[float(x) for x in spacing]))
    print('prepared', name, len(zs), 'slices', flush=True)


if __name__ == '__main__':
    net = load_encoder()
    for c in list(patients()) if sys.argv[1] == 'all' else sys.argv[1:]:
        prepare(c, net)
