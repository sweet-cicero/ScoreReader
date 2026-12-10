"""Pure-NumPy offline pairwise tie classifier (TieNet).

Evaluates a 4-channel (48 x 96) normalized pair crop spanning two consecutive same-pitch
noteheads (one, two) on the same staff:
  Ch 0: inverted grayscale ink (255 - grey)
  Ch 1: bare non-staff-line ink (layers['bare'] * 255)
  Ch 2: thin-stroke ink (morphologically stripped of thick blobs > 0.45*sp)
  Ch 3: geometric reference (staff lines + exact boxes/stems of `one` & `two` + span bar)
and predicts binary tie probability [no_tie, tied].

Zero PyTorch at runtime; honors SCOREREADER_HEADNET=off and SCOREREADER_TIENET=off cleanly.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

PATCH_H = 64    # 9.0 staff spaces vertically (+/- 4.5 sp at ~7.1 px/sp, covering stem-tip ties)
PATCH_W = 96    # normalized horizontal span from (one.cx - 1.4*sp) to (two.cx + 1.4*sp)
V_HALF_SP = 4.5
H_PAD_SP = 1.4
WEIGHTS_PATH = Path(__file__).resolve().parent / 'tienet.npz'
AUX_WEIGHTS_PATH = Path(__file__).resolve().parent / 'tienet_v4.npz'

_CACHE: dict[str, object] = {'key': None, 'weights': None}


def _load_one_npz(target: Path) -> dict[str, np.ndarray]:
    raw = np.load(target)
    d = {k: raw[k].astype(np.float32) for k in raw.files}
    for k, arr in list(d.items()):
        if arr.ndim == 4 and arr.shape[2] == 3 and arr.shape[3] == 3:
            d[f'{k}_2d'] = np.ascontiguousarray(arr.transpose(0, 2, 3, 1)).reshape(arr.shape[0], -1)
    return d


def load_weights(path: Path | None = None) -> dict[str, np.ndarray] | list[dict[str, np.ndarray]] | None:
    """Loads pure-NumPy TieNet weights lazily (single model or comma-separated logit ensemble)."""
    hn = os.environ.get('SCOREREADER_HEADNET', '').strip().lower()
    tn_raw = os.environ.get('SCOREREADER_TIENET', '').strip()
    tn = tn_raw.lower()
    if hn in ('0', 'off', 'false', 'no') or tn in ('0', 'off', 'false', 'no'):
        return None
    if path is not None:
        targets = [Path(path)]
    elif tn_raw and tn not in ('1', 'on', 'true', 'yes'):
        targets = [Path(p.strip()) for p in tn_raw.split(',') if p.strip()]
    else:
        targets = [WEIGHTS_PATH]
        if AUX_WEIGHTS_PATH.exists():
            targets.append(AUX_WEIGHTS_PATH)
    key = '|'.join(str(t) for t in targets)
    if _CACHE['key'] != key:
        loaded = [_load_one_npz(t) for t in targets if t.exists()]
        _CACHE['key'] = key
        if not loaded:
            _CACHE['weights'] = None
        elif len(loaded) == 1:
            _CACHE['weights'] = loaded[0]
        else:
            primary = dict(loaded[0])
            primary['_ensemble'] = loaded
            _CACHE['weights'] = primary
    return _CACHE['weights']  # type: ignore[return-value]


def _make_thin_u8(bare: np.ndarray, space: float) -> np.ndarray:
    """Computes thin-stroke mask (0/255 uint8) stripping tall vertical blobs."""
    height = max(3, int(round(0.45 * space)) + 2)
    kernel = np.ones((height, 1), np.uint8)
    b_u8 = (bare > 0).astype(np.uint8)
    worn = cv2.erode(b_u8, kernel, anchor=(0, height // 2))
    tall = cv2.dilate(worn, kernel, anchor=(0, height - 1 - height // 2))
    return ((b_u8 & (1 - tall)) * 255).astype(np.uint8)


def extract_pair_patches(
    layers: dict,
    pairs: list[tuple[dict, dict]],
    thin: np.ndarray | None = None,
) -> np.ndarray:
    """Extracts (N, 4, 48, 96) uint8 patches for candidate same-pitch pairs (one, two)."""
    n = len(pairs)
    if n == 0:
        return np.zeros((0, 4, PATCH_H, PATCH_W), dtype=np.uint8)
    grey = layers.get('grey')
    bare = layers.get('bare')
    global_sp = float(layers['space'])
    ink_full = (layers['ink'].astype(np.uint8) * 255) if grey is None else (255 - grey).astype(np.uint8)
    bare_full = (bare > 0).astype(np.uint8) * 255 if bare is not None else ink_full
    if thin is not None:
        thin_full = (thin > 0).astype(np.uint8) * 255
    else:
        thin_full = _make_thin_u8(bare if bare is not None else layers['ink'], global_sp)

    staves = layers['staves']
    pad = max(64, int(round(4.5 * global_sp)))
    ink_pad = cv2.copyMakeBorder(ink_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    bare_pad = cv2.copyMakeBorder(bare_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    thin_pad = cv2.copyMakeBorder(thin_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    out = np.zeros((n, 4, PATCH_H, PATCH_W), dtype=np.uint8)
    for i, (one, two) in enumerate(pairs):
        st_i = int(one['staff'])
        staff = staves[st_i] if 0 <= st_i < len(staves) else None
        sp = float(staff['space']) if (staff is not None and staff.get('space')) else global_sp
        if sp < 3.0:
            sp = global_sp

        x_lo = float(one['cx']) - H_PAD_SP * sp
        x_hi = float(two['cx']) + H_PAD_SP * sp
        if x_hi <= x_lo + 2.0:
            x_hi = x_lo + 4.0 * sp
        ym = 0.5 * (float(one['cy']) + float(two['cy']))
        y_lo = ym - V_HALF_SP * sp
        y_hi = ym + V_HALF_SP * sp

        sx = float(PATCH_W) / (x_hi - x_lo)
        sy = float(PATCH_H) / (y_hi - y_lo)
        mat = np.array([
            [sx, 0.0, -(x_lo + pad) * sx],
            [0.0, sy, -(y_lo + pad) * sy],
        ], dtype=np.float32)
        interp = cv2.INTER_AREA if min(sx, sy) < 1.0 else cv2.INTER_LINEAR
        out[i, 0] = cv2.warpAffine(ink_pad, mat, (PATCH_W, PATCH_H), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[i, 1] = cv2.warpAffine(bare_pad, mat, (PATCH_W, PATCH_H), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[i, 2] = cv2.warpAffine(thin_pad, mat, (PATCH_W, PATCH_H), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # Ch 3: staff lines (140), stem hints (190), exact head boxes (255), span bar on row 0 (220)
        ch3 = out[i, 3]
        if staff is not None:
            for r_y in staff['rows']:
                py = int(round((float(r_y) - y_lo) * sy))
                if 0 <= py < PATCH_H:
                    ch3[py, :] = 140
        for hd in (one, two):
            hx0 = max(0, min(PATCH_W - 1, int(round((float(hd['x0']) - x_lo) * sx))))
            hx1 = max(hx0 + 1, min(PATCH_W, int(round((float(hd['x1']) - x_lo) * sx)) + 1))
            hy0 = max(0, min(PATCH_H - 1, int(round((float(hd['y0']) - y_lo) * sy))))
            hy1 = max(hy0 + 1, min(PATCH_H, int(round((float(hd['y1']) - y_lo) * sy)) + 1))
            hcx = max(0, min(PATCH_W - 1, int(round((float(hd['cx']) - x_lo) * sx))))
            hcy = max(0, min(PATCH_H - 1, int(round((float(hd['cy']) - y_lo) * sy))))
            for stem in (hd.get('stems') or ()):
                d_s = stem.get('direction')
                if d_s == 'up':
                    ch3[max(1, hcy - 14):hcy, max(0, hcx - 1):min(PATCH_W, hcx + 2)] = np.maximum(
                        ch3[max(1, hcy - 14):hcy, max(0, hcx - 1):min(PATCH_W, hcx + 2)], 190
                    )
                elif d_s == 'down':
                    ch3[hcy:min(PATCH_H, hcy + 14), max(0, hcx - 1):min(PATCH_W, hcx + 2)] = np.maximum(
                        ch3[hcy:min(PATCH_H, hcy + 14), max(0, hcx - 1):min(PATCH_W, hcx + 2)], 190
                    )
            ch3[hy0:hy1, hx0:hx1] = 255
        # Encode physical gap width in staff spaces along top row (row 0)
        span_sp = max(0.0, (float(two['cx']) - float(one['cx'])) / sp)
        bar_w = max(1, min(PATCH_W, int(round((span_sp / 24.0) * PATCH_W))))
        ch3[0, :bar_w] = 220
    return out


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray, w2d: np.ndarray | None = None) -> np.ndarray:
    c, n, h, wd = x.shape
    o = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='constant')
    col = np.empty((3, 3, c, n, h, wd), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            col[dy, dx] = xp[:, :, dy:dy + h, dx:dx + wd]
    if w2d is None:
        w2d = np.ascontiguousarray(w.transpose(0, 2, 3, 1)).reshape(o, 9 * c)
    return (w2d @ col.reshape(9 * c, n * h * wd) + b[:, None]).reshape(o, n, h, wd)


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, n, h, wd = x.shape
    o = w.shape[0]
    return (w.reshape(o, c) @ x.reshape(c, n * h * wd) + b[:, None]).reshape(o, n, h, wd)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    c, n, h, wd = x.shape
    h2, w2 = (h // 2) * 2, (wd // 2) * 2
    return x[:, :, :h2, :w2].reshape(c, n, h2 // 2, 2, w2 // 2, 2).max(axis=(3, 5))


def _resblock(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    h = np.maximum(0.0, _conv3x3(x, weights[f'{prefix}_c1_w'], weights[f'{prefix}_c1_b'], weights.get(f'{prefix}_c1_w_2d')))
    h = _conv3x3(h, weights[f'{prefix}_c2_w'], weights[f'{prefix}_c2_b'], weights.get(f'{prefix}_c2_w_2d'))
    if f'{prefix}_sk_w' in weights:
        skip = _conv1x1(x, weights[f'{prefix}_sk_w'], weights[f'{prefix}_sk_b'])
    else:
        skip = x
    return np.maximum(0.0, h + skip)


def forward_logits(patches_u8: np.ndarray, weights: dict[str, np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Runs pure-NumPy TieNet on (N, 4, 48, 96) uint8 patches. Returns (N, 2) logits [no_tie, tied]."""
    n = patches_u8.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    chunks = []
    for s0 in range(0, n, batch_size):
        x = np.ascontiguousarray(patches_u8[s0:s0 + batch_size].transpose(1, 0, 2, 3), dtype=np.float32) * (1.0 / 255.0)
        x = np.maximum(0.0, _conv3x3(x, weights['stem_w'], weights['stem_b'], weights.get('stem_w_2d')))
        x = _maxpool2(x)               # 24x48
        x = _resblock(x, weights, 'r1')
        x = _maxpool2(x)               # 12x24
        x = _resblock(x, weights, 'r2')
        x = _maxpool2(x)               # 6x12
        x = _resblock(x, weights, 'r3')
        x = _maxpool2(x)               # 3x6
        x = _resblock(x, weights, 'r4')
        if 'r5_c1_w' in weights:
            x = _resblock(x, weights, 'r5')
        feat = np.concatenate((x.mean(axis=(2, 3)).T, x.max(axis=(2, 3)).T), axis=1)
        feat = np.maximum(0.0, feat @ weights['fc_w'].T + weights['fc_b'])
        chunks.append(feat @ weights['h_tie_w'].T + weights['h_tie_b'])
    return np.concatenate(chunks, axis=0)


def predict(
    layers: dict,
    pairs: list[tuple[dict, dict]],
    thin: np.ndarray | None = None,
    weights: dict[str, np.ndarray] | list[dict[str, np.ndarray]] | None = None,
) -> np.ndarray | None:
    """Returns (N,) float32 tie probabilities P(tied) for each pair, or None if disabled."""
    w_net = weights if weights is not None else load_weights()
    if w_net is None or not pairs:
        return None
    if isinstance(w_net, list):
        models = w_net
    elif isinstance(w_net, dict) and '_ensemble' in w_net:
        models = w_net['_ensemble']  # type: ignore[assignment]
    else:
        models = [w_net]
    patches = extract_pair_patches(layers, pairs, thin=thin)
    logits = sum(forward_logits(patches, m_w) for m_w in models) / float(len(models))
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    probs = e / e.sum(axis=1, keepdims=True)
    return probs[:, 1].astype(np.float32)
