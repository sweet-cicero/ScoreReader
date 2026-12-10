"""Pure-NumPy offline dense staff-strip ResNet-FPN detector (HandDetNet).

Scans each detected staff strip normalized to H=96 px (8.0 px/space, covering 4 spaces above line 0
to 4 spaces below line 4) with 3 channels (inverted grayscale ink, staff-line reference map, bare ink)
and predicts stride-2 (0.25-space resolution) center heatmaps for:
  - Ch 0: filled notehead
  - Ch 1: hollow stemmed (half) notehead
  - Ch 2: whole notehead
  - Ch 3: quarter rest (standard + handwritten Kazan zigzag)
  - Ch 4: eighth / 16th rest
  - Ch 5: half / whole block rest

Zero PyTorch at runtime; honors SCOREREADER_HEADNET=off and SCOREREADER_HANDDET=off cleanly.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

STRIP_H = 96         # default strip height (v2=96 -> 12.0 sp; v3=112 -> 14.0 sp covering +/-5.0 sp outside staff!)
PX_PER_SP = 8.0      # exact 8.0 px per staff space (stride-2 output = 4.0 px = 0.50 space = 1 diatonic step!)
NUM_CH = 6           # v2=6 [filled, hollow_half, whole, q_rest, e_rest, b_rest]; v3=9 (+ sharp, flat, natural)
CLASS_NAMES = ('filled', 'hollow_half', 'whole', 'q_rest', 'e_rest', 'b_rest', 'sharp', 'flat', 'natural')
WEIGHTS_PATH = Path(__file__).resolve().parent / 'handdet.npz'
XL_WEIGHTS_PATH = Path(__file__).resolve().parent / 'handdet_xl.npz'

_CACHE: dict[str, object] = {'key': None, 'weights': None}


def _load_one_npz(target: Path) -> dict[str, np.ndarray]:
    raw = np.load(target)
    d = {k: raw[k].astype(np.float32) for k in raw.files}
    for k, arr in list(d.items()):
        if arr.ndim == 4 and arr.shape[2] == 3 and arr.shape[3] == 3:
            d[f'{k}_2d'] = np.ascontiguousarray(arr.transpose(0, 2, 3, 1)).reshape(arr.shape[0], -1)
    return d


def load_weights(path: Path | None = None) -> dict[str, np.ndarray] | None:
    """Loads pure-NumPy HandDetNet weights lazily (single model or heatmap-averaged ensemble).

    Supports:
      - SCOREREADER_HEADNET=off or SCOREREADER_HANDDET=off -> None
      - SCOREREADER_HANDDET=a.npz,b.npz -> heatmap-averaged ensemble dict (with '_ensemble' list)
      - Default: handdet.npz (plus handdet_xl.npz automatically if present alongside it)
    """
    hn = os.environ.get('SCOREREADER_HEADNET', '').strip().lower()
    hd_raw = os.environ.get('SCOREREADER_HANDDET', '').strip()
    hd = hd_raw.lower()
    if hn in ('0', 'off', 'false', 'no') or hd in ('0', 'off', 'false', 'no'):
        return None
    if path is not None:
        targets = [Path(path)]
    elif hd_raw and hd not in ('1', 'on', 'true', 'yes'):
        targets = [Path(p.strip()) for p in hd_raw.split(',') if p.strip()]
    else:
        targets = [WEIGHTS_PATH]
        if XL_WEIGHTS_PATH.exists():
            targets.append(XL_WEIGHTS_PATH)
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
            primary['_ensemble'] = loaded  # type: ignore[assignment]
            _CACHE['weights'] = primary
    return _CACHE['weights']  # type: ignore[return-value]


def extract_staff_strip(layers: dict, staff_idx: int, in_ch: int = 3, strip_h: int = STRIP_H) -> tuple[np.ndarray, dict]:
    """Extracts a normalized (in_ch, strip_h, W_pad) uint8 strip for one staff + coordinate transform metadata.

    Coordinate mapping:
      x_strip = (x_page - x_orig) * scale
      y_strip = (y_page - y_orig) * scale  where y_orig = mid_y - (strip_h / (2 * PX_PER_SP)) * sp
    """
    staves = layers['staves']
    staff = staves[staff_idx]
    grey = layers.get('grey')
    bare = layers.get('bare')
    holes = layers.get('holes')
    if grey is None:
        ink_full = (layers['ink'].astype(np.uint8) * 255)
    else:
        ink_full = (255 - grey).astype(np.uint8)
    bare_full = (bare > 0).astype(np.uint8) * 255 if bare is not None else ink_full
    holes_full = (holes > 0).astype(np.uint8) * 255 if (in_ch >= 4 and holes is not None) else None
    h_img, w_img = ink_full.shape[:2]

    sp = float(staff.get('space') or layers['space'])
    if sp < 3.0:
        sp = float(layers['space'])
    scale = PX_PER_SP / sp
    x_orig = max(0.0, float(staff['x0']) - 1.5 * sp)
    x_end = min(float(w_img), float(staff['x1']) + 1.5 * sp)
    mid_y = float(staff['rows'][2])
    y_orig = mid_y - (float(strip_h) / (2.0 * PX_PER_SP)) * sp

    raw_w = max(32, int(round((x_end - x_orig) * scale)))
    w_pad = ((raw_w + 7) // 8) * 8
    w_pad = min(w_pad, 1152)  # safe upper cap

    mat = np.array([
        [scale, 0.0, -x_orig * scale],
        [0.0, scale, -y_orig * scale],
    ], dtype=np.float32)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    strip = np.zeros((in_ch, strip_h, w_pad), dtype=np.uint8)
    strip[0] = cv2.warpAffine(ink_full, mat, (w_pad, strip_h), flags=interp,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    strip[2] = cv2.warpAffine(bare_full, mat, (w_pad, strip_h), flags=interp,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if holes_full is not None:
        strip[3] = cv2.warpAffine(holes_full, mat, (w_pad, strip_h), flags=interp,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # Ch 1: exact 5 staff lines rendered cleanly at their exact normalized y-coordinates
    for r_y in staff['rows']:
        py = int(round((float(r_y) - y_orig) * scale))
        if 0 <= py < strip_h:
            strip[1, py, :min(raw_w, w_pad)] = 255

    meta = {
        'staff_idx': staff_idx,
        'x_orig': x_orig,
        'y_orig': y_orig,
        'scale': scale,
        'space': sp,
        'raw_w': raw_w,
        'w_pad': w_pad,
        'strip_h': strip_h,
    }
    return strip, meta


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray, w2d: np.ndarray | None = None) -> np.ndarray:
    c, h, wd = x.shape
    o = w.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode='constant')
    col = np.empty((3, 3, c, h, wd), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            col[dy, dx] = xp[:, dy:dy + h, dx:dx + wd]
    if w2d is None:
        w2d = np.ascontiguousarray(w.transpose(0, 2, 3, 1)).reshape(o, 9 * c)
    return (w2d @ col.reshape(9 * c, h * wd) + b[:, None]).reshape(o, h, wd)


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, h, wd = x.shape
    o = w.shape[0]
    return (w.reshape(o, c) @ x.reshape(c, h * wd) + b[:, None]).reshape(o, h, wd)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    c, h, wd = x.shape
    return x.reshape(c, h // 2, 2, wd // 2, 2).max(axis=(2, 4))


def _up2x(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


def _resblock(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    h = np.maximum(0.0, _conv3x3(x, weights[f'{prefix}_c1_w'], weights[f'{prefix}_c1_b'], weights.get(f'{prefix}_c1_w_2d')))
    h = _conv3x3(h, weights[f'{prefix}_c2_w'], weights[f'{prefix}_c2_b'], weights.get(f'{prefix}_c2_w_2d'))
    skip = _conv1x1(x, weights[f'{prefix}_sk_w'], weights[f'{prefix}_sk_b']) if f'{prefix}_sk_w' in weights else x
    return np.maximum(0.0, h + skip)


def forward_heatmaps(strip_u8: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Runs pure-NumPy HandDetNet on a (C, H, W_pad) uint8 strip. Returns (num_ch, H//2, W_pad//2) sigmoid heatmaps."""
    x = strip_u8.astype(np.float32) * (1.0 / 255.0)
    x = np.maximum(0.0, _conv3x3(x, weights['stem_w'], weights['stem_b'], weights.get('stem_w_2d')))
    e1 = _resblock(_maxpool2(x), weights, 'e1')                                # (64, H/2, W/2)
    e2 = _resblock(_maxpool2(e1), weights, 'e2')                               # (128, H/4, W/4)
    e3 = _resblock(_maxpool2(e2), weights, 'e3')                               # (224/256, H/8, W/8)
    e3 = _resblock(e3, weights, 'e4')                                          # (224/256, H/8, W/8)
    if 'e5_c1_w' in weights:
        e3 = _resblock(e3, weights, 'e5')

    p3 = _conv1x1(e3, weights['lat3_w'], weights['lat3_b'])
    p2 = _conv1x1(e2, weights['lat2_w'], weights['lat2_b']) + _up2x(p3)
    p2 = np.maximum(0.0, _conv3x3(p2, weights['fpn2_w'], weights['fpn2_b'], weights.get('fpn2_w_2d')))
    p1 = _conv1x1(e1, weights['lat1_w'], weights['lat1_b']) + _up2x(p2)
    p1 = np.maximum(0.0, _conv3x3(p1, weights['fpn1_w'], weights['fpn1_b'], weights.get('fpn1_w_2d')))
    logits = _conv1x1(p1, weights['head_w'], weights['head_b'])
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def decode_peaks(heatmaps: np.ndarray, meta: dict,
                 thresholds: tuple[float, ...] = (0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55)
                 ) -> list[dict]:
    """Extracts 3x3 NMS local maxima from (C, H/2, W/2) heatmaps mapped back to exact page coordinates."""
    n_ch, h2, w2 = heatmaps.shape
    scale = float(meta['scale'])
    x_orig = float(meta['x_orig'])
    y_orig = float(meta['y_orig'])
    max_x2 = min(w2 - 1, int(meta['raw_w'] // 2))
    out: list[dict] = []
    for ch in range(n_ch):
        hm = heatmaps[ch]
        thr = thresholds[ch] if ch < len(thresholds) else 0.55
        # 3x3 local max NMS via dilation
        mx = cv2.dilate(hm, np.ones((3, 3), np.uint8))
        ys, xs = np.where((hm >= thr) & (hm >= mx - 1e-6))
        for yi, xi in zip(ys, xs):
            yi, xi = int(yi), int(xi)
            if xi <= 0 or xi >= max_x2 or yi <= 0 or yi >= h2 - 1:
                continue
            p = float(hm[yi, xi])
            # Sub-pixel quadratic refinement
            dx = 0.0
            dy = 0.0
            if 0 < xi < w2 - 1:
                denom = hm[yi, xi - 1] - 2.0 * hm[yi, xi] + hm[yi, xi + 1]
                if abs(denom) > 1e-5:
                    dx = float(np.clip(0.5 * (hm[yi, xi - 1] - hm[yi, xi + 1]) / denom, -0.5, 0.5))
            if 0 < yi < h2 - 1:
                denom = hm[yi - 1, xi] - 2.0 * hm[yi, xi] + hm[yi + 1, xi]
                if abs(denom) > 1e-5:
                    dy = float(np.clip(0.5 * (hm[yi - 1, xi] - hm[yi + 1, xi]) / denom, -0.5, 0.5))
            # Stride-2 pixel center in strip coords: (2 * xi + 0.5 + 2*dx, 2 * yi + 0.5 + 2*dy)
            cx = x_orig + (2.0 * (xi + dx) + 0.5) / scale
            cy = y_orig + (2.0 * (yi + dy) + 0.5) / scale
            out.append({
                'staff': meta['staff_idx'],
                'kind': CLASS_NAMES[ch] if ch < len(CLASS_NAMES) else f'ch{ch}',
                'ch': ch,
                'cx': float(cx),
                'cy': float(cy),
                'prob': p,
            })
    out.sort(key=lambda d: d['prob'], reverse=True)
    return out


def detect_page(layers: dict, weights: dict[str, np.ndarray] | None = None,
                thresholds: tuple[float, ...] = (0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55)) -> list[dict]:
    """Runs HandDetNet (single model or heatmap-averaged ensemble) on every staff and returns peak detections."""
    w_net = weights if weights is not None else load_weights()
    if w_net is None or not layers.get('staves'):
        return []
    models = w_net['_ensemble'] if (isinstance(w_net, dict) and '_ensemble' in w_net) else [w_net]
    env_w = os.environ.get('SCOREREADER_HANDDET_WEIGHTS', '').strip()
    m_weights = [1.0] * len(models)
    if env_w:
        parts = [float(x) for x in env_w.split(',') if x.strip()]
        if len(parts) == len(models):
            m_weights = parts
    w_sum = max(1e-6, sum(m_weights))
    # Head-channel (0..2) max/mean blend prevents 1-pixel CenterNet peak dilution when ensembling
    # while NoteNet (41.1M) filters Stage-1 proposals; rests (3..5) & accidentals (6..8) use consensus mean.
    hb_raw = os.environ.get('SCOREREADER_HANDDET_HEAD_BLEND', '').strip()
    head_blend = float(hb_raw) if hb_raw else 0.0
    dets: list[dict] = []
    for st_i in range(len(layers['staves'])):
        strip_cache: dict[tuple[int, int], tuple[np.ndarray, dict]] = {}
        hm_acc: np.ndarray | None = None
        hm_max: np.ndarray | None = None
        meta_ref: dict | None = None
        for m_w, mw in zip(models, m_weights):
            in_ch = int(m_w['stem_w'].shape[1])
            strip_h = int(round(float(m_w['strip_h'][0]))) if 'strip_h' in m_w else STRIP_H
            skey = (in_ch, strip_h)
            if skey not in strip_cache:
                strip_cache[skey] = extract_staff_strip(layers, st_i, in_ch=in_ch, strip_h=strip_h)
            strip, meta = strip_cache[skey]
            hm_m = forward_heatmaps(strip, m_w)
            if hm_acc is None:
                hm_acc = hm_m * mw
                hm_max = hm_m.copy() if len(models) > 1 else None
                meta_ref = meta
            else:
                hm_acc += hm_m * mw
                if hm_max is not None:
                    np.maximum(hm_max, hm_m, out=hm_max)
        if hm_acc is not None and meta_ref is not None:
            hm_out = hm_acc / w_sum
            if hm_max is not None and head_blend > 0.0:
                n_hd = min(3, hm_out.shape[0])
                hm_out[:n_hd] = head_blend * hm_max[:n_hd] + (1.0 - head_blend) * hm_out[:n_hd]
            dets.extend(decode_peaks(hm_out, meta_ref, thresholds=thresholds))
    return dets
