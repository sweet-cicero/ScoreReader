"""Pure-NumPy / OpenCV-DNN offline pairwise tie classifier (TieNet).

Evaluates a 4-channel (64 x 96) normalized pair crop spanning two consecutive same-pitch
noteheads (one, two) on the same staff:
  Ch 0: inverted grayscale ink (255 - grey)
  Ch 1: bare non-staff-line ink (layers['bare'] * 255)
  Ch 2: thin-stroke ink (morphologically stripped of thick blobs > 0.45*sp)
  Ch 3: geometric reference (staff lines + exact boxes/stems of `one` & `two` + span bar)
and predicts binary tie probability [no_tie, tied].

Zero PyTorch / ONNX Runtime at runtime; honors SCOREREADER_HEADNET=off, SCOREREADER_TIENET=off,
and SCOREREADER_THREADS cleanly.
"""
from __future__ import annotations

import concurrent.futures
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from .notenet import _OnnxGraph, _fast_matmul, _get_dnn_net, _nn_threads, _use_cv2_dnn

PATCH_H = 64    # 9.0 staff spaces vertically (+/- 4.5 sp at ~7.1 px/sp, covering stem-tip ties)
PATCH_W = 96    # normalized horizontal span from (one.cx - 1.4*sp) to (two.cx + 1.4*sp)
V_HALF_SP = 4.5
H_PAD_SP = 1.4
WEIGHTS_PATH = Path(__file__).resolve().parent / 'tienet.npz'
AUX_WEIGHTS_PATH = Path(__file__).resolve().parent / 'tienet_v4.npz'

_CACHE: dict[str, object] = {'key': None, 'weights': None}
_CACHE_LOCK = threading.Lock()


def _build_tienet_onnx(w: dict[str, np.ndarray]) -> bytes:
    g = _OnnxGraph()
    in_ch = int(w['stem_w'].shape[1])
    cur = g.conv('input', 'stem_w', 'stem_b', 'stem_c', w['stem_w'], w['stem_b'], (1, 1))
    cur = g.relu(cur, 'stem_r')
    cur = g.maxpool(cur, 'p0', 2, 2)
    cur = g.resblock(cur, w, 'r1')
    cur = g.maxpool(cur, 'p1', 2, 2)
    cur = g.resblock(cur, w, 'r2')
    cur = g.maxpool(cur, 'p2', 2, 2)
    cur = g.resblock(cur, w, 'r3')
    cur = g.maxpool(cur, 'p3', 2, 2)
    cur = g.resblock(cur, w, 'r4')
    if 'r5_c1_w' in w:
        cur = g.resblock(cur, w, 'r5')
    c_last = int(w['fc_w'].shape[1]) // 2
    return g.build('input', (1, in_ch, PATCH_H, PATCH_W), cur, (1, c_last, PATCH_H // 16, PATCH_W // 16))


def _load_one_npz(target: Path) -> dict[str, np.ndarray]:
    use_dnn = _use_cv2_dnn()
    with np.load(target) as raw:
        d: dict[str, np.ndarray] = {}
        for k in raw.files:
            arr = raw[k]
            if use_dnn and arr.ndim == 4 and arr.dtype == np.float16:
                d[k] = arr
            else:
                d[k] = arr.astype(np.float32)
    net = _get_dnn_net('tienet', d, 'stem_w', _build_tienet_onnx) if use_dnn else None
    if net is None:
        for k, arr in list(d.items()):
            if arr.dtype != np.float32:
                d[k] = arr.astype(np.float32)
            if arr.ndim == 4 and arr.shape[2] == 3 and arr.shape[3] == 3:
                af = d[k]
                d[f'{k}_2d'] = np.ascontiguousarray(af.transpose(0, 2, 3, 1)).reshape(af.shape[0], -1)
    return d


def load_weights(path: Path | None = None) -> dict[str, np.ndarray] | list[dict[str, np.ndarray]] | None:
    """Loads TieNet weights lazily (single model or comma-separated logit ensemble)."""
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
    key = '|'.join(str(t) for t in targets) + f'|dnn={int(_use_cv2_dnn())}'
    with _CACHE_LOCK:
        if _CACHE['key'] != key:
            existing = [t for t in targets if t.exists()]
            if len(existing) > 1 and _nn_threads() > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(existing), _nn_threads())) as pool:
                    loaded = list(pool.map(_load_one_npz, existing))
            else:
                loaded = [_load_one_npz(t) for t in existing]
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
    """Extracts (N, 4, 64, 96) uint8 patches for candidate same-pitch pairs (one, two)."""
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
        wf = w.astype(np.float32, copy=False)
        w2d = np.ascontiguousarray(wf.transpose(0, 2, 3, 1)).reshape(o, 9 * c)
    bf = b.astype(np.float32, copy=False)
    out = w2d @ col.reshape(9 * c, n * h * wd)
    out += bf[:, None]
    return out.reshape(o, n, h, wd)


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, n, h, wd = x.shape
    o = w.shape[0]
    wf = w.astype(np.float32, copy=False)
    bf = b.astype(np.float32, copy=False)
    out = wf.reshape(o, c) @ x.reshape(c, n * h * wd)
    out += bf[:, None]
    return out.reshape(o, n, h, wd)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    c, n, h, wd = x.shape
    h2, w2 = (h // 2) * 2, (wd // 2) * 2
    return x[:, :, :h2, :w2].reshape(c, n, h2 // 2, 2, w2 // 2, 2).max(axis=(3, 5))


def _resblock(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    h = _conv3x3(x, weights[f'{prefix}_c1_w'], weights[f'{prefix}_c1_b'], weights.get(f'{prefix}_c1_w_2d'))
    np.maximum(h, 0.0, out=h)
    h = _conv3x3(h, weights[f'{prefix}_c2_w'], weights[f'{prefix}_c2_b'], weights.get(f'{prefix}_c2_w_2d'))
    if f'{prefix}_sk_w' in weights:
        skip = _conv1x1(x, weights[f'{prefix}_sk_w'], weights[f'{prefix}_sk_b'])
    else:
        skip = x
    h += skip
    np.maximum(h, 0.0, out=h)
    return h


def _forward_logits_numpy_chunk(chunk_u8: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    x = np.ascontiguousarray(chunk_u8.transpose(1, 0, 2, 3), dtype=np.float32)
    x *= np.float32(1.0 / 255.0)
    x = _conv3x3(x, weights['stem_w'], weights['stem_b'], weights.get('stem_w_2d'))
    np.maximum(x, 0.0, out=x)
    x = _maxpool2(x)
    x = _resblock(x, weights, 'r1')
    x = _maxpool2(x)
    x = _resblock(x, weights, 'r2')
    x = _maxpool2(x)
    x = _resblock(x, weights, 'r3')
    x = _maxpool2(x)
    x = _resblock(x, weights, 'r4')
    if 'r5_c1_w' in weights:
        x = _resblock(x, weights, 'r5')
    feat = np.concatenate((x.mean(axis=(2, 3)).T, x.max(axis=(2, 3)).T), axis=1)
    fc_w = weights['fc_w'].astype(np.float32, copy=False)
    fc_b = weights['fc_b'].astype(np.float32, copy=False)
    feat = feat @ fc_w.T + fc_b
    np.maximum(feat, 0.0, out=feat)
    return feat @ weights['h_tie_w'].astype(np.float32, copy=False).T + weights['h_tie_b'].astype(np.float32, copy=False)


def forward_logits(patches_u8: np.ndarray, weights: dict[str, np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Runs TieNet on (N, 4, 64, 96) uint8 patches. Returns (N, 2) logits [no_tie, tied]."""
    n = patches_u8.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)

    dnn = _get_dnn_net('tienet', weights, 'stem_w', _build_tienet_onnx)
    if dnn is not None:
        chunks = []
        fc_wt = np.ascontiguousarray(weights['fc_w'].astype(np.float32, copy=False).T)
        fc_b = weights['fc_b'].astype(np.float32, copy=False)
        ht_wt = np.ascontiguousarray(weights['h_tie_w'].astype(np.float32, copy=False).T)
        ht_b = weights['h_tie_b'].astype(np.float32, copy=False)
        scale = np.float32(1.0 / 255.0)
        for s0 in range(0, n, batch_size):
            blob = patches_u8[s0:s0 + batch_size].astype(np.float32)
            blob *= scale
            x = dnn.run(blob)
            feat = np.concatenate((x.mean(axis=(2, 3)), x.max(axis=(2, 3))), axis=1)
            feat = _fast_matmul(feat, fc_wt)
            feat += fc_b
            np.maximum(feat, 0.0, out=feat)
            chunks.append(_fast_matmul(feat, ht_wt) + ht_b)
        return np.concatenate(chunks, axis=0)

    n_thr = _nn_threads()
    mb = min(batch_size, 16) if n_thr > 1 else batch_size
    slices = [patches_u8[s0:s0 + mb] for s0 in range(0, n, mb)]
    if n_thr > 1 and len(slices) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_thr, len(slices))) as pool:
            chunks = list(pool.map(lambda c: _forward_logits_numpy_chunk(c, weights), slices))
    else:
        chunks = [_forward_logits_numpy_chunk(c, weights) for c in slices]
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
