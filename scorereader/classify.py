"""Local offline neural symbol classifier (SymNet) running in pure NumPy + OpenCV.

Zero cloud models, zero internet dependency, zero PyTorch runtime dependency.
Loads compact folded-BatchNorm weights from `symnet.npz` (trained offline on synthetic
multi-font music engravings plus Clean Dev crops only, never holdout pages).

Classes (19):
  0: head_filled   1: head_hollow   2: head_whole    3: head_breve
  4: rest_whole    5: rest_half     6: rest_quarter  7: rest_eighth   8: rest_16th
  9: acc_sharp    10: acc_flat     11: acc_natural
 12: clef_G       13: clef_F       14: clef_C
 15: dot          16: dynamic      17: fermata      18: noise
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import setting
from .notenet import _OnnxGraph, _fast_matmul, _get_dnn_net, _use_cv2_dnn

PATCH_SIZE = 32
PATCH_SPACES = 3.5

CLASSES = (
    'head_filled', 'head_hollow', 'head_whole', 'head_breve',
    'rest_whole', 'rest_half', 'rest_quarter', 'rest_eighth', 'rest_16th',
    'acc_sharp', 'acc_flat', 'acc_natural',
    'clef_G', 'clef_F', 'clef_C',
    'dot', 'dynamic', 'fermata', 'noise',
)
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

HEAD_IDS = (0, 1, 2, 3)
REST_IDS = (4, 5, 6, 7, 8)
ACC_IDS = (9, 10, 11)
NON_HEAD_IDS = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)

ACC_CLASSES = ('none', 'sharp', 'flat', 'natural')

WEIGHTS = str(Path(__file__).resolve().parent / 'symnet.npz')
HAND_WEIGHTS = str(Path(__file__).resolve().parent / 'symnet_hand.npz')
STEM_WEIGHTS = str(Path(__file__).resolve().parent / 'stemnet.npz')
TIME_WEIGHTS = str(Path(__file__).resolve().parent / 'timenet.npz')
ACC_WEIGHTS = str(Path(__file__).resolve().parent / 'accnet.npz')
OFF = ('off', 'none', 'no', '0', 'false', 'disabled', '')
_CACHE: dict[str, dict] = {}
_CACHE_LOCK = threading.Lock()


def _build_small_onnx(w: dict) -> bytes:
    g = _OnnxGraph()
    in_ch = int(w['c1w'].shape[1])
    sz = 24 if in_ch == 1 else PATCH_SIZE
    cur = g.maxpool(g.relu(g.conv('input', 'c1w', 'c1b', 'c1', w['c1w'], w['c1b'], (1, 1)), 'r1'), 'p1', 2, 2)
    cur = g.maxpool(g.relu(g.conv(cur, 'c2w', 'c2b', 'c2', w['c2w'], w['c2b'], (1, 1)), 'r2'), 'p2', 2, 2)
    if 'c4w' in w:
        cur = g.maxpool(g.relu(g.conv(cur, 'c3w', 'c3b', 'c3', w['c3w'], w['c3b'], (1, 1)), 'r3'), 'p3', 2, 2)
        cur = g.relu(g.conv(cur, 'c4w', 'c4b', 'c4', w['c4w'], w['c4b'], (1, 1)), 'r4')
        out_ch = int(w['c4w'].shape[0])
        out_sz = sz // 8
        if 'c5w' in w:
            if 'res5' in w and int(w['c5w'].shape[0]) == out_ch:
                h5 = g.conv(cur, 'c5w', 'c5b', 'c5', w['c5w'], w['c5b'], (1, 1))
                cur = g.relu(g.add(cur, h5, 'a5'), 'r5')
            else:
                cur = g.relu(g.conv(cur, 'c5w', 'c5b', 'c5', w['c5w'], w['c5b'], (1, 1)), 'r5')
                out_ch = int(w['c5w'].shape[0])
    else:
        cur = g.relu(g.conv(cur, 'c3w', 'c3b', 'c3', w['c3w'], w['c3b'], (1, 1)), 'r3')
        out_ch = int(w['c3w'].shape[0])
        out_sz = sz // 4
    return g.build('input', (1, in_ch, sz, sz), cur, (1, out_ch, out_sz, out_sz))


def _build_stem_v2_onnx(w: dict) -> bytes:
    g = _OnnxGraph()
    in_ch = int(w['stem_w'].shape[1])
    ph = int(round(float(w['patch_h'][0]))) if 'patch_h' in w else 48
    pw = int(round(float(w['patch_w'][0]))) if 'patch_w' in w else 64
    cur = g.relu(g.conv('input', 'stem_w', 'stem_b', 'stem_c', w['stem_w'], w['stem_b'], (1, 1)), 'stem_r')
    cur = g.resblock(g.maxpool(cur, 'p1', 2, 2), w, 'b1')
    cur = g.resblock(g.maxpool(cur, 'p2', 2, 2), w, 'b2')
    cur = g.resblock(g.maxpool(cur, 'p3', 2, 2), w, 'b3')
    out_ch = int(w['b3_c2_w'].shape[0])
    if 'b4_c1_w' in w:
        cur = g.resblock(cur, w, 'b4')
        out_ch = int(w['b4_c2_w'].shape[0])
    return g.build('input', (1, in_ch, ph, pw), cur, (1, out_ch, ph // 8, pw // 8))


def weights_path(env_key: str = 'SYMNET', default: str = WEIGHTS) -> str | None:
    """Returns a local neural weights path, or None when disabled via SCOREREADER_HEADNET=off or SCOREREADER_<KEY>=off."""
    hn = setting('HEADNET')
    if hn is not None and hn.strip().lower() in OFF:
        return None
    named = setting(env_key)
    if named is not None:
        return None if named.strip().lower() in OFF else named
    return default if os.path.exists(default) else None


def load_weights(path: str | None = None, env_key: str = 'SYMNET', default: str = WEIGHTS) -> dict | None:
    """Loads folded weights once into float32/float16 arrays and prepares cached OpenCV DNN net."""
    if path is None:
        path = weights_path(env_key, default)
    else:
        hn = setting('HEADNET')
        if hn is not None and hn.strip().lower() in OFF:
            return None
    if not path or not os.path.exists(path):
        return None
    use_dnn = _use_cv2_dnn()
    ckey = f'{path}|dnn={int(use_dnn)}'
    with _CACHE_LOCK:
        if ckey not in _CACHE:
            with np.load(path) as data:
                loaded: dict = {}
                for key in data.files:
                    if key == 'classes':
                        loaded[key] = tuple(str(x) for x in data[key])
                    else:
                        arr = data[key]
                        if use_dnn and arr.ndim == 4 and arr.dtype == np.float16:
                            loaded[key] = arr
                        else:
                            loaded[key] = arr.astype(np.float32)
            if use_dnn:
                if 'stem_w' in loaded:
                    net = _get_dnn_net('stemv2', loaded, 'stem_w', _build_stem_v2_onnx)
                elif 'c1w' in loaded:
                    net = _get_dnn_net('small', loaded, 'c1w', _build_small_onnx)
                else:
                    net = None
                if net is None:
                    for key, val in list(loaded.items()):
                        if isinstance(val, np.ndarray) and val.dtype != np.float32:
                            loaded[key] = val.astype(np.float32)
            _CACHE[ckey] = loaded
        return _CACHE[ckey]


def load_hand_weights(path: str | None = None) -> dict | None:
    """Loads multi-domain handwritten SymNet weights once, falling back to primary SymNet when absent."""
    hn = setting('HEADNET')
    if hn is not None and hn.strip().lower() in OFF:
        return None
    named = setting('SYMNET')
    if named is not None and named.strip().lower() in OFF:
        return None
    got = load_weights(path, env_key='SYMNET_HAND', default=HAND_WEIGHTS)
    return got if got is not None else load_weights()


def load_stem_weights(path: str | None = None) -> dict | None:
    """Loads folded StemNet weights once."""
    return load_weights(path, env_key='STEMNET', default=STEM_WEIGHTS)


def load_time_weights(path: str | None = None) -> dict | None:
    """Loads folded TimeNet weights once."""
    return load_weights(path, env_key='TIMENET', default=TIME_WEIGHTS)


def load_acc_weights(path: str | None = None) -> dict | None:
    """Loads folded AccNet weights once."""
    return load_weights(path, env_key='ACCNET', default=ACC_WEIGHTS)


def page_levels(grey: np.ndarray) -> tuple[float, float]:
    """Computes robust (dark, paper) grayscale intensity percentiles once per page."""
    paper = float(np.percentile(grey[::9, ::9], 85)) if grey.size > 100 else 255.0
    dark_px = grey[grey < paper - 20]
    dark = float(np.percentile(dark_px[::7], 20)) if dark_px.size > 20 else 20.0
    return dark, paper


def extract_patch(grey: np.ndarray, bare: np.ndarray, staff_rows: list[float], space: float,
                  cx: float, cy: float, size: int = PATCH_SIZE, spaces: float = PATCH_SPACES,
                  levels: tuple[float, float] | None = None) -> np.ndarray:
    """Extracts a normalized 3-channel (3, size, size) float32 patch centered at (cx, cy).

    Channel 0: inverted normalized grayscale ink in [0, 1].
    Channel 1: staff-line-removed bare ink in [0, 1].
    Channel 2: staff-line geometry mask in [0, 1].
    """
    half = int(round(0.5 * spaces * space))
    side = 2 * half + 1
    h, w = grey.shape
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    x1, y1 = x0 + side, y0 + side

    dark, paper = page_levels(grey) if levels is None else levels
    denom = max(25.0, paper - dark)
    inv_denom = np.float32(1.0 / denom)
    paper_f = np.float32(paper)

    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)

    if side > size:
        # All 3 channels use cv2.INTER_AREA -> single fused 3-channel resize
        crop3 = np.zeros((side, side, 3), dtype=np.float32)
        if sx1 > sx0 and sy1 > sy0:
            dx0, dy0 = sx0 - x0, sy0 - y0
            dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
            sub0 = crop3[dy0:dy1, dx0:dx1, 0]
            np.subtract(paper_f, grey[sy0:sy1, sx0:sx1], out=sub0)
            sub0 *= inv_denom
            np.clip(sub0, 0.0, 1.0, out=sub0)
            crop3[dy0:dy1, dx0:dx1, 1] = (bare[sy0:sy1, sx0:sx1] > 0)
        for row in staff_rows:
            ry = int(round(row - y0))
            if 0 <= ry < side:
                crop3[max(0, ry - 1):min(side, ry + 2), :, 2] = 1.0
        r3 = cv2.resize(crop3, (size, size), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(r3.transpose(2, 0, 1))

    g_crop = np.full((side, side), paper, dtype=np.float32)
    b_crop = np.zeros((side, side), dtype=np.float32)
    l_crop = np.zeros((side, side), dtype=np.float32)
    if sx1 > sx0 and sy1 > sy0:
        dx0, dy0 = sx0 - x0, sy0 - y0
        dx1, dy1 = dx0 + (sx1 - sx0), dy0 + (sy1 - sy0)
        g_crop[dy0:dy1, dx0:dx1] = grey[sy0:sy1, sx0:sx1]
        b_crop[dy0:dy1, dx0:dx1] = (bare[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
    for row in staff_rows:
        ry = int(round(row - y0))
        if 0 <= ry < side:
            l_crop[max(0, ry - 1):min(side, ry + 2), :] = 1.0
    ch0 = np.clip((paper_f - g_crop) * inv_denom, 0.0, 1.0)
    p0 = cv2.resize(ch0, (size, size), interpolation=cv2.INTER_LINEAR)
    p1 = cv2.resize(b_crop, (size, size), interpolation=cv2.INTER_LINEAR)
    p2 = cv2.resize(l_crop, (size, size), interpolation=cv2.INTER_AREA)
    return np.stack([p0, p1, p2], axis=0).astype(np.float32)


def _conv3x3_relu(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, relu: bool = True) -> np.ndarray:
    """Fast sliding-window im2col + BLAS 3x3 same-padded convolution with optional ReLU (NumPy fallback)."""
    n, c, h, w = x.shape
    wf = weight.astype(np.float32, copy=False)
    bf = bias.astype(np.float32, copy=False)
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(padded, (3, 3), axis=(2, 3))           # (N, C, H, W, 3, 3)
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * 9)
    out = cols @ wf.reshape(wf.shape[0], -1).T + bf
    if relu:
        np.maximum(out, 0.0, out=out)
    return out.reshape(n, h, w, wf.shape[0]).transpose(0, 3, 1, 2)


def _maxpool2x2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def _pool_features(x: np.ndarray, expected_dim: int) -> np.ndarray:
    """Pools spatial features from a 4D feature map (N, C, H, W) to match fc1 input size."""
    c, h, w = x.shape[1], x.shape[2], x.shape[3]
    gmp = x.max(axis=(2, 3))
    if expected_dim == 6 * c:
        h2, w2 = h // 2, w // 2
        c0 = (h + 2) // 4
        c1 = h - c0
        w0 = (w + 2) // 4
        w1 = w - w0
        tl = x[:, :, :h2, :w2].mean(axis=(2, 3))
        tr = x[:, :, :h2, w2:].mean(axis=(2, 3))
        bl = x[:, :, h2:, :w2].mean(axis=(2, 3))
        br = x[:, :, h2:, w2:].mean(axis=(2, 3))
        ctr = x[:, :, c0:c1, w0:w1].mean(axis=(2, 3))
        return np.concatenate([tl, tr, bl, br, ctr, gmp], axis=1)
    gap = x.mean(axis=(2, 3))
    return np.concatenate([gap, gmp], axis=1)


def _head_probs(x: np.ndarray, weights: dict) -> np.ndarray:
    fc1w = weights['fc1w'].astype(np.float32, copy=False)
    fc1b = weights['fc1b'].astype(np.float32, copy=False)
    fc2w = weights['fc2w'].astype(np.float32, copy=False)
    fc2b = weights['fc2b'].astype(np.float32, copy=False)
    feat = _pool_features(x, int(fc1w.shape[0]))
    feat = _fast_matmul(feat, fc1w)
    feat += fc1b
    np.maximum(feat, 0.0, out=feat)
    logits = _fast_matmul(feat, fc2w)
    logits += fc2b
    temp = float(weights['temperature'][0]) if 'temperature' in weights else 1.0
    if temp != 1.0:
        logits /= max(0.1, temp)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


def _run_dnn_chunked(dnn, x: np.ndarray, weights: dict, chunk: int = 128) -> np.ndarray:
    n = x.shape[0]
    if n <= chunk:
        return _head_probs(dnn.run(x), weights)
    outs = [_head_probs(dnn.run(x[s0:s0 + chunk]), weights) for s0 in range(0, n, chunk)]
    return np.concatenate(outs, axis=0)


def predict_patches(patches: np.ndarray, weights: dict) -> np.ndarray:
    """Runs SymNet (4-conv v4 or 5-conv residual v5) forward pass on (N, 3, 32, 32) patches."""
    if len(patches) == 0:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    x = patches.astype(np.float32, copy=False)
    dnn = _get_dnn_net('small', weights, 'c1w', _build_small_onnx)
    if dnn is not None:
        return _run_dnn_chunked(dnn, x, weights, chunk=128)
    x = _maxpool2x2(_conv3x3_relu(x, weights['c1w'], weights['c1b']))   # 16x16
    x = _maxpool2x2(_conv3x3_relu(x, weights['c2w'], weights['c2b']))   # 8x8
    x = _maxpool2x2(_conv3x3_relu(x, weights['c3w'], weights['c3b']))   # 4x4
    x = _conv3x3_relu(x, weights['c4w'], weights['c4b'])                # 4x4
    if 'c5w' in weights:
        if 'res5' in weights and int(weights['c5w'].shape[0]) == x.shape[1]:
            h = _conv3x3_relu(x, weights['c5w'], weights['c5b'], relu=False)
            x = np.maximum(x + h, 0.0)
        else:
            x = _conv3x3_relu(x, weights['c5w'], weights['c5b'])
    return _head_probs(x, weights)


def _cached_levels(layers: dict) -> tuple[float, float]:
    levels = layers.get('_page_levels')
    if levels is None:
        levels = page_levels(layers['grey'])
        layers['_page_levels'] = levels
    return levels


def classify_points(layers: dict, points: list[tuple[int, float, float]],
                    weights: dict | None = None) -> np.ndarray:
    """Extracts patches and classifies a list of (staff_index, cx, cy) points on a page."""
    weights = weights or load_weights()
    if weights is None or not points:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    grey = layers['grey']
    bare = layers['bare']
    staves = layers['staves']
    levels = _cached_levels(layers)
    batch = np.empty((len(points), 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    for i, (s_idx, cx, cy) in enumerate(points):
        staff = staves[s_idx]
        batch[i] = extract_patch(grey, bare, staff['rows'], staff['space'], cx, cy, levels=levels)
    return predict_patches(batch, weights)


def _predict_small(x: np.ndarray, weights: dict) -> np.ndarray:
    """Runs SmallConvNet (3-conv v4 or 4/5-conv v5 StemNet/TimeNet/AccNet) forward pass."""
    if len(x) == 0:
        return np.zeros((0, len(weights['classes'])), dtype=np.float32)
    x = x.astype(np.float32, copy=False)
    dnn = _get_dnn_net('small', weights, 'c1w', _build_small_onnx)
    if dnn is not None:
        return _run_dnn_chunked(dnn, x, weights, chunk=128)
    x = _maxpool2x2(_conv3x3_relu(x, weights['c1w'], weights['c1b']))
    x = _maxpool2x2(_conv3x3_relu(x, weights['c2w'], weights['c2b']))
    if 'c4w' in weights:
        x = _maxpool2x2(_conv3x3_relu(x, weights['c3w'], weights['c3b']))
        x = _conv3x3_relu(x, weights['c4w'], weights['c4b'])
        if 'c5w' in weights:
            if 'res5' in weights and int(weights['c5w'].shape[0]) == x.shape[1]:
                h = _conv3x3_relu(x, weights['c5w'], weights['c5b'], relu=False)
                x = np.maximum(x + h, 0.0)
            else:
                x = _conv3x3_relu(x, weights['c5w'], weights['c5b'])
    else:
        x = _conv3x3_relu(x, weights['c3w'], weights['c3b'])
    return _head_probs(x, weights)


def _conv1x1(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Fast batched 1x1 convolution (N, C, H, W) -> (N, O, H, W)."""
    n, c, h, w = x.shape
    wf = weight.astype(np.float32, copy=False)
    bf = bias.astype(np.float32, copy=False)
    o = wf.shape[0]
    out = x.transpose(0, 2, 3, 1).reshape(n * h * w, c) @ wf.reshape(o, c).T + bf
    return out.reshape(n, h, w, o).transpose(0, 3, 1, 2)


def _resblock_batch(x: np.ndarray, weights: dict, prefix: str) -> np.ndarray:
    h = _conv3x3_relu(x, weights[f'{prefix}_c1_w'], weights[f'{prefix}_c1_b'], relu=True)
    h = _conv3x3_relu(h, weights[f'{prefix}_c2_w'], weights[f'{prefix}_c2_b'], relu=False)
    skip = _conv1x1(x, weights[f'{prefix}_sk_w'], weights[f'{prefix}_sk_b']) if f'{prefix}_sk_w' in weights else x
    return np.maximum(h + skip, 0.0)


def extract_stem_patch_v2(grey: np.ndarray, bare: np.ndarray, staff_rows: list[float], space: float,
                          sx: float, send: float, direction: str,
                          levels: tuple[float, float] | None = None,
                          patch_h: int = 48, patch_w: int = 64, px_per_sp: float = 8.0) -> np.ndarray:
    """Extracts a canonical (3, 48, 64) stem-tip + neighbor-beam patch (6.0 sp tall x 8.0 sp wide)."""
    h, w = grey.shape
    sp = max(3.0, float(space))
    scale = px_per_sp / sp
    half_h, half_w = patch_h / 2.0, patch_w / 2.0
    dark, paper = page_levels(grey) if levels is None else levels
    denom = max(25.0, paper - dark)
    # Crop tight local ROI around (sx, send) instead of casting the full 300-DPI page per stem
    rx_pad = int(np.ceil(half_w / scale)) + 4
    ry_pad = int(np.ceil(half_h / scale)) + 4
    ix0 = max(0, int(np.floor(float(sx))) - rx_pad)
    iy0 = max(0, int(np.floor(float(send))) - ry_pad)
    ix1 = min(w, int(np.ceil(float(sx))) + rx_pad + 1)
    iy1 = min(h, int(np.ceil(float(send))) + ry_pad + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        ch0 = np.zeros((patch_h, patch_w), dtype=np.float32)
        ch1 = np.zeros((patch_h, patch_w), dtype=np.float32)
    else:
        mat = np.array([
            [scale, 0.0, half_w - (float(sx) - ix0) * scale],
            [0.0, scale, half_h - (float(send) - iy0) * scale],
        ], dtype=np.float32)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        g_roi = grey[iy0:iy1, ix0:ix1].astype(np.float32)
        g_w = cv2.warpAffine(g_roi, mat, (patch_w, patch_h), flags=interp,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
        ch0 = np.clip((paper - g_w) / denom, 0.0, 1.0)
        b_u8 = (bare[iy0:iy1, ix0:ix1] > 0).astype(np.uint8) * 255
        ch1 = cv2.warpAffine(b_u8, mat, (patch_w, patch_h), flags=interp,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) * (1.0 / 255.0)
    ch2 = np.zeros((patch_h, patch_w), dtype=np.float32)
    for row in staff_rows:
        ry = int(round(half_h + (float(row) - float(send)) * scale))
        if 0 <= ry < patch_h:
            ch2[ry, :] = 0.85
    # Mark exact queried stem tip center at (half_h, half_w) so close neighbor stems are disambiguated.
    ch2[int(half_h) - 1:int(half_h) + 2, int(half_w) - 1:int(half_w) + 2] = 1.0
    patch = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    if direction == 'down':
        patch = patch[:, ::-1, :].copy()
    return patch


def _predict_stem_v2(x: np.ndarray, weights: dict) -> np.ndarray:
    """Runs StemNet v2 (4-stage ResNet, 48x64) forward pass."""
    if len(x) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    x = x.astype(np.float32, copy=False)
    dnn = _get_dnn_net('stemv2', weights, 'stem_w', _build_stem_v2_onnx)
    if dnn is not None:
        return _run_dnn_chunked(dnn, x, weights, chunk=64)
    x = _conv3x3_relu(x, weights['stem_w'], weights['stem_b'], relu=True)
    x = _resblock_batch(_maxpool2x2(x), weights, 'b1')
    x = _resblock_batch(_maxpool2x2(x), weights, 'b2')
    x = _resblock_batch(_maxpool2x2(x), weights, 'b3')
    if 'b4_c1_w' in weights:
        x = _resblock_batch(x, weights, 'b4')
    return _head_probs(x, weights)


def classify_stems(layers: dict, stems: list[tuple[int, float, float, str]],
                   weights: dict | None = None) -> np.ndarray:
    """Classifies canonical stem-tip patches (staff_idx, stem_x, stem_end, direction) -> (N, 3) probs for 0/1/2 tails."""
    weights = weights or load_stem_weights()
    if weights is None or not stems:
        return np.zeros((0, 3), dtype=np.float32)
    grey = layers['grey']
    bare = layers['bare']
    staves = layers['staves']
    levels = _cached_levels(layers)
    if 'stem_w' in weights:
        ph = int(round(float(weights['patch_h'][0]))) if 'patch_h' in weights else 48
        pw = int(round(float(weights['patch_w'][0]))) if 'patch_w' in weights else 64
        batch = np.empty((len(stems), 3, ph, pw), dtype=np.float32)
        for i, (s_idx, sx, send, direction) in enumerate(stems):
            staff = staves[s_idx]
            batch[i] = extract_stem_patch_v2(
                grey, bare, staff['rows'], staff['space'], sx, send, direction,
                levels=levels, patch_h=ph, patch_w=pw,
            )
        return _predict_stem_v2(batch, weights)
    batch = np.empty((len(stems), 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    for i, (s_idx, sx, send, direction) in enumerate(stems):
        staff = staves[s_idx]
        p = extract_patch(grey, bare, staff['rows'], staff['space'], sx, send,
                          size=PATCH_SIZE, spaces=4.5, levels=levels)
        if direction == 'down':
            p = p[:, ::-1, :]
        batch[i] = p
    return _predict_small(batch, weights)


def classify_time_crop(mask_or_ink: np.ndarray, weights: dict | None = None) -> tuple[str | None, float]:
    """Classifies a single tight-cropped 2D ink mask/grayscale patch with TimeNet -> (label, prob)."""
    weights = weights or load_time_weights()
    if weights is None or mask_or_ink.size == 0:
        return None, 0.0
    ys, xs = np.nonzero(mask_or_ink > 0.15)
    if len(ys) < 6:
        return None, 0.0
    crop = mask_or_ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    if crop.max() > 1.0:
        crop = crop / 255.0
    size = 24
    h, w = crop.shape
    scale = (size - 4) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((1, 1, size, size), dtype=np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[0, 0, y0:y0 + nh, x0:x0 + nw] = resized
    probs = _predict_small(out, weights)[0]
    best = int(np.argmax(probs))
    return str(weights['classes'][best]), float(probs[best])


def classify_accidentals(layers: dict, candidates: list[tuple[int, float, float]],
                         weights: dict | None = None) -> np.ndarray:
    """Classifies left-of-head candidate points (staff_idx, cx, cy) into (N, 4) probs for (none, sharp, flat, natural)."""
    weights = weights or load_acc_weights()
    if weights is None or not candidates:
        return np.zeros((0, len(ACC_CLASSES)), dtype=np.float32)
    grey = layers['grey']
    bare = layers['bare']
    staves = layers['staves']
    levels = _cached_levels(layers)
    batch = np.empty((len(candidates), 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    for i, (s_idx, cx, cy) in enumerate(candidates):
        staff = staves[s_idx]
        batch[i] = extract_patch(grey, bare, staff['rows'], staff['space'], cx, cy,
                                 size=PATCH_SIZE, spaces=PATCH_SPACES, levels=levels)
    return _predict_small(batch, weights)
