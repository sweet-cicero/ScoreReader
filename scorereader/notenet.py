"""Pure-NumPy offline multi-task note-context neural refiner (NoteNet).

Evaluates a 3-channel (56x40) context crop (7.0 x 5.0 staff spaces at 8 px/space:
Ch 0 = inverted grayscale ink, Ch 1 = detected staff-line reference map, Ch 2 = bare non-line ink)
centered on each detected notehead and jointly predicts:
  - kind   (4): [filled, hollow_half, whole, false_positive]
  - dpitch (5): diatonic step correction [-2, -1, 0, +1, +2]
  - dot    (2): [no_dot, dotted]
  - flags  (3): [0 (quarter/none), 1 (eighth), 2 (sixteenth+)]
  - acc    (4): [none, sharp, flat, natural]

Zero PyTorch at runtime; honors SCOREREADER_HEADNET=off and SCOREREADER_NOTENET=off cleanly.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

PATCH_H = 56          # 7.0 staff spaces vertically (+/- 3.5 sp -> covers full stems, flags, beams, ledgers)
PATCH_W = 40          # 5.0 staff spaces horizontally (+/- 2.5 sp -> covers accidentals left & dots right)
PX_PER_SP = 8.0       # isotropic 8.0 px per staff space
DPITCH_VALS = (-2, -1, 0, 1, 2)
ACC_VALS = (None, 'sharp', 'flat', 'natural')
WEIGHTS_PATH = Path(__file__).resolve().parent / 'notenet.npz'
XL_WEIGHTS_PATH = Path(__file__).resolve().parent / 'notenet_xl.npz'
AUX_WEIGHTS_PATH = Path(__file__).resolve().parent / 'notenet_v13.npz'

_CACHE: dict[str, object] = {'key': None, 'weights': None}


def _load_one_npz(target: Path) -> dict[str, np.ndarray]:
    raw = np.load(target)
    d = {k: raw[k].astype(np.float32) for k in raw.files}
    for k, arr in list(d.items()):
        if arr.ndim == 4 and arr.shape[2] == 3 and arr.shape[3] == 3:
            d[f'{k}_2d'] = np.ascontiguousarray(arr.transpose(0, 2, 3, 1)).reshape(arr.shape[0], -1)
    return d


def load_weights(path: Path | None = None) -> dict[str, np.ndarray] | list[dict[str, np.ndarray]] | None:
    """Loads pure-NumPy NoteNet weights lazily (single model or multi-model logit ensemble).

    Returns None when disabled or missing. Supports:
      - SCOREREADER_HEADNET=off or SCOREREADER_NOTENET=off -> None
      - SCOREREADER_NOTENET=a.npz,b.npz -> logit-averaged ensemble list
      - Default: notenet.npz (plus notenet_xl.npz automatically if present alongside it)
    """
    hn = os.environ.get('SCOREREADER_HEADNET', '').strip().lower()
    nn_raw = os.environ.get('SCOREREADER_NOTENET', '').strip()
    nn = nn_raw.lower()
    if hn in ('0', 'off', 'false', 'no') or nn in ('0', 'off', 'false', 'no'):
        return None
    if path is not None:
        targets = [Path(path)]
    elif nn_raw and nn not in ('1', 'on', 'true', 'yes'):
        targets = [Path(p.strip()) for p in nn_raw.split(',') if p.strip()]
    else:
        targets = [WEIGHTS_PATH]
        if XL_WEIGHTS_PATH.exists():
            targets.append(XL_WEIGHTS_PATH)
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


def extract_patches(
    layers: dict,
    heads: list[dict],
    in_ch: int = 3,
    patch_h: int | None = None,
    patch_w: int | None = None,
    round_place: bool = False,
) -> np.ndarray:
    """Extracts (N, in_ch, H, W) uint8 patches for all heads in layers.

    Ch 0: inverted grayscale ink (255 - grey)
    Ch 1: detected staff lines rendered cleanly at exact staff['rows'] + assigned place tick (255)
          When round_place=True, the 255 tick marks round(head['place']) — the EXACT integer diatonic
          slot music.py assigns — making +/-1 half-step boundary errors geometrically unambiguous.
    Ch 2: bare non-staff-line ink (layers['bare'] * 255)
    Ch 3 (when in_ch == 4): enclosed white holes (layers['holes'] * 255)
    """
    ph = patch_h if patch_h is not None else (64 if in_ch == 4 else PATCH_H)
    pw = patch_w if patch_w is not None else (64 if in_ch == 4 else PATCH_W)
    n = len(heads)
    if n == 0:
        return np.zeros((0, in_ch, ph, pw), dtype=np.uint8)
    grey = layers.get('grey')
    bare = layers.get('bare')
    holes = layers.get('holes')
    if grey is None:
        ink_full = (layers['ink'].astype(np.uint8) * 255)
    else:
        ink_full = (255 - grey).astype(np.uint8)
    bare_full = (bare > 0).astype(np.uint8) * 255 if bare is not None else ink_full
    holes_full = (holes > 0).astype(np.uint8) * 255 if (in_ch >= 4 and holes is not None) else None
    staves = layers['staves']
    global_sp = float(layers['space'])
    pad = max(ph + 16, pw + 16, int(round((max(ph, pw) / PX_PER_SP * 0.75 + 1.5) * global_sp)))
    ink_pad = cv2.copyMakeBorder(ink_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    bare_pad = cv2.copyMakeBorder(bare_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    holes_pad = (cv2.copyMakeBorder(holes_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                 if holes_full is not None else None)

    out = np.zeros((n, in_ch, ph, pw), dtype=np.uint8)
    half_h = ph / 2.0
    half_w = pw / 2.0
    for i, hd in enumerate(heads):
        st_i = int(hd['staff'])
        staff = staves[st_i] if 0 <= st_i < len(staves) else None
        sp = float(staff['space']) if (staff is not None and staff.get('space')) else global_sp
        if sp < 3.0:
            sp = global_sp
        scale = PX_PER_SP / sp
        cx = float(hd['cx']) + pad
        cy = float(hd['cy']) + pad
        mat = np.array([
            [scale, 0.0, half_w - cx * scale],
            [0.0, scale, half_h - cy * scale],
        ], dtype=np.float32)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        out[i, 0] = cv2.warpAffine(ink_pad, mat, (pw, ph), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[i, 2] = cv2.warpAffine(bare_pad, mat, (pw, ph), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if holes_pad is not None:
            out[i, 3] = cv2.warpAffine(holes_pad, mat, (pw, ph), flags=interp,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # Channel 1: exact staff-line positions relative to head['cy'] + exact snapped place row!
        ch1 = out[i, 1]
        if staff is not None:
            for r_y in staff['rows']:
                py = int(round(half_h + (float(r_y) - float(hd['cy'])) * scale))
                if 0 <= py < ph:
                    ch1[py, :] = 220
            # Also mark the current snapped diatonic place (so dpitch=0 vs +/-1 is crystal-clear!)
            if 'place' in hd:
                pl_val = float(round(float(hd['place']))) if round_place else float(hd['place'])
                place_y = float(staff['rows'][2]) - pl_val * (sp * 0.5)
                py_p = int(round(half_h + (place_y - float(hd['cy'])) * scale))
                if 0 <= py_p < ph:
                    ch1[py_p, pw // 2 - 5:pw // 2 + 6] = 255
        # Subtle center marker at (half_h, half_w)
        ch1[ph // 2, pw // 2 - 2:pw // 2 + 3] = np.maximum(
            ch1[ph // 2, pw // 2 - 2:pw // 2 + 3], 128
        )
    return out


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray, w2d: np.ndarray | None = None) -> np.ndarray:
    """Zero-transpose vectorized 3x3 Conv2d on (C, N, H, W) -> (O, N, H, W)."""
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


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


def forward_logits(patches_u8: np.ndarray, weights: dict[str, np.ndarray],
                   batch_size: int = 32) -> dict[str, np.ndarray]:
    """Runs pure-NumPy NoteNet on (N, 3, 56, 40) uint8 patches. Returns dict of (N, C) logit arrays."""
    n = patches_u8.shape[0]
    heads_out: dict[str, list[np.ndarray]] = {k: [] for k in ('kind', 'dpitch', 'dot', 'flags', 'acc')}
    if n == 0:
        return {
            'kind': np.zeros((0, 4), np.float32),
            'dpitch': np.zeros((0, 5), np.float32),
            'dot': np.zeros((0, 2), np.float32),
            'flags': np.zeros((0, 3), np.float32),
            'acc': np.zeros((0, 4), np.float32),
        }
    for s0 in range(0, n, batch_size):
        x = np.ascontiguousarray(patches_u8[s0:s0 + batch_size].transpose(1, 0, 2, 3), dtype=np.float32) * (1.0 / 255.0)
        x = np.maximum(0.0, _conv3x3(x, weights['stem_w'], weights['stem_b'], weights.get('stem_w_2d')))
        x = _maxpool2(x)               # (24, B, 28, 20)
        x = _resblock(x, weights, 'r1')
        x = _maxpool2(x)               # (48, B, 14, 10)
        x = _resblock(x, weights, 'r2')
        x = _maxpool2(x)               # (96, B, 7, 5)
        x = _resblock(x, weights, 'r3')
        x = _resblock(x, weights, 'r4')
        if 'pool_before_r5' in weights and float(np.asarray(weights['pool_before_r5']).flat[0]) > 0.5:
            x = _maxpool2(x)
        if 'r5_c1_w' in weights:
            x = _resblock(x, weights, 'r5')
        if 'r6_c1_w' in weights:
            x = _resblock(x, weights, 'r6')
        feat = np.concatenate((x.mean(axis=(2, 3)).T, x.max(axis=(2, 3)).T), axis=1)
        feat = np.maximum(0.0, feat @ weights['fc_w'].T + weights['fc_b'])
        for name in heads_out:
            heads_out[name].append(feat @ weights[f'h_{name}_w'].T + weights[f'h_{name}_b'])
    return {k: np.concatenate(v, axis=0) for k, v in heads_out.items()}


_HEAD_NAMES = ('kind', 'dpitch', 'dot', 'flags', 'acc')


def _parse_head_weights(n_models: int, models: list[dict[str, np.ndarray]]) -> list[dict[str, float]]:
    """Returns per-model, per-head logit weights from SCOREREADER_NOTENET_HEAD_WEIGHTS or model metadata."""
    env_hw = os.environ.get('SCOREREADER_NOTENET_HEAD_WEIGHTS', '').strip()
    if env_hw:
        parts = [p.strip() for p in env_hw.split(';') if p.strip()]
        if len(parts) == n_models:
            out_hw: list[dict[str, float]] = []
            for p in parts:
                vals = [float(x) for x in p.split(',')]
                if len(vals) == len(_HEAD_NAMES):
                    out_hw.append({k: v for k, v in zip(_HEAD_NAMES, vals)})
            if len(out_hw) == n_models:
                return out_hw
    out_hw = []
    for m_w in models:
        if 'head_weights' in m_w:
            arr = np.asarray(m_w['head_weights'], dtype=np.float32).reshape(-1)
            if arr.size == len(_HEAD_NAMES):
                out_hw.append({k: float(v) for k, v in zip(_HEAD_NAMES, arr)})
                continue
        out_hw.append({k: 1.0 for k in _HEAD_NAMES})
    return out_hw


def predict(
    layers: dict,
    heads: list[dict],
    weights: dict[str, np.ndarray] | list[dict[str, np.ndarray]] | None = None,
) -> dict[str, np.ndarray] | None:
    """Runs NoteNet (single model or weighted logit-averaged ensemble) on all heads in a page."""
    w_net = weights if weights is not None else load_weights()
    if w_net is None or not heads:
        return None
    if isinstance(w_net, list):
        models = w_net
    elif isinstance(w_net, dict) and '_ensemble' in w_net:
        models = w_net['_ensemble']  # type: ignore[assignment]
    else:
        models = [w_net]
    hw_list = _parse_head_weights(len(models), models)
    patch_cache: dict[tuple[int, int | None, int | None, bool], np.ndarray] = {}
    sum_logits: dict[str, np.ndarray] | None = None
    sum_w: dict[str, float] = {k: 0.0 for k in _HEAD_NAMES}
    for m_w, hw in zip(models, hw_list):
        in_ch = int(m_w['stem_w'].shape[1])
        patch_h = int(round(float(np.asarray(m_w['patch_h']).flat[0]))) if 'patch_h' in m_w else None
        patch_w = int(round(float(np.asarray(m_w['patch_w']).flat[0]))) if 'patch_w' in m_w else None
        round_place = ('round_place_tick' in m_w and float(np.asarray(m_w['round_place_tick']).flat[0]) > 0.5)
        pkey = (in_ch, patch_h, patch_w, round_place)
        if pkey not in patch_cache:
            patch_cache[pkey] = extract_patches(
                layers, heads, in_ch=in_ch, patch_h=patch_h, patch_w=patch_w, round_place=round_place,
            )
        logits_m = forward_logits(patch_cache[pkey], m_w)
        if sum_logits is None:
            sum_logits = {k: logits_m[k] * hw[k] for k in _HEAD_NAMES}
        else:
            for k in _HEAD_NAMES:
                if hw[k] != 0.0:
                    sum_logits[k] += logits_m[k] * hw[k]
        for k in _HEAD_NAMES:
            sum_w[k] += hw[k]
    return {
        k: _softmax(sum_logits[k] / max(1e-6, sum_w[k]))  # type: ignore[index]
        for k in _HEAD_NAMES
    }
