"""Pure-NumPy / OpenCV-DNN offline multi-task note-context neural refiner (NoteNet).

Evaluates a 3-channel (56x40) or 4-channel (80x80) context crop centered on each detected
notehead and jointly predicts:
  - kind   (4): [filled, hollow_half, whole, false_positive]
  - dpitch (5): diatonic step correction [-2, -1, 0, +1, +2]
  - dot    (2): [no_dot, dotted]
  - flags  (3): [0 (quarter/none), 1 (eighth), 2 (sixteenth+)]
  - acc    (4): [none, sharp, flat, natural]

Zero PyTorch / ONNX Runtime at runtime; uses OpenCV's built-in CPU DNN engine (via an
in-memory pure-Python protobuf serializer) with a pure-NumPy fallback. Honors
SCOREREADER_HEADNET=off, SCOREREADER_NOTENET=off, and SCOREREADER_THREADS cleanly.
"""
from __future__ import annotations

import concurrent.futures
import os
import threading
from pathlib import Path
from typing import Callable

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
_CACHE_LOCK = threading.Lock()
_CV2_THR_LOCK = threading.Lock()
_DNN_CACHE_LOCK = threading.Lock()
_DNN_CACHE: dict[tuple[str, int], tuple[object, '_DnnNet | None']] = {}


# ---------------------------------------------------------------------------
# Shared CPU threading & zero-dependency in-memory ONNX -> cv2.dnn engine
# (reused by handdet.py, tienet.py, classify.py, lyricnet.py, and byz_scan.py)
# ---------------------------------------------------------------------------
def _nn_threads() -> int:
    """Returns effective CPU thread budget honoring SCOREREADER_THREADS (1 = deterministic single-threaded)."""
    raw = os.environ.get('SCOREREADER_THREADS', os.environ.get('SCOREREAD_THREADS', '')).strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return min(max(1, os.cpu_count() or 4), 8)


def _use_cv2_dnn() -> bool:
    """True unless explicitly forced to pure NumPy via SCOREREADER_NN_BACKEND=numpy."""
    backend = os.environ.get('SCOREREADER_NN_BACKEND', '').strip().lower()
    if backend in ('numpy', 'np', 'off', '0', 'false'):
        return False
    return hasattr(cv2, 'dnn') and hasattr(cv2.dnn, 'readNetFromONNX')


def _varint(v: int) -> bytes:
    if v < 0:
        v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_int(field: int, v: int) -> bytes:
    return _varint(field << 3) + _varint(v)


def _pb_bytes(field: int, data: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(data)) + data


def _pb_str(field: int, s: str) -> bytes:
    return _pb_bytes(field, s.encode('utf-8'))


def _attr_ints(name: str, vals: list[int] | tuple[int, ...]) -> bytes:
    parts = [_pb_str(1, name), _pb_int(20, 7)]
    for v in vals:
        parts.append(_pb_int(8, int(v)))
    return b''.join(parts)


def _attr_str(name: str, val: str) -> bytes:
    return _pb_str(1, name) + _pb_str(4, val) + _pb_int(20, 3)


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    if arr.dtype == np.float16:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        dtype_code = 10  # ONNX FLOAT16
    else:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dtype_code = 1   # ONNX FLOAT
    parts = [_pb_int(1, int(d)) for d in a.shape]
    parts.append(_pb_int(2, dtype_code))
    parts.append(_pb_str(8, name))
    parts.append(_pb_bytes(9, a.tobytes()))
    return b''.join(parts)


def _value_info(name: str, shape: list[int] | tuple[int, ...]) -> bytes:
    dims = b''.join(_pb_bytes(1, _pb_int(1, int(d))) for d in shape)
    tt = _pb_int(1, 1) + _pb_bytes(2, dims)
    return _pb_str(1, name) + _pb_bytes(2, _pb_bytes(1, tt))


class _OnnxGraph:
    """Minimal pure-Python ONNX opset-11 graph builder for cv2.dnn.readNetFromONNX."""

    def __init__(self) -> None:
        self._nodes: list[bytes] = []
        self._inits: list[bytes] = []
        self._used: set[str] = set()

    def add_weight(self, name: str, arr: np.ndarray) -> None:
        if name not in self._used:
            self._inits.append(_tensor_proto(name, arr))
            self._used.add(name)

    def _add_node(self, op: str, inputs: list[str], outputs: list[str], attrs: list[bytes] = ()) -> None:
        parts = [_pb_str(1, x) for x in inputs]
        parts.extend(_pb_str(2, y) for y in outputs)
        parts.append(_pb_str(4, op))
        parts.extend(_pb_bytes(5, a) for a in attrs)
        self._nodes.append(b''.join(parts))

    def conv(self, inp: str, w_name: str, b_name: str, out: str,
             w_arr: np.ndarray, b_arr: np.ndarray, pad: tuple[int, int] = (1, 1)) -> str:
        self.add_weight(w_name, w_arr)
        self.add_weight(b_name, b_arr)
        kh, kw = int(w_arr.shape[2]), int(w_arr.shape[3])
        attrs = [_attr_ints('kernel_shape', (kh, kw))]
        if pad[0] or pad[1]:
            attrs.append(_attr_ints('pads', (pad[0], pad[1], pad[0], pad[1])))
        self._add_node('Conv', [inp, w_name, b_name], [out], attrs)
        return out

    def relu(self, inp: str, out: str) -> str:
        self._add_node('Relu', [inp], [out])
        return out

    def add(self, a: str, b: str, out: str) -> str:
        self._add_node('Add', [a, b], [out])
        return out

    def maxpool(self, inp: str, out: str, kh: int = 2, kw: int = 2) -> str:
        self._add_node('MaxPool', [inp], [out], [
            _attr_ints('kernel_shape', (kh, kw)),
            _attr_ints('strides', (kh, kw)),
        ])
        return out

    def upsample2x(self, inp: str, out: str) -> str:
        self.add_weight('_roi_empty', np.array([], dtype=np.float32))
        self.add_weight('_scales_2x', np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
        self._add_node('Resize', [inp, '_roi_empty', '_scales_2x'], [out], [_attr_str('mode', 'nearest')])
        return out

    def resblock(self, inp: str, weights: dict[str, np.ndarray], prefix: str) -> str:
        c1 = self.conv(inp, f'{prefix}_c1_w', f'{prefix}_c1_b', f'{prefix}_c1',
                       weights[f'{prefix}_c1_w'], weights[f'{prefix}_c1_b'], (1, 1))
        r1 = self.relu(c1, f'{prefix}_r1')
        c2 = self.conv(r1, f'{prefix}_c2_w', f'{prefix}_c2_b', f'{prefix}_c2',
                       weights[f'{prefix}_c2_w'], weights[f'{prefix}_c2_b'], (1, 1))
        if f'{prefix}_sk_w' in weights:
            sk = self.conv(inp, f'{prefix}_sk_w', f'{prefix}_sk_b', f'{prefix}_sk',
                           weights[f'{prefix}_sk_w'], weights[f'{prefix}_sk_b'], (0, 0))
        else:
            sk = inp
        ad = self.add(c2, sk, f'{prefix}_add')
        return self.relu(ad, f'{prefix}_out')

    def build(self, in_name: str, in_shape: tuple[int, ...], out_name: str, out_shape: tuple[int, ...]) -> bytes:
        g_parts = [_pb_bytes(1, nd) for nd in self._nodes]
        g_parts.append(_pb_str(2, 'g'))
        g_parts.extend(_pb_bytes(5, ini) for ini in self._inits)
        g_parts.append(_pb_bytes(11, _value_info(in_name, in_shape)))
        g_parts.append(_pb_bytes(12, _value_info(out_name, out_shape)))
        opset_pb = _pb_str(1, '') + _pb_int(2, 11)
        return _pb_int(1, 7) + _pb_bytes(7, b''.join(g_parts)) + _pb_bytes(8, opset_pb)


class _DnnNet:
    """Thread-safe OpenCV CPU DNN runner respecting SCOREREADER_THREADS."""

    def __init__(self, onnx_bytes: bytes) -> None:
        self._net = cv2.dnn.readNetFromONNX(np.frombuffer(onnx_bytes, dtype=np.uint8))
        self._lock = threading.Lock()

    def run(self, blob: np.ndarray) -> np.ndarray:
        n_thr = _nn_threads()
        inp = np.ascontiguousarray(blob, dtype=np.float32)
        with self._lock:
            with _CV2_THR_LOCK:
                if cv2.getNumThreads() != n_thr:
                    cv2.setNumThreads(n_thr)
            self._net.setInput(inp)
            return self._net.forward().copy()


def _fast_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2D float32 matmul via cv2.gemm when cv2.dnn is active, avoiding multi-thread OpenBLAS pool contention."""
    if _use_cv2_dnn() and a.ndim == 2 and b.ndim == 2 and a.shape[0] > 0 and b.shape[1] > 0:
        return cv2.gemm(
            np.ascontiguousarray(a, dtype=np.float32),
            np.ascontiguousarray(b, dtype=np.float32),
            1.0, None, 0.0,
        )
    return a @ b


def _get_dnn_net(tag: str, weights: dict[str, np.ndarray], anchor_key: str,
                 build_fn: Callable[[dict[str, np.ndarray]], bytes]) -> _DnnNet | None:
    """Returns a cached _DnnNet for `weights`, compiling lazily with safe pure-NumPy fallback."""
    if not _use_cv2_dnn() or anchor_key not in weights:
        return None
    anchor = weights[anchor_key]
    ckey = (tag, id(anchor))
    with _DNN_CACHE_LOCK:
        entry = _DNN_CACHE.get(ckey)
        if entry is not None and entry[0] is anchor:
            return entry[1]
    net: _DnnNet | None
    try:
        net = _DnnNet(build_fn(weights))
    except Exception:
        net = None
    with _DNN_CACHE_LOCK:
        if len(_DNN_CACHE) >= 32:
            _DNN_CACHE.pop(next(iter(_DNN_CACHE)))
        _DNN_CACHE[ckey] = (anchor, net)
    return net


# ---------------------------------------------------------------------------
# NoteNet graph builder & weight loading
# ---------------------------------------------------------------------------
def _build_notenet_onnx(w: dict[str, np.ndarray]) -> bytes:
    g = _OnnxGraph()
    in_ch = int(w['stem_w'].shape[1])
    ph = int(round(float(np.asarray(w['patch_h']).flat[0]))) if 'patch_h' in w else PATCH_H
    pw = int(round(float(np.asarray(w['patch_w']).flat[0]))) if 'patch_w' in w else PATCH_W

    cur = g.conv('input', 'stem_w', 'stem_b', 'stem_c', w['stem_w'], w['stem_b'], (1, 1))
    cur = g.relu(cur, 'stem_r')
    cur = g.maxpool(cur, 'p0', 2, 2)
    cur = g.resblock(cur, w, 'r1')
    cur = g.maxpool(cur, 'p1', 2, 2)
    cur = g.resblock(cur, w, 'r2')
    cur = g.maxpool(cur, 'p2', 2, 2)
    cur = g.resblock(cur, w, 'r3')
    cur = g.resblock(cur, w, 'r4')
    out_div = 8
    if 'pool_before_r5' in w and float(np.asarray(w['pool_before_r5']).flat[0]) > 0.5:
        cur = g.maxpool(cur, 'p4', 2, 2)
        out_div = 16
    if 'r5_c1_w' in w:
        cur = g.resblock(cur, w, 'r5')
    if 'r6_c1_w' in w:
        cur = g.resblock(cur, w, 'r6')
    c_last = int(w['fc_w'].shape[1]) // 2
    return g.build('input', (1, in_ch, ph, pw), cur, (1, c_last, max(1, ph // out_div), max(1, pw // out_div)))


def _load_one_npz(target: Path) -> dict[str, np.ndarray]:
    use_dnn = _use_cv2_dnn()
    with np.load(target) as raw:
        d: dict[str, np.ndarray] = {}
        for k in raw.files:
            arr = raw[k]
            # Keep 4D conv weights in compact native float16 when cv2.dnn handles convs directly;
            # cast FC/bias/metadata arrays to float32 once.
            if use_dnn and arr.ndim == 4 and arr.dtype == np.float16:
                d[k] = arr
            else:
                d[k] = arr.astype(np.float32)
    if use_dnn:
        net = _get_dnn_net('notenet', d, 'stem_w', _build_notenet_onnx)
        if net is None:
            for k, arr in list(d.items()):
                if arr.dtype != np.float32:
                    d[k] = arr.astype(np.float32)
    if not use_dnn or _get_dnn_net('notenet', d, 'stem_w', _build_notenet_onnx) is None:
        for k, arr in list(d.items()):
            if arr.ndim == 4 and arr.shape[2] == 3 and arr.shape[3] == 3:
                af = arr.astype(np.float32, copy=False)
                d[f'{k}_2d'] = np.ascontiguousarray(af.transpose(0, 2, 3, 1)).reshape(af.shape[0], -1)
    return d


def load_weights(path: Path | None = None) -> dict[str, np.ndarray] | list[dict[str, np.ndarray]] | None:
    """Loads NoteNet weights lazily (single model or multi-model logit ensemble).

    Returns None when disabled or missing. Supports:
      - SCOREREADER_HEADNET=off or SCOREREADER_NOTENET=off -> None
      - SCOREREADER_NOTENET=a.npz,b.npz -> logit-averaged ensemble list
      - Default: notenet.npz (plus notenet_xl.npz / notenet_v13.npz automatically if present)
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
    """Zero-transpose vectorized 3x3 Conv2d on (C, N, H, W) -> (O, N, H, W) (NumPy fallback)."""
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


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


def _forward_logits_numpy_chunk(chunk_u8: np.ndarray, weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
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
    x = _resblock(x, weights, 'r4')
    if 'pool_before_r5' in weights and float(np.asarray(weights['pool_before_r5']).flat[0]) > 0.5:
        x = _maxpool2(x)
    if 'r5_c1_w' in weights:
        x = _resblock(x, weights, 'r5')
    if 'r6_c1_w' in weights:
        x = _resblock(x, weights, 'r6')
    feat = np.concatenate((x.mean(axis=(2, 3)).T, x.max(axis=(2, 3)).T), axis=1)
    fc_w = weights['fc_w'].astype(np.float32, copy=False)
    fc_b = weights['fc_b'].astype(np.float32, copy=False)
    feat = feat @ fc_w.T + fc_b
    np.maximum(feat, 0.0, out=feat)
    return {
        name: feat @ weights[f'h_{name}_w'].astype(np.float32, copy=False).T + weights[f'h_{name}_b'].astype(np.float32, copy=False)
        for name in _HEAD_NAMES
    }


def forward_logits(patches_u8: np.ndarray, weights: dict[str, np.ndarray],
                   batch_size: int = 32) -> dict[str, np.ndarray]:
    """Runs NoteNet on (N, C, H, W) uint8 patches. Returns dict of (N, K) float32 logit arrays."""
    n = patches_u8.shape[0]
    if n == 0:
        return {
            'kind': np.zeros((0, 4), np.float32),
            'dpitch': np.zeros((0, 5), np.float32),
            'dot': np.zeros((0, 2), np.float32),
            'flags': np.zeros((0, 3), np.float32),
            'acc': np.zeros((0, 4), np.float32),
        }

    dnn = _get_dnn_net('notenet', weights, 'stem_w', _build_notenet_onnx)
    if dnn is not None:
        heads_out: dict[str, list[np.ndarray]] = {k: [] for k in _HEAD_NAMES}
        fc_wt = np.ascontiguousarray(weights['fc_w'].astype(np.float32, copy=False).T)
        fc_b = weights['fc_b'].astype(np.float32, copy=False)
        h_wts = {name: np.ascontiguousarray(weights[f'h_{name}_w'].astype(np.float32, copy=False).T) for name in _HEAD_NAMES}
        h_bs = {name: weights[f'h_{name}_b'].astype(np.float32, copy=False) for name in _HEAD_NAMES}
        scale = np.float32(1.0 / 255.0)
        for s0 in range(0, n, batch_size):
            blob = patches_u8[s0:s0 + batch_size].astype(np.float32)
            blob *= scale
            x = dnn.run(blob)  # (B, C, H', W')
            feat = np.concatenate((x.mean(axis=(2, 3)), x.max(axis=(2, 3))), axis=1)
            feat = _fast_matmul(feat, fc_wt)
            feat += fc_b
            np.maximum(feat, 0.0, out=feat)
            for name in _HEAD_NAMES:
                heads_out[name].append(_fast_matmul(feat, h_wts[name]) + h_bs[name])
        return {k: np.concatenate(v, axis=0) for k, v in heads_out.items()}

    # Pure-NumPy fallback (parallelized across micro-batches when SCOREREADER_THREADS > 1)
    n_thr = _nn_threads()
    mb = min(batch_size, 16) if n_thr > 1 else batch_size
    slices = [patches_u8[s0:s0 + mb] for s0 in range(0, n, mb)]
    if n_thr > 1 and len(slices) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_thr, len(slices))) as pool:
            chunk_outs = list(pool.map(lambda c: _forward_logits_numpy_chunk(c, weights), slices))
    else:
        chunk_outs = [_forward_logits_numpy_chunk(c, weights) for c in slices]
    return {k: np.concatenate([co[k] for co in chunk_outs], axis=0) for k in _HEAD_NAMES}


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
