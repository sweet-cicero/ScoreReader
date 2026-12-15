"""Pure-NumPy / OpenCV-DNN offline handwritten lyric OCR model (Conv-ResNet + Multi-Layer BiGRU + CTC).

Zero PyTorch / ONNX Runtime at runtime; honors SCOREREADER_HEADNET=off, SCOREREADER_LYRICNET=off,
and SCOREREADER_THREADS cleanly.
Returns Tesseract-compatible (text, x0, x1, sure) tuples so ocr.read_rows() can evaluate it
alongside standard Tesseract candidates and apply full liturgical lexicon & hyphenation mending.
"""
from __future__ import annotations

import concurrent.futures
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from .notenet import _OnnxGraph, _fast_matmul, _get_dnn_net, _nn_threads, _use_cv2_dnn

ALPHABET = " -'abcdefghijklmnopqrstuvwxyz"
BLANK = 0
NUM_CLASSES = len(ALPHABET) + 1  # 30 classes: 0=blank, 1..29=ALPHABET
WEIGHTS_PATH = Path(__file__).resolve().parent / 'lyricnet.npz'

_CACHE: dict[str, object] = {'key': None, 'weights': None}
_CACHE_LOCK = threading.Lock()
_GRU_T_CACHE_LOCK = threading.Lock()
_GRU_T_CACHE: dict[int, tuple[object, np.ndarray]] = {}
_GRU_POOL_LOCK = threading.Lock()
_GRU_POOL: concurrent.futures.ThreadPoolExecutor | None = None


def _get_gru_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _GRU_POOL
    if _GRU_POOL is None:
        with _GRU_POOL_LOCK:
            if _GRU_POOL is None:
                _GRU_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    return _GRU_POOL


def _cached_transpose(arr: np.ndarray) -> np.ndarray:
    aid = id(arr)
    with _GRU_T_CACHE_LOCK:
        entry = _GRU_T_CACHE.get(aid)
        if entry is not None and entry[0] is arr:
            return entry[1]
    at = np.ascontiguousarray(arr.astype(np.float32, copy=False).T)
    with _GRU_T_CACHE_LOCK:
        if len(_GRU_T_CACHE) >= 64:
            _GRU_T_CACHE.pop(next(iter(_GRU_T_CACHE)))
        _GRU_T_CACHE[aid] = (arr, at)
    return at


def _build_lyricnet_onnx(w: dict[str, np.ndarray]) -> bytes:
    g = _OnnxGraph()
    exp_h = 16 * int(w['col_w'].shape[2])
    cur = g.relu(g.conv('input', 'stem_w', 'stem_b', 'stem_c', w['stem_w'], w['stem_b'], (1, 1)), 'stem_r')
    cur = g.maxpool(cur, 'p1', 2, 2)
    cur = g.resblock(cur, w, 'res2')
    cur = g.maxpool(cur, 'p2', 2, 2)
    cur = g.resblock(cur, w, 'res3')
    cur = g.maxpool(cur, 'p3', 2, 1)
    cur = g.resblock(cur, w, 'res4')
    cur = g.maxpool(cur, 'p4', 2, 1)
    cur = g.relu(g.conv(cur, 'col_w', 'col_b', 'col_c', w['col_w'], w['col_b'], (0, 1)), 'col_r')
    c5 = int(w['col_w'].shape[0])
    return g.build('input', (1, 1, exp_h, 400), cur, (1, c5, 1, 100))


def load_weights(path: Path | None = None) -> dict[str, np.ndarray] | None:
    """Loads LyricNet weights lazily; returns None when disabled or missing."""
    hn = os.environ.get('SCOREREADER_HEADNET', '').strip().lower()
    ln = os.environ.get('SCOREREADER_LYRICNET', '').strip().lower()
    if hn in ('0', 'off', 'false', 'no') or ln in ('0', 'off', 'false', 'no'):
        return None
    target = Path(path) if path is not None else WEIGHTS_PATH
    use_dnn = _use_cv2_dnn()
    key = f'{target}|dnn={int(use_dnn)}'
    with _CACHE_LOCK:
        if _CACHE['key'] != key:
            if not target.exists():
                _CACHE['key'] = key
                _CACHE['weights'] = None
            else:
                with np.load(target) as raw:
                    d: dict[str, np.ndarray] = {}
                    for k in raw.files:
                        arr = raw[k]
                        if use_dnn and arr.ndim == 4 and arr.dtype == np.float16:
                            d[k] = arr
                        else:
                            d[k] = arr.astype(np.float32)
                if use_dnn:
                    net = _get_dnn_net('lyricnet', d, 'stem_w', _build_lyricnet_onnx)
                    if net is None:
                        for k, arr in list(d.items()):
                            if arr.dtype != np.float32:
                                d[k] = arr.astype(np.float32)
                # Pre-warm contiguous GRU & head weight transposes
                for k, arr in d.items():
                    if k.endswith(('_wih', '_whh')) or k == 'head_w':
                        _cached_transpose(arr)
                _CACHE['key'] = key
                _CACHE['weights'] = d
        return _CACHE['weights']  # type: ignore[return-value]


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: tuple[int, int] = (1, 1)) -> np.ndarray:
    """Vectorized 2D convolution (C_in, H, W) -> (C_out, H_out, W_out) via sliding_window_view + BLAS GEMM."""
    c_in, h, wd = x.shape
    wf = w.astype(np.float32, copy=False)
    bf = b.astype(np.float32, copy=False)
    c_out, _, kh, kw = wf.shape
    ph, pw = pad
    if ph > 0 or pw > 0:
        xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw)), mode='constant')
    else:
        xp = x
    cols = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(1, 2))
    ho, wo = cols.shape[1], cols.shape[2]
    mat = np.transpose(cols, (0, 3, 4, 1, 2)).reshape(c_in * kh * kw, ho * wo)
    w_mat = wf.reshape(c_out, c_in * kh * kw)
    out = w_mat @ mat
    out += bf[:, None]
    return out.reshape(c_out, ho, wo)


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 1x1 2D convolution (C_in, H, W) -> (C_out, H, W)."""
    c_in, h, wd = x.shape
    wf = w.astype(np.float32, copy=False)
    bf = b.astype(np.float32, copy=False)
    c_out = wf.shape[0]
    out = wf.reshape(c_out, c_in) @ x.reshape(c_in, h * wd)
    out += bf[:, None]
    return out.reshape(c_out, h, wd)


def _maxpool2d(x: np.ndarray, kh: int, kw: int) -> np.ndarray:
    c, h, w = x.shape
    h2 = (h // kh) * kh
    w2 = (w // kw) * kw
    return x[:, :h2, :w2].reshape(c, h2 // kh, kh, w2 // kw, kw).max(axis=(2, 4))


def _gru_dir(x: np.ndarray, w_ih: np.ndarray, b_ih: np.ndarray,
             w_hh: np.ndarray, b_hh: np.ndarray, reverse: bool = False) -> np.ndarray:
    """Single-direction PyTorch-compatible GRU in pure NumPy (zero per-step allocations): x (T, C_in) -> out (T, H)."""
    t_len = x.shape[0]
    h_dim = int(w_hh.shape[1])
    h2 = 2 * h_dim
    seq = x[::-1] if reverse else x
    w_ih_t = _cached_transpose(w_ih)
    w_hh_t = _cached_transpose(w_hh)
    bih = b_ih.astype(np.float32, copy=False)
    bhh = b_hh.astype(np.float32, copy=False)

    gx = _fast_matmul(seq, w_ih_t)
    gx += bih  # (T, 3*H) vectorized GEMM

    h = np.zeros(h_dim, dtype=np.float32)
    out = np.empty((t_len, h_dim), dtype=np.float32)
    gh = np.empty(3 * h_dim, dtype=np.float32)
    rz = np.empty(h2, dtype=np.float32)
    n_vec = np.empty(h_dim, dtype=np.float32)
    r_view = rz[:h_dim]
    z_view = rz[h_dim:]
    gh_rz = gh[:h2]
    gh_n = gh[h2:]

    for t in range(t_len):
        np.dot(h, w_hh_t, out=gh)
        gh += bhh
        gxt = gx[t]
        np.add(gxt[:h2], gh_rz, out=rz)
        np.clip(rz, -30.0, 30.0, out=rz)
        np.negative(rz, out=rz)
        np.exp(rz, out=rz)
        rz += 1.0
        np.reciprocal(rz, out=rz)

        np.multiply(r_view, gh_n, out=n_vec)
        n_vec += gxt[h2:]
        np.tanh(n_vec, out=n_vec)

        h -= n_vec
        h *= z_view
        h += n_vec
        out[t] = h
    return out[::-1] if reverse else out


def _res2d(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    h = _conv2d(x, weights[f'{prefix}_c1_w'], weights[f'{prefix}_c1_b'], (1, 1))
    np.maximum(h, 0.0, out=h)
    h = _conv2d(h, weights[f'{prefix}_c2_w'], weights[f'{prefix}_c2_b'], (1, 1))
    skip = _conv1x1(x, weights[f'{prefix}_sk_w'], weights[f'{prefix}_sk_b'])
    h += skip
    np.maximum(h, 0.0, out=h)
    return h


def forward_logits(crop_h: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Runs Conv-ResNet + multi-layer BiGRU on a (H, W) grayscale strip (H=32 or 48). Returns (T, 30) logits."""
    h, w = crop_h.shape[:2]
    exp_h = 16 * int(weights['col_w'].shape[2])
    assert h == exp_h, f'expected H={exp_h}, got {h}'
    w_pad = ((w + 3) // 4) * 4
    arr = (255.0 - crop_h.astype(np.float32)) * np.float32(1.0 / 255.0)
    if w_pad > w:
        arr = np.pad(arr, ((0, 0), (0, w_pad - w)), mode='constant')

    dnn = _get_dnn_net('lyricnet', weights, 'stem_w', _build_lyricnet_onnx)
    if dnn is not None:
        x = dnn.run(arr[None, None, :, :])[0]  # (C5, 1, T)
    else:
        x = arr[None, :, :]  # (1, H, w_pad)
        x = _conv2d(x, weights['stem_w'], weights['stem_b'], (1, 1))
        np.maximum(x, 0.0, out=x)
        x = _maxpool2d(x, 2, 2)               # (C1, H/2, w_pad/2)
        x = _res2d(x, weights, 'res2')
        x = _maxpool2d(x, 2, 2)               # (C2, H/4, w_pad/4)
        x = _res2d(x, weights, 'res3')
        x = _maxpool2d(x, 2, 1)               # (C3, H/8, w_pad/4)
        x = _res2d(x, weights, 'res4')
        x = _maxpool2d(x, 2, 1)               # (C4, H/16, w_pad/4)
        x = _conv2d(x, weights['col_w'], weights['col_b'], (0, 1))  # (C5, 1, T)
        np.maximum(x, 0.0, out=x)

    seq = np.ascontiguousarray(x[:, 0, :].T)  # (T, C5)
    par_gru = _nn_threads() >= 2 and seq.shape[0] >= 32
    pool = _get_gru_pool() if par_gru else None
    layer_i = 0
    while f'gru{layer_i}_f_wih' in weights:
        f_args = (seq, weights[f'gru{layer_i}_f_wih'], weights[f'gru{layer_i}_f_bih'],
                  weights[f'gru{layer_i}_f_whh'], weights[f'gru{layer_i}_f_bhh'], False)
        b_args = (seq, weights[f'gru{layer_i}_b_wih'], weights[f'gru{layer_i}_b_bih'],
                  weights[f'gru{layer_i}_b_whh'], weights[f'gru{layer_i}_b_bhh'], True)
        if pool is not None:
            fut_b = pool.submit(_gru_dir, *b_args)
            fwd = _gru_dir(*f_args)
            bwd = fut_b.result()
        else:
            fwd = _gru_dir(*f_args)
            bwd = _gru_dir(*b_args)
        seq = np.concatenate((fwd, bwd), axis=1)
        layer_i += 1
    head_wt = _cached_transpose(weights['head_w'])
    head_b = weights['head_b'].astype(np.float32, copy=False)
    logits = _fast_matmul(seq, head_wt)
    logits += head_b[None, :]
    return logits


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def _beam_decode_span(logp: np.ndarray, beam_w: int = 8) -> list[tuple[str, float]]:
    """Fast CTC prefix beam search on a short word span (T_span, 30). Returns sorted [(text, logp)]."""
    neg_inf = -1e9
    beams: dict[str, tuple[float, float]] = {'': (0.0, neg_inf)}

    def _lse(a: float, b: float) -> float:
        if a <= neg_inf + 1.0:
            return b
        if b <= neg_inf + 1.0:
            return a
        mx = a if a > b else b
        return mx + float(np.log1p(np.exp(-abs(a - b))))

    t_len = logp.shape[0]
    for t in range(t_len):
        row = logp[t]
        top_idx = np.argpartition(row, -6)[-6:]
        nxt: dict[str, tuple[float, float]] = {}
        for pref, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            lp_b = float(row[BLANK])
            cb, cnb = nxt.get(pref, (neg_inf, neg_inf))
            nxt[pref] = (_lse(cb, ptot + lp_b), cnb)
            last_ch = pref[-1] if pref else ''
            for c in top_idx:
                ci = int(c)
                if ci == BLANK:
                    continue
                ch = ALPHABET[ci - 1]
                lp_c = float(row[ci])
                if ch == last_ch:
                    cb, cnb = nxt.get(pref, (neg_inf, neg_inf))
                    nxt[pref] = (cb, _lse(cnb, pnb + lp_c))
                    npref = pref + ch
                    cb2, cnb2 = nxt.get(npref, (neg_inf, neg_inf))
                    nxt[npref] = (cb2, _lse(cnb2, pb + lp_c))
                else:
                    npref = pref + ch
                    cb2, cnb2 = nxt.get(npref, (neg_inf, neg_inf))
                    nxt[npref] = (cb2, _lse(cnb2, ptot + lp_c))
        if len(nxt) > beam_w:
            scored = sorted(nxt.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]), reverse=True)[:beam_w]
            beams = dict(scored)
        else:
            beams = nxt
    out = [(pref, _lse(pb, pnb)) for pref, (pb, pnb) in beams.items()]
    out.sort(key=lambda kv: kv[1], reverse=True)
    return out


def read_line(crop: np.ndarray, first_x: float, known: dict[str, int] | None = None,
              weights: dict[str, np.ndarray] | None = None) -> list[tuple[str, float, float, float]]:
    """Reads a single grayscale lyric row strip with LyricNet.

    Returns Tesseract-compatible [(text, x0, x1, sure), ...] in original page x-coordinates.
    """
    w_net = weights if weights is not None else load_weights()
    if w_net is None or crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 12:
        return []
    orig_h, orig_w = crop.shape[:2]
    target_h = 16 * int(w_net['col_w'].shape[2])
    scale = float(target_h) / float(orig_h)
    max_w = 2600 if target_h > 32 else 1400
    nw = max(16, min(max_w, int(round(orig_w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    img_r = cv2.resize(crop, (nw, target_h), interpolation=interp)
    pad_x = 12 if target_h > 32 else 8
    img_r = cv2.copyMakeBorder(img_r, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
    logits = forward_logits(img_r, w_net)
    logp = _log_softmax(logits)
    probs = np.exp(logp)
    best_ids = np.argmax(logp, axis=1)

    emissions: list[tuple[str, int, int, float]] = []
    prev_id = BLANK
    for t, cid in enumerate(best_ids):
        ci = int(cid)
        if ci != BLANK and ci != prev_id:
            emissions.append((ALPHABET[ci - 1], t, t, float(probs[t, ci])))
        elif ci != BLANK and ci == prev_id and emissions:
            ch, t0, _, pp = emissions[-1]
            emissions[-1] = (ch, t0, t, max(pp, float(probs[t, ci])))
        prev_id = ci

    if not emissions:
        return []

    tokens: list[tuple[str, float, float, float]] = []
    cur: list[tuple[str, int, int, float]] = []

    def _flush(items: list[tuple[str, int, int, float]]) -> None:
        if not items:
            return
        raw_txt = ''.join(ch for ch, _, _, _ in items).strip()
        if not raw_txt:
            return
        t0 = items[0][1]
        t1 = items[-1][2]
        mean_p = float(np.mean([pp for _, _, _, pp in items]))
        txt = raw_txt
        max_span = 96 if target_h > 32 else 56
        if known is not None and (t1 - t0 + 1) <= max_span:
            alpha = ''.join(c for c in raw_txt if c.isalpha())
            if alpha and mean_p >= 0.42 and (alpha not in known or mean_p < 0.85):
                s0 = max(0, t0 - 1)
                s1 = min(logp.shape[0], t1 + 2)
                cands = _beam_decode_span(logp[s0:s1], beam_w=12)
                if cands:
                    top_lp = cands[0][1]
                    best_cs = None
                    best_score = -1e9
                    for cand_s, lp in cands:
                        cs = cand_s.strip()
                        if not cs or ' ' in cs or (top_lp - lp) > 3.0:
                            continue
                        ca = ''.join(c for c in cs if c.isalpha())
                        if not ca:
                            continue
                        freq = known.get(ca, 0)
                        if freq <= 0 and '-' in cs:
                            parts_h = [''.join(c for c in p if c.isalpha()) for p in cs.split('-')]
                            if parts_h and all(p and p in known for p in parts_h):
                                freq = min(known[p] for p in parts_h)
                        if freq > 0:
                            sc = lp + 0.16 * float(np.log1p(freq))
                            if sc > best_score:
                                best_score = sc
                                best_cs = cs
                    if best_cs is not None:
                        txt = best_cs
                        mean_p = max(mean_p, min(0.76, mean_p + 0.14))

        def _span_to_x(ta: int, tb: int) -> tuple[float, float]:
            x0_r = max(0.0, 4.0 * ta - pad_x)
            x1_r = min(float(nw), 4.0 * (tb + 1) - pad_x)
            min_w = 0.36 * float(target_h)
            if x1_r - x0_r < min_w:
                cx_r = 0.5 * (x0_r + x1_r)
                x0_r = max(0.0, cx_r - 0.5 * min_w)
                x1_r = min(float(nw), x0_r + min_w)
                x0_r = max(0.0, x1_r - min_w)
            return float(first_x + x0_r / scale), float(first_x + max(x0_r + 2.0, x1_r) / scale)

        sure_val = float(min(98.0, mean_p * 100.0))
        if txt.startswith('-') and len(txt) > 1:
            if tokens and not tokens[-1][0].endswith('-'):
                pt, px0, px1, ps = tokens[-1]
                tokens[-1] = (pt + '-', px0, px1, ps)
            txt = txt.lstrip('-')
            while items and items[0][0] == '-':
                items = items[1:]
            if not txt or not items:
                return
            t0, t1 = items[0][1], items[-1][2]
        trail_hyph = txt.endswith('-') and len(txt) > 1
        core_txt = txt.rstrip('-') if trail_hyph else txt
        if '-' in core_txt:
            raw_chunks: list[list[tuple[str, int, int, float]]] = [[]]
            for it in items:
                if it[0] == '-':
                    if raw_chunks[-1]:
                        raw_chunks.append([])
                else:
                    raw_chunks[-1].append(it)
            raw_chunks = [c for c in raw_chunks if c]
            txt_parts = [p for p in core_txt.split('-') if p]
            if len(raw_chunks) == len(txt_parts) and len(txt_parts) >= 2:
                for pi, (part_s, ch_items) in enumerate(zip(txt_parts, raw_chunks)):
                    px0, px1 = _span_to_x(ch_items[0][1], ch_items[-1][2])
                    tok_s = part_s + ('-' if (pi < len(txt_parts) - 1 or trail_hyph) else '')
                    tokens.append((tok_s, px0, px1, sure_val))
                return
        x0_page, x1_page = _span_to_x(t0, t1)
        tokens.append((txt, x0_page, x1_page, sure_val))

    for em in emissions:
        if em[0] == ' ':
            _flush(cur)
            cur = []
        else:
            cur.append(em)
    _flush(cur)
    return tokens
