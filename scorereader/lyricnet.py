"""Pure-NumPy offline handwritten lyric OCR model (Conv-ResNet + 2-Layer BiGRU + CTC).

Zero PyTorch at runtime; honors SCOREREADER_HEADNET=off and SCOREREADER_LYRICNET=off cleanly.
Returns Tesseract-compatible (text, x0, x1, sure) tuples so ocr.read_rows() can evaluate it
alongside standard Tesseract candidates and apply full liturgical lexicon & hyphenation mending.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

ALPHABET = " -'abcdefghijklmnopqrstuvwxyz"
BLANK = 0
NUM_CLASSES = len(ALPHABET) + 1  # 30 classes: 0=blank, 1..29=ALPHABET
WEIGHTS_PATH = Path(__file__).resolve().parent / 'lyricnet.npz'

_CACHE: dict[str, object] = {'key': None, 'weights': None}


def load_weights(path: Path | None = None) -> dict[str, np.ndarray] | None:
    """Loads pure-NumPy LyricNet weights lazily; returns None when disabled or missing."""
    hn = os.environ.get('SCOREREADER_HEADNET', '').strip().lower()
    ln = os.environ.get('SCOREREADER_LYRICNET', '').strip().lower()
    if hn in ('0', 'off', 'false', 'no') or ln in ('0', 'off', 'false', 'no'):
        return None
    target = Path(path) if path is not None else WEIGHTS_PATH
    key = str(target)
    if _CACHE['key'] != key:
        if not target.exists():
            _CACHE['key'] = key
            _CACHE['weights'] = None
        else:
            raw = np.load(target)
            _CACHE['key'] = key
            _CACHE['weights'] = {k: raw[k].astype(np.float32) for k in raw.files}
    return _CACHE['weights']  # type: ignore[return-value]


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: tuple[int, int] = (1, 1)) -> np.ndarray:
    """Vectorized 2D convolution (C_in, H, W) -> (C_out, H_out, W_out) via sliding_window_view + BLAS GEMM."""
    c_in, h, wd = x.shape
    c_out, _, kh, kw = w.shape
    ph, pw = pad
    if ph > 0 or pw > 0:
        xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw)), mode='constant')
    else:
        xp = x
    # sliding_window_view over (H, W) -> (c_in, ho, wo, kh, kw)
    cols = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(1, 2))
    ho, wo = cols.shape[1], cols.shape[2]
    # Reshape to (c_in * kh * kw, ho * wo)
    mat = np.transpose(cols, (0, 3, 4, 1, 2)).reshape(c_in * kh * kw, ho * wo)
    w_mat = w.reshape(c_out, c_in * kh * kw)
    out = (w_mat @ mat + b[:, None]).reshape(c_out, ho, wo)
    return out


def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 1x1 2D convolution (C_in, H, W) -> (C_out, H, W)."""
    c_in, h, wd = x.shape
    c_out = w.shape[0]
    return (w.reshape(c_out, c_in) @ x.reshape(c_in, h * wd) + b[:, None]).reshape(c_out, h, wd)


def _maxpool2d(x: np.ndarray, kh: int, kw: int) -> np.ndarray:
    c, h, w = x.shape
    h2 = (h // kh) * kh
    w2 = (w // kw) * kw
    return x[:, :h2, :w2].reshape(c, h2 // kh, kh, w2 // kw, kw).max(axis=(2, 4))


def _gru_dir(x: np.ndarray, w_ih: np.ndarray, b_ih: np.ndarray,
             w_hh: np.ndarray, b_hh: np.ndarray, reverse: bool = False) -> np.ndarray:
    """Single-direction PyTorch-compatible GRU in pure NumPy: x (T, C_in) -> out (T, H)."""
    t_len = x.shape[0]
    h_dim = w_hh.shape[1]
    seq = x[::-1] if reverse else x
    gx = seq @ w_ih.T + b_ih  # (T, 3*H) vectorized BLAS GEMM
    w_hh_t = np.ascontiguousarray(w_hh.T)
    h = np.zeros(h_dim, dtype=np.float32)
    out = np.empty((t_len, h_dim), dtype=np.float32)
    h2 = 2 * h_dim
    for t in range(t_len):
        gh = h @ w_hh_t + b_hh
        r = 1.0 / (1.0 + np.exp(-np.clip(gx[t, :h_dim] + gh[:h_dim], -30.0, 30.0)))
        z = 1.0 / (1.0 + np.exp(-np.clip(gx[t, h_dim:h2] + gh[h_dim:h2], -30.0, 30.0)))
        n = np.tanh(gx[t, h2:] + r * gh[h2:])
        h = (1.0 - z) * n + z * h
        out[t] = h
    return out[::-1] if reverse else out


def _res2d(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    h = np.maximum(0.0, _conv2d(x, weights[f'{prefix}_c1_w'], weights[f'{prefix}_c1_b'], (1, 1)))
    h = _conv2d(h, weights[f'{prefix}_c2_w'], weights[f'{prefix}_c2_b'], (1, 1))
    skip = _conv1x1(x, weights[f'{prefix}_sk_w'], weights[f'{prefix}_sk_b'])
    return np.maximum(0.0, h + skip)


def forward_logits(crop_h32: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Runs pure-NumPy Conv-ResNet + 2-layer BiGRU on a (32, W) grayscale strip. Returns (T, 30) logits."""
    h, w = crop_h32.shape[:2]
    assert h == 32, f'expected H=32, got {h}'
    w_pad = ((w + 3) // 4) * 4
    arr = (255.0 - crop_h32.astype(np.float32)) / 255.0
    if w_pad > w:
        arr = np.pad(arr, ((0, 0), (0, w_pad - w)), mode='constant')
    x = arr[None, :, :]  # (1, 32, w_pad)
    x = np.maximum(0.0, _conv2d(x, weights['stem_w'], weights['stem_b'], (1, 1)))
    x = _maxpool2d(x, 2, 2)               # (32, 16, w_pad/2)
    x = _res2d(x, weights, 'res2')
    x = _maxpool2d(x, 2, 2)               # (64, 8, w_pad/4)
    x = _res2d(x, weights, 'res3')
    x = _maxpool2d(x, 2, 1)               # (128, 4, w_pad/4)
    x = _res2d(x, weights, 'res4')
    x = _maxpool2d(x, 2, 1)               # (192, 2, w_pad/4)
    x = np.maximum(0.0, _conv2d(x, weights['col_w'], weights['col_b'], (0, 1)))  # (192, 1, T)
    seq = np.ascontiguousarray(x[:, 0, :].T)  # (T, 192)
    for layer_i in range(2):
        fwd = _gru_dir(seq, weights[f'gru{layer_i}_f_wih'], weights[f'gru{layer_i}_f_bih'],
                       weights[f'gru{layer_i}_f_whh'], weights[f'gru{layer_i}_f_bhh'], reverse=False)
        bwd = _gru_dir(seq, weights[f'gru{layer_i}_b_wih'], weights[f'gru{layer_i}_b_bih'],
                       weights[f'gru{layer_i}_b_whh'], weights[f'gru{layer_i}_b_bhh'], reverse=True)
        seq = np.concatenate((fwd, bwd), axis=1)  # (T, 384)
    logits = seq @ weights['head_w'].T + weights['head_b'][None, :]  # (T, 30)
    return logits


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def _beam_decode_span(logp: np.ndarray, beam_w: int = 8) -> list[tuple[str, float]]:
    """Fast CTC prefix beam search on a short word span (T_span, 30). Returns sorted [(text, logp)]."""
    # State maps prefix string -> (p_blank, p_nonblank) in log-space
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
        # Prune per frame to top-6 classes for speed
        top_idx = np.argpartition(row, -6)[-6:]
        nxt: dict[str, tuple[float, float]] = {}
        for pref, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            # Blank transition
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
                    # Same char: extending non-blank stays on pref; extending blank appends ch
                    cb, cnb = nxt.get(pref, (neg_inf, neg_inf))
                    nxt[pref] = (cb, _lse(cnb, pnb + lp_c))
                    npref = pref + ch
                    cb2, cnb2 = nxt.get(npref, (neg_inf, neg_inf))
                    nxt[npref] = (cb2, _lse(cnb2, pb + lp_c))
                else:
                    npref = pref + ch
                    cb2, cnb2 = nxt.get(npref, (neg_inf, neg_inf))
                    nxt[npref] = (cb2, _lse(cnb2, ptot + lp_c))
        # Keep top beam_w prefixes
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
    """Reads a single grayscale lyric row strip with pure-NumPy LyricNet.

    Returns Tesseract-compatible [(text, x0, x1, sure), ...] in original page x-coordinates.
    """
    w_net = weights if weights is not None else load_weights()
    if w_net is None or crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 12:
        return []
    orig_h, orig_w = crop.shape[:2]
    scale = 32.0 / float(orig_h)
    nw = max(16, min(1400, int(round(orig_w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    img32 = cv2.resize(crop, (nw, 32), interpolation=interp)
    # Add small white margin on left/right (8px) so edge characters aren't clipped
    pad_x = 8
    img32 = cv2.copyMakeBorder(img32, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
    logits = forward_logits(img32, w_net)
    logp = _log_softmax(logits)
    probs = np.exp(logp)
    best_ids = np.argmax(logp, axis=1)

    # Collapse CTC path preserving character frame spans: [(char, t0, t1, peak_prob)]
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

    # Group non-space characters into word tokens with exact frame spans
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
        # Optional lexicon-guided CTC prefix beam search when greedy token is OOV or low-confidence
        if known is not None and (t1 - t0 + 1) <= 48:
            alpha = ''.join(c for c in raw_txt if c.isalpha())
            if alpha and (alpha not in known or mean_p < 0.85):
                s0 = max(0, t0 - 1)
                s1 = min(logp.shape[0], t1 + 2)
                cands = _beam_decode_span(logp[s0:s1], beam_w=8)
                if cands:
                    top_lp = cands[0][1]
                    for cand_s, lp in cands:
                        cs = cand_s.strip()
                        if not cs or ' ' in cs:
                            continue
                        ca = ''.join(c for c in cs if c.isalpha())
                        if ca and ca in known and (top_lp - lp) <= 2.8:
                            txt = cs
                            mean_p = max(mean_p, 0.78)
                            break
        # Map frame coordinates back to original page x coordinates
        # Frame t covers resized pixels [4*t .. 4*(t+1)], minus pad_x
        x0_res = max(0.0, 4.0 * t0 - pad_x)
        x1_res = min(float(nw), 4.0 * (t1 + 1) - pad_x)
        x0_page = first_x + x0_res / scale
        x1_page = first_x + max(x0_res + 2.0, x1_res) / scale
        tokens.append((txt, float(x0_page), float(x1_page), float(min(98.0, mean_p * 100.0))))

    for em in emissions:
        if em[0] == ' ':
            _flush(cur)
            cur = []
        else:
            cur.append(em)
    _flush(cur)
    return tokens
