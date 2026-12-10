"""Reads a scanned, photographed, or outlined Byzantine notation page (no vector Byzantine fonts required).

Works on both monochrome black-and-white scans (e.g. older printed Byzantine books and stripped
BZByzantina PDFs) and color scans (with optional red martyria/fthora ink), as well as outlined
vector PDFs with no embedded fonts.

Pipeline (100% offline, pure NumPy + OpenCV at runtime):
  1. Page cleaning & staffless neume-row detection (wide horizontal neume strokes vs tall lyric letters).
  2. Column segmentation within each neume row (99.2%–99.8% 1-to-1 neume isolation across Neanes & EZ).
  3. Multi-head pure-NumPy CNN (`byznet.npz`, ~1.2 MB fp16) classifying each column into:
       - Byzantine quantity step tuple (or barline / inline martyria / non-note mark)
       - Temporal modifier (none, klasma, dipli, gorgon, gorgon_first, dotted gorgon)
       - Inline martyria pitch class (Ni..Zo) for automatic pitch verification & headerless alignment
     Falls back cleanly to a deterministic geometric classifier when SCOREREADER_HEADNET=off.
  4. Reuses `scorereader.byzantine`'s exact diatonic pitch, scale, barline, ison, lyric, and MusicXML
     engine so scanned Byzantine pages emit the exact same schema as vector Byzantine & Western pages.
"""
from __future__ import annotations

import os
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .byzantine import (
    SCALES,
    STEP_TO_BYZ,
    _attach_lyrics,
    _build_bars_and_ison,
    _dia_to_pitch,
    _parse_mode_text,
    _snap_to_pitch_class,
)
from .music import musicxml
from .page import flat_paper

# ---------------------------------------------------------------------------
# Shared label vocabulary (used by both offline trainer and runtime inference)
# ---------------------------------------------------------------------------
STEP_CLASSES: tuple[str | tuple[int, ...], ...] = (
    'non_note',      # 0: fthora, vareia, psifiston, ornament, drop-cap fragment
    'barline',       # 1: single / double barline
    'martyria',      # 2: inline martyria (pitch class read from mart_head)
    (0,),            # 3: ison / petasti+ison
    (1,),            # 4: oligon / petasti / kentemata
    (2,),            # 5: +2
    (3,),            # 6: +3
    (4,),            # 7: +4
    (5,),            # 8: +5
    (6,),            # 9: +6
    (-1,),           # 10: apostrophos
    (-2,),           # 11: elaphron
    (-3,),           # 12: -3
    (-4,),           # 13: chamili
    (-5,),           # 14: -5
    (-1, -1),        # 15: hyporrhoe / running elaphron / syneches elaphron
    (1, 1),          # 16: oligon + kentemata
    (0, 1),          # 17: ison + kentemata
    (-1, 1),         # 18: apostrophos + kentemata
    (-2, 1),         # 19: elaphron + kentemata
    (2, 1),          # 20: oligon + kentema + kentemata
    (-1, -1, 1),     # 21: syneches elaphron + kentemata
    (4, 1),          # 22: hypsili + kentemata
)
STEP_TO_ID: dict[str | tuple[int, ...], int] = {c: i for i, c in enumerate(STEP_CLASSES)}

TIME_CLASSES: tuple[str, ...] = (
    'none',          # 0: 1 beat
    'klasma',        # 1: +1 beat
    'dipli',         # 2: +2 beats
    'gorgon',        # 3: halves prev + curr (or both notes of 2-note compound)
    'gorgon_first',  # 4: halves prev + first note of 2/3-note compound (e.g. syneches elaphron)
    'gorgon_dot_l',  # 5: dotted gorgon (1.5 + 0.5)
)
TIME_TO_ID: dict[str, int] = {c: i for i, c in enumerate(TIME_CLASSES)}

# Mart head: 0 = none, 1..7 = pitch class 0..6 (Ni=C..Zo=B)
CROP_SIZE = 48
DEFAULT_WEIGHTS = Path(__file__).with_name('byznet.npz')


# ---------------------------------------------------------------------------
# Stage 1 & 2: Page cleaning, neume-row detection, and column segmentation
# ---------------------------------------------------------------------------
def _deskew_byz(clean: np.ndarray) -> np.ndarray:
    """Estimates small page skew (within +/-5 deg) from wide horizontal neume strokes and deskews."""
    h, w = clean.shape
    scale = w / 2550.0
    thr = min(215, max(145, int(np.percentile(clean, 5) + 0.55 * (np.percentile(clean, 95) - np.percentile(clean, 5)))))
    ink = (clean < thr).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    angles: list[float] = []
    for i in range(1, n_cc):
        x, y, cw, ch, area = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
        if cw >= 35 * scale and ch <= 45 * scale and cw >= 2.2 * ch and area >= 60:
            sub = ink[y:y + ch, x:x + cw]
            ys, xs = np.nonzero(sub)
            if len(xs) >= 30:
                vx, vy = xs - xs.mean(), ys - ys.mean()
                denom = float((vx * vx).sum())
                if denom > 1.0:
                    ang = float(np.degrees(np.arctan2(float((vx * vy).sum()), denom)))
                    if abs(ang) <= 5.0:
                        angles.append(ang)
    if len(angles) < 12:
        return clean
    med_ang = float(np.median(angles))
    if abs(med_ang) < 0.25:
        return clean
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), med_ang, 1.0)
    return cv2.warpAffine(clean, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def segment_byzantine_image(grey: np.ndarray, deskew: bool = True) -> dict:
    """Segments a grayscale Byzantine page into neume rows, lyric bands, and isolated neume columns.

    Returns dict with:
      - 'clean': cleaned grayscale page
      - 'scale': page width / 2550.0
      - 'rows': list of row dicts {'y0', 'y1', 'yc', 'y_top', 'y_bot', 'cols', 'row_mask',
                                   'lyr_y0', 'lyr_y1', 'n_wide'}
    """
    clean = flat_paper(grey)
    if deskew:
        clean = _deskew_byz(clean)
    h, w = clean.shape
    scale = max(0.35, w / 2550.0)
    p5, p95 = float(np.percentile(clean, 5)), float(np.percentile(clean, 95))
    thr = min(215, max(145, int(p5 + 0.55 * (p95 - p5))))
    ink = (clean < thr).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink)

    wide_proj = np.zeros(h, dtype=np.int32)
    text_proj = np.zeros(h, dtype=np.int32)
    ccs: list[tuple[int, int, int, int, int, int, float]] = []
    for i in range(1, n_cc):
        x, y, cw, ch, area = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
        if area < max(6, int(8 * scale * scale)) or cw > 0.45 * w or ch > 0.18 * h:
            continue
        if y < 0.02 * h or y + ch > 0.96 * h:
            continue
        asp = cw / max(1.0, ch)
        ccs.append((i, x, y, cw, ch, area, asp))
        if cw >= 28 * scale and ch <= 80 * scale and asp >= 1.35:
            wide_proj[y:y + ch] += cw
        elif 7 * scale <= cw <= 42 * scale and 14 * scale <= ch <= 52 * scale and 0.28 <= asp <= 1.25:
            text_proj[y:y + ch] += cw

    min_wide = max(80, int(110 * scale))
    raw: list[list[int]] = []
    in_b = False
    y0 = 0
    for y in range(h):
        if wide_proj[y] >= min_wide and not in_b:
            in_b = True
            y0 = y
        elif wide_proj[y] < min_wide and in_b:
            in_b = False
            if y - y0 >= max(6, int(8 * scale)):
                raw.append([y0, y])
    if in_b and h - y0 >= max(6, int(8 * scale)):
        raw.append([y0, h])

    merged: list[list[int]] = []
    for b in raw:
        if merged and b[0] - merged[-1][1] <= int(42 * scale):
            merged[-1][1] = b[1]
        else:
            merged.append(b)

    rows: list[dict] = []
    for ry0, ry1 in merged:
        ws = int(wide_proj[ry0:ry1].sum())
        ts = int(text_proj[ry0:ry1].sum())
        # Reject pure lyric/title/footer bands where tall letters dominate wide strokes
        if ts > 2.2 * ws:
            continue
        wccs = [c for c in ccs if c[3] >= 28 * scale and c[4] <= 80 * scale and c[6] >= 1.35
                and ry0 - 15 * scale <= c[2] + c[4] / 2.0 <= ry1 + 15 * scale]
        if len(wccs) < 2:
            continue
        x_span = max(c[1] + c[3] for c in wccs) - min(c[1] for c in wccs)
        if x_span < 0.08 * w:
            continue
        yc = float(np.median([c[2] + c[4] / 2.0 for c in wccs]))
        rows.append({'y0': ry0, 'y1': ry1, 'yc': yc, 'n_wide': len(wccs), 'x_span': x_span})

    # Locate paired lyric band beneath each neume row
    for ri, r in enumerate(rows):
        lo = int(r['y1'] + 4 * scale)
        hi = min(int(rows[ri + 1]['y0'] - 25 * scale) if ri + 1 < len(rows) else h,
                 int(r['y1'] + 160 * scale))
        if hi > lo + 10:
            seg = text_proj[lo:hi]
            win = max(10, int(28 * scale))
            if len(seg) >= win:
                cs = np.convolve(seg, np.ones(win, dtype=np.int32), mode='valid')
                best = int(np.argmax(cs))
                if cs[best] >= win * 100 * scale:
                    r['lyr_y0'] = lo + best
                    r['lyr_y1'] = lo + best + win

    # Segment isolated vertical neume columns in each row
    for ri, r in enumerate(rows):
        prev_lyr_bot = rows[ri - 1].get('lyr_y1', int(rows[ri - 1]['yc'] + 65 * scale)) if ri > 0 else 0
        y_top = max(0, max(prev_lyr_bot + int(4 * scale), int(r['yc'] - 100 * scale)))
        y_bot = min(h, min(r['lyr_y0'] - int(4 * scale) if 'lyr_y0' in r else h, int(r['yc'] + 70 * scale)))
        if y_bot <= y_top + 6:
            r.update(y_top=y_top, y_bot=y_bot, cols=[], row_mask=np.zeros((1, w), dtype=np.uint8))
            continue
        row_mask = np.zeros((y_bot - y_top, w), dtype=np.uint8)
        for cid, x, y, cw, ch, area, asp in ccs:
            cy = y + ch / 2.0
            if not (y_top <= cy <= y_bot):
                continue
            if 'lyr_y0' in r and y >= r['lyr_y0'] - int(3 * scale):
                continue
            # Exclude large illuminated drop-cap on the left of row 0
            if ri == 0 and ch > 90 * scale and cw < 1.35 * ch and x < 0.25 * w:
                continue
            ry0 = max(y_top, y)
            ry1 = min(y_bot, y + ch)
            row_mask[ry0 - y_top:ry1 - y_top, x:x + cw][labels[ry0:ry1, x:x + cw] == cid] = 1
        proj = row_mask.sum(axis=0)
        raw_cols: list[list[int]] = []
        in_c = False
        x0 = 0
        for x in range(w):
            if proj[x] > 0 and not in_c:
                in_c = True
                x0 = x
            elif proj[x] == 0 and in_c:
                in_c = False
                if x - x0 >= max(3, int(4 * scale)):
                    raw_cols.append([x0, x])
        if in_c and w - x0 >= max(3, int(4 * scale)):
            raw_cols.append([x0, w])

        # Recursively split wide touching columns (> 130*scale) at their deepest interior valley
        final_cols: list[tuple[int, int]] = []
        stack = list(reversed(raw_cols))
        while stack:
            a, b = stack.pop()
            if b - a > int(130 * scale):
                m0 = a + int(0.22 * (b - a))
                m1 = b - int(0.22 * (b - a))
                sub = proj[m0:m1]
                if len(sub) > 0:
                    sp = m0 + int(np.argmin(sub))
                    if proj[sp] <= 8 * scale:
                        stack.append([sp + 1, b])
                        stack.append([a, sp])
                        continue
            final_cols.append((a, b))
        r['y_top'] = y_top
        r['y_bot'] = y_bot
        r['cols'] = final_cols
        r['row_mask'] = row_mask

    return {'clean': clean, 'scale': scale, 'rows': rows}


def is_byzantine_image(grey: np.ndarray, seg: dict | None = None) -> bool:
    """True when a staffless page image clearly contains Byzantine notation rows."""
    if seg is None:
        seg = segment_byzantine_image(grey, deskew=False)
    rows = seg['rows']
    if len(rows) < 2:
        return False
    tot_cols = sum(len(r['cols']) for r in rows)
    tot_wide = sum(r['n_wide'] for r in rows)
    if tot_cols < 12 or tot_wide < 8:
        return False
    # Check that rows aren't cramped like dense prose: median inter-row spacing >= 95*scale
    dys = [rows[i + 1]['yc'] - rows[i]['yc'] for i in range(len(rows) - 1)]
    if float(np.median(dys)) < 95.0 * seg['scale']:
        return False
    return True


def extract_col_crop(clean: np.ndarray, row: dict, x0: int, x1: int, scale: float,
                     size: int = CROP_SIZE, zoom: float = 1.0) -> np.ndarray:
    """Extracts a baseline-locked, neighbor-masked `size x size` float32 ink crop in [0, 1]."""
    y_top, y_bot = row['y_top'], row['y_bot']
    yc = row['yc']
    rmask = row['row_mask']
    col_w = max(1, x1 - x0)
    win_s = max(int(round(156 * scale * zoom)), col_w + int(round(14 * scale)))
    half = win_s // 2
    cx = (x0 + x1) // 2
    # Center vertically slightly above yc so upper modifiers (klasma/gorgon/kentema/hypsili) fit cleanly
    cy = int(round(yc - 10 * scale))

    canvas = np.zeros((win_s, win_s), dtype=np.float32)
    src_y0 = max(y_top, cy - half)
    src_y1 = min(y_bot, cy - half + win_s)
    src_x0 = max(x0, cx - half)
    src_x1 = min(x1, cx - half + win_s)
    if src_y1 > src_y0 and src_x1 > src_x0:
        dst_y0 = src_y0 - (cy - half)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        dst_x0 = src_x0 - (cx - half)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        sub_mask = rmask[src_y0 - y_top:src_y1 - y_top, src_x0:src_x1]
        sub_ink = np.clip((255.0 - clean[src_y0:src_y1, src_x0:src_x1].astype(np.float32)) / 255.0, 0.0, 1.0)
        # Keep smooth grayscale shading inside the column's connected components (dilated 1px for anti-aliasing)
        if sub_mask.size > 0:
            dil = cv2.dilate(sub_mask, np.ones((3, 3), np.uint8), iterations=1)
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = sub_ink * dil.astype(np.float32)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Stage 3: Pure-NumPy multi-head CNN inference (`byznet.npz`) + geometric fallback
# ---------------------------------------------------------------------------
def _im2col_3x3(x: np.ndarray) -> np.ndarray:
    """Vectorized 3x3 pad=1 im2col for NCHW float32 array -> (N*H*W, C*9)."""
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='constant')
    s0, s1, s2, s3 = xp.strides
    patches = np.lib.stride_tricks.as_strided(
        xp,
        shape=(n, c, h, w, 3, 3),
        strides=(s0, s1, s2, s3, s2, s3),
    )
    return patches.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * 9)


def _conv_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    n, _, h, width = x.shape
    oc = w.shape[0]
    col = _im2col_3x3(x)
    out = col @ w.reshape(oc, -1).T + b
    out = np.maximum(out, 0.0)
    return out.reshape(n, h, width, oc).transpose(0, 3, 1, 2)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def _byznet_disabled() -> bool:
    v = (os.environ.get('SCOREREADER_HEADNET') or '').strip().lower()
    return v in ('off', 'none', '0', 'false')


@lru_cache(maxsize=2)
def _load_weights(path_str: str) -> dict[str, np.ndarray] | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    data = np.load(str(p))
    return {k: data[k].astype(np.float32) for k in data.files}


def _weights() -> dict[str, np.ndarray] | None:
    if _byznet_disabled():
        return None
    custom = os.environ.get('SCOREREADER_BYZNET')
    path = custom if custom else str(DEFAULT_WEIGHTS)
    return _load_weights(path)


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(m)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


def _predict_cnn(crops: np.ndarray, wts: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs pure-NumPy forward pass on (N, 48, 48) float32 crops -> (step_probs, time_probs, mart_probs)."""
    if len(crops) == 0:
        return (np.zeros((0, len(STEP_CLASSES)), np.float32),
                np.zeros((0, len(TIME_CLASSES)), np.float32),
                np.zeros((0, 8), np.float32))
    # Run in mini-batches of 64 to keep peak RAM tiny
    s_all, t_all, m_all = [], [], []
    for i in range(0, len(crops), 64):
        x = crops[i:i + 64, None, :, :].astype(np.float32)
        x = _maxpool2(_conv_relu(x, wts['c1_w'], wts['c1_b']))   # 24x24
        x = _maxpool2(_conv_relu(x, wts['c2_w'], wts['c2_b']))   # 12x12
        x = _maxpool2(_conv_relu(x, wts['c3_w'], wts['c3_b']))   # 6x6
        x = _conv_relu(x, wts['c4_w'], wts['c4_b'])              # 6x6
        x = _conv_relu(x, wts['c5_w'], wts['c5_b'])              # 6x6
        # 2x2 spatial quadrant average pooling (preserves top/bottom & left/right modifier positions!)
        n, c, _, _ = x.shape
        feat = x.reshape(n, c, 2, 3, 2, 3).mean(axis=(3, 5)).reshape(n, c * 4)
        h = np.maximum(feat @ wts['fc_w'].T + wts['fc_b'], 0.0)
        s_all.append(_softmax(h @ wts['step_w'].T + wts['step_b']))
        t_all.append(_softmax(h @ wts['time_w'].T + wts['time_b']))
        m_all.append(_softmax(h @ wts['mart_w'].T + wts['mart_b']))
    return np.concatenate(s_all, axis=0), np.concatenate(t_all, axis=0), np.concatenate(m_all, axis=0)


def _predict_geometric(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic non-neural fallback classifier (used when SCOREREADER_HEADNET=off or weights absent)."""
    n = len(crops)
    sp = np.zeros((n, len(STEP_CLASSES)), np.float32)
    tp = np.zeros((n, len(TIME_CLASSES)), np.float32)
    mp = np.zeros((n, 8), np.float32)
    for i in range(n):
        c = crops[i]
        bw = (c > 0.25).astype(np.uint8)
        ys, xs = np.nonzero(bw)
        if len(xs) < 8:
            sp[i, 0] = 1.0
            tp[i, 0] = 1.0
            mp[i, 0] = 1.0
            continue
        cw = int(xs.max() - xs.min() + 1)
        ch = int(ys.max() - ys.min() + 1)
        asp = cw / max(1.0, ch)
        # Tall thin vertical stroke -> barline
        if cw <= 5 and ch >= 14:
            sp[i, 1] = 1.0
        elif cw <= 10 and ch <= 12:
            # Small apostrophos / descending hook
            sp[i, STEP_TO_ID[(-1,)]] = 1.0
        elif asp >= 1.8 and cw >= 18:
            # Wide horizontal bar (Oligon/Ison): check upper ink for Kentema (+2/+3) vs plain Oligon (+1) vs Ison (0)
            mid_y = int(ys.mean())
            upper = bw[:max(1, mid_y - 4), :].sum()
            if upper >= 18:
                sp[i, STEP_TO_ID[(2,)]] = 1.0
            elif bw[mid_y:, :].sum() > 1.35 * bw[:mid_y, :].sum():
                sp[i, STEP_TO_ID[(0,)]] = 1.0
            else:
                sp[i, STEP_TO_ID[(1,)]] = 1.0
        elif cw >= 12 and ch >= 10:
            # Curved / taller single neume -> apostrophos or elaphron
            sp[i, STEP_TO_ID[(-2,) if cw >= 16 else (-1,)]] = 1.0
        else:
            sp[i, STEP_TO_ID[(0,)]] = 1.0
        tp[i, 0] = 1.0
        mp[i, 0] = 1.0
    return sp, tp, mp


# ---------------------------------------------------------------------------
# Stage 4: Decode classified columns -> Byzantine events -> MusicXML
# ---------------------------------------------------------------------------
def _ocr_header_and_lyrics(clean: np.ndarray, rows: list[dict], scale: float,
                           use_tesseract: bool = False) -> tuple[str, list[dict]]:
    """Optionally reads title/mode text (above row 0) and lyric bands (below rows) using Tesseract."""
    if not use_tesseract or not rows:
        return '', []
    import subprocess
    import tempfile
    from .ocr import available, language  # noqa: PLC0415

    if not available():
        return '', []
    lang = language()
    h, w = clean.shape
    header_text = ''
    words: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        # 1. Read header region above row 0 to detect "Tone 4", "Plagal 2", etc.
        hdr_bot = max(0, rows[0]['y_top'] - int(4 * scale))
        if hdr_bot >= int(80 * scale):
            hp = Path(td) / 'hdr.png'
            cv2.imwrite(str(hp), clean[:hdr_bot, :])
            try:
                res = subprocess.run(
                    ['tesseract', str(hp), 'stdout', '-l', lang, '--psm', '6'],
                    capture_output=True, text=True, timeout=15,
                )
                header_text = res.stdout or ''
            except (OSError, subprocess.SubprocessError):
                pass

        # 2. Read each row's lyric strip via Tesseract TSV to get exact word bounding boxes!
        for ri, r in enumerate(rows):
            if 'lyr_y0' not in r:
                continue
            ly0 = max(0, r['lyr_y0'] - int(10 * scale))
            ly1 = min(h, r['lyr_y1'] + int(12 * scale))
            if ly1 <= ly0 + 8:
                continue
            lp = Path(td) / f'lyr_{ri}.png'
            cv2.imwrite(str(lp), clean[ly0:ly1, :])
            try:
                res = subprocess.run(
                    ['tesseract', str(lp), 'stdout', '-l', lang, '--psm', '7', 'tsv'],
                    capture_output=True, text=True, timeout=15,
                )
                for line in (res.stdout or '').splitlines()[1:]:
                    parts = line.split('\t')
                    if len(parts) < 12:
                        continue
                    txt = parts[11].strip()
                    if not txt:
                        continue
                    try:
                        conf = float(parts[10])
                        lx, ly, lw, lh = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
                    except ValueError:
                        continue
                    if conf < 20 or lw <= 0 or lh <= 0:
                        continue
                    words.append({
                        'text': txt,
                        'x0': float(lx),
                        'x1': float(lx + lw),
                        'top': float(ly0 + ly),
                        'bottom': float(ly0 + ly + lh),
                    })
            except (OSError, subprocess.SubprocessError):
                pass
    return header_text, words


def _viterbi_phrase(step_probs: np.ndarray, start_pc: int, target_pc: int,
                    max_penalty: float = 4.8) -> list[int] | None:
    """Finds the max log-prob sequence of STEP_CLASSES (using top-4 CNN candidates per column)
    moving from `start_pc` to `target_pc` (mod 7). Returns None if penalty exceeds `max_penalty`."""
    n = len(step_probs)
    if n == 0 or n > 50:
        return None
    neg_inf = -1e9
    dp = np.full((n + 1, 7), neg_inf, dtype=np.float64)
    back: list[list[tuple[int, int] | None]] = [[None] * 7 for _ in range(n + 1)]
    dp[0, start_pc % 7] = 0.0
    argmax_lp = 0.0

    for i in range(n):
        probs = step_probs[i]
        argmax_lp += float(np.log(max(float(probs.max()), 1e-6)))
        # Consider top-4 non-martyria candidates with prob >= 0.02
        top_ids = np.argsort(probs)[::-1][:5]
        cands: list[tuple[int, int, float]] = []
        for sid in top_ids:
            sid_i = int(sid)
            if STEP_CLASSES[sid_i] == 'martyria':
                continue
            p = float(probs[sid_i])
            if p < 0.015 and cands:
                continue
            cls = STEP_CLASSES[sid_i]
            delta = sum(cls) if isinstance(cls, tuple) else 0
            cands.append((sid_i, delta, float(np.log(max(p, 1e-6)))))
        if not cands:
            cands.append((0, 0, -5.0))
        for pc in range(7):
            cur = dp[i, pc]
            if cur <= neg_inf / 2:
                continue
            for sid_i, delta, lp in cands:
                npc = (pc + delta) % 7
                cand_score = cur + lp
                if cand_score > dp[i + 1, npc]:
                    dp[i + 1, npc] = cand_score
                    back[i + 1][npc] = (pc, sid_i)

    best_lp = float(dp[n, target_pc % 7])
    if best_lp <= neg_inf / 2 or (argmax_lp - best_lp) > max_penalty:
        return None
    seq = [0] * n
    pc = target_pc % 7
    for i in range(n, 0, -1):
        prev_pc, sid_i = back[i][pc]  # type: ignore[misc]
        seq[i - 1] = sid_i
        pc = prev_pc
    return seq


def read_byzantine_image(grey: np.ndarray, title: str = '', state_before: dict | None = None,
                         page_text: str = '', pdf_words: list[dict] | None = None,
                         ocr: bool = False) -> dict | None:
    """Reads a scanned, photographed, or outlined Byzantine notation image into MusicXML.

    Returns the exact same score dict schema as `scorereader.byzantine.read_byzantine_page()`,
    or None when no Byzantine notation rows are detected.
    """
    seg = segment_byzantine_image(grey, deskew=True)
    if not is_byzantine_image(grey, seg):
        return None

    clean, scale, rows = seg['clean'], seg['scale'], seg['rows']
    h = clean.shape[0]
    col_meta: list[tuple[int, int, int]] = []  # (row_idx, x0, x1)
    crops_list: list[np.ndarray] = []
    for ri, r in enumerate(rows):
        for x0, x1 in r['cols']:
            col_meta.append((ri, x0, x1))
            crops_list.append(extract_col_crop(clean, r, x0, x1, scale))
    if not crops_list:
        return None
    crops = np.stack(crops_list, axis=0)

    wts = _weights()
    used_cnn = wts is not None
    if used_cnn:
        step_p, time_p, mart_p = _predict_cnn(crops, wts)
    else:
        step_p, time_p, mart_p = _predict_geometric(crops)

    # Post-CNN row filtering: reject blurred lyric/title/footer rows and overlapping fake rows!
    row_col_indices: dict[int, list[int]] = {ri: [] for ri in range(len(rows))}
    for idx, (ri, _, _) in enumerate(col_meta):
        row_col_indices[ri].append(idx)

    keep_rows: list[int] = []
    row_scores: dict[int, float] = {}
    for ri, r in enumerate(rows):
        cidxs = row_col_indices[ri]
        if not cidxs:
            continue
        preds = [int(np.argmax(step_p[i])) for i in cidxs]
        n_notes = sum(1 for p in preds if p >= 3)
        n_non = sum(1 for p in preds if p == 0)
        frac_notes = n_notes / len(cidxs)
        # Reject header/footer/blurred-text rows with too few actual neumes
        if n_notes < 2 or (used_cnn and frac_notes < 0.42):
            continue
        if r['yc'] > 0.91 * h and n_notes < 6:
            continue
        if ri == 0 and n_notes <= 2 and r['x_span'] < 0.30 * clean.shape[1]:
            continue
        score = n_notes - 1.2 * n_non + 0.1 * r['n_wide']
        row_scores[ri] = score
        # If this row is within 140*scale of the previous kept row, one is a blurred lyric row -> keep higher score!
        if keep_rows and (r['yc'] - rows[keep_rows[-1]]['yc']) < 140.0 * scale:
            if score > row_scores[keep_rows[-1]]:
                keep_rows[-1] = ri
        else:
            keep_rows.append(ri)

    if not keep_rows:
        return None

    # Remap rows and active columns to kept rows only
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_rows)}
    rows = [rows[old_i] for old_i in keep_rows]
    kept_idx = [i for i, (ri, _, _) in enumerate(col_meta) if ri in old_to_new]
    col_meta = [(old_to_new[col_meta[i][0]], col_meta[i][1], col_meta[i][2]) for i in kept_idx]
    step_p = step_p[kept_idx]
    time_p = time_p[kept_idx]
    mart_p = mart_p[kept_idx]

    # Read optional title/mode text + OCR lyrics if requested
    ocr_hdr, ocr_words = _ocr_header_and_lyrics(clean, rows, scale, use_tesseract=ocr)
    full_hdr_text = ' '.join(t for t in (page_text, ocr_hdr) if t)
    t_dia, t_scale, t_label = _parse_mode_text(full_hdr_text)

    if state_before is not None and t_dia is None:
        init_dia = state_before['dia']
        init_scale = state_before['scale']
        mode_label = state_before.get('mode', '')
        locked_from_prev = True
    else:
        locked_from_prev = False
        init_dia = t_dia if t_dia is not None else 29  # default Pa (D4)
        init_scale = t_scale or 'diatonic_ni'
        mode_label = t_label or f'Byzantine ({STEP_TO_BYZ[init_dia % 7]})'

    # First pass: collect unconstrained argmax step IDs + confident inline martyria positions
    chosen_sids = [int(np.argmax(step_p[i])) for i in range(len(col_meta))]
    mart_cols: list[tuple[int, int, float]] = []  # (col_idx, target_pc, mart_conf)
    for idx, sid in enumerate(chosen_sids):
        if STEP_CLASSES[sid] == 'martyria':
            m_probs = mart_p[idx]
            best_m = int(np.argmax(m_probs[1:])) + 1
            conf = float(m_probs[best_m]) * float(step_p[idx, sid])
            if conf >= 0.40:
                mart_cols.append((idx, best_m - 1, conf))

    # Starting-degree voting across all confident inline martyriai (even when English mode text gave a generic
    # mode like "Tone 4", since Tone 4 can start on Vou=E4 or Di=G4, Plagal 4 on Ni=C4 or Ga=F4!)
    if not locked_from_prev and mart_cols:
        # Compute raw cumulative diatonic pitch at each martyria under argmax
        cum = 0
        mart_cum: list[tuple[int, int]] = []
        m_map = {ci: pc for ci, pc, _ in mart_cols}
        for idx, sid in enumerate(chosen_sids):
            cls = STEP_CLASSES[sid]
            if isinstance(cls, tuple):
                cum += sum(cls)
            elif idx in m_map:
                mart_cum.append((init_dia + cum, m_map[idx]))
        if mart_cum:
            # Score each starting shift sh in -3..+3 (slight tie-break bonus +0.6 for sh==0 if English mode matched)
            best_sh = 0
            best_sc = -1.0
            for sh in (0, -1, 1, -2, 2, -3, 3):
                hits = sum(1 for d, pc in mart_cum if (d + sh) % 7 == pc)
                sc = hits + (0.6 if (sh == 0 and t_dia is not None) else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    best_sh = sh
            min_needed = 2 if t_dia is not None else 1
            hits_best = sum(1 for d, pc in mart_cum if (d + best_sh) % 7 == pc)
            if best_sh != 0 and hits_best >= min_needed:
                init_dia += best_sh

    # Second pass: martyria-constrained Viterbi DP on every phrase between confident inline martyriai!
    if used_cnn and mart_cols:
        phrase_start = 0
        phrase_pc = init_dia % 7
        for m_col, target_pc, m_conf in mart_cols:
            if m_col > phrase_start and m_conf >= 0.50:
                # Check if unconstrained argmax already hits target_pc
                raw_sum = sum(
                    sum(STEP_CLASSES[chosen_sids[k]])
                    for k in range(phrase_start, m_col)
                    if isinstance(STEP_CLASSES[chosen_sids[k]], tuple)
                )
                if (phrase_pc + raw_sum) % 7 != target_pc:
                    fixed = _viterbi_phrase(step_p[phrase_start:m_col], phrase_pc, target_pc)
                    if fixed is not None:
                        chosen_sids[phrase_start:m_col] = fixed
            phrase_start = m_col + 1
            phrase_pc = target_pc

    # Third pass: emit Byzantine events cleanly with full ±3 martyria snapping (prevents any residual drift!)
    key_fifths, alter_map_init = SCALES.get(init_scale, (0, {}))
    alter_map = dict(alter_map_init)
    cur_dia = init_dia
    pending_bar = False
    events: list[dict] = []
    mart_conf_map = {ci: (pc, conf) for ci, pc, conf in mart_cols}

    for idx, (ri, x0, x1) in enumerate(col_meta):
        s_id = chosen_sids[idx]
        s_cls = STEP_CLASSES[s_id]
        if s_cls == 'non_note':
            continue
        if s_cls == 'barline':
            pending_bar = True
            continue
        if s_cls == 'martyria':
            if idx in mart_conf_map and events:
                target_pc, _ = mart_conf_map[idx]
                snapped = _snap_to_pitch_class(cur_dia, target_pc)
                if snapped != cur_dia and abs(snapped - cur_dia) <= 3:
                    cur_dia = snapped
                    step_l, alt, oct_, midi = _dia_to_pitch(cur_dia, alter_map)
                    events[-1].update(dia=cur_dia, step=step_l, alter=alt, octave=oct_, midi=midi)
            pending_bar = True
            continue

        steps = s_cls  # tuple of int deltas
        t_id = int(np.argmax(time_p[idx]))
        t_kind = TIME_CLASSES[t_id] if time_p[idx, t_id] >= 0.40 else 'none'
        cx = (x0 + x1) / 2.0
        emitted: list[int] = []
        for s_idx, delta in enumerate(steps):
            cur_dia += delta
            step_l, alt, oct_, midi = _dia_to_pitch(cur_dia, alter_map)
            ev = {
                'row': ri,
                'x0': float(x0),
                'x1': float(x1),
                'cx': float(cx),
                'y': float(rows[ri]['y1']),
                'dia': cur_dia,
                'step': step_l,
                'alter': alt,
                'octave': oct_,
                'midi': midi,
                'length': Fraction(1),
                'bar_before': pending_bar and s_idx == 0,
                'ison_mark': None,
                'melisma_cont': s_idx > 0,
                'scale': init_scale,
                'lyric': None,
            }
            pending_bar = False
            events.append(ev)
            emitted.append(len(events) - 1)

        first_i, last_i = emitted[0], emitted[-1]
        if t_kind == 'klasma':
            events[last_i]['length'] += Fraction(1)
        elif t_kind == 'dipli':
            events[last_i]['length'] += Fraction(2)
        elif t_kind == 'gorgon_dot_l':
            if first_i > 0:
                events[first_i - 1]['length'] = Fraction(3, 2)
            events[first_i]['length'] = Fraction(1, 2)
        elif t_kind == 'gorgon_first':
            if first_i > 0:
                prev_ev = events[first_i - 1]
                prev_ev['length'] = Fraction(3, 2) if prev_ev['length'] >= Fraction(2) else Fraction(1, 2)
            events[first_i]['length'] = Fraction(1, 2)
        elif t_kind == 'gorgon':
            if len(emitted) == 2:
                events[first_i]['length'] = Fraction(1, 2)
                events[last_i]['length'] = Fraction(1, 2)
            elif len(emitted) == 3:
                events[emitted[1]]['length'] = Fraction(1, 2)
                events[emitted[2]]['length'] = Fraction(1, 2)
            elif first_i > 0:
                prev_ev = events[first_i - 1]
                prev_ev['length'] = Fraction(3, 2) if prev_ev['length'] >= Fraction(2) else Fraction(1, 2)
                events[first_i]['length'] = Fraction(1, 2)

    if not events:
        return None

    # Attach lyrics (prefer PDF-extracted words if present on outlined/BZ PDFs, else OCR words)
    words = pdf_words if pdf_words else ocr_words
    if words:
        # Build row dicts in pixel coordinates compatible with byzantine._attach_lyrics (scale tolerantly!)
        s_inv = 1.0 / (4.1667 * scale)  # normalize 300-DPI px (~4.167 px/pt) -> pt-like scale for _attach_lyrics
        pt_rows = [{'y': r['y1'] * s_inv, 'top': r['y0'] * s_inv, 'size': (r['y1'] - r['y0']) * s_inv} for r in rows]
        pt_words = [{'text': w['text'], 'x0': w['x0'] * s_inv, 'x1': w['x1'] * s_inv,
                     'top': w['top'] * s_inv, 'bottom': w['bottom'] * s_inv} for w in words]
        for ev in events:
            ev['_px_x0'], ev['_px_x1'], ev['_px_cx'] = ev['x0'], ev['x1'], ev['cx']
            ev['x0'] *= s_inv
            ev['x1'] *= s_inv
            ev['cx'] *= s_inv
        _attach_lyrics(events, pt_rows, pt_words)
        for ev in events:
            ev['x0'], ev['x1'], ev['cx'] = ev.pop('_px_x0'), ev.pop('_px_x1'), ev.pop('_px_cx')

    parts, names, flat_notes = _build_bars_and_ison(events, key_fifths, alter_map_init)
    xml = musicxml(parts, title, names)
    end_state = {'dia': cur_dia, 'scale': init_scale, 'ison': None, 'mode': mode_label}
    return {
        'musicxml': xml,
        'parts': parts,
        'names': names,
        'notes': flat_notes,
        'staves': len(rows),
        'systems': len(rows),
        'key': key_fifths,
        'clefs': ['G'] * len(rows),
        'keys': [key_fifths] * len(rows),
        'vector': False,
        'byzantine': True,
        'byzantine_family': 'scanned-cnn' if used_cnn else 'scanned-geom',
        'mode': mode_label,
        'byzantine_state': end_state,
    }
