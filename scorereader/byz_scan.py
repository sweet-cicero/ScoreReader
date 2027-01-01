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
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from . import byz_excerpt, byz_repeats, byz_tempo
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
from .notenet import _OnnxGraph, _fast_matmul, _get_dnn_net, _use_cv2_dnn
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
    (3, 1),          # 23: oligon + kentema above + kentemata
    (7,),            # 24: oligon/petasti + kentema + hypsili (+7 octave leap)
    (-3, 1),         # 25: elaphron + apostrophos + kentemata (-3, +1)
)
STEP_TO_ID: dict[str | tuple[int, ...], int] = {c: i for i, c in enumerate(STEP_CLASSES)}

TIME_CLASSES: tuple[str, ...] = (
    'none',          # 0: 1 beat
    'klasma',        # 1: +1 beat (klasma / hapli / argon)
    'dipli',         # 2: +2 beats (dipli / tripli)
    'gorgon',        # 3: halves prev + curr (or both notes of 2-note compound)
    'gorgon_first',  # 4: halves prev + first note of 2/3-note compound (e.g. syneches elaphron)
    'gorgon_dot_l',  # 5: dotted-left gorgon (1.5 + 0.5)
    'gorgon_dot_r',  # 6: dotted-right gorgon (0.5 + 1.5)
    'argon_gorgon',  # 7: gorgon on (prev, first) + klasma (+1) on second note of 2-note compound
    'digorgon',      # 8: 3 notes in 1+0.5 beat (0.5, 0.25, 0.25)
    'heteron_2note', # 9: heteron / dotted-right gorgon on 2-note compound (0.25, 0.75)
    'half_self',     # 10: half-beat on current note only (e.g. EZ 0x51 + 0x91)
)
TIME_TO_ID: dict[str, int] = {c: i for i, c in enumerate(TIME_CLASSES)}

# Mart head: 0 = none, 1..7 = pitch class 0..6 (Ni=C..Zo=B)
CROP_SIZE = 48
DEFAULT_WEIGHTS = Path(__file__).with_name('byznet.npz')


# ---------------------------------------------------------------------------
# Stage 1 & 2: Page cleaning, neume-row detection, and column segmentation
# ---------------------------------------------------------------------------
def _deskew_byz(clean: np.ndarray) -> np.ndarray:
    """Estimates true page skew (within +/-5.5 deg) from row-wise Theil-Sen slopes across horizontal neume bars
    and lyric letters, cancelling out the intrinsic ~1 deg calligraphic slant of individual Oligon glyphs."""
    h, w = clean.shape
    scale = max(0.35, w / 2550.0)
    p5, p95 = float(np.percentile(clean, 5)), float(np.percentile(clean, 95))
    thr = min(215, max(145, int(p5 + 0.55 * (p95 - p5))))
    ink = (clean < thr).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    bars: list[tuple[float, float]] = []
    txts: list[tuple[float, float]] = []
    for i in range(1, n_cc):
        x, y, cw, ch, area = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
        if y < 0.04 * h or y + ch > 0.95 * h:
            continue
        if 45 * scale <= cw <= 145 * scale and 5 * scale <= ch <= 28 * scale and cw >= 2.8 * ch and area >= 50:
            bars.append((x + cw * 0.5, y + ch * 0.5))
        elif 8 * scale <= cw <= 40 * scale and 14 * scale <= ch <= 44 * scale and 0.25 <= (cw / max(1.0, ch)) <= 1.25:
            txts.append((x + cw * 0.5, float(y + ch)))
    slopes: list[float] = []
    for pts, max_dy_s in ((bars, 75.0 * scale), (txts, 55.0 * scale)):
        if len(pts) < 6:
            continue
        pts.sort(key=lambda p: p[0])
        if len(pts) > 350:
            pts = pts[::max(1, len(pts) // 350)]
        for idx_a, (xa, ya) in enumerate(pts):
            for xb, yb in pts[idx_a + 1:]:
                dx = xb - xa
                if dx < 160.0 * scale:
                    continue
                if dx > 1650.0 * scale:
                    break
                dy = yb - ya
                if abs(dy) <= min(max_dy_s, 0.098 * dx):
                    slopes.append(float(np.degrees(np.arctan2(dy, dx))))
    if len(slopes) < 20:
        return clean
    med_ang = float(np.median(slopes))
    if abs(med_ang) < 0.15 or abs(med_ang) > 5.5:
        return clean
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), med_ang, 1.0)
    return cv2.warpAffine(clean, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def _margin_martyria(ccs, y, scale, width, *, after=None):
    """Find both parts of a martyria to the right of the final note."""
    right = [(a, b, u, v) for _, a, b, u, v, _, _ in ccs
             if (a > 0.70 * width if after is None else after < a < after + 140 * scale)
             and y <= b < y + 95 * scale]
    return [(a, u) for a, b, u, v in right
            if 12 * scale <= u <= 35 * scale and 18 * scale <= v <= 50 * scale
            and b - y <= 36 * scale and any(
                abs(c + p / 2 - a - u / 2) <= 12 * scale and 0 < d - b - v <= 30 * scale
                and 22 * scale <= p <= 60 * scale and 22 * scale <= q <= 52 * scale
                for c, d, p, q in right)]


def _ending_candidates(ccs, first, scale, width):
    """Check for a descending sign after a full row."""
    if first['x_span'] < 0.65 * width or first['n_wide'] < 10:
        return
    pieces = [(x, y, w, h) for _, x, y, w, h, _, _ in ccs
              if x < 0.35 * width and 130 * scale <= y - first['yc'] <= 470 * scale]
    for x, y, w, h in pieces:
        if x < 0.20 * width and 33 * scale <= w <= 70 * scale and 1.4 * h <= w <= 2.3 * h:
            yield x, y, w, h, pieces


def _klasma_ending(ccs, first, scale, width):
    """Find one or two descending signs with a klasma above the last sign."""
    for x, y, w, h, pieces in _ending_candidates(ccs, first, scale, width):
        if not any(abs(a - x) < 0.25 * w and 0.6 * w < u < w and 0.3 * h < v < 0.75 * h
                   and 0 < y - b - v < 0.5 * h for a, b, u, v in pieces):
            continue
        prior = [(a, a + u) for a, b, u, v in pieces if 1.4 * w < x - a < 2.6 * w
                 and abs(y - b) < 0.15 * h and abs(v - h) < 0.15 * h and abs(u - w) < 0.15 * w]
        pair = len(prior) == 1
        marks = _margin_martyria(ccs, y, scale, width, after=x + w if pair else None)
        left = prior[0][0] if pair else x
        letters = [(b, b + v) for a, b, u, v in pieces
                   if left - w <= a < x + 3 * w and 40 * scale <= b - y - h <= 95 * scale
                   and 11 * scale <= u <= (68 if pair else 40) * scale and 16 * scale <= v <= 50 * scale]
        if len(marks) == 1 and len(letters) >= 3:
            a, u = marks[0]
            columns = (prior if pair else []) + [(x, x + w), (a, a + u)]
            return dict(y0=y, y1=y + h, yc=y + h / 2, n_wide=len(columns), x_span=a + u - left,
                        lyr_y0=min(b for b, _ in letters), lyr_y1=max(b for _, b in letters), klasma_ending=(-1,),
                        ending_columns=columns)
    return None


def _ison_margin(ccs, row, scale, width):
    """Find a martyria in the right margin after one held ison."""
    if len(row['cols']) != 1:
        return None
    x, end = row['cols'][0]
    y = row['y0']
    w, h = end - x, row['y1'] - y
    if not (x < 0.2 * width and 82 * scale <= w <= 140 * scale and 2.8 * h < w < 4.2 * h):
        return None
    marks = _margin_martyria(ccs, y, scale, width)
    if len(marks) != 1:
        return None
    pieces = [(a, b, u, v) for _, a, b, u, v, _, _ in ccs if x < a < end + w / 2 and abs(b - y) < 5 * h]
    if not any(0.3 * w < a - x < 0.55 * w and 0.25 * w < u < 0.45 * w
               and 0 < y - b < 0.55 * h and 0.3 * h < v < 0.6 * h for a, b, u, v in pieces):
        return None
    # A single letter and a period can fall below the lyric threshold.
    for a, b, u, v in pieces:
        if not (a < end and 1.5 * h < b - y - h < 3 * h and 0.12 * w < u < 0.4 * w and 0.65 * h < v < 1.35 * h):
            continue
        if any(0 <= c - a - u < 0.4 * u and b + 0.4 * v < d < b + v
               and 0.12 * v < p < 0.3 * v and 0.7 * p < q < 1.4 * p for c, d, p, q in pieces):
            right, span = marks[0]
            return right, right + span
    return None


def _dipli_ending(ccs: list[tuple], first: dict, scale: float, width: int, *, margin=False) -> dict | None:
    # One descending neume can fall below the row projection threshold.
    # Require two duration dots, a martyria to the right, and lyrics below.
    for x, y, w, h, pieces in _ending_candidates(ccs, first, scale, width):
        dots = sorted((a, b) for a, b, u, v in pieces
                      if x <= a <= x + w and 4 * scale <= b - y - h <= 22 * scale
                      and 7 * scale <= u <= 17 * scale and 6 * scale <= v <= 16 * scale)
        if (len(dots) != 2 or abs(dots[0][1] - dots[1][1]) > 4 * scale
                or not 11 * scale <= dots[1][0] - dots[0][0] <= 30 * scale):
            continue
        marks = [(a, u) for a, b, u, v in pieces
                 if 15 * scale <= a - x - w <= 150 * scale and 0 <= b - y - h <= 38 * scale
                 and 35 * scale <= u <= 80 * scale and 1.5 * v <= u <= 4 * v]
        letters = [(b, b + v) for a, b, u, v in pieces
                   if x - w <= a < x + 2 * w and 40 * scale <= b - y - h <= 95 * scale
                   and 11 * scale <= u <= 40 * scale and 16 * scale <= v <= 50 * scale]
        if margin:
            # A short ending between verses can have its martyria at the far right of the page.
            # Check both parts of the sign. The classifier must also confirm the dipli and the martyria.
            brackets = [(a, b, u, v) for a, b, u, v in pieces if a > x + 2 * w and 0.25 * v < u < 0.6 * v
                        and 35 * scale < b - y - h < 95 * scale and 28 * scale < v < 58 * scale]
            if not any(2.8 * v < c - a < 8 * v and abs(b - d) < 0.2 * v and abs(v - q) < 0.2 * v
                       for a, b, _, v in brackets for c, d, _, q in brackets):
                continue
            marks = _margin_martyria(ccs, y, scale, width)
        if len(marks) == 1 and len(letters) >= 2:
            a, u = marks[0]
            return dict(y0=y, y1=y + h, yc=y + h / 2, n_wide=2, x_span=a + u - x,
                        lyr_y0=min(b for b, _ in letters), lyr_y1=max(b for _, b in letters), dipli_ending=True)
    return None


def _neume_columns(proj: np.ndarray, core_proj: np.ndarray, scale: float) -> list[list[int]]:
    """Keep a narrow stroke if it crosses the neume band like a barline."""
    edges = np.flatnonzero(np.diff(proj > 0, prepend=False, append=False))
    columns = []
    for left, right in edges.reshape(-1, 2).tolist():
        width = right - left
        if (width >= max(3, int(4 * scale))
                or (width >= max(2, int(2 * scale)) and proj[left:right].max() >= 40 * scale
                    and core_proj[left:right].max() >= 20 * scale)):
            columns.append([left, right])
    return columns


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
    lyr_proj = np.zeros(h, dtype=np.int32)
    ccs: list[tuple[int, int, int, int, int, int, float]] = []
    dot_ys: list[float] = []
    for i in range(1, n_cc):
        x, y, cw, ch, area = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
        if y < 0.02 * h or y + ch > 0.96 * h:
            continue
        if 2 <= area and cw <= max(6, int(round(26 * scale))) and ch <= max(6, int(round(20 * scale))):
            dot_ys.append(y + ch / 2.0)
        if area < max(6, int(8 * scale * scale)) or cw > 0.45 * w or ch > 0.18 * h:
            continue
        asp = cw / max(1.0, ch)
        # Skip page-wide horizontal divider rules
        if cw > 0.35 * w and asp > 20.0 and ch <= 14 * scale:
            continue
        ccs.append((i, x, y, cw, ch, area, asp))
        # Exclude long thin lyric-underline rules (e.g. "mankind.______") from neume-row projection
        if cw >= 28 * scale and ch <= 80 * scale and asp >= 1.35 and not (cw > 175 * scale and asp > 16.0 and ch <= 11 * scale):
            wide_proj[y:y + ch] += cw
            # Wide connected cursive lyric words (e.g. Arabic words cw=50..260px, asp=1.35..6.8) also contribute
            # to below-row lyric band discovery (`lyr_proj`) without affecting `text_proj` neume-row filtering.
            if cw <= 260 * scale and 12 * scale <= ch <= 72 * scale and asp <= 6.8:
                lyr_proj[y:y + ch] += cw
        elif 7 * scale <= cw <= 48 * scale and 12 * scale <= ch <= 72 * scale and 0.22 <= asp <= 1.32:
            text_proj[y:y + ch] += cw
            lyr_proj[y:y + ch] += cw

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
            if y - y0 >= max(4, int(5 * scale)):
                raw.append([y0, y])
    if in_b and h - y0 >= max(4, int(5 * scale)):
        raw.append([y0, h])

    merged: list[list[int]] = []
    for b in raw:
        gap = (b[0] - merged[-1][1]) if merged else 999999
        if merged and gap <= int(42 * scale):
            sep_lyric = False
            if gap >= int(14 * scale):
                a = merged[-1]
                ws_b = int(wide_proj[b[0]:b[1]].sum())
                ts_b = int(text_proj[b[0]:b[1]].sum())
                flat_b = sum(
                    1 for c in ccs
                    if c[3] >= 52 * scale and c[4] <= 22 * scale and c[6] >= 3.5
                    and b[0] - 8 * scale <= c[2] + c[4] / 2.0 <= b[1] + 8 * scale
                )
                dots_b = sum(1 for dy_d in dot_ys if b[0] - 18 * scale <= dy_d <= b[1] + 18 * scale)
                wccs_a = [
                    c for c in ccs
                    if c[3] >= 28 * scale and c[4] <= 80 * scale and c[6] >= 1.35
                    and a[0] - 8 * scale <= c[2] + c[4] / 2.0 <= a[1] + 8 * scale
                ]
                major_a = sum(1 for c in wccs_a if c[3] >= 78 * scale and c[4] <= 44 * scale and c[6] >= 2.0)
                major_b = sum(
                    1 for c in ccs
                    if c[3] >= 72 * scale and c[4] <= 46 * scale and c[6] >= 2.0
                    and b[0] - 8 * scale <= c[2] + c[4] / 2.0 <= b[1] + 8 * scale
                )
                centered_hdr_a = bool(wccs_a) and (
                    min(c[1] for c in wccs_a) >= 0.33 * w and max(c[1] + c[3] for c in wccs_a) <= 0.67 * w
                )
                # Sparse upper klasma/ison modifier band `a` directly above a real neume baseline row `b`
                upper_mod_into_neume = (
                    (a[1] - a[0]) <= int(32 * scale)
                    and len(wccs_a) <= 5
                    and major_a <= 1
                    and not centered_hdr_a
                    and major_b >= 3
                    and ts_b < 0.35 * max(1, ws_b)
                    and not (flat_b <= 1 and dots_b >= 4)
                    and (b[1] - a[0]) <= int(165 * scale)
                )
                if (
                    ((b[1] - a[0]) > int(92 * scale) and not upper_mod_into_neume)
                    or ts_b >= 0.40 * max(1, ws_b)
                    or (flat_b <= 1 and dots_b >= 4)
                ):
                    sep_lyric = True
            if not sep_lyric:
                merged[-1][1] = b[1]
            else:
                merged.append(b)
        else:
            merged.append(b)

    rows: list[dict] = []
    for ry0, ry1 in merged:
        ws = int(wide_proj[ry0:ry1].sum())
        ts = int(text_proj[ry0:ry1].sum())
        # Reject pure lyric/title/footer/underlined-text bands where tall letters dominate wide strokes
        if ts > 1.75 * ws:
            continue
        wccs = [c for c in ccs if c[3] >= 28 * scale and c[4] <= 80 * scale and c[6] >= 1.35
                and not (c[3] > 175 * scale and c[6] > 16.0 and c[4] <= 11 * scale)
                and ry0 - 15 * scale <= c[2] + c[4] / 2.0 <= ry1 + 15 * scale]
        if len(wccs) < 2 or (len(wccs) == 2 and ts > 0.75 * ws):
            continue
        x_span = max(c[1] + c[3] for c in wccs) - min(c[1] for c in wccs)
        has_major_bar = any(c[3] >= 65 * scale and c[4] <= 48 * scale and c[6] >= 1.5 for c in wccs)
        left_x0 = min(c[1] for c in wccs)
        band_h = max(c[2] + c[4] for c in wccs) - min(c[2] for c in wccs)
        min_x_span = (0.035 * w) if (has_major_bar and left_x0 < 0.30 * w and band_h >= 18 * scale) else (0.08 * w)
        if x_span < min_x_span:
            continue
        # Connected cursive Arabic lyric band sitting tightly below a detected neume row:
        # Arabic words have wide aspect ratios (1.4..5.0) accompanied by dense detached i'jam dots / harakat
        # and lack canonical flat horizontal Oligon/Ison neume bars.
        if rows and 6 * scale <= (ry0 - rows[-1]['y1']) <= 155 * scale:
            flat_bars = sum(
                1 for c in wccs
                if c[3] >= 52 * scale and c[4] <= 22 * scale and c[6] >= 3.5
            )
            n_dots = sum(1 for dy_d in dot_ys if ry0 - 22 * scale <= dy_d <= ry1 + 22 * scale)
            if flat_bars <= 1 and (
                n_dots >= max(4, len(wccs))
                or ((ry0 - rows[-1]['y1']) <= 75 * scale and ts >= 0.45 * max(1, ws))
            ):
                continue
        if rows and ry0 > 0.91 * h and (ry1 - ry0) < 38 * scale:
            if not any(c[3] >= 52 * scale and c[4] <= 22 * scale and c[6] >= 3.5 for c in wccs):
                continue
        yc = float(np.median([c[2] + c[4] / 2.0 for c in wccs]))
        rows.append({'y0': ry0, 'y1': ry1, 'yc': yc, 'n_wide': len(wccs), 'x_span': x_span})

    # Rescue sparse 1-neume + martyria short rows (e.g. a concluding "-ness." / "-ed." line) at exact row cadence
    if len(rows) >= 2:
        row_dys = [rows[i + 1]['yc'] - rows[i]['yc'] for i in range(len(rows) - 1) if 75 * scale <= (rows[i + 1]['yc'] - rows[i]['yc']) <= 380 * scale]
        if row_dys:
            cad_dy = float(np.median(row_dys))
            min_dy = float(min(row_dys))
            cand_ycs: list[float] = []
            for i in range(len(rows) - 1):
                gap_y = rows[i + 1]['yc'] - rows[i]['yc']
                if gap_y > 1.62 * cad_dy:
                    k_steps = max(2, int(round(gap_y / cad_dy)))
                    for ks in range(1, k_steps):
                        cand_ycs.append(rows[i]['yc'] + ks * gap_y / k_steps)
                    if min_dy < 0.85 * cad_dy and gap_y > 1.62 * min_dy:
                        cand_ycs.append(rows[i]['yc'] + min_dy)
            if rows[-1]['yc'] + cad_dy < 0.96 * h:
                cand_ycs.append(rows[-1]['yc'] + cad_dy)
            existing_ycs = [r['yc'] for r in rows]
            for yc_exp in cand_ycs:
                if any(abs(yc_exp - ey) < 0.45 * min_dy for ey in existing_ycs):
                    continue
                b_lo = max(0, int(round(yc_exp - 48 * scale)))
                b_hi = min(h, int(round(yc_exp + 48 * scale)))
                wccs_s = [c for c in ccs if c[3] >= 22 * scale and c[4] <= 80 * scale and c[6] >= 0.70
                          and not (c[3] > 175 * scale and c[6] > 16.0 and c[4] <= 11 * scale)
                          and b_lo <= c[2] + c[4] / 2.0 <= b_hi]
                x_span_cand = (max(c[1] + c[3] for c in wccs_s) - min(c[1] for c in wccs_s)) if len(wccs_s) >= 2 else 0
                has_bar_s = any(c[3] >= 65 * scale and c[4] <= 48 * scale and c[6] >= 1.4 for c in wccs_s)
                has_sparse_phrase = x_span_cand >= 0.45 * w and any(c[3] >= 35 * scale and c[4] <= 55 * scale for c in wccs_s)
                if len(wccs_s) >= 2 and (has_bar_s or has_sparse_phrase):
                    ry0_s = min(c[2] for c in wccs_s)
                    ry1_s = max(c[2] + c[4] for c in wccs_s)
                    ws_s = int(wide_proj[ry0_s:ry1_s].sum())
                    ts_s = int(text_proj[ry0_s:ry1_s].sum())
                    if ws_s > 0 and ts_s <= 1.25 * ws_s:
                        x_span_s = max(c[1] + c[3] for c in wccs_s) - min(c[1] for c in wccs_s)
                        yc_s = float(np.median([c[2] + c[4] / 2.0 for c in wccs_s]))
                        rows.append({'y0': ry0_s, 'y1': ry1_s, 'yc': yc_s, 'n_wide': len(wccs_s), 'x_span': x_span_s})
                        existing_ycs.append(yc_s)
            rows.sort(key=lambda r: r['yc'])

    if len(rows) == 1 and rows[0]['yc'] < 0.30 * h:
        ending = _dipli_ending(ccs, rows[0], scale, w)
        if ending:
            rows.append(ending)
    elif len(rows) >= 2:
        endings = []
        for i, prior in enumerate(rows):
            following = rows[i + 1] if i + 1 < len(rows) else None
            gap = following is not None and following['yc'] - prior['yc'] >= 380 * scale
            ending = _dipli_ending(ccs, prior, scale, w, margin=True) if gap else None
            if ending is None:
                ending = _klasma_ending(ccs, prior, scale, w)
            if not ending:
                continue
            if following is None or (gap and ending['lyr_y1'] + 60 * scale < following['y0']):
                endings.append(ending)
            elif (following['x_span'] < 0.4 * w and following['n_wide'] < 8
                  and len(ending.get('ending_columns', ())) == 3
                  and abs(following['yc'] - ending['yc']) < 65 * scale):
                # A repeat instruction can join the short cadence in the row projection.
                rows[i + 1] = ending
        if endings:
            rows = sorted(rows + endings, key=lambda r: r['yc'])

    # Estimate intrinsic page neume scale from canonical single horizontal Oligon/Ison bars (ref ~116px at 300 DPI).
    # This makes crop size & column splitting font-size invariant (e.g. BZByzantina 78-95px bars vs Neanes 121px bars).
    bar_ws = [
        c[3] for c in ccs
        if 52 * scale <= c[3] <= 142 * scale and 5 * scale <= c[4] <= 32 * scale and c[6] >= 3.2
        and any(abs((c[2] + c[4] / 2.0) - r['yc']) <= 26 * scale for r in rows)
    ]
    if len(bar_ws) >= 4:
        neume_scale = float(np.clip(float(np.median(bar_ws)) / 116.0, 0.55 * scale, 1.45 * scale))
    else:
        neume_scale = scale

    # Locate paired lyric band beneath each neume row (including connected cursive Arabic words via lyr_proj)
    for ri, r in enumerate(rows):
        lo = max(int(r['y1'] + 4 * scale), int(r['yc'] + 42 * neume_scale))
        hi = min(int(rows[ri + 1]['y0'] - 25 * scale) if ri + 1 < len(rows) else h,
                 int(r['y1'] + 160 * scale))
        if hi > lo + 10:
            win = max(10, int(28 * scale))
            for proj_arr in (text_proj, lyr_proj):
                seg = proj_arr[lo:hi]
                if len(seg) >= win:
                    cs = np.convolve(seg, np.ones(win, dtype=np.int32), mode='valid')
                    best = int(np.argmax(cs))
                    # A final syllable under a short row has less ink than a full line of text.
                    short = len(rows) == 1 and r['yc'] < 0.3 * h and r['n_wide'] >= 5 and r['x_span'] < 0.5 * w
                    if cs[best] >= win * (35 if short else 100) * scale:
                        r['lyr_y0'] = lo + best
                        r['lyr_y1'] = lo + best + win
                        break

    # Segment isolated vertical neume columns in each row
    u = neume_scale
    for ri, r in enumerate(rows):
        r['neume_scale'] = neume_scale
        prev_lyr_bot = (
            int(rows[ri - 1]['lyr_y1'])
            if 'lyr_y1' in rows[ri - 1]
            else int(rows[ri - 1]['y1'])
        ) if ri > 0 else 0
        y_top = max(0, max(prev_lyr_bot + int(3 * scale), int(r['yc'] - 100 * scale)))
        next_y0_cap = (int(rows[ri + 1]['y0']) - int(3 * scale)) if (ri + 1 < len(rows) and 'lyr_y0' not in r) else h
        y_bot = min(h, next_y0_cap, r['lyr_y0'] - int(4 * scale) if 'lyr_y0' in r else h, int(r['yc'] + 70 * scale))
        if y_bot <= y_top + 6:
            r.update(y_top=y_top, y_bot=y_bot, cols=[], row_mask=np.zeros((1, w), dtype=np.uint8))
            continue

        # Identify multi-letter upper ison/drone text labels (e.g. ΜΕΛ, ΠΑ, ΒΟΥ, ΓΑ, ΔΙ, ΚΕ, ΖΩ, ΝΗ)
        # sitting high above the neume baseline so they don't bridge adjacent columns or pollute neume crops.
        upper_cands = sorted(
            [c for c in ccs
             if y_top <= c[2] + c[4] / 2.0 <= y_bot
             and c[2] + c[4] <= r['yc'] - 24.0 * u
             and 14.0 * scale <= c[4] <= 38.0 * scale
             and 5.0 * scale <= c[3] <= 46.0 * scale
             and 0.20 <= c[6] <= 2.40],
            key=lambda c: c[1],
        )
        upper_ison_cids: set[int] = set()
        used_u = [False] * len(upper_cands)
        for idx_u, cu in enumerate(upper_cands):
            if used_u[idx_u]:
                continue
            grp = [idx_u]
            used_u[idx_u] = True
            last_x1 = cu[1] + cu[3]
            for j_u in range(idx_u + 1, len(upper_cands)):
                if used_u[j_u]:
                    continue
                cj = upper_cands[j_u]
                if cj[1] - last_x1 > 22.0 * scale:
                    break
                if (cj[1] - last_x1 >= -3.0 * scale
                        and abs(cj[2] - cu[2]) <= 5.0 * scale
                        and abs((cj[2] + cj[4]) - (cu[2] + cu[4])) <= 5.0 * scale):
                    grp.append(j_u)
                    used_u[j_u] = True
                    last_x1 = max(last_x1, cj[1] + cj[3])
            if len(grp) >= 2:
                for gi in grp:
                    upper_ison_cids.add(upper_cands[gi][0])

        row_mask = np.zeros((y_bot - y_top, w), dtype=np.uint8)
        core_ccs: list[tuple[int, int]] = []
        core_abs_y0 = r['yc'] - 18.0 * u
        core_abs_y1 = r['yc'] + 22.0 * u
        for cid, x, y, cw, ch, area, asp in ccs:
            if cid in upper_ison_cids:
                continue
            cy = y + ch / 2.0
            if not (y_top <= cy <= y_bot):
                continue
            if 'lyr_y0' in r and y >= r['lyr_y0'] - int(3 * scale):
                continue
            # Exclude large illuminated drop-cap on the left of row 0
            if ri == 0 and ch > 85 * scale and cw < 1.85 * ch and x < 0.26 * w:
                continue
            ry0 = max(y_top, y)
            ry1 = min(y_bot, y + ch)
            row_mask[ry0 - y_top:ry1 - y_top, x:x + cw][labels[ry0:ry1, x:x + cw] == cid] = 1
            if cw >= 24.0 * u and y < core_abs_y1 and (y + ch) > core_abs_y0:
                core_ccs.append((x, x + cw))

        proj = row_mask.sum(axis=0)
        c_y0 = max(0, int(round(core_abs_y0)) - y_top)
        c_y1 = min(y_bot - y_top, max(c_y0 + 1, int(round(core_abs_y1)) - y_top))
        core_proj = row_mask[c_y0:c_y1, :].sum(axis=0)

        raw_cols = _neume_columns(proj, core_proj, scale)

        # Recursively split merged multi-neume columns:
        #   (a) Columns >= 74*u where two full neumes (>= 34*u each with substantial core ink) are
        #       separated in the core baseline band (bridged only by an overhanging klasma/gorgon/fthora
        #       or a thin <=6px serif touch at width >= 112*u), without splitting across a continuous Oligon bar;
        #   (b) Very wide touching columns (> 130*u) at their deepest interior valley.
        final_cols: list[tuple[int, int]] = []
        stack = list(reversed(raw_cols))
        min_left = max(12, int(round(33.0 * u)))
        min_right = max(16, int(round(max(34.0 * scale, 44.0 * u))))
        min_core_area = max(20, int(round(38.0 * u * u)))
        span_pad = max(3, int(round(5.0 * u)))
        while stack:
            a, b = stack.pop()
            cw_col = b - a
            sp_best: int | None = None
            if cw_col >= max(min_left + min_right + 2, int(round(76.0 * u))):
                best_key = (999999, 999999, 999999)
                mid_x = (a + b) // 2
                for x in range(a + min_left, b - min_right + 1):
                    cp = int(core_proj[x])
                    fp = int(proj[x])
                    ok_bridge = (cp == 0 and fp <= int(14 * scale))
                    ok_pinch = False
                    if cw_col >= int(round(92.0 * u)) and cp <= max(2, int(round(2.5 * scale))) and fp <= int(round(24.0 * scale)):
                        win_p = max(12, int(round(22.0 * u)))
                        l_cp = int(core_proj[max(a, x - win_p):x].max()) if x > a else 0
                        r_cp = int(core_proj[x + 1:min(b, x + 1 + win_p)].max()) if x + 1 < b else 0
                        if min(l_cp, r_cp) >= cp + max(4, int(round(5.0 * scale))):
                            ok_pinch = True
                    if not (ok_bridge or ok_pinch):
                        continue
                    # Do not cut through a single continuous horizontal Oligon/Ison bar unless very wide (>148*u)
                    if cw_col <= int(round(148.0 * u)):
                        if any(cx0 < x - span_pad and cx1 > x + span_pad for cx0, cx1 in core_ccs):
                            continue
                    if int(core_proj[a:x].sum()) < min_core_area or int(core_proj[x + 1:b].sum()) < min_core_area:
                        continue
                    key = (cp, fp, abs(x - mid_x))
                    if key < best_key:
                        best_key = key
                        sp_best = x
            if sp_best is None and cw_col > int(round(156.0 * max(u, 0.85 * scale))):
                m0 = a + int(0.22 * cw_col)
                m1 = b - int(0.22 * cw_col)
                sub = proj[m0:m1]
                if len(sub) > 0:
                    sp = m0 + int(np.argmin(sub))
                    win_f = max(12, int(round(20.0 * u)))
                    l_fp = int(proj[max(a, sp - win_f):sp].max()) if sp > a else 0
                    r_fp = int(proj[sp + 1:min(b, sp + 1 + win_f)].max()) if sp + 1 < b else 0
                    if proj[sp] <= 8 * scale and min(l_fp, r_fp) >= int(proj[sp]) + max(4, int(round(5.0 * scale))):
                        sp_best = sp
            if sp_best is not None:
                stack.append([sp_best + 1, b])
                stack.append([a, sp_best])
                continue
            final_cols.append((a, b))

        # Drop isolated non-core sub-baseline/upper text bleed columns (zero ink in expanded core band)
        ec0 = max(0, int(round(r['yc'] - 26.0 * u)) - y_top)
        ec1 = min(y_bot - y_top, max(ec0 + 1, int(round(r['yc'] + 26.0 * u)) - y_top))
        ext_core_proj = row_mask[ec0:ec1, :].sum(axis=0)
        final_cols = [(a, b) for a, b in final_cols if int(ext_core_proj[a:b].sum()) > 0]

        # Re-merge split intra-glyph pairs:
        #   (a) Oligon/Petaste bar + tightly-kerned right-hand Kentema (Neanes 0xE002/0xE042, EZ '1'+'~')
        #   (b) 1-2px hairline-broken syneches elaphron (0x5F / 0xE025)
        merged_cols: list[tuple[int, int]] = []
        for a, b in final_cols:
            if not merged_cols:
                merged_cols.append((a, b))
                continue
            pa, pb = merged_cols[-1]
            gap = a - pb
            w0, w1 = pb - pa, b - a
            ys0 = np.nonzero(row_mask[:, pa:pb])[0]
            ys1 = np.nonzero(row_mask[:, a:b])[0]
            if len(ys0) > 0 and len(ys1) > 0:
                h0 = int(ys0.max() - ys0.min() + 1)
                h1 = int(ys1.max() - ys1.min() + 1)
                y1_min_r = int(ys1.min()) + y_top - r['yc']
                y1_max_r = int(ys1.max()) + y_top - r['yc']
                y0_min_r = int(ys0.min()) + y_top - r['yc']
                y0_max_r = int(ys0.max()) + y_top - r['yc']
                cy0 = max(0, int(round(r['yc'] - 24.0 * u)) - y_top)
                cy1 = min(row_mask.shape[0], int(round(r['yc'] + 24.0 * u)) - y_top + 1)
                ys0_c = np.nonzero(row_mask[cy0:cy1, pa:pb])[0] if cy1 > cy0 else np.empty(0, dtype=np.int64)
                h0_core = int(ys0_c.max() - ys0_c.min() + 1) if len(ys0_c) > 0 else h0
                is_oligon_kent = (
                    0 < gap <= max(6, int(round(10.0 * u)))
                    and w0 >= 85.0 * u and h0_core <= 38.0 * u and h0 <= 82.0 * u
                    and 12.0 * u <= w1 <= 36.0 * u and 12.0 * u <= h1 <= 36.0 * u
                    and y1_min_r >= -30.0 * u and y1_max_r <= 28.0 * u
                )
                tail_start = (a + b) // 2
                cproj_lr = row_mask[cy0:cy1, a:b].sum(axis=0) if (cy1 > cy0 and b > a) else proj[a:b]
                ts_rel = max(1, (a + b) // 2 - a)
                c_left = int(cproj_lr[:ts_rel].max()) if ts_rel > 0 else 0
                c_right = int(cproj_lr[ts_rel:].max()) if ts_rel < len(cproj_lr) else 0
                is_broken_syneches = (
                    0 < gap <= max(3, int(round(3.5 * u)))
                    and 30.0 * u <= w0 <= 54.0 * u and w1 >= 72.0 * u and (b - pa) <= 168.0 * u
                    and y0_min_r >= -26.0 * u and y0_max_r <= 26.0 * u
                    and y1_min_r >= -58.0 * u and y1_max_r <= 76.0 * u
                    and tail_start > a
                    and c_left >= max(10, int(round(16.0 * u)))
                    and c_right <= max(14, int(round(19.0 * u)))
                    and c_left >= 1.5 * max(1, c_right)
                )
                if is_oligon_kent or is_broken_syneches:
                    merged_cols[-1] = (pa, b)
                    continue
            merged_cols.append((a, b))
        final_cols = merged_cols
        r['y_top'] = y_top
        r['y_bot'] = y_bot
        r['cols'] = r.get('ending_columns', final_cols)
        if ri and (margin := _ison_margin(ccs, r, scale, w)):
            r['cols'].append(margin)
            r['klasma_ending'] = (0,)
        r['row_mask'] = row_mask

    return {'clean': clean, 'scale': scale, 'neume_scale': neume_scale, 'rows': rows, 'lyr_proj': lyr_proj}


def _single_chant_row(seg: dict) -> bool:
    # An outlined final verse can occupy one row. Demand a martyria and a duration sign
    # to distinguish chant from a page heading, a horizontal rule, or text.
    row = seg['rows'][0]
    cols = row['cols']
    if len(cols) < 7 or row['n_wide'] < 6 or 'lyr_y0' not in row:
        return False
    clean = seg['clean']
    h, w = clean.shape
    if row['yc'] > 0.30 * h or cols[0][0] > 0.25 * w or cols[-1][1] - cols[0][0] < 0.35 * w:
        return False
    weights = _weights()
    if weights is None:
        return False
    crops = np.stack([extract_col_crop(clean, row, x0, x1, seg['scale']) for x0, x1 in cols])
    steps, times, _ = _predict_cnn(crops, weights)
    notes = steps[:, 3:].max(axis=1) >= 0.90
    martyria = steps[:, STEP_TO_ID['martyria']] >= 0.90
    return bool(martyria.any() and notes.sum() >= 5 and (notes | martyria).sum() >= 0.80 * len(cols)
                and (times[notes, 1:] >= 0.90).any())


def is_byzantine_image(grey: np.ndarray, seg: dict | None = None) -> bool:
    """True when a staffless page image clearly contains Byzantine notation rows."""
    if seg is None:
        seg = segment_byzantine_image(grey, deskew=False)
    rows = seg['rows']
    if len(rows) == 2 and rows[-1].get('dipli_ending'):
        return _single_chant_row(seg)
    if len(rows) == 1:
        if seg.get('excerpt') is not None:
            return seg['excerpt'].matches(rows[0])
        return _single_chant_row(seg)
    if not rows:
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


def _duration_crop(crop: np.ndarray, timing: int) -> tuple[np.ndarray, str] | None:
    """Keep the duration sign when the letters of a bold ison label touch."""
    size = crop.shape[0]
    if not np.any(crop[:size // 8] > 0.4):
        return None
    ink = (crop > 0.4).astype(np.uint8)
    rects = cv2.connectedComponentsWithStats(ink)[2][1:]
    if len(rects) != 3:
        return None
    label, middle, lower = sorted(rects.tolist(), key=lambda r: r[1])
    _, y, w, h, _ = label
    if not (0.25 * size < w < 0.45 * size and 1.6 * h < w < 3 * h and y + h < 0.24 * size
            and middle[1] - y - h > 0.08 * size):
        return None
    _, b, u, v, _ = middle
    _, top, width, height, _ = lower
    if (timing == TIME_TO_ID['none'] and width > 0.65 * size and 0.45 * size < top < 0.6 * size and height < 0.16 * size
            and 0.25 * width < u < 0.5 * width and 1.8 * v < u < 3.5 * v and 0 < top - b - v < 0.2 * width):
        # The short klasma above the oligon adds one beat.
        cleaned = crop.copy()
        cleaned[:y + h + 1] = 0
        return cleaned, 'klasma'
    if (timing == TIME_TO_ID['dipli'] and u > 0.65 * size and 0.25 * u < v < 0.4 * u
            and 0.15 * u < width < 0.35 * u and 0.7 * width < height < 1.5 * width
            and 0 < top - b - v < 0.2 * u):
        # The loop below the ison belongs to a fthora. A dipli has two separate dots.
        if cv2.connectedComponents(1 - ink[top - 1:, :])[0] == 3:
            cleaned = crop.copy()
            cleaned[top - 1:] = 0
            return cleaned, 'none'
    return None


def _check_durations(crops, times, weights):
    """Check the duration separately. Keep the pitch evidence for the full sign."""
    checks = []
    for i, timing in enumerate(times.argmax(axis=1)):
        if result := _duration_crop(crops[i], timing):
            cleaned, expected = result
            checks.append((i, cleaned, TIME_TO_ID[expected]))
    if checks:
        _, revised, _ = _predict_cnn(np.stack([c for _, c, _ in checks]), weights)
        for (i, _, expected), prediction in zip(checks, revised):
            if prediction[expected] > 0.9:
                times[i] = prediction


def extract_col_crop(clean: np.ndarray, row: dict, x0: int, x1: int, scale: float,
                     size: int = CROP_SIZE, zoom: float = 1.0) -> np.ndarray:
    """Extracts a baseline-locked, scale-normalized, neighbor-masked `size x size` float32 ink crop in [0, 1]."""
    y_top, y_bot = row['y_top'], row['y_bot']
    yc = row['yc']
    rmask = row['row_mask']
    u = float(row.get('neume_scale', scale))
    col_w = max(1, x1 - x0)
    win_s = max(int(round(156 * u * zoom)), col_w + int(round(14 * u)))
    half = win_s // 2
    cx = (x0 + x1) // 2
    # Center vertically slightly above yc so upper modifiers (klasma/gorgon/kentema/hypsili) fit cleanly
    cy = int(round(yc - 10 * u))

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


def _build_byznet_onnx(wts: dict[str, np.ndarray]) -> bytes:
    g = _OnnxGraph()
    cur = g.maxpool(g.relu(g.conv('input', 'c1_w', 'c1_b', 'c1', wts['c1_w'], wts['c1_b'], (1, 1)), 'r1'), 'p1', 2, 2)
    cur = g.maxpool(g.relu(g.conv(cur, 'c2_w', 'c2_b', 'c2', wts['c2_w'], wts['c2_b'], (1, 1)), 'r2'), 'p2', 2, 2)
    cur = g.maxpool(g.relu(g.conv(cur, 'c3_w', 'c3_b', 'c3', wts['c3_w'], wts['c3_b'], (1, 1)), 'r3'), 'p3', 2, 2)
    cur = g.relu(g.conv(cur, 'c4_w', 'c4_b', 'c4', wts['c4_w'], wts['c4_b'], (1, 1)), 'r4')
    cur = g.relu(g.conv(cur, 'c5_w', 'c5_b', 'c5', wts['c5_w'], wts['c5_b'], (1, 1)), 'r5')
    c5 = int(wts['c5_w'].shape[0])
    return g.build('input', (1, 1, CROP_SIZE, CROP_SIZE), cur, (1, c5, CROP_SIZE // 8, CROP_SIZE // 8))


def _conv_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    n, _, h, width = x.shape
    wf = w.astype(np.float32, copy=False)
    bf = b.astype(np.float32, copy=False)
    oc = wf.shape[0]
    col = _im2col_3x3(x)
    out = col @ wf.reshape(oc, -1).T + bf
    np.maximum(out, 0.0, out=out)
    return out.reshape(n, h, width, oc).transpose(0, 3, 1, 2)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def _byznet_disabled() -> bool:
    v = (os.environ.get('SCOREREADER_HEADNET') or '').strip().lower()
    return v in ('off', 'none', '0', 'false')


@lru_cache(maxsize=4)
def _load_weights(path_str: str, use_dnn: bool = True) -> dict[str, np.ndarray] | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    with np.load(str(p), allow_pickle=False) as data:
        d: dict[str, np.ndarray] = {}
        for k in data.files:
            arr = data[k]
            if use_dnn and arr.ndim == 4 and arr.dtype == np.float16:
                d[k] = arr
            else:
                d[k] = arr.astype(np.float32)
    if use_dnn:
        net = _get_dnn_net('byznet', d, 'c1_w', _build_byznet_onnx)
        if net is None:
            for k, arr in list(d.items()):
                if arr.dtype != np.float32:
                    d[k] = arr.astype(np.float32)
    return d


def _weights() -> dict[str, np.ndarray] | None:
    if _byznet_disabled():
        return None
    custom = os.environ.get('SCOREREADER_BYZNET')
    path = custom if custom else str(DEFAULT_WEIGHTS)
    return _load_weights(path, _use_cv2_dnn())


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(m)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


def _predict_cnn(crops: np.ndarray, wts: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs pure-NumPy / OpenCV-DNN forward pass on (N, 48, 48) float32 crops -> (step_probs, time_probs, mart_probs)."""
    if len(crops) == 0:
        return (np.zeros((0, len(STEP_CLASSES)), np.float32),
                np.zeros((0, len(TIME_CLASSES)), np.float32),
                np.zeros((0, 8), np.float32))
    dnn = _get_dnn_net('byznet', wts, 'c1_w', _build_byznet_onnx)
    fc_wt = np.ascontiguousarray(wts['fc_w'].astype(np.float32, copy=False).T)
    fc_b = wts['fc_b'].astype(np.float32, copy=False)
    step_wt = np.ascontiguousarray(wts['step_w'].astype(np.float32, copy=False).T)
    step_b = wts['step_b'].astype(np.float32, copy=False)
    time_wt = np.ascontiguousarray(wts['time_w'].astype(np.float32, copy=False).T)
    time_b = wts['time_b'].astype(np.float32, copy=False)
    mart_wt = np.ascontiguousarray(wts['mart_w'].astype(np.float32, copy=False).T)
    mart_b = wts['mart_b'].astype(np.float32, copy=False)

    # Run in mini-batches of 64 to keep peak RAM tiny and L2/L3 cache hot
    s_all, t_all, m_all = [], [], []
    for i in range(0, len(crops), 64):
        x = crops[i:i + 64, None, :, :].astype(np.float32, copy=False)
        if dnn is not None:
            x = dnn.run(x)
        else:
            x = _maxpool2(_conv_relu(x, wts['c1_w'], wts['c1_b']))   # 24x24
            x = _maxpool2(_conv_relu(x, wts['c2_w'], wts['c2_b']))   # 12x12
            x = _maxpool2(_conv_relu(x, wts['c3_w'], wts['c3_b']))   # 6x6
            x = _conv_relu(x, wts['c4_w'], wts['c4_b'])              # 6x6
            x = _conv_relu(x, wts['c5_w'], wts['c5_b'])              # 6x6
        # Spatial pyramid pooling (supports both 3x3 avg+max grid = c*9 and legacy 2x2 avg grid = c*4)
        n, c, _, _ = x.shape
        if fc_wt.shape[0] == c * 9:
            grid = x.reshape(n, c, 3, 2, 3, 2)
            feat = (0.5 * (grid.mean(axis=(3, 5)) + grid.max(axis=(3, 5)))).reshape(n, c * 9)
        else:
            feat = x.reshape(n, c, 2, 3, 2, 3).mean(axis=(3, 5)).reshape(n, c * 4)
        h = _fast_matmul(feat, fc_wt)
        h += fc_b
        np.maximum(h, 0.0, out=h)
        s_all.append(_softmax(_fast_matmul(h, step_wt) + step_b))
        t_all.append(_softmax(_fast_matmul(h, time_wt) + time_b))
        m_all.append(_softmax(_fast_matmul(h, mart_wt) + mart_b))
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
def _mode_heading(image: np.ndarray, folder: str, program: str, lang: str, data: str | None) -> str:
    """Read only the text above the first row of neumes."""
    import subprocess

    path = Path(folder) / 'hdr.png'
    if not cv2.imwrite(str(path), image):
        return ''
    command = [program, str(path), 'stdout', '-l', lang, '--psm', '6']
    if data:
        command.extend(['--tessdata-dir', data])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15,
                                env=dict(os.environ, OMP_THREAD_LIMIT='1'))
    except (OSError, subprocess.SubprocessError):
        return ''
    if result.returncode or not result.stdout:
        return ''
    # In small capitals, OCR can read both Ls as the same narrow letter and G as C.
    # Only correct a complete mode heading. Keep the original PDF text and lyrics.
    return re.sub(
        r'(?im)^([ \t]*)p([lir1])a[cg]a\2(?=[ \t]+(?:first|second|third|fourth)[ \t]+(?:mode|tone)[ \t]*$)',
        r'\1Plagal', result.stdout,
    )


def _ocr_header_and_lyrics(clean: np.ndarray, rows: list[dict], scale: float,
                           use_tesseract: bool = False,
                           language_spec: str | None = None,
                           detected: dict | None = None) -> tuple[str, list[dict]]:
    """Read printed mode headings independently of the option for scanned lyrics."""
    if not rows:
        return '', []
    bottom = max(0, rows[0].get('y_top', 0) - int(4 * scale))
    has_heading = bottom >= max(1, int(80 * scale))
    if not use_tesseract and not has_heading:
        return '', []
    import tempfile
    from . import ocr as _ocr, scripts as _scripts  # noqa: PLC0415

    prog = _ocr.program()
    if not prog:
        return '', []
    if not use_tesseract:
        # The mode parser reads English instructions. Do not inspect the lyric bands for a language.
        _, _, _, data, _ = _ocr.resolve_ocr_languages('eng')
        with tempfile.TemporaryDirectory() as td:
            return _mode_heading(clean[:bottom], td, prog, 'eng', data.get('eng')), []
    raw_spec = _scripts.resolve_language(
        language_spec if language_spec is not None else _ocr.setting('OCR_LANGUAGE', _ocr.LANGUAGE),
        default=_ocr.LANGUAGE,
    )
    is_auto = _scripts.is_auto_language(raw_spec)
    eff_lang, _, _, primary_by_code, _ = _ocr.resolve_ocr_languages(language_spec)
    h, w = clean.shape
    header_text = ''
    words: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        # 1. Prepare each row's lyric strip (masking overhangs & Row-0 illuminated drop-caps) up front so
        #    `--language auto` can probe representative lyric strips before choosing the active script(s).
        hyphs = _ocr.JOINS + '\u0640'
        prepared_rows: list[tuple[int, dict, np.ndarray, int, int, float, float]] = []
        for ri, r in enumerate(rows):
            if 'lyr_y0' not in r:
                continue
            by0, by1 = int(r['lyr_y0']), int(r['lyr_y1'])
            min_y = max(0, int(r['y1'] + 2 * scale))
            max_y = min(h, int(rows[ri + 1]['y_top'] - 2 * scale) if ri + 1 < len(rows) else h)
            ly0 = max(min_y, by0 - int(18 * scale))
            ly1 = min(max_y, by1 + int(16 * scale))
            if ly1 <= ly0 + 8:
                continue
            strip = clean[ly0:ly1, :].copy()
            # Mask overhanging neume pixels from row_mask inside the upper margin above by0
            rmask = r.get('row_mask')
            ry_top = int(r.get('y_top', 0))
            ry_bot = int(r.get('y_bot', 0))
            ov_y0 = max(ly0, ry_top)
            ov_y1 = min(ly1, ry_bot, max(ly0, by0 - int(2 * scale)))
            if rmask is not None and ov_y1 > ov_y0 and rmask.shape[1] == w:
                nm_sub = rmask[ov_y0 - ry_top:ov_y1 - ry_top, :]
                if np.any(nm_sub):
                    nm_dil = cv2.dilate(nm_sub, np.ones((3, 3), np.uint8), iterations=1)
                    strip[ov_y0 - ly0:ov_y1 - ly0, :][nm_dil > 0] = 255
            # Mask any large illuminated drop-cap descending from Row 0's neume zone into Row 0's lyric strip
            if ri == 0:
                y_dc0 = max(0, int(r['y0'] - 24 * scale))
                x_dc1 = min(w, int(0.28 * w))
                if ly1 > y_dc0 + 16 and x_dc1 > 16:
                    dc_sub = clean[y_dc0:ly1, :x_dc1]
                    dc_ink = cv2.morphologyEx(
                        (dc_sub < 208).astype(np.uint8),
                        cv2.MORPH_CLOSE,
                        np.ones((3, 3), np.uint8),
                    )
                    n_dc, dc_lbl, dc_st, _ = cv2.connectedComponentsWithStats(dc_ink, connectivity=8)
                    dc_mask = np.zeros_like(dc_ink)
                    for k_dc in range(1, n_dc):
                        dx, dy, dcw, dch, _ = (int(v) for v in dc_st[k_dc])
                        abs_dy0 = y_dc0 + dy
                        abs_dy1 = abs_dy0 + dch
                        if (
                            dch > 82 * scale
                            and dcw < 1.90 * dch
                            and dx < 0.26 * w
                            and abs_dy0 < r['yc'] + 10 * scale
                            and abs_dy1 > ly0
                        ):
                            dc_mask[dc_lbl == k_dc] = 1
                    if np.any(dc_mask):
                        dc_dil = cv2.dilate(dc_mask, np.ones((3, 3), np.uint8), iterations=2)
                        strip[:, :x_dc1][dc_dil[ly0 - y_dc0:ly1 - y_dc0, :] > 0] = 255
            top_in = float(max(0, by0 - ly0))
            bot_in = float(min(strip.shape[0], max(top_in + 8.0, by1 - ly0)))
            # Scrub isolated thin flat baseline melisma-underline fragments (e.g. broken '______' on degraded scans)
            # that lack character-body ink above them so Tesseract doesn't hallucinate phantom syllables.
            und_bw = (strip < 192).astype(np.uint8)
            n_u, u_lbl, u_st, _ = cv2.connectedComponentsWithStats(und_bw, connectivity=8)
            min_u_w = max(14, int(14 * scale))
            max_u_h = max(7, int(8 * scale))
            body_y0 = max(0, int(top_in))
            for ku in range(1, n_u):
                ux, uy, ucw, uch, _ = (int(v) for v in u_st[ku])
                if uch <= max_u_h and ucw >= min_u_w and (ucw / max(1.0, uch)) >= 2.8 and uy >= bot_in - int(8 * scale):
                    body_y1 = max(body_y0, uy - max(2, int(2 * scale)))
                    above_ink = int((strip[body_y0:body_y1, ux:ux + ucw] < 192).sum()) if body_y1 > body_y0 else 0
                    if above_ink <= max(6, int(0.15 * ucw)):
                        strip[uy:uy + uch, ux:ux + ucw][u_lbl[uy:uy + uch, ux:ux + ucw] == ku] = 255
            prepared_rows.append((ri, r, strip, by0, by1, top_in, bot_in))

        if eff_lang == 'auto':
            eff_lang, primary_by_code, _ = _ocr.detect_strips_language(
                [(strip, top_in, bot_in) for _, _, strip, _, _, top_in, bot_in in prepared_rows],
                page_height=h,
            )
        if is_auto and detected is not None:
            detected['language'] = eff_lang
        eff_langs = [c for c in eff_lang.split('+') if c] or ['eng']

        if has_heading:
            lang = 'eng' if 'eng' in eff_langs else eff_langs[0]
            header_text = _mode_heading(clean[:bottom], td, prog, lang, primary_by_code.get(lang))

        page_vocab: dict[str, dict[str, str]] = {lg: {} for lg in eff_langs if lg != 'eng'}
        fl_cache: dict[tuple[int, str], list[tuple[str, float, float, float]]] = {}
        for ri, _r, strip, _by0, _by1, top_in, bot_in in prepared_rows:
            for lg in eff_langs:
                t_dir = primary_by_code.get(lg)
                st_fl = _ocr._scrub_melisma_underlines(strip, top_in, bot_in, is_ara=(lg == 'ara')) if lg != 'eng' else strip
                fl_raw = [
                    (t, float(l), float(rx), su)
                    for t, l, rx, su in _ocr._line(st_fl, td, f'byz_fl_{ri}_{lg}', t_dir, lang=lg)
                ]
                if lg != 'eng':
                    fl_raw = _ocr._clean_non_eng_words(fl_raw, lg)
                    lkey = 'ara' if lg == 'ara' else ('grc' if lg in ('grc', 'ell') else ('rus' if lg in ('rus', 'chu', 'ukr', 'bul', 'srp') else ''))
                    if lkey:
                        vmap_fl, _ = _ocr._liturgical_index(lg)
                        for t_fl, _l, _rx, su_fl in fl_raw:
                            if su_fl >= 88.0:
                                t_norm = _scripts.normalize_lyric(t_fl.strip(_ocr.STOPS + _ocr.JOINS + ' '))
                                sk_fl = _ocr._non_eng_skeleton(t_norm, lkey)
                                if (4 <= len(sk_fl) <= 9 or sk_fl in vmap_fl) and sk_fl not in page_vocab[lg]:
                                    page_vocab[lg][sk_fl] = t_norm
                fl_cache[(ri, lg)] = fl_raw

        for ri, _r, strip, by0, by1, top_in, bot_in in prepared_rows:
            best_toks: list[tuple[str, float, float, float]] = []
            best_sc = -1e9
            for lg in eff_langs:
                t_dir = primary_by_code.get(lg)
                ex_voc = page_vocab.get(lg) if lg != 'eng' else None
                sp_toks = _ocr.read_spaced_strip(
                    strip, top_in, bot_in, 0.0, 44, td, f'byz_sp_{ri}_{lg}', t_dir,
                    lang=lg, extra_vocab=ex_voc,
                )
                if lg != 'eng' and ex_voc is not None:
                    lkey = 'ara' if lg == 'ara' else ('grc' if lg in ('grc', 'ell') else ('rus' if lg in ('rus', 'chu', 'ukr', 'bul', 'srp') else ''))
                    if lkey:
                        vmap_sp, _ = _ocr._liturgical_index(lg)
                        for t_sp, _l, _rx, su_sp in sp_toks:
                            if su_sp >= 88.0:
                                t_norm = _scripts.normalize_lyric(t_sp.strip(_ocr.STOPS + _ocr.JOINS + ' '))
                                sk_sp = _ocr._non_eng_skeleton(t_norm, lkey)
                                if (4 <= len(sk_sp) <= 9 or sk_sp in vmap_sp) and sk_sp not in ex_voc:
                                    ex_voc[sk_sp] = t_norm
                fl_raw = fl_cache[(ri, lg)]
                if lg != 'eng':
                    lkey_s = 'grc' if lg in ('grc', 'ell') else ('rus' if lg in ('rus', 'chu', 'ukr', 'bul', 'srp') else '')
                    if lkey_s and ex_voc:
                        vmap_s, _ = _ocr._liturgical_index(lg)
                        def _cap_unseen_long(ws_in: list[tuple[str, float, float, float]]) -> list[tuple[str, float, float, float]]:
                            out_ws = []
                            for tw, lw, rw, sw in ws_in:
                                skw = _ocr._non_eng_skeleton(tw, lkey_s)
                                if len(skw) >= 10 and sw >= 72.0 and skw not in ex_voc and skw not in vmap_s:
                                    sw = 70.0
                                out_ws.append((tw, lw, rw, sw))
                            return out_ws
                        sp_toks = _cap_unseen_long(sp_toks)
                        fl_raw = _cap_unseen_long(fl_raw)
                    sp_toks = _ocr._split_merged_non_eng_tokens(sp_toks, lg, extra_vocab=ex_voc)
                    fl_raw = _ocr._split_merged_non_eng_tokens(fl_raw, lg, extra_vocab=ex_voc)
                sc_sp = _ocr._score_lang_probe(sp_toks, lg)
                sc_fl = _ocr._score_lang_probe(fl_raw, lg)
                # Prefer spaced-cluster reading whenever it captures clean native script (and strongly for RTL Arabic)
                sp_ratio = 0.72 if lg == 'ara' else 0.96
                cand_toks, cand_sc = (sp_toks, sc_sp) if (sp_toks and sc_sp >= sc_fl * sp_ratio) else (fl_raw, sc_fl)
                if cand_sc > best_sc:
                    best_sc = cand_sc
                    best_toks = cand_toks
            best_toks.sort(key=lambda item: (item[1], item[2]))
            row_words: list[dict] = []
            carry_lead = False
            for tok, lx0, lx1, conf in best_toks:
                tok = _scripts.normalize_lyric(tok.replace('|', '').strip())
                if not tok:
                    continue
                if all(c in hyphs + '.,' for c in tok):
                    if any(c in hyphs for c in tok):
                        if row_words and not row_words[-1]['text'].endswith('-'):
                            row_words[-1]['text'] += '-'
                        carry_lead = True
                    continue
                is_abj = _scripts.is_abjad_text(tok)
                min_c = 0.0 if is_abj else 18.0
                if conf < min_c or lx1 <= lx0:
                    continue
                # Split tokens with interior hyphens (e.g. 'Κύ-ρι-ε') proportionally across x0..x1
                parts_h = [p for p in re.split('([' + re.escape(_ocr.JOINS) + ']+)', tok) if p]
                span_w = float(lx1 - lx0) / max(1, len(tok))
                pos_c = 0
                idx_p = 0
                while idx_p < len(parts_h):
                    piece = parts_h[idx_p]
                    plen = len(piece)
                    if all(c in _ocr.JOINS for c in piece):
                        if row_words and not row_words[-1]['text'].endswith('-'):
                            row_words[-1]['text'] += '-'
                        carry_lead = True
                    elif _scripts.has_lyric_letters(piece):
                        px0 = float(lx0) + pos_c * span_w
                        px1 = float(lx0) + (pos_c + plen) * span_w
                        has_next_h = (idx_p + 1 < len(parts_h) and all(c in _ocr.JOINS for c in parts_h[idx_p + 1]))
                        txt_emit = ('-' if carry_lead else '') + piece + ('-' if has_next_h else '')
                        carry_lead = False
                        row_words.append({
                            'text': txt_emit,
                            'x0': px0,
                            'x1': max(px0 + 1.0, px1),
                            'top': float(by0),
                            'bottom': float(by1),
                        })
                    pos_c += plen
                    idx_p += 1
            words.extend(row_words)
    return header_text, words


_MODE_NUM_MAP: dict[str, int] = {
    '1': 1, '1st': 1, 'one': 1, 'first': 1, 'i': 1,
    '2': 2, '2nd': 2, 'two': 2, 'second': 2, 'ii': 2,
    '3': 3, '3rd': 3, 'three': 3, 'third': 3, 'iii': 3,
    '4': 4, '4th': 4, 'four': 4, 'fourth': 4, 'iv': 4,
    '5': 5, '5th': 5, 'five': 5, 'fifth': 5, 'v': 5,
    '6': 6, '6th': 6, 'six': 6, 'sixth': 6, 'vi': 6,
    '7': 7, '7th': 7, 'seven': 7, 'seventh': 7, 'vii': 7,
    '8': 8, '8th': 8, 'eight': 8, 'eighth': 8, 'viii': 8,
}
_BASE_NOTE_MAP: dict[str, int] = {
    'ni': 28, 'pa': 29, 'vou': 30, 'bou': 30, 'vu': 30, 'ga': 31, 'di': 32, 'thi': 32, 'ke': 33, 'zo': 34,
}
# Secondary Chrysanthine starting/base degrees commonly used in each mode (Automela, Prosomoia, Legetos, Triphonos, etc.)
_MODE_SECONDARY_BASES: dict[str, tuple[int, ...]] = {
    'Tone 1': (31, 33, 32),          # Ga (Eothinon 1 / Doxastika), Ke (Tetraphonos), Di
    'Tone 2': (31, 30, 29),          # Ga (Kontakia / Prosomoia), Vou, Pa
    'Tone 3': (32, 33, 29),          # Di, Ke (Anaphora / Automela), Pa
    'Tone 4': (30, 31, 28),          # Vou (Legetos — very common in Apolytikia), Ga (Prosomoia), Ni
    'Tone 5': (33, 32),              # Ke (Pentaphonos), Di
    'Plagal 1': (33, 32),            # Ke (Pentaphonos / Soft Chromatic Ke), Di
    'Tone 6': (32, 30, 33),          # Di (Soft Chromatic / Automela), Vou, Ke
    'Plagal 2': (32, 30, 33),        # Di (Soft Chromatic / Automela), Vou, Ke
    'Grave (Tone 7)': (27, 34, 32),  # Low Zo (27), High Zo (34), Di
    'Tone 8': (31, 30, 32),          # Ga (Triphonos), Vou, Di
    'Plagal 4': (31, 30, 32),        # Ga (Triphonos), Vou, Di
}


def _parse_scan_mode_text(text: str) -> tuple[int | None, str | None, str, bool]:
    """Word-bounded mode & base-pitch parser for scanned/PDF headers (immune to copyright years like '©2020'
    and supporting 'Mode 1..8', 'Mode One Plagal', spaced 'P lagal', modal branches like Triphonos/Pentaphonos/Legetos,
    and explicit equations like 'Ke = A', 'Thi = G', 'Ga = Bb', 'from Zo').
    Returns (base_dia, scale_name, mode_label, explicit_base).
    """
    if not text:
        return None, None, '', False
    t = text.lower()
    if re.search(r'([a-z])\1{3}', t):
        t = re.sub(r'([a-z0-9])\1{3}', r'\1', t)
    for kw in ('plagal', 'mode', 'tone', 'grave', 'varys', 'first', 'second', 'third', 'fourth',
               'fifth', 'sixth', 'seventh', 'eighth', 'chromatic', 'diatonic', 'enharmonic',
               'legetos', 'triphonos', 'pentaphonos', 'tetraphonos', 'protovarys'):
        spaced_pat = r'\b' + r'\s*'.join(list(kw)) + r'\b'
        t = re.sub(spaced_pat, kw, t)
    t_clean = re.sub(r'(?:©|ã|\(c\))\s*\d{4}(?:\s*[/–-]\s*\d{2,4})?', ' ', t)
    t_clean = re.sub(r'\b(?:19|20)\d{2}(?:\s*[/–-]\s*(?:19|20)?\d{2})?\b', ' ', t_clean)
    t_clean = re.sub(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b', ' ', t_clean)
    t_clean = re.sub(r'\b(?:psalm|ode|heirmos|eothinon|verse|troparion)\s+\d+(?:[:.]\d+)?\b', ' ', t_clean)

    explicit_dia: int | None = None
    m_eq = re.search(
        r'\b(ni|pa|vou|bou|vu|ga|di|thi|ke|zo)\s*=\s*[a-g](?:[#b♭♯]|\s*-?\s*(?:flat|sharp))?(?![a-z])',
        t_clean,
    )
    if m_eq:
        explicit_dia = _BASE_NOTE_MAP[m_eq.group(1)]
    else:
        m_from = re.search(
            r'\b(?:from|based\s+on|base\s*:|starting\s+on)\s+(low\s+)?(ni|pa|vou|bou|vu|ga|di|thi|ke|zo)\b',
            t_clean,
        )
        if m_from:
            b_val = _BASE_NOTE_MAP[m_from.group(2)]
            if m_from.group(1) and b_val >= 32:
                b_val -= 7
            explicit_dia = b_val

    num_tok = r'(1st|2nd|3rd|4th|5th|6th|7th|8th|first|second|third|fourth|fifth|sixth|seventh|eighth|one|two|three|four|five|six|seven|eight|viii|vii|vi|iv|iii|ii|i|v|[1-8])'
    is_plagal = False
    mode_num: int | None = None

    m_pl1 = re.search(rf'\bplagal\s+(?:of\s+)?(?:the\s+)?(?:(?:mode|tone)\s+)?{num_tok}\b', t_clean)
    m_pl2 = re.search(rf'\b(?:(?:mode|tone)\s+)?{num_tok}\s+(?:(?:mode|tone)\s+)?plagal\b', t_clean)
    if m_pl1:
        is_plagal = True
        mode_num = _MODE_NUM_MAP[m_pl1.group(1)]
    elif m_pl2:
        is_plagal = True
        mode_num = _MODE_NUM_MAP[m_pl2.group(1)]
    elif re.search(r'\b(?:grave|varys|protovarys)\b', t_clean):
        mode_num = 7
    else:
        m_m1 = re.search(rf'\b(?:mode|tone)\s+{num_tok}\b', t_clean)
        m_m2 = re.search(rf'\b{num_tok}\s+(?:mode|tone)\b', t_clean)
        if m_m1:
            mode_num = _MODE_NUM_MAP[m_m1.group(1)]
        elif m_m2:
            mode_num = _MODE_NUM_MAP[m_m2.group(1)]

    dia: int | None = None
    scale: str | None = None
    label = ''
    if is_plagal and mode_num is not None:
        p_num = mode_num - 4 if mode_num > 4 else mode_num
        if p_num == 1:
            if 'pentaphonos' in t_clean:
                dia, scale, label = 33, 'diatonic_ni', 'Plagal 1'
                explicit_dia = explicit_dia or 33
            else:
                dia, scale, label = 29, 'diatonic_pa', 'Plagal 1'
        elif p_num == 2:
            if 'soft chromatic' in t_clean:
                dia, scale, label = 32, 'soft_chromatic', 'Plagal 2'
            else:
                dia, scale, label = 29, 'hard_chromatic_pa', 'Plagal 2'
        elif p_num == 3:
            dia, scale, label = 31, 'grave', 'Grave (Tone 7)'
        elif p_num == 4:
            if 'triphonos' in t_clean:
                dia, scale, label = 31, 'diatonic_ni', 'Plagal 4'
                explicit_dia = explicit_dia or 31
            else:
                dia, scale, label = 28, 'diatonic_ni', 'Plagal 4'
    elif mode_num is not None:
        if mode_num == 1:
            if 'tetraphonos' in t_clean:
                dia, scale, label = 33, 'diatonic_pa', 'Tone 1'
            else:
                dia, scale, label = 29, 'diatonic_pa', 'Tone 1'
        elif mode_num == 2:
            dia, scale, label = 32, 'soft_chromatic', 'Tone 2'
        elif mode_num == 3:
            dia, scale, label = 31, 'diatonic_ga', 'Tone 3'
        elif mode_num == 4:
            if 'legetos' in t_clean:
                dia, scale, label = 30, 'diatonic_ni', 'Tone 4'
                explicit_dia = explicit_dia or 30
            else:
                dia, scale, label = 32, 'diatonic_di', 'Tone 4'
        elif mode_num == 5:
            if 'pentaphonos' in t_clean:
                dia, scale, label = 33, 'diatonic_ni', 'Tone 5'
                explicit_dia = explicit_dia or 33
            else:
                dia, scale, label = 29, 'diatonic_pa', 'Tone 5'
        elif mode_num == 6:
            dia, scale, label = (32, 'soft_chromatic', 'Tone 6') if 'soft chromatic' in t_clean else (29, 'hard_chromatic_pa', 'Tone 6')
        elif mode_num == 7:
            if explicit_dia == 34 or 'enharmonic' in t_clean and 'zo' in t_clean:
                dia, scale, label = 27, 'diatonic_ga', 'Grave (Tone 7)'
            else:
                dia, scale, label = 31, 'grave', 'Grave (Tone 7)'
        elif mode_num == 8:
            if 'triphonos' in t_clean:
                dia, scale, label = 31, 'diatonic_ni', 'Tone 8'
                explicit_dia = explicit_dia or 31
            else:
                dia, scale, label = 28, 'diatonic_ni', 'Tone 8'

    if dia is None and explicit_dia is None:
        d_fb, s_fb, l_fb = _parse_mode_text(t_clean)
        return d_fb, s_fb, l_fb, False

    if explicit_dia is not None:
        if label == 'Grave (Tone 7)' and explicit_dia == 34 and 'high' not in t_clean:
            explicit_dia = 27
        dia = explicit_dia
        if 'soft chromatic' in t_clean:
            scale = 'soft_chromatic_ke' if dia == 33 else 'soft_chromatic'
        elif 'hard chromatic' in t_clean:
            scale = 'hard_chromatic_di' if dia == 32 else 'hard_chromatic_pa'
        elif 'diatonic' in t_clean and scale is None:
            scale = 'diatonic_ni' if dia in (28, 32, 33) else ('diatonic_ga' if dia in (27, 31) else 'diatonic_pa')
        scale = scale or 'diatonic_ni'
        label = label or f'Byzantine ({STEP_TO_BYZ[dia % 7]})'
        return dia, scale, label, True

    if 'soft chromatic' in t_clean:
        scale = 'soft_chromatic_ke' if dia == 33 else 'soft_chromatic'
    elif 'hard chromatic' in t_clean:
        scale = 'hard_chromatic_pa'
    return dia, scale, label, False


def _gamut_log_prior(d: int, lo_ok: int, hi_ok: int) -> float:
    """Smooth Chrysanthine vocal-gamut regularizer (0 inside [lo_ok..hi_ok], steep penalty in sub-bass/extreme high)."""
    if lo_ok <= d <= hi_ok:
        return 0.0
    if d < lo_ok:
        diff = lo_ok - d
        return -0.40 if diff == 1 else (-0.40 - 1.85 * (diff - 1))
    diff = d - hi_ok
    return -0.40 if diff == 1 else (-0.40 - 1.85 * (diff - 1))


def _viterbi_decode_page(
    step_p: np.ndarray,
    mart_p: np.ndarray,
    col_meta: list[tuple[int, int, int]],
    rows: list[dict],
    init_dia: int,
    t_dia: int | None,
    mode_label: str,
    explicit_hdr_base: bool,
    locked_from_prev: bool,
    cadence_dy: float,
) -> tuple[int, list[int], dict[int, tuple[str, int]]]:
    """Page-wide bidirectional martyria-constrained Viterbi pitch decoder over exact diatonic pitch states.

    Simultaneously infers/verifies the opening pitch `start_dia`, propagates inline martyria constraints
    both backward into the phrase ending at each martyria and forward into the following phrase, guards
    against +/-7 octave drift (e.g. +4 vs -3, +5 vs -2, +7 vs 0) via exact diatonic vocal-gamut tracking,
    and handles mid-page stanza-opening reset martyriai cleanly.

    Returns (decoded_init_dia, chosen_sids, reset_actions) where reset_actions maps col_idx -> ('stanza'|'snap', target_dia).
    """
    m_cols = len(col_meta)
    if m_cols == 0:
        return init_dia, [], {}

    d_min, d_max = 23, 39
    n_states = d_max - d_min + 1
    neg_inf = -1e12
    n_cls = min(len(STEP_CLASSES), int(step_p.shape[1]))
    sid_mart = STEP_TO_ID['martyria']
    sid_non = STEP_TO_ID['non_note']

    is_grave = 'Grave' in mode_label
    lo_ok = 25 if (is_grave or init_dia <= 28) else 26
    hi_ok = 36
    tess_center = float(np.clip(init_dia, 29, 33))

    dp = np.full((m_cols + 1, n_states), neg_inf, dtype=np.float64)
    # Backpointers: (prev_state_idx, chosen_sid, action_tag: '' | 'stanza' | 'snap')
    back: list[list[tuple[int, int, str] | None]] = [[None] * n_states for _ in range(m_cols + 1)]

    # 1. Initialize opening diatonic state distribution dp[0, :]
    init_clamped = int(np.clip(init_dia, d_min, d_max))
    if locked_from_prev:
        for d in range(25, 37):
            dp[0, d - d_min] = 0.0 if d == init_clamped else (-4.6 - 0.30 * abs(d - init_clamped))
        dp[0, init_clamped - d_min] = 0.0
        if t_dia is not None and d_min <= t_dia <= d_max:
            dp[0, t_dia - d_min] = max(dp[0, t_dia - d_min], -0.45)
            for sb in _MODE_SECONDARY_BASES.get(mode_label, ()):
                if d_min <= sb <= d_max:
                    dp[0, sb - d_min] = max(dp[0, sb - d_min], -1.45)
    elif explicit_hdr_base:
        for d in range(27, 36):
            if d == init_clamped:
                dp[0, d - d_min] = 0.0
            elif (d - init_clamped) == 7 and d <= 36:
                # Fallback when an opening +7 octave-leap glyph adjacent to a drop-cap was classified as non_note
                dp[0, d - d_min] = -2.8
            else:
                dp[0, d - d_min] = -3.8 - 0.25 * abs(d - init_clamped)
        dp[0, init_clamped - d_min] = 0.0
    elif t_dia is not None:
        sec_bases = _MODE_SECONDARY_BASES.get(mode_label, ())
        lo_start = 27 if is_grave else 28
        for d in range(lo_start, 36):
            if d == init_clamped:
                dp[0, d - d_min] = 0.0
            elif d in sec_bases:
                # Tone 4 Legetos (Vou=30) & Plagal 4 Triphonos (Ga=31) are frequent unprinted modal starts;
                # keep other secondary branches tighter so a single step ambiguity cannot shift the whole opening stanza.
                if mode_label == 'Tone 4' and d == 30:
                    dp[0, d - d_min] = -0.45
                elif mode_label == 'Plagal 4' and d == 31:
                    dp[0, d - d_min] = -1.65
                else:
                    dp[0, d - d_min] = -2.75
            elif (d - init_clamped) == 7 and d <= 36:
                dp[0, d - d_min] = -2.8
            elif d <= 34:
                dp[0, d - d_min] = -4.8
    else:
        # Headerless page: nearly flat prior across canonical Byzantine base gamut [28..34]
        for d in range(28, 35):
            dp[0, d - d_min] = 0.0 if d == 29 else (-0.15 if d in (28, 30, 31, 32, 33) else -0.35)

    # Precompute compound step deltas and excursion bounds
    step_delta = [0] * n_cls
    step_min_off = [0] * n_cls
    step_max_off = [0] * n_cls
    step_n_emit = [0] * n_cls
    for sid_k in range(n_cls):
        cls_k = STEP_CLASSES[sid_k]
        if isinstance(cls_k, tuple):
            acc = 0
            mn_o = 0
            mx_o = 0
            for dv in cls_k:
                acc += dv
                if acc < mn_o:
                    mn_o = acc
                if acc > mx_o:
                    mx_o = acc
            step_delta[sid_k] = acc
            step_min_off[sid_k] = mn_o
            step_max_off[sid_k] = mx_o
            step_n_emit[sid_k] = len(cls_k)

    # Track row starts and note activity to distinguish cadential martyriai from stanza-opening reset martyriai
    notes_since_mart = 0
    prev_ri = -1
    seen_non_x_in_row = False

    for i in range(m_cols):
        ri, _x0, _x1 = col_meta[i]
        is_first_in_row = (ri != prev_ri)
        if is_first_in_row:
            seen_non_x_in_row = False
            prev_ri = ri

        sp = step_p[i, :n_cls]
        mp = mart_p[i]
        raw_argmax = int(np.argmax(sp))
        p_mstep = float(sp[sid_mart]) if sid_mart < n_cls else 0.0
        m_sub = mp[1:8]
        best_pc = int(np.argmax(m_sub))
        p_best_m = float(m_sub[best_pc])
        m_conf = p_mstep * p_best_m

        u_row = float(rows[ri].get('neume_scale', 1.0)) if ri < len(rows) else 1.0
        col_w_px = float(_x1 - _x0)
        is_mart_col = (
            col_w_px <= 86.0 * max(0.5, u_row)
            and (
                (raw_argmax == sid_mart and m_conf >= 0.45)
                or (p_mstep >= 0.34 and p_best_m >= 0.75 and m_conf >= 0.32)
            )
        )

        if is_mart_col:
            row_gap = (rows[ri]['yc'] - rows[ri - 1]['yc']) if ri > 0 else 0.0
            is_stanza_open = (
                notes_since_mart == 0
                or (not seen_non_x_in_row and ri > 0 and cadence_dy > 0 and row_gap >= 1.55 * cadence_dy and m_conf >= 0.72)
            )
            seen_non_x_in_row = True
            notes_since_mart = 0

            if is_stanza_open:
                best_prev_s = int(np.argmax(dp[i]))
                best_prev_val = float(dp[i, best_prev_s])
                if best_prev_val > neg_inf / 2:
                    lo_st = 27 if is_grave else 28
                    cands_st = [d for d in range(lo_st, 36) if d % 7 == best_pc]
                    if not cands_st:
                        cands_st = [d for d in range(26, 36) if d % 7 == best_pc]
                    for d_next in cands_st:
                        ns = d_next - d_min
                        sc_st = best_prev_val - 0.18 * abs(d_next - tess_center)
                        if sc_st > dp[i + 1, ns]:
                            dp[i + 1, ns] = sc_st
                            back[i + 1][ns] = (best_prev_s, sid_mart, 'stanza')
                continue

            # Cadential inline martyria: constrains preceding phrase end pitch class AND anchors next phrase!
            lo_m = 25 if (best_pc == 4 and init_dia <= 29) else 26
            hi_m = 35
            anchor_pen = float(np.clip(-np.log(max(1.0 - min(m_conf, 0.996), 1e-3)) + 0.75, 2.3, 6.3))

            for s in range(n_states):
                cur_v = float(dp[i, s])
                if cur_v <= neg_inf / 2:
                    continue
                d = d_min + s
                if lo_m <= d <= hi_m and (d % 7) == best_pc:
                    obs_lp = -0.10 * max(0.0, abs(d - tess_center) - 3.5)
                elif lo_m <= d <= hi_m:
                    alt_p = p_mstep * float(m_sub[d % 7])
                    alt_pen = float(np.clip(-np.log(max(alt_p, 1e-3)), 1.6, anchor_pen))
                    obs_lp = -min(anchor_pen, alt_pen + 0.55)
                else:
                    dist_out = (lo_m - d) if d < lo_m else (d - hi_m)
                    obs_lp = -anchor_pen - 2.2 * dist_out
                cand_v = cur_v + obs_lp
                if cand_v > dp[i + 1, s]:
                    dp[i + 1, s] = cand_v
                    back[i + 1][s] = (s, sid_mart, '')

            # Fallback re-snap transition when preceding phrase had an unrecoverable physical merge/clip
            if m_conf >= 0.70:
                valid_snaps = [d for d in range(lo_m, hi_m + 1) if d % 7 == best_pc]
                for s_prev in range(n_states):
                    cur_v = float(dp[i, s_prev])
                    if cur_v <= neg_inf / 2:
                        continue
                    d_prev = d_min + s_prev
                    for d_snap in valid_snaps:
                        if d_snap == d_prev:
                            continue
                        ns = d_snap - d_min
                        snap_cost = 5.45 + 0.30 * abs(d_snap - d_prev) + 0.15 * max(0.0, abs(d_snap - tess_center) - 3.0)
                        cand_v = cur_v - snap_cost
                        if cand_v > dp[i + 1, ns]:
                            dp[i + 1, ns] = cand_v
                            back[i + 1][ns] = (s_prev, sid_mart, 'snap')
            continue

        # Non-martyria column: rank top-6 non-martyria step candidates
        order = np.argsort(sp)[::-1]
        non_mart_ids = [int(k) for k in order if int(k) != sid_mart]
        if not non_mart_ids:
            non_mart_ids = [sid_non]
        top_nm = non_mart_ids[0]
        p_top = float(sp[top_nm])
        n_top = step_n_emit[top_nm]
        if top_nm != sid_non:
            seen_non_x_in_row = True
        if n_top > 0:
            notes_since_mart += 1

        cands_nm: list[tuple[int, float]] = []
        max_note_p = max((float(sp[k]) for k in non_mart_ids if k != sid_non), default=0.0)
        if top_nm == sid_non and max_note_p < 0.35:
            cands_nm.append((sid_non, float(np.log(max(p_top, 1e-4)))))
        else:
            for sid_i in non_mart_ids[:6]:
                p = float(sp[sid_i])
                if p < 1e-4 and cands_nm:
                    continue
                lp = float(np.log(max(p, 1e-4)))
                if p_top >= 0.68 and step_n_emit[sid_i] != n_top:
                    lp -= 0.30 * abs(step_n_emit[sid_i] - n_top)
                cands_nm.append((sid_i, lp))

        for s in range(n_states):
            cur_v = float(dp[i, s])
            if cur_v <= neg_inf / 2:
                continue
            d = d_min + s
            for sid_i, lp in cands_nm:
                if step_n_emit[sid_i] == 0:
                    cand_v = cur_v + lp
                    if cand_v > dp[i + 1, s]:
                        dp[i + 1, s] = cand_v
                        back[i + 1][s] = (s, sid_i, '')
                else:
                    nd = d + step_delta[sid_i]
                    if nd < d_min or nd > d_max:
                        continue
                    if (d + step_min_off[sid_i]) < d_min or (d + step_max_off[sid_i]) > d_max:
                        continue
                    ns = nd - d_min
                    cand_v = cur_v + lp + _gamut_log_prior(nd, lo_ok, hi_ok)
                    if cand_v > dp[i + 1, ns]:
                        dp[i + 1, ns] = cand_v
                        back[i + 1][ns] = (s, sid_i, '')

        # Mid-page mode-signature reset across a large liturgical dialogue / stanza title gap
        row_gap_nm = (rows[ri]['yc'] - rows[ri - 1]['yc']) if ri > 0 else 0.0
        if is_first_in_row and ri > 0 and top_nm == sid_non and cadence_dy > 0 and row_gap_nm >= 1.55 * cadence_dy:
            best_ps = int(np.argmax(dp[i]))
            best_pv = float(dp[i, best_ps])
            if best_pv > neg_inf / 2:
                lp_non = float(np.log(max(float(sp[sid_non]), 1e-4)))
                home_cands = [init_clamped] + [b for b in _MODE_SECONDARY_BASES.get(mode_label, ()) if d_min <= b <= d_max]
                for idx_hc, d_home in enumerate(dict.fromkeys(home_cands)):
                    ns_h = d_home - d_min
                    pen_h = 1.35 if idx_hc == 0 else 2.10
                    cand_vh = best_pv + lp_non - pen_h
                    if cand_vh > dp[i + 1, ns_h]:
                        dp[i + 1, ns_h] = cand_vh
                        back[i + 1][ns_h] = (best_ps, sid_non, 'stanza')

        # Safety guard if every transition from column i went out of bounds: allow staying in-place via non_note
        if float(dp[i + 1].max()) <= neg_inf / 2:
            for s in range(n_states):
                if dp[i, s] > neg_inf / 2:
                    dp[i + 1, s] = dp[i, s] - 6.0
                    back[i + 1][s] = (s, sid_non, '')

    best_end_s = int(np.argmax(dp[m_cols]))
    if float(dp[m_cols, best_end_s]) <= neg_inf / 2:
        fallback_sids = [
            int(np.argmax(step_p[k, :n_cls]))
            for k in range(m_cols)
        ]
        return init_dia, fallback_sids, {}

    chosen_sids = [0] * m_cols
    reset_actions: dict[int, tuple[str, int]] = {}
    cur_s = best_end_s
    for i in range(m_cols, 0, -1):
        entry = back[i][cur_s]
        assert entry is not None
        prev_s, sid_i, act = entry
        chosen_sids[i - 1] = sid_i
        if act in ('stanza', 'snap'):
            reset_actions[i - 1] = (act, d_min + cur_s)
        cur_s = prev_s

    decoded_init_dia = d_min + cur_s
    return decoded_init_dia, chosen_sids, reset_actions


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


def _closing_durations(row: dict) -> bool:
    """Find a klasma and a dipli when the last two columns share part of a neume."""
    cols = row.get('cols', ())
    if len(cols) < 2 or 'row_mask' not in row:
        return False
    (left, end), (start, right) = cols[-2:]
    width = end - left
    if not (0 <= start - end < 0.1 * width and 0.45 * width < right - start < 0.8 * width):
        return False
    mask = row['row_mask'][:, left:right]
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    parts = [p for p in stats.tolist() if p[4] > 0.003 * width ** 2]
    # The long horizontal stroke fixes the reference height.
    strokes = [y for x, y, w, h, _ in parts if x < 0.08 * width and w >= 0.9 * width and h < 0.2 * width]
    if len(strokes) != 1:
        return False
    level, = strokes
    shapes = [(x / width, (y - level) / width, w / width, h / width) for x, y, w, h, _ in parts]
    if not (any(0.4 < x < 0.8 and -0.5 < y < -0.15 and 0.22 < w < 0.55 and h < 0.22 for x, y, w, h in shapes)
            and any(x < 0.5 and x + w > 1.05 and 0.08 < y < 0.28 and h > 0.18 for x, y, w, h in shapes)
            and any(x > 1 and -0.2 < y < 0.04 and 0.32 < w < 0.6 and 0.18 < h < 0.4 for x, y, w, h in shapes)):
        return False
    dots = sorted((x, y, w, h) for x, y, w, h in shapes
                  if x > 1.1 and 0.2 < y < 0.47 and 0.06 < w < 0.16 and 0.05 < h < 0.15)
    if len(dots) != 2:
        return False
    (x, y, w, h), (u, v, a, c) = dots
    return 1.2 * w < u - x < 2.4 * w and abs(y - v) < 0.3 * h and abs(w - a) + abs(h - c) < 0.5 * w


def _klasma_below(crop: np.ndarray) -> bool:
    """Find a short curved duration sign below a petasti."""
    size = crop.shape[0]
    ink = crop > 0.45
    # The two tips of the larger curve point up. A second curve sits below its left half.
    for top in range(round(size * 0.39), round(size * 0.55)):
        xs = np.flatnonzero(ink[top:top + 2].any(axis=0))
        if xs.size < 2:
            continue
        x, right = int(xs[0]), int(xs[-1])
        width = right - x + 1
        if not 0.49 * size < width < 0.8 * size or np.diff(xs).max() < 0.14 * width:
            continue
        bottom = top + round(0.35 * width)
        main = ink[top:bottom, x:right + 1]
        if main[-4:, width // 2:].mean() <= 0.22 or main[-3:, :width // 3].mean() >= 0.1:
            continue
        sign = ink[bottom:bottom + round(0.24 * width)]
        small = np.flatnonzero(sign.any(axis=0))
        if not small.size or not 0.25 * width <= np.ptp(small) <= 0.5 * width:
            continue
        left, end = small[0], small[-1]
        if not (x + 0.09 * width < left and x + 0.48 * width < end < x + 0.71 * width):
            continue
        sub = sign[:, left:end + 1]
        y = np.flatnonzero(sub.any(axis=1))
        if (0.08 * width <= np.ptp(y) <= 0.24 * width and 0.20 < sub.mean() < 0.70
                and sub[:3, :3].any() and sub[:3, -4:].any() and sub[3:, 3:-2].any()):
            return True
    return False


def _tripli_below(mask: np.ndarray) -> bool:
    """Check for a third dot below a sign that the classifier reads as dipli."""
    width = mask.shape[1]
    parts = cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
    if not parts:
        return False
    _, top, _, height, _ = max(parts, key=lambda p: p[4])
    dots = sorted((x, y, w, h) for x, y, w, h, area in parts
                  if y >= top + height and 0.07 * width < w < 0.21 * width
                  and 0.57 * w < h < 1.5 * w and area > 0.53 * w * h)
    if len(dots) != 3:
        return False
    x, y, w, h = dots[0]
    gap = dots[1][0] - x
    return (w < gap < 2.2 * w and abs(dots[2][0] - x - 2 * gap) < 0.3 * w
            and all(abs(v - y) < 0.4 * h and abs(r - w) < 0.3 * w and abs(s - h) < 0.3 * h
                    for _, v, r, s in dots[1:]))


def _dotted_gorgon(mask: np.ndarray) -> bool:
    """Find a gorgon with a dot to its right above kentemata."""
    width = mask.shape[1]
    pieces = cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
    for x, y, w, h, area in pieces:
        if not (0.16 * width < w < 0.31 * width and 1.15 * h < w < 1.8 * h
                and 0.35 * w * h < area < 0.6 * w * h and x > width / 2):
            continue
        if not any(abs(a - x - w) < 0.18 * w and abs(b - y) < 0.3 * h
                   and 0.23 * w < c < 0.5 * w and 0.25 * h < d < 0.6 * h
                   and 0.19 * area < s < 0.45 * area for a, b, c, d, s in pieces):
            continue
        # Two strokes below the gorgon confirm the ascending pair.
        below = [(a, b) for a, b, c, d, s in pieces
                 if 0.7 * h < b - y < 1.6 * h and 0.6 * w < c < 1.2 * w
                 and 0.7 * h < d < 1.5 * h and 0.85 * area < s < 1.6 * area]
        if len(below) == 2 and 0.5 * w < abs(below[0][0] - below[1][0]) < 1.1 * w:
            return True
    return False


def _split_dotted_pair(row: dict) -> None:
    """Separate two descending signs above a shared duration curve."""
    if 'row_mask' not in row or 'neume_scale' not in row:
        return
    cols, scale = row['cols'], row['neume_scale']
    stats = cv2.connectedComponentsWithStats(row['row_mask'])[2][1:]
    pieces = sorted(p for p in stats.tolist() if p[4] > 30 * scale ** 2)
    for x, y, w, h, area in pieces:
        if not (38 * scale < w < 66 * scale and 0.50 * w < h < 0.75 * w
                and 0.22 < area / w / h < 0.45):
            continue
        # A dotted curve below the first sign crosses into the second sign.
        if not any(abs(a - x + 0.3 * w) < 0.15 * w and abs(b - y - h) < 0.2 * h
                   and 1.6 * w < c < 2 * w and 0.6 * h < d < h and 1.4 * area < s < 2.2 * area
                   for a, b, c, d, s in pieces):
            continue
        # For a wider pair, require a separate duration dot inside the lower curve.
        dot = any(0.4 * w < a - x < 0.8 * w and 0.2 * h < b - y - h < 0.6 * h
                  and 0.15 * w < c < 0.32 * w and 0.2 * h < d < 0.5 * h and s > 0.5 * c * d
                  for a, b, c, d, s in pieces)
        for u, v, cw, ch, ink in pieces:
            if not (1.1 * w < u - x < (1.75 if dot else 1.5) * w and abs(y - v) < 0.2 * h
                    and abs(cw - w) < 0.15 * w and abs(ch - h) < 0.15 * h
                    and abs(ink - area) < 0.2 * area):
                continue
            # The gorgon sits above the second apostrophos.
            if not any(abs(a + c / 2 - u - cw / 2) < 0.2 * w and 0.8 * h < v - b < 1.5 * h
                       and 0.42 * w < c < 0.72 * w and 0.43 * h < d < 0.82 * h
                       for a, b, c, d, s in pieces):
                continue
            i = next((i for i, (a, b) in enumerate(cols) if a <= x < b), None)
            if i is None:
                continue
            a, b = cols[i]
            if x - a > 0.65 * w:
                continue
            if u + cw <= b < u + 1.4 * cw:
                mid = (x + w + u) // 2
                cols[i:i + 1] = [(a, mid), (mid, b)]
            elif i + 1 < len(cols) and x + w <= b <= u:
                mid, end = cols[i + 1]
                if not (mid <= u and u + cw <= end < u + 1.4 * cw):
                    continue
            else:
                continue
            row.setdefault('dotted_pair', {}).update({a: 'none', mid: 'gorgon_dot_l'})


def _separate_apli(row: dict) -> None:
    """Separate the kentemata before a dotted apostrophos and a running elaphron."""
    if 'row_mask' not in row or 'neume_scale' not in row:
        return
    cols, mask, scale = row['cols'], row['row_mask'], row['neume_scale']
    for i in range(len(cols) - 2):
        (a, b), (c, d), (e, f) = cols[i:i + 3]
        if (max(c - b, e - d) > 4 * scale or not 90 * scale < b - a < 140 * scale
                or not 43 * scale < d - c < 77 * scale or not 70 * scale < f - e < 120 * scale):
            continue
        # A lower curve crosses the two gaps between the upper signs.
        stats = cv2.connectedComponentsWithStats(mask[:, a:f])[2][1:]
        pieces = sorted(r for r in stats.tolist() if r[4] > 25 * scale ** 2)
        if len(pieces) != 7:
            continue
        left, right, curve, note, dot, first, last = pieces
        x, y, w, h, area = left
        if not (0.17 < w / (b - a) < 0.29 and 0.7 * w < h < 1.3 * w
                and all(abs(v - u) < 0.22 * w for v, u in zip(right[:4], (x + w, y, w, h)))
                and abs(right[4] - area) < 0.2 * area):
            continue
        if not (abs(note[1] - y) < 0.4 * h and 1.45 * w < note[2] < 2.5 * w
                and 0.8 * h < note[3] < 1.5 * h and note[0] > right[0] + right[2]):
            continue
        if not (curve[1] > note[1] + note[3] and curve[2] > 3 * w
                and curve[0] + curve[2] > first[0] and 0.20 * w < dot[2] < 0.6 * w
                and 0.20 * h < dot[3] < 0.6 * h and dot[1] > curve[1]
                and note[0] < dot[0] < note[0] + note[2]):
            continue
        if not (abs(first[1] - last[1]) < 0.3 * h and abs(first[1] - y) < 0.3 * h
                and first[0] + first[2] <= last[0] < first[0] + first[2] + 0.3 * w):
            continue
        start, stop = a + note[0], a + first[0]
        cols[i:i + 3] = [(a, a + right[0] + right[2]), (start, stop), (stop, f)]
        row.setdefault('apli', set()).add(start)


def _apli_under_curve(crop: np.ndarray) -> bool:
    """Find one duration dot inside the lower curve of an oligon."""
    pieces = cv2.connectedComponentsWithStats((crop > 0.25).astype(np.uint8))[2][1:]
    if len(pieces) != 3:
        return False
    # The main stroke and the curve span most of the column.
    stroke, curve, dot = sorted(pieces.tolist(), key=lambda p: p[1])
    x, y, width, height, _ = stroke
    left, top, w, h, _ = curve
    a, b, u, v, area = dot
    return (width > 0.5 * crop.shape[1] and width > 5 * height
            and 0.8 * width <= w <= 1.2 * width and 3 * h <= w <= 6 * h
            and y + height < top < y + 0.4 * width and abs(left - x) < 0.25 * width
            and 0.3 * w < a + u / 2 - left < 0.65 * w and top < b and b + v <= top + h
            and 0.05 * w <= u <= 0.17 * w and 0.05 * w <= v <= 0.17 * w and area >= 0.5 * u * v)


def _accented_isons(clean, rows, columns, choices, resets, tempos):
    """Find accented isons in a run of repeated pitches."""
    accents = set()
    candidates = {}
    for i, (ri, left, right) in enumerate(columns):
        if STEP_CLASSES[choices[i]] != 'non_note' or i in resets:
            continue
        if not any(0 <= i + a and i + b < len(columns)
                   and columns[i + a][0] == columns[i + b][0] == ri
                   and STEP_CLASSES[choices[i + a]] == STEP_CLASSES[choices[i + b]] == (0,)
                   for a, b in ((-2, -1), (-1, 1), (1, 2))):
            continue
        if byz_tempo.opening_ison(clean, rows[ri], left, right, tempos,
                                  phrase_start=rows[ri - 2]['y1'] if ri >= 2 else 0,
                                  phrase_end=rows[min(ri + 1, len(rows) - 1)]['y1']):
            accents.add(i)
        # A tall tempo sign can increase the row height. Check the repeated shapes directly.
        elif byz_tempo.accented_ison(clean, rows[ri], left, right):
            candidates.setdefault(ri, []).append(i)
    for indices in candidates.values():
        if len(indices) >= 2:
            accents.update(indices)
    return accents


def _vou_root(clean: np.ndarray, row: dict, left: int, right: int) -> str | None:
    """Distinguish the diatonic and soft chromatic root signs below a Vou martyria."""
    width = right - left
    top = max(0, round(row['yc'] - 1.5 * width))
    bottom = round(row['yc'] + 2.5 * width)
    ink = (clean[top:bottom, left:right] < 160).astype(np.uint8)
    pieces = cv2.connectedComponentsWithStats(ink)[2][1:]
    for x, y, w, h, area in pieces:
        if not (0.2 * w * h < area < 0.8 * w * h and 0.4 * h <= w <= 0.8 * h and abs(top + y + h / 2 - row['yc']) < 0.5 * h
                and abs(x + w / 2 - width / 2) < 0.2 * width):
            continue
        for a, b, u, v, pixels in pieces:
            gap = b - y - h
            if pixels > 0.6 * u * v or u < 0.85 * width or not 0 <= gap < h or not 0.6 * h <= v <= 1.5 * h:
                continue
            if 0.8 * v < u < 1.4 * v and 0.25 * h < gap < 0.8 * h:
                return 'diatonic_ni'
            # The wide chromatic root has two separate dots above its horizontal stroke.
            if u > 1.8 * v and gap < 0.25 * h:
                dots = [p for p, q, r, s, _ in pieces if a < p < a + u and b <= q < b + v / 2
                        and 0.08 * h < min(r, s) <= max(r, s) < 0.28 * h]
                if len(dots) == 2 and abs(dots[0] - dots[1]) > 0.2 * h:
                    return 'soft_chromatic'
    return None


def _vou_sections(events, roots, rows, words, cadence_dy, mode, scale, home):
    """Check section headings against repeated Vou cadences before changing the scale."""
    initial = mode, scale, home
    if scale not in ('diatonic_ni', 'diatonic_di', 'soft_chromatic'):
        return initial
    starts = {0: ''}
    for i, row in enumerate(rows[1:], 1):
        previous = rows[i - 1]
        if row['yc'] - previous['yc'] < 1.55 * cadence_dy:
            continue
        heading = [w for w in words if previous['lyr_y1'] < w['top'] and w['bottom'] < row['y0']]
        if heading:
            starts[i] = ' '.join(w['text'] for w in heading)

    active = False
    for start, stop in pairwise([*starts, len(rows)]):
        text = starts[start]
        signs = {r: root for r, root in roots.items() if start <= r < stop}
        base, branch, label, explicit = _parse_scan_mode_text(text)
        diatonic = len(signs) >= 2 and set(signs.values()) == {'diatonic_ni'}
        if label:
            # A conflicting heading ends the override. Keep its original decoding.
            active = (diatonic and label == 'Tone 4' and branch in ('diatonic_di', 'diatonic_ni')
                      and (not explicit or base == 30))
            if active:
                mode, scale, home = label, 'diatonic_ni', 30
            else:
                mode, scale, home = initial
        elif active and text and signs.get(start) == 'soft_chromatic':
            # The new heading has no tone number. Keep the printed scale and leave the tone open.
            mode, scale, home = 'Byzantine (Di)', 'soft_chromatic', 32
            active = False
        else:
            active = (diatonic and scale in ('diatonic_di', 'diatonic_ni')
                      and (mode == 'Tone 4' or mode.startswith('Byzantine (')))
        if not active and scale == initial[1]:
            continue
        notes = [ev for ev in events if start <= ev['row'] < stop]
        alterations = SCALES[scale][1]
        for i, ev in enumerate(notes):
            # Lower Zo in Ke-Zo-Ke and upper Ni-Zo-Ke. Keep an ascending Zo natural.
            lower = (active and 0 < i < len(notes) - 1 and ev['dia'] == 34 and notes[i - 1]['dia'] in (33, 35)
                     and notes[i + 1]['dia'] == 33 and not ev['bar_before'] and not notes[i + 1]['bar_before'])
            if (lower or ev['scale'] != scale) and not ev.get('_explicit_pitch_mod'):
                step, alt, octave, midi = _dia_to_pitch(ev['dia'], alterations, -1 if lower else None)
                ev.update(step=step, alter=alt, octave=octave, midi=midi, scale=scale)
    return mode, scale, home


def read_byzantine_image(grey: np.ndarray, title: str = '', state_before: dict | None = None,
                         page_text: str = '', pdf_words: list[dict] | None = None,
                         ocr: bool = False, language: str | None = None,
                         excerpt: byz_excerpt.Excerpt | None = None,
                         annotation_words: list[dict] | None = None) -> dict | None:
    """Reads a scanned, photographed, or outlined Byzantine notation image into MusicXML.

    Returns the exact same score dict schema as `scorereader.byzantine.read_byzantine_page()`,
    or None when no Byzantine notation rows are detected.
    """
    seg = segment_byzantine_image(grey, deskew=True)
    seg['excerpt'] = excerpt
    if not is_byzantine_image(grey, seg):
        return None

    clean, scale, rows = seg['clean'], seg['scale'], seg['rows']
    h = clean.shape[0]
    col_meta: list[tuple[int, int, int]] = []  # (row_idx, x0, x1)
    crops_list: list[np.ndarray] = []
    for ri, r in enumerate(rows):
        _split_dotted_pair(r)
        _separate_apli(r)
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
        _check_durations(crops, time_p, wts)
    else:
        step_p, time_p, mart_p = _predict_geometric(crops)

    # Post-CNN row filtering: reject blurred lyric/title/footer rows and overlapping fake rows!
    row_col_indices: dict[int, list[int]] = {ri: [] for ri in range(len(rows))}
    for idx, (ri, start, _) in enumerate(col_meta):
        row_col_indices[ri].append(idx)
        # A mode label can hide the gorgon in the normalized crop.
        timing = rows[ri].get('dotted_pair', {}).get(start)
        if timing:
            step_p[idx] = 0
            step_p[idx, STEP_TO_ID[(-1,)]] = 1
            time_p[idx] = 0
            time_p[idx, TIME_TO_ID[timing]] = 1

    w_img = clean.shape[1]
    u_page = float(seg.get('neume_scale', scale))
    has_body_lyrics = len(rows) >= 2 and any('lyr_y0' in rw and rw['x_span'] > 0.48 * w_img for rw in rows[1:4])
    raw_dys = [rows[i + 1]['yc'] - rows[i]['yc'] for i in range(len(rows) - 1) if (rows[i + 1]['yc'] - rows[i]['yc']) >= 92.0 * scale]
    if raw_dys:
        cadence_dy = float(np.percentile(raw_dys, 65))
        min_row_dy = float(np.clip(0.68 * cadence_dy, 95.0 * scale, 142.0 * scale))
    else:
        min_row_dy = min(115.0 * scale, 120.0 * u_page)

    keep_rows: list[int] = []
    row_scores: dict[int, float] = {}
    for ri, r in enumerate(rows):
        cidxs = row_col_indices[ri]
        if not cidxs:
            continue
        preds = [int(np.argmax(step_p[i])) for i in cidxs]
        n_notes = sum(1 for p in preds if p >= 3)
        n_mart = sum(1 for p in preds if p == 2)
        n_non = sum(1 for p in preds if p == 0)
        frac_notes = n_notes / len(cidxs)
        if r.get('dipli_ending') and (not used_cnn or n_notes != 1 or n_mart != 1 or not any(
                pred >= 3 and time_p[i, TIME_TO_ID['dipli']] > 0.9 for pred, i in zip(preds, cidxs))):
            continue
        if r.get('klasma_ending') and (
                not used_cnn or preds != [STEP_TO_ID[r['klasma_ending']]] * (len(cidxs) - 1) + [STEP_TO_ID['martyria']]
                or time_p[cidxs[-2], TIME_TO_ID['klasma']] <= 0.9):
            continue
        # Reject header/footer/blurred-text rows with too few actual neumes (preserve 1-note + martyria concluding lines)
        if n_notes < 1 or (n_notes == 1 and n_mart == 0) or (used_cnn and frac_notes < 0.42):
            continue
        if r['yc'] > 0.91 * h and n_notes < 6 and 'lyr_y0' not in r and n_mart == 0:
            continue
        if ri == 0 and n_notes <= 2 and r['x_span'] < 0.30 * w_img:
            continue
        # Reject blurred centered title/mode header line above row 1 on degraded scans (no lyric band underneath)
        if (ri == 0 and used_cnn and has_body_lyrics and 'lyr_y0' not in r
                and r['n_wide'] <= 7
                and (frac_notes < 0.62 or r['x_span'] < 0.48 * w_img or r['cols'][0][0] > 0.19 * w_img)):
            continue
        score = n_notes - 1.2 * n_non + 0.1 * r['n_wide']
        row_scores[ri] = score
        # Deduplicate only when a fake blurred lyric band sits right under a melody row (< ~98*scale or inside its lyric band)
        prev_r = rows[keep_rows[-1]] if keep_rows else None
        in_prev_lyr = (prev_r is not None and 'lyr_y0' in prev_r
                       and (prev_r['lyr_y0'] - 8.0 * scale) <= r['yc'] <= (prev_r['lyr_y1'] + 12.0 * scale))
        if prev_r is not None and ((r['yc'] - prev_r['yc']) < min_row_dy or in_prev_lyr):
            if score > row_scores[keep_rows[-1]]:
                keep_rows[-1] = ri
        else:
            keep_rows.append(ri)

    if not keep_rows:
        return None

    # Remap rows and active columns to kept rows only
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_rows)}
    rows = [rows[old_i] for old_i in keep_rows]
    # Re-discover below-row lyric bands on any kept neume row whose lyric band was previously masked
    # by a rejected cursive-text/Arabic candidate row.
    lyr_proj_post = seg.get('lyr_proj')
    if lyr_proj_post is not None:
        win_post = max(10, int(28 * scale))
        for ri_p, r_p in enumerate(rows):
            if 'lyr_y0' in r_p:
                continue
            lo_p = max(int(r_p['y1'] + 4 * scale), int(r_p['yc'] + 42 * float(r_p.get('neume_scale', scale))))
            hi_p = min(
                int(rows[ri_p + 1]['y0'] - 20 * scale) if ri_p + 1 < len(rows) else h,
                int(r_p['y1'] + 160 * scale),
            )
            if hi_p - lo_p >= win_post:
                cs_p = np.convolve(lyr_proj_post[lo_p:hi_p], np.ones(win_post, dtype=np.int32), mode='valid')
                best_p = int(np.argmax(cs_p))
                if cs_p[best_p] >= win_post * 70 * scale:
                    r_p['lyr_y0'] = lo_p + best_p
                    r_p['lyr_y1'] = lo_p + best_p + win_post
    kept_idx = [i for i, (ri, _, _) in enumerate(col_meta) if ri in old_to_new]
    col_meta = [(old_to_new[col_meta[i][0]], col_meta[i][1], col_meta[i][2]) for i in kept_idx]
    step_p = step_p[kept_idx]
    time_p = time_p[kept_idx]
    mart_p = mart_p[kept_idx]

    # Read optional title/mode text + OCR lyrics if requested.
    # When pdf_words are available, reconstruct top-of-page header in spatial reading order (excluding bottom footers!).
    det_lang: dict = {}
    ocr_hdr, ocr_words = _ocr_header_and_lyrics(
        clean, rows, scale, use_tesseract=ocr, language_spec=language, detected=det_lang,
    )
    top_pdf_hdr = ''
    if pdf_words:
        hdr_lim = rows[0]['y_top'] + 15.0 * scale
        hdr_ws = sorted(
            [w for w in pdf_words if float(w.get('top', 1e9)) < hdr_lim],
            key=lambda w: (round(float(w.get('top', 0.0)) / max(1.0, 8.0 * scale)), float(w.get('x0', 0.0))),
        )
        top_pdf_hdr = ' '.join(w['text'] for w in hdr_ws)

    t_dia, t_scale, t_label, explicit_hdr_base = _parse_scan_mode_text(top_pdf_hdr)
    if t_dia is None:
        t_dia, t_scale, t_label, explicit_hdr_base = _parse_scan_mode_text(' '.join(t for t in (ocr_hdr, page_text) if t))

    has_new_page_hdr = (
        state_before is not None and t_dia is not None
        and (explicit_hdr_base or (t_label and t_label != state_before.get('mode')))
    )
    if state_before is not None and state_before.get('dia') is not None and not has_new_page_hdr:
        home_dia = int(state_before.get('home_dia', state_before['dia']))
        init_dia = home_dia if rows[0]['yc'] >= 0.25 * h else int(state_before['dia'])
        init_scale = (t_scale if t_dia is not None else None) or state_before.get('scale') or t_scale or 'diatonic_ni'
        mode_label = (t_label if t_dia is not None else '') or state_before.get('mode') or t_label or f'Byzantine ({STEP_TO_BYZ[init_dia % 7]})'
        locked_from_prev = True
    else:
        locked_from_prev = False
        init_dia = t_dia if t_dia is not None else 29  # default Pa (D4)
        home_dia = init_dia
        init_scale = t_scale or 'diatonic_ni'
        mode_label = t_label or f'Byzantine ({STEP_TO_BYZ[init_dia % 7]})'

    # Decode page-wide diatonic pitch trajectory with bidirectional martyria-constrained Viterbi DP
    kept_dys = [rows[i + 1]['yc'] - rows[i]['yc'] for i in range(len(rows) - 1)]
    kept_cadence_dy = float(np.percentile(kept_dys, 35)) if kept_dys else 220.0 * scale
    if used_cnn:
        init_dia, chosen_sids, reset_actions = _viterbi_decode_page(
            step_p,
            mart_p,
            col_meta,
            rows,
            init_dia=init_dia,
            t_dia=t_dia,
            mode_label=mode_label,
            explicit_hdr_base=explicit_hdr_base,
            locked_from_prev=locked_from_prev,
            cadence_dy=kept_cadence_dy,
        )
        if state_before is None or has_new_page_hdr:
            home_dia = init_dia
        if not locked_from_prev and not t_label and t_dia is None:
            mode_label = f'Byzantine ({STEP_TO_BYZ[init_dia % 7]})'
        if mode_label == 'Tone 4' and init_dia == 30 and init_scale == 'diatonic_di':
            init_scale = 'diatonic_ni'
    else:
        n_cls_g = min(len(STEP_CLASSES), int(step_p.shape[1]))
        chosen_sids = [int(np.argmax(step_p[i, :n_cls_g])) for i in range(len(col_meta))]
        reset_actions = {}

    scan_tempos = [] if pdf_words else byz_tempo.scanned_words(grey)
    accents = _accented_isons(clean, rows, col_meta, chosen_sids, reset_actions, scan_tempos)

    # Emit Byzantine events cleanly along the decoded pitch trajectory
    key_fifths, alter_map_init = SCALES.get(init_scale, (0, {}))
    alter_map = dict(alter_map_init)
    cur_dia = init_dia
    pending_bar = False
    roots = {}
    events: list[dict] = []

    for idx, (ri, x0, x1) in enumerate(col_meta):
        s_id = chosen_sids[idx]
        s_cls = STEP_CLASSES[s_id]
        if idx in accents:
            s_cls = (0,)
        if s_cls == 'non_note':
            act_entry = reset_actions.get(idx)
            if act_entry is not None and act_entry[0] == 'stanza':
                cur_dia = act_entry[1]
            continue
        if s_cls == 'barline':
            pending_bar = True
            continue
        if s_cls == 'martyria':
            # The martyria classifier uses index 3 for Vou. Check the root below the note name.
            if used_cnn and step_p[idx, s_id] * mart_p[idx, 3] >= 0.9:
                if root := _vou_root(clean, rows[ri], x0, x1):
                    roots[ri] = root
            act_entry = reset_actions.get(idx)
            if act_entry is not None:
                act_kind, target_dia = act_entry
                if act_kind == 'stanza':
                    cur_dia = target_dia
                elif act_kind == 'snap':
                    prev_diff = abs(target_dia - cur_dia)
                    cur_dia = target_dia
                    if events and prev_diff <= 4:
                        step_l, alt, oct_, midi = _dia_to_pitch(cur_dia, alter_map)
                        events[-1].update(dia=cur_dia, step=step_l, alter=alt, octave=oct_, midi=midi)
            pending_bar = True
            continue

        steps = s_cls  # tuple of int deltas
        t_id = int(np.argmax(time_p[idx]))
        t_kind = TIME_CLASSES[t_id] if time_p[idx, t_id] >= 0.40 else 'none'
        if (steps == (-1,) and t_kind in ('none', 'dipli') and len(rows[ri]['cols']) >= 2
                and x0 == rows[ri]['cols'][-1][0]
                and events and events[-1]['row'] == ri and events[-1]['melisma_cont']
                and events[-1]['x0'] == rows[ri]['cols'][-2][0] and _closing_durations(rows[ri])):
            t_kind = 'dipli'
            if events[-1]['length'] == 1:
                events[-1]['length'] = Fraction(2)
        if steps == (-1,) and x0 in rows[ri].get('apli', ()):
            t_kind = 'klasma'
        if (steps in ((1, 1), (0, 1)) and t_kind in ('none', 'gorgon') and 'row_mask' in rows[ri]
                and _dotted_gorgon(rows[ri]['row_mask'][:, x0:x1])):
            t_kind = 'heteron_2note'
        if t_kind == 'none':
            crop = crops[kept_idx[idx]]
            if ((steps == (1,) and _apli_under_curve(crop))
                    or (time_p[idx, TIME_TO_ID['klasma']] >= 0.08 and _klasma_below(crop))):
                t_kind = 'klasma'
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
        if t_kind == 'gorgon_first' and len(emitted) == 1:
            # gorgon_first is a multi-note compound timing; on a 1-note column only treat as gorgon if confident
            g_prob = float(time_p[idx, t_id]) + float(time_p[idx, TIME_TO_ID['gorgon']])
            t_kind = 'gorgon' if g_prob >= 0.65 else 'none'
        elif t_kind == 'half_self' and (len(emitted) >= 2 or steps != (-1,)):
            # half_self (0x51 + 0x91) only applies to 1-note (-1,); on 2-note (-1, -1) compounds fall back to klasma
            t_kind = 'klasma' if float(time_p[idx, TIME_TO_ID['klasma']]) >= 0.12 else 'none'
        if t_kind == 'half_self':
            events[last_i]['length'] = Fraction(1, 2)
        elif t_kind == 'klasma':
            events[last_i]['length'] += Fraction(1)
        elif t_kind == 'dipli':
            tripli = 'row_mask' in rows[ri] and _tripli_below(rows[ri]['row_mask'][:, x0:x1])
            events[last_i]['length'] += Fraction(3 if tripli else 2)
        elif t_kind == 'gorgon_dot_l':
            if first_i > 0:
                events[first_i - 1]['length'] = Fraction(3, 2)
            events[first_i]['length'] = Fraction(1, 2)
        elif t_kind == 'gorgon_dot_r':
            if first_i > 0:
                events[first_i - 1]['length'] = Fraction(1, 2)
            events[first_i]['length'] = Fraction(3, 2)
        elif t_kind == 'argon_gorgon':
            if len(emitted) >= 2 and first_i > 0:
                prev_ev = events[first_i - 1]
                prev_ev['length'] = Fraction(3, 2) if prev_ev['length'] >= Fraction(2) else Fraction(1, 2)
                events[first_i]['length'] = Fraction(1, 2)
                events[last_i]['length'] += Fraction(1)
            elif first_i > 0:
                events[first_i - 1]['length'] = Fraction(1, 2)
                events[first_i]['length'] = Fraction(3, 2)
        elif t_kind == 'digorgon':
            if len(emitted) >= 3:
                events[emitted[0]]['length'] = Fraction(1, 2)
                events[emitted[1]]['length'] = Fraction(1, 4)
                events[emitted[2]]['length'] = Fraction(1, 4)
            elif len(emitted) == 2 and first_i > 0:
                events[first_i - 1]['length'] = Fraction(1, 2)
                events[first_i]['length'] = Fraction(1, 4)
                events[last_i]['length'] = Fraction(1, 4)
            elif first_i >= 2:
                events[first_i - 2]['length'] = Fraction(1, 2)
                events[first_i - 1]['length'] = Fraction(1, 4)
                events[first_i]['length'] = Fraction(1, 4)
        elif t_kind == 'gorgon_first':
            if first_i > 0:
                prev_ev = events[first_i - 1]
                prev_ev['length'] = Fraction(3, 2) if prev_ev['length'] >= Fraction(2) else Fraction(1, 2)
            events[first_i]['length'] = Fraction(1, 2)
        elif t_kind == 'heteron_2note':
            if len(emitted) >= 2:
                events[first_i]['length'] = Fraction(1, 4)
                events[last_i]['length'] = Fraction(3, 4)
            else:
                if first_i > 0:
                    events[first_i - 1]['length'] = Fraction(1, 4)
                events[first_i]['length'] = Fraction(3, 4)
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

    end_mode, end_scale = mode_label, init_scale
    if len(roots) >= 2:
        end_mode, end_scale, home_dia = _vou_sections(
            events, roots, rows, pdf_words or (), kept_cadence_dy, mode_label, init_scale, home_dia,
        )

    # Keep lyric OCR separate from complete instructions and tempo signs.
    words = pdf_words or byz_repeats.scan(grey, []) + scan_tempos
    if annotation_words:
        words = byz_repeats.merge_annotations(words, annotation_words)
    lyrics = [] if pdf_words else ocr_words
    repeats = []
    if words or lyrics:
        # Build row dicts in pixel coordinates compatible with byzantine._attach_lyrics (scale tolerantly!)
        s_inv = 1.0 / (4.1667 * scale)  # normalize 300-DPI px (~4.167 px/pt) -> pt-like scale for _attach_lyrics
        pt_rows = [{'y': r['y1'] * s_inv, 'top': r['y0'] * s_inv, 'size': (r['y1'] - r['y0']) * s_inv} for r in rows]

        def in_points(items):
            return [dict(text=w['text'], fontname=w.get('fontname', ''),
                         x0=w['x0'] * s_inv, x1=w['x1'] * s_inv,
                         top=w['top'] * s_inv, bottom=w['bottom'] * s_inv) for w in items]

        for ev in events:
            ev['_px_x0'], ev['_px_x1'], ev['_px_cx'] = ev['x0'], ev['x1'], ev['cx']
            ev['x0'] *= s_inv
            ev['x1'] *= s_inv
            ev['cx'] *= s_inv
        pt_words, repeats = byz_repeats.read_scan(in_points(words), in_points(lyrics), pt_rows, events)
        _attach_lyrics(events, pt_rows, pt_words)
        for ev in events:
            ev['x0'], ev['x1'], ev['cx'] = ev.pop('_px_x0'), ev.pop('_px_x1'), ev.pop('_px_cx')

    if excerpt is not None and len(rows) == 1 and excerpt.matches(rows[0]):
        excerpt.attach(events)
    parts, names, flat_notes = _build_bars_and_ison(events, key_fifths, alter_map_init)
    printed_marks = byz_repeats.attach(parts, flat_notes, repeats)
    xml = musicxml(parts, title, names)
    end_state = {'dia': cur_dia, 'home_dia': home_dia, 'scale': end_scale, 'ison': None, 'mode': end_mode}
    out_res = {
        'musicxml': xml,
        'parts': parts,
        'names': names,
        'notes': flat_notes,
        'markings': printed_marks,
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
    if det_lang.get('language'):
        out_res['detected_language'] = det_lang['language']
    return out_res
