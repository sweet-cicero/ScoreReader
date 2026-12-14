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
    (3, 1),          # 23: oligon + kentema above + kentemata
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
            if y - y0 >= max(6, int(8 * scale)):
                raw.append([y0, y])
    if in_b and h - y0 >= max(6, int(8 * scale)):
        raw.append([y0, h])

    merged: list[list[int]] = []
    for b in raw:
        gap = (b[0] - merged[-1][1]) if merged else 999999
        if merged and gap <= int(42 * scale):
            sep_lyric = False
            if gap >= int(14 * scale):
                ws_b = int(wide_proj[b[0]:b[1]].sum())
                ts_b = int(text_proj[b[0]:b[1]].sum())
                flat_b = sum(
                    1 for c in ccs
                    if c[3] >= 52 * scale and c[4] <= 22 * scale and c[6] >= 3.5
                    and b[0] - 8 * scale <= c[2] + c[4] / 2.0 <= b[1] + 8 * scale
                )
                dots_b = sum(1 for dy_d in dot_ys if b[0] - 18 * scale <= dy_d <= b[1] + 18 * scale)
                if (
                    (b[1] - merged[-1][0]) > int(92 * scale)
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
        if x_span < 0.08 * w:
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
        yc = float(np.median([c[2] + c[4] / 2.0 for c in wccs]))
        rows.append({'y0': ry0, 'y1': ry1, 'yc': yc, 'n_wide': len(wccs), 'x_span': x_span})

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
        lo = int(r['y1'] + 4 * scale)
        hi = min(int(rows[ri + 1]['y0'] - 25 * scale) if ri + 1 < len(rows) else h,
                 int(r['y1'] + 160 * scale))
        if hi > lo + 10:
            win = max(10, int(28 * scale))
            for proj_arr in (text_proj, lyr_proj):
                seg = proj_arr[lo:hi]
                if len(seg) >= win:
                    cs = np.convolve(seg, np.ones(win, dtype=np.int32), mode='valid')
                    best = int(np.argmax(cs))
                    if cs[best] >= win * 100 * scale:
                        r['lyr_y0'] = lo + best
                        r['lyr_y1'] = lo + best + win
                        break

    # Segment isolated vertical neume columns in each row
    u = neume_scale
    for ri, r in enumerate(rows):
        r['neume_scale'] = neume_scale
        prev_lyr_bot = rows[ri - 1].get('lyr_y1', int(rows[ri - 1]['yc'] + 65 * scale)) if ri > 0 else 0
        y_top = max(0, max(prev_lyr_bot + int(4 * scale), int(r['yc'] - 100 * scale)))
        y_bot = min(h, min(r['lyr_y0'] - int(4 * scale) if 'lyr_y0' in r else h, int(r['yc'] + 70 * scale)))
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
                    ok_touch = (cw_col >= int(round(112.0 * u)) and fp <= max(2, int(round(6.5 * scale))) and cp <= max(2, int(round(5.0 * scale))))
                    if not (ok_bridge or ok_touch):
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
            if sp_best is None and cw_col > int(round(130.0 * max(u, 0.85 * scale))):
                m0 = a + int(0.22 * cw_col)
                m1 = b - int(0.22 * cw_col)
                sub = proj[m0:m1]
                if len(sub) > 0:
                    sp = m0 + int(np.argmin(sub))
                    if proj[sp] <= 8 * scale:
                        sp_best = sp
            if sp_best is not None:
                stack.append([sp_best + 1, b])
                stack.append([a, sp_best])
                continue
            final_cols.append((a, b))
        r['y_top'] = y_top
        r['y_bot'] = y_bot
        r['cols'] = final_cols
        r['row_mask'] = row_mask

    return {'clean': clean, 'scale': scale, 'neume_scale': neume_scale, 'rows': rows, 'lyr_proj': lyr_proj}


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
        # Spatial pyramid pooling (supports both 3x3 avg+max grid = c*9 and legacy 2x2 avg grid = c*4)
        n, c, _, _ = x.shape
        if wts['fc_w'].shape[1] == c * 9:
            grid = x.reshape(n, c, 3, 2, 3, 2)
            feat = (0.5 * (grid.mean(axis=(3, 5)) + grid.max(axis=(3, 5)))).reshape(n, c * 9)
        else:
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
                           use_tesseract: bool = False,
                           language_spec: str | None = None) -> tuple[str, list[dict]]:
    """Optionally reads title/mode text (above row 0) and lyric bands (below rows) using Tesseract."""
    if not use_tesseract or not rows:
        return '', []
    import subprocess
    import tempfile
    from . import ocr as _ocr, scripts as _scripts  # noqa: PLC0415

    prog = _ocr.program()
    if not prog:
        return '', []
    eff_lang, _, _, primary_by_code, _ = _ocr.resolve_ocr_languages(language_spec)
    eff_langs = [c for c in eff_lang.split('+') if c] or ['eng']
    h, w = clean.shape
    header_text = ''
    words: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        # 1. Read header region above row 0 to detect "Tone 4", "Plagal 2", etc.
        hdr_bot = max(0, rows[0]['y_top'] - int(4 * scale))
        if hdr_bot >= int(80 * scale):
            hp = Path(td) / 'hdr.png'
            cv2.imwrite(str(hp), clean[:hdr_bot, :])
            hdr_lg = 'eng' if 'eng' in eff_langs else eff_langs[0]
            hdr_dir = primary_by_code.get(hdr_lg)
            try:
                res = subprocess.run(
                    [prog, str(hp), 'stdout', '-l', hdr_lg, '--psm', '6']
                    + (['--tessdata-dir', hdr_dir] if hdr_dir else []),
                    capture_output=True, text=True, timeout=15,
                    env=dict(os.environ, OMP_THREAD_LIMIT='1'),
                )
                header_text = res.stdout or ''
            except (OSError, subprocess.SubprocessError):
                pass

        # 2. Read each row's lyric strip via diacritic-preserving spaced-cluster + full-strip Tesseract TSV,
        #    masking Row-0 illuminated drop-caps / overhanging neume tails, scrubbing melisma extender underlines,
        #    accumulating high-confidence intra-page vocabulary, and sorting strictly LTR.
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
            prepared_rows.append((ri, r, strip, by0, by1, top_in, bot_in))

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
                        for t_fl, _l, _rx, su_fl in fl_raw:
                            if su_fl >= 88.0:
                                t_norm = _scripts.normalize_lyric(t_fl.strip(_ocr.STOPS + _ocr.JOINS + ' '))
                                sk_fl = _ocr._non_eng_skeleton(t_norm, lkey)
                                if len(sk_fl) >= 4 and sk_fl not in page_vocab[lg]:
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
                        for t_sp, _l, _rx, su_sp in sp_toks:
                            if su_sp >= 88.0:
                                t_norm = _scripts.normalize_lyric(t_sp.strip(_ocr.STOPS + _ocr.JOINS + ' '))
                                sk_sp = _ocr._non_eng_skeleton(t_norm, lkey)
                                if len(sk_sp) >= 4 and sk_sp not in ex_voc:
                                    ex_voc[sk_sp] = t_norm
                fl_raw = fl_cache[(ri, lg)]
                if lg != 'eng':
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
    '1': 1, '1st': 1, 'one': 1, 'first': 1,
    '2': 2, '2nd': 2, 'two': 2, 'second': 2,
    '3': 3, '3rd': 3, 'three': 3, 'third': 3,
    '4': 4, '4th': 4, 'four': 4, 'fourth': 4,
    '5': 5, '5th': 5, 'five': 5, 'fifth': 5,
    '6': 6, '6th': 6, 'six': 6, 'sixth': 6,
    '7': 7, '7th': 7, 'seven': 7, 'seventh': 7,
    '8': 8, '8th': 8, 'eight': 8, 'eighth': 8,
}
_BASE_NOTE_MAP: dict[str, int] = {
    'ni': 28, 'pa': 29, 'vou': 30, 'bou': 30, 'ga': 31, 'di': 32, 'thi': 32, 'ke': 33, 'zo': 34,
}


def _parse_scan_mode_text(text: str) -> tuple[int | None, str | None, str, bool]:
    """Word-bounded mode & base-pitch parser for scanned/PDF headers (immune to copyright years like '©2020'
    and supporting 'Mode 1..8', 'Mode One Plagal', spaced 'P lagal', and explicit equations like 'Ke = A', 'Thi = G').
    Returns (base_dia, scale_name, mode_label, explicit_base).
    """
    if not text:
        return None, None, '', False
    t = text.lower()
    t = re.sub(r'\bp\s+l\s*a\s*g\s*a\s*l\b', 'plagal', t)
    t = re.sub(r'\bm\s+o\s+d\s+e\b', 'mode', t)
    t = re.sub(r'\bt\s+o\s+n\s+e\b', 'tone', t)
    t_clean = re.sub(r'(?:©|ã|\(c\))\s*\d{4}(?:\s*[/–-]\s*\d{2,4})?', ' ', t)
    t_clean = re.sub(r'\b(?:19|20)\d{2}(?:\s*[/–-]\s*(?:19|20)?\d{2})?\b', ' ', t_clean)
    t_clean = re.sub(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b', ' ', t_clean)
    t_clean = re.sub(r'\b(?:psalm|ode|heirmos|eothinon|verse|troparion)\s+\d+(?:[:.]\d+)?\b', ' ', t_clean)

    explicit_dia: int | None = None
    m_eq = re.search(r'\b(ni|pa|vou|bou|ga|di|thi|ke|zo)\s*=\s*[a-g]\b', t_clean)
    if m_eq:
        explicit_dia = _BASE_NOTE_MAP[m_eq.group(1)]

    num_tok = r'(1st|2nd|3rd|4th|5th|6th|7th|8th|first|second|third|fourth|fifth|sixth|seventh|eighth|one|two|three|four|five|six|seven|eight|[1-8])'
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
    elif re.search(r'\b(?:grave|varys)\b', t_clean):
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
            dia, scale, label = 29, 'diatonic_pa', 'Plagal 1'
        elif p_num == 2:
            if 'soft chromatic' in t_clean:
                dia, scale, label = 32, 'soft_chromatic', 'Plagal 2'
            else:
                dia, scale, label = 29, 'hard_chromatic_pa', 'Plagal 2'
        elif p_num == 3:
            dia, scale, label = 31, 'grave', 'Grave (Tone 7)'
        elif p_num == 4:
            dia, scale, label = 28, 'diatonic_ni', 'Plagal 4'
    elif mode_num is not None:
        if mode_num == 1:
            dia, scale, label = 29, 'diatonic_pa', 'Tone 1'
        elif mode_num == 2:
            dia, scale, label = 32, 'soft_chromatic', 'Tone 2'
        elif mode_num == 3:
            dia, scale, label = 31, 'diatonic_ga', 'Tone 3'
        elif mode_num == 4:
            dia, scale, label = (30, 'diatonic_ni', 'Tone 4') if 'legetos' in t_clean else (32, 'diatonic_di', 'Tone 4')
        elif mode_num == 5:
            dia, scale, label = 29, 'diatonic_pa', 'Tone 5'
        elif mode_num == 6:
            dia, scale, label = (32, 'soft_chromatic', 'Tone 6') if 'soft chromatic' in t_clean else (29, 'hard_chromatic_pa', 'Tone 6')
        elif mode_num == 7:
            dia, scale, label = 31, 'grave', 'Grave (Tone 7)'
        elif mode_num == 8:
            dia, scale, label = 28, 'diatonic_ni', 'Tone 8'

    if dia is None and explicit_dia is None:
        d_fb, s_fb, l_fb = _parse_mode_text(t_clean)
        return d_fb, s_fb, l_fb, False

    if explicit_dia is not None:
        dia = explicit_dia
        if 'soft chromatic' in t_clean:
            scale = 'soft_chromatic_ke' if dia == 33 else 'soft_chromatic'
        elif 'hard chromatic' in t_clean:
            scale = 'hard_chromatic_di' if dia == 32 else 'hard_chromatic_pa'
        elif 'diatonic' in t_clean and scale is None:
            scale = 'diatonic_ni' if dia in (28, 32) else ('diatonic_ga' if dia == 31 else 'diatonic_pa')
        scale = scale or 'diatonic_ni'
        label = label or f'Byzantine ({STEP_TO_BYZ[dia % 7]})'
        return dia, scale, label, True

    if 'soft chromatic' in t_clean:
        scale = 'soft_chromatic_ke' if dia == 33 else 'soft_chromatic'
    elif 'hard chromatic' in t_clean:
        scale = 'hard_chromatic_pa'
    return dia, scale, label, False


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
                         ocr: bool = False, language: str | None = None) -> dict | None:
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
        n_non = sum(1 for p in preds if p == 0)
        frac_notes = n_notes / len(cidxs)
        # Reject header/footer/blurred-text rows with too few actual neumes
        if n_notes < 2 or (used_cnn and frac_notes < 0.42):
            continue
        if r['yc'] > 0.91 * h and n_notes < 6:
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
            lo_p = int(r_p['y1'] + 4 * scale)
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
    ocr_hdr, ocr_words = _ocr_header_and_lyrics(clean, rows, scale, use_tesseract=ocr, language_spec=language)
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

    if state_before is not None and state_before.get('dia') is not None:
        init_dia = int(state_before['dia'])
        init_scale = state_before.get('scale') or t_scale or 'diatonic_ni'
        mode_label = state_before.get('mode') or t_label or f'Byzantine ({STEP_TO_BYZ[init_dia % 7]})'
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
            if conf >= 0.55:
                mart_cols.append((idx, best_m - 1, conf))

    # Starting-degree voting across high-confidence inline martyriai (when header did not give an explicit equation
    # like "Ke = A", since e.g. Tone 4 can start on Vou=E4 or Di=G4, Plagal 2 on Pa=D4, Di=G4, or Ke=A4!).
    # Map the winning pitch class into the canonical Byzantine vocal starting range [28..34] (or Zo3=27 in Grave)
    # rather than applying a negative shift like 29 - 3 = 26 (Low Ke = A3, one octave too low!).
    if not locked_from_prev and not explicit_hdr_base and mart_cols:
        cum = 0
        mart_cum: list[tuple[int, int]] = []
        m_map = {ci: pc for ci, pc, conf in mart_cols if conf >= 0.68}
        for idx, sid in enumerate(chosen_sids):
            cls = STEP_CLASSES[sid]
            if isinstance(cls, tuple):
                cum += sum(cls)
            elif idx in m_map:
                mart_cum.append((cum, m_map[idx]))
        if mart_cum:
            cur_pc = init_dia % 7
            best_pc = cur_pc
            best_sc = -1.0
            for cand_pc in range(7):
                hits = sum(1 for c_delta, m_pc in mart_cum if (cand_pc + c_delta) % 7 == m_pc)
                sc = hits + (0.65 if (cand_pc == cur_pc and t_dia is not None) else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    best_pc = cand_pc
            min_needed = 3 if t_dia is not None else 1
            hits_best = sum(1 for c_delta, m_pc in mart_cum if (best_pc + c_delta) % 7 == m_pc)
            hits_cur = sum(1 for c_delta, m_pc in mart_cum if (cur_pc + c_delta) % 7 == m_pc)
            if best_pc != cur_pc and hits_best >= min_needed and hits_best >= hits_cur + (2 if t_dia is not None else 1):
                lo_dia = 27 if 'Grave' in mode_label else 28
                cands_d = [7 * oct_ + best_pc for oct_ in (3, 4, 5) if lo_dia <= 7 * oct_ + best_pc <= 36]
                if cands_d:
                    init_dia = min(cands_d, key=lambda d: (abs(d - init_dia), -d))

    # Second pass: martyria-constrained Viterbi DP on every phrase between confident inline martyriai!
    if used_cnn and mart_cols:
        phrase_start = 0
        phrase_pc = init_dia % 7
        for m_col, target_pc, m_conf in mart_cols:
            if m_col > phrase_start and m_conf >= 0.62:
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

    # Third pass: emit Byzantine events cleanly with tessitura-regularized martyria snapping & octave-drift guard
    key_fifths, alter_map_init = SCALES.get(init_scale, (0, {}))
    alter_map = dict(alter_map_init)
    cur_dia = init_dia
    tess_center = float(np.clip(init_dia, 29, 33))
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
                target_pc, m_conf = mart_conf_map[idx]
                if m_conf >= 0.62:
                    # Legal Chrysanthine cadential martyria gamut: [26..35] (Low Ke=A3 to High Ni'=C5; allow Low Di=25 only when already low)
                    lo_m = 25 if (target_pc == 4 and cur_dia <= 26 and init_dia <= 29) else 26
                    hi_m = 35
                    cands_m = [7 * oct_ + target_pc for oct_ in (3, 4, 5) if lo_m <= 7 * oct_ + target_pc <= hi_m]
                    if cands_m:
                        anchor_dia = int(np.clip(cur_dia, 25, 36))
                        best_snap = min(
                            cands_m,
                            key=lambda cand: abs(cand - anchor_dia) + 0.45 * max(0.0, abs(cand - tess_center) - 2.0),
                        )
                        if best_snap != cur_dia:
                            prev_diff = abs(best_snap - cur_dia)
                            cur_dia = best_snap
                            if prev_diff <= 4:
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
        if t_kind == 'gorgon_first' and len(emitted) == 1:
            # gorgon_first is a multi-note compound timing; on a 1-note column only treat as gorgon if confident
            g_prob = float(time_p[idx, t_id]) + float(time_p[idx, TIME_TO_ID['gorgon']])
            t_kind = 'gorgon' if g_prob >= 0.65 else 'none'
        if t_kind == 'klasma':
            events[last_i]['length'] += Fraction(1)
        elif t_kind == 'dipli':
            events[last_i]['length'] += Fraction(2)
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
        pt_words = [{'text': w['text'], 'fontname': w.get('fontname', ''),
                     'x0': w['x0'] * s_inv, 'x1': w['x1'] * s_inv,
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
