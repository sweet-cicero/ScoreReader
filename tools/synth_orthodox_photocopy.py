#!/usr/bin/env python3
"""Orthodox Vector-to-Heavy-Photocopy NoteNet (4x80x80) Training Dataset Generator.

Samples diverse Western digital vector PDFs from the verified Antiochian (out/antiochian-music/)
and OCA (out/oca-music/) liturgical archives (Petrucci, Maestro, Anastasia, Leland, Sonata,
FinaleMaestro, Bravura, NotoMusic, Aloisen, NWC2STDA, Opus, EngraverFontSet), pairs each page
with exact ground-truth notehead coordinates and attributes from scorereader.vector.read_pdf_page(),
renders at 300 DPI via pdftoppm, stamps authentic choir photocopy clutter & pencil annotations
(thickened staff lines bridging hollow counters, parenthesized dynamics `(p)`/`(mf)`/`(Rit.)`,
mid-score bold meter digits `6/4`/`4/4`, hairpins, margin toner blots, and pencil circles over
chords), applies 8 realistic multi-generation parish heavy-photocopy degradations with sub-pixel
forward coordinate tracking, and runs ScoreReader's live clean_page -> read_layers -> read_page
pipeline to extract authentic (4, 80, 80) uint8 NoteNet patches.

Strict Guarantees:
  1. ABSOLUTE HOLDOUT QUARANTINE: Never reads, lists, inspects, or touches any *_holdout.json
     or clean_all.json manifest. Runtime assertions enforce this on every path.
  2. ZERO BASE-HYMN DUPLICATION: Normalizes base hymn slugs and samples at most 1 page per
     distinct base hymn, storing split_id=4 ('orth_synth') so trainers keep synthetic patches
     strictly in training and validate strictly on a score-level *_dev sub-split.
  3. 100% OFFLINE: Uses only local PDFs, pdftoppm, pdfplumber, OpenCV, and NumPy.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

os.environ.pop('SCOREREADER_NOTENET', None)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
cv2.setNumThreads(1)
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger('pdfminer').setLevel(logging.ERROR)

PATCH_H = 80
PATCH_W = 80
DPITCH_VALS = (-2, -1, 0, 1, 2)

PHOTOCOPY_MODES = (
    'toner_fill_heavy',
    'xerox_3rd_gen',
    'gutter_shadow_bleed',
    'broken_faded_lines',
    'curl_skew_thick',
    'merged_chords_beams',
    'speckle_highlighter',
    'low_dpi_fax_crush',
)

_PAREN_DYNAMICS = ('(p)', '(mf)', '(mp)', '(f)', '(pp)', '(Rit.)', '(rit.)', '(dim.)', '(cresc.)', '(ff)')
_BOLD_METERS = (('6', '4'), ('4', '4'), ('3', '4'), ('2', '2'), ('3', '2'), ('2', '4'))
_PENCIL_NOTES = ('middle part', 'alto', 'breath', 'hold', 'slow', 'softly')

_STRIP_TOKENS = {
    'wn', 'bn', 'dual', 'west', 'western', 'byz', 'byzantine', 'satb', 'ttbb', 'ssaa', 'ssa',
    'obikhod', 'kievan', 'greek', 'russian', 'carpatho', 'serbian', 'bulgarian', 'romanian',
    'common', 'chant', 'full', 'score', 'music', 'choir', 'choral', 'arr', 'rev', 'final',
    'htm', 'oca', 'ant', 'eng', 'english', 'arab', 'arabic', 'bilingual', 'version', 'ver',
    'page', 'pages', 'part', 'parts', 'tone', 'mode',
}


class _StopAfterNoteNetSnap(Exception):
    """Internal fast-exit sentinel raised right after pre-NoteNet snapshot capture."""


def _assert_no_holdout(path_or_str: Any) -> None:
    s = str(path_or_str).lower()
    if 'holdout' in s or 'clean_all' in s:
        raise RuntimeError(f'QUARANTINE VIOLATION: refused forbidden path {path_or_str!r}')


def _resolve_main_repo() -> Path:
    git_entry = ROOT / '.git'
    if git_entry.is_file():
        txt = git_entry.read_text(encoding='utf-8', errors='ignore').strip()
        if txt.startswith('gitdir:'):
            gitdir = Path(txt.split(':', 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (ROOT / gitdir).resolve()
            if gitdir.parent.name == 'worktrees' and gitdir.parent.parent.name == '.git':
                return gitdir.parent.parent.parent.resolve()
    fallback = Path('/home/sweet_cicero/Projects/ScoreReader')
    return fallback if fallback.is_dir() else ROOT


def _resolve_data_path(rel_or_abs: str) -> Path:
    _assert_no_holdout(rel_or_abs)
    p = Path(rel_or_abs)
    if p.exists():
        return p.resolve()
    p_root = ROOT / rel_or_abs
    if p_root.exists():
        return p_root.resolve()
    p_main = _resolve_main_repo() / rel_or_abs
    if p_main.exists():
        return p_main.resolve()
    return p_root


def _base_hymn_slug(rel_path: str) -> str:
    stem = Path(rel_path).stem.lower()
    stem = re.sub(r'\b(tone|mode)\s*[1-8]\b', '', stem)
    tokens = [t for t in re.split(r'[^a-z]+', stem) if len(t) >= 3 and t not in _STRIP_TOKENS]
    if not tokens:
        tokens = [t for t in re.split(r'[^a-z0-9]+', stem) if t]
    return '-'.join(tokens[:5]) or stem


# ---------------------------------------------------------------------------
# Pre-Degradation Choir Clutter, Thick Staff Lines & Pencil Annotations
# ---------------------------------------------------------------------------

def _stamp_choir_clutter_and_thick_staves(
    clean_render: np.ndarray,
    gt_heads_raw: list[dict],
    sx: float,
    sy: float,
    deg_mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Draws thick staff lines (0.22..0.32*sp), parenthesized dynamics, mid-staff meters, blots, and pencil circles.

    Returns (modified_u8, clutter_neg_scan_pts) where clutter_neg_scan_pts are guaranteed >1.6*sp from all GT heads.
    """
    out = clean_render.copy()
    h, w = out.shape
    gt_scan_pts = [(float(gh['cx']) * sx, float(gh['cy']) * sy) for gh in gt_heads_raw]

    by_st: dict[int, list[dict]] = {}
    for gh in gt_heads_raw:
        by_st.setdefault(int(gh['staff']), []).append(gh)

    staff_geoms: list[tuple[float, float, float, float]] = []  # (mid_y, sp_px, x0, x1)
    for gh_list in by_st.values():
        gap_pt = float(np.median([float(g['gap']) for g in gh_list]))
        mid_pt = float(np.median([float(g['cy']) + float(g['place']) * 0.5 * gap_pt for g in gh_list]))
        sp_px = gap_pt * sy
        mid_px = mid_pt * sy
        x0_px = max(10.0, min(float(g['x0']) * sx for g in gh_list) - 4.0 * sp_px)
        x1_px = min(float(w - 10), max(float(g['x1']) * sx for g in gh_list) + 2.0 * sp_px)
        staff_geoms.append((mid_px, sp_px, x0_px, x1_px))

    # 1. Thickened staff lines (0.22..0.32*sp) bridging across hollow half/whole counters on heavy photocopy modes
    if deg_mode in ('toner_fill_heavy', 'xerox_3rd_gen', 'merged_chords_beams', 'gutter_shadow_bleed') or rng.random() < 0.45:
        for mid_px, sp_px, x0_px, x1_px in staff_geoms:
            th = max(2, min(5, int(round(sp_px * float(rng.uniform(0.20, 0.31))))))
            ink_v = int(rng.integers(12, 68))
            for k_l in (-2, -1, 0, 1, 2):
                ly = int(round(mid_px + k_l * sp_px))
                if 2 <= ly < h - 2:
                    cv2.line(out, (int(round(x0_px)), ly), (int(round(x1_px)), ly), ink_v, th)

    def _far_from_gt(px: float, py: float, min_sp: float, sp_ref: float) -> bool:
        lim = min_sp * sp_ref
        return not any(abs(px - gx) <= lim and abs(py - gy) <= lim for gx, gy in gt_scan_pts)

    clutter_pts: list[tuple[float, float]] = []

    # 2. Parenthesized italic dynamics `(p)`, `(mf)`, `(Rit.)`, hairpins, and toner blots in ledger/inter-staff zones
    for mid_px, sp_px, x0_px, x1_px in staff_geoms:
        if x1_px <= x0_px + 6.0 * sp_px:
            continue
        n_dyn = int(rng.integers(1, 3)) if rng.random() < 0.75 else 0
        for _ in range(n_dyn):
            for _try in range(10):
                tx = float(rng.uniform(x0_px + 2.5 * sp_px, x1_px - 2.5 * sp_px))
                off_sp = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.6, 4.3))
                ty = mid_px + off_sp * sp_px
                if 20 < ty < h - 20 and _far_from_gt(tx, ty, 1.85, sp_px):
                    txt = _PAREN_DYNAMICS[int(rng.integers(0, len(_PAREN_DYNAMICS)))]
                    f_sc = max(0.45, sp_px / 26.0 * float(rng.uniform(0.85, 1.20)))
                    th_t = max(1, int(round(f_sc * 2.0)))
                    font = cv2.FONT_HERSHEY_TRIPLEX if rng.random() < 0.5 else (cv2.FONT_HERSHEY_COMPLEX | cv2.FONT_ITALIC)
                    (tw, th_box), _ = cv2.getTextSize(txt, font, f_sc, th_t)
                    ox = int(round(tx - 0.5 * tw))
                    oy = int(round(ty + 0.5 * th_box))
                    if _far_from_gt(tx - 0.35 * tw, ty, 1.55, sp_px) and _far_from_gt(tx + 0.35 * tw, ty, 1.55, sp_px):
                        cv2.putText(out, txt, (ox, oy), font, f_sc, int(rng.integers(18, 75)), th_t, cv2.LINE_AA)
                        clutter_pts.append((tx, ty))
                        break

        # Occasional mid-staff bold meter digits (`6/4`, `4/4`, `3/4`) in empty bar gaps far from GT noteheads
        if rng.random() < 0.40:
            for _try in range(14):
                tx = float(rng.uniform(x0_px + 3.0 * sp_px, x1_px - 2.5 * sp_px))
                if _far_from_gt(tx, mid_px - sp_px, 2.1, sp_px) and _far_from_gt(tx, mid_px + sp_px, 2.1, sp_px):
                    top_d, bot_d = _BOLD_METERS[int(rng.integers(0, len(_BOLD_METERS)))]
                    f_sc = max(0.55, sp_px / 20.0)
                    th_m = max(2, int(round(f_sc * 2.4)))
                    cv2.putText(out, top_d, (int(round(tx - 0.4 * sp_px)), int(round(mid_px - 0.15 * sp_px))),
                                cv2.FONT_HERSHEY_DUPLEX, f_sc, int(rng.integers(10, 55)), th_m, cv2.LINE_AA)
                    cv2.putText(out, bot_d, (int(round(tx - 0.4 * sp_px)), int(round(mid_px + 1.85 * sp_px))),
                                cv2.FONT_HERSHEY_DUPLEX, f_sc, int(rng.integers(10, 55)), th_m, cv2.LINE_AA)
                    clutter_pts.append((tx, mid_px - 0.9 * sp_px))
                    clutter_pts.append((tx, mid_px + 0.9 * sp_px))
                    break

        # Occasional photocopy oval toner blot / hairpin wedge on ledger lines away from GT noteheads
        if rng.random() < 0.55:
            for _try in range(10):
                bx = float(rng.uniform(x0_px + 1.5 * sp_px, x1_px - 1.5 * sp_px))
                by = mid_px + float(rng.choice([-1.0, 1.0]) * rng.uniform(2.3, 4.0)) * sp_px
                if 15 < by < h - 15 and _far_from_gt(bx, by, 1.85, sp_px):
                    if rng.random() < 0.55:
                        rx = max(2, int(round(rng.uniform(0.30, 0.75) * sp_px)))
                        ry = max(2, int(round(rng.uniform(0.22, 0.55) * sp_px)))
                        ang_b = float(rng.uniform(-35.0, 35.0))
                        cv2.ellipse(out, (int(round(bx)), int(round(by))), (rx, ry), ang_b, 0, 360,
                                    int(rng.integers(18, 85)), -1 if rng.random() < 0.6 else 2)
                    else:
                        hw = int(round(rng.uniform(1.4, 2.8) * sp_px))
                        hh = max(2, int(round(0.38 * sp_px)))
                        ibx, iby = int(round(bx)), int(round(by))
                        cv2.line(out, (ibx - hw, iby), (ibx + hw, iby - hh), int(rng.integers(25, 80)), 2)
                        cv2.line(out, (ibx - hw, iby), (ibx + hw, iby + hh), int(rng.integers(25, 80)), 2)
                    clutter_pts.append((bx, by))
                    break

    # 3. Handwritten choir director pencil circles/loops crossing directly OVER real noteheads/chords (~38% of pages)
    if gt_scan_pts and staff_geoms and rng.random() < 0.38:
        sp_med = float(np.median([sg[1] for sg in staff_geoms]))
        n_circ = int(rng.integers(1, 4))
        for _ in range(n_circ):
            gx, gy = gt_scan_pts[int(rng.integers(0, len(gt_scan_pts)))]
            rx = max(6, int(round(rng.uniform(0.95, 1.85) * sp_med)))
            ry = max(5, int(round(rng.uniform(0.85, 1.55) * sp_med)))
            ang = float(rng.uniform(-22.0, 22.0))
            pencil_col = int(rng.integers(58, 138))
            th_p = max(1, int(round(rng.uniform(0.08, 0.16) * sp_med)))
            # Slightly open/overlapping hand-drawn ellipse loop
            cv2.ellipse(out, (int(round(gx)), int(round(gy))), (rx, ry), ang,
                        int(rng.integers(-20, 15)), int(rng.integers(335, 385)),
                        pencil_col, th_p, cv2.LINE_AA)
            if rng.random() < 0.45:
                ty_n = gy - ry - 0.8 * sp_med
                if ty_n > 20 and _far_from_gt(gx, ty_n, 1.75, sp_med):
                    note_txt = _PENCIL_NOTES[int(rng.integers(0, len(_PENCIL_NOTES)))]
                    f_sc = max(0.38, sp_med / 30.0)
                    cv2.putText(out, note_txt, (max(4, int(round(gx - rx))), int(round(ty_n))),
                                cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, f_sc, pencil_col, 1, cv2.LINE_AA)
                    clutter_pts.append((gx, ty_n))

    return out, clutter_pts


# ---------------------------------------------------------------------------
# Multi-Generation Parish Heavy-Photocopy Degradation Engine (with exact fwd_xy)
# ---------------------------------------------------------------------------

def _photocopy_threshold_crush(
    out: np.ndarray,
    rng: np.random.Generator,
    cutoff_range: tuple[float, float] = (138.0, 172.0),
    gain_range: tuple[float, float] = (2.1, 4.4),
) -> np.ndarray:
    """Applies a realistic nonlinear xerox toner transfer curve (crushing grey hollows toward black/white)."""
    cutoff = float(rng.uniform(*cutoff_range))
    gain = float(rng.uniform(*gain_range))
    z = np.clip((out - cutoff) * (gain / 64.0), -10.0, 10.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    dark_floor = float(rng.uniform(4.0, 34.0))
    paper_ceil = float(rng.uniform(226.0, 254.0))
    return dark_floor + sig * (paper_ceil - dark_floor)


def _add_toner_dust_and_pinholes(
    out: np.ndarray,
    rng: np.random.Generator,
    dust_mult: float = 1.0,
    pinhole_mult: float = 1.0,
) -> np.ndarray:
    """Adds salt-and-pepper photocopy toner specks, short drum scratches, and white ink pinholes."""
    h, w = out.shape
    paper_ys, paper_xs = np.nonzero(out > 180.0)
    if len(paper_ys) > 100 and dust_mult > 0:
        n_speck = int(min(len(paper_ys) // 180, rng.integers(180, 950) * dust_mult))
        if n_speck > 0:
            pick = rng.choice(len(paper_ys), size=n_speck, replace=False)
            for idx in pick:
                px, py = int(paper_xs[idx]), int(paper_ys[idx])
                rad = int(rng.choice([1, 1, 1, 2, 2, 3]))
                cv2.circle(out, (px, py), rad, float(rng.uniform(12.0, 105.0)), -1)
        n_scr = int(rng.integers(2, 8) * dust_mult)
        for _ in range(n_scr):
            x0 = int(rng.integers(20, max(21, w - 20)))
            y0 = int(rng.integers(20, max(21, h - 20)))
            dx = int(rng.integers(-18, 19))
            dy = int(rng.integers(-12, 13))
            cv2.line(out, (x0, y0), (int(np.clip(x0 + dx, 0, w - 1)), int(np.clip(y0 + dy, 0, h - 1))),
                     float(rng.uniform(30.0, 120.0)), 1)

    ink_ys, ink_xs = np.nonzero(out < 110.0)
    if len(ink_ys) > 60 and pinhole_mult > 0:
        n_pin = int(min(len(ink_ys) // 45, rng.integers(180, 1000) * pinhole_mult))
        if n_pin > 0:
            pick = rng.choice(len(ink_ys), size=n_pin, replace=False)
            for idx in pick:
                rad = int(rng.choice([1, 1, 2]))
                cv2.circle(out, (int(ink_xs[idx]), int(ink_ys[idx])), rad, float(rng.uniform(165.0, 242.0)), -1)
    return out


def _add_gutter_and_uneven_lighting(out: np.ndarray, rng: np.random.Generator, punch_holes: bool = True) -> np.ndarray:
    """Adds curved dark binder gutter shadow, 2D uneven copier lamp shading, streaks, and optional 3-ring holes."""
    h, w = out.shape
    side = 'left' if rng.random() < 0.72 else 'right'
    shadow_w = int(rng.uniform(0.04, 0.10) * w)
    if shadow_w > 4:
        xs = np.arange(shadow_w, dtype=np.float32) / float(shadow_w)
        prof = float(rng.uniform(85.0, 175.0)) * np.exp(-3.3 * xs)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        band = (1.0 + float(rng.uniform(0.05, 0.20)) * (ys ** 2))[:, None] * prof[None, :]
        if side == 'left':
            out[:, :shadow_w] = np.clip(out[:, :shadow_w] - band, 0.0, 255.0)
            if rng.random() < 0.60:
                ew = int(rng.integers(3, 10))
                out[:, :ew] = np.minimum(out[:, :ew], float(rng.uniform(14.0, 52.0)))
        else:
            out[:, w - shadow_w:] = np.clip(out[:, w - shadow_w:] - band[:, ::-1], 0.0, 255.0)
            if rng.random() < 0.60:
                ew = int(rng.integers(3, 10))
                out[:, w - ew:] = np.minimum(out[:, w - ew:], float(rng.uniform(14.0, 52.0)))

    low_f = rng.normal(0.0, float(rng.uniform(10.0, 24.0)), size=(10, 8)).astype(np.float32)
    field = cv2.resize(low_f, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(rng.integers(2, 6))):
        horiz = rng.random() < 0.35
        sw = int(rng.integers(3, 16))
        amp = float(rng.uniform(-38.0, 24.0))
        if horiz:
            sy = int(rng.integers(0, max(1, h - sw)))
            field[sy:sy + sw, :] += amp
        else:
            sx_b = int(rng.integers(0, max(1, w - sw)))
            field[:, sx_b:sx_b + sw] += amp
    out = np.clip(out + field, 0.0, 255.0)

    if punch_holes and rng.random() < 0.65:
        rad = int(round(w * rng.uniform(0.011, 0.017)))
        cx = int(round(w * rng.uniform(0.018, 0.036)))
        for fy in (0.16, 0.50, 0.84):
            cy = int(round(h * (fy + rng.uniform(-0.015, 0.015))))
            cv2.circle(out, (cx, cy), rad, float(rng.uniform(12.0, 48.0)), -1)
    return out


def apply_orthodox_photocopy(
    clean_grey: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, Any]:
    """Applies a realistic multi-generation heavy-photocopy degradation and returns (deg_u8, fwd_xy_fn)."""
    h, w = clean_grey.shape
    out = clean_grey.astype(np.float32)
    transforms: list[Any] = []

    def _apply_rot(img: np.ndarray, max_deg: float, min_deg: float = 0.35) -> np.ndarray:
        ang = float(rng.choice([-1.0, 1.0]) * rng.uniform(min_deg, max_deg))
        sc = float(rng.uniform(0.985, 1.015))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, sc)
        warped = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)
        transforms.append(('affine', mat))
        return warped

    def _apply_curl(img: np.ndarray, max_amp: float = 14.0) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, max_amp))
        left_side = bool(rng.random() < 0.55)
        xn_1d = np.arange(w, dtype=np.float32) / max(1.0, w - 1)
        dy_1d = amp * (((1.0 - xn_1d) ** 2.4) if left_side else (xn_1d ** 2.4))
        map_y = np.clip(yy - dy_1d[None, :], 0.0, float(h - 1))
        warped = cv2.remap(img, xx, map_y, interpolation=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)
        transforms.append(('curl_x', dy_1d))
        return warped

    def _apply_wobble(img: np.ndarray, amp_px: float = 2.2) -> np.ndarray:
        gh, gw = 9, 12
        gx = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        gy = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        gx[[0, -1], :] = 0.0
        gx[:, [0, -1]] = 0.0
        gy[[0, -1], :] = 0.0
        gy[:, [0, -1]] = 0.0
        dx = cv2.resize(gx, (w, h), interpolation=cv2.INTER_CUBIC)
        dy = cv2.resize(gy, (w, h), interpolation=cv2.INTER_CUBIC)
        dx *= amp_px / max(1e-3, float(np.abs(dx).max()))
        dy *= (0.8 * amp_px) / max(1e-3, float(np.abs(dy).max()))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        warped = cv2.remap(img, np.clip(xx - dx, 0.0, float(w - 1)), np.clip(yy - dy, 0.0, float(h - 1)),
                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)
        transforms.append(('field', (dx, dy)))
        return warped

    if mode == 'toner_fill_heavy':
        if rng.random() < 0.70:
            out = _apply_rot(out, 1.2, 0.25)
        k_choices = [(2, 3), (3, 2), (3, 3), (3, 4), (4, 3)]
        kh, kw = k_choices[int(rng.integers(0, len(k_choices)))]
        out = cv2.erode(out, np.ones((kh, kw), np.uint8))
        if rng.random() < 0.80:
            ck = [(2, 2), (3, 2), (2, 3), (3, 3)][int(rng.integers(0, 4))]
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones(ck, np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.85, 1.60)))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(146.0, 184.0), gain_range=(2.4, 4.8))
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=0.9, pinhole_mult=0.6)

    elif mode == 'xerox_3rd_gen':
        out = _apply_rot(out, 1.6, 0.4)
        kh, kw = [(2, 2), (2, 3), (3, 2)][int(rng.integers(0, 3))]
        out = cv2.erode(out, np.ones((kh, kw), np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.65, 1.15)))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(136.0, 168.0), gain_range=(2.2, 3.8))
        scale_lo = float(rng.uniform(0.56, 0.76))
        lo = cv2.resize(out, (max(32, int(round(w * scale_lo))), max(32, int(round(h * scale_lo)))),
                        interpolation=cv2.INTER_AREA)
        out = cv2.resize(lo, (w, h), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.65:
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(138.0, 174.0), gain_range=(2.4, 4.2))
        out = _add_gutter_and_uneven_lighting(out, rng, punch_holes=True)
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=1.2, pinhole_mult=1.0)

    elif mode == 'gutter_shadow_bleed':
        if rng.random() < 0.75:
            out = _apply_rot(out, 1.4, 0.3)
        kh, kw = [(2, 3), (3, 2), (3, 3)][int(rng.integers(0, 3))]
        out = cv2.erode(out, np.ones((kh, kw), np.uint8))
        dx_g = int(rng.choice([-2, -1, 1, 2]))
        dy_g = int(rng.choice([-1, 0, 1]))
        m_g = np.float32([[1.0, 0.0, float(dx_g)], [0.0, 1.0, float(dy_g)]])
        ghost = cv2.warpAffine(out, m_g, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)
        alpha_g = float(rng.uniform(0.22, 0.42))
        out = np.minimum(out, 255.0 - alpha_g * (255.0 - ghost))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.65, 1.25)))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(138.0, 170.0), gain_range=(2.0, 3.8))
        out = _add_gutter_and_uneven_lighting(out, rng, punch_holes=True)
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=1.0, pinhole_mult=0.8)

    elif mode == 'broken_faded_lines':
        if rng.random() < 0.65:
            out = _apply_rot(out, 1.3, 0.25)
        patch_grid = rng.uniform(0.42, 1.35, size=(14, 10)).astype(np.float32)
        toner_map = cv2.resize(patch_grid, (w, h), interpolation=cv2.INTER_CUBIC)
        eroded_ink = cv2.dilate(out, np.ones((2, 2), np.uint8))
        bled_ink = cv2.erode(out, np.ones((2, 3), np.uint8))
        w_b = np.clip((toner_map - 0.88) / 0.45, 0.0, 1.0)
        w_e = np.clip((0.88 - toner_map) / 0.45, 0.0, 1.0)
        out = out * (1.0 - w_b - w_e) + bled_ink * w_b + eroded_ink * w_e
        for _ in range(int(rng.integers(35, 85))):
            y0 = int(rng.integers(20, max(25, h - 20)))
            x0 = int(rng.integers(20, max(60, w - 60)))
            seg_w = int(rng.integers(14, 65))
            seg_h = int(rng.choice([1, 2, 2, 3]))
            out[y0:min(h, y0 + seg_h), x0:min(w, x0 + seg_w)] = np.maximum(
                out[y0:min(h, y0 + seg_h), x0:min(w, x0 + seg_w)],
                float(rng.uniform(165.0, 244.0)),
            )
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.45, 0.95)))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(112.0, 144.0), gain_range=(1.8, 3.2))
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=0.7, pinhole_mult=1.3)

    elif mode == 'curl_skew_thick':
        out = _apply_wobble(out, amp_px=float(rng.uniform(1.4, 2.8)))
        out = _apply_curl(out, max_amp=float(rng.uniform(8.0, 16.0)))
        out = _apply_rot(out, 2.1, 0.8)
        kh, kw = [(2, 3), (3, 2), (3, 3)][int(rng.integers(0, 3))]
        out = cv2.erode(out, np.ones((kh, kw), np.uint8))
        if rng.random() < 0.70:
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.70, 1.30)))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(140.0, 174.0), gain_range=(2.2, 4.0))
        out = _add_gutter_and_uneven_lighting(out, rng, punch_holes=False)
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=1.0, pinhole_mult=0.8)

    elif mode == 'merged_chords_beams':
        if rng.random() < 0.60:
            out = _apply_rot(out, 1.1, 0.2)
        kh, kw = [(3, 2), (4, 2), (3, 3), (4, 3)][int(rng.integers(0, 4))]
        out = cv2.erode(out, np.ones((kh, kw), np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.85, 1.45)))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(146.0, 182.0), gain_range=(2.5, 4.6))
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=0.8, pinhole_mult=0.8)

    elif mode == 'speckle_highlighter':
        if rng.random() < 0.65:
            out = _apply_rot(out, 1.3, 0.25)
        kh, kw = [(2, 2), (2, 3), (3, 2)][int(rng.integers(0, 3))]
        out = cv2.erode(out, np.ones((kh, kw), np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.55, 1.15)))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(136.0, 168.0), gain_range=(2.1, 3.8))
        for _ in range(int(rng.integers(2, 6))):
            hy0 = int(rng.integers(int(0.08 * h), int(0.88 * h)))
            bh = int(rng.integers(22, 64))
            hx0 = int(rng.integers(int(0.05 * w), int(0.35 * w)))
            hx1 = int(rng.integers(int(0.55 * w), int(0.95 * w)))
            shade = float(rng.uniform(138.0, 198.0))
            band = out[hy0:min(h, hy0 + bh), hx0:hx1]
            out[hy0:min(h, hy0 + bh), hx0:hx1] = np.minimum(band, band * (shade / 255.0) + 6.0)
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=1.7, pinhole_mult=0.8)

    else:  # 'low_dpi_fax_crush'
        if rng.random() < 0.70:
            out = _apply_rot(out, 1.4, 0.3)
        scale_lo = float(rng.uniform(0.48, 0.64))
        lo_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
        lo_u8 = cv2.resize(lo_u8, (max(32, int(round(w * scale_lo))), max(32, int(round(h * scale_lo)))),
                           interpolation=cv2.INTER_AREA)
        jpg_q = int(rng.integers(24, 54))
        ok_enc, enc_buf = cv2.imencode('.jpg', lo_u8, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_q])
        if ok_enc:
            dec = cv2.imdecode(enc_buf, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                lo_u8 = dec
        out = cv2.resize(lo_u8, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        if rng.random() < 0.75:
            out = cv2.erode(out, np.ones((2, 2), np.uint8))
        out = _photocopy_threshold_crush(out, rng, cutoff_range=(140.0, 176.0), gain_range=(3.0, 5.5))
        out = _add_toner_dust_and_pinholes(out, rng, dust_mult=1.0, pinhole_mult=0.8)

    noise_sigma = float(rng.uniform(2.0, 8.5))
    out = np.clip(out + rng.normal(0.0, noise_sigma, size=out.shape), 0.0, 255.0)
    deg_u8 = out.astype(np.uint8)

    def fwd_xy(sx_in: float, sy_in: float) -> tuple[float, float]:
        px, py = float(sx_in), float(sy_in)
        for kind, param in transforms:
            if kind == 'affine':
                nx = float(param[0, 0] * px + param[0, 1] * py + param[0, 2])
                ny = float(param[1, 0] * px + param[1, 1] * py + param[1, 2])
                px, py = nx, ny
            elif kind == 'curl_x':
                ix = int(np.clip(round(px), 0, w - 1))
                py = py + float(param[ix])
            elif kind == 'field':
                dx_f, dy_f = param
                ox, oy = px, py
                for _ in range(4):
                    ix = int(np.clip(round(ox), 0, w - 1))
                    iy = int(np.clip(round(oy), 0, h - 1))
                    ox = px + float(dx_f[iy, ix])
                    oy = py + float(dy_f[iy, ix])
                px, py = ox, oy
        return float(np.clip(px, 0.0, w - 1.0)), float(np.clip(py, 0.0, h - 1.0))

    return deg_u8, fwd_xy


# ---------------------------------------------------------------------------
# Archive Candidate Discovery (Strictly Zero Holdout)
# ---------------------------------------------------------------------------

def discover_orthodox_candidates(
    antiochian_dir: Path,
    oca_dir: Path,
    target_pages: int,
    seed: int = 202612,
) -> list[tuple[str, str, int, str, int]]:
    """Selects ~target_pages diverse Orthodox vector PDF candidates (1 page per unique base hymn)."""
    _assert_no_holdout(antiochian_dir)
    _assert_no_holdout(oca_dir)
    rng = np.random.default_rng(seed)

    ant_by_font: dict[str, list[tuple[str, Path, int]]] = {}
    inv_p = antiochian_dir / 'library_inventory.json'
    if inv_p.is_file():
        inv = json.loads(inv_p.read_text(encoding='utf-8'))
        for item in inv.get('files', ()):
            if item.get('category') not in ('vector_western', 'vector_dual'):
                continue
            if not item.get('has_west_font'):
                continue
            rel = item['rel_path']
            pdf_p = antiochian_dir / rel
            if not pdf_p.is_file():
                continue
            fonts = [str(f) for f in (item.get('fonts') or ())]
            primary_font = 'Other'
            for wf in ('Petrucci', 'Anastasia', 'Leland', 'NotoMusic', 'FinaleMaestro', 'Bravura',
                       'EngraverFont', 'Opus', 'Sonata', 'Emmentaler', 'Maestro'):
                if any(wf.lower() in f.lower() for f in fonts):
                    primary_font = wf
                    break
            max_pg = min(4, max(1, int(item.get('pages', 1))))
            ant_by_font.setdefault(primary_font, []).append((rel, pdf_p, max_pg))

    for flist in ant_by_font.values():
        rng.shuffle(flist)

    oca_by_cat: dict[str, list[tuple[str, Path]]] = {}
    cat_p = oca_dir / 'catalog.json'
    if cat_p.is_file():
        cat = json.loads(cat_p.read_text(encoding='utf-8'))
        for item in cat.get('files', ()):
            rel = item['rel_path']
            pdf_p = oca_dir / rel
            if not pdf_p.is_file():
                pdf_p = oca_dir / 'pdfs' / rel
            if not pdf_p.is_file():
                continue
            top_cat = Path(rel).parts[0] if Path(rel).parts else 'misc'
            oca_by_cat.setdefault(top_cat, []).append((rel, pdf_p))

    for clist in oca_by_cat.values():
        rng.shuffle(clist)

    want_ant = int(round(target_pages * 0.50 * 1.65))
    want_oca = int(round(target_pages * 0.50 * 1.75))

    seen_slugs: set[str] = set()
    ant_picks: list[tuple[str, str, int]] = []
    font_keys = sorted(ant_by_font.keys())
    made_progress = True
    while len(ant_picks) < want_ant and made_progress:
        made_progress = False
        for fk in font_keys:
            bucket = ant_by_font[fk]
            while bucket:
                rel, pdf_p, max_pg = bucket.pop()
                slug = _base_hymn_slug(rel)
                if slug in seen_slugs:
                    continue
                seen_slugs.add(slug)
                ant_picks.append(('ant', str(pdf_p), max_pg))
                made_progress = True
                break
            if len(ant_picks) >= want_ant:
                break

    oca_picks: list[tuple[str, str, int]] = []
    cat_keys = sorted(oca_by_cat.keys())
    made_progress = True
    while len(oca_picks) < want_oca and made_progress:
        made_progress = False
        for ck in cat_keys:
            bucket = oca_by_cat[ck]
            while bucket:
                rel, pdf_p = bucket.pop()
                slug = _base_hymn_slug(rel)
                if slug in seen_slugs:
                    continue
                seen_slugs.add(slug)
                oca_picks.append(('oca', str(pdf_p), 3))
                made_progress = True
                break
            if len(oca_picks) >= want_oca:
                break

    interleaved: list[tuple[str, str, int]] = []
    for i in range(max(len(ant_picks), len(oca_picks))):
        if i < len(oca_picks):
            interleaved.append(oca_picks[i])
        if i < len(ant_picks):
            interleaved.append(ant_picks[i])

    mode_schedule = (
        'toner_fill_heavy', 'xerox_3rd_gen', 'merged_chords_beams', 'broken_faded_lines',
        'gutter_shadow_bleed', 'toner_fill_heavy', 'curl_skew_thick', 'speckle_highlighter',
        'low_dpi_fax_crush', 'xerox_3rd_gen', 'toner_fill_heavy', 'merged_chords_beams',
    )
    tasks: list[tuple[str, str, int, str, int]] = []
    for idx, (src_tag, pdf_s, max_pg) in enumerate(interleaved):
        mode = mode_schedule[idx % len(mode_schedule)]
        tasks.append((src_tag, pdf_s, max_pg, mode, seed + idx * 257))
    return tasks


# ---------------------------------------------------------------------------
# Per-Page Worker: Vector GT -> 300-DPI Heavy Photocopy -> Live OMR -> 4x80x80 Patches
# ---------------------------------------------------------------------------

def _scan_to_clean_mapper(places: list[dict], staves: list[dict], margin_x: int):
    def _map_xy(x_s: float, y_s: float) -> tuple[float, float, int] | None:
        if not places:
            return None
        best_item = None
        best_dy = 1e9
        for sys_idx, pl in enumerate(places):
            all_src: list[float] = []
            all_tgt: list[float] = []
            for si_k, tgt_rows in zip(pl['staves'], pl['lines']):
                st_s = staves[si_k]
                xc = float(np.clip(x_s, st_s['left'], st_s['right']))
                for pts, tr in zip(st_s['lines'], tgt_rows):
                    xs_p = [pt[0] for pt in pts]
                    ys_p = [pt[1] for pt in pts]
                    all_src.append(float(np.interp(xc, xs_p, ys_p)))
                    all_tgt.append(float(tr))
            if not all_src:
                continue
            order = np.argsort(all_src)
            src_arr = np.array(all_src, dtype=np.float64)[order]
            tgt_arr = np.array(all_tgt, dtype=np.float64)[order]
            if y_s < src_arr[0]:
                dy = float(src_arr[0] - y_s)
            elif y_s > src_arr[-1]:
                dy = float(y_s - src_arr[-1])
            else:
                dy = 0.0
            if dy < best_dy:
                best_dy = dy
                best_item = (sys_idx, pl, src_arr, tgt_arr)
        if best_item is None:
            return None
        sys_idx, pl, src_arr, tgt_arr = best_item
        xc_out = float(margin_x) + (x_s - float(pl['left']))
        yc_out = float(y_s + np.interp(y_s, src_arr, tgt_arr - src_arr))
        return xc_out, yc_out, sys_idx

    return _map_xy


_EARLY_STOP_ACTIVE = False
_ORIG_NN_PREDICT = None


def _install_fast_snap_hook():
    global _ORIG_NN_PREDICT
    from scorereader import notenet as NN
    if getattr(NN.predict, '_orth_hooked', False):
        return
    _ORIG_NN_PREDICT = NN.predict

    def _hooked(layers, heads, weights=None):
        probs = _ORIG_NN_PREDICT(layers, heads, weights=weights)
        if probs is not None and heads:
            patches = NN.extract_patches(
                layers, heads, in_ch=4, patch_h=PATCH_H, patch_w=PATCH_W, round_place=True,
            )
            layers['_v9_nn_snap'] = {
                'heads': list(heads),
                'id_to_idx': {id(h): i for i, h in enumerate(heads)},
                'pre_place': [float(h['place']) for h in heads],
                'pre_cy': [float(h['cy']) for h in heads],
                'pre_cx': [float(h['cx']) for h in heads],
                'pre_staff': [int(h['staff']) for h in heads],
                'pre_hollow': [bool(h.get('hollow')) for h in heads],
                'patches': patches,
                'probs': probs,
            }
            if _EARLY_STOP_ACTIVE:
                raise _StopAfterNoteNetSnap()
        return probs

    _hooked._orth_hooked = True  # type: ignore[attr-defined]
    NN.predict = _hooked


def _process_one_candidate(task: tuple[str, str, int, str, int]) -> tuple[list[tuple], dict[str, int]]:
    global _EARLY_STOP_ACTIVE
    src_tag, pdf_str, max_probe_pg, deg_mode, seed = task
    _assert_no_holdout(pdf_str)
    cv2.setNumThreads(1)
    logging.getLogger('pdfminer').setLevel(logging.ERROR)

    import pdfplumber
    from scorereader import cli, notenet as NN, reader, vector
    from scorereader.layers import read_layers
    from scorereader.page import MARGIN_X, clean_page, flat_paper
    from scorereader.staves import find_staves
    from scorereader.systems import find_systems, lost_staves
    from scorereader.words import word_bands

    _install_fast_snap_hook()
    rng = np.random.default_rng(seed)
    pdf_path = Path(pdf_str)
    stats = {'ok_page': 0, 'matched': 0, 'missed_gt': 0, 'real_fp': 0, 'clutter_fp': 0, 'live_err': 0}

    chosen_pno = None
    vec_res = None
    pg_w = pg_h = 0.0
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            n_pg = min(len(pdf.pages), max(1, max_probe_pg))
            for pno in range(1, n_pg + 1):
                pg = pdf.pages[pno - 1]
                if pg.images:
                    continue
                res = vector.read_pdf_page(pdf_path, pno)
                if res is not None and len(res.get('heads') or ()) >= 14 and int(res.get('staves') or 0) >= 1:
                    chosen_pno = pno
                    vec_res = res
                    pg_w = float(pg.width)
                    pg_h = float(pg.height)
                    break
    except Exception:
        return [], stats

    if chosen_pno is None or vec_res is None or pg_w <= 10.0 or pg_h <= 10.0:
        return [], stats

    clean_render, _ = cli.load(pdf_path, chosen_pno)
    if clean_render is None or clean_render.size == 0:
        return [], stats
    h_img, w_img = clean_render.shape[:2]
    sx = float(w_img) / pg_w
    sy = float(h_img) / pg_h

    gt_heads_raw = vec_res['heads']
    staged_render, clutter_scan_pts = _stamp_choir_clutter_and_thick_staves(
        clean_render, gt_heads_raw, sx, sy, deg_mode, rng,
    )
    deg_grey, fwd_xy = apply_orthodox_photocopy(staged_render, deg_mode, rng)

    g_flat = flat_paper(deg_grey)
    staves = find_staves(g_flat)
    if not staves:
        return [], stats
    systems = find_systems(g_flat, staves)
    staves, systems = lost_staves(g_flat, staves, systems)
    clean, places = clean_page(g_flat, staves, systems)
    if not places:
        return [], stats

    sid = f'orth_{src_tag}_{_base_hymn_slug(pdf_path.name)}_p{chosen_pno}_{deg_mode}'
    L = read_layers(clean, places)
    L['words'] = word_bands(L)
    _EARLY_STOP_ACTIVE = True
    try:
        reader.read_page(clean, places, title=sid, layers=L)
    except _StopAfterNoteNetSnap:
        pass
    except Exception:
        _EARLY_STOP_ACTIVE = False
        return [], stats
    finally:
        _EARLY_STOP_ACTIVE = False

    if not L.get('staves'):
        return [], stats
    snap = L.get('_v9_nn_snap')
    if snap is None or not snap.get('heads'):
        return [], stats

    map_to_clean = _scan_to_clean_mapper(places, staves, MARGIN_X)
    staves_clean = L['staves']
    global_sp = float(L['space'])

    gt_by_staff: dict[int, list[dict]] = {}
    for gh in gt_heads_raw:
        gt_by_staff.setdefault(int(gh['staff']), []).append(gh)

    # Match each GT staff to its exact 5-line detected staff on `clean` (verifying zero 1-line staff shift!)
    gt_staff_to_clean_si: dict[int, int] = {}
    for gt_si, gh_list in gt_by_staff.items():
        gap_pt = float(np.median([float(h['gap']) for h in gh_list]))
        mid_pt = float(np.median([float(h['cy']) + float(h['place']) * 0.5 * gap_pt for h in gh_list]))
        med_x_pt = float(np.median([float(h['cx']) for h in gh_list]))
        gt_lines_clean: list[float] = []
        ok_lines = True
        for k_line in (-2, -1, 0, 1, 2):
            ly_pt = mid_pt + k_line * gap_pt
            xd, yd = fwd_xy(med_x_pt * sx, ly_pt * sy)
            mc = map_to_clean(xd, yd)
            if mc is None:
                ok_lines = False
                break
            gt_lines_clean.append(mc[1])
        if not ok_lines or len(gt_lines_clean) != 5:
            continue
        gt_arr = np.array(gt_lines_clean, dtype=np.float64)
        best_si = None
        best_err = 1e9
        for ci, cst in enumerate(staves_clean):
            c_rows = np.array(cst['rows'], dtype=np.float64)
            if len(c_rows) != 5:
                continue
            max_line_err = float(np.max(np.abs(c_rows - gt_arr)))
            sp_c = float(cst.get('space') or global_sp)
            if max_line_err <= 0.30 * sp_c and max_line_err < best_err:
                best_err = max_line_err
                best_si = ci
        if best_si is not None:
            gt_staff_to_clean_si[gt_si] = best_si

    if not gt_staff_to_clean_si:
        return [], stats

    all_gt_clean_pts: list[tuple[float, float]] = []
    mapped_gt: list[dict] = []
    for gh in gt_heads_raw:
        xd, yd = fwd_xy(float(gh['cx']) * sx, float(gh['cy']) * sy)
        mc = map_to_clean(xd, yd)
        if mc is None:
            continue
        xc, yc, _ = mc
        all_gt_clean_pts.append((xc, yc))
        gt_si = int(gh['staff'])
        if gt_si not in gt_staff_to_clean_si:
            continue
        clean_si = gt_staff_to_clean_si[gt_si]
        is_breve = bool(gh.get('breve'))
        is_whole = bool(gh.get('whole')) and not is_breve
        is_hollow = bool(gh.get('hollow'))
        if is_breve:
            yk = -100
        elif is_whole:
            yk = 2
        elif is_hollow:
            yk = 1
        else:
            yk = 0
        ydt = -100 if is_breve else (1 if gh.get('dot') else 0)
        if yk == 0:
            max_t = max((int(v) for v in (gh.get('tails') or {}).values()), default=0)
            yfl = min(2, max(0, max_t))
        else:
            yfl = -100
        sg = gh.get('sign')
        yac = 0 if sg is None else (1 if sg == 1 else (2 if sg == -1 else 3))
        mapped_gt.append({
            'clean_si': clean_si,
            'cx': xc,
            'cy': yc,
            'place': int(gh['place']),
            'y_kind': yk,
            'y_dot': ydt,
            'y_flags': yfl,
            'y_acc': yac,
            'breve': is_breve,
        })

    if not mapped_gt:
        return [], stats

    snap_heads = snap['heads']
    snap_patches = snap['patches']
    snap_probs = snap['probs']
    snap_pre_place = snap['pre_place']
    snap_pre_cx = snap['pre_cx']
    snap_pre_cy = snap['pre_cy']
    snap_pre_staff = snap['pre_staff']

    cand_pairs: list[tuple[float, int, int]] = []
    for s_i in range(len(snap_heads)):
        st_i = snap_pre_staff[s_i]
        sp_s = float(staves_clean[st_i].get('space') or global_sp) if 0 <= st_i < len(staves_clean) else global_sp
        cx_s, cy_s = snap_pre_cx[s_i], snap_pre_cy[s_i]
        for g_i, mg in enumerate(mapped_gt):
            if mg['clean_si'] != st_i:
                continue
            dx = abs(cx_s - mg['cx'])
            dy = abs(cy_s - mg['cy'])
            if dx <= 0.65 * sp_s and dy <= 1.15 * sp_s:
                cand_pairs.append((dx + 0.85 * dy, s_i, g_i))
    cand_pairs.sort(key=lambda t: t[0])

    matched_s: dict[int, int] = {}
    matched_g: set[int] = set()
    for _, s_i, g_i in cand_pairs:
        if s_i not in matched_s and g_i not in matched_g:
            matched_s[s_i] = g_i
            matched_g.add(g_i)

    if len(matched_g) < max(8, int(0.45 * len(mapped_gt))):
        return [], stats

    stats['ok_page'] = 1
    samples: list[tuple] = []
    sp_code = 4  # orth_synth (kept 100% in train split, never validation)

    # 1. Matched live pre-NoteNet heads
    for s_i, g_i in sorted(matched_s.items()):
        mg = mapped_gt[g_i]
        pre_pl_i = int(round(float(snap_pre_place[s_i])))
        d_step = mg['place'] - pre_pl_i
        y_dp = DPITCH_VALS.index(d_step) if -2 <= d_step <= 2 else -100
        yk, ydt, yfl, yac = mg['y_kind'], mg['y_dot'], mg['y_flags'], mg['y_acc']
        if yk == -100 and y_dp == -100:
            continue

        is_e = 0
        for yt_v, k_nm in ((yk, 'kind'), (y_dp, 'dpitch'), (ydt, 'dot'), (yfl, 'flags'), (yac, 'acc')):
            if yt_v < 0:
                continue
            pr = snap_probs[k_nm][s_i]
            if int(np.argmax(pr)) != yt_v or float(pr[yt_v]) < 0.72:
                is_e = 1
                break
        if not is_e and snap_heads[s_i].get('from_handdet') and float(snap_probs['kind'][s_i][3]) >= 0.25:
            is_e = 1

        stats['matched'] += 1
        if is_e:
            stats['live_err'] += 1
        samples.append((snap_patches[s_i], yk, y_dp, ydt, yfl, yac, sp_code, is_e, sid))

    # 2. Unmatched live pre-NoteNet OMR candidate heads -> 100% verified real OMR false positives on degraded staves!
    verified_clean_staves = set(gt_staff_to_clean_si.values())
    for s_i in range(len(snap_heads)):
        if s_i in matched_s:
            continue
        st_i = snap_pre_staff[s_i]
        if st_i not in verified_clean_staves:
            continue
        sp_s = float(staves_clean[st_i].get('space') or global_sp)
        cx_s, cy_s = snap_pre_cx[s_i], snap_pre_cy[s_i]
        if any(abs(cx_s - gx) <= 1.15 * sp_s and abs(cy_s - gy) <= 1.35 * sp_s for gx, gy in all_gt_clean_pts):
            continue
        pk3 = float(snap_probs['kind'][s_i][3])
        is_e = 1 if pk3 < 0.65 else 0
        stats['real_fp'] += 1
        if is_e:
            stats['live_err'] += 1
        samples.append((snap_patches[s_i], 3, -100, -100, -100, -100, sp_code, is_e, sid))

    # 3. Missed or heavily-bled GT heads (especially toner-filled half/whole notes, flags, dots, accidentals!)
    extra_gt_heads: list[dict] = []
    extra_gt_labels: list[tuple[int, int, int, int, int]] = []
    for g_i, mg in enumerate(mapped_gt):
        if mg['breve'] or mg['y_kind'] < 0:
            continue
        is_missed = g_i not in matched_g
        is_high_value = (mg['y_kind'] in (1, 2) or mg['y_dot'] == 1 or mg['y_flags'] >= 1 or mg['y_acc'] >= 1)
        if not is_missed and not (is_high_value and deg_mode in ('toner_fill_heavy', 'xerox_3rd_gen', 'merged_chords_beams') and rng.random() < 0.45):
            continue
        if is_missed and not is_high_value and rng.random() > 0.40:
            continue
        st_i = mg['clean_si']
        cst = staves_clean[st_i]
        sp_s = float(cst.get('space') or global_sp)
        jx = float(mg['cx'] + rng.uniform(-0.10, 0.10) * sp_s)
        jy = float(mg['cy'] + rng.uniform(-0.32, 0.32) * sp_s)
        est_place = (float(cst['rows'][2]) - jy) / (0.5 * sp_s)
        d_step = mg['place'] - int(round(est_place))
        if not (-2 <= d_step <= 2):
            continue
        extra_gt_heads.append({'staff': st_i, 'cx': jx, 'cy': jy, 'place': est_place})
        extra_gt_labels.append((mg['y_kind'], DPITCH_VALS.index(d_step), mg['y_dot'], mg['y_flags'], mg['y_acc']))
        if len(extra_gt_heads) >= 30:
            break

    if extra_gt_heads:
        ext_patches = NN.extract_patches(L, extra_gt_heads, in_ch=4, patch_h=PATCH_H, patch_w=PATCH_W, round_place=True)
        for j_e, (yk, ydp, ydt, yfl, yac) in enumerate(extra_gt_labels):
            stats['missed_gt'] += 1
            samples.append((ext_patches[j_e], yk, ydp, ydt, yfl, yac, sp_code, 1, sid))

    # 4. Explicit hard-negative patches on stamped `(p)`, `(mf)`, `(Rit.)`, bold `6/4` meters, hairpins, blots, & barlines
    neg_pts: list[dict] = []
    for csx, csy in clutter_scan_pts:
        xd, yd = fwd_xy(csx, csy)
        mc = map_to_clean(xd, yd)
        if mc is None:
            continue
        xc_n, yc_n, _ = mc
        best_si = min(verified_clean_staves, key=lambda si_c: abs(float(staves_clean[si_c]['rows'][2]) - yc_n))
        sp_n = float(staves_clean[best_si].get('space') or global_sp)
        if abs(float(staves_clean[best_si]['rows'][2]) - yc_n) <= 5.5 * sp_n:
            est_pl = (float(staves_clean[best_si]['rows'][2]) - yc_n) / (0.5 * sp_n)
            neg_pts.append({'staff': best_si, 'cx': xc_n, 'cy': yc_n, 'place': est_pl, '_hard': True})

    for gt_si, bxs in (vec_res.get('bars') or {}).items():
        if int(gt_si) in gt_staff_to_clean_si and bxs:
            clean_si = gt_staff_to_clean_si[int(gt_si)]
            mid_y = float(staves_clean[clean_si]['rows'][2])
            for bx_pt in bxs[:2]:
                xd, yd = fwd_xy(float(bx_pt) * sx, mid_y)
                mc = map_to_clean(xd, yd)
                if mc is not None:
                    neg_pts.append({'staff': clean_si, 'cx': mc[0], 'cy': mid_y, 'place': 0.0, '_hard': False})

    safe_negs: list[dict] = []
    for np_pt in neg_pts:
        sp_n = float(staves_clean[np_pt['staff']].get('space') or global_sp)
        if not any(abs(np_pt['cx'] - gx) <= 1.35 * sp_n and abs(np_pt['cy'] - gy) <= 1.35 * sp_n for gx, gy in all_gt_clean_pts):
            safe_negs.append(np_pt)
        if len(safe_negs) >= 14:
            break
    if safe_negs:
        np_arr = NN.extract_patches(L, safe_negs, in_ch=4, patch_h=PATCH_H, patch_w=PATCH_W, round_place=True)
        for j_n, np_pt in enumerate(safe_negs):
            stats['clutter_fp'] += 1
            is_h = 1 if np_pt.get('_hard') else 0
            samples.append((np_arr[j_n], 3, -100, -100, -100, -100, sp_code, is_h, sid))

    return samples, stats


# ---------------------------------------------------------------------------
# Enhanced thick_dev Active-Learning Patch Extractor & Dev-Only Merger
# ---------------------------------------------------------------------------

def _extract_thick_dev_enhanced(workers: int = 15) -> list[tuple]:
    """Re-extracts thick_dev (15 scores) with live OMR FP mining + dropped-note rescue + uncertainty mining enabled!

    Previously extract_notenet_v9_data.py disabled row_allow_fp, row_drops rescue, and uncertainty is_err=1 on thick_dev.
    Here we enable them strictly on well-aligned thick_dev staves (n_row_miss < 12) where alignment is locked.
    """
    from bench import eval_f1
    from scorereader import notenet as NN, reader
    from scorereader.layers import read_layers
    from scorereader.starts import hymn_key
    from scorereader.words import word_bands
    from tools.extract_notenet_v9_data import (
        _install_hook,
        _key_alter,
        _len_to_kind_dot_flags,
        _midi_from_clef_place,
        _pnum,
        _step_from_midi_shift,
    )

    man_p = _resolve_data_path('out/eval/thick_dev.json')
    res_dir = _resolve_data_path('out/eval/r6_5f_thick_dev')
    _assert_no_holdout(man_p)
    _assert_no_holdout(res_dir)
    man = json.loads(man_p.read_text(encoding='utf-8'))
    assert man['split'] == 'thick_dev'
    truth_dir = Path(man['truth_dir'])

    _BASE_MIDI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    _install_hook()

    all_thick: list[tuple] = []
    tot_fp = tot_resc = tot_err = 0
    for case in man['cases']:
        sid = case['id']
        truth = json.loads((truth_dir / f'{sid}.json').read_text(encoding='utf-8'))
        lps = sorted(res_dir.glob(f'{sid}-p*.layout.json'), key=_pnum)
        imgs_places = []
        for lp in lps:
            pp = lp.with_name(lp.name.replace('.layout.json', '.clean.png'))
            if pp.exists():
                img = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    imgs_places.append((img, json.loads(lp.read_text(encoding='utf-8'))['clean_page'], lp))
        if not imgs_places:
            continue

        starts_all, layers_list = [], []
        for img, places, _ in imgs_places:
            L = read_layers(img, places)
            L['words'] = word_bands(L)
            starts_all.append(reader.page_starts(img, places, layers=L))
            layers_list.append(L)

        k_hymn = hymn_key(starts_all) if len(starts_all) >= 2 else None
        page_outs = []
        clefs_by_width: dict[int, list[str]] = {}
        key_before = clefs_before = ties_before = meter_before = None
        for (img, places, lp), L in zip(imgs_places, layers_list):
            pw = max((len(p['lines']) for p in places), default=0) if places else 0
            page_cb = clefs_by_width.get(pw, clefs_before) if pw else clefs_before
            out = reader.read_page(
                img, places, title=sid,
                key_before=key_before, clefs_before=page_cb,
                key_hymn=k_hymn, ties_before=ties_before,
                layers=L, meter_before=meter_before,
            )
            page_outs.append((out, L, lp))
            if out.get('staves'):
                key_before = out.get('key', key_before)
                sc = out.get('system_clefs')
                if sc:
                    clefs_by_width[len(sc)] = sc
                    clefs_before = sc
                ties_before = out.get('ties_out') or None
                if out.get('meter'):
                    meter_before = out['meter']

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            page_offsets = []
            cur_off = Fraction(0)
            for p_idx, (p_out, _, _) in enumerate(page_outs):
                p_num = case['pages'][p_idx] if p_idx < len(case['pages']) else (p_idx + 1)
                tx = tdp / f'{sid}-p{p_num}.musicxml'
                tx.write_text(p_out['musicxml'], encoding='utf-8')
                page_offsets.append(cur_off)
                try:
                    cur_off += eval_f1.read_musicxml(tx)['length']
                except Exception:
                    pass

            page_head_lookup = []
            page_snaps = []
            for p_out, L, _ in page_outs:
                hds = L.get('ocr_heads') or []
                page_snaps.append(L.get('_v9_nn_snap'))
                by_st: dict[int, list[tuple[int, dict]]] = {}
                for hi, hd in enumerate(hds):
                    by_st.setdefault(int(hd['staff']), []).append((hi, hd))
                page_head_lookup.append(by_st)

            note_meta_by_row: dict[int, dict[tuple, list[list[dict]]]] = {}
            active_ties: dict[tuple[int, int], list[tuple[Fraction, list[dict], Fraction]]] = {}
            staff_info_by_page: list[dict[int, tuple[int, str, int, float]]] = []
            for p_idx, (p_out, L, _) in enumerate(page_outs):
                st_info: dict[int, tuple[int, str, int, float]] = {}
                staff_info_by_page.append(st_info)
                if not p_out.get('parts'):
                    continue
                staves = L['staves']
                sp = float(L['space'])
                p_off = page_offsets[p_idx]
                p_key = int(p_out.get('key', 0))
                st_keys = p_out.get('staff_keys') or {}
                row_to_clef: dict[int, str] = {}
                for row_i, part_bars in enumerate(p_out['parts']):
                    row_to_clef[row_i] = str(next((b.get('clef') for b in part_bars if b.get('clef')), 'G'))
                for si_s, st_s in enumerate(staves):
                    rn = int(st_s.get('number', 0))
                    ky = int(st_keys[si_s] if isinstance(st_keys, list) and si_s < len(st_keys)
                             else (st_keys.get(si_s, p_key) if isinstance(st_keys, dict) else p_key))
                    st_info[si_s] = (rn, row_to_clef.get(rn, 'G'), ky, float(st_s.get('space') or sp))

                det_by_key: dict[tuple[int, int], list[dict]] = {}
                for dn in p_out.get('notes') or []:
                    si_dn = dn.get('staff')
                    if si_dn is not None and 0 <= int(si_dn) < len(staves):
                        r_dn = int(staves[int(si_dn)].get('number', 0))
                        det_by_key.setdefault((r_dn, int(dn.get('bar', -1))), []).append(dn)

                for row_i, part_bars in enumerate(p_out['parts']):
                    row_map = note_meta_by_row.setdefault(row_i, {})
                    b_on = p_off
                    for bar_i, bar in enumerate(part_bars):
                        b_len = Fraction(0)
                        for n in (*(bar.get('notes') or ()), *(bar.get('rests') or ())):
                            if not n.get('grace'):
                                b_len = max(b_len, eval_f1.frac(n['onset']) + eval_f1.frac(n['length']))
                        if b_len == 0 and bar.get('pad_length'):
                            b_len = max(b_len, eval_f1.frac(bar['pad_length']))
                        elif bar.get('pad_to'):
                            b_len = max(b_len, eval_f1.frac(bar['pad_to']))
                        for n in bar['notes']:
                            if n.get('rest') or n.get('grace'):
                                continue
                            nx = float(n.get('x', -1e9))
                            n_midi = int(n['midi'])
                            dn_match = next((dn for dn in det_by_key.get((row_i, bar_i), ())
                                             if int(dn['midi']) == n_midi and abs(float(dn.get('x', -1e9)) - nx) <= 2.0), None)
                            best_hi, best_d = None, 1e9
                            if dn_match is not None:
                                si = int(dn_match['staff'])
                                ny = float((dn_match.get('mark') or {}).get('y', -1e9))
                                for hi, hd in page_head_lookup[p_idx].get(si, ()):
                                    d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny)
                                    if d < best_d:
                                        best_d, best_hi = d, (hi, si, hd)
                            if best_hi is None or best_d > 1.5 * sp:
                                continue
                            hi, si, hd = best_hi
                            snap = page_snaps[p_idx]
                            snap_idx = snap['id_to_idx'].get(id(hd)) if snap is not None else None
                            if snap_idx is None:
                                continue
                            g_on = eval_f1.frac(b_on + eval_f1.frac(n['onset']))
                            g_len = eval_f1.frac(n['length'])
                            t_start, t_stop = bool(n.get('tie_start')), bool(n.get('tie_stop'))
                            _sg_raw = ((dn_match or {}).get('mark') or {}).get('sign')
                            meta_entry = {
                                'p_idx': p_idx, 'h_idx': hi, 'si': si, 'snap_idx': snap_idx, 'hd': hd,
                                'step': str(n['step']), 'alter': int(n['alter']), 'octave': int(n['octave']),
                                'key': st_info[si][2], 'tie': bool(t_start or t_stop), 'note_len': g_len,
                                'sign': _sg_raw if _sg_raw is not None else hd.get('sign'),
                                'cx': float(hd['cx']), 'sp': st_info[si][3],
                            }
                            t_key = (row_i, n_midi)
                            if t_stop and active_ties.get(t_key):
                                m_ci = next((ci for ci, (c_on, _, c_len) in enumerate(active_ties[t_key]) if c_on + c_len == g_on), 0)
                                c_on, c_list, c_len = active_ties[t_key][m_ci]
                                c_list.append(meta_entry)
                                new_len = c_len + g_len
                                if t_start:
                                    active_ties[t_key][m_ci] = (c_on, c_list, new_len)
                                else:
                                    active_ties[t_key].pop(m_ci)
                                    row_map.setdefault((c_on, new_len, n_midi), []).append(c_list)
                            elif t_start:
                                active_ties.setdefault(t_key, []).append((g_on, [meta_entry], g_len))
                            else:
                                row_map.setdefault((g_on, g_len, n_midi), []).append([meta_entry])
                        b_on += b_len

            for (row_i, n_midi), chains in active_ties.items():
                for c_on, c_list, c_len in chains:
                    note_meta_by_row.setdefault(row_i, {}).setdefault((c_on, c_len, n_midi), []).append(c_list)

            out_xml = eval_f1.read_case_outputs(tdp, case)
            layout = case['layout']
            if layout == [['melody', 'ison']] and len(out_xml['notes']) == 2:
                layout = [['melody'], ['ison']]
            staves_xml = eval_f1.split_by_clef(out_xml['notes'], len(layout))
            actual = [eval_f1.reader_tokens(s) for s in staves_xml]
            expected = [eval_f1.truth_tokens(truth, parts) for parts in layout]
            chosen = eval_f1.match_staves(expected, actual)

            dropped_by_row: dict[int, list[dict]] = {}
            for p_idx, (p_out, L, _) in enumerate(page_outs):
                snap = page_snaps[p_idx]
                if snap is None:
                    continue
                kept_ids = {id(h) for h in (L.get('ocr_heads') or ())}
                st_info = staff_info_by_page[p_idx]
                for s_i, h_raw in enumerate(snap['heads']):
                    if id(h_raw) in kept_ids or float(snap['probs']['kind'][s_i][3]) < 0.15:
                        continue
                    si_d = snap['pre_staff'][s_i]
                    if si_d not in st_info:
                        continue
                    tr, cl, ky, sp_d = st_info[si_d]
                    pre_pl_i = int(round(snap['pre_place'][s_i]))
                    dropped_by_row.setdefault(tr, []).append({
                        'p_idx': p_idx, 'si': si_d, 'snap_idx': s_i,
                        'cx': snap['pre_cx'][s_i], 'sp': sp_d, 'pre_place': snap['pre_place'][s_i],
                        'midi': _midi_from_clef_place(cl, pre_pl_i, ky),
                        'clef': cl, 'key': ky, 'hd': h_raw, 'patch': snap['patches'][s_i],
                        'pk': snap['probs']['kind'][s_i], 'rescued': False,
                    })

            for row_i, (parts, exp_tok) in enumerate(zip(layout, expected)):
                idx = chosen[row_i]
                if idx is None or idx not in note_meta_by_row:
                    continue
                rd_tok = actual[idx]
                row_map = note_meta_by_row[idx]
                _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
                n_row_miss = sum(1 for e_k, r_k in pairs if e_k is not None and r_k is None)
                # Enable FP mining strictly on well-aligned thick_dev staves (n_row_miss < 10)!
                row_allow_fp = (n_row_miss < 10)

                pair_chains: dict[int, list[dict]] = {}
                for pk_i, (_, ri) in enumerate(pairs):
                    if ri is not None:
                        rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                        chains = row_map.get((rd_on, rd_len, rd_midi))
                        if chains:
                            pair_chains[pk_i] = chains.pop(0)

                def _pos_le(a, b, tol_sp=1.8):
                    if a[0] != b[0]:
                        return a[0] < b[0]
                    if a[1] != b[1]:
                        return a[1] < b[1]
                    return a[2] <= b[2] + tol_sp * max(a[3], b[3])

                # Rescue NoteNet-dropped real notes on thick_dev!
                row_drops = dropped_by_row.get(idx, [])
                if row_drops and n_row_miss < 18:
                    for pk_i, (ei, ri) in enumerate(pairs):
                        if ei is None or ri is not None:
                            continue
                        _, exp_len, exp_midi = exp_tok[ei]
                        prev_p = next(((pair_chains[bk][0]['p_idx'], pair_chains[bk][0]['si'], pair_chains[bk][0]['cx'], pair_chains[bk][0]['sp'])
                                       for bk in range(pk_i - 1, -1, -1) if pairs[bk][0] is not None and pairs[bk][1] is not None and bk in pair_chains), None)
                        next_p = next(((pair_chains[fw][0]['p_idx'], pair_chains[fw][0]['si'], pair_chains[fw][0]['cx'], pair_chains[fw][0]['sp'])
                                       for fw in range(pk_i + 1, len(pairs)) if pairs[fw][0] is not None and pairs[fw][1] is not None and fw in pair_chains), None)
                        if prev_p is None and next_p is None:
                            continue
                        cands = [dr for dr in row_drops if not dr['rescued'] and abs(dr['pre_place']) <= 6.5
                                 and (prev_p is None or _pos_le(prev_p, (dr['p_idx'], dr['si'], dr['cx'], dr['sp'])))
                                 and (next_p is None or _pos_le((dr['p_idx'], dr['si'], dr['cx'], dr['sp']), next_p))
                                 and dr['midi'] == int(exp_midi)]
                        if len(cands) == 1:
                            dr = cands[0]
                            has_rs = any(not s.get('lost') for s in (dr['hd'].get('stems') or ()))
                            yk_r, ydt_r, yfl_r = _len_to_kind_dot_flags(exp_len, has_rs)
                            if yk_r >= 0:
                                dr['rescued'] = True
                                tot_resc += 1
                                all_thick.append((dr['patch'], yk_r, 2, ydt_r, yfl_r, -100, 2, 1, sid))

                seen_heads: set[tuple[int, int]] = set()
                for pk_i, (ei, ri) in enumerate(pairs):
                    if ri is None or pk_i not in pair_chains:
                        continue
                    rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                    meta_chain = pair_chains[pk_i]
                    if ei is None:
                        if not row_allow_fp or len(meta_chain) != 1:
                            continue
                        near_miss = any(pairs[nb][1] is None for nb in range(max(0, pk_i - 3), min(len(pairs), pk_i + 4)))
                        same_p = any(pairs[nb][1] is None and pairs[nb][0] is not None and int(exp_tok[pairs[nb][0]][2]) == int(rd_midi)
                                     for nb in range(max(0, pk_i - 10), min(len(pairs), pk_i + 11)))
                        if near_miss or same_p:
                            continue
                        meta = meta_chain[0]
                        hd_fp = meta['hd']
                        hs_fp = hd_fp.get('symnet')
                        sym_p = float(hs_fp[0] + hs_fp[1] + hs_fp[2] + hs_fp[3]) if hs_fp is not None else 0.0
                        # Guard against labeling real unprinted chord/refrain notes inside the staff as FPs:
                        # focus on HandDet proposals, ledger/margin blots (|place| >= 4.2), or non-crisp SymNet < 0.88!
                        if not hd_fp.get('from_handdet') and sym_p >= 0.88 and abs(float(hd_fp.get('place', 0.0))) < 4.2:
                            continue
                        hk_id = (int(meta['p_idx']), int(meta['h_idx']))
                        if hk_id in seen_heads:
                            continue
                        seen_heads.add(hk_id)
                        tot_fp += 1
                        all_thick.append((page_snaps[meta['p_idx']]['patches'][meta['snap_idx']], 3, -100, -100, -100, -100, 2, 1, sid))
                        continue

                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    dm = int(exp_midi) - int(rd_midi)
                    if abs(dm) > 4:
                        continue
                    for meta in meta_chain:
                        hk_id = (int(meta['p_idx']), int(meta['h_idx']))
                        if hk_id in seen_heads:
                            continue
                        seen_heads.add(hk_id)
                        snap = page_snaps[meta['p_idx']]
                        s_i = meta['snap_idx']
                        pre_pl_i = int(round(float(snap['pre_place'][s_i])))
                        post_pl_i = int(round(float(meta['hd']['place'])))
                        d_applied = post_pl_i - pre_pl_i
                        y_kind = y_dpitch = y_dot = y_flags = y_acc = -100
                        if not meta['tie']:
                            has_rs = any(not s.get('lost') for s in (meta['hd'].get('stems') or ()))
                            allow_sw = (exp_len == Fraction(4) and rd_len in (Fraction(1), Fraction(2), Fraction(3)))
                            y_kind, y_dot, y_flags = _len_to_kind_dot_flags(exp_len, has_rs, allow_stemmed_whole=allow_sw)
                        st_name, cur_alt, cur_oct, k_sig = meta['step'], meta['alter'], meta['octave'], meta['key']
                        k_alt = _key_alter(st_name, k_sig)
                        if dm == 0:
                            if -2 <= d_applied <= 2:
                                y_dpitch = DPITCH_VALS.index(d_applied)
                            sg_v = meta['sign']
                            y_acc = 1 if sg_v in (1, 'sharp') else (2 if sg_v in (-1, 'flat') else (3 if sg_v in (0, 'natural') else (0 if cur_alt == k_alt else -100)))
                        else:
                            matched_d = [d for d in (-2, -1, 1, 2) if _step_from_midi_shift(st_name, cur_oct, d, k_sig) == int(exp_midi)]
                            if len(matched_d) == 1 and abs(dm) >= 2:
                                d_tot = d_applied + matched_d[0]
                                if -2 <= d_tot <= 2 and not (abs(d_tot) == 2 and abs(float(snap['pre_place'][s_i])) < 5.0):
                                    y_dpitch = DPITCH_VALS.index(d_tot)
                        is_e = 1 if (dm != 0 or (exp_len != rd_len and not meta['tie'])) else 0
                        if not is_e:
                            for yt_v, k_nm in ((y_kind, 'kind'), (y_dpitch, 'dpitch'), (y_dot, 'dot'), (y_flags, 'flags'), (y_acc, 'acc')):
                                if yt_v >= 0:
                                    pr_k = snap['probs'][k_nm][s_i]
                                    if int(pr_k.argmax()) != yt_v or float(pr_k[yt_v]) < 0.68:
                                        is_e = 1
                                        break
                        if y_kind == -100 and y_dpitch == -100 and y_dot == -100 and y_flags == -100 and y_acc == -100:
                            continue
                        if is_e:
                            tot_err += 1
                        all_thick.append((snap['patches'][s_i], y_kind, y_dpitch, y_dot, y_flags, y_acc, 2, is_e, sid))

    print(f'Enhanced thick_dev extraction: {len(all_thick)} patches (live_fp={tot_fp}, rescued={tot_resc}, hard_err={tot_err})', flush=True)
    return all_thick


def verify_and_merge_dev(
    synth_npz: Path,
    base_dev_npz: Path,
    merged_out: Path,
    refresh_thick_dev: bool = True,
) -> None:
    """Combines synthetic Orthodox heavy-photocopy patches with verified *_dev (+ mock_*) patches."""
    _assert_no_holdout(synth_npz)
    _assert_no_holdout(base_dev_npz)
    _assert_no_holdout(merged_out)

    allowed_dev_ids: set[str] = set()
    for dev_name in ('clean_dev.json', 'hand_dev.json', 'thick_dev.json'):
        mp_dev = _resolve_data_path(f'out/eval/{dev_name}')
        _assert_no_holdout(mp_dev)
        data = json.loads(mp_dev.read_text(encoding='utf-8'))
        for c in data['cases']:
            allowed_dev_ids.add(str(c['id']))

    d_base = np.load(base_dev_npz, allow_pickle=True)
    base_sids = [str(s) for s in d_base['sids']]
    illegal = {s for s in base_sids if not (s in allowed_dev_ids or s.startswith('mock_') or s.startswith('orth_'))}
    if illegal:
        raise RuntimeError(f'QUARANTINE VIOLATION in {base_dev_npz}: found non-dev sids {sorted(illegal)[:5]}')

    keys = ('patches', 'y_kind', 'y_dpitch', 'y_dot', 'y_flags', 'y_acc', 'split_id', 'is_err', 'sids')
    base_parts = {k: [d_base[k]] for k in keys}
    if refresh_thick_dev:
        # Keep all existing thick_dev anchors AND append newly mined thick_dev hard errors & live FPs
        thick_s = [s for s in _extract_thick_dev_enhanced() if int(s[7]) == 1]
        if thick_s:
            base_parts['patches'].append(np.stack([s[0] for s in thick_s], axis=0))
            base_parts['y_kind'].append(np.array([s[1] for s in thick_s], dtype=np.int16))
            base_parts['y_dpitch'].append(np.array([s[2] for s in thick_s], dtype=np.int16))
            base_parts['y_dot'].append(np.array([s[3] for s in thick_s], dtype=np.int16))
            base_parts['y_flags'].append(np.array([s[4] for s in thick_s], dtype=np.int16))
            base_parts['y_acc'].append(np.array([s[5] for s in thick_s], dtype=np.int16))
            base_parts['split_id'].append(np.array([s[6] for s in thick_s], dtype=np.uint8))
            base_parts['is_err'].append(np.array([s[7] for s in thick_s], dtype=np.uint8))
            base_parts['sids'].append(np.array([s[8] for s in thick_s], dtype=object))

    d_syn = np.load(synth_npz, allow_pickle=True)
    for k in keys:
        base_parts[k].append(d_syn[k])

    merged: dict[str, np.ndarray] = {k: np.concatenate(base_parts[k], axis=0) for k in keys}
    merged['round_place_tick'] = np.array([1], dtype=np.int32)

    merged_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(merged_out, **merged)
    sp = merged['split_id']
    print(f'Merged verified dev + Orthodox photocopy dataset -> {merged_out} '
          f'({len(sp)} total patches, {merged_out.stat().st_size / 1e6:.1f} MB)', flush=True)
    print(f'  split counts: clean_dev={(sp==0).sum()} hand_dev={(sp==1).sum()} thick_dev={(sp==2).sum()} '
          f'mock={(sp==3).sum()} orth_photocopy={(sp==4).sum()}', flush=True)


def run_self_test(antiochian_dir: Path, oca_dir: Path) -> int:
    print('Running synth_orthodox_photocopy.py --self-test (zero holdout)...', flush=True)
    blocked = False
    try:
        _assert_no_holdout('dummy_holdout_split.json')
    except RuntimeError:
        blocked = True
    assert blocked, 'Holdout quarantine guard failed to block dummy_holdout_split.json'

    cands = discover_orthodox_candidates(antiochian_dir, oca_dir, target_pages=4, seed=777)
    assert len(cands) >= 2, f'Expected >=2 candidates, got {len(cands)}'
    got_samples: list[tuple] = []
    ok_pages = 0
    for task in cands:
        s_list, st = _process_one_candidate(task)
        if st['ok_page']:
            got_samples.extend(s_list)
            ok_pages += 1
        if ok_pages >= 2:
            break
    assert ok_pages >= 1 and len(got_samples) >= 20, f'Self-test extracted too few patches: pages={ok_pages}, n={len(got_samples)}'
    p0 = got_samples[0][0]
    assert p0.shape == (4, PATCH_H, PATCH_W) and p0.dtype == np.uint8, f'Bad patch shape/dtype: {p0.shape} {p0.dtype}'
    kinds = Counter(int(s[1]) for s in got_samples if int(s[1]) >= 0)
    print(f'SELF-TEST PASS: ok_pages={ok_pages}, extracted={len(got_samples)} 4x80x80 patches, kinds={dict(kinds)}', flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description='Generate heavy-photocopy NoteNet 4x80x80 patches from Antiochian & OCA vector PDFs.')
    ap.add_argument('--antiochian-dir', default='out/antiochian-music')
    ap.add_argument('--oca-dir', default='out/oca-music')
    ap.add_argument('--out', default='/tmp/scorereader_thick/orth_photocopy_notenet.npz')
    ap.add_argument('--pages', type=int, default=260, help='Target number of degraded Orthodox vector pages (200-400)')
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--seed', type=int, default=202612)
    ap.add_argument('--combine-base', default='', help='Optional verified *_dev .npz (e.g. out/retrain_v11/notenet_v11_dev_mock.npz)')
    ap.add_argument('--combined-out', default='', help='Output path for combined *_dev + Orthodox photocopy .npz')
    ap.add_argument('--no-refresh-thick', action='store_true', help='Keep existing thick_dev patches instead of enhanced extraction')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()

    ant_dir = _resolve_data_path(args.antiochian_dir)
    oca_dir = _resolve_data_path(args.oca_dir)
    out_path = Path(args.out)
    _assert_no_holdout(out_path)

    if args.self_test:
        return run_self_test(ant_dir, oca_dir)

    tasks = discover_orthodox_candidates(ant_dir, oca_dir, target_pages=args.pages, seed=args.seed)
    tasks = tasks[:int(round(args.pages * 1.35))]
    t0 = time.time()
    print(f'Generating Orthodox heavy-photocopy NoteNet (4x{PATCH_H}x{PATCH_W}) patches from up to {len(tasks)} '
          f'unique Antiochian & OCA hymns (target={args.pages} pages, workers={args.workers}, ZERO holdout)...',
          flush=True)

    all_samples: list[tuple] = []
    tot = Counter()
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futs = [pool.submit(_process_one_candidate, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            s_list, st = fut.result()
            if st['ok_page'] and tot['ok_page'] < args.pages:
                all_samples.extend(s_list)
                for k, v in st.items():
                    tot[k] += v
            if idx % 20 == 0 or tot['ok_page'] >= args.pages or idx == len(tasks):
                print(
                    f"  [{idx:3d}/{len(tasks)}] ok_pages={tot['ok_page']}/{args.pages} patches={len(all_samples)} "
                    f"(matched={tot['matched']}, missed_gt={tot['missed_gt']}, real_fp={tot['real_fp']}, "
                    f"clutter_fp={tot['clutter_fp']}, live_err={tot['live_err']}) [{time.time()-t0:.0f}s]",
                    flush=True,
                )
            if tot['ok_page'] >= args.pages:
                for pending in futs:
                    pending.cancel()
                break

    if not all_samples:
        raise RuntimeError('No samples extracted!')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        patches=np.stack([s[0] for s in all_samples], axis=0),
        y_kind=np.array([s[1] for s in all_samples], dtype=np.int16),
        y_dpitch=np.array([s[2] for s in all_samples], dtype=np.int16),
        y_dot=np.array([s[3] for s in all_samples], dtype=np.int16),
        y_flags=np.array([s[4] for s in all_samples], dtype=np.int16),
        y_acc=np.array([s[5] for s in all_samples], dtype=np.int16),
        split_id=np.array([s[6] for s in all_samples], dtype=np.uint8),
        is_err=np.array([s[7] for s in all_samples], dtype=np.uint8),
        sids=np.array([s[8] for s in all_samples], dtype=object),
        round_place_tick=np.array([1], dtype=np.int32),
    )
    print(f'Saved {len(all_samples)} Orthodox photocopy patches ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}', flush=True)
    for nm, col in (('kind', 1), ('dpitch', 2), ('dot', 3), ('flags', 4), ('acc', 5)):
        arr = np.array([s[col] for s in all_samples], dtype=np.int16)
        vals, cnts = np.unique(arr[arr >= 0], return_counts=True)
        print(f'  {nm:7s}: {dict(zip(vals.tolist(), cnts.tolist()))}', flush=True)

    if args.combine_base and args.combined_out:
        base_p = _resolve_data_path(args.combine_base)
        verify_and_merge_dev(out_path, base_p, Path(args.combined_out), refresh_thick_dev=not args.no_refresh_thick)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
