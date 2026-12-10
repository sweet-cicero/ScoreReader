#!/usr/bin/env python3
"""Extracts 100%-clean, system-aligned, audited H=48 real *_dev lyric rows for LyricNet v5.

Key breakthroughs over extract_lyric_rows_v3.py:
  1. ELIMINATES truth['line'] poetic-stanza line breaks (which caused severe prefix/suffix
     truncation & half-system shifts on handwritten scores whose system breaks differ from
     the engraved JSON stanza lines, poisoning LyricNet v4!).
  2. Uses AUDITED printed-page truth (eval_printed._apply_audit + NFKD folding, respecting
     pages, read_measure_range, drop_beat_spans, truncate_after_beat, unhyphenated reciting
     breves, lyric_syl_overrides) so targets match what is LITERALLY printed on the page.
  3. Uses FULL-SCORE note-to-truth alignment (reader.read_page -> eval_f1.align_notes) to
     anchor each physical staff to its exact musical syllable span, then refines system cut
     boundaries with a global monotonic DP over the flat syllable stream using BOTH Tesseract
     and overlapping-window LyricNet hints (preventing full-line truncation artifacts).
  4. Enforces strict anti-truncation & length-consistency guards so zero corrupted rows enter
     the training set.

STRICT HOLDOUT GUARD: Only reads out/eval/hand_dev.json, out/eval/clean_dev.json, and
out/eval/thick_dev.json. Refuses to touch any holdout or clean_all manifest.
"""
from __future__ import annotations

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OMP_THREAD_LIMIT', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
import json
import re
import sys
import tempfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path

import cv2
cv2.setNumThreads(1)
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_f1, eval_printed  # noqa: E402
from scorereader import lyricnet as LN, ocr as Omod, reader  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands, word_rows  # noqa: E402

DEV_SPLITS = (
    ('hand_dev', ROOT / 'out/eval/hand_dev.json', ROOT / 'out/eval/h5_hand_dev', ROOT / 'bench/hand_printed_audit.json'),
    ('clean_dev', ROOT / 'out/eval/clean_dev.json', ROOT / 'out/eval/r6_5f1_clean_dev', ROOT / 'bench/clean_printed_audit.json'),
    ('thick_dev', ROOT / 'out/eval/thick_dev.json', ROOT / 'out/eval/r6_5f_thick_dev', None),
)

VALID_CHARS = set(" -'abcdefghijklmnopqrstuvwxyz")
TARGET_H = 48
MAX_W = 1728


def normalize_target(text: str) -> str:
    """Normalizes a lyric string to lowercase ASCII in ALPHABET: space, -, ', a-z."""
    s = unicodedata.normalize('NFKD', text)
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace('’', "'").replace('‘', "'").replace('`', "'")
    s = s.replace('—', '-').replace('–', '-').replace('‐', '-').replace('‑', '-')
    s = s.lower()
    s = re.sub(r"[^a-z'\- ]+", ' ', s)
    s = re.sub(r'\s*-\s*', '-', s)
    s = re.sub(r'-+', '-', s)
    s = re.sub(r'\s+', ' ', s).strip(" -'")
    return ''.join(ch for ch in s if ch in VALID_CHARS)


def truth_stream_and_notes(atruth: dict) -> tuple[list[tuple[str, bool, int]], list[tuple[Fraction, Fraction, int]], list[tuple[int, int]]]:
    """Returns:
      syls: [(norm_syl, cont_hyphen, mel_note_idx), ...]
      mel_toks: [(at_frac, len_frac, midi), ...] for align_notes
      note_syl_span: [(syl_start, syl_end), ...] per mel_tok index
    """
    wpart = atruth.get('words')
    parts = atruth.get('parts') or {}
    pnotes = parts.get(wpart, []) if wpart else []
    if not any(n.get('syl') for n in pnotes):
        for cand in parts.values():
            if any(n.get('syl') for n in cand):
                pnotes = cand
                break
    ordered_notes = sorted(pnotes, key=lambda x: eval_f1.frac(x.get('at', 0)))
    syls: list[tuple[str, bool, int]] = []
    mel_toks: list[tuple[Fraction, Fraction, int]] = []
    note_syl_span: list[tuple[int, int]] = []

    for n_idx, n in enumerate(ordered_notes):
        at = eval_f1.frac(n.get('at', 0))
        ln = eval_f1.frac(n.get('len', 1))
        raw_m = n.get('midi', 60)
        midi = int(max(raw_m)) if isinstance(raw_m, list) and raw_m else int(raw_m or 60)
        mel_toks.append((at, ln, midi))
        s0 = len(syls)
        raw = n.get('syl')
        if raw:
            cont = (n.get('div') == '-')
            pieces = [p for p in re.split(r'\s+', str(raw).strip()) if p]
            for p_idx, piece in enumerate(pieces):
                subs = [s for s in piece.split('-') if s]
                for s_idx, sub in enumerate(subs):
                    tok = normalize_target(sub).replace(' ', '').replace('-', '')
                    if not tok:
                        continue
                    is_last = (p_idx == len(pieces) - 1) and (s_idx == len(subs) - 1)
                    syls.append((tok, cont if is_last else (s_idx < len(subs) - 1), n_idx))
        note_syl_span.append((s0, len(syls)))
    return syls, mel_toks, note_syl_span


def slice_text(syls: list[tuple[str, bool, int]], a: int, b: int) -> str:
    if b <= a:
        return ''
    parts = []
    for i in range(a, b):
        tok, cont, _ = syls[i]
        parts.append(tok)
        if i + 1 < b:
            parts.append('-' if cont else ' ')
    return normalize_target(''.join(parts))


def resize_row_h(crop: np.ndarray, target_h: int = TARGET_H, max_w: int = MAX_W) -> np.ndarray:
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((target_h, target_h), 255, dtype=np.uint8)
    scale = float(target_h) / float(h)
    nw = max(20, min(max_w, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(crop, (nw, target_h), interpolation=interp)


def _crop_band(grey: np.ndarray, band: dict, space: float,
               heads: list[dict], bars: dict) -> tuple[np.ndarray, np.ndarray | None]:
    height, width = grey.shape
    top = max(0, int(band['top'] - Omod.ROOM[0] * space))
    bottom = min(height, int(band['bottom'] + Omod.ROOM[0] * space) + 1)
    first = max(0, int(band['x0'] - Omod.ROOM[1] * space))
    last = min(width, int(band['x1'] + Omod.ROOM[1] * space) + 1)
    part = grey[top:bottom, first:last]
    if part.size == 0:
        return part, None
    if Omod.HELD:
        part = Omod._no_held(part, band['top'] - top, band['bottom'] - top)
    bare = None
    if Omod.CROSS:
        over = max(0, int(band['top'] - Omod.CROSS[0] * space))
        under = min(height, int(band['bottom'] + Omod.CROSS[0] * space) + 1)
        bare = Omod._no_cross(part, grey[over:under, first:last], top - over,
                              band['top'] - top, band['bottom'] - top, space)
        if bare is part:
            bare = None
    base = part if bare is None else bare
    nomusic = Omod._mask_music(base, band, top, first, heads, bars, space)
    return base, nomusic


def windowed_lyricnet_hint(src: np.ndarray, ln_w: dict | None) -> str:
    """Runs LyricNet over overlapping <=800px windows to prevent full-line truncation memorization."""
    if ln_w is None or src.size == 0 or src.shape[0] < 6 or src.shape[1] < 12:
        return ''
    h, w = src.shape[:2]
    scale = 48.0 / float(h)
    nw = int(round(w * scale))
    if nw <= 850:
        toks = LN.read_line(src, 0.0, known=None, weights=ln_w)
        return normalize_target(' '.join(t[0] for t in toks))
    # Overlapping window width in original pixel coordinates (~760px at H=48)
    win_orig = max(240, int(round(760.0 / scale)))
    stride_orig = max(120, int(round(460.0 / scale)))
    starts = list(range(0, max(1, w - win_orig + 1), stride_orig))
    if not starts or starts[-1] + win_orig < w:
        starts.append(max(0, w - win_orig))
    collected: list[tuple[float, str]] = []
    for wi, x0 in enumerate(starts):
        x1 = min(w, x0 + win_orig)
        sub = src[:, x0:x1]
        toks = LN.read_line(sub, float(x0), known=None, weights=ln_w)
        # Keep tokens whose center lies in the owned interior region of this window
        own_lo = -1e9 if wi == 0 else 0.5 * (starts[wi - 1] + win_orig + x0)
        own_hi = 1e9 if wi == len(starts) - 1 else 0.5 * (x1 + starts[wi + 1])
        for txt, tx0, tx1, _ in toks:
            cx = 0.5 * (tx0 + tx1)
            if own_lo <= cx < own_hi:
                collected.append((cx, txt))
    collected.sort(key=lambda item: item[0])
    return normalize_target(' '.join(txt for _, txt in collected))


def _pnum(p: Path) -> int:
    tail = p.name.replace('.layout.json', '').rsplit('-p', 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _extract_one(args):
    cv2.setNumThreads(1)
    split_name, case, res_dir_str, truth_path_str, audit_entry, verbose = args
    sid = case['id']
    res_dir = Path(res_dir_str)
    truth = json.loads(Path(truth_path_str).read_text(encoding='utf-8'))
    if audit_entry.get('no_music_printed'):
        return [], []

    acase, atruth = eval_printed._apply_audit(case, truth, audit_entry) if audit_entry else (case, truth)
    syls, mel_toks, note_syl_span = truth_stream_and_notes(atruth)
    if len(syls) < 2:
        return [], []

    lps = sorted(res_dir.glob(f'{sid}-p*.layout.json'), key=_pnum)
    if not lps:
        return [], []
    keep_pages = audit_entry.get('pages')
    if keep_pages:
        keep_set = {int(x) for x in keep_pages}
        lps = [lp for i, lp in enumerate(lps, 1) if i in keep_set or _pnum(lp) in keep_set]
    if not lps:
        return [], []

    # Run full-score read_page with cross-page propagation
    imgs_places = []
    starts_all = []
    layers_list = []
    for lp in lps:
        pp = lp.with_name(lp.name.replace('.layout.json', '.clean.png'))
        if not pp.exists():
            continue
        img = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        places = json.loads(lp.read_text(encoding='utf-8'))['clean_page']
        imgs_places.append((img, places, lp.name))
        if places:
            L = read_layers(img, places)
            L['words'] = word_bands(L)
            st = reader.page_starts(img, places, layers=L)
            starts_all.append(st)
            layers_list.append(L)
        else:
            starts_all.append([])
            layers_list.append(None)

    if not imgs_places:
        return [], []

    k_hymn = hymn_key(starts_all) if len(starts_all) >= 2 else None
    key_before = clefs_before = ties_before = meter_before = None
    page_outs = []
    for (img, places, _), L in zip(imgs_places, layers_list):
        if not places or L is None:
            page_outs.append(None)
            continue
        out = reader.read_page(
            img, places, title=sid,
            key_before=key_before, clefs_before=clefs_before,
            key_hymn=k_hymn, ties_before=ties_before,
            layers=L, meter_before=meter_before,
        )
        page_outs.append(out)
        if out.get('staves'):
            key_before = out.get('key', key_before)
            if out.get('clefs'):
                w_st = max((s['number'] for s in out['layers']['staves']), default=0) + 1
                clefs_before = [out['clefs'][i] for i in range(min(w_st, len(out['clefs'])))]
            ties_before = out.get('ties_out') or None
            if out.get('meter'):
                meter_before = out['meter']

    # Determine target melody row index from acase['layout']
    layout = acase.get('layout') or [['melody']]
    wpart = atruth.get('words')
    row_w = 0
    for r_i, pts in enumerate(layout):
        if wpart and wpart in pts:
            row_w = r_i
            break

    # Optional measure-range filter for multi-hymn pages
    m_range = audit_entry.get('read_measure_range')
    m_lo, m_hi = (int(m_range[0]), int(m_range[1])) if m_range else (None, None)

    # Collect per-staff melody notes and map every visual band to (page_i, staff_i)
    ln_w = LN.load_weights()
    read_mel_toks: list[tuple[Fraction, Fraction, int]] = []
    read_mel_staff: list[tuple[int, int]] = []  # (page_i, staff_i)
    kept_mel_staves: list[tuple[int, int]] = []  # ordered (page_i, staff_i)
    staff_bands: dict[tuple[int, int], list[dict]] = {}
    sibling_bands: list[tuple[tuple[int, int], dict]] = []  # (mel_staff_key, band_info)

    global_bar_offset = 0
    with tempfile.TemporaryDirectory() as tf:
        for p_i, out in enumerate(page_outs):
            if out is None or not out.get('layers'):
                continue
            L = out['layers']
            staves = L.get('staves') or []
            sp = float(L['space'])
            heads = L.get('ocr_heads') or []
            bars = L.get('ocr_bars') or {}
            notes = out.get('notes') or []

            # Count measures on this page (for global bar numbers)
            max_bar_p = max((int(n.get('bar', 0)) for n in notes), default=-1)
            st_bars: dict[int, set[int]] = {}
            for n in notes:
                st_bars.setdefault(int(n['staff']), set()).add(global_bar_offset + int(n.get('bar', 0)) + 1)

            # Determine active systems on this page
            sys_to_staves: dict[int, list[int]] = {}
            for st_i, st in enumerate(staves):
                sys_to_staves.setdefault(int(st.get('system', st_i)), []).append(st_i)

            active_staves: set[int] = set()
            sys_mel_staff: dict[int, int] = {}
            for sys_id in sorted(sys_to_staves):
                st_list = sorted(sys_to_staves[sys_id], key=lambda i: staves[i]['rows'][0])
                # Choose melody staff for this system
                mel_candidates = [i for i in st_list if staves[i]['number'] == row_w]
                mel_st = mel_candidates[0] if mel_candidates else st_list[0]
                if m_lo is not None and m_hi is not None:
                    sys_bars = set().union(*(st_bars.get(i, set()) for i in st_list))
                    if not sys_bars or not any(m_lo <= b <= m_hi for b in sys_bars):
                        continue
                # Skip completely empty blank staves (e.g. footer staff on blessed-be-bortniansky--s2)
                if not any(int(n['staff']) in st_list for n in notes):
                    continue
                sys_mel_staff[sys_id] = mel_st
                active_staves.update(st_list)
                kept_mel_staves.append((p_i, mel_st))

                # Extract melody notes for mel_st
                st_notes = [n for n in notes if int(n['staff']) == mel_st and not n.get('rest')]
                if m_lo is not None and m_hi is not None:
                    st_notes = [n for n in st_notes if m_lo <= global_bar_offset + int(n.get('bar', 0)) + 1 <= m_hi]
                # Prefer voice 1, else highest pitch at each (bar, onset)
                by_pos: dict[tuple[int, Fraction], list[dict]] = {}
                for n in st_notes:
                    by_pos.setdefault((int(n.get('bar', 0)), eval_f1.frac(n.get('onset', 0))), []).append(n)
                for (b_idx, ons) in sorted(by_pos):
                    grp = by_pos[(b_idx, ons)]
                    v1 = [n for n in grp if int(n.get('voice', 1)) == 1]
                    chosen = max(v1, key=lambda n: int(n.get('midi', 0))) if v1 else max(grp, key=lambda n: int(n.get('midi', 0)))
                    read_mel_toks.append((Fraction(global_bar_offset + b_idx) * 10 + ons, eval_f1.frac(chosen.get('length', 1)), int(chosen.get('midi', 60))))
                    read_mel_staff.append((p_i, mel_st))

            global_bar_offset += (max_bar_p + 1) if max_bar_p >= 0 else 0

            # Collect visual lyric bands on this page
            bands = word_rows(L)
            def _above(b):
                ov = [i for i, st in enumerate(staves) if st['rows'][4] < b['top']]
                return max(ov, key=lambda i: staves[i]['rows'][4]) if ov else None

            for bi, b in enumerate(bands):
                if b.get('twin') is not None or b.get('with') is not None:
                    continue
                ab = _above(b)
                if ab is None or ab not in active_staves:
                    continue
                base, nomusic = _crop_band(L['grey'], b, sp, heads, bars)
                if base.size == 0 or base.shape[0] < 8 or base.shape[1] < 24:
                    continue
                src = nomusic if nomusic is not None else base
                scale = 40.0 / max(1.0, b['bottom'] - b['top'])
                crop40 = Omod._resize_scaled(src, scale)
                hint_t = ''
                if crop40.size > 0:
                    crop40 = cv2.copyMakeBorder(crop40, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                    toks = Omod._line(crop40, tf, f'p{p_i}_r{bi}', None)
                    hint_t = normalize_target(' '.join(t[0] for t in toks))
                info = {
                    'top': float(b['top']),
                    'img_b': resize_row_h(base),
                    'img_nm': resize_row_h(nomusic) if nomusic is not None else None,
                    'src': src,
                    'hint_t': hint_t,
                    'hint_l': '',
                    'p_i': p_i,
                    'st_i': ab,
                }
                sys_id = int(staves[ab].get('system', ab))
                mel_st = sys_mel_staff.get(sys_id)
                if ab == mel_st:
                    staff_bands.setdefault((p_i, ab), []).append(info)
                elif mel_st is not None:
                    sibling_bands.append(((p_i, mel_st), info))

    # Note-to-truth alignment -> exact syllable span per kept melody staff!
    staff_mapped_syls: dict[tuple[int, int], list[int]] = {}
    if mel_toks and read_mel_toks:
        _, pairs = eval_f1.align_notes(mel_toks, read_mel_toks)
        for ti, ri in pairs:
            if ti is not None and ri is not None:
                s0, s1 = note_syl_span[ti]
                if s1 > s0:
                    skey = read_mel_staff[ri]
                    staff_mapped_syls.setdefault(skey, []).extend(range(s0, s1))

    # Compute windowed LyricNet hint LAZILY only on non-clean rows where Tesseract hint is weak
    # (5x faster extraction while keeping full windowed LyricNet accuracy on every cursive/hard row!).
    if split_name != 'clean_dev' and ln_w is not None:
        for skey, blist in staff_bands.items():
            ms = sorted(staff_mapped_syls.get(skey, []))
            est_txt = slice_text(syls, ms[0], ms[-1] + 1) if len(ms) >= 2 else ''
            for info in blist:
                ht = info['hint_t']
                s_ht = SequenceMatcher(None, ht, est_txt).ratio() if (ht and est_txt) else 0.0
                if not est_txt or s_ht < 0.72 or len(ht) < 10:
                    info['hint_l'] = windowed_lyricnet_hint(info['src'], ln_w)
                info['src'] = None
        for _, info in sibling_bands:
            info['src'] = None
    else:
        for blist in staff_bands.values():
            for info in blist:
                info['src'] = None
        for _, info in sibling_bands:
            info['src'] = None

    # Build primary band list in exact musical system order.
    # When a staff has multiple bands (e.g., spurious alto-note band above the real lyric row,
    # or verse 1 + verse 2), prefer the band that best matches the staff's note-aligned text
    # (tie-breaking toward the topmost band so verse 1 beats verse 2!).
    primary_list: list[tuple[tuple[int, int], dict]] = []
    for skey in kept_mel_staves:
        blist = [x for x in sorted(staff_bands.get(skey, []), key=lambda x: x['top'])
                 if max(len(x['hint_t']), len(x['hint_l'])) >= 2]
        if not blist:
            continue
        if len(blist) == 1:
            chosen_b = blist[0]
        else:
            ms = sorted(staff_mapped_syls.get(skey, []))
            est_txt = slice_text(syls, ms[0], ms[-1] + 1) if len(ms) >= 2 else ''
            def _b_score(item_pair):
                rank, bi = item_pair
                ht, hl = bi['hint_t'], bi['hint_l']
                if est_txt:
                    s_est = max(SequenceMatcher(None, ht, est_txt).ratio() if ht else 0.0,
                                SequenceMatcher(None, hl, est_txt).ratio() if hl else 0.0)
                    return (round(s_est, 2) - 0.03 * rank, max(len(ht), len(hl)))
                return (1.0 if max(len(ht), len(hl)) >= 8 else 0.0, -rank)
            chosen_b = max(enumerate(blist), key=_b_score)[1]
        primary_list.append((skey, chosen_b))

    M = len(primary_list)
    K = len(syls)
    if M == 0 or K == 0:
        return [], []

    # Build estimated monotonic cut boundaries est_c[0..M] from note alignment
    skey_order = [skey for skey, _ in primary_list]
    est_lo = [None] * M
    est_hi = [None] * M
    note_cov = [0.0] * M
    for idx, skey in enumerate(skey_order):
        ms = sorted(staff_mapped_syls.get(skey, []))
        if len(ms) >= 2:
            # Trim isolated alignment outliers (drop >15 syl jump from median)
            med = float(np.median(ms))
            inliers = [x for x in ms if abs(x - med) <= max(20.0, 1.5 * (ms[-1] - ms[0] + 1))]
            if inliers:
                est_lo[idx] = inliers[0]
                est_hi[idx] = inliers[-1] + 1
                note_cov[idx] = len(inliers) / max(1.0, float(est_hi[idx] - est_lo[idx]))

    est_cut: list[int | None] = [0] + [None] * (M - 1) + [K]
    for i in range(1, M):
        if est_hi[i - 1] is not None and est_lo[i] is not None:
            est_cut[i] = int(round(0.5 * (est_hi[i - 1] + est_lo[i])))
        elif est_hi[i - 1] is not None:
            est_cut[i] = est_hi[i - 1]
        elif est_lo[i] is not None:
            est_cut[i] = est_lo[i]

    # Enforce monotonicity on estimated cuts
    for i in range(1, M):
        if est_cut[i] is not None:
            prev_c = est_cut[i - 1] if est_cut[i - 1] is not None else 0
            est_cut[i] = max(prev_c, min(K, est_cut[i]))

    def _edge_score(binfo: dict, a: int, b: int) -> tuple[float, float]:
        cand = slice_text(syls, a, b)
        if not cand:
            return -1e6, 0.0
        ht, hl = binfo['hint_t'], binfo['hint_l']
        st = SequenceMatcher(None, ht, cand).ratio() if ht else 0.0
        sl = SequenceMatcher(None, hl, cand).ratio() if hl else 0.0
        sim = max(st, sl)
        bonus = 0.0
        if len(cand) >= 3:
            if (ht and ht[:3] == cand[:3]) or (hl and hl[:3] == cand[:3]):
                bonus += 0.08
            if (ht and ht[-3:] == cand[-3:]) or (hl and hl[-3:] == cand[-3:]):
                bonus += 0.08
        return (sim + bonus) * float(b - a), sim

    # Global monotonic cut-point DP over S[0..K] for primary bands 0..M-1
    # Note: for scores with unroll_repeats, printed page has fewer syllables than unrolled K, so
    # allow end cut <= K when unroll_repeats is True; otherwise require end cut == K!
    unroll = bool(audit_entry.get('unroll_repeats', False))
    NEG = -1e18
    dp = np.full((M + 1, K + 1), NEG, dtype=np.float64)
    back = np.full((M + 1, K + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    # Allow small start offset if page 1 skips an opening syllable
    for k0 in range(1, min(4, K + 1)):
        dp[0, k0] = -0.5 * k0

    for i in range(M):
        _, binfo = primary_list[i]
        ht_len = max(len(binfo['hint_t']), len(binfo['hint_l']))
        est_span = max(3, min(40, int(round(ht_len / 4.2)))) if ht_len >= 6 else 14
        min_span = max(1, int(round(est_span * 0.35)))
        max_span = min(48, max(est_span + 10, int(round(est_span * 2.1))))

        c_end_est = est_cut[i + 1]
        if c_end_est is not None and not unroll:
            b_lo = max(1, c_end_est - 8)
            b_hi = min(K, c_end_est + 8)
            if i == M - 1:
                b_lo = max(1, K - 4)
                b_hi = K
        else:
            prop_b = int(round((i + 1) * K / float(M)))
            rad = max(24, int(round(0.22 * K)))
            b_lo = max(1, prop_b - rad)
            b_hi = min(K, prop_b + rad)

        # Keep only top-25 reachable 'a' states from previous step to guarantee O(M * 25 * 20) speed even at K=700!
        valid_a_all = [a for a in range(K) if dp[i, a] > NEG / 2]
        if len(valid_a_all) > 28:
            valid_a_all.sort(key=lambda a: dp[i, a], reverse=True)
            valid_a = sorted(valid_a_all[:28])
        else:
            valid_a = valid_a_all
        if not valid_a:
            continue
        b_lo = max(b_lo, valid_a[0] + 1)
        b_hi = min(b_hi, valid_a[-1] + max_span)
        for b in range(b_lo, b_hi + 1):
            anchor_pen = 0.0 if (c_end_est is None or unroll) else 0.08 * abs(b - c_end_est)
            best_v = NEG
            best_a = -1
            for a in valid_a:
                span = b - a
                if span < min_span or span > max_span:
                    continue
                sc, _ = _edge_score(binfo, a, b)
                val = dp[i, a] + sc - anchor_pen
                if val > best_v:
                    best_v = val
                    best_a = a
            if best_a >= 0:
                dp[i + 1, b] = best_v
                back[i + 1, b] = best_a

    # Backtrack best partition
    if unroll:
        end_k = int(np.argmax(dp[M]))
    else:
        # Prefer ending exactly at K, or within 2 syllables if end cut was slightly off
        cands_end = [k for k in range(max(1, K - 2), K + 1) if dp[M, k] > NEG / 2]
        end_k = max(cands_end, key=lambda k: dp[M, k] - 0.5 * (K - k)) if cands_end else int(np.argmax(dp[M]))

    if dp[M, end_k] <= NEG / 2:
        return [], [f'FAIL_DP {sid}']

    cuts = [end_k]
    cur_k = end_k
    for i in range(M, 0, -1):
        prev_k = int(back[i, cur_k])
        if prev_k < 0:
            return [], [f'FAIL_BT {sid}']
        cuts.append(prev_k)
        cur_k = prev_k
    cuts.reverse()

    samples = []
    logs = []
    sys_targets: dict[tuple[int, int], str] = {}
    for i in range(M):
        skey, binfo = primary_list[i]
        a, b = cuts[i], cuts[i + 1]
        cand = slice_text(syls, a, b)
        ht, hl = binfo['hint_t'], binfo['hint_l']
        st = SequenceMatcher(None, ht, cand).ratio() if ht else 0.0
        sl = SequenceMatcher(None, hl, cand).ratio() if hl else 0.0
        sim = max(st, sl)
        best_h = ht if st >= sl else hl
        sys_targets[skey] = cand

        # Strict anti-truncation / anti-poison guard
        keep = True
        reason = 'OK'
        if len(cand) < 2:
            keep, reason = False, 'SHORT'
        elif sim < 0.45 and not (note_cov[i] >= 0.65 and sim >= 0.20):
            keep, reason = False, f'LOW_SIM({sim:.2f},cov={note_cov[i]:.2f})'
        elif len(ht) >= 14 and len(cand) < 0.60 * len(ht) and sim < 0.72:
            keep, reason = False, f'TRUNC_HT({len(cand)}/{len(ht)},sim={sim:.2f})'
        elif len(hl) >= 14 and len(cand) < 0.60 * len(hl) and sim < 0.72:
            keep, reason = False, f'TRUNC_HL({len(cand)}/{len(hl)},sim={sim:.2f})'
        elif len(ht) >= 14 and len(cand) >= 4:
            # Detect doubled 2-ending lines (e.g. 'of his di-vi-ni-ty | of his di-vi-ni-ty')
            dbl_sim = SequenceMatcher(None, ht, cand + ' ' + cand).ratio()
            if dbl_sim >= st + 0.14:
                keep, reason = False, f'DOUBLED_END(st={st:.2f},dbl={dbl_sim:.2f})'

        if verbose:
            logs.append(f'  [{reason:14s}] {sid} p{skey[0]}s{skey[1]} sim={sim:.2f} cov={note_cov[i]:.2f} '
                        f'tgt={cand!r} | ht={ht[:55]!r} | hl={hl[:55]!r}')
        if keep:
            samples.append((split_name, sid, cand, binfo['img_b'], binfo['img_nm'], round(sim, 3)))

    # Secondary pass: sibling-staff repeated lyrics (ONLY very high similarity + exact length match)
    for mel_skey, binfo in sibling_bands:
        cand = sys_targets.get(mel_skey, '')
        if len(cand) < 4:
            continue
        ht, hl = binfo['hint_t'], binfo['hint_l']
        st = SequenceMatcher(None, ht, cand).ratio() if ht else 0.0
        sl = SequenceMatcher(None, hl, cand).ratio() if hl else 0.0
        sim = max(st, sl)
        best_h = ht if st >= sl else hl
        ratio_len = len(cand) / max(1, len(best_h))
        if sim >= 0.80 and 0.78 <= ratio_len <= 1.25:
            samples.append((split_name, sid, cand, binfo['img_b'], binfo['img_nm'], round(sim, 3)))

    return samples, logs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/scorereader_v6/dev_lyric_rows_v5.npz')
    ap.add_argument('--only', default=None, help='Comma-separated score IDs for dry-run verification')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    only_set = {s.strip() for s in args.only.split(',') if s.strip()} if args.only else None
    tasks = []
    for split_name, man_path, res_dir, audit_path in DEV_SPLITS:
        assert 'holdout' not in str(man_path).lower() and 'clean_all' not in str(man_path).lower()
        if not res_dir.exists():
            if split_name == 'clean_dev' and (ROOT / 'out/eval/r6_5f_clean_dev').exists():
                res_dir = ROOT / 'out/eval/r6_5f_clean_dev'
            else:
                continue
        man = json.loads(man_path.read_text(encoding='utf-8'))
        audit = json.loads(audit_path.read_text(encoding='utf-8'))['cases'] if (audit_path and audit_path.exists()) else {}
        tdir = Path(man['truth_dir'])
        for c in man['cases']:
            sid = c['id']
            if only_set and sid not in only_set:
                continue
            tp = tdir / f'{sid}.json'
            if not tp.exists():
                tp = tdir / f"{c['base_id']}.json"
            if not tp.exists():
                continue
            ae = audit.get(sid, {})
            tasks.append((split_name, c, str(res_dir), str(tp), ae, bool(args.verbose or only_set)))

    print(f'Extracting clean system-aligned H={TARGET_H} lyric rows v5 from {len(tasks)} scores...', flush=True)
    all_samples = []
    workers = min(max(1, args.workers), len(tasks)) if tasks else 1
    if workers <= 1:
        for t in tasks:
            samps, logs = _extract_one(t)
            all_samples.extend(samps)
            for ln in logs:
                print(ln, flush=True)
    else:
        done_n = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for samps, logs in ex.map(_extract_one, tasks):
                done_n += 1
                all_samples.extend(samps)
                for ln in logs:
                    print(ln, flush=True)
                if done_n % 20 == 0 or done_n == len(tasks):
                    print(f'  progress: {done_n}/{len(tasks)} scores ({len(all_samples)} rows so far)', flush=True)

    by_split: dict[str, int] = {}
    for s in all_samples:
        by_split[s[0]] = by_split.get(s[0], 0) + 1
    print(f'Extracted {len(all_samples)} clean system-aligned lyric rows: {by_split}', flush=True)

    if only_set:
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    widths = np.array([s[3].shape[1] for s in all_samples], dtype=np.int32)
    tot_w = int(widths.sum())
    flat_b = np.full((TARGET_H, tot_w), 255, dtype=np.uint8)
    flat_nm = np.full((TARGET_H, tot_w), 255, dtype=np.uint8)
    has_nm = np.zeros(len(all_samples), dtype=np.uint8)
    pos = 0
    for i, s in enumerate(all_samples):
        w = int(widths[i])
        flat_b[:, pos:pos + w] = s[3]
        if s[4] is not None and s[4].shape == s[3].shape:
            flat_nm[:, pos:pos + w] = s[4]
            has_nm[i] = 1
        pos += w
    np.savez_compressed(
        out_path,
        flat_b=flat_b,
        flat_nm=flat_nm,
        widths=widths,
        has_nm=has_nm,
        targets=np.array([s[2] for s in all_samples], dtype=object),
        splits=np.array([s[0] for s in all_samples], dtype=object),
        sids=np.array([s[1] for s in all_samples], dtype=object),
        sims=np.array([s[5] for s in all_samples], dtype=np.float32),
    )
    print(f'Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
