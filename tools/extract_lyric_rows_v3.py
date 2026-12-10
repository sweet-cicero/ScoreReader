#!/usr/bin/env python3
"""Extracts ALL real *_dev lyric row crops at H=48 + aligned ground-truth text for LyricNet v3.

Upgrades over extract_lyric_rows_v2.py:
  1. High-resolution H=48 crops (preserving cursive loops, hyphens, diacritics, ascenders/descenders).
  2. Uses out/eval/h5_hand_dev (latest layouts) + LyricNet v2 (9.05% hand CER) AND Tesseract hints
     so even hard cursive, barline-sliced, and non-English rows align cleanly.
  3. Recovers repeated homophonic sibling-staff rows (e.g. Bass duplicating Treble text) via
     secondary high-similarity matching after monotonic DP.
  4. Sets single-threaded BLAS/OpenCV per worker to prevent CPU thread thrashing.

STRICT HOLDOUT GUARD: Only reads out/eval/hand_dev.json, out/eval/clean_dev.json, and
out/eval/thick_dev.json. Refuses to touch any holdout or clean_all manifest.
"""
from __future__ import annotations

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import json
import re
import sys
import tempfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import cv2
cv2.setNumThreads(1)
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorereader import lyricnet as LN, ocr as Omod, reader
from scorereader.layers import read_layers
from scorereader.words import word_bands, word_rows

DEV_SPLITS = (
    ('hand_dev', ROOT / 'out/eval/hand_dev.json', ROOT / 'out/eval/h5_hand_dev'),
    ('clean_dev', ROOT / 'out/eval/clean_dev.json', ROOT / 'out/eval/r6_5f_clean_dev'),
    ('thick_dev', ROOT / 'out/eval/thick_dev.json', ROOT / 'out/eval/r6_5f_thick_dev'),
)

VALID_CHARS = set(" -'abcdefghijklmnopqrstuvwxyz")
TARGET_H = 48
MAX_W = 1728


def normalize_target(text: str) -> str:
    """Normalizes a lyric line string to lowercase ASCII in ALPHABET: space, -, ', a-z."""
    s = unicodedata.normalize('NFKD', text)
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace('’', "'").replace('‘', "'").replace('`', "'")
    s = s.replace('—', '-').replace('–', '-').replace('‐', '-').replace('‑', '-')
    s = s.lower()
    s = re.sub(r"[^a-z'\- ]+", ' ', s)
    s = re.sub(r'\s*-\s*', '-', s)
    s = re.sub(r'\s+', ' ', s).strip(" -'")
    return ''.join(ch for ch in s if ch in VALID_CHARS)


def truth_lines_for_score(truth: dict) -> list[str]:
    """Builds ordered per-line lyric strings from a truth JSON file."""
    wpart = truth.get('words')
    parts = truth.get('parts') or {}
    if not wpart or wpart not in parts:
        return []
    by_line: dict[int, list[tuple[str, str]]] = {}
    for ev in parts[wpart]:
        syl = ev.get('syl')
        if not syl:
            continue
        ln = int(ev.get('line', 0))
        div = ev.get('div', ' ')
        by_line.setdefault(ln, []).append((str(syl), str(div)))
    lines = []
    for ln in sorted(by_line):
        raw = ''.join(syl + (div if div in ('-', ' ') else ' ') for syl, div in by_line[ln]).strip()
        norm = normalize_target(raw)
        if len(norm) >= 2:
            lines.append(norm)
    return lines


def resize_row_h(crop: np.ndarray, target_h: int = TARGET_H, max_w: int = MAX_W) -> np.ndarray:
    """Resizes a grayscale lyric row crop to H=target_h preserving aspect ratio."""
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


def _extract_one(args):
    cv2.setNumThreads(1)
    split_name, sid, res_dir_str, truth_path_str, audit_entry = args
    res_dir = Path(res_dir_str)
    truth = json.loads(Path(truth_path_str).read_text(encoding='utf-8'))
    if audit_entry.get('no_music_printed'):
        return []
    t_lines = truth_lines_for_score(truth)
    if not t_lines:
        return []

    def _pnum(p: Path) -> int:
        tail = p.name.replace('.layout.json', '').rsplit('-p', 1)[-1]
        return int(tail) if tail.isdigit() else 0

    lps = sorted(res_dir.glob(f'{sid}-p*.layout.json'), key=_pnum)
    if not lps:
        return []
    keep_pages = audit_entry.get('pages')
    if keep_pages:
        keep_set = {int(x) for x in keep_pages}
        lps = [lp for i, lp in enumerate(lps, 1) if i in keep_set or _pnum(lp) in keep_set]

    ln_w = LN.load_weights()
    visual_rows = []
    for lp in lps:
        pp = lp.with_name(lp.name.replace('.layout.json', '.clean.png'))
        if not pp.exists():
            continue
        img = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        places = json.loads(lp.read_text(encoding='utf-8'))['clean_page']
        if not places:
            continue
        L = read_layers(img, places)
        L['words'] = word_bands(L)
        reader.read_page(img, places, title=sid, layers=L)
        bands = word_rows(L)
        sp = float(L['space'])
        heads = L.get('ocr_heads') or []
        bars = L.get('ocr_bars') or {}
        staves = L.get('staves') or []

        def _above(b):
            ov = [i for i, st in enumerate(staves) if st['rows'][4] < b['top']]
            return max(ov, key=lambda i: staves[i]['rows'][4]) if ov else None

        ordered = []
        for bi, b in enumerate(bands):
            if b.get('twin') is not None or b.get('with') is not None:
                continue
            ab = _above(b)
            if ab is None:
                continue
            ordered.append((staves[ab]['rows'][4], ab, b['top'], bi, b))
        ordered.sort()

        with tempfile.TemporaryDirectory() as tf:
            for _, _, _, bi, b in ordered:
                base, nomusic = _crop_band(L['grey'], b, sp, heads, bars)
                if base.size == 0 or base.shape[0] < 8 or base.shape[1] < 24:
                    continue
                src = nomusic if nomusic is not None else base
                scale = 40.0 / max(1.0, b['bottom'] - b['top'])
                crop40 = Omod._resize_scaled(src, scale)
                hint_t = ''
                if crop40.size > 0:
                    crop40 = cv2.copyMakeBorder(crop40, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                    toks = Omod._line(crop40, tf, f'r_{bi}', None)
                    hint_t = normalize_target(' '.join(t[0] for t in toks))
                hint_l = ''
                if ln_w is not None:
                    toks_l = LN.read_line(src, 0.0, known=None, weights=ln_w)
                    hint_l = normalize_target(' '.join(t[0] for t in toks_l))
                visual_rows.append((
                    resize_row_h(base),
                    resize_row_h(nomusic) if nomusic is not None else None,
                    hint_t,
                    hint_l,
                ))

    if not visual_rows:
        return []

    N, M = len(visual_rows), len(t_lines)
    samples = []

    def best_sim(vr, tl: str) -> float:
        s1 = SequenceMatcher(None, vr[2], tl).ratio() if vr[2] else 0.0
        s2 = SequenceMatcher(None, vr[3], tl).ratio() if vr[3] else 0.0
        return max(s1, s2)

    if N == M:
        sims = [best_sim(vr, tl) for vr, tl in zip(visual_rows, t_lines)]
        mean_sim = float(np.mean(sims)) if sims else 0.0
        if mean_sim >= 0.34:
            for (img_b, img_nm, _, _), tl, sim in zip(visual_rows, t_lines, sims):
                if sim >= 0.32 or mean_sim >= 0.48:
                    samples.append((split_name, sid, tl, img_b, img_nm, round(sim, 3)))
            return samples

    sim_mat = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        if len(visual_rows[i][2]) < 2 and len(visual_rows[i][3]) < 2:
            continue
        for j in range(M):
            sim_mat[i, j] = best_sim(visual_rows[i], t_lines[j])

    dp = np.zeros((N + 1, M + 1), dtype=np.float32)
    back = np.zeros((N + 1, M + 1), dtype=np.int8)
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            best_v = dp[i - 1, j]
            bt = 1
            if dp[i, j - 1] > best_v:
                best_v = dp[i, j - 1]
                bt = 2
            sc = sim_mat[i - 1, j - 1]
            if sc >= 0.45 and dp[i - 1, j - 1] + sc > best_v:
                best_v = dp[i - 1, j - 1] + sc
                bt = 3
            dp[i, j] = best_v
            back[i, j] = bt
    i, j = N, M
    pairs = []
    while i > 0 and j > 0:
        bt = int(back[i, j])
        if bt == 3:
            pairs.append((i - 1, j - 1, float(sim_mat[i - 1, j - 1])))
            i -= 1
            j -= 1
        elif bt == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    matched_i = {p[0]: (p[1], p[2]) for p in pairs}
    for k in range(len(pairs) - 1):
        i0, j0, _ = pairs[k]
        i1, j1, _ = pairs[k + 1]
        if i1 - i0 == j1 - j0 and 2 <= i1 - i0 <= 3:
            for d in range(1, i1 - i0):
                ii, jj = i0 + d, j0 + d
                if ii not in matched_i:
                    matched_i[ii] = (jj, float(sim_mat[ii, jj]))
    # Secondary pass: recover repeated homophonic sibling-staff rows (e.g. Bass copying Treble)
    for ii in range(N):
        if ii in matched_i:
            continue
        best_j = int(np.argmax(sim_mat[ii]))
        sc = float(sim_mat[ii, best_j])
        if sc >= 0.62:
            matched_i[ii] = (best_j, sc)
    for ii in sorted(matched_i):
        jj, sc = matched_i[ii]
        img_b, img_nm, _, _ = visual_rows[ii]
        samples.append((split_name, sid, t_lines[jj], img_b, img_nm, round(sc, 3)))
    return samples


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/tmp/scorereader_v6/dev_lyric_rows_v3.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hand_audit = json.loads((ROOT / 'bench/hand_printed_audit.json').read_text(encoding='utf-8'))['cases']
    tasks = []
    for split_name, man_path, res_dir in DEV_SPLITS:
        assert 'holdout' not in str(man_path).lower() and 'clean_all' not in str(man_path).lower()
        if not res_dir.exists():
            continue
        man = json.loads(man_path.read_text(encoding='utf-8'))
        tdir = Path(man['truth_dir'])
        for c in man['cases']:
            sid = c['id']
            tp = tdir / f'{sid}.json'
            if not tp.exists():
                tp = tdir / f"{c['base_id']}.json"
            if not tp.exists():
                continue
            ae = hand_audit.get(sid, {}) if split_name == 'hand_dev' else {}
            tasks.append((split_name, sid, str(res_dir), str(tp), ae))

    print(f'Extracting H={TARGET_H} real *_dev lyric rows v3 from {len(tasks)} scores...', flush=True)
    all_samples = []
    workers = int(os.environ.get('EXTRACT_WORKERS', '10'))
    workers = min(workers, max(1, os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_one, tasks):
            all_samples.extend(res)

    by_split = {}
    for s in all_samples:
        by_split[s[0]] = by_split.get(s[0], 0) + 1
    print(f'Extracted {len(all_samples)} aligned real lyric rows: {by_split}', flush=True)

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


if __name__ == '__main__':
    main()
