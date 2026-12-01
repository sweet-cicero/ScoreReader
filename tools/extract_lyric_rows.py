#!/usr/bin/env python3
"""Extracts real lyric row crops + exact aligned ground-truth text from *_dev splits ONLY.

STRICT HOLDOUT GUARD: Only reads out/eval/hand_dev.json, out/eval/clean_dev.json, and
out/eval/thick_dev.json. Refuses to touch any holdout or clean_all manifest.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorereader import ocr as Omod, reader
from scorereader.layers import read_layers
from scorereader.words import word_bands, word_rows

DEV_SPLITS = (
    ('hand_dev', ROOT / 'out/eval/hand_dev.json', ROOT / 'out/eval/r6_5f_hand_dev'),
    ('clean_dev', ROOT / 'out/eval/clean_dev.json', ROOT / 'out/eval/r6_5f_clean_dev'),
    ('thick_dev', ROOT / 'out/eval/thick_dev.json', ROOT / 'out/eval/r6_5f_thick_dev'),
)

VALID_CHARS = set(" -'abcdefghijklmnopqrstuvwxyz")


def normalize_target(text: str) -> str:
    """Normalizes a lyric line string to lowercase ASCII in ALPHABET: space, -, ', a-z."""
    s = unicodedata.normalize('NFKD', text)
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace('’', "'").replace('‘', "'").replace('`', "'")
    s = s.replace('—', '-').replace('–', '-').replace('‐', '-').replace('‑', '-')
    s = s.lower()
    # Replace punctuation/digits with space while keeping letters, hyphen, apostrophe, space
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


def resize_row_h32(crop: np.ndarray, max_w: int = 1280) -> np.ndarray:
    """Resizes a grayscale lyric row crop to H=32 preserving aspect ratio (clamped to max_w)."""
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((32, 32), 255, dtype=np.uint8)
    scale = 32.0 / float(h)
    nw = max(16, min(max_w, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(crop, (nw, 32), interpolation=interp)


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
    split_name, sid, res_dir_str, truth_path_str = args
    res_dir = Path(res_dir_str)
    truth = json.loads(Path(truth_path_str).read_text(encoding='utf-8'))
    t_lines = truth_lines_for_score(truth)
    if not t_lines:
        return []

    def _pnum(p: Path) -> int:
        tail = p.name.replace('.layout.json', '').rsplit('-p', 1)[-1]
        return int(tail) if tail.isdigit() else 0

    lps = sorted(res_dir.glob(f'{sid}-p*.layout.json'), key=_pnum)
    if not lps:
        return []

    # Collect visual lyric bands (primary verse rows in top-to-bottom reading order) + quick OCR hints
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
        out = reader.read_page(img, places, title=sid, layers=L)
        bands = L.get('words') or []
        sp = float(L['space'])
        heads = L.get('ocr_heads') or []
        bars = L.get('ocr_bars') or {}
        staves = L.get('staves') or []

        # Order bands top-to-bottom by staff, keeping non-twin rows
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
        # Fast single-pass Tesseract hint per row (no multi-scale retries — 20x faster!)
        import tempfile
        with tempfile.TemporaryDirectory() as tf:
            for _, _, _, bi, b in ordered:
                base, nomusic = _crop_band(L['grey'], b, sp, heads, bars)
                if base.size == 0 or base.shape[0] < 8 or base.shape[1] < 24:
                    continue
                src = nomusic if nomusic is not None else base
                scale = 40.0 / max(1.0, b['bottom'] - b['top'])
                crop40 = Omod._resize_scaled(src, scale)
                if crop40.size == 0:
                    continue
                crop40 = cv2.copyMakeBorder(crop40, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                toks = Omod._line(crop40, tf, f'r_{bi}', None)
                hint = normalize_target(' '.join(t[0] for t in toks))
                visual_rows.append((resize_row_h32(base), resize_row_h32(nomusic) if nomusic is not None else None, hint))

    if not visual_rows:
        return []

    # Monotonic alignment of visual_rows (N) to truth lines (M)
    N, M = len(visual_rows), len(t_lines)
    samples = []

    # Case 1: Exact 1-to-1 line count (e.g. transfiguration-magnificat, single-verse hymns)
    if N == M:
        # Verify average similarity across non-empty OCR hints (or keep all if >= 0.45 overall)
        sims = [SequenceMatcher(None, vr[2], tl).ratio() for vr, tl in zip(visual_rows, t_lines) if vr[2]]
        mean_sim = float(np.mean(sims)) if sims else 0.0
        if mean_sim >= 0.42:
            for (img_b, img_nm, hint), tl in zip(visual_rows, t_lines):
                sim = SequenceMatcher(None, hint, tl).ratio() if hint else 0.0
                # Accept if individually matches OR score-level 1-to-1 alignment is super strong (>= 0.60)
                if sim >= 0.45 or mean_sim >= 0.62:
                    samples.append((split_name, sid, tl, img_b, img_nm, round(sim, 3)))
            return samples

    # Case 2: Monotonic DP matching (handles extra/multi-hymn rows, repeats, missing pages, multi-verse rows)
    # dp[i][j] = best score matching visual_rows[:i] with t_lines[:j]
    sim_mat = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        h_i = visual_rows[i][2]
        if len(h_i) < 3:
            continue
        for j in range(M):
            sim_mat[i, j] = SequenceMatcher(None, h_i, t_lines[j]).ratio()

    dp = np.zeros((N + 1, M + 1), dtype=np.float32)
    back = np.zeros((N + 1, M + 1), dtype=np.int8)  # 1=skip i, 2=skip j, 3=match(i,j)
    for i in range(1, N + 1):
        for j in range(1, M + 1):
            best_v = dp[i - 1, j]
            bt = 1
            if dp[i, j - 1] > best_v:
                best_v = dp[i, j - 1]
                bt = 2
            sc = sim_mat[i - 1, j - 1]
            if sc >= 0.55 and dp[i - 1, j - 1] + sc > best_v:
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
    # Keep high-confidence aligned pairs, plus 1-step interpolated unmatched gaps (i1-i0 == j1-j0 == 2)
    matched_i = {p[0]: (p[1], p[2]) for p in pairs}
    for k in range(len(pairs) - 1):
        i0, j0, _ = pairs[k]
        i1, j1, _ = pairs[k + 1]
        if i1 - i0 == j1 - j0 and 2 <= i1 - i0 <= 3:
            for d in range(1, i1 - i0):
                ii, jj = i0 + d, j0 + d
                if ii not in matched_i:
                    matched_i[ii] = (jj, float(sim_mat[ii, jj]))
    for ii in sorted(matched_i):
        jj, sc = matched_i[ii]
        img_b, img_nm, _ = visual_rows[ii]
        samples.append((split_name, sid, t_lines[jj], img_b, img_nm, round(sc, 3)))
    return samples


def main():
    out_path = Path('/tmp/scorereader_v6/dev_lyric_rows.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = []
    for split_name, man_path, res_dir in DEV_SPLITS:
        assert 'holdout' not in str(man_path).lower() and 'clean_all' not in str(man_path).lower()
        man = json.loads(man_path.read_text(encoding='utf-8'))
        truth_dir = Path(man['truth_dir'])
        for c in man['cases']:
            tp = truth_dir / f"{c['id']}.json"
            if tp.exists():
                tasks.append((split_name, c['id'], str(res_dir), str(tp)))
    print(f'Extracting dev lyric rows from {len(tasks)} *_dev scores (ZERO holdout)...')
    all_samples = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_extract_one, tasks):
            all_samples.extend(res)
    print(f'Extracted {len(all_samples)} aligned lyric rows!')
    by_sp = {}
    for sp, sid, tl, img_b, img_nm, sc in all_samples:
        by_sp[sp] = by_sp.get(sp, 0) + 1
    print('By split:', by_sp)
    for sample in all_samples[:10]:
        print(f'  [{sample[0]}] {sample[1]} (sim={sample[5]}): "{sample[2]}" shape={sample[3].shape}')
    # Store variable-width images as object arrays or concatenated flat buffer + widths
    imgs_b = []
    imgs_nm = []
    widths = []
    has_nm = []
    targets = []
    splits = []
    sids = []
    sims = []
    for sp, sid, tl, img_b, img_nm, sc in all_samples:
        imgs_b.append(img_b.astype(np.uint8))
        widths.append(img_b.shape[1])
        if img_nm is not None and img_nm.shape == img_b.shape:
            imgs_nm.append(img_nm.astype(np.uint8))
            has_nm.append(1)
        else:
            imgs_nm.append(img_b.astype(np.uint8))
            has_nm.append(0)
        targets.append(tl)
        splits.append(sp)
        sids.append(sid)
        sims.append(sc)
    flat_b = np.concatenate(imgs_b, axis=1) if imgs_b else np.zeros((32, 0), dtype=np.uint8)
    flat_nm = np.concatenate(imgs_nm, axis=1) if imgs_nm else np.zeros((32, 0), dtype=np.uint8)
    np.savez_compressed(
        out_path,
        flat_b=flat_b,
        flat_nm=flat_nm,
        widths=np.array(widths, dtype=np.int32),
        has_nm=np.array(has_nm, dtype=np.uint8),
        targets=np.array(targets, dtype=object),
        splits=np.array(splits, dtype=object),
        sids=np.array(sids, dtype=object),
        sims=np.array(sims, dtype=np.float32),
    )
    print(f'Saved -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
