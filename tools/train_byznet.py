#!/usr/bin/env python3
"""Offline trainer for scorereader/byznet.npz (pure-NumPy scanned Byzantine neume CNN).

Automatically renders training pages from Neanes and St. Anthony EZ PDFs in out/antiochian-music/,
labels every segmented column from scorereader.byzantine's exact vector ground truth (plus hard-negative
title/header/lyric text crops), trains a compact 5-conv + 3x3 avg+max spatial-pyramid multi-head CNN
with cross-font morphological/slant/aspect/degraded-scan augmentations, folds BatchNorm into Conv
layers, verifies pure-NumPy logit/probability parity, and exports fp16 weights to scorereader/byznet.npz.

Strict zero-leakage split discipline:
  - Holds out path MD5 mod 10 == 0 completely untouched (never loaded for training OR validation!).
  - Uses path MD5 mod 10 == 1 (Neanes & EZ only) for internal validation / checkpoint selection.
  - Uses ONLY Neanes & EZ pages with path MD5 mod 10 in {2..9} for training.
  - NEVER touches any BZByzantina or Outlined Byzantine PDFs (100% zero-shot unseen cross-font test sets!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
SHARED_REPO = Path('/home/sweet_cicero/Projects/ScoreReader')
sys.path.insert(0, str(ROOT))

from scorereader.byz_scan import (
    CROP_SIZE,
    STEP_CLASSES,
    STEP_TO_ID,
    TIME_CLASSES,
    TIME_TO_ID,
    _predict_cnn,
    extract_col_crop,
    segment_byzantine_image,
)
from scorereader.byzantine import (
    EZ_ADD_STEP,
    EZ_BARLINES,
    EZ_MARTYRIA,
    EZ_PRECOMP_DUR,
    EZ_SPEC1_STEPS,
    EZ_SPEC1_TIME,
    EZ_STEPS,
    EZ_TIME,
    NEANES_BARLINES,
    NEANES_MARTYRIA,
    NEANES_STEPS,
    NEANES_TIME,
    _cluster_rows,
    _detect_family,
    _ez_code,
    _ez_gid_tables,
    _is_byz_font,
    _is_header_row,
    _is_quantity,
    _norm_font,
)

logging.getLogger('pdfminer').setLevel(logging.ERROR)


def _find_corpus_dir(cli_arg: str | None = None) -> Path:
    if cli_arg:
        p = Path(cli_arg)
        if (p / 'library_inventory.json').is_file():
            return p
    for base in (ROOT, SHARED_REPO):
        cand = base / 'out' / 'antiochian-music'
        if (cand / 'library_inventory.json').is_file():
            return cand
    raise FileNotFoundError('Could not locate out/antiochian-music/library_inventory.json')


def _gt_row_items(page, family: str) -> tuple[list[dict], float, float]:
    """Extracts ground-truth melody rows with bound modifiers and step/time/mart labels."""
    gid_tables = _ez_gid_tables(page) if family == 'EZ' else {}
    byz_items: list[dict] = []
    seen_ez_pos: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for c in page.chars:
        ch = c.get('text') or ''
        if not ch or ch in (' ', '\uF020'):
            continue
        raw_fn = c.get('fontname', '')
        if _is_byz_font(raw_fn, family):
            code = ord(ch) if (family == 'Neanes' and len(ch) == 1) else _ez_code(ch, gid_tables.get(raw_fn))
            if code < 0:
                continue
            x0_f = float(c['x0'])
            bot_f = float(c['bottom'])
            nfn = _norm_font(raw_fn)
            if family == 'EZ':
                prev_pts = seen_ez_pos.setdefault((nfn, code), [])
                if any(abs(px - x0_f) < 0.6 and abs(pb - bot_f) < 0.6 for px, pb in prev_pts):
                    continue
                prev_pts.append((x0_f, bot_f))
            byz_items.append({
                'x0': x0_f, 'x1': float(c['x1']),
                'cx': (x0_f + float(c['x1'])) / 2.0,
                'top': float(c['top']), 'bottom': bot_f,
                'size': float(c['size']), 'font': nfn,
                'code': code, '_ord': len(byz_items),
            })
    all_rows = _cluster_rows(byz_items)
    mel_rows: list[dict] = []
    for rw in all_rows:
        if _is_header_row(rw, family):
            continue
        items = rw['items']
        q_indices = [i for i, it in enumerate(items) if _is_quantity(it, family)]
        if not q_indices:
            continue
        med_size = sorted(it['size'] for it in items)[len(items) // 2]
        attach_tol = max(10.0, 0.45 * med_size)
        bound_mods: dict[int, list[dict]] = {qi: [] for qi in q_indices}
        bars_marts: list[dict] = []
        for idx, it in enumerate(items):
            if idx in bound_mods:
                continue
            fn, cd = it['font'], it['code']
            is_bar = (family == 'Neanes' and cd in NEANES_BARLINES) or (
                family == 'EZ' and fn in ('EZPsaltica', 'EZSpecialI') and cd in EZ_BARLINES
            )
            is_mart = (family == 'Neanes' and cd in NEANES_MARTYRIA) or (
                family == 'EZ' and fn in ('EZPsaltica', 'EZSpecialI') and cd in EZ_MARTYRIA
            )
            if is_bar:
                bars_marts.append({'kind': 'barline', 'cx': it['cx'], 'x0': it['x0'], 'x1': it['x1']})
                continue
            if is_mart:
                pc = (NEANES_MARTYRIA[cd] if family == 'Neanes' else EZ_MARTYRIA[cd]) % 7
                bars_marts.append({'kind': 'martyria', 'pc': pc, 'cx': it['cx'], 'x0': it['x0'], 'x1': it['x1']})
                continue
            if family == 'EZ':
                prev_q = [qi for qi in q_indices if items[qi]['x0'] < it['x0'] - 0.05 or (abs(items[qi]['x0'] - it['x0']) <= 0.05 and qi < idx)]
                if prev_q:
                    bound_mods[prev_q[-1]].append(it)
            else:
                enclosing = [qi for qi in q_indices if items[qi]['x0'] - 2.0 <= it['cx'] <= items[qi]['x1'] + 3.0]
                if enclosing:
                    bound_mods[enclosing[-1]].append(it)
                else:
                    nearest_q = min(q_indices, key=lambda qi: abs(items[qi]['cx'] - it['cx']))
                    if abs(items[nearest_q]['cx'] - it['cx']) <= attach_tol * 2.2:
                        bound_mods[nearest_q].append(it)

        gt_tokens: list[dict] = []
        for qi in q_indices:
            it = items[qi]
            fn, cd = it['font'], it['code']
            steps = NEANES_STEPS[cd] if family == 'Neanes' else (EZ_SPEC1_STEPS[cd] if fn == 'EZSpecialI' else EZ_STEPS[cd])
            times: list[str] = []
            if family == 'EZ' and fn == 'EZPsaltica' and cd in EZ_PRECOMP_DUR:
                times.append(EZ_PRECOMP_DUR[cd])
            add_step = 0
            for m in bound_mods[qi]:
                mfn, mcd = m['font'], m['code']
                if family == 'Neanes' and mcd in NEANES_TIME:
                    times.append(NEANES_TIME[mcd])
                elif family == 'EZ' and mfn == 'EZPsaltica':
                    if mcd in EZ_ADD_STEP:
                        add_step += EZ_ADD_STEP[mcd]
                    elif mcd in EZ_TIME:
                        tk = EZ_TIME[mcd]
                        if mcd == 0x91 and cd != 0x51:
                            tk = 'klasma'
                        if tk == 'digorgon_1note':
                            tk = 'digorgon' if len(steps) == 1 else 'gorgon'
                        times.append(tk)
                elif family == 'EZ' and mfn == 'EZSpecialI' and mcd in EZ_SPEC1_TIME:
                    tk = EZ_SPEC1_TIME[mcd]
                    times.append(tk)
            if add_step and steps:
                steps = (steps[0] + add_step,) + steps[1:]
            if family == 'Neanes' and cd in (0xE025, 0xE08B):
                times.append('gorgon_first')
            if family == 'EZ' and fn == 'EZSpecialI' and cd in (0x79, 0x74):
                times.append('gorgon_first')

            # Match scorereader.byzantine's exact temporal semantics
            has_antikenoma = 'antikenoma' in times
            if family == 'EZ' and 'gorgon' in times and ('parestigmene' in times or 'hapli' in times) and not has_antikenoma:
                times = [t for t in times if t not in ('gorgon', 'parestigmene', 'hapli')] + ['gorgon_dot_r']

            is_first_half_2n = len(steps) == 2 and (
                (family == 'Neanes' and cd in (0xE082, 0xE023, 0xF009, 0xE025))
                or (family == 'EZ' and (
                    (fn == 'EZPsaltica' and cd in (0x6F, 0x29, 0x5F))
                    or (fn == 'EZSpecialI' and cd in (0x47, 0x4F))
                ))
            )
            has_plus1 = (not has_antikenoma) and (
                ('klasma' in times)
                or ('argon' in times)
                or ('hapli' in times and 'gorgon' not in times and 'parestigmene' not in times)
            )

            t_label = 'none'
            if 'dipli' in times or 'tripli' in times:
                t_label = 'dipli'
            elif ('argon_gorgon' in times and not has_antikenoma) or (has_plus1 and ('gorgon_first' in times or ('gorgon' in times and is_first_half_2n))):
                t_label = 'argon_gorgon'
            elif 'heteron_2note' in times and len(steps) == 2:
                t_label = 'heteron_2note'
            elif 'gorgon_dot_l' in times:
                t_label = 'gorgon_dot_l'
            elif 'gorgon_dot_r' in times:
                t_label = 'gorgon_dot_r'
            elif 'digorgon' in times:
                t_label = 'digorgon'
            elif 'gorgon_first' in times or ('argon_gorgon' in times and has_antikenoma) or ('gorgon' in times and is_first_half_2n):
                t_label = 'gorgon_first'
            elif 'half_self' in times:
                t_label = 'half_self'
            elif 'gorgon' in times or 'gorgon_nobar' in times:
                t_label = 'gorgon'
            elif has_plus1:
                t_label = 'klasma'

            if steps not in STEP_TO_ID or t_label not in TIME_TO_ID:
                # Mark out-of-vocab rare intervals as 'skip' so overlapping crops are never mislabeled 'non_note'!
                gt_tokens.append({
                    'kind': 'skip',
                    'cx': it['cx'], 'x0': it['x0'], 'x1': it['x1'],
                })
                continue
            gt_tokens.append({
                'kind': 'note',
                'step_id': STEP_TO_ID[steps],
                'time_id': TIME_TO_ID[t_label],
                'cx': it['cx'], 'x0': it['x0'], 'x1': it['x1'],
            })
        mel_rows.append({'y': rw['y'], 'notes': gt_tokens, 'bm': bars_marts})
    return mel_rows, float(page.width), float(page.height)


def _sample_hard_negative_text_crops(clean: np.ndarray, img_rows: list[dict], scale: float, u: float,
                                     seed: int, max_neg: int = 8) -> list[tuple[np.ndarray, int, int, int]]:
    """Extracts hard-negative `non_note` crops from title/header and lyric text bands on training pages
    so blurred/tilted bold serif headers and lyric lines on degraded scans are cleanly rejected."""
    if not img_rows:
        return []
    h, w = clean.shape
    p5, p95 = float(np.percentile(clean, 5)), float(np.percentile(clean, 95))
    thr = min(215, max(145, int(p5 + 0.55 * (p95 - p5))))
    ink = (clean < thr).astype(np.uint8)

    bands: list[tuple[int, int]] = []
    hdr_y1 = max(0, img_rows[0]['y_top'] - int(8 * scale))
    if hdr_y1 > int(80 * scale):
        bands.append((int(25 * scale), hdr_y1))
    for irw in img_rows:
        if 'lyr_y0' in irw:
            ly0 = max(0, int(irw['lyr_y0'] - 4 * scale))
            ly1 = min(h, int(irw['lyr_y1'] + 10 * scale))
            if ly1 > ly0 + 10:
                bands.append((ly0, ly1))

    rng = random.Random(seed)
    rng.shuffle(bands)
    cands: list[np.ndarray] = []
    for by0, by1 in bands:
        sub = ink[by0:by1, :]
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(sub)
        cc_ids = list(range(1, n_cc))
        rng.shuffle(cc_ids)
        for cid in cc_ids:
            x, y, cw, ch, area = [int(stats[cid, k]) for k in range(5)]
            if area < max(12, int(18 * scale * scale)) or cw < int(10 * scale) or ch < int(12 * scale):
                continue
            if cw > int(150 * scale) or ch > int(95 * scale):
                continue
            # Build a pseudo-row centered on this text component (occasionally including 1-2 neighbor letters)
            abs_y0 = max(0, by0 + y - int(25 * scale))
            abs_y1 = min(h, by0 + y + ch + int(25 * scale))
            yc = float(by0 + y + ch / 2.0)
            pad_x = rng.choice([0, int(8 * scale), int(22 * scale)])
            x0 = max(0, x - pad_x)
            x1 = min(w, x + cw + pad_x)
            rmask = sub[abs_y0 - by0:abs_y1 - by0, :] if (abs_y0 >= by0 and abs_y1 <= by1) else ink[abs_y0:abs_y1, :]
            fake_row = {
                'y_top': abs_y0,
                'y_bot': abs_y0 + rmask.shape[0],
                'yc': yc,
                'row_mask': rmask,
                'neume_scale': u,
            }
            crop = extract_col_crop(clean, fake_row, x0, x1, scale)
            if float(crop.sum()) >= 6.0:
                cands.append(crop)
                if len(cands) >= max_neg * 2:
                    break
        if len(cands) >= max_neg * 2:
            break

    rng.shuffle(cands)
    return [(np.clip(c * 255.0, 0, 255).astype(np.uint8), STEP_TO_ID['non_note'], 0, 0) for c in cands[:max_neg]]


def _extract_pdf_worker(args: tuple[str, int, str, bool]) -> list[tuple[np.ndarray, int, int, int]]:
    """Renders one PDF page at 300 DPI and extracts labeled (48x48 uint8 crop, step_id, time_id, mart_id)."""
    pdf_path_str, pno, family, include_hard_neg = args
    import pdfplumber
    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    out: list[tuple[np.ndarray, int, int, int]] = []
    try:
        with pdfplumber.open(pdf_path_str) as pdf:
            pg = pdf.pages[pno - 1]
            if _detect_family(pg.chars) != family:
                return []
            gt_rows, pw, ph = _gt_row_items(pg, family)
        if not gt_rows:
            return []
        with tempfile.TemporaryDirectory() as td:
            stem = Path(td) / 'p'
            subprocess.run(
                ['pdftoppm', '-r', '300', '-gray', '-f', str(pno), '-l', str(pno), '-singlefile', '-png', pdf_path_str, str(stem)],
                check=True, stderr=subprocess.DEVNULL,
            )
            grey = cv2.imread(str(stem) + '.png', cv2.IMREAD_GRAYSCALE)
        if grey is None:
            return []
        seg = segment_byzantine_image(grey, deskew=False)
        img_rows = seg['rows']
        clean, scale = seg['clean'], seg['scale']
        u = float(seg.get('neume_scale', scale))
        sx = grey.shape[1] / pw
        sy = grey.shape[0] / ph

        for prw in gt_rows:
            if not img_rows:
                continue
            pyc = prw['y'] * sy
            irw = min(img_rows, key=lambda z: abs(z['yc'] - pyc))
            if abs(irw['yc'] - pyc) > 95 * scale:
                continue
            for x0, x1 in irw['cols']:
                hits_n = [t for t in prw['notes'] if x0 - 6 <= t['cx'] * sx <= x1 + 6]
                if len(hits_n) > 1 or any(t.get('kind') == 'skip' for t in hits_n):
                    continue  # skip rare merged 2-note or out-of-vocab columns during training
                if len(hits_n) == 1:
                    tok = hits_n[0]
                    step_id, time_id, mart_id = tok['step_id'], tok['time_id'], 0
                else:
                    hits_bm = [t for t in prw['bm'] if x0 - 8 <= t['cx'] * sx <= x1 + 8]
                    marts = [t for t in hits_bm if t['kind'] == 'martyria']
                    bars = [t for t in hits_bm if t['kind'] == 'barline']
                    if marts:
                        step_id, time_id, mart_id = STEP_TO_ID['martyria'], 0, marts[0]['pc'] + 1
                    elif bars:
                        step_id, time_id, mart_id = STEP_TO_ID['barline'], 0, 0
                    else:
                        step_id, time_id, mart_id = STEP_TO_ID['non_note'], 0, 0
                crop = extract_col_crop(clean, irw, x0, x1, scale)
                out.append((np.clip(crop * 255.0, 0, 255).astype(np.uint8), step_id, time_id, mart_id))

        if include_hard_neg and img_rows:
            seed = int(hashlib.md5(f'{pdf_path_str}:{pno}'.encode()).hexdigest()[:8], 16)
            out.extend(_sample_hard_negative_text_crops(clean, img_rows, scale, u, seed=seed, max_neg=7))
    except Exception:
        return []
    return out


class ByzDataset(Dataset):
    def __init__(self, xs: np.ndarray, ys_step: np.ndarray, ys_time: np.ndarray, ys_mart: np.ndarray, augment: bool = False):
        self.xs = xs
        self.ys_step = ys_step
        self.ys_time = ys_time
        self.ys_mart = ys_mart
        self.augment = augment

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        cv2.setNumThreads(0)
        img = self.xs[idx].astype(np.float32) / 255.0
        s_lbl = int(self.ys_step[idx])
        if self.augment:
            # 1. Cross-font stroke morphology (isotropic + anisotropic horizontal/vertical serif & bar flattening)
            if s_lbl == STEP_TO_ID['barline'] and random.random() < 0.45:
                # Widen thin vector barlines to bridge thicker serifed monochrome barlines
                img = cv2.dilate(img, np.ones((1, random.choice([2, 3])), np.uint8), iterations=1)
            else:
                r = random.random()
                if r < 0.16:
                    k = random.choice([2, 3])
                    img = cv2.dilate(img, np.ones((k, k), np.uint8), iterations=1)
                elif r < 0.30:
                    # Flatten/widen horizontal bars (bridges curved Neanes/EZ -> flat rectangular monochrome Oligons)
                    img = cv2.dilate(img, np.ones((1, 3), np.uint8), iterations=1)
                    if random.random() < 0.45:
                        img = cv2.erode(img, np.ones((2, 1), np.uint8), iterations=1)
                elif r < 0.56:
                    # Thin-pen / monochrome crisp erosion (bridges bulbous Neanes/EZ -> uniform thin BZByzantina strokes)
                    ek = random.choice([(2, 2), (1, 2), (2, 1)])
                    img = cv2.erode(img, np.ones(ek, np.uint8), iterations=1)
                elif r < 0.65:
                    img = cv2.dilate(img, np.ones((random.choice([2, 3]), 1), np.uint8), iterations=1)
                elif r < 0.71:
                    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

            # 2. Cross-font scale, wide-kerning aspect stretch, calligraphic shear/slant, rotation & baseline jitter
            if random.random() < 0.90:
                ang = random.uniform(-4.5, 4.5)
                sx = random.uniform(0.58, 1.38)
                sy = random.uniform(0.66, 1.26)
                shx = random.uniform(-0.17, 0.17) if random.random() < 0.58 else 0.0
                tx = random.uniform(-3.3, 3.3)
                ty = random.uniform(-3.0, 3.0)
                rad = np.deg2rad(ang)
                ca, sa = float(np.cos(rad)), float(np.sin(rad))
                a00 = sx * ca
                a01 = -sy * sa + shx * ca
                a10 = sx * sa
                a11 = sy * ca + shx * sa
                cx = cy = CROP_SIZE / 2.0
                m = np.array([
                    [a00, a01, (1.0 - a00) * cx - a01 * cy + tx],
                    [a10, a11, -a10 * cx + (1.0 - a11) * cy + ty],
                ], dtype=np.float32)
                img = cv2.warpAffine(img, m, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderValue=0.0)

            # 3. Occasional clipped edge speck (adjacent-row fthora/lyric top/bottom or tight-kerned neighbor left/right)
            if random.random() < 0.09:
                ex = random.randint(6, CROP_SIZE - 12)
                ew = random.randint(3, 9)
                eh = random.randint(1, 3)
                ey = 0 if random.random() < 0.5 else (CROP_SIZE - eh)
                img[ey:ey + eh, ex:ex + ew] = np.maximum(img[ey:ey + eh, ex:ex + ew], random.uniform(0.25, 0.85))
            if random.random() < 0.07:
                ey = random.randint(8, CROP_SIZE - 16)
                eh = random.randint(3, 9)
                ew = random.randint(1, 2)
                ex = 0 if random.random() < 0.5 else (CROP_SIZE - ew)
                img[ey:ey + eh, ex:ex + ew] = np.maximum(img[ey:ey + eh, ex:ex + ew], random.uniform(0.25, 0.85))

            # 4. Monochrome ink-shade decoupling (saturates mid-gray red martyriai/fthorai/gorgons to pure 1.0 black
            #    so monochrome scans have zero ink-intensity shortcut) vs crisp sharp edges vs natural blur
            if random.random() < 0.50:
                thr = random.uniform(0.18, 0.42)
                soft_w = random.uniform(0.02, 0.12)
                img = np.clip((img - thr) / soft_w, 0.0, 1.0)
                if random.random() < 0.40:
                    img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.35, 0.85))
            else:
                if random.random() < 0.38:
                    img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.4, 1.1))
                if random.random() < 0.55:
                    gamma = random.uniform(0.76, 1.35)
                    gain = random.uniform(0.42, 1.30)
                    img = np.clip((np.clip(img, 0.0, 1.0) ** gamma) * gain, 0.0, 1.0)
            if random.random() < 0.32:
                img = np.clip(img + np.random.normal(0.0, random.uniform(0.01, 0.048), img.shape).astype(np.float32), 0.0, 1.0)
        return (
            torch.from_numpy(img[None, :, :]),
            s_lbl,
            int(self.ys_time[idx]),
            int(self.ys_mart[idx]),
        )


class ByzNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.b2 = nn.BatchNorm2d(64)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.b3 = nn.BatchNorm2d(128)
        self.c4 = nn.Conv2d(128, 160, 3, padding=1)
        self.b4 = nn.BatchNorm2d(160)
        self.c5 = nn.Conv2d(160, 160, 3, padding=1)
        self.b5 = nn.BatchNorm2d(160)
        # 3x3 avg+max spatial pyramid pool on 6x6 feature map -> 160 * 9 = 1440
        self.fc = nn.Linear(160 * 9, 224)
        self.drop = nn.Dropout(0.16)
        self.step_head = nn.Linear(224, len(STEP_CLASSES))
        self.time_head = nn.Linear(224, len(TIME_CLASSES))
        self.mart_head = nn.Linear(224, 8)

    def forward(self, x: torch.Tensor):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)
        x = F.max_pool2d(F.relu(self.b3(self.c3(x))), 2)
        x = F.relu(self.b4(self.c4(x)))
        x = F.relu(self.b5(self.c5(x)))
        # 3x3 spatial avg+max pool preserves tiny kentema/parestigmene dots AND top/baseline/bottom x left/mid/right layout
        feat = (0.5 * (F.avg_pool2d(x, kernel_size=2, stride=2) + F.max_pool2d(x, kernel_size=2, stride=2))).flatten(1)
        h = self.drop(F.relu(self.fc(feat)))
        return self.step_head(h), self.time_head(h), self.mart_head(h)


def _fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy()
    b = conv.bias.detach().cpu().numpy() if conv.bias is not None else np.zeros(w.shape[0], np.float32)
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    fw = w * scale[:, None, None, None]
    fb = (b - mean) * scale + beta
    return fw.astype(np.float32), fb.astype(np.float32)


def export_npz(model: ByzNet, out_path: Path, sample_crops: np.ndarray) -> None:
    model.eval()
    c1_w, c1_b = _fold_bn(model.c1, model.b1)
    c2_w, c2_b = _fold_bn(model.c2, model.b2)
    c3_w, c3_b = _fold_bn(model.c3, model.b3)
    c4_w, c4_b = _fold_bn(model.c4, model.b4)
    c5_w, c5_b = _fold_bn(model.c5, model.b5)
    wts_f32 = {
        'c1_w': c1_w, 'c1_b': c1_b,
        'c2_w': c2_w, 'c2_b': c2_b,
        'c3_w': c3_w, 'c3_b': c3_b,
        'c4_w': c4_w, 'c4_b': c4_b,
        'c5_w': c5_w, 'c5_b': c5_b,
        'fc_w': model.fc.weight.detach().cpu().numpy().astype(np.float32),
        'fc_b': model.fc.bias.detach().cpu().numpy().astype(np.float32),
        'step_w': model.step_head.weight.detach().cpu().numpy().astype(np.float32),
        'step_b': model.step_head.bias.detach().cpu().numpy().astype(np.float32),
        'time_w': model.time_head.weight.detach().cpu().numpy().astype(np.float32),
        'time_b': model.time_head.bias.detach().cpu().numpy().astype(np.float32),
        'mart_w': model.mart_head.weight.detach().cpu().numpy().astype(np.float32),
        'mart_b': model.mart_head.bias.detach().cpu().numpy().astype(np.float32),
    }
    # Verify exact PyTorch vs pure-NumPy parity before saving!
    with torch.no_grad():
        tx = torch.from_numpy(sample_crops[:32, None, :, :].astype(np.float32) / 255.0)
        ts, tt, tm = model(tx)
        ps_t = F.softmax(ts, dim=-1).numpy()
        pt_t = F.softmax(tt, dim=-1).numpy()
        pm_t = F.softmax(tm, dim=-1).numpy()
    wts_f16 = {k: v.astype(np.float16) for k, v in wts_f32.items()}
    np.savez_compressed(str(out_path), **wts_f16)
    size_kb = out_path.stat().st_size / 1024.0
    raw_npz = np.load(str(out_path), allow_pickle=False)
    for k in raw_npz.files:
        arr = raw_npz[k]
        assert arr.dtype == np.float16 and np.isfinite(arr).all(), f'Non-finite or non-fp16 weight in {k}'
    loaded = {k: raw_npz[k].astype(np.float32) for k in raw_npz.files}
    ps_n, pt_n, pm_n = _predict_cnn(sample_crops[:32].astype(np.float32) / 255.0, loaded)
    diff = max(float(np.abs(ps_t - ps_n).max()), float(np.abs(pt_t - pt_n).max()), float(np.abs(pm_t - pm_n).max()))
    print(f'Exported {out_path} ({size_kb:.1f} KB), PyTorch-vs-NumPy max prob diff = {diff:.6f}')
    assert size_kb <= 2560.0, f'Weights exceed 2.5 MB limit: {size_kb:.1f} KB'
    assert diff < 0.01, f'Parity check failed: {diff}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus-dir', default=None, help='Path to out/antiochian-music')
    ap.add_argument('--pages-per-family', type=int, default=280)
    ap.add_argument('--val-pages-per-family', type=int, default=40)
    ap.add_argument('--epochs', type=int, default=16)
    ap.add_argument('--batch-size', type=int, default=384)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=str(ROOT / 'scorereader/byznet.npz'))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.time()
    lib = _find_corpus_dir(args.corpus_dir)
    inv = json.load(open(lib / 'library_inventory.json'))
    import pdfplumber

    train_jobs: list[tuple[str, int, str, bool]] = []
    val_jobs: list[tuple[str, int, str, bool]] = []
    for fam in ('Neanes', 'EZ'):
        cands = [r for r in inv['files'] if r['category'] in ('vector_dual', 'vector_byzantine') and r['pages'] <= 12
                 and not any('bz' in f.lower() for f in r.get('fonts', []))
                 and (
                     (fam == 'Neanes' and any('Neanes' in f for f in r.get('fonts', []))) or
                     (fam == 'EZ' and any('EZPsaltica' in f or 'EZ-Psaltica' in f for f in r.get('fonts', []))
                      and not any('Neanes' in f for f in r.get('fonts', [])))
                 )]
        # Deterministic shuffle so we cover all folders (Menaion, Lenten, Octoechos, Vespers, Liturgy, etc.)
        cands.sort(key=lambda r: hashlib.md5(r['rel_path'].encode()).hexdigest())
        n_tr = 0
        n_va = 0
        for r in cands:
            if n_tr >= args.pages_per_family and n_va >= args.val_pages_per_family:
                break
            bucket = int(hashlib.md5(r['rel_path'].encode()).hexdigest()[:8], 16) % 10
            # STRICT ZERO-LEAKAGE: bucket 0 is held-out evaluation test set — NEVER load for train OR val!
            if bucket == 0:
                continue
            assert bucket != 0
            assert r['category'] in ('vector_dual', 'vector_byzantine')
            assert not any('bz' in f.lower() for f in r.get('fonts', []))
            is_val = (bucket == 1)
            if is_val and n_va >= args.val_pages_per_family:
                continue
            if not is_val and n_tr >= args.pages_per_family:
                continue
            p = lib / r['rel_path']
            try:
                with pdfplumber.open(str(p)) as pdf:
                    for pi, pg in enumerate(pdf.pages, 1):
                        if any('bz' in (c.get('fontname') or '').lower() for c in pg.chars):
                            continue
                        if _detect_family(pg.chars) == fam:
                            if is_val:
                                val_jobs.append((str(p), pi, fam, False))
                                n_va += 1
                                if n_va >= args.val_pages_per_family:
                                    break
                            else:
                                train_jobs.append((str(p), pi, fam, True))
                                n_tr += 1
                                if n_tr >= args.pages_per_family:
                                    break
            except Exception:
                continue
        print(f'Selected {fam:6s}: train_pages={n_tr} (MD5%10 in 2..9), val_pages={n_va} (MD5%10==1), heldout_bucket_0=UNTOUCHED')

        # Targeted rare-class mining (only from non-quarantine bucket 2..9 train / bucket 1 val): ensure (-3, 1) (EZPsaltica 0x54) is included!
        if fam == 'EZ':
            seen_keys = {(j[0], j[1]) for j in train_jobs + val_jobs}
            rare_tr, rare_va = 0, 0
            for r in cands:
                if rare_tr >= 12 and rare_va >= 4:
                    break
                bucket = int(hashlib.md5(r['rel_path'].encode()).hexdigest()[:8], 16) % 10
                if bucket == 0:
                    continue
                is_val = (bucket == 1)
                if (is_val and rare_va >= 4) or (not is_val and rare_tr >= 12):
                    continue
                p = lib / r['rel_path']
                try:
                    with pdfplumber.open(str(p)) as pdf:
                        for pi, pg in enumerate(pdf.pages, 1):
                            if (str(p), pi) in seen_keys:
                                continue
                            if any('bz' in (c.get('fontname') or '').lower() for c in pg.chars):
                                continue
                            if _detect_family(pg.chars) != 'EZ':
                                continue
                            gids = _ez_gid_tables(pg)
                            if any(_norm_font(c.get('fontname', '')) == 'EZPsaltica'
                                   and _ez_code(c.get('text', ''), gids.get(c.get('fontname', ''))) == 0x54
                                   for c in pg.chars):
                                seen_keys.add((str(p), pi))
                                if is_val and rare_va < 4:
                                    val_jobs.append((str(p), pi, 'EZ', False))
                                    rare_va += 1
                                elif not is_val and rare_tr < 12:
                                    train_jobs.append((str(p), pi, 'EZ', True))
                                    rare_tr += 1
                except Exception:
                    continue
            print(f'Mined rare EZPsaltica 0x54 (-3,1) pages: +{rare_tr} train (bucket 2..9), +{rare_va} val (bucket 1)')

    print(f'Extracting crops ({len(train_jobs)} train + {len(val_jobs)} val pages, workers={args.workers})...', flush=True)
    with mp.Pool(args.workers) as pool:
        tr_chunks = pool.map(_extract_pdf_worker, train_jobs)
        va_chunks = pool.map(_extract_pdf_worker, val_jobs)

    tr_items = [x for ch in tr_chunks for x in ch]
    va_items = [x for ch in va_chunks for x in ch]
    print(f'Extracted crops in {time.time() - t0:.1f}s: train={len(tr_items)}, val={len(va_items)}', flush=True)

    # Balanced oversampling of ultra-rare step/time classes & tricky compound combos so augmented views appear in every epoch
    step_cnt = Counter(z[1] for z in tr_items)
    time_cnt = Counter(z[2] for z in tr_items if z[1] >= 3)
    sid_m1m1 = STEP_TO_ID[(-1, -1)]
    sid_m2p1 = STEP_TO_ID[(-2, 1)]
    tid_klasma = TIME_TO_ID['klasma']
    tid_gorgon = TIME_TO_ID['gorgon']
    extra_tr: list[tuple[np.ndarray, int, int, int]] = []
    for z in tr_items:
        rep = 0
        if 0 < step_cnt[z[1]] < 48:
            rep = max(rep, min(28, max(1, 48 // step_cnt[z[1]] - 1)))
        if z[1] >= 3 and 0 < time_cnt[z[2]] < 48:
            rep = max(rep, min(16, max(1, 48 // time_cnt[z[2]] - 1)))
        if z[1] == sid_m1m1 and z[2] == tid_klasma:
            rep = max(rep, 3)
        elif z[1] == sid_m2p1 and z[2] == tid_gorgon:
            rep = max(rep, 2)
        for _ in range(rep):
            extra_tr.append(z)
    if extra_tr:
        tr_items.extend(extra_tr)
        print(f'Oversampled rare/compound crops: +{len(extra_tr)} (total train={len(tr_items)})', flush=True)

    tr_x = np.stack([z[0] for z in tr_items], axis=0)
    tr_s = np.array([z[1] for z in tr_items], dtype=np.int64)
    tr_t = np.array([z[2] for z in tr_items], dtype=np.int64)
    tr_m = np.array([z[3] for z in tr_items], dtype=np.int64)

    va_x = np.stack([z[0] for z in va_items], axis=0)
    va_s = np.array([z[1] for z in va_items], dtype=np.int64)
    va_t = np.array([z[2] for z in va_items], dtype=np.int64)
    va_m = np.array([z[3] for z in va_items], dtype=np.int64)

    print('Step class distribution (train):', sorted(Counter(tr_s.tolist()).items()))
    print('Time class distribution (train):', sorted(Counter(tr_t.tolist()).items()))
    print('Mart class distribution (train):', sorted(Counter(tr_m.tolist()).items()), flush=True)

    # Calibrated mild class weights (prevents over-predicting rare compound/gorgon_first classes!)
    s_counts = np.bincount(tr_s, minlength=len(STEP_CLASSES)).astype(np.float32)
    s_w = np.where(s_counts > 0, (s_counts.max() / np.maximum(s_counts, 1.0)) ** 0.20, 0.0)
    s_w = np.clip(s_w, 0.6, 3.2)
    note_tr_t = tr_t[tr_s >= 3]
    t_counts = np.bincount(note_tr_t, minlength=len(TIME_CLASSES)).astype(np.float32)
    t_w = np.where(t_counts > 0, (t_counts.max() / np.maximum(t_counts, 1.0)) ** 0.22, 0.0)
    t_w = np.clip(t_w, 0.6, 2.8)

    tr_ds = ByzDataset(tr_x, tr_s, tr_t, tr_m, augment=True)
    va_ds = ByzDataset(va_x, va_s, va_t, va_m, augment=False)
    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, persistent_workers=True)
    va_ld = DataLoader(va_ds, batch_size=384, shuffle=False, num_workers=1)

    torch.set_num_threads(min(16, os.cpu_count() or 8))
    model = ByzNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=6e-5)
    crit_s = nn.CrossEntropyLoss(weight=torch.from_numpy(s_w), label_smoothing=0.015)
    crit_t = nn.CrossEntropyLoss(weight=torch.from_numpy(t_w), label_smoothing=0.01)
    crit_m = nn.CrossEntropyLoss()

    best_score = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for bx, bs, bt, bm in tr_ld:
            opt.zero_grad()
            os_, ot_, om_ = model(bx)
            loss_s = crit_s(os_, bs)
            # Supervise time head on actual note columns (step_id >= 3)
            note_mask = bs >= 3
            loss_t = crit_t(ot_[note_mask], bt[note_mask]) if note_mask.any() else 0.0
            # Supervise martyria pitch head on martyria columns (bm > 0) + calibrated non-martyria null class
            mart_mask = bm > 0
            loss_m_pos = crit_m(om_[mart_mask], bm[mart_mask]) if mart_mask.any() else 0.0
            non_mart_mask = ~mart_mask
            loss_m_neg = crit_m(om_[non_mart_mask], bm[non_mart_mask]) if non_mart_mask.any() else 0.0
            loss = loss_s + 0.65 * loss_t + 0.75 * loss_m_pos + 0.12 * loss_m_neg
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        s_ok = s_tot = t_ok = t_tot = m_ok = m_tot = 0
        ms_ok = mm_ok = 0
        with torch.no_grad():
            for bx, bs, bt, bm in va_ld:
                os_, ot_, om_ = model(bx)
                s_ok += int((os_.argmax(1) == bs).sum())
                s_tot += len(bs)
                nm = bs >= 3
                if nm.any():
                    t_ok += int((ot_[nm].argmax(1) == bt[nm]).sum())
                    t_tot += int(nm.sum())
                mm = bm > 0
                if mm.any():
                    m_ok += int((om_[mm, 1:].argmax(1) + 1 == bm[mm]).sum())
                    m_tot += int(mm.sum())
                # Also validate monochrome-binarized crops (simulating pure-black monochrome typography on MD5%10==1 val)
                bx_mono = torch.clamp((bx - 0.25) / 0.08, 0.0, 1.0)
                mos_, _, mom_ = model(bx_mono)
                ms_ok += int((mos_.argmax(1) == bs).sum())
                if mm.any():
                    mm_ok += int((mom_[mm, 1:].argmax(1) + 1 == bm[mm]).sum())
        sa = 100.0 * s_ok / max(1, s_tot)
        ta = 100.0 * t_ok / max(1, t_tot)
        ma = 100.0 * m_ok / max(1, m_tot)
        msa = 100.0 * ms_ok / max(1, s_tot)
        mma = 100.0 * mm_ok / max(1, m_tot)
        score = 0.42 * sa + 0.20 * msa + 0.20 * ta + 0.10 * ma + 0.08 * mma
        is_best = score > best_score
        if is_best:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, 25, args.epochs) or is_best:
            print(
                f'  ep {ep:2d}/{args.epochs} loss={tot_loss/max(1,n_b):.4f} | '
                f'val step={sa:5.2f}% (mono={msa:5.2f}%) time={ta:5.2f}% mart={ma:5.2f}% (mono={mma:5.2f}%) '
                f'(best={best_score:5.2f}%) [{time.time()-t0:.0f}s]',
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    export_npz(model, Path(args.out), va_x)


if __name__ == '__main__':
    main()
