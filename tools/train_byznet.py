#!/usr/bin/env python3
"""Offline trainer for scorereader/byznet.npz (pure-NumPy scanned Byzantine neume CNN).

Automatically renders training pages from Neanes and St. Anthony EZ PDFs in out/antiochian-music/,
labels every segmented column from scorereader.byzantine's exact vector ground truth, trains a
compact 5-conv + 2x2 spatial-pyramid multi-head CNN with heavy scan/photocopy/cross-font
augmentations, folds BatchNorm into Conv layers, verifies pure-NumPy parity, and exports fp16
weights to scorereader/byznet.npz (~1.2 MB).

Strict split discipline:
  - Uses ONLY Neanes & EZ pages whose path MD5 mod 10 != 0 for training.
  - Holds out path MD5 mod 10 == 0 as unseen Neanes & EZ validation pages.
  - NEVER touches BZByzantina or Outlined Byzantine PDFs (100% unseen cross-font test set!).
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


def _gt_row_items(page, family: str) -> tuple[list[dict], float, float]:
    """Extracts ground-truth melody rows with bound modifiers and step/time/mart labels."""
    gid_tables = _ez_gid_tables(page) if family == 'EZ' else {}
    byz_items: list[dict] = []
    for c in page.chars:
        ch = c.get('text') or ''
        if not ch or ch in (' ', '\uF020'):
            continue
        raw_fn = c.get('fontname', '')
        if _is_byz_font(raw_fn, family):
            code = ord(ch) if (family == 'Neanes' and len(ch) == 1) else _ez_code(ch, gid_tables.get(raw_fn))
            if code < 0:
                continue
            byz_items.append({
                'x0': float(c['x0']), 'x1': float(c['x1']),
                'cx': (float(c['x0']) + float(c['x1'])) / 2.0,
                'top': float(c['top']), 'bottom': float(c['bottom']),
                'size': float(c['size']), 'font': _norm_font(raw_fn),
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
            is_bar = (family == 'Neanes' and cd in NEANES_BARLINES) or (family == 'EZ' and fn == 'EZPsaltica' and cd in EZ_BARLINES)
            is_mart = (family == 'Neanes' and cd in NEANES_MARTYRIA) or (family == 'EZ' and fn == 'EZPsaltica' and cd in EZ_MARTYRIA)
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
                        times.append(EZ_TIME[mcd])
            if add_step and steps:
                steps = (steps[0] + add_step,) + steps[1:]
            if family == 'Neanes' and cd in (0xE025, 0xE08B):
                times.append('gorgon_first')
            if family == 'EZ' and fn == 'EZSpecialI' and cd == 0x79:
                times.append('gorgon_first')

            # Collapse timing modifiers to our 6 TIME_CLASSES
            t_label = 'none'
            if 'dipli' in times or 'tripli' in times:
                t_label = 'dipli'
            elif 'klasma' in times:
                t_label = 'klasma'
            elif 'gorgon_dot_l' in times:
                t_label = 'gorgon_dot_l'
            elif 'gorgon_first' in times or (
                'gorgon' in times and len(steps) == 2 and (
                    (family == 'Neanes' and cd in (0xE082, 0xE023, 0xF009, 0xE025))
                    or (family == 'EZ' and fn == 'EZPsaltica' and cd in (0x6F, 0x29, 0x5F))
                )
            ):
                t_label = 'gorgon_first'
            elif 'gorgon' in times or 'gorgon_nobar' in times:
                t_label = 'gorgon'

            if steps not in STEP_TO_ID:
                continue
            gt_tokens.append({
                'kind': 'note',
                'step_id': STEP_TO_ID[steps],
                'time_id': TIME_TO_ID[t_label],
                'cx': it['cx'], 'x0': it['x0'], 'x1': it['x1'],
            })
        mel_rows.append({'y': rw['y'], 'notes': gt_tokens, 'bm': bars_marts})
    return mel_rows, float(page.width), float(page.height)


def _extract_pdf_worker(args: tuple[str, int, str]) -> list[tuple[np.ndarray, int, int, int]]:
    """Renders one PDF page at 300 DPI and extracts labeled (48x48 uint8 crop, step_id, time_id, mart_id)."""
    pdf_path_str, pno, family = args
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
                if len(hits_n) > 1:
                    continue  # skip rare merged 2-note columns during training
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
        img = self.xs[idx].astype(np.float32) / 255.0
        if self.augment:
            # 1. Cross-font thickness & photocopy bleed simulation (dilate/erode)
            r = random.random()
            if r < 0.25:
                k = random.choice([2, 3])
                img = cv2.dilate(img, np.ones((k, k), np.uint8), iterations=1)
            elif r < 0.45:
                img = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
            # 2. Cross-font aspect-ratio stretch, zoom, tiny rotation & translation jitter
            if random.random() < 0.85:
                ang = random.uniform(-4.5, 4.5)
                sx = random.uniform(0.80, 1.22)
                sy = random.uniform(0.80, 1.22)
                tx = random.uniform(-2.8, 2.8)
                ty = random.uniform(-2.8, 2.8)
                rad = np.deg2rad(ang)
                ca, sa = np.cos(rad), np.sin(rad)
                cx = cy = CROP_SIZE / 2.0
                m = np.array([
                    [sx * ca, -sy * sa, (1 - sx * ca) * cx + sy * sa * cy + tx],
                    [sx * sa,  sy * ca, -sx * sa * cx + (1 - sy * ca) * cy + ty],
                ], dtype=np.float32)
                img = cv2.warpAffine(img, m, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderValue=0.0)
            # 3. Blur, contrast & scanner grain noise
            if random.random() < 0.35:
                img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.4, 1.0))
            if random.random() < 0.40:
                img = np.clip(img * random.uniform(0.65, 1.25), 0.0, 1.0)
            if random.random() < 0.30:
                img = np.clip(img + np.random.normal(0.0, random.uniform(0.01, 0.045), img.shape).astype(np.float32), 0.0, 1.0)
        return (
            torch.from_numpy(img[None, :, :]),
            int(self.ys_step[idx]),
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
        self.fc = nn.Linear(160 * 4, 160)
        self.drop = nn.Dropout(0.18)
        self.step_head = nn.Linear(160, len(STEP_CLASSES))
        self.time_head = nn.Linear(160, len(TIME_CLASSES))
        self.mart_head = nn.Linear(160, 8)

    def forward(self, x: torch.Tensor):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)
        x = F.max_pool2d(F.relu(self.b3(self.c3(x))), 2)
        x = F.relu(self.b4(self.c4(x)))
        x = F.relu(self.b5(self.c5(x)))
        # 2x2 spatial quadrant avg pool on 6x6 feature map -> 160*4 = 640
        feat = F.avg_pool2d(x, kernel_size=3, stride=3).flatten(1)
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
        tx = torch.from_numpy(sample_crops[:16, None, :, :].astype(np.float32) / 255.0)
        ts, tt, tm = model(tx)
        ps_t = F.softmax(ts, dim=-1).numpy()
        pt_t = F.softmax(tt, dim=-1).numpy()
        pm_t = F.softmax(tm, dim=-1).numpy()
    wts_f16 = {k: v.astype(np.float16) for k, v in wts_f32.items()}
    np.savez_compressed(str(out_path), **wts_f16)
    loaded = {k: v.astype(np.float32) for k, v in np.load(str(out_path)).items()}
    ps_n, pt_n, pm_n = _predict_cnn(sample_crops[:16].astype(np.float32) / 255.0, loaded)
    diff = max(float(np.abs(ps_t - ps_n).max()), float(np.abs(pt_t - pt_n).max()), float(np.abs(pm_t - pm_n).max()))
    print(f'Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB), PyTorch-vs-NumPy max prob diff = {diff:.6f}')
    assert diff < 0.01, f'Parity check failed: {diff}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages-per-family', type=int, default=160)
    ap.add_argument('--epochs', type=int, default=22)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=str(ROOT / 'scorereader/byznet.npz'))
    args = ap.parse_args()

    t0 = time.time()
    lib = ROOT / 'out/antiochian-music'
    inv = json.load(open(lib / 'library_inventory.json'))
    import pdfplumber

    train_jobs: list[tuple[str, int, str]] = []
    val_jobs: list[tuple[str, int, str]] = []
    for fam in ('Neanes', 'EZ'):
        cands = [r for r in inv['files'] if r['category'] in ('vector_dual', 'vector_byzantine') and r['pages'] <= 6 and (
            (fam == 'Neanes' and any('Neanes' in f for f in r.get('fonts', []))) or
            (fam == 'EZ' and any('EZPsaltica' in f or 'EZ-Psaltica' in f for f in r.get('fonts', []))
             and not any('Neanes' in f for f in r.get('fonts', [])))
        )]
        # Deterministic shuffle so we cover all folders (Menaion, Lenten, Octoechos, Vespers, Liturgy, etc.)
        cands.sort(key=lambda r: hashlib.md5(r['rel_path'].encode()).hexdigest())
        n_tr = 0
        n_va = 0
        for r in cands:
            if n_tr >= args.pages_per_family and n_va >= 24:
                break
            is_val = (int(hashlib.md5(r['rel_path'].encode()).hexdigest()[:8], 16) % 10 == 0)
            if is_val and n_va >= 24:
                continue
            if not is_val and n_tr >= args.pages_per_family:
                continue
            p = lib / r['rel_path']
            try:
                with pdfplumber.open(str(p)) as pdf:
                    for pi, pg in enumerate(pdf.pages, 1):
                        if _detect_family(pg.chars) == fam:
                            if is_val:
                                val_jobs.append((str(p), pi, fam))
                                n_va += 1
                                if n_va >= 24:
                                    break
                            else:
                                train_jobs.append((str(p), pi, fam))
                                n_tr += 1
                                if n_tr >= args.pages_per_family:
                                    break
            except Exception:
                continue
        print(f'Selected {fam:6s}: train_pages={n_tr}, val_pages={n_va}')

    print(f'Extracting crops ({len(train_jobs)} train + {len(val_jobs)} val pages, workers={args.workers})...')
    with mp.Pool(args.workers) as pool:
        tr_chunks = pool.map(_extract_pdf_worker, train_jobs)
        va_chunks = pool.map(_extract_pdf_worker, val_jobs)

    tr_items = [x for ch in tr_chunks for x in ch]
    va_items = [x for ch in va_chunks for x in ch]
    print(f'Extracted crops in {time.time() - t0:.1f}s: train={len(tr_items)}, val={len(va_items)}')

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
    print('Mart class distribution (train):', sorted(Counter(tr_m.tolist()).items()))

    # Gentle inverse-sqrt class weights for rare steps & timings
    s_counts = np.bincount(tr_s, minlength=len(STEP_CLASSES)).astype(np.float32)
    s_w = np.where(s_counts > 0, (s_counts.max() / np.maximum(s_counts, 1.0)) ** 0.35, 0.0)
    s_w = np.clip(s_w, 0.5, 6.0)
    t_counts = np.bincount(tr_t, minlength=len(TIME_CLASSES)).astype(np.float32)
    t_w = np.where(t_counts > 0, (t_counts.max() / np.maximum(t_counts, 1.0)) ** 0.35, 0.0)
    t_w = np.clip(t_w, 0.5, 5.0)

    tr_ds = ByzDataset(tr_x, tr_s, tr_t, tr_m, augment=True)
    va_ds = ByzDataset(va_x, va_s, va_t, va_m, augment=False)
    tr_ld = DataLoader(tr_ds, batch_size=128, shuffle=True, num_workers=4, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=2)

    torch.set_num_threads(min(16, os.cpu_count() or 8))
    model = ByzNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-5)
    crit_s = nn.CrossEntropyLoss(weight=torch.from_numpy(s_w))
    crit_t = nn.CrossEntropyLoss(weight=torch.from_numpy(t_w))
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
            # Only supervise time head on actual note columns (step_id >= 3)
            note_mask = bs >= 3
            loss_t = crit_t(ot_[note_mask], bt[note_mask]) if note_mask.any() else 0.0
            # Only supervise martyria pitch head on martyria columns (step_id == 2) + sample of non-martyria
            mart_mask = bm > 0
            loss_m = crit_m(om_[mart_mask], bm[mart_mask]) if mart_mask.any() else 0.0
            loss = loss_s + 0.65 * loss_t + 0.50 * loss_m
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        s_ok = s_tot = t_ok = t_tot = m_ok = m_tot = 0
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
        sa = 100.0 * s_ok / max(1, s_tot)
        ta = 100.0 * t_ok / max(1, t_tot)
        ma = 100.0 * m_ok / max(1, m_tot)
        score = 0.65 * sa + 0.25 * ta + 0.10 * ma
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, args.epochs) or score == best_score:
            print(f'  ep {ep:2d}/{args.epochs} loss={tot_loss/max(1,n_b):.4f} | val step={sa:5.2f}% time={ta:5.2f}% mart={ma:5.2f}% (best={best_score:5.2f}%) [{time.time()-t0:.0f}s]')

    if best_state is not None:
        model.load_state_dict(best_state)
    export_npz(model, Path(args.out), va_x)


if __name__ == '__main__':
    main()
