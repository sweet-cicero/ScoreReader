#!/usr/bin/env python3
"""Trains StemNet v2 (2.79M-param 4-stage ResNet, 3x48x64) on clean + hand_dev + thick_dev + synthetic stems.

Exports compact folded-BatchNorm fp16 weights -> stemnet_v2.npz verified against pure-NumPy
scorereader.classify._predict_stem_v2() with zero PyTorch runtime dependency.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorereader import classify  # noqa: E402

PATCH_H = 48
PATCH_W = 64


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.c1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if in_c != out_c:
            self.sk = nn.Conv2d(in_c, out_c, 1, bias=False)
            self.bn_sk = nn.BatchNorm2d(out_c)
        else:
            self.sk = None
            self.bn_sk = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.c1(x)), inplace=True)
        h = self.bn2(self.c2(h))
        skip = self.bn_sk(self.sk(x)) if self.sk is not None else x
        return F.relu(h + skip, inplace=True)


class StemNetV2Torch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(48)
        self.b1 = ResBlock(48, 64)
        self.b2 = ResBlock(64, 128)
        self.b3 = ResBlock(128, 256)
        self.b4 = ResBlock(256, 256)
        self.drop = nn.Dropout(0.25)
        self.fc1 = nn.Linear(6 * 256, 256)
        self.fc2 = nn.Linear(256, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_bn(self.stem(x)), inplace=True)
        x = self.b1(F.max_pool2d(x, 2))
        x = self.b2(F.max_pool2d(x, 2))
        x = self.b3(F.max_pool2d(x, 2))
        x = self.b4(x)
        _, _, h, w = x.shape
        h2, w2 = h // 2, w // 2
        c0, w0 = (h + 2) // 4, (w + 2) // 4
        c1, w1 = h - c0, w - w0
        tl = x[:, :, :h2, :w2].mean(dim=(2, 3))
        tr = x[:, :, :h2, w2:].mean(dim=(2, 3))
        bl = x[:, :, h2:, :w2].mean(dim=(2, 3))
        br = x[:, :, h2:, w2:].mean(dim=(2, 3))
        ctr = x[:, :, c0:c1, w0:w1].mean(dim=(2, 3))
        gmp = x.amax(dim=(2, 3))
        feat = torch.cat([tl, tr, bl, br, ctr, gmp], dim=1)
        feat = F.relu(self.fc1(self.drop(feat)), inplace=True)
        return self.fc2(self.drop(feat))


def _fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    g = bn.weight.detach().cpu().numpy().astype(np.float32)
    b = bn.bias.detach().cpu().numpy().astype(np.float32)
    m = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    v = bn.running_var.detach().cpu().numpy().astype(np.float32)
    inv = g / np.sqrt(v + bn.eps)
    wf = w * inv.reshape(-1, 1, 1, 1)
    bf = b - m * inv
    return wf, bf


def export_npz(model: StemNetV2Torch, out_path: Path, temperature: float = 1.0) -> None:
    model.eval()
    arrays: dict[str, np.ndarray] = {
        'classes': np.array(['0', '1', '2']),
        'patch_h': np.array([PATCH_H], dtype=np.float32),
        'patch_w': np.array([PATCH_W], dtype=np.float32),
        'temperature': np.array([temperature], dtype=np.float32),
    }
    w, b = _fold_bn(model.stem, model.stem_bn)
    arrays['stem_w'], arrays['stem_b'] = w.astype(np.float16), b.astype(np.float16)
    for name in ('b1', 'b2', 'b3', 'b4'):
        blk: ResBlock = getattr(model, name)
        w1, b1 = _fold_bn(blk.c1, blk.bn1)
        w2, b2 = _fold_bn(blk.c2, blk.bn2)
        arrays[f'{name}_c1_w'], arrays[f'{name}_c1_b'] = w1.astype(np.float16), b1.astype(np.float16)
        arrays[f'{name}_c2_w'], arrays[f'{name}_c2_b'] = w2.astype(np.float16), b2.astype(np.float16)
        if blk.sk is not None and blk.bn_sk is not None:
            ws, bs = _fold_bn(blk.sk, blk.bn_sk)
            arrays[f'{name}_sk_w'], arrays[f'{name}_sk_b'] = ws.astype(np.float16), bs.astype(np.float16)
    arrays['fc1w'] = model.fc1.weight.detach().cpu().numpy().T.astype(np.float16)
    arrays['fc1b'] = model.fc1.bias.detach().cpu().numpy().astype(np.float16)
    arrays['fc2w'] = model.fc2.weight.detach().cpu().numpy().T.astype(np.float16)
    arrays['fc2b'] = model.fc2.bias.detach().cpu().numpy().astype(np.float16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)


def synth_stem_patch(cls: int, rng: random.Random) -> np.ndarray:
    """Synthesizes clean + handwritten-style 3x48x64 stem-tip patches (0=plain, 1=8th, 2=16th)."""
    h, w = PATCH_H, PATCH_W
    sp = 8.0
    ch1 = np.zeros((h, w), dtype=np.float32)  # bare
    ch2 = np.zeros((h, w), dtype=np.float32)  # staff lines + marker
    cx = w // 2 + rng.randint(-1, 1)
    cy = h // 2 + rng.randint(-2, 2)
    th = rng.choice([1, 1, 2])
    # Draw staff lines
    y_st0 = rng.randint(12, 34)
    for k in range(5):
        ry = int(round(y_st0 + k * sp))
        if 0 <= ry < h:
            ch2[ry, :] = 0.85
    ch2[h // 2 - 1:h // 2 + 2, w // 2 - 1:w // 2 + 2] = 1.0
    # Draw main stem descending from (cx, cy) toward bottom
    stem_len = rng.randint(16, 26)
    dx_tilt = rng.uniform(-1.5, 1.5)
    cv2.line(ch1, (cx, cy), (int(round(cx + dx_tilt)), min(h - 1, cy + stem_len)), 1.0, th)
    # Optionally draw notehead at bottom of stem
    if cy + stem_len < h - 2 and rng.random() < 0.7:
        cv2.ellipse(ch1, (max(2, cx - 4), min(h - 3, cy + stem_len)), (4, 3), -15, 0, 360, 1.0, -1)

    if cls == 0:
        # Plain quarter stem: optionally add distractor slur, hairpin '>', or neighbor quarter stem!
        if rng.random() < 0.35:
            nx = cx + rng.choice([-1, 1]) * rng.randint(12, 24)
            ny = cy + rng.randint(-5, 5)
            if 2 <= nx < w - 2:
                cv2.line(ch1, (nx, ny), (nx, min(h - 1, ny + 20)), 1.0, th)
        if rng.random() < 0.25:
            # Slur arching near stem tip without connecting as thick beam
            sy = cy + rng.randint(-6, 4)
            cv2.ellipse(ch1, (cx + rng.randint(-12, 12), sy + 6), (rng.randint(10, 20), rng.randint(4, 7)),
                        0, 200, 340, 1.0, 1)
        if rng.random() < 0.15:
            # Hairpin '>' grazing stem tip
            cv2.line(ch1, (max(0, cx - 18), max(0, cy - 5)), (cx - 1, cy), 1.0, 1)
            cv2.line(ch1, (max(0, cx - 18), min(h - 1, cy + 5)), (cx - 1, cy), 1.0, 1)
    else:
        n_beams = cls
        is_flag = rng.random() < (0.42 if cls == 1 else 0.30)
        b_th = rng.choice([2, 3, 3, 4])
        if is_flag:
            for bi in range(n_beams):
                y_f = cy + bi * rng.randint(4, 6)
                pts = np.array([
                    [cx, y_f],
                    [min(w - 2, cx + rng.randint(5, 9)), y_f + rng.randint(2, 5)],
                    [min(w - 2, cx + rng.randint(7, 12)), min(h - 2, y_f + rng.randint(7, 13))],
                    [min(w - 2, cx + rng.randint(3, 8)), min(h - 2, y_f + rng.randint(12, 17))],
                ], dtype=np.int32)
                cv2.polylines(ch1, [pts], False, 1.0, rng.choice([1, 2]))
        else:
            # Beamed left, right, or both!
            mode = rng.choice(['right', 'left', 'both'])
            slope = rng.uniform(-0.22, 0.22)
            x_l = cx - rng.randint(12, 26) if mode in ('left', 'both') else cx
            x_r = cx + rng.randint(12, 26) if mode in ('right', 'both') else cx
            y_l = int(round(cy + slope * (x_l - cx)))
            y_r = int(round(cy + slope * (x_r - cx)))
            for bi in range(n_beams):
                off_b = bi * rng.randint(4, 6)
                # Partial secondary beamlet for 16th sometimes
                if bi == 1 and mode == 'both' and rng.random() < 0.35:
                    if rng.random() < 0.5:
                        xl2, xr2 = cx, x_r
                    else:
                        xl2, xr2 = x_l, cx
                    yl2 = int(round(cy + slope * (xl2 - cx))) + off_b
                    yr2 = int(round(cy + slope * (xr2 - cx))) + off_b
                    cv2.line(ch1, (xl2, yl2), (xr2, yr2), 1.0, b_th)
                else:
                    cv2.line(ch1, (x_l, y_l + off_b), (x_r, y_r + off_b), 1.0, b_th)
            # Draw neighbor stems
            if mode in ('left', 'both') and 0 <= x_l < w:
                cv2.line(ch1, (x_l, y_l), (x_l, min(h - 1, y_l + 20)), 1.0, th)
            if mode in ('right', 'both') and 0 <= x_r < w:
                cv2.line(ch1, (x_r, y_r), (x_r, min(h - 1, y_r + 20)), 1.0, th)

    # Combine bare + staff lines into grey channel ch0 + photometric degradation
    ch0 = np.clip(ch1 + 0.65 * (ch2 == 0.85).astype(np.float32), 0.0, 1.0)
    if rng.random() < 0.5:
        k = rng.choice([3])
        ch0 = cv2.GaussianBlur(ch0, (k, k), rng.uniform(0.3, 0.9))
    if rng.random() < 0.4:
        noise = np.random.normal(0.0, rng.uniform(0.02, 0.07), ch0.shape).astype(np.float32)
        ch0 = np.clip(ch0 + noise, 0.0, 1.0)
    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def augment_real(patch_u8: np.ndarray, rng: random.Random) -> np.ndarray:
    p = patch_u8.astype(np.float32) * (1.0 / 255.0)
    dx = rng.randint(-2, 2)
    dy = rng.randint(-2, 2)
    ang = rng.uniform(-3.0, 3.0) if rng.random() < 0.45 else 0.0
    sc = rng.uniform(0.94, 1.06) if rng.random() < 0.45 else 1.0
    if dx != 0 or dy != 0 or ang != 0.0 or sc != 1.0:
        m = cv2.getRotationMatrix2D((PATCH_W / 2.0, PATCH_H / 2.0), ang, sc)
        m[0, 2] += dx
        m[1, 2] += dy
        for c in range(3):
            p[c] = cv2.warpAffine(p[c], m, (PATCH_W, PATCH_H), flags=cv2.INTER_LINEAR, borderValue=0.0)
    if rng.random() < 0.5:
        p[0] = np.clip(p[0] * rng.uniform(0.80, 1.20) + rng.uniform(-0.04, 0.04), 0.0, 1.0)
    if rng.random() < 0.25:
        p[0] = cv2.GaussianBlur(p[0], (3, 3), rng.uniform(0.3, 0.7))
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/stemnet_v2_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/stemnet_v2.npz')
    ap.add_argument('--ckpt', default='/tmp/scorereader_v6/stemnet_v2_ckpt.pt')
    ap.add_argument('--epochs', type=int, default=22)
    ap.add_argument('--steps', type=int, default=220)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--threads', type=int, default=12)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    rng = random.Random(42)
    np.random.seed(42)
    torch.manual_seed(42)

    d = np.load(args.data, allow_pickle=True)
    patches = d['patches']
    labels = d['labels'].astype(np.int64)
    splits = d['splits']
    is_err = d['is_err']
    sids = d['sids']

    # Deterministic 10% score-level validation split strictly within *_dev
    uniq_sids = sorted(set(str(s) for s in sids))
    val_sids = {s for i, s in enumerate(uniq_sids) if i % 10 == 0}
    val_mask = np.array([str(s) in val_sids for s in sids])
    tr_idx = np.where(~val_mask)[0]
    va_idx = np.where(val_mask)[0]
    print(f'Loaded {len(patches)} stems: train={len(tr_idx)} val={len(va_idx)} (hand={(splits==1).sum()}, errs={is_err.sum()})', flush=True)

    # Sampling weights: boost handwritten stems, hard errors, and rare 16th-note (cls=2) class!
    cls_cnt = np.bincount(labels[tr_idx], minlength=3).astype(np.float64)
    w_tr = np.ones(len(tr_idx), dtype=np.float64)
    for k_i, idx in enumerate(tr_idx):
        c = int(labels[idx])
        w = 1.0 / math.sqrt(max(1.0, cls_cnt[c] / cls_cnt.min()))
        if int(splits[idx]) == 1:
            w *= 2.8
        elif int(splits[idx]) == 2:
            w *= 1.6
        if int(is_err[idx]) == 1:
            w *= 3.5
        w_tr[k_i] = w
    w_tr /= w_tr.sum()

    model = StemNetV2Torch()
    n_p = sum(p.numel() for p in model.parameters())
    print(f'StemNetV2Torch params: {n_p/1e6:.2f}M | 3x{PATCH_H}x{PATCH_W} | threads={args.threads}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    total_steps = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.12)

    best_score = -1.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(args.steps):
            n_syn = int(args.batch * 0.22)
            n_real = args.batch - n_syn
            chosen = np.random.choice(len(tr_idx), size=n_real, replace=True, p=w_tr)
            bx = np.empty((args.batch, 3, PATCH_H, PATCH_W), dtype=np.float32)
            by = np.empty((args.batch,), dtype=np.int64)
            for j, ci in enumerate(chosen):
                idx = tr_idx[ci]
                bx[j] = augment_real(patches[idx], rng)
                by[j] = labels[idx]
            for j in range(n_syn):
                c_s = rng.choice([0, 0, 1, 1, 2])
                bx[n_real + j] = synth_stem_patch(c_s, rng)
                by[n_real + j] = c_s
            xt = torch.from_numpy(bx)
            yt = torch.from_numpy(by)
            opt.zero_grad()
            logits = model(xt)
            loss = F.cross_entropy(logits, yt, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())

        model.eval()
        with torch.no_grad():
            preds = []
            for start in range(0, len(va_idx), 256):
                sub = patches[va_idx[start:start + 256]].astype(np.float32) * (1.0 / 255.0)
                preds.append(model(torch.from_numpy(sub)).argmax(dim=1).numpy())
            va_pred = np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)
            va_true = labels[va_idx]
            va_sp = splits[va_idx]
            acc_all = float((va_pred == va_true).mean()) if len(va_true) else 0.0
            hm = va_sp == 1
            acc_hand = float((va_pred[hm] == va_true[hm]).mean()) if hm.any() else acc_all
            cm = va_sp == 0
            acc_clean = float((va_pred[cm] == va_true[cm]).mean()) if cm.any() else acc_all
            score = 0.65 * acc_hand + 0.35 * acc_clean
        print(f'Ep {ep:02d}/{args.epochs} ({time.time()-t0:6.0f}s) loss={tot_loss/args.steps:.4f} | '
              f'val_all={acc_all*100:.2f}% hand={acc_hand*100:.2f}% clean={acc_clean*100:.2f}%', flush=True)
        torch.save({'epoch': ep, 'model': model.state_dict(), 'best': best_score}, args.ckpt)
        if score > best_score:
            best_score = score
            export_npz(model, Path(args.out), temperature=1.0)
            # Parity check against pure NumPy
            w_np = classify.load_weights(args.out)
            sample_x = patches[va_idx[:16]].astype(np.float32) * (1.0 / 255.0)
            with torch.no_grad():
                p_pt = F.softmax(model(torch.from_numpy(sample_x)), dim=1).numpy()
            p_np = classify._predict_stem_v2(sample_x, w_np)
            diff = float(np.max(np.abs(p_pt - p_np)))
            print(f'  Exported {args.out} ({Path(args.out).stat().st_size/1e6:.2f} MB) | NumPy parity max_abs_diff={diff:.5f}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
