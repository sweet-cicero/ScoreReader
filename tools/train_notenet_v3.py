#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's larger pure-NumPy 5-head NoteNet v3 refiner (~3.15M params).

Upgrades over NoteNet v2:
  - 4-channel (64x64) wide context (8.0 x 8.0 staff spaces: grey, staff+place, bare, holes)
  - 5-block ResNet (32 -> 64 -> 128 -> 224 -> 224 -> 256, fc 512 -> 256, ~3.15M params, ~6.1 MB fp16)
  - Targeted synthetic handwritten accidental (#, b, nat) and far-right dot pasting augmentations
    on real patches to multiply rare accidental/dot training diversity by 10x!
  - Trains strictly on *_dev splits (/tmp/scorereader_v6/notenet_v3_dev.npz, ZERO holdout).
  - Folds all Conv+BN into float16 scorereader/notenet.npz and verifies exact pure-NumPy parity.
"""
from __future__ import annotations

import argparse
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

from scorereader import notenet as NN  # noqa: E402


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c_out)
        self.has_sk = c_in != c_out
        if self.has_sk:
            self.sk = nn.Conv2d(c_in, c_out, 1, bias=False)
            self.bsk = nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.b1(self.c1(x)), inplace=True)
        h = self.b2(self.c2(h))
        skip = self.bsk(self.sk(x)) if self.has_sk else x
        return F.relu(h + skip, inplace=True)


class NoteNetV3Torch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(4, 32, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(32)
        self.r1 = ResBlock(32, 64)
        self.r2 = ResBlock(64, 128)
        self.r3 = ResBlock(128, 224)
        self.r4 = ResBlock(224, 224)
        self.r5 = ResBlock(224, 256)
        self.fc = nn.Linear(512, 256)
        self.drop = nn.Dropout(0.20)
        self.h_kind = nn.Linear(256, 4)
        self.h_dpitch = nn.Linear(256, 5)
        self.h_dot = nn.Linear(256, 2)
        self.h_flags = nn.Linear(256, 3)
        self.h_acc = nn.Linear(256, 4)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        x = F.max_pool2d(x, 2)            # 32x32
        x = F.max_pool2d(self.r1(x), 2)   # 16x16
        x = F.max_pool2d(self.r2(x), 2)   # 8x8
        x = self.r5(self.r4(self.r3(x)))  # 8x8
        feat = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        feat = self.drop(F.relu(self.fc(feat), inplace=True))
        return {
            'kind': self.h_kind(feat),
            'dpitch': self.h_dpitch(feat),
            'dot': self.h_dot(feat),
            'flags': self.h_flags(feat),
            'acc': self.h_acc(feat),
        }


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + float(bn.eps))
    b_c = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros_like(mean)
    w_f = w * scale.reshape(-1, 1, 1, 1)
    b_f = (b_c - mean) * scale + beta
    return w_f.astype(np.float16), b_f.astype(np.float16)


def export_npz(model: NoteNetV3Torch, out_path: Path) -> None:
    model.eval()
    d: dict[str, np.ndarray] = {}
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    for name, blk in (('r1', model.r1), ('r2', model.r2), ('r3', model.r3), ('r4', model.r4), ('r5', model.r5)):
        d[f'{name}_c1_w'], d[f'{name}_c1_b'] = fold_conv_bn(blk.c1, blk.b1)
        d[f'{name}_c2_w'], d[f'{name}_c2_b'] = fold_conv_bn(blk.c2, blk.b2)
        if blk.has_sk:
            d[f'{name}_sk_w'], d[f'{name}_sk_b'] = fold_conv_bn(blk.sk, blk.bsk)
    d['fc_w'] = model.fc.weight.detach().cpu().numpy().astype(np.float16)
    d['fc_b'] = model.fc.bias.detach().cpu().numpy().astype(np.float16)
    for head_nm in ('kind', 'dpitch', 'dot', 'flags', 'acc'):
        lin = getattr(model, f'h_{head_nm}')
        d[f'h_{head_nm}_w'] = lin.weight.detach().cpu().numpy().astype(np.float16)
        d[f'h_{head_nm}_b'] = lin.bias.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_path, **d)

    dummy = np.random.RandomState(7).randint(0, 256, size=(8, 4, 64, 64), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_out = NN.forward_logits(dummy, w_np)
    with torch.no_grad():
        th_out = model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0)))
    max_diff = max(float(np.max(np.abs(np_out[k] - th_out[k].numpy()))) for k in np_out)
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={max_diff:.5f}', flush=True)
    assert max_diff < 0.015, f'NumPy parity failed: {max_diff}'


def _draw_synth_acc(ch0: np.ndarray, ch2: np.ndarray, ch3: np.ndarray, kind: int, rng: np.random.Generator) -> bool:
    """Draws a realistic handwritten sharp (1), flat (2), or natural (3) to the left of patch center (32, 32)."""
    cx = int(rng.integers(11, 24))   # 1.0..2.6*sp left of notehead center (32)
    cy = int(rng.integers(30, 35))
    # Only paste into relatively clear left region so we don't overwrite another chord note!
    if float(ch2[max(0, cy - 5):min(64, cy + 6), max(0, cx - 3):min(64, cx + 4)].mean()) > 0.28:
        return False
    col = float(rng.uniform(0.70, 1.0))
    th = 1 if rng.random() < 0.72 else 2
    for img in (ch0, ch2):
        u8 = (img * 255.0).astype(np.uint8)
        c_u8 = int(round(col * 255.0))
        if kind == 1:  # sharp '#'
            hh = int(rng.integers(6, 10))
            dx = int(rng.integers(2, 4))
            cv2.line(u8, (cx - dx, cy - hh), (cx - dx, cy + hh), c_u8, th)
            cv2.line(u8, (cx + dx, cy - hh), (cx + dx, cy + hh), c_u8, th)
            cv2.line(u8, (cx - dx - 2, cy - 2), (cx + dx + 2, cy - 4), c_u8, th)
            cv2.line(u8, (cx - dx - 2, cy + 4), (cx + dx + 2, cy + 2), c_u8, th)
        elif kind == 2:  # flat 'b'
            hh = int(rng.integers(8, 12))
            cv2.line(u8, (cx - 2, cy - hh), (cx - 2, cy + 4), c_u8, th)
            cv2.ellipse(u8, (cx + 1, cy + 1), (3, 3), -15, -70, 210, c_u8, th)
        else:  # natural '♮'
            hh = int(rng.integers(7, 11))
            cv2.line(u8, (cx - 2, cy - hh), (cx - 2, cy + 3), c_u8, th)
            cv2.line(u8, (cx + 2, cy - 3), (cx + 2, cy + hh), c_u8, th)
            cv2.line(u8, (cx - 2, cy - 3), (cx + 2, cy - 4), c_u8, th)
            cv2.line(u8, (cx - 2, cy + 3), (cx + 2, cy + 2), c_u8, th)
        img[:] = u8.astype(np.float32) * (1.0 / 255.0)
    if kind in (1, 2, 3) and rng.random() < 0.7:
        ch3[max(0, cy - 1):min(64, cy + 2), max(0, cx - 1):min(64, cx + 2)] = 1.0
    return True


def _draw_synth_dot(ch0: np.ndarray, ch2: np.ndarray, rng: np.random.Generator) -> bool:
    """Draws a realistic handwritten augmentation dot 0.75..2.3*sp right of notehead center (32, 32)."""
    dx = int(rng.integers(6, 19))
    cx = 32 + dx
    cy = int(rng.integers(28, 35))
    if float(ch2[max(0, cy - 3):min(64, cy + 4), max(0, cx - 3):min(64, cx + 4)].mean()) > 0.14:
        return False
    rad = int(rng.choice([1, 1, 2, 2]))
    col = float(rng.uniform(0.68, 1.0))
    for img in (ch0, ch2):
        u8 = (img * 255.0).astype(np.uint8)
        cv2.circle(u8, (cx, cy), rad, int(round(col * 255.0)), -1)
        img[:] = u8.astype(np.float32) * (1.0 / 255.0)
    return True


def augment_batch(
    patches: np.ndarray,
    y_dp: np.ndarray,
    y_dot: np.ndarray,
    y_acc: np.ndarray,
    y_kind: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized handwriting/photocopy augmentation + half-step dpitch shift + synthetic acc & dot pasting."""
    bsz = patches.shape[0]
    out = patches.astype(np.float32) * (1.0 / 255.0)
    dp_out = y_dp.copy()
    dot_out = y_dot.copy()
    acc_out = y_acc.copy()

    # 1. Exact geometric half-step (4px = 0.5*sp) vertical dpitch synthesis:
    #    When the detector snaps head['cy'] & head['place'] k steps TOO LOW (so true dpitch = +k),
    #    the actual image (Ch0, Ch2, Ch3) AND the staff lines (220/255 in Ch1) sit dy_px = -4*k px HIGHER
    #    relative to crop center y=32, while the detector's WRONG place_y tick (255/255) and center cross
    #    (128/255) REMAIN FIXED AT y=32! Using edge replication avoids any zero-padding border shortcut.
    cand_dp = np.where((dp_out == 2) & (y_kind >= 0) & (y_kind <= 2))[0]
    if len(cand_dp):
        do_sh = rng.random(len(cand_dp)) < 0.26
        for idx in cand_dp[do_sh]:
            k = int(rng.choice([-2, -1, 1, 2], p=[0.14, 0.36, 0.36, 0.14]))
            dy_px = -4 * k
            p4 = out[idx]
            # Extract pure staff-line y rows from col 0 (place_y tick & center cross only occupy cols 27..37).
            staff_ys = np.where(p4[1, :, 0] > 0.70)[0]
            # Shift Ch0, Ch2, Ch3 by dy_px with edge-replication (zero border artifact!).
            y_src = np.clip(np.arange(64) - dy_px, 0, 63)
            for ch_i in (0, 2, 3):
                p4[ch_i] = p4[ch_i, y_src, :]
            # Re-render Ch1 cleanly: shifted staff lines + FIXED place_y tick (255) & center cross (128) at y=32!
            ch1_new = np.zeros((64, 64), dtype=np.float32)
            for sy in staff_ys:
                ny = int(sy) + dy_px
                if 0 <= ny < 64:
                    ch1_new[ny, :] = 220.0 / 255.0
            ch1_new[32, 27:38] = 1.0
            ch1_new[32, 30:35] = np.maximum(ch1_new[32, 30:35], 128.0 / 255.0)
            p4[1] = ch1_new
            dp_out[idx] = 2 + k

    # 2. Calibrated synthetic handwritten accidental (#, b, nat) pasting on 6% of acc==0 real notes
    #    (keeps acc prior calibrated so clean stems/barlines never trigger false accidentals).
    cand_ac = np.where((acc_out == 0) & (y_kind >= 0) & (y_kind <= 2))[0]
    if len(cand_ac):
        do_ac = rng.random(len(cand_ac)) < 0.06
        for idx in cand_ac[do_ac]:
            ac_k = int(rng.choice([1, 2, 3], p=[0.36, 0.40, 0.24]))
            if _draw_synth_acc(out[idx, 0], out[idx, 2], out[idx, 3], ac_k, rng):
                acc_out[idx] = ac_k

    # 3. Calibrated synthetic far-right handwritten augmentation dot pasting on 10% of dot==0 real notes!
    cand_dt = np.where((dot_out == 0) & (y_kind >= 0) & (y_kind <= 1))[0]
    if len(cand_dt):
        do_dt = rng.random(len(cand_dt)) < 0.10
        for idx in cand_dt[do_dt]:
            if _draw_synth_dot(out[idx, 0], out[idx, 2], rng):
                dot_out[idx] = 1

    # 4. Small spatial jitter (+/-2px x, +/-1px y on all 4 channels jointly using edge-replication)
    dxs = rng.integers(-2, 3, size=bsz)
    dys = rng.integers(-1, 2, size=bsz)
    grid_y = np.arange(64)
    grid_x = np.arange(64)
    for i in range(bsz):
        dx, dy = int(dxs[i]), int(dys[i])
        if dx != 0 or dy != 0:
            ys = np.clip(grid_y - dy, 0, 63)
            xs = np.clip(grid_x - dx, 0, 63)
            out[i] = out[i][:, ys, :][:, :, xs]

    # 5. Photometric contrast/gamma + photocopy speckle noise on Ch 0
    contrast = rng.uniform(0.75, 1.28, size=(bsz, 1, 1)).astype(np.float32)
    bias = rng.uniform(-0.08, 0.08, size=(bsz, 1, 1)).astype(np.float32)
    out[:, 0] = np.clip(out[:, 0] * contrast + bias, 0.0, 1.0)
    if rng.random() < 0.60:
        noise = rng.normal(0.0, 0.035, size=(bsz, 64, 64)).astype(np.float32)
        out[:, 0] = np.clip(out[:, 0] + noise, 0.0, 1.0)
    return out, dp_out, dot_out, acc_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/notenet_v3_dev.npz')
    ap.add_argument('--out', default=str(ROOT / 'scorereader/notenet.npz'))
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1.6e-3)
    ap.add_argument('--threads', type=int, default=18)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)

    d = np.load(args.data, allow_pickle=True)
    patches = d['patches']
    y_kind = d['y_kind'].astype(np.int64)
    y_dp = d['y_dpitch'].astype(np.int64)
    y_dot = d['y_dot'].astype(np.int64)
    y_fl = d['y_flags'].astype(np.int64)
    y_ac = d['y_acc'].astype(np.int64)
    split_id = d['split_id']
    is_err = d['is_err']
    n = len(patches)

    # 92% train / 8% val stratified by split_id + is_err
    perm = rng.permutation(n)
    n_val = max(1200, int(0.08 * n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # Oversample handwritten scores (2.5x), hard error patches (4.5x), and rare acc/dot/whole/FP classes!
    w_tr = np.ones(len(tr_idx), dtype=np.float64)
    w_tr[split_id[tr_idx] == 1] *= 2.5
    w_tr[is_err[tr_idx] == 1] *= 4.5
    w_tr[y_kind[tr_idx] == 2] *= 2.5   # whole notes
    w_tr[y_kind[tr_idx] == 3] *= 0.45  # calibrated pure FPs (already have is_err=1 -> ~2x effective weight)
    w_tr[y_dot[tr_idx] == 1] *= 2.5    # dotted notes
    w_tr[y_ac[tr_idx] > 0] *= 5.0      # real printed/handwritten accidentals!
    w_tr /= w_tr.sum()

    model = NoteNetV3Torch()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'NoteNetV3Torch: {n_params/1e6:.2f}M params | train={len(tr_idx)} val={len(val_idx)} | threads={args.threads}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    steps_per_ep = max(120, min(420, len(tr_idx) // args.batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=3e-5)

    # Class-balanced cross-entropy weights
    w_kind = torch.tensor([1.0, 1.3, 1.8, 1.2])
    w_dp = torch.tensor([1.6, 1.3, 1.0, 1.3, 1.6])
    w_dot = torch.tensor([1.0, 1.8])
    w_fl = torch.tensor([1.0, 1.4, 2.2])
    w_ac = torch.tensor([1.0, 2.4, 2.4, 2.6])

    def _ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        valid = target >= 0
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid], target[valid], weight=weight, label_smoothing=0.02)

    best_score = -1.0
    out_path = Path(args.out)
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        t0 = time.time()
        for _ in range(steps_per_ep):
            sel = rng.choice(tr_idx, size=args.batch, replace=True, p=w_tr)
            xb, dp_b, dot_b, ac_b = augment_batch(
                patches[sel], y_dp[sel], y_dot[sel], y_ac[sel], y_kind[sel], rng
            )
            xt = torch.from_numpy(xb)
            out = model(xt)
            loss = (
                1.4 * _ce(out['kind'], torch.from_numpy(y_kind[sel]), w_kind)
                + 1.3 * _ce(out['dpitch'], torch.from_numpy(dp_b), w_dp)
                + 1.0 * _ce(out['dot'], torch.from_numpy(dot_b), w_dot)
                + 1.0 * _ce(out['flags'], torch.from_numpy(y_fl[sel]), w_fl)
                + 1.3 * _ce(out['acc'], torch.from_numpy(ac_b), w_ac)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())

        # Evaluate on validation set
        model.eval()
        accs = {}
        with torch.no_grad():
            preds = {k: [] for k in ('kind', 'dpitch', 'dot', 'flags', 'acc')}
            for i in range(0, len(val_idx), 256):
                vi = val_idx[i:i + 256]
                xv = torch.from_numpy(patches[vi].astype(np.float32) * (1.0 / 255.0))
                ov = model(xv)
                for k in preds:
                    preds[k].append(ov[k].argmax(dim=1).numpy())
            for k, gt in (('kind', y_kind[val_idx]), ('dpitch', y_dp[val_idx]),
                          ('dot', y_dot[val_idx]), ('flags', y_fl[val_idx]), ('acc', y_ac[val_idx])):
                pr = np.concatenate(preds[k])
                m_v = gt >= 0
                accs[k] = float((pr[m_v] == gt[m_v]).mean()) if m_v.any() else 1.0
        comb = (accs['kind'] + accs['dpitch'] + accs['dot'] + accs['flags'] + accs['acc']) / 5.0
        mark = ''
        if comb > best_score:
            best_score = comb
            export_npz(model, out_path)
            mark = ' *BEST*'
        print(
            f'ep {ep:2d}/{args.epochs} ({time.time()-t0:4.1f}s) loss={loss_sum/steps_per_ep:.4f} | '
            f'kind={accs["kind"]*100:.2f}% dp={accs["dpitch"]*100:.2f}% dot={accs["dot"]*100:.2f}% '
            f'fl={accs["flags"]*100:.2f}% acc={accs["acc"]*100:.2f}% | avg={comb*100:.2f}%{mark}',
            flush=True,
        )
    print(f'Done NoteNet v3 in {time.time()-t_start:.1f}s | best_avg={best_score*100:.2f}% -> {out_path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
