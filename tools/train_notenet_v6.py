#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's scaled-up pure-NumPy 5-head NoteNet v6 (~15.3M params).

Upgrades over NoteNet v5 (9.3M, 4x64x64) and photocopy-hardened Stage 3 extensions:
  1. Wider 4 x 80 x 80 context (10.0 x 10.0 staff spaces = +/-5.0*sp around head) covering full
     stems, flags, beams, 3+ ledgers, far accidentals, far dots, and adjacent expression/meter marks.
  2. Deeper 6-block ResNet (48 -> 96 -> 192 -> 320 -> 448 -> [pool 10->5] -> 512 -> 512, fc 1024 -> 512,
     ~15.3M params, ~28.3 MB fp16) with full-patch receptive field and fast 5x5 r5/r6 execution in pure NumPy!
  3. Full hard-error focus on real unmatched OMR FPs (`kind==3 & is_err==1`) and photocopy errors,
     plus score-level zero-leakage validation splitting across `sids`.
  4. Heavy-photocopy & handwriting augmentations:
     - Exact half-step dpitch synthesis + round_place boundary jitter
     - Photocopy toner counter-filling + thick staff-line bridging on hollow half/whole heads (`kind in (1, 2)`)
     - Whole-note passing slur / spur hardening (`kind==2`, preventing 4 -> 2 false-stem flips)
     - Choir pencil-loop overlays on real notes (`kind in (0, 1, 2)`)
     - Faded true augmentation dots + off-axis toner dust speckle immunity
     - Balanced photocopy pinhole hollowing (`10%`) on filled heads (`kind==0`)
  5. Exports fp16 scorereader/notenet*.npz (with optional per-head ensemble weights `head_weights`)
     and verifies exact pure-NumPy parity (< 0.025). Strictly *_dev + synthetic splits ONLY (ZERO holdout).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorereader import notenet as NN  # noqa: E402
from tools.train_notenet_v3 import ResBlock, fold_conv_bn  # noqa: E402


def _assert_no_holdout(path_or_str: object) -> None:
    s = str(path_or_str).lower()
    if 'holdout' in s or 'clean_all' in s:
        raise RuntimeError(f'QUARANTINE VIOLATION: refused forbidden path {path_or_str!r}')


class NoteNetV6Torch(nn.Module):
    def __init__(self, xl: bool = False):
        super().__init__()
        if xl:
            c0, c1, c2, c3, c4, c5, c6, c_fc = 48, 96, 256, 384, 512, 640, 768, 640
        else:
            c0, c1, c2, c3, c4, c5, c6, c_fc = 48, 96, 192, 320, 448, 512, 512, 512
        self.stem_c = nn.Conv2d(4, c0, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(c0)
        self.r1 = ResBlock(c0, c1)
        self.r2 = ResBlock(c1, c2)
        self.r3 = ResBlock(c2, c3)
        self.r4 = ResBlock(c3, c4)
        self.r5 = ResBlock(c4, c5)
        self.r6 = ResBlock(c5, c6)
        self.fc = nn.Linear(2 * c6, c_fc)
        self.drop = nn.Dropout(0.24 if xl else 0.22)
        self.h_kind = nn.Linear(c_fc, 4)
        self.h_dpitch = nn.Linear(c_fc, 5)
        self.h_dot = nn.Linear(c_fc, 2)
        self.h_flags = nn.Linear(c_fc, 3)
        self.h_acc = nn.Linear(c_fc, 4)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        x = F.max_pool2d(x, 2)             # 40x40
        x = F.max_pool2d(self.r1(x), 2)    # 20x20
        x = F.max_pool2d(self.r2(x), 2)    # 10x10
        x = self.r4(self.r3(x))            # 10x10
        x = F.max_pool2d(x, 2)             # 5x5
        x = self.r6(self.r5(x))            # 5x5
        feat = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        feat = self.drop(F.relu(self.fc(feat), inplace=True))
        return {
            'kind': self.h_kind(feat),
            'dpitch': self.h_dpitch(feat),
            'dot': self.h_dot(feat),
            'flags': self.h_flags(feat),
            'acc': self.h_acc(feat),
        }


def export_npz(
    model: NoteNetV6Torch,
    out_path: Path,
    patch_h: int = 80,
    patch_w: int = 80,
    round_place: bool = False,
    head_weights: list[float] | None = None,
) -> None:
    _assert_no_holdout(out_path)
    model.eval()
    d: dict[str, np.ndarray] = {
        'patch_h': np.array([patch_h], dtype=np.int32),
        'patch_w': np.array([patch_w], dtype=np.int32),
        'pool_before_r5': np.array([1], dtype=np.int32),
    }
    if round_place:
        d['round_place_tick'] = np.array([1], dtype=np.int32)
    if head_weights is not None:
        assert len(head_weights) == 5, f'Expected 5 head_weights, got {head_weights}'
        d['head_weights'] = np.array(head_weights, dtype=np.float32)
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    for name, blk in (('r1', model.r1), ('r2', model.r2), ('r3', model.r3),
                      ('r4', model.r4), ('r5', model.r5), ('r6', model.r6)):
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **d)

    dummy = np.random.RandomState(17).randint(0, 256, size=(8, 4, patch_h, patch_w), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_out = NN.forward_logits(dummy, w_np)
    with torch.no_grad():
        th_out = model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0)))
    max_diff = max(float(np.max(np.abs(np_out[k] - th_out[k].numpy()))) for k in np_out)
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={max_diff:.5f}', flush=True)
    assert max_diff < 0.025, f'NumPy parity failed: {max_diff}'


def _draw_synth_acc(ch0: np.ndarray, ch2: np.ndarray, ch3: np.ndarray, kind: int, rng: np.random.Generator) -> bool:
    h, w = ch0.shape
    cy0, cx0 = h // 2, w // 2
    cx = int(rng.integers(cx0 - 24, cx0 - 5))
    cy = int(rng.integers(cy0 - 2, cy0 + 3))
    if float(ch2[max(0, cy - 5):min(h, cy + 6), max(0, cx - 3):min(w, cx + 4)].mean()) > 0.28:
        return False
    col = float(rng.uniform(0.62, 1.0))
    th = 1 if rng.random() < 0.68 else 2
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
        else:  # natural
            hh = int(rng.integers(7, 11))
            cv2.line(u8, (cx - 2, cy - hh), (cx - 2, cy + 3), c_u8, th)
            cv2.line(u8, (cx + 2, cy - 3), (cx + 2, cy + hh), c_u8, th)
            cv2.line(u8, (cx - 2, cy - 3), (cx + 2, cy - 4), c_u8, th)
            cv2.line(u8, (cx - 2, cy + 3), (cx + 2, cy + 2), c_u8, th)
        img[:] = u8.astype(np.float32) * (1.0 / 255.0)
    if rng.random() < 0.7:
        ch3[max(0, cy - 1):min(h, cy + 2), max(0, cx - 1):min(w, cx + 2)] = 1.0
    return True


def _draw_synth_dot(ch0: np.ndarray, ch2: np.ndarray, rng: np.random.Generator) -> bool:
    h, w = ch0.shape
    cy0, cx0 = h // 2, w // 2
    dx = int(rng.integers(6, 19))
    cx = cx0 + dx
    cy = int(rng.integers(cy0 - 3, cy0 + 3))
    if float(ch2[max(0, cy - 3):min(h, cy + 4), max(0, cx - 3):min(w, cx + 4)].mean()) > 0.14:
        return False
    rad = int(rng.choice([1, 1, 2, 2]))
    # Include faded photocopy dots (0.36..0.65) alongside normal dots (0.65..1.0)
    col = float(rng.uniform(0.36, 0.65) if rng.random() < 0.30 else rng.uniform(0.65, 1.0))
    c_u8 = int(round(col * 255.0))
    u0 = (ch0 * 255.0).astype(np.uint8)
    cv2.circle(u0, (cx, cy), rad, c_u8, -1)
    ch0[:] = u0.astype(np.float32) * (1.0 / 255.0)
    if col >= 0.45 or rng.random() < 0.75:
        u2 = (ch2 * 255.0).astype(np.uint8)
        cv2.circle(u2, (cx, cy), rad, 255, -1)
        ch2[:] = u2.astype(np.float32) * (1.0 / 255.0)
    return True


def augment_v6(
    patches: np.ndarray,
    y_dp: np.ndarray,
    y_dot: np.ndarray,
    y_acc: np.ndarray,
    y_kind: np.ndarray,
    rng: np.random.Generator,
    round_place: bool = False,
    counter_fill_p: float = 0.12,
    dot_paste_p: float = 0.07,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """80x80 augmentation with dpitch shift, photocopy counter-filling, whole-note spur hardening, and pencil loops."""
    bsz, _, ph, pw = patches.shape
    cy0, cx0 = ph // 2, pw // 2
    out = patches.astype(np.float32) * (1.0 / 255.0)
    dp_out = y_dp.copy()
    dot_out = y_dot.copy()
    acc_out = y_acc.copy()

    # 1. Exact half-step (4px = 0.5*sp) vertical dpitch synthesis + round_place boundary jitter
    cand_dp = np.where((dp_out == 2) & (y_kind >= 0) & (y_kind <= 2))[0]
    if len(cand_dp):
        u_dp = rng.random(len(cand_dp))
        for idx, u_val in zip(cand_dp, u_dp):
            if round_place:
                if u_val < 0.28:
                    k = int(rng.choice([-2, -1, 1, 2], p=[0.12, 0.38, 0.38, 0.12]))
                    if k == 1:
                        delta = int(rng.choice([-1, 0, 1, 2], p=[0.10, 0.25, 0.30, 0.35]))
                    elif k == -1:
                        delta = int(rng.choice([-2, -1, 0, 1], p=[0.35, 0.30, 0.25, 0.10]))
                    else:
                        delta = int(rng.choice([-2, -1, 0, 1, 2]))
                elif u_val < 0.56:
                    k = 0
                    delta = int(rng.choice([-2, -1, 1, 2]))
                else:
                    continue
                p4 = out[idx]
                staff_ys = np.where(p4[1, :, 0] > 0.70)[0]
                tick_ys = np.where(p4[1, :, cx0 - 4] > 0.95)[0]
                py_p_orig = int(tick_ys[0]) if len(tick_ys) else cy0
                py_p_new = cy0 + delta
                dy_px = (py_p_new - 4 * k) - py_p_orig
                if dy_px != 0:
                    y_src = np.clip(np.arange(ph) - dy_px, 0, ph - 1)
                    for ch_i in (0, 2, 3):
                        p4[ch_i] = p4[ch_i, y_src, :]
                ch1_new = np.zeros((ph, pw), dtype=np.float32)
                for sy in staff_ys:
                    ny = int(sy) + dy_px
                    if 0 <= ny < ph:
                        ch1_new[ny, :] = 220.0 / 255.0
                if 0 <= py_p_new < ph:
                    ch1_new[py_p_new, cx0 - 5:cx0 + 6] = 1.0
                ch1_new[cy0, cx0 - 2:cx0 + 3] = np.maximum(ch1_new[cy0, cx0 - 2:cx0 + 3], 128.0 / 255.0)
                p4[1] = ch1_new
                dp_out[idx] = 2 + k
            else:
                if u_val >= 0.25:
                    continue
                k = int(rng.choice([-2, -1, 1, 2], p=[0.14, 0.36, 0.36, 0.14]))
                dy_px = -4 * k
                p4 = out[idx]
                staff_ys = np.where(p4[1, :, 0] > 0.70)[0]
                y_src = np.clip(np.arange(ph) - dy_px, 0, ph - 1)
                for ch_i in (0, 2, 3):
                    p4[ch_i] = p4[ch_i, y_src, :]
                ch1_new = np.zeros((ph, pw), dtype=np.float32)
                for sy in staff_ys:
                    ny = int(sy) + dy_px
                    if 0 <= ny < ph:
                        ch1_new[ny, :] = 220.0 / 255.0
                ch1_new[cy0, cx0 - 5:cx0 + 6] = 1.0
                ch1_new[cy0, cx0 - 2:cx0 + 3] = np.maximum(ch1_new[cy0, cx0 - 2:cx0 + 3], 128.0 / 255.0)
                p4[1] = ch1_new
                dp_out[idx] = 2 + k

    # 2. Synthetic handwritten accidental pasting on 10% of acc==0 notes
    cand_ac = np.where((acc_out == 0) & (y_kind >= 0) & (y_kind <= 2))[0]
    if len(cand_ac):
        do_ac = rng.random(len(cand_ac)) < 0.10
        for idx in cand_ac[do_ac]:
            ac_k = int(rng.choice([1, 2, 3], p=[0.36, 0.40, 0.24]))
            if _draw_synth_acc(out[idx, 0], out[idx, 2], out[idx, 3], ac_k, rng):
                acc_out[idx] = ac_k

    # 2b. Realistic highlighter-band grey smear on 8% of patches
    do_hl = rng.random(bsz) < 0.08
    for idx in np.where(do_hl)[0]:
        y_a = int(rng.integers(0, max(1, ph - 16)))
        y_b = min(ph, y_a + int(rng.integers(14, 34)))
        shade = float(rng.uniform(0.14, 0.38))
        out[idx, 0, y_a:y_b, :] = np.maximum(out[idx, 0, y_a:y_b, :], shade)

    # 3. Synthetic far-right dot pasting + off-axis toner dust immunity (16%)
    cand_dt = np.where((dot_out == 0) & (y_kind >= 0) & (y_kind <= 1))[0]
    if len(cand_dt) and dot_paste_p > 0.0:
        do_dt = rng.random(len(cand_dt)) < dot_paste_p
        for idx in cand_dt[do_dt]:
            if _draw_synth_dot(out[idx, 0], out[idx, 2], rng):
                dot_out[idx] = 1

    do_dust = rng.random(bsz) < 0.16
    for idx in np.where(do_dust)[0]:
        for _ in range(int(rng.integers(1, 4))):
            sx = int(rng.integers(4, pw - 4))
            sy = int(rng.integers(4, ph - 4))
            # Strictly keep random dust OUT of the canonical augmentation dot zone (cx0+5..cx0+22, cy0-5..cy0+5)
            if (cx0 + 4 <= sx <= cx0 + 23) and (cy0 - 6 <= sy <= cy0 + 6):
                continue
            val_d = float(rng.uniform(0.45, 0.92))
            out[idx, 0, sy, sx] = max(float(out[idx, 0, sy, sx]), val_d)
            if rng.random() < 0.55:
                out[idx, 2, sy, sx] = 1.0

    # 4a. Photocopy counter-filling + thick staff-line bridging on hollow half & whole heads (kind in 1, 2)
    cand_hw = np.where(((y_kind == 1) | (y_kind == 2)) & (dp_out == 2))[0]
    if len(cand_hw) and counter_fill_p > 0.0:
        do_fill = rng.random(len(cand_hw)) < counter_fill_p
        for idx in cand_hw[do_fill]:
            fill_v = float(rng.uniform(0.56, 0.96))
            rx = int(rng.choice([2, 3, 3]))
            ry = int(rng.choice([1, 2, 2]))
            u0 = (out[idx, 0] * 255.0).astype(np.uint8)
            cv2.ellipse(u0, (cx0, cy0), (rx, ry), float(rng.uniform(-25.0, 15.0)), 0, 360,
                        int(round(fill_v * 255.0)), -1)
            out[idx, 0] = np.maximum(out[idx, 0], u0.astype(np.float32) * (1.0 / 255.0))
            if fill_v >= 0.68 or rng.random() < 0.70:
                u2 = (out[idx, 2] * 255.0).astype(np.uint8)
                cv2.ellipse(u2, (cx0, cy0), (rx, ry), 0.0, 0, 360, 255, -1)
                out[idx, 2] = u2.astype(np.float32) * (1.0 / 255.0)
            # Clear or shrink Ch 3 enclosed hole (matching geometric hole < 0.03 on heavy photocopies!)
            if rng.random() < 0.80:
                out[idx, 3, max(0, cy0 - 5):min(ph, cy0 + 6), max(0, cx0 - 6):min(pw, cx0 + 7)] = 0.0
            else:
                out[idx, 3, max(0, cy0 - 5):min(ph, cy0 + 6), max(0, cx0 - 6):min(pw, cx0 + 7)] *= 0.25
            # Thick staff line bridging across the counter
            if rng.random() < 0.50:
                out[idx, 0, max(0, cy0 - 1):min(ph, cy0 + 2), :] = np.maximum(
                    out[idx, 0, max(0, cy0 - 1):min(ph, cy0 + 2), :], float(rng.uniform(0.62, 0.95))
                )

    # 4b. Whole-note (kind==2) passing tie/slur arc & short spur hardening (16%)
    cand_w = np.where((y_kind == 2) & (dp_out == 2))[0]
    if len(cand_w):
        do_sp = rng.random(len(cand_w)) < 0.16
        for idx in cand_w[do_sp]:
            for ch_i in (0, 2):
                u8 = (out[idx, ch_i] * 255.0).astype(np.uint8)
                c_u8 = int(round(float(rng.uniform(0.65, 1.0)) * 255.0)) if ch_i == 0 else 255
                if rng.random() < 0.60:
                    # Passing tie/slur arc touching top or bottom of whole note
                    sign_y = int(rng.choice([-1, 1]))
                    cv2.ellipse(u8, (cx0 + int(rng.integers(-10, 11)), cy0 + sign_y * 6),
                                (int(rng.integers(10, 18)), int(rng.integers(3, 6))),
                                0, 190 if sign_y < 0 else 10, 350 if sign_y < 0 else 170, c_u8, 1)
                else:
                    # Short staff/lyric spur (< 1.4*sp = 11px, NOT a full stem)
                    sx_s = cx0 + int(rng.choice([-5, -4, 4, 5]))
                    sy_s = cy0 + int(rng.choice([-1, 1])) * int(rng.integers(5, 11))
                    cv2.line(u8, (sx_s, cy0), (sx_s, sy_s), c_u8, 1)
                out[idx, ch_i] = u8.astype(np.float32) * (1.0 / 255.0)

    # 4c. Choir pencil circle/arc overlay on 8% of real notes (kind in 0, 1, 2)
    cand_real = np.where((y_kind >= 0) & (y_kind <= 2))[0]
    if len(cand_real):
        do_pc = rng.random(len(cand_real)) < 0.08
        for idx in cand_real[do_pc]:
            p_val = float(rng.uniform(0.24, 0.56))
            rx = int(rng.integers(9, 20))
            ry = int(rng.integers(8, 17))
            ecx = cx0 + int(rng.integers(-5, 6))
            ecy = cy0 + int(rng.integers(-5, 6))
            u0 = (out[idx, 0] * 255.0).astype(np.uint8)
            cv2.ellipse(u0, (ecx, ecy), (rx, ry), float(rng.uniform(-20.0, 20.0)), 0, 350,
                        int(round(p_val * 255.0)), 1, cv2.LINE_AA)
            out[idx, 0] = np.maximum(out[idx, 0], u0.astype(np.float32) * (1.0 / 255.0))
            if p_val >= 0.36:
                u2 = (out[idx, 2] * 255.0).astype(np.uint8)
                cv2.ellipse(u2, (ecx, ecy), (rx, ry), 0.0, 0, 350, 255, 1)
                out[idx, 2] = u2.astype(np.float32) * (1.0 / 255.0)

    # 4d. Balanced photocopy pinhole-hollowing on 10% of filled heads (kind==0 & dpitch==2)
    cand_f = np.where((y_kind == 0) & (dp_out == 2))[0]
    if len(cand_f):
        do_ph = rng.random(len(cand_f)) < 0.10
        for idx in cand_f[do_ph]:
            if float(out[idx, 2, cy0 - 2:cy0 + 3, cx0 - 2:cx0 + 3].mean()) < 0.55:
                continue
            rad = int(rng.choice([1, 1, 2]))
            cx = int(rng.integers(cx0 - 1, cx0 + 2))
            cy = int(rng.integers(cy0 - 1, cy0 + 2))
            val_in = float(rng.uniform(0.0, 0.28))
            for ch_i in (0, 2):
                u8 = (out[idx, ch_i] * 255.0).astype(np.uint8)
                cv2.circle(u8, (cx, cy), rad, int(round(val_in * 255.0)), -1)
                out[idx, ch_i] = u8.astype(np.float32) * (1.0 / 255.0)
            u3 = (out[idx, 3] * 255.0).astype(np.uint8)
            cv2.circle(u3, (cx, cy), rad, 255, -1)
            out[idx, 3] = u3.astype(np.float32) * (1.0 / 255.0)

    # 5. Small spatial jitter (+/-2px x, +/-1px y on all 4 channels jointly)
    dxs = rng.integers(-2, 3, size=bsz)
    dys = rng.integers(-1, 2, size=bsz)
    grid_y = np.arange(ph)
    grid_x = np.arange(pw)
    for i in range(bsz):
        dx, dy = int(dxs[i]), int(dys[i])
        if dx != 0 or dy != 0:
            ys = np.clip(grid_y - dy, 0, ph - 1)
            xs = np.clip(grid_x - dx, 0, pw - 1)
            out[i] = out[i][:, ys, :][:, :, xs]

    # 6. Photometric contrast/gamma + photocopy speckle noise on Ch 0
    contrast = rng.uniform(0.74, 1.30, size=(bsz, 1, 1)).astype(np.float32)
    bias = rng.uniform(-0.08, 0.08, size=(bsz, 1, 1)).astype(np.float32)
    out[:, 0] = np.clip(out[:, 0] * contrast + bias, 0.0, 1.0)
    if rng.random() < 0.60:
        noise = rng.normal(0.0, 0.035, size=(bsz, ph, pw)).astype(np.float32)
        out[:, 0] = np.clip(out[:, 0] + noise, 0.0, 1.0)
    return out, dp_out, dot_out, acc_out


def _build_score_level_split(
    sids: np.ndarray,
    split_id: np.ndarray,
    val_frac: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Splits train/val strictly by score ID so zero same-page or same-hymn patches leak into validation.

    Keeps all real thick_dev (split_id==2) scores in train (since thick_dev has only 15 scores) while holding out
    unseen score IDs from clean_dev (split_id==0), hand_dev (split_id==1), and orth_photocopy (split_id==4).
    """
    sids_str = np.array([str(s) for s in sids])
    val_sids: set[str] = set()
    for sp_c in (0, 1, 4):
        sp_sids = sorted(set(sids_str[split_id == sp_c]))
        if len(sp_sids) >= 8:
            perm_s = rng.permutation(len(sp_sids))
            n_hold = max(2, int(round(val_frac * len(sp_sids))))
            for idx_s in perm_s[:n_hold]:
                val_sids.add(sp_sids[int(idx_s)])
    is_val = np.array([s in val_sids for s in sids_str], dtype=bool)
    val_idx = np.where(is_val)[0]
    tr_idx = np.where(~is_val)[0]
    return tr_idx, val_idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/notenet_v6_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/notenet_v6.npz')
    ap.add_argument('--ckpt', default='/tmp/scorereader_v6/notenet_v6_ckpt.pt')
    ap.add_argument('--init-pt', default='')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--steps', type=int, default=220)
    ap.add_argument('--batch', type=int, default=96)
    ap.add_argument('--lr', type=float, default=4.0e-4)
    ap.add_argument('--threads', type=int, default=20)
    ap.add_argument('--round-place', action='store_true', default=False)
    ap.add_argument('--xl', action='store_true', default=False)
    ap.add_argument('--seed', type=int, default=2031)
    ap.add_argument('--kind-w', type=float, default=1.80)
    ap.add_argument('--dp-w', type=float, default=1.65)
    ap.add_argument('--err-w', type=float, default=5.5)
    ap.add_argument('--hand-w', type=float, default=3.0)
    ap.add_argument('--thick-w', type=float, default=3.4)
    ap.add_argument('--mock-w', type=float, default=1.2)
    ap.add_argument('--orth-w', type=float, default=1.9)
    ap.add_argument('--val-frac', type=float, default=0.08)
    ap.add_argument('--counter-fill-p', type=float, default=0.12)
    ap.add_argument('--dot-paste-p', type=float, default=0.06)
    ap.add_argument('--w-kind', default='1.15,1.10,1.45,1.42')
    ap.add_argument('--w-dot', default='1.15,1.40')
    ap.add_argument('--head-weights', default='', help='Optional 5 comma-separated head weights for export_npz')
    args = ap.parse_args()

    for p_chk in (args.data, args.out, args.ckpt, args.init_pt):
        if p_chk:
            _assert_no_holdout(p_chk)

    head_weights = [float(x) for x in args.head_weights.split(',') if x.strip()] if args.head_weights.strip() else None

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    d = np.load(args.data, allow_pickle=True)
    round_place = bool(args.round_place) or (
        'round_place_tick' in d.files and float(np.asarray(d['round_place_tick']).flat[0]) > 0.5
    )
    patches = d['patches']
    y_kind = d['y_kind'].astype(np.int64)
    y_dp = d['y_dpitch'].astype(np.int64)
    y_dot = d['y_dot'].astype(np.int64)
    y_fl = d['y_flags'].astype(np.int64)
    y_ac = d['y_acc'].astype(np.int64)
    split_id = d['split_id']
    is_err = d['is_err']
    n, _, ph, pw = patches.shape

    if 'sids' in d.files:
        tr_idx, val_idx = _build_score_level_split(d['sids'], split_id, args.val_frac, rng)
    else:
        perm = rng.permutation(n)
        n_val = max(1200, int(args.val_frac * n))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

    w_tr = np.ones(len(tr_idx), dtype=np.float64)
    w_tr[split_id[tr_idx] == 1] *= float(args.hand_w)
    w_tr[split_id[tr_idx] == 2] *= float(args.thick_w)
    w_tr[split_id[tr_idx] == 3] *= float(args.mock_w)
    w_tr[split_id[tr_idx] == 4] *= float(args.orth_w)
    w_tr[is_err[tr_idx] == 1] *= float(args.err_w)
    w_tr[y_kind[tr_idx] == 1] *= 1.05
    w_tr[y_kind[tr_idx] == 2] *= 2.5
    w_tr[(y_kind[tr_idx] == 3) & (is_err[tr_idx] == 1)] *= 1.50
    w_tr[(y_kind[tr_idx] == 3) & (is_err[tr_idx] == 0)] *= 0.85
    w_tr[(y_dp[tr_idx] >= 0) & (y_dp[tr_idx] != 2)] *= 2.4
    w_tr[y_dot[tr_idx] == 1] *= 2.1
    w_tr[y_fl[tr_idx] == 1] *= 2.0
    w_tr[y_fl[tr_idx] == 2] *= 3.2
    w_tr[y_ac[tr_idx] > 0] *= 5.0
    w_tr /= w_tr.sum()

    model = NoteNetV6Torch(xl=args.xl).to(device)
    if args.init_pt and Path(args.init_pt).exists():
        ck0 = torch.load(args.init_pt, map_location=device, weights_only=False)
        model.load_state_dict(ck0['model'] if isinstance(ck0, dict) and 'model' in ck0 else ck0)
        print(f'Warm-started NoteNet from {args.init_pt}', flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    real_fp_n = int(((y_kind == 3) & (is_err == 1)).sum())
    real_dp_n = int(((y_dp >= 0) & (y_dp != 2)).sum())
    print(f'NoteNetV6Torch ({device}): {n_params/1e6:.2f}M params | patch={ph}x{pw} round_place={round_place} | '
          f'train={len(tr_idx)} val={len(val_idx)} (real_fp={real_fp_n}, dp_err={real_dp_n}) | '
          f'orth={(split_id==4).sum()} thick={(split_id==2).sum()} threads={args.threads}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    steps_per_ep = int(args.steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep,
        pct_start=0.10, div_factor=10.0, final_div_factor=50.0,
    )

    w_kind = torch.tensor([float(x) for x in args.w_kind.split(',')], device=device)
    w_dp = torch.tensor([1.55, 1.35, 1.0, 1.35, 1.55], device=device)
    w_dot = torch.tensor([float(x) for x in args.w_dot.split(',')], device=device)
    w_fl = torch.tensor([1.0, 1.55, 2.15], device=device)
    w_ac = torch.tensor([1.0, 2.3, 2.3, 2.5], device=device)

    def _ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        valid = target >= 0
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid], target[valid], weight=weight, label_smoothing=0.008)

    best_score = -1.0
    out_path = Path(args.out)
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        t0 = time.time()
        for _ in range(steps_per_ep):
            sel = rng.choice(tr_idx, size=args.batch, replace=True, p=w_tr)
            xb, dp_b, dot_b, ac_b = augment_v6(
                patches[sel], y_dp[sel], y_dot[sel], y_ac[sel], y_kind[sel], rng,
                round_place=round_place,
                counter_fill_p=float(args.counter_fill_p),
                dot_paste_p=float(args.dot_paste_p),
            )
            xt = torch.from_numpy(xb).to(device)
            out = model(xt)
            loss = (
                args.kind_w * _ce(out['kind'], torch.from_numpy(y_kind[sel]).to(device), w_kind)
                + args.dp_w * _ce(out['dpitch'], torch.from_numpy(dp_b).to(device), w_dp)
                + 1.15 * _ce(out['dot'], torch.from_numpy(dot_b).to(device), w_dot)
                + 1.25 * _ce(out['flags'], torch.from_numpy(y_fl[sel]).to(device), w_fl)
                + 1.55 * _ce(out['acc'], torch.from_numpy(ac_b).to(device), w_ac)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())

        model.eval()
        accs = {}
        with torch.no_grad():
            preds = {k: [] for k in ('kind', 'dpitch', 'dot', 'flags', 'acc')}
            for i in range(0, len(val_idx), 192):
                vi = val_idx[i:i + 192]
                xv = torch.from_numpy(patches[vi].astype(np.float32) * (1.0 / 255.0)).to(device)
                ov = model(xv)
                for k in preds:
                    preds[k].append(ov[k].argmax(dim=1).cpu().numpy())
            for k, gt in (('kind', y_kind[val_idx]), ('dpitch', y_dp[val_idx]),
                          ('dot', y_dot[val_idx]), ('flags', y_fl[val_idx]), ('acc', y_ac[val_idx])):
                pr = np.concatenate(preds[k])
                m_v = gt >= 0
                accs[k] = float((pr[m_v] == gt[m_v]).mean()) if m_v.any() else 1.0
            pr_k = np.concatenate(preds['kind'])
            m_rfp = (y_kind[val_idx] == 3) & (is_err[val_idx] == 1)
            rfp_rec = float((pr_k[m_rfp] == 3).mean()) if m_rfp.any() else 1.0
            m_hw = (y_kind[val_idx] == 1) | (y_kind[val_idx] == 2)
            hw_rec = float((pr_k[m_hw] == y_kind[val_idx][m_hw]).mean()) if m_hw.any() else 1.0

        comb = (accs['kind'] + accs['dpitch'] + accs['dot'] + accs['flags'] + accs['acc']) / 5.0
        mark = ''
        min_best_ep = max(1, args.epochs // 2) if args.init_pt else 1
        if ep >= min_best_ep and comb > best_score:
            best_score = comb
            export_npz(model, out_path, patch_h=ph, patch_w=pw, round_place=round_place, head_weights=head_weights)
            if args.ckpt:
                Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
                torch.save({'epoch': ep, 'model': model.state_dict(), 'best': best_score}, args.ckpt)
            mark = ' *BEST*'
        print(
            f'ep {ep:2d}/{args.epochs} ({time.time()-t0:4.1f}s) loss={loss_sum/steps_per_ep:.4f} | '
            f'kind={accs["kind"]*100:.2f}% (hw={hw_rec*100:.1f}% rfp={rfp_rec*100:.1f}%) '
            f'dp={accs["dpitch"]*100:.2f}% dot={accs["dot"]*100:.2f}% fl={accs["flags"]*100:.2f}% '
            f'acc={accs["acc"]*100:.2f}% | avg={comb*100:.2f}%{mark}',
            flush=True,
        )
    if args.init_pt:
        final_p = out_path.with_name(out_path.stem + '_final.npz')
        export_npz(model, final_p, patch_h=ph, patch_w=pw, round_place=round_place, head_weights=head_weights)
    print(f'Done NoteNet v6 in {time.time()-t_start:.1f}s | best_avg={best_score*100:.2f}% -> {out_path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
