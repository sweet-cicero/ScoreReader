#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's clean-mask, scaled pure-NumPy 4x112xW 9ch ResNet-FPN (HandDetNet v4).

Key upgrades over HandDetNet v3 (~3.94M params, single poisoned trust_bg):
  1. Per-channel-group background trust masks (B, 9, H/2, W/2):
       - Heads (ch 0..2), Rests (ch 3..5), Accidentals (ch 6..8) each have independent trust_bg!
       - Missed notes, missed cursive rests, and missed handwritten accidentals are NEVER trained as 0.0!
  2. Trains on GT-aligned positive-mined *_dev data (/tmp/scorereader_v6/handdet_v4_dev.npz — ZERO holdout!)
     with 2.5x hard handwritten strip upsampling.
  3. Adds 5 targeted synthetic handwritten styles:
       - photocopy_hollow_q (small circular filled quarter heads hollowed by thresholding -> ch 0!)
       - flat_dash (horizontal dash-shaped filled heads -> ch 0!)
       - chant_breve (rectangular/diamond hollow chant heads -> ch 2!)
       - kazan_ison_drone (small flat hollow D4/C4 whole notes under stemmed melody -> ch 2!)
       - cursive_rest (cursive z/3/S and paired adjacent quarter rests -> ch 3!)
  4. Scaled 320-ch deep bottleneck (~5.8M params, ~10.5 MB fp16), 100% drop-in compatible with scorereader/handdet.py!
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

from scorereader import handdet as HD  # noqa: E402

STRIP_H = 112
NUM_CH = 9  # [filled, hollow_half, whole, q_rest, e_rest, b_rest, sharp, flat, natural]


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


class HandDetV4Torch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(4, 32, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(32)
        self.e1 = ResBlock(32, 64)
        self.e2 = ResBlock(64, 128)
        self.e3 = ResBlock(128, 320)
        self.e4 = ResBlock(320, 320)
        self.e5 = ResBlock(320, 320)

        self.lat3_c = nn.Conv2d(320, 192, 1, bias=False)
        self.lat3_b = nn.BatchNorm2d(192)
        self.lat2_c = nn.Conv2d(128, 192, 1, bias=False)
        self.lat2_b = nn.BatchNorm2d(192)
        self.fpn2_c = nn.Conv2d(192, 128, 3, padding=1, bias=False)
        self.fpn2_b = nn.BatchNorm2d(128)
        self.lat1_c = nn.Conv2d(64, 128, 1, bias=False)
        self.lat1_b = nn.BatchNorm2d(128)
        self.fpn1_c = nn.Conv2d(128, 96, 3, padding=1, bias=False)
        self.fpn1_b = nn.BatchNorm2d(96)
        self.head = nn.Conv2d(96, NUM_CH, 1)
        nn.init.constant_(self.head.bias, -2.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        e1 = self.e1(F.max_pool2d(x, 2))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e5(self.e4(self.e3(F.max_pool2d(e2, 2))))
        p3 = self.lat3_b(self.lat3_c(e3))
        p2 = self.lat2_b(self.lat2_c(e2)) + F.interpolate(p3, scale_factor=2, mode='nearest')
        p2 = F.relu(self.fpn2_b(self.fpn2_c(p2)), inplace=True)
        p1 = self.lat1_b(self.lat1_c(e1)) + F.interpolate(p2, scale_factor=2, mode='nearest')
        p1 = F.relu(self.fpn1_b(self.fpn1_c(p1)), inplace=True)
        return self.head(p1)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + float(bn.eps))
    b_c = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros_like(mean)
    return (w * scale.reshape(-1, 1, 1, 1)).astype(np.float16), ((b_c - mean) * scale + beta).astype(np.float16)


def export_npz(model: HandDetV4Torch, out_path: Path) -> None:
    model.eval()
    d: dict[str, np.ndarray] = {'strip_h': np.array([STRIP_H], dtype=np.int32)}
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    for name, blk in (('e1', model.e1), ('e2', model.e2), ('e3', model.e3), ('e4', model.e4), ('e5', model.e5)):
        d[f'{name}_c1_w'], d[f'{name}_c1_b'] = fold_conv_bn(blk.c1, blk.b1)
        d[f'{name}_c2_w'], d[f'{name}_c2_b'] = fold_conv_bn(blk.c2, blk.b2)
        if blk.has_sk:
            d[f'{name}_sk_w'], d[f'{name}_sk_b'] = fold_conv_bn(blk.sk, blk.bsk)
    for name in ('lat3', 'lat2', 'fpn2', 'lat1', 'fpn1'):
        d[f'{name}_w'], d[f'{name}_b'] = fold_conv_bn(getattr(model, f'{name}_c'), getattr(model, f'{name}_b'))
    d['head_w'] = model.head.weight.detach().cpu().numpy().astype(np.float16)
    d['head_b'] = model.head.bias.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_path, **d)

    dummy = np.random.RandomState(17).randint(0, 256, size=(4, STRIP_H, 256), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_hm = HD.forward_heatmaps(dummy, w_np)
    with torch.no_grad():
        th_hm = torch.sigmoid(model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0))[None]))[0].numpy()
    diff = float(np.max(np.abs(np_hm - th_hm)))
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={diff:.5f}', flush=True)
    assert diff < 0.015, f'NumPy parity failed: {diff}'


def render_heatmap(pts: np.ndarray, w_out: int, sigma: float = 1.15) -> tuple[np.ndarray, np.ndarray]:
    """Returns (hm: (9, H/2, W/2), pos_vic_groups: (3, H/2, W/2))."""
    h_out = STRIP_H // 2
    hm = np.zeros((NUM_CH, h_out, w_out), dtype=np.float32)
    pos_vic = np.zeros((3, h_out, w_out), dtype=np.float32)
    rad = int(math.ceil(3.0 * sigma))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    g2d = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma)).astype(np.float32)
    for row in pts:
        xs, ys, ch = float(row[0]), float(row[1]), int(row[2])
        if not (0 <= ch < NUM_CH):
            continue
        cx = int(round((xs - 0.5) / 2.0))
        cy = int(round((ys - 0.5) / 2.0))
        if not (0 <= cx < w_out and 0 <= cy < h_out):
            continue
        x0, x1 = max(0, cx - rad), min(w_out, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(h_out, cy + rad + 1)
        gx0, gx1 = x0 - (cx - rad), x1 - (cx - rad)
        gy0, gy1 = y0 - (cy - rad), y1 - (cy - rad)
        hm[ch, y0:y1, x0:x1] = np.maximum(hm[ch, y0:y1, x0:x1], g2d[gy0:gy1, gx0:gx1])
        grp = 0 if ch <= 2 else (1 if ch <= 5 else 2)
        pos_vic[grp, max(0, cy - 3):min(h_out, cy + 4), max(0, cx - 3):min(w_out, cx + 4)] = 1.0
    return hm, pos_vic


def _draw_accidental(ink: np.ndarray, bare: np.ndarray, holes: np.ndarray,
                     ax: int, ay: int, kind: int, col: int, rng: random.Random) -> None:
    th = rng.choice([1, 1, 2])
    lean = rng.randint(-1, 2)
    if kind == 6:  # sharp
        cv2.line(ink, (ax - 2 + lean, ay - 7), (ax - 2, ay + 7), col, th)
        cv2.line(ink, (ax + 2 + lean, ay - 8), (ax + 2, ay + 6), col, th)
        cv2.line(ink, (ax - 5, ay - 2), (ax + 5, ay - 4), col, th)
        cv2.line(ink, (ax - 5, ay + 4), (ax + 5, ay + 2), col, th)
        cv2.line(bare, (ax - 2 + lean, ay - 7), (ax - 2, ay + 7), col, th)
        cv2.line(bare, (ax + 2 + lean, ay - 8), (ax + 2, ay + 6), col, th)
        cv2.line(bare, (ax - 5, ay - 2), (ax + 5, ay - 4), col, th)
        cv2.line(bare, (ax - 5, ay + 4), (ax + 5, ay + 2), col, th)
    elif kind == 7:  # flat
        cv2.line(ink, (ax - 2 + lean, ay - 9), (ax - 2, ay + 4), col, th)
        cv2.ellipse(ink, (ax + 1, ay + 1), (3, 3), 0, -90, 90, col, th)
        cv2.line(bare, (ax - 2 + lean, ay - 9), (ax - 2, ay + 4), col, th)
        cv2.ellipse(bare, (ax + 1, ay + 1), (3, 3), 0, -90, 90, col, th)
    else:  # natural
        cv2.line(ink, (ax - 2 + lean, ay - 8), (ax - 2, ay + 3), col, th)
        cv2.line(ink, (ax + 2 + lean, ay - 3), (ax + 2, ay + 8), col, th)
        cv2.line(ink, (ax - 2, ay - 3), (ax + 2, ay - 4), col, th)
        cv2.line(ink, (ax - 2, ay + 3), (ax + 2, ay + 2), col, th)
        cv2.line(bare, (ax - 2 + lean, ay - 8), (ax - 2, ay + 3), col, th)
        cv2.line(bare, (ax + 2 + lean, ay - 3), (ax + 2, ay + 8), col, th)
        cv2.line(bare, (ax - 2, ay - 3), (ax + 2, ay - 4), col, th)
        cv2.line(bare, (ax - 2, ay + 3), (ax + 2, ay + 2), col, th)


def _draw_q_rest(ink: np.ndarray, bare: np.ndarray, rx_c: int, ry: int, col: int, rng: random.Random) -> None:
    rh = rng.randint(14, 25)
    rw = rng.randint(5, 10)
    y0 = ry - rh // 2
    th_r = rng.choice([1, 2])
    mode = rng.choice(['zig', 'cursive_z', 'cursive_3'])
    if mode == 'zig':
        pts = np.array([
            [rx_c - rw // 2, y0],
            [rx_c + rw // 2, y0 + int(0.32 * rh)],
            [rx_c - rw // 2, y0 + int(0.68 * rh)],
            [rx_c + rw // 2, y0 + rh],
        ], np.int32)
        cv2.polylines(ink, [pts], False, col, th_r)
        cv2.polylines(bare, [pts], False, col, th_r)
    elif mode == 'cursive_z':
        pts = np.array([
            [rx_c - rw // 2, y0 + 2],
            [rx_c + rw // 2, y0],
            [rx_c - rw // 2, y0 + int(0.50 * rh)],
            [rx_c + rw // 2, y0 + int(0.58 * rh)],
            [rx_c - rw // 3, y0 + rh],
        ], np.int32)
        cv2.polylines(ink, [pts], False, col, th_r)
        cv2.polylines(bare, [pts], False, col, th_r)
    else:
        cv2.ellipse(ink, (rx_c, y0 + rh // 4), (rw // 2 + 1, rh // 4), 0, -110, 120, col, th_r)
        cv2.ellipse(ink, (rx_c, y0 + 3 * rh // 4), (rw // 2 + 1, rh // 4), 0, -120, 130, col, th_r)
        cv2.ellipse(bare, (rx_c, y0 + rh // 4), (rw // 2 + 1, rh // 4), 0, -110, 120, col, th_r)
        cv2.ellipse(bare, (rx_c, y0 + 3 * rh // 4), (rw // 2 + 1, rh // 4), 0, -120, 130, col, th_r)


def make_synth_hand_strip(rng: random.Random, w_crop: int = 384) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates a 100%-exact 4-channel synthetic handwritten strip (4, 112, w_crop) with 9ch heatmaps & mask."""
    h = STRIP_H
    sp = 8.0
    mid_y = 56.0
    lines_y = [40, 48, 56, 64, 72]
    ink = np.zeros((h, w_crop), dtype=np.uint8)
    bare = np.zeros((h, w_crop), dtype=np.uint8)
    smap = np.zeros((h, w_crop), dtype=np.uint8)
    holes = np.zeros((h, w_crop), dtype=np.uint8)

    style = rng.choice([
        'slash', 'karam_mensural', 'thick_slash', 'small_hollow', 'standard_hand',
        'kazan_zigzag', 'high_tenor', 'photocopy_hollow_q', 'flat_dash',
        'chant_breve', 'kazan_ison_drone', 'cursive_rest',
    ])
    ink_col = rng.randint(185, 255)
    line_col = rng.randint(155, 245)
    line_th = 2 if style == 'thick_slash' else rng.choice([1, 1, 1, 2])

    ph = rng.uniform(0, 6.28)
    amp = rng.uniform(0.0, 0.75)
    for ly in lines_y:
        smap[ly, :] = 255
        pts_l = [[x, int(round(ly + amp * math.sin(x * 0.02 + ph)))] for x in range(0, w_crop, 16)]
        pts_l.append([w_crop - 1, int(round(ly + amp * math.sin(w_crop * 0.02 + ph)))])
        cv2.polylines(ink, [np.array(pts_l, np.int32)], False, line_col, line_th)

    bx = rng.randint(45, 95)
    bar_xs = []
    while bx < w_crop - 25:
        is_dbl = rng.random() < 0.22
        b_th = rng.choice([1, 2]) if not is_dbl else rng.choice([2, 3])
        cv2.line(ink, (bx, lines_y[0]), (bx, lines_y[4]), line_col, b_th)
        cv2.line(bare, (bx, lines_y[0]), (bx, lines_y[4]), line_col, b_th)
        if is_dbl and bx + 5 < w_crop:
            cv2.line(ink, (bx + 4, lines_y[0]), (bx + 4, lines_y[4]), line_col, 1)
            cv2.line(bare, (bx + 4, lines_y[0]), (bx + 4, lines_y[4]), line_col, 1)
        bar_xs.append(bx)
        bx += rng.randint(68, 130)

    # Explicit negative distractors
    if rng.random() < 0.80:
        for _ in range(rng.randint(6, 20)):
            lx = rng.randint(10, w_crop - 15)
            ly = rng.randint(92, 108) if rng.random() < 0.75 else rng.randint(4, 15)
            cv2.ellipse(ink, (lx, ly), (rng.randint(2, 5), rng.randint(2, 4)), 0, 0, 360, rng.randint(130, 230), 1)
            cv2.ellipse(bare, (lx, ly), (rng.randint(2, 5), rng.randint(2, 4)), 0, 0, 360, rng.randint(130, 230), 1)
    if rng.random() < 0.45:
        for _ in range(rng.randint(1, 3)):
            cx_b = rng.randint(25, w_crop - 25)
            cy_b = rng.randint(34, 43)
            cv2.circle(ink, (cx_b, cy_b), 2, ink_col, -1)
            cv2.circle(bare, (cx_b, cy_b), 2, ink_col, -1)
            cv2.line(ink, (cx_b + 1, cy_b + 1), (cx_b - 2, cy_b + 6), ink_col, 1)
            cv2.line(bare, (cx_b + 1, cy_b + 1), (cx_b - 2, cy_b + 6), ink_col, 1)
    if rng.random() < 0.25:
        for _ in range(rng.randint(1, 2)):
            kx = rng.randint(24, w_crop - 30)
            ky = rng.randint(79, 86)
            cv2.ellipse(ink, (kx, ky), (3, 2), 0, 0, 360, ink_col, 1)
            cv2.ellipse(bare, (kx, ky), (3, 2), 0, 0, 360, ink_col, 1)
            cv2.line(ink, (kx - 5, ky - 3), (kx - 5, ky + 3), ink_col, 1)
            cv2.line(ink, (kx + 5, ky - 3), (kx + 5, ky + 3), ink_col, 1)
            cv2.line(bare, (kx - 5, ky - 3), (kx - 5, ky + 3), ink_col, 1)
            cv2.line(bare, (kx + 5, ky - 3), (kx + 5, ky + 3), ink_col, 1)
    if rng.random() < 0.50:
        for _ in range(rng.randint(1, 3)):
            sx = rng.randint(25, w_crop - 60)
            sy = rng.choice([rng.randint(22, 34), rng.randint(76, 86)])
            cv2.ellipse(ink, (sx + 20, sy), (rng.randint(14, 28), rng.randint(4, 8)), 0, 190, 350, ink_col, 1)
            cv2.ellipse(bare, (sx + 20, sy), (rng.randint(14, 28), rng.randint(4, 8)), 0, 190, 350, ink_col, 1)

    pts_out: list[tuple[float, float, int]] = []
    x = rng.randint(16, 28)
    prev_beam_top = None
    bar_seen = set()
    while x < w_crop - 18:
        near_bar = [b for b in bar_xs if abs(x - b) < 9]
        if near_bar:
            if rng.random() < 0.25 and near_bar[0] - 8 > 14 and not any(abs(p[0] - (near_bar[0] - 7)) < 8 for p in pts_out):
                rx_c = near_bar[0] - rng.randint(6, 8)
                ry = int(mid_y) + rng.randint(-2, 2)
                _draw_q_rest(ink, bare, rx_c, ry, ink_col, rng)
                pts_out.append((float(rx_c), float(ry), 3))
            x += 12
            prev_beam_top = None
            continue

        r_ev = rng.random()
        if r_ev < 0.16 or (style in ('kazan_zigzag', 'cursive_rest') and r_ev < 0.34):
            r_kind = rng.choice([3, 3, 3, 4, 5])
            if r_kind == 3:
                n_r = 2 if (rng.random() < 0.30 and x < w_crop - 36) else 1
                for ri in range(n_r):
                    rx_c = x + ri * rng.randint(13, 20)
                    if rx_c >= w_crop - 16 or any(abs(rx_c - b) < 7 for b in bar_xs):
                        break
                    if style == 'high_tenor' and ri == 0 and rng.random() < 0.35:
                        ry = rng.randint(20, 27)
                    else:
                        ry = int(mid_y) + rng.randint(-3, 3)
                    _draw_q_rest(ink, bare, rx_c, ry, ink_col, rng)
                    if rng.random() < 0.08:
                        cv2.line(ink, (rx_c + 2, ry - 18), (rx_c + 1, ry + 18), ink_col, 1)
                        cv2.line(bare, (rx_c + 2, ry - 18), (rx_c + 1, ry + 18), ink_col, 1)
                    pts_out.append((float(rx_c), float(ry), 3))
                if n_r == 2:
                    x += 18
            elif r_kind == 4:
                ry = int(mid_y) - 2 + rng.randint(-3, 3)
                cv2.circle(ink, (x - 2, ry - 3), 2, ink_col, -1)
                cv2.circle(bare, (x - 2, ry - 3), 2, ink_col, -1)
                cv2.line(ink, (x + 2, ry - 4), (x - 2, ry + 7), ink_col, 1)
                cv2.line(bare, (x + 2, ry - 4), (x - 2, ry + 7), ink_col, 1)
                pts_out.append((float(x), float(ry), 4))
            else:
                is_whole = rng.random() < 0.5
                ry = 50 if is_whole else 54
                bw_r = rng.randint(5, 10)
                bh_r = rng.randint(2, 4)
                cv2.rectangle(ink, (x - bw_r, ry - bh_r), (x + bw_r, ry + bh_r), ink_col, -1)
                cv2.rectangle(bare, (x - bw_r, ry - bh_r), (x + bw_r, ry + bh_r), ink_col, -1)
                if rng.random() < 0.35:
                    cv2.rectangle(ink, (x - max(1, bw_r - 2), ry - 1), (x + max(1, bw_r - 2), ry), 0, -1)
                    cv2.rectangle(bare, (x - max(1, bw_r - 2), ry - 1), (x + max(1, bw_r - 2), ry), 0, -1)
                pts_out.append((float(x), float(ry), 5))
            prev_beam_top = None
            x += rng.randint(18, 30)
            continue

        if style == 'high_tenor':
            step = rng.randint(5, 11) if rng.random() < 0.72 else rng.randint(-6, 4)
        elif style == 'kazan_ison_drone':
            step = rng.randint(-2, 3)
        else:
            step = rng.randint(-9, 10)

        n_voices = 2 if (style != 'kazan_ison_drone' and rng.random() < (0.55 if style == 'karam_mensural' else 0.40)) else 1
        steps = [step]
        if n_voices == 2:
            if style == 'high_tenor' and step >= 6:
                steps.append(rng.randint(-5, 2))
            else:
                d_v = rng.choice([1, 2, 3, 4])
                s2 = step - d_v if step > -2 else step + d_v
                if -9 <= s2 <= 10:
                    steps.append(s2)

        if style == 'karam_mensural':
            kind = rng.choices([0, 1, 2], weights=[0.18, 0.62, 0.20])[0]
        elif style == 'photocopy_hollow_q':
            kind = rng.choices([0, 1, 2], weights=[0.72, 0.22, 0.06])[0]
        elif style == 'flat_dash':
            kind = rng.choices([0, 1, 2], weights=[0.75, 0.20, 0.05])[0]
        elif style == 'chant_breve':
            kind = rng.choices([0, 1, 2], weights=[0.40, 0.20, 0.40])[0]
        elif style == 'small_hollow':
            kind = rng.choices([0, 1, 2], weights=[0.35, 0.52, 0.13])[0]
        else:
            kind = rng.choices([0, 1, 2], weights=[0.55, 0.35, 0.10])[0]

        if rng.random() < 0.30 and x >= 22 and not any(abs(x - 9 - b) < 3 for b in bar_xs):
            acc_ch = rng.choice([6, 7, 8])
            acc_st = steps[0]
            ax = x - rng.randint(6, 13)
            ay = int(round(mid_y - acc_st * 4.0))
            if 10 <= ay <= h - 10 and not any(abs(p[0] - ax) < 7 and abs(p[1] - ay) < 8 for p in pts_out):
                _draw_accidental(ink, bare, holes, ax, ay, acc_ch, ink_col, rng)
                pts_out.append((float(ax), float(ay), acc_ch))

        # Kazan D4/C4 ison drone whole note right under first note of each bar!
        if style == 'kazan_ison_drone':
            bar_idx = sum(1 for b in bar_xs if b < x)
            if bar_idx not in bar_seen:
                bar_seen.add(bar_idx)
                ison_st = rng.choice([-5, -6])
                icy = int(round(mid_y - ison_st * 4.0))
                if ison_st <= -6:
                    cv2.line(ink, (x - 7, icy), (x + 7, icy), line_col, 1)
                    cv2.line(bare, (x - 7, icy), (x + 7, icy), line_col, 1)
                rx_i, ry_i = rng.randint(4, 5), 2
                cv2.ellipse(ink, (x, icy), (rx_i, ry_i), 0, 0, 360, ink_col, 1)
                cv2.ellipse(bare, (x, icy), (rx_i, ry_i), 0, 0, 360, ink_col, 1)
                cv2.ellipse(ink, (x, icy), (max(1, rx_i - 1), 1), 0, 0, 360, 0, -1)
                cv2.ellipse(bare, (x, icy), (max(1, rx_i - 1), 1), 0, 0, 360, 0, -1)
                cv2.ellipse(holes, (x, icy), (max(1, rx_i - 1), 1), 0, 0, 360, 255, -1)
                pts_out.append((float(x), float(icy), 2))

        stem_up = True if style == 'kazan_ison_drone' else ((min(steps) <= 0) if rng.random() < 0.7 else (rng.random() < 0.5))
        stem_len = int(round(rng.uniform(0.95, 3.2) * sp))
        float_gap = rng.randint(2, 5) if style in ('karam_mensural', 'photocopy_hollow_q') else (rng.randint(1, 3) if rng.random() < 0.35 else 0)
        s_x = x + 3 if stem_up else x - 3

        for st_p in steps:
            if st_p >= 6:
                for lp_p in range(6, st_p + 1, 2):
                    ly_p = int(round(mid_y - lp_p * 4.0))
                    if 2 <= ly_p < h - 2:
                        cv2.line(ink, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)
                        cv2.line(bare, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)
            elif st_p <= -6:
                for lp_p in range(-6, st_p - 1, -2):
                    ly_p = int(round(mid_y - lp_p * 4.0))
                    if 2 <= ly_p < h - 2:
                        cv2.line(ink, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)
                        cv2.line(bare, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)

        for idx_v, st_p in enumerate(steps):
            cx_p = x
            if idx_v == 1 and abs(steps[0] - steps[1]) == 1:
                cx_p = x + (6 if stem_up else -6)
            cy_p = int(round(mid_y - st_p * 4.0))
            if not (6 <= cy_p <= h - 6):
                continue
            if kind == 0:
                if style == 'photocopy_hollow_q':
                    rx = rng.randint(2, 3)
                    ry = rng.randint(2, 3)
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), 0, 0, 360, ink_col, -1)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), 0, 0, 360, ink_col, -1)
                    if rng.random() < 0.70:
                        cv2.circle(ink, (cx_p, cy_p), 1, 0, -1)
                        cv2.circle(bare, (cx_p, cy_p), 1, 0, -1)
                        cv2.circle(holes, (cx_p, cy_p), 1, 255, -1)
                elif style == 'flat_dash':
                    rx = rng.randint(4, 6)
                    ry = 1
                    ang = rng.randint(-8, 8)
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, -1)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, -1)
                elif style in ('slash', 'thick_slash', 'high_tenor') or (style == 'kazan_zigzag' and rng.random() < 0.7):
                    rx = rng.randint(3, 5)
                    ry = rng.randint(1, 2)
                    ang = rng.randint(-38, -14)
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, -1)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, -1)
                else:
                    rx = rng.randint(2, 4) if style in ('small_hollow', 'karam_mensural') else rng.randint(3, 5)
                    ry = rng.randint(2, 3) if style in ('small_hollow', 'karam_mensural') else rng.randint(2, 4)
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), rng.randint(-28, -10), 0, 360, ink_col, -1)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), rng.randint(-28, -10), 0, 360, ink_col, -1)
            elif kind == 1:
                rx = rng.randint(3, 5) if style == 'photocopy_hollow_q' else (rng.randint(2, 4) if style in ('small_hollow', 'karam_mensural') else rng.randint(3, 5))
                ry = rng.randint(2, 3) if style in ('small_hollow', 'karam_mensural') else rng.randint(2, 4)
                th_h = 1 if style == 'karam_mensural' else rng.choice([1, 1, 2])
                ang = rng.randint(-30, -5)
                broken = (style in ('karam_mensural', 'small_hollow') and rng.random() < 0.45)
                if broken:
                    a0 = rng.randint(0, 360)
                    a1 = a0 + rng.randint(235, 320)
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), ang, a0, a1, ink_col, th_h)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), ang, a0, a1, ink_col, th_h)
                else:
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, th_h)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, th_h)
                    cv2.ellipse(ink, (cx_p, cy_p), (max(1, rx - th_h), max(1, ry - th_h)), ang, 0, 360, 0, -1)
                    cv2.ellipse(bare, (cx_p, cy_p), (max(1, rx - th_h), max(1, ry - th_h)), ang, 0, 360, 0, -1)
                    cv2.ellipse(holes, (cx_p, cy_p), (max(1, rx - th_h), max(1, ry - th_h)), ang, 0, 360, 255, -1)
            else:
                if style == 'chant_breve' and rng.random() < 0.70:
                    rx, ry = rng.randint(4, 6), rng.randint(2, 3)
                    cv2.rectangle(ink, (cx_p - rx, cy_p - ry), (cx_p + rx, cy_p + ry), ink_col, 1)
                    cv2.rectangle(bare, (cx_p - rx, cy_p - ry), (cx_p + rx, cy_p + ry), ink_col, 1)
                    cv2.rectangle(ink, (cx_p - rx + 1, cy_p - ry + 1), (cx_p + rx - 1, cy_p + ry - 1), 0, -1)
                    cv2.rectangle(bare, (cx_p - rx + 1, cy_p - ry + 1), (cx_p + rx - 1, cy_p + ry - 1), 0, -1)
                    cv2.rectangle(holes, (cx_p - rx + 1, cy_p - ry + 1), (cx_p + rx - 1, cy_p + ry - 1), 255, -1)
                    if rng.random() < 0.55:
                        cv2.line(ink, (cx_p - rx - 2, cy_p - ry - 2), (cx_p - rx - 2, cy_p + ry + 2), ink_col, 1)
                        cv2.line(ink, (cx_p + rx + 2, cy_p - ry - 2), (cx_p + rx + 2, cy_p + ry + 2), ink_col, 1)
                        cv2.line(bare, (cx_p - rx - 2, cy_p - ry - 2), (cx_p - rx - 2, cy_p + ry + 2), ink_col, 1)
                        cv2.line(bare, (cx_p + rx + 2, cy_p - ry - 2), (cx_p + rx + 2, cy_p + ry + 2), ink_col, 1)
                else:
                    rx = rng.randint(3, 5) if style == 'karam_mensural' else rng.randint(4, 6)
                    ry = rng.randint(2, 4)
                    th_w = 1 if style == 'karam_mensural' else 2
                    broken_w = (style == 'karam_mensural' and rng.random() < 0.35)
                    if broken_w:
                        a0 = rng.randint(0, 360)
                        a1 = a0 + rng.randint(250, 325)
                        cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), 0, a0, a1, ink_col, th_w)
                        cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), 0, a0, a1, ink_col, th_w)
                    else:
                        cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), 0, 0, 360, ink_col, th_w)
                        cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), 0, 0, 360, ink_col, th_w)
                        cv2.ellipse(ink, (cx_p, cy_p), (max(1, rx - th_w), max(1, ry - th_w)), 0, 0, 360, 0, -1)
                        cv2.ellipse(bare, (cx_p, cy_p), (max(1, rx - th_w), max(1, ry - th_w)), 0, 0, 360, 0, -1)
                        cv2.ellipse(holes, (cx_p, cy_p), (max(1, rx - th_w), max(1, ry - th_w)), 0, 0, 360, 255, -1)
            pts_out.append((float(cx_p), float(cy_p), kind))

        if kind in (0, 1):
            cy_top = int(round(mid_y - max(steps) * 4.0))
            cy_bot = int(round(mid_y - min(steps) * 4.0))
            if (style in ('karam_mensural', 'high_tenor')) and len(steps) == 2:
                cv2.line(ink, (x + 2, max(2, cy_top - stem_len)), (x + 2, max(3, cy_top - float_gap)), ink_col, 1)
                cv2.line(bare, (x + 2, max(2, cy_top - stem_len)), (x + 2, max(3, cy_top - float_gap)), ink_col, 1)
                cv2.line(ink, (x - 2, min(h - 4, cy_bot + float_gap)), (x - 2, min(h - 3, cy_bot + stem_len)), ink_col, 1)
                cv2.line(bare, (x - 2, min(h - 4, cy_bot + float_gap)), (x - 2, min(h - 3, cy_bot + stem_len)), ink_col, 1)
                prev_beam_top = None
            else:
                if stem_up:
                    sy0 = max(2, cy_top - stem_len)
                    sy1 = max(sy0 + 2, cy_bot - float_gap)
                else:
                    sy0 = min(h - 5, cy_top + float_gap)
                    sy1 = min(h - 3, cy_bot + stem_len)
                cv2.line(ink, (s_x, sy0), (s_x, sy1), ink_col, 1)
                cv2.line(bare, (s_x, sy0), (s_x, sy1), ink_col, 1)
                tip_y = sy0 if stem_up else sy1
                if kind == 0 and prev_beam_top is not None and abs(s_x - prev_beam_top[0]) <= 26 and prev_beam_top[2] == stem_up:
                    cv2.line(ink, (prev_beam_top[0], prev_beam_top[1]), (s_x, tip_y), ink_col, 2)
                    cv2.line(bare, (prev_beam_top[0], prev_beam_top[1]), (s_x, tip_y), ink_col, 2)
                    prev_beam_top = (s_x, tip_y, stem_up) if rng.random() < 0.45 else None
                elif kind == 0 and rng.random() < 0.35:
                    prev_beam_top = (s_x, tip_y, stem_up)
                else:
                    if kind == 0 and rng.random() < 0.25:
                        fy = tip_y + (5 if stem_up else -5)
                        cv2.line(ink, (s_x, tip_y), (s_x + 5, fy), ink_col, 1)
                        cv2.line(bare, (s_x, tip_y), (s_x + 5, fy), ink_col, 1)
                    prev_beam_top = None
        else:
            prev_beam_top = None
        x += rng.randint(15, 28)

    if rng.random() < 0.45:
        ink = cv2.GaussianBlur(ink, (3, 3), rng.uniform(0.3, 0.8))
    if rng.random() < 0.35:
        noise = np.random.normal(0, rng.uniform(4, 14), ink.shape)
        ink = np.clip(ink.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    strip = np.stack([ink, smap, bare, holes], axis=0)
    pts_arr = np.array(pts_out, dtype=np.float32) if pts_out else np.zeros((0, 3), dtype=np.float32)
    hm, _ = render_heatmap(pts_arr, w_crop // 2)
    mask = np.ones((NUM_CH, STRIP_H // 2, w_crop // 2), dtype=np.float32)
    return strip, hm, mask


def centernet_focal_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos_inds = target.ge(0.99).float()
    neg_inds = target.lt(0.99).float()
    neg_weights = torch.pow(1.0 - target, 4.0)
    pos_loss = -torch.log(prob) * torch.pow(1.0 - prob, 2.0) * pos_inds
    neg_loss = -torch.log(1.0 - prob) * torch.pow(prob, 2.0) * neg_weights * neg_inds * mask
    num_pos = pos_inds.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/handdet_v4_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/handdet_v4.npz')
    ap.add_argument('--ckpt', default='/tmp/scorereader_v6/handdet_v4_ckpt.pt')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epochs', type=int, default=28)
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop-w', type=int, default=384)
    ap.add_argument('--lr', type=float, default=1.4e-3)
    ap.add_argument('--threads', type=int, default=14)
    ap.add_argument('--synth-prob', type=float, default=0.35)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    rng = random.Random(2028)
    np.random.seed(2028)
    torch.manual_seed(2028)

    d = np.load(args.data, allow_pickle=True)
    flat = d['flat']
    widths = d['widths']
    pts_flat = d['pts_flat']
    pts_cnts = d['pts_cnts']
    trust_bg = d['trust_bg']  # (N, 3) uint8
    split_id = d['split_id']
    is_hard = d['is_hard'] if 'is_hard' in d else np.zeros(len(widths), dtype=np.uint8)

    strips = []
    wp = pp = 0
    for i in range(len(widths)):
        w = int(widths[i])
        pc = int(pts_cnts[i])
        st = flat[:, :, wp:wp + w]
        pt = pts_flat[pp:pp + pc]
        wp += w
        pp += pc
        tb = trust_bg[i] if trust_bg.ndim == 2 else np.array([int(trust_bg[i])] * 3, dtype=np.uint8)
        strips.append((st, pt, tb, int(split_id[i]), int(is_hard[i])))

    hand_st = [s for s in strips if s[3] == 1]
    hand_hard = [s for s in hand_st if s[4] == 1]
    clean_st = [s for s in strips if s[3] == 0]
    thick_st = [s for s in strips if s[3] == 2]
    print(f'Loaded {len(strips)} 4x{STRIP_H} strips (clean={len(clean_st)}, hand={len(hand_st)} [hard={len(hand_hard)}], thick={len(thick_st)})', flush=True)
    print(f'  Per-group trust_bg: head={sum(int(s[2][0]) for s in strips)}, rest={sum(int(s[2][1]) for s in strips)}, acc={sum(int(s[2][2]) for s in strips)}', flush=True)

    val_synth = [make_synth_hand_strip(random.Random(7000 + i), args.crop_w) for i in range(44)]
    val_real = []
    trusted_hand = [s for s in hand_st if int(s[2][0]) == 1]
    for pool in (clean_st[::max(1, len(clean_st) // 36)][:36],
                 trusted_hand[::max(1, len(trusted_hand) // 36)][:36]):
        for st, pt, tb, _, _ in pool:
            w = st.shape[2]
            cw = args.crop_w
            crop = np.zeros((4, STRIP_H, cw), dtype=np.uint8)
            use_w = min(w, cw)
            crop[:, :, :use_w] = st[:, :, :use_w]
            sub_pt = pt[pt[:, 0] < use_w - 2] if len(pt) else pt
            hm, _ = render_heatmap(sub_pt, cw // 2)
            val_real.append((crop, hm, sub_pt))

    model = HandDetV4Torch()
    print(f'HandDetV4Torch params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | H={STRIP_H} | ch={NUM_CH} | threads={args.threads}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * args.steps, pct_start=0.10)

    def sample_real_crop(st, pt, tb_vec):
        w = st.shape[2]
        cw = args.crop_w
        if w > cw:
            x0 = rng.randint(0, w - cw)
            crop = st[:, :, x0:x0 + cw].copy()
            sub_pt = pt[(pt[:, 0] >= x0 + 2) & (pt[:, 0] < x0 + cw - 2)].copy()
            sub_pt[:, 0] -= x0
        else:
            crop = np.zeros((4, STRIP_H, cw), dtype=np.uint8)
            crop[:, :, :w] = st
            sub_pt = pt.copy()
        alpha = rng.uniform(0.75, 1.25)
        crop[0] = np.clip(crop[0].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        hm, pos_vic_g = render_heatmap(sub_pt, cw // 2)
        mask = np.empty((NUM_CH, STRIP_H // 2, cw // 2), dtype=np.float32)
        ones = np.ones((STRIP_H // 2, cw // 2), dtype=np.float32)
        mask[0:3] = ones if int(tb_vec[0]) else pos_vic_g[0]
        mask[3:6] = ones if int(tb_vec[1]) else pos_vic_g[1]
        mask[6:9] = ones if int(tb_vec[2]) else pos_vic_g[2]
        return crop, hm, mask

    best_f1 = -1.0
    start_ep = 1
    ckpt_path = Path(args.ckpt) if args.ckpt else None
    if args.resume and ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        best_f1 = float(ck.get('best_f1', -1.0))
        start_ep = int(ck.get('epoch', 0)) + 1
        print(f'Resumed HandDetNet v4 from epoch {start_ep - 1} (best_f1={best_f1:.2f}%)', flush=True)
    t0 = time.time()
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(args.steps):
            xs, hms, msks = [], [], []
            for _ in range(args.batch):
                if rng.random() < args.synth_prob:
                    c, hm, m = make_synth_hand_strip(rng, args.crop_w)
                else:
                    r_p = rng.random()
                    if hand_hard and r_p < 0.38:
                        st, pt, tb, _, _ = rng.choice(hand_hard)
                    elif hand_st and r_p < 0.72:
                        st, pt, tb, _, _ = rng.choice(hand_st)
                    elif clean_st and r_p < 0.92:
                        st, pt, tb, _, _ = rng.choice(clean_st)
                    else:
                        st, pt, tb, _, _ = rng.choice(thick_st or strips)
                    c, hm, m = sample_real_crop(st, pt, tb)
                xs.append(c)
                hms.append(hm)
                msks.append(m)
            xb = torch.from_numpy(np.stack(xs, axis=0).astype(np.float32) * (1.0 / 255.0))
            yb = torch.from_numpy(np.stack(hms, axis=0))
            mb = torch.from_numpy(np.stack(msks, axis=0))
            logits = model(xb)
            loss = centernet_focal_loss(logits, yb, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        if ep % 2 == 0 or ep == args.epochs:
            model.eval()
            def eval_f1_set(items, is_synth=False):
                tp = fp = fn = 0
                with torch.no_grad():
                    for i in range(0, len(items), 16):
                        chunk = items[i:i + 16]
                        xb = torch.from_numpy(np.stack([it[0] for it in chunk], axis=0).astype(np.float32) * (1.0 / 255.0))
                        probs = torch.sigmoid(model(xb)).numpy()
                        for bi, it in enumerate(chunk):
                            hm_p = probs[bi]
                            meta = {'staff_idx': 0, 'x_orig': 0.0, 'y_orig': 0.0, 'scale': 1.0, 'raw_w': args.crop_w}
                            dets = HD.decode_peaks(hm_p, meta, thresholds=(0.45,) * NUM_CH)
                            if is_synth:
                                gt_hm = it[1]
                                gt_dets = HD.decode_peaks(gt_hm, meta, thresholds=(0.95,) * NUM_CH)
                                gts = [(g['cx'], g['cy'], g['ch']) for g in gt_dets]
                            else:
                                gts = [(float(r[0]), float(r[1]), int(r[2])) for r in it[2]]
                            used = set()
                            for dt in dets:
                                hit = None
                                best_d = 5.0
                                for gi, (gx, gy, gch) in enumerate(gts):
                                    if gi in used or gch != dt['ch']:
                                        continue
                                    dist = math.hypot(dt['cx'] - gx, dt['cy'] - gy)
                                    if dist < best_d:
                                        best_d = dist
                                        hit = gi
                                if hit is not None:
                                    used.add(hit)
                                    tp += 1
                                else:
                                    fp += 1
                            fn += len(gts) - len(used)
                p = tp / max(1, tp + fp)
                r = tp / max(1, tp + fn)
                return (2 * p * r / max(1e-9, p + r)) * 100.0, p * 100.0, r * 100.0

            sf1, sp_, sr_ = eval_f1_set(val_synth, is_synth=True)
            rf1, rp_, rr_ = eval_f1_set(val_real, is_synth=False)
            comb = 0.45 * sf1 + 0.55 * rf1
            dt = time.time() - t0
            print(f'Ep {ep:02d}/{args.epochs} ({dt:4.0f}s) loss={ep_loss/args.steps:.3f} | '
                  f'synth F1={sf1:5.1f}% (P={sp_:4.1f} R={sr_:4.1f}) | '
                  f'real F1={rf1:5.1f}% (P={rp_:4.1f} R={rr_:4.1f})', flush=True)
            if comb > best_f1:
                best_f1 = comb
                export_npz(model, Path(args.out))
        else:
            print(f'Ep {ep:02d}/{args.epochs} ({time.time()-t0:4.0f}s) loss={ep_loss/args.steps:.3f}', flush=True)
        if ckpt_path is not None:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'epoch': ep, 'best_f1': best_f1}, ckpt_path)
    print(f'Done HandDetNet v4 in {time.time() - t0:.1f}s. Best combined F1={best_f1:.2f}%')
    return 0


if __name__ == '__main__':
    sys.exit(main())
