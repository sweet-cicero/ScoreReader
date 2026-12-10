#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's pure-NumPy ResNet-FPN dense staff-strip detector (HandDetNet).

Trains on:
  1. Real *_dev normalized staff strips (/tmp/scorereader_v6/handdet_dev.npz — clean_dev, hand_dev,
     thick_dev ONLY, strictly ZERO holdout!) with masked CenterNet focal loss so missed handwritten
     notes on low-recall staves NEVER poison background negatives.
  2. Rich 100%-exact synthetic handwritten & engraved staff strips covering thin diagonal slashes (/),
     short stems (1.0..1.7*sp), floating stems (1-3px gap), tiny broken hollow ovals, ledger-line (┴)
     Tenor heads, 2nd/3rd-interval chords, whole notes, Kazan zigzag quarter rests, eighth rests, and
     half/whole block rests.

Folds all Conv+BN into float16 scorereader/handdet.npz and verifies exact pure-NumPy parity.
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


class HandDetTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(3, 24, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(24)
        self.e1 = ResBlock(24, 48)
        self.e2 = ResBlock(48, 96)
        self.e3 = ResBlock(96, 144)
        self.e4 = ResBlock(144, 144)

        self.lat3_c = nn.Conv2d(144, 96, 1, bias=False)
        self.lat3_b = nn.BatchNorm2d(96)
        self.lat2_c = nn.Conv2d(96, 96, 1, bias=False)
        self.lat2_b = nn.BatchNorm2d(96)
        self.fpn2_c = nn.Conv2d(96, 64, 3, padding=1, bias=False)
        self.fpn2_b = nn.BatchNorm2d(64)
        self.lat1_c = nn.Conv2d(48, 64, 1, bias=False)
        self.lat1_b = nn.BatchNorm2d(64)
        self.fpn1_c = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.fpn1_b = nn.BatchNorm2d(64)
        self.head = nn.Conv2d(64, HD.NUM_CH, 1)
        # Initialize head bias to -2.5 for clean focal-loss startup (~7% initial prob)
        nn.init.constant_(self.head.bias, -2.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        e1 = self.e1(F.max_pool2d(x, 2))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e4(self.e3(F.max_pool2d(e2, 2)))
        p3 = self.lat3_b(self.lat3_c(e3))
        p2 = self.lat2_b(self.lat2_c(e2)) + F.interpolate(p3, scale_factor=2, mode='nearest')
        p2 = F.relu(self.fpn2_b(self.fpn2_c(p2)), inplace=True)
        p1 = self.lat1_b(self.lat1_c(e1)) + F.interpolate(p2, scale_factor=2, mode='nearest')
        p1 = F.relu(self.fpn1_b(self.fpn1_c(p1)), inplace=True)
        return self.head(p1)  # (B, 6, 48, W/2) logits


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + float(bn.eps))
    b_c = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros_like(mean)
    return (w * scale.reshape(-1, 1, 1, 1)).astype(np.float16), ((b_c - mean) * scale + beta).astype(np.float16)


def export_npz(model: HandDetTorch, out_path: Path) -> None:
    model.eval()
    d: dict[str, np.ndarray] = {}
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    for name, blk in (('e1', model.e1), ('e2', model.e2), ('e3', model.e3), ('e4', model.e4)):
        d[f'{name}_c1_w'], d[f'{name}_c1_b'] = fold_conv_bn(blk.c1, blk.b1)
        d[f'{name}_c2_w'], d[f'{name}_c2_b'] = fold_conv_bn(blk.c2, blk.b2)
        if blk.has_sk:
            d[f'{name}_sk_w'], d[f'{name}_sk_b'] = fold_conv_bn(blk.sk, blk.bsk)
    for name in ('lat3', 'lat2', 'fpn2', 'lat1', 'fpn1'):
        d[f'{name}_w'], d[f'{name}_b'] = fold_conv_bn(getattr(model, f'{name}_c'), getattr(model, f'{name}_b'))
    d['head_w'] = model.head.weight.detach().cpu().numpy().astype(np.float16)
    d['head_b'] = model.head.bias.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_path, **d)

    dummy = np.random.RandomState(13).randint(0, 256, size=(3, HD.STRIP_H, 256), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_hm = HD.forward_heatmaps(dummy, w_np)
    with torch.no_grad():
        th_hm = torch.sigmoid(model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0))[None]))[0].numpy()
    diff = float(np.max(np.abs(np_hm - th_hm)))
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={diff:.5f}', flush=True)
    assert diff < 0.015, f'NumPy parity failed: {diff}'


def render_heatmap(pts: np.ndarray, w_out: int, sigma: float = 1.15) -> tuple[np.ndarray, np.ndarray]:
    """Renders (6, 48, w_out) Gaussian target heatmap and (48, w_out) positive-vicinity mask."""
    h_out = HD.STRIP_H // 2
    hm = np.zeros((HD.NUM_CH, h_out, w_out), dtype=np.float32)
    pos_vic = np.zeros((h_out, w_out), dtype=np.float32)
    rad = int(math.ceil(3.0 * sigma))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    g2d = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma)).astype(np.float32)
    for row in pts:
        xs, ys, ch = float(row[0]), float(row[1]), int(row[2])
        if not (0 <= ch < HD.NUM_CH):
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
        pos_vic[max(0, cy - 3):min(h_out, cy + 4), max(0, cx - 3):min(w_out, cx + 4)] = 1.0
    return hm, pos_vic


def make_synth_hand_strip(rng: random.Random, w_crop: int = 384) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates a 100%-exact synthetic handwritten staff strip (3, 96, w_crop) covering ALL hard
    handwritten styles: thin slashes (/), short/floating stems, tiny hollow ovals, ledger-line Tenor (┴),
    2-note chords, whole notes, and Kazan zigzag / eighth / block rests."""
    h = HD.STRIP_H
    sp = 8.0
    lines_y = [32, 40, 48, 56, 64]
    ink = np.zeros((h, w_crop), dtype=np.uint8)
    bare = np.zeros((h, w_crop), dtype=np.uint8)
    smap = np.zeros((h, w_crop), dtype=np.uint8)

    style = rng.choice(['slash', 'small_hollow', 'standard_hand', 'kazan_zigzag'])
    ink_col = rng.randint(185, 255)
    line_col = rng.randint(155, 245)
    line_th = rng.choice([1, 1, 1, 2])

    # 1. Draw 5 hand-drawn staff lines (slight gentle wobble)
    ph = rng.uniform(0, 6.28)
    amp = rng.uniform(0.0, 0.7)
    for ly in lines_y:
        smap[ly, :] = 255
        pts_l = [[x, int(round(ly + amp * math.sin(x * 0.02 + ph)))] for x in range(0, w_crop, 16)]
        pts_l.append([w_crop - 1, int(round(ly + amp * math.sin(w_crop * 0.02 + ph)))])
        cv2.polylines(ink, [np.array(pts_l, np.int32)], False, line_col, line_th)

    # 2. Barlines + occasional lyrics/slur distractors
    bx = rng.randint(45, 95)
    bar_xs = []
    while bx < w_crop - 25:
        cv2.line(ink, (bx, lines_y[0]), (bx, lines_y[4]), line_col, rng.choice([1, 2]))
        cv2.line(bare, (bx, lines_y[0]), (bx, lines_y[4]), line_col, rng.choice([1, 2]))
        bar_xs.append(bx)
        bx += rng.randint(70, 130)

    # Distractor lyric marks at very bottom (y=78..93) or dynamics at top (y=3..14)
    if rng.random() < 0.75:
        for _ in range(rng.randint(6, 18)):
            lx = rng.randint(10, w_crop - 15)
            ly = rng.randint(80, 91) if rng.random() < 0.75 else rng.randint(4, 13)
            cv2.ellipse(ink, (lx, ly), (rng.randint(2, 5), rng.randint(2, 4)), 0, 0, 360, rng.randint(130, 230), 1)
            cv2.ellipse(bare, (lx, ly), (rng.randint(2, 5), rng.randint(2, 4)), 0, 0, 360, rng.randint(130, 230), 1)

    pts_out: list[tuple[float, float, int]] = []
    x = rng.randint(16, 28)
    prev_beam_top = None
    while x < w_crop - 18:
        if any(abs(x - b) < 9 for b in bar_xs):
            x += 12
            prev_beam_top = None
            continue
        r_ev = rng.random()
        if r_ev < 0.16 or (style == 'kazan_zigzag' and r_ev < 0.28):
            # Rest! (quarter zigzag, eighth, or block)
            r_kind = rng.choice([3, 3, 3, 4, 5])
            if r_kind == 3:
                # Kazan zigzag quarter rest or standard squiggle
                ry = 48 + rng.randint(-3, 3)
                rh = rng.randint(14, 28)
                rw = rng.randint(5, 11)
                y0 = ry - rh // 2
                zig = np.array([
                    [x - rw // 2, y0],
                    [x + rw // 2, y0 + int(0.32 * rh)],
                    [x - rw // 2, y0 + int(0.68 * rh)],
                    [x + rw // 2, y0 + rh],
                ], np.int32)
                th_r = rng.choice([1, 2])
                cv2.polylines(ink, [zig], False, ink_col, th_r)
                cv2.polylines(bare, [zig], False, ink_col, th_r)
                pts_out.append((float(x), float(ry), 3))
            elif r_kind == 4:
                ry = 46 + rng.randint(-3, 3)
                cv2.circle(ink, (x - 2, ry - 3), 2, ink_col, -1)
                cv2.circle(bare, (x - 2, ry - 3), 2, ink_col, -1)
                cv2.line(ink, (x + 2, ry - 4), (x - 2, ry + 7), ink_col, 1)
                cv2.line(bare, (x + 2, ry - 4), (x - 2, ry + 7), ink_col, 1)
                pts_out.append((float(x), float(ry), 4))
            else:
                # Half or whole block rest
                is_whole = rng.random() < 0.5
                ry = 42 if is_whole else 46
                cv2.rectangle(ink, (x - 5, ry - 2), (x + 5, ry + 2), ink_col, -1)
                cv2.rectangle(bare, (x - 5, ry - 2), (x + 5, ry + 2), ink_col, -1)
                pts_out.append((float(x), float(ry), 5))
            prev_beam_top = None
            x += rng.randint(18, 30)
            continue

        # Note (single or 2-note chord!)
        step = rng.randint(-6, 7)  # covers 2.5 ledger lines above & below!
        cy = 48.0 - step * 4.0
        n_voices = 2 if rng.random() < 0.35 else 1
        steps = [step]
        if n_voices == 2:
            d_v = rng.choice([1, 2, 3, 4])
            s2 = step - d_v if step > -2 else step + d_v
            if -6 <= s2 <= 7:
                steps.append(s2)

        kind = rng.choices([0, 1, 2], weights=[0.55, 0.35, 0.10] if style != 'small_hollow' else [0.35, 0.55, 0.10])[0]
        stem_up = (min(steps) <= 0) if rng.random() < 0.7 else (rng.random() < 0.5)
        stem_len = int(round(rng.uniform(1.05, 3.2) * sp))
        float_gap = rng.randint(1, 3) if rng.random() < 0.32 else 0
        s_x = x + 3 if stem_up else x - 3

        # Draw ledger lines for outer pitches
        for st_p in steps:
            cy_p = int(round(48.0 - st_p * 4.0))
            if st_p >= 6:
                for lp_p in range(6, st_p + 1, 2):
                    ly_p = int(round(48.0 - lp_p * 4.0))
                    cv2.line(ink, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)
                    cv2.line(bare, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)
            elif st_p <= -6:
                for lp_p in range(-6, st_p - 1, -2):
                    ly_p = int(round(48.0 - lp_p * 4.0))
                    cv2.line(ink, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)
                    cv2.line(bare, (x - 8, ly_p), (x + 8, ly_p), line_col, 1)

        # Draw noteheads
        for idx_v, st_p in enumerate(steps):
            cx_p = x
            # 2nd-interval chord offsets one head horizontally
            if idx_v == 1 and abs(steps[0] - steps[1]) == 1:
                cx_p = x + (6 if stem_up else -6)
            cy_p = int(round(48.0 - st_p * 4.0))
            if kind == 0:
                if style == 'slash' or (style == 'kazan_zigzag' and rng.random() < 0.7):
                    # Thin diagonal slash '/' notehead (Bortniansky / Kazan / Karam style!)
                    rx = rng.randint(3, 5)
                    ry = rng.randint(1, 2)
                    ang = rng.randint(-38, -16)
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, -1)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, -1)
                else:
                    rx = rng.randint(3, 5) if style != 'small_hollow' else rng.randint(2, 4)
                    ry = rng.randint(2, 4) if style != 'small_hollow' else rng.randint(2, 3)
                    cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), rng.randint(-28, -10), 0, 360, ink_col, -1)
                    cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), rng.randint(-28, -10), 0, 360, ink_col, -1)
            elif kind == 1:
                rx = rng.randint(3, 5) if style != 'small_hollow' else rng.randint(2, 4)
                ry = rng.randint(2, 4) if style != 'small_hollow' else rng.randint(2, 3)
                th_h = rng.choice([1, 1, 2])
                ang = rng.randint(-30, -5)
                cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, th_h)
                cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), ang, 0, 360, ink_col, th_h)
                # Ensure clear hollow interior
                cv2.ellipse(ink, (cx_p, cy_p), (max(1, rx - th_h), max(1, ry - th_h)), ang, 0, 360, 0, -1)
                cv2.ellipse(bare, (cx_p, cy_p), (max(1, rx - th_h), max(1, ry - th_h)), ang, 0, 360, 0, -1)
            else:
                rx = rng.randint(4, 6)
                ry = rng.randint(3, 4)
                cv2.ellipse(ink, (cx_p, cy_p), (rx, ry), 0, 0, 360, ink_col, 2)
                cv2.ellipse(bare, (cx_p, cy_p), (rx, ry), 0, 0, 360, ink_col, 2)
                cv2.ellipse(ink, (cx_p, cy_p), (max(1, rx - 2), max(1, ry - 2)), 0, 0, 360, 0, -1)
                cv2.ellipse(bare, (cx_p, cy_p), (max(1, rx - 2), max(1, ry - 2)), 0, 0, 360, 0, -1)
            pts_out.append((float(cx_p), float(cy_p), kind))

        # Draw stem (for filled / hollow_half) + optional beam or flag
        if kind in (0, 1):
            cy_top = int(round(48.0 - max(steps) * 4.0))
            cy_bot = int(round(48.0 - min(steps) * 4.0))
            if stem_up:
                sy0 = max(2, cy_top - stem_len)
                sy1 = cy_bot - float_gap
            else:
                sy0 = cy_top + float_gap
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
                    # Single handwritten flag
                    fy = tip_y + (5 if stem_up else -5)
                    cv2.line(ink, (s_x, tip_y), (s_x + 5, fy), ink_col, 1)
                    cv2.line(bare, (s_x, tip_y), (s_x + 5, fy), ink_col, 1)
                prev_beam_top = None
        else:
            prev_beam_top = None
        x += rng.randint(15, 28)

    # Photocopy blur / noise / contrast
    if rng.random() < 0.45:
        ink = cv2.GaussianBlur(ink, (3, 3), rng.uniform(0.3, 0.8))
    if rng.random() < 0.35:
        noise = np.random.normal(0, rng.uniform(4, 14), ink.shape)
        ink = np.clip(ink.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    strip = np.stack([ink, smap, bare], axis=0)
    pts_arr = np.array(pts_out, dtype=np.float32) if pts_out else np.zeros((0, 3), dtype=np.float32)
    hm, _ = render_heatmap(pts_arr, w_crop // 2)
    mask = np.ones((HD.STRIP_H // 2, w_crop // 2), dtype=np.float32)
    return strip, hm, mask


def centernet_focal_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """CenterNet modified penalty-reduced focal loss with spatial mask (B, 1, H/2, W/2)."""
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
    ap.add_argument('--data', default='/tmp/scorereader_v6/handdet_dev.npz')
    ap.add_argument('--out', default=str(ROOT / 'scorereader/handdet.npz'))
    ap.add_argument('--epochs', type=int, default=26)
    ap.add_argument('--steps', type=int, default=140)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop-w', type=int, default=384)
    ap.add_argument('--lr', type=float, default=1.8e-3)
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--synth-prob', type=float, default=0.38)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = random.Random(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    d = np.load(args.data, allow_pickle=True)
    flat = d['flat']
    widths = d['widths']
    pts_flat = d['pts_flat']
    pts_cnts = d['pts_cnts']
    trust_bg = d['trust_bg']
    split_id = d['split_id']

    strips = []
    wp = pp = 0
    for i in range(len(widths)):
        w = int(widths[i])
        pc = int(pts_cnts[i])
        st = flat[:, :, wp:wp + w]
        pt = pts_flat[pp:pp + pc]
        wp += w
        pp += pc
        strips.append((st, pt, bool(trust_bg[i]), int(split_id[i])))
    hand_st = [s for s in strips if s[3] == 1]
    clean_st = [s for s in strips if s[3] == 0]
    thick_st = [s for s in strips if s[3] == 2]
    print(f'Loaded {len(strips)} strips (clean={len(clean_st)}, hand={len(hand_st)}, thick={len(thick_st)}, trust_bg={sum(s[2] for s in strips)})', flush=True)

    # Fixed validation set: 40 synthetic handwritten strips + 40 clean_dev strips + 40 trusted hand_dev strips
    val_synth = [make_synth_hand_strip(random.Random(5000 + i), args.crop_w) for i in range(40)]
    val_real = []
    for pool in (clean_st[::max(1, len(clean_st) // 40)][:40],
                 [s for s in hand_st if s[2]][::max(1, sum(s[2] for s in hand_st) // 40)][:40]):
        for st, pt, tb, _ in pool:
            w = st.shape[2]
            cw = args.crop_w
            crop = np.zeros((3, HD.STRIP_H, cw), dtype=np.uint8)
            use_w = min(w, cw)
            crop[:, :, :use_w] = st[:, :, :use_w]
            sub_pt = pt[pt[:, 0] < use_w - 2] if len(pt) else pt
            hm, _ = render_heatmap(sub_pt, cw // 2)
            val_real.append((crop, hm, sub_pt))

    model = HandDetTorch()
    print(f'HandDetTorch params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * args.steps, pct_start=0.10)

    def sample_real_crop(st, pt, tb):
        w = st.shape[2]
        cw = args.crop_w
        if w > cw:
            x0 = rng.randint(0, w - cw)
            crop = st[:, :, x0:x0 + cw].copy()
            sub_pt = pt[(pt[:, 0] >= x0 + 2) & (pt[:, 0] < x0 + cw - 2)].copy()
            sub_pt[:, 0] -= x0
        else:
            crop = np.zeros((3, HD.STRIP_H, cw), dtype=np.uint8)
            crop[:, :, :w] = st
            sub_pt = pt.copy()
        # Mild contrast/blur augmentation on Ch 0
        alpha = rng.uniform(0.75, 1.25)
        crop[0] = np.clip(crop[0].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        hm, pos_vic = render_heatmap(sub_pt, cw // 2)
        mask = np.ones((HD.STRIP_H // 2, cw // 2), dtype=np.float32) if tb else pos_vic
        return crop, hm, mask

    best_f1 = -1.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(args.steps):
            xs, hms, msks = [], [], []
            for _ in range(args.batch):
                if rng.random() < args.synth_prob:
                    c, hm, m = make_synth_hand_strip(rng, args.crop_w)
                else:
                    r_p = rng.random()
                    pool = hand_st if (hand_st and r_p < 0.62) else (clean_st if (clean_st and r_p < 0.90) else (thick_st or strips))
                    st, pt, tb, _ = rng.choice(pool)
                    c, hm, m = sample_real_crop(st, pt, tb)
                xs.append(c)
                hms.append(hm)
                msks.append(m)
            xb = torch.from_numpy(np.stack(xs, axis=0).astype(np.float32) * (1.0 / 255.0))
            yb = torch.from_numpy(np.stack(hms, axis=0))
            mb = torch.from_numpy(np.stack(msks, axis=0))[:, None, :, :]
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
                            dets = HD.decode_peaks(hm_p, meta, thresholds=(0.45,) * 6)
                            if is_synth:
                                gt_hm = it[1]
                                gt_dets = HD.decode_peaks(gt_hm, meta, thresholds=(0.95,) * 6)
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
    print(f'Done in {time.time() - t0:.1f}s. Best combined F1={best_f1:.2f}%')
    return 0


if __name__ == '__main__':
    sys.exit(main())
