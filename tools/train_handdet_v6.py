#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's scaled pure-NumPy 4x112xW 9ch ResNet-FPN (HandDetNet v6, ~14.7M params).

Key upgrades over HandDetNet v5 (8.15M):
  1. Scaled 512-ch deep bottleneck + 256/192/128 FPN (~14.7M params, ~27 MB fp16),
     100% drop-in compatible with scorereader/handdet.py pure-NumPy runtime (ZERO PyTorch at runtime!).
  2. Explicit pixel-level 6x hard-negative masking (`neg_flat`, `neg_cnts`) on EVERY unaligned FP head,
     false rest, and false accidental — EVEN on strips with `tot_miss > 0` where global `trust_bg` is 0!
  3. Hard-negative centered cropping (25% on strips with hard negatives) alongside rare-positive centered
     cropping so expression marks, chord cues, mid-system meters, hole punches, '3' rests, D4 ison notes,
     and faint quarter notes all receive massive focused gradient signal.
  4. Strictly *_dev training data (/tmp/scorereader_v6/handdet_v6_dev.npz — ZERO holdout!).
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
from tools.train_handdet_v4 import (  # noqa: E402
    NUM_CH,
    STRIP_H,
    ResBlock,
    fold_conv_bn,
    make_synth_hand_strip,
    render_heatmap,
)


class HandDetV6Torch(nn.Module):
    def __init__(self, xl: bool = False):
        super().__init__()
        if xl:
            cs, c1, c2, c3, f3, f2, f1 = 40, 96, 240, 640, 320, 224, 160
        else:
            cs, c1, c2, c3, f3, f2, f1 = 40, 80, 192, 512, 256, 192, 128
        self.stem_c = nn.Conv2d(4, cs, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(cs)
        self.e1 = ResBlock(cs, c1)
        self.e2 = ResBlock(c1, c2)
        self.e3 = ResBlock(c2, c3)
        self.e4 = ResBlock(c3, c3)
        self.e5 = ResBlock(c3, c3)

        self.lat3_c = nn.Conv2d(c3, f3, 1, bias=False)
        self.lat3_b = nn.BatchNorm2d(f3)
        self.lat2_c = nn.Conv2d(c2, f3, 1, bias=False)
        self.lat2_b = nn.BatchNorm2d(f3)
        self.fpn2_c = nn.Conv2d(f3, f2, 3, padding=1, bias=False)
        self.fpn2_b = nn.BatchNorm2d(f2)
        self.lat1_c = nn.Conv2d(c1, f2, 1, bias=False)
        self.lat1_b = nn.BatchNorm2d(f2)
        self.fpn1_c = nn.Conv2d(f2, f1, 3, padding=1, bias=False)
        self.fpn1_b = nn.BatchNorm2d(f1)
        self.head = nn.Conv2d(f1, NUM_CH, 1)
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


def export_npz(model: HandDetV6Torch, out_path: Path) -> None:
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

    dummy = np.random.RandomState(29).randint(0, 256, size=(4, STRIP_H, 256), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_hm = HD.forward_heatmaps(dummy, w_np)
    with torch.no_grad():
        th_hm = torch.sigmoid(model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0))[None]))[0].numpy()
    diff = float(np.max(np.abs(np_hm - th_hm)))
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={diff:.5f}', flush=True)
    assert diff < 0.015, f'NumPy parity failed: {diff}'


def weighted_centernet_focal_loss(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, ch_w: torch.Tensor
) -> torch.Tensor:
    prob = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos_inds = target.ge(0.99).float()
    neg_inds = target.lt(0.99).float()
    neg_weights = torch.pow(1.0 - target, 4.0)
    pos_loss = -torch.log(prob) * torch.pow(1.0 - prob, 2.0) * pos_inds * ch_w
    neg_loss = -torch.log(1.0 - prob) * torch.pow(prob, 2.0) * neg_weights * neg_inds * mask * ch_w
    num_pos = (pos_inds * ch_w).sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/handdet_v6_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/handdet_v6.npz')
    ap.add_argument('--ckpt', default='/tmp/scorereader_v6/handdet_v6_ckpt.pt')
    ap.add_argument('--init-pt', default='')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--steps', type=int, default=155)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop-w', type=int, default=384)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--synth-prob', type=float, default=0.22)
    ap.add_argument('--xl', action='store_true', default=False)
    ap.add_argument('--seed', type=int, default=2031)
    ap.add_argument('--untrusted-bg-floor', type=float, default=0.0)
    ap.add_argument('--thick-prob', type=float, default=0.10)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    d = np.load(args.data, allow_pickle=True)
    flat = d['flat']
    widths = d['widths']
    pts_flat = d['pts_flat']
    pts_cnts = d['pts_cnts']
    neg_flat = d['neg_flat'] if 'neg_flat' in d else np.zeros((0, 3), dtype=np.float32)
    neg_cnts = d['neg_cnts'] if 'neg_cnts' in d else np.zeros(len(widths), dtype=np.int32)
    trust_bg = d['trust_bg']
    split_id = d['split_id']
    is_hard = d['is_hard'] if 'is_hard' in d else np.zeros(len(widths), dtype=np.uint8)

    strips = []
    wp = pp = np_i = 0
    for i in range(len(widths)):
        w = int(widths[i])
        pc = int(pts_cnts[i])
        nc = int(neg_cnts[i])
        st = flat[:, :, wp:wp + w]
        pt = pts_flat[pp:pp + pc]
        ng = neg_flat[np_i:np_i + nc]
        wp += w
        pp += pc
        np_i += nc
        tb = trust_bg[i] if trust_bg.ndim == 2 else np.array([int(trust_bg[i])] * 3, dtype=np.uint8)
        has_rare = bool(len(pt) and np.any(pt[:, 2] >= 2))
        has_rest = bool(len(pt) and np.any((pt[:, 2] >= 3) & (pt[:, 2] <= 5)))
        has_neg = bool(len(ng) > 0)
        strips.append((st, pt, ng, tb, int(split_id[i]), int(is_hard[i]), has_rare, has_rest, has_neg))

    hand_st = [s for s in strips if s[4] == 1]
    hand_hard = [s for s in hand_st if s[5] == 1]
    hand_neg = [s for s in hand_st if s[8]]
    hand_rest = [s for s in hand_st if s[7]]
    clean_st = [s for s in strips if s[4] == 0]
    thick_st = [s for s in strips if s[4] == 2]
    print(f'Loaded {len(strips)} 4x{STRIP_H} strips (clean={len(clean_st)}, hand={len(hand_st)} [hard={len(hand_hard)}, with_neg={len(hand_neg)}, with_rest={len(hand_rest)}], thick={len(thick_st)})', flush=True)
    print(f'  Per-group trust_bg: head={sum(int(s[3][0]) for s in strips)}, rest={sum(int(s[3][1]) for s in strips)}, acc={sum(int(s[3][2]) for s in strips)} | total_hard_negs={len(neg_flat)}', flush=True)

    val_synth = [make_synth_hand_strip(random.Random(7500 + i), args.crop_w) for i in range(44)]
    val_real = []
    trusted_hand = [s for s in hand_st if int(s[3][0]) == 1]
    for pool in (clean_st[::max(1, len(clean_st) // 36)][:36],
                 trusted_hand[::max(1, len(trusted_hand) // 44)][:44]):
        for st, pt, ng, tb, _, _, _, _, _ in pool:
            w = st.shape[2]
            cw = args.crop_w
            crop = np.zeros((4, STRIP_H, cw), dtype=np.uint8)
            use_w = min(w, cw)
            crop[:, :, :use_w] = st[:, :, :use_w]
            sub_pt = pt[pt[:, 0] < use_w - 2] if len(pt) else pt
            hm, _ = render_heatmap(sub_pt, cw // 2)
            val_real.append((crop, hm, sub_pt))

    model = HandDetV6Torch(xl=args.xl)
    print(f'HandDetV6Torch params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | H={STRIP_H} | ch={NUM_CH} | bg_floor={args.untrusted_bg_floor} | thick_p={args.thick_prob} | threads={args.threads}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * args.steps, pct_start=0.10)
    ch_w = torch.tensor([1.0, 1.30, 2.2, 3.0, 2.2, 1.8, 2.8, 2.8, 3.0], dtype=torch.float32).view(1, NUM_CH, 1, 1)

    def sample_real_crop(st, pt, ng, tb_vec, center_mode: str = 'rand'):
        w = st.shape[2]
        cw = args.crop_w
        if w > cw:
            x0 = None
            if center_mode == 'neg' and len(ng):
                pick = ng[rng.randrange(len(ng))]
                px = int(round(float(pick[0])))
                x0 = max(0, min(w - cw, px - rng.randint(48, cw - 48)))
            elif center_mode == 'rare' and len(pt):
                rare = pt[pt[:, 2] >= 2]
                if len(rare):
                    pick = rare[rng.randrange(len(rare))]
                    px = int(round(float(pick[0])))
                    x0 = max(0, min(w - cw, px - rng.randint(48, cw - 48)))
            if x0 is None:
                x0 = rng.randint(0, w - cw)
            crop = st[:, :, x0:x0 + cw].copy()
            sub_pt = pt[(pt[:, 0] >= x0 + 2) & (pt[:, 0] < x0 + cw - 2)].copy() if len(pt) else pt
            if len(sub_pt):
                sub_pt[:, 0] -= x0
            sub_ng = ng[(ng[:, 0] >= x0 + 2) & (ng[:, 0] < x0 + cw - 2)].copy() if len(ng) else ng
            if len(sub_ng):
                sub_ng[:, 0] -= x0
        else:
            crop = np.zeros((4, STRIP_H, cw), dtype=np.uint8)
            crop[:, :, :w] = st
            sub_pt = pt.copy()
            sub_ng = ng.copy()
        alpha = rng.uniform(0.65, 1.25) if rng.random() < 0.20 else rng.uniform(0.78, 1.22)
        crop[0] = np.clip(crop[0].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        if rng.random() < 0.10:
            # Realistic grey highlighter smear across a partial measure of the strip.
            hy0 = rng.randint(12, STRIP_H - 36)
            hy1 = min(STRIP_H, hy0 + rng.randint(18, 42))
            hx0 = rng.randint(0, cw // 2)
            hx1 = min(cw, hx0 + rng.randint(cw // 4, cw - hx0))
            shade = rng.randint(36, 98)
            crop[0, hy0:hy1, hx0:hx1] = np.maximum(crop[0, hy0:hy1, hx0:hx1], shade)
        if rng.random() < 0.08:
            # Simulate washed-out photocopy ink erosion (e.g. faded choir photocopies).
            k_er = np.ones((2, 2), np.uint8)
            crop[0] = np.clip(crop[0].astype(np.float32) * rng.uniform(0.55, 0.80), 0, 255).astype(np.uint8)
            crop[2] = cv2.erode(crop[2], k_er, iterations=1)
        hm_h, hm_w = STRIP_H // 2, cw // 2
        hm, pos_vic_g = render_heatmap(sub_pt, hm_w)
        mask = np.empty((NUM_CH, hm_h, hm_w), dtype=np.float32)
        ones = np.ones((hm_h, hm_w), dtype=np.float32)
        bg_fl = float(args.untrusted_bg_floor)
        if bg_fl > 0.0:
            mask[0:3] = ones if int(tb_vec[0]) else np.maximum(pos_vic_g[0], bg_fl)
            mask[3:6] = ones if int(tb_vec[1]) else np.maximum(pos_vic_g[1], bg_fl)
            mask[6:9] = ones if int(tb_vec[2]) else np.maximum(pos_vic_g[2], bg_fl)
        else:
            mask[0:3] = ones if int(tb_vec[0]) else pos_vic_g[0]
            mask[3:6] = ones if int(tb_vec[1]) else pos_vic_g[1]
            mask[6:9] = ones if int(tb_vec[2]) else pos_vic_g[2]
        # Paint explicit 6x hard-negative disks even when global trust_bg is 0!
        if len(sub_ng):
            for nx, ny, grp_f in sub_ng:
                gx = int(round(float(nx) * 0.5))
                gy = int(round(float(ny) * 0.5))
                grp = int(grp_f)
                c0, c1 = (0, 3) if grp == 0 else ((3, 6) if grp == 1 else (6, 9))
                y0, y1 = max(0, gy - 4), min(hm_h, gy + 5)
                x0_m, x1_m = max(0, gx - 4), min(hm_w, gx + 5)
                if y1 > y0 and x1_m > x0_m:
                    sub_hm = hm[c0:c1, y0:y1, x0_m:x1_m]
                    safe_bg = sub_hm < 0.15
                    cur_m = mask[c0:c1, y0:y1, x0_m:x1_m]
                    mask[c0:c1, y0:y1, x0_m:x1_m] = np.where(safe_bg, np.maximum(cur_m, 6.0), cur_m)
        return crop, hm, mask

    best_f1 = -1.0
    start_ep = 1
    ckpt_path = Path(args.ckpt) if args.ckpt else None
    if args.init_pt and Path(args.init_pt).exists() and not args.resume:
        ck0 = torch.load(args.init_pt, map_location='cpu', weights_only=False)
        model.load_state_dict(ck0['model'] if isinstance(ck0, dict) and 'model' in ck0 else ck0)
        print(f'Warm-started HandDetNet from {args.init_pt}', flush=True)
    if args.resume and ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        best_f1 = float(ck.get('best_f1', -1.0))
        start_ep = int(ck.get('epoch', 0)) + 1
        print(f'Resumed HandDetNet v6 from epoch {start_ep - 1} (best_f1={best_f1:.2f}%)', flush=True)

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
                    cmode = 'rand'
                    if hand_neg and r_p < 0.28:
                        st, pt, ng, tb, _, _, _, _, _ = rng.choice(hand_neg)
                        cmode = 'neg' if rng.random() < 0.65 else 'rare'
                    elif hand_hard and r_p < 0.50:
                        st, pt, ng, tb, _, _, _, _, _ = rng.choice(hand_hard)
                        cmode = 'rare' if rng.random() < 0.50 else 'rand'
                    elif hand_rest and r_p < 0.64:
                        st, pt, ng, tb, _, _, _, _, _ = rng.choice(hand_rest)
                        cmode = 'rare'
                    elif hand_st and r_p < 0.82:
                        st, pt, ng, tb, _, _, _, _, _ = rng.choice(hand_st)
                        cmode = 'rare' if rng.random() < 0.30 else 'rand'
                    elif clean_st and r_p < max(0.84, 1.0 - float(args.thick_prob)):
                        st, pt, ng, tb, _, _, _, _, _ = rng.choice(clean_st)
                    else:
                        st, pt, ng, tb, _, _, _, _, _ = rng.choice(thick_st or strips)
                    c, hm, m = sample_real_crop(st, pt, ng, tb, center_mode=cmode)
                xs.append(c)
                hms.append(hm)
                msks.append(m)
            xb = torch.from_numpy(np.stack(xs, axis=0).astype(np.float32) * (1.0 / 255.0))
            yb = torch.from_numpy(np.stack(hms, axis=0))
            mb = torch.from_numpy(np.stack(msks, axis=0))
            logits = model(xb)
            loss = weighted_centernet_focal_loss(logits, yb, mb, ch_w)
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
                g_tp = [0, 0, 0]
                g_fp = [0, 0, 0]
                g_fn = [0, 0, 0]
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
                                grp = 0 if dt['ch'] <= 2 else (1 if dt['ch'] <= 5 else 2)
                                if hit is not None:
                                    used.add(hit)
                                    tp += 1
                                    g_tp[grp] += 1
                                else:
                                    fp += 1
                                    g_fp[grp] += 1
                            for gi, (_, _, gch) in enumerate(gts):
                                if gi not in used:
                                    fn += 1
                                    grp = 0 if gch <= 2 else (1 if gch <= 5 else 2)
                                    g_fn[grp] += 1
                p = tp / max(1, tp + fp)
                r = tp / max(1, tp + fn)
                f1 = (2 * p * r / max(1e-9, p + r)) * 100.0
                gf1 = []
                for gi in range(3):
                    gp = g_tp[gi] / max(1, g_tp[gi] + g_fp[gi])
                    gr = g_tp[gi] / max(1, g_tp[gi] + g_fn[gi])
                    gf1.append((2 * gp * gr / max(1e-9, gp + gr)) * 100.0)
                return f1, p * 100.0, r * 100.0, gf1

            sf1, sp_, sr_, sg = eval_f1_set(val_synth, is_synth=True)
            rf1, rp_, rr_, rg = eval_f1_set(val_real, is_synth=False)
            comb = 0.35 * sf1 + 0.65 * rf1
            dt = time.time() - t0
            print(
                f'Ep {ep:02d}/{args.epochs} ({dt:4.0f}s) loss={ep_loss/args.steps:.3f} | '
                f'synth F1={sf1:5.1f}% (H={sg[0]:4.1f} R={sg[1]:4.1f} A={sg[2]:4.1f}) | '
                f'real F1={rf1:5.1f}% (H={rg[0]:4.1f} R={rg[1]:4.1f} A={rg[2]:4.1f})',
                flush=True,
            )
            if comb > best_f1:
                best_f1 = comb
                export_npz(model, Path(args.out))
        else:
            print(f'Ep {ep:02d}/{args.epochs} ({time.time()-t0:4.0f}s) loss={ep_loss/args.steps:.3f}', flush=True)
        if ckpt_path is not None:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'epoch': ep, 'best_f1': best_f1}, ckpt_path)
    print(f'Done HandDetNet v6 in {time.time() - t0:.1f}s. Best combined F1={best_f1:.2f}%')
    return 0


if __name__ == '__main__':
    sys.exit(main())
