#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's scaled pure-NumPy 4x112xW 9ch ResNet-FPN (HandDetNet v5, ~8.7M params).

Key upgrades over HandDetNet v4 (5.74M):
  1. Wider 384-ch deep bottleneck + 224/160/112 FPN (~8.7M params, ~16.5 MB fp16),
     100% drop-in compatible with scorereader/handdet.py pure-NumPy runtime (ZERO PyTorch at runtime!).
  2. Trains on Wave-4.5 clean-mask + Case-3 staff-start/end head-mined + monotonic-aligned missed-rest-mined
     *_dev strips (/tmp/scorereader_v6/handdet_v5_dev.npz — ZERO holdout!).
  3. Per-channel positive focal-loss upweighting (`ch_w`) so rare whole notes (ch=2), cursive quarter rests
     (ch=3), and handwritten accidentals (ch=6,7,8) receive strong gradient signal.
  4. Rare-channel centered crop sampling on 45% of hard handwritten strips so missed rests, whole notes,
     and accidentals get ~5x higher training exposure than uniform random cropping.
  5. Logs per-group validation F1 (Heads, Rests, Accidentals) alongside combined F1.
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


class HandDetV5Torch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(4, 32, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(32)
        self.e1 = ResBlock(32, 64)
        self.e2 = ResBlock(64, 144)
        self.e3 = ResBlock(144, 384)
        self.e4 = ResBlock(384, 384)
        self.e5 = ResBlock(384, 384)

        self.lat3_c = nn.Conv2d(384, 224, 1, bias=False)
        self.lat3_b = nn.BatchNorm2d(224)
        self.lat2_c = nn.Conv2d(144, 224, 1, bias=False)
        self.lat2_b = nn.BatchNorm2d(224)
        self.fpn2_c = nn.Conv2d(224, 160, 3, padding=1, bias=False)
        self.fpn2_b = nn.BatchNorm2d(160)
        self.lat1_c = nn.Conv2d(64, 160, 1, bias=False)
        self.lat1_b = nn.BatchNorm2d(160)
        self.fpn1_c = nn.Conv2d(160, 112, 3, padding=1, bias=False)
        self.fpn1_b = nn.BatchNorm2d(112)
        self.head = nn.Conv2d(112, NUM_CH, 1)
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


def export_npz(model: HandDetV5Torch, out_path: Path) -> None:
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

    dummy = np.random.RandomState(23).randint(0, 256, size=(4, STRIP_H, 256), dtype=np.uint8)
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
    ap.add_argument('--data', default='/tmp/scorereader_v6/handdet_v5_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/handdet_v5.npz')
    ap.add_argument('--ckpt', default='/tmp/scorereader_v6/handdet_v5_ckpt.pt')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--steps', type=int, default=155)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop-w', type=int, default=384)
    ap.add_argument('--lr', type=float, default=1.3e-3)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--synth-prob', type=float, default=0.30)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    rng = random.Random(2029)
    np.random.seed(2029)
    torch.manual_seed(2029)

    d = np.load(args.data, allow_pickle=True)
    flat = d['flat']
    widths = d['widths']
    pts_flat = d['pts_flat']
    pts_cnts = d['pts_cnts']
    trust_bg = d['trust_bg']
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
        has_rare = bool(len(pt) and np.any(pt[:, 2] >= 2))
        has_rest = bool(len(pt) and np.any((pt[:, 2] >= 3) & (pt[:, 2] <= 5)))
        strips.append((st, pt, tb, int(split_id[i]), int(is_hard[i]), has_rare, has_rest))

    hand_st = [s for s in strips if s[3] == 1]
    hand_hard = [s for s in hand_st if s[4] == 1]
    hand_rest = [s for s in hand_st if s[6]]
    clean_st = [s for s in strips if s[3] == 0]
    thick_st = [s for s in strips if s[3] == 2]
    print(f'Loaded {len(strips)} 4x{STRIP_H} strips (clean={len(clean_st)}, hand={len(hand_st)} [hard={len(hand_hard)}, with_rest={len(hand_rest)}], thick={len(thick_st)})', flush=True)
    print(f'  Per-group trust_bg: head={sum(int(s[2][0]) for s in strips)}, rest={sum(int(s[2][1]) for s in strips)}, acc={sum(int(s[2][2]) for s in strips)}', flush=True)

    val_synth = [make_synth_hand_strip(random.Random(7500 + i), args.crop_w) for i in range(44)]
    val_real = []
    trusted_hand = [s for s in hand_st if int(s[2][0]) == 1]
    for pool in (clean_st[::max(1, len(clean_st) // 36)][:36],
                 trusted_hand[::max(1, len(trusted_hand) // 40)][:40]):
        for st, pt, tb, _, _, _, _ in pool:
            w = st.shape[2]
            cw = args.crop_w
            crop = np.zeros((4, STRIP_H, cw), dtype=np.uint8)
            use_w = min(w, cw)
            crop[:, :, :use_w] = st[:, :, :use_w]
            sub_pt = pt[pt[:, 0] < use_w - 2] if len(pt) else pt
            hm, _ = render_heatmap(sub_pt, cw // 2)
            val_real.append((crop, hm, sub_pt))

    model = HandDetV5Torch()
    print(f'HandDetV5Torch params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | H={STRIP_H} | ch={NUM_CH} | threads={args.threads}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * args.steps, pct_start=0.10)
    ch_w = torch.tensor([1.0, 1.3, 2.2, 2.8, 2.2, 1.8, 2.4, 2.4, 2.6], dtype=torch.float32).view(1, NUM_CH, 1, 1)

    def sample_real_crop(st, pt, tb_vec, center_rare: bool = False):
        w = st.shape[2]
        cw = args.crop_w
        if w > cw:
            if center_rare and len(pt):
                rare = pt[pt[:, 2] >= 2]
                if len(rare):
                    pick = rare[rng.randrange(len(rare))]
                    px = int(round(float(pick[0])))
                    x0 = max(0, min(w - cw, px - rng.randint(48, cw - 48)))
                else:
                    x0 = rng.randint(0, w - cw)
            else:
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
        print(f'Resumed HandDetNet v5 from epoch {start_ep - 1} (best_f1={best_f1:.2f}%)', flush=True)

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
                    center_r = False
                    if hand_hard and r_p < 0.36:
                        st, pt, tb, _, _, _, _ = rng.choice(hand_hard)
                        center_r = rng.random() < 0.50
                    elif hand_rest and r_p < 0.52:
                        st, pt, tb, _, _, _, _ = rng.choice(hand_rest)
                        center_r = True
                    elif hand_st and r_p < 0.78:
                        st, pt, tb, _, _, _, _ = rng.choice(hand_st)
                        center_r = rng.random() < 0.35
                    elif clean_st and r_p < 0.93:
                        st, pt, tb, _, _, _, _ = rng.choice(clean_st)
                    else:
                        st, pt, tb, _, _, _, _ = rng.choice(thick_st or strips)
                    c, hm, m = sample_real_crop(st, pt, tb, center_rare=center_r)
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
            comb = 0.42 * sf1 + 0.58 * rf1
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
    print(f'Done HandDetNet v5 in {time.time() - t0:.1f}s. Best combined F1={best_f1:.2f}%')
    return 0


if __name__ == '__main__':
    sys.exit(main())
