#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's scaled-up pure-NumPy 5-head NoteNet v4 refiner (~6.8M params).

Upgrades over NoteNet v3.2 (3.23M):
  - 2.1x wider 5-block ResNet (48 -> 96 -> 192 -> 320 -> 320 -> 384, fc 768 -> 384, ~6.8M params, ~12.8 MB fp16)
  - 100% drop-in compatible with scorereader/notenet.py pure-NumPy runtime (ZERO PyTorch at runtime!)
  - Trains on /tmp/scorereader_v6/notenet_v4_dev.npz extracted AFTER HandDetNet v2 + Lever-1 fixes
    (including true 1x Karam quarter/half labels, HandDetNet v2 rescued heads, and pure non-head hard negatives).
  - Exact geometric half-step dpitch synthesis (fixed place_y tick at y=32, edge-replicated shifts) +
    calibrated handwritten accidental & dot synthesis.
  - Strictly *_dev splits ONLY (ZERO holdout).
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
from tools.train_notenet_v3 import ResBlock, augment_batch, fold_conv_bn  # noqa: E402


class NoteNetV4Torch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(4, 32, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(32)
        self.r1 = ResBlock(32, 64)
        self.r2 = ResBlock(64, 128)
        self.r3 = ResBlock(128, 256)
        self.r4 = ResBlock(256, 320)
        self.r5 = ResBlock(320, 384)
        self.fc = nn.Linear(768, 384)
        self.drop = nn.Dropout(0.22)
        self.h_kind = nn.Linear(384, 4)
        self.h_dpitch = nn.Linear(384, 5)
        self.h_dot = nn.Linear(384, 2)
        self.h_flags = nn.Linear(384, 3)
        self.h_acc = nn.Linear(384, 4)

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


def export_npz(model: NoteNetV4Torch, out_path: Path) -> None:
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
    assert max_diff < 0.02, f'NumPy parity failed: {max_diff}'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/notenet_v4_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/notenet_v4.npz')
    ap.add_argument('--epochs', type=int, default=22)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--threads', type=int, default=12)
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

    perm = rng.permutation(n)
    n_val = max(1400, int(0.08 * n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # Strong oversampling on handwritten scores, hard error patches, and rare acc/dot/whole/flag classes.
    w_tr = np.ones(len(tr_idx), dtype=np.float64)
    w_tr[split_id[tr_idx] == 1] *= 2.8
    w_tr[is_err[tr_idx] == 1] *= 5.0
    w_tr[y_kind[tr_idx] == 2] *= 2.5
    w_tr[y_kind[tr_idx] == 3] *= 0.42
    w_tr[y_dot[tr_idx] == 1] *= 2.8
    w_tr[y_fl[tr_idx] > 0] *= 1.8
    w_tr[y_ac[tr_idx] > 0] *= 5.5
    w_tr /= w_tr.sum()

    model = NoteNetV4Torch()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'NoteNetV4Torch: {n_params/1e6:.2f}M params | train={len(tr_idx)} val={len(val_idx)} | threads={args.threads}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    steps_per_ep = int(args.steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.10, div_factor=10.0, final_div_factor=50.0,
    )

    w_kind = torch.tensor([1.0, 1.3, 1.8, 1.2])
    w_dp = torch.tensor([1.6, 1.35, 1.0, 1.35, 1.6])
    w_dot = torch.tensor([1.0, 1.9])
    w_fl = torch.tensor([1.0, 1.5, 2.2])
    w_ac = torch.tensor([1.0, 2.4, 2.4, 2.6])

    def _ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        valid = target >= 0
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid], target[valid], weight=weight, label_smoothing=0.015)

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
                1.5 * _ce(out['kind'], torch.from_numpy(y_kind[sel]), w_kind)
                + 1.4 * _ce(out['dpitch'], torch.from_numpy(dp_b), w_dp)
                + 1.1 * _ce(out['dot'], torch.from_numpy(dot_b), w_dot)
                + 1.2 * _ce(out['flags'], torch.from_numpy(y_fl[sel]), w_fl)
                + 1.4 * _ce(out['acc'], torch.from_numpy(ac_b), w_ac)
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
            for i in range(0, len(val_idx), 128):
                vi = val_idx[i:i + 128]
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
    print(f'Done NoteNet v4 in {time.time()-t_start:.1f}s | best_avg={best_score*100:.2f}% -> {out_path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
