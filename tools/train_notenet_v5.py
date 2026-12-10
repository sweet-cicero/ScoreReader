#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's scaled-up pure-NumPy 5-head NoteNet v5 (~9.3M params).

Upgrades over NoteNet v4 (5.81M):
  - Wider 5-block ResNet (48 -> 96 -> 160 -> 288 -> 384 -> 448, fc 896 -> 448, ~9.3M params, ~17.5 MB fp16)
  - 100% drop-in compatible with scorereader/notenet.py pure-NumPy runtime (ZERO PyTorch at runtime!)
  - Photocopy-hollowing augmentation on 12% of filled (kind=0) heads so photocopy-thresholded small
    circular filled quarter notes with a 1-2px white pinhole (e.g. communion-receive-me-today--s2)
    are cleanly distinguished from genuine wide hollow half/whole ovals!
  - Trains on /tmp/scorereader_v6/notenet_v5_dev.npz extracted AFTER HandDetNet v4 deployment
    with 6.5x hard-error upweighting. Strictly *_dev splits ONLY (ZERO holdout).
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


class NoteNetV5Torch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(4, 48, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(48)
        self.r1 = ResBlock(48, 96)
        self.r2 = ResBlock(96, 160)
        self.r3 = ResBlock(160, 288)
        self.r4 = ResBlock(288, 384)
        self.r5 = ResBlock(384, 448)
        self.fc = nn.Linear(896, 448)
        self.drop = nn.Dropout(0.22)
        self.h_kind = nn.Linear(448, 4)
        self.h_dpitch = nn.Linear(448, 5)
        self.h_dot = nn.Linear(448, 2)
        self.h_flags = nn.Linear(448, 3)
        self.h_acc = nn.Linear(448, 4)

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


def export_npz(model: NoteNetV5Torch, out_path: Path) -> None:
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

    dummy = np.random.RandomState(11).randint(0, 256, size=(8, 4, 64, 64), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_out = NN.forward_logits(dummy, w_np)
    with torch.no_grad():
        th_out = model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0)))
    max_diff = max(float(np.max(np.abs(np_out[k] - th_out[k].numpy()))) for k in np_out)
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={max_diff:.5f}', flush=True)
    assert max_diff < 0.025, f'NumPy parity failed: {max_diff}'


def augment_v5(
    patches: np.ndarray,
    y_dp: np.ndarray,
    y_dot: np.ndarray,
    y_acc: np.ndarray,
    y_kind: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xb, dp_b, dot_b, ac_b = augment_batch(patches, y_dp, y_dot, y_acc, y_kind, rng)
    # Photocopy-hollowing on 12% of small filled heads (kind==0 & dpitch==2):
    # creates a small 1-2px center pinhole + sets holes channel while preserving kind=0!
    cand_f = np.where((y_kind == 0) & (dp_b == 2))[0]
    if len(cand_f):
        do_ph = rng.random(len(cand_f)) < 0.12
        for idx in cand_f[do_ph]:
            if float(xb[idx, 2, 30:35, 30:35].mean()) < 0.55:
                continue
            rad = int(rng.choice([1, 1, 2]))
            cx = int(rng.integers(31, 34))
            cy = int(rng.integers(31, 34))
            val_in = float(rng.uniform(0.0, 0.28))
            for ch_i in (0, 2):
                u8 = (xb[idx, ch_i] * 255.0).astype(np.uint8)
                cv2.circle(u8, (cx, cy), rad, int(round(val_in * 255.0)), -1)
                xb[idx, ch_i] = u8.astype(np.float32) * (1.0 / 255.0)
            u3 = (xb[idx, 3] * 255.0).astype(np.uint8)
            cv2.circle(u3, (cx, cy), rad, 255, -1)
            xb[idx, 3] = u3.astype(np.float32) * (1.0 / 255.0)
    return xb, dp_b, dot_b, ac_b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/notenet_v5_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/notenet_v5.npz')
    ap.add_argument('--epochs', type=int, default=26)
    ap.add_argument('--steps', type=int, default=220)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1.3e-3)
    ap.add_argument('--threads', type=int, default=14)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(2028)
    torch.manual_seed(2028)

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
    n_val = max(1500, int(0.08 * n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    w_tr = np.ones(len(tr_idx), dtype=np.float64)
    w_tr[split_id[tr_idx] == 1] *= 3.0
    w_tr[is_err[tr_idx] == 1] *= 5.2
    w_tr[y_kind[tr_idx] == 2] *= 2.5
    w_tr[y_kind[tr_idx] == 3] *= 0.44
    w_tr[(y_dp[tr_idx] >= 0) & (y_dp[tr_idx] != 2)] *= 1.4
    w_tr[y_dot[tr_idx] == 1] *= 2.6
    w_tr[y_fl[tr_idx] == 1] *= 1.8
    w_tr[y_fl[tr_idx] == 2] *= 3.0
    w_tr[y_ac[tr_idx] > 0] *= 4.5
    w_tr /= w_tr.sum()

    model = NoteNetV5Torch()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'NoteNetV5Torch: {n_params/1e6:.2f}M params | train={len(tr_idx)} val={len(val_idx)} | threads={args.threads}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    steps_per_ep = int(args.steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.10, div_factor=10.0, final_div_factor=50.0,
    )

    w_kind = torch.tensor([1.0, 1.25, 1.8, 1.2])
    w_dp = torch.tensor([1.5, 1.3, 1.0, 1.3, 1.5])
    w_dot = torch.tensor([1.0, 1.85])
    w_fl = torch.tensor([1.0, 1.45, 2.0])
    w_ac = torch.tensor([1.0, 2.2, 2.2, 2.4])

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
            xb, dp_b, dot_b, ac_b = augment_v5(
                patches[sel], y_dp[sel], y_dot[sel], y_ac[sel], y_kind[sel], rng
            )
            xt = torch.from_numpy(xb)
            out = model(xt)
            loss = (
                1.6 * _ce(out['kind'], torch.from_numpy(y_kind[sel]), w_kind)
                + 1.4 * _ce(out['dpitch'], torch.from_numpy(dp_b), w_dp)
                + 1.1 * _ce(out['dot'], torch.from_numpy(dot_b), w_dot)
                + 1.2 * _ce(out['flags'], torch.from_numpy(y_fl[sel]), w_fl)
                + 1.5 * _ce(out['acc'], torch.from_numpy(ac_b), w_ac)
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
    print(f'Done NoteNet v5 in {time.time()-t_start:.1f}s | best_avg={best_score*100:.2f}% -> {out_path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
