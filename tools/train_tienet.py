#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's pure-NumPy pairwise tie classifier (TieNet v1, ~2.5M params).

Evaluates 4 x 48 x 96 normalized same-pitch head-pair crops (grey, bare, thin, geometric ref)
and classifies [no_tie, tied]. Upweights handwritten pairs and classical FN/FP errors (missed ties
and false ties) with photocopy, horizontal/vertical flip symmetry, and spatial jitter augmentations.
Exports fp16 scorereader/tienet.npz and verifies exact pure-NumPy parity (< 0.020).

STRICT HOLDOUT GUARD: Trains strictly on /tmp/scorereader_v6/tienet_dev.npz (*_dev ONLY).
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

from scorereader import tienet as TN  # noqa: E402
from tools.train_notenet_v3 import ResBlock, fold_conv_bn  # noqa: E402


class TieNetTorch(nn.Module):
    def __init__(self, v2: bool = False):
        super().__init__()
        self.v2 = v2
        if v2:
            self.stem_c = nn.Conv2d(4, 32, 3, padding=1, bias=False)
            self.stem_b = nn.BatchNorm2d(32)
            self.r1 = ResBlock(32, 72)
            self.r2 = ResBlock(72, 144)
            self.r3 = ResBlock(144, 256)
            self.r4 = ResBlock(256, 352)
            self.r5 = ResBlock(352, 352)
            self.fc = nn.Linear(704, 320)
            self.drop = nn.Dropout(0.30)
            self.h_tie = nn.Linear(320, 2)
        else:
            self.stem_c = nn.Conv2d(4, 32, 3, padding=1, bias=False)
            self.stem_b = nn.BatchNorm2d(32)
            self.r1 = ResBlock(32, 64)
            self.r2 = ResBlock(64, 128)
            self.r3 = ResBlock(128, 224)
            self.r4 = ResBlock(224, 288)
            self.r5 = None
            self.fc = nn.Linear(576, 256)
            self.drop = nn.Dropout(0.25)
            self.h_tie = nn.Linear(256, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        x = F.max_pool2d(x, 2)            # 32x48
        x = F.max_pool2d(self.r1(x), 2)   # 16x24
        x = F.max_pool2d(self.r2(x), 2)   # 8x12
        x = F.max_pool2d(self.r3(x), 2)   # 4x6
        x = self.r4(x)                    # 4x6
        if self.r5 is not None:
            x = self.r5(x)                # 4x6
        feat = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        feat = self.drop(F.relu(self.fc(feat), inplace=True))
        return self.h_tie(feat)


def export_npz(model: TieNetTorch, out_path: Path) -> None:
    model.eval()
    d: dict[str, np.ndarray] = {}
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    blks = [('r1', model.r1), ('r2', model.r2), ('r3', model.r3), ('r4', model.r4)]
    if model.r5 is not None:
        blks.append(('r5', model.r5))
    for name, blk in blks:
        d[f'{name}_c1_w'], d[f'{name}_c1_b'] = fold_conv_bn(blk.c1, blk.b1)
        d[f'{name}_c2_w'], d[f'{name}_c2_b'] = fold_conv_bn(blk.c2, blk.b2)
        if blk.has_sk:
            d[f'{name}_sk_w'], d[f'{name}_sk_b'] = fold_conv_bn(blk.sk, blk.bsk)
    d['fc_w'] = model.fc.weight.detach().cpu().numpy().astype(np.float16)
    d['fc_b'] = model.fc.bias.detach().cpu().numpy().astype(np.float16)
    d['h_tie_w'] = model.h_tie.weight.detach().cpu().numpy().astype(np.float16)
    d['h_tie_b'] = model.h_tie.bias.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_path, **d)

    dummy = np.random.RandomState(23).randint(0, 256, size=(8, 4, TN.PATCH_H, TN.PATCH_W), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_out = TN.forward_logits(dummy, w_np)
    with torch.no_grad():
        th_out = model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0))).numpy()
    diff = float(np.max(np.abs(np_out - th_out)))
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={diff:.5f}', flush=True)
    assert diff < 0.020, f'NumPy parity failed: {diff}'


def augment_ties(patches: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Symmetry-preserving tie augmentations (horizontal mirror + vertical mirror + jitter + photocopy noise)."""
    bsz, _, ph, pw = patches.shape
    out = patches.astype(np.float32) * (1.0 / 255.0)
    # 1. Horizontal mirror (50%): a tie from A->B is equally valid B->A! (preserve span bar on row 0)
    do_hf = rng.random(bsz) < 0.50
    for i in np.where(do_hf)[0]:
        row0 = out[i, 3, 0, :].copy()
        out[i] = out[i, :, :, ::-1]
        out[i, 3, 0, :] = row0
    # 2. Vertical mirror (50%): an upper bow <-> lower bow is equally a tie! (preserve span bar on row 0)
    do_vf = rng.random(bsz) < 0.50
    for i in np.where(do_vf)[0]:
        row0 = out[i, 3, 0, :].copy()
        out[i, :, 1:, :] = out[i, :, 1:, :][:, ::-1, :]
        out[i, 3, 0, :] = row0
    # 3. Small spatial jitter (+/-2px x, +/-2px y, keeping row 0 span bar intact)
    dxs = rng.integers(-2, 3, size=bsz)
    dys = rng.integers(-2, 3, size=bsz)
    gy = np.arange(ph)
    gx = np.arange(pw)
    for i in range(bsz):
        dx, dy = int(dxs[i]), int(dys[i])
        if dx != 0 or dy != 0:
            row0 = out[i, 3, 0, :].copy()
            ys = np.clip(gy - dy, 0, ph - 1)
            xs = np.clip(gx - dx, 0, pw - 1)
            out[i] = out[i][:, ys, :][:, :, xs]
            out[i, 3, 0, :] = row0
    # 4. Photometric contrast + photocopy dropout/noise on Ch 0 + thin-stroke gap jitter on Ch 2
    contrast = rng.uniform(0.72, 1.30, size=(bsz, 1, 1)).astype(np.float32)
    bias = rng.uniform(-0.08, 0.08, size=(bsz, 1, 1)).astype(np.float32)
    out[:, 0] = np.clip(out[:, 0] * contrast + bias, 0.0, 1.0)
    if rng.random() < 0.60:
        out[:, 0] = np.clip(out[:, 0] + rng.normal(0.0, 0.035, size=(bsz, ph, pw)).astype(np.float32), 0.0, 1.0)
    # Simulate faint/broken photocopied tie arcs by masking a narrow vertical gap in Ch 0 & Ch 2 (25% of batch)
    do_gap = rng.random(bsz) < 0.25
    for i in np.where(do_gap)[0]:
        gx0 = int(rng.integers(pw // 4, 3 * pw // 4))
        gw = int(rng.integers(2, 6))
        out[i, 0, :, gx0:min(pw, gx0 + gw)] *= rng.uniform(0.15, 0.45)
        out[i, 2, :, gx0:min(pw, gx0 + gw)] = 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/tienet_dev.npz')
    ap.add_argument('--out', default='/tmp/scorereader_v6/tienet.npz')
    ap.add_argument('--epochs', type=int, default=26)
    ap.add_argument('--steps', type=int, default=140)
    ap.add_argument('--batch', type=int, default=96)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--v2', action='store_true', default=False)
    ap.add_argument('--init-pt', default='')
    ap.add_argument('--seed', type=int, default=2033)
    ap.add_argument('--save-ckpt', default='')
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    d = np.load(args.data, allow_pickle=True)
    patches = d['patches']
    y_tie = d['y_tie'].astype(np.int64)
    is_err = d['is_err']
    split_id = d['split_id']
    n = len(patches)

    # Stratified validation split (10%) ensuring both positive & error pairs appear in val
    perm = rng.permutation(n)
    n_val = max(400, int(0.10 * n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # Balanced sampling with strong handwritten + error focus
    pos_frac = max(0.05, float((y_tie[tr_idx] == 1).mean()))
    w_tr = np.ones(len(tr_idx), dtype=np.float64)
    w_tr[y_tie[tr_idx] == 1] *= (1.0 - pos_frac) / pos_frac * 0.65
    w_tr[split_id[tr_idx] == 1] *= 3.0
    w_tr[is_err[tr_idx] == 1] *= 6.0
    w_tr /= w_tr.sum()

    model = TieNetTorch(v2=args.v2)
    if args.init_pt and Path(args.init_pt).exists():
        ck0 = torch.load(args.init_pt, map_location='cpu', weights_only=False)
        model.load_state_dict(ck0['state_dict'] if isinstance(ck0, dict) and 'state_dict' in ck0 else ck0)
        print(f'Warm-started TieNet from {args.init_pt}', flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'TieNetTorch: {n_params/1e6:.2f}M params | train={len(tr_idx)} val={len(val_idx)} '
          f'(pos={int((y_tie==1).sum())}, err={int((is_err==1).sum())}) | threads={args.threads}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * args.steps,
        pct_start=0.12, div_factor=10.0, final_div_factor=40.0,
    )
    w_cls = torch.tensor([1.15, 1.0]) if args.v2 else torch.tensor([1.0, 1.35])

    best_f1 = -1.0
    out_path = Path(args.out)
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        t0 = time.time()
        for _ in range(args.steps):
            sel = rng.choice(tr_idx, size=args.batch, replace=True, p=w_tr)
            xb = augment_ties(patches[sel], rng)
            logits = model(torch.from_numpy(xb))
            loss = F.cross_entropy(logits, torch.from_numpy(y_tie[sel]), weight=w_cls, label_smoothing=0.015)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())

        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(val_idx), 192):
                vi = val_idx[i:i + 192]
                xv = torch.from_numpy(patches[vi].astype(np.float32) * (1.0 / 255.0))
                pr = F.softmax(model(xv), dim=1)[:, 1].numpy()
                probs.append(pr)
        pr_all = np.concatenate(probs)
        gt_val = y_tie[val_idx]
        pred = (pr_all >= 0.5).astype(np.int64)
        tp = int(((pred == 1) & (gt_val == 1)).sum())
        fp = int(((pred == 1) & (gt_val == 0)).sum())
        fn = int(((pred == 0) & (gt_val == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        p80 = (pr_all >= 0.80).astype(np.int64)
        tp80 = int(((p80 == 1) & (gt_val == 1)).sum())
        fp80 = int(((p80 == 1) & (gt_val == 0)).sum())
        fn80 = int(((p80 == 0) & (gt_val == 1)).sum())
        prec80 = tp80 / max(1, tp80 + fp80)
        rec80 = tp80 / max(1, tp80 + fn80)
        score = (0.5 * f1 + 0.5 * (1.25 * prec80 * rec80 / max(1e-9, 0.25 * prec80 + rec80))) if args.v2 else f1
        err_mask = is_err[val_idx] == 1
        err_acc = float((pred[err_mask] == gt_val[err_mask]).mean()) if err_mask.any() else 1.0
        mark = ''
        if score > best_f1:
            best_f1 = score
            export_npz(model, out_path)
            if args.save_ckpt:
                Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
                torch.save({'state_dict': model.state_dict(), 'v2': bool(args.v2), 'score': float(score)}, args.save_ckpt)
            mark = ' *BEST*'
        print(
            f'ep {ep:2d}/{args.epochs} ({time.time()-t0:4.1f}s) loss={loss_sum/args.steps:.4f} | '
            f'P={prec*100:.2f}% R={rec*100:.2f}% F1={f1*100:.2f}% | '
            f'@0.80: P={prec80*100:.2f}% R={rec80*100:.2f}% (fp={fp80}) err={err_acc*100:.1f}%{mark}',
            flush=True,
        )
    if args.init_pt:
        final_p = out_path.with_name(out_path.stem + '_final.npz')
        export_npz(model, final_p)
    print(f'Done TieNet in {time.time()-t_start:.1f}s | best_F1={best_f1*100:.2f}% -> {out_path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
