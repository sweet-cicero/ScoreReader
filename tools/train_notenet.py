#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's pure-NumPy 5-head NoteNet refiner.

Trains on /tmp/scorereader_v6/notenet_dev.npz (strictly clean_dev, hand_dev, thick_dev — ZERO holdout!)
with realistic handwriting/photocopy augmentations + exact staff-relative vertical half-step shift
augmentation for the dpitch head. Folds all Conv+BN into float16 scorereader/notenet.npz and verifies
exact pure-NumPy numerical parity before saving.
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


class NoteNetTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(3, 24, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(24)
        self.r1 = ResBlock(24, 48)
        self.r2 = ResBlock(48, 96)
        self.r3 = ResBlock(96, 160)
        self.r4 = ResBlock(160, 160)
        self.fc = nn.Linear(320, 192)
        self.drop = nn.Dropout(0.18)
        self.h_kind = nn.Linear(192, 4)
        self.h_dpitch = nn.Linear(192, 5)
        self.h_dot = nn.Linear(192, 2)
        self.h_flags = nn.Linear(192, 3)
        self.h_acc = nn.Linear(192, 4)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        x = F.max_pool2d(x, 2)
        x = F.max_pool2d(self.r1(x), 2)
        x = F.max_pool2d(self.r2(x), 2)
        x = self.r4(self.r3(x))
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


def export_npz(model: NoteNetTorch, out_path: Path) -> None:
    model.eval()
    d: dict[str, np.ndarray] = {}
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    for name, blk in (('r1', model.r1), ('r2', model.r2), ('r3', model.r3), ('r4', model.r4)):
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

    # Verify pure-NumPy parity against scorereader.notenet
    dummy = np.random.RandomState(7).randint(0, 256, size=(8, 3, NN.PATCH_H, NN.PATCH_W), dtype=np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_out = NN.forward_logits(dummy, w_np)
    with torch.no_grad():
        th_out = model(torch.from_numpy(dummy.astype(np.float32) * (1.0 / 255.0)))
    max_diff = max(float(np.max(np.abs(np_out[k] - th_out[k].numpy()))) for k in np_out)
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={max_diff:.5f}', flush=True)
    assert max_diff < 0.015, f'NumPy parity failed: {max_diff}'


def augment_batch(patches: np.ndarray, y_dp: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized handwriting/photocopy augmentation + exact half-step dpitch shift augmentation."""
    bsz = patches.shape[0]
    out = patches.astype(np.float32) * (1.0 / 255.0)
    dp_out = y_dp.copy()

    # 1. Exact half-step (4px = 0.5*sp) vertical shift of Ch1 (staff lines + snapped place) relative to note ink!
    # Shifting Ch1 DOWN by +4*k px means the notehead sits +k diatonic steps HIGHER than the snapped place -> dpitch = +k!
    # Apply to 28% of dpitch==0 (label 2) samples so NoteNet sees abundant balanced dpitch in {-2, -1, 0, +1, +2}.
    cand_idx = np.where(dp_out == 2)[0]
    if len(cand_idx):
        do_shift = rng.random(len(cand_idx)) < 0.28
        for idx in cand_idx[do_shift]:
            k = int(rng.choice([-2, -1, 1, 2], p=[0.15, 0.35, 0.35, 0.15]))
            dy_px = 4 * k  # +4px shifts staff down -> notehead is +1 step higher!
            ch1 = out[idx, 1]
            shifted = np.zeros_like(ch1)
            if dy_px > 0:
                shifted[dy_px:, :] = ch1[:-dy_px, :]
            else:
                shifted[:dy_px, :] = ch1[-dy_px:, :]
            out[idx, 1] = shifted
            dp_out[idx] = 2 + k

    # 2. Small horizontal/sub-step jitter (+/-1px x, +/-1px y on all 3 channels jointly!)
    dxs = rng.integers(-2, 3, size=bsz)
    dys = rng.integers(-1, 2, size=bsz)
    for i in range(bsz):
        dx, dy = int(dxs[i]), int(dys[i])
        if dx != 0 or dy != 0:
            out[i] = np.roll(np.roll(out[i], dy, axis=1), dx, axis=2)
            if dy > 0:
                out[i, :, :dy, :] = 0.0
            elif dy < 0:
                out[i, :, dy:, :] = 0.0
            if dx > 0:
                out[i, :, :, :dx] = 0.0
            elif dx < 0:
                out[i, :, :, dx:] = 0.0

    # 3. Contrast / ink darkness / noise jitter on ink channels (Ch 0 & Ch 2)
    alphas = rng.uniform(0.65, 1.35, size=(bsz, 1, 1)).astype(np.float32)
    out[:, 0] = np.clip(out[:, 0] * alphas, 0.0, 1.0)
    noise_mask = rng.random(bsz) < 0.35
    if noise_mask.any():
        n_cnt = int(noise_mask.sum())
        out[noise_mask, 0] = np.clip(
            out[noise_mask, 0] + rng.normal(0.0, 0.04, size=(n_cnt, NN.PATCH_H, NN.PATCH_W)).astype(np.float32),
            0.0, 1.0,
        )
    # Occasional stroke dilation/erosion on ink channels (simulates thick marker vs faint pencil)
    for i in range(bsz):
        r = rng.random()
        if r < 0.12:
            k3 = np.ones((2, 2), np.uint8)
            out[i, 0] = cv2.dilate(out[i, 0], k3)
            out[i, 2] = cv2.dilate(out[i, 2], k3)
        elif r < 0.22:
            k3 = np.ones((2, 2), np.uint8)
            out[i, 0] = cv2.erode(out[i, 0], k3)
            out[i, 2] = cv2.erode(out[i, 2], k3)
    return out, dp_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/tmp/scorereader_v6/notenet_dev.npz')
    ap.add_argument('--out', default=str(ROOT / 'scorereader/notenet.npz'))
    ap.add_argument('--epochs', type=int, default=26)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--threads', type=int, default=12)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)

    d = np.load(args.data, allow_pickle=True)
    patches = d['patches']          # (N, 3, 56, 40) uint8
    y_kind = d['y_kind'].astype(np.int64)
    y_dpitch = d['y_dpitch'].astype(np.int64)
    y_dot = d['y_dot'].astype(np.int64)
    y_flags = d['y_flags'].astype(np.int64)
    y_acc = d['y_acc'].astype(np.int64)
    split_id = d['split_id']
    is_err = d['is_err']
    n = len(patches)
    print(f'Loaded {n} patches: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()}, errs={is_err.sum()}', flush=True)

    # Sampling weights: keep clean_dev spotless (1.5x) while upweighting hand_dev (2.4x) and hard error cases (3.5x).
    weights = np.ones(n, dtype=np.float64)
    weights[split_id == 0] *= 1.5
    weights[split_id == 1] *= 2.4
    weights[split_id == 2] *= 1.6
    weights[is_err == 1] *= 3.5
    weights[(y_kind == 3)] *= 2.0
    weights[(y_acc > 0)] *= 3.0
    weights[(y_dot == 1)] *= 1.8
    weights[(y_flags == 2)] *= 3.0
    probs = weights / weights.sum()

    # Fixed monitor indices: all hand_dev errors + 1000 clean_dev + 1000 hand_dev correct
    hand_err_idx = np.where((split_id == 1) & (is_err == 1))[0]
    clean_idx = np.where(split_id == 0)[0][::max(1, (split_id == 0).sum() // 1500)][:1500]
    hand_ok_idx = np.where((split_id == 1) & (is_err == 0))[0][::max(1, ((split_id == 1) & (is_err == 0)).sum() // 1500)][:1500]
    print(f'Monitors: hand_err={len(hand_err_idx)}, hand_ok={len(hand_ok_idx)}, clean={len(clean_idx)}', flush=True)

    model = NoteNetTorch()
    n_p = sum(p.numel() for p in model.parameters())
    print(f'NoteNetTorch params: {n_p / 1e6:.2f}M', flush=True)

    steps_per_ep = 260
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.10)

    def _ce(logits, target, label_smooth=0.02):
        mask = target >= 0
        if not mask.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[mask], target[mask], label_smoothing=label_smooth)

    best_score = -1.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            idx = rng.choice(n, size=args.batch, replace=True, p=probs)
            xb_np, ydp_np = augment_batch(patches[idx], y_dpitch[idx], rng)
            xb = torch.from_numpy(xb_np)
            out = model(xb)
            loss = (
                1.2 * _ce(out['kind'], torch.from_numpy(y_kind[idx]))
                + 1.3 * _ce(out['dpitch'], torch.from_numpy(ydp_np))
                + 1.0 * _ce(out['dot'], torch.from_numpy(y_dot[idx]))
                + 1.1 * _ce(out['flags'], torch.from_numpy(y_flags[idx]))
                + 1.1 * _ce(out['acc'], torch.from_numpy(y_acc[idx]))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())

        if ep % 2 == 0 or ep == args.epochs:
            model.eval()
            def eval_idx(idxs):
                accs = {}
                with torch.no_grad():
                    preds = {k: [] for k in ('kind', 'dpitch', 'dot', 'flags', 'acc')}
                    for s0 in range(0, len(idxs), 256):
                        sub = idxs[s0:s0 + 256]
                        xb = torch.from_numpy(patches[sub].astype(np.float32) * (1.0 / 255.0))
                        o = model(xb)
                        for k in preds:
                            preds[k].append(o[k].argmax(dim=1).numpy())
                    for k, yt in (('kind', y_kind), ('dpitch', y_dpitch), ('dot', y_dot), ('flags', y_flags), ('acc', y_acc)):
                        pr = np.concatenate(preds[k])
                        tg = yt[idxs]
                        m = tg >= 0
                        accs[k] = float((pr[m] == tg[m]).mean()) * 100.0 if m.any() else 100.0
                return accs

            ac_c = eval_idx(clean_idx)
            ac_he = eval_idx(hand_err_idx)
            ac_ho = eval_idx(hand_ok_idx)
            score = 0.25 * np.mean(list(ac_c.values())) + 0.45 * np.mean(list(ac_he.values())) + 0.30 * np.mean(list(ac_ho.values()))
            dt = time.time() - t0
            print(
                f'Ep {ep:02d}/{args.epochs} ({dt:4.0f}s) loss={ep_loss/steps_per_ep:.3f} | '
                f'clean(k={ac_c["kind"]:.1f} p={ac_c["dpitch"]:.1f} d={ac_c["dot"]:.1f} f={ac_c["flags"]:.1f} a={ac_c["acc"]:.1f}) | '
                f'handERR(k={ac_he["kind"]:.1f} p={ac_he["dpitch"]:.1f} d={ac_he["dot"]:.1f} f={ac_he["flags"]:.1f} a={ac_he["acc"]:.1f})',
                flush=True,
            )
            if score > best_score:
                best_score = score
                export_npz(model, Path(args.out))
    print(f'Done in {time.time() - t0:.1f}s. Best combined score={best_score:.2f}%')
    return 0


if __name__ == '__main__':
    sys.exit(main())
