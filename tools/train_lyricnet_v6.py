#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader LyricNet v6 (~9.4M params, H=48, 3-Layer BiGRU-384).

Upgrades over LyricNet v5 (~7.6M, 48->96->192->288, 3-Layer BiGRU-320):
  1. Wider Conv-ResNet encoder (64 -> 128 -> 224 -> 320 -> col 320) + wider 3-Layer BiGRU(384)
     (~9.4M params, ~18 MB fp16, 100% drop-in compatible with scorereader/lyricnet.py — ZERO
     runtime code changes, ZERO PyTorch at runtime!).
  2. Two-phase anti-overfitting curriculum:
       - Phase 1 (ep 1..10): 65% real / 35% synthetic liturgical phrases across all system fonts
         for strong visual glyph & hyphenation generalization.
       - Phase 2 (ep 11..N): 86% real / 14% synthetic with safe online hard-row mining (up to 6.5x
         on verified hand_dev rows with sim >= 0.50 and non-zero live CER).
  3. Rich photocopy & music-interference augmentations: horizontal padding (0..64px), width scaling,
     vertical shift (+/-3px), italic shear, erosion/dilation, blur/noise, and random thin vertical
     barline/stem overlays mimicking stems cutting through handwritten lyrics.
  4. Saves best PyTorch checkpoint and exports fp16 scorereader/lyricnet.npz with strict pure-NumPy
     forward parity check (< 0.035).

STRICT HOLDOUT GUARD: Strictly *_dev rows ONLY (ZERO holdout!).
"""
from __future__ import annotations

import argparse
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

from scorereader import lyricnet as LN  # noqa: E402
from tools.train_lyricnet_v3 import (  # noqa: E402
    NUM_CLASSES,
    TARGET_H,
    ResBlock2d,
    augment_strip,
    build_lexicon_phrases,
    char_error_rate,
    collate_batch,
    discover_latin_fonts,
    fold_conv_bn,
    greedy_decode_ids,
    render_synth_line,
)


class LyricNetV6Torch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(1, 64, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(64)
        self.res2 = ResBlock2d(64, 128)
        self.res3 = ResBlock2d(128, 224)
        self.res4 = ResBlock2d(224, 320)
        self.col_c = nn.Conv2d(320, 320, (3, 3), padding=(0, 1), bias=False)
        self.col_b = nn.BatchNorm2d(320)
        self.gru = nn.GRU(320, 384, num_layers=3, bidirectional=True, batch_first=True, dropout=0.20)
        self.head = nn.Linear(768, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        x = F.max_pool2d(x, (2, 2))
        x = self.res2(x)
        x = F.max_pool2d(x, (2, 2))
        x = self.res3(x)
        x = F.max_pool2d(x, (2, 1))
        x = self.res4(x)
        x = F.max_pool2d(x, (2, 1))
        x = F.relu(self.col_b(self.col_c(x)), inplace=True).squeeze(2)  # (B, 320, T)
        seq, _ = self.gru(x.permute(0, 2, 1))  # (B, T, 768)
        return self.head(seq).permute(0, 2, 1)  # (B, 30, T)


def load_dev_rows_with_sim(npz_path: Path):
    assert 'holdout' not in str(npz_path).lower() and 'clean_all' not in str(npz_path).lower()
    d = np.load(npz_path, allow_pickle=True)
    flat_b = d['flat_b']
    flat_nm = d['flat_nm']
    widths = d['widths']
    has_nm = d['has_nm']
    targets = d['targets']
    splits = d['splits']
    sids = d['sids']
    sims = d['sims'] if 'sims' in d else np.ones(len(widths), dtype=np.float32)
    rows = []
    pos = 0
    for i in range(len(widths)):
        w = int(widths[i])
        ib = np.ascontiguousarray(flat_b[:, pos:pos + w])
        inm = np.ascontiguousarray(flat_nm[:, pos:pos + w]) if int(has_nm[i]) else None
        pos += w
        tgt = str(targets[i])
        sim_i = float(sims[i])
        if len(tgt) >= 3 and sim_i >= 0.50:
            rows.append((ib, inm, tgt, str(splits[i]), str(sids[i]), sim_i))
    return rows


def augment_v6(img: np.ndarray, rng: random.Random, is_real: bool = True) -> np.ndarray:
    aug = augment_strip(img, rng, is_real=is_real)
    # Random horizontal white padding (anti-position-memorization)
    if rng.random() < 0.65:
        pl = rng.randint(0, 64)
        pr = rng.randint(0, 64)
        if pl > 0 or pr > 0:
            aug = cv2.copyMakeBorder(aug, 0, 0, pl, pr, cv2.BORDER_CONSTANT, value=255)
    # Random vertical shift +/- 3px
    if rng.random() < 0.45:
        dy = rng.choice((-3, -2, -1, 1, 2, 3))
        M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(dy)]])
        aug = cv2.warpAffine(aug, M, (aug.shape[1], aug.shape[0]), borderValue=255)
    # Occasional thin vertical stem/barline artifact (18%)
    if rng.random() < 0.18 and aug.shape[1] >= 80:
        n_st = rng.randint(1, 3)
        for _ in range(n_st):
            sx = rng.randint(16, aug.shape[1] - 16)
            sy0 = 0 if rng.random() < 0.65 else rng.randint(0, 12)
            sy1 = aug.shape[0] if rng.random() < 0.50 else rng.randint(24, aug.shape[0])
            col_v = rng.randint(20, 130)
            cv2.line(aug, (sx, sy0), (sx + rng.randint(-1, 1), sy1), col_v, rng.choice((1, 2)))
    if aug.shape[1] > 1728:
        aug = cv2.resize(aug, (1728, TARGET_H), interpolation=cv2.INTER_AREA)
    return aug


def export_npz(model: LyricNetV6Torch, out_path: Path) -> None:
    model.eval()
    d: dict[str, np.ndarray] = {}
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    for name, blk in (('res2', model.res2), ('res3', model.res3), ('res4', model.res4)):
        d[f'{name}_c1_w'], d[f'{name}_c1_b'] = fold_conv_bn(blk.c1, blk.b1)
        d[f'{name}_c2_w'], d[f'{name}_c2_b'] = fold_conv_bn(blk.c2, blk.b2)
        d[f'{name}_sk_w'], d[f'{name}_sk_b'] = fold_conv_bn(blk.sk, blk.bsk)
    d['col_w'], d['col_b'] = fold_conv_bn(model.col_c, model.col_b)
    for layer_i in range(model.gru.num_layers):
        d[f'gru{layer_i}_f_wih'] = getattr(model.gru, f'weight_ih_l{layer_i}').detach().cpu().numpy().astype(np.float16)
        d[f'gru{layer_i}_f_bih'] = getattr(model.gru, f'bias_ih_l{layer_i}').detach().cpu().numpy().astype(np.float16)
        d[f'gru{layer_i}_f_whh'] = getattr(model.gru, f'weight_hh_l{layer_i}').detach().cpu().numpy().astype(np.float16)
        d[f'gru{layer_i}_f_bhh'] = getattr(model.gru, f'bias_hh_l{layer_i}').detach().cpu().numpy().astype(np.float16)
        d[f'gru{layer_i}_b_wih'] = getattr(model.gru, f'weight_ih_l{layer_i}_reverse').detach().cpu().numpy().astype(np.float16)
        d[f'gru{layer_i}_b_bih'] = getattr(model.gru, f'bias_ih_l{layer_i}_reverse').detach().cpu().numpy().astype(np.float16)
        d[f'gru{layer_i}_b_whh'] = getattr(model.gru, f'weight_hh_l{layer_i}_reverse').detach().cpu().numpy().astype(np.float16)
        d[f'gru{layer_i}_b_bhh'] = getattr(model.gru, f'bias_hh_l{layer_i}_reverse').detach().cpu().numpy().astype(np.float16)
    d['head_w'] = model.head.weight.detach().cpu().numpy().astype(np.float16)
    d['head_b'] = model.head.bias.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_path, **d)

    dummy = (np.random.RandomState(47).randint(0, 256, size=(TARGET_H, 240))).astype(np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_out = LN.forward_logits(dummy, w_np)
    with torch.no_grad():
        t_in = torch.from_numpy((255.0 - dummy.astype(np.float32)) / 255.0)[None, None, :, :]
        th_out = model(t_in)[0].numpy().T
    diff = float(np.max(np.abs(np_out - th_out)))
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={diff:.5f}', flush=True)
    assert diff < 0.035, f'NumPy parity failed: {diff}'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev-npz', default='/tmp/scorereader_v6/dev_lyric_rows_v6.npz')
    ap.add_argument('--init-pt', default='')
    ap.add_argument('--out', default='/tmp/scorereader_v6/lyricnet_v6.npz')
    ap.add_argument('--save-pt', default='/tmp/scorereader_v6/lyricnet_v6_best.pt')
    ap.add_argument('--epochs', type=int, default=36)
    ap.add_argument('--steps', type=int, default=140)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1.1e-3)
    ap.add_argument('--threads', type=int, default=16)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    rng = random.Random(2035)
    np.random.seed(2035)
    torch.manual_seed(2035)

    fonts = discover_latin_fonts()
    words, hyph = build_lexicon_phrases()
    dev_rows = load_dev_rows_with_sim(Path(args.dev_npz))
    hand_rows = [r for r in dev_rows if r[3] == 'hand_dev']
    other_rows = [r for r in dev_rows if r[3] != 'hand_dev']
    print(f'Loaded {len(dev_rows)} clean H={TARGET_H} *_dev rows v6 ({len(hand_rows)} hand_dev, {len(other_rows)} clean/thick_dev).', flush=True)

    val_synth = [render_synth_line(fonts, words, hyph, random.Random(9500 + i)) for i in range(64)]
    val_hand = [(r[1] if r[1] is not None else r[0], r[2]) for r in hand_rows[::max(1, len(hand_rows) // 130)][:130]]

    model = LyricNetV6Torch()
    if args.init_pt and Path(args.init_pt).exists():
        sd = torch.load(args.init_pt, map_location='cpu', weights_only=True)
        model.load_state_dict(sd, strict=True)
        print(f'Warm-started LyricNet v6 from {args.init_pt}', flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'LyricNetV6Torch params: {n_params / 1e6:.2f}M | H={TARGET_H} | 3-Layer BiGRU(384) | threads={args.threads}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * args.steps,
        pct_start=0.10, div_factor=12.0, final_div_factor=60.0,
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    hand_weights = np.ones(len(hand_rows), dtype=np.float64)
    hand_weights /= hand_weights.sum()

    def _reweight_hard_hand():
        model.eval()
        w_new = np.ones(len(hand_rows), dtype=np.float64)
        pairs_all = [(r[1] if r[1] is not None else r[0], r[2]) for r in hand_rows]
        tot_e = tot_m = 0
        with torch.no_grad():
            for i in range(0, len(pairs_all), 24):
                chunk = pairs_all[i:i + 24]
                x, in_l, _, _, txts = collate_batch(chunk)
                out = model(x).numpy()
                for b_i, txt in enumerate(txts):
                    pred = greedy_decode_ids(out[b_i, :, :int(in_l[b_i])].T)
                    e, m = char_error_rate(pred, txt)
                    tot_e += e
                    tot_m += m
                    cer_i = e / max(1, m)
                    row_sim = hand_rows[i + b_i][5]
                    if row_sim >= 0.50:
                        w_new[i + b_i] = 1.0 + 5.5 * min(1.0, cer_i * 4.0)
        w_new /= w_new.sum()
        print(f'  [Hard-row mining] full hand_dev greedy CER={(tot_e / max(1, tot_m))*100:.2f}% | '
              f'rows_upweighted={(w_new > (1.05 / len(hand_rows))).sum()}/{len(hand_rows)}', flush=True)
        return w_new

    best_score = 999.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        if ep in (11, 17, 23, 29, 33) and hand_rows:
            hand_weights = _reweight_hard_hand()
        real_prob = 0.65 if ep <= 10 else 0.86
        model.train()
        ep_loss = 0.0
        step_i = 0
        while step_i < args.steps:
            n_grp = min(8, args.steps - step_i)
            pool_items = []
            for _ in range(n_grp * args.batch):
                use_real = bool(dev_rows) and (rng.random() < real_prob)
                if use_real:
                    if hand_rows and rng.random() < 0.88:
                        idx_h = int(np.random.choice(len(hand_rows), p=hand_weights))
                        img_b, img_nm, tgt, _, _, _ = hand_rows[idx_h]
                    else:
                        img_b, img_nm, tgt, _, _, _ = rng.choice(other_rows or dev_rows)
                    base = img_nm if (img_nm is not None and rng.random() < 0.55) else img_b
                    aug = augment_v6(base, rng, is_real=True)
                    if (aug.shape[1] // 4) < len(tgt) + 2:
                        aug = cv2.resize(aug, ((len(tgt) + 6) * 4, TARGET_H), interpolation=cv2.INTER_CUBIC)
                    pool_items.append((aug, tgt))
                else:
                    pool_items.append(render_synth_line(fonts, words, hyph, rng))
            pool_items.sort(key=lambda it: it[0].shape[1])
            chunks = [pool_items[k * args.batch:(k + 1) * args.batch] for k in range(n_grp)]
            rng.shuffle(chunks)
            for batch_items in chunks:
                x, in_l, t_ids, t_l, _ = collate_batch(batch_items)
                logits = model(x)
                logp = F.log_softmax(logits, dim=1).permute(2, 0, 1)
                loss = ctc(logp, t_ids, in_l, t_l)
                step_i += 1
                if not torch.isfinite(loss):
                    sched.step()
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())

        dt = time.time() - t0
        if ep % 2 != 0 and ep != args.epochs:
            print(f'Epoch {ep:02d}/{args.epochs} ({dt:5.0f}s) | loss={ep_loss/args.steps:.3f} | lr={sched.get_last_lr()[0]:.5f}', flush=True)
            continue

        model.eval()
        def eval_set(pairs, show_n=0):
            errs = tot = 0
            samples = []
            with torch.no_grad():
                for i in range(0, len(pairs), 16):
                    chunk = pairs[i:i + 16]
                    x, in_l, _, _, txts = collate_batch(chunk)
                    out = model(x).numpy()
                    for b_i, txt in enumerate(txts):
                        pred = greedy_decode_ids(out[b_i, :, :int(in_l[b_i])].T)
                        e, m = char_error_rate(pred, txt)
                        errs += e
                        tot += m
                        if len(samples) < show_n:
                            samples.append((txt, pred))
            return (errs / max(1, tot)) * 100.0, samples

        cer_s, _ = eval_set(val_synth, show_n=0)
        cer_h, samp_h = eval_set(val_hand, show_n=2)
        comb = 0.20 * cer_s + 0.80 * cer_h
        dt = time.time() - t0
        print(f'Epoch {ep:02d}/{args.epochs} ({dt:5.0f}s) | loss={ep_loss/args.steps:.3f} | '
              f'synth_CER={cer_s:5.2f}% | hand_CER={cer_h:5.2f}% | lr={sched.get_last_lr()[0]:.5f}', flush=True)
        if ep in (6, 14, 22, 30, args.epochs):
            for tgt, pr in samp_h[:2]:
                print(f'    [hand]  T: {tgt[:68]!r}  P: {pr[:68]!r}', flush=True)
        if comb < best_score:
            best_score = comb
            export_npz(model, Path(args.out))
            if args.save_pt:
                torch.save(model.state_dict(), args.save_pt)

    print(f'Done LyricNet v6 in {time.time() - t0:.1f}s. Best combined CER={best_score:.2f}%', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
