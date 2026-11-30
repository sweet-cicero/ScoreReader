#!/usr/bin/env python3
"""Trains the local offline neural symbol classifier (SymNet v2/v3) with PyTorch CPU and exports compact NumPy weights.

Zero cloud dependency, zero holdout leakage:
  - Trains on upgraded multi-style procedural synthetic 19-class music symbols (tools/synth_glyphs.py),
    optional 5-font Verovio SMuFL engraved crops (tools/verovio_synth.py: Leipzig, Bravura, Petaluma,
    Leland, Gootville), and verified real Clean Dev crops (strictly clean_dev.json, never holdout).
  - Uses 6-way spatial pyramid pooling (4 quadrants + center + global max) so SymNet distinguishes
    centered heads/rests from neighboring chords, hanging vs sitting rests, and off-center noise.
  - Folds BatchNorm2d mathematically into Conv2d weights at export for 100% pure NumPy + OpenCV
    inference in scorereader/classify.py with zero PyTorch runtime dependency.
  - Runs 5-fold base-hymn grouped CV on Clean Dev (and 5-fold score-group CV on Verovio 5-font +
    Petaluma crops when provided) to verify honest out-of-group metrics and calibrate temperature T.

Usage:
  $PY tools/train_classifier.py --dev-crops /tmp/scorereader_swarm/dev_crops_v2.npz \
      --verovio-crops /tmp/scorereader_swarm/verovio_synth_crops.npz \
      --out /tmp/scorereader_swarm/symnet_v3.npz --synth-per-class 1200 --cv-epochs 12 --epochs 16
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorereader.classify import load_weights, predict_patches
from tools.synth_glyphs import CLASSES, PATCH_SIZE, synthesize_sample


def pool_spatial_torch(x: torch.Tensor) -> torch.Tensor:
    """Pools 6 spatial descriptors (4 quadrants + center + global max) matching scorereader.classify."""
    h, w = x.shape[2], x.shape[3]
    h2, w2 = h // 2, w // 2
    c0, c1 = (h + 2) // 4, h - (h + 2) // 4
    w0, w1 = (w + 2) // 4, w - (w + 2) // 4
    tl = x[:, :, :h2, :w2].mean(dim=(2, 3))
    tr = x[:, :, :h2, w2:].mean(dim=(2, 3))
    bl = x[:, :, h2:, :w2].mean(dim=(2, 3))
    br = x[:, :, h2:, w2:].mean(dim=(2, 3))
    ctr = x[:, :, c0:c1, w0:w1].mean(dim=(2, 3))
    gmp = x.amax(dim=(2, 3))
    return torch.cat([tl, tr, bl, br, ctr, gmp], dim=1)


class SymNet(nn.Module):
    """Spatial-pooled CNN for 3x32x32 symbol patches: v4 (4-conv ~395 KB) or v5 (5-conv residual ~1.75 MB)."""

    def __init__(self, num_classes: int = len(CLASSES), arch: str = 'v5') -> None:
        super().__init__()
        self.arch = arch
        if arch == 'v5':
            c1, c2, c3, c4, c5, fc = 40, 80, 128, 160, 160, 160
        else:
            c1, c2, c3, c4, c5, fc = 28, 56, 80, 112, 0, 112
        self.c1 = nn.Conv2d(3, c1, 3, padding=1, bias=True)
        self.b1 = nn.BatchNorm2d(c1)
        self.c2 = nn.Conv2d(c1, c2, 3, padding=1, bias=True)
        self.b2 = nn.BatchNorm2d(c2)
        self.c3 = nn.Conv2d(c2, c3, 3, padding=1, bias=True)
        self.b3 = nn.BatchNorm2d(c3)
        self.c4 = nn.Conv2d(c3, c4, 3, padding=1, bias=True)
        self.b4 = nn.BatchNorm2d(c4)
        self.c5 = nn.Conv2d(c4, c5, 3, padding=1, bias=True) if c5 else None
        self.b5 = nn.BatchNorm2d(c5) if c5 else None
        out_c = c5 if c5 else c4
        self.drop = nn.Dropout(0.25 if arch == 'v5' else 0.22)
        self.fc1 = nn.Linear(out_c * 6, fc)
        self.fc2 = nn.Linear(fc, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)   # 16x16
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)   # 8x8
        x = F.max_pool2d(F.relu(self.b3(self.c3(x))), 2)   # 4x4
        x = F.relu(self.b4(self.c4(x)))                    # 4x4
        if self.c5 is not None and self.b5 is not None:
            x = F.relu(x + self.b5(self.c5(x)))            # 4x4 residual refinement
        feat = pool_spatial_torch(x)
        feat = F.relu(self.fc1(self.drop(feat)))
        return self.fc2(feat)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Mathematically folds BatchNorm2d into Conv2d weights and bias for zero-overhead NumPy inference."""
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = conv.bias.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + bn.eps)
    w_folded = w * scale[:, None, None, None]
    b_folded = beta + (b - mean) * scale
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def export_npz(model: SymNet, path: Path, temperature: float = 1.0) -> None:
    """Exports folded weights as float16 arrays (loaded as float32 at runtime) plus class metadata."""
    model.eval()
    arrays: dict[str, np.ndarray] = {
        'classes': np.array(CLASSES),
        'temperature': np.array([temperature], dtype=np.float32),
    }
    convs = [(model.c1, model.b1), (model.c2, model.b2), (model.c3, model.b3), (model.c4, model.b4)]
    if model.c5 is not None and model.b5 is not None:
        convs.append((model.c5, model.b5))
        arrays['res5'] = np.array([1.0], dtype=np.float32)
    for idx, (conv, bn) in enumerate(convs, 1):
        w, b = fold_conv_bn(conv, bn)
        arrays[f'c{idx}w'] = w.astype(np.float16)
        arrays[f'c{idx}b'] = b.astype(np.float32)
    arrays['fc1w'] = model.fc1.weight.detach().cpu().numpy().T.astype(np.float16)
    arrays['fc1b'] = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    arrays['fc2w'] = model.fc2.weight.detach().cpu().numpy().T.astype(np.float16)
    arrays['fc2b'] = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    size_kb = path.stat().st_size / 1024.0
    print(f'Exported SymNet -> {path} ({size_kb:.1f} KB, T={temperature:.3f})', flush=True)


def verify_numpy_parity(model: SymNet, npz_path: Path, temperature: float, sample_x: np.ndarray) -> float:
    """Verifies pure-NumPy inference matches PyTorch folded probabilities within float16 precision."""
    model.eval()
    x_f32 = sample_x[:128].astype(np.float32) / 255.0
    with torch.no_grad():
        logits = model(torch.from_numpy(x_f32)) / max(0.1, float(temperature))
        pt_probs = F.softmax(logits, dim=1).numpy()
    weights = load_weights(str(npz_path))
    assert weights is not None
    np_probs = predict_patches(x_f32, weights)
    max_diff = float(np.max(np.abs(pt_probs - np_probs)))
    print(f'SymNet pure-NumPy parity check (N={len(x_f32)}): max_abs_diff={max_diff:.6f}', flush=True)
    if max_diff > 5e-3:
        raise RuntimeError(f'SymNet NumPy parity error too large: {max_diff:.6f}')
    return max_diff


def augment_batch(x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    """Applies zero-padded shift (+/-2 px, horizontal-only on block rests), ch0 contrast/noise, and ch1/ch2 corruptions."""
    n, c, h, w = x.shape
    padded = F.pad(x, (2, 2, 2, 2), mode='constant', value=0.0)
    shifts_y = torch.randint(0, 5, (n,))
    shifts_x = torch.randint(0, 5, (n,))
    block_mask = ((y == 4) | (y == 5)) if y is not None else torch.zeros(n, dtype=torch.bool)
    if block_mask.any():
        shifts_y[block_mask] = 2
    b_idx = torch.arange(n)[:, None, None, None]
    c_idx = torch.arange(c)[None, :, None, None]
    y_idx = shifts_y[:, None, None, None] + torch.arange(h)[None, None, :, None]
    x_idx = shifts_x[:, None, None, None] + torch.arange(w)[None, None, None, :]
    out = padded[b_idx, c_idx, y_idx, x_idx].clone()
    gain = torch.empty((n, 1, 1), dtype=x.dtype).uniform_(0.78, 1.22)
    bias = torch.empty((n, 1, 1), dtype=x.dtype).uniform_(-0.04, 0.04)
    noise = torch.randn((n, h, w), dtype=x.dtype) * 0.02
    out[:, 0] = torch.clamp(out[:, 0] * gain + bias + noise, 0.0, 1.0)

    if c >= 3:
        # 1. Residual staff fragments in ch1 (bare) from wavy hand-drawn staff lines.
        leak_mask = (torch.rand(n) < 0.12)
        if leak_mask.any():
            idx = torch.nonzero(leak_mask, as_tuple=False).squeeze(1)
            k = len(idx)
            horiz = torch.zeros((k, h, w), dtype=x.dtype)
            for j in range(k):
                x0 = int(torch.randint(0, w // 2 + 1, (1,)))
                x1 = min(w, x0 + int(torch.randint(w // 4, w + 1, (1,))))
                horiz[j, :, x0:x1] = float(torch.empty(1).uniform_(0.35, 1.0))
            out[idx, 1] = torch.clamp(out[idx, 1] + out[idx, 2] * horiz, 0.0, 1.0)

        # 2. Over-stripped thin horizontal strokes in ch1 near staff rows (skip block rests to protect line anchors).
        strip_mask = (torch.rand(n) < 0.12) & (~block_mask)
        if strip_mask.any():
            idx = torch.nonzero(strip_mask, as_tuple=False).squeeze(1)
            for j in idx.tolist():
                staff_rows = torch.nonzero(out[j, 2].mean(dim=1) > 0.15, as_tuple=False).squeeze(1)
                if len(staff_rows):
                    pick = int(staff_rows[int(torch.randint(0, len(staff_rows), (1,)))])
                    y0, y1 = max(0, pick - 1), min(h, pick + 2)
                    atten = float(torch.empty(1).uniform_(0.0, 0.25))
                    out[j, 1, y0:y1, :] *= atten

        # 3. Morphological / dropout jitter on ch1 + independent +-1px vertical shift on ch2 (skip block rests).
        morph_mask = (torch.rand(n) < 0.10)
        if morph_mask.any():
            idx = torch.nonzero(morph_mask, as_tuple=False).squeeze(1)
            ch1_sub = out[idx, 1:2]
            roll = int(torch.randint(0, 3, (1,)))
            if roll == 0:
                ch1_sub = F.max_pool2d(ch1_sub, 3, stride=1, padding=1)
            elif roll == 1:
                ch1_sub = -F.max_pool2d(-ch1_sub, 3, stride=1, padding=1)
            else:
                drop = (torch.rand_like(ch1_sub) > 0.15).to(x.dtype)
                ch1_sub = ch1_sub * drop
            out[idx, 1] = ch1_sub.squeeze(1)

            c2_idx = torch.nonzero(morph_mask & (~block_mask), as_tuple=False).squeeze(1)
            if len(c2_idx):
                ch2_pad = F.pad(out[c2_idx, 2:3], (0, 0, 1, 1), mode='constant', value=0.0)
                dy_c2 = torch.randint(0, 3, (len(c2_idx),))
                for k_i, j in enumerate(c2_idx.tolist()):
                    s2 = int(dy_c2[k_i])
                    out[j, 2] = ch2_pad[k_i, 0, s2:s2 + h, :]
    return out


def generate_synthetic(per_class: int, seed: int = 42, noise_mult: float = 1.50) -> tuple[np.ndarray, np.ndarray]:
    """Generates a synthetic 19-class dataset with balanced hard negatives ('noise')."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    counts = [int(round(per_class * noise_mult)) if c == 'noise' else per_class for c in CLASSES]
    total = sum(counts)
    xs = np.empty((total, 3, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    ys = np.empty(total, dtype=np.int64)
    pos = 0
    for cid, (cls_name, cnt) in enumerate(zip(CLASSES, counts)):
        for _ in range(cnt):
            p = synthesize_sample(cls_name, rng)
            xs[pos] = (p * 255.0).round().astype(np.uint8)
            ys[pos] = cid
            pos += 1
    print(f'Synthesized {len(ys)} patches ({per_class}/class, {counts[CLASSES.index("noise")]} noise) in {time.time() - t0:.1f}s', flush=True)
    return xs, ys


def upsample_train(X: np.ndarray, Y: np.ndarray, target_min: int, seed: int, max_mult: int = 4,
                   noise_cap: int = 0, S: np.ndarray | None = None,
                   head_filled_cap: int = 0, G: np.ndarray | None = None,
                   hand_hollow_cap: int = 2200,
                   P: np.ndarray | None = None, W: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Balances rare classes, caps hand_dev/noise dominance, and returns per-sample loss weights for clean_dev/Verovio."""
    if len(Y) == 0:
        return X, Y, P, W, np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    keep = np.ones(len(Y), dtype=bool)
    if noise_cap > 0:
        nz_id = CLASSES.index('noise')
        nz_m = np.where(Y == nz_id)[0]
        if len(nz_m) > noise_cap:
            drop_nz = rng.choice(nz_m, size=len(nz_m) - noise_cap, replace=False)
            keep[drop_nz] = False
    if head_filled_cap > 0:
        hf_id = CLASSES.index('head_filled')
        if S is not None and len(S) == len(Y):
            hf_m = np.where((Y == hf_id) & (S == 'hand_dev'))[0]
        else:
            hf_m = np.where(Y == hf_id)[0]
        if len(hf_m) > head_filled_cap:
            drop_hf = rng.choice(hf_m, size=len(hf_m) - head_filled_cap, replace=False)
            keep[drop_hf] = False
    if hand_hollow_cap > 0 and S is not None and len(S) == len(Y):
        hh_id = CLASSES.index('head_hollow')
        hh_m = np.where((Y == hh_id) & (S == 'hand_dev'))[0]
        if len(hh_m) > hand_hollow_cap:
            drop_hh = rng.choice(hh_m, size=len(hh_m) - hand_hollow_cap, replace=False)
            keep[drop_hh] = False
    if G is not None and len(G) == len(Y):
        # Drop multi-voice inverted/unanchored Verovio block-rest outliers whose ch2 alignment contradicts hanging/sitting polarity.
        for cid, want_below in ((4, True), (5, False)):
            for idx in np.where(Y == cid)[0]:
                ch2_rows = np.where(X[idx, 2].mean(axis=1) > 40)[0]
                if len(ch2_rows) == 0:
                    keep[idx] = False
                    continue
                ys = np.where((X[idx, 1, :, 10:22] > 90).any(axis=1))[0]
                if len(ys) == 0:
                    continue
                ym = float(ys.mean())
                nearest = float(ch2_rows[np.argmin(np.abs(ch2_rows - ym))])
                if want_below and ym < nearest - 0.5:
                    keep[idx] = False
                elif (not want_below) and ym > nearest + 0.5:
                    keep[idx] = False
    base_idx = np.where(keep)[0]
    sample_w = np.ones(len(Y), dtype=np.float32)
    if S is not None and len(S) == len(Y):
        sample_w[S == 'clean_dev'] = 3.0
        sample_w[(S == 'thick_dev') & np.isin(Y, [1, 2, 4, 5, 6, 7])] = 2.0
    if G is not None and len(G) == len(Y):
        mild_tags = ('_clean', '_bleed', '_faint', '_staff_cuts', '_skew_resample')
        ver_mild_m = np.array([str(g).endswith(mild_tags) for g in G], dtype=bool)
        ver_clean_m = np.array([str(g).endswith('_clean') for g in G], dtype=bool)
        sample_w[ver_mild_m] = 2.0
        sample_w[ver_clean_m] = 3.0
    idxs = [base_idx]
    if target_min > 0:
        for cid in range(len(CLASSES)):
            m = base_idx[Y[base_idx] == cid]
            if 0 < len(m) < target_min:
                extra = rng.choice(m, size=min(target_min - len(m), len(m) * max_mult), replace=True)
                idxs.append(extra)
    chosen = np.concatenate(idxs)
    p_out = P[chosen] if P is not None else None
    w_out = W[chosen] if W is not None else None
    return X[chosen], Y[chosen], p_out, w_out, sample_w[chosen]


def make_group_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assigns each sample to a fold deterministically by group id."""
    uniq = sorted(set(groups.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_map = {g: i % n_folds for i, g in enumerate(uniq)}
    return np.array([fold_map[g] for g in groups], dtype=np.int64)


def fit_model(X_train: np.ndarray, Y_train: np.ndarray, epochs: int, batch_size: int, seed: int,
              X_val: np.ndarray | None = None, Y_val: np.ndarray | None = None,
              P_teacher: np.ndarray | None = None, W_teacher: np.ndarray | None = None,
              SW_train: np.ndarray | None = None,
              teacher_temp: float = 0.70, arch: str = 'v5') -> tuple[SymNet, np.ndarray | None]:
    torch.manual_seed(seed)
    model = SymNet(len(CLASSES), arch=arch)
    sw_arr = SW_train.astype(np.float32) if SW_train is not None else np.ones(len(Y_train), dtype=np.float32)
    sw_arr = sw_arr / max(1e-6, float(sw_arr.mean()))
    counts = np.bincount(Y_train, weights=sw_arr, minlength=len(CLASSES)).astype(np.float32)
    weights = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.22, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    lr = 3.0e-3 if batch_size >= 384 else 2.5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if P_teacher is not None and W_teacher is not None:
        ds = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(Y_train.astype(np.int64)),
            torch.from_numpy(sw_arr),
            torch.from_numpy(P_teacher.astype(np.float32)),
            torch.from_numpy(W_teacher.astype(np.float32)),
        )
    else:
        ds = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(Y_train.astype(np.int64)),
            torch.from_numpy(sw_arr),
        )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    t_div = max(0.1, float(teacher_temp))
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot_loss, n_batches = 0.0, 0
        for batch in loader:
            if len(batch) == 5:
                bx, by, bsw, bp, bw = batch
            else:
                bx, by, bsw = batch
                bp, bw = None, None
            bx = augment_batch(bx.float() / 255.0, by)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            ce = F.cross_entropy(logits, by, weight=weights, label_smoothing=0.01, reduction='none')
            if bp is not None and bw is not None and bool((bw > 0).any()):
                log_q = F.log_softmax(logits / t_div, dim=1)
                kl = -(bp * log_q).sum(dim=1)
                per = (1.0 - bw) * ce + bw * kl
            else:
                per = ce
            loss = (per * bsw).sum() / bsw.sum().clamp_min(1e-6)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1
        sched.step()
        if (ep + 1) % 2 == 0 or ep + 1 == epochs:
            msg = f'  epoch {ep + 1:2d}/{epochs} loss={tot_loss / max(1, n_batches):.4f} ({time.time() - t0:.1f}s)'
            if X_val is not None and len(X_val):
                val_logits = predict_logits(model, X_val)
                acc = float((val_logits.argmax(1) == Y_val).mean())
                msg += f' val_acc={acc:.4f}'
            print(msg, flush=True)

    val_out = predict_logits(model, X_val) if (X_val is not None and len(X_val)) else None
    return model, val_out


def predict_logits(model: SymNet, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            bx = torch.from_numpy(X[i:i + batch_size]).float() / 255.0
            outs.append(model(bx).numpy())
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, len(CLASSES)), np.float32)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fits scalar temperature T minimizing NLL on out-of-fold validation logits."""
    if len(labels) < 50:
        return 1.0
    lt = torch.from_numpy(logits.astype(np.float32))
    yt = torch.from_numpy(labels.astype(np.int64))
    best_t, best_nll = 1.0, float('inf')
    for t in np.linspace(0.45, 2.50, 83):
        nll = float(F.cross_entropy(lt / float(t), yt).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def _print_class_report(title: str, logits: np.ndarray, labels: np.ndarray, class_names: list[str]) -> None:
    preds = logits.argmax(1)
    acc = float((preds == labels).mean())
    print(f'=== {title}: {acc:.4%} ({len(labels)} crops) ===', flush=True)
    for cid in sorted(set(labels.tolist())):
        m = labels == cid
        p = preds == cid
        tp = int((m & p).sum())
        rec = tp / max(1, int(m.sum()))
        prec = tp / max(1, int(p.sum()))
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        print(f'  {class_names[cid]:14s}: rec={rec:7.2%} prec={prec:7.2%} f1={f1:7.2%} ({int(m.sum()):5d} crops)', flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description='Train local offline SymNet v4 classifier.')
    parser.add_argument('--dev-crops', nargs='+', default=None, help='One or more *_dev crops .npz from extract_dev_crops.py')
    parser.add_argument('--verovio-crops', default=None, help='Optional 5-font Verovio crops .npz from verovio_synth.py')
    parser.add_argument('--out', required=True, help='Output .npz path')
    parser.add_argument('--synth-per-class', type=int, default=1400)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--cv-epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--cv-folds', type=int, default=5)
    parser.add_argument('--real-upsample-min', type=int, default=450)
    parser.add_argument('--verovio-upsample-min', type=int, default=350)
    parser.add_argument('--verovio-noise-cap', type=int, default=5500)
    parser.add_argument('--head-filled-cap', type=int, default=4500)
    parser.add_argument('--teacher-npz', default=None, help='Optional clean-domain SymNet teacher .npz for anchor distillation')
    parser.add_argument('--arch', choices=['v4', 'v5'], default='v5', help='Model capacity tier (v4 ~395KB, v5 ~1.75MB)')
    parser.add_argument('--temperature', type=float, default=1.0, help='Calibration temperature used when --cv-folds 0')
    parser.add_argument('--threads', type=int, default=12)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    X_syn, Y_syn = generate_synthetic(args.synth_per_class, seed=42)

    dev_x_list, dev_y_list, dev_g_list, dev_s_list = [], [], [], []
    if args.dev_crops:
        for dp in args.dev_crops:
            if 'holdout' in str(dp).lower() or '_all' in str(dp).lower():
                sys.exit(f'REFUSED: never train SymNet on holdout or combined crops ({dp}).')
            p = Path(dp)
            if p.exists():
                d = np.load(p)
                n_d = len(d['Y'])
                dev_x_list.append(d['X'].astype(np.uint8))
                dev_y_list.append(d['Y'].astype(np.int64))
                dev_g_list.append(d['G'].astype(str))
                if 'S' in d.files:
                    dev_s_list.append(d['S'].astype(str))
                else:
                    dev_s_list.append(np.array(['dev'] * n_d, dtype=str))
    X_dev = np.concatenate(dev_x_list, axis=0) if dev_x_list else np.zeros((0, 3, PATCH_SIZE, PATCH_SIZE), np.uint8)
    Y_dev = np.concatenate(dev_y_list, axis=0) if dev_y_list else np.zeros(0, np.int64)
    G_dev = np.concatenate(dev_g_list, axis=0) if dev_g_list else np.array([], dtype=str)
    S_dev = np.concatenate(dev_s_list, axis=0) if dev_s_list else np.array([], dtype=str)
    if len(Y_dev):
        print(f'Loaded {len(Y_dev)} real Dev crops across {len(set(G_dev))} base hymns (splits={sorted(set(S_dev.tolist()))})', flush=True)

    X_ver = np.zeros((0, 3, PATCH_SIZE, PATCH_SIZE), np.uint8)
    Y_ver = np.zeros(0, np.int64)
    G_ver = np.array([], dtype=str)
    F_ver = np.array([], dtype=str)
    if args.verovio_crops and Path(args.verovio_crops).exists():
        vd = np.load(args.verovio_crops)
        v_classes = [str(c) for c in vd['classes']]
        if v_classes != CLASSES:
            sys.exit(f'Class mismatch in Verovio crops: {v_classes} != {CLASSES}')
        X_ver = vd['X'].astype(np.uint8)
        Y_ver = vd['Y'].astype(np.int64)
        G_ver = vd['G'].astype(str)
        F_ver = vd['F'].astype(str)
        print(f'Loaded {len(Y_ver)} Verovio 5-font crops across {len(set(G_ver))} groups and {sorted(set(F_ver))}', flush=True)

    P_syn = np.zeros((len(Y_syn), len(CLASSES)), dtype=np.float32)
    W_syn = np.zeros(len(Y_syn), dtype=np.float32)
    P_dev = np.zeros((len(Y_dev), len(CLASSES)), dtype=np.float32)
    W_dev = np.zeros(len(Y_dev), dtype=np.float32)
    P_ver = np.zeros((len(Y_ver), len(CLASSES)), dtype=np.float32)
    W_ver = np.zeros(len(Y_ver), dtype=np.float32)
    teacher_temp = 0.70
    if args.teacher_npz:
        if 'holdout' in str(args.teacher_npz).lower() or '_all' in str(args.teacher_npz).lower():
            sys.exit(f'REFUSED: invalid teacher path ({args.teacher_npz}).')
        tw = load_weights(args.teacher_npz)
        if tw is not None:
            teacher_temp = float(tw['temperature'][0]) if 'temperature' in tw else 1.0
            if len(Y_dev):
                P_dev = np.concatenate(
                    [predict_patches(X_dev[i:i + 1024].astype(np.float32) / 255.0, tw) for i in range(0, len(X_dev), 1024)],
                    axis=0,
                )
                agree_dev = (S_dev == 'clean_dev') & (P_dev.argmax(1) == Y_dev)
                W_dev[agree_dev] = 0.65
            if len(Y_ver):
                P_ver = np.concatenate(
                    [predict_patches(X_ver[i:i + 1024].astype(np.float32) / 255.0, tw) for i in range(0, len(X_ver), 1024)],
                    axis=0,
                )
                mild_tags = ('_clean', '_bleed', '_faint', '_staff_cuts', '_skew_resample')
                is_mild = np.array([str(g).endswith(mild_tags) for g in G_ver], dtype=bool)
                agree_ver = is_mild & (P_ver.argmax(1) == Y_ver)
                W_ver[agree_ver] = 0.65
            print(f'Loaded clean-domain teacher {args.teacher_npz} (T={teacher_temp:.3f}): '
                  f'clean_anchors={int((W_dev > 0).sum())}/{len(Y_dev)}, verovio_anchors={int((W_ver > 0).sum())}/{len(Y_ver)}',
                  flush=True)

    temp = float(args.temperature)
    if args.cv_folds >= 2 and len(Y_dev) >= 200:
        dev_folds = make_group_folds(G_dev, args.cv_folds, seed=7)
        ver_folds = make_group_folds(G_ver, args.cv_folds, seed=19) if len(Y_ver) else np.zeros(0, np.int64)
        oof_dev = np.zeros((len(Y_dev), len(CLASSES)), np.float32)
        oof_ver = np.zeros((len(Y_ver), len(CLASSES)), np.float32)

        for f in range(args.cv_folds):
            d_tr = np.where(dev_folds != f)[0]
            d_va = np.where(dev_folds == f)[0]
            X_r_tr, Y_r_tr, P_r_tr, W_r_tr, SW_r_tr = upsample_train(
                X_dev[d_tr], Y_dev[d_tr], args.real_upsample_min, seed=500 + f,
                max_mult=4, S=S_dev[d_tr], head_filled_cap=args.head_filled_cap,
                P=P_dev[d_tr], W=W_dev[d_tr],
            )
            parts_x = [X_syn, X_r_tr]
            parts_y = [Y_syn, Y_r_tr]
            parts_p = [P_syn, P_r_tr]
            parts_w = [W_syn, W_r_tr]
            parts_sw = [np.ones(len(Y_syn), dtype=np.float32), SW_r_tr]
            v_va = np.zeros(0, np.int64)
            if len(Y_ver):
                v_tr = np.where(ver_folds != f)[0]
                v_va = np.where(ver_folds == f)[0]
                X_v_tr, Y_v_tr, P_v_tr, W_v_tr, SW_v_tr = upsample_train(
                    X_ver[v_tr], Y_ver[v_tr], args.verovio_upsample_min,
                    seed=700 + f, max_mult=4, noise_cap=args.verovio_noise_cap,
                    head_filled_cap=0, G=G_ver[v_tr], P=P_ver[v_tr], W=W_ver[v_tr],
                )
                parts_x.append(X_v_tr)
                parts_y.append(Y_v_tr)
                parts_p.append(P_v_tr)
                parts_w.append(W_v_tr)
                parts_sw.append(SW_v_tr)
            X_tr = np.concatenate(parts_x, axis=0)
            Y_tr = np.concatenate(parts_y, axis=0)
            SW_tr = np.concatenate(parts_sw, axis=0)
            P_tr = np.concatenate(parts_p, axis=0) if args.teacher_npz else None
            W_tr = np.concatenate(parts_w, axis=0) if args.teacher_npz else None
            print(f'--- SymNet CV Fold {f + 1}/{args.cv_folds}: train={len(Y_tr)} dev_val={len(d_va)} ver_val={len(v_va)} ---', flush=True)
            model_f, val_logits = fit_model(
                X_tr, Y_tr, args.cv_epochs, args.batch_size, seed=100 + f,
                X_val=X_dev[d_va], Y_val=Y_dev[d_va],
                P_teacher=P_tr, W_teacher=W_tr, SW_train=SW_tr, teacher_temp=teacher_temp, arch=args.arch,
            )
            oof_dev[d_va] = val_logits
            if len(v_va):
                oof_ver[v_va] = predict_logits(model_f, X_ver[v_va])

        clean_mask = (S_dev == 'clean_dev')
        temp = fit_temperature(oof_dev[clean_mask] if clean_mask.sum() >= 200 else oof_dev,
                               Y_dev[clean_mask] if clean_mask.sum() >= 200 else Y_dev)
        _print_class_report(f'SymNet Dev {args.cv_folds}-Fold OOF (calibrated T={temp:.3f})', oof_dev, Y_dev, CLASSES)
        for sp_name in sorted(set(S_dev.tolist())):
            sm = S_dev == sp_name
            sacc = float((oof_dev[sm].argmax(1) == Y_dev[sm]).mean())
            print(f'  split {sp_name:10s}: {sacc:7.2%} ({int(sm.sum()):5d} crops)', flush=True)
        if len(Y_ver):
            _print_class_report(f'SymNet Verovio 5-Font {args.cv_folds}-Fold Group OOF', oof_ver, Y_ver, CLASSES)
            for font in sorted(set(F_ver.tolist())):
                fm = F_ver == font
                facc = float((oof_ver[fm].argmax(1) == Y_ver[fm]).mean())
                print(f'  font {font:10s}: {facc:7.2%} ({int(fm.sum()):5d} crops)', flush=True)

    print('--- Training final SymNet on Synthetic + Verovio 5-Font + Clean Dev (ZERO holdout crops) ---', flush=True)
    parts_x = [X_syn]
    parts_y = [Y_syn]
    parts_p = [P_syn]
    parts_w = [W_syn]
    parts_sw = [np.ones(len(Y_syn), dtype=np.float32)]
    if len(Y_dev):
        X_r_all, Y_r_all, P_r_all, W_r_all, SW_r_all = upsample_train(
            X_dev, Y_dev, args.real_upsample_min, seed=2026, max_mult=4, S=S_dev,
            head_filled_cap=args.head_filled_cap, P=P_dev, W=W_dev,
        )
        parts_x.append(X_r_all)
        parts_y.append(Y_r_all)
        parts_p.append(P_r_all)
        parts_w.append(W_r_all)
        parts_sw.append(SW_r_all)
    if len(Y_ver):
        X_v_all, Y_v_all, P_v_all, W_v_all, SW_v_all = upsample_train(
            X_ver, Y_ver, args.verovio_upsample_min,
            seed=2027, max_mult=4, noise_cap=args.verovio_noise_cap,
            head_filled_cap=0, G=G_ver, P=P_ver, W=W_ver,
        )
        parts_x.append(X_v_all)
        parts_y.append(Y_v_all)
        parts_p.append(P_v_all)
        parts_w.append(W_v_all)
        parts_sw.append(SW_v_all)
    X_all = np.concatenate(parts_x, axis=0)
    Y_all = np.concatenate(parts_y, axis=0)
    SW_all = np.concatenate(parts_sw, axis=0)
    P_all = np.concatenate(parts_p, axis=0) if args.teacher_npz else None
    W_all = np.concatenate(parts_w, axis=0) if args.teacher_npz else None
    final_model, _ = fit_model(
        X_all, Y_all, args.epochs, args.batch_size, seed=2026,
        P_teacher=P_all, W_teacher=W_all, SW_train=SW_all, teacher_temp=teacher_temp, arch=args.arch,
    )
    out_path = Path(args.out)
    export_npz(final_model, out_path, temperature=temp)
    verify_numpy_parity(final_model, out_path, temp, X_dev if len(X_dev) >= 128 else X_syn)
    return 0


if __name__ == '__main__':
    sys.exit(main())
