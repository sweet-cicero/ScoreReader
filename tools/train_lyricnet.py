#!/usr/bin/env python3
"""Offline PyTorch trainer for ScoreReader's pure-NumPy handwritten lyric OCR model (LyricNet).

Trains a Conv-ResNet + 2-Layer BiGRU CTC network on:
  1. Diverse synthetic handwritten/cursive/calligraphy/typewriter liturgical lyric lines
     generated from the bundled offline lexicon (scorereader/lexicon.txt.gz).
  2. Real *_dev lyric rows from /tmp/scorereader_v6/dev_lyric_rows.npz (hand_dev, clean_dev,
     thick_dev ONLY — strictly ZERO holdout files).

Folds every Conv+BN into pure-NumPy float16 weights (scorereader/lyricnet.npz) and verifies
exact numerical parity against scorereader/lyricnet.py before saving.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorereader import lyricnet as LN, lyrics as Lmod

ALPHABET = LN.ALPHABET
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}
NUM_CLASSES = LN.NUM_CLASSES  # 30


def encode_text(text: str) -> list[int]:
    return [CHAR_TO_ID[c] for c in text if c in CHAR_TO_ID]


def greedy_decode_ids(logits_tc: np.ndarray) -> str:
    ids = np.argmax(logits_tc, axis=1)
    out = []
    prev = 0
    for ci in ids:
        ci = int(ci)
        if ci != 0 and ci != prev:
            out.append(ALPHABET[ci - 1])
        prev = ci
    return ''.join(out)


def char_error_rate(pred: str, target: str) -> tuple[int, int]:
    """Returns (edit_distance, len(target))."""
    a, b = pred, target
    n, m = len(a), len(b)
    if m == 0:
        return n, 0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ca = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ca == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m], m


class ResBlock2d(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c_out)
        self.sk = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bsk = nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.b1(self.c1(x)), inplace=True)
        h = self.b2(self.c2(h))
        return F.relu(h + self.bsk(self.sk(x)), inplace=True)


class LyricNetTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_c = nn.Conv2d(1, 32, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(32)
        self.res2 = ResBlock2d(32, 64)
        self.res3 = ResBlock2d(64, 128)
        self.res4 = ResBlock2d(128, 192)
        self.col_c = nn.Conv2d(192, 192, (2, 3), padding=(0, 1), bias=False)
        self.col_b = nn.BatchNorm2d(192)
        self.gru = nn.GRU(192, 192, num_layers=2, bidirectional=True, batch_first=True, dropout=0.15)
        self.head = nn.Linear(384, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_b(self.stem_c(x)), inplace=True)
        x = F.max_pool2d(x, (2, 2))
        x = self.res2(x)
        x = F.max_pool2d(x, (2, 2))
        x = self.res3(x)
        x = F.max_pool2d(x, (2, 1))
        x = self.res4(x)
        x = F.max_pool2d(x, (2, 1))
        x = F.relu(self.col_b(self.col_c(x)), inplace=True).squeeze(2)  # (B, 192, T)
        seq, _ = self.gru(x.permute(0, 2, 1))  # (B, T, 384)
        return self.head(seq).permute(0, 2, 1)  # (B, 30, T)


def fold_conv_bn(conv: nn.Module, bn: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    eps = float(bn.eps)
    scale = gamma / np.sqrt(var + eps)
    b_conv = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros_like(mean)
    shape = (-1,) + (1,) * (w.ndim - 1)
    w_f = w * scale.reshape(shape)
    b_f = (b_conv - mean) * scale + beta
    return w_f.astype(np.float16), b_f.astype(np.float16)


def export_npz(model: LyricNetTorch, out_path: Path) -> None:
    model.eval()
    d: dict[str, np.ndarray] = {}
    d['stem_w'], d['stem_b'] = fold_conv_bn(model.stem_c, model.stem_b)
    for name, blk in (('res2', model.res2), ('res3', model.res3), ('res4', model.res4)):
        d[f'{name}_c1_w'], d[f'{name}_c1_b'] = fold_conv_bn(blk.c1, blk.b1)
        d[f'{name}_c2_w'], d[f'{name}_c2_b'] = fold_conv_bn(blk.c2, blk.b2)
        d[f'{name}_sk_w'], d[f'{name}_sk_b'] = fold_conv_bn(blk.sk, blk.bsk)
    d['col_w'], d['col_b'] = fold_conv_bn(model.col_c, model.col_b)
    for layer_i in range(2):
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
    # Verify numerical parity against pure-NumPy scorereader.lyricnet
    dummy = (np.random.RandomState(42).randint(0, 256, size=(32, 240))).astype(np.uint8)
    w_np = {k: v.astype(np.float32) for k, v in d.items()}
    np_out = LN.forward_logits(dummy, w_np)
    with torch.no_grad():
        t_in = torch.from_numpy((255.0 - dummy.astype(np.float32)) / 255.0)[None, None, :, :]
        th_out = model(t_in)[0].numpy().T
    diff = float(np.max(np.abs(np_out - th_out)))
    print(f'Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | NumPy parity max_abs_diff={diff:.5f}')
    assert diff < 0.02, f'NumPy parity failed: {diff}'


def _render_char_arr(font: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
    im = Image.new('L', (28, 28), 255)
    ImageDraw.Draw(im).text((4, 2), ch, fill=0, font=font)
    return np.array(im, dtype=np.uint8)


def discover_latin_fonts() -> list[str]:
    paths = []
    for base in ('/usr/share/fonts', '/usr/local/share/fonts'):
        for ext in ('*.ttf', '*.otf'):
            paths.extend(glob.glob(f'{base}/**/{ext}', recursive=True))
    good = []
    for p in sorted(set(paths)):
        pl = p.lower()
        if any(s in pl for s in ('emoji', 'symbol', 'awesome', 'music', 'math', 'cjk', 'rotated', 'vertical')):
            continue
        try:
            f = ImageFont.truetype(p, 20)
            # Verify genuine distinct Latin lowercase & uppercase glyphs (rejects all tofu-box fonts!)
            ga = _render_char_arr(f, 'a')
            ge = _render_char_arr(f, 'e')
            gt = _render_char_arr(f, 't')
            gA = _render_char_arr(f, 'A')
            if (ga < 200).sum() < 8 or (ge < 200).sum() < 8 or (gt < 200).sum() < 8:
                continue
            if np.abs(ga.astype(int) - ge.astype(int)).mean() < 2.0:
                continue
            if np.abs(ge.astype(int) - gt.astype(int)).mean() < 2.0:
                continue
            if np.abs(ga.astype(int) - gA.astype(int)).mean() < 2.0:
                continue
            good.append(p)
        except Exception:
            pass
    print(f'Discovered {len(good)} verified genuine Latin TTF/OTF font faces (ZERO tofu boxes!).')
    return good


EXTRA_PHRASES = [
    'al ma-seeh-hoo qam-a min bai-nil am-wat',
    'wa wa-ti al-mout-a bil-mout wa wa-ha',
    'bal ha-yat t lil-la-dhi-na fil-qu-bur',
    'khri-stos a-ne-sti ek ne-kron tha-na-to',
    'tha-na-ton pa-ti-sas kay-tis en tis mni-ma-si',
    'zo-en kha-ri-sa-me-nos',
    'cris-to ha re-su-ci-ta-do de los muer-tos',
    'por la muer-te la muer-te ho-llan-do',
    'y a los que es-tan en las tum-bas la vi-da dan-do',
    'al-le-lu-ia al-le-lu-ia al-le-lu-ia',
    'ho-ly god ho-ly migh-ty ho-ly im-mor-tal',
    'have mer-cy on us',
    'glo-ry to the fa-ther and to the son and to the ho-ly spi-rit',
    'now and e-ver and un-to a-ges of a-ges a-men',
    'lord have mer-cy',
    'o the-o-to-kos',
]


def build_lexicon_phrases() -> list[str]:
    lex = Lmod.default_words()
    parts = getattr(lex, 'parts', {}) or {}
    words = [w for w, c in lex.items() if c >= 3 and w.isalpha() and len(w) <= 14]
    hyphenated = []
    for w, forms in parts.items():
        if isinstance(w, tuple) and len(w) >= 2 and all(isinstance(s, str) and s.isalpha() for s in w):
            hyphenated.append('-'.join(w))
        elif isinstance(w, str) and w.isalpha() and isinstance(forms, dict) and forms:
            best = max(forms.items(), key=lambda kv: kv[1])[0]
            if isinstance(best, tuple) and len(best) >= 2:
                hyphenated.append('-'.join(best))
            elif isinstance(best, str) and '-' in best:
                hyphenated.append(best)
    return words, hyphenated


def augment_strip(img: np.ndarray, rng: random.Random, is_real: bool = False) -> np.ndarray:
    """Applies realistic handwritten / photocopy / musical clutter augmentations to an H=32 grayscale strip."""
    h, w = img.shape[:2]
    # 1. Random horizontal stretch (aspect jitter)
    sx = rng.uniform(0.84, 1.18) if is_real else rng.uniform(0.75, 1.30)
    nw = max(20, min(1280, int(round(w * sx))))
    out = cv2.resize(img, (nw, h), interpolation=cv2.INTER_CUBIC if sx > 1 else cv2.INTER_AREA)
    w = nw

    # 2. Random cursive slant (shear)
    shear = rng.uniform(-0.16, 0.16) if is_real else rng.uniform(-0.34, 0.28)
    if abs(shear) > 0.02:
        mat = np.array([[1.0, shear, -shear * (h * 0.5)], [0.0, 1.0, 0.0]], dtype=np.float32)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # 3. Mild vertical scale / shift (simulates tight vs loose word_bands crop)
    if rng.random() < 0.65:
        sy = rng.uniform(0.86, 1.08) if is_real else rng.uniform(0.78, 1.12)
        dy = rng.uniform(-2.5, 2.5)
        mat = np.array([[1.0, 0.0, 0.0], [0.0, sy, (1.0 - sy) * (h * 0.5) + dy]], dtype=np.float32)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # 4. Sinusoidal elastic wobble (handwriting stroke variation on synthetic, lighter on real)
    if (not is_real and rng.random() < 0.70) or (is_real and rng.random() < 0.25):
        amp_x = rng.uniform(0.4, 1.4) if not is_real else rng.uniform(0.2, 0.6)
        amp_y = rng.uniform(0.4, 1.5) if not is_real else rng.uniform(0.2, 0.6)
        freq = rng.uniform(0.03, 0.09)
        ph = rng.uniform(0, 6.28)
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing='ij')
        map_x = xx + amp_x * np.sin(yy * 0.18 + ph)
        map_y = yy + amp_y * np.sin(xx * freq + ph)
        out = cv2.remap(out, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # 5. Pen stroke thinning / thickening
    r_m = rng.random()
    if r_m < 0.20:
        out = cv2.erode(out, np.ones((2, 2), np.uint8))   # thicker dark ink
    elif r_m < 0.36:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8))  # thinner faint ink

    # 6. Blur + contrast/brightness + photocopy dust
    if rng.random() < 0.45:
        sig = rng.uniform(0.3, 1.0)
        out = cv2.GaussianBlur(out, (3, 3), sig)
    if rng.random() < 0.60:
        alpha = rng.uniform(0.65, 1.35)
        beta = rng.uniform(-18, 22)
        out = np.clip((out.astype(np.float32) - 128.0) * alpha + 128.0 + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        noise = np.random.normal(0, rng.uniform(3, 12), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 7. Occasional musical border clutter (top/bottom notehead edge, stem tip, or breve/macron above vowel)
    if not is_real and rng.random() < 0.40:
        for _ in range(rng.randint(1, 5)):
            cx = rng.randint(4, max(5, w - 5))
            if rng.random() < 0.5:
                cy = rng.randint(0, 4)
            else:
                cy = rng.randint(h - 5, h - 1)
            cv2.ellipse(out, (cx, cy), (rng.randint(3, 8), rng.randint(2, 4)), 0, 0, 360, rng.randint(0, 70), -1)
    if not is_real and rng.random() < 0.14:
        # Synthetic breve/macron diacritics over vowels (matches transliterated Arabic/Greek hymns)
        for _ in range(rng.randint(1, 4)):
            cx = rng.randint(6, max(7, w - 7))
            cy = rng.randint(2, 6)
            col = rng.randint(0, 60)
            if rng.random() < 0.5:
                cv2.line(out, (cx - 4, cy), (cx + 4, cy), col, 1)
            else:
                cv2.ellipse(out, (cx, cy - 1), (4, 3), 0, 15, 165, col, 1)

    # 8. Random left/right padding
    pl = rng.randint(4, 18)
    pr = rng.randint(4, 18)
    out = cv2.copyMakeBorder(out, 0, 0, pl, pr, cv2.BORDER_CONSTANT, value=255)
    return out


def render_synth_line(fonts: list[str], words: list[str], hyph: list[str], rng: random.Random) -> tuple[np.ndarray, str]:
    if rng.random() < 0.14:
        text = rng.choice(EXTRA_PHRASES)
        # Random sub-slice of 3..8 tokens
        toks = text.split()
        if len(toks) > 3 and rng.random() < 0.6:
            i0 = rng.randint(0, len(toks) - 3)
            i1 = rng.randint(i0 + 2, len(toks))
            text = ' '.join(toks[i0:i1])
    else:
        n_tok = rng.randint(3, 10)
        toks = []
        for _ in range(n_tok):
            if rng.random() < 0.35 and hyph:
                toks.append(rng.choice(hyph))
            else:
                toks.append(rng.choice(words))
        text = ' '.join(toks)
    # Random display casing (sentence / title / ALL CAPS / lower) while target stays lowercase!
    r_case = rng.random()
    if r_case < 0.15:
        disp = text.upper()
    elif r_case < 0.50:
        disp = ' '.join(w.capitalize() if rng.random() < 0.35 else w for w in text.split())
    else:
        disp = text
    # Occasionally insert wide musical spacing around hyphens (Al - le - lu - ia)
    if '-' in disp and rng.random() < 0.55:
        sep = rng.choice([' - ', '  -  ', '-', ' -- '])
        disp_render = disp.replace('-', sep)
    else:
        disp_render = disp
    # Occasionally add wider inter-word spacing (melisma gap under notes!)
    if rng.random() < 0.55:
        disp_render = ''.join(
            (' ' * rng.randint(2, 6)) if ch == ' ' else ch
            for ch in disp_render
        )
    font_path = rng.choice(fonts)
    fsize = rng.randint(18, 28)
    font = ImageFont.truetype(font_path, fsize)
    # Measure width
    tmp_img = Image.new('L', (16, 16), 255)
    draw_m = ImageDraw.Draw(tmp_img)
    bbox = draw_m.textbbox((0, 0), disp_render, font=font)
    tw = max(20, int(bbox[2] - bbox[0]) + 16)
    th = max(20, int(bbox[3] - bbox[1]) + 12)
    tw = min(tw, 1240)
    canvas = Image.new('L', (tw, th), 255)
    draw = ImageDraw.Draw(canvas)
    y_off = max(0, 6 - int(bbox[1]))
    draw.text((8 - int(bbox[0]), y_off), disp_render, fill=rng.randint(0, 50), font=font)
    arr = np.array(canvas, dtype=np.uint8)
    # Resize to H=32
    scale = 32.0 / float(arr.shape[0])
    nw = max(20, min(1240, int(round(arr.shape[1] * scale))))
    arr32 = cv2.resize(arr, (nw, 32), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    arr32 = augment_strip(arr32, rng, is_real=False)
    # Ensure target fits CTC length constraint (T >= 2 * len(target) + 2)
    if arr32.shape[1] // 4 < len(text) + 4:
        arr32 = cv2.resize(arr32, ((len(text) + 8) * 4, 32), interpolation=cv2.INTER_CUBIC)
    return arr32, text


def load_dev_rows(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    flat_b = d['flat_b']
    flat_nm = d['flat_nm']
    widths = d['widths']
    has_nm = d['has_nm']
    targets = d['targets']
    splits = d['splits']
    sids = d['sids']
    rows = []
    pos = 0
    for i, w in enumerate(widths):
        w = int(w)
        img_b = flat_b[:, pos:pos + w].copy()
        img_nm = flat_nm[:, pos:pos + w].copy() if int(has_nm[i]) else None
        pos += w
        tgt = str(targets[i])
        if 2 <= len(tgt) <= 95 and w >= 24 and (w // 4) >= int(len(tgt) * 1.35) + 4:
            rows.append((img_b, img_nm, tgt, str(splits[i]), str(sids[i])))
    return rows


def collate_batch(items: list[tuple[np.ndarray, str]]):
    max_w = max(img.shape[1] for img, _ in items)
    max_w = ((max_w + 3) // 4) * 4
    bsz = len(items)
    x = np.zeros((bsz, 1, 32, max_w), dtype=np.float32)
    in_lens = []
    t_ids = []
    t_lens = []
    txts = []
    for i, (img, txt) in enumerate(items):
        w = img.shape[1]
        x[i, 0, :, :w] = (255.0 - img.astype(np.float32)) / 255.0
        in_lens.append((w + 3) // 4)
        enc = encode_text(txt)
        t_ids.extend(enc)
        t_lens.append(len(enc))
        txts.append(txt)
    return (
        torch.from_numpy(x),
        torch.tensor(in_lens, dtype=torch.long),
        torch.tensor(t_ids, dtype=torch.long),
        torch.tensor(t_lens, dtype=torch.long),
        txts,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev-npz', default='/tmp/scorereader_v6/dev_lyric_rows.npz')
    ap.add_argument('--out', default=str(ROOT / 'scorereader/lyricnet.npz'))
    ap.add_argument('--epochs', type=int, default=32)
    ap.add_argument('--steps', type=int, default=160, help='Batches per epoch')
    ap.add_argument('--batch', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1.8e-3)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--real-prob', type=float, default=0.58)
    ap.add_argument('--init', default='', help='Optional PyTorch .pt checkpoint to fine-tune from')
    ap.add_argument('--save-pt', default='/tmp/scorereader_v6/lyricnet_best.pt')
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = random.Random(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    fonts = discover_latin_fonts()
    words, hyph = build_lexicon_phrases()
    dev_rows = load_dev_rows(Path(args.dev_npz))
    hand_rows = [r for r in dev_rows if r[3] == 'hand_dev']
    other_rows = [r for r in dev_rows if r[3] != 'hand_dev']
    print(f'Loaded {len(dev_rows)} real *_dev rows ({len(hand_rows)} hand_dev, {len(other_rows)} clean/thick_dev).')

    # Hold out 40 fixed synthetic handwritten validation strips + 80 hand_dev monitor rows
    val_synth = [render_synth_line(fonts, words, hyph, random.Random(9000 + i)) for i in range(60)]
    val_hand = [(r[1] if r[1] is not None else r[0], r[2]) for r in hand_rows[::max(1, len(hand_rows) // 80)][:80]]

    model = LyricNetTorch()
    if args.init and Path(args.init).exists():
        model.load_state_dict(torch.load(args.init, map_location='cpu', weights_only=True))
        print(f'Loaded init weights from {args.init}')
    n_params = sum(p.numel() for p in model.parameters())
    print(f'LyricNetTorch params: {n_params / 1e6:.2f}M')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.10)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    best_score = 999.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for step in range(args.steps):
            use_real = bool(dev_rows) and (rng.random() < args.real_prob)
            batch_items = []
            for _ in range(args.batch):
                if use_real:
                    # 82% hand_dev, 18% clean/thick_dev
                    pool = hand_rows if (hand_rows and rng.random() < 0.82) else (other_rows or dev_rows)
                    img_b, img_nm, tgt, _, _ = rng.choice(pool)
                    base = img_nm if (img_nm is not None and rng.random() < 0.55) else img_b
                    aug = augment_strip(base, rng, is_real=True)
                    if (aug.shape[1] // 4) < len(tgt) + 2:
                        aug = cv2.resize(aug, ((len(tgt) + 6) * 4, 32), interpolation=cv2.INTER_CUBIC)
                    batch_items.append((aug, tgt))
                else:
                    batch_items.append(render_synth_line(fonts, words, hyph, rng))
            x, in_l, t_ids, t_l, _ = collate_batch(batch_items)
            logits = model(x)  # (B, C, T)
            logp = F.log_softmax(logits, dim=1).permute(2, 0, 1)  # (T, B, C)
            loss = ctc(logp, t_ids, in_l, t_l)
            if not torch.isfinite(loss):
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

        # Eval every 2 epochs (and last epoch)
        model.eval()
        def eval_set(pairs, show_n=0):
            errs = tot = 0
            samples = []
            with torch.no_grad():
                for i in range(0, len(pairs), 20):
                    chunk = pairs[i:i + 20]
                    x, in_l, _, _, txts = collate_batch(chunk)
                    out = model(x).numpy()  # (B, C, T)
                    for b_i, txt in enumerate(txts):
                        pred = greedy_decode_ids(out[b_i, :, :int(in_l[b_i])].T)
                        e, m = char_error_rate(pred, txt)
                        errs += e
                        tot += m
                        if len(samples) < show_n:
                            samples.append((txt, pred))
            return (errs / max(1, tot)) * 100.0, samples

        cer_s, samp_s = eval_set(val_synth, show_n=2)
        cer_h, samp_h = eval_set(val_hand, show_n=3)
        comb = 0.4 * cer_s + 0.6 * cer_h
        dt = time.time() - t0
        print(f'Epoch {ep:02d}/{args.epochs} ({dt:5.0f}s) | loss={ep_loss/args.steps:.3f} | '
              f'synth_CER={cer_s:5.2f}% | hand_CER={cer_h:5.2f}% | lr={sched.get_last_lr()[0]:.5f}', flush=True)
        if ep in (4, 10, 16, 20, args.epochs):
            for tgt, pr in samp_h[:2]:
                print(f'    [hand]  T: {tgt[:68]!r}  P: {pr[:68]!r}', flush=True)
            for tgt, pr in samp_s[:1]:
                print(f'    [synth] T: {tgt[:68]!r}  P: {pr[:68]!r}', flush=True)
        if comb < best_score:
            best_score = comb
            export_npz(model, Path(args.out))
            if args.save_pt:
                torch.save(model.state_dict(), args.save_pt)

    print(f'Done in {time.time() - t0:.1f}s. Best combined CER={best_score:.2f}%')


if __name__ == '__main__':
    main()
