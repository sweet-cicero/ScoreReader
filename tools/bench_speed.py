#!/usr/bin/env python3
"""Stage-by-stage latency profiler and speed benchmark for ScoreReader.

Measures exact wall-clock timing across every pipeline stage:
  - load_render   (PDF -> 300-DPI grayscale via pdftoppm, or PNG load)
  - find_staves   (flat_paper + find_staves + find_systems + lost_staves)
  - clean_page    (dewarp & deskew clean page)
  - read_layers   (read_layers + word_bands, incl. big_holes retry)
  - handdet       (HandDetNet staff-strip extraction + ResNet-FPN + peak decode)
  - notenet       (NoteNet patch extraction + ResNet ensemble)
  - tienet        (TieNet pair patch extraction + ResNet ensemble)
  - classify      (SymNet / SymNet-Hand / StemNet / AccNet / TimeNet)
  - rules_other   (non-neural OMR rules inside read_page)
  - ocr           (Tesseract + LyricNet lyric reading via ocr.read_rows)

Usage:
  python tools/bench_speed.py --self-test
  python tools/bench_speed.py --splits clean,thick,hand --per-split 2
  python tools/bench_speed.py --nn-micro
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHARED_REPO = Path('/home/sweet_cicero/Projects/ScoreReader')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Curated representative dev-split cases (strictly from *_dev.json manifests only).
DEFAULT_DEV_CASES: tuple[tuple[str, str], ...] = (
    ('clean_dev.json', 'nativity-canon-ode-8'),
    ('clean_dev.json', 'nativity-troparion--s3'),
    ('thick_dev.json', 'liturgy-entrance-hymn'),
    ('thick_dev.json', 'trisagion-soroka'),
    ('hand_dev.json', 'orthros-theotokion-t8--s3'),
    ('hand_dev.json', 'palm-hosanna--s3'),
)

ALLOWED_DEV_MANIFESTS: dict[str, str] = {
    'clean': 'clean_dev.json',
    'thick': 'thick_dev.json',
    'hand': 'hand_dev.json',
}


class StageTimer:
    """Thread-safe-enough wall-clock stage accumulator for sequential outer pipeline calls."""

    def __init__(self) -> None:
        self.sec: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.items: dict[str, int] = {}

    def add(self, key: str, dt: float, n_items: int = 0) -> None:
        self.sec[key] = self.sec.get(key, 0.0) + dt
        self.calls[key] = self.calls.get(key, 0) + 1
        if n_items:
            self.items[key] = self.items.get(key, 0) + n_items

    def get(self, key: str) -> float:
        return self.sec.get(key, 0.0)


@contextlib.contextmanager
def instrument_pipeline(timer: StageTimer):
    """Temporarily wraps neural and helper entry points to time each stage cleanly."""
    from scorereader import byz_scan, classify, handdet, lyricnet, notenet, reader, tienet

    saved: list[tuple[Any, str, Any]] = []
    outer_depth = [0]

    def _wrap(mod: Any, attr: str, key: str, item_fn=None, outer: bool = False, load_key: bool = False):
        orig = getattr(mod, attr)
        saved.append((mod, attr, orig))

        def wrapped(*args, **kwargs):
            if outer:
                outer_depth[0] += 1
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t0
                if outer:
                    outer_depth[0] -= 1
                n_it = 0
                if item_fn is not None:
                    try:
                        n_it = int(item_fn(args, kwargs))
                    except Exception:
                        n_it = 0
                timer.add(key, dt, n_it)
                if load_key and outer_depth[0] == 0:
                    timer.add('nn_load_outer', dt)

        setattr(mod, attr, wrapped)

    # Outer neural stages (mutually non-overlapping inside read_page)
    _wrap(handdet, 'detect_page', 'handdet', lambda a, kw: len((a[0] or {}).get('staves') or ()) if a else 0, outer=True)
    _wrap(handdet, 'extract_staff_strip', 'handdet_extract')
    _wrap(handdet, 'forward_heatmaps', 'handdet_forward')
    _wrap(handdet, 'decode_peaks', 'handdet_decode')
    _wrap(handdet, 'load_weights', 'handdet_load', load_key=True)

    _wrap(notenet, 'predict', 'notenet', lambda a, kw: len(a[1]) if len(a) > 1 else 0, outer=True)
    _wrap(notenet, 'extract_patches', 'notenet_extract', lambda a, kw: len(a[1]) if len(a) > 1 else 0)
    _wrap(notenet, 'forward_logits', 'notenet_forward', lambda a, kw: len(a[0]) if a else 0)
    _wrap(notenet, 'load_weights', 'notenet_load', load_key=True)

    _wrap(tienet, 'predict', 'tienet', lambda a, kw: len(a[1]) if len(a) > 1 else 0, outer=True)
    _wrap(tienet, 'extract_pair_patches', 'tienet_extract', lambda a, kw: len(a[1]) if len(a) > 1 else 0)
    _wrap(tienet, 'forward_logits', 'tienet_forward', lambda a, kw: len(a[0]) if a else 0)
    _wrap(tienet, 'load_weights', 'tienet_load', load_key=True)

    _wrap(classify, 'classify_points', 'classify_sym', lambda a, kw: len(a[1]) if len(a) > 1 else 0, outer=True)
    _wrap(classify, 'classify_stems', 'classify_stem', lambda a, kw: len(a[1]) if len(a) > 1 else 0, outer=True)
    _wrap(classify, 'classify_accidentals', 'classify_acc', lambda a, kw: len(a[1]) if len(a) > 1 else 0, outer=True)
    _wrap(classify, 'classify_time_crop', 'classify_time', lambda a, kw: 1, outer=True)
    _wrap(classify, 'load_weights', 'classify_load', load_key=True)

    _wrap(lyricnet, 'read_line', 'lyricnet', lambda a, kw: 1, outer=True)
    _wrap(lyricnet, 'forward_logits', 'lyricnet_forward', lambda a, kw: 1)
    _wrap(lyricnet, 'load_weights', 'lyricnet_load', load_key=True)

    _wrap(byz_scan, '_predict_cnn', 'byznet', lambda a, kw: len(a[0]) if a else 0, outer=True)

    # Catch any big_holes second read_layers() inside reader.read_page()
    _wrap(reader, 'read_layers', 'read_layers_retry')
    _wrap(reader, 'word_bands', 'word_bands_retry')

    try:
        yield timer
    finally:
        for mod, attr, orig in reversed(saved):
            setattr(mod, attr, orig)


def _find_eval_dir() -> Path | None:
    for base in (ROOT, SHARED_REPO):
        cand = base / 'out' / 'eval'
        if (cand / 'clean_dev.json').is_file():
            return cand
    return None


def _load_default_lexicon():
    from scorereader.lyrics import default_words
    return default_words()


def profile_grey_page(
    grey: np.ndarray,
    label: str,
    run_ocr: bool = False,
    lex=None,
    load_render_s: float = 0.0,
) -> tuple[dict[str, Any], dict]:
    """Runs and profiles the full scanned-page pipeline on a grayscale numpy image."""
    from scorereader.layers import read_layers
    from scorereader.page import clean_page, flat_paper
    from scorereader.reader import read_page
    from scorereader.staves import find_staves
    from scorereader.systems import find_systems, lost_staves
    from scorereader.words import word_bands

    timer = StageTimer()
    t_all0 = time.perf_counter()

    t0 = time.perf_counter()
    flat = flat_paper(grey)
    staves = find_staves(flat)
    systems = find_systems(flat, staves) if staves else []
    if staves:
        staves, systems = lost_staves(flat, staves, systems)
    t_staves = time.perf_counter() - t0

    t0 = time.perf_counter()
    clean, places = clean_page(flat, staves, systems) if staves else (flat, [])
    t_clean = time.perf_counter() - t0

    t0 = time.perf_counter()
    layers = None
    if places:
        layers = read_layers(clean, places)
        layers['words'] = word_bands(layers)
    t_layers = time.perf_counter() - t0

    with instrument_pipeline(timer):
        t0 = time.perf_counter()
        result = read_page(clean, places, layers=layers)
        t_read_page = time.perf_counter() - t0

        t_ocr = 0.0
        n_syls = 0
        if run_ocr and result.get('layers'):
            from scorereader.ocr import read_rows
            t0 = time.perf_counter()
            rows = read_rows(result['layers'], 0, lex, {})
            t_ocr = time.perf_counter() - t0
            n_syls = len(rows)

    t_total = load_render_s + (time.perf_counter() - t_all0)

    t_handdet = timer.get('handdet')
    t_notenet = timer.get('notenet')
    t_tienet = timer.get('tienet')
    t_classify = (
        timer.get('classify_sym')
        + timer.get('classify_stem')
        + timer.get('classify_acc')
        + timer.get('classify_time')
    )
    t_layers_retry = timer.get('read_layers_retry') + timer.get('word_bands_retry')
    t_nn_in_read = t_handdet + t_notenet + t_tienet + t_classify
    t_nn_load_outer = timer.get('nn_load_outer')
    t_lyricnet = timer.get('lyricnet')
    t_nn_load = (
        timer.get('handdet_load')
        + timer.get('notenet_load')
        + timer.get('tienet_load')
        + timer.get('classify_load')
        + timer.get('lyricnet_load')
    )
    t_rules_other = max(0.0, t_read_page - t_nn_in_read - t_layers_retry - max(0.0, t_nn_load_outer - timer.get('lyricnet_load')))

    rec: dict[str, Any] = {
        'label': label,
        'staves': len(staves),
        'notes': len(result.get('notes') or ()),
        'rests': len(result.get('rests') or ()),
        'ties': len(result.get('ties') or ()),
        'syllables': n_syls,
        'stages_s': {
            'load_render': round(load_render_s, 4),
            'find_staves': round(t_staves, 4),
            'clean_page': round(t_clean, 4),
            'read_layers': round(t_layers + t_layers_retry, 4),
            'handdet': round(t_handdet, 4),
            'notenet': round(t_notenet, 4),
            'tienet': round(t_tienet, 4),
            'classify': round(t_classify, 4),
            'rules_other': round(t_rules_other, 4),
            'read_page': round(t_read_page, 4),
            'ocr': round(t_ocr, 4),
            'lyricnet': round(t_lyricnet, 4),
            'nn_total': round(t_nn_in_read + t_lyricnet, 4),
            'nn_load': round(t_nn_load, 4),
            'total': round(t_total, 4),
        },
        'sub_s': {
            'handdet_extract': round(timer.get('handdet_extract'), 4),
            'handdet_forward': round(timer.get('handdet_forward'), 4),
            'handdet_decode': round(timer.get('handdet_decode'), 4),
            'handdet_load': round(timer.get('handdet_load'), 4),
            'notenet_extract': round(timer.get('notenet_extract'), 4),
            'notenet_forward': round(timer.get('notenet_forward'), 4),
            'notenet_load': round(timer.get('notenet_load'), 4),
            'tienet_extract': round(timer.get('tienet_extract'), 4),
            'tienet_forward': round(timer.get('tienet_forward'), 4),
            'tienet_load': round(timer.get('tienet_load'), 4),
            'classify_sym': round(timer.get('classify_sym'), 4),
            'classify_stem': round(timer.get('classify_stem'), 4),
            'classify_acc': round(timer.get('classify_acc'), 4),
            'classify_time': round(timer.get('classify_time'), 4),
            'lyricnet_forward': round(timer.get('lyricnet_forward'), 4),
        },
        'items': {
            'handdet_staves': timer.items.get('handdet', 0),
            'notenet_heads': timer.items.get('notenet', 0),
            'tienet_pairs': timer.items.get('tienet', 0),
            'classify_sym_pts': timer.items.get('classify_sym', 0),
            'classify_stems': timer.items.get('classify_stem', 0),
            'classify_accs': timer.items.get('classify_acc', 0),
            'lyricnet_lines': timer.items.get('lyricnet', 0),
        },
    }
    return rec, result


def run_nn_microbench() -> dict[str, Any]:
    """Deterministic microbenchmark of all 6 pure-NumPy neural modules on realistic batch shapes."""
    from scorereader import byz_scan, classify, handdet, lyricnet, notenet, tienet

    rng = np.random.default_rng(12345)
    out: dict[str, Any] = {}

    # 1. NoteNet (all loaded ensemble models, 128 patches of 4x80x80)
    t0 = time.perf_counter()
    w_nn = notenet.load_weights()
    t_load = time.perf_counter() - t0
    if w_nn is not None:
        models = w_nn['_ensemble'] if (isinstance(w_nn, dict) and '_ensemble' in w_nn) else [w_nn]
        in_ch = int(models[0]['stem_w'].shape[1])
        ph = int(round(float(np.asarray(models[0]['patch_h']).flat[0]))) if 'patch_h' in models[0] else notenet.PATCH_H
        pw = int(round(float(np.asarray(models[0]['patch_w']).flat[0]))) if 'patch_w' in models[0] else notenet.PATCH_W
        patches = rng.integers(0, 256, size=(128, in_ch, ph, pw), dtype=np.uint8)
        t0 = time.perf_counter()
        logits_list = [notenet.forward_logits(patches, m) for m in models]
        dt = time.perf_counter() - t0
        out['notenet_128x_ens'] = {
            'n_models': len(models),
            'shape': list(patches.shape),
            'load_s': round(t_load, 4),
            'infer_s': round(dt, 4),
            'mean_kind_logit': round(float(np.mean([l['kind'].mean() for l in logits_list])), 6),
        }

    # 2. HandDet (8 staves of 4x112x960 strips)
    t0 = time.perf_counter()
    w_hd = handdet.load_weights()
    t_load = time.perf_counter() - t0
    if w_hd is not None:
        m_hd = w_hd['_ensemble'][0] if (isinstance(w_hd, dict) and '_ensemble' in w_hd) else w_hd
        in_ch = int(m_hd['stem_w'].shape[1])
        sh = int(round(float(m_hd['strip_h'][0]))) if 'strip_h' in m_hd else handdet.STRIP_H
        strips = [rng.integers(0, 256, size=(in_ch, sh, 960), dtype=np.uint8) for _ in range(8)]
        t0 = time.perf_counter()
        hms = [handdet.forward_heatmaps(s, m_hd) for s in strips]
        dt = time.perf_counter() - t0
        out['handdet_8x_strip'] = {
            'shape': [8, in_ch, sh, 960],
            'load_s': round(t_load, 4),
            'infer_s': round(dt, 4),
            'mean_hm': round(float(np.mean([h.mean() for h in hms])), 6),
        }

    # 3. TieNet (all ensemble models, 64 pairs of 4x64x96)
    t0 = time.perf_counter()
    w_tn = tienet.load_weights()
    t_load = time.perf_counter() - t0
    if w_tn is not None:
        models = w_tn['_ensemble'] if (isinstance(w_tn, dict) and '_ensemble' in w_tn) else [w_tn]
        patches = rng.integers(0, 256, size=(64, 4, tienet.PATCH_H, tienet.PATCH_W), dtype=np.uint8)
        t0 = time.perf_counter()
        logits_list = [tienet.forward_logits(patches, m) for m in models]
        dt = time.perf_counter() - t0
        out['tienet_64x_ens'] = {
            'n_models': len(models),
            'shape': list(patches.shape),
            'load_s': round(t_load, 4),
            'infer_s': round(dt, 4),
            'mean_logit': round(float(np.mean([l.mean() for l in logits_list])), 6),
        }

    # 4. Classify (SymNet, SymNet-Hand, StemNet, AccNet on 128 patches of 3x32x32)
    patches_c = rng.random((128, 3, 32, 32), dtype=np.float32)
    for cname, loader, fn in (
        ('symnet_128', classify.load_weights, classify.predict_patches),
        ('symnet_hand_128', classify.load_hand_weights, classify.predict_patches),
        ('stemnet_128', classify.load_stem_weights, classify._predict_small),
        ('accnet_128', classify.load_acc_weights, classify._predict_small),
    ):
        t0 = time.perf_counter()
        wc = loader()
        t_load = time.perf_counter() - t0
        if wc is not None:
            t0 = time.perf_counter()
            pr = fn(patches_c, wc)
            dt = time.perf_counter() - t0
            out[cname] = {
                'load_s': round(t_load, 4),
                'infer_s': round(dt, 4),
                'mean_p0': round(float(pr[:, 0].mean()), 6),
            }

    # 5. LyricNet (6 lyric rows of 48x1200)
    t0 = time.perf_counter()
    w_ln = lyricnet.load_weights()
    t_load = time.perf_counter() - t0
    if w_ln is not None:
        exp_h = 16 * int(w_ln['col_w'].shape[2])
        crops = [rng.integers(0, 256, size=(exp_h, 1200), dtype=np.uint8) for _ in range(6)]
        t0 = time.perf_counter()
        lgs = [lyricnet.forward_logits(c, w_ln) for c in crops]
        dt = time.perf_counter() - t0
        out['lyricnet_6x_line'] = {
            'shape': [6, exp_h, 1200],
            'load_s': round(t_load, 4),
            'infer_s': round(dt, 4),
            'mean_logit': round(float(np.mean([l.mean() for l in lgs])), 6),
        }

    # 6. ByzNet (128 crops of 48x48)
    t0 = time.perf_counter()
    w_bz = byz_scan._weights()
    t_load = time.perf_counter() - t0
    if w_bz is not None:
        crops = rng.random((128, byz_scan.CROP_SIZE, byz_scan.CROP_SIZE), dtype=np.float32)
        t0 = time.perf_counter()
        sp, tp, mp = byz_scan._predict_cnn(crops, w_bz)
        dt = time.perf_counter() - t0
        out['byznet_128'] = {
            'shape': list(crops.shape),
            'load_s': round(t_load, 4),
            'infer_s': round(dt, 4),
            'mean_step0': round(float(sp[:, 0].mean()), 6),
        }

    return out


def _print_table(records: list[dict[str, Any]]) -> None:
    cols = [
        ('Page', 28),
        ('Load', 6),
        ('Stav', 6),
        ('Cln', 6),
        ('Lay', 6),
        ('HDet', 6),
        ('NNet', 6),
        ('TNet', 6),
        ('Clsf', 6),
        ('Rule', 6),
        ('OCR', 6),
        ('NNTot', 6),
        ('Total', 7),
    ]
    header = ' '.join(f'{name:<{w}}' if i == 0 else f'{name:>{w}}' for i, (name, w) in enumerate(cols))
    sep = '-' * len(header)
    print(header)
    print(sep)
    keys = ('load_render', 'find_staves', 'clean_page', 'read_layers', 'handdet',
            'notenet', 'tienet', 'classify', 'rules_other', 'ocr', 'nn_total', 'total')
    for rec in records:
        s = rec['stages_s']
        name = rec['label'][:28]
        vals = [f'{name:<28}'] + [f'{s[k]:>{cols[i + 1][1]}.2f}' for i, k in enumerate(keys)]
        print(' '.join(vals))
    if len(records) > 1:
        print(sep)
        means = {k: sum(r['stages_s'][k] for r in records) / len(records) for k in keys}
        vals = [f'{"MEAN (" + str(len(records)) + " pages)":<28}'] + [
            f'{means[k]:>{cols[i + 1][1]}.2f}' for i, k in enumerate(keys)
        ]
        print(' '.join(vals))
        totals = {k: sum(r['stages_s'][k] for r in records) for k in keys}
        vals = [f'{"SUM  (" + str(len(records)) + " pages)":<28}'] + [
            f'{totals[k]:>{cols[i + 1][1]}.2f}' for i, k in enumerate(keys)
        ]
        print(' '.join(vals))
    print()
    print('Neural sub-stage details (seconds):')
    for rec in records:
        sub = rec['sub_s']
        it = rec['items']
        print(
            f"  {rec['label']}: "
            f"HDet[ext={sub['handdet_extract']:.2f} fwd={sub['handdet_forward']:.2f} dec={sub['handdet_decode']:.2f} ld={sub['handdet_load']:.2f} st={it['handdet_staves']}] "
            f"NNet[ext={sub['notenet_extract']:.2f} fwd={sub['notenet_forward']:.2f} ld={sub['notenet_load']:.2f} hd={it['notenet_heads']}] "
            f"TNet[ext={sub['tienet_extract']:.2f} fwd={sub['tienet_forward']:.2f} ld={sub['tienet_load']:.2f} pr={it['tienet_pairs']}] "
            f"Clsf[sym={sub['classify_sym']:.2f}({it['classify_sym_pts']}) stm={sub['classify_stem']:.2f}({it['classify_stems']}) acc={sub['classify_acc']:.2f}({it['classify_accs']}) tm={sub['classify_time']:.2f}] "
            f"Lyr[tot={rec['stages_s']['lyricnet']:.2f} fwd={sub['lyricnet_forward']:.2f} ln={it['lyricnet_lines']}]"
        )


def _select_dev_cases(splits: list[str], per_split: int, case_ids: list[str] | None) -> list[tuple[str, dict]]:
    eval_dir = _find_eval_dir()
    if eval_dir is None:
        raise FileNotFoundError('Could not find out/eval/{clean,thick,hand}_dev.json')
    loaded: dict[str, list[dict]] = {}
    for sp in splits:
        fname = ALLOWED_DEV_MANIFESTS.get(sp)
        if not fname:
            raise ValueError(f'Unknown split {sp!r}; allowed: {sorted(ALLOWED_DEV_MANIFESTS)}')
        data = json.loads((eval_dir / fname).read_text(encoding='utf-8'))
        loaded[sp] = data['cases']

    selected: list[tuple[str, dict]] = []
    if case_ids:
        wanted = set(case_ids)
        for sp, cases in loaded.items():
            for c in cases:
                if c['id'] in wanted:
                    selected.append((sp, c))
        return selected

    if splits == ['clean', 'thick', 'hand'] and per_split == 2:
        by_file = {ALLOWED_DEV_MANIFESTS[sp]: (sp, {c['id']: c for c in cases}) for sp, cases in loaded.items()}
        for fname, cid in DEFAULT_DEV_CASES:
            sp, cmap = by_file[fname]
            if cid in cmap:
                selected.append((sp, cmap[cid]))
        if selected:
            return selected

    for sp in splits:
        one_pg = [c for c in loaded[sp] if len(c['pages']) == 1]
        one_pg.sort(key=lambda c: c.get('note_count', 0))
        if not one_pg:
            one_pg = loaded[sp]
        step = max(1, len(one_pg) // max(1, per_split))
        picks = [one_pg[min(len(one_pg) - 1, (i + 1) * step - 1)] for i in range(per_split)]
        for c in picks:
            selected.append((sp, c))
    return selected


def run_self_test() -> int:
    from bench import drawn_check

    t0 = time.perf_counter()
    grey = drawn_check.draw()
    rec, result = profile_grey_page(grey, label='synthetic_drawn', run_ocr=False)
    elapsed = time.perf_counter() - t0

    # Verify drawn_check note and tie correctness
    ok = True
    for number, symbols in enumerate(drawn_check.MUSIC):
        want = [(drawn_check.NAMES[number][place], drawn_check.LENGTHS[kind]) for place, kind in symbols if kind != '|']
        read = [
            (f"{note['step']}{note['octave']}", note['length'])
            for note in sorted((note for note in result['notes'] if note['staff'] == number), key=lambda note: note['x'])
        ]
        if want != read:
            ok = False
            print(f'FAIL drawn_check staff {number + 1}: read={read} want={want}', file=sys.stderr)
    want_ties = sum(kind.endswith('~') for symbols in drawn_check.MUSIC for _, kind in symbols)
    if len(result['ties']) != want_ties:
        ok = False
        print(f'FAIL drawn_check ties: read={len(result["ties"])} want={want_ties}', file=sys.stderr)

    _print_table([rec])
    print(f'Self-test: {"PASS" if ok else "FAIL"} in {elapsed:.2f}s (SCOREREADER_THREADS={os.environ.get("SCOREREADER_THREADS", "auto")})')
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description='Profile and benchmark ScoreReader CPU inference speed.')
    parser.add_argument('--self-test', action='store_true', help='Fast (<10s) self-test on bench/drawn_check.py synthetic page')
    parser.add_argument('--nn-micro', action='store_true', help='Run deterministic neural module microbenchmarks')
    parser.add_argument('--splits', default='clean,thick,hand', help='Comma-separated dev splits (clean,thick,hand)')
    parser.add_argument('--per-split', type=int, default=2, help='Representative pages per split')
    parser.add_argument('--case-ids', default='', help='Comma-separated explicit dev case IDs')
    parser.add_argument('--input', default='', help='Optional single PDF or image path to benchmark')
    parser.add_argument('--page', type=int, default=1, help='Page number when --input is a PDF')
    parser.add_argument('--no-ocr', action='store_true', help='Skip ocr.read_rows stage')
    parser.add_argument('--prewarm', action='store_true', help='Pre-load neural weights before timing pages')
    parser.add_argument('--threads', type=int, default=None, help='Set SCOREREADER_THREADS for this run')
    parser.add_argument('--json', default='', help='Optional path to write JSON benchmark report')
    args = parser.parse_args()

    if args.threads is not None:
        os.environ['SCOREREADER_THREADS'] = str(args.threads)

    if args.self_test:
        return run_self_test()

    report: dict[str, Any] = {
        'env': {
            'SCOREREADER_THREADS': os.environ.get('SCOREREADER_THREADS', 'auto'),
            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS', 'unset'),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', 'unset'),
            'cpu_count': os.cpu_count(),
        }
    }

    if args.nn_micro:
        micro = run_nn_microbench()
        report['nn_micro'] = micro
        print('Neural module microbenchmarks:')
        for name, info in micro.items():
            print(f'  {name:<20} infer={info["infer_s"]:.3f}s  load={info["load_s"]:.3f}s  ({info})')
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2), encoding='utf-8')
        return 0

    if args.prewarm:
        from scorereader import classify, handdet, lyricnet, notenet, tienet
        t0 = time.perf_counter()
        handdet.load_weights()
        notenet.load_weights()
        tienet.load_weights()
        classify.load_weights()
        classify.load_hand_weights()
        classify.load_stem_weights()
        classify.load_acc_weights()
        classify.load_time_weights()
        lyricnet.load_weights()
        prewarm_s = time.perf_counter() - t0
        report['prewarm_s'] = round(prewarm_s, 4)
        print(f'Prewarmed all neural weights in {prewarm_s:.2f}s')

    from scorereader.cli import load as cli_load

    run_ocr = not args.no_ocr
    lex = _load_default_lexicon() if run_ocr else None
    records: list[dict[str, Any]] = []

    if args.input:
        src = Path(args.input)
        t0 = time.perf_counter()
        grey, stem = cli_load(src, args.page)
        t_load = time.perf_counter() - t0
        if grey is None:
            print(f'Failed to load {src} page {args.page}', file=sys.stderr)
            return 1
        rec, _ = profile_grey_page(grey, label=stem, run_ocr=run_ocr, lex=lex, load_render_s=t_load)
        records.append(rec)
    else:
        splits = [s.strip() for s in args.splits.split(',') if s.strip()]
        cids = [s.strip() for s in args.case_ids.split(',') if s.strip()] or None
        cases = _select_dev_cases(splits, args.per_split, cids)
        for sp, case in cases:
            src = Path(case['pdf'])
            pno = int(case['pages'][0])
            if not src.is_file():
                print(f'SKIP missing PDF: {src}', file=sys.stderr)
                continue
            t0 = time.perf_counter()
            grey, _ = cli_load(src, pno)
            t_load = time.perf_counter() - t0
            if grey is None:
                print(f'SKIP unreadable PDF: {src} p{pno}', file=sys.stderr)
                continue
            rec, _ = profile_grey_page(
                grey, label=f'{sp}:{case["id"]}', run_ocr=run_ocr, lex=lex, load_render_s=t_load,
            )
            records.append(rec)

    if not records:
        print('No pages benchmarked!', file=sys.stderr)
        return 1

    _print_table(records)
    report['pages'] = records
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
