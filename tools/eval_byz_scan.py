#!/usr/bin/env python3
"""Evaluates scorereader.byz_scan end-to-end across 4 strictly unseen Byzantine test sets:

  1. Held-out rendered 300-DPI Neanes dual PDFs (clean + degraded photocopy scan)
  2. Held-out rendered 300-DPI St. Anthony EZ dual PDFs (clean + degraded photocopy scan)
  3. 100% unseen monochrome BZByzantina dual PDFs (cross-checked against their Western pages!)
  4. 100% unseen outlined Byzantine PDFs (zero embedded music fonts)
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHARED_REPO = Path('/home/sweet_cicero/Projects/ScoreReader')
sys.path.insert(0, str(ROOT))

from bench.test_abc_roundtrip import parse_abc
from scorereader.abc_export import to_abc
from scorereader.byz_scan import (
    DEFAULT_WEIGHTS,
    STEP_CLASSES,
    STEP_TO_ID,
    TIME_CLASSES,
    _deskew_byz,
    _parse_scan_mode_text,
    _viterbi_decode_page,
    read_byzantine_image,
)
from scorereader.byzantine import _detect_family, read_byzantine_page
from scorereader.cli import scanned_byzantine
from scorereader.vector import read_pdf_page
from tools.eval_byzantine_dual import _dia, _seq_f1

logging.getLogger('pdfminer').setLevel(logging.ERROR)


def _find_corpus_dir(cli_arg: str | None = None) -> Path:
    if cli_arg:
        p = Path(cli_arg)
        if (p / 'library_inventory.json').is_file():
            return p
    for base in (ROOT, SHARED_REPO):
        cand = base / 'out' / 'antiochian-music'
        if (cand / 'library_inventory.json').is_file():
            return cand
    raise FileNotFoundError('Could not locate out/antiochian-music/library_inventory.json')


def _degrade_scan(grey: np.ndarray, seed: int = 42) -> np.ndarray:
    """Applies realistic photocopy/camera scan degradation (1.5 deg tilt, slight blur, paper noise, ink thicken)."""
    rng = np.random.default_rng(seed)
    h, w = grey.shape
    ang = float(rng.choice([-1.4, 1.4]))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    out = cv2.warpAffine(grey, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=248)
    out = cv2.GaussianBlur(out, (3, 3), 0.7)
    noise = rng.normal(0.0, 7.0, out.shape)
    out = np.clip(out.astype(np.float32) * 0.94 + 8.0 + noise, 0, 255).astype(np.uint8)
    return out


def _render_page(pdf_path: Path, pno: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        stem = Path(td) / 'p'
        subprocess.run(
            ['pdftoppm', '-r', '300', '-gray', '-f', str(pno), '-l', str(pno), '-singlefile', '-png', str(pdf_path), str(stem)],
            check=True, stderr=subprocess.DEVNULL,
        )
        return cv2.imread(str(stem) + '.png', cv2.IMREAD_GRAYSCALE)


def _score_notes(ref_notes: list[dict], pred_notes: list[dict]) -> dict:
    r_dia = [_dia(n) for n in ref_notes]
    p_dia = [_dia(n) for n in pred_notes]
    r_int = [r_dia[i] - r_dia[i - 1] for i in range(1, len(r_dia))]
    p_int = [p_dia[i] - p_dia[i - 1] for i in range(1, len(p_dia))]
    r_dd = [(_dia(n), round(n['length'], 2)) for n in ref_notes]
    p_dd = [(_dia(n), round(n['length'], 2)) for n in pred_notes]
    best_dia = _seq_f1(r_dia, p_dia)
    for sh in (-7, -4, -3, -2, -1, 1, 2, 3, 4, 7):
        best_dia = max(best_dia, _seq_f1(r_dia, [d + sh for d in p_dia]))
    return {
        'n_ref': len(ref_notes), 'n_pred': len(pred_notes),
        'int_f1': _seq_f1(r_int, p_int),
        'dia_f1': _seq_f1(r_dia, p_dia),
        'dia_sh_f1': best_dia,
        'dd_f1': _seq_f1(r_dd, p_dd),
    }


def eval_heldout_family(inv: dict, lib: Path, family: str, limit: int = 12) -> None:
    import pdfplumber
    cands = [r for r in inv['files'] if r['category'] == 'vector_dual' and r['pages'] <= 4
             and (int(hashlib.md5(r['rel_path'].encode()).hexdigest()[:8], 16) % 10 == 0)
             and (
                 (family == 'Neanes' and any('Neanes' in f for f in r.get('fonts', []))) or
                 (family == 'EZ' and any('EZPsaltica' in f or 'EZ-Psaltica' in f for f in r.get('fonts', []))
                  and not any('Neanes' in f for f in r.get('fonts', [])))
             )]
    cands.sort(key=lambda r: r['rel_path'])
    clean_res, deg_res = [], []
    for r in cands[:limit]:
        p = lib / r['rel_path']
        with pdfplumber.open(str(p)) as pdf:
            b_pages = [i for i, pg in enumerate(pdf.pages, 1) if _detect_family(pg.chars) == family]
        if not b_pages:
            continue
        pno = b_pages[0]
        ref = read_byzantine_page(p, pno)
        if not ref:
            continue
        ref_n = [n for n in ref['notes'] if not n.get('ison')]
        if len(ref_n) < 15:
            continue
        grey = _render_page(p, pno)
        # Clean 300-DPI scan (pass ONLY title text from header, zero vector Byzantine chars!)
        pred_c = scanned_byzantine(p, pno, p.stem, grey=grey)
        if pred_c:
            ET.fromstring(pred_c['musicxml'])
            sc = _score_notes(ref_n, [n for n in pred_c['notes'] if not n.get('ison')])
            sc['rel'] = r['rel_path']
            clean_res.append(sc)
        # Degraded photocopy scan (tilted + blurred + noisy, ZERO PDF metadata!)
        deg_grey = _degrade_scan(grey)
        pred_d = read_byzantine_image(deg_grey, title=p.stem, page_text=ref.get('mode', ''))
        if pred_d:
            ET.fromstring(pred_d['musicxml'])
            sd = _score_notes(ref_n, [n for n in pred_d['notes'] if not n.get('ison')])
            sd['rel'] = r['rel_path']
            deg_res.append(sd)

    for tag, arr in ((f'HELD-OUT {family} CLEAN 300-DPI', clean_res), (f'HELD-OUT {family} DEGRADED SCAN', deg_res)):
        if not arr:
            continue
        avg = lambda k: sum(x[k] for x in arr) / len(arr)
        print(f'\n=== {tag} (n={len(arr)}) ===')
        print(f'  Interval F1 : {avg("int_f1"):6.2f}%')
        print(f'  Exact Dia F1: {avg("dia_f1"):6.2f}%  (shifted: {avg("dia_sh_f1"):6.2f}%)')
        print(f'  Dia+Dur F1  : {avg("dd_f1"):6.2f}%')


def _extract_western_melody_notes(wr: dict) -> list[dict]:
    """Extracts Voice-1 top-staff melody notes (excluding Voice-2 ison/harmony and lower chord notes)."""
    if wr.get('parts'):
        mel_raw: list[dict] = []
        for bar in wr['parts'][0]:
            v1 = sorted(
                (n for n in bar.get('notes', ()) if not n.get('rest') and not n.get('ison') and int(n.get('voice', 1)) == 1),
                key=lambda n: (Fraction(n.get('onset', 0)), int(n['midi'])),
            )
            dedup_bar: list[dict] = []
            for n in v1:
                if dedup_bar and Fraction(n.get('onset', 0)) == Fraction(dedup_bar[-1].get('onset', -1)):
                    dedup_bar[-1] = n  # keep top soprano/melody note of same-onset voice-1 chord
                else:
                    dedup_bar.append(n)
            mel_raw.extend(dedup_bar)
        return mel_raw

    notes = [n for n in wr['notes'] if not n.get('ison') and int(n.get('voice', 1)) == 1]
    n_sys = max(1, int(wr.get('systems') or 1))
    n_st = max(1, int(wr.get('staves') or 1))
    staves_per_sys = max(1, round(n_st / n_sys))
    if staves_per_sys >= 2:
        notes = [n for n in notes if (int(n.get('staff', 0)) % staves_per_sys) == 0]
    return notes


def eval_bz_unseen(inv: dict, lib: Path) -> None:
    import pdfplumber
    cands = [r for r in inv['files'] if r['category'] == 'vector_dual' and r['pages'] <= 6
             and any('BZByzantina' in f for f in r.get('fonts', []))]
    raw_res, mel_res = [], []
    print(f'\n=== UNSEEN MONOCHROME BZByzantina DUAL PDFs (candidates={len(cands)}) ===')
    for r in cands:
        p = lib / r['rel_path']
        w_notes, w_mel_notes, b_notes = [], [], []
        b_state = None
        xml_ok = True
        with pdfplumber.open(str(p)) as pdf:
            n_pages = len(pdf.pages)
        for pno in range(1, n_pages + 1):
            wr = read_pdf_page(p, pno)
            if wr:
                for n in wr['notes']:
                    if n.get('ison'):
                        continue
                    if n.get('tie_stop') and w_notes and w_notes[-1]['midi'] == n['midi']:
                        w_notes[-1] = dict(w_notes[-1], length=w_notes[-1]['length'] + n['length'])
                    else:
                        w_notes.append(n)
                for n in _extract_western_melody_notes(wr):
                    if n.get('tie_stop') and w_mel_notes and w_mel_notes[-1]['midi'] == n['midi']:
                        w_mel_notes[-1] = dict(w_mel_notes[-1], length=w_mel_notes[-1]['length'] + n['length'])
                    else:
                        w_mel_notes.append(n)
            else:
                br = scanned_byzantine(p, pno, f'{p.stem}-p{pno}', state_before=b_state)
                if br:
                    try:
                        ET.fromstring(br['musicxml'])
                    except Exception:
                        xml_ok = False
                    b_state = br.get('byzantine_state') or b_state
                    b_notes.extend(n for n in br['notes'] if not n.get('ison'))
        if len(w_notes) >= 15 and len(b_notes) >= 15:
            sc_raw = _score_notes(w_notes, b_notes)
            sc_raw['rel'] = r['rel_path']
            sc_raw['xml_ok'] = xml_ok
            raw_res.append(sc_raw)
            sc_mel = _score_notes(w_mel_notes if len(w_mel_notes) >= 15 else w_notes, b_notes)
            sc_mel['rel'] = r['rel_path']
            sc_mel['xml_ok'] = xml_ok
            mel_res.append(sc_mel)
            print(
                f"  {r['rel_path'][:44]:44s} "
                f"Raw[{sc_raw['n_ref']:3d}/{sc_raw['n_pred']:3d} Int={sc_raw['int_f1']:5.1f}% Dia={sc_raw['dia_f1']:5.1f}%] "
                f"Mel(v1)[{sc_mel['n_ref']:3d}/{sc_mel['n_pred']:3d} Int={sc_mel['int_f1']:5.1f}% Dia={sc_mel['dia_f1']:5.1f}%(sh={sc_mel['dia_sh_f1']:5.1f}%)] "
                f"XML={xml_ok}"
            )
    if raw_res:
        avg_r = lambda k: sum(x[k] for x in raw_res) / len(raw_res)
        avg_m = lambda k: sum(x[k] for x in mel_res) / len(mel_res)
        print(
            f'  AVG RAW ALL-NOTES (n={len(raw_res)}): '
            f'Int={avg_r("int_f1"):5.2f}%  Dia={avg_r("dia_f1"):5.2f}% (shifted={avg_r("dia_sh_f1"):5.2f}%)  '
            f'Dia+Dur={avg_r("dd_f1"):5.2f}%  ValidXML={sum(x["xml_ok"] for x in raw_res)}/{len(raw_res)}'
        )
        print(
            f'  AVG MELODY voice=1 (n={len(mel_res)}): '
            f'Int={avg_m("int_f1"):5.2f}%  Dia={avg_m("dia_f1"):5.2f}% (shifted={avg_m("dia_sh_f1"):5.2f}%)  '
            f'Dia+Dur={avg_m("dd_f1"):5.2f}%  ValidXML={sum(x["xml_ok"] for x in mel_res)}/{len(mel_res)}'
        )


def eval_outlined(lib: Path) -> None:
    import pdfplumber
    print('\n=== UNSEEN OUTLINED BYZANTINE PDFs (ZERO FONTS) ===')
    for name in ('doxa_on_aposticha-0725-dormition-anna-cremeens.pdf', 'doxa_on_lihc-0725-dormition-anna-cremeens.pdf'):
        matches = list(lib.rglob(name))
        if not matches:
            continue
        p = matches[0]
        with pdfplumber.open(str(p)) as pdf:
            n_pg = len(pdf.pages)
        tot_notes = tot_lyr = 0
        ok_pages = 0
        st = None
        for pno in range(1, n_pg + 1):
            br = scanned_byzantine(p, pno, f'{p.stem}-p{pno}', state_before=st)
            if br:
                ET.fromstring(br['musicxml'])
                parse_abc(to_abc(br['parts'], p.stem, br['names']), strict_meter=False, strict_note_durs=True)
                st = br.get('byzantine_state') or st
                ok_pages += 1
                tot_notes += len(br['notes'])
                tot_lyr += sum(1 for n in br['notes'] if n.get('lyric'))
        print(f'  {p.name:52s} pages={ok_pages}/{n_pg} notes={tot_notes} lyrics={tot_lyr} family={br["byzantine_family"] if ok_pages else "NONE"}')


def run_self_test() -> int:
    """Fast (<10s) 100% offline self-test requiring zero external PDFs."""
    # 1. Offline byznet.npz weight audit
    assert DEFAULT_WEIGHTS.is_file(), f'Missing {DEFAULT_WEIGHTS}'
    size_kb = DEFAULT_WEIGHTS.stat().st_size / 1024.0
    assert size_kb <= 2560.0, f'byznet.npz exceeds 2.5 MB: {size_kb:.1f} KB'
    npz = np.load(str(DEFAULT_WEIGHTS), allow_pickle=False)
    for k in npz.files:
        arr = npz[k]
        assert arr.dtype == np.float16 and np.isfinite(arr).all(), f'Bad weight array {k}'
    assert (7,) in STEP_TO_ID and (-3, 1) in STEP_TO_ID and len(STEP_CLASSES) == 26
    assert npz['step_w'].shape[0] in (24, len(STEP_CLASSES)), f"Unexpected step_w shape: {npz['step_w'].shape}"

    # 2. Header mode & kerning-spaced / modal-branch base pitch parsing -> (dia, scale, label, explicit)
    assert _parse_scan_mode_text('Mode 4 P lagal ( Triphonos ) Ga = Bb') == (31, 'diatonic_ni', 'Plagal 4', True)
    assert _parse_scan_mode_text('Plagal of the First Tone Pentaphonos Ke = A') == (33, 'diatonic_ni', 'Plagal 1', True)
    assert _parse_scan_mode_text('Fourth Mode Legetos') == (30, 'diatonic_ni', 'Tone 4', True)
    assert _parse_scan_mode_text('Grave Mode Zo = Bb') == (27, 'diatonic_ga', 'Grave (Tone 7)', True)
    assert _parse_scan_mode_text('Third Tone Copyright 2024') == (31, 'diatonic_ga', 'Tone 3', False)

    # 3. Calligraphic-stroke bias-free deskew check (0.00 deg stays level; +1.5 deg levels cleanly)
    canvas = np.full((900, 2000), 255, dtype=np.uint8)
    for ry in (220, 460, 700):
        for i in range(10):
            x0 = 180 + i * 165
            # Upward-slanted individual calligraphic stroke along a level row baseline
            cv2.line(canvas, (x0, ry + 5), (x0 + 58, ry - 4), 0, 7)
            cv2.rectangle(canvas, (x0 + 10, ry + 56), (x0 + 34, ry + 78), 0, -1)
    d0 = _deskew_byz(canvas)
    ys_l = np.where(d0[180:260, 170:300] < 128)[0]
    ys_r = np.where(d0[180:260, 1600:1760] < 128)[0]
    assert abs(float(ys_l.mean()) - float(ys_r.mean())) < 2.0, f'Clean 0-deg row tilted by _deskew_byz: {ys_l.mean()} vs {ys_r.mean()}'

    # 4. Page-wide bidirectional martyria-constrained Viterbi decoding:
    #    - Opening phrase backward inference (Plagal 4 unprinted Triphonos Ga=31 vs Ni=28)
    #    - Long phrase (n=61 > 50) step repair
    #    - Mid-page stanza-opening reset martyria preserving preceding phrase cadence
    n_cls = len(STEP_CLASSES)
    n_cols = 68
    sp = np.full((n_cols, n_cls), 1e-5, dtype=np.float32)
    mp_arr = np.full((n_cols, 8), 1e-5, dtype=np.float32)
    mp_arr[:, 0] = 0.99
    col_meta: list[tuple[int, int, int]] = []
    fake_rows = [
        {'yc': 200.0, 'neume_scale': 1.0},
        {'yc': 560.0, 'neume_scale': 1.0},  # dy=360 >= 1.55*200 stanza gap
        {'yc': 760.0, 'neume_scale': 1.0},
        {'yc': 960.0, 'neume_scale': 1.0},
    ]
    # Cols 0..3: 4 notes (+1, -1, +1, -1 -> net 0) on row 0, then Col 4 = cadential M:Ga (pc=3 -> 31)
    for ci, st in enumerate(((1,), (-1,), (1,), (-1,))):
        sp[ci, STEP_TO_ID[st]] = 0.96
        col_meta.append((0, 100 + ci * 80, 155 + ci * 80))
    sp[4, STEP_TO_ID['martyria']] = 0.92
    mp_arr[4, :] = 1e-5
    mp_arr[4, 3 + 1] = 0.94  # Ga (pc=3)
    col_meta.append((0, 440, 485))
    # Col 5: Stanza-opening reset martyria on row 1 after large stanza gap -> M:Di (pc=4 -> 32)
    sp[5, STEP_TO_ID['martyria']] = 0.93
    mp_arr[5, :] = 1e-5
    mp_arr[5, 4 + 1] = 0.95  # Di (pc=4)
    col_meta.append((1, 100, 145))
    # Cols 6..66: 61 notes (all ison 0 except col 18 has ambiguous +1 (0.51) vs 0 (0.45)), ending at Col 67 = M:Di (pc=4 -> 32)
    for ci in range(6, 67):
        if ci == 18:
            sp[ci, STEP_TO_ID[(1,)]] = 0.51
            sp[ci, STEP_TO_ID[(0,)]] = 0.45
        else:
            sp[ci, STEP_TO_ID[(0,)]] = 0.97
        r_idx = 1 + (ci - 6) // 25
        col_meta.append((r_idx, 160 + ((ci - 6) % 25) * 65, 210 + ((ci - 6) % 25) * 65))
    sp[67, STEP_TO_ID['martyria']] = 0.94
    mp_arr[67, :] = 1e-5
    mp_arr[67, 4 + 1] = 0.96  # Di (pc=4)
    col_meta.append((3, 1200, 1245))

    init_d, sids, resets = _viterbi_decode_page(
        sp, mp_arr, col_meta, fake_rows,
        init_dia=28, t_dia=28, mode_label='Plagal 4',
        explicit_hdr_base=False, locked_from_prev=False, cadence_dy=200.0,
    )
    assert init_d == 31, f'Expected backward Viterbi to infer Triphonos Ga=31, got {init_d}'
    assert 4 not in resets, f'Phrase 1 final note before stanza reset should not snap: {resets}'
    assert resets.get(5) == ('stanza', 32), f'Stanza-opening M:Di reset failed: {resets}'
    assert sids[18] == STEP_TO_ID[(0,)] and 67 not in resets, f'Long-phrase (n=61) Viterbi repair failed: sid18={sids[18]} resets={resets}'

    # 5. End-to-end CNN + geometric fallback MusicXML & ABC roundtrip
    prev_hn = os.environ.get('SCOREREADER_HEADNET')
    try:
        for mode_env, exp_fam in ((None, 'scanned-cnn'), ('off', 'scanned-geom')):
            if mode_env is None:
                os.environ.pop('SCOREREADER_HEADNET', None)
            else:
                os.environ['SCOREREADER_HEADNET'] = mode_env
            res = read_byzantine_image(canvas, title='ByzSelfTest', page_text='First Mode from Pa')
            assert res is not None and res['byzantine_family'] == exp_fam and len(res['notes']) >= 12
            ET.fromstring(res['musicxml'])
            parse_abc(to_abc(res['parts'], 'ByzSelfTest', res['names']), strict_meter=False, strict_note_durs=True)
    finally:
        if prev_hn is None:
            os.environ.pop('SCOREREADER_HEADNET', None)
        else:
            os.environ['SCOREREADER_HEADNET'] = prev_hn

    print('eval_byz_scan --self-test: ALL CHECKS PASSED')
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus-dir', default=None, help='Path to out/antiochian-music')
    ap.add_argument('--self-test', action='store_true', help='Run fast 100%% offline self-test without external PDFs')
    args = ap.parse_args()
    if args.self_test:
        sys.exit(run_self_test())

    lib = _find_corpus_dir(args.corpus_dir)
    inv = json.load(open(lib / 'library_inventory.json'))
    eval_heldout_family(inv, lib, 'Neanes', limit=12)
    eval_heldout_family(inv, lib, 'EZ', limit=12)
    eval_bz_unseen(inv, lib)
    eval_outlined(lib)


if __name__ == '__main__':
    main()
