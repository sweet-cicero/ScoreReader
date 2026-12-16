#!/usr/bin/env python3
"""Rosetta Stone Cross-Verification of scorereader.byzantine vs scorereader.vector
across Antiochian dual Western+Byzantine PDFs.

Measures:
  - Diatonic Interval F1  (tests neume step & compound decoding)
  - Diatonic Pitch F1     (tests mode signature + martyria anchor)
  - Exact MIDI Pitch F1   (tests fthorai, chromatic/enharmonic scales, accidentals)
  - Pitch + Duration F1   (tests klasma, dipli, gorgon, parestigmene)
  - Valid MusicXML rate   (ET.fromstring)
"""
from __future__ import annotations

import argparse
import bisect
import json
import logging
import multiprocessing as mp
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pdfplumber
from scorereader.byzantine import _detect_family, read_byzantine_page
from scorereader.music import STEPS
from scorereader.vector import read_pdf_page

logging.getLogger('pdfminer').setLevel(logging.ERROR)


def _dia(n: dict) -> int:
    return 7 * int(n['octave']) + STEPS.index(n['step'])


def _seq_f1(a: list, b: list) -> float:
    """Exact Longest Common Subsequence F1 (Hunt-Szymanski, immune to SequenceMatcher greedy/autojunk bugs)."""
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    pos: dict = defaultdict(list)
    for j, x in enumerate(b):
        pos[x].append(j)
    tails: list[int] = []
    for x in a:
        js = pos.get(x)
        if not js:
            continue
        for j in reversed(js):
            idx = bisect.bisect_left(tails, j)
            if idx == len(tails):
                tails.append(j)
            else:
                tails[idx] = j
    return 200.0 * len(tails) / (len(a) + len(b))


def eval_pdf(pdf_path: Path, family: str) -> dict | None:
    w_pages, b_pages = [], []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, p in enumerate(pdf.pages, 1):
            is_b = (_detect_family(p.chars) == family)
            (b_pages if is_b else w_pages).append(i)
    if not w_pages or not b_pages:
        return None

    w_notes = []
    for pno in w_pages:
        wr = read_pdf_page(pdf_path, pno)
        if wr:
            for n in wr['notes']:
                if n.get('ison'):
                    continue
                if n.get('tie_stop') and w_notes and w_notes[-1]['midi'] == n['midi']:
                    w_notes[-1] = dict(w_notes[-1], length=w_notes[-1]['length'] + n['length'])
                else:
                    w_notes.append(n)

    b_notes = []
    state = None
    xml_ok = True
    mode = ''
    for pno in b_pages:
        br = read_byzantine_page(pdf_path, pno, state_before=state)
        if br is None:
            return {'status': 'BYZ_NONE', 'page': pno}
        try:
            ET.fromstring(br['musicxml'])
        except Exception as e:
            xml_ok = False
        state = br.get('byzantine_state')
        mode = mode or br.get('mode', '')
        b_notes.extend(n for n in br['notes'] if not n.get('ison'))

    if len(w_notes) < 10 or len(b_notes) < 10:
        return None

    # Check if Western and Byzantine actually have comparable note counts (skip anthologies where Western has extra hymns)
    ratio = min(len(w_notes), len(b_notes)) / max(len(w_notes), len(b_notes))
    if ratio < 0.60:
        return {'status': 'SKIP_LEN', 'nw': len(w_notes), 'nb': len(b_notes)}

    w_dia = [_dia(n) for n in w_notes]
    b_dia = [_dia(n) for n in b_notes]
    w_int = [w_dia[i] - w_dia[i - 1] for i in range(1, len(w_dia))]
    b_int = [b_dia[i] - b_dia[i - 1] for i in range(1, len(b_dia))]
    w_midi = [n['midi'] for n in w_notes]
    b_midi = [n['midi'] for n in b_notes]
    w_dd = [(_dia(n), round(n['length'], 2)) for n in w_notes]
    b_dd = [(_dia(n), round(n['length'], 2)) for n in b_notes]
    w_md = [(n['midi'], round(n['length'], 2)) for n in w_notes]
    b_md = [(n['midi'], round(n['length'], 2)) for n in b_notes]

    # Also test best constant transposition offset (detects pure octave / starting-pitch shifts!)
    best_dia_shift = 0
    best_dia_f1 = _seq_f1(w_dia, b_dia)
    for sh in (-7, -4, -3, -2, -1, 1, 2, 3, 4, 7):
        f = _seq_f1(w_dia, [d + sh for d in b_dia])
        if f > best_dia_f1 + 5.0:
            best_dia_f1 = f
            best_dia_shift = sh

    return {
        'status': 'OK',
        'xml_ok': xml_ok,
        'mode': mode,
        'nw': len(w_notes), 'nb': len(b_notes),
        'int_f1': _seq_f1(w_int, b_int),
        'dia_f1': _seq_f1(w_dia, b_dia),
        'dia_shift': best_dia_shift,
        'dia_shifted_f1': best_dia_f1,
        'midi_f1': _seq_f1(w_midi, b_midi),
        'dd_f1': _seq_f1(w_dd, b_dd),
        'md_f1': _seq_f1(w_md, b_md),
        'w_head': [(n['step'], n.get('alter', 0), n['octave'], round(n['length'], 2)) for n in w_notes[:10]],
        'b_head': [(n['step'], n.get('alter', 0), n['octave'], round(n['length'], 2)) for n in b_notes[:10]],
    }


def _eval_worker(job: tuple[str, str, str]) -> tuple[str, dict | None]:
    rel, pdf_str, family = job
    return rel, eval_pdf(Path(pdf_str), family)


def run_family(family: str, limit: int = 80, workers: int = 1, all_pages: bool = False):
    inv = json.load(open(ROOT / 'out/antiochian-music/library_inventory.json'))
    cands = [r for r in inv['files'] if r['category'] == 'vector_dual' and (all_pages or r['pages'] <= 4) and (
        (family == 'Neanes' and any('Neanes' in f for f in r.get('fonts', []))) or
        (family == 'EZ' and any('EZPsaltica' in f or 'EZ-Psaltica' in f for f in r.get('fonts', []))
         and not any('Neanes' in f for f in r.get('fonts', [])))
    )]
    cands.sort(key=lambda r: (r['pages'], r['rel_path']))
    selected = cands[:limit] if limit > 0 else cands
    jobs = [(r['rel_path'], str(ROOT / 'out/antiochian-music' / r['rel_path']), family) for r in selected]
    if workers > 1 and len(jobs) > 1:
        with mp.Pool(min(workers, len(jobs))) as pool:
            raw_out = list(pool.map(_eval_worker, jobs, chunksize=4))
    else:
        raw_out = [_eval_worker(j) for j in jobs]
    results = []
    skipped = 0
    byz_none = 0
    for rel, res in raw_out:
        if res is None:
            continue
        if res['status'] == 'BYZ_NONE':
            byz_none += 1
            continue
        if res['status'] == 'SKIP_LEN':
            skipped += 1
            continue
        res['rel'] = rel
        results.append(res)

    if not results:
        print(f'[{family}] No comparable PDFs found!')
        return

    avg = lambda k: sum(x[k] for x in results) / len(results)
    print(f'\n================ ROSETTA CROSS-CHECK: {family} (n={len(results)}, skip_len={skipped}, byz_none={byz_none}) ================')
    print(f'  Valid MusicXML      : {sum(x["xml_ok"] for x in results)}/{len(results)}')
    print(f'  Interval Contour F1 : {avg("int_f1"):6.2f}%')
    print(f'  Exact Diatonic F1   : {avg("dia_f1"):6.2f}%   (shifted: {avg("dia_shifted_f1"):6.2f}%)')
    print(f'  Exact MIDI Pitch F1 : {avg("midi_f1"):6.2f}%')
    print(f'  Dia + Duration F1   : {avg("dd_f1"):6.2f}%')
    print(f'  MIDI + Duration F1  : {avg("md_f1"):6.2f}%')

    # Print 8 best and 10 worst for immediate diagnosis!
    results.sort(key=lambda x: x['md_f1'])
    print('\n  --- 10 LOWEST (DIAGNOSTIC) ---')
    for x in results[:10]:
        print(f"    {x['rel'][:44]:44s} [{x['mode']:12s}] N={x['nw']:3d}/{x['nb']:3d} "
              f"Int={x['int_f1']:5.1f}% Dia={x['dia_f1']:5.1f}%(sh={x['dia_shift']:+d}->{x['dia_shifted_f1']:5.1f}%) "
              f"MIDI={x['midi_f1']:5.1f}% MD={x['md_f1']:5.1f}%")
        print(f"       W: {x['w_head'][:7]}")
        print(f"       B: {x['b_head'][:7]}")
    print('\n  --- 5 HIGHEST ---')
    for x in results[-5:]:
        print(f"    {x['rel'][:44]:44s} [{x['mode']:12s}] N={x['nw']:3d}/{x['nb']:3d} "
              f"Int={x['int_f1']:5.1f}% Dia={x['dia_f1']:5.1f}% MIDI={x['midi_f1']:5.1f}% MD={x['md_f1']:5.1f}%")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=80)
    ap.add_argument('--family', choices=('all', 'Neanes', 'EZ'), default='all')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--all-pages', action='store_true')
    args = ap.parse_args()
    if args.family in ('all', 'Neanes'):
        run_family('Neanes', args.limit, workers=args.workers, all_pages=args.all_pages)
    if args.family in ('all', 'EZ'):
        run_family('EZ', args.limit, workers=args.workers, all_pages=args.all_pages)
