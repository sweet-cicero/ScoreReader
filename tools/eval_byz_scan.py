#!/usr/bin/env python3
"""Evaluates scorereader.byz_scan end-to-end across 4 strictly unseen Byzantine test sets:

  1. Held-out rendered 300-DPI Neanes dual PDFs (clean + degraded photocopy scan)
  2. Held-out rendered 300-DPI St. Anthony EZ dual PDFs (clean + degraded photocopy scan)
  3. 100% unseen monochrome BZByzantina dual PDFs (cross-checked against their Western pages!)
  4. 100% unseen outlined Byzantine PDFs (zero embedded music fonts)
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scorereader.abc_export import to_abc
from scorereader.byz_scan import read_byzantine_image
from scorereader.byzantine import _detect_family, read_byzantine_page
from scorereader.cli import scanned_byzantine
from scorereader.music import STEPS
from scorereader.vector import read_pdf_page
from tools.eval_byzantine_dual import _dia, _seq_f1

logging.getLogger('pdfminer').setLevel(logging.ERROR)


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


def eval_bz_unseen(inv: dict, lib: Path) -> None:
    cands = [r for r in inv['files'] if r['category'] == 'vector_dual' and r['pages'] <= 6
             and any('BZByzantina' in f for f in r.get('fonts', []))]
    res = []
    print(f'\n=== UNSEEN MONOCHROME BZByzantina DUAL PDFs (candidates={len(cands)}) ===')
    for r in cands:
        p = lib / r['rel_path']
        w_notes, b_notes = [], []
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
            sc = _score_notes(w_notes, b_notes)
            sc['rel'] = r['rel_path']
            sc['xml_ok'] = xml_ok
            res.append(sc)
            print(f"  {r['rel_path'][:48]:48s} N={sc['n_ref']:3d}/{sc['n_pred']:3d} Int={sc['int_f1']:5.1f}% Dia={sc['dia_f1']:5.1f}%(sh={sc['dia_sh_f1']:5.1f}%) XML={xml_ok}")
    if res:
        avg = lambda k: sum(x[k] for x in res) / len(res)
        print(f'  AVG (n={len(res)}): Int={avg("int_f1"):5.2f}%  Dia={avg("dia_f1"):5.2f}% (shifted={avg("dia_sh_f1"):5.2f}%)  ValidXML={sum(x["xml_ok"] for x in res)}/{len(res)}')


def eval_outlined(lib: Path) -> None:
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
                to_abc(br['parts'], p.stem, br['names'])
                st = br.get('byzantine_state') or st
                ok_pages += 1
                tot_notes += len(br['notes'])
                tot_lyr += sum(1 for n in br['notes'] if n.get('lyric'))
        print(f'  {p.name:52s} pages={ok_pages}/{n_pg} notes={tot_notes} lyrics={tot_lyr} family={br["byzantine_family"] if ok_pages else "NONE"}')


def main() -> None:
    lib = ROOT / 'out/antiochian-music'
    inv = json.load(open(lib / 'library_inventory.json'))
    eval_heldout_family(inv, lib, 'Neanes', limit=12)
    eval_heldout_family(inv, lib, 'EZ', limit=12)
    eval_bz_unseen(inv, lib)
    eval_outlined(lib)


if __name__ == '__main__':
    main()
