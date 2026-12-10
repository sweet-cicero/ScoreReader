#!/usr/bin/env python3
"""Full-corpus sweep of scorereader.byzantine across ALL Antiochian Byzantine & Dual PDFs.

Verifies zero crashes, valid MusicXML (ET.fromstring), note/lyric/ison extraction counts,
and reports any failed or skipped Neanes/EZ pages.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pdfplumber
from scorereader.byzantine import _detect_family, read_byzantine_page

logging.getLogger('pdfminer').setLevel(logging.ERROR)


def audit_one(rel_path: str) -> dict:
    pdf_path = ROOT / 'out/antiochian-music' / rel_path
    out = {
        'rel_path': rel_path, 'family': None, 'byz_pages': 0,
        'read_ok': 0, 'read_none': 0, 'read_err': 0, 'xml_bad': 0,
        'notes': 0, 'lyrics': 0, 'ison': 0, 'errors': [], 'none_pages': [],
    }
    try:
        b_pages = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for i, p in enumerate(pdf.pages, 1):
                fam = _detect_family(p.chars)
                if fam:
                    b_pages.append((i, fam))
                    if out['family'] is None:
                        out['family'] = fam
        out['byz_pages'] = len(b_pages)
        state = None
        for pno, fam in b_pages:
            try:
                res = read_byzantine_page(pdf_path, pno, state_before=state)
                if res is None:
                    out['read_none'] += 1
                    out['none_pages'].append(f'p{pno}({fam})')
                    continue
                ET.fromstring(res['musicxml'])
                out['read_ok'] += 1
                state = res.get('byzantine_state')
                for n in res['notes']:
                    if n.get('ison'):
                        out['ison'] += 1
                    else:
                        out['notes'] += 1
                        if n.get('lyric'):
                            out['lyrics'] += 1
            except Exception as exc:
                out['read_err'] += 1
                out['errors'].append(f'p{pno}:{type(exc).__name__}:{exc}')
    except Exception as exc:
        out['read_err'] += 1
        out['errors'].append(f'open:{type(exc).__name__}:{exc}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    inv = json.load(open(ROOT / 'out/antiochian-music/library_inventory.json'))
    targets = [
        r['rel_path'] for r in inv['files']
        if r['category'] in ('vector_dual', 'vector_byzantine')
        or any('Neanes' in f for f in r.get('fonts', []))
    ]
    print(f'Auditing {len(targets)} Antiochian Byzantine/Dual PDFs with scorereader.byzantine (workers={args.workers})...')
    t0 = time.time()

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(audit_one, targets, chunksize=8), 1):
            rows.append(res)
            if i % 500 == 0 or i == len(targets):
                ok_p = sum(r['read_ok'] for r in rows)
                none_p = sum(r['read_none'] for r in rows)
                err_p = sum(r['read_err'] for r in rows)
                print(f'  [{i}/{len(targets)}] ok_pages={ok_p} none_pages={none_p} err_pages={err_p} ({time.time()-t0:.0f}s)', flush=True)

    with_b = [r for r in rows if r['byz_pages'] > 0]
    clean_pdfs = [r for r in with_b if r['read_none'] == 0 and r['read_err'] == 0 and r['xml_bad'] == 0]
    fam_cnt = Counter(r['family'] for r in with_b)
    tot_pages = sum(r['byz_pages'] for r in with_b)
    ok_pages = sum(r['read_ok'] for r in with_b)
    none_pages = sum(r['read_none'] for r in with_b)
    err_pages = sum(r['read_err'] for r in with_b)
    bad_xml = sum(r['xml_bad'] for r in with_b)
    tot_notes = sum(r['notes'] for r in with_b)
    tot_lyrics = sum(r['lyrics'] for r in with_b)
    tot_ison = sum(r['ison'] for r in with_b)

    print(f'\n=== ANTIOCHIAN BYZANTINE VECTOR AUDIT ({len(targets)} PDFs in {time.time()-t0:.1f}s) ===')
    print(f'  PDFs with Neanes/EZ pages : {len(with_b)} (by family: {dict(fam_cnt)})')
    print(f'  100% clean PDFs           : {len(clean_pdfs)}/{len(with_b)} ({100*len(clean_pdfs)/max(1,len(with_b)):.2f}%)')
    print(f'  Byzantine pages           : {tot_pages} | OK={ok_pages} ({100*ok_pages/max(1,tot_pages):.2f}%) | None={none_pages} | Err={err_pages} | BadXML={bad_xml}')
    print(f'  Totals extracted          : notes={tot_notes:,} | lyrics={tot_lyrics:,} | ison_notes={tot_ison:,}')

    problems = [r for r in with_b if r['read_none'] > 0 or r['read_err'] > 0 or r['xml_bad'] > 0]
    if problems:
        print(f'\n--- Problem PDFs ({len(problems)}) ---')
        for r in problems[:25]:
            print(f"  {r['rel_path']}: ok={r['read_ok']} none={r['none_pages']} err={r['errors']}")

    out_path = ROOT / 'out/antiochian-music/byzantine_vector_audit.json'
    out_path.write_text(json.dumps({
        'summary': {
            'targets': len(targets), 'pdfs_with_byz': len(with_b), 'families': dict(fam_cnt),
            'pdfs_100': len(clean_pdfs), 'byz_pages': tot_pages, 'read_ok': ok_pages,
            'read_none': none_pages, 'read_err': err_pages, 'xml_bad': bad_xml,
            'total_notes': tot_notes, 'total_lyrics': tot_lyrics, 'total_ison': tot_ison,
        },
        'problems': problems,
    }, indent=2))
    print(f'Wrote report -> {out_path}')


if __name__ == '__main__':
    main()
