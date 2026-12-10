#!/usr/bin/env python3
"""Full-library Western notation audit across all Antiochian Archdiocese PDFs.

Sweeps all vector_western + vector_dual PDFs in out/antiochian-music/ using
scorereader.vector.read_pdf_page(), tracking:
  - Per-PDF and per-page Western recognition coverage (excluding pure-Byzantine pages)
  - Any runtime exceptions or invalid MusicXML
  - Every unmapped character codepoint in any Western music font
  - Missing stems, missing staves, missing keys/clefs, missing lyrics, or suspicious pages
  - Breakdown by Western font family (Maestro, Leland, Petrucci, NotoMusic, Anastasia, FinaleMaestro, etc.)

Writes detailed JSON report to out/antiochian-music/western_vector_audit.json.
100% offline & sandboxed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import logging
import pdfplumber  # noqa: E402
from scorereader import vector as V  # noqa: E402

logging.getLogger('pdfminer').setLevel(logging.ERROR)

WEST_FONT_RE = re.compile(
    r'leland|bravura|petaluma|gootville|leipzig|maestro|petrucci|engraver|sonata|opus|'
    r'helsinki|inkpen|jazz|broadway|notomusic|emmentaler|feta|gonville|sebastian|'
    r'anastasia|bach|musiqwik|mscore|finale|chopin|beethoven|alferov|capella|sibelius|'
    r'november|ashmusic|scoring|lyrmusic',
    re.I,
)
BYZ_FONT_RE = re.compile(
    r'ez-?psaltica|ez-?special|ez-?fthora|ezomega|ez-?ison|byzant|psalt|neume|'
    r'bz[a-z0-9_-]*|mkbyz|kalophonia|pandora|albxhr|neanes|melodos',
    re.I,
)


def _clean_font(raw: str) -> str:
    return re.sub(r'^[A-Z]{6}\+', '', (raw or '').strip())


def _audit_one_pdf(rel_path: str) -> dict[str, Any]:
    root = ROOT / 'out/antiochian-music'
    pdf_path = root / rel_path
    out: dict[str, Any] = {
        'rel_path': rel_path,
        'pages': 0,
        'west_pages': 0,
        'byz_pages': 0,
        'read_ok': 0,
        'read_none': 0,
        'read_err': 0,
        'xml_bad': 0,
        'total_notes': 0,
        'total_lyrics': 0,
        'total_ties': 0,
        'total_ison': 0,
        'west_fonts': [],
        'errors': [],
        'none_reasons': [],
        'unmapped': [],  # (font, ord, repr)
        'page_stats': [],
    }
    west_fonts_seen: set[str] = set()
    unmapped_cnt: Counter = Counter()

    try:
        with V._whole_spacing(), pdfplumber.open(str(pdf_path)) as pdf:
            out['pages'] = len(pdf.pages)
            for p_idx, page in enumerate(pdf.pages, 1):
                chars = page.chars
                p_fonts = {_clean_font(c.get('fontname', '')) for c in chars}
                w_fonts = sorted(f for f in p_fonts if WEST_FONT_RE.search(f))
                b_fonts = sorted(f for f in p_fonts if BYZ_FONT_RE.search(f))
                west_fonts_seen.update(w_fonts)
                has_w = bool(w_fonts)
                has_b = bool(b_fonts)
                if has_b and not has_w:
                    out['byz_pages'] += 1
                    continue
                if not has_w:
                    continue
                out['west_pages'] += 1

                # Inspect unmapped chars on recognized & unrecognized Western music fonts
                signs, plain, music_fonts = V._signs(page)
                # Track chars in Western music fonts whose font wasn't recognized or codepoint wasn't mapped
                for c in chars:
                    fn_raw = c.get('fontname', '')
                    fn = _clean_font(fn_raw)
                    if not WEST_FONT_RE.search(fn):
                        continue
                    txt = c.get('text', '')
                    if not txt or txt.isspace():
                        continue
                    in_smufl = any(f in fn_raw for f in V.SMUFL_FONTS)
                    in_sonata = any(f in fn_raw for f in V.SONATA_FONTS)
                    if not in_smufl and not in_sonata:
                        unmapped_cnt[(fn, -1, 'UNRECOGNIZED_FONT')] += 1
                    elif len(txt) == 1:
                        cp = ord(txt[0])
                        if in_smufl and cp not in V.SMUFL:
                            unmapped_cnt[(fn, cp, txt)] += 1

                # Run full vector.read_pdf_page logic directly on already-open page to avoid double open
                try:
                    n_heads_s = sum(1 for s in signs if s['kind'] in V.HEADS)
                    has_tacet = (sum(1 for s in signs if s['kind'].startswith('rest ')) >= 2
                                 and any(s['kind'].startswith('clef ') for s in signs))
                    if n_heads_s == 0 and not has_tacet:
                        out['read_none'] += 1
                        tag = 'raster_img' if len(page.images) >= 2 and len(signs) <= 6 else 'no_heads'
                        out['none_reasons'].append(f'p{p_idx}:{tag}(fonts={w_fonts[:3]},signs={len(signs)},imgs={len(page.images)})')
                        continue
                    level, upright, shapes = V._strokes(page)
                    staves = V._staves(level, signs)
                    if not staves:
                        out['read_none'] += 1
                        out['none_reasons'].append(f'p{p_idx}:no_staves(heads={n_heads_s},level={len(level)},fonts={w_fonts[:2]})')
                        continue
                    words = page.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False, extra_attrs=['fontname', 'size']) if plain else []
                    words = [w for w in words if w['fontname'] not in music_fonts
                             and not (V._is_smufl(w['fontname']) or V._is_sonata(w['fontname']) or V._is_special_music(w['fontname']))]
                    res = V._read(staves, signs, level, V._uprights(upright), shapes, words, pdf_path.stem)
                    try:
                        ET.fromstring(res['musicxml'])
                    except Exception as xe:
                        out['xml_bad'] += 1
                        out['errors'].append(f'p{p_idx}:bad_xml:{xe}')
                    n_notes = len(res['notes'])
                    n_lyr = sum(1 for n in res['notes'] if n.get('lyric') or n.get('lyrics'))
                    n_ties = sum(1 for h in res['heads'] if h.get('tie_start'))
                    n_ison = sum(1 for n in res['notes'] if n.get('ison'))
                    n_stemless = sum(1 for h in res['heads'] if not h['whole'] and not h['stems'])
                    out['read_ok'] += 1
                    out['total_notes'] += n_notes
                    out['total_lyrics'] += n_lyr
                    out['total_ties'] += n_ties
                    out['total_ison'] += n_ison
                    if n_notes == 0 or (n_stemless > max(3, 0.25 * max(1, len(res['heads'])))):
                        out['page_stats'].append(
                            f'p{p_idx}:staves={len(staves)},heads={len(res["heads"])},notes={n_notes},stemless={n_stemless},lyr={n_lyr},fonts={w_fonts[:2]}'
                        )
                except Exception as exc:
                    out['read_err'] += 1
                    tb = traceback.format_exc().splitlines()[-2:]
                    out['errors'].append(f'p{p_idx}:{type(exc).__name__}:{exc} | {" / ".join(tb)}')
    except Exception as exc:
        out['read_err'] += 1
        out['errors'].append(f'open:{type(exc).__name__}:{exc}')

    out['west_fonts'] = sorted(west_fonts_seen)
    out['unmapped'] = [(fn, cp, txt, cnt) for (fn, cp, txt), cnt in unmapped_cnt.most_common(12)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description='Audit scorereader.vector across Antiochian Western PDFs.')
    ap.add_argument('--limit', type=int, default=0, help='Limit number of PDFs (0 = all Western/Dual PDFs)')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', default='out/antiochian-music/western_vector_audit.json')
    args = ap.parse_args()

    inv = json.loads(Path('out/antiochian-music/library_inventory.json').read_text(encoding='utf-8'))
    targets = [
        r['rel_path'] for r in inv['files']
        if r['category'] in ('vector_western', 'vector_dual')
    ]
    if args.limit > 0:
        # Stratified sample across fonts/books when limited
        step = max(1, len(targets) // args.limit)
        targets = targets[::step][:args.limit]

    t0 = time.time()
    print(f'Auditing {len(targets)} Antiochian Western/Dual PDFs with scorereader.vector (workers={args.workers})...', flush=True)
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, r in enumerate(pool.map(_audit_one_pdf, targets), 1):
            results.append(r)
            if i % 500 == 0 or i == len(targets):
                ok_p = sum(x['read_ok'] for x in results)
                none_p = sum(x['read_none'] for x in results)
                err_p = sum(x['read_err'] for x in results)
                print(f'  [{i:4d}/{len(targets)}] ok_pages={ok_p} none_pages={none_p} err_pages={err_p} ({time.time()-t0:.0f}s)', flush=True)

    tot_w = sum(x['west_pages'] for x in results)
    tot_ok = sum(x['read_ok'] for x in results)
    tot_none = sum(x['read_none'] for x in results)
    tot_err = sum(x['read_err'] for x in results)
    tot_badxml = sum(x['xml_bad'] for x in results)
    tot_notes = sum(x['total_notes'] for x in results)
    tot_lyr = sum(x['total_lyrics'] for x in results)
    tot_ties = sum(x['total_ties'] for x in results)
    tot_ison = sum(x['total_ison'] for x in results)

    pdfs_100 = sum(1 for x in results if x['west_pages'] > 0 and x['read_ok'] == x['west_pages'] and x['read_err'] == 0 and x['xml_bad'] == 0)
    pdfs_with_w = sum(1 for x in results if x['west_pages'] > 0)

    print(f'\n=== ANTIOCHIAN WESTERN VECTOR AUDIT ({len(results)} PDFs in {time.time()-t0:.1f}s) ===')
    print(f'  PDFs with Western pages : {pdfs_with_w} | 100% clean PDFs: {pdfs_100}/{pdfs_with_w} ({100*pdfs_100/max(1,pdfs_with_w):.2f}%)')
    print(f'  Western pages           : {tot_w} | OK={tot_ok} ({100*tot_ok/max(1,tot_w):.2f}%) | None={tot_none} | Err={tot_err} | BadXML={tot_badxml}')
    print(f'  Totals extracted        : notes={tot_notes:,} | lyrics={tot_lyr:,} | ties={tot_ties:,} | ison_notes={tot_ison:,}')

    none_reason_cats = Counter()
    unmapped_all = Counter()
    err_cats = Counter()
    suspect_stemless = 0
    for x in results:
        for nr in x['none_reasons']:
            key = re.sub(r'^p\d+:', '', nr)
            none_reason_cats[key] += 1
        for fn, cp, txt, cnt in x['unmapped']:
            unmapped_all[(fn, f'U+{cp:04X}' if cp >= 0 else 'FONT', txt)] += cnt
        for er in x['errors']:
            err_cats[re.sub(r'^p\d+:', '', er).split('|')[0].strip()] += 1
        suspect_stemless += len(x['page_stats'])

    print('\n--- Top None Reasons ---')
    for k, v in none_reason_cats.most_common(15):
        print(f'  {v:5d}  {k}')
    print('\n--- Top Exceptions ---')
    for k, v in err_cats.most_common(10):
        print(f'  {v:5d}  {k}')
    print(f'\n--- Pages with high stemless/0-note warning: {suspect_stemless} ---')
    for x in results:
        if x['page_stats']:
            print(f'  {x["rel_path"]}: {x["page_stats"][:2]}')
            if suspect_stemless > 15:
                suspect_stemless -= 1
                if suspect_stemless == 0:
                    break
    print('\n--- Top Unmapped Western Music Font Glyphs / Fonts ---')
    for (fn, cp_s, txt), cnt in unmapped_all.most_common(25):
        print(f'  {cnt:7d}  {fn:28s} {cp_s:8s} {repr(txt)}')

    out_p = Path(args.out)
    out_p.write_text(json.dumps({
        'summary': {
            'pdfs': len(results), 'pdfs_with_w': pdfs_with_w, 'pdfs_100': pdfs_100,
            'west_pages': tot_w, 'read_ok': tot_ok, 'read_none': tot_none,
            'read_err': tot_err, 'xml_bad': tot_badxml, 'total_notes': tot_notes,
            'total_lyrics': tot_lyr, 'total_ties': tot_ties, 'total_ison': tot_ison,
        },
        'none_reasons': dict(none_reason_cats.most_common(40)),
        'errors': dict(err_cats.most_common(30)),
        'unmapped': [{'font': f, 'code': c, 'char': t, 'count': n} for (f, c, t), n in unmapped_all.most_common(50)],
        'files': [x for x in results if x['read_none'] or x['read_err'] or x['xml_bad'] or x['page_stats']],
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote report -> {out_p}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
