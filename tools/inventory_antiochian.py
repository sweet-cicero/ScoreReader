#!/usr/bin/env python3
"""Fast offline inventory of the downloaded Antiochian Archdiocese Sacred Music Library.

Inspects all PDFs under out/antiochian-music/ using pdfinfo + pdffonts in parallel
and classifies every PDF by notation type & vector-vs-scanned status:
  - vector_dual      : both Western & Byzantine music fonts embedded (Rosetta Stone!)
  - vector_western   : Western notation fonts embedded (Leland, Bravura, Maestro, Opus, etc.)
  - vector_byzantine : Byzantine neume fonts embedded (EZ-Psaltica, EZ-Special, BZ, etc.)
  - scanned_raster   : zero embedded music fonts (scanned/photocopied/handwritten images)
  - text_or_other    : text-only rubrics/instructions or unidentified font mapping

Writes out/antiochian-music/library_inventory.json. 100% offline & sandboxed.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

WESTERN_FONT_RE = re.compile(
    r'leland|bravura|petaluma|gootville|leipzig|maestro|petrucci|engraver|sonata|opus|'
    r'helsinki|inkpen|jazz|broadway|notomusic|emmentaler|feta|gonville|sebastian|'
    r'anastasia|bach|musiqwik|mscore|finale|chopin|beethoven|alferov|capella|sibelius|'
    r'plantin.*music|november|ashmusic|scoring|lyrmusic|music',
    re.I,
)
BYZ_FONT_RE = re.compile(
    r'ez-?psaltica|ez-?special|ez-?fthora|ezomega|ez-?ison|byzant|psalt|neume|'
    r'bz[a-z0-9_-]*|mkbyz|kalophonia|pandora|athanasios|epiphani|mousik|chrys|'
    r'synergia|albxhr|st\.?anthony|papadike|melodos|kefalaia',
    re.I,
)


def _clean_font(raw: str) -> str:
    # Strip 6-letter PDF subset prefix like "TSWUBG+"
    return re.sub(r'^[A-Z]{6}\+', '', raw.strip())


def _inspect_pdf(pdf_path_s: str) -> dict[str, Any]:
    p = Path(pdf_path_s)
    size = p.stat().st_size
    pages = 0
    creator = ''
    producer = ''
    try:
        r_info = subprocess.run(['pdfinfo', str(p)], capture_output=True, text=True, timeout=15)
        for line in r_info.stdout.splitlines():
            if line.startswith('Pages:'):
                pages = int(line.split(':', 1)[1].strip())
            elif line.startswith('Creator:'):
                creator = line.split(':', 1)[1].strip()
            elif line.startswith('Producer:'):
                producer = line.split(':', 1)[1].strip()
    except Exception:
        pass

    fonts: list[str] = []
    try:
        r_f = subprocess.run(['pdffonts', str(p)], capture_output=True, text=True, timeout=15)
        lines = r_f.stdout.splitlines()
        for line in lines[2:]:
            parts = line.split()
            if parts:
                fonts.append(_clean_font(parts[0]))
    except Exception:
        pass

    uniq_fonts = sorted(set(fonts))
    has_west = any(WESTERN_FONT_RE.search(f) for f in uniq_fonts)
    has_byz = any(BYZ_FONT_RE.search(f) for f in uniq_fonts)
    # Catch MuseScore/Finale/Sibelius/Dorico vector PDFs that converted glyphs to outlines
    cre_all = f'{creator} {producer}'.lower()
    is_notation_sw = any(k in cre_all for k in ('musescore', 'finale', 'sibelius', 'dorico', 'lilypond', 'encore', 'noteworthy', 'melodos', 'byzantine'))

    if has_west and has_byz:
        cat = 'vector_dual'
    elif has_byz:
        cat = 'vector_byzantine'
    elif has_west:
        cat = 'vector_western'
    elif len(uniq_fonts) == 0:
        cat = 'scanned_raster'
    elif is_notation_sw:
        cat = 'vector_outlined_or_other'
    else:
        cat = 'scanned_or_text_only'

    return {
        'rel_path': str(p),
        'size': size,
        'pages': pages,
        'creator': creator,
        'producer': producer,
        'category': cat,
        'has_west_font': has_west,
        'has_byz_font': has_byz,
        'fonts': uniq_fonts,
    }


def main() -> int:
    root = Path('out/antiochian-music').resolve()
    pdfs = sorted(p for p in root.rglob('*.pdf') if '_manifests' not in p.parts)
    t0 = time.time()
    print(f'Inventorying {len(pdfs)} PDFs in {root} ...', flush=True)

    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_inspect_pdf, [str(p) for p in pdfs]))

    cats = Counter(r['category'] for r in rows)
    tot_pages = sum(r['pages'] for r in rows)
    tot_bytes = sum(r['size'] for r in rows)
    byz_fonts = Counter()
    west_fonts = Counter()
    other_fonts = Counter()
    by_book = Counter()

    for r in rows:
        rel = str(Path(r['rel_path']).relative_to(root))
        r['rel_path'] = rel
        book = rel.split('/')[0]
        by_book[(book, r['category'])] += 1
        for f in r['fonts']:
            if BYZ_FONT_RE.search(f):
                byz_fonts[f] += 1
            elif WESTERN_FONT_RE.search(f):
                west_fonts[f] += 1
            else:
                other_fonts[f] += 1

    print(f'Done in {time.time() - t0:.1f}s | {len(rows)} PDFs | {tot_pages:,} pages | {tot_bytes / 1e6:.1f} MB')
    print('\n--- Category Breakdown ---')
    for k, v in cats.most_common():
        pgs = sum(r['pages'] for r in rows if r['category'] == k)
        print(f'  {k:26s}: {v:5d} PDFs ({100.0 * v / max(1, len(rows)):5.1f}%) | {pgs:6,d} pages')

    print('\n--- Top Western Music Fonts ---')
    for f, c in west_fonts.most_common(15):
        print(f'  {f:35s}: {c:5d}')

    print('\n--- Top Byzantine Music Fonts ---')
    for f, c in byz_fonts.most_common(20):
        print(f'  {f:35s}: {c:5d}')

    print('\n--- Sample Unclassified (scanned_or_text_only) Creators/Fonts ---')
    sot = [r for r in rows if r['category'] == 'scanned_or_text_only']
    print('  Top creators:', Counter(r['creator'] or r['producer'] or '(none)' for r in sot).most_common(12))
    print('  Top fonts   :', Counter(f for r in sot for f in r['fonts']).most_common(15))

    out_path = root / 'library_inventory.json'
    out_path.write_text(json.dumps({
        'total_pdfs': len(rows),
        'total_pages': tot_pages,
        'total_bytes': tot_bytes,
        'categories': dict(cats),
        'west_fonts': dict(west_fonts.most_common(40)),
        'byz_fonts': dict(byz_fonts.most_common(40)),
        'files': rows,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote inventory -> {out_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
