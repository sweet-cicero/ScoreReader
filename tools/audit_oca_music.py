#!/usr/bin/env python3
"""Audits downloaded OCA Liturgical Music PDFs in out/oca-music/ through ScoreReader.

Categorizes every PDF page (digital vector Western, digital Byzantine, scanned/outlined image OMR,
or text-only), inventories all fonts, checks MusicXML validity & ABC roundtrip, and reports every
single failing/unrecognized page with its exact font & glyph diagnostics so we can push OCA to 100%.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.getLogger('pdfminer').setLevel(logging.ERROR)


def _audit_one(args: tuple[str, str, bool]) -> dict:
    root_str, rel_path, test_image_fallback = args
    import pdfplumber
    from scorereader.abc_export import to_abc
    from scorereader.byzantine import read_byzantine_page
    from scorereader.vector import _signs, read_pdf_page

    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    pdf_path = Path(root_str) / rel_path
    rec = {
        'rel': rel_path,
        'pages': 0,
        'vec_ok': 0,
        'byz_ok': 0,
        'img_ok': 0,
        'text_only': 0,
        'vec_none_music': 0,
        'err': 0,
        'bad_xml': 0,
        'bad_abc': 0,
        'notes': 0,
        'lyrics': 0,
        'lyric_words': 0,
        'img_lyrics': 0,
        'fonts': Counter(),
        'failures': [],
    }
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            rec['pages'] = len(pdf.pages)
            page_meta = []
            for pno, pg in enumerate(pdf.pages, 1):
                fc = Counter((c.get('fontname') or '').split('+')[-1] for c in pg.chars if (c.get('text') or '').strip())
                rec['fonts'].update(fc)
                n_imgs = len(pg.images)
                n_lines = len(pg.lines) + len(pg.rects) + len(pg.curves)
                signs, plain, mfonts = _signs(pg)
                n_cid = sum(1 for c in pg.chars if (c.get('text') or '').startswith('(cid:'))
                page_meta.append((pno, dict(fc), n_imgs, n_lines, len(signs), len(mfonts), n_cid, len(pg.chars)))
    except Exception as exc:
        rec['err'] += 1
        rec['failures'].append({'page': 0, 'kind': 'OPEN_ERR', 'msg': repr(exc)})
        rec['fonts'] = dict(rec['fonts'])
        return rec

    for pno, fc, n_imgs, n_lines, n_signs, n_mfonts, n_cid, n_chars in page_meta:
        try:
            res = read_pdf_page(pdf_path, pno, title=pdf_path.stem)
            if res is not None:
                try:
                    ET.fromstring(res['musicxml'])
                except Exception as exc:
                    rec['bad_xml'] += 1
                    rec['failures'].append({'page': pno, 'kind': 'BAD_XML', 'msg': repr(exc)})
                    continue
                try:
                    to_abc(res['parts'], pdf_path.stem, res.get('names'))
                except Exception as exc:
                    rec['bad_abc'] += 1
                    rec['failures'].append({'page': pno, 'kind': 'BAD_ABC', 'msg': repr(exc)})
                rec['vec_ok'] += 1
                rec['notes'] += len(res['notes'])
                rec['lyrics'] += sum(1 for n in res['notes'] if n.get('lyric'))
                rec['lyric_words'] += sum(len(n['lyric'].split()) for n in res['notes'] if n.get('lyric'))
                continue

            bres = read_byzantine_page(pdf_path, pno, title=pdf_path.stem)
            if bres is not None:
                ET.fromstring(bres['musicxml'])
                rec['byz_ok'] += 1
                rec['notes'] += len(bres['notes'])
                rec['lyrics'] += sum(1 for n in bres['notes'] if n.get('lyric'))
                rec['lyric_words'] += sum(len(n['lyric'].split()) for n in bres['notes'] if n.get('lyric'))
                continue

            # Not recognized as vector Western or vector Byzantine! Diagnose WHY:
            # 1. Pure text page (many text chars, few/no lines or images, no music signs)
            # 2. Has music fonts / stripped CIDs / many curves/lines (vector failure or outlined!)
            # 3. Scanned raster image page (n_imgs >= 1 and n_chars < 50)
            is_scan = (n_imgs >= 1 and n_chars < 80)
            is_outlined = (not is_scan and n_lines >= 40 and n_signs == 0)
            has_unparsed_music = (n_signs > 0 or n_mfonts > 0 or n_cid > 10)
            top_fonts = sorted(fc.items(), key=lambda kv: -kv[1])[:6]

            if test_image_fallback and (is_scan or is_outlined):
                from scorereader.cli import attach_pdf_lyrics, prepare, scanned_byzantine
                from scorereader.reader import read_page
                ready = prepare(pdf_path, pno)
                if ready is not None and ready['staves']:
                    ires = read_page(ready['clean'], ready['places'], title=pdf_path.stem)
                    attach_pdf_lyrics(pdf_path, pno, ready, ires)
                    ET.fromstring(ires['musicxml'])
                    try:
                        to_abc(ires['parts'], pdf_path.stem, ires.get('names'))
                    except Exception as exc:
                        rec['bad_abc'] += 1
                        rec['failures'].append({'page': pno, 'kind': 'BAD_ABC', 'msg': repr(exc)})
                    rec['img_ok'] += 1
                    rec['notes'] += len(ires['notes'])
                    n_il = sum(1 for n in ires['notes'] if n.get('lyric'))
                    rec['lyrics'] += n_il
                    rec['img_lyrics'] += n_il
                    rec['lyric_words'] += sum(len(n['lyric'].split()) for n in ires['notes'] if n.get('lyric'))
                    continue
                elif ready is not None:
                    sb = scanned_byzantine(pdf_path, pno, pdf_path.stem, grey=ready['grey'])
                    if sb is not None:
                        ET.fromstring(sb['musicxml'])
                        try:
                            to_abc(sb['parts'], pdf_path.stem, sb.get('names'))
                        except Exception as exc:
                            rec['bad_abc'] += 1
                            rec['failures'].append({'page': pno, 'kind': 'BAD_ABC', 'msg': repr(exc)})
                        rec['byz_ok'] += 1
                        rec['notes'] += len(sb['notes'])
                        rec['lyrics'] += sum(1 for n in sb['notes'] if n.get('lyric'))
                        continue

            if not is_scan and not is_outlined and not has_unparsed_music and n_lines < 20:
                rec['text_only'] += 1
            else:
                rec['vec_none_music'] += 1
                rec['failures'].append({
                    'page': pno,
                    'kind': 'SCAN_FAIL' if is_scan else ('OUTLINED_FAIL' if is_outlined else 'VEC_NONE'),
                    'n_signs': n_signs, 'n_mfonts': n_mfonts, 'n_cid': n_cid,
                    'n_imgs': n_imgs, 'n_lines': n_lines, 'n_chars': n_chars,
                    'fonts': top_fonts,
                })
        except Exception as exc:
            rec['err'] += 1
            rec['failures'].append({'page': pno, 'kind': 'CRASH', 'msg': repr(exc), 'fonts': list(fc.keys())[:6]})

    rec['fonts'] = dict(rec['fonts'])
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='out/oca-music')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--image-fallback', action='store_true')
    ap.add_argument('--out', default='out/oca-music/audit_report.json')
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.dir)
    pdfs = sorted(str(p.relative_to(root)) for p in root.rglob('*.pdf'))
    print(f'Auditing {len(pdfs)} OCA PDFs (workers={args.workers}, image_fallback={args.image_fallback})...')
    jobs = [(str(root), rel, args.image_fallback) for rel in pdfs]
    results = []
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_audit_one, jobs), 1):
            results.append(r)
            if i % 100 == 0 or i == len(pdfs):
                v_ok = sum(x['vec_ok'] for x in results)
                i_ok = sum(x['img_ok'] for x in results)
                fail = sum(x['vec_none_music'] + x['err'] + x['bad_xml'] for x in results)
                print(f'  [{i}/{len(pdfs)}] vec_ok={v_ok} img_ok={i_ok} fail={fail} ({time.time()-t0:.1f}s)')

    tot_pages = sum(x['pages'] for x in results)
    vec_ok = sum(x['vec_ok'] for x in results)
    byz_ok = sum(x['byz_ok'] for x in results)
    img_ok = sum(x['img_ok'] for x in results)
    txt_only = sum(x['text_only'] for x in results)
    v_fail = sum(x['vec_none_music'] for x in results)
    errs = sum(x['err'] for x in results)
    bad_xml = sum(x['bad_xml'] for x in results)
    bad_abc = sum(x['bad_abc'] for x in results)
    notes = sum(x['notes'] for x in results)
    lyrics = sum(x['lyrics'] for x in results)
    lyric_words = sum(x['lyric_words'] for x in results)
    img_lyrics = sum(x['img_lyrics'] for x in results)

    all_fonts = Counter()
    fail_kinds = Counter()
    fail_fonts = Counter()
    all_fails = []
    for x in results:
        all_fonts.update(x['fonts'])
        for f in x['failures']:
            fail_kinds[f['kind']] += 1
            for fn in (f.get('fonts') or []):
                fname = fn[0] if isinstance(fn, (list, tuple)) else fn
                fail_fonts[fname] += 1
            all_fails.append((x['rel'], f))

    music_pages = tot_pages - txt_only
    ok_pages = vec_ok + byz_ok + img_ok
    print(f'\n================ OCA AUDIT SUMMARY ({len(pdfs)} PDFs, {tot_pages} pages in {time.time()-t0:.1f}s) ================')
    print(f'  Music pages OK   : {ok_pages}/{music_pages} ({100*ok_pages/max(1,music_pages):.2f}%)  [vec={vec_ok}, byz={byz_ok}, img={img_ok}]')
    print(f'  Text-only pages  : {txt_only}')
    print(f'  Failures/Errors  : vec_none={v_fail} | crashes={errs} | bad_xml={bad_xml} | bad_abc={bad_abc}')
    print(f'  Totals extracted : notes={notes:,} | lyric_notes={lyrics:,} (outlined_pdf={img_lyrics:,}) | lyric_words={lyric_words:,}')
    print(f'  Failure kinds    : {dict(fail_kinds)}')
    print(f'  Top fonts (all)  : {all_fonts.most_common(15)}')
    if fail_fonts:
        print(f'  Top fail fonts   : {fail_fonts.most_common(15)}')
    if all_fails:
        print(f'\n  --- FIRST 25 FAILURES ---')
        for rel, f in all_fails[:25]:
            print(f'    {rel} p{f.get("page")}: {f}')

    out_p = Path(args.out)
    out_p.write_text(json.dumps({
        'n_pdfs': len(pdfs), 'tot_pages': tot_pages, 'music_pages': music_pages,
        'ok_pages': ok_pages, 'vec_ok': vec_ok, 'byz_ok': byz_ok, 'img_ok': img_ok,
        'text_only': txt_only, 'vec_none': v_fail, 'crashes': errs,
        'bad_xml': bad_xml, 'bad_abc': bad_abc,
        'notes': notes, 'lyrics': lyrics, 'lyric_words': lyric_words, 'img_lyrics': img_lyrics,
        'fail_kinds': dict(fail_kinds), 'top_fonts': all_fonts.most_common(40),
        'failures': [{'rel': rel, **f} for rel, f in all_fails],
    }, indent=2))
    print(f'Wrote report -> {out_p}')


if __name__ == '__main__':
    main()
