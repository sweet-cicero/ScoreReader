#!/usr/bin/env python3
"""First-class Antiochian Western & Dual notation audit and end-to-end CLI hymn test suite.

Audits Antiochian Western & Dual PDFs in out/antiochian-music/ through ScoreReader, verifying:
  1. Per-page vector Western recognition (scorereader.vector.read_pdf_page) plus 300-DPI image
     OMR fallback on hybrid non-vector pages, cleanly separating Byzantine pages and confirmed
     NO_STAVES cover/prose pages from real Western music pages.
  2. Strict MusicXML validity (xml.etree.ElementTree.fromstring) AND full standalone ABC 2.1
     round-trip verification via bench.test_abc_roundtrip.parse_abc(..., strict_note_durs=True)
     and assert_roundtrip().
  3. Deep musical quality counters: unmapped music-font codepoints, non-tacet 0-note pages,
     metered stemless-note warnings, and (cid: / Private-Use-Area lyric leaks.
  4. Optional --hymn / --hymn-only end-to-end multi-page CLI verification via
     scorereader.cli.read_hymn(..., notation='auto', write_abc=True), validating multi-page
     joining, Dual Byzantine page skipping, combined MusicXML, combined ABC round-trip, zero
     silent note/lyric loss across pages, and per-page .abc validity.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger('pdfminer').setLevel(logging.ERROR)

WEST_FONT_RE = re.compile(
    r'leland|bravura|petaluma|gootville|leipzig|maestro|petrucci|engraver|sonata|opus|'
    r'helsinki|inkpen|jazz|broadway|notomusic|emmentaler|feta|gonville|sebastian|'
    r'anastasia|bach|musiqwik|mscore|finale|chopin|beethoven|alferov|capella|sibelius|'
    r'november|ashmusic|scoring|lyrmusic|aloisen|nwc2',
    re.I,
)
BYZ_FONT_RE = re.compile(
    r'ez-?psaltica|ez-?special|ez-?fthora|ezomega|ez-?ison|byzant|psalt|neume|'
    r'bz[a-z0-9_-]*|mkbyz|kalophonia|pandora|albxhr|neanes|melodos',
    re.I,
)


def _clean_font(raw: str) -> str:
    return re.sub(r'^[A-Z]{6}\+', '', (raw or '').strip())


def _code_label(txt: str) -> str:
    if txt.startswith('(cid:') and txt.endswith(')'):
        return txt
    if len(txt) == 1:
        return f'U+{ord(txt):04X}'
    return 'STR'


def _resolve_archive_dir(raw_dir: str) -> Path:
    """Resolves out/antiochian-music across CWD, repo root, and git worktrees."""
    cand = Path(raw_dir)
    if (cand / 'library_inventory.json').is_file():
        return cand.resolve()
    cand_root = ROOT / raw_dir
    if (cand_root / 'library_inventory.json').is_file():
        return cand_root.resolve()
    git_entry = ROOT / '.git'
    if git_entry.is_file():
        txt = git_entry.read_text(encoding='utf-8', errors='ignore').strip()
        if txt.startswith('gitdir:'):
            gitdir = Path(txt.split(':', 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (ROOT / gitdir).resolve()
            if gitdir.parent.name == 'worktrees' and gitdir.parent.parent.name == '.git':
                main_repo = gitdir.parent.parent.parent
                wt_cand = main_repo / raw_dir
                if (wt_cand / 'library_inventory.json').is_file():
                    return wt_cand.resolve()
    fallback = Path('/home/sweet_cicero/Projects/ScoreReader/out/antiochian-music')
    if raw_dir == 'out/antiochian-music' and (fallback / 'library_inventory.json').is_file():
        return fallback
    return cand_root


def _resolve_out_path(explicit_out: str | None, archive_dir: Path, default_name: str) -> Path:
    if explicit_out:
        return Path(explicit_out)
    local_dir = ROOT / 'out/antiochian-music'
    for d in (local_dir, archive_dir):
        if d.is_dir() and os.access(d, os.W_OK):
            return d / default_name
    return Path(tempfile.gettempdir()) / default_name


def _verify_abc(parts: list[list[dict]], title: str, names: dict[int, str] | None,
                expected_notes: int) -> tuple[bool, int, str]:
    """Exports `parts` via `to_abc` and validates round-trip syntax & notes via `parse_abc` + `assert_roundtrip`."""
    from bench.test_abc_roundtrip import _parts_strict_flags, assert_roundtrip, parse_abc
    from scorereader.abc_export import to_abc

    try:
        abc_text = to_abc(parts, title, names)
        strict_m, _ = _parts_strict_flags(parts)
        parsed = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=True)
        assert_roundtrip(parts, parsed, title=title)
        abc_notes = sum(
            len(ev['notes'])
            for v in parsed['voices'].values()
            for b in v['bars']
            for ev in b['pitched_events']
        )
        if expected_notes > 0 and abc_notes == 0:
            return False, 0, f'ABC parsed 0 pitched notes from {expected_notes} input notes'
        return True, abc_notes, ''
    except Exception as exc:
        return False, 0, f'{type(exc).__name__}: {exc}'


def _check_result_lyrics_and_quality(res: dict, pno: int) -> dict[str, Any]:
    """Checks extracted notes/parts for 0-note anomalies, stemless ratios, and (cid:/PUA lyric leaks."""
    notes = res.get('notes') or []
    parts = res.get('parts') or []
    n_notes = len(notes)
    has_rests = any(b.get('rests') for pt in parts for b in pt)
    tacet = (n_notes == 0 and has_rests)
    zero_note = (n_notes == 0 and not has_rests)

    cid_leaks = 0
    pua_leaks = 0
    leak_samples: list[str] = []
    seen_texts: list[str] = []
    for n in notes:
        if n.get('lyric'):
            seen_texts.append(str(n['lyric']))
        for item in (n.get('lyrics') or ()):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                seen_texts.append(str(item[1]))
    for pt in parts:
        for b in pt:
            for n in (b.get('notes') or ()):
                if n.get('lyric'):
                    seen_texts.append(str(n['lyric']))
                for item in (n.get('lyrics') or ()):
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        seen_texts.append(str(item[1]))

    for txt in seen_texts:
        if '(cid:' in txt:
            cid_leaks += 1
            if len(leak_samples) < 3:
                leak_samples.append(f'p{pno}:CID:{txt[:40]!r}')
        if any('\ue000' <= ch <= '\uf8ff' for ch in txt):
            pua_leaks += 1
            if len(leak_samples) < 3:
                leak_samples.append(f'p{pno}:PUA:{txt[:40]!r}')

    stemless_warn = False
    chant_stemless = False
    stemless_detail = ''
    heads = res.get('heads')
    if heads is not None:
        n_heads = len(heads)
        n_stemless = sum(1 for h in heads if not h.get('whole') and not h.get('stems'))
        has_meter = any(b.get('time') is not None for pt in parts for b in pt)
        if n_heads >= 6 and n_stemless > max(3, 0.25 * n_heads):
            if has_meter and len(parts) >= 2:
                stemless_warn = True
                stemless_detail = f'p{pno}:stemless={n_stemless}/{n_heads}'
            else:
                chant_stemless = True

    n_lyr = sum(1 for n in notes if n.get('lyric') or n.get('lyrics'))
    n_words = sum(
        len(str(n.get('lyric') or (n['lyrics'][0][1] if n.get('lyrics') else '')).split())
        for n in notes if n.get('lyric') or n.get('lyrics')
    )
    n_ties = sum(1 for h in (heads or ()) if h.get('tie_start'))
    n_ison = sum(1 for n in notes if n.get('ison'))
    return {
        'notes': n_notes,
        'lyrics': n_lyr,
        'lyric_words': n_words,
        'ties': n_ties,
        'ison': n_ison,
        'tacet': tacet,
        'zero_note': zero_note,
        'cid_leaks': cid_leaks,
        'pua_leaks': pua_leaks,
        'leak_samples': leak_samples,
        'stemless_warn': stemless_warn,
        'chant_stemless': chant_stemless,
        'stemless_detail': stemless_detail,
    }


def _collect_unmapped_glyphs(pg_chars: list[dict], signs: list[dict], mfonts: set[str]) -> Counter:
    """Finds unmapped character codepoints in active music fonts or unrecognized Western music fonts."""
    from scorereader.vector import ALOISEN, SONATA_EXCLUDE, _is_aloisen

    unmapped: Counter = Counter()
    mapped_keys = {(round(float(s['x']), 1), s.get('text', '')) for s in signs}
    has_g8 = any(s.get('kind') == 'clef G8' for s in signs)
    for c in pg_chars:
        txt = c.get('text') or ''
        if not txt or txt.isspace():
            continue
        raw_fn = c.get('fontname') or ''
        clean_fn = _clean_font(raw_fn)
        if raw_fn in mfonts:
            if has_g8 and txt in ('V', '\uf056'):
                continue
            if _is_aloisen(raw_fn):
                if len(txt) == 1 and ord(txt) in ALOISEN:
                    continue
                unmapped[(clean_fn, _code_label(txt), txt)] += 1
                continue
            key = (round(float(c.get('x0', 0.0)), 1), txt)
            if key not in mapped_keys:
                unmapped[(clean_fn, _code_label(txt), txt)] += 1
        elif WEST_FONT_RE.search(clean_fn) and not BYZ_FONT_RE.search(clean_fn):
            low_fn = clean_fn.lower()
            if ('lyric' in low_fn or 'text' in low_fn or 'times' in low_fn or 'chords' in low_fn
                    or any(ex.lower() in low_fn for ex in SONATA_EXCLUDE)):
                continue
            unmapped[(clean_fn, 'FONT', 'UNRECOGNIZED_FONT')] += 1
    return unmapped


def _compress_page_spec(page_nums: list[int]) -> str:
    if not page_nums:
        return ''
    ranges: list[str] = []
    start = prev = page_nums[0]
    for p in page_nums[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(f'{start}-{prev}' if prev > start else str(start))
            start = prev = p
    ranges.append(f'{start}-{prev}' if prev > start else str(start))
    return ','.join(ranges)


def _audit_one_pdf(args: tuple[str, str, bool]) -> dict[str, Any]:
    root_str, rel_path, live_image_fallback = args
    import cv2
    import pdfplumber
    from scorereader.byzantine import _detect_family, read_byzantine_page
    from scorereader.cli import _is_digital_prose_pg, _is_pure_bz_pg, attach_pdf_lyrics, prepare, scanned_byzantine
    from scorereader.reader import read_page
    from scorereader.vector import HEADS, _signs, read_pdf_page

    cv2.setNumThreads(1)
    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    pdf_path = Path(root_str) / rel_path
    out: dict[str, Any] = {
        'rel_path': rel_path,
        'pages': 0,
        'west_pages': 0,
        'byz_pages': 0,
        'prose_pages': 0,
        'no_staves_prose': 0,
        'read_ok': 0,
        'vec_ok': 0,
        'img_ok': 0,
        'read_none': 0,
        'read_err': 0,
        'xml_bad': 0,
        'abc_bad': 0,
        'total_notes': 0,
        'total_lyrics': 0,
        'total_lyric_words': 0,
        'img_lyrics': 0,
        'total_ties': 0,
        'total_ison': 0,
        'zero_note_pages': 0,
        'tacet_pages': 0,
        'stemless_warnings': 0,
        'chant_stemless_pages': 0,
        'cid_lyric_leaks': 0,
        'pua_lyric_leaks': 0,
        'west_fonts': [],
        'errors': [],
        'none_reasons': [],
        'quality_warnings': [],
        'unmapped': [],
        'page_stats': [],
        'fast_hymn_pages': [],
    }
    west_fonts_seen: set[str] = set()
    unmapped_cnt: Counter = Counter()
    fast_h_pages: list[int] = []

    try:
        page_meta = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            out['pages'] = len(pdf.pages)
            for pno, pg in enumerate(pdf.pages, 1):
                chars = pg.chars
                fc = Counter(_clean_font(c.get('fontname') or '') for c in chars if (c.get('text') or '').strip())
                is_prose = _is_digital_prose_pg(pg, chars)
                byz_fam = None if is_prose else _detect_family(chars)
                pure_bz = False if (is_prose or byz_fam is not None) else _is_pure_bz_pg(pg, chars)
                if is_prose or pure_bz:
                    signs, mfonts = [], set()
                else:
                    signs, _plain, mfonts = _signs(pg)
                    unmapped_cnt.update(_collect_unmapped_glyphs(chars, signs, mfonts))
                for mfn in mfonts:
                    west_fonts_seen.add(_clean_font(mfn))
                n_heads_s = sum(1 for s in signs if s.get('kind') in HEADS)
                n_imgs = len(pg.images)
                has_large_img = any(
                    float(im.get('width', 0)) >= 120.0 and float(im.get('height', 0)) >= 60.0
                    for im in pg.images
                )
                n_lines = (len(pg.lines) + len(pg.rects) + len(pg.curves)) if not is_prose else 0
                n_cid = sum(1 for c in chars if (c.get('text') or '').startswith('(cid:'))
                page_meta.append((
                    pno, dict(fc), is_prose, byz_fam, pure_bz,
                    len(signs), n_heads_s, len(mfonts), n_imgs, has_large_img, n_lines, n_cid, len(chars),
                ))
    except Exception as exc:
        out['read_err'] += 1
        out['errors'].append(f'open:{type(exc).__name__}:{exc}')
        return out

    def _record_western_result(pno: int, res: dict, mode: str) -> None:
        out['west_pages'] += 1
        try:
            ET.fromstring(res['musicxml'])
        except Exception as xe:
            out['xml_bad'] += 1
            out['errors'].append(f'p{pno}:bad_xml({mode}):{xe!r}')
            return

        q = _check_result_lyrics_and_quality(res, pno)
        abc_ok, _abc_notes, abc_err = _verify_abc(
            res.get('parts') or [], pdf_path.stem, res.get('names'), q['notes'],
        )
        if not abc_ok:
            out['abc_bad'] += 1
            out['errors'].append(f'p{pno}:bad_abc({mode}):{abc_err}')
            return

        out['read_ok'] += 1
        if mode == 'vec':
            out['vec_ok'] += 1
        else:
            out['img_ok'] += 1
            out['img_lyrics'] += q['lyrics']

        out['total_notes'] += q['notes']
        out['total_lyrics'] += q['lyrics']
        out['total_lyric_words'] += q['lyric_words']
        out['total_ties'] += q['ties']
        out['total_ison'] += q['ison']
        if q['tacet']:
            out['tacet_pages'] += 1
        if q['zero_note']:
            out['zero_note_pages'] += 1
            out['quality_warnings'].append(f'p{pno}:ZERO_NOTES({mode})')
            out['page_stats'].append(f'p{pno}:ZERO_NOTES({mode})')
        if q['stemless_warn']:
            out['stemless_warnings'] += 1
            out['quality_warnings'].append(q['stemless_detail'])
            out['page_stats'].append(q['stemless_detail'])
        if q['chant_stemless']:
            out['chant_stemless_pages'] += 1
        if q['cid_leaks']:
            out['cid_lyric_leaks'] += q['cid_leaks']
            out['quality_warnings'].extend(q['leak_samples'])
        if q['pua_leaks']:
            out['pua_lyric_leaks'] += q['pua_leaks']
            out['quality_warnings'].extend(q['leak_samples'])

    for (pno, fc, is_prose, byz_fam, pure_bz,
         n_signs, n_heads_s, n_mfonts, n_imgs, has_large_img, n_lines, n_cid, n_chars) in page_meta:
        try:
            if n_signs > 0 or n_mfonts > 0:
                res = read_pdf_page(pdf_path, pno, title=pdf_path.stem)
                if res is not None:
                    fast_h_pages.append(pno)
                    _record_western_result(pno, res, 'vec')
                    continue

            if pure_bz:
                fast_h_pages.append(pno)
                out['byz_pages'] += 1
                continue
            if byz_fam is not None:
                bres = read_byzantine_page(pdf_path, pno, title=pdf_path.stem)
                if bres is not None:
                    fast_h_pages.append(pno)
                    out['byz_pages'] += 1
                    continue

            if is_prose:
                fast_h_pages.append(pno)
                out['prose_pages'] += 1
                continue

            # Any page with >= 3 vector Western noteheads where read_pdf_page returned None is a vector failure
            # unless --image-fallback reads it as an outlined/raster staff page.
            if n_heads_s >= 3 and not live_image_fallback:
                out['west_pages'] += 1
                out['read_none'] += 1
                out['none_reasons'].append(
                    f'p{pno}:vec_no_staves(heads={n_heads_s},signs={n_signs},fonts={list(fc.keys())[:3]})'
                )
                continue

            if not live_image_fallback:
                out['prose_pages'] += 1
                continue

            is_scan = (n_imgs >= 1 and n_chars < 80) or (has_large_img and n_signs == 0)
            is_outlined = (not is_scan and n_lines >= 40 and n_signs == 0)
            has_unparsed_vec = (n_heads_s >= 3 or n_signs >= 10)
            candidate_nonvec = (is_scan or is_outlined or has_unparsed_vec or n_lines >= 20)

            if not candidate_nonvec:
                out['prose_pages'] += 1
                continue

            ready = prepare(pdf_path, pno)
            if ready is not None and ready['staves']:
                ires = read_page(ready['clean'], ready['places'], title=pdf_path.stem)
                attach_pdf_lyrics(pdf_path, pno, ready, ires, page_idx=max(0, pno - 1))
                _record_western_result(pno, ires, 'img')
                continue
            if ready is not None and not ready['staves']:
                if n_heads_s >= 3:
                    out['west_pages'] += 1
                    out['read_none'] += 1
                    out['none_reasons'].append(
                        f'p{pno}:vec_no_staves(heads={n_heads_s},signs={n_signs},fonts={list(fc.keys())[:3]})'
                    )
                    continue
                if n_chars < 150 and scanned_byzantine(pdf_path, pno, pdf_path.stem, grey=ready['grey']) is not None:
                    out['byz_pages'] += 1
                    continue
                out['no_staves_prose'] += 1
                continue

            out['west_pages'] += 1
            out['read_none'] += 1
            out['none_reasons'].append(
                f'p{pno}:unparsed(heads={n_heads_s},signs={n_signs},imgs={n_imgs},lines={n_lines},cid={n_cid})'
            )
        except Exception as exc:
            out['west_pages'] += 1
            out['read_err'] += 1
            out['errors'].append(f'p{pno}:{type(exc).__name__}:{exc}')

    out['west_fonts'] = sorted(west_fonts_seen)
    out['unmapped'] = [(fn, code, ch, cnt) for (fn, code, ch), cnt in unmapped_cnt.most_common(20)]
    out['fast_hymn_pages'] = fast_h_pages
    return out


def _audit_hymn_one(args: tuple[str, str, bool, str | None]) -> dict[str, Any] | None:
    """End-to-end multi-page CLI test of `scorereader.cli.read_hymn(..., notation='auto', write_abc=True)`."""
    root_str, rel_path, include_image_pages, pre_pages_arg = args
    import cv2
    import pdfplumber
    from bench.test_abc_roundtrip import _parts_strict_flags, musicxml_to_parts, parse_abc
    from scorereader.cli import _prescan_pdf_pages, drawn, read_hymn

    cv2.setNumThreads(1)
    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    pdf_path = Path(root_str) / rel_path
    if pre_pages_arg == '__SKIP_SINGLE__':
        return None
    if pre_pages_arg is not None and pre_pages_arg.startswith('__SKIP_NONVEC__:'):
        n_pages = int(pre_pages_arg.split(':', 1)[1])
        return {'rel': rel_path, 'pages': n_pages, 'status': 'SKIPPED_NONVEC', 'issues': []}
    if pre_pages_arg is not None and pre_pages_arg.startswith('__PRE__:'):
        _, n_str, spec = pre_pages_arg.split(':', 2)
        n_pages = int(n_str)
        pages_arg: str | None = spec or None
    else:
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                n_pages = len(pdf.pages)
        except Exception as exc:
            return {'rel': rel_path, 'pages': 0, 'status': 'OPEN_ERR', 'issues': [f'OPEN_ERR: {exc!r}']}

        if n_pages < 2:
            return None

        pages_arg = None
        if not include_image_pages:
            all_pnums = list(range(1, n_pages + 1))
            prescan = _prescan_pdf_pages(pdf_path, all_pnums)
            fast_pages: list[int] = []
            vec_west_count = 0
            for pno in all_pnums:
                meta = prescan.get(pno)
                if meta is not None and meta['skip_vec_west']:
                    if meta['digital_prose'] or meta['pure_bz'] or meta['byz_family'] is not None:
                        fast_pages.append(pno)
                    continue
                if drawn(pdf_path, pno, None) is not None:
                    fast_pages.append(pno)
                    vec_west_count += 1
                elif meta is not None and (meta['byz_family'] is not None or meta['pure_bz'] or meta['digital_prose']):
                    fast_pages.append(pno)
            if vec_west_count == 0:
                return {'rel': rel_path, 'pages': n_pages, 'status': 'SKIPPED_NONVEC', 'issues': []}
            if len(fast_pages) < n_pages:
                pages_arg = _compress_page_spec(fast_pages)

    issues: list[str] = []
    stem = pdf_path.stem
    try:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with contextlib.redirect_stderr(io.StringIO()):
                code, summary = read_hymn([pdf_path], out_dir, pages=pages_arg, write_abc=True, notation='auto')
            read_pages = [pg for pg in summary.get('pages', []) if pg.get('read')]
            if not read_pages:
                if code != 1:
                    issues.append(f'NO_MUSIC_EXIT_CODE:{code}')
                return {
                    'rel': rel_path, 'pages': n_pages, 'read_pages': 0,
                    'status': 'NO_MUSIC' if not issues else 'FAIL',
                    'notes': 0, 'syllables': 0, 'issues': issues,
                }
            if code != 0:
                issues.append(f'NONZERO_EXIT:{code}')

            comb_xml = out_dir / f'{stem}.musicxml'
            comb_abc = out_dir / f'{stem}.abc'
            comb_json = out_dir / f'{stem}.hymn.json'
            for req in (comb_xml, comb_abc, comb_json):
                if not req.is_file():
                    issues.append(f'MISSING_FILE:{req.name}')
            if issues:
                return {
                    'rel': rel_path, 'pages': n_pages, 'read_pages': len(read_pages),
                    'status': 'FAIL', 'notes': summary.get('notes', 0),
                    'syllables': summary.get('syllables', 0), 'issues': issues,
                }

            # 1. Validate combined MusicXML & verify zero silent note/lyric loss vs per-page sum.
            xml_root = ET.fromstring(comb_xml.read_text(encoding='utf-8'))
            xml_notes = [
                n for n in xml_root.findall('.//part/measure/note')
                if n.find('rest') is None and n.find('grace') is None
            ]
            xml_lyr_notes = [n for n in xml_notes if n.find('lyric') is not None]
            exp_notes = int(summary.get('notes', 0))
            exp_syls = int(summary.get('syllables', 0))
            if len(xml_notes) != exp_notes:
                issues.append(f'JOIN_NOTE_MISMATCH:xml={len(xml_notes)}!=sum={exp_notes}')
            if len(xml_lyr_notes) != exp_syls:
                issues.append(f'JOIN_LYRIC_MISMATCH:xml={len(xml_lyr_notes)}!=sum={exp_syls}')

            # 2. Validate combined ABC via strict parse_abc round-trip (strict_note_durs=True catches unsplit >4-beat drones).
            xml_parts, _, _ = musicxml_to_parts(comb_xml, comb_json)
            sm, _ = _parts_strict_flags(xml_parts)
            abc_text = comb_abc.read_text(encoding='utf-8')
            parsed = parse_abc(abc_text, strict_meter=sm, strict_note_durs=True)
            abc_pitched = sum(
                len(ev['notes'])
                for v in parsed['voices'].values()
                for b in v['bars']
                for ev in b['pitched_events']
            )
            if exp_notes > 0 and abc_pitched == 0:
                issues.append(f'ABC_ZERO_NOTES:exp={exp_notes}')

            # 3. Validate per-page .musicxml, .notes.json, and .abc files written by read_hymn.
            for pg in read_pages:
                p_name = pg['name']
                for ext in ('.musicxml', '.notes.json', '.abc'):
                    if not (out_dir / f'{p_name}{ext}').is_file():
                        issues.append(f'MISSING_PAGE_FILE:{p_name}{ext}')
                p_abc_path = out_dir / f'{p_name}.abc'
                p_xml_path = out_dir / f'{p_name}.musicxml'
                if p_abc_path.is_file() and p_xml_path.is_file():
                    p_parts, _, _ = musicxml_to_parts(p_xml_path)
                    psm, _ = _parts_strict_flags(p_parts)
                    parse_abc(p_abc_path.read_text(encoding='utf-8'), strict_meter=psm, strict_note_durs=True)

            return {
                'rel': rel_path,
                'pages': n_pages,
                'read_pages': len(read_pages),
                'parts': summary.get('parts', 0),
                'bars': summary.get('bars', 0),
                'notes': exp_notes,
                'syllables': exp_syls,
                'byzantine_skipped': len(summary.get('byzantine_pages', [])),
                'status': 'OK' if not issues else 'FAIL',
                'issues': issues,
            }
    except Exception as exc:
        return {
            'rel': rel_path, 'pages': n_pages, 'read_pages': 0,
            'status': 'CRASH', 'notes': 0, 'syllables': 0,
            'issues': [f'{type(exc).__name__}: {exc}'],
        }


def run_self_tests() -> None:
    """Offline unit tests for ABC round-trip verification, quality counters, cross-page ties, and CLI read_hymn."""
    import cv2
    from fractions import Fraction
    from bench.drawn_check import draw as draw_synth_page
    from bench.test_abc_roundtrip import _parts_strict_flags, assert_roundtrip, musicxml_to_parts, parse_abc
    from scorereader.cli import read_hymn
    from scorereader.hymn import join_pages

    # 1. _verify_abc accepts valid standard + 8-beat breve Ison parts, and rejects malformed/unsplit ABC.
    valid_parts = [[{
        'clef': 'G', 'key': 0, 'time': (4, 4, None),
        'notes': [
            {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67,
             'lyric': 'Lord', 'lyrics': [(1, 'Lord', 'single')]},
            {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'step': 'A', 'alter': 0, 'octave': 4, 'midi': 69},
        ],
    }]]
    ok, n_abc, err = _verify_abc(valid_parts, 'UnitTest', None, expected_notes=2)
    assert ok and n_abc == 2 and not err, f'Expected valid ABC pass, got {(ok, n_abc, err)}'

    ison_breve_parts = [
        [{'clef': 'G', 'key': -1, 'notes': [
            {'onset': Fraction(0), 'length': Fraction(8), 'voice': 1, 'step': 'A', 'alter': 0, 'octave': 4, 'midi': 69},
        ]}],
        [{'clef': 'G', 'key': -1, 'notes': [
            {'onset': Fraction(0), 'length': Fraction(8), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4, 'midi': 62},
        ]}],
    ]
    ok_i, n_i, err_i = _verify_abc(ison_breve_parts, 'IsonDrone', {1: 'Ison'}, expected_notes=2)
    assert ok_i and n_i == 2, f'Expected 8-beat Ison drone ABC pass, got {(ok_i, n_i, err_i)}'

    rejected_d9 = False
    try:
        parse_abc('X:1\nT:Bad\nM:none\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nD9 |]\n', strict_meter=False, strict_note_durs=True)
    except AssertionError:
        rejected_d9 = True
    assert rejected_d9, 'Expected parse_abc(strict_note_durs=True) to reject unsplit D9 token'

    ok_zero, _, _ = _verify_abc([[{'clef': 'G', 'key': 0, 'notes': []}]], 'Empty', None, expected_notes=4)
    assert not ok_zero, 'Expected 0-note ABC mismatch to fail _verify_abc'

    # 2. _check_result_lyrics_and_quality catches (cid:, PUA, non-tacet 0-note, and metered stemless warnings.
    q_leak = _check_result_lyrics_and_quality({
        'notes': [
            {'lyric': 'Al-(cid:12)', 'lyrics': [(1, 'Al-(cid:12)', 'begin')]},
            {'lyric': '\uf06bmen', 'lyrics': [(1, '\uf06bmen', 'end')]},
        ],
        'parts': [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'notes': []},
        ], [
            {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'notes': []},
        ]],
        'heads': [{'whole': False, 'stems': []} for _ in range(8)],
    }, pno=1)
    assert q_leak['cid_leaks'] >= 1 and q_leak['pua_leaks'] >= 1 and q_leak['stemless_warn']
    q_tacet = _check_result_lyrics_and_quality({
        'notes': [],
        'parts': [[{'clef': 'G', 'key': 0, 'notes': [], 'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]}]],
    }, pno=1)
    assert q_tacet['tacet'] and not q_tacet['zero_note']
    q_zero = _check_result_lyrics_and_quality({'notes': [], 'parts': [[{'clef': 'G', 'key': 0, 'notes': []}]]}, pno=1)
    assert q_zero['zero_note'] and not q_zero['tacet']

    # 3. join_pages: mixed SATB + (1-staff chant + Ison), rest-blocked ties, AND intervening-note-blocked ties.
    satb_page = {
        'parts': [
            [{'clef': 'G', 'key': 0, 'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1,
                                                'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67, 'tie_stop': True}]}],
            [{'clef': 'G', 'key': 0, 'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1,
                                                'step': 'E', 'alter': 0, 'octave': 4, 'midi': 64, 'tie_start': True}]},
             {'clef': 'G', 'key': 0, 'notes': [], 'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]}],
            [{'clef': 'G8vb', 'key': 0, 'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1,
                                                   'step': 'C', 'alter': 0, 'octave': 4, 'midi': 60}]}],
            [{'clef': 'F', 'key': 0, 'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1,
                                                'step': 'C', 'alter': 0, 'octave': 3, 'midi': 48}]}],
        ],
        'names': {},
    }
    chant_ison_page = {
        'parts': [
            [{'clef': 'G', 'key': 0, 'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1,
                                                'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67}]}],
            [{'clef': 'G', 'key': 0, 'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1,
                                                'step': 'E', 'alter': 0, 'octave': 4, 'midi': 64, 'tie_stop': True}]}],
        ],
        'names': {1: 'Ison'},
    }
    j_parts, j_names = join_pages([satb_page, chant_ison_page])
    assert 1 not in j_names, f'Alto choir part was falsely renamed to Ison: {j_names}'
    assert j_parts[0][0]['notes'][0]['tie_stop'] is False
    assert j_parts[1][0]['notes'][0]['tie_start'] is False
    assert j_parts[1][2]['notes'][0]['tie_stop'] is False

    # Verify cross-page tie cannot jump over an intervening different pitch in the same voice.
    p1_intervene = {'parts': [[{'clef': 'G', 'key': 0, 'notes': [
        {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67, 'tie_start': True},
        {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'step': 'A', 'alter': 0, 'octave': 4, 'midi': 69},
    ]}]], 'names': {}}
    p2_intervene = {'parts': [[{'clef': 'G', 'key': 0, 'notes': [
        {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'B', 'alter': 0, 'octave': 4, 'midi': 71},
        {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67, 'tie_stop': True},
    ]}]], 'names': {}}
    iv_parts, _ = join_pages([p1_intervene, p2_intervene])
    assert iv_parts[0][0]['notes'][0]['tie_start'] is False, 'Tie falsely jumped over beat-3 A4 in page 1'
    assert iv_parts[0][1]['notes'][1]['tie_stop'] is False, 'Tie falsely jumped over beat-1 B4 in page 2'

    # 4. CLI read_hymn(..., write_abc=True) emits combined + per-page .abc passing parse_abc,
    #    and _count_result_notes includes reader.py Ison drone parts omitted from result['notes'].
    from scorereader.cli import _count_result_notes, _count_result_syllables

    reader_ison_result = {
        'notes': [{'step': 'G', 'octave': 4, 'midi': 67, 'lyric': 'Lord'}],
        'parts': [
            [{'clef': 'G', 'key': 0, 'notes': [{'step': 'G', 'octave': 4, 'midi': 67, 'voice': 1, 'lyric': 'Lord'}]}],
            [{'clef': 'G', 'key': 0, 'notes': [{'step': 'D', 'octave': 4, 'midi': 62, 'voice': 1}]}],
        ],
        'names': {1: 'Ison'},
    }
    assert _count_result_notes(reader_ison_result) == 2, 'Expected Ison drone note in parts to be counted'
    assert _count_result_syllables(reader_ison_result) == 1

    synth_grey = draw_synth_page()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        img1, img2 = tp / 'p1.png', tp / 'p2.png'
        cv2.imwrite(str(img1), synth_grey)
        cv2.imwrite(str(img2), synth_grey)
        out_h = tp / 'out'
        code_h, summ_h = read_hymn([img1, img2], out_h, name='synth_hymn', write_abc=True)
        assert code_h == 0, f'read_hymn failed on synthetic 2-page hymn: {code_h}'
        assert (out_h / 'synth_hymn.abc').is_file()
        assert (out_h / 'synth_hymn-p1.abc').is_file() and (out_h / 'synth_hymn-p2.abc').is_file()
        xp, _, _ = musicxml_to_parts(out_h / 'synth_hymn.musicxml', out_h / 'synth_hymn.hymn.json')
        sm, _ = _parts_strict_flags(xp)
        parse_abc((out_h / 'synth_hymn.abc').read_text(encoding='utf-8'), strict_meter=sm, strict_note_durs=True)
        assert all(isinstance(pg.get('systems'), int) for pg in summ_h['pages'] if pg.get('read'))


def main() -> int:
    ap = argparse.ArgumentParser(description='Audit Antiochian Western & Dual PDFs through ScoreReader.')
    ap.add_argument('--dir', default='out/antiochian-music')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0, help='Stratified sample size (0 = all Western/Dual PDFs)')
    ap.add_argument('--stratified', action='store_true', help='Use stratified sampling when --limit > 0 (default)')
    ap.add_argument('--image-fallback', action='store_true',
                    help='Also include pure scanned/outlined PDFs and run live 300-DPI image OMR across all pages')
    ap.add_argument('--hymn', action='store_true',
                    help='Also run end-to-end multi-page scorereader.cli.read_hymn(--abc) audit')
    ap.add_argument('--hymn-only', action='store_true',
                    help='Run only the end-to-end multi-page read_hymn(--abc) audit')
    ap.add_argument('--self-test', action='store_true', help='Run offline self-tests and exit')
    ap.add_argument('--out', default=None, help='Output JSON report path')
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        print('test_antiochian_western self-tests: PASS')
        return 0

    t0 = time.time()
    root = _resolve_archive_dir(args.dir)
    inv_path = root / 'library_inventory.json'
    if inv_path.is_file():
        inv = json.loads(inv_path.read_text(encoding='utf-8'))
        allowed_cats = (
            ('vector_western', 'vector_dual', 'scanned_or_text_only', 'scanned_raster', 'vector_outlined_or_other')
            if args.image_fallback else ('vector_western', 'vector_dual')
        )
        targets = [
            r['rel_path'] for r in inv['files']
            if r['category'] in allowed_cats
        ]
    else:
        targets = sorted(str(p.relative_to(root)) for p in root.rglob('*.pdf'))

    targets = sorted(dict.fromkeys(targets))
    if args.limit > 0 and len(targets) > args.limit:
        step = len(targets) / args.limit
        targets = [targets[int(i * step)] for i in range(args.limit)]

    # Largest-file-first scheduling with chunksize=1 so multi-page booklets never straggle on 1 core.
    targets_scheduled = sorted(targets, key=lambda rel: -(root / rel).stat().st_size)

    report_payload: dict[str, Any] = {}
    has_failures = False
    pre_hymn_map: dict[str, str] = {}

    if not args.hymn_only:
        print(
            f'Auditing {len(targets_scheduled)} Antiochian Western/Dual PDFs '
            f'(workers={args.workers}, image_fallback={args.image_fallback})...',
            flush=True,
        )
        jobs = [(str(root), rel, args.image_fallback) for rel in targets_scheduled]
        results: list[dict[str, Any]] = []
        with mp.Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_audit_one_pdf, jobs, chunksize=1), 1):
                results.append(r)
                if i % 500 == 0 or i == len(targets_scheduled):
                    ok_p = sum(x['read_ok'] for x in results)
                    none_p = sum(x['read_none'] for x in results)
                    err_p = sum(x['read_err'] + x['xml_bad'] + x['abc_bad'] for x in results)
                    print(
                        f'  [{i:4d}/{len(targets_scheduled)}] ok_pages={ok_p} none_pages={none_p} err_pages={err_p} ({time.time()-t0:.1f}s)',
                        flush=True,
                    )

        for x in results:
            n_pg = int(x.get('pages', 0))
            fhp = x.pop('fast_hymn_pages', [])
            if n_pg < 2:
                pre_hymn_map[x['rel_path']] = '__SKIP_SINGLE__'
            elif not args.image_fallback:
                if x['vec_ok'] == 0:
                    pre_hymn_map[x['rel_path']] = f'__SKIP_NONVEC__:{n_pg}'
                else:
                    spec = _compress_page_spec(fhp) if len(fhp) < n_pg else ''
                    pre_hymn_map[x['rel_path']] = f'__PRE__:{n_pg}:{spec}'

        tot_w = sum(x['west_pages'] for x in results)
        tot_byz = sum(x['byz_pages'] for x in results)
        tot_prose = sum(x['prose_pages'] + x['no_staves_prose'] for x in results)
        tot_ok = sum(x['read_ok'] for x in results)
        vec_ok = sum(x['vec_ok'] for x in results)
        img_ok = sum(x['img_ok'] for x in results)
        tot_none = sum(x['read_none'] for x in results)
        tot_err = sum(x['read_err'] for x in results)
        tot_badxml = sum(x['xml_bad'] for x in results)
        tot_badabc = sum(x['abc_bad'] for x in results)
        tot_notes = sum(x['total_notes'] for x in results)
        tot_lyr = sum(x['total_lyrics'] for x in results)
        tot_words = sum(x['total_lyric_words'] for x in results)
        tot_ties = sum(x['total_ties'] for x in results)
        tot_ison = sum(x['total_ison'] for x in results)
        zero_note_pages = sum(x['zero_note_pages'] for x in results)
        tacet_pages = sum(x['tacet_pages'] for x in results)
        stemless_warns = sum(x['stemless_warnings'] for x in results)
        chant_stemless = sum(x['chant_stemless_pages'] for x in results)
        cid_leaks = sum(x['cid_lyric_leaks'] for x in results)
        pua_leaks = sum(x['pua_lyric_leaks'] for x in results)

        pdfs_with_w = sum(1 for x in results if x['west_pages'] > 0)
        pdfs_100 = sum(
            1 for x in results
            if x['west_pages'] > 0 and x['read_ok'] == x['west_pages']
            and x['read_err'] == 0 and x['xml_bad'] == 0 and x['abc_bad'] == 0
        )
        pass_pct = 100.0 * tot_ok / max(1, tot_w)

        print(f'\n=== ANTIOCHIAN WESTERN AUDIT ({len(results)} PDFs in {time.time()-t0:.1f}s) ===')
        print(f'  PDFs with Western pages : {pdfs_with_w} | 100% clean PDFs: {pdfs_100}/{pdfs_with_w} ({100.0*pdfs_100/max(1,pdfs_with_w):.2f}%)')
        print(f'  Western pages           : {tot_w} | OK={tot_ok} ({pass_pct:.2f}%, vec={vec_ok}, img={img_ok}) | '
              f'None={tot_none} | Err={tot_err} | BadXML={tot_badxml} | BadABC={tot_badabc}')
        print(f'  Non-Western pages       : byzantine={tot_byz} | prose_or_cover={tot_prose}')
        print(f'  Deep quality checks     : zero_note_pages={zero_note_pages} (tacet={tacet_pages}) | '
              f'metered_stemless_warns={stemless_warns} (chant_stemless={chant_stemless}) | '
              f'cid_lyric_leaks={cid_leaks} | pua_lyric_leaks={pua_leaks}')
        print(f'  Totals extracted        : notes={tot_notes:,} | lyrics={tot_lyr:,} (words={tot_words:,}) | '
              f'ties={tot_ties:,} | ison_notes={tot_ison:,}')

        none_reason_cats: Counter = Counter()
        unmapped_all: Counter = Counter()
        err_cats: Counter = Counter()
        for x in results:
            for nr in x['none_reasons']:
                none_reason_cats[re.sub(r'^p\d+:', '', nr)] += 1
            for fn, code_s, txt, cnt in x['unmapped']:
                unmapped_all[(fn, code_s, txt)] += cnt
            for er in x['errors']:
                err_cats[re.sub(r'^p\d+:', '', er).split('|')[0].strip()] += 1

        if none_reason_cats:
            print('\n--- Top None Reasons ---')
            for k, v in none_reason_cats.most_common(15):
                print(f'  {v:5d}  {k}')
        if err_cats:
            print('\n--- Top Errors / XML / ABC Failures ---')
            for k, v in err_cats.most_common(15):
                print(f'  {v:5d}  {k}')
            for x in results:
                if x['errors']:
                    print(f'  FILE {x["rel_path"]}: {x["errors"][:3]}')
        if unmapped_all:
            print('\n--- Top Unmapped Western Music Font Glyphs / Fonts ---')
            for (fn, cp_s, txt), cnt in unmapped_all.most_common(20):
                print(f'  {cnt:7d}  {fn:28s} {cp_s:8s} {txt!r}')

        report_payload.update({
            'summary': {
                'pdfs': len(results),
                'pdfs_with_w': pdfs_with_w,
                'pdfs_100': pdfs_100,
                'west_pages': tot_w,
                'byz_pages': tot_byz,
                'prose_pages': tot_prose,
                'read_ok': tot_ok,
                'vec_ok': vec_ok,
                'img_ok': img_ok,
                'pass_rate_pct': round(pass_pct, 4),
                'read_none': tot_none,
                'read_err': tot_err,
                'xml_bad': tot_badxml,
                'abc_bad': tot_badabc,
                'zero_note_pages': zero_note_pages,
                'tacet_pages': tacet_pages,
                'metered_stemless_warnings': stemless_warns,
                'chant_stemless_pages': chant_stemless,
                'cid_lyric_leaks': cid_leaks,
                'pua_lyric_leaks': pua_leaks,
                'total_notes': tot_notes,
                'total_lyrics': tot_lyr,
                'total_lyric_words': tot_words,
                'total_ties': tot_ties,
                'total_ison': tot_ison,
            },
            'none_reasons': dict(none_reason_cats.most_common(40)),
            'errors': dict(err_cats.most_common(30)),
            'unmapped': [
                {'font': f, 'code': c, 'char': t, 'count': n}
                for (f, c, t), n in unmapped_all.most_common(50)
            ],
            'files': [
                x for x in results
                if x['read_none'] or x['read_err'] or x['xml_bad'] or x['abc_bad'] or x['quality_warnings']
            ],
        })
        if tot_none > 0 or tot_err > 0 or tot_badxml > 0 or tot_badabc > 0:
            has_failures = True

    if args.hymn or args.hymn_only:
        th = time.time()
        print(
            f'\nRunning --hymn multi-page Western CLI end-to-end audit across {len(targets_scheduled)} PDFs '
            f'(workers={args.workers}, image_fallback={args.image_fallback})...',
            flush=True,
        )
        h_jobs = [(str(root), rel, args.image_fallback, pre_hymn_map.get(rel)) for rel in targets_scheduled]
        h_results: list[dict[str, Any]] = []
        with mp.Pool(args.workers) as pool:
            for i, hr in enumerate(pool.imap_unordered(_audit_hymn_one, h_jobs, chunksize=1), 1):
                if hr is not None:
                    h_results.append(hr)
                if i % 500 == 0 or i == len(targets_scheduled):
                    ok_h = sum(1 for x in h_results if x['status'] == 'OK')
                    fail_h = sum(1 for x in h_results if x['status'] in ('FAIL', 'CRASH', 'OPEN_ERR'))
                    print(
                        f'  [hymn {i}/{len(targets_scheduled)}] multipage_tested={ok_h + fail_h} ok={ok_h} fail={fail_h} ({time.time()-th:.1f}s)',
                        flush=True,
                    )

        h_ok = [x for x in h_results if x['status'] == 'OK']
        h_no_music = [x for x in h_results if x['status'] == 'NO_MUSIC']
        h_skip = [x for x in h_results if x['status'] == 'SKIPPED_NONVEC']
        h_fail = [x for x in h_results if x['status'] in ('FAIL', 'CRASH', 'OPEN_ERR')]
        h_tested = len(h_ok) + len(h_fail)
        h_pct = 100.0 * len(h_ok) / max(1, h_tested)
        print(f'\n=== ANTIOCHIAN WESTERN HYMN CLI E2E SUMMARY ({time.time()-th:.1f}s) ===')
        print(f'  Multi-page Western hymns OK : {len(h_ok)}/{h_tested} ({h_pct:.2f}%)')
        print(f'  Pure-text booklets (code1)  : {len(h_no_music)} | Skipped non-vector: {len(h_skip)}')
        print(f'  Joined totals verified      : notes={sum(x["notes"] for x in h_ok):,} | lyric_notes={sum(x["syllables"] for x in h_ok):,}')
        if h_fail:
            has_failures = True
            print(f'  Hymn CLI failures ({len(h_fail)}):')
            for xf in h_fail[:25]:
                print(f'    {xf["rel"]}: {xf["issues"]}')

        report_payload['hymn_e2e'] = {
            'multipage_music_tested': h_tested,
            'ok': len(h_ok),
            'fail': len(h_fail),
            'pass_rate_pct': round(h_pct, 4),
            'pure_text_booklets': len(h_no_music),
            'skipped_nonvec': len(h_skip),
            'joined_notes': sum(x['notes'] for x in h_ok),
            'joined_syllables': sum(x['syllables'] for x in h_ok),
            'failures': h_fail,
        }

    out_path = _resolve_out_path(args.out, root, 'western_vector_audit.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report_payload, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote report -> {out_path}', flush=True)
    return 1 if has_failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
