#!/usr/bin/env python3
"""First-class Antiochian Byzantine notation audit and end-to-end CLI hymn test suite.

Audits Antiochian Byzantine & Dual PDFs in out/antiochian-music/ through ScoreReader, verifying:
  1. Per-page vector Byzantine (Neanes SBMuFL & St. Anthony EZ) recognition (plus optional
     --image-fallback scanned/BZByzantina/outlined Byzantine OMR), carrying pitch/scale/ison
     state cleanly across pages.
  2. Strict MusicXML validity (xml.etree.ElementTree.fromstring) AND full standalone ABC 2.1
     round-trip verification via bench.test_abc_roundtrip.parse_abc(..., strict_note_durs=True)
     and assert_roundtrip().
  3. Deep musical quality counters: 0-note anomalies, melody/ison/lyric word counts, and
     (cid: / Private-Use-Area lyric leaks.
  4. Optional --hymn / --hymn-only end-to-end multi-page CLI verification via
     scorereader.cli.read_hymn(..., notation='byzantine', write_abc=True), validating
     Melody + Ison multi-page joining, cover/prose/Western page skipping, combined MusicXML,
     combined ABC round-trip, zero silent note/lyric loss, and per-page .abc validity.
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
            # <main_repo>/.git/worktrees/<name> -> <main_repo>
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


def _check_byz_quality(res: dict, pno: int) -> dict[str, Any]:
    """Extracts melody/ison/lyric counts and checks for 0-note anomalies and (cid:/PUA lyric leaks."""
    notes = res.get('notes') or []
    parts = res.get('parts') or []
    melody_notes = [n for n in notes if not n.get('ison')]
    ison_notes = [n for n in notes if n.get('ison')]
    n_total = len(notes)
    has_rests = any(b.get('rests') for pt in parts for b in pt)
    zero_note = (n_total == 0 and not has_rests)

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

    n_lyr = sum(1 for n in melody_notes if n.get('lyric') or n.get('lyrics'))
    n_words = sum(
        len(str(n.get('lyric') or (n['lyrics'][0][1] if n.get('lyrics') else '')).split())
        for n in melody_notes if n.get('lyric') or n.get('lyrics')
    )
    return {
        'total_notes': n_total,
        'melody_notes': len(melody_notes),
        'ison_notes': len(ison_notes),
        'lyrics': n_lyr,
        'lyric_words': n_words,
        'zero_note': zero_note,
        'cid_leaks': cid_leaks,
        'pua_leaks': pua_leaks,
        'leak_samples': leak_samples,
    }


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


def _audit_one(args: tuple[str, str, bool]) -> dict[str, Any]:
    root_str, rel_path, include_scanned = args
    import cv2
    import pdfplumber
    from scorereader.byzantine import _detect_family, read_byzantine_page
    from scorereader.cli import _is_non_byzantine_pg, scanned_byzantine

    cv2.setNumThreads(1)
    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    pdf_path = Path(root_str) / rel_path
    out: dict[str, Any] = {
        'rel_path': rel_path,
        'family': None,
        'pages': 0,
        'byz_pages': 0,
        'read_ok': 0,
        'scan_ok': 0,
        'read_none': 0,
        'read_err': 0,
        'xml_bad': 0,
        'abc_bad': 0,
        'notes': 0,
        'lyrics': 0,
        'lyric_words': 0,
        'ison': 0,
        'zero_note_pages': 0,
        'cid_lyric_leaks': 0,
        'pua_lyric_leaks': 0,
        'quality_warnings': [],
        'errors': [],
        'none_pages': [],
        'fast_hymn_pages': [],
    }
    try:
        b_pages: list[tuple[int, str]] = []
        scan_cands: list[int] = []
        fast_h_pages: list[int] = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            out['pages'] = len(pdf.pages)
            for i, pg in enumerate(pdf.pages, 1):
                chars = pg.chars
                fam = _detect_family(chars)
                if fam:
                    b_pages.append((i, fam))
                    fast_h_pages.append(i)
                    if out['family'] is None:
                        out['family'] = fam
                else:
                    non_byz = _is_non_byzantine_pg(pg, chars)
                    if non_byz:
                        fast_h_pages.append(i)
                    elif include_scanned:
                        scan_cands.append(i)
        out['fast_hymn_pages'] = fast_h_pages

        out['byz_pages'] = len(b_pages)
        state = None

        if b_pages:
            for pno, fam in b_pages:
                try:
                    res = read_byzantine_page(pdf_path, pno, title=pdf_path.stem, state_before=state)
                    if res is None:
                        # Decorative title/cover page using 1-2 EZ/Neanes cross glyphs with 0 melody rows
                        if include_scanned:
                            sres = scanned_byzantine(pdf_path, pno, pdf_path.stem, state_before=state)
                            if sres is not None:
                                res = sres
                    if res is None:
                        out['read_none'] += 1
                        out['none_pages'].append(f'p{pno}({fam})')
                        continue
                    try:
                        ET.fromstring(res['musicxml'])
                    except Exception as xe:
                        out['xml_bad'] += 1
                        out['errors'].append(f'p{pno}:bad_xml:{xe!r}')
                        continue
                    q = _check_byz_quality(res, pno)
                    abc_ok, _abc_n, abc_err = _verify_abc(
                        res.get('parts') or [], pdf_path.stem, res.get('names'), q['total_notes'],
                    )
                    if not abc_ok:
                        out['abc_bad'] += 1
                        out['errors'].append(f'p{pno}:bad_abc:{abc_err}')
                        continue
                    out['read_ok'] += 1
                    state = res.get('byzantine_state') or state
                    out['notes'] += q['melody_notes']
                    out['ison'] += q['ison_notes']
                    out['lyrics'] += q['lyrics']
                    out['lyric_words'] += q['lyric_words']
                    if q['zero_note']:
                        out['zero_note_pages'] += 1
                        out['quality_warnings'].append(f'p{pno}:ZERO_NOTES')
                    if q['cid_leaks']:
                        out['cid_lyric_leaks'] += q['cid_leaks']
                        out['quality_warnings'].extend(q['leak_samples'])
                    if q['pua_leaks']:
                        out['pua_lyric_leaks'] += q['pua_leaks']
                        out['quality_warnings'].extend(q['leak_samples'])
                except Exception as exc:
                    out['read_err'] += 1
                    out['errors'].append(f'p{pno}:{type(exc).__name__}:{exc}')
        elif include_scanned and scan_cands:
            for pno in scan_cands:
                try:
                    res = scanned_byzantine(pdf_path, pno, pdf_path.stem, state_before=state)
                    if res is None:
                        continue
                    out['byz_pages'] += 1
                    if out['family'] is None:
                        out['family'] = res.get('byzantine_family') or 'scanned'
                    try:
                        ET.fromstring(res['musicxml'])
                    except Exception as xe:
                        out['xml_bad'] += 1
                        out['errors'].append(f'p{pno}:bad_xml:{xe!r}')
                        continue
                    q = _check_byz_quality(res, pno)
                    abc_ok, _abc_n, abc_err = _verify_abc(
                        res.get('parts') or [], pdf_path.stem, res.get('names'), q['total_notes'],
                    )
                    if not abc_ok:
                        out['abc_bad'] += 1
                        out['errors'].append(f'p{pno}:bad_abc:{abc_err}')
                        continue
                    out['read_ok'] += 1
                    out['scan_ok'] += 1
                    state = res.get('byzantine_state') or state
                    out['notes'] += q['melody_notes']
                    out['ison'] += q['ison_notes']
                    out['lyrics'] += q['lyrics']
                    out['lyric_words'] += q['lyric_words']
                    if q['zero_note']:
                        out['zero_note_pages'] += 1
                        out['quality_warnings'].append(f'p{pno}:ZERO_NOTES(scan)')
                    if q['cid_leaks']:
                        out['cid_lyric_leaks'] += q['cid_leaks']
                        out['quality_warnings'].extend(q['leak_samples'])
                    if q['pua_leaks']:
                        out['pua_lyric_leaks'] += q['pua_leaks']
                        out['quality_warnings'].extend(q['leak_samples'])
                except Exception as exc:
                    out['byz_pages'] += 1
                    out['read_err'] += 1
                    out['errors'].append(f'p{pno}:{type(exc).__name__}:{exc}')
    except Exception as exc:
        out['read_err'] += 1
        out['errors'].append(f'open:{type(exc).__name__}:{exc}')
    return out


def _audit_hymn_one(args: tuple[str, str, bool, str | None]) -> dict[str, Any] | None:
    """End-to-end multi-page CLI test of `scorereader.cli.read_hymn(..., notation='byzantine', write_abc=True)`."""
    root_str, rel_path, include_scanned, pre_pages_arg = args
    import cv2
    import pdfplumber
    from bench.test_abc_roundtrip import _parts_strict_flags, musicxml_to_parts, parse_abc
    from scorereader.byzantine import _detect_family
    from scorereader.cli import _is_digital_prose_pg, _is_non_byzantine_pg, read_hymn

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
                if n_pages < 2:
                    return None
                pages_arg = None
                if not include_scanned:
                    fast_pages: list[int] = []
                    vec_byz_count = 0
                    for pno, pg in enumerate(pdf.pages, 1):
                        chars = pg.chars
                        if _detect_family(chars) is not None:
                            fast_pages.append(pno)
                            vec_byz_count += 1
                        elif _is_digital_prose_pg(pg, chars) or _is_non_byzantine_pg(pg, chars):
                            fast_pages.append(pno)
                    if vec_byz_count == 0:
                        return {'rel': rel_path, 'pages': n_pages, 'status': 'SKIPPED_NONVEC', 'issues': []}
                    if len(fast_pages) < n_pages:
                        pages_arg = _compress_page_spec(fast_pages)
        except Exception as exc:
            return {'rel': rel_path, 'pages': 0, 'status': 'OPEN_ERR', 'issues': [f'OPEN_ERR: {exc!r}']}

    issues: list[str] = []
    stem = pdf_path.stem
    try:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with contextlib.redirect_stderr(io.StringIO()):
                code, summary = read_hymn(
                    [pdf_path], out_dir, pages=pages_arg, write_abc=True, notation='byzantine',
                )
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

            # 1. Validate combined MusicXML & verify zero silent note/lyric/ison loss vs per-page sum.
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
                'family': summary.get('family'),
                'parts': summary.get('parts', 0),
                'bars': summary.get('bars', 0),
                'notes': exp_notes,
                'syllables': exp_syls,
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
    """Offline unit tests for Byzantine ABC round-trip, Melody+Ison multi-page joining, lyric leak checks, and CLI."""
    from fractions import Fraction
    from bench.test_abc_roundtrip import assert_roundtrip, parse_abc
    from scorereader.abc_export import to_abc
    from scorereader.cli import read_hymn
    from scorereader.hymn import join_pages
    from scorereader.music import musicxml

    # 1. _verify_abc validates free-meter Byzantine Melody + tied multi-bar Ison drones via parse_abc + assert_roundtrip.
    byz_p1 = {
        'parts': [
            [{'clef': 'G', 'key': -1, 'notes': [
                {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4, 'midi': 62,
                 'lyric': 'Lord', 'lyrics': [(1, 'Lord', 'single')]},
                {'onset': Fraction(2), 'length': Fraction(3, 2), 'voice': 1, 'step': 'E', 'alter': 0, 'octave': 4, 'midi': 64,
                 'lyric': 'have', 'lyrics': [(1, 'have', 'single')]},
                {'onset': Fraction(7, 2), 'length': Fraction(1, 2), 'voice': 1, 'step': 'F', 'alter': 0, 'octave': 4, 'midi': 65},
                {'onset': Fraction(4), 'length': Fraction(3), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67,
                 'lyric': 'mer-cy', 'lyrics': [(1, 'mer-cy', 'single')]},
            ]}],
            [{'clef': 'G', 'key': -1, 'notes': [
                {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4, 'midi': 62,
                 'tie_start': True, 'tie_stop': False},
                {'onset': Fraction(4), 'length': Fraction(3), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4, 'midi': 62,
                 'tie_start': False, 'tie_stop': True},
            ]}],
        ],
        'names': {1: 'Ison'},
        'key': -1,
        'byzantine': True,
    }
    ok1, n1, err1 = _verify_abc(byz_p1['parts'], 'ByzPage1', byz_p1['names'], expected_notes=6)
    assert ok1 and n1 == 6 and not err1, f'Expected Byzantine Melody+Ison ABC pass, got {(ok1, n1, err1)}'

    # 2. Mixed Melody+Ison Page 1 joined with Melody-only Page 2 (and vice versa): preserves Ison part name,
    #    pads omitted Ison bars cleanly, loses 0 notes/lyrics in MusicXML, and passes parse_abc + assert_roundtrip!
    byz_p2_no_ison = {
        'parts': [[{'clef': 'G', 'key': -1, 'notes': [
            {'onset': Fraction(0), 'length': Fraction(5, 2), 'voice': 1, 'step': 'F', 'alter': 0, 'octave': 4, 'midi': 65,
             'lyric': 'A-men', 'lyrics': [(1, 'A-men', 'single')]},
            {'onset': Fraction(5, 2), 'length': Fraction(2), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4, 'midi': 62},
        ]}]],
        'names': {},
        'key': -1,
        'byzantine': True,
    }
    for seq_name, pages_seq in (('ison_then_solo', [byz_p1, byz_p2_no_ison]), ('solo_then_ison', [byz_p2_no_ison, byz_p1])):
        j_parts, j_names = join_pages(pages_seq)
        assert len(j_parts) == 2 and j_names == {1: 'Ison'}, f'{seq_name}: bad names/parts {(len(j_parts), j_names)}'
        xml_txt = musicxml(j_parts, seq_name, j_names)
        xml_root = ET.fromstring(xml_txt)
        xml_notes = [n for n in xml_root.findall('.//part/measure/note') if n.find('rest') is None and n.find('grace') is None]
        assert len(xml_notes) == 8, f'{seq_name}: expected 8 joined pitched notes, got {len(xml_notes)}'
        abc_txt = to_abc(j_parts, seq_name, j_names)
        parsed_j = parse_abc(abc_txt, strict_meter=False, strict_note_durs=True)
        assert_roundtrip(j_parts, parsed_j, title=seq_name)

    # 3. strict_note_durs=True rejects malformed unsplit >4-beat tokens, and _check_byz_quality catches CID/PUA leaks.
    rejected = False
    try:
        parse_abc('X:1\nT:Bad\nM:none\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nD9 |]\n', strict_meter=False, strict_note_durs=True)
    except AssertionError:
        rejected = True
    assert rejected, 'Expected parse_abc(strict_note_durs=True) to reject unsplit D9'

    q_leak = _check_byz_quality({
        'notes': [
            {'lyric': 'Ky-(cid:7)', 'ison': False},
            {'lyric': '\ue001rie', 'ison': False},
            {'ison': True},
        ],
        'parts': [],
    }, pno=1)
    assert q_leak['cid_leaks'] == 1 and q_leak['pua_leaks'] == 1
    assert q_leak['melody_notes'] == 2 and q_leak['ison_notes'] == 1

    # 4. CLI read_hymn(..., notation='byzantine', write_abc=True) clean exit code 1 on blank multi-page images.
    import cv2
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        b1, b2 = tp / 'b1.png', tp / 'b2.png'
        blank = np.full((120, 120), 255, dtype=np.uint8)
        cv2.imwrite(str(b1), blank)
        cv2.imwrite(str(b2), blank)
        with contextlib.redirect_stderr(io.StringIO()):
            code_b, summ_b = read_hymn([b1, b2], tp / 'out_blank', name='blank_byz', write_abc=True, notation='byzantine')
        assert code_b == 1 and len(summ_b.get('pages', [])) == 2


def main() -> int:
    ap = argparse.ArgumentParser(description='Audit Antiochian Byzantine & Dual PDFs through ScoreReader.')
    ap.add_argument('--dir', default='out/antiochian-music')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0, help='Stratified sample size (0 = all Byzantine/Dual PDFs)')
    ap.add_argument('--stratified', action='store_true', help='Use stratified sampling when --limit > 0 (default)')
    ap.add_argument('--image-fallback', action='store_true',
                    help='Also audit non-vector BZByzantina and Outlined Byzantine PDFs via 300-DPI scanned_byzantine')
    ap.add_argument('--hymn', action='store_true',
                    help="Also run end-to-end multi-page scorereader.cli.read_hymn(--notation byzantine --abc) audit")
    ap.add_argument('--hymn-only', action='store_true',
                    help="Run only the end-to-end multi-page read_hymn(--notation byzantine --abc) audit")
    ap.add_argument('--self-test', action='store_true', help='Run offline self-tests and exit')
    ap.add_argument('--out', default=None, help='Output JSON report path')
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        print('test_antiochian_byzantine self-tests: PASS')
        return 0

    t0 = time.time()
    root = _resolve_archive_dir(args.dir)
    inv_path = root / 'library_inventory.json'
    if inv_path.is_file():
        inv = json.loads(inv_path.read_text(encoding='utf-8'))
        targets = [
            r['rel_path'] for r in inv['files']
            if r['category'] in ('vector_dual', 'vector_byzantine')
            or any('Neanes' in f for f in r.get('fonts', []))
            or (args.image_fallback and (
                any('BZ' in f for f in r.get('fonts', []))
                or r['rel_path'].endswith((
                    'doxa_on_aposticha-0725-dormition-anna-cremeens.pdf',
                    'doxa_on_lihc-0725-dormition-anna-cremeens.pdf',
                ))
            ))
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
            f'Auditing {len(targets_scheduled)} Antiochian Byzantine/Dual PDFs '
            f'(workers={args.workers}, image_fallback={args.image_fallback})...',
            flush=True,
        )
        jobs = [(str(root), rel, args.image_fallback) for rel in targets_scheduled]
        rows: list[dict[str, Any]] = []
        with mp.Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_audit_one, jobs, chunksize=1), 1):
                rows.append(res)
                if i % 500 == 0 or i == len(targets_scheduled):
                    ok_p = sum(r['read_ok'] for r in rows)
                    none_p = sum(r['read_none'] for r in rows)
                    err_p = sum(r['read_err'] + r['xml_bad'] + r['abc_bad'] for r in rows)
                    print(
                        f'  [{i}/{len(targets_scheduled)}] ok_pages={ok_p} none_pages={none_p} err_pages={err_p} ({time.time()-t0:.1f}s)',
                        flush=True,
                    )

        for r in rows:
            n_pg = int(r.get('pages', 0))
            fhp = r.pop('fast_hymn_pages', [])
            if n_pg < 2:
                pre_hymn_map[r['rel_path']] = '__SKIP_SINGLE__'
            elif not args.image_fallback:
                if r['byz_pages'] == 0:
                    pre_hymn_map[r['rel_path']] = f'__SKIP_NONVEC__:{n_pg}'
                else:
                    spec = _compress_page_spec(fhp) if len(fhp) < n_pg else ''
                    pre_hymn_map[r['rel_path']] = f'__PRE__:{n_pg}:{spec}'

        with_b = [r for r in rows if r['byz_pages'] > 0]
        clean_pdfs = [
            r for r in with_b
            if r['read_none'] == 0 and r['read_err'] == 0 and r['xml_bad'] == 0 and r['abc_bad'] == 0
        ]
        fam_cnt = Counter(r['family'] for r in with_b)
        tot_pages = sum(r['byz_pages'] for r in with_b)
        ok_pages = sum(r['read_ok'] for r in with_b)
        scan_pages = sum(r['scan_ok'] for r in with_b)
        none_pages = sum(r['read_none'] for r in with_b)
        err_pages = sum(r['read_err'] for r in with_b)
        bad_xml = sum(r['xml_bad'] for r in with_b)
        bad_abc = sum(r['abc_bad'] for r in with_b)
        tot_notes = sum(r['notes'] for r in with_b)
        tot_lyrics = sum(r['lyrics'] for r in with_b)
        tot_words = sum(r['lyric_words'] for r in with_b)
        tot_ison = sum(r['ison'] for r in with_b)
        zero_note_pages = sum(r['zero_note_pages'] for r in with_b)
        cid_leaks = sum(r['cid_lyric_leaks'] for r in with_b)
        pua_leaks = sum(r['pua_lyric_leaks'] for r in with_b)
        pass_pct = 100.0 * ok_pages / max(1, tot_pages)

        print(f'\n=== ANTIOCHIAN BYZANTINE AUDIT ({len(targets_scheduled)} PDFs in {time.time()-t0:.1f}s) ===')
        print(f'  PDFs with Byzantine pages : {len(with_b)} (by family: {dict(fam_cnt)})')
        print(f'  100% clean PDFs           : {len(clean_pdfs)}/{len(with_b)} ({100.0*len(clean_pdfs)/max(1,len(with_b)):.2f}%)')
        print(f'  Byzantine pages           : {tot_pages} | OK={ok_pages} ({pass_pct:.2f}%, scan={scan_pages}) | '
              f'None={none_pages} | Err={err_pages} | BadXML={bad_xml} | BadABC={bad_abc}')
        print(f'  Deep quality checks       : zero_note_pages={zero_note_pages} | cid_lyric_leaks={cid_leaks} | pua_lyric_leaks={pua_leaks}')
        print(f'  Totals extracted          : notes={tot_notes:,} | lyrics={tot_lyrics:,} (words={tot_words:,}) | ison_notes={tot_ison:,}')

        problems = [
            r for r in with_b
            if r['read_none'] > 0 or r['read_err'] > 0 or r['xml_bad'] > 0 or r['abc_bad'] > 0
        ]
        if problems:
            print(f'\n--- Problem PDFs ({len(problems)}) ---')
            for r in problems[:25]:
                print(f"  {r['rel_path']}: ok={r['read_ok']} none={r['none_pages']} err={r['errors']}")

        report_payload.update({
            'summary': {
                'targets': len(targets_scheduled),
                'pdfs_with_byz': len(with_b),
                'families': dict(fam_cnt),
                'pdfs_100': len(clean_pdfs),
                'byz_pages': tot_pages,
                'read_ok': ok_pages,
                'scan_ok': scan_pages,
                'pass_rate_pct': round(pass_pct, 4),
                'read_none': none_pages,
                'read_err': err_pages,
                'xml_bad': bad_xml,
                'abc_bad': bad_abc,
                'zero_note_pages': zero_note_pages,
                'cid_lyric_leaks': cid_leaks,
                'pua_lyric_leaks': pua_leaks,
                'total_notes': tot_notes,
                'total_lyrics': tot_lyrics,
                'total_lyric_words': tot_words,
                'total_ison': tot_ison,
            },
            'problems': problems,
        })
        if none_pages > 0 or err_pages > 0 or bad_xml > 0 or bad_abc > 0:
            has_failures = True

    if args.hymn or args.hymn_only:
        th = time.time()
        print(
            f'\nRunning --hymn multi-page Byzantine CLI end-to-end audit across {len(targets_scheduled)} PDFs '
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
        print(f'\n=== ANTIOCHIAN BYZANTINE HYMN CLI E2E SUMMARY ({time.time()-th:.1f}s) ===')
        print(f'  Multi-page Byzantine hymns OK : {len(h_ok)}/{h_tested} ({h_pct:.2f}%)')
        print(f'  No-Byzantine booklets (code1) : {len(h_no_music)} | Skipped non-vector: {len(h_skip)}')
        print(f'  Joined totals verified        : notes={sum(x["notes"] for x in h_ok):,} | lyric_notes={sum(x["syllables"] for x in h_ok):,}')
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
            'no_byzantine_booklets': len(h_no_music),
            'skipped_nonvec': len(h_skip),
            'joined_notes': sum(x['notes'] for x in h_ok),
            'joined_syllables': sum(x['syllables'] for x in h_ok),
            'failures': h_fail,
        }

    out_path = _resolve_out_path(args.out, root, 'byzantine_vector_audit.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report_payload, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote report -> {out_path}', flush=True)
    return 1 if has_failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
