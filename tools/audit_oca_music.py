#!/usr/bin/env python3
"""First-class OCA Liturgical Music audit and end-to-end CLI hymn test suite.

Audits downloaded OCA PDFs in out/oca-music/ through ScoreReader, verifying:
  1. Per-page vector Western, vector Byzantine, and 300-DPI image OMR recognition,
     cleanly separating confirmed NO_STAVES cover/prose pages from real music pages.
  2. Strict MusicXML validity (xml.etree.ElementTree.fromstring) AND full standalone
     ABC 2.1 round-trip verification via bench.test_abc_roundtrip.parse_abc().
  3. Deep musical quality counters: unmapped music-font codepoints, non-tacet 0-note
     music pages, stemless-note warnings, and (cid: / Private-Use-Area lyric leaks.
  4. Optional --hymn end-to-end multi-page CLI verification (scorereader.cli.read_hymn
     + hymn.join_pages + combined MusicXML + combined ABC round-trip + zero note/lyric
     loss across pages + per-page output check).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import multiprocessing as mp
import os
import random
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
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

_IMG_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def _clean_font(raw: str) -> str:
    return re.sub(r'^[A-Z]{6}\+', '', (raw or '').strip())


def _code_label(txt: str) -> str:
    if txt.startswith('(cid:') and txt.endswith(')'):
        return txt
    if len(txt) == 1:
        return f'U+{ord(txt):04X}'
    return 'STR'


def _verify_abc(parts: list[list[dict]], title: str, names: dict[int, str] | None,
                expected_notes: int) -> tuple[bool, int, str]:
    """Exports `parts` via `to_abc` and validates round-trip syntax & note presence via `parse_abc`."""
    from bench.test_abc_roundtrip import _parts_strict_flags, parse_abc
    from scorereader.abc_export import to_abc

    try:
        abc_text = to_abc(parts, title, names)
        strict_m, _ = _parts_strict_flags(parts)
        parsed = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=True)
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
    return {
        'notes': n_notes,
        'lyrics': n_lyr,
        'lyric_words': n_words,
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
    from scorereader.vector import ALOISEN, _is_aloisen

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
            if 'lyric' in clean_fn.lower() or 'text' in clean_fn.lower():
                continue
            unmapped[(clean_fn, 'FONT', 'UNRECOGNIZED_FONT')] += 1
    return unmapped


def _init_worker(img_cache: dict[tuple[str, int], dict[str, Any]]) -> None:
    global _IMG_CACHE
    _IMG_CACHE = img_cache


def _run_live_image_page(pdf_path: Path, pno: int, n_chars: int = 0,
                         has_byz_font: bool = False) -> tuple[str, dict | None]:
    """Runs live 300-DPI prepare() + read_page()/attach_pdf_lyrics() or scanned_byzantine()."""
    from scorereader.cli import attach_pdf_lyrics, prepare, scanned_byzantine
    from scorereader.reader import read_page

    ready = prepare(pdf_path, pno)
    if ready is None:
        return 'OPEN_ERR', None
    if ready['staves']:
        ires = read_page(ready['clean'], ready['places'], title=pdf_path.stem)
        attach_pdf_lyrics(pdf_path, pno, ready, ires, page_idx=max(0, pno - 1))
        return 'IMG_WEST', ires
    # Skip expensive scanned-Byzantine CNN + re-open on digital Latin/Cyrillic prose pages.
    if n_chars >= 150 and not has_byz_font:
        return 'NO_STAVES', None
    sb = scanned_byzantine(pdf_path, pno, pdf_path.stem, grey=ready['grey'])
    if sb is not None:
        return 'IMG_BYZ', sb
    return 'NO_STAVES', None


def _multiset_f1(a: Counter, b: Counter) -> tuple[float, int, int, int]:
    tp = sum((a & b).values())
    na, nb = sum(a.values()), sum(b.values())
    if na == 0 and nb == 0:
        return 100.0, 0, 0, 0
    f1 = 200.0 * tp / (na + nb) if (na + nb) else 0.0
    return f1, tp, na, nb


def _extract_two_witness_parts_and_melody(res: dict) -> tuple[list[list[dict]], list[dict]]:
    """Extracts non-Ison staves (with ties joined) and Voice-1 top-staff soprano melody notes via MusicXML."""
    from bench import eval_f1

    with tempfile.NamedTemporaryFile('w', suffix='.musicxml', delete=False, encoding='utf-8') as tmp:
        tmp.write(res['musicxml'])
        tmp_path = Path(tmp.name)
    try:
        parsed = eval_f1.read_musicxml(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    names = res.get('names') or {}
    non_ison: list[list[dict]] = []
    for idx, staff_notes in enumerate(parsed['notes']):
        if str(names.get(idx) or '').strip().lower() == 'ison':
            continue
        non_ison.append(eval_f1.join_ties(staff_notes))

    melody: list[dict] = []
    if non_ison:
        top_notes = non_ison[0]
        v1 = [n for n in top_notes if str(n.get('voice', '1')) == '1']
        if not v1:
            v1 = list(top_notes)
        v1.sort(key=lambda n: (Fraction(n['on']), int(n['midi'])))
        for n in v1:
            if melody and Fraction(n['on']) == Fraction(melody[-1]['on']):
                melody[-1] = n  # keep top soprano note of same-onset voice-1 chord
            else:
                melody.append(n)
    return non_ison, melody


def _two_witness_worker_init() -> None:
    """Initializes a spawned Two-Witness worker with single-threaded OpenCV/OMR execution."""
    os.environ['SCOREREADER_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


def _two_witness_one(args: tuple[int, str, str]) -> dict[str, Any]:
    """Runs vector vs 300-DPI image Two-Witness cross-check on the first vector Western page of an OCA PDF."""
    orig_idx, root_str, rel_path = args
    import pdfplumber
    from scorereader.cli import prepare
    from scorereader.reader import read_page
    from scorereader.vector import _signs, read_pdf_page

    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    pdf_path = Path(root_str) / rel_path
    cand_pages: list[int] = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for pno, pg in enumerate(pdf.pages, 1):
                signs, _plain, mfonts = _signs(pg)
                if signs or mfonts:
                    cand_pages.append(pno)
    except Exception as exc:
        return {'idx': orig_idx, 'rel': rel_path, 'page': 0, 'status': 'OPEN_ERR', 'error': repr(exc)}

    if not cand_pages:
        return {'idx': orig_idx, 'rel': rel_path, 'page': 0, 'status': 'SKIP_NONVEC'}

    pno_hit: int | None = None
    vec: dict | None = None
    for pno in cand_pages:
        try:
            cand = read_pdf_page(pdf_path, pno, title=pdf_path.stem)
        except Exception as exc:
            return {'idx': orig_idx, 'rel': rel_path, 'page': pno, 'status': 'VEC_ERR', 'error': repr(exc)}
        if cand is not None and (cand.get('notes') or any(b.get('notes') for pt in (cand.get('parts') or ()) for b in pt)):
            pno_hit = pno
            vec = cand
            break

    if vec is None or pno_hit is None:
        return {'idx': orig_idx, 'rel': rel_path, 'page': 0, 'status': 'SKIP_NONVEC'}

    try:
        ready = prepare(pdf_path, pno_hit)
        if ready is None or not ready.get('staves'):
            return {'idx': orig_idx, 'rel': rel_path, 'page': pno_hit, 'status': 'IMG_NOSTAVES'}
        img = read_page(ready['clean'], ready['places'], title=pdf_path.stem)
    except Exception as exc:
        return {'idx': orig_idx, 'rel': rel_path, 'page': pno_hit, 'status': 'IMG_ERR', 'error': repr(exc)}

    vec_staves, vec_mel = _extract_two_witness_parts_and_melody(vec)
    img_staves, img_mel = _extract_two_witness_parts_and_melody(img)

    vec_mel_p = Counter(int(n['midi']) for n in vec_mel)
    img_mel_p = Counter(int(n['midi']) for n in img_mel)
    vec_mel_pd = Counter((int(n['midi']), round(float(n['len']), 4)) for n in vec_mel)
    img_mel_pd = Counter((int(n['midi']), round(float(n['len']), 4)) for n in img_mel)

    vec_all_p = Counter((s, int(n['midi'])) for s, st in enumerate(vec_staves) for n in st)
    img_all_p = Counter((s, int(n['midi'])) for s, st in enumerate(img_staves) for n in st)
    vec_all_pd = Counter((s, int(n['midi']), round(float(n['len']), 4)) for s, st in enumerate(vec_staves) for n in st)
    img_all_pd = Counter((s, int(n['midi']), round(float(n['len']), 4)) for s, st in enumerate(img_staves) for n in st)

    vec_flat_pd = Counter((int(n['midi']), round(float(n['len']), 4)) for st in vec_staves for n in st)
    img_flat_pd = Counter((int(n['midi']), round(float(n['len']), 4)) for st in img_staves for n in st)

    mel_p_f1, _, n_vec_mel, n_img_mel = _multiset_f1(vec_mel_p, img_mel_p)
    mel_pd_f1, _, _, _ = _multiset_f1(vec_mel_pd, img_mel_pd)
    all_p_f1, _, n_vec_all, n_img_all = _multiset_f1(vec_all_p, img_all_p)
    all_pd_f1, _, _, _ = _multiset_f1(vec_all_pd, img_all_pd)
    flat_pd_f1, _, _, _ = _multiset_f1(vec_flat_pd, img_flat_pd)

    return {
        'idx': orig_idx,
        'rel': rel_path,
        'page': pno_hit,
        'status': 'OK',
        'vec_staves': vec.get('staves', 0),
        'img_staves': img.get('staves', 0),
        'vec_sys': vec.get('systems', 0),
        'img_sys': img.get('systems', 0),
        'vec_key': vec.get('key', 0),
        'img_key': img.get('key', 0),
        'vec_clefs': list(vec.get('clefs') or ())[:4],
        'img_clefs': list(img.get('clefs') or ())[:4],
        'n_vec_mel': n_vec_mel,
        'n_img_mel': n_img_mel,
        'n_vec_all': n_vec_all,
        'n_img_all': n_img_all,
        'mel_p_f1': round(mel_p_f1, 4),
        'mel_pd_f1': round(mel_pd_f1, 4),
        'all_p_f1': round(all_p_f1, 4),
        'all_pd_f1': round(all_pd_f1, 4),
        'flat_pd_f1': round(flat_pd_f1, 4),
        'mel_only_vec': sorted((vec_mel_pd - img_mel_pd).elements())[:8],
        'mel_only_img': sorted((img_mel_pd - vec_mel_pd).elements())[:8],
        'all_only_vec': sorted((vec_all_pd - img_all_pd).elements())[:8],
        'all_only_img': sorted((img_all_pd - vec_all_pd).elements())[:8],
    }


def _select_two_witness_candidates(pdfs: list[str], target: int) -> list[str]:
    """Builds a deterministic stratified ordering of `pdfs` so `--two-witness-limit N` is 100% reproducible."""
    n = len(pdfs)
    if target <= 0 or target >= n:
        return list(pdfs)
    primary_idx = [int(i * n / target) for i in range(target)]
    seen = set(primary_idx)
    rest_idx = [i for i in range(n) if i not in seen]
    random.Random(42).shuffle(rest_idx)
    return [pdfs[i] for i in primary_idx + rest_idx]


def run_two_witness_audit(root: Path, pdfs: list[str], limit: int, workers: int) -> dict[str, Any]:
    """Runs deterministic Two-Witness melody & full-part cross-check across OCA vector Western PDFs."""
    t0 = time.time()
    ordered = _select_two_witness_candidates(pdfs, limit)
    target = limit if limit > 0 else len(ordered)
    tested_by_idx: dict[int, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    skipped_nonvec = 0

    print(
        f'\nRunning OCA Two-Witness melody cross-check (target={target}, workers={workers})...',
        flush=True,
    )
    cursor = 0
    done_in_run = 0
    ctx = mp.get_context('spawn')
    with ctx.Pool(workers, initializer=_two_witness_worker_init) as pool:
        while len(tested_by_idx) < target and cursor < len(ordered):
            remaining = target - len(tested_by_idx)
            batch_sz = remaining if limit <= 0 else min(len(ordered) - cursor, max(remaining, int(remaining * 1.25) + 4))
            jobs = [(cursor + i, str(root), ordered[cursor + i]) for i in range(batch_sz)]
            cursor += batch_sz
            for r in pool.imap_unordered(_two_witness_one, jobs, chunksize=1):
                done_in_run += 1
                orig_idx = int(r.pop('idx'))
                st = r.get('status')
                if st == 'SKIP_NONVEC':
                    skipped_nonvec += 1
                elif st in ('OPEN_ERR', 'VEC_ERR', 'IMG_ERR', 'IMG_NOSTAVES'):
                    errors.append(r)
                elif st == 'OK':
                    tested_by_idx[orig_idx] = r
                if done_in_run % 20 == 0 or len(tested_by_idx) >= target:
                    print(
                        f'  [two-witness] processed={done_in_run} ok={min(len(tested_by_idx), target)}/{target} '
                        f'(skipped_nonvec={skipped_nonvec}, errors={len(errors)}, {time.time()-t0:.1f}s)',
                        flush=True,
                    )

    cases = [tested_by_idx[i] for i in sorted(tested_by_idx)][:target]
    n_ok = len(cases)
    avg = lambda k: round(sum(c[k] for c in cases) / max(1, n_ok), 4)
    disagree_mel_p = [c for c in cases if c['mel_p_f1'] < 100.0]
    disagree_mel_pd = [c for c in cases if c['mel_pd_f1'] < 100.0]
    disagree_all_pd = [c for c in cases if c['all_pd_f1'] < 100.0]

    print(f'\n================ OCA TWO-WITNESS SUMMARY ({n_ok} PDFs in {time.time()-t0:.1f}s) ================')
    print(f'  Melody Pitch F1     : {avg("mel_p_f1"):.2f}%  (100% exact: {n_ok - len(disagree_mel_p)}/{n_ok})')
    print(f'  Melody Pitch+Dur F1 : {avg("mel_pd_f1"):.2f}%  (100% exact: {n_ok - len(disagree_mel_pd)}/{n_ok})')
    print(f'  All-Parts Pitch F1  : {avg("all_p_f1"):.2f}%')
    print(f'  All-Parts P+Dur F1  : {avg("all_pd_f1"):.2f}%  (100% exact: {n_ok - len(disagree_all_pd)}/{n_ok})')
    print(f'  Flat Pitch+Dur F1   : {avg("flat_pd_f1"):.2f}%')
    print(f'  Errors / NoStaves   : {len(errors)} | Skipped non-vector: {skipped_nonvec}')
    if disagree_mel_pd:
        print(f'\n  --- MELODY DISAGREEMENTS ({len(disagree_mel_pd)}) ---')
        for c in disagree_mel_pd[:25]:
            print(
                f"    {c['rel']} (p{c['page']}): mel_p={c['mel_p_f1']:.2f}% mel_pd={c['mel_pd_f1']:.2f}% "
                f"all_pd={c['all_pd_f1']:.2f}% flat_pd={c['flat_pd_f1']:.2f}% "
                f"stv={c['vec_staves']}/{c['img_staves']} sys={c['vec_sys']}/{c['img_sys']} "
                f"key={c['vec_key']}/{c['img_key']} n_mel={c['n_vec_mel']}/{c['n_img_mel']}"
            )
            if c['mel_only_vec'] or c['mel_only_img']:
                print(f"      mel_only_vec={c['mel_only_vec']}  mel_only_img={c['mel_only_img']}")
    if errors:
        print(f'\n  --- TWO-WITNESS ERRORS ({len(errors)}) ---')
        for er in errors[:10]:
            print(f"    {er}")

    return {
        'total_tested': n_ok,
        'skipped_nonvec': skipped_nonvec,
        'errors': errors,
        'mean_melody_pitch_f1': avg('mel_p_f1'),
        'mean_melody_pd_f1': avg('mel_pd_f1'),
        'mean_all_parts_pitch_f1': avg('all_p_f1'),
        'mean_all_parts_pd_f1': avg('all_pd_f1'),
        'mean_flat_pd_f1': avg('flat_pd_f1'),
        'exact_melody_pitch': n_ok - len(disagree_mel_p),
        'exact_melody_pd': n_ok - len(disagree_mel_pd),
        'exact_all_parts_pd': n_ok - len(disagree_all_pd),
        'melody_disagreements': disagree_mel_pd,
        'all_cases': cases,
    }


def _audit_one(args: tuple[str, str, bool, bool]) -> dict[str, Any]:
    root_str, rel_path, live_image_fallback, use_img_cache = args
    import pdfplumber
    from scorereader.byzantine import read_byzantine_page
    from scorereader.vector import _signs, read_pdf_page

    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    pdf_path = Path(root_str) / rel_path
    rec: dict[str, Any] = {
        'rel': rel_path,
        'pages': 0,
        'vec_ok': 0,
        'byz_ok': 0,
        'img_ok': 0,
        'text_only': 0,
        'no_staves_prose': 0,
        'vec_none_music': 0,
        'err': 0,
        'bad_xml': 0,
        'bad_abc': 0,
        'notes': 0,
        'lyrics': 0,
        'lyric_words': 0,
        'img_lyrics': 0,
        'zero_note_pages': 0,
        'tacet_pages': 0,
        'stemless_warnings': 0,
        'chant_stemless_pages': 0,
        'cid_lyric_leaks': 0,
        'pua_lyric_leaks': 0,
        'fonts': Counter(),
        'unmapped': Counter(),
        'quality_warnings': [],
        'failures': [],
        'new_img_cache': [],
    }
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            rec['pages'] = len(pdf.pages)
            page_meta = []
            for pno, pg in enumerate(pdf.pages, 1):
                fc = Counter(
                    _clean_font(c.get('fontname') or '')
                    for c in pg.chars if (c.get('text') or '').strip()
                )
                rec['fonts'].update(fc)
                n_imgs = len(pg.images)
                has_large_img = any(
                    float(im.get('width', 0)) >= 120.0 and float(im.get('height', 0)) >= 60.0
                    for im in pg.images
                )
                n_lines = len(pg.lines) + len(pg.rects) + len(pg.curves)
                signs, _plain, mfonts = _signs(pg)
                unm = _collect_unmapped_glyphs(pg.chars, signs, mfonts)
                rec['unmapped'].update(unm)
                n_cid = sum(1 for c in pg.chars if (c.get('text') or '').startswith('(cid:'))
                n_pua = sum(
                    1 for c in pg.chars
                    if any('\ue000' <= ch <= '\uf8ff' for ch in (c.get('text') or ''))
                )
                has_byz_font = any(BYZ_FONT_RE.search(fn) for fn in fc)
                page_meta.append((
                    pno, dict(fc), n_imgs, has_large_img, n_lines,
                    len(signs), len(mfonts), n_cid, n_pua, has_byz_font, len(pg.chars),
                ))
    except Exception as exc:
        rec['err'] += 1
        rec['failures'].append({'page': 0, 'kind': 'OPEN_ERR', 'msg': repr(exc)})
        rec['fonts'] = dict(rec['fonts'])
        rec['unmapped'] = []
        return rec

    def _record_music_result(pno: int, res: dict, mode: str) -> None:
        try:
            ET.fromstring(res['musicxml'])
        except Exception as exc:
            rec['bad_xml'] += 1
            rec['failures'].append({'page': pno, 'kind': 'BAD_XML', 'mode': mode, 'msg': repr(exc)})
            return

        q = _check_result_lyrics_and_quality(res, pno)
        abc_ok, _abc_notes, abc_err = _verify_abc(
            res.get('parts') or [], pdf_path.stem, res.get('names'), q['notes'],
        )
        if not abc_ok:
            rec['bad_abc'] += 1
            rec['failures'].append({'page': pno, 'kind': 'BAD_ABC', 'mode': mode, 'msg': abc_err})
            return

        if mode == 'vec':
            rec['vec_ok'] += 1
        elif mode == 'byz':
            rec['byz_ok'] += 1
        else:
            rec['img_ok'] += 1
            rec['img_lyrics'] += q['lyrics']

        rec['notes'] += q['notes']
        rec['lyrics'] += q['lyrics']
        rec['lyric_words'] += q['lyric_words']
        if q['tacet']:
            rec['tacet_pages'] += 1
        if q['zero_note']:
            rec['zero_note_pages'] += 1
            rec['quality_warnings'].append(f'p{pno}:ZERO_NOTES({mode})')
        if q['stemless_warn']:
            rec['stemless_warnings'] += 1
            rec['quality_warnings'].append(q['stemless_detail'])
        if q['chant_stemless']:
            rec['chant_stemless_pages'] += 1
        if q['cid_leaks']:
            rec['cid_lyric_leaks'] += q['cid_leaks']
            rec['quality_warnings'].extend(q['leak_samples'])
        if q['pua_leaks']:
            rec['pua_lyric_leaks'] += q['pua_leaks']
            rec['quality_warnings'].extend(q['leak_samples'])

    for pno, fc, n_imgs, has_large_img, n_lines, n_signs, n_mfonts, n_cid, n_pua, has_byz_font, n_chars in page_meta:
        try:
            res = read_pdf_page(pdf_path, pno, title=pdf_path.stem) if (n_signs > 0 or n_mfonts > 0) else None
            if res is not None:
                _record_music_result(pno, res, 'vec')
                continue

            bres = read_byzantine_page(pdf_path, pno, title=pdf_path.stem) if (has_byz_font or n_pua > 0) else None
            if bres is not None:
                _record_music_result(pno, bres, 'byz')
                continue

            is_scan = (n_imgs >= 1 and n_chars < 80) or (has_large_img and n_signs == 0)
            is_outlined = (not is_scan and n_lines >= 40 and n_signs == 0)
            has_unparsed_music = (n_signs > 0 or n_mfonts > 0 or n_cid > 10)
            candidate_nonvec = (is_scan or is_outlined or has_unparsed_music or n_lines >= 20)
            top_fonts = sorted(fc.items(), key=lambda kv: -kv[1])[:6]

            if not live_image_fallback and use_img_cache and (rel_path, pno) in _IMG_CACHE:
                cached = _IMG_CACHE[(rel_path, pno)]
                st = cached.get('status')
                if st == 'NO_STAVES':
                    rec['no_staves_prose'] += 1
                    continue
                if st == 'OK':
                    if cached.get('bad_xml'):
                        rec['bad_xml'] += 1
                        rec['failures'].append({'page': pno, 'kind': 'BAD_XML', 'mode': 'img_cache',
                                                'msg': cached.get('xml_err', 'cached bad_xml')})
                        continue
                    if cached.get('bad_abc'):
                        rec['bad_abc'] += 1
                        rec['failures'].append({'page': pno, 'kind': 'BAD_ABC', 'mode': 'img_cache',
                                                'msg': cached.get('abc_err', 'cached bad_abc')})
                        continue
                    c_notes = int(cached.get('notes', 0))
                    c_lyrs = int(cached.get('pdf_lyrs', 0))
                    if cached.get('byzantine'):
                        rec['byz_ok'] += 1
                    else:
                        rec['img_ok'] += 1
                        rec['img_lyrics'] += c_lyrs
                    rec['notes'] += c_notes
                    rec['lyrics'] += c_lyrs
                    rec['lyric_words'] += int(cached.get('lyric_words', c_lyrs))
                    if c_notes == 0 and not cached.get('tacet'):
                        rec['zero_note_pages'] += 1
                        rec['quality_warnings'].append(f'p{pno}:ZERO_NOTES(img_cache)')
                    continue

            if candidate_nonvec and (live_image_fallback or use_img_cache):
                kind_tag = 'SCAN_FAIL' if is_scan else ('OUTLINED_FAIL' if is_outlined else 'VEC_NONE')
                img_status, ires = _run_live_image_page(
                    pdf_path, pno, n_chars=n_chars, has_byz_font=has_byz_font,
                )
                if img_status == 'NO_STAVES':
                    rec['no_staves_prose'] += 1
                    rec['new_img_cache'].append({
                        'rel': rel_path, 'page': pno, 'kind': kind_tag, 'status': 'NO_STAVES',
                    })
                    continue
                if img_status in ('IMG_WEST', 'IMG_BYZ') and ires is not None:
                    before_bad_xml, before_bad_abc = rec['bad_xml'], rec['bad_abc']
                    _record_music_result(pno, ires, 'byz' if img_status == 'IMG_BYZ' else 'img')
                    q_live = _check_result_lyrics_and_quality(ires, pno)
                    rec['new_img_cache'].append({
                        'rel': rel_path,
                        'page': pno,
                        'kind': kind_tag,
                        'status': 'OK',
                        'byzantine': img_status == 'IMG_BYZ',
                        'notes': q_live['notes'],
                        'pdf_lyrs': q_live['lyrics'],
                        'lyric_words': q_live['lyric_words'],
                        'staves': ires.get('staves', 0),
                        'tacet': q_live['tacet'],
                        'bad_xml': rec['bad_xml'] > before_bad_xml,
                        'bad_abc': rec['bad_abc'] > before_bad_abc,
                    })
                    continue

            if not candidate_nonvec:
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
    rec['unmapped'] = [
        (fn, code, ch, cnt) for (fn, code, ch), cnt in rec['unmapped'].most_common(20)
    ]
    return rec


def _compress_page_spec(page_nums: list[int]) -> str:
    """Formats sorted page numbers [1, 2, 3, 7, 8] into a CLI --pages spec '1-3,7-8'."""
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


def _audit_hymn_one(args: tuple[str, str, bool]) -> dict[str, Any] | None:
    """End-to-end multi-page CLI test of `scorereader.cli.read_hymn(..., write_abc=True)`."""
    root_str, rel_path, include_image_pages = args
    import pdfplumber
    from bench.test_abc_roundtrip import _parts_strict_flags, musicxml_to_parts, parse_abc
    from scorereader.cli import _is_digital_prose_page, drawn, drawn_byzantine, read_hymn

    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    pdf_path = Path(root_str) / rel_path
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            n_pages = len(pdf.pages)
    except Exception as exc:
        return {'rel': rel_path, 'pages': 0, 'status': 'OPEN_ERR', 'issues': [f'OPEN_ERR: {exc!r}']}

    if n_pages < 2:
        return None

    pages_arg: str | None = None
    if not include_image_pages:
        # In fast vector hymn mode, select vector + digital-prose pages without running 300-DPI pdftoppm on scans.
        fast_pages: list[int] = []
        vec_music_count = 0
        for pno in range(1, n_pages + 1):
            if drawn(pdf_path, pno, None) is not None or drawn_byzantine(pdf_path, pno, None) is not None:
                fast_pages.append(pno)
                vec_music_count += 1
            elif _is_digital_prose_page(pdf_path, pno):
                fast_pages.append(pno)
        if vec_music_count == 0:
            return {'rel': rel_path, 'pages': n_pages, 'status': 'SKIPPED_NONVEC', 'issues': []}
        if len(fast_pages) < n_pages:
            pages_arg = _compress_page_spec(fast_pages)

    issues: list[str] = []
    stem = pdf_path.stem
    try:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with contextlib.redirect_stderr(io.StringIO()):
                code, summary = read_hymn([pdf_path], out_dir, pages=pages_arg, write_abc=True)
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
            return {
                'rel': rel_path,
                'pages': n_pages,
                'read_pages': len(read_pages),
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


def load_img_cache(cache_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding='utf-8'))
        out: dict[tuple[str, int], dict[str, Any]] = {}
        for entry in raw.get('pages', []):
            rel = entry.get('rel')
            pno = entry.get('page')
            if rel and pno is not None:
                out[(str(rel), int(pno))] = entry
        return out
    except Exception:
        return {}


def save_img_cache(cache_path: Path, cache_map: dict[tuple[str, int], dict[str, Any]]) -> None:
    pages = sorted(cache_map.values(), key=lambda r: (r['rel'], int(r['page'])))
    summary = Counter(p.get('status', 'UNKNOWN') for p in pages)
    notes = sum(int(p.get('notes', 0)) for p in pages if p.get('status') == 'OK')
    pdf_lyrs = sum(int(p.get('pdf_lyrs', 0)) for p in pages if p.get('status') == 'OK')
    payload = {
        'summary': dict(summary),
        'notes': notes,
        'pdf_lyrs': pdf_lyrs,
        'pages': pages,
    }
    tmp = cache_path.with_name(cache_path.name + '.part')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    os.replace(tmp, cache_path)


def run_self_tests() -> None:
    """Offline unit tests for ABC verification, quality counters, hymn joining, and URL normalization."""
    from fractions import Fraction
    from scorereader.hymn import join_pages
    from tools.download_oca_music import run_self_tests as test_downloader

    test_downloader()

    # 1. _verify_abc accepts valid standard + 8-beat breve Ison parts, and rejects malformed/unsplit ABC.
    from bench.test_abc_roundtrip import parse_abc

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

    # Verify strict_note_durs=True rejects invalid unsplit >4-beat ABC tokens like D9
    rejected_d9 = False
    try:
        parse_abc('X:1\nT:Bad\nM:none\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nD9 |]\n', strict_meter=False, strict_note_durs=True)
    except AssertionError:
        rejected_d9 = True
    assert rejected_d9, 'Expected parse_abc(strict_note_durs=True) to reject unsplit D9 token'

    # Verify empty-ABC-when-expected-notes>0 is caught as bad_abc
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

    # 3. join_pages: mixed SATB + (1-staff chant + Ison) never mislabels Alto choir part as 'Ison',
    #    clears orphan leading tie_stop on --pages slices, and blocks false cross-page ties across rest bars.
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
    assert j_parts[0][0]['notes'][0]['tie_stop'] is False, 'Orphan leading tie_stop at hymn start was not cleared'
    assert j_parts[1][0]['notes'][0]['tie_start'] is False, 'Tie across intervening all-rest bar kept tie_start'
    assert j_parts[1][2]['notes'][0]['tie_stop'] is False, 'Tie across intervening all-rest bar kept tie_stop'

    # 4. Intra-bar voice-split tie preservation on boundary bars (e.g. voice 1 -> voice 2 within page 2 bar 0).
    p1_bar = {'parts': [[{'clef': 'F', 'key': 0, 'notes': [
        {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 3, 'midi': 48},
    ]}]], 'names': {}}
    p2_vsplit = {'parts': [[{'clef': 'F', 'key': 0, 'notes': [
        {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 3, 'midi': 55, 'tie_start': True},
        {'onset': Fraction(4), 'length': Fraction(2), 'voice': 2, 'step': 'G', 'alter': 0, 'octave': 3, 'midi': 55, 'tie_stop': True},
    ]}]], 'names': {}}
    vs_parts, _ = join_pages([p1_bar, p2_vsplit])
    assert vs_parts[0][1]['notes'][0]['tie_start'] is True and vs_parts[0][1]['notes'][1]['tie_stop'] is True, (
        f'Intra-bar voice-split tie destroyed by join_pages: {vs_parts[0][1]["notes"]}'
    )

    # 5. CLI read_hymn(..., write_abc=True) emits per-page .abc files and integer `systems` on image pages.
    import cv2
    from bench.drawn_check import draw as draw_synth_page
    from scorereader.cli import read_hymn

    synth_grey = draw_synth_page()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        img1 = tp / 'p1.png'
        img2 = tp / 'p2.png'
        cv2.imwrite(str(img1), synth_grey)
        cv2.imwrite(str(img2), synth_grey)
        out_h = tp / 'out'
        code_h, summ_h = read_hymn([img1, img2], out_h, name='synth_hymn', write_abc=True)
        assert code_h == 0, f'read_hymn failed on synthetic 2-page hymn: {code_h}'
        assert (out_h / 'synth_hymn.abc').is_file()
        assert (out_h / 'synth_hymn-p1.abc').is_file() and (out_h / 'synth_hymn-p2.abc').is_file()
        assert all(isinstance(pg.get('systems'), int) for pg in summ_h['pages'] if pg.get('read')), summ_h['pages']

    # 6. Two-Witness MusicXML melody extraction: excludes Ison part, joins ties, and keeps top soprano chord note.
    from scorereader.music import musicxml as build_musicxml
    tw_parts = [
        [{
            'clef': 'G', 'key': 0, 'time': (4, 4, None),
            'notes': [
                {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67, 'tie_start': True},
                {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'E', 'alter': 0, 'octave': 4, 'midi': 64},
                {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67, 'tie_stop': True},
                {'onset': Fraction(0), 'length': Fraction(4), 'voice': 2, 'step': 'C', 'alter': 0, 'octave': 4, 'midi': 60},
            ],
        }],
        [{
            'clef': 'G', 'key': 0, 'time': (4, 4, None),
            'notes': [
                {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4, 'midi': 62},
            ],
        }],
    ]
    tw_res = {'musicxml': build_musicxml(tw_parts, 'TWTest', {1: 'Ison'}), 'names': {1: 'Ison'}}
    tw_staves, tw_mel = _extract_two_witness_parts_and_melody(tw_res)
    assert len(tw_staves) == 1, f'Expected Ison part excluded, got {len(tw_staves)} parts'
    assert len(tw_mel) == 1 and tw_mel[0]['midi'] == 67 and float(tw_mel[0]['len']) == 4.0, (
        f'Expected tied soprano G4=4.0, got {tw_mel}'
    )
    f1_self, _, _, _ = _multiset_f1(Counter(n['midi'] for n in tw_mel), Counter([67]))
    assert f1_self == 100.0, f'Expected 100.0 self F1, got {f1_self}'


def main() -> int:
    ap = argparse.ArgumentParser(description='Audit OCA Liturgical Music PDFs through ScoreReader.')
    ap.add_argument('--dir', default='out/oca-music')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0, help='Stratified sample size (0 = all PDFs)')
    ap.add_argument('--image-fallback', action='store_true', help='Run live 300-DPI image OMR on all non-vector pages')
    ap.add_argument('--img-cache', default=None, help='Path to cached image-fallback JSON (defaults to <dir>/audit_all_img.json)')
    ap.add_argument('--no-img-cache', action='store_true', help='Disable cached audit_all_img.json lookup (pure vector mode)')
    ap.add_argument('--update-img-cache', action='store_true', help='Persist any newly evaluated image pages back into audit_all_img.json')
    ap.add_argument('--hymn', action='store_true', help='Also run end-to-end multi-page scorereader.cli.read_hymn(--abc) audit')
    ap.add_argument('--hymn-only', action='store_true', help='Run only the end-to-end multi-page read_hymn(--abc) audit')
    ap.add_argument('--two-witness', action='store_true', help='Run reproducible vector-vs-image Two-Witness melody cross-check on OCA PDFs')
    ap.add_argument('--two-witness-limit', type=int, default=100, help='Number of OCA vector PDFs for --two-witness (0 = all)')
    ap.add_argument('--two-witness-strict', action='store_true', help='Exit non-zero if --two-witness finds any melody/part disagreement')
    ap.add_argument('--self-test', action='store_true', help='Run offline self-tests and exit')
    ap.add_argument('--out', default='out/oca-music/audit_report.json')
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        print('audit_oca_music self-tests: PASS')
        return 0

    t0 = time.time()
    root = Path(args.dir)
    pdfs = sorted(str(p.relative_to(root)) for p in root.rglob('*.pdf'))
    if args.limit > 0 and len(pdfs) > args.limit:
        step = len(pdfs) / args.limit
        pdfs = [pdfs[int(i * step)] for i in range(args.limit)]
    # Schedule largest multi-page booklets first with chunksize=1 so workers never straggle on 1 core.
    pdfs_scheduled = sorted(pdfs, key=lambda rel: -(root / rel).stat().st_size)

    report_payload: dict[str, Any] = {}
    run_main_audit = not args.hymn_only and (
        not args.two_witness or args.image_fallback or args.hymn or args.update_img_cache
    )

    if run_main_audit:
        cache_path = Path(args.img_cache) if args.img_cache else (root / 'audit_all_img.json')
        use_cache = (not args.no_img_cache) and (not args.image_fallback) and cache_path.is_file()
        img_cache = load_img_cache(cache_path) if use_cache else {}
        print(
            f'Auditing {len(pdfs_scheduled)} OCA PDFs (workers={args.workers}, '
            f'image_fallback={args.image_fallback}, cached_img={len(img_cache)})...',
            flush=True,
        )
        jobs = [(str(root), rel, args.image_fallback, use_cache) for rel in pdfs_scheduled]
        results: list[dict[str, Any]] = []
        with mp.Pool(args.workers, initializer=_init_worker, initargs=(img_cache,)) as pool:
            for i, r in enumerate(pool.imap_unordered(_audit_one, jobs, chunksize=1), 1):
                results.append(r)
                if i % 500 == 0 or i == len(pdfs):
                    v_ok = sum(x['vec_ok'] for x in results)
                    i_ok = sum(x['img_ok'] for x in results)
                    b_ok = sum(x['byz_ok'] for x in results)
                    fail = sum(x['vec_none_music'] + x['err'] + x['bad_xml'] + x['bad_abc'] for x in results)
                    print(
                        f'  [{i}/{len(pdfs)}] vec_ok={v_ok} img_ok={i_ok} byz_ok={b_ok} fail={fail} ({time.time()-t0:.1f}s)',
                        flush=True,
                    )

        if args.update_img_cache or (use_cache and any(x['new_img_cache'] for x in results)):
            merged_cache = load_img_cache(cache_path)
            added = 0
            for x in results:
                for item in x['new_img_cache']:
                    merged_cache[(item['rel'], int(item['page']))] = item
                    added += 1
            if added > 0 and args.update_img_cache:
                save_img_cache(cache_path, merged_cache)
                print(f'Updated image cache ({len(merged_cache)} entries, +{added} new) -> {cache_path}', flush=True)

        tot_pages = sum(x['pages'] for x in results)
        vec_ok = sum(x['vec_ok'] for x in results)
        byz_ok = sum(x['byz_ok'] for x in results)
        img_ok = sum(x['img_ok'] for x in results)
        txt_only = sum(x['text_only'] for x in results)
        no_staves = sum(x['no_staves_prose'] for x in results)
        v_fail = sum(x['vec_none_music'] for x in results)
        errs = sum(x['err'] for x in results)
        bad_xml = sum(x['bad_xml'] for x in results)
        bad_abc = sum(x['bad_abc'] for x in results)
        notes = sum(x['notes'] for x in results)
        lyrics = sum(x['lyrics'] for x in results)
        lyric_words = sum(x['lyric_words'] for x in results)
        img_lyrics = sum(x['img_lyrics'] for x in results)
        zero_note_pages = sum(x['zero_note_pages'] for x in results)
        tacet_pages = sum(x['tacet_pages'] for x in results)
        stemless_warns = sum(x['stemless_warnings'] for x in results)
        chant_stemless = sum(x['chant_stemless_pages'] for x in results)
        cid_leaks = sum(x['cid_lyric_leaks'] for x in results)
        pua_leaks = sum(x['pua_lyric_leaks'] for x in results)

        all_fonts: Counter = Counter()
        unmapped_all: Counter = Counter()
        fail_kinds: Counter = Counter()
        fail_fonts: Counter = Counter()
        all_fails: list[tuple[str, dict]] = []
        quality_files: list[tuple[str, list[str]]] = []
        for x in results:
            all_fonts.update(x['fonts'])
            for fn, code, ch, cnt in x['unmapped']:
                unmapped_all[(fn, code, ch)] += cnt
            if x['quality_warnings']:
                quality_files.append((x['rel'], x['quality_warnings']))
            for f in x['failures']:
                fail_kinds[f['kind']] += 1
                for fn in (f.get('fonts') or []):
                    fname = fn[0] if isinstance(fn, (list, tuple)) else fn
                    fail_fonts[fname] += 1
                all_fails.append((x['rel'], f))

        non_music_pages = txt_only + no_staves
        music_pages = tot_pages - non_music_pages
        ok_pages = vec_ok + byz_ok + img_ok
        pass_pct = 100.0 * ok_pages / max(1, music_pages)

        print(f'\n================ OCA AUDIT SUMMARY ({len(pdfs)} PDFs, {tot_pages} pages in {time.time()-t0:.1f}s) ================')
        print(f'  Real music pages OK : {ok_pages}/{music_pages} ({pass_pct:.2f}%)  [vec={vec_ok}, byz={byz_ok}, img={img_ok}]')
        print(f'  Non-music pages     : {non_music_pages}  [digital_prose={txt_only}, confirmed_no_staves={no_staves}]')
        print(f'  Failures / Errors   : vec_none={v_fail} | crashes={errs} | bad_xml={bad_xml} | bad_abc={bad_abc}')
        print(f'  Deep quality checks : zero_note_pages={zero_note_pages} (tacet_rest_pages={tacet_pages}) | '
              f'metered_stemless_warns={stemless_warns} (chant_stemless={chant_stemless}) | '
              f'cid_lyric_leaks={cid_leaks} | pua_lyric_leaks={pua_leaks} | unmapped_codes={len(unmapped_all)}')
        print(f'  Totals extracted    : notes={notes:,} | lyric_notes={lyrics:,} (outlined_pdf={img_lyrics:,}) | lyric_words={lyric_words:,}')
        if fail_kinds:
            print(f'  Failure kinds       : {dict(fail_kinds)}')
        print(f'  Top fonts (all)     : {all_fonts.most_common(12)}')
        if unmapped_all:
            print('  Top unmapped glyphs :')
            for (fn, code, ch), cnt in unmapped_all.most_common(15):
                print(f'    {cnt:7d}  {fn:26s} {code:10s} {ch!r}')
        if fail_fonts:
            print(f'  Top fail fonts      : {fail_fonts.most_common(12)}')
        if all_fails:
            print('\n  --- FIRST 25 FAILURES ---')
            for rel, f in all_fails[:25]:
                print(f'    {rel} p{f.get("page")}: {f}')

        report_payload.update({
            'n_pdfs': len(pdfs),
            'tot_pages': tot_pages,
            'music_pages': music_pages,
            'non_music_pages': non_music_pages,
            'ok_pages': ok_pages,
            'pass_rate_pct': round(pass_pct, 4),
            'vec_ok': vec_ok,
            'byz_ok': byz_ok,
            'img_ok': img_ok,
            'text_only': txt_only,
            'no_staves_prose': no_staves,
            'vec_none': v_fail,
            'crashes': errs,
            'bad_xml': bad_xml,
            'bad_abc': bad_abc,
            'quality': {
                'zero_note_pages': zero_note_pages,
                'tacet_pages': tacet_pages,
                'metered_stemless_warnings': stemless_warns,
                'chant_stemless_pages': chant_stemless,
                'cid_lyric_leaks': cid_leaks,
                'pua_lyric_leaks': pua_leaks,
                'unmapped_distinct': len(unmapped_all),
                'unmapped_top': [
                    {'font': fn, 'code': code, 'char': ch, 'count': cnt}
                    for (fn, code, ch), cnt in unmapped_all.most_common(50)
                ],
                'warning_files': [{'rel': rel, 'warnings': w} for rel, w in quality_files[:100]],
            },
            'notes': notes,
            'lyrics': lyrics,
            'lyric_words': lyric_words,
            'img_lyrics': img_lyrics,
            'fail_kinds': dict(fail_kinds),
            'top_fonts': all_fonts.most_common(40),
            'failures': [{'rel': rel, **f} for rel, f in all_fails],
        })

    if args.hymn or args.hymn_only:
        th = time.time()
        print(
            f'\nRunning --hymn multi-page CLI end-to-end audit across {len(pdfs)} PDFs '
            f'(workers={args.workers}, image_fallback={args.image_fallback})...',
            flush=True,
        )
        h_jobs = [(str(root), rel, args.image_fallback) for rel in pdfs_scheduled]
        h_results: list[dict[str, Any]] = []
        with mp.Pool(args.workers) as pool:
            for i, hr in enumerate(pool.imap_unordered(_audit_hymn_one, h_jobs, chunksize=1), 1):
                if hr is not None:
                    h_results.append(hr)
                if i % 1000 == 0 or i == len(pdfs):
                    ok_h = sum(1 for x in h_results if x['status'] == 'OK')
                    fail_h = sum(1 for x in h_results if x['status'] in ('FAIL', 'CRASH', 'OPEN_ERR'))
                    print(
                        f'  [hymn {i}/{len(pdfs)}] multipage_tested={ok_h + fail_h} ok={ok_h} fail={fail_h} ({time.time()-th:.1f}s)',
                        flush=True,
                    )

        h_ok = [x for x in h_results if x['status'] == 'OK']
        h_no_music = [x for x in h_results if x['status'] == 'NO_MUSIC']
        h_skip = [x for x in h_results if x['status'] == 'SKIPPED_NONVEC']
        h_fail = [x for x in h_results if x['status'] in ('FAIL', 'CRASH', 'OPEN_ERR')]
        h_tested_music = len(h_ok) + len(h_fail)
        h_pct = 100.0 * len(h_ok) / max(1, h_tested_music)
        print(f'\n================ OCA HYMN CLI E2E SUMMARY ({time.time()-th:.1f}s) ================')
        print(f'  Multi-page music hymns OK : {len(h_ok)}/{h_tested_music} ({h_pct:.2f}%)')
        print(f'  Pure-text booklets (code1): {len(h_no_music)} | Skipped non-vector: {len(h_skip)}')
        print(f'  Joined totals verified    : notes={sum(x["notes"] for x in h_ok):,} | lyric_notes={sum(x["syllables"] for x in h_ok):,}')
        if h_fail:
            print(f'  Hymn CLI failures ({len(h_fail)}):')
            for xf in h_fail[:25]:
                print(f'    {xf["rel"]}: {xf["issues"]}')

        report_payload['hymn_e2e'] = {
            'multipage_music_tested': h_tested_music,
            'ok': len(h_ok),
            'fail': len(h_fail),
            'pass_rate_pct': round(h_pct, 4),
            'pure_text_booklets': len(h_no_music),
            'skipped_nonvec': len(h_skip),
            'joined_notes': sum(x['notes'] for x in h_ok),
            'joined_syllables': sum(x['syllables'] for x in h_ok),
            'failures': h_fail,
        }

    if args.two_witness:
        tw_res = run_two_witness_audit(root, pdfs, args.two_witness_limit, args.workers)
        report_payload['two_witness'] = tw_res

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report_payload, indent=2), encoding='utf-8')
    print(f'Wrote report -> {out_p}', flush=True)
    tw_fail = False
    if args.two_witness:
        tw = report_payload['two_witness']
        if tw.get('errors'):
            tw_fail = True
        if args.two_witness_strict and (tw.get('melody_disagreements') or tw.get('exact_all_parts_pd', 0) < tw.get('total_tested', 0)):
            tw_fail = True
    has_failures = (
        report_payload.get('crashes', 0) > 0
        or report_payload.get('bad_xml', 0) > 0
        or report_payload.get('bad_abc', 0) > 0
        or report_payload.get('vec_none', 0) > 0
        or report_payload.get('hymn_e2e', {}).get('fail', 0) > 0
        or tw_fail
    )
    return 1 if has_failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
