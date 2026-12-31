#!/usr/bin/env python3
"""Runs scoreread in parallel over all scores in a JSON manifest (such as out/eval/clean_dev.json).

Uses `scoreread hymn` so multi-page key voting and clef carryover match real hymn reading.
Passes `--drawing off` by default when benchmarking scan recognition.

Usage:
  PY="$SCOREREAD_KIT/tools/copisteria/.venv/bin/python"
  $PY bench/run_manifest.py --manifest out/eval/clean_dev.json --out out/eval/run_baseline --jobs 12
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_case(
    case: dict,
    out_dir: Path,
    python_exe: str,
    drawing: str,
    extra: list[str],
    timeout: int | None = 300,
    skip_existing: bool = False,
) -> tuple[str, int, float, str]:
    start = time.time()
    cid = case['id']
    if skip_existing:
        expected = [out_dir / f'{cid}.hymn.json', out_dir / f'{cid}.musicxml'] + [
            out_dir / f'{cid}-p{p}.musicxml' for p in case['pages']
        ]
        if all(p.exists() for p in expected):
            return cid, 0, 0.0, 'skipped'
    pages_arg = ','.join(str(p) for p in case['pages'])
    cmd = [
        python_exe, '-m', 'scorereader', 'hymn', case['pdf'],
        '--pages', pages_arg,
        '--name', cid,
        '--out', str(out_dir),
        '--drawing', drawing,
        *extra,
    ]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout if timeout and timeout > 0 else None,
        )
        returncode = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        returncode = 124
        stdout = exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
        stderr = (
            (exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or ''))
            + f'\nTIMEOUT after {timeout}s'
        )
    elapsed = time.time() - start
    # Rename outputs from -p1..-pK to exact PDF page numbers if case['pages'] does not start at 1.
    if returncode == 0 and case['pages'] != list(range(1, len(case['pages']) + 1)):
        # Collect written sequential files first to avoid clobbering during rename.
        staged = []
        for seq_idx, pdf_page in enumerate(case['pages'], 1):
            src = out_dir / f'{cid}-p{seq_idx}.musicxml'
            if src.exists():
                tmp = out_dir / f'.tmp_{cid}-p{pdf_page}.musicxml'
                src.rename(tmp)
                staged.append((tmp, out_dir / f'{cid}-p{pdf_page}.musicxml'))
        for tmp, dst in staged:
            tmp.rename(dst)
    log_dir = out_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f'{cid}.log').write_text(stdout + '\n' + stderr, encoding='utf-8')
    return cid, returncode, elapsed, (stderr.strip().splitlines()[-1] if stderr.strip() else '')


def _parse_extra_flags(extra: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--headnet', default=None)
    p.add_argument('--tesseract', action='store_true')
    p.add_argument('--words', default=None)
    p.add_argument('--language', default=None)
    p.add_argument('--second', default=None)
    p.add_argument('--shapes', default=None)
    p.add_argument('--key-before', type=int, default=None)
    p.add_argument('--abc', action='store_true')
    p.add_argument('--split-voices', action='store_true')
    p.add_argument('--notation', default='auto')
    ns, _ = p.parse_known_args(extra)
    return ns


def _discover_cached_pages(case: dict, cached_dir: Path) -> list[dict]:
    """Discovers cached `<cid>-p*.clean.png` + `.layout.json` pages for `case` in numeric order.

    Prefers `<cid>.hymn.json` `pages` order when available (preserving skipped `staves: 0` prose pages so
    cross-page tie carryover resets identically to `cli.read_hymn()`), and maps output stems via
    `case.get('page_stems')` or `f"{cid}-p{page}"`.
    """
    cid = case['id']
    case_pages = list(case.get('pages') or [])
    page_stems = list(case['page_stems']) if case.get('page_stems') else None
    expected_stems = page_stems if page_stems is not None else [f'{cid}-p{p}' for p in case_pages]

    hymn_path = cached_dir / f'{cid}.hymn.json'
    if hymn_path.is_file():
        try:
            hymn_meta = json.loads(hymn_path.read_text(encoding='utf-8'))
        except Exception:
            hymn_meta = None
        hymn_pages = hymn_meta.get('pages') if isinstance(hymn_meta, dict) else None
        if isinstance(hymn_pages, list) and hymn_pages:
            read_entries = [pg for pg in hymn_pages if isinstance(pg, dict) and pg.get('read', True)]
            if read_entries and all(
                pg.get('name')
                and (cached_dir / f"{pg['name']}.clean.png").is_file()
                and (cached_dir / f"{pg['name']}.layout.json").is_file()
                for pg in read_entries
            ):
                steps: list[dict] = []
                for pg in hymn_pages:
                    if not isinstance(pg, dict):
                        continue
                    in_stem = str(pg.get('name') or '')
                    pg_num = pg.get('page')
                    src_str = str(pg.get('source') or case.get('pdf') or '')
                    if not pg.get('read', True):
                        steps.append({'read': False, 'in_stem': in_stem, 'page': pg_num, 'source': src_str})
                        continue
                    if page_stems is not None and pg_num in case_pages:
                        out_stem = page_stems[case_pages.index(pg_num)]
                    elif pg_num is not None:
                        out_stem = f'{cid}-p{pg_num}'
                    else:
                        out_stem = in_stem
                    steps.append({
                        'read': True,
                        'in_stem': in_stem,
                        'out_stem': out_stem,
                        'page': pg_num,
                        'source': src_str,
                    })
                return steps

    pat = re.compile(rf'^{re.escape(cid)}-p(\d+)\.clean\.png$')
    found_seq: list[tuple[int, str]] = []
    for p in cached_dir.iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if not m:
            continue
        idx = int(m.group(1))
        in_stem = f'{cid}-p{idx}'
        if (cached_dir / f'{in_stem}.layout.json').is_file():
            found_seq.append((idx, in_stem))
    found_seq.sort(key=lambda item: item[0])
    if not found_seq:
        return []

    if len(found_seq) == len(expected_stems):
        return [
            {
                'read': True,
                'in_stem': in_stem,
                'out_stem': out_stem,
                'page': pg_num,
                'source': str(case.get('pdf') or ''),
            }
            for (_, in_stem), out_stem, pg_num in zip(found_seq, expected_stems, case_pages)
        ]

    seq_by_num = {idx: in_stem for idx, in_stem in found_seq}
    if case_pages and all(idx in case_pages for idx, _ in found_seq):
        steps = []
        for pg_num, out_stem in zip(case_pages, expected_stems):
            if pg_num in seq_by_num:
                steps.append({
                    'read': True,
                    'in_stem': seq_by_num[pg_num],
                    'out_stem': out_stem,
                    'page': pg_num,
                    'source': str(case.get('pdf') or ''),
                })
            else:
                steps.append({
                    'read': False,
                    'in_stem': f'{cid}-p{pg_num}',
                    'page': pg_num,
                    'source': str(case.get('pdf') or ''),
                })
        return steps

    return [
        {
            'read': True,
            'in_stem': in_stem,
            'out_stem': (
                page_stems[case_pages.index(idx)]
                if (page_stems is not None and idx in case_pages)
                else f'{cid}-p{idx}'
            ),
            'page': idx,
            'source': str(case.get('pdf') or ''),
        }
        for idx, in_stem in found_seq
    ]


def _run_cached_case_in_process(
    case: dict,
    cached_dir: Path,
    out_dir: Path,
    extra: list[str],
) -> tuple[int, dict]:
    """Replays `scorereader/cli.py:read_hymn()` multi-page logic on cached `.clean.png` + `.layout.json` files."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import cv2  # noqa: PLC0415
    from scorereader import cli, setting  # noqa: PLC0415
    from scorereader.hymn import join_pages  # noqa: PLC0415
    from scorereader.layers import read_layers  # noqa: PLC0415
    from scorereader.music import musicxml  # noqa: PLC0415
    from scorereader.reader import page_starts, read_page  # noqa: PLC0415
    from scorereader.starts import hymn_page_keys  # noqa: PLC0415
    from scorereader.words import word_bands  # noqa: PLC0415

    opts = _parse_extra_flags(extra)
    shapes = opts.shapes or setting('SHAPES')
    ocr = bool(opts.tesseract or setting('OCR') == 'tesseract')
    language = opts.language
    if language:
        from scorereader.scripts import resolve_language  # noqa: PLC0415
        os.environ['SCOREREADER_OCR_LANGUAGE'] = resolve_language(language)
    if opts.second:
        os.environ['SCOREREADER_OCR_SECOND'] = opts.second
    if opts.headnet:
        os.environ['SCOREREADER_HEADNET'] = opts.headnet
    if ocr:
        from scorereader.ocr import available, missing_languages  # noqa: PLC0415
        from scorereader.scripts import format_missing_langs_message  # noqa: PLC0415
        if not available():
            print('ScoreReader: Tesseract is not installed on this computer.', file=sys.stderr)
            return 2, {}
        miss = missing_languages(language)
        if miss:
            print(format_missing_langs_message(miss), file=sys.stderr)
            return 2, {}

    t0 = time.time()
    cid = case['id']
    steps = _discover_cached_pages(case, cached_dir)
    if not steps:
        print(f'ScoreReader: no cached .clean.png/.layout.json pages found for {cid} in {cached_dir}', file=sys.stderr)
        return 2, {}

    def _prepare_cached(idx_s: int, step: dict):
        clean_path = cached_dir / f"{step['in_stem']}.clean.png"
        layout_path = cached_dir / f"{step['in_stem']}.layout.json"
        clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
        if clean is None:
            raise RuntimeError(f'cannot open cached image {clean_path}')
        layout_meta = json.loads(layout_path.read_text(encoding='utf-8'))
        places = layout_meta.get('clean_page') or []
        systems = layout_meta.get('systems') or []
        lay = None
        st_shown = None
        if places:
            lay = read_layers(clean, places)
            lay['words'] = word_bands(lay)
            st_shown = page_starts(clean, places, layers=lay)
        return idx_s, clean, layout_meta, lay, st_shown

    read_indices = [i for i, st in enumerate(steps) if st['read']]
    prepped: dict[int, tuple] = {}
    cli_workers = cli._cli_workers()
    if cli_workers > 1 and len(read_indices) >= 2:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(cli_workers, len(read_indices))) as pool:
            for idx_s, clean, layout_meta, lay, st_shown in pool.map(
                lambda i: _prepare_cached(i, steps[i]), read_indices
            ):
                prepped[idx_s] = (clean, layout_meta, lay, st_shown)
    else:
        for idx_s in read_indices:
            _, clean, layout_meta, lay, st_shown = _prepare_cached(idx_s, steps[idx_s])
            prepped[idx_s] = (clean, layout_meta, lay, st_shown)

    shown = [prepped[i][3] if i in prepped else None for i in range(len(steps))]
    dividers = {i for i, step in enumerate(steps) if not step['read']}
    whole, page_keys = hymn_page_keys(shown, dividers=dividers)

    out_dir.mkdir(parents=True, exist_ok=True)
    read: list[dict] = []
    told: list[dict] = []
    out_stems: list[str] = []
    read_told_indices: list[int] = []
    key_before = opts.key_before
    clefs_by_width: dict[int, list[str]] = {}
    clefs_before = ties_before = meter_before = None

    for idx_s, step in enumerate(steps):
        if not step['read']:
            ties_before = None
            told.append({
                'name': step['in_stem'],
                'staves': 0,
                'source': step['source'],
                'page': step['page'],
                'read': False,
            })
            continue
        clean, layout_meta, lay, _ = prepped[idx_s]
        places = layout_meta.get('clean_page') or []
        systems = layout_meta.get('systems') or []
        out_stem = step['out_stem']
        src_str = step['source'] or str(layout_meta.get('source') or '')
        pg_num = step['page'] if step['page'] is not None else layout_meta.get('page')
        if not places or lay is None:
            ties_before = None
            told.append({'name': out_stem, 'staves': 0, 'source': src_str, 'page': pg_num, 'read': False})
            continue

        t_pg = time.time()
        page_width = max((len(s) for s in systems), default=0) if systems else None
        page_clefs_before = clefs_by_width.get(page_width, clefs_before) if page_width else clefs_before
        result = read_page(
            clean,
            places,
            title=out_stem,
            key_before=key_before,
            clefs_before=page_clefs_before,
            key_hymn=page_keys[idx_s],
            ties_before=ties_before,
            layers=lay,
            meter_before=meter_before,
        )
        ties_before = result.get('ties_out') if result is not None else None
        summary_pg = {
            'name': out_stem,
            'staves': result['staves'],
            'systems': result['systems'],
            'symbols': 'own',
            'notes': cli._count_result_notes(result),
            'key': result['key'],
            'clefs': result['clefs'],
            'seconds': round(time.time() - t_pg, 1),
            'source': src_str,
            'page': pg_num,
            'read': True,
        }
        told.append(summary_pg)
        read.append(result)
        out_stems.append(out_stem)
        read_told_indices.append(len(told) - 1)

        key_before = result['key']
        sc = result.get('system_clefs')
        if not sc and result.get('parts'):
            p_names = result.get('names') or {}
            cand_clefs = [
                next((b['clef'] for b in pt if b.get('clef')), None)
                for idx_p, pt in enumerate(result['parts'])
                if p_names.get(idx_p) != 'Ison'
            ]
            if cand_clefs and all(c is not None for c in cand_clefs):
                sc = cand_clefs
        if sc:
            clefs_by_width[len(sc)] = sc
            clefs_before = sc
        page_meter = result.get('meter')
        if page_meter is None and result.get('parts'):
            for pt in result['parts']:
                for b in reversed(pt):
                    if b.get('time') is not None:
                        page_meter = b['time']
                        break
                if page_meter is not None:
                    break
        meter_before = page_meter or meter_before

    if not read:
        return 1, {'name': cid, 'pages': told}

    lex = cli.word_list(opts.words, ocr=ocr, language=language)
    if lex or ocr:
        cli.set_words(read, lex, shapes, cid, ocr, language=language)

    for out_stem, result, told_i in zip(out_stems, read, read_told_indices):
        cli.write_page(out_dir, out_stem, result, write_abc=opts.abc, split_voices=opts.split_voices)
        if lex or ocr:
            told[told_i]['syllables'] = cli._count_result_syllables(result)
        if result.get('detected_language'):
            told[told_i]['detected_language'] = result['detected_language']
        if opts.split_voices and result.get('parts') is not None and not result.get('byzantine'):
            from scorereader.music import explode_voices  # noqa: PLC0415
            told[told_i]['parts'] = len(explode_voices(result['parts'], result.get('names'))[0])

    parts, names = join_pages(read)
    if opts.split_voices:
        from scorereader.music import explode_voices  # noqa: PLC0415
        parts, names = explode_voices(parts, names)
    (out_dir / f'{cid}.musicxml').write_text(musicxml(parts, cid, names), encoding='utf-8')
    if opts.abc:
        from scorereader.abc_export import to_abc  # noqa: PLC0415
        (out_dir / f'{cid}.abc').write_text(to_abc(parts, cid, names), encoding='utf-8')

    summary = {
        'name': cid,
        'pages': told,
        'parts': len(parts),
        'bars': max((len(part) for part in parts), default=0),
        'notes': sum(cli._count_result_notes(result) for result in read),
        'syllables': sum(cli._count_result_syllables(result) for result in read),
        'seconds': round(time.time() - t0, 1),
    }
    det_lang = cli._merge_detected_languages(read)
    if det_lang:
        summary['detected_language'] = det_lang
    if whole is not None:
        summary['key'] = whole
    (out_dir / f'{cid}.hymn.json').write_text(json.dumps(summary, ensure_ascii=False), encoding='utf-8')
    return 0, summary


def run_cached_case(
    case: dict,
    cached_dir: Path,
    out_dir: Path,
    python_exe: str,
    extra: list[str],
    timeout: int | None = 300,
    skip_existing: bool = False,
    jobs: int = 10,
) -> tuple[str, int, float, str]:
    start = time.time()
    cid = case['id']
    if skip_existing:
        steps = _discover_cached_pages(case, cached_dir)
        expected = [out_dir / f'{cid}.hymn.json', out_dir / f'{cid}.musicxml'] + [
            out_dir / f"{st['out_stem']}.musicxml" for st in steps if st['read']
        ]
        if steps and all(p.exists() for p in expected):
            return cid, 0, 0.0, 'skipped'

    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if 'SCOREREADER_THREADS' not in env and jobs > 1:
        env['SCOREREADER_THREADS'] = str(max(1, (os.cpu_count() or 4) // jobs))

    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8') as tf:
        json.dump(case, tf)
        case_file = Path(tf.name)

    try:
        cmd = [
            python_exe,
            str(Path(__file__).resolve()),
            '--_cached-worker',
            '--manifest', str(case_file),
            '--cached-dir', str(cached_dir),
            '--out', str(out_dir),
        ]
        if extra:
            cmd.extend(['--extra', *extra])
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout if timeout and timeout > 0 else None,
            )
            returncode = proc.returncode
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            returncode = 124
            stdout = exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
            stderr = (
                (exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or ''))
                + f'\nTIMEOUT after {timeout}s'
            )
    finally:
        case_file.unlink(missing_ok=True)

    elapsed = time.time() - start
    log_dir = out_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f'{cid}.log').write_text(stdout + '\n' + stderr, encoding='utf-8')
    return cid, returncode, elapsed, (stderr.strip().splitlines()[-1] if stderr.strip() else '')


def run_self_test(python_exe: str) -> int:
    """Verifies `--cached-dir` parity against `cli.read_hymn()` on a synthetic 2-page fixture."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import cv2  # noqa: PLC0415
    from bench.drawn_check import draw as draw_synth_page  # noqa: PLC0415
    from scorereader import cli  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix='run_manifest_selftest_') as td:
        tmp = Path(td)
        p1 = tmp / 'page1.png'
        p2 = tmp / 'page2.png'
        img = draw_synth_page()
        cv2.imwrite(str(p1), img)
        cv2.imwrite(str(p2), img)

        ref_dir = tmp / 'ref'
        ref_dir.mkdir()
        code, ref_summary = cli.read_hymn([p1, p2], ref_dir, name='synth-hymn', drawing='off')
        if code != 0:
            print(f'SELF-TEST FAIL: cli.read_hymn exited with {code}', file=sys.stderr)
            return 1

        # 1. Exact parity without hymn.json (pure .clean.png + .layout.json discovery)
        cache_only = tmp / 'cache_only'
        cache_only.mkdir()
        for suf in ('.clean.png', '.layout.json'):
            for idx in (1, 2):
                shutil.copy2(ref_dir / f'synth-hymn-p{idx}{suf}', cache_only / f'synth-hymn-p{idx}{suf}')

        case1 = {'id': 'synth-hymn', 'pdf': 'synthetic.pdf', 'pages': [1, 2]}
        out1 = tmp / 'out1'
        out1.mkdir()
        cid, ccode, _, err = run_cached_case(case1, cache_only, out1, python_exe, [], timeout=120, jobs=1)
        if ccode != 0:
            print(f'SELF-TEST FAIL: cached case1 failed ({ccode}): {err}', file=sys.stderr)
            return 1

        for fname in (
            'synth-hymn.musicxml',
            'synth-hymn-p1.musicxml',
            'synth-hymn-p2.musicxml',
            'synth-hymn-p1.notes.json',
            'synth-hymn-p2.notes.json',
        ):
            got = (out1 / fname).read_text(encoding='utf-8')
            exp = (ref_dir / fname).read_text(encoding='utf-8')
            if got != exp:
                print(f'SELF-TEST FAIL: mismatch in {fname} vs cli.read_hymn()', file=sys.stderr)
                return 1

        got_hymn = json.loads((out1 / 'synth-hymn.hymn.json').read_text(encoding='utf-8'))
        for k in ('name', 'parts', 'bars', 'notes', 'syllables', 'key'):
            if got_hymn.get(k) != ref_summary.get(k):
                print(f'SELF-TEST FAIL: hymn.json[{k}] {got_hymn.get(k)!r} != {ref_summary.get(k)!r}', file=sys.stderr)
                return 1
        if len(got_hymn['pages']) != len(ref_summary['pages']):
            print('SELF-TEST FAIL: hymn.json pages length mismatch', file=sys.stderr)
            return 1
        for gpg, rpg in zip(got_hymn['pages'], ref_summary['pages']):
            for k in ('name', 'staves', 'systems', 'symbols', 'notes', 'syllables', 'key', 'clefs', 'read'):
                if gpg.get(k) != rpg.get(k):
                    print(f'SELF-TEST FAIL: page summary[{k}] {gpg.get(k)!r} != {rpg.get(k)!r}', file=sys.stderr)
                    return 1

        # 2. Custom page_stems + skipped staves=0 prose page via hymn.json
        cache_prose = tmp / 'cache_prose'
        cache_prose.mkdir()
        for suf in ('.clean.png', '.layout.json'):
            for idx in (1, 2):
                shutil.copy2(ref_dir / f'synth-hymn-p{idx}{suf}', cache_prose / f'synth-hymn-p{idx}{suf}')
        prose_hymn = {
            'name': 'synth-hymn',
            'pages': [
                {'name': 'synth-hymn-p1', 'page': 3, 'read': True, 'staves': 2},
                {'name': 'synth-hymn-p2-prose', 'page': 4, 'read': False, 'staves': 0},
                {'name': 'synth-hymn-p2', 'page': 5, 'read': True, 'staves': 2},
            ],
        }
        (cache_prose / 'synth-hymn.hymn.json').write_text(json.dumps(prose_hymn), encoding='utf-8')
        case2 = {
            'id': 'synth-hymn',
            'pdf': 'synthetic.pdf',
            'pages': [3, 4, 5],
            'page_stems': ['custom-a', 'custom-prose', 'custom-b'],
        }
        out2 = tmp / 'out2'
        out2.mkdir()
        _, ccode2, _, err2 = run_cached_case(case2, cache_prose, out2, python_exe, [], timeout=120, jobs=1)
        if ccode2 != 0:
            print(f'SELF-TEST FAIL: cached case2 failed ({ccode2}): {err2}', file=sys.stderr)
            return 1
        for expected_file in (
            'custom-a.musicxml',
            'custom-a.notes.json',
            'custom-b.musicxml',
            'custom-b.notes.json',
            'synth-hymn.musicxml',
            'synth-hymn.hymn.json',
        ):
            if not (out2 / expected_file).is_file():
                print(f'SELF-TEST FAIL: missing expected output {expected_file}', file=sys.stderr)
                return 1
        if (out2 / 'custom-prose.musicxml').exists():
            print('SELF-TEST FAIL: skipped prose page emitted custom-prose.musicxml', file=sys.stderr)
            return 1

    print('SELF-TEST PASS: --cached-dir matches cli.read_hymn() on 2-page synthetic fixture (including page_stems & prose skip)')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description='Run scoreread over a manifest in parallel.')
    parser.add_argument('--manifest', default=None)
    parser.add_argument('--out', default=None)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--jobs', type=int, default=10)
    parser.add_argument('--drawing', choices=['auto', 'off'], default='off')
    parser.add_argument('--headnet', default=None, help='Pass --headnet VALUE to scorereader (e.g. off)')
    parser.add_argument('--tesseract', action='store_true', help='Pass --tesseract to scorereader')
    parser.add_argument('--words', default=None, help='Pass --words FILE to scorereader')
    parser.add_argument('--skip-existing', action='store_true', help='Skip cases with existing outputs')
    parser.add_argument('--timeout', type=int, default=300, help='Per-case timeout in seconds (0 disables)')
    parser.add_argument('--cached-dir', default=None, help='Read cached <cid>-p*.clean.png and .layout.json from DIR instead of PDFs')
    parser.add_argument('--self-test', action='store_true', help='Verify --cached-dir parity against cli.read_hymn() on a synthetic 2-page fixture')
    parser.add_argument('--_cached-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--extra', nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    extra = list(args.extra)
    if extra and extra[0] == '--':
        extra = extra[1:]
    if args.headnet is not None:
        extra = ['--headnet', args.headnet] + extra
    if args.tesseract and '--tesseract' not in extra:
        extra = ['--tesseract'] + extra
    if args.words is not None:
        extra = ['--words', args.words] + extra

    if args.self_test:
        return run_self_test(args.python)

    if args._cached_worker:
        if not args.manifest or not args.out or not args.cached_dir:
            parser.error('--_cached-worker requires --manifest, --cached-dir, and --out')
        case = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
        code, summary = _run_cached_case_in_process(case, Path(args.cached_dir), Path(args.out), extra)
        if summary:
            print(json.dumps(summary, ensure_ascii=False))
        return code

    if not args.manifest or not args.out:
        parser.error('--manifest and --out are required (unless --self-test is given)')

    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    cases = manifest['cases']
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_dir = Path(args.cached_dir) if args.cached_dir else None

    t0 = time.time()
    ok = fail = skipped = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if cached_dir is not None:
            futs = [
                pool.submit(
                    run_cached_case, c, cached_dir, out_dir, args.python, extra,
                    args.timeout, args.skip_existing, args.jobs,
                )
                for c in cases
            ]
        else:
            futs = [
                pool.submit(run_case, c, out_dir, args.python, args.drawing, extra, args.timeout, args.skip_existing)
                for c in cases
            ]
        for fut in concurrent.futures.as_completed(futs):
            cid, code, sec, err = fut.result()
            if code == 0:
                ok += 1
                if err == 'skipped':
                    skipped += 1
            else:
                fail += 1
                print(f'FAIL {cid} (code={code}, {sec:.1f}s): {err}', file=sys.stderr)
    skip_note = f' ({skipped} skipped)' if skipped else ''
    print(f'Done: {ok}/{len(cases)} ok{skip_note}, {fail} failed in {time.time() - t0:.1f}s -> {out_dir}')
    return 1 if fail else 0


if __name__ == '__main__':
    sys.exit(main())
