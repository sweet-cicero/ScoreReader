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
import subprocess
import sys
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


def main() -> int:
    parser = argparse.ArgumentParser(description='Run scoreread over a manifest in parallel.')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--jobs', type=int, default=10)
    parser.add_argument('--drawing', choices=['auto', 'off'], default='off')
    parser.add_argument('--headnet', default=None, help='Pass --headnet VALUE to scorereader (e.g. off)')
    parser.add_argument('--tesseract', action='store_true', help='Pass --tesseract to scorereader')
    parser.add_argument('--words', default=None, help='Pass --words FILE to scorereader')
    parser.add_argument('--skip-existing', action='store_true', help='Skip cases with existing outputs')
    parser.add_argument('--timeout', type=int, default=300, help='Per-case timeout in seconds (0 disables)')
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

    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    cases = manifest['cases']
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ok = fail = skipped = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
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
