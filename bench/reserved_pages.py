"""Exclude reserved scan pages from development checks. Read only the split metadata."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

DIRECTORY = Path(__file__).resolve().parents[1] / 'out' / 'eval'


@lru_cache(maxsize=1)
def _read(manifests: tuple) -> dict[Path, frozenset[int]]:
    pages = defaultdict(set)
    for source, _ in manifests:
        split = json.loads(source.read_text(encoding='utf-8'))
        if split.get('split') != source.stem:
            raise ValueError(f'The split name does not match {source}.')
        for case in split['cases']:
            numbers = case['pages']
            if not numbers or any(type(p) is not int or p < 1 for p in numbers):
                raise ValueError(f'Invalid page numbers in {source}.')
            pages[Path(case['pdf']).resolve()].update(numbers)
    return {path: frozenset(numbers) for path, numbers in pages.items()}


def index() -> dict[Path, frozenset[int]]:
    paths = [DIRECTORY / f'{name}_holdout.json' for name in ('clean', 'thick', 'hand')]
    return _read(tuple((p, p.stat().st_mtime_ns) for p in paths if p.exists()))


def omit(count: int) -> None:
    if count:
        unit = 'page' if count == 1 else 'pages'
        print(f'Excluded {count} reserved {unit}.', file=sys.stderr)


def eligible(rows):
    """Filter page references before any tool opens the PDF. Preserve all fields on each eligible page."""
    protected = index()
    skipped = 0
    for row in rows:
        if protected and row['page'] in protected.get(Path(row['pdf']).resolve(), ()):
            skipped += 1
        else:
            yield row
    omit(skipped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if not index():
        parser.error('No reserved pages are listed. Check the local split manifests in out/eval.')
    with args.reference.open(encoding='utf-8') as src, args.out.open('x', encoding='utf-8') as dst:
        for row in eligible(map(json.loads, src)):
            print(json.dumps(row, ensure_ascii=False), file=dst)


if __name__ == '__main__':
    main()
