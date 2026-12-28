"""Find conflicting labels on copies of the same printed PDF page.

Run python -m bench.check_reference_copies labels.jsonl
Each row must give a PDF path, a page number, and a list of marks.
Check only unique symbols at matching coordinates. Compare the complete page images
before reporting a conflict. Keep the original labels and all test failures.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from bench import reserved_pages
from bench.compare_markings import EVENT_FIELDS


def _image(pdf: str, page: int) -> tuple:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        if not 1 <= page <= len(doc):
            raise ValueError(f'Invalid page {page} in {pdf}')
        source = doc[page - 1]
        image = source.get_pixmap(dpi=144)
        return tuple(source.rect), image.width, image.height, image.samples


def conflicts(rows):
    """Report differences in fields that both references specify."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row['pdf'], row['page']
        if Path(key[0]).suffix.lower() != '.pdf':
            continue
        for mark in row['marks']:
            location = (mark['mark'], mark['x'], mark['y'], mark.get('x2'))
            groups[location][key].append(mark)
    # Render only pages with a possible conflict. Limit the number of images in memory.
    image = lru_cache(maxsize=4)(_image)
    for group in groups.values():
        unique = [(page, marks[0]) for page, marks in group.items() if len(marks) == 1]
        for ((pdf_a, page_a), a), ((pdf_b, page_b), b) in combinations(unique, 2):
            fields = [k for k in (*EVENT_FIELDS, 'step', 'alter', 'octave', 'text', 'pass_number')
                      if a.get(k) is not None and b.get(k) is not None and a[k] != b[k]]
            if fields and image(pdf_a, page_a) == image(pdf_b, page_b):
                yield dict(fields=fields, first=dict(pdf=pdf_a, page=page_a, mark=a),
                           second=dict(pdf=pdf_b, page=page_b, mark=b))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    count = 0
    with args.reference.open() as stream:
        for item in conflicts(reserved_pages.eligible(map(json.loads, stream))):
            print(json.dumps(item))
            count += 1
    print(f'{count} conflicting label pairs on identical PDF pages', file=sys.stderr)
    return int(count > 0)


if __name__ == '__main__':
    raise SystemExit(main())
