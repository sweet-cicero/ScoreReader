"""Find conflicting labels on copies of the same printed PDF page.

Run python -m bench.check_reference_copies labels.jsonl
Each row must give a PDF path, a page number, and a list of marks.
Check only unique symbols at matching coordinates. Compare the complete page images
before reporting a conflict. Keep the original labels and all test failures.
Use --similar to list possible conflicts separately for visual review.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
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


def _differences(a, b):
    fields = (*EVENT_FIELDS, 'step', 'alter', 'octave', 'text', 'pass_number')
    return [k for k in fields if a.get(k) is not None and b.get(k) is not None and a[k] != b[k]]


def _nearby_pairs(first, second):
    """Require a unique match for every printed label before comparing the event fields."""
    pairs = []
    used = set()
    for a in first:
        indices = [i for i, b in enumerate(second)
                   if a['mark'] == b['mark'] and a.get('text') == b.get('text')
                   and (a.get('x2') is None) == (b.get('x2') is None)
                   and all(abs(a[k] - b[k]) <= 0.5 for k in ('x', 'y', 'x2') if a.get(k) is not None)]
        if len(indices) != 1 or indices[0] in used:
            return []
        i = indices[0]
        used.add(i)
        fields = _differences(a, second[i])
        if fields:
            pairs.append((a, second[i], fields))
    return pairs


def _similar_print(first, second):
    """Check that at least 99 percent of each page's ink is within one point of ink on the other page."""
    import cv2
    import numpy as np

    if first[:3] != second[:3]:
        return False

    def ink(image):
        _, width, height, data = image
        rgb = np.frombuffer(data, np.uint8).reshape(height, width, 3)
        return (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 128).astype(np.uint8)

    a, b = ink(first), ink(second)
    # At 144 dpi, one point is two pixels in each direction.
    kernel = np.ones((5, 5), np.uint8)
    for src, other in ((a, b), (b, a)):
        count = np.count_nonzero(src)
        if not count or np.count_nonzero(src > cv2.dilate(other, kernel)) * 100 > count:
            return False
    return True


def possible_conflicts(rows):
    """Return possible conflicts for visual review. Leave exact matches to the original check."""
    pages = defaultdict(list)
    for row in rows:
        if row['marks'] and Path(row['pdf']).suffix.lower() == '.pdf':
            pages[row['pdf'], row['page']].extend(row['marks'])

    image = lru_cache(maxsize=4)(_image)
    groups = defaultdict(list)
    for page, marks in pages.items():
        # Use the printed symbols and their positions. Never group by the expected event.
        layout = tuple(sorted((m['mark'], m.get('text') or '') for m in marks))
        x, y = (int(min(m[k] for m in marks)) for k in ('x', 'y'))
        for dx, dy in product((-1, 0, 1), repeat=2):
            for other in groups.get((layout, x + dx, y + dy), ()):
                pairs = _nearby_pairs(pages[other], marks)
                if not pairs:
                    continue
                left, right = image(*other), image(*page)
                if not _similar_print(left, right):
                    continue
                for a, b, fields in pairs:
                    if left == right and all(a.get(k) == b.get(k) for k in ('x', 'y', 'x2')):
                        continue
                    yield dict(review=True, fields=fields, first=dict(pdf=other[0], page=other[1], mark=a),
                               second=dict(pdf=page[0], page=page[1], mark=b))
        groups[layout, x, y].append(page)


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
            fields = _differences(a, b)
            if fields and image(pdf_a, page_a) == image(pdf_b, page_b):
                yield dict(fields=fields, first=dict(pdf=pdf_a, page=page_a, mark=a),
                           second=dict(pdf=pdf_b, page=page_b, mark=b))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--similar', action='store_true', help='Also report similar pages for visual review.')
    args = parser.parse_args()
    count = 0
    with args.reference.open() as stream:
        for item in conflicts(reserved_pages.eligible(map(json.loads, stream))):
            print(json.dumps(item))
            count += 1
    print(f'{count} conflicting label pairs on identical PDF pages', file=sys.stderr)
    if args.similar:
        possible = 0
        with args.reference.open() as stream:
            for item in possible_conflicts(reserved_pages.eligible(map(json.loads, stream))):
                print(json.dumps(item))
                possible += 1
        noun = 'pair' if possible == 1 else 'pairs'
        print(f'{possible} additional label {noun} to review on similar pages', file=sys.stderr)
        count += possible
    return int(count > 0)


if __name__ == '__main__':
    raise SystemExit(main())
