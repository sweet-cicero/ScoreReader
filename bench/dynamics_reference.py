#!/usr/bin/env python3
"""Build partial reference labels from the original PDFs with PyMuPDF.

Run from the repository root with a separate test environment that includes PyMuPDF.
The reference reads PDF text runs and drawing commands independently of ScoreReader.
The glyph tables cover encodings checked against rendered samples from the two libraries.
The coordinates use PDF points from the upper left of the page.

A partial page can contain other marks. An empty list does not prove that a page has no dynamics.
Raster images, outlines, unsupported fonts, staff assignments, and musical time need separate checks.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

from bench import reserved_pages

# Each entry represents a verified glyph, including compound dynamics that use one character.
_LEGACY = {'Maestro', 'Petrucci', 'Anastasia', 'EngraverFontSet'}
_SMUFL = {'Bravura', 'FinaleMaestro', 'FinaleLegacy', 'Leland'}
_SYMBOLS = {
    'F': 'mf', 'P': 'mp', 'f': 'f', 'p': 'p', 'π': 'pp', 'ƒ': 'ff', '∏': 'ppp',
    '\uf046': 'mf', '\uf050': 'mp', '\uf066': 'f', '\uf070': 'p', '\uf0b9': 'pp', '\uf0c4': 'ff',
}
_SMUFL_CODES = {0xE520: 'p', 0xE522: 'f', 0xE52B: 'pp'}
_WORD = re.compile(r'\b((?:de)?cresc?|dim(?:in)?)\.', re.I)
_PREFIX = re.compile(r'(?:poco\s+a\s+poco|poco|pi[uù]|molto|sempre|gradual)\s+$', re.I)
_EXTENT = re.compile(r'\s+(al\s+(?:fi|ﬁ)ne\b[.!]?)', re.I)
_SUFFIX = re.compile(r'\s+poco\s+a\s+poco\b', re.I)


def _glyph(font: str, code: int, gid: int, width: float) -> str | None:
    """Use the advance in em units to distinguish glyphs in different PDF subsets."""
    if font == 'Toccata' and code == ord('c') and round(width * 1000) == 969:
        return 'cresc.'
    if font in _SMUFL:
        return _SMUFL_CODES.get(code)
    if font == 'Aloisen':
        return {0x2022: 'f', 0xF090: 'p'}.get(code)
    if font.startswith(('CIDFont+', 'TT')) and code >= 0xF000:
        # An anonymous subset can retain the original Petrucci glyph numbers.
        return {(0xF046, 40): 'mf', (0xF050, 50): 'mp', (0xF066, 71): 'f',
                (0xF070, 81): 'p', (0xF0B9, 124): 'pp'}.get((code, gid))
    if font == 'Petrucci':
        if (code, gid) in ((36, 9), (43, 12)) and 0.43 < width < 0.45:
            return 'p'
        if code in (33, 0xFFFD) and gid == 1 and 0.81 < width < 0.83:
            return 'pp'
    if font == 'Maestro':
        if code == 0x039F and gid == 46 and 0.85 < width < 0.87:
            return 'mp'
        if code == 0xCF and gid == 185 and 0.73 < width < 0.75:
            return 'fff'
        if code in (0xDF, 0xF0A7):
            return 'sfz'
    if font in _LEGACY:
        return _SYMBOLS.get(chr(code))
    return None


def _italic_runs(spans: list[dict]):
    """Join adjacent italic letters when the PDF paints each letter separately."""
    run = None
    for span in spans:
        chars = span['chars']
        if (len(chars) != 1 or 'italic' not in span['font'].lower()
                or span['type'] == 3 or span.get('opacity') == 0):
            if run:
                yield run
                run = None
            yield span
            continue
        if run:
            previous = run['chars'][-1]
            x, y = chars[0][2]
            if (span['font'] == run['font'] and span['size'] == run['size']
                    and abs(x - previous[3][2]) <= 0.15 * span['size']
                    and abs(y - previous[2][1]) <= 0.05 * span['size']):
                run['chars'].append(chars[0])
                continue
            yield run
        run = dict(span, chars=list(chars))
    if run:
        yield run


def _continuous(chars, size):
    # A PDF can store letters from different staves in the same text run.
    return all(abs(a[2][1] - b[2][1]) <= 0.15 * size and abs(a[3][2] - b[2][0]) <= size
               for a, b in zip(chars, chars[1:]))


def _wording(text, match, chars, size):
    """Check the printed wording without moving the center of the abbreviation."""
    prefix = _PREFIX.search(text[:match.start()])
    suffix = _SUFFIX.match(text, match.end())
    start = prefix.start() if prefix else match.start()
    end = suffix.end() if suffix else match.end()
    if not _continuous(chars[start:end], size):
        return match[0]
    return ' '.join(text[start:end].split())


def _labels(spans: list[dict]) -> list[dict]:
    marks = []
    for span in _italic_runs(spans):
        font, size, chars = span['font'], span['size'], span['chars']
        if not chars or size <= 0 or span['type'] == 3 or span.get('opacity') == 0:
            continue
        if font in _LEGACY or font in _SMUFL or font in ('Aloisen', 'Toccata') or font.startswith(('CIDFont+', 'TT')):
            for code, gid, (x, y), box in chars:
                width = (box[2] - box[0]) / size
                mark = _glyph(font, code, gid, width)
                if mark:
                    # A missing advance can indicate a glyph that shares the preceding text position.
                    center = x + (width or 0.75) * size / 2
                    item = dict(mark=mark, x=center, y=y - 0.1 * size, size=size)
                    if mark == 'cresc.':
                        item['text'] = mark
                    marks.append(item)
        if len(chars) < 3:
            continue
        text = ''.join(chr(c[0]) for c in chars)
        if text.lower() == 'crescendo' and 'italic' in font.lower():
            marks.append(dict(mark='cresc.', text=text, x=(chars[0][2][0] + chars[-1][3][2]) / 2,
                              y=chars[0][2][1] - 0.2 * size, size=size))
        if text == 'dim' and 'Italic' in font:
            marks.append(dict(mark='dim.', text=text, x=(chars[0][2][0] + chars[-1][3][2]) / 2,
                              y=chars[0][2][1] - 0.2 * size, size=size))
        for match in _WORD.finditer(text):
            # One PDF run can contain several labels on different staves.
            start, end = chars[match.start()], chars[match.end() - 1]
            if abs(start[2][1] - end[2][1]) <= 0.15 * size:
                name = match[0].lower()
                mark = {'cres.': 'cresc.', 'decres.': 'decresc.', 'dimin.': 'dim.'}.get(name, name)
                # A typesetter can use a single glyph for the first two letters of "fine".
                extent = _EXTENT.match(text, match.end())
                entry = dict(mark=mark, text=_wording(text, match, chars, size),
                             x=(start[2][0] + end[3][2]) / 2, y=start[2][1] - 0.2 * size, size=size)
                if extent and _continuous(chars[match.end() - 1:extent.end()], size):
                    entry['suffix'] = ' '.join(extent[1].replace('ﬁ', 'fi').split())
                marks.append(entry)
    return marks


def _wedges(paths: list[dict]) -> list[dict]:
    """Locate strokes and filled polygons that form a hairpin."""
    groups = {}
    for path in paths:
        items = path['items']
        if path['type'] == 'f':
            # A filled hairpin has two long outside edges and two shorter inside edges.
            # Short filled wedges usually represent accents.
            if len(items) != 6 or path.get('fill_opacity') == 0 or any(i[0] != 'l' for i in items):
                continue
            edges = sorted(items, key=lambda i: abs(i[2][0] - i[1][0]), reverse=True)
            lengths = [abs(i[2][0] - i[1][0]) for i in edges]
            if lengths[1] < 14 or lengths[3] < lengths[0] / 2 or lengths[4] > 1:
                continue
            items = edges[:2]
        elif path['type'] not in ('s', 'fs') or path['width'] > 2 or path.get('stroke_opacity') == 0:
            continue
        for item in items:
            if item[0] != 'l':
                continue
            (x, y), (end, y2) = sorted(item[1:3])
            if end - x < 9 or not 0.1 <= abs(y2 - y) <= 0.5 * (end - x):
                continue
            # Thin parallel strokes can form a single printed arm.
            key = (round(x, 2), round(end, 2))
            if key not in groups:
                key = next((pair for pair in groups
                            if abs(pair[0] - x) <= 2 and abs(pair[1] - end) <= 2), key)
            groups.setdefault(key, []).append((x, y, end, y2))
    marks = []
    for lines in groups.values():
        arms = []
        for line in sorted(lines, key=lambda row: row[1]):
            for group in arms:
                if max(abs(a - b) for a, b in zip(group[-1], line)) <= 0.3:
                    group.append(line)
                    break
            else:
                arms.append([line])
        centers = [tuple(sum(column) / len(group) for column in zip(*group)) for group in arms]
        for (x, y, end, y2), (a, b, right, b2) in combinations(centers, 2):
            if (y - y2) * (b - b2) >= 0:
                continue
            if abs(x - a) > 2 or abs(end - right) > 2:
                continue
            left_gap, right_gap = abs(y - b), abs(y2 - b2)
            opening = max(left_gap, right_gap)
            # A wedge at a system break can have two open ends.
            if not 2 <= opening <= 28 or min(left_gap, right_gap) > 0.45 * opening:
                continue
            marks.append(dict(mark='crescendo' if left_gap < right_gap else 'diminuendo',
                              x=(x + a) / 2, y=(y + y2 + b + b2) / 4, x2=(end + right) / 2,
                              size=opening))
    return marks


def reference(page) -> dict:
    spans = page.get_texttrace()
    known = any(s['font'] in _LEGACY | _SMUFL | {'Aloisen'} for s in spans)
    marks = _labels(spans) + _wedges(page.get_cdrawings())
    unique = []
    for mark in marks:
        item = {key: val if isinstance(val, str) else round(val, 2) for key, val in mark.items()}
        if not any(other['mark'] == item['mark'] and all(
                abs(other.get(k, 0) - item.get(k, 0)) <= 0.3 for k in ('x', 'y', 'x2')) for other in unique):
            unique.append(item)
    return {'coverage': 'partial' if known or unique else 'unsupported', 'marks': unique}


def _pages(path: Path) -> list[dict]:
    import pymupdf

    reserved = reserved_pages.index().get(Path(path).resolve(), ())
    records = []
    try:
        with pymupdf.open(path) as pdf:
            reserved_pages.omit(sum(n <= len(pdf) for n in reserved))
            for number in range(1, len(pdf) + 1):
                if number in reserved:
                    continue
                try:
                    row = reference(pdf[number - 1])
                except Exception as exc:
                    row = {'coverage': 'error', 'marks': [], 'error': str(exc)}
                records.append(dict(pdf=str(path), page=number, **row))
    except Exception as exc:
        records.append(dict(pdf=str(path), page=0, coverage='error', marks=[], error=str(exc)))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='*', type=Path, default=[Path('out/antiochian-music'), Path('out/oca-music')])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    paths = sorted({p for root in args.roots for p in root.rglob('*') if p.suffix.lower() == '.pdf' and p.is_file()})
    if not paths:
        parser.error('No PDF files found. Check the library paths.')
    counts, marks = Counter(), Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with Pool(args.jobs) as pool, args.out.open('w', encoding='utf-8') as output:
        for rows in pool.imap(_pages, paths, chunksize=2):
            for row in rows:
                counts[row['coverage']] += 1
                marks.update(m['mark'] for m in row['marks'])
                print(json.dumps(row), file=output)
    print(json.dumps(dict(files=len(paths), pages=counts, marks=marks)))
    return int(bool(counts['error']))


if __name__ == '__main__':
    raise SystemExit(main())
