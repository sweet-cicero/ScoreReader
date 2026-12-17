"""Assign unambiguous opening directions from original digital PDF geometry.

Supply independent position labels from bench.dynamics_reference or bench.markings_reference.
The check ignores any event fields in the input. It covers the first bar of the first
staff on a page with a visible treble clef. It does not assign hairpins or chord voices.
Use bench.compare_markings on the output to compare these partial labels with a reader audit.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bench.markings_reference import _ENGLISH_TEMPO, _FONTS, _glyph, _visible_spans

_LEVELS = {'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'sfz'}
_TEMPO = {word.replace(' ', '-') for word in _ENGLISH_TEMPO} | {
    'metronome', 'adagio', 'allegro', 'allegretto', 'andante', 'andantino',
    'moderato', 'largo', 'lento', 'presto', 'maestoso', 'a-tempo',
}
_NOTES = {'œ': 1, '˙': 2, '\uf0cf': 1, '\uf0fa': 2, '\ue0a4': 1, '\ue0a3': 2}
_READABLE = {'Maestro', 'Petrucci', 'Leland', 'Bravura', 'FinaleMaestro'}


def _geometry(paths: list[dict]):
    """Find the top five staff lines. Keep vertical strokes and possible beams."""
    lines, vertical, beams = [], [], []
    for path in paths:
        x0, y0, x1, y1 = path['rect']
        if path['type'] in ('f', 'fs') and x1 - x0 > 5 and y1 - y0 > 1:
            beams.append((x0, y0, x1, y1))
        for item in path['items']:
            if item[0] != 'l':
                continue
            (x, y), (end, bottom) = sorted(item[1:3])
            if end - x > 100 and abs(y - bottom) < 0.2:
                lines.append((y, x, end))
            elif abs(x - end) < 0.2 and abs(bottom - y) > 5:
                vertical.append((x, min(y, bottom), max(y, bottom)))
    rows = sorted(set(lines))
    if len(rows) < 5:
        return None
    top, left, right = rows[0]
    space = (rows[4][0] - top) / 4
    if not 3 <= space <= 10:
        return None
    for i, (y, x0, x1) in enumerate(rows[:5]):
        if abs(y - top - i * space) > 0.4 or abs(x0 - left) > 1 or abs(x1 - right) > 1:
            return None
    if len(rows) > 5 and rows[5][0] < top + 11 * space:
        return None
    return top, left, right, space, vertical, beams


def _events(spans: list[dict], geometry):
    """Count only separate filled or half heads with one stem and no preceding rhythmic ambiguity."""
    top, left, right, space, vertical, beams = geometry
    bottom = top + 4 * space
    clefs, heads, blockers = [], [], []
    for span in spans:
        font, size = span['font'], span['size']
        if size <= 0 or font not in _FONTS or span.get('type') == 3 or span.get('opacity') == 0:
            continue
        for code, _, (x, y), box in span['chars']:
            center = (x + box[2]) / 2
            width = (box[2] - x) / size
            kind = _glyph(font, code, width)
            if kind in ('treble', 'bass') and y < top - space:
                return
            if not (left <= center <= right and top - 3 * space < y < bottom + 3 * space):
                continue
            ch = chr(code)
            if kind == 'treble' and abs(y - top - 3 * space) < space * 0.25:
                clefs.append(center)
            elif font in _READABLE and ch in _NOTES and abs(size / space - 4) < 0.15:
                heads.append((center, y, _NOTES[ch]))
            elif kind in ('sharp', 'flat', 'natural') or ch in '0123456789cC ' or 0xe080 <= code <= 0xe08b:
                continue
            elif kind == 'head':
                # An adjacent whole note or diamond can belong to another voice.
                blockers.append(center - 1.4 * space)
            elif top - space * 1.5 <= y <= bottom + space * 1.5:
                blockers.append(center)
    if len(clefs) != 1 or clefs[0] > left + 5 * space or not heads:
        return
    heads.sort()
    if heads[0][0] <= clefs[0]:
        return
    # Stop before a bar, a rest, a flag, a dot, or an unsupported notation glyph.
    barriers = [x for x, y, end in vertical if x > clefs[0] and abs(y - top) < 0.3 * space
                and abs(end - bottom) < 0.3 * space]
    limit = min([right, *barriers, *blockers])
    onset = 0
    for i, (x, y, duration) in enumerate(heads):
        if x >= limit or (i + 1 < len(heads) and heads[i + 1][0] - x < 1.4 * space):
            return
        stems = [(a, b, c) for a, b, c in vertical if 0.3 < abs(a - x) / space < 0.9
                 and 2 < (c - b) / space < 5 and abs(y - (c if a > x else b)) < 0.32 * space]
        if len(stems) != 1:
            return
        yield x, y, onset
        # The current attack is known even if a beam makes its duration uncertain.
        stem, start, end = stems[0]
        if any(x0 - 1 <= stem <= x1 + 1 and y0 - 1 <= end and start <= y1 + 1
               for x0, y0, x1, y1 in beams):
            return
        onset += duration


def assignments(marks: list[dict], spans: list[dict], paths: list[dict]) -> list[dict]:
    """Use only the printed mark position, size and wording from the supplied labels."""
    geometry = _geometry(paths)
    if not geometry:
        return []
    top, left, _, space, _, _ = geometry
    events = list(_events(spans, geometry))
    found = []
    for mark in marks:
        name, x, y = mark['mark'], mark['x'], mark['y']
        if name not in _LEVELS | _TEMPO or x < left - space:
            continue
        if top - 8 * space < y < top - space * 0.45:
            placement = 'above'
        elif name in _LEVELS and top + 4.5 * space < y < top + 7 * space:
            placement = 'below'
        else:
            continue
        for nx, ny, onset in events:
            # A heading can start to the left of the first note. Later directions must align with a head.
            if abs(nx - x) > 0.6 * space and not (onset == 0 and x < nx):
                continue
            # A long initial heading such as "Verse 3 - Fast" can extend over several notes.
            # Require an earlier tempo direction before assigning a later tempo change.
            if onset and name in _TEMPO and not any(
                    earlier['mark'] in _TEMPO and left <= earlier['x'] < x - 3 * space
                    and abs(y - earlier['y']) < 2 * space for earlier in marks):
                continue
            anchor = {key: mark[key] for key in ('mark', 'x', 'y', 'size', 'text') if key in mark}
            found.append(dict(anchor, staff=0, bar=0, onset=onset, voice=1, placement=placement,
                              target_x=round(nx, 2), target_y=round(ny, 2)))
            break
    return found


def main() -> int:
    import pymupdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    counts = Counter()
    with args.positions.open() as src, args.out.open('x') as dst:
        for line in src:
            row = json.loads(line)
            labels = [m for m in row['marks'] if m['mark'] in _LEVELS | _TEMPO]
            if not labels:
                continue
            counts['candidate_pages'] += 1
            with pymupdf.open(row['pdf']) as doc:
                page = doc[row['page'] - 1]
                paths = page.get_cdrawings()
                if not paths:
                    continue
                marks = assignments(labels, _visible_spans(page), paths)
            if marks:
                counts['assigned_pages'] += 1
                counts['assigned'] += len(marks)
                counts['later'] += sum(m['onset'] > 0 for m in marks)
                print(json.dumps(dict(pdf=row['pdf'], page=row['page'], coverage='partial', marks=marks)), file=dst)
    print(json.dumps(counts))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
