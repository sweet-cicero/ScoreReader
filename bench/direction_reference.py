"""Assign directions from original digital PDF geometry.

Supply independent position labels from bench.dynamics_reference or bench.markings_reference.
The check ignores event fields in the input. It assigns dynamics at clear attacks
on visible staves. Both ends of a hairpin must align with attacks. It checks tempo
only in the first bar of the top staff. It skips ambiguous voices and durations.
Use bench.compare_markings on the output to compare these partial labels with a reader audit.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bench.dynamics_reference import _glyph as _level
from bench.markings_reference import _ENGLISH_TEMPO, _FONTS, _glyph, _visible_spans

_LEVELS = {'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'sfz'}
_TEMPO = {word.replace(' ', '-') for word in _ENGLISH_TEMPO} | {
    'metronome', 'adagio', 'allegro', 'allegretto', 'andante', 'andantino',
    'moderato', 'largo', 'lento', 'presto', 'maestoso', 'a-tempo',
}
_NOTES = {'w': 4, '\uf077': 4, '\ue0a2': 4, '\uf4bc': 4, '\uf4bd': 2, '\uf4be': 1,
          'œ': 1, '˙': 2, '\uf0cf': 1, '\uf0fa': 2, '\ue0a4': 1, '\ue0a3': 2}
_READABLE = {'Maestro', 'Petrucci', 'Leland', 'Bravura', 'FinaleMaestro'}
_RESTS = {'Œ': 1, 'Ó': 2, '‰': 0.5, '\uf0ce': 1, '\uf0ee': 2, '\ue4e5': 1, '\ue4e4': 2, '\ue4e6': 0.5}
_FLAGS = {'j': 1, 'J': -1, '\uf06a': 1, '\uf04a': -1}
_WEDGES = {'crescendo', 'diminuendo'}
_DYNAMICS = _LEVELS | _WEDGES | {'cresc.', 'dim.'}


def _merge(lines):
    """Combine the parallel strokes that some PDFs use to draw one line."""
    first = last = None
    for line in sorted(set(lines), key=lambda r: (r[1], r[2], r[0])):
        if first and (abs(line[0] - first[0]) > 1 or any(abs(a - b) > 0.4 for a, b in zip(line[1:], first[1:]))):
            yield (first[0] + last[0]) / 2, *first[1:]
            first = None
        first = first or line
        last = line
    if first:
        yield (first[0] + last[0]) / 2, *first[1:]


def _staves(paths: list[dict]):
    """Keep only complete sets of five equally spaced staff lines."""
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
    # A single long line can be a lyric extender between staves.
    rows = sorted(row for row in _merge(lines) if any(
        2.5 < abs(y - row[0]) < 11 and abs(x - row[1]) <= 1 and abs(end - row[2]) <= 1
        for y, x, end in lines))
    vertical = sorted(_merge(vertical))
    for i in range(0, len(rows) - 4, 5):
        top, left, right = rows[i]
        space = (rows[i + 4][0] - top) / 4
        if not 3 <= space <= 10:
            return
        for j, (y, x0, x1) in enumerate(rows[i:i + 5]):
            if abs(y - top - j * space) > 0.4 or abs(x0 - left) > 1 or abs(x1 - right) > 1:
                return
        if len(rows) > i + 5 and rows[i + 5][0] < top + 10 * space:
            return
        yield top, left, right, space, vertical, beams


def _barlines(strokes, top, bottom, space, left, right, dots):
    """Count a double bar once. An opening repeat does not end a bar."""
    edges = [left]
    for x, y, end in strokes:
        if not ((abs(y - top) < 0.08 * space or y < top - 5 * space)
                and (abs(end - bottom) < 0.08 * space or end > bottom + 5 * space)):
            continue
        if x - edges[-1] <= 1.5 * space or right - x < space:
            continue
        if len(edges) == 1 and x < left + 14 * space and all(
                any(0 < a - x < 2 * space and abs(b - top - line * space) < 0.15 * space
                    for a, b in dots) for line in (1.5, 2.5)):
            continue
        edges.append(x)
    edges.append(right)
    return edges


def _length(group, stems, symbols, x, space) -> float | None:
    """Use a dot or an eighth flag only when all voices have the same rhythm."""
    durations = {duration for _, duration in group}
    if len(durations) != 1:
        return
    duration, = durations
    dots = [(a, b) for a, b, sign in symbols if not sign]
    flags = [(a, b, sign) for a, b, sign in symbols if sign]
    if flags:
        if duration != 1 or len(flags) != len(stems):
            return
        for stem, low, high in stems:
            if not any((stem > x) == (sign > 0) and abs(a - stem - 0.6 * space) < 0.25 * space
                       and abs(b - (low if sign > 0 else high) - sign * space) < 0.25 * space
                       for a, b, sign in flags):
                return
        duration /= 2
    if dots:
        if len(dots) != len(group):
            return
        for (a, b), (y, _) in zip(sorted(dots, key=lambda dot: dot[1]), group):
            if not 1 < (a - x) / space < (2.5 if flags else 1.5) or abs(b - y) > 0.7 * space:
                return
        duration *= 1.5
    return duration


def _attacks(heads, strokes, beams, blockers, space, split, rests, symbols):
    """Require one matching stem per note except for whole notes."""
    limit = min(blockers, default=float('inf'))
    onsets = {}
    column = None
    for x, y, duration in heads:
        if column is None or x - column > 0.06 * space:
            column = x
        onsets.setdefault(column, []).append((y, duration))
    if not onsets:
        return
    columns = list(onsets)
    if any(x < columns[0] - 0.1 * space for x, _, _ in symbols):
        return
    # A PDF can draw the same shared rest for both voices.
    onset = 0
    previous = None
    for x, duration in sorted(set(rests)):
        if previous is not None and x - previous < 1.4 * space:
            return
        previous = x
        if x >= columns[0] - 1.4 * space:
            limit = min(limit, x - 1.4 * space)
            break
        onset += duration
    for i, (x, group) in enumerate(onsets.items()):
        if x >= limit or len(group) > 2 or (i + 1 < len(columns) and columns[i + 1] - x < 1.4 * space):
            return
        group.sort()
        stems = [(a, b, c) for a, b, c in strokes if 0.3 < abs(a - x) / space < 0.9
                 and 2 < (c - b) / space < 5
                 and abs((group[0][0] - c) if a > x else (group[-1][0] - b)) < 0.32 * space]
        durations = {duration for _, duration in group}
        if 4 in durations:
            if len(onsets) > 1 or len(durations) > 1 or stems or (len(group) == 1 and split):
                return
        elif len(stems) != len(group) or (len(stems) == 2 and not stems[0][0] < x < stems[1][0]):
            return
        elif split and len(stems) == 1 and stems[0][0] < x:
            # A lone downward stem can identify the lower voice or a shared note.
            return
        yield x, group[0][0], onset
        if any(x0 - 1 <= stem <= x1 + 1 and y0 - 1 <= high and low <= y1 + 1
               for stem, low, high in stems for x0, y0, x1, y1 in beams):
            return
        if i + 1 == len(columns):
            return
        signs = [s for s in symbols if x - 0.1 * space <= s[0] < columns[i + 1] - 0.1 * space]
        length = _length(group, stems, signs, x, space)
        if not length:
            return
        onset += length


def _events(spans: list[dict], geometry, staff):
    """Verify each attack from the last printed barline up to the first ambiguous duration."""
    top, left, right, space, vertical, beams = geometry
    bottom = top + 4 * space
    clefs, heads, blockers, dots = [], [], [], []
    rests, symbols = [], []
    cue = False
    previous = set()
    for span in spans:
        font, size = span['font'], span['size']
        if size <= 0 or font not in _FONTS or span.get('type') == 3 or span.get('opacity') == 0:
            continue
        for code, gid, (x, y), box in span['chars']:
            if y >= bottom + 4 * space:
                continue
            center = (x + box[2]) / 2
            width = (box[2] - x) / size
            kind = _glyph(font, code, width)
            if kind in ('treble', 'bass') and y < top - space:
                previous.add(round(y, 1))
                continue
            if not left <= center <= right or y <= top - 4 * space:
                continue
            ch = chr(code)
            if kind in ('treble', 'bass') and abs(y - top - (3 if kind == 'treble' else 1) * space) < 0.25 * space:
                clefs.append(center)
            elif font in _READABLE and ch in _NOTES and abs(size / space - 4) < 0.15:
                heads.append((center, y, _NOTES[ch]))
            elif kind in ('sharp', 'flat', 'natural') or ch in '0123456789cC ' or 0xe080 <= code <= 0xe08b:
                continue
            elif _level(font, code, gid, width):
                continue
            elif ch in ('.', '\uf02e', '\ue1e7'):
                dots.append((center, y))
                symbols.append((center, y, 0))
            elif ch in _FLAGS and font in _READABLE:
                symbols.append((center, y, _FLAGS[ch]))
            elif ch in _RESTS and font in _READABLE and abs(y - top - 2 * space) < 0.6 * space:
                rests.append((center, _RESTS[ch]))
            elif kind == 'head':
                cue = True
                blockers.append(center - 1.4 * space)
            elif top - space * 1.5 <= y <= bottom + space * 1.5 or ch in 'rR':
                blockers.append(center)
    # A missing set of staff lines must not change the staff numbers below it.
    if len(previous) != staff or len(clefs) != 1 or clefs[0] > left + 5 * space or not heads:
        return
    heads.sort()
    if heads[0][0] <= clefs[0]:
        return
    strokes = [(a, b, c) for a, b, c in vertical if clefs[0] < a <= right + 1
               and b < bottom + 3 * space and c > top - 3 * space]
    edges = _barlines(strokes, top, bottom, space, left, right, dots)
    split = cue or any(x2 - x1 < 0.5 * space for (x1, *_), (x2, *_) in zip(heads, heads[1:]))
    for bar, (start, end) in enumerate(zip(edges, edges[1:])):
        notes = [h for h in heads if start < h[0] < end]
        limits = [x for x in blockers if start <= x < end]
        pauses = [r for r in rests if start < r[0] < end]
        signs = [s for s in symbols if start < s[0] < end]
        for x, y, onset in _attacks(notes, strokes, beams, limits, space, split, pauses, signs):
            yield x, y, bar, onset, start


def assignments(marks: list[dict], spans: list[dict], paths: list[dict]) -> list[dict]:
    """Use only the printed mark position, size and wording from the supplied labels."""
    staves = list(_staves(paths))
    found = []
    for staff, geometry in enumerate(staves):
        top, left, right, space, _, _ = geometry
        events = None
        for mark in marks:
            name, x, y = mark['mark'], mark['x'], mark['y']
            tempo = name in _TEMPO
            if not left - space <= x <= right or not (name in _DYNAMICS or tempo and staff == 0):
                continue
            if any(i != staff and abs((y - row[0]) / row[3] - 2) < 6.5 for i, row in enumerate(staves)):
                continue
            if top - (8 if staff == 0 else 4.5) * space < y < top - space * 0.45:
                placement = 'above'
            elif not tempo and top + 4.5 * space < y < top + 8.5 * space:
                placement = 'below'
            else:
                continue
            if events is None:
                events = list(_events(spans, geometry, staff))
            aligned = [(nx, ny, bar, t) for nx, ny, bar, t, start in events
                       if abs(nx - x) <= (0.6 if tempo else 1.35) * space
                       or (t == 0 and x < nx and (bar == 0 or (name in _LEVELS and start < x)))]
            if len(aligned) != 1:
                continue
            nx, ny, bar, onset = aligned[0]
            if tempo:
                # A metronome value after a long heading can print above a later attack.
                if bar or (onset and name == 'metronome'):
                    continue
                if onset and not any(earlier['mark'] in _TEMPO and left <= earlier['x'] < x - 3 * space
                                     and abs(y - earlier['y']) < 2 * space for earlier in marks):
                    continue
            anchor = {key: mark[key] for key in ('mark', 'x', 'y', 'size', 'text') if key in mark}
            if name in _WEDGES:
                ends = [(b, t) for x2, _, b, t, _ in events if 'x2' in mark and abs(x2 - mark['x2']) < 0.8 * space]
                if len(ends) != 1 or ends[0] <= (bar, onset):
                    continue
                anchor.update(x2=mark['x2'], end_bar=ends[0][0], end_onset=ends[0][1])
            found.append(dict(anchor, staff=staff, bar=bar, onset=onset, voice=1, placement=placement,
                              target_x=round(nx, 2), target_y=round(ny, 2)))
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
            labels = [m for m in row['marks'] if m['mark'] in _DYNAMICS | _TEMPO]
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
                counts['later'] += sum(m['bar'] > 0 or m['onset'] > 0 for m in marks)
                print(json.dumps(dict(pdf=row['pdf'], page=row['page'], coverage='partial', marks=marks)), file=dst)
    print(json.dumps(counts))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
