"""Assign directions from original digital PDF geometry.

Supply independent position labels from bench.dynamics_reference or bench.markings_reference.
The check ignores event fields in the input. It assigns dynamics at clear attacks
on visible staves. Both ends of a hairpin must align with attacks. It checks opening tempo
marks and tempo changes that have clear printed positions. It skips ambiguous voices and durations.
It also checks where a sung repeat count starts before a short barline.
Use --notes for articulations, fermatas, breaths, and caesuras.
Use --event-choices to check uncertain tempo changes and centered caesuras separately.
Use bench.compare_markings on the output to compare these partial labels with a reader audit.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from bench.dynamics_reference import _glyph as _level
from bench.metronome_reference import tempo_marks
from bench.markings_reference import (
    _ENDING_TITLE, _ENGLISH_TEMPO, _FONTS, _glyph, _staccato_rows, _subset_fonts, _visible_spans,
)

_NOTE_MARKS = {'accent', 'strong-accent', 'staccato', 'tenuto', 'fermata', 'breath-mark', 'caesura',
               'trill', 'turn', 'mordent', 'single-wave'}
_LEVELS = {'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'sfz'}
_TEMPO = {word.replace(' ', '-') for word in _ENGLISH_TEMPO} | {
    'metronome', 'adagio', 'allegro', 'allegretto', 'andante', 'andantino',
    'moderato', 'largo', 'lento', 'presto', 'maestoso', 'a-tempo',
}
_NOTES = {'w': 4, 'ϖ': 4, '\uf077': 4, '\ue0a2': 4, '\uf4bc': 4, '\uf4bd': 2, '\uf4be': 1,
          'œ': 1, '˙': 2, '\uf0cf': 1, '\uf0fa': 2, '\ue0a4': 1, '\ue0a3': 2}
_READABLE = {'Anastasia', 'Maestro', 'MaestroSubset', 'Petrucci', 'Leland', 'Bravura', 'FinaleMaestro',
             'EngraverFontSet', 'MScore', 'Opus', 'OpusStd', 'Sonata', 'Aloisen', 'Vivo', 'NWC2STDA', 'Emmentaler'}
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


def _beam_paths(path):
    """Separate straight beams from curved slurs. Keep unknown fills as timing limits."""
    items = path['items']
    if path['type'] in ('f', 'fs'):
        x0, y0, x1, y1 = path['rect']
        if x1 - x0 <= 2 or y1 - y0 <= 1 or any(i[0] == 'c' for i in items):
            return
        height = 0
        if len(items) == 1 and items[0][0] == 're':
            height = y1 - y0
        elif len(items) == 2 and all(i[0] == 're' for i in items):
            # Two rectangles in one path can form two beams.
            first, second = sorted((i[1] for i in items), key=lambda box: box[1])
            if (first[3] < second[1] and abs(first[0] - second[0]) < 0.1
                    and abs(first[2] - second[2]) < 0.1):
                for box in (first, second):
                    yield *box, box[3] - box[1]
                return
        elif len(items) in (3, 4, 5) and all(i[0] == 'l' for i in items):
            points = set(tuple(p) for i in items for p in i[1:3])
            # Rounded endpoints can add a short edge at each end of a sloped beam.
            if all(min(abs(x - x0), abs(x - x1)) < 0.35 for x, _ in points):
                sides = [[y for x, y in points if abs(x - edge) < 0.35] for edge in (x0, x1)]
                if all(sides):
                    left, right = (max(side) - min(side) for side in sides)
                    if abs(left - right) < 0.25:
                        height = (left + right) / 2
        elif len(items) >= 18 and all(i[0] == 'l' for i in items):
            # Some print drivers trace a slur with short straight segments.
            # Its tips meet at each end. The curve bows away from the line between the tips.
            points = [i[1] for i in items] + [items[-1][2]]
            tips = [[y for x, y in points if abs(x - edge) < 0.05] for edge in (x0, x1)]
            if all(ys and max(ys) - min(ys) < 0.8 for ys in tips):
                left, right = (sum(ys) / len(ys) for ys in tips)
                if any(abs(y - left - (x - x0) * (right - left) / (x1 - x0)) > 1.2
                       for x, y in points):
                    return
        # Some PDFs fill the page behind the notation with one large rectangle.
        if x1 - x0 > 200 and height > 200:
            return
        yield x0, y0, x1, y1, height


def _stroke_beams(strokes):
    """A printer can put each parallel stroke of a beam in a separate path."""
    for (x0, x1), ys in strokes.items():
        if len(ys) < 5:
            continue
        # Separate two beams between the same pair of stems.
        groups = []
        for left, right in sorted(ys):
            if not groups or left - groups[-1][-1][0] > 0.4:
                groups.append([])
            groups[-1].append((left, right))
        for group in groups:
            height = group[-1][0] - group[0][0]
            if len(group) >= 5 and height > 1:
                yield x0, min(group[0]), x1, max(group[-1]), height


def _staff_rows(lines):
    """Join staff line segments that meet at a printed barline."""
    rows = []
    for y, left, right in sorted(lines):
        # A beam on the line can occur between two consecutive staff segments.
        if (rows and abs(y - rows[-1][0]) < 0.05
                and rows[-1][1] - 0.25 <= left < rows[-1][2] + 0.25):
            rows[-1] = (y, min(left, rows[-1][1]), max(right, rows[-1][2]))
        else:
            rows.append((y, left, right))
    # A short final syllable can use five lines shorter than 100 points.
    short = [r for r in rows if 80 < r[2] - r[1] <= 100]
    complete = set()
    for i, (top, left, right) in enumerate(short[:-4]):
        group = short[i:i + 5]
        gap = (group[-1][0] - top) / 4
        if any(end - start > 100 and abs(y - top) < .3 for y, start, end in rows):
            continue
        if 3 <= gap <= 10 and all(abs(y - top - j * gap) < .3 and abs(a - left) < .5 and abs(b - right) < .5
                                 for j, (y, a, b) in enumerate(group)):
            complete.update(group)
    return [row for row in rows if row[2] - row[1] > 100 or row in complete]


def _staves(paths: list[dict], *, filled_lines=False):
    """Keep only complete sets of five equally spaced staff lines."""
    lines, vertical, beams, rectangles = [], [], [], []
    strokes = {}
    for path in paths:
        beams.extend(_beam_paths(path))
        for item in path['items']:
            if item[0] == 're' and path['type'] == 'f':
                x, y, end, bottom = item[1]
                # Mosaic prints staff lines and stems as thin filled rectangles.
                if filled_lines and end - x > 100 and 0 < bottom - y < 0.6:
                    lines.append(((y + bottom) / 2, x, end))
                elif filled_lines and 0.1 < end - x < 1 and bottom - y > 8:
                    vertical.append(((x + end) / 2, y, bottom))
                elif 0.01 < end - x < 3 and bottom - y >= 11:
                    rectangles.append(((x + end) / 2, y, bottom, end - x))
            if item[0] != 'l':
                continue
            (x, y), (end, bottom) = sorted(item[1:3])
            if end - x > 15 and abs(y - bottom) < 0.2:
                lines.append((y, x, end))
            # Rounding in the print driver can tilt a short barline by a fraction of a point.
            elif abs(bottom - y) > 1.5 and abs(x - end) < min(0.4, max(0.2, 0.03 * abs(bottom - y))):
                vertical.append((x, min(y, bottom), max(y, bottom)))
            # A long horizontal beam can have the same span as a short staff line.
            if path['type'] == 's' and 2 < end - x and abs(bottom - y) < 0.5 * (end - x):
                strokes.setdefault((x, end), []).append((y, bottom))
    beams.extend(_stroke_beams(strokes))
    # A single long line can be a lyric extender between staves.
    lines = _staff_rows(lines)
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
        if len(rows) > i + 5 and rows[i + 5][0] < top + 6.9 * space:
            return
        # Some print drivers fill a narrow rectangle from the first staff line to the fifth.
        bars = [(x, y, z) for x, y, z, w in rectangles if left < x < right and w < 0.3 * space
                and abs(y - top) < 0.1 * space and abs(z - top - 4 * space) < 0.1 * space]
        yield top, left, right, space, sorted(vertical + bars) if bars else vertical, beams


def _pitch_band(staves, index):
    """Separate the pitches of two closely spaced systems at the middle of their gap."""
    top, _, _, space, *_ = staves[index]
    bottom = top + 4 * space
    low, high = top - 4 * space, bottom + 4 * space
    if index:
        y, _, _, gap, *_ = staves[index - 1]
        if top - y < 8 * gap:
            low = max(low, (top + y + 4 * gap) / 2)
    if index + 1 < len(staves) and staves[index + 1][0] < top + 8 * space:
        high = (bottom + staves[index + 1][0]) / 2
    return low, high


def _short_barlines(staves, spans):
    """Check paired strokes, three-part dashes, and repeated chant divisions."""
    matches = [set() for _ in staves]
    if staves and any(s['font'] == 'NWC2STDA' for s in spans):
        # NoteWorthy divides a long barline between the staves of a system.
        segments = []
        for x, y, end in staves[0][4]:
            if segments and abs(x - segments[-1][0]) < 0.02 and abs(y - segments[-1][2]) < 0.02:
                segments[-1][2] = end
            else:
                segments.append([x, y, end])
        for x, top, bottom in segments:
            rows = [i for i, (y, left, right, space, *_) in enumerate(staves)
                    if left < x < right and top <= y + 0.1 * space and bottom >= y + 3.9 * space]
            if len(rows) > 1:
                for i in rows:
                    matches[i].add(x)
    candidates = []
    for top, left, right, space, vertical, _ in staves:
        row = {}
        for n, (x, y, end) in enumerate(vertical):
            if not left < x <= right + 0.1 * space:
                continue
            # A tick straddles the top line. A longer stroke joins the top and middle lines.
            height = (end - y) / space
            center = ((y + end) / 2 - top) / space
            if 0.82 < height < 1.25 and abs(center) < 0.12:
                row[x] = 'tick'
            elif abs(height - 2) < 0.15 and abs(center - 1) < 0.1:
                row[x] = 'short'
            elif (abs(y - top) < 0.1 * space and 0.65 < height < 0.85 and n + 2 < len(vertical)
                  and all(abs(xx - x) < 0.08 * space and abs((yy - y) / space - step) < 0.12
                          and abs((zz - end) / space - step) < 0.12
                          for (xx, yy, zz), step in zip(vertical[n + 1:n + 3], (1.5, 3)))):
                matches[len(candidates)].add(x)
        candidates.append(row)
    if not any(candidates):
        return matches
    symbols = list(_note_positions(spans))
    joined = set()
    for i, (upper, lower) in enumerate(zip(staves, staves[1:])):
        top, left, _, space, vertical, _ = upper
        bottom = lower[0] + 4 * lower[3]
        if abs(left - lower[1]) > space or not any(
                abs(x - left) < space and y <= top + 0.5 and end >= bottom - 0.5 for x, y, end in vertical):
            continue
        joined.update((i, i + 1))
        for x, kind in candidates[i].items():
            if candidates[i + 1].get(x) != kind:
                continue
            # Exclude short stems at the same horizontal position in both parts.
            if any(abs(x - a) < space and top - 3 * space < b < bottom + 3 * space for a, b, _ in symbols):
                continue
            matches[i].add(x)
            matches[i + 1].add(x)
    # Repeated, isolated strokes on at least three single staves confirm a chant division.
    divisions = {}
    for i, row in enumerate(candidates):
        if i in joined:
            continue
        top, left, right, space, *_ = staves[i]
        positions = [(a, mark) for a, b, mark in symbols if top - 3 * space < b < top + 7 * space]
        for x, kind in row.items():
            # A rest has no stem. A chant division can stand closer to a rest than to a notehead.
            if any(a < x for a, _ in positions) and all(
                    abs(a - x) > (1 if mark == 'rest' else 1.5) * space for a, mark in positions):
                divisions.setdefault(kind, {}).setdefault(i, []).append(x)
    for rows in divisions.values():
        if len(rows) >= 3:
            for i, xs in rows.items():
                matches[i].update(xs)
    return matches


def _barlines(strokes, top, bottom, space, left, right, dots, digits, short):
    """Count a double bar once. An opening repeat does not end a bar."""
    edges = [left]
    repeats = set()
    for x, y, end in strokes:
        if x not in short and not ((abs(y - top) < 0.12 * space or y < top - 5 * space)
                                   and (abs(end - bottom) < 0.12 * space or end > bottom + 5 * space)):
            continue
        if x - edges[-1] <= 1.5 * space or right - x < space:
            continue
        # An opening repeat can follow a barline and a new time signature.
        after_meter = x - edges[-1] < 6 * space and all(
            any(edges[-1] < a < x and abs(b - top - line * space) < 0.2 * space
                for a, b in digits) for line in (1, 3))
        # Two pairs of dots can enclose a wide backward and forward repeat.
        double_repeat = len(edges) > 1 and x - edges[-1] < 2.5 * space and all(
            any(0 < edges[-1] - a < space and abs(b - top - line * space) < 0.15 * space
                for a, b in dots) for line in (1.5, 2.5))
        opening = after_meter or double_repeat or (len(edges) == 1 and x < left + 14 * space)
        # A repeat after sung notes starts a new measure. Its dots have no duration.
        pair = sorted({(a, b) for a, b in dots if 0 < a - x < 2 * space})
        if pair and all(any(abs(b - top - line * space) < 0.15 * space for _, b in pair)
                        for line in (1.5, 2.5)):
            if len(pair) == 2 and abs(pair[0][0] - pair[1][0]) < 0.1 * space:
                repeats.update(pair)
            if opening:
                continue
        edges.append(x)
    edges.append(right)
    return edges, repeats


def _parallel_beams(stem, strokes, first, second, space):
    """Use the stem tips to find the slope and the outer beam of two full beams."""
    for outer, inner in ((first, second), (second, first)):
        a, b, c, d, h = outer
        left, top, right, bottom, height = inner
        if (c <= a or right - left < 1.5 * space or left < a - .2 * space or right > c + .2 * space
                or abs(h - height) > .1 * space):
            continue
        # A bounding box gives the rise. The stems identify which end is higher.
        rise, inner_rise = d - b - h, bottom - top - height
        slope = rise / (c - a)
        if abs(slope * (right - left) - inner_rise) > .15 * space:
            continue
        for sign in (1, -1):
            def line(x):
                return (b + d) / 2 + sign * slope * (x - (a + c) / 2)

            distance = (top + bottom) / 2 - line((left + right) / 2)
            if not .55 * space < abs(distance) < 1.05 * space:
                continue
            # The inner beam must cross both stems on the notehead side of the outer beam.
            tip = 1 if distance > 0 else 2

            def attached(candidate, x):
                return abs(candidate[0] - x) < .2 * space and abs(candidate[tip] - line(x)) < .32 * space

            if not attached(stem, stem[0]):
                continue
            if (all(any(attached(s, x) for s in strokes) for x in (a, c))
                    and all(any(attached(s, x) and s[1] < line(x) + distance < s[2]
                                for s in strokes) for x in (left, right))):
                return True
    return False


def _beam_count(stem, strokes, beams, space) -> int | None:
    """Check for a main beam and an optional short beam for a sixteenth note."""
    x, low, high = stem
    hits = [(a, b, c, d, h) for a, b, c, d, h in beams
            if a - 1 <= x <= c + 1 and b - 1 <= high and low <= d + 1
            # Large rectangular fills can cover text or a slur. Sloped beams keep their thin ends.
            and not (h > 1.75 * space and c - a > 3 * space and abs(h - (d - b)) < .05)
            # A short thin ledger line can cross the stem of a note outside the staff.
            and not (0 < h < 0.22 * space and 1.4 * space < c - a < 2.2 * space)]
    if not hits:
        return 0
    if len(hits) > 2 or any(not 0.35 <= h / space <= 0.65 for _, _, _, _, h in hits):
        return
    if len(hits) == 2 and all(c - a >= 1.5 * space for a, _, c, _, _ in hits):
        return 2 if _parallel_beams(stem, strokes, hits[0], hits[1], space) else None
    hits.sort(key=lambda hit: hit[2] - hit[0], reverse=True)
    a, b, c, d, _ = hits[0]
    if not any(b - 1 <= y <= d + 1 for y in (low, high)):
        return
    if not all(any(abs(s - end) < 0.2 * space and b - 1 <= y <= d + 1
                   for s, u, v in strokes for y in (u, v)) for end in (a, c)):
        return
    if len(hits) == 1:
        return 1
    left, top, right, bottom, _ = hits[1]
    if not 0.5 < (right - left) / space or min(abs(x - left), abs(x - right)) > 0.2 * space:
        return
    middle = (top + bottom) / 2
    tip = min((low, high), key=lambda y: abs(y - (b + d) / 2))
    if low < middle < high and 0.5 < abs(tip - middle) / space < 1.15:
        return 2


def _lengths(group, stems, beams, strokes, signs, x, space, anchors=None, *, lower_dot=False):
    """Use stem direction to separate two voices. Each dot must have a clear target."""
    if any(value is None for _, value in group):
        return
    dots = sorted(((a, b) for a, b, kind in signs if not kind), key=lambda dot: dot[1])
    if len(dots) > len(group):
        return
    # Two displaced heads can share a column of dots to the right of both stems.
    shifted = (len(dots) == len(group) == 2 and all(stems)
               and abs(dots[0][0] - dots[1][0]) < .08 * space
               and .4 < (group[1][0] - group[0][0]) / space < .6
               and all(.35 * space < a - x < .8 * space for a, _, _ in stems)
               and all(2 < (a - x) / space < 2.75 for a, _ in dots))
    # A dot for one pitch can start to the right of the dot for the other pitch.
    staggered = (len(dots) == len(group) == 2 and group[0][1] == group[1][1] == 2
                 and 1.05 < (dots[0][0] - dots[1][0]) / space < 1.3
                 and 1 < (dots[1][0] - x) / space < 1.5
                 and all(abs(b - y) < .12 * space for (_, b), (y, _) in zip(dots, group)))
    near = (anchors and len(dots) == 1 and len(group) == 2 and group[0][0] == group[1][0]
            and group[0][1] == 1 and group[1][1] == 2 and 1 < (anchors[1] - anchors[0]) / space < 1.4)
    double = (len(dots) == len(group) == 2 and group[1][1] == 2 and group[1][0] - group[0][0] > space
              and abs(dots[0][1] - dots[1][1]) < .05 * space and abs(dots[0][1] - group[1][0]) < .2 * space
              and .7 * space < abs(dots[0][0] - dots[1][0]) < 1.2 * space)
    if double:
        dots = [min(dots)]
    dotted = dict(enumerate(dots))
    if len(dots) == 1 and len(group) == 2 and group[0] == group[1] and not anchors:
        # Opposing stems can share one printed head and its dot.
        dotted[1] = dots[0]
    elif len(dots) == 1 and len(group) == 2:
        matches = [i for i, (y, value) in enumerate(group) if abs(y - dots[0][1]) <= 0.7 * space
                   and (not anchors or (.75 if near and i == 1 else 1)
                        < (dots[0][0] - anchors[i]) / space < (1.95 if value == 4 else 1.5))]
        if len(matches) == 2 and lower_dot:
            matches = [1]
        if len(matches) != 1:
            return
        dotted = {matches[0]: dots[0]}
    lengths = []
    for voice, ((y, value), stem) in enumerate(zip(group, stems)):
        origin = anchors[voice] if anchors else x
        flags = [(a, b, sign) for a, b, sign in signs if sign and (len(group) == 1 or (sign < 0) == voice)]
        beam = _beam_count(stem, strokes, beams, space) if stem else 0
        if beam is None or (beam and flags) or (value != 1 and (flags or beam)):
            return
        if flags:
            if len(flags) != 1:
                return
            a, b, sign = flags[0]
            edge, low, high = stem
            if (edge > origin) != (sign > 0) or abs(a - edge - 0.6 * space) >= 0.25 * space:
                return
            offset = sign if abs(sign) == 1 else 0.4 * sign
            if abs(b - (low if sign > 0 else high) - offset * space) >= 0.25 * space:
                return
        if flags or beam:
            value /= 2 ** (abs(flags[0][2]) if flags else beam)
        if voice in dotted:
            a, b = dotted[voice]
            # A whole note has a wider head and needs more room for its dot.
            reach = 2.5 if flags else (1.95 if value == 4 else 1.5)
            close = (.75 if near and voice == 1 else 1) < (a - origin) / space < reach
            if not (close or shifted or staggered) or abs(b - y) > 0.7 * space:
                return
            value *= 1.75 if double else 1.5
        lengths.append(value)
    return lengths


def _triplet_columns(columns, strokes, beams, threes, space):
    """Require a printed three, one beam, and three stems at separate attacks."""
    result = set()
    for a, b, c, d, height in beams:
        if not 0.35 < height / space < 0.65 or not any(
                abs(x - (a + c) / 2) < space and b - 1.85 * space < y < d + 2.6 * space
                for x, y in threes):
            continue
        stems = [x for x, low, high in strokes if a - 1 < x < c + 1 and 2 < (high - low) / space < 5
                 and any(b - 1 < tip < d + 1 for tip in (low, high))]
        if len(stems) != 3 or abs(min(stems) - a) > 1 or abs(max(stems) - c) > 1:
            continue
        group = [x for x in columns if any(0.3 < abs(s - x) / space < 0.9 for s in stems)]
        if len(group) == 3:
            result.update(group)
    return result


def _parallel_triplet(notes, strokes, beams, threes, space, peer):
    """Check two beams against one printed three and a beat on the next staff."""
    heads = {}
    for x, y, value in notes:
        heads.setdefault(x, []).append((y, value))
    columns = sorted(heads)
    group = sorted(_triplet_columns(columns, strokes, beams, threes, space))
    if len(group) != 3:
        return
    start = columns.index(group[0])
    if columns[start:start + 3] != group or start + 3 >= len(columns):
        return
    after = columns[start + 3]
    if any(len(heads[x]) != 2 or any(v != 1 for _, v in heads[x]) for x in group):
        return
    for side, index, tip in ((1, 0, 1), (-1, 1, 2)):
        stems = []
        for x in group:
            y = heads[x][index][0]
            matches = [s for s in strokes if .4 * space < side * (s[0] - x) < .72 * space
                       and 1.5 * space < s[2] - s[1] < 5 * space and abs(s[3 - tip] - y) < .25 * space]
            if len(matches) != 1 or _beam_count(matches[0], strokes, beams, space) != 1:
                return
            stems.append(matches[0])
        if not any(abs(a - stems[0][0]) < .12 * space and abs(c - stems[-1][0]) < .12 * space
                   and all(b - 1 <= s[tip] <= d + 1 for s in stems) for a, b, c, d, _ in beams):
            return
    first = {q for x, q in peer if abs(x - group[0]) < .15 * space}
    following = {q for x, q in peer if abs(x - after) < .15 * space}
    if len(first) == 1 and following == {min(first) + 1}:
        for i, x in enumerate(group):
            yield x, heads[x][0][0], min(first) + i / 3


def _lower_octave(x, group, strokes, space):
    """Check for two lower heads an octave apart on one downward stem."""
    if len(group) != 3:
        return None
    (high, _), (middle, d), (low, length) = group
    if (d not in (1, 2) or d != length or middle - high < 0.4 * space
            or abs(low - middle - 3.5 * space) > 0.15 * space):
        return None
    matching = [(a, b, c) for a, b, c in strokes if 0.3 < (x - a) / space < 0.9
                and abs(b - middle) < 0.32 * space and 2 < (c - low) / space < 5]
    return matching[0] if len(matching) == 1 else None


def _shared_half_notes(onsets, strokes, space):
    """Follow two moving voices when another voice holds their starting pitch."""
    columns = list(onsets)
    result = {}
    for x, moved, following in zip(columns, columns[1:], columns[2:]):
        if (not 1.4 * space <= moved - x <= 2.3 * space or following - moved < 2.5 * space
                or len(onsets.get(x, ())) != 2 or len(onsets.get(moved, ())) != 1
                or sorted(d for _, d in onsets[following]) != [2, 2]):
            continue
        (y, value), (held, duration) = sorted(onsets[x], key=lambda h: h[1])
        low, other = onsets[moved][0]
        if ((value, duration, other) != (2, 4, 2)
                or abs(held - low) > 0.1 * space or abs(y - held) < 0.75 * space):
            continue
        # The whole note and the displaced half note share a pitch. The two halves
        # must have opposite stems and another pair of halves must follow them.
        stems = []
        for a, b in sorted(((x, y), (moved, low)), key=lambda h: h[1]):
            up = not stems
            matches = [(u, top, bottom) for u, top, bottom in strokes
                       if 0.3 * space < (u - a if up else a - u) < 0.9 * space
                       and abs((bottom if up else top) - b) < 0.32 * space
                       and 2 * space < bottom - top < 5 * space]
            if len(matches) != 1:
                break
            stems.extend(matches)
        if len(stems) == 2:
            onsets[x] = [(y, 2), (low, 2)]
            del onsets[moved]
            result[x] = stems
    return result


def _trio_stems(points, strokes, space):
    """Find the two stems of a three-note chord with one displaced head."""
    (a, high, h), (b, middle, m), (c, low, l) = points
    if (a == c < b and h == m == l == 1 and .4 * space < middle - high < .6 * space
            and low - middle > .75 * space):
        # Two heads of a second can sit on opposite sides of the upper stem.
        up = [s for s in strokes if abs(s[0] - (a + b) / 2) < .1 * space and abs(s[2] - high) < .2 * space
              and 2 * space < high - s[1] < 5 * space]
        down = [s for s in strokes if .4 * space < c - s[0] < .75 * space and abs(s[1] - low) < .2 * space
                and 2 * space < s[2] - low < 5 * space]
        if len(up) == len(down) == 1:
            return True, [up[0], down[0]]
    if (a == c or any(value not in (1, 2) for value in (h, m, l))
            or low - high < .75 * space):
        return
    # A chord on one stem can face a single pitch on the other stem.
    if a < c:
        upper = a == b
        if upper and (middle - high < .75 * space or low - middle > .65 * space):
            return
        if not upper and (low - middle < .75 * space or middle - high > .65 * space):
            return
    else:
        # A second on a shared stem puts its two heads on opposite sides of the stem.
        upper = b == c
        if not .4 < abs((high if upper else low) - middle) / space < .6:
            return
    if m != (h if upper else l):
        return
    up_x, down_x = min(a, b), max(b, c)
    up_y, down_y = (middle if upper else high), (low if upper else middle)
    up = [s for s in strokes if .32 < (s[0] - up_x) / space < .85 and abs(s[2] - up_y) < .32 * space
          and 1.8 < (high - s[1]) / space < 5]
    down = [s for s in strokes if .32 < (down_x - s[0]) / space < .85 and abs(s[1] - down_y) < .32 * space
            and 1.8 < (s[2] - low) / space < 5]
    if len(up) == len(down) == 1 and up[0] != down[0]:
        return upper, [up[0], down[0]]


def _inner_part(points, strokes, beams, space):
    """Verify a sustained inner part with a separate upward stem to the right."""
    (a, high, h), (b, middle, m), (c, low, l) = points
    if (a != c or b <= a or not high < middle < low or l != 1 or h not in (1, 2)
            or m not in (1, 2) or m < h or min(middle - high, low - middle) < .4 * space
            or min(middle - high, low - middle) > .6 * space):
        return
    found = []
    for x, y, side in [(a, high, 1), (c, low, -1), (b, middle, 1)]:
        hit = [s for s in strokes if .36 < (s[0] - x) * side / space < .76
               and abs((s[2] if side > 0 else s[1]) - y) < .24 * space and 2 < (s[2] - s[1]) / space < 4]
        if len(hit) != 1:
            return
        found.extend(hit)
    upper, lower, inner = [_beam_count(s, strokes, beams, space) for s in found]
    if inner != 0 or upper != lower or upper not in (0, 1) or (upper and h == 2):
        return
    if m != 2 * l / 2 ** lower:
        return
    return (1 if m == h and not upper else 3), found[:2]


def _offset_trios(onsets, strokes, space, targets, chords, offset, anchors, beams):
    columns = list(onsets)
    for x, other in zip(columns, columns[1:]):
        gap = (other - x) / space
        if (x not in onsets or x in offset or other in offset or not .95 < gap < 2.1
                or len(onsets[x]) + len(onsets[other]) != 3):
            continue
        # Treat rounding differences in the two copies of a unison as one pitch.
        points = sorted(((a, y, value) for a in (x, other) for y, value in onsets[a]),
                        key=lambda n: round(n[1], 2))
        if gap >= 1.35:
            (a, high, h), (b, middle, m), (c, low, length) = points
            # A moving octave can start on the same pitch as a sustained upper half note.
            octave = (a < b == c and h == 2 and m == length == 1 and abs(high - middle) < .1 * space
                      and abs(low - middle - 3.5 * space) < .1 * space)
            # An inner part can move to the right of two outer pitches on one upward stem.
            if (a == c < b and h == m == length == 1 and min(middle - high, low - middle) > .75 * space):
                up = _one_stem(a, onsets[a], strokes, space, True)
                down = [s for s in strokes if .4 < (b - s[0]) / space < .75 and abs(s[1] - middle) < .25 * space
                        and 2 * space < s[2] - s[1] < 5 * space]
                if up and up[0] > a and len(down) == 1:
                    offset[x], anchors[x] = [up, down[0]], [a, b]
                    for u, y, _ in points:
                        chords[round(u, 2), round(y, 2)] = 1 if u == a else 2
                    targets[round(b, 2), round(middle, 2)] = x
                    onsets[x] = [(high, h), (middle, m)]
                    del onsets[other]
                continue
            if not octave:
                continue
        result = _trio_stems(points, strokes, space)
        if result is None:
            result = _inner_part(points, strokes, beams, space)
            if result is None:
                continue
            voice, offset[x] = result
        else:
            upper, offset[x] = result
            voice = 1 if upper else 2
        anchors[x] = [points[0][0], points[2][0]]
        for j, (a, y, _) in enumerate(points):
            key = round(a, 2), round(y, 2)
            chords[key] = (1, voice, 2)[j]
            if a == other:
                targets[key] = x
        onsets[x] = [points[0][1:], points[2][1:]]
        del onsets[other]


def _split_neighbors(onsets, strokes, space, targets, chords, offset, anchors, symbols, top, *, split=True):
    """Check both stem contacts independently for close notes on a divided staff."""
    crossings = set()
    columns = list(onsets)
    for x, other in zip(columns, columns[1:]):
        gap = (other - x) / space
        if not 0.25 < gap < 2.75 or len(onsets.get(x, ())) != 1 or len(onsets[other]) != 1:
            continue
        left, right = onsets[x][0], onsets[other][0]
        step = abs(left[0] - right[0]) / space
        # A chant can have a single divided third. Require the lower half note and both stems.
        if not split and not (gap < .85 and left[1] == 2 and right[1] == 1
                              and .9 < (left[0] - right[0]) / space < 1.1):
            continue
        # Aligned thirds can have a small offset between the two text runs.
        close = gap <= 0.85
        # A lower quarter can sit just to the right of a flagged eighth an octave above it.
        octave = (close and .35 < gap < .65 and left[1] == right[1] == 1
                  and 3.4 < (right[0] - left[0]) / space < 4.1
                  and any(sign == 1 and 1 < (a - x) / space < 1.5 and b < left[0] - space
                          for a, b, sign in symbols))
        if close and not octave and not (left[1] in (1, 2) and right[1] in (1, 2) and 0.4 < step < 2.1):
            continue
        unison = left[1] == right[1] == 4 and step < 0.1 and 1.3 < gap < 1.8
        # A sign can shift the lower whole note at the end of a divided phrase.
        final = (left[1] == right[1] == 4 and .9 < gap < 1.35
                 and .9 < (right[0] - left[0]) / space < 1.1 and other == columns[-1]
                 and len(columns) >= 3 and len(onsets.get(columns[-3], ())) == 2)
        # A wide whole note can displace a unison or a second in the moving voice.
        held = (left[1] in (1, 2) and right[1] == 4 and step < .1 and gap > 1.4
                or step < .04 and 1.2 < gap < 1.5 and 4 in (left[1], right[1]) and left[1] != right[1])
        # A dotted upper note can sit to the right of the lower note on the same pitch.
        outward = (1 < gap < 1.4 and step < .04 and left[0] >= right[0] and left[1] == 1 and right[1] in (1, 2)
                   and any(not sign and 1 < (a - other) / space < 1.5 and abs(y - right[0]) < .7 * space
                           for a, y, sign in symbols)
                   and any(0.3 < (x - a) / space < 0.9 and abs(b - left[0]) < .32 * space
                           and 2 < (c - b) / space < 5 for a, b, c in strokes))
        second = 4 in (left[1], right[1]) and .4 < step < .6 and gap < 1.6
        # A dot or accidental can push one voice past the normal width of a second.
        separated = (1.35 < gap < 2.75 and left[1] in (1, 2) and right[1] in (1, 2)
                     and (-0.05 < (right[0] - left[0]) / space < 0.6)
                     and (0.4 < step or step < .05 and (left[1] != right[1] or any(
                         not sign and min(abs(u - a - 1.25 * space) for a in (x, other)) < .25 * space
                         for u, _, sign in symbols))))
        # An upper half note and two quarters can fill the entire lower whole note.
        sustained = (x == columns[0] and len(columns) == 4 and .9 < gap < 1.35
                     and left[1] == 2 and right[1] == 4 and right[0] - left[0] > 2 * space
                     and all(len(onsets[a]) == 1 and onsets[a][0][1] == 1 for a in columns[2:])
                     and not symbols)
        if (not (close or unison or final or sustained or held or second or separated or outward)
                and (gap >= 1.4 or not 0.4 < step < 1.1)):
            continue
        # Whole notes have no stems. A shorter value needs exactly one contact on its own side.
        crossed = (x == columns[0] and len(columns) >= 4 and 1 < gap < 1.4 and not symbols
                   and left[1] == 1 and right[1] == 2 and .4 < (left[0] - right[0]) / space < .6
                   and len(onsets[columns[2]]) == 1 and onsets[columns[2]][0][1] == 1
                   and onsets[columns[2]][0][0] < right[0] - space and len(onsets[columns[3]]) == 2)
        pair = [(other, *right), (x, *left)] if outward else sorted(((x, *left), (other, *right)), key=lambda n: n[1])
        if crossed:
            pair.reverse()
        stems = []
        for i, (a, y, value) in enumerate(pair):
            matches = [(u, t, b) for u, t, b in strokes if 0.3 < abs(u - a) / space < 0.9
                       and 2 < (b - t) / space < 5 and abs((b if u > a else t) - y) < 0.32 * space]
            if (not matches and i and stems[0] and top is not None and gap < 1.4
                    and y >= top + 5 * space and value in (1, 2)):
                # The lower stem can stop early below a ledger line.
                matches = [(u, t, b) for u, t, b in strokes if 0.4 < (a - u) / space < 0.72
                           and 1.5 < (b - t) / space <= 2 and abs(t - y) < 0.2 * space]
            if value == 4 and not matches:
                stems.append(None)
            elif value in (1, 2) and len(matches) == 1 and (matches[0][0] < a) == bool(i):
                stems.append(matches[0])
            else:
                break
        if len(stems) != 2 or stems == [None, None] and not (unison or final):
            continue
        if crossed:
            if abs(stems[0][0] - stems[1][0]) > .1 * space:
                continue
            crossings.add(x)
        offset[x] = stems
        anchors[x] = [a for a, _, _ in pair]
        if outward:
            onsets[x] = onsets.pop(other) + onsets[x]
        else:
            onsets[x].extend(onsets.pop(other))
        if not unison:
            targets[round(other, 2), round(right[0], 2)] = x
            for voice, (a, y, _) in enumerate(pair, 1):
                chords[round(a, 2), round(y, 2)] = voice
    return crossings


def _offset_heads(onsets, strokes, space, split, targets, anchors):
    """Distinguish offset seconds on two stems from a stemless ison beside the melody."""
    pairs = _shared_half_notes(onsets, strokes, space) if split else {}
    columns = list(onsets)
    for first, second in zip(columns, columns[1:]):
        if not (0.95 * space < second - first < 1.4 * space and len(onsets.get(first, ())) == 1
                and len(onsets[second]) == 1):
            continue
        y, duration = onsets[first][0]
        low, other = onsets[second][0]
        if duration not in (1, 2) or not -0.1 < (low - y) / space < 0.6:
            continue
        up = [(a, b, c) for a, b, c in strokes if 0.3 < (a - first) / space < 0.9
              and abs(c - y) < 0.32 * space and 2 < (c - b) / space < 5]
        down = [(a, b, c) for a, b, c in strokes if 0.3 < (second - a) / space < 0.9
                and abs(b - low) < 0.32 * space and 2 < (c - b) / space < 5]
        if len(up) != 1:
            continue
        if len(down) == 1 and other in (1, 2) and (low - y > 0.4 * space or other != duration):
            # Different durations can move a lower unison to the right of a shared stem column.
            pairs[first] = [up[0], down[0]]
            # Measure each dot and flag from the head on its own stem.
            if abs(y - low) < .01 * space:
                # PDF rounding must not reverse a unison with two durations.
                onsets[second][0] = (y, other)
            anchors[first] = (first, second)
            onsets[first].extend(onsets.pop(second))
            if targets is not None:
                targets[round(second, 2), round(low, 2)] = first
        elif (not split and not down and other in (2, 4)
              and not any(0.3 < (a - second) / space < 0.9 and abs(c - low) < 0.32 * space
                          for a, _, c in strokes)):
            del onsets[second]
    return pairs


def _chant_cue(x, y, code, heads, space):
    """Check the primary rhythm under an optional note or above an additional half note."""
    if code in ('q', '[', ']'):
        # A small quarter or a pair of parentheses can show the alternative duration above the staff.
        reach = 0.55 if code == 'q' else 1.6
        return any(abs(a - x) < reach * space and 3.2 * space < b - y < 5.5 * space
                   and d == (2 if code == 'q' else 1) for a, b, d in heads)
    if code == 'H':
        # An additional half can last for one half note or two quarters in the melody.
        for j, (a, b, d) in enumerate(heads):
            if d == 2 and abs(x - a) < 0.4 * space and 3.5 * space < y - b < 4.5 * space:
                return True
            if (d == 1 and space < x - a < 1.3 * space and 0.4 * space < y - b < 0.6 * space
                    and j + 1 < len(heads) and heads[j + 1][2] == 1 and 2 * space < heads[j + 1][0] - x < 4 * space):
                return True
    return False


def _ison_positions(cues, notes, signs, space, targets):
    """Locate a signed diamond or small whole note next to its syllable."""
    for x, y in cues:
        if not any(0.8 * space < x - a < 2.9 * space and abs(y - b) < 0.12 * space for a, b in signs):
            continue
        adjacent = [a for a, b, d in notes if d in (1, 2) and (
            abs(y - b) < 0.1 * space and (0.95 * space < abs(a - x) < 1.95 * space
                                         or a == notes[0][0] and 1.95 * space <= a - x < 3.25 * space)
            or 0.8 * space < y - b < 1.2 * space and 0.3 * space < a - x < 1.4 * space
            or abs(y - b - space) < .08 * space and abs(a - x) < .1 * space)]
        if len(adjacent) == 1:
            targets[round(x, 2), round(y, 2)] = adjacent[0]


def _chant_halves(notes, strokes, space, targets, signs=()):
    """Find open ison heads below the melody or just before it on a single staff."""
    def stems(x, y):
        return [a for a, b, c in strokes if 0.25 * space < abs(x - a) < 0.95 * space
                and abs(y - (c if a > x else b)) < 0.35 * space and c - b > 1.2 * space]

    for x, y, duration in notes:
        if duration == 2 and not stems(x, y):
            # A lower note can share the column with the melody. A unison needs a separate column.
            melody = [a for a, b, value in notes if value in (1, 2) and -0.25 * space < a - x < 3 * space
                      and y >= b - 0.1 * space and (y - b > 0.7 * space or a - x > 1.3 * space)
                      and any(u > a for u in stems(a, b))]
            if not melody:
                # A stemless half can sit on either side of a unison with a quarter note.
                melody = [a for a, b, value in notes if value == 1 and abs(b - y) < 0.1 * space
                          and space < abs(a - x) <= 1.3 * space and any(u > a for u in stems(a, b))]
            if not melody:
                # An open ison can sit above the first syllable. A sign can push that syllable to the right.
                melody = [a for a, b, value in notes if value == 1 and (
                    0.8 * space < b - y < 1.2 * space and space < abs(a - x) < 1.85 * space
                    or 3 * space <= a - x < 4.4 * space and 0.4 * space < y - b < 2.1 * space
                    and any(x < u < a and abs(v - b) < .15 * space for u, v in signs))
                    and any(u > a for u in stems(a, b))]
            if len(melody) == 1:
                if targets is not None:
                    targets[round(x, 2), round(y, 2)] = melody[0]
                continue
        yield x, y, duration


def _before_chant(heads, rests, space, targets):
    """Check a single whole ison before the melody or beside its opening rest."""
    for i, (x, y, duration) in enumerate(heads):
        if duration == 4 and i:
            # A whole ison can stand on the right of the first head at a unison.
            prev, pitch, value = heads[i - 1]
            # A lower whole note can overlap the right edge of the melody head.
            below = (y - pitch > 0.8 * space and x - prev < space
                     and not any(abs(u - x) < space for u, _ in rests))
            unison = (i + 1 < len(heads) and heads[i + 1][0] - x > 6 * space
                      and abs(pitch - y) < 0.2 * space and space < x - prev < 1.9 * space)
            above = (value == 1 and 0.4 * space < pitch - y < 0.6 * space
                     and space < x - prev < 1.45 * space and i + 1 < len(heads)
                     and heads[i + 1][0] - x > 3 * space)
            if value in (1, 2) and (unison or below or above):
                if targets is not None:
                    targets[round(x, 2), round(y, 2)] = prev
                continue
        if duration == 4 and i + 1 < len(heads):
            a, b, value = heads[i + 1]
            if (value == 2 and abs(y - b) < .1 * space and 1.4 * space < a - x < 3.4 * space
                    and (not i or x - heads[i - 1][0] > 2 * space)):
                if targets is not None:
                    targets[round(x, 2), round(y, 2)] = a
                continue
        if duration == 4 and i + 1 < len(heads) and (not i or x - heads[i - 1][0] > 2.5 * space):
            a, b, value = heads[i + 1]
            # The ison can sit on either side of a quarter rest in the melody.
            near_rest = any(abs(u - x) < 4 * space and u < a - 1.5 * space for u, _ in rests)
            # When the two pitches differ, the noteheads can sit closer together.
            separation = 1.1
            if y - b > 0.8 * space:
                separation = 0.25
            elif b - y > 0.8 * space:
                separation = 1
            together = (separation * space < a - x < 2.45 * space and y >= b - 1.1 * space
                        and not any(abs(u - x) < 0.8 * space for u, _ in rests))
            # At a new entry the ison can precede an entire group of sung notes.
            entry = (not i and value == 1 and (rests or len(heads) >= 4 or abs(y - b) > 0.8 * space)
                     and 2.45 * space <= a - x < 5 * space and abs(y - b) <= 2 * space)
            # The opening rest can share a column with the ison. Verify the next two quarter notes.
            repeated = (not i and value == 1 and 8 * space <= a - x < 12 * space
                        and len(heads) >= 3 and heads[2][2] == 1 and abs(b - y) < .15 * space
                        and abs(heads[2][0] - a - (a - x)) < .6 * space
                        and any(abs(u - x) < .4 * space and d == 1 for u, d in rests))
            if value in (1, 2) and (together or entry or near_rest and a - x < 8 * space or repeated):
                if targets is not None and not near_rest:
                    targets[round(x, 2), round(y, 2)] = a
                continue
        yield x, y, duration


def _one_stem(x, group, strokes, space, split, *, top=None):
    """Check the stem of a two-note chord. A third can have two touching heads."""
    if len(group) != 2 or group[0][1] != group[1][1] or group[0][1] not in (1, 2):
        return
    upper, lower = sorted(y for y, _ in group)
    gap = (lower - upper) / space
    if gap < 0.75:
        return
    stems = []
    for a, b, c in strokes:
        if not 0.3 * space < abs(a - x) < 0.9 * space:
            continue
        tip, contact = (lower, upper) if a < x else (upper, lower)
        reach = (c - tip if a < x else tip - b) / space
        edge = b if a < x else c
        # The upper part can have a short stem when both heads sit on ledger lines.
        ledger = (top is not None and a > x and lower < top - 0.9 * space
                  and 1.25 < reach <= 2 and c - b > 2.25 * space)
        if (2 < reach < 5 or ledger) and abs(edge - contact) < 0.32 * space:
            stems.append((a, b, c))
        elif not split and gap < 1.1 and abs(edge - tip) < 0.32 * space and 2 < (c - b) / space < 5:
            stems.append((a, b, c))
    if len(stems) == 1:
        return stems[0]


def _third_stem(x, group, stems, strokes, space):
    """Check a middle stem that touches or overlaps one of the two outer stems."""
    (_, high), (y, value), (_, low) = group
    if (value not in (1, 2) or y - group[0][0] < 0.75 * space or group[2][0] - y < 0.75 * space
            or not min(s[0] for s in stems) < x < max(s[0] for s in stems)):
        return
    matches = []
    for a, b, c in strokes:
        if not 2 * space < c - b < 5 * space or abs((c if a > x else b) - y) > 0.22 * space:
            continue
        for edge, top, bottom in stems:
            if (abs(edge - a) < 0.08 * space and max(top, b) < min(bottom, c) + 0.25 * space
                    and (value == (high if edge > x else low) or (high, value, low) == (1, 2, 2)
                         or (edge < x and high in (1, 2) and (value, low) == (1, 2)))):
                matches.append((a, b, c))
    if len(matches) == 1:
        return matches[0]
    if not matches and high == value == low == 2 and abs(y - group[0][0] - space) < .05 * space:
        # A hollow upper head can interrupt the stem between two half notes.
        edge, top, tip = max(stems)
        segments = [(a, b, c) for a, b, c in strokes if abs(a - edge) < .04 * space
                    and .28 * space < c - b < .56 * space and abs(c - y) < .16 * space
                    and .45 * space < b - tip < .77 * space]
        if len(segments) == 1:
            return edge, top, segments[0][2]


def _lower_dot(group, columns, onsets, strokes, beams, symbols, space):
    """Check whether the upper voice fills a dotted half or whole note in the lower voice."""
    if len(group) != 2 or group[1][1] not in (2, 4) or group[0][1] not in (1, 2, 4):
        return False
    # Only the moving voice has attacks before the voices meet at the next chord.
    total = group[0][1]
    end = group[1][1] * 1.5
    for x, following in zip(columns, columns[1:]):
        if len(onsets[x]) != 1 or following - x < 2.5 * space:
            return False
        y, duration = onsets[x][0]
        if duration not in (1, 2) or any(x - 0.1 * space <= a < following - 0.1 * space
                                         for a, _, _ in symbols):
            return False
        stems = [(a, b, c) for a, b, c in strokes if 0.3 < abs(a - x) / space < 0.9
                 and 2 < (c - b) / space < 5 and abs((c if a > x else b) - y) < 0.32 * space]
        if len(stems) != 1 or stems[0][0] < x:
            return False
        beam = _beam_count(stems[0], strokes, beams, space)
        if beam not in (0, 1) or (beam and duration != 1):
            return False
        total += duration / 2 ** beam
        if (total == end + 1 and duration == 2 and len(columns) == 2
                and group[0][1] == group[1][1] == 2 and len(onsets[following]) == 1):
            # The last lower quarter and the upper half can finish the bar together.
            low, value = onsets[following][0]
            return (value == 1 and low > y + .75 * space
                    and not any(a >= following - .1 * space for a, _, _ in symbols)
                    and sum(.4 * space < following - a < .8 * space and abs(b - low) < .2 * space
                            and 2 * space < c - b < 4 * space and _beam_count((a, b, c), strokes, beams, space) == 0
                            for a, b, c in strokes) == 1)
        if total >= end:
            return total == end and len(onsets[following]) == 2
    return False


def _beamed_unisons(first, second, onsets, strokes, beams, space):
    """Check both beams when two voices sing the same pair of eighth notes."""
    for side in (1, -1):
        stems = []
        for x in (first, second):
            group = onsets[x]
            if group[0] != group[1] or group[0][1] != 1:
                return False
            y = group[0][0]
            matches = [s for s in strokes if .4 * space < side * (s[0] - x) < .72 * space
                       and 1.5 * space < s[2] - s[1] < 5 * space
                       and abs(s[2 if side > 0 else 1] - y) < .25 * space]
            if len(matches) != 1 or _beam_count(matches[0], strokes, beams, space) != 1:
                return False
            stems.append(matches[0])
        left, right = stems
        tip = 1 if side > 0 else 2
        if (right[0] - left[0] < .2 * space
                or not any(abs(a - left[0]) < .12 * space and abs(c - right[0]) < .12 * space
                           and all(b - 1 <= s[tip] <= d + 1 for s in stems) for a, b, c, d, _ in beams)):
            return False
    return True


def _beamed_neighbors(first, second, onsets, strokes, beams, space):
    """Confirm two close attacks from their separate stems on the same beam."""
    if len(onsets[first]) == len(onsets[second]) == 2 and beams:
        return _beamed_unisons(first, second, onsets, strokes, beams, space)
    if second - first < 0.5 * space or not beams:
        return False
    stems = []
    for x in (first, second):
        group = onsets[x]
        if len(group) != 1 or group[0][1] != 1:
            return False
        y = group[0][0]
        options = [s for s in strokes if 0.3 * space < abs(s[0] - x) < 0.9 * space
                   and 1.25 * space < s[2] - s[1] < 5 * space
                   and abs(s[2 if s[0] > x else 1] - y) < 0.32 * space]
        if len(options) != 1 or not _beam_count(options[0], strokes, beams, space):
            return False
        stems.append(options[0])
    left, right = stems
    if (left[0] > first) != (right[0] > second) or abs(right[0] - left[0] - (second - first)) > 0.18 * space:
        return False
    if second - first < .75 * space:
        # Overlapping seconds need separate stems at the two ends of a short beam.
        if (abs(onsets[first][0][0] - onsets[second][0][0]) > .65 * space
                or not any(abs(a - left[0]) < .12 * space and abs(c - right[0]) < .12 * space
                           for a, _, c, _, _ in beams)):
            return False
    end = 1 if left[0] > first else 2
    return any(a - 1 <= left[0] < right[0] <= c + 1 and 0.35 * space <= h <= 0.65 * space
               and all(b - 1 <= s[end] <= d + 1 for s in stems) for a, b, c, d, h in beams)


def _after_dotted_quarter(positions, onsets, strokes, beams, symbols, space):
    """Check a lower quarter and a late upper eighth between two chords."""
    left, right, following = positions
    if (not space < right - left < 1.4 * space or following - right < 2 * space
            or len(onsets[following]) != 2 or any(len(onsets[x]) != 1 for x in (left, right))):
        return
    high, low = sorted((left, right), key=lambda x: onsets[x][0][0])
    upper, lower = onsets[high][0], onsets[low][0]
    if upper[1] != 1 or lower[1] != 1 or lower[0] - upper[0] < 1.5 * space:
        return
    stems = []
    for (y, _), x, side in [(upper, high, 1), (lower, low, -1)]:
        matches = [s for s in strokes if .35 * space < side * (s[0] - x) < .8 * space
                   and 2 * space < s[2] - s[1] < 5 * space
                   and abs(s[2 if side > 0 else 1] - y) < .25 * space]
        if len(matches) != 1:
            return
        stems.extend(matches)
    signs = [s for s in symbols if left - .1 * space <= s[0] < following - .1 * space]
    if _lengths([upper, lower], stems, beams, strokes, signs, left, space, (high, low)) == [.5, 1]:
        return high, low


def _recited_prefix(columns, onsets, strokes, space):
    """Count a row of separated chant heads before the first stem."""
    stop = 0
    for i, x in enumerate(columns):
        if (len(onsets[x]) != 1 or onsets[x][0][1] not in (1, 2, 4, 8)
                or i and x - columns[i - 1] < 2.5 * space):
            break
        y = onsets[x][0][0]
        if any(abs(a - x) < space and c - b > space and b - .5 * space < y < c + .5 * space
               for a, b, c in strokes):
            break
        stop += 1
    # Two repeated black heads can precede a stemmed quarter on the same pitch.
    if stop == 2 and len(columns) >= 3:
        first, second, third = columns[:3]
        if (onsets[first] == onsets[second] == onsets[third] and onsets[first][0][1] == 1
                and second - first > 4 * space and abs(third - second - (second - first)) < .2 * space):
            return stop
    if stop >= 3 and any(onsets[u][0][1] == 1 for u in columns[:stop]):
        return stop
    return 0


def _three_parts(heads, strokes, beams, space):
    """Check three complete rhythms when the two lower parts have separate stems."""
    if len(heads) < 7 or not .28 < (heads[2][0] - heads[0][0]) / space < 1.3:
        return
    free = [0, 0, 0]
    attacks, positions, voices = [], {}, {}
    i = 0
    while i < len(heads):
        beat = min(free)
        due = [j for j, release in enumerate(free) if release == beat]
        group = sorted(heads[i:i + len(due)], key=lambda n: n[1])
        x = heads[i][0]
        i += len(due)
        if (len(group) != len(due) or max(a for a, _, _ in group) - x > 1.3 * space
                or (i < len(heads) and heads[i][0] - max(a for a, _, _ in group) < 1.5 * space)):
            return
        for j, (a, y, length) in zip(due, group):
            side = 1 if j == 0 else -1
            stem = [(u, b, c) for u, b, c in strokes if .42 < side * (u - a) / space < .73
                    and abs((c if j == 0 else b) - y) < .24 * space and 1 < (c - b) / space < 4.5]
            if len(stem) != 1 or length not in (1, 2):
                return
            u, b, c = stem[0]
            tip = b if j == 0 else c
            hits = [(left, top, right, bottom, h) for left, top, right, bottom, h in beams
                    if left - .1 * space <= u <= right + .1 * space and top - 1 <= tip <= bottom + 1]
            if hits:
                # Two singers can print the same beam with slightly different end points.
                if (length != 1 or len(hits) > 2 or any(max(values) - min(values) > .18 * space
                                                        for values in zip(*hits))):
                    return
                for left, top, right, bottom, h in hits:
                    if (not .38 < h / space < .62 or min(abs(u - left), abs(u - right)) > .21 * space
                            or not all(any(abs(v - edge) < .18 * space and top - 1 <= (p if j == 0 else q) <= bottom + 1
                                           for v, p, q in strokes) for edge in (left, right))):
                        return
                length = .5
            elif c - b <= 2 * space:
                return
            free[j] += length
            key = round(a, 2), round(y, 2)
            positions[key] = x
            voices[key] = 1 if j == 0 else 3 if j == 1 and 2 not in due else 2
        if 1 in due and 2 in due and free[1] != free[2]:
            # Give the separate inner line its own voice.
            a, y, _ = group[-2]
            voices[round(a, 2), round(y, 2)] = 3
        attacks.append((x, group[0][1], float(beat), len(group)))
    if free[0] == free[1] == free[2] and any(n < 3 for _, _, _, n in attacks):
        return attacks, positions, voices


def _attacks(heads, strokes, beams, blockers, space, split, rests, symbols, threes=(), targets=None, *, top=None,
             chords=None, ison_cue=False, positioned=()):
    """Track both voices. Assign marks only where the two voices start together."""
    if (split and targets is not None and chords is not None and not blockers and not rests
            and not symbols and not threes and not positioned):
        trio = _three_parts(heads, strokes, beams, space)
        if trio:
            attacks, positions, voices = trio
            targets.update(positions)
            chords.update(voices)
            yield from attacks
            return
    limit = min(blockers, default=float('inf'))
    onsets = {}
    column = None
    for x, y, duration in heads:
        if column is None or x - column > 0.25 * space:
            column = x
        onsets.setdefault(column, []).append((y, duration))
    if not onsets:
        return
    anchors = {}
    offset = _offset_heads(onsets, strokes, space, split, targets, anchors)
    crossings = set()
    if targets is not None and chords is not None:
        crossings = _split_neighbors(onsets, strokes, space, targets, chords, offset, anchors, symbols, top, split=split)
        if split:
            _offset_trios(onsets, strokes, space, targets, chords, offset, anchors, beams)
    columns = list(onsets)
    triplets = _triplet_columns(columns, strokes, beams, threes, space) if threes else set()

    # A downward flag can start to the left of a wide Opus head.
    def before_column(symbol, column):
        return symbol[0] < column - (.25 if symbol[2] < 0 else .1) * space

    if any(before_column(s, columns[0]) for s in symbols):
        return
    # A PDF can draw the same shared rest for both voices.
    onset = 0
    previous = None
    delays = Counter()
    concurrent = {}
    for x, y, duration in positioned:
        if x in concurrent or x not in onsets:
            return
        if len(onsets[x]) != 1 and not (split and _one_stem(x, onsets[x], strokes, space, True)):
            return
        concurrent[x] = duration, y
    for x, duration in sorted(set(rests)):
        if previous is not None:
            if x - previous[0] < 0.2 * space and duration == previous[1]:
                continue
            if x - previous[0] < 1.4 * space:
                return
        previous = x, duration
        if x >= columns[0] - 1.4 * space:
            # A rest can lie under the first dotted note of a chant. The stem and dot fix its time.
            if (not split and targets is not None and duration == 2 and top is not None
                    and len(columns) >= 3 and abs(columns[0] - x) < .05 * space
                    and len(onsets[columns[0]]) == 1 and columns[1] - x > 3 * space):
                y, value = onsets[columns[0]][0]
                if (value == 1 and abs(y - top - 2 * space) < .1 * space
                        and any(space < u - x < 1.5 * space and abs(v - y) < .65 * space and not flag
                                for u, v, flag in symbols)
                        and any(.4 * space < u - x < .75 * space and abs(c - y) < .3 * space
                                and 2 * space < c - b < 5 * space for u, b, c in strokes)):
                    continue
            if split and targets is not None and top is not None and duration in (0.5, 1, 2):
                # A central rest beside one outer pitch can silence the other part.
                near = [a for a in columns if abs(a - x) < .25 * space]
                # A third part can rest before a whole note that shares a pitch with a displaced half.
                if (duration == 1 and len(near) == 1 and len(onsets[near[0]]) == 2 and chords is not None
                        and all(d == 1 for _, d in onsets[near[0]])):
                    entry = next((a for a in columns if a > near[0]), None)
                    if entry in offset and any(d == 4 and abs(a - entry) < .25 * space for a, _, d in heads):
                        continue
                if len(near) == 1 and len(onsets[near[0]]) == 1:
                    if near[0] in concurrent:
                        return
                    concurrent[near[0]] = duration, top + 2 * space
                    continue
            if not any(abs(a - x) <= 2 * space for a in columns):
                following = next((a for a in columns if a > x), None)
                before = next((a for a in reversed(columns) if a < x), None)
                # Two voices can share a rest between chords. Check their end times below.
                octave_entry = (split and following is not None and rests.count((x, duration)) == 2
                                and _lower_octave(following, sorted(onsets[following]), strokes, space))
                # Two written copies of a rest can separate chords with three heads.
                trios = (split and before is not None and following is not None and duration == 1
                         and rests.count((x, duration)) == 2 and len(onsets[before]) == len(onsets[following]) == 3
                         and all(_one_stem(u, sorted(onsets[u])[:2], strokes, space, True)
                                 for u in (before, following)))
                shared = (before is not None and following is not None and duration in (0.5, 1)
                          and len(onsets[before]) == 2 and (len(onsets[following]) == 2 or octave_entry))
                during_hold = (split and targets is not None and before is not None and following is not None
                               and duration in (.5, 1) and len(onsets[before]) == 2
                               and len(onsets[following]) == 1)
                paired = (duration == .5 and following in concurrent and concurrent[following][0] == .5
                          and before is not None and len(onsets[before]) == 1)
                if (following is not None and (not split or shared or during_hold or paired or trios)
                        and not any(x < a < following for a, _, _ in symbols)):
                    delays[following] += duration
                    continue
            limit = min(limit, x - 1.4 * space)
            break
        onset += duration
    if triplets:
        onset = Fraction(onset)
    next_onsets = [onset, onset]
    recited = 0
    if targets is not None and chords is not None and not rests and not positioned and not offset:
        recited = _recited_prefix(columns, onsets, strokes, space)
    unisons = None
    shared_stems = None
    skip = None
    for i, (x, group) in enumerate(onsets.items()):
        if x == skip:
            continue
        if (i and split and targets is not None and chords is not None and next_onsets[0] == next_onsets[1] + .5
                and i + 2 < len(columns) and columns[i + 2] < limit and not triplets
                and not any(u in delays or u in concurrent or u in offset for u in columns[i:i + 2])):
            pair = _after_dotted_quarter(columns[i:i + 3], onsets, strokes, beams, symbols, space)
            if pair:
                for j, a in enumerate(pair):
                    y = onsets[a][0][0]
                    chords[round(a, 2), round(y, 2)] = j + 1
                    yield a, y, float(next_onsets[j]), 1
                next_onsets = [next_onsets[1] + 1] * 2
                skip = columns[i + 1]
                continue
        if x >= limit or (i + 1 < len(columns) and columns[i + 1] - x < 1.4 * space
                          and not _beamed_neighbors(x, columns[i + 1], onsets, strokes, beams, space)):
            return
        if x in delays:
            if split and len(group) == 1 and x not in concurrent:
                # Only the shorter part can rest and then sing before the other part releases.
                moving = int(next_onsets[1] < next_onsets[0])
                next_onsets[moving] += delays[x]
                if next_onsets[moving] >= next_onsets[1 - moving]:
                    return
            else:
                if next_onsets[0] != next_onsets[1]:
                    return
                next_onsets = [time + delays[x] for time in next_onsets]
        # A quarter with an upward stem can cross a higher sustained pitch.
        group.sort(key=lambda head: head[0], reverse=x in crossings)
        stems = [(a, b, c) for a, b, c in strokes if 0.3 < abs(a - x) / space < 0.9
                 and (1.25 < (c - b) / space < 5 or 5 <= (c - b) / space < 7
                      and _beam_count((a, b, c), strokes, beams, space) == 1)
                 and abs((group[0][0] - c) if a > x else (group[-1][0] - b)) < 0.32 * space
                 and (c - b >= 2 * space or _beam_count((a, b, c), strokes, beams, space)
                      # Two opposing stems can leave a short stem at the edge of the staff.
                      or ((len(group) == 2 or split and next_onsets[0] != next_onsets[1])
                          and top is not None and c - b >= 1.5 * space
                          and (b < top - 2 * space if a > x else c > top + 6 * space)))]
        # A short outer stem can stop near ledger lines or text. Require a long stem on the other head.
        if (split and len(group) == 2 and len(stems) == 1 and top is not None
                and all(length in (1, 2) for _, length in group)
                and group[1][0] - group[0][0] > 0.75 * space):
            side = -1 if stems[0][0] > x else 1
            contact = group[-1 if side < 0 else 0][0]
            short = [(a, b, c) for a, b, c in strokes
                     if .35 * space < (a - x) * side < .72 * space
                     and 1.25 * space < c - b <= 2 * space
                     and abs((c if side > 0 else b) - contact) < 0.2 * space
                     and (b < top - 1.8 * space if side > 0 else c > top + 5.8 * space)]
            if len(short) == 1:
                stems.extend(short)
        # Text above a ledger line can shorten the first stem of a repeated octave.
        if (split and not i and top is not None and len(stems) == 1 and stems[0][0] < x
                and len(group) == 2 and group[0][1] == group[1][1] == 1
                and group[0][0] < top - space and abs(group[1][0] - group[0][0] - 3.5 * space) < .1 * space
                and len(columns) > 1 and columns[1] - x > 3 * space and len(onsets[columns[1]]) == 2
                and all(d == 1 and abs(y - old) < .1 * space
                        for (y, d), (old, _) in zip(sorted(onsets[columns[1]]), group))):
            short = [(a, b, c) for a, b, c in strokes if .4 * space < a - x < .7 * space
                     and abs(c - group[0][0]) < .15 * space and .75 * space < c - b <= 1.25 * space]
            if len(short) == 1 and any(.4 * space < a - columns[1] < .7 * space and c - b > 2 * space
                                       and abs(c - group[0][0]) < .15 * space for a, b, c in strokes):
                stems.extend(short)
        # A small cue and the lower singer can share the same downward stem.
        if (not split and len(group) == 2 and len(stems) == 3 and group[0][1] == group[1][1]
                and abs(group[0][0] - group[1][0]) < .01 * space):
            lower, copy, upper = sorted(stems)
            if copy[0] < x < upper[0] and max(abs(a - b) for a, b in zip(lower, copy)) < .001 * space:
                stems = [lower, upper]
        # A chant can print one head for each part at the same pitch.
        if (not split and len(group) == 2 and len(stems) == 1 and group[0][1] == group[1][1]
                and abs(group[0][0] - group[1][0]) < .01 * space):
            # The two copies share a melody voice even when an ison starts below them.
            if chords is not None:
                for a, b, _ in heads:
                    if x <= a <= x + .25 * space and abs(b - group[0][0]) < .01 * space:
                        chords[round(a, 2), round(b, 2)] = 1
            group = group[:1]
        elif (not split and len(group) == 3 and group[0] == group[1] == group[2] and group[0][1] == 2
              and len(stems) == 2 and min(s[0] for s in stems) < x < max(s[0] for s in stems)):
            group = group[:2]
        elif (split and len(group) == 4 and len(stems) == 2 and group[1] == group[2] == group[3]
              and group[0][1] == group[1][1] == 1 and group[1][0] - group[0][0] >= .75 * space
              and min(s[0] for s in stems) < x < max(s[0] for s in stems)):
            # Three lower parts can share one printed quarter and one downward stem.
            group = group[:2]
        if (split and len(group) == 3 and len(stems) == 2 and min(s[0] for s in stems) < x < max(s[0] for s in stems)
                and next_onsets[0] == next_onsets[1] and i + 1 < len(columns)):
            following = columns[i + 1]
            quarters = [p for p in group if p[1] == 1]
            if (len(quarters) == 2 and len({y for y, _ in group}) == 2 and quarters[0] != quarters[1]
                    and any(d == 2 for _, d in group) and len(onsets[following]) >= 2
                    and all(d == 1 for _, d in onsets[following])
                    and not any(x < u < following for u, _, _ in symbols)):
                # Two quarters move together under a sustained copy of one of the pitches.
                group = quarters
            elif (len(quarters) == 3 and following in offset and chords is not None
                  and min(group[1][0] - group[0][0], group[2][0] - group[1][0]) >= .75 * space
                  and any(x < following < a < following + 1.4 * space and abs(y - group[1][0]) < .1 * space
                          and chords.get((round(a, 2), round(y, 2))) == 1 for a, y, _ in heads)
                  and not any(x < u < following for u, _, _ in symbols)):
                # A stemless inner pitch repeats on the next upward stem.
                chords[round(x, 2), round(group[1][0], 2)] = 1
                group = [group[0], group[2]]
        octave = _lower_octave(x, group, strokes, space)
        separate = None
        divided = None
        whole_chord = False
        held_pair = False
        bass = None
        if octave:
            stems.append(octave)
            lower_y = group[-1][0]
            group = group[:2]
        elif (split and len(group) == 3 and chords is not None and len(stems) == 1 and stems[0][0] > x
              and [d for _, d in group] == [2, 4, 4] and group[1][0] - group[0][0] > 0.75 * space
              and abs(group[2][0] - group[1][0] - 3.5 * space) < 0.15 * space):
            # One upper half note starts above an octave of sustained whole notes.
            whole_chord = True
            for j, (y, _) in enumerate(group):
                chords[round(x, 2), round(y, 2)] = 1 if j == 0 else 2
            group = group[:2]
        elif (split and len(group) == 3 and chords is not None and not stems
              and group[-1][0] - group[0][0] > 0.75 * space and all(d == 4 for _, d in group)):
            # Stems on both sides of a sustained octave can identify the middle singer.
            if (0 < i < len(columns) - 1 and abs(group[2][0] - group[1][0] - 3.5 * space) < .15 * space
                    and all(_lower_octave(u, sorted(onsets[u]), strokes, space)
                            and all(abs(y - b) < .1 * space
                                    for (y, _), (b, _) in zip(group[1:], sorted(onsets[u])[1:]))
                            for u in (columns[i - 1], columns[i + 1]))):
                chords[round(x, 2), round(group[1][0], 2)] = 2
            whole_chord = True
            group = [group[0], group[-1]]
            for voice, (y, _) in enumerate(group, 1):
                chords[round(x, 2), round(y, 2)] = voice
        elif len(group) > 2:
            # Two voices can print three heads. The longer stem touches the middle head.
            if not split or len(group) != 3 or len(stems) not in (1, 2):
                return
            if len(stems) == 2:
                divided = _third_stem(x, group, stems, strokes, space)
                if not divided:
                    return
                upper = divided[0] > x
                # A trio can print two sustained half notes with opposite stem directions.
                held_pair = upper and [d for _, d in group] == [1, 2, 2]
                if not upper and group[1][1] == 1 and group[2][1] == 2:
                    # The lowest singer holds a half note under two moving parts.
                    if i or len(columns) < 3 or any(_beam_count(s, strokes, beams, space) != 0
                                                    for s in [*stems, divided]):
                        return
                    bass = group[2][0]
                    stems = [max(stems), divided]
                elif held_pair:
                    if _beam_count(divided, strokes, beams, space) != 0:
                        return
                    upper = False
                else:
                    separate = divided
            else:
                upper = stems[0][0] < x
                pair = group[:2] if upper else group[1:]
                divided = _one_stem(x, pair, strokes, space, True, top=top)
                if not divided or (divided[0] > x) != upper:
                    return
                stems.append(divided)
            if chords is not None:
                for j, (y, _) in enumerate(group):
                    # Leave the voice of a shared pitch open.
                    if sum(abs(other - y) < 0.25 * space for other, _ in group) == 1:
                        # PDF text runs can put the heads a fraction of a point apart.
                        head_x = next((a for a, b, _ in heads if b == y and x <= a <= x + 0.25 * space), x)
                        chords[round(head_x, 2), round(y, 2)] = 1 if j == 0 or j == 1 and upper else 2
            middle_y = group[1][0]
            group = group[:2] if bass is not None else [group[0], group[2]]
        held_below_rest = (top is not None and x in concurrent and concurrent[x][0] == 2
                           and concurrent[x][1] < top
                           and not i and not stems and len(group) == 1 and group[0][1] == 4
                           and len(columns) == 3 and columns[1] - x > 5 * space
                           and all(len(onsets[u]) == 1 and onsets[u][0][1] == 1 for u in columns[1:]))
        if held_below_rest:
            next_onsets[0] += 2
        elif x in concurrent:
            if group[0][1] not in (1, 2) or x in offset or next_onsets[0] != next_onsets[1]:
                return
            # A rest can share a beat with a chord on one stem.
            if len(group) == 2:
                stem = _one_stem(x, group, strokes, space, split)
                if not stem or stems:
                    return
            elif len(stems) == 1:
                stem = stems[0]
            else:
                return
            above = stem[0] > x
            duration, rest_y = concurrent[x]
            distance = rest_y - group[-1][0] if above else group[0][0] - rest_y
            if distance < 1.25 * space:
                # Two downward stems can start one space below a half rest.
                if (above or duration != 2 or len(group) != 1 or group[0][1] != 1
                        or distance < .9 * space or not split or i + 1 >= len(columns)):
                    return
                u = columns[i + 1]
                if (u - x < 3 * space or len(onsets[u]) != 1 or onsets[u][0][1] != 1
                        or not any(.4 * space < u - a < .75 * space and abs(b - onsets[u][0][0]) < .25 * space
                                   and 2 * space < c - b < 5 * space for a, b, c in strokes)):
                    return
            next_onsets[1 if above else 0] += duration
        together = next_onsets[0] == next_onsets[1]
        common = False
        if i < recited:
            if stems or not together:
                return
            stems = [None]
        elif held_below_rest:
            voice = 1
            stems = [None]
        elif x in offset:
            if not together:
                # After a dotted quarter, two close notes can start separately and end together.
                if (next_onsets[1] - next_onsets[0] != .5 or x not in anchors or targets is None
                        or not split or triplets or len(group) != 2 or anchors[x][0] != x
                        or anchors[x][1] - x < 1.8 * space or not all(offset[x])):
                    return
                end = columns[i + 1] if i + 1 < len(columns) else float('inf')
                marks = [s for s in symbols if not before_column(s, x) and before_column(s, end)]
                if _lengths(group, offset[x], beams, strokes, marks, x, space, anchors[x]) != [1, .5]:
                    return
                for v, ((pitch, _), a) in enumerate(zip(group, anchors[x])):
                    if v:
                        targets[round(a, 2), round(pitch, 2)] = a
                    yield a, pitch, float(next_onsets[v]), 1
                next_onsets = [next_onsets[0] + 1] * 2
                continue
            stems = offset[x]
        elif len(group) == 1 and group[0][1] == 8:
            if split or stems or not together:
                return
            stems = [None]
        elif len(group) == 2 and group[0][1] == group[1][1] == 8:
            if not together or stems:
                return
            stems = [None, None]
            if chords is not None:
                for voice, (y, _) in enumerate(group, 1):
                    chords[round(x, 2), round(y, 2)] = voice
        elif (len(group) == 2 and group[0][1] == group[1][1] != 4 and len(stems) < 2
              and group[1][0] - group[0][0] > 0.75 * space):
            if shared_stems is None:
                shared_stems = {u: stem for u, chord in onsets.items()
                                if (stem := _one_stem(u, chord, strokes, space, split))}
            if x not in shared_stems or not split and len(shared_stems) < 2:
                return
            # A displaced half note can overlap a chord in the lower voice.
            if i and x - columns[i - 1] < 2 * space and len(onsets[columns[i - 1]]) == 1:
                return
            voice = 0
            if not together:
                # One voice can play a chord while the other holds a note.
                voice = int(next_onsets[1] < next_onsets[0])
                if not split or targets is None or chords is None or (shared_stems[x][0] < x) != voice:
                    return
                for a, b, c in stems:
                    edge, low, high = shared_stems[x]
                    if (a, b, c) == shared_stems[x]:
                        continue
                    # A moving pair can have one printed stem per head.
                    if (len(stems) != 1 or abs(edge - a) > 0.08 * space or min(c, high) <= max(b, low)
                            or abs((c - b) - (high - low)) > 0.12 * space
                            or _beam_count((a, b, c), strokes, beams, space) != 0):
                        return
            common = True
            stems = [shared_stems[x]] * 2
            if chords is not None:
                for y, _ in group:
                    chords[round(x, 2), round(y, 2)] = 1 + voice
        elif len(group) == 2:
            if not together or len(stems) != sum(d != 4 for _, d in group):
                return
            # The upper note has a stem on the right. The lower note has a stem on the left.
            stems = [next((s for s in stems if (s[0] < x) == voice), None) for voice in (0, 1)]
            if any((d == 4) != (stem is None) for (_, d), stem in zip(group, stems)):
                return
        elif (group[0][1] == 4 and not together and abs(next_onsets[1] - next_onsets[0]) == 4):
            # A whole note can fill the last four beats of a dotted whole in the other voice.
            if (not split or stems or targets is None or not i or i + 1 >= len(columns)
                    or columns[i + 1] - x < 5 * space or len(onsets[columns[i + 1]]) < 2
                    or any(x < a < columns[i + 1] for a, _, _ in symbols)):
                return
            voice = int(next_onsets[1] < next_onsets[0])
            prior = onsets[columns[i - 1]]
            if (len(prior) != 2 or prior[voice][1] != 2 or prior[1 - voice][1] != 4
                    or (group[0][0] - prior[1 - voice][0]) * (2 * voice - 1) < .75 * space):
                return
            stems = [None]
        elif group[0][1] == 4 and not together:
            # A moving whole note and the next half note can end together at a chord.
            if (not split or stems or targets is None or i + 2 >= len(columns)
                    or abs(next_onsets[1] - next_onsets[0]) != 2):
                return
            half, chord = columns[i + 1:i + 3]
            if (half - x < 3 * space or chord - half < 3 * space or len(onsets[half]) != 1
                    or len(onsets[chord]) != 2 or any(x < a < chord for a, _, _ in symbols)):
                return
            voice = int(next_onsets[1] < next_onsets[0])
            y, length = onsets[half][0]
            if length != 2 or (y - group[0][0]) * (1 - 2 * voice) < 0.75 * space:
                return
            contacts = [a for a, b, c in strokes if 0.3 < abs(a - half) / space < 0.9
                        and 2 < (c - b) / space < 5 and abs((c if a > half else b) - y) < 0.32 * space]
            if len(contacts) != 1 or (contacts[0] > half) != voice:
                return
            stems = [None]
        elif group[0][1] == 4:
            if stems:
                return
            # A choir can hold one whole note before both voices enter on separate pitches.
            sole = len(columns) == 1 and targets is not None and chords is not None and not rests and not blockers
            if split and not sole and (i or targets is None or chords is None or rests or blockers
                                       or len(columns) < 3 or any(len(onsets[a]) != 2 for a in columns[1:3])):
                return
            if len(columns) > 1:
                if i + 1 == len(columns):
                    # The final note can be a whole after a long, distinct syllable.
                    if targets is None or x - columns[i - 1] < 4.5 * space or rests or blockers:
                        return
                elif columns[i + 1] - x < 7 * space:
                    # A written whole can precede two unison attacks in both parts.
                    if (not ison_cue or i or len(columns) < 3 or columns[1] - x < 6 * space
                            or not all(len(onsets[a]) == 2 and onsets[a][0] == onsets[a][1]
                                       for a in columns[1:3])):
                        return
            stems = [None]
        elif (len(stems) == 2 and together and not split
              and min(a for a, _, _ in stems) < x < max(a for a, _, _ in stems)):
            # Repeated unisons can confirm the stems even when one head has an offset.
            if unisons is None:
                unisons = sum(len(chord) == 1 and all(
                    any(0.3 < side * (a - u) / space < 0.9 and 2 < (c - b) / space < 5
                        and abs((c if side > 0 else b) - chord[0][0]) < 0.32 * space for a, b, c in strokes)
                    for side in (1, -1)) for u, chord in onsets.items())
            if unisons < 2:
                if not ison_cue:
                    return
                # Require long stems on opposite edges of the same head.
                y = group[0][0]
                left, right = sorted(stems)
                if (not 0.44 * space < x - left[0] < 0.7 * space
                        or abs(left[0] + right[0] - 2 * x) > 0.08 * space
                        or max(abs(left[1] - y), abs(right[2] - y)) > 0.2 * space
                        or min(left[2] - y, y - right[1]) < 2.25 * space):
                    return
            group = group * 2
            stems.sort(reverse=True)
        elif len(stems) != 1:
            return
        elif not together:
            # Only the voice whose note ends first can move during the held note.
            voice = int(next_onsets[1] < next_onsets[0])
            if (stems[0][0] < x) != voice:
                return
        elif (split and i == 1 and len(columns) == 2 and shared_stems and columns[0] in shared_stems
              and targets is not None and not blockers and not rests and not symbols
              and x - columns[0] > 3 * space and group[0][1] == onsets[columns[0]][0][1] == 2
              and shared_stems[columns[0]][0] < columns[0] and stems[0][0] < x
              and _beam_count(stems[0], strokes, beams, space) == 0):
            # A single half note can follow a chord of two half notes on the same staff.
            common = True
        elif split and stems[0][0] < x:
            # A pitch target can identify a single melody before the first chord on a choir staff.
            # Require separate attack columns. Two voices can displace one of their noteheads.
            if (targets is None or blockers or rests or top is None or len(columns) < 2
                    or group[0][0] > top + 2.1 * space
                    or any(len(onsets[a]) != 1 for a in columns[:i])
                    or any(b - a < 2.5 * space for a, b in zip(columns[:i + 1], columns[1:]))):
                return
        if together:
            yield x, group[0][0], float(next_onsets[0]), len(group)
        elif targets is not None:
            # The other voice still holds a note. Its release fixes the direction of the moving stem.
            if voice:
                targets[round(x, 2), round(group[0][0], 2)] = x
            yield x, group[0][0], float(next_onsets[voice]), len(group)
        if i + 1 == len(columns):
            return
        signs = [s for s in symbols if not before_column(s, x) and before_column(s, columns[i + 1])]
        if whole_chord and signs:
            return
        if separate:
            # The engraver can print a flag for each singer on overlapping stems.
            flags = [s for s in signs if s[2] and (s[2] > 0) == upper]
            if len(flags) == 2 and flags[0][2] == flags[1][2] in (1, -1):
                edge, start, stop = separate
                if _beam_count(separate, strokes, beams, space):
                    return
                middle_flag = [s for s in flags if abs(s[0] - edge - 0.6 * space) < 0.25 * space
                               and abs(s[1] - (start if upper else stop) - s[2] * space) < 0.25 * space]
                if len(middle_flag) != 1:
                    return
                signs.remove(middle_flag[0])
        if bass is not None:
            if signs and (len(signs) != 1 or signs[0][2] or abs(signs[0][1] - bass) >= .3 * space
                          or not 1 < (signs[0][0] - x) / space < 1.5):
                return
            signs = []
        if divided:
            dots = sorted((s for s in signs if not s[2]), key=lambda s: s[1])
            if (upper and len(dots) == 2 and abs(dots[0][1] - group[0][0]) < .55 * space
                    and abs(dots[1][1] - middle_y) < .55 * space and abs(dots[0][0] - dots[1][0]) < .12 * space
                    and group[1][0] - dots[1][1] > .8 * space):
                # The upper two singers share a dotted rhythm. The bass moves separately.
                signs.remove(dots[1])
            elif held_pair and len(dots) == 2:
                if (abs(dots[0][1] - middle_y) > 0.4 * space or abs(dots[1][1] - group[-1][0]) > 0.4 * space
                        or abs(dots[0][0] - dots[1][0]) > 0.25 * space):
                    return
                signs.remove(dots[0])
            elif held_pair and len(dots) == 1 and abs(dots[0][1] - group[0][0]) > 0.7 * space:
                return
            elif len(dots) == 3:
                if (abs(dots[1][1] - middle_y) > 0.7 * space
                        or abs(dots[1][0] - dots[0 if upper else 2][0]) > 0.25 * space):
                    return
                signs.remove(dots[1])
            elif any(abs(dot[1] - middle_y) < 0.7 * space for dot in dots):
                return
        if octave:
            # A dot on each lower pitch changes the duration of that voice only once.
            duplicate = [s for s in signs if not s[2] and abs(s[1] - lower_y) < 0.7 * space]
            if duplicate:
                if len(duplicate) != 1 or not any(not flag and abs(a - duplicate[0][0]) < 0.25 * space
                                                  and abs(y - group[1][0]) < 0.7 * space for a, y, flag in signs):
                    return
                signs.remove(duplicate[0])
        lengths = _lengths(group, stems, beams, strokes, signs, x, space, anchors.get(x))
        if (not lengths and together and not common and x not in offset and not triplets
                and not rests and not blockers and len(signs) == 1 and not signs[0][2]
                and _lower_dot(group, columns[i + 1:i + 4], onsets, strokes, beams, symbols, space)):
            lengths = _lengths(group, stems, beams, strokes, signs, x, space, lower_dot=True)
        if not lengths:
            return
        if common:
            if len(signs) == 1 and signs[0][2]:
                lengths = [min(lengths)] * 2
            if lengths[0] != lengths[1]:
                return
        if x in triplets:
            if any(length != 0.5 for length in lengths):
                return
            lengths = [Fraction(1, 3)] * len(lengths)
        elif triplets:
            lengths = [Fraction(length) for length in lengths]
        if together:
            next_onsets[0] += lengths[0]
            # On a chant staff the open pitch below the melody can sustain across barlines.
            if not split and len(group) == 2 and group[1][1] == 4 and group[0][1] != 4:
                next_onsets[1] = next_onsets[0]
            else:
                next_onsets[1] += lengths[-1]
        else:
            next_onsets[voice] += lengths[0]


def _grace_symbols(spans, top, space, vertical):
    """Verify a small notehead, its stem, and the flag on that stem."""
    heads, flags, found = [], [], set()
    encore = {}
    for s in spans:
        size = s['size']
        if s['font'] not in _READABLE or not 1.7 * space < size < 3.15 * space:
            continue
        for code, _, (x, y), box in s['chars']:
            if not top - 5 * space < y < top + 9 * space:
                continue
            if s['font'] == 'Anastasia' and chr(code) in ('œ', 'j', '¯'):
                # Encore puts the flag and the slash at the origin of the small head.
                width = {'œ': .300, 'j': .544, '¯': .546}[chr(code)]
                if abs((box[2] - x) / size - width) < .002:
                    key = next((k for k in encore if abs(x - k[0]) < .01 * size and abs(y - k[1]) < .01 * size
                                and abs(size - k[2]) < .01 * size), (x, y, size))
                    encore.setdefault(key, []).append(((x + box[2]) / 2, y, code))
                continue
            if _NOTES.get(chr(code)) == 1:
                heads.append(((x + box[2]) / 2, y, size, code))
            elif (chr(code) in _FLAGS or 0xe240 <= code <= 0xe245
                  or (s['font'] in ('Petrucci', 'Maestro') and chr(code) == 'r'
                      and abs((box[2] - x) / size - (.331 if s['font'] == 'Petrucci' else .296)) < .002)):
                if 0xe240 <= code <= 0xe245:
                    up = code % 2 == 0
                else:
                    up = chr(code) == 'r' or _FLAGS[chr(code)] > 0
                on_head = s['font'] in ('Vivo', 'Sonata') and abs(x - box[2]) < 0.01
                flags.append(((x + box[2]) / 2, y, size, code, up, on_head))
    for (x, y, size), parts in encore.items():
        if (len(parts) == 3 and {chr(c) for _, _, c in parts} == {'œ', 'j', '¯'}
                and any(abs(a - x - .30 * size) < .03 * size and abs(end - y) < .04 * size
                        and .65 * size < end - start < size for a, start, end in vertical)):
            found.update(parts)
    for x, y, size, code in heads:
        for a, b, height, flag, up, on_head in flags:
            # Vivo and Sonata can print the flag at the left edge of a small notehead.
            shift = -0.15 if on_head else (0.3 if up else 0)
            if abs(height - size) > 0.1 or abs(a - x - shift * size) > 0.08 * size:
                continue
            for edge, start, end in vertical:
                if (abs(edge - x - (0.15 if up else -0.15) * size) > 0.05 * size
                        or abs((end if up else start) - y) > 0.09 * size
                        or not 0.60 * size < end - start < 1.1 * size):
                    continue
                tip = start if up else end
                if on_head:
                    tip = y
                elif chr(flag) in _FLAGS or chr(flag) == 'r':
                    tip += (0.25 if up else -0.25) * size
                if abs(tip - b) < 0.1 * size:
                    found.update(((x, y, code), (a, b, flag)))
    return found


def _confirm_earlier_staves(spans, earlier, previous, left, right):
    """Check previous clefs against the lines before accepting an unusual staff count."""
    if not earlier:
        return False
    seen = set()
    for y in previous:
        owners = [i for i, (top, _, _, space, *_) in enumerate(earlier)
                  if any(abs(y - top - line * space) < 0.3 * space for line in (1, 3))]
        if len(owners) != 1:
            return False
        seen.add(owners[0])
    if len(seen) == len(earlier):
        # A clef change can put two clefs on the same staff.
        return True
    if set(range(len(earlier))) - seen != {0}:
        return False
    # An indented continuation can start a page without a clef. Require notes on its five lines.
    top, start, end, space, *_ = earlier[0]
    if start <= left + 6 * space or abs(end - right) > space:
        return False
    notes = {round(x, 1) for s in spans if s['font'] in _READABLE and 3.2 <= s['size'] / space <= 4.15
             for code, _, (x, y), _ in s['chars'] if chr(code) in _NOTES and start < x < end
             and top - space < y < top + 6 * space}
    return len(notes) >= 2


def _melody_with_breves(notes, held, rests, signs, strokes, beams, space):
    """Check one moving voice against a sequence of double whole notes on the same staff."""
    if not held or len(notes) < 3 or len(rests) > 1:
        return
    # Each new sustained pitch must start with a note or a quarter rest in the moving part.
    held.sort()
    voice = None
    onset = 0
    if rests:
        x, y = rests[0]
        if abs(x - held[0][0]) > space or notes[0][0] - x < 2 * space:
            return
        voice = 2 if y > held[0][1] else 1
        onset = 1
    if any(x < notes[0][0] - .1 * space for x, _, _ in signs):
        return
    events = []
    for i, (x, y, value) in enumerate(notes):
        index = int(onset // 8)
        if index >= len(held):
            return
        a, b = held[index]
        if onset % 8 == 0 and abs(x - a) > space:
            return
        if voice is None:
            voice = 2 if y > b else 1
        # The moving voice can end in unison with the sustained pitch.
        gap = y - b if voice == 2 else b - y
        if gap < .4 * space and (i + 1 < len(notes) or abs(gap) > .1 * space):
            return
        following = notes[i + 1][0] if i + 1 < len(notes) else float('inf')
        if following - x < 1.4 * space:
            return
        stems = [(u, v, w) for u, v, w in strokes if .3 < abs(u - x) / space < .9
                 and 1.5 < (w - v) / space < 5 and abs((v if u < x else w) - y) < .32 * space]
        if value == 4 and not stems and i + 1 == len(notes):
            stems = [None]
        elif value not in (1, 2) or len(stems) != 1 or (stems[0][0] < x) != (voice == 2):
            return
        symbols = [s for s in signs if x - .1 * space <= s[0] < following - .1 * space]
        lengths = _lengths([(y, value)], stems, beams, strokes, symbols, x, space)
        if not lengths or onset + lengths[0] > 8 * (index + 1):
            return
        events.append((x, y, onset, voice))
        onset += lengths[0]
    if onset == 8 * len(held):
        return events


def _shared_quarter(notes, x, y, strokes, space):
    """Match a small quarter to a full quarter with the opposite stem on a chant staff."""
    matches = [(j, a) for j, (a, b, d) in enumerate(notes)
               if 0.25 * space <= a - x < 0.45 * space and abs(b - y) < .06 * space and d == 1]
    if len(matches) != 1:
        return False
    j, full = matches[0]
    if (not any(0.3 * space < x - u < 0.52 * space and abs(t - y) < .15 * space
                and 2 * space < end - t < 4 * space for u, t, end in strokes)
            or not any(0.5 * space < u - full < 0.7 * space and abs(end - y) < .15 * space
                       and 2 * space < end - t < 4 * space for u, t, end in strokes)):
        return False
    # Keep one head for each stem. The reader checks the shared accidental only once.
    center = (x + full) / 2
    notes[j:j + 1] = [(center, y, 1), (center, y, 1)]
    return True


def _cue_duet(notes, cues, strokes, beams, symbols, space):
    """Read the two sizes of notes when the smaller part doubles each rhythm."""
    if len(notes) < 2 or len(cues) != len(notes) or any(flag for _, _, flag in symbols):
        return
    events, onset = [], 0
    for j, ((x, y, value), (a, b, other)) in enumerate(zip(notes, sorted(cues))):
        end = notes[j + 1][0] - 0.5 * space if j + 1 < len(notes) else float('inf')
        if (abs(a - x) > 0.35 * space or value != other or end - x < 1.8 * space
                or value not in (1, 2)):
            return
        pair = sorted(((x, y), (a, b)), key=lambda p: p[1])
        stems = []
        for voice, (u, v) in enumerate(pair, 1):
            matches = [(s, top, bottom) for s, top, bottom in strokes
                       if 0.28 * space < (s - u if voice == 1 else u - s) < 0.78 * space
                       and 1.3 * space < bottom - top < 4.5 * space
                       and abs((bottom if voice == 1 else top) - v) < 0.25 * space]
            if len(matches) != 1:
                break
            stems.extend(matches)
        if len(stems) == 2 and not any(_beam_count(s, strokes, beams, space) != 0 for s in stems):
            voices = [1, 2]
        elif (not stems and abs(abs(b - y) - 3.5 * space) < 0.1 * space
              and len([s for s, top, bottom in strokes if 0.15 * space < x - s < 0.75 * space
                       and abs(top - min(b, y)) < 0.25 * space and bottom - max(b, y) > 2 * space]) == 1):
            # The octave on a common stem belongs to one voice.
            voices = [1, 1]
        else:
            return
        dots = sorted((v, u) for u, v, _ in symbols if x - .5 * space <= u < end)
        if dots and (len(dots) != 2 or any(
                abs(v - r) > .7 * space or not .65 * space < u - p < 1.6 * space
                for (p, r), (v, u) in zip(pair, dots))):
            return
        events.append((x, onset, list(zip(pair, voices))))
        onset += value * (1.5 if dots else 1)
    return events


def _moving_cues(notes, cues, strokes, beams, space, top, targets, chords):
    """Check a small upper part against a held half or whole note."""
    if len(cues) < 2 or sum(d for _, _, d in cues) not in (2, 4):
        return
    for x, y, value in cues:
        stems = [s for s in strokes if .28 < (s[0] - x) / space < .5 and abs(s[2] - y) < .22 * space
                 and 1.5 < (s[2] - s[1]) / space < 2.5]
        if value not in (1, 2) or len(stems) != 1 or _beam_count(stems[0], strokes, beams, space) != 0:
            return
    duration = sum(d for _, _, d in cues)
    held = [(x, y) for x, y, d in notes if d == duration and abs(x - cues[0][0]) < 1.3 * space]
    if not held or any(b - a < 2 * space for (a, _, _), (b, _, _) in zip(cues, cues[1:])):
        return
    local, voices = {}, {}
    events = list(_attacks(notes, strokes, beams, [], space, True, [], [], targets=local, chords=voices, top=top))
    first = [q for a, _, q, n in events if n == 2 and any(abs(a - x) < .25 * space for x, _ in held)]
    if len(first) != 1:
        return
    onset = first[0]
    extra = []
    for j, (x, y, length) in enumerate(cues):
        aligned = [a for a, _, q, _ in events if q == onset]
        if aligned:
            if len(aligned) != 1 or abs(x - aligned[0]) > (1.4 if not j else .35) * space:
                return
            target = aligned[0]
        elif (len(cues) == 2 and duration == 2 and j == 1 and events[-1][2] == first[0]
              and x - events[-1][0] > 3 * space):
            target = x
            extra.append((x, y, onset, 1))
        else:
            return
        key = round(x, 2), round(y, 2)
        local[key], voices[key] = target, 3
        onset += length
    targets.update(local)
    chords.update(voices)
    return events + extra


def _upper_cue(note, full, strokes, space, chords):
    """Check a small upper part above two full-size notes with the same rhythm."""
    x, y, length = note
    pair = sorted((v, u, d) for u, v, d in full if abs(u - x) < 0.24 * space)
    if len(pair) != 2 or any(d != length for _, _, d in pair):
        return False
    (upper, a, _), (lower, b, _) = pair
    if (abs(a - b) > 0.1 * space or lower - upper < 0.4 * space
            or not 0.75 * space < upper - y < 4 * space):
        return False
    # The cue can have its own stem or share the upper stem.
    high = [(u, v, w) for u, v, w in strokes if 0.3 * space < u - a < 0.85 * space
            and abs(w - upper) < 0.3 * space and 2 * space < w - v < 5 * space]
    low = [u for u, v, w in strokes if 0.3 * space < b - u < 0.85 * space
           and abs(v - lower) < 0.3 * space and 2 * space < w - v < 5 * space]
    if len(high) != 1 or len(low) != 1:
        return False
    if not any(0.25 * space < u - x < 0.6 * space and v < y - space
               and (abs(w - y) < 0.25 * space or ((u, v, w) == high[0] and y < w))
               for u, v, w in strokes):
        return False
    chords[round(x, 2), round(y, 2)] = 1
    chords[round(a, 2), round(upper, 2)] = 1
    chords[round(b, 2), round(lower, 2)] = 2
    return True


def _solo_with_rest(notes, strokes, x, y, start, end, space, *, lower=False):
    """Check that every head and stem belongs to the same part beside a whole rest."""
    if not 0.32 < (x - start) / (end - start) < 0.68 or len(notes) < 2:
        return False
    previous = None
    for u, v, duration in notes:
        if (duration not in (1, 2) or (v < y + .42 * space if lower else v > y - space)
                or previous is not None and u - previous < 1.5 * space):
            return False
        stems = [a for a, b, c in strokes if 0.3 * space < abs(a - u) < 0.9 * space
                 and 2 * space < c - b < 5 * space and abs((c if a > u else b) - v) < 0.32 * space]
        if len(stems) != 1 or (stems[0] < u) != lower:
            return False
        previous = u
    return True


def _closing_graces(spans, x, y, end, space, strokes, limits):
    """Check the stems and fermatas on two small notes after a final half note."""
    if len(limits) != 2 or not x + 2 * space < min(limits) < max(limits) < end:
        return []
    heads, holds = [], []
    for span in spans:
        if span['font'] != 'NWC2STDA':
            continue
        for code, _, (u, v), box in span['chars']:
            a = (u + box[2]) / 2
            if not x < a < end or not y - 6 * space < v < y + 3 * space:
                continue
            if code == ord('œ') and 2.5 < span['size'] / space < 2.8:
                heads.append((a, v))
            elif code == ord('y') and 3.8 < span['size'] / space < 4.2:
                holds.append((a, v))
    if len(heads) != 2 or sorted(a for a, _ in heads) != sorted(limits):
        return []
    for a, b in heads:
        if not any(abs(u - a) < .35 * space and v < b - 2 * space for u, v in holds):
            return []
        if not any(.25 < (u - a) / space < .45 and abs(w - b) < .1 * space
                   and 2 < (w - v) / space < 2.6 for u, v, w in strokes):
            return []
    return sorted(heads)


def _opening_delay(notes, attacks, rest, space):
    """Confirm the opening silence from three aligned chords on the lower staff."""
    columns = sorted({x for x, _, _ in notes})
    if len(columns) < 3 or any(sum(a == x and d == 1 for a, _, d in notes) != 2 for x in columns[:3]):
        return
    lower = [(a, q) for a, _, bar, q, _, _ in attacks if not bar]
    if not any(not q and a < rest for a, q in lower):
        return
    offsets = []
    for j, x in enumerate(columns[:3]):
        times = [q for a, q in lower if abs(a - x) < .25 * space]
        if len(times) != 1:
            return
        offsets.append(times[0] - j)
    if len(set(offsets)) == 1 and offsets[0] > 4:
        return offsets[0]


def _events(spans: list[dict], geometry, staff, short=(), grace_targets=None, lower_targets=None, ison_targets=None,
            chord_targets=None, *, band=None, earlier=(), below=None):
    """Verify each attack from the last printed barline up to the first ambiguous duration."""
    top, left, right, space, vertical, beams = geometry
    bottom = top + 4 * space
    low, high = band or (top - 4 * space, bottom + 4 * space)
    clefs, heads, blockers, dots = [], [], [], []
    courtesy = set()
    rests, symbols, digits, threes = [], [], [], []
    cue = False
    previous, printed, cues, breves, slashes = set(), set(), [], [], []
    full_breves, small_heads, accidentals, diamonds = [], [], [], []
    cue_wholes, large_wholes = [], []
    alternatives = []
    frames, arrows, extra_flags = [], [], []
    upper_rests, outer_rests, whole_rests = [], [], []
    eighth_rests, side_rests = [], []
    graces = _grace_symbols(spans, top, space, vertical)
    tempo = None
    # A printer can change all notehead sizes without changing the clef or staff.
    sizes = [s['size'] / space for s in spans if s['font'] in _READABLE
             and 3.2 <= s['size'] / space <= 4.8
             and any(low < y < high and chr(code) in _NOTES for code, _, (_, y), _ in s['chars'])]
    # Prefer the regular notes when a staff also has enlarged heads.
    normal = max((size for size in sizes if size <= 4.15), default=max(sizes, default=4))
    for span in spans:
        font, size = span['font'], span['size']
        if font not in _FONTS:
            if 1.1 < size / space < 2.1:
                threes.extend(((x + box[2]) / 2, y) for code, _, (x, y), box in span['chars']
                              if code == ord('3') and top - 6 * space < y < bottom + 6 * space)
            continue
        for code, gid, (x, y), box in span['chars']:
            if graces and ((x + box[2]) / 2, y, code) in graces:
                continue
            if font == 'Anastasia' and code == ord('='):
                if y < top:
                    printed.add(round(y, 1))
                continue
            # SMuFL flags start at the stem tip. Legacy fonts offset the flag by one staff space.
            if code in (0xe240, 0xe241) and font in _READABLE:
                sign = 1 if code == 0xe240 else -1
                # A downward flag high above the staff belongs to the line above.
                if ((sign > 0 and top - 6 * space < y < high - space)
                        or (sign < 0 and low + space < y < bottom + 6 * space)):
                    symbols.append(((x + box[2]) / 2, y + sign * space, sign))
                continue
            if (font == 'Petrucci' and code == ord('˚') and abs(size / space - 4) < .15
                    and abs((box[2] - x) / size - .331) < .002 and top - 6 * space < y < bottom + 3 * space):
                extra_flags.append(((x + box[2]) / 2, y))
                continue
            if font == 'Maestro' and chr(code) in ('r', 'R') and abs(size / space - 4) < 0.15:
                # A sixteenth flag can extend outside the pitch band. Check the stem tip and the note end.
                up = chr(code) == 'r'
                advance = (box[2] - x) / size
                if (abs(advance - (0.296 if up else 0.328)) < 0.002
                        and any(abs(a - x) < 0.15 * space and low < (c if up else b) < high
                                and abs((b if up else c) - y + (0.8 if up else -0.8) * space) < 0.15 * space
                                for a, b, c in vertical)):
                    symbols.append(((x + box[2]) / 2, y, 2 if up else -2))
                    continue
            # An eighth flag can extend past either edge of the pitch band.
            if (font in ('Maestro', 'Petrucci', 'EngraverFontSet')
                    and (abs(size / space - 4) < .15
                         or font == 'Petrucci' and 3.5 < normal < 3.85 and abs(size / space - normal) < .1)
                    and ((code in (ord('J'), 0xf04a) and y >= high)
                         or (code in (ord('j'), 0xf06a) and y <= low))
                    and abs((box[2] - x) / size -
                            (.330 if font != 'EngraverFontSet' else .272 if code == ord('j') else .355)) < .002):
                up = code in (ord('j'), 0xf06a)
                if any(abs(a - x) < .15 * space and low < (c if up else b) < high
                       and abs((b - y + space) if up else (c - y - space)) < .15 * space for a, b, c in vertical):
                    symbols.append(((x + box[2]) / 2, y, 1 if up else -1))
                    continue
            if y >= high:
                continue
            center = (x + box[2]) / 2
            width = (box[2] - x) / size
            kind = _glyph(font, code, width)
            if kind in ('treble', 'bass') and y < top - space:
                previous.add(round(y, 1))
                continue
            if not left <= center <= right or y <= low:
                continue
            ch = chr(code)
            if font in ('Maestro', 'Petrucci') and y < top and ch in 'Úº¡™£¢∞§¶•ª':
                # Ignore only the glyphs of a confirmed metronome equation above the staff.
                if tempo is None:
                    tempo = tempo_marks(spans)
                if any(abs(t['y'] + .24 * size - y) < .05 * size and abs(t['x'] - center) < .65 * size
                       and abs(t['size'] - size) < .05 for t in tempo):
                    continue
            if ((font in ('Maestro', 'Petrucci') and ch in ('Œ', 'Ó', '‰')
                 or font == 'FinaleMaestro' and code == 0xe4e5 and abs(width - .253) < .002)
                    and abs(size / space - 4) < .12 and .85 < abs(y - top - 2 * space) / space < 3.6):
                side_rests.append((center, y, _RESTS[ch]))
            line = 4 if font in ('Sonata', 'Vivo', 'NWC2STDA') else (3 if kind == 'treble' else 1)
            if kind in ('treble', 'bass') and abs(y - top - line * space) < 0.25 * space:
                # NoteWorthy and LilyPond can print a clef for each voice on the same staff.
                if font not in ('NWC2STDA', 'Emmentaler') or not any(abs(center - a) < 0.08 * space for a in clefs):
                    clefs.append(center)
                    if center >= right - 4 * space and 2.5 < size / space < 3.25:
                        courtesy.add(center)
            elif (font in ('Leland', 'Bravura', 'FinaleMaestro') and code in (0xe26a, 0xe26b)):
                # Parentheses can enclose a courtesy accidental.
                continue
            elif (font == 'Leland' and code in (0xe0f5, 0xe0f6) and abs(width - .098) < .002
                  and any(c == 0xe0a4 and abs(v - y) < .1 * space
                          and .55 * space < (a - center) * (1 if code == 0xe0f5 else -1) < .9 * space
                          for a, v, c in graces)):
                # Parentheses around a confirmed grace note have no separate duration.
                continue
            elif font == 'Maestro' and ((ch == '(' and abs(width - .129) < .002)
                                        or (ch == ')' and abs(width - .163) < .002)):
                # Parentheses can enclose a pitch cue or a note with two stems.
                continue
            elif ((font == 'Anastasia' and ch in '()' and abs(width - .165) < .002)
                  or (font == 'Petrucci' and ch in ('\uf028', '\uf029') and abs(width - .241) < .002)):
                # Parentheses can surround an accidental or a note on the same staff.
                continue
            elif (font == 'Leland' and code in (0xe003, 0xe004) and center <= left + 0.3 * space
                  and abs(width - 0.491) < 0.002):
                # The tips of a choir bracket can extend past the start of the staff.
                continue
            elif font == 'Anastasia' and ch == '-' and abs(width - 0.300) < 0.002:
                # A dash over a lyric vowel has no duration.
                continue
            elif kind == 'coda' and font == 'Maestro' and abs(width - .482) < .002:
                continue
            elif font == 'Anastasia' and ch == '£' and abs(width - .244) < .002:
                threes.append((center, y))
            elif font == 'Maestro' and ch == 'ι' and abs(width - .330) < .002:
                # The flag still needs a matching stem at its left edge.
                symbols.append((center, y, 1))
            elif (font == 'Maestro' and ch in ('h', '»') and top - 1.5 * space <= y < top - space
                  and 2.5 < size / space < (3 if ch == 'h' else 4.9) and abs(width - (.333 if ch == 'h' else .501)) < .002):
                # The half note and equals sign in a tempo indication can occupy separate runs.
                other, advance, side = ('»', .501, 1) if ch == 'h' else ('h', .333, -1)
                if not any(s['font'] == font and 2.5 < s['size'] / space < (3 if other == 'h' else 4.9)
                           and o == ord(other) and abs(v - y) < .15 and abs((r[2] - u) / s['size'] - advance) < .002
                           and 1.5 < ((r[2] + u) / 2 - center) * side / space < 2.3
                           for s in spans for o, _, (u, v), r in s['chars']):
                    blockers.append(center)
            elif font == 'Leland' and code == 0xe044 and abs(width - .104) < .002:
                # The pair beside the opening barline identifies a repeat.
                dots.append((center, y))
                symbols.append((center, y, 0))
            elif font == 'Anastasia' and ch == 'm' and abs(width - .606) < .002 and y < top:
                # The inverted mordent has no separate attack.
                continue
            elif font == 'Petrucci' and ch == '¥' and abs(width - .251) < .002:
                diamonds.append((center, y))
            elif font == 'Maestro' and ch == '_' and abs(width - .422) < .002 and y > bottom:
                # A ledger line can cross the breve below the staff.
                continue
            elif (font == 'Petrucci' and ch == '.' and abs(width - .423) < .002
                  and abs(y - top - 2 * space) < .1 * space and center < left + 14 * space):
                # A subset can use the period code for the common time sign.
                continue
            elif font == 'Petrucci' and ch == '_' and abs(width - 0.423) < 0.002:
                # The ledger line below a breve does not change the rhythm.
                continue
            elif font == 'Vivo' and ((ch == '_' and abs(width - 0.5) < 0.002)
                                    or (ch == 'l' and x <= left + 0.1 * space)):
                # A ledger line or a connector on the left edge has no duration.
                continue
            elif font == 'Maestro' and ((ch in ('´', '\uf0ab') and abs(width - 0.127) < 0.002)
                                        or (ch in ('*', '\uf02a') and abs(width - 0.432) < 0.002)):
                # The small pointer under a chant letter and the printed asterisk have no duration.
                continue
            elif (font == 'Petrucci' and ch in ('q', 'H') and abs(width - 0.338) < .002
                  and abs(size / space - (2 if ch == 'q' else 4)) < .1):
                alternatives.append((center, y, ch))
            elif (font == 'EngraverFontSet' and ch in '[]' and abs(width - (0.217 if ch == '[' else 0.215)) < .002
                  and top - 2 * space < y < top and abs(size / space - 4) < .15):
                alternatives.append((center, y, ch))
            elif font == 'Petrucci' and ch == '}' and abs(width - 0.597) < .002:
                frames.append((center, y))
            elif font == 'Anastasia' and ch == 'Á':
                slashes.append((center, y))
            elif ((ch == 'W' and font in ('Petrucci', 'Maestro', 'Anastasia'))
                  or (font == 'Maestro' and code == 0xf057 and abs(width - .594) < .002)):
                breves.append(center)
                if (3.8 < size / space < 4.2
                        and abs(width - {'Maestro': .594, 'Petrucci': .637, 'Anastasia': .614}[font]) < .002):
                    full_breves.append((center, y))
            elif (font == 'Maestro' and ch in ('w', '\uf077') and 4.3 < size / space < 4.5
                  and abs(normal - 4) < .15 and abs(width - .421) < .002):
                large_wholes.append((center, y))
            elif (font == 'Maestro' and ch in ('w', '\uf077') and 2.5 < size / space < 3.15
                  and abs(width - .421) < .002):
                cue = True
                cue_wholes.append((center, y))
            elif font in _READABLE and ch in _NOTES and abs(size / space - normal) < 0.15:
                heads.append((center, y, _NOTES[ch]))
            elif (font == 'Petrucci' and kind == 'head' and abs(width - 0.406) < 0.002
                  and abs(size / space - normal) < 0.2):
                # The subset keeps the width of the whole note when it changes the character code.
                heads.append((center, y, 4))
            elif (font == 'Petrucci' and ch not in _NOTES and kind == 'head' and 0.28 < width < 0.30
                  and abs(size / space - normal) < 0.2):
                # A remapped quarter note and a half note have equal widths.
                # Only the attack is certain. Do not infer the duration.
                heads.append((center, y, None))
            elif (font == 'Petrucci' and ch in '*)' and 0.32 < width < 0.35
                  and any(abs(y - top - line * space) < 0.1 * space for line in (1, 3))):
                digits.append((center, y))
            elif ch in '0123456789' or 0xe080 <= code <= 0xe089 or 0xf030 <= code <= 0xf039:
                digits.append((center, y))
            elif (kind in ('sharp', 'flat', 'natural', 'flat-up', 'sharp-down') or ch in 'cC '
                  or code in (0xe08a, 0xe08b, 0xf043, 0xf063)):
                if kind in ('sharp', 'flat', 'natural'):
                    accidentals.append((center, y))
                elif kind in ('flat-up', 'sharp-down'):
                    arrows.append((center, y))
                continue
            elif _level(font, code, gid, width):
                continue
            elif ch in ('.', '\uf02e', '\ue1e7') or (
                    font == 'Petrucci' and ch in "$%&'" and abs(width - 0.124) < 0.002) or (
                    font == 'Maestro' and ch == '−' and abs(width - 0.155) < 0.002):
                dots.append((center, y))
                symbols.append((center, y, 0))
            elif ch in _FLAGS and font in _READABLE:
                sign = _FLAGS[ch]
                if font in ('Anastasia', 'Sonata', 'Aloisen', 'Vivo'):
                    # These fonts put the flag at the origin of the notehead. Check the side of its stem.
                    tolerance = (0.1 if font == 'Anastasia' else 0.25) * space
                    stems = [(a, b, c) for a, b, c in vertical if abs((c if sign > 0 else b) - y) < tolerance
                             and abs(a - x - (1.2 * space if sign > 0 else 0)) < tolerance]
                    if not stems and font == 'Aloisen' and sign == 1 and abs(width - .546) < .002:
                        # An upper flag starts at the highest head on a shared stem.
                        stems = [(a, b, c) for a, b, c in vertical if abs(a - x - 1.2 * space) < .12 * space
                                 and abs(b - y + 3.45 * space) < .1 * space
                                 and .75 * space < c - y < 1.25 * space]
                    if (not stems and font == 'Anastasia'
                            and abs(width - (0.544 if sign > 0 else 0.264)) < 0.002):
                        # Opposite flags can start at different heights on a shared pitch.
                        # Check both the shaft and the free end of the flag.
                        stems = [(a, b, c) for a, b, c in vertical
                                 if abs(a - x - (1.2 * space if sign > 0 else 0)) < tolerance
                                 and abs((b if sign > 0 else c) - y + sign * 3.5 * space) < tolerance
                                 and abs((c if sign > 0 else b) - y
                                         - (0.5 if sign > 0 else 1) * space) < tolerance]
                    if len(stems) != 1:
                        blockers.append(x)
                        continue
                    edge, start, end = stems[0]
                    center = edge + 0.6 * space
                    y = (start if sign > 0 else end) + sign * space
                symbols.append((center, y, sign))
            elif (ch == '∑' and font in ('Maestro', 'Petrucci', 'EngraverFontSet') and abs(size / space - 4) < 0.12
                  and abs(width - (0.319 if font == 'Maestro' else 0.296)) < 0.002
                  and top - space <= y <= bottom + 1.5 * space):
                whole_rests.append((center, y))
                blockers.append(center)
            elif (ch in ('‰', '\uf0e4') and font in ('Maestro', 'Petrucci')
                  and abs(width - .304) < .002 and abs(size / space - 4) < .12
                  and (abs(y - top + space) < .12 * space or abs(y - bottom - space) < .12 * space)):
                eighth_rests.append((center, y))
            elif (ch == '\uf0e4' and font in ('Maestro', 'Petrucci') and abs(width - .304) < .002
                  and abs(size / space - 4) < .12 and abs(y - top - 2 * space) < .2 * space):
                rests.append((center, .5))
            elif (font == 'Anastasia' and ch == 'Î' and abs(width - .257) < .002
                  and abs(y - top - 2 * space) < .15 * space):
                rests.append((center, 1))
            elif (font == 'NWC2STDA' and ch in ('n', 'o') and abs(width - (.304 if ch == 'n' else .267)) < .002
                  and abs(y - top - 2 * space) < .6 * space):
                rests.append((center, 1 if ch == 'n' else .5))
            elif ch in _RESTS and font in _READABLE and abs(y - top - 2 * space) < 0.6 * space:
                rests.append((center, _RESTS[ch]))
            elif ch == 'Œ' and font in _READABLE and abs(y - top + space) < 0.15 * space:
                upper_rests.append(center)
            elif ch == 'Œ' and font in _READABLE and (y < top - 1.5 * space or y > bottom + 1.5 * space):
                outer_rests.append((center, y))
            # A dot can change a duration. Other known marks leave the rhythm unchanged.
            elif kind in _NOTE_MARKS and kind != 'staccato':
                continue
            elif ch in ('O', '\uf04f') and ((font == 'Maestro' and abs(width - 0.300) < 0.002)
                                           or (font == 'Petrucci' and abs(width - 0.270) < 0.002)):
                # A stemless ison diamond belongs to a second part. It adds no beats to the melody.
                diamonds.append((center, y))
            elif kind == 'head':
                cue = True
                if font == 'Anastasia' and ch in ('w', '˙', 'œ') and size < 3.2 * space:
                    cues.append((center, y, ch))
                elif font in ('Maestro', 'Petrucci') and ch in ('œ', '˙') and 1.95 * space < size < 3.35 * space:
                    small_heads.append((center, y, _NOTES[ch]))
                else:
                    blockers.append(center - 1.4 * space)
            elif top - space * 1.5 <= y <= bottom + space * 1.5 or ch in 'rR':
                blockers.append(center)
    # A pair of rests above and below the staff ends both parts for half a beat.
    for x, y in eighth_rests:
        if any(abs(a - x) < .1 * space and abs(b - y) > 5.5 * space for a, b in eighth_rests):
            if y < top:
                rests.append((x, .5))
        else:
            blockers.append(x)
    # Petrucci can print the two flags of a sixteenth separately on one stem.
    for x, y in extra_flags:
        lower = [s for s in symbols if s[2] == 1 and abs(s[0] - x) < .06 * space
                 and abs(s[1] - y - space) < .1 * space]
        if len(lower) == 1:
            symbols.remove(lower[0])
            symbols.append((x, y - .2 * space, 2))
        elif any(abs(a + .6 * space - x) < .15 * space and abs(b + space - y) < .15 * space
                 for a, b, _ in vertical):
            blockers.append(x - 1.4 * space)
    # The Petrucci glyph can surround an arrow accidental or a small alternative note.
    for x, y in frames:
        if (not any(abs(a - x) < .35 * space and abs(b - y) < .15 * space for a, b in arrows)
                and not any(code == 'q' and abs(a - x) < .4 * space and abs(b - y) < .65 * space
                            for a, b, code in alternatives) and top - 1.5 * space <= y <= bottom + 1.5 * space):
            blockers.append(x)
    # A missing set of staff lines must not change the staff numbers below it.
    # Encore can use a short staff without a clef for the end of a phrase.
    if (len(previous) != staff and not (len(previous) < staff == len(printed))
            and not _confirm_earlier_staves(spans, earlier, previous, left, right)):
        return
    # A small clef after the last note announces the clef of the next system.
    if courtesy and heads:
        last = max(x for x, _, _ in heads)
        clefs = [x for x in clefs if x not in courtesy or x <= last]
    # A choir can recite the entire line on pairs of double whole notes.
    if (not heads and full_breves and len(full_breves) == len(breves)
            and any(abs(x - left) < space and y < bottom and end > top and end - y > 6 * space
                    for x, y, end in vertical)
            and all(sum(abs(a - x) < .1 * space for a in breves) == 2 for x in breves)):
        heads.extend((x, y, 8) for x, y in full_breves)
        breves = []
    if len(clefs) != 1 or clefs[0] > left + 5 * space or not heads:
        return
    heads.sort(key=lambda head: head[:2])
    if heads[0][0] <= clefs[0]:
        return
    strokes = [(a, b, c) for a, b, c in vertical if clefs[0] < a <= right + 1
               and b < high and c > low]
    # A flag can cover the top of a short stem. Check the flag and the head at both ends.
    for x, y, sign in symbols:
        if sign != 1:
            continue
        for j, (a, b, c) in enumerate(strokes):
            if (1.8 < (c - b) / space < 2 and abs(b - y - .5 * space) < .08 * space
                    and abs(x - a - .6 * space) < .08 * space and any(
                        value == 1 and .45 < (a - u) / space < .7 and abs(c - v) < .15 * space
                        for u, v, value in heads)):
                strokes[j] = a, y - space, c
    # A stem can span exactly four spaces. Check the contact at the side of its notehead.
    boundaries = [(x, y, end) for x, y, end in strokes if not (
        abs(y - top) < 0.2 * space and abs(end - bottom) < 0.2 * space
        and any(0.35 < abs(a - x) / space < 0.8 and abs(b - (y if x < a else end)) < 0.32 * space
                for a, b, _ in heads))]
    edges, repeats = _barlines(boundaries, top, bottom, space, left, right, dots, digits, short)
    symbols = [s for s in symbols if s[:2] not in repeats]
    if len(dots) >= 3:
        # A row of staccato dots above the stems does not extend the notes.
        candidates = [dict(x=x, y=y, size=4 * space) for x, y in dots if (x, y) not in repeats]
        staccato = {(s['x'], s['y']) for s in _staccato_rows(candidates, [dict(x=x, y=y) for x, y, _ in heads])}
        symbols = [s for s in symbols if s[2] or s[:2] not in staccato]
    # One chant line can have a small cue or a whole ison below the melody.
    # A double stem on a unison alone does not split a single chant melody.
    joined = any(abs(x - left) < space and y < bottom and end > top and end - y > 6 * space
                 for x, y, end in vertical)
    pairs = [(x, y, d, b, e) for (x, y, d), (a, b, e) in zip(heads, heads[1:]) if a - x < 0.5 * space]
    shared = any(d != 4 and e != 4 and (abs(y - b) > 0.2 * space or d != e)
                 and any(0.3 * space < x - a < space and abs(u - max(y, b)) < 0.32 * space
                         for a, u, _ in strokes)
                 and any(0.3 * space < a - x < space and abs(v - min(y, b)) < 0.32 * space
                         for a, _, v in strokes) for x, y, d, b, e in pairs)
    split = (cue or bool(pairs)) and (joined or shared)
    for note in small_heads:
        if joined and chord_targets is not None and _upper_cue(note, heads, strokes, space, chord_targets):
            continue
        x, y, value = note
        # A small sung quarter can carry a separate syllable on the chant staff.
        if (not joined and not split and value == 1 and x > clefs[0]
                and all(abs(u - x) > 3 * space for u, _, _ in heads)
                and not any(abs(u - x) < 2 * space for u, _, _ in symbols)
                and any(.35 * space < a - x < .5 * space and abs(c - y) < .2 * space
                        and 2 * space < c - b < 2.5 * space and _beam_count((a, b, c), strokes, beams, space) == 0
                        for a, b, c in strokes)):
            heads.append(note)
            heads.sort()
            continue
        blockers.append(x - 1.4 * space)
    for bar, (start, end) in enumerate(zip(edges, edges[1:])):
        notes = [h for h in heads if start < h[0] < end]
        if grace_targets is not None:
            for x, y, code in graces:
                if _NOTES.get(chr(code)) != 1 or not start < x < end:
                    continue
                next_x = next((a for a, _, _ in notes if a > x), None)
                if next_x is not None and space < next_x - x < 6 * space:
                    grace_targets[round(x, 2), round(y, 2)] = next_x
        limits = [x for x in blockers if start <= x < end]
        for x, y in large_wholes:
            if not start < x < end:
                continue
            # A large whole ison can share the first pitch or sit below a quarter rest.
            if not joined and not split and ison_targets is not None and len(notes) >= 2 and notes[0][2] == 1:
                a, b, _ = notes[0]
                unison = (abs(y - b) < .12 * space and 1.25 * space < x - a < 1.6 * space
                          and notes[1][0] - x > 2.4 * space)
                under_rest = (y - b > space and 2.5 * space < a - x < 5 * space
                              and any(abs(x - u) < .4 * space and d == 1 for u, d in rests))
                if unison:
                    ison_targets[round(x, 2), round(y, 2)] = a
                if unison or under_rest:
                    continue
            limits.append(x - 1.4 * space)
        for x, y in cue_wholes:
            if not start < x < end:
                continue
            # A small whole note can share a beat with one or two full-size whole notes.
            near = [(a, b, d) for a, b, d in notes if abs(a - x) < .4 * space]
            if (joined and lower_targets is not None and chord_targets is not None and 1 <= len(near) <= 2
                    and near[-1][0] - near[0][0] < .1 * space
                    and all(d == 4 and abs(y - b) > .7 * space for _, b, d in near)
                    and (len(near) == 1 or y < min(b for _, b, _ in near))):
                a, b, _ = near[0]
                key = round(x, 2), round(y, 2)
                lower_targets[key] = a
                chord_targets[key] = 1 if y < b else 2
                if len(near) == 1:
                    chord_targets[round(a, 2), round(b, 2)] = 2 if y < b else 1
                notes.append((a, y, 4))
                notes.sort()
            else:
                limits.append(x - 1.4 * space)
        for x, y, code in alternatives:
            if not start < x < end:
                continue
            if code in '[]' and not any(
                    c == (']' if code == '[' else '[') and abs(v - y) < 0.2 * space
                    and 1.8 * space < (u - x) * (1 if code == '[' else -1) < 2.5 * space for u, v, c in alternatives):
                limits.append(x)
            elif joined or split or not _chant_cue(x, y, code, notes, space):
                limits.append(x)
        # An unmeasured rest can cover the entire opening phrase on the lower staff.
        if (below and joined and split and len(limits) == 1 and not bar
                and not any(start < a < end for a, _ in rests)
                and len(notes) >= 6 and notes[0] == notes[1] and notes[0][2] == 1
                and any(x == limits[0] and abs(y - top - 2 * space) < .1 * space
                        and x + 8 * space < notes[0][0] for x, y in whole_rests)):
            lower, bars, bounds = below
            if abs(lower[1] - left) < space and abs(lower[2] - right) < space:
                attacks = _events(spans, lower, staff + 1, bars, {}, {}, {}, {},
                                  band=bounds, earlier=[*earlier, geometry])
                delay = _opening_delay(notes, attacks, limits[0], space)
                if delay:
                    rests.append((limits.pop(), delay))
        lower_solo = False
        if joined and len(limits) == 2 and chord_targets is not None and notes:
            # An opening half rest on a ledger line can precede two quarters under a whole rest.
            for x, y in whole_rests:
                if (x not in limits or y >= top or len(notes) != 2 or any(v != 1 for _, _, v in notes)
                        or not _solo_with_rest(notes, strokes, x, y, start, end, space, lower=True)):
                    continue
                for a, b, duration in side_rests:
                    if (a in limits and duration == 2 and b > bottom + space and a + 3 * space < x
                            and x < notes[0][0] and abs(notes[0][1] - b) < .3 * space):
                        limits.remove(a)
                        rests.append((a, duration))
                        break
        # A measure number before the first note cannot mark a triplet in the melody.
        if (joined and len(limits) == 1 and chord_targets is not None and notes
                and not any(notes[0][0] <= a <= notes[-1][0] for a, _ in threes)):
            for x, y in whole_rests:
                if x != limits[0]:
                    continue
                if _solo_with_rest(notes, strokes, x, y, start, end, space):
                    limits.clear()
                    break
                if _solo_with_rest(notes, strokes, x, y, start, end, space, lower=True):
                    lower_solo = True
                    limits.clear()
                    for a, b, _ in notes:
                        chord_targets[round(a, 2), round(b, 2)] = 2
                    break
        if joined and not split and chord_targets is not None and not limits and not threes:
            held = [(x, y) for x, y in full_breves if start < x < end]
            if (held and len(held) == sum(start < x < end for x in breves)
                    and not any(start < x < end for x, _ in rests)
                    and not any(start < x < end for x in upper_rests)
                    and not any(start < x < end for x, _ in slashes)):
                outside = [(x, y) for x, y in outer_rests if start < x < end]
                signs = [s for s in symbols if start < s[0] < end]
                events = _melody_with_breves(notes, held, outside, signs, strokes, beams, space)
                if events:
                    for x, y, onset, voice in events:
                        chord_targets[round(x, 2), round(y, 2)] = voice
                        yield x, y, bar, onset, start, 1
                    continue
        chords = set()
        for x in breves:
            # A pair of ison cues can stand farther from the syllable than a single breve.
            if not start < x < end:
                continue
            pair = sum(start < u < end and abs(x - u) < 0.5 * space for u in breves) == 2
            # Two voices can recite on a double whole note before the next sung chord.
            if (split and pair and not any(abs(a - x) < 3 * space for a, _, _ in notes)
                    and not any(abs(a - x) < 3 * space for a, _ in rests)):
                pitches = [(a, b) for a, b in full_breves if start < a < end and abs(a - x) < .1 * space]
                if len(pitches) == 2 and abs(pitches[0][1] - pitches[1][1]) > .75 * space:
                    chords.update((a, b, 8) for a, b in pitches)
                    continue
            # A recitation on one full-size breve takes eight quarter notes.
            # Require a wide interval before the melody resumes. An ison can share a syllable.
            if (not split and not pair and any(a == x for a, _ in full_breves)
                    and not any(start < a < end and abs(a - x) < 3 * space for a, _ in rests)
                    and not any(abs(a - x) < 3 * space for a, _, _ in notes)):
                following = next((a for a, _, _ in notes if a > x), None)
                if (following is not None and following - x > 10 * space
                        and not any(x < a < following for a, _ in rests)
                        and not any(x < a < following for a in breves)):
                    chords.update((a, b, 8) for a, b in full_breves if a == x)
                    continue
            # At the opening rest, the breve gives the ison pitch while the melody waits.
            if (not joined and not split and not pair and notes and 3 * space < notes[0][0] - x < 10 * space
                    and any(a == x and abs(b - bottom - space) < .2 * space for a, b in full_breves)
                    and any(start < a < end and d == 1 and abs(a - x) < 2.6 * space for a, d in rests)):
                continue
            if not joined and not split and pair and chord_targets is not None:
                # Two ison pitches can stand below a single entry in the melody.
                for a, b, d in notes:
                    if (d == 1 and abs(a - x) < 0.2 * space
                            and sum(abs(u - a) < 0.2 * space and v - b > space for u, v in full_breves) == 2):
                        chord_targets[round(a, 2), round(b, 2)] = 1
            # The dot of a quarter note can displace a breve on the same pitch.
            dotted = any(abs(u - x) < .1 * space and abs(v - b) < .15 * space
                         and 2.7 * space < x - a < 3.3 * space and d == 1
                         and any(not flag and space < m - a < 1.5 * space and abs(n - b) < .7 * space
                                 for m, n, flag in symbols)
                         for u, v in full_breves for a, b, d in notes)
            reach = (3 if pair or dotted else 2.7) * space
            if joined or split or not any(abs(a - x) < reach and d in (1, 2) for a, _, d in notes):
                limits.append(max(start, x - 1.4 * space))
        if chords:
            notes = sorted([*notes, *chords])
        pauses = [r for r in rests if start < r[0] < end]
        # The sign belongs to the first sung note. Verify its position before extending the search.
        with_sign = notes and slashes and any(
            0.6 * space < notes[0][0] - u < 1.8 * space and abs(v - notes[0][1]) < .2 * space
            for u, v in accidentals)
        pitch_slash = None
        for x, y in slashes:
            if not start < x < end:
                continue
            # A slashed pitch cue and a small ison can precede the first syllable of a chant.
            if (not joined and not split and notes and 1.4 * space < notes[0][0] - x < (4 if with_sign else 3) * space
                    and any(ch == 'w' and 0 <= x - a < 3 * space for a, _, ch in cues)
                    and any(ch == '˙' and 0 < x - a < 0.45 * space and 0.7 * space < b - y < 1.3 * space
                            and any(0.3 * space < u - a < 0.55 * space and abs(v - b) < 0.15 * space
                                    and top_y < y < v for u, top_y, v in strokes)
                            for a, b, ch in cues)):
                pitch_slash = x
                continue
            limits.append(x)
        for x, y, ch in cues:
            if not start < x < end:
                continue
            if ch == 'œ':
                if not joined and not split and _shared_quarter(notes, x, y, strokes, space):
                    continue
                # A small quarter can share its left edge and pitch with the full quarter.
                if not any(abs(a - x) < 0.25 * space and abs(y - b) < 0.1 * space and d == 1
                           for a, b, d in notes):
                    limits.append(x - 1.4 * space)
                continue
            if any(abs(a - x) < 0.5 * space for a, _, _ in notes):
                continue
            if ch == '˙' and with_sign and pitch_slash is not None and 0 < pitch_slash - x < 0.45 * space:
                continue
            # An open ison can repeat the pitch of two singers just before a signed entry.
            if (ch == '˙' and not joined and not split
                    and sum(0 < x - a < 3 * space and abs(b - y) < 0.1 * space
                            and d == 1 for a, b, d in notes) == 2
                    and any(0 < x - a and abs(b - y) < 0.1 * space and code == '˙'
                            for a, b, code in cues)
                    and any(0 < a - x < 4 * space and d == 1
                            and any(0.5 * space < a - u < 1.8 * space and abs(v - b) < 0.15 * space
                                    for u, v in accidentals) for a, b, d in notes)
                    and not any(abs(a - x) < .6 * space and t < y < v for a, t, v in strokes)):
                continue
            # On one chant staff a small half can precede its syllable.
            if (ch == '˙' and not joined and not split
                    and any(1.4 * space < a - x < 3 * space and d == 1 and abs(b - y) < 1.6 * space
                            and any(0.3 * space < u - a < 0.9 * space and abs(v - b) < 0.3 * space
                                    for u, _, v in strokes) for a, b, d in notes)):
                continue
            # An ison can start at a rest or before the first syllable in this measure.
            if ch == 'w' and (any(abs(a - x) < 0.5 * space for a, _ in pauses)
                              or any(a > x and d != 4 for a, _, d in notes)):
                continue
            # A lower half note can start beside the first of two upper quarter notes.
            if (ch == '˙' and len(notes) >= 2 and 0 < notes[0][0] - x < 1.5 * space
                    and all(d == 1 and b < y for _, b, d in notes[:2])
                    and any(0.3 * space < x - a < 0.5 * space and abs(b - y) < 0.1 * space
                            and c - b > 2 * space for a, b, c in strokes)):
                continue
            limits.append(x - 1.4 * space)
        signs = [s for s in symbols if start < s[0] < end]
        for x in upper_rests:
            if not start < x < end:
                continue
            # The melody can start with a quarter rest above a whole ison on the lower ledger line.
            if (not joined and not split and len(notes) >= 2 and notes[0][2] == 4
                    and abs(notes[0][0] - x) < .5 * space and abs(notes[0][1] - bottom - space) < .2 * space
                    and notes[1][2] == 1 and 2 * space < notes[1][0] - notes[0][0] < 8 * space):
                pauses.append((x, 1))
            else:
                limits.append(x)
        if (joined and split and chord_targets is not None and lower_targets is not None
                and len(limits) >= 2 and not signs and not pauses and not threes):
            small = sorted((a, b, d) for a, b, d in small_heads if start < a < end and a - 1.4 * space in limits)
            if len(small) == len(limits):
                events = _moving_cues(notes, small, strokes, beams, space, top, lower_targets, chord_targets)
                if events:
                    for x, y, q, count in events:
                        yield x, y, bar, q, start, count
                    continue
        if (joined and chord_targets is not None and lower_targets is not None
                and len(limits) == len(notes) and not pauses and not threes):
            small = [(a, b, d) for a, b, d in small_heads if start < a < end and a - 1.4 * space in limits]
            if sorted(limits) == sorted(a - 1.4 * space for a, _, _ in small):
                events = _cue_duet(notes, small, strokes, beams, signs, space)
                if events:
                    for x, onset, parts in events:
                        for (a, b), voice in parts:
                            key = round(a, 2), round(b, 2)
                            lower_targets[key] = x
                            chord_targets[key] = voice
                        yield x, parts[0][0][1], bar, onset, start, len(parts)
                    continue
        if not joined and any(d == 2 for _, _, d in notes):
            notes = list(_chant_halves(notes, strokes, space, ison_targets, accidentals))
            if (not split and ison_targets and len(notes) >= 2 and notes[0][2] == 2
                    and notes[0][0] - start < .35 * space):
                # A stemless cue on the barline can repeat after the two meter digits.
                x, y, _ = notes[0]
                a = notes[1][0]
                if (sum(x < u < a for u, _ in digits) == 2
                        and any(x < u < a and abs(v - y) < .1 * space and target == a
                                for (u, v), target in ison_targets.items())
                        and not any(.3 * space < abs(u - x) < .8 * space and abs((w if u > x else v) - y) < .3 * space
                                    for u, v, w in strokes)):
                    ison_targets[round(x, 2), round(y, 2)] = a
                    notes.pop(0)
        if not joined and any(d == 4 for _, _, d in notes):
            if not split:
                notes = list(_before_chant(notes, pauses, space, ison_targets))
            elif ison_targets is not None and not pauses and not limits:
                # A divided chant line can return to a single voice after an ison cue.
                for a, b in zip(notes, notes[1:]):
                    x, y, duration = a
                    u, v, value = b
                    if (duration == 4 and 1.4 * space < u - x < 2 * space
                            and (value == 2 and abs(y - v) < .1 * space
                                 or value == 1 and y - v > space and any(
                                     x < p < u and abs(q - v) < .2 * space for p, q in accidentals))
                            and any(.3 * space < p - u < .9 * space and abs(q - v) < .3 * space
                                    for p, _, q in strokes)):
                        ison_targets[round(x, 2), round(y, 2)] = u
                        notes.remove(a)
                        break
        if not joined and not split and ison_targets is not None and accidentals and (diamonds or cues):
            held = [(a, b) for a, b in diamonds if start < a < end]
            held.extend((a, b) for a, b, ch in cues if start < a < end and ch == 'w')
            _ison_positions(held, notes, accidentals, space, ison_targets)
        # On a chant staff the two voices can share a single note near the ison cue.
        ison_cue = not joined and (any(start < x < end for x in breves)
                                   or any(ch == 'w' and notes and notes[0][2] == 4 and start < x < notes[0][0]
                                          and notes[0][0] - x < 2 * space for x, _, ch in cues)
                                   or any(start < x < end and ch == 'œ' and any(
                                       abs(u - x) < 0.25 * space and abs(v - y) < 0.1 * space for u, v, _ in notes)
                                       for x, y, ch in cues))
        positioned = []
        if joined and chord_targets is not None and not lower_solo:
            for x, y, duration in side_rests:
                if x not in limits:
                    continue
                nearby = [(a, b, v) for a, b, v in notes if abs(a - x) < 1.4 * space]
                if not nearby and split and duration == 1 and y < top:
                    # Both parts rest for an eighth. An eighth note fills the rest of the upper silence.
                    paired = [(u, d) for u, d in pauses if abs(x - u) < .15 * space and d == .5]
                    next_heads = [(a, b, v) for a, b, v in notes if a > x]
                    if len(paired) == 1 and len(next_heads) >= 2:
                        a, b, value = next_heads[0]
                        if (value == 1 and b > top + 2 * space and 3 * space < a - x < 7 * space
                                and next_heads[1][0] - a > 2 * space
                                and any(abs(u - a) < .2 * space and f == -1 for u, _, f in signs)):
                            limits.remove(x)
                            positioned.append((a, y, .5))
                            continue
                if not nearby and split and duration == .5 and abs(y - top - 2 * space) < 1.2 * space:
                    # An eighth rest in a moving part can sit one line above the center.
                    if (notes and notes[0][0] < x < notes[-1][0]
                            and all(abs(a - x) > 2 * space for a, _, _ in notes)):
                        limits.remove(x)
                        pauses.append((x, duration))
                    continue
                if split and len(nearby) == 2 and duration in (1, 2):
                    a = nearby[0][0]
                    pair = [(b, v) for _, b, v in nearby]
                    if (a == nearby[1][0] and abs(a - x) < .25 * space
                            and _one_stem(a, pair, strokes, space, True)):
                        limits.remove(x)
                        positioned.append((a, y, duration))
                    continue
                if len(nearby) != 1:
                    continue
                a, b, value = nearby[0]
                # A rest above the first half note can sit to the right of the stem.
                shifted = (duration == 1 and value == 2 and a == notes[0][0]
                           and y < top and .3 * space <= x - a < 1.4 * space)
                close = split and duration == 2 and value == 1 and b - y >= .9 * space
                if value in (1, 2, 4) and (close or abs(y - b) > 1.25 * space) and (abs(a - x) < .3 * space or shifted):
                    limits.remove(x)
                    positioned.append((a, y, duration))
        timed = set()
        for x, y, onset, count in _attacks(
                notes, strokes, beams, limits, space, split and not lower_solo, pauses, signs, threes, lower_targets,
                top=top, chords=chord_targets, ison_cue=ison_cue, positioned=positioned):
            timed.add(x)
            yield x, y, bar, onset, start, count
            if (grace_targets is not None and not split and count == 1 and notes[-1] == (x, y, 2)
                    and not any(x < a < end for a, _, _ in signs)):
                for a, b in _closing_graces(spans, x, y, end, space, strokes, limits):
                    grace_targets[round(a, 2), round(b, 2)] = a
                    yield a, b, bar, onset + 2, start, 1
        if (below and joined and split and threes and chord_targets is not None
                and any(x not in timed for x, _, _ in notes)):
            lower, bars, bounds = below
            if abs(lower[1] - left) < space and abs(lower[2] - right) < space:
                attacks = _events(spans, lower, staff + 1, bars, {}, {}, {}, {},
                                  band=bounds, earlier=[*earlier, geometry])
                peer = [(a, q) for a, _, j, q, edge, _ in attacks if j == bar and abs(edge - start) < space]
                for x, y, onset in _parallel_triplet(notes, strokes, beams, threes, space, peer):
                    if x not in timed:
                        yield x, y, bar, onset, start, 2


def _note_positions(spans: list[dict]):
    """Keep uncertain noteheads and rests as limits on the search before a pause."""
    for span in spans:
        font = span['font']
        for code, _, (x, y), box in span['chars']:
            width = (box[2] - x) / span['size']
            if font in _READABLE and chr(code) in _RESTS:
                yield (x + box[2]) / 2, y, 'rest'
            elif _glyph(font, code, width) == 'head' or (font in _READABLE and chr(code) in _NOTES):
                yield (x + box[2]) / 2, y, 'head'


def _opening_breath(mark, marks, spans, symbols, geometry, short, staff):
    """Verify a double breath before the first note of a new two-staff system."""
    if staff < 2 or staff + 1 >= len(geometry):
        return None
    for index in (staff - 2, staff):
        top, left, _, space, lines, _ = geometry[index]
        bottom = geometry[index + 1][0] + 4 * geometry[index + 1][3]
        if not any(abs(x - left) < space and abs(start - top) < .3 * space and abs(end - bottom) < .3 * space
                   for x, start, end in lines):
            return None
    x, y = mark['x'], mark['y']
    if not any(m['mark'] == 'breath-mark' and .45 < abs(x - m['x']) / space < 1.4
               and abs(y - m['y']) < .25 * space for m in marks):
        return None
    entry = min((sx for sx, sy, _ in symbols if top - 3 * space < sy < top + 7 * space), default=None)
    if entry is None or not .6 * space < entry - x < 5 * space:
        return None
    prior = staff - 2
    top, _, right, space = geometry[prior][:4]
    lower = {}
    events = list(_events(spans, geometry[prior], prior, short[prior], lower_targets=lower,
                          band=_pitch_band(geometry, prior), earlier=geometry[:prior]))
    if not events:
        return None
    last, pitch, bar, time, _, count = events[-1]
    if (count != 1 or not 0 < right - last < 10 * space
            or any(sx > last + .25 * space and top - 3 * space < sy < top + 7 * space
                   for sx, sy, _ in symbols)):
        return None
    voice = 2 if (round(last, 2), round(pitch, 2)) in lower else 1
    return dict(mark='breath-mark', x=x, y=y, staff=prior, bar=bar, onset=time,
                voice=voice, placement='above', size=mark.get('size', 4 * space))


def _note_assignments(marks: list[dict], spans: list[dict], geometry: list, short, *, event_choices=False) -> list[dict]:
    symbols = list(_note_positions(spans))
    staves = [(g[:4], list(_events(spans, g, i, short[i], band=_pitch_band(geometry, i), earlier=geometry[:i])))
              for i, g in enumerate(geometry)]
    labels = []
    for mark in marks:
        name, x, y = mark['mark'], mark['x'], mark['y']
        if name not in _NOTE_MARKS:
            continue
        rows = [(i, g, events) for i, (g, events) in enumerate(staves)
                if g[1] <= x <= g[2] + g[3] and abs((y - g[0]) / g[3] - 2) < 7
                and (mark.get('shape') != 'upbow' or y < g[0] + 1.25 * g[3])]
        if name == 'breath-mark' and not mark.get('shape'):
            # The two commas can also fall within range of the preceding bass staff.
            opening = [i for i, (top, _, _, gap), _ in rows if 0 < top - y < 2 * gap]
            if len(opening) == 1:
                prior = _opening_breath(mark, marks, spans, symbols, geometry, short, opening[0])
                if prior:
                    labels.append(prior)
                    continue
        if len(rows) != 1:
            continue
        staff, (top, _, _, space), events = rows[0]
        if y < top + 1.25 * space:
            side = 'above'
        elif y > top + 2.75 * space:
            side = 'below'
        elif event_choices and name == 'caesura':
            side = None
            events = list(_events(spans, geometry[staff], staff, short[staff], lower_targets={}, chord_targets={},
                                  band=_pitch_band(geometry, staff), earlier=geometry[:staff]))
        else:
            continue
        after = name in ('breath-mark', 'caesura')
        if after:
            choices = [p for p in events if 0.55 * space < x - p[0] < 6 * space]
            if not choices:
                continue
            event = max(choices, key=lambda p: p[0])
            if any(event[0] + 0.25 * space < sx < x + 0.6 * space and top - 4 * space < sy < top + 8 * space
                   for sx, sy, _ in symbols):
                continue
        else:
            choices = [p for p in events if abs(x - p[0]) < 1.05 * space]
            if len(choices) != 1:
                continue
            event = choices[0]
        nx, ny, bar, time, _, count = event
        # A PDF can draw the same unison head twice. Require a separate pitch for voice 2.
        if count == 2 and side != 'above' and not any(
                abs(sx - nx) < 0.25 * space and 0.25 * space < sy - ny < 7 * space
                for sx, sy, kind in symbols if kind == 'head'):
            continue
        voice = 2 if count == 2 and side == 'below' else 1
        label = {k: mark[k] for k in ('mark', 'size', 'x', 'y', 'shape') if k in mark}
        if side is None:
            if count == 2:
                options = [dict(voice=1, placement='above'), dict(voice=2, placement='below')]
                labels.append(dict(label, staff=staff, bar=bar, onset=time, event_choices=options))
            continue
        labels.append(dict(label, staff=staff, bar=bar, voice=voice, onset=time, placement=side))
    return labels


def _count_before_division(mark, visible, events, divisions, space):
    """Find the note under the first word of a count that ends at a short barline."""
    text = mark.get('text') or ''
    if not divisions or not re.fullmatch(r'Sing (?:twice|(?:three|four|[2-9]) times)', text, re.I):
        return None
    for span in visible:
        chars = span['chars']
        if ''.join(chr(c[0]) for c in chars) != text:
            continue
        x, y = chars[0][2]
        right = chars[-1][3][2]
        if (abs((x + right) / 2 - mark['x']) > 0.5 * space or abs(y - mark['y']) > space
                or not any(0 < edge - right < space for edge in divisions)):
            continue
        # A long instruction can extend over several notes of the same syllable.
        at_start = [e for e in events if x <= e[0] <= chars[3][3][2]]
        if len(at_start) == 1 and at_start[0][5] == 1 and at_start[0][3] > 0:
            return at_start[0]
    return None


def _numbered_level(x, y, visible):
    """Read the number to the left of a level in a repeat instruction."""
    for span in visible:
        chars, size = span['chars'], span['size']
        if len(chars) < 15 or not any(abs(c[2][1] - y) < 0.6 * size for c in chars):
            continue
        text = ''.join(chr(c[0]) for c in chars)
        match = re.search(r'\bsing\s+three\s+times,\s*(1\s+),\s*(2\s+),\s*(3\s+)\)', text, re.I)
        if match:
            for n in (1, 2, 3):
                digit = chars[match.start(n)]
                if abs(digit[2][1] - y) < 0.6 * size and digit[3][2] <= x < chars[match.end(n)][2][0]:
                    return n
    return None


def _phrase_start(name, x, y, visible, events, space):
    """Keep the position of the abbreviation and time the direction from the first word."""
    if name in _LEVELS:
        # A level can start above the first letter of a long word after a slur.
        for before, middle, after in zip(events, events[1:], events[2:]):
            if (not before[2] == middle[2] == after[2] or not 0.9 * space < x - middle[0] < 1.4 * space
                    or not 1.4 * space < after[0] - x < 3 * space):
                continue
            for span in visible:
                if span['font'] in _FONTS or not 1.4 * space < span['size'] < 3 * space:
                    continue
                words = []
                for code, _, (u, v), box in span['chars']:
                    if not chr(code).isalpha() or not 1.5 * space < v - y < 4 * space:
                        continue
                    if not words or u - words[-1][1] > 0.8 * space:
                        words.append([u, box[2]])
                    else:
                        words[-1][1] = box[2]
                for (a, b), (c, d) in zip(words, words[1:]):
                    if (abs((a + b) / 2 - before[0]) < 0.3 * space and b < middle[0] - space
                            and abs(c - x) < 0.3 * space and abs((c + d) / 2 - after[0]) < 0.3 * space):
                        return after[0]
    if name == 'a-tempo':
        for span in visible:
            chars = span['chars']
            if not chars or not re.fullmatch(r'\s*\(?a\s+tempo\)?\s*', ''.join(chr(c[0]) for c in chars), re.I):
                continue
            left, baseline = chars[0][2]
            size = span['size']
            if abs((left + chars[-1][3][2]) / 2 - x) < 0.1 * size and abs(y - baseline) < 0.5 * size:
                return left
    if name in ('cresc.', 'dim.'):
        for span in visible:
            chars, size = span['chars'], span['size']
            text = ''.join(chr(c[0]) for c in chars)
            for match in re.finditer(r'\bpoco\s+a\s+poco\s+((?:cresc|dim)\.)', text, re.I):
                left, baseline = chars[match.start(1)][2]
                right = chars[match.end() - 1][3][2]
                if (match[1].lower() == name and abs((left + right) / 2 - x) <= 0.1 * size
                        and abs(baseline - 0.2 * size - y) <= 0.1 * size):
                    return chars[match.start()][2][0]
            # A direction can start at the first attack and cover more than one note.
            for match in re.finditer(r'\b(?:cresc|dim)\.', text, re.I):
                left, baseline = chars[match.start()][2]
                right = chars[match.end() - 1][3][2]
                if (match[0].lower() == name and abs((left + right) / 2 - x) <= 0.1 * size
                        and abs(baseline - 0.2 * size - y) <= 0.1 * size
                        and any(t == 0 and abs(a - left) < 0.5 * space for a, _, _, t, _, _ in events)):
                    return left
    return x


def _image_staves(page, geometry):
    """Count complete staff images above digital music on a mixed page."""
    if page is None or not geometry:
        return []
    import numpy as np
    import pymupdf

    tops = []
    for image in page.get_image_info():
        box = pymupdf.Rect(image['bbox']) & page.rect
        if box.width < 100 or box.height < 12 or box.y0 > geometry[-1][0]:
            continue
        pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=box, colorspace=pymupdf.csGRAY, alpha=False)
        gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        # A final staff can occupy less than half the width of the image.
        rows = np.flatnonzero((gray < 185).sum(axis=1) > max(400, 0.3 * pix.width))
        if rows.size < 5:
            continue
        lines = [(pix.y + group.mean()) / 4 for group in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)]
        for i, top in enumerate(lines[:-4]):
            space = (lines[i + 4] - top) / 4
            if not 3 <= space <= 10 or any(abs(lines[i + j] - top - j * space) > 0.5 for j in (1, 2, 3)):
                continue
            # An opaque image can replace a digital staff at a slightly different height.
            if any(box.y0 <= g[0] <= box.y1 and abs(top - g[0]) < 4 * space for g in geometry):
                continue
            if not any(abs(top - y) < space for y in tops):
                tops.append(float(top))
    return tops


def _maestro_codes(span):
    # This font subset uses the replacement character for all glyphs.
    # Identify durations and meter symbols by their advances in thousandths of an em.
    # A whole note and the common time symbol have the same width. The two flags also share one width.
    symbols = {(161, 319): 'œ', (204, 328): '˙', (88, 421): 'w', (17, 155): '.', (160, 287): 'Œ',
               (192, 317): 'Ó', (69, 421): 'c', (23, 414): '4', (25, 375): '6', (22, 375): '3',
               (24, 342): '5', (75, 330): 'j', (44, 330): 'J'}
    for code, gid, (x, y), box in span['chars']:
        if code == 0xfffd:
            width = round((box[2] - x) * 1000 / span['size'])
            if (gid, width) in symbols:
                code = ord(symbols[gid, width])
        yield code, gid, (x, y), box


def _sonata_symbols(page):
    """Read the note names in the embedded font. The two head shapes have the same advance."""
    if page is None:
        return {}
    import pymupdf

    fonts = {xref for xref, _, _, name, *_ in page.get_fonts() if name.split('+')[-1] == 'Sonata'}
    if len(fonts) != 1:
        return {}
    try:
        data = page.parent.extract_font(fonts.pop())[3]
        if not data:
            return {}
        font = pymupdf.Font(fontbuffer=data)
        name = font.this.fz_get_glyph_name2
        symbols = {'quarternotehead': 'œ', 'halfnotehead': '˙', 'wholenote': 'w',
                   'quarterrest': 'Œ', 'eighthflagup': 'j', 'eighthflagdown': 'J', 'dot': '.'}
        return {i: symbols[key] for i in range(font.glyph_count) if (key := name(i)) in symbols}
    except (AttributeError, RuntimeError, ValueError):
        # Some PDF libraries do not expose the names of the glyphs.
        return {}


def _petrucci_heads(page, wanted):
    """Distinguish remapped noteheads of equal width from the embedded outlines."""
    if not wanted or page is None:
        return {}
    import numpy as np
    import pymupdf

    matches = {}
    try:
        api = pymupdf.mupdf
        transform = api.FzMatrix(128, 0, 0, 128, 0, 0)
        bounds = api.FzIrect(-128, -128, 128, 128)
        for xref, _, _, name, *_ in page.get_fonts():
            if name.split('+')[-1] != 'Petrucci':
                continue
            data = page.parent.extract_font(xref)[3]
            if not data:
                continue
            font = pymupdf.Font(fontbuffer=data)
            for gid in wanted:
                if (not 0 < gid < font.glyph_count
                        or not 0.28 < font.this.fz_advance_glyph(gid, 0) < 0.30):
                    continue
                image = font.this.fz_render_glyph_pixmap(gid, transform, bounds, 8)
                h, w = image.fz_pixmap_height(), image.fz_pixmap_width()
                if not 30 <= w <= 44 or not 25 <= h <= 38:
                    continue
                ink = np.frombuffer(image.fz_pixmap_samples_memoryview(), dtype=np.uint8).reshape(h, w)
                center = ink[2 * h // 5:3 * h // 5, 2 * w // 5:3 * w // 5]
                if center.min() > 220 and ink.mean() > 150:
                    matches.setdefault(gid, set()).add('œ')
                elif center.max() < 32 and 70 < ink.mean() < 125:
                    matches.setdefault(gid, set()).add('˙')
        # Several subsets can use the same glyph index for different notes.
        return {i: next(iter(values)) for i, values in matches.items() if len(values) == 1}
    except (AttributeError, RuntimeError, ValueError):
        return {}


def _music_spans(visible, page=None):
    """Keep the written notes and the printed number above or below a triplet."""
    aliases = _subset_fonts(visible)
    music = []
    sonata = None
    petrucci = _petrucci_heads(page, {gid for s in visible if s['font'] == 'Petrucci' and s['size'] > 0
                                      for c, gid, (x, _), box in s['chars'] if chr(c) not in _NOTES
                                      and 0.28 < (box[2] - x) / s['size'] < 0.30})
    for s in visible:
        name = s['font']
        font = aliases.get((name, round(s['size'], 1)), aliases.get(name, name))
        if font == 'MaestroSubset':
            s = dict(s, chars=list(_maestro_codes(s)))
        elif font in ('OpusSpecial', 'OpusSpecialStd') and s['size'] > 0:
            # Sibelius can use the trademark code for a duration dot in a separate font.
            dots = [(ord('.'), gid, pt, box) for code, gid, pt, box in s['chars']
                    if code == 0x2122 and abs((box[2] - pt[0]) / s['size'] - .133) < .002]
            if dots:
                music.append(dict(s, font='OpusStd', chars=dots))
            continue
        elif font == 'Emmentaler' and s['size'] > 0:
            # The glyph numbers can change with each subset. Check the advance in thousandths of an em.
            values = {329: 'œ', 346: '˙', 498: 'w', 501: 'w', 113: '.', 114: '.'}
            chars = []
            for code, gid, origin, box in s['chars']:
                advance = round((box[2] - origin[0]) * 1000 / s['size'])
                if code == 0xfffd and advance in values:
                    code = ord(values[advance])
                chars.append((code, gid, origin, box))
            s = dict(s, chars=chars)
        elif font == 'Petrucci' and petrucci:
            s = dict(s, chars=[(ord(petrucci[g]) if g in petrucci and chr(c) not in _NOTES
                                and 0.28 < (box[2] - pt[0]) / s['size'] < 0.30 else c, g, pt, box)
                               for c, g, pt, box in s['chars']])
        elif font == 'Sonata':
            if sonata is None:
                sonata = _sonata_symbols(page)
            s = dict(s, chars=[(ord(sonata[g]) if c == 0xfffd and g in sonata else c, g, origin, box)
                               for c, g, origin, box in s['chars']])
        elif font == 'NWC2STDA':
            # NoteWorthy uses five staff spaces per em. Both flag origins lie one space below the reference point.
            space = s['size'] / 5
            table = {'i': 'w', 'j': '˙', 'k': 'œ', 'z': '.', '‚': 'j', '‡': 'J'}
            chars = []
            for code, gid, (x, y), box in s['chars']:
                char = chr(code - 0xf000 if 0xf000 <= code <= 0xf0ff else code)
                chars.append((ord(table.get(char, char)), gid, (x, y - space if char in '‚‡' else y), box))
            s = dict(s, chars=chars, size=4 * space)
        elif font == 'Aloisen':
            table = {'t': 'œ', '|': '˙', 'A': 'w', 'I': 'j', 'Y': 'J', 'Ç': '.', 'c': 'Œ', 'd': '‰'}
            s = dict(s, chars=[(ord(table.get(chr(c), chr(c))), g, origin, box)
                               for c, g, origin, box in s['chars']])
        if font in _FONTS or any(c[0] == ord('3') for c in s['chars']):
            music.append(dict(s, font=font))
    return music


def _clipped_lines(drawings):
    """Exclude paths outside the visible systems of an embedded page."""
    clips = {}
    for path in drawings:
        level = path['level']
        clips = {k: box for k, box in clips.items() if k < level}
        if path['type'] == 'clip':
            clips[level] = path['scissor']
            continue
        if path['type'] == 'group':
            continue
        x, y, end, bottom = path['rect']
        if any(end < left or x > right or bottom < top or y > base
               for left, top, right, base in clips.values()):
            continue
        yield path


def _music_geometry(visible, paths, page=None):
    """Read five-line staff glyphs and stem segments in Encore scores."""
    music = _music_spans(visible, page)
    if page is not None and any(s['font'] == 'NWC2STDA' for s in music):
        paths = list(_clipped_lines(page.get_cdrawings(extended=True)))
    if not any(s['font'] == 'Anastasia' for s in music):
        filled = any(s['font'] in ('Vivo', 'Emmentaler') for s in music)
        return music, list(_staves(paths, filled_lines=filled))
    normalized, staves, stems, upright, notes = _encore_symbols(music)
    if not staves:
        return music, list(_staves(paths))
    return normalized, _encore_staves(staves, stems, upright, notes, paths)


def _encore_symbols(music):
    """Separate the staff and stem glyphs from the clefs and notes."""
    staves, stems, upright = {}, {}, set()
    notes = []
    normalized = []
    # A stripped Anastasia font can retain the original glyph indices and advances.
    subset = {(31, 1000): '=', (8, 611): '&', (33, 687): '?', (161, 300): '«', (162, 18): '»',
              (78, 24): 'l', (173, 455): 'Ó', (65, 500): '_', (169, 300): 'œ', (205, 300): 'œ',
              (209, 300): '˙', (89, 412): 'w', (5, 224): '#', (68, 198): 'b'}
    for span in music:
        if span['font'] != 'Anastasia':
            normalized.append(span)
            continue
        size, chars = span['size'], []
        space = size / 4
        for code, gid, (x, y), box in span['chars']:
            char = chr(code - 0xf000 if 0xf000 <= code <= 0xf0ff else code)
            if code == 0xfffd and size > 0:
                char = subset.get((gid, round((box[2] - x) * 1000 / size)), char)
            if char == '=':
                staff = staves.setdefault((round(y, 1), round(size, 1)), [])
                if not staff:
                    chars.append((ord(char), gid, (x, y), box))
                staff.append((x, box[2]))
                continue
            if char in ('«', '»', 'Ç', 'È'):
                up = char in ('«', 'Ç')
                edge = box[2] if up else x
                stems.setdefault((round(edge, 1), up, space), []).append(y)
                continue
            if char == 'l' or (char in ('Ó', '”') and abs((box[2] - x) / size - 0.455) < 0.002):
                upright.add((x, y - size, y))
                continue
            if char == '{' and abs((box[2] - x) / size - 0.126) < 0.002:
                continue
            if char in '_“¬L':
                continue
            if char in '&?':
                # The glyph starts on the bottom staff line. Use the pitch line of the clef.
                y -= space if char == '&' else 3 * space
            if char in ('ˆ', 'ö', 'Ï'):
                char = 'œ'
            elif char == 'ú':
                char = '˙'
            if char in _NOTES:
                notes.append((x, y))
            chars.append((ord(char), gid, (x, y), box))
        if chars:
            normalized.append(dict(span, chars=chars))
    return normalized, staves, stems, upright, notes


def _encore_staves(staves, stems, upright, notes, paths):
    """Join adjacent stem segments and locate each staff in page coordinates."""
    for (x, up, space), segments in stems.items():
        groups = []
        for y in sorted(set(segments)):
            if not groups or y - groups[-1][-1] > 1.1 * space:
                groups.append([])
            groups[-1].append(y)
        for group in groups:
            first, last = group[0], group[-1]
            if last - first >= .95 * space:
                upright.add((x, first - space if up else first, last if up else last + space))
    # An Encore slur can have a filled rectangle within the extent of the curve.
    curves = [p['rect'] for p in paths if p['type'] == 's' and any(item[0] == 'c' for item in p['items'])]
    beams = [beam for path in paths for beam in _beam_paths(path)
             if not (path['items'][0][0] == 're' and any(
                 max(abs(a - b) for a, b in zip(beam, curve)) < 1.2 for curve in curves))]
    # A brace can join staves with barlines that the PDF draws as paths.
    for path in paths:
        if path['type'] != 's':
            continue
        for item in path['items']:
            if item[0] == 'l':
                _, (x, y), (end, low) = item
                if abs(x - end) < 0.15 and abs(low - y) > 6:
                    upright.add((x, min(y, low), max(y, low)))
    geometry = []
    vertical = sorted(upright)
    for (bottom, size), pieces in sorted(staves.items()):
        left, right = min(x for x, _ in pieces), max(x for _, x in pieces)
        if right - left < 2 * size:
            continue
        # The clef and the key can stand on a separate length of staff before the opening barline.
        top = bottom - size
        lines = vertical
        pieces.sort()
        for (_, end), (start, _) in zip(pieces, pieces[1:]):
            if start - end > size and not any(x < start and top - size < y < bottom + size for x, y in notes):
                lines = [(x, a, b) for x, a, b in lines
                         if not (start <= x < start + size and abs(top - a) < 0.3 and abs(bottom - b) < 0.3)]
        geometry.append((top, left, right, size / 4, lines, beams))
    return geometry


def _tempo_phrase(mark, visible):
    """Read the complete phrase above a note. Use the first letter to locate the attack."""
    pattern = {'ritardando': r'poco\s+rit(?:ardando|\.)', 'a-tempo': r'\(a\s+tempo\)'}[mark['mark']]
    for span in visible:
        chars = span['chars']
        text = ''.join(chr(c[0]) for c in chars)
        if not re.fullmatch(pattern, text, re.I):
            continue
        left, y = chars[0][2]
        right = chars[-1][3][2]
        if (abs((left + right) / 2 - mark['x']) < .1 * span['size']
                and abs(y - mark['y']) < .5 * span['size']):
            return left, text
    return None


def _final_ritardandos(marks, visible, spans, staves, short):
    """Check two ritardandos after the last eighth note of a system."""
    words = [m for m in marks if m['mark'] == 'ritardando']
    if len(words) < 2:
        return {}
    endings = {}
    for i, (top, left, right, space, _, _) in enumerate(staves):
        for word in words:
            x, y = word['x'], word['y']
            if not (right - 3 * space < x < right and top - 4 * space < y < top - .5 * space):
                continue
            for run in visible:
                chars = [c for c in run['chars'] if abs(c[2][1] - y) < .55 * run['size']]
                if ''.join(chr(c[0]) for c in chars).lower() != 'rit.':
                    continue
                start, end = chars[0][2][0], chars[-1][3][2]
                if abs((start + end) / 2 - x) > .2 * space:
                    continue
                lower = {}
                events = list(_events(spans, staves[i], i, short[i], lower_targets=lower,
                                      band=_pitch_band(staves, i), earlier=staves[:i]))
                # An unknown duration can stop the count before the end of the line.
                low, high = _pitch_band(staves, i)
                if (events and events[-1][0] < start and not any(
                        low < b < high and events[-1][0] + space < a < right and chr(code) in _NOTES
                        for s in spans if s['font'] in _READABLE for code, _, (a, b), _ in s['chars'])):
                    endings[i] = word, events, lower
                break
    labels = {}
    for i, (word, events, lower) in endings.items():
        if i + 1 not in endings or len(events) < 2:
            continue
        other, peer, _ = endings[i + 1]
        top, left, _, space, strokes, _ = staves[i]
        bottom = staves[i + 1][0] + 4 * staves[i + 1][3]
        if (abs(word['x'] - other['x']) > space
                or not any(abs(x - left) < space and y <= top + .2 * space and end >= bottom - .2 * space
                           for x, y, end in strokes)):
            continue
        chord, last = events[-2:]
        # The lower voice of the upper staff moves while the other staff holds its chord.
        if (chord[5] != 2 or last[5] != 1 or peer[-1][5] != 2 or chord[2:4] != peer[-1][2:4]
                or abs(chord[0] - peer[-1][0]) > .4 * space or last[2] != chord[2]
                or last[3] != chord[3] + .5 or (round(last[0], 2), round(last[1], 2)) not in lower
                or not last[0] < min(word['x'], other['x']) <= last[0] + 3 * space):
            continue
        for m, voice in ((word, 2), (other, 1)):
            labels[id(m)] = dict(text='rit.', voice=voice, bar=last[2], onset=last[3])
    return labels


def _rit_before_meter(mark, visible, geometry, events):
    """Find the last chord under a ritardando before a new time signature."""
    top, _, _, space, *_ = geometry
    x, y = mark['x'], mark['y']
    # A PDF can store the same word on several staves in one text span.
    for span in visible:
        chars = [c for c in span['chars'] if abs(c[2][1] - y) < 0.55 * span['size']]
        if ''.join(chr(c[0]) for c in chars).lower() != 'rit.':
            continue
        start, end = chars[0][2][0], chars[-1][3][2]
        if abs((start + end) / 2 - x) > 0.2 * space:
            continue
        for current, following in zip(events, events[1:]):
            boundary = following[4]
            if (following[2] != current[2] + 1 or following[3] != 0
                    or not current[0] < start < end < boundary or boundary - end > 3 * space
                    or start - current[0] > 5 * space):
                continue
            # Both numbers must stand between the barline and the next attack.
            digits = [(a, (b - top) / space) for s in visible if s['font'] in _READABLE
                      for code, _, (a, b), _ in s['chars'] if chr(code).isdigit() and boundary < a < following[0]]
            if any(abs(a - b) < 0.5 * space for a, high in digits if abs(high - 1) < 0.25
                   for b, low in digits if abs(low - 3) < 0.25):
                return current
    return None


def _slurred_return(mark, marks, visible, paths, events, space):
    """Find a return to tempo over the first slurred syllable after a faster passage."""
    if len(events) < 2 or events[0][2:4] != (0, 0) or events[1][2] or not 0 < events[1][3] <= 1:
        return False
    x, y = mark['x'], mark['y']
    if not any(m['mark'] == 'quicker' and 8 < (y - m['y']) / space < 28 for m in marks):
        return False
    first, second = events[:2]
    if first[5] != 1 or second[5] != 1 or abs(x - second[0]) > 2.5 * space:
        return False
    left = _phrase_start('a-tempo', x, y, visible, events, space)
    if not first[0] <= left < second[0]:
        return False
    for path in paths:
        if len(path['items']) != 2 or not all(item[0] == 'c' for item in path['items']):
            continue
        x0, top, x1, bottom = path['rect']
        if (abs(x0 - first[0]) < .3 * space and abs(x1 - second[0]) < .3 * space
                and max(first[1], second[1]) < top < max(first[1], second[1]) + 2 * space
                and .3 < (bottom - top) / space < 3):
            return True
    return False


def _tempo_choices(mark, visible, spans, staves, short, images):
    """Identify the attacks on each side of a tempo change in one bar."""
    name, x, y = mark['mark'], mark['x'], mark['y']
    if name not in ('ritardando', 'a-tempo') or not staves:
        return None
    # A PDF can include two copies of a word on different staves in one text span.
    pattern = r'rit\.' if name == 'ritardando' else r'\(a\s+tempo\)'
    words = []
    for span in visible:
        size = span['size']
        row = [c for c in span['chars'] if abs(c[2][1] - y) < .55 * size]
        text = ''.join(chr(c[0]) for c in row)
        if re.fullmatch(pattern, text, re.I) and abs((row[0][2][0] + row[-1][3][2]) / 2 - x) < .1 * size:
            words.append((text, row[0][2][0]))
    if len(words) != 1:
        return None
    rows = sorted((abs((y - g[0]) / g[3] - 2), i) for i, g in enumerate(staves) if g[1] <= x <= g[2])
    if not rows or len(rows) > 1 and rows[1][0] - rows[0][0] < .75:
        return None
    distance, staff = rows[0]
    if not 2.5 < distance < 6.5:
        return None
    geometry = staves[staff]
    top, _, _, space = geometry[:4]
    events = sorted(_events(spans, geometry, staff, short[staff], lower_targets={},
                            band=_pitch_band(staves, staff), earlier=staves[:staff]))
    text, start = words[0]
    # A long return to tempo can align at the opening parenthesis or the center.
    anchor = start if name == 'a-tempo' else x
    for left, right in zip(events, events[1:]):
        if not left[0] < anchor < right[0] or left[2] != right[2] or left[3] >= right[3]:
            continue
        if name == 'a-tempo' and not (anchor - left[0] < 1.5 * space and abs(right[0] - x) < 1.5 * space):
            continue
        # Skip gaps with a printed rest or an unresolved note.
        if any(left[0] + .3 * space < sx < right[0] - .3 * space and top - 4 * space < sy < top + 8 * space
               for sx, sy, _ in _note_positions(spans)):
            continue
        label = {key: mark[key] for key in ('mark', 'x', 'y', 'size') if key in mark}
        index = staff + sum(iy < top for iy in images)
        return dict(label, staff=index, bar=left[2], voice=1, placement='above' if y < top else 'below',
                    text=text, event_choices=[dict(onset=p[3]) for p in (left, right)])
    return None


def assignments(marks: list[dict], spans: list[dict], paths: list[dict], *, notes: bool = False,
                page=None, event_choices: bool = False) -> list[dict]:
    """Use only the printed mark position, size and wording from the supplied labels."""
    visible = [s for s in spans if s['size'] > 0 and s.get('type') != 3 and s.get('opacity') != 0]
    spans, staves = _music_geometry(visible, paths, page)
    short = _short_barlines(staves, spans)
    images = _image_staves(page, staves)
    if notes:
        found = _note_assignments(marks, spans, staves, short, event_choices=event_choices)
        for mark in found:
            mark['staff'] += sum(y < staves[mark['staff']][0] for y in images)
        return found
    found = []
    endings = _final_ritardandos(marks, visible, spans, staves, short)
    for staff, geometry in enumerate(staves):
        top, left, right, space, _, _ = geometry
        index = staff + sum(y < top for y in images)
        events = None
        for mark in marks:
            name, x, y = mark['mark'], mark['x'], mark['y']
            if name == 'repeat' and _ENDING_TITLE.fullmatch(mark.get('text', '')):
                # The heading can be above the clef or immediately to its left.
                above = left <= x <= left + 16 * space and top - 6 * space <= y < top - space
                beside = left - 12 * space < x < left and top <= y <= top + 4 * space
                if above or beside:
                    attacks = _events(spans, geometry, staff, short[staff], band=_pitch_band(staves, staff),
                                      earlier=staves[:staff])
                    first = next(iter(attacks), None)
                    if first and first[2:4] == (0, 0) and x - first[0] < 6 * space:
                        label = {key: mark[key] for key in ('mark', 'x', 'y', 'size', 'text') if key in mark}
                        found.append(dict(label, staff=index, bar=0, onset=0, voice=1, placement='above',
                                          target_x=round(first[0], 2), target_y=round(first[1], 2)))
                continue
            tempo = name in _TEMPO
            later_return = name == 'a-tempo' and index > 0
            if not left - space <= x <= right or not (name in _DYNAMICS or tempo and index == 0
                                                    or later_return or name == 'ritardando'
                                                    or name == 'repeat' and short[staff]):
                continue
            if any(i != staff and abs((y - row[0]) / row[3] - 2) < 6.5 for i, row in enumerate(staves)):
                continue
            if top - (8 if index == 0 else 4.5) * space < y < top - space * 0.45:
                placement = 'above'
            elif not tempo and top + 4.5 * space < y < top + 8.5 * space:
                placement = 'below'
            else:
                continue
            if name == 'ritardando' or later_return:
                if placement == 'above' and id(mark) in endings:
                    label = {k: mark[k] for k in ('mark', 'x', 'y', 'size') if k in mark}
                    found.append(dict(label, staff=index, placement=placement, **endings[id(mark)]))
                    continue
                phrase = _tempo_phrase(mark, visible)
                if placement == 'above' and (phrase or name == 'ritardando'):
                    # Check both voices when a lower note lasts through the upper entrance.
                    attacks = list(_events(spans, geometry, staff, short[staff], lower_targets={},
                                           band=_pitch_band(staves, staff), earlier=staves[:staff]))
                    if phrase:
                        start, text = phrase
                        matches = [e for e in attacks if abs(e[0] - start) < .75 * space]
                        target = matches[0] if len(matches) == 1 and matches[0][3] > 0 else None
                    else:
                        text = 'rit.'
                        target = _rit_before_meter(mark, visible, geometry, attacks)
                    if target:
                        nx, ny, bar, onset, _, _ = target
                        label = {key: mark[key] for key in ('mark', 'x', 'y', 'size') if key in mark}
                        found.append(dict(label, text=text, staff=index, bar=bar, onset=onset, voice=1,
                                          placement=placement, target_x=round(nx, 2), target_y=round(ny, 2)))
                        continue
                if name == 'ritardando':
                    continue
            if events is None:
                events = list(_events(spans, geometry, staff, short[staff], band=_pitch_band(staves, staff),
                                      earlier=staves[:staff]))
            if name == 'repeat':
                count = _count_before_division(mark, visible, events, short[staff], space)
                if count and placement == 'above':
                    nx, ny, bar, onset, _, _ = count
                    label = {key: mark[key] for key in ('mark', 'x', 'y', 'size', 'text') if key in mark}
                    found.append(dict(label, staff=index, bar=bar, onset=onset, voice=1, placement=placement,
                                      target_x=round(nx, 2), target_y=round(ny, 2)))
                continue
            if later_return and not _slurred_return(mark, marks, visible, paths, events, space):
                continue
            number = _numbered_level(x, y, visible) if name in _LEVELS else None
            x = _phrase_start(name, x, y, visible, events, space)
            aligned = [(nx, ny, bar, t) for nx, ny, bar, t, start, _ in events
                       if abs(nx - x) <= (0.6 if tempo else 1.35) * space
                       or (t == 0 and x < nx and (bar == 0 or (name in _LEVELS and start < x)))]
            if name == 'a-tempo' and x < mark['x']:
                # A return to tempo starts at the first syllable after the held note.
                starts = [(a, b, j, t) for previous, (a, b, j, t, _, _) in zip(events, events[1:])
                          if j == previous[2] and t - previous[3] >= 2 and abs(x - a) < 2 * space]
                if len(starts) == 1:
                    aligned = starts
            heading = (tempo and name not in ('metronome', 'a-tempo') and events
                       and abs(events[0][0] - x) < 4 * space
                       and any(other['mark'] == 'metronome' and abs(other['y'] - y) < space
                               and left < other['x'] < min(x, events[0][0]) for other in marks))
            if number or heading or later_return:
                aligned = [(nx, ny, bar, t) for nx, ny, bar, t, _, _ in events if bar == t == 0]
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
            if number:
                anchor['pass_number'] = number
            if name in _WEDGES:
                ends = [(b, t, count) for x2, _, b, t, _, count in events
                        if 'x2' in mark and abs(x2 - mark['x2']) < 0.8 * space]
                if len(ends) != 1 or ends[0][:2] <= (bar, onset):
                    continue
                # A single head at the tip can precede the intended level on the next note.
                if ends[0][2] == 1 and any(
                        level['mark'] in _LEVELS and 0 < level['x'] - mark['x2'] < 6 * space
                        and abs(level['y'] - y) < 1.5 * space for level in marks):
                    continue
                anchor.update(x2=mark['x2'], end_bar=ends[0][0], end_onset=ends[0][1])
            found.append(dict(anchor, staff=index, bar=bar, onset=onset, voice=1, placement=placement,
                              target_x=round(nx, 2), target_y=round(ny, 2)))
    if event_choices:
        assigned = {(m['mark'], m['x'], m['y']) for m in found}
        for mark in marks:
            if (mark['mark'], mark['x'], mark['y']) in assigned:
                continue
            if choice := _tempo_choices(mark, visible, spans, staves, short, images):
                found.append(choice)
    return found


def main() -> int:
    import pymupdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions', type=Path)
    parser.add_argument('--event-choices', action='store_true', help='Include uncertain events as separate choices.')
    parser.add_argument('--notes', action='store_true', help='Check the timing of marks on notes.')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    counts = Counter()
    kinds = _NOTE_MARKS if args.notes else _DYNAMICS | _TEMPO | {'ritardando', 'repeat'}
    with args.positions.open() as src, args.out.open('x') as dst:
        for line in src:
            row = json.loads(line)
            labels = [m for m in row['marks'] if m['mark'] in kinds]
            if not labels:
                continue
            counts['candidate_pages'] += 1
            with pymupdf.open(row['pdf']) as doc:
                page = doc[row['page'] - 1]
                paths = page.get_cdrawings()
                if not paths:
                    continue
                marks = assignments(labels, _visible_spans(page), paths, notes=args.notes, page=page,
                                    event_choices=args.event_choices)
            if marks:
                exact = [m for m in marks if 'event_choices' not in m]
                if exact:
                    counts['assigned_pages'] += 1
                    counts['assigned'] += len(exact)
                    counts['later'] += sum(m['bar'] > 0 or m['onset'] > 0 for m in exact)
                if len(marks) > len(exact):
                    counts['choices'] += len(marks) - len(exact)
                print(json.dumps(dict(pdf=row['pdf'], page=row['page'], coverage='partial', marks=marks)), file=dst)
    print(json.dumps(counts))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
