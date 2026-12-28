"""Read printed signatures after clefs and barlines from the PDF signs in bench.markings_reference.

Require a printed clef and a complete sequence of pitch letters in key order.
Count unresolved signs separately. Keep the printed coordinates for a visual check.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from bench import reserved_pages
from bench.accidental_reference import _anchors, _BOTTOM_LINE_CLEFS, _pitch, _staff_lines
from bench.markings_reference import _ARROWS, _bar_lines, _visible_spans

_ORDER = {'sharp': 'FCGDAEB', 'flat': 'BEADGCF'}


def _line_pitch(glyph, clefs, staves):
    """Use the printed middle line to check a rounded glyph position or an arrow."""
    x, y, size, font = glyph
    arrow = font == 'EngraverFontExtras'
    choices = set()
    for cx, cy, em, pitch, face in clefs:
        if not arrow and font != face:
            continue
        if not 0 < x - cx < 1.35 * size or not 0.8 < size / em < 1.3:
            continue
        line = 1 if pitch == 'F3' else 3
        for left, right, rows in staves:
            if not (left <= cx < x <= right) or abs(rows[line] - cy) > 0.06 * em or abs(rows[2] - y) > 0.75 * em:
                continue
            offset = 2 * (line - 2) + (rows[2] - y) * 8 / (rows[4] - rows[0])
            if abs(offset - round(offset)) >= (0.49 if arrow else 0.25):
                continue
            octave, index = divmod('CDEFGAB'.index(pitch[0]) + round(offset), 7)
            choices.add(('CDEFGAB'[index], int(pitch[1]) + octave, pitch, cy))
    return choices.pop() if len(choices) == 1 else None


def _separate_columns(staff, x, center, height, lines):
    def limits(cx, cy):
        return [(a, b) for a, b, rows in lines if a <= cx <= b and abs(rows[2] - cy) < 0.1 * height]

    left = limits(staff[0], staff[2])
    right = limits(x, center)
    return bool(left and right) and max(b for _, b in left) < min(a for a, _ in right)


def _signatures(signs, clefs, heads, skipped: Counter, lines=()) -> list[dict]:
    staves = []
    for x, y, size, pitch, font in sorted(clefs):
        if font in _BOTTOM_LINE_CLEFS:
            # The font can be taller than the staff. Find the bottom line at the clef.
            bands = [rows for left, right, rows in lines if left <= x <= right and abs(y - rows[4]) < 0.06 * size]
            if len(bands) == 1:
                size = bands[0][4] - bands[0][0]
                y = bands[0][4]
            y -= size * (0.75 if pitch == 'F3' else 0.25)
        center = y + (0.25 if pitch == 'F3' else -0.25) * size
        # A PDF can print one clef per voice. Only the first clef starts the staff.
        if not any(abs(staff[2] - center) < 0.45 * size and not _separate_columns(staff, x, center, size, lines)
                   for staff in staves):
            staves.append((x, y, center, size, pitch))

    groups = defaultdict(list)
    for sign in signs:
        _, x, y, size, note = sign
        candidates = []
        for staff in staves:
            left, line, center, height, clef = staff
            if not 0.16 * size < x - left < 4 * size or abs(center - y) > 0.85 * height:
                continue
            if note is None or (note[2] == clef and abs(note[3] - line) < 0.07 * height):
                candidates.append(staff)
        if len(candidates) == 1:
            groups[candidates[0]].append(sign)
        else:
            skipped['no_unique_clef'] += 1

    labels = []
    for (left, line, center, height, clef), row in sorted(groups.items(), key=lambda pair: pair[0][2]):
        start = []
        for sign in sorted(row, key=lambda item: item[1]):
            # A later change of key needs a separate measure reference.
            if sign[1] - (start[-1][1] if start else left) > (0.49 if start else 1.35) * height:
                break
            start.append(sign)
        if len(start) < len(row):
            skipped['after_start'] += len(row) - len(start)
        if not start:
            continue
        distinct = []
        for sign in start:
            if any(s[0] == sign[0] and s[4] == sign[4] and abs(s[1] - sign[1]) < 0.01 * height
                   and abs(s[2] - sign[2]) < 0.01 * height for s in distinct):
                skipped['overprint'] += 1
            else:
                distinct.append(sign)
        start = distinct
        kind = start[0][0]
        single_arrow = kind in _ARROWS and len(start) == 1
        if (kind not in _ORDER and not single_arrow) or any(s[0] != kind or s[4] is None for s in start):
            skipped['uncertain_sequence'] += len(start)
            continue
        letters = ''.join(s[4][0] for s in start)
        if not single_arrow and not _ORDER[kind].startswith(letters):
            skipped['unexpected_order'] += len(start)
            continue
        if any(left < x < start[-1][1] and abs(y - center) < 0.94 * height and 0.8 * height < size < 1.25 * height
               for x, y, size in heads):
            skipped['after_note'] += len(start)
            continue
        base = _ARROWS.get(kind, kind)
        fifths = len(start) if base == 'sharp' else -len(start)
        if single_arrow and not _ORDER[base].startswith(letters):
            # An arrow on A alone does not specify the ordinary one-flat key.
            fifths = 0
        labels.append(dict(x=round(left, 2), center=round(center, 2), height=round(height, 2), clef=clef,
                           fifths=fifths, signs=[[s[0], s[1], s[2]] for s in start]))
        if single_arrow:
            labels[-1]['key_accidentals'] = {letters: kind}
    return labels


def _short_staff(sign, clefs, lines, bars):
    """Find a short opening with a double bar and a single clef type on the later staves."""
    _, x, y, size, _ = sign
    rows = [r for a, z, r in lines if a < x < min(z, a + 1.4 * size) and abs(r[2] - y) < .78 * size]
    if len(rows) != 1:
        return None
    row, = rows
    choices = {pitch for _, cy, height, pitch, _ in clefs if cy > row[4] and .92 < size / height < 1.1}
    strokes = [u for u, top, bottom in bars if 0 < x - u < .95 * size and top <= row[2] <= bottom
               and bottom - top > .7 * size]
    if len(choices) != 1 or not any(.05 * size < b - a < .25 * size for a in strokes for b in strokes):
        return None
    clef, = choices
    line = row[1 if clef == 'F3' else 3]
    delta = (line - y) * 8 / (row[4] - row[0])
    if abs(delta - round(delta)) > .2:
        return None
    octaves, step = divmod('CDEFGAB'.index(clef[0]) + round(delta), 7)
    return 'CDEFGAB'[step], int(clef[1]) + octaves, clef, line


def _series(sequence):
    """Require consecutive naturals, then the printed order of the new key."""
    cancel = []
    for sign in sequence:
        if sign[0] != 'natural':
            break
        cancel.append(list(sign[4][:2]))
    new = sequence[len(cancel):]
    fifths = 0
    if new:
        kind = new[0][0]
        if kind not in _ORDER or any(s[0] != kind for s in new):
            return None
        if not _ORDER[kind].startswith(''.join(s[4][0] for s in new)):
            return None
        fifths = len(new) if kind == 'sharp' else -len(new)
    if cancel:
        letters = ''.join(step for step, octave in cancel)
        if not (any(order.startswith(letters) for order in _ORDER.values())
                or (new and _ORDER[new[0][0]][len(new):].startswith(letters))):
            return None
    return fifths, cancel


def _other_signatures(signs, clefs, heads, lines, bars):
    """Separate a later change from a preview. Keep a change before a silent measure."""
    rows = defaultdict(list)
    for sign in signs:
        note = sign[4] or _short_staff(sign, clefs, lines, bars)
        if note:
            rows[note[2], note[3]].append((*sign[:4], note))
    labels = []
    for (clef, anchor), signs in rows.items():
        groups = []
        for sign in sorted(signs, key=lambda s: s[1]):
            if not groups or sign[1] - groups[-1][-1][1] > .68 * sign[3]:
                groups.append([])
            groups[-1].append(sign)
        for sequence in groups:
            data = _series(sequence)
            if data is None:
                continue
            fifths, cancel = data
            _, x, _, size, _ = sequence[0]
            end = sequence[-1][1]
            center = anchor + (.25 if clef == 'F3' else -.25) * size
            bands = [(a, b, r) for a, b, r in lines if a <= x <= b and abs(r[2] - center) < .1 * size]
            left = min((a for a, _, _ in bands), default=0)
            right = max((b for _, b, _ in bands), default=None)
            if bands:
                center = bands[0][2][2]
                # A barline can split the five paths. Join touching sections only.
                aligned = sorted((a, b) for a, b, r in lines if abs(r[2] - center) < .05 * size)
                for a, b in reversed(aligned):
                    if a < left <= b + .01 * size:
                        left = a
                for a, b in aligned:
                    if a - .01 * size <= right < b:
                        right = b
            near = [cx for cx, cy, _, kind, _ in clefs if kind == clef and left <= cx < x
                    and abs(cy - anchor) < .1 * size]
            close = near and x - max(near) < 1.35 * size
            at_bar = any(0 < x - u < .5 * size and top <= center <= bottom and bottom - top > .65 * size
                         for u, top, bottom in bars)
            if close and cancel:
                stage = 'opening'
            elif not near and at_bar and len(sequence) >= 2 and x - left < 1.35 * size:
                stage = 'opening'
            elif at_bar and near:
                later = any(end < u and (right is None or u < right) and abs(v - center) < 1.03 * size
                            and .75 * size < height < 1.25 * size for u, v, height in heads)
                stage = 'change' if later or (right and right - end > 1.5 * size) else 'courtesy'
            else:
                continue
            label = dict(x=x, center=round(center, 2), height=round(size, 2), clef=clef, stage=stage,
                         fifths=fifths, signs=[list(s[:3]) for s in sequence])
            if cancel:
                label['key_cancel'] = cancel
            labels.append(label)
    return sorted(labels, key=lambda label: (label['center'], label['x']))


def key_labels(signs, page) -> tuple[list, Counter]:
    """Locate each sign relative to an independent PDF clef and staff."""
    spans = _visible_spans(page)
    glyphs, clefs = _anchors(spans)
    staves = list(_staff_lines(page.get_cdrawings()))
    heads = [(x, y, size) for (kind, x, y), (_, _, size, _) in glyphs.items() if kind == 'head']
    printed = []
    for sign in signs:
        key = sign['mark'], sign['x'], sign['y']
        glyph = glyphs.get(key)
        note = _pitch(glyph, clefs, staves) if glyph else None
        if glyph and note is None:
            note = _line_pitch(glyph, clefs, staves)
        printed.append((*key, sign['size'], note))
    skipped = Counter()
    labels = _signatures(printed, clefs, heads, skipped, staves)
    if sum(skipped.values()) > skipped['overprint']:
        used = Counter(tuple(s) for label in labels for s in label['signs'])
        remaining = []
        for sign in printed:
            if used[sign[:3]]:
                used[sign[:3]] -= 1
            elif not any(k == sign[0] and abs(x - sign[1]) < .01 * sign[3] and abs(y - sign[2]) < .01 * sign[3]
                         for k, x, y in used):
                remaining.append(sign)
        extra = _other_signatures(remaining, clefs, heads, staves, list(_bar_lines(page, spans)))
        if extra:
            labels.extend(extra)
            found = sum(len(label['signs']) for label in extra)
            overprint = sum(skipped.values()) - len(remaining)
            skipped = +Counter(overprint=overprint, unresolved=len(remaining) - found)
    return labels, skipped


def main() -> int:
    import pymupdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='JSON Lines from bench.markings_reference.')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    counts = Counter()
    doc = None
    try:
        with args.reference.open(encoding='utf-8') as src, args.output.open('x', encoding='utf-8') as dst:
            for row in reserved_pages.eligible(map(json.loads, src)):
                if 'error' in row:
                    counts['errors'] += 1
                    continue
                signs = row['key_accidentals']
                if not signs:
                    continue
                path, number = row['pdf'], row['page']
                if doc is None or doc.name != path:
                    if doc is not None:
                        doc.close()
                    doc = pymupdf.open(path)
                labels, skipped = key_labels(signs, doc[number - 1])
                counts.update(pages=1, signs=len(signs), signatures=len(labels), skipped=sum(skipped.values()))
                print(json.dumps(dict(pdf=path, page=number, labels=labels, skipped=skipped)), file=dst)
    finally:
        if doc is not None:
            doc.close()
    print(json.dumps(counts))
    return int(bool(counts['errors'] or not counts['signatures']))


if __name__ == '__main__':
    raise SystemExit(main())
