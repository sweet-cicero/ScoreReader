"""Read key signatures after clefs from the PDF signs in bench.markings_reference.

Require a printed clef and a complete sequence of pitch letters in key order.
Count unresolved signs separately. Keep the printed coordinates for a visual check.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from bench.accidental_reference import _anchors, _BOTTOM_LINE_CLEFS, _pitch, _staff_lines
from bench.markings_reference import _ARROWS, _visible_spans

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


def key_labels(signs, page) -> tuple[list, Counter]:
    """Locate each sign relative to an independent PDF clef and staff."""
    glyphs, clefs = _anchors(_visible_spans(page))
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
    return _signatures(printed, clefs, heads, skipped, staves), skipped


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
            for line in src:
                row = json.loads(line)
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
