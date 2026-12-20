"""Find printed pitches for local accidentals without using the score reader.

Provide an independent JSON Lines reference from bench.markings_reference.
Use the visible accidental and the target head as separate PDF anchors.
Do not infer pitch from a reader result or an export.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from bench.markings_reference import _ARROWS, _FONTS, _ISON_SIGNS, _glyph, _subset_fonts, _visible_spans

_ALTERS = {'flat': -1, 'sharp': 1, 'natural': 0}
# The arrow gives a tuning direction. The base sign sets the semitone in both formats.
_ALTERS.update({name: _ALTERS[base] for name, base in _ARROWS.items()})
_NAMES = 'CDEFGAB'
_BOTTOM_LINE_CLEFS = {'NWC2STDA', 'Vivo', 'Sonata'}


def _anchors(spans: list[dict], *, tenor_patterns=None):
    """Collect visible signs, heads and the reference line of each clef."""
    aliases = _subset_fonts(spans)
    glyphs, clefs = {}, []
    tenors, octave_marks = [], []
    for run in spans:
        name, size = run['font'], run['size']
        font = aliases.get((name, round(size, 1)), aliases.get(name, name))
        if size <= 0 or run.get('type') == 3 or run.get('opacity') == 0:
            continue
        if font not in _FONTS:
            text = ''.join(chr(item[0]) for item in run['chars']).strip().lower()
            if text in ('t.', 'ten.', 'tenor', 'tenors') or (text == 't' and run['chars'][0][0] == ord('T')):
                tenors.append(run['chars'][0][2])
            continue
        for code, _, (x, y), box in run['chars']:
            if font == 'NWC2STDA' and code == ord('M'):
                octave_marks.append((x, y))
            kind = _glyph(font, code, (box[2] - box[0]) / size)
            if not kind:
                continue
            x = (x + box[2]) / 2
            if kind in ('treble', 'bass'):
                # A G clef encircles G4. A bass clef puts two dots around F3.
                if kind == 'bass':
                    pitch = 'F3'
                else:
                    pitch = 'G3' if code in (0xe052, 0xf056, ord('V')) else 'G4'
                # Anastasia places its clef and five-line glyph on the bottom staff line.
                if font == 'Anastasia':
                    y -= size * (0.75 if pitch == 'F3' else 0.25)
                clefs.append((x, y, size, pitch, font))
            elif kind == 'head' or kind in _ALTERS:
                glyphs[kind, round(x, 2), round(y, 2)] = (x, y, size, font)
    # A tenor sings the written treble pitch one octave lower. Require a printed cue.
    labeled = set()
    for i, (x, y, size, pitch, font) in enumerate(clefs):
        tenor = any(0 < x - a < 5 * size and abs(y - b) < 0.80 * size for a, b in tenors)
        octave = any(abs(x - a) < 0.2 * size and 0.4 < (b - y) / size < 0.6 for a, b in octave_marks)
        if pitch == 'G4' and (tenor or octave):
            clefs[i] = (x, y, size, 'G3', font)
            if tenor:
                labeled.add(i)
    if labeled or tenor_patterns:
        _repeat_tenor(clefs, labeled, tenor_patterns if tenor_patterns is not None else [])
    return glyphs, clefs


def _repeat_tenor(clefs, labeled, patterns):
    """Apply a printed tenor name to later systems with the same three staff positions."""
    order = sorted(range(len(clefs)), key=lambda i: clefs[i][1])
    for upper, middle, lower in zip(order, order[1:], order[2:]):
        x, y, em, pitch, font = clefs[middle]
        top, bottom = clefs[upper], clefs[lower]
        if top[3] != 'G4' or pitch not in ('G4', 'G3') or bottom[3] != 'F3':
            continue
        if any(abs(c[0] - x) > em or abs(c[2] - em) > 0.05 * em or c[4] != font for c in (top, bottom)):
            continue
        above, below = (y - top[1]) / em, (bottom[1] - y) / em
        if middle in labeled:
            patterns.append((above, below))
        elif any(abs(a - above) < 0.1 and abs(b - below) < 0.1 for a, b in patterns):
            clefs[middle] = (x, y, em, 'G3', font)


def _staff_lines(drawings):
    """Find five equally spaced PDF lines with the same two horizontal limits."""
    lines = defaultdict(set)
    for path in drawings:
        for item in path['items']:
            if item[0] == 'l':
                (left, top), (right, bottom) = item[1:3]
            elif item[0] == 're':
                left, top, right, bottom = item[1]
            else:
                continue
            if abs(right - left) > 50 and abs(top - bottom) < 1.25:
                limits = tuple(sorted((round(left, 1), round(right, 1))))
                lines[limits].add(round((top + bottom) / 2, 2))
    for (left, right), rows in lines.items():
        # Some PDF writers draw the two edges of each thick staff line.
        bands = []
        for y in sorted(rows):
            if bands and y - bands[-1][0] <= 1:
                bands[-1].append(y)
            else:
                bands.append([y])
        ys = [(band[0] + band[-1]) / 2 for band in bands]
        for start in range(len(ys) - 4):
            staff = ys[start:start + 5]
            gap = (staff[4] - staff[0]) / 4
            if gap > 2 and all(abs(y - staff[0] - i * gap) < 0.08 * gap for i, y in enumerate(staff)):
                yield left, right, staff


def _pitch(head, clefs, staves=(), *, small=False):
    """Use one eighth of the staff height for each diatonic step."""
    x, y, size, font = head
    # A PDF can paint the same clef once for each voice.
    choices = set()
    for cx, cy, em, pitch, face in clefs:
        # A grace note can have a smaller head than the other notes on this staff.
        same_size = 0.45 <= size / em <= 0.90 if small else 0.90 < size / em < 1.20
        if x <= cx or not same_size:
            continue
        # A score can use a Maestro clef and Petrucci heads on one staff.
        # Require the printed lines when the fonts differ or have a different scale.
        if font != face and {face, font} != {'Maestro', 'Petrucci'}:
            continue
        line = 1 if pitch == 'F3' else 3
        anchor = 4 if face in _BOTTOM_LINE_CLEFS else line
        rows = [s for left, right, s in staves if left <= cx < x <= right
                and abs(s[anchor] - cy) < 0.06 * em]
        if len(rows) == 1:
            # PDF coordinates can have coarse rounding. Use the outer lines to measure the internal lines.
            height = rows[0][4] - rows[0][0]
            cy = rows[0][0] + line * height / 4
        elif rows or size / em >= 1.10 or font != face or face == 'Petrucci' or face in _BOTTOM_LINE_CLEFS:
            continue
        else:
            height = em
        staff_center = cy + (0.25 if pitch == 'F3' else -0.25) * height
        # Include three ledger lines. Allow rounding at the last line.
        if abs(y - staff_center) > 1.27 * height:
            continue
        offset = (cy - y) * 8 / height
        if abs(offset - round(offset)) > 0.15:
            # A rounded internal line can be a better anchor than the outer lines.
            # Require both measurements to give the same pitch.
            if not rows or abs(offset - round(offset)) > 0.25:
                continue
            cy = rows[0][line]
            if abs((cy - y) * 8 / height - round(offset)) > 0.15:
                continue
        index = _NAMES.index(pitch[0]) + round(offset)
        octave, step = divmod(index, 7)
        choices.add((_NAMES[step], int(pitch[1]) + octave, pitch, round(cy, 2)))
    return choices.pop() if len(choices) == 1 else None


def _ison_label(mark, spans, clefs):
    """Read a pitch letter and its sign above the chant staff."""
    x, y, size = mark['x'], mark['y'], mark['size']
    letters, signs = [], []
    for span in spans:
        if span['size'] <= 0 or span.get('type') == 3 or span.get('opacity') == 0:
            continue
        font = span['font']
        for code, _, (left, base), box in span['chars']:
            if abs(left - x) > size or abs(base - y) > size:
                continue
            if font in _FONTS:
                sign = _glyph(font, code, (box[2] - box[0]) / span['size'])
            else:
                sign = _ISON_SIGNS.get(chr(code))
                if (chr(code) in _NAMES and abs(span['size'] - size) < 0.02 * size
                        and abs(base - y - 0.33 * size) < 0.02 * size):
                    letters.append((left, base, box[2], chr(code)))
            if sign == mark['mark']:
                signs.append((left, base, box[2]))
    steps = {letter for left, base, right, letter in letters for a, b, end in signs
             if abs(right - a) <= 0.15 * size and -0.05 * size <= base - b <= 0.45 * size
             and abs(x - (left + end) / 2) < 0.02 * size}
    # Require one staff below the cue. The clef gives the octave for an unshifted pitch name.
    staff = {(pitch, round(cy, 2)) for cx, cy, em, pitch, _ in clefs
             if cx < x and 0.7 * em <= cy - y <= 2 * em}
    if len(steps) != 1 or len(staff) != 1:
        return None
    clef, line = staff.pop()
    return dict(mark=mark['mark'], x=x, y=y, target_x=x, target_y=y, size=size, ison=True,
                step=steps.pop(), octave=int(clef[1]), alter=_ALTERS[mark['mark']], clef_pitch=clef, clef_y=line)


def pitch_labels(marks: list[dict], spans: list[dict], page=None) -> tuple[list, Counter]:
    """Confirm each local sign and notehead against the original PDF."""
    glyphs, clefs = _anchors(spans)
    order = [c[3] for c in sorted(clefs, key=lambda c: c[1])]
    if page is not None and page.number and any(order[i:i + 3] == ['G4', 'G4', 'F3'] for i in range(len(order))):
        # Some scores print the tenor name only at the start of the first page.
        patterns = []
        _anchors(_visible_spans(page.parent[0]), tenor_patterns=patterns)
        if patterns:
            _repeat_tenor(clefs, set(), patterns)
    staves = ()
    if page is not None:
        staves = list(_staff_lines(page.get_cdrawings()))
    labels = []
    skipped = Counter()
    for m in marks:
        name = m['mark']
        if name not in _ALTERS or m.get('editorial'):
            continue
        if m.get('ison'):
            if not all(field in m for field in ('x', 'y', 'size')):
                continue
            label = _ison_label(m, spans, clefs)
            if label:
                labels.append(label)
            else:
                skipped['uncertain_ison'] += 1
            continue
        head = glyphs.get(('head', m.get('target_x'), m.get('target_y')))
        sign = glyphs.get((name, m['x'], m['y']))
        if not head or not sign:
            skipped['missing_anchor'] += 1
            continue
        distance = abs(head[1] - sign[1])
        # A displaced natural can sit between two pitch levels. Reject competing noteheads.
        conflict = distance >= 0.055 * head[2] and any(
            kind == 'head' and other != head and sign[0] < other[0] < head[0] + 0.3 * head[2]
            and abs(other[1] - sign[1]) <= distance for (kind, _, _), other in glyphs.items())
        # The arrow shifts the baseline of some EngraverFontExtras signs.
        limit = 0.10 if name in _ARROWS else 0.075
        if not (0 < head[0] - sign[0] < 1.5 * head[2] and distance < limit * head[2]) or conflict:
            skipped['uncertain_alignment'] += 1
            continue
        pitch = _pitch(head, clefs, staves)
        small = False
        if not pitch:
            pitch = _pitch(head, clefs, staves, small=True)
            small = bool(pitch)
        if not pitch:
            skipped['uncertain_clef'] += 1
            continue
        step, octave, clef, line = pitch
        labels.append(dict(mark=name, x=m['x'], y=m['y'], target_x=m['target_x'], target_y=m['target_y'],
                           step=step, octave=octave, alter=_ALTERS[name], clef_pitch=clef,
                           clef_y=line, size=round(head[2], 2)))
        if small:
            labels[-1]['small_head'] = True
    return labels, skipped


def main():
    import pymupdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    counts = Counter()
    current = doc = None
    with args.reference.open() as src, args.out.open('x') as dst:
        for line in src:
            row = json.loads(line)
            path = row['pdf']
            marks = [m for m in row['marks'] if m['mark'] in _ALTERS and not m.get('editorial')]
            if not marks:
                continue
            if path != current:
                if doc is not None:
                    doc.close()
                doc = pymupdf.open(path)
                current = path
            page = doc[row['page'] - 1]
            labels, skipped = pitch_labels(marks, _visible_spans(page), page)
            counts.update(skipped)
            counts.update(pages=1, candidates=len(marks), confirmed=len(labels))
            print(json.dumps(dict(pdf=path, page=row['page'], labels=labels, skipped=skipped)), file=dst)
            if counts['pages'] % 1000 == 0:
                print(json.dumps(counts), flush=True)
    if doc is not None:
        doc.close()
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
