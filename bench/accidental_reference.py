"""Find printed pitches for local accidentals without using the score reader.

Provide an independent JSON Lines reference from bench.markings_reference.
Use the visible accidental and the target head as separate PDF anchors.
Do not infer pitch from a reader result or an export.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from bench.markings_reference import _FONTS, _glyph, _subset_fonts, _visible_spans

_ALTERS = {'flat': -1, 'sharp': 1, 'natural': 0}
_NAMES = 'CDEFGAB'


def _anchors(spans: list[dict]):
    """Collect visible signs, heads and the reference line of each clef."""
    aliases = _subset_fonts(spans)
    glyphs, clefs = {}, []
    for run in spans:
        name, size = run['font'], run['size']
        font = aliases.get((name, round(size, 1)), aliases.get(name, name))
        if font not in _FONTS or size <= 0 or run.get('type') == 3 or run.get('opacity') == 0:
            continue
        for code, _, (x, y), box in run['chars']:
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
                clefs.append((x, y, size, pitch, font))
            elif kind == 'head' or kind in _ALTERS:
                glyphs[kind, round(x, 2), round(y, 2)] = (x, y, size, font)
    return glyphs, clefs


def _pitch(head, clefs):
    """Use the staff height in the clef font. One diatonic step is one eighth of that height."""
    x, y, size, font = head
    choices = []
    for cx, cy, height, pitch, face in clefs:
        if x <= cx or not 0.90 < size / height < 1.10 or font != face:
            continue
        staff_center = cy + (0.25 if pitch == 'F3' else -0.25) * height
        if abs(y - staff_center) > height:
            continue
        offset = (cy - y) * 8 / height
        if abs(offset - round(offset)) > 0.15:
            continue
        index = _NAMES.index(pitch[0]) + round(offset)
        octave, step = divmod(index, 7)
        choices.append((_NAMES[step], int(pitch[1]) + octave, pitch, round(cy, 2)))
    return choices[0] if len(choices) == 1 else None


def pitch_labels(marks: list[dict], spans: list[dict]) -> tuple[list, Counter]:
    """Confirm each local sign and notehead against the original PDF."""
    glyphs, clefs = _anchors(spans)
    labels = []
    skipped = Counter()
    for m in marks:
        name = m['mark']
        if name not in _ALTERS or m.get('ison') or m.get('editorial'):
            continue
        head = glyphs.get(('head', m.get('target_x'), m.get('target_y')))
        sign = glyphs.get((name, m['x'], m['y']))
        if not head or not sign:
            skipped['missing_anchor'] += 1
            continue
        if not (0 < head[0] - sign[0] < 1.5 * head[2] and abs(head[1] - sign[1]) < 0.055 * head[2]):
            skipped['uncertain_alignment'] += 1
            continue
        pitch = _pitch(head, clefs)
        if not pitch:
            skipped['uncertain_clef'] += 1
            continue
        step, octave, clef, line = pitch
        labels.append(dict(mark=name, x=m['x'], y=m['y'], target_x=m['target_x'], target_y=m['target_y'],
                           step=step, octave=octave, alter=_ALTERS[name], clef_pitch=clef,
                           clef_y=line, size=round(head[2], 2)))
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
            marks = [m for m in row['marks'] if m['mark'] in _ALTERS and not m.get('ison') and not m.get('editorial')]
            if not marks:
                continue
            if path != current:
                if doc is not None:
                    doc.close()
                doc = pymupdf.open(path)
                current = path
            page = doc[row['page'] - 1]
            labels, skipped = pitch_labels(marks, _visible_spans(page))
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
