"""Check the printed target neume or final release of each labeled agogi."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

from bench.byz_tempo_reference import _font, _MARTYRIA, _neanes
from bench.compare_markings import _distance
from bench.markings_reference import _visible_spans


# The embedded EZ Psaltica IDs identify the printed quantity neumes.
# The reader uses the character map. Duration signs and pitch letters are separate glyphs.
_QUANTITIES = {
    5, 6, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 30, 39, 40, 47, 48, 49,
    51, 52, 53, 54, 55, 56, 58, 70, 71, 72, 73, 76, 98, 103, 104,
}
# Neanes embeds the quantity signs before the qualitative signs.
_NEANES_QUANTITIES = {3, 4, 5, 6, 7, 8, 9, 10, 19, 20, 26, 28, 29, 30, 31, 32,
                      41, 42, 43, 44, 45, 46, 56, 58, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78}


def melody_rows(spans: list[dict], size: float) -> list[list[tuple]]:
    """Find the rows of printed neumes without using the reader's staff or note data."""
    boxes = set()
    modes, scales, pitches = [], [], []
    for span in spans:
        if span.get('type') == 3 or not span.get('opacity', 1):
            continue
        font = _font(span['font'])
        for code, gid, origin, box in span['chars']:
            if code in (32, 0xf020):
                continue
            if _neanes(font):
                printed = (box[0], origin[1] - (box[3] - box[1]), box[2], origin[1])
                quantity = 0xe000 <= code <= 0xe08b and gid in _NEANES_QUANTITIES
                # The combined yporroi and gorgon use a separate Type 3 glyph.
                if (quantity or (code, gid) == (0xf009, 132)) and box[2] > box[0]:
                    boxes.add(printed)
                elif code == 0xe2f1 and gid == 113:
                    # The Neanes mode heading can end with one quantity sign.
                    modes.append(printed)
            elif font == 'EZPsaltica' and gid in _QUANTITIES and box[2] > box[0]:
                boxes.add(tuple(box))
            elif font == 'EZPsaltica' and gid in _MARTYRIA:
                pitches.append(box)
            elif font == 'EZSpecialII' and gid == 35:
                modes.append(box)
            elif font == 'EZSpecialII' and gid == 57 and box[2] > box[0]:
                # The ison on an oligon starts a new note.
                boxes.add(tuple(box))
            elif font == 'EZFthora':
                scales.append(box)
    rows = []
    for box in sorted(boxes, key=lambda b: b[1]):
        if not rows or box[1] - rows[-1][0][1] > size / 2:
            rows.append([])
        rows[-1].append(box)
    if rows and len(rows[0]) == 1:
        # A single neume can finish a syllable. Exclude only a mode indication or small pitch cue.
        left, top, right, bottom = rows[0][0]
        mode = any(abs(y - top) <= size / 2 and x <= left for x, y, _, _ in modes)
        scale = any(abs(y - top) <= size / 2 and left <= x <= right for x, y, _, _ in scales)
        pitch = any(abs(y - top) <= size / 2 and x > right and h - y > 1.25 * (bottom - top)
                    for x, y, _, h in pitches)
        if mode or (scale and pitch):
            rows.pop(0)
    return [sorted(row) for row in rows]


def _target(rows: list[list[tuple]], sign: dict):
    for index, row in enumerate(rows):
        for box in row:
            left, top, _, bottom = box
            if top > sign['y'] or (sign['y'] <= bottom + sign['size'] / 4 and left > sign['x']):
                return index, box
    return None


def check(rows: list[list[tuple]], labels: list[dict], result: dict, scale: float = 1.0) -> list[dict]:
    """Check the first note in the target neume. A compound neume can have several notes."""
    notes = [n for n in result['notes'] if not n.get('ison')]
    staves = sorted({n['staff'] for n in notes})
    marks = [m for m in result['markings'] if m['mark'].startswith('agogi-')]
    checks = []
    for sign in labels:
        target = _target(rows, sign)
        entry = dict(label=sign, target=target)
        checks.append(entry)
        options = [i for i, m in enumerate(marks) if _distance(sign, m, False) <= 1]
        if len(options) != 1:
            entry['status'] = 'ambiguous' if options else 'missing'
            continue
        actual = marks.pop(options[0])
        entry['actual'] = actual
        if not rows or len(rows) != len(staves):
            entry['status'] = 'row_mismatch'
            continue
        if target:
            index, (left, _, right, _) = target
            note = next((n for n in notes if n['staff'] == staves[index]
                         and left - 0.25 <= scale * n['x'] <= right + 0.25), None)
            if note is None:
                entry['status'] = 'missing_neume'
                continue
            onset = note['onset']
        else:
            note = notes[-1]
            onset = note['onset'] + note['length']
        entry['event'] = dict(staff=note['staff'], bar=note['bar'], onset=float(onset))
        if (actual['staff'] == note['staff'] and actual['bar'] == note['bar']
                and isclose(actual['onset'], onset, abs_tol=1e-6)
                and actual['voice'] == 1 and actual['placement'] == 'above'):
            entry['status'] = 'note' if target else 'release'
        else:
            entry['status'] = 'wrong_event'
    checks.extend(dict(status='unverified', actual=m) for m in marks)
    return checks


def audit(path: Path, number: int, labels: list[dict]) -> list[dict]:
    import pymupdf

    from scorereader import cli

    with pymupdf.open(path) as doc:
        page = doc[number - 1]
        rows = melody_rows(_visible_spans(page), labels[0]['size'])
        width = page.rect.width
    scale = 1.0
    result = cli.drawn_byzantine(path, number, None)
    if not result:
        grey = cli.prepare(path, number)['grey']
        result = cli.scanned_byzantine(path, number, None, grey=grey)
        # Scanned note positions use pixels. PDF signs use points.
        scale = width / grey.shape[1]
    if not result:
        raise ValueError('The reader found no Byzantine melody.')
    return check(rows, labels, result, scale)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    counts, seen = Counter(), set()
    with args.reference.open(encoding='utf-8') as source, args.out.open('x', encoding='utf-8') as output:
        for line in source:
            row = json.loads(line)
            labels = [m for m in row['marks'] if m['mark'].startswith('agogi-')]
            if not labels:
                continue
            key = row['pdf'], row['page']
            if key in seen:
                raise ValueError(f'Duplicate reference for {key[0]} page {key[1]}.')
            seen.add(key)
            try:
                checks = audit(Path(key[0]), key[1], labels)
            except Exception as exc:
                checks = [dict(status='error', label=label, error=repr(exc)) for label in labels]
            counts.update(c['status'] for c in checks)
            print(json.dumps(dict(pdf=key[0], page=key[1], checks=checks), ensure_ascii=False), file=output, flush=True)
    print(json.dumps(dict(pages=len(seen), checks=counts), indent=2))
    return int(not seen or bool(counts.keys() - {'note', 'release'}))


if __name__ == '__main__':
    raise SystemExit(main())
