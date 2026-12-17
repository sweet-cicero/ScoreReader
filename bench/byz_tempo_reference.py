"""Collect partial labels for visible Byzantine tempo signs in PDF scores."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from bench.markings_reference import _visible_spans

# The reader uses the character map. This check uses the embedded EZ Special I glyph IDs.
# The Unicode Byzantine Musical Symbols chart gives the corresponding agogi symbols.
_SIGNS = {
    47: ('agogi-poli-argi', '𝂚'),
    92: ('agogi-argoteri', '𝂛'),
    45: ('agogi-argi', '𝂜'),
    89: ('agogi-metria', '𝂝'),
    44: ('agogi-gorgi', '𝂟'),
    46: ('agogi-gorgoteri', '𝂠'),
    132: ('agogi-poli-argi', '𝂚'),
    133: ('agogi-argoteri', '𝂛'),
    134: ('agogi-argi', '𝂜'),
    135: ('agogi-metria', '𝂝'),
    136: ('agogi-mesi', '𝂞'),
    137: ('agogi-gorgi', '𝂟'),
    138: ('agogi-gorgoteri', '𝂠'),
    139: ('agogi-poli-gorgi', '𝂡'),
}
_SUBSET = re.compile(r'X[0-9A-Fa-f]{8}')
# The EZ Psaltica pitch letters in a martyria can appear on a line above the melody.
_MARTYRIA = {77, 79, 81, 82, 84, 86, 88, 97}


def _font(name: str) -> str:
    return name.split('+')[-1].replace('-', '').replace(' ', '').removesuffix('Regular')


def _neanes(font: str) -> bool:
    # MuPDF gives only the object number for an embedded Type 3 font.
    return font.startswith(('Neanes', 'Type3('))


def _opening_tempo(mark: dict, neumes: list[tuple]) -> bool:
    """Check for a sign above the first melody row or before the first neume."""
    if not neumes:
        return False
    size = mark['size']
    top = min(box[1] for box in neumes)
    # A mode indication can contain a single neume. Require a row of separate symbols.
    row = {box[0] for box in neumes if box[1] <= top + size / 4}
    if len(row) < 4:
        return False
    if size <= top - mark['y'] <= 8 * size:
        return mark['x'] > (min(row) + max(row)) / 2
    return (mark['mark'] != 'metronome' and top <= mark['y'] <= top + size
            and mark['x'] < min(row))


def tempo_marks(spans: list[dict]) -> list[dict]:
    """Pair a printed sign with a nearby number in a separate text run."""
    signs, rates, neumes = [], [], []
    for span in spans:
        if span.get('type') == 3 or not span.get('opacity', 1):
            continue
        font = _font(span['font'])
        chars = span['chars']
        if _neanes(font):
            for code, gid, origin, (left, top, right, bottom) in chars:
                if 0xe120 <= code <= 0xe127 and 132 <= gid <= 139:
                    # The inline sign occupies one em above the baseline.
                    box = (left, origin[1] - (bottom - top), right, origin[1])
                    signs.append((gid, box, False))
            continue
        if font == 'EZPsaltica':
            neumes.extend(box for code, gid, _, box in chars
                          if gid not in _MARTYRIA and code not in (32, 0xf020)
                          and box[2] - box[0] > (box[3] - box[1]) / 2)
            continue
        if font == 'EZSpecialI' or _SUBSET.fullmatch(font):
            for code, gid, _, box in chars:
                # A subset with no character map needs a number to confirm the sign.
                unknown = font != 'EZSpecialI'
                if unknown and (code != 0xfffd or gid != 89):
                    continue
                if gid < 132 and gid in _SIGNS:
                    signs.append((gid, box, unknown))
            continue
        text = ''.join(chr(c[0]) for c in chars)
        if re.fullmatch(r'\s*[1-9][0-9]{1,2}\s*', text):
            boxes = [c[3] for c in chars if 48 <= c[0] <= 57]
            rates.append((text.strip(), boxes[0][0], boxes[0][1], boxes[-1][2], boxes[-1][3]))

    marks = []
    for gid, (left, top, right, bottom), unknown in signs:
        size = bottom - top
        if size <= 0 or right - left < 0.4 * size:
            continue
        mark, label = _SIGNS[gid]
        y = (top + bottom) / 2
        for number, x0, y0, x1, y1 in rates:
            if (0 <= x0 - right <= size / 2 and 0.3 * size < y1 - y0 < 0.8 * size
                    and abs((y0 + y1) / 2 - top) < 0.45 * size):
                mark, label = 'metronome', '♩ = ' + number
                right, y = x1, (y0 + y1) / 2
                break
        else:
            if unknown:
                continue
        x = (left + right) / 2
        if any(m['text'] == label and abs(m['x'] - x) < 1 and abs(m['y'] - y) < 1 for m in marks):
            continue
        marks.append(dict(mark=mark, text=label, x=x, y=y, size=size))
    headers = [mark for mark in marks if _opening_tempo(mark, neumes)]
    if len(headers) == 1:
        headers[0].update(staff=0, bar=0, voice=1, onset=0, placement='above')
    return marks


def _pages(path: Path):
    import pymupdf

    try:
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc, 1):
                try:
                    faces = page.get_fonts()
                    fonts = {_font(f[3]) for f in faces}
                    check = ('EZSpecialI' in fonts or any(_SUBSET.fullmatch(f) or _neanes(f) for f in fonts)
                             or any(f[2] == 'Type3' for f in faces))
                    marks = tempo_marks(_visible_spans(page)) if check else []
                    yield dict(pdf=str(path), page=number, coverage='partial' if marks else 'unsupported', marks=marks)
                except Exception as exc:
                    yield dict(pdf=str(path), page=number, coverage='error', marks=[], error=repr(exc))
    except Exception as exc:
        yield dict(pdf=str(path), page=0, coverage='error', marks=[], error=repr(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    files = {p for item in args.inputs for p in ([item] if item.is_file() else item.rglob('*'))
             if p.is_file() and p.suffix.lower() == '.pdf'}
    if not files:
        parser.error('No PDFs found. Check the input paths.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pages, marks = Counter(), Counter()
    with args.output.open('x', encoding='utf-8') as output:
        for path in sorted(files):
            for page in _pages(path):
                pages[page['coverage']] += 1
                marks.update(m['mark'] for m in page['marks'])
                print(json.dumps(page, ensure_ascii=False), file=output)
    print(json.dumps(dict(pdfs=len(files), pages=pages, marks=marks), indent=2))
    return int(bool(pages['error']))


if __name__ == '__main__':
    raise SystemExit(main())
