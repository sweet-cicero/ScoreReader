"""Read numeric tempo signs in Byzantine PDF headers."""
from __future__ import annotations

import re


def _tempo_sign(char: dict) -> bool:
    font = char['fontname'].split('+')[-1].replace(' ', '').replace('-', '')
    text = char['text']
    if font == 'EZSpecialI':
        # The EZ font maps the four tempo signs to letter keys in the private use area.
        return text in {'\uf061', '\uf073', '\uf078', '\uf07a', 'a', 's', 'x', 'z'}
    # Some PDFs replace the EZ font name and omit its Unicode map.
    # Check the width of the two-stroke sign before accepting its character ID.
    return (text == '(cid:89)' and re.fullmatch(r'X[0-9A-Fa-f]{8}', font) is not None
            and 0.69 * char['size'] <= char['x1'] - char['x0'] <= 0.73 * char['size'])


def words(chars: list[dict]) -> list[dict]:
    """Pair each tempo sign with the small raised digits on its right."""
    signs = [c for c in chars if _tempo_sign(c)]
    if not signs:
        return []
    digits = sorted((c for c in chars if re.fullmatch('[0-9]', c['text'])), key=lambda c: c['x0'])
    result = []
    for sign in signs:
        size = sign['size']
        near = [c for c in digits if 0.4 * size <= c['size'] <= 0.85 * size
                and -0.05 * size <= sign['top'] - c['top'] <= 0.6 * size
                and -0.05 * size <= c['x0'] - sign['x1'] <= 2.5 * size]
        if not near or near[0]['x0'] - sign['x1'] > 0.6 * size:
            continue
        first = last = near[0]
        speed = first['text']
        for digit in near[1:]:
            if digit['fontname'] != first['fontname'] or abs(digit['top'] - first['top']) > 0.1 * size:
                continue
            if abs(digit['x0'] - last['x0']) <= 0.05 * size and last['text'] == digit['text']:
                continue
            if abs(digit['x0'] - last['x1']) > 0.12 * size:
                break
            speed += digit['text']
            last = digit
        if re.fullmatch('[1-9][0-9]{1,2}', speed):
            # The melody uses one quarter note for one chronos.
            result.append(dict(text=f'♩ = {speed}', x0=sign['x0'], x1=last['x1'],
                               top=first['top'] - 0.3 * size, bottom=first['bottom'] + 0.3 * size))
    return result


def visible_words(grey, headers: list[dict], sx: float, sy: float) -> list[dict]:
    """Read the visible sign and digits when a new scan covers an earlier PDF header."""
    import cv2

    from .metronome import _speed

    result = []
    for word in headers:
        # A new scan can move the header to another row. Search the entire column.
        size = (word['bottom'] - word['top']) * sy
        start = max(0, int(word['x0'] * sx - 1.5 * size))
        stop = min(grey.shape[1], int(word['x1'] * sx + 1.5 * size))
        if start >= stop:
            continue
        ink = (grey[:, start:stop] < 190).astype('uint8')
        rects = cv2.connectedComponentsWithStats(ink)[2][1:]
        for x, y, w, h, _ in rects:
            if not (0.35 * size < h < 0.7 * size and 0.5 * h < w < h):
                continue
            # The tempo sign has one or two short strokes above the Greek chi.
            ticks = [(a, b) for a, b, u, v, _ in rects if abs(a + u / 2 - x - w / 2) < 0.75 * w
                     and y - 0.7 * h <= b < y and abs(b + v - y) < 0.27 * h
                     and 0.3 * w <= u <= 0.95 * w and 0.15 * h <= v <= 0.5 * h]
            if len(ticks) not in (1, 2):
                continue
            digits = sorted((a, b, u, v) for a, b, u, v, _ in rects if 0.5 * h < v < 0.85 * h
                            and 0.12 * h < u < 0.65 * h and x + w + 0.2 * h <= a < x + w + 2.2 * h
                            and abs(b - y) < 0.4 * h)
            if len(digits) not in (2, 3):
                continue
            left = digits[0][0]
            right = digits[-1][0] + digits[-1][2]
            top = min(b for _, b, _, _ in digits)
            bottom = max(b + v for _, b, _, v in digits)
            speed = _speed(ink[top:bottom, left:right])
            if speed:
                result.append(dict(text=f'♩ = {speed}', x0=(min(a for a, _ in ticks) + start) / sx,
                                   x1=(right + start) / sx, top=min(b for _, b in ticks) / sy, bottom=(y + h) / sy))
    return result


def directions(printed: list[dict], rows: list[dict], events: list[dict]) -> list[dict]:
    """Use the first melody row below each tempo sign. Skip rows with only a mode signature."""
    tempos = {}
    for word in printed:
        if not re.fullmatch('♩ = [1-9][0-9]{1,2}', word['text']):
            continue
        y = (word['top'] + word['bottom']) / 2
        row = min((e['row'] for e in events if rows[e['row']]['y'] > y), default=None)
        if row is None:
            continue
        box = [word['x0'], word['top'], word['x1'], word['bottom']]
        tempos[row] = dict(mark='metronome', text=word['text'], staff=row, placement='above',
                           x=(word['x0'] + word['x1']) / 2, y=y, box=box)
    return list(tempos.values())
