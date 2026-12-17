"""Read Byzantine tempo signs in PDF headers and between neumes."""
from __future__ import annotations

import re

from .markings import BYZANTINE_TEMPOS

# The EZ font assigns the six signs to letter keys. Preserve the Unicode symbols when no rate is printed.
_EZ = {'S': '𝂚', 'a': '𝂛', 's': '𝂜', 'z': '𝂝', 'x': '𝂟', 'X': '𝂠'}
_NAMES = {symbol: name for name, symbol in BYZANTINE_TEMPOS.items()}


def _tempo_sign(char: dict) -> str | None:
    font = char['fontname'].split('+')[-1].replace(' ', '').replace('-', '').removesuffix('Regular')
    text = char['text']
    if font.startswith('Neanes') and len(text) == 1 and 0xE120 <= ord(text) <= 0xE127:
        # SBMuFL assigns the eight inline signs in the same order as Unicode.
        return chr(0x1D09A + ord(text) - 0xE120)
    if font == 'EZSpecialI':
        # A narrow modifier can use the same letter as a tempo sign.
        if (len(text) == 1 and (ord(text) >> 8) in (0, 0xf0)
                and char['x1'] - char['x0'] >= 0.45 * char['size']):
            return _EZ.get(chr(ord(text) & 0xff))
    # Some PDFs replace the EZ font name and omit its Unicode map.
    # Check the width of the two-stroke sign before accepting its character ID.
    if (text == '(cid:89)' and re.fullmatch(r'X[0-9A-Fa-f]{8}', font) is not None
            and 0.69 * char['size'] <= char['x1'] - char['x0'] <= 0.73 * char['size']):
        return ''  # Only a printed rate can confirm this sign.
    return None


def words(chars: list[dict]) -> list[dict]:
    """Pair each tempo sign with the small raised digits on its right."""
    signs = [(c, symbol) for c in chars if (symbol := _tempo_sign(c)) is not None]
    if not signs:
        return []
    digits = sorted((c for c in chars if re.fullmatch('[0-9]', c['text'])), key=lambda c: c['x0'])
    result = []
    for sign, symbol in signs:
        size = sign['size']
        near = [c for c in digits if 0.4 * size <= c['size'] <= 0.85 * size
                and -0.05 * size <= sign['top'] - c['top'] <= 0.6 * size
                and -0.05 * size <= c['x0'] - sign['x1'] <= 2.5 * size]
        if not near or near[0]['x0'] - sign['x1'] > 0.6 * size:
            if symbol:
                result.append(dict(text=symbol, x0=sign['x0'], x1=sign['x1'], top=sign['top'], bottom=sign['bottom']))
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
                left = min(x, min(a for a, _ in ticks))
                result.append(dict(text=f'♩ = {speed}', x0=(left + start) / sx,
                                   x1=(right + start) / sx, top=min(b for _, b in ticks) / sy, bottom=(y + h) / sy))
    return result


def scanned_header(grey) -> list[dict]:
    """Find a printed rate when a scan has no usable PDF text."""
    height, width = grey.shape
    # The tempo and intonation share a column to the right of the opening mode signature.
    band = dict(x0=0.75 * width, x1=0.95 * width, top=0, bottom=width / 31)
    return visible_words(grey[:round(0.6 * height)], [band], 1, 1)


def scanned_words(grey) -> list[dict]:
    """Find the opening rate and the separate tempo signs in a scanned melody."""
    import cv2

    words = scanned_header(grey)
    ink = (grey < 190).astype('uint8')
    width = grey.shape[1]
    rects = cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
    strokes = [(x, y, w, h) for x, y, w, h, _ in rects
               if 0.003 * width <= h <= 0.015 * width and 0.004 * width <= w <= 0.025 * width]
    for x, y, w, h, area in rects:
        if not (0.012 * width < h < 0.026 * width and 0.57 * h < w < 0.83 * h
                and 0.18 * w * h < area < 0.55 * w * h):
            continue
        if any(word['x0'] <= x + w / 2 <= word['x1'] and word['top'] <= y < word['bottom'] for word in words):
            continue
        # Chi has four terminals and a crossing away from both edges.
        grid = cv2.resize(ink[y:y + h, x:x + w].astype('float32'), (5, 5), interpolation=cv2.INTER_AREA)
        if (min(grid[0, 0], grid[0, 3], grid[2, 2], grid[4, 0], grid[4, 4]) < 0.3
                or max(grid[2, 0], grid[2, 4]) > 0.25 or max(grid[0, 2], grid[4, 2]) > 0.42):
            continue
        ticks = sorted((a, b, u, v) for a, b, u, v in strokes if y - 0.8 * h <= b < y
                       and 0 < y - b - v < 0.26 * h and abs(a + u / 2 - x - w / 2) < 0.76 * w
                       and 0.45 * w <= u <= 1.4 * w and 0.22 * h <= v <= 0.58 * h)
        if len(ticks) == 2:
            if abs(ticks[0][1] - ticks[1][1]) > 0.1 * h or ticks[0][0] + ticks[0][2] >= ticks[1][0]:
                continue
            text = '𝂝'
        elif len(ticks) == 1:
            left, _, tw, _ = ticks[0]
            if tw > w and left > x:
                text = '𝂠'
            elif tw < 0.95 * w:
                text = '𝂟' if left > x else '𝂜'
            else:
                continue
        else:
            continue
        words.append(dict(text=text, x0=min(x, ticks[0][0]), x1=max(x + w, ticks[-1][0] + ticks[-1][2]),
                          top=min(t[1] for t in ticks), bottom=y + h))
    return words


def opening_ison(clean, row: dict, left: int, right: int, tempos: list[dict], *,
                 phrase_start=0, phrase_end=None) -> bool:
    """Check for an ison over an oligon near the tempo sign of a verse."""
    limit = row['y1'] if phrase_end is None else phrase_end
    if not any(w['text'] in _NAMES and phrase_start <= w['top'] <= limit for w in tempos):
        return False
    height = row['y1'] + 1 - row['y0']
    return 1.5 * height <= right - left <= 3 * height and accented_ison(clean, row, left, right)


def accented_ison(clean, row: dict, left: int, right: int) -> bool:
    """Check the upper hook and the separate lower stroke of an accented ison."""
    import cv2

    width = right - left
    # The hook can extend above the detected row.
    top = max(0, row['y0'] - round(0.1 * width))
    crop = clean[top:row['y1'] + 1, left:right]
    # The upper hook and the lower stroke span the same column.
    rects = cv2.connectedComponentsWithStats((crop < 190).astype('uint8'))[2][1:]
    bars = sorted((y, h) for x, y, w, h, area in rects if w >= 0.8 * width and area > 0.04 * width ** 2)
    if len(bars) != 2:
        return False
    (upper, hook), (lower, stroke) = bars
    return (0.23 * width < hook < 0.4 * width and 0.08 * width < stroke < 0.2 * width
            and 0 < lower - upper - hook < 0.1 * width)


def directions(printed: list[dict], rows: list[dict], events: list[dict]) -> list[dict]:
    """Apply a header tempo to the next row. Apply an inline sign to the next neume."""
    tempos = {}
    for word in printed:
        text = word['text']
        inline = text in _NAMES
        if not inline and not re.fullmatch('♩ = [1-9][0-9]{1,2}', text):
            continue
        y = (word['top'] + word['bottom']) / 2
        height = word['bottom'] - word['top']
        for index, event in enumerate(events):
            row = event['row']
            dy = rows[row]['y'] - y
            if dy < -0.35 * height:
                continue
            if inline and dy < 1.35 * height and event['cx'] < word['x1'] - 0.1 * height:
                continue
            if not inline and dy <= 0:
                continue
            break
        else:
            # A final martyria can announce the tempo of the next page at the last note's release.
            if not inline or not events:
                continue
            row = events[-1]['row']
            gap = y - rows[row]['y']
            # A repeat instruction below the last row can give the tempo for the repeated passage.
            repeat = 1.35 * height < gap <= 5 * height and any(
                w['x1'] <= word['x0'] and abs((w['top'] + w['bottom']) / 2 - y) <= height / 2
                and re.match(r'[\[(]?repeat\b', w['text'], re.I) for w in printed)
            if not repeat and (abs(gap) > 1.35 * height or events[-1]['cx'] >= word['x0']):
                continue
            index = None
        box = [word['x0'], word['top'], word['x1'], word['bottom']]
        tempos[index, text] = dict(mark=_NAMES.get(text, 'metronome'), text=text, staff=row,
                                   placement='above', x=(word['x0'] + word['x1']) / 2, y=y, box=box,
                                   _event=index)
    return list(tempos.values())
