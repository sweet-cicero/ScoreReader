"""Read a beat unit and a speed or another beat as one score direction."""
from __future__ import annotations

import re
from fractions import Fraction

_BEATS = {'𝅝': ('whole', 1), '𝅗𝅥': ('half', 2), '♩': ('quarter', 4), '♪': ('eighth', 8)}


def beat_name(text: str) -> str | None:
    """Return the second beat of a metric modulation."""
    if text.removesuffix('.') in _BEATS:
        return _BEATS[text[0]][0]
    return None


def tempo(text: str) -> tuple[str, bool, Fraction, str]:
    """Return the first beat name, dot, duration in whole notes, and the right side of the equation."""
    match = re.fullmatch(r'([𝅝𝅗𝅥♩♪])(\.?) = ((?:ca?\. )?[1-9][0-9]{0,2}(?:[-–~][1-9][0-9]{0,2})?(?: or (?:slower|faster))?)', text)
    if not match:
        match = re.fullmatch(r'([𝅝𝅗𝅥♩♪])(\.?) (no (?:faster|slower) than [1-9][0-9]{0,2})', text)
    if not match:
        match = re.fullmatch(r'([𝅝𝅗𝅥♩♪])(\.?) = ([𝅝𝅗𝅥♩♪]\.?|pulse)', text)
    if not match:
        raise ValueError(f'Invalid metronome mark {text!r}. Give the beat and a positive tempo, a second beat, or pulse.')
    name, denominator = _BEATS[match[1]]
    dotted = bool(match[2])
    beat = Fraction(3, 2 * denominator) if dotted else Fraction(1, denominator)
    return name, dotted, beat, match[3]


def _direction(staves: list[dict], box: list[float], text: str) -> dict | None:
    left, top, right, bottom = box
    x, y = (left + right) / 2, (top + bottom) / 2
    for index, staff in enumerate(staves):
        lines = staff.get('rows') or staff['lines']
        space = (lines[4] - lines[0]) / 4
        if space <= 0 or not staff['x0'] - 3 * space <= x <= staff['x1'] + 2 * space:
            continue
        # A printed verse or a blank area can separate the tempo heading from the first staff.
        heading = index == 0 and lines[0] - y > 16 * space
        if heading or 0.1 * space < lines[0] - y <= 16 * space:
            opening = heading or (index == 0 and left <= staff['x0'] + 4 * space)
            return dict(mark='metronome', x=x, y=y, box=box, text=text, staff=index, opening=opening,
                        target_x=staff['x0'] if opening else left)
    return None


# SMuFL has separate codes for the two stem directions of a metronome note.
_GLYPHS = {'\ueca2': '𝅝', '\ueca3': '𝅗𝅥', '\ueca4': '𝅗𝅥', '\ueca5': '♩', '\ueca6': '♩',
           '\ueca7': '♪', '\ueca8': '♪', '𝅘𝅥': '♩', '𝅘𝅥𝅮': '♪', **{char: char for char in _BEATS}}
_LETTERS = {'q': '♩', 'h': '𝅗𝅥', 'e': '♪', 'w': '𝅝'}
# Older Finale scores encode ten italic digits as the Mac keyboard option symbols.
_ITALIC_DIGITS = str.maketrans('º¡™£¢∞§¶•ª', '0123456789')


def _unpack(text: str) -> str:
    if len(text) == 1 and 0xf000 <= ord(text) < 0xf100:
        return chr(ord(text) - 0xf000)
    return text


def _beat(char: dict, fonts: set) -> str | None:
    glyph = char['text']
    if glyph in _GLYPHS:
        return _GLYPHS[glyph]
    font = char['fontname']
    if glyph == '©' and 'Maestro' in font:
        return '♩'
    if font in fonts or glyph != _unpack(glyph) or re.search(r'Maestro|Petrucci|EngraverText|Anastasia|Vivo', font, re.I):
        return _LETTERS.get(_unpack(glyph))
    return None


def _phrase_left(chars: list[dict], fonts: set, box: list[float]) -> float:
    """A tempo after a phrase such as Slowly starts at the first word."""
    left, top, _, bottom = box
    h = bottom - top
    row = sorted((c for c in chars if left - 24 * h <= c['x0'] < left and c['fontname'] not in fonts
                  and abs(c['bottom'] - bottom) < 0.65 * h and c['text'].strip()),
                 key=lambda c: c['x0'], reverse=True)
    target = left
    letters = 0
    phrase = []
    for c in row:
        # Small captions over a previous bar can share a baseline with the equation.
        gap = min(h, c.get('size', h))
        if target - c['x1'] > (2 * gap if target == left else gap):
            break
        # A ligature such as the fl in flowing can appear as a single PDF character.
        if not c['text'].isalpha() and c['text'] not in '.,;/()2*[]!-':
            break
        letters += c['text'].isalpha()
        phrase.append(c['text'])
        target = c['x0']
    # A preceding gradual change ends where the new metronome speed takes effect.
    instruction = ''.join(reversed(phrase)).casefold().strip('.,;()[]')
    if instruction in ('rit', 'ritard', 'ritardando', 'rall', 'rallentando', 'accel', 'accelerando'):
        return left
    return target if letters >= 3 else left


def _limits(chars: list[dict], fonts: set, staves: list[dict]) -> list[dict]:
    """A phrase can give a speed limit after a beat without an equals sign."""
    marks = []
    for i, first in enumerate(chars):
        if first['text'] != 'n':
            continue
        phrase = ''.join(c['text'] for c in chars[i:i + 18])
        match = re.match(r'no (?:faster|slower) than [1-9][0-9]{1,2}(?![0-9])', phrase)
        if not match or any(len(c['text']) != 1 for c in chars[i:i + len(match[0])]):
            continue
        note = next((c for c in reversed(chars[max(0, i - 4):i]) if c['text'].strip()), None)
        if not note or not (beat := _beat(note, fonts)):
            continue
        size = first['size']
        last = chars[i + len(match[0]) - 1]
        if (not 0 < first['x0'] - note['x0'] < 2 * size or abs(note['bottom'] - first['bottom']) > 2 * size
                or abs(last['bottom'] - first['bottom']) > 0.5 * size):
            continue
        box = [note['x0'], first['top'], last['x1'], first['bottom']]
        mark = _direction(staves, box, beat + ' ' + match[0])
        if mark:
            mark['target_x'] = _phrase_left(chars, fonts, box)
            marks.append(mark)
    return marks


def _paired_beats(marks: list[dict]) -> list[dict]:
    """Place adjacent equivalent equations at the same musical event."""
    if len(marks) < 2:
        return marks
    ordered = sorted(marks, key=lambda m: (m['staff'], m['x']))
    for a, b in zip(ordered, ordered[1:]):
        height = a['box'][3] - a['box'][1]
        if (a['staff'] != b['staff'] or abs(a['y'] - b['y']) > 0.5 * height
                or not 0 <= b['box'][0] - a['box'][2] <= height):
            continue
        _, _, unit, rate = tempo(a['text'])
        _, _, other, speed = tempo(b['text'])
        relation = beat_name(speed) and not beat_name(rate)
        if relation or (unit != other and rate.isdigit() and speed.isdigit() and unit * int(rate) == other * int(speed)):
            b['target_x'] = a['target_x']
    return marks


def _baseline(char: dict) -> float:
    if 'matrix' in char and 'y1' in char and char['matrix'][1] == 0:
        return char['top'] + char['y1'] - char['matrix'][5]
    return char['bottom']


def _relation(chars, note, eq, beat, staves):
    """Find two beats on the same baseline without an intervening tempo value."""
    size, x, y = eq['size'], eq['x0'], _baseline(eq)
    if x - note['x0'] > 1.6 * size or abs(_baseline(note) - y) > 0.24 * size:
        return None
    row = sorted((c for c in chars if x < c['x0'] <= x + 2.2 * size and c['text'].strip()
                  and abs(_baseline(c) - y) <= 0.24 * size), key=lambda c: c['x0'])
    if not row or row[0]['x0'] - x > 1.6 * size or not (other := _beat(row[0], set())):
        return None
    right = row[0]['x1']
    if len(row) > 1 and row[1]['text'] in ('.', '\uf02e', '\uecb7') and row[1]['x0'] - right < 0.4 * size:
        other += '.'
        right = row[1]['x1']
    return _direction(staves, [note['x0'], y - 0.75 * size, right, y + 0.25 * size], f'{beat} = {other}')


def vector(chars: list[dict], music_fonts: set, staves: list[dict]) -> list[dict]:
    """Join a music glyph with digits from a separate text font."""
    marks = _limits(chars, music_fonts, staves)
    for eq in chars:
        # Petrucci and Maestro use the code for a closing guillemet for the equals sign.
        finale = re.search(r'Maestro|Petrucci', eq['fontname'])
        combined = finale and eq['text'] in ('Ú', '\uf0f2')
        music_eq = combined or (finale and (_unpack(eq['text']) == '»' or eq['text'] == '\uf0c8'))
        if not music_eq and (eq['text'] not in ('=', '\uf03d', '\uf0f2') or 'Anastasia' in eq['fontname']):
            continue
        x, y, size = eq['x0'], eq['bottom'], eq['size']
        if size < 1:
            continue
        # The reported baseline of a music font can differ by one em from the text baseline.
        beats = [(c['x0'], c, beat) for c in chars if x - 2.2 * size <= c['x0'] < x
                 and abs(c['bottom'] - y) < max(c['size'], 1.7 * size) and (beat := _beat(c, music_fonts))]
        # Some Finale fonts combine the quarter note and equals sign in one glyph.
        if combined or eq['text'] == '\uf0f2':
            beats = [(x, eq, '♩')]
        if not beats:
            continue
        left, note, beat = max(beats, key=lambda b: b[0])
        if any(left < c['x0'] < x and abs(c['bottom'] - note['bottom']) < 0.5 * size
               and (c['text'] in ('.', '\uf02e', '\uecb7')
                    or (_unpack(c['text']) == 'k' and 'Petrucci' in c['fontname'])) for c in chars):
            beat += '.'
        private = eq['text'] != '='
        # The digits can use a different private font from the equals sign.
        if music_eq or 'EngraverText' in eq['fontname']:
            baseline = _baseline(eq)
            digits = sorted((c for c in chars if x < c['x0'] <= x + 7 * size and _unpack(c['text']).strip()
                             and abs(_baseline(c) - baseline) < 0.22 * size), key=lambda c: c['x0'])
        else:
            digits = sorted((c for c in chars if x < c['x0'] <= x + 7 * size and abs(c['bottom'] - y) <= 0.5 * size
                             and (c['text'] != _unpack(c['text']) if private else c['fontname'] not in music_fonts)
                             and _unpack(c['text']).strip()), key=lambda c: c['x0'])
        right = eq['x1']
        rate = ''
        # EngraverTextT uses a single glyph for the abbreviation c. before an approximate speed.
        approximate = ''
        prefix = ''.join(_unpack(c['text']) for c in digits[:3])
        if prefix.startswith(('ca.', 'c.')) and all(len(c['text']) == 1 for c in digits[:3]):
            approximate = 'ca.' if prefix.startswith('ca.') else 'c.'
            right = digits[len(approximate) - 1]['x1']
            digits = digits[len(approximate):]
        elif prefix.startswith('c') and 'EngraverText' in digits[0]['fontname'] and digits[0]['x0'] - right <= 0.9 * size:
            approximate = 'c.'
            right = digits[0]['x1']
            digits = digits[1:]
        for c in digits:
            digit = _unpack(c['text'])
            if music_eq and re.search(r'Maestro|Petrucci', c['fontname']):
                # Private glyphs store the original Mac Roman byte of each italic digit.
                if digit != c['text']:
                    digit = bytes([ord(digit)]).decode('mac_roman')
                digit = digit.translate(_ITALIC_DIGITS)
            if c['x0'] - right > 0.9 * size or not re.fullmatch(r'[0-9–~-]', digit):
                break
            rate += digit
            right = c['x1']
        # A pulse equation gives a beat unit without a numeric playback rate.
        if (not rate and not approximate and ''.join(c['text'] for c in digits[:5]) == 'pulse'
                and len(digits) >= 5 and digits[0]['x0'] - right < size
                and all(b['x0'] - a['x1'] < 0.25 * size for a, b in zip(digits[:4], digits[1:5]))
                and (len(digits) == 5 or not digits[5]['text'].isalpha()
                     or digits[5]['x0'] - digits[4]['x1'] > 0.2 * size)):
            rate = 'pulse'
            right = digits[4]['x1']
        elif not re.fullmatch(r'[1-9][0-9]{1,2}(?:[-–~][1-9][0-9]{1,2})?', rate):
            if not rate and not combined and _beat(note, set()):
                if relation := _relation(chars, note, eq, beat, staves):
                    marks.append(relation)
            continue
        if approximate:
            rate = approximate + ' ' + rate
        # A limit after the digits also rules out an exact playback speed.
        suffix = sorted((c for c in chars if right - 0.1 * size <= c['x0'] < right + 6 * size
                         and abs(_baseline(c) - _baseline(eq)) < 0.4 * size and c['text'].strip()),
                        key=lambda c: c['x0'])
        words = ''.join(c['text'] for c in suffix[:8])
        if rate != 'pulse' and words in ('orslower', 'orfaster') and suffix[0]['x0'] - right < size:
            rate += ' or ' + words[2:]
            right = suffix[min(7, len(suffix) - 1)]['x1']
        # The font box can extend into a different staff. Measure from the beat glyph baseline.
        offset = 0.8 * size if private and not combined and eq['text'] != '\uf0f2' else 0
        if 'matrix' in note and 'y1' in note and note['matrix'][1] == 0:
            center = _baseline(note) - note['size'] / 4
            offset = (eq['top'] + y) / 2 - center
        # A combined glyph can extend over an instruction above the tempo. Use the smaller digit height.
        center = (eq['top'] + y) / 2 - offset
        half = min(y - eq['top'], digits[0]['size']) / 2
        mark = _direction(staves, [left, center - half, right, center + half], f'{beat} = {rate}')
        if mark:
            if not mark['opening']:
                # The preceding words share the text font baseline of the equals sign.
                target = _phrase_left(chars, music_fonts, [left, eq['top'], right, y])
                if target == left and (approximate or music_eq):
                    target = _phrase_left(chars, music_fonts, [left, center - half, right, center + half])
                if (target == left and eq['text'] == '\uf0f2'
                        and left - staves[mark['staff']]['x0'] < 5 * size):
                    # A tempo instruction can occupy the row above the combined music glyph.
                    target = _phrase_left(chars, music_fonts, [left, y - 2 * size, right, y - 1.4 * size])
                mark['target_x'] = target
            marks.append(mark)
    return _paired_beats(marks)


def _scan_beat(ink, rect):
    import cv2

    x, y, w, h, _ = rect
    glyph = ink[y:y + h, x:x + w]
    # The stem is at the right edge above a head that spans most of the width.
    if (glyph[:h // 2, :w // 2].mean() > 0.05 or glyph[:h // 2].any(axis=1).mean() < 0.85
            or glyph[h // 2:].any(axis=0).mean() < 0.8):
        return None
    contours, hierarchy = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None and any(cv2.contourArea(c) >= 0.05 * w * w
                                     for c, row in zip(contours, hierarchy[0]) if row[3] >= 0):
        return '𝅗𝅥'
    # A gap at the lower edge can open a hollow head. Count white pixels between the two sides.
    head = glyph[-min(w, h // 2):]
    gaps = w - head.argmax(axis=1) - head[:, ::-1].argmax(axis=1) - head.sum(axis=1)
    if (head.any(axis=1) & (gaps > 0.28 * w)).sum() > 0.25 * w:
        return '𝅗𝅥'
    return '♩'


def _speed(crop):
    import cv2
    from scorereader.ocr import _line

    # A handwritten one can have only a vertical stroke. Check the stroke before accepting an OCR bar.
    columns = crop.any(axis=0)
    split = int(columns.argmin())
    narrow = 0 < split < 0.25 * crop.shape[0] and crop[:, :split].any(axis=1).mean() > 0.9
    # An ornate 7 can disappear at one raster size. Retry a rejected reading at a second size.
    for height in ((40, 32, 64) if narrow else (40, 32)):
        image = 255 - cv2.resize(crop * 255, (round(height * crop.shape[1] / crop.shape[0]), height))
        image = cv2.copyMakeBorder(image, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        try:
            result = _line(image, lang='eng')
        except OSError:
            return None
        if len(result) != 1:
            continue
        rate, _, _, confidence = result[0]
        if narrow and re.fullmatch(r'[|Il][0-9]{1,2}', rate):
            rate = '1' + rate[1:]
        if confidence >= 35 and re.fullmatch(r'[1-9][0-9]{1,2}', rate):
            break
    else:
        return None
    # Two holes in an italic eight can make OCR report a five.
    if '5' in rate:
        count = cv2.connectedComponents(1 - cv2.copyMakeBorder(crop, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0))[0]
        if count - 2 == 2 * len(rate):
            return '8' * len(rate)
    return rate


def _after_equals(ink, rects, x, y, w, space):
    xs = rects[:, 0]
    left = x + w
    after = rects[(xs >= left - 1) & (xs < x + 12 * space)]
    # Both c. and ca. have an open right edge on the c and a dot near the baseline.
    for a, top, width, h, _ in after:
        if (a - left > 1.45 * space or abs(top + h / 2 - y) > 0.32 * space or not 0.6 * space < h < 1.4 * space
                or not 0.55 * h < width < h):
            continue
        glyph = ink[top:top + h, a:a + width]
        middle = glyph[round(0.43 * h):round(0.65 * h)]
        if middle[:, width // 2:].any() or not middle[:, :width // 2].any(axis=1).all():
            continue
        for px, py, pw, ph, _ in after:
            if (abs(py + ph - top - h) >= 0.18 * h or not 0.12 * h <= pw <= 0.37 * h
                    or not 0.6 * pw < ph < 1.5 * pw):
                continue
            if 0 < px - a - width < 0.35 * h:
                return after[after[:, 0] >= px + pw], px + pw, 'c. '
            if any(0 < ax - a - width < 0.3 * h and 0 < px - ax - aw < 0.3 * h
                   and abs(ay - top) < 0.15 * h and 0.85 * h <= ah <= 1.15 * h and 0.6 * h <= aw <= 1.2 * h
                   for ax, ay, aw, ah, _ in after):
                return after[after[:, 0] >= px + pw], px + pw, 'ca. '
    return after, left, ''


def _digit_boxes(rects, left, y, space):
    candidates = sorted(tuple(row) for row in rects if 0.13 * space < row[2] < 3 * space
                        and 0.7 * space < row[3] < 2.8 * space and abs(row[1] + row[3] / 2 - y) < 0.8 * space)
    digits = []
    right = left
    for x, top, w, h, _ in candidates:
        # A low equals sign can put the center of a round digit just above the search band.
        if abs(top + h / 2 - y) >= 0.56 * space:
            if not digits or x - right > 0.6 * space:
                continue
            _, first, _, height = digits[0]
            if max(abs(top - first), abs(top + h - first - height)) > 0.18 * space:
                continue
        # A comma or the lower part of a semicolon can follow the speed.
        if len(digits) >= 2 and h < 0.65 * digits[0][3] and top >= y:
            break
        if digits and x - right > 0.6 * space:
            if x - right > 2.2 * space or not any(right <= px < x and abs(py - y) < 0.4 * space
                       and pw >= 1.2 * ph and ph < 0.5 * space
                       for px, py, pw, ph, _ in rects):
                break
        elif x - right > 1.75 * space:
            break
        digits.append((x, top, w, h))
        right = x + w
    if (len(digits) >= 3 and digits[-1][3] > 1.10 * max(d[3] for d in digits[:-1])
            and (digits[-1][2] < 0.55 * digits[0][3]
                 or (digits[-1][3] > 1.6 * max(d[3] for d in digits[:-1])
                     and digits[-1][1] < min(d[1] for d in digits[:-1])))):
        # A closing bracket can share the upper edge of the first digit.
        digits.pop()
    # Two adjacent digits can share one connected component.
    joined = len(digits) == 1 and digits[0][2] > digits[0][3]
    if not joined and not 2 <= len(digits) <= 6:
        return None
    return digits


def _scan_rate(ink, rects, left, y, space):
    import numpy as np

    digits = _digit_boxes(rects, left, y, space)
    if not digits:
        return None
    joined = len(digits) == 1
    right = digits[-1][0] + digits[-1][2]
    left = digits[0][0]
    top = min(t for _, t, _, _ in digits)
    bottom = max(t + h for _, t, _, h in digits)
    if min(h for _, _, _, h in digits) < 0.7 * (bottom - top):
        return None
    crop = ink[top:bottom, left:right]
    h, w = crop.shape
    # A short dash between numbers can touch the next digit. Read the two speeds separately.
    if w >= 2.2 * h:
        thin = crop.sum(axis=0) <= 0.24 * h
        edges = np.flatnonzero(np.diff(np.r_[False, thin, False]))
        for a, b in edges.reshape(-1, 2):
            if not (0.24 * h < b - a < 1.6 * h and a >= 0.75 * h and w - b >= 0.75 * h):
                continue
            band = crop[round(0.25 * h):round(0.82 * h), a:b]
            if band.sum(axis=1).max() >= 0.25 * (b - a):
                # Keep the slanted digit edges. A digit joined to the dash has no separate edge.
                middle = (a + b) / 2
                a = max((x + width - left for x, _, width, _ in digits
                         if a <= x + width - left <= middle), default=a)
                b = min((x - left for x, _, _, _ in digits if middle <= x - left <= b), default=b)
                lo, hi = _speed(crop[:, :a]), _speed(crop[:, b:])
                if lo and hi and int(lo) < int(hi):
                    return lo + '-' + hi, top, right, bottom
                return None
    if len(digits) <= 3:
        rate = _speed(crop)
        # An italic pair can form one component beside a separate digit.
        pair = len(digits) == 2 and any(width > 1.2 * height for _, _, width, height in digits)
        if rate and (joined or len(rate) == len(digits) or (pair and len(rate) == 3)):
            return rate, top, right, bottom
    return None


def _scan_phrase_left(rects, left, top, bottom):
    # The note of a metronome mark can follow several words on the same baseline.
    h = bottom - top
    x, y, w, height, _ = rects.T
    row = rects[(x < left) & (x + w <= left) & (x > left - 22 * h)
                & (height >= 0.4 * h) & (height <= 1.45 * h) & (w <= 2.1 * h)
                & (abs(y + height - bottom) < 0.4 * h)]
    target = left
    count = 0
    gap = 2.7 * h
    for x0, _, width, height, _ in sorted(map(tuple, row), reverse=True):
        if target - x0 - width > gap:
            break
        # The opening parenthesis before a beat can have a larger gap to the left.
        gap = (1.2 if not count and width < 0.45 * h and height > h else 0.8) * h
        target = x0
        count += 1
    return int(target) if count >= 3 else int(left)


def _equals(space, rects):
    import numpy as np

    xs, ys, ws, hs, areas = rects.T
    bars = rects[(ws > 0.4 * space) & (ws < 1.8 * space) & (hs <= 0.42 * space)
                 & (hs < ws * 0.5) & (areas > 0.55 * ws * hs)]
    for x, top, w, h, _ in bars:
        lower = bars[(np.abs(bars[:, 0] - x) <= 0.13 * space) & (np.abs(bars[:, 2] - w) <= 0.22 * space)
                     & (bars[:, 1] > top + h) & (bars[:, 1] - top <= 0.68 * space)]
        if not len(lower):
            continue
        yield x, (top + lower[0, 1] + lower[0, 3]) / 2, w


def _joined_equals(ink, space, rects):
    """Detect two thick bars that touch at a few pixels."""
    _, _, ws, hs, areas = rects.T
    joined = rects[(ws > 0.65 * space) & (ws < 1.6 * space) & (hs > 0.36 * space) & (hs >= 3)
                   & (hs < 1.1 * ws) & (areas > 0.55 * ws * hs)]
    for x, top, w, h, _ in joined:
        rows = ink[top:top + h, x:x + w].mean(axis=1)
        if rows[:h // 3].max() <= 0.8 or rows[2 * h // 3:].max() <= 0.8:
            continue
        middle = rows[h // 3:2 * h // 3].min()
        y = top + h / 2
        if h < 0.95 * w:
            if middle < 0.25:
                yield x, y, w
        elif middle < 0.5 and w < space:
            # A thick pen can make the two bars nearly square. Require parentheses around the equation.
            sides = rects[(ws < 1.2 * space) & (hs > 1.8 * space) & (hs < 3.4 * space)
                          & (abs(rects[:, 1] + hs / 2 - y) < 0.5 * space)]
            if (any(1.5 * space < x - a < 4 * space for a in sides[:, 0])
                    and any(2.4 * space < a - x < 6 * space for a in sides[:, 0])):
                yield x, y, w


def _bracketed_beats(ink, space, rects):
    """A thick pen can fill the gap in an equals sign and leave the stem separate."""
    xs, ys, ws, hs, areas = rects.T
    blocks = rects[(ws > 0.5 * space) & (ws < space) & (hs > 0.55 * ws) & (hs < ws)
                   & (areas > 0.7 * ws * hs)]
    brackets = rects[(ws < 0.55 * space) & (hs > 1.2 * space) & (hs < 2.3 * space)]
    for x, top, w, h, _ in blocks:
        y = top + h / 2
        # Require parentheses around the beat and the number to exclude staff symbols.
        aligned = brackets[abs(brackets[:, 1] + brackets[:, 3] / 2 - y) < 0.3 * space]
        if not (any(1.5 * space < x - a < 4 * space for a in aligned[:, 0])
                and any(2.4 * space < a - x < 5 * space for a in aligned[:, 0])):
            continue
        heads = rects[(xs + ws < x) & (xs + ws > x - 1.25 * space)
                      & (ws > 0.65 * space) & (ws < 1.2 * space)
                      & (hs > 0.65 * ws) & (hs < 1.1 * ws) & (abs(ys + hs / 2 - y) < 0.9 * space)]
        for left, head_top, width, height, _ in heads:
            stems = rects[(abs(xs - left - width) < 0.2 * space) & (ws < 0.45 * space)
                          & (hs > 1.3 * space) & (hs < 3 * space)
                          & (ys + hs < head_top) & (ys + hs > head_top - 0.32 * space)]
            for sx, sy, sw, _, _ in stems:
                rect = (left, sy, sx + sw - left, head_top + height - sy, 0)
                if beat := _scan_beat(ink, rect):
                    yield beat, left, sy, x, y, w


def _scan_beats(ink, space, rects):
    from itertools import chain

    yield from _bracketed_beats(ink, space, rects)
    xs, _, ws, _, _ = rects.T
    for x, y, w in chain(_equals(space, rects), _joined_equals(ink, space, rects)):
        before = rects[(xs < x) & (xs > x - 3 * space) & (xs + ws <= x + 1)]
        for rect in before:
            left, btop, width, height, _ = rect
            detached = False
            # A handwritten head can end just below and to the left of a separate stem.
            if 0.7 * space < width < 1.4 * space and 0.5 * width < height < width:
                for sx, sy, sw, sh, _ in before:
                    if (abs(sx - left - width) < 0.2 * space and sw < 0.4 * space and sh > 1.2 * space
                            and abs(sy + sh - btop) < 0.2 * space):
                        width, height, btop = sx + sw - left, btop + height - sy, sy
                        rect = (left, btop, width, height, 0)
                        detached = True
                        break
            if not (0.35 * space <= width <= 2 * space and 1.2 * space <= height <= 4.5 * space
                    and 1.1 * width <= height <= 5 * width and y < btop + height < y + 1.75 * space):
                continue
            if height > round(4 * space):
                # A long stem must be thin and continuous above the head. Reject crossing strokes.
                stem = ink[btop:btop + height - width, left:left + width]
                if not stem.any(axis=1).all() or stem.any(axis=0).sum() > max(1, width / 8):
                    continue
            beat = _scan_beat(ink, rect)
            # A broad oval can have a short stem. Require a hollow head or a separate stem.
            if not beat or (beat != '𝅗𝅥' and not detached and (width > 1.6 * space or height < 1.8 * width)):
                continue
            if any(left + width <= px and abs(py + ph / 2 - (btop + height - width / 3)) < 0.4 * space
                   and 0.08 * space <= pw <= 0.45 * space and 0.6 * pw < ph < 1.5 * pw for px, py, pw, ph, _ in before):
                beat += '.'
            yield beat, left, btop, x, y, w


def _eighth(ink, rect):
    """An eighth note has a central stem, an upper right flag, and a lower left head."""
    x, top, w, h, _ = rect
    crop = ink[top:top + h, x:x + w]
    columns = crop.sum(axis=0)
    return (0.4 * w <= columns.argmax() <= 0.64 * w and columns.max() >= 0.75 * h
            and crop[:2 * h // 3, :w // 3].mean() < 0.03
            and crop[:2 * h // 3, 2 * w // 3:].mean() > 0.08
            and crop[3 * h // 4:, :w // 3].mean() > 0.3
            and crop[3 * h // 4:, 2 * w // 3:].mean() < 0.06)


def _eighth_pairs(ink, space, rects):
    _, _, ws, hs, _ = rects.T
    flagged = rects[(ws > space) & (ws < 2.6 * space) & (hs > 1.5 * ws)
                    & (hs < 2.7 * ws) & (hs < 5 * space)]
    for x, y, w in _equals(space, rects):
        nearby = [r for r in flagged if abs(r[0] - x) < 4 * space
                  and y < r[1] + r[3] < y + space and _eighth(ink, r)]
        for left, top, width, height, _ in nearby:
            if not 0 < x - left - width < 1.5 * space:
                continue
            for right, t, rw, rh, _ in nearby:
                if not (0 < right - x - w < 1.5 * space and abs(t - top) < 0.25 * space
                        and abs(rh - height) < 0.25 * space and abs(rw - width) < 0.25 * space):
                    continue
                yield (left, top, width, height), (right, t, rw, rh)


def _scan_relations(ink, space, rects, staves):
    for (left, top, _, height), (right, t, rw, rh) in _eighth_pairs(ink, space, rects):
        box = [int(left), int(min(top, t)), int(right + rw), int(max(top + height, t + rh))]
        if mark := _direction(staves, box, '♪ = ♪'):
            mark.update(target_x=mark['x'], metric_change=True)
            yield mark


def without_beats(layers: dict, heads: list[dict]) -> list[dict]:
    """Exclude metronome beats from the notes before the reader measures bar durations."""
    import cv2

    ink, space = layers['ink'], layers['space']

    def is_beat(head):
        if head.get('place', 0) <= 4 or head.get('ledgers'):
            return False
        # Only inspect ink around a possible beat. A tight equals sign can resemble two ledger lines.
        cx, cy = head['cx'], head['cy']
        x0, y0 = max(0, round(cx - 7 * space)), max(0, round(cy - 5 * space))
        crop = ink[y0:round(cy + 2 * space), x0:round(cx + 16 * space)]
        if not crop.size:
            return False
        rects = cv2.connectedComponentsWithStats(crop)[2][1:]
        for pair in _eighth_pairs(crop, space, rects):
            if any(x <= cx - x0 < x + w and top + 0.7 * h < cy - y0 < top + h for x, top, w, h in pair):
                return True
        for _, left, _, x, y, w in _scan_beats(crop, space, rects):
            if left <= cx - x0 <= min(x, left + 1.6 * space) and abs(cy - y0 - y) < 1.3 * space:
                after, start, _ = _after_equals(crop, rects, x, y, w, space)
                if _digit_boxes(after, start, y, space):
                    return True
        return False

    return [head for head in heads if not is_beat(head)]


def _broken_beats(ink, space, rects):
    """A faint stem can separate from a half note when the equals sign has joined bars."""
    xs, ys, ws, hs, areas = rects.T
    joined = rects[(ws > 0.65 * space) & (ws < 1.6 * space) & (hs > 0.36 * space)
                   & (hs < 0.74 * ws) & (areas > 0.65 * ws * hs)]
    for x, top, w, h, _ in joined:
        y = top + h / 2
        heads = rects[(xs + ws < x) & (xs + ws > x - 0.7 * space)
                      & (ws > 0.7 * space) & (ws < 1.4 * space)
                      & (hs > 0.6 * ws) & (hs < ws) & (abs(ys + hs / 2 - y) < 0.4 * space)]
        for left, head_top, width, height, _ in heads:
            stems = rects[(abs(xs + ws - left - width) < 0.16 * space) & (ws <= 0.2 * space)
                          & (hs > 0.8 * space) & (hs < 3 * space)
                          & (ys + hs < head_top) & (ys + hs > head_top - 0.3 * space)]
            for _, stem_top, _, _, _ in stems:
                rect = (left, stem_top, width, head_top + height - stem_top, 0)
                if _scan_beat(ink, rect) == '𝅗𝅥':
                    after = rects[(xs >= x + w) & (xs < x + 6 * space)]
                    if _digit_boxes(after, x + w, y, space):
                        yield '𝅗𝅥', left, stem_top, x, y, w


def beat_tops(ink, space: float) -> list[tuple[int, int]]:
    """Find the upper left corners of beats with an equals sign before page cropping and OCR."""
    import cv2

    rects = cv2.connectedComponentsWithStats(ink)[2][1:]
    return list(dict.fromkeys((int(left), int(top)) for find in (_scan_beats, _broken_beats)
                              for _, left, top, _, _, _ in find(ink, space, rects)))


def _scan_limits(ink, space, rects, words, staves):
    for first, speed, than, rate in zip(words, words[1:], words[2:], words[3:]):
        # OCR can join the beat and the first word. Verify the separate beat in the original image.
        if (speed['text'] not in ('faster', 'slower') or than['text'] != 'than'
                or not re.fullmatch(r'.?no', first['text']) or not re.fullmatch(r'[1-9][0-9]{1,2}', rate['text'])):
            continue
        if not all(0 <= b['x0'] - a['x1'] <= 2 * space and abs(b['bottom'] - a['bottom']) < space
                   for a, b in ((first, speed), (speed, than), (than, rate))):
            continue
        for rect in rects:
            left, top, width, height, _ = rect
            if (not 0.35 * space <= width <= 1.6 * space or not 1.8 * width <= height <= 5 * width
                    or not -0.25 * space <= first['x0'] - left <= 3 * space
                    or abs(top + height - first['bottom']) > 0.5 * space):
                continue
            if beat := _scan_beat(ink, rect):
                text = f"{beat} no {speed['text']} than {rate['text']}"
                box = [int(left), int(top), rate['x1'], rate['bottom']]
                if mark := _direction(staves, box, text):
                    mark['target_x'] = _scan_phrase_left(rects, left, top, rate['bottom'])
                    yield mark
                    break


def _faded_beats(ink, space, rects):
    """A low resolution heading can retain only the lower bar of the equals sign."""
    xs, _, ws, hs, areas = rects.T
    bars = rects[(ws > 0.35 * space) & (ws < space) & (hs <= 0.25 * space)
                 & (hs <= 0.5 * ws) & (areas > 0.75 * ws * hs)]
    for x, top, w, h, _ in bars:
        y = top + h / 2
        before = rects[(xs + ws < x) & (xs + ws > x - 0.7 * space) & (ws > 0.5 * space)
                       & (ws < 1.4 * space) & (hs > 2 * ws) & (hs < 4 * ws)]
        for rect in before:
            left, stem_top, _, height, _ = rect
            if not 0 < stem_top + height - y < 0.65 * space or not (beat := _scan_beat(ink, rect)):
                continue
            after = rects[(xs >= x + w) & (xs < x + 6 * space)]
            digits = _digit_boxes(after, x + w, y, space)
            if not digits or digits[0][0] - x - w > 0.7 * space:
                continue
            # Require a preceding phrase and a common baseline for the beat and the digits.
            bottom = max(t + h for _, t, _, h in digits)
            if (abs(stem_top + height - bottom) < 0.2 * space
                    and _scan_phrase_left(rects, left, digits[0][1], bottom) < left):
                yield beat, left, stem_top, x, y, w


def _equation_candidates(ink, space, rects, digit_ink):
    for beat in _scan_beats(ink, space, rects):
        yield beat, ink
    if digit_ink is not None:
        # The darker mask recovers a detached stem. Use the original ink to separate the digits.
        for beat in _broken_beats(ink, space, rects):
            yield beat, digit_ink
        for beat in _faded_beats(ink, space, rects):
            yield beat, ink


def _scan_equations(ink, space, rects, staves, *, digit_ink=None):
    marks = []
    seen = set()
    for (beat, left, stem_top, x, y, w), mask in _equation_candidates(ink, space, rects, digit_ink):
        if (left, stem_top) in seen or (x, y) in seen:
            continue
        after, start, prefix = _after_equals(ink, rects, x, y, w, space)
        digits = _scan_rate(mask, after, start, y, space)
        if digits:
            rate, t, right, bottom = digits
            mark = _direction(staves, [int(left), int(t), int(right), int(bottom)], f'{beat} = {prefix}{rate}')
            if mark:
                if not mark['opening']:
                    mark['target_x'] = _scan_phrase_left(rects, left, t, bottom)
                marks.append(mark)
                seen.update(((left, stem_top), (x, y)))
    return marks


def scan(layers: dict, staves: list[dict], words: list[dict] | None = None) -> list[dict]:
    """Read a metronome mark above a staff only when the beat, equals sign, and digits agree."""
    import cv2

    ink, space = layers['ink'], layers['space']
    rects = cv2.connectedComponentsWithStats(ink)[2][1:]
    marks = list(_scan_limits(ink, space, rects, words, staves)) if words else []
    marks.extend(_scan_relations(ink, space, rects, staves))
    marks.extend(_scan_equations(ink, space, rects, staves))
    if staves and layers.get('grey') is not None and not any(m['staff'] == 0 for m in marks):
        # A light green equals sign can disappear from the binary image of the heading.
        top = round((staves[0].get('rows') or staves[0]['lines'])[0])
        if top > 0:
            for threshold in (160, 85):
                # A lower threshold can separate the bars of a blurred equals sign.
                heading = (layers['grey'][:top] < threshold).astype('uint8')
                rects = cv2.connectedComponentsWithStats(heading)[2][1:]
                beats = _scan_equations(heading, space, rects, staves[:1], digit_ink=ink)
                if beats:
                    marks.extend(beats)
                    break
    return _paired_beats(marks)
