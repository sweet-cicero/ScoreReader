"""Read tempo instructions near a staff or a metronome mark."""
from __future__ import annotations

import cv2
import numpy as np


def _conjunction(ink, start, end):
    """Compare an isolated letter in the gap with the last e in Vivace."""
    height = start['bottom'] - start['top']
    left, right = round(start['x1']), round(end['x0'])
    if left < height or not 0.6 * height < right - left < 2.4 * height:
        return None
    gap = ink[start['top']:start['bottom'], left:right]
    parts = cv2.connectedComponentsWithStats(gap)[2][1:].tolist()
    letters = [(x, y, w, h) for x, y, w, h, _ in parts if h > 0.4 * height]
    if len(letters) != 1:
        return None
    x, y, w, h = letters[0]
    if not (0.3 * height < w < 0.95 * height and x > 0 and x + w < right - left):
        return None
    source = ink[start['top']:start['bottom'], left - height:left]
    letter = gap[y:y + h, x:x + w]
    if np.ptp(letter) == 0 or cv2.matchTemplate(source, letter, cv2.TM_CCOEFF_NORMED).max() < 0.75:
        return None
    return dict(x0=left + x, x1=left + x + w, top=start['top'], bottom=start['bottom'], text='e')


def _final_period(ink, word: dict) -> bool:
    """Check the baseline of the last letter. A lyric comma extends below this line."""
    left, top, right, bottom = (round(word[k]) for k in ('x0', 'top', 'x1', 'bottom'))
    h = bottom - top
    # A crop through the middle of the last capital can leave the period outside the normal search area.
    reach = 0.8 if word['text'].lower() in ('d.c', 'd.s') else 0.5
    crop = ink[top:bottom, max(left, right - h):right + round(reach * h)]
    if not crop.size:
        return False
    parts = cv2.connectedComponentsWithStats(crop)[2][1:].tolist()
    edge = min(h, right - left)
    return any(0.12 * h < w < 0.33 * h and 0.7 * k <= w <= 1.4 * k and area > 0.5 * w * k
               and y > 0.45 * h and x + w >= edge - 0.1 * h
               and any(a <= edge and 0 <= x - a - width < 0.42 * h and height > 0.55 * h
                       and abs(y + k - b - height) < 0.1 * h for a, b, width, height, _ in parts)
               for x, y, w, k, area in parts)


def _rising_phrase(ink, words, last):
    """Read both words together when the handwriting rises toward the right."""
    from .ocr import _line

    h = last['bottom'] - last['top']
    for first in words:
        rise = first['top'] - last['top']
        if not (first['text'].lower().startswith('s') and 0 < last['x0'] - first['x1'] < 0.75 * h
                and 0.25 * h < rise < h and 0.7 * h < first['bottom'] - first['top'] < 1.4 * h):
            continue
        run = (last['x0'] + last['x1'] - first['x0'] - first['x1']) / 2
        angle = round(np.degrees(np.arctan2(rise, run)))
        # Include the descender of the y even when the staff cut interrupted the stroke.
        pad = round(0.3 * h)
        crop = ink[max(0, round(last['top'] - 0.1 * h)):round(first['bottom'] + 0.65 * h),
                   max(0, round(first['x0']) - pad):round(last['x1']) + pad]
        if not crop.size:
            continue
        height, width = crop.shape
        for tilt in (angle, angle + 2, angle - 2):
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -tilt, 1)
            matrix[1, 2] += 0.5
            raw = cv2.warpAffine(255 - 255 * crop, matrix, (width, height), borderValue=255)
            try:
                result = _line(raw, lang='eng', psm='7')
            except OSError:
                return
            if len(result) == 2 and result[0][0].lower() == 'stay':
                first.update(text='stay', top=last['top'])
                last.update(text='fast', bottom=first['bottom'])
                return


def _confirm(ink, first, last, expected, *, right=None, scale=1.0):
    """Read a short instruction on a separate line without the surrounding lyrics."""
    from .ocr import _line

    left = max(0, round(first['x0']))
    crop = ink[first['top']:first['bottom'], left:right or round(last['x1'])]
    if not crop.size:
        return False
    h, w = crop.shape
    transform = np.float32([[scale, 0, 15], [0, scale, 12]])
    tile = cv2.warpAffine(255 - 255 * crop, transform, (round(w * scale) + 30, round(h * scale) + 24),
                          borderValue=255)
    try:
        retry = _line(tile, lang='eng', psm='7')
    except OSError:
        return False
    text = ' '.join(item[0] for item in retry).replace('( ', '(').replace(' )', ')')
    return text.lower() == expected.lower() and all(item[3] >= 40 for item in retry)


def _retry_short(ink, words, word):
    """Check damaged letters and punctuation before accepting a tempo or repeat instruction."""
    text = word['text'].lower()
    if len(text) == 5 and text.startswith('la') and text.endswith('go') and text != 'largo':
        if _confirm(ink, word, word, 'Largo'):
            word['text'] = 'Largo'
    elif text in ('time!', 'time.'):
        h = word['bottom'] - word['top']
        if (any(w['text'].lower() == 'last' and 0 <= word['x0'] - w['x1'] < h
                and abs(w['bottom'] - word['bottom']) < 0.25 * h for w in words)
                and _confirm(ink, word, word, 'time:')):
            word['text'] = 'time:'
    elif text.startswith('(bro') and 6 <= len(text) <= 10 and not text.endswith(')'):
        # The last letter and the closing parenthesis can fall outside the first crop.
        h = word['bottom'] - word['top']
        end = round(word['x1'])
        gap = ink[word['top']:word['bottom'], end:end + h]
        if not gap.size:
            return
        for x, _, w, height, _ in cv2.connectedComponentsWithStats(gap)[2][1:].tolist():
            right = end + x + w
            if (height > 0.75 * h and 0.13 * h < w < 0.6 * h
                    and _confirm(ink, word, word, '(broaden)', right=right, scale=1.5)):
                word.update(text='(broaden)', x1=right)
                break


def _retry_italics(ink, words, first):
    """Check a damaged italic letter against a second reading of the complete phrase."""
    from .ocr import _line

    text = first['text'].lower()
    if text.startswith('legg'):
        row = sorted((w for w in words if w['x0'] >= first['x1'] and w['top'] == first['top']
                      and w['bottom'] == first['bottom']), key=lambda w: w['x0'])
        if len(row) < 2 or row[0]['text'].lower() != 'con':
            return
        last = row[1]
        names = ('leggiera', 'leggiero')
        tail = last['text'].lower()
        if tail != 'moto':
            if (text in names and len(tail) == 4 and sum(a != b for a, b in zip(tail, 'moto')) == 1
                    and _confirm(ink, first, last, text + ' con moto')):
                last['text'] = 'moto'
            return
    else:
        last = first
        names = ('sostenuto',)
    if not any(len(name) == len(text) and sum(a != b for a, b in zip(name, text)) == 1 for name in names):
        return
    crop = ink[first['top']:first['bottom'], max(0, round(first['x0'])):round(last['x1'])]
    if not crop.size:
        return
    h, w = crop.shape
    matrix = np.float32([[1, 0.2, 12 - 0.1 * h], [0, 1, 8]])
    upright = cv2.warpAffine(255 - 255 * crop, matrix, (w + 24, h + 16), borderValue=255)
    try:
        retry = _line(upright, lang='eng', psm='7')
    except OSError:
        return
    if retry and retry[0][0].lower() in names and retry[0][3] >= 50:
        first['text'] = retry[0][0]


def restore_words(ink, words: list[dict]) -> None:
    """Check the spaces around single letters that OCR can join to a tempo or omit."""
    for word in words.copy():
        _retry_short(ink, words, word)
        text = word['text']
        if text.lower() in ('rit', 'rit,', 'ritard', 'ritard,', 'd.c', 'd.s') and _final_period(ink, word):
            word['text'] = text.rstrip(',') + '.'
        if text.lower().startswith(('legg', 'sost')):
            _retry_italics(ink, words, word)
        if text.lower() == 'fast':
            _rising_phrase(ink, words, word)
        if text.lower() == 'atempo':
            crop = ink[word['top']:word['bottom'], max(0, round(word['x0'])):round(word['x1'])]
            spans = np.flatnonzero(np.diff(np.r_[False, crop.any(axis=0), False])).reshape(-1, 2)
            if len(spans) > 1 and spans[1, 0] - spans[0, 1] > 0.23 * len(crop):
                word['text'] = text[:1] + ' ' + text[1:]
        if text.lower() != 'vivace':
            continue
        height = word['bottom'] - word['top']
        row = sorted((w for w in words if w['x0'] >= word['x1']
                      and abs(w['top'] - word['top']) < 0.3 * height), key=lambda w: w['x0'])
        if len(row) < 2 or row[0]['text'].lower() != 'leggiero' or row[1]['text'].lower() not in (
                'possibile', 'pussibile'):
            continue
        if row[1]['x0'] - row[0]['x1'] > height:
            continue
        if conjunction := _conjunction(ink, word, row[0]):
            # Descenders can move the bottom of leggiero to a different OCR row.
            word['bottom'] = conjunction['bottom'] = row[0]['bottom']
            words.append(conjunction)
            if row[1]['text'] == 'pussibile':
                row[1]['text'] = 'possibile'


def _cross(crop) -> bool:
    """The horizontal stroke must cross the stem of the t."""
    h, w = crop.shape
    center = crop[h // 4:3 * h // 4].sum(axis=1)
    if max(center) < 0.63 * w:
        return False
    for end in (crop[:max(2, h // 7)], crop[-max(2, h // 7):]):
        columns = np.flatnonzero(end.any(axis=0))
        if not len(columns) or len(columns) > 0.65 * w or not 0.2 * w < columns.mean() < 0.8 * w:
            return False
    return True


def _initial(parts: list, cross: list):
    """Use the dot above the i to distinguish a small r from a capital R."""
    x, y, _, height, _ = cross
    for ix, iy, iw, ih, _ in parts:
        if not (-0.2 * height < x - ix - iw < 0.4 * height and 0.1 * height < iw < 0.64 * height
                and 0.3 * height < ih < 0.8 * height and abs(iy + ih - y - height) < 0.22 * height):
            continue
        dotted = any(abs(a + w / 2 - ix - iw / 2) < 0.18 * height and 0.1 * height <= w < 0.34 * height
                     and 0.1 * height <= h < 0.34 * height and y - 0.15 * height < b < iy - 0.15 * height
                     for a, b, w, h, _ in parts)
        for a, b, w, h, _ in parts:
            if not (0.62 * height < h <= 1.45 * height and abs(y + height - b - h) <= 0.24 * height
                    and -0.16 * height <= ix - a - w <= 0.4 * height and 0.35 * height < w < 1.3 * height):
                continue
            if dotted or (w >= 0.7 * height and h >= 0.9 * height):
                return a, b, h, 'rit.' if dotted else 'Rit.'
    return None


def _parentheses(strip, parts, first, period, space):
    """Check for an opening curve joined to the r and a closing curve after the period."""
    x, y, height, text = first
    if text != 'rit.' or height < 1.1 * space:
        return None
    start = strip[y:y + height, x:x + round(0.42 * height)]
    if (not start.size or start[:height // 10, :max(1, height // 10)].any()
            or not start[height // 3:2 * height // 3, :height // 6].any()
            or not start[:height // 4, height // 5:].any()):
        return None
    for a, b, w, h, _ in parts:
        if not (0 < a - period < 0.55 * space and abs(b - y) < 0.3 * space
                and abs(h - height) < 0.3 * space and 0.18 * h < w < 0.6 * h):
            continue
        end = strip[b:b + h, a:a + w]
        if (end[:h // 5, :w // 2].any() and end[-h // 5:, :w // 2].any()
                and end[h // 3:2 * h // 3, 2 * w // 3:].any()
                and not end[h // 3:2 * h // 3, :w // 3].any()):
            return a + w
    return None


def _joined_initial(crop) -> bool:
    """The i touches the bowl of the R. Three strokes remain below the join."""
    h, w = crop.shape
    for fraction, count in ((0.35, 2), (0.75, 3)):
        row = crop[round(fraction * h)] > 0
        starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
        if len(starts) != count or starts[0] > 0.25 * w or starts[-1] < 0.5 * w:
            return False
    return True


def _before_dim(strip, parts, space, left, top, staff, dim):
    """Check for a handwritten Rit without a period before a diminuendo."""
    for a, b, width, height, _ in parts:
        if not (0.65 * space < width < 1.4 * space and 0.8 * space < height < 1.6 * space
                and 2 * space < dim['x'] - left - a < 14 * space
                and abs(dim['y'] - top - b - height / 2) < 1.1 * space
                and _cross(strip[b:b + height, a:a + width])):
            continue
        for x, y, w, h, _ in parts:
            if (0 <= a - x - w < 0.4 * space and 1.1 * height < h < 1.8 * height
                    and 0.85 * h < w < 1.45 * h and abs(y + h - b - height) < 0.26 * h
                    and _joined_initial(strip[y:y + h, x:x + w])):
                x0, x1 = x + left, a + width + left
                y0, y1 = min(b, y) + top, max(b + height, y + h) + top
                return dict(mark='ritardando', text='Rit', staff=staff, target_x=x0 + space,
                            x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
    return None


def _joined_rit(strip, parts, box):
    """Check all three letters when the foot of an italic i touches the t."""
    x, y, w, h, _ = box
    period = next((a + width for a, b, width, height, area in parts
                   if 0 <= a - x - w <= 0.38 * h and abs(b + height - y - h) < 0.15 * h
                   and 0.12 * h < min(width, height) <= max(width, height) < 0.4 * h
                   and area > 0.5 * width * height), None)
    if not period or not any(0.45 * w < a + width / 2 - x < 0.79 * w
                             and -0.17 * h < y - b - height < 0.4 * h
                             and 0.12 * h < min(width, height) <= max(width, height) < 0.4 * h
                             and area > 0.5 * width * height for a, b, width, height, area in parts):
        return None
    letters = strip[y:y + h, x:x + w]
    # The t rises above the r. The shoulder and crossbar align below its top.
    if (letters[:max(1, h // 10), :w // 2].any() or not letters[0, 2 * w // 3:].any()
            or letters[:h // 2].sum(axis=1).max() < 0.66 * w):
        return None
    row = letters[h // 2] > 0
    strokes = np.flatnonzero(row & ~np.r_[False, row[:-1]])
    if (len(strokes) == 3 and strokes[0] < 0.24 * w and 0.3 * w < strokes[1] < 0.61 * w
            and 0.62 * w < strokes[2] < 0.93 * w):
        return period
    return None


def _italic_rit(strip, parts, space, left, top, staff):
    """Identify italic tempo changes from the strokes and the separate dot above the i."""
    for x, y, w, h, area in parts:
        if 0.85 * space < h < 1.85 * space and 1.42 * h <= w < 2.6 * h and 0.23 < area / (w * h) < 0.64:
            stop = _joined_rit(strip, parts, (x, y, w, h, area))
            if stop:
                x0, x1 = left + x, left + stop
                y0, y1 = top + y, top + y + h
                yield dict(mark='ritardando', text='rit.', staff=staff, target_x=x0 + space,
                           x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
            continue
        if not (0.75 * space < h < 1.15 * space and 1.02 * h < w < 1.42 * h
                and 0.4 * h * w < area < 0.68 * h * w):
            continue
        pair = strip[y:y + h, x:x + w]
        # The two legs separate below the shoulder. The stroke at the top joins both legs.
        if pair[:h // 3].sum(axis=1).max() < 0.68 * w:
            continue
        row = pair[round(0.65 * h)] > 0
        legs = np.flatnonzero(row & ~np.r_[False, row[:-1]])
        if len(legs) != 2 or legs[0] > 0.22 * w or legs[1] < 0.48 * w:
            continue
        if not any(abs(a + width / 2 - x - w) < 0.19 * h and 0.15 * h < y - b - height / 2 < 0.56 * h
                   and 0.12 * h < min(width, height) <= max(width, height) < 0.38 * h
                   and size >= 0.55 * width * height for a, b, width, height, size in parts):
            continue
        for a, b, width, height, size in parts:
            if not (-0.12 * h < a - x - w < 0.26 * h and 1.1 * h < height < 1.62 * h
                    and 0.4 * h < width < 0.9 * h and abs(b + height - y - h) < 0.18 * h
                    and 0.25 * h * height < size < 0.46 * h * height):
                continue
            cross = strip[b:b + height, a:a + width]
            if cross[height // 4:height // 2].sum(axis=1).max() < 0.35 * h:
                continue
            stop = next((u + k for u, v, k, j, _ in parts if 0 <= u - a - width <= 0.35 * h
                         and abs(v + j - y - h) < 0.15 * h and 0.15 * h < min(k, j) <= max(k, j) < 0.35 * h), None)
            # A period that touches the foot of the t leaves a second bulge after the narrow join.
            if not stop and width > 0.7 * h:
                foot = cross[-height // 3:].sum(axis=0)
                if min(foot[width // 2:2 * width // 3]) < 0.75 * max(foot[2 * width // 3:]):
                    stop = a + width
            x0, x1 = left + x, left + (stop or a + width)
            y0, y1 = top + b, top + max(b + height, y + h)
            yield dict(mark='ritardando', text='rit.' if stop else 'rit', staff=staff, target_x=x0 + space,
                       x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
            break


def _above_clef(strip, parts, space):
    """Separate a tempo word from a tall clef and any pen strokes above the letters."""
    edge = strip.shape[0]
    letters = sorted((x, y, w, h) for x, y, w, h, _ in parts if x < 18 * space
                     and 0.25 * space < w < 1.4 * space and 0.55 * space < h < 1.8 * space
                     and edge - y - h < 2.4 * space)
    for i, (x, y, w, h) in enumerate(letters):
        if x > 7 * space:
            break
        # When the word touches the staff line, require a gap between the clef and the first letter.
        gap = 0.5 * space if edge - y - h <= 0.48 * space else 0
        if not any(gap < x - a - k < space and b + j == edge and b < y + h
                   for a, b, k, j, _ in parts):
            continue
        run = letters[i:i + 1]
        for a, b, k, j in letters[i + 1:]:
            if a - run[-1][0] - run[-1][2] > 0.45 * space or abs(b + j - y - h) > 0.5 * space:
                break
            run.append((a, b, k, j))
        if len(run) >= 5 and sum(abs(b + j - y - h) < 0.18 * space for a, b, k, j in run) >= 4:
            return x, min(b for _, b, _, _ in run), max(a + k for a, _, k, _ in run), max(b + j for _, b, _, j in run)
    return None


def _tempo_word(strip, box, left, top, staff, space):
    from .expression import _TEMPOS, normalize
    from .ocr import _line

    x, y, a, b = box
    raw = cv2.copyMakeBorder(255 - 255 * strip[y:b, x:a], 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        result = _line(raw, lang='eng', psm='7')
    except OSError:
        return None
    if len(result) != 1 or result[0][3] < 65:
        return None
    text = result[0][0]
    mark = normalize(text)
    if mark in _TEMPOS and text.istitle():
        return dict(mark=mark, text=text, staff=staff, target_x=left + x + space,
                    x=left + (x + a) / 2, y=top + (y + b) / 2, box=[left + x, top + y, left + a, top + b])
    return None


def _tempo_above_dynamic(ink, staff, space, edge, index, dynamics):
    """Separate a capital letter from a dynamic that touches its lower left corner."""
    from .dynamics import LEVELS

    for mark in dynamics:
        if mark['mark'] not in LEVELS or not 0.5 < (edge - mark['y']) / space < 4:
            continue
        if not staff['x0'] <= mark['x'] <= staff['x1']:
            continue
        left = max(0, round(mark['x'] - 3 * space))
        top = max(0, round(mark['y'] - 5 * space))
        strip = ink[top:edge, left:round(mark['x'] + 14 * space)]
        if not strip.size:
            continue
        parts = cv2.connectedComponentsWithStats(strip)[2][1:].tolist()
        for x, y, w, h, _ in parts:
            if not (x <= mark['x'] - left < x + w and y < mark['y'] - top < y + h
                    and 2.4 * space < h < 6.8 * space and 1.4 * space < w < 5.5 * space):
                continue
            # Read the baseline from the separate letters on the right.
            letters = sorted((a, b, c, d) for a, b, c, d, _ in parts
                             if a >= x + w - 0.15 * space and 0.25 * space < c < 2.1 * space
                             and 0.7 * space < d < 2.1 * space and abs(b - y) < 0.85 * space)
            run = []
            end = x + w
            for a, b, c, d in letters:
                if a - end > 0.6 * space or (run and abs(b + d - run[0]) > 0.3 * space):
                    break
                run.append(b + d)
                end = a + c
            if len(run) < 4 or not 1.1 * space < max(run) - y < 2.2 * space:
                continue
            start = max(x, round(letters[0][0] - 1.35 * space))
            if tempo := _tempo_word(strip, (start, y, end, max(run)), left, top, index, space):
                yield tempo


def _script_rit(strip, parts, space, left, top, staff):
    """Find a cursive rit. above a staff. The period can touch the crossbar."""
    if space < 10:
        return
    dots = [(x, y, w, h) for x, y, w, h, area in parts
            if 0.15 * space < min(w, h) <= max(w, h) < 0.41 * space and area > 0.55 * w * h]
    for x, y, w, h in dots:
        dot = x + w / 2
        for tx, ty, tw, th, area in parts:
            if (not -0.18 * space < ty - y < 0.19 * space or not 0.69 * space < th < 1.47 * space
                    or not 0.55 * space < tx + tw - dot < 1.48 * space):
                continue
            # A connected r and i form a low shoulder to the left of the t.
            merged = 1.27 * space < dot - tx < 2.45 * space
            if merged:
                if not (2 * space < tw < 3.65 * space and 0.21 < area / (tw * th) < 0.49):
                    continue
                start, bottom = tx, ty + th
            else:
                if not (-0.26 * space < tx - dot < 0.32 * space and 0.5 * space < tw < 1.26 * space):
                    continue
                initials = [(a, b + d) for a, b, c, d, n in parts
                            if 1.23 * space < dot - a < 2.3 * space and 0.27 * space < b - y < 0.82 * space
                            and 0.44 * space < d < 0.92 * space and 0.7 * space < c < 3 * space
                            and -0.52 * space < a + c - dot < 1.24 * space and 0.25 < n / (c * d) < 0.63]
                if len(initials) != 1:
                    continue
                start, bottom = initials[0]
            end = tx + tw
            period = next((a + c for a, b, c, d in dots if -0.09 * space < a - end < 0.38 * space
                           and 0.72 * space < b + d - y < 1.45 * space
                           and abs(b + d - bottom) < 0.33 * space), None)
            if not period and not merged:
                continue
            height = bottom - ty
            if not 0.93 * space < height < 1.46 * space:
                continue
            body = strip[ty:bottom, start:end]
            mid = round(dot - start)
            # The upper stroke of the t rises above the first two letters.
            if body[:round(height * 0.26), :mid - w].any():
                continue
            cross = body[:, mid + w // 2:] if merged else strip[ty:bottom, tx:end]
            if (not cross[:max(1, height // 5)].any() or not cross.size
                    or cross[height // 3:2 * height // 3].sum(axis=1).max() < 0.46 * space):
                continue
            prefix = body[height // 3:, :mid]
            if (prefix.any(axis=0).mean() < 0.8 or not 0.23 < prefix.mean() < 0.53
                    or not prefix[-max(1, height // 5):, :mid // 3].any()):
                continue
            if not period:
                # A joined period has ink below the right tip of the crossbar.
                if not cross[round(0.65 * height):, -max(1, w):].any():
                    continue
            x0, x1 = left + start, left + (period or end)
            y0, y1 = top + min(ty, y), top + bottom
            yield dict(mark='ritardando', text='rit.', staff=staff, target_x=(x0 + x1) / 2,
                       x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
            break


def _large_rit(strip, space, left, top, staff):
    """Read a large handwritten rit. above the ison letters."""
    if space < 10 or strip.shape[0] < 4.5 * space:
        return
    parts = cv2.connectedComponentsWithStats(strip)[2][1:].tolist()
    dots = [(x + w / 2, y + h / 2) for x, y, w, h, n in parts
            if 0.29 * space < min(w, h) <= max(w, h) < 0.89 * space
            and min(w, h) > 0.55 * max(w, h) and n > 0.55 * w * h]
    if len(dots) < 2:
        return
    for x, y, w, h, area in parts:
        if (not 1.9 * space < h < 3.2 * space or not 0.38 * h < w < 0.78 * h
                or not 0.27 < area / (w * h) < 0.6 or y < 1
                or not 2.1 * space < len(strip) - y - h < 4.25 * space):
            continue
        # The t has a high crossbar and a continuous vertical stroke.
        cross = strip[y:y + h, x:x + w]
        if (cross[h // 5:h // 2].mean(axis=1).max() < 0.77
                or cross.mean(axis=0).max() < 0.73 or cross[:h // 5].mean() > 0.55
                or cross[h // 2:3 * h // 4].mean() > 0.56):
            continue
        stops = [(u, v) for u, v in dots if 0.12 * h < u - x - w < 0.5 * h and 0.57 * h < v - y < h]
        points = [(u, v) for u, v in dots if -0.33 * h < u - x < 0.13 * h and 0 < v - y < 0.32 * h]
        if len(stops) != 1 or len(points) != 1:
            continue
        dot, dot_y = points[0]
        for a, b, c, d, n in parts:
            if (not 0.62 * h < dot - a < 1.23 * h or not -0.1 * h < b - dot_y < 0.32 * h
                    or not -0.12 * h < a + c - dot < 0.39 * h or not 0.48 * h < d < 0.89 * h
                    or not 0.3 < n / (c * d) < 0.61 or abs(b + d - y - h) > 0.24 * h):
                continue
            # The r and i share a shoulder. Require both uprights below it.
            body = strip[b + d // 3:b + 3 * d // 4, a:a + c]
            cols = np.flatnonzero(body.mean(axis=0) > 0.67)
            if len(cols) < 2 or np.diff(cols).max() < 0.12 * h or cols[0] > 0.28 * c:
                continue
            x0, x1 = left + a, left + round(stops[0][0] + h * 0.1)
            y0, y1 = top + y, top + y + h
            yield dict(mark='ritardando', text='rit.', staff=staff, target_x=(x0 + x1) / 2,
                       x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
            break


def _small_cap_rit(grey, space, left, top, staff):
    """Read a large R followed by small capitals and a period above the staff."""
    if space < 12 or len(grey) < 3.5 * space or grey.shape[1] < 6 * space:
        return
    # The baseline can touch the top staff line. Exclude the line before closing gaps in the pencil strokes.
    band = grey[-round(3.5 * space):-round(0.14 * space)]
    size = round(0.16 * space) | 1
    ink = cv2.morphologyEx((band < 249).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    rects = cv2.connectedComponentsWithStats(ink)[2][1:]
    xs, ys, ws, hs, areas = rects.T
    initials = rects[(hs > 1.8 * space) & (hs < 3.2 * space) & (ws > 0.55 * hs) & (ws < 1.12 * hs)
                     & (areas > 0.15 * hs * ws) & (areas < 0.42 * hs * ws) & (ys + hs >= len(band) - 0.2 * space)]
    for x, y, w, h, _ in initials.tolist():
        # Require an upright, an open center in the bowl, and a separate leg on the right.
        cap = ink[y:y + h, x:x + w]
        if (cap[h // 3:, :w // 3].any(axis=1).mean() < 0.85
                or cap[h // 5:h // 2, 2 * w // 3:].any(axis=1).mean() < 0.65
                or cap[h // 4:h // 2, 2 * w // 5:3 * w // 5].mean() > 0.25
                or cap[4 * h // 5:, 2 * w // 3:].any(axis=1).mean() < 0.55
                or cap[4 * h // 5:, w // 3:w // 2].mean() > 0.18):
            continue
        parts = sorted((a, b, u, v) for a, b, u, v, n in rects.tolist()
                       if x + w < a < x + w + 2.4 * h and y + h / 2 < b and n > 0.025 * h**2)
        if len(parts) != 3:
            continue
        (a, b, u, v), (c, d, tw, th), (p, q, pw, ph) = parts
        if (not 0.2 * h < a - x - w < 0.8 * h or not 0.24 * h < v < 0.6 * h or not 0.16 * v < u < 0.8 * v
                or abs(d - b) > 0.15 * h or abs(th - v) > 0.15 * h or not 0.6 * th < tw < 1.9 * th
                or not a + u < c < a + u + 0.7 * h or not c + tw < p < c + tw + h
                or not 0.1 * h < ph < 0.27 * h or not 0.6 * ph < pw < 1.8 * ph
                or abs(q + ph - y - h) > 0.18 * h):
            continue
        # A break can separate the right end of the crossbar from the T.
        cross = ink[d:d + th, c:c + tw]
        if (cross[:th // 3].any(axis=0).mean() < 0.7 or cross[th // 2:].any(axis=1).mean() < 0.8
                or cross[th // 2:, :tw // 3].mean() > 0.12):
            continue
        x0, x1 = left + x, left + p + pw
        y0 = top + len(grey) - round(3.5 * space) + y
        yield dict(mark='ritardando', text='RIT.', staff=staff, target_x=x0, box=[x0, y0, x1, y0 + h],
                   x=(x0 + x1) / 2, y=y0 + h / 2)


def _pencil_rit(grey, space, left, top, staff):
    """Check faint handwriting between a slur and the staff above it."""
    if not grey.size or space < 10:
        return
    # Separate light pencil strokes from dark stems, slurs and printed words.
    dark = cv2.dilate((grey < 62).astype('uint8'), np.ones((3, 3), np.uint8))
    ink = (grey < 236).astype('uint8') & (1 - dark)
    rects = cv2.connectedComponentsWithStats(ink)[2][1:]
    xs, ys, ws, hs, areas = rects.T
    initials = rects[(hs > 1.2 * space) & (hs < 2.7 * space) & (ws > 0.85 * hs) & (ws < 1.55 * hs)
                     & (areas > 0.1 * hs * ws) & (areas < 0.38 * hs * ws)]
    for x, y, w, h, _ in initials.tolist():
        # The R and i join at the baseline. The dot sits near the right edge of the pair.
        if not np.any((abs(xs + ws / 2 - x - w) < 0.16 * h) & (abs(ys + hs / 2 - y) < 0.21 * h)
                      & (hs > 0.1 * h) & (hs < 0.28 * h) & (ws > 0.06 * h) & (ws < 0.22 * h)):
            continue
        pair = ink[y:y + h, x:x + w]
        if (pair[:, :w // 4].any(axis=1).mean() < 0.65
                or pair[h // 5:h // 2, w // 2:].any(axis=1).mean() < 0.7):
            continue
        # A sloping crossbar can meet the vertical stroke at the top of a capital T.
        tails = rects[(xs >= x + w) & (xs - x - w < 0.4 * h) & (abs(ys - y) < 0.3 * h)
                      & (hs > 0.7 * h) & (hs < 1.25 * h) & (ws > 0.45 * h) & (ws < h)]
        for a, b, width, height, _ in tails.tolist():
            cross = ink[b:b + height, a:a + width]
            stem = cross[height // 2:]
            end = np.flatnonzero(stem.any(axis=0))
            if (cross[:height // 2].any(axis=0).mean() < 0.9 or stem.any(axis=1).mean() < 0.9
                    or len(end) > 0.36 * width or not 0.2 * width < end.mean() < 0.8 * width):
                continue
            x0, x1 = x + left, a + width + left
            y0, y1 = min(y, b) + top, max(y + h, b + height) + top
            yield dict(mark='ritardando', text='Rit', staff=staff, target_x=x0,
                       x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
            break


def _fractional_tempo(grey, left, top, staff, space):
    """Read a change of speed with a small numerator above a diagonal stroke."""
    from .ocr import _line

    # Thin the marker strokes to separate the letters from rules and stems.
    size = max(1, round(0.18 * space)) | 1
    ink = cv2.erode((grey < 150).astype(np.uint8), np.ones((size, size), np.uint8), borderValue=0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    glyphs = sorted(((x, y, w, h), i) for i, (x, y, w, h, area) in enumerate(stats.tolist())
                    if i and 0.17 * space < w < 2.3 * space and 0.44 * space < h < 2.7 * space
                    and area > 0.16 * space ** 2)
    # SLOWER BY and FASTER BY each have eight letters. The fraction adds three strokes.
    if len(glyphs) < 11:
        return None
    boxes = [box for box, _ in glyphs[:11]]
    letters = boxes[:8]
    baseline = letters[0][1] + letters[0][3]
    if any(h < space or abs(y + h - baseline) > 0.55 * space for x, y, w, h in letters):
        return None
    (x, y, w, h), (a, b, width, height), (u, v, dw, dh) = boxes[8:11]
    if not (w < 0.7 * h and 0.25 * height < h < 0.65 * height and y + h < v + dh
            and x - letters[-1][0] - letters[-1][2] < 1.5 * space and a < x + w + 0.5 * space
            and 1.6 * space < height and 0.25 * height < width < 0.75 * height
            and u < a + width + 0.4 * space and 0.45 * height < dh < height):
        return None
    # The diagonal runs down to the left between the two digits.
    slash = labels[b:b + height, a:a + width] == glyphs[9][1]
    third = height // 3
    if np.nonzero(slash[:third])[1].mean() - np.nonzero(slash[-third:])[1].mean() < 0.35 * width:
        return None

    def read(group, mode):
        x0, y0 = min(z[0] for z in group), min(z[1] for z in group)
        x1, y1 = max(x + w for x, _, w, _ in group), max(y + h for _, y, _, h in group)
        tile = np.pad(255 - 255 * ink[y0:y1, x0:x1], round(space / 2), constant_values=255)
        return [z[0].lower() for z in _line(tile, lang='eng', psm=mode)]

    try:
        words = read(letters, '8')
        if len(words) != 2 or words[0] not in ('slower', 'faster') or read(letters[-2:], '7') != ['by']:
            return None
        digit = read(boxes[10:11], '7')
    except OSError:
        return None
    if len(digit) != 1 or len(digit[0]) != 1 or digit[0] not in '23456789':
        return None
    x0, x1 = left + letters[0][0], left + u + dw
    y0, y1 = top + min(z[1] for z in boxes), top + max(z[1] + z[3] for z in boxes)
    return dict(mark=words[0], text=f'{words[0].upper()} BY 1/{digit[0]}', staff=staff, target_x=x0,
                x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])


def _a_bit_faster(grey, space, left, top, staff):
    """Check two lines of faint pencil above the notes of a tempo change."""
    if space < 12 or len(grey) < 4 * space:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats((grey < 245).astype(np.uint8))
    letters = [(x, y, w, h, k) for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1)
               if .75 * space < h < 2.4 * space and .15 * w * h < area < .62 * w * h]
    for x, y, w, h, k in letters:
        if not (1.3 * space < h and 2.25 * h < w < 3.4 * h and 1.6 * h < y):
            continue
        # The f and crossed t extend above the other letters in faster.
        word = labels[y:y+h, x:x+w] == k
        if (word[:, :w // 5].sum(axis=0).max() < .54 * h
                or word[:, w // 2:round(.63 * w)].sum(axis=0).max() < .64 * h
                or not word[:h // 5, :w // 4].any() or word[:h // 3, w // 4:w // 2].any()
                or not word[h // 3:2 * h // 3, -w // 8:].any()):
            continue
        # The capital A has a closed counter. The b and short t finish on the same line.
        row = sorted((a, b, u, v, j) for a, b, u, v, j in letters
                     if x - 1.6 * h < a < x + w and .12 * h < y - b - v < .65 * h)
        if len(row) != 3:
            continue
        (a, b, u, v, j), (c, d, p, q, index), (e, _, r, t, _) = row
        if not (.6 * v < u < v and .75 * h < v < 1.25 * h and .7 * h < x - a < 1.4 * h
                and abs(c - x) < .45 * h and .7 * v < q < 1.2 * v and .35 * q < p < .95 * q
                and 0 < e - c - p < .38 * h and .45 * v < t < .97 * v and .38 * t < r < 1.1 * t):
            continue
        initial = (labels[b:b+v, a:a+u] == j).astype(np.uint8)
        contours = cv2.findContours(initial, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not any(cv2.contourArea(edge, oriented=True) > .06 * u * v for edge in contours):
            continue
        ascender = labels[d:d+q // 2, c:c+p] == index
        if ascender[:, :p // 2].mean() < .19 or ascender[:, p // 2:].mean() > .2:
            continue
        return dict(mark='a-bit-faster', text='A bit faster', staff=staff, placement='above',
                    target_x=left + a + u / 2, x=left + (a + x + w) / 2, y=top + (b + y + h) / 2)
    return None


def _watch_tempo(grey, space, left, top, staff):
    """Check a handwritten tempo reminder that starts at the clef."""
    from .ocr import _line

    if space < 10 or grey.shape[1] < 19 * space or len(grey) < 3 * space:
        return None
    strip = grey[:, :round(40 * space)]
    shapes = cv2.connectedComponentsWithStats((strip < 224).astype(np.uint8))[2][1:].tolist()
    for x, y, w, h, _ in shapes:
        if not (11 * space < x < 24 * space and .7 * space < w < 1.7 * space
                and .12 * space < h < .58 * space and w > 2.3 * h):
            continue
        # Check the tall W and final h on opposite sides of the dash.
        letters = sorted((a, b, u, v) for a, b, u, v, _ in shapes if .72 * space < v < 2.8 * space
                         and .4 * space < u < 2.7 * space and abs(b + .5 * v - y) < 1.16 * space)
        if not 12 <= len(letters) <= 23:
            continue
        start, first, width, height = letters[0]
        end, last, tail, depth = letters[-1]
        if (start > 4 * space or width < space or min(height, depth) < 1.5 * space
                or not 11 * space < end - x < 17 * space
                or not all(.6 * space < q < 1.55 * space for _, _, _, q in letters[-4:-1])):
            continue
        y0 = max(0, first - round(.75 * space))
        y1 = min(len(strip), max(first + height, last + depth) - round(.18 * space))
        tile = np.where(strip[y0:y1, start:end + tail] < 236, 0, 255).astype(np.uint8)
        try:
            words = _line(np.pad(tile, 12, constant_values=255), lang='eng', psm='7')
        except OSError:
            return None
        # Cursive t and r can look like y and v. Require the complete instruction.
        text = ''.join(c for word in words for c in word[0].lower() if c.isalpha())
        if (len(text) == 18 and text.startswith('watch') and text[5] in 'ty' and text[6:9] == 'emp'
                and text[9] in 'oae'
                and text[10:14] == 'dont' and text[14:] in ('rush', 'vush')):
            return dict(mark='watch-tempo', text="Watch tempo - don't rush", staff=staff, target_x=start + left,
                        x=left + (start + end + tail) / 2, y=top + (y0 + y1) / 2, placement='above')
    return None


def changes(ink, staves: list[dict], dynamics=(), *, read_words=False, grey=None, source_ink=None):
    """Check the period and the crossed t before testing the first two letters."""
    for i, staff in enumerate(staves):
        rows = staff.get('rows') or staff['lines']
        space = (rows[4] - rows[0]) / 4
        # The bottom of the r can touch the staff line.
        edge = max(0, round(rows[0] - 0.12 * space))
        top = max(0, round(edge - 4 * space))
        left = max(0, round(staff['x0']))
        strip = ink[top:edge, left:round(staff['x1'])]
        if not strip.size:
            continue
        parts = cv2.connectedComponentsWithStats(strip)[2][1:].tolist()
        if read_words:
            if box := _above_clef(strip, parts, space):
                if tempo := _tempo_word(strip, box, left, top, i, space):
                    yield tempo
            yield from _tempo_above_dynamic(ink, staff, space, edge, i, dynamics)
        yield from _italic_rit(strip, parts, space, left, top, i)
        if staff.get('thick', 0) >= 0.15 * space:
            yield from _script_rit(strip, parts, space, left, top, i)
            high = max(0, round(edge - 7 * space))
            # Removing stems can also erase the vertical stroke of a large t.
            source = ink if source_ink is None else source_ink
            yield from _large_rit(source[high:edge, left:round(staff['x1'])], space, left, high, i)
            if read_words and grey is not None and space >= 10:
                start = max(0, round(staff['x0'] - 1.5 * space))
                band = grey[top:edge, start:left + round(22 * space)]
                if tempo := _fractional_tempo(band, start, top, i, space):
                    yield tempo
        if grey is not None:
            high = max(0, round(edge - 7 * space))
            band = grey[high:edge, left:round(staff['x1'])]
            if i == 0 and (change := _a_bit_faster(band, space, left, high, i)):
                yield change
            if read_words and staff.get('system', 0) == 0:
                if reminder := _watch_tempo(band, space, left, high, i):
                    yield reminder
            yield from _pencil_rit(band, space, left, high, i)
            yield from _small_cap_rit(band, space, left, high, i)
        # The last part can repeat the tempo below its staff.
        if i == len(staves) - 1:
            start = round(rows[4] + 0.12 * space)
            lower = ink[start:round(rows[4] + 3.5 * space), left:round(staff['x1'])]
            if lower.size:
                shapes = cv2.connectedComponentsWithStats(lower)[2][1:].tolist()
                yield from _italic_rit(lower, shapes, space, left, start, i)
        for dim in dynamics:
            if dim['mark'] == 'dim.' and top <= dim['y'] <= edge:
                if mark := _before_dim(strip, parts, space, left, top, i, dim):
                    yield mark
        for x, y, w, h, area in parts:
            if not (0.16 * space <= min(w, h) <= max(w, h) <= 0.48 * space and area >= 0.5 * w * h):
                continue
            for cross in parts:
                a, b, width, height, _ = cross
                if not (0 <= x - a - width <= 0.55 * space and 0.62 * space < width < 1.5 * space
                        and space < height < 2.2 * space and 0.5 * height < y + h / 2 - b < height
                        and _cross(strip[b:b + height, a:a + width])):
                    continue
                initial = _initial(parts, cross)
                if initial:
                    rx, ry, rh, text = initial
                    close = _parentheses(strip, parts, initial, x + w, space)
                    if close:
                        text = '(rit.)'
                    x0, x1 = rx + left, (close or x + w) + left
                    y0, y1 = min(b, ry) + top, max(b + height, ry + rh) + top
                    yield dict(mark='ritardando', text=text, staff=i, target_x=x0 + space,
                               x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
                    break


def _prefix(ink, beat: dict) -> tuple | None:
    left, top, _, bottom = map(round, beat['box'])
    height = bottom - top
    start = max(0, left - 20 * height)
    row = max(0, top - height)
    strip = ink[row:bottom + height // 2, start:left]
    if not strip.size:
        return None
    rects = cv2.connectedComponentsWithStats(strip)[2][1:].tolist()
    # Exclude the parenthesis around the beat unit and any staff stems.
    letters = sorted((x, y, w, h) for x, y, w, h, _ in rects
                     if 0.32 * height < h < 1.32 * height and w < 1.7 * height
                     and abs(row + y + h - top) < 1.45 * height and row + y + h > top)
    right = left - start
    run = []
    for x, y, w, h in reversed(letters):
        if right - x - w > (1 if run else 2.5) * height:
            break
        run.append((x, y, w, h))
        right = x
    if len(run) < 3:
        return None
    x0, y0 = right, min(y for _, y, _, _ in run)
    x1, y1 = max(x + w for x, _, w, _ in run), max(y + h for _, y, _, h in run)
    for x, y, w, h, _ in rects:
        if x0 <= x < x1 + 0.28 * height and y0 <= y < y1 and 0.08 * height < h < 0.4 * height:
            x1, y1 = max(x1, x + w), max(y1, y + h)
    return start + x0, row + y0, start + x1, row + y1


def _short_allegro(ink, beat):
    """Check for Allᵒ with a raised, underlined o before a metronome mark."""
    left, top, _, bottom = map(round, beat['box'])
    h = bottom - top
    x0, y0 = max(0, left - 7 * h), max(0, top - h)
    strip = ink[y0:bottom + h, x0:left]
    if not strip.size:
        return None
    rects = cv2.connectedComponentsWithStats(strip)[2][1:].tolist()
    letters = sorted((x, y, w, a) for x, y, w, a, _ in rects
                     if 0.55 * h < a < 1.6 * h and abs(y0 + y - top) < 0.55 * h)
    if len(letters) < 4:
        return None
    capital, first, second, end = letters[-4:]
    x, y, w, height = capital
    a, b, width, size = end
    if not (0.55 * height < w < height and 0.45 * height < size < 0.8 * height
            and abs(b - y) < 0.2 * height and 0.7 * size < width < 1.4 * size
            and 0 < left - x0 - a - width < 2.2 * h):
        return None
    right = x + w
    for px, py, pw, ph in (first, second):
        if not (0 <= px - right < 0.5 * height and pw < 0.4 * height and abs(py - y) < 0.2 * height
                and 0.8 * height < ph < 1.2 * height):
            return None
        right = px + pw
    if not 0 <= a - right < 0.5 * height:
        return None
    # The A and the raised letter each enclose one small space.
    for px, py, pw, ph in (capital, end):
        crop = strip[py:py + ph, px:px + pw]
        if cv2.connectedComponents(1 - np.pad(crop, 1))[0] != 3:
            return None
    return x0 + x, y0 + min(y, b), x0 + a + width, y0 + max(u + v for _, u, _, v in letters[-4:])


def before_beat(ink, beat: dict, directions: list[dict]) -> dict | None:
    """Read a tempo phrase that the OCR crop joined to a metronome mark."""
    from .expression import _TEMPOS, normalize
    from .ocr import _line

    short = _short_allegro(ink, beat)
    box = short or _prefix(ink, beat)
    if not box:
        return None
    x0, y0, x1, y1 = box
    if any(m['mark'] in _TEMPOS and m['staff'] == beat['staff']
           and x0 <= m['x'] <= x1 and y0 <= m['y'] <= y1 for m in directions):
        return None
    if short:
        beat['target_x'] = min(beat['target_x'], x0)
        return dict(mark='allegro', text='Allᵒ', box=list(box), staff=beat['staff'], target_x=beat['target_x'],
                    x=(x0 + x1) / 2, y=(y0 + y1) / 2)
    crop = ink[y0:y1, x0:x1]
    raw = cv2.copyMakeBorder(255 - 255 * crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        text = ' '.join(item[0] for item in _line(raw, lang='eng', psm='7'))
    except OSError:
        return None
    # In Modᵗᵒ the two raised letters can look like one symbol above an underline.
    if text.startswith('Mod') and text[3:] and not any(c.isalpha() for c in text[3:]):
        end = crop[:, 3 * crop.shape[1] // 4:]
        if end[:len(end) // 2].any() and end[-len(end) // 4:].sum(axis=1).max() >= 0.6 * end.shape[1]:
            text = 'Modᵗᵒ'
    mark = normalize(text)
    if mark not in _TEMPOS:
        return None
    return dict(mark=mark, text=text, box=list(box), staff=beat['staff'], target_x=beat['target_x'],
                x=(x0 + x1) / 2, y=(y0 + y1) / 2)
