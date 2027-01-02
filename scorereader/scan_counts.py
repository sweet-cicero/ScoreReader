"""Read a penciled 3X next to a highlighted repeat count."""
from __future__ import annotations

from difflib import SequenceMatcher
from functools import lru_cache
import re

import cv2
import numpy as np


def ledger_note(mark: dict, staves: list[dict], ink) -> bool:
    """Reject a numeric count when the ink shows a note on a ledger line."""
    if mark['mark'] != 'repeat' or not re.fullmatch(r'(?:[xX×] ?\d+|\d+ ?[xX×])', mark.get('text', '')):
        return False
    staff = staves[mark['staff']]
    rows = staff['rows'] if 'rows' in staff else staff['lines']
    space = (rows[4] - rows[0]) / 4
    x, y, right, bottom = map(round, mark['box'])
    width, height = right - x, bottom - y
    # OCR can split a single slanted notehead and its ledger line into two letters.
    distance = max(rows[0] - mark['y'], mark['y'] - rows[4])
    if not (0.75 * space < distance < 2.75 * space and 0.7 * space <= height <= 1.7 * space
            and 1.2 * space <= width <= 2.7 * space):
        return False
    crop = ink[max(0, y):bottom, max(0, x):right]
    if not crop.size:
        return False
    # The line can touch either edge of the head or cross its center.
    top = rows[0] if mark['y'] < rows[0] else rows[4]
    lines = (np.flatnonzero((crop != 0).sum(axis=1) >= 0.8 * width) + max(0, y) - top) / space
    if not np.any((abs(lines) >= 0.75) & (abs(lines - np.rint(lines)) < 0.25)):
        return False
    parts = cv2.connectedComponentsWithStats(crop)[2][1:]
    if any(w >= 0.8 * width and h >= 0.8 * height and area >= 0.25 * crop.size
           for _, _, w, h, area in parts):
        return True
    # A separate tenuto above a ledger note can increase the height of the OCR box.
    if len(parts) != 2:
        return False
    stroke, head = sorted(parts.tolist(), key=lambda part: part[1])
    a, b, w, h, area = stroke
    _, top_y, head_width, head_height, head_area = head
    return (w >= 0.6 * width and h <= 0.25 * space and w >= 4 * h and area >= 0.75 * w * h
            and abs(a + w / 2 - width / 2) <= 0.2 * space and b + h < top_y
            and head_width >= 0.8 * width and head_height >= 0.6 * height and head_area >= 0.25 * crop.size)


def restore_cue_comma(ink, words: list[dict], staff: dict) -> None:
    """Look for a comma outside the last quoted word before a page turn."""
    rows = staff['rows']
    space = (rows[-1] - rows[0]) / 4
    for word in words:
        if word['text'].lower() != 'continue' or word['top'] < rows[-1] + 2 * space:
            continue
        middle = (word['top'] + word['bottom']) / 2
        cue = max((w for w in words if w['x1'] <= word['x0'] and w['top'] < middle < w['bottom']),
                  key=lambda w: w['x1'], default=None)
        if not cue or not cue['text'].endswith(('"', '”')):
            continue
        # OCR can read the two straight quotes on one word in different ways.
        if cue['text'].startswith('“') and cue['text'].endswith('"'):
            cue['text'] = '"' + cue['text'][1:]
        top = round(cue['top'])
        height = round(cue['bottom']) - top
        gap = ink[max(0, top):top + round(1.3 * height), round(cue['x1']):round(word['x0'])]
        if not gap.size or gap.shape[1] > 2.5 * height:
            continue
        parts = cv2.connectedComponentsWithStats(gap)[2][1:].tolist()
        if any(0 < x < 0.8 * height and 0.58 * height <= y < 0.95 * height
               and 0.1 * height <= w <= 0.35 * height and 1.2 * w <= h <= 0.55 * height
               and y + h > height and area >= 0.4 * w * h for x, y, w, h, area in parts):
            cue['text'] += ','


def restore_response_period(ink, words: list[dict], staff: dict) -> None:
    """Check for a period beside a descender before a spoken repeat count."""
    rows = staff['rows']
    space = (rows[-1] - rows[0]) / 4
    for count in words:
        if not re.fullmatch(r'\((?:twice|thrice|[1-9]\d? times)\)', count['text'], re.I):
            continue
        y = (count['top'] + count['bottom']) / 2
        if y - rows[-1] < 6 * space:
            continue
        word = max((w for w in words if w['x1'] <= count['x0'] and w['top'] < y < w['bottom']),
                   key=lambda w: w['x1'], default=None)
        if not word or not word['text'].lower().endswith(('g', 'j', 'p', 'q', 'y')):
            continue
        top, bottom = round(word['top']), round(word['bottom'])
        left, right = round(word['x0']), round(word['x1'])
        h = bottom - top
        crop = ink[top:bottom, max(0, left):round(count['x0'])]
        if not crop.size:
            continue
        parts = cv2.connectedComponentsWithStats(crop)[2][1:].tolist()
        # The last letter extends below the baseline of the other letters.
        if not any(0.11 * h < w < 0.3 * h and 0.75 * k <= w <= 1.3 * k and area > 0.5 * w * k
                   and 0.6 * h < b + k < 0.92 * h and -0.1 * h <= left + a - right < 0.3 * h
                   and any(c < a and height > 0.4 * h and abs(d + height - b - k) < 0.1 * h
                           for c, d, _, height, _ in parts)
                   for a, b, w, k, area in parts):
            continue
        # Require a complete response between the final lyrics and the next line of prose.
        fixed = dict(word, text=word['text'] + '.')
        mark = dict(text=count['text'], y=y, box=[count['x0'], count['top'], count['x1'], count['bottom']])
        spoken_response(mark, [fixed if w is word else w for w in words], staff)
        if mark.get('after_note'):
            word['text'] = fixed['text']


def spoken_response(mark: dict, words: list[dict], staff: dict) -> None:
    """Keep a count with the spoken response below the last line of music."""
    if not re.fullmatch(r'\((?:twice|thrice|[1-9]\d? times)\)', mark.get('text', ''), re.I):
        return
    rows = staff['rows']
    space = (rows[-1] - rows[0]) / 4
    if mark['y'] - rows[-1] < 6 * space or 'box' not in mark:
        return
    left, top, _, bottom = mark['box']
    # Require sung words between the staff and the response, then another line of prose.
    if sum(rows[-1] < w['top'] and w['bottom'] < top - space for w in words) < 2:
        return
    if not any(abs(w['x0'] - staff['x0']) < space and bottom < w['top'] < bottom + 4 * space
               for w in words):
        return
    line = sorted((w for w in words if w['x1'] <= left and w['top'] < mark['y'] < w['bottom']),
                  key=lambda w: w['x0'])
    if (len(line) < 2 or abs(line[0]['x0'] - staff['x0']) > space
            or not line[-1]['text'].endswith(('.', '!', '?')) or left - line[-1]['x1'] > 1.5 * space
            or any(not -0.1 * space <= b['x0'] - a['x1'] <= 1.5 * space for a, b in zip(line, line[1:]))):
        return
    # The music stops before the response. Keep the printed count out of the playback repeat.
    text = ' '.join(w['text'] for w in line)
    from .expression import _RESPONSE

    phrase = f"{text} {mark['text']}"
    if not _RESPONSE.fullmatch(phrase):
        return
    mark.update(text=phrase, target_x=staff['x1'], after_note=True)
    mark['box'] = [line[0]['x0'], top, *mark['box'][2:]]


def lyric_thrice(word: dict, words: list[dict], space: float) -> bool:
    """Identify the sung words “thrice holy” across parts with different note lengths."""
    if word['text'].lower() != 'thrice':
        return False
    for copy in words:
        # A note can hide the other words in one voice. Check the same syllable in an adjacent part.
        if (copy['text'].lower() != 'thrice' or abs(copy['x0'] - word['x0']) > space
                or abs(copy['top'] - word['top']) > 11 * space):
            continue
        row = sorted((w for w in words if abs(w['top'] - copy['top']) < 0.6 * space
                      and w['x0'] >= copy['x1']), key=lambda w: w['x0'])
        if not row or row[0]['x0'] - copy['x1'] > 20 * space:
            continue
        tail = [w['text'].strip("'-").lower() for w in row]
        if tail[0] == 'holy' or tail[:2] == ['ho', 'ly']:
            return True
    return False


def clipped_copy(mark: dict, count: dict, grey, space: float) -> bool:
    """Check whether the preceding system contains a clipped copy of the same penciled count."""
    if (mark['mark'] != 'repeat' or not re.fullmatch(r'\d+ ?[xX×]', mark.get('text', ''))
            or mark['staff'] + 1 != count['staff'] or abs(mark['x'] - count['x']) > space
            or not 0 < count['y'] - mark['y'] < 6 * space):
        return False
    x, y, right, bottom = map(round, mark['box'])
    left, top, end, base = map(round, count['box'])
    if bottom - y >= 0.8 * (base - top):
        return False
    pad = round(0.5 * space)
    part = grey[y:bottom, x:right]
    full = grey[max(0, top - pad):base + pad, max(0, left - pad):end + pad]
    if not part.size or not np.ptp(part) or any(a > b for a, b in zip(part.shape, full.shape)):
        return False
    # The two crops use the same pixels. Deskewing can change their gray levels slightly.
    return cv2.matchTemplate(full, part, cv2.TM_CCOEFF_NORMED).max() > 0.95


# A penciled numeral can touch the circle around the count. Match the strokes inside the circle.
_THREE = (((0, .18), (.15, .08), (.39, 0), (.62, 0), (.67, .06), (.58, .19), (.29, .49),
           (.60, .43), (.83, .44), (.91, .55), (.84, .68), (.67, .82), (.20, 1)),)
_CROSS = (((.73, 0), (.43, .45), (.40, 1)), ((0, .13), (.50, .42), (1, .66)))


@lru_cache(maxsize=2)
def _samples(paths):
    """Allow different stroke heights, widths, and slants at nine pixels per staff space."""
    samples = []
    for aspect in (0.5, 0.75, 1.):
        for slant in (-0.25, 0., 0.25):
            for height in (14, 18, 23, 29):
                strokes = [np.rint([((x * aspect + y * slant) * height, y * height)
                                    for x, y in path]).astype(np.int32) for path in paths]
                a, b, w, h = cv2.boundingRect(np.vstack(strokes))
                mask = np.zeros((h + 4, w + 4), np.uint8)
                cv2.polylines(mask, [s - (a - 2, b - 2) for s in strokes], False, 255, 1 if height < 20 else 2)
                samples.append(cv2.GaussianBlur(mask, (5, 5), 1))
    return samples


def _matches(image, paths):
    for sample in _samples(paths):
        h, w = sample.shape
        if h > image.shape[0] or w > image.shape[1]:
            continue
        scores = cv2.matchTemplate(image, sample, cv2.TM_CCORR_NORMED)
        for _ in range(4):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < 0.68:
                break
            yield score, x, y, w, h
            scores[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = 0


def _count(grey, x: int, y: int, space: float):
    """Find a three and a multiplication sign of similar sizes beside the upper staff line."""
    left = max(0, x - round(5 * space))
    top = max(0, y - round(5 * space))
    band = grey[top:y + round(.7 * space), left:x + round(1.5 * space)]
    scale = 9 / space
    if not band.size or min(band.shape) * scale < 14:
        return None
    image = cv2.resize((band < 190).astype(np.uint8) * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (5, 5), .9)
    crosses = list(_matches(image, _CROSS))
    best, box = .71, None
    for first, a, b, w, h in _matches(image, _THREE):
        if left + (a + 2) / scale > x - .85 * space:
            continue
        for second, c, d, u, v in crosses:
            if not (-.26 * w < c - a - w < .55 * w and -.6 * h < d - b < .14 * h and .55 * h < v < 1.35 * h):
                continue
            score = (2 * min(first, second) + first + second) / 4
            if score > best:
                best = score
                box = [left + round((a + 2) / scale), top + round((min(b, d) + 2) / scale),
                       left + round((c + u - 2) / scale), top + round((max(b + h, d + v) - 2) / scale)]
    return box


def _highlight(grey, x: int, y: int, space: float) -> bool:
    band = grey[max(0, y - round(2.5 * space)):y, x:x + round(18 * space)]
    return bool(band.size and np.mean((band >= 50) & (band < 200)) >= 0.2)


def keep_margin(grey, staff: dict, page, x: int, y: int, limit: int) -> None:
    """Keep pencil strokes beyond the left and upper cuts. Do not change the preceding system."""
    from .staves import line_y

    space = staff['space']
    if not _highlight(page, x, y, space):
        return
    left = int(staff['left'])
    top = round(line_y(staff['lines'][0], left))
    box = _count(grey, left, top, space)
    if not box:
        return
    a, b, c, d = box
    pad = round(space / 2)
    a, b = max(0, a - pad, left - x), max(0, b - pad, top + limit - y)
    c = min(grey.shape[1], c + pad, left + page.shape[1] - x)
    d = min(grey.shape[0], d + pad, top + page.shape[0] - y)
    if b < d and a < c:
        rows, cols = np.nonzero(grey[b:d, a:c] < 190)
        # Only the left margin is flat. Do not duplicate sloped staff lines.
        keep = (cols + a < left) | (rows + b < top - .5 * space)
        rows, cols = rows[keep], cols[keep]
        page[rows + b + y - top, cols + a + x - left] = grey[rows + b, cols + a]


def _words(grey, x: int, y: int, space: float):
    from .ocr import _line

    top = max(0, y - round(2.4 * space))
    left = x + round(0.9 * space)
    strip = grey[top:y - round(.16 * space), left:x + round(36 * space)]
    if not strip.size:
        return []
    # The highlight can miss the tops or bottoms of the letters. Use the full height of the strip.
    gray = (strip >= 50) & (strip < 210)
    width = max(1, round(space))
    cols = np.convolve(gray.mean(axis=0), np.ones(width) / width, mode='same') > .19
    kernel = np.ones((1, round(1.7 * space) | 1), np.uint8)
    cols = cv2.morphologyEx(cols.astype(np.uint8), cv2.MORPH_CLOSE, kernel).ravel()
    edges = np.flatnonzero(np.diff(np.r_[0, cols, 0]))
    if not edges.size:
        return []
    a, b = max(zip(edges[::2], edges[1::2]), key=lambda edge: edge[1] - edge[0])
    if b - a < 8 * space:
        return []
    start = max(0, int(a - round(.48 * space)))
    crop = strip[:, start:b + round(1.5 * space)]
    shade = np.percentile(crop, 12)
    dark = (crop < min(125, max(22, shade + (16 if shade < 30 else 30)))).astype(np.uint8)
    ink = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labels, parts, _ = cv2.connectedComponentsWithStats(ink)
    keep = np.zeros(n, np.uint8)
    for i, (_, v, w, h, area) in enumerate(parts[1:].tolist(), 1):
        if (h >= 0.48 * space and w < 2 * space and area > 0.03 * space ** 2
                or h > 0.16 * space and v < 0.6 * len(crop) and area > .022 * space ** 2 and w < .5 * space):
            keep[i] = 1
    raw = cv2.copyMakeBorder(255 - 255 * keep[labels], 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        words = _line(raw, lang='eng', psm='7')
    except OSError:
        return []
    # If the last two letters touch the end of the highlight, the height of a thin stem
    # distinguishes an l from an e in tempo words such as "Quickly" and "Quicker".
    if words:
        text, a, b, conf = words[-1]
        if text.startswith(('(', '{', '[')) and len(text) >= 6:
            stem = raw[:, a + round((b - a) * .66):a + round((b - a) * .79)]
            if stem.size and np.max(np.count_nonzero(stem == 0, axis=0)) > .96 * space:
                text = text[:1] + ''.join(c for c in text[1:] if c.isalnum())
                if len(text) >= 7 and text[-2] in ('1', 'i'):
                    words[-1] = (text[:-2] + 'l' + text[-1], a, b, conf)
                elif text.endswith('1'):
                    words[-1] = (text[:-1] + 'l', a, b, conf)
    # The clef can extend into the crop. A count in words has no single-letter tokens.
    return [dict(text=t, x0=left + start + a - 12, x1=left + start + b - 12, top=top, bottom=top + len(crop))
            for t, a, b, _ in words if b - a > 1.5 * space and sum(c.isalpha() for c in t) >= 2]


def _confirmed(words: list[dict], tempos: set[str]) -> list[dict]:
    """Require the printed count to agree with the numeral. Reject ambiguous tempo words."""
    if len(words) not in (3, 4):
        return []
    clean = []
    for word, expect in zip(words, ('SING', 'THREE', 'TIMES')):
        if SequenceMatcher(None, word['text'].upper(), expect).ratio() < .75:
            return []
        if word['text'].upper() == expect:
            # Preserve the case of a complete word. The OCR can mix cases inside a capitalized line.
            text = word['text']
            if not (text.isupper() or text.islower() or text.istitle()):
                text = expect
        else:
            text = 'SUNG' if expect == 'SING' and word['text'].upper() == 'SUNG' else expect
        clean.append(dict(word, text=text))
    if len(words) == 4 and len(tempos) > 1 and words[3]['text'].startswith(('(', '{', '[')):
        tempo = ''.join(c for c in words[3]['text'] if c.isalpha()).lower()
        ranks = sorted((SequenceMatcher(None, tempo, n.lower()).ratio(), n) for n in tempos)
        score, label = ranks[-1]
        if score >= 0.7 and score > ranks[-2][0]:
            clean.append(dict(words[3], text=f'({label})'))
    return clean


def heading(grey, staff: dict, space: float):
    """Read a repeat heading wider than the word detector accepts."""
    from . import expression, ocr

    top, left, right = round(staff['rows'][0]), round(staff['x0']), round(staff['x1'])
    start = max(0, top - round(9 * space))
    strip = grey[start:max(start, top - round(0.8 * space)), left:right]
    rows = np.flatnonzero((strip < 160).sum(axis=1) > 0.8 * space)
    prior = None
    for group in np.split(rows, np.where(np.diff(rows) > 0.4 * space)[0] + 1):
        if not group.size or not 0.8 * space <= group[-1] - group[0] <= 2.4 * space:
            continue
        a, b = int(group[0]), int(group[-1])
        cols = np.flatnonzero((strip[a:b + 1] < 160).any(axis=0))
        if not cols.size or cols[-1] - cols[0] <= 36 * space or np.diff(cols).max() > 1.5 * space:
            continue
        pad = round(0.4 * space)
        try:
            words = ocr._line(strip[max(0, a - pad):b + pad], lang='eng', psm='7')
        except OSError:
            continue
        if not words:
            continue
        text = ' '.join(w[0] for w in words)
        x0, x1 = left + words[0][1], left + words[-1][2]
        if prior and a - prior[4] < space:
            text = prior[0] + ' ' + text
            x0, x1, a = min(x0, prior[1]), max(x1, prior[2]), prior[3]
        prior = (text, x0, x1, a, b) if text.lower().startswith('(sing ') else None
        if (prior or expression._REPEAT_TEMPO.fullmatch(text)) and expression.normalize(text) == 'repeat':
            return dict(mark='repeat', text=text, staff=0, x=(x0 + x1) / 2, y=start + (a + b) / 2,
                        box=[x0, start + a, x1, start + b], target_x=left)


def reminders(grey, staves: list[dict], median: float, tempos: set[str]):
    """Confirm both forms of the count before adding a reminder."""
    for staff in staves:
        x, y, space = int(staff['x0']), round(staff['rows'][0]), staff.get('space', median)
        if not _highlight(grey, x, y, space):
            continue
        box = _count(grey, x, y, median) or _count(grey, x, y, space)
        if not box:
            continue
        words = _confirmed(_words(grey, x, y, space), tempos)
        if words:
            yield words, box


def trim_specks(ink: np.ndarray, word: dict) -> dict:
    """Separate small ink spots from a repeat count in parentheses."""
    if not re.fullmatch(r'[*.]+\((?:twice|thrice)\)', word['text'], re.I):
        return word
    left, top = max(0, round(word['x0'])), max(0, round(word['top']))
    crop = ink[top:round(word['bottom']), left:round(word['x1'])].astype(np.uint8)
    if not crop.size:
        return word
    _, _, stats, _ = cv2.connectedComponentsWithStats(crop)
    letters = [box for box in stats[1:].tolist() if box[3] >= 0.45 * crop.shape[0]]
    if len(letters) < 4:
        return word
    start = min(x for x, *_ in letters)
    height = max(h for _, _, _, h, _ in letters)
    if start < 0.35 * height or any(x < start and h > 0.32 * height for x, _, _, h, _ in stats[1:]):
        return word
    return dict(word, text=word['text'].lstrip('*.'), x0=left + start,
                top=top + min(y for _, y, *_ in letters), bottom=top + max(y + h for _, y, _, h, _ in letters))
