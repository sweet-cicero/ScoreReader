"""Read music directions that touch a staff line or extend across several text crops."""
from __future__ import annotations

import os
import re
import subprocess
from typing import NamedTuple

from . import expression

_PAD = 16
_MARKS = expression._TEMPOS | expression._TEMPO_CHANGES | {
    'senza-ritardando', 'tempo-primo', 'piu-mosso', 'meno-mosso', 'dolce', 'espressivo',
    'cantabile', 'marcato', 'legato', 'tranquillo', 'sostenuto',
}
# These English words also occur in titles and lyrics.
_AMBIGUOUS = {'fast', 'quietly', 'flowing', 'joyous', 'majestic', 'lively', 'brightly', 'thoughtfully'}


class Word(NamedTuple):
    x: int
    y: int
    w: int
    h: int
    confidence: int
    text: str

    @property
    def center(self):
        return self.y + self.h / 2


def _broken_slurs(strip, space):
    """Find two capital letters and two periods under a row of short dashes."""
    import cv2
    import numpy as np

    _, labels, stats, _ = cv2.connectedComponentsWithStats((strip < 200).astype(np.uint8))
    parts = stats[1:].tolist()
    letters = [(x, y, w, h, k) for k, (x, y, w, h, area) in enumerate(parts, 1)
               if .72 * space < h < 1.55 * space and .6 * h < w < 1.2 * h and .18 * w * h < area < .85 * w * h]
    dots = [(x, y + h) for x, y, w, h, area in parts
            if .1 * space < min(w, h) and max(w, h) < .46 * space and area > .38 * w * h]
    dashes = [(x + w / 2, y + h / 2) for x, y, w, h, _ in parts
              if .52 * space < w < 1.25 * space and .09 * space < h < min(w, .8 * space)]
    if len(dots) < 2 or len(dashes) < 4:
        return
    for x, y, w, h, k in letters:
        # Both periods sit on the baseline of the B.
        if not any(0 < a - x - w < .4 * h and abs(b - y - h) < .2 * h for a, b in dots):
            continue
        if not any(.12 * h < x - a < .53 * h and abs(b - y - h) < .2 * h for a, b in dots):
            continue
        rhs = (labels[y:y+h, x:x+w] == k).astype(np.uint8)
        loops = cv2.findContours(rhs, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
        if sum(cv2.contourArea(c, True) > .02 * w * h for c in loops) != 2:
            continue
        for a, b, u, v, j in letters:
            if not (.25 * h < x - a - u < .83 * h and abs(b - y) < .2 * h and .8 * h < v < 1.2 * h):
                continue
            # The diagonal of N descends between the uprights.
            lhs = labels[b:b+v, a:a+u] == j
            if min(lhs[:, :u//3+1].sum(axis=0).max(), lhs[:, -u//3:].sum(axis=0).max()) < .62 * v:
                continue
            r, c = np.nonzero(lhs)
            left = r[(c > .2 * u) & (c < .45 * u)]
            right = r[(c > .55 * u) & (c < .8 * u)]
            if not left.size or not right.size or np.median(left) >= np.median(right):
                continue
            # Both ends of the broken slur extend beyond the letters.
            arc = sorted(px for px, py in dashes if abs(px - x) < 5.8 * h and 0 < y - py < 1.5 * h)
            if len(arc) >= 4 and arc[0] < a - .6 * h and arc[-1] > x + w + .6 * h:
                yield a, min(b, y), x + w + round(.4 * h), max(y + h, b + v), arc[0]


def no_breaths(grey, staves):
    """Assign each printed N.B. to the part beside its verse."""
    for i, (upper, lower) in enumerate(zip(staves, staves[1:])):
        if upper.get('system') is None or upper['system'] != lower.get('system'):
            continue
        top = max(0, round(upper['rows'][4]))
        bottom = round(lower['rows'][0])
        space = (upper['rows'][4] - upper['rows'][0]) / 4
        if space < 10 or bottom - top < 3 * space:
            continue
        left = max(0, round(max(upper['x0'], lower['x0'])))
        right = round(min(upper['x1'], lower['x1']))
        if right - left < 5 * space:
            continue
        for x, y, end, base, start in _broken_slurs(grey[top:bottom, left:right], space):
            box = [left + x, top + y, left + end, top + base]
            # A second verse can carry a separate slur below the first one.
            staff = i if y + base < bottom - top else i + 1
            yield dict(mark='no-breath', text='N.B.', staff=staff, box=box, x=left + (x + end) / 2,
                       y=top + (y + base) / 2, target_x=left + start)


def _verse_number(grey, word, words):
    """Read one verse number after a colon. The first digit can drop out of the text row."""
    import cv2
    import numpy as np
    from . import ocr

    right = round(word['x1'])
    top, bottom = round(word['top']), round(word['bottom'])
    height = bottom - top
    following = [w for w in words if 0 <= w['x0'] - right < 3 * height
                 and abs(w['top'] + w['bottom'] - top - bottom) < height]
    if following:
        first = min(following, key=lambda w: w['x0'])
        if re.fullmatch(r'[1-9]\.?', first['text']):
            return first['text'], first['x1']
        return None
    pad = round(height * 0.4)
    x0 = right + pad
    y0 = max(0, top - pad)
    image = grey[y0:bottom + pad, x0:right + 4 * height]
    if not image.size:
        return None
    boxes = cv2.connectedComponentsWithStats((image < 180).astype(np.uint8))[2][1:].tolist()
    digits = [(x, w) for x, y, w, h, area in boxes if .65 * height < h < 1.3 * height
              and .18 * height < w < height and area > .1 * height ** 2]
    if len(digits) != 1:
        return None
    x, w = digits[0]
    crop = image[:, max(0, x - pad):x + w + 2 * pad]
    try:
        found = ocr._line(cv2.resize(crop, None, fx=1.5, fy=1.5), lang='eng')
    except OSError:
        return None
    if len(found) == 1:
        text, _, end, confidence = found[0]
        if confidence >= 65 and re.fullmatch(r'[1-9]\.?', text):
            return text, x0 + max(0, x - pad) + end / 1.5
    return None


def verse_singers(grey, staves, words):
    """Keep each singer name with the number of its verse under the opening staff."""
    for word in words:
        if word['text'].lower() not in ('all:', 'women:', 'men:'):
            continue
        left, top, base = word['x0'], word['top'], word['bottom']
        y = (top + base) / 2
        for i, staff in enumerate(staves):
            space = (staff['rows'][4] - staff['rows'][0]) / 4
            if not (space >= 6 and .55 * space < base - top < 2.1 * space
                    and 0 <= left - staff['x0'] < 6 * space
                    and space < y - staff['rows'][4] < 9 * space):
                continue
            if i + 1 < len(staves) and base >= staves[i + 1]['rows'][0]:
                continue
            if number := _verse_number(grey, word, words):
                digit, end = number
                yield dict(mark='verse-singers', text=word['text'] + ' ' + digit, staff=i,
                           x=(left + end) / 2, y=y, target_x=staff['x0'], placement='below',
                           box=[left, top, end, base])
            break


def singer_headings(staves, words):
    """Read a group name over a verse. A second cue can bring all singers in later."""
    headings = []
    for word in sorted(words, key=lambda w: w['x0']):
        text = word['text']
        if text not in ('All:', 'Women:', 'Men:', 'Women', 'Men'):
            continue
        x0, x1, top, bottom = (word[k] for k in ('x0', 'x1', 'top', 'bottom'))
        height = bottom - top
        if not text.endswith(':'):
            suffix = next((w for w in words if w['text'] == '(unison)' and 0 <= w['x0'] - x1 < height
                           and abs(w['top'] - top) < 0.5 * height), None)
            if suffix is None:
                continue
            text += ' (unison)'
            x1 = suffix['x1']
        x, y = (x0 + x1) / 2, (top + bottom) / 2
        for i, staff in enumerate(staves):
            rows = staff.get('rows') or staff['lines']
            space = (rows[4] - rows[0]) / 4
            if (staff.get('number', 0) or not .75 * space < height < 2.5 * space
                    or not space < rows[0] - y < 8.5 * space or bottom >= rows[0]
                    or not staff['x0'] - space < x0 < x < staff['x1']):
                continue
            opening = x0 < staff['x0'] + 1.5 * space
            if not opening and not (text == 'All:' and any(
                    h['staff'] == i and h['text'] in ('Women:', 'Men:') for h in headings)):
                continue
            if not any(h['staff'] == i and h['text'] == text and abs(h['x'] - x) < space for h in headings):
                headings.append(dict(mark=expression.normalize(text, direction=True), text=text, staff=i,
                                     x=x, y=y, placement='above', target_x=staff['x0'] if opening else x,
                                     box=[x0, top, x1, bottom]))
            break
    return headings


def _margin_colon(stats, right, top, bottom, space):
    """Return the right edge of two aligned dots after the last letter."""
    dots = sorted((y + h / 2, x + w / 2, x + w) for x, y, w, h, area in stats.tolist()
                  if right <= x < right + .6 * space and top <= y < bottom and area > .01 * space ** 2
                  and .12 * space < min(w, h) and max(w, h) < .45 * space)
    if len(dots) == 2:
        (y0, x0, end0), (y1, x1, end1) = dots
        if abs(x0 - x1) < .2 * space and .45 * space < y1 - y0 < 1.2 * space:
            return max(end0, end1)
    return None


def margin_cue(grey, staff):
    """Read an isolated singer instruction to the left of the first staff in a system."""
    import cv2
    import numpy as np
    from . import ocr

    left, space = int(staff['left']), staff['space']
    if space < 8 or left < 4 * space or left > grey.shape[1]:
        return None
    y = staff['lines'][0][0][1]
    top = max(0, round(y - 3 * space))
    start = max(0, round(left - 16 * space))
    margin = grey[top:round(y + 6 * space), start:left]
    if not margin.size:
        return None
    stats = cv2.connectedComponentsWithStats((margin < 185).astype(np.uint8))[2][1:]
    # Ignore the bracket and the dot above the i.
    letters = [(x, t, w, h) for x, t, w, h, area in stats.tolist()
               if .55 * space < h < 2.4 * space and .1 * space < w < 2.9 * space
               and area > .07 * space ** 2 and x + w < margin.shape[1] - .9 * space]
    if not 4 <= len(letters) <= 6:
        return None
    x0, x1 = min(x for x, _, _, _ in letters), max(x + w for x, _, w, _ in letters)
    y0, y1 = min(t for _, t, _, _ in letters), max(t + h for _, t, _, h in letters)
    center = top + (y0 + y1) / 2
    if not (3.5 * space < x1 - x0 < 9 * space and space < y1 - y0 < 2.6 * space
            and y - 2 * space <= center <= y + 4 * space):
        return None
    end = _margin_colon(stats, x1, y0, y1, space)
    if end is None and (len(letters) != 6 or center < y or y1 - y0 >= 2.4 * space
                        or min(t + h for _, t, _, h in letters) < y1 - .4 * space):
        return None
    if not ocr.available():
        return None
    pad = round(.45 * space)
    crop = margin[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    if end is not None:
        # The dots can merge with the final letter during OCR. Read the word separately.
        crop = crop.copy()
        crop[:, x1 - max(0, x0 - pad):] = 255
    try:
        words = ocr._line(cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC), lang='eng')
    except OSError:
        return None
    if len(words) != 1:
        return None
    text, _, _, confidence = words[0]
    mark = text.lower()
    if end is None:
        if mark != 'unison' or confidence < 70:
            return None
    else:
        if mark not in ('choir', 'people') or confidence < 60:
            return None
        text += ':'
        x1 = end
    return dict(mark=mark, text=text, x=start + (x0 + x1) / 2,
                y=center, target_x=left, before_staff=True)


def pitch_cues(grey, staff):
    """Find paired pencil cues for the deacon and the pitch of the next entry."""
    import cv2
    import numpy as np

    sp = staff['space']
    line = staff['lines'][0]
    if sp < 10:
        return []
    top = max(0, round(min(y for _, y in line) - 5 * sp))
    left = int(staff['left'])
    band = grey[top:round(max(y for _, y in line)), left:int(staff['right'])]
    if not band.size:
        return []
    ink = (band < 185).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    letters = [(x, y, w, h, i) for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1)
               if area > .04 * sp * sp and .08 * sp < w < 5 * sp and .27 * sp < h < 2 * sp]
    starts = []
    capitals = []
    for x, y, w, h, i in letters:
        if not (.86 * sp < h < 2 * sp and .38 * h < w < 1.15 * h):
            continue
        cap = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        outline = cv2.morphologyEx(cap, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        holes = [cv2.boundingRect(edge) for edge in cv2.findContours(outline, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
                 if cv2.contourArea(edge, True) > .05 * w * h]
        if len(holes) != 1:
            continue
        a, b, u, v = holes[0]
        if v > .54 * h and u > .45 * w and b < .28 * h:
            capitals.append((x, y, w, h))
        if not (.24 * h < v < .56 * h and b + v < .66 * h and a < .37 * w):
            continue
        # Look for a short i followed by the taller t and h to the right of the P.
        if not any(.44 * h < p - x < 1.14 * h and .42 * h < q - y < .88 * h
                   and r < .31 * h and t < .64 * h for p, q, r, t, _ in letters):
            continue
        tall = [p for p, q, r, t, _ in letters if .7 * h < p - x < 2.35 * h and .6 * h < t < 1.6 * h
                and -.68 * h < q - y < .24 * h]
        if len(tall) >= 2:
            starts.append((x, y, h))
    if len(starts) < 2 or len(capitals) < 2:
        return []
    for x, y, h in starts:
        # A small w and a slash precede the capital D in Deacon.
        for a, b, u, v in capitals:
            if not (3 * h < a - x < 5 * h and abs(b - y) < .58 * h and .55 * h < v < 1.4 * h):
                continue
            if not any(2.2 * h < p - x < a - x - .5 * h and .16 * h < q - y < .72 * h
                       and .32 * h < r < h and .22 * h < t < .66 * h for p, q, r, t, _ in letters):
                continue
            slash = ink[y:y+h, max(0, a-h):a]
            if slash.shape[1] < h or slash.any(axis=1).sum() < .92 * h:
                continue
            upper = np.nonzero(slash[:h // 4])[1]
            lower = np.nonzero(slash[-h // 4:])[1]
            if not .06 * h < np.median(upper) - np.median(lower) < .6 * h:
                continue
            tail = [(p, p + r) for p, q, r, t, _ in letters if a + u <= p < a + 4.5 * v
                    and abs(q - b) < .58 * v and .4 * v < t < 1.25 * v]
            if not tail or min(tail)[0] - a - u > .5 * v:
                continue
            # The small letters after D form a continuous row.
            tail.sort()
            if any(p - stop > .4 * v for (_, stop), (p, _) in zip(tail, tail[1:])):
                continue
            end = max(stop for _, stop in tail)
            if not 2.1 * v < end - a - u < 4.7 * v:
                continue
            # The next entry has a second Pitch with a single D below it.
            for p, q, t in starts:
                if not .35 * t < p - end < 6 * t or abs(q - y) > 2.4 * h:
                    continue
                for c, d, w, r in capitals:
                    if 0 <= c - p < 2.2 * t and .92 * t < d - q < 2 * t and .65 * t < r < 1.4 * t:
                        return [
                            dict(mark='pitch-cue', text='Pitch w/Deacon', x=left + (x + end) / 2, y=top + y + h / 2,
                                 target_x=left + x, placement='above'),
                            dict(mark='pitch-cue', text='Pitch D', x=left + c + w / 2, y=top + (q + d + r) / 2,
                                 target_x=left + p, placement='above'),
                        ]
    return []


def _words(grey, exe):
    """Keep the original staff lines when Tesseract reads isolated words."""
    import cv2
    from .ocr import _encode_tesseract_input

    page = cv2.copyMakeBorder(grey, _PAD, _PAD, _PAD, _PAD, cv2.BORDER_CONSTANT, value=255)
    payload = _encode_tesseract_input(page)
    # Staff removal can also remove part of a letter. Retry the original pixels once on a busy computer.
    for timeout in (20, 40):
        try:
            result = subprocess.run([exe, 'stdin', 'stdout', '--psm', '11', '-l', 'eng', 'tsv'],
                                    input=payload, capture_output=True,
                                    env=dict(os.environ, OMP_THREAD_LIMIT='1'), timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            continue
        except OSError:
            return []
    else:
        return []
    if result.returncode:
        return []
    words = []
    for line in result.stdout.decode('utf-8', errors='replace').splitlines():
        fields = line.split('\t', 11)
        if len(fields) != 12 or fields[0] != '5' or not fields[11].strip():
            continue
        try:
            x, y, w, h = map(int, fields[6:10])
            confidence = round(float(fields[10]))
        except (ValueError, OverflowError):
            continue
        words.append(Word(x - _PAD, y - _PAD, w, h, confidence, fields[11].strip()))
    return words


def _phrase(line, vocabulary, grey):
    """Use the longest direction. Keep a qualifier with its tempo word."""
    for end in range(min(len(line), 8), 0, -1):
        phrase = line[:end]
        text = ' '.join(w.text for w in phrase)
        if text.count('(') != text.count(')') or text.count('[') != text.count(']'):
            continue
        if text.endswith(','):
            # A smudge beneath a final period can resemble a comma.
            if len(phrase) == 1 or not expression.normalize(text[:-1]):
                continue
            last = phrase[-1]
            start = max(0, last.x + last.w - last.h)
            tail = grey[last.y:last.y + last.h, start:last.x + last.w + last.h]
            if not expression._period((tail < 170).astype('uint8'), last.x + last.w - start, 0, last.h):
                continue
            text = text[:-1] + '.'
        # A final descender can join a note. Require the complete word elsewhere on the page.
        if len(phrase) > 1 and phrase[-1].text + 'y' in vocabulary:
            text += 'y'
        if text.startswith('oco ') and 'poco' in vocabulary:
            text = 'p' + text
        mark = expression.normalize(text)
        if mark in _MARKS and mark not in _AMBIGUOUS:
            return phrase, text, mark
    return None


def _continued(ink, word):
    """Look for a colon and a continuation line after a tempo instruction."""
    import cv2

    right = word.x + word.w
    h = word.h
    tail = ink[word.y:word.y + h + 2, right:right + 4 * h]
    if tail.size == 0:
        return False
    parts = cv2.connectedComponentsWithStats(tail)[2][1:].tolist()
    dots = [(x + w / 2, y + k / 2) for x, y, w, k, _ in parts
            if 0.1 * h <= min(w, k) <= max(w, k) <= 0.35 * h and x < 0.4 * h]
    return (any(abs(a - b) < 0.1 * h and v - u > 0.38 * h for a, u in dots for b, v in dots)
            and any(x < h and y > 0.6 * h and w > 2 * h and k < 0.3 * h for x, y, w, k, _ in parts))


def _line(words, index, word, *, limit=8):
    line = [word]
    for j in range(index + 1, len(words)):
        part = words[j]
        gap = part.x - line[-1].x - line[-1].w
        if gap > 1.7 * word.h:
            break
        if (gap >= -0.24 * word.h and abs(part.center - word.center) <= 0.52 * word.h
                and 0.43 * word.h <= part.h <= 1.65 * word.h):
            line.append(part)
            if len(line) == limit:
                break
    return line


def _overlap(item, left, right, y, mark, space):
    if item['mark'] not in _MARKS or abs(item['y'] - y) >= 1.8 * space:
        return False
    if (item['mark'] == mark and 'box' in item
            and item['box'][0] <= right and item['box'][2] >= left):
        return True
    return left - 3 * space <= item['x'] <= right + 3 * space


def _candidates(words, staves, space, grey, existing, vocabulary):
    # Keep a word after a dynamic. The two directions can share the same note.
    # A staff line can hide the tails of Q and y in a tempo after a repeat count.
    corrections = {w for w in words if re.fullmatch(r'\([QO]uickl[vy]\)', w.text)
                   and any(t.text.lower() == 'times' and t.confidence >= 80
                           and 0 < w.x - t.x - t.w < 2 * space and abs(t.center - w.center) < 0.5 * space
                           for t in words)}
    words = sorted(w for w in words if 0.65 * space <= w.h <= 3.4 * space
                   and 0 < w.w <= 24 * space and (w.confidence >= 24 or w in corrections))
    ink = None
    found = []
    for index, word in enumerate(words):
        after_count = word in corrections
        if after_count:
            word = word._replace(text='(Quickly)')
        key = expression._key(word.text)
        if key not in expression._STARTS and key != 'oco':
            if not (word.h >= 2 * space and re.fullmatch('All[ec][gf]ro', word.text)):
                continue
            # The loops in a handwritten e and g can look like c and f.
            word = word._replace(text='Allegro')
        line = _line(words, index, word)
        match = _phrase(line, vocabulary, grey)
        if not match:
            continue
        phrase, text, mark = match
        if not after_count and mark != 'ritardando' and max(w.confidence for w in phrase) < 38:
            continue
        if mark in expression.ENGLISH_DIRECTIONS and not text.lstrip('(')[:1].isupper():
            continue
        if text in ('Quickly', 'Slowly', 'Slow') and len(line) > 1 and line[1].text.islower():
            continue
        left = word.x
        right = phrase[-1].x + phrase[-1].w
        top = min(w.y for w in phrase)
        bottom = max(w.y + w.h for w in phrase)
        x, y = (left + right) / 2, (top + bottom) / 2
        if any(_overlap(m, left, right, y, mark, space) for m in (*existing, *found)):
            continue
        if key == 'rit' and word.text.isupper():
            continue
        if key == 'rit' and text.isalpha():
            if ink is None:
                ink = (grey < 170).astype('uint8')
            if _continued(ink, word):
                text += ':'
        choices = []
        for i, staff in enumerate(staves):
            if not staff['x0'] - space <= x <= staff['x1'] + space:
                continue
            dy = (y - staff['rows'][2]) / space
            if -8 <= dy < -2.45 or (key == 'rit' and 2.6 < dy < (7 if text.endswith(':') else 4.3)):
                choices.append((abs(dy), i, dy))
        if not choices:
            continue
        _, i, dy = min(choices)
        if key == 'rit':
            if any(abs(w.center - y) <= word.h * 0.65 and 0 < left - w.x < 21 * word.h
                   and re.fullmatch(r'sp[i1l]', w.text.strip('.,-–—').lower()) for w in words):
                continue
        if key in ('rit', 'moderately') and text.isalpha():
            if ink is None:
                ink = (grey < 170).astype('uint8')
            if expression._period(ink, right, top, bottom - top):
                text += '.'
        if dy > 0 and not text.endswith(('.', ':')):
            continue
        staff = staves[i]
        target = left + min(space, (right - left) / 2)
        count = text.startswith('(') and any(w.text.lower() == 'times' and 0 < left - w.x - w.w < 2 * space
                                              and abs(w.center - y) < space for w in words)
        if (mark not in expression._TEMPO_CHANGES and (count or left < staff['x0'] + 18 * space)
                and not any(staff['x0'] + 5 * space < edge < left for edge in staff.get('barlines', ()))):
            target = staff['x0']
        found.append(dict(staff=i, x=x, y=y, mark=mark, text=text,
                          box=[left, top, right, bottom], target_x=target))
    return found


def _clear_staves(grey, staves, space):
    """Separate words that touch a staff. Remove long beams from the remaining text."""
    import cv2
    import numpy as np

    page = grey.copy()
    for staff in staves:
        top = round(staff['rows'][0] - 0.19 * space)
        bottom = round(staff['rows'][4] + 0.19 * space)
        left = round(staff['x0'] - 0.12 * space)
        right = round(staff['x1'] + 0.12 * space)
        page[max(0, top):bottom, max(0, left):right] = 255
    page[page > 212] = 255
    lines = cv2.morphologyEx((page < 105).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((1, max(round(9 * space), 5)), np.uint8))
    page[lines > 0] = 255
    return page


def _without_rit(words, space):
    """Use a clear senza to confirm a damaged copy of the instruction on another staff."""
    clear = [w for w in words if w.text.lower() == 'senza' and w.confidence >= 60]
    if not clear:
        return words
    repaired = list(words)
    for j, first in enumerate(words[:-1]):
        last = words[j + 1]
        if (first.confidence < 55 or last.confidence < 45
                or not re.fullmatch(r's?en[zs]a', first.text, re.I)
                or not re.fullmatch(r'ri[ltf]', last.text, re.I)
                or not 0 <= last.x - first.x - first.w < 2 * space
                or abs(first.center - last.center) > space
                or not any(abs(v.x - first.x) <= 3 * space and abs(v.y - first.y) > 5 * space for v in clear)):
            continue
        left = first.x - (round(space) if len(first.text) == 4 else 0)
        repaired[j] = first._replace(text='senza', x=left, w=first.x + first.w - left)
        repaired[j + 1] = last._replace(text='rit')
    return repaired


def _copies(grey, staves, space, box):
    """Compare the printed letters with the other staves on the same page."""
    import cv2
    left, top, right, bottom = box
    h, w = bottom - top, right - left
    if min(h, w) < 0.8 * space or min(left, top) < 0:
        return
    sample = grey[top:bottom, left:right]
    if sample.shape != (h, w) or sample.min() == sample.max():
        return
    for k, staff in enumerate(staves):
        y = staff['rows'][2]
        if abs(y - (top + bottom) / 2) < 2.4 * space:
            continue
        x0 = max(0, int(staff['x0']))
        x1 = int(staff['x1'])
        start = max(0, round(y - 8.7 * space))
        band = grey[start:round(y - 1.8 * space), x0:x1]
        if band.shape[0] < h or band.shape[1] < w:
            continue
        _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(band, sample, cv2.TM_CCOEFF_NORMED))
        if score < 0.65:
            continue
        a, b = x0 + dx, start + dy
        if abs(b - top) < 2 * space and abs(a - left) < w:
            continue
        yield score, k, (a, b, a + w, b + h)


def _repeated(grey, staves, space, existing, marks, page):
    found = []
    for seed in marks:
        if seed['mark'] not in ('ritardando', 'senza-ritardando', 'legato') or seed['text'].endswith(':'):
            continue
        tasks = [(seed['mark'], seed['text'], seed['box'])]
        if seed['mark'] == 'senza-ritardando':
            # The same hand can write rit without the qualifier in the next system.
            x0, top, x1, bottom = seed['box']
            for word in page:
                if word.text == 'rit' and word.x + word.w == x1 and top <= word.center <= bottom:
                    tasks.append(('ritardando', 'rit', (word.x, word.y, x1, word.y + word.h)))
                    break
        for mark, text, box in tasks:
            copies = list(_copies(grey, staves, space, box))
            for score, k, (a, b, c, d) in copies:
                x, y = (a + c) / 2, (b + d) / 2
                if any(_overlap(m, a, c, y, mark, space) for m in (*existing, *marks, *found)):
                    continue
                ending = text.lower().endswith(('rit', 'rit.'))
                period = ending and expression._period((grey[b:d, a:c + d - b] < 170).astype('uint8'),
                                                        c - a, 0, d - b)
                if score < 0.8:
                    # A slur can cross the piano instruction. Require two clear copies and a final period.
                    if not period or sum(value >= 0.8 and abs(left - a) < 5 * space
                                         for value, _, (left, *_rest) in copies) < 2:
                        continue
                printed = text + '.' if period and not text.endswith('.') else text
                # The piano direction can sit below the upper staff of the pair.
                if (period and k and staves[k - 1]['system'] == staves[k]['system']
                        and y - staves[k - 1]['rows'][2] < staves[k]['rows'][2] - y):
                    k -= 1
                target = a + space
                if mark == 'legato' and a - staves[k]['x0'] < 18 * space:
                    target = staves[k]['x0']
                found.append(dict(mark=mark, text=printed, staff=k, x=x, y=y,
                                  box=[a, b, c, d], target_x=target))
    return found


def _trim_slur(words, grey, space):
    """Read a count again when a slur touches the last letters."""
    from . import ocr

    for index, word in enumerate(words):
        if word.text.lower() != 'sing' or word.confidence < 70:
            continue
        line = _line(words, index, word)
        if len(line) < 2:
            continue
        count = line[1]
        if count.confidence >= 35 or not count.text.lower().startswith('twi') or count.h <= word.h:
            continue
        pad = round(0.4 * space)
        top, bottom = max(0, word.y - pad), round(word.y + 0.85 * word.h)
        patch = grey[top:bottom, max(0, count.x - pad):count.x + count.w + pad]
        try:
            result = ocr._line(patch, lang='eng')
        except OSError:
            continue
        if len(result) == 1 and result[0][0].lower() == 'twice' and result[0][3] >= 70:
            words[words.index(count, index + 1)] = count._replace(text=result[0][0], h=word.h, confidence=result[0][3])


def _sung_counts(words, staves, space, existing, grey=None):
    """Read pass headings and counts near the first and last notes."""
    words = sorted(w for w in words if 0.6 * space < w.h < 3.4 * space)
    if grey is not None:
        _trim_slur(words, grey, space)
    words = [w for w in words if w.confidence >= 35]
    found = []
    for index, word in enumerate(words):
        closing = re.fullmatch(r'\([1-9][0-9]?', word.text)
        if not closing and word.text.lower() not in ('sing', 'sung', 'first'):
            continue
        line = _line(words, index, word)
        for end in range(min(6, len(line)), 1, -1):
            phrase = line[:end]
            text = ' '.join(w.text for w in phrase)
            if (expression._TIMES.fullmatch(text) or expression._FIRST_PASSES.fullmatch(text)
                    or expression._CLOSING_COUNT.fullmatch(text)):
                break
        else:
            continue
        if max(w.confidence for w in phrase) < 70:
            continue
        box = [word.x, min(w.y for w in phrase), phrase[-1].x + phrase[-1].w, max(w.y + w.h for w in phrase)]
        left, top, right, bottom = box
        y = (top + bottom) / 2
        if closing:
            # A count beneath the last chord applies at the release of the longest voice.
            choices = [(y - st['rows'][4], i) for i, st in enumerate(staves)
                       if 0 < y - st['rows'][4] < 6 * space and -space <= st['x1'] - right < 7 * space]
            if not choices:
                continue
            _, i = min(choices)
            location = dict(staff=i, target_x=staves[i]['x1'])
            if grey is not None and text.endswith(')'):
                last = phrase[-1]
                tail = grey[last.y:last.y + last.h, last.x:right + last.h]
                if expression._period((tail < 170).astype('uint8'), last.w, 0, last.h):
                    text += '.'
        else:
            location = expression._repeat_target(staves, text, box, left)
            if not location:
                continue
            i = location['staff']
            if not 0 < staves[i]['rows'][0] - y <= 7 * space:
                continue
            # A clef and a time signature can separate the count from the opening barline.
            if text.lower().startswith(('sing ', 'sung ')):
                for edge, kind in staves[i].get('repeat_edges', ()):
                    if kind == 'repeat_forward' and left - 7 * space < edge <= left:
                        location.update(target_x=edge, before_note=True)
        if any(m['mark'] == 'repeat' and m.get('staff') == i and left - space < m['x'] < right + space
               and abs(m['y'] - y) < 2 * space for m in (*existing, *found)):
            continue
        found.append(dict(mark='repeat', text=text, box=box, x=(left + right) / 2, y=y, **location))
    return found


def _section_repeats(words, staves, space, existing):
    """Keep the singer and section number or the complete title from the previous page."""
    for j, word in enumerate(words):
        if word.text.lower() not in ('choir:', 'clergy:', 'people:', 'cantor:', '(repeat'):
            continue
        # Use reading order because a long title can continue on the next line.
        for end in range(j + 4, min(j + 18, len(words)) + 1):
            phrase = words[j:end]
            text = expression._quotes(' '.join(t.text for t in phrase))
            if not expression._SECTION_REPEAT.fullmatch(text):
                continue
            box = [min(t.x for t in phrase), min(t.y for t in phrase),
                   max(t.x + t.w for t in phrase), max(t.y + t.h for t in phrase)]
            left, top, right, bottom = box
            if min(t.confidence for t in phrase) < 35 or bottom - top > 5.5 * space:
                break
            where = expression._repeat_target(staves, text, box)
            if not where:
                break
            if not any(m['mark'] == 'repeat' and m.get('staff') == where['staff']
                       and left <= m['x'] <= right and top <= m['y'] <= bottom for m in existing):
                yield dict(mark='repeat', text=text, x=(left + right) / 2, y=(top + bottom) / 2, box=box, **where)
            break


def _numbered_ensembles(words, staves, space, existing):
    """Recover the number when a crop of the singer name omits its left edge."""
    for j, word in enumerate(words):
        if not re.fullmatch(r'[1-9]\.', word.text) or word.confidence < 40:
            continue
        row = []
        for item in words[j:j + 4]:
            if abs(item.center - word.center) > 0.5 * space or item.confidence < 40:
                break
            if row and not -0.2 * space <= item.x - row[-1]['x1'] < 1.25 * space:
                break
            row.append(dict(text=item.text, x0=item.x, top=item.y, x1=item.x + item.w, bottom=item.y + item.h))
        heading = expression._ensemble_heading(row, 0, staves)
        if not heading:
            continue
        _, cue = heading
        left, top, right, bottom = cue['box']
        prior = next((m for m in existing if m['mark'] == cue['mark'] and m.get('staff') == cue['staff']
                      and left <= m['x'] <= right and top <= m['y'] <= bottom), None)
        if prior is None:
            yield cue
        elif cue['text'].endswith(' ' + prior['text']):
            prior.update(cue)


def _pitch_options(words, staves, existing):
    for i, word in enumerate(words):
        if word.text.lower() != 'tone':
            continue
        line = _line(words, i, word, limit=18)
        for j, token in enumerate(line):
            if token.confidence < 40:
                break
            if not token.text.endswith(')'):
                continue
            row = line[:j + 1]
            text = ' '.join(w.text for w in row)
            box = [word.x, min(w.y for w in row), token.x + token.w, max(w.y + w.h for w in row)]
            if cue := expression.tone_pitch(text, box, staves):
                if not any(m['mark'] == 'pitch-cue' and m.get('staff') == cue['staff'] and m.get('text') == text
                           for m in existing):
                    yield cue
            break


def _combine(page, clear, staves, space, grey, existing):
    page = _without_rit(page, space)
    vocabulary = {w.text for w in (*page, *clear) if w.confidence > 60}
    marks = _candidates(page, staves, space, grey, existing, vocabulary)
    marks.extend(_candidates(clear, staves, space, grey, existing + marks, vocabulary))
    marks.extend(_repeated(grey, staves, space, existing, marks, page))
    for words in (page, clear):
        marks.extend(_sung_counts(words, staves, space, existing + marks, grey))
        marks.extend(_section_repeats(words, staves, space, existing + marks))
        marks.extend(_numbered_ensembles(words, staves, space, existing + marks))
        marks.extend(_pitch_options(words, staves, existing + marks))
    return marks


def read(grey, staves, space, existing, exe, *, line_words=()):
    if not staves or not grey.size or space <= 0:
        return []
    page = _words(grey, exe)
    clear = _words(_clear_staves(grey, staves, space), exe)
    marks = _combine(page, clear, staves, space, grey, existing)
    # A clef or slur can join a heading in one of the three text passes.
    labels = [dict(text=w.text, x0=w.x, x1=w.x + w.w, top=w.y, bottom=w.y + w.h)
              for w in (*page, *clear) if w.confidence >= 60]
    marks.extend(singer_headings(staves, [*line_words, *labels]))
    return marks
