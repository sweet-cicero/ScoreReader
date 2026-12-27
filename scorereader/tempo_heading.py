"""Read handwritten tempo words above the title of a score."""
import re

import cv2
import numpy as np


def _quickly(parts, ink, space):
    # The q and the final y extend below the short cursive letters between them.
    for x, y, w, h in parts:
        if not (1.6 * space < h < 3.5 * space and 0.45 * h < w < 0.95 * h):
            continue
        first = ink[y:y + h, x:x + w]
        if (not first[:h // 3, :w // 4].any() or not first[:h // 3, 3 * w // 4:].any()
                or not first[-h // 3:, w // 3:].any() or first[-h // 3:, :w // 4].any()):
            continue
        for a, b, u, v in parts:
            if not (2.3 * h < a - x < 4.6 * h and 0.75 * v < u < 1.5 * v
                    and 0.5 * h < v < 1.3 * h and 0.25 * h < b - y < 0.7 * h):
                continue
            tail = ink[b:b + v, a:a + u]
            if (not tail[:v // 3, -u // 3:].any() or not tail[-v // 3:, :u // 3].any()
                    or tail[-v // 3:, u // 2:].any()):
                continue
            joined = [(c, d, p, q) for c, d, p, q in parts if x + w <= c < a
                      and 0.18 * h < p < 0.95 * h and 0.18 * h < q < 0.95 * h
                      and abs(d + q - b) < 0.32 * h]
            if (4 <= len(joined) <= 7 and sum(p for _, _, p, _ in joined) > 0.55 * (a - x - w)
                    and any(q < 0.4 * h for _, _, _, q in joined)):
                return x, y, a + u, max(y + h, b + v)
    return None


def _slow(parts, ink, space):
    # Look for two short o shapes after a t and a taller l in the final word.
    for x, y, w, h in parts:
        if not (0.8 * space <= h <= 1.9 * space and 0.34 * h < w < 0.82 * h):
            continue
        # The lower curve of the first o must span both sides of the letter.
        curve = ink[y + h // 2:y + h, x:x + w]
        if not curve[:, :w // 3].any() or not curve[:, -w // 3:].any():
            continue
        second = [(c, d, p, q) for c, d, p, q in parts if 0.65 * h < c - x < 1.45 * h
                  and 0.7 * h < q < 1.3 * h and 0.3 * h < p < 0.8 * h and abs(d - y) < 0.24 * h]
        if len(second) != 1:
            continue
        if not any(0.3 * h < x - a < h and u < 0.45 * h and b < y and 0.5 * h < v < 1.4 * h
                   for a, b, u, v in parts):
            continue
        start = [(a, b, u, v) for a, b, u, v in parts if 3.5 * h < x - a < 7 * h
                 and 1.25 * h < v < 2.25 * h and 0.6 * v < u < 1.4 * v and y - 1.6 * h < b < y]
        stop = [(a, b, u, v) for a, b, u, v in parts if 2.4 * h < a - x < 4.5 * h
                and 1.2 * h < v < 2 * h and 0.6 * v < u < 1.4 * v and abs(y - b) < h]
        if len(start) != 1 or len(stop) != 1:
            continue
        a, b, u, v = start[0]
        c, d, p, q = stop[0]
        letters = [(k, l, r, t) for k, l, r, t in parts if c + p <= k < c + p + 2 * h
                   and abs(l - y) < 0.6 * h and 0.75 * h < t < 1.5 * h]
        if len(letters) != 2:
            continue
        o, last = sorted(letters)
        if o[2] >= o[3] or last[2] < last[3] or last[0] <= o[0] + o[2]:
            continue
        # The final exclamation point can have a very faint vertical stroke.
        end = last[0] + last[2]
        for k, l, r, t in parts:
            if (0.25 * h < k - end < 1.4 * h and r < 0.3 * h and 0.25 * h < t < 0.65 * h
                    and abs(l + t - last[1] - last[3]) < 0.3 * h and
                    any(abs(j - k) < 0.3 * h and z < 0.3 * h and 0.8 * h < l - f < 3 * h
                        for j, f, z, _ in parts)):
                return a, min(b, d), k + r, l + t
    return None


def smooth(grey, left, line, space):
    """Read a rising cursive Smooth in the upper margin."""
    if space < 8:
        return None
    top = max(0, round(line - 12 * space))
    strip = grey[top:round(line), :round(left + 14 * space)]
    if strip.shape[0] < 3 * space:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats((strip < 228).astype(np.uint8))
    boxes = [(x, y, w, h, k) for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1)
             if area > .25 * space ** 2 and h > .75 * space]
    for x, y, w, h, k in boxes:
        if not (2.3 * space < h < 4.5 * space and .6 * h < w < 1.1 * h):
            continue
        # Follow the upper and lower curves of the capital S.
        r, c = np.nonzero(labels[y:y+h, x:x+w] == k)
        if (not .06 < len(r) / (w * h) < .27
                or np.median(c[(r > .08 * h) & (r < .32 * h)]) > .34 * w
                or np.median(c[(r > .54 * h) & (r < .78 * h)]) < .69 * w):
            continue
        for a, b, u, v, j in boxes:
            if not (2.15 * h < a - x < 2.85 * h and -.36 * h < b - y < .2 * h
                    and .39 * h < v < .72 * h and .67 * v < u < 1.22 * v):
                continue
            # The second o must have a closed counter after the short connected letters.
            mask = (labels[b:b+v, a:a+u] == j).astype(np.uint8)
            contours = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
            if not any(cv2.contourArea(edge, oriented=True) > .18 * u * v for edge in contours):
                continue
            short = [p for c, d, p, q, _ in boxes if x + .6 * w < c < a and c + p <= a
                     and .4 * h < q < .8 * h and -.2 * h < d - y < .4 * h]
            if len(short) < 2 or sum(short) < 1.05 * h:
                continue
            # The final t and h have separate tall strokes and a low exit to the right.
            for c, d, p, q, index in boxes:
                if not (a + .35 * u < c < a + 1.65 * u and .78 * h < q < 1.6 * h
                        and 1.2 * q < p < 2 * q and b < d + q < b + v):
                    continue
                tail = labels[d:d+q, c:c+p] == index
                tips = np.flatnonzero(tail[round(.36 * q)])
                if (len(tips) > 1 and np.diff(tips).max() >= .1 * p
                        and tail[round(.4 * q):round(.92 * q), round(.84 * p):].any()):
                    return dict(mark='smooth', text='Smooth', x=(x + c + p) / 2, y=top + (d + y + h) / 2)
    return None


def speeds(grey, left, line, space):
    """Read an underlined speed and its bpm suffix in the upper left margin."""
    from . import ocr

    top = max(0, round(line - 17 * space))
    bottom = round(line - space)
    if space < 8 or bottom - top < 3 * space:
        return []
    strip = grey[top:bottom, :round(left + 13 * space)]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((strip < 185).astype(np.uint8))
    boxes = [(x, y, w, h) for x, y, w, h, n in stats[1:].tolist()
             if .55 * space < h < 2.6 * space and n > .1 * space ** 2]
    for k, (x, y, w, h, n) in enumerate(stats[1:].tolist(), 1):
        if not (2 * space < w < 5.5 * space and h < .65 * w and .07 * space < n / w < .35 * space):
            continue
        # An underline can slope more than the letters above it.
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == k)
        if np.std(yy - np.polyval(np.polyfit(xx, yy, 1), xx)) > .13 * space:
            continue
        digits = sorted((a, b, u, v) for a, b, u, v in boxes if x <= a and a + u <= x + w
                        and space < v < 2.45 * space and .15 * v < u <= 1.1 * v
                        and y - space < b + v < y + h)
        if len(digits) not in (2, 3):
            continue
        units = sorted((a, b, u, v) for a, b, u, v in boxes if x + w <= a < x + w + 3 * space
                       and y - 1.5 * space < b + v < y + .6 * space and u < 3 * space)
        if len(units) not in (2, 3) or units[0][0] > x + w + space or units[0][3] < space:
            continue
        a, b, u, v = units[0]
        f, g, p, q = digits[0]
        angle = np.degrees(np.arctan2(b + v - g - q, a + u / 2 - f - p / 2))
        if abs(angle) > 30:
            continue
        words = digits + units
        x1 = max(i + j for i, _, j, _ in words)
        y0 = min(i for _, i, _, _ in words)
        y1 = max(i + j for _, i, _, j in words)
        crop = strip[max(0, y0 - round(.4 * space)):y1 + round(.13 * space), x:x1 + round(.23 * space)]
        rows, cols = crop.shape
        matrix = cv2.getRotationMatrix2D((cols / 2, rows / 2), round(angle / 3) * 3, 1)
        flat = cv2.warpAffine(crop, matrix, (cols, rows), borderValue=255)
        # Read two letter sizes. Reject conflicting values or a missing unit.
        ink = np.where(flat < 185, 0, 255).astype(np.uint8)
        rates = set()
        for height, border in ((48, 12), (48, 8), (72, 8)):
            scale = height / rows
            image = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            crop = np.pad(image, border, constant_values=255)
            try:
                text = ' '.join(word[0] for word in ocr._line(crop, lang='eng', psm='7'))
            except OSError:
                return []
            if re.fullmatch(r'[1-9]\d{1,2} bpm', text, re.I) and len(text.split()[0]) == len(digits):
                rates.add(text)
        if len(rates) == 1:
            return [dict(mark='tempo', text=rates.pop(), x=(f + x1) / 2, y=top + (y0 + y1) / 2)]
    return []


def paired_headings(grey, line, space):
    """Check two lines of cursive tempo instructions in the upper right margin."""
    from . import ocr

    top = max(0, round(line - 24 * space))
    bottom = round(line - 9 * space)
    left = grey.shape[1] // 2
    if space < 8 or bottom - top < 4 * space:
        return []
    ink = (grey[top:bottom, left:] < 205).astype(np.uint8)
    if not ink.size:
        return []
    boxes = sorted((x, y, w, h) for x, y, w, h, area in cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
                   if .4 * space < h < 2.6 * space and area > .05 * space ** 2)

    def tall_strokes(box, spans):
        x, y, w, h = box
        dark = ink[y:y+h, x:x+w].mean(axis=0) > .6
        return all(dark[round(a*w):round(b*w)].any() for a, b in spans)

    def word(box):
        x, y, end, base = box
        crop = np.pad(grey[top+y:top+base, left+x:left+end], 10, constant_values=255)
        try:
            return ''.join(part[0] for part in ocr._line(crop, lang='eng', psm='7')).lower()
        except OSError:
            return ''

    for x, y, w, h in boxes:
        # Look for the ascenders of f and t. The word before them starts with a crossed t.
        if not (1.3 * space < h < 2.5 * space and 1.7 * h < w < 2.8 * h
                and tall_strokes((x, y, w, h), ((.06, .31), (.57, .85)))):
            continue
        before = [(a, b, u, v) for a, b, u, v in boxes if x - 4.5 * space < a < x
                  and 0 < x - a - u < 1.3 * space and abs(b + v - y - h) < .8 * space
                  and .65 * h < v < 1.2 * h and 1.05 * v < u < 1.9 * v]
        if len(before) != 1 or not tall_strokes(before[0], ((.12, .44),)):
            continue
        middle = before[0][0]
        letters = [(a, b, u, v) for a, b, u, v in boxes if middle - 6 * space < a < middle
                   and a + u < middle and abs(b + v - y - h) < 1.35 * space]
        if len(letters) != 3:
            continue
        start = letters[0][0]
        end = x + w
        marks = [(a, b, u, v) for a, b, u, v in boxes if end < a < end + space
                 and abs(b - y) < 1.3 * space and .6 * h < v < 1.3 * h and u < .45 * v]
        if len(marks) != 1:
            continue
        a, b, u, v = marks[0]
        if not any(abs(c - a) < 1.2 * space and d > b + v and d < b + v + 2 * space
                   and p < .45 * space and q < space for c, d, p, q in boxes):
            continue
        # Keep the lower word separate from the exclamation point on the first line.
        first = (start, min(j for _, j, _, _ in letters), letters[-1][0] + letters[-1][2],
                 max(j + k for _, j, _, k in letters))
        below = [(c, d, p, q) for c, d, p, q in boxes if start - .5 * space < c < x
                 and first[3] <= d <= first[3] + 2 * space and c + p < x + .5 * space]
        if not 4 <= len(below) <= 9:
            continue
        last = (below[0][0], min(d for _, d, _, _ in below),
                max(c + p for c, _, p, _ in below), max(d + q for _, d, _, q in below))
        if word(first) != 'not' or not re.fullmatch(r'slowe(?:r|[—-])?!', word(last)):
            continue
        return [dict(mark='not-too-fast', text='Not too fast!', x=left + (start + a + u) / 2, y=top + (b + first[3]) / 2),
                dict(mark='slower', text='Slower!', x=left + (last[0] + last[2]) / 2, y=top + (last[1] + last[3]) / 2)]
    return []


def heading(grey, left, line, space):
    """Check the left side of the heading for pencil strokes outside the usual crop."""
    top = max(0, round(line - 22 * space))
    bottom = round(line - 8 * space)
    if bottom <= top or space < 4:
        return None
    left = max(0, round(left))
    ink = (grey[top:bottom, left:left + round(30 * space)] < 205).astype(np.uint8)
    if not ink.size:
        return None
    # Long vertical shadows can join handwritten letters on a bound score.
    ink &= ~cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((round(3.3 * space), 1), np.uint8))
    parts = [(x, y, w, h) for x, y, w, h, area in cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
             if area > 0.04 * space * space]
    for read, mark, text in [(_quickly, 'quickly', 'Quickly'), (_slow, 'not-too-slow', 'Not too slow!')]:
        box = read(parts, ink, space)
        if box:
            x, y, right, edge = box
            return dict(mark=mark, text=text, x=left + (x + right) / 2, y=top + (y + edge) / 2)
    return None
