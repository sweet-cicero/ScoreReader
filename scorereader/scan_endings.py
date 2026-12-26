"""Read handwritten ending numbers when a word touches the staff or a slur."""

from __future__ import annotations

import re
from typing import NamedTuple

import cv2
import numpy as np

from . import ocr


class _Caption(NamedTuple):
    box: tuple[int, int, int, int]
    word: np.ndarray
    underline: bool


def _captions(grey, staff, first, top=None, bottom=None):
    """Find an ordinal followed by a word about six letters wide."""
    space = staff['space']
    line = staff['rows'][0]
    top = max(0, round(line - 5 * space) if top is None else top)
    bottom = round(line - 0.15 * space) if bottom is None else bottom
    left = max(0, round(staff['x0'] + 1.6 * space))
    right = round(staff['x1'] + 2.2 * space if first else staff['x0'] + 26 * space)
    ink = (grey[top:bottom, left:right] < 160).astype(np.uint8)
    if not ink.size:
        return
    stats = cv2.connectedComponentsWithStats(ink)[2]
    parts = sorted((x + left, y + top, w, h) for x, y, w, h, area in stats[1:].tolist()
                   if area > 0.025 * space ** 2 and h <= 2.6 * space)
    for x, y, w, h in parts:
        if not (0.2 * space < w < 1.61 * space and 0.83 * space < h < 2.38 * space):
            continue
        # A narrow 1 can touch the raised letters. A 2 has a wide base.
        joined = w > 0.72 * space
        if first:
            if joined and (w < 1.06 * space or h < 1.24 * space) or not joined and w > 0.57 * h:
                continue
        elif w < 0.68 * space or x > staff['x0'] + 14 * space:
            continue
        near = [(a, b, c, d) for a, b, c, d in parts if 0 < a - x < 4.96 * space
                and abs(b + d / 2 - y - h / 2) < 1.21 * space and c > 0.48 * space and d > 0.17 * space]
        suffix = [(a, b, c, d) for a, b, c, d in near if a - x < (2.07 if first else 2.45) * space
                  and c < 2.39 * space and a + c - x < (3.19 if first else 3.94) * space]
        stop = max((a + c for a, _, c, _ in suffix), default=x)
        # The raised "nd" can touch the first letters of "ending".
        # Locate its right edge above the lowercase letters.
        shared = False
        if not first and stop == x:
            for a, b, c, d in near:
                if not (0.55 * space < a - x < 1.55 * space and 2.39 * space <= c < 4.5 * space
                        and 0.3 * space < y - b < 1.25 * space and abs(b + d - y - h) < 0.3 * space):
                    continue
                raised = grey[b:y + round(0.12 * h), a:a + c] < 160
                cols = np.flatnonzero(raised.any(axis=0))
                if cols.size:
                    edge = a + int(cols[-1]) + 1
                    if 2.22 * space <= edge - x < 3.94 * space and a + c - edge > space:
                        stop = edge
                        shared = True
                        break
        if stop - x < (1.85 if first else 2.22) * space:
            continue
        under = any(b > y + 0.28 * h and d < 0.55 * space and c > max(2.35 * d, 0.65 * space)
                    and a - x >= 0.42 * space for a, b, c, d in suffix)
        if first and joined and not under:
            continue
        start = stop if shared else min((a for a, _, c, d in near if a >= stop - 0.12 * space
                                         and d > 0.46 * space and c > 0.53 * space), default=right)
        if start - stop > 1.6 * space:
            continue
        upper = max(top, round(y - 0.87 * space))
        base = min(bottom, round(y + h + 0.35 * space))
        crop = grey[upper:base, start:round(start + 6.85 * space)]
        columns = np.flatnonzero((crop < 160).sum(axis=0) > 0.13 * space)
        if not columns.size:
            continue
        breaks = np.flatnonzero(np.diff(columns) > 0.63 * space)
        width = next((int(columns[i]) + 1 for i in breaks if columns[i] + 1 > 4 * space), int(columns[-1]) + 1)
        word = crop[:, :width]
        if width >= 4 * space and 0.1 < (word < 160).mean() < 0.42:
            # A slur can continue past the last letter. Keep its context for OCR only.
            letters = np.flatnonzero((word < 160).sum(axis=0) > 0.4 * space)
            if letters.size and letters[-1] >= 4 * space and width - letters[-1] > space:
                width = int(letters[-1]) + 1
            yield _Caption((x, y, start + width, y + h), word, under)


def _shape(word):
    """Scale the word to a common width and center its ink vertically."""
    ink = (word < 160).astype(np.float32)
    scale = ink.shape[1] / 64
    top = np.nonzero(ink)[0].mean() - 19 * scale
    transform = np.float32([[scale, 0, 0], [0, scale, top]])
    patch = cv2.warpAffine(ink, transform, (64, 38), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return cv2.GaussianBlur(patch, (5, 5), 1.35)


def _similarity(first, second):
    """Allow small changes in letter height between the two copies of the word."""
    a, b = np.pad(_shape(first.word), 7), _shape(second.word)
    return max(cv2.matchTemplate(a, cv2.resize(b, None, fx=1.0, fy=scale), cv2.TM_CCOEFF_NORMED).max()
               for scale in (1, 0.9, 1.1))


def _text(crop, scale=1.0, psm='7'):
    image = np.pad(crop, 10, constant_values=255)
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        return ''.join(w[0] for w in ocr._line(image, lang='eng', psm=psm)).lower()
    except OSError:
        return ''


def _confirmed(first, second):
    errors = 3 if first.underline or second.underline else 2
    for scale, mode in ((1, '7'), (1.4, '7'), (1.5, '7'), (1, '8')):
        for caption in (first, second):
            text = _text(caption.word, scale, mode).strip('.,—')
            if len(text) >= 5 and ocr._edit_dist(text, 'ending') <= errors:
                return True
    return False


def _single(grey, staff, caption):
    """Require the full first heading if there is no readable second heading."""
    x, y, right, bottom = caption.box
    space = staff['space']
    if not any(staff['x0'] + space < bar < x < bar + 6 * space for bar in staff.get('barlines', ())):
        return False
    crop = grey[max(0, y - round(0.26 * space)):bottom + round(0.12 * space), x:right]
    text = _text(crop, 1.5).replace(' ', '')
    return bool(re.fullmatch(r'[1|l][s5][t7]e[nhr]ding', text))


def detect(grey, staves, used):
    """Match captions on consecutive single-staff systems."""
    for i, staff in enumerate(staves):
        space = staff['space']
        if (i in used or space < 6 or staff.get('thick', 0) < 0.16 * space
                or sum(s.get('system') == staff.get('system') for s in staves) != 1):
            continue
        first = list(_captions(grey, staff, True))
        # Deskewing can leave the caption at the bottom of the preceding strip.
        if i and staff['rows'][0] - staff.get('top', 0) < 2.2 * space and 'bottom' in staves[i - 1]:
            edge = round(staves[i - 1]['bottom'])
            first.extend(_captions(grey, staff, True, round(edge - 3.25 * space), edge))
        if not first:
            continue
        if i + 1 < len(staves) and i + 1 not in used:
            following = staves[i + 1]
            if (following.get('thick', 0) >= 0.16 * following['space']
                    and sum(s.get('system') == following.get('system') for s in staves) == 1):
                second = list(_captions(grey, following, False))
                pairs = [(_similarity(a, b), a, b) for a in first for b in second]
                for score, a, b in sorted(pairs, key=lambda p: -p[0]):
                    if score < 0.58:
                        break
                    if _confirmed(a, b):
                        yield i, 1, a.box
                        yield i + 1, 2, b.box
                        used.update((i, i + 1))
                        break
        if i not in used:
            for caption in first:
                if _single(grey, staff, caption):
                    yield i, 1, caption.box
                    break
