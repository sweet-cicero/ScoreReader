"""Read navigation instructions in the margins and between systems."""
from __future__ import annotations

import re

import cv2
import numpy as np

from . import ocr


_INSTRUCTION = re.compile(
    r'After completing Verse \d+, repeat \w+ \d+, “[^”]+”'
    r"|Following [\w .’'-]+ prayers?,", re.I,
)


def _bands(grey, space, left, top, right, bottom):
    left, top = max(0, round(left)), max(0, round(top))
    crop = grey[top:round(bottom), left:round(right)]
    if not crop.size:
        return
    ink = crop < 160
    rows = np.flatnonzero(ink.sum(axis=1) > 0.8 * space)
    for group in np.split(rows, np.where(np.diff(rows) > 0.2 * space)[0] + 1):
        if not group.size or not 1.35 * space < group[-1] - group[0] < 2.9 * space:
            continue
        a, b = int(group[0]), int(group[-1])
        cols = np.flatnonzero(ink[a:b + 1].any(axis=0))
        for run in np.split(cols, np.where(np.diff(cols) > 1.9 * space)[0] + 1):
            if run.size and run[-1] - run[0] > 16 * space:
                yield left + int(run[0]), top + a, left + int(run[-1]), top + b


def right_edge(grey, end, top, bottom, space):
    """Keep an isolated direction beside a short staff."""
    if grey.shape[1] - end > 28 * space:
        for x, _, right, _ in _bands(grey, space, end + space, top, grey.shape[1], bottom):
            if x - end <= 7 * space and right - x > 28 * space:
                return min(round(right + space), grey.shape[1])
    return 0


def lower_margin(grey, staff, under):
    """Keep a right-aligned direction or a verse instruction below the last lyric."""
    end, space = staff['right'], staff['space']
    y = staff['lines'][4][-1][1]
    for x, top, right, bottom in _bands(grey, space, staff['left'], y + under, end + space, y + 13 * space):
        if end - right < 2 * space and right - x > 28 * space and top > y + under:
            under = max(under, bottom + space - y)
    # A centered instruction can extend below the normal crop of the last system.
    prior = None
    for box in _bands(grey, space, staff['left'], y + 5 * space, end, y + 19 * space):
        left, top, right, bottom = box
        if right - left < 36 * space or abs(left + right - staff['left'] - end) > 6 * space:
            continue
        if (prior and 0 < top - prior[3] < space and bottom + space > y + under
                and ocr.available() and _INSTRUCTION.fullmatch(_read(grey, prior, space))):
            return bottom + space - y
        prior = box
    return under


def _read(grey, box, space):
    from .expression import _quotes

    x, y, right, bottom = box
    pad = round(space * 0.4)
    raw = grey[max(0, y - pad):bottom + pad, max(0, x - pad):right + pad]
    image = cv2.resize(raw, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)
    try:
        words = ocr._line(image, lang='eng', psm='7')
    except OSError:
        return ''
    text = ' '.join(w[0] for w in words)
    return _quotes(re.sub(r'^Proceedto ', 'Proceed to ', text))


def _direction(text, kind, box, staff, x):
    left, top, right, bottom = box
    return dict(mark=kind, text=text, staff=staff, target_x=x, box=list(box),
                x=(left + right) / 2, y=(top + bottom) / 2)


def read(grey, staves, space, words):
    """Apply a verse direction at the release and a singer heading at the next attack."""
    from .expression import normalize

    # The colon in a singer heading can fall outside the crop of the word TIME.
    for word in words:
        if word['text'] != 'THIRD':
            continue
        x, y = round(word['x0']), round(word['top'])
        for i, staff in enumerate(staves):
            if not 0 < staff['rows'][0] - y < 10 * space:
                continue
            for box in _bands(grey, space, x - space, y - space, x + 32 * space, y + 2.4 * space):
                text = _read(grey, box, space)
                if text.startswith('THIRD TIME:') and normalize(text) == 'repeat':
                    yield _direction(text, 'repeat', box, i, staff['x0'])
            break

    for i, staff in enumerate(staves):
        top, bottom = staff['rows'][0], staff['rows'][4]
        right = staff['x1']
        if grey.shape[1] - right > 28 * space:
            for box in _bands(grey, space, right + space, top, grey.shape[1], bottom):
                if box[0] - right > 7 * space or box[2] - box[0] < 28 * space:
                    continue
                text = _read(grey, box, space)
                if normalize(text) == 'proceed':
                    yield _direction(text, 'proceed', box, i, right)
        stop = staves[i + 1]['rows'][0] - 3 * space if i + 1 < len(staves) else grey.shape[0]
        if stop - bottom < 8 * space:
            continue
        prior = None
        for box in _bands(grey, space, 0, bottom + 4 * space, grey.shape[1], min(stop, bottom + 20 * space)):
            x, y, end, base = box
            # The page crop can put the next line of a verse instruction below a gap.
            if prior and 0 < y - prior[1][3] < prior[2] * space:
                text = prior[0] + ' ' + _read(grey, box, space)
                box = (min(x, prior[1][0]), prior[1][1], max(end, prior[1][2]), base)
                prior = None
            elif end - x > 36 * space or (end - x > 28 * space and right - end < 2 * space):
                text = _read(grey, box, space)
                if _INSTRUCTION.fullmatch(text):
                    # OCR can join the fourth dot to a spaced ellipsis.
                    text = text.replace('. . ..”', '. . . .”')
                    prior = text, box, 6
                    continue
                if text.startswith('THIRD TIME:') and text.endswith(' and'):
                    prior = text, box, 1
                    continue
            else:
                continue
            kind = normalize(text)
            if kind == 'proceed':
                yield _direction(text, kind, box, i, right)
            elif kind == 'repeat' and text.lower().lstrip('(').startswith(
                    ('repeat', 'third time:', 'after completing verse ', 'following ')):
                yield dict(_direction(text, kind, box, i, right), section_repeat=True)
