"""Read large, light pencil instructions before the reader cuts the page into systems."""
import re

import cv2
import numpy as np

from . import ocr


def _pencil(strip, space):
    # Exclude dark print and the gray edges of its strokes.
    width = round(0.33 * space) | 1
    dark = cv2.dilate((strip < 152).astype(np.uint8), np.ones((width, width), np.uint8))
    ink = (strip < 245).astype(np.uint8) & (1 - dark)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(ink)
    w, h, area = boxes.T[2:]
    keep = ((area > 0.11 * space ** 2) & (area < 5.2 * space ** 2) & (area < 0.64 * w * h)
            & (h > 0.28 * space) & (w < 5.5 * space) & (h < 5.5 * space))
    letters = boxes[keep & (h > space) & (w > 0.4 * space) & (area > 0.23 * space ** 2)]
    return keep[labels].astype(np.uint8), sorted(letters.tolist())


def _rows(letters, space):
    row = []
    for box in letters:
        x, y, w, h, _ = box
        if row:
            a, b, u, v, _ = row[-1]
            if x - a - u > 5 * space or abs(y - b + (h - v) / 2) > 2 * space:
                yield row
                row = []
        row.append(box)
    if row:
        yield row


def _box(row):
    return (min(x for x, *_ in row), min(y for _, y, *_ in row),
            max(x + w for x, _, w, *_ in row), max(y + h for _, y, _, h, _ in row))


def _read(ink, row, ratio=0.95, mode='7'):
    x, y, right, bottom = _box(row)
    strip = 255 - ink[y:bottom, x:right] * 255
    image = cv2.resize(strip, None, fx=ratio / 2, fy=0.5, interpolation=cv2.INTER_AREA)
    words = ocr._line(np.pad(image, 14, constant_values=255), psm=mode)
    return ' '.join(w[0] for w in words).lower()


def _breathing(ink, row, space):
    # The wide space between two words separates the two repeated g's from the tall letters in breathing.
    gaps = [b[0] - a[0] - a[2] for a, b in zip(row, row[1:])]
    split = gaps.index(max(gaps)) + 1
    if max(gaps) < 1.4 * space or not (5 <= split <= 8 and 6 <= len(row) - split <= 10):
        return False
    first = _read(ink, row[:split])
    if not re.fullmatch(r's.{1,3}[gq]{2}er', first):
        return False
    second = _read(ink, row[split:])
    # Tesseract can read the descenders as q and separate the crossed t from the following h.
    return second.startswith('brea') and len(second) >= 8 and 't' in second[4:]


def directions(grey, staff):
    """Use the original image when an instruction crosses the gap between two systems."""
    space = staff['space']
    if space < 12 or not np.isfinite(space) or not ocr.available():
        return []
    line = staff['lines'][0]
    left = max(0, int(staff['left']))
    top = max(0, round(min(y for _, y in line) - 7 * space))
    bottom = max(0, round(max(y for _, y in line)))
    strip = grey[top:bottom, left:round(staff['right'] + 6 * space)]
    if not strip.size:
        return []
    ink, letters = _pencil(strip, space)
    found = []
    for row in _rows(letters, space):
        if not 8 <= len(row) <= 18:
            continue
        x, y, right, base = _box(row)
        if right - x < 14 * space or base - y > 7 * space:
            continue
        if _breathing(ink, row, space):
            mark, text, target = 'stagger-breathing', 'stagger breathing', x
        elif _read(ink, row, 0.65, '13') == 'slow on last':
            mark, text, target = 'slow-on-last', 'SLOW ON LAST', (x + right) / 2
        else:
            continue
        found.append(dict(mark=mark, text=text, placement='above', x=left + (x + right) / 2,
                          y=top + (y + base) / 2, target_x=left + target))
    return found
