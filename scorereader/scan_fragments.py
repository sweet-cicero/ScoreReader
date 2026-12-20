"""Recover notes from separate ink fragments in handwritten melodies."""

import cv2
import numpy as np


def _note(staff, i, x, y, place, sx, end, flags, *, hollow=False):
    space = staff['space']
    stem = dict(direction='up', x=sx, end=end, length=y - end, marks=[], beam_only=False)
    return dict(staff=i, staff_ref=staff, cx=x, cy=y, place=place,
                x0=round(2 * x - sx), x1=round(sx), y0=round(y - 0.4 * space), y1=round(y + 0.4 * space),
                hollow=hollow, hole=0.2 if hollow else 0, dot=False, stems=[stem], tails={'up': flags},
                ledgers=[], flag_ink=[], from_fragment=True)


def _flat_and_head(bare, sx, y, space):
    """Check the bowl and upright stroke of a flat beside the lower end of a stem."""
    def patch(a, b, top, bottom):
        return bare[round(y + top * space):round(y + bottom * space),
                    round(sx + a * space):round(sx + b * space)]

    shaft = patch(-1.95, -1.2, -0.85, 0.65)
    if not shaft.size or shaft.sum(axis=0).max() < 0.95 * space:
        return False
    pos = round(sx - 1.95 * space) + int(shaft.sum(axis=0).argmax())
    offset = (pos - sx) / space
    lip = patch(offset + 0.26, offset + 0.65, -0.45, 0.18)
    upper = patch(offset + 0.26, offset + 0.65, -0.83, -0.45)
    # The staff line can divide the head. Require a piece on each side.
    top = patch(-0.85, -0.15, -0.48, -0.03)
    bottom = patch(-0.85, -0.15, 0.03, 0.48)
    return (lip.sum() > 0.04 * space ** 2 and upper.sum() < 0.02 * space ** 2
            and min(top.sum(), bottom.sum()) > 0.05 * space ** 2)


def _beamed_flat(layers, staff, left, right):
    """Check a gap after a single eighth note for a second stem and a flat."""
    space = staff['space']
    first = left['stems'][0]
    place = round(left['place']) + 1
    y = staff['rows'][2] - place * space / 2
    if ('end' not in first or y < 3.5 * space or round(right['place']) != place - 1
            or not 4 * space < right['cx'] - left['cx'] < 7.5 * space):
        return
    bare = layers['bare']
    for stroke in layers.get('strokes', ()):
        sx, end = stroke['x'], stroke['y0']
        if (not 2.0 * space < sx - first['x'] < 3.75 * space or right['cx'] - sx < 1.5 * space
                or abs(stroke['y1'] - y) > 0.25 * space or not 1.75 * space < y - end < 3 * space
                or not 0.25 * space < first['end'] - end < space):
            continue
        if not _flat_and_head(bare, sx, y, space):
            continue
        beam = bare[round(end - 0.08 * space):round(first['end'] + 0.16 * space),
                    round(first['x'] + 0.1 * space):round(sx - 0.15 * space)]
        if beam.size and beam.any(axis=0).mean() >= 0.45:
            h = _note(staff, left['staff'], sx - 0.42 * space, y, place, sx, end, 1)
            h['sign'] = -1
            return h


def _faint_half(bare, staff, left, right):
    """Find a hollow head with a broken stem in a wide gap before an accidental."""
    space = staff['space']
    a = round(left['cx'] + 2.7 * space)
    b = round(right['cx'] - 2.7 * space)
    mid = staff['rows'][2]
    top = max(0, round(mid - 2 * space))
    tile = bare[top:round(mid + 2 * space), a:b]
    if not tile.size:
        return
    fragments = cv2.connectedComponentsWithStats(tile)[2][1:].tolist()
    found = []
    for u, v, w, h, area in fragments:
        if not (0.22 * space < w < 0.58 * space and 0.45 * space < h < 0.85 * space
                and 0.25 < area / (w * h) < 0.73):
            continue
        x, y = a + u, top + v + h / 2
        place = round(2 * (mid - y) / space)
        if (place % 2 == 0 or abs(mid - 0.5 * place * space - y) > 0.14 * space
                or y < 3 * space or x + 1.3 * space > b):
            continue
        for p, q, sw, sh, _ in fragments:
            sx = a + p + sw / 2
            if (not 0.85 * space < sx - x < 1.35 * space or sw > 0.24 * space
                    or not 0.44 * space < sh < space or abs(top + q + sh - y) > 0.16 * space):
                continue
            cx = (x + sx) / 2
            center = bare[round(y - 0.14 * space):round(y + 0.14 * space),
                          round(cx - 0.14 * space):round(cx + 0.14 * space)]
            rim = bare[round(y + 0.15 * space):round(y + 0.42 * space),
                       round(cx):round(sx - 0.12 * space)]
            if center.any() or rim.sum() < 0.012 * space ** 2:
                continue
            # Two separate pieces must line up above the right edge of the oval.
            start = round(y - 2.5 * space)
            col = bare[start:round(y - 0.82 * space), round(sx - 0.24 * space):round(sx + 0.15 * space)]
            rows = np.flatnonzero(col.any(axis=1))
            if (rows.size >= 0.2 * space and rows[-1] - rows[0] >= 0.58 * space
                    and np.diff(rows).max() >= 0.22 * space):
                found.append(_note(staff, left['staff'], cx, y, place, sx, start + int(rows[0]), 0, hollow=True))
    if len(found) == 1:
        return found[0]


def missing_notes(layers, staff, row, edges):
    """Use two adjacent notes to bound a search in a single unbarred melody."""
    space = staff['space']
    if edges or space < 10 or not np.isfinite(space) or staff.get('number', 0):
        return
    notes = sorted(row, key=lambda n: n['cx'])
    for left, right in zip(notes, notes[1:]):
        if (any(h.get('hollow') or h.get('dot') or len(h.get('stems', ())) != 1 for h in (left, right))
                or right.get('tails') != {'up': 0}):
            continue
        note = None
        if left.get('tails') == {'up': 1}:
            note = _beamed_flat(layers, staff, left, right)
        elif (left.get('tails') == {'up': 0} and right.get('sign') is not None
              and 8 * space < right['cx'] - left['cx'] < 16 * space):
            note = _faint_half(layers['bare'], staff, left, right)
        if note is not None:
            yield note
