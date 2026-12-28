"""Check the white openings inside chords on printed scans."""

from collections import Counter
from itertools import pairwise

import cv2
import numpy as np

from . import ledger
from .paired_notes import _columns, _whole


def _opening_whole(ink, staff, index, left, right):
    """Find an upright opening with thick rims at both sides before the first note."""
    space, mid = staff['space'], staff['rows'][2]
    top = max(0, round(mid - 2.8 * space))
    x0 = max(0, round(left))
    paper = ink[top:round(mid + 2.8 * space), x0:round(right)] == 0
    if not paper.size:
        return None
    _, _, boxes, centers = cv2.connectedComponentsWithStats(paper.astype(np.uint8))
    holes = [(x0 + x, top + y, h / space, a / space ** 2)
             for (u, v, w, h, a), (x, y) in zip(boxes[1:], centers[1:])
             if u and v and u + w < paper.shape[1] and v + h < paper.shape[0]
             and 0.34 * space < w < 0.65 * space and a > 0.55 * w * h]
    for x, y, height, area in holes:
        place = round(2 * (mid - y) / space)
        center = mid - place * space / 2
        if (abs(place) > 4 or not left + space < x < right - 2 * space
                or center < space or center + space >= ink.shape[0]):
            continue
        if place % 2:
            if abs(y - center) > 0.14 * space or not 0.7 < height < 1:
                continue
        else:
            # A staff line divides the opening into two parts.
            if not 0.12 * space < center - y < 0.35 * space or not 0.22 < height < 0.48:
                continue
            mate = next((a for cx, cy, h, a in holes if abs(cx - x) < 0.12 * space
                         and 0.12 * space < cy - center < 0.35 * space and 0.22 < h < 0.48), None)
            if mate is None:
                continue
            area += mate
        band = ink[round(center - 0.21 * space):round(center + 0.21 * space)]
        if any(np.mean(band[:, round(x + a * space):round(x + b * space)] != 0) < 0.8
               for a, b in ((-0.48, -0.3), (0.3, 0.48))):
            continue
        return _whole(staff, index, x, center, place, area)


def example_wholes(layers, heads, bars, ends):
    """Restore whole notes that start separate examples in the same column."""
    staves = layers['staves']
    if (len(staves) < 3 or not all(s.get('end_bar') and s['space'] >= 12 for s in staves)
            or any(b['rows'][0] - a['rows'][-1] < 12 * a['space'] for a, b in pairwise(staves))):
        return []
    candidates = []
    for i, staff in enumerate(staves):
        space = staff['space']
        lines = sorted(x for x in bars.get(i, ()) if x > ends[i] + space)
        row = [n for n in heads if n['staff'] == i]
        for left, right in pairwise([ends[i], *lines]):
            first = min((n['cx'] for n in row if left < n['cx'] < right), default=None)
            if first is not None and first - left > 4 * space:
                note = _opening_whole(layers['ink'], staff, i, left, first)
                if note:
                    candidates.append(note)
    # Require the same opening on two other staves.
    return [h for h in candidates if len({n['staff'] for n in candidates
            if abs(n['cx'] - h['cx']) < 0.35 * h['staff_ref']['space']}) >= 3]


def _openings(ink: np.ndarray, note: dict, space: float, *, threshold: int | None = None):
    """Measure enclosed areas in staff spaces."""
    x, y = note['cx'], note['cy']
    pad = 2.6 * space
    left, right = max(0, round(x - pad)), round(x + pad)
    top, bottom = max(0, round(y - pad)), round(y + pad)
    region = ink[top:bottom, left:right]
    paper = (region == 0 if threshold is None else region > threshold).astype(np.uint8)
    if not paper.size:
        return
    _, _, stats, centers = cv2.connectedComponentsWithStats(paper)
    for (a, b, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if min(a, b) and b + h < paper.shape[0] and a + w < paper.shape[1]:
            yield (float(left + cx), float(top + cy), w / space, h / space, area / (w * h))


def _stack(ink: np.ndarray, staff: dict, note: dict, left: float, right: float) -> list[dict]:
    """Find two whole notes beside a third note that a staff line bisects."""
    space = staff['space']
    x, y = note['cx'], note['cy']
    place = round(note['place'])
    if place % 2 or abs(place) > 4 or abs(y - staff['rows'][2 - place // 2]) > 0.24 * space:
        return []
    holes = list(_openings(ink, note, space))
    # Require the two parts of the opening at the staff line.
    sides = {cy > y for cx, cy, w, h, fill in holes if abs(cx - x) < 0.4 * space
             and 0.1 * space < abs(cy - y) < 0.35 * space and 0.3 < w < 0.8 and 0.1 < h < 0.4}
    if len(sides) != 2:
        return []
    pair = []
    for cx, cy, w, h, fill in holes:
        step = round((y - cy) * 2 / space)
        if (0.38 < w < 0.8 and 0.42 < h < 0.85 and 0.62 < fill < 0.92
                and abs(step) in (1, 3) and abs(place + step) < 5
                and abs(y - cy - step * space / 2) < 0.2 * space
                and 0.9 * space < abs(cx - x) < 1.6 * space and left + space < cx < right - space):
            pair.append((cx, cy, step, float(w * h * fill)))
    if (len(pair) != 2 or pair[0][2] * pair[1][2] != 3 or abs(pair[0][0] - pair[1][0]) > 0.2 * space
            or not 0.76 * space < abs(pair[0][1] - pair[1][1]) < 1.2 * space):
        return []
    # Keep the displacement for pitch and accidental checks. Group the three notes in one column.
    added = [_whole(staff, note['staff'], cx, cy, place + step, area) for cx, cy, step, area in pair]
    for head in [note, *added]:
        head['paired_attack'] = x
    return added


def _joined_wholes(ink: np.ndarray, staff: dict, x: float) -> list[tuple]:
    """Find the two openings that a gap in a staff line joined."""
    space, rows = staff['space'], staff['rows']
    for cx, cy, w, h, fill in _openings(ink, dict(cx=x, cy=rows[2]), space):
        if (abs(cx - x) > 0.45 * space or not 0.45 < w < 0.9
                or not 1.55 < h < 2.1 or not 0.55 < fill < 0.9):
            continue
        line = min(range(1, 4), key=lambda j: abs(cy - rows[j]))
        y = rows[line]
        if abs(cy - y) > 0.15 * space:
            continue
        left, right = round(cx - 0.7 * space), round(cx + 0.7 * space)
        if left < 0 or right > ink.shape[1] or y < space or y + space >= ink.shape[0]:
            continue
        # A narrow gap connects the two centers. Each opening has thick rims on both sides.
        bridge = ink[round(y) - 1:round(y) + 2, left:right]
        if np.max(np.count_nonzero(bridge, axis=1)) < 0.7 * (right - left):
            continue
        for center in (y - space / 2, y + space / 2):
            band = ink[round(center - 0.16 * space):round(center + 0.16 * space)]
            middle = band[:, round(cx - 0.18 * space):round(cx + 0.18 * space)]
            rims = (band[:, left:round(cx - 0.4 * space)], band[:, round(cx + 0.4 * space):right])
            if middle.any() or any(np.mean(rim != 0) < 0.7 for rim in rims):
                break
        else:
            return [(cx, y - step * space / 2, 4 - 2 * line + step, float(w * h * fill / 2))
                    for step in (1, -1)]
    return []


def _missing_chords(ink: np.ndarray, staff: dict, index: int, group: list[dict], peer: list[dict]) -> list[dict]:
    """Require a simultaneous whole chord on the other staff."""
    space = staff['space']
    if len(group) < 2:
        return []
    result = []
    left = min(h['cx'] for h in group)
    right = max(h['cx'] for h in group)
    for pair in _columns(peer, space):
        if len(pair) != 2 or any(not h['hollow'] or h['stems'] or h.get('dot') or h.get('half_stemless') for h in pair):
            continue
        x = (pair[0]['cx'] + pair[1]['cx']) / 2
        if not left < x < right or any(abs(h['cx'] - x) < 1.5 * space for h in group):
            continue
        result.extend(_whole(staff, index, *values) for values in _joined_wholes(ink, staff, x))
    return result


def _sharp_before_wholes(bare, space, group):
    """Remove the false upstem when it belongs to the sharp beside two whole notes."""
    if len(group) != 2 or any(not n['hollow'] or n.get('dot') or n.get('half_stemless') for n in group):
        return
    upper, lower = sorted(group, key=lambda n: n['cy'])
    if (upper.get('sign') != 1 or lower.get('sign') is not None or upper['stems']
            or len(lower['stems']) != 1 or abs(upper['cx'] - lower['cx']) > 0.2 * space
            or not 0.8 * space < lower['cy'] - upper['cy'] < 1.2 * space):
        return
    stem = lower['stems'][0]
    if (stem['direction'] != 'up' or stem.get('x') is None
            or not 0.9 * space < lower['cx'] - stem['x'] < 1.5 * space):
        return
    holes = list(_openings(bare, upper, space))
    # A whole note has a tall opening. A half note has a narrow diagonal opening.
    for head in group:
        if not any(abs(x - head['cx']) < 0.2 * space and abs(y - head['cy']) < 0.2 * space
                   and 0.4 < w < 0.8 and w < h < 0.95 and fill > 0.65 for x, y, w, h, fill in holes):
            return
    if any(0.1 * space < stem['x'] - x < 0.55 * space and abs(y - upper['cy']) < 0.2 * space
           and 0.2 < w < 0.55 and 0.3 < h < 0.65 and fill > 0.55 for x, y, w, h, fill in holes):
        lower['stems'] = []
        lower['tails'] = {}


def _sharp_gap(ink: np.ndarray, space: float, note: dict, chord: list[dict]) -> bool:
    """Check the gap between a sharp and the upper half note of a chord."""
    if len(chord) != 2 or any(not h['hollow'] or len(h['stems']) != 1 for h in chord):
        return False
    upper, lower = sorted(chord, key=lambda h: h['cy'])
    if (abs(upper['cy'] - note['cy']) > 0.25 * space or abs(upper['cx'] - lower['cx']) > 0.3 * space
            or not 0.8 * space < lower['cy'] - upper['cy'] < 1.2 * space
            or upper['stems'][0]['direction'] != 'up' or lower['stems'][0]['direction'] != 'down'
            or upper.get('sign') is not None or lower.get('sign') != 1):
        return False
    holes = list(_openings(ink, note, space))
    # The sharp has a small opening. Both real half notes have slanted openings.
    if not any(0.25 < w < 0.6 and 0.30 < h < 0.65 and fill > 0.6
               and 1.1 * space < lower['cx'] - x < 1.8 * space and abs(y - lower['cy']) < 0.25 * space
               for x, y, w, h, fill in holes):
        return False
    for head in chord:
        if not any(0.55 < w < 1 and 0.32 < h < 0.65 and w > 1.2 * h and 0.35 < fill < 0.68
                   and abs(x - head['cx']) < 0.2 * space and abs(y - head['cy']) < 0.2 * space
                   for x, y, w, h, fill in holes):
            return False
    return any(0.6 < w < 1.1 and 0.7 < h < 1 and fill < 0.65
               and abs(x - note['cx']) < 0.2 * space and abs(y - note['cy']) < 0.2 * space
               for x, y, w, h, fill in holes)


def _space_wholes(ink, staff, i, left, right):
    """Find a wide whole note between two lines in an empty final measure."""
    space = staff['space']
    top = max(0, round(staff['rows'][0] - space))
    crop = ink[top:round(staff['rows'][-1] + space), left:right]
    if not crop.size:
        return
    # A small break in the side of the note can connect the opening to the paper.
    kernel = np.ones((round(0.18 * space) | 1, 1), np.uint8)
    filled = cv2.morphologyEx(crop.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    boxes = cv2.connectedComponentsWithStats((filled == 0).astype(np.uint8))[2]
    for x, y, w, h, area in boxes[1:].tolist():
        if (min(x, crop.shape[1] - x - w) < round(0.48 * space)
                or not 1.05 * space < w < 1.75 * space or not 0.48 * space < h < 0.85 * space
                or not 0.54 < area / (w * h) < 0.93):
            continue
        cx, cy = left + x + w / 2, top + y + h / 2
        for row, (upper, lower) in enumerate(pairwise(staff['rows'])):
            center = (upper + lower) / 2
            if abs(center - cy) > 0.14 * space:
                continue
            # Require two thick rims. Thin bars and stems can also enclose white paper.
            pad = round(0.48 * space)
            band = crop[round(y + 0.2 * h):round(y + 0.8 * h)]
            rims = band[:, x - pad:x], band[:, x + w:x + w + pad]
            density = [rim.sum() / space ** 2 for rim in rims]
            if min(density) < 0.06 or sum(density) < 0.22:
                continue
            column = ink[max(0, round(center - 1.6 * space)):round(center + 1.6 * space),
                         round(cx - 1.25 * space):round(cx + 1.25 * space)]
            if column.size and column.sum(axis=0).max() < 1.72 * space:
                yield _whole(staff, i, cx, center, 3 - 2 * row, area / (1.6 * space ** 2))


def _ending_whole(ink, staff, i, notes, edges):
    """Check an empty final measure for one wide whole note."""
    space, end = staff['space'], staff['x1']
    start = max((x for x in edges if x < end - space), default=staff['x0'])
    if (space < 10 or not staff.get('end_bar') or not 5 * space <= end - start <= 14 * space
            or any(n['cx'] > start for n in notes)):
        return None
    left, right = round(start + space), round(end - space)
    matches = list(_space_wholes(ink, staff, i, left, right))
    for row, y in enumerate(staff['rows']):
        top = round(y - 0.85 * space)
        crop = ink[max(0, top):round(y + 0.85 * space), left:right]
        if not crop.size or top < 0:
            continue
        stats = cv2.connectedComponentsWithStats((crop == 0).astype(np.uint8))[2]
        # The staff line divides the enclosed white area in two.
        holes = sorted((top + v + h / 2, left + x + w / 2, w, size) for x, v, w, h, size in stats[1:].tolist()
                       if x and v and x + w < crop.shape[1] and v + h < crop.shape[0]
                       and 0.92 * space < w < 1.8 * space and 0.12 * space < h < 0.43 * space
                       and size > 0.48 * w * h)
        if len(holes) != 2:
            continue
        (above, u, w, a), (below, v, width, b) = holes
        x = (u + v) / 2
        if (abs(u - v) > 0.18 * space or abs(w - width) > 0.22 * space
                or not 0.08 * space < min(y - above, below - y) <= max(y - above, below - y) < 0.4 * space
                or min(end - x, x - start) < 2 * space):
            continue
        # Reject a half note with a stem on either side.
        column = ink[max(0, round(y - 1.5 * space)):round(y + 1.5 * space),
                     round(x - 1.25 * space):round(x + 1.25 * space)]
        if column.size and column.sum(axis=0).max() < 1.72 * space:
            matches.append(_whole(staff, i, x, y, 4 - 2 * row, (a + b) / (1.6 * space ** 2)))
    return matches[0] if len(matches) == 1 else None


def _shared_second(ink, space, note, group):
    """Check for a displaced half note on the opposite side of a shared upstem."""
    down = note['stems'][0]
    x, y = note['cx'], note['cy']
    if (down.get('x') is None or down.get('end') is None or abs(down['x'] - x) > 0.2 * space
            or down['end'] - y < 2.5 * space or note.get('tails', {}).get('down')):
        return
    peers = [h for h in group if 0.7 * space < x - h['cx'] < 1.2 * space and h.get('hollow')
             and len(h['stems']) == 1 and h['stems'][0]['direction'] == 'up']
    if (len(peers) < 2 or not any(round(h['place']) == round(note['place']) - 1 for h in peers)
            or not any(h['place'] > note['place'] for h in peers)):
        return
    stems = [h['stems'][0] for h in peers]
    up = stems[0]
    if (up.get('x') is None or up.get('end') is None or not 0.3 * space < x - up['x'] < 0.75 * space
            or any((s.get('x'), s.get('end')) != (up['x'], up['end']) for s in stems)):
        return
    # A diagonal dashed line below the chord can look like a second stem.
    top = round(y + 0.65 * space)
    bottom = round(min(max(h['cy'] for h in peers), down['end'] - 0.5 * space))
    if bottom - top < space:
        return
    pad = max(1, round(0.12 * space))

    def coverage(stem):
        column = round(stem['x'])
        strip = ink[top:bottom, column-pad:column+pad+1]
        return strip.any(axis=1).mean() if strip.size else 0

    if coverage(down) < 0.4 and coverage(up) > 0.9:
        note.update(stems=[dict(up, length=y - up['end'])], tails={'up': 0})


def _split_flat_chord(layers, staff, note, group):
    """Separate two heads on opposite sides of a stem after two printed flats."""
    space = staff['space']
    if (note.get('sign') != -1 or not layers.get('strokes') or any(note.get('tails', {}).values())
            or not 1.65 * space < note.get('x1', 0) - note.get('x0', 0) < 2.35 * space
            or not 1.08 * space < note.get('y1', 0) - note.get('y0', 0) < 1.65 * space
            or any(s['direction'] != 'up' for s in note['stems'])):
        return
    peers = [n for n in group if n is not note and abs(n['cx'] - note['cx']) < 0.75 * space]
    if (not peers or any(len(n['stems']) != 1 or n['stems'][0]['direction'] != 'up'
                         or n['hollow'] != note['hollow'] or n['cy'] > note['cy'] - 0.65 * space
                         or n.get('dot') != note.get('dot') or any(n['tails'].values()) for n in peers)):
        return
    stem = peers[0]['stems'][0]
    if (stem.get('x') is None or stem.get('end') is None or abs(note['cx'] - stem['x']) > 0.22 * space
            or any(abs(n['stems'][0]['x'] - stem['x']) > 0.18 * space for n in peers)):
        return
    x = stem['x']
    upper = round((staff['rows'][2] - note['y0']) * 2 / space - 1)
    y = staff['rows'][2] - upper * space / 2
    if (min(x - 5.7 * space, y - space, layers['ink'].shape[0] - y - 1.6 * space) < 0
            or abs(note['y1'] - y - space) > 0.28 * space
            or any(n['cy'] > y - 0.7 * space for n in peers)):
        return
    # The two bowls must align with adjacent pitches. Either flat can come first.
    flats = []
    for height in (y, y + 0.5 * space):
        signs = [s['x'] for s in layers['strokes'] if s.get('slim') and 1.4 * space < x - s['x'] < 4.6 * space
                 and 1.12 * space < height - s['y0'] < 2.25 * space and 0.32 * space < s['y1'] - height < 0.85 * space
                 and any(0.07 * space < u - s['x'] < 0.55 * space and abs(v - height) < 0.29 * space
                         and area < 0.24 * space**2
                         for u, v, area in ledger._openings(layers['ink'], round(s['x']), round(height), space))]
        if len(signs) != 1:
            return
        flats.extend(signs)
    if not 0.7 * space < abs(flats[0] - flats[1]) < 1.5 * space:
        return
    return _split_second(staff, note, upper, stem, peers)


def _split_second(staff, note, upper, stem, peers):
    """Place the two heads on opposite sides of a shared stem."""
    space, x = staff['space'], stem['x']
    lower = dict(note)
    for h, place, dx in ((note, upper, 0.48), (lower, upper - 1, -0.48)):
        cx, cy = x + dx * space, staff['rows'][2] - place * space / 2
        h.pop('half_stemless', None)
        h.update(place=place, cx=cx, cy=cy, x0=round(cx - 0.52 * space), x1=round(cx + 0.52 * space),
                 y0=round(cy - 0.45 * space), y1=round(cy + 0.45 * space),
                 stems=[dict(stem, length=abs(cy - stem['end']))], tails={stem['direction']: 0}, paired_attack=x)
    for n in peers:
        n['paired_attack'] = x
    return lower


def _upper_seconds(bare, staff, group):
    """Separate an upper second from a third on a down stem."""
    space = staff['space']
    for top in group:
        if (len(top['stems']) != 1 or top.get('sign') is not None or top.get('paired_attack') is not None
                or not 1.7 * space < top.get('x1', 0) - top.get('x0', 0) < 2.4 * space
                or not 1.1 * space < top.get('y1', 0) - top.get('y0', 0) < 1.7 * space):
            continue
        up = top['stems'][0]
        x = up.get('x')
        if (up['direction'] != 'up' or x is None or up.get('end') is None or abs(top['cx'] - x) > 0.2 * space
                or x < space or x + space >= bare.shape[1] or top['cy'] - up['end'] < 1.6 * space):
            continue
        pair = [n for n in group if n is not top and abs(n['cx'] - x) < space]
        if (len(pair) != 2 or any(len(n['stems']) != 1 or n['hollow'] != top['hollow']
                                 or n.get('dot') or any(n.get('tails', {}).values()) for n in [top, *pair])):
            continue
        middle, low = sorted(pair, key=lambda n: n['cy'])
        down = low['stems'][0]
        left = down.get('x')
        if (down['direction'] != 'down' or left is None or down.get('end') is None
                or down['end'] < low['cy'] + space or not 0.75 * space < x - left < 1.35 * space
                or any(abs(n['cx'] - (left + x) / 2) > 0.23 * space for n in pair)
                or round(middle['place']) - round(low['place']) != 2):
            continue
        stem = middle['stems'][0]
        shared = up if stem['direction'] == 'up' else down
        if (stem.get('x') is None or stem.get('end') is None or abs(stem['x'] - shared['x']) > 0.24 * space
                or abs(stem['end'] - shared['end']) > 0.25 * space):
            continue
        # The lower stem must connect both lower heads. The up stem must stop above them.
        first, last = round(middle['cy']), round(low['cy'])
        if first < 0 or last >= bare.shape[0] or first >= last:
            continue
        if bare[first:last, round(left) - 1:round(left) + 2].max(axis=1).mean() < 0.9:
            continue
        upper = round((staff['rows'][2] - (top['y0'] + top['y1']) / 2) * 2 / space + 0.5)
        y = staff['rows'][2] - upper * space / 2
        if upper - round(middle['place']) < 3 or y < space or top['y1'] >= first:
            continue
        if bare[top['y1']:first, round(x) - 1:round(x) + 2].max(axis=1).mean() > 0.65:
            continue
        # Check the height of each outer edge. A single wide head has no step between the edges.
        for side, cy in ((-1, y + space / 2), (1, y)):
            col = round(x + side * 0.78 * space)
            rim = bare[top['y0']:top['y1'], col - 1:col + 2]
            rows = np.flatnonzero(rim.any(axis=1))
            if len(rows) < 0.4 * space or abs(rows.mean() + top['y0'] - cy) > 0.22 * space:
                break
        else:
            middle.update(stems=[dict(down, length=down['end'] - middle['cy'])], tails={'down': 0})
            yield _split_second(staff, top, upper, up, pair)


def _half_touching_whole(layers, staff, group, peer):
    """Find the first of two lower half notes below a sustained whole note."""
    if len(group) != 2 or not layers.get('strokes') or layers.get('bare') is None:
        return
    whole, signed = sorted(group, key=lambda h: h['cx'])
    space = staff['space']
    if (whole['stems'] or whole.get('sign') is not None or whole.get('half_stemless')
            or signed.get('sign') is None or signed.get('tails') != {'down': 0}
            or not all(h['hollow'] and not h.get('dot') for h in group)
            or round(whole['place']) - round(signed['place']) != 2 or round(whole['place']) % 2 == 0
            or signed['cx'] - whole['cx'] < 3 * space):
        return
    if not all(any(n['hollow'] and not n.get('dot') and n.get('tails') == {'down': 0}
                   and abs(n['cx'] - head['cx']) < .55 * space for n in peer) for head in group):
        return
    x = whole['cx']
    place = round(whole['place']) - 1
    y = staff['rows'][2] - place * space / 2
    stems = [s for s in layers['strokes'] if s.get('slim') and s.get('width', space) < .3 * space
             and abs(s['x'] - x) < .32 * space and .4 * space < y - s['y0'] < 1.4 * space
             and 2.3 * space < s['y1'] - y < 4.4 * space]
    if len(stems) != 1:
        return
    # The staff line divides the opening of the lower head. The two halves slope up to the right.
    stem = stems[0]
    sx = stem['x']
    holes = [(u, v) for u, v, w, h, fill in _openings(layers['bare'], whole, space)
             if .22 < w < .86 and .12 < h < .48 and fill > .4
             and .18 * space < u - sx < 1.15 * space and abs(v - y) < .43 * space]
    if len(holes) != 2:
        return
    (a, b), (c, d) = sorted(holes)
    if not (b > y > d and .12 * space < c - a < .72 * space and .24 * space < b - d < .72 * space):
        return
    cx = (a + c) / 2
    whole['paired_attack'] = x
    return dict(staff=whole['staff'], staff_ref=staff, cx=cx, cy=y, place=place,
                x0=sx, x1=round(2 * cx - sx), y0=round(y - .5 * space), y1=round(y + .5 * space),
                stems=[dict(direction='down', x=sx, end=stem['y1'], length=stem['y1'] - y, marks=[], beam_only=False)],
                hollow=True, hole=.2, tails={'down': 0}, sign=None, dot=False, flag_ink=[], ledgers=[],
                paired_attack=x, from_fragment=True)


def _lower_seconds(ink, staff, group):
    """Start a displaced lower chord with the upper voice at the same horizontal position."""
    space = staff['space']
    halves = [h for h in group if h['hollow'] and not h.get('dot') and len(h['stems']) == 1
              and h['stems'][0]['direction'] == 'down' and h['stems'][0].get('x') is not None]
    signed = [h for h in halves if h.get('sign') == -1]
    for lo in signed:
        x = lo['cx']
        near = [h for h in signed if round(h['place']) == round(lo['place']) + 1
                and 0.7 * space < h['cx'] - x < 1.24 * space]
        if len(near) != 1:
            continue
        hi = near[0]
        stem = lo['stems'][0]['x']
        if not x < stem < hi['cx'] or abs(stem - hi['stems'][0]['x']) > 0.18 * space:
            continue
        melody = [h for h in group if h['place'] > hi['place'] + 1.4 and abs(h['cx'] - hi['cx']) < 0.4 * space
                  and len(h['stems']) == 1 and h['stems'][0]['direction'] == 'up']
        if len(melody) != 1 or any(h.get('paired_attack') is not None for h in (lo, hi, melody[0])):
            continue
        for h in (lo, hi, melody[0]):
            h['paired_attack'] = stem
        # At the next downstem the same two heads can touch. Require both openings.
        later = [n for n in halves if n['cx'] > hi['cx'] + space]
        if not later:
            continue
        note = min(later, key=lambda n: n['cx'])
        shaft = note['stems'][0]
        cx = shaft['x']
        if (note.get('sign') is not None or shaft.get('end') is None or abs(note['cx'] - cx) > 0.2 * space
                or not 1.72 * space < note.get('x1', 0) - note.get('x0', 0) < 2.4 * space
                or any(n is not note and abs(n['cx'] - cx) < space for n in halves)):
            continue
        if (abs(note['cy'] - (lo['cy'] + hi['cy']) / 2) > 0.32 * space
                or note.get('paired_attack') is not None or any(note.get('tails', {}).values())):
            continue
        holes = list(_openings(ink, note, space))
        if all(any(abs(u - cx - dx * space) < 0.3 * space and abs(v - n['cy']) < 0.3 * space
                   and 0.16 < w < 1.06 and 0.13 < h < 0.78 for u, v, w, h, _ in holes)
               for n, dx in ((lo, -0.5), (hi, 0.5))):
            yield _split_second(staff, note, round(hi['place']), shaft, [])


def _reciting_chord(ink, staff, i, row, peer, edges):
    """Check for two whole notes above a long recitation on the lower staff."""
    space = staff['space']
    if space < 10 or not row or not peer:
        return
    top, bottom = _columns(row, space), _columns(peer, space)
    for chord, following in pairwise(bottom):
        x = chord[0]['cx']
        if (not any(n['hollow'] and not n['stems'] for n in chord)
                or following[0]['cx'] - x < 12 * space
                or any(x + space < n['cx'] < following[0]['cx'] - space for n in row)):
            continue
        current = [n for n in row if abs(n['cx'] - x) < space]
        if len(current) >= 2 or any(not n['hollow'] or n.get('sign') is not None for n in current):
            continue
        previous = next((group for group in reversed(top) if group[0]['cx'] < x - space), [])
        if len(previous) != 2 or any(previous[0]['cx'] < e < following[0]['cx'] for e in edges):
            continue
        high, low = sorted((round(n['place']) for n in previous), reverse=True)
        if high - low != 2 or high % 2 or high > 4 or low < -4:
            continue
        # The staff lines cross both heads. The wide openings face away from the other head.
        y = staff['rows'][2] - (high + low) * space / 4
        holes = [(a, b, w * h * fill) for a, b, w, h, fill in _openings(ink, dict(cx=x, cy=y), space)
                 if abs(a - x) < 0.55 * space and 0.72 < w < 1.45 and 0.1 < h < 0.48]
        if len(holes) != 2 or abs(holes[0][0] - holes[1][0]) > 0.22 * space:
            continue
        holes.sort(key=lambda item: item[1])
        if not (0.55 * space < y - holes[0][1] < 0.88 * space and 0.55 * space < holes[1][1] - y < 0.88 * space):
            continue
        if current and round(current[0]['place']) not in (high, low):
            continue
        for place, (cx, _, area) in zip((high, low), holes):
            if current and round(current[0]['place']) == place:
                current[0].update(stems=[], tails={})
            else:
                yield _whole(staff, i, cx, staff['rows'][2 - place // 2], place, area)


def _quarter_below_half(group, space):
    """Check a displaced lower head before the last accidental in a four-beat bar."""
    if len(group) != 6 or any(len(n['stems']) != 1 or n.get('dot') or any(n.get('tails', {}).values())
                              for n in group):
        return
    ordered = sorted(group, key=lambda n: n['cx'])
    high = [n for n in ordered if n['stems'][0]['direction'] == 'up']
    low = [n for n in ordered if n['stems'][0]['direction'] == 'down']
    if (len(high) != 2 or len(low) != 4 or not all(n['hollow'] for n in high)
            or low[-1].get('sign') is None or any(n['hollow'] for n in (low[0], low[1], low[3]))):
        return
    note = low[2]
    if (not note['hollow'] or not note.get('net_flip') or note.get('hole', 1) > .12
            or min(n.get('hole', 0) for n in high) < .25
            or abs(high[0]['cx'] - low[0]['cx']) > .25 * space
            or not .35 * space < note['cx'] - high[1]['cx'] < .85 * space
            or not .7 < high[1]['place'] - note['place'] < 1.3):
        return
    # The upper half notes span two lower attacks each. Check the spacing of all four attacks.
    gaps = [b['cx'] - a['cx'] for a, b in pairwise(low)]
    if min(gaps) > 2 * space and max(gaps) < 1.25 * min(gaps):
        note['hollow'] = False


def _faint_halves(grey, row, space, edges):
    """Check two faint openings in a sequence of half-note chords."""
    def pair(notes, hollow):
        if len(notes) != 2 or abs(notes[0]['cx'] - notes[1]['cx']) > 0.2 * space:
            return False
        return all(n['hollow'] == hollow and not n.get('dot') and not any(n.get('tails', {}).values())
                   and len(n['stems']) == 1 and n['stems'][0]['direction'] == direction
                   for n, direction in zip(sorted(notes, key=lambda h: h['cy']), ('up', 'down')))

    def opening(n):
        # Dark copies can leave a small gray patch on one side of the staff line.
        for x, y, w, h, fill in _openings(grey, n, space, threshold=55):
            u, v = (x - n['cx']) / space, (y - n['cy']) / space
            if (u * v < 0 and 0.06 < abs(u) < 0.3 and 0.06 < abs(v) < 0.27
                    and max(w, h) < 0.4 and min(w, h) > 0.05 and w * h * fill > 0.004):
                return True
        return False

    columns = _columns(row, space)
    for before, notes, after in zip(columns, columns[1:], columns[2:]):
        if not pair(notes, False) or not pair(before, True) or not pair(after, True):
            continue
        left, x, right = before[0]['cx'], notes[0]['cx'], after[0]['cx']
        if (min(x - left, right - x) < 3 * space or abs((x - left) - (right - x)) > space
                or any(left < bar < right for bar in edges)):
            continue
        if all(round(n['place']) % 2 == 0 and opening(n) for n in notes):
            for n in notes:
                n['hollow'] = True


def _lower_dot(ink, note, space):
    """Look for a separate dot level with a half note in a space."""
    x, y = note['cx'], note['cy']
    left, right = round(x + 0.3 * space), round(x + 1.65 * space)
    top, bottom = round(y - 0.5 * space), round(y + 0.5 * space)
    if top < 0 or bottom > len(ink) or left < 0 or right > ink.shape[1]:
        return False
    _, _, stats, centers = cv2.connectedComponentsWithStats(ink[top:bottom, left:right].astype(np.uint8))
    return any(a and b and a + w < right - left and b + h < bottom - top
               and 0.2 * space < min(w, h) <= max(w, h) < 0.52 * space and area > 0.55 * w * h
               and 0.75 * space < left + cx - x < 1.4 * space and abs(top + cy - y) < 0.2 * space
               for (a, b, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]))


def _divisi(ink, space, group, rejected):
    """Separate two moving lines under a whole note when only the lower half note has a dot."""
    if len(group) not in (5, 6):
        return
    *first, second, last = sorted(group, key=lambda h: h['cx'])
    if (first[-1]['cx'] - first[0]['cx'] > space or second['cx'] - first[-1]['cx'] < 2 * space
            or last['cx'] - second['cx'] < space or last['hollow'] or not second['hollow']
            or any(not h['hollow'] for h in first) or any(h.get('dot') for h in (second, last))):
        return
    whole, inside, *extra, low = sorted(first, key=lambda h: (-round(h['place']), -h['cx']))
    if (whole['stems'] or whole.get('dot') or any(h.get('half_stemless') for h in group)
            or any(len(h['stems']) != 1 or h['stems'][0]['direction'] != 'down'
                   or any(h.get('tails', {}).values()) for h in group if h is not whole)):
        return
    shaft = low['stems'][0].get('x')
    if (shaft is None or any(h['stems'][0].get('x') != shaft for h in (inside, *extra))
            or round(whole['place']) <= round(inside['place']) or round(inside['place']) <= round(low['place'])
            or round(low['place']) % 2 == 0 or round(low['place']) - round(last['place']) != 1
            or round(inside['place']) - round(second['place']) != 1):
        return
    if extra:
        # A pen mark around the inner head can enclose a small space on the stem.
        copy = extra[0]
        if (round(copy['place']) != round(inside['place']) or abs(copy['cx'] - shaft) > 0.2 * space
                or inside['cx'] - shaft < 0.4 * space or copy.get('sign') is not None
                or copy['x1'] - copy['x0'] > space):
            return
    if not _lower_dot(ink, low, space) or _lower_dot(ink, inside, space):
        return
    rejected.update(map(id, extra))
    low.update(dot=True, dot_sure=True)
    inside.update(dot=False, dot_sure=False, dot_near=False)
    for head, voice in ((whole, 1), (inside, 3), (low, 2), (second, 3), (last, 2)):
        head['divisi_voice'] = voice


def _repeated_thirds(ink, space, row, *, printed=False):
    """Check which stem reaches the middle head of repeated triads."""
    if space < 10:
        return
    columns = _columns(row, space)
    if printed:
        # Check for another chord with the same pitches on this staff.
        counts = Counter(tuple(sorted(round(h['place']) for h in group)) for group in columns if len(group) == 3)
    tails = 0 if printed else 1
    for i, group in enumerate(columns):
        if (len(group) != 3 or any(h.get('dot') or len(h['stems']) != 1 for h in group)
                or len({h['hollow'] for h in group}) != 1 or (not printed and group[0]['hollow'])):
            continue
        high, middle, low = sorted(group, key=lambda h: h['cy'])
        up, stem, down = (h['stems'][0] for h in (high, middle, low))
        if ('end' not in up or up['direction'] != 'up' or down['direction'] != 'down' or stem['direction'] != 'down'
                or abs(stem['x'] - down['x']) > 0.15 * space
                or any(h.get('tails', {}).get(h['stems'][0]['direction']) != tails for h in group)):
            continue
        pitches = sorted(round(h['place']) for h in group)
        if any(q - p != 2 for p, q in pairwise(pitches)):
            continue
        if printed:
            if counts[tuple(pitches)] < 2 or middle.get('sign') is None:
                continue
        else:
            # A change of voice can occur at the first note of a new chord.
            neighbors = columns[max(i - 1, 0):i] + columns[i + 1:i + 2]
            if not any(sorted(round(h['place']) for h in other) == pitches
                       and abs(other[0]['cx'] - group[0]['cx']) < 8 * space for other in neighbors):
                continue
        # Allow the stem to lean. Require continuous ink on the right and a gap on the left.
        radius = round(0.25 * space)

        def contact(a, b, x):
            y = round((a['cy'] + b['cy']) / 2)
            x = round(x)
            if y < radius or x < radius or y + radius >= ink.shape[0] or x + radius >= ink.shape[1]:
                return None
            return ink[y - radius:y + radius + 1, x - radius:x + radius + 1].mean(axis=0)

        upper = contact(high, middle, up['x'])
        lower = contact(middle, low, down['x'])
        if (upper is None or lower is None or np.count_nonzero(upper > 0.95) < 2
                or lower.max() > 0.9 or lower[radius] > 0.75):
            continue
        middle['stems'] = [dict(up, length=middle['cy'] - up['end'])]
        middle['tails'] = dict(high['tails'])


def _breve_positions(ink, staff, x):
    """Read hollow noteheads between two vertical strokes. A staff line can divide a hole."""
    space, middle = staff['space'], staff['rows'][2]
    left, top = round(x - 1.55 * space), round(middle - 5 * space)
    if min(left, top) < 0:
        return []
    tile = ink[top:round(middle + 5 * space), left:round(x + 1.55 * space)]
    if tile.shape[0] < 8 * space or tile.shape[1] < 3 * space:
        return []
    _, _, boxes, centers = cv2.connectedComponentsWithStats((tile == 0).astype(np.uint8))
    holes = [(top + cy, w / space, h / space, area / space ** 2)
             for (a, b, w, h, area), (cx, cy) in zip(boxes[1:], centers[1:])
             if a and b and a + w < tile.shape[1] and b + h < tile.shape[0]
             and abs(left + cx - x) < 0.36 * space and 0.32 * space < w < 1.28 * space
             and 0.08 * space < h < space and area > 0.45 * h * w]
    found = []
    for place in range(-8, 9):
        y = middle - place * space / 2
        near = [(v - y, w, h, area) for v, w, h, area in holes if abs(v - y) < 0.38 * space]
        if place % 2:
            if not any(abs(dy) < 0.17 * space and h > 0.28 and area > 0.12 for dy, _, h, area in near):
                continue
        elif not all(any(0.055 * space < sign * dy < 0.35 * space and h < 0.47 for dy, _, h, _ in near)
                     for sign in (-1, 1)):
            continue
        # A breve must have an upright stroke outside each side of the head.
        block = tile[round(y - top - 0.67 * space):round(y - top + 0.67 * space)]
        if not block.size:
            continue
        offsets = (np.flatnonzero(block.mean(axis=0) >= 0.8) + left - x) / space
        if all(np.any((0.93 < side * offsets) & (side * offsets < 1.37)) for side in (-1, 1)):
            found.append((place, float(sum(h[-1] for h in near))))
    return found


def _paired_breves(layers, heads, bars):
    """Check a column of double whole notes on both staves of an unmetered system."""
    ink = layers.get('ink')
    if ink is None or not layers.get('strokes'):
        return
    staves = layers['staves']
    for i, staff in enumerate(staves[:-1]):
        lower = staves[i + 1]
        space = staff['space']
        if (staff.get('number') != 0 or lower.get('number') != 1 or staff['system'] != lower['system']
                or space < 12 or not 0.9 * space < lower['space'] < 1.1 * space
                or any(staff['x0'] + 3 * space < e < staff['x1'] - 2 * space
                       for k in (i, i + 1) for e in bars.get(k, ()))):
            continue
        middle = staff['rows'][2]
        strokes = sorted((s['x'], s['y0'], s['y1']) for s in layers['strokes']
                         if abs((s['y0'] + s['y1']) / 2 - middle) < 3.6 * space
                         and s.get('width', space) < 0.3 * space
                         and 1.1 * space < s['y1'] - s['y0'] < 4.4 * space)
        previous = -np.inf
        for j, (a, top, bottom) in enumerate(strokes):
            for b, y0, y1 in strokes[j + 1:]:
                if b - a > 2.65 * space:
                    break
                x = (a + b) / 2
                if (b - a < 2.12 * space or x - previous < 2 * space
                        or max(abs(y0 - top), abs(y1 - bottom)) > 0.45 * space
                        or not staff['x0'] + 4 * space < x < staff['x1'] - 3 * space):
                    continue
                chord = []
                for k in (i, i + 1):
                    s = staves[k]
                    pitches = _breve_positions(ink, s, x)
                    if len(pitches) != 2 or pitches[1][0] - pitches[0][0] < 2:
                        break
                    for place, hole in pitches:
                        y = s['rows'][2] - place * s['space'] / 2
                        chord.append(dict(_whole(s, k, x, y, place, hole), breve=True))
                if len(chord) != 4:
                    continue
                old = {id(h) for h in heads if h['staff'] in (i, i + 1) and abs(h['cx'] - x) < 1.4 * space}
                if any(id(h) in old and (h.get('sign') is not None or h.get('dot')) for h in heads):
                    continue
                heads[:] = [h for h in heads if id(h) not in old]
                heads.extend(chord)
                previous = x


def _final_dots(bare, space, top, bottom, edges):
    """Confirm two augmentation dots before timing an instruction at the final release."""
    if bare is None or not top or not bottom or space < 12:
        return
    pair = [max(row, key=lambda n: n['cx']) for row in (top, bottom)]
    if (abs(pair[0]['cx'] - pair[1]['cx']) > 0.5 * space or all(n.get('dot') for n in pair)
            or any(not n['hollow'] or n.get('tails') != {'up': 0, 'down': 0} for n in pair)):
        return
    start = max((x for x in edges if x < pair[0]['cx'] - space), default=None)
    if start is None or any(sum(n['cx'] > start for n in row) != 1 for row in (top, bottom)):
        return
    dots = []
    for note in pair:
        x, y = note['cx'], note['cy']
        left, upper = round(x + 0.8 * space), max(0, round(y - 1.1 * space))
        crop = bare[upper:round(y + 0.65 * space), left:round(x + 2.5 * space)]
        if not crop.size:
            return
        pieces = cv2.connectedComponentsWithStats(crop)[2][1:]
        # A narrow pen stroke can make one of the dots tall and the other wide.
        found = [left + a + w / 2 for a, b, w, h, area in pieces
                 if 0.16 * space <= min(w, h) <= max(w, h) <= 0.5 * space
                 and area > 0.6 * w * h and 0.045 * space ** 2 < area < 0.18 * space ** 2
                 and 1.1 * space < left + a + w / 2 - x < 2.1 * space
                 and -0.7 * space < upper + b + h / 2 - y < 0.25 * space]
        if len(found) != 1:
            return
        dots.append(found[0])
    if abs(dots[0] - dots[1]) <= 0.55 * space:
        for note in pair:
            note.update(dot=True, dot_sure=True)


def _dotted_pairs(bare, space, top, bottom):
    """Read the common dotted rhythm of two pairs when the last flag touches the head."""
    if (bare is None or len(top) != 6 or len(bottom) != 6
            or any(len(n['stems']) != 1 for n in top + bottom)):
        return
    group = _columns(top + bottom, space)
    if [len(col) for col in group] != [4, 4, 4]:
        return
    first, middle, last = (sorted(col, key=lambda n: n['cy']) for col in group)
    if (not all(n['hollow'] for n in first[:2]) or any(n.get('dot') for n in first + last)
            or any(n['hollow'] for n in middle + last[:3])
            or any(n.get('tails') not in ({'up': 0}, {'down': 0}) for n in first + middle)
            or [n.get('tails') for n in last] != [{'up': 1}, {'down': 1}, {'up': 1}, {'down': 0}]
            or last[-1].get('sign') is None or not last[-1]['hollow']):
        return
    # The opening between the flag and the head is below the pitch line.
    low = last[-1]
    if not any(abs(x - low['cx']) < .25 * space and .45 * space < y - low['cy'] < space
               and .35 < w < .86 and .15 < h < .5 and fill > .5
               for x, y, w, h, fill in _openings(bare, low, space)):
        return

    def tall_dot(note):
        # A thick copy joins the dot to both staff lines.
        x, y = note['cx'], note['cy']
        a, b = round(x + .7 * space), round(y - 1.4 * space)
        tile = bare[max(0, b):round(y + .4 * space), a:round(x + 2 * space)]
        if not tile.size:
            return False
        return any(u and v and u + w < tile.shape[1] and v + h < tile.shape[0]
                   and .18 * space < w < .55 * space and .72 * space < h < 1.5 * space
                   and abs(b + v + h / 2 - y + .5 * space) < .2 * space and area > .55 * w * h
                   for u, v, w, h, area in cv2.connectedComponentsWithStats(tile)[2][1:].tolist())

    if not (any(n.get('dot') for n in middle) and tall_dot(middle[0]) and tall_dot(middle[-1])):
        return
    for n in first:
        n['hollow'] = True
    for n in middle:
        n.update(dot=True, dot_sure=True)
    low.update(hollow=False, tails={'down': 1})


def _halves_above_quarters(row, space):
    """Align a displaced half note over the first of four lower quarters."""
    if (len(row) != 6 or any(h.get('dot') or h.get('paired_attack') is not None
                             or len(h['stems']) != 1 for h in row)):
        return
    halves = sorted((h for h in row if h.get('hollow')), key=lambda h: h['cx'])
    quarters = sorted((h for h in row if not h.get('hollow')), key=lambda h: h['cx'])
    if (len(halves) != 2 or not any(n.get('sign') is not None for n in quarters)
            or not all(h.get('tails') == {'up': 0} for h in halves)
            or not all(h.get('tails') == {'down': 0} for h in quarters)
            or any(b['cx'] - a['cx'] < 2.5 * space for a, b in zip(quarters, quarters[1:]))):
        return
    first, second = halves
    if (not .5 * space < first['cx'] - quarters[0]['cx'] < 2.5 * space
            or quarters[1]['cx'] - first['cx'] < space
            or abs(second['cx'] - quarters[2]['cx']) > .65 * space
            or any(h['cy'] + space >= q['cy'] for h, q in zip(halves, quarters[::2]))):
        return
    for half, quarter in zip(halves, quarters[::2]):
        half['paired_attack'] = quarter['paired_attack'] = quarter['cx']


def _half_below_eighths(strokes, row, space):
    """Align a displaced half note with the start of a four-note beam."""
    if (not strokes or len(row) != 8 or any(h.get('dot') or len(h['stems']) != 1 for h in row)):
        return
    halves = sorted((h for h in row if h['hollow']), key=lambda n: n['cx'])
    melody = sorted((h for h in row if not h['hollow']), key=lambda n: n['cx'])
    if (len(halves) != 2 or halves[1].get('sign') is None
            or not all(h.get('tails') == {'down': 0} for h in halves)
            or melody[1].get('tails') != {'up': 0}
            or any(h.get('tails') != {'up': 1} for h in melody[2:])):
        return
    first, last = halves
    start, middle = melody[0], melody[2]
    if (abs(first['cx'] - start['cx']) > .35 * space or start['cy'] >= first['cy']
            or not .55 * space < last['cx'] - middle['cx'] < 1.1 * space
            or not .6 * space < last['cy'] - middle['cy'] < 2 * space
            or any(b['cx'] - a['cx'] < 2.5 * space for a, b in zip(melody, melody[1:]))):
        return
    # The first quarter can take the downstem of the half note below it.
    if start.get('tails') == {'down': 0}:
        # A slanted stroke can meet the two heads in slightly different columns.
        upper_x, lower_x = start['stems'][0].get('x'), first['stems'][0].get('x')
        if upper_x is None or lower_x is None or abs(upper_x - lower_x) > .1 * space:
            return
        tips = [s for s in strokes if s.get('slim') and .2 * space < s['x'] - start['cx'] < space
                and 1.6 * space < start['cy'] - s['y0'] < 4 * space
                and .4 * space < start['cy'] - s['y1'] < 1.4 * space]
        if len(tips) != 1:
            return
        tip, = tips
        up = dict(direction='up', x=tip['x'], end=tip['y0'], length=start['cy'] - tip['y0'],
                  marks=[], beam_only=False)
        start.update(stems=[up], tails={'up': 0})
    elif start.get('tails') != {'up': 0}:
        return
    last['paired_attack'] = middle['paired_attack'] = last['cx']


def _held_halves(ink, group, space):
    """Reject the edge of a quarter note as a downstem over a sustained half note."""
    if len(group) != 6 or any(h.get('dot') or h.get('paired_attack') is not None for h in group):
        return
    upper = sorted((h for h in group if not h['hollow']), key=lambda h: h['cx'])
    lower = sorted((h for h in group if h['hollow']), key=lambda h: h['cx'])
    if (len(upper) != 4 or any(h.get('tails') != {'down': 0} for h in lower)
            or any(b['cx'] - a['cx'] < 1.5 * space for a, b in pairwise(upper))):
        return
    for low, high in zip(lower, upper[::2]):
        if abs(low['cx'] - high['cx']) > 0.4 * space or high['place'] - low['place'] < 1.5:
            return
    # The two half notes account for the entire lower voice.
    other = [j for j, h in enumerate(upper) if h.get('tails') != {'up': 0}]
    if other not in ([1], [3]):
        return
    head = upper[other[0]]
    if head.get('tails') != {'up': 0, 'down': 0}:
        return
    stems = {s['direction']: s for s in head['stems']}
    if len(head['stems']) != 2 or set(stems) != {'down', 'up'}:
        return
    down = stems['down']
    if (down.get('end') is None or down.get('x') is None or 'y1' not in head
            or down['end'] > head['y1'] + 0.12 * space or down['end'] - head['cy'] > 0.7 * space):
        return
    # Keep a real stem if it continues in the image beyond the measured end.
    x, y = round(down['x']), round(head['y1'] + 0.12 * space)
    pad = round(0.2 * space)
    strip = ink[y:y + round(0.8 * space), max(0, x - pad):x + pad + 1]
    if strip.size and strip.shape[0] >= 0.7 * space and strip.any(axis=1).mean() < 0.5:
        head['stems'] = [stems['up']]
        head['tails'] = {'up': 0}


def _offset_dotted_half(group, space):
    """Align a dotted half with the quarter and half in the upper voice between two unisons."""
    notes = sorted(group, key=lambda n: n['cx'])
    for i in range(len(notes) - 4):
        first, low, high, held, last = notes[i:i + 5]
        if (not low.get('dot') or not low['hollow'] or low.get('tails') != {'down': 0}
                or high['hollow'] or not held['hollow'] or not 0.8 * space < high['cx'] - low['cx'] < 3 * space
                or round(high['place']) - round(low['place']) != 1):
            continue
        if any(n.get('tails') != {'up': 0} or n.get('dot') or n.get('paired_attack') is not None
               for n in (high, held)):
            continue
        if (low.get('paired_attack') is not None or round(first['place']) != round(low['place'])
                or any(n.get('tails') != {'up': 0, 'down': 0} for n in (first, last))):
            continue
        # The dot and the two adjacent pitches can push the upper head to the right.
        high['paired_attack'] = low['paired_attack'] = low['cx']


def _ledger_stem(bare: np.ndarray, strokes: list[dict], row: list[dict], space: float) -> None:
    """Check for a separate up stem above a pair of half notes on a ledger line."""
    for group in _columns(row, space):
        if (len(group) != 2 or not all(n.get('hollow') and n.get('hole', 0) > 0.12
                                       and len(n['stems']) == 1 and n['stems'][0]['direction'] == 'down'
                                       for n in group)):
            continue
        high, low = sorted(group, key=lambda h: h['cy'])
        if (high['place'] < 5.5 or abs(high['cx'] - low['cx']) > 0.24 * space
                or not 0.82 * space <= low['cy'] - high['cy'] <= 1.18 * space):
            continue
        down = low['stems'][0]
        if ('end' not in down or down['end'] - low['cy'] < 1.8 * space
                or abs(down['x'] - high['stems'][0]['x']) > 0.18 * space):
            continue
        up = [s for s in strokes if 0.4 * space < s['x'] - high['cx'] < 0.8 * space
              and 1.9 * space < high['cy'] - s['y0'] < 4.5 * space
              and abs(s['y1'] - high['cy']) < 0.42 * space]
        if len(up) != 1:
            continue
        # A continuous down stem through the gap can join both notes in the same voice.
        x = round(down['x'])
        band = bare[round(high['cy']):round(low['cy']), max(0, x-2):x+3]
        if not band.size or (band != 0).mean(axis=0).max() >= 0.86:
            continue
        stem = dict(x=up[0]['x'], end=up[0]['y0'], length=high['cy'] - up[0]['y0'],
                    direction='up', beam_only=False, marks=[])
        high.update(stems=[stem], tails={'up': 0})


def _middle_half(bare: np.ndarray, row: list[dict], space: float) -> None:
    """Find which stem reaches the middle head of three half notes a third apart."""
    for group in _columns(row, space):
        if len(group) != 3 or not all(n.get('hollow') and len(n['stems']) == 1 for n in group):
            continue
        high, middle, low = sorted(group, key=lambda h: h['cy'])
        up, down = high['stems'][0], low['stems'][0]
        if (up['direction'] != 'up' or down['direction'] != 'down' or 'end' not in up or 'end' not in down
                or high['cy'] - up['end'] < 1.8 * space or down['end'] - low['cy'] < 1.8 * space
                or any(abs(n['cx'] - middle['cx']) > 0.25 * space
                       or not 0.82 * space <= abs(n['cy'] - middle['cy']) <= 1.18 * space for n in (high, low))):
            continue

        def coverage(stem, direction):
            x, y = round(stem['x']), round(middle['cy'])
            if not 0.35 * space <= direction * (x - middle['cx']) <= 0.8 * space:
                return 0
            # Check the stem and its outer edge. The inner edge can include both curved rims.
            xs = x + direction * np.arange(round(0.1 * space) + 1)
            ys = y - direction * np.arange(2, round(space) - 1)
            if min(xs) < 0 or max(xs) >= bare.shape[1] or min(ys) < 0 or max(ys) >= bare.shape[0]:
                return 0
            return (bare[ys[:, None], xs] != 0).mean(axis=0).max()

        top, bottom = coverage(up, 1), coverage(down, -1)
        if max(top, bottom) < 0.9 or min(top, bottom) > 0.7:
            continue
        stem = up if top > bottom else down
        if stem['direction'] != middle['stems'][0]['direction']:
            middle.update(stems=[dict(stem, length=abs(stem['end'] - middle['cy']))], tails={stem['direction']: 0})


def _open_thirds(holes: np.ndarray, staff: dict, row: list[dict]) -> None:
    """Check two hollow heads that share both detected stems on adjacent staff lines."""
    space = staff['space']
    for group in _columns(row, space):
        if len(group) != 2 or not all(n['hollow'] and len(n['stems']) == 2 for n in group):
            continue
        upper, lower = sorted(group, key=lambda h: h['cy'])
        if (abs(upper['cx'] - lower['cx']) > 0.2 * space
                or not 0.35 * space < lower['cy'] - upper['cy'] < 0.65 * space):
            continue
        stems = [{s['direction']: s for s in note['stems']} for note in (upper, lower)]
        if (not all(set(pair) == {'up', 'down'} for pair in stems)
                or any(abs(stems[0][d]['x'] - stems[1][d]['x']) > 0.2 * space for d in ('up', 'down'))):
            continue
        # A staff line divides the white opening into an upper right and a lower left section.
        line = round(upper['place'])
        line += line % 2
        if not -2 <= line <= 4:
            continue
        ys = staff['rows'][2 - line // 2:4 - line // 2]
        x = (upper['cx'] + lower['cx']) / 2
        if not all(abs(note['cy'] - y) <= 0.6 * space for note, y in zip((upper, lower), ys)):
            continue
        left = max(0, round(x - 0.6 * space))
        top = max(0, round(ys[0] - 0.45 * space))
        patch = holes[top:round(ys[1] + 0.45 * space), left:round(x + 0.6 * space)]
        if not patch.size:
            continue
        _, _, stats, centers = cv2.connectedComponentsWithStats(patch)
        points = [(a + left, b + top) for (a, b), stat in zip(centers[1:], stats[1:])
                  if 0.035 * space ** 2 <= stat[-1] <= 0.18 * space ** 2]
        if len(points) != 4 or not all(any(0.07 * space < sign * (a - x) < 0.4 * space
                                         and 0.07 * space < sign * (y - b) < 0.35 * space for a, b in points)
                                        for y in ys for sign in (1, -1)):
            continue
        for i, (note, y, direction) in enumerate(zip((upper, lower), ys, ('up', 'down'))):
            dy = round(y - note['cy'])
            stem = stems[i][direction]
            if 'end' in stem:
                stem = dict(stem, length=abs(stem['end'] - y))
            note.update(cy=y, place=line - 2 * i, y0=note['y0'] + dy, y1=note['y1'] + dy, stems=[stem])


def recover(layers: dict, heads: list[dict], bars: dict) -> None:
    """Recover whole notes and correct chords before the reader groups notes by onset."""
    _paired_breves(layers, heads, bars)
    if layers.get('grey') is not None and not layers.get('_handwritten_page'):
        for i, staff in enumerate(layers['staves']):
            if staff['space'] >= 12:
                row = [n for n in heads if n['staff'] == i]
                _faint_halves(layers['grey'], row, staff['space'], bars.get(i, ()))
                if layers.get('open_holes') is not None:
                    _open_thirds(layers['open_holes'], staff, row)
                if layers.get('bare') is not None:
                    _middle_half(layers['bare'], row, staff['space'])
                    if layers.get('strokes'):
                        _ledger_stem(layers['bare'], layers['strokes'], row, staff['space'])
                if layers.get('ink') is not None and any(n.get('sign') is not None for n in row):
                    _repeated_thirds(layers['ink'], staff['space'], row, printed=True)
    if layers.get('_handwritten_page') and layers.get('ink') is not None:
        ledger.remove_line_tips(layers['ink'], layers['staves'], heads)
        for i, staff in enumerate(layers['staves']):
            size = sum(s.get('system') == staff.get('system') for s in layers['staves'])
            row = [n for n in heads if n['staff'] == i]
            _repeated_thirds(layers['ink'], staff['space'], row)
            if staff['space'] >= 12 and layers.get('bare') is not None:
                _middle_half(layers['bare'], row, staff['space'])
            if size == 2 and staff.get('number') == 1:
                for left, right in pairwise([-np.inf, *sorted(bars.get(i, ())), np.inf]):
                    _halves_above_quarters([h for h in row if left < h['cx'] < right], staff['space'])
            if size == 2 and staff.get('number') == 0:
                peer = [n for n in heads if n['staff'] == i + 1]
                _final_dots(layers.get('bare'), staff['space'], row, peer, bars.get(i, ()))
                heads.extend(_reciting_chord(layers['ink'], staff, i, row, peer, bars.get(i, ())))
                for left, right in pairwise([-np.inf, *sorted(bars.get(i, ())), np.inf]):
                    group = [h for h in row if left < h['cx'] < right]
                    _half_below_eighths(layers.get('strokes'), group, staff['space'])
            if size != 1:
                continue
            for left, right in pairwise([-np.inf, *sorted(bars.get(i, ())), np.inf]):
                group = [n for n in row if left < n['cx'] < right]
                _offset_dotted_half(group, staff['space'])
                _held_halves(layers['ink'], group, staff['space'])
            if note := _ending_whole(layers['ink'], staff, i, row, bars.get(i, ())):
                heads.append(note)
    if not layers.get('_printed_photocopy') or layers.get('ink') is None:
        return
    ink = layers['ink']
    rejected = set()
    for i, staff in enumerate(layers['staves']):
        space = staff['space']
        if space < 10:
            continue
        row = [h for h in heads if h['staff'] == i]
        peers = [j for j, s in enumerate(layers['staves'])
                 if i != j and 'system' in staff and s.get('system') == staff['system']]
        partner = [h for h in heads if h['staff'] in peers] if len(peers) == 1 else []
        edges = sorted(x for x in bars.get(i, ()) if staff['x0'] < x < staff['x1'])
        for left, right in pairwise([staff['x0'], *edges, staff['x1']]):
            group = [h for h in row if left < h['cx'] < right]
            _quarter_below_half(group, space)
            if layers.get('bare') is not None:
                _sharp_before_wholes(layers['bare'], space, group)
                heads.extend(_upper_seconds(layers['bare'], staff, group))
            heads.extend(_lower_seconds(ink, staff, group))
            if partner and i < peers[0]:
                _divisi(ink, space, group, rejected)
            if partner:
                peer = [h for h in partner if left < h['cx'] < right]
                if i < peers[0]:
                    _dotted_pairs(layers.get('bare'), space, group, peer)
                    if half := _half_touching_whole(layers, staff, group, peer):
                        heads.append(half)
                heads.extend(_missing_chords(ink, staff, i, group, peer))
            for note in group:
                if lower := _split_flat_chord(layers, staff, note, group):
                    heads.append(lower)
                    continue
                if not note['hollow'] or note.get('dot') or note.get('half_stemless'):
                    continue
                if len(group) == 1 and not note['stems']:
                    heads.extend(_stack(ink, staff, note, left, right))
                elif len(note['stems']) == 1 and note['stems'][0]['direction'] == 'down':
                    if note.get('sign') == 1:
                        pair = [h for h in group if 0.5 * space < h['cx'] - note['cx'] < 1.15 * space]
                        if _sharp_gap(ink, space, note, pair):
                            rejected.add(id(note))
                    if id(note) not in rejected and note.get('sign') is not None:
                        _shared_second(ink, space, note, group)
    if rejected:
        heads[:] = [h for h in heads if id(h) not in rejected]
