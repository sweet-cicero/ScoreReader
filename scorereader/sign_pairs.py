"""Match each printed accidental to a notehead in a chord."""

from itertools import combinations

import cv2
import numpy as np


def _marks(bare, x, y, space, sign, gap, trim=0.45, limit=4.7):
    """Measure the sign centers in staff spaces from the upper head."""
    left = max(0, round(x - limit * space))
    top = max(0, round(y - 3.4 * space))
    right = max(0, round(x - trim * space))
    tile = bare[top:round(y + (gap + 3) * space), left:right]
    if not tile.size:
        return []
    stats = cv2.connectedComponentsWithStats(tile.astype(np.uint8, copy=False))[2]
    marks = []
    for col, row, w, h, area in stats[1:]:
        width, height = w / space, h / space
        dx = (x - col - w / 2 - left) / space
        # The bowl of a flat gives its pitch. The shaft extends above the bowl.
        center = h - 0.45 * space if sign == -1 else h / 2
        dy = (top + row + center - y) / space
        if (0.77 <= dx <= 3.6 and -0.45 <= dy <= gap + 0.65
                and 0.48 <= width <= (2.2 if sign == 1 else 1.45)
                and (1.05 if sign == -1 else 1.46) <= height <= (4.24 if sign == 1 else 3.25)
                and 0.28 <= area / w / h <= 0.72 and width <= height):
            marks.append((dx, dy, width, height))
    return marks


def _flat_below(bare, staff, upper, right, heads):
    """Restore the third head in a cluster of three consecutive pitches."""
    space = staff['space']
    x = upper['cx']
    if (not 0.8 * space < right['cx'] - x < 1.35 * space
            or not right.get('from_orphan_stem') or not upper.get('from_long_stem_grid')
            or upper['hollow'] or right['hollow'] or len(upper['stems']) != 1):
        return
    stem = upper['stems'][0]
    if stem['direction'] != 'up' or not x < stem['x'] < right['cx']:
        return
    place = round(upper['place']) - 2
    y = staff['rows'][2] - place * space / 2
    column = [h for h in heads if h['staff'] == upper['staff'] and abs(h['cx'] - x) < 0.45 * space]
    if any(round(h['place']) == place for h in column):
        return
    # The same stem must continue to a lower head. Otherwise the right head can have its own down stem.
    below = [h for h in column if h['cy'] > y + 0.65 * space and any(
        s['direction'] == 'up' and abs(s['x'] - stem['x']) < 0.15 * space for s in h.get('stems', ()))]
    if not below:
        return
    for cy in (y, y - space):
        core = bare[round(cy - 0.28 * space):round(cy + 0.28 * space),
                    round(x - 0.35 * space):round(x + 0.35 * space)]
        if not core.size or np.mean(core != 0) < 0.8:
            return
    delta = round(y - upper['cy'])
    added = dict(upper, place=place, cy=y, y0=upper['y0'] + delta, y1=upper['y1'] + delta,
                 stems=[dict(stem, length=y - stem['end'])], paired_attack=x, sign=-1)
    heads.append(added)
    for head in [upper, right, *below]:
        head['paired_attack'] = x
    upper['sign'] = None
    right.update(sign=None, stems=[dict(stem, length=right['cy'] - stem['end'])], tails=dict(upper['tails']))


def _separate(bare, staff, upper, lower, gap, heads):
    """Keep separate signs if the paper has ink at both pitches."""
    space = staff['space']
    sign = upper['sign']
    # An orphan stem can cause two sharp readings on one flat. Preserve both for the stem check.
    if sign == 1 and upper.get('from_orphan_stem') and lower.get('from_orphan_stem'):
        return
    x = min(upper['cx'], lower['cx'])
    y = staff['rows'][2] - round(upper['place']) * space / 2
    marks = _marks(bare, x, y, space, sign, gap)
    # A touching note can hide the nearest sign. Exclude more of the notehead.
    if not marks or any(m[0] > 2.2 for m in marks):
        other = _marks(bare, x, y, space, sign, gap, 0.8)
        if len(other) > len(marks) and (marks or (sign == 1 and min(m[1] for m in other) > 0.75)):
            marks = other
    if not marks or max(m[1] for m in marks) - min(m[1] for m in marks) >= 0.3:
        return
    dx, dy, _, _ = max(marks, key=lambda m: m[2])
    if gap == 0:
        left, right = sorted((upper, lower), key=lambda h: h['cx'])
        # A split sign can give the reader a false head inside the sign.
        if dx < 0.95:
            left['sign'] = None
        else:
            down = [h for h in (left, right) if any(t['direction'] == 'down' for t in h.get('stems', ()))]
            extra = down[0] if len(down) == 1 else right
            extra['sign'] = None
    elif gap == 1 and 0.30 < dy < 0.75:
        # A single component midway between the pitches can contain two joined signs.
        return
    elif dy > gap / 2 + 0.04:
        upper['sign'] = None
        if sign == -1 and gap == 0.5 and 0.85 < dy < 1.2:
            _flat_below(bare, staff, upper, lower, heads)
    elif dy < gap / 2 - 0.04:
        lower['sign'] = None


def _transfer(bare, staff, note, heads):
    """Move a single sign to the pitch at the center of its ink."""
    space = staff['space']
    place = round(note['place'])
    near = [h for h in heads if abs(h['cx'] - note['cx']) < 0.55 * space
            and abs(place - round(h['place'])) in (2, 3)]
    if not near:
        return
    x = note['cx']
    y = staff['rows'][2] - (place / 2 + 2) * space
    marks = _marks(bare, x, y, space, note['sign'], 4, 0.8)
    if not marks and note['sign'] == 0:
        # Exclude the stem when it touches the right stroke of a natural.
        marks = _marks(bare, x, y, space, 0, 4, 1.0)
    if not marks and note['sign'] == 1:
        # A ledger line can join the sharp to a barline.
        marks = _marks(bare, x, y, space, 1, 4, 0.8, 2.25)
    marks = [m for m in marks if m[0] <= 2.6 and abs(m[1] - 2) < 1.8]
    if len(marks) != 1:
        return
    dx, dy, width, height = marks[0]
    if width >= 1.6 or height > 3.3 or dx >= 2.4:
        return
    tolerance = 0.3 if len(near) == 1 else 0.25
    candidates = [h for h in near if abs((place - round(h['place'])) / 2 - (dy - 2)) < tolerance]
    if len(candidates) == 1 and candidates[0].get('sign') is None:
        candidates[0]['sign'], note['sign'] = note['sign'], None


def resolve(layers: dict, heads: list[dict]) -> None:
    """Resolve copied signs and misplaced signs before pitch calculation."""
    for index, staff in enumerate(layers['staves']):
        space = staff['space']
        if space < 10 or not np.isfinite(space):
            continue
        own = [h for h in heads if h['staff'] == index]
        signed = [h for h in own if h.get('sign') in (-1, 0, 1) and not h.get('parentheses')]
        pairs = []
        for a, b in combinations(signed, 2):
            if a['sign'] != b['sign'] or abs(a['cx'] - b['cx']) > 1.3 * space:
                continue
            upper, lower = sorted((a, b), key=lambda h: -h['place'])
            gap = (round(upper['place']) - round(lower['place'])) / 2
            if gap <= 1 or (gap == 1.5 and a['sign'] == 0):
                pairs.append((gap, upper, lower))
        # Remove duplicate signs on one pitch before comparing different pitches.
        for gap, upper, lower in sorted(pairs, key=lambda p: p[0]):
            if upper['sign'] is not None and lower['sign'] is not None:
                _separate(layers['bare'], staff, upper, lower, gap, heads)
        for note in signed:
            if note['sign'] is not None:
                _transfer(layers['bare'], staff, note, own)
