"""Recover handwritten stems and durations from aligned noteheads."""

from itertools import pairwise

import cv2
import numpy as np


def _columns(row: list[dict], space: float) -> list[list[dict]]:
    cols = []
    for head in sorted(row, key=lambda h: h['cx']):
        if not cols or head['cx'] - cols[-1][0]['cx'] > 0.65 * space:
            cols.append([])
        cols[-1].append(head)
    return cols


def _duration(column: list[dict]) -> int:
    return min((4 if not h['stems'] else 2) if h['hollow'] else 1 for h in column)


def _broken_upstems(row: list[dict], strokes: list[dict], space: float) -> None:
    """Require the upper stem fragment on both attacks of a repeated chord."""
    if len(row) != 4 or any(h['hollow'] or len(h['stems']) != 1 or h['stems'][0]['direction'] != 'down'
                            or h.get('dot') or any(h['tails'].values()) for h in row):
        return
    columns = _columns(row, space)
    if len(columns) != 2 or any(len(group) != 2 for group in columns):
        return
    found = []
    for group in columns:
        upper, lower = sorted(group, key=lambda h: h['cy'])
        if (round(upper['place']) - round(lower['place']) != 2
                or upper['stems'][0]['x'] != lower['stems'][0]['x']):
            return
        matches = [s for s in strokes if s['slim'] and 0.3 * space < s['x'] - upper['cx'] < 0.75 * space
                   and 2.3 * space < upper['cy'] - s['y0'] < 3.8 * space
                   and 0.5 * space < upper['cy'] - s['y1'] < 1.6 * space and s['y1'] - s['y0'] > space]
        if len(matches) != 1:
            return
        found.append((upper, matches[0]))
    if round(found[0][0]['place']) != round(found[1][0]['place']):
        return
    for head, stroke in found:
        head['stems'] = [dict(direction='up', x=stroke['x'], end=stroke['y0'], length=head['cy'] - stroke['y0'],
                              slim=stroke['y1'] - stroke['y0'], marks=[], beam_only=False)]
        head['tails'] = {'up': 0}


def _half_upstems(bare: np.ndarray, heads: list[dict], staves: list[dict]) -> None:
    """Check for a missed upper stem when two handwritten half notes share a downstem."""
    for high in heads:
        if (not high.get('hollow') or len(high['stems']) != 1 or high['stems'][0]['direction'] != 'down'
                or not high['stems'][0].get('handdet_stem')):
            continue
        x, y = high['cx'], high['cy']
        space = staves[high['staff']]['space']
        column = [h for h in heads if h is not high and h['staff'] == high['staff']
                  and abs(h['cx'] - x) < 0.8 * space]
        if len(column) != 1 or space < 8:
            continue
        low = column[0]
        if (not low.get('hollow') or low.get('dot') != high.get('dot') or low['cy'] - y < 0.8 * space
                or len(low['stems']) != 1 or low['stems'][0]['direction'] != 'down'):
            continue
        stem, other = high['stems'][0], low['stems'][0]
        # The upper head can take the lower stem or a short stroke that ends at a ledger line.
        if (other['end'] - low['cy'] < 1.5 * space
                or (stem['end'] - y > space and abs(stem['x'] - other['x']) > 0.2 * space)):
            continue
        left, right = round(x + 0.1 * space), round(x + 1.6 * space)
        top, bottom = round(y - 4 * space), round(y - 0.5 * space)
        if left < 0 or top < 0 or right > bare.shape[1] or bottom > bare.shape[0]:
            continue
        patch = bare[top:bottom, left:right]
        stats = cv2.connectedComponentsWithStats((patch > 0).astype(np.uint8))[2]
        # Require a narrow stroke above the right edge. A beam or a barline crosses the window.
        matches = [(left + a + w // 2, top + b, h) for a, b, w, h, area in stats[1:]
                   if a > 0 and b > 0 and a + w < patch.shape[1] and w < 0.45 * space
                   and 0.4 * space < left + a + w / 2 - x < 1.2 * space
                   and h > 1.4 * space and area > 0.08 * space * h
                   and y - top - b - h < 0.7 * space]
        if len(matches) == 1:
            cx, end, height = map(int, matches[0])
            high['stems'] = [dict(direction='up', x=cx, end=end, length=y - end, slim=height,
                                  marks=[], beam_only=False)]
            high['tails'] = {'up': 0}


def _repeated_quarters(row: list[dict], space: float, signed: bool = False):
    """Check for repeated quarter notes or a chord with an accidental in the upper voice."""
    pairs = [sorted(col, key=lambda h: h['cy']) for col in _columns(row, space)
             if len(col) == 2 and all(len(h['stems']) == 1 for h in col)]
    split = {(round(high['place']), round(low['place'])) for high, low in pairs
             if high['stems'][0]['direction'] == 'up' and low['stems'][0]['direction'] == 'down'}
    for high, low in pairs:
        pitches = round(high['place']), round(low['place'])
        if signed:
            if (high.get('sign') is None or not high.get('from_handdet') or pitches[0] - pitches[1] != 2
                    or not any(a - b == 2 for a, b in split)):
                continue
        elif pitches not in split:
            continue
        if all(not h['hollow'] and not h.get('dot') and not any(h['tails'].values())
               and h['stems'][0]['direction'] == 'down' for h in (high, low)):
            yield high, low


def _closing_third(layers: dict, row: list[dict], bars: list[float], space: float) -> None:
    """Check for a short upstem where two voices converge on a third."""
    columns = _columns(row, space)
    if len(columns) < 2 or any(len(c) != 2 for c in columns[-2:]):
        return
    first, second = (sorted(c, key=lambda h: h['cy']) for c in columns[-2:])
    if any(h['hollow'] or h.get('dot') or any(h['tails'].values()) or len(h['stems']) != 1
           for h in first + second):
        return
    high, low = second
    stems = [h['stems'][0] for h in first + second]
    if ([s['direction'] for s in stems] != ['up', 'down', 'down', 'down']
            or stems[2].get('x') is None or stems[2]['x'] != stems[3].get('x')
            or round(high['place']) - round(low['place']) != 2
            or first[1]['cy'] - first[0]['cy'] <= 1.4 * space):
        return
    # The lower stroke starts near the lower head. The upper stroke must reach the upper head.
    x, y = high['cx'], high['cy']
    if not any(s['slim'] and abs(s['x'] - stems[3]['x']) < .2 * space
               and abs(s['y0'] - low['cy']) < .45 * space and s['y1'] - low['cy'] > 1.4 * space
               for s in layers['strokes']):
        return
    matches = [s for s in layers['strokes'] if s['slim'] and .2 * space < s['x'] - x < .75 * space
               and s['x'] - stems[3]['x'] > .3 * space and 1.9 * space < y - s['y0'] < 3.8 * space
               and y - .5 * space < s['y1'] < low['cy'] + .6 * space
               and all(abs(s['x'] - edge) > .5 * space for edge in bars)]
    if len(matches) != 1:
        return
    stroke, = matches
    cx, end, pad = round(stroke['x']), round(stroke['y0']), max(1, round(.15 * space))
    ink = layers['bare'][end:round(y - .3 * space), max(0, cx - pad):cx + pad + 1]
    if ink.size and ink.any(axis=1).mean() >= .95:
        high['stems'] = [dict(direction='up', x=cx, end=end, length=y - end,
                              slim=stroke['y1'] - end, marks=[], beam_only=False)]
        high['tails'] = {'up': 0}


def _opposed_quarters(layers: dict, row: list[dict], bars: list[float], space: float, *, signed=False) -> None:
    """Check both strokes before assigning a separate stem to the upper quarter note."""
    strokes = layers['strokes']
    for high, low in _repeated_quarters(row, space, signed):
        # Both heads took the lower stem. Its stroke starts at the lower head.
        a, b = high['stems'][0], low['stems'][0]
        if (low['cy'] - high['cy'] < (.8 if signed else 1.2) * space
                or a.get('x') is None or b.get('x') is None or abs(a['x'] - b['x']) > 0.2 * space
                or not any(s['slim'] and abs(s['x'] - b['x']) < 0.2 * space
                           and abs(s['y0'] - low['cy']) < 0.45 * space
                           and s['y1'] - low['cy'] > 1.4 * space for s in strokes)):
            continue
        x, y = high['cx'], high['cy']
        # A nearby barline can make the upper stem too wide for the first check.
        matches = [s for s in strokes if 0.3 * space < s['x'] - x < 1.15 * space
                   and 2.1 * space < y - s['y0'] < 3.8 * space
                   and abs(s['y1'] - y) < 0.65 * space
                   and all(abs(s['x'] - edge) > 0.5 * space for edge in bars)]
        if len(matches) != 1:
            continue
        stroke = matches[0]
        cx, end = round(stroke['x']), round(stroke['y0'])
        pad = max(1, round(0.18 * space))
        bottom = min(round(stroke['y1']) + 1, round(y - 0.3 * space))
        if cx < pad or cx + pad >= layers['bare'].shape[1] or end < 0:
            continue
        ink = layers['bare'][end:bottom, cx-pad:cx+pad+1]
        if ink.size and ink.any(axis=1).mean() >= 0.9:
            high['stems'] = [dict(direction='up', x=cx, end=end, length=y - end,
                                  slim=stroke['y1'] - end, marks=[], beam_only=False)]
            high['tails'] = {'up': 0}


def _detached_upstem(bare: np.ndarray, row: list[dict], space: float) -> None:
    """Separate a repeated chord if its upper stem stops just above the head."""
    for high, low in _repeated_quarters(row, space):
        if high['stems'][0].get('x') is None or high['stems'][0]['x'] != low['stems'][0].get('x'):
            continue
        x, y = high['cx'], high['cy']
        left, right = round(x), round(x + 1.2 * space)
        top, bottom = round(y - 4.3 * space), round(y)
        if left < 0 or right > bare.shape[1] or top < 0 or bottom > bare.shape[0]:
            continue
        # A stem touches neither edge of the window. A beam or a barline can cross an edge.
        patch = bare[top:bottom, left:right]
        stats = cv2.connectedComponentsWithStats((patch > 0).astype(np.uint8))[2]
        stems = [(left + a + w // 2, top + b, h) for a, b, w, h, area in stats[1:]
                 if a > 0 and a + w < patch.shape[1] and b > 0 and w < 0.36 * space
                 and 0.3 * space < left + a + w / 2 - x < 0.75 * space
                 and 2.2 * space < h < 3.4 * space and area > 0.07 * space * h
                 and 0.35 * space < y - top - b - h < 0.8 * space]
        if len(stems) == 1:
            cx, end, height = map(int, stems[0])
            high['stems'] = [dict(direction='up', x=cx, end=end, length=y - end, slim=height,
                                  marks=[], beam_only=False)]
            high['tails'] = {'up': 0}


def _half_chords(top: list[list[dict]], bottom: list[list[dict]], space: float) -> None:
    """Require two aligned boundaries and a small opening in a chord on staff lines."""
    lengths = [_duration(col) for col in bottom]
    total = sum(lengths)
    missing = total - sum(_duration(col) for col in top)
    if total < 6 or missing not in (1, 2):
        return
    matches = []
    for col, following in zip(top, top[1:]):
        if (len(col) != 2 or all(h['hollow'] for h in col) or any(len(h['stems']) != 1 for h in col)
                or {h['stems'][0]['direction'] for h in col} != {'up', 'down'}
                or any(abs(h['place'] - 2 * round(h['place'] / 2)) > 0.3 for h in col)
                or not any(0.01 < (h.get('hole') or 0) < 0.12 for h in col)
                or following[0]['cx'] - col[0]['cx'] < 4.5 * space):
            continue
        a, b = (min(range(len(bottom)), key=lambda j: abs(bottom[j][0]['cx'] - x))
                for x in (col[0]['cx'], following[0]['cx']))
        if (sum(lengths[a:b]) == 2 and abs(bottom[a][0]['cx'] - col[0]['cx']) < 1.4 * space
                and abs(bottom[b][0]['cx'] - following[0]['cx']) < 1.4 * space):
            matches.append(col)
    if len(matches) == missing:
        for pair in matches:
            for head in pair:
                head['hollow'] = True


def _shared_halves(top: list[list[dict]], bottom: list[list[dict]], space: float) -> None:
    """Check two short chords and a false beam against three tenor half notes."""
    if len(bottom) < 4 or len(top) != len(bottom) + 1:
        return
    for i in range(len(bottom) - 3):
        before, pair, single, after, following = top[i:i+5]
        if ([len(col) for col in top[i:i+4]] != [2, 2, 1, 2]
                or any(len(col) != 1 or _duration(col) != 2 for col in bottom[i:i+3])
                or any(abs(a[0]['cx'] - b[0]['cx']) > space
                       for a, b in zip((before, pair, after, following), bottom[i:i+4]))
                or any(len(h['stems']) != 1 for col in top[i:i+4] for h in col)):
            continue
        # Both outer chords lie on staff lines. The lines can fill the openings.
        if (any({h['stems'][0]['direction'] for h in col} != {'up', 'down'} for col in (before, pair, after))
                or any(h['hollow'] or any((h.get('tails') or {}).values())
                       or abs(h['place'] - 2 * round(h['place'] / 2)) > 0.3 for h in before + after)):
            continue
        first, held = sorted(pair, key=lambda h: h['cy'])
        second = single[0]
        if (not held['hollow'] or held['stems'][0]['direction'] != 'down'
                or any(h['hollow'] or h.get('flag_ink') or h['stems'][0]['direction'] != 'up'
                       or (h.get('tails') or {}).get('up') != 1
                       or not h['stems'][0].get('beam_only') for h in (first, second))
                or not first.get('slur_start')
                or not any(m.get('right') and m.get('far', 0) >= 1.2 and m.get('thick', 1) < 0.3
                           for m in second['stems'][0].get('marks', ()))):
            continue
        # The stroke continues past both stems. The middle quarter divides the half note equally.
        x = [col[0]['cx'] for col in (before, pair, after, following)]
        gaps = [b - a for a, b in pairwise(x)]
        if (min(gaps) < 4 * space or max(gaps) > 1.3 * min(gaps)
                or abs(second['cx'] - (x[1] + x[2]) / 2) > space / 2):
            continue
        for head in before + after:
            head['hollow'] = True
        for head in (first, second):
            head['tails']['up'] = 0
        return


def _lost_stem(ink: np.ndarray, bottom: list[list[dict]], space: float) -> None:
    """Keep a whole note when a detached pencil stroke points at the ledger line."""
    if len(bottom) < 3 or len(bottom[0]) != 2 or len(bottom[1]) != 1:
        return
    high, low = sorted(bottom[0], key=lambda h: h['cy'])
    if (high['place'] < 6 or (high.get('hole') or 0) < 0.15 or not high['hollow']
            or len(high['stems']) != 1 or not high['stems'][0].get('lost')
            or high['stems'][0]['direction'] != 'up'
            or any(not h['hollow'] or len(h['stems']) != 1 or h['stems'][0]['direction'] != 'down'
                   for h in (low, bottom[1][0]))):
        return
    # Require a clear gap above the head and two half notes in the lower voice.
    x, y = round(high['stems'][0]['x']), round(high['y0'])
    pad = round(0.3 * space)
    if x < pad or y < pad or y >= ink.shape[0] or x + pad > ink.shape[1] or ink[y-pad:y, x-pad:x+pad].any():
        return
    high['stems'] = []
    high['tails'] = {}


def _unison(ink: np.ndarray, staff: dict, last: dict) -> dict | None:
    """Find two side-by-side whole notes that a staff line divides through the middle."""
    space = staff['space']
    line, y = min(enumerate(staff['rows']), key=lambda pair: abs(pair[1] - last['cy']))
    if abs(y - last['cy']) > 0.35 * space:
        return None
    left, right = round(last['cx'] - 2.5 * space), round(last['cx'] + space)
    top, bottom = round(y - space), round(y + space)
    if left < 0 or top < 0 or bottom > ink.shape[0] or right > ink.shape[1]:
        return None
    _, _, stats, centers = cv2.connectedComponentsWithStats((ink[top:bottom, left:right] == 0).astype(np.uint8))
    holes = [(cx + left, cy + top) for (a, b, w, h, _), (cx, cy) in zip(stats[1:], centers[1:])
             if a > 0 and b > 0 and a + w < right - left and b + h < bottom - top]
    xs = sorted(x for x, cy in holes if y < cy < y + 0.45 * space)
    if (len(xs) != 2 or abs(xs[1] - last['cx']) > 0.2 * space or not 1.0 * space < xs[1] - xs[0] < 1.6 * space
            or any(not any(abs(x - a) < 0.25 * space and y - 0.45 * space < b < y for a, b in holes) for x in xs)):
        return None
    last['place'] = 4 - 2 * line
    return _whole(staff, last['staff'], xs[0], y, last['place'], last.get('hole', 0))


def _whole(staff: dict, index: int, x: float, y: float, place: int, hole: float) -> dict:
    space = staff['space']
    return dict(staff=index, staff_ref=staff, cx=x, cy=y, place=place, hollow=True, hole=hole,
                x0=round(x - 0.6 * space), x1=round(x + 0.6 * space),
                y0=round(y - 0.5 * space), y1=round(y + 0.5 * space),
                stems=[], tails={}, dot=False, ledgers=[], flag_ink=[], sign=None)


def _displaced_whole(ink: np.ndarray, staff: dict, row: list[dict], peer: list[dict]) -> list[dict]:
    """Find the upper note of a second beside a downstem."""
    space = staff['space']
    if len(row) != 3 or len(peer) != 2 or any(not h['hollow'] or h['stems'] for h in peer):
        return []
    first, second, last = sorted(row, key=lambda h: h['cx'])
    if (any(len(h['stems']) != 1 or h['stems'][0]['direction'] != 'down' for h in (first, second))
            or not second['hollow'] or not last['hollow'] or last['stems']
            or not 3 * space < second['cx'] - first['cx'] < 7 * space
            or not 3 * space < last['cx'] - second['cx'] < 8 * space
            or abs(min(h['cx'] for h in peer) - first['cx']) > 1.5 * space
            or abs(max(h['cx'] for h in peer) - last['cx']) > 1.5 * space):
        return []
    place = round(first['place']) + 1
    y = staff['rows'][2] - place * space / 2
    left, right = round(first['cx'] - 2 * space), round(first['cx'])
    top, bottom = round(y - space), round(y + space)
    if left < 0 or top < 0 or bottom > ink.shape[0] or right > ink.shape[1]:
        return []
    paper = (ink[top:bottom, left:right] == 0).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(paper)
    holes = []
    for (x0, y0, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if (x0 > 0 and y0 > 0 and x0 + w < right - left and y0 + h < bottom - top
                and 0.45 * space <= w <= 0.9 * space and 0.4 * space <= h <= 0.85 * space
                and 0.65 <= area / (w * h) <= 0.92 and abs(top + cy - y) < 0.2 * space
                and 0.65 * space <= first['cx'] - left - cx <= 1.4 * space):
            holes.append((left + cx, top + cy, area))
    if len(holes) != 1:
        return []
    x, y, area = holes[0]
    first['hollow'] = True
    added = [_whole(staff, first['staff'], x, y, place, area / space ** 2)]
    twin = _unison(ink, staff, last)
    if twin:
        added.append(twin)
    return added


def _triplet_dot(ink: np.ndarray, heads: list[dict], staves: list[dict]) -> None:
    """Check a dot that touches the staff line above a half note with two stems."""
    for i, staff in enumerate(staves):
        if not i or staff['system'] != staves[i - 1]['system']:
            continue
        space = staff['space']
        if space < 8:
            continue
        lower = _columns([h for h in heads if h['staff'] == i], space)
        upper = _columns([h for h in heads if h['staff'] == i - 1], space)
        for j, column in enumerate(lower):
            if len(column) != 1 or j + 3 >= len(lower):
                continue
            h = column[0]
            if (not h['hollow'] or h.get('dot') or {s['direction'] for s in h['stems']} != {'up', 'down'}
                    or any(not c[0].get('triplet') for c in lower[j + 1:j + 4])):
                continue
            # The other staff must have a dotted note and the same three triplet attacks.
            if not any(abs(c[0]['cx'] - h['cx']) < space and any(q.get('dot') and q['hollow'] for q in c)
                       and all(upper[k + t][0].get('triplet')
                               and abs(upper[k + t][0]['cx'] - lower[j + t][0]['cx']) < space
                               for t in (1, 2, 3)) for k, c in enumerate(upper[:-3])):
                continue
            # The ink below the line must stop before the next notehead.
            y = min(staff['rows'], key=lambda row: abs(row - h['cy'] + space))
            left, right = round(h['cx'] + 1.3 * space), round(h['cx'] + 2.2 * space)
            top, bottom = round(y + 0.16 * space), round(y + 0.43 * space)
            if left < 0 or right > ink.shape[1] or top < 0 or bottom >= ink.shape[0]:
                continue
            patch = ink[top:bottom, left:right]
            width = np.count_nonzero(np.count_nonzero(patch, axis=0) >= 0.15 * space)
            if 0.15 * space <= width <= 0.55 * space and not ink[bottom, left:right].any():
                h['dot'] = True


def _dot_pair(grey, staff, head):
    """Find the duration dot to the left of the two repeat dots."""
    space = staff['space']
    top, bottom = round(staff['rows'][0]), round(staff['rows'][4])
    left, right = round(head['cx']), round(staff['x1'])
    patch = grey[top:bottom, left:right]
    if not patch.size:
        return False
    stats = cv2.connectedComponentsWithStats((patch < 160).astype(np.uint8))[2]
    dots = [(left + x + w / 2, top + y + h / 2) for x, y, w, h, area in stats[1:]
            if 0.18 * space <= min(w, h) <= max(w, h) <= 0.54 * space and area > 0.35 * w * h]
    for x, y in dots:
        if not 0.8 * space < x - left < 1.6 * space or abs(y - head['cy']) > 0.4 * space:
            continue
        for u, v in dots:
            if 0.65 * space < u - x < 1.3 * space and abs(v - y) < 0.25 * space:
                if any(abs(p - u) < 0.2 * space and 0.7 * space < abs(q - v) < 1.3 * space for p, q in dots):
                    return True
    return False


def _split_half(grey, staff, group, bass):
    """Find the two halves of the white center where a line cuts a wide notehead."""
    space = staff['space']
    mid = np.mean([(h['y0'] + h['y1']) / 2 for h in group])
    row, y = min(enumerate(staff['rows']), key=lambda pair: abs(pair[1] - mid))
    if abs(y - mid) > 0.42 * space:
        return
    left, right = round(bass['cx'] - 1.6 * space), round(staff['x1'])
    top, bottom = round(y - 1.2 * space), round(y + 1.2 * space)
    if left < 0 or top < 0 or right <= left or bottom > grey.shape[0]:
        return
    patch = (grey[top:bottom, left:right] < 144).astype(np.uint8)
    size = max(3, round(0.18 * space) | 1)
    ink = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    stats = cv2.connectedComponentsWithStats(1 - ink)[2]
    holes = [(left + a + w / 2, top + b + h / 2) for a, b, w, h, area in stats[1:]
             if 0 < a < patch.shape[1] - w and 0 < b < patch.shape[0] - h
             and 0.27 * space < w < 1.2 * space and 0.12 * space < h < 0.52 * space
             and 0.1 * space < abs(top + b + h / 2 - y) < 0.42 * space and area > 0.4 * w * h]
    if len(holes) != 2:
        return
    (a, b), (c, d) = sorted(holes)
    x = (a + c) / 2
    if not (d < y < b and 0.42 * space < c - a < 1.2 * space and abs(x - bass['cx']) < space):
        return
    # Check the dot above the line. The line can touch the bottom of the dot.
    band = grey[round(y - 0.45 * space):round(y - 0.2 * space), round(x + space):round(x + 1.65 * space)]
    if not band.size or not 0.15 * space <= ((band < 144).mean(axis=0) >= 0.55).sum() <= 0.52 * space:
        return
    stems = []
    for side, direction in ((1, 'up'), (-1, 'down')):
        a, b = sorted(round(x + side * t * space) for t in (0.5, 1.3))
        c, d = sorted(round(y - side * t * space) for t in (0.6, 1.9))
        if min(a, c) < 0 or b > grey.shape[1] or d > grey.shape[0]:
            return
        profile = cv2.dilate((grey[c:d, a:b] < 190).astype(np.uint8), np.ones((1, 3), np.uint8)).mean(axis=0)
        pixels = np.flatnonzero(profile >= 0.55)
        if not pixels.size or np.ptp(pixels) > 0.45 * space:
            return
        stem = round(a + np.median(pixels))
        end = c if side == 1 else d
        for head in group:
            for old in head['stems']:
                if old['direction'] == direction and abs(old['x'] - stem) < 0.3 * space:
                    end = old['end']
        stems.append(dict(direction=direction, x=stem, end=end, length=abs(y - end), marks=[], beam_only=False))
    return dict(cx=float(x), cy=y, place=4 - 2 * row, stems=stems, tails={'up': 0, 'down': 0},
                x0=stems[1]['x'], x1=stems[0]['x'] + 1, y0=round(y - 0.55 * space),
                y1=round(y + 0.55 * space), hollow=True, dot=True)


def _repeat_unisons(grey, staves, heads, bars):
    """Check for a single dotted half note in both voices before a closing repeat."""
    for i, (upper, lower) in enumerate(pairwise(staves)):
        space = upper['space']
        if (space < 10 or upper.get('number', 0) or upper['system'] != lower['system']
                or i + 2 < len(staves) and staves[i + 2]['system'] == upper['system']
                or not all(any(kind == 'repeat_backward' and abs(x - s['x1']) < 2 * space
                               for x, kind in s.get('repeat_edges', ())) for s in (upper, lower))):
            continue
        edges = [max((x for x in bars.get(j, ()) if x < s['x1'] - 2 * space), default=s['x0'])
                 for j, s in ((i, upper), (i + 1, lower))]
        if not all(3.2 * space < s['x1'] - x < 7.5 * space for x, s in zip(edges, (upper, lower))):
            continue
        group, peer = [[h for h in heads if h['staff'] == j and h['cx'] > x] for j, x in enumerate(edges, i)]
        if (len(peer) != 1 or not peer[0]['hollow'] or len(group) not in (1, 2)
                or {s['direction'] for s in peer[0]['stems']} != {'up', 'down'}
                or any(h.get('sign') is not None or any(h.get('tails', {}).values())
                       or abs(h['cx'] - peer[0]['cx']) > 1.5 * space for h in group + peer)
                or not _dot_pair(grey, lower, peer[0])):
            continue
        note = _split_half(grey, upper, group, peer[0])
        if note:
            group[0].update(note)
            if len(group) == 2:
                heads.remove(group[1])
            peer[0]['dot'] = True


def _closing_half(layers, staff, pitch, x):
    """Check for two stems and one duration dot on a repeated pitch."""
    from .symbols import place_row

    space = staff['space']
    y = place_row(staff, pitch)
    stems = []
    for direction, side in (('up', 1), ('down', -1)):
        strokes = [s for s in layers['strokes'] if s.get('slim') and 0.42 * space < side * (s['x'] - x) < 1.2 * space
                   and abs(s['y1' if side == 1 else 'y0'] - y) < 0.65 * space
                   and 1.8 * space < side * (y - s['y0' if side == 1 else 'y1']) < 3.6 * space]
        if len(strokes) != 1:
            return
        stroke = strokes[0]
        end = stroke['y0' if side == 1 else 'y1']
        stems.append(dict(x=stroke['x'], end=end, length=abs(end - y), direction=direction, marks=[], beam_only=False))
    cx = (stems[0]['x'] + stems[1]['x']) / 2
    grey = layers['grey']
    if pitch % 2 and not all(_open_rim(grey, cx, y, space, side) for side in (True, False)):
        return
    a, b = round(cx + 0.95 * space), round(cx + 2.3 * space)
    top, bottom = round(y - 0.9 * space), round(y + 0.9 * space)
    if top < 0 or bottom > len(grey) or b > grey.shape[1]:
        return
    stats = cv2.connectedComponentsWithStats((grey[top:bottom, a:b] < 160).astype(np.uint8))[2]
    dots = [a + u + w / 2 for u, v, w, h, area in stats[1:]
            if 0 < u < b - a - w and 0 < v < bottom - top - h and area > 0.45 * w * h
            and 0.16 * space < min(w, h) <= max(w, h) < 0.55 * space
            and abs(top + v + h / 2 - y) < (0.4 if pitch % 2 else 0.7) * space]
    if len(dots) == 1:
        return cx, y, stems, dots[0]


def _closing_unisons(layers, heads, bars, i):
    """Restore the last bar when two dotted half notes repeat the preceding eighth notes."""
    upper, lower = layers['staves'][i:i + 2]
    space = upper['space']
    if space < 10 or not layers.get('strokes') or layers.get('grey') is None:
        return
    row, peer = [sorted((n for n in heads if n['staff'] == j), key=lambda n: n['cx']) for j in (i, i + 1)]
    if len(row) < 2 or not peer:
        return
    last, left, other = row[-1], row[-2], peer[-1]
    x = last['cx']
    if (not last['hollow'] or last.get('tails') != {'up': 0} or last.get('sign') is not None
            or not 2 * space < upper['x1'] - x < 7 * space or not 3 * space < x - left['cx'] < 6 * space
            or abs(other['cx'] - left['cx']) > 0.5 * space or round(last['place']) != round(left['place'])
            or not round(other['place']) % 2 or any(n.get('tails') != {'up': 1} for n in (left, other))):
        return
    edges = []
    for j, staff, note in ((i, upper, left), (i + 1, lower, other)):
        if any(edge > note['cx'] for edge in bars.get(j, ())):
            return
        # Each barline must extend to both outer lines and stay clear of both stems.
        strokes = [s for s in layers['strokes'] if s.get('slim') and note['cx'] + 1.35 * space < s['x'] < x - 1.6 * space
                   and s['y1'] - s['y0'] > 3.4 * space and abs(s['y0'] - staff['rows'][0]) < 0.5 * space
                   and abs(s['y1'] - staff['rows'][4]) < 0.5 * space]
        if len(strokes) != 1:
            return
        edges.append(strokes[0]['x'])
    if abs(edges[0] - edges[1]) > 0.7 * space:
        return
    a = _closing_half(layers, upper, round(last['place']), x)
    b = _closing_half(layers, lower, round(other['place']), x)
    if not a or not b or abs(a[3] - b[3]) > 0.45 * space or abs(a[0] - b[0]) > 0.6 * space:
        return
    bass = _whole(lower, i + 1, b[0], b[1], round(other['place']), 0.0)
    bass['from_fragment'] = True
    for j, note, pair in ((i, last, a), (i + 1, bass, b)):
        bars[j].append(edges[j - i])
        note.update(stems=pair[2], tails={'up': 0, 'down': 0}, dot=True, dot_sure=True)
    return bass


def _opening_note(layers, index, x, model, hollow):
    """Check a downstem and the quarter rest above it on a staff without a clef."""
    staff = layers['staves'][index]
    s, y = staff['space'], round(model['cy'])
    left, right = round(max(staff['x0'] + s, x - 1.5 * s)), round(x)
    top, bottom = round(y + 0.55 * s), round(y + 2 * s)
    if left >= right or y < 4.2 * s or bottom > len(layers['grey']):
        return None
    stroke = (layers['grey'][top:bottom, left:right] < 168).astype(np.uint8)
    columns = np.flatnonzero(cv2.dilate(stroke, np.ones((1, 3), np.uint8)).mean(axis=0) > 0.85)
    if not len(columns) or np.ptp(columns) > 0.45 * s:
        return None
    stem = left + round(float(columns.mean()))
    cx = stem + 0.6 * s
    patch = layers['bare'][round(y - 0.55 * s):top, stem:round(stem + 1.35 * s)]
    if not patch.size or patch.mean() < 0.56:
        return None
    # A staff line can divide the small hole in the bass note.
    _, _, holes, _ = cv2.connectedComponentsWithStats((patch == 0).astype(np.uint8))
    inside = [area for a, b, w, h, area in holes[1:].tolist()
              if a and b and a + w < patch.shape[1] and b + h < len(patch)]
    hole = sum(inside) / s ** 2
    if (hole >= 0.012) != hollow:
        return None
    x0, y0 = round(stem + 0.12 * s), round(y - 4.2 * s)
    above = layers['bare'][y0:round(y - 0.66 * s), x0:round(stem + 1.85 * s)]
    _, _, parts, _ = cv2.connectedComponentsWithStats(above)
    rests = [(a, b, w, h) for a, b, w, h, area in parts[1:].tolist()
             if 0.52 * s < w < 1.5 * s and 2.2 * s < h < 3.6 * s and 0.22 < area / (w * h) < 0.77]
    if len(rests) != 1:
        return None
    a, b, w, h = rests[0]
    rest = dict(staff=index, x=x0 + a + w / 2, x0=x0 + a, x1=x0 + a + w, top=y0 + b, bottom=y0 + b + h,
                middle=(y0 + b + h / 2 - staff['rows'][2]) / s, kind='quarter', length=1)
    mark = dict(direction='down', x=stem, end=bottom, length=bottom - y, marks=[], beam_only=False)
    note = _whole(staff, index, cx, y, round(model['place']), hole)
    note.update(hollow=hollow, stems=[mark], tails={'down': 0}, from_fragment=True)
    return note, rest


def _delayed_entry(layers, i, upper, lower, rests):
    """The two lower voices can sing while the upper voices rest on the first beat."""
    s = layers['staves'][i]['space']
    if (s < 10 or [len(c) for c in upper] != [2, 2, 2] or [len(c) for c in lower] != [1, 2, 2]
            or any(h['hollow'] for col in upper + lower for h in col)
            or any(abs(a[0]['cx'] - b[0]['cx']) > 1.3 * s for a, b in zip(upper, lower))):
        return []
    # The missing notes repeat the first pitches of the two lower voices.
    found = []
    # A half note in the bass lasts through the first upper entry.
    for j, row in enumerate((upper, lower)):
        first, second, third = (col[0]['cx'] for col in row)
        x = first - (second - first)
        staff = layers['staves'][i + j]
        if (not 1.5 * s < x - staff['x0'] < 4 * s or not 3 * s < second - first < 6 * s
                or abs(third - 2 * second + first) > s or staff.get('thick', 0) < 0.15 * s
                or any(r['staff'] == i + j and r['x'] < first for r in rests)):
            return []
        bass = j == 1
        model = max(row[1 if bass else 0], key=lambda h: h['cy'])
        entry = _opening_note(layers, i + j, x, model, hollow=bass)
        if not entry:
            return []
        found.append(entry)
    if abs(found[0][0]['cx'] - found[1][0]['cx']) > s:
        return []
    rests.extend(rest for _, rest in found)
    return [note for note, _ in found]


def _opposing_eighths(bare, staff, x, pitches):
    """Locate both short stems and both flags of a handwritten third."""
    space = staff['space']
    if min(x, bare.shape[1] - x) < 3 * space:
        return
    stems = []
    for side, pitch in zip((1, -1), pitches):
        y = staff['rows'][2] - pitch * space / 2
        if min(y, bare.shape[0] - y) < 4 * space:
            return
        a, b = sorted((round(x + side * 0.14 * space), round(x + side * 1.4 * space)))
        length = 1.9 if side > 0 else 0.95
        top, bottom = sorted((round(y - side * 0.4 * space), round(y - side * length * space)))
        cols = np.flatnonzero(bare[top:bottom, a:b].mean(axis=0) > 0.85)
        if len(cols) < 2:
            return
        sx = round(a + float(np.median(cols[cols - cols[0] < 0.4 * space])))
        # A downstem can touch a letter below the flag.
        first, last = (-2.45, -1.12) if side > 0 else (0.5, 1.49)
        flag = bare[round(y + first * space):round(y + last * space),
                    round(sx + 0.36 * space):round(sx + 0.84 * space)]
        if not 0.18 < flag.mean() < 0.7 or flag.any(axis=0).mean() < 0.9:
            return
        ys = np.flatnonzero(flag.any(axis=1))
        end = round(y + first * space) + int(ys[0] if side > 0 else ys[-1])
        stems.append(dict(direction='up' if side > 0 else 'down', x=sx, end=end,
                          length=abs(y - end), marks=[], beam_only=False))
    if 0.8 * space < stems[0]['x'] - stems[1]['x'] < 1.75 * space:
        return stems


def _repeated_eighths(bare, staff, i, upper, lower):
    """Use a repeated third and a parallel eighth-note chord to check missing heads."""
    from .beams import _ovals

    space = staff['space']
    for chord in lower:
        if len(chord) != 2 or any(n['hollow'] or list(n['tails'].values()) != [1] for n in chord):
            continue
        x = sum(n['cx'] for n in chord) / 2
        here = [n for group in upper for n in group if abs(n['cx'] - x) < space]
        if len(here) >= 2 or any(n['hollow'] or n.get('sign') is not None for n in here):
            continue
        before = next((group for group in reversed(upper) if len(group) == 2 and group[0]['cx'] < x - space), None)
        if not before or not 3 * space < x - before[0]['cx'] < 10 * space or any(n['hollow'] for n in before):
            continue
        pitches = sorted((round(n['place']) for n in before), reverse=True)
        if pitches[0] - pitches[1] != 2:
            continue
        found = {p for p, _ in _ovals(bare, staff, x)} | {round(n['place']) for n in here}
        if found != set(pitches):
            continue
        stems = _opposing_eighths(bare, staff, x, pitches)
        if not stems:
            continue
        cx = sum(s['x'] for s in stems) / 2
        for pitch, stem in zip(pitches, stems):
            y = staff['rows'][2] - pitch * space / 2
            old = here and round(here[0]['place']) == pitch
            note = here[0] if old else _whole(staff, i, cx, y, pitch, 0)
            note.update(hollow=False, stems=[stem], tails={stem['direction']: 1})
            if not old:
                yield note


def recover(layers: dict, heads: list[dict], bars: dict, rests: list[dict] | None = None) -> list[dict]:
    """Check handwritten chords and paired staves before the reader assigns voices."""
    if layers.get('grey') is not None and any(s.get('repeat_edges') for s in layers['staves']):
        _repeat_unisons(layers['grey'], layers['staves'], heads, bars)
    if layers.get('ink') is not None and any(h.get('triplet') for h in heads):
        _triplet_dot(layers['ink'], heads, layers['staves'])
    if not layers.get('_handwritten_page') or layers.get('ink') is None:
        return []
    staves = layers['staves']
    if layers.get('bare') is not None:
        _half_upstems(layers['bare'], heads, staves)
    added = []
    for i, staff in enumerate(staves):
        if layers.get('strokes') and layers.get('bare') is not None and staff['space'] >= 8:
            row = [h for h in heads if h['staff'] == i]
            _closing_third(layers, row, bars.get(i, []), staff['space'])
            if sum(s['system'] == staff['system'] for s in staves) == 1:
                _opposed_quarters(layers, row, bars.get(i, []), staff['space'])
        if staff['number'] != 0 or i + 1 >= len(staves) or staves[i + 1]['system'] != staff['system']:
            continue
        if i + 2 < len(staves) and staves[i + 2]['system'] == staff['system']:
            continue
        space = staff['space']
        top, bottom = staff, staves[i + 1]
        if space < 8:
            continue
        if layers.get('strokes') and layers.get('bare') is not None:
            _opposed_quarters(layers, [h for h in heads if h['staff'] == i], bars.get(i, []), space, signed=True)
        if final := _closing_unisons(layers, heads, bars, i):
            added.append(final)
        edges = [[s['x0']] + [x for x in sorted(bars.get(j, ())) if s['x0'] + 2 * space < x < s['x1'] - space] + [s['x1']]
                 for j, s in ((i, top), (i + 1, bottom))]
        if len(edges[0]) != len(edges[1]):
            continue
        for (a, b), (c, d) in zip(pairwise(edges[0]), pairwise(edges[1])):
            if max(abs(a - c), abs(b - d)) > 1.5 * space:
                continue
            row = [h for h in heads if h['staff'] == i and a < h['cx'] < b]
            peer = [h for h in heads if h['staff'] == i + 1 and c < h['cx'] < d]
            _broken_upstems(row, layers.get('strokes', []), space)
            if layers.get('bare') is not None:
                _detached_upstem(layers['bare'], row, space)
            if not row or not peer or any(h.get('dot') for h in row + peer):
                continue
            upper, lower = _columns(row, space), _columns(peer, space)
            if any(any((h.get('tails') or {}).values()) for h in peer):
                if space >= 12 and layers.get('bare') is not None:
                    added.extend(_repeated_eighths(layers['bare'], staff, i, upper, lower))
                continue
            _shared_halves(upper, lower, space)
            if any(any((h.get('tails') or {}).values()) for h in row):
                continue
            if (a == top['x0'] and rests is not None and layers.get('bare') is not None
                    and layers.get('grey') is not None):
                added.extend(_delayed_entry(layers, i, upper, lower, rests))
            added.extend(_displaced_whole(layers['ink'], staff, row, peer))
            _lost_stem(layers['ink'], lower, space)
            _half_chords(upper, lower, space)
    return added


def _held_rim(grey: np.ndarray, x: float, y: float, space: float) -> float:
    """Measure the light center between the dark sides of a whole note."""
    if min(x, y, grey.shape[1] - x, grey.shape[0] - y) < space or space < 10:
        return 0.0

    def patch(a, b, c, d):
        return grey[round(y + c * space):round(y + d * space), round(x + a * space):round(x + b * space)]

    center = patch(-0.17, 0.17, -0.26, 0.26)
    sides = (patch(-0.63, -0.27, -0.24, 0.24), patch(0.27, 0.63, -0.24, 0.24))
    if center.mean() < 145 or any(side.mean() > 90 for side in sides):
        return 0.0
    for edge in (patch(-0.36, 0.36, -0.5, -0.3), patch(-0.36, 0.36, 0.3, 0.5)):
        if (edge < 135).mean() < 0.23:
            return 0.0
    return float((center > 140).sum()) / space ** 2


def _held_quarter(layers: dict, i: int, x: float, row: list[dict]) -> dict | None:
    """Check the filled oval at the foot of an isolated final upstem."""
    from .symbols import pitch_place

    staff = layers['staves'][i]
    space, rows = staff['space'], staff['rows']
    if not row or space < 10 or not 2 * space <= x - max(h['cx'] for h in row) <= 10 * space:
        return None
    stems = [s for s in layers.get('strokes', ()) if s['slim'] and abs(s['x'] - x) < 0.4 * space
             and rows[2] < s['y1'] < rows[-1] + space and 2.5 * space <= s['y1'] - s['y0'] <= 4.5 * space]
    if len(stems) != 1:
        return None
    stem = stems[0]
    left, right = round(x - 2 * space), round(x + space)
    top, bottom = round(stem['y1'] - 1.5 * space), round(stem['y1'] + space)
    if min(left, top) < 0 or bottom > layers['bare'].shape[0] or right > layers['bare'].shape[1]:
        return None
    # Remove the thin stem and any staff line that crosses the head.
    bare = layers['bare'][top:bottom, left:right].astype(np.uint8)
    size = 2 * round(0.23 * space) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    n, _, stats, centers = cv2.connectedComponentsWithStats(cv2.morphologyEx(bare, cv2.MORPH_OPEN, kernel))
    if n != 2:
        return None
    a, b, w, h, area = map(int, stats[1])
    cx, cy = map(float, centers[1] + (left, top))
    if (not 0.9 * space <= w <= 1.8 * space or not 0.7 * space <= h <= 1.3 * space
            or not 0.58 <= area / (w * h) <= 0.9 or abs(stem['x'] - (left + a + w)) > 0.28 * space
            or abs(stem['y1'] - cy) > 0.55 * space or not 0 < x - cx < 1.2 * space):
        return None
    place = pitch_place(staff, cy)
    if abs(round(place) - place) > 0.3:
        return None
    mark = dict(direction='up', x=stem['x'], end=stem['y0'], length=cy - stem['y0'], marks=[], beam_only=False)
    return dict(staff=i, staff_ref=staff, cx=cx, cy=cy, x0=left+a, x1=left+a+w-1, y0=top+b, y1=top+b+h-1,
                hollow=False, hole=0.0, place=round(place), stems=[mark], tails={'up': 0}, dot=False,
                ledgers=[], flag_ink=[], sign=None)


def _repeated_chords(staves, heads, i, pitch):
    """Get four-part whole chords with the same visible bass pitch."""
    found = set()
    for j, staff in enumerate(staves[:-1]):
        if j == i or staff['system'] != staves[j + 1]['system'] or staff['number'] != 0:
            continue
        for bass in heads:
            if bass['staff'] != j + 1 or round(bass['place']) != pitch or not bass['hollow'] or bass['stems']:
                continue
            chord = [[h for h in heads if h['staff'] == k and abs(h['cx'] - bass['cx']) < 1.2 * staff['space']]
                     for k in (j, j + 1)]
            if (any(len(pair) != 2 for pair in chord)
                    or any(not h['hollow'] or h['stems'] or h.get('sign') is not None or h.get('accidental')
                           for pair in chord for h in pair)):
                continue
            places = tuple(p for pair in chord for p in sorted((round(h['place']) for h in pair), reverse=True))
            if places[-1] == pitch:
                found.add(places)
    return found


def _open_rim(grey, x, y, space, upper):
    """Require a light center, side strokes, and the outer end of a broken oval."""
    if min(x, y, grey.shape[1] - x, grey.shape[0] - y) < space:
        return False

    def ink(a, b, c, d):
        patch = grey[round(y + c * space):round(y + d * space), round(x + a * space):round(x + b * space)]
        return (patch < 160).mean()

    edge = ink(-0.54, 0.54, -0.62, -0.2) if upper else ink(-0.54, 0.54, 0.2, 0.62)
    return (edge >= 0.38 and ink(-0.25, 0.25, -0.22, 0.22) < 0.38
            and min(ink(-0.75, -0.3, -0.4, 0.4), ink(0.3, 0.75, -0.4, 0.4)) >= 0.14)


def _held_halves(layers, heads, bars, holds, i, x):
    """Check four opposed stems and a repeated chord when the copy has gaps in three noteheads."""
    from .symbols import place_row

    staves = layers['staves']
    upper, lower = staves[i:i+2]
    space = upper['space']
    if (space < 10 or not bars[i] or not bars[i + 1] or not 2 * space < x - max(bars[i]) < 7 * space
            or not 0 < upper['x1'] - x < 8 * space or any(
                h['staff'] == i and h['cx'] > max(bars[i]) for h in heads)):
        return []
    last = [h for h in heads if h['staff'] == i + 1 and h['cx'] > max(bars[i + 1])]
    if len(last) != 1:
        return []
    bass = last[0]
    bx = bass['cx']
    if (not bass['hollow'] or len(bass['stems']) != 1 or bass['stems'][0]['direction'] != 'up'
            or bass.get('dot') or bass.get('sign') is not None or abs(bx - x) > 1.6 * space
            or not any(not h['dome'] and abs(h['x'] - bx) <= 1.2 * space
                       and 0 <= h['top'] - lower['rows'][-1] < 3 * space for h in holds)):
        return []
    matches = []
    for places in _repeated_chords(staves, heads, i, round(bass['place'])):
        ys = [place_row(staves[i + k // 2], p) for k, p in enumerate(places)]
        stems = []
        for k, (y, anchor) in enumerate(zip(ys, (x, x, bx, bx))):
            up = k % 2 == 0
            if k == 2:
                # The long upstem can touch both lower heads.
                stem = bass['stems'][0]
                if not space <= y - stem['end'] <= 3.8 * space:
                    break
                stems.append(dict(x=stem['x'], y0=stem['end']))
                continue
            # A small break can separate a stem from its head.
            possible = [s for s in layers['strokes'] if s['slim'] and abs(s['x'] - anchor) <= 1.35 * space
                        and abs((s['y1'] if up else s['y0']) - y) <= space
                        and space <= (y - s['y0'] if up else s['y1'] - y) <= 3.8 * space]
            if len(possible) != 1:
                break
            stems.append(possible[0])
        if len(stems) != 4 or any(not 0.8 * space <= a['x'] - b['x'] <= 1.9 * space
                                  for a, b in (stems[:2], stems[2:])):
            continue
        cx = (stems[0]['x'] + stems[1]['x']) / 2
        if abs(cx - x) <= space and all(_open_rim(layers['grey'], a, y, space, k % 2 == 0)
                                        for k, (a, y) in enumerate(zip((cx, cx, bx, bx), ys))):
            matches.append((cx, places, ys, stems))
    if len(matches) != 1:
        return []
    cx, places, ys, stems = matches[0]
    added = []
    for k, (p, y, s) in enumerate(zip(places, ys, stems)):
        j = i + k // 2
        if k == 3:
            h = bass
        else:
            h = _whole(staves[j], j, cx if k < 2 else bx, y, p, 0.0)
            h['from_fragment'] = True
            added.append(h)
        direction, end = ('up', s['y0']) if k % 2 == 0 else ('down', s['y1'])
        h['stems'] = [dict(direction=direction, x=s['x'], end=end, length=abs(y - end), marks=[], beam_only=False)]
        h['tails'] = {direction: 0}
    return added


def _held_unison(heads, i, left, right, x, space):
    """Group two whole notes in unison with a third note under the same fermata."""
    row = [n for n in heads if n['staff'] == i and left < n['cx'] < right]
    if len(row) != 3:
        return
    peer = [n for n in heads if n['staff'] == i + 1 and left < n['cx'] < right]
    if (len(peer) != 2 or any(abs(n['cx'] - x) > 0.65 * space for n in peer)
            or any(n['stems'] or not n['hollow'] or n.get('dot') or n.get('half_stemless')
                   or n.get('paired_attack') is not None for n in row + peer)):
        return
    first, middle, last = sorted(row, key=lambda n: n['cx'])
    if (round(last['place']) != round(middle['place']) or abs(round(first['place']) - round(middle['place'])) != 2
            or abs(middle['cx'] - x) > 0.6 * space or not 0.7 * space < middle['cx'] - first['cx'] < 1.5 * space
            or not 1.1 * space < last['cx'] - middle['cx'] < 1.9 * space):
        return
    for note in row:
        note['paired_attack'] = middle['cx']


def held_notes(layers: dict, heads: list[dict], bars: dict, holds: list[dict], rests: list[dict]) -> list[dict]:
    """Check the printed noteheads under a fermata in a gap in the music."""
    if not holds:
        return []
    grey, staves = layers['grey'], layers['staves']
    added = []
    for i, staff in enumerate(staves):
        space, rows = staff['space'], staff['rows']
        peers = {j for j, other in enumerate(staves) if i != j and other['system'] == staff['system']}
        for hold in holds:
            if not hold['dome'] or not -0.3 * space <= rows[0] - hold['bottom'] <= 3 * space:
                continue
            x = hold['x']
            if not peers:
                if 0 < staff['x1'] - x < 7 * space and not any(
                        r['staff'] == i and r['x'] > x - 2 * space for r in rests):
                    row = [h for h in heads + added if h['staff'] == i]
                    note = _held_quarter(layers, i, x, row)
                    if note:
                        added.append(note)
                continue
            if (peers == {i + 1} and layers.get('_handwritten_page') and layers.get('strokes')
                    and not any(r['staff'] in (i, i + 1) and r['x'] > x - 3 * space for r in rests)):
                added.extend(_held_halves(layers, heads + added, bars, holds, i, x))
            edges = sorted(bars.get(i, ()))
            limits = next(((a, b) for a, b in pairwise(edges) if a + 2 * space < x < b - 2 * space), None)
            if limits is None:
                continue
            left, right = limits
            if peers == {i + 1} and not any(r['staff'] in (i, i + 1) and left < r['x'] < right for r in rests):
                _held_unison(heads, i, left, right, x, space)
            if (any(h['staff'] == i and left < h['cx'] < right for h in heads + added)
                    or any(r['staff'] == i and left < r['x'] < right for r in rests)):
                continue
            chord = [h for h in heads if h['staff'] in peers and left < h['cx'] < right]
            if not chord or any(not h['hollow'] or h['stems'] or h.get('dot')
                                or abs(h['cx'] - x) > 0.65 * space for h in chord):
                continue
            # A ledger line touches the top of the low oval. Check the line beyond the rim.
            y = rows[-1] + 1.5 * space
            hole = _held_rim(grey, x, y, space)
            if hole:
                line = y - 0.5 * space
                strip = grey[round(line - 0.17 * space):round(line + 0.17 * space),
                             round(x - 0.9 * space):round(x + 0.9 * space)]
                if (strip < 175).mean(axis=1).max() > 0.85:
                    added.append(dict(_whole(staff, i, x, y, -7, hole), ledgers=[line]))
                continue
            # Two touching ovals can form a single component across adjacent staff lines.
            rings = [(4 - 2 * j, y, _held_rim(grey, x, y, space)) for j, y in enumerate(rows)]
            rings = [ring for ring in rings if ring[2]]
            if len(rings) == 2 and rings[0][0] - rings[1][0] == 2 and len(chord) >= 2:
                added.extend(_whole(staff, i, x, y, place, hole) for place, y, hole in rings)
    return added
