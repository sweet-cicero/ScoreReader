"""Read secondary beams and paired flags in engraved vocal parts."""

import itertools

import cv2
import numpy as np


def _ovals(ink: np.ndarray, staff: dict, x: float) -> list[tuple[int, int]]:
    """Find filled ovals at printed line and space positions."""
    space, middle = staff['space'], staff['rows'][2]
    a, b, reach = round(0.58 * space), round(0.48 * space), round(0.34 * space)
    x = round(x)
    if min(x, ink.shape[1] - x) < a + reach + 1 or min(middle, ink.shape[0] - middle) < 5 * space:
        return []
    model = np.zeros((2 * b + 1, 2 * a + 1), np.uint8)
    cv2.ellipse(model, (a, b), (round(0.56 * space), round(0.365 * space)), -29, 0, 360, 1, -1)
    scores = []
    for place in range(-8, 9):
        y = round(middle - place * space / 2)
        region = ink[y - b : y + b + 1, x - a - reach : x + a + reach + 1]
        result = cv2.matchTemplate(region.astype(np.uint8), model, cv2.TM_CCORR_NORMED)[0]
        k = int(result.argmax())
        if result[k] >= 0.76 and np.count_nonzero(region[:, k : k + 2 * a + 1][model > 0]) >= 0.9 * model.sum():
            scores.append((float(result[k]), place, x + k - reach))
    # Overlapping windows on two touching noteheads can also give a peak between the notes.
    found = []
    for _, place, cx in sorted(scores, reverse=True):
        if not any(abs(place - p) <= 1 for p, _ in found):
            found.append((place, cx))
    return sorted(found)


def _flag(ink: np.ndarray, x: float, y: float, space: float, up: bool, flags: int) -> dict | None:
    """Count the strokes to the right of an uninterrupted stem."""
    x += (0.55 if up else -0.55) * space
    top, bottom = (y - 4 * space, y - 0.45 * space) if up else (y + 0.45 * space, y + 4 * space)
    top, bottom = round(top), round(bottom)
    if top < 0 or bottom > ink.shape[0] or min(x, ink.shape[1] - x) < space:
        return None
    left = round(x - 0.35 * space)
    x = left + int(ink[top:bottom, left : round(x + 0.35 * space) + 1].sum(axis=0).argmax())
    strip = ink[top:bottom, x - 1 : x + 2].any(axis=1)
    breaks = np.flatnonzero(~(strip if up else strip[::-1]))
    if not len(breaks):
        return None
    end = int(top + breaks[-1] if up else bottom - 1 - breaks[-1])
    if abs(end - y) < 1.9 * space:
        return None
    col = round(x + 0.3 * space)
    edge = ink[end : end + round(2 * space), col] if up else ink[end - round(2 * space) : end + 1, col][::-1]
    runs = np.flatnonzero(np.diff(np.r_[0, edge != 0, 0])).reshape(-1, 2)
    if flags == 2:
        if not any(
            0.2 * space < a < 0.70 * space
            and b - a >= 0.35 * space
            and 1.05 * space < c < 1.8 * space
            and c - a >= 0.7 * space
            and d - c >= 0.3 * space
            for (a, b), (c, d) in itertools.pairwise(runs)
        ):
            return None
    elif not any(0.3 * space < a < space and b - a > 0.45 * space for a, b in runs):
        return None
    return {
        'x': x,
        'end': end,
        'direction': 'up' if up else 'down',
        'length': abs(y - end),
        'marks': [],
        'beam_only': False,
    }


def _heads(
    ink: np.ndarray,
    staff: dict,
    column: list[dict],
    staff_id: int,
    flags: int,
    dot: bool = False,
    offset: bool = False,
) -> list[dict]:
    """Require two stems, matching flags, and a printed oval for each note."""
    space, middle = staff['space'], staff['rows'][2]
    x = min(h['cx'] for h in column)
    # Opposing flags can leave the upstem nearly two spaces to the left of the lower voice.
    if offset and max(h['cx'] for h in column) - x < space:
        x -= 1.9 * space
    upper = _ovals(ink, staff, x)
    if offset:
        lower = _ovals(ink, staff, x + 1.9 * space)
        if len(lower) != 1 or len(upper) != 2 or lower[0][0] <= upper[-1][0]:
            return []
    else:
        if len(upper) not in (2, 3):
            return []
        lower, upper = upper[:1], upper[1:]
    result = []
    remaining = list(column)
    for up, group in [(True, upper), (False, lower)]:
        pitch, cx = group[-1] if up else group[0]
        stem = _flag(ink, cx, middle - pitch * space / 2, space, up, flags)
        if not stem:
            return []
        # Check the stem between the top two heads before assigning the middle head.
        if up and len(upper) == 2:
            y1, y2 = [round(middle - p * space / 2) for p, _ in reversed(upper)]
            sx = stem['x']
            if not ink[y1:y2, sx - 2 : sx + 3].any(axis=1).all():
                return []
        if not up and not offset and len(upper) == 2:
            y1 = round(middle - upper[0][0] * space / 2)
            y2 = round(middle - pitch * space / 2)
            sx = stem['x']
            if ink[y1:y2, sx - 2 : sx + 3].any(axis=1).mean() > 0.8:
                return []
        for place, cx in group:
            y = round(middle - place * space / 2)
            if dot:
                dx, dy = round(cx + 0.8 * space), round(y - (0 if place % 2 else 0.4 * space))
                a = round(0.17 * space)
                if np.count_nonzero(ink[dy - a : dy + a + 1, dx - a : dx + a + 1]) < 0.31 * (2 * a + 1) ** 2:
                    return []
            matches = [h for h in remaining if round(h['place']) == place and abs(h['cx'] - cx) < 0.75 * space]
            if matches:
                h = dict(matches[0], _source=matches[0])
                remaining = [n for n in remaining if n is not matches[0]]
            else:
                h = {
                    'staff': staff_id,
                    'staff_ref': staff,
                    'cx': cx,
                    'cy': y,
                    'x0': round(cx - 0.55 * space),
                    'x1': round(cx + 0.55 * space),
                    'y0': round(y - 0.4 * space),
                    'y1': round(y + 0.4 * space),
                    'place': place,
                    'flag_ink': [],
                    'sign': None,
                    'hole': 0.0,
                    'ledgers': [],
                    'from_fragment': True,
                }
            h.update(hollow=False, stems=[stem], tails={stem['direction']: flags}, dot=dot)
            if offset:
                h['paired_attack'] = x
            result.append(h)
    return [] if remaining else result


def _prefix(columns: list[list[dict]], space: float) -> list[dict]:
    """Read a short beam on a shared stem. Check that each voice fills two beats."""
    row = []
    for col in columns:
        group = [dict(h, _source=h) for h in col]
        upper = [h for h in group if h['stems'][0]['direction'] == 'up']
        if len(upper) >= 2 and not any(h['hollow'] or h.get('dot') for h in upper):
            marks = upper[0]['stems'][0].get('marks', [])
            left = sorted(
                m['row']
                for m in marks
                if not m.get('right') and m.get('far', 0) >= 0.95 and 'row' in m and 0.18 <= m.get('thick', 0) <= 0.45
            )
            if len(left) == 2 and 0.36 * space < left[1] - left[0] < 0.7 * space:
                for h in upper:
                    h['tails'] = {'up': 2}
                # Two touching beams at the previous stem give a single thick stroke.
                if row:
                    prev = [h for h in row[-1] if h['stems'][0]['direction'] == 'up']
                    if len(prev) >= 2 and any(
                        m.get('right') and m.get('far', 0) >= 1.2 and 0.55 <= m.get('thick', 0) <= 0.85
                        for m in prev[0]['stems'][0].get('marks', [])
                    ):
                        for h in prev:
                            h['tails'] = {'up': 2}
        row.append(group)
    for side in ('up', 'down'):
        total = 0
        for group in row:
            lengths = {
                (2 if h['hollow'] else 1) * (1.5 if h.get('dot') else 1) / 2 ** h['tails'].get(side, 0)
                for h in group
                if h['stems'][0]['direction'] == side
            }
            if len(lengths) > 1:
                return []
            total += sum(lengths)
        if total != 2:
            return []
    return [h for group in row for h in group]


def _measure(layers: dict, row: list[dict], i: int, rest: dict) -> list[dict]:
    """Check for paired dotted eighths, sixteenths and eighths before an eighth rest."""
    staff = layers['staves'][i]
    space = staff['space']
    if len(row) < 5 or any(len(h['stems']) != 1 or h.get('triplet') for h in row):
        return []
    cols = []
    for h in row:
        if not cols or h['cx'] - cols[-1][0]['cx'] > 0.75 * space:
            cols.append([])
        cols[-1].append(h)
    if len(cols) < 5 or not 1.8 * space < rest['x'] - row[-1]['cx'] < 5.5 * space:
        return []
    if not any(h['tails'].get('down') == 2 for h in cols[-2]) or not any(
        h['tails'].get('down') == 1 for h in cols[-1]
    ):
        return []
    ink = layers['ink']
    final = _heads(ink, staff, cols[-1], i, 1)
    short = _heads(ink, staff, cols[-2], i, 2)
    if not final or not short:
        return []
    split = cols[-3][0]['cx'] - cols[-4][0]['cx'] < 2.15 * space
    start = -4 if split else -3
    prefix = _prefix(cols[:start], space)
    if not prefix:
        return []
    dotted = _heads(ink, staff, cols[-3], i, 1, dot=True) if not split else []
    if not dotted:
        dotted = _heads(ink, staff, [h for col in cols[start:-2] for h in col], i, 1, dot=True, offset=True)
    return prefix + dotted + short + final if dotted else []


def _interrupted_beam(ink, row, staff):
    """Check a beam that follows a staff line before it slopes down to a sharp."""
    space = staff['space']
    for a, b, left, right in zip(row, row[1:], row[2:], row[3:]):
        if (right.get('sign') != 1 or left.get('sign') is not None
                or round(left['place']) - round(right['place']) != 1
                or left.get('tails') != {'up': 0}
                or any(h.get('tails') != {'up': 1} for h in (a, b, right))
                or any(h.get('hollow') or len(h.get('stems', ())) != 1 for h in (a, b, left, right))):
            continue
        first, last = left['stems'][0], right['stems'][0]
        if 'end' not in first or 'end' not in last or 'length' not in first:
            continue
        x, y = first['x'], first['end']
        if (not 2.2 * space < last['x'] - x < 5.5 * space or not 0.28 * space < last['end'] - y < space
                or not 1.5 * space < first['length'] < 2.5 * space
                or min(abs(y - line) for line in staff['rows']) > 0.18 * space):
            continue
        strip = ink[round(y - 0.1 * space):round(last['end'] + 0.12 * space),
                    round(last['x'] - 1.6 * space):round(last['x'] - 0.2 * space)]
        if strip.size and strip.any(axis=0).mean() >= 0.62:
            left['tails']['up'] = 1


def _unbarred(layers, heads, bars, rests):
    from .rests import before_accidentals

    if 'bare' not in layers:
        return
    ensemble = {s.get('system') for s in layers['staves'] if s.get('number', 0)}
    for i, staff in enumerate(layers['staves']):
        if (staff.get('system') in ensemble or bars.get(i)
                or not np.isfinite(staff['space']) or staff['space'] < 10):
            continue
        row = sorted((h for h in heads if h['staff'] == i), key=lambda h: h['cx'])
        before_accidentals(layers, staff, i, row, rests)
        _interrupted_beam(layers['bare'], row, staff)


def restore(layers: dict, heads: list[dict], bars: dict, rests: list[dict], beats) -> None:
    """Correct both voices only when the printed rhythm fills the measure."""
    _unbarred(layers, heads, bars, rests)
    if beats != 4 or layers.get('_handwritten_page') or not rests:
        return
    for i, staff in enumerate(layers['staves']):
        if (
            not np.isfinite(staff['space'])
            or staff['space'] < 12
            or len(staff['rows']) != 5
            or not np.isfinite(staff['rows']).all()
        ):
            continue
        own = sorted([h for h in heads if h['staff'] == i], key=lambda h: h['cx'])
        edges = [0, *bars.get(i, ()), layers['ink'].shape[1]]
        for a, b in itertools.pairwise(edges):
            pauses = [r for r in rests if r['staff'] == i and a < r['x'] < b]
            if len(pauses) != 1 or pauses[0]['length'] != 0.5:
                continue
            row = [h for h in own if a < h['cx'] < b]
            result = _measure(layers, row, i, pauses[0])
            # Keep the original head objects because other marks can refer to them.
            for h in result:
                original = h.pop('_source', None)
                if original is None:
                    heads.append(h)
                else:
                    original.update(h)
