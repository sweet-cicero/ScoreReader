"""Read notes near ledger lines on staves with paired voices."""

from itertools import pairwise

import cv2
import numpy as np

from . import notenet


def _beat_gap(group: list[dict], space: float) -> tuple[dict, str] | None:
    """Check for a missing beat at one end of a four-beat measure."""
    voices = {'up': [], 'down': []}
    for h in group:
        if len(h['stems']) != 1 or any(h['tails'].values()) or h.get('triplet'):
            return None
        voices[h['stems'][0]['direction']].append(h)
    upper, lower = voices['up'], voices['down']
    # Two half notes above three quarters. The first lower stem can meet the upper stem at a second.
    if (len(upper) == 2 and len(lower) == 3 and all(h['hollow'] for h in upper)
            and not any(h['hollow'] for h in lower) and not any(h.get('dot') for h in group)
            and round(upper[0]['place']) == -5 and lower[0]['cx'] - upper[0]['cx'] >= 3 * space
            and abs(lower[1]['cx'] - upper[1]['cx']) < 2.6 * space):
        return upper[0], 'down'
    # A faded quarter on a ledger line can look hollow. Confirm its duration with the classifier.
    if (len(upper) == 1 and len(lower) == 3 and upper[0]['hollow'] and upper[0].get('dot')
            and lower[0]['hollow'] and not lower[1]['hollow'] and not any(h.get('dot') for h in lower)
            and abs(upper[0]['cx'] - lower[0]['cx']) < space and round(lower[-1]['place']) == -7
            and lower[-1]['cx'] - lower[1]['cx'] > 2 * space
            and (lower[-1].get('notenet') or {}).get('kind', [0])[0] >= 0.9):
        return lower[-1], 'up'
    return None


def _quarter(layers: dict, anchor: dict, direction: str) -> dict | None:
    """Require a separate stem and visible ink on both sides of the notehead."""
    i = anchor['staff']
    staff = layers['staves'][i]
    space = staff['space']
    ledgers = anchor.get('ledgers')
    if len(ledgers or []) != 1 or anchor.get('sign') is not None or anchor.get('accidental'):
        return None
    line = ledgers[0]
    if not np.isfinite(line) or abs(line - staff['rows'][-1] - space) >= 0.35 * space:
        return None
    if direction == 'down':
        y = round(line)
        stems = [s for s in layers['strokes'] if s['slim'] and abs(s['x'] - anchor['stems'][0]['x']) <= 0.55 * space
                 and abs(s['y0'] - y) <= 0.35 * space and 1.75 * space <= s['y1'] - y <= 3.5 * space]
    else:
        y = round(staff['rows'][-1] + 0.5 * space)
        stems = [s for s in layers['strokes'] if s['slim'] and 0.25 * space < s['x'] - anchor['cx'] < space
                 and 0.45 * space <= y - s['y1'] <= 1.25 * space and 1.8 * space <= y - s['y0'] <= 3.5 * space]
    if len(stems) != 1:
        return None
    stem = stems[0]
    x = round(stem['x'] + (0.54 if direction == 'down' else -0.54) * space)
    ink = layers['ink']
    if min(x, y, ink.shape[1] - x, ink.shape[0] - y) < space:
        return None
    # The lower note has an oblique head across the line. The upper note has a broken oval.
    a, b = round(0.15 * space), round(0.55 * space)
    if direction == 'down':
        left = ink[y + a:y + b, x - b:x]
        right = ink[y - round(0.4 * space):y - a, x + a:x + round(space)]
    else:
        left = ink[y - a:y + a, x - b:x - a]
        right = ink[y - a:y + a, x + a:x + b]
    if any(np.count_nonzero(mask) < 0.15 * mask.size for mask in (left, right)):
        return None
    end = stem['y1'] if direction == 'down' else stem['y0']
    mark = dict(direction=direction, x=stem['x'], end=end, length=abs(y - end), marks=[], beam_only=False)
    return dict(staff=i, staff_ref=staff, cx=x, cy=y, x0=x - b, x1=x + b, y0=round(y - 0.38 * space),
                y1=round(y + 0.38 * space), hollow=False, hole=0.0, place=-6 if direction == 'down' else -5,
                stems=[mark], tails={direction: 0}, dot=False, ledgers=[line] if direction == 'down' else [],
                flag_ink=[], sign=None, from_fragment=True)


def _align_lower_voice(ink: np.ndarray, staff: dict, group: list[dict]) -> None:
    """Use the written ledger line when it lies below the expected row."""
    space = staff['space']
    for h in group:
        if ('raw_cy' not in h or h['hollow'] or h['place'] not in (-7, -8)
                or h['stems'][0]['direction'] != 'down' or len(h.get('ledgers') or []) != 1):
            continue
        y = h['ledgers'][0]
        if not 1.15 * space < y - staff['rows'][-1] < 1.35 * space:
            continue
        # A second ledger line supports the lower pitch. A stem alone does not.
        x = h['cx']
        if min(x, y, ink.shape[1] - x, ink.shape[0] - y) < 1.5 * space:
            continue
        window = ink[round(y + 0.7 * space):round(y + 1.3 * space), round(x - space):round(x + space)]
        if (window != 0).sum(axis=1).max() > space:
            continue
        expected = y if h['place'] == -7 else y + 0.5 * space
        if abs(h['raw_cy'] - expected) < 0.15 * space:
            h.update(place=h['place'] + 1, cy=h['raw_cy'])


def restore_quarters(layers: dict, heads: list[dict], bars: dict, rests: list[dict], weights) -> None:
    """Recover a quarter only if the other staff confirms the attack."""
    if weights is None or not layers.get('strokes'):
        return
    staves = layers['staves']
    candidates = []
    for i, staff in enumerate(staves):
        peers = [j for j, s in enumerate(staves) if j != i and s['system'] == staff['system']]
        space = staff['space']
        if (len(peers) != 1 or not np.isfinite(space) or space < 10 or len(staff['rows']) != 5
                or not np.isfinite(staff['rows']).all()):
            continue
        own = sorted((h for h in heads if h['staff'] == i), key=lambda h: h['cx'])
        edges = bars.get(i, ())
        for a, b in zip(edges, edges[1:]):
            group = [h for h in own if a < h['cx'] < b]
            if len(group) not in (4, 5) or any(r['staff'] == i and a < r['x'] < b for r in rests):
                continue
            gap = _beat_gap(group, space)
            if gap is None:
                continue
            anchor, direction = gap
            chord = [h for h in heads if h['staff'] == peers[0] and abs(h['cx'] - anchor['cx']) < space]
            if ({s['direction'] for h in chord for s in h['stems']} != {'up', 'down'}
                    or any(h['hollow'] != (direction == 'down') or h.get('dot') or any(h['tails'].values())
                           for h in chord)):
                continue
            note = _quarter(layers, anchor, direction)
            if note is not None and a < note['cx'] < b:
                candidates.append((note, group))
    if not candidates:
        return
    # A one-pixel change in the center of a damaged notehead can change the classification.
    offsets = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]
    points = [dict(h, cx=h['cx'] + dx, cy=h['cy'] + dy) for h, _ in candidates for dx, dy in offsets]
    scores = notenet.predict(layers, points, weights)
    if scores is None:
        return
    for k, (h, group) in enumerate(candidates):
        rows = slice(k * len(offsets), (k + 1) * len(offsets))
        if np.median(scores['kind'][rows, 0]) >= 0.85 and np.min(scores['acc'][rows, 0]) >= 0.9:
            if layers.get('_handwritten_page') and h['place'] == -6:
                _align_lower_voice(layers['ink'], h['staff_ref'], group)
            heads.append(h)


def _ledger_row(ink: np.ndarray, x: int, y: float, space: float) -> int | None:
    """Locate the ledger line with ink on both sides of a stem."""
    a, b = round(0.85 * space), round(0.5 * space)
    top = round(y) - b
    region = ink[top : top + 2 * b, x - a : x + a]
    rows = np.flatnonzero((region != 0).mean(axis=1) > 0.95)
    if len(rows) < 2 or rows[-1] - rows[0] > 0.55 * space:
        return None
    return round(top + np.median(rows))


def _openings(ink: np.ndarray, x: int, y: int, space: float) -> list[tuple]:
    a = round(space)
    patch = ink[y - a : y + a, x - a : x + a]
    _, _, stats, centers = cv2.connectedComponentsWithStats((patch == 0).astype(np.uint8))
    return [
        (x - a + cx, y - a + cy, area)
        for (l, t, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
        if min(l, t) > 0 and l + w < 2 * a and t + h < 2 * a and area > 0.02 * space * space
    ]


def _printed_sharp(ink: np.ndarray, strokes: list[dict], x: int, y: int, space: float) -> bool:
    """Check for two short vertical strokes and a closed center before the head."""
    pair = sorted(
        (
            s
            for s in strokes
            if 1.1 * space < x - s['x'] < 2.4 * space
            and -0.35 * space < s['y1'] - y < 0.7 * space
            and 1.1 * space < s['y1'] - s['y0'] < 2.3 * space
        ),
        key=lambda s: s['x'],
    )
    if len(pair) != 2 or not 0.3 * space < pair[1]['x'] - pair[0]['x'] < 0.85 * space:
        return False
    center = round((pair[0]['x'] + pair[1]['x']) / 2)
    holes = _openings(ink, center, round(y - 0.65 * space), space)
    return any(
        abs(cx - center) < 0.2 * space and 0.35 * space < y - cy < 1.1 * space and area < 0.2 * space * space
        for cx, cy, area in holes
    )


def restore_sharp_half(layers: dict, heads: list[dict], bars: dict, rests: list[dict]) -> None:
    """Check for a sharp and a half note where a ledger line divides the opening."""
    if not layers.get('_handwritten_page') or not layers.get('strokes'):
        return
    ink, strokes = layers['ink'], layers['strokes']
    staves = layers['staves']
    for i, staff in enumerate(staves):
        # Require another half note on this ledger line with a printed sharp.
        own = [h for h in heads if h['staff'] == i]
        if not any(h['hollow'] and round(h['place']) == 6 and h.get('sign') == 1 for h in own):
            continue
        if len(staff['rows']) != 5:
            continue
        space = staff['space']
        top = staff['rows'][0]
        if not np.isfinite([space, top]).all() or space < 12 or top < 5 * space or top > ink.shape[0]:
            continue
        edges = bars.get(i, ())
        for left, right in pairwise(edges):
            group = [h for h in own if left < h['cx'] < right]
            if len(group) != 1 or any(r['staff'] == i and left < r['x'] < right for r in rests):
                continue
            last = group[0]
            if (
                not last['hollow']
                or last.get('hole', 0)
                or last.get('dot')
                or round(last['place']) != 8
                or len(last['stems']) != 1
                or last['stems'][0]['direction'] != 'down'
                or any(last['tails'].values())
                or last['cx'] < left + 0.55 * (right - left)
            ):
                continue
            if not np.isfinite([last['cx'], last['cy']]).all() or abs(last['cy'] - top + 2 * space) > 0.5 * space:
                continue
            x = round(last['cx'])
            if not 3.5 * space < x < ink.shape[1] - 3.5 * space:
                continue
            line = _ledger_row(ink, x, top - 2 * space, space)
            if (
                _ledger_row(ink, x, top - space, space) is None
                or line is None
                or _openings(ink, x, round(last['cy']), space)
            ):
                continue
            # A filled head must extend above the second line, to the right of the stem.
            tip = ink[round(line - 0.55 * space):round(line - 0.15 * space), x:x + round(0.5 * space)]
            if not tip.size or np.count_nonzero(tip) < 0.35 * tip.size:
                continue
            candidates = [
                s
                for s in strokes
                if left + 2 * space < s['x'] < left + 0.42 * (right - left)
                and 1.4 * space < top - s['y0'] < 2.6 * space
                and 1.4 * space < s['y1'] - top < 3.3 * space
                and s.get('slim')
            ]
            if len(candidates) != 1:
                continue
            stem = candidates[0]
            x = round(stem['x'])
            if not 3.5 * space < x < ink.shape[1] - 3.5 * space:
                continue
            # A dotted half on another staff confirms both the attack and the three-beat duration.
            if not any(
                h['staff'] != i
                and staves[h['staff']]['system'] == staff['system']
                and h['hollow']
                and h.get('dot')
                and h['stems']
                and abs(h['cx'] - x) < space
                for h in heads
            ):
                continue
            y = _ledger_row(ink, x, top - space, space)
            if y is None or not _printed_sharp(ink, strokes, x, y, space):
                continue
            holes = sorted(_openings(ink, x, y, space), key=lambda h: h[1])
            if (
                len(holes) != 2
                or not holes[0][1] < y < holes[1][1]
                or any(
                    abs(cx - x) > 0.3 * space
                    or abs(cy - y) > 0.55 * space
                    or not 0.05 * space**2 < area < 0.30 * space**2
                    for cx, cy, area in holes
                )
            ):
                continue
            # An augmentation dot would make this note last three beats.
            if ink[
                round(y - 0.85 * space) : round(y - 0.26 * space), round(x + 0.85 * space) : round(x + 2.0 * space)
            ].any():
                continue
            mark = {
                'x': x,
                'end': stem['y1'],
                'direction': 'down',
                'length': stem['y1'] - y,
                'marks': [],
                'beam_only': False,
            }
            heads.append(
                {
                    'staff': i,
                    'staff_ref': staff,
                    'cx': x,
                    'cy': y,
                    'x0': round(x - 0.65 * space),
                    'x1': round(x + 0.65 * space),
                    'y0': round(y - 0.7 * space),
                    'y1': round(y + 0.55 * space),
                    'place': 6,
                    'hollow': True,
                    'hole': float(sum(h[2] for h in holes) / (1.625 * space**2)),
                    'stems': [mark],
                    'tails': {'down': 0},
                    'dot': False,
                    'ledgers': [y],
                    'flag_ink': [],
                    'sign': 1,
                    'from_fragment': True,
                }
            )
            last.update(hollow=False, tails={'down': 0})
