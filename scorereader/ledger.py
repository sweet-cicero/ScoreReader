"""Read quarter notes that touch the first ledger line below a paired staff."""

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
