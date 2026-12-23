"""Distinguish a half-note stem from a barline on a scanned staff."""
from __future__ import annotations

import cv2
import numpy as np


def _line_stem(bare, staff, edge, sign):
    # Sample a note at the edge of the staff at 20 pixels per space. Turn a down stem upright.
    scale = sign * staff['space'] / 20
    line = staff['rows'][4 if sign > 0 else 0]
    transform = np.float64([[scale, 0, edge - 38 * scale], [0, scale, line - 96 * scale]])
    patch = cv2.warpAffine(bare, transform, (56, 116), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    # A stem three and a half spaces long reaches the opposite line from the first space.
    # From the outer line, it ends half a space earlier.
    stem = patch[:, 35:42].any(axis=1)
    if stem[31:84].sum() < 50:
        return False
    y = 86 if stem[19:24].any() else 96
    # A second head can touch the rim. A continuous stroke goes through both heads.
    if stem[:y - 73].any() or stem[y + 6:y + 12].all():
        return False
    # The two sides of the slanted rim must enclose a clear center.
    return (not patch[y - 1:y + 2, 25:30].any()
            and patch[y - 10:y - 3, 21:33].sum() >= 15 and patch[y + 4:y + 11, 20:32].sum() >= 15
            and patch[y - 3:y + 4, 15:22].sum() >= 10 and patch[y - 3:y + 4, 33:40].sum() >= 10)


def remove_line_stems(layers: dict, bars: dict[int, list[float]]) -> None:
    """Check the outer line and the adjacent space for a half note on one staff."""
    bare = layers.get('bare')
    if bare is None:
        return
    staves = layers['staves']
    for i, staff in enumerate(staves):
        space = staff['space']
        others = [j for j, other in enumerate(staves) if i != j and staff['system'] == other['system']]
        if not others or space < 10:
            continue
        for x in list(bars[i]):
            if (not staff['x0'] + 4 * space < x < staff['x1'] - 2 * space
                    or any(abs(x - y) < space for j in others for y in bars[j])):
                continue
            if any(_line_stem(bare, staff, x, sign) for sign in (1, -1)):
                bars[i].remove(x)


def _hole(ink, edge, rows, gap, sign):
    # Rotate the sample for a down stem. A stem stops at the head before the fifth line.
    x, y = round(edge - sign * 0.55 * gap), round((rows[3] + rows[4]) / 2)
    if min(x, ink.shape[1] - x) < gap or min(rows) < gap or max(rows) + gap >= ink.shape[0]:
        return
    tip = round(rows[0] + sign * 0.2 * gap)
    base = round(rows[4] - sign * 0.15 * gap)
    stroke = ink[tip:base:sign, round(edge - gap * 0.1):round(edge + gap * 0.1) + 1]
    if (len(stroke) < 3 * gap or np.max(np.count_nonzero(stroke, axis=0)) < 3 * gap
            or np.any(stroke[-round(0.12 * gap):, stroke.shape[1] // 2])):
        return
    # A photocopy can have small breaks in the rim of the hollow head.
    a, b = round(gap), round(0.67 * gap)
    patch = (ink[y - b:y + b + 1, x - a:x + a + 1] != 0).astype(np.uint8)
    k = max(1, round(gap / 16)) * 2 + 1
    closed = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - closed)
    label = labels[b, a]
    if not label:
        return
    left, top, width, height, area = stats[label]
    if (0 < left and left + width < patch.shape[1] and 0 < top and top + height < patch.shape[0]
            and 0.45 * gap <= width <= 1.1 * gap and 0.3 * gap <= height <= 0.85 * gap
            and 0.1 * gap ** 2 <= area <= 0.55 * gap ** 2):
        return x, y, float(area / (gap ** 2))


def _outer_half(ink, staff, head, edge):
    """Check for a gap between a half-note stem and the opposite staff line."""
    stems = head['stems']
    gap = staff['space']
    if (not head['hollow'] or len(stems) != 1 or gap < 10 or head.get('hole', 0) < 0.09
            or not staff['x0'] + 4 * gap < edge < staff['x1'] - 2 * gap):
        return False
    stem = stems[0]
    sign = 1 if stem['direction'] == 'up' else -1
    outer, opposite = (staff['rows'][4], staff['rows'][0]) if sign > 0 else (staff['rows'][0], staff['rows'][4])
    if (abs(head['cy'] - outer) > 0.2 * gap or abs(stem['x'] - edge) > 0.12 * gap
            or not 0.37 * gap < sign * (edge - head['cx']) < 0.8 * gap
            or not 0.37 * gap < sign * (stem['end'] - opposite) < 0.72 * gap):
        return False
    ys = np.rint(opposite + sign * gap * np.linspace(0.2, 0.8, 13)).astype(int)
    a, b = round(edge - 0.15 * gap), round(edge + 0.15 * gap)
    if ys.min() < 0 or ys.max() >= ink.shape[0] or a < 0 or b >= ink.shape[1]:
        return False
    stroke = ink[ys, a:b + 1].any(axis=1)
    return not stroke[:4].any() and stroke[-3:].all()


def _held_halves(layers, heads, bars, holds):
    """Check the right stem of a wide half note in a handwritten melody."""
    from .scan_chords import _openings

    for note in heads[:]:
        if (not note['hollow'] or len(note['stems']) != 1 or any(note['tails'].values())
                or note.get('sign') is not None or note.get('dot') or note.get('accidental')):
            continue
        i, x, y = note['staff'], note['cx'], note['cy']
        staff = layers['staves'][i]
        gap = staff['space']
        if (not np.isfinite(gap) or gap < 10 or not 2 * gap < note['x1'] - note['x0'] < 3.5 * gap
                or not any(m['dome'] and abs(m['x'] - x) < gap
                           and 0 < staff['rows'][0] - m['bottom'] < 4 * gap for m in holds)):
            continue
        # The two preceding notes must have up stems.
        row = [h for h in heads if h['staff'] == i]
        prior = sorted((h for h in row if h['cx'] < x - gap), key=lambda h: h['cx'])[-2:]
        if len(prior) != 2 or any([s['direction'] for s in h['stems']] != ['up'] for h in prior):
            continue
        strokes = [s for s in layers['strokes'] if s['slim'] and gap < s['x'] - x < 1.85 * gap
                   and 2.2 * gap < y - s['y0'] < 3.8 * gap and abs(s['y1'] - y) < 0.5 * gap
                   and all(abs(edge - s['x']) > 0.5 * gap for edge in bars.get(i, ()))]
        if len(strokes) != 1:
            continue
        right = strokes[0]
        # A staff line can split the opening into two parts.
        holes = [(cx, cy) for cx, cy, w, h, fill in _openings(layers['ink'], note, gap)
                 if abs(cx - x) < 0.45 * gap and abs(cy - y) < 0.4 * gap
                 and 1.2 < w < 2.5 and 0.15 < h < 0.85 and fill > 0.55]
        if not holes:
            continue
        stem = note['stems'][0]
        near = [h for h in row if h is not note and abs(h['cx'] - x) < 1.8 * gap and h['stems']]
        if stem['direction'] == 'down':
            # A short pencil stroke on the left can touch the lyrics.
            if (near or not stem.get('words') or stem['end'] - y > 1.2 * gap
                    or x - stem['x'] < gap or len({cy < y for _, cy in holes}) != 2):
                continue
            up = dict(direction='up', x=right['x'], end=right['y0'], length=y - right['y0'],
                      marks=[], beam_only=False)
            note.update(stems=[up], tails={'up': 0})
        elif len(near) == 1 and abs(stem['x'] - right['x']) < 0.15 * gap:
            # A second detection inside the same opening can point down to a drone cue.
            other = near[0]
            if (not other.get('from_handdet') or not other['hollow'] or len(other['stems']) != 1
                    or other.get('sign') is not None or other.get('accidental') or other.get('dot')
                    or any(other['tails'].values()) or abs(other['cy'] - y) > 0.2 * gap
                    or len(holes) != 1 or not x < holes[0][0] < other['cx'] < holes[0][0] + 0.6 * gap):
                continue
            down = other['stems'][0]
            if (down['direction'] == 'down' and down['x'] > other['cx']
                    and any(h['hollow'] and not h['stems'] and abs(h['cx'] - down['x']) < 0.3 * gap
                            and 1.5 * gap < h['cy'] - y < 2.5 * gap
                            and abs(h['cy'] - down['end']) < 0.75 * gap for h in row)):
                # Use the center of the opening to align the melody with the cue.
                note['cx'] = holes[0][0]
                heads.remove(other)


def _crossed_halves(layers, heads):
    """Match two open heads to their outer stems across a black staff line."""
    remove = set()
    for high in heads:
        if (not high.get('hollow') or high.get('sign') is None or high.get('hole', 0) <= 0
                or len(high['stems']) != 1 or high['stems'][0]['direction'] != 'down'):
            continue
        i, x, y = high['staff'], high['cx'], high['cy']
        space = layers['staves'][i]['space']
        nearby = [h for h in heads if h is not high and h['staff'] == i and abs(h['cx'] - x) < space]
        if len(nearby) != 2 or any(
                not h.get('hollow') or h.get('sign') is not None or h.get('tails') != {'up': 0}
                or len(h['stems']) != 1 for h in nearby):
            continue
        middle, low = sorted(nearby, key=lambda h: h['cy'])
        if (not low.get('from_handdet') or low.get('hole', 0) <= 0 or middle.get('hole') != 0
                or not 0.35 * space < middle['cy'] - y < 0.65 * space
                or not 0.8 * space < low['cy'] - y < 1.2 * space
                or abs(low['cx'] - x) > 0.4 * space
                or not any(abs(middle['cy'] - r) < 0.18 * space for r in layers['staves'][i]['rows'])):
            continue
        down, up, shared = (h['stems'][0] for h in (high, low, middle))
        if (abs(up['x'] - shared['x']) > 0.2 * space or abs(up['end'] - shared['end']) > 0.25 * space
                or not 0.35 * space < low['cx'] - down['x'] < space
                or not 0.35 * space < up['x'] - x < 1.1 * space
                or down['end'] - low['cy'] < space or y - up['end'] < 1.5 * space):
            continue
        for note, stem in ((high, up), (low, down)):
            stem.update(length=abs(note['cy'] - stem['end']), marks=[], beam_only=False)
            note.update(stems=[stem], tails={stem['direction']: 0})
        remove.add(id(middle))
    if remove:
        heads[:] = [h for h in heads if id(h) not in remove]


def _ledger_halves(layers, heads):
    """Distinguish a low half note from the ledger line above it and the lyric below it."""
    remove = set()
    for head in heads:
        if (not head.get('hollow') or head.get('sign') is None or head.get('place', 0) > -6.5
                or head.get('tails') != {'down': 0} or len(head['stems']) != 1):
            continue
        i, x, y = head['staff'], head['cx'], head['cy']
        space = layers['staves'][i]['space']
        down = head['stems'][0]
        if not down.get('words') or not 0 <= down['end'] - y < space:
            continue
        # Check the long stroke on the right side of the open head.
        strokes = [s for s in layers.get('strokes', ()) if x - 1.4 * space < s['x'] < x + 1.4 * space
                   and s['y0'] < y + .6 * space and s['y1'] > y - .6 * space
                   and s['y1'] - s['y0'] > 1.8 * space]
        if len(strokes) != 1:
            continue
        stroke, = strokes
        if (not .45 * space < stroke['x'] - x < 1.35 * space
                or not 2.2 * space < y - stroke['y0'] < 4.3 * space or abs(stroke['y1'] - y) > .75 * space):
            continue
        others = [n for n in heads if n['staff'] == i and n is not head and abs(n['cx'] - x) < space]
        if others:
            # A second head can come from the junction of the stem and the ledger line.
            if len(others) != 1:
                continue
            other, = others
            if (other.get('hollow') or other.get('sign') is not None or other.get('tails') != {'up': 0}
                    or abs(other['place'] + 6) > .2 or not .3 * space < y - other['cy'] < .8 * space
                    or not any(abs(a - other['cy']) < .2 * space for a in head.get('ledgers', ()))
                    or not any(abs(s['x'] - stroke['x']) < .25 * space
                               and abs(s['end'] - stroke['y0']) < .25 * space for s in other['stems'])):
                continue
            remove.add(id(other))
        stem = dict(direction='up', x=stroke['x'], end=stroke['y0'], length=y - stroke['y0'],
                    marks=[], beam_only=False)
        head.update(stems=[stem], tails={'up': 0})
    if remove:
        heads[:] = [h for h in heads if id(h) not in remove]


def recover(layers: dict, heads: list[dict], bars: dict, holds=()) -> None:
    """Check handwritten stems and restore half notes between adjacent half notes."""
    staves = layers['staves']
    if len({s['system'] for s in staves}) != len(staves):
        return
    if layers.get('_handwritten_page'):
        _ledger_halves(layers, heads)
        _crossed_halves(layers, heads)
        if holds:
            _held_halves(layers, heads, bars, holds)
    for head in heads:
        i = head['staff']
        for edge in list(bars.get(i, ())):
            if abs(edge - head['cx']) < staves[i]['space'] and _outer_half(layers['ink'], staves[i], head, edge):
                bars[i].remove(edge)
    interior = [i for i in range(len(staves)) if len(bars.get(i, ())) > 2]
    if len(interior) != 1:
        return
    i = interior[0]
    staff = staves[i]
    gap, rows = staff['space'], staff['rows']
    if (len(bars[i]) != 3 or staff.get('double_barlines') or staff.get('dashed_barlines')
            or not np.isfinite(gap) or gap < 10 or len(rows) != 5 or not np.isfinite(rows).all()):
        return
    edge = bars[i][1]
    own = sorted((h for h in heads if h['staff'] == i), key=lambda h: h['cx'])
    left = [h for h in own if h['cx'] < edge]
    if not left or len(left) == len(own):
        return
    pair = (left[-1], own[len(left)])
    if any(not h['hollow'] or h.get('dot') or len(h['stems']) != 1 for h in pair):
        return
    direction = pair[0]['stems'][0]['direction']
    if pair[1]['stems'][0]['direction'] != direction:
        return
    sign = 1 if direction == 'up' else -1
    mid = (pair[0]['cx'] + pair[1]['cx']) / 2
    if pair[1]['cx'] - mid < 2 * gap or abs(mid - (edge - sign * 0.55 * gap)) > 0.45 * gap:
        return
    rows = rows[::sign]
    hole = _hole(layers['ink'], edge, rows, gap, sign)
    if hole is None:
        return
    x, y, area = hole
    stem = dict(direction=direction, x=edge, end=rows[0], length=abs(rows[0] - y), marks=[], beam_only=False)
    heads.append(dict(staff=i, staff_ref=staff, cx=x, cy=y, x0=round(x - 0.6 * gap), x1=round(x + 0.6 * gap),
                      y0=round(y - 0.5 * gap), y1=round(y + 0.5 * gap), hollow=True, hole=area, place=-3 * sign,
                      stems=[stem], tails={direction: 0}, dot=False, ledgers=[], flag_ink=[], sign=None,
                      from_fragment=True))
    del bars[i][1]
