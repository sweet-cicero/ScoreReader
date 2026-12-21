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


def recover(layers: dict, heads: list[dict], bars: dict) -> None:
    """Restore a hollow head only if two adjacent half notes confirm its position."""
    staves = layers['staves']
    if len({s['system'] for s in staves}) != len(staves):
        return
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
