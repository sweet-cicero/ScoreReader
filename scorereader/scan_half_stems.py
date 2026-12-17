"""Distinguish a half-note stem from a barline on a single-staff chant page."""
from __future__ import annotations

import cv2
import numpy as np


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


def recover(layers: dict, heads: list[dict], bars: dict) -> None:
    """Restore a hollow head only if two adjacent half notes confirm its position."""
    staves = layers['staves']
    if len({s['system'] for s in staves}) != len(staves):
        return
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
