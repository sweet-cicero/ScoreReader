"""Read whole notes on the smaller piano staves below a choir."""
from __future__ import annotations

from collections import defaultdict
from statistics import median

import cv2
import numpy as np


def reduced_pairs(staves: list[dict], clefs: list[str]) -> list[tuple[int, int]]:
    groups = defaultdict(list)
    for i, staff in enumerate(staves):
        groups[staff['system']].append(i)
    pairs = []
    for group in groups.values():
        if len(group) < 5:
            continue
        upper, lower = group[-2:]
        scale = median(staves[i]['space'] for i in group[:-2])
        a, b = staves[upper]['space'], staves[lower]['space']
        if (max(a, b) < 0.92 * scale and abs(a - b) < 0.06 * scale
                and clefs[upper] == 'G' and clefs[lower] == 'F'):
            pairs.append((upper, lower))
    return pairs


def _rings(ink: np.ndarray, staff: dict):
    space = staff['space']
    pad = round(space)
    half = round(0.55 * space)
    left = max(0, int(staff['x0']))
    right = int(staff['x1'])
    y, x = np.mgrid[-half:half+1, -pad:pad+1] / space
    # A whole note has thick sides and a narrow, tilted opening.
    oval = (x / 0.69)**2 + (y / 0.45)**2 <= 1
    hole = ((x - 0.22 * y) / 0.25)**2 + (y / 0.36)**2 < 1
    for place in range(-8, 9):
        cy = round(staff['rows'][2] - place * space / 2)
        # A staff line crosses a note on a line. Only the inner edge of the first outside space has a line.
        lines = np.abs(y) <= 0.08
        if place % 2:
            lines = np.abs(np.abs(y) - 0.5) <= 0.08
            if abs(place) == 5:
                lines &= place * y > 0
            elif abs(place) > 5:
                lines[:] = False
        model = ((oval & ~hole) | lines).astype(np.uint8)
        image = ink[max(0, cy - half - 2):cy + half + 3, left:right]
        if image.shape[0] < model.shape[0] or image.shape[1] < model.shape[1]:
            continue
        scores = cv2.matchTemplate(image, model, cv2.TM_CCOEFF_NORMED).max(axis=0)
        peaks = cv2.dilate(scores[None], np.ones((1, pad), np.uint8))[0]
        for i in np.flatnonzero((scores >= 0.725) & (peaks == scores)):
            yield int(i) + left + pad, place, float(scores[i])


def whole_notes(layers: dict, heads: list[dict], pairs: list[tuple[int, int]]) -> list[dict]:
    """Recover whole notes when staff lines or ties divide the openings in a chord."""
    staves = layers['staves']
    added = []
    for pair in pairs:
        candidates = [(i, x, p, score) for i in pair for x, p, score in _rings(layers['ink'], staves[i])]
        for i, x, place, score in candidates:
            staff = staves[i]
            space = staff['space']
            # Require a second whole note in the same column. A single rest can resemble a ring.
            if not any(abs(x - x2) < 0.35 * space and (j != i or abs(p2 - place) >= 2)
                       and max(score, score2) >= 0.80 for j, x2, p2, score2 in candidates):
                continue
            if any(h['staff'] == i and abs(h['cx'] - x) < space and abs(h['place'] - place) < 0.8
                   for group in (heads, added) for h in group):
                continue
            y = staff['rows'][2] - place * space / 2
            w, h = round(0.68 * space), round(0.46 * space)
            added.append(dict(staff=i, cx=x, cy=y, place=place, x0=x-w, y0=round(y)-h, x1=x+w, y1=round(y)+h,
                              hollow=True, hole=0.2, stems=[], tails={}, ledgers=[], sign=None, dot=False))
    return added
