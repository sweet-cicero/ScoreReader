"""Read a handwritten rit. immediately above a staff."""
from __future__ import annotations

import cv2
import numpy as np


def _cross(crop) -> bool:
    """The horizontal stroke must cross the stem of the t."""
    h, w = crop.shape
    center = crop[h // 4:3 * h // 4].sum(axis=1)
    if max(center) < 0.63 * w:
        return False
    for end in (crop[:max(2, h // 7)], crop[-max(2, h // 7):]):
        columns = np.flatnonzero(end.any(axis=0))
        if not len(columns) or len(columns) > 0.65 * w or not 0.2 * w < columns.mean() < 0.8 * w:
            return False
    return True


def _initial(parts: list, cross: list):
    """Use the dot above the i to distinguish a small r from a capital R."""
    x, y, _, height, _ = cross
    for ix, iy, iw, ih, _ in parts:
        if not (-0.2 * height < x - ix - iw < 0.4 * height and 0.1 * height < iw < 0.58 * height
                and 0.3 * height < ih < 0.8 * height and abs(iy + ih - y - height) < 0.22 * height):
            continue
        dotted = any(abs(a + w / 2 - ix - iw / 2) < 0.18 * height and 0.1 * height <= w < 0.34 * height
                     and 0.1 * height <= h < 0.34 * height and y - 0.15 * height < b < iy - 0.15 * height
                     for a, b, w, h, _ in parts)
        for a, b, w, h, _ in parts:
            if not (0.62 * height < h <= 1.35 * height and abs(y + height - b - h) <= 0.24 * height
                    and -0.16 * height <= ix - a - w <= 0.4 * height and 0.35 * height < w < 1.2 * height):
                continue
            if dotted or (w >= 0.7 * height and h >= 0.9 * height):
                return a, b, h, 'rit.' if dotted else 'Rit.'
    return None


def changes(ink, staves: list[dict]):
    """Check the period and the crossed t before testing the first two letters."""
    for i, staff in enumerate(staves):
        rows = staff.get('rows') or staff['lines']
        space = (rows[4] - rows[0]) / 4
        # The bottom of the r can touch the staff line.
        edge = max(0, round(rows[0] - 0.12 * space))
        top = max(0, round(edge - 4 * space))
        left = max(0, round(staff['x0']))
        strip = ink[top:edge, left:round(staff['x1'])]
        if not strip.size:
            continue
        parts = cv2.connectedComponentsWithStats(strip)[2][1:].tolist()
        for x, y, w, h, area in parts:
            if not (0.16 * space <= min(w, h) <= max(w, h) <= 0.48 * space and area >= 0.5 * w * h):
                continue
            for cross in parts:
                a, b, width, height, _ = cross
                if not (0 <= x - a - width <= 0.55 * space and 0.7 * space < width < 1.5 * space
                        and space < height < 2.2 * space and 0.5 * height < y + h / 2 - b < height
                        and _cross(strip[b:b + height, a:a + width])):
                    continue
                initial = _initial(parts, cross)
                if initial:
                    rx, ry, rh, text = initial
                    x0, x1 = rx + left, x + w + left
                    y0, y1 = min(b, ry) + top, max(b + height, ry + rh) + top
                    yield dict(mark='ritardando', text=text, staff=i, target_x=x0 + space,
                               x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=[x0, y0, x1, y1])
                    break
