"""Check the spaces beside a repeat bar before staff removal separates the dots."""
from __future__ import annotations

import cv2
import numpy as np


def _dots(mask, rows, top, space):
    """Use the rows inside each space. A thick staff line can touch both dots."""
    for row in (1, 2):
        start = round(rows[row] - top + 0.14 * space)
        stop = round(rows[row + 1] - top - 0.14 * space)
        dots = []
        if 0 <= start < stop <= len(mask):
            _, _, stats, centers = cv2.connectedComponentsWithStats(mask[start:stop])
            for j in np.flatnonzero((stats[:, 2] >= 0.11 * space) & (stats[:, 2] <= 0.69 * space)
                                    & (stats[:, 3] >= 0.11 * space) & (stats[:, 3] <= 0.76 * space)):
                x, _, w, h, size = stats[j].tolist()
                cx, cy = centers[j]
                if (0.44 * h <= w <= 2.05 * h and size >= max(0.47 * w * h, 0.016 * space ** 2)
                        and abs(cy + start + top - (rows[row] + rows[row + 1]) / 2) < 0.235 * space):
                    dots.append((x, w, h, float(cx), float(cy + start)))
        yield dots


def _candidates(grey, staff, space, threshold):
    rows = staff['rows']
    top = max(0, round(rows[0]))
    left = max(0, round(staff['x0'] - 2 * space))
    strip = grey[top:round(rows[4]) + 1, left:round(staff['x1'] + 2 * space)]
    if not strip.size:
        return
    mask = (strip < threshold).astype('uint8')
    above, below = _dots(mask, rows, top, space)
    if not above or not below:
        return
    # Allow for a small slope in a hand-drawn barline.
    pad = max(1, round(0.08 * space))
    cols = cv2.dilate(mask, np.ones((1, pad * 2 + 1), 'uint8')).mean(0) >= 0.81
    runs = [(int(a), int(b - 1)) for a, b in np.flatnonzero(np.diff(np.r_[False, cols, False])).reshape(-1, 2)]
    if not runs:
        return
    for x, w, h, u, v in above:
        for x1, w1, h1, u1, v1 in below:
            if (abs(u1 - u) > 0.25 * space or abs(v1 - v - space) > 0.3 * space
                    or max(w, w1) > min(w, w1) * 2.4 or max(h, h1) > min(h, h1) * 2.4):
                continue
            lo, hi = min(x, x1), max(x + w, x1 + w)
            if (mask[round(v):round(v1) + 1, lo:hi].mean(1) < 0.28).mean() < 0.12:
                continue
            center = (u + u1) / 2
            index = min(range(len(runs)), key=lambda j: min(abs(runs[j][0] - center), abs(runs[j][1] - center)))
            a, b = runs[index]
            forward = b < center
            gap = lo - b if forward else a - hi + 1
            distance = center - b if forward else a - center
            if gap < 0.04 * space or not 0.12 * space <= distance <= 1.44 * space:
                continue
            neighbor = index + (-1 if forward else 1)
            double = False
            if 0 <= neighbor < len(runs):
                c, d = runs[neighbor]
                double = max(c - b, a - d) <= 1.2 * space and d - c + 1 - 2 * pad >= 0.04 * space
            # A dark scan can show paper through a thick stroke. Check both outer spaces for clear paper.
            radius = max(1, round(0.24 * space))
            cx = round(center)
            if cx < radius or cx + radius > strip.shape[1]:
                continue
            outer = [round((rows[j] + rows[j + 1]) / 2 - top) for j in (0, 3)]
            if any(y < radius or y + radius > len(strip)
                   or strip[y - radius:y + radius, cx - radius:cx + radius].mean() < 190 for y in outer):
                continue
            yield left + (a + b) / 2, forward, double, distance, b - a + 1 - 2 * pad


def recover(grey, staves, systems, bars, confirmed):
    """Check double bars on a single staff and matching pairs in a choir system."""
    for group in systems.values():
        if len(group) > 2:
            continue
        found = []
        for i in group:
            staff = staves[i]
            space = (staff['rows'][4] - staff['rows'][0]) / 4
            if space < 6:
                continue
            for threshold in (158, 65):
                for x, forward, double, distance, width in _candidates(grey, staff, space, threshold):
                    direction = 'forward' if forward else 'backward'
                    if any(h['direction'] == direction and abs(x - h['x']) < 2 * space for h in confirmed[i]):
                        continue
                    if any(j == i and label == direction and abs(x - y) < 1.5 * space
                           for j, y, label, _ in found):
                        continue
                    end = staff['x1'] - x < 2.5 * space
                    close = any(abs(x - b) <= 1.4 * space for b in bars.get(i, []))
                    if forward and end or not forward and x - staff['x0'] < 2.5 * space:
                        continue
                    if len(group) == 1:
                        if not double or width > 0.4 * space or not (close or end or x - staff['x0'] < 9 * space):
                            continue
                    elif not double and (not (close or end) or distance > space or width > 0.5 * space and not end):
                        continue
                    found.append((i, x, direction, double and distance < space))
        for i, x, direction, double in found:
            space = (staves[i]['rows'][4] - staves[i]['rows'][0]) / 4
            if len(group) == 2:
                other = next(j for j in group if j != i)
                matches = any(j == other and label == direction and abs(x - y) <= 1.6 * space
                              for j, y, label, _ in found)
                if not matches and not (double and any(abs(x - b) < space for b in bars.get(other, []))):
                    continue
            for j in group:
                if any(h['direction'] == direction and abs(x - h['x']) < 2 * space for h in confirmed[j]):
                    continue
                edge = next((y for k, y, label, _ in found
                             if k == j and label == direction and abs(x - y) <= 1.6 * space), x)
                confirmed[j].append(dict(x=edge, direction=direction, left=edge, right=edge))
