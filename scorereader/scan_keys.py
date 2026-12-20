"""Read the remaining strokes of a damaged key signature."""
from __future__ import annotations

import cv2
import numpy as np


def _bowl(bare, staff, clef):
    """Find the open curve on the right side of a flat with a missing stem."""
    space, x = staff['space'], staff['x0']
    y = staff['rows'][3 if clef == 'F' else 2]
    left, top = max(0, round(x + 1.8 * space)), max(0, round(y - 2.5 * space))
    area = bare[top:round(y + 1.75 * space), left:round(x + 6 * space)]
    if not area.size:
        return None
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(area)
    for j, (a, b, w, h, count) in enumerate(boxes[1:], 1):
        distance = (left + a + w / 2 - x) / space
        if (not 2.7 <= distance <= 5.3 or abs(top + b + h / 2 - y) > 0.2 * space
                or not (0.43 * space < w < 0.86 * space and 0.72 * space < h < 1.28 * space)
                or not 0.2 < count / (w * h) < 0.65):
            continue
        curve = labels[b:b + h, a:a + w] == j
        # The curve starts on the left and bends to the right at the staff line.
        mid = curve[round(0.30 * h):round(0.68 * h)]
        if (not mid[:, :round(w / 3)].any() and mid[:, w // 2:].any()
                and curve[:round(0.24 * h), :w // 2].sum() > w / 2):
            return distance, int(left + a + w)
    return None


def faded_flats(layers: dict, clefs: list[str]) -> dict[int, int]:
    """Check for repeated B flats at the start of treble and bass staves."""
    if layers.get('bare') is None or len(clefs) < 4 or not {'G', 'F'} <= set(clefs):
        return {}
    hits = {}
    for i, (staff, clef) in enumerate(zip(layers['staves'], clefs)):
        if staff['space'] >= 10 and (found := _bowl(layers['bare'], staff, clef)):
            hits[i] = found
    if (len(hits) < max(3, len(clefs) / 2) or {clefs[i] for i in hits} != {'G', 'F'}
            or len({layers['staves'][i]['system'] for i in hits}) < 2
            or np.ptp([d for d, _ in hits.values()]) > 1.0):
        return {}
    return {i: end for i, (_, end) in hits.items()}


def _three_flats(bare, staff, start):
    """Read the B, E and A flats when the signs touch or their strokes have gaps."""
    # Use 16 pixels per space. Row 72 is the staff line for B.
    scale = staff['space'] / 16
    y = staff['rows'][2 + staff['number']]
    src = np.float64([[scale, 0, staff['x0']], [0, scale, y - 72 * scale]])
    patch = cv2.warpAffine(bare, src, (154, 96), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    mask = cv2.dilate(np.uint8(patch > 0), np.ones((5, 5), np.uint8))

    def shape(row):
        # Sample each stem and follow the curve clockwise.
        stem = sum(mask[row + v] for v in range(-32, -6, 4))
        curve = sum(np.roll(mask[row + v], -u) for u, v in
                    [(3, -6), (7, -6), (10, -3), (10, 1), (7, 4), (3, 7), (0, 7)])
        return np.where((stem >= 2) & (curve >= 3), stem + curve, 0)

    # E is three steps above B. A is one step below B.
    first, second, third = map(shape, (72, 48, 80))
    best = 0
    end = None
    # A damaged treble clef can resemble a pair of flats. Start at its right edge.
    left = 14
    if start['clef'] == ('F' if staff['number'] else 'G'):
        left = max(left, round((start['x1'] - staff['x0']) / scale) - 4)
    x_b = np.arange(left, 91)
    for step in range(11, 20):
        x_e, x_a = x_b + step, x_b + 2 * step
        signs = np.array([first[x_b], second[x_e], third[x_a]])
        scores = signs.sum(axis=0)
        for j in np.flatnonzero((scores >= 26) & (signs.min(axis=0) >= 7)):
            if scores[j] <= best:
                continue
            middle, last = x_e[j], x_a[j]
            # Check the high stem and exclude a fourth flat or the top of a clef.
            if (patch[14:36, middle - 6:middle + 3].sum() < 9
                    or patch[21:38, last - 2:last + 10].sum() > 12
                    or patch[38:91, last + 16:last + 26].sum() > 18):
                continue
            best = scores[j]
            end = round(staff['x0'] + (last + 14) * scale)
    return end


def paired_flats(layers: dict, starts: list[dict]) -> dict[int, int]:
    """Confirm a key signature with three flats on both parts of repeated systems."""
    staves = layers['staves']
    if (layers.get('bare') is None or len(staves) < 4 or len(staves) % 2
            or any(s['number'] != i % 2 or s['space'] < 10 for i, s in enumerate(staves))):
        return {}
    hits = {i: x for i, s in enumerate(staves) if (x := _three_flats(layers['bare'], s, starts[i]))}
    pairs = {s['system'] for i, s in enumerate(staves) if not s['number'] and i in hits and i + 1 in hits
             and s['system'] == staves[i + 1]['system']}
    if len(hits) * 4 < 3 * len(staves) or len(pairs) < 2:
        return {}
    return hits
