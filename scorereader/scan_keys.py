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
