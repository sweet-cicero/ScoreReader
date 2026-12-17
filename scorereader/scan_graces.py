"""Distinguish flagged grace notes from accidentals in scans."""

import cv2
import numpy as np

from .scan_chords import _openings


def _grace_before(bare, staff, note):
    """Check for a small flagged note with a slur to the main note."""
    space, x = staff['space'], note['cx']
    y = staff['rows'][2] - round(note['place']) * space / 2
    left = max(0, round(x - 3.6 * space))
    top = max(0, round(y - 2 * space))
    patch = bare[top:round(y + 2 * space), left:max(0, round(x - 0.45 * space))]
    if not patch.size:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
    for j, (a, b, w, h, area) in enumerate(stats[1:], 1):
        if not (0.93 * space < w < 1.34 * space and 1.85 * space < h < 2.4 * space
                and 0.19 < area / (w * h) < 0.36 and 1.6 * space < x - left - a < 2.8 * space
                and 0.63 * space < top + b + h - y < 0.98 * space):
            continue
        tile = labels[b:b + h, a:a + w] == j
        stroke = int(np.argmax(np.count_nonzero(tile, axis=0)))
        if not 0.33 * w < stroke < 0.73 * w or tile[:, stroke].mean() < 0.72:
            continue
        # The head projects to the left of the stem. The flag projects to the right.
        height = round(0.52 * space)
        knob = tile[-height:, :stroke + 1]
        flag = tile[:h - height, stroke + round(0.20 * space):]
        if (knob.mean() < 0.43 or np.count_nonzero(flag) < 0.045 * space ** 2
                or tile[:h - height, :max(0, stroke - round(0.2 * space))].sum() > 0.06 * space ** 2):
            continue
        if not any(0.78 * space < dw < 1.95 * space and 0.22 * space < dh < 0.64 * space
                   and a < u < a + 0.72 * space and 0.80 * space < top + v - y < 1.25 * space
                   for u, v, dw, dh, _ in stats[1:]):
            continue
        rows, cols = np.nonzero(knob)
        return left + a + cols.mean(), top + b + h - height + rows.mean()


def _slashed_grace(bare, staff, note):
    """Find the two openings in the crossed flag of a small down stem."""
    space, x = staff['space'], note['cx']
    y = staff['rows'][2] - round(note['place']) * space / 2
    holes = list(_openings(bare, dict(cx=x - 1.5 * space, cy=y), space))
    for cx, cy, w, h, fill in holes:
        if not (0.40 < w < 0.75 and 0.46 < h < 0.81 and fill > 0.65
                and 1.2 * space < x - cx < 1.85 * space and abs(cy - y) < 0.22 * space):
            continue
        if not any(0.20 < dx < 0.49 and 0.20 < dy < 0.48 and 0.32 < ratio < 0.68
                   and abs(u - cx) < 0.15 * space and 0.48 * space < v - cy < 0.81 * space
                   for u, v, dx, dy, ratio in holes):
            continue
        # A small filled head touches the top of the loop.
        head = bare[max(0, round(y - 0.86 * space)):round(y - 0.18 * space),
                    max(0, round(cx - 0.44 * space)):round(cx + 0.44 * space)]
        if head.size and np.count_nonzero(head) > 0.5 * head.size:
            return cx, y - space / 2


def recover(layers: dict, heads: list[dict], graces: list[dict]) -> None:
    """Move the small head to the grace notes before the reader calculates the rhythm."""
    remove = set()
    for note in heads:
        if note.get('sign') not in (-1, 1) or note['hollow']:
            continue
        index = note['staff']
        staff = layers['staves'][index]
        space = staff['space']
        if space < 10 or not np.isfinite(space):
            continue
        slashed = note['sign'] == 1
        find = _slashed_grace if slashed else _grace_before
        center = find(layers['bare'], staff, note)
        if center is None:
            continue
        x, y = center

        def close(h):
            return h['staff'] == index and abs(h['cx'] - x) < 0.45 * space and abs(h['cy'] - y) < 0.4 * space

        small = [h for h in heads if close(h)]
        if len(small) > 1 or any(h['hollow'] or h.get('sign') is not None
                                 or h['x1'] - h['x0'] > 0.88 * space for h in small):
            continue
        existing = next((g for g in graces if close(g)), None)
        if existing is None:
            place = round(2 * (staff['rows'][2] - y) / space)
            graces.append(dict(staff=index, cx=float(x), cy=float(y), place=place, slash=slashed))
        else:
            existing['slash'] = slashed
        note['sign'] = None
        remove.update(id(h) for h in small)
    if remove:
        heads[:] = [h for h in heads if id(h) not in remove]
