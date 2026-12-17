"""Check local accidentals against the ink before the noteheads."""

import cv2
import numpy as np

from .scan_chords import _openings


def _sloped_natural(bare: np.ndarray, x: float, y: float, space: float):
    """Remove the slant of a handwritten natural. Look for a box with two opposite extensions."""
    # Normalize each staff space to 32 pixels. The top of a sloped stroke is to the right.
    step = space / 32
    mat = np.float32([[step, -step / 2, x - 100 * step], [0, step, y - 56 * step]])
    patch = cv2.warpAffine(bare, mat, (136, 112), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    _, _, stats, centers = cv2.connectedComponentsWithStats((patch == 0).astype(np.uint8), connectivity=4)
    for (_, _, w, h, area), (u, v) in zip(stats[1:], centers[1:]):
        if not (12 <= w <= 31 and 10 <= h <= 24 and 0.54 * w * h <= area <= 510
                and 30 <= u <= 97 and abs(v - 56) <= 14):
            continue
        a, b = round(u), round(v)
        box = patch[b - 37:b + 38, a - 30:a + 31]
        # The upper left stroke extends above the box. The lower right stroke extends below the box.
        for view in (box, box[::-1, ::-1]):
            tip = view[:13, 7:28]
            if (np.count_nonzero(tip.any(axis=1)) < 9 or np.count_nonzero(tip) < 40
                    or np.count_nonzero(view[:13, 30:52]) > 0.34 * np.count_nonzero(tip)
                    or np.count_nonzero(view[15:33, 5:28].any(axis=1)) < 15):
                break
        else:
            cx = x + (u - 128 - (v - 56) / 2) * step
            cy = y + (v - 56) * step
            # A tall vertical stroke through the box can be part of a meter digit.
            core = bare[max(0, round(cy - 1.85 * space)):round(cy + 1.85 * space),
                        max(0, round(cx - 0.6 * space)):round(cx + 0.6 * space)]
            if core.size and np.count_nonzero(core, axis=0).max() < 2.6 * space:
                return cx, cy


def _lower_second(bare, note, space, heads):
    """Find a lower half note that touches the upper half note on its left side."""
    if (not note['hollow'] or {s['direction'] for s in note['stems']} != {'up', 'down'}
            or len(note['stems']) != 2):
        return
    for x, y, w, h, fill in _openings(bare, note, space):
        if not (0.85 < w < 1.45 and 0.39 < h < 0.76 and fill > 0.65
                and 0.86 < (note['cx'] - x) / space < 1.48 and 0.35 < (y - note['cy']) / space < 0.84):
            continue
        if any(h['staff'] == note['staff'] and abs(h['cx'] - x) < 0.55 * space
               and abs(h['cy'] - y) < 0.4 * space for h in heads):
            continue
        if not _sloped_natural(bare, x, y, space):
            continue
        # Require a separate down stem at the left rim of the lower note.
        left = round(x - 0.98 * space)
        ink = bare[round(y + 0.4 * space):round(y + 1.5 * space), left:round(x - 0.4 * space)]
        if not ink.size or np.count_nonzero(ink, axis=0).max() < 0.90 * space:
            continue
        stem_x = left + int(np.argmax(np.count_nonzero(ink, axis=0)))
        stem = next(s for s in note['stems'] if s['direction'] == 'down')
        if stem['end'] < y + space:
            continue
        stem.update(x=stem_x, length=stem['end'] - y)
        note['stems'].remove(stem)
        note['paired_attack'] = note['cx']
        note['tails'].pop('down', None)
        return dict(staff=note['staff'], staff_ref=note['staff_ref'], cx=x, cy=y, place=round(note['place']) - 1,
                    x0=round(x - 0.72 * space), x1=round(x + 0.72 * space),
                    y0=round(y - 0.43 * space), y1=round(y + 0.43 * space),
                    hollow=True, hole=float(w * h * fill), stems=[stem], tails={'down': 0}, dot=False,
                    ledgers=[], flag_ink=[], sign=0, paired_attack=note['cx'], from_fragment=True)


def _caution(bare, note, staff, heads):
    """Use the center of the parentheses to select the note of a second."""
    space = staff['space']
    x, y = note['cx'], note['cy']
    left, top = max(0, round(x - 5 * space)), max(0, round(y - 2.4 * space))
    patch = bare[top:round(y + 2.4 * space), left:max(0, round(x - 0.35 * space))]
    if not patch.size:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
    arcs = []
    signs = []
    for index, (a, b, w, h, area) in enumerate(stats[1:], 1):
        cx, cy = left + a + w / 2, top + b + h / 2
        if abs(cy - y) > 0.75 * space:
            continue
        if 0.45 < w / space < 1.25 and 2.35 < h / space < 3.6:
            signs.append((cx, cy))
        if not (0.25 <= w / space <= 0.80 and 1.35 <= h / space <= 2.35 and area < 0.54 * w * h):
            continue
        # Both ends of each parenthesis curve toward the sign.
        bands = np.array_split(labels[b:b + h, a:a + w] == index, 5)
        tips = [np.where(bands[j])[1].mean() for j in (0, 2, 4)]
        for side in (-1, 1):
            if min(side * (tips[1] - tips[j]) for j in (0, 2)) > 0.12 * w:
                arcs.append((cx, cy, side))
    for cx, cy in signs:
        if {side for u, v, side in arcs if 0.63 < side * (u - cx) / space < 1.42
                and abs(v - cy) < 0.20 * space} != {-1, 1}:
            continue
        targets = [h for h in heads if h['staff'] == note['staff']
                   and 1.5 < (h['cx'] - cx) / space < 3.9 and abs(x - h['cx']) < 1.45 * space
                   and abs(h['cy'] - cy) < 0.27 * space and (h is note or h.get('sign') is None)]
        if len(targets) == 1:
            note['sign'] = None
            targets[0].update(sign=0, parentheses=True)
            return


def recover(layers: dict, heads: list[dict]) -> None:
    """Check the printed natural before pitch calculation."""
    bare, staves = layers['bare'], layers['staves']
    for note in heads[:]:
        staff = staves[note['staff']]
        space = staff['space']
        if space < 10 or not np.isfinite(space):
            continue
        if note.get('sign') == 0 and not note.get('parentheses'):
            _caution(bare, note, staff, heads)
        if note.get('sign') is not None or note.get('crisp_page') or not note.get('stems'):
            continue
        lower = _lower_second(bare, note, space, heads)
        if lower:
            heads.append(lower)
            continue
        if _sloped_natural(bare, note['cx'], note['cy'], space):
            note['sign'] = 0
