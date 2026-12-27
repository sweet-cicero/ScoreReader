"""Check local accidentals against the ink before the noteheads."""

import cv2
import numpy as np

from . import beams, cautionary, scan_fragments, scan_graces, sign_consensus, sign_pairs
from .scan_chords import _openings


def _upright(bare, x, y, space, anchor):
    """Remove the slant of handwritten accidentals before checking the openings."""
    # Normalize each staff space to 32 pixels. The top of a sloped stroke is to the right.
    step = space / 32
    mat = np.float32([[step, -step / 2, x - (anchor - 28) * step], [0, step, y - 56 * step]])
    return cv2.warpAffine(bare, mat, (anchor + 8, 112), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)


def _sloped_natural(bare: np.ndarray, x: float, y: float, space: float, *, wide: bool = False,
                    ledger: bool = False, separate: bool = False):
    """Look for a box with two opposite extensions."""
    step = space / 32
    anchor = 160 if wide else 128
    patch = _upright(bare, x, y, space, anchor)
    # On ledger lines a writer can shorten one end of a natural to avoid the adjacent note.
    reach = 5 if ledger else 9
    _, _, stats, centers = cv2.connectedComponentsWithStats((patch == 0).astype(np.uint8), connectivity=4)
    for (_, _, w, h, area), (u, v) in zip(stats[1:], centers[1:]):
        if not (12 <= w <= 31 and 10 <= h <= 24 and 0.54 * w * h <= area <= 510
                and 30 <= u <= anchor - 31 and abs(v - 56) <= 14):
            continue
        a, b = round(u), round(v)
        box = patch[b - 37:b + 38, a - 30:a + 31]
        if separate:
            # Exclude a nearby ledger line that does not touch the natural.
            _, labels, areas, _ = cv2.connectedComponentsWithStats(box)
            if len(areas) <= 1:
                continue
            box = labels == 1 + int(areas[1:, cv2.CC_STAT_AREA].argmax())
        # The upper left stroke extends above the box. The lower right stroke extends below the box.
        for view in (box, box[::-1, ::-1]):
            tip = view[:13, 7:28]
            if (np.count_nonzero(tip.any(axis=1)) < reach or np.count_nonzero(tip) < 40
                    or np.count_nonzero(view[:13, 30:52]) > 0.34 * np.count_nonzero(tip)
                    or np.count_nonzero(view[15:33, 5:28].any(axis=1)) < 15):
                break
        else:
            cx = x + (u - anchor - (v - 56) / 2) * step
            cy = y + (v - 56) * step
            # Include both digits of a meter when the lower digit has an opening.
            core = bare[max(0, round(cy - 2.4 * space)):round(cy + 2.4 * space),
                        max(0, round(cx - 0.6 * space)):round(cx + 0.6 * space)]
            if not core.size or np.count_nonzero(core, axis=0).max() >= 2.6 * space:
                continue
            # The loop of a treble clef can look like a sloped natural.
            # Check the full height of the connected strokes on both sides of the loop.
            strip = bare[max(0, round(cy - 5 * space)):round(cy + 4 * space),
                         max(0, round(cx - space)):round(cx + space)]
            stats = cv2.connectedComponentsWithStats((strip != 0).astype(np.uint8))[2]
            if not any(height > 5 * space for height in stats[1:, cv2.CC_STAT_HEIGHT]):
                return cx, cy


def _sharp_columns(row, staff, edges):
    """Separate a sharp from the stem of an upper note on a ledger line."""
    space = staff['space']
    for j, lower in enumerate(row):
        if (not j or j + 2 >= len(row) or lower.get('sign') != 1
                or len(lower['stems']) != 1 or lower['stems'][0]['direction'] != 'down'):
            continue
        upper, next_high, next_low = row[j - 1], row[j + 1], row[j + 2]
        stems = {s['direction']: s for s in upper['stems']}
        gap = lower['cx'] - upper['cx']
        if (len(stems) != 2 or upper['place'] < 5.5 or not 0.65 * space < gap < 1.25 * space
                or not 3 <= round(upper['place']) - round(lower['place']) <= 5
                or any(h['hollow'] or h.get('dot') for h in (lower, upper, next_high, next_low))
                or any(h['tails'].get(side) for h in (lower, upper) for side in ('up', 'down'))):
            continue
        # The short downstroke ends inside the sharp. The bass has its own long stem.
        tip = stems['down']
        if (abs(tip['end'] - lower['cy']) > 0.46 * space
                or not 1.45 * space < lower['cx'] - tip['x'] < 2.6 * space
                or lower['stems'][0]['end'] - lower['cy'] < 1.9 * space):
            continue
        # Require a second pair with the same displacement in this measure.
        if (not 1.8 * space < next_high['cx'] - lower['cx'] < 7 * space
                or abs(next_low['cx'] - next_high['cx'] - gap) > 0.3 * space
                or any(upper['cx'] < x < next_low['cx'] for x in edges)
                or round(next_low['place']) != round(lower['place'])
                or next_high['place'] - next_low['place'] < 1.6
                or [s['direction'] for s in next_high['stems']] != ['up']
                or [s['direction'] for s in next_low['stems']] != ['down']):
            continue
        upper['stems'] = [stems['up']]
        upper['tails'].pop('down', None)
        upper['paired_attack'] = lower['paired_attack'] = lower['cx']
        next_high['paired_attack'] = next_low['paired_attack'] = next_low['cx']


def _cancel_sharps(bare, staves, heads, bars):
    """Check a repeated sharp for the two opposite extensions of a natural."""
    for i, staff in enumerate(staves):
        space = staff['space']
        if not np.isfinite(space) or space < 12 or staff.get('thick', 0) < 0.15 * space:
            continue
        row = sorted((h for h in heads if h['staff'] == i), key=lambda h: h['cx'])
        edges = bars.get(i, ())
        _sharp_columns(row, staff, edges)
        previous = {}
        for head in row:
            if head.get('sign') is None:
                continue
            place = round(head['place'])
            other = previous.get(place)
            previous[place] = head
            if (head['sign'] != 1 or not other or other['sign'] != 1 or head.get('parentheses')
                    or any(other['cx'] < x < head['cx'] for x in edges)):
                continue
            y = staff['rows'][2] - place * space / 2
            sign = _sloped_natural(bare, head['cx'], y, space, wide=True)
            if sign and 1.3 * space < head['cx'] - sign[0] < 3 * space and abs(sign[1] - y) < 0.22 * space:
                head['sign'] = 0


def _ledger_halves(bare, staff, i, row):
    """Recover a half note below a ledger line when the lower rim touches a lyric."""
    space = staff['space']
    cy = staff['rows'][2] + 3.5 * space
    left = max(0, round(staff['x0'] + 6 * space))
    top = max(0, round(cy - 1.3 * space))
    tile = bare[top:round(cy + 1.25 * space), left:round(staff['x1'])]
    if not tile.size:
        return
    # A gap can divide the rim where the stem of a letter meets it.
    width = 2 * max(1, round(0.05 * space)) + 1
    closed = cv2.morphologyEx(tile, cv2.MORPH_CLOSE, np.ones((width, width), np.uint8))
    stats = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)[2]
    for a, b, w, h, area in stats[1:].tolist():
        if not (1.05 * space < w < 1.7 * space and 0.39 * space < h < 0.86 * space
                and 0.57 * w * h < area < 0.92 * w * h and a and b and b + h < tile.shape[0]):
            continue
        x, y = left + a + w / 2, top + b + h / 2
        if abs(y - cy) > 0.4 * space or any(abs(n['cx'] - x) < space for n in row):
            continue
        line = bare[round(cy - 0.75 * space):round(cy - 0.25 * space),
                    round(x - 1.2 * space):round(x + 0.6 * space)]
        if not line.size or line.sum(axis=1).max() < 1.46 * space:
            continue
        start = max(0, round(y - 3.8 * space))
        edge = round(x + w / 2)
        stem = bare[start:round(y), edge:edge + round(0.55 * space)]
        if not stem.size or stem.sum(axis=0).max() < 2.25 * space:
            continue
        pos = int(stem.sum(axis=0).argmax())
        end = start + int(np.flatnonzero(stem[:, pos])[0])
        natural = _sloped_natural(bare, x, cy, space, wide=True, ledger=True)
        if not natural or not 1.4 * space < x - natural[0] < 3.6 * space:
            continue
        shaft = dict(direction='up', x=edge + pos, end=end, length=cy - end, marks=[], beam_only=False)
        yield dict(staff=i, staff_ref=staff, cx=x, cy=cy, place=-7, hollow=True, sign=0,
                   x0=round(x - w / 2 - space * 0.2), x1=edge + pos, y0=top + b, y1=top + b + h,
                   hole=area / space ** 2, tails={'up': 0}, stems=[shaft], flag_ink=[], ledgers=[], dot=False)


def _circled_natural(bare, staff, row):
    """Separate a natural from a pencil circle that looks like a hollow head and stem."""
    space = staff['space']
    for loop in row:
        if (not loop['hollow'] or loop.get('sign') is not None or len(loop['stems']) != 1
                or loop['stems'][0]['direction'] != 'down'):
            continue
        x, y = loop['cx'], loop['cy']
        for note in row:
            if (note['hollow'] or note.get('sign') is not None or not any(
                    s['direction'] == 'up' for s in note['stems'])
                    or not 2.15 * space < note['cx'] - x < 3.7 * space
                    or not 0.35 * space < y - note['cy'] < 0.9 * space):
                continue
            # Keep the thick pen strokes. The pencil line vanishes at this scale.
            radius = round(0.07 * space)
            start = max(0, round(x - 2.2 * space))
            top = max(0, round(y - 4.5 * space))
            crop = bare[top:round(y + 3.7 * space), start:round(note['cx'] + space)]
            pen = cv2.morphologyEx(crop, cv2.MORPH_OPEN, np.ones((2 * radius + 1,) * 2, np.uint8))
            base = staff['rows'][2] - round(note['place']) * space / 2
            sign = _sloped_natural(pen, note['cx'] - start, base - top, space, wide=True)
            if (not sign or abs(sign[0] + start - x) > 0.6 * space
                    or not 0.52 * space < y - top - sign[1] < 1.15 * space):
                continue
            tip = loop['stems'][0]['x'] - start
            rows = slice(round(y - top + 0.7 * space), round(y - top + 1.78 * space))
            cols = slice(round(tip - 0.3 * space), round(tip + 0.3 * space))
            original = crop[rows, cols]
            if (original.size and original.any(axis=1).mean() > 0.75
                    and pen[rows, cols].sum(axis=0).max() < 0.32 * space):
                note['sign'] = 0
                yield loop
                break


def _hand_naturals(bare, staves, heads):
    for i, staff in enumerate(staves):
        space = staff['space']
        if (not np.isfinite(space) or space < 12 or staff.get('thick', 0) < 0.15 * space or 'x1' not in staff
                or sum(s.get('system') == staff.get('system') for s in staves) != 1):
            continue
        row = [n for n in heads if n['staff'] == i]
        false_heads = {id(h) for h in _circled_natural(bare, staff, row)}
        if false_heads:
            heads[:] = [n for n in heads if id(n) not in false_heads]
            row = [n for n in row if id(n) not in false_heads]
        for note in row:
            if (note.get('sign') is None and not note['hollow'] and round(note['place']) == -7
                    and any(s['direction'] == 'up' for s in note['stems'])):
                natural = _sloped_natural(bare, note['cx'], staff['rows'][2] + 3.5 * space,
                                          space, wide=True, separate=True)
                if natural and 1.33 * space < note['cx'] - natural[0] < 3 * space:
                    note['sign'] = 0
        heads.extend(_ledger_halves(bare, staff, i, row))


def _opposite_tips(mask):
    """Measure the two extensions of a natural after removal of the slant."""
    offset = 0
    reach = 0
    for view in (mask, mask[::-1, ::-1]):
        stroke = view[3:18, 6:26]
        height = stroke.any(axis=1).sum()
        reach = max(reach, height)
        # A sharp has a second extension beside the first. A stem can touch a crossbar.
        if (height < 6 or stroke.sum() < 30
                or view[3:18, 30:51].sum() > min(32, 0.34 * stroke.sum())
                or view[17:37, 7:29].any(axis=1).sum() < 17
                or view[22:37, 19:40].any(axis=0).sum() < 14
                or view[29:52, :21].any(axis=0).sum() > 16):
            return None
        offset += 25 - np.nonzero(view[3:18, 4:28])[1].mean()
    return offset if reach >= 10 else None


def _angled_box(bare, note, staff, *, sample):
    """Check for a small enclosed box on a line or a space before the note."""
    space = staff['space']
    if (space < 10 or not np.isfinite(space) or note.get('crisp_page') or not note.get('stems')
            or note['cx'] < staff.get('x0', 0) + 6 * space):
        return False
    row = staff['rows'][2] - round(note['place']) * space / 2
    patch = _upright(bare, note['cx'], row, space, 160)
    # A staff line can cut through a thin crossbar. Require an intact example on the page.
    for repair in ((False,) if sample else (False, True)):
        ink = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, np.ones((3, 12), np.uint8)) if repair else patch
        _, _, stats, centers = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
        for (_, _, w, h, area), (x, y) in zip(stats[1:].tolist(), centers[1:].tolist()):
            if not (6 <= w <= 27 and 5 <= h <= 24 and max(20, 0.45 * w * h) <= area <= 460
                    and 47 <= x <= 128 and abs(y - 56) < 12):
                continue
            a, b = round(x), round(y)
            # Use the original strokes. Exclude adjacent heads from the measurement.
            labels = cv2.connectedComponents(patch[b - 40:b + 41, a - 29:a + 30])[1]
            side = labels[40, 29:]
            if not side.any():
                continue
            offset = _opposite_tips(labels == side[np.flatnonzero(side)[0]])
            if offset is not None and offset <= (26 if sample else 32):
                return True
    return False


def _angled_naturals(layers, heads):
    """Use another handwritten natural to confirm the slope of the pen strokes."""
    bare, staves = layers['bare'], layers['staves']
    if not any(n.get('sign') == 0 and _angled_box(bare, n, staves[n['staff']], sample=True) for n in heads):
        return
    for note in heads:
        if (note.get('sign') in (None, 1) and not note.get('parentheses')
                and _angled_box(bare, note, staves[note['staff']], sample=False)):
            note['sign'] = 0


def _natural_before_note(bare, note, staff, heads):
    """Check which note follows a handwritten natural."""
    space = staff['space']
    line = 2 * round(note['place'] / 2)
    ledger = abs(line) >= 6 and abs(note['place'] - line) < 0.35
    natural = _sloped_natural(bare, note['cx'], note['cy'], space, wide=True, ledger=ledger)
    if not natural:
        return False
    cx, cy = natural
    if note['cx'] - cx <= 3 * space:
        return True
    # A distant sign must agree with the pitch and follow the key signature.
    row = staff['rows'][2] - round(note['place']) * space / 2
    if cx < staff.get('x0', 0) + 6 * space or abs(cy - row) >= 0.25 * space:
        return False
    # An earlier note on the same line or space can own this sign.
    return not any(h['staff'] == note['staff'] and cx < h['cx'] < note['cx'] - 0.5 * space
                   and round(h['place']) == round(note['place']) for h in heads)


def _sloped_sharp(bare, note, staff):
    """Check for a sharp where the staff lines divide the space between both uprights."""
    space = staff['space']
    x, y = note['cx'], note['cy']
    if (x < staff.get('x0', 0) + 6 * space or abs(note['place']) > 4.4
            or abs(note['place'] - 2 * round(note['place'] / 2)) > 0.4):
        return None
    patch = _upright(bare, x, y, space, 160)
    _, _, stats, centers = cv2.connectedComponentsWithStats(1 - patch, connectivity=4)
    holes = [(u, v, w) for (a, b, w, h, area), (u, v) in zip(stats[1:].tolist(), centers[1:].tolist())
             if 17 < a < 127 and 6 < b < 96 and 5 <= w <= 25 and 3 <= h <= 21
             and area >= max(17, 0.35 * w * h)]
    for u, v, width in holes:
        if not 38 <= u <= 121 or abs(v - 56) > 10:
            continue
        # Check for openings on both sides of a crossbar that overlaps a staff line.
        row = [b for a, b, w in holes if abs(a - u) < 6 and 7 < abs(b - v) < 25
               and 0.5 * width <= w <= 2 * width]
        if len(row) < 2 or not min(row) < v < max(row) or max(row) - min(row) < 21:
            continue
        cx = x + (u - 160 - (v - 56) / 2) * space / 32
        if cx > staff.get('x0', 0) + 6 * space and x - cx < 3 * space:
            return cx
    return None


def _sharp_gap(heads, note, cx, space):
    """Remove a false hollow note between the sharp and two half notes with opposite stems."""
    if not note['hollow'] or not any(s['direction'] == 'up' for s in note['stems']):
        return
    x, y = note['cx'], note['cy']
    if not any(n['staff'] == note['staff'] and n['hollow'] and abs(n['cx'] - x) < 0.3 * space
               and 0.75 * space < n['cy'] - y < 1.3 * space
               and any(s['direction'] == 'down' for s in n['stems']) for n in heads):
        return
    for n in heads[:]:
        if (n['staff'] == note['staff'] and n['hollow'] and not n['stems'] and n.get('sign') is None
                and cx <= n['cx'] < x - 0.6 * space and n['x0'] < cx < n['x1']
                and 0.3 * space < n['cy'] - y < 0.85 * space):
            heads.remove(n)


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


def _joined_natural(bare, note, space):
    """Find a natural when the staff line connects both parentheses to the sign."""
    x, y = note['cx'], note['cy']
    holes = list(_openings(bare, dict(cx=x - 2 * space, cy=y), space))
    for cx, cy, w, h, fill in holes:
        if not (0.25 < w < 0.65 and 0.40 < h < 0.78 and fill > 0.67
                and 1.3 * space < x - cx < 3 * space and abs(cy - y) < 0.22 * space):
            continue
        # Each parenthesis closes a small opening against the corresponding end of the natural.
        for side in (-1, 1):
            if not any(0.26 < side * (u - cx) / space < 0.65 and 0.50 < side * (v - cy) / space < 0.88
                       and 0.12 < dx < 0.38 and 0.15 < dy < 0.48 for u, v, dx, dy, _ in holes):
                break
            row = round(cy + 1.14 * side * space)
            if row < 0 or row >= bare.shape[0]:
                break
            stroke = round(cx + side * 0.30 * space)
            margin = round(space * 0.17)
            if not bare[row, max(0, stroke - margin):stroke + margin + 1].any():
                break
        else:
            return True
    return False


def _sharp_after_dot(bare, staff, row, edges):
    """Find a missing flagged eighth between a dotted lower note and a barline."""
    space = staff['space']
    for note in row:
        if not note.get('dot') or note['hollow'] or note.get('tails') != {'down': 0}:
            continue
        end = min((x for x in edges if x > note['cx']), default=None)
        if (end is None or not 4 * space < end - note['cx'] < 10 * space
                or any(note['cx'] + space < h['cx'] < end for h in row)):
            continue
        # A half note in the upper voice spans both lower notes.
        if not any(abs(n['cx'] - note['cx']) < .5 * space and n.get('tails') == {'up': 0}
                   and n['hollow'] and not n.get('dot') and n['cy'] < note['cy'] - space for n in row):
            continue
        center = dict(cx=end - 2.8 * space, cy=note['cy'])
        for u, v, w, h, fill in _openings(bare, center, space):
            if (not 2 * space < end - u < 4 * space or abs(v - note['cy']) > 1.5 * space
                    or not .18 < w < .65 or not .2 < h < .85 or fill < .5
                    or not _sharp_strokes(bare, u, v, space)):
                continue
            place = round(2 * (staff['rows'][2] - v) / space)
            y = staff['rows'][2] - place * space / 2
            stem = beams._flag(bare, u + 1.3 * space, y, space, False, 1)
            if not stem or not .4 * space < stem['x'] - u < 1.1 * space:
                continue
            x = stem['x'] + .55 * space
            core = bare[round(y - .2 * space):round(y + .2 * space),
                        round(x - .25 * space):round(x + .25 * space)]
            if not core.size or (core != 0).mean() < .8 or end - x < .75 * space:
                continue
            eighth = sign_consensus._filled_note(staff, note['staff'], x, y, place, stem['x'], stem['end'], 'down', 1)
            eighth['sign'] = 1
            yield eighth
            break


def _sharp_strokes(bare, sx, sy, space):
    """Check both uprights above and below the opening in a sharp."""
    strokes = bare[max(0, round(sy - 0.9 * space)):round(sy + 0.9 * space),
                   max(0, round(sx - 0.55 * space)):round(sx + 0.55 * space)]
    cols = np.flatnonzero(np.count_nonzero(strokes, axis=0) >= 1.65 * space)
    return len(cols) > 1 and cols[-1] - cols[0] >= 0.39 * space


def _inner_sharp(bare, staff, row):
    """Check the middle pitch of a whole chord for a sharp between two naturals."""
    space = staff['space']
    wholes = [n for n in row if n.get('hollow') and not n.get('stems')]
    naturals = [n for n in wholes if n.get('sign') == 0]
    if len(naturals) < 2:
        return
    for middle in wholes:
        if middle.get('sign') is not None:
            continue
        x, place = middle['cx'], round(middle['place'])
        y = staff['rows'][2] - place * space / 2
        adjacent = [n for n in naturals if abs(n['cx'] - x) < 0.3 * space]
        if len(adjacent) != 2 or {round(n['place']) - place for n in adjacent} != {-2, 2}:
            continue
        signs = sign_pairs._marks(bare, x, y - 2 * space, space, 1, 4, 0.8)
        signs.sort(key=lambda q: q[1])
        if len(signs) != 3 or any(abs(dy - k) > 0.23 for k, (_, dy, _, _) in enumerate(signs, 1)):
            continue
        dx, dy, width, height = max(signs)
        sx = x - dx * space
        if (abs(dy - 2) > 0.18 or not 0.6 < width < 1.2 or not 1.8 < height < 2.8
                or not _sharp_strokes(bare, sx, y, space)):
            continue
        if any(abs(u - sx) < 0.18 * space and abs(v - y) < 0.2 * space
               and 0.15 < w < 0.58 and 0.26 < h < 0.8
               for u, v, w, h, _ in _openings(bare, dict(cx=sx, cy=y), space)):
            middle['sign'] = 1
            chord = [middle, *adjacent]
            if (not all(n.get('dot') for n in chord)
                    and all(n.get('tie_start') and not n.get('dot_sure') for n in chord)):
                # The ends of the three ties can look like augmentation dots.
                for n in chord:
                    n.update(dot=False, dot_near=False)


def _sharp_in_second(bare, staff, row):
    """Match a sharp to the displaced upper head of a second on an up stem."""
    space = staff['space']
    for low in row:
        if low.get('sign') != 1 or low['hollow'] or len(low['stems']) != 1:
            continue
        stem = low['stems'][0]
        place = round(low['place'])
        if place % 2 or stem['direction'] != 'up' or stem.get('x') is None or stem.get('end') is None:
            continue
        x, y = low['cx'], staff['rows'][2] - (place + 1) * space / 2
        matches = [n for n in row if n.get('sign') is None and round(n['place']) == place + 1
                   and not n['hollow'] and 0.6 * space < n['cx'] - x < 1.4 * space
                   and x < stem['x'] < n['cx'] and len(n['stems']) == 1 and n['stems'][0]['direction'] == 'up'
                   and all(n['stems'][0].get(k) is not None and abs(n['stems'][0][k] - stem[k]) < 0.2 * space
                           for k in ('x', 'end'))]
        if len(matches) != 1:
            continue
        holes = [(a, b) for a, b, w, h, fill in _openings(bare, dict(cx=x - space, cy=y), space)
                 if 0.8 * space < x - a < 3.4 * space and -0.2 * space < b - y < 0.8 * space
                 and 0.15 < w < 0.6 and 0.1 < h < 0.95 and fill > 0.5]
        # A second opening at the staff line can belong to a separate sign.
        if (len(holes) == 1 and abs(holes[0][1] - y) < 0.17 * space
                and _sharp_strokes(bare, *holes[0], space)):
            low['sign'] = None
            matches[0]['sign'] = 1


def _sharp_beside_natural(bare, staff, upper, row):
    """Check for a sharp on the lower note of a third when the two signs touch."""
    space = staff['space']
    x, place = upper['cx'], round(upper['place'])
    if not any(s['direction'] == 'up' for s in upper['stems']):
        return
    lower = [n for n in row if round(n['place']) == place - 2 and abs(n['cx'] - x) < 0.4 * space
             and n.get('sign') is None and any(s['direction'] == 'down' for s in n['stems'])]
    if len(lower) != 1:
        return
    y = staff['rows'][2] - (place - 2) * space / 2
    holes = list(_openings(bare, dict(cx=x - 1.5 * space, cy=y), space))
    for u, v, w, h, fill in holes:
        if not (2 * space < x - u < 3.4 * space and abs(v - y) < 0.2 * space
                and 0.15 < w < 0.5 and 0.41 < h < 0.97 and fill > 0.6):
            continue
        if _sharp_strokes(bare, u, v, space) and any(
                0.72 * space < a - u < 1.65 * space and abs(b - y + space) < 0.22 * space
                and 0.24 < width < 0.68 and 0.35 < height < 0.87 and f > 0.55
                for a, b, width, height, f in holes):
            lower[0]['sign'] = 1
            return


def _upper_sharp(bare, staff, lower, row):
    """Check a missing upper note when the pen joins its head to a sharp."""
    space = staff['space']
    x = lower['cx']
    if (abs(lower['place'] + 6) > 0.38 or lower['hollow'] or lower.get('dot') or any(lower.get('tails', {}).values())
            or len(lower['stems']) != 1 or lower['stems'][0]['direction'] != 'down'
            or any(n is not lower and abs(n['cx'] - x) < 1.1 * space for n in row)):
        return
    # The surrounding chords have an upper voice and the same bass note.
    high = [u['cx'] for u in row if -4 <= u['place'] <= 0 and any(t['direction'] == 'up' for t in u['stems'])]
    chords = [n['cx'] for n in row if round(n['place']) == -6 and any(t['direction'] == 'down' for t in n['stems'])
              and any(abs(u - n['cx']) < 0.72 * space for u in high)]
    for side in (-1, 1):
        if not any(1.8 * space < side * (u - x) < 7 * space for u in chords):
            return
    y = staff['rows'][2] + 1.5 * space
    # A staff line closes the space between the sharp and the upstem.
    holes = [((x - u) / space, (v - y) / space, w, h) for u, v, w, h, fill in
             _openings(bare, dict(cx=x - space, cy=y), space) if fill > 0.42]
    if not any(0.1 < dx < 0.85 and -0.41 < dy < -0.07 and 1.04 < w < 2.17 and 0.28 < h < 0.72
               for dx, dy, w, h in holes):
        return
    # Check the central opening and the short spaces under the crossing strokes.
    if not any(1.02 < dx < 1.96 and abs(dy) < 0.16 and 0.15 < w < 0.56 and 0.12 < h < 0.57
               and all(any(0.23 < side * (a - dx) < 0.91 and 0.19 < b < 0.58 and c > 0.17 and d > 0.09
                           for a, b, c, d in holes) for side in (-1, 1))
               for dx, dy, w, h in holes):
        return
    top, left = max(0, round(y - 3.75 * space)), round(x + 0.29 * space)
    band = bare[top:round(y - 0.25 * space), left:round(x + 1.1 * space)]
    cols = np.flatnonzero(band.sum(axis=0) > 2.3 * space)
    if not cols.size or cols[-1] - cols[0] > 0.45 * space:
        return
    pos = int(np.median(cols))
    end = top + int(np.flatnonzero(band[:, pos])[0])
    upper = sign_consensus._filled_note(staff, lower['staff'], x, y, -3, left + pos, end, 'up', 0)
    upper.update(sign=1, paired_attack=x)
    lower['paired_attack'] = x
    return upper


def _chord_sharps(bare, staff, row, heads):
    for upper in row:
        if upper.get('sign') == 0:
            _sharp_beside_natural(bare, staff, upper, row)
    if staff.get('thick', 0) >= 0.15 * staff['space']:
        for lower in row:
            if note := _upper_sharp(bare, staff, lower, row):
                heads.append(note)


def _accented_sharp(bare, note, staff, heads):
    """Restore a quarter note when the reader mistakes an accent for a notehead."""
    from .articulations import _accent

    space = staff['space']
    if (note.get('hollow') or note.get('sign') is not None
            or len(note['stems']) != 1 or note['stems'][0]['direction'] != 'down'
            or not 4 * space < note['stems'][0]['end'] - note['cy'] < 6.5 * space):
        return
    x = note['cx']
    top = round(note['y1']) + 1
    tile = bare[max(0, round(note['y0'])):top, max(0, round(note['x0'])):round(note['x1']) + 1]
    h, w = tile.shape
    if not (h and 1.1 * space <= w <= 2.1 * space and 1.05 <= w / h <= 2.8 and _accent(tile != 0)):
        return
    if any(other is not note and abs(other['cx'] - x) < space for other in heads):
        return
    # The upstem must touch the right side of the filled notehead.
    left = round(x + 0.2 * space)
    band = bare[top:round(top + 3.4 * space), left:round(x + 0.95 * space)]
    stems = np.flatnonzero(np.count_nonzero(band, axis=0) > 2.6 * space)
    if not len(stems) or stems[-1] - stems[0] > 0.4 * space:
        return
    stem_x = left + int(np.median(stems))
    end = top + int(np.flatnonzero(band[:, stems].any(axis=1))[0])
    cx = stem_x - 0.58 * space
    # Both uprights of the sharp extend above and below its central opening.
    region = dict(cx=cx - space, cy=end + 3.5 * space)
    for sx, sy, width, height, fill in _openings(bare, region, space):
        if not (1.05 * space < cx - sx < 2 * space and 3 * space < sy - end < 4.2 * space
                and 0.22 < width < 0.65 and 0.26 < height < 0.85 and fill > 0.6):
            continue
        if not _sharp_strokes(bare, sx, sy, space):
            continue
        place = round(2 * (staff['rows'][2] - sy) / space)
        cy = staff['rows'][2] - place * space / 2
        core = bare[round(cy - 0.3 * space):round(cy + 0.3 * space),
                    round(cx - 0.32 * space):round(cx + 0.32 * space)]
        if not core.size or (core != 0).mean() < 0.9:
            continue
        note.update(cx=cx, cy=cy, x0=round(cx - 0.58 * space), x1=stem_x,
                    y0=round(cy - 0.45 * space), y1=round(cy + 0.45 * space),
                    place=place, sign=1, thin=False, ledgers=[], flag_ink=[], tails={'up': 0},
                    stems=[dict(direction='up', x=stem_x, end=end, length=cy - end)])
        return


def _printed_sharp_quarters(layers, heads):
    """Check other staves for the same printed sharp and quarter note."""
    bare, staves = layers['bare'], layers['staves']
    # A staff line can join the sharp to the note. The two openings can resemble a whole note.
    sources = [(h['staff'], round(h['place'])) for h in heads
               if h.get('crisp_page') and h.get('sign') == 1 and not h['hollow']
               and len(h['stems']) == 1 and h['stems'][0]['direction'] == 'up'
               and not any(h.get('tails', {}).values())]
    if not sources or len(staves) < 2:
        return
    for i, staff in enumerate(staves):
        pitches = {place for source, place in sources if source != i}
        space = staff['space']
        row = [h for h in heads if h['staff'] == i]
        if not pitches or not np.isfinite(space) or space < 10:
            continue
        if len(row) < 3 or any(len(h['stems']) > 1 for h in row):
            continue
        left = max(0, round(min(h['cx'] for h in row)))
        right = round(max(h['cx'] for h in row))
        top = max(0, round(staff['rows'][0] - 2.5 * space))
        band = bare[top:round(staff['rows'][-1] + 1.5 * space), left:right]
        if not band.size:
            continue
        kernel = np.ones((round(2.9 * space) | 1, 1), np.uint8)
        vertical = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)
        for a, b, w, h, _ in cv2.connectedComponentsWithStats(vertical)[2][1:]:
            if not (0.07 * space <= w < 0.44 * space and 3.2 * space < h < 4.6 * space):
                continue
            stem_x = left + int(a + w / 2)
            end = top + int(b)
            x = stem_x - 0.6 * space
            if x - left < 2.5 * space or right - x < 2.5 * space:
                continue
            nearby = [n for n in row if abs(n['cx'] - x) < 2 * space]
            if nearby and (len(nearby) != 1 or nearby[0].get('sign') != 1 or nearby[0]['stems']
                           or not nearby[0]['hollow'] or abs(nearby[0]['cx'] - x) > space):
                continue
            # A beam or a flag changes the duration. Require a clear stem tip.
            tip = bare[max(0, round(end - 0.2 * space)):round(end + 1.3 * space)]
            if any(np.count_nonzero(tip[:, round(stem_x + u * space):round(stem_x + v * space)]) > 0.1 * space**2
                   for u, v in ((-1.2, -0.33), (0.33, 1.2))):
                continue
            region = dict(cx=stem_x - 2 * space, cy=end + 3.5 * space)
            for sx, sy, width, height, fill in _openings(bare, region, space):
                if not (1.75 * space < stem_x - sx < 2.35 * space and 3.2 * space < sy - end < 4 * space
                        and 0.22 < width < 0.65 and 0.26 < height < 0.85 and fill > 0.6):
                    continue
                if not _sharp_strokes(bare, sx, sy, space):
                    continue
                place = round(2 * (staff['rows'][2] - sy) / space)
                if place not in pitches or (nearby and round(nearby[0]['place']) != place):
                    continue
                y = staff['rows'][2] - place * space / 2
                # The head must have a solid center on the left of the upstem.
                core = bare[round(y - 0.26 * space):round(y + 0.26 * space),
                            round(x - 0.32 * space):round(x + 0.32 * space)]
                if not core.size or (core != 0).mean() < 0.9:
                    continue
                note = dict(staff=i, staff_ref=staff, place=place, cx=x, cy=y, sign=1,
                            x0=round(x - 0.6 * space), x1=stem_x,
                            y0=round(y - 0.45 * space), y1=round(y + 0.45 * space),
                            hollow=False, hole=0., dot=False, flag_ink=[], ledgers=[],
                            stems=[dict(direction='up', x=stem_x, end=end, length=y - end)],
                            tails={'up': 0}, crisp_page=True)
                if nearby:
                    nearby[0].pop('chord_whole', None)
                    nearby[0].update(note)
                else:
                    heads.append(note)
                    row.append(note)
                break


def _lower_stem(bare, lower, space, *, width=.36):
    """Locate the short down stem when the scan followed the accidental instead."""
    x, y = lower['cx'], lower['cy']
    left, top = max(0, round(x - space)), max(0, round(y + 0.34 * space))
    area = bare[top:round(y + 1.8 * space), left:round(x - 0.08 * space)]
    if not area.size:
        return None
    for a, b, w, h, count in cv2.connectedComponentsWithStats(area)[2][1:].tolist():
        cx = left + a + w / 2
        if (0.2 * space <= x - cx <= 0.8 * space and b <= 0.15 * space
                and 0.5 * space < h and w < width * space and count >= 0.5 * w * h):
            return round(cx), top + b + h
    return None


def _outer_stem(bare, head, space, direction, *, reach=2.5):
    """Find a straight stem on the outside of the chord."""
    x, y = head['cx'], head['cy']
    step = -1 if direction == 'up' else 1
    start = round(y + step * space / 2)
    stop = round(y + step * space * 4)
    if min(start, stop) < 0 or x < space:
        return None
    left, right = sorted((round(x - step * space), round(x - step * 0.2 * space)))
    strip = bare[start:stop:step, left:right]
    if not strip.size:
        return None
    depth = round(space * reach)
    counts = np.count_nonzero(strip[:depth], axis=0)
    if counts.max() < 0.9 * depth:
        return None
    j = int(counts.argmax())
    end = start + step * int(np.flatnonzero(strip[:, j])[-1])
    return dict(direction=direction, x=left + j, end=end, length=abs(y - end), marks=[], beam_only=False)


def _separate_ledger_half(bare, staff, row, upper, lower):
    """Ignore a false stem on a low half note when the next chord has two voices."""
    space = staff['space']
    if (not (upper.get('y0') and upper.get('y1') and lower.get('y0'))
            or lower.get('sign') is None or lower['place'] > -5.5 or not upper.get('dot') or not lower.get('dot')
            or not all(n['hollow'] and n.get('tails') == {'up': 0}
                       and len(n.get('stems', ())) == 1 for n in (upper, lower))):
        return
    stem = lower['stems'][0]
    x, end = stem.get('x'), stem.get('end')
    if x is None or end is None:
        return
    other = upper['stems'][0]
    shared = (lower.get('sign') == 1 and lower.get('ledgers') and x == other.get('x')
              and end == other.get('end') and x > lower['cx'] + 0.45 * space)
    if shared:
        # A stem that stops at the upper head cannot join the two halves.
        gap = bare[round(upper['cy'] + 0.24 * space):round(lower['cy'] - 0.25 * space),
                   round(x - 0.2 * space):round(x + 0.2 * space)]
        if not gap.size or np.count_nonzero(~gap.any(axis=1)) < 0.30 * space:
            return
    else:
        if abs(x - lower['cx']) > 0.28 * space or not upper['y0'] - 0.18 * space <= end <= upper['cy']:
            return
        start, stop = round(upper['y1']), round(lower['y0'])
        gap = bare[start:stop, round(x - 0.25 * space):round(x + 0.25 * space)]
        if stop - start < 0.25 * space or not gap.size or gap.any(axis=1).mean() > 0.2:
            return
    # The same two voices continue with opposing stems.
    following = sorted((n for n in row if n['cx'] > lower['cx'] + space), key=lambda n: n['cx'])[:2]
    if (len(following) == 2 and following[1]['cx'] - following[0]['cx'] < (0.75 if shared else 0.45) * space
            and following[0]['cx'] - lower['cx'] < 12 * space
            and all(len(n.get('stems', ())) == 1 for n in following)
            and {n['stems'][0]['direction'] for n in following} == {'up', 'down'}):
        lower.update(stems=[], tails={}, half_stemless=True)


def _touching_melody(bare, staff, row):
    """Separate a quarter note with a natural from the open head below it."""
    space = staff['space']
    if space < 10 or not np.isfinite(space) or not row:
        return
    head = min(row, key=lambda n: n['cx'])
    if (head.get('sign') != 0 or not head['hollow'] or head.get('dot')
            or head.get('tails') != {'up': 0} or len(head.get('stems', ())) != 1
            or head.get('y1', 0) - head.get('y0', 0) < 1.48 * space
            or any(n is not head and n['cx'] - head['cx'] < 1.1 * space for n in row)):
        return
    stem, = head['stems']
    if stem.get('end') is None or abs(stem['x'] - head['cx']) > 0.3 * space:
        return
    # The center of the natural gives the pitch of the upper note.
    x, y = head['cx'], head['cy']
    left, top = max(0, round(x - 3.4 * space)), max(0, round(y - 2.5 * space))
    tile = bare[top:round(y + 1.3 * space), left:round(x - 0.95 * space)]
    if not tile.size:
        return
    for a, b, w, h, _ in cv2.connectedComponentsWithStats(tile)[2][1:].tolist():
        if not (0.65 * space < w < 1.45 * space and 2 * space < h < 3.2 * space
                and a and b and a + w < tile.shape[1] and b + h < tile.shape[0]):
            continue
        mid = staff['rows'][2]
        place = round(2 * (mid - (top + b + h / 2)) / space)
        cy = mid - place * space / 2
        if not 0.55 * space < y - cy < space or not 1.5 * space < cy - stem['end'] < 3.8 * space:
            continue
        # Require solid ink left of the stem and a wide opening one line below it.
        patch = bare[round(cy - 0.34 * space):round(cy + 0.34 * space),
                     round(stem['x'] - 0.6 * space):round(stem['x'] - 0.1 * space)]
        if not patch.size or patch.mean() < 0.63:
            continue
        if not any(0.8 < w < 1.5 and 0.27 < h < 0.76 and fill > 0.48 and abs(cx - x) < 0.32 * space
                   and 0.68 * space < yy - cy < 1.28 * space
                   for cx, yy, w, h, fill in _openings(bare, head, space)):
            continue
        head.update(sign=None, cy=cy + space, place=place - 2, stems=[], tails={}, y0=round(cy + 0.42 * space))
        return dict(staff=head['staff'], staff_ref=staff, place=place, sign=0, hollow=False, hole=0, dot=False,
                    cx=stem['x'] - 0.33 * space, cy=cy, x0=round(stem['x'] - 0.72 * space), x1=round(stem['x']),
                    y0=round(cy - 0.38 * space), y1=round(cy + 0.38 * space),
                    stems=[dict(stem, length=cy - stem['end'])], tails={'up': 0}, ledgers=[], flag_ink=[])


def _ledger_voices(bare, staff, row, head):
    """Check the ink when a ledger line connects two voices."""
    stems = head.get('stems') or ()
    if len(stems) != 1 or stems[0]['direction'] != 'up' or head['hollow'] or head.get('dot'):
        return
    place = round(head['place'])
    if abs(place) < 6 or place % 2 or any(head.get('tails', {}).values()):
        return
    space = staff['space']
    x, y = head['cx'], staff['rows'][2] - place * space / 2

    if (x < space or x + 2 * space > bare.shape[1] or y < space or y + space > bare.shape[0]
            or stems[0].get('end') is None or stems[0]['end'] > y - 1.5 * space
            or not {'x0', 'y0', 'x1', 'y1'} <= head.keys()):
        return

    def ink(cx, top, bottom):
        x0, x1 = round(cx - 0.26 * space), round(cx + 0.26 * space)
        y0, y1 = round(y + top * space), round(y + bottom * space)
        return bare[y0:y1, x0:x1].mean()

    for other in row:
        dx = (other['cx'] - x) / space
        if (not 0.2 < dx < 1.35 or other['hollow'] or other.get('sign') is not None
                or other.get('dot') or any(other.get('tails', {}).values())):
            continue
        sides = {s['direction']: s for s in (other.get('stems') or ())}
        down = sides.get('down')
        if not down or down.get('end') is None or down['end'] < y + 1.6 * space:
            continue
        if (place > 0 and head['sign'] == 0 and round(other['place']) == place
                and dx > 0.62 and 'up' not in sides):
            # A second has one head on each side of the stems. Only the right head is on the line.
            if ink(x, -0.76, -0.39) < 0.75 or ink(other['cx'], -0.27, 0.26) < 0.75:
                continue
            if ink(x, 0.17, 0.43) > 0.18:
                continue
            _raise_note(head, staff, place + 1)
            head.update(sign=None, stems=[dict(stems[0], length=head['cy'] - stems[0]['end'])])
            other['sign'] = 0
            return
        if (place < 0 and head['sign'] == 1 and round(other['place']) == place + 2 and dx < 0.76 and 'up' in sides
                and down.get('x') is not None and 0.3 * space < other['cx'] - down['x'] < 0.85 * space
                and abs(head['cy'] - y) < 0.35 * space):
            # The reader can follow the ledger line to the sharp and take the upper stem twice.
            if ink(other['cx'], -0.21, 0.28) < 0.8:
                continue
            _raise_note(head, staff, place)
            shift = round(other['cx'] - x)
            head.update(cx=other['cx'], x0=head['x0'] + shift, x1=head['x1'] + shift,
                        stems=[dict(down, length=down['end'] - y)], tails={'down': 0})
            other.update(stems=[sides['up']], tails={'up': 0})
            return


def _short_lower_flag(bare, row, upper, lower, space):
    """Find the lower flag when it touches a letter below two eighth notes."""
    up = upper['stems'][0]
    if (up['direction'] != 'up' or upper.get('sign') is None or lower.get('sign') is None
            or not any(m.get('right') and m.get('far', 0) >= 0.7 for m in up.get('marks', ()))):
        return
    x, y = lower['cx'], lower['cy']
    # Check the next two stems to confirm the two voices.
    following = [n for n in row if space < n['cx'] - x < 6 * space]
    if len(following) < 2:
        return
    pair = sorted(sorted(following, key=lambda n: n['cx'])[:2], key=lambda n: n['cy'])
    if (abs(pair[1]['cx'] - pair[0]['cx']) > 0.65 * space
            or any(n.get('tails') != {side: 1} for n, side in zip(pair, ('up', 'down')))):
        return
    top, bottom = round(y + 0.45 * space), round(y + 1.25 * space)
    left, right = round(x - 0.75 * space), round(x - 0.2 * space)
    if left < 0 or top < 0 or bottom >= bare.shape[0] or x + space >= bare.shape[1]:
        return
    stems = np.flatnonzero(bare[top:bottom, left:right].all(axis=0))
    if len(stems) < 0.1 * space:
        return
    # The flag curves up to the right. Require a clear gap between the flag and the notehead.
    gap = bare[round(y + 0.6 * space):round(y + 0.85 * space), round(x + 0.1 * space):round(x + 0.5 * space)]
    xs = np.arange(round(x - 0.2 * space), round(x + 0.85 * space))
    ys = np.rint(y + 1.3 * space - 0.65 * np.maximum(0, xs - x)).astype(int)
    if (not gap.size or gap.mean() > 0.12 or ys.max() + 1 >= bare.shape[0]
            or (bare[ys - 1, xs] | bare[ys, xs] | bare[ys + 1, xs]).mean() < 0.9):
        return
    return dict(direction='down', x=left + round(float(stems.mean())), end=bottom,
                length=bottom - y, marks=[], beam_only=False)


def _clipped_upstem(bare, staff, row, upper, lower):
    """Check a third at the cut edge of a staff after a dotted half note in each voice."""
    space = staff['space']
    edge = staff.get('x1')
    if (not edge or staff.get('end_bar') or upper['hollow'] or upper.get('dot') or upper.get('sign') is None
            or any(n.get('tails') != {'down': 0} or not 0 <= edge - n.get('x1', 0) < 0.25 * space
                   or not 0.25 * space < edge - n['cx'] < 0.8 * space for n in (upper, lower))):
        return
    previous = [n for n in row if n['cx'] < upper['cx'] - space]
    if len(previous) < 2:
        return
    x = max(n['cx'] for n in previous)
    pair = [n for n in previous if x - n['cx'] < 0.5 * space]
    if (len(pair) != 2 or not all(n['hollow'] and n.get('dot') for n in pair)
            or {d for n in pair for d in n.get('tails', {})} != {'up', 'down'}):
        return
    # A common downstem must connect the two noteheads.
    a, b = upper.get('y1'), lower.get('y0')
    if a is None or b is None or b - a < 0.15 * space:
        return
    gap = bare[round(a):round(b), max(0, round(upper['cx'] - space)):round(upper['cx'])]
    if gap.size and np.count_nonzero(~gap.any(axis=1)) >= 0.1 * space:
        length = round(2.5 * space)
        return dict(direction='up', x=round(edge), end=round(upper['cy'] - length), length=length,
                    marks=[], beam_only=False, lost=True)


def _signed_thirds(bare, staff, row):
    """Assign the two outer stems to the two notes of a third."""
    space = staff['space']
    if space < 10 or not np.isfinite(space):
        return
    for head in row:
        if head.get('sign') is None:
            continue
        _ledger_voices(bare, staff, row, head)
        pair = [n for n in row if abs(n['cx'] - head['cx']) < 0.45 * space]
        if len(pair) != 2:
            continue
        upper, lower = sorted(pair, key=lambda n: -n['place'])
        if round(upper['place']) - round(lower['place']) in (3, 4):
            _separate_ledger_half(bare, staff, row, upper, lower)
        if (round(upper['place']) - round(lower['place']) != 2
                or upper['hollow'] != lower['hollow'] or bool(upper.get('dot')) != bool(lower.get('dot'))):
            continue
        flagged = any(any(h.get('tails', {}).values()) for h in pair)
        if len(lower.get('stems', ())) != 1:
            continue
        second = lower['stems'][0]
        stems = {s['direction']: s for s in upper.get('stems', ())}
        first = stems.get(second['direction'])
        if not first or (second['direction'] == 'down' and 'up' in stems):
            continue
        if (any(s.get('x') is None or s.get('end') is None for s in (first, second))
                or abs(first['x'] - second['x']) > 0.22 * space):
            continue
        ends = abs(first['end'] - second['end'])
        if ends > 0.2 * space:
            # The lower head can reach the end of the search area before the tip of a shared upstem.
            if (flagged or first['direction'] != 'up' or upper['hollow'] or ends > space
                    or any(n.get('sign') is None for n in pair) or first['end'] > second['end']):
                continue
            down = _outer_stem(bare, lower, space, 'down', reach=1.8)
            if down and _outer_stem(bare, upper, space, 'up'):
                lower.update(stems=[down], tails={'down': 0})
            continue
        if flagged:
            # A slur can hide the lower flag. Require a separate flag on each stem.
            if upper['hollow'] or any(n.get('tails') != {first['direction']: 1} for n in pair):
                continue
            up = beams._flag(bare, upper['cx'], upper['cy'], space, True, 1)
            down = beams._flag(bare, lower['cx'], lower['cy'], space, False, 1)
            if not up and first['direction'] == 'up' and len(upper['stems']) == 1:
                down = _short_lower_flag(bare, row, upper, lower, space)
                up = first
            if up and down:
                upper.update(stems=[up], tails={'up': 1})
                lower.update(stems=[down], tails={'down': 1})
            continue
        # One head can take both stems. The other can take the wrong stem.
        up = stems.get('up') or _outer_stem(bare, upper, space, 'up')
        down = stems.get('down') or _outer_stem(bare, lower, space, 'down')
        if (not down and not upper['hollow'] and first['direction'] == 'up'
                and all(n.get('sign') is not None for n in pair) and _outer_stem(bare, upper, space, 'up')):
            down = _outer_stem(bare, lower, space, 'down', reach=1.8)
        if (not down and first.get('orphan_symnet') and lower.get('sign') is not None
                and not upper['hollow'] and _outer_stem(bare, upper, space, 'up', reach=1.8)):
            if segment := _lower_stem(bare, lower, space, width=.42):
                down = dict(direction='down', x=segment[0], end=segment[1], marks=[], beam_only=False)
        # A cut edge can shorten both stems in the final third.
        edge = staff.get('x1')
        if (not down and edge and not staff.get('end_bar') and not upper['hollow']
                and lower.get('sign') is not None and first['direction'] == 'up'
                and all(0 <= edge - n.get('x1', 0) < .25 * space and .25 * space < edge - n['cx'] < .8 * space
                        for n in pair)):
            down = _outer_stem(bare, lower, space, 'down', reach=1.8)
        if down and not up:
            up = _clipped_upstem(bare, staff, row, upper, lower)
        if not up or not down or any(s.get('x') is None or s.get('end') is None for s in (up, down)):
            continue
        if not 0.15 * space < up['x'] - upper['cx'] < space or upper['cy'] - up['end'] < 1.5 * space:
            continue
        x, end = down['x'], down['end']
        if end < lower['cy'] + 0.8 * space:
            segment = _lower_stem(bare, lower, space)
            if segment is None:
                continue
            x, end = segment
        if not 0.12 * space < lower['cx'] - x < space:
            continue
        upper.update(stems=[up], tails={'up': 0})
        lower.update(stems=[dict(down, x=x, end=end, length=end - lower['cy'])], tails={'down': 0})


def _flat_enclosures(bare, row, space):
    """Find false half notes between a flat and the stem of its filled note."""
    filled = [n for n in row if n.get('sign') == -1 and not n['hollow'] and len(n.get('stems', ())) == 1
              and n['stems'][0]['direction'] == 'up']
    if not filled:
        return
    for part in row:
        if (not part['hollow'] or part.get('sign') is not None or len(part.get('stems', ())) != 1
                or part['stems'][0]['direction'] != 'up' or part.get('x1', 0) - part.get('x0', 0) < 1.6 * space):
            continue
        stem = part['stems'][0]
        for note in filled:
            other = note['stems'][0]
            if (not 0.28 * space < note['cx'] - part['cx'] < 0.93 * space
                    or not 0.35 * space < note['cy'] - part['cy'] < 0.85 * space
                    or any(stem.get(k) is None or other.get(k) is None
                           or abs(stem[k] - other[k]) > 0.2 * space for k in ('x', 'end'))):
                continue
            # The area between two staff lines is wider than a half note.
            if any(abs(x - part['cx']) < 0.2 * space and abs(y - part['cy']) < 0.2 * space
                   and 1.45 < w < 2.4 and 0.6 < h < 1 and fill > 0.55
                   for x, y, w, h, fill in _openings(bare, part, space)):
                yield part
                break


def _cue_arrows(bare, row, space):
    """Exclude an arrow that points from a letter above the staff to a written cue."""
    for tip in row:
        if (not tip.get('crisp_page') or tip['hollow'] or tip.get('sign') is not None
                or tip.get('tails') != {'up': 0} or len(tip.get('stems', ())) != 1
                or tip.get('x1', 0) - tip.get('x0', 0) > 0.85 * space):
            continue
        x, y = tip['cx'], tip['cy']
        stem, = tip['stems']
        if 'end' not in stem or not 0.5 * space < y - stem['end'] < 1.8 * space:
            continue
        # The cue has no stem. It sits directly below the printed melody.
        nearby = [n for n in row if 0.9 * space < x - n['cx'] < 2 * space]
        if not (any(n['hollow'] and not n.get('stems') and 0.6 * space < n['cy'] - y < 1.8 * space
                    for n in nearby)
                and any(not n['hollow'] and abs(n['cy'] - y) < 0.3 * space and n.get('tails') == {'up': 0}
                        for n in nearby)):
            continue
        left, top = max(0, round(x - space)), max(0, round(y - 7 * space))
        patch = bare[top:round(y + 1.6 * space), left:round(x + 2.4 * space)]
        if not patch.size:
            continue
        _, labels, boxes, _ = cv2.connectedComponentsWithStats(patch)
        for j, (a, b, w, h, area) in enumerate(boxes[1:], 1):
            if (not 4.5 * space < h < 7 * space or not 1.1 * space < w < 2.3 * space
                    or not 0.3 * space < top + b + h - y < 1.1 * space
                    or not 0.12 < area / (w * h) < 0.32 or not left + a < x < left + a + w):
                continue
            # The shaft curves to the right. Both ends lie to the left of the arc.
            curve = labels[b:b + h, a:a + w] == j
            xs = np.nonzero(curve[h // 3:2 * h // 3])[1]
            if (len(xs) and xs.mean() > 0.70 * w and curve[:h // 6, :w // 3].any()
                    and curve[-h // 6:, :w // 3].any()):
                yield tip
                break


def _slur_over_natural(bare, row, space):
    """Find a slur that meets a staff line above a natural."""
    for note in row:
        if (note.get('sign') != 0 or note['hollow'] or len(note.get('stems', ())) != 1
                or note['stems'][0]['direction'] != 'up'):
            continue
        for part in row:
            if (not part['hollow'] or part.get('sign') is not None or part.get('dot')
                    or len(part.get('stems', ())) != 1 or any(part.get('tails', {}).values())
                    or not 0.5 * space < note['cx'] - part['cx'] < 1.3 * space
                    or not 0.9 * space < note['cy'] - part['cy'] < 1.6 * space
                    or part.get('x1', 0) - part.get('x0', 0) < 1.6 * space):
                continue
            stem = part['stems'][0]
            # The right stroke of the natural goes through the middle of the apparent notehead.
            if (stem['direction'] != 'down' or stem.get('x') is None or stem.get('end') is None
                    or abs(stem['x'] - part['cx']) > 0.3 * space
                    or not 0.6 * space < stem['end'] - note['cy'] < 1.6 * space):
                continue
            holes = list(_openings(bare, part, space))
            if (any(abs(x - part['cx']) < 0.2 * space and abs(y - part['cy']) < 0.2 * space
                    and 0.65 < w < 1.25 and 0.12 < h < 0.4 for x, y, w, h, _ in holes)
                    and any(0 < stem['x'] - x < 0.4 * space and abs(y - note['cy']) < 0.4 * space
                            and 0.08 < w < 0.4 and 0.06 < h < 0.45 for x, y, w, h, _ in holes)):
                yield part


def _signed_heads(staves, heads):
    """Count one note when the two sides of a signed head share a stem."""
    groups = {}
    for h in heads:
        if len(h.get('stems', ())) == 1:
            groups.setdefault((h['staff'], round(h['place'])), []).append(h)
    drop = set()
    for (index, place), group in groups.items():
        space = staves[index]['space']
        for head in group:
            sign = head.get('sign')
            if sign is None or id(head) in drop:
                continue
            stem = head['stems'][0]
            if stem.get('x') is None or stem.get('end') is None:
                continue
            for other in group:
                if (head is other or id(other) in drop or other.get('sign') not in (None, sign)
                        or abs(head['cx'] - other['cx']) > space):
                    continue
                second = other['stems'][0]
                if second.get('x') is None or second.get('end') is None:
                    continue
                if stem['direction'] != second['direction']:
                    # A lyric under a ledger line can supply a false down stem.
                    if (place < -5 and stem['direction'] == 'up' and other.get('sign') == sign
                            and head['hollow'] and other['hollow']
                            and abs(head['cx'] - other['cx']) < 0.45 * space
                            and head['cy'] - stem['end'] > 2 * space
                            and 0 < second['end'] - other['cy'] < space):
                        drop.add(id(other))
                    continue
                if (abs(stem['x'] - second['x']) <= 0.25 * space
                        and abs(stem['end'] - second['end']) <= 0.25 * space):
                    drop.add(id(other))
    if drop:
        heads[:] = [h for h in heads if id(h) not in drop]


def _rest_naturals(bare: np.ndarray, notes: list[dict], rests: list[dict], space: float) -> None:
    """Reject a natural on a sixteenth rest when the scan has no upright stroke."""
    for rest in rests:
        if (rest.get('kind') != '16th' or not rest.get('neural') or rest.get('prob', 0) < 0.98
                or not {'x0', 'x1', 'top', 'bottom'} <= rest.keys()):
            continue
        for note in notes:
            if note.get('sign') != 0 or note['staff'] != rest['staff']:
                continue
            scores = (note.get('notenet') or {}).get('acc')
            if scores is None or np.argmax(scores) != 3:
                continue
            x, y = int(note['x0']), int(note['cy'])
            if (not 0 <= x - rest['x1'] <= 0.65 * space
                    or not rest['top'] <= y <= rest['bottom']):
                continue
            region = bare[max(0, y-round(1.5 * space)):y+round(1.5 * space), max(0, int(rest['x0'])):x]
            upright = np.ones((round(0.9 * space), 1), np.uint8)
            if not region.size or not region.any():
                continue
            strokes = cv2.morphologyEx(region, cv2.MORPH_OPEN, upright, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if not strokes.any():
                note['sign'] = None


def recover(layers: dict, heads: list[dict], bars: dict | None = None,
            graces: list[dict] | None = None, rests: list[dict] | None = None) -> None:
    """Check the printed accidentals before pitch calculation."""
    if graces is not None:
        scan_graces.recover(layers, heads, graces, bars=bars, rests=rests)
    if layers.get('_handwritten_page'):
        _hand_naturals(layers['bare'], layers['staves'], heads)
    sign_pairs.resolve(layers, heads)
    bare, staves = layers['bare'], layers['staves']
    for st, staff in enumerate(staves):
        if staff['space'] < 10 or not np.isfinite(staff['space']):
            continue
        own = [h for h in heads if h['staff'] == st]
        if rests:
            _rest_naturals(bare, own, rests, staff['space'])
        for note in own:
            if note.get('thin'):
                _accented_sharp(bare, note, staff, own)
        for note in list(_unprinted_sharps(bare, own, staff['space'], (bars or {}).get(st, ()))):
            note['sign'] = None
        _flat_chords(layers, own, staff)
        heads.extend(_flat_halves(bare, staff, own, (bars or {}).get(st, ())))
        _inner_sharp(bare, staff, own)
        _chord_sharps(bare, staff, own, heads)
        for extra in _repeat_natural(layers, own, staff):
            heads.append(extra)
            own.append(extra)
    for note in heads[:]:
        staff = staves[note['staff']]
        space = staff['space']
        if space < 10 or not np.isfinite(space):
            continue
        if (note.get('sign') in (-1, 1) and not note.get('parentheses')
                and _staff_line_natural(bare, note, staff)):
            note['sign'] = 0
            continue
        if (note.get('sign') == 1 and note['hollow'] and not note.get('crisp_page')
                and _tapered_flat(bare, note, staff)):
            note['sign'] = -1
            _split_half_notes(layers, note, heads, staff)
            continue
        if note.get('sign') == 1 and _joined_natural(bare, note, space):
            note.update(sign=0, parentheses=True)
            continue
        if note.get('sign') == 1 and (
                (note['hollow'] and _plain_breve(bare, note['cx'], note['cy'], space))
                or _bar_before_note(bare, staff, note) or _empty_sharp(layers, note, space)):
            note['sign'] = None
            continue
        if note.get('sign') == -1:
            if _meter_flat(bare, note, space, (bars or {}).get(note['staff'], ())):
                note['sign'] = None
                continue
            _check_flat(layers, note, space)
            if note['sign'] is None:
                continue
        if note.get('sign') == 0 and not note.get('parentheses'):
            if note['hollow'] and not note['stems'] and _touching_flat(bare, note, space):
                note['sign'] = -1
                continue
            _caution(bare, note, staff, heads)
        if note.get('sign') is not None or note.get('crisp_page'):
            continue
        if (sharp := _sloped_sharp(bare, note, staff)) is not None:
            # A staff line through an ison cue can form the same three openings.
            if any(cue.get('staff') == note['staff'] and abs(cue['cx'] - sharp) < 0.5 * space
                   and abs(cue['cy'] - note['cy']) < 0.45 * space for cue in layers.get('ocr_breves', ())):
                note['preceding_breve'] = True
                continue
            note['sign'] = 1
            _sharp_gap(heads, note, sharp, space)
            continue
        if not note.get('stems'):
            continue
        lower = _lower_second(bare, note, space, heads)
        if lower:
            heads.append(lower)
            continue
        if _natural_before_note(bare, note, staff, heads):
            note['sign'] = 0
        elif abs(note['place']) >= 5.5 and note['hollow'] and note.get('ledgers') and _tilted_ledger_sharp(bare, note, space):
            note['sign'] = 1
        elif abs(note['place']) >= 5.5 and not note['hollow'] and _ledger_sharp(layers, note, space):
            note['sign'] = 1

    _printed_sharp_quarters(layers, heads)
    sign_consensus.recover(layers, heads)
    sign_consensus.isolated(layers, heads, bars or {}, graces or [])
    _angled_naturals(layers, heads)
    sign_consensus.parallel(layers, heads)
    sign_consensus.repeated(layers, heads)
    cautionary.recover(layers, heads)
    if layers.get('_handwritten_page'):
        _cancel_sharps(bare, staves, heads, bars or {})
    _ledger_naturals(layers, heads)
    _signed_heads(staves, heads)
    for i, staff in enumerate(staves):
        row = [n for n in heads if n['staff'] == i]
        if staff['space'] >= 10 and np.isfinite(staff['space']):
            enclosures = {id(n) for n in _flat_enclosures(bare, row, staff['space'])}
            enclosures.update(id(n) for n in _slur_over_natural(bare, row, staff['space']))
            enclosures.update(id(n) for n in _cue_arrows(bare, row, staff['space']))
            if enclosures:
                heads[:] = [h for h in heads if id(h) not in enclosures]
                row = [h for h in row if id(h) not in enclosures]
            heads.extend(_sharp_after_dot(bare, staff, row, (bars or {}).get(i, ())))
            _sharp_in_second(bare, staff, row)
            _displaced_flat(bare, staff, row)
            heads.extend(_octave_flats(bare, staff, row))
            heads.extend(_line_flats(layers, staff, i, row))
            heads.extend(_line_sharps(layers, staff, i, row))
        _signed_thirds(bare, staff, row)
        if layers.get('_handwritten_page'):
            _displaced_thirds(bare, row, staff['space'])
            fragments = {id(h) for h in _sign_fragments(row, staff['space'], (bars or {}).get(i, ()))}
            for note in row:
                if part := _shared_quarter(bare, row, note, staff['space'], (bars or {}).get(i, ())):
                    fragments.add(id(part))
            if np.isfinite(staff['space']) and staff['space'] >= 12:
                fragments.update(id(h) for h in _broken_hand_signs(
                    bare, row, staff['space'], (bars or {}).get(i, ())))
            fragments.update(id(h) for h in _signed_overlaps(bare, row, staff['space']))
            if layers.get('strokes'):
                fragments.update(id(h) for h in _merged_flats(layers['strokes'], staff, row))
            fragments.update(id(h) for h in _lyrics_below_half(bare, staff, row, (bars or {}).get(i, ())))
            fragments.update(id(h) for h in _slur_under_chord(row, (bars or {}).get(i, ()), staff['space']))
            fragments.update(id(h) for h in _extra_flat_attacks(bare, row, staff['space'], (bars or {}).get(i, ())))
            fragments.update(id(h) for h in _flat_strokes(bare, row, staff['space'], (bars or {}).get(i, ())))
            if fragments:
                heads[:] = [h for h in heads if id(h) not in fragments]
                row = [n for n in row if id(n) not in fragments]
            edges = (bars or {}).get(i, ())
            _dotted_flats(bare, row, staff['space'], edges)
            if np.isfinite(staff['space']) and staff['space'] >= 10:
                _flat_on_shared_stem(bare, row, staff['space'])
            if not edges and not staff.get('number', 0):
                melody = _touching_melody(bare, staff, row)
                if melody is not None:
                    heads.append(melody)
            heads.extend(_ledger_thirds(bare, staff, row, edges))
            heads.extend(scan_fragments.missing_notes(layers, staff, row, edges, heads))


def _ledger_thirds(bare, staff, row, edges):
    """Separate two ascending thirds when the ledger line joins the heads of a chord."""
    space = staff['space']
    mid = staff['rows'][2]
    if not np.isfinite(space) or space < 10 or mid < space or mid + 5.5 * space >= len(bare):
        return

    def stem(x, place, direction):
        y = mid - place * space / 2
        step = 1 if direction == 'down' else -1
        start = round(y + step * 0.35 * space)
        left = round(x - (0.95 if step > 0 else -0.16) * space)
        strip = bare[start:start + step * round(2.46 * space):step, left:left + round(0.79 * space)]
        # A detached stem can stop just before the ledger line.
        required = (0.72 if step > 0 else 1.05) * space
        best = None
        for j in range(strip.shape[1]):
            edges = np.flatnonzero(np.diff(np.r_[0, strip[:, j], 0]))
            for a, z in zip(edges[::2], edges[1::2]):
                if a < 0.72 * space and z - a >= required:
                    end = start + step * int(z - 1)
                    required = z - a
                    best = dict(direction=direction, x=left + j, end=end,
                                length=abs(y - end), marks=[], beam_only=False)
        return best

    def open_head(x, place):
        y = mid - place * space / 2
        strip = bare[round(y - 0.28 * space):round(y + 0.28 * space)]
        center = strip[:, round(x - 0.21 * space):round(x + 0.21 * space)]
        left = strip[:, round(x - 0.75 * space):round(x - 0.28 * space)]
        right = strip[:, round(x + 0.28 * space):round(x + 0.75 * space)]
        return center.mean() < 0.26 and min(left.mean(0).max(), right.mean(0).max()) > 0.55

    def prefix(note):
        x = note['cx']
        return bare[round(mid + 3.25 * space):round(mid + 4.2 * space),
                    round(x - 2.2 * space):round(x - 0.8 * space)].mean()

    for start, stop in zip(edges, edges[1:]):
        notes = sorted((n for n in row if start < n['cx'] < stop), key=lambda n: n['cx'])
        if len(notes) != 3 or any(not n.get('from_handdet') or n.get('hollow') or n.get('dot')
                                  or 'y0' not in n or 'y1' not in n for n in notes):
            continue
        a, b, c = notes
        if ([round(n['place']) for n in notes] != [-6, -5, -7] or c.get('sign') != 0
                or a.get('sign') is not None or b.get('sign') is not None
                or a.get('tails') != b.get('tails') or b.get('tails') != {'down': 0} or c.get('tails') != {'up': 0}
                or not all(2.8 * space < v['cx'] - u['cx'] < 5 * space for u, v in zip(notes, notes[1:]))):
            continue
        # The natural belongs to the first third. Check the ink below the ledger line in both gaps.
        if (a['cx'] < space or c['cx'] + space > bare.shape[1] or prefix(b) < 0.12 or prefix(c) > 0.09
                or not open_head(c['cx'], -4) or not open_head(c['cx'], -6)):
            continue
        parts = [(n, stem(n['cx'], high, 'up'), stem(n['cx'], low, 'down'), high, low)
                 for n, high, low in ((a, -6, -6), (b, -5, -7), (c, -4, -6))]
        if not all(up and down for n, up, down, high, low in parts):
            continue
        for note, up, down, high, low in parts:
            if high == low:
                note.update(stems=[up, down], tails={'up': 0, 'down': 0})
                continue
            note.update(hollow=note is c, sign=None, stems=[up], tails={'up': 0})
            _raise_note(note, staff, high)
            lower = dict(note, sign=0 if note is b else None, stems=[down], tails={'down': 0})
            _raise_note(lower, staff, low)
            yield lower


def _lyrics_below_half(bare, staff, row, edges):
    """Check for a capital letter on the last line below a dotted half note."""
    space = staff['space']
    for note in row:
        if (not note.get('dot') or not note.get('hollow') or note['place'] < 4
                or len(note['stems']) != 1 or note['stems'][0]['direction'] != 'down'):
            continue
        x = note['cx']
        left = max((edge for edge in edges if edge < x), default=None)
        right = min((edge for edge in edges if x < edge), default=None)
        if left is None or right is None:
            continue
        others = [n for n in row if n is not note and left < n['cx'] < right]
        if len(others) != 1:
            continue
        part, = others
        if (not -5 < part['place'] < -4 or part.get('sign') is not None or part.get('hollow')
                or part.get('dot') or not 0 < x - part['cx'] < 1.5 * space
                or len(part['stems']) != 1 or part['stems'][0]['direction'] != 'down'
                or part['stems'][0]['length'] > 2.3 * space or any(part.get('tails', {}).values())):
            continue
        # The bottom of each letter must reach the same baseline as the short stroke.
        start = round(staff['rows'][-1] + .15 * space)
        col = round(left)
        crop = bare[start:start + round(3 * space), col:round(min(right, x + 7 * space))]
        if not crop.size:
            continue
        stats = cv2.connectedComponentsWithStats(crop.astype(np.uint8))[2][1:]
        letters = [(a + col, w) for a, b, w, h, _ in stats if .5 * space < w < 2 * space
                   and .75 * space < h < 2.5 * space
                   and abs(start + b + h - part['stems'][0]['end']) < .35 * space]
        if len(letters) >= 3 and any(a < part['cx'] < a + w for a, w in letters):
            yield part


def _slur_under_chord(row, edges, space):
    """Find a short arc below the first chord of a passage in quarter notes."""
    for left, right in zip(edges, edges[1:]):
        notes = [n for n in row if left < n['cx'] < right]
        for arc in notes:
            if (not arc.get('from_handdet') or arc.get('sign') is not None or arc.get('hollow')
                    or arc.get('tails') != {'up': 0} or abs(arc['place'] + 4) > 0.35
                    or len(arc.get('stems', ())) != 1):
                continue
            stem = arc['stems'][0]
            if not stem.get('handdet_stem') or not 0 < arc['cy'] - stem['end'] < 1.5 * space:
                continue
            # The arc can look like a note with an upstem. Both voices already fill the bar.
            others = sorted((n for n in notes if n is not arc), key=lambda n: n['cx'])
            if (not any(n.get('sign') is not None and n['cx'] > arc['cx'] for n in others)
                    or any(n.get('dot') or n.get('hollow') or not n.get('tails')
                           or any(n['tails'].values()) for n in others)):
                continue
            chords = []
            for n in others:
                if not chords or n['cx'] - chords[-1][0]['cx'] > 0.6 * space:
                    chords.append([])
                chords[-1].append(n)
            if len(chords) != 4 or any(sorted(t for n in chord for t in n['tails']) != ['down', 'up']
                                       for chord in chords):
                continue
            start = chords[0]
            if (len(start) == 2 and 0.7 * space < arc['cx'] - start[-1]['cx'] < 1.8 * space
                    and chords[1][0]['cx'] - arc['cx'] > 1.4 * space
                    and arc['cy'] - max(n['cy'] for n in start) > 1.8 * space):
                yield arc


def _displaced_thirds(bare, row, space):
    """Check a detached downstem below a signed third when both heads use the same upstem."""
    for low in row:
        if low.get('sign') is None or low.get('tails') != {'up': 0} or len(low['stems']) != 1:
            continue
        x, y = low['cx'], low['cy']
        nearby = [n for n in row if n is not low and abs(n['cx'] - x) < space]
        if len(nearby) != 1:
            continue
        high, = nearby
        if (not 0.35 * space < x - high['cx'] < 0.95 * space
                or round(high['place']) - round(low['place']) != 2 or high['hollow'] != low['hollow']
                or high.get('dot') != low.get('dot') or high.get('tails') not in ({'up': 0}, {'up': 0, 'down': 0})):
            continue
        stems = {s['direction']: s for s in high['stems']}
        up = stems.get('up')
        if (not up or any(up.get(k) is None or up[k] != low['stems'][0].get(k) for k in ('x', 'end'))
                or not 0.3 * space < up['x'] - high['cx'] < space or high['cy'] - up['end'] < 2 * space):
            continue
        # A displaced head can put the downstem more than one space to the left of its center.
        left = max(0, round(x - 1.35 * space))
        top = max(0, round(y + 0.5 * space))
        box = bare[top:round(y + 3 * space), left:round(x - 0.6 * space)]
        if not box.size:
            continue
        lines = [(left + a + w // 2, top + b + h)
                 for a, b, w, h, size in cv2.connectedComponentsWithStats(box)[2][1:].tolist()
                 if a and a + w < box.shape[1] and b < 0.45 * space and h > 1.55 * space
                 and w < 0.48 * space and size > 0.5 * w * h]
        if len(lines) != 1:
            continue
        shaft, end = lines[0]
        if not 0.8 * space < up['x'] - shaft < 1.8 * space:
            continue
        down = stems.get('down')
        if down and (down.get('x') is None or abs(down['x'] - shaft) > 0.2 * space):
            continue
        if not down:
            down = dict(direction='down', x=shaft, end=end, length=end - y, marks=[], beam_only=False)
        high.update(stems=[up], tails={'up': 0})
        low.update(stems=[down], tails={'down': 0})


def _split_upper_head(bare, row, note, space):
    """Check whether a second detector gave the upper head the stem of the lower note."""
    if (note.get('sign') is None or note.get('tails') != {'down': 0} or note.get('hollow')
            or note.get('dot') or len(note.get('stems', ())) != 1):
        return None
    x, y = note['cx'], note['cy']
    if note.get('sign') == -1 and not note.get('from_handdet') and space >= 10:
        # A long handwritten head can touch the lower stem. Look for an independent stem at its right end.
        nearby = [h for h in row if h is not note and abs(h['cx'] - x) < 1.35 * space]
        down = note['stems'][0]
        pair = [h for h in nearby if not h.get('hollow') and not h.get('dot') and h.get('sign') is None
                and h.get('tails') == {'down': 0} and len(h.get('stems', ())) == 1
                and h['stems'][0].get('x') == down.get('x') and h['stems'][0].get('end') == down.get('end')
                and 0 < h['cx'] - x < 0.75 * space and 0.8 * space < h['cy'] - y < 1.25 * space]
        if len(pair) == 1 and len(nearby) <= 2:
            low = pair[0]
            up = _outer_stem(bare, dict(note, cx=x + 0.25 * space), space, 'up', reach=1.75)
            if (up and up['x'] > low['cx'] + 0.2 * space
                    and _outer_stem(bare, low, space, 'down', reach=0.75)):
                other = next((n for n in nearby if n is not low), None)
                if other is None or (other.get('from_handdet') and other.get('tails') == {'up': 0}
                                     and other.get('sign') is None and not other.get('hollow')
                                     and abs(other['cy'] - y) < 0.2 * space
                                     and abs(other['cx'] - up['x']) < 0.4 * space):
                    note.update(stems=[up], tails={'up': 0})
                    return other
    others = [n for n in row if n is not note and abs(n['cx'] - x) < 0.55 * space]
    if len(others) != 2 or any(n.get('hollow') or n.get('dot') or n.get('sign') is not None
                               or len(n.get('stems', ())) != 1 for n in others):
        return None
    upper, lower = sorted(others, key=lambda n: n['cy'])
    if (upper.get('tails') != {'up': 0} or not upper['stems'][0].get('orphan_symnet')
            or lower.get('tails') != {'down': 0} or abs(upper['cy'] - y) > 0.25 * space
            or not 0.8 * space < lower['cy'] - y < 1.7 * space):
        return None
    down, other = note['stems'][0], lower['stems'][0]
    if (abs(down['end'] - other['end']) > 0.3 * space or abs(down['x'] - other['x']) > 0.5 * space
            or not _outer_stem(bare, lower, space, 'down', reach=1.4)):
        return None
    # Check the upstem above the head. A small gap can separate the two.
    stem = upper['stems'][0]
    if not x < stem['x'] < x + 1.3 * space or y < 2.5 * space:
        return None
    strip = bare[round(y - 2.4 * space):round(y - space),
                 round(stem['x'] - 0.2 * space):round(stem['x'] + 0.2 * space)]
    if strip.size and np.count_nonzero(strip, axis=0).max() >= 1.2 * space:
        note.update(stems=upper['stems'], tails=upper['tails'])
        return upper
    return None


def _shared_quarter(bare, row, note, space, edges):
    """Check the two stems of a quarter note with a sharp after a written unison."""
    if (note.get('sign') != 1 or note['hollow'] or note.get('dot') or note.get('tails') != {'down': 0}
            or len(note['stems']) != 1 or space < 10):
        return None
    x, y = note['cx'], note['cy']
    previous = max((h for h in row if h['cx'] < x - space), key=lambda h: h['cx'], default=None)
    if (not previous or previous.get('tails') != {'up': 0, 'down': 0}
            or previous.get('dot') or previous['hollow'] or not 2 * space < x - previous['cx'] < 6 * space
            or round(previous['place']) - round(note['place']) != 1
            or any(previous['cx'] < edge < x for edge in edges)):
        return None
    near = [h for h in row if h is not note and abs(h['cx'] - x) < space]
    if near and (len(near) > 1 or not near[0]['hollow'] or near[0].get('sign') is not None
                 or near[0].get('tails') != {'up': 0} or near[0].get('dot')
                 or len(near[0]['stems']) != 1 or near[0]['stems'][0].get('x') is None
                 or not .25 * space < y - near[0]['cy'] < .85 * space):
        return None
    # A staff line can close the gap to the sharp and look like a half note.
    above = bare[max(0, round(y - 1.1 * space)):round(y - .5 * space),
                 max(0, round(x - .85 * space)):round(x + .1 * space)]
    if not above.size or np.count_nonzero(above) > .1 * above.size:
        return None
    up = _outer_stem(bare, note, space, 'up', reach=1.8)
    if not up or not _outer_stem(bare, note, space, 'down', reach=1.4):
        return None
    if near and abs(near[0]['stems'][0]['x'] - up['x']) > .22 * space:
        return None
    note.update(stems=[up, note['stems'][0]], tails={'up': 0, 'down': 0})
    return near[0] if near else None


def _dotted_sharp(bare, row, low, space):
    """Find a second detection on the sharp beside the lower note of a dotted third."""
    if (low.get('sign') != 1 or not low.get('dot') or low['hollow']
            or low.get('tails') != {'down': 0} or len(low['stems']) != 1):
        return None
    x, y = low['cx'], low['cy']
    if not any(abs(h['cx'] - x) < .25 * space and .75 * space < y - h['cy'] < 1.25 * space
               and h.get('dot') and not h['hollow'] and h.get('tails') == {'up': 0} for h in row):
        return None
    for part in row:
        if (not .4 * space < x - part['cx'] < space or abs(part['cy'] - y) > .35 * space
                or not part.get('dot') or part.get('sign') is not None or part['hollow']
                or part.get('tails') != {'down': 0} or len(part['stems']) != 1):
            continue
        stem = part['stems'][0]
        if (stem.get('x') is None or stem.get('end') is None or stem['end'] - y >= 1.9 * space
                or not 1.2 * space < x - stem['x'] < 2 * space):
            continue
        # A real downstem continues below the two uprights of the sharp.
        if (_sharp_strokes(bare, stem['x'] + .25 * space, y, space)
                and _outer_stem(bare, low, space, 'down', reach=1.4)
                and not _outer_stem(bare, part, space, 'down', reach=1.4)):
            return part
    return None


def _broken_flat(bare, note, space):
    """Check for a split upright and a detached hook before a handwritten note."""
    x, y = note['cx'], note['cy']
    if x < 2.5 * space or y < 1.8 * space:
        return False
    top, left = round(y - 1.8 * space), round(x - 2.5 * space)
    tile = bare[top:round(y + .9 * space), left:round(x - .55 * space)]
    if not tile.size:
        return False
    pieces = []
    for a, b, w, h, area in cv2.connectedComponentsWithStats(tile)[2][1:].tolist():
        if not (a and b and a + w < tile.shape[1] and b + h < tile.shape[0]):
            continue
        if area > .075 * space ** 2:
            pieces.append(((left + a + w / 2 - x) / space, (top + b - y) / space, w / space, h / space))
    if len(pieces) != 3:
        return False
    (u, a, w, h), (v, b, r, s), (z, c, width, height) = sorted(pieces, key=lambda p: p[1])
    # The hook points back to the lower piece of the upright.
    return (-1.9 < u < -1 and abs(z - u) < .2 and .08 < w < .38 and .08 < width < .38
            and -1.6 < a < -.85 and -.37 < c < -.05 and 0 < c - a - h < .32 and .16 < c + height < .75
            and .32 < v - z < .72 and .23 < r < .64 and -.72 < b < -.28 and .42 < s < .86
            and -.16 < b + s < .32)


def _short_natural(bare, note, space):
    """Check the box and lower extension when the staff line hides the upper tip."""
    for x, y, width, height, fill in _openings(bare, note, space):
        if not (1.4 * space < note['cx'] - x < 2.4 * space and .05 * space < y - note['cy'] < .38 * space
                and .2 < width < .55 and .2 < height < .55 and fill > .5):
            continue
        if y < 1.12 * space or x < .4 * space:
            continue
        tip = bare[round(y + .59 * space):round(y + .96 * space),
                   round(x - .4 * space):round(x + .4 * space)]
        above = bare[round(y - 1.12 * space):round(y - .94 * space),
                     round(x - .4 * space):round(x + .65 * space)]
        if tip.size and tip.any(axis=1).mean() > .82 and .15 < tip.mean() < .7 and above.size and not above.any():
            return True
    return False


def _broken_hand_signs(bare, row, space, edges):
    """Require the same pitch with a clear sign elsewhere on the staff."""
    flats = {round(n['place']) for n in row if n.get('sign') == -1}
    previous = {}
    for n in sorted(row, key=lambda item: item['cx']):
        place = round(n['place'])
        if n.get('sign') is not None:
            previous[place] = n
            continue
        if n['hollow'] or n.get('dot') or len(n.get('stems', ())) != 1:
            continue
        if n.get('thin') and place in flats and n.get('tails') == {'up': 0} and _broken_flat(bare, n, space):
            n['sign'] = -1
            previous[place] = n
            continue
        prior = previous.get(place)
        if (not prior or prior['sign'] != 1 or prior.get('tails') != {'down': 0}
                or n.get('tails') != {'down': 0} or n['stems'][0]['end'] - n['cy'] < 2 * space
                or any(prior['cx'] < edge < n['cx'] for edge in edges)):
            continue
        # A break in the diagonal head can give the end of the same stem a second head.
        extra = [m for m in row if .4 * space < m['cx'] - n['cx'] < space and not m['hollow']
                 and m.get('sign') is None and not m.get('dot') and round(m['place']) == place
                 and m.get('tails') == {'down': 0} and len(m['stems']) == 1
                 and abs(m['stems'][0]['x'] - n['stems'][0]['x']) < .25 * space
                 and 0 < m['stems'][0]['end'] - m['cy'] < 1.6 * space]
        if len(extra) == 1 and _short_natural(bare, n, space):
            n['sign'] = 0
            previous[place] = n
            yield extra[0]


def _signed_overlaps(bare, row, space):
    """Check two detections of a handwritten note with an accidental."""
    for note in row:
        if part := _dotted_sharp(bare, row, note, space):
            yield part
        if duplicate := _split_upper_head(bare, row, note, space):
            yield duplicate
            continue
        if (not note.get('from_handdet') or note.get('sign') is None or note['hollow'] or note.get('dot')
                or note.get('tails') != {'down': 0} or len(note['stems']) != 1
                or not note['stems'][0].get('handdet_stem')):
            continue
        x, y = note['cx'], note['cy']
        nearby = [n for n in row if n is not note and abs(n['cx'] - x) < 0.5 * space]
        if len(nearby) != 1:
            continue
        other, = nearby
        if (other.get('from_handdet') or other.get('sign') is not None or other['hollow'] or other.get('dot')
                or abs(other['cy'] - y) > 0.7 * space or not _outer_stem(bare, note, space, 'up', reach=1.6)):
            continue
        if (other.get('tails') == {'up': 0} and note['stems'][0].get('lost')
                and abs(x - other['cx']) < 0.2 * space and abs(y - other['cy']) < 0.2 * space):
            # A held lower note can make a false downstem add a beat.
            gap = bare[round(y + 0.65 * space):round(y + 1.6 * space), round(x - space):round(x)]
            if gap.size and np.count_nonzero(gap.any(axis=1)) < 0.2 * space:
                other['sign'] = note['sign']
                yield note
        elif (other.get('tails') == {'up': 0, 'down': 0} and other.get('x1', 0) - other.get('x0', 0) > 2 * space
              and 0.4 * space < y - other['cy'] < 0.7 * space):
            # A sharp can merge with a unison head. Require both stems and an empty upper position.
            def fill(cx, cy):
                box = bare[round(cy - 0.18 * space):round(cy + 0.18 * space),
                           round(cx - 0.28 * space):round(cx + 0.28 * space)]
                return box.mean() if box.size else 0.5

            down = _outer_stem(bare, note, space, 'down', reach=1.6)
            if down and fill(other['cx'], other['cy']) < 0.2 and fill(x, y) > 0.8:
                note.update(stems=other['stems'], tails=other['tails'])
                yield other


def _extra_flat_attacks(bare, row, space, edges):
    """Reject an extra eighth note between a flat and a beamed head."""
    for note in row:
        if (note.get('sign') != -1 or note['hollow'] or note.get('tails') != {'up': 1}
                or len(note.get('stems', ())) != 1 or note.get('dot')):
            continue
        x, y = note['cx'], note['cy']
        for part in row:
            if (not part.get('from_handdet') or part.get('tails') != {'up': 1}
                    or not .65 * space < x - part['cx'] < 1.3 * space or abs(part['cy'] - y) > .2 * space
                    or part['hollow'] or part.get('dot') or part.get('sign') not in (None, -1)
                    or len(part.get('stems', ())) != 1 or not part['stems'][0].get('handdet_stem')
                    or any(part['cx'] < edge < x for edge in edges)):
                continue
            if not any(n['hollow'] and n.get('tails') == {'down': 0} and abs(n['cx'] - x) < .45 * space
                       and n['cy'] > y + 1.5 * space for n in row):
                continue
            if (_outer_stem(bare, part, space, 'up', reach=1.4)
                    or not _outer_stem(bare, note, space, 'up', reach=1.4)):
                continue
            if any(.15 < w < .5 and .23 < h < .72 and 1.3 * space < x - a < 2.6 * space
                   and abs(y - b) < .35 * space and a < part['cx']
                   for a, b, w, h, _ in _openings(bare, note, space)):
                yield part


def _merged_flats(strokes, staff, row):
    """Find a second detection that combines a flat with a barline or a beamed head."""
    space = staff['space']
    top, bottom = staff['rows'][::4]
    for note in row:
        if (note.get('sign') != -1 or note['hollow'] or note.get('tails') not in ({'up': 0}, {'up': 1})
                or len(note['stems']) != 1):
            continue
        x, y = note['cx'], note['cy']
        # Require the short vertical stroke of the flat beside the note.
        shafts = [s for s in strokes if 1.1 * space < x - s['x'] < 2.8 * space
                  and space < y - s['y0'] < 2.1 * space and .25 * space < s['y1'] - y < .9 * space]
        if len(shafts) != 1:
            continue
        shaft = shafts[0]['x']
        for part in row:
            if (part is note or part.get('sign') is not None or part.get('dot') or len(part['stems']) != 1
                    or not part.get('x0', shaft) < shaft < part.get('x1', shaft)
                    or abs(part['cy'] - y) > .65 * space):
                continue
            stem = part['stems'][0]
            if (part['hollow'] and part.get('tails') == {'down': 0} and note['tails'] == {'up': 0}
                    and 2 * space < x - part['cx'] < 3.5 * space and .8 * space < shaft - stem['x'] < 1.6 * space
                    and abs(stem['end'] - bottom) < .2 * space):
                # A true barline stops at both outer lines. A separate half note needs its own stem.
                if any(abs(s['x'] - stem['x']) < .2 * space and abs(s['y0'] - top) < .2 * space
                       and abs(s['y1'] - bottom) < .2 * space for s in strokes):
                    yield part
            elif (not part['hollow'] and part.get('tails') == note['tails'] == {'up': 1}
                  and note['stems'][0].get('handdet_stem') and .3 * space < x - part['cx'] < space
                  and part['x1'] - part['x0'] > 2 * space and abs(part['cy'] - y) < .3 * space):
                # The wide box covers the flat and the note. Only one stem reaches the beam.
                stems = [s for s in strokes if .25 * space < s['x'] - x < 1.3 * space
                         and s['y0'] < y - 1.8 * space and abs(s['y1'] - y) < .5 * space]
                if (len(stems) == 1 and abs(stems[0]['x'] - stem['x']) < .2 * space
                        and abs(stem['x'] - note['stems'][0]['x']) < .6 * space):
                    note['stems'] = [stem]
                    yield part


def _filled_flat(bare, part, space, *, confirmed=False):
    """Check for a short left shaft and a solid bowl beside a handwritten chord."""
    stem = part['stems'][0]
    if not (stem.get('handdet_stem') or stem.get('floating')):
        return False
    x, y = stem['x'], part['cy']
    offset = .05 if confirmed else .15
    if (not offset * space < part['cx'] - x < .6 * space or not 1.2 * space < y - stem['end'] < 2 * space
            or x < space or y < 2 * space or x + 1.2 * space >= bare.shape[1] or y + space >= bare.shape[0]):
        return False
    shaft = bare[round(y - 1.5 * space):round(y - .55 * space)]
    center = shaft[:, round(x - .2 * space):round(x + .2 * space)]
    left = shaft[:, round(x - .6 * space):round(x - .2 * space)]
    right = shaft[:, round(x + .35 * space):round(x + space)]
    bowl = bare[round(y - .35 * space):round(y + .15 * space),
                round(x + .15 * space):round(x + .7 * space)]
    return (center.any(axis=1).mean() >= .8 and left.mean() < .12 and right.mean() < .2
            and bowl.mean() >= .75)


def _flat_strokes(bare, row, space, edges):
    """Find the shaft of a handwritten flat that looks like a separate stem before a chord."""
    for note in row:
        confirmed = note.get('sign') == -1
        gap = .5 if confirmed else .3
        if (note.get('sign') not in (None, -1) or note['hollow'] or note.get('tails') != {'up': 0}
                or not any(abs(n['cx'] - note['cx']) < gap * space and n['place'] < note['place'] - 1.5
                           and n.get('tails') == {'down': 0} for n in row)):
            continue
        for part in row:
            x, y = part['cx'], part['cy']
            if (part.get('sign') is not None or part['hollow'] or part.get('flag_ink') or part.get('dot')
                    or part.get('tails') != {'up': 0} or len(part['stems']) != 1
                    or abs(y - note['cy']) > 0.3 * space or not 1.5 * space < note['cx'] - x < 3 * space
                    or any(x < edge < note['cx'] for edge in edges)):
                continue
            stem = part['stems'][0]
            # A short shaft on the left can look like an up stem. Check both right edges for stem ink.
            single_stem = (part.get('from_handdet') and stem.get('handdet_stem')
                           and _outer_stem(bare, note, space, 'up', reach=1.4)
                           and not _outer_stem(bare, part, space, 'up', reach=1.4))
            if (space >= 12 and (confirmed or stem.get('floating') or single_stem)
                    and _filled_flat(bare, part, space, confirmed=confirmed)
                    and not any(h is not part and x - .7 * space < h['cx'] < note['cx'] - .6 * space for h in row)):
                note['sign'] = -1
                yield part
                continue
            if (note.get('sign') != -1 or not stem.get('handdet_stem') or abs(stem['x'] - x) > 0.2 * space
                    or not space < y - stem['end'] < 2.5 * space):
                continue
            # A separate note needs a stem on the right side of its head.
            strip = bare[max(0, round(y - 2.5 * space)):round(y - 0.5 * space)]
            center = strip[:, max(0, round(x - 0.2 * space)):round(x + 0.2 * space)]
            right = strip[:, round(x + 0.25 * space):round(x + space)]
            if (center.size and right.size and np.count_nonzero(center, axis=0).max() > 1.2 * space
                    and np.count_nonzero(right.any(axis=1)) < 0.4 * space):
                yield part


def _sign_fragments(notes, space, edges):
    """Find short strokes of a sharp or flat that the reader also counted as a quarter note."""
    row = sorted(notes, key=lambda h: h['cx'])
    for part, note in zip(row, row[1:]):
        if (note.get('sign') not in (-1, 1) or part.get('sign') is not None
                or part['hollow'] or note['hollow'] or part.get('dot') or part.get('flag_ink')
                or len(part['stems']) != 1 or len(note['stems']) != 1
                or any(part.get('tails', {}).values()) or abs(part['place'] - note['place']) >= 0.6
                or not 0.45 * space < note['cx'] - part['cx'] < 2.1 * space
                or any(part['cx'] < x < note['cx'] for x in edges)):
            continue
        left, right = part['stems'][0], note['stems'][0]
        if (right['direction'] != 'up' or right['x'] - note['cx'] < 0.27 * space
                or note['cy'] - right['end'] < 1.8 * space):
            continue
        offset = (left['x'] - part['cx']) / space
        if left['direction'] == 'down':
            # A slanted sharp can look like a large head with a short stem below its crossbars.
            if (note['sign'] == 1 and -0.55 < offset < 0 and left['end'] - part['cy'] < 1.6 * space
                    and abs(note['cy'] - part['cy']) < 0.4 * space
                    and part.get('y1', 0) - part.get('y0', 0) > 1.25 * space
                    and part.get('x1', 0) - part.get('x0', 0) > 1.15 * space):
                yield part
            continue
        if left['direction'] != 'up' or note['cx'] - part['cx'] >= 1.55 * space:
            continue
        # A flat has a stroke on the left. A crossbar can put the stem of a sharp near the center.
        height = (part['cy'] - left['end']) / space
        if note['sign'] == -1 and offset < -0.35 and height < 2:
            yield part
        if note['sign'] == 1 and abs(offset) < 0.25 and height < 1.4:
            yield part


def _plain_breve(bare, x, y, space):
    """Check for two short vertical strokes on each side of a double whole note."""
    top, bottom = max(0, round(y - 0.82 * space)), round(y + 0.82 * space)
    left = max(0, round(x - 3.2 * space))
    right = round(x + 1.5 * space)
    patch = bare[top:bottom, left:right]
    if not patch.size:
        return False
    counts = np.count_nonzero(patch, axis=0)
    offsets = (np.arange(len(counts)) + left - x) / space
    # A separate accidental can precede the left pair of strokes.
    if counts[offsets < -1.5].sum() > 0.14 * space ** 2:
        return False
    strokes = offsets[counts > 1.32 * space]
    for side in (-1, 1):
        distances = strokes * side
        if not (np.any((distances > 0.72) & (distances < 0.98))
                and np.any((distances > 1.08) & (distances < 1.37))):
            return False
    return True


def _bar_before_note(bare, staff, note):
    """Check for a separate sharp after a confirmed double barline."""
    x, space = note['cx'], staff['space']
    for edge in staff.get('double_barlines', ()):
        if 2.25 * space < x - edge < 3.8 * space:
            left = round(edge + 0.66 * space)
            right = round(x - 1.1 * space)
            y = staff['rows'][2] - round(note['place']) * space / 2
            ink = bare[max(0, round(y - 1.2 * space)):round(y + 1.2 * space), left:right]
            if ink.size and np.count_nonzero(ink, axis=0).max() < 0.60 * space:
                return True
    return False


def _empty_sharp(layers, note, space):
    """Reject a sharp when the space for its strokes is empty."""
    from . import classify

    if 'grey' not in layers:
        return False
    x = note['cx']
    y = layers['staves'][note['staff']]['rows'][2] - round(note['place']) * space / 2
    left, right = max(0, round(x - 3.15 * space)), max(0, round(x - 0.8 * space))
    top = max(0, round(y - 1.12 * space))
    patch = layers['bare'][top:round(y + 1.12 * space), left:right]
    if not patch.size:
        return False
    # The two vertical strokes of a sharp extend above and below the note.
    upper, _, lower = np.array_split(patch, 3)
    if (min(np.count_nonzero(upper), np.count_nonzero(lower)) >= 0.10 * space ** 2
            or np.count_nonzero(patch) >= 0.70 * space ** 2):
        return False
    points = [(note['staff'], x - step * space / 4, y + step_y * space)
              for step in range(0, 15) for step_y in (-0.25, 0, 0.25)]
    for weights in (classify.load_hand_weights(), classify.load_weights()):
        if weights is None or classify.classify_points(layers, points, weights)[:, 9:12].max() >= 0.10:
            return False
    return True


def _split_half_notes(layers, note, heads, staff):
    """Separate two touching half notes if the flat belongs to the lower voice."""
    if ('ink' not in layers or not note.get('thin') or note.get('dot') or len(note['stems']) != 1
            or note['stems'][0]['direction'] != 'up' or any(note.get('tails', {}).values())):
        return
    space, x = staff['space'], note['cx']
    if any(h is not note and h['staff'] == note['staff'] and abs(h['cx'] - x) < space for h in heads):
        return
    # Keep the staff lines. One line closes the opening of the upper head.
    holes = sorted((cy, w * h * fill) for cx, cy, w, h, fill in _openings(layers['ink'], note, space)
                   if abs(cx - x) < 0.42 * space and 0.8 < w < 2 and 0.36 < h < 0.85 and fill > 0.46)
    if len(holes) != 2:
        return
    (high, area), (low, other) = holes
    place = round(note['place'])
    if (not high < note['cy'] < low or not 0.82 * space < low - high < 1.18 * space
            or round(2 * (staff['rows'][2] - low) / space) != place
            or round(2 * (staff['rows'][2] - high) / space) != place + 2):
        return
    # Require a separate down stem to the left of the lower opening.
    top, left = round(low + 0.25 * space), round(x - 1.1 * space)
    if left < 0:
        return
    patch = layers['bare'][top:round(low + 2.1 * space), left:round(x - 0.4 * space)]
    if not patch.size:
        return
    counts = np.count_nonzero(patch, axis=0)
    if counts.max() < 1.12 * space:
        return
    col = int(np.argmax(counts))
    end = top + int(np.flatnonzero(patch[:, col])[-1])
    old = note['stems'][0]
    up = dict(old, length=high - old['end'])
    down = dict(direction='down', x=left + col, end=end, length=end - low, marks=[], beam_only=False)
    pad = round(0.45 * space)
    heads.append(dict(staff=note['staff'], staff_ref=staff, cx=x, cy=high, place=place + 2,
                      x0=note['x0'], x1=note['x1'], y0=round(high) - pad, y1=round(high) + pad,
                      hollow=True, hole=float(area), stems=[up], tails={'up': 0}, dot=False,
                      ledgers=[], flag_ink=[], sign=None, paired_attack=x))
    note.update(cy=low, y0=round(low) - pad, y1=round(low) + pad, thin=False, hole=float(other),
                stems=[down], tails={'down': 0}, paired_attack=x)


def _touching_flat(bare, note, space):
    """Check for a small flat when the bowl touches a whole note."""
    x, y = note['cx'], note['cy']
    for u, v, w, h, fill in _openings(bare, note, space):
        if not (0.18 < w < 0.58 and 0.22 < h < 0.60 and 0.36 < fill < 0.80
                and 0.70 * space < x - u < 1.35 * space and abs(y - v) < 0.24 * space):
            continue
        top, bottom = round(v - 0.82 * space), round(v + 0.85 * space)
        left, right = round(u - 0.5 * space), round(u + 0.34 * space)
        if left < 0 or top < 0 or right > bare.shape[1] or bottom > bare.shape[0]:
            continue
        stem = bare[top:round(v - 0.36 * space), left:round(u)]
        tail = bare[round(v + 0.48 * space):bottom, left:right]
        # The right stroke of a natural continues below the opening.
        if (stem.size and tail.size and np.count_nonzero(stem, axis=0).max() > 0.37 * space
                and np.count_nonzero(tail, axis=0).max() < 0.14 * space):
            return True
    return False


def _tapered_flat(bare, note, staff):
    """Check a handwritten flat with a narrow opening and a pointed base."""
    space = staff['space']
    x = note['cx']
    y = staff['rows'][2] - round(note['place']) * space / 2
    for u, v, w, h, fill in _openings(bare, note, space):
        if not (0.14 < w < 0.34 and 0.23 < h < 0.52 and 0.35 < fill < 0.63
                and 1.0 * space < x - u < 2.4 * space and abs(y - v) < 0.24 * space):
            continue
        left, right = round(u - 0.56 * space), round(u + 0.54 * space)
        top, bottom = round(v - 0.95 * space), round(v + 0.68 * space)
        if left < 0 or top < 0 or right > bare.shape[1] or bottom > bare.shape[0]:
            continue
        stem = bare[top:round(v - 0.56 * space), left:round(u)]
        if not stem.size or np.count_nonzero(stem, axis=0).max() < 0.30 * space:
            continue
        # The bowl tapers toward its left stem. A sharp has two strokes below the opening.
        tip = bare[round(v + 0.46 * space):bottom, left:right]
        ink = np.flatnonzero(tip.any(axis=0))
        if (len(ink) > 0.12 * space and ink[-1] - ink[0] < 0.45 * space
                and u - 0.4 * space < ink[0] + left < u - 0.12 * space
                and ink[-1] + left < u + 0.08 * space):
            return True
    return False


def _staff_line_natural(bare, note, staff):
    """Check the opposite ends of a handwritten natural on a staff line."""
    place = round(note['place'])
    if note.get('crisp_page') or place % 2 or abs(place) > 4:
        return False
    space, x = staff['space'], note['cx']
    y = staff['rows'][2] - place * space / 2
    marks = sign_pairs._marks(bare, x, y - 2 * space, space, 0, 4, 0.8)
    if len(marks) != 1:
        return False
    dx, dy, width, height = marks[0]
    if not (1.1 < dx < 2.3 and 0.72 < width < 1.35):
        return False
    cx = x - dx * space
    if note['sign'] == -1:
        # A gap can separate the lower right stroke from the rest of the sign.
        if not (1.4 < dy < 1.8 and 1.7 < height < 2.25):
            return False
        holes = [(v - y) / space for u, v, w, h, fill in _openings(bare, note, space)
                 if abs(u - cx) < 0.2 * space and 0.26 < w < 0.7 and fill > 0.58]
        if not all(any(abs(v - expected) < 0.18 for v in holes) for expected in (-0.85, -0.34, 0.15)):
            return False
        tip = bare[round(y + 0.74 * space):round(y + 1.15 * space),
                   round(cx - 0.38 * space):round(cx + 0.38 * space)]
        return bool(tip.size and tip[:, tip.shape[1] // 2:].any() and not tip[:, :tip.shape[1] // 3].any())
    if not (1.85 < dy < 2.27 and 2.3 < height < 3.3):
        return False
    # Two uprights continue past both crossbars on a sharp. A natural has only one at each end.
    top = round(y + (dy - 2 - height / 2) * space)
    left = round(cx - width * space / 2)
    tile = bare[top:top + round(height * space), left:left + round(width * space)]
    if not tile.size:
        return False
    h, w = tile.shape
    for end in (tile, tile[::-1, ::-1]):
        tip = end[:round(0.13 * h)]
        if (not tip.size or np.count_nonzero(tip[:, :w // 2]) < 0.12 * tip.size
                or np.count_nonzero(tip[:, round(0.72 * w):]) > 0.02 * tip.size):
            return False
    return True


def _meter_flat(bare, note, space, edges):
    """Reject a meter digit against a barline when the flat has no shaft."""
    if note['place'] < 4 or note.get('crisp_page'):
        return False
    x, y = note['cx'], note['cy']
    for edge in edges:
        if not 1.75 * space < x - edge < 3.4 * space:
            continue
        # The ink of the barline continues above the staff and through the meter.
        top = max(0, round(y - 1.5 * space))
        bar = bare[top:round(y + 4 * space), max(0, round(edge - 0.2 * space)):round(edge + 0.2 * space)]
        if not bar.size or np.count_nonzero(bar, axis=0).max() < 5 * space:
            continue
        # A real flat must have a stroke between the barline and the notehead.
        band = bare[top:round(y - 0.5 * space), round(edge + 0.28 * space):round(x - 0.55 * space)]
        if band.size and np.count_nonzero(band) < 0.04 * space ** 2:
            return True
    return False


def _check_flat(layers, note, space):
    """Check for a natural or sharp when the right stroke touches the note."""
    from . import classify

    if 'grey' not in layers:
        return
    hand, printed = classify.load_hand_weights(), classify.load_weights()
    if hand is None or printed is None or hand is printed:
        return
    # The flat has its center above the note. Check the other two signs at the pitch of the note.
    y = layers['staves'][note['staff']]['rows'][2] - round(note['place']) * space / 2
    points = [(note['staff'], note['cx'] - step * space / 4, y - dy * space)
              for step in range(4, 13) for dy in (0.5, 0.25, 0, -0.25)]
    scores = []
    for weights in (hand, printed):
        support = classify.classify_points(layers, points, weights)[:, 9:12]
        if support[:, 1].max() > 0.85:
            return
        scores.append(support)
    # Require agreement in adjacent columns to exclude an isolated response to a ledger line.
    agreed = np.minimum(*scores).reshape(-1, 4, 3)[:, 1:].max(axis=1) > 0.92
    sharp, _, natural = np.any(agreed[1:] & agreed[:-1], axis=0)
    if sharp != natural:
        note['sign'] = int(sharp)
    elif (max(s.max() for s in scores) < 0.35
          and min(s.max() for s in scores) < 0.10
          and not _flat_ink(layers['bare'], note['cx'], y, space)):
        note['sign'] = None


def _flat_ink(bare, x, y, space):
    """Check for an upright stroke above a bowl that extends to the right."""
    left, top = max(0, round(x - 4.5 * space)), max(0, round(y - 1.65 * space))
    right = max(0, round(x - 0.62 * space))
    mid = max(0, round(y - 0.55 * space))
    above = bare[top:mid, left:right]
    bottom = round(y + 0.75 * space)
    below = bare[mid:bottom, left:right]
    # A wide gap before a chord can put the left side of a closed bowl outside the stroke search.
    margin = max(0, left - round(0.25 * space))
    box = bare[top:bottom, margin:right]
    if not box.size:
        return True
    _, _, stats, _ = cv2.connectedComponentsWithStats((box == 0).astype(np.uint8), connectivity=4)
    if any(a and b and a + w < box.shape[1] and b + h < box.shape[0]
           and (margin + a > left or abs(top + b + h / 2 - y) < 0.5 * space)
           and w < space and h < space and area > 0.03 * space ** 2
           for a, b, w, h, area in stats[1:]):
        return True
    for col in np.flatnonzero(np.count_nonzero(above, axis=0) >= 0.56 * space):
        rim = below[:, col + round(0.50 * space):col + round(0.95 * space)]
        if np.count_nonzero(rim) >= 0.06 * space ** 2:
            return True
    return False


def _unprinted_sharps(bare, heads, space, edges):
    """Retain the pitch change in the bar. Count a repeated sign only if the paper has ink for it."""
    last = {}
    for note in sorted(heads, key=lambda h: h['cx']):
        place = round(note['place'])
        prev = last.get(place)
        last[place] = note
        if (not prev or note.get('sign') != 1 or prev.get('sign') != 1
                or note.get('crisp_page') or note['cx'] - prev['cx'] > 5 * space
                or any(prev['cx'] < edge <= note['cx'] for edge in edges)):
            continue
        left = round(max(prev['x1'] + 0.12 * space, note['cx'] - 3.2 * space))
        right = round(note['x0'] - 0.12 * space)
        y = note['cy']
        if right - left < 0.4 * space:
            continue
        # A sharp extends above the beam between two notes with down stems.
        if not bare[max(0, round(y - 1.2 * space)):round(y), left:right].any():
            yield note


def _flat_place(layers, note, staff):
    """Check the upright stroke and the enclosed bowl of a flat against two symbol models."""
    from . import classify

    space, x, y = staff['space'], note['cx'], note['cy']
    left, top = max(0, round(x - 4 * space)), max(0, round(y - space))
    bare = layers['bare']
    box = bare[top:round(y + space), left:max(0, round(x - 0.5 * space))]
    if not box.size:
        return
    _, _, stats, centers = cv2.connectedComponentsWithStats((box == 0).astype(np.uint8))
    for (a, b, w, h, area), (u, v) in zip(stats[1:], centers[1:]):
        if not (a and b and a + w < box.shape[1] and b + h < box.shape[0]
                and 0.25 < w / space < 0.75 and 0.25 < h / space < 0.75 and area > 0.35 * w * h):
            continue
        cx, cy = left + u, top + v
        shaft = bare[max(0, round(cy - 1.9 * space)):round(cy), max(0, round(cx - 0.6 * space)):round(cx)]
        if not shaft.size or np.count_nonzero(shaft, axis=0).max() < space:
            continue
        pos = [(note['staff'], cx, cy - 0.5 * space)]
        for weights in (classify.load_hand_weights(), classify.load_weights()):
            if weights is None or classify.classify_points(layers, pos, weights)[0, 10] < 0.96:
                break
        else:
            return round(2 * (staff['rows'][2] - cy) / space)


def _raise_note(note, staff, place):
    delta = staff['rows'][2] - place * staff['space'] / 2 - note['cy']
    note.update(place=place, cy=note['cy'] + delta,
                y0=note['y0'] + round(delta), y1=note['y1'] + round(delta))


def _opposite_stem(layers, upper, lower, staff):
    """Check the up stem of two heads that the reader put on one down stem."""
    if (any(h['hollow'] or len(h['stems']) != 1 or h['stems'][0]['direction'] != 'down'
            or h['tails'].get('down') for h in (upper, lower))
            or abs(upper['stems'][0]['x'] - lower['stems'][0]['x']) > 0.1 * staff['space']):
        return
    space = staff['space']
    misplaced = upper.get('sign') == lower.get('sign') == 1 and upper.get('from_orphan_stem', False)
    shifted = (upper.get('sign') == -1 and lower.get('sign') is None and upper.get('from_handdet')
               and 0.55 * space < lower['cx'] - upper['cx'] < space)
    if not (misplaced or shifted):
        return
    target = lower if misplaced else upper
    place = _flat_place(layers, target, staff)
    if place != round(target['place']) + int(misplaced):
        # A merged flat can pull the upper head onto the downstem of the lower note.
        if (shifted and lower['stems'][0].get('orphan_symnet')
                and abs(upper['cx'] - lower['stems'][0]['x']) < .22 * space
                and _outer_stem(layers['bare'], lower, space, 'down', reach=1.05)):
            stem = _outer_stem(layers['bare'], dict(upper, cx=lower['cx']), space, 'up', reach=1.8)
            if stem:
                delta = round(lower['cx'] - upper['cx'])
                upper.update(cx=lower['cx'], x0=upper.get('x0', upper['cx'] - .55 * space) + delta,
                             x1=upper.get('x1', upper['cx'] + .55 * space) + delta, stems=[stem], tails={'up': 0})
        return
    x = upper['cx']
    y = staff['rows'][2] - (place + (2 if misplaced else 0)) * space / 2
    top, left = max(0, round(y - 3 * space)), round(x + 0.3 * space)
    patch = layers['bare'][top:round(y - 0.4 * space), left:round(x + 2 * space)]
    if not patch.size:
        return
    counts = np.count_nonzero(patch, axis=0)
    if counts.max() < 1.35 * space:
        return
    stem_x = left + round(np.flatnonzero(counts >= 0.95 * counts.max()).mean())
    end = top + int(np.flatnonzero(patch[:, stem_x - left])[0])
    if not 0.4 * space < stem_x - lower['cx'] < 1.1 * space:
        return
    if misplaced:
        _raise_note(upper, staff, place + 2)
        _raise_note(lower, staff, place)
        upper['sign'], lower['sign'] = None, -1
        lower['stems'][0]['length'] = lower['stems'][0]['end'] - lower['cy']
    else:
        delta = round(lower['cx'] - x)
        upper.update(cx=lower['cx'], x0=upper['x0'] + delta, x1=upper['x1'] + delta)
    upper.update(stems=[dict(direction='up', x=stem_x, end=end, length=y - end,
                             marks=[], beam_only=False)], tails={'up': 0})


def _high_flat(bare, note, staff):
    """Check the ledger line, the hollow head and the detached stem above a whole note."""
    x, space = note['cx'], staff['space']
    y = staff['rows'][0] - 1.5 * space
    if y < 3 * space or x < 4 * space:
        return None
    left, top = round(x - 2 * space), round(y - 1.1 * space)
    tile = bare[top:round(y + space), left:round(x + 2 * space)]
    if not tile.size:
        return None
    # Close the small gaps between the rim and the ledger line.
    width = 2 * round(0.085 * space) + 1
    closed = cv2.morphologyEx(tile, cv2.MORPH_CLOSE, np.ones((width, width), np.uint8))
    holes = cv2.connectedComponentsWithStats(1 - closed)[2]
    for a, b, w, h, area in holes[1:].tolist():
        cx, cy = left + a + w / 2, top + b + h / 2
        if (not 0.6 * space < w < 1.35 * space or not 0.3 * space < h < 0.83 * space
                or not 0.5 < area / (w * h) < 0.95 or abs(cx - x) > 0.65 * space
                or abs(cy - y) > 0.28 * space or not _small_flat(bare, dict(cx=cx, cy=cy), space, ledger=True)):
            continue
        line = bare[round(y + 0.3 * space):round(y + 0.75 * space), round(cx - 1.25 * space):round(cx + 1.25 * space)]
        if not line.size or np.count_nonzero(line, axis=1).max() < 1.8 * space:
            continue
        sx, sy = round(cx + 0.2 * space), round(cy - 2.5 * space)
        strip = bare[sy:round(cy - 0.5 * space), sx:round(cx + 1.3 * space)]
        if not strip.size:
            continue
        for u, v, dw, dh, mass in cv2.connectedComponentsWithStats(strip)[2][1:].tolist():
            if (not 0.2 * space < dw < 0.65 * space or not 0.7 * space < dh < 2 * space
                    or not 0.25 < mass / (dw * dh) < 0.85 or sy + v + dh < cy - space):
                continue
            stem = dict(direction='up', x=sx + u + dw / 2, end=sy + v, length=cy - sy - v,
                        marks=[], beam_only=False)
            return dict(staff=note['staff'], staff_ref=staff, cx=cx, cy=cy, place=7, sign=-1, hollow=True,
                        x0=round(cx - 0.7 * space), x1=round(cx + 0.7 * space), y0=round(cy - 0.5 * space),
                        y1=round(cy + 0.5 * space), hole=area / space ** 2, ledgers=[round(y + space / 2)],
                        stems=[stem], tails={'up': 0}, dot=False, from_fragment=True, flag_ink=[])
    return None


def _flat_halves(bare, staff, row, edges):
    """Look for a missing upper entry before a descending line of ledger notes."""
    space = staff['space']
    next_notes = [h['cx'] for h in row if h.get('stems') and round(h['place']) == 6
                  and h['stems'][0]['direction'] == 'up']
    if space < 12 or not next_notes:
        return
    for note in row:
        if (not note['hollow'] or note.get('stems') or note.get('dot') or note['place'] > 3
                or any(other is not note and abs(other['cx'] - note['cx']) < space for other in row)):
            continue
        if not any(space < x - note['cx'] < 8 * space and not any(note['cx'] < edge < x for edge in edges)
                   for x in next_notes):
            continue
        if found := _high_flat(bare, note, staff):
            yield found


def _flat_on_shared_stem(bare, row, space):
    """Read a small flat that touches the lower head of a dotted half-note chord."""
    for low in row:
        if (not low['hollow'] or low.get('sign') is not None or low.get('tails') != {'up': 0}
                or len(low.get('stems', ())) != 1 or low.get('x1', 0) - low.get('x0', 0) < 2.2 * space):
            continue
        x, y = low['cx'], low['cy']
        pair = [n for n in row if n['hollow'] and n.get('dot_near') and n.get('tails') == {'up': 0}
                and len(n.get('stems', ())) == 1 and n['stems'][0].get('x') == low['stems'][0].get('x')
                and abs(n['cx'] - x) < .45 * space and .8 * space < y - n['cy'] < 1.3 * space]
        if len(pair) != 1:
            continue
        high = pair[0]
        # Require the two openings of the flat and the lower notehead.
        holes = list(_openings(bare, low, space))
        if not any(.1 < w < .44 and .15 < h < .53 and .95 * space < x - u < 1.65 * space
                   and abs(v - y) < .4 * space and fill > .5 for u, v, w, h, fill in holes):
            continue
        if not any(.62 < w < 1.5 and .28 < h < .82 and abs(x - u) < .55 * space
                   and abs(v - y) < .32 * space for u, v, w, h, _ in holes):
            continue
        left, right = round(x - 2.05 * space), round(x - 1.4 * space)
        top, bottom = round(y - 1.05 * space), round(y + .7 * space)
        if left < 0 or top < 0 or bottom >= len(bare):
            continue
        shaft = bare[top:bottom, left:right]
        if not shaft.size or np.count_nonzero(shaft, axis=0).max() < 1.4 * space:
            continue
        a, b = round(x + space), round(x + 2.9 * space)
        t, u = round(high['cy'] - 1.2 * space), round(high['cy'] + space)
        if t < 0 or b > bare.shape[1]:
            continue
        stats = cv2.connectedComponentsWithStats(bare[t:u, a:b].astype(np.uint8))[2][1:]
        if any(dx and dy and dx + w < b - a and dy + h < u - t and .34 * space < min(w, h)
               and max(w, h) < .92 * space and area > .5 * w * h
               and abs(t + dy + h / 2 - high['cy']) < .38 * space for dx, dy, w, h, area in stats):
            low.update(sign=-1, dot=True, dot_sure=True)
            high.update(dot=True, dot_sure=True)


def _dotted_flats(bare, row, space, edges):
    """Check small flats beside the first chord of a handwritten measure."""
    if space < 10 or not np.isfinite(space):
        return
    limits = [-np.inf, *sorted(edges), np.inf]
    for left, right in zip(limits, limits[1:]):
        notes = sorted((n for n in row if left < n['cx'] < right), key=lambda n: n['cx'])
        if len(notes) < 4:
            continue

        def pair(group, flags):
            return (all(any(h.get('tails') == {d: flags} for h in group) for d in ('up', 'down'))
                    and group[1]['cx'] - group[0]['cx'] < .5 * space)

        top, low = sorted(notes[:2], key=lambda n: n['cy'])
        if (top.get('tails') == {'up': 0} and low.get('tails') == {'down': 0}
                and abs(low['cx'] - top['cx']) < .5 * space
                and all(n.get('dot') and not n['hollow'] for n in (top, low))
                and pair(notes[2:4], 1)):
            for n in (top, low):
                if n.get('sign') is None and _small_flat(bare, n, space, ledger=True):
                    n['sign'] = -1

        # A flat can separate a dotted half note from the first of four quarters.
        if len(notes) != 6:
            continue
        half, first, second, third = notes[:4]
        if (not half['hollow'] or half.get('tails') != {'up': 0}
                or first.get('sign') is not None or round(half['place']) != round(first['place'])
                or not 1.6 * space < first['cx'] - half['cx'] < 2.6 * space
                or any(n['hollow'] or n.get('dot') for n in notes[1:])
                or any(n.get('tails') != {'down': 0} for n in (first, second, third))
                or not pair(notes[4:], 0)
                or not _small_flat(bare, first, space)):
            continue
        # The dot must be separate from the bowl of the flat.
        x, y = half['cx'], half['cy']
        a, b = round(x + .37 * space), round(x + .9 * space)
        u, v = round(y - .97 * space), round(y - .1 * space)
        if u < 0 or a < 0 or v > len(bare) or b > bare.shape[1]:
            continue
        stats = cv2.connectedComponentsWithStats(bare[u:v, a:b].astype(np.uint8))[2][1:]
        if any(dx and dy and dx + w < b - a and dy + h < v - u and area > .52 * w * h
               and .12 * space < min(w, h) <= max(w, h) < .32 * space for dx, dy, w, h, area in stats):
            half.update(dot=True, dot_sure=True, paired_attack=first['cx'])
            first.update(sign=-1, paired_attack=first['cx'])


def _small_flat(bare, note, space, *, ledger=False):
    """Check for a short handwritten flat beside a hollow notehead."""
    x, y = note['cx'], note['cy']
    top, left = max(0, round(y - 2.25 * space)), max(0, round(x - 3 * space))
    right = round(x - (1.3 if ledger else 0.65) * space)
    patch = bare[top:round(y + space), left:right]
    if right <= left or not patch.size:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
    for j, (a, b, w, h, area) in enumerate(stats[1:], 1):
        if not (a and b and a + w < patch.shape[1] and b + h < patch.shape[0]
                and 0.4 * space < w < (1.15 if ledger else 0.8) * space and 1.08 * space < h < 1.8 * space
                and 0.26 < area / (w * h) < 0.62
                and 1.0 * space < x - left - a - w / 2 < 2.25 * space
                and 0.12 * space < top + b + h - y < (0.76 if ledger else 0.55) * space):
            continue
        tile = labels[b:b + h, a:a + w] == j
        shaft = np.flatnonzero(tile[:round(h * (0.3 if ledger else 0.4))].any(axis=0))
        if not len(shaft) or shaft[-1] >= 0.5 * w:
            continue
        _, _, stats2, centers = cv2.connectedComponentsWithStats((~tile).astype(np.uint8))
        for (u, v, dw, dh, size), (cx, cy) in zip(stats2[1:], centers[1:]):
            if (u and v and u + dw < w and v + dh < h and 0.15 * space < dw < 0.50 * space
                    and 0.15 * space < dh < 0.52 * space and size > 0.43 * dw * dh
                    and 0.58 * h < cy < 0.85 * h and cx > 0.40 * w):
                return True
    return False


def _ink_on_line(bare, x, y, space):
    """Check the two sides of a head where a staff line crosses it."""
    left, right = round(x - 0.88 * space), round(x - 0.15 * space)
    if left < 0 or y < 0.4 * space or right > bare.shape[1] or y + 0.4 * space > bare.shape[0]:
        return False
    for side in (-1, 1):
        a, b = sorted(round(y + side * d * space) for d in (0.13, 0.38))
        patch = bare[a:b, left:right]
        if not patch.size or np.count_nonzero(patch) < 0.38 * patch.size:
            return False
    return True


def _flat_at_line(bare, x, y, space):
    """Locate the shaft and the opening of a flat to the left of an up stem."""
    for u, v, width, height, _ in _openings(bare, dict(cx=x - 0.45 * space, cy=y), space):
        if (not 1.3 * space < x - u < 2.2 * space or not 0.05 * space < y - v < 0.32 * space
                or not 0.14 < width < 0.53 or not 0.13 < height < 0.56):
            continue
        a, b = round(y - 1.25 * space), round(y + 0.31 * space)
        left, right = round(u - 0.5 * space), round(u)
        if min(a, left) < 0:
            continue
        shaft = bare[a:b, left:right]
        if shaft.size and np.count_nonzero(shaft, axis=0).max() > 0.9 * (b - a):
            return True
    return False


def _displaced_flat(bare, staff, row):
    """Check the far left flat when a sharp and a lower flat precede a whole chord."""
    space = staff['space']
    whole = [h for h in row if h['hollow'] and not h.get('stems') and not h.get('dot')]
    for note in whole:
        place = round(note['place'])
        if note.get('sign') is not None or place % 2 or not -4 <= place <= 4:
            continue
        x, y = note['cx'], staff['rows'][2 - place // 2]
        if not any(h.get('sign') == 1 and round(h['place']) == place + 1
                   and 0.8 * space < h['cx'] - x < 1.7 * space for h in whole):
            continue
        if not any(h.get('sign') == -1 and abs(h['cx'] - x) < 0.4 * space
                   and 2 <= place - round(h['place']) <= 4 for h in whole):
            continue
        if (not any(x - 4 * space < h['cx'] < x - space for h in row)
                and _flat_at_line(bare, x - 2 * space, y, space)):
            note['sign'] = -1


def _octave_flats(bare, staff, row):
    """Use the printed flats to check the positions of two heads on a long stem."""
    space = staff['space']
    pairs = {}
    for note in row:
        if note.get('sign') == -1 and len(note.get('stems', ())) == 1:
            stem = note['stems'][0]
            if stem['direction'] == 'up' and stem.get('x') is not None and stem.get('end') is not None:
                pairs.setdefault(stem['x'], []).append(note)
    for x, notes in pairs.items():
        if len(notes) != 2:
            continue
        upper, lower = sorted(notes, key=lambda n: n['cy'])
        interval = round(upper['place']) - round(lower['place'])
        if interval not in (6, 8):
            continue
        # A flat and a line can merge with a head. A stem search can also put a head one step too high.
        note, other = (lower, upper) if interval == 6 else (upper, lower)
        if not note.get('from_long_stem_grid') and note.get('x1', 0) - note.get('x0', 0) < 1.65 * space:
            continue
        place = round(note['place']) - 1
        if place % 2 or not -4 <= place <= 4 or not 0 < x - other['cx'] < space:
            continue
        y = staff['rows'][2] - place * space / 2
        if not _ink_on_line(bare, x, y, space) or not _flat_at_line(bare, x, y, space):
            continue
        # A common stem gives the heads the same duration. Keep a second open head inside the chord.
        double = (note is lower and other['hollow'] and note['y1'] - note['y0'] > 1.75 * space
                  and _ink_on_line(bare, x, y - space, space)
                  and any(0 < x - u < space and abs(v - y + space) < 0.3 * space
                          and 0.2 < w < 1 and 0.1 < h < 0.75
                          for u, v, w, h, _ in _openings(bare, note, space))
                  and not any(h is not note and abs(h['cx'] - x) < space
                              and abs(h['place'] - place - 2) < 0.6 for h in row))
        note.update(cx=other['cx'], x0=other['x0'], x1=other['x1'], hollow=other['hollow'], hole=other.get('hole', 0))
        for offset in ((0, 2) if double else (0,)):
            head = dict(note, sign=None) if offset else note
            cy = y - offset * space / 2
            head.update(cy=cy, place=place + offset, y0=round(cy - space / 2), y1=round(cy + space / 2))
            stem = head['stems'][0]
            head['stems'] = [dict(stem, length=cy - stem['end'])]
            if offset:
                yield head


def _half_dot(bare, x, y, space):
    """Check for a separate round dot in the space above a half note."""
    left, top = round(x + 0.15 * space), round(y - space)
    if min(left, top) < 0:
        return False
    box = bare[top:round(y), left:round(x + 1.4 * space)]
    if not box.size:
        return False
    for a, b, w, h, mass in cv2.connectedComponentsWithStats(box)[2][1:].tolist():
        if (a and b and a + w < box.shape[1] and b + h < box.shape[0]
                and 0.23 * space < min(w, h) <= max(w, h) < 0.58 * space
                and abs(top + b + h / 2 - y + space / 2) < 0.17 * space and mass > 0.54 * w * h):
            return True
    return False


def _half_center(bare, x, y, space):
    """Find the two openings of a sloping half note where a line crosses it."""
    holes = [(u, v) for u, v, w, h, _ in _openings(bare, dict(cx=x - 0.46 * space, cy=y), space)
             if 0.2 < w < 0.6 and 0.08 < h < 0.33 and -0.12 * space < x - u < space
             and 0.07 * space < abs(v - y) < 0.33 * space]
    if len(holes) == 2:
        (left, low), (right, high) = sorted(holes)
        if high < y < low and 0.23 * space < right - left < 0.66 * space:
            return (left + right) / 2


def _filled_sharp_head(bare, x, y, space, sharp):
    """Check the ends of the sharp and the ink in the head."""
    left, right = round(x + 0.18 * space), round(x + 0.86 * space)
    if sharp < space or y < space or y + space >= bare.shape[0] or right > bare.shape[1]:
        return False
    for side in (-1, 1):
        # A natural lacks the upper right and lower left ends of the sharp.
        a, b = sorted(round(y + side * d * space) for d in (0.75, 1))
        u, v = sorted(round(sharp - side * d * space) for d in (0.07, 0.48))
        tip = bare[a:b, u:v]
        if np.count_nonzero(tip) < 0.25 * tip.size:
            return False
        edge, middle, outer = (round(y + side * d * space) for d in (0.3, 0.56, 0.78))
        body = bare[min(round(y), edge):max(round(y), edge), left:right]
        gap = bare[min(middle, outer):max(middle, outer), left:right]
        if np.count_nonzero(body) < 0.93 * body.size or np.count_nonzero(gap) > 0.15 * gap.size:
            return False
    return True


def _line_sharps(layers, staff, index, row):
    """Find a notehead when a sharp touches its down stem."""
    bare, space = layers['bare'], staff['space']
    for stroke in layers.get('strokes', ()):
        x, start, end = stroke['x'], stroke['y0'], stroke['y1']
        if not 2.6 * space < end - start < 5 * space:
            continue
        line = round((start - staff['rows'][0]) / space)
        if not 0 <= line < 5:
            continue
        y = staff['rows'][line]
        if (abs(y - start) > 0.39 * space
                or any(abs(h['cx'] - x - 0.46 * space) < space and abs(h['cy'] - y) < space for h in row)):
            continue
        # The two crossbars and the staff line leave two small openings in the sharp.
        slots = [(u, v) for u, v, w, h, _ in _openings(bare, dict(cx=x, cy=y), space)
                 if 0.48 * space < x - u < 1.42 * space and abs(v - y) < 0.39 * space
                 and 0.13 < w < 0.44 and 0.08 < h < 0.32]
        if len(slots) != 2:
            continue
        (a, top), (b, bottom) = sorted(slots, key=lambda item: item[1])
        if (abs(a - b) > 0.13 * space or not top < y < bottom
                or not _sharp_strokes(bare, (a + b) / 2, y, space)):
            continue
        center = _half_center(bare, x + space, y, space)
        hollow = center is not None
        if not hollow:
            if not _filled_sharp_head(bare, x, y, space, (a + b) / 2):
                continue
            center = x + 0.55 * space
        elif not 0.25 * space < center - x < 0.8 * space:
            continue
        stem = dict(direction='down', x=x, end=end, length=end - y, marks=[], beam_only=False)
        note = dict(staff=index, staff_ref=staff, cx=center, cy=y, place=4 - 2 * line, sign=1, hollow=hollow,
                    x0=round(x - 0.1 * space), x1=round(center + 0.55 * space), y0=round(y - 0.5 * space),
                    y1=round(y + 0.5 * space), hole=0.3 if hollow else 0, stems=[stem], tails={'down': 0},
                    dot=_half_dot(bare, center + 0.5 * space, y, space), flag_ink=[])
        row.append(note)
        yield note


def _line_flats(layers, staff, index, row):
    """Check for a half note and a flat that a staff line joins together."""
    bare, space = layers['bare'], staff['space']
    strokes = [s for s in layers.get('strokes', ())
               if staff['rows'][0] - space < s['y1'] < staff['rows'][4] + 4 * space]
    for line, y in enumerate(staff['rows']):
        shafts = [s['x'] for s in strokes if 1.05 * space < y - s['y0'] < 1.85 * space
                  and 0.25 * space < s['y1'] - y < 0.8 * space]
        if not shafts:
            continue
        place = 4 - 2 * line
        for stroke in strokes:
            x = stroke['x']
            if (y - stroke['y0'] < 2.1 * space or stroke['y1'] < y
                    or not any(1.5 * space < x - u < 2.4 * space for u in shafts)):
                continue
            near = [n for n in row if -0.3 * space < x - n['cx'] < 1.45 * space and abs(n['cy'] - y) < 0.74 * space]
            if near and (len(near) != 1 or near[0].get('sign') != -1 or round(near[0]['place']) == place):
                continue
            if not _ink_on_line(bare, x, y, space) or not _flat_at_line(bare, x, y, space):
                continue
            cx = _half_center(bare, x, y, space)
            if cx is None:
                continue
            stem = dict(direction='up', x=x, end=stroke['y0'], marks=[], beam_only=False)
            if near:
                # A stroke can continue into the staff above. Keep the measured stem of the chord.
                original = near[0].get('stems', ())
                if (len(original) != 1 or original[0]['direction'] != 'up'
                        or original[0].get('x') is None or abs(original[0]['x'] - x) > 0.4 * space
                        or any(near[0].get('tails', {}).values())):
                    continue
                stem = original[0]
            if stem.get('end') is None or not 2 * space < y - stem['end'] < 6 * space:
                continue
            dotted = _half_dot(bare, x, y, space)
            note = dict(staff=index, staff_ref=staff, cx=cx, cy=y, place=place, sign=-1, hollow=True,
                        x0=round(cx - 0.55 * space), x1=round(x + 0.1 * space),
                        y0=round(y - 0.5 * space), y1=round(y + 0.5 * space), hole=0.3,
                        stems=[dict(stem, length=y - stem['end'])], tails={'up': 0},
                        dot=dotted, dot_sure=dotted, flag_ink=[])
            if (near and any(round(t['place']) == place + 4 and t['hollow']
                             and abs(t['cx'] - cx) < 0.4 * space for t in row)
                    and not any(abs(t['cx'] - cx) < space and abs(t['place'] - place - 2) < 0.6 for t in row)):
                # A line can also hide the middle note of a stack of thirds.
                center = _half_center(bare, x, y - space, space)
                if center is not None and abs(center - cx) < 0.3 * space:
                    yield dict(note, cx=center, cy=y - space, place=place + 2, sign=None,
                               y0=round(y - 1.5 * space), y1=round(y - 0.5 * space),
                               stems=[dict(stem, length=y - space - stem['end'])])
            if near:
                near[0].update(note)
            else:
                row.append(note)
                yield note


def _flat_chords(layers, heads, staff):
    space = staff['space']
    flats = {round(h['place']) for h in heads if h.get('sign') == -1}
    for upper in heads:
        if upper.get('crisp_page') or not upper['stems']:
            continue
        below = [h for h in heads if abs(h['cx'] - upper['cx']) < space
                 and 0.65 * space < h['cy'] - upper['cy'] < 1.35 * space]
        if len(below) != 1:
            continue
        if upper.get('sign') == -1 and not upper['hollow'] and upper['y1'] - upper['y0'] < 0.5 * space:
            # A thin strip between two heads can take the place of the upper head.
            pitch = round(upper['place']) + 1
            if (pitch in flats and upper['stems'][0]['direction'] == 'up'
                    and _flat_place(layers, upper, staff) == pitch):
                center = round(staff['rows'][2] - pitch * space / 2)
                pad = round(0.2 * space)
                ink = layers['bare'][max(0, center - pad):center + pad + 1, upper['x0']:upper['x1']]
                if ink.size and np.count_nonzero(ink) > 0.5 * ink.size:
                    _raise_note(upper, staff, pitch)
                    upper['stems'][0]['length'] = upper['cy'] - upper['stems'][0]['end']
        if upper.get('sign') is not None:
            _opposite_stem(layers, upper, below[0], staff)
            continue
        # A small handwritten flat can touch the upper note or the staff line.
        lower = below[0]
        if (lower.get('sign') is None and len(upper['stems']) == len(lower['stems']) == 1
                and upper['stems'][0]['direction'] == 'up' and lower['stems'][0]['direction'] == 'down'
                and round(upper['place']) - round(lower['place']) == 2
                and (_tapered_flat(layers['bare'], lower, staff)
                     or (lower['hollow'] and _small_flat(layers['bare'], lower, space)))):
            lower['sign'] = -1
            continue
        # A pitch model can spell a flat as a sharp on the note below.
        nn = upper.get('notenet')
        pitch = round(upper['place']) + 1
        if (nn is not None and nn['acc'][1] > 0.90 and pitch in flats
                and upper['stems'][0]['direction'] == 'up' and _flat_place(layers, upper, staff) == pitch):
            _raise_note(upper, staff, pitch)
            upper['sign'] = -1


def _ledger_naturals(layers, heads):
    """Use a printed natural on another staff to check the space above two ledger lines."""
    samples = [h for h in heads if h.get('sign') == 0 and round(h['place']) == 9
               and len(h.get('ledgers') or ()) == 2 and not h['hollow'] and h.get('tails') == {'up': 0}]
    if not samples or not layers.get('strokes'):
        return
    bare = layers['bare']
    for i, staff in enumerate(layers['staves']):
        space = staff['space']
        if space < 10 or not np.isfinite(space):
            continue
        row = [n for n in heads if n['staff'] == i]
        guides = [n for n in row if n.get('tails') == {'up': 1} and round(n['place']) in (8, 9)
                  and len(n.get('ledgers') or ()) == 2]
        if len(guides) < 2:
            continue
        for low in row:
            if (low.get('tails') not in ({'down': 1}, {'down': 0}) or low['hollow'] or low.get('dot')
                    or low['place'] >= 3):
                continue
            x = low['cx']
            near = [n for n in guides if 2 * space < abs(n['cx'] - x) < 6 * space]
            if not any(n['cx'] < x for n in near) or not any(n['cx'] > x for n in near):
                continue
            lines = np.median([sorted(n['ledgers']) for n in near], axis=0)
            y = lines[0] - .4 * space
            upper = [n for n in row if abs(n['cx'] - x) < .65 * space and n['cy'] < low['cy'] - space]
            if upper:
                if (len(upper) != 1 or upper[0].get('sign') != 0 or round(upper[0]['place']) != 8
                        or upper[0]['hollow'] or upper[0].get('tails') != {'up': 0} or upper[0].get('ledgers')):
                    continue
            elif low['tails'] != {'down': 1}:
                continue
            stems = [s for s in layers['strokes'] if s.get('slim') and .4 * space < s['x'] - x < space
                     and 1.6 * space < y - s['y0'] < 2.6 * space and abs(s['y1'] - y) < .65 * space]
            if len(stems) != 1:
                continue
            stem = stems[0]
            cx = stem['x'] - .55 * space
            if not any(.18 < w < .47 and .4 < h < .85 and fill > .7
                       and .7 * space < cx - a < 1.45 * space and abs(y - b) < .25 * space
                       for a, b, w, h, fill in _openings(bare, dict(cx=cx, cy=y), space)):
                continue
            if not _same_natural(bare, samples, i, cx, y, space):
                continue
            if upper:
                upper[0].update(place=9, cx=cx, cy=y, ledgers=list(lines))
            else:
                note = sign_consensus._filled_note(staff, i, cx, y, 9, stem['x'], stem['y0'], 'up', 1)
                note.update(sign=0, ledgers=list(lines), paired_attack=x)
                low['paired_attack'] = x
                heads.append(note)


def _same_natural(bare, samples, index, x, y, space):
    """Compare the note, the natural, and both ledger lines on the same page."""
    def crop(cx, cy, pad):
        a, b = round(cx) - round(1.8 * space) - pad, round(cx) + round(.92 * space) + pad
        t, u = round(cy) - round(1.35 * space) - pad, round(cy) + round(1.38 * space) + pad
        if a >= 0 and t >= 0 and b <= bare.shape[1] and u <= len(bare):
            return bare[t:u, a:b].astype(np.uint8)

    patch = crop(x, y, round(.28 * space))
    if patch is None:
        return False
    for n in samples:
        if n['staff'] == index:
            continue
        tile = crop(n['cx'], n['cy'], 0)
        if tile is not None and tile.std() > 0 and cv2.matchTemplate(patch, tile, cv2.TM_CCOEFF_NORMED).max() > .78:
            return True
    return False


def _repeat_natural(layers, heads, staff):
    """Recover a quarter note when its natural touches two ledger lines."""
    if 'grey' not in layers:
        return
    space = staff['space']
    grey = layers['grey']
    samples = [h for h in heads if h.get('sign') == 0 and h['place'] >= 8 and not h['hollow']
               and len(h.get('ledgers') or ()) >= 2 and not h.get('dot') and h.get('tails') == {'up': 0}
               and len(h['stems']) == 1 and h['stems'][0]['direction'] == 'up']
    for sample in samples:
        # Use the printed note and its natural together as the template.
        x, y = sample['cx'], sample['cy']
        a, b = round(x - 1.8 * space), round(x + space)
        t, u = round(y - 2 * space), round(y + 1.5 * space)
        pad, drift = round(0.8 * space), round(0.23 * space)
        if a < 0 or b > grey.shape[1] or t < drift or u + drift > grey.shape[0]:
            continue
        tile = grey[t:u, a:b]
        if tile.std() < 20:
            continue
        for lower in heads:
            if (sample.get('triplet') or lower.get('triplet')
                    or not 3 * space < lower['cx'] - x < 16 * space or lower['hollow'] or lower.get('dot')
                    or lower.get('tails') != {'down': 0} or len(lower['stems']) != 1
                    or lower['stems'][0]['direction'] != 'down' or lower['cy'] - y < 2 * space):
                continue
            # An existing upper voice at this attack excludes a missing note.
            if any(abs(h['cx'] - lower['cx']) < space and any(s['direction'] == 'up' for s in h['stems'])
                   for h in heads):
                continue
            shift = round(lower['cx'] - x)
            left, right = a + shift - pad, b + shift + pad
            if left < 0 or right > grey.shape[1]:
                continue
            patch = grey[t - drift:u + drift, left:right]
            scores = cv2.matchTemplate(patch, tile, cv2.TM_CCOEFF_NORMED)
            _, score, _, (i, j) = cv2.minMaxLoc(scores)
            if score < 0.9:
                continue
            dx, dy = left + i - a, j - drift
            note = dict(staff=sample['staff'], staff_ref=staff, cx=x + dx, cy=y + dy, place=sample['place'],
                        x0=sample['x0'] + dx, x1=sample['x1'] + dx, y0=sample['y0'] + dy, y1=sample['y1'] + dy,
                        hollow=False, hole=0.0, tails={'up': 0}, dot=False, flag_ink=[], sign=0,
                        ledgers=[line + dy for line in sample['ledgers']], paired_attack=lower['cx'])
            # Require the opening of the natural at the repeated note.
            if not any(0.19 < w < 0.52 and 0.42 < h < 0.88 and fill > 0.72
                       and 0.85 * space < note['cx'] - cx < 2 * space and abs(note['cy'] - cy) < 0.35 * space
                       for cx, cy, w, h, fill in _openings(layers['bare'], note, space)):
                continue
            stem = sample['stems'][0]
            note['stems'] = [dict(direction='up', x=stem['x'] + dx, end=stem['end'] + dy,
                                  length=y - stem['end'], marks=[], beam_only=False)]
            lower['paired_attack'] = lower['cx']
            yield note


def _tilted_ledger_sharp(bare, note, space):
    """Check the four strokes around the opening of a tilted sharp on a ledger line."""
    x, y = note['cx'], note['cy']
    left, top = max(0, round(x - 5 * space)), max(0, round(y - 2 * space))
    patch = bare[top:round(y + 2 * space), left:round(x - 0.9 * space)]
    if patch.shape[1] < 2 * space or not patch.size:
        return False
    _, labels, stats, centers = cv2.connectedComponentsWithStats(1 - patch, connectivity=4)
    for num, ((a, b, w, h, area), (u, v)) in enumerate(zip(stats[1:], centers[1:]), 1):
        if (not 0.10 * space ** 2 <= area <= 0.48 * space ** 2
                or not 1.9 * space < x - left - u < 3.4 * space
                or abs(y - top - v) > 0.32 * space):
            continue
        points = cv2.findNonZero((labels[b:b+h, a:a+w] == num).astype(np.uint8))
        (cx, cy), (width, height), angle = cv2.minAreaRect(points)
        if width < height:
            angle += 90
            width, height = height, width
        angle = (angle + 90) % 180 - 90
        if (not 6 < abs(angle) < 35 or not 0.6 * space < width < 1.1 * space
                or not 0.2 * space < height < 0.5 * space):
            continue
        # Rotate the opening to the horizontal. Use 28 pixels per staff space.
        cosine, sine = np.cos(np.deg2rad(angle)) * space / 28, np.sin(np.deg2rad(angle)) * space / 28
        mat = np.float32([[cosine, -sine, a + cx - 50 * (cosine - sine)],
                          [sine, cosine, b + cy - 50 * (cosine + sine)]])
        ink = cv2.warpAffine(patch, mat, (101, 101), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        # A natural lacks two ends. A ledger line can extend only one crossbar.
        if (all((ink[i:j, l:r].sum(axis=1) >= 2).mean() >= 0.60
                for i, j in ((19, 39), (62, 79)) for l, r in ((33, 47), (57, 71)))
                and all((ink[i:j, l:r].sum(axis=0) >= 3).mean() >= 0.65
                        for i, j in ((38, 48), (53, 64)) for l, r in ((20, 36), (65, 80)))):
            return True
    return False


def _ledger_sharp(layers, note, space):
    """Check for a damaged sharp that touches the ledger line."""
    from . import classify

    x, y = note['cx'], note['cy']
    left, top = max(0, round(x - 3.55 * space)), max(0, round(y - 1.5 * space))
    right = round(note['x0'] - 0.24 * space)
    if right <= left:
        return False
    patch = layers['bare'][top:round(y + 1.5 * space), left:right]
    if not patch.size:
        return False
    _, _, stats, centers = cv2.connectedComponentsWithStats(patch)
    for (a, _, w, h, area), (u, v) in zip(stats[1:], centers[1:]):
        if not (a + w == patch.shape[1] and 0.30 * space ** 2 < area < 1.5 * space ** 2
                and 1.2 * space < w < 3 * space and 1.3 * space < h < 2.5 * space
                and abs(top + v - y) < 0.6 * space):
            continue
        # The line moves the center of the ink. Both models must find the sharp at several nearby points.
        points = [(note['staff'], left + u + dx * space, y + dy * space)
                  for dx in (-0.2, 0, 0.2) for dy in (-0.15, 0, 0.15)]
        for weights in (classify.load_hand_weights(), classify.load_weights()):
            if weights is None:
                return False
            scores = classify.classify_points(layers, points, weights)[:, 9]
            if np.count_nonzero(scores > 0.8) < 2:
                break
        else:
            return True
    return False
