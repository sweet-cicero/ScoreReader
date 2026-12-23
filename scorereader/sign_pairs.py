"""Match each printed accidental to a notehead in a chord."""

from itertools import combinations

import cv2
import numpy as np


def _marks(bare, x, y, space, sign, gap, trim=0.45, limit=4.7):
    """Measure the sign centers in staff spaces from the upper head."""
    left = max(0, round(x - limit * space))
    top = max(0, round(y - 3.4 * space))
    right = max(0, round(x - trim * space))
    tile = bare[top:round(y + (gap + 3) * space), left:right]
    if not tile.size:
        return []
    stats = cv2.connectedComponentsWithStats(tile.astype(np.uint8, copy=False))[2]
    marks = []
    for col, row, w, h, area in stats[1:]:
        width, height = w / space, h / space
        dx = (x - col - w / 2 - left) / space
        # The bowl of a flat gives its pitch. The shaft extends above the bowl.
        center = h - 0.45 * space if sign == -1 else h / 2
        dy = (top + row + center - y) / space
        if (0.77 <= dx <= 3.6 and -0.45 <= dy <= gap + 0.65
                and 0.48 <= width <= (2.2 if sign == 1 else 1.45)
                and (1.05 if sign == -1 else 1.46) <= height <= (4.24 if sign == 1 else 3.25)
                and 0.28 <= area / w / h <= 0.72 and width <= height):
            marks.append((dx, dy, width, height))
    return marks


def _flat_below(bare, staff, upper, right, heads):
    """Restore the third head in a cluster of three consecutive pitches."""
    space = staff['space']
    x = upper['cx']
    if (not 0.8 * space < right['cx'] - x < 1.35 * space
            or not right.get('from_orphan_stem') or not upper.get('from_long_stem_grid')
            or upper['hollow'] or right['hollow'] or len(upper['stems']) != 1):
        return
    stem = upper['stems'][0]
    if stem['direction'] != 'up' or not x < stem['x'] < right['cx']:
        return
    place = round(upper['place']) - 2
    y = staff['rows'][2] - place * space / 2
    column = [h for h in heads if h['staff'] == upper['staff'] and abs(h['cx'] - x) < 0.45 * space]
    if any(round(h['place']) == place for h in column):
        return
    # The same stem must continue to a lower head. Otherwise the right head can have its own down stem.
    below = [h for h in column if h['cy'] > y + 0.65 * space and any(
        s['direction'] == 'up' and abs(s['x'] - stem['x']) < 0.15 * space for s in h.get('stems', ()))]
    if not below:
        return
    for cy in (y, y - space):
        core = bare[round(cy - 0.28 * space):round(cy + 0.28 * space),
                    round(x - 0.35 * space):round(x + 0.35 * space)]
        if not core.size or np.mean(core != 0) < 0.8:
            return
    delta = round(y - upper['cy'])
    added = dict(upper, place=place, cy=y, y0=upper['y0'] + delta, y1=upper['y1'] + delta,
                 stems=[dict(stem, length=y - stem['end'])], paired_attack=x, sign=-1)
    heads.append(added)
    for head in [upper, right, *below]:
        head['paired_attack'] = x
    upper['sign'] = None
    right.update(sign=None, stems=[dict(stem, length=right['cy'] - stem['end'])], tails=dict(upper['tails']))


def _sharp_rows(bare, upper, x, y, space, dx):
    """Locate the openings between the two uprights of one or two sharps."""
    from .scan_chords import _openings

    rows = set()
    for u, v, width, height, fill in _openings(bare, upper, space):
        row = round((v - y) / space)
        if (row in (0, 1) and abs((v - y) / space - row) < 0.27
                and abs((x - u) / space - dx) < 0.16
                and 0.2 < width < 0.58 and 0.4 < height < 0.9 and fill > 0.6):
            rows.add(row)
    return rows


def _separate(bare, staff, upper, lower, gap, heads):
    """Keep separate signs if the paper has ink at both pitches."""
    space = staff['space']
    sign = upper['sign']
    # An orphan stem can cause two sharp readings on one flat. Preserve both for the stem check.
    if sign == 1 and upper.get('from_orphan_stem') and lower.get('from_orphan_stem'):
        return
    x = min(upper['cx'], lower['cx'])
    y = staff['rows'][2] - round(upper['place']) * space / 2
    marks = _marks(bare, x, y, space, sign, gap)
    # A touching note can hide the nearest sign. Exclude more of the notehead.
    if not marks or any(m[0] > 2.2 for m in marks):
        other = _marks(bare, x, y, space, sign, gap, 0.8)
        if len(other) > len(marks) and (marks or (sign == 1 and min(m[1] for m in other) > 0.75)):
            marks = other
    if not marks or max(m[1] for m in marks) - min(m[1] for m in marks) >= 0.3:
        return
    dx, dy, _, _ = max(marks, key=lambda m: m[2])
    if gap == 0:
        left, right = sorted((upper, lower), key=lambda h: h['cx'])
        # A split sign can give the reader a false head inside the sign.
        if dx < 0.95:
            left['sign'] = None
        else:
            down = [h for h in (left, right) if any(t['direction'] == 'down' for t in h.get('stems', ()))]
            extra = down[0] if len(down) == 1 else right
            extra['sign'] = None
    elif gap == 1 and 0.30 < dy < 0.75:
        # A ledger line can extend a single sharp above its opening.
        if (sign == 1 and len(marks) == 1 and 3.2 < marks[0][3] < 4.1 and marks[0][2] < 1.4
                and _sharp_rows(bare, upper, x, y, space, dx) == {1}):
            upper['sign'] = None
        return
    elif dy > gap / 2 + 0.04:
        upper['sign'] = None
        if sign == -1 and gap == 0.5 and 0.85 < dy < 1.2:
            _flat_below(bare, staff, upper, lower, heads)
    elif dy < gap / 2 - 0.04:
        lower['sign'] = None


def _filled(bare, x, y, space):
    core = bare[round(y - 0.28 * space):round(y + 0.28 * space),
                round(x - 0.32 * space):round(x + 0.32 * space)]
    body = bare[round(y - 0.36 * space):round(y + 0.36 * space),
                round(x - 0.56 * space):round(x + 0.56 * space)]
    return core.size and body.size and np.mean(core != 0) >= 0.80 and np.mean(body != 0) >= 0.68


def _missing_third(bare, staff, note, heads, marks):
    """Check for a filled head at the pitch of the natural on a merged chord."""
    if (note.get('hollow') or len(note.get('stems', ())) != 1 or 'y0' not in note
            or len(marks) != 1):
        return
    dx, dy, width, height = marks[0]
    offset = round(dy - 2)
    if (abs(offset) != 1 or abs(dy - 2 - offset) > 0.26 or not 2.25 <= height <= 3.35
            or not 0.55 < width < 1.3 or dx > 1.9):
        return
    space = staff['space']
    x = note['cx']
    place = round(note['place'])
    y = staff['rows'][2] - place * space / 2
    if not _filled(bare, x, y, space) or not _filled(bare, x, y + offset * space, space):
        return
    own = [h for h in heads if h['staff'] == note['staff'] and abs(h['cx'] - x) < 0.85 * space]

    def occupied(step):
        return any(h is not note and abs(h['cy'] - y - step * space) < 0.53 * space for h in own)

    if occupied(offset):
        return
    stem = note['stems'][0]
    # A down stem starts on the top note. An up stem starts on the bottom note.
    toward = 1 if stem['direction'] == 'down' else -1
    if offset != toward and not occupied(2 * offset):
        return
    extra = [offset]
    if offset == toward and not occupied(-offset) and _filled(bare, x, y - offset * space, space):
        extra.append(-offset)
    for step in extra:
        cy = y + step * space
        heads.append(dict(staff=note['staff'], staff_ref=staff, cx=x, cy=cy, place=place - 2 * step,
                          x0=round(x - 0.6 * space), x1=round(x + 0.6 * space),
                          y0=round(cy - 0.5 * space), y1=round(cy + 0.5 * space),
                          hollow=False, hole=0, stems=[dict(stem, length=abs(stem['end'] - cy))],
                          tails=dict(note['tails']), dot=False, ledgers=[], flag_ink=[],
                          sign=0 if step == offset else None, paired_attack=x))
    note.update(sign=None, paired_attack=x)


def _opposite_stem(bare, x, y, space, side):
    """Find the opposite stem. A slanted stem can cross the note center."""
    rows = np.arange(round(4.1 * space))
    cols = np.arange(round(-0.25 * space), round(0.82 * space))
    ys = round(y) + side * rows
    xs = round(x) - side * cols
    if min(ys) < 0 or max(ys) >= bare.shape[0] or min(xs) < space or max(xs) + space >= bare.shape[1]:
        return
    start = round(0.42 * space)
    best = None
    for slope in (0, 0.12, -0.12):
        shifts = np.rint(rows * slope).astype(int)
        shaft = bare[ys[:, None], xs[None, :] + shifts[:, None]]
        shaft = cv2.dilate(shaft, np.ones((1, 3), np.uint8))
        stops = np.argmax(np.vstack((shaft[start:] == 0, np.ones((1, len(cols)), bool))), axis=0)
        if stops.max() < 1.12 * space:
            continue
        col = round(np.flatnonzero(stops > 0.95 * stops.max()).mean())
        if stops[col] < 1.12 * space:
            continue
        end = int(ys[start + stops[col] - 1])
        if not best or abs(end - y) > best['length']:
            best = dict(direction='down' if side > 0 else 'up', x=int(xs[col]), end=end,
                        length=abs(end - y), marks=[], beam_only=False)
    return best


def _sharp_below(bare, staff, note, heads, marks):
    """Check the stem and ink of a missing note in the other voice."""
    if len(marks) != 1 or len(note.get('stems', ())) != 1 or note.get('hollow'):
        return
    dx, dy, width, height = marks[0]
    if (note['stems'][0]['direction'] != 'up' or abs(dy - 3) > 0.26
            or dx > 2.25 or width < 0.55 or height < 1.65):
        return
    space = staff['space']
    x = note['cx']
    place = round(note['place']) - 2
    y = staff['rows'][2] - place * space / 2
    if any(h['staff'] == note['staff'] and abs(h['cx'] - x) < 0.9 * space and abs(h['cy'] - y) < 0.5 * space
           for h in heads):
        return
    stem = _opposite_stem(bare, x, y, space, 1)
    if not stem:
        return
    cx = x + max(-0.4 * space, min(0.4 * space, stem['x'] - x + 0.5 * space))
    if not _filled(bare, cx, y, space):
        return
    count = note.get('tails', {}).get('up', 0)
    flags = 0
    if count:
        # Only copy the beam count if a second beam reaches the opposite stem.
        end = stem['end']
        strip = bare[round(end - 0.4 * space):round(end + 0.4 * space),
                     round(stem['x'] - 1.4 * space):round(stem['x'] + 1.4 * space)]
        if strip.size and np.count_nonzero(strip.any(axis=0)) > space:
            flags = count
    heads.append(dict(staff=note['staff'], staff_ref=staff, cx=cx, cy=y, place=place,
                      x0=round(cx - 0.6 * space), x1=round(cx + 0.6 * space),
                      y0=round(y - 0.5 * space), y1=round(y + 0.5 * space),
                      hollow=False, hole=0, stems=[stem], tails={stem['direction']: flags},
                      dot=False, ledgers=[], flag_ink=[], sign=note['sign'], paired_attack=x))
    note.update(sign=None, paired_attack=x)


def _collapsed_flat(bare, staff, note, heads, marks):
    """Check a flat when the reader gives both voices the pitch of the lower note."""
    if (len(marks) != 1 or note.get('hollow') or len(note.get('stems', ())) != 1
            or note['stems'][0]['direction'] != 'up' or 'y1' not in note):
        return
    space = staff['space']
    _, dy, _, height = marks[0]
    place = round(note['place'])
    x, y = note['cx'], staff['rows'][2] - place * space / 2
    if (not 0.7 < dy < 1.3 or height < 1.6 or note['y1'] >= y - 0.08 * space
            or not y - 1.55 * space < note['y0'] < y - 0.75 * space):
        return
    if not any(round(h['place']) == place and abs(h['cx'] - x) < 0.25 * space
               and any(t['direction'] == 'down' for t in h.get('stems', ())) for h in heads):
        return
    if any(round(h['place']) == place + 2 and abs(h['cx'] - x) < 0.65 * space for h in heads):
        return
    center = y - space
    core = bare[round(center - 0.2 * space):round(center + 0.2 * space),
                round(x - 0.4 * space):round(x + 0.4 * space)]
    if core.size and np.mean(core != 0) > 0.6:
        note.update(place=place + 2, cy=center)
        note['stems'][0]['length'] = center - note['stems'][0]['end']


def _hollow_at_line(bare, x, y, space):
    """Look for the two parts of a slanted opening across a staff line."""
    from .scan_chords import _openings

    offsets = []
    for u, v, width, height, fill in _openings(bare, dict(cx=x, cy=y), space):
        dx, dy = (u - x) / space, (v - y) / space
        if (0.1 < width < 0.9 and 0.1 < height < 0.38 and fill > 0.45
                and abs(dx) < 0.45 and 0.08 < abs(dy) < 0.34):
            offsets.append((dx, dy))
    return any(0.15 < a - b < 0.8 for a, u in offsets for b, v in offsets if u < 0 < v)


def _missing_half(bare, staff, note, heads, marks):
    """Restore a half note if the staff line divides its opening."""
    if not note.get('hollow') or len(marks) != 1 or len(note.get('stems', ())) != 1:
        return
    _, dy, _, _ = marks[0]
    step = 3 if note['sign'] == -1 else -2
    place = round(note['place']) - step
    if place % 2 or abs(place) > 4 or abs(dy - 2 - step / 2) > 0.23:
        return
    space = staff['space']
    x, y = note['cx'], staff['rows'][2] - place * space / 2
    if any(h['staff'] == note['staff'] and abs(h['cx'] - x) < 0.9 * space and abs(h['cy'] - y) < 0.5 * space
           for h in heads):
        return
    if not _hollow_at_line(bare, x, y, space):
        return
    stem = note['stems'][0]
    if step > 0:
        if stem['direction'] != 'up':
            return
        link = bare[round(note['cy']):round(y), round(x + 0.15 * space):round(x + 0.8 * space)]
        if not link.size or np.max(np.mean(link != 0, axis=0)) < 0.9:
            return
        shaft = dict(stem, length=y - stem['end'])
    else:
        shaft = _opposite_stem(bare, x, y, space, -1)
        if not shaft or stem['direction'] == 'up':
            return
    heads.append(dict(staff=note['staff'], staff_ref=staff, cx=x, cy=y, place=place,
                      x0=round(x - 0.6 * space), x1=round(x + 0.6 * space),
                      y0=round(y - 0.5 * space), y1=round(y + 0.5 * space),
                      hollow=True, hole=note.get('hole', 0), stems=[shaft], tails={'up': 0},
                      dot=False, ledgers=[], flag_ink=[], sign=note['sign'], paired_attack=x))
    note.update(sign=None, paired_attack=x)


def _broken_sharp(bare, x, y, space):
    """Find two separate crossbars when the scan loses both uprights between them."""
    top = max(0, round(y - 2 * space))
    left = max(0, round(x - 2.7 * space))
    patch = bare[top:round(y + 2 * space), left:round(x - 0.72 * space)]
    if not patch.size:
        return False
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(patch.astype(np.uint8, copy=False))
    bars = []
    for label, (a, b, w, h, _) in enumerate(boxes[1:], 1):
        if not (0.55 * space < w < 1.42 * space and 0.72 * space < h < 1.8 * space):
            continue
        # The horizontal strokes are thicker than the remaining pieces of the uprights.
        widths = (labels[b:b + h, a:a + w] == label).sum(axis=1)
        thick = np.flatnonzero(widths >= 0.55 * w)
        if 0.12 * space <= len(thick) <= 0.5 * space:
            bars.append((a + w / 2, top + b + np.mean(thick) - y))
    if len(bars) != 2:
        return False
    (x1, y1), (x2, y2) = sorted(bars, key=lambda bar: bar[1])
    return (abs(x2 - x1) < 0.2 * space and 0.58 * space < y2 - y1 < 1.2 * space
            and abs(y1 + y2) < 0.4 * space)


def _staggered_sharps(bare, marks, x, y, space):
    """Check for two separate sharps before notes a third apart."""
    if len(marks) != 2:
        return False
    first, second = sorted(marks)
    if not 0.95 < second[0] - first[0] < 1.8 or second[0] <= 2.6:
        return False
    for row, (dx, dy, width, height) in enumerate((first, second)):
        if (abs(dy - row - 2) > 0.28 or not 0.8 < width < 1.5 or not 2.25 < height < 3.4):
            return False
        # The lower sharp can lie beyond the normal search area of a single sign.
        center = dict(cx=x - dx * space, cy=y + row * space)
        if row not in _sharp_rows(bare, center, x, y, space, dx):
            return False
    return True


def _transfer(bare, staff, note, heads, all_heads):
    """Move a single sign to the pitch at the center of its ink."""
    space = staff['space']
    place = round(note['place'])
    near = [h for h in heads if abs(h['cx'] - note['cx']) < 0.55 * space
            and abs(place - round(h['place'])) in (2, 3)]
    x = note['cx']
    y = staff['rows'][2] - (place / 2 + 2) * space
    marks = _marks(bare, x, y, space, note['sign'], 4, 0.8)
    if (note['sign'] == 1 and len(near) == 1 and near[0].get('sign') is None
            and place - round(near[0]['place']) == 2 and _staggered_sharps(bare, marks, x, y + 2 * space, space)):
        near[0]['sign'] = 1
        return
    if not marks and note['sign'] == 0:
        # Exclude the stem when it touches the right stroke of a natural.
        marks = _marks(bare, x, y, space, 0, 4, 1.0)
    if not marks and note['sign'] == 1:
        # A ledger line can join the sharp to a barline.
        marks = _marks(bare, x, y, space, 1, 4, 0.8, 2.25)
    marks = [m for m in marks if m[0] <= 2.6 and abs(m[1] - 2) < 1.8]
    if (note['sign'] == 1 and len(near) == 1 and near[0].get('sign') is None
            and (not marks or (len(marks) == 1 and marks[0][3] < 1.8))):
        # One crossbar can look like a complete sign on the adjacent note.
        if _broken_sharp(bare, x, y + 2 * space, space):
            return
        if _broken_sharp(bare, x, staff['rows'][2] - round(near[0]['place']) * space / 2, space):
            near[0]['sign'], note['sign'] = 1, None
            return
    if len(marks) != 1:
        return
    dx, dy, width, height = marks[0]
    if (note['sign'] == 1 and note.get('crisp_page') and 3.35 < height < 4.1 and width < 1.36
            and abs(dy - 2.5) < 0.18 and dx < 2.3 and len(near) == 1
            and round(near[0]['place']) == place - 2 and near[0].get('sign') is None
            and _sharp_rows(bare, note, x, y + 2 * space, space, dx) == {0, 1}):
        # Two printed sharps can share the middle crossbar.
        near[0]['sign'] = 1
        return
    if width >= 1.6 or height > 3.3 or dx >= 2.4:
        return
    tolerance = 0.3 if len(near) == 1 and note['sign'] != 0 else 0.25
    candidates = [h for h in near if abs((place - round(h['place'])) / 2 - (dy - 2)) < tolerance]
    if len(candidates) == 1 and candidates[0].get('sign') is None:
        candidates[0]['sign'], note['sign'] = note['sign'], None
    elif not candidates and note.get('hollow') and note['sign'] in (-1, 0):
        _missing_half(bare, staff, note, all_heads, marks)
    elif not candidates and note['sign'] == -1:
        _collapsed_flat(bare, staff, note, heads, marks)
    elif not candidates and note['sign'] == 0:
        _missing_third(bare, staff, note, all_heads, marks)
    elif not candidates and note['sign'] == 1:
        _sharp_below(bare, staff, note, all_heads, marks)


def _natural_above(bare, staff, note, heads):
    """Check for a filled head that touches the top of a whole note."""
    stems = note.get('stems', ())
    if (not note.get('hollow') or len(stems) > 1 or note.get('tails', {}).get('up') or 'y0' not in note
            or note['cy'] - note['y0'] < 1.2 * staff['space']):
        return
    space = staff['space']
    place = round(note['place']) + 2
    x, y = note['cx'], staff['rows'][2] - place * space / 2
    if any(h['staff'] == note['staff'] and abs(h['cx'] - x) < space and abs(h['cy'] - y) < 0.5 * space
           for h in heads):
        return
    marks = _marks(bare, x, y - space, space, 0, 2, 1.0)
    if len(marks) != 1:
        return
    dx, dy, width, height = marks[0]
    if not (abs(dy - 1) < 0.17 and 1.1 < dx < 1.9 and 2.3 < height < 3.4 and 0.55 < width < 1.3):
        return
    if note.get('sign') is None:
        # A natural has a shaft above the left side and below the right side.
        # A sharp has both shafts at each end.
        sx = x - dx * space
        sy = y + (dy - 1) * space
        left, right = max(0, round(sx - 0.52 * space)), round(sx + 0.52 * space)
        for side in (-1, 1):
            row = round(sy + side * space)
            pad = round(0.22 * space)
            tip = bare[max(0, row - pad):row + pad, left:right]
            if side < 0:
                tip = tip[:, ::-1]
            half = tip.shape[1] // 2
            if (not half or np.count_nonzero(tip[:, :half]) > 0.05 * tip.size
                    or np.count_nonzero(tip[:, half:].any(axis=1)) < 0.34 * space):
                return
    # The filled head sits to the left of its up stem. The whole note has no stem.
    core = bare[round(y - 0.25 * space):round(y + 0.25 * space),
                round(x - 0.4 * space):round(x + 0.08 * space)]
    if not core.size or np.mean(core != 0) < 0.86:
        return
    left = round(x + 0.12 * space)
    top = max(0, round(y - 4.3 * space))
    shaft = bare[top:round(y - 0.34 * space), left:round(x + 0.9 * space)]
    if not shaft.size:
        return
    counts = np.count_nonzero(shaft, axis=0)
    if counts.max() < 2.3 * space:
        return
    col = int(np.argmax(counts))
    end = top + int(np.flatnonzero(shaft[:, col])[0])
    stem = dict(direction='up', x=left + col, end=end, length=y - end, marks=[], beam_only=False)
    if stems and (stems[0]['direction'] != 'up' or abs(stems[0]['x'] - stem['x']) > 0.15 * space
                  or abs(stems[0]['end'] - end) > 0.3 * space):
        return
    cx = stem['x'] - 0.55 * space
    heads.append(dict(staff=note['staff'], staff_ref=staff, cx=cx, cy=y, place=place, hollow=False, hole=0,
                      x0=round(cx - 0.6 * space), x1=round(cx + 0.6 * space),
                      y0=round(y - 0.5 * space), y1=round(y + 0.5 * space),
                      stems=[stem], tails={'up': 0}, dot=False, ledgers=[], flag_ink=[], sign=0, paired_attack=x))
    note.update(sign=None, paired_attack=x, y0=round(note['cy'] - 0.5 * space), stems=[], tails={})


def _move_head(note, staff, x, place):
    space = staff['space']
    y = staff['rows'][2] - place * space / 2
    note.update(place=place, cx=x, cy=y,
                x0=round(x - 0.6 * space), x1=round(x + 0.6 * space),
                y0=round(y - 0.46 * space), y1=round(y + 0.46 * space))
    note['stems'] = [dict(s, length=abs(y - s['end'])) for s in note['stems']]


def _joined_half_notes(bare, staff, note, heads):
    """Find the natural when its lower stroke touches a half note in a chord."""
    from .scan_chords import _openings

    space = staff['space']
    place = round(note['place'])
    if (not note.get('hollow') or place % 2 == 0 or len(note['stems']) != 1
            or note['stems'][0].get('direction') != 'up' or note['stems'][0].get('end') is None):
        return
    stem = note['stems'][0].get('x')
    if stem is None or not 0.60 * space < stem - note['cx'] < 1.08 * space:
        return
    # The merged head extends to the left. Measure from the shared stem.
    x = stem - 0.46 * space
    y = staff['rows'][2] - place * space / 2
    column = [h for h in heads if h is not note and h['staff'] == note['staff']
              and abs(h['cx'] - x) < 0.55 * space and place - 3 <= round(h['place']) <= place - 1]
    if len(column) != 1:
        return
    lower = column[0]
    if (not lower.get('hollow') or lower.get('sign') is not None or round(lower['place']) == place - 1
            or len(lower.get('stems', ())) != 1 or lower['stems'][0].get('direction') != 'up'
            or lower['stems'][0].get('x') is None or lower['stems'][0].get('end') is None
            or abs(lower['stems'][0]['x'] - stem) > 0.12 * space):
        return
    marks = _marks(bare, x, y - 2 * space, space, 0, 4, 0.8)
    if len(marks) != 1:
        return
    dx, dy, width, height = marks[0]
    if not (1.0 < dx < 1.5 and 2.34 < dy < 2.66 and 0.5 < width < 1.1 and 2.2 < height < 2.9):
        return
    # Ink divides the opening of the natural at the staff line. Find the lower head below that line.
    holes = [((x - u) / space, (v - y) / space) for u, v, w, h, _ in _openings(bare, note, space)
             if 0.18 < w < 0.56 and 0.05 < h < 0.36]
    if not all(any(abs(u - dx) < 0.2 and abs(v - row) < 0.13 for u, v in holes) for row in (0.33, 0.7)):
        return
    if any(abs(u) < 0.45 and 1.22 < v < 1.78 for u, v in holes):
        if any(h.get('x1', 0) - h.get('x0', 0) > 1.85 * space
               and h.get('y1', 0) - h.get('y0', 0) > 1.38 * space for h in (note, lower)):
            _move_head(note, staff, x, place - 1)
            _move_head(lower, staff, x, place - 3)
        return
    # A stem search can divide one head into two. Check the white space before the next real note.
    if (round(lower['place']) != place - 2 or abs(lower['cx'] - note['cx']) > 0.12 * space
            or not any(h['staff'] == note['staff'] and round(h['place']) == place - 4
                       and h.get('hollow') and abs(h['cx'] - x) < 0.4 * space
                       and any(s.get('x') == stem for s in h.get('stems', ())) for h in heads)):
        return
    band = bare[round(y + 1.04 * space):round(y + 1.4 * space),
                max(0, round(x - 0.5 * space)):round(x + 0.22 * space)]
    if (band.size and not band.any()
            and all(any(abs(u) < 0.45 and abs(v - row) < 0.13 for u, v in holes) for row in (0.33, 0.7))):
        _move_head(note, staff, x, place - 1)
        heads[:] = [h for h in heads if h is not lower]


def _printed_natural(bare, staff, note, heads):
    """Use the center of a printed natural to separate notes in a chord."""
    from .scan_chords import _openings

    space = staff['space']
    place = round(note['place'])
    x = note['cx']
    y = staff['rows'][2] - place * space / 2
    if not note.get('crisp_page') or not note.get('stems') or 'y0' not in note:
        return
    # If the scanner finds both stems on one head, measure from the center of the chord.
    stems = {s['direction']: s for s in note['stems']}
    if len(stems) == 2 and not note['hollow']:
        if not 0.86 * space < stems['up']['x'] - stems['down']['x'] < 1.36 * space:
            return
        x = (stems['up']['x'] + stems['down']['x']) / 2
    marks = _marks(bare, x, y - 2 * space, space, 0, 4, 0.8)
    if not marks:
        _joined_half_notes(bare, staff, note, heads)
        return
    if len(marks) != 1:
        return
    dx, dy, width, height = marks[0]
    if not (0.95 < dx < 1.85 and 0.5 < width < 1.18 and 2.2 < height < 3.22):
        return
    # A natural one step below the detected pitch can touch a staff line.
    column = [h for h in heads if h is not note and h['staff'] == note['staff']
              and abs(h['cx'] - x) < 0.55 * space]
    if note['hollow']:
        if (not 2.34 < dy < 2.67 or place % 2 == 0 or len(stems) != 1
                or not any(round(h['place']) in (place - 3, place + 1) for h in column)
                or any(round(h['place']) == place - 1 for h in column)):
            return
        # The staff line divides the central opening of the natural in two.
        holes = [(v - y) / space for u, v, w, h, _ in _openings(bare, note, space)
                 if abs((x - u) / space - dx) < 0.34 and 0.1 < w < 0.62 and 0.09 < h < 0.39]
        if not (any(0.18 < v < 0.45 for v in holes) and any(0.56 < v < 0.84 for v in holes)):
            return
        # A quarter note below two whole notes has its own down stem.
        if ('down' in stems and note['y1'] - note['y0'] > 1.55 * space
                and any(h['hollow'] and not h['stems'] and round(h['place']) == place + 1 for h in column)
                and any(not h['hollow'] and round(h['place']) == place - 3 and any(
                    abs(s['x'] - stems['down']['x']) < 0.15 * space for s in h['stems']) for h in column)):
            note.update(stems=[], tails={})
        _move_head(note, staff, x, place - 1)
        return
    if note['y1'] - note['y0'] < 1.45 * space:
        return
    if len(stems) == 1 and not column and 'down' in stems and 1.25 < dy < 1.8:
        # A filled third can merge into one tall component at the middle pitch.
        if not all(_filled(bare, x, y + side * space / 2, space) for side in (-1, 1)):
            return
        if not any(abs((x - u) / space - dx) < 0.12 and -0.64 < (v - y) / space < -0.36
                   and 0.23 < w < 0.66 and 0.33 < h < 0.78 for u, v, w, h, _ in _openings(bare, note, space)):
            return
        if any(_filled(bare, x, y + side * 1.25 * space, space) for side in (-1, 1)):
            return
        other = dict(note, sign=None, paired_attack=x)
        _move_head(other, staff, x, place - 1)
        heads.append(other)
        note['paired_attack'] = x
        _move_head(note, staff, x, place + 1)
    elif (len(stems) == 2 and len(column) == 1 and 2.35 < dy < 2.67 and not column[0]['hollow']
          and column[0].get('sign') is None and round(column[0]['place']) == place - 2
          and all(_filled(bare, x, y + step * space / 2, space) for step in (-1, 1, 3))):
        # The upper two notes share the up stem. The lower note takes the down stem.
        low = column[0]
        high = dict(low, paired_attack=x)
        _move_head(high, staff, x, place + 1)
        heads.append(high)
        tails = note.get('tails') or {}
        low.update(stems=[stems['down']], tails={'down': tails.get('down', 0)}, paired_attack=x)
        note.update(stems=[stems['up']], tails={'up': tails.get('up', 0)}, paired_attack=x)
        _move_head(note, staff, x, place - 1)
        _move_head(low, staff, x, place - 3)


def _whole_below_half(bare, staff, note, row, heads):
    """Find the opening in the sharp and the opening in a whole note below a half note."""
    from .paired_notes import _whole
    from .scan_chords import _openings

    space = staff['space']
    x, place = note['cx'], round(note['place'])
    if len(note['stems']) != 1 or note['stems'][0]['direction'] != 'up':
        return
    lower = place - 2
    y = staff['rows'][2] - lower * space / 2
    if any(h is not note and abs(h['cx'] - x) < space and abs(h['cy'] - y) < 0.72 * space for h in row):
        return
    marks = _marks(bare, x, y - 2 * space, space, 1, 3, 0.7)
    if len(marks) != 1:
        return
    dx, dy, width, height = marks[0]
    if not (1.12 < dx < 2 and abs(dy - 2) < 0.2 and 0.9 < width < 1.5 and 2.3 < height < 3.4):
        return
    holes = list(_openings(bare, dict(cx=x, cy=y), space))
    if not any(abs((x - u) / space - dx) < 0.2 and abs(v - y) < 0.16 * space
               and 0.2 < w < 0.65 and 0.25 < h < 0.7 for u, v, w, h, _ in holes):
        return
    for u, v, w, h, fill in holes:
        if (abs(u - x) < 0.28 * space and abs(v - y) < 0.17 * space
                and 0.35 < w < 0.76 and 0.52 < h < 0.86 and w < h and fill > 0.6):
            added = _whole(staff, note['staff'], u, v, lower, float(w * h * fill))
            added.update(sign=1, paired_attack=x)
            heads.append(added)
            note['paired_attack'] = x
            return


def _flat_second(bare, staff, note, row, heads):
    """Check both sides of an up stem when a flat and two half notes touch a staff line."""
    from .paired_notes import _whole
    from .scan_chords import _openings

    space = staff['space']
    x = note['cx'] - space
    lower = round(note['place']) - 1
    y = staff['rows'][2] - lower * space / 2
    nearby = [h for h in row if h is not note and abs(h['cx'] - x) < 0.55 * space]
    if any(abs(h['cy'] - y) < 0.45 * space for h in nearby):
        return
    signs = _marks(bare, x, y - 2 * space, space, -1, 3, 0.7)
    if len(signs) != 1:
        return
    dx, dy, width, height = signs[0]
    if not (0.94 < dx < 1.7 and abs(dy - 2) < 0.22 and 0.55 < width < 1.1 and 1.5 < height < 2.7
            and _hollow_at_line(bare, x, y, space)):
        return
    if not any(abs((x - u) / space - dx) < 0.25 and abs(v - y) < 0.38 * space
               and 0.1 < w < 0.47 and 0.1 < h < 0.6
               for u, v, w, h, _ in _openings(bare, dict(cx=x, cy=y), space)):
        return
    stem = _opposite_stem(bare, x, y, space, -1)
    if not stem or not 0.26 * space < stem['x'] - x < 0.8 * space or stem['length'] < 2.4 * space:
        return
    added = _whole(staff, note['staff'], x, y, lower, 0.25)
    added['sign'] = -1
    for h in (note, added):
        h.update(stems=[dict(stem, length=h['cy'] - stem['end'])], tails={'up': 0}, paired_attack=x)
    for h in nearby:
        if any(s['direction'] == 'up' and abs(s['x'] - stem['x']) < 0.3 * space for s in h.get('stems', ())):
            h['paired_attack'] = x
    heads.append(added)


def _inner_natural(bare, staff, note, row, heads):
    """Check the pitch of a natural on a chord with a down stem."""
    from .scan_chords import _openings

    if len(note.get('stems', ())) != 1 or note.get('hollow') or 'y0' not in note:
        return
    space = staff['space']
    x, place = note['cx'], round(note['place'])
    if note.get('sign') == 0 and note['stems'][0]['direction'] == 'up':
        # A displaced upper note can cover the ledger line of the lower note.
        if place < 7:
            return
        below = [h for h in row if round(h['place']) == place - 1 and not h['hollow']
                 and 0.68 * space < h['cx'] - x < 1.4 * space and h.get('sign') is None
                 and any(s['direction'] == 'down' for s in h.get('stems', ()))]
        if len(below) != 1:
            return
        y = staff['rows'][2] - (place - 1) * space / 2
        marks = _marks(bare, x, y - 2 * space, space, 0, 3, 0.7)
        if len(marks) == 1:
            dx, dy, width, height = marks[0]
            if (0.85 < dx < 1.7 and abs(dy - 2) < 0.19 and 0.55 < width < 1.1 and 2.2 < height < 3.2
                    and any(abs((x - u) / space - dx) < 0.18 and abs(v - y) < 0.13 * space
                            and 0.22 < w < 0.68 and 0.34 < h < 0.7
                            for u, v, w, h, _ in _openings(bare, note, space))):
                note['sign'], below[0]['sign'] = None, 0
        return
    if note.get('sign') is not None or note['stems'][0]['direction'] != 'down':
        return
    # The missing head must lie between two printed heads on the same stem.
    stem = note['stems'][0]['x']
    if not any(round(h['place']) <= place - 4 and abs(h['cx'] - x) < 0.55 * space
               and any(s['direction'] == 'down' and abs(s['x'] - stem) < 0.2 * space
                       for s in h.get('stems', ())) for h in row):
        return
    y = staff['rows'][2] - place * space / 2
    marks = _marks(bare, x, y - 2 * space, space, 0, 4, 0.7)
    if len(marks) == 1 and abs(marks[0][1] - 3) < 0.24 and any(
            abs((x - u) / space - marks[0][0]) < 0.17 and 0.77 < (v - y) / space < 1.23
            and 0.2 < w < 0.55 and 0.25 < h < 0.72 for u, v, w, h, _ in _openings(bare, note, space)):
        _missing_third(bare, staff, note, heads, marks)


def _inner_signs(bare, staff, row, heads):
    for note in row:
        if not note.get('hollow'):
            _inner_natural(bare, staff, note, row, heads)
        elif note.get('sign') is None and not note.get('dot') and round(note['place']) % 2:
            if note.get('stems'):
                _whole_below_half(bare, staff, note, row, heads)
            else:
                _flat_second(bare, staff, note, row, heads)


def _flat_on_space(bare, staff, upper, row):
    """Check a flat that a staff line or a measure number joins to the upper note."""
    from .scan_chords import _openings

    if not upper.get('dot') or len(upper.get('stems', ())) != 1:
        return
    stem = upper['stems'][0]
    space, x = staff['space'], upper['cx']
    if x < 3 * space or stem.get('x') is None:
        return
    place = round(upper['place'])
    other = [h for h in row if h.get('sign') is None and len(h.get('stems', ())) == 1
             and 1 <= place - round(h['place']) <= 2 and round(h['place']) % 2
             and h['stems'][0].get('x') is not None and abs(h['stems'][0]['x'] - stem['x']) < 0.2 * space
             and h['stems'][0]['direction'] == stem['direction']
             and -0.3 * space < h['cx'] - x < 1.3 * space]
    if len(other) != 1:
        return
    lower = other[0]
    y = staff['rows'][2] - round(lower['place']) * space / 2
    if y < 2 * space:
        return
    # The bowl lies in the space. Only the shaft continues up from the left edge of the bowl.
    holes = [(a, b) for a, b, w, h, fill in _openings(bare, upper, space)
             if 0.9 * space < x - a < 2.2 * space and upper['cy'] - 0.35 * space < b < y + 0.2 * space
             and 0.14 < w < 0.56 and 0.1 < h < 0.8 and fill > 0.45]
    if len(holes) != 1 or abs(holes[0][1] - y) > 0.15 * space:
        return
    a, b = holes[0]
    shaft = bare[round(b - 1.25 * space):round(b + 0.4 * space), round(a - 0.53 * space):round(a)]
    gap = bare[round(b - space):round(b - 0.6 * space), round(a):round(a + 0.38 * space)]
    if shaft.size and (shaft != 0).mean(axis=0).max() >= 0.9 and not gap.any():
        upper['sign'], lower['sign'] = None, -1


def _flat_over_third(bare, staff, upper, row):
    """Check for one flat before two eighth notes with opposite stems."""
    from .scan_chords import _openings

    if (upper.get('tails') != {'up': 1} or upper.get('hollow') or upper.get('parentheses')
            or round(upper['place']) % 2):
        return
    space, x = staff['space'], upper['cx']
    place = round(upper['place'])
    y = staff['rows'][2] - place * space / 2
    if x < 4 * space or y < 2 * space:
        return
    mates = [n for n in row if n.get('tails') == {'down': 1} and not n.get('hollow')
             and n.get('sign') in (None, -1) and not n.get('parentheses')
             and (n.get('sign') == -1 or round(n['place']) == place - 1)
             and len(n.get('stems', ())) == 1 and n['stems'][0].get('end') is not None
             and abs(n['cx'] - x) < 0.25 * space and 0.6 * space < n['cy'] - y < 1.2 * space]
    if len(mates) != 1 or not _filled(bare, x, y, space) or not _filled(bare, x, y + space, space):
        return
    # A slur can join the bowl to the lower note. Check the shaft above and below the staff line.
    holes = [u for u, v, w, h, _ in _openings(bare, upper, space)
             if 0.95 * space < x - u < 2.4 * space and 0.1 * space < y - v < 0.36 * space
             and 0.22 < w < 0.6 and 0.23 < h < 0.56]
    if len(holes) != 1:
        return
    a, b = round(holes[0] - 0.48 * space), round(holes[0] - 0.05 * space)
    shaft = bare[round(y - 1.5 * space):round(y - 0.4 * space), a:b]
    if not shaft.size or (shaft != 0).mean(axis=0).max() < 0.8:
        return
    # Only the shaft at the bowl can continue below the line. A second shaft indicates another flat.
    left = round(x - 3.8 * space)
    band = bare[round(y - 0.48 * space):round(y + 0.68 * space), left:round(x - 0.78 * space)]
    if not band.size:
        return
    strokes = left + np.flatnonzero((band != 0).mean(axis=0) > 0.8)
    if not len(strokes) or strokes[0] < a or strokes[-1] > b:
        return
    lower = mates[0]
    lower['sign'] = None
    if round(lower['place']) == place - 1:
        _move_head(lower, staff, lower['cx'], place - 2)


def _flat_groups(bare, staff, row):
    """Use the bowls of flats to check displaced half notes and stacks of open heads."""
    from .scan_chords import _openings

    space = staff['space']
    for upper in row:
        if upper.get('sign') != -1 or not upper.get('hollow') or upper.get('parentheses'):
            continue
        _flat_on_space(bare, staff, upper, row)
        if upper['sign'] is None:
            continue
        place, x = round(upper['place']), upper['cx']
        y = staff['rows'][2] - place * space / 2
        if x < 4 * space or y < 3 * space:
            continue
        lower = [h for h in row if h.get('hollow') and 0 < place - round(h['place']) <= 5
                 and abs(h['cx'] - x) < 1.2 * space]
        if not lower:
            continue
        marks = _marks(bare, x, y - 2 * space, space, -1, 5, 0.8)
        if len(lower) == len(marks) == 1:
            # Opposite stems can displace the lower half to the right of the upper half.
            note = lower[0]
            dx, dy, width, height = marks[0]
            if (note.get('sign') is not None or round(note['place']) != place - 1
                    or not 0.7 * space < note['cx'] - x < 1.15 * space
                    or len(upper.get('stems', ())) != 1 or len(note.get('stems', ())) != 1
                    or upper['stems'][0]['direction'] != 'up' or note['stems'][0]['direction'] != 'down'
                    or abs(upper['stems'][0]['x'] - note['stems'][0]['x']) > 0.2 * space
                    or not (0.85 < dx < 2.2 and 2.4 < dy < 2.8 and width < 1.1 and 1.6 < height < 2.7)):
                continue
            if any(abs((x - u) / space - dx) < 0.25 and 0.28 < (v - y) / space < 0.68
                   and 0.14 < w < 0.55 and 0.18 < h < 0.72
                   for u, v, w, h, _ in _openings(bare, upper, space)):
                upper['sign'], note['sign'] = None, -1
        elif len(lower) == 2 and len(marks) == 3:
            # A flat on the middle pitch can stand farther left than the two outer flats.
            middle, bottom = sorted(lower, key=lambda h: -h['place'])
            if (middle.get('sign') is not None or bottom.get('sign') != -1
                    or any(h.get('stems') or abs(h['cx'] - x) > 0.45 * space for h in lower)
                    or not all(0.55 < w < 1.05 and 1.6 < h < 2.65 for _, _, w, h in marks)):
                continue
            signs = sorted(marks, key=lambda m: m[1])
            if (signs[1][0] > max(signs[0][0], signs[2][0]) + 0.55
                    and all(abs(dy - 2 - (place - round(n['place'])) / 2) < 0.26
                            for n, (_, dy, _, _) in zip((upper, middle, bottom), signs))):
                middle['sign'] = -1


def resolve(layers: dict, heads: list[dict]) -> None:
    """Resolve copied signs and misplaced signs before pitch calculation."""
    for index, staff in enumerate(layers['staves']):
        space = staff['space']
        if space < 10 or not np.isfinite(space):
            continue
        own = [h for h in heads if h['staff'] == index]
        for note in own:
            if note.get('sign') is None and note.get('hollow'):
                _natural_above(layers['bare'], staff, note, heads)
        signed = [h for h in own if h.get('sign') in (-1, 0, 1) and not h.get('parentheses')]
        pairs = []
        for a, b in combinations(signed, 2):
            if a['sign'] != b['sign'] or abs(a['cx'] - b['cx']) > 1.3 * space:
                continue
            upper, lower = sorted((a, b), key=lambda h: -h['place'])
            gap = (round(upper['place']) - round(lower['place'])) / 2
            if gap <= 1 or (gap == 1.5 and a['sign'] == 0):
                pairs.append((gap, upper, lower))
        # Remove duplicate signs on one pitch before comparing different pitches.
        for gap, upper, lower in sorted(pairs, key=lambda p: p[0]):
            if upper['sign'] is not None and lower['sign'] is not None:
                _separate(layers['bare'], staff, upper, lower, gap, heads)
        for note in signed:
            if note['sign'] is not None:
                _transfer(layers['bare'], staff, note, own, heads)
                if note['sign'] == 0:
                    _printed_natural(layers['bare'], staff, note, heads)
                    _natural_above(layers['bare'], staff, note, heads)
        for note in signed:
            if note['sign'] == -1:
                _flat_over_third(layers['bare'], staff, note, own)
        _flat_groups(layers['bare'], staff, own)
        _inner_signs(layers['bare'], staff, own, heads)
