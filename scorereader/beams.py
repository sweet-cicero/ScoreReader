"""Read secondary beams and paired flags in scanned vocal parts."""

import itertools

import cv2
import numpy as np


def _ovals(ink: np.ndarray, staff: dict, x: float) -> list[tuple[int, int]]:
    """Find filled ovals at printed line and space positions."""
    space, middle = staff['space'], staff['rows'][2]
    a, b, reach = round(0.58 * space), round(0.48 * space), round(0.34 * space)
    x = round(x)
    if min(x, ink.shape[1] - x) < a + reach + 1 or min(middle, ink.shape[0] - middle) < 5 * space:
        return []
    model = np.zeros((2 * b + 1, 2 * a + 1), np.uint8)
    cv2.ellipse(model, (a, b), (round(0.56 * space), round(0.365 * space)), -29, 0, 360, 1, -1)
    scores = []
    for place in range(-8, 9):
        y = round(middle - place * space / 2)
        region = ink[y - b : y + b + 1, x - a - reach : x + a + reach + 1]
        result = cv2.matchTemplate(region.astype(np.uint8), model, cv2.TM_CCORR_NORMED)[0]
        k = int(result.argmax())
        if result[k] >= 0.76 and np.count_nonzero(region[:, k : k + 2 * a + 1][model > 0]) >= 0.9 * model.sum():
            scores.append((float(result[k]), place, x + k - reach))
    # Overlapping windows on two touching noteheads can also give a peak between the notes.
    found = []
    for _, place, cx in sorted(scores, reverse=True):
        if not any(abs(place - p) <= 1 for p, _ in found):
            found.append((place, cx))
    return sorted(found)


def _flag(ink: np.ndarray, x: float, y: float, space: float, up: bool, flags: int) -> dict | None:
    """Count the strokes to the right of an uninterrupted stem."""
    x += (0.55 if up else -0.55) * space
    top, bottom = (y - 4 * space, y - 0.45 * space) if up else (y + 0.45 * space, y + 4 * space)
    top, bottom = round(top), round(bottom)
    if top < 0 or bottom > ink.shape[0] or min(x, ink.shape[1] - x) < space:
        return None
    left = round(x - 0.35 * space)
    x = left + int(ink[top:bottom, left : round(x + 0.35 * space) + 1].sum(axis=0).argmax())
    strip = ink[top:bottom, x - 1 : x + 2].any(axis=1)
    breaks = np.flatnonzero(~(strip if up else strip[::-1]))
    if not len(breaks):
        return None
    end = int(top + breaks[-1] if up else bottom - 1 - breaks[-1])
    if abs(end - y) < 1.9 * space:
        return None
    col = round(x + 0.3 * space)
    edge = ink[end : end + round(2 * space), col] if up else ink[end - round(2 * space) : end + 1, col][::-1]
    runs = np.flatnonzero(np.diff(np.r_[0, edge != 0, 0])).reshape(-1, 2)
    if flags == 2:
        if not any(
            0.2 * space < a < 0.70 * space
            and b - a >= 0.35 * space
            and 1.05 * space < c < 1.8 * space
            and c - a >= 0.7 * space
            and d - c >= 0.3 * space
            for (a, b), (c, d) in itertools.pairwise(runs)
        ):
            return None
    elif not any(0.3 * space < a < space and b - a > 0.45 * space for a, b in runs):
        return None
    return {
        'x': x,
        'end': end,
        'direction': 'up' if up else 'down',
        'length': abs(y - end),
        'marks': [],
        'beam_only': False,
    }


def _heads(
    ink: np.ndarray,
    staff: dict,
    column: list[dict],
    staff_id: int,
    flags: int,
    dot: bool = False,
    offset: bool = False,
) -> list[dict]:
    """Require two stems, matching flags, and a printed oval for each note."""
    space, middle = staff['space'], staff['rows'][2]
    x = min(h['cx'] for h in column)
    # Opposing flags can leave the upstem nearly two spaces to the left of the lower voice.
    if offset and max(h['cx'] for h in column) - x < space:
        x -= 1.9 * space
    upper = _ovals(ink, staff, x)
    if offset:
        lower = _ovals(ink, staff, x + 1.9 * space)
        if len(lower) != 1 or len(upper) != 2 or lower[0][0] <= upper[-1][0]:
            return []
    else:
        if len(upper) not in (2, 3):
            return []
        lower, upper = upper[:1], upper[1:]
    result = []
    remaining = list(column)
    for up, group in [(True, upper), (False, lower)]:
        pitch, cx = group[-1] if up else group[0]
        stem = _flag(ink, cx, middle - pitch * space / 2, space, up, flags)
        if not stem:
            return []
        # Check the stem between the top two heads before assigning the middle head.
        if up and len(upper) == 2:
            y1, y2 = [round(middle - p * space / 2) for p, _ in reversed(upper)]
            sx = stem['x']
            if not ink[y1:y2, sx - 2 : sx + 3].any(axis=1).all():
                return []
        if not up and not offset and len(upper) == 2:
            y1 = round(middle - upper[0][0] * space / 2)
            y2 = round(middle - pitch * space / 2)
            sx = stem['x']
            if ink[y1:y2, sx - 2 : sx + 3].any(axis=1).mean() > 0.8:
                return []
        for place, cx in group:
            y = round(middle - place * space / 2)
            if dot:
                dx, dy = round(cx + 0.8 * space), round(y - (0 if place % 2 else 0.4 * space))
                a = round(0.17 * space)
                if np.count_nonzero(ink[dy - a : dy + a + 1, dx - a : dx + a + 1]) < 0.31 * (2 * a + 1) ** 2:
                    return []
            matches = [h for h in remaining if round(h['place']) == place and abs(h['cx'] - cx) < 0.75 * space]
            if matches:
                h = dict(matches[0], _source=matches[0])
                remaining = [n for n in remaining if n is not matches[0]]
            else:
                h = {
                    'staff': staff_id,
                    'staff_ref': staff,
                    'cx': cx,
                    'cy': y,
                    'x0': round(cx - 0.55 * space),
                    'x1': round(cx + 0.55 * space),
                    'y0': round(y - 0.4 * space),
                    'y1': round(y + 0.4 * space),
                    'place': place,
                    'flag_ink': [],
                    'sign': None,
                    'hole': 0.0,
                    'ledgers': [],
                    'from_fragment': True,
                }
            h.update(hollow=False, stems=[stem], tails={stem['direction']: flags}, dot=dot)
            if offset:
                h['paired_attack'] = x
            result.append(h)
    return [] if remaining else result


def _prefix(columns: list[list[dict]], space: float) -> list[dict]:
    """Read a short beam on a shared stem. Check that each voice fills two beats."""
    row = []
    for col in columns:
        group = [dict(h, _source=h) for h in col]
        upper = [h for h in group if h['stems'][0]['direction'] == 'up']
        if len(upper) >= 2 and not any(h['hollow'] or h.get('dot') for h in upper):
            marks = upper[0]['stems'][0].get('marks', [])
            left = sorted(
                m['row']
                for m in marks
                if not m.get('right') and m.get('far', 0) >= 0.95 and 'row' in m and 0.18 <= m.get('thick', 0) <= 0.45
            )
            if len(left) == 2 and 0.36 * space < left[1] - left[0] < 0.7 * space:
                for h in upper:
                    h['tails'] = {'up': 2}
                # Two touching beams at the previous stem give a single thick stroke.
                if row:
                    prev = [h for h in row[-1] if h['stems'][0]['direction'] == 'up']
                    if len(prev) >= 2 and any(
                        m.get('right') and m.get('far', 0) >= 1.2 and 0.55 <= m.get('thick', 0) <= 0.85
                        for m in prev[0]['stems'][0].get('marks', [])
                    ):
                        for h in prev:
                            h['tails'] = {'up': 2}
        row.append(group)
    for side in ('up', 'down'):
        total = 0
        for group in row:
            lengths = {
                (2 if h['hollow'] else 1) * (1.5 if h.get('dot') else 1) / 2 ** h['tails'].get(side, 0)
                for h in group
                if h['stems'][0]['direction'] == side
            }
            if len(lengths) > 1:
                return []
            total += sum(lengths)
        if total != 2:
            return []
    return [h for group in row for h in group]


def _measure(layers: dict, row: list[dict], i: int, rest: dict) -> list[dict]:
    """Check for paired dotted eighths, sixteenths and eighths before an eighth rest."""
    staff = layers['staves'][i]
    space = staff['space']
    if len(row) < 5 or any(len(h['stems']) != 1 or h.get('triplet') for h in row):
        return []
    cols = []
    for h in row:
        if not cols or h['cx'] - cols[-1][0]['cx'] > 0.75 * space:
            cols.append([])
        cols[-1].append(h)
    if len(cols) < 5 or not 1.8 * space < rest['x'] - row[-1]['cx'] < 5.5 * space:
        return []
    if not any(h['tails'].get('down') == 2 for h in cols[-2]) or not any(
        h['tails'].get('down') == 1 for h in cols[-1]
    ):
        return []
    ink = layers['ink']
    final = _heads(ink, staff, cols[-1], i, 1)
    short = _heads(ink, staff, cols[-2], i, 2)
    if not final or not short:
        return []
    split = cols[-3][0]['cx'] - cols[-4][0]['cx'] < 2.15 * space
    start = -4 if split else -3
    prefix = _prefix(cols[:start], space)
    if not prefix:
        return []
    dotted = _heads(ink, staff, cols[-3], i, 1, dot=True) if not split else []
    if not dotted:
        dotted = _heads(ink, staff, [h for col in cols[start:-2] for h in col], i, 1, dot=True, offset=True)
    return prefix + dotted + short + final if dotted else []


def _interrupted_beam(ink, row, staff):
    """Check a beam that follows a staff line before it slopes down to a sharp."""
    space = staff['space']
    for a, b, left, right in zip(row, row[1:], row[2:], row[3:]):
        if (right.get('sign') != 1 or left.get('sign') is not None
                or round(left['place']) - round(right['place']) != 1
                or left.get('tails') != {'up': 0}
                or any(h.get('tails') != {'up': 1} for h in (a, b, right))
                or any(h.get('hollow') or len(h.get('stems', ())) != 1 for h in (a, b, left, right))):
            continue
        first, last = left['stems'][0], right['stems'][0]
        if 'end' not in first or 'end' not in last or 'length' not in first:
            continue
        x, y = first['x'], first['end']
        if (not 2.2 * space < last['x'] - x < 5.5 * space or not 0.28 * space < last['end'] - y < space
                or not 1.5 * space < first['length'] < 2.5 * space
                or min(abs(y - line) for line in staff['rows']) > 0.18 * space):
            continue
        strip = ink[round(y - 0.1 * space):round(last['end'] + 0.12 * space),
                    round(last['x'] - 1.6 * space):round(last['x'] - 0.2 * space)]
        if strip.size and strip.any(axis=0).mean() >= 0.62:
            left['tails']['up'] = 1


def _pale_beam(grey, staff, left, right):
    """Track a faint diagonal across a staff line in the original image."""
    first, last = left['stems'][0], right['stems'][0]
    space = staff['space']
    dx = last['x'] - first['x']
    dy = left['cy'] - right['cy']
    if (grey is None or not 2 * space < dx < 3.6 * space or not 0.35 * space < dy < 0.7 * space
            or not 0.25 * space < first['end'] - last['end'] - dy < 0.8 * space):
        return False
    xs = np.arange(round(first['x'] + 0.2 * space), round(last['x'] - 0.2 * space))
    line = last['end'] + 0.04 * space + dy * (last['x'] - xs) / dx
    radius = round(0.12 * space)
    ys = np.rint(line).astype(int) + np.arange(-radius, radius + 1)[:, None]
    if ys.min() < 0 or ys.max() >= grey.shape[0] or xs[0] < 0 or xs[-1] >= grey.shape[1]:
        return False
    dark = grey[ys, xs].min(axis=0) < 195
    if dark.mean() < 0.65:
        return False
    # Require ink above and below the line. The line alone cannot complete a beam.
    for row in staff['rows']:
        above, below = line < row - 0.13 * space, line > row + 0.13 * space
        if (min(above.sum(), below.sum()) >= 0.12 * space
                and dark[above].mean() >= 0.68 and dark[below].mean() >= 0.68):
            return True
    return False


def _secondary_after_dot(row, space):
    """Check a short secondary beam after a dotted eighth in a single voice."""
    for left, right in itertools.pairwise(row):
        if (not left.get('dot') or not left.get('dot_sure') or right.get('dot')
                or not 1.5 * space < right['cx'] - left['cx'] < 6 * space
                or any(n.get('hollow') or len(n.get('stems', ())) != 1 for n in (left, right))):
            continue
        a, b = left['stems'][0], right['stems'][0]
        direction = a['direction']
        if b['direction'] != direction or any(n.get('tails') != {direction: 1} for n in (left, right)):
            continue

        def main(stem, side):
            return [m for m in stem.get('marks', ()) if m.get('right') == side and m.get('witness')
                    and m.get('beam') and m.get('far', 0) > 1.25 and 'row' in m]

        first, last = main(a, True), main(b, False)
        if len(first) != 1 or len(last) != 1 or abs(first[0]['row'] - last[0]['row']) > .6 * space:
            continue
        side = 1 if direction == 'up' else -1
        short = [m for m in b.get('marks', ()) if not m.get('right', True) and not m.get('beam')
                 and .35 < m.get('far', 0) < 1.1 and .28 < m.get('thick', 0) < .68
                 and 'row' in m and .56 * space < side * (m['row'] - last[0]['row']) < 1.02 * space]
        if len(short) == 1:
            right['tails'][direction] = 2


def _short_flag(bare, head, space):
    x, y = head['stems'][0]['x'], head['cy']
    strip = bare[max(0, round(y - 1.65 * space)):round(y - 0.5 * space),
                 round(x + 0.36 * space):round(x + 0.97 * space)]
    return (strip.size and strip.sum(axis=0).max() >= 0.55 * space
            and 0.6 * space < strip.any(axis=1).sum() < 1.05 * space)


def _two_beams(bare, first, last, space):
    """Look for two separate ink lines on the slope of the outer stems."""
    dx = last['x'] - first['x']
    dy = last['end'] - first['end']
    if not 5 * space < dx < 14 * space or abs(dy) > 0.32 * dx:
        return False
    xs = np.arange(round(first['x'] + 0.2 * space), round(last['x'] - 0.2 * space))
    ys = first['end'] + (xs - first['x']) * (dy / dx)
    start = round(-0.25 * space)
    offsets = np.arange(start, round(1.05 * space))
    rows = np.rint(ys + offsets[:, None]).astype(int)
    if rows.min() < 0 or rows.max() >= bare.shape[0] or xs[0] < 0 or xs[-1] >= bare.shape[1]:
        return False
    ink = bare[rows, xs]
    # Allow a one-pixel error in the slope. Check both halves of each beam.
    trace = ink[:-2] | ink[1:-1] | ink[2:]
    for piece in np.array_split(trace, 2, axis=1):
        support = piece.mean(axis=1)
        split = round(0.4 * space) - start
        high = int(support[:split].argmax())
        low = split + int(support[split:].argmax())
        if (not 0.35 * space <= low - high <= 0.85 * space
                or min(support[high], support[low]) < 0.48
                or support[high:low].min() > 0.33):
            return False
    return True


def _linked_stems(layers, staff, first, last, forward):
    space = staff['space']
    source = first if forward else last
    marks = source.get('marks') or ()
    if any(m.get('witness') and m.get('right') != forward for m in marks):
        return False
    if not any(m.get('right') == forward and m.get('far', 0) > 1.3
               and m.get('thick', 1) < 0.32 for m in marks):
        return False
    y0, y1 = first['end'], last['end']
    if not -0.2 * space < y1 - y0 < 1.6 * space:
        return False
    band = layers['bare'][max(0, round(y0 - 0.2 * space)):round(y1 + 0.45 * space),
                          round(first['x'] + 0.22 * space):round(last['x'] - 0.22 * space)]
    if not band.size:
        return False
    columns = band.any(axis=0)
    near = np.array_split(columns, 2)[0 if forward else 1]
    # A staff line can hide part of a diagonal beam.
    crosses = min(abs(y0 - y) for y in staff['rows']) < 0.48 * space
    return near.mean() >= 0.78 and columns.mean() >= (0.44 if crosses else 0.68)


def _handwritten_flags(layers, staff, row):
    """Check short flags and beams that touch a staff line in a single voice."""
    space = staff['space']
    bare = layers['bare']
    group = []
    for h in row:
        stems = h.get('stems', ())
        if (h.get('hollow') or h.get('dot') or len(stems) != 1
                or stems[0].get('direction') != 'up' or 'end' not in stems[0]):
            group.clear()
            continue
        if group and not 1.7 * space < h['cx'] - group[-1]['cx'] < 5.8 * space:
            group.clear()
        group.append(h)
        if len(group) < 2:
            continue
        left = group[-2]
        first, last = left['stems'][0], stems[0]
        step = round(left['place']) - round(h['place'])
        flags = [n.get('tails', {}).get('up', 0) for n in (left, h)]
        if (step == 0 and flags == [1, 0] and left.get('sign') is not None
                and h.get('sign') == left['sign'] and last['x'] - first['x'] > 3.4 * space
                and all(_short_flag(bare, n, space) for n in (left, h))):
            h.setdefault('tails', {})['up'] = 1
        if (step == 1 and sorted(flags) == [0, 1] and 2 * space < last['x'] - first['x'] < 4 * space
                and _linked_stems(layers, staff, first, last, flags[0] == 1)):
            for n in (left, h):
                n.setdefault('tails', {})['up'] = 1
        if (step == -1 and flags == [0, 1] and h.get('sign') is not None
                and _pale_beam(layers.get('grey'), staff, left, h)):
            left.setdefault('tails', {})['up'] = 1
        four = group[-4:]
        if (len(four) == 4 and (left.get('tails') == {'up': 1} or h.get('tails') == {'up': 1})
                and all(n.get('tails') == {'up': 2} for n in four[:2])
                and all(n.get('tails', {}).get('up') in (1, 2) for n in four[2:])
                and all(round(a['place']) - round(b['place']) == 1 for a, b in itertools.pairwise(four))
                and _two_beams(bare, four[0]['stems'][0], last, space)):
            for n in four:
                n['tails']['up'] = 2
                n['stems'][0]['parallel_beams'] = True


def _right_stem(bare, note, space):
    """Find the right stem above an eighth note and measure its tip."""
    x, y = note['cx'], note['cy']
    a, b = round(x + 0.2 * space), round(x + 0.95 * space)
    top, bottom = round(y - 4 * space), round(y - 0.35 * space)
    if min(a, top) < 0 or b >= bare.shape[1] or bottom >= bare.shape[0]:
        return
    patch = bare[top:bottom, a:b]
    cols = np.flatnonzero(patch[-round(2.2 * space):].mean(axis=0) > 0.88)
    if not 0.12 * space < len(cols) < 0.6 * space or cols[-1] - cols[0] + 1 != len(cols):
        return
    pos = round(cols.mean())
    stop = np.flatnonzero(patch[:, pos] == 0)
    if len(stop) and stop[-1] < 1.2 * space:
        return a + pos, top + int(stop[-1]) + 1


def _opening_flags(bare, staff, row, rests):
    """Check a high ison letter above two unison eighths after an opening rest."""
    from .rests import opening_quarter

    if len(row) < 3:
        return
    first, cue = sorted(row[:2], key=lambda h: h.get('place', 0))
    second = row[2]
    space = staff['space']
    if (first.get('sign') != 1 or not cue.get('hollow') or cue.get('sign') is not None
            or cue.get('tails') != {'down': 0} or len(cue.get('stems', ())) != 1
            or not 6.5 < cue['place'] < 9.5 or abs(cue['cx'] - first['cx']) > 0.4 * space
            or abs(cue['stems'][0].get('end', -1) - staff['rows'][0]) > 0.5 * space
            or not 3 * space < second['cx'] - first['cx'] < 8 * space
            or any(r['staff'] == first['staff'] and r['x'] < first['cx'] for r in rests)):
        return
    stems = []
    for note in (first, second):
        if (note.get('hollow') or note.get('dot') or note.get('tails') != {'down': 1}
                or not -4.5 < note['place'] < -1.5):
            return
        stem = _right_stem(bare, note, space)
        if not stem:
            return
        x, y = stem
        flag = bare[round(y + 0.8 * space):round(y + 2.8 * space),
                    round(x + 0.4 * space):round(x + 1.4 * space)]
        if (not flag.size or flag.mean() < 0.27 or flag.mean(axis=0).max() < 0.73
                or flag[:, -1].mean() > 0.25):
            return
        stems.append(dict(direction='up', x=x, end=y, length=note['cy'] - y, marks=[], beam_only=False))
    rest = opening_quarter(bare, staff, first)
    if rest:
        rests.append(dict(rest, staff=first['staff']))
        for note, stem in zip((first, second), stems):
            note['stems'].insert(0, stem)
            note['tails']['up'] = 1
        return cue


def _natural_beam(bare, row, space):
    """Check a natural above a lower quarter note for two beamed melody notes."""
    for i, first in enumerate(row):
        if first.get('sign') != 0 or first.get('tails') != {'down': 1}:
            continue
        group = row[max(0, i - 1):i + 4]
        below = [n for n in group if n.get('tails') == {'down': 0} and abs(n['cx'] - first['cx']) < 0.4 * space
                 and 0.7 * space < n['cy'] - first['cy'] < 1.5 * space]
        last_pair = [n for n in group if 4 * space < n['cx'] - first['cx'] < 10 * space]
        if len(below) != 1 or len(last_pair) != 2:
            continue
        last, tip = sorted(last_pair, key=lambda h: h['cy'])
        if (any(h.get('hollow') or h.get('dot') for h in (first, below[0], last, tip))
                or any(h.get('sign') is not None for h in (last, tip))
                or last.get('tails') != {'up': 1, 'down': 1} or tip.get('tails') != {'up': 1}
                or abs(last['cx'] - tip['cx']) > 0.35 * space or tip['x1'] - tip['x0'] > 0.85 * space
                or not 0.85 * space < tip['cy'] - last['cy'] < 1.6 * space):
            continue
        # The lower arc ends under the second note. It has no down stem.
        x, y = tip['cx'], tip['cy']
        strip = bare[round(y + 0.5 * space):round(y + 1.5 * space),
                     round(x - space):round(x + space)]
        if not strip.size or strip.any(axis=1).mean() > 0.3:
            continue
        left, right = _right_stem(bare, first, space), _right_stem(bare, last, space)
        if not left or not right or abs(left[1] - right[1]) > space:
            continue
        xs = np.arange(left[0], right[0])
        ys = np.rint(np.interp(xs, [left[0], right[0]], [left[1], right[1]])).astype(int)
        if bare[ys + round(0.25 * space), xs].mean() < 0.94:
            continue
        for note, (sx, end) in ((first, left), (last, right)):
            stem = dict(direction='up', x=sx, end=end, length=note['cy'] - end, marks=[], beam_only=False)
            note.update(stems=[stem], tails={'up': 1})
        yield tip


def _signed_beams(bare, row, space):
    """Check apparent half notes where an accidental touches a beamed pair."""
    def linked(note, direction, right):
        if note.get('tails', {}).get(direction) == 1:
            for stem in note.get('stems', ()):
                if (stem['direction'] == direction and stem.get('beam_only') and stem.get('thin_beam')
                        and any(m.get('right') == right and m.get('far', 0) > 1.25 for m in stem.get('marks', ()))):
                    return stem
        return None

    def fill(stem, y):
        x = stem['x']
        core = bare[max(0, round(y - 0.22 * space)):round(y + 0.22 * space),
                    max(0, round(x - 0.8 * space)):round(x - 0.2 * space)]
        return core.mean() if core.size else 0.5

    for i, note in enumerate(row):
        if (not note.get('hollow') or note.get('dot') or note.get('sign') is not None
                or note.get('tails') != {'up': 1} or len(note['stems']) != 1 or i + 1 == len(row)):
            continue
        after = row[i + 1]
        if after.get('sign') is None or after.get('hollow') or after.get('dot'):
            continue
        dx, dy = (after['cx'] - note['cx']) / space, (after['cy'] - note['cy']) / space
        if not 0.25 < dy < 0.95:
            continue
        # The opening can belong to the accidental in front of the next eighth note.
        if 2 < dx < 5 and linked(after, 'up', False):
            stem = linked(note, 'up', True)
            if stem and abs(stem['x'] - note['cx']) < 0.3 * space and fill(stem, note['cy']) > 0.9:
                note['hollow'] = False
        elif (i and 0 <= dx < 0.6 and after.get('tails') == {'down': 1}
              and 2 < (note['cx'] - row[i - 1]['cx']) / space < 5):
            # Two beams leave a unison. Check which head has ink between the two stems.
            before = row[i - 1]
            stem = linked(note, 'up', False)
            lower = linked(after, 'down', False)
            if (stem and lower and linked(before, 'up', True) and linked(before, 'down', True)
                    and 0.7 * space < stem['x'] - lower['x'] < 1.5 * space
                    and lower['x'] < after['cx'] < stem['x']
                    and fill(stem, note['cy']) < 0.2 and fill(stem, after['cy']) > 0.7):
                after['stems'].insert(0, stem)
                after['tails']['up'] = 1
                yield note


def _crossing_slurs(row, space):
    """Find isolated eighth notes that precede a printed accidental."""
    for before, note, after in zip(row, row[1:], row[2:]):
        if (after.get('sign') is None or note.get('hollow') or note.get('dot')
                or note.get('tails') != {'up': 1} or len(note.get('stems', ())) != 1
                or note['stems'][0]['direction'] != 'up' or note.get('flag_ink')
                or abs(round(note['place']) - round(after['place'])) != 1):
            continue
        if all(2.4 * space < abs(other['cx'] - note['cx']) < 5.5 * space
               and not any(other.get('tails', {}).values()) for other in (before, after)):
            yield note


def _thin_arc(bare, stem, space):
    """Check for a thin curve across both sides of the upper stem tip."""
    x, y = stem.get('x'), stem.get('end')
    if x is None or y is None or x < 1.5 * space or y < 0.35 * space:
        return False
    heights = []
    for low, high in ((-1.5, -0.25), (0.25, 1.5)):
        band = bare[round(y - 0.33 * space):round(y + 0.8 * space),
                    round(x + low * space):round(x + high * space)]
        if band.shape[1] < space or not band.size:
            return False
        widths = np.count_nonzero(band, axis=0)
        if widths.min() == 0 or widths.max() > 0.3 * space:
            return False
        heights.append(np.median(np.nonzero(band)[0]))
    return abs(heights[0] - heights[1]) < 0.4 * space


def _close_beams(bare, left, right, space):
    """Check the two bands between the stems of adjacent sixteenths."""
    if (any(n.get('x') is None or n.get('end') is None for n in (left, right))
            or abs(left['end'] - right['end']) > 0.3 * space):
        return False
    a, b = round(left['x'] + 0.4 * space), round(right['x'] - 0.4 * space)
    top = round(min(left['end'], right['end']) - 0.25 * space)
    if b - a < space or a < 0 or top < 0 or b > bare.shape[1]:
        return False
    patch = bare[top:top + round(2 * space), a:b]
    if len(patch) < 1.6 * space:
        return False
    rows = patch.mean(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, rows >= 0.7, False]))
    if len(edges) != 4:
        return False
    u, v, w, z = edges
    return (u < 0.5 * space and 0.14 * space < w - v < 0.65 * space
            and 0.2 * space < min(v - u, z - w) <= max(v - u, z - w) < 0.75 * space
            and rows[v:w].min() < 0.18)


def _broken_eighth_pair(bare, row, space):
    """Check a broken beam when five upper notes fit over four quarters."""
    from .paired_notes import _columns

    if (len(row) != 9 or not any(n.get('sign') is not None for n in row)
            or any(n['hollow'] or n.get('dot') or len(n['stems']) != 1 or any(n['tails'].values()) for n in row)):
        return
    groups = _columns(row, space)
    if sorted(map(len, groups)) != [1, 2, 2, 2, 2]:
        return
    split = next(i for i, group in enumerate(groups) if len(group) == 1)
    if (not split or groups[split][0]['tails'] != {'up': 0}
            or any({n['stems'][0]['direction'] for n in pair} != {'up', 'down'}
                   for pair in groups if len(pair) == 2)):
        return
    left = next(h for h in groups[split - 1] if h['stems'][0]['direction'] == 'up')
    right = groups[split][0]
    a, b = left['stems'][0], right['stems'][0]
    if any(stem.get(key) is None for stem in (a, b) for key in ('x', 'end')):
        return
    dx = b['x'] - a['x']
    dy = b['end'] - a['end']
    if (not 1.5 * space < dx < 4 * space or abs(dy) > space
            or abs(left['cy'] - right['cy'] + dy) > .4 * space):
        return
    # A broken beam still meets both stem tips. A slur usually rises above the connecting line.
    xs = np.arange(round(a['x'] + .15 * space), round(b['x'] - .15 * space))
    ys = np.rint(a['end'] + (xs - a['x']) * dy / dx).astype(int)
    reach = round(.1 * space)
    if xs[0] < 0 or xs[-1] >= bare.shape[1] or min(ys) < reach or max(ys) + reach >= len(bare):
        return
    ink = bare[ys + np.arange(-reach, reach + 1)[:, None], xs].any(axis=0)
    ends = round(.25 * space)
    if ink.mean() >= .75 and min(ink[:ends].mean(), ink[-ends:].mean()) >= .75:
        left['tails']['up'] = right['tails']['up'] = 1


def _divided_beats(bare, row, space):
    """Read a secondary beam above a quarter and a dotted eighth in the next lower group."""
    from .paired_notes import _columns
    from .scan_signs import _outer_stem

    if len(row) != 10 or any(len(h['stems']) != 1 for h in row):
        return
    columns = _columns(row, space)
    if [len(c) for c in columns] != [2, 1, 1, 2, 1, 1, 2]:
        return
    first, second, third, next_pair, upper, lower, hold = columns
    if (not all(h['hollow'] and not h.get('dot') for h in hold)
            or {h['stems'][0]['direction'] for h in hold} != {'up', 'down'}
            or any(h['hollow'] or h.get('dot') and group is not next_pair for group in columns[:-1] for h in group)):
        return
    high, low = sorted(first, key=lambda h: h['cy'])
    a, b = sorted(next_pair, key=lambda h: h['cy'])
    if (high['tails'] != {'up': 1} or low['tails'] != {'up': 0} or second[0]['tails'] != {'up': 1}
            or third[0]['tails'] != {'up': 2} or not a.get('dot') or not b.get('dot')
            or a['tails'] != {'up': 1} or b['tails'] != {'down': 1}
            or upper[0]['tails'] != {'up': 1} or lower[0]['tails'] != {'down': 2}):
        return
    if not _close_beams(bare, second[0]['stems'][0], third[0]['stems'][0], space):
        return
    # One beam connects two eighths above. A sixteenth ends the lower group.
    for left, right in ((a, upper[0]), (b, lower[0])):
        start, end = left['stems'][0], right['stems'][0]
        if (not any(m.get('beam') and m.get('right') for m in start.get('marks', ()))
                or not any(m.get('beam') and not m.get('right') for m in end.get('marks', ()))):
            return
    down = _outer_stem(bare, low, space, 'down', reach=2.0)
    if down:
        low.update(stems=[down], tails={'down': 0})
        second[0]['tails']['up'] = 2
        a.update(dot=False, dot_sure=False, dot_near=False)
        b.update(dot_sure=True)


def _curved_tip(bare, stem, space):
    """Look for a slur that rises on both sides of a downstem."""
    x, y = stem.get('x'), stem.get('end')
    if x is None or y is None or y < 1.4 * space or x < 3.8 * space or x + 4 * space >= bare.shape[1]:
        return False
    # A beam follows a straight line. A slur rises away from the stem in both directions.
    for side in (-1, 1):
        offsets = []
        for distance in (0.65, 3.5):
            center = x + side * distance * space
            top = round(y - 1.35 * space)
            patch = bare[top:round(y + 0.3 * space), round(center - 0.12 * space):round(center + 0.12 * space)]
            if not patch.size:
                return False
            rows = np.flatnonzero(patch.mean(axis=1) > 0.5)
            if not (0.1 * space < rows.size < 0.58 * space and rows[-1] - rows[0] + 1 == rows.size):
                return False
            offsets.append((y - top - rows.mean()) / space)
        if not (-0.1 < offsets[0] < 0.4 and offsets[1] - offsets[0] > 0.24):
            return False
    return True


def _under_whole(bare, row, space):
    """Check whether a curved mark shortens the lower part by half a beat."""
    whole = [n for n in row if n['hollow'] and not n['stems'] and not n.get('dot')]
    if len(whole) != 1 or len(row) < 4:
        return
    notes = [n for n in row if n is not whole[0]]
    if (abs(notes[0]['cx'] - whole[0]['cx']) > 0.5 * space
            or any(n['hollow'] or n['cy'] <= whole[0]['cy'] or len(n['stems']) != 1
                   or n['stems'][0]['direction'] != 'down' or set(n['tails']) != {'down'} for n in notes)
            or any(b['cx'] - a['cx'] < 1.6 * space for a, b in itertools.pairwise(notes))
            or sum((1.5 if n.get('dot') else 1) / 2**n['tails']['down'] for n in notes) != 3.5):
        return
    matches = []
    for n in notes[1:-1]:
        stem = n['stems'][0]
        if n['tails']['down'] != 1 or n.get('dot') or n.get('flag_ink'):
            continue
        sides = {m.get('right') for m in stem.get('marks', ()) if m.get('beam') and m.get('far', 0) > 1.3}
        if sides == {True, False} and _curved_tip(bare, stem, space):
            matches.append(n)
    if len(matches) == 1:
        note, = matches
        note.update(tails={'down': 0}, crossing_slur=True)
        note['stems'][0].update(marks=[], beam_only=False)


def _dot_over_ison(bare, staff, row):
    """Separate a duration dot from the upright of a double whole note below the melody."""
    space = staff['space']
    if len(row) < 3 or len(staff.get('rows', ())) != 5:
        return
    first, second = row[:2]
    if (first.get('tails') != {'up': 0} or second.get('tails') != {'up': 1}
            or any(n.get('dot') or n.get('hollow') for n in (first, second))
            or not 5 * space < second['cx'] - first['cx'] < 10 * space
            or abs(first['cy'] - staff['rows'][4] + 0.5 * space) > 0.22 * space):
        return
    x, y = first['cx'], first['cy']
    top, bottom = round(y - 0.6 * space), round(y + 3 * space)
    left, right = round(x - 2.2 * space), round(x + 2.4 * space)
    if left < 0 or top < 0 or right > bare.shape[1] or bottom > len(bare):
        return
    boxes = cv2.connectedComponentsWithStats(bare[top:bottom, left:right].astype(np.uint8))[2][1:]
    parts = [((left + a + w / 2 - x) / space, (top + b - y) / space, w / space, h / space, area / (w * h))
             for a, b, w, h, area in boxes.tolist() if a and a + w < right - left and b + h < bottom - top]
    # Identify the left stroke and the head below the bottom line.
    if not any(-1.9 < u < -1.1 and 0.7 < v < 1.4 and w < 0.65 and 1 < h < 1.8 for u, v, w, h, _ in parts):
        return
    if not any(abs(u) < 0.4 and 0.65 < v < 1.2 and 1.35 < w < 2.6 and 0.75 < h < 1.45
               and 0.28 < fill < 0.75 for u, v, w, h, fill in parts):
        return
    for u, v, w, h, fill in parts:
        if not (1.2 < u < 2 and -0.35 < v < 0.15 and 0.28 < w < 0.72 and 2 < h < 2.9 and fill > 0.28):
            continue
        # The dot is wider than the upright. A narrow gap separates the two at the staff line.
        a, b = round(x + (u - w / 2) * space), round(x + (u + w / 2) * space)
        profile = bare[round(y - 0.4 * space):round(y + 2.1 * space), a:b].sum(axis=1)
        cap = profile[:round(0.95 * space)]
        gap = profile[round(0.95 * space):round(1.25 * space)]
        stem = profile[round(1.35 * space):]
        if ((cap > 0.28 * space).sum() > 0.25 * space and gap.min() < 0.1 * space
                and np.all(stem > 0) and cap.max() > 1.4 * np.median(stem)):
            first.update(dot=True, dot_sure=True)
            return


def _wide_dot(bare, row, space):
    """Check a dot beyond a wide flag when an eighth and a sixteenth fall short of a beat."""
    if (len(row) < 2 or any(h.get('hollow') or len(h.get('tails', ())) != 1 for h in row)
            or any(b['cx'] - a['cx'] < 1.4 * space for a, b in itertools.pairwise(row))):
        return
    lengths = [(1.5 if h.get('dot') else 1) / 2 ** next(iter(h['tails'].values())) for h in row]
    if (sum(lengths) + 0.25) % 1:
        return
    found = []
    for i, (a, b) in enumerate(itertools.pairwise(row)):
        if (lengths[i:i + 2] != [0.5, 0.25] or sum(lengths[:i]) % 1
                or a['tails'] != {'up': 1} or b['cx'] - a['cx'] < 4 * space):
            continue
        # A dot after a line note occupies the space above the line.
        x = a['cx']
        y = a['cy'] - (0 if round(a['place']) % 2 else 0.5 * space)
        left, top = round(x + 1.5 * space), max(0, round(y - 0.5 * space))
        box = bare[top:round(y + 0.5 * space), left:round(x + 2.9 * space)]
        if not box.size:
            continue
        for u, v, w, h, area in cv2.connectedComponentsWithStats(box)[2][1:].tolist():
            if (u and v and u + w < box.shape[1] and v + h < box.shape[0]
                    and 0.2 * space < min(w, h) <= max(w, h) < 0.42 * space
                    and area > 0.58 * w * h and abs(top + v + h / 2 - y) < 0.2 * space):
                found.append(a)
    if len(found) == 1:
        found[0].update(dot=True, dot_sure=True)


def _inner_sixteenth(layers, staff, group):
    """Find a missing sixteenth under a dotted quarter in a handwritten duet."""
    from .scan_chords import _lower_dot

    bare, space = layers['bare'], staff['space']
    first, high, start, following, last, top = group
    if (start.get('tails') != {'down': 2} or following.get('tails') != {'down': 1}
            or first.get('tails') != {'down': 1} or last.get('sign') is None
            or high.get('tails') not in ({'up': 1}, {'up': 0}) or top.get('tails') != {'up': 0}
            or any(n.get('hollow') or len(n.get('stems', ())) != 1 for n in group)
            or high['cx'] - first['cx'] > space or top['cx'] - last['cx'] > space
            or not _lower_dot(bare, high, space)):
        return
    # The secondary beam ends on a stem between the two recognized notes.
    a, b, c, d = [n['stems'][0] for n in (first, start, following, last)]
    if (any(s.get('x') is None or s.get('end') is None or s['direction'] != 'down' for s in (a, b, c, d))
            or not 5 * space < c['x'] - b['x'] < 12 * space
            or max(s['end'] for s in (a, b, c, d)) - min(s['end'] for s in (a, b, c, d)) > 0.45 * space):
        return
    strokes = [s for s in layers.get('strokes', ()) if s.get('slim')
               and b['x'] + 2 * space < s['x'] < c['x'] - 2 * space
               and abs(s['y1'] - b['end']) < 0.55 * space and s['y1'] - s['y0'] > 2.5 * space]
    if len(strokes) != 1:
        return
    stem = strokes[0]
    sx, end = round(stem['x']), round(b['end'])
    ovals = _ovals(bare, staff, sx + 0.6 * space)
    if len(ovals) != 1:
        return
    place, x = ovals[0]
    y = staff['rows'][2] - place * space / 2
    if abs(y - stem['y0']) > 0.45 * space:
        return
    left, right = round(b['x'] + 0.5 * space), round(sx - 0.5 * space)
    band = bare[max(0, round(end - 1.25 * space)):round(end + 0.25 * space), left:right]
    if not band.size:
        return
    runs = np.flatnonzero(np.diff(np.r_[False, band.mean(axis=1) > 0.7, False]))
    if len(runs) != 4:
        return
    u, v, w, z = runs
    if not (0.12 * space < min(v - u, z - w) and 0.22 * space < w - v < 0.85 * space):
        return
    # The primary beam continues to the note with the accidental.
    beam = bare[round(end - 0.45 * space):round(end + 0.25 * space), sx:round(d['x'])]
    if not beam.size or beam.any(axis=0).mean() < 0.98:
        return
    high.update(dot=True, dot_sure=True, tails={'up': 0})
    last['tails'] = {'down': 1}
    return dict(staff=start['staff'], staff_ref=staff, place=place, cx=x, cy=y,
                x0=sx, x1=2 * x - sx, y0=round(y - 0.4 * space), y1=round(y + 0.4 * space),
                hollow=False, hole=0, dot=False, tails={'down': 2}, ledgers=[], flag_ink=[], from_fragment=True,
                stems=[dict(direction='down', x=sx, end=end, length=end - y, marks=[], beam_only=False)])


def _beam_above_half(layers, row, space):
    """Align four handwritten eighth notes with a displaced half note below the first stem."""
    ink = layers.get('ink')
    if ink is None or not layers.get('strokes'):
        return
    for j in range(len(row) - 4):
        first, low, *rest = row[j:j + 5]
        if (low.get('sign') is None or not low['hollow'] or low.get('tails') != {'down': 0}
                or first['hollow'] or first.get('tails') not in ({'up': 1}, {'down': 0})
                or not 0.7 * space < low['cx'] - first['cx'] < 1.25 * space
                or not 0.65 * space < low['cy'] - first['cy'] < 1.2 * space
                or any(n.get('dot') for n in row[j:j + 5])
                or any(n['hollow'] or n.get('tails') != {'up': 1} or len(n['stems']) != 1 for n in rest)):
            continue
        next_stem = rest[0]['stems'][0]
        if next_stem.get('x') is None or next_stem.get('end') is None:
            continue
        # A gap between the stem and the head can put both heads on the lower stem.
        for stroke in layers['strokes']:
            x, y = stroke['x'], stroke['y0']
            if (not stroke.get('slim') or abs(x - low['cx']) > 0.45 * space
                    or not 0.12 * space < first['cy'] - stroke['y1'] < 0.7 * space
                    or not 2.5 * space < first['cy'] - y < 5 * space
                    or not 2 * space < next_stem['x'] - x < 7 * space
                    or abs(y - next_stem['end']) > 0.6 * space):
                continue
            # Require a continuous band between the first two stems.
            xs = np.arange(round(x), round(next_stem['x']))
            ys = np.rint(np.linspace(y, next_stem['end'], len(xs))).astype(int)
            if (xs[0] < 0 or xs[-1] >= ink.shape[1] or ys.min() < 0 or ys.max() + space >= len(ink)
                    or any(ink[ys + round(depth * space), xs].mean() < 0.88 for depth in (0.2, 0.4))):
                continue
            stem = dict(direction='up', x=x, end=y, length=first['cy'] - y, marks=[], beam_only=True)
            first.update(stems=[stem], tails={'up': 1}, paired_attack=low['cx'])
            low['paired_attack'] = low['cx']
            break


def _detached_band(bare, left, right, space):
    """Find a short, thick stroke between the ends of two stems."""
    if any(stem.get(k) is None for stem in (left, right) for k in ('x', 'end')):
        return False
    dx = right['x'] - left['x']
    if not 1.7 * space < dx < 3.6 * space or abs(left['end'] - right['end']) > .65 * space:
        return False
    x0, x1 = round(left['x'] + .15 * space), round(right['x'] - .15 * space)
    y0 = round(min(left['end'], right['end']) - .7 * space)
    y1 = round(max(left['end'], right['end']) + .7 * space)
    if x0 < 0 or y0 < 0 or x1 > bare.shape[1] or y1 > bare.shape[0]:
        return False
    patch = bare[y0:y1, x0:x1].astype(np.uint8)
    for x, y, w, h, area in cv2.connectedComponentsWithStats(patch)[2][1:]:
        if (x > 0 and x + w < patch.shape[1] and .44 * dx < w < .9 * dx and .24 * space < h < .8 * space
                and .20 * space < area / w < .62 * space and area > .45 * w * h
                and abs(x0 + x + w / 2 - (left['x'] + right['x']) / 2) < .38 * space
                and abs(y0 + y + h / 2 - (left['end'] + right['end']) / 2) < .43 * space):
            return True
    return False


def _chord_band(bare, first, second, space):
    """Check the shared stems of two chords below an eighth-note pair."""
    groups = []
    for col in (first, second):
        pair = [n for n in col if n['tails'] == {'down': 0}]
        if (len(col) > 3 or len(pair) != 2
                or any(n['hollow'] or n.get('dot') or len(n['stems']) != 1 for n in pair)
                or pair[0]['stems'][0].get('x') != pair[1]['stems'][0].get('x')):
            return
        groups.append(pair)
    if _detached_band(bare, groups[0][0]['stems'][0], groups[1][0]['stems'][0], space):
        for chord in groups:
            for n in chord:
                n['tails']['down'] = 1


def _detached_beams(bare, row, space, above):
    """Require separate beam strokes above and below two handwritten chords."""
    from .paired_notes import _columns

    for first, second in itertools.pairwise(_columns(row, space)):
        a, b = first[0]['cx'], second[0]['cx']
        if any(max(abs(a - x), abs(b - y)) < .55 * space for x, y in above):
            _chord_band(bare, first, second, space)
        if len(first) != 2 or len(second) != 2:
            continue
        pairs = [sorted(col, key=lambda n: n['cy']) for col in (first, second)]
        if any(n['hollow'] or n.get('dot') or len(n['stems']) != 1
               or n['tails'] != {direction: 0} or n['stems'][0]['direction'] != direction
               for pair in pairs for n, direction in zip(pair, ('up', 'down'))):
            continue
        if all(_detached_band(bare, a['stems'][0], b['stems'][0], space) for a, b in zip(*pairs)):
            above.append((a, b))
            for upper, lower in pairs:
                upper['tails']['up'] = lower['tails']['down'] = 1


def _dotted_third(bare, high, low, following, space):
    """Check for a lower head to the left of two handwritten dots."""
    if (not low.get('from_handdet') or not low.get('dot') or not high.get('dot')
            or low.get('tails') != {'up': 0} or high.get('tails') != {'up': 0}
            or following.get('tails') != {'up': 1}
            or any(h.get('hollow') for h in (high, low, following))
            or round(high['place']) - round(low['place']) != 2
            or round(high['place']) - round(following['place']) != 1
            or not space < low['cx'] - high['cx'] < 1.9 * space
            or not 3 * space < following['cx'] - high['cx'] < 7 * space):
        return
    # A stroke between the two dots can look like a short upstem.
    x, y = high['cx'], low['cy']
    if x < space or y < space or y + 1.1 * space >= len(bare):
        return
    top, bottom = round(y - 0.22 * space), round(y + 0.22 * space)
    radius = round(0.33 * space)
    head = bare[top:bottom, round(x) - radius:round(x) + radius]
    dot = bare[top:bottom, round(low['cx']) - radius:round(low['cx']) + radius]
    if not head.size or not dot.size or head.mean() < 0.85 or dot.mean() > 0.7:
        return
    left = round(x - 0.8 * space)
    stem = bare[round(y + 0.35 * space):round(y + 1.1 * space), left:round(x - 0.3 * space)]
    columns = np.flatnonzero(stem.mean(axis=0) > 0.9)
    if not 0.08 * space <= len(columns) <= 0.4 * space:
        return
    sx = left + round(float(columns.mean()))
    dx = round(x - low['cx'])
    low.update(cx=x, x0=low['x0'] + dx, x1=low['x1'] + dx, tails={'down': 0},
               stems=[dict(direction='down', x=sx, end=round(y + 1.1 * space),
                           length=1.1 * space, marks=[], beam_only=False)])


def _unbarred(layers, heads, bars, rests):
    from .rests import before_accidentals

    if 'bare' not in layers:
        return
    above = {}
    ensemble = {s.get('system') for s in layers['staves'] if s.get('number', 0)}
    for i, staff in enumerate(layers['staves']):
        if not np.isfinite(staff['space']) or staff['space'] < 10:
            continue
        row = sorted((h for h in heads if h['staff'] == i), key=lambda h: h['cx'])
        if layers.get('crisp_page'):
            fragments = {id(h) for h in _signed_beams(layers['bare'], row, staff['space'])}
            if fragments:
                heads[:] = [h for h in heads if id(h) not in fragments]
                row = [h for h in row if id(h) not in fragments]
            for note in _crossing_slurs(row, staff['space']):
                if _thin_arc(layers['bare'], note['stems'][0], staff['space']):
                    note['tails']['up'] = 0
                    # The stem classifier and the beam check both saw the same slur.
                    stem = note['stems'][0]
                    stem.update(marks=[], beam_only=False)
                    note['crossing_slur'] = True
        paired = staff.get('system') in ensemble
        if paired or layers.get('crisp_page'):
            check = _under_whole if paired else _wide_dot
            for left, right in itertools.pairwise([-np.inf, *sorted(bars.get(i, ())), np.inf]):
                cuts = sorted(r['x'] for r in rests if r['staff'] == i and left < r['x'] < right)
                group = [h for h in row if left < h['cx'] < right]
                if not cuts and (paired or bars.get(i)):
                    check(layers['bare'], group, staff['space'])
                for a, b in itertools.pairwise([left, *cuts, right]):
                    notes = [h for h in group if a < h['cx'] < b]
                    if paired:
                        _detached_beams(layers['bare'], notes, staff['space'], above.setdefault(staff.get('system'), []))
                        if layers.get('_handwritten_page'):
                            _beam_above_half(layers, notes, staff['space'])
                    else:
                        _secondary_after_dot(notes, staff['space'])
        if paired:
            continue
        if layers.get('_handwritten_page'):
            for low, x in itertools.pairwise([-np.inf, *sorted(bars.get(i, ())), np.inf]):
                line = [h for h in row if low < h['cx'] < x]
                _handwritten_flags(layers, staff, line)
                _dot_over_ison(layers['bare'], staff, line)
                for j in range(len(line) - 5):
                    extra = _inner_sixteenth(layers, staff, line[j:j + 6])
                    if extra is not None:
                        heads.append(extra)
        if bars.get(i):
            continue
        if layers.get('_handwritten_page'):
            for a, b, c in zip(row, row[1:], row[2:]):
                _dotted_third(layers['bare'], a, b, c, staff['space'])
            tips = {id(h) for h in _natural_beam(layers['bare'], row, staff['space'])}
            cue = _opening_flags(layers['bare'], staff, row, rests)
            if cue:
                tips.add(id(cue))
            if tips:
                heads[:] = [h for h in heads if id(h) not in tips]
                row = [h for h in row if id(h) not in tips]
        before_accidentals(layers, staff, i, row, rests)
        _interrupted_beam(layers['bare'], row, staff)


def restore(layers: dict, heads: list[dict], bars: dict, rests: list[dict], beats) -> None:
    """Correct both voices only when the printed rhythm fills the measure."""
    _unbarred(layers, heads, bars, rests)
    if beats != 4:
        return
    if layers.get('_handwritten_page'):
        from .scan_fragments import measured
        measured(layers, heads, bars, rests)
        return
    if layers.get('crisp_page') and layers.get('bare') is not None:
        for i, staff in enumerate(layers['staves']):
            if not np.isfinite(staff['space']) or staff['space'] < 10:
                continue
            row = [h for h in heads if h['staff'] == i]
            for left, right in itertools.pairwise([-np.inf, *sorted(bars.get(i, ())), np.inf]):
                if not any(r['staff'] == i and left < r['x'] < right for r in rests):
                    group = [h for h in row if left < h['cx'] < right]
                    _divided_beats(layers['bare'], group, staff['space'])
                    _broken_eighth_pair(layers['bare'], group, staff['space'])
    if not rests:
        return
    for i, staff in enumerate(layers['staves']):
        if (
            not np.isfinite(staff['space'])
            or staff['space'] < 12
            or len(staff['rows']) != 5
            or not np.isfinite(staff['rows']).all()
        ):
            continue
        own = sorted([h for h in heads if h['staff'] == i], key=lambda h: h['cx'])
        edges = [0, *bars.get(i, ()), layers['ink'].shape[1]]
        for a, b in itertools.pairwise(edges):
            pauses = [r for r in rests if r['staff'] == i and a < r['x'] < b]
            if len(pauses) != 1 or pauses[0]['length'] != 0.5:
                continue
            row = [h for h in own if a < h['cx'] < b]
            result = _measure(layers, row, i, pauses[0])
            # Keep the original head objects because other marks can refer to them.
            for h in result:
                original = h.pop('_source', None)
                if original is None:
                    heads.append(h)
                else:
                    original.update(h)
