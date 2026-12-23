"""Recover notes from separate ink fragments in handwritten melodies."""

import cv2
import numpy as np


def _melody_stem(head, space):
    """Check the stem and the independent symbol reading for one note."""
    symbol = head.get('symnet')
    if (symbol is None or symbol[int(head['hollow'])] < 0.95 or abs(head['place']) > 4.5
            or len(head['stems']) != 1 or head.get('from_handdet')):
        return False
    stem = head['stems'][0]
    direction = stem['direction']
    offset = (stem['x'] - head['cx']) * (1 if direction == 'up' else -1)
    return (not stem.get('lost') and head.get('tails') == {direction: 0}
            and 0.25 * space < offset < 1.15 * space
            and 2.5 * space <= abs(head['cy'] - stem['end']) <= 4.5 * space
            and min(stem.get('inked', 0), stem.get('slim', 0)) >= 2 * space)


def restore_phrases(staves, bars, heads, kept):
    """Retain a complete melody when the note classifier rejects most of a measure."""
    accepted = {id(h) for h in kept}
    measures = {}
    for head in heads:
        i = head['staff']
        bar = sum(edge < head['cx'] for edge in bars.get(i, ()))
        measures.setdefault((i, bar), []).append(head)
    restored = set()
    for (i, _), row in measures.items():
        if len(row) < 4:
            continue
        rejected = [h for h in row if id(h) not in accepted or h.get('_nn_fp_diam_defer')]
        if not len(row) / 2 < len(rejected) < len(row):
            continue
        space = staves[i]['space']
        if not all(_melody_stem(h, space) for h in row):
            continue
        row.sort(key=lambda h: h['cx'])
        if any(not 2 * space < b['cx'] - a['cx'] < 9 * space for a, b in zip(row, row[1:])):
            continue
        # The vertical strokes belong to the melody. A drone cue has no full stem.
        for head in rejected:
            head.pop('_nn_fp_diam_defer', None)
            restored.add(id(head))
    if not restored:
        return kept
    return [h for h in heads if id(h) in accepted or id(h) in restored]


def _note(staff, i, x, y, place, sx, end, flags, *, hollow=False):
    space = staff['space']
    stem = dict(direction='up', x=sx, end=end, length=y - end, marks=[], beam_only=False)
    return dict(staff=i, staff_ref=staff, cx=x, cy=y, place=place,
                x0=round(2 * x - sx), x1=round(sx), y0=round(y - 0.4 * space), y1=round(y + 0.4 * space),
                hollow=hollow, hole=0.2 if hollow else 0, dot=False, stems=[stem], tails={'up': flags},
                ledgers=[], flag_ink=[], from_fragment=True)


def _flat_and_head(bare, sx, y, space):
    """Check the bowl and upright stroke of a flat beside the lower end of a stem."""
    def patch(a, b, top, bottom):
        return bare[round(y + top * space):round(y + bottom * space),
                    round(sx + a * space):round(sx + b * space)]

    shaft = patch(-1.95, -1.2, -0.85, 0.65)
    if not shaft.size or shaft.sum(axis=0).max() < 0.95 * space:
        return False
    pos = round(sx - 1.95 * space) + int(shaft.sum(axis=0).argmax())
    offset = (pos - sx) / space
    lip = patch(offset + 0.26, offset + 0.65, -0.45, 0.18)
    upper = patch(offset + 0.26, offset + 0.65, -0.83, -0.45)
    # The staff line can divide the head. Require a piece on each side.
    top = patch(-0.85, -0.15, -0.48, -0.03)
    bottom = patch(-0.85, -0.15, 0.03, 0.48)
    return (lip.sum() > 0.04 * space ** 2 and upper.sum() < 0.02 * space ** 2
            and min(top.sum(), bottom.sum()) > 0.05 * space ** 2)


def _beamed_flat(layers, staff, left, right):
    """Check a gap after a single eighth note for a second stem and a flat."""
    space = staff['space']
    first = left['stems'][0]
    place = round(left['place']) + 1
    y = staff['rows'][2] - place * space / 2
    if ('end' not in first or y < 3.5 * space or round(right['place']) != place - 1
            or not 4 * space < right['cx'] - left['cx'] < 7.5 * space):
        return
    bare = layers['bare']
    for stroke in layers.get('strokes', ()):
        sx, end = stroke['x'], stroke['y0']
        if (not 2.0 * space < sx - first['x'] < 3.75 * space or right['cx'] - sx < 1.5 * space
                or abs(stroke['y1'] - y) > 0.25 * space or not 1.75 * space < y - end < 3 * space
                or not 0.25 * space < first['end'] - end < space):
            continue
        if not _flat_and_head(bare, sx, y, space):
            continue
        beam = bare[round(end - 0.08 * space):round(first['end'] + 0.16 * space),
                    round(first['x'] + 0.1 * space):round(sx - 0.15 * space)]
        if beam.size and beam.any(axis=0).mean() >= 0.45:
            h = _note(staff, left['staff'], sx - 0.42 * space, y, place, sx, end, 1)
            h['sign'] = -1
            return h


def _joined_flat_quarter(layers, staff, left, right):
    """Separate a flat from the down stem of the next higher quarter note."""
    space = staff['space']
    distance = right['cx'] - left['cx']
    place = round(left['place']) + 1
    if (round(right['place']) != place - 1 or place % 2 or not 0 <= place <= 4
            or not 8 * space < distance < 19 * space):
        return
    ink = layers['bare']
    y = staff['rows'][2] - 0.5 * place * space
    if y < 3 * space or y + 4 * space >= ink.shape[0]:
        return
    for stroke in layers.get('strokes', ()):
        x = stroke['x']
        if (not stroke.get('slim') or abs(x - (left['cx'] + right['cx']) / 2) > 1.5 * space
                or not 1.7 * space < y - stroke['y0'] < 2.65 * space
                or not 2.9 * space < stroke['y1'] - y < 4.1 * space):
            continue
        # The upper part is the shaft of the flat. The lower part is the note stem.
        start, end = round(x - 1.4 * space), round(x + 1.4 * space)
        upper = ink[round(y - 1.55 * space):round(y - 0.75 * space), start:end]
        lower = ink[round(y + 0.9 * space):round(y + 2.75 * space), start:end]
        high = np.flatnonzero(upper.mean(axis=0) > 0.85)
        low = np.flatnonzero(lower.mean(axis=0) > 0.85)
        if not all(0.1 * space < len(run) < 0.6 * space for run in (high, low)):
            continue
        flat, stem = start + high.mean(), start + low.mean()
        if not 0.85 * space < stem - flat < 1.55 * space:
            continue
        # Both the bowl and the solid notehead must cross the staff line.
        def dark(a, b):
            area = ink[round(y - 0.38 * space):round(y + 0.38 * space), round(a):round(b)]
            return area.size and area.mean() > 0.58

        if not dark(flat + 0.2 * space, stem - 0.16 * space) or not dark(stem + 0.2 * space, stem + space):
            continue
        cx = stem + 0.54 * space
        down = dict(direction='down', x=float(stem), end=stroke['y1'], length=stroke['y1'] - y,
                    marks=[], beam_only=False)
        return dict(staff=left['staff'], staff_ref=staff, cx=float(cx), cy=y, place=place,
                    x0=round(stem), x1=round(2 * cx - stem), y0=round(y - 0.5 * space), y1=round(y + 0.5 * space),
                    hollow=False, hole=0, dot=False, stems=[down], tails={'down': 0}, sign=-1, ledgers=[],
                    flag_ink=[], from_fragment=True)


def _faint_half(bare, staff, left, right):
    """Find a hollow head with a broken stem in a wide gap before an accidental."""
    space = staff['space']
    a = round(left['cx'] + 2.7 * space)
    b = round(right['cx'] - 2.7 * space)
    mid = staff['rows'][2]
    top = max(0, round(mid - 2 * space))
    tile = bare[top:round(mid + 2 * space), a:b]
    if not tile.size:
        return
    fragments = cv2.connectedComponentsWithStats(tile)[2][1:].tolist()
    found = []
    for u, v, w, h, area in fragments:
        if not (0.22 * space < w < 0.58 * space and 0.45 * space < h < 0.85 * space
                and 0.25 < area / (w * h) < 0.73):
            continue
        x, y = a + u, top + v + h / 2
        place = round(2 * (mid - y) / space)
        if (place % 2 == 0 or abs(mid - 0.5 * place * space - y) > 0.14 * space
                or y < 3 * space or x + 1.3 * space > b):
            continue
        for p, q, sw, sh, _ in fragments:
            sx = a + p + sw / 2
            if (not 0.85 * space < sx - x < 1.35 * space or sw > 0.24 * space
                    or not 0.44 * space < sh < space or abs(top + q + sh - y) > 0.16 * space):
                continue
            cx = (x + sx) / 2
            center = bare[round(y - 0.14 * space):round(y + 0.14 * space),
                          round(cx - 0.14 * space):round(cx + 0.14 * space)]
            rim = bare[round(y + 0.15 * space):round(y + 0.42 * space),
                       round(cx):round(sx - 0.12 * space)]
            if center.any() or rim.sum() < 0.012 * space ** 2:
                continue
            # Two separate pieces must line up above the right edge of the oval.
            start = round(y - 2.5 * space)
            col = bare[start:round(y - 0.82 * space), round(sx - 0.24 * space):round(sx + 0.15 * space)]
            rows = np.flatnonzero(col.any(axis=1))
            if (rows.size >= 0.2 * space and rows[-1] - rows[0] >= 0.58 * space
                    and np.diff(rows).max() >= 0.22 * space):
                found.append(_note(staff, left['staff'], cx, y, place, sx, start + int(rows[0]), 0, hollow=True))
    if len(found) == 1:
        return found[0]


def _close_dot(bare, note, space):
    """Find the narrow gap before a dot when the staff lines touch it."""
    x, y = round(note['cx']), round(note['cy'])
    reach = round(0.25 * space)
    if y < reach or round(note['place']) % 2 == 0:
        return False
    patch = bare[y - reach:y + reach, x:x + round(2.3 * space)]
    if not patch.size:
        return False
    edges = np.flatnonzero(np.diff(np.r_[False, patch.mean(axis=0) > 0.55, False]))
    if len(edges) != 4:
        return False
    a, b, c, d = edges
    return (a == 0 and 0.07 * space < c - b < 0.56 * space and 0.5 * space < c < space
            and 0.3 * space < d - c < 0.73 * space and d < patch.shape[1] - 0.4 * space)


def _held_below(bare, staff, notes):
    """Check a dotted melody over a whole note when a natural looks like a downstem."""
    from .scan_chords import _openings

    space = staff['space']
    for j in range(len(notes) - 3):
        high, low = sorted(notes[j:j + 2], key=lambda n: n['cy'])
        if (any(h.get('tails') != {'up': 0} or len(h.get('stems', ())) != 1 or h.get('dot')
                or h.get('hollow') for h in (high, low))
                or abs(low['cx'] - high['cx']) > 0.45 * space
                or not 1.5 * space < low['cy'] - high['cy'] < 3 * space
                or abs(low['cy'] - low['stems'][0].get('end', -1)) > 1.45 * space
                or not _close_dot(bare, high, space)):
            continue
        holes = [(x, y) for x, y, w, h, fill in _openings(bare, low, space)
                 if 0.55 < w < 1.15 and 0.25 < h < 0.75 and fill > 0.42
                 and abs(x - low['cx']) < 0.23 * space and abs(y - low['cy']) < 0.23 * space]
        if len(holes) != 1:
            continue
        # Count the upper rhythm in eighths. The lower part must sustain all eight.
        count, previous, collisions = 3, high, []
        for note in notes[j + 2:]:
            tails = note.get('tails', {})
            if (note['cx'] - previous['cx'] < 2 * space or tails.get('up') not in (0, 1)
                    or note.get('dot') or note.get('hollow')):
                break
            if 'down' in tails:
                down = next((s for s in note['stems'] if s['direction'] == 'down'), None)
                if (not down or note.get('sign') != 0 or tails['down'] or tails['up'] != 1
                        or not 0.8 * space < note['cx'] - down['x'] < 1.5 * space
                        or not 0.95 * space < down['end'] - note['cy'] < 2 * space):
                    break
                collisions.append(note)
            count += 2 - tails['up']
            if count >= 8:
                if count == 8 and len(collisions) == 1:
                    high.update(dot=True, dot_sure=True)
                    low.update(stems=[], tails={}, hollow=True, hole=0.2)
                    signed = collisions[0]
                    signed.update(stems=[s for s in signed['stems'] if s['direction'] == 'up'], tails={'up': 1})
                break
            previous = note


def _same_natural(bare, staff, row, x, place):
    """Compare a sign that touches a stem with a separate natural on the same staff."""
    space, mid = staff['space'], staff['rows'][2]
    left, right, high = round(2.35 * space), round(0.5 * space), round(1.8 * space)
    margin = round(0.55 * space)
    y = round(mid - place * space / 2)
    if x < left + margin or y < high + margin:
        return False
    area = bare[y - high - margin:y + high + margin, x - left - margin:x - right + margin]
    for other in row:
        if (other.get('sign') != 0 or abs(x - other['cx']) < 4 * space
                or round(other['place']) % 2 != place % 2):
            continue
        cx = round(other['cx'])
        cy = round(mid - round(other['place']) * space / 2)
        if cx < left or cy < high:
            continue
        sign = bare[cy - high:cy + high, cx - left:cx - right]
        if (sign.shape != (2 * high, left - right) or any(a < b for a, b in zip(area.shape, sign.shape))
                or not 0.18 < sign.mean() < 0.68):
            continue
        if cv2.matchTemplate(area, sign, cv2.TM_CCOEFF_NORMED).max() > 0.71:
            return True
    return False


def _lower_beam(bare, staff, row, low, high, following):
    """Find two beamed downstems beside a separate quarter note and a natural."""
    from .beams import _ovals

    space, x, y = staff['space'], low['cx'], low['cy']
    if (any(h.get('hollow') or h.get('dot') or h.get('sign') is not None
            or h.get('tails') != {'down': 1} or len(h.get('stems', ())) != 1 for h in (low, high))
            or not 0.3 * space < high['cx'] - x < 1.15 * space
            or not 1.1 * space < y - high['cy'] < 2.3 * space
            or not 7 * space < following['cx'] - x < 16 * space):
        return
    start = round(x - 1.6 * space)
    stop = round(following['cx'] - 2 * space)
    if start < 0 or y < 3 * space or y + 4 * space >= bare.shape[0]:
        return
    strip = bare[round(y + 0.6 * space):round(y + 2.15 * space), start:stop]
    if not strip.size:
        return
    cols = np.flatnonzero(strip.mean(axis=0) > 0.88) + start
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    if len(runs) != 3 or not all(0.12 * space < len(r) < 0.68 * space for r in runs):
        return
    quarter, first, last = (round(r.mean()) for r in runs)
    if (not all(strip[:, sx - start].any() for sx in (quarter, first, last))
            or not 0.4 * space < x - quarter < 1.35 * space or abs(first - x) > 0.34 * space
            or not 3.5 * space < last - first < 8 * space):
        return
    # Only the second and third stems connect below the staff.
    beam = bare[round(y + 0.8 * space):round(y + 3.1 * space),
                first + round(0.65 * space):last - round(0.65 * space)]
    gap = strip[:, runs[0][-1] + 1 - start:runs[1][0] - start]
    end = np.flatnonzero(beam.mean(axis=1) > 0.86)
    if (not 0.2 * space < len(end) < 0.95 * space or end[-1] - end[0] + 1 != len(end)
            or beam.mean(axis=0).min() < 0.13 or gap[len(gap) // 2:].mean() > 0.21):
        return
    heads = _ovals(bare, staff, last + 0.65 * space)
    if len(heads) != 1:
        return
    place, cx = heads[0]
    if (abs(place - round(high['place'])) != 1 or place <= round(low['place'])
            or not _same_natural(bare, staff, row, cx, place)):
        return

    def stem(sx, cy):
        top = round(y + 0.6 * space)
        rows = np.flatnonzero(bare[top:round(y + 3.25 * space), sx])
        bottom = top + int(rows[-1])
        return dict(direction='down', x=sx, end=bottom, length=bottom - cy, marks=[], beam_only=False)

    # The upper part follows the beam. All three written stems point down.
    cy = staff['rows'][2] - place * space / 2
    high.update(stems=[stem(first, high['cy'])], paired_attack=x, beam_voice=1)
    low.update(stems=[stem(quarter, low['cy'])], paired_attack=x, tails={'down': 0})
    return dict(staff=low['staff'], staff_ref=staff, place=place, cx=cx, cy=cy,
                x0=last, x1=2 * cx - last, y0=round(cy - 0.4 * space), y1=round(cy + 0.4 * space),
                hollow=False, hole=0, dot=False, stems=[stem(last, cy)], tails={'down': 1}, beam_voice=1,
                sign=0, ledgers=[], flag_ink=[], from_fragment=True)


def _opening_hold(layers, staff, row, edges, heads):
    """Check for an open half note before a quarter note with an accidental."""
    space = staff['space']
    end = min(edges)
    start = staff.get('x0')
    first = [n for n in row if n['cx'] < end]
    if (start is None or len(first) != 1 or first[0].get('sign') is None or not layers.get('strokes')
            or first[0].get('tails') != {'down': 0} or first[0]['hollow'] or first[0].get('dot')
            or first[0]['cx'] - start < 10 * space or end - first[0]['cx'] > 3 * space):
        return
    final = first[0]
    # The adjacent singer starts on a dotted quarter and reaches the same last beat.
    if staff.get('number', 0) < 1:
        return
    upper = sorted((n for n in heads if n['staff'] == final['staff'] - 1 and n['cx'] < end),
                   key=lambda n: n['cx'])
    if (len(upper) != 4 or not upper[0].get('dot') or any(n.get('dot') for n in upper[1:])
            or any(n['hollow'] for n in upper) or abs(upper[-1]['cx'] - final['cx']) > space
            or [n.get('tails') for n in upper] != [{'up': 0}, {'up': 1}, {'up': 0}, {'up': 0}]):
        return
    stems = [s for s in layers['strokes'] if abs(s['x'] - upper[0]['cx']) < space
             and s.get('slim') and 2.1 * space < s['y1'] - s['y0'] < 3.6 * space
             and staff['rows'][0] - .25 * space <= s['y0'] <= staff['rows'][2] + .25 * space]
    if len(stems) != 1:
        return
    stem, = stems
    sx = stem['x']
    line = min(range(3), key=lambda j: abs(staff['rows'][j] - stem['y0']))
    y = staff['rows'][line]
    x = sx + .5 * space
    if abs(y - stem['y0']) > .25 * space or abs(y - final['cy']) > 1.5 * space:
        return
    # A broken rim leaves a gap between the stem and the lower curve of the head.
    left, top = round(sx - .25 * space), round(y + .15 * space)
    rim = layers['bare'][top:round(y + .45 * space), left:round(sx + 1.1 * space)]
    if min(left, top) < 0 or not rim.size:
        return
    runs = [np.flatnonzero(line) for line in rim]
    if sum(len(r) > .42 * space and np.diff(r).max() > .13 * space for r in runs) < .16 * space:
        return
    left, top = round(x + .65 * space), round(y - space)
    patch = layers['bare'][top:round(y), left:round(x + 1.9 * space)]
    if top < 0 or not patch.size:
        return
    for a, b, w, h, area in cv2.connectedComponentsWithStats(patch)[2][1:].tolist():
        if (a and b and a + w < patch.shape[1] and b + h < patch.shape[0]
                and .22 * space < min(w, h) <= max(w, h) < .5 * space
                and abs(top + b + h / 2 - y + space / 2) < .17 * space and area > .54 * w * h):
            down = dict(direction='down', x=sx, end=stem['y1'], length=stem['y1'] - y, marks=[], beam_only=False)
            return dict(staff=final['staff'], staff_ref=staff, cx=x, cy=y, place=4 - line * 2,
                        x0=round(sx), x1=round(x + .6 * space), y0=round(y - .5 * space), y1=round(y + .5 * space),
                        hollow=True, hole=.2, dot=True, dot_sure=True, stems=[down], tails={'down': 0},
                        ledgers=[], flag_ink=[], from_fragment=True)


def missing_notes(layers, staff, row, edges, heads=()):
    """Check the other voice or two adjacent notes for the location of a missing note."""
    space = staff['space']
    if space < 10 or not np.isfinite(space):
        return
    if edges:
        if hold := _opening_hold(layers, staff, row, edges, heads):
            yield hold
        return
    if staff.get('number', 0):
        return
    notes = sorted(row, key=lambda n: n['cx'])
    if any(h.get('sign') == 0 for h in row):
        _held_below(layers['bare'], staff, notes)
        for a, b, c in zip(notes, notes[1:], notes[2:]):
            found = _lower_beam(layers['bare'], staff, row, a, b, c)
            if found:
                yield found
    for left, right in zip(notes, notes[1:]):
        if (any(h.get('hollow') or h.get('dot') or len(h.get('stems', ())) != 1 for h in (left, right))
                or right.get('tails') != {'up': 0}):
            continue
        note = None
        if left.get('tails') == {'up': 1}:
            note = _beamed_flat(layers, staff, left, right)
        elif (left.get('tails') == {'up': 0} and right.get('sign') is not None
              and 8 * space < right['cx'] - left['cx'] < 16 * space):
            note = _faint_half(layers['bare'], staff, left, right)
        if note is None and left.get('tails') == {'up': 0}:
            note = _joined_flat_quarter(layers, staff, left, right)
        if note is not None:
            yield note


def _quarter_pair(layers, staff, left, right):
    """Find two faded quarters between the first and last quarters of a measure."""
    space = staff['space']
    if (right.get('sign') is None or not 10 * space < right['cx'] - left['cx'] < 18 * space
            or any(n.get('hollow') or n.get('dot') or n.get('tails') != {'up': 0}
                   or len(n.get('stems', ())) != 1 for n in (left, right))):
        return []
    step = (right['cx'] - left['cx']) / 3
    mid = staff['rows'][2]
    pair = []
    for stroke in layers.get('strokes', ()):
        x, top, end = stroke['x'], stroke['y0'], stroke['y1']
        if (not left['cx'] + step < x < right['cx'] - 0.6 * step
                or not 2.65 * space < end - top < 3.6 * space or abs(end - mid) > 2 * space):
            continue
        place = round(2 * (mid - end) / space)
        y = mid - place * space / 2
        if abs(y - end) > 0.19 * space:
            continue
        # The head can split in several places where it crosses a staff line.
        patch = layers['bare'][round(y - 0.58 * space):round(y + 0.56 * space),
                               round(x - 1.78 * space):round(x - 0.15 * space)]
        if not patch.size or patch.sum() < 0.35 * space ** 2 or patch.any(axis=0).sum() < 1.05 * space:
            continue
        if min(band.sum() for band in np.array_split(patch, 2, axis=1)) < 0.1 * space ** 2:
            continue
        cx = x - 0.83 * space
        pair.append(_note(staff, left['staff'], cx, y, place, x, top, 0))
    pair.sort(key=lambda n: n['cx'])
    if len(pair) != 2 or any(abs(n['cx'] - left['cx'] - j * step) > 0.23 * step
                             for j, n in enumerate(pair, 1)):
        return []
    return pair


def _dot_after(bare, first, space):
    """Check the gap after a quarter for an isolated dot that touches a staff line."""
    x, y = first['cx'], first['cy']
    a, b = round(x + 1.35 * space), round(x + 3.35 * space)
    t = max(0, round(y - space))
    crop = bare[t:round(y + space), a:b]
    if not crop.size:
        return False
    for u, v, w, h, area in cv2.connectedComponentsWithStats(crop)[2][1:].tolist():
        if (u and v and u + w < crop.shape[1] and v + h < crop.shape[0]
                and 0.28 * space < w < 0.74 * space and 0.4 * space < h < 1.32 * space
                and abs(t + v + h / 2 - y) < 0.3 * space and area > 0.46 * w * h):
            return True
    return False


def _flag_on_line(bare, staff, eighth, tip):
    """Check whether an opposing head on a line is the short flag on the same stem."""
    space = staff['space']
    if (tip.get('tails') != {'down': 1} or tip.get('sign') is not None
            or len(tip.get('stems', ())) != 1 or eighth.get('tails') != {'up': 0}
            or not 0.3 * space < tip['cx'] - eighth['cx'] < 1.85 * space
            or not 1.5 * space < eighth['cy'] - tip['cy'] < 2.65 * space
            or min(abs(y - tip['cy']) for y in staff['rows']) > 0.22 * space):
        return False
    stem = eighth['stems'][0]
    if (not 0 < tip['cx'] - stem['x'] < 0.7 * space
            or abs(tip['stems'][0].get('end', 0) - eighth['cy']) > 0.33 * space):
        return False
    # Require the same shaft below the flag and a clear gap beyond its right tip.
    row = round(tip['cy'])
    x = round(stem['x'])
    stem_band = bare[row:round(eighth['cy'] - 0.35 * space), x - round(0.28 * space):x + round(0.28 * space)]
    line = bare[row - round(0.5 * space):row + round(0.5 * space), x:round(x + 1.7 * space)]
    return (stem_band.size and line.size and stem_band.any(axis=1).mean() > 0.82
            and line[:, :round(0.85 * space)].mean() > 0.36 and line[:, round(1.25 * space):].mean() < 0.12)


def _dotted_entry(bare, staff, row):
    """Read a dotted quarter and an eighth before a signed run of eighths."""
    space = staff['space']
    for j, (first, eighth) in enumerate(zip(row, row[1:])):
        if (first.get('tails') != {'up': 0} or first.get('hollow') or eighth.get('hollow')
                or len(eighth.get('stems', ())) != 1 or eighth.get('dot')
                or not 4.8 * space < eighth['cx'] - first['cx'] < 8 * space):
            continue
        tail = row[j + 2:j + 5]
        if len(tail) < 2:
            continue
        tip = None
        if eighth.get('tails') == {'up': 0} and _flag_on_line(bare, staff, eighth, tail[0]):
            tip, *tail = tail
        if len(tail) < 2 or (tip is None and eighth.get('tails') != {'up': 1}):
            continue
        if (tail[0].get('sign') is None or not 4 * space < tail[0]['cx'] - eighth['cx'] < 10 * space
                or not all(1 in h.get('tails', {}).values() for h in tail[:2])
                or not _dot_after(bare, first, space)):
            continue
        first.update(dot=True, dot_sure=True)
        if tip is not None:
            eighth['tails']['up'] = 1
            yield tip


def _pickup_half(layers, staff, row, edges, rests):
    """Check a wide half note and a short barline before four handwritten quarter notes."""
    from .scan_barlines import _short_bar

    space = staff['space']
    if (not edges or not layers.get('strokes') or 'ink' not in layers or 'x0' not in staff
            or len(staff.get('rows', ())) != 5):
        return
    end = min(edges)
    first = [n for n in row if n['cx'] < end]
    if (len(first) != 4 or any(n.get('tails') != {'up': 0} or n.get('hollow') or n.get('dot') for n in first)
            or not 12 * space < first[0]['cx'] - staff['x0'] < 24 * space
            or any(r['staff'] == first[0]['staff'] and r['x'] < end for r in rests)):
        return
    # The opening fills most of the first space above the bottom line.
    base = staff['rows'][4]
    a, b = round(staff['x0'] + 3 * space), round(first[0]['cx'] - 3 * space)
    top, bottom = round(base - 1.5 * space), round(base + 0.6 * space)
    if a < 0 or top < 0 or bottom > len(layers['ink']):
        return
    crop = layers['ink'][top:bottom, a:b]
    if not crop.size:
        return
    regions = cv2.connectedComponentsWithStats((crop == 0).astype(np.uint8))[2][1:]
    holes = [(a + u + w / 2, top + v + h / 2) for u, v, w, h, area in regions.tolist()
             if 0 < u < b - a - w and 0 < v < bottom - top - h and area > 0.55 * w * h
             and 1.4 * space < w < 2.2 * space and 0.35 * space < h < 0.85 * space
             and abs(top + v + h / 2 - base + 0.5 * space) < 0.17 * space]
    if len(holes) != 1:
        return
    x, y = holes[0]
    stems = [s for s in layers['strokes'] if 0.85 * space < s['x'] - x < 1.5 * space
             and 2.4 * space < y - s['y0'] < 3.45 * space and abs(s['y1'] - base) < 0.35 * space
             and s.get('width', space) < 0.45 * space]
    if len(stems) != 1 or not 5 * space < first[0]['cx'] - x < 11 * space:
        return
    note = _note(staff, first[0]['staff'], x, y, -3, stems[0]['x'], stems[0]['y0'], 0, hollow=True)
    if _short_bar(layers['bare'], staff, edges, note, first[0], 0.45) is not None:
        edges.sort()
        return note


def _paired_slur(bare, row, below, space):
    """Use a sustained bass note to check the rhythm of two notes under a slur."""
    for first, second, last in zip(row, row[1:], row[2:]):
        if (last.get('sign') is None or first.get('tails') != {'up': 1} or first.get('flag_ink')
                or second.get('tails') != {'up': 0} or last.get('tails') != {'up': 0}
                or any(n.get('hollow') or n.get('dot') or len(n.get('stems', ())) != 1
                       for n in (first, second, last))):
            continue
        x = first['cx']
        if not all(3 * space < b['cx'] - a['cx'] < 6 * space for a, b in ((first, second), (second, last))):
            continue
        bass = [n for n in below if x - space < n['cx'] < last['cx'] + space]
        if (len(bass) != 2 or not bass[0].get('hollow') or bass[0].get('dot')
                or bass[0].get('tails') != {'down': 0} or abs(bass[0]['cx'] - x) > 0.6 * space
                or abs(bass[1]['cx'] - last['cx']) > 0.6 * space):
            continue
        stem, end = first['stems'][0], second['stems'][0]
        if (not stem.get('beam_only') or any(m.get('witness') for m in stem.get('marks', ()))
                or not 0.7 * space < end['end'] - stem['end'] < 1.7 * space):
            continue
        # The arc runs above the second stem and does not form a beam between the two tips.
        y = stem['end']
        band = bare[max(0, round(y - 0.5 * space)):round(y + 0.6 * space),
                    round(stem['x'] + 0.25 * space):round(end['x'] - 0.55 * space)]
        if band.size and band.shape[1] > 2 * space and band.any(axis=0).all():
            first['tails']['up'] = 0
            stem.update(marks=[], beam_only=False)


def _descending_quarters(layers, staff, row):
    """Check for a short stem below a slur between two descending quarter notes."""
    space = staff['space']
    for before, left, right, after in zip(row, row[1:], row[2:], row[3:]):
        if (left.get('tails') != {'down': 0} or right.get('tails') != {'up': 0}
                or any(n.get('hollow') or n.get('dot') or n.get('sign') is not None for n in (left, right))
                or not 0.7 * space < right['cy'] - left['cy'] < 1.4 * space):
            continue
        gap = right['cx'] - left['cx']
        if (not 6 * space < gap < 9 * space
                or not all(0.4 * gap < width < 0.7 * gap for width in
                        (left['cx'] - before['cx'], after['cx'] - right['cx']))):
            continue
        y = (left['cy'] + right['cy']) / 2
        mid = (left['cx'] + right['cx']) / 2
        stems = [s for s in layers.get('strokes', ()) if abs(s['x'] - mid) < space
                 and abs(s['y1'] - y) < 0.55 * space and 1.4 * space < y - s['y0'] < 2.5 * space]
        if len(stems) != 1:
            continue
        stem, = stems
        x = stem['x']
        if x < space or y < 3.3 * space:
            continue

        def ink(top, bottom):
            area = layers['bare'][round(y + top * space):round(y + bottom * space),
                                  round(x - 0.7 * space):round(x - 0.32 * space)]
            return area.mean() if area.size else 0

        # The curve above the stem must leave a clear gap above the notehead.
        if (ink(-3.3, -2.1) > 0.16 and ink(-1, -0.4) < 0.15
                and ink(-0.23, 0.3) > 0.45 and ink(0.65, 1) < 0.1):
            place = round(2 * (staff['rows'][2] - y) / space)
            yield _note(staff, left['staff'], x - 0.4 * space, y, place, x, stem['y0'], 0)


def _beam_tips(row, space):
    """Find a beam tip that the detector also read as an eighth note with an upstem."""
    def linked(head, right):
        if head.get('tails') != {'down': 1} or len(head.get('stems', ())) != 1 or head.get('hollow'):
            return False
        return any(m.get('witness') and m.get('right') == right for m in head['stems'][0].get('marks', ()))

    for a, b, tip, last in zip(row, row[1:], row[2:], row[3:]):
        if (tip.get('tails') != {'up': 1} or len(tip.get('stems', ())) != 1
                or tip.get('hollow') or tip.get('dot') or tip.get('sign') is not None):
            continue
        up = tip['stems'][0]
        if (not up.get('orphan_symnet') or any(m.get('witness') for m in up.get('marks', ()))
                or not linked(last, False)):
            continue
        # The lower half note sounds through both eighth notes.
        held, first = (a, b) if a['cy'] > b['cy'] else (b, a)
        if (not held.get('hollow') or held.get('tails') != {'down': 0} or not linked(first, True)
                or b['cx'] - a['cx'] > 0.7 * space or held['cy'] - first['cy'] < 2 * space
                or abs(last['cy'] - first['cy']) > 1.5 * space):
            continue
        down = last['stems'][0]
        if (abs(up['x'] - down['x']) < 0.4 * space and abs(up['end'] - last['cy']) < 0.6 * space
                and abs(down['end'] - tip['cy']) < 0.6 * space):
            yield tip


def _opening_sixteenths(bare, row, space):
    """Check the beam count when four opening eighths would add an extra beat in common time."""
    if (len(row) != 6 or any(len(n['stems']) != 1 or n.get('dot') for n in row)
            or not any(n.get('sign') is not None for n in row[:4])
            or any(n.get('hollow') or n.get('tails') != {'up': 1} for n in row[:4])
            or sum(bool(n.get('hollow')) for n in row[4:]) != 1
            or any(any(n.get('tails', {}).values()) for n in row[4:])
            or any(b['cx'] - a['cx'] < 2 * space for a, b in zip(row, row[1:]))):
        return
    stems = [n['stems'][0] for n in row[:4]]
    if any(s.get('x') is None or s.get('end') is None for s in stems):
        return
    # The first stem can stop at the staff line in the binary image. Fit the slope to the remaining stems.
    _, second, third, last = stems
    dx = last['x'] - second['x']
    if dx < 4 * space or abs(last['end'] - second['end']) > .25 * dx:
        return
    slope = (last['end'] - second['end']) / dx
    if abs(third['end'] - second['end'] - slope * (third['x'] - second['x'])) > .25 * space:
        return
    for left, right in zip(stems, stems[1:]):
        start, end = round(left['x'] + .5 * space), round(right['x'] - .5 * space)
        if end - start < space or start < 0 or end > bare.shape[1]:
            return
        xs = np.arange(start, end)
        ys = second['end'] + slope * (xs - second['x'])
        offsets = np.arange(round(-.3 * space), round(.95 * space))
        rows = np.rint(ys + offsets[:, None]).astype(int)
        if rows.min() < 0 or rows.max() >= bare.shape[0]:
            return
        support = bare[rows, xs].mean(axis=1)
        bands = np.flatnonzero(np.diff(np.r_[False, support >= .75, False])).reshape(-1, 2)
        if len(bands) != 2:
            return
        (a, b), (c, d) = bands
        if (min(b - a, d - c) < .12 * space or c - b < .08 * space
                or not .3 * space <= c - a <= .75 * space or support[b:c].min() > .5):
            return
    for note in row[:4]:
        note['tails']['up'] = 2


def measured(layers, heads, bars, rests):
    """Check handwritten notes where the meter and the ink both support a repair."""
    if 'bare' not in layers:
        return
    staves = layers['staves']
    remove = set()
    for i, staff in enumerate(staves):
        space = staff['space']
        if not np.isfinite(space) or space < 10 or staff.get('number', 0):
            continue
        row = sorted((h for h in heads if h['staff'] == i), key=lambda n: n['cx'])
        if not any(n.get('sign') is not None for n in row):
            continue
        if any(s is not staff and s.get('system') == staff.get('system') for s in staves):
            lower = {j for j, other in enumerate(staves)
                     if other.get('system') == staff.get('system') and other.get('number') == 1}
            below = sorted((n for n in heads if n['staff'] in lower), key=lambda n: n['cx'])
            edges = sorted([*bars.get(i, ()), *(r['x'] for r in rests if r['staff'] == i)])
            boundaries = [-np.inf, *edges, np.inf]
            for a, b in zip(boundaries, boundaries[1:]):
                group = [n for n in row if a < n['cx'] < b]
                _paired_slur(layers['bare'], group, below, space)
                heads.extend(_descending_quarters(layers, staff, group))
            continue
        if pickup := _pickup_half(layers, staff, row, bars.get(i), rests):
            heads.append(pickup)
            row.insert(0, pickup)
        edges = sorted(bars.get(i, ()))
        for a, b in zip(edges, edges[1:]):
            group = [n for n in row if a < n['cx'] < b]
            if len(group) == 2 and not any(r['staff'] == i and a < r['x'] < b for r in rests):
                heads.extend(_quarter_pair(layers, staff, *group))
        boundaries = [-np.inf, *sorted(edges + [r['x'] for r in rests if r['staff'] == i]), np.inf]
        for a, b in zip(boundaries, boundaries[1:]):
            group = [n for n in row if a < n['cx'] < b]
            if not any(r['staff'] == i and r['x'] in (a, b) for r in rests):
                _opening_sixteenths(layers['bare'], group, space)
            remove.update(id(tip) for tip in _beam_tips(group, space))
            remove.update(id(tip) for tip in _dotted_entry(layers['bare'], staff, group))
    if remove:
        heads[:] = [h for h in heads if id(h) not in remove]
