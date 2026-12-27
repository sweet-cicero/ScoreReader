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


def _crossed_up_stem(bare, head, space):
    """Check the slash across a small flagged stem, even where a staff line cuts the stem."""
    width = head.get('x1', 0) - head.get('x0', 0)
    height = head.get('y1', 0) - head.get('y0', 0)
    if not (0.46 * space < width < 0.92 * space and 0.34 * space < height < 0.8 * space):
        return False
    x, y = head['cx'], head['cy']
    if x < width or y < 3 * width or x + 1.5 * width >= bare.shape[1] or y > bare.shape[0]:
        return False
    rows, cols = np.mgrid[round(y - 2.8 * width):round(y - 0.4 * width),
                          round(x - 0.3 * width):round(x + 1.5 * width)]
    ink = bare[rows, cols] > 0
    dx, dy = (cols - x) / width, (rows - y) / width

    def density(left, right, top, bottom, slope=0):
        level = dy + slope * dx
        patch = ink[(left <= dx) & (dx <= right) & (top <= level) & (level <= bottom)]
        return patch.mean() if patch.size else 0

    # The slash rises to the right on both sides of the stem. Check the gap below its left end.
    return (density(0.1, 0.30, -1.36, -0.92, 0.85) > 0.10
            and density(0.68, 1.08, -1.38, -0.90, 0.85) > 0.28
            and density(-0.05, 0.30, -1, -0.65) < 0.12
            and density(0.33, 0.65, -2.68, -2.17) > 0.24
            and density(1.03, 1.48, -1.55, -0.61) > 0.05)


def _two_pitch_strokes(bare, stem, space):
    """Check for two parallel strokes that cross the stem of a pitch cue."""
    x, y = round(stem['x']), round(stem['end'])
    dx = np.r_[round(-0.5 * space):round(-0.12 * space), round(0.12 * space):round(0.4 * space)]
    ys = np.arange(y, y + round(1.65 * space))[:, None] - np.rint(0.5 * dx).astype(int)
    if ys.min() < 0 or ys.max() >= bare.shape[0] or x + dx.min() < 0 or x + dx.max() >= bare.shape[1]:
        return False
    profile = bare[ys, x + dx].mean(axis=1)
    runs = np.flatnonzero(np.diff(np.r_[False, profile > 0.76, False])).reshape(-1, 2)
    if len(runs) != 2 or not all(0.16 * space <= b - a <= 0.43 * space for a, b in runs):
        return False
    return 0.36 * space <= runs[1].mean() - runs[0].mean() <= 0.65 * space


def _opening_pair(layers, heads, graces, remove):
    """Find repeated whole and eighth note cues inside parentheses before the first syllable."""
    if not layers.get('_handwritten_page'):
        return
    staves = layers['staves']
    if len({s['system'] for s in staves}) != len(staves):
        return
    bare = layers['bare']
    pairs = []
    for i, staff in enumerate(staves):
        space = staff['space']
        line = sorted((h for h in heads if h['staff'] == i and id(h) not in remove), key=lambda h: h['cx'])
        if len(line) < 3 or not np.isfinite(space) or space < 12:
            continue
        first, second, note = line[:3]
        x, y = first['cx'], first['cy']
        if (not first['hollow'] or second['hollow'] or not -6 <= round(first['place']) <= -4
                or round(first['place']) != round(second['place']) or second.get('tails') != {'up': 1}
                or any(n.get('dot') or n.get('sign') is not None or n.get('accidental') for n in (first, second))
                or not 1.55 * space < second['cx'] - x < 2.6 * space
                or not 5 * space < note['cx'] - second['cx'] < 12 * space
                or not 3 * space < x - staff['x0'] < 9 * space):
            continue
        # The left parenthesis can supply a short false down stem.
        if first['stems'] and (len(first['stems']) != 1 or first['stems'][0]['direction'] != 'down'
                               or first['stems'][0]['end'] - y > 2 * space):
            continue
        top, bottom = round(y - 0.2 * space), round(y + 0.63 * space)
        if top < 0 or bottom > bare.shape[0] or x < 2.5 * space or x + 5.25 * space >= bare.shape[1]:
            continue
        if all(bare[top:bottom, round(x + a * space):round(x + b * space)].any(axis=1).all()
               for a, b in ((-2.5, -1.03), (3, 5.25))):
            pairs.append((first, second))
    if len(pairs) < 2 or len({round(a['place']) for a, _ in pairs}) != 1:
        return
    for first, second in pairs:
        for head in (first, second):
            cue = dict(staff=head['staff'], cx=head['cx'], cy=head['cy'], place=round(head['place']), slash=False)
            if head is first:
                cue['whole_cue'] = True
            graces.append(cue)
            remove.add(id(head))


def _pitch_cues(layers, heads, graces, remove):
    """Keep a small slashed half note outside the beat count of a chant."""
    staves = layers['staves']
    for i, staff in enumerate(staves):
        space = staff['space']
        if space < 12 or 'system' not in staff or sum(s.get('system') == staff['system'] for s in staves) != 1:
            continue
        row = sorted((n for n in heads if n['staff'] == i and id(n) not in remove), key=lambda n: n['cx'])
        if len(row) < 2:
            continue
        opening = row[0]
        whole = (len(row) >= 3 and opening['hollow'] and not opening.get('stems')
                 and not opening.get('dot') and opening.get('sign') is None
                 and opening['place'] <= -4 and opening['x1'] - opening['x0'] < 1.55 * space
                 and 1.4 * space < row[1]['cx'] - opening['cx'] < 3 * space)
        if whole:
            row = row[1:]
        cue, main = row[:2]
        fragment = None
        # Two slashes across the stem can form a false hollow head.
        if (len(row) >= 3 and cue.get('tails') == {'up': 0} and len(cue['stems']) == 1
                and main['hollow'] and main.get('tails') == {'down': 1} and main.get('sign') is None
                and abs(main['cx'] - cue['stems'][0]['x']) < 0.45 * space
                and 0.4 * space < main['cy'] - cue['stems'][0]['end'] < 1.4 * space):
            fragment, main = main, row[2]
        if (not cue['hollow'] or cue.get('dot') or cue.get('tails') != {'up': 0} or len(cue['stems']) != 1
                or not 0.6 * space < cue['x1'] - cue['x0'] < space
                or not 2 * space < cue['cy'] - cue['stems'][0]['end'] < 3 * space
                or main['x1'] - main['x0'] < 1.1 * space or not main['stems']
                or not 1.5 * space < main['cx'] - cue['cx'] < 5 * space):
            continue
        if not _two_pitch_strokes(layers['bare'], cue['stems'][0], space):
            continue
        if whole:
            graces.append(dict(staff=i, cx=opening['cx'], cy=opening['cy'], place=round(opening['place']),
                               whole_cue=True, slash=False))
            remove.add(id(opening))
        if fragment is not None:
            remove.add(id(fragment))
        grace = dict(staff=i, cx=cue['cx'], cy=cue['cy'], place=round(cue['place']), pitch_cue=True)
        if cue.get('sign') is not None:
            grace['sign'] = cue['sign']
        graces.append(grace)
        remove.add(id(cue))


def _grace_in_beam(bare, staff, first, last):
    """Check for a small crossed stem between two beamed eighth notes."""
    space = staff['space']
    left, right = first['stems'][0], last['stems'][0]
    if (not 2.8 * space < right['x'] - left['x'] < 5 * space
            or not any(m.get('right') and m.get('beam') for m in left.get('marks', ()))
            or not any(not m.get('right') and m.get('beam') for m in right.get('marks', ()))):
        return
    a, b = round(left['x'] + 0.4 * space), round(right['x'] - 0.55 * space)
    top = round(max(left['end'], right['end']) + 0.78 * space)
    bottom = round(first['cy'] + space)
    if top < 0 or a < 0 or b > bare.shape[1] or bottom > bare.shape[0] or top >= bottom:
        return
    ink = bare[top:bottom, a:b]
    for u, v, w, h, _ in cv2.connectedComponentsWithStats(ink)[2][1:].tolist():
        if not (v > 0 and 0.12 * space < w < 1.55 * space and 1.55 * space < h < 2.32 * space):
            continue
        stem = ink[v:v + h, u:u + w]
        cols = np.flatnonzero(stem.mean(axis=0) > 0.8)
        if not 0 < len(cols) <= 0.25 * space:
            continue
        x = a + u + float(np.median(cols))
        y = top + v + h - 0.12 * space
        if not 1.1 * space < x - first['cx'] < 2.6 * space or abs(y - first['cy']) > 0.8 * space:
            continue

        def density(x0, x1, y0, y1):
            i, j = round(x + x0 * space), round(x + x1 * space)
            k, l = round(y + y0 * space), round(y + y1 * space)
            region = bare[max(0, k):l, max(0, i):j]
            return region.mean() if region.size else 0

        # Verify the small head, a clear gap, and the rising slash on both sides of the stem.
        if (density(-0.44, -0.12, -0.16, 0.17) > 0.6
                and density(-0.49, -0.13, -0.68, -0.31) < 0.1
                and density(-0.33, -0.11, -1.12, -0.72) > 0.08
                and density(0.46, 0.86, -1.5, -1.16) > 0.15
                and density(0.12, 0.31, -1.47, -1.16) > 0.18):
            return x - 0.27 * space, y


def _check_beam_dots(layers, heads, graces):
    for head in heads:
        if not head.get('dot') or head.get('dot_sure') or head.get('tails') != {'up': 1}:
            continue
        i = head['staff']
        staff = layers['staves'][i]
        space = staff['space']
        if not staff.get('_printed_photocopy') or space < 10 or len(head['stems']) != 1:
            continue
        following = min((n for n in heads if n['staff'] == i and n['cx'] > head['cx'] + 0.7 * space),
                        key=lambda n: n['cx'], default=None)
        if not following or following.get('tails') != {'up': 1} or len(following['stems']) != 1:
            continue
        center = _grace_in_beam(layers['bare'], staff, head, following)
        if center:
            head['dot'] = head['dot_near'] = False
            x, y = center
            if not any(g['staff'] == i and abs(g['cx'] - x) < 0.5 * space for g in graces):
                place = round(2 * (staff['rows'][2] - y) / space)
                graces.append(dict(staff=i, cx=x, cy=y, place=place, slash=True))


def _small_eighths(layers, heads, graces, remove):
    """Keep a slashed note and its accidental outside the duration of the measure."""
    for head in heads:
        if (id(head) in remove or head['hollow'] or head.get('tails') != {'up': 1}
                or head.get('dot') or len(head.get('stems', ())) != 1):
            continue
        index, x, y = head['staff'], head['cx'], head['cy']
        staff = layers['staves'][index]
        space = staff['space']
        if not staff.get('_printed_photocopy') or space < 10 or not np.isfinite(space):
            continue
        if not _crossed_up_stem(layers['bare'], head, space):
            continue
        near = [h for h in heads if h is not head and h['staff'] == index and abs(h['cx'] - x) < 3.6 * space]
        if any(abs(h['cx'] - x) <= 1.1 * space for h in near):
            continue
        after = min((h for h in near if h['cx'] > x), key=lambda h: h['cx'], default=None)
        if after is None or after.get('x1', 0) - after.get('x0', 0) < 1.15 * (head['x1'] - head['x0']):
            continue
        grace = next((g for g in graces if g['staff'] == index and abs(g['cx'] - x) < 0.45 * space
                      and abs(g['cy'] - y) < 0.4 * space), None)
        if grace is None:
            grace = dict(staff=index, cx=x, cy=y, place=round(head['place']))
            graces.append(grace)
        grace['slash'] = True
        if head.get('sign') is not None:
            grace['sign'] = head['sign']
        remove.add(id(head))


def _rest_tip(grace: dict, heads: list[dict], bars: dict, rests: list[dict], space: float) -> bool:
    """Check for a quarter rest at the end of a bar before a small note can cross that barline."""
    if grace.get('pitch_cue') or grace.get('whole_cue') or grace.get('sign') is not None:
        return False
    index, x = grace['staff'], grace['cx']
    edge = min((b for b in bars.get(index, ()) if b > x), default=np.inf)
    if not 0.8 * space < edge - x < 5.5 * space:
        return False
    if any(h['staff'] == index and x < h['cx'] < edge for h in heads):
        return False
    # Two voices can put a second rest directly below the first.
    return any(rest['staff'] == index and rest.get('kind') == 'quarter' and rest.get('prob', 0) >= 0.98
               and abs(rest['x'] - x) < 0.22 * space and 'top' in rest and 'bottom' in rest
               and rest['top'] <= grace['cy'] <= rest['bottom'] + 2.6 * space for rest in rests)


def recover(layers: dict, heads: list[dict], graces: list[dict], *,
            bars: dict | None = None, rests: list[dict] | None = None) -> None:
    """Move the small head to the grace notes before the reader calculates the rhythm."""
    if bars and rests and graces:
        graces[:] = [g for g in graces if not _rest_tip(g, heads, bars, rests, layers['staves'][g['staff']]['space'])]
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
    _opening_pair(layers, heads, graces, remove)
    _pitch_cues(layers, heads, graces, remove)
    _check_beam_dots(layers, heads, graces)
    _small_eighths(layers, heads, graces, remove)
    if remove:
        heads[:] = [h for h in heads if id(h) not in remove]
