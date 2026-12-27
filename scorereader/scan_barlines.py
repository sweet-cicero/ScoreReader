"""Find faint, tilted, and double barlines on scanned staves."""
from __future__ import annotations

from itertools import accumulate, pairwise

import cv2
import numpy as np


def add_ticks(layers: dict, heads: list[dict], bars: dict[int, list[float]]) -> None:
    """Find paired ticks and barlines that join the top and middle staff lines."""
    staves, bare = layers['staves'], layers.get('bare')
    if bare is None or len(staves) < 2:
        return
    groups = {}
    for i, staff in enumerate(staves):
        staff['tick_barlines'] = []
        staff['short_barlines'] = []
        top, space = staff['rows'][0], staff['space']
        y0, y1 = round(top - space), round(top + 2.5 * space)
        if space < 8 or y0 < 0 or y1 > len(bare):
            continue
        # Staff removal leaves the stroke that crosses the top line.
        _, _, boxes, _ = cv2.connectedComponentsWithStats(bare[y0:y1].astype(np.uint8))
        for a, b, w, h, area in boxes[1:]:
            if w > 0.25 * space or area < 0.7 * w * h:
                continue
            start = y0 + b - top
            if 0.8 * space <= h <= 1.2 * space and abs(start + (h - 1) / 2) < 0.13 * space:
                if w > 0.2 * space:
                    continue
                style = 'tick_barlines'
            # Staff removal can erase the ends of a thick stroke at both staff lines.
            elif (-0.12 * space < start < 0.24 * space
                  and 1.76 * space < start + h - 1 < 2.12 * space):
                if area < 0.85 * w * h or w > 0.2 * space:
                    # Check the core of a short stroke before removing rough edges.
                    fill = bare[y0 + b:y0 + b + h, a:a + w].astype(bool).sum(axis=0)
                    solid = fill == h
                    if w >= 3 and solid.sum() == w - 1 and not (solid[0] and solid[-1]):
                        a += int(not solid[0])
                        w -= 1
                    elif (w >= 5 and not solid[0] and not solid[-1] and solid[1:-1].any()
                          and fill[1:-1].min() >= 0.85 * h):
                        a += 1
                        w -= 2
                    else:
                        continue
                    if w > 0.2 * space:
                        continue
                style = 'short_barlines'
            else:
                continue
            x = float(a + (w - 1) / 2)
            if not staff['x0'] + 3 * space < x <= staff['x1'] + 0.2 * space:
                continue
            if any(n['staff'] == i and n['x0'] - 0.2 * space < x < n['x1'] + 0.2 * space for n in heads):
                continue
            groups.setdefault((staff['system'], style), []).append((i, x))
    for (_, style), group in groups.items():
        for i, x in group:
            space = staves[i]['space']
            tolerance = 0.22 if style == 'short_barlines' else 0.2
            if (any(j != i and abs(x - other) <= tolerance * space for j, other in group)
                    and all(abs(x - edge) >= 0.9 * space for edge in bars[i])):
                bars[i].append(x)
                staves[i][style].append(x)


def _light(grey: np.ndarray, staff: dict, upper: bool) -> list[tuple[float, float, bool]]:
    """Find strokes that the ink mask can lose on a faded page."""
    rows, space = staff['rows'], staff['space']
    left = max(round(staff['x0'] + 4 * space), 0)
    right = min(round(staff['x1'] - 1.5 * space), grey.shape[1])
    if right - left < space or rows[0] < 0 or rows[-1] >= len(grey):
        return []
    # The staff lines can hide breaks in a stroke. Sample only the four spaces.
    ys = np.concatenate([np.arange(round(y + 0.24 * space), round(y + 0.76 * space)) for y in rows[:-1]])
    if len(ys) < 8:
        return []
    data = grey[ys, left:right]
    dark = cv2.erode(data, np.ones((1, max(3, round(0.15 * space) | 1)), np.uint8))
    full = (dark < 231).mean(axis=0) >= 0.93
    edges = np.flatnonzero(np.diff(np.r_[0, full, 0]))
    runs = []
    for lo, hi in zip(edges[::2], edges[1::2]):
        # Two parallel strokes make one boundary.
        double = bool(runs and lo - runs[-1][1] < 0.5 * space and hi - runs[-1][0] < 0.96 * space)
        if double:
            lo = runs.pop()[0]
        runs.append((lo, hi, double))
    found = []
    pad = max(1, round(0.55 * space))
    for lo, hi, double in runs:
        if lo < pad or hi + pad >= data.shape[1] or hi - lo > 0.96 * space:
            continue
        level = float(dark[:, lo:hi].mean(axis=0).min())
        if level < 85:
            continue
        # A notehead beside a stem darkens at least one side.
        sides = (data[:, lo-pad:lo], data[:, hi:hi+pad])
        if any(side.mean() < 243 or (side < 232).mean() > 0.1 for side in sides):
            continue
        mid = round((lo + hi - 1) / 2) + left
        # A page crease continues beyond the outer staff line.
        y = rows[0] - space if upper else rows[-1] + space
        band = grey[max(0, round(y - 0.5 * space)):max(0, round(y + 0.5 * space)), mid-pad:mid+pad+1]
        if band.size and (band.min(axis=1) < 231).mean() > 0.55:
            continue
        found.append((float(mid), level, double))
    return found


def _doubles(ink: np.ndarray, staff: dict, upper: bool) -> tuple[list[float], list[float]]:
    """Check short strokes near the gap between staves and full barlines across all four spaces."""
    rows, space = staff['rows'], staff['space']
    left = max(round(staff['x0'] + 4 * space), 0)
    right = min(round(staff['x1'] - 1.5 * space), ink.shape[1])
    if right - left < space or rows[0] < 0 or rows[-1] >= len(ink):
        return [], []
    profile = []
    for y in rows[:-1]:
        band = ink[round(y + 0.23 * space):round(y + 0.77 * space), left:right]
        if not band.size:
            return [], []
        profile.append(band.mean(axis=0))
    if upper:
        profile.reverse()
    near = np.mean(profile[:2], axis=0)
    short = _pairs(near >= 0.56, near, space, left, profile[-1])
    full = _pairs(np.min(profile, axis=0) >= 0.75, np.mean(profile, axis=0), space, left)
    return short, full


def _pairs(mask, ink, space, left, far=None):
    # A blurred pair of short strokes can be thicker than two full barlines.
    low, high, gap, margin, limit = (0.05, 0.27, 0.28, 0.3, 0.22) if far is None else (0.1, 0.5, 0.36, 0.48, 0.12)
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    peaks = [((a + b - 1) / 2, a, b) for a, b in zip(edges[::2], edges[1::2])
             if low * space <= b - a <= high * space]
    pad = max(1, round(margin * space))
    found = []
    for (x, a, _), (y, _, b) in zip(peaks, peaks[1:]):
        if a < pad or b + pad > len(ink) or not gap * space < y - x < 0.88 * space:
            continue
        if max(ink[a-pad:a].mean(), ink[b:b+pad].mean()) > limit:
            continue
        if far is not None and far[a:b].mean() > 0.08:
            continue
        found.append(float(left + (x + y) / 2))
    return found


def _smaller_staff(ink, staff, x):
    """Check all five lines on each side of a change to a smaller staff."""
    space, rows = staff['space'], staff['rows']
    top, bottom = round(rows[0] - space / 2), round(rows[4] + space / 2)
    centers = []
    for side in (-1, 1):
        a, b = sorted(round(x + side * space * f) for f in (0.56, 0.96))
        profile = ink[top:bottom, a:b].mean(axis=1) > 0.55
        runs = np.flatnonzero(np.diff(np.r_[False, profile, False])).reshape(-1, 2)
        if len(runs) != 5 or np.max(runs[:, 1] - runs[:, 0]) > 0.42 * space:
            return False
        centers.append(runs.mean(axis=1))
    left, right = centers
    return (np.all(np.abs(np.diff(left) - space) < 0.18 * space)
            and np.all(np.abs(np.diff(right) - space) < 0.29 * space)
            and right[0] - left[0] > 0.15 * space and left[4] - right[4] > 0.12 * space
            and abs(left[2] - right[2]) < 0.15 * space)


def _thick_strokes(ink: np.ndarray, staff: dict, paired: bool, *, isolated: bool = False,
                   resized: list | None = None) -> list[tuple[float, int]]:
    """Check all four spaces when a thick barline tilts or touches a meter digit."""
    rows, space = staff['rows'], staff['space']
    top, bottom = round(rows[0]), round(rows[4])
    left, right = round(staff['x0'] + 4 * space), round(staff['x1'] - 2 * space)
    if space < 5 or left >= right or top < space or bottom + space >= len(ink):
        return []
    # Parallel strokes give evidence for a narrow line that extends past the staff.
    min_width, max_width = (0.12, 0.45) if paired else (0.2, 0.9)
    end = round((0.4 if paired else 0.3) * space)
    near, far = round(0.3 * space), round(0.7 * space)
    gap, pad = round(0.25 * space), round(0.52 * space)
    if isolated:
        # Thick staff lines can leave fragments at the edges of a barline.
        # Check for noteheads farther from each edge and past both ends.
        max_width = 0.45
        gap, pad = round(0.45 * space), round(0.75 * space)
    full = ink[top:bottom + 1, left:right].mean(axis=0) >= 0.9
    found = []
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, full, False])).reshape(-1, 2):
        if not min_width * space <= hi - lo <= max_width * space:
            continue
        a, b = left + lo, left + hi
        # A notehead can sit on an outer line. Reject any stroke that continues past the staff.
        if ink[top-far:top-end, a:b].mean() > 0.05 or ink[bottom+end:bottom+far, a:b].mean() > 0.05:
            continue
        if any(ink[round(y)+near:round(y)+far, x0:x1].mean() > 0.08
               for y in rows[:4] for x0, x1 in ((a-pad, a-gap), (b+gap, b+pad))):
            # At a change of scale the new staff lines can cross the old spaces.
            center = float(a + b - 1) / 2
            if resized is not None and b - a >= 0.2 * space and _smaller_staff(ink, staff, center):
                resized.append(center)
            continue
        if isolated and any(ink[y0:y1, a-pad:b+pad].mean() > 0.05
                            for y0, y1 in ((top-far, top-near), (bottom+near, bottom+far))):
            continue
        found.append((float(a + b - 1) / 2, b - a))
    return found


def _thick_bars(ink: np.ndarray, staff: dict) -> list[tuple[float, float]]:
    space = staff['space']
    found = _thick_strokes(ink, staff, paired=False)
    # A narrow single barline and a wide final stroke can enclose one held note.
    return [(a, b) for (a, u), (b, v) in zip(found, found[1:])
            if u <= 0.45 * space and v > 0.7 * space and 3 * space < b - a < 10 * space]


def _following_clef(ink, staff, x):
    """Check for a tall treble clef after a handwritten double barline."""
    space = staff['space']
    top, bottom = staff['rows'][::4]
    if top < 1.5 * space or bottom + 1.5 * space >= len(ink):
        return False
    left, right = round(x + .8 * space), round(x + 4.2 * space)
    above = ink[round(top - 1.3 * space):round(top - .4 * space), left:right]
    below = ink[round(bottom + .4 * space):round(bottom + 1.3 * space), left:right]
    if not above.size or not below.size or not above.any(axis=1).all() or not below.any(axis=1).all():
        return False
    # The top loop is to the right of the lower hook. A stem has no such offset.
    u, v = np.nonzero(above)[1], np.nonzero(below)[1]
    return (.3 * space < u.mean() - v.mean() < 1.4 * space
            and np.ptp(u) > .4 * space and np.ptp(v) > .7 * space)


def _section_bars(ink, staff, notes, edges):
    """Find a double barline after an open note and before the next section."""
    space = staff['space']
    rows = staff['rows']
    left = round(staff['x0'] + 8 * space)
    right = round(staff['x1'] - 5 * space)
    top, bottom = round(rows[0]), round(rows[4])
    if right <= left or top < space or bottom + space >= len(ink):
        return []
    coverage = ink[top:bottom + 1, left:right].mean(axis=0)
    near, far = round(0.33 * space), round(0.79 * space)

    def pairs(clef):
        # A sloping stroke can cover different columns at the top and bottom.
        full = coverage >= (0.68 if clef else 0.9)
        peaks = []
        for lo, hi in np.flatnonzero(np.diff(np.r_[False, full, False])).reshape(-1, 2):
            if not 0.14 * space <= hi - lo <= (0.45 if clef else 0.34) * space:
                continue
            a, b = lo + left, hi + left
            if clef:
                # A photocopy can have white streaks. Require ink in all four staff spaces.
                if any(ink[round(y + .2 * space):round(y + .8 * space), a:b].any(axis=1).mean() < .25
                       for y in rows[:4]):
                    continue
            if max(ink[top-far:top-near, a:b].mean(), ink[bottom+near:bottom+far, a:b].mean()) < 0.05:
                peaks.append(((a + b - 1) / 2, b - a))
        for (a, w), (b, v) in zip(peaks, peaks[1:]):
            if 0.4 * space < b - a < 0.85 * space and abs(w - v) <= 0.12 * space:
                if not clef or _following_clef(ink, staff, (a + b) / 2):
                    yield a, b, clef

    doubles = []
    clear = _thick_strokes(ink, staff, paired=True)
    # Without a clef, require other barlines with matching strokes on this staff.
    known = len(clear) >= 3 and any(abs(x - e) < 0.5 * space for e in edges for x, _ in clear)
    for a, b, clef in [*(pairs(False) if known else ()), *pairs(True)]:
        x = (a + b) / 2
        if any(abs(x - earlier) < .9 * space for earlier in doubles):
            continue
        if any(min(abs(s['x'] - a), abs(s['x'] - b)) < 0.3 * space for h in notes for s in h['stems']):
            continue
        if not any(1.6 * space < x - h['cx'] < 5 * space and h['hollow']
                   and (clef or not h['stems']) for h in notes):
            continue
        if any(abs(h['cx'] - x) < 1.5 * space for h in notes):
            continue
        if not any(5 * space < h['cx'] - x < 14 * space for h in notes):
            continue
        doubles.append(float(x))
    if not doubles:
        return []
    known = staff.setdefault('double_barlines', [])
    known.extend(x for x in doubles if all(abs(x - e) > 0.9 * space for e in known))
    return doubles + [x for x, w in clear if x < max(doubles) and w >= 0.14 * space
                      and all(abs(h['cx'] - x) >= space for h in notes)
                      and all(abs(s['x'] - x) >= 0.4 * space for h in notes for s in h['stems'])]


def _last_double(ink, staff, notes):
    """Find two tilted strokes after the last note when the ruled staff continues past the music."""
    space = staff['space']
    if not notes or staff.get('end_bar', True):
        return None
    last = max(h['cx'] for h in notes)
    if staff['x1'] - last < 8 * space:
        return None
    left = round(last + 1.3 * space)
    right = round(min(staff['x1'] - 3 * space, last + 7 * space))
    centers = []
    for y in staff['rows'][:-1]:
        strip = ink[round(y + 0.25 * space):round(y + 0.75 * space), left:right]
        if not strip.size:
            return None
        profile = strip.mean(axis=0)
        peaks = _pairs(profile > 0.72, profile, space, left)
        if len(peaks) != 1:
            return None
        centers.extend(peaks)
    if len(centers) == 4 and max(centers) - min(centers) < 0.35 * space:
        return sum(centers) / 4
    return None


def _last_measure(ink, staff, notes, edges):
    """Check for a broad barline before an ending on a partly empty staff."""
    space = staff['space']
    end = _last_double(ink, staff, notes)
    if end is None:
        return
    for x, w in _thick_strokes(ink, staff, paired=False):
        if (0.22 * space <= w <= 0.48 * space and 7 * space < end - x < 20 * space
                and edges and x > max(edges) + 4 * space
                and all(abs(x - h['cx']) > 1.3 * space for h in notes)
                and any(1.3 * space < x - h['cx'] < 5 * space for h in notes)
                and sum(x < h['cx'] < end for h in notes) >= 2
                and all(abs(x - s['x']) > 0.4 * space for h in notes for s in h['stems'])):
            edges.extend((x, end))
            edges.sort()
            staff.setdefault('double_barlines', []).append(end)
            return


def restore_single_bars(layers: dict, heads: list[dict], bars: dict[int, list[float]]) -> None:
    """Check repeated barlines after the reader identifies noteheads and stems."""
    staves = layers['staves']
    for i, staff in enumerate(staves):
        space = staff['space']
        if sum(s['system'] == staff['system'] for s in staves) != 1:
            continue
        if layers.get('_handwritten_page') and staff.get('thick', 0) >= 0.15 * space:
            notes = [h for h in heads if h['staff'] == i]
            _last_measure(layers['ink'], staff, notes, bars[i])
            for x in _section_bars(layers['ink'], staff, notes, bars[i]):
                if all(abs(x - edge) > 0.9 * space for edge in bars[i]):
                    bars[i].append(x)
            bars[i].sort()
        if staff.get('thick', 0) < 0.22 * space:
            continue
        clear = [(x, w) for x, w in _thick_strokes(layers['ink'], staff, paired=False) if w <= 0.45 * space]
        if len(clear) < 2:
            continue
        # A barline with a stain can match the other strokes in this staff.
        extra = _thick_strokes(layers['ink'], staff, paired=False, isolated=True)
        strokes = sorted(set(clear + extra))
        notes = [h for h in heads if h['staff'] == i]
        for x, width in strokes:
            if (any(abs(x - edge) < 0.9 * space for edge in bars[i])
                    or any(abs(x - h['cx']) < space for h in notes)
                    or any(abs(x - s['x']) < 0.4 * space for h in notes for s in h['stems'])):
                continue
            if sum(abs(x - y) >= 4 * space and abs(width - w) <= 0.12 * space for y, w in strokes) >= 2:
                bars[i].append(x)
        bars[i].sort()


def _repeat_strokes(grey, staff, notes, *, faded=False):
    """Find a barline that crosses all four spaces before a closing repeat."""
    rows = staff['rows']
    space = (rows[4] - rows[0]) / 4
    left = max(0, round(staff['x0'] + 4 * space))
    right = min(grey.shape[1], round(staff['x1'] - 2 * space))
    if space < 8 or right - left < 4 * space or rows[0] < 0 or rows[4] >= len(grey):
        return
    gaps = [grey[round(y + 0.24 * space):round(y + 0.76 * space), left:right] for y in rows[:4]]
    if not all(g.size for g in gaps):
        return
    # A tilted stroke can move a few pixels between the first and last lines.
    kernel = np.ones((1, max(3, round(0.15 * space) | 1)), np.uint8)
    ink = [cv2.erode(g, kernel) < 215 for g in gaps]
    coverage = np.vstack(ink).mean(axis=0)
    filled = np.array([g.mean(axis=0) for g in ink])
    if faded:
        crossing = (coverage > 0.77) & (filled.min(axis=0) > 0.34) & ((filled > 0.72).sum(axis=0) >= 3)
    else:
        crossing = (coverage > 0.85) & (filled.min(axis=0) > 0.62)
    ends = np.flatnonzero(np.diff(np.r_[False, crossing, False]))
    dark = np.vstack(gaps) < 175
    pad = round(0.32 * space)
    for a, b in zip(ends[::2], ends[1::2]):
        x = left + (a + b - 1) / 2
        if (b - a >= 0.65 * space or a < space or b + space > right - left
                or dark[:, a:b].mean(axis=0).max() < 0.29
                or max(dark[:, a-pad:a].mean(), dark[:, b:b+pad].mean()) >= 0.3
                or any(abs(h['cx'] - x) <= 0.75 * space for h in notes)):
            continue
        yield x


def _crossed_out(grey, staff, left):
    """Find at least three separate diagonal strokes across the last measure."""
    rows, space = staff['rows'], staff['space']
    top, bottom = round(rows[0]), round(rows[4]) + 1
    a, b = round(left + 0.6 * space), round(staff['x1'] - 0.5 * space)
    if top < 0 or bottom > len(grey) or b <= a or a < 0 or b > grey.shape[1]:
        return False
    mask = (grey[top:bottom, a:b] < 170).astype(np.uint8)
    for y in rows:
        mask[max(0, round(y - top - 0.15 * space)):round(y - top + 0.15 * space) + 1] = 0
    mask = cv2.dilate(mask, np.ones((1, 3), np.uint8))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, round(0.9 * space),
                            minLineLength=2 * space, maxLineGap=round(0.72 * space))
    if lines is None:
        return False
    centers = []
    for x, y, u, v in lines.reshape(-1, 4):
        if abs(v - y) < 1.65 * space or not -1.4 < (u - x) / (v - y) < -0.4:
            continue
        center = x + (u - x) * (2 * space - y) / (v - y)
        if all(abs(center - x) > 0.77 * space for x in centers):
            centers.append(center)
    return len(centers) >= 3


def align_before_repeat(grey, staves, heads, bars):
    """Check the last measure on each staff before a shared repeat in a later system."""
    systems = {}
    for i, staff in enumerate(staves):
        systems.setdefault(staff['system'], []).append(i)
    repeat = False
    for pair in reversed(list(systems.values())):
        if len(pair) != 2:
            continue
        if all(staves[i].get('repeat_edges') for i in pair):
            repeat = True
            continue
        if not repeat or any(staves[i].get('repeat_edges') for i in pair):
            continue
        space = staves[pair[0]]['space']
        if space < 8:
            continue
        edges = [[x for x in bars.get(i, ()) if staves[i]['x0'] + 3 * space < x < staves[i]['x1'] - 2 * space]
                 for i in pair]
        if not all(edges):
            continue
        j, k = sorted(range(2), key=lambda t: len(edges[t]))
        if any(abs(x - y) > space for x, y in zip(edges[j], edges[k])):
            continue
        if len(edges[j]) + 1 == len(edges[k]):
            # One stroke can fade in a single space. Require notes on both sides and a matching bar.
            index, x = pair[j], edges[k][-1]
            row = [h for h in heads if h['staff'] == index]
            if (x - edges[j][-1] < 3 * space or not any(h['cx'] > x + space for h in row)
                    or not any(edges[j][-1] < h['cx'] < x - space for h in row)):
                continue
            matches = [b for b in _repeat_strokes(grey, staves[index], row, faded=True) if abs(b - x) < 0.75 * space]
            if len(matches) == 1:
                bars[index].append(matches[0])
                bars[index].sort()
        elif len(edges[j]) == len(edges[k]):
            # Overlapping pencil strokes can look like a single hollow notehead.
            notes = [[h for h in heads if h['staff'] == i and h['cx'] > e[-1]] for i, e in zip(pair, edges)]
            if sorted(map(len, notes)) != [0, 1]:
                continue
            head = (notes[0] or notes[1])[0]
            if (head.get('hollow') and head.get('sign') is None
                    and all(5 * space < staves[i]['x1'] - e[-1] < 20 * space
                            and _crossed_out(grey, staves[i], e[-1]) for i, e in zip(pair, edges))):
                heads.remove(head)


def align_repeat_bars(grey, staves, indices, heads, bars):
    """Keep a shared repeat in the same measure on both staves."""
    upper, lower = indices
    space = (staves[upper]['rows'][4] - staves[upper]['rows'][0]) / 4
    top, bottom = [list(_repeat_strokes(grey, staves[i], [h for h in heads if h['staff'] == i]))
                   for i in indices]
    for x in top:
        for y in bottom:
            if abs(x - y) > 0.75 * space:
                continue
            for i, stroke in ((upper, x), (lower, y)):
                edges = bars.setdefault(i, [])
                # The two digits of a time signature can form a stroke next to a barline.
                if all(abs(b - stroke) > 3 * space for b in edges):
                    edges.append(stroke)
                    edges.sort()
                    # A barline can look like an upstem on the rim of the preceding beamed note.
                    for h in list(heads):
                        if (h['staff'] != i or not 0.35 * space < stroke - h['cx'] < 1.1 * space
                                or h.get('hollow') or len(h.get('stems', ())) != 1):
                            continue
                        stem = h['stems'][0]
                        if stem['direction'] != 'up' or abs(stem['x'] - stroke) > 0.24 * space:
                            continue
                        if any(p['staff'] == i and 0 < h['cx'] - p['cx'] < space
                               and abs(h['cy'] - p['cy']) < 0.25 * space and p.get('tails', {}).get('down')
                               for p in heads):
                            heads.remove(h)


def _broken_strokes(ink, staff):
    """Follow a thin pen stroke through four spaces on a heavy staff."""
    space, rows = staff['space'], staff['rows']
    left = max(round(2 * space), round(staff['x0'] + 4 * space))
    right = min(ink.shape[1] - round(space), round(staff['x1'] - 1.5 * space))
    if right <= left or rows[0] < space or rows[-1] + space >= len(ink):
        return []
    strips = [ink[round(y + .27 * space):round(y + .73 * space), left:right] for y in rows[:4]]
    if not all(strip.size for strip in strips):
        return []
    centers = []
    for strip in strips:
        profile = strip.mean(axis=0) >= .46
        ends = np.flatnonzero(np.diff(np.r_[0, profile, 0]))
        candidates = [(a + b - 1) / 2 for a, b in zip(ends[::2], ends[1::2])
                      if .07 * space <= b - a <= .32 * space]
        if not candidates:
            return []
        centers.append(np.asarray(candidates))
    found = []
    pad, radius = round(.65 * space), round(.21 * space)
    for x in centers[0]:
        path = [round(cs[np.argmin(abs(cs - x))]) for cs in centers]
        if (max(path) - min(path) > .4 * space or max(abs(np.diff(path, 2))) > .16 * space
                or min(path) < pad or max(path) + pad >= right - left):
            continue
        for u, strip in zip(path, strips):
            line = strip[:, u-radius:u+radius+1]
            if (line.any(axis=1).mean() < .72 or strip[:, u-pad:u-radius].mean() > .05
                    or strip[:, u+radius+1:u+pad+1].mean() > .05):
                break
        else:
            # A stem can extend past the outer staff lines.
            if any(ink[round(y - .22 * space):round(y + .22 * space), left+u-radius:left+u+radius+1].mean() > .07
                   for u, y in ((path[0], rows[0] - .6 * space), (path[-1], rows[-1] + .6 * space))):
                continue
            found.append(left + sum(path) / 4)
    return found


def _broken_pairs(ink, upper, lower, top, bottom):
    """Require three matching pairs. Use a clear pair to measure the offset between the staves."""
    space = (upper['space'] + lower['space']) / 2
    if space < 12 or min(upper.get('thick', 0), lower.get('thick', 0)) < .2 * space:
        return []
    offsets = [b - a for a in top for b in bottom if .1 * space <= abs(b - a) < .8 * space
               and upper['x0'] + 4 * space < a < upper['x1'] - 1.5 * space]
    if not offsets or np.ptp(offsets) > .34 * space:
        return []
    shift = np.median(offsets)
    upper_strokes, lower_strokes = (_broken_strokes(ink, staff) for staff in (upper, lower))
    pairs = [(x, y) for x in upper_strokes for y in lower_strokes if abs(x + shift - y) < .2 * space]
    if len(pairs) < 3 or not any(abs(x - t) < .4 * space and abs(y - b) < .4 * space
                                 for x, y in pairs for t in top for b in bottom):
        return []
    if any(b[0] - a[0] < 4 * space for a, b in pairwise(pairs)):
        return []
    return pairs


def _strip_gaps(ink, staff, known, other):
    """Recover barlines when a horizontal strip of lost ink crosses one staff."""
    rows, space = staff['rows'], staff['space']
    left, right = staff['x0'] + 6 * space, staff['x1'] - 1.5 * space
    if len(other) < 3 or space < 10 or any(left - space < x < right + space for x in known):
        return []
    targets = sorted(x for x in other if left < x < right)
    if len(targets) < 3 or any(b - a < 4 * space for a, b in pairwise(targets)):
        return []
    top, bottom = round(rows[0]), round(rows[-1])
    radius = round(0.45 * space)
    if top < radius or bottom + radius >= len(ink):
        return []
    bars, gaps = [], []
    for x in targets:
        a = round(x) - radius
        band = ink[top:bottom + 1, a:a + 2 * radius + 1]
        columns = np.flatnonzero(band.mean(axis=0) >= 0.73)
        if not 0.06 * space <= len(columns) <= 0.3 * space or columns[-1] - columns[0] + 1 != len(columns):
            return []
        mid = a + (columns[0] + columns[-1]) / 2
        center, half = round(mid), round(0.2 * space)
        narrow = slice(center - half, center + half + 1)
        if (ink[top - radius, narrow].any() or ink[bottom + radius, narrow].any()
                or center < radius or center + radius >= ink.shape[1]):
            return []
        # A notehead on either side identifies a stem.
        for y in rows[:-1]:
            strip = ink[round(y + 0.22 * space):round(y + 0.78 * space)]
            if (strip[:, center - radius:center - half].mean() > 0.05
                    or strip[:, center + half + 1:center + radius + 1].mean() > 0.05):
                return []
        missing = ~ink[top:bottom + 1, narrow].any(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[0, missing, 0]))
        if len(edges) != 2 or not 0.4 * space <= edges[1] - edges[0] <= space:
            return []
        bars.append(float(mid))
        gaps.append(edges)
    # All strokes must have a common break inside the staff.
    if (min(a for a, _ in gaps) < 0.5 * space or max(b for _, b in gaps) > 3.5 * space
            or min(b for _, b in gaps) - max(a for a, _ in gaps) < 0.3 * space):
        return []
    return bars


def add_paired_bars(layers: dict, bars: dict[int, list[float]]) -> None:
    """Check adjacent bars on a single staff or matching strokes on adjacent staves."""
    staves = layers['staves']
    for i, staff in enumerate(staves):
        staff['double_barlines'] = []
        if (staff.get('thick', 0) >= 0.22 * staff['space']
                and sum(s['system'] == staff['system'] for s in staves) == 1):
            for single, double in _thick_bars(layers['ink'], staff):
                for x in (single, double):
                    if all(abs(x - edge) >= 0.9 * staff['space'] for edge in bars[i]):
                        bars[i].append(x)
                staff['double_barlines'].append(double)
    for i, (upper, lower) in enumerate(zip(staves, staves[1:])):
        if upper['system'] != lower['system']:
            continue
        space = (upper['space'] + lower['space']) / 2
        for j, k in ((i, i + 1), (i + 1, i)):
            bars[j].extend(_strip_gaps(layers['ink'], staves[j], bars[j], bars[k]))
        matches = []
        if 'grey' in layers:
            a = _light(layers['grey'], upper, True)
            b = _light(layers['grey'], lower, False)
            matches = [(x, y, da and db) for x, u, da in a for y, v, db in b
                       if abs(x - y) < 0.55 * space and max(u, v) > 135]
        if min(upper.get('thick', 0), lower.get('thick', 0)) >= 0.19 * space:
            matches.extend((x, y, False) for x, y in _broken_pairs(layers['ink'], upper, lower, bars[i], bars[i + 1]))
            small_top, small_bottom = [], []
            top_strokes = _thick_strokes(layers['ink'], upper, paired=True, resized=small_top)
            bottom_strokes = _thick_strokes(layers['ink'], lower, paired=True, resized=small_bottom)
            if small_top or small_bottom:
                # Require the same change across both staves.
                for strokes, staff, small in ((top_strokes, upper, small_top), (bottom_strokes, lower, small_bottom)):
                    small.extend(x for x, _ in strokes if _smaller_staff(layers['ink'], staff, x))
                matches.extend((x, y, False) for x in small_top for y in small_bottom if abs(x - y) < 0.55 * space)
            matches.extend((x, y, False) for x, _ in top_strokes for y, _ in bottom_strokes
                           if abs(x - y) <= 0.4 * space)
        top, full_top = _doubles(layers['ink'], upper, True)
        bottom, full_bottom = _doubles(layers['ink'], lower, False)
        # The reader already has the full barlines. Keep their style without adding a new edge.
        for x in full_top:
            for y in full_bottom:
                if abs(x - y) < 0.65 * space:
                    upper['double_barlines'].append(x)
                    lower['double_barlines'].append(y)
        # One staff can show both sides of a breve when the other shows only one side.
        def has_head(x, strokes, staff):
            for other in strokes:
                if not 2 * space < abs(x - other) < 4.5 * space:
                    continue
                mid = (x + other) / 2
                left, right = round(mid - 0.35 * space), round(mid + 0.35 * space)
                for row in staff['rows'][:-1]:
                    band = layers['ink'][round(row + 0.2 * space):round(row + 0.8 * space), left:right]
                    if band.size and band.mean() > 0.5:
                        return True
            return False

        doubles = [(x, y, True) for x in top for y in bottom
                   if abs(x - y) < 0.65 * space and not has_head(x, top, upper) and not has_head(y, bottom, lower)]
        if len(doubles) >= 2 and all(b[0] - a[0] > 7 * space for a, b in zip(doubles, doubles[1:])):
            matches.extend(doubles)
        for x, y, double in matches:
            for j, cx in ((i, x), (i + 1, y)):
                if all(abs(cx - edge) >= 0.9 * space for edge in bars[j]):
                    bars[j].append(cx)
                if double:
                    staves[j]['double_barlines'].append(cx)


def _short_strokes(layers: dict, heads: list[dict], i: int, end: float) -> list[tuple[float, float]]:
    """Find thin barlines that stop just short of an outer line."""
    staff = layers['staves'][i]
    rows, space = staff['rows'], staff['space']
    out = []
    for stroke in layers['strokes']:
        x = stroke['x']
        if (not stroke['slim'] or stroke['width'] > 0.24 * space or not staff['x0'] + 5 * space < x < end - 2 * space
                or not -0.25 * space <= stroke['y0'] - rows[0] <= 0.6 * space
                or not -0.6 * space <= stroke['y1'] - rows[4] <= 0.25 * space
                or stroke['y1'] - stroke['y0'] < 3.4 * space
                or any(h['staff'] == i and abs(h['cx'] - x) <= 1.3 * space for h in heads)):
            continue
        xs = stroke['xs']
        # A notehead widens the stroke at its stem.
        if len(xs) < 2 or max(max(stroke['left']), max(stroke['right'])) > 0.35 * space:
            continue
        slope = (float(xs[-1]) - float(xs[0])) / (len(xs) - 1)
        if abs(slope) <= 0.14:
            out.append((x, slope))
    return sorted(out)


def _before_hold(strokes, staff, notes, bars, holds):
    """Check thin barlines that cross a slur before a held chord on one staff."""
    rows, space = staff['rows'], staff['space']
    targets = [h['x'] for h in holds if h['dome'] and -0.5 * space < rows[0] - h['bottom'] < 4 * space]
    if not targets or not notes:
        return
    candidates = []
    flats = {}
    for stroke in strokes:
        x = stroke['x']
        if (not stroke['slim'] or stroke['width'] > 0.22 * space
                or not -0.2 * space <= stroke['y0'] - rows[0] <= 0.55 * space
                or not -0.3 * space <= stroke['y1'] - rows[4] <= 0.4 * space
                or stroke['y1'] - stroke['y0'] < 3.45 * space
                or np.ptp(stroke['xs']) > 0.23 * space
                or any(abs(h['cx'] - x) < 1.4 * space for h in notes)
                or any(abs(stem['x'] - x) < 0.52 * space for h in notes for stem in h['stems'])):
            continue
        thick = np.maximum(stroke['left'], stroke['right']) > 0.3 * space
        if thick.mean() < 0.09:
            candidates.append(x)
        elif thick.mean() <= 0.36 and max(stroke['left']) <= 0.3 * space:
            # The loop of a flat can touch the right side of the barline just above the note.
            rows_touched = np.flatnonzero(thick) + stroke['y0']
            for head in notes:
                if (head.get('sign') == -1 and head['hollow'] and 1.5 * space < head['cx'] - x < 3 * space
                        and head['cy'] - 1.4 * space < rows_touched[0] < head['cy']
                        and abs(rows_touched[-1] - head['cy']) < 0.42 * space):
                    flats[x] = head['cx']
                    break
    candidates.sort()
    for a, b in zip(candidates, candidates[1:]):
        # A pair of strokes divides two short responses.
        if (0.2 * space <= b - a <= 0.65 * space and any(h['cx'] < a for h in notes)
                and any(h['cx'] > b for h in notes) and b < max(targets)):
            x = (a + b) / 2
            if all(abs(x - edge) >= space for edge in bars):
                bars.append(x)
                staff.setdefault('double_barlines', []).append(x)
    for x in [*candidates, *flats]:
        if any(abs(x - edge) < space for edge in bars):
            continue
        reach = 3.3 if x in flats else 3
        if not any(1.4 * space <= x - h['cx'] <= reach * space and not h['hollow'] for h in notes):
            continue
        for target in targets:
            if x in flats:
                if abs(flats[x] - target) > space:
                    continue
            elif not 3 * space <= target - x <= 5.5 * space:
                continue
            # A slur can touch the barline near its top. Confirm both voices at the fermata.
            if any(x < h['cx'] < target - space for h in notes):
                continue
            chord = [h for h in notes if h['hollow'] and abs(h['cx'] - target) < space]
            if len(chord) == 2 and {s['direction'] for h in chord for s in h['stems']} == {'up', 'down'}:
                bars.append(x)
                break
    bars.sort()


def _beam_bar(layers, heads, bars, i, top, bottom):
    """Separate the last beamed note from a barline before a held chord."""
    staff = layers['staves'][i]
    rows, space = staff['rows'], staff['space']
    peers = [x for x in bars[i + 1] if 1.6 * space < bottom - x < 5 * space]
    if len(peers) != 1:
        return
    for stroke in layers['strokes']:
        x = stroke['x']
        if (not stroke['slim'] or abs(x - peers[0]) > 0.46 * space
                or abs(stroke['y0'] - rows[0]) > 0.32 * space or abs(stroke['y1'] - rows[4]) > 0.32 * space
                or any(abs(x - edge) < space for edge in bars[i])):
            continue
        row = [n for n in heads if n['staff'] == i]
        if not any(n['hollow'] and not n['stems'] and abs(n['cx'] - top) < 0.7 * space for n in row):
            continue
        beamed = [n for n in row if len(n['stems']) == 1 and n.get('tails', {}).get('up') == 1
                  and n['stems'][0]['direction'] == 'up' and 0 < x - n['cx'] < 2.5 * space]
        for wide in beamed:
            if (abs(wide['stems'][0]['x'] - x) > 0.26 * space or wide['x1'] - wide['x0'] < 2.1 * space
                    or wide['x1'] < x - 0.15 * space):
                continue
            # The wider detection includes both the note and the barline.
            if any(0.5 * space < wide['cx'] - n['cx'] < 1.15 * space
                   and abs(wide['cy'] - n['cy']) < 0.2 * space and n['x0'] >= wide['x0'] - 0.18 * space
                   and 0.6 * space < x - n['stems'][0]['x'] < 1.5 * space
                   and n['stems'][0]['end'] > rows[0] + 0.45 * space for n in beamed):
                heads.remove(wide)
                bars[i].append(x)
                bars[i].sort()
                return


def _interrupted_pair(layers, heads, bars, i, top, bottom, aligned):
    """Check a barline that crosses a handwritten mark on one of two tilted staves."""
    ink = layers.get('bare')
    upper, lower = layers['staves'][i:i + 2]
    space = upper['space']
    gap = lower['rows'][2] - upper['rows'][2]
    if ink is None or gap <= 0:
        return
    known = [(x, y) for x, y in aligned if any(abs(x - a) < 0.5 * space for a in bars[i])
             and any(abs(y - b) < 0.5 * space for b in bars[i + 1])]
    if len(known) < 2 or np.ptp([y - x for x, y in known]) > 0.4 * space:
        return
    shift = float(np.median([y - x for x, y in known]))
    slope = shift / gap
    if not 0.02 < abs(slope) < 0.14:
        return

    def crossing(j, x):
        rows = layers['staves'][j]['rows']
        if (any(abs(x - edge) < 2 * space for edge in bars[j])
                or any(h['staff'] == j and (abs(x - h['cx']) < 1.3 * space
                       or any(abs(x - s['x']) < 0.65 * space for s in h['stems'])) for h in heads)):
            return
        ys = np.arange(round(rows[0]), round(rows[4]) + 1)
        dx = np.rint((ys - rows[2]) * slope).astype(int)
        offsets = np.arange(-round(0.18 * space), round(0.18 * space) + 1)
        xs = round(x) + dx[:, None] + offsets
        if ys[0] < 0 or ys[-1] >= ink.shape[0] or xs.min() < 0 or xs.max() >= ink.shape[1]:
            return
        hits = ink[ys[:, None], xs] != 0
        # Require a long continuous stroke in both the upper and lower half of the staff.
        strong = hits.mean(axis=0) >= 0.74
        if strong.any() and all(half.any(axis=1).mean() >= 0.68 for half in np.array_split(hits[:, strong], 2)):
            return float(round(x) + np.median(offsets[strong]))

    for stroke in layers['strokes']:
        if not stroke['slim'] or stroke['width'] > 0.24 * space:
            continue
        for staff, delta in ((upper, 0), (lower, shift)):
            rows = staff['rows']
            x = stroke['x'] - delta
            if (min(a for a, _ in known) < x < min(top, bottom - shift) - 2 * space
                    and abs(stroke['y0'] - rows[0]) < 0.45 * space
                    and abs(stroke['y1'] - rows[4]) < 0.45 * space):
                a = crossing(i, x)
                b = crossing(i + 1, x + shift)
                if a is not None and b is not None:
                    yield a, b


def restore_held_bars(layers: dict, heads: list[dict], bars: dict, holds: list[dict]) -> None:
    """Check barlines before handwritten fermatas on one or more staves."""
    if not holds or not layers.get('_handwritten_page') or not layers.get('strokes'):
        return
    staves = layers['staves']
    for i, staff in enumerate(staves):
        if sum(other['system'] == staff['system'] for other in staves) == 1:
            _before_hold(layers['strokes'], staff, [h for h in heads if h['staff'] == i], bars[i], holds)
    for i, (upper, lower) in enumerate(zip(staves, staves[1:])):
        if upper['system'] != lower['system']:
            continue
        space = upper['space']
        pairs = [(a['x'], b['x']) for a in holds for b in holds if a['dome'] and not b['dome']
                 and -0.5 * space <= upper['rows'][0] - a['bottom'] <= 4 * space
                 and -0.5 * space <= b['top'] - lower['rows'][4] <= 4 * space
                 and abs(a['x'] - b['x']) < 2 * space]
        if not pairs:
            continue
        top, bottom = max(pairs)
        _beam_bar(layers, heads, bars, i, top, bottom)
        a = _short_strokes(layers, heads, i, top)
        b = _short_strokes(layers, heads, i + 1, bottom)
        gap = lower['rows'][2] - upper['rows'][2]
        aligned = [(x, y) for x, u in a for y, v in b if u * v > 0 and abs(u - v) < 0.065
                   and abs(x + gap * (u + v) / 2 - y) < 0.5 * space]
        if len(aligned) < 2:
            continue
        # Require a known barline on both staves to confirm the direction of the tilt.
        if not any(any(abs(x - p) < 0.5 * space for p in bars[i])
                   and any(abs(y - q) < 0.5 * space for q in bars[i + 1]) for x, y in aligned):
            continue
        aligned.extend(_interrupted_pair(layers, heads, bars, i, top, bottom, aligned))
        for x, y in aligned:
            for j, cx in ((i, x), (i + 1, y)):
                if all(abs(cx - p) >= 0.9 * space for p in bars[j]):
                    bars[j].append(cx)
                    bars[j].sort()


def _pen_curve(ink, staff, x):
    """Check if a line bends to the same side above and below the staff."""
    space = staff['space']
    reach = round(0.75 * space)
    cols = np.arange(round(x) - reach, round(x) + reach + 1)
    if cols[0] < 0 or cols[-1] >= ink.shape[1]:
        return False
    bends = []
    for row, direction in zip(staff['rows'][::4], (-1, 1)):
        rows = round(row) + direction * np.arange(1, reach + 1)
        if rows.min() < 0 or rows.max() >= len(ink):
            return False
        mask = ink[np.ix_(rows, cols)] > 0
        # Follow a single narrow stroke from the line into the margin.
        if not mask.any(axis=1).all() or np.median(mask.sum(axis=1)) > 0.32 * space:
            return False
        shift = np.abs(cols - x)
        if (mask & (shift < 0.12 * space)).any(axis=1).mean() < 0.55:
            return False
        bends.append(np.mean(np.nonzero(mask[-reach // 3:])[1] + cols[0] - x))
    return min(bends) > 0.09 * space or max(bends) < -0.09 * space


def _short_bar(bare, staff, edges, left, right, max_width):
    """Check for a stroke between the first two staff lines."""
    space = staff['space']
    first, second = staff['rows'][:2]
    top, bottom = round(first - 0.55 * space), round(second + 0.55 * space)
    if top < 0 or bottom > len(bare):
        return
    a, b = round(left['cx'] + 1.2 * space), round(right['cx'] - 2 * space)
    crop = bare[top:bottom, a:b]
    if not crop.size:
        return
    boxes = cv2.connectedComponentsWithStats(crop.astype(np.uint8))[2][1:]
    for x, y, w, h, area in boxes.tolist():
        if (not x or x + w >= b - a or not 0.09 * space < w < max_width * space or area < 0.7 * w * h
                or abs(top + y - first) > 0.18 * space or abs(top + y + h - second) > 0.21 * space):
            continue
        # The barline stops at the second staff line. A stem can continue below it.
        mid = a + x + (w - 1) / 2
        strip = bare[bottom:round(staff['rows'][4] + 0.5 * space), a + x:a + x + w]
        if (not strip.size or strip.any(axis=1).mean() > 0.1
                or any(abs(mid - edge) < space for edge in edges)):
            continue
        edges.append(mid)
        staff.setdefault('short_barlines', []).append(mid)
        return mid


def _bars_between_quarters(strokes, staff, notes, edges):
    """Check for an extended barline between two quarter-note chords."""
    space = staff['space']
    top, bottom = staff['rows'][::4]
    for j in range(len(notes) - 3):
        a, b, c, d = notes[j:j + 4]
        if (a['cx'] + space < b['cx'] or c['cx'] + space < d['cx']
                or not 3.5 * space < c['cx'] - b['cx'] < 7 * space
                or d.get('sign') is None or d.get('tails') != {'down': 0}
                or c.get('tails') != {'up': 0} or a.get('tails') != {'up': 0}
                or b.get('tails') != {'down': 0}
                or any(n.get('hollow') or n.get('dot') for n in (a, b, c, d))
                or any(a['cx'] < x < d['cx'] for x in edges)):
            continue
        # The extra stroke must stand clear of the stems and the accidental.
        matches = [s['x'] for s in strokes if s.get('slim')
                   and b['cx'] + 1.4 * space < s['x'] < c['cx'] - 1.7 * space
                   and 0.1 * space < s['width'] < 0.35 * space
                   and abs(top - s['y0']) < 0.35 * space and abs(bottom - s['y1']) < 0.9 * space
                   and all(abs(s['x'] - t['x']) > space for n in (a, b, c, d) for t in n['stems'])]
        if len(matches) == 1:
            edges.append(matches[0])


def _short_before_chord(bare, staff, notes, edges):
    """Check for an isolated short barline before a chord with an accidental."""
    space = staff['space']
    for left, low, high in zip(notes, notes[1:], notes[2:]):
        if (low.get('sign') is None or not low.get('hollow') or not high.get('hollow')
                or not 5 * space < low['cx'] - left['cx'] < 12 * space
                or high['cx'] - low['cx'] > 0.7 * space
                or low.get('tails') != {'down': 0} or high.get('tails') != {'up': 0}
                or left.get('tails') != {'up': 0} or low['cy'] <= high['cy']
                or not any(x < left['cx'] for x in edges) or not any(x > high['cx'] for x in edges)):
            continue
        _short_bar(bare, staff, edges, left, low, 0.35)


def _four_quarters(bare, staff, notes, edges):
    """Find a short barline after four quarter notes in a handwritten melody."""
    space = staff['space']
    # A second voice can double the rhythm below the melody.
    columns = []
    for note in notes:
        if not columns or note['cx'] - columns[-1][0]['cx'] > 0.7 * space:
            columns.append([])
        columns[-1].append(note)
    if len(columns) < 5 or not edges:
        return
    for i in range(4, len(columns)):
        group = columns[i - 4:i]
        if any(not any(n.get('tails') == {'up': 0} for n in chord) or len(chord) > 2
               or any(n.get('dot') or n.get('hollow') or any(n.get('tails', {}).values()) for n in chord)
               for chord in group):
            continue
        left, right = group[-1][-1], columns[i][0]
        if not 5 * space < right['cx'] - left['cx'] < 10 * space:
            continue
        start = group[0][0]['cx']
        if (i > 4 and not any(columns[i - 5][-1]['cx'] < x < start for x in edges)
                or any(start <= x <= right['cx'] for x in edges)):
            continue
        # Check the next division. It contains one half note or two quarter notes.
        end = min((x for x in edges if x > right['cx']), default=None)
        if end is None:
            continue
        following = [col for col in columns[i:] if col[0]['cx'] < end]
        if len(following) not in (1, 2) or any(
                n.get('hollow') != (len(following) == 1) or n.get('dot') or any(n.get('tails', {}).values())
                for col in following for n in col):
            continue
        _short_bar(bare, staff, edges, left, right, 0.45)


def _curved_pair(bare, strokes, heads, bars, i, upper, lower):
    """Match isolated barlines that curve in the same direction on two handwritten staves."""
    space = upper['space']
    if abs(lower['space'] - space) > 0.1 * space:
        return

    def candidates(staff, index):
        top, bottom = round(staff['rows'][0]), round(staff['rows'][-1])
        xs = [n['cx'] for n in heads if n['staff'] == index]
        if len(xs) < 2:
            return
        for stroke in strokes:
            x = stroke['x']
            path = stroke.get('xs', ())
            if (not stroke.get('slim') or len(path) < 3 * space or not 0.12 * space < stroke['width'] < 0.32 * space
                    or not top - 0.7 * space < stroke['y0'] < top + 0.15 * space
                    or not bottom - 0.15 * space < stroke['y1'] < bottom + 0.7 * space
                    or not min(xs) < x < max(xs) or any(abs(cx - x) < 2.5 * space for cx in xs)
                    or any(abs(edge - x) < 1.5 * space for edge in bars[index])):
                continue
            # A notehead or a flag widens the stroke in part of the staff.
            band = bare[top:bottom + 1, max(0, round(x - 1.1 * space)):round(x + 1.1 * space)]
            if not band.size or not band.any(axis=1).all() or band.sum(axis=1).max() > 0.38 * space:
                continue
            yield x, float(path[0]), float(path[-1])

    for x, start, end in candidates(upper, i):
        for y, a, b in candidates(lower, i + 1):
            if (0.25 * space < abs(x - y) < space and abs(end - a) < 0.35 * space
                    and (end - start) * (b - a) > 0 and (end - start) * (y - x) > 0):
                bars[i].append(x)
                bars[i + 1].append(y)
                break
    bars[i].sort()
    bars[i + 1].sort()


def _tilted_bars(strokes, heads, bars, i, upper, lower):
    """Use the slope of faded barlines to match their ends on two staves."""
    space = upper['space']
    if bars[i] or bars[i + 1] or abs(lower['space'] - space) > 0.08 * space:
        return
    signs = [n['cx'] for n in heads if n['staff'] == i and n.get('sign') is not None]
    if len(signs) < 2:
        return

    def candidates(staff, j):
        notes = [n for n in heads if n['staff'] == j]
        if not notes:
            return []
        first, last = min(n['cx'] for n in notes), max(n['cx'] for n in notes)
        rows = staff['rows']
        found = []
        for stroke in strokes:
            x = stroke['x']
            if (not first < x < last or not stroke.get('slim') or stroke['width'] > 0.16 * space
                    or not -0.25 * space <= stroke['y0'] - rows[0] <= 0.8 * space
                    or not -0.5 * space <= stroke['y1'] - rows[4] <= 0.28 * space
                    or stroke['y1'] - stroke['y0'] < 2.9 * space
                    or any(abs(n['cx'] - x) < 1.4 * space for n in notes)
                    or any(abs(s['x'] - x) < 0.6 * space for n in notes for s in n.get('stems', ()))):
                continue
            xs = stroke['xs']
            if len(xs) > 1 and max(max(stroke['left']), max(stroke['right'])) < 0.23 * space:
                found.append((x, (float(xs[-1]) - float(xs[0])) / (len(xs) - 1)))
        return sorted(found)

    top = candidates(upper, i)
    if len(top) < 3:
        return
    bottom = candidates(lower, i + 1)
    height = lower['rows'][2] - upper['rows'][2]
    pairs = [(x, y) for x, a in top for y, b in bottom
             if 0.4 * space < abs(x - y) < 1.2 * space
             and max(abs(y - x - height * slope) for slope in (a, b)) < 0.32 * space]
    # Require a consistent tilt across the system. A single pair can be two stems.
    if (len(pairs) < 3 or np.ptp([x - y for x, y in pairs]) > 0.24 * space
            or any(min(u - x, v - y) < 4 * space for (x, y), (u, v) in zip(pairs, pairs[1:]))
            or not any(1.4 * space < cx - x < 4 * space for x, _ in pairs for cx in signs)):
        return
    for x, y in pairs:
        bars[i].append(x)
        bars[i + 1].append(y)


def _shifted_bars(strokes, heads, bars, i, upper, lower):
    """Use matching barlines to measure the horizontal shift between two handwritten staves."""
    space = upper['space']
    thick = min(upper.get('thick', 0), lower.get('thick', 0)) > .3 * space
    minimum = 2 if thick else 3
    if min(len(bars[i]), len(bars[i + 1])) < minimum or abs(lower['space'] - space) > .08 * space:
        return
    if not any(n['staff'] in (i, i + 1) and n.get('sign') is not None for n in heads):
        return
    pairs = [(x, y) for x in bars[i] for y in bars[i + 1] if .4 * space < abs(x - y) < 1.3 * space]
    if len(pairs) < minimum:
        return
    xs, ys = np.asarray(pairs).T
    if (np.ptp(xs) < 20 * space or np.ptp(xs - ys) > .55 * space
            or min(np.diff(sorted(xs))) < 4 * space):
        return
    scale, shift = np.polyfit(xs, ys, 1)
    if abs(scale - 1) > .025 or np.max(abs(xs * scale + shift - ys)) > .2 * space:
        return

    # On a thick copy, check only the gap between two confirmed bars. Require clear space on both sides.
    width, end, gap = (.55, .4, 2) if thick else (.25, .25, .6)

    def candidates(staff, j):
        top, bottom = staff['rows'][::4]
        notes = [n for n in heads if n['staff'] == j]
        for stroke in strokes:
            x = stroke['x']
            if (not stroke.get('slim') or stroke.get('width', space) > width * space
                    or abs(stroke['y0'] - top) > end * space or abs(stroke['y1'] - bottom) > end * space
                    or not any(n['cx'] < x for n in notes) or not any(n['cx'] > x for n in notes)
                    or any(abs(n['cx'] - x) < gap * space for n in notes)):
                continue
            used = [n for n in notes if any(abs(s['x'] - x) < .45 * space for s in n.get('stems', ()))]
            if used:
                # The reader can use the bar as a down stem for the first note to its right.
                if (thick or len(used) != 1 or not used[0].get('from_handdet')
                        or not .6 * space < used[0]['cx'] - x < space
                        or not any(s['direction'] == 'down' for s in used[0]['stems'])
                        or not any(abs(x - y) < 1.3 * space for y in (bars[i] if j != i else bars[i + 1]))
                        or not any(1.8 * space < s['x'] - x < 2.6 * space and abs(s['y1'] - top) < .3 * space
                                   and 1.5 * space < top - s['y0'] < 3 * space for s in strokes)):
                    continue
            yield x

    for x in candidates(upper, i):
        if thick and not (min(xs) < x < max(xs) and any(n['staff'] in (i, i + 1) and n.get('sign') is not None
                                                     and 2 * space < abs(n['cx'] - x) < 5 * space for n in heads)):
            continue
        for y in candidates(lower, i + 1):
            if abs(x * scale + shift - y) > .22 * space:
                continue
            for j, cx in ((i, x), (i + 1, y)):
                if all(abs(cx - edge) > 4 * space for edge in bars[j]):
                    bars[j].append(float(cx))
                    bars[j].sort()


def _whole_chord_bars(strokes, heads, bars, i, upper, lower):
    """Match two tilted barlines around a whole chord on the upper staff."""
    space = upper['space']
    if abs(lower['space'] - space) > .1 * space:
        return
    rows = [[h for h in heads if h['staff'] == j] for j in (i, i + 1)]
    if not all(any(h.get('sign') is not None for h in row) for row in rows):
        return

    def candidates(staff):
        top, bottom = staff['rows'][::4]
        return [s['x'] for s in strokes if s.get('slim') and s.get('width', space) <= .24 * space
                and 3.55 * space < s['y1'] - s['y0'] < 4.8 * space
                and abs(s['y0'] - top) < .9 * space and abs(s['y1'] - bottom) < .95 * space]

    low = candidates(lower)
    pairs = sorted((x, y) for x in candidates(upper) for y in low if abs(x - y) < .45 * space)
    for (a, b), (c, d) in zip(pairs, pairs[1:]):
        if (not 4 * space < c - a < 12 * space or abs((c - a) - (d - b)) > .2 * space
                or not any(abs(b - z) < .3 * space for z in bars[i + 1])
                or not all(any(n['cx'] < a - space for n in row)
                           and any(n['cx'] > c and n.get('sign') is not None for n in row) for row in rows)):
            continue
        chord = [h for h in rows[0] if a < h['cx'] < c]
        if (len(chord) != 2 or not all(h.get('hollow') and not h.get('stems') for h in chord)
                or abs(chord[0]['cx'] - chord[1]['cx']) > .45 * space):
            continue
        # The lower staff has a whole note over a half note and two quarters.
        low_notes = [h for h in rows[1] if b < h['cx'] < d]
        whole = [h for h in low_notes if not h.get('stems') and h.get('hollow')]
        beats = sorted((h for h in low_notes if h.get('stems')), key=lambda h: h['cx'])
        if (len(low_notes) != 4 or len(whole) != 1 or len(beats) != 3
                or max(abs(h['cx'] - whole[0]['cx']) for h in chord + beats[:1]) > .6 * space
                or [h.get('hollow') for h in beats] != [True, False, False]
                or any(h.get('dot') or h.get('tails') != {'down': 0} for h in beats)):
            continue
        for j, edges in ((i, (a, c)), (i + 1, (b, d))):
            for x in edges:
                if all(abs(z - x) > space for z in bars[j]):
                    bars[j].append(float(x))
            bars[j].sort()


def _connected_bars(layers, heads, bars):
    """Find a faded barline that connects two staves just before an accidental."""
    bare = layers.get('bare')
    if bare is None or not layers.get('strokes') or not layers.get('_handwritten_page'):
        return
    staves = layers['staves']
    for i, (upper, lower) in enumerate(zip(staves, staves[1:])):
        if upper['system'] != lower['system']:
            continue
        space = upper['space']
        top, middle, base = map(round, upper['rows'][::2])
        start, bottom = map(round, lower['rows'][::4])
        if space < 10 or top < 0 or base >= start or bottom >= len(bare):
            continue
        _shifted_bars(layers['strokes'], heads, bars, i, upper, lower)
        signed = [n['cx'] for n in heads if n['staff'] == i and n.get('sign') is not None]
        if not signed:
            continue
        _curved_pair(bare, layers['strokes'], heads, bars, i, upper, lower)
        _tilted_bars(layers['strokes'], heads, bars, i, upper, lower)
        _whole_chord_bars(layers['strokes'], heads, bars, i, upper, lower)
        for stroke in layers['strokes']:
            x = round(stroke['x'])
            if (not stroke.get('slim') or stroke.get('width', space) > 0.22 * space
                    or not top < stroke['y0'] < base - 0.5 * space
                    or abs(stroke['y1'] - bottom) > 0.45 * space
                    or not any(1.25 * space < cx - x < 3 * space for cx in signed)
                    or any(abs(x - edge) < space for j in (i, i + 1) for edge in bars[j])):
                continue
            if any(n['staff'] in (i, i + 1) and (abs(x - n['cx']) < 0.8 * space
                   or any(abs(x - stem['x']) < 0.35 * space for stem in n.get('stems', ()))) for n in heads):
                continue
            radius = round(0.16 * space)
            band = bare[:, max(0, x - radius):x + radius + 1]
            if not band.size:
                continue
            # Check both ends of the broken stroke and the continuous line between the staves.
            if (band[top:middle].any(axis=1).mean() >= 0.28
                    and band[middle:base].any(axis=1).mean() >= 0.55
                    and band[base:start].any(axis=1).mean() >= 0.8
                    and band[start:bottom].any(axis=1).mean() >= 0.8):
                for j in (i, i + 1):
                    bars[j].append(float(x))
                    bars[j].sort()


def restore_thick_bars(layers, heads, bars, beats):
    """Split two complete measures at an isolated stroke on a thick handwritten staff."""
    if not beats or beats <= 0 or not layers.get('_handwritten_page') or not layers.get('strokes'):
        return
    for i, staff in enumerate(layers['staves']):
        space = staff['space']
        if space < 12 or staff.get('thick', 0) < 0.23 * space:
            continue
        top, bottom = staff['rows'][0], staff['rows'][-1]
        notes = sorted((h for h in heads if h['staff'] == i), key=lambda h: h['cx'])
        edges = bars[i]
        for left, right in pairwise(sorted(edges)):
            group = [n for n in notes if left < n['cx'] < right]
            if (len(group) < 4 or any(n.get('tails') not in ({'up': 0}, {'up': 1}) for n in group)
                    or any(b['cx'] - a['cx'] < space for a, b in pairwise(group))):
                continue
            lengths = [(2 if n['hollow'] else 1) * (1.5 if n.get('dot') else 1) / 2 ** n['tails']['up']
                       for n in group]
            onsets = list(accumulate(lengths, initial=0))
            if onsets[-1] != 2 * beats or beats not in onsets:
                continue
            boundary = onsets.index(beats)
            before, after = group[boundary - 1:boundary + 1]
            # The barline can extend past one of the outer staff lines. Exclude long stems and attached strokes.
            matches = [s['x'] for s in layers['strokes'] if s.get('slim')
                       and before['cx'] + 1.3 * space < s['x'] < after['cx'] - 1.3 * space
                       and 0.18 * space < s['width'] < 0.55 * space
                       and abs(s['y0'] - top) < 0.5 * space and abs(s['y1'] - bottom) < 0.5 * space
                       and all(abs(s['x'] - stem['x']) > 0.7 * space for n in group for stem in n['stems'])]
            if len(matches) == 1:
                edges.append(matches[0])
        edges.sort()


def restore_signed_bars(layers: dict, heads: list[dict], bars: dict[int, list[float]]) -> None:
    """Find barlines next to accidentals after the reader separates the signs from the notes."""
    _connected_bars(layers, heads, bars)
    ink, staves = layers['ink'], layers['staves']
    for i, staff in enumerate(staves):
        notes = sorted((n for n in heads if n['staff'] == i), key=lambda n: n['cx'])
        if not any(n.get('sign') is not None or n.get('preceding_breve') for n in notes):
            continue
        space = staff['space']
        top, bottom = map(round, staff['rows'][::4])
        side, gap, reach = round(0.48 * space), round(0.13 * space), round(0.58 * space)
        if space < 8 or top < reach or bottom + reach >= len(ink):
            continue
        edges = bars[i]
        solo = sum(s['system'] == staff['system'] for s in staves) == 1
        if solo and layers.get('_handwritten_page') and 'bare' in layers:
            _bars_between_quarters(layers.get('strokes', ()), staff, notes, edges)
            _short_before_chord(layers['bare'], staff, notes, edges)
            _four_quarters(layers['bare'], staff, notes, edges)
        stems = [s['x'] for n in notes for s in n.get('stems', ())]
        for left, right in zip(notes, notes[1:]):
            before = left.get('sign') is not None
            # A barline can touch the left edge of an ison cue.
            after = right.get('sign') is not None or right.get('preceding_breve')
            if not (before or after):
                continue
            a, z = round(left['cx'] + 0.9 * space), round(right['cx'] - 0.9 * space)
            if a >= z or a < side or z + side >= ink.shape[1]:
                continue
            # A pen circle around a changed pitch can look like a barline.
            if solo and before:
                edges[:] = [x for x in edges if not (a <= x <= z and _pen_curve(ink, staff, x))]
            full = np.flatnonzero(ink[top:bottom + 1, a:z].mean(axis=0) > 0.90)
            if not full.size:
                continue
            for band in np.split(full, np.flatnonzero(np.diff(full) > 1) + 1):
                p, q = a + int(band[0]), a + int(band[-1]) + 1
                x = (p + q - 1) / 2
                if not ((before and x - left['cx'] < 4 * space) or (after and right['cx'] - x < 4 * space)):
                    continue
                if q - p > 0.38 * space or any(abs(x - t) < 0.45 * space for t in stems):
                    continue
                if any(abs(x - t) < 0.85 * space for t in edges):
                    continue
                # Exclude stems, meter digits and the two strokes of a sharp.
                if (ink[top:bottom + 1, p - side:p - gap].mean() > 0.38
                        or ink[top:bottom + 1, q + gap:q + side].mean() > 0.50):
                    continue
                pad = round(0.095 * space)
                upper = ink[top - reach:top, p - pad:q + pad]
                lower = ink[bottom + 1:bottom + 1 + reach, p - pad:q + pad]
                if max(upper.mean(), lower.mean()) > 0.45:
                    continue
                if min(upper.any(axis=1).mean(), lower.any(axis=1).mean()) > 0.42:
                    continue
                edges.append(x)
        edges.sort()


def retain_recitation(ink: np.ndarray, staff: dict, bars: list[float], plan: list) -> list:
    """Keep a blank measure with lyrics between two measures of music."""
    if len(plan) < 2 or len(bars) < 2 or not all(bar and bar[0] for bar in plan):
        return plan
    space, rows = staff['space'], np.asarray(staff['rows'])
    ys = np.arange(round(rows[0]), round(rows[-1]) + 1)
    ys = ys[np.min(abs(ys[:, None] - rows), axis=1) > 0.25 * space]
    if not len(ys) or ys[0] < 0 or ys[-1] >= len(ink):
        return plan
    result = [plan[0]]
    for previous, current in zip(plan, plan[1:]):
        first, last = previous[-1][0]['x'], current[0][0]['x']
        edges = [x for x in bars if first < x < last]
        if len(edges) == 2 and edges[1] - edges[0] >= 7 * space:
            left, right = round(edges[0] + 0.6 * space), round(edges[1] - 0.6 * space)
            words = ink[round(rows[4] + 0.65 * space):round(rows[4] + 4.5 * space), left:right]
            if words.size and words.mean() > 0.04 and ink[ys, left:right].mean() < 0.01:
                result.append([])
        result.append(current)
    return result
