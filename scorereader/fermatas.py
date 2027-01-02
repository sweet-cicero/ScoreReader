"""Finds the fermatas of a page. No model is used.

A fermata is an arc about half as high as it is wide with a dot in its hollow: a dome over the staff, or a cup under
it for the lower voice. The middle of the arc is as thick as a filled head, and an arm of the arc stands like a
stem, so the symbol step read a fermata as a note with a flat head.

The arc is told by its whole shape. It is one piece of ink that is drawn through from end to end; its outer edge
has dropped little a quarter of the way in and much at its two ends, by about as much at both; its top lies near
its middle; both arms come down nearly to its open side. The dot is a small solid piece under the top of the arc,
in the hollow or just past the open side. A slur with a dot under it is longer and flatter, a bracket by hand
drops at once at its ends, and a letter by hand is no single stroke.

On a hand copy, the dome can tilt and the dot can be tall.
Use other fermatas on the page to check faint marks and arcs that touch other signs.
"""
from __future__ import annotations

import cv2
import numpy as np

ARC = (1.6, 3.6, 0.85, 2.2, 1.3, 4.0, 0.5)
#                                      the arc is from the first to the second number of staff spaces wide and from
#                                      the third to the fourth high, the fifth to the sixth times as wide as high, and
#                                      its ink fills at most the last number of its box. None: no fermata is read.
WHOLE = (0.95, 0.9)                  # this share of its columns holds ink, and this share of the columns of its
#                                      middle (from 0.2 to 0.8 of its width) holds one stroke only
ENDS = (0.08, 0.25, 0.25)            # at this share of its width from each end the outer edge has dropped by at least
#                                      the second number of its height, and the two ends differ by at most the third
QUARTERS = (0.25, 0.4)               # at this share of its width from each end the edge has dropped by at most this
APEX = (0.3, 0.7)                    # its top lies from this to this share of its width
ARMS = (0.15, 0.75)                  # in this share of its width at each end the ink comes down to this share of its
#                                      height
DOT = (0.15, 0.75, 0.5, 0.12, 0.05, 0.5)
#                                      the dot is from the first to the second number of staff spaces wide and high
#                                      and at least the third number of its box is ink; its middle lies within the
#                                      fourth number of the arc's width of the arc's middle, at most the fifth number
#                                      of the arc's height above the inner edge of the arc's middle, and at most the
#                                      last number of staff spaces past the open side
REACH = 0.2                          # a head whose middle lies in a fermata, or this many staff spaces outside it, is
#                                      no note


def _split_dots(stats: np.ndarray, dots: list[int], staves: list[dict], space: float) -> list[int]:
    """Keep the top of a dot when a system break splits the dot across two strips."""
    bottoms = sorted({s['bottom'] for s in staves if 'bottom' in s})
    pieces = []
    for top in {s['top'] for s in staves if 'top' in s}:
        edge = max((b for b in bottoms if b < top), default=None)
        if edge is None:
            continue
        lower = [i for i in dots if 0 <= stats[i, 1] - top <= 0.1 * space]
        if not lower:
            continue
        for i in np.flatnonzero(stats[:, 1] + stats[:, 3] == edge):
            x, _, w, h, area = stats[i]
            if not (0.2 * space <= w < 0.75 * space and 0.05 * space <= h < DOT[0] * space
                    and area >= DOT[2] * w * h):
                continue
            if any(abs(x + w / 2 - stats[j, 0] - stats[j, 2] / 2) < 0.15 * space
                   and abs(w - stats[j, 2]) < 0.2 * space and h + stats[j, 3] <= 0.8 * space for j in lower):
                pieces.append(int(i))
    return pieces


def _split_dome(bare, piece, x, y, dots, stats, staves, space):
    """Check both ends of an arc and the dot in the next system strip."""
    from .page import CUT_MARGIN

    high, wide = piece.shape
    gap = min((s['bottom'] - y - high for s in staves if s.get('bottom', 0) >= y + high), default=None)
    if gap is None or gap > CUT_MARGIN:
        return None
    start = min((s['top'] for s in staves if s.get('top', 0) > y + high), default=None)
    if start is None or _arc_shape(piece, hand=True) is None:
        return None
    # Both strips retain a few rows of the same ink at the cut.
    joint = bare[start:start + 2 * CUT_MARGIN - gap, x:x + wide]
    if not joint.size:
        return None
    overlap = piece[-len(joint):].any(axis=0) & joint.any(axis=0)
    if not (overlap[:wide // 4].any() and overlap[-wide // 4:].any()):
        return None
    for dot in dots:
        a, b, w, h, _ = map(int, stats[dot])
        if (start <= b < start + 0.6 * space and abs(a + w / 2 - x - wide / 2) <= 0.1 * wide
                and 0.6 <= w / h <= 1.5 and h <= DOT[1] * space):
            return dict(x=x + wide / 2, x0=x, x1=x + wide, top=start + len(joint) - high,
                        bottom=b + h, dome=True, dot=[a, b, a + w - 1, b + h - 1])
    return None


def _line_dot(labels, stats, dot, staves, space):
    """Check a dot with a thin extension across the top staff line."""
    x, y, w, h, _ = map(int, stats[dot])
    if not (h > DOT[1] * space and w < 0.5 * h and any(
            s['x0'] <= x <= s['x1'] and abs(y + h - s['rows'][0]) <= 0.25 * space for s in staves)):
        return False
    widths = (labels[y:y + h, x:x + w] == dot).sum(axis=1)
    return widths[:h // 2].mean() > 0.65 * w and widths[-max(1, h // 3):].max() < 0.5 * w


def _paired_cup(cup: dict, holds: list[dict], staves: list[dict], space: float) -> bool:
    """Accept a shallow cup only if a dome marks the same column above the system."""
    for staff in staves:
        if 'system' not in staff or not 0 <= cup['top'] - staff['rows'][4] <= 3 * space:
            continue
        pair = [s for s in staves if s.get('system') == staff['system']]
        if len(pair) != 2 or pair[1] is not staff:
            continue
        first = pair[0]['rows'][0]
        return any(h['dome'] and abs(h['x'] - cup['x']) < 0.8 * space
                   and 0 <= first - h['bottom'] <= 6 * space for h in holds)
    return False


def _repeated_holds(bare: np.ndarray, staves: list[dict], space: float, holds: list[dict]) -> list[dict]:
    """Recover an arc that touches a slur, a stem, or text on another staff."""
    if not holds or not staves:
        return []
    # Use ten pixels per staff space to compare the two arcs at the same resolution.
    scale = 10 / space
    ink = cv2.resize(bare * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    matches = []
    for dome in (True, False):
        # The size of a fermata can change between a vocal staff and the accompaniment.
        same = sorted((h for h in holds if h['dome'] == dome), key=lambda h: h['x1'] - h['x0'])
        if not same:
            continue
        mid = same[len(same) // 2]
        samples = [mid]
        if same[0]['x1'] - same[0]['x0'] < 0.8 * (mid['x1'] - mid['x0']):
            samples.append(same[0])
        for sample in samples:
            # A strip boundary can separate the two parts of a sign.
            if (not sample['top'] <= sample['dot'][1] < sample['bottom']
                    or any(sample['top'] < s.get('top', 0) <= sample['dot'][1] for s in staves)):
                continue
            shape = bare[sample['top']:sample['bottom'], sample['x0']:sample['x1']]
            h, w = (round(n * scale) for n in shape.shape)
            if min(h, w) < 4:
                continue
            template = cv2.resize(shape * 255, (w, h), interpolation=cv2.INTER_AREA)
            template = np.pad(template, 2)
            for staff in staves:
                edge = round(staff['rows'][0 if dome else 4] * scale)
                top, bottom = (edge - 70, edge + 10) if dome else (edge - 10, edge + 70)
                top = max(0, top)
                strip = ink[top:bottom]
                if strip.shape[0] < h + 4 or strip.shape[1] < w + 4:
                    continue
                scores = cv2.matchTemplate(strip, template, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where((scores > 0.62) & (scores == cv2.dilate(scores, np.ones((13, 19), np.uint8))))
                for v, u in zip(ys, xs):
                    x = float((u + w / 2 + 2) / scale)
                    y = float((v + top + h / 2 + 2) / scale)
                    if not staff['x0'] < x < staff['x1']:
                        continue
                    dx = round(x - sample['x'])
                    dy = round(y - (sample['top'] + sample['bottom']) / 2)
                    a, b, c, d = sample['dot']
                    dot = [a + dx, b + dy, c + dx, d + dy]
                    ink_dot = bare[b + dy:d + dy + 1, a + dx:c + dx + 1]
                    aligned = any(abs(s['x'] - x) <= space for s in holds)
                    distance = abs(y * scale - edge)
                    # A barline or slur can touch the dome. Require a solid dot below the arc.
                    if scores[v, u] < 0.75 and not (aligned and distance <= 40):
                        if (scores[v, u] < 0.7 or not dome or w < 20 or distance > 30
                                or not ink_dot.size or ink_dot.mean() < 0.5):
                            continue
                    # A staff line can erase the dot. Require an aligned mark and an arc at the line.
                    if not ink_dot.any() and (not aligned or distance > 8 or scores[v, u] < 0.75):
                        continue
                    hold = dict(x=x, x0=sample['x0'] + dx, x1=sample['x1'] + dx,
                                top=sample['top'] + dy, bottom=sample['bottom'] + dy, dome=dome, dot=dot)
                    matches.append((scores[v, u], hold))
    extra = []
    for _, hold in sorted(matches, key=lambda pair: -pair[0]):
        if not any(abs(h['x'] - hold['x']) < space and abs(h['top'] - hold['top']) < 1.2 * space
                   for h in (*holds, *extra)):
            extra.append(hold)
    return extra


def _hand_holds(stats, labels, staves, space, holds, dots=None):
    """Check the arms of a handwritten arc and the dot inside it."""
    if not staves:
        return []
    x, y, w, h, area = stats.T
    check = np.flatnonzero((w >= 5) & (w >= 1.2 * space) & (w <= 3.6 * space) &
                           (h >= 0.54 * space) & (h <= 2.35 * space) &
                           (w >= h) & (w < 3.85 * h) & (area <= 0.60 * w * h))
    if dots is None:
        dots = np.flatnonzero((w >= 0.14 * space) & (w <= 0.85 * space) & (h >= DOT[0] * space)
                              & (h <= 0.85 * space) & (area >= 0.55 * w * h))
    else:
        dots = np.asarray(dots)
    if not len(dots):
        return []
    cx, cy = x[dots] + w[dots] / 2, y[dots] + h[dots] / 2
    extra = []
    for i in check:
        a, b, width, high, _ = map(int, stats[i])
        center = a + width / 2
        near = dots[(abs(cx - center) <= 0.20 * width) & (abs(cy - b - high / 2) <= high + 0.1 * space)]
        if not len(near):
            continue
        piece = labels[b:b + high, a:a + width] == i
        middle = np.nonzero(piece[:, width * 2 // 5:width * 3 // 5])[0]
        if not len(middle):
            continue
        dome = bool(middle.mean() < high / 2)
        # A system cut can put the same mark in both adjacent strips.
        if any(abs(s['x'] - center) <= space and abs(s['top'] - b) < (3 if s['dome'] == dome else 1) * space
               for s in holds):
            continue
        limit = -0.4 * space if dome else 0
        if not any(s['x0'] < center < s['x1']
                   and limit <= (s['rows'][0] - b if dome else b + high - s['rows'][4]) <= 8 * space
                   for s in staves):
            continue
        if dome and width < ARC[0] * space and high >= space and not holds and not any(
                0 <= s['rows'][0] - b - high <= space for s in staves):
            continue
        # A tilted arc can have one short arm. Both ends must turn toward the dot.
        runs = (np.diff(np.vstack([np.zeros((1, width), bool), piece]).astype(np.int8), axis=0) == 1).sum(axis=0)
        if (runs == 1).mean() < WHOLE[1]:
            continue
        arc = piece if dome else piece[::-1]
        top = np.argmax(arc, axis=0)
        arm = max(1, width // 5)
        # A ledger line across a notehead can look like a dome over a lyric dot.
        if dome and not (arc[high // 2:, :arm].any() and arc[high // 2:, -arm:].any()):
            continue
        crown = top[2 * arm:3 * arm].mean()
        left, right = top[:arm].mean() - crown, top[-arm:].mean() - crown
        balanced = (min(left, right) >= 0.02 * high and left + right >= 0.3 * high
                    and 0.15 * width <= top.argmin() <= 0.85 * width)
        short_arm = (not dome and bool(holds) and 1.58 * high <= width <= 2.4 * high
                     and min(left, right) >= -0.035 * high and max(left, right) >= 0.29 * high)
        if crown > 0.18 * high or not (balanced or short_arm):
            continue
        for j in near:
            dx, dy, dw, dh, pixels = map(int, stats[j])
            delta = dy + dh / 2 - b if dome else b + high - dy - dh / 2
            # The top line can cut through a small dome. A split notehead can also resemble an arc.
            inside = next((s for s in staves if s['x0'] < center < s['x1']
                           and s['rows'][0] < dy + dh / 2 < s['rows'][4]), None)
            offset = abs(dx + dw / 2 - center) / width
            if inside:
                line = inside['rows'][0]
                if not (dome and balanced and width <= 2 * space and high <= 1.2 * space
                        and abs(b - line) <= 0.4 * space and dy + dh / 2 <= line + 1.1 * space
                        and dh >= 0.24 * space and pixels >= 0.6 * dw * dh):
                    continue
                if offset > 0.1 and not (b < line and width <= 1.5 * space):
                    continue
            elif offset > 0.16:
                continue
            # Beyond the tips, exclude small ink spots and the broad strokes of lyrics.
            if pixels < 0.55 * dw * dh or (delta > 1.2 * high and not 0.10 * width <= dw <= 0.45 * space):
                continue
            # Allow half a pixel of rounding for a solid dot near the center of the arc.
            rounding = 0.5 if not inside and offset <= 0.1 and pixels >= 0.7 * dw * dh else 0
            if (0.48 * high <= delta <= high + 0.47 * space and 0.39 * dh <= dw <= 1.5 * dh + rounding
                    and 0.085 * width <= dw <= 0.4 * width):
                extra.append(dict(x=center, x0=a, x1=a + width, top=min(b, dy), bottom=max(b + high, dy + dh),
                                  dome=dome, dot=[dx, dy, dx + dw - 1, dy + dh - 1]))
                break
    return extra


def _joined_dot(piece):
    """Find the dot where it touches the center of an arch."""
    h, w = piece.shape
    # The top of an arch curves down on both sides. An italic m can have three similar legs.
    top = np.argmax(piece, axis=0)
    arm = w // 5
    if (min(top[:arm].mean(), top[-arm:].mean()) < 0.17 * h
            or top[:arm].mean() + top[-arm:].mean() < 0.54 * h
            or min(top[:arm].max(), top[-arm:].max()) < 0.45 * h
            or top[w // 4:3 * w // 4].max() > 0.21 * h):
        return None
    changes = np.diff(np.pad(piece.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows = np.flatnonzero((changes == 1).sum(axis=1) == 3)
    dot = []
    for y in rows:
        left, end, a, b, start, right = np.flatnonzero(changes[y])
        if (0.29 * h < y < 0.98 * h and left < 0.25 * w and right > 0.75 * w
                and min(end - left, right - start) > 0.04 * w
                and 0.27 * w <= a < b <= 0.73 * w and 0.06 * w <= b - a <= 0.39 * w):
            dot.append((int(a), int(b), int(y)))
    if len(dot) >= 0.26 * h:
        return min(p[0] for p in dot), dot[0][2], max(p[1] for p in dot) - 1, dot[-1][2]
    return None


def _split_arch(patch, x, y, w, h, space):
    """Check a gap in the crown when the dot touches one arm."""
    if y == 0 or not (0.7 * space < w < 1.05 * space and 0.54 * space < h < 0.96 * space):
        return None
    right = patch[max(0, y - 1):y + h + round(0.24 * space), x + w:x + w + round(0.85 * space)]
    if not right.size:
        return None
    dx, dy, width, height = cv2.boundingRect(right)
    if not (0 < dx < 0.24 * space and dy < 0.13 * space and 0.36 * space <= width <= 0.67 * space
            and 0.9 * h <= height < 1.3 * h):
        return None
    # The ink at the top must curve out on both sides. Only the left arm touches the dot.
    full = w + dx + width
    depth = max(h, height + dy - 1)
    piece = patch[y:y + depth, x:x + full]
    middle = piece[:, 2 * full // 5:3 * full // 5]
    top = np.argmax(piece, axis=0)
    if (top[0] < 0.35 * h or top[-1] < 0.35 * h
            or top[w - 1] < 0.27 * h or top[w + dx] > 0.4 * h
            or middle[:depth // 4].mean() > 0.1 or middle[-depth // 5:].mean() > 0.15
            or middle[depth // 3:2 * depth // 3].mean() < 0.7):
        return None
    _, v, _, length = cv2.boundingRect(middle)
    return full, depth, (2 * full // 5, v, w - 1, v + length - 1)


def _broken_arch(labels, stats, j, space, dome):
    """Find a small detached dot between the two arms of a broken fermata."""
    x, y, w, h, _ = map(int, stats[j])
    if not (0.34 * space <= w < 0.7 * space and 0.51 * space < h < 1.1 * space and w < h):
        return None

    def bends(k, side):
        # Both arms must bend away from the dot.
        a, b, width, height, _ = map(int, stats[k])
        ink = labels[b:b + height, a:a + width] == k
        if not dome:
            ink = ink[::-1]
        third = max(1, height // 3)
        return side * (np.nonzero(ink[-third:])[1].mean() - np.nonzero(ink[:third])[1].mean()) > 0.16 * width

    if not bends(j, -1):
        return None
    window = labels[max(0, y - round(0.25 * h)):y + round(1.25 * h), x:x + round(1.8 * space)]
    other = [k for k in np.unique(window) if k and k != j and stats[k, 4] > 0.025 * space ** 2]
    if len(other) != 2:
        return None
    dot, right = sorted(other, key=lambda k: stats[k, 0])
    a, b, width, height, _ = map(int, stats[right])
    full = a + width - x
    if not (1.15 * space < full < 1.9 * space and abs(b - y) < 0.15 * space and 0.72 * h < height < 1.32 * h
            and 0.6 * w < width < 1.5 * w and width < height and bends(right, 1)):
        return None
    u, v, dw, dh, area = map(int, stats[dot])
    if (0.19 * space < dw < 0.58 * space and 0.65 < dw / dh < 1.6 and area >= 0.55 * dw * dh
            and abs(u + dw / 2 - x - full / 2) <= 0.12 * full and v >= max(y, b)
            and v + dh <= min(y + h, b + height)):
        top, bottom = min(y, b), max(y + h, b + height)
        inset = v - top if dome else bottom - v - dh
        if inset > 0.12 * h:
            return top, full, bottom - top, (u - x, inset, u + dw - x - 1, inset + dh - 1)
    return None


def _crossed_dot(bare, staff, x, y, w, h, holds, staves, space):
    """Check for a dot below a staff line through the arch of a shared fermata."""
    if (h < 7 or 'system' not in staff or not 1.2 * space <= w <= 2.4 * space
            or not 0.45 * space <= h <= 0.88 * space):
        return None
    if sum(any(mark['dome'] and abs(mark['x'] - x - w / 2) <= 1.5 * space
               and abs(mark['top'] - other['rows'][0]) <= 1.5 * space for mark in holds)
           for other in staves if other is not staff and other.get('system') == staff['system']) < 2:
        return None
    piece = bare[y:y + h, x:x + w]
    if (piece[-2:].mean() < 0.8 or piece[:h // 2, w // 3:2 * w // 3].mean() < 0.5
            or piece[:h // 3, :w // 6].mean() > 0.2 or piece[:h // 3, -w // 6:].mean() > 0.2
            or piece[h // 2:-2, w // 3:2 * w // 3].mean() > 0.2):
        return None
    skip = round(0.12 * space)
    under = bare[y + h + skip:y + h + round(0.65 * space), x:x + w]
    if under.size:
        left, top, width, height = cv2.boundingRect(under)
        if (abs(left + width / 2 - w / 2) < 0.15 * w and 0.13 * w < width < 0.42 * w
                and 0.14 * space < height < 0.46 * space and top < 0.16 * space):
            return left, h + skip + top, left + width - 1, h + skip + top + height - 1
    return None


def _joined_holds(bare, staves, space, holds):
    """Separate a fermata from a staff line before checking the dot and the two arms."""
    extra = []
    for staff in staves:
        s = staff.get('space', space)
        left, right = max(0, round(staff['x0'])), round(staff['x1'])
        if s < 6 or left >= right:
            continue
        for dome in (True, False):
            edge = round(staff['rows'][0 if dome else 4])
            if not 0 < edge < len(bare):
                continue
            y0 = max(0, edge - round(2.5 * s)) if dome else edge
            patch = bare[y0:edge if dome else edge + round(2.5 * s), left:right]
            if not patch.size:
                continue
            _, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
            for j, (x, y, w, h, area) in enumerate(stats.tolist()):
                if not j or not 0.34 * s <= w <= 3.4 * s or not 0.45 * s <= h <= 1.9 * s:
                    continue
                a, b = x + left, y + y0
                dot = None
                if (1.2 * h < w < 2.75 * h and w >= 1.2 * s and 0.23 < area / (w * h) < 0.72
                        and (edge - b - h if dome else b - edge) < 0.85 * s):
                    piece = labels[y:y + h, x:x + w] == j
                    dot = _joined_dot(piece if dome else piece[::-1])
                if not dot and dome and b + h == edge:
                    dot = _crossed_dot(bare, staff, a, b, w, h, holds, staves, s)
                    if dot:
                        h = dot[3] + 1
                if not dot and dome and (split := _split_arch(patch, x, y, w, h, s)):
                    w, h, dot = split
                if w < 0.7 * s and (broken := _broken_arch(labels, stats, j, s, dome)):
                    top, w, h, dot = broken
                    b = y0 + top
                center = a + w / 2
                if dot and not any(abs(m['x'] - center) < s and abs(m['top'] - b) < s for m in holds):
                    x0, top, x1, bottom = dot
                    if not dome:
                        top, bottom = h - 1 - bottom, h - 1 - top
                    extra.append(dict(x=center, x0=a, x1=a + w, top=b, bottom=b + h, dome=dome,
                                      dot=[a + x0, b + top, a + x1, b + bottom]))
    return extra


def _broken_cups(stats, dots, staves, space, holds):
    """Check the two arms of a broken cup under a paired dome."""
    if not holds or not dots:
        return []
    small = stats[dots]
    extra = []
    for upper, lower in zip(staves, staves[1:]):
        if 'system' not in upper or upper['system'] != lower.get('system'):
            continue
        for dome in holds:
            if not dome['dome'] or not 0 <= upper['rows'][0] - dome['bottom'] <= 4 * space:
                continue
            if any(not h['dome'] and abs(h['x'] - dome['x']) < space and
                   abs(h['top'] - lower['rows'][4]) <= 5 * space for h in holds):
                continue
            for x, y, w, h, _ in small:
                cx = float(x + w / 2)
                if (abs(cx - dome['x']) > 0.5 * space or not 0.65 <= w / h <= 1.4
                        or not 0 <= y - lower['rows'][4] <= 3 * space):
                    continue
                # Both arms must start near the dot and continue below it.
                arms = [(a, b + height) for a, b, width, height, _ in small
                        if 0.7 * space <= abs(a + width / 2 - cx) <= 1.15 * space
                        and abs(b - y) <= 0.25 * space and height > 1.4 * width
                        and 0.45 * space < height < 0.95 * space and b + height > y + h]
                if len(arms) == 2 and (arms[0][0] < cx) != (arms[1][0] < cx):
                    extra.append(dict(x=cx, x0=round(cx - space), x1=round(cx + space), top=int(y),
                                      bottom=int(max(end for _, end in arms)), dome=False,
                                      dot=[int(x), int(y), int(x + w - 1), int(y + h - 1)]))
                    break
    return extra


def _bracket_dome(patch, space):
    """Separate a small dome from the horizontal line of a numbered ending."""
    rows = np.flatnonzero(patch.mean(axis=1) > 0.93)
    if not len(rows):
        return None
    # The bracket can slope by a few pixels across the dome.
    y = int(rows[-1]) + 1 + round(0.06 * space)
    if len(patch) - y < 0.6 * space:
        return None
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(patch[y:])
    for j in range(1, count):
        left, top, w, h, area = map(int, boxes[j])
        if (abs(left + w / 2 - patch.shape[1] / 2) <= 0.12 * w and top <= 0.14 * space
                and 1.2 * space <= w <= 2.3 * space and 0.55 * space <= h <= 1.3 * space
                and area < 0.52 * w * h):
            piece = labels[top:top + h, left:left + w] == j
            if _arc_shape(piece, hand=True, paired=True, clipped=True) is not None:
                return left, y + top, w, h
    return None


def _paired_dome(patch, space, row):
    """Use a lower fermata to check the two arms of a broken dome at the same chord."""
    center = patch.shape[1] // 2
    top = row - round(1.1 * space)
    arc = patch[top:row + round(0.22 * space)]
    # Look on both sides of the dot. A dynamic or a break in the ink can hide the crown.
    arms = []
    for side in (arc[:, :center][:, ::-1], arc[:, center:]):
        part = side[:, round(0.34 * space):round(0.96 * space)]
        if not part.size or not 0.14 < part.mean() < 0.66:
            return None
        y, x = np.nonzero(part)
        if not 0.7 * space <= y.max() <= 1.32 * space or np.ptp(x) < 0.28 * space:
            return None
        arms.append((int(y.min()), int(y.max())))
    if abs(arms[0][1] - arms[1][1]) > 0.32 * space:
        return None
    first = max(a for a, _ in arms)
    last = max(b for _, b in arms)
    if row - top - first <= 0.5 * space or last - first < 0.33 * space:
        return None
    inset = round(0.9 * space)
    return center - inset, top + first, 2 * inset, last - first + 1


def _obscured_domes(bare, stats, dots, staves, space, holds):
    """Look for a dot near the top line when another sign touches the arc."""
    extra = []
    for j in dots:
        x, y, w, h, mass = map(int, stats[j])
        if not (0.2 * space <= w <= 0.64 * space and 0.5 <= w / h <= 1.42 and mass >= 0.6 * w * h):
            continue
        cx, cy = x + w // 2, y + h // 2
        staff = next((s for s in staves if s['x0'] < cx < s['x1'] and 0 <= s['rows'][0] - cy < 1.5 * space), None)
        if not staff or any(abs(hd['x'] - cx) < space and abs(hd['bottom'] - cy) < space for hd in (*holds, *extra)):
            continue
        left, right = cx - round(1.18 * space), cx + round(1.18 * space)
        top = cy - round(1.8 * space)
        if left < 0 or top < 0 or right > bare.shape[1]:
            continue
        patch = bare[top:cy + round(0.32 * space), left:right]
        box = _bracket_dome(patch, space)
        if not box and any(not hd['dome'] and abs(hd['x'] - cx) < 1.35 * space
                           and staff['rows'][4] < hd['top'] <= staff.get('bottom', staff['rows'][4] + 4 * space)
                           for hd in holds):
            box = _paired_dome(patch, space, cy - top)
        if box:
            a, b, width, high = box
            extra.append(dict(x=left + a + width / 2, x0=left + a, x1=left + a + width,
                              top=top + b, bottom=max(top + b + high, y + h), dome=True,
                              dot=[x, y, x + w - 1, y + h - 1]))
    return extra


def _faint_domes(grey, stats, dots, staves, space, holds):
    """Check a faint dome above a staff that has an inverted fermata below it."""
    extra = []
    for cup in holds:
        if cup['dome']:
            continue
        for staff in staves:
            edge = staff['rows'][0]
            if not 0 <= cup['top'] - staff['rows'][4] <= 5 * space:
                continue
            if any(h['dome'] and abs(h['x'] - cup['x']) < space
                   and 0 <= edge - h['top'] <= 8 * space for h in (*holds, *extra)):
                continue
            for i in dots:
                a, b, w, h, area = map(int, stats[i])
                cx, cy = a + w // 2, b + h // 2
                if (abs(cx - cup['x']) > 0.7 * space or not 0 <= edge - cy <= 5 * space
                        or area < 0.6 * w * h or not 0.6 <= w / h <= 1.4):
                    continue
                left, top = max(0, cx - round(2 * space)), max(0, cy - round(2 * space))
                # A stem can touch one arm. Stop the crop at the middle of the dot.
                patch = grey[top:cy + 1, left:cx + round(2 * space)]
                count, labels, boxes, _ = cv2.connectedComponentsWithStats((patch < 180).astype(np.uint8))
                for j in range(1, count):
                    x, y, width, high, mass = map(int, boxes[j])
                    center = left + x + width / 2
                    if (abs(center - cx) > 0.1 * width or not 1.5 * space <= width <= 3.5 * space
                            or not 0.9 * space < high < 1.8 * space or mass > 0.5 * width * high):
                        continue
                    if _arc_shape(labels[y:y + high, x:x + width] == j, hand=True, paired=True) is None:
                        continue
                    if any(abs(r['x'] - center) < space and abs(r['top'] - top - y) < space for r in extra):
                        continue
                    extra.append(dict(x=center, x0=left + x, x1=left + x + width, top=top + y, bottom=b + h,
                                      dome=True, dot=[a, b, a + w - 1, b + h - 1]))
    return extra


def _pencil_domes(grey, stats, dots, staves, space, holds):
    """Find a thin pencil arc around a dark dot above the staff."""
    extra = []
    for i in dots:
        a, b, w, h, area = map(int, stats[i])
        if (not 0.2 * space < w < 0.75 * space or not 0.23 * space < h < 0.9 * space
                or not 0.6 < w / h < 1.4 or area < 0.5 * w * h):
            continue
        cx, cy = a + w // 2, b + h // 2
        if not any(s['x0'] < cx < s['x1'] and 0.65 * space < s['rows'][0] - cy < 4.5 * space for s in staves):
            continue
        if any(abs(r['x'] - cx) < space and abs(r['dot'][1] - b) < space for r in (*holds, *extra)):
            continue
        # Keep the tips of both arms. A large dot can extend below the arc.
        left, top = max(0, cx - round(2 * space)), max(0, cy - round(2.3 * space))
        patch = grey[top:cy + round(space), left:cx + round(2 * space)]
        ink = (patch < 232).astype(np.uint8)
        # Only close short horizontal gaps along the top of the arc.
        stroke = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, round(0.3 * space) | 1), np.uint8))
        count, labels, boxes, _ = cv2.connectedComponentsWithStats(stroke)
        for j in range(1, count):
            x, y, width, high, mass = map(int, boxes[j])
            center = left + x + width / 2
            if (not 1.4 * space < width < 3.3 * space or not 0.75 * space < high < 2.3 * space
                    or abs(center - cx) > 0.12 * width or not 0.48 < (cy - top - y) / high < 1.4
                    or mass > 0.3 * width * high):
                continue
            piece = labels[y:y + high, x:x + width] == j
            shade = patch[y:y + high, x:x + width][piece].mean()
            if shade < 60 or _arc_shape(piece, hand=True, clipped=True) is None:
                continue
            extra.append(dict(x=center, x0=left + x, x1=left + x + width, top=top + y,
                              bottom=max(b + h, top + y + high), dome=True, dot=[a, b, a + w - 1, b + h - 1]))
            break
    return extra


def _tall_domes(grey, staves, space, holds):
    """Check a tall pencil dome above the staff on a hand copy."""
    # A faint pencil arc can break into separate strokes on the binary page.
    if not any(h['dot'][3] - h['dot'][1] > 1.4 * (h['dot'][2] - h['dot'][0]) for h in holds):
        return []
    _, labels, boxes, _ = cv2.connectedComponentsWithStats((grey < 200).astype(np.uint8))
    x, y, w, h, area = boxes.T
    arcs = np.flatnonzero((w >= 1.25 * space) & (w < 2.2 * space) & (w <= h) & (w >= 0.6 * h)
                         & (h <= 2.7 * space) & (area < 0.3 * w * h))
    extra = []
    for i in arcs:
        a, b, width, high, _ = map(int, boxes[i])
        center = a + width / 2
        if any(abs(r['x'] - center) < space and abs(r['top'] - b) < space for r in holds):
            continue
        if not any(s['x0'] < center < s['x1'] and 0 <= s['rows'][0] - b - high <= 1.5 * space for s in staves):
            continue
        if _arc_shape(labels[b:b + high, a:a + width] == i, hand=True) is None:
            continue
        dots = np.flatnonzero((abs(x + w / 2 - center) < 0.12 * width)
                              & (abs(y + h / 2 - b - 0.6 * high) < 0.15 * high)
                              & (w >= 0.2 * space) & (w < 0.5 * space) & (w >= 0.5 * h) & (w <= h)
                              & (h < 0.7 * space) & (area >= 0.48 * w * h))
        if len(dots) == 1:
            dx, dy, dw, dh, _ = map(int, boxes[dots[0]])
            extra.append(dict(x=center, x0=a, x1=a + width, top=b, bottom=b + high, dome=True,
                              dot=[dx, dy, dx + dw - 1, dy + dh - 1]))
    return extra


def _highlight_holds(grey, bare, stats, staves, space, holds):
    """Separate black ink from a dark vertical highlight that covers the staff."""
    _, _, w, h, area = stats.T
    if not np.any((w > 1.25 * space) & (w < 3 * space) & (h > 2 * space) & (area > 0.6 * w * h)):
        return []
    extra = []
    # The removal of staff lines can also remove part of a dark stripe.
    for black in (bare & (grey < 40), (grey < 20).astype(np.uint8)):
        count, labels, boxes, _ = cv2.connectedComponentsWithStats(black)
        dots = [i for i in range(1, count) if 0.2 * space <= boxes[i, 2] <= 0.7 * space
                and 0.2 * space <= boxes[i, 3] <= 0.7 * space]
        extra.extend(_hand_holds(boxes, labels, staves, space, holds + extra, dots))
    return extra


def fermatas(layers: dict) -> list[dict]:
    """The fermatas of a page: [{'x', 'x0', 'x1', 'top', 'bottom', 'dome', 'dot'}], where 'dome' says whether the arc
    is open at its bottom, and 'top' and 'bottom' hold the arc and its dot ('dot': the dot's own box)."""
    if ARC is None:
        return []
    space = layers['space']
    bare = layers['bare'].astype(np.uint8)
    count, labels, stats, middles = cv2.connectedComponentsWithStats(bare, connectivity=8)
    dots = [number for number in range(1, count)
            if DOT[0] * space <= stats[number][2] <= DOT[1] * space and DOT[0] * space <= stats[number][3] <= 0.95 * space
            and stats[number][4] >= DOT[2] * stats[number][2] * stats[number][3]]
    staves = layers.get('staves', ())
    dome_dots = dots + _split_dots(stats, dots, staves, space)
    out = []
    cups = []
    for number in range(1, count):
        x, y, wide, high, area = (int(value) for value in stats[number][:5])
        shallow = high < ARC[2] * space
        narrow = wide < ARC[0] * space
        if not (1.2 * space <= wide <= ARC[1] * space and 0.70 * space <= high <= 2.5 * space
                and 1.1 <= wide / high <= ARC[5] and area <= 0.60 * wide * high):
            continue
        regular = not narrow and high <= ARC[3] * space and wide / high >= ARC[4] and area <= ARC[6] * wide * high
        piece = labels[y:y + high, x:x + wide] == number
        rows = np.nonzero(piece[:, int(wide * 0.4):max(int(wide * 0.4) + 1, int(wide * 0.6))].any(axis=1))[0]
        if not len(rows):
            continue
        dome = bool(rows.mean() < high / 2)
        # A small handwritten dome must sit directly above a staff.
        if narrow:
            if not dome or high < space or wide > 1.35 * high or area > 0.45 * wide * high:
                continue
            if not any(s['x0'] <= x <= s['x1'] and 0 <= s['rows'][0] - y - high <= space for s in staves):
                continue
        if dome and (split := _split_dome(bare, piece, x, y, dots, stats, staves, space)):
            out.append(split)
            continue
        if shallow and (dome or not regular):
            continue
        inner = _arc_shape(piece if dome else piece[::-1], hand=shallow, paired=shallow) if regular else None
        # A hand-drawn arc can tilt. A pencil stroke can cross the dome.
        # Require a centered dot and a staff directly below these less regular arcs.
        hand = dome and any(st['x0'] <= x + wide / 2 <= st['x1']
                            and 0 <= st['rows'][0] - (y + high) <= 4 * space
                            for st in layers.get('staves', ()))
        # A system cut can leave a dome and its dot at the end of the preceding strip.
        if dome and not hand and not narrow and any(
                0 <= s.get('bottom', 0) - y - high <= space for s in staves):
            staff = next((s for s in staves if s.get('top', 0) > y + high), None)
            hand = (staff is not None and 0 <= staff['rows'][0] - staff['top'] <= 2 * space
                    and staff['x0'] <= x + wide / 2 <= staff['x1'])
        # One arm of a hand-drawn cup can stop short of the dot.
        short_arm = (not dome and inner is None and regular and high >= space and area >= 0.25 * wide * high
                     and any(s['x0'] < x + wide / 2 < s['x1'] and 0.4 * space <= y - s['rows'][4] <= 2 * space
                             for s in staves))
        if short_arm:
            inner = _arc_shape(piece[::-1], hand=True, paired=True)
        if inner is None and (not hand or _arc_shape(piece, hand=True) is None):
            continue
        for dot in dome_dots if dome else dots:
            if narrow:
                _, _, w, h, mass = stats[dot]
                if mass < 0.6 * w * h or not 0.65 <= w / h <= 1.35:
                    continue
            beside = (middles[dot][0] - (x + wide / 2)) / wide
            under = ((middles[dot][1] - y) if dome else (y + high - 1 - middles[dot][1])) / high
            if under > 1.2 and stats[dot][2] < 0.10 * wide:
                continue
            if short_arm:
                _, _, w, h, mass = stats[dot]
                if (abs(beside) > 0.08 or not 0.8 <= under <= 1.2 or not 0.65 <= w / h <= 1.35
                        or mass < 0.6 * w * h):
                    continue
            printed = (inner is not None and stats[dot][3] <= DOT[1] * space
                       and abs(beside) <= DOT[3] and inner - DOT[4] <= under <= 1.0 + DOT[5] * space / high)
            if printed or (hand and abs(beside) <= 0.10 and 0.65 <= under <= 1.3
                           and (0.4 <= stats[dot][2] / stats[dot][3] <= 1.35
                                or _line_dot(labels, stats, dot, staves, space))):
                box = [int(stats[dot][0]), int(stats[dot][1]), int(stats[dot][0] + stats[dot][2] - 1), int(stats[dot][1] + stats[dot][3] - 1)]
                target = cups if shallow else out
                target.append({'x': x + wide / 2, 'x0': x, 'x1': x + wide, 'top': min(y, box[1]),
                               'bottom': max(y + high, box[3] + 1), 'dome': dome, 'dot': box})
                break
    out.extend(c for c in cups if _paired_cup(c, out, staves, space))
    out.extend(_repeated_holds(bare, staves, space, out))
    # A shallow arc below a staff pair can match a handwritten dome on the same pass.
    hand = _hand_holds(stats, labels, staves, space, out)
    shallow = {(c['x'], c['bottom']) for c in cups}
    for h in hand:
        if not h['dome'] and (h['x'], h['bottom']) in shallow:
            pair = any('system' in a and a['system'] == b.get('system')
                       and 0 <= h['top'] - b['rows'][4] <= 3 * space for a, b in zip(staves, staves[1:]))
            if pair and not _paired_cup(h, out + hand, staves, space):
                continue
        out.append(h)
    out.extend(_joined_holds(bare, staves, space, out))
    out.extend(_broken_cups(stats, dots, staves, space, out))
    if staves:
        out.extend(_obscured_domes(bare, stats, dots, staves, space, out))
    if out and staves and 'grey' in layers:
        out.extend(_tall_domes(layers['grey'], staves, space, out))
        out.extend(_highlight_holds(layers['grey'], bare, stats, staves, space, out))
        out.extend(_faint_domes(layers['grey'], stats, dots, staves, space, out))
    if staves and 'grey' in layers:
        out.extend(_pencil_domes(layers['grey'], stats, dots, staves, space, out))
    return out


def _arc_shape(piece: np.ndarray, hand: bool = False, paired: bool = False,
               clipped: bool = False) -> float | None:
    """Whether a piece of ink, set as a dome, has the shape of the arc of a fermata (see ARC): the inner edge of its
    middle as a share of its height, or None where it is no such arc."""
    high, wide = piece.shape
    inked = piece.any(axis=0)
    if inked.mean() < WHOLE[0]:
        return None
    tops = np.argmax(piece, axis=0).astype(float)
    lows = high - 1 - np.argmax(piece[::-1], axis=0).astype(float)
    runs = (np.diff(np.vstack([np.zeros((1, wide), bool), piece]).astype(np.int8), axis=0) == 1).sum(axis=0)
    # How thick the stroke is at the top of each column: its first run of ink.
    below = np.vstack([piece, np.zeros((1, wide), bool)])
    thick = np.array([np.argmin(below[int(top):, column]) for column, top in enumerate(tops)], float)

    def part(begin: float, end: float) -> np.ndarray:
        columns = np.zeros(wide, bool)
        columns[int(wide * begin):max(int(wide * begin) + 1, int(round(wide * end)))] = True
        return columns & inked

    middle = part(0.2, 0.8)
    if not middle.any() or (runs[middle] == 1).sum() < (0.85 if hand else WHOLE[1]) * (int(round(wide * 0.8)) - int(wide * 0.2)):
        return None
    top = tops[inked].min()
    # When a bracket cuts across the crown, the highest row can extend across the whole center.
    peak = inked & (tops == top)
    apex = np.flatnonzero(peak).mean() if clipped else np.argmax(peak)
    if not APEX[0] <= float(apex) / max(1, wide - 1) <= APEX[1]:
        return None
    drops = []
    for share in (ENDS[0], 1 - ENDS[0], QUARTERS[0], 1 - QUARTERS[0]):
        columns = part(max(0.0, share - 0.04), min(1.0, share + 0.04))
        if not columns.any():
            return None
        drops.append((tops[columns].mean() - top) / high)
    minimum, difference = (0.17, 0.48) if hand else ENDS[1:]
    if min(drops[:2]) < minimum or abs(drops[0] - drops[1]) > difference or max(drops[2:]) > QUARTERS[1]:
        return None
    for columns in (part(0.0, ARMS[0]), part(1 - ARMS[0], 1.0)):
        if not columns.any() or (lows[columns].max() + 1) / high < (0.55 if paired else ARMS[1]):
            return None
    columns = part(0.3, 0.7)
    if not columns.any():
        return None
    return float(np.median((tops + thick)[columns])) / high


def on_fermata(head: dict, found: list[dict], space: float) -> bool:
    """Whether the middle of a head lies in a fermata."""
    return any(one['x0'] - REACH * space <= head['cx'] <= one['x1'] + REACH * space
               and one['top'] - REACH * space <= head['cy'] <= one['bottom'] + REACH * space for one in found)


def _final_chord(bars: list[dict]) -> list[dict]:
    """Get the last chord if the staff ends without a rest."""
    if not bars or bars[-1].get('rests'):
        return []
    events = bars[-1]['notes']
    if not events:
        return []
    onset = max(n['onset'] for n in events)
    chord = [n for n in events if n['onset'] == onset]
    if any(n.get('rest') or n.get('tie_start') or 'x' not in n for n in chord):
        return []
    return chord


def complete_holds(staves: list[dict], staff_bars: dict, staff_holds: dict) -> None:
    """Apply a shared fermata to the notes that end together."""
    for i, holds in staff_holds.items():
        staff = staves[i]
        space = (staff['rows'][4] - staff['rows'][0]) / 4
        system = [j for j, s in enumerate(staves) if s.get('system') == staff.get('system')]
        bars = staff_bars.get(i, ())
        for hold in holds:
            x = hold['x']
            if any(h is not hold and abs(h['x'] - x) <= 1.2 * space for h in holds):
                continue
            # Adjacent pitches can have displaced heads. Use the time of the marked note.
            near = [(b, n) for b in bars for n in b['notes'] if n.get('fermata')
                    and not n.get('rest') and abs(n['x'] - x) <= 1.2 * space]
            if not near:
                continue
            bar, seed = min(near, key=lambda pair: abs(pair[1]['x'] - x))
            notes = [n for n in bar['notes'] if not n.get('rest')]
            # A whole note under a wide melody note can lie closer to the center of the dome.
            if len(system) == 1 and hold['dome'] and seed.get('voice') == 2 and seed['length'] == 4:
                melody = [n for n in notes if n.get('voice') == 1 and n['length'] == 2
                          and n['onset'] == seed['onset'] + 2 and abs(n['x'] - x) <= 0.75 * space
                          and abs(n['x'] - seed['x']) <= 0.75 * space]
                if len(melody) == 1:
                    melody[0]['fermata'] = True
            chord = [n for n in notes if n['onset'] == seed['onset'] and abs(n['x'] - x) <= 1.6 * space]
            release = max(n['onset'] + n['length'] for n in chord)
            for n in chord:
                # When one voice moves under a held note, the fermata belongs on its last note.
                last = [m for m in notes if m['voice'] == n['voice'] and m['onset'] == n['onset'] + n['length']
                        and m['onset'] + m['length'] == release]
                if n['onset'] + n['length'] < release and last:
                    n['fermata'] = False
                    for m in last:
                        m['fermata'] = True
                else:
                    n['fermata'] = True
            # A single dome can mark a shared cadence on two staves.
            if len(system) != 2 or system[0] != i or not hold['dome'] or bar is not bars[-1]:
                continue
            lower = system[1]
            if any(abs(h['x'] - x) <= 2 * space for h in staff_holds.get(lower, ())):
                continue
            upper_notes = _final_chord(bars)
            lower_notes = _final_chord(staff_bars.get(lower, ()))
            if not upper_notes or not lower_notes or seed not in upper_notes:
                continue
            duration = max(n['length'] for n in upper_notes)
            if duration < 2 or duration != max(n['length'] for n in lower_notes):
                continue
            if all(abs(n['x'] - x) <= 1.5 * space for n in upper_notes + lower_notes):
                for n in lower_notes:
                    n['fermata'] = True
