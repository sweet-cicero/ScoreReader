"""Read crescendo and diminuendo hairpins above and below the staves."""
from __future__ import annotations

import cv2
import numpy as np

from .staves import ink_mask


def _shape(piece: np.ndarray, space: float) -> tuple[str, float] | None:
    """Fit both outer edges of a hairpin. Return its direction and center row."""
    height, width = piece.shape
    x = np.linspace(0, 1, width)
    columns = piece.any(axis=0)
    # Omit the rounded caps. The inner edges merge near the point.
    keep = columns & (x > 0.025) & (x < 0.975)
    if keep.sum() < 0.72 * width:
        return None
    edges = np.column_stack((piece.argmax(axis=0), height - 1 - piece[::-1].argmax(axis=0)))
    basis = np.column_stack((1 - x, x))
    # A bar line or slur can cross one arm. Fit again without the crossing.
    for iteration in range(3):
        ends = np.linalg.lstsq(basis[keep], edges[keep], rcond=None)[0]
        error = np.abs((basis @ ends) - edges).max(axis=1)
        keep = columns & (error < max(1.5, 0.17 * space))
        if iteration == 0:
            # A crossing can pull the first fit away from the two arms.
            keep |= columns & (error < np.quantile(error[columns], 0.8))
        elif keep.mean() < 0.60:
            return None
    left, right = ends[:, 1] - ends[:, 0]
    spread = abs(right - left)
    if not (-0.12 * space <= min(left, right) <= 0.70 * space and 0.34 * space < spread < 4.4 * space):
        return None
    tilt = 0.53 if width > 5 * space and keep.mean() > 0.90 else 0.40
    if tilt > 0.40 and error[keep].mean() > 0.035 * space:
        tilt = 0.40
    if abs(ends[0].mean() - ends[1].mean()) > tilt * spread:
        return None

    # A slur or beam has no gap between two thin strokes at the open end.
    opened = x > 0.5 if left < right else x < 0.5
    runs = np.count_nonzero(piece[1:] & ~piece[:-1], axis=0) + piece[0]
    if np.mean((runs[opened] == 2) & keep[opened]) < 0.61:
        return None
    # A slur can meet a thick beam above a pair of eighth notes.
    if width < 5 * space:
        arms = piece[:, opened & (runs == 2)].T
        changes = np.diff(np.pad(arms.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        widths = (np.where(changes == -1)[1] - np.where(changes == 1)[1]).reshape(-1, 2)
        thin, thick = sorted(np.median(widths, axis=0))
        if thick >= 0.32 * space and thick > 2.5 * thin:
            return None
    middle = (basis @ ends).mean(axis=1).round().astype(int).clip(0, height - 1)
    if np.mean(piece[middle[opened], np.flatnonzero(opened)]) > 0.17:
        return None
    # A short slur and a lyric hyphen can join near the narrow end.
    edge = x > 0.90 if left < right else x < 0.10
    if width < 5 * space and not np.any((runs == 2) & edge) and error[keep].mean() > 0.04 * space:
        return None
    if width < 3.6 * space and (keep.mean() < 0.81 or width < 2.1 * height):
        return None
    if width > 5 * space and np.mean(runs == 2) > 0.90:
        # Two ties can start close together. Their separation grows faster toward the notes.
        gap = edges[:, 1] - edges[:, 0]
        quarters = [np.median(g) for g in np.array_split(gap, 4)]
        if quarters[0] + quarters[3] - quarters[1] - quarters[2] > 0.28 * space:
            return None
    if np.median(piece.sum(axis=0)[opened]) > 0.91 * space:
        return None
    return ('crescendo' if left < right else 'diminuendo', float(ends.mean()))


def _uneven(piece: np.ndarray, space: float) -> tuple[str, float] | None:
    """Check the shared span of two straight strokes with unequal lengths."""
    height, width = piece.shape
    runs = np.count_nonzero(piece[1:] & ~piece[:-1], axis=0) + piece[0]
    paired = np.flatnonzero(runs == 2)
    if len(paired) < 0.5 * width or runs.max() > 2 or len(paired) < 0.95 * (paired[-1] - paired[0] + 1):
        return None
    if min(paired[0], width - 1 - paired[-1]) < 0.04 * width:
        return None
    # A thin remnant of a staff line can meet a much thicker slur.
    boundaries = np.nonzero(np.diff(piece[:, paired].T, axis=1, prepend=False, append=False))[1]
    strokes = boundaries.reshape(-1, 2, 2)
    thickness = np.median(strokes[:, :, 1] - strokes[:, :, 0], axis=0)
    if thickness.min() < 0.4 * thickness.max():
        return None
    x = np.linspace(0, 1, width)
    basis = np.column_stack((1 - x, x))
    edges = np.column_stack((piece.argmax(axis=0), height - 1 - piece[::-1].argmax(axis=0)))
    ends = np.linalg.lstsq(basis[paired], edges[paired], rcond=None)[0]
    left, right = ends[:, 1] - ends[:, 0]
    spread = abs(right - left)
    if not (0 <= min(left, right) < 0.60 * space and space < spread < 2.5 * space):
        return None
    if abs(ends[0].mean() - ends[1].mean()) > 0.65 * spread:
        return None
    # The longer arm must continue along the fitted line beyond the shorter arm.
    error = np.abs(basis @ ends - edges)
    if error[paired].mean() > 0.030 * space or error.min(axis=1).mean() > 0.040 * space:
        return None
    return ('crescendo' if left < right else 'diminuendo', float(ends.mean()))


def _scan_rows(ink: np.ndarray, staves: list[dict], space: float) -> np.ndarray:
    """Remove the staff lines and join marks that cross a system cut."""
    keep = np.ones(ink.shape[0], dtype=bool)
    previous = None
    for staff in staves:
        top = max(0, int(staff['rows'][0] - 0.1 * space))
        bottom = int(staff['rows'][-1] + 0.1 * space) + 1
        ink[top:bottom] = 0
        # page._cuts keeps three extra rows on each side of a system cut.
        start = staff.get('top')
        if previous is not None and start is not None and start > previous:
            keep[max(0, previous - 3):start + 3] = False
        previous = staff.get('bottom')
    return np.flatnonzero(keep)


def detect(layers: dict, staves: list[dict]) -> list[dict]:
    """Find the left end, center row, right end, and direction of each hairpin."""
    if not staves:
        return []
    space = float(layers['space'])
    # The blot filter can cut a hairpin where it crosses a large time signature.
    # Use the original dark strokes before the filter removes the digit.
    grey = layers.get('grey')
    ink = ink_mask(grey) if grey is not None else layers['ink'].astype(np.uint8)
    rows = _scan_rows(ink, staves, space)
    if not rows.size:
        return []
    found = _detect(ink[rows], space, rows)
    if grey is not None:
        # Keep the full span of a pencil wedge if the ink mask found only part of it.
        smooth = cv2.GaussianBlur(grey, (5, 5), 1.4)
        for item in _pencil(grey, smooth, space, staves):
            found = [m for m in found if not _overlap(m, item, space)]
            found.append(item)
        pale = (smooth < 237).astype(np.uint8)
        _scan_rows(pale, staves, space)
        for item in _detect(pale[rows], space, rows):
            if not any(_overlap(m, item, space) for m in found):
                found.append(item)
    for item in _paired(ink[rows], space, rows):
        conflicts = [m for m in found if _overlap(m, item, 1.1 * space)]
        if not conflicts:
            found.append(item)
        elif all(old['mark'] == item['mark'] and item['x2'] - item['x'] > old['x2'] - old['x'] + space
                 and item['x'] <= old['x'] + space and item['x2'] >= old['x2'] - space for old in conflicts):
            for old in conflicts:
                found.remove(old)
            found.append(item)
    return found


def _overlap(first: dict, second: dict, distance: float) -> bool:
    return (abs(first['y'] - second['y']) < distance
            and min(first['x2'], second['x2']) > max(first['x'], second['x']))


def _detect(ink: np.ndarray, space: float, rows: np.ndarray) -> list[dict]:
    if not ink.size:
        return []
    # Suppress stems before closing short breaks in thin strokes.
    stem = np.ones((max(3, int(1.1 * space) | 1), 1), np.uint8)
    ink -= cv2.morphologyEx(ink, cv2.MORPH_OPEN, stem)
    gap = np.ones((max(3, int(0.12 * space) | 1), max(3, int(0.18 * space) | 1)), np.uint8)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, gap)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    widths, heights = stats[1:, 2], stats[1:, 3]
    # Short, steep wedges over a single note are accents.
    candidates = ((widths >= 2.1 * space) & (heights >= 0.45 * space) &
                  (heights <= 5 * space) & (widths > 1.5 * heights))
    found = []
    unresolved = []
    for label in np.flatnonzero(candidates) + 1:
        x, y, w, h = map(int, stats[label, :4])
        box = np.s_[y:y + h, x:x + w]
        piece = (labels[box] == label) & (ink[box] > 0)
        shape = _shape(piece, space)
        if not shape and w > 5 * space:
            shape = _uneven(piece, space)
        if shape:
            mark, center = shape
            cy = float(rows[y + round(center)])
            found.append({'mark': mark, 'x': float(x), 'x2': float(x + w - 1), 'y': cy})
        elif w > 3.1 * space:
            unresolved.append((x, y, w, h))
    # Prefer an isolated wedge over two strokes from separate symbols.
    margin = round(1.5 * space)
    for x, y, w, h in unresolved:
        top = max(0, y - margin)
        fit = _crossed(ink[top:y + h + margin, x:x + w], space)
        if fit:
            left, right, center, mark = fit
            item = dict(mark=mark, x=float(x + left), x2=float(x + right), y=float(rows[top + round(center)]))
            if not any(_overlap(m, item, 1.2 * space) for m in found):
                found.append(item)
            # An outward and an inward wedge can share a slur.
            if mark == 'diminuendo' and left > 6 * space:
                other = _crossed(ink[top:y + h + margin, x:x + round(left)], space)
                if other and other[3] == 'crescendo':
                    a, b, cy, name = other
                    item = dict(mark=name, x=float(x + a), x2=float(x + b), y=float(rows[top + round(cy)]))
                    if not any(_overlap(m, item, 1.2 * space) for m in found):
                        found.append(item)
    return found


def _fit_arms(piece: np.ndarray, space: float) -> tuple | None:
    """Fit two strokes even if a slur crosses an arm or a stem divides the wedge."""
    width = piece.shape[1]
    columns, edges = np.nonzero(np.diff(piece.T, axis=1, prepend=np.uint8(0), append=np.uint8(0)))
    top, bottom = edges[::2], edges[1::2]
    x = columns[::2]
    thin = bottom - top < 0.55 * space
    pairs = np.flatnonzero((x[:-1] == x[1:]) & thin[:-1] & thin[1:]
                           & (bottom[1:] - top[:-1] < 4.6 * space) & (top[1:] - bottom[:-1] > 0.08 * space))
    if len(pairs) < 0.20 * width:
        return None
    x = x[pairs].astype(float)
    mid = (top + bottom) / 2
    y = np.column_stack((mid[pairs], mid[pairs + 1]))

    # Test a fixed sample of column pairs. The largest group of matching strokes determines the initial fit.
    sample = np.linspace(0, len(x) - 1, min(len(x), 32)).round().astype(int)
    i, j = np.triu_indices(len(sample), 1)
    i, j = sample[i], sample[j]
    valid = x[j] - x[i] > 0.10 * width
    i, j = i[valid], j[valid]
    slopes = (y[j] - y[i]) / (x[j] - x[i])[:, None]
    gap = slopes[:, 1] - slopes[:, 0]
    # One arm of a long engraving can be horizontal.
    tilt = 1.05 if width > 30 * space else 0.78
    valid = (abs(gap) > 0.28 * space / width) & (abs(gap) < 1) & (abs(slopes.sum(axis=1)) < tilt * abs(gap))
    i, slopes, gap = i[valid], slopes[valid], gap[valid]
    tip = x[i] - (y[i, 1] - y[i, 0]) / gap
    end = np.where(gap > 0, width, 0)
    valid = (tip > -0.8 * space) & (tip < width + 0.8 * space) & (abs(tip - end) > 0.68 * width)
    i, slopes = i[valid], slopes[valid]
    if not len(i):
        return None
    delta = x[sample] - x[i, None]
    errors = np.maximum(abs(delta * slopes[:, 0, None] + y[i, 0, None] - y[sample, 0]),
                        abs(delta * slopes[:, 1, None] + y[i, 1, None] - y[sample, 1]))
    best = np.argmax((errors < 0.08 * space).sum(axis=1))
    fit = np.vstack([y[i[best]] - x[i[best]] * slopes[best], slopes[best]])
    basis = np.column_stack((np.ones_like(x), x))
    for _ in range(3):
        keep = np.abs(basis @ fit - y).max(axis=1) < 0.08 * space
        if keep.sum() < 0.07 * width:
            return None
        fit = np.linalg.lstsq(basis[keep], y[keep], rcond=None)[0]
    return fit, x[keep]


def _crossed(piece: np.ndarray, space: float) -> tuple | None:
    """Follow the fitted strokes to the open end. Reject slurs and gaps between unrelated symbols."""
    result = _fit_arms(piece, space)
    if result is None:
        return None
    fit, matched = result
    height, width = piece.shape
    slope = fit[1, 1] - fit[1, 0]
    if abs(slope) < 0.017:
        return None
    tip = (fit[0, 0] - fit[0, 1]) / slope
    allowance = space if width > 15 * space else 0.68 * space
    if not -allowance <= tip <= width + allowance:
        return None
    x = np.arange(width)
    lines = x[:, None] * fit[1] + fit[0]
    margin = round(0.12 * space)
    expanded = cv2.dilate(piece, np.ones((2 * margin + 1, 1), np.uint8))
    hit = expanded[lines.round().astype(int).clip(0, height - 1), x[:, None]].astype(bool)
    hit &= (lines >= 0) & (lines < height)
    direction = 1 if slope > 0 else -1
    end = matched[-1] if slope > 0 else matched[0]
    farther = np.flatnonzero(hit.all(axis=1) & ((x - end) * direction > 0))[::direction]
    gaps = np.flatnonzero(abs(np.diff(np.r_[end, farther])) > 0.5 * space)
    if gaps.size:
        farther = farther[:gaps[0]]
    if farther.size:
        end = farther[-1]
    tip = np.clip(tip, 0, width - 1)
    span = abs(end - tip)
    opening = span * abs(slope)
    tilt = abs(fit[1].sum() / slope)
    if span < 3.1 * space or not 0.67 * space < opening < 4.6 * space:
        return None
    if tilt > (1.05 if span > 20 * space else 0.77):
        return None

    fraction = (x - tip) / (end - tip)
    inside = (fraction >= 0) & (fraction <= 1)
    outer = inside & (fraction > 0.5)
    center = lines.mean(axis=1)
    center_ink = piece[center.round().astype(int).clip(0, height - 1), x]
    density = center_ink[outer].mean()
    support = hit[inside].mean(axis=0)
    coverage = len(matched) / span
    # A lyric extension and part of a slur can give one horizontal edge.
    if tilt > 0.77 and (coverage < 0.50 or span < 0.85 * width):
        return None
    # A slur can connect a wedge to a second mark. Two slurs can also appear to meet.
    # Require ink at the actual tip when both ends lie inside a larger component.
    inset = min(tip, width - 1 - tip, end, width - 1 - end)
    if inset > space and (coverage < 0.70 or span < 8 * space):
        narrow = inside & (abs(x - tip) < 0.25 * space)
        if (span <= 4 * space or tilt >= 0.48 or opening <= 1.4 * space or coverage <= 0.35
                or support.max() <= 0.99 or support.min() <= 0.90):
            return None
        if density >= 0.10 and (opening <= 2 * space or support.min() <= 0.99 or density >= 0.45):
            return None
        if not narrow.any() or center_ink[narrow].mean() <= 0.75:
            return None
        if (hit[inside & (fraction < 0.1)].mean(axis=0).min() <= 0.85
                or hit[inside & (fraction > 0.2)].mean(axis=0).min() <= 0.95):
            return None
        return min(tip, end), max(tip, end), np.median(center[inside]), 'crescendo' if slope > 0 else 'diminuendo'
    if density > 0.50 or support.min() < 0.48:
        return None
    if span < 12 * space:
        # Two slurs can approach the system margin without joining at the apparent tip.
        if opening > 1.5 * space:
            near = inside & (fraction <= max(0.16, 1 / span))
            mid = int(np.clip(round(center[round(tip)]), 0, height - 1))
            radius = round(0.6 * space)
            band = piece[max(0, mid - radius):mid + radius + 1, near] > 0
            runs = np.count_nonzero(band[1:] & ~band[:-1], axis=0) + band[0]
            if np.mean(runs >= 2) > 0.8:
                return None
        # Two slurs can appear to meet inside a larger component.
        if span < 8 * space and min(tip, width - 1 - tip) > 0.40 * space:
            return None
        if opening < 2 * space and support.max() < 0.995:
            return None
        if 1.1 * space < opening < 2 * space and tilt > 0.50:
            return None
    if support.min() >= 0.93 or (support.min() > 0.85 and opening > 2.8 * space and coverage > 0.45):
        # A slur between the arms can cover the center of a wide hairpin.
        crossed = opening > 2 * space and support.min() > 0.97 and span > 10 * space
        if coverage < (0.45 if opening > 1.5 * space and not crossed else 0.27):
            return None
        if density > 0.11 and not crossed:
            return None
    else:
        # A broken arm needs a continuous opposite arm and ink at both ends.
        if span < 3.8 * space or support.max() < 0.98 or tilt > 0.5 or coverage < 0.20:
            return None
        if span < 6 * space:
            if opening > 1.35 * space or span < 8:
                return None
            if min(block.mean(axis=0).min() for block in np.array_split(hit[inside], 8)) < 0.2:
                return None
        elif span < 0.88 * width or tilt > 0.2:
            return None
        # Text beside a ruled line can imitate one broken arm. Check each stroke at the opening.
        if hit[inside & (fraction < 0.14)].mean() < 0.8:
            return None
        if hit[inside & (fraction > 0.75)].mean(axis=0).min() < 0.70:
            return None
    return min(tip, end), max(tip, end), np.median(center[inside]), 'crescendo' if slope > 0 else 'diminuendo'


def _pencil(grey: np.ndarray, smooth: np.ndarray, space: float, staves: list[dict]) -> list[dict]:
    """Read long, irregular pencil wedges across dark printed slurs and stems."""
    pale = ((smooth < 240) & (cv2.erode(grey, np.ones((5, 5), np.uint8)) > 55)).astype(np.uint8)
    rows = _scan_rows(pale, staves, space)
    pale = cv2.morphologyEx(pale[rows], cv2.MORPH_OPEN, np.ones((2, 3), np.uint8))
    gap = np.ones((round(2.7 * space) | 1, round(2.4 * space) | 1), np.uint8)
    joined = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, gap)
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    found = []
    for x, y, w, h, _ in stats[1:]:
        if w < 12 * space or not 2.8 * space <= h <= 7 * space or w < 4 * h:
            continue
        patch = pale[y:y + h, x:x + w] > 0
        valid = patch.any(axis=0)
        if valid.mean() < 0.86 or patch.mean() < 0.09:
            continue
        # A curved slur can span the box, but it seldom puts ink on both sides of the center.
        paired = patch[:h // 2].any(axis=0) & patch[h // 2:].any(axis=0)
        if paired.mean() < 0.45:
            continue
        # A pencil stroke can have several edges. Use the outer rows in each section.
        edges = np.column_stack((patch.argmax(axis=0), h - 1 - patch[::-1].argmax(axis=0)))
        bands = []
        for section, keep in zip(np.array_split(edges, 6), np.array_split(valid, 6)):
            if keep.any():
                bands.append((np.percentile(section[keep, 0], 15), np.percentile(section[keep, 1], 85)))
        if len(bands) < 6:
            continue
        bounds = np.asarray(bands, dtype=int)
        opening = bounds[:, 1] - bounds[:, 0]
        mid = bounds.mean(axis=1)
        change = opening[-1] - opening[0]
        if abs(change) < 1.7 * space or np.ptp(mid) > 1.4 * space:
            continue
        if opening.min() > 2.1 * space or opening.max() < 2.7 * space:
            continue
        if np.max(np.abs(np.diff(opening))) > 0.9 * abs(change):
            continue
        if np.abs(np.diff(opening)).sum() > 1.8 * abs(change):
            continue
        outer = patch[:, :w // 2] if change < 0 else patch[:, w // 2:]
        center = round(np.median(mid))
        if np.mean(outer[center]) <= 0.12:
            found.append(dict(mark='crescendo' if change > 0 else 'diminuendo',
                              x=float(x), x2=float(x + w - 1), y=float(rows[y + center])))
    return found


def _paired(ink: np.ndarray, space: float, rows: np.ndarray) -> list[dict]:
    """Find paired strokes that a meter digit or a bar line divides into separate components."""
    vertical = np.ones((round(0.52 * space) | 1, 1), np.uint8)
    horizontal = np.ones((1, max(3, round(0.45 * space) | 1)), np.uint8)
    thin = ink - cv2.morphologyEx(ink, cv2.MORPH_OPEN, vertical)
    strokes = cv2.morphologyEx(thin, cv2.MORPH_OPEN, horizontal)
    columns, edges = np.nonzero(np.diff(strokes.T, axis=1, prepend=np.uint8(0), append=np.uint8(0)))
    x = columns[::2]
    y = (edges[::2] + edges[1::2]) / 2
    gap = np.diff(y)
    adjacent = (x[:-1] == x[1:]) & (gap < 2 * space) & (gap > 0.08 * space)
    x = x[:-1][adjacent]
    if len(x) < space:
        return []
    mid = ((y[:-1] + y[1:]) / 2)[adjacent]
    gap = gap[adjacent]

    # A horizontal hairpin has a constant center row and a linear opening.
    counts = np.bincount(mid.round().astype(int), minlength=len(ink)).astype(np.float32)
    counts = np.convolve(counts, np.ones(round(0.14 * space) | 1, np.float32), mode='same')
    high = cv2.dilate(counts, np.ones((round(0.28 * space) | 1, 1), np.uint8)).ravel()
    peaks = np.flatnonzero((counts > 1.5 * space) & (counts == high))
    found = []
    last = -space
    for peak in peaks:
        if peak - last < 0.09 * space:
            continue
        last = peak
        center = np.median(mid[abs(mid - peak) < 0.16 * space])
        band = np.flatnonzero(abs(mid - center) < 0.15 * space)
        for group in np.split(band, np.flatnonzero(np.diff(x[band]) > 5.8 * space) + 1):
            if len(group) < 1.5 * space:
                continue
            pair = _trace_pair(ink, strokes, space, center, x[group], mid[group], gap[group])
            pairs = [pair] if pair else []
            if not pairs:
                # A nearby digit can supply an unrelated pair. Split the band at shorter gaps.
                cuts = np.flatnonzero(np.diff(x[group]) > 2.8 * space) + 1
                if cuts.size:
                    for part in np.split(group, cuts):
                        if len(part) >= 1.5 * space:
                            pair = _trace_pair(ink, strokes, space, center, x[part], mid[part], gap[part])
                            if pair:
                                pairs.append(pair)
            for left, right, mark in pairs:
                found.append(dict(mark=mark, x=float(left), x2=float(right), y=float(rows[round(center)])))
    return found


def _trace_pair(ink: np.ndarray, strokes: np.ndarray, space: float, center: float,
                x: np.ndarray, mid: np.ndarray, gap: np.ndarray) -> tuple | None:
    """Fit the opening of a hairpin. Follow the ink to the last visible point of the narrow end."""
    basis = np.column_stack((np.ones(len(x)), x))
    keep = np.ones(len(x), dtype=bool)
    for _ in range(3):
        offset, slope = np.linalg.lstsq(basis[keep], gap[keep], rcond=None)[0]
        error = abs(offset + slope * x - gap)
        keep = error < max(1.5, 0.10 * space)
        if keep.sum() < 0.42 * len(x):
            return None
    x = x[keep]
    if len(x) < 1.5 * space or not 0.003 < abs(slope) < 0.47:
        return None
    direction = 1 if slope > 0 else -1
    near, end = (x[0], x[-1]) if slope > 0 else (x[-1], x[0])
    tip = -offset / slope
    span = (end - tip) * direction
    opening = abs(slope) * span
    if not 3 * space < span < 120 * space or not 0.55 * space < opening < 1.95 * space:
        return None
    if len(x) < 0.30 * span or error[keep].mean() > 0.040 * space or np.std(mid[keep]) > 0.065 * space:
        return None

    # Some engravings leave the narrow end open. Other engravings print both strokes through a meter digit.
    band = ink[max(0, round(center - 0.25 * space)):round(center + 0.25 * space) + 1]
    search = np.arange(near, round(tip - direction * min(4 * space, 0.20 * span)), -direction)
    search = search[(search >= 0) & (search < ink.shape[1])]
    visible = search[band[:, search].any(axis=0)]
    breaks = np.flatnonzero(abs(np.diff(np.r_[near, visible])) > 0.40 * space)
    if breaks.size:
        visible = visible[:breaks[0]]
    if visible.size:
        near = visible[-1]
    width = abs(end - near) + 1
    if width < 3 * space or not 0.60 * span < width < 1.13 * span or abs(offset + slope * near) > 0.65 * space:
        return None
    if len(x) < (0.77 if opening > 1.10 * space else 0.48) * width:
        return None
    if width < 0.8 * span and len(x) < 0.76 * width:
        return None

    # A slur often continues past the apparent open end.
    radius = max(1, round(0.09 * space))
    offsets = np.arange(-radius, radius + 1)[:, None, None]

    def support(columns: np.ndarray) -> np.ndarray:
        lines = center + np.array([-1, 1])[:, None] * (offset + slope * columns) / 2
        y = (lines.round().astype(int) + offsets).clip(0, len(strokes) - 1)
        return strokes[y, columns].any(axis=0).mean(axis=1)

    beyond = np.arange(end + direction * round(0.18 * space), end + direction * round(0.72 * space), direction)
    beyond = beyond[(beyond >= 0) & (beyond < strokes.shape[1])]
    if beyond.size:
        more = support(beyond)
        if more.min() > 0.35 or (more.max() > 0.5 and (opening > 1.1 * space or np.std(mid[keep]) > 0.03 * space)):
            return None
    columns = np.arange(near, end + direction, direction)
    if strokes[round(center), columns[width // 2:]].mean() > 0.32:
        return None
    hit = support(columns)
    if hit.min() < 0.7 or hit.mean() < 0.8:
        return None
    return min(near, end), max(near, end), 'crescendo' if slope > 0 else 'diminuendo'
