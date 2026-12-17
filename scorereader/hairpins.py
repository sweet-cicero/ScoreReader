"""Read crescendo and diminuendo hairpins above and below the staves."""
from __future__ import annotations

import cv2
import numpy as np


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
    if abs(ends[0].mean() - ends[1].mean()) > tilt * spread:
        return None

    # A slur or beam has no gap between two thin strokes at the open end.
    opened = x > 0.5 if left < right else x < 0.5
    runs = np.count_nonzero(piece[1:] & ~piece[:-1], axis=0) + piece[0]
    if np.mean((runs[opened] == 2) & keep[opened]) < 0.61:
        return None
    middle = (basis @ ends).mean(axis=1).round().astype(int).clip(0, height - 1)
    if np.mean(piece[middle[opened], np.flatnonzero(opened)]) > 0.17:
        return None
    if width < 3.6 * space and (keep.mean() < 0.81 or width < 2.1 * height):
        return None
    if np.median(piece.sum(axis=0)[opened]) > 0.91 * space:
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
    ink = layers['ink'].astype(np.uint8)
    rows = _scan_rows(ink, staves, space)
    if not rows.size:
        return []
    found = _detect(ink[rows], space, rows)
    if 'grey' in layers:
        # Keep the full span of a pencil wedge if the ink mask found only part of it.
        grey = layers['grey']
        smooth = cv2.GaussianBlur(grey, (5, 5), 1.4)
        for item in _pencil(grey, smooth, space, staves):
            found = [m for m in found if not _overlap(m, item, space)]
            found.append(item)
        pale = (smooth < 237).astype(np.uint8)
        _scan_rows(pale, staves, space)
        for item in _detect(pale[rows], space, rows):
            if not any(_overlap(m, item, space) for m in found):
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
    if not -0.68 * space <= tip <= width + 0.68 * space:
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
    density = piece[center[outer].round().astype(int).clip(0, height - 1), x[outer]].mean()
    support = hit[inside].mean(axis=0)
    coverage = len(matched) / span
    if density > 0.20 or support.min() < 0.48:
        return None
    if support.min() >= 0.93 or (support.min() > 0.85 and opening > 2.8 * space and coverage > 0.45):
        if coverage < 0.27 or density > 0.11:
            return None
    else:
        # A broken arm needs a continuous opposite arm and ink at both ends.
        if span < 3.8 * space or support.max() < 0.98 or tilt > 0.5 or coverage < 0.18:
            return None
        if span < 6 * space:
            if opening > 1.35 * space or span < 8:
                return None
            if min(block.mean(axis=0).min() for block in np.array_split(hit[inside], 8)) < 0.2:
                return None
        elif span < 0.88 * width or tilt > 0.2:
            return None
        if hit[inside & (fraction < 0.14)].mean() < 0.8 or hit[inside & (fraction > 0.90)].mean() < 0.70:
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
        if valid.mean() < 0.86:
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
        if np.abs(np.diff(opening)).sum() > 1.8 * abs(change):
            continue
        outer = patch[:, :w // 2] if change < 0 else patch[:, w // 2:]
        center = round(np.median(mid))
        if np.mean(outer[center]) <= 0.12:
            found.append(dict(mark='crescendo' if change > 0 else 'diminuendo',
                              x=float(x), x2=float(x + w - 1), y=float(rows[y + center])))
    return found
