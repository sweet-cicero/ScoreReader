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
    for _ in range(2):
        ends = np.linalg.lstsq(basis[keep], edges[keep], rcond=None)[0]
        error = np.abs((basis @ ends) - edges).max(axis=1)
        keep = columns & (error < max(1.5, 0.13 * space))
        if keep.mean() < 0.70:
            return None
    left, right = ends[:, 1] - ends[:, 0]
    spread = abs(right - left)
    if not (-0.12 * space <= min(left, right) <= 0.4 * space and 0.34 * space < spread < 4.4 * space):
        return None
    if abs(ends[0].mean() - ends[1].mean()) > 0.35 * spread:
        return None

    # A slur or beam has no gap between two thin strokes at the open end.
    opened = x > 0.5 if left < right else x < 0.5
    runs = np.count_nonzero(piece[1:] & ~piece[:-1], axis=0) + piece[0]
    if np.mean((runs[opened] == 2) & keep[opened]) < 0.64:
        return None
    if np.median(piece.sum(axis=0)[opened]) > 0.55 * space:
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
    ink = ink[rows]
    if not ink.size:
        return []
    # Suppress stems before closing short breaks in thin strokes.
    stem = np.ones((max(3, int(0.47 * space) | 1), 1), np.uint8)
    ink -= cv2.morphologyEx(ink, cv2.MORPH_OPEN, stem)
    gap = np.ones((max(3, int(0.13 * space) | 1), max(3, int(0.23 * space) | 1)), np.uint8)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, gap)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    widths, heights = stats[1:, 2], stats[1:, 3]
    # Short, steep wedges over a single note are accents.
    candidates = ((widths >= 2.1 * space) & (heights >= 0.45 * space) &
                  (heights <= 5 * space) & (widths > 1.7 * heights))
    found = []
    for label in np.flatnonzero(candidates) + 1:
        x, y, w, h = map(int, stats[label, :4])
        box = np.s_[y:y + h, x:x + w]
        piece = (labels[box] == label) & (ink[box] > 0)
        shape = _shape(piece, space)
        if shape:
            mark, center = shape
            cy = float(rows[y + round(center)])
            found.append({'mark': mark, 'x': float(x), 'x2': float(x + w - 1), 'y': cy})
    return found
