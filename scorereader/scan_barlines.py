"""Find faint barlines and short double barlines on adjacent staves."""
from __future__ import annotations

import cv2
import numpy as np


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


def add_paired_bars(layers: dict, bars: dict[int, list[float]]) -> None:
    """Require the position and the stroke pattern to agree on both staves."""
    staves = layers['staves']
    for staff in staves:
        staff['double_barlines'] = []
    for i, (upper, lower) in enumerate(zip(staves, staves[1:])):
        if upper['system'] != lower['system']:
            continue
        space = (upper['space'] + lower['space']) / 2
        matches = []
        if 'grey' in layers:
            a = _light(layers['grey'], upper, True)
            b = _light(layers['grey'], lower, False)
            matches = [(x, y, da and db) for x, u, da in a for y, v, db in b
                       if abs(x - y) < 0.55 * space and max(u, v) > 135]
        top, full_top = _doubles(layers['ink'], upper, True)
        bottom, full_bottom = _doubles(layers['ink'], lower, False)
        # The reader already has the full barlines. Keep their style without adding a new edge.
        for x in full_top:
            for y in full_bottom:
                if abs(x - y) < 0.65 * space:
                    upper['double_barlines'].append(x)
                    lower['double_barlines'].append(y)
        doubles = [(x, y, True) for x in top for y in bottom if abs(x - y) < 0.65 * space]
        # The two sides of a breve can look like two short double barlines.
        if len(doubles) >= 2 and all(b[0] - a[0] > 7 * space for a, b in zip(doubles, doubles[1:])):
            matches.extend(doubles)
        for x, y, double in matches:
            for j, cx in ((i, x), (i + 1, y)):
                if all(abs(cx - edge) >= 0.9 * space for edge in bars[j]):
                    bars[j].append(cx)
                if double:
                    staves[j]['double_barlines'].append(cx)
