"""Read dynamic letters and words from the ink outside the staff lines."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .dynamics import LEVELS, WORDS


@lru_cache(maxsize=1)
def _templates() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(Path(__file__).with_name('dynamic_templates.npz'), allow_pickle=False) as data:
        return data['names'], data['ratios'], data['features'].astype(np.float32) / 700, data['limits']


def _feature(crop: np.ndarray) -> np.ndarray:
    """Normalize a tight ink box for variations in the font size and the print density."""
    image = cv2.resize(crop.astype(np.float32), (32, 20), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (5, 5), 0.95)
    image -= image.mean()
    return image.ravel() / max(0.01, np.linalg.norm(image))


def _boxes(ink: np.ndarray, space: float, staves: list[dict], *, separate: bool = False):
    # Join adjacent letters in a mark. Vertical dilation would join a descender to the next staff.
    radius = 0 if separate else max(1, round(0.22 * space))
    joined = ink if separate else cv2.dilate(ink, np.ones((1, 2 * radius + 1), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        x += radius
        width -= 2 * radius
        if not (0.60 * space <= height <= 3.8 * space and 0.45 * space <= width <= 11 * space
                and 0.42 <= width / height <= 8):
            continue
        cx, cy = x + width / 2, y + height / 2
        if not _near_staff(cx, cy, space, staves):
            continue
        crop = ink[y:y + height, x:x + width]
        if 0.10 <= cv2.countNonZero(crop) / crop.size <= 0.72:
            # A straight slash has no crossbar or curved foot.
            if width <= 1.1 * height and crop.sum(axis=1).max() < 1.30 * crop.sum() / height:
                continue
            yield cx, cy, width, height, _feature(crop)


def _parenthesis_pairs(ink: np.ndarray, space: float):
    """Find pairs of narrow strokes that curve away from each other."""
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    left, right = [], []
    for x, y, w, h in map(cv2.boundingRect, contours):
        if not 0.12 < w / h < 0.50 or not max(8, 0.75 * space) <= h <= 3.6 * space:
            continue
        crop = ink[y:y + h, x:x + w]
        if not 0.12 < cv2.countNonZero(crop) / crop.size < 0.76:
            continue
        profile = (crop @ np.arange(w)) / np.maximum(1, crop.sum(axis=1)) / w
        top = profile[:h // 4].mean()
        bottom = profile[-(h // 4):].mean()
        center = profile[h // 3:2 * h // 3].mean()
        if min(top, bottom) - center > 0.15:
            left.append((x + w, y, h))
        if center - max(top, bottom) > 0.15:
            right.append((x, y, h))
    for x, y, h in left:
        for x2, y2, h2 in right:
            if abs(y2 - y) > 0.22 * h or abs(h - h2) > 0.20 * h or not 0.75 * h < x2 - x < 7 * h:
                continue
            top, bottom = min(y, y2), max(y + h, y2 + h2)
            yield (x + x2) // 2, (top + bottom) // 2, x2 - x + round(0.58 * (bottom - top)), bottom - top


@lru_cache(maxsize=1)
def _parenthesis_templates() -> tuple:
    with np.load(Path(__file__).with_name('dynamic_templates.npz'), allow_pickle=False) as data:
        return tuple(zip(data['labels'].tolist(), data['aspects'], data['samples']))


def _parenthesized(ink: np.ndarray, space: float, staves: list[dict]):
    """Read typewritten marks. Include nonmusical text in the comparison to reject similar words."""
    for x, y, w, h in _parenthesis_pairs(ink, space):
        if not _near_staff(x, y, space, staves):
            continue
        dx, dy = round(w / 2 + 0.27 * h), round(0.80 * h)
        crop = ink[max(0, y - dy):y + dy, max(0, x - dx):x + dx]
        patch = cv2.GaussianBlur(crop * 255, (5, 5), h * 0.04)
        score, mark = 0.0, ''
        for label, aspect, sample in _parenthesis_templates():
            if abs(np.log(aspect * h / w)) > 0.28:
                continue
            for scale in (0.94, 1.0, 1.06):
                width = round(scale * w)
                height = round(width / aspect)
                if height > patch.shape[0] or width > patch.shape[1]:
                    continue
                glyph = cv2.resize(sample, (width, height), interpolation=cv2.INTER_AREA)
                glyph = cv2.GaussianBlur(glyph, (5, 5), h * 0.04)
                value = cv2.minMaxLoc(cv2.matchTemplate(patch, glyph, cv2.TM_CCOEFF_NORMED))[1]
                if value > score:
                    score, mark = value, label
        if score >= 0.72 and (mark in LEVELS or mark in WORDS):
            yield x, y, w, h, score, mark


def _near_staff(x: float, y: float, space: float, staves: list[dict]) -> bool:
    distance = min((abs(y - staff['rows'][2]) for staff in staves
                    if staff['x0'] - space <= x <= staff['x1'] + space), default=float('inf'))
    return 2.35 * space <= distance <= 12 * space


def _repeat_parentheses(ink: np.ndarray, space: float, staves: list[dict], seeds: list[tuple]) -> list[dict]:
    """Recover a mark when a staff line or a stem touches one of its parentheses."""
    found = [{'x': x, 'y': y, 'mark': mark} for x, y, _, _, _, mark in seeds]
    if not seeds:
        return found
    scale = min(1.0, 15 / np.median([row[3] for row in seeds]))
    page = cv2.resize(ink * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    candidates = []
    for mark in sorted({row[5] for row in seeds}):
        matches = sorted((row for row in seeds if row[5] == mark), key=lambda row: -row[4])
        # Two samples cover different print densities. New matches cannot seed another search.
        for x, y, w, h, _, _ in matches[:2]:
            cx, cy = round(x * scale), round(y * scale)
            dx, dy = round(w * scale / 2), round(h * scale / 2)
            if cx < dx or cy < dy or min(dx, dy) < 3:
                continue
            patch = page[cy - dy:cy + dy, cx - dx:cx + dx]
            scores = cv2.matchTemplate(page, patch, cv2.TM_CCOEFF_NORMED)
            limit = 0.71 if len(mark) == 1 else 0.65
            if len(matches) >= 2:
                limit -= 0.025
            peaks = (scores >= limit) & (scores == cv2.dilate(scores, np.ones((9, 9), np.uint8)))
            for top, left in np.argwhere(peaks):
                px, py = round((left + dx) / scale), round((top + dy) / scale)
                if not _near_staff(px, py, space, staves):
                    continue
                if mark == 'p' and scores[top, left] < 0.71:
                    # A weak match can come from the last letters of (Rit). Require a closed bowl.
                    a, b = round(0.45 * h), h // 2
                    crop = ink[max(0, py - b):py + b, max(0, px - a):px + a]
                    holes, _ = cv2.findContours(1 - crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not any(0 < x and 0 < y and x + dx < crop.shape[1] and y + dy < crop.shape[0]
                               and min(dx, dy) > 0.14 * h for x, y, dx, dy in map(cv2.boundingRect, holes)):
                        continue
                candidates.append((float(scores[top, left]), px, py, w, h, mark))
    # The parentheses alone can give both (p) and (f) a high score at the same location.
    for _, px, py, w, h, mark in sorted(candidates, reverse=True):
        if not any(abs(px - m['x']) < 0.45 * w and abs(py - m['y']) < 0.65 * h for m in found):
            found.append({'x': px, 'y': py, 'mark': mark})
    return found


def _word_start(ink: np.ndarray, x: float, y: float, width: float, space: float) -> bool:
    """An italic f at the start of a word can stand apart from the next letter."""
    right = round(x + width / 2)
    half = round(0.45 * space)
    band = ink[max(0, round(y) - half):round(y) + half, right:right + round(1.1 * space)]
    return np.count_nonzero(band.sum(axis=0) > 0.20 * space) > 0.22 * space


def _unruled_marks(ink: np.ndarray, space: float, staves: list[dict]):
    """Check letters that touch a long staff line, barline, or note stem."""
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, round(2.5 * space)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((round(3.2 * space), 1), np.uint8))
    rules = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    clean = ink & ~rules
    boxes = [(x, y, w, h, f) for separate in (False, True)
             for x, y, w, h, f in _boxes(clean, space, staves, separate=separate)
             if 1.4 * space < h < 3.4 * space and 0.55 < w / h < 3.8]
    if not boxes:
        return
    names, ratios, features, _ = _templates()
    _, _, widths, heights, vectors = zip(*boxes)
    aspects = np.divide(widths, heights)
    scores = cv2.gemm(np.stack(vectors), features, 1, None, 0, flags=cv2.GEMM_2_T)
    scores -= 0.21 * np.abs(np.log(aspects[:, None] / ratios))
    matches = []
    for i, j in enumerate(scores.argmax(axis=1)):
        if scores[i, j] >= 0.72 and names[j] in ('p', 'pp', 'ppp', 'mp', 'mf', 'f', 'ff', 'fff'):
            x, y, w, h, _ = boxes[i]
            matches.append((x, y, w, h, str(names[j]), scores[i, j]))
    for x, y, w, h, mark, score in sorted(matches, key=lambda m: (-len(m[4]), -m[5])):
        if score < 0.75:
            continue
        # A fermata or a barline can touch the final letter of a pp symbol.
        if mark == 'p' and score > 0.79:
            other = [m for m in matches if m[4] == 'p' and 0.62 * w < abs(m[0] - x) < 1.18 * w
                     and abs(m[1] - y) < 0.28 * h and abs(m[3] - h) < 0.33 * h]
            if other:
                neighbor = max(other, key=lambda m: m[5])
                w += abs(neighbor[0] - x)
                x, mark = (x + neighbor[0]) / 2, 'pp'
        # Single lyric letters can have the same shape but are typically narrower.
        if len(mark) == 1 and (min(w, h) < 1.55 * space or score < 0.87):
            continue
        if w < 0.85 * len(mark) * space or (mark == 'pp' and w < 2.3 * space):
            continue
        if mark == 'pp':
            # In the lyric "up", only the second letter extends below the baseline.
            left = clean[round(y + 0.5 * space):round(y + 0.8 * space), round(x - w / 2):round(x - 0.1 * w)]
            if not left.size or left.mean() < 0.06:
                continue
        if mark != 'f' or not _word_start(ink, x, y, w, space):
            yield x, y, w, mark


def detect(layers: dict, staves: list[dict]) -> list[dict]:
    """Return each dynamic mark and its center in clean page coordinates."""
    if not staves:
        return []
    ink, space = layers['ink'], layers['space']
    seeds = list(_parenthesized(ink, space, staves))
    found = _repeat_parentheses(ink, space, staves, seeds)
    boxes = list(_boxes(ink, space, staves))
    if boxes:
        names, ratios, features, limits = _templates()
        xs, ys, widths, heights, vectors = zip(*boxes)
        aspects = np.divide(widths, heights)
        # Retain the aspect ratio separately. A stretched single p can resemble a pair of letters.
        scores = cv2.gemm(np.stack(vectors), features, 1, None, 0, flags=cv2.GEMM_2_T)
        scores -= 0.32 * np.abs(np.log(np.asarray(aspects)[:, None] / ratios))
        for i, j in enumerate(scores.argmax(axis=1)):
            if scores[i, j] < limits[j]:
                continue
            if names[j] == 'f' and _word_start(ink, xs[i], ys[i], widths[i], space):
                continue
            if not any(abs(m['x'] - xs[i]) < space and abs(m['y'] - ys[i]) < space for m in found):
                found.append({'x': xs[i], 'y': ys[i], 'mark': str(names[j])})
    for x, y, w, mark in _unruled_marks(ink, space, staves):
        if not any(abs(m['x'] - x) < max(space, w / 2) and abs(m['y'] - y) < space for m in found):
            found.append({'x': x, 'y': y, 'mark': mark})
    return found
