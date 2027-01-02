"""Read dynamic letters and words from the ink outside the staff lines."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .dynamics import LEVELS, WORDS, word_mark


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


def _scores(vectors, aspects, features, ratios):
    # Retain the aspect ratio separately. A stretched single p can resemble a pair of letters.
    scores = cv2.gemm(np.stack(vectors), features, 1, None, 0, flags=cv2.GEMM_2_T)
    scores -= 0.32 * np.abs(np.log(np.asarray(aspects)[:, None] / ratios))
    return scores


def is_fortissimo(crop: np.ndarray) -> bool:
    """Check a possible navigation sign against the same templates as the dynamic letters."""
    names, ratios, features, limits = _templates()
    h, w = crop.shape
    scores = _scores([_feature(crop)], [w / h], features, ratios)[0]
    best = scores.argmax()
    return bool(names[best] == 'ff' and scores[best] >= limits[best])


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
            if mark == 'f':
                # A parenthesized verse number 7 has no crossbar across the stem.
                radius = round(0.32 * h)
                middle = ink[y - round(0.22 * h):y + round(0.16 * h), x - radius:x + radius]
                if middle.sum(axis=1).max() < 0.22 * h:
                    continue
            if mark == 'p':
                # A section letter A has two separate feet. A lowercase p has one descender.
                radius = round(0.32 * h)
                feet = ink[y + round(0.32 * h):y + round(0.47 * h), x - radius:x + radius]
                if (feet[:, :radius // 2].any() and feet[:, -radius // 2:].any()
                        and not feet[:, round(0.8 * radius):round(1.2 * radius)].any()):
                    continue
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


def _slanted_p(crop: np.ndarray) -> bool:
    """The foot of an engraved p stands to the left of the bowl."""
    h = crop.shape[0]
    top = np.nonzero(crop[:round(0.35 * h)])[1]
    foot = np.nonzero(crop[round(0.65 * h):])[1]
    return bool(top.size and foot.size and np.median(top) - np.median(foot) > 0.24 * h)


def _without_rules(ink: np.ndarray, space: float) -> np.ndarray:
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, round(2.5 * space)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((round(3.2 * space), 1), np.uint8))
    rules = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    return ink & ~rules


@lru_cache(maxsize=1)
def _compact_templates():
    with np.load(Path(__file__).with_name('dynamic_templates.npz'), allow_pickle=False) as data:
        return data['compact_names'], data['compact_ratios'], data['compact_features'].astype(np.float32) / 700


def _compact_marks(ink: np.ndarray, space: float, boxes: list[tuple]):
    """Read heavy typewriter letters and groups of handwritten p letters with open bowls."""
    boxes = [b for b in boxes if 0.76 * space < b[2] < 4.7 * space and 0.74 * space < b[3] < 2.15 * space]
    if not boxes:
        return
    labels, ratios, features = _compact_templates()
    scores = cv2.gemm(np.stack([b[4] for b in boxes]), features, 1, None, 0, flags=cv2.GEMM_2_T)
    aspects = np.array([b[2] / b[3] for b in boxes])
    scores -= 0.23 * np.abs(np.log(aspects[:, None] / ratios))
    prefixes, single, repeated = [], [], []
    for (x, y, w, h, _), row in zip(boxes, scores):
        j = row.argmax()
        score, mark = row[j], str(labels[j])
        if score < 0.57:
            continue
        left, top = round(x - w / 2), round(y - h / 2)
        crop = ink[top:top + h, left:left + w]
        point = x, y, w, mark
        if mark in ('pp', 'ppp'):
            if score > 0.73 and w > 1.15 * len(mark) * space and h > 1.45 * space and crop.mean() > 0.36:
                repeated.append(point)
        elif mark == 'p':
            if w < 1.55 * space and crop.mean() > 0.47:
                single.append((score, point))
        elif w > 1.80 * space and h > 1.1 * space:
            # The lyric "of" has a gap in the first letter. A dark m has three strokes here.
            density = crop[:int(0.62 * h), :int(0.43 * w)].mean()
            if ((mark == 'mp' and score > 0.80 and density > 0.68)
                    or (mark == 'mf' and score > 0.86 and density > 0.52)):
                prefixes.append(point)
    yield from prefixes
    # A staff line can cover the foot of a p. Require an example of the type on the same row.
    for score, point in single:
        if any(abs(y - point[1]) < 0.65 * space for _, y, _, _ in prefixes) or (prefixes and score > 0.86):
            yield point
    if len(repeated) > 1:
        yield from repeated


def _paired_bowls(ink: np.ndarray, box: tuple) -> bool:
    """A large time signature can hide the stem of the first p. The two bowls stay visible."""
    x, y, w, h, _ = box
    left, top = round(x - w / 2), round(y - h / 2)
    crop = ink[top:top + h, left:left + w]
    contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    bowls = []
    for contour in contours:
        x, y, dx, dy = cv2.boundingRect(contour)
        area = cv2.contourArea(contour, oriented=True)
        if y < 0.20 * h and 0.35 * h < dy < 0.70 * h and 0.12 * w < dx < 0.32 * w and area > 0.025 * w * h:
            bowls.append((x + dx / 2, y + dy / 2, area))
    if len(bowls) != 2:
        return False
    (a, b, area), (x, y, other) = bowls
    return (0.35 * w < abs(x - a) < 0.60 * w and abs(y - b) < 0.10 * h
            and min(area, other) >= 0.65 * max(area, other))


@lru_cache(maxsize=1)
def _upright_templates():
    """Model the short, upright letters that fit between a slur and a staff line."""
    m = [[(0, 1), (2, 11), (3, 4), (7, 0), (11, 2), (14, 9),
          (15, 4), (21, 1), (25, 3), (28, 11)]]
    p = [[(1, 1), (3, 19)], [(2, 3), (8, 0), (15, 2), (16, 7), (11, 10), (3, 10)]]
    f = [[(12, 0), (7, 1), (3, 6), (2, 28)], [(-7, 18), (12, 17)]]
    broad = [[(4, 0), (1, 5), (1, 14), (4, 21), (-1, 24)], [(-15, 16), (2, 14), (17, 14)]]
    straight = [[(12, 0), (6, 1), (2, 5), (2, 31), (0, 31)], [(-8, 22), (11, 21)]]
    letters = [('p', p), ('f', f), ('f', broad), ('f', straight)]
    arc = [[(0, 0), (1, 10), (2, 4), (7, 1), (13, 3), (15, 7), (20, 1), (24, 0), (29, 3), (31, 10)]]
    for gap in (32, 38, 43):
        short = [[(x, round(0.82 * y)) for x, y in path] for path in p]
        letters.append(('mp', arc + [[(x + gap, y) for x, y in path] for path in short]))
        letters.append(('mp', m + [[(x + gap, y) for x, y in path] for path in p]))
        for rise in (6, 11, 16):
            letters.append(('mf', m + [[(x + gap + 4, y - rise) for x, y in path] for path in straight]))
    templates = []
    for name, paths in letters:
        for width in (3, 5):
            for lean in (-0.14, 0.08):
                image = np.zeros((80, 120), np.uint8)
                for path in paths:
                    pts = np.int32([(round(x + 22 + lean * y), y + 25) for x, y in path])
                    cv2.polylines(image, [pts], False, 1, width)
                x, y, w, h = cv2.boundingRect(image)
                templates.append((name, w / h, _feature(image[y:y + h, x:x + w])))
    return tuple(np.array(a) for a in zip(*templates))


def _upright_marks(ink: np.ndarray, space: float, staves: list[dict], boxes: list[tuple]):
    candidates = []
    for x, y, w, h, feature in boxes:
        if not (space <= w < 7 * space and 0.95 * space < h < 2.5 * space):
            continue
        top = next((t['rows'][0] for t in staves if 0.35 * space < t['rows'][0] - y < 2.05 * space), None)
        if top is None:
            continue
        if w > 4 * space:
            # A short piece of the top line can stay on the foot of a handwritten p.
            if y + h / 2 < top - 0.15 * space:
                continue
            left, start = round(x - w / 2), round(y - h / 2)
            band = ink[start:round(top - 0.18 * space), left:left + w]
            a, b, w, h = cv2.boundingRect(band)
            if not (2.2 * space < w < 4 * space and space < h < 1.7 * space):
                continue
            feature = _feature(band[b:b + h, a:a + w])
            x, y = left + a + w / 2, start + b + h / 2
        candidates.append((x, y, w, h, feature))
    if not candidates:
        return
    names, ratios, features = _upright_templates()
    scores = cv2.gemm(np.stack([b[4] for b in candidates]), features, 1, None, 0, flags=cv2.GEMM_2_T)
    aspects = np.array([w / h for _, _, w, h, _ in candidates])
    scores -= 0.14 * np.abs(np.log(aspects[:, None] / ratios))
    for (x, y, w, h, _), row in zip(candidates, scores):
        j = row.argmax()
        mark = str(names[j])
        if len(mark) == 1:
            if row[j] < 0.82 or w > 2.4 * space or (mark == 'f' and h < 1.45 * space):
                continue
        elif w < 2.25 * space or row[j] < 0.68:
            continue
        yield x, y, w, mark


@lru_cache(maxsize=1)
def _double_f_templates():
    """Model a heavy crossbar and a pair of hooks at a cropped page edge."""
    top = [(6, 16), (4, 12), (5, 7), (13, 1), (13, 6)]
    bar = [(-1, 19), (3, 17), (14, 16)]
    foot = [(5, 15), (9, 22), (10, 26), (6, 30), (0, 29), (7, 27)]
    hook = [(13, 0), (10, 10), (7, 16), (3, 18), (0, 16)]
    templates = []
    for paths in ((top, bar, foot), (hook,)):
        for gap in (13, 16, 18):
            for weight in (3, 5):
                ink = np.zeros((50, 64), np.uint8)
                for dx in (0, gap):
                    for line in paths:
                        cv2.polylines(ink, [np.int32(line) + (dx + 7, 6)], False, 1, weight)
                x, y, w, h = cv2.boundingRect(ink)
                templates.append((len(paths) == 1, w / h, _feature(ink[y:y + h, x:x + w])))
    return tuple(np.array(a) for a in zip(*templates))


def _double_f(boxes: list[tuple], space: float, first_top: float):
    clipped, ratios, features = _double_f_templates()
    for x, y, w, h, vector in boxes:
        if 1.2 * space < h < 1.9 * space and 0.6 * space < first_top - y < 1.3 * space:
            valid = clipped
        elif 2.6 * space < h < 3.6 * space and 0.9 < w / h < 1.45:
            valid = ~clipped
        else:
            continue
        scores = features @ vector - 0.2 * np.abs(np.log(w / h / ratios))
        if scores[valid].max() > 0.79:
            yield x, y, w


def _touching_pp(ink: np.ndarray, space: float, staves: list[dict], boxes: list[tuple]):
    """Find the bowls and feet of pp when adjacent ink joins the letters."""
    for x, y, w, h, _ in boxes:
        if not (3.1 * space < w < 5 * space and 1.7 * space < h < 3 * space):
            continue
        if not any(0.9 * space < staff['rows'][0] - y < 2.2 * space for staff in staves):
            continue
        left, top = round(x - w / 2), round(y - h / 2)
        crop = ink[top:top + h, left:left + w]
        contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        bowls = sorted(cv2.boundingRect(c) for c in contours if cv2.contourArea(c, oriented=True) > 0.19 * space**2)
        if len(bowls) != 2:
            continue
        (a, b, dx, dy), (u, v, du, dv) = bowls
        gap = u - a
        if not (space < gap < 1.5 * space and abs(v - b) < 0.15 * space
                and 0.38 * gap < min(dx, du) <= max(dx, du) < 0.68 * gap
                and 0.48 * gap < min(dy, dv) <= max(dy, dv) < 0.8 * gap):
            continue
        if not (1.1 * gap < h - b < 1.7 * gap and a >= 0.55 * gap):
            continue
        feet = crop[round(b + 1.05 * gap):]
        if all(feet[:, round(k - 0.56 * gap):k].mean() > 0.35 for k in (a, u)):
            yield left + a + gap / 2, top + h - 0.84 * gap, gap * 2.6, 'pp'


def _unruled_marks(ink: np.ndarray, space: float, staves: list[dict]):
    """Check letters that touch a long staff line, barline, or note stem."""
    clean = _without_rules(ink, space)
    joined = list(_boxes(clean, space, staves))
    yield from _compact_marks(clean, space, joined)
    yield from _touching_pp(clean, space, staves, joined)
    yield from _upright_marks(clean, space, staves, joined)
    boxes = [(x, y, w, h, f) for group in (joined, _boxes(clean, space, staves, separate=True))
             for x, y, w, h, f in group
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
        if scores[i, j] >= 0.70 and names[j] in ('p', 'pp', 'ppp', 'mp', 'mf', 'f', 'ff', 'fff'):
            x, y, w, h, _ = boxes[i]
            matches.append((x, y, w, h, str(names[j]), scores[i, j]))
    for x, y, w, h, mark, score in sorted(matches, key=lambda m: (-len(m[4]), -m[5])):
        if mark == 'f' and score > 0.71 and h > 1.90 * space and w > 1.4 * space:
            # The italic f can extend under a small m without touching the m.
            edge = round(x - 0.2 * w)
            prefix = _small_m(clean, edge, round(y - h / 2), space, tall=h > 2.45 * space)
            if prefix:
                left, right = edge - prefix, x + w / 2
                yield (left + right) / 2, y, right - left, 'mf'
                continue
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
        if mark in ('p', 'mp'):
            right = round(x + w / 2)
            left = round(x - w / 2) if mark == 'p' else round(x)
            crop = clean[round(y - h / 2):round(y + h / 2), left:right]
            if not _slanted_p(crop) and score < 0.85:
                continue
        # Single lyric letters can have the same shape but are typically narrower.
        if len(mark) == 1 and (min(w, h) < 1.50 * space or score < (0.77 if mark == 'p' else 0.87)):
            continue
        if w < 0.85 * len(mark) * space or (mark == 'pp' and w < 2.3 * space):
            continue
        if mark == 'p' and score < 0.90 and _word_start(clean, x, y, w, space):
            continue
        if mark == 'ppp':
            # In the lyric "peo", only the first letter has a descender.
            feet = clean[round(y + 0.30 * h):round(y + h / 2), round(x - w / 2):round(x + w / 2)]
            if any(not part.any() for part in np.array_split(feet, 3, axis=1)):
                continue
        if mark == 'mp' and _paired_bowls(clean, (x, y, w, h, None)):
            mark = 'pp'
        elif mark == 'pp':
            # In the lyric "up", only the second letter extends below the baseline.
            left = clean[round(y + 0.5 * space):round(y + 0.8 * space), round(x - w / 2):round(x - 0.1 * w)]
            if not left.size or left.mean() < 0.06:
                continue
        # A mark can follow an instruction such as "unis." but rarely has text on both sides.
        if (mark in ('p', 'pp', 'ppp') and _word_start(clean, x, y, w, space)
                and _word_start(clean[:, ::-1], clean.shape[1] - x, y, w, space)):
            continue
        if mark == 'mp':
            # The letters "ap" in "adapted" can look like mp. Exclude text but keep thin brackets.
            band = clean[round(y - 0.45 * space):round(y + 0.45 * space)]
            left, right = round(x - w / 2), round(x + w / 2)
            if all(np.count_nonzero(region.any(axis=0)) > 0.52 * space for region in (
                    band[:, max(0, left - round(space)):left], band[:, right:right + round(space)])):
                continue
        if mark != 'f' or score > 0.92 or not _word_start(ink, x, y, w, space):
            yield x, y, w, mark


@lru_cache(maxsize=1)
def _pen_templates():
    with np.load(Path(__file__).with_name('dynamic_templates.npz'), allow_pickle=False) as data:
        return data['hand_names'], data['hand_ratios'], data['hand_features'].astype(np.float32) / 700


def _pen_shape(mark: str, crop: np.ndarray, space: float) -> bool:
    """Check for enclosed ink gaps. A lyric such as "of" has a loop at the left."""
    h, w = crop.shape
    contours, _ = cv2.findContours(1 - crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    loops = [(x + a / 2) / w for x, y, a, b in map(cv2.boundingRect, contours)
             if 0 < x and x + a < w and 0 < y and y + b < h and min(a, b) > 0.16 * space]
    if mark == 'mp':
        # The m has no bowl. Small enclosed shapes in a lyric such as "ap" can touch the edge of a stroke.
        contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, _, a, b = cv2.boundingRect(contour)
            if x + a / 2 < 0.45 * w and min(a, b) > 0.20 * space and cv2.contourArea(contour, oriented=True) > 0:
                return False
        return any(x > 0.60 for x in loops)
    if mark == 'dim.':
        # A following hyphen can turn the lyric "di" into a long box.
        _, _, _, height = cv2.boundingRect(crop[:, -w // 3:])
        # A separate stroke for the i distinguishes dim. from the last letters of "wonders".
        gap = crop[:, round(0.22 * w):round(0.43 * w)]
        return (len(loops) == 1 and loops[0] < 0.30 and w > 1.8 * h and height > 0.35 * h
                and np.count_nonzero(~gap.any(axis=0)) >= 0.08 * space)
    # A scan blot can have the outline of ff. Its solid center is wider than either crossbar.
    if mark == 'ff' and cv2.distanceTransform(crop, cv2.DIST_L2, 3).max() > 0.8 * space:
        return False
    if mark == 'mf' and (crop.mean() > 0.45 or crop.shape[1] > 4.4 * space):
        return False
    if mark == 'f':
        # Reject shadows at the edge of a scan. The crossbar extends to both sides of the stem.
        rows = crop[h // 3:2 * h // 3]
        if crop[:h // 4].mean() > 0.42 or (rows.sum(axis=1).max() < 0.55 * w and crop.mean() > 0.30):
            return False
    return not loops


def _pencil_f(ink: np.ndarray, space: float, staves: list[dict]):
    """A final forte can stand outside the barline, at the height of the staff."""
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for x, y, w, h in map(cv2.boundingRect, contours):
        if not 1.8 * space < h < 4.2 * space or not 0.32 < w / h < 0.98:
            continue
        cx, cy = x + w / 2, y + h / 2
        outside = any(0 < cx - staff['x1'] < 2.75 * space and abs(cy - staff['rows'][2]) < 7 * space
                      for staff in staves)
        if not outside and not _near_staff(cx, cy, space, staves):
            continue
        crop = ink[y:y + h, x:x + w]
        if not 0.06 < cv2.countNonZero(crop) / crop.size < 0.25:
            continue
        # The stem curves right at the top. The crossbar extends to both sides of the stem.
        top, bottom = int(0.27 * h), int(0.78 * h)
        cross = top + int(crop[top:bottom].sum(axis=1).argmax())
        row = np.flatnonzero(crop[cross])
        if len(row) < 0.60 * w or cross < 0.45 * h:
            continue
        center = (crop @ np.arange(w)) / np.maximum(1, crop.sum(axis=1))
        stem = np.median(center[int(0.18 * h):int(0.30 * h)])
        foot = np.median(center[int(0.80 * h):int(0.95 * h)])
        if not 0.22 * w < stem < 0.72 * w or abs(stem - foot) > 0.27 * w:
            continue
        if center[:int(0.12 * h)].max() < stem + 0.18 * w or center[int(0.18 * h):int(0.95 * h)].std() > 0.13 * w:
            continue
        if row[0] > stem - 0.12 * w or row[-1] < stem + 0.20 * w:
            continue
        # The next letter can have a low baseline. Include the bottom of the f in the check.
        band = ink[round(cy - 0.35 * space):round(cy + 0.92 * space), x + w:x + w + round(0.6 * space)]
        if _word_start(ink, cx, cy, w, space) or np.count_nonzero(band.sum(axis=0) > 0.18 * space) > 0.18 * space:
            continue
        if not outside and _word_start(ink[:, ::-1], ink.shape[1] - cx, cy, w, space):
            continue
        # A flat can touch a half note and form a second loop at the foot.
        contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if sum(cv2.contourArea(c, oriented=True) > 0.05 * space**2 for c in contours) > 1:
            continue
        yield cx, cy, w, 'f'


@lru_cache(maxsize=1)
def _word_templates():
    """Allow a separate i or a continuous pen stroke in the abbreviation dim."""
    c = [[(17, 8), (16, 1), (10, 2), (3, 10), (2, 16), (9, 20), (20, 21)]]
    r = [[(0, 3), (2, 18), (4, 9), (9, 6), (15, 9)]]
    e = [[(1, 13), (11, 8), (15, 3), (13, 1), (5, 7), (0, 13), (4, 19), (17, 18)]]
    s = [[(17, 6), (15, 1), (7, 2), (2, 7), (11, 14), (9, 17), (2, 20)]]
    d = [[(18, -15), (16, 3), (15, 20), (20, 19)], [(16, 0), (7, 4), (1, 11), (2, 18), (8, 20), (15, 17)]]
    i = [[(0, 0), (-1, 19)], [(1, -12), (1, -12)]]
    m = [[(0, 0), (0, 20), (2, 6), (7, 2), (13, 6), (14, 19), (18, 4), (24, 3), (29, 9), (29, 19)]]
    joined = [[(1, 3), (1, 14), (8, 13), (15, 4), (23, 15), (34, 6), (40, 14), (46, 9), (54, 15), (68, 12)],
              [(14, -9), (15, -9)]]
    words = [('cresc.', [c, r, e, s, c]), ('decresc.', [d, e, c, r, e, s, c]),
             ('dim.', [d, i, m]), ('dim.', [d, joined])]
    templates = []
    for name, letters in words:
        for gap in (3, 6, 9):
            for width in (4, 6):
                for tilt in (0, 0.25):
                    ink = np.zeros((70, 300), np.uint8)
                    offset = 10
                    for letter in letters:
                        for path in letter:
                            points = np.int32([(round(x + offset - tilt * y), y + 28) for x, y in path])
                            cv2.polylines(ink, [points], False, 1, width)
                        offset += max(x for path in letter for x, y in path) + gap + (3 if letter is i else 0)
                    for dot in (0, 3, 12):
                        image = ink.copy()
                        if dot:
                            cv2.circle(image, (offset + dot, 45), width // 2, 1, -1)
                        x, y, w, h = cv2.boundingRect(image)
                        templates.append((name, w / h, _feature(image[y:y + h, x:x + w])))
    return tuple(np.array(z) for z in zip(*templates))


def _pen_words(ink: np.ndarray, clean: np.ndarray, space: float, staves: list[dict]):
    """Remove short stems that touch the staff. Keep the tall stroke in the letter d."""
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((round(1.72 * space), 1), np.uint8))
    contours, _ = cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image = clean.copy()
    edges = [staff['rows'][k] for staff in staves for k in (0, 4)]
    for x, y, w, h in map(cv2.boundingRect, contours):
        if any(y - 0.2 * space < edge < y + h + 0.2 * space for edge in edges):
            image[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = 0
    boxes = {}
    for gap in (0.35, 0.59):
        radius = round(gap * space)
        joined = cv2.dilate(image, np.ones((1, 2 * radius + 1), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for x, y, w, h in map(cv2.boundingRect, contours):
            x += radius
            w -= 2 * radius
            if not (1.25 * space < h < 2.95 * space and 3.2 * space < w < 12.5 * space and 1.7 < w / h < 8):
                continue
            if (x, y, w, h) in boxes or not _near_staff(x + w / 2, y + h / 2, space, staves):
                continue
            crop = image[y:y + h, x:x + w]
            if not 0.12 < cv2.countNonZero(crop) / crop.size < 0.52:
                continue
            # A period can touch the last letter or stand up to two spaces to the right.
            right = x + w
            band = image[y:y + h, right - round(0.8 * space):right + round(2.75 * space)]
            dots, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if any(a > 0 and b > 0.38 * h and 0.19 * space < dx < 0.68 * space
                   and 0.18 * space < dy < 0.67 * space and 0.5 < dx / dy < 1.45
                   for a, b, dx, dy in map(cv2.boundingRect, dots)):
                boxes[x, y, w, h] = _feature(crop)
    if not boxes:
        return
    names, ratios, features = _word_templates()
    scores = cv2.gemm(np.stack(list(boxes.values())), features, 1, None, 0, flags=cv2.GEMM_2_T)
    aspects = np.array([w / h for x, y, w, h in boxes])
    scores -= 0.16 * np.abs(np.log(aspects[:, None] / ratios))
    for (x, y, w, h), row in zip(boxes, scores):
        j = row.argmax()
        name = str(names[j])
        if name == 'dim.':
            if row[j] < 0.63 or w < 1.94 * h:
                continue
            # The first letter can have a small gap in the bowl. The i has a separate dot.
            crop = image[y:y + h, x:x + w]
            # A hyphen after the syllable "di" is shorter than the strokes of the m.
            if w < 2.65 * h and cv2.boundingRect(crop[:, round(0.60 * w):round(0.88 * w)])[3] < 0.38 * h:
                continue
            contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            # The e in a lyric such as "dise." or "dier." has a closed loop.
            if any(cv2.contourArea(c, oriented=True) > 0.02 * h**2 and cv2.boundingRect(c)[0] > 0.39 * w
                   for c in contours):
                continue
            radius = max(1, round(0.085 * h))
            kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
            closed = cv2.morphologyEx(crop[:, :round(0.4 * w)], cv2.MORPH_CLOSE, kernel)
            bowls, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            if not any(cv2.contourArea(c, oriented=True) > 0.02 * h**2 and cv2.boundingRect(c)[0] < 0.20 * w
                       for c in (*contours, *bowls)):
                continue
            if not any(0.23 * w < a + dx / 2 < 0.55 * w and b + dy < 0.42 * h
                       and 0.10 * h < min(dx, dy) <= max(dx, dy) < 0.34 * h
                       for a, b, dx, dy in map(cv2.boundingRect, contours)):
                continue
        elif name == 'decresc.':
            # Only the first letter extends above the top of the c.
            top = image[y:y + round(0.16 * h), x:x + w]
            if not top[:, :round(0.2 * w)].any() or top[:, round(0.22 * w):].any():
                continue
            # A lyric such as "darkness" has a second closed bowl after the d.
            crop = image[y:y + h, x:x + w]
            contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            if any(cv2.contourArea(c, oriented=True) > 0.02 * h**2 and cv2.boundingRect(c)[0] > 0.18 * w
                   for c in contours):
                continue
            if row[j] < 0.65 or w < 8.5 * space or h < 1.8 * space:
                continue
        elif row[j] < 0.60 or w < 6.0 * space or w < 3.7 * h:
            continue
        yield x + w / 2, y + h / 2, w, name


def _small_cresc(ink: np.ndarray, box: tuple) -> bool:
    """The five letters in cresc. have the same height. Compare the two c letters."""
    x, y, w, h, _ = box
    if not 4.3 * h < w < 6.0 * h or not _terminal_period(ink, box):
        return False
    left, top = round(x - w / 2), round(y - h / 2)
    crop = ink[top:top + h, left:left + w]
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    letters = sorted((a, b, dx, dy) for a, b, dx, dy in map(cv2.boundingRect, contours)
                     if dy >= 0.82 * h and 0.60 * h < dx < 1.35 * h)
    if len(letters) != 5:
        return False
    first, last = (_feature(crop[b:b + dy, a:a + dx]) for a, b, dx, dy in (letters[0], letters[-1]))
    return first @ last > 0.85


@lru_cache(maxsize=1)
def _pale_templates():
    """Model the broad strokes of a soft pencil."""
    p = [[(0, 33), (3, 15), (6, 9), (10, 3), (18, 0), (23, 4), (24, 11), (18, 16), (5, 16)]]
    f = [[(20, 6), (14, 1), (11, 1), (5, 16), (5, 36)], [(-4, 19), (20, 20)]]
    m = [[(0, 16), (3, 0), (10, 4), (12, 17), (20, 11), (31, 8), (30, 20)]]
    small = [[(0, 15), (3, 4), (10, 12), (16, 6), (20, 16)]]
    letters = [('p', p), ('f', f)]
    for gap in (31, 38, 44):
        letters.append(('mp', m + [[(x + gap, y + 5) for x, y in path] for path in p]))
        letters.append(('mf', small + [[(x + gap, y - 16) for x, y in path] for path in f]))
    # The lower part of a capital F can fade into the paper before the staff.
    letters.append(('F', [[(3, 23), (1, 10), (6, 6), (19, 0)], [(1, 21), (16, 21)]]))
    letters.append(('F', [[(4, 25), (4, 2)], [(-1, 9), (23, 0)], [(4, 19), (21, 15)]]))
    templates = []
    for name, paths in letters:
        for width in ((2, 4) if name == 'F' else (4, 7)):
            for slant in (-0.2, 0, 0.18):
                ink = np.zeros((88, 120), np.uint8)
                for path in paths:
                    points = np.int32([(round(x + 23 + slant * y), y + 30) for x, y in path])
                    cv2.polylines(ink, [points], False, 1, width)
                x, y, w, h = cv2.boundingRect(ink)
                templates.append((name, w / h, _feature(ink[y:y + h, x:x + w])))
    return tuple(np.array(z) for z in zip(*templates))


def _pale_marks(grey: np.ndarray, space: float, staves: list[dict], paper: int):
    """Separate pale notes in pencil from black print and the gray edges of printed letters."""
    dark = cv2.dilate((grey < 80).astype(np.uint8), np.ones((5, 5), np.uint8))
    ink = (grey < min(245, paper - 10)).astype(np.uint8) & ~dark
    boxes = {}
    for gap in (0.06, 0.23):
        radius = round(gap * space)
        joined = cv2.dilate(ink, np.ones((1, 2 * radius + 1), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for x, y, w, h in map(cv2.boundingRect, contours):
            x += radius
            w -= 2 * radius
            if not (1.2 * space < h < 3.7 * space and 1.1 * space < w < 5.2 * space and 0.4 < w / h < 2.9):
                continue
            if (x, y, w, h) in boxes or not _near_staff(x + w / 2, y + h / 2, space, staves):
                continue
            crop = ink[y:y + h, x:x + w]
            if 0.12 < cv2.countNonZero(crop) / crop.size < 0.69:
                boxes[x, y, w, h] = _feature(crop)
    if not boxes:
        return
    names, ratios, features = _pale_templates()
    scores = cv2.gemm(np.stack(list(boxes.values())), features, 1, None, 0, flags=cv2.GEMM_2_T)
    aspects = np.array([w / h for x, y, w, h in boxes])
    scores -= 0.18 * np.abs(np.log(aspects[:, None] / ratios))
    capitals = names == 'F'
    for (x, y, w, h), row in zip(boxes, scores[:, capitals]):
        if not (0.7 < w / h < 1.25 and w < 2.8 * space and row.max() > 0.73):
            continue
        # The top stroke and stem alone can also form a cue. Require part of the crossbar.
        crossbar = ink[y + h // 2:y + h, x + w // 2:x + w]
        if np.count_nonzero(crossbar.any(axis=0)) < 0.12 * w:
            continue
        if any(0.5 * space < staff['rows'][0] - y - h < 2 * space for staff in staves):
            yield x + w / 2, y + h / 2, w, 'f'
    names = names[~capitals]
    hits = []
    for (x, y, w, h), row in zip(boxes, scores[:, ~capitals]):
        j = row.argmax()
        mark = str(names[j])
        if row[j] > (0.74 if mark == 'f' else 0.77):
            hits.append((len(mark), row[j], x + w / 2, y + h / 2, w, mark))
    # An isolated gray edge can look like a single letter. A two-letter mark confirms the handwriting.
    if any(length == 2 for length, *_ in hits):
        for length, _, x, y, w, mark in sorted(hits, reverse=True):
            if length == 1 and any(n == 2 and abs(a - x) < width / 2 and abs(b - y) < space
                                   for n, _, a, b, width, _ in hits):
                continue
            yield x, y, w, mark


def _opening_mp(grey: np.ndarray, space: float, staff: dict):
    """Read an isolated handwritten mp above the title of a choral response."""
    ceiling = round(staff['rows'][2] - 10 * space)
    if ceiling <= 2.5 * space:
        return
    left = max(0, int(staff['x0']))
    right = round(left + (staff['x1'] - left) * 0.45)
    ink = (grey[:ceiling, left:right] < 235).astype(np.uint8)
    # The nib can leave gaps between the separate downstrokes of the m.
    joined = cv2.dilate(ink, np.ones((round(0.50 * space), round(1.02 * space)), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for x, y, w, h in map(cv2.boundingRect, contours):
        a, b, w, h = cv2.boundingRect(ink[y:y + h, x:x + w])
        x += a
        y += b
        if not (2.5 * space < h < 4.6 * space and 4.5 * space < w < 7.5 * space and 1.35 < w / h < 2.45):
            continue
        crop = ink[y:y + h, x:x + w]
        if not 0.04 < crop.mean() < 0.18:
            continue
        # Only the long stem of the p extends below the m. It slopes down to the left.
        foot = crop[round(0.55 * h):]
        ys, xs = np.nonzero(foot)
        if len(xs) < 0.5 * h or len(np.unique(ys)) < 0.35 * h:
            continue
        slope, offset = np.polyfit(ys, xs, 1)
        if not (-0.65 < slope < -0.10 and 0.65 * w < offset < 0.85 * w
                and np.std(xs - slope * ys) < 0.045 * w):
            continue
        upper = crop[:round(0.5 * h)]
        # Require three separate short strokes and both parts of the bowl of the p.
        components, _ = cv2.findContours(upper[:, :round(0.62 * w)], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if sum(dy > 0.24 * h for _, _, _, dy in map(cv2.boundingRect, components)) != 3:
            continue
        bowl = upper[:, round(0.86 * w):]
        if not (bowl[:round(0.17 * h)].any() and bowl[round(0.28 * h):].any()):
            continue
        yield dict(mark='mp', x=left + x + w / 2, y=y + h / 2, staff=0, opening=True)


@lru_cache(maxsize=1)
def _pencil_templates():
    """Allow a curved descender on p and a faint crossbar on a capital F."""
    lower = [[(1, 16), (9, 5), (5, 12), (3, 20), (5, 27), (11, 34), (15, 33)],
             [(7, 10), (14, 3), (19, 2), (20, 6), (16, 12), (12, 14), (8, 14)]]
    crossed = [[(0, 22), (7, -11), (15, 11), (24, -14), (24, 20)]]
    thin = [[(0, 21), (7, -14), (14, 1), (22, -10), (24, 18)]]
    capital = [[(0, 22), (4, -13), (8, -17), (23, -23)], [(5, -5), (15, -4)]]
    strokes = [('p', lower)]
    for m in (thin, crossed):
        for gap in (38, 45, 51):
            strokes.append(('mf', m + [[(x + gap, y) for x, y in path] for path in capital]))
    samples = []
    for mark, paths in strokes:
        for weight in (2, 4):
            for lean in (-0.1, 0.03, 0.15):
                im = np.zeros((100, 130), np.uint8)
                for path in paths:
                    points = np.int32([(x + 20 + lean * y, y + 40) for x, y in path])
                    cv2.polylines(im, [points], False, 1, weight)
                u, v, w, h = cv2.boundingRect(im)
                samples.append((mark, w / h, _feature(im[v:v + h, u:u + w])))
    return tuple(np.array(a) for a in zip(*samples))


def _broken_forte(band: np.ndarray, space: float, x: int, y: int, w: int, h: int) -> int:
    """Find the two detached strokes of a capital F above the staff."""
    if not (2.2 * space < h < 3.9 * space and 0.07 * space < w < 0.55 * space):
        return 0
    # The bottom of the pencil stroke nearly touches the top staff line.
    if y < space or band.shape[0] - y - h > 0.55 * space or x < space:
        return 0
    left = x + w
    right = left + round(2.3 * space)
    if right > band.shape[1]:
        return 0
    top = y - round(space)
    side = band[top:y + h, left:right]
    dark = side < 210
    if np.count_nonzero(dark[round(1.85 * space):]) > 0.06 * space**2:
        return 0
    # The top stroke starts just to the right of the vertical stroke and curves up.
    a, b = np.nonzero(dark[:round(1.6 * space)])
    if not len(a) or b.min() > 0.45 * space or not 0.8 * space < b.max() < 2.1 * space:
        return 0
    if not (0.3 * space < a.min() < space and a.max() - a.min() > 0.5 * space):
        return 0
    if np.mean(a[b < b.min() + 0.35 * space]) - np.mean(a[b > b.max() - 0.35 * space]) < 0.34 * space:
        return 0
    # A light, broken crossbar can disappear at the threshold for the vertical stroke.
    cross = side[round(1.8 * space):round(2.4 * space)] < 245
    cols = np.flatnonzero(cross.any(axis=0))
    if (len(cols) < 0.65 * space or cols[0] > 0.45 * space or cols[-1] < 1.05 * space
            or np.count_nonzero(cross.any(axis=1)) > 0.48 * space):
        return 0
    # Separate a single F from the last letter of a word or an MF.
    if np.count_nonzero(band[y:y + h, x - round(space):x] < 210) > 0.12 * space**2:
        return 0
    return w + int(max(b.max(), cols[-1])) + 1


def _faded_levels(grey: np.ndarray, space: float, staves: list[dict]):
    """Compare faint pencil marks above a staff at different ink thresholds."""
    labels, styles, ratios, features = _script_templates()
    names, shapes, strokes = _pencil_templates()
    for staff in staves:
        top = round(staff['rows'][0])
        start, end = max(0, round(top - 4.8 * space)), round(top - 0.28 * space)
        if end - start < 2.2 * space:
            continue
        for level, gap in ((210, 0.12), (240, 0.70), (245, 0), (249, 0)):
            band = grey[start:end]
            ink = (band < level).astype(np.uint8)
            if level == 210:
                # A slur through both capitals obscures the F crossbar. Locate the long vertical strokes.
                contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for x, y, w, h in map(cv2.boundingRect, contours):
                    if width := _broken_forte(band, space, x, y, w, h):
                        yield x + width / 2, start + y + h / 2, width, 'f'
                    if not (7 * space < w < 18 * space and 2.8 * space < h < 4.4 * space):
                        continue
                    crop = ink[y:y + h, x:x + w]
                    totals = crop.sum(axis=0)
                    columns = np.flatnonzero(totals > 1.4 * space)
                    if len(columns) and columns[-1] - columns[0] < 2.8 * space:
                        # A tilted stem has fewer pixels in each column.
                        columns = np.flatnonzero(totals > 1.05 * space)
                    if not len(columns) or not (2.8 * space < columns[-1] - columns[0] < 4.2 * space):
                        continue
                    left = max(0, int(columns[0]) - round(0.1 * space))
                    part = crop[:, left:int(columns[-1] + 1.6 * space)]
                    scores = strokes @ _feature(part) - 0.18 * np.abs(np.log(part.shape[1] / h / shapes))
                    if scores[names == 'mf'].max() > 0.68:
                        yield x + left + part.shape[1] / 2, start + y + h / 2, part.shape[1], 'mf'
            rx, ry = round(gap * space), round((0.28 if level == 249 else 0.1) * space)
            padded = cv2.copyMakeBorder(ink, ry, ry, 0, 0, cv2.BORDER_CONSTANT)
            joined = cv2.dilate(padded, np.ones((2 * ry + 1, 2 * rx + 1), np.uint8))
            contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for x, y, w, h in map(cv2.boundingRect, contours):
                x += rx
                w -= 2 * rx
                h -= 2 * ry
                if not (2.2 * space < h < 4.2 * space and 1.55 * space < w < 5.8 * space):
                    continue
                if (level == 240) != (w > 3.25 * space):
                    continue
                crop = ink[y:y + h, x:x + w]
                density = cv2.countNonZero(crop) / crop.size
                if not (0.06 < density < (0.2 if level == 240 else 0.4)):
                    continue
                vector = _feature(crop)
                scores = features @ vector - 0.18 * np.abs(np.log(w / h / ratios))
                j = scores.argmax()
                mark = str(labels[j])
                if level == 240:
                    values = strokes @ vector - 0.18 * np.abs(np.log(w / h / shapes))
                    if not ((styles[j] == 'fragment' and scores[j] > 0.62)
                            or (w > 4.4 * space and values[names == 'mf'].max() > 0.62)):
                        continue
                    mark = 'mf'
                elif level == 245:
                    values = strokes @ vector - 0.18 * np.abs(np.log(w / h / shapes))
                    if h < 3 * space or values[names == 'p'].max() < 0.72:
                        continue
                    mark = 'p'
                elif not ((mark == 'p' and scores[j] > 0.83)
                          or (styles[j] == 'upper' and mark == 'f' and scores[j] > 0.76 and h > 2.7 * space)):
                    continue
                yield x + w / 2, start + y + h / 2, w, mark


def _mf_strokes(patch, grey, space):
    """Check the strokes that remain after a light pencil mark fades."""
    h, w = patch.shape
    if not 0.025 < patch.mean() < 0.085:
        return False
    # The vertical strokes of M flank a diagonal that rises to the right.
    first = patch[:, :round(0.54 * w)]
    mid = first[:, round(0.14 * w):round(0.34 * w)]
    v, u = np.nonzero(mid)
    if (len(u) < 0.12 * space**2 or np.ptp(u) < 0.11 * w
            or not 0.32 * h < v.mean() < 0.77 * h or np.ptp(v) < 0.19 * h
            or v[u <= np.median(u)].mean() - v[u >= np.median(u)].mean() < 0.09 * h):
        return False
    for side in (first[:, :round(0.14 * w)], first[:, round(0.34 * w):]):
        rows = np.flatnonzero(side.any(axis=1))
        if len(rows) < 0.21 * h or rows[0] > 0.21 * h or rows[-1] < 0.6 * h:
            return False
    # Require the crossbar and a trace of the upright below it.
    bar = patch[:, round(0.66 * w):]
    v, u = np.nonzero(bar)
    if (len(u) < 0.07 * space**2 or np.ptp(u) < 0.2 * w
            or not 0.24 * h < np.median(v) < 0.62 * h or v.min() < 0.16 * h
            or np.count_nonzero(v > 0.7 * h) > 0.1 * len(v)):
        return False
    foot = grey[round(0.76 * h):, round(0.62 * w):] < 249
    return (foot[:, :foot.shape[1] // 2].any(axis=1).sum() > 0.07 * h
            and foot[:, foot.shape[1] // 2:].sum() < 0.016 * space**2)


def _faint_mf(grey, space, staves, levels):
    """Check broken pencil strokes against a clear capital MF on another staff."""
    examples = [(y, w) for _, y, w, mark in levels if mark == 'mf' and 3.5 * space < w < 6 * space]
    if not examples or space < 12:
        return
    # Connect separated strokes for the bounding box only. Check each letter in the original image.
    rx, ry = round(0.7 * space), round(0.5 * space)
    kernel = np.ones((2 * ry + 1, 2 * rx + 1), np.uint8)
    for staff in staves:
        top = staff['rows'][0]
        start, end = max(0, round(top - 4.8 * space)), round(top - 0.28 * space)
        if end - start < 2.5 * space or any(0 < top - y < 5 * space for y, _ in examples):
            continue
        band = grey[start:end]
        ink = (band < 240).astype(np.uint8)
        padded = cv2.copyMakeBorder(ink, ry, ry, 0, 0, cv2.BORDER_CONSTANT)
        rects = cv2.connectedComponentsWithStats(cv2.dilate(padded, kernel))[2][1:]
        for x, y, w, h, _ in rects.tolist():
            x += rx
            w -= 2 * rx
            h -= 2 * ry
            if (not 2.1 * space < h < 3.8 * space or not 1.25 * h < w < 2.1 * h
                    or len(band) - y - h > 0.5 * space or x < staff['x0'] or x + w > staff['x1']
                    or not any(0.75 * width < w < 1.25 * width for _, width in examples)):
                continue
            patch = ink[y:y + h, x:x + w]
            if _mf_strokes(patch, band[y:y + h, x:x + w], space):
                yield x + w / 2, start + y + h / 2, w, 'mf'


def _pen_marks(grey: np.ndarray, space: float, staves: list[dict]):
    """Use a lighter threshold for pencil and compare the strokes with handwritten letters."""
    paper = int(np.percentile(grey[::12, ::12], 85))
    threshold = min(226, paper - 22)
    ink = (grey < threshold).astype(np.uint8)
    yield from _pencil_f(ink, space, staves)
    yield from _pen_letters(ink, space, staves, unruled=False)
    clean = _without_rules(ink, space)
    yield from _pen_letters(clean, space, staves, unruled=True)
    yield from _pen_words(ink, clean, space, staves)
    yield from _pale_marks(grey, space, staves, paper)
    levels = list(_faded_levels(grey, space, staves))
    yield from levels
    yield from _faint_mf(grey, space, staves, levels)


@lru_cache(maxsize=1)
def _script_templates():
    with np.load(Path(__file__).with_name('dynamic_templates.npz'), allow_pickle=False) as data:
        return (data['script_names'], data['script_styles'], data['script_ratios'],
                data['script_features'].astype(np.float32) / 700)


def _script_marks(ink: np.ndarray, space: float, boxes: dict):
    """Check the lighter pencil strokes that can form a wide or tilted annotation."""
    entries = []
    for (x, y, w, h), vector in boxes.items():
        if not (1.95 * space < w < 6.2 * space and 1.45 * space < h < 4.65 * space):
            continue
        crop = ink[y:y + h, x:x + w]
        density = crop.mean()
        if (density < 0.34 or (w > 2.75 * space and h > 2.15 * space and density < 0.40)
                or (w > 3.5 * space and w > 2.3 * h and density < 0.49)):
            entries.append((x, y, w, h, density, vector))
    if not entries:
        return
    labels, styles, ratios, features = _script_templates()
    vectors = np.stack([e[-1] for e in entries])
    aspects = np.array([e[2] / e[3] for e in entries])
    scores = cv2.gemm(vectors, features, 1, None, 0, flags=cv2.GEMM_2_T)
    scores -= 0.18 * np.abs(np.log(aspects[:, None] / ratios))
    for (x, y, w, h, density, _), row in zip(entries, scores):
        j = row.argmax()
        score, mark, style = row[j], str(labels[j]), str(styles[j])
        if score < 0.61 and style != 'fragment':
            continue
        crop = ink[y:y + h, x:x + w]
        cx, cy = x + w / 2, y + h / 2
        if _word_start(ink[:, ::-1], ink.shape[1] - cx, cy, w, space):
            continue
        if style != 'broken' and _word_start(ink, cx, cy, w, space):
            continue
        if style == 'dark':
            if score < 0.76 or w < 2.75 * space or h < 2.15 * space:
                continue
        elif style == 'cross':
            if score < 0.68 or w < 3.45 * space or h < 2.4 * space:
                continue
        elif style == 'stem':
            if score < 0.87 or w < 2.0 * space or h < 2.5 * space:
                continue
        elif style == 'fragment':
            if score < 0.56 or w < 3.5 * space or h < 2.1 * space or density > 0.15:
                continue
        elif mark == 'f':
            if score < 0.76 or h < 2.5 * space:
                continue
        elif style == 'upper':
            if score < 0.72 or w < 4.0 * space or h < 2.4 * space:
                continue
        elif mark == 'p':
            # A ledger line crosses the full width. A p starts at the left and curves up to the right.
            if score < 0.67 or density > 0.31 or w > 2.85 * space or h < 2.15 * space:
                continue
            if crop.sum(axis=1).max() > 0.69 * w or not crop[round(0.30*h):round(0.72*h), :round(0.15*w)].any():
                continue
            if crop[:round(0.38*h), round(0.8*w):].mean() < 0.20:
                continue
        elif mark == 'mp':
            if score < 0.675 or w < 3.5 * space or w < 2.3 * h or not _pen_shape(mark, crop, space):
                continue
        elif style == 'capital':
            if score < 0.62 or w < 4.6 * space or density > 0.22:
                continue
        elif style == 'short':
            # A lyric such as "dead" has several closed letter shapes. A short mf has open arches.
            contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            if sum(cv2.contourArea(c, oriented=True) > 0.01 * h**2 for c in contours) >= 3:
                continue
            if _dotted_letter(ink, (cx, cy, w, h, None)):
                continue
            if w < 3.3 * space or w > 4.7 * space or w < 1.95 * h or h > 2.0 * space:
                continue
        elif style == 'broken':
            if score < 0.66 or density > 0.24 or h < 2.1 * space:
                continue
        elif score < 0.73 or w < 2.5 * space or h < 2 * space:
            continue
        yield cx, cy, w, mark


def _pen_letters(ink: np.ndarray, space: float, staves: list[dict], *, unruled: bool):
    # A line through a letter can leave a wide gap after line removal.
    gaps = (0, 0.15, 0.38, 0.70) if unruled else (0.08, 0.25, 0.41, 0.58)
    min_width = 1.25 if unruled else 1.5
    boxes = {}
    for gap in gaps:
        radius = round(gap * space)
        joined = cv2.dilate(ink, np.ones((1, 2 * radius + 1), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for x, y, w, h in map(cv2.boundingRect, contours):
            x += radius
            w -= 2 * radius
            if not (1.35 * space < h < 4.65 * space and 0.42 < w / h < 4 and w > min_width * space):
                continue
            if (x, y, w, h) in boxes or not _near_staff(x + w / 2, y + h / 2, space, staves):
                continue
            crop = ink[y:y + h, x:x + w]
            if 0.055 < cv2.countNonZero(crop) / crop.size < 0.64:
                boxes[x, y, w, h] = _feature(crop)
    yield from _script_marks(ink, space, boxes)
    boxes = {key: vector for key, vector in boxes.items() if key[3] < 3.6 * space}
    if not boxes:
        return
    aspects = np.array([w / h for x, y, w, h in boxes])
    vectors = np.stack(list(boxes.values()))
    if not unruled:
        # A bracket or a fermata can touch printed letters when the scan has dark ink.
        names, ratios, features, limits = _templates()
        scores = cv2.gemm(vectors, features, 1, None, 0, flags=cv2.GEMM_2_T)
        scores -= 0.30 * np.abs(np.log(aspects[:, None] / ratios))
        printed = []
        for (x, y, w, h), row in zip(boxes, scores):
            j = row.argmax()
            mark = str(names[j])
            if mark not in ('mf', 'pp', 'mp', 'p') or row[j] < max(limits[j], 0.80 if mark == 'p' else 0.84):
                continue
            if mark == 'p' and (w < 1.5 * space or not _slanted_p(ink[y:y + h, x:x + w])):
                continue
            if mark == 'p' and _word_start(ink, x + w / 2, y + h / 2, w, space):
                continue
            printed.append((len(mark), row[j], x + w / 2, y + h / 2, w, mark))
        for _, _, x, y, w, mark in sorted(printed, reverse=True):
            yield x, y, w, mark
    names, ratios, features = _pen_templates()
    scores = cv2.gemm(vectors, features, 1, None, 0, flags=cv2.GEMM_2_T)
    scores -= 0.18 * np.abs(np.log(aspects[:, None] / ratios))
    # Single letters can look like lyrics. Require more evidence for these shapes.
    limits = {'f': (0.70, 2.2, 1.6), 'ff': (0.71, 1.8, 2.4), 'mf': (0.655, 1.85, 2.2),
              'mp': (0.72, 1.35, 2.05), 'dim.': (0.68, 1.5, 3)}
    if unruled:
        limits.update(f=(0.72, 2.2, 1.28), mf=(0.64, 1.85, 2.2), mp=(0.71, 1.7, 2.5))
    candidates = []
    for (x, y, w, h), row in zip(boxes, scores):
        j = row.argmax()
        mark = str(names[j])
        if mark not in limits:
            continue
        score, height, width = limits[mark]
        if row[j] < score or h < height * space or w < width * space:
            continue
        crop = ink[y:y + h, x:x + w]
        if not _pen_shape(mark, crop, space):
            continue
        # A short italic lyric such as "suf" can also end in a tall f.
        if mark == 'mf' and h < 2.05 * space and row[j] < 0.72 and crop.mean() < 0.26:
            continue
        if unruled:
            # A thin lyric f can stand alone after line removal.
            if mark == 'f' and crop.mean() < 0.30:
                continue
            if mark == 'mf' and row[j] < 0.67 and w < 3.5 * space:
                continue
            if mark == 'mp' and row[j] < 0.72 and w < 3.5 * space:
                continue
        cx, cy = x + w / 2, y + h / 2
        if mark != 'mp' and _word_start(ink, cx, cy, w, space):
            continue
        if mark != 'mp' and _word_start(ink[:, ::-1], ink.shape[1] - cx, cy, w, space):
            continue
        candidates.append((len(mark), row[j], cx, cy, w, mark))
    for _, _, x, y, w, mark in sorted(candidates, reverse=True):
        yield x, y, w, mark


@lru_cache(maxsize=1)
def _piano_templates():
    """Compare the part of a piano mark that remains above the first staff line."""
    names, ratios, features, limits = _templates()
    samples = []
    for mark, aspect, vector, limit in zip(names, ratios, features, limits):
        if mark not in ('p', 'pp', 'ppp', 'mp') or limit > 0.83:
            continue
        # The foot extends to the left. A line through the foot reduces both dimensions.
        for fraction in (0.55, 0.62, 0.70, 0.80, 0.92, 1.0):
            offsets = (0, 0.09, 0.16) if mark == 'p' else (0, 0.05, 0.10, 0.145, 0.18)
            for offset in offsets if fraction < 0.86 else (0,):
                crop = vector.reshape(20, 32)[:round(20 * fraction), round(32 * offset):]
                samples.append((str(mark), aspect * (1 - offset) / fraction, _feature(crop)))
    return tuple(np.array(a) for a in zip(*samples))


def _small_m(ink: np.ndarray, x: int, t: int, space: float, *, tall: bool = False) -> int:
    """Some fonts print a small m before the full-size p."""
    left = max(0, round(x - 2.5 * space))
    band = ink[t:round(t + 1.45 * space), left:x]
    if tall:
        # An extended ascender can put the prefix below the usual baseline.
        band = ink[t:round(t + 2 * space), left:x]
    if not band.size:
        return 0
    joined = cv2.dilate(band, np.ones((1, 3), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for a, b, w, h in map(cv2.boundingRect, contours):
        if (0.28 * space < b < (1.1 if tall else 0.74) * space and x - left - a - w < 0.36 * space
                and 0.7 * space < w < 1.55 * space and 0.52 * space < h < 1.0 * space
                and 0.38 < band[b:b + h, a:a + w].mean() < 0.78):
            return x - left - a
    return 0


def _piano_on_line(ink: np.ndarray, staves: list[dict]):
    """Separate the bowls of piano letters from a staff line through their feet."""
    boxes = []
    for staff in staves:
        top = staff['rows'][0]
        space = (staff['rows'][4] - top) / 4
        start, stop = max(0, round(top - 2.55 * space)), round(top - 0.14 * space)
        if stop <= start:
            continue
        radius = max(1, round(0.09 * space))
        joined = cv2.dilate(ink[start:stop], np.ones((1, 2 * radius + 1), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for x, y, w, h in map(cv2.boundingRect, contours):
            x, y, w = x + radius, y + start, w - 2 * radius
            if not (staff['x0'] <= x + w / 2 <= staff['x1'] and top - y - h < 0.39 * space
                    and 1.20 * space < w < 5.4 * space and 0.92 * space < h < 2.3 * space):
                continue
            boxes.append((x, y, w, h, space, _feature(ink[y:y + h, x:x + w])))
    if not boxes:
        return
    labels, ratios, vectors = _piano_templates()
    scores = cv2.gemm(np.stack([b[-1] for b in boxes]), vectors, 1, None, 0, flags=cv2.GEMM_2_T)
    aspects = np.array([b[2] / b[3] for b in boxes])
    scores -= 0.29 * np.abs(np.log(aspects[:, None] / ratios))
    limits = {'p': (0.79, 1.20), 'pp': (0.73, 2.45), 'ppp': (0.73, 3.70), 'mp': (0.75, 2.20)}
    for (x, y, w, h, space, _), row in zip(boxes, scores):
        j = row.argmax()
        mark = str(labels[j])
        limit, width = limits[mark]
        if row[j] < limit or w < width * space:
            continue
        if mark == 'p':
            prefix = _small_m(ink, x, y, space)
            if prefix:
                x, w, mark = x - prefix, w + prefix, 'mp'
        yield x + w / 2, y + h / 2, w, mark


@lru_cache(maxsize=1)
def _curved_templates():
    """Draw a cursive forte with two opposing curves and a horizontal crossbar."""
    paths = (
        [(75, 14), (71, 8), (56, 10), (34, 20), (24, 30), (26, 38), (58, 56), (66, 65),
         (62, 77), (49, 84), (28, 88), (16, 85)],
        [(71, 18), (67, 10), (51, 13), (35, 24), (31, 35), (40, 45), (62, 58), (67, 72),
         (57, 83), (37, 87), (23, 81)])
    templates = []
    sizes = ((24, 21, 3), (24, 24, 3), (22, 19, 3), (26, 21, 4), (33, 23, 6), (38, 22, 6))
    for mark in ('f', 'ff'):
        for height, span, stroke in sizes:
            width = span + round(0.54 * span) * (len(mark) - 1)
            for style, points in enumerate(paths):
                tile = np.zeros((height, width), np.uint8)
                for i in range(len(mark)):
                    rise = 0 if style else 0.14 * i * span
                    path = np.int32([(round((x / 100 + 0.54 * i) * span), round(y * height / 100 - rise))
                                     for x, y in points])
                    cv2.polylines(tile, [path], False, 255, stroke)
                    if style and stroke > 4:
                        for end in (path[0], path[-1]):
                            cv2.circle(tile, tuple(end), 5, 255, -1)
                cv2.line(tile, (0, round(height * 0.55)), (width, round(height * 0.46)), 255, stroke)
                templates.append((mark, cv2.GaussianBlur(tile, (3, 3), 0.9)))
    return templates


def _curved_at(patch: np.ndarray, span: int):
    """Score each curve separately so a ledger line alone cannot determine the result."""
    image = cv2.GaussianBlur(patch, (3, 3), 0.9)
    best = None
    for mark, tile in _curved_templates():
        h, w = tile.shape
        if not 0.70 * w < span < 1.30 * w or (mark == 'f' and span >= 28) or (mark == 'ff' and span < 26):
            continue
        x, y = 28 - w // 2, 24 - h // 2
        crop = image[y - 5:y + h + 5, x - 6:x + w + 6]
        _, score, _, (a, b) = cv2.minMaxLoc(cv2.matchTemplate(crop, tile, cv2.TM_CCOEFF_NORMED))
        if score < 0.52:
            continue
        match = crop[b:b + h, a:a + w]
        edge = round(h * 0.39)
        for region in (slice(0, edge), slice(-edge, None)):
            score += 0.5 * cv2.matchTemplate(match[region], tile[region], cv2.TM_CCOEFF_NORMED)[0, 0]
        if best is None or score / 2 > best[0]:
            best = score / 2, mark, w, h, a - 6, b - 5
    if not best or best[0] < 0.56:
        return None
    score, mark, w, h, dx, dy = best
    left, top = 28 + dx - w // 2, 24 + dy - h // 2
    ink = (patch > 135).astype(np.uint8)
    core = ink[top:top + h, left:left + w]
    if not 0.20 < core.mean() < 0.50:
        return None
    # Reject note stems and enclosed noteheads. Two connected letters can form a loop.
    if h < 30:
        vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((13, 1), np.uint8))
        if vertical[max(0, top - 4):top + h + 4, left + w // 7:left + w - w // 7].sum() > 20:
            return None
    if mark == 'f' or h >= 30:
        contours, _ = cv2.findContours(core, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if any(cv2.contourArea(c, oriented=True) > 8 for c in contours):
            return None
    return score, mark, dx, dy, h


@lru_cache(maxsize=1)
def _joined_templates():
    """Draw mf and MF at the scale of ten pixels per staff space."""
    m = [[(1, 29), (1, 7), (2, 19), (4, 15), (6, 15), (9, 20), (9, 25), (11, 15), (13, 14), (16, 17), (19, 23)]]
    f = [[(10, 0), (6, 1), (2, 5), (1, 14), (3, 25), (4, 34)], [(-5, 21), (4, 21), (11, 18)]]
    upper_m = [[(0, 28), (4, 7), (11, 23), (19, 6), (20, 28)]]
    upper_f = [[(0, 30), (3, 8), (16, 0)], [(1, 14), (10, 12)]]
    templates = []
    for first, last in ((m, f), (upper_m, upper_f)):
        for gap in (24, 31):
            for stroke in (1, 2):
                ink = np.zeros((39, 52), np.uint8)
                for offset, letter in ((3, first), (3 + gap, last)):
                    for path in letter:
                        points = np.int32([(x + offset, y + 3) for x, y in path])
                        cv2.polylines(ink, [points], False, 255, stroke)
                x, y, w, h = cv2.boundingRect(ink)
                templates.append(cv2.GaussianBlur(ink[y:y + h, x:x + w], (3, 3), 0.85))
    return templates


def _joined_mf(page: np.ndarray, scale: float, staves: list[dict]):
    """Find adjacent stems above a staff when a slur or text touches a handwritten mf."""
    height, width = page.shape
    vertical = cv2.morphologyEx((page > 85).astype(np.uint8), cv2.MORPH_OPEN, np.ones((12, 1), np.uint8))
    contours, _ = cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    stems = []
    for x, y, w, h in map(cv2.boundingRect, contours):
        if w > 6 or h > 47:
            continue
        x, y = x + w // 2, y + h // 2
        if any(s['x0'] * scale <= x <= s['x1'] * scale and 4 < s['rows'][0] * scale - y < 35 for s in staves):
            stems.append((x, y))
    for x, y in stems:
        for right, top in stems:
            if not (12 <= right - x <= 33 and abs(top - y) < 13):
                continue
            a, b = (x + right) // 2, (y + top) // 2
            if not (38 <= a <= width - 38 and 32 <= b <= height - 32):
                continue
            patch = page[b - 32:b + 32, a - 38:a + 38]
            slur = cv2.morphologyEx(patch, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))
            patch = cv2.GaussianBlur(cv2.subtract(patch, slur), (3, 3), 0.85)
            best = 0.63
            position = None
            for tile in _joined_templates():
                _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(patch, tile, cv2.TM_CCOEFF_NORMED))
                if score > best:
                    h, w = tile.shape
                    position = (round((a - 38 + dx + w / 2) / scale), round((b - 32 + dy + h / 2) / scale), 'mf')
                    best = score
            if position:
                yield position


def _curved_f(ink: np.ndarray, space: float, staves: list[dict]):
    """Use a crossbar to locate a cursive f that touches a staff line or a barline."""
    scale = min(1.0, 10 / space)
    page = cv2.resize(ink * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    yield from _joined_mf(page, scale, staves)
    bars = cv2.morphologyEx((page > 96).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 12), np.uint8))
    contours, _ = cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    strong, weak = [], []
    for x, y, w, h in map(cv2.boundingRect, contours):
        if not 17 <= w <= 43 or not 1 < h < 12:
            continue
        x, y = x + w // 2, y + h // 2
        if not (28 <= x < page.shape[1] - 28 and 24 <= y < page.shape[0] - 24):
            continue
        if not _near_staff(x / scale, y / scale, space, staves):
            continue
        patch = page[y - 24:y + 24, x - 28:x + 28]
        if patch[14:21, 21:35].mean() < 35 or patch[27:34, 21:35].mean() < 35:
            continue
        match = _curved_at(patch, w)
        if not match:
            continue
        score, mark, dx, dy, height = match
        point = (round((x + dx) / scale), round((y + dy) / scale), mark)
        if height >= 30:
            if score >= (0.69 if mark == 'f' else 0.65):
                strong.append(point)
        elif score >= 0.67:
            strong.append(point)
        elif (mark == 'f' and w >= 19) or (mark == 'ff' and score > 0.64):
            weak.append(point)
    yield from strong
    if sum(mark == 'f' for _, _, mark in strong) >= 2:
        yield from weak


def _adjacent_staff(x: int, y: int, space: float, staves: list[dict]) -> int:
    for i in range(1, len(staves) - 1):
        short = staves[i]
        if abs(y - short['rows'][2]) > 2.35 * space or not short['x0'] <= x <= short['x1']:
            continue
        neighbors = (i - 1, i + 1)
        width = short['x1'] - short['x0']
        if all(staves[j]['x1'] - staves[j]['x0'] > 2 * width and staves[j]['x0'] <= x <= staves[j]['x1']
               and 2.35 * space <= abs(staves[j]['rows'][2] - y) <= 10 * space for j in neighbors):
            return min(neighbors, key=lambda j: abs(staves[j]['rows'][2] - y))
    return -1


def _repeat_letters(ink: np.ndarray, space: float, staves: list[dict], seeds: list[tuple], found: list[dict]):
    """Find repeated printed dynamics when a tie or another symbol touches the letters."""
    groups = {}
    for x, y, w, h, mark, score in seeds:
        if score >= 0.79 and mark in LEVELS:
            groups.setdefault(mark, []).append((score, x, y, w, h))
    groups = {name: group for name, group in groups.items() if len(group) >= 2 or group[0][0] > 0.90}
    if not groups:
        return
    scale = min(1.0, 10 / space)
    page = cv2.resize(ink * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    page = cv2.GaussianBlur(page, (3, 3), 0.55)
    candidates = []
    for mark, group in groups.items():
        for _, x, y, w, h in sorted(group, key=lambda sample: -sample[0])[:2]:
            left, top = round((x - w / 2) * scale), round((y - h / 2) * scale)
            width, height = round(w * scale), round(h * scale)
            if min(width, height) < 5:
                continue
            tile = page[top:top + height, left:left + width]
            scores = cv2.matchTemplate(page, tile, cv2.TM_CCOEFF_NORMED)
            # Two p letters can match only part of a longer run of p letters.
            limit = 0.85 if mark.startswith('p') else 0.81
            if len(group) == 1:
                limit = 0.93
            minimum = 0.73 if len(mark) > 1 else limit
            peaks = (scores > minimum) & (scores == cv2.dilate(scores, np.ones((7, 7), np.uint8)))
            for py, px in np.argwhere(peaks):
                score = scores[py, px]
                if score <= limit:
                    # A time signature can cover the left edge of the first letter.
                    edge = round(0.15 * width)
                    part = page[py:py + height, px + edge:px + width]
                    score = cv2.matchTemplate(part, tile[:, edge:], cv2.TM_CCOEFF_NORMED)[0, 0]
                    if score < 0.94:
                        continue
                cx, cy = round((px + width / 2) / scale), round((py + height / 2) / scale)
                owner = -1
                if not _near_staff(cx, cy, space, staves):
                    # A group of ties and wedges can look like a short staff between two long staves.
                    owner = _adjacent_staff(cx, cy, space, staves)
                    if owner < 0:
                        continue
                candidates.append((score, cx, cy, w, mark, owner))
    # The final p of an mp can also match the single-letter template.
    for _, x, y, w, mark, owner in sorted(candidates, reverse=True):
        if not any(abs(m['x'] - x) < max(1.8 * space, 0.75 * w) and abs(m['y'] - y) < 1.2 * space for m in found):
            found.append({'x': x, 'y': y, 'mark': mark})
            if owner >= 0:
                found[-1]['staff'] = owner


def _closed_middle(ink: np.ndarray, box: tuple) -> bool:
    """A lyric such as "dan." has a closed letter after d. The i in dim. has no enclosed space."""
    x, y, width, height, _ = box
    left, top = round(x - width / 2), round(y - height / 2)
    crop = ink[top:top + height, left:left + width]
    contours, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        a, _, w, _ = cv2.boundingRect(contour)
        if 0.30 * width < a + w / 2 < 0.68 * width and cv2.contourArea(contour, oriented=True) > 0.03 * height**2:
            return True
    return False


def _dotted_letter(ink: np.ndarray, box: tuple) -> bool:
    """The lyric "distress." contains a dotted i. The abbreviation decresc. has no dotted letter."""
    x, y, w, h, _ = box
    left, top = round(x - w / 2), round(y - h / 2)
    contours, _ = cv2.findContours(ink[top:top + h, left:left + w], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return any(a > 0.12 * w and b + dy < 0.35 * h and min(dx, dy) > 0.08 * h
               for a, b, dx, dy in map(cv2.boundingRect, contours))


def _terminal_period(ink: np.ndarray, box: tuple, *, check_left: bool = True) -> bool:
    """A period can confirm a small abbreviation when the letters lose detail."""
    x, y, width, height, _ = box
    # The last word of a copyright notice can also have a period.
    if check_left and _word_start(ink[:, ::-1], ink.shape[1] - x, y, width, height):
        return False
    left, top = round(x - width / 2), round(y - height / 2)
    crop = ink[top:top + height, left:left + width]
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return any(a + w == width and b > 0.48 * height and 0.10 * height < h < 0.46 * height
               and 0.55 < w / h < 1.8 for a, b, w, h in map(cv2.boundingRect, contours))


def _letter_pairs(ink: np.ndarray, space: float, staves: list[dict]):
    """Use the intact letter when a beam, comma, or slur touches part of an mp or mf."""
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = {}
    for x, y, w, h in map(cv2.boundingRect, contours):
        if not (1.32 * space < w < 2.24 * space and 0.96 * space < h < 2.1 * space):
            continue
        if not _near_staff(x + w / 2, y + h / 2, space, staves):
            continue
        if 1.30 < w / h < 1.75:
            # The first m ends at the baseline. The f extends above and below the m.
            crops = [('mp', x, y, round(1.75 * w), round(1.47 * h)),
                     ('mf', x, y - round(0.4 * h), round(1.86 * w), round(1.92 * h))]
        elif 0.78 < w / h < 0.99:
            crops = [('mp', x - w, y, 2 * w, h)]
        else:
            continue
        for name, a, b, dx, dy in crops:
            if a < 0 or b < 0 or a + dx > ink.shape[1] or b + dy > ink.shape[0]:
                continue
            crop = ink[b:b + dy, a:a + dx].copy()
            if not 0.15 < cv2.countNonZero(crop) / crop.size < 0.57:
                continue
            if name == 'mp':
                # Only the p descends below the baseline. Remove other ink around its foot.
                crop[round(0.65 * dy):, :round(0.42 * dx)] = 0
                crop[round(0.75 * dy):, round(0.8 * dx):] = 0
                # The lyric syllable "mor" has no stroke below the o.
                if not crop[round(0.8 * dy):].any():
                    continue
            boxes[a, b, dx, dy, name] = _feature(crop)
    if not boxes:
        return
    names, ratios, features, _ = _templates()
    scores = cv2.gemm(np.stack(list(boxes.values())), features, 1, None, 0, flags=cv2.GEMM_2_T)
    aspects = np.array([w / h for x, y, w, h, name in boxes])
    scores -= 0.21 * np.abs(np.log(aspects[:, None] / ratios))
    for (x, y, w, h, name), row in zip(boxes, scores):
        j = row.argmax()
        if names[j] != name or row[j] <= 0.81:
            continue
        cx, cy = x + w / 2, y + h / 2
        if name == 'mp' and _word_start(ink[:, ::-1], ink.shape[1] - cx, cy, w, space):
            # The letters mp occur in "temp" and "lamp". A narrow beam may also touch the m.
            left = ink[y:y + h, max(0, x - round(0.95 * space)):x]
            if w < 3.0 * space or (left.size and left.mean() > 0.20):
                continue
            # In "tempo" the o follows mp at the height of the m. A slur lies below the m.
            right = ink[round(cy - 0.60 * space):round(cy + 0.12 * space), x + w:x + w + round(1.15 * space)]
            if right.size and right.mean() > 0.20:
                continue
        yield cx, cy, w, name


@lru_cache(maxsize=1)
def _abbreviations():
    with np.load(Path(__file__).with_name('dynamic_templates.npz'), allow_pickle=False) as data:
        return data['words'], data['word_ratios'], data['word_features'].astype(np.float32) / 700


def _short_words(ink: np.ndarray, space: float, boxes: list[tuple]):
    """Keep the spelling and modifier when a score uses cres. or decres."""
    candidates = [b for b in boxes if 2.7 < b[2] / b[3] < 7.0 and b[3] < 1.7 * space]
    if not candidates:
        return
    names, ratios, features = _abbreviations()
    scores = cv2.gemm(np.stack([b[4] for b in candidates]), features, 1, None, 0, flags=cv2.GEMM_2_T)
    aspects = np.array([b[2] / b[3] for b in candidates])
    scores -= 0.32 * np.abs(np.log(aspects[:, None] / ratios))
    for box, row in zip(candidates, scores):
        j = row.argmax()
        text = str(names[j])
        name = word_mark(text)
        if not name or row[j] < 0.85:
            continue
        x, y, w, h, _ = box
        left, top, right, bottom = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        if not _terminal_period(ink, box, check_left=False):
            continue
        for a, b, dx, dy, _ in boxes:
            if not (0 <= left - a - dx / 2 <= 1.4 * h and abs(b - y) < 0.5 * h and dx > 1.3 * h):
                continue
            # A separate dot or accent can lie outside the connected box for piu or più.
            u, v = round(a - dx / 2), max(0, round(b - dy))
            crop = ink[v:round(b + dy / 2), u:u + dx]
            _, offset, width, height = cv2.boundingRect(crop)
            if not height:
                continue
            values = features @ _feature(crop[offset:]) - 0.32 * np.abs(np.log(width / height / ratios))
            k = values.argmax()
            combined = f'{names[k]} {text}'
            if values[k] > 0.84 and word_mark(combined) == name:
                text = combined
                left, top, bottom = u, min(top, v + offset), max(bottom, b + dy / 2)
                break
        if ' ' in text or _terminal_period(ink, box):
            yield dict(mark=name, text=text, x=x, y=y, box=[left, top, right, bottom])


def _leading_tip(ink: np.ndarray, x: float, y: float, space: float) -> dict | None:
    """Find a short closing wedge immediately to the left of a soft level."""
    from .articulations import _accent

    left, top = max(0, round(x - 4 * space)), max(0, round(y - 1.25 * space))
    crop = ink[top:round(y + 1.25 * space), left:round(x)]
    if not crop.size:
        return None
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8))
    for index, (a, b, w, h, _) in enumerate(boxes[1:], 1):
        center = top + b + h / 2
        right = left + a + w
        if (not a or not b or not 0.55 * space < w < 1.4 * space or not 0.65 * h < w < 1.3 * h
                or not 0.7 * space < h < 1.45 * space or abs(center - y) > 0.4 * space
                or not 1.1 * space < x - right < 2.5 * space):
            continue
        if _accent(labels[b:b + h, a:a + w] == index):
            return dict(x=float(left + a), x2=float(right), y=float(center))
    return None


def without_level_letters(heads: list[dict], marks: list[dict]) -> list[dict]:
    """Exclude a loop inside a printed dynamic if its stem belongs to a letter or an adjacent note."""
    boxes = [(m.get('mark', ''), m['level_box']) for m in marks if 'level_box' in m]
    if not boxes:
        return heads

    def is_letter(head):
        if abs(head['place']) < 4.75 or len(head['stems']) != 1:
            return False
        stem = head['stems'][0]
        for name, (left, top, right, bottom) in boxes:
            if not (left <= head['x0'] and head['x1'] <= right and top <= head['y0'] and head['y1'] <= bottom
                    and left <= stem['x'] <= right):
                continue
            # The upper loop of an italic f can look like a small note in the first space below the staff.
            height = bottom - top
            if ('f' in name and head['place'] < 0 and stem.get('direction') == 'down'
                    and head['y1'] <= top + 0.3 * height and bottom - 0.2 * height <= stem['end'] <= bottom
                    and (not head['hollow'] or head['y1'] - head['y0'] < 0.2 * height)):
                return True
            if abs(head['place']) < 6 or head['hollow']:
                continue
            if top <= stem['end'] <= bottom:
                return True
            # A letter just beyond a stem can look like another note that uses the same stem in reverse.
            if stem.get('direction') and shared_stem(head, stem):
                return True
        return False

    def shared_stem(head, stem):
        margin = (head['y1'] - head['y0'] + 1) / 2
        for other in heads:
            if (other['staff'] != head['staff'] or abs(other['place']) > 4
                    or not other['x0'] <= stem['x'] <= other['x1']
                    or not other['y0'] <= stem['end'] <= other['y1']):
                continue
            for own in other['stems']:
                if (own['direction'] != stem['direction'] and head['x0'] <= own['x'] <= head['x1']
                        and head['y0'] - margin <= own['end'] <= head['y1'] + margin):
                    return True
        return False

    return [head for head in heads if not is_letter(head)]


def detect(layers: dict, staves: list[dict]) -> list[dict]:
    """Return each dynamic mark and its center in clean page coordinates."""
    if not staves:
        return []
    ink, space = layers['ink'], layers['space']
    seeds = list(_parenthesized(ink, space, staves))
    found = _repeat_parentheses(ink, space, staves, seeds)
    for item in found:
        if item['mark'] in LEVELS:
            item['parentheses'] = True
        else:
            item['text'] = f"({item['mark']})"
    printed = []
    boxes = list(_boxes(ink, space, staves))
    if boxes:
        names, ratios, features, limits = _templates()
        xs, ys, widths, heights, vectors = zip(*boxes)
        aspects = np.divide(widths, heights)
        scores = _scores(vectors, aspects, features, ratios)
        for i, j in enumerate(scores.argmax(axis=1)):
            if scores[i, j] < limits[j]:
                if names[j] not in WORDS or heights[i] >= 1.2 * space:
                    continue
                if not ((scores[i, j] > 0.70 and _terminal_period(ink, boxes[i]))
                        or (names[j] == 'cresc.' and scores[i, j] > 0.64 and _small_cresc(ink, boxes[i]))):
                    continue
            if names[j] == 'decresc.':
                if _dotted_letter(ink, boxes[i]) or (scores[i, j] < 0.82 and not _terminal_period(ink, boxes[i])):
                    continue
            if names[j] == 'dim.' and scores[i, j] < 0.84 and _closed_middle(ink, boxes[i]):
                continue
            if names[j] == 'f' and (heights[i] < space or (heights[i] < 1.5 * space and scores[i, j] < 0.86)
                                    or (scores[i, j] <= 0.92 and _word_start(ink, xs[i], ys[i], widths[i], space))):
                continue
            if not any(abs(m['x'] - xs[i]) < space and abs(m['y'] - ys[i]) < space for m in found):
                if names[j] == 'mp' and _paired_bowls(ink, boxes[i]):
                    # Do not use a damaged pp as a template for other letters on the page.
                    found.append({'x': xs[i], 'y': ys[i], 'mark': 'pp'})
                    continue
                level = {'x': xs[i], 'y': ys[i], 'mark': str(names[j])}
                # Use only close matches to a complete group of letters to exclude possible notes.
                if names[j] in LEVELS and len(names[j]) > 1 and scores[i, j] >= 0.95:
                    dx, dy = widths[i] / 2, heights[i] / 2
                    level['level_box'] = (xs[i] - dx, ys[i] - dy, xs[i] + dx, ys[i] + dy)
                found.append(level)
                printed.append((xs[i], ys[i], widths[i], heights[i], str(names[j]), scores[i, j]))
    for x, y, w in _double_f(boxes, space, staves[0]['rows'][0]):
        if not any(abs(m['x'] - x) < w / 2 and abs(m['y'] - y) < space for m in found):
            found.append({'x': x, 'y': y, 'mark': 'ff'})
    for item in _short_words(ink, space, boxes):
        if not any(abs(m['x'] - item['x']) < space and abs(m['y'] - item['y']) < space for m in found):
            found.append(item)
    for x, y, w, mark in _unruled_marks(ink, space, staves):
        if not any(abs(m['x'] - x) < max(space, w / 2) and abs(m['y'] - y) < space for m in found):
            found.append({'x': x, 'y': y, 'mark': mark})
    if layers.get('grey') is not None:
        found.extend(_opening_mp(layers['grey'], space, staves[0]))
        for x, y, w, mark in _pen_marks(layers['grey'], space, staves):
            if not any(abs(m['x'] - x) < max(space, w / 2) and abs(m['y'] - y) < space for m in found):
                found.append({'x': x, 'y': y, 'mark': mark})
    for x, y, w, mark in _piano_on_line(ink, staves):
        if not any(abs(m['x'] - x) < max(space, w / 2) and abs(m['y'] - y) < space for m in found):
            found.append({'x': x, 'y': y, 'mark': mark})
    _repeat_letters(ink, space, staves, printed, found)
    for x, y, mark in _curved_f(ink, space, staves):
        if not any(abs(m['x'] - x) < 2 * space and abs(m['y'] - y) < 1.2 * space for m in found):
            found.append({'x': x, 'y': y, 'mark': mark})
    # Partial letter pairs can resemble a complete pp. Keep the complete mark when the boxes overlap.
    for x, y, w, mark in _letter_pairs(ink, space, staves):
        if not any(abs(m['x'] - x) < max(space, w / 2) and abs(m['y'] - y) < space for m in found):
            found.append({'x': x, 'y': y, 'mark': mark})
    for level in found:
        if level['mark'] in ('p', 'pp', 'ppp', 'mp'):
            tip = _leading_tip(ink, level['x'], level['y'], space)
            if tip:
                level['leading_tip'] = tip
    return found
