"""Read ornaments, segnos, and codas from the ink outside the staff."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .scan_dynamics import is_fortissimo


@lru_cache(maxsize=1)
def _templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(Path(__file__).with_name('ornament_templates.npz'), allow_pickle=False) as data:
        return data['names'], data['ratios'], data['features'].astype(np.float32) / 700


def _feature(crop: np.ndarray) -> np.ndarray:
    """Compare the ink distribution after a change in print size or stroke width."""
    image = cv2.resize(crop.astype(np.float32), (18, 16), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (5, 5), 0.83)
    image -= image.mean()
    return image.ravel() / max(0.01, np.linalg.norm(image))


def _boxes(ink: np.ndarray, staves: list[dict], space: float):
    mask = np.zeros(ink.shape, np.uint8)
    for staff in staves:
        rows, gap = staff['rows'], staff.get('space', space)
        x0 = max(0, round(staff['x0'] - 2 * gap))
        x1 = min(ink.shape[1], round(staff['x1'] + 2 * gap))
        y0 = max(0, round(rows[0] - 9 * gap))
        y1 = min(ink.shape[0], round(rows[4] + 6 * gap))
        mask[y0:y1, x0:x1] = ink[y0:y1, x0:x1]

    # A beam on the outer staff line can touch the lower tips of a mordent.
    # Remove long strokes only from the mask that supplies the bounding boxes.
    for staff in staves:
        rows, gap = staff['rows'], staff.get('space', space)
        top, bottom = round(rows[0]), round(rows[4])
        mask[top:bottom, max(0, int(staff['x0'])):int(staff['x1'])] = 0
        edge = round(0.5 * gap)
        kernel = np.ones((1, 2 * round(1.6 * gap) + 1), np.uint8)
        for band in (mask[max(0, top - edge):top], mask[bottom:bottom + edge]):
            if band.size:
                band[cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel) != 0] = 0

    # A segno has two detached dots. Some fonts also separate the letters of the trill.
    radius = max(1, round(0.145 * space))
    joined = cv2.dilate(mask, np.ones((1, 2 * radius + 1), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        x += radius
        width -= 2 * radius
        if width < 8 or height < 5 or not 0.24 <= width / height <= 3.8:
            continue
        cx, cy = x + width / 2, y + height / 2
        staff = min(staves, key=lambda s: abs(cy - s['rows'][2]))
        gap = staff.get('space', space)
        if not 0.9 * gap <= width <= 6 * gap or not 0.52 * gap <= height <= 6.6 * gap:
            continue
        crop = ink[y:y + height, x:x + width]
        if 0.1 <= cv2.countNonZero(crop) / crop.size <= 0.88:
            yield cx, cy, width, height, gap, _feature(crop)


def _coda(ink: np.ndarray, x: float, y: float, width: int, height: int) -> bool:
    # A cross divides the ring into four openings. A damaged scan can lose one opening.
    left, top = round(x - width / 2), round(y - height / 2)
    crop = ink[top:top + height, left:left + width]
    _, _, stats, _ = cv2.connectedComponentsWithStats((crop == 0).astype(np.uint8), connectivity=4)
    return sum(1 for u, v, w, h, area in stats[1:] if u and v and u + w < width and v + h < height
               and area >= 0.005 * crop.size) >= 3


def _hard_chromatic_pa(ink: np.ndarray, x: float, y: float, width: int, height: int) -> bool:
    """A hard chromatic fthora has a central ring with a descending stroke through it."""
    left, top = round(x - width / 2), round(y - height / 2)
    crop = ink[top:top + height, left:left + width]
    # A turn has open curls. The stroke through the ring leaves two enclosed spaces.
    _, _, stats, centers = cv2.connectedComponentsWithStats((crop == 0).astype(np.uint8), connectivity=4)
    holes = [(cx, cy) for (u, v, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
             if u and v and u + w < width and v + h < height and area >= 0.025 * crop.size]
    if len(holes) != 2:
        return False
    (upper_x, upper_y), (lower_x, lower_y) = sorted(holes, key=lambda p: p[1])
    if not (0.45 * width <= upper_x <= 0.61 * width and 0.39 * width <= lower_x < upper_x
            and 0.12 * height < upper_y < 0.42 * height and 0.58 * height < lower_y < 0.88 * height):
        return False
    # A ledger line through a whole note lacks the round ends on the stroke.
    side = round(0.14 * width)
    half = height // 2
    for patch in (crop[:, :side], crop[::-1, -side:]):
        if np.count_nonzero(patch.any(axis=1)) < 0.4 * height:
            return False
        # The curves point down on the left and up on the right. A breve has straight ends.
        if np.count_nonzero(patch[-half:]) <= 1.08 * np.count_nonzero(patch[:half]):
            return False
    return cv2.connectedComponents(crop)[0] == 2


def _ledger_head(ink: np.ndarray, staves: list[dict], x: float, y: float,
                 width: int, height: int, gap: float) -> bool:
    """A ledger line across a blurred notehead can resemble a mordent."""
    if width > 2.5 * gap or height > 1.5 * gap:
        return False
    staff = min(staves, key=lambda s: abs(s['rows'][2] - y))
    distance = abs(y - staff['rows'][2]) / gap
    if distance < 2.75 or abs(distance - round(distance)) > 0.25:
        return False
    left, top = round(x - width / 2), round(y - height / 2)
    # The zigzag of a mordent has gaps along the horizontal axis.
    middle = ink[top + height // 3:top + height - height // 3, left:left + width]
    return np.count_nonzero(middle, axis=1).max() >= 0.9 * width


def detect(layers: dict, staves: list[dict]) -> list[dict]:
    """Return the mark name and the center of each mark in clean page coordinates."""
    return locate(layers, staves)[0]


_Box = tuple[int, int, int, int]


def locate(layers: dict, staves: list[dict]) -> tuple[list[dict], list[_Box]]:
    """Keep the symbol bounds for note recognition. Export only the mark names and positions."""
    if not staves:
        return [], []
    space = layers['space']
    # At low resolution, the threshold for faint staff lines can fill the loops of a turn.
    if space < 18 and 'grey' in layers:
        ink = cv2.threshold(layers['grey'], 0, 1, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)[1]
    else:
        ink = np.asarray(layers['ink'], dtype=np.uint8)
    boxes = list(_boxes(ink, staves, space))
    if not boxes:
        return [], []
    names, ratios, features = _templates()
    xs, ys, widths, heights, gaps, vectors = zip(*boxes)
    aspects = np.asarray(widths) / np.asarray(heights)
    scores = cv2.gemm(np.stack(vectors), features, 1, None, 0, flags=cv2.GEMM_2_T)
    scores -= 0.30 * np.abs(np.log(aspects[:, None] / ratios))
    result, bounds = [], []
    for i, j in enumerate(scores.argmax(axis=1)):
        mark = str(names[j])
        gap = gaps[i]
        navigation = mark in ('coda', 'segno')
        if navigation:
            if heights[i] < 1.65 * gap or widths[i] < 1.2 * gap:
                continue
        elif heights[i] > 3 * gap or widths[i] > 4 * gap:
            continue
        if (2.0 <= aspects[i] <= 3.45 and 0.65 * gap <= heights[i] <= 1.6 * gap
                and _hard_chromatic_pa(ink, xs[i], ys[i], widths[i], heights[i])):
            result.append({'x': xs[i], 'y': ys[i], 'mark': 'fthora-hard-chromatic-pa'})
            continue
        # One pixel of extra ink can close the loops of a small turn.
        small_turn = gap < 12 and aspects[i] > 1.6 and mark in ('turn', 'inverted-turn')
        if scores[i, j] >= (0.73 if navigation or small_turn else 0.815):
            if mark == 'segno':
                # A small pair of f letters can resemble the diagonal stroke and dots of a segno.
                x, y = round(xs[i] - widths[i] / 2), round(ys[i] - heights[i] / 2)
                if is_fortissimo(ink[y:y + heights[i], x:x + widths[i]]):
                    continue
            if mark == 'coda' and not _coda(ink, xs[i], ys[i], widths[i], heights[i]):
                continue
            if mark == 'mordent' and _ledger_head(ink, staves, xs[i], ys[i], widths[i], heights[i], gap):
                continue
            result.append({'x': xs[i], 'y': ys[i], 'mark': mark})
            left = round(xs[i] - widths[i] / 2)
            top = round(ys[i] - heights[i] / 2)
            bounds.append((left, top, left + widths[i], top + heights[i]))
    return sorted(result, key=lambda m: m['x']), bounds


def without_symbol_heads(ink: np.ndarray, staves: list[dict], heads: list[dict], bounds: list[_Box]) -> list[dict]:
    """Exclude the loops and strokes of a separate symbol above a note with a downward stem."""
    remove = set()
    for left, top, right, bottom in bounds:
        def inside(stem):
            x, tip = stem.get('x'), stem.get('end')
            return x is not None and tip is not None and left <= x < right and top <= tip < bottom

        for index, staff in enumerate(staves):
            line, sp = staff['rows'][0], staff['space']
            if bottom >= line:
                continue
            column = [h for h in heads if h['staff'] == index and left <= h['cx'] < right]
            for note in column:
                # The note can sit on the first ledger line. Check the gap above the head itself.
                y = note['cy']
                if not (line - 1.25 * sp < y < line + sp and 0.5 * sp < y - bottom < 1.25 * sp):
                    continue
                gap = ink[bottom:round(min(y, line)), left:right]
                if not gap.size or gap.any(axis=1).all():
                    continue
                stems = note.get('stems', ())
                down = [s for s in stems if s['direction'] == 'down' and s.get('x') is not None]
                if not down:
                    continue
                if len(stems) == 2 and any(s['direction'] == 'up' and inside(s) for s in stems):
                    note['stems'] = [s for s in stems if s['direction'] == 'down']
                    note.get('tails', {}).pop('up', None)

                def shared(stem):
                    # Two traces of the same stroke can follow opposite edges of the ink.
                    if stem['direction'] != 'down' or stem.get('x') is None or stem.get('end') is None:
                        return False
                    return any(s.get('end') is not None and abs(stem['x'] - s['x']) <= 0.12 * sp
                               and abs(stem['end'] - s['end']) < sp for s in down)

                # The reader can attach a loop to the same stem as the note below it.
                for head in column:
                    if not top <= head['cy'] < bottom or abs(head['cx'] - note['cx']) >= 0.8 * sp:
                        continue
                    if all(inside(s) or shared(s) for s in head.get('stems', ())):
                        remove.add(id(head))
    return [h for h in heads if id(h) not in remove] if remove else heads
