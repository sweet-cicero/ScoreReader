"""Read dynamic letters and words from the ink outside the staff lines."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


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


def _boxes(ink: np.ndarray, space: float, staves: list[dict]):
    # Join adjacent letters in a mark. Vertical dilation would join a descender to the next staff.
    radius = max(1, round(0.22 * space))
    joined = cv2.dilate(ink, np.ones((1, 2 * radius + 1), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        x += radius
        width -= 2 * radius
        if not (0.60 * space <= height <= 3.8 * space and 0.45 * space <= width <= 11 * space
                and 0.42 <= width / height <= 8):
            continue
        cx, cy = x + width / 2, y + height / 2
        distance = min((abs(cy - staff['rows'][2]) for staff in staves
                        if staff['x0'] - space <= cx <= staff['x1'] + space), default=float('inf'))
        if not 2.35 * space <= distance <= 12 * space:
            continue
        crop = ink[y:y + height, x:x + width]
        if 0.10 <= cv2.countNonZero(crop) / crop.size <= 0.72:
            yield cx, cy, width / height, _feature(crop)


def detect(layers: dict, staves: list[dict]) -> list[dict]:
    """Return each dynamic mark and its center in clean page coordinates."""
    if not staves:
        return []
    boxes = list(_boxes(layers['ink'], layers['space'], staves))
    if not boxes:
        return []
    names, ratios, features, limits = _templates()
    xs, ys, aspects, vectors = zip(*boxes)
    # Retain the aspect ratio separately. A stretched single p can resemble a pair of letters.
    scores = cv2.gemm(np.stack(vectors), features, 1, None, 0, flags=cv2.GEMM_2_T)
    scores -= 0.32 * np.abs(np.log(np.asarray(aspects)[:, None] / ratios))
    return [{'x': xs[i], 'y': ys[i], 'mark': str(names[j])}
            for i, j in enumerate(scores.argmax(axis=1)) if scores[i, j] >= limits[j]]
