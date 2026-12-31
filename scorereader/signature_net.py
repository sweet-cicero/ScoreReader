"""Count sharps and flats at the start of a scanned staff.

The network sees a strip that starts just before the left staff edge.
It returns a sequence of blank, sharp, or flat predictions. Check a blank result against the clef and the other staves.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def weights() -> dict[str, np.ndarray] | None:
    """Load the small CPU model only when a page disagrees with its book."""
    path = Path(__file__).with_suffix('.npz')
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _strip(grey: np.ndarray, staff: dict) -> np.ndarray:
    # Put the middle line at row 32. Each staff space occupies eight pixels.
    scale = 8.0 / float(staff['space'])
    matrix = np.array([[scale, 0, 2 - scale * staff['x0']],
                       [0, scale, 32 - scale * staff['rows'][2]]], dtype=np.float32)
    return 255 - cv2.warpAffine(grey, matrix, (128, 64), flags=cv2.INTER_LINEAR, borderValue=255)


def _conv(x, kernel, bias, stride_y, stride_x, pad_y, pad_x):
    count, channels, height, width = kernel.shape
    if pad_y or pad_x:
        x = np.pad(x, ((0, 0), (pad_y, pad_y), (pad_x, pad_x), (0, 0)))
    patches = np.lib.stride_tricks.sliding_window_view(x, (height, width), axis=(1, 2))
    patches = patches[:, ::stride_y, ::stride_x]
    flat = np.ascontiguousarray(patches).reshape(-1, channels * height * width)
    result = flat @ kernel.reshape(count, -1).T + bias
    return result.reshape(*patches.shape[:3], count)


def decode(classes) -> int | None:
    """Count consecutive predictions of the same sign once. Reject mixed or impossible counts."""
    previous = count = 0
    for label in classes:
        if label and label != previous:
            if (count > 0 and label == 2) or (count < 0 and label == 1):
                return None
            count += 1 if label == 1 else -1
        previous = label
    return count if abs(count) <= 7 else None


def predict(layers: dict, params: dict) -> list[int | None]:
    """Process at most 32 strips together. Each layer specifies the vertical and horizontal strides and padding."""
    steps = ((2, 2, 2, 2), (2, 1, 1, 1), (2, 1, 1, 1), (2, 1, 1, 1),
             (1, 1, 0, 1), (1, 1, 0, 5), (1, 1, 0, 0))
    result = []
    staves = layers['staves']
    for first in range(0, len(staves), 32):
        strips = [_strip(layers['grey'], s) for s in staves[first:first + 32]]
        x = np.asarray(strips, dtype=np.float32)[..., None] / 255
        for i, step in enumerate(steps):
            x = _conv(x, params[f'w{i}'], params[f'b{i}'], *step)
            if i + 1 < len(steps):
                np.maximum(x, 0, out=x)
        result.extend(decode(row) for row in x[:, 0].argmax(axis=2))
    return result


def _transition(staves, rows, readings, book):
    """Check for one change between a signed passage and a passage without a key signature."""
    signs = set(readings) - {0}
    if len(signs) != 1 or None in signs:
        return None
    sign, = signs
    systems = [s['system'] for s in staves]
    printed = [r['key'] for r in rows]
    if readings[-1] == sign:
        # The model must see the new key on every staff. Check one sign sequence per system.
        cut = readings.index(sign)
        if (2 <= cut <= len(rows) - 2 and systems[cut - 1] != systems[cut]
                and not any(printed[:cut]) and all(k == sign for k in readings[cut:])
                and all(k in (0, sign) for k in printed[cut:])):
            confirmed = {systems[i] for i in range(cut, len(rows)) if printed[i] == sign}
            if confirmed == set(systems[cut:]):
                return readings

    # A chant can repeat the time signature at each new phrase.
    # The model can read the first common time symbol as another flat.
    if readings[0] == printed[0] == book and len(set(systems)) == len(rows):
        cut = next((i for i, k in enumerate(printed) if k != book), len(rows))
        if (not any(printed[cut:]) and readings[cut:].count(0) >= 2
                and sum(bool(row.get('time')) for row in rows[cut:]) >= 2):
            return printed
    return None


def book_context(staves: list[dict], rows: list[dict], readings: list[int | None],
                 book: int, tolerance: float) -> tuple[bool, list[int] | None]:
    """Decide whether to read the page independently. Return staff keys for a confirmed change of movement."""
    if readings.count(None) * 2 >= len(rows):
        return False, None
    split = _transition(staves, rows, readings, book)
    if split is not None:
        return True, split
    votes = readings.count(book)
    if votes >= 2 and rows[0]['key'] == book:
        return False, None
    visible = any(row['key'] == book and row['miss'] <= tolerance for row in rows)
    if votes == len(rows) or (votes * 2 >= len(rows) and visible):
        return False, None
    return True, None


def confirm(staves: list[dict], rows: list[dict], keys: list[int], readings: list[int | None],
            tolerance: float) -> list[int]:
    """Require agreement across staves and a matching sequence from the sign detector."""
    def shared(indices):
        signs = [readings[i] for i in indices if readings[i] != 0]
        if len(signs) < 2 or 2 * len(signs) <= len(indices) or len(set(signs)) != 1:
            return None
        key = signs[0]
        if key is None or not any(rows[i]['key'] == key for i in indices):
            return None
        for i in indices:
            row = rows[i]
            if (row['key'] not in (0, key) and row['clef'] and row['clef'] == row.get('key_clef')
                    and not row.get('weak') and row['miss'] <= tolerance):
                return None
        return key

    if len(set(keys)) == 1:
        key = shared(range(len(keys)))
        if key is not None:
            return [key] * len(keys)

    # A page can contain more than one movement. Preserve the boundaries between systems.
    systems = {}
    for i, staff in enumerate(staves):
        systems.setdefault(staff['system'], []).append(i)
    result = list(keys)
    for indices in systems.values():
        key = shared(indices)
        if key is not None:
            for i in indices:
                result[i] = key
    return result
