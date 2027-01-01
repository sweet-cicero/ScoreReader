"""Read a single row of Byzantine notation below an alternate version label."""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from .byzantine import BYZ_BASE_DIA


@dataclass(frozen=True)
class Excerpt:
    left: float
    right: float
    center: float
    size: float
    vou: float | None

    def matches(self, row: dict) -> bool:
        """Check the image row against the printed neumes in the PDF."""
        cols = row['cols']
        return ('lyr_y0' in row and len(cols) >= 5 and row['n_wide'] >= 5
                and abs(row['yc'] - self.center) < self.size
                and abs(cols[0][0] - self.left) < self.size
                and abs(cols[-1][1] - self.right) < self.size)

    def attach(self, events: list[dict]) -> None:
        if self.vou is None or not events:
            return
        start = min(range(len(events)), key=lambda i: abs(events[i]['cx'] - self.vou))
        if abs(events[start]['cx'] - self.vou) < self.size:
            for event in events[start:]:
                event['ison_mark'] = BYZ_BASE_DIA['Vou']


def _vou(grey: np.ndarray, char: dict, sx: float, sy: float) -> float | None:
    # Subset fonts change character codes. Check the two holes in beta and the hole in the OU ligature.
    x, y, size = char['x0'] * sx, char['top'] * sy, char['size'] * sy
    x0 = round(x - 1.3 * size)
    y0 = round(y - 1.3 * size)
    if x0 < 0 or y0 < 0 or size < 30:
        return None
    mask = (grey[y0:round(y - 0.4 * size), x0:round(x)] >= 170).astype(np.uint8)
    if not mask.size:
        return None
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    holes = sorted((cx, cy) for (a, b, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
                   if a > 0 and b > 0 and a + w < mask.shape[1] and b + h < mask.shape[0]
                   and 0.07 * size < w < 0.2 * size and 1 < h < 0.13 * size)
    if len(holes) != 3:
        return None
    (ax, ay), (bx, by), (cx, cy) = holes
    if (bx - ax < 0.05 * size and 0.06 * size < abs(by - ay) < 0.16 * size
            and 0.27 * size < cx - bx < 0.46 * size and min(ay, by) <= cy <= max(ay, by)):
        return float(x0 + (ax + cx) / 2)
    return None


def read(chars: list[dict], words: list[dict], grey: np.ndarray, sx: float, sy: float) -> Excerpt | None:
    """Check the label and the music font before permitting a single row."""
    neumes = [c for c in chars if c['fontname'].endswith('BZByzantina')
              and c['x1'] - c['x0'] >= 0.4 * c['size']]
    if len(neumes) < 5:
        return None
    size = neumes[0]['size']
    top = min(c['top'] for c in neumes)
    if max(c['top'] for c in neumes) - top > 0.75 * size:
        return None
    left = min(c['x0'] for c in neumes)
    right = max(c['x1'] for c in neumes)
    band = sorted((w for w in words if top + 0.7 * size <= w['top'] <= top + 1.7 * size),
                  key=lambda w: w['x0'])
    if len(band) < 5 or not re.fullmatch(r'Alternat(?:e|ive) version:', ' '.join(
            w['text'] for w in band[:2]), re.I):
        return None
    if band[2]['x0'] < left or band[-1]['x0'] > right + size:
        return None

    # Keep the label out of the lyrics. A PDF word can contain two sung syllables.
    lyrics = []
    for word in band[2:]:
        match = re.fullmatch(r'([A-Za-z]+)-([A-Za-z]+)', word['text'])
        if match:
            first, last = match.groups()
            split = word['x0'] + (word['x1'] - word['x0']) * (len(first) + 0.5) / len(word['text'])
            lyrics.extend((dict(word, text=first + '-', x1=split), dict(word, text='-' + last, x0=split)))
        else:
            if lyrics and lyrics[-1]['text'].endswith('-') and word['text'].isalpha():
                word = dict(word, text='-' + word['text'])
            lyrics.append(word)
    # The direction reader needs the first two words before it assigns the lyrics.
    words[:] = [w for w in words if w not in band[2:]] + lyrics
    cues = [c for c in chars if c['fontname'].endswith('BZIson') and abs(c['top'] - top) < size]
    vou = _vou(grey, cues[0], sx, sy) if len(cues) == 1 else None
    return Excerpt(left * sx, right * sx, (top + 0.5 * size) * sy, size * sy, vou)
