"""Generate staff starts from local Verovio glyphs for the key signature model.

Run this tool with a local font directory and a new output directory.
The generator uses separate seeds for training, validation, and two font checks.
"""

from __future__ import annotations

import argparse
import random
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np

SPACE = 16
HEIGHT, WIDTH = 8 * SPACE, 16 * SPACE
FONTS = ('Bravura', 'Leland', 'Gootville', 'Leipzig', 'Petaluma')
gclef, fclef, flat, sharp, natural, quarter, half, whole, common, rest, three, four = [
    'E050',
    'E062',
    'E260',
    'E262',
    'E261',
    'E0A4',
    'E0A3',
    'E0A2',
    'E08A',
    'E4E5',
    'E083',
    'E084',
]


def glyphs(directory: Path, font: str):
    """Render each sign once. Keep its vertical distance from the music font origin."""
    meta = ElementTree.parse(directory / (font + '.xml')).getroot()
    ratio = 4 * SPACE / float(meta.attrib['units-per-em'])
    out = {}
    for code in (gclef, fclef, flat, sharp, natural, quarter, half, whole, common, rest, three, four):
        data = (directory / font / (code + '.xml')).read_text()
        content = f'<svg xmlns="http://www.w3.org/2000/svg" width="160" height="240"><g transform="translate(40,120) scale({ratio})">{data}</g></svg>'
        pic = subprocess.run(
            ['rsvg-convert'], input=content.encode(), stdout=subprocess.PIPE, check=True
        ).stdout
        im = cv2.imdecode(np.frombuffer(pic, dtype=np.uint8), -1)[:, :, 3]
        x, y, w, h = cv2.boundingRect(im)
        assert w > 0 and h > 0
        out[code] = (im[y : y + h, x : x + w].copy(), 120 - y)
    return out


def draw(font, key: int, rng: random.Random, noise, *, hard: bool):
    """Put one target at each signature sign. Add other accidentals to individual notes as negative examples."""
    uniform = rng.uniform
    # Use staff spaces for horizontal offsets. The center line is zero.
    im = np.zeros((HEIGHT, WIDTH), np.uint8)
    rough = rng.random() < 0.52
    space = SPACE * (uniform(0.91, 1.10) if rough else uniform(0.95, 1.05))
    y0 = HEIGHT / 2 + uniform(-0.24, 0.24) * space
    left = uniform(-0.12, 0.72) * space
    line = int(rng.choice((1, 1, 2, 2, 2, 3)))
    for i in range(-2, 3):
        y = round(y0 + space * i + uniform(-0.033, 0.033) * space)
        cv2.line(im, (round(left), y), (WIDTH, y), rng.randint(110, 255), line)
    if rng.random() < 0.67:
        bars = 1 + int(rng.random() < 0.08)
        for step in range(bars):
            edge = round(left + step * 0.37 * space)
            beyond = rng.choice((1.99, 2.24, 4.5))
            cv2.line(
                im,
                (edge, round(y0 - space * beyond)),
                (edge, round(y0 + space * beyond)),
                255,
                rng.choice((1, 2, 3)),
            )
        left += (bars - 1) * space * 0.37

    def glyph(symbol, x, p, sx=1.0, sy=1.0):
        crop, delta = font[symbol]
        width = max(2, round(crop.shape[1] * sx * space / SPACE))
        height = max(2, round(crop.shape[0] * sy * space / SPACE))
        dx = round(x)
        dy = round(y0 + space * (p - sy * delta / SPACE))
        ax = max(dx, 0)
        bx = min(dx + width, WIDTH)
        ay = max(dy, 0)
        by = min(dy + height, HEIGHT)
        if ax < bx and ay < by:
            patch = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
            if rough and symbol in (gclef, fclef, sharp, flat):
                angle = uniform(-13, 13)
                mat = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), angle, 1.0)
                patch = cv2.warpAffine(patch, mat, (width, height))
                if rng.random() < 0.09:
                    patch = cv2.convertScaleAbs(patch, alpha=uniform(0.32, 0.77))
            part = im[ay:by, ax:bx]
            np.maximum(part, patch[ay - dy : by - dy, ax - dx : bx - dx], out=part)
        return width

    bass = rng.random() < 0.45
    x = left + uniform(0.02, 1.05) * space
    x += glyph(fclef if bass else gclef, x, -1 if bass else 1, uniform(0.62, 1.12), uniform(0.70, 1.18))
    x += uniform(0.03, 2.05 if rough else 1.15) * space
    marks = []
    sign = sharp if key > 0 else flat
    # Vertical positions in staff spaces for a treble clef. Add one space for bass.
    positions = (-2, -0.5, -2.5, -1, 0.5, -1.5, 0) if key > 0 else (0, -1.5, 0.5, -1, 1, -0.5, 1.5)
    sx = uniform(0.71, 1.23)
    sy = uniform(0.6 if rough else 0.83, 1.16)
    gap = uniform(-0.025, 0.98 if rough else 0.21)
    for offset in positions[: abs(key)]:
        size = glyph(
            sign,
            x,
            offset + int(bass) + (uniform(-0.34, 0.34) if rough else uniform(-0.085, 0.085)),
            sx * uniform(0.95, 1.06),
            sy * uniform(0.94, 1.06),
        )
        marks.append(x + size * 0.5)
        x += size + space * gap * uniform(0.60, 1.35)
    x += space * uniform(0.3, 1.78)
    time_choice = rng.random()
    if time_choice < 0.18:
        x += glyph(common, x, 0) + 0.7 * space
    elif time_choice < 0.39:
        glyph(three if rng.random() < 0.5 else four, x, -1)
        x += glyph(four, x, 1) + 0.7 * space
    if rng.random() < 0.12:
        cv2.line(im, (round(x), round(y0 - space * 2)), (round(x), round(y0 + space * 2)), 255, line)
        x += space * 0.7
    for _ in range(4):
        if x > WIDTH:
            break
        if rng.random() < 0.17:
            x += glyph(rest, x, 0)
        else:
            p = rng.randint(-5, 5) * 0.5
            if rng.random() < (0.27 if hard else 0.18):
                x += glyph(rng.choice((flat, natural, sharp)), x, p) + 0.2 * space
            note = rng.choice((quarter, quarter, quarter, whole, half))
            q = glyph(note, x, p)
            if rng.random() < 0.19:
                glyph(note, x, p - rng.choice((1, 1.5, 2)))
            if note != whole:
                stem = 1 if p < 0 else -1
                xpos = round(x + (0.045 if stem == 1 else 0.94) * q)
                cv2.line(
                    im,
                    (xpos, round(y0 + p * space)),
                    (xpos, round(y0 + (p + stem * uniform(2.8, 4.3)) * space)),
                    255,
                    rng.randint(1, 2),
                )
            x += q
        x += space * uniform(0.3, 3)
    if rng.random() < 0.65:
        m = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), uniform(-1.62, 1.62), 1.0)
        m[0, 1] += uniform(-0.14, 0.14)
        m[0, 2] -= m[0, 1] * HEIGHT / 2
        im = cv2.warpAffine(im, m, (WIDTH, HEIGHT))
        marks = [m[0, 0] * v + m[0, 1] * y0 + m[0, 2] for v in marks]
    variation = rng.random()
    if variation < 0.44:
        size = rng.choice(((2, 2), (2, 1), (1, 2), (3, 2), (2, 3)))
        im = cv2.dilate(im, np.ones(size, np.uint8))
    elif variation < 0.54:
        im = cv2.erode(im, np.ones(rng.choice(((2, 1), (1, 2))), np.uint8))
    if rng.random() < 0.58:
        im = cv2.GaussianBlur(im, (5, 5), uniform(0.4, 1.4))
    if rng.random() < 0.34:
        _, im = cv2.threshold(im, rng.randint(45, 170), 255, cv2.THRESH_BINARY)
    if rough:
        if rng.random() < 0.35:
            # Model small gaps and uneven line weight.
            holes = noise.random((HEIGHT, WIDTH)) < uniform(0.015, 0.115)
            im[holes] = 0
        if rng.random() < 0.34:
            im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((2, 3), np.uint8))
        if rng.random() < 0.34:
            w = rng.randint(89, 154)
            im = cv2.resize(im, (w, w // 2), interpolation=cv2.INTER_AREA)
    im = cv2.resize(im, (128, 64), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.45:
        im = cv2.convertScaleAbs(im, alpha=uniform(0.55, 1.04), beta=uniform(-5, 12))
        im = cv2.add(im, noise.normal(0, uniform(1, 16), im.shape).astype('int16'), dtype=cv2.CV_8U)
    # A target column spans two pixels in the final 128-pixel strip.
    targets = np.zeros(64, np.uint8)
    for mark in marks:
        idx = int(mark / (WIDTH / 64))
        if not 0 <= idx < 64 or targets[idx]:
            return None
        targets[idx] = 1 if key > 0 else 2
    return im, targets


def make(directory: Path, output: Path, n: int, split: str, fonts, seed: int):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    bank = [glyphs(directory, f) for f in fonts]
    x = np.empty((n, 64, 128), np.uint8)
    y = np.empty((n, 64), np.uint8)
    k = np.empty(n, np.int8)
    for j in range(n):
        while True:
            value = rng.choice([*range(-7, 8), 0, 0, 0, 1, -1, 2, -2]) if split == 'train' else (j % 15) - 7
            sample = draw(rng.choice(bank), value, rng, noise, hard=split != 'train')
            if sample is not None:
                break
        x[j], y[j] = sample
        k[j] = value
    assert np.all((y == 1).sum(1) - (y == 2).sum(1) == k)
    np.savez(output / (split + '.npz'), x=x, y=y, key=k)
    print(split, fonts, len(x), 'ink', round(x.mean(), 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'fonts', type=Path, help='Verovio data folder with the music fonts and their XML files.'
    )
    parser.add_argument('output', type=Path, help='Create a new folder for the four data sets.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    make(args.fonts, args.output, 36000, 'train', FONTS, 639078)
    make(args.fonts, args.output, 1500, 'validation', FONTS, 366982)
    make(args.fonts, args.output, 1500, 'leipzig', FONTS[3:4], 223311)
    make(args.fonts, args.output, 1500, 'petaluma', FONTS[4:], 561245)


if __name__ == '__main__':
    main()
