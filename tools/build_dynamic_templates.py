"""Build the scan templates from Verovio, OpenCV, and italic text fonts.

Use Python with Verovio, CairoSVG, Pillow, OpenCV, and NumPy.
Install the Liberation Serif, Liberation Mono, and Noto Serif font families.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cairosvg
import cv2
import numpy as np
import verovio
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scorereader.dynamics import WORDS
from scorereader.scan_dynamics import _feature

# SMuFL assigns each combined symbol a code from U+E527 through U+E53D.
COMBINED = 'pppppp ppppp pppp ppp pp mp mf pf ff fff ffff fffff ffffff fp fz sf sfp sfpp sfz sfzp sffz rf rfz'
GLYPHS = {0xE520: 'p', 0xE522: 'f', **dict(enumerate(COMBINED.split(), 0xE527))}
FONTS = ('liberation/LiberationSerif', 'noto/NotoSerif')


def _samples():
    data = Path(verovio.__file__).parent / 'data'
    for folder in sorted(data.iterdir()):
        for code, mark in GLYPHS.items():
            path = folder / f'{code:04X}.xml'
            if not path.is_file():
                continue
            svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-500 -1000 4500 1800" '
                   f'width="450" height="180">{path.read_text()}</svg>')
            png = cairosvg.svg2png(bytestring=svg.encode())
            ink = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)[:, :, 3]
            yield mark, ink, 0.77 if mark in ('p', 'pp', 'mp', 'mf', 'f', 'ff') else 0.83
            if mark in ('p', 'pp', 'ppp', 'mp', 'mf', 'f', 'ff', 'fff'):
                thick = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                yield mark, thick, 0.77 if mark in ('pp', 'ppp') else 0.80
    # Letter pairs and oblique strokes compete with matching symbols but cannot pass the score limit.
    negatives = {'of', 'af', 'P', 'F', 'fa', 'if', 'ef', 'or', 'off', 'ff.', 'pa', 'pe', 'fo', '/'}
    for mark in sorted(set(GLYPHS.values()) | WORDS | negatives):
        for family in FONTS:
            # An italic capital P has the same outline as the piano symbol in some scores.
            if mark == 'P':
                continue
            for style in ('Italic', 'BoldItalic'):
                font = ImageFont.truetype(f'/usr/share/fonts/{family}-{style}.ttf', 65)
                image = Image.new('L', (500, 150))
                ImageDraw.Draw(image).text((32, 8), mark, font=font, fill=255)
                yield mark, np.array(image), 2 if mark in negatives else (0.76 if mark in WORDS else 0.87)
        # The upright letters in words such as "of" can resemble an unconnected sf.
        for style in (cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC, cv2.FONT_HERSHEY_SIMPLEX):
            for thickness in (2, 4):
                ink = np.zeros((150, 500), np.uint8)
                cv2.putText(ink, mark, (30, 100), style, 2, 255, thickness, cv2.LINE_AA)
                yield mark, ink, 2 if mark in negatives else 0.86


def _parentheses():
    font = ImageFont.truetype('/usr/share/fonts/liberation/LiberationMono-Bold.ttf', 70)
    labels = 'p pp mp mf f ff fp sf sfz cresc. dim. decresc. rit. Rit rall tempo ten solo s I II'
    for mark in labels.split():
        for text in dict.fromkeys((mark, mark.rstrip('.'))):
            image = Image.new('L', (600, 130))
            ImageDraw.Draw(image).text((5, 5), f'({text})', font=font, fill=255)
            ink = np.array(image)
            x, y, w, h = cv2.boundingRect(ink)
            yield mark, w / h, cv2.resize(ink[y:y+h, x:x+w], (96, 32), interpolation=cv2.INTER_AREA)


def main() -> None:
    rows = []
    for mark, image, limit in _samples():
        ink = (image > 80).astype(np.uint8)
        x, y, width, height = cv2.boundingRect(ink)
        if width and height:
            rows.append((mark, width / height, _feature(ink[y:y + height, x:x + width]), limit))
    names, ratios, features, limits = zip(*rows)
    values = np.clip(np.round(np.stack(features) * 700), -127, 127).astype(np.int8)
    labels, aspects, samples = zip(*_parentheses())
    np.savez_compressed(ROOT / 'scorereader' / 'dynamic_templates.npz',
                        names=names, ratios=ratios, features=values, limits=limits,
                        labels=labels, aspects=aspects, samples=samples)


if __name__ == '__main__':
    main()
