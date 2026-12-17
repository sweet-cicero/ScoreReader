"""Build the ornament descriptors with Verovio, CairoSVG, OpenCV, and NumPy."""
from __future__ import annotations

import sys
from pathlib import Path

import cairosvg
import cv2
import numpy as np
import verovio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scorereader.ornaments import _feature

# MusicXML uses "mordent" for the zigzag with a vertical stroke.
GLYPHS = {
    'E566': 'trill-mark', 'E56C': 'inverted-mordent', 'E56D': 'mordent',
    'E567': 'turn', 'E568': 'inverted-turn', 'E569': 'inverted-turn',
    'E047': 'segno', 'E048': 'coda', 'E049': 'coda', 'E04A': 'segno', 'E04B': 'segno',
}
FONTS = ('Bravura', 'Leland', 'Leipzig', 'Gootville', 'Petaluma')


def main() -> None:
    data = Path(verovio.__file__).parent / 'data'
    samples = []
    for font in FONTS:
        for code, mark in GLYPHS.items():
            path = data / font / f'{code}.xml'
            if not path.is_file():
                continue
            svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320" '
                   f'viewBox="-500 -1500 2500 2500">{path.read_text()}</svg>')
            png = cairosvg.svg2png(bytestring=svg.encode())
            alpha = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)[:, :, 3]
            ink = (alpha >= 117).astype(np.uint8)
            x, y, width, height = cv2.boundingRect(ink)
            for pad in (0, 2, 4):
                # Simulate the spread of ink on photocopies.
                crop = np.pad(ink[y:y + height, x:x + width], pad)
                kernel = np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)
                samples.append((mark, crop.shape[1] / crop.shape[0], _feature(cv2.dilate(crop, kernel))))
    # The bundled fonts omit U+E589. The Couperin tremblement has three rounded peaks.
    phase = np.linspace(0, 5 * np.pi, 100)
    for height in (7, 9, 11):
        wave = np.zeros((32, 100), np.uint8)
        center = 19 - height * np.sin(phase)
        half = 1.5 + 5 * np.sin(phase / 5)
        for x in range(100):
            wave[round(center[x] - half[x]):round(center[x] + half[x]) + 1, x] = 1
        wave = wave[wave.any(axis=1)]
        samples.append(('tremblement', wave.shape[1] / wave.shape[0], _feature(wave)))
    names, ratios, features = zip(*samples)
    np.savez_compressed(ROOT / 'scorereader' / 'ornament_templates.npz', names=names, ratios=np.float32(ratios),
                        features=np.rint(np.stack(features) * 700).astype(np.int8))


if __name__ == '__main__':
    main()
