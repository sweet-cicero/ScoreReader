"""Build the scan templates from Verovio, OpenCV, and italic text fonts.

Use Python with Verovio, CairoSVG, Pillow, OpenCV, and NumPy.
Install the Liberation Serif, Liberation Sans, Liberation Mono, and Noto Serif font families.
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


def _handwriting():
    """Combine pen strokes at different angles, widths, and letter spacings."""
    m = [[(0, 0), (0, 20), (3, 6), (8, 2), (12, 5), (15, 17), (19, 6), (25, 3), (30, 9), (31, 20)]]
    p = [[(3, 33), (2, 1), (12, 0), (19, 3), (21, 9), (16, 14), (4, 17)]]
    f = [[(20, -10), (14, -16), (8, -13), (5, -6), (6, 31)], [(-5, 7), (16, 5)]]
    straight = [[(18, -12), (9, -11), (5, -5), (6, 32)], [(-5, 7), (17, 5)]]
    curved = [[(35, -10), (31, -14), (22, -12), (13, -7), (12, -1), (18, 4), (24, 10),
               (27, 17), (25, 22), (18, 25), (9, 24), (6, 21)], [(0, 9), (42, 5)]]
    narrow = [[(21, -8), (18, -11), (9, -10), (5, -7), (6, -1), (16, 7),
               (20, 14), (16, 18), (10, 20), (4, 18)], [(0, 5), (27, 3)]]
    d = [[(19, -18), (14, 3), (14, 17), (21, 19)], [(16, 0), (6, 6), (1, 13), (2, 20), (8, 17), (15, 7)]]
    i = [[(0, 2), (0, 20)], [(1, -13), (1, -13)]]

    def pair(left, right, spacing):
        return left + [[(x + spacing, y) for x, y in path] for path in right]

    samples = [('p', p)]
    for letter in (f, straight, curved, narrow):
        samples.append(('f', letter))
        if letter in (curved, narrow):
            samples.append(('ff', pair(letter, letter, 20)))
        for spacing in (35, 42, 48):
            samples.append(('mf', pair(m, letter, spacing)))
    for spacing in (32, 39, 46):
        samples.append(('mp', pair(m, p, spacing)))
        samples.append(('dim.', pair(pair(d, i, 31), m, spacing + 7)))
    for name, paths in samples:
        for width in (4, 8, 11):
            for tilt in (0, 0.18, -0.14):
                ink = np.zeros((110, 170), np.uint8)
                for path in paths:
                    points = np.int32([(round(x - tilt * y + 30), y + 40) for x, y in path])
                    cv2.polylines(ink, [points], False, 1, width)
                x, y, w, h = cv2.boundingRect(ink)
                yield name, w / h, _feature(ink[y:y + h, x:x + w])


def _compact():
    """Draw heavy typewriter letters and piano marks with an open bowl."""
    for stroke in (4, 6, 8):
        for gap in (0, 4):
            for mark in ('p', 'mp', 'mf'):
                ink = np.zeros((70, 110), np.uint8)
                # The three strokes of a small m merge on a dark photocopy.
                if len(mark) == 2:
                    cv2.rectangle(ink, (5, 17), (34, 42), 1, -1)
                x = 35 + gap
                if mark.endswith('p'):
                    cv2.rectangle(ink, (x + 8, 20), (x + 9 + stroke, 52), 1, -1)
                    cv2.line(ink, (x + 3, 18), (x + 19, 18), 1, stroke)
                    cv2.ellipse(ink, (x + 19, 29), (10, 11), 0, -120, 120, 1, stroke)
                    cv2.line(ink, (x + 3, 52), (x + 19, 52), 1, stroke)
                else:
                    cv2.line(ink, (x + 12, 17), (x + 12, 42), 1, stroke)
                    cv2.line(ink, (x + 3, 22), (x + 22, 22), 1, stroke)
                    cv2.line(ink, (x + 2, 42), (x + 20, 42), 1, stroke)
                    cv2.ellipse(ink, (x + 19, 16), (8, 6), 0, 180, 360, 1, stroke)
                x, y, w, h = cv2.boundingRect(ink)
                for fraction in ((1, 0.72) if mark.endswith('p') else (1,)):
                    crop = ink[y:y + round(h * fraction), x:x + w]
                    yield mark, w / crop.shape[0], _feature(crop)
    for mark in ('pp', 'ppp'):
        for gap in (18, 22):
            for stroke in (6, 9):
                for joined in (False, True):
                    ink = np.zeros((60, 140), np.uint8)
                    path = np.int32([(7, 39), (21, 9), (12, 16), (18, 11), (15, 24), (23, 21), (28, 17), (31, 8)])
                    for i in range(len(mark)):
                        cv2.polylines(ink, [path + np.int32([i * gap, 0])], False, 1, stroke)
                        if joined:
                            cv2.line(ink, (21 + i * gap, 9), (24 + i * gap, 20), 1, stroke)
                    x, y, w, h = cv2.boundingRect(ink)
                    yield mark, w / h, _feature(ink[y:y + h, x:x + w])


def _script():
    """Model the entry stroke of a cursive p and the varying height of a handwritten f."""
    hooked = [[(1, 14), (2, 18), (6, 18), (15, 7), (17, 0), (12, 36)],
              [(15, 16), (24, 3), (28, 2), (31, 6), (29, 10), (22, 14), (14, 15)]]
    rising = [[(0, 22), (15, 7), (26, 1), (31, 0), (31, 6), (26, 12), (18, 16), (16, 11)],
              [(14, 9), (13, 20), (16, 32)]]
    curved = [[(0, 22), (16, 4), (23, 0), (26, 2), (26, 7), (18, 16), (10, 15)],
              [(12, 4), (7, 21), (9, 28), (13, 34)]]
    m = [[(1, 0), (1, 20), (5, 5), (9, 1), (14, 6), (16, 18), (22, 5), (25, 2), (28, 7), (31, 21)]]
    angular = [[(0, 0), (1, 25), (3, 7), (9, 3), (14, 6), (18, 22), (21, 7), (25, 2), (32, 8), (33, 25)]]
    broken = [[(2, 2), (2, 18), (5, 5), (10, 2), (16, 7), (17, 17)], [(21, 6), (24, 4), (28, 7), (31, 18)]]
    worn = [[(0, 19), (1, 1), (7, -2), (14, 0), (18, 14), (23, 3), (28, 2), (32, 6), (34, 21)]]
    straight = [[(18, -10), (11, -15), (4, -12), (1, -6), (3, 29)], [(-8, 7), (11, 4)]]
    narrow = [[(9, -11), (4, -6), (2, 4), (3, 31)], [(-6, 9), (9, 8)]]
    tall = [[(16, -20), (8, -19), (3, -11), (2, -1), (3, 23), (4, 32)], [(-12, 14), (13, 11)]]
    tail = [[(9, -13), (4, -8), (1, 31)], [(-9, 13), (12, 11)]]
    cross = [[(0, -11), (1, 19)], [(-11, 14), (13, 14)]]
    capital_m = [[(0, 9), (8, -22), (15, 3), (21, -21), (25, 12)]]
    capital_f = [[(0, 12), (0, -12), (25, -31)], [(0, -1), (25, -9)]]
    wide_m = [[(0, 20), (1, -4), (14, 8), (24, -4), (24, 18)]]
    p = [[(0, 30), (0, 0), (11, 1), (19, 3), (20, 10), (13, 17), (1, 20)]]

    def pair(first, last, gap):
        return first + [[(x + gap, y) for x, y in stroke] for stroke in last]

    letters = [('p', 'script', letter) for letter in (hooked, rising, curved)]
    for gap in (36, 44, 52):
        for first in (m, angular):
            for last in (narrow, straight, tall):
                letters.append(('mf', 'script', pair(first, last, gap)))
        letters.append(('mp', 'wide', pair(wide_m, p, gap)))
        letters.append(('mp', 'wide', pair(m, p, gap)))
        letters.append(('mf', 'capital', pair(capital_m, capital_f, gap)))
        letters.append(('mf', 'short', pair(worn, cross, gap + 8)))
        letters.append(('mf', 'broken', pair(broken, tail, gap + 6)))
    # A pencil annotation can follow a slur at an angle.
    for angle in (-30, -38):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        for last in (straight, tall):
            for gap in (36, 43):
                paths = pair(m, last, gap)
                tilted = [[(round(c*x - s*y), round(s*x + c*y)) for x, y in stroke] for stroke in paths]
                letters.append(('mf', 'tilted', tilted))
    for mark, style, paths in letters:
        for stroke in (3, 6):
            for slant in (0, 0.21, -0.20):
                ink = np.zeros((148, 180), np.uint8)
                for path in paths:
                    points = np.int32([(round(x + slant * y + 36), y + 86) for x, y in path])
                    cv2.polylines(ink, [points], False, 1, stroke)
                x, y, w, h = cv2.boundingRect(ink)
                yield mark, style, w / h, _feature(ink[y:y + h, x:x + w])
    yield from _large_script()


def _large_script():
    """Draw broad pencil strokes, capital letters, and partial letters from faint copies."""
    p = [[(8, 35), (1, 6), (9, 1), (18, 0), (21, 4), (17, 10), (12, 12), (9, 10)]]
    dark = [[(0, 5), (0, 20), (5, 1), (9, 4), (13, 16), (15, 0), (21, 4), (26, 23)]]
    thin = [[(0, 22), (0, 0), (3, 15), (4, 1), (11, 3), (13, 19), (15, 2), (20, 4), (22, 17)]]
    small = [[(1, 0), (0, 11), (4, 2), (9, 1), (11, 6), (16, 2), (20, 10), (24, 10)]]
    cross = [[(-3, -5), (1, 5), (4, 28)], [(-13, 8), (9, 1)]]
    stem = [[(1, -36), (0, 9)], [(-10, 9), (8, 7)], [(1, -3), (10, -4), (14, 1)]]
    hook = [[(18, 5), (19, 0), (12, -2), (3, 1), (0, 7), (2, 36)], [(-10, 29), (12, 25)]]
    curved = [[(14, 6), (17, 0), (9, 0), (1, 3), (-1, 10), (2, 33)], [(-10, 28), (10, 24)]]
    bent = [[(16, 7), (20, 4), (18, 1), (9, -1), (2, 1), (0, 5), (1, 45)], [(-12, 30), (13, 28)]]
    wide = [[(1, 0), (0, 20), (4, 3), (9, 1), (13, 17), (17, 4), (21, 2), (27, 18)]]
    upper_f = [[(0, 23), (1, -22)], [(-5, -10), (24, -25)], [(2, 0), (12, 2), (27, -2)]]
    upper_m = [[(0, 20), (10, -14), (17, 16), (24, -16), (30, 20)]]
    shallow = [[(0, 22), (6, -15), (13, -2), (19, -12), (20, 20)]]
    fragment = [[(1, 15), (2, 1), (9, -12), (16, 2), (21, -4)], [(28, -12), (26, 12)]]
    scratch = [[(0, 3), (4, -8), (9, -12)]]

    def pair(first, last, gap, drop=0):
        return first + [[(x + gap, y + drop) for x, y in path] for path in last]

    samples = [('f', 'upper', upper_f), ('f', 'hook', hook), ('f', 'hook', curved), ('f', 'hook', bent)]
    for gap in (27, 33, 39):
        samples.extend([('mp', 'dark', pair(dark, p, gap, -6)),
                        ('mf', 'cross', pair(wide, cross, gap + 6)),
                        ('mf', 'cross', pair(thin, cross, gap + 8)),
                        ('mf', 'stem', pair(small, stem, gap)),
                        ('mf', 'upper', pair(upper_m, upper_f, gap + 10)),
                        ('mf', 'upper', pair(shallow, upper_f, gap + 3)),
                        ('mf', 'fragment', pair(fragment, scratch, gap + 4))])
    for name, style, paths in samples:
        for width in (2, 4, 6):
            for lean in (-0.15, 0, 0.16):
                ink = np.zeros((120, 160), np.uint8)
                for path in paths:
                    points = np.int32([(round(x + 32 + y * lean), y + 48) for x, y in path])
                    cv2.polylines(ink, [points], False, 1, width)
                x, y, w, h = cv2.boundingRect(ink)
                yield name, style, w / h, _feature(ink[y:y + h, x:x + w])


def _abbreviations():
    """Include shorter spellings and their modifiers in the scan templates."""
    for family in (*FONTS, 'liberation/LiberationSans'):
        for text in ('cres.', 'decres.', 'piu', 'più', 'poco', 'molto', 'sempre'):
            for style in ('Italic', 'BoldItalic'):
                font = ImageFont.truetype(f'/usr/share/fonts/{family}-{style}.ttf', 65)
                image = Image.new('L', (500, 150))
                ImageDraw.Draw(image).text((32, 8), text, font=font, fill=255)
                ink = (np.asarray(image) > 80).astype(np.uint8)
                x, y, w, h = cv2.boundingRect(ink)
                yield text, w / h, _feature(ink[y:y + h, x:x + w])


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
    compact_names, compact_ratios, compact_features = zip(*_compact())
    compact_values = np.clip(np.round(np.stack(compact_features) * 700), -127, 127).astype(np.int8)
    script_names, styles, script_ratios, script_features = zip(*_script())
    script_values = np.clip(np.round(np.stack(script_features) * 700), -127, 127).astype(np.int8)
    hand_names, hand_ratios, hand_features = zip(*_handwriting())
    hand_values = np.clip(np.round(np.stack(hand_features) * 700), -127, 127).astype(np.int8)
    words, word_ratios, word_features = zip(*_abbreviations())
    word_values = np.clip(np.round(np.stack(word_features) * 700), -127, 127).astype(np.int8)
    np.savez_compressed(ROOT / 'scorereader' / 'dynamic_templates.npz',
                        words=words, word_ratios=word_ratios, word_features=word_values,
                        names=names, ratios=ratios, features=values, limits=limits,
                        hand_names=hand_names, hand_ratios=hand_ratios, hand_features=hand_values,
                        compact_names=compact_names, compact_ratios=compact_ratios, compact_features=compact_values,
                        script_names=script_names, script_ratios=script_ratios, script_features=script_values,
                        script_styles=styles, labels=labels, aspects=aspects, samples=samples)


if __name__ == '__main__':
    main()
