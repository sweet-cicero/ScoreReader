"""Test hairpin detection on raster scores."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.drawn_check import draw
from scorereader.hairpins import detect
from scorereader.layers import blots, read_layers
from scorereader.page import clean_page
from scorereader.staves import find_staves, ink_mask
from scorereader.systems import find_systems, lost_staves


def _scan(grey: np.ndarray) -> list[dict]:
    staves = find_staves(grey)
    staves, systems = lost_staves(grey, staves, find_systems(grey, staves))
    page, places = clean_page(grey, staves, systems)
    layers = read_layers(page, places)
    return detect(dict(layers, grey=page), layers['staves'])


def test_hairpin_direction() -> None:
    for scale in (0.75, 1.0, 1.5):
        grey = draw()
        for tip, end in [(370, 610), (990, 750)]:
            for row in (446, 474):
                cv2.line(grey, (tip, 460), (end, row), 0, 2, cv2.LINE_AA)
        scaled = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found = sorted(_scan(scaled), key=lambda item: item['x'])
        assert [m['mark'] for m in found] == ['crescendo', 'diminuendo'], found
        for item in found:
            assert abs(item['x2'] - item['x'] - 240 * scale) < 6
        assert abs(found[0]['y'] - found[1]['y']) < 3


def test_beams_lyrics_and_accents() -> None:
    grey = draw()
    cv2.putText(grey, 'sing joy-ful-ly', (250, 460), cv2.FONT_HERSHEY_TRIPLEX, 1, 0, 2)
    for row in (446, 474):
        cv2.line(grey, (650, 460), (618, row), 0, 2)
        cv2.line(grey, (820, row), (1040, row + 10), 0, 5)
    cv2.ellipse(grey, (1250, 465), (120, 18), 0, 180, 360, 0, 3)
    assert _scan(grey) == []


def test_pencil_and_thick_strokes() -> None:
    grey = draw()
    for row in (446, 474):
        cv2.line(grey, (370, 460), (610, row), 215, 3, cv2.LINE_AA)
        cv2.line(grey, (990, 460), (750, row), 0, 6, cv2.LINE_AA)
    # A short, steep accent can have the same opening as the diminuendo.
    cv2.polylines(grey, [np.int32([(1150, 446), (1200, 460), (1150, 474)])], False, 0, 2)
    found = sorted(_scan(grey), key=lambda item: item['x'])
    assert [m['mark'] for m in found] == ['crescendo', 'diminuendo'], found
    for item in found:
        assert abs(item['x2'] - item['x'] - 240) <= 10


def test_pencil_over_slur() -> None:
    # A dark slur crosses the lower pencil stroke near the open end.
    grey = np.full((400, 1100), 255, np.uint8)
    for y in (180, 270):
        cv2.line(grey, (120, 225), (920, y), 175, 8, cv2.LINE_AA)
    cv2.ellipse(grey, (840, 304), (275, 58), 0, 180, 360, 0, 4, cv2.LINE_AA)
    staves = [dict(rows=[50, 70, 90, 110, 130])]
    for image, mark in ((grey, 'crescendo'), (cv2.flip(grey, 1), 'diminuendo')):
        layers = dict(ink=(image < 140).astype(np.uint8), space=20, grey=image)
        found = detect(layers, staves)
        assert len(found) == 1 and found[0]['mark'] == mark, found
        assert abs(found[0]['x2'] - found[0]['x'] - 800) <= 12
        assert abs(found[0]['y'] - 225) <= 3


def test_crossed_strokes() -> None:
    grey = np.full((400, 1100), 255, np.uint8)
    for y in (186, 255):
        cv2.line(grey, (260, 227), (520, y), 0, 4, cv2.LINE_AA)
    cv2.ellipse(grey, (400, 275), (115, 35), 0, 180, 360, 0, 3, cv2.LINE_AA)
    staves = [dict(rows=[50, 70, 90, 110, 130])]
    found = detect(dict(ink=(grey < 140).astype(np.uint8), space=20, grey=grey), staves)
    assert len(found) == 1 and found[0]['mark'] == 'crescendo', found
    assert abs(found[0]['x'] - 260) < 6 and abs(found[0]['x2'] - 520) < 6


def test_system_cut() -> None:
    ink = np.zeros((400, 500), np.uint8)
    for row in (180, 220):
        cv2.line(ink, (50, 200), (400, row), 1, 2)
    # The two system strips overlap by six rows in the original scan.
    split = np.vstack([ink[:203], np.zeros((80, 500), np.uint8), ink[197:]])
    staves = [{'rows': [40, 60, 80, 100, 120], 'top': 0, 'bottom': 203},
              {'rows': [340, 360, 380, 400, 420], 'top': 283, 'bottom': len(split)}]
    before = split.copy()
    found = detect({'ink': split, 'space': 20}, staves)
    assert len(found) == 1 and found[0]['mark'] == 'crescendo', found
    assert abs(found[0]['x'] - 50) <= 2 and abs(found[0]['x2'] - 400) <= 2
    assert found[0]['y'] == 286
    assert np.array_equal(split, before)


def test_hairpin_through_meter() -> None:
    staves = [dict(rows=[50, 70, 90, 110, 130])]
    for digit in (False, True):
        grey = np.full((400, 1100), 255, np.uint8)
        for y in (216, 234):
            cv2.line(grey, (100, 225), (930, y), 0, 2, cv2.LINE_AA)
        if digit:
            cv2.putText(grey, '2', (430, 295), cv2.FONT_HERSHEY_SIMPLEX, 5, 0, 15)
        else:
            cv2.line(grey, (480, 160), (480, 290), 0, 8)
        for image, mark in ((grey, 'crescendo'), (cv2.flip(grey, 1), 'diminuendo')):
            found = detect(dict(ink=(image < 140).astype(np.uint8), space=20, grey=image), staves)
            assert len(found) == 1 and found[0]['mark'] == mark, found
            assert abs(found[0]['x2'] - found[0]['x'] - 830) < 6, found
            assert abs(found[0]['y'] - 225) < 3, found


def test_hairpin_through_a_large_digit() -> None:
    staff = {'rows': [12, 32, 52, 72, 92]}
    digit = np.full((305, 880), 255, np.uint8)
    cv2.putText(digit, '4', (560, 245), cv2.FONT_HERSHEY_SIMPLEX, 5, 0, 15, cv2.LINE_AA)
    grey = cv2.erode(digit, np.ones((23, 23), np.uint8))
    for y in (171, 189):
        cv2.line(grey, (750, 180), (80, y), 0, 2, cv2.LINE_AA)
    cv2.ellipse(grey, (245, 236), (192, 51), 0, 180, 360, 0, 2, cv2.LINE_AA)
    for image, mark in ((grey, 'diminuendo'), (cv2.flip(grey, 1), 'crescendo')):
        raw = ink_mask(image)
        ink = raw & (1 - blots(raw, 20))
        assert np.any(raw != ink)
        found = detect(dict(ink=ink, space=20, grey=image), [staff])
        assert len(found) == 1 and found[0]['mark'] == mark, found
        assert abs(found[0]['x2'] - found[0]['x'] - 670) < 6, found


def test_open_tip_and_slurs() -> None:
    staves = [dict(rows=[50, 70, 90, 110, 130])]
    grey = np.full((400, 1100), 255, np.uint8)
    # The two slurs approach each other and then separate.
    cv2.ellipse(grey, (620, 325), (360, 100), 0, 180, 360, 0, 2, cv2.LINE_AA)
    cv2.ellipse(grey, (620, 110), (360, 100), 0, 0, 180, 0, 2, cv2.LINE_AA)
    for sign in (-1, 1):
        cv2.line(grey, (60, 225 + sign * 5), (220, 225 + sign * 15), 0, 2, cv2.LINE_AA)
    found = detect(dict(ink=(grey < 140).astype(np.uint8), space=20, grey=grey), staves)
    assert len(found) == 1 and found[0]['mark'] == 'crescendo', found
    assert abs(found[0]['x'] - 60) < 4 and abs(found[0]['x2'] - 220) < 4, found


def test_slur_over_lyric_extension() -> None:
    staves = [dict(rows=[40, 60, 80, 100, 120])]
    for gap in (7, 9, 11):
        grey = np.full((360, 1080), 255, np.uint8)
        cv2.ellipse(grey, (530, 215), (390, 45), 0, 12, 168, 0, 3, cv2.LINE_AA)
        cv2.line(grey, (140, 260 + gap), (920, 260 + gap), 0, 2, cv2.LINE_AA)
        layers = dict(ink=(grey < 140).astype(np.uint8), space=20, grey=grey)
        assert detect(layers, staves) == []


def test_nested_slurs() -> None:
    # A long slur and two short slurs can look like a pair of hairpins.
    grey = np.full((400, 1100), 255, np.uint8)
    for start, end, height in ((100, 900, 45), (100, 470, 25), (470, 900, 25)):
        x = np.arange(start, end + 1)
        t = (x - start) / (end - start)
        y = 220 + 4 * height * t * (1 - t)
        points = np.column_stack((x, y)).astype(np.int32)
        cv2.polylines(grey, [points], False, 0, 4, cv2.LINE_AA)
    layers = dict(ink=(grey < 140).astype(np.uint8), space=22, grey=grey)
    assert detect(layers, [dict(rows=[40, 60, 80, 100, 120])]) == []


def test_hyphen_below_slur() -> None:
    for width in (70, 82):
        grey = np.full((320, 320), 255, np.uint8)
        cv2.line(grey, (90, 221), (90 + width, 209), 0, 2, cv2.LINE_AA)
        cv2.line(grey, (108, 227), (78 + width, 227), 0, 2, cv2.LINE_AA)
        layers = dict(ink=(grey < 140).astype(np.uint8), space=24, grey=grey)
        assert detect(layers, [dict(rows=[40, 60, 80, 100, 120])]) == []


def test_unequal_hairpin_arms() -> None:
    staves = [dict(rows=[10, 40, 70, 100, 130])]
    for a, b, tip in (
        ((74, 180), (128, 222), (294, 205)),
        ((62, 184), (95, 229), (555, 180)),
    ):
        grey = np.full((320, 630), 255, np.uint8)
        for point in (a, b):
            cv2.line(grey, point, tip, 0, 6, cv2.LINE_AA)
        for image, mark in ((grey, 'diminuendo'), (cv2.flip(grey, 1), 'crescendo')):
            found = detect(dict(ink=ink_mask(image), space=30, grey=image), staves)
            assert len(found) == 1 and found[0]['mark'] == mark, found
            assert abs(found[0]['x2'] - found[0]['x'] - (tip[0] - a[0])) <= 8


def test_short_strokes_along_a_rule() -> None:
    grey = np.full((300, 430), 255, np.uint8)
    cv2.line(grey, (70, 244), (320, 202), 0, 4, cv2.LINE_AA)
    cv2.line(grey, (268, 193), (320, 202), 0, 4, cv2.LINE_AA)
    # Separate horizontal strokes can suggest a diagonal arm near the opening.
    for x, y, length in ((70, 163, 30), (131, 172, 19), (192, 183, 30)):
        cv2.line(grey, (x, y), (x + length, y), 0, 4, cv2.LINE_AA)
    staves = [dict(rows=[5, 33, 61, 89, 117])]
    assert detect(dict(ink=ink_mask(grey), space=28, grey=grey), staves) == []

    # One break in a printed arm can leave both ends intact.
    grey[:190] = 255
    cv2.line(grey, (70, 160), (135, 171), 0, 4, cv2.LINE_AA)
    cv2.line(grey, (260, 192), (320, 202), 0, 4, cv2.LINE_AA)
    found = detect(dict(ink=ink_mask(grey), space=28, grey=grey), staves)
    assert [m['mark'] for m in found] == ['diminuendo'], found


def test_slur_over_a_partial_staff_line() -> None:
    grey = np.full((300, 370), 255, np.uint8)
    # Staff removal can leave one row of ink below a much thicker slur.
    x = np.arange(117)
    y = 157 - 38 * (x / 117) ** 0.72
    points = np.column_stack((x + 68, np.round(y))).astype(np.int32)
    cv2.polylines(grey, [points], False, 0, 8, cv2.LINE_AA)
    cv2.line(grey, (70, 157), (167, 157), 0, 1)
    for image in (grey, cv2.flip(grey, 1)):
        layers = dict(ink=ink_mask(image), space=21, grey=image)
        assert detect(layers, [dict(rows=[5, 26, 47, 68, 89])]) == []


def test_separate_slurs_at_a_system_break() -> None:
    grey = np.full((300, 430), 255, np.uint8)
    # A line fit across the two slurs predicts a point in the gap between the strokes.
    x = np.arange(100)
    for sign in (-1, 1):
        y = 181 + sign * (5 + 30 * (x / 100) ** 1.3)
        points = np.column_stack((x + 90, np.round(y))).astype(np.int32)
        cv2.polylines(grey, [points], False, 0, 5, cv2.LINE_AA)
    for image in (grey, cv2.flip(grey, 1)):
        layers = dict(ink=ink_mask(image), space=22, grey=image)
        assert detect(layers, [dict(rows=[5, 27, 49, 71, 93])]) == []


def test_ties_across_a_barline() -> None:
    grey = np.full((320, 400), 255, np.uint8)
    # The ties enter together from the preceding system and curve toward separate notes.
    x = np.arange(171)
    for sign in (-1, 1):
        y = np.round(210 + sign * (3 + 18 * (x / 170) ** 2))
        points = np.column_stack((x + 80, y)).astype(np.int32)
        cv2.polylines(grey, [points], False, 0, 4, cv2.LINE_AA)
    cv2.line(grey, (165, 160), (165, 260), 0, 1)
    layers = dict(ink=ink_mask(grey), space=26, grey=grey)
    assert detect(layers, [dict(rows=[10, 36, 62, 88, 114])]) == []


def test_wedge_between_slur_and_punch_hole() -> None:
    grey = np.full((380, 600), 255, np.uint8)
    for point in ((166, 164), (180, 240)):
        cv2.line(grey, point, (340, 202), 0, 6, cv2.LINE_AA)
    cv2.ellipse(grey, (132, 291), (164, 92), 0, 245, 337, 0, 8, cv2.LINE_AA)
    cv2.circle(grey, (380, 190), 39, 40, 3)
    layers = dict(ink=ink_mask(grey), space=29, grey=grey)
    found = detect(layers, [dict(rows=[5, 34, 63, 92, 121])])
    assert len(found) == 1 and found[0]['mark'] == 'diminuendo', found
    assert abs(found[0]['x'] - 180) < 8 and abs(found[0]['x2'] - 340) < 8


if __name__ == '__main__':
    test_hairpin_direction()
    test_beams_lyrics_and_accents()
    test_pencil_and_thick_strokes()
    test_pencil_over_slur()
    test_crossed_strokes()
    test_system_cut()
    test_hairpin_through_meter()
    test_hairpin_through_a_large_digit()
    test_open_tip_and_slurs()
    test_slur_over_lyric_extension()
    test_nested_slurs()
    test_hyphen_below_slur()
    test_unequal_hairpin_arms()
    test_short_strokes_along_a_rule()
    test_slur_over_a_partial_staff_line()
    test_separate_slurs_at_a_system_break()
    test_ties_across_a_barline()
    test_wedge_between_slur_and_punch_hole()
    print('Hairpin tests passed.')


def test_slur_above_a_beam() -> None:
    grey = np.full((145, 220), 255, np.uint8)
    cv2.ellipse(grey, (73, 39), (52, 6), 0, 230, 356, 0, 2)
    cv2.line(grey, (40, 50), (118, 39), 0, 7)
    cv2.line(grey, (40, 50), (40, 121), 0, 2)
    cv2.line(grey, (118, 39), (118, 94), 0, 2)
    staves = [dict(rows=[62, 82, 102, 122, 142])]
    for image in (grey, cv2.flip(grey, 1)):
        assert detect(dict(space=20, grey=image), staves) == []
