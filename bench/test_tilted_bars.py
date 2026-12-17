"""Check shared barlines on a tilted scan."""
import unittest

import cv2
import numpy as np

from scorereader.symbols import _add_sloping_bars, bar_lines


class TiltedBarsTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(system=0, space=20, rows=list(range(y, y + 81, 20)), x0=15, x1=580)
                       for y in (40, 280)]
        lines = np.zeros((400, 600), np.uint8)
        for staff in self.staves:
            lines[staff['rows'], 15:581] = 1
        self.ink = lines.copy()
        self.layers = dict(space=20, staves=self.staves, ink=self.ink, lines=lines)

    def draw(self, index, x, tilt=-6, extension=0):
        top = self.staves[index]['rows'][0]
        cv2.line(self.ink, (x, top), (x + tilt, top + 80 + extension), 1, 2)

    def test_parallel_single_and_double_barlines(self):
        for i in range(2):
            for x in (205, 402, 412):
                self.draw(i, x - 18 * i)
        bars = bar_lines(self.layers, [])
        for i in range(2):
            self.assertEqual(len(bars[i]), 2)
            self.assertAlmostEqual(bars[i][0], 202 - 18 * i, delta=1)
            self.assertAlmostEqual(bars[i][1], 404 - 18 * i, delta=1)

    def test_small_tilt_on_one_staff(self):
        cv2.line(self.ink, (205, 40), (205, 120), 1, 4)
        cv2.line(self.ink, (207, 280), (209, 360), 1, 4)
        bars = {0: [], 1: []}
        _add_sloping_bars(self.ink, self.staves, bars)
        self.assertEqual(bars, {0: [205], 1: [208]})

    def test_wide_middle_between_thin_ends(self):
        cv2.line(self.ink, (205, 40), (199, 120), 1, 4)
        cv2.line(self.ink, (187, 280), (181, 360), 1, 4)
        self.ink[303:317, 180:192] = 1
        bars = bar_lines(self.layers, [])
        self.assertAlmostEqual(bars[0][0], 202, delta=1)
        self.assertAlmostEqual(bars[1][0], 184, delta=1)

    def test_strokes_must_match_across_staves(self):
        self.draw(0, 205)
        self.draw(1, 250)
        self.draw(0, 420)
        self.draw(1, 402, tilt=6)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_stems_continue_below_the_staff(self):
        self.draw(0, 205, extension=25)
        self.draw(1, 187, extension=25)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_different_systems(self):
        self.draw(0, 205)
        self.draw(1, 187)
        self.staves[1]['system'] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})


if __name__ == '__main__':
    unittest.main()
