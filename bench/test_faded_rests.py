"""Check whole rests on a staff with faint lines."""

from fractions import Fraction
import unittest

import numpy as np

from scorereader import layers, reader, rests


class FadedRestTests(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((220, 1100), dtype=np.uint8)
        self.rows = [60, 80, 100, 120, 140]

    def test_five_silent_bars(self):
        for x in (140, 340, 540, 740, 940):
            self.ink[80:92, x - 12:x + 13] = 1
        thick = layers.line_thickness(self.ink, self.rows, 10, 1090)
        staff = dict(x0=10, x1=1090, rows=self.rows, space=20, thick=thick)
        lines = layers.staff_lines(self.ink, [staff])
        free = self.ink & (1 - lines)
        masks = dict(grey=255 - 255 * self.ink, ink=self.ink, free=free, bare=free, staves=[staff], space=20)
        blocks = rests.block_rests(masks, [80])
        plan, unused = reader._insert_shared_rests(staff, [], [240, 440, 640, 840], blocks, 20, Fraction(4))
        self.assertEqual(unused, [])
        self.assertEqual(len(plan), 5)
        for bar in plan:
            self.assertTrue(bar[0][0]['rest'])
            self.assertEqual(bar[0][0]['length'], 4)

    def test_keep_measured_thickness_on_dark_lines(self):
        for row in self.rows:
            self.ink[row - 5:row + 6] = 1
        self.assertEqual(layers.line_thickness(self.ink, self.rows, 10, 1090), 11)
