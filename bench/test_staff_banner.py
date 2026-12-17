"""Check the difference between a decorative border and a staff with thick lines."""
import unittest

import numpy as np

from scorereader.staves import _without_false


class StaffBannerTest(unittest.TestCase):
    def test_thick_strokes_with_regular_gaps(self):
        staff = dict(left=10, right=510, space=20, lines=[[(10, y), (510, y)] for y in range(20, 101, 20)])
        image = np.zeros((125, 520), np.uint8)
        for y in range(20, 101, 20):
            image[y - 5:y + 5, 10:511] = 1
        self.assertEqual(_without_false(image, [staff]), [staff])
        image[:, 300:] = 0
        self.assertEqual(_without_false(image, [staff]), [])

    def test_thin_line_with_interruption(self):
        staff = dict(left=10, right=510, space=20, lines=[[(10, y), (510, y)] for y in range(20, 101, 20)])
        image = np.zeros((125, 520), np.uint8)
        image[20:101:20, 10:511] = 1
        image[60, 200:400] = 0
        self.assertEqual(_without_false(image, [staff]), [staff])
