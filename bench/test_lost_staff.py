"""Check a single-staff verse above a two-staff refrain."""
import unittest

import cv2
import numpy as np

from scorereader.systems import lost_staves


class LostStaffTest(unittest.TestCase):
    def setUp(self):
        self.page = np.full((700, 900), 255, np.uint8)
        self.staves = [dict(left=50, right=850, space=12,
                            lines=[[(50, t), (850, t)] for t in range(y, y + 49, 12)])
                       for y in (230, 425, 575)]
        for staff in self.staves:
            for row in staff['lines']:
                cv2.line(self.page, *row, 0, 1)
        self.systems = [[0], [1, 2]]

    def title(self):
        # Each block letter has two horizontal strokes. Their distance equals the staff spacing.
        for x in range(170, 730, 23):
            cv2.line(self.page, (x, 104), (x + 14, 104), 0, 2)
            cv2.line(self.page, (x, 116), (x + 14, 116), 0, 2)
            cv2.line(self.page, (x, 104), (x, 116), 0, 2)

    def test_title_above_the_opening_verse(self):
        self.title()
        self.assertEqual(lost_staves(self.page, self.staves, self.systems), (self.staves, self.systems))

    def test_partly_erased_opening_staff(self):
        self.title()
        for y in (104, 116):
            cv2.line(self.page, (55, y), (164, y), 0, 1)
        staves, systems = lost_staves(self.page, self.staves, self.systems)
        self.assertTrue(staves[0]['lost'])
        self.assertEqual(systems, [[0, 1], [2, 3]])
