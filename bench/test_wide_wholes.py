"""Check large open noteheads and gaps between filled heads."""
import unittest

import cv2
import numpy as np

from scorereader.layers import head_holes
from scorereader.symbols import wide_whole_chords


class FilledHeadTest(unittest.TestCase):
    def test_a_thin_barline_is_not_a_filled_notehead(self):
        from scorereader.layers import _between_filled_heads

        ink = np.zeros((70, 110), np.uint8)
        ink[20:41, 20:40] = 1
        ink[20:41, 68:71] = 1
        part = np.ones((19, 28), np.uint8)
        self.assertFalse(_between_filled_heads(ink, part, 40, 21, 20))
        ink[20:41, 68:88] = 1
        self.assertTrue(_between_filled_heads(ink, part, 40, 21, 20))
        ink[30, 27:35] = 0
        self.assertFalse(_between_filled_heads(ink, part, 40, 21, 20))

    def test_staff_lines_close_the_gap_between_two_quarter_notes(self):
        ink = np.zeros((140, 220), np.uint8)
        rows = [20, 40, 60, 80, 100]
        ink[rows] = 1
        for x in (70, 115):
            cv2.ellipse(ink, (x, 50), (16, 10), -45, 0, 360, 1, -1)
        # Keep the hole of a whole note on the same staff.
        cv2.ellipse(ink, (170, 50), (19, 10), 0, 0, 360, 1, -1)
        cv2.ellipse(ink, (170, 50), (11, 7), 15, 0, 360, 0, -1)
        for page in (ink, np.fliplr(ink).copy()):
            with self.subTest(reflected=page is not ink):
                holes = head_holes(page, 20, 1, rows)
                if page is not ink:
                    holes = np.fliplr(holes)
                self.assertEqual(holes[50, 170], 1)
                self.assertEqual(holes[50, 92], 0)


class WideWholeChordTest(unittest.TestCase):
    def setUp(self):
        ink = np.zeros((410, 470), np.uint8)
        staves = [dict(space=20, rows=list(range(y, y + 81, 20)), system=0) for y in (80, 260)]
        for staff in staves:
            ink[staff['rows']] = 1
        for y in (150, 173):
            cv2.ellipse(ink, (235, y), (25, 11), 0, 0, 360, 1, -1)
            cv2.ellipse(ink, (235, y), (20, 5), 0, 0, 360, 0, -1)
        self.layers = dict(staves=staves, ink=ink)
        self.bars = {0: [100, 405], 1: [96, 380, 405]}
        self.heads = [dict(staff=1, cx=247, place=p, hollow=True, stems=[]) for p in (0, 4)]

    def read(self, rests=()):
        return wide_whole_chords(self.layers, self.heads, self.bars, rests)

    def test_paired_ovals(self):
        added = self.read()
        self.assertEqual([(n['staff'], n['place']) for n in added], [(0, -3), (0, -5)])
        self.assertTrue(all(n['hollow'] and not n['stems'] for n in added))
        self.heads.extend(added)
        self.assertEqual(self.read(), [])

    def test_missing_rim(self):
        self.layers['ink'][170:177, 205:227] = 0
        self.assertEqual(self.read(), [])

    def test_require_confirmation(self):
        self.assertEqual(self.read([dict(staff=0, x=224)]), [])
        self.heads[0]['stems'] = [dict(direction='down')]
        self.assertEqual(self.read(), [])
        self.heads.pop(0)
        self.assertEqual(self.read(), [])

    def test_require_a_complete_crop(self):
        self.layers['ink'] = self.layers['ink'][:170]
        self.assertEqual(self.read(), [])
