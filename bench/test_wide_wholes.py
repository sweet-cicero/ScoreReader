"""Check large open noteheads at the end of a paired system."""
import unittest

import cv2
import numpy as np

from scorereader.symbols import wide_whole_chords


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
