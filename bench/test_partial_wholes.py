"""Check partial noteheads at a damaged cadence."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader.symbols import _rim_in_gap, partial_whole_notes


class PartialWholeTest(unittest.TestCase):
    def setUp(self):
        ink = np.zeros((400, 320), np.uint8)
        self.heads = []
        staves = []
        for system in range(3):
            for slot in range(2):
                i = 2 * system + slot
                staves.append(dict(system=system, rows=[40 + 200 * slot + 20 * j for j in range(5)], space=20))
                places = (1, -2) if slot == 0 else (4, 0)
                for place in places:
                    if i == 5 and place == 0:
                        continue
                    self.heads.append(dict(staff=i, cx=200, place=place, hollow=True, stems=[]))
        self.layers = dict(ink=ink, staves=staves)
        self.holds = [dict(x=200, bottom=30, dome=True), dict(x=200, top=330, dome=False)]
        for y in (240, 300, 320):
            ink[y, :] = 1
        cv2.line(ink, (208, 287), (218, 277), 1, 3)

    def read(self, signs=None):
        return partial_whole_notes(self.layers, self.heads, self.holds, ['G', 'F'] * 3, [0] * 6, signs or [])

    def test_fragment_and_repetition(self):
        note, = self.read()
        self.assertEqual((note['staff'], note['place'], note['cy']), (5, 0, 280))
        self.assertTrue(note['from_fragment'])
        self.assertGreater(note['x0'], note['cx'])
        self.layers['ink'][270:295] = 0
        self.assertEqual(self.read(), [])

    def test_lower_part_of_the_rim_reaches_the_middle_line(self):
        ink = self.layers['ink']
        ink[265:295] = 0
        cv2.line(ink, (206, 292), (218, 281), 1, 3)
        note, = self.read()
        self.assertEqual((note['place'], note['cy']), (0, 280))
        # A stroke below the line can be part of the damaged staff.
        ink[265:295] = 0
        cv2.line(ink, (206, 293), (218, 285), 1, 3)
        self.assertEqual(self.read(), [])
        # Keep a shallow stroke separate from a rising notehead rim.
        ink[265:295] = 0
        cv2.line(ink, (206, 289), (220, 283), 1, 3)
        self.assertEqual(self.read(), [])

    def test_visible_accidental_or_pitch(self):
        self.assertEqual(self.read([dict(x1=167, staff=5)]), [])
        self.heads[-1]['sign'] = 0
        self.assertEqual(self.read(), [])
        del self.heads[-1]['sign']
        self.heads.append(dict(staff=5, cx=206, place=-2, hollow=True))
        self.assertEqual(self.read(), [])

    def test_conflicting_chord_or_missing_repeat(self):
        self.heads[3]['place'] = -2
        self.assertEqual(self.read(), [])
        self.heads.pop(3)
        self.assertEqual(self.read(), [])

    def test_intact_line_or_single_fermata(self):
        self.layers['ink'][280, :] = 1
        self.assertEqual(self.read(), [])
        self.layers['ink'][280, :] = 0
        self.holds.pop()
        self.assertEqual(self.read(), [])

    def test_invalid_rim(self):
        staff = self.layers['staves'][-1]
        ink = self.layers['ink']
        with patch('numpy.corrcoef', return_value=np.full((2, 2), np.nan)):
            self.assertIsNone(_rim_in_gap(ink, staff, 200, 0))
        self.assertIsNone(_rim_in_gap(ink[:321], staff, 200, 0))
        self.assertIsNone(_rim_in_gap(ink, dict(staff, space=1), 200, 0))
        self.assertIsNone(_rim_in_gap(ink, staff, 2, 0))
        self.assertIsNone(_rim_in_gap(ink, dict(staff, rows=[]), 200, 0))

    def test_damage_to_both_heads_requires_a_hole_and_a_rim(self):
        self.heads[-1]['cx'] = 120
        grey = self.layers['grey'] = 255 - 255 * self.layers['ink']
        self.assertEqual(self.read(), [])
        cv2.ellipse(grey, (200, 240), (10, 8), 0, 0, 360, 60, -1)
        cv2.ellipse(grey, (200, 240), (5, 3), 0, 0, 360, 235, -1)
        notes = self.read()
        self.assertEqual([(h['staff'], h['place']) for h in notes], [(5, 4), (5, 0)])
        self.assertTrue(all(h['from_fragment'] for h in notes))
        self.layers['ink'][270:295] = 0
        self.assertEqual(self.read(), [])
