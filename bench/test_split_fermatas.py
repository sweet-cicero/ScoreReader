"""Check the fermatas across a gap between two system strips."""
import unittest

import cv2
import numpy as np

from scorereader.fermatas import fermatas
from scorereader.markings import scan_holds


class SplitFermataTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((470, 260), np.uint8)
        staves = [dict(x0=10, x1=248, system=i, top=a, bottom=b, rows=list(range(y, y + 81, 20)))
                  for i, a, b, y in ((0, 0, 156, 25), (1, 200, 460, 220), (1, 200, 460, 350))]
        self.layers = dict(staves=staves, bare=self.ink, space=20)
        cv2.ellipse(self.ink, (100, 153), (26, 19), 0, 180, 360, 1, 4)
        self.ink[154:156, 96:105] = 1
        self.ink[201:209, 95:105] = 1
        cv2.ellipse(self.ink, (103, 442), (23, 11), 0, 0, 180, 1, 4)
        cv2.circle(self.ink, (103, 439), 4, 1, -1)

    def test_both_arcs(self):
        holds = fermatas(self.layers)
        self.assertEqual([h['dome'] for h in holds], [True, False])
        self.assertEqual(holds[0]['bottom'], 156)

    def test_cut_across_both_arms_of_the_dome(self):
        self.ink.fill(0)
        cv2.ellipse(self.ink, (100, 159), (26, 21), 0, 180, 360, 1, 4)
        self.ink[200:213] = self.ink[150:163].copy()
        self.ink[156:200] = 0
        cv2.circle(self.ink, (100, 211), 4, 1, -1)
        hold, = fermatas(self.layers)
        self.assertTrue(hold['dome'])
        self.assertAlmostEqual(hold['x'], 100, delta=1)
        self.assertEqual(hold['bottom'], 216)
        self.ink[200:213, 111:] = 0
        self.assertEqual(fermatas(self.layers), [])

    def test_dot_must_continue_across_the_gap(self):
        self.ink[200:210, :] = 0
        self.assertEqual(fermatas(self.layers), [])
        self.ink[201:209, 102:112] = 1
        self.assertEqual(fermatas(self.layers), [])

    def test_shallow_cup_needs_both_dots(self):
        self.ink[434:444, 98:109] = 0
        self.assertEqual([h['dome'] for h in fermatas(self.layers)], [True])

    def test_shallow_cup_must_align_with_the_dome(self):
        self.ink[430:] = np.roll(self.ink[430:], 36, axis=1)
        self.assertEqual([h['dome'] for h in fermatas(self.layers)], [True])

    def test_inverted_fermata_across_a_wide_margin(self):
        first, second = self.layers['staves'][:2]
        first['bottom'] = 185
        second.update(top=380, rows=list(range(460, 541, 20)), bottom=600)
        note = dict(x=101, onset=2, voice=2, fermata=True)
        bar = dict(notes=[note])
        cup = dict(x=100, top=402, bottom=424, dome=False)
        mark, = scan_holds([first, second], {0: [bar]}, [cup], {})
        self.assertEqual((mark['staff'], mark['voice'], mark['onset'], mark['y']), (0, 2, 2, 413))
        self.assertTrue(note['fermata_inverted'])
        note.clear()
        note.update(x=101, onset=2, voice=2)
        self.assertEqual(scan_holds([first, second], {0: [bar]}, [cup], {}), [])
