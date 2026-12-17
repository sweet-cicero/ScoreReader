"""Check printed and hand-drawn fermatas on scanned staves."""
import unittest

import cv2
import numpy as np

from scorereader.fermatas import fermatas


class FermataTest(unittest.TestCase):
    def test_tall_dot_under_hand_drawn_dome(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 70), (28, 31), 0, 180, 360, 1, 4)
        cv2.ellipse(ink, (100, 66), (4, 8), 0, 0, 360, 1, -1)
        staff = dict(x0=0, x1=200, rows=[84, 104, 124, 144, 164])
        layers = dict(space=20, bare=ink, staves=[staff])
        hold, = fermatas(layers)
        self.assertTrue(hold['dome'])
        self.assertAlmostEqual(hold['x'], 100, delta=1)
        self.assertEqual(fermatas(dict(layers, staves=[])), [])
        staff['rows'] = [30, 50, 70, 90, 110]
        self.assertEqual(fermatas(layers), [])

    def test_arc_without_a_centered_dot(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 70), (28, 31), 0, 180, 360, 1, 4)
        staff = dict(x0=0, x1=200, rows=[84, 104, 124, 144, 164])
        layers = dict(space=20, bare=ink, staves=[staff])
        self.assertEqual(fermatas(layers), [])
        cv2.ellipse(ink, (115, 66), (4, 8), 0, 0, 360, 1, -1)
        self.assertEqual(fermatas(layers), [])
