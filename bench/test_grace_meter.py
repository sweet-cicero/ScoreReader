"""Check the difference between a common-time sign and a grace note."""
import unittest

import cv2
import numpy as np

from scorereader.symbols import _common_time_grace


class GraceMeterTest(unittest.TestCase):
    def setUp(self):
        self.staff = dict(x0=10, space=20, rows=[40, 60, 80, 100, 120])
        self.grace = dict(cx=150, place=2)
        self.ink = np.zeros((160, 320), np.uint8)
        cv2.ellipse(self.ink, (148, 80), (13, 20), 0, 40, 320, 1, 5)

    def test_opening_meter(self):
        self.assertTrue(_common_time_grace(self.ink, self.staff, self.grace))

    def test_crossed_flag(self):
        cv2.line(self.ink, (136, 89), (160, 74), 1, 2)
        self.assertFalse(_common_time_grace(self.ink, self.staff, self.grace))

    def test_other_pitch(self):
        self.grace['place'] = 3
        self.assertFalse(_common_time_grace(self.ink, self.staff, self.grace))
