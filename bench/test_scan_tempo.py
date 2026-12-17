"""Check handwritten tempo instructions near the top staff line."""
import unittest

import cv2
import numpy as np

from scorereader.scan_tempo import changes


class TempoTest(unittest.TestCase):
    def test_rit_at_the_staff_line(self):
        ink = np.zeros((140, 220), np.uint8)
        staff = dict(x0=10, x1=210, rows=[90, 110, 130, 150, 170])
        cv2.line(ink, (10, 90), (210, 90), 1, 2)
        cv2.line(ink, (64, 68), (64, 88), 1, 3)
        cv2.line(ink, (64, 70), (74, 68), 1, 3)
        cv2.line(ink, (82, 74), (82, 84), 1, 3)
        cv2.circle(ink, (82, 64), 3, 1, -1)
        cv2.line(ink, (100, 60), (100, 84), 1, 3)
        cv2.circle(ink, (115, 80), 3, 1, -1)
        self.assertFalse(list(changes(ink, [staff])))
        cv2.line(ink, (92, 72), (108, 72), 1, 3)
        mark, = changes(ink, [staff])
        self.assertEqual((mark['mark'], mark['text'], mark['staff']), ('ritardando', 'rit.', 0))
        ink[:, 111:] = 0
        self.assertFalse(list(changes(ink, [staff])))
