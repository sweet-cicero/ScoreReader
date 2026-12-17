"""Check the difference between a short staff and a group of marks."""
import unittest

import cv2
import numpy as np

from scorereader.staves import _without_false


def _candidate(left_rows, right_rows, broken=True):
    flat = np.zeros((160, 1000), np.uint8)
    lines = [[(100, y0), (320, y1)] for y0, y1 in zip(left_rows, right_rows)]
    for start, end in lines:
        cv2.line(flat, start, end, 1, 2)
    if broken:
        flat[80:, 245:] = 0
    return flat, dict(left=100, right=320, space=16, lines=lines)


class StaffArtifactsTest(unittest.TestCase):
    def test_hairpin_and_slurs(self):
        # Only the middle of the group has equal gaps.
        flat, staff = _candidate([40, 56, 68, 88, 104], [40, 56, 76, 88, 104])
        self.assertEqual(_without_false(flat, [staff]), [])

    def test_broken_short_staff_with_a_tilt(self):
        flat, staff = _candidate([40, 56, 72, 88, 104], [49, 65, 81, 97, 113])
        self.assertEqual(_without_false(flat, [staff]), [staff])

    def test_uneven_handwritten_staff_with_continuous_lines(self):
        flat, staff = _candidate([40, 56, 68, 88, 104], [40, 56, 76, 88, 104], broken=False)
        self.assertEqual(_without_false(flat, [staff]), [staff])


if __name__ == '__main__':
    unittest.main()
