"""Check the difference between a short staff and a group of marks."""
import unittest

import cv2
import numpy as np

from scorereader.staves import _ruled_table, _without_false


def _candidate(left_rows, right_rows, broken=True):
    flat = np.zeros((160, 1000), np.uint8)
    lines = [[(100, y0), (320, y1)] for y0, y1 in zip(left_rows, right_rows)]
    for start, end in lines:
        cv2.line(flat, start, end, 1, 2)
    if broken:
        flat[80:, 245:] = 0
    return flat, dict(left=100, right=320, space=16, lines=lines)


class StaffArtifactsTest(unittest.TestCase):
    @staticmethod
    def _grid(rows):
        ink = np.zeros((400, 800), np.uint8)
        for y in rows:
            cv2.line(ink, (50, y), (750, y), 1, 2)
        for x in range(50, 751, 100):
            cv2.line(ink, (x, rows[0]), (x, rows[-1]), 1, 2)
        return ink, [dict(left=50, right=750, space=20,
                          lines=[[(50, y), (750, y)] for y in group])
                     for group in (rows[start:start + 5] for start in range(0, len(rows) - 4, 5))]

    def test_table_with_a_double_height_row(self):
        rows = [y for y in range(40, 341, 20) if y != 240]
        self.assertTrue(_ruled_table(*self._grid(rows)))

    def test_connected_barlines_with_an_alternate_ending(self):
        ink, staves = self._grid(list(range(60, 141, 20)) + list(range(180, 261, 20)))
        cv2.line(ink, (350, 40), (750, 40), 1, 2)
        cv2.line(ink, (350, 40), (350, 55), 1, 2)
        self.assertFalse(_ruled_table(ink, staves))

    def test_table_above_a_score(self):
        ink, staves = self._grid(list(range(40, 341, 20)))
        ink[230:255, :] = 0
        self.assertFalse(_ruled_table(ink, staves))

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
