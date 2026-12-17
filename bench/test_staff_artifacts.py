"""Check the difference between a short staff and a group of marks."""
import unittest

import cv2
import numpy as np

from scorereader.staves import _ruled_table, _without_false, find_staves, line_y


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

    def test_interrupted_grid(self):
        ink, staves = self._grid(list(range(40, 341, 20)))
        ink[230:255, :] = 0
        self.assertFalse(_ruled_table(ink, staves))

    def test_smaller_staff_below_a_table(self):
        ink, _ = self._grid(list(range(40, 341, 20)))
        for y in range(40, 340, 20):
            for x in range(50, 750, 100):
                cv2.putText(ink, 'Words', (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ink = np.pad(ink, ((0, 300), (0, 0)))
        for y in range(450, 491, 10):
            cv2.line(ink, (50, y), (750, y), 1, 2)
        for x in (50, 270, 510, 750):
            cv2.line(ink, (x, 450), (x, 490), 1, 2)
        for x in range(85, 730, 50):
            cv2.ellipse(ink, (x, 470), (7, 4), 0, 0, 360, 1, -1)
            cv2.line(ink, (x + 6, 440), (x + 6, 470), 1, 2)
        staves = find_staves(255 - 255 * ink)
        self.assertEqual(len(staves), 1)
        self.assertAlmostEqual(line_y(staves[0]['lines'][0], 400), 450, delta=2)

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
