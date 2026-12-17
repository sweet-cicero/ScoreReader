"""Check highlights that cross both staves in a system."""
import unittest

import cv2
import numpy as np

from scorereader.layers import read_layers


class HighlighterTest(unittest.TestCase):
    def test_stem_in_highlight(self):
        grey = np.full((500, 450), 255, np.uint8)
        grey[25:448, 289:322] = 75
        lines = [list(range(y, y + 81, 20)) for y in (80, 300)]
        for staff in lines:
            for y in staff:
                grey[y-2:y+3, 20:430] = 0
        cv2.ellipse(grey, (311, 160), (13, 9), 0, 0, 360, 0, 4)
        cv2.line(grey, (304, 165), (304, 215), 0, 6)
        cv2.ellipse(grey, (303, 330), (13, 9), 0, 0, 360, 0, 4)
        cv2.line(grey, (313, 325), (313, 238), 0, 6)
        places = [dict(top=0, bottom=500, lines=lines, x=[(20, 430)] * 2)]
        ink = read_layers(grey, places)['ink']
        self.assertEqual(ink[155, 311], 0)
        self.assertEqual(ink[330, 303], 0)
        self.assertEqual(ink[205, 304], 1)
        self.assertEqual(ink[270, 313], 1)
        self.assertEqual(ink[160, 311], 1)
        self.assertEqual(ink[330, 290], 1)

    def test_gray_lines_beside_a_black_barline(self):
        grey = np.full((500, 450), 255, np.uint8)
        lines = [list(range(y, y + 81, 20)) for y in (80, 300)]
        for staff in lines:
            for y in staff:
                grey[y-2:y+3, 20:430] = 0
        grey[80:381, 292:298] = 60
        grey[80:381, 308:314] = 65
        grey[80:381, 300:306] = 0
        places = [dict(top=0, bottom=500, lines=lines, x=[(20, 430)] * 2)]
        ink = read_layers(grey, places)['ink']
        self.assertEqual(ink[180, 303], 1)
        self.assertEqual(ink[180, 295], 1)
        self.assertEqual(ink[180, 311], 1)

    def test_intact_stripe_and_divided_stripe(self):
        from scorereader.layers import _highlight_stripes

        between = np.full((70, 200), 255, np.uint8)
        between[:, 20:45] = 65
        between[:, 100:128] = 65
        between[:, 110:116] = 0
        self.assertEqual(list(_highlight_stripes(between, 20)), [(20, 45, False), (100, 128, True)])
        between[:, 110:116] = 255
        self.assertEqual(list(_highlight_stripes(between, 20)), [(20, 45, False)])

    def test_repaired_stripe_cannot_decide_page_style(self):
        from scorereader.reader import _head_agreement

        heads = [dict(staff=0, cx=20 * i, cy=50) for i in range(20)]
        missing = [dict(staff=1, cx=20 * i, cy=50) for i in range(7)]
        stripe = [(0, 25, 10, 75)]
        detections = heads + missing[1:2]
        self.assertEqual(_head_agreement(detections, heads, 10, []), (True, False))
        self.assertEqual(_head_agreement(detections, heads, 10, stripe), (False, False))
        self.assertEqual(_head_agreement(missing, heads, 10, []), (False, True))
        self.assertEqual(_head_agreement(missing, heads, 10, stripe), (False, False))
