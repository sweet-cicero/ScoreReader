"""Check the printed sharp and both ledger lines in a handwritten measure."""

import unittest

import cv2
import numpy as np

from scorereader.ledger import restore_sharp_half


class UpperLedgerTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((480, 720), np.uint8)
        self.staves = [{'rows': list(range(y, y + 81, 20)), 'space': 20, 'system': 1} for y in (160, 350)]
        ink = self.ink
        # The first ledger line crosses an open notehead.
        cv2.ellipse(ink, (200, 135), (13, 15), 0, 0, 360, 1, -1)
        cv2.ellipse(ink, (200, 135), (6, 10), 0, 0, 360, 0, -1)
        ink[133:138, 166:234] = 1
        ink[138:198, 190:195] = 1
        # The sharp has two short vertical strokes and two crossbars.
        for x in (160, 172):
            ink[104:142, x - 2 : x + 3] = 1
        for y in (116, 127):
            ink[y - 2 : y + 2, 154:179] = 1
        # The last quarter crosses the second ledger line.
        cv2.ellipse(ink, (450, 118), (10, 11), -25, 0, 360, 1, -1)
        ink[115:121, 427:473] = 1
        ink[135:141, 427:473] = 1
        ink[119:200, 446:451] = 1
        self.layers = {
            'staves': self.staves,
            'ink': ink,
            '_handwritten_page': True,
            'strokes': [{'x': x, 'y0': 104, 'y1': 142, 'slim': True} for x in (160, 172)]
            + [{'x': 200, 'y0': 120, 'y1': 198, 'slim': True}],
        }
        self.last = {
            'staff': 0,
            'cx': 450,
            'cy': 118,
            'stems': [{'direction': 'down'}],
            'tails': {},
            'place': 8,
            'hollow': True,
        }
        self.heads = [
            self.last,
            {'staff': 0, 'cx': 600, 'place': 6, 'hollow': True, 'sign': 1},
            {'staff': 1, 'cx': 203, 'place': 1, 'hollow': True, 'dot': True, 'stems': [{}]},
        ]

    def read(self, rests=()):
        restore_sharp_half(self.layers, self.heads, {0: [110, 536]}, rests)

    def test_restore_pitch_and_duration(self):
        self.read()
        self.assertEqual(len(self.heads), 4)
        first = self.heads[-1]
        self.assertEqual((first['place'], first['sign'], first['hollow'], first['dot']), (6, 1, True, False))
        self.assertFalse(self.last['hollow'])
        self.read()
        self.assertEqual(len(self.heads), 4)

    def test_keep_a_hollow_note(self):
        self.last['hole'] = 0.12
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_sharp(self):
        self.ink[100:145, 150:177] = 0
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_filled_head(self):
        self.ink[100:115, 435:470] = 0
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_reject_a_dot(self):
        self.ink[121:127, 223:229] = 1
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_openings(self):
        self.ink[124:135, 194:207] = 1
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_other_staff_and_no_rest(self):
        self.read([{'staff': 0, 'x': 199}])
        self.assertTrue(self.last['hollow'])
        self.heads.pop()
        self.read()
        self.assertTrue(self.last['hollow'])
