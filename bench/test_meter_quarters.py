"""Check a repeated quarter note beside a change of meter."""
import unittest

import cv2
import numpy as np

from scorereader.meter import quarters_after_change


class RepeatedQuarterTest(unittest.TestCase):
    def setUp(self):
        ink = np.zeros((350, 450), np.uint8)
        staves = [dict(system=0, space=20, rows=list(range(y, y+81, 20))) for y in (40, 200)]
        for s in staves:
            ink[s['rows'], :] = 1
        self.heads = []
        for i in (0, 1):
            y = 100 + 160 * i
            for x in (90, 150, 210, 270):
                cv2.ellipse(ink, (x, y), (11, 8), -15, 0, 360, 1, -1)
                cv2.line(ink, (x+10, y), (x+10, y-55), 1, 2)
                if i == 0 and x == 90:
                    continue
                stem = dict(direction='up', x=x+10, end=y-55)
                self.heads.append(dict(cx=x, cy=y, staff=i, place=-2, hollow=False, stems=[stem]))
        self.layers = dict(ink=ink, grey=255 - 255 * ink, staves=staves,
                           strokes=[dict(slim=True, x=100, y0=45, y1=103)])
        self.times = {i: [dict(x1=80, paired_mid=True, parsed_meter=(4, 4, None))] for i in (0, 1)}
        self.bars = {0: [60, 310], 1: [60, 310]}

    def read(self, rests=()):
        return quarters_after_change(self.layers, self.heads, self.times, self.bars, rests)

    def test_first_quarter_beside_digit(self):
        note, = self.read()
        self.assertEqual((note['cx'], note['cy'], note['place']), (90, 100, -2))
        self.assertEqual(note['tails'], {'up': 0})
        self.heads.append(note)
        self.assertEqual(self.read(), [])

    def test_require_a_visible_head_and_one_stem(self):
        self.layers['strokes'] *= 2
        self.assertEqual(self.read(), [])
        self.layers['strokes'].pop()
        self.layers['grey'][85:116, 73:107] = 255
        self.assertEqual(self.read(), [])

    def test_require_the_same_meter_and_rhythm(self):
        self.assertEqual(self.read([dict(staff=0, x=94)]), [])
        self.times[1][0]['parsed_meter'] = (3, 4, None)
        self.assertEqual(self.read(), [])
        self.times[1][0]['parsed_meter'] = (4, 4, None)
        self.heads[-1]['dot'] = True
        self.assertEqual(self.read(), [])

    def test_reject_a_bar_edge_or_an_incomplete_image(self):
        self.bars[0].insert(1, 200)
        self.assertEqual(self.read(), [])
        self.bars[0].pop(1)
        self.layers['grey'] = self.layers['grey'][:100]
        self.assertEqual(self.read(), [])
