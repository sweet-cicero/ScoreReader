"""Check a handwritten arrow before two matching choral passages."""
import unittest

import cv2
import numpy as np

from scorereader.symbols import without_annotation_arrows


class AnnotationArrowTest(unittest.TestCase):
    def setUp(self):
        ink = np.zeros((420, 500), np.uint8)
        cv2.polylines(ink, [np.int32([(104, 306), (95, 335), (95, 350), (105, 368)])], False, 1, 2)
        staves = [dict(space=20, rows=list(range(y, y+81, 20)), system=0) for y in (60, 220)]
        self.layers = dict(ink=ink, staves=staves, _handwritten_page=True)
        stem = dict(direction='down', x=104, end=368, turn=0.3)
        self.arrow = dict(cx=114, staff=1, stems=[stem], hollow=True, hole=0.34)
        self.heads = []
        for i in (0, 1):
            for x in (160, 238, 316, 394):
                for direction in ('up', 'down'):
                    self.heads.append(dict(staff=i, cx=x, stems=[dict(direction=direction)],
                                           tails={direction: int(x != 160)}))

    def read(self):
        return without_annotation_arrows(self.layers, [self.arrow] + self.heads, {0: [60, 440], 1: [65, 445]})

    def test_curved_arrow(self):
        self.assertEqual(self.read(), self.heads)

    def test_straight_stem(self):
        ink = self.layers['ink']
        ink.fill(0)
        cv2.line(ink, (104, 306), (104, 368), 1, 2)
        self.assertIn(self.arrow, self.read())

    def test_shaded_label_above_a_barline(self):
        grey = np.full((420, 500), 255, np.uint8)
        grey[188:216, 50:235] = 140
        grey[190:214, 60:220:4] = 10
        grey[220:301, 197:204] = 10
        self.layers.update(grey=grey, ink=grey < 90)
        heads = [dict(staff=1, cx=218, cy=y, stems=[dict(direction='down', x=200, end=300)])
                 for y in (190, 210)]
        bars = {1: [60, 440]}
        self.assertEqual(without_annotation_arrows(self.layers, heads, bars), [])
        self.assertEqual(bars[1], [60, 200, 440])
        self.layers['ink'][245:265] = 0
        self.assertEqual(without_annotation_arrows(self.layers, heads, bars), heads)
        self.layers['ink'] = grey < 90
        grey[188:216, 50:235] = 255
        self.assertEqual(without_annotation_arrows(self.layers, heads, bars), heads)

    def test_different_rhythm_or_system(self):
        self.layers['staves'][0]['system'] = 1
        self.assertIn(self.arrow, self.read())
        self.layers['staves'][0]['system'] = 0
        self.heads[0]['dot'] = True
        self.assertIn(self.arrow, self.read())
