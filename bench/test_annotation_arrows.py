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

    def test_digit_inside_a_rehearsal_box(self):
        ink = self.layers['ink']
        cv2.rectangle(ink, (183, 129), (263, 202), 1, 2)
        cv2.putText(ink, "12", (194, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 1, 3)
        heads = [dict(staff=1, cx=231, cy=178, place=8, x0=222, x1=241, y0=171, y1=185,
                      stems=[dict(direction='up', x=239, end=152)])]
        bars = {1: [200, 440]}
        self.assertEqual(without_annotation_arrows(self.layers, heads, bars), [])
        self.assertEqual(bars[1], [200, 440])
        self.assertEqual(without_annotation_arrows(self.layers, heads, {1: [60, 440]}), heads)
        ink[150:185, 260:266] = 0
        self.assertEqual(without_annotation_arrows(self.layers, heads, bars), heads)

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

    def test_quarters_below_a_label(self):
        grey = np.full((420, 500), 255, np.uint8)
        grey[188:216, 90:365] = 140
        grey[190:214, 90:350:4] = 10
        grey[220:301, 327:334] = 10
        self.layers.update(grey=grey, ink=grey < 90)
        label = dict(staff=1, cx=344, cy=210, stems=[dict(direction='down', x=330, end=300)])
        notes = [dict(staff=1, cx=x, cy=280, stems=[dict(direction='up', x=x + 10, end=190, beam_only=True)],
                      tails={'up': 2}, notenet={'flags': [0.99, 0.0, 0.01]}) for x in (60, 140, 200, 260)]
        notes[2]['notenet']['flags'] = [0.01, 0.0, 0.99]
        notes[3]['flag_ink'] = [1]
        result = without_annotation_arrows(self.layers, notes + [label], {1: [40, 330, 440]})
        self.assertEqual(result, notes)
        self.assertEqual([note['tails']['up'] for note in notes], [2, 0, 2, 2])

    def test_different_rhythm_or_system(self):
        self.layers['staves'][0]['system'] = 1
        self.assertIn(self.arrow, self.read())
        self.layers['staves'][0]['system'] = 0
        self.heads[0]['dot'] = True
        self.assertIn(self.arrow, self.read())
