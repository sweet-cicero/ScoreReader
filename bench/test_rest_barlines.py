"""Check a barline beside a handwritten quarter rest."""
import unittest

import cv2
import numpy as np

from scorereader import expression, markings, rests
from scorereader.symbols import bar_lines


class RestBarlineTest(unittest.TestCase):
    def setUp(self):
        self.staff = dict(rows=[40, 70, 100, 130, 160], x0=0, x1=340, space=30, system=0)
        self.ink = np.zeros((200, 340), np.uint8)
        for y in self.staff['rows']:
            self.ink[y - 4:y + 5] = 1
        cv2.line(self.ink, (195, 40), (195, 160), 1, 7)
        # Thick staff lines can remain in the mask beside a barline.
        self.layers = dict(ink=self.ink, lines=np.zeros_like(self.ink), staves=[self.staff], space=30)

    def draw_rest(self):
        points = np.array([(157, 74), (177, 94), (156, 116), (166, 123), (163, 136), (171, 145)])
        cv2.polylines(self.ink, [points], False, 1, 6)

    def test_slur_across_a_line_is_not_a_half_rest(self):
        block = dict(top=84, bottom=100, x=170, sits=True)
        self.ink.fill(0)
        self.ink[97:104] = 1
        cv2.ellipse(self.ink, (170, 140), (62, 50), 0, 202, 338, 1, 12)
        self.assertTrue(rests._slur_over_line(self.ink, block, 30))
        self.ink[107:125, 110:170] = 0
        self.assertFalse(rests._slur_over_line(self.ink, block, 30))
        self.ink[84:101, 150:191] = 1
        self.ink[100:134, 122:127] = 1
        self.assertFalse(rests._slur_over_line(self.ink, block, 30))

    def test_tempo_after_the_rest(self):
        self.draw_rest()
        edge, = bar_lines(self.layers, [])[0]
        self.assertEqual(edge, 195)
        bars = [dict(notes=[]), dict(notes=[])]
        for x in (88, 230, 285):
            notes = bars[int(x > edge)]['notes']
            notes.append(dict(x=x, onset=len(notes), length=1))
        words = [dict(text='rit', x0=213, x1=273, top=6, bottom=36)]
        tempo, = markings.attach([self.staff], {0: bars}, expression.vector(words, [self.staff]))
        self.assertEqual((tempo['mark'], tempo['bar'], tempo['onset']), ('ritardando', 1, 0))

    def test_stem_with_a_notehead(self):
        self.draw_rest()
        cv2.ellipse(self.ink, (211, 50), (19, 10), 0, 0, 360, 1, -1)
        self.assertEqual(bar_lines(self.layers, [])[0], [])

    def test_straight_stroke_beside_the_stem(self):
        cv2.line(self.ink, (166, 72), (166, 150), 1, 5)
        self.assertEqual(bar_lines(self.layers, [])[0], [])


if __name__ == '__main__':
    unittest.main()
