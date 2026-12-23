"""Check short strokes beside handwritten accidentals."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import classify
from scorereader.symbols import without_accidental_heads


class AccidentalHeadTest(unittest.TestCase):
    def setUp(self):
        self.layers = dict(_handwritten_page=True, staves=[dict(space=20, rows=[50, 70, 90, 110, 130])])
        self.extra = dict(staff=0, cx=80, cy=90, stems=[dict(length=30)], tails={})
        self.note = dict(staff=0, cx=130, cy=90, sign=1, notenet=dict(acc=[0, 1, 0, 0]))
        self.heads = [self.extra, self.note]

    def check(self, expected, bars=()):
        self.assertEqual(without_accidental_heads(self.layers, self.heads, {0: bars}), expected)

    def test_two_readers_agree(self):
        for sign, kind in ((1, 1), (-1, 2), (0, 3)):
            with self.subTest(sign=sign):
                self.note.update(sign=sign, notenet=dict(acc=np.eye(4)[kind]))
                scores = np.zeros((3, len(classify.CLASSES)))
                scores[1, classify.ACC_IDS[kind - 1]] = 0.98
                with patch.object(classify, 'load_hand_weights', return_value={}), \
                        patch.object(classify, 'classify_points', return_value=scores):
                    self.check([self.note])
                    self.check(self.heads, bars=[115])
                    self.extra['stems'][0]['length'] = 60
                    self.check(self.heads)
                    self.extra['stems'][0]['length'] = 30
                    self.extra['tails'] = {'down': 1}
                    self.check(self.heads)
                    self.extra['symnet'] = scores[1]
                    self.check([self.note])
                    self.extra.pop('symnet')
                    self.extra['tails'] = {}
                    scores[1, :] = 0
                    scores[1, 0] = 1
                    self.check(self.heads)

    def test_chord_and_intervening_note(self):
        for x in (82, 105):
            self.heads.append(dict(staff=0, cx=x, cy=120, stems=[]))
            self.check(self.heads)
            self.heads.pop()

    def test_slanted_sharp_with_a_false_half_note(self):
        self.note['cy'] = 102
        self.extra.update(sign=1, hollow=True, cy=102, notenet=dict(acc=[.9, .1, 0, 0]))
        stem = self.extra['stems'][0]
        stem.update(length=33, direction='up')
        ink = np.zeros((180, 240), np.uint8)
        self.layers['ink'] = ink
        for y in (91, 109):
            cv2.line(ink, (58, y), (102, y), 1, 4)
        cv2.line(ink, (61, 123), (89, 77), 1, 4)
        self.check(self.heads)
        cv2.line(ink, (71, 123), (99, 77), 1, 4)
        self.check([self.note])
        self.check(self.heads, bars=[106])
        stem['length'] = 44
        self.check(self.heads)
        stem['length'] = 33
        self.extra['notenet'] = dict(acc=[.05, .95, 0, 0])
        self.check(self.heads)

    def test_slanted_sharp_with_a_long_lower_stroke(self):
        self.note['cy'] = 100
        self.extra['stems'][0].update(length=43, direction='down')
        ink = np.zeros((180, 240), np.uint8)
        self.layers['ink'] = ink
        with patch.object(classify, 'load_hand_weights', return_value=None):
            for y in (91, 109):
                cv2.line(ink, (58, y), (102, y), 1, 4)
            cv2.line(ink, (61, 123), (89, 77), 1, 4)
            self.check(self.heads)
            cv2.line(ink, (71, 123), (99, 77), 1, 4)
            self.check([self.note])
            self.check(self.heads, bars=[105])
            self.extra['hollow'] = True
            self.check(self.heads)
            self.extra['hollow'] = False
            self.extra['stems'][0]['length'] = 55
            self.check(self.heads)
            self.extra['stems'][0]['length'] = 43
            self.note.update(sign=0, notenet=dict(acc=[0, 0, 0, 1]))
            self.check(self.heads)

    def test_handwritten_sharp(self):
        if classify.load_hand_weights() is None:
            self.skipTest('The handwritten symbol weights are unavailable.')
        bare = np.zeros((180, 240), np.uint8)
        for x in (75, 85):
            cv2.line(bare, (x - 8, 110), (x + 8, 70), 1, 4)
        for y in (84, 96):
            cv2.line(bare, (65, y + 3), (95, y - 3), 1, 5)
        cv2.ellipse(bare, (130, 90), (13, 8), -20, 0, 360, 1, -1)
        cv2.line(bare, (140, 90), (140, 30), 1, 3)
        grey = 255 - bare * 255
        for row in self.layers['staves'][0]['rows']:
            grey[row - 1:row + 1] = 0
        self.layers.update(grey=grey, bare=bare)
        self.check([self.note])


if __name__ == '__main__':
    unittest.main()
