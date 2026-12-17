"""Check the two voices in a handwritten cadence."""
import unittest

import cv2
import numpy as np

from scorereader.symbols import _crossed_sharp, handwritten_cadence, without_split_slashes
from scorereader.music import staff_columns


def head(staff, x, place, stem, hollow=False, **extra):
    direction, stem_x, end = stem
    return dict(staff=staff, cx=x, cy=150 - place * 10, place=place, hollow=hollow, tails={direction: 0},
                x0=x - 10, x1=x + 10, stems=[dict(direction=direction, x=stem_x, end=end)], **extra)


class HandwrittenCadenceTest(unittest.TestCase):
    def setUp(self):
        ink = np.zeros((400, 300), np.uint8)
        # The two slashes form a second. Their outer stems have opposite directions.
        cv2.line(ink, (20, 200), (20, 145), 1, 3)
        cv2.line(ink, (20, 145), (80, 125), 1, 6)
        cv2.line(ink, (80, 125), (80, 70), 1, 3)
        # The dot touches the sharp.
        cv2.line(ink, (96, 145), (91, 180), 1, 3)
        cv2.line(ink, (110, 130), (103, 173), 1, 3)
        cv2.circle(ink, (110, 130), 4, 1, -1)
        cv2.line(ink, (84, 157), (118, 149), 1, 3)
        cv2.line(ink, (84, 170), (118, 162), 1, 3)
        cv2.ellipse(ink, (212, 90), (6, 4), 0, 0, 360, 1, 2)
        staff = dict(space=20, system=0, rows=[110, 130, 150, 170, 190], x0=0, x1=290)
        self.layers = dict(_handwritten_page=True, bare=ink, staves=[staff, dict(staff, rows=[290, 310, 330, 350, 370])])
        self.holds = [dict(x=244, dome=True, bottom=90)]
        self.heads = [
            head(0, 38, 2, ('down', 20, 200), from_handdet=True, dot=True),
            head(0, 136, 0, ('down', 125, 220), y0=155, y1=165, alt=dict(bare=-1)),
            head(0, 185, 0, ('up', 200, 80)),
            head(0, 242, -3, ('down', 230, 245), hollow=True),
            head(0, 244, 0, ('up', 256, 85), from_hole=True, hole=0.3, symnet=[0.01, 0.99]),
            head(1, 48, 0, ('up', 58, 270)),
            head(1, 136, 0, ('up', 146, 270)),
            head(1, 240, 0, ('up', 250, 270), hollow=True),
        ]
        self.heads[4]['stems'].append(dict(direction='down', x=230, end=245))
        self.heads[4]['tails'] = dict(up=1, down=1)

    def read(self):
        handwritten_cadence(self.layers, self.heads, self.holds, {0: [0, 290]})

    def test_split_second_and_read_sharp(self):
        self.read()
        self.assertEqual((self.heads[1]['place'], self.heads[1]['sign']), (-1, 1))
        self.assertTrue(self.heads[-1]['from_fragment'])
        top = [h for h in self.heads if h['staff'] == 0]
        bars = staff_columns(self.layers['staves'][0], top, [0, 290], 20)
        events = [e for bar in bars for col in bar for e in col]
        for voice, expected in [(1, [(2, 1.5), (0, 0.5), (0, 2)]), (2, [(1, 1), (-1, 1), (-3, 2)])]:
            self.assertEqual([(e['place'], e['length']) for e in events if e['voice'] == voice], expected)

    def test_natural_and_single_bar(self):
        mask = np.zeros((60, 40), np.uint8)
        cv2.line(mask, (5, 10), (5, 40), 1, 3)
        cv2.line(mask, (35, 15), (35, 50), 1, 3)
        cv2.line(mask, (5, 40), (35, 33), 1, 4)
        self.assertFalse(_crossed_sharp(mask, 20))
        cv2.line(mask, (5, 22), (35, 15), 1, 4)
        self.assertFalse(_crossed_sharp(mask, 20))

    def test_missing_ink(self):
        ink = self.layers['bare']
        for y, x in [(90, 80), (90, 212), (165, 110)]:
            with self.subTest(x=x):
                self.layers['bare'] = ink.copy()
                self.layers['bare'][y-7:y+8, x-10:x+10] = 0
                self.read()
                self.assertEqual(len(self.heads), 8)
                self.assertNotIn('sign', self.heads[1])

    def test_conflicting_evidence(self):
        cases = [(1, dict(sign=0)), (1, dict(alt=None)), (1, dict(alt=dict(bare=np.nan))),
                 (4, dict(hole=0.05)), (6, dict(dot=True))]
        for index, change in cases:
            with self.subTest(change=change):
                old = self.heads[index]
                self.heads[index] = dict(old, **change)
                self.read()
                self.assertEqual(len(self.heads), 8)
                self.heads[index] = old
        self.holds.clear()
        self.read()
        self.assertEqual(len(self.heads), 8)


class SplitSlashTest(unittest.TestCase):
    def setUp(self):
        ink = np.zeros((300, 200), np.uint8)
        cv2.line(ink, (75, 155), (105, 145), 1, 4)
        cv2.line(ink, (105, 145), (105, 90), 1, 3)
        cv2.line(ink, (70, 175), (100, 165), 1, 4)
        cv2.line(ink, (70, 175), (70, 230), 1, 3)
        self.layers = dict(bare=ink, staves=[dict(space=20)], _handwritten_page=True)
        extra = head(0, 80, -0.4, ('down', 70, 230), from_floating_stem=True)
        extra.update(x0=75, x1=85)
        self.heads = [extra, head(0, 85, -2, ('down', 70, 230)), head(0, 95, 0.2, ('up', 105, 90))]

    def test_two_detected_heads_on_one_slash(self):
        self.assertEqual(without_split_slashes(self.layers, self.heads), self.heads[1:])

    def test_broken_stroke_or_missing_owner(self):
        ink = self.layers['bare']
        for y, x in [(150, 87), (118, 105), (200, 70)]:
            with self.subTest(x=x):
                self.layers['bare'] = ink.copy()
                self.layers['bare'][y-5:y+6, x-3:x+4] = 0
                self.assertEqual(without_split_slashes(self.layers, self.heads), self.heads)
        self.layers['bare'] = ink
        self.heads.pop(1)
        self.assertEqual(without_split_slashes(self.layers, self.heads), self.heads)

    def test_accidental_or_nonfloating_match(self):
        self.heads[0]['sign'] = 0
        self.assertEqual(without_split_slashes(self.layers, self.heads), self.heads)
        del self.heads[0]['sign']
        self.heads[0].pop('from_floating_stem')
        self.assertEqual(without_split_slashes(self.layers, self.heads), self.heads)
