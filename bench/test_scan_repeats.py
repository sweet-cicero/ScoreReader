"""Check repeats with wings and dots at the staff edges."""
import unittest
from xml.etree import ElementTree

import cv2
import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader.abc_export import to_abc
from scorereader.music import musicxml
from scorereader.repeats import read_repeats


class WingedRepeatTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((560, 700), 255, np.uint8)
        self.staves = []
        for i, top in enumerate((60, 220, 380)):
            rows = [top + 20 * j for j in range(5)]
            for row in rows:
                cv2.line(self.grey, (90, row), (610, row), 0, 2)
            self.staves.append(dict(rows=rows, x0=90, x1=610, space=20, system=i))
        self.layers = dict(grey=self.grey, staves=self.staves, ink=np.zeros_like(self.grey), space=20)
        self.bars = {i: [230, 460] for i in range(3)}

    def draw(self, index, left, wings=True):
        x = 90 if left else 610
        dx = 1 if left else -1
        top = self.staves[index]['rows'][0]
        bottom = top + 80
        cv2.rectangle(self.grey, (x - dx * 22, top), (x, bottom), 15, -1)
        for y in (top + 30, top + 50):
            cv2.circle(self.grey, (x + dx * 11, y), 4, 15, -1)
        if wings:
            for y, dy in ((top, -1), (bottom, 1)):
                cv2.line(self.grey, (x, y), (x + dx * 24, y + dy * 25), 15, 7)

    def test_recover_the_pair_before_blot_removal(self):
        self.draw(0, True)
        self.assertEqual(read_repeats(self.layers, self.bars), {})
        self.draw(2, False)
        result = read_repeats(self.layers, self.bars)
        self.assertEqual(result, {0: {0: {'forward': True, 'backward': False}},
                                  2: {2: {'forward': False, 'backward': True}}})
        bars = [dict(clef='G', key=0, system=i // 3,
                     notes=[dict(onset=0, length=4, voice=1, step='C', alter=0, octave=4, midi=60)])
                for i in range(9)]
        for system, repeats in result.items():
            for k, pair in repeats.items():
                for flag, present in pair.items():
                    bars[3 * system + k]['repeat_' + flag] = present
        bars[0]['markings'] = [dict(mark='repeat', text=t, voice=1, placement='above', onset=0)
                               for t in ('SING THREE TIMES', '3X')]
        xml = musicxml([bars])
        repeats = ElementTree.fromstring(xml).iter('repeat')
        self.assertEqual([(r.get('direction'), r.get('times')) for r in repeats],
                         [('forward', None), ('backward', '3')])
        abc = to_abc([bars])
        self.assertEqual((abc.count('|:'), abc.count(':|')), (1, 1))
        self.assertEqual(check_exports([bars], {}, xml), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_ordinary_bars_and_damaged_pairs(self):
        self.draw(0, True, wings=False)
        self.draw(2, False)
        self.assertEqual(read_repeats(self.layers, self.bars), {})
        self.draw(0, True)
        self.grey[425:436, 594:605] = 255
        self.assertEqual(read_repeats(self.layers, self.bars), {})
