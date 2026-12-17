"""Check a handwritten key signature after a bass clef."""
import unittest

import cv2
import numpy as np

from scorereader.starts import _paired_sharps


class BassSharpTests(unittest.TestCase):
    def setUp(self):
        self.clefs = ['G', 'F'] * 3
        self.starts = [dict(key=1, end=45)] + [dict(key=0, end=45) for _ in self.clefs[1:]]
        bare = np.zeros((1000, 200), np.uint8)
        staves = []
        for i, clef in enumerate(self.clefs):
            y = i * 150 + 80
            staves.append(dict(number=i % 2, system=i // 2, x0=10, space=20,
                               rows=[y - 20, y, y + 20, y + 40, y + 60]))
            if clef == 'F':
                for height in (y - 10, y + 10):
                    cv2.line(bare, (78, height + 7), (92, height - 7), 1, 6)
        self.layers = dict(bare=bare, staves=staves)

    def test_sharp_in_each_system(self):
        found = _paired_sharps(self.layers, self.starts, self.clefs)
        self.assertEqual(found, {1: 95, 3: 95, 5: 95})

    def test_no_treble_sharp(self):
        self.starts[0]['key'] = 0
        self.assertEqual(_paired_sharps(self.layers, self.starts, self.clefs), {})

    def test_single_note_in_one_system(self):
        self.layers['bare'][830:870] = 0
        self.assertEqual(_paired_sharps(self.layers, self.starts, self.clefs), {})

    def test_key_change(self):
        self.starts[2]['key'] = -1
        self.assertEqual(_paired_sharps(self.layers, self.starts, self.clefs), {})
