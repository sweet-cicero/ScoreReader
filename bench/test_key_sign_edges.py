"""Check for a clipped sharp at the end of a key signature."""
import unittest
from unittest.mock import patch

import numpy as np

from scorereader import signs


class KeySignEdgeTest(unittest.TestCase):
    def read(self, connected, first=40):
        bare = np.zeros((120, 140), np.uint8)
        bare[25:83, 36:40] = 1
        bare[21:79, 51:55] = 1
        left = 32 if connected else 48
        bare[36:43, left:57] = bare[58:65, left:57] = 1
        head = dict(x0=79, x1=105, cx=92, cy=65, place=1, stems=[])
        with patch.object(signs, '_load_accnet', return_value={}), patch.object(
                signs._classify, 'classify_accidentals', return_value=[[0., 1., 0., 0.]]):
            return signs._acc_refine(dict(bare=bare), dict(space=20), 0, first,
                                     [head], [head], [], [], lambda *_: [])

    def test_key_sharp(self):
        self.assertEqual(self.read(True), [])

    def test_separate_accidental_after_key(self):
        self.assertEqual(self.read(False)[0]['kind'], 'sharp')

    def test_clipped_sharp_inside_bar(self):
        self.assertEqual(self.read(True, first=12)[0]['kind'], 'sharp')
