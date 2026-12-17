"""Check the clefs of a choir above another choir or a piano."""
import unittest
from unittest.mock import patch

from scorereader import starts


class SectionClefTest(unittest.TestCase):
    def shapes(self, pattern):
        return [dict(clef='F' if c == 'F' else 'G', over=0.1 if c == 'F' else 0.9,
                     under={'G': 1.3, 'T': 2.3, 'F': -0.9}[c], wide=2.3, eight=c == 'T',
                     key=0, key_clef=None, x0=20, x1=43, left=10, time=None, chains={})
                for c in pattern]

    def read(self, shapes, width):
        staves = [dict(system=i // width, number=i % width, space=10, x0=10) for i in range(len(shapes))]
        with (patch.object(starts, 'read_start', side_effect=shapes),
              patch.object(starts.headnet, 'weights', return_value=None),
              patch.object(starts, 'TIME', None)):
            result = starts.read_starts(dict(staves=staves))
        return ''.join(result['clefs'])

    def test_two_choirs(self):
        shapes = self.shapes('GGTFGGTFGF')
        shapes[6]['eight'] = False
        self.assertEqual(self.read(shapes, 10), 'GGGFGGGFGF')
        self.assertTrue(shapes[6]['eight'])

    def test_two_systems_with_a_bass_key_signature(self):
        shapes = self.shapes('GGGFGF' * 2)
        for s in shapes:
            s.update(key=-1, key_clef=s['clef'], miss=0.9, chains={(s['clef'], 'flat'): ([dict(x0=55, x1=65)], 0)})
        with patch.object(starts, 'KEY_PLACES', False):
            self.assertEqual(self.read(shapes, 6), 'GGGFGF' * 2)

    def test_keep_a_treble_clef_when_the_shape_is_uncertain(self):
        shapes = self.shapes('GGGFGF')
        self.assertEqual(self.read(shapes, 6), 'GGGGGF')
        shapes = self.shapes('GGTGGGTFGF')
        shapes[3].update(clef='F', under=0.3)
        self.assertEqual(self.read(shapes, 10), 'GGGGGGGFGF')
        shapes = self.shapes('GGTFGFGGTGGF')
        self.assertEqual(self.read(shapes, 6), 'GGGGGF' * 2)

    def test_piano_with_two_treble_clefs(self):
        shapes = self.shapes('GGTFGG')
        self.assertEqual(self.read(shapes, 6), 'GGGFGG')
        shapes[-1]['over'] = 2.4
        self.assertEqual(self.read(shapes, 6), 'GGGFGF')
