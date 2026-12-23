"""Check the clefs of a choir above another choir or a piano."""
import unittest
from unittest.mock import patch

from scorereader import starts


class SectionClefTest(unittest.TestCase):
    def test_a_double_bar_can_touch_a_treble_clef(self):
        import numpy as np

        staff = dict(space=20, rows=list(range(60, 141, 20)))
        ink = np.zeros((210, 210), np.uint8)
        ink[60:141, 24:28] = 1
        ink[60:141, 35:39] = 1
        ink[22:184, 98:103] = 1
        self.assertEqual(starts._double_bar_clef(ink, staff, 20, 108), 38)
        ink[:60, 98:103] = 0
        self.assertIsNone(starts._double_bar_clef(ink, staff, 20, 108))
        ink[22:60, 98:103] = 1
        ink[:, 35:39] = 0
        self.assertIsNone(starts._double_bar_clef(ink, staff, 20, 108))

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

    def test_divided_choir_requires_both_clef_patterns(self):
        shapes = self.shapes('GFGGFGF')
        staves = [dict(system=j, number=i) for j, width in enumerate((2, 3, 2)) for i in range(width)]
        self.assertIsNone(starts.divided_choir(staves, shapes))
        for shape in shapes:
            shape['key_clef'] = shape['clef']
        self.assertEqual(starts.divided_choir(staves, shapes), [0, 2, 0, 1, 2, 0, 2])
        shapes[-1].update(clef='G', key_clef='G')
        self.assertIsNone(starts.divided_choir(staves, shapes))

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

    def test_trio_in_the_same_key_as_the_choir(self):
        shapes = self.shapes('GFGGGGGF')
        for s in shapes:
            s.update(key=-2, key_clef=s['clef'], miss=0.2,
                     chains={(s['clef'], 'flat'): ([dict(x0=55, x1=65), dict(x0=65, x1=75)], 0)})
        with patch.object(starts, 'KEY_PLACES', False):
            self.assertEqual(self.read(shapes, 2), 'GFGGGGGF')
            for i in (3, 5):
                shapes[i]['miss'] = 0.9
            self.assertEqual(self.read(shapes, 2), 'GFGFGFGF')

    def test_single_bass_staff_before_treble_and_bass(self):
        shapes = self.shapes('FFGFGF')
        for s in shapes:
            s.update(key=-1, key_clef=s['clef'], miss=0.1)
        shapes[4].update(key=-4, key_clef='F')
        staves = [dict(system=j, number=i) for j, width in enumerate((1, 1, 2, 2)) for i in range(width)]
        self.assertEqual(starts._clef_changes(staves, shapes, -1), {0: 'F', 1: 'F', 2: 'G', 4: 'G'})
        shapes[2]['key_clef'] = 'F'
        self.assertEqual(starts._clef_changes(staves, shapes, -1), {})

    def test_hymns_with_different_clefs_and_keys(self):
        shapes = self.shapes('GF' + 'GG' * 2)
        staves = []
        for i, shape in enumerate(shapes):
            y = i * 120 + (90 if i >= 2 else 0)
            staves.append(dict(system=i // 2, number=i % 2, space=10, x0=10,
                               rows=[y + 10 * n for n in range(5)]))
            key, kind = (1, 'sharp') if i < 2 else (-2, 'flat')
            signs = [dict(x0=55 + j * 10, x1=65 + j * 10) for j in range(abs(key))]
            shape.update(key=key, key_clef=shape['clef'], miss=0.2, end=signs[-1]['x1'],
                         chains={(shape['clef'], kind): (signs, 0)})
        with (patch.object(starts, 'read_start', side_effect=shapes),
              patch.object(starts.headnet, 'weights', return_value=None),
              patch.object(starts, 'KEY_PLACES', False),
              patch.object(starts, 'TIME', None)):
            result = starts.read_starts(dict(staves=staves))
        self.assertEqual(result['clefs'], list('GFGGGG'))
        self.assertEqual(result['keys'], [1, 1, -2, -2, -2, -2])
        self.assertEqual(result['ends'][:2], [65, 65])

        shapes[0]['key_clef'] = 'F'
        self.assertFalse(starts._distinct_sections(shapes, staves))
        shapes[0]['key_clef'] = 'G'
        shapes[0]['key'] = shapes[1]['key'] = -1
        self.assertFalse(starts._distinct_sections(shapes, staves))
        shapes[0]['key'] = shapes[1]['key'] = 1
        staves[2]['rows'] = [240 + j * 10 for j in range(5)]
        self.assertFalse(starts._distinct_sections(shapes, staves))
