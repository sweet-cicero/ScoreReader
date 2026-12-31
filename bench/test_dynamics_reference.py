"""Check the independent PDF reference without the private score libraries."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.dynamics_reference import _glyph, _labels, _wedges, reference


def _span(font, text, x=10, y=50):
    chars = [(ord(c), idx, (x + 5 * idx, y), (x + 5 * idx, y - 8, x + 5 * idx + 5, y + 2))
             for idx, c in enumerate(text)]
    return dict(font=font, chars=chars, size=10, type=0)


def _path(*lines):
    return dict(type='s', width=0.5, items=[('l', p, q) for p, q in lines])


class TestReference(unittest.TestCase):
    def test_toccata_crescendo(self):
        glyph = _span('Toccata', 'c')
        glyph['chars'][0] = (ord('c'), 99, (10, 50), (10, 42, 19.69, 52))
        mark, = _labels([glyph, _span('Toccata', 'c'), dict(glyph, font='Times')])
        self.assertEqual((mark['mark'], mark['text']), ('cresc.', 'cresc.'))
        self.assertAlmostEqual(mark['x'], 14.845)
        self.assertNotIn('x2', mark)

    def test_font_specific_letters(self):
        for font, text, expected in [('Petrucci', 'FPp', ['mf', 'mp', 'p']),
                                     ('Maestro', 'ƒπß', ['ff', 'pp', 'sfz']),
                                     ('Anastasia', 'ß', []), ('Aloisen', '•\uf090', ['f', 'p']),
                                     ('NWC2STDA', 'fp', []), ('Bravura', '\ue520\ue522\ue52b', ['p', 'f', 'pp']),
                                     ('TimesNewRoman', 'FPp', [])]:
            with self.subTest(font=font):
                self.assertEqual([m['mark'] for m in _labels([_span(font, text)])], expected)

    def test_subset_conflicts(self):
        self.assertEqual(_glyph('Maestro', 0x039F, 46, 0.859), 'mp')
        self.assertIsNone(_glyph('Maestro', 0x039F, 46, 0.30))

    def test_separate_italic_letters(self):
        spans = [_span('Times-Italic', c, x=5 * i) for i, c in enumerate('crescendo')]
        self.assertEqual(_labels(spans)[0]['mark'], 'cresc.')
        spans[-1] = _span('Times-Italic', 'o', x=40, y=70)
        self.assertEqual(_labels(spans), [])
        self.assertEqual(_glyph('Petrucci', 36, 9, 0.437), 'p')
        self.assertIsNone(_glyph('Petrucci', 36, 9, 0.292))
        self.assertEqual(_glyph('Petrucci', 33, 1, 0.82), 'pp')
        self.assertIsNone(_glyph('Petrucci', 33, 1, 0.29))
        self.assertEqual(_glyph('Maestro', 207, 185, 0.74), 'fff')
        self.assertIsNone(_glyph('Maestro', 207, 161, 0.32))

    def test_text_runs(self):
        spans = [_span('Times-Italic', 'poco cresc.'), _span('Times', 'dim'),
                 _span('Times', 'Crescens'), _span('Times-Italic', 'dim.dim.'),
                 dict(_span('Maestro', 'f'), type=3)]
        marks = _labels(spans)
        self.assertEqual([m['mark'] for m in marks], ['cresc.', 'dim.', 'dim.'])
        self.assertEqual(marks[0]['x'], 50)
        self.assertEqual(marks[0]['text'], 'poco cresc.')

    def test_repeated_modifier_and_original_abbreviation(self):
        spans = [_span('Times-Italic', 'poco a poco cresc. al fine'),
                 _span('Times-Italic', 'dim. poco a poco', y=80),
                 _span('Times-Italic', 'più cres. . .', y=100)]
        page = SimpleNamespace(get_texttrace=lambda: spans, get_cdrawings=lambda: [])
        words = [m['text'] for m in reference(page)['marks']]
        self.assertEqual(words, ['poco a poco cresc.', 'dim. poco a poco', 'più cres.'])

    def test_extent_with_a_ligature(self):
        span = _span('Times-Italic', 'poco a poco cresc. al ﬁne')
        item, = _labels([span])
        self.assertEqual((item['text'], item['suffix']), ('poco a poco cresc.', 'al fine'))
        span['chars'][-1] = _span('Times-Italic', 'e', y=75)['chars'][0]
        self.assertNotIn('suffix', _labels([span])[0])

    def test_separate_staves_in_one_run(self):
        span = _span('Times-Italic', 'poco ')
        span['chars'].extend(_span('Times-Italic', 'dim.', y=85)['chars'])
        self.assertEqual(_labels([span])[0]['text'], 'dim.')

    def test_abbreviated_changes(self):
        spans = [_span('CIDFont+F3', 'piu cres. . .'), _span('Times-Italic', 'decres. dimin.')]
        self.assertEqual([m['mark'] for m in _labels(spans)], ['cresc.', 'decresc.', 'dim.'])

    def test_overprints_and_uncertain_pages(self):
        page = SimpleNamespace(get_texttrace=lambda: [_span('Maestro', 'p'), _span('Maestro', 'p', x=10.05)],
                               get_cdrawings=lambda: [])
        self.assertEqual(reference(page), {'coverage': 'partial', 'marks': [
            {'mark': 'p', 'x': 12.5, 'y': 49, 'size': 10}]})
        page.get_texttrace = lambda: []
        self.assertEqual(reference(page), {'coverage': 'unsupported', 'marks': []})

    def test_asymmetric_and_filled_wedges(self):
        tilted = _path(((20, 25), (80, 17)), ((21, 12), (80, 17)))
        polygon = [(10, 44), (70, 40), (70, 41), (20, 44.5), (70, 48), (70, 49), (10, 45)]
        filled = dict(type='f', items=[('l', a, b) for a, b in zip(polygon, polygon[1:])])
        marks = _wedges([tilted, filled])
        self.assertEqual([m['mark'] for m in marks], ['diminuendo', 'crescendo'])
        self.assertEqual(marks[1]['x'], 10)
        self.assertEqual(marks[1]['x2'], 70)

    def test_hairpins(self):
        paths = [_path(((104.48, 46), (24.48, 50)), ((24.54, 50), (104.54, 54))),
                 _path(((110, 46), (191, 49))), _path(((110, 54), (191, 51)))]
        marks = _wedges(paths)
        self.assertEqual([m['mark'] for m in marks], ['crescendo', 'diminuendo'])
        self.assertAlmostEqual(marks[0]['x'], 24.51)
        self.assertAlmostEqual(marks[0]['x2'], 104.51)
        self.assertEqual(marks[0]['y'], 50)
        self.assertEqual(_wedges([_path(((10, 20), (70, 28)), ((10, 22), (70, 30)))]), [])


if __name__ == '__main__':
    unittest.main()
