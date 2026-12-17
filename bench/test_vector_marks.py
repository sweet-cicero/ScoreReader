"""Check musical symbols in digital scores and reject conflicting character codes."""
from types import SimpleNamespace
import unittest

from scorereader.vector_marks import detect


def _glyph(text, width, x=30, font='Maestro'):
    return dict(text=text, fontname=font, x0=x, x1=x + width * 20, size=20, y0=490,
                bottom=110, matrix=(20, 0, 0, 20, 0, 500))


def _read(chars, signs=None):
    return [m['mark'] for m in detect(SimpleNamespace(chars=chars), {'Maestro', 'Petrucci', 'Bravura'}, signs)]


class VectorMarksTest(unittest.TestCase):
    def test_legacy_widths(self):
        for text, width, mark in [('U', .66, 'fermata'), ('u', .66, 'fermata'), ('-', .29, 'tenuto'),
                                  ('>', .39, 'accent'), ('%', .57, 'segno'), ('\uf0de', .48, 'coda'),
                                  ('"', .45, 'caesura'), (',', .21, 'breath-mark')]:
            self.assertEqual(_read([_glyph(text, width)]), [mark])
        for text, width in [('>', .72), ('%', .71), ('%', .29), ('"', .72), (',', .33), ('-', .41)]:
            self.assertEqual(_read([_glyph(text, width)]), [])
        self.assertEqual(_read([_glyph(',', .68, font='Petrucci')]), ['fermata'])
        self.assertEqual(_read([_glyph(',', .21, font='Times-Roman')]), [])

    def test_smufl(self):
        codes = [0xE4A2, 0xE4A5, 0xE4C0, 0xE4D1, 0xE566, 0xE567, 0xE568, 0xE56C, 0xE56D, 0xE048]
        chars = [_glyph(chr(code), .5, x=10 * i, font='Bravura') for i, code in enumerate(codes)]
        self.assertEqual(_read(chars), ['staccato', 'tenuto', 'fermata', 'caesura', 'trill-mark',
                                        'turn', 'inverted-turn', 'inverted-mordent', 'mordent', 'coda'])
        self.assertEqual(_read([_glyph('\ue4b0', .4, font='Bravura')]), ['accent', 'staccato'])

    def test_dots_and_duplicate_glyphs(self):
        heads = [dict(kind='head black', x=28, y=110, wide=7)]
        dot = _glyph('.', .15)
        self.assertEqual(_read([dot, dot], heads), ['staccato'])
        heads.append(dict(kind='head black', x=21, y=100, wide=7))
        self.assertEqual(_read([dot], heads), [])
        self.assertEqual(_read([_glyph('\ue1e7', .15, font='Bravura')], heads), [])

    def test_named_subset(self):
        marks = _read([], [dict(kind='symbol fermata', x=11, y=21, wide=4)])
        self.assertEqual(marks, ['fermata'])


if __name__ == '__main__':
    unittest.main()
