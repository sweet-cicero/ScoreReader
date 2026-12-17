"""Check repeat barlines in Encore scores."""
import unittest
from types import SimpleNamespace

from scorereader import vector, vector_repeats


class RepeatGlyphTest(unittest.TestCase):
    def read(self, stroke, width=0.455):
        chars = [dict(fontname='ABCDEF+Anastasia', text=text, matrix=(1, 0, 0, 1, 0, 0),
                      y0=0, bottom=60, x0=100, x1=100 + advance * 20, size=20)
                 for text, advance in [(stroke, width), ('{', 0.126)]]
        signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
        bars = {0: [s['x'] for s in signs if s['kind'] == 'bar']}
        staves = [dict(index=0, gap=5, middle=50)]
        return vector_repeats.edges(staves, bars, signs)[0]

    def test_backward_repeat(self):
        for text in ('Ó', '”'):
            with self.subTest(text=text):
                self.assertEqual(self.read(text), {(104.31, 'repeat_backward')})

    def test_other_width(self):
        self.assertEqual(self.read('Ó', 0.4), set())


if __name__ == '__main__':
    unittest.main()
