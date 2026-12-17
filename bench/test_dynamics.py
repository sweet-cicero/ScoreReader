"""Check staff selection and exact timing for printed dynamics."""
import json
import unittest
from fractions import Fraction

from scorereader.dynamics import attach


class DynamicsTest(unittest.TestCase):
    def setUp(self):
        self.staves = [
            dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140]),
            dict(x0=10, x1=400, lines=[240, 250, 260, 270, 280]),
        ]
        self.bars = {i: [
            {'notes': [dict(x=x, onset=on, voice=v, length=1) for x, on, v in (
                (80, 0, 1), (80, 0, 2), (130, Fraction(2, 3), 2), (180, 1, 1))]},
            {'notes': [dict(x=260, onset=0, voice=2, length=1)],
             'rests': [dict(x=320, onset=1, voice=2, length=1)]},
        ] for i in range(2)}

    def test_staff_and_duplicates(self):
        marks = [dict(x=80, y=160, mark='p'), dict(x=81, y=160, mark='p'),
                 dict(x=130, y=222, mark='mf'), dict(x=320, y=305, mark='dim.')]
        result = attach(self.staves, self.bars, marks)
        self.assertEqual([(m['staff'], m['bar'], m['placement']) for m in result],
                         [(0, 0, 'below'), (1, 0, 'above'), (1, 1, 'below')])
        self.assertEqual(self.bars[1][0]['dynamics'][0]['onset'], Fraction(2, 3))
        self.assertEqual(self.bars[1][1]['dynamics'][0]['onset'], 1)
        json.dumps(result)

    def test_cross_bar_hairpins(self):
        marks = [dict(x=80, x2=260, y=80, mark='crescendo'),
                 dict(x=130, x2=320, y=160, mark='diminuendo')]
        result = attach(self.staves, self.bars, marks)
        self.assertEqual([(m['voice'], m['end_bar']) for m in result], [(2, 1), (2, 1)])
        self.assertEqual([d['number'] for d in self.bars[0][0]['dynamics']], [1, 2])
        self.assertEqual([d['mark'] for d in self.bars[0][1]['dynamics']], ['crescendo-stop', 'diminuendo-stop'])

    def test_invalid_marks(self):
        self.assertEqual(attach(self.staves, self.bars, [
            dict(x=500, y=155, mark='pp'), dict(x=180, y=900, mark='f'),
            dict(x=180, y=155, mark='other'), dict(x=100, y=150, mark='crescendo', x2=90),
        ]), [])
        self.assertEqual(attach(self.staves, {}, [dict(x=100, y=150, mark='p')]), [])


if __name__ == '__main__':
    unittest.main()
