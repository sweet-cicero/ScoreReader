"""Check short systems in adjacent PDF columns."""
import unittest

from bench.audit_markings import check_exports
from scorereader import vector


def _lines(left, right, top):
    return [dict(x0=left, x1=right, y=top + 6 * i, thick=0.4) for i in range(5)]


class VectorStaffTest(unittest.TestCase):
    def test_aligned_columns(self):
        level = _lines(40, 235, 100) + _lines(330, 560, 100)
        staves = vector._staves(level, [])
        self.assertEqual([(s['x0'], s['x1']) for s in staves], [(40, 235), (330, 560)])

    def test_small_breaks_and_double_strokes(self):
        level = _lines(40, 235, 100) + _lines(239, 560, 100.3) + _lines(40, 235, 100.5)
        staves = vector._staves(level, [])
        self.assertEqual([(s['x0'], s['x1']) for s in staves], [(40, 560)])

    def test_tempo_over_bass_in_right_column(self):
        level, signs = [], []
        for left, right, top, clef in [(330, 560, 80, 'G'), (40, 235, 138, 'G'), (330, 560, 156.4, 'F')]:
            level.extend(_lines(left, right, top))
            signs.append(dict(kind='clef ' + clef, x=left + 6, y=top + (6 if clef == 'F' else 18),
                              size=24, wide=12))
            signs.append(dict(kind='head whole', x=left + 70, y=top + 12, size=24, wide=8))
        staves = vector._staves(level, signs)
        bars = [dict(x=330, top=80, bottom=180.4)]
        words = [dict(text='Quickly', x0=336, x1=375, top=132, bottom=144)]
        result = vector._read(staves, signs, level, bars, [], words, '')
        self.assertEqual(result['clefs'], ['G', 'G', 'F'])
        self.assertEqual([s['system'] for s in result['vec_staves']], [0, 1, 0])
        self.assertEqual([(m['mark'], m['staff'], m['onset']) for m in result['markings']],
                         [('quickly', 2, 0)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})


if __name__ == '__main__':
    unittest.main()
