"""Check the measures of a single silent staff."""
import unittest

from bench.audit_markings import check_exports
from scorereader import vector


class TacetTest(unittest.TestCase):
    def read(self, rests, notes=(), bars=()):
        lines = [dict(x0=40, x1=350, y=100 + 5 * i, thick=0.4) for i in range(5)]
        signs = [dict(kind='clef G', x=55, y=115, wide=8, size=20),
                 dict(kind='flat', x=68, y=110, wide=4, size=20)]
        signs.extend(dict(kind='rest 4', x=x, y=105, wide=6, size=20) for x in rests)
        signs.extend(dict(kind='head whole', x=x, y=110, wide=9, size=20) for x in notes)
        strokes = [dict(x=x, top=100, bottom=120) for x in bars]
        result = vector._read(vector._staves(lines, signs), signs, lines, strokes, [], [], '')
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        return result['parts'][0]

    def test_whole_rests_without_barlines(self):
        bars = self.read([90, 190, 190, 290])
        self.assertEqual([b['key'] for b in bars], [-1, -1, -1])
        self.assertEqual([[r['x'] for r in b['rests']] for b in bars], [[93], [193], [293]])

    def test_silent_measure_between_notes(self):
        bars = self.read([190], [90, 290], [140, 240])
        self.assertEqual([len(b['notes']) for b in bars], [1, 0, 1])
        self.assertEqual([r['length'] for r in bars[1]['rests']], [4])


if __name__ == '__main__':
    unittest.main()
