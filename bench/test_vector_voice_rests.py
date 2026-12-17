"""Check the timing of separate voices with printed rests."""
import unittest
from fractions import Fraction

from bench.audit_markings import check_exports, check_split
from scorereader import vector


class VectorVoiceRestTest(unittest.TestCase):
    def test_quarter_rest_under_whole_note(self):
        staves = [dict(x0=30, x1=380, lines=[top + i * 6 for i in range(5)], gap=6)
                  for top in (80, 170)]
        signs = []
        lines = [dict(x=30, top=80, bottom=194)]

        def sign(kind, x, y):
            signs.append(dict(kind=kind, x=x - 3, y=y, wide=6, size=24))

        sign('clef G', 40, 98)
        sign('clef F', 40, 176)
        sign('head whole', 80, 89)
        for y in (110.001, 164, 200.001):
            sign('rest 1', 80, y)
            sign('rest 2', 320, y)
        for x in (130, 180, 230, 280):
            kind = 'head half' if x == 280 else 'head black'
            for y in (98, 188):
                sign(kind, x, y)
                lines.append(dict(x=x - 3, top=y, bottom=y + 21))
            sign(kind, x, 176)
            lines.append(dict(x=x + 3, top=155, bottom=176))
        for x in (280, 320):
            sign('head half', x, 89)
            lines.append(dict(x=x + 3, top=68, bottom=89))

        wedges = [dict(mark='crescendo', x=280, x2=315, y=y) for y in (65, 210)]
        result = vector._read(staves, signs, [], lines, [], [], '', wedges=wedges)
        self.assertEqual([(d['staff'], d['onset'], d['end_onset']) for d in result['dynamics']],
                         [(0, 4, 6), (1, 4, 6)])
        for part in result['parts']:
            self.assertEqual([n['onset'] for n in part[0]['notes'] if n['voice'] == 2], [1, 2, 3, 4])
        self.assertEqual([r['onset'] for r in result['parts'][0][0]['rests']], [0, 6])
        self.assertEqual([r['onset'] for r in result['parts'][1][0]['rests']], [0, 0, 6, 6])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_conflicting_rest_and_adjacent_bars(self):
        offsets = {0: {(60, Fraction(1)): {2}, (110, Fraction(1)): {1, 2}, (160, Fraction(1)): {2}},
                   1: {(60, Fraction(1)): {1, 2}, (160, Fraction(2)): {1, 2}}}
        plan = [[[dict(x=60, voice=2, head={})]], [[dict(x=160, voice=1, head={})]]]
        vector._add_voice_rests(plan, [100], 0, 6, offsets)
        self.assertEqual([len(bar) for bar in plan], [1, 2])
        self.assertEqual([e['x'] for col in plan[1] for e in col], [110, 110, 160])
        self.assertEqual(len(plan[0][0]), 1)

    def test_matching_lower_rests_on_two_staves(self):
        offsets = {i: {(60, Fraction(1)): {2}} for i in (0, 1)}
        plan = [[[dict(x=60, voice=1, head={})]]]
        vector._add_voice_rests(plan, [], 0, 6, offsets)
        self.assertEqual([(e['voice'], e.get('rest', False)) for e in plan[0][0]], [(1, False), (2, True)])


if __name__ == '__main__':
    unittest.main()
