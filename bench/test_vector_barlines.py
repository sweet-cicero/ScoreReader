"""Check short barlines in a vocal score."""
import unittest

from bench.audit_markings import check_exports
from scorereader import vector


class ShortBarlineTest(unittest.TestCase):
    def read(self, strokes, joined=True, stems=False, outer=()):
        lines, signs = [], []
        if joined:
            strokes.append(dict(x=40, top=100, bottom=204))
        for top in (100, 180):
            lines.extend(dict(x0=40, x1=300, y=top + 6 * n, thick=0.4) for n in range(5))
            signs.append(dict(kind='clef G', x=46, y=top + 18, size=24, wide=12))
            signs.extend(dict(kind='head whole', x=x, y=top + 12, size=24, wide=8) for x in (80, 180))
            signs.append(dict(kind='dynamic p', x=180, y=top - 12, size=24, wide=8))
            if top in outer:
                signs.append(dict(kind='head black', x=139, y=top + 24, size=24, wide=8))
            if stems:
                signs.append(dict(kind='head black', x=140, y=top + 12, size=24, wide=8))
        staves = vector._staves(lines, signs)
        result = vector._read(staves, signs, lines, vector._uprights(strokes), [], [], '')
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        return [(m['staff'], m['bar'], m['onset']) for m in result['dynamics']]

    def test_short_barlines_and_ticks(self):
        for start, end in [(0, 12.25), (-3, 3)]:
            with self.subTest(start=start, end=end):
                strokes = [dict(x=148, top=y + start, bottom=y + end) for y in (100, 180)]
                self.assertEqual(self.read(strokes), [(0, 1, 0), (1, 1, 0)])

    def test_short_barlines_with_offset_endpoints(self):
        for start, end in [(0.82, 12.28), (-0.25, 11.24)]:
            with self.subTest(start=start, end=end):
                strokes = [dict(x=148, top=y + start, bottom=y + end) for y in (100, 180)]
                self.assertEqual(self.read(strokes), [(0, 1, 0), (1, 1, 0)])
                self.assertEqual(self.read(strokes[:1]), [(0, 0, 4), (1, 0, 4)])

    def test_long_ticks_on_both_sides_of_the_top_line(self):
        for start, end, bar in [(-3.2, 4.1, 1), (-4, 3.25, 1), (-2.7, 3.73, 1),
                                (-1.5, 4.5, 0), (-4.5, 4.5, 0)]:
            with self.subTest(start=start, end=end):
                strokes = [dict(x=148, top=y + start, bottom=y + end) for y in (100, 180)]
                self.assertEqual([m[1] for m in self.read(strokes)], [bar, bar])

    def test_unmatched_strokes(self):
        upper = dict(x=148, top=100, bottom=112)
        lower = dict(x=148, top=180, bottom=192)
        for strokes, joined in [([upper], True), ([upper, lower], False),
                                ([upper, dict(lower, x=160)], True),
                                ([upper, dict(lower, top=177, bottom=183)], True)]:
            with self.subTest(strokes=strokes, joined=joined):
                self.assertEqual(self.read(strokes, joined), [(0, 0, 4), (1, 0, 4)])

    def test_barline_next_to_a_note_on_the_bottom_line(self):
        def strokes():
            return [dict(x=148, top=y, bottom=y + 24) for y in (100, 180)]

        self.assertEqual(self.read(strokes(), outer=(100,)), [(0, 1, 0), (1, 1, 0)])
        # A separate staff cannot confirm the barline.
        self.assertEqual([m[1] for m in self.read(strokes(), joined=False, outer=(100,))], [0, 1])
        # Two heads can have stems that reach the top line at the same position.
        self.assertEqual(self.read(strokes(), outer=(100, 180)), [(0, 0, 5), (1, 0, 5)])

    def test_aligned_stems(self):
        strokes = [dict(x=148, top=y, bottom=y + 12) for y in (100, 180)]
        self.assertEqual(self.read(strokes, stems=True), [(0, 0, 5), (1, 0, 5)])


if __name__ == '__main__':
    unittest.main()
