"""Test the end times of printed choral hairpins."""
import unittest

from scorereader import dynamics


def _staff(i, edges):
    return dict(lines=[100 * i + y for y in (30, 35, 40, 45, 50)],
                x0=0, x1=edges[-1], barlines=edges, gap=5, system=0, number=i)


def _bar(*notes):
    return dict(notes=[dict(x=x, onset=onset, length=length, voice=voice)
                       for x, onset, length, voice in notes])


def _wedge(i, x, end, mark='diminuendo'):
    return dict(mark=mark, x=x, x2=end, y=100 * i + 20, staff=i)


class VectorTipsTest(unittest.TestCase):
    def test_double_barline_marks_release(self):
        for edges, onset in [([0, 95, 98], 3), ([0, 98], 1)]:
            with self.subTest(edges=edges):
                bars = {0: [_bar((30, 0, 1, 1), (67, 1, 2, 1))]}
                result, = dynamics.attach([_staff(0, edges)], bars, [_wedge(0, 29, 84)])
                self.assertEqual(result['end_onset'], onset)
                self.assertEqual(bars[0][0]['dynamics'][-1]['onset'], onset)

    def test_downbeat_after_stem_change(self):
        bars = {0: [_bar((20, 0, 2, 2), (45, 2, 2, 2)), _bar((105, 0, 4, 1))]}
        result, = dynamics.attach([_staff(0, [0, 90, 160])], bars, [_wedge(0, 20, 79)])
        self.assertEqual((result['end_bar'], result['end_onset']), (1, 0))

    def test_lower_attack_during_dotted_half(self):
        bars = {0: [_bar((20, 0, 3, 1))], 1: [_bar((20, 0, 2, 1), (56, 2, 1, 1))]}
        staves = [_staff(i, [0, 90]) for i in bars]
        result, = dynamics.attach(staves, bars, [_wedge(0, 18, 51, 'crescendo')])
        self.assertEqual(result['end_onset'], 2)
        staves[1]['system'] = 1
        result, = dynamics.attach(staves, bars, [_wedge(0, 18, 51, 'crescendo')])
        self.assertEqual(result['end_onset'], 3)

    def test_shared_downbeat_after_eighth_pair(self):
        bars = {}
        for i in range(4):
            last = [(50, 1, 1, 1)] if i in (1, 2) else [(50, 1, 0.5, 1), (63, 1.5, 0.5, 1)]
            bars[i] = [_bar((30, 0, 1, 1), *last), _bar((87, 0, 2, 1))]
        staves = [_staff(i, [0, 72, 140]) for i in bars]
        results = dynamics.attach(staves, bars, [_wedge(i, 33, 68) for i in bars])
        self.assertEqual([(r['end_bar'], r['end_onset']) for r in results], [(1, 0)] * 4)

    def test_shared_half_before_downbeat(self):
        bars = {i: [_bar((25, 0, 2, 1), (55, 2, 2, 1)), _bar((88, 0, 2, 1))] for i in range(4)}
        staves = [_staff(i, [0, 73, 140]) for i in bars]
        results = dynamics.attach(staves, bars, [_wedge(i, 24, tip)
                                                for i, tip in enumerate((64, 62, 64, 61))])
        self.assertEqual([(r['end_bar'], r['end_onset']) for r in results], [(0, 2)] * 4)
