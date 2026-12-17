"""Check the timing of matching diminuendos across a printed system."""
import unittest

from scorereader import dynamics


def _staff(i):
    return dict(lines=[100 * i + y for y in (30, 35, 40, 45, 50)],
                x0=0, x1=180, barlines=[0, 180], gap=5, system=0, number=i)


def _bar(*notes):
    return dict(notes=[dict(x=x, onset=onset, length=length, voice=voice)
                       for x, onset, length, voice in notes])


def _endings(bars, tips):
    staves = [_staff(i) for i in bars]
    marks = [dict(mark='diminuendo', x=20, x2=tip, y=i * 100 + 20, staff=i) for i, tip in enumerate(tips)]
    result = dynamics.attach(staves, bars, marks)
    return [(m['end_bar'], m['end_onset']) for m in result]


class DiminuendoTest(unittest.TestCase):
    def test_last_chord_before_rest(self):
        bars = {i: [_bar((20, 0, 1, 1), (52, 1, 1, 1))] for i in range(2)}
        for part in bars.values():
            part[0]['rests'] = [dict(x=76, onset=2, length=1)]
        self.assertEqual(_endings(bars, [66, 62]), [(0, 1), (0, 1)])

    def test_bass_attack_during_dotted_half(self):
        bars = {i: [_bar((20, 0, 4, 1)), _bar((87, 0, 3, 1))] for i in range(3)}
        bars[2][1] = _bar((87, 0, 1, 1), (112, 1, 2, 1))
        for part in bars.values():
            part[1]['rests'] = [dict(x=139, onset=3, length=1)]
        self.assertEqual(_endings(bars, [116, 118, 116]), [(1, 1)] * 3)

    def test_lower_voice_holds_chord_during_passing_note(self):
        bars = {0: [_bar((20, 0, 2, 1), (20, 0, 2, 2), (60, 2, 1, 1), (60, 2, 2, 2), (78, 3, 1, 1))],
                1: [_bar((20, 0, 2, 1), (20, 0, 2, 2), (60, 2, 2, 1), (60, 2, 2, 2))]}
        self.assertEqual(_endings(bars, [70, 70]), [(0, 2), (0, 2)])

    def test_eighth_pair_after_barline(self):
        bars = {i: [_bar((20, 0, 2, 1), (20, 0, 2, 2)),
                    _bar((62, 0, 1, 1), (62, 0, 1, 2), (90, 1, 0.5, 1), (90, 1, 0.5, 2),
                         (107, 1.5, 0.5, 1), (107, 1.5, 0.5, 2))] for i in range(2)}
        self.assertEqual(_endings(bars, [99, 92]), [(1, 1), (1, 1)])


class CrescendoTest(unittest.TestCase):
    def test_sustained_whole_over_dotted_half_and_quarter(self):
        staff = _staff(0)
        staff['barlines'] = [0, 100, 180]
        bars = {0: [_bar((21, 2, 4, 1), (20, 2, 3, 2), (82, 5, 1, 2)),
                    _bar((113, 0, 4, 1), (120, 0, 2, 2))]}
        bars[0][0]['rests'] = [dict(x=8, onset=0, length=2, voice=1)]
        wedge = dict(mark='crescendo', x=20, x2=91, y=20, staff=0)
        mark, = dynamics.attach([staff], bars, [wedge])
        self.assertEqual((mark['bar'], mark['onset'], mark['end_bar'], mark['end_onset']), (0, 2, 1, 0))
