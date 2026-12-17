"""Check scanned diminuendos above several staves."""

import unittest
from fractions import Fraction

from scorereader.dynamics import attach


def _note(x, beat, length, **flags):
    return dict(x=x, voice=1, onset=Fraction(beat), length=Fraction(length), **flags)


def _fall(parts, x, tip, *, systems=None, levels=()):
    staves = [dict(x0=10, x1=400, rows=[100 + i * 120 + n * 10 for n in range(5)],
                   system=0 if systems is None else systems[i], number=i, barlines=[10, 232, 400])
              for i in range(len(parts))]
    bars = {i: [dict(notes=notes), dict(notes=[_note(265, 0, 4)])] for i, notes in enumerate(parts)}
    marks = [dict(mark='diminuendo', x=x, x2=tip, y=80)]
    marks.extend(dict(mark=m, x=left, y=80) for left, m in levels)
    mark, = (d for d in attach(staves, bars, marks) if d['mark'] == 'diminuendo')
    start, = (m for m in bars[0][0]['dynamics'] if m['mark'] == 'diminuendo')
    stop, = (m for m in bars[0][mark['end_bar']]['dynamics'] if m['mark'] == 'diminuendo-stop')
    assert (start['onset'], stop['onset']) == (mark['onset'], mark['end_onset'])
    return mark['onset'], mark['end_bar'], mark['end_onset']


def _eighths(slur=True, paired=True):
    notes = [_note(60 + n * 25, n / 2, 0.5, slur_start=slur and n == 4) for n in range(6)]
    if not paired:
        notes[:2] = [_note(60, 0, 1)]
    return notes + [_note(210, 3, 1, slur_stop=slur)]


class ScanBeamedHairpinsTest(unittest.TestCase):
    def test_tip_before_the_last_slurred_quarter(self):
        parts = [_eighths(False), _eighths(paired=False), _eighths()]
        for tip in (192, 193, 194):
            self.assertEqual(_fall(parts, 85, tip), (0.5, 0, 3))
        self.assertEqual(_fall(parts[:2], 85, 193), (0.5, 0, 2.5))
        self.assertEqual(_fall(parts, 85, 193, systems=[0, 1, 1]), (0.5, 0, 2.5))
        self.assertEqual(_fall(parts, 85, 185), (0.5, 0, 2.5))

    def test_tip_after_a_shared_slur_over_three_quarters(self):
        quarters = [_note(60, 0, 1, slur_start=True), _note(100, 1, 1), _note(140, 2, 1, slur_stop=True)]
        parts = [quarters + [_note(180, 3, 0.5), _note(205, 3.5, 0.5)], quarters + [_note(180, 3, 1)]]
        self.assertEqual(_fall(parts, 60, 162), (0, 0, 2))
        self.assertEqual(_fall(parts, 60, 178), (0, 0, 3))

    def test_shared_attack_after_a_pair_of_eighths(self):
        parts = [_eighths(), _eighths(paired=False), _eighths(paired=False)]
        for x in (95, 96, 97):
            self.assertEqual(_fall(parts, x, 201), (1, 0, 3))
        self.assertEqual(_fall(parts, 85, 201), (0.5, 0, 3))
        self.assertEqual(_fall([_eighths()] * 3, 96, 201), (0.5, 0, 3))

    def test_two_lower_parts_mark_the_end_inside_a_held_note(self):
        upper = [_note(80, 0, 2), _note(140, 2, 2)]
        lower = [_note(80, 0, 3), _note(177, 3, 1)]
        moving = [_note(80, 0, 2), _note(140, 2, 1), _note(177, 3, 1)]
        for parts, ending in [([upper, lower, lower], (0, 3)), ([upper, lower], (1, 0)),
                              ([upper, moving, moving], (1, 0))]:
            with self.subTest(staves=len(parts)):
                self.assertEqual(_fall(parts, 103, 177, levels=[(73, 'pp'), (233, 'ppp')])[1:], ending)
