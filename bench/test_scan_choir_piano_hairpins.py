"""Check scanned hairpins in choir parts and a piano reduction."""
import unittest
from fractions import Fraction

from bench.audit_markings import _checked_join, check_exports, check_split
from scorereader.dynamics import attach

_HALF = Fraction(1, 2)


def _staves(count):
    return [dict(x0=10, x1=400, rows=[100 + i * 140 + j * 10 for j in range(5)], number=i, system=0)
            for i in range(count)]


def _note(x, onset, length, **flags):
    return dict(x=x, onset=onset, length=length, midi=60, voice=1, step='C', alter=0, octave=4, **flags)


def _bar(*notes):
    return dict(clef='G', key=0, notes=list(notes))


def _opening(levels=3, tip=106):
    bars = {i: [_bar(_note(100, 0, 4)), _bar(_note(270, 0, 4))] for i in range(3)}
    marks = [dict(mark='diminuendo', x=80, x2=tip, y=80 + i * 140) for i in bars]
    marks.extend(dict(mark='p', x=125, y=80 + i * 140) for i in range(levels))
    found = attach(_staves(3), bars, marks)
    return [m for m in found if m['mark'] == 'diminuendo'], list(bars.values())


def _last_chord(count=3, held=True):
    bars = {i: [_bar(_note(220, 0, 4))] for i in range(5)}
    bars[3] = [_bar(_note(220, 0, _HALF), dict(_note(220, 0, _HALF), midi=64, step='E'),
                    _note(250, _HALF, _HALF), _note(280, 1, _HALF), _note(310, 3 * _HALF, _HALF),
                    _note(340, 2, 2))]
    if not held:
        bars[4] = [_bar(_note(220, 0, 2), _note(340, 2, 2))]
    marks = [dict(mark='diminuendo', x=222, x2=400, y=80 + i * 140) for i in range(count)]
    marks.append(dict(mark='diminuendo', x=263, x2=399, y=590, staff=3))
    found = attach(_staves(5), bars, marks)
    return next(m for m in found if m['staff'] == 3), list(bars.values())


def _tied_chords(levels=2, tied=True, different=False, short=False):
    bars = {i: [_bar(_note(80, 0, 4)), _bar(_note(220, 0, 4), _note(350, 4, 1), _note(380, 5, 1))]
            for i in range(5)}
    bars[3][0] = _bar(_note(80, 0, 2), _note(110, 2, _HALF), _note(140, 5 * _HALF, _HALF),
                      _note(170, 3, _HALF), _note(200, 7 * _HALF, _HALF))
    bars[3][1] = _bar(_note(220, 0, 2), _note(290, 2, 2, tie_start=True),
                      _note(350, 4, 1, tie_stop=True), _note(380, 5, 1))
    bars[4][1] = _bar(_note(220, 0, 4, tie_start=tied), _note(351, 4, 1, tie_stop=tied), _note(380, 5, 1))
    if short:
        bars[4].pop()
    marks = [dict(mark='p', x=344, y=80 + i * 140) for i in range(levels)]
    if different:
        marks[1]['mark'] = 'pp'
    marks.append(dict(mark='diminuendo', x=140, x2=316, y=590, staff=3))
    found = attach(_staves(5), bars, marks)
    return next(m for m in found if m['staff'] == 3), list(bars.values())


class ChoirHairpinTest(unittest.TestCase):
    def test_opening_tips_do_not_repeat_the_preceding_wedges(self):
        tips, parts = _opening()
        self.assertEqual(len(tips), 3)
        for tip in tips:
            self.assertTrue(tip.get('continuation'))
            self.assertNotIn('onset', tip)
            self.assertEqual((tip['end_bar'], tip['end_onset']), (0, 0))
        preceding = {i: [_bar(_note(130, 0, 2), _note(300, 2, 2))] for i in range(3)}
        attach(_staves(3), preceding, [dict(mark='diminuendo', x=310, x2=400, y=80 + i * 140) for i in preceding])
        joined, names = _checked_join([dict(parts=list(preceding.values())), dict(parts=parts)])
        for part in joined:
            marks = [(j, m['mark'], m['onset']) for j, bar in enumerate(part) for m in bar.get('dynamics', ())]
            self.assertEqual(marks, [(0, 'diminuendo', 2), (0, 'diminuendo-stop', 4), (1, 'p', 0)])
        self.assertEqual(check_exports(joined, names), {})
        self.assertEqual(check_split(joined, names), {})

    def test_a_single_level_or_a_later_tip_keeps_the_local_wedge(self):
        for tips, _ in (_opening(levels=1), _opening(tip=180)):
            self.assertEqual(len(tips), 3)
            for tip in tips:
                self.assertGreater((tip['end_bar'], tip['end_onset']), (tip['bar'], tip['onset']))

    def test_vector_wedges_keep_both_local_directions(self):
        staves = _staves(2)
        for staff in staves:
            staff['lines'] = staff.pop('rows')
        bars = {i: [_bar(_note(100, 0, 4))] for i in range(2)}
        marks = [dict(mark='diminuendo', x=80, x2=106, y=80 + i * 140) for i in bars]
        marks.extend(dict(mark='p', x=125, y=80 + i * 140) for i in bars)
        found = attach(staves, bars, marks)
        self.assertEqual(len(found), 4)
        self.assertTrue(all('onset' in mark for mark in found))

    def test_piano_wedge_after_a_box_starts_with_the_choir(self):
        wedge, parts = _last_chord()
        self.assertEqual((wedge['onset'], wedge['end_onset']), (0, 4))
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(check_split(parts, {}), {})

    def test_a_moving_bass_or_fewer_votes_keeps_the_local_entry(self):
        for wedge, _ in (_last_chord(count=2), _last_chord(held=False)):
            self.assertEqual(wedge['onset'], _HALF)

    def test_shared_choir_level_over_the_tied_piano_chord(self):
        wedge, parts = _tied_chords()
        self.assertEqual((wedge['bar'], wedge['onset'], wedge['end_bar'], wedge['end_onset']), (0, 2.5, 1, 4))
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(check_split(parts, {}), {})

    def test_the_tied_chord_needs_a_shared_level_and_the_lower_tie(self):
        for wedge, _ in (_tied_chords(levels=1), _tied_chords(tied=False),
                         _tied_chords(different=True), _tied_chords(short=True)):
            self.assertEqual(wedge['end_onset'], 2)
