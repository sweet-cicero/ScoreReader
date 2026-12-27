"""Check the timing of dynamics after rests on a pair of printed staves."""
import unittest
from fractions import Fraction

from bench.audit_markings import check_exports
from bench.test_abc_roundtrip import _note
from scorereader.dynamics import attach
from scorereader.vector import _held_rests, _melody_rests, _shared_rests


class VectorRestTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(index=i, system=i // 2, number=i % 2, x0=20, x1=320, gap=10,
                            lines=[100 + i * 120 + 10 * j for j in range(5)]) for i in range(4)]

    def test_chant_entry_after_a_quarter_rest(self):
        from scorereader.music import held

        notes = [_note(0, 1, 1, 'G', 4, x=70), _note(1, 2, 1, 'A', 4, x=140)]
        rests = _melody_rests(notes, [20, 320], {}, {40: Fraction(1)}, 10)
        self.assertEqual([(r['onset'], r['length']) for r in rests], [(0, 1)])
        drone, = held([notes], [[dict(x=70)]], lambda _: _note(0, 1, 1, 'C', 4, x=70), 10, {})
        self.assertEqual([(n['onset'], n['length']) for n in drone], [(1, 3)])
        bars = [dict(notes=notes, rests=rests, key=0, clef='G')]
        level, = attach(self.staves[:1], {0: bars}, [dict(mark='p', x=140, y=80)])
        self.assertEqual(level['onset'], 2)
        self.assertEqual(check_exports([bars, [dict(notes=drone, key=0, clef='G')]], {1: 'Ison'}), {})

    def test_final_half_rest_before_a_continuation(self):
        from scorereader import markings

        notes = [_note(0, 2, 1, 'G', 4, x=70)]
        rests = _melody_rests(notes, [20, 230], {}, {150: 2, 285: 2}, 10)
        self.assertEqual(rests, [dict(x=150, onset=2, length=2, voice=1)])
        bar = dict(notes=notes, rests=rests, key=0, clef='G')
        cue = dict(mark='proceed', staff=0, x=150, y=80, target_x=self.staves[0]['x1'],
                   text='Proceed immediately with Evlogitaria')
        result, = markings.attach(self.staves[:1], {0: [bar]}, [cue])
        self.assertEqual((result['bar'], result['onset']), (0, 4))
        self.assertEqual(check_exports([[bar]], {}), {})
        self.assertEqual(_melody_rests(notes, [20, 230], {}, {81: 2}, 10), [])

    def test_shared_rest_with_two_slightly_offset_prints(self):
        notes = [_note(0, 1, voice, 'G', 4, x=95) for voice in (1, 2)]
        rests = _held_rests(notes, [], {50: 1, 51.2: 1}, 10)
        self.assertEqual(len(rests), 1)
        self.assertEqual([n['onset'] for n in notes], [1, 1])

    def test_chant_rest_among_shared_heads(self):
        head = dict(stems=[dict(direction='up'), dict(direction='down')])
        for index in (0, 1):
            notes = [_note(i, 1, 1, 'G', 4, x=100 + i * 90, head=head if i == index else {}) for i in (0, 1)]
            notes.append(dict(notes[index], voice=2))
            rests = _melody_rests(notes, [20, 320], {}, {145: 1}, 10)
            self.assertEqual(rests, [dict(x=145, voice=1, onset=1, length=1)])
            self.assertEqual([n['onset'] for n in notes[:2]], [0, 2])

    def test_shared_rest_before_a_unison_entry(self):
        head = dict(stems=[dict(direction='up'), dict(direction='down')])
        notes = [_note(i, 1, v, 'G', 4, x=100 + i * 30, head=head if i == 0 else {})
                 for i in range(2) for v in (1, 2)]
        rests = _melody_rests(notes, [20, 45, 320], {}, {30: 1, 60: 1, 115: 1}, 10)
        self.assertEqual(rests, [dict(x=60, voice=1, length=1, onset=0)])
        self.assertEqual([n['onset'] for n in notes], [1, 1, 2, 2])

    def test_shared_rest_before_an_opening_solo(self):
        for pitch in ('C', 'G'):
            with self.subTest(pitch=pitch):
                notes = [_note(0, 1, 1, 'G', 4, x=80), _note(1, 1, 1, 'G', 4, x=120),
                         _note(1, 1, 2, pitch, 4, x=120)]
                rests = _melody_rests(notes, [20, 320], {}, {50: 1}, 10)
                self.assertEqual(rests, [dict(x=50, voice=1, length=1, onset=0)])
                self.assertEqual([n['onset'] for n in notes], [1, 2, 2])
                self.assertEqual(check_exports([[dict(notes=notes, rests=rests, key=0, clef='G')]], {}), {})

    def test_separate_entries_do_not_confirm_a_shared_rest(self):
        notes = [_note(0, 2, 1, 'G', 4, x=80), _note(1, 1, 2, 'E', 4, x=120)]
        self.assertEqual(_melody_rests(notes, [20, 320], {}, {50: 1}, 10), [])
        self.assertEqual([n['onset'] for n in notes], [0, 1])

    def test_separate_heads_at_a_unison_entry(self):
        notes = [_note(0, 1, v, 'G', 4, x=100, head=dict(stems=[dict(direction=d)]))
                 for v, d in [(1, 'up'), (2, 'down')]]
        self.assertEqual(_melody_rests(notes, [20, 320], {}, {50: 1}, 10), [])

    def test_ambiguous_rest_before_two_voices(self):
        notes = [_note(0, 1, v, 'G', 4, x=100) for v in (1, 2)]
        self.assertEqual(_melody_rests(notes, [20, 320], {}, {50: 1}, 10), [])
        self.assertEqual(_melody_rests(notes[:1], [20, 65, 320], {}, {50: 1, 95: 1}, 10), [])

    def test_quarter_rest_between_chant_phrases(self):
        from scorereader.markings import attach as attach_marks

        notes = [_note(i, 1, 1, 'G', 4, x=x) for i, x in enumerate((60, 100, 180, 220))]
        rests = _melody_rests(notes, [20, 320], {}, {140: Fraction(1)}, 10)
        self.assertEqual([(r['onset'], r['length']) for r in rests], [(2, 1)])
        bars = [dict(notes=notes, rests=rests, key=0, clef='G')]
        marks = [dict(mark='slow', x=180, y=80), dict(mark='breath-mark', x=235, y=80)]
        events = attach_marks(self.staves[:1], {0: bars}, marks)
        self.assertEqual([(m['mark'], m['onset']) for m in events], [('slow', 3), ('breath-mark', 4)])
        self.assertEqual(check_exports([bars], {}), {})

    def test_short_rests_between_notes_and_after_the_last_note(self):
        notes = [_note(i, 1, 1, 'G', 4, x=x) for i, x in enumerate((60, 160))]
        rests = _melody_rests(notes, [20, 240], {}, {110: Fraction(1, 2), 210: 1, 270: 1}, 10)
        self.assertEqual([(r['onset'], r['length']) for r in rests], [(1, Fraction(1, 2)), (Fraction(5, 2), 1)])
        self.assertEqual(notes[1]['onset'], Fraction(3, 2))

    def test_shared_rest_columns(self):
        rests = _shared_rests(self.staves, {
            0: {50: 1, 100: 1, 150: 1, 200: 1, 250: 1},
            1: {51: 1, 100: 2, 160: 1, 250: 1},
            2: {200: 1},
        })
        self.assertEqual(rests, {0: {50: 1, 250: 1}, 1: {51: 1, 250: 1}})

    def test_dynamics_after_leading_and_internal_rests(self):
        groups = {}
        shared = _shared_rests(self.staves, {i: {50: Fraction(1), 150: Fraction(1)} for i in (0, 1)})
        for i in (0, 1):
            notes = [_note(on, 1, v, 'G' if v == 1 else 'C', 4, x=x)
                     for on, x in enumerate([100, 200]) for v in (1, 2)]
            pauses = _held_rests(notes, [20, 320], shared[i], 10)
            self.assertEqual([n['onset'] for n in notes], [1, 1, 3, 3])
            self.assertEqual([r['onset'] for r in pauses], [0, 2])
            groups[i] = [dict(notes=notes, rests=pauses, key=0, clef='G')]
        levels = attach(self.staves[:2], groups, [dict(mark='mp', x=100, y=80), dict(mark='mf', x=200, y=80)])
        self.assertEqual([(m['mark'], m['onset']) for m in levels], [('mp', 1), ('mf', 3)])
        self.assertEqual(check_exports([groups[0], groups[1]], {}), {})

    def test_sustained_voice_and_adjacent_bars(self):
        notes = [_note(0, 2, 1, 'G', 4, x=80), _note(0, 1, 2, 'C', 4, x=80),
                 _note(1, 1, 2, 'D', 4, x=180)]
        pauses = _held_rests(notes, [50, 200], {30: 1, 80: 1, 130: 1, 230: 1}, 10)
        self.assertEqual(pauses, [])
        self.assertEqual(notes[-1]['onset'], 1)


if __name__ == '__main__':
    unittest.main()
