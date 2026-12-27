"""Check staff selection and exact timing for printed dynamics."""
import json
import unittest
from fractions import Fraction

from scorereader.dynamics import _staff, attach, link_repeats


class DynamicsTest(unittest.TestCase):
    def test_level_beside_an_indented_system(self):
        staves = [dict(x0=x, x1=400, lines=[y + 5 * j for j in range(5)], system=i, number=n)
                  for x, y, i, n in [(50, 100, 0, 1), (80, 160, 1, 0)]]
        level = dict(x=54, y=168, mark='f')
        self.assertEqual(_staff(staves, level), (1, 'above', 5))
        self.assertEqual(_staff(staves, dict(level, y=152)), (0, 'below', 5))
        staves[1]['number'] = 1
        self.assertEqual(_staff(staves, level), (0, 'below', 5))

    def test_short_wedge_below_a_bass_and_above_a_held_chord(self):
        staves = [dict(x0=40, x1=400, lines=[y + 5 * j for j in range(5)], system=i, number=n)
                  for y, i, n in [(50, 0, 0), (105, 0, 1), (160, 1, 0)]]
        chord = [dict(x=110, voice=v, length=2, onset=0) for v in (1, 2)]
        marks = [dict(x=90, x2=120, y=140, mark='crescendo'), dict(x=98, y=78, mark='mf')]
        for duration, target in [(1, (1, 'below', 1)), (1.5, (2, 'above', 2))]:
            bass = [dict(x=104, voice=1, length=duration, onset=0),
                    dict(x=146, voice=1, length=2 - duration, onset=duration)]
            bars = {i: [dict(notes=notes)] for i, notes in enumerate([chord, bass, chord])}
            result = next(t for t in attach(staves, bars, marks) if t['mark'] == 'crescendo')
            self.assertEqual((result['staff'], result['placement'], result['end_onset']), target)

    def test_vector_downward_stems_and_silent_upper_voice(self):
        for rest, voice in (((), 1), ((80.1,), 2), ((120,), 2)):
            staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140], gap=10, rest_x=rest)
            notes = [dict(x=x, onset=t, voice=2, length=1) for t, x in enumerate((80, 125, 170))]
            bar = dict(notes=notes)
            result, = attach([staff], {0: [bar]}, [dict(x=70, y=80, mark='f')])
            self.assertEqual((result['voice'], bar['dynamics'][0]['voice']), (voice, voice))

    def test_vector_chord_with_one_downward_stem(self):
        staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140], gap=10)
        notes = [dict(x=80, onset=0, voice=2, length=2, midi=pitch) for pitch in (72, 76)]
        result, = attach([staff], {0: [dict(notes=notes)]}, [dict(x=70, y=80, mark='f')])
        self.assertEqual(result['voice'], 1)

    def test_vector_shared_hairpin_keeps_one_voice_at_both_ends(self):
        staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140], gap=10)
        notes = [dict(x=80, onset=0, voice=1, length=4), dict(x=80, onset=0, voice=2, length=3),
                 dict(x=180, onset=3, voice=2, length=1)]
        bar = dict(notes=notes)
        mark = dict(x=80, x2=180, y=80, mark='diminuendo')
        result, = attach([staff], {0: [bar]}, [mark])
        self.assertEqual((result['voice'], result['end_onset']), (1, 3))
        self.assertEqual([m['voice'] for m in bar['dynamics']], [1, 1])

    def test_vector_lower_entry_during_a_held_note(self):
        staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140], gap=10)
        notes = [dict(x=80, onset=0, voice=1, length=4), dict(x=80, onset=0, voice=2, length=2),
                 dict(x=180, onset=2, voice=2, length=2)]
        result, = attach([staff], {0: [dict(notes=notes)]}, [dict(x=180, y=80, mark='pp')])
        self.assertEqual((result['voice'], result['onset']), (2, 2))

    def test_diminuendo_before_a_tied_note_on_the_next_system(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=i, number=0)
                  for i, y in enumerate((100, 240))]
        marks = [dict(mark='diminuendo', x=55, x2=110, y=220), dict(mark='p', x=120, y=220)]
        for pitch, expected in [(65, (0, 8, 9)), (67, (1, 0, 4))]:
            bars = {0: [dict(notes=[dict(x=370, onset=8, length=1, midi=65, tie_start=True)])],
                    1: [dict(notes=[dict(x=120, onset=0, length=4, midi=pitch, tie_stop=True)])]}
            result = attach(staves, bars, marks)
            fall = next(m for m in result if m['mark'] == 'diminuendo')
            self.assertEqual((fall['staff'], fall['onset'], fall['end_onset']), expected)
            self.assertEqual((fall['x'], fall['y']), (55, 220))
            self.assertIn('p', [d['mark'] for d in bars[1][0]['dynamics']])

    def test_wedge_starts_late_in_a_held_whole_note(self):
        staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140], barlines=[10, 210, 400])
        for rest, expected in [(False, (0, 3, 1, 0)), (True, (1, 0, 1, 2))]:
            first = dict(x=50, onset=0, length=4, voice=1)
            second = [dict(x=240, onset=0, length=2, voice=v) for v in (1, 2)]
            bars = [dict(notes=[] if rest else [first], rests=[first] if rest else []), dict(notes=second)]
            fall, = attach([staff], {0: bars}, [dict(mark='diminuendo', x=172, x2=245, y=80)])
            self.assertEqual((fall['bar'], fall['onset'], fall['end_bar'], fall['end_onset']), expected)
            self.assertEqual(fall['voice'], 1)

    def test_parallel_crescendos_between_quarter_notes(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 240))]
        bars = {i: [dict(notes=[dict(x=80 + 50 * t, onset=t, length=1) for t in range(5)])] for i in range(2)}
        marks = [dict(x=107, x2=207, y=80, mark='crescendo'), dict(x=103, x2=203, y=300, mark='crescendo')]
        result = attach(staves, bars, marks)
        self.assertEqual([(m['onset'], m['end_onset']) for m in result], [(1, 2), (1, 2)])

    def test_choir_diminuendo_during_a_dotted_half(self):
        staves = [dict(x0=10, x1=400, rows=[100 + 120 * i + 10 * n for n in range(5)], system=0, number=i,
                       barlines=[10, 165, 400]) for i in range(3)]
        bars = {i: [dict(notes=[dict(x=80, onset=0, length=3), dict(x=140, onset=3, length=1)]),
                    dict(notes=[dict(x=195, onset=0, length=2)])] for i in range(3)}
        marks = [dict(x=x, x2=151, y=80 + i * 120, mark='diminuendo') for i, x in enumerate((100, 107, 116))]
        result = attach(staves, bars, marks)
        self.assertEqual([(m['onset'], m['end_bar'], m['end_onset']) for m in result], [(2, 0, 3)] * 3)

    def test_level_after_a_parallel_diminuendo_during_a_held_note(self):
        # The choir holds a dotted half. Two other staves print the same triplet.
        staves = [dict(x0=10, x1=420, rows=[100 + i * 120 + n * 10 for n in range(5)],
                       system=0, number=i, barlines=[10, 330, 420]) for i in range(7)]
        for x, moving, beat in [(278, 2, Fraction(8, 3)), (278, 1, 2), (260, 2, 2)]:
            bars = {i: [dict(notes=[dict(x=180, onset=0, length=3)],
                             rests=[dict(x=302, onset=3, length=1)])] for i in range(6)}
            for i in (0, 5, 6):
                bars[i] = [dict(notes=[dict(x=180, onset=0, length=2), dict(x=255, onset=2, length=2)])]
            for i in (0, 5)[:moving]:
                bars[i][0] = dict(notes=[dict(x=180, onset=0, length=2),
                                         dict(x=255, onset=2, length=Fraction(2, 3)),
                                         dict(x=285, onset=Fraction(8, 3), length=Fraction(2, 3)),
                                         dict(x=314, onset=Fraction(10, 3), length=Fraction(2, 3))])
            marks = [m for i in range(1, 5) for m in (
                dict(mark='diminuendo', x=154, x2=249, y=80 + 120 * i),
                dict(mark='p', x=x, y=80 + 120 * i))]
            result = attach(staves, bars, marks)
            self.assertEqual([m['end_onset'] for m in result if m['mark'] == 'diminuendo'], [2] * 4)
            self.assertEqual([m['onset'] for m in result if m['mark'] == 'p'], [float(beat)] * 4)

    def test_short_diminuendo_at_a_shared_entrance(self):
        staves = [dict(x0=10, x1=400, rows=[100 + i * 120 + 10 * n for n in range(5)], system=0, number=i)
                  for i in range(4)]
        marks = [dict(mark='diminuendo', x=65, x2=94, y=80), dict(mark='p', x=115, y=80)]
        for count, expected in [(2, 4), (3, 1)]:
            bars = {0: [dict(notes=[dict(x=90, onset=0, length=4)])]}
            for i in range(1, count + 1):
                bars[i] = [dict(notes=[dict(x=90, onset=0, length=1), dict(x=120, onset=1, length=3)])]
            result = attach(staves, bars, marks)
            fall = next(m for m in result if m['mark'] == 'diminuendo')
            self.assertEqual((fall['onset'], fall['end_onset']), (0, expected))

    def test_level_between_quarters_after_a_crescendo(self):
        staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140], system=0)
        for x, expected in [(207, 2), (220, 3)]:
            bars = [dict(notes=[dict(x=80 + 50 * t, onset=t, length=1) for t in range(6)])]
            marks = [dict(x=80, x2=170, y=80, mark='crescendo'), dict(x=x, y=80, mark='mf'),
                     dict(x=280, x2=330, y=80, mark='diminuendo')]
            rise, level, fall = attach([staff], {0: bars}, marks)
            self.assertEqual((rise['end_onset'], level['onset'], fall['onset']), (expected, expected, 4))

    def test_crescendo_reaches_a_level_before_a_rest(self):
        staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140], barlines=[10, 190, 400])
        marks = [dict(mark='crescendo', x=90, x2=146, y=160), dict(mark='mf', x=165, y=160)]
        for rest in (True, False):
            bars = [dict(notes=[dict(x=90, onset=0, length=4)]),
                    dict(notes=[dict(x=208, onset=0, length=1, rest=rest)])]
            rise, level = attach([staff], {0: bars}, marks)
            self.assertEqual((level['bar'], level['onset']), (0, 4) if rest else (1, 0))
            if rest:
                self.assertEqual((rise['end_bar'], rise['end_onset']), (0, 4))

    def test_wedge_during_a_full_measure_of_rest(self):
        for system, length, x, expected in [(0, 4, 137, 2), (1, 4, 137, 0), (0, 3, 137, 0), (0, 4, 118, 0)]:
            staves = [dict(x0=10, x1=400, rows=list(range(y, y + 50, 10)), barlines=[10, 190, 400],
                           system=s, number=i) for i, (y, s) in enumerate([(60, system), (170, 0)])]
            rest = dict(x=215, onset=0, length=2, rest=True)
            bars = {0: [dict(notes=[dict(x=50, onset=0, length=2), dict(x=137, onset=2, length=length - 2)]),
                        dict(notes=[rest])],
                    1: [dict(notes=[dict(x=100, onset=0, length=4, rest=True)]), dict(notes=[rest])]}
            mark, = attach(staves, bars, [dict(mark='diminuendo', x=x, x2=186, y=245)])
            self.assertEqual((mark['staff'], mark['onset'], mark['end_bar']), (1, expected, 1))
            self.assertEqual(bars[1][0]['dynamics'][0]['onset'], expected)

    def test_piano_at_a_whole_note_release(self):
        staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140], barlines=[10, 130, 260, 400])
        marks = [dict(mark='diminuendo', x=90, x2=225, y=80), dict(mark='p', x=245, y=80)]
        for duration in (2, 4):
            bars = [dict(notes=[dict(x=x, onset=0, length=d)]) for x, d in [(90, 2), (155, duration), (294, 2)]]
            fall, level = attach([staff], {0: bars}, marks)
            if duration == 4:
                self.assertEqual((fall['end_bar'], fall['end_onset']), (1, 4))
                self.assertEqual((level['bar'], level['onset']), (1, 4))
            else:
                self.assertEqual((level['bar'], level['onset']), (2, 0))

    def test_level_between_a_crescendo_and_a_held_diminuendo(self):
        self.staves[0].update(system=0, barlines=[155])
        for x, expected in [(248, 0), (263, 1)]:
            bars = [dict(notes=[dict(x=80, onset=0, length=2)]),
                    dict(notes=[dict(x=200, onset=0, length=1), dict(x=290, onset=1, length=3)])]
            marks = [dict(x=80, x2=150, y=80, mark='crescendo'), dict(x=x, y=80, mark='mf'),
                     dict(x=291, x2=390, y=80, mark='diminuendo')]
            rise, level, fall = attach(self.staves[:1], {0: bars}, marks)
            self.assertEqual((rise['end_onset'], level['onset'], fall['onset']), (0, expected, 1))

    def test_choir_entries_confirm_a_displaced_piano_wedge(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 240, 380, 520))]
        notes = [dict(x=x, onset=t, length=1) for t, x in enumerate((120, 160, 240))]
        marks = [dict(x=170, x2=240, y=y, mark='diminuendo') for y in (80, 220, 360)]
        piano = dict(x=135, x2=223, y=580, mark='diminuendo')
        for count, expected in [(2, 0), (3, 1)]:
            bars = {i: [dict(notes=list(notes))] for i in range(4)}
            bars[3][0]['notes'].append(dict(x=161, onset=1, length=1))
            result = attach(staves, bars, marks[:count] + [piano])
            self.assertEqual((result[-1]['staff'], result[-1]['onset']), (3, expected))

    def test_upper_vector_wedge_over_a_moving_lower_voice(self):
        notes = [dict(x=x, onset=t, length=d, voice=v) for x, t, d, v in (
            (80, 0, 2, 1), (170, 2, 1, 1), (80, 0, 1, 2), (125, 1, 1, 2),
            (180, 2, 0.5, 2), (210, 2.5, 0.5, 2))]
        chord = [dict(x=260, onset=0, length=3, voice=v) for v in (1, 2)]
        self.staves[1]['barlines'] = [240]
        for x, tip, expected in [(80, 212, (1, 0, 0, 2.5)), (80, 224, (1, 0, 1, 0)),
                                 (142, 262, (1, 2, 1, 0)), (125, 262, (2, 1, 1, 0))]:
            bars = [dict(notes=notes), dict(notes=chord)]
            marks = [dict(x=x, x2=tip, y=220, mark='diminuendo'), dict(x=270, y=220, mark='mp')]
            fall, _ = attach(self.staves, {1: bars}, marks)
            with self.subTest(x=x, tip=tip):
                self.assertEqual((fall['voice'], fall['onset'], fall['end_bar'], fall['end_onset']), expected)

    def test_parallel_wedge_reaches_an_attack_inside_unequal_held_notes(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 240))]
        moving = [dict(x=x, onset=t, length=d, voice=v) for v in (1, 2)
                  for x, t, d in [(160, 0, 1), (200, 1, 0.5), (220, 1.5, 0.5), (242, 2, 1)]]
        held = [dict(x=160, onset=0, length=4, voice=1), dict(x=160, onset=0, length=2, voice=2),
                dict(x=242, onset=2, length=1, voice=2)]
        for pickup in (False, True):
            bars = {i: [dict(notes=row)] for i, row in enumerate((moving, held))}
            if pickup:
                for row in bars.values():
                    row.insert(0, dict(notes=[dict(x=90, voice=v, onset=0, length=1) for v in (1, 2)]))
            marks = [dict(x=90 if pickup else 157, x2=204, y=y, mark='crescendo') for y in (80, 220)]
            result = attach(staves, bars, marks)
            self.assertEqual([(m['voice'], m['end_bar'], m['end_onset']) for m in result],
                             [(1, int(pickup), 1)] * 2)
            isolated, = attach(staves, bars, marks[1:])
            self.assertNotEqual(isolated['end_onset'], 1)

    def test_parallel_wedge_at_the_system_break(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 240))]
        marks = [dict(x=335, x2=x, y=y, mark='crescendo') for x, y in ((392, 80), (400, 220))]
        for count, expected in [(1, [1]), (2, [2, 2])]:
            bars = {i: [dict(notes=[dict(x=x, onset=t, length=1) for t, x in enumerate((335, 383))])]
                    for i in range(2)}
            self.assertEqual([m['end_onset'] for m in attach(staves, bars, marks[:count])], expected)

    def test_diminuendo_on_or_after_a_slur_before_a_barline(self):
        self.staves[0]['barlines'] = [228]
        for slur in (True, False):
            for x, expected in [(106, (0, 0, 3) if slur else (1, 1, 0)),
                                (173, (2, 1, 0) if slur else (2, 0, 3))]:
                notes = [dict(x=pos, onset=t, length=1, voice=v, slur_start=slur and t == 0,
                              slur_stop=slur and t == 2) for t, pos in enumerate((80, 120, 160, 192))
                         for v in (1, 2)]
                next_bar = [dict(x=260, onset=0, length=4, voice=v) for v in (1, 2)]
                # Only the lower voice has a downbeat after the short wedge.
                if x == 173:
                    next_bar = next_bar[1:]
                bars = {0: [dict(notes=notes), dict(notes=next_bar)]}
                mark = dict(x=x, x2=215, y=80, mark='diminuendo')
                fall, = attach(self.staves, bars, [mark])
                self.assertEqual((fall['onset'], fall['end_bar'], fall['end_onset']), expected)


    def test_wedge_covers_both_chords_before_a_barline(self):
        self.staves[0]['barlines'] = [160]
        for x, target in [(70, (1, 0)), (95, (0, 1))]:
            notes = [dict(x=pos, onset=t, length=1, voice=v)
                     for t, pos in enumerate((80, 120)) for v in (1, 2)]
            bars = [dict(notes=notes), dict(notes=[dict(x=190, onset=0, length=1, voice=1)])]
            mark = dict(x=x, x2=138, y=80, mark='crescendo')
            rise, = attach(self.staves, {0: bars}, [mark])
            self.assertEqual((rise['end_bar'], rise['end_onset']), target)

    def test_parallel_openings_before_a_complete_measure(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 240))]
        bars = {i: [dict(notes=[dict(x=x, onset=t, length=1, voice=1)
                                for t, x in enumerate((80, 120))]),
                    dict(notes=[dict(x=180, onset=0, length=4, voice=1)]),
                    dict(notes=[dict(x=280, onset=0, length=4, voice=1)])] for i in range(2)}
        marks = [dict(x=x, x2=280, y=y, mark='diminuendo') for x, y in [(102, 80), (97, 300)]]
        result = attach(staves, bars, marks)
        self.assertEqual(sorted((m['staff'], m['onset']) for m in result), [(0, 1), (1, 1)])


    def test_upper_diminuendo_approaches_a_fermata_above_moving_quarters(self):
        for held, expected in [(True, 2), (False, 1)]:
            notes = [dict(x=80, onset=0, voice=1, length=2),
                     dict(x=140, onset=2, voice=1, length=1, fermata=held)]
            notes.extend(dict(x=x, onset=t, voice=2, length=1) for t, x in enumerate((80, 110, 140)))
            mark = dict(x=65, x2=123, y=80, mark='diminuendo')
            fall, = attach(self.staves, {0: [dict(notes=notes)]}, [mark])
            self.assertEqual((fall['voice'], fall['end_onset']), (1, expected))


    def test_parallel_hairpin_ends_inside_a_sustained_chord(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 240))]
        upper = [dict(x=x, onset=t, length=1, voice=v)
                 for t, x in enumerate((80, 130, 180)) for v in (1, 2)]
        lower = [dict(x=x, onset=t, length=2, voice=v) for t, x in [(0, 80), (2, 180)] for v in (1, 2)]
        marks = [dict(x=76, x2=138, y=y, mark='diminuendo') for y in (80, 300)]
        result = attach(staves, {0: [dict(notes=upper)], 1: [dict(notes=lower)]}, marks)
        self.assertEqual(sorted((m['staff'], m['end_onset']) for m in result), [(0, 1), (1, 1)])


    def test_tip_between_a_slurred_pair_and_the_next_syllable(self):
        for slur, expected in [(True, 1), (False, 2)]:
            notes = [dict(x=80, onset=0, voice=1, length=1, slur_start=slur),
                     dict(x=130, onset=1, voice=1, length=1, slur_stop=slur),
                     dict(x=170, onset=2, voice=1, length=1)]
            mark = dict(x=80, x2=154, y=80, mark='crescendo')
            rise, = attach(self.staves, {0: [dict(notes=notes)]}, [mark])
            self.assertEqual(rise['end_onset'], expected)

    def test_tip_after_a_tied_whole_note_before_a_rest(self):
        self.staves[0]['barlines'] = [120, 210]
        bars = [dict(notes=[dict(x=80, onset=0, voice=1, length=4, tie_start=True)]),
                dict(notes=[dict(x=175, onset=0, voice=1, length=4, tie_stop=True)]),
                dict(notes=[], rests=[dict(x=235, onset=0, voice=1, length=1)])]
        mark = dict(x=80, x2=195, y=80, mark='diminuendo')
        fall, = attach(self.staves, {0: bars}, [mark])
        self.assertEqual((fall['end_bar'], fall['end_onset']), (1, 0))

    def test_parallel_diminuendos_lead_to_shared_piano(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 220))]
        bars = {i: [dict(notes=[dict(x=80, onset=0, voice=1, length=2)]),
                    dict(notes=[dict(x=180, onset=0, voice=1, length=2)])] for i in range(2)}
        bars[1][1]['notes'].append(dict(x=205, onset=2, voice=1, length=1))
        marks = [dict(x=80, x2=186, y=y, mark='diminuendo') for y in (80, 200)]
        marks += [dict(x=195, y=80, mark='p'), dict(x=204, y=200, mark='p')]
        result = attach(staves, bars, marks)
        self.assertEqual([m.get('end_onset', m['onset']) for m in result], [0, 0, 0, 0])

    def test_level_at_the_start_of_four_quarters_below_a_whole_note(self):
        notes = [dict(x=80, onset=0, voice=1, length=4)]
        notes.extend(dict(x=79 + 40 * i, onset=i, voice=2, length=1) for i in range(4))
        for y, duration, voice in ((160, 4, 2), (80, 4, 1), (160, 2, 1)):
            notes[0]['length'] = duration
            level, = attach(self.staves, {0: [dict(notes=notes)]}, [dict(x=80, y=y, mark='mf')])
            self.assertEqual((level['onset'], level['voice']), (0, voice))

    def test_level_below_a_held_note_and_a_moving_lower_part(self):
        notes = [dict(x=80, onset=0, voice=1, length=4), dict(x=79, onset=0, voice=2, length=1),
                 dict(x=121, onset=1, voice=2, length=1)]
        level, = attach(self.staves, {0: [dict(notes=notes)]}, [dict(x=99, y=155, mark='p')])
        self.assertEqual((level['onset'], level['voice']), (1, 2))

    def test_two_lower_levels_after_a_crescendo(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 190, 290))]
        bars = {i: [dict(notes=[dict(x=x, onset=t, voice=1, length=1)
                                for t, x in enumerate((80, 140, 200))])] for i in range(3)}
        marks = [dict(x=80, y=178, x2=140, mark='crescendo'),
                 dict(x=200, y=162, mark='ff'), dict(x=179, y=275, mark='ff')]
        result = attach(staves, bars, marks)
        self.assertEqual(sorted(m['staff'] for m in result if m['mark'] == 'ff'), [1, 2])

    def test_final_eighth_shares_a_release_with_a_quarter(self):
        notes = [dict(x=200, onset=0, voice=1, length=1), dict(x=335, onset=1, voice=2, length=1),
                 dict(x=335, onset=1, voice=1, length=0.5), dict(x=386, onset=1.5, voice=1, length=0.5)]
        mark = dict(x=200, x2=393, y=80, mark='crescendo')
        rise, = attach(self.staves, {0: [dict(notes=notes)]}, [mark])
        self.assertEqual(rise['end_onset'], 2)

    def test_short_upper_wedge_on_a_shared_quarter(self):
        notes = [dict(x=80, onset=2, length=1, voice=2), dict(x=125, onset=3, length=1, voice=2),
                 dict(x=126, onset=3, length=1, voice=1)]
        bars = [dict(notes=notes), dict(notes=[dict(x=190, onset=0, length=4, voice=v) for v in (1, 2)])]
        self.staves[0]['barlines'] = [155]
        mark = dict(x=101, x2=147, y=80, mark='diminuendo')
        fall, = attach(self.staves, {0: bars}, [mark])
        self.assertEqual((fall['voice'], fall['onset'], fall['end_bar']), (1, 3, 1))

    def test_balanced_wedges_over_a_dotted_half_note(self):
        notes = [dict(x=80, onset=0, voice=1, length=3), dict(x=212, onset=3, voice=1, length=1),
                 dict(x=80, onset=0, voice=2, length=1), dict(x=125, onset=1, voice=2, length=2),
                 dict(x=212, onset=3, voice=2, length=1)]
        for y, voice, peak in [(80, 1, 1.5), (160, 2, 1)]:
            marks = [dict(x=68, x2=136, y=y, mark='crescendo'), dict(x=154, x2=211, y=y, mark='diminuendo')]
            rise, fall = attach(self.staves, {0: [dict(notes=notes)]}, marks)
            self.assertEqual((rise['voice'], fall['voice']), (voice, voice))
            self.assertEqual((rise['end_onset'], fall['onset'], fall['end_onset']), (peak, peak, 3))

    def test_piano_entry_after_two_dotted_half_notes(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 220), 4)]
        upper = [dict(x=70, onset=0, length=3, voice=2), dict(x=150, onset=2.5, length=0.5, voice=1),
                 dict(x=190, onset=3, length=0.5, voice=1)]
        lower = [dict(x=70, onset=0, length=3, voice=1), dict(x=191, onset=3, length=1, voice=1)]
        bars = {0: [dict(notes=upper)], 1: [dict(notes=lower)]}
        result, = attach(staves, bars, [dict(x=162, y=166, mark='mf')])
        self.assertEqual((result['staff'], result['onset']), (0, 3))

    def test_hairpin_after_a_level_over_a_rest(self):
        notes = [dict(x=70, onset=0, voice=1, length=3), dict(x=175, onset=4, voice=1, length=Fraction(2, 3))]
        rests = [dict(x=130, onset=3, voice=1, length=1)]
        bars = [dict(notes=notes, rests=rests), dict(notes=[dict(x=250, onset=0, voice=1, length=6)])]
        marks = [dict(x=131, y=80, mark='mp'), dict(x=137, x2=350, y=80, mark='crescendo')]
        level, rise = attach(self.staves, {0: bars}, marks)
        self.assertEqual((level['onset'], rise['onset'], rise['end_bar'], rise['end_onset']), (4, 4, 1, 6))

    def test_wide_level_under_two_notes(self):
        staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140], system=0)
        notes = [dict(x=x, onset=t, voice=1, length=1) for t, x in enumerate((80, 100, 120))]

        def check(center, width, expected, *, rest=False):
            bar = dict(notes=[dict(notes[0], rest=rest), *notes[1:]])
            level = dict(x=center, y=165, mark='sfz')
            if width:
                level['level_box'] = (center - width / 2, 152, center + width / 2, 178)
            result, = attach([staff], {0: [bar]}, [level])
            self.assertEqual((result['onset'], bar['dynamics'][0]['onset']), (expected, expected))

        check(93, 38, 0)
        check(93, 38, 1, rest=True)
        check(93, 16, 1)
        check(93, None, 1)
        check(100, 50, 1)
        check(113, 38, 1)
        check(120, 38, 2)

    def test_level_midway_between_repeated_notes(self):
        staves = [dict(x0=10, x1=400, rows=[100 + 120 * i + 10 * j for j in range(5)], system=0, number=i)
                  for i in range(4)]
        bars = {i: [dict(notes=[dict(x=80, onset=0, voice=1, length=1),
                                dict(x=110, onset=1, voice=1, length=1)])] for i in range(4)}
        marks = [dict(x=94 if i == 3 else 102, y=80 + 120 * i, mark='f') for i in range(4)]
        result = attach(staves, bars, marks)
        self.assertEqual([m['onset'] for m in result], [1, 1, 1, 1])

    def test_diminuendo_before_a_separate_forte(self):
        bars = [dict(notes=[dict(x=x, onset=0, voice=1, length=2)]) for x in (80, 160, 240)]
        bars[1]['notes'].append(dict(x=190, onset=2, voice=1, length=2))
        marks = [dict(x=80, x2=196, y=80, mark='diminuendo'), dict(x=239, y=80, mark='f')]
        fall, level = attach(self.staves, {0: bars}, marks)
        self.assertEqual((fall['end_bar'], fall['end_onset'], level['bar']), (1, 2, 2))

    def test_two_parallel_wedges_near_the_center_of_the_gap(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 230))]
        marks = [dict(x=x, x2=181, y=y, mark='diminuendo') for x, y in [(80, 60), (85, 182)]]
        result = attach(staves, self.bars, marks)
        self.assertEqual([(m['staff'], m['placement']) for m in result], [(0, 'above'), (1, 'above')])

    def test_opening_dynamic_between_two_smaller_piano_staves(self):
        staves = [dict(x0=10, x1=400, rows=[y + space * j for j in range(5)], space=space,
                       system=system, number=number)
                  for y, space, system, number in [(100, 12, 0, 0), (230, 10, 1, 0), (350, 10, 1, 1)]]
        bars = {i: [dict(notes=[dict(x=110, onset=0, voice=1, length=2)])] for i in (1, 2)}
        mark = dict(x=110, y=312, mark='mf')
        result, = attach(staves, bars, [mark])
        self.assertEqual((result['staff'], result['placement']), (1, 'below'))

    def test_diminuendo_after_a_wide_fortissimo(self):
        for level, expected in [('ff', 0), ('f', 3)]:
            notes = [dict(x=80, onset=0, voice=1, length=3), dict(x=162, onset=3, voice=1, length=1)]
            bars = [dict(notes=notes), dict(notes=[dict(x=240, onset=0, voice=1, length=4)])]
            marks = [dict(x=80, y=80, mark=level), dict(x=125, x2=242, y=81, mark='diminuendo')]
            _, fall = attach(self.staves, {0: bars}, marks)
            self.assertEqual((fall['onset'], fall['end_bar']), (expected, 1))

    def test_diminuendo_between_levels_over_a_moving_voice(self):
        bars = [dict(notes=[dict(x=80, onset=0, voice=1, length=2),
                            dict(x=113, onset=0.5, voice=2, length=0.5)]),
                dict(notes=[dict(x=200, onset=0, voice=1, length=4),
                            dict(x=260, onset=3.5, voice=2, length=0.5)]),
                dict(notes=[dict(x=310, onset=0, voice=1, length=1)])]
        marks = [dict(x=80, y=80, mark='ff'), dict(x=113, x2=261, y=81, mark='diminuendo'),
                 dict(x=310, y=80, mark='p')]
        _, fall, _ = attach(self.staves, {0: bars}, marks)
        self.assertEqual((fall['voice'], fall['onset'], fall['end_bar'], fall['end_onset']), (1, 0, 2, 0))

    def test_level_above_the_lower_piano_entry(self):
        staves = [dict(x0=10, x1=400, rows=[y + space * j for j in range(5)], space=space, system=0, number=i)
                  for i, (y, space) in enumerate([(100, 12), (230, 10), (350, 10)], 3)]
        upper = dict(notes=[], rests=[dict(x=180, onset=0, voice=1, length=4)])
        lower = dict(notes=[dict(x=110, onset=0, voice=1, length=2)])
        mark = dict(x=112, y=314, mark='p')
        result, = attach(staves, {1: [upper], 2: [lower]}, [mark])
        self.assertEqual((result['staff'], result['placement'], result['onset']), (2, 'above', 0))

    def test_parallel_tips_before_a_courtesy_meter(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i,
                       barlines=[320]) for i, y in enumerate((100, 220, 340, 460))]
        for count, expected in [(3, 3), (4, 4)]:
            bars = {i: [dict(notes=[dict(x=80, onset=0, length=3, voice=1),
                                    dict(x=280, onset=3, length=1, voice=1)])] for i in range(count)}
            marks = [dict(x=80, x2=278 if i == 0 else 295, y=80 + 120 * i, mark='crescendo')
                     for i in range(count)]
            result = attach(staves[:count], bars, marks)
            self.assertEqual(result[0]['end_onset'], expected)

    def test_poco_a_poco_before_two_barlines(self):
        self.staves[0]['barlines'] = [100, 260]
        bars = [dict(notes=[dict(x=x, onset=0, length=3, voice=1)]) for x in (60, 125, 280)]
        word = dict(mark='cresc.', text='poco a poco cresc.', x=280, y=80, box=[78, 74, 310, 86])
        change, = attach(self.staves, {0: bars}, [word])
        self.assertEqual((change['bar'], change['onset'], change['x']), (1, 0, 280))
        self.assertEqual(bars[1]['dynamics'][0]['text'], word['text'])

    def test_single_level_above_a_held_choir_note(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * j for j in range(5)], system=0, number=i)
                  for i, y in enumerate((100, 220, 340))]
        for count, expected in [(2, 0), (3, 2)]:
            bars = {0: [dict(notes=[dict(x=x, onset=0, voice=1, length=4)]) for x in (60, 180)]}
            for i in range(1, count):
                bars[i] = [dict(notes=[]), dict(notes=[dict(x=x, onset=t, voice=1, length=2)
                                                       for x, t in [(175, 0), (236 + i, 2)]])]
            marks = [dict(x=60, x2=220, y=80, mark='diminuendo'), dict(x=240, y=80, mark='p')]
            fall, level = attach(staves[:count], bars, marks)
            self.assertEqual((fall['end_bar'], fall['end_onset'], level['onset']), (1, expected, expected))

    def test_swell_peak_before_a_sixteenth(self):
        notes = [dict(x=x, onset=Fraction(t, 4), voice=1, length=Fraction(d, 4))
                 for x, t, d in [(60, 0, 4), (110, 4, 2), (143, 6, 1), (165, 7, 1), (190, 8, 4)]]
        for x, expected in [(134, 1), (144, 1.5)]:
            marks = [dict(x=60, x2=112, y=80, mark='crescendo'),
                     dict(x=x, x2=191, y=81, mark='diminuendo')]
            rise, fall = attach(self.staves, {0: [dict(notes=notes)]}, marks)
            self.assertEqual((rise['end_onset'], fall['onset']), (1, expected))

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

    def test_short_scanned_staff(self):
        marks = [dict(x=424, y=160, mark='f'), dict(x=435, y=160, mark='ff')]
        result = attach(self.staves, self.bars, marks)
        self.assertEqual([(m['staff'], m['mark']) for m in result], [(0, 'f')])

    def test_cross_bar_hairpins(self):
        marks = [dict(x=80, x2=260, y=80, mark='crescendo'),
                 dict(x=130, x2=320, y=160, mark='diminuendo')]
        result = attach(self.staves, self.bars, marks)
        self.assertEqual([(m['voice'], m['end_bar']) for m in result], [(2, 1), (2, 1)])
        self.assertEqual([d['number'] for d in self.bars[0][0]['dynamics']], [1, 2])
        self.assertEqual([d['mark'] for d in self.bars[0][1]['dynamics']], ['crescendo-stop', 'diminuendo-stop'])

    def test_hairpin_at_barline(self):
        self.staves[0]['barlines'] = [220]
        bars = {0: [dict(notes=[dict(x=120, onset=0, length=1), dict(x=180, onset=1, length=1)]),
                    dict(notes=[dict(x=260, onset=0, length=1), dict(x=310, onset=1, length=1)])]}
        for x, x2, expected in [(120, 204, (0, 0, 1, 0)), (214, 310, (1, 0, 1, 1)),
                                (120, 183, (0, 0, 0, 1)), (205, 218, (0, 1, 1, 0))]:
            with self.subTest(x=x, x2=x2):
                mark = dict(mark='crescendo', x=x, x2=x2, y=80)
                result, = attach(self.staves, bars, [mark])
                self.assertEqual(tuple(result[k] for k in ('bar', 'onset', 'end_bar', 'end_onset')), expected)

    def test_shared_level_inside_a_held_note(self):
        from bench.audit_markings import check_exports

        def note(x, onset, length):
            return dict(x=x, onset=onset, length=length, voice=1, step='C', octave=4, midi=60, alter=0)

        staves = [dict(x0=10, x1=400, rows=[y + 10 * i for i in range(5)], system=0)
                  for y in [100, 240, 380]]
        parts = [[dict(clef='G', key=0, notes=[note(80, 0, 4)]),
                  dict(clef='G', key=0, notes=[note(200, 0, 1), note(240, 1, 3)] if i < 2 else [note(200, 0, 4)])]
                 for i in range(3)]
        marks = [dict(x=240, y=y, mark='p') for y in (75, 215, 355)]
        wedge = dict(x=80, x2=215, y=355, mark='diminuendo')
        result = attach(staves, dict(enumerate(parts)), marks + [wedge])
        self.assertEqual([m['onset'] for m in result if m['mark'] == 'p'], [1, 1, 1])
        self.assertEqual(result[-2]['end_onset'], 1)
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(attach(staves, dict(enumerate(parts)), marks[1:])[-1]['onset'], 0)

    def test_choir_level_before_next_note(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=0)
                  for y in range(100, 800, 140)]
        bars = {}
        for i in range(5):
            notes = [dict(x=100, onset=0, length=4), dict(x=280, onset=4, length=2)]
            if i >= 3:
                notes[0]['length'] = 2
                notes.append(dict(x=230, onset=2, length=2))
            bars[i] = [dict(notes=notes)]
        levels = [dict(x=230, y=y, mark='f') for y in range(75, 635, 140)]
        wedge = dict(x=100, x2=212, y=75, mark='crescendo')
        result = attach(staves, bars, levels + [wedge])
        self.assertEqual([m['onset'] for m in result if m['mark'] == 'f'], [2] * 4)
        self.assertEqual(next(m['end_onset'] for m in result if m['mark'] == 'crescendo'), 2)
        self.assertEqual([m['onset'] for m in attach(staves, bars, levels[1:])], [2] * 3)
        # The moving notes belong to another choir.
        self.assertEqual([m['onset'] for m in attach(staves, bars, levels[:3])], [4] * 3)
        bars[4][0]['notes'].pop()
        result = attach(staves, bars, levels)
        self.assertEqual(result[0]['onset'], 4)

    def test_repeated_level_between_the_same_two_notes(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=0)
                  for y in (100, 220, 340)]
        bars = {i: [dict(notes=[dict(x=100, onset=0, length=3), dict(x=180, onset=3, length=1)])]
                for i in range(3)}
        levels = [dict(x=x, y=y, mark='pp') for x, y in [(135, 75), (138, 195), (145, 315)]]
        self.assertEqual([m['onset'] for m in attach(staves, bars, levels)], [0, 0, 0])
        self.assertEqual([m['onset'] for m in attach(staves, bars, levels[1:])], [0, 3])

    def test_parallel_hairpins_at_an_ambiguous_column(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * i for i in range(5)], system=0)
                  for y in (100, 240)]
        bars = {i: [dict(notes=[dict(x=x, onset=j, length=1) for j, x in enumerate([60, 120, 150])])]
                for i in range(2)}
        marks = [dict(x=60, x2=136, y=75, mark='crescendo'),
                 dict(x=60, x2=124, y=215, mark='crescendo')]
        self.assertEqual([m['end_onset'] for m in attach(staves, bars, marks)], [1, 1])
        # Two uncertain tips do not resolve each other.
        marks[1]['x2'] = 134
        self.assertEqual([m['end_onset'] for m in attach(staves, bars, marks)], [2, 1])
        marks[1]['x2'] = 124
        staves[1]['system'] = 1
        self.assertEqual([m['end_onset'] for m in attach(staves, bars, marks)], [2, 1])

    def test_shared_wedge_above_a_held_soprano_note(self):
        from bench.audit_markings import check_exports, check_split

        for y, voice in [(80, 1), (162, 2)]:
            notes = [dict(x=x, voice=v, onset=t, length=d, step='C', octave=octave, alter=0, midi=12 * (octave + 1))
                     for x, v, t, d, octave in [(80, 1, 0, 2, 5), (80, 2, 0, 1, 4), (125, 2, 1, 1, 4)]]
            bars = [dict(notes=notes, clef='G', key=0)]
            wedge = dict(x=78, x2=124, y=y, mark='diminuendo')
            result, = attach(self.staves, {0: bars}, [wedge])
            self.assertEqual((result['voice'], result['onset'], result['end_onset']), (voice, 0, 1))
            self.assertEqual(check_exports([bars], {}), {})
            self.assertEqual(check_split([bars], {}), {})

    def test_displaced_whole_notes_at_a_shared_tip(self):
        bars = [dict(notes=[dict(x=x, onset=0, voice=v, length=4) for v, x in enumerate(pair, 1)])
                for pair in [(80, 80), (180, 196)]]
        mark = dict(x=80, x2=196, y=160, mark='diminuendo')
        result, = attach(self.staves, {0: bars}, [mark])
        self.assertEqual((result['voice'], result['end_bar'], result['end_onset']), (1, 1, 0))

    def test_upper_wedge_over_four_eighth_notes(self):
        notes = [dict(x=80, onset=0, voice=1, length=2), dict(x=160, onset=2, voice=1, length=1)]
        notes.extend(dict(x=80 + 20 * i, onset=Fraction(i, 2), voice=2, length=Fraction(1, 2)) for i in range(4))
        for y, expected in [(80, (1, 0, 2)), (160, (2, 0.5, 1.5))]:
            mark = dict(x=94, x2=143, y=y, mark='diminuendo')
            result, = attach(self.staves, {0: [dict(notes=notes)]}, [mark])
            self.assertEqual((result['voice'], result['onset'], result['end_onset']), expected)

    def test_upper_wedge_inside_a_whole_note(self):
        notes = [dict(x=80, onset=0, voice=1, length=4),
                 dict(x=140, onset=Fraction(5, 2), voice=2, length=Fraction(1, 2))]
        bars = [dict(notes=notes), dict(notes=[dict(x=210, onset=0, voice=v, length=1) for v in (1, 2)])]
        mark = dict(x=140, x2=210, y=80, mark='diminuendo')
        result, = attach(self.staves, {0: bars}, [mark])
        self.assertEqual((result['voice'], result['onset'], result['end_bar'], result['end_onset']), (1, 2.5, 1, 0))

    def test_shared_tip_on_last_eighth_before_barline(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * i for i in range(5)], system=0, barlines=[215])
                  for y in (100, 220, 340, 460)]
        bars = {}
        for i in range(4):
            notes = [dict(x=125, onset=2, length=2)]
            if i < 3:
                notes[0]['length'] = 1.5
                notes.append(dict(x=192, onset=3.5, length=0.5))
            bars[i] = [dict(notes=notes), dict(notes=[dict(x=260, onset=0, length=4)])]
        marks = [dict(x=125, x2=200, y=y, mark='crescendo') for y in (75, 195, 315, 435)]
        result = attach(staves, bars, marks)
        self.assertEqual([(m['end_bar'], m['end_onset']) for m in result], [(0, 3.5)] * 4)
        # Two moving parts give insufficient evidence for an onset inside a held note.
        result = attach(staves, bars, marks[1:])
        self.assertEqual(result[-1]['end_bar'], 1)

    def test_equal_size_piano_staves_below_a_choir(self):
        staves = [dict(x0=10, x1=400, rows=[top + 10 * j for j in range(5)], system=0,
                       number=i, space=10) for i, top in enumerate(range(100, 820, 120))]
        bars = {i: [dict(notes=[dict(x=80, onset=0, length=4)])] for i in range(6)}
        choir = [dict(x=80, y=y, mark='pp') for y in (75, 195, 315)]
        piano = [dict(x=x, y=672, mark=m) for x, m in [(80, 'pp'), (150, 'f'), (290, 'p')]]
        result = attach(staves, bars, choir + piano)
        self.assertEqual([m['staff'] for m in result if m['mark'] == 'pp'], [0, 1, 2, 4])
        result = attach(staves, bars, piano)
        self.assertEqual(result[0]['staff'], 5)

    def test_tip_before_a_wide_meter_change(self):
        self.staves[0]['barlines'] = [200]
        bars = [dict(notes=[dict(x=80, onset=0, length=3), dict(x=150, onset=3, length=1)]),
                dict(notes=[dict(x=270, onset=0, length=1)])]
        mark = dict(x=80, x2=176, y=75, mark='crescendo')
        result, = attach(self.staves, {0: bars}, [mark])
        self.assertEqual((result['end_bar'], result['end_onset']), (1, 0))
        bars[1]['notes'][0]['x'] = 225
        result, = attach(self.staves, {0: bars}, [mark])
        self.assertEqual((result['end_bar'], result['end_onset']), (0, 3))

    def test_level_between_a_chord_and_paired_rests(self):
        staves = [dict(x0=10, x1=400, lines=[top + 10 * j for j in range(5)], system=0)
                  for top in (100, 240)]
        rests = [dict(x=80, voice=v, onset=0, length=1) for v in (1, 2)]
        self.bars[1] = [dict(notes=[dict(x=150, onset=1, length=1)], rests=rests)]
        mark = dict(mark='ff', x=82, y=192)
        level, = attach(staves, self.bars, [mark])
        self.assertEqual((level['staff'], level['placement'], level['onset']), (0, 'below', 0))
        self.bars[1][0]['notes'].append(rests.pop())
        level, = attach(staves, self.bars, [mark])
        self.assertEqual((level['staff'], level['placement']), (1, 'above'))

    def test_shared_row(self):
        marks = [dict(x=80, y=192, mark='p'), dict(x=130, y=189, mark='mf'),
                 dict(x=180, y=188, mark='ff')]
        records = attach(self.staves, self.bars, marks)
        self.assertEqual([m['staff'] for m in records], [0, 0, 0])
        self.assertEqual(records[0]['y'], 192)

    def test_dynamics_above_the_next_system(self):
        staves = [dict(x0=10, x1=400, lines=[y + i * 10 for i in range(5)], number=j % 2, system=j // 2)
                  for j, y in enumerate((100, 260, 380))]
        marks = [dict(x=x, y=y, mark=mark) for x, y, mark in
                 [(80, 75, 'p'), (180, 75, 'f'), (80, 336, 'mp'), (180, 337, 'mf')]]
        bars = self.bars.copy()
        bars[2] = [dict(notes=[dict(x=80, onset=0, length=4)])]
        results = attach(staves, bars, marks)
        self.assertEqual([r['staff'] for r in results], [0, 0, 2, 2])
        self.assertEqual(attach(staves, bars, marks[2:])[0]['staff'], 1)

    def test_displaced_wedge_above_a_choir(self):
        staves = [dict(x0=10, x1=400, lines=[y + i * 10 for i in range(5)], number=j % 2, system=j // 2)
                  for j, y in enumerate((100, 260, 380))]
        bars = self.bars.copy()
        bars[2] = [dict(notes=[dict(x=80, onset=0, length=4)])]
        marks = [dict(x=80, y=75, mark='p'), dict(x=260, y=355, mark='mf'),
                 dict(x=80, x2=180, y=334, mark='crescendo')]
        results = attach(staves, bars, marks)
        self.assertEqual(next(m['staff'] for m in results if m['mark'] == 'crescendo'), 2)
        self.assertEqual(attach(staves, bars, marks[2:])[0]['staff'], 1)

    def test_level_before_double_barline(self):
        staff = self.staves[1]
        staff['barlines'] = [240, 245]
        self.bars[1][0]['notes'][-1]['length'] = 3
        mark = dict(x=234, y=220, mark='mp')
        level, = attach(self.staves, self.bars, [mark])
        self.assertEqual(level['bar'], 0)
        staff['barlines'] = [240]
        level, = attach(self.staves, self.bars, [mark])
        self.assertEqual(level['bar'], 1)

    def test_dynamic_before_the_final_chord(self):
        staff = self.staves[1]
        staff['barlines'] = [240]
        bars = {1: [dict(notes=[dict(x=187, onset=2, length=2)]),
                    dict(notes=[dict(x=263, onset=0, length=4)])]}
        change, = attach(self.staves, bars, [dict(mark='f', x=222, y=220)])
        self.assertEqual((change['bar'], change['onset']), (1, 0))

    def test_level_before_a_downbeat_or_inside_a_held_chord(self):
        self.staves[1]['barlines'] = [240]
        prior = dict(x=206, onset=3, length=1)
        bars = {1: [dict(notes=[prior]), dict(notes=[dict(x=257, onset=0, length=1)])]}
        level = dict(mark='mf', x=225, y=220)
        mark, = attach(self.staves, bars, [level])
        self.assertEqual(mark['bar'], 1)
        prior.update(onset=0, length=3)
        mark, = attach(self.staves, bars, [level])
        self.assertEqual(mark['bar'], 0)

    def test_word_on_the_barline_after_a_quarter_note(self):
        self.staves[1]['barlines'] = [240]
        bars = {1: [dict(notes=[dict(x=200, onset=3, length=1)]),
                    dict(notes=[dict(x=265, onset=0, length=2)])]}
        word = dict(mark='cresc.', x=228, y=220, box=[204, 210, 252, 230])
        change, = attach(self.staves, bars, [word])
        self.assertEqual(change['bar'], 1)
        bars[1][0]['notes'][0]['x'] = 213
        change, = attach(self.staves, bars, [word])
        self.assertEqual(change['bar'], 0)

    def test_paired_crescendos_across_a_barline(self):
        staves = [dict(x0=10, x1=400, lines=[y + i * 10 for i in range(5)], barlines=[215], system=0)
                  for y in (100, 240)]
        bars = {i: [dict(notes=[dict(x=x, onset=2, length=2)]),
                    dict(notes=[dict(x=235, onset=0, length=1)])] for i, x in enumerate((178, 145))}
        marks = [dict(mark='cresc.', x=200, y=y, box=[176, y - 7, 224, y + 7]) for y in (78, 218)]
        changes = attach(staves, bars, marks)
        self.assertCountEqual([(c['staff'], c['bar'], c['onset']) for c in changes], [(0, 1, 0), (1, 1, 0)])

    def test_level_before_a_double_bar_and_a_new_phrase_in_the_same_voice(self):
        self.staves[1]['barlines'] = [240, 245]
        mark = dict(x=225, y=220, mark='pp')
        notes = self.bars[1][0]['notes']
        notes[-1].update(x=185, length=2)
        entry = self.bars[1][1]['notes'][0]
        entry.update(x=266, voice=1)
        level, = attach(self.staves, self.bars, [mark])
        self.assertEqual((level['bar'], level['onset'], level['voice']), (1, 0, 1))
        entry.update(x=300)
        level, = attach(self.staves, self.bars, [mark])
        self.assertEqual((level['bar'], level['onset']), (0, 1))

    def test_change_between_an_opening_rest_and_the_first_sung_note(self):
        bars = {1: [dict(notes=[dict(x=185, onset=2, length=1)], rests=[dict(x=100, onset=0, length=2)])]}
        for mark in ('ff', 'cresc.'):
            change, = attach(self.staves, bars, [dict(mark=mark, x=136, y=220)])
            self.assertEqual(change['onset'], 2)
        bars[1][0]['notes'].append(dict(x=100, onset=0, length=2, voice=2))
        change, = attach(self.staves, bars, [dict(mark='ff', x=136, y=220)])
        self.assertEqual(change['onset'], 0)

    def test_level_before_an_opening_eighth_rest(self):
        staff = self.staves[1]
        rest = dict(x=145, length=Fraction(1, 2), onset=0)
        notes = [dict(x=187, onset=Fraction(1, 2), length=1, voice=v) for v in (1, 2)]
        bars = {0: [dict(notes=notes, rests=[rest])]}
        change, = attach([staff], bars, [dict(x=112, y=220, mark='mf')])
        self.assertEqual(change['onset'], 0.5)

    def test_lower_entry_during_a_held_whole_note(self):
        notes = [dict(x=100, onset=0, length=4, voice=1),
                 dict(x=113, onset=0, length=2, voice=2),
                 dict(x=175, onset=2, length=2, voice=2)]
        bars = {1: [dict(notes=notes)]}
        change, = attach(self.staves, bars, [dict(x=137, y=310, mark='mf')])
        self.assertEqual((change['voice'], change['onset']), (2, 2))
        change, = attach(self.staves, bars, [dict(x=137, y=220, mark='mf')])
        self.assertEqual((change['voice'], change['onset']), (1, 0))

    def test_level_between_a_held_chord_and_a_shared_entry(self):
        bar = dict(notes=[dict(x=x, onset=t, length=2, voice=v) for x, t in [(100, 0), (160, 2)] for v in (1, 2)])
        level = dict(x=129, y=220, mark='pp')
        result, = attach(self.staves, {1: [bar]}, [level])
        self.assertEqual(result['onset'], 2)
        bar['notes'].pop()
        result, = attach(self.staves, {1: [bar]}, [level])
        self.assertEqual(result['onset'], 0)

    def test_vector_wedge_tip_just_before_the_barline(self):
        self.staves[1]['barlines'] = [195]
        bars = [dict(notes=[dict(x=80, onset=0, length=3), dict(x=180, onset=3, length=1)]),
                dict(notes=[dict(x=220, onset=0, length=2)])]
        wedge = dict(x=80, x2=192, y=220, mark='crescendo')
        result, = attach(self.staves, {1: bars}, [wedge])
        self.assertEqual((result['end_bar'], result['end_onset']), (1, 0))

    def test_scan_tip_on_the_last_chord_before_a_level(self):
        self.staves[0]['barlines'] = [207]
        notes = [dict(x=x, onset=t, length=1, voice=v) for x, t in [(90, 0), (180, 1)] for v in (1, 2)]
        bars = {0: [dict(notes=notes), dict(notes=[dict(x=232, onset=0, length=4)])]}
        marks = [dict(x=85, x2=189, y=80, mark='diminuendo'), dict(x=230, y=80, mark='pp')]
        wedge, level = attach(self.staves, bars, marks)
        self.assertEqual((wedge['end_bar'], wedge['end_onset'], level['bar']), (0, 1, 1))

    def test_scan_tip_short_of_margin_after_final_quarter(self):
        first = dict(x=220, onset=0, length=1)
        last = dict(x=350, onset=1, length=1)
        for tip, expected in [(350, 1), (365, 1), (375, 2)]:
            bar = dict(notes=[first, last])
            wedge, = attach(self.staves, {0: [bar]}, [dict(x=220, x2=tip, y=80, mark='crescendo')])
            self.assertEqual(wedge['end_onset'], expected)
        bars = [dict(notes=[first]), dict(notes=[dict(last, onset=0)])]
        wedge, = attach(self.staves, {0: bars}, [dict(x=220, x2=375, y=80, mark='crescendo')])
        self.assertEqual((wedge['end_bar'], wedge['end_onset']), (1, 0))

    def test_scan_tip_centered_on_an_eighth_before_a_level(self):
        notes = [dict(x=90, onset=0, length=1), dict(x=180, onset=1, length=0.5),
                 dict(x=220, onset=1.5, length=1)]
        marks = [dict(x=90, x2=178, y=80, mark='diminuendo'), dict(x=215, y=80, mark='pp')]
        wedge, level = attach(self.staves, {0: [dict(notes=notes)]}, marks)
        self.assertEqual((wedge['end_onset'], level['onset']), (1, 1.5))

    def test_scan_wedge_across_a_close_barline(self):
        self.staves[0]['barlines'] = [150]
        bars = {0: [dict(notes=[dict(x=134, onset=1, length=1)]),
                    dict(notes=[dict(x=175, onset=0, length=2)])]}
        mark = dict(mark='crescendo', x=150, x2=181, y=80)
        wedge, = attach(self.staves, bars, [mark])
        self.assertEqual((wedge['bar'], wedge['onset'], wedge['end_bar'], wedge['end_onset']), (0, 1, 1, 0))

    def test_level_after_opposite_wedges(self):
        bars = {0: [dict(notes=[dict(x=100, onset=0, length=2), dict(x=135, onset=2, length=2)]),
                    dict(notes=[dict(x=180, onset=0, length=4)])]}
        marks = [dict(mark='crescendo', x=80, x2=115, y=80),
                 dict(mark='diminuendo', x=135, x2=182, y=80), dict(mark='p', x=195, y=85)]
        rise, fall, level = attach(self.staves, bars, marks)
        self.assertEqual((rise['end_bar'], rise['end_onset']), (0, 2))
        self.assertEqual((fall['onset'], fall['end_bar'], level['bar']), (2, 1, 1))

    def test_shared_tip_before_a_separate_level(self):
        notes = [dict(x=x, onset=t, length=1, voice=v) for x, t in [(140, 0), (190, 1)] for v in (1, 2)]
        bars = {1: [dict(notes=notes), dict(notes=[dict(x=235, onset=0, length=2)])]}
        marks = [dict(x=138, x2=191, y=220, mark='crescendo'), dict(x=240, y=220, mark='mp')]
        wedge, level = attach(self.staves, bars, marks)
        self.assertEqual((wedge['end_bar'], wedge['end_onset'], level['bar']), (0, 1, 1))

    def test_scan_tip_over_last_quarter_above_held_whole(self):
        self.staves[0]['barlines'] = [210]
        notes = [dict(x=90, onset=0, length=2), dict(x=150, onset=2, length=1),
                 dict(x=188, onset=3, length=1), dict(x=92, onset=0, length=4, voice=2)]
        bars = {0: [dict(notes=notes), dict(notes=[dict(x=245, onset=0, length=4)])]}
        marks = [dict(x=85, x2=194, y=80, mark='diminuendo'), dict(x=208, y=154, mark='pp')]
        wedge, level = attach(self.staves, bars, marks)
        self.assertEqual((wedge['end_bar'], wedge['end_onset'], level['bar']), (0, 3, 1))

    def test_word_over_a_sustained_upper_note(self):
        for duration, y, expected in [(2, 80, (0, 1)), (1, 80, (1, 2)), (2, 155, (1, 2))]:
            notes = [dict(x=110, onset=0, length=duration, voice=1), dict(x=120, onset=0, length=1, voice=2),
                     dict(x=150, onset=1, length=1, voice=2)]
            mark = dict(x=140, y=y, mark='dim.', box=[125, y - 5, 155, y + 5])
            direction, = attach(self.staves, {0: [dict(notes=notes)]}, [mark])
            self.assertEqual((direction['onset'], direction['voice']), expected)

    def test_prefix_on_downbeat(self):
        mark = dict(x=130, y=220, mark='cresc.', text='piu cres.', box=[78, 215, 150, 225])
        first, = attach(self.staves, self.bars, [mark])
        self.assertEqual((first['onset'], first['voice']), (0, 1))
        later, = attach(self.staves, self.bars, [dict(mark, text='cres.', box=[110, 215, 150, 225])])
        self.assertEqual((later['onset'], later['voice']), (2 / 3, 2))

    def test_swell_on_held_note(self):
        from bench.test_abc_roundtrip import parse_abc
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml
        from xml.etree import ElementTree as ET

        bar = dict(clef='G', key=0, notes=[
            dict(x=120, onset=0, length=4, voice=1, step='C', octave=4, midi=60, alter=0),
        ])
        records = attach(self.staves, {0: [bar]}, [
            dict(x=90, x2=115, y=80, mark='crescendo'),
            dict(x=125, x2=155, y=80, mark='diminuendo'),
        ])
        self.assertEqual([(m['onset'], m['end_onset']) for m in records], [(0, 2), (2, 4)])
        root = ET.fromstring(musicxml([[bar]]))
        self.assertEqual([w.get('type') for w in root.findall('.//wedge')],
                         ['crescendo', 'stop', 'diminuendo', 'stop'])
        voice = parse_abc(to_abc([[bar]]))['voices']['P1']
        self.assertEqual([d['onset'] for d in voice['bars'][0]['dynamics']], [0, 2, 2, 4])
        self.assertEqual(voice['bars'][0]['duration'], 4)

    def test_rest_and_barline(self):
        self.staves[0].update(barlines=[240], rest_x=[222])
        marks = [dict(x=226, y=84, mark='p'), dict(x=255, y=84, mark='p')]
        records = attach(self.staves, self.bars, marks)
        self.assertEqual([m['bar'] for m in records], [0, 1])

    def test_shared_level_with_scan_jitter(self):
        self.bars[0][0]['notes'][1]['x'] = 79.5
        level, = attach(self.staves, self.bars, [dict(x=60, y=165, mark='mp')])
        self.assertEqual((level['voice'], level['onset']), (1, 0))

    def test_level_before_shared_entry(self):
        notes = self.bars[0][0]['notes']
        notes.append(dict(x=180, onset=1, length=1, voice=2))
        records = attach(self.staves, self.bars, [
            dict(x=154, y=165, mark='p'), dict(x=148, y=165, mark='mp')])
        self.assertEqual([(r['mark'], r['voice'], r['onset']) for r in records],
                         [('mp', 2, 2 / 3), ('p', 1, 1)])

    def test_word_at_barline(self):
        self.staves[0]['barlines'] = [220]
        records = attach(self.staves, self.bars, [
            dict(x=218, y=165, mark='cresc.', box=[195, 160, 241, 170]),
            dict(x=201, y=165, mark='dim.', box=[175, 160, 227, 170])])
        self.assertEqual([(r['mark'], r['bar'], r['onset']) for r in records],
                         [('dim.', 0, 1), ('cresc.', 1, 0)])

    def test_unison_with_different_note_lengths(self):
        from scorereader.music import staff_columns

        staff = self.staves[1]

        def head(x, stem, hollow):
            return dict(cx=x, x0=x - 6, x1=x + 6, place=-3, hollow=hollow, tails={},
                        stems=[dict(x=x + (6 if stem == 'up' else -6), direction=stem)])

        heads = [head(80, 'down', False), head(91, 'up', True), head(126, 'down', False)]
        bar, = staff_columns(staff, heads, [], 10)
        self.assertEqual([[n['voice'] for n in col] for col in bar], [[2, 1], [2]])
        notes = [dict(x=n['x'], onset=t, length=n['length'], voice=n['voice'])
                 for t, col in enumerate(bar) for n in col]
        level, = attach([staff], {0: [dict(notes=notes)]}, [dict(x=78, y=220, mark='mf')])
        self.assertEqual((level['onset'], level['voice']), (0, 1))

        heads[1] = head(97, 'up', True)
        separate, = staff_columns(staff, heads, [], 10)
        self.assertEqual(len(separate), 3)

    def test_piano_dynamics_below_choir(self):
        staves = [dict(rows=[top + i * space for i in range(5)], space=space,
                       x0=10, x1=400, system=0) for top, space in [(10, 12), (170, 10), (310, 10)]]
        marks = [dict(mark='mf', x=80, y=270), dict(mark='p', x=130, y=295)]
        bars = {1: self.bars[0], 2: self.bars[1]}
        result = attach(staves, bars, marks)
        self.assertEqual([(r['staff'], r['placement']) for r in result], [(1, 'below'), (2, 'above')])
        separate = attach(staves, bars, [marks[0], dict(mark='f', x=82, y=152)])
        self.assertEqual([(r['staff'], r['mark']) for r in separate], [(1, 'f'), (2, 'mf')])
        staves[0]['system'] = -1
        result = attach(staves, bars, marks[:1])
        self.assertEqual(result[0]['staff'], 2)

    def test_shared_hairpin_with_scan_jitter(self):
        notes = self.bars[0][0]['notes']
        notes[1]['x'] -= 0.5
        notes.append(dict(x=181, onset=1, length=1, voice=2))
        mark = dict(x=72, x2=184, y=160, mark='diminuendo')
        record, = attach(self.staves, self.bars, [mark])
        self.assertEqual((record['voice'], record['onset'], record['end_onset']), (1, 0, 1))
        notes[-1]['onset'] = 2
        record, = attach(self.staves, self.bars, [mark])
        self.assertEqual((record['voice'], record['end_onset']), (2, 2))

    def test_shared_hairpin_ends_on_a_note(self):
        notes = [dict(x=80, onset=0, length=1, voice=v) for v in (1, 2)]
        notes.append(dict(x=180, onset=1, length=1, voice=2))
        rest = dict(x=180, onset=1, length=1, voice=1)
        bar = dict(notes=notes, rests=[rest])
        mark = dict(x=80, x2=180, y=160, mark='crescendo')
        wedge, = attach(self.staves, {0: [bar]}, [mark])
        self.assertEqual((wedge['voice'], wedge['onset'], wedge['end_onset']), (2, 0, 1))

    def test_shared_downbeat_after_passing_note(self):
        self.staves[0]['barlines'] = [240]
        notes = [dict(x=x, onset=t, length=length, voice=v) for x, t, length, v in
                 [(60, 0, 4, 1), (60, 0, 3, 2), (212, 3, 1, 2)]]
        next_bar = [dict(x=x, onset=0, length=1, voice=v) for x, v in [(274, 1), (273, 2)]]
        bars = {0: [dict(notes=notes), dict(notes=next_bar)]}
        mark = dict(x=60, x2=230, y=80, mark='crescendo')
        wedge, = attach(self.staves, bars, [mark])
        self.assertEqual((wedge['voice'], wedge['end_bar'], wedge['end_onset']), (1, 1, 0))

    def test_level_after_hairpin(self):
        notes = [dict(x=x, voice=1, onset=j, length=1) for j, x in enumerate([60, 115, 160])]
        bars = {0: [dict(notes=notes), dict(notes=[dict(x=214, voice=1, onset=0, length=1)])]}
        marks = [dict(x=60, x2=165, y=160, mark='crescendo'),
                 dict(x=208, y=162, mark='ff')]
        hairpin, level = attach(self.staves, bars, marks)
        self.assertEqual((hairpin['end_bar'], hairpin['end_onset']), (level['bar'], level['onset']))
        self.assertEqual(hairpin['x2'], 165)
        for x2, y in [(145, 162), (165, 75)]:
            with self.subTest(x2=x2, y=y):
                records = attach(self.staves, bars, [dict(marks[0], x2=x2), dict(marks[1], y=y)])
                self.assertEqual((records[0]['end_bar'], records[0]['end_onset']), (0, 2))

    def test_level_after_passing_note_in_other_voice(self):
        notes = [dict(x=x, onset=t, length=length, voice=v) for x, t, length, v in
                 [(60, 0, 3, 1), (60, 0, 2, 2), (160, 2, 1, 2)]]
        bars = {0: [dict(notes=notes), dict(notes=[dict(x=250, voice=1, onset=0, length=1)])]}
        marks = [dict(x=60, x2=180, y=80, mark='diminuendo'), dict(x=260, y=81, mark='mp')]
        wedge, level = attach(self.staves, bars, marks)
        self.assertEqual((wedge['voice'], wedge['end_bar'], wedge['end_onset']), (1, 1, 0))
        self.assertEqual(level['voice'], wedge['voice'])
        marks[0]['x2'] = 150
        wedge, _ = attach(self.staves, bars, marks)
        self.assertEqual((wedge['voice'], wedge['end_bar'], wedge['end_onset']), (2, 0, 2))

    def test_final_hairpin_across_a_voice_split(self):
        from bench.audit_markings import check_exports

        def note(x, voice, onset):
            return dict(x=x, voice=voice, onset=onset, length=1, step='C', octave=4, alter=0, midi=60)

        bars = [dict(clef='G', key=0, notes=[note(140, 1, 1)],
                     rests=[dict(x=100, voice=1, onset=0, length=1)]),
                dict(clef='G', key=0, notes=[note(210, 1, 0), note(210, 2, 0), note(360, 2, 1)])]
        record, = attach(self.staves, {0: bars}, [dict(x=102, x2=380, y=80, mark='crescendo')])
        self.assertEqual((record['bar'], record['onset'], record['voice']), (0, 0, 1))
        self.assertEqual((record['end_bar'], record['end_onset']), (1, 2))
        self.assertEqual(check_exports([bars], {}), {})

    def test_level_between_silent_and_active_staves(self):
        self.staves[0]['system'] = 0
        self.staves[1].update(system=0, rows=self.staves[1].pop('lines'))
        self.bars[0] = [dict(notes=[dict(x=125, onset=0, length=4, rest=True)])]
        marks = [dict(x=80, y=188, mark='ppp')]
        level, = attach(self.staves, self.bars, marks)
        self.assertEqual((level['staff'], level['placement']), (1, 'above'))
        self.staves[1]['system'] = 1
        level, = attach(self.staves, self.bars, marks)
        self.assertEqual(level['staff'], 0)

    def test_full_word_over_two_beats_in_a_scan(self):
        for mark, text, left, onset in [
                ('cresc.', 'crescendo', 165, 2), ('dim.', 'diminuendo', 165, 2),
                ('decresc.', 'Decrescendo', 165, 2), ('cresc.', 'poco cresc.', 165, 3),
                ('cresc.', 'crescendo', 186, 3)]:
            notes = [dict(x=80 + 45 * i, length=1, onset=i, voice=1) for i in range(5)]
            word = dict(mark=mark, text=text, x=left + 45, y=80, box=[left, 72, left + 90, 88])
            result, = attach(self.staves[:1], {0: [dict(notes=notes)]}, [word])
            self.assertEqual((result['onset'], result['text']), (onset, text))

    def test_two_readings_of_a_long_change_on_the_downbeat(self):
        marks = [dict(mark='decresc.', x=133, y=80),
                 dict(mark='decresc.', x=130, y=80, box=[90, 72, 170, 88], text='decresc.')]
        change, = attach(self.staves, self.bars, marks)
        self.assertEqual((change['onset'], change['text']), (0, 'decresc.'))
        self.assertEqual(len(self.bars[0][0]['dynamics']), 1)

    def test_shared_opening_level(self):
        self.staves[0].update(system=0, number=0)
        self.staves[1].update(system=0, number=1, rows=self.staves[1].pop('lines'))
        for y in (194, 199):
            mark = dict(mark='p', x=40, y=y)
            level, = attach(self.staves, self.bars, [mark])
            self.assertEqual((level['staff'], level['placement']), (0, 'below'))

    def test_levels_below_the_choir(self):
        staves = [dict(rows=[100 * i + 10 * j for j in range(5)], x0=10, x1=400,
                       system=i // 4, number=i % 4) for i in range(8)]
        bars = {i: [dict(notes=[dict(x=70, onset=0, length=2)])] for i in range(8)}
        marks = [dict(mark='mf', x=70, y=y) for y in (180, 360, 760)]
        levels = attach(staves, bars, marks)
        self.assertIn((1, 'below'), [(m['staff'], m['placement']) for m in levels])
        # A level above the top staff contradicts the pattern.
        levels = attach(staves, bars, marks + [dict(mark='mp', x=70, y=-40)])
        self.assertIn((2, 'above'), [(m['staff'], m['placement']) for m in levels])

    def test_solo_after_rests_with_a_matching_piano_entry(self):
        staves = [dict(rows=[100 * i + 10 * j for j in range(5)], x0=10, x1=400,
                       barlines=[220], system=0, number=i) for i in range(6)]
        bars = {
            2: [dict(notes=[dict(x=120, onset=0, length=2, rest=True), dict(x=145, onset=2, length=1, rest=True),
                            dict(x=184, onset=3, length=1)]), dict(notes=[dict(x=250, onset=0, length=4)])],
            4: [dict(notes=[dict(x=90, onset=0, length=3), dict(x=150, onset=2, length=2, voice=2)])],
            5: [dict(notes=[dict(x=90, onset=0, length=3), dict(x=190, onset=3, length=1)])],
        }
        marks = [dict(x=195, y=180, mark='ff'), dict(x=190, y=455, mark='ff')]
        result = attach(staves, bars, marks)
        self.assertEqual([(m['staff'], m['bar'], m['onset'], m['voice']) for m in result],
                         [(2, 0, 3, 1), (4, 0, 3, 1)])
        piano, = attach(staves, bars, marks[1:])
        self.assertEqual((piano['onset'], piano['voice']), (2, 2))

    def test_level_during_opening_rest(self):
        bar = dict(rests=[dict(x=100, onset=0, length=2)], notes=[dict(x=164, onset=2, length=2)])
        levels = attach(self.staves, {0: [bar]}, [dict(x=117, y=80, mark='mf'), dict(x=90, y=80, mark='p')])
        self.assertEqual([(m['mark'], m['onset']) for m in levels], [('p', 0), ('mf', 2)])
        bar['notes'][0]['x'] = 145
        level, = attach(self.staves, {0: [bar]}, [dict(x=101, y=80, mark='p')])
        self.assertEqual(level['onset'], 0)

    def test_level_before_opening_quarter_rest(self):
        for i, y in enumerate([80, 220]):
            bar = dict(rests=[dict(x=100, onset=0, length=1)], notes=[dict(x=147, onset=1, length=1)])
            level, = attach(self.staves, {i: [bar]}, [dict(x=83, y=y, mark='mp')])
            self.assertEqual(level['onset'], 1)

    def test_vector_level_before_meter_change(self):
        self.staves[1]['barlines'] = [160]
        bars = [dict(notes=[dict(x=140, onset=3, length=1)]),
                dict(notes=[dict(x=206, onset=0, length=2)])]
        level, = attach(self.staves, {1: bars}, [dict(x=166, y=220, mark='f')])
        self.assertEqual((level['bar'], level['onset']), (1, 0))

    def test_level_on_final_rest_of_a_sequence(self):
        bar = dict(rests=[dict(x=55, onset=0, length=2), dict(x=100, onset=2, length=1)],
                   notes=[dict(x=134, onset=3, length=1)])
        level = dict(x=94, y=80, mark='f')
        result, = attach(self.staves, {0: [bar]}, [level])
        self.assertEqual(result['onset'], 3)
        # Another voice can sound during the rest.
        bar['notes'].append(dict(x=55, onset=0, length=4, voice=2))
        result, = attach(self.staves, {0: [bar]}, [level])
        self.assertEqual(result['onset'], 2)

    def test_level_after_two_half_rests(self):
        bar = dict(rests=[dict(x=50, onset=0, length=2), dict(x=105, onset=2, length=2)],
                   notes=[dict(x=153, onset=4, length=2)])
        level, = attach(self.staves, {0: [bar]}, [dict(x=128, y=80, mark='mf')])
        self.assertEqual(level['onset'], 4)

    def test_level_above_barline_before_a_downbeat(self):
        self.staves[0]['barlines'] = [160]
        bars = [dict(notes=[dict(x=110, onset=2, length=2)]),
                dict(notes=[dict(x=207, onset=0, length=2)])]
        level, = attach(self.staves, {0: bars}, [dict(x=154, y=80, mark='f')])
        self.assertEqual((level['bar'], level['onset']), (1, 0))
        # Keep a level over the last note in the first bar.
        bars[0]['notes'][0]['x'] = 149
        level, = attach(self.staves, {0: bars}, [dict(x=154, y=80, mark='f')])
        self.assertEqual((level['bar'], level['onset']), (0, 2))

    def test_level_over_rest_before_entry(self):
        self.staves[0].update(barlines=[240], rest_x=[220])
        bars = self.bars[0]
        bars[0]['rests'] = [dict(x=220, onset=2, length=1)]
        level, = attach(self.staves, self.bars, [dict(x=221, y=84, mark='pp')])
        self.assertEqual((level['bar'], level['onset']), (1, 0))
        bars[0]['notes'].append(dict(x=230, onset=3, length=1))
        level, = attach(self.staves, self.bars, [dict(x=229, y=84, mark='pp')])
        self.assertEqual((level['bar'], level['onset']), (0, 3))

    def test_rows_between_systems_with_added_margin(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * i for i in range(5)],
                       system=j, number=0, top=top, bottom=bottom)
                  for j, (y, top, bottom) in enumerate([(100, 0, 180), (290, 260, 400)])]
        marks = [dict(x=x, y=y, mark=level) for y in (80, 175)
                 for x, level in [(80, 'p'), (180, 'mf')]]
        records = attach(staves, self.bars, marks)
        self.assertEqual([(m['staff'], m['placement']) for m in records],
                         [(0, 'above'), (0, 'above'), (1, 'above'), (1, 'above')])
        records = attach(staves, self.bars, marks[2:])
        self.assertEqual([m['staff'] for m in records], [0, 0])
        wedge = dict(x=80, x2=180, y=175, mark='crescendo')
        record, = attach(staves, self.bars, [wedge])
        self.assertEqual((record['staff'], record['placement']), (0, 'below'))
        _, record = attach(staves, self.bars, [marks[0], wedge])
        self.assertEqual((record['staff'], record['placement']), (1, 'above'))

    def test_wedge_between_systems_at_a_single_matching_barline(self):
        staves = [dict(x0=10, x1=400, rows=[y + 10 * n for n in range(5)], system=i,
                       number=0, top=top, bottom=bottom, barlines=[edge])
                  for i, (y, top, bottom, edge) in enumerate([(100, 0, 180, 170), (270, 260, 400, 260)])]
        bars = {}
        for i, x in enumerate((60, 115)):
            notes = [dict(x=x, onset=0, voice=1, length=1), dict(x=x+5, onset=0, voice=2, length=1),
                     dict(x=220, onset=1, voice=1, length=1), dict(x=221, onset=1, voice=2, length=1)]
            bars[i] = [dict(notes=notes), dict(notes=[dict(x=310, onset=0, voice=v, length=2) for v in (1, 2)])]
        wedge = dict(x=135, x2=254, y=165, mark='diminuendo')
        result, = attach(staves, bars, [wedge])
        self.assertEqual((result['staff'], result['placement'], result['voice'], result['end_bar']), (1, 'above', 1, 1))
        staves[0]['barlines'] = [260]
        result, = attach(staves, bars, [wedge])
        self.assertEqual(result['staff'], 0)

    def test_wedge_over_last_note(self):
        bar = dict(notes=[dict(x=100, onset=1, length=1), dict(x=160, onset=2, length=2)])
        mark = dict(x=128, x2=191, y=85, mark='crescendo')
        result, = attach(self.staves, {0: [bar]}, [mark])
        self.assertEqual((result['onset'], result['end_onset']), (2, 4))

    def test_short_choir_wedge_before_a_shared_level(self):
        staves = [dict(x0=10, x1=400, rows=[100 + 120 * i + 10 * j for j in range(5)],
                       system=0, number=i) for i in range(4)]
        bars = {i: [dict(notes=[dict(x=x, onset=t, length=1, voice=1)
                                for t, x in enumerate((80, 114, 148, 182))])] for i in range(4)}
        marks = [dict(x=148, y=80 + 120 * i, mark='f') for i in range(4)]
        marks += [dict(x=53, x2=98, y=80, mark='crescendo')]
        marks += [dict(x=55, x2=134, y=80 + 120 * i, mark='crescendo') for i in range(1, 4)]
        for count, onset in ((7, 1), (8, 2)):
            result = attach(staves, bars, marks[:count])
            tip = next(m for m in result if m['staff'] == 0 and m['mark'] == 'crescendo')
            self.assertEqual(tip['end_onset'], onset)

    def test_choir_and_piano_wedges_end_on_the_lower_piano_attack(self):
        staves = [dict(x0=10, x1=400, rows=[100 + 120 * i + 10 * j for j in range(5)],
                       system=0, number=i) for i in range(6)]
        bars = {i: [dict(notes=[dict(x=80, onset=0, length=4, voice=1)]),
                    dict(notes=[dict(x=200, onset=0, length=2, voice=1),
                                dict(x=290, onset=2, length=2, voice=1)])] for i in range(6)}
        bars[4][1] = dict(notes=[dict(x=200, onset=0, length=4, voice=1)])
        marks = [dict(x=80, x2=255, y=y, mark='diminuendo') for y in (80, 659)]
        marks += [dict(x=290, y=y, mark='p') for y in (80, 200, 664)]
        marks[1]['staff'] = 4
        marks[-1]['staff'] = 5
        for count, onset in ((4, 0), (5, 2)):
            result = attach(staves, bars, marks[:count])
            tip = next(m for m in result if m['staff'] == 4 and m['mark'] == 'diminuendo')
            self.assertEqual((tip['end_bar'], tip['end_onset']), (1, onset))

    def test_final_wedge_above_two_quarter_notes(self):
        for voices, onset in (([1], 3), ([1, 2], 4)):
            bars = [dict(notes=[dict(x=80, onset=0, length=4, voice=1)]),
                    dict(notes=[dict(x=210, onset=0, length=3, voice=1)] +
                               [dict(x=305, onset=3, length=1, voice=v) for v in voices])]
            mark = dict(x=80, x2=365, y=80, mark='diminuendo')
            tip, = attach(self.staves, {0: bars}, [mark])
            self.assertEqual((tip['end_bar'], tip['end_onset']), (1, onset))

    def test_long_wedge_to_final_release(self):
        bars = [dict(notes=[dict(x=60, onset=0, length=4)]),
                dict(notes=[dict(x=210, onset=0, length=3), dict(x=328, onset=3, length=1)])]
        mark = dict(x=60, x2=376, y=85, mark='diminuendo')
        result, = attach(self.staves, {0: bars}, [mark])
        self.assertEqual((result['end_bar'], result['end_onset']), (1, 4))

    def test_wedge_above_a_held_lower_voice(self):
        notes = [dict(x=60, voice=1, onset=0, length=1), dict(x=102, voice=1, onset=1, length=3),
                 dict(x=60, voice=2, onset=0, length=4)]
        bars = [dict(notes=notes), dict(notes=[dict(x=205, voice=1, onset=0, length=1)])]
        result, = attach(self.staves, {0: bars}, [dict(x=84, x2=205, y=85, mark='diminuendo')])
        self.assertEqual((result['onset'], result['end_bar'], result['end_onset']), (0, 1, 0))

    def test_long_wedge_before_dashed_barline(self):
        self.staves[0]['barlines'] = [135, 300]
        bars = [dict(notes=[dict(x=90, onset=0, length=4)]),
                dict(notes=[dict(x=158, onset=0, length=3), dict(x=238, onset=3, length=1)]),
                dict(notes=[dict(x=334, onset=0, length=1)])]
        wedge = dict(x=90, x2=275, y=80, mark='crescendo')
        record, = attach(self.staves, {0: bars}, [wedge])
        self.assertEqual(record['end_bar'], 1)
        self.staves[0]['dashed_barlines'] = [300]
        record, = attach(self.staves, {0: bars}, [wedge])
        self.assertEqual((record['end_bar'], record['end_onset']), (2, 0))

    def test_swell_across_the_downbeat(self):
        self.staves[0]['barlines'] = [140, 265]
        bars = [dict(notes=[dict(x=70, onset=0, length=2)]),
                dict(notes=[dict(x=165, onset=0, length=3), dict(x=200, onset=3, length=1)]),
                dict(notes=[dict(x=285, onset=0, length=2), dict(x=345, onset=2, length=2)])]
        rise = dict(x=70, x2=225, y=75, mark='crescendo')
        fall = dict(x=310, x2=345, y=75, mark='diminuendo')
        result = attach(self.staves, {0: bars}, [rise, fall])
        self.assertEqual((result[0]['end_bar'], result[0]['end_onset']), (1, 3))
        peak = dict(x=287, y=75, mark='ff')
        result = attach(self.staves, {0: bars}, [rise, peak, fall])
        self.assertEqual((result[0]['end_bar'], result[0]['end_onset']), (2, 0))

    def test_final_wedge(self):
        marks = [dict(x=260, x2=398, y=85, mark='diminuendo')]
        record, = attach(self.staves, self.bars, marks)
        self.assertEqual((record['bar'], record['onset'], record['end_onset']), (1, 0, 2))

    def test_final_barline_before_courtesy_meter(self):
        self.staves[0]['barlines'] = [200, 337]
        bars = [dict(notes=[dict(x=80, onset=0, length=4)]),
                dict(notes=[dict(x=240, onset=0, length=3), dict(x=300, onset=3, length=1)])]
        wedge = dict(x=80, x2=334, y=80, mark='crescendo')
        record, = attach(self.staves, {0: bars}, [wedge])
        self.assertEqual((record['end_bar'], record['end_onset']), (1, 4))

    def test_assigned_text(self):
        symbol = dict(x=95, y=-20, mark='allegro', text='Allegro')
        self.assertIsNone(_staff(self.staves, symbol))
        self.assertEqual(_staff(self.staves, dict(symbol, staff=0)), (0, 'above', 10))

    def test_opening_tempo_before_staff(self):
        symbol = dict(x=-35, y=-100, mark='allegro', text='Allegro', staff=0, opening=True, target_x=10)
        self.assertEqual(_staff(self.staves, symbol), (0, 'above', 10))
        self.assertIsNone(_staff(self.staves, dict(symbol, target_x=-35)))
        self.assertIsNone(_staff(self.staves, dict(symbol, opening=False, y=60)))
        self.assertIsNone(_staff(self.staves, dict(symbol, staff=1, y=200)))

    def test_dynamic_after_repeat_instruction(self):
        repeat = dict(x=475, y=177, mark='repeat', staff=0, target_x=400,
                      text='Repeat the hymn,', box=[410, 170, 540, 184])
        marks = [dict(x=550, y=176, mark='f'), dict(x=552, y=189, mark='mp'),
                 dict(x=570, y=178, mark='p'), dict(x=551, y=176, mark='ff')]
        link_repeats(marks, [repeat])
        self.assertEqual(_staff(self.staves, repeat), (0, 'below', 10))
        record, = attach(self.staves, self.bars, marks)
        self.assertEqual((record['mark'], record['x'], record['y']), ('f', 550, 176))
        self.assertEqual((record['staff'], record['bar'], record['voice'], record['onset']), (0, 1, 2, 2))
        self.assertEqual(self.bars[0][1]['dynamics'][0]['onset'], 2)

    def test_invalid_marks(self):
        self.assertEqual(attach(self.staves, self.bars, [
            dict(x=500, y=155, mark='pp'), dict(x=180, y=900, mark='f'),
            dict(x=180, y=155, mark='other'), dict(x=100, y=150, mark='crescendo', x2=90),
        ]), [])
        self.assertEqual(attach(self.staves, {}, [dict(x=100, y=150, mark='p')]), [])


if __name__ == '__main__':
    unittest.main()
