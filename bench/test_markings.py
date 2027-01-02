"""Check the relation between printed markings and score events."""
import unittest
from fractions import Fraction

from scorereader.markings import attach, unison_voice, update_notes


class MarkingsTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(x0=10, x1=300, rows=[100, 110, 120, 130, 140])]
        self.notes = [dict(x=x, onset=on, length=1, voice=v, midi=midi) for x, on, v, midi in (
            (55, 0, 1, 64), (55, 0, 2, 60), (95, Fraction(2, 3), 1, 62), (155, 2, 1, 67))]
        self.bar = dict(notes=self.notes, rests=[dict(x=220, onset=3, length=1, voice=1)])

    def test_offset_fermata_below_the_second_staff(self):
        staves = [dict(lines=list(range(y, y + 21, 5)), x0=10, x1=200, system=0) for y in (100, 190)]
        above = dict(mark='fermata', x=100, y=80, placement='above')
        below = dict(mark='fermata', x=85, y=235, placement='below', fermata_inverted=True)

        def holds(x, upper=(above,)):
            bars = {i: [dict(notes=[dict(x=pos, voice=i + 1, onset=j, length=1)
                                    for j, pos in enumerate((x, 100))])] for i in range(2)}
            return [(m['staff'], m['onset'], m['voice'], m['x']) for m in attach(staves, bars, [below, *upper])]

        self.assertEqual(holds(72), [(0, 1, 1, 100), (1, 1, 2, 85)])
        self.assertEqual(holds(84)[1], (1, 0, 2, 85))
        earlier = dict(above, x=72)
        for pair in ((earlier, above), (above, earlier)):
            self.assertEqual(holds(72, pair), [(0, 0, 1, 72), (0, 1, 1, 100)])
        staves[1]['system'] = 1
        self.assertEqual(holds(72), [(0, 1, 1, 100)])

    def test_expression_follows_the_printed_side_of_a_chord(self):
        for mark, y, voice in (('legato', 80, 1), ('legato', 155, 2), ('sostenuto', 80, 1)):
            with self.subTest(mark=mark, y=y):
                self.notes[0]['x'] = 56
                x = 55 if voice == 1 else 56
                record, = attach(self.staves, {0: [self.bar]}, [dict(mark=mark, x=x, y=y)])
                self.assertEqual((record['voice'], record['onset']), (voice, 0))

    def test_legato_keeps_a_separate_lower_entry(self):
        self.notes[1].update(onset=1, x=140)
        record, = attach(self.staves, {0: [self.bar]}, [dict(mark='legato', x=140, y=80)])
        self.assertEqual((record['voice'], record['onset']), (2, 1))

    def test_single_melody_after_a_unison_cue(self):
        cue = dict(mark='unison', x=107, y=85, staff=0)
        first = [dict(voice=v, onset=0, length=2, midi=64, x=105) for v in (1, 2)]
        tune = [dict(voice=2, onset=i, length=1, midi=65 - i, x=171 + 37 * i) for i in (0, 1)]
        last = dict(voice=2, onset=0, length=2, midi=67, x=253)
        bars = {0: [dict(notes=first), dict(notes=tune), dict(notes=[last])]}
        copy = dict(tune[0])
        unison_voice(self.staves, bars, [cue, dict(mark='divisi', x=240, y=84, staff=0)])
        update_notes([(tune[0], copy)])
        self.assertEqual([n['voice'] for n in first + tune + [copy, last]], [1, 2, 1, 1, 1, 2])

    def test_keep_separate_voices_and_rests_after_a_cue(self):
        cue = dict(mark='unison', x=107, y=85, staff=0)
        first = [dict(voice=v, onset=0, length=2, midi=64, x=105) for v in (1, 2)]
        melody = dict(voice=2, onset=0, length=2, midi=67, x=211)
        for other, bar in [(dict(first[1], midi=62), dict(notes=[melody])),
                           (first[1], dict(notes=[melody], rests=[dict(voice=1, length=2)])),
                           (first[1], dict(notes=[melody, dict(melody, midi=72)])),
                           (first[1], dict(notes=[dict(melody, tie_stop=True)]))]:
            unison_voice(self.staves, {0: [dict(notes=[first[0], other]), bar]}, [cue])
            self.assertEqual(bar['notes'][0]['voice'], 2)

    def test_voices_and_rests(self):
        records = attach(self.staves, {0: [self.bar]}, [
            dict(x=55, y=82, mark='turn'), dict(x=55, y=152, mark='accent'),
            dict(x=55, y=153, mark='accent'), dict(x=85, y=94, mark='breath-mark'),
            dict(x=220, y=95, mark='fermata'), dict(x=220, y=95, mark='staccato'),
        ])
        self.assertEqual(len(records), 4)
        self.assertEqual(self.notes[0]['ornaments'], ['turn'])
        self.assertEqual(self.notes[0]['articulations'], ['breath-mark'])
        self.assertEqual(self.notes[1]['articulations'], ['accent'])
        self.assertTrue(self.bar['rests'][0]['fermata'])
        report = {}
        update_notes([(self.notes[1], report)])
        self.assertEqual(report, {'articulations': ['accent'], 'mark_placement': {'accent': 'below'}})

    def test_pause_after_a_displaced_chord(self):
        for mark, side, shift, voice in [('breath-mark', 80, 5, 1), ('caesura', 155, -5, 2)]:
            notes = [dict(x=55, onset=0, length=3, voice=1), dict(x=55 + shift, onset=0, length=3, voice=2)]
            pause = dict(mark=mark, x=85, y=side)
            record, = attach(self.staves, {0: [dict(notes=notes)]}, [pause])
            self.assertEqual(record['voice'], voice)
            self.assertEqual(notes[voice - 1]['articulations'], [mark])

    def test_scanned_breath_after_a_shifted_chord_or_unison(self):
        vector = [dict(x0=10, x1=300, lines=self.staves[0]['rows'])]
        for shift, length, pitch, voice in [(7, 3, 72, 1), (17, 4, 60, 1), (17, 4, 62, 2),
                                             (17, 2, 60, 2), (19, 4, 60, 2)]:
            for staves in (self.staves, vector):
                with self.subTest(shift=shift, length=length, pitch=pitch, scan=staves is self.staves):
                    notes = [dict(x=55, onset=0, length=length, voice=1, midi=pitch),
                             dict(x=55 + shift, onset=0, length=length, voice=2, midi=60)]
                    pause = dict(mark='breath-mark', x=90, y=85, staff=0, target_x=55 + shift)
                    record, = attach(staves, {0: [dict(notes=notes)]}, [pause])
                    self.assertEqual(record['voice'], voice if staves is self.staves else 2)

    def test_scanned_articulation_between_the_note_and_middle_line(self):
        for mark in ('staccato', 'tenuto', 'accent'):
            for place, y, side in ((-4, 125, 'above'), (4, 115, 'below')):
                with self.subTest(mark=mark, place=place):
                    note = dict(x=91, onset=0, length=1, voice=1, place=place)
                    symbol = dict(mark=mark, x=91, y=y, staff=0, target_x=91)
                    record, = attach(self.staves, {0: [dict(notes=[note])]}, [symbol])
                    self.assertEqual(record['placement'], side)
                    self.assertEqual(note['mark_placement'], {mark: side})

    def test_articulation_with_a_chord_or_explicit_placement(self):
        low = dict(x=91, onset=0, length=1, voice=1, place=-4)
        high = dict(low, voice=2, place=4)
        symbol = dict(mark='tenuto', x=91, y=125, staff=0, target_x=91)
        for staves, notes, mark in (
                (self.staves, [low, high], symbol),
                (self.staves, [low], dict(symbol, placement='below')),
                ([dict(lines=self.staves[0]['rows'], x0=10, x1=300)], [low], symbol)):
            record, = attach(staves, {0: [dict(notes=[dict(n) for n in notes])]}, [mark])
            self.assertEqual(record['placement'], 'below')

    def test_accent_over_a_slur(self):
        # The lower voice holds the chord while the upper voice sings two notes.
        notes = [dict(x=55, onset=0, length=1, voice=1), dict(x=56, onset=0, length=2, voice=2),
                 dict(x=110, onset=1, length=1, voice=1)]
        marks = [dict(mark='accent', x=78, y=85), dict(mark='accent', x=140, y=85),
                 dict(mark='staccato', x=79, y=85)]
        record, = attach(self.staves, {0: [dict(notes=notes)]}, marks)
        self.assertEqual((record['voice'], record['onset']), (1, 0))
        self.assertEqual(notes[0]['articulations'], ['accent'])

    def test_fermata_on_a_rest_between_chords(self):
        from scorereader.vector import _held_rests
        from bench.audit_markings import check_exports

        notes = [dict(x=x, voice=v, onset=Fraction(t), length=Fraction(1), step=step, octave=4, alter=0, midi=67 if v == 1 else 60)
                 for x, t in [(50, 0), (180, 1)] for v, step in [(1, 'G'), (2, 'C')]]
        rests = _held_rests(notes, [20, 210], {110: Fraction(1), 240: Fraction(2)}, 10)
        self.assertEqual([n['onset'] for n in notes], [0, 0, 2, 2])
        self.assertEqual(len(rests), 1)
        bar = dict(notes=notes, rests=rests, clef='G', key=0)
        marks = attach(self.staves, {0: [bar]}, [dict(x=110, y=90, mark='fermata')])
        self.assertEqual(marks[0]['onset'], 1)
        self.assertTrue(rests[0]['fermata'])
        self.assertEqual(check_exports([[bar]], {}), {})

    def test_separate_voices_and_staves(self):
        staves = self.staves + [dict(x0=10, x1=300, rows=[240, 250, 260, 270, 280])]
        bass = dict(notes=[dict(x=155, onset=0, length=1, voice=1), dict(x=260, onset=1, length=1, voice=1)])
        self.notes[1]['x'] = 69
        records = attach(staves, {0: [self.bar], 1: [bass]}, [
            dict(x=55, y=85, mark='fermata'), dict(x=55, y=160, mark='fermata'),
            dict(x=155, y=90, mark='accent'), dict(x=155, y=187, mark='accent'),
            dict(x=260, y=180, mark='accent'),
        ])
        self.assertTrue(all(n['fermata'] for n in self.notes[:2]))
        self.assertEqual([r['staff'] for r in records if r['mark'] == 'accent'], [0, 1, 1])

    def test_navigation_caption(self):
        marks = [dict(x=99, y=84, mark='coda', text='Coda'), dict(x=55, y=84, mark='coda')]
        record, = attach(self.staves, {0: [self.bar]}, marks)
        self.assertEqual(record['x'], 55)
        self.assertEqual(len(self.bar['markings']), 1)

    def test_printed_fermata_positions(self):
        from scorereader.markings import scan_holds

        self.notes[0].update(fermata=True)
        self.notes[1].update(fermata=True)
        holds = [dict(x=55, top=70, bottom=86, dome=True), dict(x=220, top=85, bottom=95, dome=True)]
        found = scan_holds(self.staves, {0: [self.bar]}, holds, {0: holds[:1]})
        self.assertEqual([(r['x'], r['y'], r['onset']) for r in found], [(55, 78, 0), (220, 90, 3)])
        self.assertTrue(self.bar['rests'][0]['fermata'])

    def test_double_breath_before_a_new_system(self):
        from bench.audit_markings import check_exports
        from bench.test_abc_roundtrip import _note
        from scorereader.abc_export import to_abc

        staves = [dict(self.staves[0], system=0, number=0),
                  dict(self.staves[0], rows=[250, 260, 270, 280, 290], system=1, number=0)]
        bars = [dict(notes=[_note(0, 1, 1, 'C', 4, x=x)], clef='G', key=0) for x in (260, 95)]
        records = attach(staves, {0: bars[:1], 1: bars[1:]},
                         [dict(x=x, y=235, mark='breath-mark') for x in (53, 60, 60)])
        self.assertEqual([r['staff'] for r in records], [0, 0])
        self.assertNotIn('articulations', bars[1]['notes'][0])
        self.assertIn('!breath!!breath!C', to_abc([bars]))
        self.assertEqual(check_exports([bars], {}), {})

    def test_parentheses_on_one_of_two_breath_marks(self):
        from bench.audit_markings import check_exports, check_split
        from bench.test_abc_roundtrip import _note
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml

        for shape in ('breath-mark', 'breath-mark-upbow'):
            with self.subTest(shape=shape):
                note = _note(1, 1, 1, 'G', 4, x=85)
                bars = [dict(notes=[_note(0, 1, 1, 'C', 4, x=55), note], clef='G', key=0)]
                comma = dict(mark='breath-mark', staff=0, x=115, y=95, target_x=85)
                vee = dict(comma, shape='upbow', x=132, y=88)
                (comma if shape == 'breath-mark' else vee)['parentheses'] = True
                records = attach(self.staves, {0: bars}, [vee, comma])
                self.assertEqual([m.get('shape') for m in records if m.get('parentheses')],
                                 [None] if shape == 'breath-mark' else ['upbow'])
                self.assertEqual(note['mark_parentheses'], [shape])
                xml, abc = musicxml([bars]), to_abc([bars])
                self.assertEqual(xml.count('<breath-mark'), 2)
                self.assertIn(f'print-object="no">parenthesized {shape}</other-notation>', xml)
                self.assertEqual(abc.count('!breath!'), 2)
                self.assertIn(f'[r:"paren 2 {shape}"]', abc)
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})

    def test_a_comma_and_a_v_on_the_same_note(self):
        from bench.audit_markings import check_exports
        from bench.test_abc_roundtrip import _note
        from scorereader.abc_export import to_abc

        bars = [dict(notes=[_note(0, 2, 1, 'C', 4, x=85)], clef='G', key=0)]
        comma = dict(mark='breath-mark', staff=0, x=115, y=95, target_x=85)
        vee = dict(comma, shape='upbow', x=132, y=88)
        records = attach(self.staves, {0: bars}, [vee, comma, comma.copy()])
        self.assertEqual([m.get('shape') for m in records], ['upbow', None])
        abc = to_abc([bars])
        self.assertEqual(abc.count('!breath!'), 2)
        self.assertIn('[r:"upbow1"]', abc)
        self.assertEqual(check_exports([bars], {}), {})

    def test_breath_mark_in_the_right_margin(self):
        note = dict(x=284, onset=3, length=1, voice=1)
        bars = {0: [dict(notes=[note])]}
        mark = dict(mark='breath-mark', x=333, y=90, staff=0)
        self.assertEqual(attach(self.staves, bars, [mark]), [])
        record, = attach(self.staves, bars, [dict(mark, target_x=284)])
        self.assertEqual((record['x'], record['staff'], record['onset']), (333, 0, 3))
        self.assertEqual(note['articulations'], ['breath-mark'])

    def test_breath_after_a_long_note(self):
        bar = dict(notes=[dict(x=60, onset=0, length=4), dict(x=210, onset=4, length=1)])
        result = attach(self.staves, {0: [bar]}, [dict(x=198, y=91, mark='breath-mark')])
        self.assertEqual(result[0]['onset'], 0)
        self.assertEqual(bar['notes'][0]['articulations'], ['breath-mark'])

    def test_tempo_over_an_upper_rest_and_a_lower_note(self):
        bar = dict(notes=self.notes[1:], rests=[dict(onset=0, length=1, voice=1)])
        direction = dict(mark='slower', x=100, target_x=20, y=81, text='SLOWER BY 1/3')
        mark, = attach(self.staves, {0: [bar]}, [direction])
        self.assertEqual((mark['voice'], mark['onset']), (1, 0))
        self.assertEqual(self.notes[1]['voice'], 2)
        bar['rests'].clear()
        mark, = attach(self.staves, {0: [bar]}, [direction])
        self.assertEqual((mark['voice'], mark['onset']), (2, 0))

    def test_slow_over_the_first_step_after_recitation(self):
        notes = [dict(x=30 + j * 44, onset=j, length=1, voice=1, midi=m)
                 for j, m in enumerate([67, 67, 67, 65, 67])]
        slow = dict(mark='slow', x=149, target_x=139, y=85, staff=0, text='Slow', box=[129, 80, 169, 90])

        def read():
            mark, = attach(self.staves, {0: [dict(notes=notes)]}, [slow])
            return mark['onset']

        self.assertEqual(read(), 3)
        notes[0]['midi'] = 69
        self.assertEqual(read(), 2)
        notes[0]['midi'] = 67
        notes[3]['midi'] = 67
        self.assertEqual(read(), 2)
        notes[3]['midi'] = 65
        notes[3]['x'] = 185
        self.assertEqual(read(), 2)

    def test_opening_tempo_above_a_large_gap(self):
        mark = dict(x=56, y=-120, text='Andante', mark='andante', staff=0)
        self.assertEqual(attach(self.staves, {0: [self.bar]}, [mark]), [])
        result = attach(self.staves, {0: [self.bar]}, [dict(mark, opening=True)])
        self.assertEqual(result[0]['onset'], 0)

    def test_directions(self):
        records = attach(self.staves, {0: [self.bar]}, [
            dict(x=97, y=82, mark='ritardando', text='rit.'), dict(x=302, y=80, mark='fine'),
            dict(x=55, y=90, mark='unknown'),
        ])
        self.assertEqual(len(records), 2)
        self.assertEqual(self.bar['markings'][0]['onset'], Fraction(2, 3))
        self.assertEqual(self.bar['markings'][0]['text'], 'rit.')
        self.assertEqual(self.bar['markings'][1]['onset'], 3)


if __name__ == '__main__':
    unittest.main()
