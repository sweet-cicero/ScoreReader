"""Test the staff, voice and onset of printed tempo changes."""
import unittest

from scorereader import expression, markings


def _staff(top, system=0, number=0):
    return dict(lines=[top + j * 10 for j in range(5)], x0=0, x1=400, number=number, system=system)


def _note(x, onset=0, length=1, voice=1, **fields):
    return dict(x=x, onset=onset, length=length, voice=voice, **fields)


def _change(x, y=65, staff=0, mark='ritardando', text='rit.', left=None):
    return dict(mark=mark, text=text, staff=staff, x=x, y=y, target_x=x if left is None else left)


class TempoChangeTest(unittest.TestCase):
    def test_tempo_above_the_start_of_a_hairpin(self):
        staff = dict(rows=[100, 110, 120, 130, 140], x0=0, x1=400)
        hairpin = dict(mark='crescendo', x=180, x2=320, y=85)
        tempo = dict(mark='a-little-faster', text='a little faster', x=185, y=66, staff=0,
                     box=[132, 57, 238, 75], target_x=142)
        for symbol, expected in [(hairpin, 2), (dict(hairpin, x=209), 0), (dict(hairpin, y=55), 0),
                                 (dict(hairpin, y=154), 0), (dict(hairpin, x2=185), 0)]:
            change = tempo.copy()
            expression._tempo_targets([staff], [change], [symbol])
            bars = [dict(notes=[_note(121, 0, 2), _note(176, 2, 2)])]
            event, = markings.attach([staff], {0: bars}, [change])
            self.assertEqual(event['onset'], expected)
        expression._tempo_targets([dict(staff, barlines=[162])], [tempo], [hairpin])
        self.assertEqual(tempo['target_x'], 142)

    def test_between_systems(self):
        word = dict(text='rit.', x0=83, x1=103, top=162, bottom=178)
        staves = [_staff(100), _staff(205, system=1)]
        mark, = expression.vector([word], staves)
        self.assertEqual(mark['staff'], 1)
        staves[1] = _staff(205, number=1)
        mark, = expression.vector([word], staves)
        self.assertEqual(mark['staff'], 0)

    def test_ritardando_at_a_scan_strip_boundary(self):
        def read(gap=80, entry=1.5, bottom=182, length=.5):
            current = dict(rows=[100, 110, 120, 130, 140], x0=0, x1=400, system=0, number=1, bottom=bottom)
            top = 182 + gap
            upper = dict(rows=[top + 32 + i * 10 for i in range(5)], x0=0, x1=400, system=1, number=0, top=top)
            lower = dict(upper, number=1, rows=[y + 100 for y in upper['rows']])
            word = dict(_change(150, 172), box=[139, 165, 161, 180])
            bars = {0: [dict(notes=[_note(166, 5)])],
                    1: [dict(notes=[_note(137, 1.5, length), _note(168, 2, 1.5)])],
                    2: [dict(notes=[_note(169, 2, entry)])]}
            result, = markings.attach([current, upper, lower], bars, [word])
            return result['staff'], result['placement'], result['onset']

        self.assertEqual(read(), (1, 'above', 2))
        self.assertEqual(read(gap=120), (1, 'above', 2))
        self.assertEqual(read(bottom=203), (0, 'below', 5))
        self.assertEqual(read(entry=1), (0, 'below', 5))
        self.assertEqual(read(length=.25), (0, 'below', 5))

    def test_below_a_shared_chord(self):
        notes = [_note(98), _note(105, voice=2)]
        record, = markings.attach([_staff(100)], {0: [dict(notes=notes)]}, [_change(105, 160)])
        self.assertEqual((record['voice'], record['placement']), (1, 'below'))

    def test_change_over_the_meter(self):
        staff = dict(_staff(100), barlines=[0, 120, 400])
        bars = [dict(notes=[_note(85, 2, 2)]), dict(notes=[_note(165)])]
        record, = markings.attach([staff], {0: bars}, [_change(117)])
        self.assertEqual((record['bar'], record['onset']), (1, 0))
        # A notehead under a direction before the barline takes precedence.
        record, = markings.attach([staff], {0: bars}, [_change(89)])
        self.assertEqual((record['bar'], record['onset']), (0, 2))

    def test_broaden_starts_on_a_pickup(self):
        staff = dict(_staff(100), barlines=[0, 140, 400])
        bars = [dict(notes=[_note(84, 0, 0.5), _note(119, 0.5, 0.5)]), dict(notes=[_note(160)])]
        word = dict(text='broaden', x0=114, x1=166, top=70, bottom=84)
        change, = expression.vector([word], [staff])
        record, = markings.attach([staff], {0: bars}, [change])
        self.assertEqual((record['mark'], record['bar'], record['onset']), ('broaden', 0, 0.5))

    def test_scanned_change_over_a_new_meter(self):
        staff = dict(rows=[100, 110, 120, 130, 140], x0=0, x1=400, barlines=[120])
        for left, expected in [(116, (1, 0)), (86, (0, 2))]:
            with self.subTest(left=left):
                bars = [dict(notes=[_note(103, 2)]), dict(time=(4, 4, None), notes=[_note(164, 0, 1.5)])]
                word = dict(text='Rit.', x0=left, x1=left + 36, top=74, bottom=89)
                change, = expression.vector([word], [staff])
                record, = markings.attach([staff], {0: bars}, [change])
                self.assertEqual((record['bar'], record['onset']), expected)
                self.assertEqual((record['voice'], record['x']), (1, left + 18))

    def test_scanned_change_stays_with_a_pickup_before_a_new_meter(self):
        staff = dict(rows=[100, 110, 120, 130, 140], x0=0, x1=400, barlines=[120, 150])
        bars = [dict(notes=[_note(103, 2)]), dict(notes=[_note(135)]),
                dict(time=(4, 4, None), notes=[_note(176)])]
        record, = markings.attach([staff], {0: bars}, [_change(134, left=126)])
        self.assertEqual((record['bar'], record['onset']), (1, 0))

    def test_return_after_a_held_note(self):
        notes = [_note(70, length=2), _note(110, 2), _note(146, 3)]
        change = _change(143, mark='a-tempo', text='(a tempo)', left=130)
        record, = markings.attach([_staff(100)], {0: [dict(notes=notes)]}, [change])
        self.assertEqual(record['onset'], 2)

    def test_first_sung_note_after_a_rest(self):
        bar = dict(notes=[_note(118, 1)], rests=[_note(87)])
        record, = markings.attach([_staff(100)], {0: [bar]}, [_change(102)])
        self.assertEqual(record['onset'], 1)

    def test_change_over_a_tied_syllable(self):
        notes = [_note(90, length=2, tie_start=True, lyrics=[(1, 'us', 'single')]),
                 _note(135, 2, tie_stop=True)]
        record, = markings.attach([_staff(100)], {0: [dict(notes=notes)]}, [_change(118)])
        self.assertEqual(record['onset'], 0)

    def test_shared_time_during_a_sustained_note(self):
        staves = [_staff(100), _staff(240, number=1)]
        bars = {0: [dict(notes=[_note(72, length=4)])],
                1: [dict(notes=[_note(72, length=2), _note(128, 2, 2)])]}
        marks = [_change(126), _change(128, 201, 1)]
        records = markings.attach(staves, bars, marks)
        self.assertEqual([(m['staff'], m['onset']) for m in records], [(0, 2), (1, 2)])
        self.assertEqual(bars[0][0]['notes'][0]['length'], 4)
        staves[1]['system'] = 1
        records = markings.attach(staves, bars, marks)
        self.assertEqual([m['onset'] for m in records], [0, 2])

    def test_below_a_separate_entry(self):
        notes = [_note(82, length=2), _note(82, voice=2), _note(113, 1, voice=2)]
        record, = markings.attach([_staff(100)], {0: [dict(notes=notes)]}, [_change(113, 160)])
        self.assertEqual((record['voice'], record['onset'], record['placement']), (2, 1, 'below'))

    def test_ignore_bad_staff_numbers(self):
        marks = [_change(105), _change(100, staff=-1), _change(105, staff=1), _change(107, staff=None)]
        record, = markings.attach([_staff(100)], {0: [dict(notes=[_note(105)])]}, marks)
        self.assertEqual(record['staff'], 0)

    def test_between_eighth_note_groups(self):
        notes = [_note(60, 0, 0.5), _note(85, 0.5, 0.5), _note(103, 1, 0.5)]
        bars = {0: [dict(notes=notes)]}
        record, = markings.attach([_staff(100)], bars, [_change(93)])
        self.assertEqual(record['onset'], 1)
        record, = markings.attach([_staff(100)], bars, [_change(87)])
        self.assertEqual(record['onset'], 0.5)

    def test_change_over_a_sustained_syllable(self):
        notes = [_note(90, length=1.5, lyrics=[(1, 'us', 'single')]), _note(170, 1.5, 0.5)]
        mark = _change(131, left=129)
        record, = markings.attach([_staff(100)], {0: [dict(notes=notes)]}, [mark])
        self.assertEqual(record['onset'], 0)

    def test_tempo_qualifiers_keep_the_original_beat(self):
        from fractions import Fraction
        from bench.audit_markings import check_exports, check_split

        for text in ('rit. more and more', 'gradual ritard to the end', 'rit. final time',
                     'rit. (repeat and ritard very last verse only!)'):
            with self.subTest(text=text):
                words = [dict(text=w, x0=x, x1=x + 20, top=64, bottom=78)
                         for w, x in zip(text.split(), range(90, 400, 24))]
                staves = [_staff(100)]
                mark, = expression.vector(words, staves)
                self.assertEqual(mark['text'], text)
                self.assertEqual(expression.normalize(text), 'ritardando')
                self.assertEqual(mark['box'][2], words[-1]['x1'])
                notes = [_note(x, Fraction(onset), Fraction(1), step='C', octave=4, alter=0, midi=60)
                         for onset, x in enumerate((100, 140, 190, 230))]
                bars = {0: [dict(clef='G', key=0, notes=notes)]}
                record, = markings.attach(staves, bars, [mark])
                self.assertEqual(record['onset'], 0)
                self.assertEqual(check_exports([bars[0]], {}), {})
                self.assertEqual(check_split([bars[0]], {}), {})

    def test_separate_words_do_not_extend_a_tempo(self):
        words = [dict(text=w, x0=x, x1=x + 20, top=64, bottom=78)
                 for w, x in zip(('rit.', 'final', 'time'), (90, 240, 265))]
        mark, = expression.vector(words, [_staff(100)])
        self.assertEqual(mark['text'], 'rit.')
        self.assertIsNone(expression.normalize('sing to the end'))
