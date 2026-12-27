"""Check single melodies on open choral staves."""

import unittest
from fractions import Fraction

from scorereader.dynamics import attach
from scorereader.music import agree_lengths, has_unison_stems, normalize_choral_voice, rest_gap_start, staff_columns


class ScanVoiceTest(unittest.TestCase):
    def setUp(self):
        self.events = [
            dict(x=60, onset=0, length=1, voice=2, rest=True),
            dict(x=100, onset=1, length=1, voice=2, place=1),
            dict(x=150, onset=2, length=1, voice=2, place=3),
        ]

    def test_level_after_rest(self):
        normalize_choral_voice([self.events], 0, 4)
        self.assertEqual([event['voice'] for event in self.events], [1, 1, 1])
        staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])
        level, = attach([staff], {0: [dict(notes=self.events)]}, [dict(x=100, y=85, mark='p')])
        self.assertEqual((level['voice'], level['onset']), (1, 1))

    def test_last_chord_loses_the_upstem(self):
        def quarter(beat, voice):
            upper = voice == 1
            up = upper and beat != 2
            stem = dict(direction='up' if up else 'down', x=100 * beat + (45 if up else 25),
                        end=60 if up else 170)
            return dict(onset=beat, voice=1 if up else 2, midi=70 if upper else 67, length=1,
                        head=dict(stems=[stem]))

        for change in (dict(midi=69), dict(length=2), dict(tie_start=True), dict(slur_stop=True),
                       dict(head=dict(stems=[dict(direction='down', x=230, end=170)]))):
            bar = [quarter(t, v) for t in range(3) for v in (1, 2)]
            bar[-2].update(change)
            normalize_choral_voice([bar], 0, 2)
            self.assertEqual([n['voice'] for n in bar], [1, 2, 1, 2, 2, 2])
        bar = [quarter(t, v) for t in range(3) for v in (1, 2)]
        bar.extend(dict(rest=True, onset=3, voice=v, length=1) for v in (1, 2))
        normalize_choral_voice([bar], 0, 2)
        self.assertEqual([n['voice'] for n in bar], [1, 2] * 4)

    def test_shared_downstem_over_repeated_pitch(self):
        def quarter(beat, place, voice, x, end, slim):
            stem = dict(x=x, direction='up' if voice == 1 else 'down', end=end, slim=slim)
            return dict(onset=beat, length=1, voice=voice, midi=65 + 2 * place, place=place,
                        head=dict(stems=[stem]))

        for beat in (0, 1):
            upper = quarter(beat, 2, 2, 105, 205, None)
            lower = quarter(beat, 0, 2, 105, 204, 21)
            pair = [quarter(1 - beat, 3, 1, 160, 145, 25), quarter(1 - beat, 0, 2, 150, 200, 24)]
            for change in (dict(tie_start=True), dict(slur_stop=True), dict(length=2), dict(midi=63),
                           dict(head=quarter(beat, 2, 2, 107, 205, 20)['head'])):
                normalize_choral_voice([[upper, dict(lower, **change), *pair]], 0, 2)
                self.assertEqual(upper['voice'], 2)
            normalize_choral_voice([[lower, upper, *pair]], 0, 2)
            self.assertEqual([n['voice'] for n in [upper, lower, *pair]], [1, 2, 1, 2])

    def test_keep_other_parts(self):
        for slot, width in ((0, 2), (4, 6)):
            normalize_choral_voice([self.events], slot, width)
            self.assertEqual([event['voice'] for event in self.events], [2, 2, 2])

    def test_keep_lower_voice(self):
        for change in (dict(voice=1), dict(onset=1), dict(place=-1), dict(tie_stop=True),
                       dict(tie_start=True), dict(slur_start=True)):
            events = [*self.events[:2], dict(self.events[2], **change)]
            normalize_choral_voice([events], 0, 4)
            self.assertEqual(events[1]['voice'], 2)
        normalize_choral_voice([self.events, [dict(voice=1, onset=0, length=1, rest=True)]], 0, 4)
        self.assertEqual(self.events[1]['voice'], 2)

    def test_slurred_entry(self):
        first = dict(x=50, onset=0, length=2, place=0, voice=2, slur_start=True)
        whole = dict(x=100, onset=2, length=4, place=1, voice=1, slur_stop=True)
        next_note = dict(x=150, onset=0, length=1, place=-1, voice=1)
        for change in [dict(onset=1), dict(voice=2), dict(slur_stop=False), dict(tie_start=True)]:
            bars = [[first, dict(whole, **change)], [next_note]]
            normalize_choral_voice(bars, 2, 10)
            self.assertEqual(first['voice'], 2)
        rest = dict(x=10, onset=0, length=4, voice=1, rest=True)
        normalize_choral_voice([[rest], [first, whole], [next_note]], 2, 10)
        self.assertEqual(first['voice'], 1)
        self.assertEqual((whole['onset'], whole['length']), (2, 4))

    def test_opposite_unison_stems(self):
        left = dict(x=94, direction='down', slim=26)
        right = dict(x=106, direction='up', slim=21)
        head = dict(cx=100, stems=[right, left])
        other = dict(cx=130, stems=[dict(right, x=136), dict(left, x=124)])
        self.assertTrue(has_unison_stems(head, 10, [head, other]))
        self.assertFalse(has_unison_stems(head, 10, [head]))
        self.assertFalse(has_unison_stems(head, 10, [head, dict(head)]))
        for change in (dict(slim=8), dict(lost=True), dict(x=111), dict(x=99), dict(direction='down')):
            head = dict(cx=100, stems=[left, dict(right, **change)])
            self.assertFalse(has_unison_stems(head, 10, [other]))
        self.assertFalse(has_unison_stems(dict(cx=100, stems=[left]), 10, [other]))

    def test_slur_across_a_barline(self):
        head = dict(stems=[dict(direction='down')])
        first = dict(onset=0, length=1, place=4, voice=2, slur_start=True, head=head)
        last = dict(onset=1, length=1, place=-1, voice=2, head=head)
        next_note = dict(onset=0, length=1, place=2, voice=1, head=head)
        stop = dict(onset=1, length=1, place=-2, voice=1, slur_stop=True, head=dict(stems=[dict(direction='up')]))
        for change in (dict(slur_stop=True), dict(tie_start=True), dict(rest=True), dict(voice=1),
                       dict(head=dict(stems=[{}, {}])), dict(head={})):
            bars = [[first, dict(last, **change)], [next_note, stop]]
            normalize_choral_voice(bars, 3, 6)
            self.assertEqual(first['voice'], 2)
        bars = [[first, last], [next_note, stop]]
        normalize_choral_voice(bars, 3, 6)
        self.assertEqual([n['voice'] for bar in bars for n in bar], [1, 1, 1, 1])
        self.assertTrue(first['slur_start'] and stop['slur_stop'])


class WholeChordTest(unittest.TestCase):
    def read(self, places=(2, -3, -5), held=(1, -2, -4), upper=1, tie=False):
        initial = []
        for i, place in enumerate(places):
            direction = 'up' if i < upper else 'down'
            stem = dict(direction=direction, x=106 if i < upper else 94)
            initial.append(dict(cx=100, place=place, stems=[stem], tails={direction: 1}, hollow=False))
        whole = [dict(cx=160, place=place, stems=[], tails={}, hollow=True, tie_start=tie) for place in held]
        _, final = staff_columns(dict(x0=0, x1=220), initial + whole, [130], 10)
        self.assertEqual([e['length'] for e in final[0]], [4, 4, 4])
        return [e['voice'] for e in final[0]]

    def test_keep_lower_pair(self):
        self.assertEqual(self.read(), [1, 2, 2])
        self.assertEqual(self.read(places=(3, 0, -2), held=(4, -1, -3)), [1, 2, 2])

    def test_keep_default_split(self):
        self.assertEqual(self.read(upper=2), [1, 1, 2])
        self.assertEqual(self.read(held=(1, -2, -5)), [1, 1, 2])
        self.assertEqual(self.read(held=(3, -2, -4)), [1, 1, 2])
        self.assertEqual(self.read(tie=True), [1, 1, 2])


class LedgerRhythmTest(unittest.TestCase):
    def test_visible_eighth_dot_before_sixteenth(self):
        for full, visible, score, expected in [(3, True, 0, 0.75), (None, True, 0, 0.5),
                                               (None, True, 0.99, 0.75), (None, False, 0.99, 0.5),
                                               (4, True, 0.99, 0.5), (3, False, 0, 0.5)]:
            with self.subTest(full=full, visible=visible, score=score):
                plans = {}
                for staff in range(3):
                    rhythm = [0.75 if staff == 2 else 0.5, 0.25, 2]
                    columns = []
                    for step, length in enumerate(rhythm):
                        x = 40 * (step + 1)
                        head = dict(staff=staff, dot_sure=visible and length == 0.75)
                        if score and step == 0:
                            head['notenet'] = dict(dot=[1 - score, score])
                        columns.append([dict(x=x, head=head, stem_x=x, voice=1, length=Fraction(length))])
                    plans[staff] = [columns]
                agree_lengths(plans, {}, 10, full=full)
                self.assertEqual([bars[0][0][0]['length'] for bars in plans.values()], [expected] * 3)

    def read(self, steady=4, skip_voice=False, **change):
        plans = {}
        for staff in range(2):
            columns = []
            for step in range(4):
                col = []
                for voice in [1, 2]:
                    if skip_voice and (staff, step, voice) == (1, 1, 2):
                        continue
                    x = 40 + step * 40
                    head = dict(staff=staff, hollow=False, stems=[dict(x=x)], tails={})
                    col.append(dict(x=x, head=head, stem_x=x, length=1, voice=voice, place=1))
                columns.append(col)
            plans[staff] = [columns]
        note = plans[0][0][0][1]
        note.update(length=3, place=-7)
        head = note['head']
        head.update(thin=True, ledgers=[140], net_flip=True, hollow=True, hole=0, dot=True,
                    notenet=dict(kind=[0.001, 0.999], dot=[0.001, 0.999]))
        head.update(change)
        agree_lengths(plans, {}, 10, full=4, steady=steady)
        return note

    def test_quarter_on_ledger(self):
        note = self.read()
        self.assertEqual(note['length'], 1)
        self.assertTrue(note['agreed'])
        self.assertFalse(note['head']['dot'])
        self.assertFalse(note['head']['hollow'])

    def test_keep_visible_or_uncertain_dotted_half(self):
        for change in [dict(hole=0.2), dict(dot_sure=True), dict(dot_near=True), dict(steady=None),
                       dict(skip_voice=True), dict(ledgers=[]), dict(net_flip=False)]:
            with self.subTest(change=change):
                self.assertEqual(self.read(**change)['length'], 3)
        self.assertTrue(self.read(crisp_page=True)['head']['hollow'])


class RestGapTest(unittest.TestCase):
    def setUp(self):
        self.block = dict(kind='block', length=2, sits=True, hangs=False, x0=150)
        self.rest = dict(voice=1, onset=1, length=1, x=100, rest=True)

    def test_half_rest_after_quarter_rest(self):
        self.assertEqual(rest_gap_start([self.rest], self.block, 1, 1, 4), 2)

    def test_keep_conflicting_gaps(self):
        for change in (dict(voice=2), dict(x=170), dict(onset=2), dict(length=2), dict(rest=False)):
            with self.subTest(change=change):
                notes = [dict(self.rest, **change)]
                self.assertEqual(rest_gap_start(notes, self.block, 1, 1, 4), 1)
        for change in (dict(kind='quarter'), dict(length=4), dict(hangs=True), dict(sits=False)):
            block = dict(self.block, **change)
            self.assertEqual(rest_gap_start([self.rest], block, 1, 1, 4), 1)


class HeldWholeTest(unittest.TestCase):
    def test_a_whole_note_completes_the_lower_voice(self):
        def note(x, place, direction=None, dot=False):
            stems = [dict(x=x + (5 if direction == 'up' else -5), direction=direction)] if direction else []
            return dict(cx=x, x0=x - 6, x1=x + 6, place=place, hollow=True, dot=dot,
                        stems=stems, tails={s['direction']: 0 for s in stems})

        for dotted, place, voice in ((True, -1, 2), (False, -1, 1), (True, 6, 1)):
            with self.subTest(dotted=dotted, place=place):
                heads = [note(32, 2, 'up'), note(33, -2, 'down'),
                         note(80, 5, dot=dotted), note(81, 3, 'down'), note(135, place),
                         note(190, 4), note(191, 2)]
                bar, = staff_columns(dict(x0=0, x1=230), heads, [], 10)
                self.assertEqual(bar[2][0]['voice'], voice)


class HeldUnisonTest(unittest.TestCase):
    def setUp(self):
        def note(x, place, direction, hollow=False):
            stem = dict(x=x + (5 if direction == 'up' else -5), direction=direction)
            return dict(cx=x, x0=x - 5, x1=x + 5, place=place, hollow=hollow, dot=hollow,
                        stems=[stem], tails={direction: 0})

        self.notes = [note(40, -4, 'up'), note(59, -4, 'down', True),
                      note(98, -3, 'up'), note(138, -2, 'up'),
                      note(177, -1, 'up'), note(178, -5, 'down')]

    def first(self, bars=()):
        plan = staff_columns(dict(x0=0, x1=220), self.notes, bars, 10)
        return [n['length'] for n in plan[0][0]]

    def test_dotted_half_under_three_quarters(self):
        self.assertEqual(self.first(), [1, 3])

    def test_separate_delayed_entry(self):
        self.assertEqual(self.first([49]), [1])
        self.notes[-1]['cx'] += 18
        self.assertEqual(self.first(), [1])

    def test_require_the_first_pitch_and_full_duration(self):
        self.notes[1]['place'] = -6
        self.assertEqual(self.first(), [1])
        self.notes[1]['place'] = -4
        self.notes.pop(2)
        self.assertEqual(self.first(), [1])


def test_centered_rest_before_a_single_bass_entry():
    from scorereader.music import centered_entry

    for case in ('one melody', 'two voices', 'lower rest', 'tie', 'slur', 'no rest pair', 'other staff'):
        rest = dict(x=90, voice=2, onset=0, length=1, rest=True)
        note = dict(x=170, voice=2, onset=1, length=2, place=-2)
        events = [rest, note]
        if case == 'tie':
            note['tie_start'] = True
        if case == 'slur':
            note['slur_stop'] = True
        if case == 'two voices':
            events.append(dict(voice=1, onset=1, length=2, place=1))
        rests = [dict(staff=1, x=90, middle=1.55 if case == 'lower rest' else 0.1)]
        if case != 'no rest pair':
            rests.extend([dict(staff=1, x=230, middle=-1.5),
                          dict(staff=0 if case == 'other staff' else 1, x=231, middle=1.6)])
        centered_entry([events], rests, 1, 20)
        assert [rest['voice'], note['voice']] == ([1, 1] if case == 'one melody' else [2, 2])
