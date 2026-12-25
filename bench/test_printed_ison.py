"""Check stemless ison cues in printed chant."""
import unittest

from scorereader.vector import _drones


def _event(x, voice=1, place=3, *, whole=False, lyric=None, size=20):
    head = dict(whole=whole, hollow=whole, lyric=lyric, small=size)
    return dict(x=x, voice=voice, place=place, head=head, stem_x=None if whole else x + 3)


class PrintedIson(unittest.TestCase):
    def test_opening_breve_one_step_below_a_syllable_before_unison(self):
        def read(place=2, lyric=None, pairs=2):
            breve = _event(110, place=place, whole=True, lyric=lyric)
            breve['head']['breve'] = True
            bar = [[_event(100, lyric='have')], [breve], [_event(130, place=5, lyric='mercy')]]
            for x in (160, 190)[:pairs]:
                note = _event(x)
                bar.append([note, dict(note, voice=2, stem_x=x - 3)])
            marks, = _drones([bar], [], 5)
            return [m['x'] for m in marks if not m.get('stop_ison')], bar[1][0]['x']

        self.assertEqual(read(), ([100], 130))
        self.assertEqual(read(lyric='a'), ([], 110))
        self.assertEqual(read(pairs=1), ([], 110))
        self.assertEqual(read(place=1), ([], 110))

    def test_ison_repeated_after_the_barline_does_not_delay_the_syllable(self):
        def read(edge):
            def cue(x):
                head = dict(whole=False, hollow=True, lyric=None, small=20)
                return dict(x=x, voice=1, place=-6, head=head, stem_x=None, length=4)

            bar = [[cue(80)], [cue(109)], [dict(_event(114, place=-4, lyric='Sing'), length=2)],
                   [dict(_event(142, place=-4), length=1)]]
            marks, = _drones([bar], [], 5, edges=[edge])
            return [m['x'] for m in marks], bar[0][0]['x']

        self.assertEqual(read(79), ([109], 114))
        self.assertEqual(read(61), ([109], 80))

    def test_upper_ison_touches_the_stem_of_a_quarter(self):
        def read(dx, stem, lyric):
            sung = dict(_event(80, place=-4, lyric='Let'), length=1)
            ison = dict(_event(80 + dx, place=-2, lyric=lyric), stem_x=stem, length=2)
            ison['head']['hollow'] = True
            bar = [[sung, ison], [_event(120)], [_event(160)], [_event(200)]]
            marks, = _drones([bar], [], 5)
            return [m['x'] for m in marks], len(bar[0])

        self.assertEqual(read(6, 83, None), ([80], 1))
        self.assertEqual(read(6, 89, None), ([], 2))
        self.assertEqual(read(6, 83, 'Hear'), ([], 2))
        self.assertEqual(read(3, 83, None), ([], 2))

    def test_accidental_between_a_stemless_half_and_its_syllable(self):
        def read(dx, sign, lyric=None):
            ison = _event(80, place=-3, lyric=lyric)
            ison.update(stem_x=None, length=4)
            ison['head']['hollow'] = True
            note = _event(80 + dx, place=-1, lyric='save')
            note['head']['local_signs'] = sign
            bar = [[_event(50)], [ison], [note]]
            marks, = _drones([bar], [], 5)
            return marks == [ison], len(bar)

        self.assertEqual(read(19, ['flat']), (True, 2))
        self.assertEqual(read(24, ['flat']), (False, 3))
        self.assertEqual(read(19, []), (False, 3))
        self.assertEqual(read(19, ['flat'], 'on'), (False, 3))

    def test_ison_before_a_sung_breve(self):
        for case in ('label', 'full size', 'whole', 'word', 'missing verse'):
            cue = _event(60, whole=True, place=-6, lyric='Word' if case == 'word' else 'Ison',
                         size=20 if case == 'full size' else 14)
            cue['head'].update(encore=True, lyrics_all=[(1, cue['head']['lyric'], 'single'), (2, 'Both', 'single')])
            start = _event(96, whole=True)
            verse = 3 if case == 'missing verse' else 2
            start['head'].update(breve=case != 'whole', lyrics_all=[(verse, 'now and ever', 'single')])
            bar = [[cue], [start], [_event(185)]]
            marks, = _drones([bar], [], 5)
            if case == 'label':
                self.assertEqual(marks, [cue])
                self.assertEqual(bar[0], [start])
                self.assertEqual(start['head']['lyrics_all'], [(2, 'Both now and ever', 'single')])
            else:
                self.assertEqual(marks, [], case)
                self.assertEqual(bar[0], [cue])
                self.assertEqual(start['head']['lyrics_all'], [(verse, 'now and ever', 'single')])

    def test_entry_labels_under_an_ison_with_a_rest(self):
        for breve, labels, x in [(False, ['(All)', '(W)'], 80), (True, ['3.', '4.'], 91)]:
            cue = _event(80, whole=True, place=-6, lyric=labels[0])
            cue['head'].update(breve=breve, lyrics_all=[(i, s, 'single') for i, s in enumerate(labels, 1)])
            first = _event(121, lyric='We')
            first['head']['lyrics_all'] = [(1, 'We', 'single'), (2, 'When', 'single')]
            bar = [[cue], [first], [_event(144)]]
            self.assertEqual(_drones([bar], [], 5), [[]])
            (mark,), = _drones([bar], [x], 5)
            self.assertEqual(mark['place'], -6)
            self.assertEqual(bar[0], [first])
            self.assertEqual(first['head']['lyrics_all'],
                             [(1, labels[0] + ' We', 'single'), (2, labels[1] + ' When', 'single')])

    def test_keep_a_sung_syllable_below_a_whole_note(self):
        for label in ['(Ah)', 'The']:
            cue = _event(80, whole=True, place=-6, lyric=label)
            cue['head']['lyrics_all'] = [(1, label, 'single')]
            first = _event(118, lyric='word')
            first['head']['lyrics_all'] = [(1, 'word', 'single')]
            self.assertEqual(_drones([[[cue], [first]]], [80], 5), [[]])

    def test_ison_after_a_unison_starts_with_the_syllable(self):
        for count in (1, 2):
            shared = _event(80)
            unison = [shared, dict(shared, voice=2, stem_x=77)]
            melody = _event(100, place=0, lyric='word')
            cues = [_event(113, place=0, whole=True), _event(111, place=-6, whole=True)][:count]
            for cue in cues:
                cue['head']['breve'] = True
            bar = [unison, [melody], list(cues), [_event(150)], [_event(170)]]
            (mark,), = _drones([bar], [], 5)
            self.assertEqual(mark['x'], 100)
            self.assertEqual(mark['place'], cues[-1]['place'])
            if count == 2:
                self.assertEqual(mark['second_ison'], cues[0])
            self.assertEqual(len(bar), 4)
            self.assertEqual(bar[1], [melody])

    def test_upward_run_before_a_quarter_with_a_down_stem(self):
        for place in (2, 4):
            up = dict(_event(90), length=0.25)
            following = dict(_event(99, voice=2, place=place), stem_x=96, length=1)
            bar = [[dict(_event(80), length=0.25)], [up, following], [_event(119)], [_event(139)]]
            _drones([bar], [], 5)
            if place == 4:
                self.assertEqual(bar[1:3], [[up], [following]])
                self.assertEqual(following['voice'], 1)
            else:
                self.assertEqual(bar[1], [up, following])

    def test_open_half_notes_and_a_shared_unison_in_one_chant(self):
        def half(x, place):
            event = _event(x, place=place, whole=True)
            event['head']['whole'] = False
            return event

        first = half(60, 2)
        second = half(112, 4)
        shared = _event(135)
        unison = [shared, dict(shared, voice=2, stem_x=132)]
        sung = [_event(60, place=4, lyric='O'), _event(91, lyric='Lord'), _event(120, place=4)]
        bar = [[first, sung[0]], [sung[1]], [second, sung[2]], unison]
        # Another sung pitch on its own stem indicates harmony.
        chord = [shared, dict(_event(135, voice=2, place=1), stem_x=132)]
        self.assertEqual(_drones([bar[:-1] + [chord]], [], 5), [[]])
        self.assertEqual(_drones([bar], [], 5), [[first, second]])
        self.assertEqual(bar, [[sung[0]], [sung[1]], [sung[2]], unison])

    def test_whole_ison_beside_a_chant_rest(self):
        for rest in (56, 78):
            cue = _event(70, whole=True)
            melody = _event(91, lyric='Come')
            plan = [[[cue], [melody]]]
            self.assertEqual(_drones(plan, [rest], 5), [[cue]])
            self.assertEqual(plan, [[[melody]]])
            cue['head']['lyric'] = 'Sing'
            self.assertEqual(_drones([[[cue], [melody]]], [rest], 5), [[]])

    def test_whole_ison_at_a_unison_with_two_stems(self):
        cue = _event(128, whole=True)
        shared = _event(120)
        unison = [shared, dict(shared, voice=2, stem_x=117)]
        word = _event(155, voice=2, lyric='and')
        signs = [dict(kind='natural'), dict(kind='flat')]
        split = [dict(n, head=dict(n['head'], voice_signs=signs)) for n in unison]
        plan = [[[word], [*unison, cue], split]]
        self.assertEqual(_drones(plan, [], 5), [[cue]])
        self.assertEqual(plan, [[[word], unison, split]])
        self.assertEqual(word['voice'], 1)

    def test_displaced_unison_above_a_breve(self):
        cue = _event(61, place=-4, whole=True)
        cue['head']['breve'] = True
        first = dict(_event(60, lyric='O'), length=1)
        second = dict(_event(66, voice=2), stem_x=63.4, length=2)
        second['head']['hollow'] = True
        last = dict(_event(88), length=1)
        bar = [[first, cue], [second], [last], [_event(120)]]
        self.assertEqual(_drones([bar], [], 5), [[cue]])
        self.assertEqual(bar[:2], [[first, second], [last]])
        self.assertEqual(second['voice'], 2)

    def test_ison_label_is_not_a_sung_syllable(self):
        cue = _event(50, whole=True, lyric='Ison')
        melody = _event(60)
        plan = [[[cue], [melody]]]
        self.assertEqual(_drones(plan, [], 5), [[cue]])
        self.assertEqual(plan, [[[melody]]])

    def test_label_on_a_different_pitch_before_a_flat(self):
        cue = _event(50, whole=True, lyric='Ison', place=2)
        melody = _event(74, lyric='God')
        plan = [[[cue], [melody]]]
        self.assertEqual(_drones(plan, [], 5), [[cue]])
        self.assertEqual(plan, [[[melody]]])

    def test_wide_rest_before_a_new_syllable(self):
        cue = _event(70, whole=True)
        melody = _event(108, lyric='Both')
        self.assertEqual(_drones([[[cue], [melody]]], [], 5), [[]])
        self.assertEqual(_drones([[[cue], [melody]]], [55], 5), [[cue]])
        cue['head']['lyrics_all'] = [(2, 'Sing', 'single')]
        self.assertEqual(_drones([[[cue], [melody]]], [55], 5), [[]])

    def test_whole_before_a_sung_unison_or_signed_entry(self):
        for pitch, x in [(3, 67), (1, 71)]:
            cue = _event(50, whole=True, place=pitch)
            melody = _event(x, lyric='Where')
            if pitch != melody['place']:
                melody['head']['local_signs'] = [dict(sign=0)]
            self.assertEqual(_drones([[[cue], [melody]]], [], 5), [[cue]])
            cue['head']['tie_stop'] = True
            self.assertEqual(_drones([[[cue], [melody]]], [], 5), [[]])

    def test_solo_verse_after_two_voices(self):
        cue = _event(70, whole=True)
        melody = _event(105, lyric='We')
        chords = [[_event(x), _event(x, voice=2, place=-2)] for x in (10, 30)]
        plan = [chords, [[cue], [melody], [_event(130)]]]
        self.assertEqual(_drones(plan, [56], 5), [[], [cue]])
        self.assertEqual(plan[1][0], [melody])

    def test_labeled_open_head_before_a_distant_unison(self):
        for whole in (True, False):
            with self.subTest(whole=whole):
                cue = _event(50, whole=True, lyric='Ison')
                cue['head']['whole'] = whole
                melody = _event(95)
                plan = [[[cue], [melody]]]
                self.assertEqual(_drones(plan, [48], 5), [[cue]])
                self.assertEqual(plan, [[[melody]]])

    def test_keep_a_distant_whole_note_without_an_ison_label(self):
        for lyric, pitch in [(None, 3), ('God', 3), ('Ison', 2)]:
            with self.subTest(lyric=lyric, pitch=pitch):
                cue = _event(50, whole=True, lyric=lyric, place=pitch)
                melody = _event(95)
                plan = [[[cue], [melody]]]
                self.assertEqual(_drones(plan, [], 5), [[]])
                self.assertEqual(plan, [[[cue], [melody]]])

    def test_two_written_voices_replace_the_ison_before_a_final_unison(self):
        from scorereader.music import held

        def pair(x):
            return [dict(_event(x, v), length=1, onset=(x - 80) // 20) for v in (1, 2)]

        def whole(x, place, voice):
            return dict(_event(x, voice, place, whole=True), length=4, onset=0)

        single = [[dict(_event(20 + i * 6), length=1, onset=i)] for i in range(10)]
        bar = [[dict(_event(80), length=1, onset=0)], pair(100), pair(120)]
        chord = [whole(175, 2, 2), whole(175, 4, 1)]
        plan = [single, bar, [chord], [[whole(214, 3, 1)], [whole(225, 3, 1)]]]
        cues = _drones(plan, [], 5)
        self.assertEqual(cues, [[], [dict(x=100, stop_ison=True)], [], []])
        self.assertEqual(len(plan[-1]), 1)
        self.assertEqual([n['voice'] for n in plan[-1][0]], [1, 2])
        self.assertEqual([n['voice'] for n in chord], [2, 1])
        notes = [[n for col in measure for n in col] for measure in plan]
        state = dict(note=dict(midi=64, voice=1))
        ison = held(notes, cues, lambda _: self.fail('Unexpected ison pitch'), 5, state)
        self.assertEqual([len(row) for row in ison], [1, 1, 0, 0])
        self.assertEqual(ison[1][0]['length'], 1)
        self.assertFalse(ison[1][0]['tie_start'])
        self.assertFalse(state)

    def test_a_single_shared_stem_pair_does_not_end_an_ison(self):
        pair = [_event(100, v) for v in (1, 2)]
        chord = [dict(_event(170, v, place=v, whole=True), length=4) for v in (1, 2)]
        final = [[dict(_event(x, whole=True), length=4)] for x in (210, 220)]
        plan = [[[_event(80)], pair], [chord], final]
        self.assertFalse(any(m.get('stop_ison') for row in _drones(plan, [], 5) for m in row))
        self.assertEqual(len(final), 2)

    def test_reduced_encore_whole_note_at_a_wide_interval(self):
        for size, lyric, count in [(14, None, 1), (14, 'Ison', 1), (20, None, 0), (14, 'Lord', 0)]:
            cue = _event(50, place=-2, whole=True, size=size, lyric=lyric)
            cue['head']['encore'] = True
            note = _event(97, place=1)
            plan = [[[cue], [note]]]
            self.assertEqual(_drones(plan, [68], 5), [[cue] if count else []])
            self.assertEqual(plan[0][-1], [note])

    def test_mixed_engraving_sizes_with_opposite_stems(self):
        from scorereader.vector import _unique_heads

        cue = dict(staff=1, place=0, x0=60, x1=65, cx=62.5, cy=114, gap=6, small=16.8,
                   hollow=False, whole=False, encore=True)
        main = dict(cue, x0=61, x1=68.2, cx=64.6, small=24)
        stems = [dict(kind='stem down', x=60, y=114, size=16.8), dict(kind='stem up', x=61, y=114, size=24)]
        combined, = _unique_heads([cue, main], stems)
        self.assertAlmostEqual(combined['cx'], 63.55)
        self.assertEqual((combined['x0'], combined['x1']), (60, 68.2))
        self.assertEqual(len(_unique_heads([cue, main], stems[:1])), 2)
        self.assertEqual(len(_unique_heads([cue, dict(main, place=1)], stems)), 2)

    def test_small_half_at_the_origin_of_a_filled_note(self):
        from scorereader.vector import _unique_heads

        cue = dict(staff=1, place=0, x0=60, x1=65, cx=62.5, cy=114, gap=6, small=16.8,
                   hollow=True, whole=False, encore=True)
        main = dict(cue, hollow=False, x1=67.2, cx=63.6, small=24)
        stems = [dict(kind='stem down', x=60, y=114, size=16.8), dict(kind='stem up', x=60, y=114, size=24)]
        self.assertEqual(_unique_heads([main, cue], stems), [main])
        self.assertEqual(len(_unique_heads([main, cue], stems[:1])), 2)
        self.assertEqual(len(_unique_heads([main, dict(cue, whole=True)], stems)), 2)
        self.assertEqual(len(_unique_heads([main, dict(cue, x0=59)], stems)), 2)

    def test_labeled_ison_after_a_passage_in_unison(self):
        def read(title, place):
            legend = _event(50, place=-2, whole=True, size=14, lyric=title)
            legend['head'].update(encore=True, whole=False)
            cue = _event(110, place=place, whole=True, size=14)
            cue['head'].update(encore=True, whole=False)
            a = _event(67, place=-4)
            b = _event(91, place=-2)
            plan = [[[legend], [a, dict(a, voice=2)], [b, dict(b, voice=2)], [cue], [_event(129)]]]
            marks, = _drones(plan, [], 5)
            return plan[0], marks

        bar, marks = read('Ison', -2)
        self.assertEqual([len(c) for c in bar], [2, 2, 1])
        self.assertTrue(marks[0]['stop_ison'])
        self.assertEqual((marks[1]['x'], marks[1]['place']), (129, -2))
        self.assertEqual(len(read('Word', -2)[0]), 5)
        self.assertEqual(len(read('Ison', 0)[0]), 5)

    def test_engraved_unison_uses_the_center_of_two_stem_origins(self):
        from scorereader.vector import _unique_heads

        def head(x, size=24):
            return dict(staff=0, place=0, x0=x, x1=x + 7, cx=x + 3.5, gap=6, small=size,
                        whole=False, hollow=False, encore=True)

        merged, = _unique_heads([head(40), head(41.2)])
        self.assertAlmostEqual(merged['x0'], 40.6)
        self.assertAlmostEqual(merged['x1'], 47.6)
        self.assertEqual(len(_unique_heads([head(40), head(41.2, 16)])), 2)
        self.assertEqual(len(_unique_heads([head(40), head(43)])), 2)

    def test_reduced_encore_cue_beside_a_shared_attack(self):
        cue = _event(50, place=-2, whole=True, size=14)
        cue['head']['encore'] = True
        duet = [_event(50, v) for v in (1, 2)]
        plan = [[[cue, *duet]]]
        self.assertEqual(_drones(plan, [], 5), [[cue]])
        self.assertEqual(plan, [[duet]])

    def test_accidental_between_a_small_cue_and_the_melody(self):
        for signed in (True, False):
            cue = _event(50, whole=True, size=14)
            note = _event(68)
            note['head']['local_signs'] = [dict(kind='natural')] if signed else []
            plan = [[[cue], [note]]]
            self.assertEqual(_drones(plan, [], 5), [[cue] if signed else []])
            self.assertEqual(plan[0][-1], [note])

    def test_small_octave_pair_before_a_melodic_step(self):
        for pitch, size, lyric, ison in [(3, 14, None, True), (2, 14, None, False),
                                         (3, 20, None, False), (3, 14, 'word', False)]:
            low = _event(50, 2, -4, whole=True, size=size)
            high = _event(50, 1, pitch, whole=True, size=size, lyric=lyric)
            melody = _event(64, 1, 4, lyric='Lord')
            plan = [[[high, low], [melody]]]
            self.assertEqual(_drones(plan, [], 5), [[low] if ison else []])
            self.assertEqual(plan, [[[melody]]] if ison else [[[high, low], [melody]]])

    def test_small_half_note_under_two_quarter_notes(self):
        for size, length, aligned in [(14, 1, True), (20, 1, False), (14, 2, False)]:
            low = dict(_event(50, 2, 0, size=size, lyric='Lord'), length=2)
            low['head']['hollow'] = True
            first = dict(_event(57, place=2), length=1)
            second = dict(_event(81, place=1), length=length)
            shared = [_event(107, v, 0) for v in (1, 2)]
            bar = [[low], [first], [second], shared]
            self.assertEqual(_drones([[shared, shared], bar], [], 5), [[], []])
            if aligned:
                self.assertEqual(bar, [[first, low], [second], shared])
                self.assertEqual(first['head']['lyric'], 'Lord')
                self.assertNotIn('lyric', low['head'])
            else:
                self.assertEqual(bar, [[low], [first], [second], shared])
                self.assertEqual(low['head']['lyric'], 'Lord')

    def test_small_cue_before_a_unison(self):
        for size, pitch, lyric, count in [(14, 3, None, 1), (20, 3, None, 0),
                                          (14, 2, None, 0), (14, 3, 'word', 0)]:
            with self.subTest(size=size, pitch=pitch, lyric=lyric):
                cue = _event(60, whole=True, size=size, place=pitch, lyric=lyric)
                melody = _event(75.1)
                duet = [_event(35), _event(35, 2)]
                plan = [[duet, [cue], [melody]]]
                self.assertEqual(_drones(plan, [], 5), [[cue] if count else []])
                self.assertEqual(plan[0][-1], [melody])
                self.assertEqual([n['voice'] for n in duet], [1, 2])
