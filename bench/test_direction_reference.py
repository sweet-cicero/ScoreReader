"""Test the independent reference with small PDF text and line samples."""
import unittest

from bench.direction_reference import assignments


def _line(x, y, end, bottom):
    return dict(type='s', rect=(x, y, end, bottom), items=[('l', (x, y), (end, bottom))])


def _symbol(value, x, y=80):
    return dict(font='Maestro', size=20, chars=[(ord(value), 0, (x - 3, y), (x - 3, y - 10, x + 3, y))])


class DirectionReferenceTest(unittest.TestCase):
    def setUp(self):
        self.lines = [_line(20, y, 410, y) for y in range(70, 91, 5)]
        self.stems = [_line(x + 3, 62, x + 3, 80) for x in (80, 110, 140)]
        self.paths = self.lines + self.stems
        self.spans = [_symbol('&', 28, 85), _symbol('œ', 80), _symbol('˙', 110), _symbol('œ', 140)]
        self.tempo = dict(mark='metronome', text='♩ = 60', x=35, y=48, size=16)
        self.level = dict(mark='mf', x=140, y=98, size=20)


    def test_tempo_choices_use_only_printed_neighbors_in_one_bar(self):
        def word(y):
            return [(ord(c), 0, (x, y), (x, y - 10, x + 3, y)) for x, c in zip((89, 92, 95, 98), 'rit.')]

        spans = self.spans + [dict(font='Times', size=10, chars=word(56) + word(162))]
        mark = dict(mark='ritardando', x=95, y=53, size=10, onset=5, voice=3)
        self.assertEqual(assignments([mark], spans, self.paths), [])
        choices, = assignments([mark], spans, self.paths, event_choices=True)
        self.assertEqual(choices['event_choices'], [dict(onset=0), dict(onset=1)])
        self.assertNotIn('onset', choices)
        self.assertEqual((choices['bar'], choices['voice'], choices['placement']), (0, 1, 'above'))
        self.assertEqual(assignments([mark], spans, self.paths + [_line(93, 70, 93, 90)], event_choices=True), [])
        self.assertEqual(assignments([mark], spans + [_symbol('Œ', 100)], self.paths, event_choices=True), [])
        self.assertEqual(assignments([mark], self.spans, self.paths, event_choices=True), [])

    def test_centered_caesura_has_two_possible_voices(self):
        spans = self.spans + [_symbol('œ', 80, 85)]
        mark = dict(mark='caesura', x=96, y=80, size=20)
        self.assertEqual(assignments([mark], spans, self.paths, notes=True), [])
        paths = self.paths + [_line(77, 85, 77, 102)]
        pause, = assignments([mark], spans, paths, notes=True, event_choices=True)
        self.assertEqual(pause['onset'], 0)
        self.assertNotIn('voice', pause)
        self.assertEqual(pause['event_choices'], [dict(voice=1, placement='above'), dict(voice=2, placement='below')])
        self.assertEqual(assignments([mark], self.spans, self.paths, notes=True, event_choices=True), [])

    def test_noteworthy_splits_a_double_bar_between_staves(self):
        from bench.direction_reference import _short_barlines

        lines = [(120, 70, 103), (120, 103, 145), (122, 70, 103), (122, 103, 145),
                 (200, 70, 103), (200, 110, 145)]
        staves = [(y, 20, 410, 5, lines, []) for y in (70, 125)]
        spans = [dict(_symbol('a', 28, 90), font='NWC2STDA', size=25)]
        self.assertEqual(_short_barlines(staves, spans), [{120, 122}, {120, 122}])

    def test_noteworthy_voices_share_a_clef(self):
        from bench.direction_reference import _events, _music_geometry

        def symbol(ch, x, y):
            return dict(_symbol(ch, x, y), font='NWC2STDA', size=25)

        clef = symbol('a', 28, 90)
        spans = [clef, symbol('k', 80, 80), symbol('‚', 86, 75), symbol('j', 110, 80),
                 clef, symbol('k', 80, 90), symbol('‡', 80, 105), symbol('j', 110, 90)]
        stems = [_line(x + 3, 65, x + 3, 80) for x in (80, 110)]
        stems += [_line(x - 3, 90, x - 3, 105) for x in (80, 110)]

        def beats():
            music, staff = _music_geometry(spans, self.lines + stems)
            return [onset for _, _, _, onset, _, _ in _events(music, staff[0], 0)]

        self.assertEqual(beats(), [0, 0.5])
        spans[6] = symbol('‡', 80, 99)
        self.assertEqual(beats(), [0])
        spans[4] = symbol('a', 45, 90)
        self.assertEqual(beats(), [])

    def test_uniform_large_heads_with_a_standard_clef(self):
        from bench.direction_reference import _events, _staves

        staff, = _staves(self.paths)
        large = [dict(s, size=23.33) for s in self.spans[1:]]

        def beats(heads):
            return [q for _, _, _, q, _, _ in _events([self.spans[0], *heads], staff, 0)]

        self.assertEqual(beats(large), [0, 1, 3])
        self.assertEqual(beats([large[0], *self.spans[2:]]), [])
        self.assertEqual(beats([dict(s, size=26) for s in large]), [])

    def test_a_short_outer_stem_opposite_a_long_stem(self):
        from bench.direction_reference import _attacks

        def beats(x, length, upper):
            heads = [(80, 60, 2), (80, 82.5, 2), (110, 75, 1), (110, 90, 1)]
            lines = [(x, 59.5 - length, 59.5), (113, 58, 75), (107, 90, 106)]
            if upper:
                lines.append((77, 83, 100))
            return list(_attacks(heads, lines, [], [], 5, True, [], [], top=70))

        self.assertEqual([r[2] for r in beats(83, 7, True)], [0, 2])
        self.assertFalse(beats(83, 5, True))
        self.assertFalse(beats(81, 7, True))
        self.assertFalse(beats(83, 7, False))

    def test_silent_lower_voice_below_a_melody(self):
        from bench.direction_reference import _solo_with_rest

        notes = [(80, 65, 2), (110, 70, 1)]
        strokes = [(83, 49, 65), (113, 54, 70)]

        def solo(x=95, y=80):
            return _solo_with_rest(notes, strokes, x, y, 60, 130, 5)

        self.assertTrue(solo())
        self.assertFalse(solo(x=65))
        self.assertFalse(solo(y=73))
        strokes.append((107, 70, 86))
        self.assertFalse(solo())
        strokes.pop()
        notes.insert(1, (80, 78, 2))
        self.assertFalse(solo())

    def test_one_unison_with_opposite_stems_at_the_edges_of_the_head(self):
        from bench.direction_reference import _attacks

        def read(left, cue=True):
            notes = [(80, 80, 1), (110, 85, 2)]
            stems = [left, (83, 62, 79.5), (113, 69, 85)]
            return [v[2:] for v in _attacks(notes, stems, [], [], 5, False, [], [], ison_cue=cue)]

        self.assertEqual(read((77, 80.5, 95)), [(0, 2), (1, 1)])
        self.assertFalse(read((77, 80.5, 95), cue=False))
        self.assertFalse(read((78, 80.5, 95)))
        self.assertFalse(read((77, 81.5, 95)))
        self.assertFalse(read((77, 80.5, 91)))

    def test_short_stem_with_an_offset_flag_in_encore(self):
        from bench.direction_reference import _events, _staves

        def flag(ch, x, y, width):
            return dict(font='Anastasia', size=20, chars=[(ord(ch), 0, (x, y), (x, y, x + 20 * width, y + 6))])

        def beats(up, down):
            spans = [self.spans[0], _symbol('œ', 80, 75), _symbol('œ', 80, 85), up, down,
                     _symbol('œ', 110, 75), _symbol('œ', 110, 85)]
            stems = [_line(83, 55, 83, 75), _line(77, 85, 77, 97.5),
                     _line(113, 58, 113, 75), _line(107, 85, 107, 102)]
            staff, = _staves(self.lines + stems)
            return [q for _, _, _, q, _, _ in _events(spans, staff, 0)]

        up = flag('j', 77, 72.5, .544)
        down = flag('J', 77, 80, .264)
        self.assertEqual(beats(up, down), [0, .5])
        self.assertEqual(beats(up, flag('J', 77, 80, .33)), [])
        self.assertEqual(beats(flag('j', 77, 71, .544), down), [])

    def test_sixteenth_flags_on_opposite_stems(self):
        from bench.direction_reference import _events, _staves

        def flag(ch, x, y, advance):
            return dict(font='Maestro', size=20, chars=[(ord(ch), 0, (x, y), (x, y, x + 20 * advance, y + 6))])

        def beats(down):
            spans = [self.spans[0], _symbol('œ', 80, 62.5), _symbol('œ', 80, 80),
                     flag('r', 83, 49, .296), down, _symbol('œ', 110, 70), _symbol('œ', 110, 82.5)]
            stems = [_line(83, 45, 83, 62.5), _line(77, 80, 77, 97.5),
                     _line(113, 53, 113, 70), _line(107, 82.5, 107, 100)]
            staff, = _staves(self.lines + stems)
            return [q for _, _, _, q, _, _ in _events(spans, staff, 0)]

        self.assertEqual(beats(flag('R', 77, 93.5, .328)), [0, .25])
        self.assertEqual(beats(flag('R', 77, 93.5, .3)), [])
        self.assertEqual(beats(flag('R', 77, 90, .328)), [0])

    def test_legacy_symbols_do_not_add_beats(self):
        from bench.direction_reference import _events, _staves

        def glyph(font, code, x, y, advance):
            dx = 10 * advance
            return dict(font=font, size=20, chars=[(code, 0, (x - dx, y), (x - dx, y - 10, x + dx, y))])

        staff, = _staves(self.paths)

        def beats(*extra):
            return [q for _, _, _, q, _, _ in _events([*self.spans, *extra], staff, 0)]

        self.assertEqual(beats(glyph('Maestro', 0xf063, 52, 80, .422)), [0, 1, 3])
        self.assertEqual(beats(glyph('Maestro', 40, 75, 80, .129), glyph('Maestro', 41, 85, 80, .163)), [0, 1, 3])
        self.assertEqual(beats(glyph('Maestro', 40, 75, 80, .35)), [])
        for code, y in [(0xe003, 68), (0xe004, 92)]:
            self.assertEqual(beats(glyph('Leland', code, 20.5, y, .491)), [0, 1, 3])
            self.assertEqual(beats(glyph('Leland', code, 62, y, .491)), [])
        self.assertEqual(beats(glyph('Anastasia', 45, 84, 97, .300)), [0, 1, 3])
        self.assertEqual(beats(glyph('Anastasia', 45, 84, 97, .275)), [0])
        for font, width in [('Maestro', .3), ('Petrucci', .27)]:
            self.assertEqual(beats(glyph(font, 0xf04f, 78, 92, width)), [0, 1, 3])
            self.assertEqual(beats(glyph(font, 0xf04f, 78, 92, .4)), [])

    def test_slashes_on_a_pitch_cue_before_the_melody(self):
        from bench.direction_reference import _events, _staves

        def cue(ch, x, y):
            return dict(_symbol(ch, x, y), font='Anastasia', size=14)

        spans = [self.spans[0], cue('w', 62, 85), cue('˙', 73, 85), dict(cue('Á', 74, 80), size=20),
                 _symbol('œ', 86, 85), _symbol('œ', 110, 85)]
        stems = [_line(75, 72, 75, 85), _line(89, 68, 89, 85), _line(113, 68, 113, 85)]
        staff, = _staves(self.lines + stems)

        def beats():
            return [q for _, _, _, q, _, _ in _events(spans, staff, 0)]

        self.assertEqual(beats(), [0, 1])
        spans[4] = _symbol('œ', 92, 85)
        remote, = _staves(self.lines + [stems[0], _line(95, 68, 95, 85), stems[2]])
        self.assertFalse(list(_events(spans, remote, 0)))
        sign = _symbol('b', 86, 85)
        self.assertEqual([e[3] for e in _events([*spans, sign], remote, 0)], [0, 1])
        spans[4] = _symbol('œ', 86, 85)
        ison = spans.pop(1)
        self.assertEqual(beats(), [])
        spans.insert(1, ison)
        spans[3] = dict(cue('Á', 79, 80), size=20)
        self.assertEqual(beats(), [])

    def test_beam_with_flat_caps(self):
        points = [(83, 62), (83.25, 62), (113, 59.5), (113, 57), (112.75, 57), (83, 59.5)]
        beam = dict(type='f', rect=(83, 57, 113, 62),
                    items=[('l', a, b) for a, b in zip(points, points[1:])])
        spans = [self.spans[0]] + [_symbol('œ', x) for x in (80, 110, 140)]
        stems = [_line(83, 61, 83, 80), _line(113, 58, 113, 80), self.stems[-1]]
        result, = assignments([self.level], spans, self.lines + stems + [beam])
        self.assertEqual(result['onset'], 1)

    def test_two_beams_in_one_filled_path(self):
        from bench.direction_reference import _beam_paths

        boxes = [(83, 60, 113, 62.5), (83, 64, 113, 66.5)]
        path = dict(type='f', rect=(83, 60, 113, 66.5), items=[('re', b, -1) for b in boxes])
        self.assertEqual(list(_beam_paths(path)), [(*b, 2.5) for b in boxes])

    def test_level_above_the_first_letter_after_a_slur(self):
        from bench.direction_reference import _phrase_start

        events = [(x, 80, 0, beat, 0, 1) for beat, x in enumerate((80, 110, 129))]
        chars = [(ord(ch), 0, (x, 116), (x, 106, x + 5, 116))
                 for ch, x in zip('singverse', [70, 75, 80, 85, 116, 121, 126, 131, 136])]
        lyric = dict(font='Times', size=12, chars=chars)
        self.assertEqual(_phrase_start('mf', 116, 101, [lyric], events, 5), 129)
        self.assertEqual(_phrase_start('mf', 116, 101, [], events, 5), 116)

    def test_pause_after_a_note_and_fermata_above_a_note(self):
        breath = dict(mark='breath-mark', x=126, y=62, staff=3, bar=2, onset=18, voice=2)
        hold = dict(mark='fermata', x=140, y=60)
        result = assignments([breath, hold, self.level], self.spans, self.paths, notes=True)
        self.assertEqual([(m['staff'], m['bar'], m['onset'], m['voice']) for m in result],
                         [(0, 0, 1, 1), (0, 0, 3, 1)])
        # A later rest or unreadable note can receive the breath instead.
        for symbol in ('Œ', 'œ'):
            blocked = self.spans + [_symbol(symbol, 120)]
            self.assertEqual(assignments([breath], blocked, self.paths, notes=True), [])

    def test_paired_commas_before_the_first_chord_on_a_new_system(self):
        lines = [_line(20, y + i, 410, y + i) for y in (70, 140, 210, 280) for i in range(0, 21, 5)]
        bars = [_line(20, y, 20, y + 90) for y in (70, 210)]
        stems = [_line(x - 3, 90, x - 3, 106) for x in (355, 385)]
        spans = [_symbol('&', 28, y + 15) for y in (70, 140, 210, 280)]
        spans += [_symbol('w', 355, 75), _symbol('˙', 355, 90), _symbol('˙', 385, 90), _symbol('œ', 80, 220)]
        marks = [dict(mark='breath-mark', x=x, y=207) for x in (64, 68)]
        paths = lines + stems + bars
        found = assignments(marks, spans, paths, notes=True)
        self.assertEqual([(m['x'], m['staff'], m['voice'], m['onset']) for m in found],
                         [(64, 0, 2, 2), (68, 0, 2, 2)])
        self.assertEqual(assignments(marks[:1], spans, paths, notes=True), [])
        self.assertEqual(assignments(marks, spans, lines + stems, notes=True), [])
        self.assertEqual(assignments(marks, spans + [_symbol('Œ', 402)], paths, notes=True), [])

    def test_pause_inside_a_staff_does_not_change_later_onsets(self):
        spans = self.spans + [_symbol(',', 90, 71)]
        breath = dict(mark='breath-mark', x=90, y=71)
        accent = dict(mark='accent', x=136, y=94)
        labels = assignments([breath, accent], spans, self.paths, notes=True)
        self.assertEqual([(m['placement'], m['onset']) for m in labels], [('above', 0), ('below', 3)])
        level, = assignments([self.level], spans, self.paths)
        self.assertEqual(level['onset'], 3)

    def test_lower_mark_requires_a_distinct_lower_head(self):
        accent = dict(mark='accent', x=80, y=98)
        spans = [_symbol('&', 28, 85), _symbol('w', 80, 75)]
        self.assertEqual(assignments([accent], spans + [_symbol('w', 80, 75)], self.lines, notes=True), [])
        lower, = assignments([accent], spans + [_symbol('w', 80, 85)], self.lines, notes=True)
        self.assertEqual((lower['voice'], lower['placement']), (2, 'below'))

    def test_gradual_change_starts_at_the_first_word(self):
        mark = dict(mark='cresc.', x=140, y=60)
        chars = [(ord(c), 0, (80 + 4*i, 62), (80 + 4*i, 54, 84 + 4*i, 62))
                 for i, c in enumerate('poco a poco cresc.')]
        for run, onset in [(chars, 0), (chars[12:], 3)]:
            phrase = dict(font='Times-Italic', size=10, chars=run)
            result, = assignments([mark], self.spans + [phrase], self.paths)
            self.assertEqual((result['x'], result['bar'], result['onset']), (140, 0, onset))

    def test_gradual_change_at_the_first_note_of_a_measure(self):
        mark = dict(mark='cresc.', x=110, y=60)
        chars = [(ord(c), 0, (80 + 10*i, 62), (80 + 10*i, 54, 90 + 10*i, 62))
                 for i, c in enumerate('cresc.')]
        phrase = dict(font='Times-Italic', size=10, chars=chars)
        timed, = assignments([mark], self.spans + [phrase], self.paths)
        self.assertEqual((timed['x'], timed['target_x'], timed['onset']), (110, 80, 0))

    def test_paired_short_barlines_with_a_small_tilt(self):
        staves = self.lines + [_line(20, y, 410, y) for y in range(150, 171, 5)]
        paths = staves + self.stems + [_line(20, 70, 20, 170)]
        paths.extend(_line(120, y, 120.22, y + 10) for y in (70, 150))
        timed, = assignments([self.level], self.spans, paths)
        self.assertEqual((timed['bar'], timed['onset']), (1, 0))

    def test_numbered_level_starts_with_the_repeated_music(self):
        text = '(Sing three times, 1    , 2    , 3    )'
        chars = [(ord(c), 0, (4*i, 62), (4*i, 54, 4*i + 4, 62)) for i, c in enumerate(text)]
        phrase = dict(font='Times', size=10, chars=chars)
        marks = [dict(mark=m, x=text.index(str(n))*4 + 9, y=60)
                 for n, m in enumerate(('p', 'mp', 'mf'), 1)]
        result = assignments(marks + [self.level], self.spans + [phrase], self.paths)
        self.assertEqual([(m.get('pass_number'), m['onset']) for m in result],
                         [(1, 0), (2, 0), (3, 0), (None, 3)])

    def test_original_geometry_replaces_assignments(self):
        labels = [dict(self.tempo, voice=2, onset=12, bar=7, staff=8), self.level]
        tempo, level = assignments(labels, self.spans, self.paths)
        self.assertEqual(tempo, dict(self.tempo, bar=0, staff=0, voice=1, onset=0, placement='above',
                                     target_x=80, target_y=80))
        self.assertEqual(level, dict(self.level, bar=0, staff=0, voice=1, onset=3, placement='below',
                                     target_x=140, target_y=80))

    def test_unverified_voice(self):
        self.assertEqual(assignments([self.tempo], self.spans + [_symbol('œ', 80, 75)], self.paths), [])
        self.assertEqual(assignments([self.tempo], self.spans, self.paths + [_line(77, 80, 77, 97)]), [])
        self.assertEqual(assignments([self.tempo], self.spans, self.lines), [])

    def test_adjacent_ison_and_long_heading(self):
        ison = _symbol('w', 85, 85)
        self.assertEqual(assignments([self.tempo], self.spans + [ison], self.paths), [])
        fast = dict(mark='fast', x=110, y=48, size=12)
        self.assertEqual(assignments([fast], self.spans, self.paths), [])
        labels = assignments([self.tempo, fast], self.spans, self.paths)
        self.assertEqual([m['onset'] for m in labels], [0, 1])

    def test_duration_and_measure_limits(self):
        for blocker in ('Œ', 'J', '.', 'w'):
            with self.subTest(blocker=blocker):
                self.assertEqual(assignments([self.level], self.spans + [_symbol(blocker, 88)], self.paths), [])
        mark, = assignments([self.level], self.spans, self.paths + [_line(97, 70, 97, 90)])
        self.assertEqual((mark['bar'], mark['onset']), (1, 2))
        beam = dict(type='f', rect=(83, 61, 113, 64), items=[])
        self.assertEqual(assignments([self.level], self.spans, self.paths + [beam]), [])

    def test_beam_on_a_staff_line_does_not_split_the_staff(self):
        from bench.direction_reference import _staves

        segments = [_line(20, 70, 160, 70), _line(108, 70, 141, 70), _line(160, 70, 410, 70)]
        staff, = _staves(segments + self.lines[1:])
        self.assertEqual(staff[:4], (70, 20, 410, 5))
        broken = segments[:2] + [_line(162, 70, 410, 70)]
        self.assertFalse(list(_staves(broken + self.lines[1:])))

    def test_vivo_staff_and_stems_use_filled_rectangles(self):
        def rectangle(box):
            return dict(type='f', rect=box, items=[('re', box, 1)])

        paths = [rectangle((20, y - 0.12, 410, y + 0.12)) for y in range(70, 91, 5)]
        paths.extend(rectangle((x + 2.8, 62, x + 3.2, 80)) for x in (80, 110, 140))
        spans = [dict(s, font='Vivo') for s in [_symbol('&', 28, 90)] + self.spans[1:]]
        level, = assignments([self.level], spans, paths)
        self.assertEqual((level['staff'], level['bar'], level['onset']), (0, 0, 3))
        self.assertFalse(assignments([self.level], spans, paths[1:]))

    def test_petrucci_sixteenth_grace_needs_its_own_stem(self):
        from bench.direction_reference import _grace_symbols

        notes = [(ord('œ'), 0, (100, 80), (100, 76, 103, 80)),
                 (ord('r'), 0, (102.7, 73.75), (102.7, 71, 106.01, 80))]
        spans = [dict(font='Petrucci', size=10, chars=notes)]
        self.assertFalse(_grace_symbols(spans, 70, 5, []))
        result = _grace_symbols(spans, 70, 5, [(103, 71.25, 79.6)])
        self.assertEqual({code for x, y, code in result}, {ord('œ'), ord('r')})

    def test_petrucci_ledger_line_keeps_the_beat(self):
        def ledger(width):
            chars = [(ord('_'), 0, (104, 95), (104, 90, 104 + width, 95))]
            return dict(font='Petrucci', size=30, chars=chars)

        level, = assignments([self.level], self.spans + [ledger(12.69)], self.paths)
        self.assertEqual(level['onset'], 3)
        self.assertFalse(assignments([self.level], self.spans + [ledger(10)], self.paths))

    def test_encore_grace_note_needs_its_slash_and_stem(self):
        from bench.direction_reference import _grace_symbols

        chars = [(ord(c), 0, (100, 80 + width / 100), (100, 71, 100 + width, 80))
                 for c, width in [('œ', 3), ('j', 5.44), ('¯', 5.46)]]
        stems = [(103, 71, 80)]

        def read(parts, lines):
            return _grace_symbols([dict(font='Anastasia', size=10, chars=parts)], 70, 5, lines)

        self.assertEqual(len(read(chars, stems)), 3)
        self.assertFalse(read(chars, []))
        self.assertFalse(read(chars[:2], stems))
        self.assertFalse(read(chars, [(100, 71, 80)]))

    def test_vivo_grace_flag_and_head_share_an_origin(self):
        from bench.direction_reference import _grace_symbols

        notes = [(ord('œ'), 0, (100, 80), (100, 76, 103, 80)),
                 (ord('j'), 0, (100, 80), (100, 71, 100, 80))]
        spans = [dict(font='Vivo', size=10, chars=notes)]
        self.assertFalse(_grace_symbols(spans, 70, 5, []))
        self.assertEqual(_grace_symbols(spans, 70, 5, [(103, 71.5, 79.6)]),
                         {(101.5, 80, ord('œ')), (100, 80, ord('j'))})

    def test_short_barlines_on_joined_staves(self):
        lower = [_line(20, y, 410, y) for y in range(140, 161, 5)]
        lower.extend(_line(x + 3, 132, x + 3, 150) for x in (80, 110, 140))
        spans = self.spans + [_symbol('?', 28, 145)] + [_symbol('œ', x, 150) for x in (80, 110, 140)]
        bass = dict(self.level, y=169)
        wedge = dict(mark='crescendo', x=80, x2=140, y=58)
        hold = dict(mark='fermata', x=140, y=60)
        join = _line(20, 70, 20, 160)
        for start, end in [(67.5, 72.5), (70, 80.2)]:
            with self.subTest(start=start, end=end):
                strokes = [_line(97, start + offset, 97, end + offset) for offset in (0, 70)]
                paths = self.paths + lower + strokes + [join]
                top, bottom = assignments([self.level, bass], spans, paths)
                self.assertEqual((top['bar'], top['onset'], bottom['bar'], bottom['onset']), (1, 2, 1, 1))
                first, = assignments([dict(self.level, x=99)], spans, paths)
                self.assertEqual((first['bar'], first['onset']), (1, 0))
                mark, = assignments([wedge], spans, paths)
                self.assertEqual((mark['bar'], mark['end_bar'], mark['end_onset']), (0, 1, 2))
                note, = assignments([hold], spans, paths, notes=True)
                self.assertEqual((note['bar'], note['onset']), (1, 2))
                for unpaired in (strokes, [strokes[0], join], [strokes[0], _line(97, 140, 97, 155), join]):
                    mark, = assignments([self.level], spans, self.paths + lower + unpaired)
                    self.assertEqual((mark['bar'], mark['onset']), (0, 3))

    def test_repeated_ticks_between_notes_on_three_solo_staves(self):
        paths, spans = [], []
        for top in (70, 150, 230):
            paths.extend(_line(20, y, 410, y) for y in range(top, top + 21, 5))
            paths.append(_line(97, top - 3, 97, top + 3))
            spans.append(_symbol('&', 28, top + 15))
            for x in (80, 110, 140):
                spans.append(_symbol('œ', x, top + 10))
                paths.append(_line(x + 3, top - 8, x + 3, top + 10))
        mark, = assignments([self.level], spans, paths)
        self.assertEqual((mark['bar'], mark['onset']), (1, 1))

        rests = [_symbol('Œ', 102.75, top + 10) for top in (70, 150, 230)]
        mark, = assignments([self.level], spans + rests, paths)
        self.assertEqual((mark['bar'], mark['onset']), (1, 2))

    def test_first_word_of_a_repeat_count_before_a_dashed_bar(self):
        text = 'Sing three times'

        def span(left):
            chars = []
            for i, c in enumerate(text):
                x = left + i * 4
                chars.append((ord(c), 0, (x, 60), (x, 51, x + 4, 60)))
            return dict(font='Times', size=9, chars=chars)

        count = dict(mark='repeat', text=text, size=9, x=138, y=57, onset=0, staff=9)
        dash = [_line(173, y, 173, y + 3.75) for y in (70, 77.5, 85)]
        spans = self.spans + [span(106)]
        label, = assignments([count], spans, self.paths + dash)
        self.assertEqual((label['text'], label['staff'], label['bar'], label['onset']), (text, 0, 0, 1))
        self.assertEqual(assignments([count], spans, self.paths), [])
        self.assertEqual(assignments([dict(count, text='Sing twice')], spans, self.paths + dash), [])
        self.assertEqual(assignments([count], self.spans + [span(115)], self.paths + dash), [])

    def test_dashed_bar_and_stem_across_all_five_lines(self):
        dash = [_line(97, y, 97, y + 3.75) for y in (70, 77.5, 85)]
        spans = [self.spans[0], _symbol('œ', 80, 90), *self.spans[2:]]
        paths = self.lines + [_line(83, 70.5, 83, 89.5)] + self.stems[1:]
        mark, = assignments([self.level], spans, paths)
        self.assertEqual((mark['bar'], mark['onset']), (0, 3))
        mark, = assignments([self.level], spans, paths + dash)
        self.assertEqual((mark['bar'], mark['onset']), (1, 2))

    def test_matching_short_strokes_at_noteheads(self):
        lower = [_line(20, y, 410, y) for y in range(140, 161, 5)]
        strokes = [_line(107, y, 107, y + 10) for y in (70, 140)]
        paths = self.paths + lower + strokes + [_line(20, 70, 20, 160)]
        mark, = assignments([self.level], self.spans, paths)
        self.assertEqual((mark['bar'], mark['onset']), (0, 3))

    def test_unsupported_staff_and_ambiguous_directions(self):
        self.assertEqual(assignments([self.level], self.spans, self.paths[1:]), [])
        self.assertEqual(assignments([self.level], self.spans[1:], self.paths), [])
        for change in (dict(mark='crescendo'), dict(x=124), dict(y=80), dict(y=115)):
            with self.subTest(change=change):
                self.assertEqual(assignments([dict(self.level, **change)], self.spans, self.paths), [])

    def test_joined_staves_and_repeated_strokes(self):
        lower = [_line(20, y, 410, y) for y in range(140, 161, 5)]
        paths = self.paths + lower + [_line(97, 70, 97, 160), _line(100, 70, 100, 160)]
        for n in (80, 110, 140):
            paths += [_line(n + 3, 132, n + 3, 150), _line(n - 3, 155, n - 3, 170)]
        # Each printed line consists of multiple PDF strokes.
        for path in paths[:]:
            x, y, end, bottom = path['rect']
            if x == end:
                paths.append(_line(x + 0.2, y, end + 0.2, bottom))
            else:
                paths.append(_line(x, y + 0.2, end, bottom + 0.2))
        spans = self.spans + [_symbol('?', 28, 145)]
        for x in (80, 110, 140):
            spans += [_symbol('œ', x, 150), _symbol('œ', x, 155)]
        level = dict(self.level, y=129, bar=3, staff=7, onset=4)
        top, bass = assignments([self.level, level], spans, paths)
        self.assertEqual((top['staff'], top['bar'], top['onset']), (0, 1, 2))
        self.assertEqual((bass['staff'], bass['bar'], bass['onset'], bass['placement']), (1, 1, 1, 'above'))

    def test_end_clef_and_change_on_the_previous_staff(self):
        lower = [_line(20, y, 410, y) for y in range(140, 161, 5)]
        stems = [_line(83, 130, 83, 150), _line(143, 130, 143, 150)]
        spans = self.spans + [_symbol('?', 28, 145), _symbol('œ', 80, 150), _symbol('œ', 140, 150)]
        level = dict(self.level, y=170)
        for x, expected in [(395, [0, 1]), (93, [1])]:
            change = dict(_symbol('?', x, 75), size=15)
            labels = assignments([self.level, level], [*spans, change], self.paths + lower + stems)
            self.assertEqual([label['staff'] for label in labels], expected)
        extra = dict(_symbol('?', 395, 53), size=15)
        self.assertEqual(assignments([level], [*spans, extra], self.paths + lower + stems), [])

    def test_missing_staff_and_unverified_lower_voice(self):
        extra_clef = _symbol('?', 28, 25)
        self.assertEqual(assignments([self.level], self.spans + [extra_clef], self.paths), [])
        spans = self.spans + [_symbol('œ', 80, 85)]
        paths = self.paths[:-1] + [_line(77, 85, 77, 102), _line(137, 80, 137, 97)]
        self.assertEqual(assignments([self.level], spans, paths), [])

    def test_hairpin_needs_both_attacks(self):
        wedge = dict(mark='crescendo', x=80, y=55, x2=140, end_onset=12, end_bar=5)
        paths = self.paths + [_line(97, 70, 97, 90)]
        mark, = assignments([wedge], self.spans, paths)
        self.assertEqual((mark['bar'], mark['onset'], mark['end_bar'], mark['end_onset']), (0, 0, 1, 2))
        for end in (80, 126, 200):
            self.assertEqual(assignments([dict(wedge, x2=end)], self.spans, paths), [])

    def test_bar_after_opening_repeat_and_dotted_ledger_note(self):
        spans = self.spans + [_symbol('.', 56, 77.5), _symbol('.', 56, 82.5)]
        paths = self.paths + [_line(50, 70, 50, 90), _line(53, 70, 53, 90), _line(97, 70, 97, 90)]
        mark, = assignments([self.level], spans, paths)
        self.assertEqual((mark['bar'], mark['onset']), (1, 2))
        spans[2] = _symbol('˙', 110, 100)
        paths[6] = _line(113, 82, 113, 100)
        mark, = assignments([self.level], spans, paths)
        self.assertEqual(mark['onset'], 2)
        dotted, = assignments([self.level], spans + [_symbol('.', 117, 98)], paths)
        self.assertEqual(dotted['onset'], 3)

    def test_leading_rests_shift_the_first_note(self):
        rests = [_symbol('Ó', 48), _symbol('Ó', 48), _symbol('Œ', 65)]
        level = dict(self.level, x=80)
        mark, = assignments([level], self.spans + rests, self.paths)
        self.assertEqual(mark['onset'], 3)
        mark, = assignments([level], self.spans + [_symbol('‰', 58)], self.paths)
        self.assertEqual(mark['onset'], 0.5)
        for ambiguous in (_symbol('Œ', 49), _symbol('Œ', 80), _symbol('.', 54)):
            self.assertEqual(assignments([level], self.spans + rests + [ambiguous], self.paths), [])

    def test_dot_at_a_displaced_half_note(self):
        from bench.direction_reference import _attacks

        heads = [(80, 80, 1), (86, 80, 2), (110, 75, 1), (130, 70, 1), (155, 70, 1), (155, 80, 1)]
        stems = [(83, 63, 80), (83, 80, 97), (113, 58, 75), (133, 53, 70), (158, 53, 70), (152, 80, 97)]

        def beats(dots, targets=None):
            return [q for _, _, q, _ in _attacks(heads, stems, [], [], 5, True, [], dots, targets=targets)]

        self.assertEqual(beats([(92.5, 82.5, 0)], {}), [0, 1, 2, 3])
        self.assertEqual(beats([(92.5, 82.5, 0)]), [0, 3])
        self.assertEqual(beats([(88, 82.5, 0)]), [0])
        self.assertEqual(beats([]), [0, 2, 3])

    def test_dot_between_two_voices_that_meet_at_the_next_chord(self):
        from bench.direction_reference import _attacks

        heads = [(80, 75, 1), (80, 80, 2), (110, 75, 1), (130, 70, 1), (155, 70, 1), (155, 80, 1)]
        stems = [(83, 58, 75), (77, 80, 97), (113, 58, 75), (133, 53, 70), (158, 53, 70), (152, 80, 97)]
        dot = (86.5, 77.5, 0)

        def beats(notes, lines, extra=()):
            return [q for _, _, q, _ in _attacks(notes, lines, [], [], 5, True, [], [dot, *extra])]

        self.assertEqual(beats(heads, stems), [0, 3])
        self.assertEqual(beats(heads[:4], stems), [0])
        self.assertEqual(beats(heads, stems, [(117, 75, 0)]), [0])
        self.assertEqual(beats(heads, stems + [(107, 75, 92)]), [0])
        self.assertEqual(beats([(80, 75, 2), *heads[1:3], *heads[4:]], stems), [0, 3])

    def test_close_heads_need_two_stems_on_one_beam(self):
        from bench.direction_reference import _attacks

        heads = [(80, 85, 1), (93, 90, 1), (126, 95, 1)]
        strokes = [(86, 50, 85), (99, 50, 90), (132, 60, 95)]
        beam = (85, 48, 100, 53, 5)

        def check(stems, beams):
            return list(_attacks(heads, stems, beams, [], 10, False, [], []))

        self.assertEqual([p[2] for p in check(strokes, [beam])], [0, 0.5, 1])
        self.assertEqual(check(strokes, []), [])
        self.assertEqual(check(strokes[1:], [beam]), [])
        # Opposing stems can identify a chord with offset heads.
        self.assertEqual(check(strokes + [(87, 90, 123)], [beam]), [(80, 85, 0, 2)])
        self.assertEqual(check(strokes, [(85, 48, 100, 53, 1)]), [])

    def test_paired_flags_and_dots(self):
        pair = [_symbol('œ', 80, 85), _symbol('j', 86, 67), _symbol('J', 80, 97)]
        paths = self.paths + [_line(77, 85, 77, 102)]
        mark, = assignments([self.level], self.spans + pair, paths)
        self.assertEqual(mark['onset'], 2.5)
        dotted = pair + [_symbol('.', 91, 78), _symbol('.', 87, 87)]
        mark, = assignments([self.level], self.spans + dotted, paths)
        self.assertEqual(mark['onset'], 2.75)
        for ambiguous in (pair[:-1], dotted[:-1], pair + [_symbol('j', 86, 67)]):
            self.assertEqual(assignments([self.level], self.spans + ambiguous, paths), [])

    def test_two_heads_share_the_upper_stem_above_a_lower_voice(self):
        from bench.direction_reference import _attacks

        heads = [(100, 70, 1), (100, 80, 1), (100, 85, 1), (130, 75, 1), (130, 95, 1)]
        strokes = [(103, 55, 79), (97, 86, 100), (133, 60, 75), (127, 95, 110)]
        chords = {}

        def times(notes, lines, dots=()):
            return [beat for _, _, beat, _ in _attacks(notes, lines, [], [], 5, True, [], dots, chords=chords)]

        self.assertEqual(times(heads, strokes), [0, 1])
        self.assertEqual(chords, {(100, 70): 1, (100, 80): 1, (100, 85): 2})
        self.assertEqual(times(heads, strokes, [(106, y, 0) for y in (70, 80, 87.5)]), [0, 1.5])
        self.assertEqual(times(heads, strokes[1:]), [])
        self.assertEqual(times(heads, strokes[:1] + strokes[2:]), [])
        self.assertEqual(times([(100, 70, 2)] + heads[1:], strokes), [])

    def test_lower_pair_with_a_shared_pitch_only_labels_the_separate_note(self):
        from bench.direction_reference import _attacks

        heads = [(100, 70, 1), (100, 70, 1), (100, 85, 1), (130, 75, 1), (130, 95, 1)]
        lines = [(103, 55, 69), (97, 71, 100), (133, 60, 75), (127, 95, 110)]
        chords = {}
        events = list(_attacks(heads, lines, [], [], 5, True, [], [], chords=chords))
        self.assertEqual([beat for _, _, beat, _ in events], [0, 1])
        self.assertEqual(chords, {(100, 85): 2})
        self.assertEqual(list(_attacks(heads, lines + [(97, 70, 101)], [], [], 5, True, [], [])), [])

    def test_a_half_note_can_share_a_pitch_with_a_whole_note(self):
        from bench.direction_reference import _attacks

        heads = [(100, 70, 2), (101, 80, 4), (109, 80, 2), (140, 75, 2), (140, 95, 2)]
        strokes = [(103, 56, 70), (106, 80, 95), (143, 60, 75), (137, 95, 110)]

        def times(notes, lines):
            return [beat for _, _, beat, _ in _attacks(notes, lines, [], [], 5, True, [], [])]

        self.assertEqual(times(heads, strokes), [0, 2])
        self.assertEqual(times(heads, strokes[:1] + strokes[2:]), [0])
        self.assertEqual(times(heads[:2] + [(109, 85, 2)] + heads[3:], strokes), [0])

    def test_a_shared_rest_between_chords_requires_both_voices_to_stop(self):
        from bench.direction_reference import _attacks

        heads = [(100, 70, 1), (100, 85, 1), (150, 75, 1), (150, 85, 1)]
        stems = [(103, 53, 70), (97, 85, 102), (153, 57, 75), (147, 85, 100)]

        def times(notes, rests, symbols=()):
            return [beat for _, _, beat, _ in _attacks(notes, stems, [], [], 5, True, rests, symbols)]

        self.assertEqual(times(heads, [(125, 1)]), [0, 2])
        self.assertEqual(times(heads, [(125, 1), (125.2, 1)]), [0, 2])
        self.assertEqual(times(heads, [(125, 1)], [(130, 80, 0)]), [0])
        self.assertEqual(times(heads, [(145, 1)]), [0])
        self.assertEqual(times(heads[:-1], [(125, 1)]), [0])
        self.assertEqual(times([(100, 70, 2), *heads[1:]], [(125, 1)]), [0])

    def test_one_melody_before_the_first_chord_can_use_down_stems(self):
        from bench.direction_reference import _attacks

        heads = [(100, 70, 1), (125, 75, 1), (150, 75, 1), (150, 85, 1)]
        stems = [(97, 70, 90), (122, 75, 92), (153, 57, 75), (147, 85, 100)]

        def times(notes, lines, **kwargs):
            return [beat for _, _, beat, _ in _attacks(
                notes, lines, [], [], 5, True, kwargs.get('rests', []), [], targets={}, top=kwargs.get('top', 70))]

        self.assertEqual(times(heads, stems), [0, 1, 2])
        self.assertEqual(times(heads, stems, top=58), [])
        self.assertEqual(times(heads, stems, rests=[(75, 1)]), [])
        self.assertEqual(times([heads[0], (110, 75, 1), *heads[2:]], stems), [])
        self.assertEqual(times(heads[:1], stems), [])
        self.assertEqual(times([(100, 65, 1), *heads], [(103, 50, 65), *stems]), [0])

    def test_one_voice_can_play_a_chord_during_a_held_note(self):
        from bench.direction_reference import _attacks

        heads = [(100, 70, 2), (100, 85, 1), (125, 80, 1), (125, 95, 1), (150, 75, 1), (150, 85, 1)]
        stems = [(103, 54, 70), (97, 85, 102), (153, 57, 75), (147, 85, 100)]

        def times(lines):
            chords = {}
            attacks = _attacks(heads, stems + lines, [], [], 5, True, [], [], targets={}, chords=chords)
            return [a[2] for a in attacks], chords

        self.assertEqual(times([(122, 80, 110)]), ([0, 1, 2], {(125, 80): 2, (125, 95): 2}))
        self.assertEqual(times([(128, 65, 95)]), ([0], {}))
        self.assertEqual(times([(122, 80, 110), (128, 65, 80)]), ([0], {}))
        self.assertEqual(times([]), ([0], {}))

    def test_two_voices_after_a_held_note(self):
        spans = [self.spans[0], _symbol('œ', 80), _symbol('˙', 81, 85), _symbol('œ', 110),
                 _symbol('œ', 140), _symbol('œ', 140, 85)]
        paths = self.paths + [_line(78, 85, 78, 102), _line(137, 85, 137, 102)]
        mid = dict(self.level, x=110)
        level, = assignments([mid, self.level], spans, paths)
        self.assertEqual((level['x'], level['onset']), (140, 2))
        # The lower voice cannot start another note during the half note.
        down = paths[:6] + [_line(107, 80, 107, 97)] + paths[7:]
        self.assertEqual(assignments([self.level], spans, down), [])
        spans[1:3] = [_symbol('˙', 80), _symbol('œ', 81, 85)]
        level, = assignments([mid, self.level], spans, down)
        self.assertEqual((level['x'], level['onset']), (140, 2))
        self.assertEqual(assignments([self.level], spans, paths), [])

    def test_two_beamed_eighths_against_one_quarter(self):
        spans = [*self.spans[:2], _symbol('œ', 80, 85), _symbol('œ', 110),
                 _symbol('œ', 140), _symbol('œ', 140, 85)]
        paths = self.paths + [_line(77, 85, 77, 102), _line(137, 85, 137, 102)]
        beam = dict(type='f', rect=(83, 61, 113, 63.5), items=[('re', (83, 61, 113, 63.5), 1)])
        level, = assignments([self.level], spans, paths + [beam])
        self.assertEqual(level['onset'], 1)
        ambiguous = spans + [_symbol('.', 87, 82.5)]
        self.assertEqual(assignments([self.level], ambiguous, paths + [beam]), [])

    def test_opening_repeat_after_a_meter_change(self):
        paths = self.paths + [_line(x, 70, x, 90) for x in (88, 102, 126)]
        dots = [_symbol('.', 106, 77.5), _symbol('.', 106, 82.5)]
        digits = [_symbol('2', 96, 75), _symbol('4', 96, 85)]
        level, = assignments([self.level], self.spans + dots + digits, paths)
        self.assertEqual((level['bar'], level['onset']), (2, 0))
        for incomplete in (dots, digits, digits + dots[:1]):
            level, = assignments([self.level], self.spans + incomplete, paths)
            self.assertEqual(level['bar'], 3)

    def test_opening_level_and_change_at_a_barline(self):
        paths = self.paths + [_line(97, 70, 97, 90)]
        level = dict(self.level, x=98)
        mark, = assignments([level], self.spans, paths)
        self.assertEqual((mark['bar'], mark['onset']), (1, 0))
        self.assertEqual(assignments([dict(level, mark='cresc.')], self.spans, paths), [])

    def test_return_to_tempo_above_two_notes(self):
        chars = [(ord(c), 0, (110 + i * 5, 53), (110 + i * 5, 46, 115 + i * 5, 53))
                 for i, c in enumerate('a tempo')]
        spans = self.spans + [dict(font='Times', size=9, chars=chars)]
        labels = assignments([self.tempo, dict(mark='a-tempo', x=127.5, y=50)], spans, self.paths)
        self.assertEqual([(m['mark'], m['onset']) for m in labels], [('metronome', 0), ('a-tempo', 1)])

    def test_return_to_tempo_on_a_later_staff_with_a_slurred_entry(self):
        chars = [(ord(c), 0, (88 + i * 5, 127), (88 + i * 5, 118, 93 + i * 5, 127))
                 for i, c in enumerate('(a tempo)')]
        spans = self.spans + [_symbol('&', 28, 155), _symbol('œ', 80, 150), _symbol('œ', 110, 150),
                              dict(font='Times', size=9, chars=chars)]
        paths = self.paths + [_line(20, y, 410, y) for y in range(140, 161, 5)]
        paths += [_line(x, 132, x, 150) for x in (83, 113)]
        slur = dict(type='fs', rect=(80, 154, 110, 160), items=[
            ('c', (80, 154), (90, 160), (100, 160), (110, 154)),
            ('c', (110, 154), (100, 159), (90, 159), (80, 154))])
        quicker = dict(mark='quicker', x=80, y=56)
        normal = dict(mark='a-tempo', x=110.5, y=124)
        found = assignments([quicker, normal], spans, paths + [slur])
        self.assertEqual([(m['mark'], m['staff'], m['onset']) for m in found],
                         [('quicker', 0, 0), ('a-tempo', 1, 0)])
        self.assertEqual(assignments([normal], spans, paths + [slur]), [])
        self.assertEqual([m['mark'] for m in assignments([quicker, normal], spans, paths)], ['quicker'])

    def test_tempo_phrase_starts_over_the_second_attack(self):
        for name, text in [('ritardando', 'poco rit.'), ('a-tempo', '(a tempo)')]:
            chars = [(ord(c), 0, (111 + i * 5, 127), (111 + i * 5, 118, 116 + i * 5, 127))
                     for i, c in enumerate(text)]
            spans = self.spans + [_symbol('&', 28, 155), _symbol('œ', 80, 150), _symbol('˙', 110, 150),
                                  _symbol('œ', 140, 150), dict(font='Times', size=9, chars=chars)]
            paths = self.paths + [_line(20, y, 410, y) for y in range(140, 161, 5)]
            paths += [_line(x, 132, x, 150) for x in (83, 113, 143)]
            mark = dict(mark=name, x=133.5, y=124)
            result, = assignments([mark], spans, paths)
            self.assertEqual((result['staff'], result['onset'], result['text']), (1, 1, text))
            self.assertEqual(assignments([dict(mark, x=137)], spans, paths), [])
            self.assertEqual(assignments([mark], spans[:-1], paths), [])
            self.assertEqual(assignments([mark], spans, paths[:-2]), [])

    def test_ending_title_above_the_first_note(self):
        title = dict(mark='repeat', text='3rd Ending', x=88, y=48)
        result, = assignments([title], self.spans, self.paths)
        self.assertEqual((result['staff'], result['bar'], result['onset'], result['target_x']), (0, 0, 0, 80))
        self.assertFalse(assignments([dict(title, x=155)], self.spans, self.paths))
        self.assertFalse(assignments([dict(title, text='3 times')], self.spans, self.paths))

    def test_two_ritardandos_after_the_last_eighth(self):
        lower = [_line(20, y, 410, y) for y in range(145, 166, 5)]
        paths = self.lines + lower + [_line(20, 70, 20, 165)]
        spans, marks = [], []
        for y in (70, 145):
            paths.extend([_line(368, y - 12, 368, y + 5), _line(362, y + 15, 362, y + 31)])
            spans.extend([_symbol('&', 28, y + 15), _symbol('œ', 365, y + 5), _symbol('œ', 365, y + 15)])
            chars = [(ord(c), 0, (397 + 3 * i, y - 6), (397 + 3 * i, y - 14, 400 + 3 * i, y - 6))
                     for i, c in enumerate('rit.')]
            spans.append(dict(font='Times', size=10, chars=chars))
            marks.append(dict(mark='ritardando', x=403, y=y - 9))
        spans.append(_symbol('œ', 390, 85))
        beam = (362, 99, 387, 101.5)
        paths.extend([_line(387, 85, 387, 101), dict(type='f', rect=beam, items=[('re', beam)])])
        labels = assignments(marks, spans, paths)
        self.assertEqual([(m['staff'], m['voice'], m['onset']) for m in labels], [(0, 2, .5), (1, 1, .5)])
        self.assertEqual(assignments(marks, spans, paths[:-1]), [])
        self.assertEqual(assignments(marks[:1], spans, paths), [])
        self.assertEqual(assignments(marks, spans + [_symbol('œ', 403)], paths), [])
        self.assertEqual(assignments(marks, spans, [p for p in paths if p['rect'] != (20, 70, 20, 165)]), [])

    def test_ritardando_before_a_new_time_signature(self):
        chars = [(ord(c), 0, (150 + i * 3, y), (150 + i * 3, y - 8, 153 + i * 3, y))
                 for y in (60, 165) for i, c in enumerate('rit.')]
        word = dict(font='Times', size=10, chars=chars)
        mark = dict(mark='ritardando', x=156, y=57)
        paths = self.paths + [_line(170, 70, 170, 90), _line(213, 62, 213, 80)]
        spans = self.spans + [_symbol('œ', 210), word, _symbol('2', 180, 75), _symbol('4', 180, 85)]
        result, = assignments([mark], spans, paths)
        self.assertEqual((result['bar'], result['onset'], result['text']), (0, 3, 'rit.'))
        self.assertEqual(assignments([mark], spans[:-1], paths), [])
        self.assertEqual(assignments([mark], spans, self.paths), [])
        self.assertEqual(assignments([dict(mark, x=169)], spans, paths), [])

    def test_tempo_heading_with_metronome(self):
        words = dict(mark='allegro', x=45, y=48)
        equation = dict(self.tempo, x=110)
        labels = assignments([words, equation], self.spans, self.paths)
        self.assertEqual([m['mark'] for m in labels], ['allegro'])

    def test_word_after_an_opening_metronome(self):
        words = dict(mark='dynamic', x=99, y=48)
        spans = [*self.spans[:2], _symbol('˙', 99), self.spans[-1]]
        paths = self.lines + [self.stems[0], _line(102, 62, 102, 80), self.stems[-1]]
        labels = assignments([self.tempo, words], spans, paths)
        self.assertEqual([(m['mark'], m['onset']) for m in labels], [('metronome', 0), ('dynamic', 0)])

    def test_close_systems_keep_the_pitches_on_their_own_staff(self):
        from bench.direction_reference import _events, _pitch_band, _staves

        lower = [_line(20, y, 410, y) for y in range(105, 126, 5)]
        paths = self.paths + lower + [_line(83, 100, 83, 120), _line(113, 100, 113, 120)]
        spans = [*self.spans, _symbol('œ', 64, 90), _symbol('&', 28, 120),
                 _symbol('œ', 80, 120), _symbol('œ', 110, 120)]
        staves = list(_staves(paths))
        self.assertEqual(len(staves), 2)
        band = _pitch_band(staves, 1)
        self.assertEqual(band, (97.5, 145))
        self.assertEqual([q for _, _, _, q, _, _ in _events(spans, staves[1], 1, band=band)], [0, 1])
        level, = assignments([dict(self.level, x=110, y=139)], spans, paths)
        self.assertEqual((level['staff'], level['onset']), (1, 1))
        self.assertEqual(assignments([dict(self.level, x=110, y=98)], spans, paths), [])
        crowded = [_line(20, y, 410, y) for y in range(100, 121, 5)]
        self.assertEqual(list(_staves(self.paths + crowded)), [])

    def test_close_staves_and_a_shared_gap(self):
        lower = [_line(20, y, 410, y) for y in range(115, 136, 5)]
        paths = self.paths + lower + [_line(83, 107, 83, 125)]
        spans = self.spans + [_symbol('?', 28, 120), _symbol('œ', 80, 125)]
        level = dict(self.level, x=80, y=150)
        mark, = assignments([level], spans, paths)
        self.assertEqual((mark['staff'], mark['placement']), (1, 'below'))
        self.assertEqual(assignments([dict(level, y=102)], spans, paths), [])

    def test_lower_whole_ison_can_overlap_either_side_of_the_melody(self):
        for x in (76, 82):
            level, = assignments([self.level], self.spans + [_symbol('w', x, 85)], self.paths)
            self.assertEqual(level['onset'], 3)

    def test_small_chant_head_and_shared_quarter(self):
        def cue(ch, x, y):
            return dict(_symbol(ch, x, y), size=14, font='Anastasia')

        for head in (cue('œ', 79, 80), cue('˙', 70, 85), _symbol('œ', 80)):
            level, = assignments([self.level], self.spans + [head], self.paths)
            self.assertEqual(level['onset'], 3)
        for head in (cue('œ', 79, 85), cue('˙', 55, 85)):
            self.assertEqual(assignments([self.level], self.spans + [head], self.paths), [])

    def test_uniform_small_heads_and_mixed_cue(self):
        heads = [dict(s, size=16.5) for s in self.spans[1:]]
        for font in ('Maestro', 'EngraverFontSet', 'Petrucci'):
            spans = [self.spans[0], *(dict(h, font=font) for h in heads)]
            mark, = assignments([self.level], spans, self.paths)
            self.assertEqual(mark['onset'], 3)
        mixed = [self.spans[0], heads[0], *self.spans[2:]]
        self.assertEqual(assignments([self.level], mixed, self.paths), [])

    def test_private_music_subset(self):
        chars = []
        for code, x, y, width in ((0xf026, 28, 85, 13.52), (0xf0cf, 80, 80, 5.84), (0xf0fa, 110, 80, 5.84)):
            chars.append((code, 0, (x - width / 2, y), (x - width / 2, y - 8, x + width / 2, y)))
        span = dict(font='CIDFont+X', size=20, chars=chars)
        mark, = assignments([dict(self.level, x=110)], [span], self.paths)
        self.assertEqual(mark['onset'], 1)
        self.assertEqual(assignments([self.tempo], [dict(span, chars=chars[1:])], self.paths), [])

    def test_remapped_petrucci_outlines(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from bench.direction_reference import _music_spans

        page = Mock()
        page.get_fonts.return_value = [(1, 'ttf', '', 'AAAA+Petrucci')]
        page.parent.extract_font.return_value = ('', '', '', b'subset')
        dark = np.full((32, 38), 255, dtype=np.uint8)
        ring = dark.copy()
        ring[5:27, 3:35] = 0

        def image(samples):
            pic = Mock()
            pic.fz_pixmap_width.return_value = 38
            pic.fz_pixmap_height.return_value = 32
            pic.fz_pixmap_samples_memoryview.return_value = memoryview(samples)
            return pic

        span = dict(font='Petrucci', size=20, chars=[
            (ord(c), gid, (x, 80), (x, 72, x + width, 80))
            for c, gid, x, width in [('!', 1, 80, 5.84), ('%', 2, 110, 5.84), ('%', 2, 115, 2.48)]])
        with patch('pymupdf.Font') as make:
            font = make.return_value
            font.glyph_count = 3
            font.this.fz_advance_glyph.return_value = 0.292
            font.this.fz_render_glyph_pixmap.side_effect = lambda i, *_: image(dark if i == 1 else ring)
            music, = _music_spans([span], page)
            self.assertEqual([chr(c[0]) for c in music['chars']], ['œ', '˙', '%'])
            # The same index cannot specify a duration if the two subsets disagree.
            page.get_fonts.return_value.append((2, 'ttf', '', 'BBBB+Petrucci'))
            font.this.fz_render_glyph_pixmap.side_effect = [image(dark), image(dark), image(ring), image(ring)]
            music, = _music_spans([span], page)
            self.assertEqual(music['chars'], span['chars'])

    def test_shared_dot_and_whole_note_spacing(self):
        from bench.direction_reference import _lengths

        stems = [(85, 50, 80), (75, 80, 115)]
        self.assertEqual(_lengths([(80, 1), (80, 1)], stems, [], [], [(92, 76, 0)], 80, 10), [1.5, 1.5])
        self.assertIsNone(_lengths([(80, 1), (85, 1)], stems, [], [], [(92, 83, 0)], 80, 10))
        self.assertEqual(_lengths([(80, 4)], [None], [], [], [(97, 83, 0)], 80, 10), [6])
        self.assertIsNone(_lengths([(80, 1)], stems[:1], [], [], [(97, 83, 0)], 80, 10))

    def test_petrucci_subset_with_equal_head_widths(self):
        chars = []
        for ch, x, y, width in (('!', 28, 85, 13.52), ('*', 43, 75, 6.60), (')', 43, 85, 6.96),
                                ('$', 57, 77.5, 2.48), ('$', 57, 82.5, 2.48),
                                ('%', 80, 80, 5.84), ('&', 110, 80, 5.84)):
            chars.append((ord(ch), 0, (x - width / 2, y), (x - width / 2, y - 8, x + width / 2, y)))
        span = dict(font='Petrucci', size=20, chars=chars)
        paths = self.paths + [_line(50, 70, 50, 90), _line(54, 70, 54, 90)]
        # Both heads need stems. The first duration can be one or two beats.
        first, = assignments([dict(self.level, x=x) for x in (80, 110)], [span], paths)
        self.assertEqual((first['bar'], first['onset'], first['target_x']), (0, 0, 80))
        self.assertEqual(assignments([self.tempo], [span], self.paths), [])
        self.assertEqual(assignments([self.tempo], [span], paths[:5] + paths[6:]), [])

    def test_repeat_in_the_middle_of_a_staff(self):
        dots = [_symbol('.', 103, y) for y in (77.5, 82.5)]
        paths = self.paths + [_line(x, 70, x, 90) for x in (95, 100)]
        for signs in (dots, dots * 2):
            level, = assignments([self.level], self.spans + signs, paths)
            self.assertEqual((level['bar'], level['onset']), (1, 2))
        self.assertEqual(assignments([self.level], self.spans + dots[:1], paths), [])
        # The augmentation dot belongs to the note before the barline.
        first = dict(self.level, x=80)
        mark, = assignments([first], self.spans + dots + [_symbol('.', 86, 78)], paths)
        self.assertEqual((mark['bar'], mark['onset']), (0, 0))

    def test_opening_repeat_dots_and_augmentation_dots(self):
        dots = [_symbol('.', 56, 77.5), _symbol('.', 56, 82.5)]
        paths = self.paths + [_line(50, 70, 50, 90), _line(53, 70, 53, 90)]
        level, = assignments([self.level], self.spans + dots + [_symbol('.', 87, 78)], paths)
        self.assertEqual((level['bar'], level['onset']), (0, 3.5))
        self.assertEqual(assignments([self.level], self.spans + dots, self.paths), [])

    def test_horizontal_and_sloped_beams(self):
        heads = [*self.spans[:2], _symbol('œ', 110), self.spans[-1]]
        block = dict(type='f', rect=(83, 61, 113, 63.5), items=[('re', (83, 61, 113, 63.5), 1)])
        slope = dict(type='f', rect=(83, 61, 113, 64.5), items=[
            ('l', (83, 61), (113, 62)), ('l', (113, 62), (113, 64.5)), ('l', (113, 64.5), (83, 63.5))])
        strokes = dict(type='s', rect=(83, 61, 113, 63.5), items=[
            ('l', (83, 61 + i / 10), (113, 61 + i / 10)) for i in range(26)])
        for beam in (block, slope, strokes):
            mark, = assignments([self.level], heads, self.paths + [beam])
            self.assertEqual(mark['onset'], 1)
        self.assertEqual(assignments([self.level], heads, self.paths + [slope, block]), [])
        self.assertEqual(assignments([self.level], self.spans, self.paths + [block]), [])

    def test_page_background_preserves_note_durations(self):
        box = (0, 0, 612, 792)
        lines = [_line(0, 0, 612, 0), _line(612, 0, 612, 792), _line(612, 792, 0, 792), _line(0, 792, 0, 0)]
        for items in [[('re', box)], [line['items'][0] for line in lines]]:
            background = dict(type='f', rect=box, items=items)
            mark, = assignments([self.level], self.spans, self.paths + [background])
            self.assertEqual(mark['onset'], 3)

    def test_triplet_on_a_long_beam(self):
        spans = [self.spans[0]] + [_symbol('œ', x) for x in (80, 135, 190, 240)]
        paths = self.lines + [_line(x + 3, 62, x + 3, 80) for x in (80, 135, 190, 240)]
        paths.extend(_line(83, 61 + i / 10, 193, 61 + i / 10) for i in range(26))
        raised = dict(_symbol('3', 138, 52.5), size=8, font='Times')
        mark, = assignments([dict(self.level, x=240)], spans + [raised], paths)
        self.assertEqual(mark['onset'], 1)
        for x, time in [(138, 2 / 3), (170, 1)]:
            three = dict(_symbol('3', x, 59), size=8, font='Times')
            mark, = assignments([dict(self.level, x=190)], spans + [three], paths)
            self.assertEqual(mark['onset'], time)
        mark, = assignments([dict(self.level, x=240)], spans + [dict(_symbol('3', 138, 59), size=8, font='Times')], paths)
        self.assertEqual(mark['onset'], 1)

    def test_inner_beam_can_start_midway_along_a_sloped_outer_beam(self):
        from bench.direction_reference import _beam_count

        outer = (80, 90, 120, 97.5, 2.5)
        inner = (100, 88.75, 120, 93.75, 2.5)
        stems = [(80, 76, 91.25), (100, 80, 93.75), (120, 82, 96.25)]
        self.assertEqual([_beam_count(s, stems, [outer, inner], 5) for s in stems], [1, 2, 2])
        self.assertIsNone(_beam_count(stems[1], stems, [outer, (100, 85, 120, 93.75, 2.5)], 5))
        self.assertIsNone(_beam_count(stems[1], stems[:-1], [outer, inner], 5))

    def test_beam_order_cannot_change_two_equal_sixteenth_notes(self):
        from bench.direction_reference import _beam_count

        beams = [(80, 90, 100, 92.5, 2.5), (80, 94, 100, 96.5, 2.5)]
        stems = [(80, 80, 95), (100, 80, 95)]
        for order in (beams, list(reversed(beams))):
            self.assertEqual([_beam_count(s, stems, order, 5) for s in stems], [2, 2])

    def test_large_background_rectangle_can_cross_a_stem_or_a_beam(self):
        from bench.direction_reference import _beam_count

        stems = [(80, 78, 90), (110, 84, 100)]
        rectangle = (68, 82, 114, 94, 12)
        beam = (80, 88.75, 110, 101.25, 2.5)
        self.assertEqual(_beam_count(stems[0], stems, [rectangle], 5), 0)
        self.assertEqual(_beam_count(stems[0], stems, [rectangle, beam], 5), 1)
        self.assertIsNone(_beam_count(stems[0], stems, [(68, 82, 114, 94, 0)], 5))
        self.assertIsNone(_beam_count(stems[0], stems, [(76, 82, 81, 94, 12)], 5))

    def test_two_voices_can_share_an_eighth_rest_before_a_chord(self):
        from bench.direction_reference import _attacks

        heads = [(100, 70, 2), (100, 85, 2), (150, 75, 1), (150, 85, 1)]
        stems = [(103, 53, 70), (97, 85, 102), (153, 57, 75), (147, 85, 100)]

        def times(notes, rests):
            return [beat for _, _, beat, _ in _attacks(notes, stems, [], [], 5, True, rests, [])]

        self.assertEqual(times(heads, [(125, .5)]), [0, 2.5])
        self.assertEqual(times(heads, [(125, .5), (125.2, .5)]), [0, 2.5])
        self.assertEqual(times(heads[:-1], [(125, .5)]), [0])
        self.assertEqual(times([(100, 70, 1), *heads[1:]], [(125, .5)]), [0])

    def test_one_singer_can_rest_as_the_other_singer_moves(self):
        from bench.direction_reference import _attacks

        heads = [(100, 58, 1), (120, 60, 1), (145, 59, 2), (145, 80, 2)]
        stems = [(103, 42, 58), (123, 43, 60), (148, 43, 59), (142, 80, 98)]

        def times(notes, lines=stems, targets=None):
            return [beat for _, _, beat, _ in _attacks(
                notes, lines, [], [], 5, True, [(100, 2)], [], targets=targets, top=60)]

        self.assertEqual(times(heads, targets={}), [0, 1, 2])
        self.assertEqual(times(heads), [])
        self.assertEqual(times([(100, 70, 1), *heads[1:]], [(103, 53, 70), *stems[1:]], {}), [])
        self.assertEqual(times(heads, [(97, 58, 74), *stems[1:]], {}), [])
        lower = {}
        self.assertEqual(times([(100, 82, 2), *heads[2:]], [(97, 82, 98), *stems[2:]], lower), [0, 2])
        self.assertEqual(lower, {(100, 82): 100})

    def test_rest_and_ison_share_a_column_before_two_evenly_spaced_quarters(self):
        from bench.direction_reference import _before_chant

        heads = [(80, 92, 4), (128, 92, 1), (175, 89, 1)]
        self.assertEqual(list(_before_chant(heads, [(79, 1)], 5, {})), heads[1:])
        for rests in ([], [(79, 2)], [(74, 1)]):
            self.assertEqual(list(_before_chant(heads, rests, 5, {})), heads)
        uneven = heads[:2] + [(158, 89, 1)]
        self.assertEqual(list(_before_chant(uneven, [(79, 1)], 5, {})), uneven)

    def test_rest_directly_under_a_dotted_chant_note_adds_no_time(self):
        from bench.direction_reference import _attacks

        heads = [(80, 80, 1), (110, 82, 1), (140, 85, 1)]
        stems = [(83, 62, 79), (113, 64, 81), (143, 67, 84)]

        def times(rest, marks, split=False):
            return [beat for _, _, beat, _ in _attacks(
                heads, stems, [], [], 5, split, [rest], marks, targets={}, top=70)]

        dot = [(86, 78, 0)]
        self.assertEqual(times((80, 2), dot), [0, 1.5, 2.5])
        self.assertEqual(times((80, 2), []), [])
        self.assertEqual(times((81, 2), dot), [])
        self.assertEqual(times((80, 2), dot, True), [])

    def test_chant_can_divide_a_third_on_opposing_stems(self):
        from bench.direction_reference import _attacks

        heads = [(80, 95, 2), (84, 90, 1), (110, 85, 1)]
        stems = [(77, 95, 109), (87, 73, 90), (113, 68, 85)]
        voices = {}
        events = list(_attacks(heads, stems, [], [], 5, False, [], [], targets={}, chords=voices))
        self.assertEqual(voices, {(80, 95): 2, (84, 90): 1})
        self.assertEqual([n[2] for n in events], [0, 1])
        self.assertEqual(list(_attacks(heads, stems[1:], [], [], 5, False, [], [], targets={}, chords={})), [])

    def test_final_whole_third_follows_a_divided_chord(self):
        from bench.direction_reference import _attacks

        heads = [(80, 88, 1), (80, 96, 1), (116, 90, 4), (122, 95, 4)]
        stems = [(83, 72, 88), (77, 96, 112)]
        voices = {}
        events = list(_attacks(heads, stems, [], [], 5, True, [], [], targets={}, chords=voices))
        self.assertEqual([e[2] for e in events], [0, 1])
        self.assertEqual(voices[122, 95], 2)
        self.assertEqual(list(_attacks(heads[2:], [], [], [], 5, True, [], [], targets={}, chords={})), [])

    def test_offset_second_on_a_lower_stem_keeps_all_three_pitches_together(self):
        from bench.direction_reference import _attacks

        heads = [(80, 88, 1), (86, 80, 1), (86, 85.5, 1), (115, 80, 1), (115, 89, 1)]
        stems = [(83, 86, 102), (89, 63, 80), (118, 63, 80), (112, 89, 103)]
        targets, voices = {}, {}
        events = list(_attacks(heads, stems, [], [], 5, True, [], [], targets=targets, chords=voices))
        self.assertEqual([n[2] for n in events], [0, 1])
        self.assertEqual(voices, {(86, 80): 1, (86, 85.5): 2, (80, 88): 2})
        self.assertEqual(targets[86, 80], 80)
        self.assertEqual(list(_attacks(heads, stems[1:], [], [], 5, True, [], [], targets={}, chords={})), [])

    def test_upper_pair_on_one_stem_over_a_displaced_half_note(self):
        from bench.direction_reference import _attacks

        heads = [(80, 75, 1), (80, 80, 1), (86, 82.5, 2), (110, 75, 1)]
        stems = [(83, 63, 79), (83, 83, 96), (113, 58, 75)]
        voices = {}
        events = list(_attacks(heads, stems, [], [], 5, True, [], [], targets={}, chords=voices))
        self.assertEqual([n[2] for n in events], [0, 1])
        self.assertEqual(voices, {(80, 75): 1, (80, 80): 1, (86, 82.5): 2})
        heads[1] = (80, 80, 2)
        self.assertEqual(list(_attacks(heads, stems, [], [], 5, True, [], [], targets={}, chords={})), [])

    def test_maestro_and_petrucci_eighth_rest_encodings(self):
        def rest(x, y, code='‰', font='Maestro', width=6.08):
            return dict(font=font, size=20,
                        chars=[(ord(code), 0, (x - 3, y), (x - 3, y - 10, x - 3 + width, y))])

        def times(*rests):
            return [m['onset'] for m in assignments([self.level], self.spans + list(rests), self.paths)]

        for font in ('Maestro', 'Petrucci'):
            self.assertEqual(times(rest(51, 80, '\uf0e4', font)), [3.5])
            self.assertEqual(times(rest(51, 80, '\uf0e4', font, 8)), [])
        self.assertEqual(times(rest(95, 65), rest(95, 95)), [3.5])
        self.assertEqual(times(rest(95, 65)), [])
        self.assertEqual(times(rest(95, 65), rest(98, 95)), [])

    def test_lower_voice_can_sing_under_a_centered_whole_rest(self):
        from bench.direction_reference import _solo_with_rest

        notes = [(78, 84, 1), (100, 82.5, 1), (122, 86, 2)]
        stems = [(75, 84, 100), (97, 82.5, 98), (119, 86, 101)]

        def below(x=98, y=80):
            return _solo_with_rest(notes, stems, x, y, 60, 145, 5, lower=True)

        self.assertTrue(below())
        self.assertFalse(below(x=66))
        self.assertFalse(below(y=82))
        stems.append((103, 67, 82.5))
        self.assertFalse(below())
        stems.pop()
        stems[0] = (81, 70, 84)
        self.assertFalse(below())

    def test_shifted_rest_above_a_lower_half_note_delays_the_upper_part(self):
        from bench.direction_reference import _attacks

        heads = [(80, 82, 2), (110, 65, 1), (140, 66, 1), (140, 85, 1)]
        stems = [(77, 82, 98), (113, 47, 65), (143, 50, 66), (137, 85, 101)]

        def times(positioned):
            targets = {}
            events = list(_attacks(heads, stems, [], [], 5, True, [], [], targets=targets,
                                   top=70, positioned=positioned))
            return [event[2] for event in events], targets

        self.assertEqual(times([(80, 68, 1)]), ([0, 1, 2], {(80, 82): 80}))
        self.assertEqual(times([(80, 95, 1)]), ([], {}))
        self.assertEqual(times([(80, 68, 1), (80, 97, 1)]), ([], {}))

    def test_a_rest_in_the_shorter_part_does_not_extend_the_held_part(self):
        from bench.direction_reference import _attacks

        heads = [(80, 80, 1), (80, 91, 4), (130, 68, 1), (160, 70, 1)]
        stems = [(83, 63, 80), (133, 50, 68), (163, 52, 70)]

        def times(long):
            notes = [heads[0], (80, 91, long), *heads[2:]]
            lines = stems if long == 4 else stems + [(77, 91, 108)]
            return [beat for _, _, beat, _ in _attacks(
                notes, lines, [], [], 5, True, [(105, 1)], [], targets={}, chords={})]

        self.assertEqual(times(4), [0, 2, 3])
        self.assertEqual(times(2), [0])
        self.assertEqual(times(1), [0])

    def test_lower_whole_starts_with_an_upper_half_rest(self):
        from bench.direction_reference import _attacks

        heads = [(80, 74, 4), (125, 66, 1), (154, 66, 1)]
        stems = [(128, 50, 66), (157, 50, 66)]

        def times(rest):
            lower = {}
            events = list(_attacks(heads, stems, [], [], 5, True, [], [], targets=lower, chords={},
                                   top=70, positioned=[rest]))
            return [n[2] for n in events], lower

        self.assertEqual(times((80, 65, 2)), ([0, 2, 3], {(80, 74): 80}))
        self.assertEqual(times((80, 65, 1)), ([], {}))
        self.assertEqual(times((80, 95, 2)), ([], {}))

    def test_recited_passage_keeps_the_printed_head_values_before_a_sung_note(self):
        from bench.direction_reference import _attacks

        heads = [(55, 77, 4), (86, 80, 1), (110, 75, 2), (140, 83, 1)]
        stems = [(143, 65, 83)]

        def read(notes, lines):
            return [e[2] for e in _attacks(notes, lines, [], [], 5, True, [], [], targets={}, chords={})]

        self.assertEqual(read(heads, stems), [0, 4, 5, 7])
        self.assertEqual(read(heads[1:], stems), [])
        self.assertEqual(read(heads, stems + [(89, 62, 80)]), [])

    def test_two_repeated_black_heads_before_the_first_stem(self):
        from bench.direction_reference import _recited_prefix

        heads = {x: [(80, 1)] for x in (50, 85, 120)}
        self.assertEqual(_recited_prefix(list(heads), heads, [(123, 63, 80)], 5), 2)
        heads[85] = [(77, 1)]
        self.assertEqual(_recited_prefix(list(heads), heads, [(123, 63, 80)], 5), 0)

    def test_pitch_of_a_last_whole_note_requires_a_clear_column(self):
        from bench.direction_reference import _attacks

        def times(x):
            notes = [(80, 75, 1), (x, 79, 4)]
            return [n[2] for n in _attacks(notes, [(83, 58, 75)], [], [], 5, False, [], [], targets={})]

        self.assertEqual(times(107), [0, 1])
        self.assertEqual(times(95), [0])

    def test_first_whole_in_a_measure_can_precede_two_printed_unisons(self):
        from bench.direction_reference import _attacks

        heads = [(60, 80, 4), (92, 83, 1), (92, 83, 1), (110, 83, 1), (110, 83, 1)]
        stems = [(95, 65, 83), (89, 83, 101), (113, 65, 83), (107, 83, 101)]

        def times(cue):
            return [e[2] for e in _attacks(heads, stems, [], [], 5, False, [], [], targets={}, ison_cue=cue)]

        self.assertEqual(times(True), [0, 4, 5])
        self.assertEqual(times(False), [])
        heads.pop()
        self.assertEqual(times(True), [])

    def test_legacy_asterisk_and_coda_do_not_change_the_attack(self):
        for code, width in [('\uf02a', .432), ('\uf0de', .482)]:
            label = dict(font='Maestro', size=20, chars=[(ord(code), 0, (50, 65), (50, 55, 50 + width * 20, 65))])
            mark, = assignments([self.level], [*self.spans, label], self.paths)
            self.assertEqual(mark['onset'], 3)
            label['chars'] = [(ord(code), 0, (50, 65), (50, 55, 55, 65))]
            self.assertEqual(assignments([self.level], [*self.spans, label], self.paths), [])

    def test_two_separate_symbols_give_the_metronome_unit(self):
        def unit(code, x, width, size=14):
            return dict(font='Maestro', size=size, chars=[(ord(code), 0, (x, 62.5), (x, 50, x + size * width, 62.5))])

        half = unit('h', 46, .333)
        equals = unit('»', 54, .501)
        for glyph in (equals, unit('»', 52, .501, 24)):
            mark, = assignments([self.level], [*self.spans, half, glyph], self.paths)
            self.assertEqual(mark['onset'], 3)
        for one in (half, equals):
            self.assertEqual(assignments([self.level], [*self.spans, one], self.paths), [])

    def test_encore_three_requires_the_printed_width_and_beam(self):
        spans = [self.spans[0]] + [_symbol('œ', x) for x in (80, 135, 190, 240)]
        stems = self.lines + [_line(x + 3, 62, x + 3, 80) for x in (80, 135, 190, 240)]
        beam = [_line(83, 61 + i / 10, 193, 61 + i / 10) for i in range(26)]
        three = dict(font='Anastasia', size=20, chars=[(163, 0, (136, 59), (136, 50, 140.88, 59))])
        level = dict(self.level, x=190)
        mark, = assignments([level], spans + [three], stems + beam)
        self.assertEqual(mark['onset'], 2 / 3)
        mark, = assignments([level], spans + [three], stems)
        self.assertEqual(mark['onset'], 2)
        mark, = assignments([level], spans + [dict(three, size=18)], stems + beam)
        self.assertEqual(mark['onset'], 1)

    def test_small_whole_note_belongs_to_the_aligned_chord(self):
        from bench.direction_reference import _events, _staves

        staff, = _staves(self.lines + [_line(20, 70, 20, 130)])

        def beats(y, x=98.5, other='w', third=False):
            dx = .421 * 13 / 2
            small = dict(font='Maestro', size=13, chars=[(119, 0, (x - dx, y), (x - dx, y - 5, x + dx, y))])
            spans = [self.spans[0], _symbol(other, 100, 80), small, _symbol('w', 160, 80), _symbol('w', 160, 90)]
            if third:
                spans.append(_symbol('w', 100, 90))
            lower, voices = {}, {}
            times = [e[3] for e in _events(spans, staff, 0, lower_targets=lower, chord_targets=voices)]
            return times, lower, voices

        for y, voice in [(75, 1), (85, 2)]:
            times, lower, voices = beats(y)
            self.assertEqual(times, [0, 4])
            self.assertEqual(lower[98.5, y], 100)
            self.assertEqual(voices[98.5, y], voice)
            self.assertEqual(voices[100, 80], 3 - voice)
        self.assertEqual(beats(75, third=True)[0], [0, 4])
        self.assertEqual(beats(80)[0], [])
        self.assertEqual(beats(75, x=96)[0], [])
        self.assertEqual(beats(75, other='˙')[0], [])

    def test_large_whole_ison_at_the_first_sung_pitch_or_rest(self):
        from bench.direction_reference import _events, _staves

        staff, = _staves(self.lines + [_line(x + 3, 62, x + 3, 80) for x in (80, 101)])
        sung = [self.spans[0], _symbol('œ', 80), _symbol('œ', 101)]

        def beats(x, y, rest=False):
            dx = .421 * 11
            whole = dict(font='Maestro', size=22, chars=[(0xf077, 0, (x - dx, y), (x - dx, y - 8, x + dx, y))])
            spans = sung + [whole] + ([_symbol('Œ', 63)] if rest else [])
            targets = {}
            times = [e[3] for e in _events(spans, staff, 0, ison_targets=targets)]
            if rest:
                self.assertEqual(targets, {})
            return times

        self.assertEqual(beats(87, 80), [0, 1])
        self.assertEqual(beats(64, 87.5, True), [1, 2])
        self.assertEqual(beats(64, 87.5), [])
        self.assertEqual(beats(87, 85), [])

    def test_very_close_seconds_need_two_stems_at_the_ends_of_a_beam(self):
        from bench.direction_reference import _attacks

        def read(end=86, second=86):
            notes = [(80, 80, 1), (83, 82.5, 1), (110, 85, 1)]
            stems = [(83, 62, 80), (second, 63, 82.5), (113, 67, 85)]
            beams = [(83, 61, end, 64, 2.5)]
            return [q for _, _, q, _ in _attacks(notes, stems, beams, [], 5, False, [], [])]

        self.assertEqual(read(), [0, .5, 1])
        self.assertEqual(read(end=87), [])
        self.assertEqual(read(second=83), [])

    def test_maestro_sixteenth_grace_needs_the_correct_flag_and_stem(self):
        from bench.direction_reference import _grace_symbols

        def grace(width, edge=103):
            chars = [(ord('œ'), 0, (100, 80), (100, 76, 103, 80)),
                     (ord('r'), 0, (103, 73.4), (103, 71, 103 + width, 80))]
            spans = [dict(font='Maestro', size=10, chars=chars)]
            return _grace_symbols(spans, 70, 5, [(edge, 71.4, 79.6)])

        self.assertEqual({chr(code) for _, _, code in grace(2.96)}, {'œ', 'r'})
        self.assertFalse(grace(3.31))
        self.assertFalse(grace(2.96, 104))

    def test_small_chant_quarter_has_a_separate_stem_and_space_for_a_syllable(self):
        from bench.direction_reference import _events, _staves

        def read(x, height):
            small = dict(_symbol('œ', x), size=15)
            spans = [self.spans[0], small, _symbol('œ', 110), _symbol('œ', 140)]
            staff, = _staves(self.lines + self.stems[1:] + [_line(x + 2, 80 - height, x + 2, 80)])
            return [e[3] for e in _events(spans, staff, 0)]

        self.assertEqual(read(80, 11), [0, 1, 2])
        self.assertEqual(read(80, 8), [])
        self.assertEqual(read(104, 11), [])

    def test_overlapping_unisons_require_both_beams(self):
        from bench.direction_reference import _attacks

        notes = [(80, 80, 1)] * 2 + [(81.4, 82.5, 1)] * 2 + [(105, 85, 1)] * 2
        stems = [(77, 80.8, 91), (78.4, 83.3, 93), (83, 63, 79.2), (84.4, 65, 81.7),
                 (102, 85.8, 98), (108, 67, 84.2)]
        beams = [(76.7, 90, 78.7, 94, 2.5), (82.7, 62, 84.7, 66, 2.5)]

        def beats(lines, shapes):
            return [e[2] for e in _attacks(notes, lines, shapes, [], 5, True, [], [])]

        self.assertEqual(beats(stems, beams), [0, .5, 1])
        self.assertEqual(beats(stems[1:], beams), [])
        self.assertEqual(beats(stems, beams[1:]), [])

    def test_eighth_after_a_dotted_quarter_can_touch_the_lower_stem(self):
        from bench.direction_reference import _attacks

        def beats(high, low, flag=True):
            heads = [(80, 75, 1), (80, 87.5, 1), (high, 77.5, 1), (low, 87.5, 1), (135, 80, 1), (135, 90, 1)]
            stems = [(83, 58, 75), (77, 87.5, 100), (high + 3, 60, 77.5), (low - 3, 87.5, 101),
                     (138, 63, 80), (132, 90, 105)]
            signs = [(86, 75, 0)] + ([(high + 6, 65, 1)] if flag else [])
            return sorted(e[2] for e in _attacks(sorted(heads), stems, [], [], 5, True, [], signs, targets={}, chords={}))

        self.assertEqual(beats(100, 106), [0, 1, 1.5, 2])
        self.assertEqual(beats(106, 100), [0, 1, 1.5, 2])
        self.assertEqual(beats(106, 100, False), [0])

    def test_first_quarter_crosses_the_lower_half_note(self):
        from bench.direction_reference import _attacks

        def read(edge):
            notes = [(80, 85, 1), (86, 82.5, 2), (110, 72.5, 1), (135, 70, 1), (135, 82.5, 1)]
            strokes = [(83, 68, 84.5), (edge, 83, 96), (113, 56, 72), (138, 53, 69.5), (132, 83, 96)]
            chords = {}
            times = [e[2] for e in _attacks(notes, strokes, [], [], 5, True, [], [], targets={}, chords=chords)]
            return times, chords

        self.assertEqual(read(83), ([0, 1, 2], {(80, 85): 1, (86, 82.5): 2}))
        self.assertEqual(read(82)[0], [])

    def test_flagged_high_eighth_above_a_displaced_lower_quarter(self):
        from bench.direction_reference import _attacks

        heads = [(80, 70, 1), (82.5, 90, 1), (105, 67.5, 1), (130, 70, 1), (130, 90, 1)]
        stems = [(83, 53, 70), (79.5, 90, 105), (108, 50, 67.5), (133, 53, 70), (127, 90, 105)]

        def read(flags):
            return [e[2] for e in _attacks(heads, stems, [], [], 5, True, [], flags, targets={}, chords={})]

        self.assertEqual(read([(86, 58, 1), (111, 55, 1)]), [0, .5, 1])
        self.assertEqual(read([(111, 55, 1)]), [])

    def test_reduced_petrucci_flag_matches_the_staff_note_size(self):
        from bench.direction_reference import _events, _staves

        staff, = _staves(self.lines + [_line(83, 43, 83, 59.5), _line(118, 48, 118, 65)])
        notes = [dict(_symbol('œ', x, y), size=18.4, font='Petrucci') for x, y in [(80, 60), (115, 65)]]

        def read(size, x=83):
            flag = dict(font='Petrucci', size=size, chars=[(106, 0, (x, 48), (x, 43, x + .331 * size, 58))])
            return [e[3] for e in _events([self.spans[0], *notes, flag], staff, 0)]

        self.assertEqual(read(18.4), [0, .5])
        self.assertEqual(read(18.4, 86), [0, 1])
        self.assertEqual(read(16), [0, 1])

    def test_music_font_signs_need_the_correct_width(self):
        from bench.direction_reference import _events, _staves

        def beats(*extras):
            staff, = _staves(self.paths)
            return [e[3] for e in _events([*self.spans, *extras], staff, 0)]

        def sign(font, ch, x, y, width):
            return dict(font=font, size=20, chars=[(ord(ch), 0, (x, y), (x, y - 5, x + 20 * width, y))])

        self.assertEqual(beats(sign('Anastasia', 'm', 83, 65, .606)), [0, 1, 3])
        self.assertEqual(beats(sign('Anastasia', 'm', 83, 65, .3)), [0])
        self.assertEqual(beats(sign('Petrucci', '¥', 81, 93, .251)), [0, 1, 3])
        self.assertEqual(beats(sign('Maestro', '_', 82, 95, .422)), [0, 1, 3])
        self.assertEqual(beats(sign('Petrucci', "'", 85, 77.5, .124)), [0, 1.5, 3.5])
        self.assertEqual(beats(sign('Anastasia', 'Î', 51, 80, .257)), [1, 2, 4])
        rests = [sign('NWC2STDA', 'n', 39, 80, .304), sign('NWC2STDA', 'o', 52, 77.5, .267)]
        self.assertEqual(beats(*rests, *rests), [1.5, 2.5, 4.5])

    def test_leland_opening_repeat_dots_do_not_delay_the_first_attack(self):
        dots = [dict(font='Leland', size=20, chars=[(0xe044, 0, (55, y), (55, y - 2, 57.08, y))])
                for y in (77.5, 82.5)]
        mark, = assignments([self.level], self.spans + dots, self.paths + [_line(50, 70, 50, 90)])
        self.assertEqual((mark['bar'], mark['onset']), (0, 3))

    def test_parentheses_around_a_leland_grace_note(self):
        from bench.direction_reference import _events, _staves

        chars = [(0xe0a4, 0, (96, 80), (96, 78, 100.55, 80)),
                 (0xe241, 0, (96, 92), (96, 90, 100, 92)),
                 (0xe0f5, 0, (94, 80), (94, 78, 95.372, 80)),
                 (0xe0f6, 0, (101, 80), (101, 78, 102.372, 80))]
        spans = [*self.spans, dict(font='Leland', size=14, chars=chars)]

        def beats(paths):
            staff, = _staves(paths)
            return [e[3] for e in _events(spans, staff, 0)]

        self.assertEqual(beats(self.paths + [_line(96.2, 80.5, 96.2, 92)]), [0, 1, 3])
        self.assertEqual(beats(self.paths), [0])

    def test_zero_width_sonata_grace_flag_requires_an_upward_stem(self):
        from bench.direction_reference import _grace_symbols

        chars = [(ord('œ'), 0, (100, 80), (100, 76, 103.6, 80)),
                 (ord('j'), 0, (100, 80), (100, 78, 100, 80))]
        spans = [dict(font='Sonata', size=12, chars=chars)]
        self.assertEqual(len(_grace_symbols(spans, 70, 5, [(103.5, 70, 79.8)])), 2)
        self.assertFalse(_grace_symbols(spans, 70, 5, [(100, 80, 90)]))

    def test_shared_chant_heads_with_one_or_two_stems(self):
        from bench.direction_reference import _attacks

        def read(heads, stems):
            return [e[2] for e in _attacks(heads + [(135, 75, 1)], stems + [(138, 58, 75)],
                                            [], [], 5, False, [(108, 2)], [])]

        self.assertEqual(read([(80, 85, 1), (80, 85.001, 1)], [(83, 68, 85)]), [0, 3])
        self.assertEqual(read([(80, 85, 1), (80, 87.5, 1)], [(83, 68, 85)]), [])
        halves = [(80, 85, 2)] * 3
        self.assertEqual(read(halves, [(83, 68, 85), (77, 85, 97)]), [0, 4])
        self.assertEqual(read(halves, [(83, 68, 85)]), [])

    def test_cue_and_lower_voice_share_the_stem_below_a_beamed_eighth(self):
        from bench.direction_reference import _attacks

        def beats(end):
            notes = [(80, 80, 1)] * 2 + [(112, 77.5, 1), (145, 75, 1)]
            stems = [(77, 80.1, 92), (77, 80.1, end), (83, 63, 80), (115, 62, 77.5), (148, 58, 75)]
            beams = [(82.6, 60, 115.2, 64, 2.5)]
            return [e[2] for e in _attacks(notes, stems, beams, [], 5, False, [], [], targets={})]

        self.assertEqual(beats(92.0001), [0, .5, 1])
        self.assertEqual(beats(95), [])

    def test_overprinted_chant_note_beside_an_ison(self):
        from bench.direction_reference import _attacks

        chords = {}
        notes = [(80, 80, 1), (80.02, 80, 1)]
        self.assertEqual(list(_attacks(notes, [(83, 62, 80)], [], [], 5, False, [], [], chords=chords)),
                         [(80, 80, 0, 1)])
        self.assertEqual(chords, {(80, 80): 1, (80.02, 80): 1})

    def test_small_vertical_difference_on_a_shared_cue(self):
        from bench.direction_reference import _attacks

        notes = [(80, 80, 1), (80, 80.001, 1)]
        stems = [(77, 80.1, 92), (77, 80.101, 92), (83, 63, 80)]
        self.assertEqual(list(_attacks(notes, stems, [], [], 5, False, [], [])), [(80, 80, 0, 2)])

    def test_three_copies_of_the_same_lower_quarter(self):
        from bench.direction_reference import _attacks

        def read(y):
            notes = [(80, 80, 1), (80, 85, 1), (80, 85, 1), (80, y, 1), (115, 80, 1), (115, 85, 1)]
            stems = [(83, 63, 80), (77, 85, 98), (118, 63, 80), (112, 85, 98)]
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, [], [])]

        self.assertEqual(read(85), [0, 1])
        self.assertEqual(read(82.5), [])

    def test_moving_quarter_above_a_sustained_bass_half(self):
        from bench.direction_reference import _attacks

        def beats(x, high, signs):
            heads = [(80, 70, high), (80, 75, 1), (80, 85, 2), (110, 75, 1), (140, 70, 1), (140, 80, 1)]
            stems = [(83, 54, 70), (x, 75.5, 90), (77, 85.5, 99), (107, 75, 90), (143, 54, 70), (137, 80, 95)]
            if high == 1:
                heads.insert(3, (110, 70, 1))
                stems.append((113, 54, 70))
            return [e[2] for e in _attacks(heads, stems, [], [], 5, True, [], signs, targets={}, chords={})]

        self.assertEqual(beats(77, 1, []), [0, 1, 2])
        self.assertEqual(beats(77, 2, [(86, 85, 0)]), [0, 1, 2])
        self.assertEqual(beats(77, 2, [(86, 75, 0)]), [0])
        self.assertEqual(beats(76, 1, []), [])

    def test_hollow_head_interrupts_the_stem_of_the_middle_half(self):
        from bench.direction_reference import _attacks, _staves

        def read(edge):
            paths = self.lines + [_line(83, 56, 83, 69.6), _line(edge, 72.6, edge, 74.6), _line(77, 80.4, 77, 96)]
            row, = _staves(paths)
            chords = {}
            notes = [(80, y, 2) for y in (70, 75, 80)]
            list(_attacks(notes, row[4], [], [], 5, True, [], [], targets={}, chords=chords))
            return chords

        self.assertEqual(read(83), {(80, 70): 1, (80, 75): 1, (80, 80): 2})
        self.assertEqual(read(84), {})

    def test_displaced_half_between_two_moving_parts(self):
        from bench.direction_reference import _attacks

        def beats(stem):
            notes = [(80, 70, 1), (80, 82.5, 1), (86, 80, 2), (110, 72.5, 1), (110, 85, 1),
                     (140, 75, 1), (140, 85, 1)]
            lines = [(83, 56, 69.5), (77, 83, 96), (stem, 64, 79.5), (113, 59, 72), (107, 85, 99),
                     (143, 61, 74.5), (137, 85, 99)]
            chords = {}
            times = [e[2] for e in _attacks(notes, lines, [], [], 5, True, [], [], targets={}, chords=chords)]
            return times, chords.get((86, 80))

        self.assertEqual(beats(89), ([0, 1, 2], 3))
        self.assertEqual(beats(83), ([], None))

    def test_engraver_flag_above_the_pitch_band(self):
        from bench.direction_reference import _events, _staves

        def beats(x):
            flag = dict(font='EngraverFontSet', size=20, chars=[(ord('j'), 0, (x, 49.9), (x, 44, x + 5.44, 50))])
            lines = self.lines + [_line(83, 45, 83, 62), _line(143, 62, 143, 80)]
            notes = [self.spans[0], _symbol('œ', 80, 62.5), flag, self.spans[-1]]
            staff, = _staves(lines)
            return [e[3] for e in _events(notes, staff, 0)]

        self.assertEqual(beats(83), [0, .5])
        self.assertEqual(beats(86), [0, 1])

    def test_engraver_flag_below_the_pitch_band(self):
        from bench.direction_reference import _events, _staves

        flag = dict(font='EngraverFontSet', size=20, chars=[(ord('J'), 0, (77, 110.1), (77, 100, 84.1, 112))])
        staff, = _staves(self.lines + [_line(77, 98, 77, 115), _line(143, 62, 143, 80)])
        notes = [self.spans[0], _symbol('œ', 80, 97.5), flag, self.spans[-1]]
        self.assertEqual([e[3] for e in _events(notes, staff, 0)], [0, .5])

    def test_two_shared_rests_before_a_chord_with_a_lower_octave(self):
        from bench.direction_reference import _attacks

        def beats(rests):
            notes = [(80, 70, 1), (80, 80, 1), (120, 70, 1), (120, 80, 1), (120, 97.5, 1)]
            stems = [(83, 54, 69.5), (77, 80.5, 95), (123, 54, 69.5), (117, 80.5, 114)]
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, rests, [])]

        self.assertEqual(beats([(100, .5)] * 2), [0, 1.5])
        self.assertEqual(beats([(100, .5)]), [0])

    def test_two_short_middle_eighths_under_a_quarter(self):
        from bench.direction_reference import _three_parts

        notes = [(80, 70, 1), (80, 80, 1), (82, 90, 1), (95, 77.5, 1),
                 (110, 70, 1), (110, 80, 1), (110, 90, 1)]
        lines = [(83, 57, 69.5), (77, 80.5, 87), (79, 90.5, 103), (92, 78, 84.5),
                 (113, 57, 69.5), (107, 80.5, 93), (107, 90.5, 103)]
        beam = [(76.8, 83, 92.2, 88, 2.5)]
        attacks, _, voices = _three_parts(notes, lines, beam, 5)
        self.assertEqual([e[2] for e in attacks], [0, .5, 1])
        self.assertEqual(voices[80, 80], 3)
        self.assertFalse(_three_parts(notes, lines, [], 5))
        self.assertFalse(_three_parts(notes, lines[:-1], beam, 5))

    def test_downward_smufl_flag_above_the_staff(self):
        from bench.direction_reference import _events, _staves

        def beats(y):
            chars = [(0xe241, 0, (57, y), (57, y - 6, 63, y))]
            spans = [*self.spans, dict(font='Leland', size=20, chars=chars)]
            staff, = _staves(self.paths)
            return [e[3] for e in _events(spans, staff, 0)]

        self.assertEqual(beats(51), [0, 1, 3])
        self.assertEqual(beats(85), [])

    def test_period_code_at_common_time_width(self):
        from bench.direction_reference import _events, _staves

        def beats(width):
            chars = [(ord('.'), 0, (50, 80), (50, 72, 50 + width, 80))]
            spans = [*self.spans, dict(font='Petrucci', size=20, chars=chars)]
            staff, = _staves(self.paths)
            return [e[3] for e in _events(spans, staff, 0)]

        self.assertEqual(beats(8.46), [0, 1, 3])
        self.assertEqual(beats(2.48), [])

    def test_noteworthy_code_and_embedded_system_limits(self):
        from bench.direction_reference import _clipped_lines, _music_spans

        raw = dict(font='NWC2STDA', size=25, chars=[(0xf06b, 0, (50, 60), (50, 45, 56, 60))])
        normalized, = _music_spans([raw])
        self.assertEqual(normalized['chars'][0][0], ord('œ'))
        upper = dict(_line(15, 30, 200, 30), level=1)
        lower = dict(_line(15, 130, 200, 130), level=1)
        clip = dict(type='clip', scissor=(10, 20, 180, 80), level=0)
        other = dict(clip, scissor=(10, 100, 180, 150))
        self.assertEqual(list(_clipped_lines([clip, upper, lower, other, upper, lower])), [upper, lower])

    def test_two_dots_on_an_upper_chord_before_a_moving_lower_half(self):
        from bench.direction_reference import _attacks

        def beats(y):
            heads = [(80, 70, 2), (80, 75, 2), (80, 85, 1), (105, 80, 2), (130, 70, 1), (130, 80, 1)]
            lines = [(83, 57, 69.5), (83, 57, 74.5), (77, 85.5, 98),
                     (102, 80.5, 94), (133, 56, 69.5), (127, 80.5, 94)]
            signs = [(86, 68, 0), (86, y, 0)]
            return [e[2] for e in _attacks(heads, lines, [], [], 5, True, [], signs, targets={}, chords={})]

        self.assertEqual(beats(73), [0, 1, 3])
        self.assertEqual(beats(78), [0])

    def test_dot_positions_in_close_and_displaced_chords(self):
        from bench.direction_reference import _lengths

        stems = [(83, 64, 79.5), (83, 83, 97)]
        notes = [(80, 1), (82.5, 2)]
        dots = [(92, 78, 0), (92, 83, 0)]
        self.assertEqual(_lengths(notes, stems, [], stems, dots, 80, 5), [1.5, 3])
        self.assertIsNone(_lengths(notes, [stems[0], (77, 83, 97)], [], stems, dots, 80, 5))
        halves = [(80, 2), (85, 2)]
        self.assertEqual(_lengths(halves, stems, [], stems, [(92, 80, 0), (86, 85, 0)], 80, 5), [3, 3])
        self.assertIsNone(_lengths(halves, stems, [], stems, [(92, 82, 0), (86, 85, 0)], 80, 5))
        unison = [(80, 1), (80, 2)]
        self.assertEqual(_lengths(unison, stems, [], stems, [(90, 82, 0)], 80, 5, [80, 86]), [1, 3])
        self.assertIsNone(_lengths(unison, stems, [], stems, [(89, 82, 0)], 80, 5, [80, 86]))

    def test_half_restores_a_single_dot_above_the_lower_part(self):
        from bench.direction_reference import _attacks

        def beats(value):
            notes = [(80, 80, 2), (80, 85, 2), (110, 82.5, 2), (125, 87.5, value)]
            stems = [(83, 63, 79.5), (77, 85.5, 99), (113, 65, 82), (122, 88, 101)]
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, [], [(86, 82.5, 0)], targets={})]

        self.assertEqual(beats(1), [0, 2, 3])
        self.assertEqual(beats(2), [0])

    def test_two_beamed_eighths_complete_a_dotted_lower_half(self):
        from bench.direction_reference import _attacks

        heads = [(80, 80, 2), (80, 85, 2), (110, 77.5, 1), (130, 75, 1), (150, 80, 1), (150, 87.5, 1)]
        stems = [(83, 63, 79.5), (77, 85.5, 99), (113, 61, 77), (133, 60, 74.5), (153, 64, 80), (147, 88, 102)]
        beam = [(113, 59, 133, 62, 2.5)]
        attacks = _attacks(heads, stems, beam, [], 5, True, [], [(86, 82.5, 0)], targets={})
        self.assertEqual([e[2] for e in attacks], [0, 2, 2.5, 3])

    def test_staccato_row_preserves_the_independent_rhythm(self):
        from bench.direction_reference import _events, _staves

        staff, = _staves(self.paths)
        dots = [_symbol('.', x, 58) for x in (81, 111, 141)]
        beats = [e[3] for e in _events([*self.spans, *dots], staff, 0)]
        self.assertEqual(beats, [0, 1, 3])
        augmented = [_symbol('.', x, 80) for x in (86, 116, 146)]
        self.assertEqual([e[3] for e in _events([*self.spans, *augmented], staff, 0)], [0, 1.5, 4.5])

    def test_two_upper_chords_can_share_a_lower_half_rest(self):
        from bench.direction_reference import _attacks

        notes = [(80, 65, 1), (80, 70, 1), (105, 70, 1), (105, 75, 1)]
        stems = [(83, 51, 69), (108, 56, 74)]

        def beats(height, lines=stems):
            return [e[2] for e in _attacks(notes, lines, [], [], 5, True, [], [], targets={}, chords={},
                                           top=70, positioned=[(80, height, 2)])]

        self.assertEqual(beats(95), [0, 1])
        self.assertEqual(beats(75), [])
        self.assertEqual(beats(95, stems + [(77, 70, 86)]), [])

    def test_close_upper_half_rest_needs_two_lower_quarters(self):
        from bench.direction_reference import _attacks

        notes = [(80, 80, 1), (101, 77.5, 1), (122, 70, 1), (122, 75, 1)]
        stems = [(77, 81, 97), (98, 78, 94), (125, 54, 69), (119, 76, 92)]

        def beats(height, lines=stems):
            return [e[2] for e in _attacks(notes, lines, [], [], 5, True, [], [], targets={}, chords={},
                                           top=70, positioned=[(80, height, 2)])]

        self.assertEqual(beats(75), [0, 1, 2])
        self.assertEqual(beats(77), [])
        self.assertEqual(beats(75, [stems[0], *stems[2:]]), [])

    def test_opus_special_dot_extends_only_the_printed_note(self):
        from bench.direction_reference import _events, _music_geometry

        def beats(font, width=2.656, char='™'):
            dot = dict(font=font, size=20, chars=[(ord(char), 1, (116, 82.5), (116, 80, 116 + width, 84))])
            spans, (staff,) = _music_geometry([*self.spans, dot], self.paths)
            return [e[3] for e in _events(spans, staff, 0)]

        self.assertEqual(beats('OpusSpecialStd'), [0, 1, 4])
        self.assertEqual(beats('OpusSpecial'), [0, 1, 4])
        self.assertEqual(beats('Times'), [0, 1, 3])
        self.assertEqual(beats('OpusSpecialStd', 4), [0, 1, 3])
        self.assertEqual(beats('OpusSpecialStd', char='T'), [0, 1, 3])

    def test_downward_flag_on_a_wide_head_belongs_to_the_next_note(self):
        from bench.direction_reference import _attacks

        notes = [(80, 81, 1), (103, 81, 1), (103, 86, 1), (127, 80, 1), (127, 89, 1)]
        stems = [(83, 64, 81), (105.5, 64, 80), (99, 87, 100), (130, 63, 80), (124, 89, 106)]

        def beats(x):
            flags = [(108, 69, 1), (x, 95, -1)]
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, [], flags, targets={}, chords={})]

        self.assertEqual(beats(102.2), [0, 1, 1.5])
        self.assertEqual(beats(100), [0])

    def test_whole_note_fills_the_end_of_a_dotted_whole(self):
        from bench.direction_reference import _attacks

        notes = [(80, 65, 4), (80, 84, 2), (116, 75, 4), (154, 65, 2), (154, 89, 2)]
        stems = [(77, 85, 100), (157, 49, 64), (151, 90, 106)]

        def beats(signs):
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, [], signs, targets={}, chords={})]

        self.assertEqual(beats([(88, 62.5, 0)]), [0, 2, 6])
        self.assertEqual(beats([(88, 62.5, 0), (124, 76, 0)]), [0])
        self.assertEqual(beats([]), [0])

    def test_two_half_notes_share_one_downward_stem_before_the_final_half(self):
        from bench.direction_reference import _attacks

        def beats(end):
            notes = [(80, 66, 2), (80, 71, 2), (end, 64, 2)]
            stems = [(77, 67, 85), (end - 3, 65, 80)]
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, [], [], targets={}, top=70, chords={})]

        self.assertEqual(beats(105), [0, 2])
        self.assertEqual(beats(90), [0])

    def test_a_repeated_octave_confirms_a_short_upper_stem(self):
        from bench.direction_reference import _attacks

        notes = [(80, 62.5, 1), (80, 80, 1), (106, 62.5, 1), (106, 80, 1)]
        stems = [(82.5, 58, 62), (77.5, 80, 96), (108.5, 50, 62), (103.5, 80, 96)]

        def beats(lines):
            return [e[2] for e in _attacks(notes, lines, [], [], 5, True, [], [], targets={}, top=70, chords={})]

        self.assertEqual(beats(stems), [0, 1])
        self.assertEqual(beats(stems[1:]), [])
        self.assertEqual(beats(stems[:2]), [])

    def test_upper_half_and_lower_octaves_share_the_first_pitch(self):
        from bench.direction_reference import _attacks

        notes = [(80, 62.5, 2), (88, 62.5, 1), (88, 80, 1), (110, 65, 1), (110, 82.5, 1)]
        stems = [(82.8, 50, 62), (85.2, 63, 97.5), (107.2, 65.5, 99)]

        def beats(lines):
            voices = {}
            times = [e[2] for e in _attacks(notes, lines, [], [], 5, True, [], [], targets={}, chords=voices)]
            return times, [voices.get((110, y)) for y in (65, 82.5)]

        self.assertEqual(beats(stems), ([0, 1], [2, 2]))
        self.assertEqual(beats(stems[1:])[1], [None, None])

    def test_displaced_middle_pitch_uses_the_lower_voice(self):
        from bench.direction_reference import _attacks

        notes = [(80, 72.5, 1), (80, 85, 1), (89, 80, 1), (120, 75, 1), (120, 85, 1)]
        stems = [(83, 60, 84), (86, 81, 95), (123, 59, 74.5), (117, 85.5, 99)]
        voices = {}
        events = list(_attacks(notes, stems, [], [], 5, True, [], [], targets={}, chords=voices))
        self.assertEqual([e[2] for e in events], [0, 1])
        self.assertEqual([voices[k] for k in [(80, 72.5), (80, 85), (89, 80)]], [1, 1, 2])

    def test_octaves_on_both_sides_identify_a_middle_whole_note(self):
        from bench.direction_reference import _attacks

        notes = [(60, 65, 1), (60, 77.5, 1), (60, 95, 1), (90, 67.5, 4), (90, 77.5, 4), (90, 95, 4),
                 (140, 67.5, 2), (140, 77.5, 2), (140, 95, 2)]
        stems = [(63, 50, 64.5), (57, 78, 111), (143, 54, 67), (137, 78, 111)]

        def voice(lines):
            chords = {}
            list(_attacks(notes, lines, [], [], 5, True, [], [], targets={}, chords=chords))
            return chords.get((90, 77.5))

        self.assertEqual(voice(stems), 2)
        self.assertIsNone(voice(stems[:-1]))

    def test_paired_rests_release_the_lower_voice_first(self):
        from bench.direction_reference import _attacks

        notes = [(70, 65, 1), (70, 75, 1), (92, 65, 1), (137, 87.5, 1), (160, 80, 1), (181, 82.5, 1)]
        stems = [(73, 48, 64), (67, 76, 92), (95, 48, 64), (134, 88, 105), (157, 81, 96), (178, 83, 99)]
        signs = [(76, 53, 1), (98, 53, 1), (137, 100, -1)]

        def times(positions):
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, [(115, .5)], signs, targets={},
                                           top=70, positioned=positions)]

        self.assertEqual(times([(137, 62.5, .5), (160, 67.5, 2)]), [0, .5, 1.5, 2, 3])
        self.assertEqual(times([(160, 67.5, 2)]), [0, .5])

    def test_a_rest_before_a_sustained_third_part_can_overlap_a_chord(self):
        from bench.direction_reference import _attacks

        notes = [(70, 62.5, 1), (70, 72.5, 1), (95, 62.5, 2), (96, 70, 4), (104, 70, 2),
                 (129, 65, 2), (129, 87.5, 2)]
        stems = [(73, 50, 62), (67, 73, 88), (98, 50, 62), (101, 71, 86), (132, 51, 64), (126, 88, 104)]

        def times(heads):
            return [e[2] for e in _attacks(heads, stems, [], [], 5, True, [(70, 1)], [], targets={},
                                           top=70, chords={})]

        self.assertEqual(times(notes), [0, 1, 3])
        self.assertEqual(times(notes[:3] + notes[4:]), [])

    def test_flags_and_a_single_dot_use_their_own_displaced_heads(self):
        from bench.direction_reference import _attacks

        notes = [(70, 75, 1), (76, 77.5, 1), (100, 72.5, 1), (125, 80, 1)]
        lines = [(73, 59, 74.5), (73, 78, 93), (103, 56, 72), (122, 80, 95)]

        def times(signs):
            return [e[2] for e in _attacks(notes, lines, [], [], 5, True, [], signs, targets={}, chords={})]

        self.assertEqual(times([(82, 77.5, 0)]), [0, 1, 1.5])
        self.assertEqual(times([(76, 64, 1), (76, 88, -1)])[:2], [0, .5])
        self.assertEqual(times([(82, 77.5, 1)]), [0])

    def test_rounding_does_not_reverse_a_displaced_unison(self):
        from bench.direction_reference import _attacks

        notes = [(70, 75.001, 1), (76, 75, 2), (100, 72.5, 1), (126, 70, 1), (126, 80, 1)]
        stems = [(73, 59, 74.5), (73, 75.5, 91), (103, 56, 72), (129, 53, 70), (123, 81, 98)]
        events = list(_attacks(notes, stems, [], [], 5, True, [], [], targets={}, chords={}))
        self.assertEqual([e[2] for e in events], [0, 1, 2])

    def test_a_flagged_eighth_can_end_with_a_nearby_quarter(self):
        from bench.direction_reference import _attacks

        notes = [(70, 75, 1), (76, 77.5, 1), (91, 77.5, 1), (103, 80, 1)]
        stems = [(73, 59, 74.5), (73, 78, 93), (94, 62, 77), (100, 81, 98)]
        targets = {}
        signs = [(82, 77.5, 0), (103, 93, -1)]
        events = list(_attacks(notes, stems, [], [], 5, True, [], signs, targets=targets, chords={}))
        self.assertEqual([e[2] for e in events], [0, 1, 1.5])
        self.assertEqual(targets[103, 80], 103)

    def test_a_flag_can_finish_a_short_upper_stem(self):
        from bench.direction_reference import _events, _staves

        def times(height):
            paths = self.lines + [_line(83, 80.5, 83, 90), _line(113, 74, 113, 90)]
            staff, = _staves(paths)
            notes = [self.spans[0], _symbol('œ', 80, 90), _symbol('j', 86, height), _symbol('œ', 110, 90)]
            return [e[3] for e in _events(notes, staff, 0)]

        self.assertEqual(times(78), [0, .5])
        self.assertEqual(times(80), [])

    def test_two_short_encore_stem_segments_can_reach_a_beam(self):
        from bench.direction_reference import _encore_staves

        def strokes(height):
            return _encore_staves({(90, 20): [(20, 130)]}, {(87, False, 5): [80, height]}, set(), [], [])[0][4]

        self.assertEqual(strokes(84.9), [(87, 80, 89.9)])
        self.assertEqual(strokes(84.5), [])

    def test_aloisen_upper_flag_reaches_the_stem_of_a_third(self):
        from bench.direction_reference import _events, _staves

        def beats(width):
            staff, = _staves(self.lines + [_line(83, 55.3, 83, 76.65), _line(77, 82.5, 77, 99),
                                           _line(114, 58, 114, 74.5), _line(108, 82, 108, 98)])
            chord = [_symbol('œ', 80, y) for y in (72.5, 77.5, 82.5)]
            other = [_symbol('œ', 111, y) for y in (75, 82)]
            flag = dict(font='Aloisen', size=20, chars=[(ord('j'), 0, (77, 72.5), (77, 55, 77 + width, 75))])
            spans = [self.spans[0], *chord, flag, _symbol('J', 80, 94), *other]
            return [e[3] for e in _events(spans, staff, 0, lower_targets={}, chord_targets={})]

        self.assertEqual(beats(10.92), [0, .5])
        self.assertEqual(beats(9), [])

    def test_two_lower_dots_extend_one_half_note_under_a_beam(self):
        from bench.direction_reference import _lengths

        heads = [(70, 1), (80, 2)]
        stems = [(83, 44, 69), (77, 80, 98), (113, 44, 69)]
        beams = [(83, 43, 113, 45.5, 2.5)]

        def lengths(end):
            signs = [(86, 80.5, 0), (end, 80.5, 0)]
            return _lengths(heads, stems[:2], beams, stems, signs, 80, 5)

        self.assertEqual(lengths(91), [.5, 3.5])
        self.assertIsNone(lengths(86))

    def test_a_short_lower_stem_can_stop_at_a_ledger_line(self):
        from bench.direction_reference import _attacks

        notes = [(80, 90, 1), (80, 97.5, 2), (100, 92.5, 1)]
        stems = [(82, 72, 89.5), (78.1, 98, 105), (102, 75, 92)]
        attacks = list(_attacks(notes, stems, [], [], 5, True, [], [], targets={}, top=70))
        self.assertEqual([e[2] for e in attacks], [0, 1])

    def test_three_lower_chords_fix_the_end_of_an_opening_rest(self):
        from bench.direction_reference import _opening_delay

        notes = [(x, y, 1) for x in (160, 190, 220) for y in (80, 90)]
        attacks = [(x, 130, 0, q, 10, 2) for x, q in ((70, 0), (120, 4), (160, 7), (190, 8), (220, 9))]
        self.assertEqual(_opening_delay(notes, attacks, 85, 5), 7)
        self.assertIsNone(_opening_delay(notes, attacks[:-1], 85, 5))
        self.assertIsNone(_opening_delay(notes, attacks, 40, 5))

    def test_a_whole_rest_above_a_lower_phrase_delays_the_first_attack(self):
        from bench.direction_reference import _events, _staves

        lines = self.lines + [_line(20, y, 410, y) for y in range(140, 161, 5)] + [_line(20, 70, 20, 160)]
        spans = [self.spans[0], _symbol('&', 28, 155), dict(font='Maestro', size=20,
                 chars=[(ord('∑'), 1, (87, 80), (87, 70, 93.38, 80))])]
        for x in (55, 95, 135, 175, 215, 245, 275):
            value = '˙' if x < 175 else 'œ'
            for y in (145, 155):
                spans.append(_symbol(value, x, y))
            lines.extend([_line(x + 3, 129, x + 3, 145), _line(x - 3, 155, x - 3, 171)])
        for x in (215, 245, 275):
            spans.extend([_symbol('œ', x, 80), _symbol('œ', x, 80)])
            lines.extend([_line(x + 3, 64, x + 3, 80), _line(x - 3, 80, x - 3, 96)])
        first, second = _staves(lines)
        attacks = list(_events(spans, first, 0, (), {}, {}, {}, {}, below=(second, (), None)))
        self.assertEqual([e[3] for e in attacks], [7, 8, 9])

    def test_a_metronome_equation_does_not_stop_accidental_timing(self):
        from bench.direction_reference import _events, _staves

        def beats(text):
            staff, = _staves(self.paths)
            equation = [_symbol(c, 90 + 6 * j, 64) for j, c in enumerate(text)]
            return [e[3] for e in _events([*self.spans, *equation], staff, 0)]

        self.assertEqual(beats('Ú∞¢'), [0, 1, 3])
        self.assertEqual(beats('Ú∞'), [0])

    def test_each_small_note_after_the_half_requires_a_fermata_and_a_stem(self):
        from bench.direction_reference import _closing_graces

        heads = [dict(_symbol('œ', x, 80), size=13.3, font='NWC2STDA') for x in (100, 113)]
        holds = [dict(_symbol('y', x, 62), font='NWC2STDA') for x in (101, 114)]
        lines = [(102, 69, 80), (115, 69, 80)]

        def pair(marks, stems):
            return _closing_graces(heads + marks, 80, 80, 120, 5, stems, [100, 113])

        self.assertEqual(pair(holds, lines), [(100, 80), (113, 80)])
        self.assertEqual(pair(holds[1:], lines), [])
        self.assertEqual(pair(holds, lines[1:]), [])

    def test_a_printed_half_note_can_share_a_quarter_in_a_moving_pair(self):
        from bench.direction_reference import _attacks

        heads = [(80, 70, 2), (80, 70, 1), (80, 80, 1), (112, 70, 1), (112, 80, 1)]
        stems = [(83, 54, 69), (77, 81, 97), (115, 54, 69), (109, 81, 97)]

        def times(notes):
            return [e[2] for e in _attacks(notes, stems, [], [], 5, True, [], [], targets={}, chords={})]

        self.assertEqual(times(heads), [0, 1])
        self.assertEqual(times([(80, 74, 2), *heads[1:]]), [])

    def test_an_inner_quarter_repeats_beside_the_next_upper_stem(self):
        from bench.direction_reference import _attacks

        heads = [(80, 70, 1), (80, 75, 1), (80, 85, 1), (106, 72.5, 1), (106, 87.5, 1), (112, 75, 1)]
        stems = [(83, 54, 69.5), (77, 85.5, 101), (109, 57, 72), (103, 88, 104)]
        voices = {}
        beats = [e[2] for e in _attacks(heads, stems, [], [], 5, True, [], [], targets={}, chords=voices)]
        self.assertEqual(beats, [0, 1])
        self.assertEqual([voices[x, 75] for x in (80, 112)], [1, 1])

    def test_two_small_quarters_can_fill_a_sustained_half(self):
        from bench.direction_reference import _moving_cues

        notes = [(80, 70, 2), (80, 80, 2)]
        lines = [(83, 54, 69.5), (77, 80.5, 96), (86, 63, 72), (111, 66, 75)]
        cues = [(84, 72.5, 1), (109, 75, 1)]
        targets, voices = {}, {}
        events = _moving_cues(notes, cues, lines, [], 5, 70, targets, voices)
        self.assertEqual([e[2] for e in events], [0, 1])
        self.assertEqual(targets[84, 72.5], 80)
        self.assertEqual(voices[109, 75], 3)
        self.assertIsNone(_moving_cues(notes, cues, lines[:-1], [], 5, 70, {}, {}))

    def test_a_stemless_ison_on_the_barline_can_repeat_after_the_meter(self):
        from bench.direction_reference import _events, _staves

        lines = self.lines + [_line(80, 70, 80, 90), _line(117, 72, 117, 90), _line(152, 70, 152, 89)]
        spans = [self.spans[0], _symbol('˙', 81, 95), _symbol('6', 90, 75), _symbol('4', 90, 85),
                 _symbol('˙', 109, 95), _symbol('˙', 114, 90), _symbol('œ', 149, 89)]
        staff, = _staves(lines)
        cues = {}
        events = list(_events(spans, staff, 0, ison_targets=cues))
        self.assertEqual([e[3] for e in events], [0, 2])
        self.assertEqual(cues[81, 95], 114)
        self.assertEqual(cues[109, 95], 114)

    def test_one_three_requires_both_beams_and_a_matching_beat(self):
        from bench.direction_reference import _parallel_triplet

        notes = [(x, y, 1) for x in (60, 75, 90, 105) for y in (80, 85)]
        strokes = [(x + 3, 62, 80) for x in (60, 75, 90)] + [(x - 3, 85, 102) for x in (60, 75, 90)]
        beams = [(63, 61, 93, 63.5, 2.5), (57, 101, 87, 103.5, 2.5)]

        def read(end, lines, threes=((77, 58),)):
            return list(_parallel_triplet(notes, strokes, lines, threes, 5, [(60, 4), (105, end)]))

        self.assertEqual(read(5, beams), [(60, 80, 4), (75, 80, 4 + 1/3), (90, 80, 4 + 2/3)])
        self.assertFalse(read(5, beams[:1]))
        self.assertFalse(read(5, beams, ()))
        self.assertFalse(read(5.5, beams))

    def test_second_beam_must_reach_both_stems(self):
        from bench.direction_reference import _beam_count

        stems = [(83, 62, 80), (113, 62, 80)]
        main = (83, 61, 113, 63.5, 2.5)
        inner = (83, 65, 113, 67.5, 2.5)
        for stem in stems:
            self.assertEqual(_beam_count(stem, stems, [main, inner], 5), 2)
            self.assertIsNone(_beam_count(stem, stems, [main, main], 5))
        self.assertIsNone(_beam_count(stems[0], stems, [main, (83, 65, 102, 67.5, 2.5)], 5))

    def test_ison_and_arrow_leave_the_melody_time_unchanged(self):
        for symbol, font, width in [('j', 'EngraverFontExtras', 4.76), ('L', 'EngraverFontExtras', 4.76),
                                    ('O', 'Maestro', 6), ('O', 'Petrucci', 5.4)]:
            span = dict(font=font, size=20, chars=[(ord(symbol), 0, (95, 80), (95, 70, 95 + width, 80))])
            level, = assignments([self.level], self.spans + [span], self.paths)
            self.assertEqual(level['onset'], 3)

    def test_displaced_whole_note_and_moving_voice(self):
        from bench.direction_reference import _attacks

        def events(notes, stems):
            chords = {}
            attacks = list(_attacks(notes, stems, [], [], 5, True, [], [], targets={}, chords=chords))
            return [time for _, _, time, _ in attacks], chords

        upper = [(80, 80, 1), (89.2, 80, 4), (110, 75, 2), (140, 77.5, 1)]
        up = [(83, 63, 80), (113, 58, 75), (143, 60, 77.5)]
        self.assertEqual(events(upper, up)[0], [0, 1, 3])
        self.assertEqual(events(upper, [])[0], [])
        lower = [(80, 80, 4), (87.1, 82.5, 2), (110, 85, 2)]
        down = [(84.2, 82.5, 100), (107, 85, 103)]
        self.assertEqual(events(lower, down), ([0, 2], {(80, 80): 1, (87.1, 82.5): 2}))
        self.assertEqual(events(lower, [(90, 65, 82.5), down[1]])[0], [])

    def test_courtesy_parentheses_leave_the_beat_unchanged(self):
        for font, code, width, size in [('Petrucci', 0xf028, .241, 10), ('Anastasia', 40, .165, 20)]:
            brackets = [dict(font=font, size=size, chars=[(code + j, 0, (x, 80), (x, 70, x + size * width, 80))])
                        for j, x in enumerate((92, 101))]
            level, = assignments([self.level], self.spans + brackets, self.paths)
            self.assertEqual(level['onset'], 3)
            brackets[0]['size'] *= 1.5
            self.assertEqual(assignments([self.level], self.spans + brackets, self.paths), [])

    def test_quarter_rest_above_a_whole_ison(self):
        whole = _symbol('ϖ', 52, 95)
        rest = _symbol('Œ', 51, 65)
        initial = dict(self.level, x=80)
        words = self.spans + [rest, whole]
        result, = assignments([initial], words, self.paths)
        self.assertEqual(result['onset'], 1)
        for others in ([rest], [rest, _symbol('ϖ', 52, 85)], [rest, _symbol('ϖ', 62, 95)]):
            self.assertEqual(assignments([initial], self.spans + others, self.paths), [])
        connector = _line(20, 70, 20, 135)
        self.assertEqual(assignments([initial], words, self.paths + [connector]), [])

    def test_quarter_rest_beside_a_breve_ison(self):
        cue = _symbol('W', 40, 95)
        cue['chars'] = [(ord('W'), 0, (34, 95), (34, 85, 45.88, 95))]
        spans = self.spans + [cue]
        self.assertEqual(assignments([self.level], spans, self.paths), [])
        for x in (38, 51):
            result, = assignments([self.level], spans + [_symbol('Œ', x, 80)], self.paths)
            self.assertEqual(result['onset'], 4)
        self.assertEqual(assignments([self.level], spans + [_symbol('Œ', 65, 80)], self.paths), [])

    def test_paired_ison_cues_beside_the_syllable(self):
        cues = [_symbol('W', 94, 85), _symbol('W', 94.5, 95)]
        self.assertEqual(assignments([self.level], self.spans + cues[:1], self.paths), [])
        level, = assignments([self.level], self.spans + cues, self.paths)
        self.assertEqual(level['onset'], 3)

    def test_full_breve_before_a_recitation_gap(self):
        def breve(x, width=11.88):
            return dict(font='Maestro', size=20, chars=[(ord('W'), 0, (x, 85), (x, 75, x + width, 85))])

        notes = [self.spans[0], _symbol('œ', 140), _symbol('œ', 180)]
        paths = self.lines + [_line(x, 62, x, 80) for x in (143, 183)]
        result, = assignments([self.level], notes + [breve(63)], paths)
        self.assertEqual((result['bar'], result['onset']), (0, 8))
        for extra in [[breve(63, 6)], [breve(101)], [breve(63), _symbol('Œ', 95, 80)]]:
            self.assertEqual(assignments([self.level], notes + extra, paths), [])
        self.assertEqual(assignments([self.level], notes + [breve(63)], paths + [_line(73, 67, 73, 85)]), [])

    def test_two_voices_recite_on_a_breve_chord(self):
        from bench.direction_reference import _events, _staves

        def breve(y, width=11.88):
            return dict(font='Maestro', size=20, chars=[(ord('W'), 0, (94, y), (94, y - 10, 94 + width, y))])

        notes = [_symbol('œ', x, y) for x in (60, 180) for y in (75, 85)]
        strokes = [_line(x + 3, 59, x + 3, 75) for x in (60, 180)]
        strokes += [_line(x - 3, 85, x - 3, 101) for x in (60, 180)]
        staff, = _staves(self.lines + strokes)

        def beats(*chord):
            targets = {}
            times = [q for _, _, _, q, _, _ in _events(
                [self.spans[0], *notes, *chord], staff, 0, chord_targets=targets)]
            return times, targets

        self.assertEqual(beats(breve(85), breve(75)), ([0, 1, 9], {(99.94, 75): 1, (99.94, 85): 2}))
        self.assertEqual(beats(breve(85))[0], [0])
        self.assertEqual(beats(breve(85), breve(85))[0], [0])
        self.assertEqual(beats(breve(85), breve(75, 6))[0], [0])

    def test_upward_eighth_flag_above_the_pitch_band(self):
        from bench.direction_reference import _events, _staves

        spans = [self.spans[0], _symbol('œ', 80, 60), _symbol('œ', 115, 65)]
        paths = self.lines + [_line(83, 43, 83, 59.5), _line(118, 48, 118, 65)]
        staff, = _staves(paths)
        for font, width in (('Maestro', 6.6), ('Petrucci', 6.62)):
            def beats(x):
                flag = dict(font=font, size=20, chars=[(ord('j'), 0, (x, 48), (x, 43, x + width, 58))])
                return [a[3] for a in _events([*spans, flag], staff, 0)]

            self.assertEqual(beats(83), [0, .5])
            self.assertEqual(beats(86), [0, 1])

    def test_downward_eighth_flag_at_the_pitch_band_edge(self):
        from bench.direction_reference import _events, _staves

        spans = [self.spans[0], _symbol('œ', 80, 97.5), _symbol('œ', 115, 90)]
        paths = self.lines + [_line(77, 98, 77, 115), _line(112, 90, 112, 107)]
        staff, = _staves(paths)
        flag = dict(font='Maestro', size=20, chars=[(ord('J'), 0, (77, 110), (77, 101, 83.6, 115))])
        self.assertEqual([a[3] for a in _events([*spans, flag], staff, 0)], [0, .5])
        self.assertEqual([a[3] for a in _events(spans, staff, 0)], [0, 1])

    def test_moving_voice_beside_full_breves(self):
        from bench.direction_reference import _events, _staves

        def read(*, lower=True, rest=True, shift=0, reverse=False, short=False):
            held, melody = (75, 85) if lower else (85, 75)
            spans = [self.spans[0]]
            for x in (60, 220 + shift):
                spans.append(dict(font='Maestro', size=20, chars=[
                    (ord('W'), 0, (x - 6, held), (x - 6, held - 10, x + 5.88, held))]))
            if rest:
                spans.append(_symbol('Œ', 60, 100 if lower else 60))
            paths = self.lines + [_line(20, 70, 20, 130)]
            for j in range(int(rest), 16 - int(short)):
                x = 60 + 20 * j
                spans.append(_symbol('œ', x, melody))
                side = -1 if lower != (reverse and j == 5) else 1
                paths.append(_line(x + 3 * side, melody, x + 3 * side, melody - side * 16))
            staff, = _staves(paths)
            targets = {}
            result = list(_events(spans, staff, 0, chord_targets=targets))
            return [q for _, _, _, q, _, _ in result], targets

        for lower in (False, True):
            for rest in (False, True):
                times, targets = read(lower=lower, rest=rest)
                self.assertEqual(times, list(range(int(rest), 16)))
                self.assertEqual(list(targets.values()), [2 if lower else 1] * len(times))
        for change in (dict(shift=10), dict(reverse=True), dict(short=True)):
            self.assertEqual(read(**change), ([], {}))

    def test_breve_beside_a_chant_note(self):
        for x in (70, 80, 90):
            level, = assignments([self.level], self.spans + [_symbol('W', x, 90)], self.paths)
            self.assertEqual(level['onset'], 3)
        for x in (52, 95):
            self.assertEqual(assignments([self.level], self.spans + [_symbol('W', x, 90)], self.paths), [])
        self.assertEqual(assignments([self.level], self.spans + [_symbol('W', 90, 90)],
                                     self.paths + [_line(86, 70, 86, 90)]), [])

    def test_accidental_parentheses_and_chant_cues(self):
        for symbol, font, width in [('´', 'Maestro', 2.54), ('\uf0ab', 'Maestro', 2.54),
                                    ('*', 'Maestro', 8.64), ('\ue26a', 'Bravura', 4), ('\ue26b', 'Leland', 4)]:
            span = dict(font=font, size=20, chars=[(ord(symbol), 0, (95, 80), (95, 70, 95 + width, 80))])
            level, = assignments([self.level], self.spans + [span], self.paths)
            self.assertEqual(level['onset'], 3)

    def test_opening_repeat_dots_with_the_minus_code(self):
        paths = self.paths + [_line(59, 70, 59, 90), _line(63, 70, 63, 90)]
        dots = [dict(font='Maestro', size=20, chars=[(ord('−'), 0, (65, y), (65, y - 10, 68.1, y))])
                for y in (77.5, 82.5)]
        level, = assignments([self.level], self.spans + dots, paths)
        self.assertEqual((level['bar'], level['onset']), (0, 3))

    def test_short_secondary_beam_on_either_side_of_the_staff(self):
        heads = [*self.spans[:2], _symbol('.', 87, 78), _symbol('œ', 110), self.spans[-1]]
        for direction in (1, -1):
            edge = 110 + 3 * direction
            tip = 80 - 18 * direction
            stems = [_line(x, min(tip, 80), x, max(tip, 80)) for x in (edge - 30, edge)]
            paths = self.lines + stems + [self.stems[-1]]
            paths.extend(_line(edge - 30, tip + i / 10, edge, tip + i / 10) for i in range(-12, 13))
            y = tip + 3.75 * direction
            box = (edge - 4, y - 1.25, edge, y + 1.25)
            hook = dict(type='f', rect=box, items=[('re', box, 1)])
            mark, = assignments([self.level], heads, paths + [hook])
            self.assertEqual(mark['onset'], 1)
            plain, = assignments([self.level], heads, paths)
            self.assertEqual(plain['onset'], 1.25)
            self.assertEqual(assignments([self.level], heads, paths + [hook, hook]), [])

    def test_smufl_flags_on_stem_tips_outside_the_staff(self):
        spans = [self.spans[0], _symbol('œ', 80), _symbol('.', 87, 78), _symbol('œ', 110, 62.5),
                 _symbol('œ', 110, 85), _symbol('\ue240', 115.5, 45), _symbol('\ue241', 110, 102.5),
                 self.spans[-1]]
        spans = [dict(s, font='Bravura') if i in (5, 6) else s for i, s in enumerate(spans)]
        paths = self.paths[:6] + [_line(113, 45, 113, 62.5), _line(107, 85, 107, 102.5), self.stems[-1]]
        level, = assignments([self.level], spans, paths)
        self.assertEqual(level['onset'], 2)
        self.assertEqual(assignments([self.level], spans[:5] + spans[6:], paths), [])

    def test_barline_ends_and_wide_repeat(self):
        strokes = [_line(x, 70, x, 90.5) for x in (95, 104, 120)]
        dots = [_symbol('.', x, y) for x in (92, 107) for y in (77.5, 82.5)]
        paths = self.paths + strokes
        level, = assignments([self.level], self.spans + dots, paths)
        self.assertEqual((level['bar'], level['onset']), (2, 0))
        level, = assignments([self.level], self.spans, paths)
        self.assertEqual((level['bar'], level['onset']), (3, 0))

    def test_slur_above_stems(self):
        slur = dict(type='fs', rect=(83, 59, 113, 64), items=[
            ('c', (83, 64), (93, 59), (103, 59), (113, 64)), ('c', (113, 64), (103, 60), (93, 60), (83, 64))])
        mark, = assignments([self.level], self.spans, self.paths + [slur])
        self.assertEqual(mark['onset'], 3)

    def test_adjacent_level_makes_a_hairpin_end_uncertain(self):
        wedge = dict(mark='crescendo', x=80, y=55, x2=110)
        next_level = dict(self.level, x=134, y=55)
        marks = assignments([wedge, next_level], self.spans, self.paths)
        self.assertEqual([m['mark'] for m in marks], ['mf'])

    def test_shared_whole_before_a_divided_entry(self):
        from bench.direction_reference import _attacks

        chords = [(x, y, 1) for x in (150, 180) for y in (75, 85)]
        stems = [(153, 60, 75), (147, 85, 100), (183, 60, 75), (177, 85, 100)]

        def beats(first, following, lines=stems):
            attacks = _attacks([first, *following], lines, [], [], 5, True, [], [], targets={}, chords={})
            return [q for _, _, q, _ in attacks]

        self.assertEqual(beats((80, 80, 4), chords), [0, 4, 5])
        self.assertEqual(beats((140, 80, 4), chords), [])
        self.assertEqual(beats((80, 80, 4), chords[:2]), [])
        self.assertEqual(beats((80, 80, 4), chords, stems + [(83, 65, 80)]), [])

    def test_whole_notes_in_a_long_phrase(self):
        spans = [self.spans[0], _symbol('w', 80), _symbol('w', 80, 85), self.spans[2],
                 _symbol('˙', 110, 85), _symbol('w', 140), _symbol('w', 140, 85)]
        paths = self.lines + [self.stems[1], _line(107, 85, 107, 102)]
        level, = assignments([self.level], spans, paths)
        self.assertEqual(level['onset'], 6)
        self.assertEqual(assignments([self.level], spans, paths + [self.stems[0]]), [])

    def test_whole_note_and_empty_bars(self):
        spans = [self.spans[0], _symbol('w', 140)]
        paths = self.lines + [_line(x, 70, x, 90) for x in (65, 100)]
        mark, = assignments([self.level], spans, paths)
        self.assertEqual((mark['bar'], mark['onset']), (2, 0))


if __name__ == '__main__':
    unittest.main()
