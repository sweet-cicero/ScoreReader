"""Check the PDF reference pitch independently of reader pitch calculations."""
import unittest

from bench.accidental_reference import _anchors, _pitch, _staff_lines, add_timing, pitch_labels


def symbol(char, x, y, size=24):
    return dict(font='Maestro', size=size, chars=[(ord(char), 0, (x - 3, y), (x - 3, y - 8, x + 3, y))])


class AccidentalTimingTest(unittest.TestCase):
    def setUp(self):
        from bench.test_direction_reference import _line

        self.lines = [_line(20, y, 410, y) for y in range(70, 91, 5)]
        self.paths = self.lines + [_line(83, 62, 83, 80), _line(143, 62, 143, 80)]
        self.spans = [symbol('&', 28, 85, 20), symbol('œ', 80, 80, 20),
                      symbol('b', 132, 80, 20), symbol('œ', 140, 80, 20)]
        self.flat = dict(mark='flat', x=132, y=80, target_x=140, target_y=80)

    def test_courtesy_sign_with_separate_parentheses(self):
        for font, left, right, sign, y in [('Anastasia', '(', ')', 'n', 85),
                                           ('Leland', '\ue26a', '\ue26b', '\ue261', 80)]:
            def piece(ch, x, base):
                return dict(font=font, size=20, chars=[(ord(ch), 0, (x, base), (x, 68, x + 3.3, base))])

            parts = [piece(right, 135.3, y), piece(sign, 132, 80), piece(left, 128.7, y)]
            for brackets, expected in [(parts, True), (parts[:2], False)]:
                enclosed = set()
                _anchors(brackets, enclosed=enclosed)
                self.assertEqual(('natural', 133.65, 80) in enclosed, expected)

    def test_courtesy_sign_with_a_single_glyph(self):
        label = dict(self.flat, mark='natural')
        labels, _ = pitch_labels([label], [*self.spans[:2], symbol('N', 132, 80, 20), self.spans[-1]])
        self.assertTrue(labels[0]['parentheses'])

    def test_arrow_enclosed_by_a_single_pair_of_parentheses(self):
        def piece(font, ch, x, y, width):
            return dict(font=font, size=20, chars=[(ord(ch), 0, (x, y), (x, y - 8, x + width, y))])

        arrow = piece('EngraverFontExtras', 'j', 110, 80, 4.76)
        for x, y, width, expected in [(106, 80, 11.94, True), (106, 85, 11.94, False),
                                     (106, 80, 10, False), (108.5, 80, 11.94, False)]:
            frame = piece('Petrucci', '}', x, y, width)
            spans = [*self.spans[:2], frame, arrow, self.spans[-1]]
            enclosed = set()
            _anchors(spans, enclosed=enclosed)
            self.assertEqual(('flat-up', 112.38, 80) in enclosed, expected)
            target = dict(self.flat, clef_pitch='G4', clef_y=85)
            if expected:
                self.assertEqual(add_timing([target], spans, self.paths), {'timed': 1})
                self.assertEqual(add_timing([target], [*self.spans, frame], self.paths), {'rhythm': 1})

    def test_petrucci_parentheses_above_a_full_half_note(self):
        half = symbol('˙', 80, 80, 20)
        cue = dict(font='Petrucci', size=10, chars=[(113, 0, (78.31, 62.5), (78.31, 55, 81.69, 62.5))])
        frame = dict(font='Petrucci', size=20, chars=[(125, 0, (74, 62.5), (74, 52, 85.94, 62.5))])
        spans = [self.spans[0], half, frame, cue, *self.spans[2:]]
        mark = dict(self.flat, clef_pitch='G4', clef_y=85)
        self.assertEqual(add_timing([mark], spans, self.paths), {'timed': 1})
        self.assertEqual(mark['onset'], 2)

    def test_ison_letter_centers_over_one_attack(self):
        cue = dict(ison=True, step='B', mark='flat', target_y=55, clef_pitch='G4', clef_y=85)
        labels = [dict(cue, target_x=x) for x in (144, 110)]
        counts = add_timing(labels, self.spans, self.paths)
        self.assertEqual(counts, {'timed': 1, 'rhythm': 1})
        self.assertEqual((labels[0]['onset'], labels[0]['voice']), (1, 1))
        self.assertNotIn('onset', labels[1])

    def test_short_first_staff_without_a_clef(self):
        from bench.test_direction_reference import _line

        lines = [_line(140, y, 410, y) for y in range(10, 31, 5)]
        labels = [dict(self.flat, clef_pitch='G4', clef_y=85)]
        spans = [*self.spans, symbol('œ', 210, 15, 20), symbol('˙', 260, 20, 20)]
        self.assertEqual(add_timing(labels, spans[:-1], lines + self.paths), {'rhythm': 1})
        self.assertEqual(add_timing(labels, spans, lines + self.paths), {'timed': 1})
        self.assertEqual((labels[0]['staff'], labels[0]['onset']), (1, 1))

    def test_filled_barline_crosses_all_five_staff_lines(self):
        for top, bar, onset in [(70, 1, 0), (75, 0, 1)]:
            path = dict(type='f', rect=(109, top, 110, 90), items=[('re', (109, top, 110, 90), -1)])
            labels, _ = pitch_labels([self.flat], self.spans)
            self.assertEqual(add_timing(labels, self.spans, self.paths + [path]), {'timed': 1})
            self.assertEqual((labels[0]['bar'], labels[0]['onset']), (bar, onset))

    def test_legacy_and_smufl_head_durations(self):
        for font, clef, half, filled in [('MScore', '\ue050', '\ue0a3', '\ue0a4'),
                                          ('OpusStd', '&', '˙', 'œ'), ('Opus', '&', '˙', 'œ'),
                                          ('Aloisen', '\uf080', '|', 't')]:
            with self.subTest(font=font):
                spans = [dict(symbol(c, x, y, 20), font=font)
                         for c, x, y in [(clef, 28, 85), (half, 80, 80), (filled, 140, 80)]]
                labels = [dict(self.flat, clef_pitch='G4', clef_y=85)]
                self.assertEqual(add_timing(labels, spans, self.paths), {'timed': 1})
                self.assertEqual(labels[0]['onset'], 2)

    def test_sonata_heads_have_identical_widths(self):
        from unittest.mock import patch

        def glyph(gid, x, y, width):
            a = x - width / 2
            return 0xfffd, gid, (a, y), (a, y - 8, a + width, y)

        spans = [dict(font='Sonata', size=20, chars=[
            glyph(1, 28, 90, 12.22), glyph(2, 80, 80, 6), glyph(3, 140, 80, 6)])]
        labels = [dict(self.flat, clef_pitch='G4', clef_y=85)]
        self.assertEqual(add_timing(labels, spans, self.paths), {'rhythm': 1})
        with patch('bench.direction_reference._sonata_symbols', return_value={2: '˙', 3: 'œ'}):
            self.assertEqual(add_timing(labels, spans, self.paths), {'timed': 1})
        self.assertEqual(labels[0]['onset'], 2)

    def test_one_pitch_and_two_measures(self):
        from bench.test_direction_reference import _line

        labels, _ = pitch_labels([dict(self.flat, voice=2, onset=7)], self.spans)
        for edges, bar, onset in [([], 0, 1), ([_line(115, 70, 115, 90)], 1, 0)]:
            self.assertEqual(add_timing(labels, self.spans, self.paths + edges), {'timed': 1})
            self.assertEqual([labels[0][k] for k in ('staff', 'bar', 'onset', 'voice')], [0, bar, onset, 1])

    def test_encore_stem_segments_and_an_ison_after_a_short_staff(self):
        def glyph(ch, x, y=80, size=20):
            return dict(symbol(ch, x, y, size), font='Anastasia')

        def staff(start, end, bottom):
            return [dict(font='Anastasia', size=20,
                         chars=[(ord('='), 0, (x, bottom), (x, bottom - 20, x + 20, bottom))])
                    for x in range(start, end, 20)]

        # The short staff above the clef has no clef of its own.
        spans = staff(120, 180, 40) + staff(20, 40, 90) + staff(70, 180, 90)
        spans.extend([glyph('&', 28, 90), glyph('l', 79, 90), glyph('w', 82, 90, 14),
                      glyph('ˆ', 95), glyph('j', 95), glyph('b', 132), glyph('\uf0f6', 140)])
        for x in (95, 140):
            spans.extend(glyph('«', x, y) for y in (80, 75, 70, 68))
        from bench.test_direction_reference import _line

        for paths, bar, onset in [([], 0, 0.5), ([_line(115, 70, 115, 90)], 1, 0)]:
            labels = [dict(self.flat, clef_pitch='G4', clef_y=85)]
            self.assertEqual(add_timing(labels, spans, paths), {'timed': 1})
            self.assertEqual([labels[0][k] for k in ('staff', 'bar', 'onset', 'voice')], [1, bar, onset, 1])
        # A gap in the stem prevents a duration check.
        incomplete = [s for s in spans if s['chars'][0][2] != (92, 75)]
        self.assertEqual(add_timing([dict(self.flat, clef_pitch='G4', clef_y=85)], incomplete, []), {'rhythm': 1})

    def test_subset_glyphs_and_rests_before_a_printed_flat(self):
        from bench.direction_reference import _maestro_codes

        def subset(gid, width, x, y=80):
            half = width / 100
            return dict(font='MaestroSubset', size=20,
                        chars=[(0xfffd, gid, (x - half, y), (x - half, y - 8, x + half, y))])

        for gid, width, char in [(88, 421, 'w'), (69, 421, 'c'), (44, 330, 'J'), (75, 330, 'j'), (75, 421, '�')]:
            with self.subTest(gid=gid, width=width):
                code, _, _, _ = next(_maestro_codes(subset(gid, width, 80)))
                self.assertEqual(chr(code), char)
        spans = [subset(9, 708, 28, 85), subset(160, 287, 50), subset(161, 319, 80),
                 subset(68, 209, 132), subset(161, 319, 140)]
        labels, _ = pitch_labels([self.flat], spans)
        self.assertEqual(add_timing(labels, spans, self.paths), {'timed': 1})
        self.assertEqual(labels[0]['onset'], 2)

    def test_measure_segments_and_printed_barline(self):
        from bench.test_direction_reference import _line

        for joined in (True, False):
            x = 110 if joined else 124
            lines = [_line(start, y, end, y) for y in range(70, 91, 5) for start, end in ((20, 110), (x, 410))]
            paths = lines + self.paths[5:] + [_line(110, 70, 110, 90)]
            labels, _ = pitch_labels([self.flat], self.spans)
            result = add_timing(labels, self.spans, paths)
            if joined:
                self.assertEqual(result, {'timed': 1})
                self.assertEqual((labels[0]['bar'], labels[0]['onset']), (1, 0))
            else:
                # The isolated right segment has no clef.
                self.assertEqual(result, {'rhythm': 1})

    def test_moving_voice_under_or_above_a_held_pitch(self):
        from bench.test_direction_reference import _line

        for upper, lower, voice in [('œ', '˙', 1), ('˙', 'œ', 2)]:
            spans = [self.spans[0], symbol(upper, 80, 80, 20), symbol(lower, 80, 85, 20), *self.spans[2:]]
            stems = self.lines + [_line(83, 62, 83, 80), _line(77, 85, 77, 102)]
            for stem, actual in [(_line(143, 62, 143, 80), 1), (_line(137, 80, 137, 97), 2)]:
                labels, _ = pitch_labels([self.flat], spans)
                result = add_timing(labels, spans, stems + [stem])
                if actual == voice:
                    self.assertEqual(result, {'timed': 1})
                    self.assertEqual((labels[0]['voice'], labels[0]['onset']), (voice, 1))
                else:
                    self.assertEqual(result, {'rhythm': 1})

    def test_ison_before_the_melody_and_a_centered_rest(self):
        labels, _ = pitch_labels([self.flat], self.spans)
        for sign, x, onset in [('w', 71, 1), ('Œ', 110, 2), ('‰', 110, 1.5)]:
            note = dict(labels[0])
            spans = self.spans + [symbol(sign, x, 80, 20)]
            self.assertEqual(add_timing([note], spans, self.paths), {'timed': 1})
            self.assertEqual(note['onset'], onset)
        for extra in [symbol('w', 60, 80, 20), symbol('Œ', 88, 80, 20)]:
            self.assertEqual(add_timing(labels, self.spans + [extra], self.paths), {'rhythm': 1})

    def test_ison_after_a_rest_and_beside_a_unison(self):
        labels, _ = pitch_labels([self.flat], self.spans)
        examples = [
            ([symbol('Œ', 29, 80, 20), symbol('w', 43, 80, 20)], 2),
            ([symbol('w', 88, 80, 20)], 1),
            ([symbol('w', 60, 85, 20)], 1),
        ]
        for cues, onset in examples:
            mark = dict(labels[0])
            self.assertEqual(add_timing([mark], self.spans + cues, self.paths), {'timed': 1})
            self.assertEqual(mark['onset'], onset)

    def test_two_copies_of_the_same_rest_before_an_ison(self):
        spans = self.spans + [symbol('Œ', x, 80, 20) for x in (55, 55.6)]
        spans.append(symbol('w', 74.8, 85, 20))
        labels, _ = pitch_labels([self.flat], spans)
        self.assertEqual(add_timing(labels, spans, self.paths), {'timed': 1})
        self.assertEqual(labels[0]['onset'], 2)

    def test_chant_whole_at_a_rest_or_next_to_a_unison(self):
        from bench.test_direction_reference import _line

        pair = [symbol('œ', 205, 75, 20)] * 2
        spans = self.spans + pair
        paths = self.paths + [_line(202, 75, 202, 92), _line(208, 57, 208, 75)]
        for cue, onset in [([symbol('w', 72, 85, 20)], 1), ([symbol('w', 86, 80, 20)], 1),
                           ([symbol('Œ', 60, 80, 20), symbol('w', 69, 80, 20)], 2)]:
            signs, _ = pitch_labels([self.flat], spans)
            self.assertEqual(add_timing(signs, spans + cue, paths), {'timed': 1})
            self.assertEqual(signs[0]['onset'], onset)

    def test_single_chant_note_before_a_double_stemmed_unison(self):
        from bench.test_direction_reference import _line

        paths = self.lines + [_line(77, 80, 77, 98), _line(143, 62, 143, 80),
                              _line(202, 75, 202, 92), _line(208, 57, 208, 75)]
        spans = self.spans + [symbol('œ', 205, 75, 20)] * 2
        labels, _ = pitch_labels([self.flat], spans)
        self.assertEqual(add_timing(labels, spans, paths), {'timed': 1})
        self.assertEqual((labels[0]['voice'], labels[0]['onset']), (1, 1))

    def test_two_durations_in_a_displaced_unison(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('˙', 86, 80, 20)]
        paths = self.paths + [_line(83, 80, 83, 98)]
        lower = dict(self.flat, target_x=86, target_y=80, clef_pitch='G4', clef_y=85)
        labels = [lower, dict(self.flat, clef_pitch='G4', clef_y=85)]
        self.assertEqual(add_timing(labels, spans, paths), {'timed': 2})
        self.assertEqual([(m['onset'], m['voice']) for m in labels], [(0, 2), (1, 1)])

    def test_stemless_half_note_with_the_chant_melody(self):
        from bench.test_direction_reference import _line

        for x in (72, 78, 80):
            lower = symbol('˙', x, 85, 20)
            spans = self.spans + [lower]
            signs = [dict(self.flat, clef_pitch='G4', clef_y=85),
                     dict(self.flat, target_x=x, target_y=85, clef_pitch='G4', clef_y=85)]
            self.assertEqual(add_timing(signs, spans, self.paths), {'timed': 2})
            self.assertEqual([(m['onset'], m['voice']) for m in signs], [(1, 1), (0, 1)])
            # A brace or a separate stem can indicate two voices.
            if x == 80:
                joined = self.paths + [_line(20, 70, 20, 150)]
                self.assertEqual(add_timing([dict(signs[0])], spans, joined), {'rhythm': 1})
                voiced = dict(self.flat, target_x=x, target_y=85, clef_pitch='G4', clef_y=85)
                self.assertEqual(add_timing([voiced], spans, self.paths + [_line(77, 85, 77, 102)]), {'timed': 1})
                self.assertEqual(voiced['voice'], 2)

    def test_bass_octave_on_one_stem(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('œ', 140, y, 20) for y in (85, 102.5)]
        labels = [dict(self.flat, target_y=y, clef_pitch='G4', clef_y=85) for y in (80, 85, 102.5)]
        self.assertEqual(add_timing(labels, spans, self.paths), {'rhythm': 3})
        self.assertEqual(add_timing(labels, spans, self.paths + [_line(137, 85, 137, 117)]), {'timed': 3})
        self.assertEqual([(m['onset'], m['voice']) for m in labels], [(1, 1), (1, 2), (1, 2)])

    def test_displaced_second_with_opposite_stems(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('œ', 86, 82.5, 20)]
        lower = dict(self.flat, target_x=86, target_y=82.5, clef_pitch='G4', clef_y=85)
        labels = [lower, dict(self.flat, clef_pitch='G4', clef_y=85)]
        self.assertEqual(add_timing(labels, spans, self.paths), {'rhythm': 2})
        self.assertEqual(add_timing(labels, spans, self.paths + [_line(83, 82.5, 83, 100)]), {'timed': 2})
        self.assertEqual([(m['onset'], m['voice']) for m in labels], [(0, 2), (1, 1)])
        self.assertNotIn('grace', lower)

    def test_two_sizes_of_quarter_notes_at_the_same_attack(self):
        from bench.direction_reference import _shared_quarter

        notes = [(84, 90, 1)]
        strokes = [(80, 90, 103), (87, 73, 90)]
        self.assertFalse(_shared_quarter(notes, 82, 90, strokes[:1], 5))
        self.assertFalse(_shared_quarter(notes, 82, 87.5, strokes, 5))
        self.assertTrue(_shared_quarter(notes, 82, 90, strokes, 5))
        self.assertEqual(notes, [(83, 90, 1), (83, 90, 1)])

    def test_small_ison_after_a_sung_unison_before_a_flat(self):
        from bench.direction_reference import _events, _staves
        from bench.test_direction_reference import _line

        small = [dict(symbol('˙', x, 80, 14), font='Anastasia') for x in (70, 122)]
        voices = [symbol('œ', x, 80, 20) for x in (80, 81, 110, 111)]
        end = [symbol('œ', 139, 77.5, 20), symbol('b', 133, 77.5, 20)]
        stems = [_line(x + 3, 64, x + 3, 80) for x in (81, 111)]
        stems += [_line(x - 3, 80, x - 3, 96) for x in (80, 110)]
        staff, = _staves(self.lines + stems + [_line(142, 60, 142, 77.5)])

        def beats(cues):
            spans = [self.spans[0], *cues, *voices, *end]
            return [e[3] for e in _events(spans, staff, 0)]

        self.assertEqual(beats(small), [0, 1, 2])
        self.assertEqual(beats(small[1:]), [0, 1])

    def test_three_whole_notes_share_one_beat_on_a_divided_staff(self):
        from bench.direction_reference import _attacks

        def read(middle=87.5, split=True, dots=(), stems=(), length=4):
            heads = [(80, 80, 4), (80, middle, length), (80, 95, 4), (122, 80, 4), (122, 90, 4)]
            chords = {}
            events = list(_attacks(heads, stems, [], [], 5, split, [], dots, targets={}, chords=chords))
            return [e[2] for e in events], chords

        self.assertEqual(read(), ([0, 4], {(80, 80): 1, (80, 95): 2}))
        self.assertEqual(read(95), read())
        self.assertEqual(read(split=False), ([], {}))
        self.assertEqual(read(length=2), ([], {}))
        self.assertEqual(read(stems=[(83, 65, 80)]), ([], {}))
        self.assertEqual(read(dots=[(87, 87.5, 0)])[0], [0])

    def test_short_stem_on_a_divided_part_above_the_staff(self):
        from bench.direction_reference import _attacks

        def read(tip, top=90, bass=True):
            heads = [(80, 75, 2), (80, 82.5, 2), (80, 92.5, 2), (120, 80, 4), (120, 90, 4)]
            stems = [(83, tip, 82), (77, 93, 109)] if bass else [(83, tip, 82)]
            chords = {}
            events = _attacks(heads, stems, [], [], 5, True, [], [], top=top, targets={}, chords=chords)
            return [e[2] for e in events], chords

        self.assertEqual(read(68), ([0, 2], {(80, 75): 1, (80, 82.5): 1, (80, 92.5): 2}))
        self.assertEqual(read(68, top=75), ([], {}))
        self.assertEqual(read(68, bass=False), ([], {}))
        self.assertEqual(read(71), ([], {}))

    def test_divided_parts_with_one_stem_per_head(self):
        from bench.direction_reference import _attacks

        def read(a, b, c, middle=2, flags=()):
            heads = [(80, 80, 2), (80.01, 85, middle), (80.01, 100, 2), (120, 80, 4), (120, 90, 4)]
            stems = [(83, 67, 80), (77, 100.5, 114), (a, b, c)]
            chords = {}
            events = _attacks(heads, stems, [], [], 5, True, [], flags, targets={}, chords=chords)
            return [e[2] for e in events], chords

        self.assertEqual(read(83, 72, 85), ([0, 2], {(80, 80): 1, (80.01, 85): 1, (80.01, 100): 2}))
        self.assertEqual(read(77, 85.5, 100), ([0, 2], {(80, 80): 1, (80.01, 85): 2, (80.01, 100): 2}))
        self.assertEqual(read(77, 85.5, 97), ([], {}))
        self.assertEqual(read(83, 72, 85, middle=1), ([], {}))
        self.assertEqual(read(83, 72, 85, flags=[(86, 77, 1)])[0], [0])

    def test_separate_flags_on_a_divided_part(self):
        from bench.direction_reference import _attacks

        def read(y):
            heads = [(80, 80, 1), (80, 85, 1), (80, 100, 1), (120, 80, 4), (120, 90, 4)]
            stems = [(83, 67, 80), (77, 100, 114), (83, 72, 85)]
            flags = [(86, 72, 1), (86, y, 1), (80, 109, -1)]
            return [e[2] for e in _attacks(heads, stems, [], [], 5, True, [], flags, targets={}, chords={})]

        self.assertEqual(read(77), [0, 0.5])
        self.assertEqual(read(74), [0])

    def test_overlapping_stems_above_a_sustained_bass(self):
        from bench.direction_reference import _attacks

        def read(tip):
            heads = [(80, 80, 1), (80, 85, 1), (80, 100, 2), (98, 80, 1), (98, 85, 1),
                     (120, 80, 4), (120, 90, 4)]
            stems = [(83, 67, 80), (77, 100, 114), (83, 72, 85), (101, tip, 80), (101, 69, 85)]
            return [e[2] for e in _attacks(heads, stems, [], [], 5, True, [], [], targets={}, chords={})]

        self.assertEqual(read(64), [0, 1, 2])
        self.assertEqual(read(67), [0])

    def test_two_half_notes_over_an_octave_of_whole_notes(self):
        from bench.direction_reference import _attacks

        def read(y, stem=(), signs=()):
            heads = [(80, 70, 2), (80, 85, 4), (80, y, 4), (110, 72.5, 2), (144, 80, 4), (144, 90, 4)]
            stems = [(83, 57, 70), (113, 58, 72)] + list(stem)
            chords = {}
            events = _attacks(heads, stems, [], [], 5, True, [], signs, targets={}, chords=chords)
            return [e[2] for e in events], chords

        self.assertEqual(read(102.5), ([0, 2, 4], {(80, 70): 1, (80, 85): 2, (80, 102.5): 2}))
        self.assertEqual(read(102.5, signs=[(87, 85, 0)])[0], [0])
        self.assertEqual(read(102.5, stem=[(77, 102.5, 118)]), ([], {}))
        self.assertEqual(read(100), ([], {}))

    def test_two_dotted_halves_under_a_moving_upper_voice_in_a_trio(self):
        from bench.direction_reference import _attacks

        def read(dots):
            heads = [(80, 75, 1), (80, 82.5, 2), (80, 87.5, 2), (100, 72.5, 1),
                     (120, 70, 1), (145, 75, 4), (145, 95, 4)]
            stems = [(83, 58, 75), (83, 65, 82), (77, 88, 103), (103, 56, 72), (123, 55, 70)]
            chords = {}
            events = _attacks(heads, stems, [], [], 5, True, [], dots, targets={}, chords=chords)
            return [e[2] for e in events], chords

        self.assertEqual(read([(86, 83, 0), (86, 88, 0)]),
                         ([0, 1, 2, 3], {(80, 75): 1, (80, 82.5): 2, (80, 87.5): 2}))
        self.assertEqual(read([(86, 83, 0)])[0], [0])
        self.assertEqual(read([(86, 88, 0)])[0], [0])

    def test_offset_unisons_with_a_sustained_upper_part(self):
        from bench.direction_reference import _attacks

        def read(first, second, stems, signs=()):
            heads = [(80, 80, first), (86.5, 80, second), (110, 85, 1), (130, 90, 1)]
            strokes = stems + [(107, 85, 100), (127, 90, 105)]
            targets, chords = {}, {}
            events = _attacks(heads, strokes, [], [], 5, True, [], signs, targets=targets, chords=chords)
            return [e[2] for e in events], chords

        outward = [(77, 80, 95), (89.5, 65, 80)]
        dot = [(92.5, 80, 0)]
        self.assertEqual(read(1, 2, outward, dot), ([0, 1, 2], {(86.5, 80): 1, (80, 80): 2}))
        self.assertEqual(read(1, 2, outward[:1], dot), ([], {}))
        self.assertEqual(read(1, 1, outward), ([], {}))
        self.assertEqual(read(4, 1, [(83.5, 80, 94)]), ([0, 1, 2], {(80, 80): 1, (86.5, 80): 2}))
        self.assertEqual(read(4, 1, []), ([], {}))

    def test_offset_heads_need_opposite_stems_at_their_own_edges(self):
        from bench.direction_reference import _attacks

        def read(y, x, tail, top=70):
            heads = [(80, 95, 1), (x, y, 1), (120, 90, 4), (120, 100, 4)]
            stems = [(83, 80, 95), (x - 3, y, y + tail)]
            chords = {}
            events = _attacks(heads, stems, [], [], 5, True, [], [], top=top, targets={}, chords=chords)
            return [e[2] for e in events], chords

        self.assertEqual(read(100, 81.6, 14), ([0, 1], {(80, 95): 1, (81.6, 100): 2}))
        self.assertEqual(read(97.5, 84, 14), ([0, 1], {(80, 95): 1, (84, 97.5): 2}))
        self.assertEqual(read(97.5, 85.2, 9), ([0, 1], {(80, 95): 1, (85.2, 97.5): 2}))
        self.assertEqual(read(97.5, 85.2, 9, top=80), ([], {}))
        self.assertEqual(read(95, 81.6, 14), ([], {}))

    def test_diamond_and_small_whole_note_at_a_chant_entry(self):
        from bench.test_direction_reference import _line

        for char, size, x, y, font in [('O', 20, 74, 80, 'Maestro'), ('O', 20, 77, 85, 'Maestro'),
                                       ('w', 14, 65, 80, 'Anastasia')]:
            cue = dict(symbol(char, x, y, size), font=font)
            spans = self.spans + [symbol('#', x - 7, y, 20), cue]
            mark = dict(self.flat, mark='sharp', x=x - 7, y=y, target_x=x, target_y=y, clef_pitch='G4', clef_y=85)
            self.assertEqual(add_timing([mark], spans, self.paths), {'timed': 1})
            self.assertEqual((mark['voice'], mark['onset']), (1, 0))
            joined = self.paths + [_line(20, 70, 20, 145)]
            self.assertEqual(add_timing([mark], spans, joined), {'rhythm': 1})

    def test_signed_ison_between_two_possible_syllables(self):
        from bench.direction_reference import _ison_positions

        for signs, notes in [([], [(80, 80, 1)]), ([(67, 80)], [(68, 80, 1), (80, 80, 1)])]:
            targets = {}
            _ison_positions([(74, 80)], notes, signs, 5, targets)
            self.assertFalse(targets)

    def test_stemless_half_beside_a_quarter_at_the_same_pitch(self):
        for x in (74, 86):
            mark = dict(self.flat, x=67, y=80, target_x=x, target_y=80, clef_pitch='G4', clef_y=85)
            spans = self.spans + [symbol('˙', x, 80, 20)]
            self.assertEqual(add_timing([mark], spans, self.paths), {'timed': 1})
            self.assertEqual((mark['voice'], mark['onset']), (1, 0))

    def test_whole_note_starts_two_beats_before_a_moving_half(self):
        from bench.direction_reference import _attacks

        def read(lower, stem=True, length=2):
            y, b = (95, 85) if lower else (85, 95)
            heads = [(80, 80, 4), (80, 100, 4), (122, y, 4), (150, b, length), (180, 85, 4), (180, 95, 4)]
            stems = [(153, 68, 85) if lower else (147, 95, 112)] if stem else []
            signs = [(87, 80 if lower else 100, 0)]
            targets = {}
            events = _attacks(heads, stems, [], [], 5, True, [], signs, targets=targets, chords={})
            return [e[2] for e in events], targets

        self.assertEqual(read(False), ([0, 4, 6, 8], {(150, 95): 150}))
        self.assertEqual(read(True), ([0, 4, 6, 8], {(122, 95): 122}))
        self.assertEqual(read(True, stem=False), ([0], {}))
        self.assertEqual(read(False, length=1), ([0], {}))

    def test_stemless_half_above_or_before_a_signed_quarter(self):
        from bench.direction_reference import _chant_halves

        def read(x, y, signs):
            targets = {}
            heads = sorted([(80, 80, 1), (x, y, 2)])
            list(_chant_halves(heads, [(83, 63, 80)], 5, targets, signs))
            return targets

        self.assertEqual(read(72, 75, []), {(72, 75): 80})
        self.assertEqual(read(86, 75, []), {(86, 75): 80})
        self.assertEqual(read(61, 85, [(74, 80)]), {(61, 85): 80})
        self.assertFalse(read(61, 85, [(74, 85)]))
        self.assertFalse(read(61, 85, []))

    def test_whole_ison_at_a_half_note_or_above_a_quarter(self):
        from bench.direction_reference import _before_chant

        def read(heads):
            targets = {}
            list(_before_chant(heads, [], 5, targets))
            return targets

        self.assertEqual(read([(80, 80, 4), (96, 80, 2)]), {(80, 80): 96})
        self.assertEqual(read([(68, 75, 1), (80, 80, 4), (89, 80, 2)]), {(80, 80): 89})
        self.assertEqual(read([(80, 80, 1), (87, 77.5, 4), (115, 77.5, 1)]), {(87, 77.5): 80})
        self.assertFalse(read([(80, 80, 4), (99, 80, 2)]))

    def test_short_ledger_stem_in_the_moving_voice(self):
        from bench.direction_reference import _attacks, _events

        def moving(tip, top):
            heads = [(80, 80, 1), (80, 95, 2), (110, 72.5, 1), (140, 80, 4), (140, 90, 4)]
            stems = [(83, 65, 80), (77, 95, 110), (113, tip, 72)]
            return [e[2] for e in _attacks(heads, stems, [], [], 5, True, [], [], top=top, targets={}, chords={})]

        self.assertEqual(moving(63, 80), [0, 1, 2])
        self.assertEqual(moving(63, 70), [0])
        self.assertEqual(moving(66, 80), [0])

        # The head can sit three spaces above the staff. The stem ends just above the head.
        spans = [self.spans[0], symbol('œ', 80, 55, 20)]
        staff = (70, 20, 410, 5, [(83, 42, 54.5)], [])
        self.assertEqual([e[3] for e in _events(spans, staff, 0)], [0])
        self.assertFalse(list(_events(spans, staff, 0, band=(56, 105))))

    def test_remapped_petrucci_whole_notes_between_chords(self):
        from bench.test_direction_reference import _line

        def read(width, stem=False):
            spans = [*self.spans, symbol('œ', 80, 90, 20), symbol('œ', 140, 90, 20)]
            paths = self.paths + [_line(77, 90, 77, 106), _line(137, 90, 137, 106)]
            for y in (80, 90):
                box = (110 - width / 2, y - 8, 110 + width / 2, y)
                spans.append(dict(font='Petrucci', size=20, chars=[(36, 6, (box[0], y), box)]))
            if stem:
                paths.append(_line(113, 63, 113, 80))
            mark = dict(self.flat, clef_pitch='G4', clef_y=85)
            add_timing([mark], spans, paths)
            return mark.get('onset')

        self.assertEqual(read(8.12), 5)
        self.assertIsNone(read(8.12, True))
        self.assertIsNone(read(5.84))

    def test_parenthesized_alternative_above_the_primary_chant_note(self):
        from bench.direction_reference import _chant_cue

        self.assertTrue(_chant_cue(81, 58, 'q', [(80, 80, 2)], 5))
        self.assertFalse(_chant_cue(81, 58, 'q', [(80, 80, 1)], 5))
        self.assertFalse(_chant_cue(81, 78, 'q', [(80, 80, 2)], 5))
        self.assertTrue(_chant_cue(86, 60, ']', [(80, 80, 1)], 5))
        self.assertFalse(_chant_cue(86, 60, ']', [(65, 80, 1)], 5))

    def test_added_half_note_covers_the_melody(self):
        from bench.direction_reference import _chant_cue

        self.assertTrue(_chant_cue(81, 100, 'H', [(80, 80, 2)], 5))
        self.assertTrue(_chant_cue(86, 82.5, 'H', [(80, 80, 1), (101, 77.5, 1)], 5))
        self.assertFalse(_chant_cue(86, 82.5, 'H', [(80, 80, 1)], 5))

    def test_signed_quarter_over_two_breve_pitches(self):
        def breve(y):
            return dict(font='Petrucci', size=20, chars=[(87, 0, (73.63, y), (73.63, y - 8, 86.37, y))])

        mark = dict(self.flat, target_x=80, target_y=80, clef_pitch='G4', clef_y=85)
        spans = self.spans + [breve(87.5), breve(97.5)]
        self.assertEqual(add_timing([mark], spans, self.paths), {'timed': 1})
        self.assertEqual((mark['onset'], mark['voice']), (0, 1))

    def test_breve_beside_a_dotted_unison(self):
        from bench.test_direction_reference import _line

        x, y = 95.5, 80
        breve = dict(font='Petrucci', size=20, chars=[(87, 0, (x - 6.37, y), (x - 6.37, y - 8, x + 6.37, y))])
        spans = self.spans + [breve, symbol('.', 86, 80, 20), symbol('œ', 109.5, 80, 20)]
        paths = self.paths + [_line(112.5, 63, 112.5, 80)]
        mark = dict(self.flat, clef_pitch='G4', clef_y=85)
        self.assertEqual(add_timing([mark], spans, paths), {'timed': 1})
        self.assertEqual(mark['onset'], 2.5)
        self.assertEqual(add_timing([mark], [*self.spans, breve, spans[-1]], paths), {'rhythm': 1})

    def test_petrucci_sixteenth_with_two_flag_components(self):
        from bench.test_direction_reference import _line

        def check(y):
            def flag(letter, height):
                return dict(font='Petrucci', size=20, chars=[(ord(letter), 0, (83, height), (83, 55, 89.62, height))])

            spans = self.spans + [flag('j', 67.5), flag('˚', y)]
            paths = self.lines + [_line(83, 57.5, 83, 80), self.paths[-1]]
            mark = dict(self.flat, clef_pitch='G4', clef_y=85)
            add_timing([mark], spans, paths)
            return mark.get('onset')

        self.assertEqual(check(62.5), .25)
        self.assertIsNone(check(66))
        self.assertIsNone(check(70))

    def test_diamond_one_space_below_the_same_attack(self):
        for x, result in [(79.7, {'timed': 1}), (80.3, {'timed': 1}), (80.9, {'voice': 1})]:
            mark = dict(mark='natural', x=x - 7, y=85, target_x=x, target_y=85, clef_pitch='G4', clef_y=85)
            spans = self.spans + [symbol('n', x - 7, 85, 20), symbol('O', x, 85, 20)]
            self.assertEqual(add_timing([mark], spans, self.paths), result)
            if 'timed' in result:
                self.assertEqual((mark['voice'], mark['onset']), (1, 0))

    def test_emmentaler_subsets_with_repeated_clefs_and_filled_stems(self):
        def glyph(x, y, width):
            u = x - width / 2
            return dict(font='Emmentaler', size=20, chars=[(0xfffd, 0, (u, y), (u, y - 5, u + width, y))])

        spans = [glyph(30, 85, 12.82), glyph(30.001, 85, 12.82), glyph(80, 80, 6.92),
                 glyph(80, 90, 6.92), glyph(132, 90, 5.5), glyph(140, 80, 6.58), glyph(140, 90, 6.58)]
        paths = self.lines + [dict(type='f', items=[('re', (x, y, x + .25, y + 14), 1)], rect=(x, y, x + .25, y + 14))
                              for x, y in [(83, 65), (77, 91), (143, 65), (137, 91)]]
        mark = dict(mark='sharp', x=132, y=90, target_x=140, target_y=90, clef_pitch='G4', clef_y=85)
        self.assertEqual(add_timing([mark], spans, paths), {'timed': 1})
        self.assertEqual((mark['voice'], mark['onset']), (2, 2))

    def test_two_breves_form_a_chord_without_shorter_notes(self):
        from bench.test_direction_reference import _line

        def breve(y):
            return dict(font='Maestro', size=20, chars=[(0xf057, 0, (80, y), (80, y - 5, 91.88, y))])

        mark = dict(mark='sharp', x=76, y=80, target_x=85.94, target_y=80, clef_pitch='G4', clef_y=85)
        spans = [self.spans[0], symbol('#', 76, 80, 20), breve(80), breve(85)]
        paths = self.lines + [_line(20, 70, 20, 145)]
        self.assertEqual(add_timing([mark], spans, paths), {'timed': 1})
        self.assertEqual((mark['voice'], mark['onset']), (1, 0))
        self.assertEqual(add_timing([dict(mark)], spans, self.lines), {'rhythm': 1})

    def test_isolated_short_lines_do_not_form_a_staff(self):
        from bench.direction_reference import _staff_rows

        self.assertEqual(_staff_rows([(70, 20, 115), (73, 20, 115), (76, 20, 115)]), [])

    def test_short_final_staff_before_a_new_verse(self):
        from bench.test_direction_reference import _line

        short = [_line(20, y, 119.9, y) for y in range(30, 51, 5)]
        mark = dict(self.flat, clef_pitch='G4', clef_y=85)
        spans = [symbol('&', 28, 45, 20), *self.spans]
        self.assertEqual(add_timing([mark], spans, short + self.paths), {'timed': 1})
        self.assertEqual(mark['staff'], 1)

    def test_scanned_clef_above_two_digital_staves(self):
        from unittest.mock import Mock
        from bench.test_direction_reference import _line

        lines = [_line(20, y, 260, y) for start in (0, 35) for y in range(start, start + 21, 5)]
        mark = dict(self.flat, clef_pitch='G4', clef_y=85)
        spans = [symbol('&', 28, 50, 20), *self.spans]
        page = Mock()
        page.get_image_info.return_value = [dict(bbox=(18, -2, 265, 25))]
        with unittest.mock.patch('bench.direction_reference._image_staves', return_value=[]):
            self.assertEqual(add_timing([mark], spans, lines + self.paths, page), {'timed': 1})
            self.assertEqual(mark['staff'], 2)
            page.get_image_info.return_value = [dict(bbox=(18, -2, 55, 25))]
            self.assertEqual(add_timing([dict(mark)], spans, lines + self.paths, page), {'rhythm': 1})

    def test_encore_subset_uses_the_index_and_the_advance(self):
        from bench.direction_reference import _encore_symbols

        def glyph(index, width):
            return 0xfffd, index, (80, 90), (80, 80, 80 + width, 90)

        spans = [dict(font='Anastasia', size=20, chars=[glyph(31, 20), glyph(209, 6), glyph(169, 6),
                                                      glyph(161, 6), glyph(162, .36), glyph(205, 7)])]
        music, rows, stems, _, notes = _encore_symbols(spans)
        self.assertEqual([chr(c) for c, *_ in music[0]['chars']], ['=', '˙', 'œ', '\ufffd'])
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(stems), 2)
        self.assertEqual(len(notes), 2)

    def test_small_part_that_matches_every_note_of_the_melody(self):
        from bench.direction_reference import _cue_duet

        notes = [(80, 80, 2), (110, 75, 1)]
        cues = [(79, 90, 2), (109, 85, 1)]
        stems = [(83, 65, 79), (77, 91, 100), (113, 60, 74), (107, 86, 95)]
        dots = [(87, 80, 0), (84, 90, 0)]
        events = _cue_duet(notes, cues, stems, [], dots, 5)
        self.assertEqual([e[1] for e in events], [0, 3])
        self.assertEqual(events[0][2], [((80, 80), 1), ((79, 90), 2)])
        self.assertFalse(_cue_duet(notes, cues, stems, [], dots[:1], 5))
        self.assertFalse(_cue_duet(notes, cues, stems[1:], [], [], 5))
        self.assertFalse(_cue_duet(notes, [(79, 90, 1), cues[1]], stems, [], [], 5))

    def test_octaves_share_a_single_down_stem(self):
        from bench.direction_reference import _cue_duet

        notes = [(80, 90, 1), (110, 85, 1)]
        cues = [(79, 72.5, 1), (109, 67.5, 1)]
        stems = [(77.5, 73, 105), (107.5, 68, 102)]
        events = _cue_duet(notes, cues, stems, [], [], 5)
        self.assertEqual(events[0][2], [((79, 72.5), 1), ((80, 90), 1)])
        self.assertFalse(_cue_duet(notes, cues, stems[1:], [], [], 5))

    def test_small_upper_part_above_two_full_notes(self):
        from bench.direction_reference import _upper_cue

        heads = [(80, 75, 2), (80, 85, 2)]
        stems = [(82.8, 59, 74.4), (77.2, 85.6, 101)]
        for mode in ('shared', 'separate'):
            marks = {}
            x, y = (80.5, 67.5) if mode == 'shared' else (79.2, 62.5)
            strokes = stems if mode == 'shared' else stems + [(81.2, 51, 62)]
            self.assertTrue(_upper_cue((x, y, 2), heads, strokes, 5, marks))
            self.assertEqual(marks, {(x, y): 1, (80, 75): 1, (80, 85): 2})
        for cue in [(79.2, 62.5, 2), (80.5, 67.5, 1), (89, 67.5, 2)]:
            self.assertFalse(_upper_cue(cue, heads, stems, 5, {}))

    def test_inner_dot_uses_the_position_of_the_displaced_head(self):
        from bench.direction_reference import _attacks

        heads = [(80, 85, 2), (86, 82.5, 2), (120, 85, 1), (150, 80, 1), (150, 85, 1)]
        strokes = [(77, 85, 103), (89, 65, 82.5), (117, 85, 102), (153, 62, 80), (147, 85, 103)]
        for x, expected in ((92, [0, 2, 3]), (96, [0])):
            events = _attacks(heads, strokes, [], [], 5, True, [], [(x, 82.5, 0)], targets={}, chords={})
            self.assertEqual([e[2] for e in events], expected)

    def test_displaced_chord_with_room_for_an_accidental_or_dot(self):
        from bench.direction_reference import _attacks

        def check(x, y, dots=()):
            heads = [(80, 80, 1), (x, y, 1), (120, 80, 1), (120, 90, 1)]
            stems = [(83, 63, 80), (x - 3, y, y + 15), (123, 65, 80), (117, 90, 107)]
            targets, chords = {}, {}
            events = list(_attacks(heads, stems, [], [], 5, True, [], dots, targets=targets, chords=chords))
            return [e[2] for e in events], targets, chords

        beats, targets, voices = check(93, 82.5)
        self.assertEqual(beats, [0, 1])
        self.assertEqual(targets[93, 82.5], 80)
        self.assertEqual(voices, {(80, 80): 1, (93, 82.5): 2})
        self.assertFalse(check(96, 82.5)[2])
        self.assertFalse(check(90, 80)[2])
        self.assertEqual(check(90, 80, [(96, 80, 0)])[0], [0])

    def test_close_notes_need_both_contacts_on_a_divided_staff(self):
        from bench.direction_reference import _attacks

        def read(first, second, stems):
            targets, chords = {}, {}
            heads = [first, second, (120, 80, 1), (120, 90, 1)]
            strokes = stems + [(123, 62, 80), (117, 90, 108)]
            events = list(_attacks(heads, strokes, [], [], 5, True, [], [], targets=targets, chords=chords))
            return [e[2] for e in events], chords

        for a, b, stems in [
                ((80, 80, 1), (84.5, 82.5, 1), [(83, 62, 80), (81.5, 82.5, 100)]),
                ((80, 85, 2), (86, 82.5, 2), [(77, 85, 103), (89, 65, 82.5)])]:
            events, chords = read(a, b, stems)
            self.assertEqual(events, [0, a[2]])
            self.assertEqual(chords[a[:2]], 1 if a[1] < b[1] else 2)
            self.assertEqual(chords[b[:2]], 2 if a[1] < b[1] else 1)
            self.assertEqual(read(a, b, stems[:1]), ([], {}))
        self.assertEqual(read((80, 80, 4), (87.5, 80, 4), []), ([0, 4], {}))
        self.assertEqual(read((80, 80, 4), (87.5, 80, 4), [(83, 62, 80)]), ([], {}))

    def test_multiple_unisons_with_one_head(self):
        from bench.test_direction_reference import _line

        labels, _ = pitch_labels([self.flat], self.spans)
        paths = self.paths + [_line(77, 80, 77, 98)]
        self.assertEqual(add_timing(labels, self.spans, paths), {'rhythm': 1})
        paths.append(_line(137, 80, 137, 98))
        self.assertEqual(add_timing(labels, self.spans, paths), {'timed': 1})
        self.assertEqual((labels[0]['onset'], labels[0]['voice']), (1, 1))

    def test_short_stem_outside_the_staff(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('œ', 80, 95, 20)]
        labels, _ = pitch_labels([self.flat], spans)
        paths = self.paths + [_line(77, 95, 77, 104)]
        self.assertEqual(add_timing(labels, spans, paths), {'timed': 1})
        self.assertEqual((labels[0]['onset'], labels[0]['voice']), (1, 1))
        self.assertEqual(add_timing(labels, spans, self.paths), {'rhythm': 1})

    def test_two_notes_on_one_stem(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('œ', x, 75, 20) for x in (80, 140)]
        labels = [dict(self.flat, clef_pitch='G4', clef_y=85)]
        self.assertEqual(add_timing(labels, spans, self.paths), {'timed': 1})
        self.assertEqual((labels[0]['onset'], labels[0]['voice']), (1, 1))
        # Separate stems put the same flat in the lower voice.
        separate = self.lines + [_line(x + 3, 58, x + 3, 75) for x in (80, 140)]
        separate += [_line(x - 3, 80, x - 3, 97) for x in (80, 140)]
        self.assertEqual(add_timing(labels, spans, separate), {'timed': 1})
        self.assertEqual((labels[0]['onset'], labels[0]['voice']), (1, 2))

    def test_short_beamed_stems_under_two_chords(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('œ', x, 85, 20) for x in (80, 110)]
        spans.append(symbol('œ', 110, 80, 20))
        paths = self.paths + [_line(113, 62, 113, 80)] + [_line(x, 85, x, 94) for x in (77, 107)]
        labels, _ = pitch_labels([self.flat], spans)
        self.assertEqual(add_timing(labels, spans, paths), {'rhythm': 1})
        for box in [(83, 61, 113, 63.5), (77, 93, 107, 95.5)]:
            paths.append(dict(type='f', rect=box, items=[('re', box, 1)]))
        self.assertEqual(add_timing(labels, spans, paths), {'timed': 1})
        self.assertEqual(labels[0]['onset'], 1)

    def test_unison_with_two_signs(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('n', 127, 80, 20), symbol('œ', 140, 80, 20)]
        labels, _ = pitch_labels([dict(self.flat, mark='natural', x=127), self.flat], spans)
        self.assertEqual(add_timing(labels, spans, self.paths + [_line(137, 80, 137, 98)]), {'timed': 2})
        self.assertEqual([(m['mark'], m['voice']) for m in labels], [('natural', 2), ('flat', 1)])

    def test_grace_uses_the_next_beat_in_the_same_measure(self):
        from bench.test_direction_reference import _line

        small = [symbol('b', 120, 85, 12), symbol('œ', 125, 85, 12), symbol('j', 128.6, 77.5, 12)]
        spans = self.spans + small
        paths = self.paths + [_line(126.8, 74.5, 126.8, 84.6)]
        grace = dict(mark='flat', target_x=125, target_y=85, x=120, y=85, clef_pitch='G4', clef_y=85)
        main = dict(self.flat, clef_pitch='G4', clef_y=85)
        labels = [dict(grace), main]
        self.assertEqual(add_timing(labels, spans, paths), {'timed': 2})
        self.assertTrue(labels[0]['grace'])
        self.assertNotIn('grace', main)
        self.assertEqual([m['onset'] for m in labels], [1, 1])
        for uncertain in (self.paths, paths + [_line(130, 70, 130, 90)]):
            self.assertEqual(add_timing([dict(grace)], spans, uncertain), {'rhythm': 1})

    def test_ison_does_not_make_a_down_stem_a_second_voice(self):
        from bench.test_direction_reference import _line

        spans = self.spans + [symbol('w', 80, 90, 20)]
        paths = self.paths[:-1] + [_line(137, 80, 137, 97)]
        labels, _ = pitch_labels([self.flat], spans)
        self.assertEqual(add_timing(labels, spans, paths), {'timed': 1})
        self.assertEqual((labels[0]['voice'], labels[0]['onset']), (1, 1))

    def test_lower_whole_on_a_chant_staff_and_a_joined_staff(self):
        from bench.test_direction_reference import _line

        spans = self.spans[:2] + [symbol('œ', 140, 80, 20), symbol('b', 132, 90, 20), symbol('w', 140, 90, 20)]
        for join, voice in [([], 1), ([_line(20, 70, 20, 155)], 2)]:
            labels, _ = pitch_labels([dict(self.flat, y=90, target_y=90)], spans)
            self.assertEqual(add_timing(labels, spans, self.paths + join), {'timed': 1})
            self.assertEqual(labels[0]['voice'], voice)

    def test_uncertain_rhythm_preserves_the_pitch(self):
        labels, _ = pitch_labels([self.flat], self.spans)
        self.assertEqual(add_timing(labels, self.spans, self.lines), {'rhythm': 1})
        self.assertNotIn('onset', labels[0])
        self.assertEqual(labels[0]['alter'], -1)

    def test_count_a_staff_in_an_image_above_the_digital_music(self):
        import pymupdf

        with pymupdf.open() as doc:
            page = doc.new_page(width=420, height=300)
            rows = [bytes([0 if y in range(30, 111, 20) else 255]) * 500 + bytes([255]) * 700
                    for y in range(160)]
            pix = pymupdf.Pixmap(pymupdf.csGRAY, 1200, 160, b''.join(rows), False)
            page.insert_image(pymupdf.Rect(20, 10, 320, 50), pixmap=pix)
            labels, _ = pitch_labels([self.flat], self.spans)
            add_timing(labels, self.spans, self.paths, page)
            self.assertEqual(labels[0]['staff'], 1)

            from bench.direction_reference import _image_staves, assignments

            self.assertEqual(_image_staves(page, [(12, 20, 320, 5)]), [])
            marks = [dict(mark='accent', x=140, y=60), dict(mark='p', x=140, y=99)]
            for notes in (True, False):
                direction, = assignments(marks, self.spans, self.paths, notes=notes, page=page)
                self.assertEqual(direction['staff'], 1)


class AccidentalReferenceTest(unittest.TestCase):
    def test_sonata_treble_clef_is_on_the_bottom_line(self):
        head = (130, 93, 24, 'Sonata')
        clefs = [(40, 96, 24, 'G4', 'Sonata')]
        staff = [(20, 200, [72, 78, 84, 90, 96])]
        self.assertEqual(_pitch(head, clefs, staff)[:2], ('F', 4))
        self.assertIsNone(_pitch(head, clefs))

    def test_repeat_print_of_clef_and_enlarged_head(self):
        clefs = [(40, 90, 20, 'Maestro'), (40.001, 90.001, 20, 'Maestro')]
        clefs = [(x, y, size, 'G4', face) for x, y, size, face in clefs]
        head = (100, 85, 23, 'Maestro')
        self.assertIsNone(_pitch(head, clefs))
        staff = [(20, 200, [75, 80, 85, 90, 95])]
        self.assertEqual(_pitch(head, clefs, staff)[:2], ('B', 4))

    def test_displaced_sign_requires_a_unique_head(self):
        spans = [symbol('&', 30, 90), symbol('n', 81, 88.4), symbol('œ', 90, 90)]
        mark = dict(mark='natural', x=81, y=88.4, target_x=90, target_y=90)
        labels, _ = pitch_labels([mark], spans)
        self.assertEqual(len(labels), 1)
        labels, skipped = pitch_labels([mark], [*spans, symbol('œ', 90, 87)])
        self.assertFalse(labels)
        self.assertEqual(skipped, {'uncertain_alignment': 1})

    def test_printed_tenor_label(self):
        cue = dict(font='Times', size=10, chars=[(ord(c), 0, (12, 90), (12, 80, 16, 90)) for c in 'T.'])
        clef = symbol('&', 30, 90)
        self.assertEqual(_anchors([cue, clef])[1][0][3], 'G3')
        self.assertEqual(_anchors([cue, symbol('&', 30, 170)])[1][0][3], 'G4')

    def test_repeat_the_tenor_only_with_the_same_staff_positions(self):
        cue = dict(font='Times', size=10, chars=[(ord('T'), 0, (12, 90), (12, 80, 16, 90))])
        spans = [cue]
        for x, y, gap in [(40, 90, 64), (30, 310, 64), (30, 530, 48)]:
            spans.extend([symbol('&', x, y - gap), symbol('&', x, y), symbol('?', x, y + 60)])
        self.assertEqual([c[3] for c in _anchors(spans)[1][1::3]], ['G3', 'G3', 'G4'])
        opening = []
        _anchors(spans[:4], tenor_patterns=opening)
        continuation = _anchors(spans[4:], tenor_patterns=opening)[1]
        self.assertEqual([c[3] for c in continuation[1::3]], ['G3', 'G4'])

    def test_noteworthy_composer_clefs_and_octave_mark(self):
        staff = [(20, 200, [72, 78, 84, 90, 96])]
        clefs = [dict(symbol(c, 40, y, 30), font='NWC2STDA') for c, y in [('a', 96), ('M', 111)]]
        self.assertEqual(_anchors(clefs)[1][0][3], 'G3')
        self.assertEqual(_pitch((100, 90, 30, 'NWC2STDA'), _anchors(clefs)[1], staff)[:2], ('G', 3))
        bass = [(40, 96, 30, 'F3', 'NWC2STDA')]
        self.assertEqual(_pitch((100, 81, 30, 'NWC2STDA'), bass, staff)[:2], ('E', 3))

    def test_small_head_uses_the_full_staff_size(self):
        spans = [symbol('&', 30, 90), symbol('b', 84, 81, 15), symbol('œ', 90, 81, 15)]
        mark = dict(mark='flat', x=84, y=81, target_x=90, target_y=81)
        labels, skipped = pitch_labels([mark], spans)
        self.assertFalse(skipped)
        note, = labels
        self.assertEqual((note['step'], note['octave'], note['small_head']), ('C', 5, True))

    def test_anastasia_clef_uses_bottom_line(self):
        spans = [dict(s, font='Anastasia') for s in (symbol('&', 30, 102), symbol('b', 81, 90),
                                                     symbol('œ', 90, 90))]
        labels, skipped = pitch_labels([dict(mark='flat', x=81, y=90, target_x=90, target_y=90)], spans)
        self.assertFalse(skipped)
        note, = labels
        self.assertEqual((note['step'], note['octave'], note['clef_y']), ('B', 4, 96))

    def test_petrucci_staff_height_can_exceed_the_font_size(self):
        paths = [dict(items=[('l', (20, y), (200, y))]) for y in (72, 78, 84, 90, 96)]
        staves = list(_staff_lines(paths))
        head, clefs = (100, 75, 20, 'Petrucci'), [(40, 90, 20, 'G4', 'Petrucci')]
        self.assertEqual(_pitch(head, clefs, staves)[:2], ('E', 5))
        self.assertIsNone(_pitch(head, clefs, list(_staff_lines(paths[:-1]))))
        self.assertIsNone(_pitch(head, clefs, staves + staves))

    def test_mixed_fonts_and_both_edges_of_each_printed_line(self):
        lines = [dict(items=[('l', (20, y + dy), (200, y + dy))])
                 for y in (72, 78, 84, 90, 96) for dy in (-0.12, 0.12)]
        staves = list(_staff_lines(lines))
        self.assertEqual(staves, [(20, 200, [72, 78, 84, 90, 96])])
        head, clefs = (100, 78, 24, 'Petrucci'), [(40, 90, 23, 'G4', 'Maestro')]
        self.assertEqual(_pitch(head, clefs, staves)[:2], ('D', 5))
        self.assertIsNone(_pitch(head, clefs))

    def test_ledger_and_vivo_bottom_line(self):
        staff = [(20, 200, [72, 78, 84, 90, 96])]
        clefs = [(40, 96, 24, 'F3', 'Vivo')]
        self.assertEqual(_pitch((100, 54, 24, 'Vivo'), clefs, staff)[:2], ('G', 4))
        self.assertIsNone(_pitch((100, 51, 24, 'Vivo'), clefs, staff))

    def test_rounded_internal_line(self):
        staff = [(20, 200, [72, 78, 84, 89.7, 96])]
        clefs = [(40, 89.7, 24, 'G4', 'Maestro')]
        self.assertEqual(_pitch((100, 80.5, 24, 'Maestro'), clefs, staff)[:2], ('C', 5))
        self.assertIsNone(_pitch((100, 79.5, 24, 'Maestro'), clefs, staff))

    def test_clef_line_and_diatonic_steps(self):
        for clef, y, pitch in [('&', 90, 'G4'), ('&', 81, 'C5'), ('&', 108, 'A3'),
                               ('?', 90, 'F3'), ('?', 105, 'A2'), ('V', 90, 'G3')]:
            with self.subTest(clef=clef, y=y):
                spans = [symbol(clef, 30, 90), symbol('#', 81, y), symbol('œ', 90, y)]
                # An input event or a decoded pitch must not determine the label.
                mark = dict(mark='sharp', x=81, y=y, target_x=90, target_y=y, step='E', octave=8, alter=-1)
                labels, skipped = pitch_labels([mark], spans)
                self.assertFalse(skipped)
                note, = labels
                self.assertEqual((note['step'], note['octave'], note['alter']), (pitch[0], int(pitch[1]), 1))

    def test_natural_and_flat_on_different_heads(self):
        spans = [symbol('&', 30, 90), symbol('b', 81, 84), symbol('n', 81, 90),
                 symbol('œ', 90, 84), symbol('œ', 90, 90)]
        marks = [dict(mark=name, x=81, y=y, target_x=90, target_y=y) for name, y in [('flat', 84), ('natural', 90)]]
        labels, _ = pitch_labels(marks, spans)
        self.assertEqual([(m['step'], m['octave'], m['alter']) for m in labels], [('B', 4, -1), ('G', 4, 0)])

    def test_reject_hidden_misaligned_and_ambiguous_signs(self):
        clef, sign, head = symbol('&', 30, 90), symbol('#', 81, 90), symbol('œ', 90, 90)
        mark = dict(mark='sharp', x=81, y=90, target_x=90, target_y=90)
        for symbols in [[clef, head], [clef, sign, dict(head, opacity=0)], [clef, dict(sign, type=3), head],
                        [clef, symbol('?', 30, 99), sign, head], [symbol('&', 105, 90), sign, head]]:
            labels, skipped = pitch_labels([mark], symbols)
            self.assertEqual(labels, [])
            self.assertEqual(sum(skipped.values()), 1)
        labels, skipped = pitch_labels([dict(mark, target_y=93)], [clef, sign, symbol('œ', 90, 93)])
        self.assertEqual(skipped, {'uncertain_alignment': 1})

    def test_arrow_needs_the_printed_direction_and_a_unique_pitch(self):
        for char, name, alter in [('j', 'flat-up', -1), ('L', 'sharp-down', 1)]:
            sign = dict(symbol(char, 81, 88), font='EngraverFontExtras')
            spans = [symbol('&', 30, 90), sign, symbol('œ', 90, 90)]
            mark = dict(mark=name, x=81, y=88, target_x=90, target_y=90)
            labels, skipped = pitch_labels([mark], spans)
            self.assertFalse(skipped)
            note, = labels
            self.assertEqual((note['step'], note['octave'], note['mark'], note['alter']), ('G', 4, name, alter))
            self.assertFalse(pitch_labels([dict(mark, mark='flat')], spans)[0])
            self.assertFalse(pitch_labels([mark], [*spans, symbol('œ', 90, 87)])[0])

    def test_ison_letter_and_sign_can_use_different_fonts(self):
        clef = symbol('&', 30, 90)
        letter = dict(symbol('B', 87, 63.3, 10), font='Times')
        sign = symbol('b', 93, 61, 12)
        mark = dict(mark='flat', ison=True, x=90, y=60, size=10, step='C', octave=2)
        labels, skipped = pitch_labels([mark], [clef, letter, sign])
        self.assertFalse(skipped)
        cue, = labels
        self.assertEqual((cue['step'], cue['octave'], cue['alter']), ('B', 4, -1))
        text_sign = dict(symbol('♭', 93, 63.3, 8), font='Times')
        self.assertEqual(pitch_labels([mark], [clef, letter, text_sign])[0], labels)
        for spans in ([clef, letter], [letter, sign], [clef, letter, dict(sign, opacity=0)],
                      [clef, letter, sign, symbol('?', 30, 105)], [clef, letter, symbol('#', 93, 61)]):
            self.assertEqual(pitch_labels([mark], spans), ([], {'uncertain_ison': 1}))

    def test_editorial_sign_does_not_set_the_alteration(self):
        spans = [symbol('&', 30, 90), symbol('b', 48, 84), symbol('N', 90, 62), symbol('œ', 90, 84)]
        key = [dict(mark='flat', x=48, y=84)]
        sign = dict(mark='natural', x=90, y=62, target_x=90, target_y=84, editorial=True)
        labels, skipped = pitch_labels([sign], spans, key_accidentals=key)
        self.assertFalse(skipped)
        note, = labels
        self.assertEqual((note['step'], note['octave'], note['alter']), ('B', 4, -1))
        self.assertEqual((note['placement'], note['parentheses']), ('above', True))
        self.assertEqual(pitch_labels([sign], spans)[1], {'uncertain_base_pitch': 1})
        self.assertEqual(pitch_labels([sign], spans[0:1] + spans[2:], key_accidentals=key)[0], [])

    def test_local_natural_and_editorial_sharp_share_a_head(self):
        spans = [symbol('&', 30, 90), symbol('#', 48, 72), symbol('n', 82, 93),
                 symbol('œ', 90, 93), symbol('[', 90, 115)]
        key = [dict(mark='sharp', x=48, y=72)]
        local = dict(mark='natural', x=82, y=93, target_x=90, target_y=93)
        sign = dict(mark='sharp', x=90, y=115, target_x=90, target_y=93, editorial=True)
        labels, skipped = pitch_labels([sign, local], spans, key_accidentals=key)
        self.assertFalse(skipped)
        self.assertEqual([n['alter'] for n in labels], [0, 0])
        self.assertEqual((labels[0]['placement'], labels[0]['parentheses']), ('below', True))
        self.assertEqual(pitch_labels([sign], spans[:2] + spans[3:], key_accidentals=key)[0][0]['alter'], 1)

    def test_bar_line_resets_a_local_sign_before_an_editorial_sign(self):
        class Page:
            number = 0

            def get_cdrawings(self):
                return [dict(items=[('l', (70, 72), (70, 96))])]

        spans = [symbol('&', 30, 90), symbol('b', 48, 84), symbol('œ', 56, 84),
                 symbol('œ', 90, 84), symbol('[', 90, 60)]
        marks = [dict(mark='flat', x=48, y=84, target_x=56, target_y=84),
                 dict(mark='sharp', x=90, y=60, target_x=90, target_y=84, editorial=True)]
        labels, skipped = pitch_labels(marks, spans, key_accidentals=[])
        self.assertEqual([m['alter'] for m in labels], [-1, -1])
        labels, skipped = pitch_labels(marks, spans, Page(), key_accidentals=[])
        self.assertEqual([m['alter'] for m in labels], [-1, 0])

    def test_editorial_signs_do_not_change_pitch(self):
        signs = [dict(mark='sharp', editorial=True), dict(mark='flat', ison=True)]
        labels, skipped = pitch_labels(signs, [])
        self.assertFalse(labels or skipped)


if __name__ == '__main__':
    unittest.main()
