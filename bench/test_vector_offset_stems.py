"""Check offset stems in the first chord of a measure."""
import unittest
from fractions import Fraction

from scorereader import vector_voices


def note(x, length, voice, place=0):
    return dict(x=x, head={}, stem_x=x + (3 if voice == 1 else -3), length=length, voice=voice, place=place)


class OffsetStemTest(unittest.TestCase):
    def test_two_quarters_cross_the_lower_half_at_the_first_attack(self):
        def read(length, stem=63):
            start = [dict(note(60, 1, 2), stem_x=63), dict(note(66, 2, 1, 1), stem_x=stem)]
            bar = [start, [note(88, length, 1, 7)], [note(110, 1, 1, 5), note(110, 1, 2, 1)]]
            vector_voices.align([bar], 5)
            return [n['voice'] for n in start]

        self.assertEqual(read(1), [1, 2])
        self.assertEqual(read(2), [2, 1])
        self.assertEqual(read(1, 62), [2, 1])

    def test_accidental_shifts_the_lower_whole_note_at_the_end(self):
        def read(dx, sign):
            high = dict(note(90, 4, 1, 2), stem_x=None, head={'whole': True})
            low = dict(note(90 + dx, 4, 1), stem_x=None, head={'whole': True, 'sign': sign})
            bar = [[note(60, 1, 1, 2), note(60, 1, 2)], [high], [low]]
            vector_voices.align([bar], 6)
            return len(bar), low['voice']

        self.assertEqual(read(7, 1), (2, 2))
        self.assertEqual(read(7, None), (3, 1))
        self.assertEqual(read(13, 1), (3, 1))

    def test_offset_whole_fills_the_upper_half_and_two_quarters(self):
        def read(length):
            low = dict(note(67, 4, 1), stem_x=None, head={'whole': True})
            bar = [[note(60, 2, 1, 6)], [low], [note(89, 1, 1, 7)], [note(115, length, 1, 6)]]
            vector_voices.align([bar], 6)
            return len(bar), low['voice']

        self.assertEqual(read(1), (3, 2))
        self.assertEqual(read(2), (4, 1))

    def test_lower_second_precedes_an_aligned_upper_head_in_the_same_chord(self):
        def read(upper_x, stem):
            first = [dict(note(60, 1, 2, -3), stem_x=63), dict(note(66, 1, 2, -2), stem_x=stem)]
            bar = [first, [note(upper_x, 1, 1)], [note(100, 2, 1), note(100, 2, 2, -4)]]
            vector_voices.align([bar], 6)
            return [len(group) for group in bar]

        self.assertEqual(read(66, 63), [3, 2])
        self.assertEqual(read(75, 63), [2, 1, 2])
        self.assertEqual(read(66, 64), [2, 1, 2])

    def test_inner_part_starts_with_two_outer_voices(self):
        def read(duration, held, upper, stem=89):
            inner = dict(note(86, held, 1, 1), stem_x=stem)
            last = [note(110, duration, 2, -1)]
            if upper == duration:
                last.append(note(110, duration, 1, 3))
            bar = [[note(80, upper, 1, 4), note(80, duration, 2)], [inner], last]
            vector_voices.align([bar], 5)
            return len(bar), inner['voice']

        self.assertEqual(read(1, 2, 1), (2, 3))
        self.assertEqual(read(Fraction(1, 2), 1, Fraction(1, 2)), (2, 3))
        self.assertEqual(read(1, 2, 2), (2, 1))
        self.assertEqual(read(1, 2, 1, 83), (3, 1))
        self.assertEqual(read(1, 1, 1), (3, 1))

    def test_inner_half_starts_after_a_lower_quarter_chord(self):
        def read(direction):
            held = note(105, 2, 1, -1)
            held['head']['stems'] = [dict(direction=direction)]
            bar = [[note(80, 2, 1, 1), note(86, 1, 2), note(86, 1, 2, -4)],
                   [held, note(105, 1, 2, -3)], [note(120, 2, 1), note(120, 1, 2, -5)]]
            vector_voices.align([bar], 5)
            return held['voice']

        self.assertEqual(read('down'), 3)
        self.assertEqual(read('up'), 1)

    def test_inner_eighth_with_a_dot_starts_with_the_surrounding_chord(self):
        def read(distance, place):
            value = Fraction(3, 4)
            bar = [[note(80, value, 1, 0), note(80, value, 1, 5)], [note(80 + distance, value, 2, place)],
                   [note(112, Fraction(1, 4), 1, 4), note(112, Fraction(1, 4), 2)]]
            vector_voices.align([bar], 5)
            return [len(col) for col in bar]

        self.assertEqual(read(10, 3), [3, 2])
        self.assertEqual(read(10, 6), [2, 1, 2])
        self.assertEqual(read(13, 3), [2, 1, 2])

    def test_two_lower_whole_notes_keep_the_octave_of_both_neighboring_chords(self):
        def side(x):
            return [note(x, 2, 1, 11), note(x, 2, 2, 7), note(x, 2, 2, 0)]

        def read(pitch):
            whole = [dict(note(90, 4, v, p), head={'whole': True}, stem_x=None)
                     for v, p in ((2, 0), (1, 7), (1, 11))]
            bar = [side(60), whole, side(135)]
            bar[2][1]['place'] = pitch
            vector_voices.align([bar], 5)
            return [n['voice'] for n in whole]

        self.assertEqual(read(7), [2, 2, 1])
        self.assertEqual(read(8), [2, 1, 1])

    def test_a_stemless_inner_note_repeats_on_the_right_of_an_upper_stem(self):
        def read(place):
            middle = dict(note(80, 1, 1, 2), stem_x=None)
            repeated = dict(note(112, 1, 2, place), stem_x=None)
            bar = [[note(80, 1, 2), middle], [note(80, 1, 1, 4)],
                   [note(106, 1, 2), note(106, 1, 1, 3), repeated]]
            vector_voices.align([bar], 5)
            return len(bar), repeated['voice']

        self.assertEqual(read(2), (2, 1))
        self.assertEqual(read(1), (3, 2))

    def test_an_upper_cue_line_uses_the_third_voice(self):
        def read(length):
            large = [dict(note(80, 2, v, p), head={'small': 20}) for v, p in ((1, 4), (2, 0))]
            first = dict(note(85, 1, 1, 3), head={'small': 13})
            second = dict(note(110, length, 1, 2), head={'small': 13})
            bar = [large, [first], [second]]
            vector_voices.align([bar], 5)
            return len(bar), first['voice'], second['voice']

        self.assertEqual(read(1), (2, 3, 3))
        self.assertEqual(read(2), (3, 1, 1))

    def test_a_cue_line_can_finish_over_four_lower_eighths(self):
        def full(x, length, voice):
            return dict(note(x, length, voice), head={'small': 20})

        bar = [[full(80, 4, 1), full(80, .5, 2)], [dict(note(86, 1, 1), head={'small': 13})]]
        for j in range(1, 8):
            x = 80 + 15 * j
            column = [full(x, .5, 2)]
            if j in (2, 4):
                column.append(dict(note(x, j // 2, 1), head={'small': 13}))
            bar.append(column)
        vector_voices.align([bar], 5)
        self.assertEqual([i for i, col in enumerate(bar) for n in col if n['voice'] == 3], [0, 2, 4])

    def test_offset_quarter_between_shared_attacks(self):
        def read(lyric, place):
            low = dict(note(77, 1, 2, place), head={'lyric': lyric})
            bar = [[note(40, .5, 1, 3), note(40, .5, 2)], [note(60, 1, 1, 1)], [low],
                   [note(86, 1, 1, 3), note(86, 1, 2)]]
            vector_voices.align([bar], 5)
            return len(bar)

        self.assertEqual(read('', 0), 3)
        self.assertEqual(read('new', 0), 4)
        self.assertEqual(read('', -1), 4)

    def test_offset_repeat_spans_the_two_upper_eighths(self):
        def read(pitch):
            low = note(79, 1, 2)
            bar = [[note(40, 1, 1, pitch), note(40, 1, 2)], [note(60, .5, 1, 1)],
                   [note(75, .5, 1, 2), low], [note(92, 3, 1, 2), note(92, 3, 2)]]
            vector_voices.align([bar], 5)
            return low in bar[1]

        self.assertTrue(read(0))
        self.assertFalse(read(1))

    def test_parallel_triplet_needs_three_pairs_and_a_shared_exit(self):
        def read(dx, end):
            bar = [[note(40, 1, 1, 2), note(40, 1, 2)]]
            for x in (60, 75, 90):
                bar.append([dict(note(x, Fraction(1, 3), 1, 2), head={'triplet': ['up']}),
                            note(x + (dx if x == 75 else 0), Fraction(1, 2), 2)])
            if end:
                bar.append([note(105, 1, 1, 2), note(105, 1, 2)])
            vector_voices.align([bar], 5)
            return sum(n['length'] for col in bar[1:4] for n in col if n['voice'] == 2)

        self.assertEqual(read(0, True), 1)
        self.assertEqual(read(0, False), Fraction(3, 2))
        self.assertEqual(read(1, True), Fraction(3, 2))

    def test_displaced_unison_with_two_independent_rhythms(self):
        def read(last, shift=11):
            bar = [[note(60, 1, 1)], [note(60 + shift, Fraction(3, 2), 2)],
                   [note(91, 2, 1)], [note(104, Fraction(1, 2), 2)],
                   [note(118, Fraction(3, 2), 2)], [note(145, 1, 1)], [note(162, last, 2)]]
            vector_voices.align([bar], 6)
            return [len(c) for c in bar]

        self.assertEqual(read(Fraction(1, 2)), [2, 1, 1, 1, 1, 1])
        self.assertEqual(read(1), [1] * 7)
        self.assertEqual(read(Fraction(1, 2), 20), [1] * 7)

    def test_dotted_unison_after_a_chord(self):
        def read(place=0, last=1, dx=8):
            bar = [[note(35, 1, 1), note(35, 1, 2)], [note(60, 1, 2)], [note(60 + dx, 3, 1, place)],
                   [note(85, 1, 2)], [note(108, last, 2)], [note(130, 1, 1), note(130, 1, 2)]]
            vector_voices.align([bar], 6)
            return [len(col) for col in bar]

        self.assertEqual(read(), [2, 2, 1, 1, 2])
        self.assertEqual(read(place=1), [2, 1, 1, 1, 1, 2])
        self.assertEqual(read(last=2), [2, 1, 1, 1, 1, 2])
        self.assertEqual(read(dx=12), [2, 1, 1, 1, 1, 2])

    def test_dotted_unison_with_an_outward_stem_on_the_lyric(self):
        low = note(60, 1, 2)
        low['voice'] = 1
        low['head']['lyric'] = 'Lord'
        bar = [[low], [note(68, 3, 1)], [note(90, 1, 2)], [note(110, 1, 2)], [note(130, 1, 2)]]
        vector_voices.align([bar], 6)
        self.assertEqual([n['voice'] for n in bar[0]], [2, 1])
        self.assertEqual([len(col) for col in bar], [2, 1, 1, 1])

    def test_dotted_quarter_over_a_moving_lower_voice(self):
        bar = [[note(60, 1, 2)], [note(68, Fraction(3, 2), 1)], [note(90, 1, 2)],
               [note(102, Fraction(1, 2), 1)], [note(130, 1, 1), note(130, 1, 2)]]
        vector_voices.align([bar], 6)
        self.assertEqual([len(col) for col in bar], [2, 1, 1, 2])

    def test_lower_accidental_displaces_a_quarter_between_chords(self):
        def read(sign):
            bar = [[note(50, 1, 1), note(50, 1, 2)], [note(80, 1, 1)],
                   [note(95, 1, 2)], [note(120, 1, 1), note(120, 1, 2)]]
            bar[2][0]['head']['sign'] = sign
            vector_voices.align([bar], 6)
            return [len(c) for c in bar]

        self.assertEqual(read(0), [2, 2, 2])
        self.assertEqual(read(None), [2, 1, 1, 2])

    def test_sustained_upper_voice(self):
        bar = [[note(60, 1, 2)], [note(69, 3, 1, 1)],
               [note(85, Fraction(1, 2), 2)], [note(95, Fraction(1, 2), 2)], [note(105, 1, 2)],
               [note(130, 1, 1), note(130, 1, 2)]]
        vector_voices.align([bar], 6)
        self.assertEqual(len(bar), 5)
        self.assertEqual([(e['voice'], e['length']) for e in bar[0]], [(2, 1), (1, 3)])

    def test_sustained_lower_voice(self):
        bar = [[note(60, 1, 2)], [note(70, Fraction(1, 2), 1)], [note(90, Fraction(1, 2), 1)],
               [note(110, 1, 1), note(110, 1, 2)]]
        vector_voices.align([bar], 6)
        self.assertEqual(len(bar), 3)
        self.assertEqual([e['voice'] for e in bar[0]], [2, 1])

    def test_unconfirmed_entries(self):
        for upper in [note(70, 2, 1), note(76, 1, 1), note(70, 1, 2), note(70, 1, 1, 3),
                      dict(note(70, 1, 1), stem_x=None)]:
            bar = [[note(60, 2, 2)], [upper], [note(90, 1, 1)], [note(110, 1, 1), note(110, 1, 2)]]
            vector_voices.align([bar], 6)
            self.assertEqual(len(bar), 4)


if __name__ == '__main__':
    unittest.main()
