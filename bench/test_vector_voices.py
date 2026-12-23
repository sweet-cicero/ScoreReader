"""Check separate stems, close chords and the voices of tied notes."""
import unittest

from scorereader.vector_voices import add_stem, align


def _note(x, voice, place, length=1, **head):
    return dict(x=x, voice=voice, place=place, length=length, head=head)


class VectorVoices(unittest.TestCase):
    def test_dotted_upper_quarter_delays_the_touching_eighth(self):
        def read(length, shift=6):
            upper = dict(_note(100, 1, 3, .5), stem_x=103)
            lower = dict(_note(100 + shift, 2, -1), stem_x=100 + shift - 3)
            bar = [[_note(80, 1, 4, length), _note(80, 2, -1)], [upper, lower],
                   [_note(130, 1, 2), _note(130, 2, -1)]]
            align([bar], 5)
            return [[n['voice'] for n in col] for col in bar]

        self.assertEqual(read(1.5), [[1, 2], [2], [1], [1, 2]])
        self.assertEqual(len(read(1)), 3)
        self.assertEqual(len(read(1.5, 4)), 3)

    def test_close_sixteenths(self):
        head = dict(stems=[], tails={}, x0=100, x1=112, gap=10)
        add_stem(head, 'up', 98, 30, 2)
        add_stem(head, 'up', 111, 28, 2)
        self.assertEqual([s['x'] for s in head['stems']], [111])

    def test_separate_flags(self):
        head = dict(stems=[], tails={}, x0=100, x1=112, gap=10)
        add_stem(head, 'up', 98, 30, 2)
        add_stem(head, 'up', 111, 28, 1)
        self.assertEqual([s['x'] for s in head['stems']], [98])

    def test_lower_whole_between_an_upper_hold_and_the_next_chord(self):
        def read(long, short, half, stem=133, pitch=-2):
            whole = _note(100, 1, pitch, 4, whole=True)
            bar = [[_note(80, 1, 4, long), _note(80, 2, 1, short)], [whole],
                   [dict(_note(130, 1, 3, half), stem_x=stem)], [_note(160, 1, 4), _note(160, 2, 0)]]
            align([bar], 6)
            return whole['voice']

        self.assertEqual(read(6, 4, 2), 2)
        self.assertEqual(read(3, 1, 2), 2)
        self.assertEqual(read(3, 2, 2), 1)
        self.assertEqual(read(3, 1, 1), 1)
        self.assertEqual(read(3, 1, 2, stem=127), 1)
        self.assertEqual(read(3, 1, 2, pitch=4), 1)

    def test_adjacent_whole_notes(self):
        for x, lyric, count in [(118, '', 1), (121, '', 2), (118, 'Lord', 2)]:
            with self.subTest(x=x, lyric=lyric):
                upper = _note(100, 1, 3, 4, whole=True)
                lower = _note(x, 1, 3, 4, whole=True, lyric=lyric)
                bar = [[upper], [lower]]
                align([bar], 10)
                self.assertEqual(len(bar), count)
                self.assertEqual(lower['voice'], 2 if count == 1 else 1)

    def test_lower_note_belongs_to_the_next_chord(self):
        for tie in (True, False):
            low = _note(117, 2, -3, tie_stop=tie)
            first = [_note(100, 1, 2), low]
            second = [_note(117, 1, 1), _note(117, 1, 3)]
            align([[first, second]], 10)
            self.assertIn(low, second if tie else first)

    def test_shared_stem_keeps_both_voices(self):
        first = [[_note(50, 2, -2, 4, tie_start=True)], [_note(90, 1, 2, tie_start=True)]]
        chord = [_note(140, 2, pitch, 3, tie_stop=True) for pitch in (-2, 2)]
        align([first, [chord]], 10)
        self.assertEqual([e['voice'] for e in chord], [2, 1])

    def test_opening_melody_before_a_division(self):
        from scorereader.vector_voices import opening_melody

        def read(place=2, distance=30, pause=False, tie=False, count=4):
            solo = [dict(_note(50 + distance * i, 2, place), stem_x=45 + distance * i) for i in range(count)]
            solo[0]['rest'] = pause
            solo[-1]['head']['tie_start'] = tie
            chord = [_note(180, 1, 3), _note(180, 2, 1)]
            opening_melody([[[e] for e in solo] + [chord]], 10)
            return [e['voice'] for e in solo + chord]

        self.assertEqual(read(), [1, 1, 1, 1, 1, 2])
        for options in (dict(place=-1), dict(distance=12), dict(pause=True), dict(tie=True), dict(count=3)):
            self.assertEqual(read(**options)[0], 2)

    def test_tied_melody_before_the_first_voice_division(self):
        solo = [_note(50, 2, 1), _note(90, 2, 2, tie_start=True)]
        end = _note(140, 2, 2, 3, tie_stop=True)
        upper = _note(180, 1, 3)
        lower = dict(upper, voice=2)
        align([[[e] for e in solo], [[end], [upper, lower]]], 10)
        self.assertEqual([e['voice'] for e in solo + [end, upper, lower]], [1, 1, 1, 1, 2])
