"""Check offset stems in the first chord of a measure."""
import unittest
from fractions import Fraction

from scorereader import vector_voices


def note(x, length, voice, place=0):
    return dict(x=x, head={}, stem_x=x + (3 if voice == 1 else -3), length=length, voice=voice, place=place)


class OffsetStemTest(unittest.TestCase):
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
