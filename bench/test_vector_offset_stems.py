"""Check offset stems in the first chord of a measure."""
import unittest
from fractions import Fraction

from scorereader import vector_voices


def note(x, length, voice, place=0):
    return dict(x=x, head={}, stem_x=x + (3 if voice == 1 else -3), length=length, voice=voice, place=place)


class OffsetStemTest(unittest.TestCase):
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
