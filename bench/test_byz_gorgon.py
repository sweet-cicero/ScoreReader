"""Check the duration of overlapping gorgon groups."""

import unittest
from fractions import Fraction

from scorereader.byzantine import _attach_modifiers_and_emit


def _lengths(*groups):
    items = []
    for i, (code, *signs) in enumerate(groups):
        x = i * 30
        items.append(dict(font='Neanes', code=code, x0=x, x1=x + 20, cx=x + 10, size=20))
        for sign in signs:
            items.append(dict(font='Neanes', code=sign, x0=x + 10, x1=x + 10, cx=x + 10, size=20))
    notes, _ = _attach_modifiers_and_emit([dict(items=items, y=100)], 'Neanes', 28, 'diatonic_ni')
    return [note['length'] for note in notes]


class GorgonTest(unittest.TestCase):
    def test_two_gorgons_share_an_apli_before_lower_kentimata(self):
        actual = _lengths((0xE000,), (0xE021, 0xE0D2, 0xE0F0), (0xE082, 0xE0F0))
        self.assertEqual(actual, [Fraction(1, 2), 1, Fraction(1, 2), 1])

    def test_dipli_before_single_note(self):
        actual = _lengths((0xE021, 0xE0D3), (0xE000, 0xE0F0))
        self.assertEqual(actual, [Fraction(5, 2), Fraction(1, 2)])

    def test_upper_kentimata_divide_their_own_beat(self):
        actual = _lengths((0xE000,), (0xE021, 0xE0D2, 0xE0F0), (0xE083, 0xE0F0))
        self.assertEqual(actual, [Fraction(1, 2), Fraction(3, 2), Fraction(1, 2), Fraction(1, 2)])
