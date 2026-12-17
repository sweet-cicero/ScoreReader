"""Check a short divider on a running elafron."""

import unittest
from fractions import Fraction

from scorereader.byzantine import _attach_modifiers_and_emit, _build_bars_and_ison


def _bars(divider):
    codes = [(0x30, 20), (0x30, 20), (0x5F, 30)]
    if divider:
        codes.append((0x6A, 0))
    codes.extend([(0x61, 0), (0x30, 20)])
    items = []
    x = 0
    for code, width in codes:
        items.append(dict(font='EZPsaltica', code=code, x0=x, x1=x + width, cx=x + width / 2, size=20))
        x += width
    events, _ = _attach_modifiers_and_emit([dict(items=items, y=100)], 'EZ', 28, 'diatonic_ni')
    parts, _, _ = _build_bars_and_ison(events, 0, {})
    return [[n['length'] for n in bar['notes']] for bar in parts[0]]


class ByzantineShortBarTest(unittest.TestCase):
    def test_divider_before_second_note(self):
        self.assertEqual(_bars(True), [[1, Fraction(1, 2), Fraction(1, 2)], [2, 1]])

    def test_no_divider(self):
        self.assertEqual(_bars(False), [[1, Fraction(1, 2), Fraction(1, 2), 2, 1]])
