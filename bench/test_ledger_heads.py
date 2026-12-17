"""Check for extra notes on ledger lines."""

import unittest

from scorereader.symbols import ledger_fragment


class LedgerTests(unittest.TestCase):
    def test_one_half_note_with_two_holes(self):
        lower = dict(place=6, hollow=True, hole=0.18, ledgers=[100], blob=7, staff=1,
                     cx=120, cy=103, stems=[])
        upper = dict(lower, cx=133, cy=95, stems=[dict(direction='up')])
        self.assertTrue(ledger_fragment(lower, [lower, upper], 20))
        self.assertFalse(ledger_fragment(upper, [lower, upper], 20))
        for change in (dict(blob=8), dict(cx=148), dict(place=7), dict(ledgers=[102]), dict(staff=0)):
            with self.subTest(change=change):
                self.assertFalse(ledger_fragment(lower, [lower, dict(upper, **change)], 20))

    def test_unison_with_opposite_stems(self):
        lower = dict(place=6, hollow=True, hole=0.18, ledgers=[100], blob=7, staff=1,
                     cx=120, cy=103, stems=[dict(direction='down')])
        upper = dict(lower, cx=133, cy=95, stems=[dict(direction='up')])
        self.assertFalse(ledger_fragment(lower, [lower, upper], 20))
