"""Check eighth notes after dotted quarters in parallel voices."""

from fractions import Fraction
import unittest

from scorereader import grammar


class MissingFlagTests(unittest.TestCase):
    def plan(self, two_votes=True):
        def note(x, voice, length):
            return dict(x=x, voice=voice, length=Fraction(length),
                        head=dict(dot=length == 1.5, hollow=length == 2,
                                  tails={'up' if voice == 1 else 'down': int(length == 0.5)}),
                        stem_x=x + (12 if voice == 1 else -12))

        plans = {}
        for staff in (0, 1):
            short = 1 if staff else 0.5
            voices = (1, 2) if staff or two_votes else (1,)
            plans[staff] = [[
                [note(100, v, 1.5) for v in voices],
                [note(200, v, short) for v in voices],
                [note(300, v, 2 if staff and v == 1 else 1) for v in voices],
                [note(400, v, 1) for v in voices if not staff or v == 2],
            ], [[note(600, v, 2) for v in voices]]]
        return plans

    def solve(self, plans, rests=None, meter=(4, 4, None)):
        grammar.solve_system_durations(plans, {0: [500], 1: [500]}, 20, rests=rests, meter=meter)
        return [n['length'] for n in plans[1][0][1]]

    def test_two_voices_confirm_a_missing_flag(self):
        plans = self.plan()
        self.assertEqual(self.solve(plans), [Fraction(1, 2)] * 2)
        self.assertEqual(plans[1][0][2][0]['length'], 2)

    def test_one_voice_is_insufficient(self):
        self.assertEqual(self.solve(self.plan(False)), [1, 1])

    def test_unknown_meter(self):
        self.assertEqual(self.solve(self.plan(), meter=None), [1, 1])

    def test_full_duration(self):
        plans = self.plan()
        for n in plans[1][0][0]:
            n['length'] = Fraction(1)
        self.assertEqual(self.solve(plans), [1, 1])

    def test_two_eighths_without_visible_flags(self):
        plans = self.plan()
        for n in plans[0][0][1]:
            n['head']['tails'] = {}
        self.assertEqual(self.solve(plans), [1, 1])
