"""Check thin slurs that touch two stems."""
from fractions import Fraction
import unittest

from scorereader.music import slurred_quarters


class SlurredQuarterTest(unittest.TestCase):
    def bar(self, voice=1):
        direction = 'up' if voice == 1 else 'down'

        def eighth(right):
            mark = dict(right=right, far=1.5, thick=0.2, from_end=0.4, witness=False)
            stem = dict(direction=direction, marks=[mark])
            head = dict(stems=[stem], tails={direction: 1}, notenet=dict(flags=[0.7, 0.3]), slur_stop=right)
            return dict(voice=voice, head=head, length=Fraction(1, 2))
        return [[dict(voice=voice, length=2), dict(voice=3 - voice, length=4)], [eighth(False)], [eighth(True)]]

    def test_keep_slur_and_clear_both_flags(self):
        for voice in (1, 2):
            bar = self.bar(voice)
            self.assertTrue(slurred_quarters(bar, voice, 4))
            self.assertTrue(bar[-1][0]['head']['slur_stop'])
            for col in bar[-2:]:
                self.assertEqual(list(col[0]['head']['tails'].values()), [0])

    def test_keep_real_beam_or_flag(self):
        for change in (dict(thick=0.45), dict(far=0.5), dict(from_end=1.1),
                       dict(right=False, witness=True), dict(right=False, beam=True)):
            with self.subTest(change=change):
                bar = self.bar()
                marks = bar[-1][0]['head']['stems'][0]['marks']
                if 'right' in change:
                    marks.append(dict(marks[0], **change))
                else:
                    marks[0].update(change)
                self.assertFalse(slurred_quarters(bar, 1, 4))
                self.assertEqual(bar[1][0]['head']['tails']['up'], 1)

    def test_keep_uncertain_pair(self):
        for change in (dict(slur_stop=False), dict(flag_ink=[1]), dict(dot=True), dict(stems=[]),
                       dict(notenet=None), dict(notenet=dict(flags=[0.2, 0.8]))):
            with self.subTest(change=change):
                bar = self.bar()
                bar[-1][0]['head'].update(change)
                self.assertFalse(slurred_quarters(bar, 1, 4))

    def test_other_duration_or_rest(self):
        bar = self.bar()
        self.assertFalse(slurred_quarters(bar, 1, 3))
        bar[0][0]['length'] = 3
        self.assertFalse(slurred_quarters(bar, 1, 4))
        bar[0][0]['length'] = 2
        bar[0][1]['rest'] = True
        self.assertFalse(slurred_quarters(bar, 1, 4))
