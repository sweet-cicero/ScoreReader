"""Check printed hairpins beside barlines and across voices."""
import unittest
from fractions import Fraction

from scorereader.dynamics import _Anchor, _vector_end, _vector_tips


def point(bar, onset, voice, x, length):
    return _Anchor(bar, Fraction(onset), voice, x, Fraction(length))


class VectorTipTest(unittest.TestCase):
    def test_eighth_pair_before_downbeat(self):
        first, second, last = point(0, 2, 1, 20, .5), point(0, 2.5, 1, 80, .5), point(1, 0, 1, 165, 1)
        symbol = dict(mark='crescendo', x=18, x2=120)
        staff = dict(x1=350, barlines=[130])
        tip = _vector_end(symbol, first, last, 'above', 10, [], [first, second, last], staff)
        self.assertEqual(tip, second)
        symbol['x2'] = 145
        self.assertIsNone(_vector_end(symbol, first, last, 'above', 10, [], [first, second, last], staff))

    def test_single_melody_changes_stem_direction(self):
        first = point(0, 1, 2, 120, 1)
        last = point(0, 2.5, 2, 215, 1)
        notes = [point(0, 0, 1, 88, 1), first, point(0, 2, 1, 150, .5),
                 point(0, 2.5, 1, 196, .5), last, point(1, 0, 2, 262, 1)]
        staff = dict(x1=500, barlines=[235])
        symbol = dict(mark='crescendo', x=124, x2=229)
        self.assertEqual(_vector_end(symbol, first, last, 'above', 10, [], notes, staff), point(1, 0, 1, 262, 1))
        self.assertIsNone(_vector_end(symbol, first, last, 'below', 10, [], notes, staff))

    @staticmethod
    def align(first, last, own, peer, tip):
        symbol = dict(mark='diminuendo', x=first.x, x2=tip)
        events = [(0, symbol, first, last, 'above', 10), (1, symbol, first, peer, 'above', 10)]
        _vector_tips(events, [dict(system=0), dict(system=0)], {0: own, 1: [first, peer]})
        return events[0][3]

    def test_held_note_ends_on_downbeat_in_other_voice(self):
        first, last = point(0, 4, 1, 90, 4), point(0, 8, 1, 210, 4)
        other = point(1, 0, 2, 230, 1)
        peer = point(1, 0, 1, 230, 2)
        end = self.align(first, last, [first, other], peer, 210)
        self.assertEqual((end.time, end.voice), ((1, 0), 1))

    def test_move_to_downbeat_under_held_upper_note(self):
        first, last = point(0, 0, 2, 90, 1), point(1, 1, 2, 290, 2)
        upper, peer = point(1, 0, 1, 250, 2), point(1, 0, 1, 250, 3)
        own = [first, point(0, 0, 1, 90, 1), upper, point(1, 0, 2, 250, 1), last]
        self.assertEqual(self.align(first, last, own, peer, 277), upper)

    def test_parallel_eighth_during_sustained_note(self):
        first, last = point(0, 2.5, 1, 100, .5), point(1, 0, 1, 190, 4)
        held, peer = point(0, 3, 1, 125, 1), point(0, 3.5, 1, 149, .5)
        end = self.align(first, last, [first, held, last], peer, 150)
        self.assertEqual(end.time, (0, Fraction(7, 2)))
        self.assertEqual(self.align(first, last, [first, last], peer, 150), last)
