"""Check the tenor entry over a sustained bass chord."""
from fractions import Fraction
import unittest

from scorereader import dynamics, music, rests


class DelayedEntryTests(unittest.TestCase):
    def setUp(self):
        def note(x, place, voice=1, beats=1):
            return dict(x=x, place=place, voice=voice, head={}, stem_x=None, length=Fraction(beats))

        self.staffs = [dict(system=0, number=i, x0=0, x1=500, space=20,
                            rows=[y + 200 * i for y in (60, 80, 100, 120, 140)]) for i in (0, 1)]
        self.upper = [[note(301, -4), note(301, -4, 2)], [note(400, -2), note(402, -5, 2)]]
        self.lower = [[note(200, -8, 2, 4), note(201, -1, 2, 4)], [note(302, 6)], [note(400, 5)]]
        self.plans = {0: [self.upper], 1: [self.lower]}
        self.bars = {0: [150, 450], 1: [149, 449]}
        self.printed = [dict(staff=0, x=204, kind='block', length=Fraction(2), sits=True)]

    def align(self, beats=4):
        rests.align_delayed_entries(self.staffs, self.plans, self.bars, self.printed, beats)

    def test_tenor_rest_and_bass_chord(self):
        self.align()
        self.align()
        bar, = music.build_staff(self.staffs[1], [], self.bars[1], 'F', 0, 20, measures=[self.lower])
        self.assertEqual(len(self.printed), 1)
        self.assertEqual([(n['onset'], n['length']) for n in bar if n['voice'] == 1], [(0, 2), (2, 1), (3, 1)])
        self.assertEqual([(n['onset'], n['length']) for n in bar if n['voice'] == 2], [(0, 4), (0, 4)])
        mark = dict(mark='pp', x=155, y=367, size=20)
        event, = dynamics.attach(self.staffs, {1: [dict(notes=bar)]}, [mark])
        self.assertEqual((event['voice'], event['onset']), (1, 0))

    def test_existing_rest(self):
        self.printed.append(dict(self.printed[0], staff=1))
        self.align()
        self.assertEqual(len(self.lower[0]), 2)

    def test_different_meter(self):
        self.align(6)
        self.assertEqual(len(self.lower[0]), 2)

    def test_rest_in_previous_bar(self):
        self.bars[0].append(240)
        self.align()
        self.assertEqual(len(self.lower[0]), 2)

    def test_entries_do_not_align(self):
        self.lower[1][0]['x'] += 50
        self.align()
        self.assertEqual(len(self.lower[0]), 2)
