"""Check the printed evidence for a whole note on a two-staff system."""
import unittest

from scorereader.music import aligned_whole


class AlignedWholeTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(system=0, space=12), dict(system=0, space=12)]
        self.bars = {0: [0, 80, 240], 1: [0, 80, 240]}
        self.head = dict(staff=1, cx=126, place=4.9, hollow=True, local_ink_w=1.6, handdet_ch=2,
                         handdet_prob=0.82, notenet=dict(kind=[0, 0, 0.99]))
        self.chord = [dict(staff=0, cx=125, place=p, hollow=True, symnet=[0, 0, 0.99]) for p in (-2, 1)]

    def check(self):
        return aligned_whole(self.head, self.chord + [self.head], self.staves, self.bars)

    def test_isolated_whole(self):
        self.assertTrue(self.check())
        self.chord.append(dict(staff=1, cx=170))
        self.assertFalse(self.check())

    def test_conflicting_head(self):
        for change in (dict(hollow=False), dict(stems=[{}]), dict(dot=True), dict(handdet_ch=1),
                       dict(handdet_prob=0.60), dict(notenet=dict(kind=[0, 0.8, 0.2])), dict(notenet=None),
                       dict(local_ink_w=0.9), dict(place=4.5), dict(place=7)):
            with self.subTest(change=change):
                original = self.head.copy()
                self.head.update(change)
                self.assertFalse(self.check())
                self.head = original

    def test_missing_chord_evidence(self):
        for change in (dict(cx=150), dict(hollow=False), dict(stems=[{}]), dict(dot=True),
                       dict(symnet=[0, 0.8, 0.2]), dict(symnet=None), dict(place=1)):
            with self.subTest(change=change):
                original = self.chord[0].copy()
                self.chord[0].update(change)
                self.assertFalse(self.check())
                self.chord[0] = original
        self.chord.pop()
        self.assertFalse(self.check())

    def test_different_measure_or_system(self):
        self.bars[0] = [0, 80, 160, 240]
        self.assertFalse(self.check())
        self.bars[0] = self.bars[1]
        self.staves[1]['system'] = 1
        self.assertFalse(self.check())
