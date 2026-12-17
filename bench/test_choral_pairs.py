"""Check an isolated shared stem between two pairs of choral notes."""
import unittest

from scorereader.music import normalize_choral_voice


class ChoralPairTest(unittest.TestCase):
    def pair(self, at, high, low, shared=False):
        top = dict(direction='up', x=30 + at * 40)
        bottom = dict(direction='down', x=20 + at * 40)
        return [dict(onset=at, voice=1, midi=high, length=1, head=dict(stems=[top])),
                dict(onset=at, voice=1 if shared else 2, midi=low, length=1,
                     head=dict(stems=[top if shared else bottom]))]

    def test_repeated_lower_pitch(self):
        bar = self.pair(0, 71, 65) + self.pair(1, 71, 65, True) + self.pair(2, 70, 65)
        normalize_choral_voice([bar], 0, 3)
        self.assertEqual([n['voice'] for n in bar], [1, 2, 1, 2, 1, 2])

    def test_upper_slur(self):
        bar = (self.pair(0, 71, 65) + self.pair(1, 69, 65, True)
               + self.pair(2, 67, 64) + self.pair(3, 69, 62))
        bar[3]['slur_start'] = True
        bar[-2]['slur_stop'] = True
        normalize_choral_voice([bar], 0, 3)
        self.assertTrue(bar[2]['slur_start'])
        self.assertFalse(bar[3]['slur_start'])
        self.assertEqual(bar[3]['voice'], 2)

    def test_keep_ambiguous_chord(self):
        for change in (dict(tie_start=True), dict(slur_start=True), dict(length=2),
                       dict(midi=64), dict(head=dict(stems=[]))):
            with self.subTest(change=change):
                bar = self.pair(0, 71, 65) + self.pair(1, 71, 65, True) + self.pair(2, 70, 65)
                bar[3].update(change)
                normalize_choral_voice([bar], 0, 3)
                self.assertEqual(bar[3]['voice'], 1)
