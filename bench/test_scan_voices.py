"""Check single melodies on open choral staves."""

import unittest

from scorereader.dynamics import attach
from scorereader.music import has_unison_stems, normalize_choral_voice


class ScanVoiceTest(unittest.TestCase):
    def setUp(self):
        self.events = [
            dict(x=60, onset=0, length=1, voice=2, rest=True),
            dict(x=100, onset=1, length=1, voice=2, place=1),
            dict(x=150, onset=2, length=1, voice=2, place=3),
        ]

    def test_level_after_rest(self):
        normalize_choral_voice([self.events], 0, 4)
        self.assertEqual([event['voice'] for event in self.events], [1, 1, 1])
        staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])
        level, = attach([staff], {0: [dict(notes=self.events)]}, [dict(x=100, y=85, mark='p')])
        self.assertEqual((level['voice'], level['onset']), (1, 1))

    def test_keep_other_parts(self):
        for slot, width in ((0, 2), (4, 6)):
            normalize_choral_voice([self.events], slot, width)
            self.assertEqual([event['voice'] for event in self.events], [2, 2, 2])

    def test_keep_lower_voice(self):
        for change in (dict(voice=1), dict(onset=1), dict(place=-1), dict(tie_stop=True),
                       dict(tie_start=True), dict(slur_start=True)):
            events = [*self.events[:2], dict(self.events[2], **change)]
            normalize_choral_voice([events], 0, 4)
            self.assertEqual(events[1]['voice'], 2)
        normalize_choral_voice([self.events, [dict(voice=1, onset=0, length=1, rest=True)]], 0, 4)
        self.assertEqual(self.events[1]['voice'], 2)

    def test_opposite_unison_stems(self):
        left = dict(x=94, direction='down', slim=26)
        right = dict(x=106, direction='up', slim=21)
        head = dict(cx=100, stems=[right, left])
        other = dict(cx=130, stems=[dict(right, x=136), dict(left, x=124)])
        self.assertTrue(has_unison_stems(head, 10, [head, other]))
        self.assertFalse(has_unison_stems(head, 10, [head]))
        self.assertFalse(has_unison_stems(head, 10, [head, dict(head)]))
        for change in (dict(slim=8), dict(lost=True), dict(x=111), dict(x=99), dict(direction='down')):
            head = dict(cx=100, stems=[left, dict(right, **change)])
            self.assertFalse(has_unison_stems(head, 10, [other]))
        self.assertFalse(has_unison_stems(dict(cx=100, stems=[left]), 10, [other]))
