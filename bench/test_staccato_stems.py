"""Check staccato dots on single choral lines."""
import copy
import unittest

import numpy as np

from scorereader.articulations import _quarter_dots, without_dot_stems
from scorereader.music import normalize_choral_voice


class StaccatoStemTest(unittest.TestCase):
    def setUp(self):
        self.staff = dict(number=2, space=20, rows=[100, 120, 140, 160, 180])
        self.row = []
        for x in (60, 140, 220, 300):
            stem = dict(direction='down', x=x-12, end=204, slim=55)
            self.row.append(dict(staff=0, cx=x, cy=140, stems=[stem], tails={'down': 0}))
        for head in self.row[1::2]:
            head['stems'].append(dict(direction='up', x=head['cx']+1, length=30, inked=12))
            head['tails']['up'] = 0

    def test_keep_one_voice(self):
        fragment = dict(staff=0, cx=49, cy=172, from_handdet=True, local_ink_w=0.25, tails={'down': 0},
                        stems=[dict(direction='down', x=48, end=204, handdet_stem=True)])
        heads = without_dot_stems([fragment] + self.row, [self.staff], 6)
        self.assertEqual(heads, self.row)
        self.assertEqual([len(h['stems']) for h in heads], [1] * 4)
        self.assertTrue(all('up' not in h['tails'] for h in heads))
        notes = [dict(onset=i, length=1, voice=2, head=h, place=0) for i, h in enumerate(heads)]
        notes[0].update(voice=1, place=-1)
        normalize_choral_voice([notes], 2, 6)
        self.assertEqual([n['voice'] for n in notes], [1] * 4)

    def test_keep_unison_or_chord(self):
        for change in (dict(x=151), dict(length=62), dict(inked=55), dict(marks=[{}])):
            with self.subTest(change=change):
                row = copy.deepcopy(self.row)
                row[1]['stems'][1].update(change)
                without_dot_stems(row, [self.staff], 6)
                self.assertEqual(len(row[-1]['stems']), 2)
        row = self.row + [dict(self.row[0], cx=50)]
        self.assertEqual(without_dot_stems(row, [self.staff], 6), row)
        self.assertEqual(len(row[1]['stems']), 2)

    def test_require_a_visible_dot_for_each_note(self):
        heads = without_dot_stems(self.row, [self.staff], 6)
        dots = np.array([[138, 99, 5, 12, 48], [217, 115, 6, 6, 28], [298, 115, 5, 5, 19]])
        out = [dict(mark='staccato', staff=0, target_x=60)]
        for partial in (dots[:2], np.vstack((dots, dots[1]))):
            _quarter_dots(partial, self.staff, heads, out, 0)
            self.assertEqual(len(out), 1)
        _quarter_dots(dots, self.staff, heads, out, 0)
        self.assertEqual([d['target_x'] for d in out], [60, 140, 220, 300])
