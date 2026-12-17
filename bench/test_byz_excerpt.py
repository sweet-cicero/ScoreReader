"""Check the single-row exception for alternate versions of Byzantine chant."""
import unittest
from fractions import Fraction

import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import byz_excerpt, byz_scan, byzantine


class ByzantineExcerptTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((750, 1200), 255, np.uint8)
        self.chars = [dict(fontname='ABC+BZByzantina', x0=x, x1=x + 80, top=240, size=100)
                      for x in range(300, 800, 100)]
        self.words = [dict(text=t, x0=x, x1=x + w, top=360, bottom=410)
                      for t, x, w in [('Alternate', 40, 120), ('version:', 170, 110),
                                      ('sing-ing', 300, 180), ('praise', 500, 80),
                                      ('a-', 600, 80), ('gain', 700, 80)]]
        self.row = dict(lyr_y0=360, yc=290, n_wide=7, cols=[(x, x + 80) for x in range(300, 800, 100)])

    def read(self):
        return byz_excerpt.read(self.chars, self.words, self.grey, 1, 1)

    def test_require_music_font_and_label(self):
        initial = list(self.words)
        self.chars[0]['fontname'] = 'Times'
        self.assertIsNone(self.read())
        self.chars[0]['fontname'] = 'BZByzantina'
        self.chars[0]['top'] = 600
        self.assertIsNone(self.read())
        self.assertEqual(self.words, initial)
        self.chars[0]['top'] = 240
        self.words[0]['text'] = 'First'
        self.assertIsNone(self.read())

    def test_require_matching_image_row(self):
        seg = dict(rows=[self.row])
        self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))
        seg['excerpt'] = self.read()
        self.assertTrue(byz_scan.is_byzantine_image(self.grey, seg))
        self.assertEqual([w['text'] for w in self.words], ['sing-', '-ing', 'praise', 'a-', '-gain'])
        self.row['yc'] = 500
        self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))
        self.row['yc'] = 290
        del self.row['lyr_y0']
        self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))

    def test_vou_ison_starts_on_second_syllable(self):
        self.chars.append(dict(fontname='ABC+BZIson', x0=500, top=240, size=100))
        self.grey[139:168, 405:468] = 0
        self.grey[144:148, 411:424] = 255
        self.grey[155:159, 411:424] = 255
        self.grey[150:158, 446:456] = 255
        excerpt = self.read()
        events = [dict(cx=340 + 100 * i, row=0, step='G', alter=0, octave=4, midi=67, length=Fraction(1))
                  for i in range(5)]
        excerpt.attach(events)
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        drone, = [n for n in notes if n['ison']]
        self.assertEqual((drone['midi'], drone['onset'], drone['length']), (64, 1, 4))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_do_not_guess_pitch_from_subset_code(self):
        self.chars.append(dict(fontname='ABC+BZIson', text=')', x0=500, top=240, size=100))
        self.assertIsNone(self.read().vou)
