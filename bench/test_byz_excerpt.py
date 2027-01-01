"""Check single rows in Byzantine alternate versions and endings."""
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import byz_excerpt, byz_repeats, byz_scan, byzantine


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
        lyrics, marks = byz_repeats.read(self.words, [dict(y=290)], [dict(row=0, x0=300)])
        self.assertEqual([w['text'] for w in lyrics], ['sing-', '-ing', 'praise', 'a-', '-gain'])
        self.assertEqual([m['text'] for m in marks], ['Alternate version:'])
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

    def test_end_of_chant_requires_note_duration_and_martyria(self):
        row = dict(yc=130, lyr_y0=205, n_wide=7, cols=[(x, x + 45) for x in range(100, 800, 100)])
        seg = dict(rows=[row], scale=1, clean=self.grey)
        steps = np.zeros((7, len(byz_scan.STEP_CLASSES)))
        times = np.zeros((7, len(byz_scan.TIME_CLASSES)))
        steps[:6, byz_scan.STEP_TO_ID[(0,)]] = 0.98
        with patch.object(byz_scan, '_weights', return_value={}), \
                patch.object(byz_scan, 'extract_col_crop', return_value=np.zeros((48, 48))), \
                patch.object(byz_scan, '_predict_cnn', return_value=(steps, times, None)):
            self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))
            steps[-1, byz_scan.STEP_TO_ID['martyria']] = 0.99
            times[-1, byz_scan.TIME_TO_ID['klasma']] = 0.96
            self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))
            times[3, byz_scan.TIME_TO_ID['dipli']] = 0.98
            self.assertTrue(byz_scan.is_byzantine_image(self.grey, seg))
            steps[-1, byz_scan.STEP_TO_ID['martyria']] = 0.50
            self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))
            steps[-1, byz_scan.STEP_TO_ID['martyria']] = 0.99
            row['yc'] = 460
            self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))
            row['yc'] = 130
            del row['lyr_y0']
            self.assertFalse(byz_scan.is_byzantine_image(self.grey, seg))

    def test_final_syllable_needs_dipli_martyria_and_lyrics(self):
        first = dict(yc=300, x_span=1600, n_wide=15)
        note = [(225, 530, 50, 30)]
        dots = [(242, 570, 12, 10), (261, 570, 12, 10)]
        mark = [(320, 580, 50, 25)]
        letters = [(210, 620, 15, 24), (230, 620, 18, 24), (252, 612, 21, 32)]

        def ending(boxes):
            components = [(i, x, y, w, h, w * h, w / h) for i, (x, y, w, h) in enumerate(boxes)]
            return byz_scan._dipli_ending(components, first, 1, 2000)

        self.assertIsNone(ending(note + dots + mark))
        self.assertIsNone(ending(note + dots + letters))
        self.assertIsNone(ending(note + dots[:1] + mark + letters))
        row = ending(note + dots + mark + letters)
        self.assertEqual((row['yc'], row['lyr_y0'], row['lyr_y1']), (545, 612, 644))

    def test_short_ending_with_count_and_martyria_in_the_margin(self):
        first = dict(yc=300, x_span=1600, n_wide=15)
        note = [(225, 530, 50, 30), (242, 570, 12, 10), (261, 570, 12, 10)]
        letters = [(210, 620, 15, 24), (230, 620, 18, 24), (252, 612, 21, 32)]
        brackets = [(360, 610, 16, 41), (493, 610, 16, 41)]
        sign = [(1750, 545, 20, 31), (1740, 593, 40, 32)]

        def ending(boxes):
            parts = [(i, x, y, w, h, w * h, w / h) for i, (x, y, w, h) in enumerate(boxes)]
            return byz_scan._dipli_ending(parts, first, 1, 2000, margin=True)

        self.assertIsNone(ending(note + letters + brackets))
        self.assertIsNone(ending(note + letters + sign))
        self.assertIsNone(ending(note + letters + brackets + sign[:1]))
        self.assertEqual(ending(note + letters + brackets + sign)['yc'], 545)
