"""Check scanned barlines and accented isons before a tempo change."""

import unittest
from unittest.mock import patch

import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import byz_scan, byz_tempo


class ScannedTempoRhythmTest(unittest.TestCase):
    def test_gorgon_above_two_descending_signs(self):
        mask = np.zeros((130, 140), dtype=np.uint8)
        for x in (20, 74):
            mask[65:71, x:x + 42] = 1
            mask[71:91, x + 31:x + 37] = 1
        mask[92:99, 8:83] = 1
        mask[99:113, 46:54] = 1
        mask[35:40, 84:107] = 1
        mask[40:51, 84:89] = 1
        for cols in ([(8, 116)], [(8, 64), (65, 116)]):
            row = dict(neume_scale=0.8, row_mask=mask, cols=cols)
            byz_scan._split_dotted_pair(row)
            self.assertEqual(len(row['cols']), 2)
            self.assertEqual(row['dotted_pair'], {8: 'none', row['cols'][1][0]: 'gorgon_dot_l'})
        mask[:52] = 0
        row = dict(neume_scale=0.8, row_mask=mask, cols=[(8, 116)])
        byz_scan._split_dotted_pair(row)
        self.assertEqual(row['cols'], [(8, 116)])

    def test_wide_pair_requires_a_duration_dot_below_the_first_sign(self):
        mask = np.zeros((145, 185), dtype=np.uint8)
        for x in (25, 105):
            mask[77:83, x:x + 48] = 1
            mask[83:107, x + 34:x + 39] = 1
        mask[111:116, 10:101] = 1
        mask[116:134, 90:98] = 1
        mask[51:56, 115:142] = 1
        mask[56:68, 115:121] = 1
        row = dict(neume_scale=1, row_mask=mask, cols=[(10, 101), (105, 153)])
        byz_scan._split_dotted_pair(row)
        self.assertNotIn('dotted_pair', row)
        mask[119:129, 52:63] = 1
        byz_scan._split_dotted_pair(row)
        self.assertEqual(row['dotted_pair'], {10: 'none', 105: 'gorgon_dot_l'})

    def test_dot_next_to_gorgon_above_kentemata(self):
        mask = np.zeros((110, 94), dtype=np.uint8)
        mask[74:88, :91] = 1
        mask[37:42, 60:84] = 1
        mask[42:53, 60:65] = 1
        for x in (28, 47):
            mask[54:73, x:x + 10] = 1
            mask[70:73, x:x + 18] = 1
        self.assertFalse(byz_scan._dotted_gorgon(mask))
        mask[39:45, 85:94] = 1
        self.assertTrue(byz_scan._dotted_gorgon(mask))

    def test_three_duration_dots_form_a_tripli(self):
        mask = np.zeros((70, 96), dtype=np.uint8)
        mask[20:34, :] = 1
        mask[46:55, 29:41] = 1
        mask[46:55, 45:57] = 1
        self.assertFalse(byz_scan._tripli_below(mask))
        mask[46:55, 61:73] = 1
        self.assertTrue(byz_scan._tripli_below(mask))
        mask[46:55, 61:73] = 0
        mask[37:46, 61:73] = 1
        self.assertFalse(byz_scan._tripli_below(mask))

    def test_klasma_below_a_petasti(self):
        ink = np.zeros((48, 48), dtype=np.float32)
        ink[22:24, 10:17] = 1
        ink[22:24, 32:37] = 1
        ink[24:29, 35:38] = 1
        ink[29:32, 24:35] = 1
        ink[2:8, 13:29] = 1
        self.assertFalse(byz_scan._klasma_below(ink))
        # A single dot cannot establish a second curve.
        ink[33:36, 21:24] = 1
        self.assertFalse(byz_scan._klasma_below(ink))
        ink[32:37, :] = 0
        ink[33:35, 15:17] = 1
        ink[35:37, 17:25] = 1
        ink[32:36, 24:27] = 1
        self.assertTrue(byz_scan._klasma_below(ink))
        ink[32:, :] = 0
        ink[34:36, 13:35] = 1
        self.assertFalse(byz_scan._klasma_below(ink))

    def test_thin_barlines_must_cross_the_neume_band(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                full = np.array([59] * 3 + [0] + [9] * 3 + [0] + [59] * 3 + [0] + [7] * 4 + [0] + [58] * 3)
                core = np.minimum(full, 40)
                core[8:11] = 4
                spans = byz_scan._neume_columns(np.repeat(full, scale) * scale, np.repeat(core, scale) * scale, scale)
                self.assertEqual(spans, [[0, 3 * scale], [12 * scale, 16 * scale], [17 * scale, 20 * scale]])

    def _opening(self, neighbor, start=0, annotations=None):
        image = np.full((320 + start, 400), 255, np.uint8)
        rows = []
        for y in range(0, 320 + start, 160):
            cols = [(x, x + 100) for x in (20, 140, 260)]
            rows.append(dict(y0=y + (26 if start else 15), y1=y + 65, yc=y + 40, cols=cols, x_span=340, n_wide=3))
            image[y + 36:y + 46, 145:232] = 0
            image[y + 18:y + 46, 145:153] = 0
            image[y + 52:y + 65, 140:240] = 0
        seg = dict(rows=rows, clean=image, scale=1)
        sign = dict(text='𝂟', top=201 + start, bottom=235 + start, x0=245, x1=260)
        steps = [(0,)] * (3 * start // 160) + [(0,), 'non_note', neighbor] * 2
        step = np.eye(len(byz_scan.STEP_CLASSES))[[byz_scan.STEP_TO_ID[s] for s in steps]]
        preds = step, np.zeros((len(step), len(byz_scan.TIME_CLASSES))), np.zeros((len(step), 8))
        with patch.object(byz_scan, 'segment_byzantine_image', return_value=seg), \
                patch.object(byz_scan, 'is_byzantine_image', return_value=True), \
                patch.object(byz_scan, 'extract_col_crop', return_value=np.zeros((48, 48))), \
                patch.object(byz_scan, '_weights', return_value=None), \
                patch.object(byz_scan, '_predict_geometric', return_value=preds), \
                patch.object(byz_tempo, 'scanned_words', return_value=[sign]):
            return byz_scan.read_byzantine_image(image, annotation_words=annotations)

    def test_pdf_annotation_keeps_the_scanned_tempo_sign(self):
        label = dict(text='(with final ending)', top=244, bottom=280, x0=30, x1=186)
        result = self._opening((0,), annotations=[label])
        self.assertEqual(len(result['markings']), 2)
        ending, = [m for m in result['markings'] if m['mark'] == 'repeat']
        self.assertEqual((ending['text'], ending['staff'], ending['onset']), (label['text'], 1, 6))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_lyrics_beside_a_complete_direction(self):
        label = dict(top=244, bottom=280, x0=110, x1=280)
        # Lyric recognition can add a syllable beside a PDF instruction or read the same count twice.
        cases = [
            ('(With final ending.)', 'a', 350, False),
            ('(Continue with the Prokeimenon on the next page.)', 'us', 30, False),
            ('(Twice)', '(7Twice)', 145, True),
            ('(repeat Stichera A)', 'Stichera', 155, True),
        ]
        for text, token, x, crop in cases:
            with self.subTest(text=text):
                cue = dict(label, text=text)
                lyric = dict(text=token, top=251, bottom=278, x0=x, x1=x + 40)

                def scan(grey, words):
                    return words + ([cue] if crop else [])

                with patch.object(byz_scan, '_ocr_header_and_lyrics', return_value=('', [lyric])), \
                        patch.object(byz_scan.byz_repeats, 'scan', side_effect=scan):
                    result = self._opening((0,), annotations=[] if crop else [cue])
                self.assertEqual(len(result['markings']), 2)
                direction, = [m for m in result['markings'] if m['mark'] in ('repeat', 'proceed')]
                self.assertEqual((direction['text'], direction['staff'], direction['onset']), (text, 1, 6))
                self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
                self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_accented_isons_on_both_rows_precede_a_tempo_change(self):
        result = self._opening((0,))
        self.assertEqual(len(result['notes']), 6)
        mark, = result['markings']
        self.assertEqual((mark['staff'], mark['bar'], mark['onset']), (1, 0, 5))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_later_verse_keeps_hooks_above_the_row(self):
        result = self._opening((0,), start=320)
        self.assertEqual(len(result['notes']), 12)
        mark, = result['markings']
        self.assertEqual((mark['staff'], mark['bar'], mark['onset']), (3, 0, 11))

    def test_reject_an_accent_without_two_isons_in_the_same_row(self):
        result = self._opening((1,))
        self.assertEqual(len(result['notes']), 4)
        self.assertEqual(result['markings'][0]['onset'], 3)
