"""Check the last sung beat before a Byzantine repeat."""

import unittest
from unittest.mock import patch

import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import byzantine, byz_repeats, byz_scan, byz_tempo


class RepeatBoundaryTest(unittest.TestCase):
    def test_duration_signs_on_two_close_notes(self):
        ink = np.zeros((110, 175), dtype=np.uint8)
        row = dict(row_mask=ink, cols=[(12, 102), (103, 158)])
        # The klasma is above the rising pair. The final descending sign has two dots below it.
        ink[46:56, 12:102] = 1
        ink[60:84, 40:117] = 1
        ink[21:31, 68:99] = 1
        ink[39:62, 118:156] = 1
        ink[71:79, 134:143] = 1
        self.assertFalse(byz_scan._closing_durations(row))
        ink[71:79, 150:159] = 1
        self.assertTrue(byz_scan._closing_durations(row))
        ink[21:31, 68:99] = 0
        self.assertFalse(byz_scan._closing_durations(row))

    def test_dot_below_the_apostrophos_between_two_pairs(self):
        ink = np.zeros((115, 290), dtype=np.uint8)
        for x, y, width, height in [(0, 22, 26, 23), (28, 22, 26, 23), (63, 20, 45, 26),
                                    (49, 51, 110, 4), (150, 21, 34, 27), (188, 20, 76, 28)]:
            ink[y:y + height, x:x + width] = 1
        row = dict(neume_scale=1, row_mask=ink, cols=[(0, 108), (110, 185), (188, 264)])
        byz_scan._separate_apli(row)
        self.assertNotIn('apli', row)
        ink[61:71, 91:102] = 1
        byz_scan._separate_apli(row)
        self.assertEqual(row['apli'], {63})
        self.assertEqual(row['cols'], [(0, 54), (63, 150), (150, 264)])

    def test_detached_pitch_cue_after_a_cadence(self):
        def sign(x, code):
            return dict(font='EZPsaltica', code=ord(code), size=20, x0=x, x1=x + 16, cx=x + 8)

        items = [sign(50, '0'), sign(75, '!'), sign(91, 'K'), sign(98, 'b'), sign(300, '2'), sign(320, 'm')]
        row = dict(items=items, y=70, size=20)
        events, _ = byzantine._attach_modifiers_and_emit([row], 'EZ', 31, 'diatonic_di')
        events[0]['lyric'] = 'end'
        mark = dict(mark='repeat', staff=0, text='(Twice)', placement='below')
        self.assertTrue(byzantine._final_pitch_cue([row], events, [mark]))
        for changed in (dict(lyric='next'), dict(x0=130), dict(length=2), dict(bar_before=False)):
            notes = [*events[:-1], dict(events[-1], **changed)]
            self.assertFalse(byzantine._final_pitch_cue([row], notes, [mark]))
        self.assertFalse(byzantine._final_pitch_cue([row], events, []))
        self.assertFalse(byzantine._final_pitch_cue([row], events, [mark, dict(mark, _event=2)]))
        self.assertFalse(byzantine._final_pitch_cue([dict(row, items=items[:-1])], events, [mark]))
        parts, names, notes = byzantine._build_bars_and_ison(events[:-1], 0, {})
        repeat, = byz_repeats.attach(parts, notes, [mark])
        self.assertEqual((repeat['bar'], repeat['onset']), (0, 4))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_short_ending_needs_a_duration_sign_syllable_and_martyria(self):
        first = dict(yc=300, x_span=1600, n_wide=15)
        sign = [(225, 530, 50, 30)]
        klasma = [(226, 509, 39, 14)]
        letters = [(210, 620, 15, 24), (230, 620, 18, 24), (252, 612, 21, 32)]
        margin = [(1750, 545, 20, 31), (1740, 593, 40, 32)]

        def ending(parts):
            boxes = [(i, x, y, w, h, w * h, w / h) for i, (x, y, w, h) in enumerate(parts)]
            return byz_scan._klasma_ending(boxes, first, 1, 2000)

        self.assertIsNone(ending(sign + letters + margin))
        self.assertIsNone(ending(sign + klasma + margin))
        self.assertIsNone(ending(sign + klasma + letters + margin[:1]))
        row = ending(sign + klasma + letters + margin)
        self.assertTrue(row['klasma_ending'])
        self.assertEqual((row['yc'], row['lyr_y0'], row['lyr_y1']), (545, 612, 644))

    def test_single_ison_with_a_klasma_and_final_syllable(self):
        row = dict(y0=605, y1=637, cols=[(270, 380)])
        sign = [(270, 605, 110, 32)]
        klasma = [(311, 595, 38, 15)]
        final = [(306, 707, 24, 31), (334, 724, 7, 7)]
        margin = [(1930, 631, 25, 26), (1932, 668, 24, 43)]

        def ending(parts):
            boxes = [(i, x, y, w, h, w * h, w / h) for i, (x, y, w, h) in enumerate(parts)]
            return byz_scan._ison_margin(boxes, row, 1, 2300)

        for missing in [klasma, final, margin, margin[1:], final[1:]]:
            parts = [p for p in sign + klasma + final + margin if p not in missing]
            self.assertIsNone(ending(parts))
        self.assertEqual(ending(sign + klasma + final + margin), (1930, 1955))
        row['cols'].append((510, 600))
        self.assertIsNone(ending(sign + klasma + final + margin))

    def test_a_two_note_ending_beside_an_instruction(self):
        first = dict(yc=330, x_span=1880, n_wide=14)
        cadence = [(310, 580, 54, 34), (410, 580, 54, 34), (411, 555, 43, 19)]
        letters = [(297, 660, 42, 39), (342, 670, 25, 29), (381, 670, 55, 29), (438, 670, 61, 29)]
        martyria = [(548, 605, 27, 26), (550, 643, 24, 44)]

        def ending(parts):
            boxes = [(i, x, y, w, h, w * h, w / h) for i, (x, y, w, h) in enumerate(parts)]
            return byz_scan._klasma_ending(boxes, first, 1, 2400)

        self.assertIsNone(ending(cadence + letters))
        self.assertIsNone(ending(cadence[1:] + letters + martyria))
        self.assertIsNone(ending(cadence + martyria))
        row = ending(cadence + letters + martyria)
        self.assertEqual(row['ending_columns'], [(310, 364), (410, 464), (548, 575)])

    def test_two_accents_confirm_a_run_without_a_tempo_sign(self):
        image = np.full((120, 720), 255, np.uint8)
        columns = [(0, x, x + 100) for x in range(0, 720, 120)]
        choices = [byz_scan.STEP_TO_ID[c] for c in ((0,), 'non_note', (0,), (0,), 'non_note', (0,))]
        row = dict(y0=15, y1=95)
        for x in (120, 480):
            image[36:46, x + 5:x + 92] = 0
            image[18:46, x + 5:x + 13] = 0
            image[52:65, x:x + 100] = 0
        self.assertTrue(byz_tempo.accented_ison(image, row, 120, 220))
        tempo = dict(text='𝂟', top=5)
        self.assertTrue(byz_tempo.opening_ison(image, dict(row, y1=65), 120, 220, [tempo]))
        self.assertFalse(byz_tempo.opening_ison(image, row, 120, 220, []))
        self.assertEqual(byz_scan._accented_isons(image, [row], columns, choices, {}, []), {1, 4})
        self.assertFalse(byz_scan._accented_isons(image, [row], columns, choices, {1: ('snap', 30)}, []))
        image[52:65, 480:580] = 255
        self.assertFalse(byz_scan._accented_isons(image, [row], columns, choices, {}, []))

    def test_bold_drone_label_and_fthora_do_not_change_pitch_evidence(self):
        crops = np.zeros((3, 48, 48), np.float32)
        crops[:, 2:9, 21:37] = 1
        crops[0, 16:21, 22:35] = 1
        crops[0, 25:30, 6:42] = 1
        crops[1:, 19:30, 6:42] = 1
        crops[1, 34:44, 28:37] = 1
        crops[1, 36:41, 30:35] = 0
        crops[2, 35:38, 23:26] = crops[2, 35:38, 30:33] = 1
        source = crops.copy()
        ids = byz_scan.TIME_TO_ID
        basis = np.eye(len(ids))
        times = basis[[ids['none'], ids['dipli'], ids['dipli']]]
        predicted = basis[[ids['klasma'], ids['none']]]
        with patch.object(byz_scan, '_predict_cnn', return_value=(None, predicted, None)) as classifier:
            byz_scan._check_durations(crops, times, {})
        checked, _ = classifier.call_args.args
        self.assertEqual(len(checked), 2)
        self.assertFalse(checked[0, :10].any())
        self.assertFalse(checked[1, 34:].any())
        np.testing.assert_array_equal(crops, source)
        np.testing.assert_array_equal(times.argmax(axis=1), [ids['klasma'], ids['none'], ids['dipli']])

    def test_weak_duration_evidence_keeps_the_original_beat(self):
        crop = np.zeros((1, 48, 48), np.float32)
        crop[0, 2:9, 21:37] = crop[0, 16:21, 22:35] = crop[0, 25:30, 6:42] = 1
        ids = byz_scan.TIME_TO_ID
        times = np.eye(len(ids))[[ids['none']]]
        weak = np.zeros_like(times)
        weak[0, ids['klasma']] = 0.7
        weak[0, ids['none']] = 0.3
        with patch.object(byz_scan, '_predict_cnn', return_value=(None, weak, None)):
            byz_scan._check_durations(crop, times, {})
        self.assertEqual(times[0, ids['none']], 1)
