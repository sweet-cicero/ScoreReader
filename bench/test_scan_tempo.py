"""Check handwritten tempo instructions near the top staff line."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader.scan_tempo import before_beat, changes, restore_words


class TempoTest(unittest.TestCase):
    def test_two_lines_of_pencil_above_a_tempo_change(self):
        from scorereader.expression import normalize
        from scorereader.scan_tempo import _a_bit_faster

        grey = np.full((150, 320), 255, np.uint8)

        def stroke(points):
            cv2.polylines(grey, [np.int32(points)], False, 190, 3)

        stroke([(60, 63), (70, 30), (82, 62)])
        stroke([(64, 54), (85, 53)])
        stroke([(107, 30), (109, 59), (115, 47), (117, 58), (121, 60), (124, 54)])
        stroke([(133, 42), (134, 58), (140, 52)])
        stroke([(130, 50), (143, 48)])
        stroke([(116, 83), (111, 76), (104, 84), (104, 105)])
        stroke([(97, 99), (116, 95), (119, 103), (129, 107), (137, 93), (146, 105),
                (155, 96), (165, 88), (160, 100), (174, 105), (181, 91), (190, 89)])
        self.assertIsNone(_a_bit_faster(grey, 20, 100, 200, 0))
        stroke([(148, 82), (151, 109)])
        stroke([(141, 92), (156, 91)])
        mark = _a_bit_faster(grey, 20, 100, 200, 0)
        self.assertEqual((mark['mark'], mark['text']), ('a-bit-faster', 'A bit faster'))
        self.assertEqual(normalize(mark['text']), mark['mark'])
        self.assertLess(mark['target_x'], mark['x'])
        grey[:68, :90] = 255
        self.assertIsNone(_a_bit_faster(grey, 20, 100, 200, 0))

    @patch('scorereader.ocr._line')
    def test_watch_tempo_before_the_bass_entry(self, read):
        from scorereader.expression import normalize
        from scorereader.scan_tempo import _watch_tempo

        grey = np.full((140, 850), 255, np.uint8)
        for x, y, w, h in ((31, 50, 32, 42), (71, 61, 19, 26), (95, 49, 16, 39),
                           (124, 63, 19, 24), (149, 50, 24, 42), (196, 47, 42, 39),
                           (249, 64, 35, 24), (314, 64, 23, 17), (399, 32, 17, 52),
                           (427, 62, 19, 25), (478, 49, 19, 32), (533, 63, 19, 25),
                           (557, 63, 18, 25), (583, 63, 20, 24), (609, 56, 21, 38)):
            grey[y:y+h, x:x+w] = 126
        self.assertIsNone(_watch_tempo(grey, 20, 100, 200, 1))
        read.assert_not_called()
        grey[56:63, 347:368] = 126
        for text in ("Watch tempo - don't rush", 'Wat ch Yempe= dont vush', "Watch tempo - don't sing"):
            read.return_value = [(text, 0, 600, 66)]
            mark = _watch_tempo(grey, 20, 100, 200, 1)
            if text.endswith('sing'):
                self.assertIsNone(mark)
            else:
                self.assertEqual((mark['staff'], mark['target_x']), (1, 131))
                self.assertEqual(mark['text'], "Watch tempo - don't rush")
                self.assertEqual(normalize(mark['text']), 'watch-tempo')

    def test_navigation_period_outside_the_ocr_box(self):
        ink = np.zeros((60, 120), np.uint8)
        cv2.ellipse(ink, (54, 26), (15, 17), 0, 35, 325, 1, 4)
        cv2.circle(ink, (30, 42), 4, 1, -1)
        for text in ('D.C', 'D.S'):
            word = dict(text=text, top=7, bottom=48, x0=1, x1=71)
            restore_words(ink, [word])
            self.assertEqual(word['text'], text)
            printed = ink.copy()
            cv2.circle(printed, (78, 42), 4, 1, -1)
            restore_words(printed, [word])
            self.assertEqual(word['text'], text + '.')
            restore_words(printed, [word])
            self.assertEqual(word['text'], text + '.')

    def test_final_period_after_a_clipped_navigation_letter(self):
        ink = np.zeros((80, 140), np.uint8)
        cv2.ellipse(ink, (82, 36), (16, 17), 0, 35, 325, 1, 4)
        word = dict(text='D.C', top=16, bottom=56, x0=10, x1=81)
        restore_words(ink, [word])
        self.assertEqual(word['text'], 'D.C')
        cv2.circle(ink, (106, 51), 3, 1, -1)
        restore_words(ink, [word])
        self.assertEqual(word['text'], 'D.C.')
        ink[:, 60:100] = 0
        partial = dict(word, text='D.C')
        restore_words(ink, [partial])
        self.assertEqual(partial['text'], 'D.C')

    def test_period_at_the_baseline(self):
        ink = np.zeros((60, 110), np.uint8)
        cv2.line(ink, (60, 10), (60, 43), 1, 5)
        cv2.circle(ink, (74, 42), 4, 1, -1)
        for text, right in [('rit,', 79), ('ritard', 64)]:
            word = dict(text=text, top=8, bottom=50, x0=2, x1=right)
            restore_words(ink, [word])
            self.assertEqual(word['text'], text.rstrip(',') + '.')
        cv2.line(ink, (74, 42), (71, 51), 1, 3)
        word = dict(text='rit,', top=8, bottom=55, x0=2, x1=79)
        restore_words(ink, [word])
        self.assertEqual(word['text'], 'rit,')

    def test_cursive_rit_with_joined_and_separate_letters(self):
        staff = dict(x0=10, x1=250, rows=[100, 126, 152, 178, 204], thick=5)
        for joined in (False, True):
            ink = np.zeros((240, 280), np.uint8)
            cv2.polylines(ink, [np.array([[68, 80], [80, 66], [85, 74], [94, 75], [100, 68]])], False, 1, 4)
            cv2.circle(ink, (108, 55), 3, 1, -1)
            cv2.line(ink, (119, 54), (112, 78), 1, 5)
            cv2.line(ink, (107, 66), (126, 66), 1, 4)
            cv2.circle(ink, (133, 76), 3, 1, -1)
            if joined:
                cv2.line(ink, (98, 73), (114, 73), 1, 4)
                cv2.line(ink, (126, 66), (133, 76), 1, 4)
            mark, = changes(ink, [staff])
            self.assertEqual((mark['mark'], mark['text'], mark['staff']), ('ritardando', 'rit.', 0))
            self.assertAlmostEqual(mark['target_x'], 101, delta=2)
            self.assertFalse(list(changes(ink, [dict(staff, thick=2)])))
            if not joined:
                no_period = ink.copy()
                no_period[:, 130:] = 0
                self.assertFalse(list(changes(no_period, [staff])))
            ink[52:59, 105:112] = 0
            self.assertFalse(list(changes(ink, [staff])))

    def test_pencil_rit_in_small_capitals(self):
        staff = dict(x0=5, x1=360, rows=[160, 184, 208, 232, 256], thick=4)
        for case in ('rit', 'no leg', 'no period', 'no bar', 'no I', 'low bar', 'extra letter'):
            with self.subTest(case=case):
                grey = np.full((300, 380), 255, np.uint8)
                cv2.line(grey, (83, 109), (86, 154), 100, 5)
                shoulder = [(85, 114), (96, 99), (114, 94), (127, 98), (128, 112), (110, 130), (90, 134)]
                cv2.polylines(grey, [np.int32(shoulder)], False, 130, 5)
                if case != 'no leg':
                    cv2.line(grey, (104, 132), (126, 154), 140, 4)
                if case != 'no I':
                    cv2.line(grey, (163, 134), (163, 151), 185, 4)
                if case != 'no bar':
                    y = 148 if case == 'low bar' else 134
                    cv2.line(grey, (188, y), (212, y), 222, 3)
                cv2.line(grey, (201, 134), (201, 153), 237, 3)
                if case != 'no period':
                    cv2.circle(grey, (238, 148), 6, 135, -1)
                if case == 'extra letter':
                    cv2.line(grey, (177, 134), (177, 152), 185, 5)
                results = list(changes((grey < 100).astype(np.uint8), [staff], grey=grey))
                if case == 'rit':
                    mark, = results
                    self.assertEqual((mark['mark'], mark['text']), ('ritardando', 'RIT.'))
                    self.assertAlmostEqual(mark['target_x'], 80, delta=2)
                else:
                    self.assertFalse(results)

    def test_large_rit_above_an_ison_letter(self):
        staff = dict(x0=5, x1=260, rows=[140, 156, 172, 188, 204], thick=4)
        for case in ('rit', 'no crossbar', 'no period', 'no dot', 'no shoulder', 'low period'):
            with self.subTest(case=case):
                ink = np.zeros((240, 280), np.uint8)
                cv2.line(ink, (113, 48), (114, 84), 1, 6)
                if case != 'no crossbar':
                    cv2.line(ink, (105, 60), (124, 60), 1, 5)
                if case != 'no dot':
                    cv2.circle(ink, (99, 51), 4, 1, -1)
                if case != 'no period':
                    cv2.circle(ink, (138, 105 if case == 'low period' else 79), 4, 1, -1)
                if case != 'no shoulder':
                    cv2.line(ink, (68, 55), (72, 82), 1, 6)
                    cv2.polylines(ink, [np.int32([(69, 65), (78, 59), (93, 60),
                                                 (90, 77), (100, 72)])], False, 1, 6)
                cv2.ellipse(ink, (75, 108), (10, 9), 0, 0, 360, 1, 5)
                from scorereader.expression import _text_ink
                marks = list(changes(_text_ink(ink, 16), [staff], source_ink=ink))
                if case == 'rit':
                    self.assertEqual([m['text'] for m in marks], ['rit.'])
                    self.assertAlmostEqual(marks[0]['target_x'], 104, delta=3)
                else:
                    self.assertFalse(marks)

    def test_rising_tempo(self):
        words = [dict(text='Sken', x0=20, x1=85, top=45, bottom=80),
                 dict(text='Fast', x0=95, x1=160, top=25, bottom=60)]
        ink = np.zeros((120, 190), np.uint8)
        with patch('scorereader.ocr._line', return_value=[('Sing',), ('fast',)]):
            restore_words(ink, words)
            self.assertEqual(words[0]['text'], 'Sken')
        with patch('scorereader.ocr._line', return_value=[('Stay',), ('fust',)]):
            restore_words(ink, words)
            self.assertEqual([w['text'] for w in words], ['stay', 'fast'])
            self.assertEqual(words[0]['bottom'], words[1]['bottom'])

    def test_italic_expression(self):
        from scorereader.expression import vector

        ink = np.zeros((120, 260), np.uint8)
        staves = [dict(x0=10, x1=255, rows=[80, 90, 100, 110, 120])]
        for damaged, label in [('leggtera con moto', 'leggiera con moto'), ('Sostenulo', 'sostenuto'),
                               ('Very quietly', 'Very quietly'), ('Flowingly', 'Flowingly')]:
            words = [dict(text=t, top=40, bottom=56, x0=20 + 65 * i, x1=80 + 65 * i)
                     for i, t in enumerate(damaged.split())]
            retry = [(t, 0, 0, 80) for t in label.split()]
            with patch('scorereader.ocr._line', return_value=retry):
                restore_words(ink, words)
            mark, = vector(words, staves)
            self.assertEqual(mark['text'], label)

    def test_retry_short_instruction(self):
        ink = np.zeros((80, 260), np.uint8)
        for first, retry, expected in [
                ('Laxgo', 'Largo', 'Largo'),
                ('Last time!', 'time:', 'Last time:'),
                ('Last time!', 'time!', 'Last time!'),
                ('First time!', 'time:', 'First time!'),
                ('leggiera con molo', 'leggiera con moto', 'leggiera con moto'),
                ('leggiera con molo', 'leggiero con moto', 'leggiera con molo')]:
            words = [dict(text=t, top=20, bottom=44, x0=15 + 70 * i, x1=78 + 70 * i)
                     for i, t in enumerate(first.split())]
            with patch('scorereader.ocr._line', return_value=[(t, 0, 0, 90) for t in retry.split()]):
                restore_words(ink, words)
            self.assertEqual(' '.join(w['text'] for w in words), expected)

    def test_clipped_tempo_requires_closing_parenthesis(self):
        from scorereader.expression import normalize

        ink = np.zeros((70, 220), np.uint8)
        word = dict(text='(bronder', top=12, bottom=50, x0=20, x1=160)
        with patch('scorereader.ocr._line', return_value=[(t, 0, 0, 75) for t in ('(', 'broaden', ')')]):
            restore_words(ink, [word])
            self.assertEqual(word['text'], '(bronder')
            cv2.ellipse(ink, (170, 31), (10, 17), 0, -90, 90, 1, 2)
            restore_words(ink, [word])
        self.assertEqual(word['text'], '(broaden)')
        self.assertGreater(word['x1'], 175)
        self.assertEqual(normalize(word['text']), 'broaden')

    def test_tempo_spacing(self):
        ink = np.zeros((32, 180), np.uint8)
        words = [dict(text='atempo', top=0, bottom=24, x0=0, x1=100)]
        ink[4:24, :12] = ink[4:24, 14:100] = 1
        restore_words(ink, words)
        self.assertEqual(words[0]['text'], 'atempo')
        ink[:, 14:22] = 0
        restore_words(ink, words)
        self.assertEqual(words[0]['text'], 'a tempo')

    def test_missing_conjunction(self):
        ink = np.zeros((40, 300), np.uint8)
        words = [dict(text=t, x0=x, x1=x + w, top=0, bottom=30)
                 for t, x, w in [('Vivace', 0, 80), ('leggiero', 127, 70), ('possibile', 210, 86)]]
        for x in (69, 102):
            cv2.circle(ink, (x, 18), 8, 1, 3)
            cv2.line(ink, (x - 8, 19), (x + 8, 19), 1, 2)
        restore_words(ink, words)
        self.assertEqual(words[-1]['text'], 'e')
        restore_words(ink, words)
        self.assertEqual(len(words), 4)

    def test_light_pencil_over_a_slur(self):
        staff = dict(x0=5, x1=310, rows=[220, 250, 280, 310, 340])
        grey = np.full((360, 316), 255, np.uint8)
        cv2.line(grey, (0, 145), (315, 145), 0, 6)
        for path in [[(70, 143), (71, 99), (87, 84), (94, 90), (94, 106), (72, 123),
                      (96, 128), (111, 120), (117, 112), (118, 98)],
                     [(117, 112), (127, 119)], [(132, 102), (174, 79)], [(146, 96), (153, 133)]]:
            cv2.polylines(grey, [np.int32(path)], False, 145, 3)
        ink = (grey < 90).astype('uint8')
        self.assertFalse(list(changes(ink, [staff], grey=grey)))
        cv2.line(grey, (125, 83), (125, 90), 150, 4)
        mark, = changes(ink, [staff], grey=grey)
        self.assertEqual((mark['mark'], mark['text']), ('ritardando', 'Rit'))
        grey[96:138, 140:168] = 255
        self.assertFalse(list(changes(ink, [staff], grey=grey)))

    def test_italic_rit_with_a_low_dot_and_short_t(self):
        staff = dict(x0=10, x1=210, rows=[90, 110, 130, 150, 170])
        ink = np.zeros((240, 220), np.uint8)
        ink[47:52, 40:67] = ink[48:69, 40:47] = ink[48:69, 60:67] = 1
        ink[43:69, 70:77] = ink[48:52, 68:80] = 1
        self.assertFalse(list(changes(ink, [staff])))
        ink[41:45, 61:69] = 1
        mark, = changes(ink, [staff])
        self.assertEqual((mark['mark'], mark['text']), ('ritardando', 'rit'))

    def test_italic_rit_with_all_three_letters_connected(self):
        staff = dict(x0=10, x1=210, rows=[90, 110, 130, 150, 170])
        ink = np.zeros((240, 220), np.uint8)
        ink[47:52, 40:69] = ink[48:69, 40:47] = ink[48:69, 60:67] = 1
        ink[43:69, 73:79] = ink[48:52, 70:82] = ink[64:68, 64:74] = 1
        ink[63:69, 84:90] = 1
        self.assertFalse(list(changes(ink, [staff])))
        ink[40:45, 64:69] = 1
        mark, = changes(ink, [staff])
        self.assertEqual((mark['mark'], mark['text']), ('ritardando', 'rit.'))
        ink[:, 84:] = 0
        self.assertFalse(list(changes(ink, [staff])))

    def test_joined_italic_ri(self):
        staff = dict(x0=10, x1=210, rows=[90, 110, 130, 150, 170])
        ink = np.zeros((240, 220), np.uint8)
        for top in (50, 186):
            ink[top + 9:top + 13, 40:63] = 1
            ink[top + 12:top + 27, 40:45] = 1
            ink[top + 12:top + 27, 58:63] = 1
            ink[top + 1:top + 27, 68:73] = 1
            ink[top + 9:top + 13, 66:76] = 1
        self.assertFalse(list(changes(ink, [staff])))
        ink[50:54, 61:65] = ink[186:190, 61:65] = 1
        ink[208:213, 78:83] = 1
        result = list(changes(ink, [staff]))
        self.assertEqual([m['text'] for m in result], ['rit', 'rit.'])
        self.assertEqual([m['staff'] for m in result], [0, 0])

    def test_fraction_after_a_tempo_in_heavy_capitals(self):
        staff = dict(rows=[100, 120, 140, 160, 180], x0=40, x1=560, thick=4)
        ink = np.zeros((240, 590), np.uint8)
        for x in [40, 65, 90, 115, 140, 165, 212, 237]:
            ink[48:83, x:x + 18] = 1
        ink[47:65, 264:274] = 1
        cv2.line(ink, (294, 46), (275, 87), 1, 9)
        ink[61:88, 298:319] = 1
        replies = [[('SLOWER', 0, 125, 90), ('BY', 172, 215, 88)], [('by', 0, 43, 91)], [('3', 0, 21, 94)]]
        with patch('scorereader.ocr._line', side_effect=replies):
            mark, = changes(ink, [staff], read_words=True, grey=255 - 255 * ink)
        self.assertEqual((mark['mark'], mark['text'], mark['staff']), ('slower', 'SLOWER BY 1/3', 0))
        self.assertLess(mark['target_x'], 60)
        with patch('scorereader.ocr._line', side_effect=[*replies[:2], []]):
            self.assertEqual(list(changes(ink, [staff], read_words=True, grey=255 - 255 * ink)), [])
        ink[:, 264:274] = 0
        self.assertEqual(list(changes(ink, [staff], read_words=True, grey=255 - 255 * ink)), [])

    def test_tempo_over_a_clef(self):
        ink = np.zeros((160, 240), np.uint8)
        staff = dict(x0=10, x1=225, rows=[100, 120, 140, 160, 180])
        ink[65:101, 35:47] = 1
        for x in range(54, 150, 16):
            ink[53:75, x:x + 11] = 1
        self.assertFalse(list(changes(ink, [staff])))
        with patch('scorereader.ocr._line', return_value=[('Slowly', 0, 90, 95)]):
            mark, = changes(ink, [staff], read_words=True)
            self.assertEqual((mark['text'], mark['staff']), ('Slowly', 0))
        with patch('scorereader.ocr._line', return_value=[('Choir', 0, 90, 95)]):
            self.assertFalse(list(changes(ink, [staff], read_words=True)))

    def test_tempo_letters_touch_the_top_line_after_the_clef(self):
        ink = np.zeros((160, 240), np.uint8)
        staff = dict(x0=10, x1=225, rows=[100, 120, 140, 160, 180])
        ink[48:102, 35:47] = 1
        for x in range(62, 174, 16):
            ink[69:100, x:x + 10] = 1
        with patch('scorereader.ocr._line', return_value=[('Quickly', 0, 90, 92)]):
            mark, = changes(ink, [staff], read_words=True)
            self.assertEqual((mark['mark'], mark['staff'], mark['box'][:2]), ('quickly', 0, [62, 69]))
            ink[:, 35:47] = 0
            self.assertFalse(list(changes(ink, [staff], read_words=True)))

    def test_tempo_capital_touches_a_dynamic_below_the_word(self):
        ink = np.zeros((280, 360), np.uint8)
        staff = dict(x0=10, x1=345, rows=[180, 200, 220, 240, 260])
        ink[80:116, 155:175] = 1
        ink[108:115, 121:156] = 1
        ink[115:178, 116:124] = 1
        for x in (179, 199, 219, 239, 259):
            ink[90:116, x:x + 16] = 1
        dynamic = dict(mark='mf', x=125, y=143)
        with patch('scorereader.ocr._line', return_value=[('Slower', 0, 108, 92)]):
            mark, = changes(ink, [staff], [dynamic], read_words=True)
            self.assertEqual((mark['mark'], mark['staff']), ('slower', 0))
            self.assertLessEqual(mark['box'][0], 155)
            self.assertEqual(mark['box'][3], 116)
            self.assertFalse(list(changes(ink, [staff], read_words=True)))
            self.assertFalse(list(changes(ink, [staff], [dict(dynamic, x=15)], read_words=True)))

    def test_rit_at_the_staff_line(self):
        ink = np.zeros((140, 220), np.uint8)
        staff = dict(x0=10, x1=210, rows=[90, 110, 130, 150, 170])
        cv2.line(ink, (10, 90), (210, 90), 1, 2)
        cv2.line(ink, (64, 68), (64, 88), 1, 3)
        cv2.line(ink, (64, 70), (74, 68), 1, 3)
        cv2.line(ink, (82, 74), (82, 84), 1, 3)
        cv2.circle(ink, (82, 64), 3, 1, -1)
        cv2.line(ink, (100, 60), (100, 84), 1, 3)
        cv2.circle(ink, (115, 80), 3, 1, -1)
        self.assertFalse(list(changes(ink, [staff])))
        cv2.line(ink, (92, 72), (108, 72), 1, 3)
        mark, = changes(ink, [staff])
        self.assertEqual((mark['mark'], mark['text'], mark['staff']), ('ritardando', 'rit.', 0))
        ink[:, 111:] = 0
        self.assertFalse(list(changes(ink, [staff])))

    def test_rit_with_a_tall_capital_and_narrow_cross(self):
        ink = np.zeros((160, 250), np.uint8)
        staff = dict(x0=10, x1=235, rows=[125, 155, 185, 215, 245])
        cv2.rectangle(ink, (40, 45), (48, 98), 1, -1)
        cv2.ellipse(ink, (59, 58), (17, 12), 0, 0, 360, 1, 4)
        cv2.line(ink, (52, 70), (77, 96), 1, 5)
        cv2.rectangle(ink, (83, 80), (90, 97), 1, -1)
        cv2.rectangle(ink, (104, 59), (108, 98), 1, -1)
        cv2.rectangle(ink, (97, 73), (115, 78), 1, -1)
        cv2.rectangle(ink, (124, 90), (130, 97), 1, -1)
        mark, = changes(ink, [staff])
        self.assertEqual(mark['text'], 'Rit.')
        ink[:, 123:] = 0
        self.assertFalse(list(changes(ink, [staff])))

    def test_parentheses_touch_the_r_and_the_staff(self):
        ink = np.zeros((140, 220), np.uint8)
        staff = dict(x0=10, x1=210, rows=[96, 120, 144, 168, 192])
        cv2.ellipse(ink, (59, 74), (12, 17), 0, 90, 260, 1, 3)
        cv2.line(ink, (60, 66), (60, 90), 1, 3)
        cv2.line(ink, (60, 72), (76, 66), 1, 3)
        cv2.rectangle(ink, (84, 72), (89, 86), 1, -1)
        cv2.rectangle(ink, (80, 83), (95, 86), 1, -1)
        cv2.circle(ink, (86, 63), 2, 1, -1)
        cv2.rectangle(ink, (105, 58), (110, 86), 1, -1)
        cv2.rectangle(ink, (99, 67), (116, 72), 1, -1)
        cv2.rectangle(ink, (122, 79), (127, 85), 1, -1)
        cv2.ellipse(ink, (134, 74), (10, 18), 0, -90, 90, 1, 3)
        mark, = changes(ink, [staff])
        self.assertEqual(mark['text'], '(rit.)')
        ink[:, 132:] = 0
        mark, = changes(ink, [staff])
        self.assertEqual(mark['text'], 'rit.')

    def test_joined_ri_before_dim(self):
        ink = np.zeros((100, 300), np.uint8)
        staff = dict(x0=10, x1=290, rows=[90, 110, 130, 150, 170])
        dim = dict(mark='dim.', x=245, y=60)
        for a, b in [((50, 42), (50, 70)), ((50, 42), (74, 42)), ((74, 42), (74, 70)),
                     ((50, 56), (74, 56)), ((58, 56), (65, 70)), ((90, 46), (90, 66)),
                     ((82, 56), (98, 56))]:
            cv2.line(ink, a, b, 1, 3)
        self.assertFalse(list(changes(ink, [staff])))
        mark, = changes(ink, [staff], [dim])
        self.assertEqual((mark['mark'], mark['text']), ('ritardando', 'Rit'))
        ink[60:, 71:78] = 0
        self.assertFalse(list(changes(ink, [staff], [dim])))

    def test_abbreviated_allegro_before_a_beat(self):
        ink = np.zeros((150, 360), np.uint8)
        ink[50:92, 75:108] = ink[50:94, 116:126] = ink[53:93, 134:144] = 1
        ink[58:70, 84:99] = ink[76:92, 85:98] = 0
        ink[49:74, 151:177] = 1
        ink[55:63, 158:166] = 0
        beat = dict(box=[225, 45, 335, 78], staff=0, target_x=225)
        mark = before_beat(ink, beat, [])
        self.assertEqual((mark['mark'], mark['text']), ('allegro', 'Allᵒ'))
        self.assertEqual((beat['target_x'], mark['target_x']), (75, 75))
        self.assertIsNone(before_beat(ink, beat, [mark]))
        ink[55:63, 158:166] = 1
        with patch('scorereader.ocr._line', return_value=[]):
            self.assertIsNone(before_beat(ink, beat, []))

    def test_tempo_words_touch_the_metronome_crop(self):
        ink = np.zeros((120, 350), np.uint8)
        for x in range(35, 180, 16):
            cv2.rectangle(ink, (x, 50), (x + 8, 70), 1, -1)
        beat = dict(box=[200, 49, 300, 70], target_x=35, staff=0)
        with patch('scorereader.ocr._line', return_value=[('Not',), ('too',), ('slowly.',)]) as read:
            mark = before_beat(ink, beat, [])
            self.assertEqual((mark['mark'], mark['text'], mark['target_x']), ('not-too-slowly', 'Not too slowly.', 35))
            self.assertIsNone(before_beat(ink, beat, [mark]))
            read.assert_called_once()
        with patch('scorereader.ocr._line', return_value=[('Choir',)]):
            self.assertIsNone(before_beat(ink, beat, []))
