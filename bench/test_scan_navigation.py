"""Check navigation beside the music and between verses."""
import unittest
from unittest.mock import patch

import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import expression, markings, scan_navigation


class MarginalNavigationTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((470, 940), 255, np.uint8)
        self.staff = dict(rows=[80, 90, 100, 110, 120], x0=20, x1=520, space=10)

    def test_parenthesized_return_under_the_blank_end_of_each_staff(self):
        word = dict(text='(Refrain)', x0=295, x1=375, top=127, bottom=142)
        staff = dict(self.staff, number=1)
        self.grey[80:121, 237:239] = 0
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [staff], [word])), [])
        self.grey[80:121, 243:245] = 0
        cue, = scan_navigation.refrain_headings(self.grey, [staff], [word])
        self.assertEqual((cue['text'], cue['target_x'], cue['placement']), ('(Refrain)', 520, 'below'))
        self.assertTrue(cue['final_release'])
        notes = [dict(x=205 + 2 * v, onset=0, length=1, voice=v, step='D', midi=74 - 12 * v,
                      alter=0, octave=5 - v) for v in (1, 2)]
        bars = [dict(notes=notes, clef='G', key=0, system=0)]
        mark, = markings.attach([dict(staff, system=0)], {0: bars}, [cue])
        self.assertEqual((mark['onset'], mark['voice']), (1, 1))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})
        self.grey[80:121, 410:412] = 0
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [staff], [word])), [])

    def test_refrain_after_a_double_bar(self):
        word = dict(text='Refrain', x0=291, x1=358, top=39, bottom=54)
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], [word])), [])
        staff = dict(self.staff, double_barlines=[289])
        cue, = scan_navigation.refrain_headings(self.grey, [staff], [word])
        self.assertEqual((cue['text'], cue['target_x'], cue['placement']), ('Refrain', 324.5, 'above'))
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [staff],
                         [dict(word, text='Final', x0=240, x1=286), word])), [])
        opening = dict(word, text='(Refrain)', x0=103, x1=188)
        caption, = scan_navigation.refrain_headings(self.grey, [staff], [opening])
        self.assertEqual((caption['text'], caption['target_x']), ('(Refrain)', 20))

    @patch('scorereader.ocr._line', return_value=[('REFRAIN:', 3, 75, 85)])
    def test_recover_a_colon_after_the_refrain_heading(self, read):
        word = dict(text='REFRAIN', x0=94, x1=164, top=44, bottom=57)
        for y in (48, 54):
            self.grey[y:y + 2, 168:170] = 0
        caption, = scan_navigation.refrain_headings(self.grey, [self.staff], [word])
        self.assertEqual(caption['text'], 'REFRAIN:')
        read.assert_called_once()

    @patch('scorereader.ocr.available', return_value=True)
    @patch('scorereader.ocr._line', return_value=[('Refrain:', 3, 90, 91)])
    def test_confirm_the_full_heading_before_the_margin_cut(self, read, available):
        staff = dict(space=12, left=172, lines=[[(172, 145)]])
        for i in range(7):
            self.grey[100:118, 113 + 15 * i:121 + 15 * i] = 0
        cue = scan_navigation.margin_refrain(self.grey, staff)
        self.assertEqual((cue['text'], cue['target_x']), ('Refrain:', 172))
        read.return_value = [('rain:', 4, 60, 94)]
        self.assertIsNone(scan_navigation.margin_refrain(self.grey, staff))
        self.grey[:, :167] = 255
        self.assertIsNone(scan_navigation.margin_refrain(self.grey, staff))
        self.assertEqual(read.call_count, 2)

    @patch('scorereader.ocr.available', return_value=True)
    @patch('scorereader.ocr._line', return_value=[('Refrain', 5, 54, 86)])
    def test_compact_refrain_with_only_the_initial_in_the_margin(self, read, available):
        staff = dict(space=12, left=32, lines=[[(32, 134)]])
        for i in range(7):
            self.grey[80:93, 18 + 7 * i:22 + 7 * i] = 0
        self.grey[70:105, 120:140] = 0
        cue = scan_navigation.margin_refrain(self.grey, staff)
        self.assertEqual((cue['text'], cue['x'], cue['target_x']), ('Refrain', 41, 32))
        read.return_value = [('Retrain', 5, 54, 94)]
        self.assertIsNone(scan_navigation.margin_refrain(self.grey, staff))
        read.return_value = [('Refrain', 5, 54, 60)]
        self.assertIsNone(scan_navigation.margin_refrain(self.grey, staff))
        self.grey[:, :30] = 255
        self.assertIsNone(scan_navigation.margin_refrain(self.grey, staff))
        self.assertEqual(read.call_count, 5)

    @patch('scorereader.ocr._line', side_effect=OSError)
    def test_ignore_an_unconfirmed_suffix_if_ocr_stops(self, read):
        words = [dict(text='REFRAIN:', x0=24, x1=92, top=34, bottom=49),
                 dict(text='(CHOR)', x0=99, x1=165, top=34, bottom=49)]
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], words)), [])
        read.assert_called_once()

    def test_read_a_refrain_heading_at_the_first_beat(self):
        words = [dict(text='Refrain', x0=24, x1=92, top=34, bottom=49),
                 dict(text='2:', x0=99, x1=114, top=34, bottom=49)]
        cue, = scan_navigation.refrain_headings(self.grey, [self.staff], words)
        self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('refrain', 'Refrain 2:', 20))
        self.assertEqual(expression.normalize(cue['text'], direction=True), 'refrain')
        # The two voices start together. The lower notehead is slightly farther left.
        notes = [dict(x=x - v, onset=i, length=1, voice=v, step='D', midi=74 - 12 * v, alter=0, octave=5 - v)
                 for i, x in enumerate((42, 78)) for v in (1, 2)]
        bars = [dict(notes=notes, clef='G', key=0, system=0)]
        mark, = markings.attach([dict(self.staff, system=0)], {0: bars}, [cue])
        self.assertEqual((mark['onset'], mark['voice'], mark['placement']), (0, 1, 'above'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_refrain_in_an_empty_measure(self):
        staff = dict(self.staff, double_barlines=[204, 346], system=0)
        word = dict(text='Refrain', x0=226, x1=308, top=158, bottom=176)
        cue, = scan_navigation.refrain_headings(self.grey, [staff], [word])
        self.assertEqual((cue['placement'], cue['target_x'], cue['after_note']), ('below', 204, True))
        bars = [dict(notes=[dict(x=x, onset=0, length=2, voice=1, step='D', midi=62, alter=0, octave=4)],
                     clef='G', key=0, system=0) for x in (145, 365)]
        mark, = markings.attach([staff], {0: bars}, [cue])
        self.assertEqual((mark['bar'], mark['onset'], mark['placement']), (0, 2, 'below'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})
        self.grey[80:120, 262:264] = 0
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [staff], [word])), [])

    def test_refrain_after_the_clef_or_the_last_note(self):
        word = dict(text='REFRAIN:', x0=102, x1=212, top=158, bottom=176)
        staff = dict(self.staff, double_barlines=[238])
        cue, = scan_navigation.refrain_headings(self.grey, [staff], [word])
        self.assertEqual((cue['target_x'], cue['before_note']), (238, True))
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], [word])), [])
        last = dict(word, x0=392, x1=502)
        self.grey[80:120, 370:372] = 0
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], [last])), [])
        self.grey[80:120, 376:378] = 0
        cue, = scan_navigation.refrain_headings(self.grey, [self.staff], [last])
        self.assertTrue(cue['after_note'])
        self.assertLess(cue['target_x'], last['x0'])

    def test_short_empty_system_with_only_a_refrain(self):
        prior = dict(self.staff, number=0, system=0)
        last = dict(self.staff, number=0, system=1, rows=[310, 320, 330, 340, 350], x1=244)
        word = dict(text='REFRAIN:', x0=108, x1=230, top=390, bottom=409)
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [last], [word])), [])
        cue, = scan_navigation.refrain_headings(self.grey, [prior, last], [word])
        self.assertEqual((cue['staff'], cue['target_x'], cue['final_release']), (0, 520, True))
        self.assertEqual((cue['x'], cue['y']), (169, 399.5))

    def test_centered_refrain_and_heading_over_an_opening_repeat(self):
        staff = dict(self.staff, rows=[130, 140, 150, 160, 170])
        word = dict(text='REFRAIN:', x0=211, x1=330, top=46, bottom=66)
        cue, = scan_navigation.refrain_headings(self.grey, [staff], [word])
        self.assertEqual((cue['target_x'], cue['text']), (20, 'REFRAIN:'))
        self.assertEqual(list(scan_navigation.refrain_headings(
            self.grey, [staff], [dict(word, x0=173, x1=292)])), [])
        other = dict(word, text='Verse', x0=36, x1=112)
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [staff], [other, word])), [])
        title = dict(text='(Refrain)', x0=77, x1=173, top=64, bottom=89)
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [staff], [title])), [])
        repeat = dict(staff, repeat_edges=[(80, 'repeat_forward')])
        cue, = scan_navigation.refrain_headings(self.grey, [repeat], [title])
        self.assertEqual(cue['text'], '(Refrain)')

    @patch('scorereader.ocr._line', return_value=[('Refrain', 2, 69, 90), ('2:', 78, 94, 92)])
    def test_recheck_a_numbered_heading_above_a_stem(self, read):
        title = dict(text='RefraIn', x0=48, x1=117, top=42, bottom=75)
        number = dict(title, text='2:', x0=124, x1=142)
        self.grey[42:58, 48:142:4] = 0
        self.grey[62:85, 63:65] = 0
        cue, = scan_navigation.refrain_headings(self.grey, [self.staff], [title, number])
        self.assertEqual((cue['text'], cue['target_x'], cue['box']), ('Refrain 2:', 20, [48, 42, 142, 58]))
        read.return_value = [('Verse', 2, 64, 88), ('2:', 72, 94, 92)]
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], [title, number])), [])

    def test_ode_and_refrain_numbers_share_a_heading(self):
        words = [dict(text=t, x0=l, x1=r, top=30, bottom=45)
                 for t, l, r in [('Ode', 24, 58), ('6', 63, 71), ('Refrain2-', 84, 162)]]
        self.grey[37:39, 75:81] = 0
        cue, = scan_navigation.refrain_headings(self.grey, [self.staff], words)
        self.assertEqual((cue['text'], cue['target_x']), ('Ode 6 - Refrain 2', 20))
        self.assertEqual(expression.normalize(cue['text'], direction=True), 'refrain')
        self.grey[:] = 255
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], words)), [])

    def test_ignore_a_refrain_in_lyrics_and_prose(self):
        word = dict(text='Refrain', x0=24, x1=92, top=34, bottom=49)
        for line in ([dict(word, top=136, bottom=151)], [dict(word, x0=105, x1=173)],
                     [word, dict(word, text='from', x0=99, x1=136)],
                     [dict(word, text='No', x0=2, x1=19), word]):
            self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], line)), [])
        self.assertEqual(expression.vector([word], [self.staff]), [])
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [dict(self.staff, number=1)], [word])), [])

    @patch('scorereader.ocr._line', return_value=[('REFRAIN:', 5, 65, 92), ('(CHOIR)', 78, 139, 86)])
    def test_confirm_the_singer_name_in_small_capitals(self, read):
        words = [dict(text='REFRAIN:', x0=24, x1=92, top=34, bottom=49),
                 dict(text='(CHOR)', x0=99, x1=165, top=34, bottom=49)]
        cue, = scan_navigation.refrain_headings(self.grey, [self.staff], words)
        self.assertEqual(cue['text'], 'REFRAIN: (CHOIR)')
        read.assert_called_once()
        read.return_value = [('REFRAIN:', 1, 70, 91)]
        self.assertEqual(list(scan_navigation.refrain_headings(self.grey, [self.staff], words)), [])

    def test_read_aloud_before_the_first_measure(self):
        from scorereader.music import direction_text

        def line(text, x, y):
            return [dict(text=t, x0=x + 36 * i, x1=x + 32 + 36 * i, top=y, bottom=y + 12)
                    for i, t in enumerate(text.split())]

        opening = line('READ: First response and', 38, 21)
        rest = line('the next response.', 74, 36)
        item, = expression.vector(opening + rest, [self.staff])
        self.assertEqual((item['mark'], item['staff'], item['target_x']), ('read-aloud', 0, 20))
        self.assertEqual(direction_text(item), 'READ: First response and the next response.')
        quoted = 'Read: "First response..."'
        item, = expression.vector(line(quoted, 122, 44), [self.staff])
        self.assertEqual(direction_text(item), quoted)
        self.assertEqual(expression.normalize(quoted, direction=True), 'read-aloud')
        self.assertIsNone(expression.normalize(quoted))
        for bad in (opening, opening + line('the next response.', 140, 36), line(quoted, 120, 142),
                    line('Read first response.', 32, 44), line('Read: "First response.', 32, 44),
                    line('Read: pages 1-3.', 32, 44)):
            self.assertEqual(expression.vector(bad, [self.staff]), [])

    def test_recover_a_spoken_heading_above_a_clef(self):
        words = [dict(text=t, x0=89 + 35 * i, x1=119 + 35 * i, top=38, bottom=54)
                 for i, t in enumerate('First and second response etc'.split())]
        text = 'READ: First and second response etc.'
        with patch.object(scan_navigation.ocr, '_line', return_value=[(text, 5, 238, 84)]) as line:
            item = scan_navigation.spoken_start(self.grey, [self.staff], words)
            self.assertEqual((item['mark'], item['text'], item['target_x']), ('read-aloud', text, 20))
            self.assertEqual(item['box'], [25, 38, 258, 54])
            line.reset_mock()
            self.assertIsNone(scan_navigation.spoken_start(self.grey, [self.staff], words[:-1]))
            self.assertIsNone(scan_navigation.spoken_start(self.grey, [self.staff],
                                                           [dict(w, top=128, bottom=144) for w in words]))
            line.assert_not_called()
        for invalid in (text.replace('READ:', 'SING:'), text.replace('second', 'third'), text[:-1]):
            with patch.object(scan_navigation.ocr, '_line', return_value=[(invalid, 4, 238, 84)]):
                self.assertIsNone(scan_navigation.spoken_start(self.grey, [self.staff], words))
        with patch.object(scan_navigation.ocr, '_line', side_effect=OSError):
            self.assertIsNone(scan_navigation.spoken_start(self.grey, [self.staff], words))

    def test_confirm_a_damaged_spoken_heading_with_two_line_readings(self):
        words = [dict(text=t, x0=89 + 35 * i, x1=119 + 35 * i, top=38, bottom=54)
                 for i, t in enumerate('First and second response in t.he lasl line cl.c'.split())]
        text = 'READ: First and second response in the last line etc.'
        for case in ('match', 'change', 'different words', 'missing word', 'no repeat'):
            with self.subTest(case=case):
                first = text
                if case == 'different words':
                    first = text.replace('second', 'third')
                if case == 'missing word':
                    first = text.replace('last ', '')
                second = first if case != 'change' else text.replace('last', 'last two')
                calls = [[(first, 5, 338, 84)], [(second, 5, 338, 79)] if case != 'no repeat' else OSError()]
                with patch.object(scan_navigation.ocr, '_line', side_effect=calls) as line:
                    item = scan_navigation.spoken_start(self.grey, [self.staff], words)
                    if case == 'match':
                        self.assertIsNotNone(item)
                        self.assertEqual((item['mark'], item['text'], item['target_x']), ('read-aloud', text, 20))
                        self.assertEqual(line.call_count, 2)
                        self.assertNotEqual(*(call.args[0].shape for call in line.call_args_list))
                    else:
                        self.assertIsNone(item)

    def test_return_to_opening_words_at_final_bar(self):
        from scorereader.music import direction_text

        staff = dict(self.staff, rows=[300, 310, 320, 330, 340])
        prior = dict(self.staff, repeat_edges=[(95, 'repeat_forward'), (432, 'repeat_backward')])
        words = [dict(text='O', top=136, bottom=151, x0=111, x1=122),
                 dict(text='Lord,', top=135, bottom=151, x0=166, x1=214),
                 dict(text='O', top=270, bottom=289, x0=444, x1=457),
                 dict(text='Lord.', top=270, bottom=289, x0=465, x1=501)]
        for x in (499, 505, 511):
            self.grey[284:287, x:x + 3] = 0
        cue, = scan_navigation.read(self.grey, [prior, staff], 10, words)
        self.assertEqual((cue['mark'], cue['staff'], cue['target_x'], cue['after_note']), ('repeat', 1, 520, True))
        self.assertEqual(direction_text(cue), 'O Lord...')
        self.assertEqual(cue['box'], [444, 270, 514, 289])
        self.assertIsNone(expression.normalize('O Lord...'))
        self.assertEqual(expression.normalize('O Lord...', direction=True), 'repeat')
        self.assertEqual(expression.normalize('O Lord…', direction=True), 'repeat')
        self.assertIsNone(expression.normalize('O Lord.', direction=True))

    def test_return_needs_a_prior_repeat_a_matching_word_and_three_dots(self):
        prior = dict(self.staff, repeat_edges=[(105, 'repeat_forward'), (415, 'repeat_backward')])
        staff = dict(self.staff, rows=[300, 310, 320, 330, 340])
        start = dict(text='Ma', top=136, bottom=151, x0=111, x1=132)
        earlier = dict(text='Years!', top=135, bottom=149, x0=197, x1=243)
        cue = [dict(text='Many', top=270, bottom=289, x0=417, x1=452),
               dict(text='Years.', top=270, bottom=289, x0=458, x1=503)]
        for x in (501, 507, 513):
            self.grey[283:286, x:x + 3] = 0

        def check(head=prior, last=staff, opening=earlier, label=cue):
            return list(scan_navigation.read(self.grey, [head, last], 10, [start, opening, *label]))

        self.assertEqual(check()[0]['text'], 'Many Years...')
        self.assertFalse(check(head=self.staff))
        self.assertFalse(check(head=dict(prior, repeat_edges=[(105, 'repeat_forward')])))
        self.assertFalse(check(last=dict(staff, x1=700)))
        self.assertFalse(check(opening=dict(earlier, text='Mercy')))
        self.assertFalse(check(opening=dict(earlier, x0=10, x1=60)))
        self.assertFalse(check(label=[dict(w, top=345, bottom=364) for w in cue]))
        self.assertFalse(check(label=[cue[0], dict(cue[1], text='years.')]))
        self.assertFalse(check(label=[dict(cue[0], text='Long'), cue[1]]))
        self.grey[283:286, 513:516] = 255
        self.assertFalse(check())
        self.grey[266:269, 513:516] = 0
        self.assertFalse(check())

    def test_named_hymn_and_service_after_the_last_staff(self):
        from scorereader.music import direction_text

        def line(text, y):
            return [dict(text=w, x0=40 + 32 * i, x1=65 + 32 * i, top=y, bottom=y + 12)
                    for i, w in enumerate(text.split())]

        first = 'Now chant the "TRQPARION" in Tone 3 as in the'
        second = 'Choir Book. Conclude the service.'
        expected = 'Now chant the "TROPARION" in Tone 3 as in the ' + second
        words = line(first.replace(' 3', ''), 190) + line(second, 208)
        with patch.object(scan_navigation.ocr, '_line', side_effect=[[(first, 0, 300, 90)], [(second, 0, 220, 90)]]):
            result = scan_navigation.service_destination(self.grey, [self.staff], words)
        self.assertEqual(result['mark'], 'proceed')
        self.assertEqual(direction_text(result), expected)
        self.assertEqual((result['staff'], result['target_x'], result['box'][3]), (0, 520, 220))
        for bad in (words[:3], line(first, 60), line('Now sing a song', 190)):
            with patch.object(scan_navigation.ocr, '_line') as read:
                self.assertIsNone(scan_navigation.service_destination(self.grey, [self.staff], bad))
                read.assert_not_called()
        with patch.object(scan_navigation.ocr, '_line', side_effect=OSError):
            self.assertIsNone(scan_navigation.service_destination(self.grey, [self.staff], words))

    def test_sung_titles_and_tone_in_a_footer(self):
        text = 'Now sing “First verse” and the “Refrain” in Tone 2 as in the Choir Book.'
        word = dict(text=text, x0=40, x1=426, top=185, bottom=200)
        cue, = expression.vector([word], [self.staff])
        self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', text, 520))
        for bad in (text.replace('2', '9'), text.replace('2', ''), text.removesuffix(' Book.'),
                    text.replace('Refrain”', 'Refrain'), 'Now sing in Tone 1.'):
            self.assertEqual(expression.vector([dict(word, text=bad)], [self.staff]), [])
        self.assertEqual(expression.vector([dict(word, top=39, bottom=50)], [self.staff]), [])

    @patch.object(scan_navigation.ocr, 'available', return_value=True)
    def test_vertical_repeat_here(self, _):
        import cv2

        strip = np.full((168, 600), 255, np.uint8)
        cv2.putText(strip, 'REPEAT HERE', (83, 115), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 4)
        grey = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
        staff = dict(left=168, space=24, lines=[[(168, 210)]])
        with patch.object(scan_navigation.ocr, '_line') as line:
            line.return_value = [('REPEAT', 0, 105, 93), ('HERE', 126, 196, 94)]
            cue = scan_navigation.margin_repeat(grey, staff)
            self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('repeat', 'REPEAT HERE', 168))
            self.assertEqual(expression.normalize(cue['text'], direction=True), 'repeat')
            for other in ('BREATH HERE', 'START HERE', 'REPEAT AFTER', 'HERE'):
                with self.subTest(other=other):
                    line.return_value = [(other, 0, 196, 95)]
                    self.assertIsNone(scan_navigation.margin_repeat(grey, staff))
            line.reset_mock()
            self.assertIsNone(scan_navigation.margin_repeat(np.full_like(grey, 255), staff))
            line.assert_not_called()

    def test_continue_arrow_needs_both_words(self):
        import cv2

        grey = np.full((640, 500), 255, np.uint8)
        staff = dict(right=180, space=24, lines=[[(180, 100)]])
        # Write the connected letters and leave the arrow out of the first check.
        cv2.line(grey, (203, 190), (203, 232), 120, 2)
        cv2.polylines(grey, [np.int32([(221, 190), (203, 213), (230, 225), (278, 205)])], False, 120, 2)
        for x, y in ((237, 213), (255, 206), (275, 198)):
            cv2.ellipse(grey, (x, y), (5, 9), 0, 0, 360, 120, 2)
        cv2.line(grey, (270, 202), (270, 226), 120, 2)
        cv2.circle(grey, (235, 270), 9, 120, 2)
        cv2.line(grey, (244, 265), (244, 300), 120, 2)
        cv2.line(grey, (205, 274), (226, 274), 120, 2)
        self.assertIsNone(scan_navigation.continue_arrow(grey, staff))
        cv2.polylines(grey, [np.int32([(256, 255), (268, 273), (285, 263), (302, 280), (333, 287),
                                       (350, 340), (349, 410), (230, 500), (238, 465)])], False, 120, 2)
        cv2.line(grey, (230, 500), (273, 492), 120, 2)
        cue = scan_navigation.continue_arrow(grey, staff)
        self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('proceed', 'Keep going', 180))
        self.assertEqual(expression.normalize(cue['text'], direction=True), 'proceed')
        grey[251:302, 200:250] = 255
        self.assertIsNone(scan_navigation.continue_arrow(grey, staff))
        grey[:240] = 255
        self.assertIsNone(scan_navigation.continue_arrow(grey, staff))

    def test_full_title_replaces_a_partial_repeat_on_the_same_line(self):
        part = dict(mark='repeat', text='Repeat First Sticheron.', staff=0, box=[50, 290, 200, 310])
        full = dict(part, text='Repeat First Sticheron: “Let us pray . . .”', section_repeat=True,
                    box=[51, 291, 460, 307])
        self.assertTrue(scan_navigation.replaces_prefix(full, part, 10))
        for other in (dict(part, staff=1), dict(part, text='Repeat Second Sticheron.'),
                      dict(part, box=[50, 245, 200, 267]), dict(part, box=[214, 290, 375, 310])):
            self.assertFalse(scan_navigation.replaces_prefix(full, other, 10))

    def test_repeat_number_above_the_last_chord(self):
        for a, b in ((340, 398), (415, 436), (450, 515)):
            self.grey[47:67, a:b] = 0
        for text in ('Repeat 1st section', 'Repeat 2nd section', 'Repeat 3rd section', 'Repeat 4th section'):
            with self.subTest(text=text), patch.object(scan_navigation, '_read', return_value=text):
                mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
                self.assertEqual((mark['text'], mark['target_x']), (text, 520))
                self.assertTrue(mark['section_repeat'])
        with patch.object(scan_navigation, '_read', return_value='Re gext'):
            with patch('scorereader.ocr._line', return_value=[('Regeat |5t section', 0, 172, 60)]):
                mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
                self.assertEqual(mark['text'], 'Repeat 1st section')
                self.grey[47:67, 415:436] = 255
                self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))
        self.assertIsNone(expression.normalize('Repeat 1th section'))

    def test_separate_words_confirm_a_handwritten_section_number(self):
        for a, b in ((340, 398), (415, 436), (450, 515)):
            self.grey[47:67, a:b] = 0
        for first, number, last, expected in (
            ('Regeat', '1st', 'section', 'Repeat 1st section'),
            ('Repeat', '3rd', 'section', 'Repeat 3rd section'),
            ('Repeat', '1th', 'section', None),
            ('Rest', '1st', 'section', None),
            ('Repeat', '1st', 'verse', None),
        ):
            with self.subTest(first=first, number=number, last=last):
                words = [[(s, 0, 50, 65)] for s in ('unclear', first, number, last)]
                with patch.object(scan_navigation, '_read', return_value='unclear'):
                    with patch('scorereader.ocr._line', side_effect=words):
                        found = scan_navigation._ordinal_repeat(self.grey, self.staff, 10)
                        self.assertEqual(found and found[0], expected)

    def test_vertical_pass_count_requires_the_full_column(self):
        self.staff['repeat_edges'] = [(518, 'repeat_backward')]
        for j in range(6):
            left = 530 if j == 2 else 526
            self.grey[115 + j * 15:126 + j * 15, left:535] = 0
        with patch('scorereader.ocr._line', return_value=[('3', 0, 10, 90), ('Times', 15, 87, 86)]):
            mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
            self.assertEqual((mark['text'], mark['target_x']), ('3 TIMES', 520))
            self.grey[190:, :] = 255
            self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))

    def test_repeat_with_the_start_of_a_refrain_below_the_music(self):
        self.grey[146:163, 422:539] = 0
        with patch.object(scan_navigation, '_read', return_value='Repeat: Our song...'):
            mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
            self.assertEqual((mark['mark'], mark['text'], mark['target_x']), ('repeat', 'Repeat: Our song...', 520))
            self.assertTrue(mark['section_repeat'])
        with patch.object(scan_navigation, '_read', return_value='Our song...'):
            self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))

    def test_short_count_over_an_interior_repeat(self):
        self.grey[58:77, 335:369] = 0
        self.staff['repeat_edges'] = [(330, 'repeat_backward')]
        with patch('scorereader.ocr._line', return_value=[('2x', 1, 31, 85)]):
            mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
            self.assertEqual((mark['text'], mark['target_x'], mark['after_note']), ('2x', 330, True))
        with patch('scorereader.ocr._line', return_value=[('E', 1, 31, 85)]):
            self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))

    def test_opening_pass_list_and_another_pass_after_the_repeat(self):
        from scorereader.music import musicxml

        self.staff['repeat_edges'] = [(310, 'repeat_backward')]
        for x in (26, 46, 66):
            self.grey[50:65, x:x + 9] = 0
        for x, y in ((79, 52), (79, 60), (331, 59), (331, 67)):
            self.grey[y:y + 4, x:x + 4] = 0
        self.grey[56:74, 314:326] = 0

        def read(patch, **kwargs):
            return [('3:' if patch.shape[1] == 37 else '124', 1, 30, 90)]

        with patch('scorereader.ocr._line', side_effect=read):
            marks = list(scan_navigation.read(self.grey, [self.staff], 10, []))
            self.assertEqual([m['text'] for m in marks], ['1, 2, 4:', '3:'])
            self.grey[67:71, 331:335] = 255
            self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))
        note = dict(step='D', octave=4, midi=62, alter=0, onset=0, length=4, voice=1)
        bars = [dict(notes=[dict(note, x=120)], key=0, clef='G', repeat_backward=True),
                dict(notes=[dict(note, x=335)], key=0, clef='G')]
        records = markings.attach([self.staff], {0: bars}, marks)
        self.assertEqual([(m['bar'], m['onset']) for m in records], [(0, 0), (1, 0)])
        xml = musicxml([bars])
        self.assertIsNone(expression.normalize('3, 1:'))
        self.assertIsNone(expression.normalize('1, 1:'))
        self.assertIn('time-only="1,2,4"', xml)
        self.assertIn('time-only="3"', xml)
        self.assertEqual(check_exports([bars], {}, xml), {})
        self.assertIn('musicxml', check_exports([bars], {}, xml.replace('1,2,4', '1,2,3')))
        self.assertEqual(check_split([bars], {}), {})

    def test_handwritten_count_above_a_closing_repeat(self):
        self.grey[56:73, 424:500] = 0
        with patch.object(scan_navigation, '_read', return_value='3 +imes'):
            self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))
            self.staff['repeat_edges'] = [(518, 'repeat_backward')]
            mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
            self.assertEqual((mark['text'], mark['target_x']), ('3 times', 520))

    def test_handwritten_endings_require_a_matching_word(self):
        a = dict(self.staff, system=0, thick=2, top=20)
        b = dict(a, system=1, rows=[280, 290, 300, 310, 320], top=210)
        for x, y, number in [(385, 60, 1), (88, 260, 2)]:
            self.grey[y:y + 14, x:x + (4 if number == 1 else 10)] = 0
            self.grey[y:y + 8, x + 14:x + 25] = 0
            for j in range(6):
                offset = x + 35 + 9 * j
                self.grey[y:y + 12, offset:offset + 6] = 0
        with patch('scorereader.ocr._line', return_value=[('ehding', 0, 50, 82)]):
            first, second = scan_navigation.endings(self.grey, [a, b])
            self.assertEqual((first['staff'], first['pass_number'], first['target_x']), (0, 1, 385))
            self.assertEqual((second['staff'], second['pass_number'], second['target_x']), (1, 2, 88))
        with patch('scorereader.ocr._line', return_value=[('praise', 0, 50, 82)]):
            self.assertFalse(list(scan_navigation.endings(self.grey, [a, b])))
        with patch('scorereader.ocr._line', side_effect=OSError):
            self.assertFalse(list(scan_navigation.endings(self.grey, [a, b])))
        self.grey[260:274] = 255
        with patch('scorereader.ocr._line', return_value=[('1st ending', 0, 80, 99)]):
            a['barlines'] = [360]
            only, = scan_navigation.endings(self.grey, [a, b])
            self.assertEqual((only['staff'], only['pass_number']), (0, 1))

    def test_raised_letters_touch_the_second_ending(self):
        a = dict(self.staff, system=0, thick=2, top=20)
        b = dict(a, system=1, rows=[280, 290, 300, 310, 320], top=210)
        self.grey[60:75, 385:389] = 0
        self.grey[59:68, 396:410] = 0
        self.grey[260:275, 88:98] = 0
        self.grey[252:265, 100:114] = 0
        for x, y in ((420, 64), (114, 264)):
            for i in range(6):
                left = x + 9 * i
                self.grey[y:y + 11, left:left + 6] = 0
        self.grey[270:272, 120:124] = 0
        with patch('scorereader.ocr._line', return_value=[('ending', 0, 60, 90)]):
            marks = list(scan_navigation.endings(self.grey, [a, b]))
            self.assertEqual([(m['pass_number'], m['target_x']) for m in marks], [(1, 385), (2, 88)])
        with patch('scorereader.ocr._line', return_value=[('chorus', 0, 60, 90)]):
            self.assertFalse(list(scan_navigation.endings(self.grey, [a, b])))

    def test_remove_only_a_head_and_stem_inside_an_ending_number(self):
        heading = dict(staff=1, box=[87, 260, 171, 274])
        two = dict(staff=1, cx=92, cy=271, stems=[dict(end=260)], hollow=False)
        real = [dict(two, staff=0), dict(two, cx=141), dict(two, stems=[dict(end=306)]),
                dict(two, hollow=True), dict(two, cy=298)]
        self.assertEqual(scan_navigation.without_numbers([two] + real, [heading]), real)

    def test_ending_captions_close_the_open_repeat(self):
        from bench.test_abc_roundtrip import _note

        def measures():
            bars = [dict(clef='G', key=0, notes=[_note(0, 4, 1, 'C', 4)]) for _ in range(5)]
            bars[0]['repeat_forward'] = True
            for index, number, label in ((1, 1, '1st ending'), (3, 2, '2nd ending')):
                bars[index]['markings'] = [dict(mark='repeat', text=label, onset=0, placement='above',
                                                voice=1, pass_number=number)]
            return bars

        bars = measures()
        scan_navigation.apply_endings([bars], {0: bars[:3], 1: bars[3:]})
        self.assertTrue(bars[2]['repeat_backward'])
        for first, last, number in ((1, 2, '1'), (3, 4, '2')):
            self.assertEqual(bars[first]['ending_start'], number)
            self.assertEqual(bars[last]['ending_num'], number)
            self.assertTrue(bars[last]['ending_stop'])
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

        for case in ('no repeat', 'one caption', 'partial bar', 'another system', 'printed bracket', 'other end'):
            with self.subTest(case=case):
                bars = measures()
                if case == 'no repeat':
                    bars[0].pop('repeat_forward')
                elif case == 'one caption':
                    bars[3].pop('markings')
                elif case == 'partial bar':
                    bars[1]['markings'][0]['onset'] = 1
                elif case == 'printed bracket':
                    bars[4]['ending_start'] = '3'
                elif case == 'other end':
                    bars[1]['repeat_backward'] = True
                last = 4 if case == 'another system' else 3
                scan_navigation.apply_endings([bars], {0: bars[:last], 1: bars[last:]})
                self.assertNotIn('ending_start', bars[1])
                self.assertNotIn('repeat_backward', bars[2])

    def test_numbered_brackets_split_the_last_unbarred_staff(self):
        from bench.test_abc_roundtrip import _note

        self.assertIsNone(expression.normalize('(3)'))
        for left, right in ((20, 228), (250, 476)):
            self.grey[20:22, left:right] = 0
            self.grey[20:61, left:left + 2] = 0
        # The first bracket has a narrow 1, a comma and a 2. The second has a 3.
        self.grey[26:40, 25:29] = 0
        self.grey[36:44, 31:35] = 0
        self.grey[26:40, 38:48] = 0
        self.grey[27:41, 258:269] = 0
        self.grey[54:72, 477:481] = 0
        self.grey[54:69, 482:492] = 0
        self.grey[54:72, 493:497] = 0
        heads = [dict(staff=0, cx=x) for x in (92, 179, 256, 349)]
        repeats = {0: {0: dict(backward=True)}}

        def divide(readings, edges):
            with patch('scorereader.scan_endings._text', side_effect=readings):
                return scan_navigation.divide_endings(self.grey, [self.staff], heads, edges, repeats)

        for readings in (['2', '5', '3'], ['2', '3', '8']):
            edges = {0: [490]}
            self.assertIsNone(divide(readings, edges))
            self.assertEqual(edges[0], [490])
        edges = {0: [490]}
        count = divide(['2', '3', '3'], edges)
        self.assertEqual(count['text'], '(3)')
        self.assertEqual(len(edges[0]), 2)
        self.assertTrue(179 < edges[0][0] < 256)
        bars = [dict(clef='G', key=0, notes=[_note(0, 4, 1, 'C', 4)]) for _ in range(3)]
        bars[0]['repeat_forward'] = True
        bars[1]['repeat_backward'] = True
        bars[-1]['markings'] = [dict(mark='repeat', text='(3)', onset=4, voice=1, placement='above')]
        scan_navigation.apply_endings([bars], {0: bars[:1], 1: bars[1:]}, count)
        self.assertEqual([b.get('ending_start') for b in bars], [None, '1,2', '3'])
        self.assertEqual([b.get('ending_num') for b in bars], [None, '1,2', '3'])
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_first_two_passes_and_a_separate_third_pass(self):
        upper = dict(self.staff, number=0)
        lower = dict(self.staff, rows=[250, 260, 270, 280, 290], number=0)
        for left, width in ((82, 6), (90, 9), (112, 11), (137, 6), (145, 10), (157, 5)):
            self.grey[59:75, left:left + width] = 0
        for left, width in ((76, 6), (84, 9), (95, 10), (106, 10), (126, 44), (174, 6)):
            self.grey[229:246, left:left + width] = 0
        words = [dict(text='(2)', x0=137, top=59)]
        for second, count in (('(3rdtime)', 2), ('(4thtime)', 0)):
            with patch('scorereader.scan_endings._text', side_effect=['1&(2)', second]):
                marks = list(scan_navigation.pass_headings(self.grey, [upper, lower], words))
            self.assertEqual(len(marks), count)
            if count:
                self.assertEqual([(m['text'], m['staff']) for m in marks], [('(1 & (2)', 0), ('(3rd Time)', 1)])
                self.assertTrue(all(expression.normalize(m['text']) == 'repeat' for m in marks))
                self.assertTrue(all(m['target_x'] == upper['x0'] for m in marks))
        self.assertEqual(list(scan_navigation.pass_headings(self.grey, [upper], words)), [])

    def test_ending_bracket_starts_before_the_caption(self):
        self.staff['repeat_edges'] = [(402, 'repeat_backward')]
        box = [210, 40, 395, 57]
        mark = dict(mark='repeat', box=box, **expression._repeat_target([self.staff], 'Intermediate Ending', box))
        self.grey[34:36, 169:405] = 0
        scan_navigation.align_ending(self.grey, self.staff, mark)
        self.assertEqual(mark['target_x'], 220)
        self.grey[34:68, 403:405] = 0
        scan_navigation.align_ending(self.grey, self.staff, mark)
        self.assertEqual(mark['target_x'], 169)
        self.assertTrue(mark['before_note'])

    def test_two_ending_captions_over_separate_measures(self):
        self.staff.update(thick=2, barlines=[110, 255])
        for x in (132, 196, 292, 355):
            self.grey[60:76, x:x + 5] = 0
        for x in (146, 166, 183, 305, 323, 339):
            self.grey[64:76, x:x + 7] = 0
        for x in (132, 292):
            self.grey[58:60, x:x + 70] = 0
        with patch('scorereader.ocr._line', side_effect=[[('1st ending', 0, 70, 95)], [('2nd ending', 0, 68, 94)]]):
            marks = list(scan_navigation._ending_pair(self.grey, [self.staff]))
        self.assertEqual([(m['text'], m['pass_number']) for m in marks], [('1st ending', 1), ('2nd ending', 2)])
        note = dict(step='E', octave=4, midi=64, alter=0, onset=0, length=4, voice=1)
        bars = [dict(notes=[dict(note, x=x)], key=0, clef='G') for x in (80, 145, 278)]
        records = markings.attach([self.staff], {0: bars}, marks)
        self.assertEqual([(m['bar'], m['onset']) for m in records], [(1, 0), (2, 0)])
        self.assertEqual(check_exports([bars], {}), {})
        self.grey[:, 260:] = 255
        self.assertFalse(list(scan_navigation._ending_pair(self.grey, [self.staff])))

    def test_count_on_the_right_of_a_short_staff(self):
        self.grey[102:117, 541:673] = 0
        with patch('scorereader.ocr.available', return_value=True):
            with patch.object(scan_navigation, '_read', return_value='(Repeat 4 times)'):
                self.assertEqual(scan_navigation.right_edge(self.grey, 520, 80, 120, 10), 683)
                mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
            with patch.object(scan_navigation, '_read', return_value='(continued)'):
                self.assertFalse(scan_navigation.right_edge(self.grey, 520, 80, 120, 10))
        self.assertEqual((mark['text'], mark['target_x']), ('(Repeat 4 times)', 520))
        note = dict(step='G', octave=4, midi=67, alter=0, x=350, onset=3, length=3, voice=1)
        bars = [dict(notes=[note], key=0, clef='G')]
        record, = markings.attach([self.staff], {0: bars}, [mark])
        self.assertEqual((record['placement'], record['onset']), ('below', 6))
        self.assertEqual(check_exports([bars], {}), {})

    def test_repeat_above_a_note_before_a_change_of_clef(self):
        self.staff['repeat_edges'] = [(310, 'repeat_backward')]
        self.grey[60:75, 254:304] = 0
        with patch('scorereader.ocr._line', return_value=[('Repeat', 2, 53, 90)]):
            repeat, = scan_navigation.read(self.grey, [self.staff], 10, [])
        self.assertEqual((repeat['text'], repeat['target_x']), ('Repeat', 310))
        self.assertTrue(repeat['after_note'])
        note = dict(step='C', octave=4, midi=60, alter=0, x=270, onset=0, length=4, voice=1)
        bars = [dict(notes=[note], key=0, clef='G', repeat_backward=True),
                dict(notes=[dict(note, x=330)], key=0, clef='G')]
        mark, = markings.attach([self.staff], {0: bars}, [repeat])
        self.assertEqual((mark['bar'], mark['onset']), (0, 4))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})
        with patch('scorereader.ocr._line', return_value=[('Repent', 2, 53, 90)]):
            self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))

    def test_fine_after_a_shared_barline_on_ruled_paper(self):
        upper = dict(self.staff, barlines=[90, 280])
        lower = dict(self.staff, rows=[240, 250, 260, 270, 280])
        self.grey[120:240, 279:282] = 0
        self.grey[151:199, 300:320] = 0
        self.grey[170:193, 326:332] = 0
        self.grey[172:189, 339:377] = 0
        words = [("fe'", 10, 42, 52), ('ne', 49, 87, 90)]
        staves = [upper, lower]
        with patch('scorereader.ocr._line', return_value=words):
            self.assertIsNone(scan_navigation._fine_after_bar(self.grey, staves, 10, 0))
            self.grey[162:166, 328:331] = 0
            mark = scan_navigation._fine_after_bar(self.grey, staves, 10, 0)
            self.assertEqual((mark['text'], mark['target_x']), ('Fine', 280))
            note = dict(step='F', octave=4, midi=65, alter=0, x=210, onset=0, length=2, voice=1)
            bar = dict(notes=[note], key=0, clef='G')
            event, = markings.attach(staves, {0: [bar]}, [mark])
            self.assertEqual((event['onset'], event['placement']), (2, 'below'))
            self.assertEqual(check_exports([[bar]], {}), {})
            self.assertEqual(check_split([[bar]], {}), {})
            self.grey[120:240, 279:282] = 255
            self.assertIsNone(scan_navigation._fine_after_bar(self.grey, staves, 10, 0))

    def test_directions_beside_and_below_the_staff(self):
        self.grey[90:108, 568:892:3] = 0
        self.grey[202:220, 185:515:3] = 0
        self.assertGreater(scan_navigation.right_edge(self.grey, 520, 80, 120, 10), 890)
        raw = dict(left=20, right=520, lines=[[(520, y)] for y in self.staff['rows']], space=10)
        self.assertGreater(scan_navigation.lower_margin(self.grey, raw, 45), 100)
        first = 'Proceed to the first Hymn of Repentance.'
        second = 'Proceed to the second Hymn of Repentance.'
        replies = [[(text, 6, 320, 88)] for text in (first.replace('Proceed to', 'Proceedto'), second)]
        with patch('scorereader.ocr._line', side_effect=replies):
            result = list(scan_navigation.read(self.grey, [self.staff], 10, []))
        self.assertEqual([m['text'] for m in result], [first, second])
        note = dict(step='C', octave=4, alter=0, midi=60, onset=0, length=3, voice=1, x=435)
        bars = [dict(notes=[note], key=0, clef='G', system=0)]
        mark, = markings.attach([self.staff], {0: bars}, result[:1])
        self.assertEqual((mark['mark'], mark['onset']), ('proceed', 3))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_quoted_direction_with_a_tone_number(self):
        self.grey[202:220, 185:515:3] = 0
        for first, second, expected in [
            ('The next..', 'The next...', 'The next...'),
            ('Thenext verse', 'The next verse', 'The next verse'),
            ('The next verse', 'The last verse', 'The next verse'),
            ('An old book', 'A no ld book', 'An old book'),
        ]:
            with self.subTest(first=first):
                replies = [[(f'Proceedto "{title}" in Tone 6.', 6, 320, 90)] for title in (first, second)]
                with patch('scorereader.ocr._line', side_effect=replies):
                    cue, = scan_navigation.read(self.grey, [self.staff], 10, [])
                self.assertEqual(cue['text'], f'Proceed to “{expected}” in Tone 6.')
                self.assertEqual((cue['mark'], cue['target_x']), ('proceed', 520))

    def test_verse_repeat_across_a_page_crop(self):
        self.grey[205:225, 120:846:3] = 0
        self.grey[272:290, 190:776:3] = 0
        lines = ['After completing Verse 2, repeat Prosomion 1, “When thou wast transfigured . . . ,”',
                 'and then sing Verse 3 below and continue with Prosomion 2.']
        staff = dict(self.staff, x1=920)
        with patch('scorereader.ocr._line', side_effect=[[(t, 3, 700, 90)] for t in lines]):
            mark, = scan_navigation.read(self.grey, [staff], 10, [])
        self.assertEqual((mark['staff'], mark['target_x'], mark['text']), (0, 920, ' '.join(lines)))
        note = dict(step='C', octave=4, alter=0, midi=60, onset=0, length=2, voice=1, x=840)
        bars = [dict(notes=[note], key=0, clef='G', system=0)]
        timed, = markings.attach([staff], {0: bars}, [mark])
        self.assertEqual((timed['mark'], timed['onset'], timed['placement']), ('repeat', 2, 'below'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    @patch('scorereader.ocr.available', return_value=True)
    def test_centered_verse_repeat_below_the_last_staff(self, available):
        self.grey[246:266, 92:848:3] = 0
        self.grey[271:290, 203:737:3] = 0
        first = 'After completing Verse 4, repeat Prosomion 2, “Before thy Crucifixion, O Lord . . ..”'
        last = 'Then sing Verse 5 on the following page, and Prosomion 3.'
        staff = dict(self.staff, x1=920)
        raw = dict(left=20, right=920, lines=[[(920, y)] for y in staff['rows']], space=10)
        with patch('scorereader.ocr._line', return_value=[(first, 3, 755, 89)]):
            self.assertGreater(scan_navigation.lower_margin(self.grey, raw, 45), 170)
        with patch('scorereader.ocr._line', side_effect=[[(t, 3, 700, 90)] for t in (first, last)]):
            mark, = scan_navigation.read(self.grey, [staff], 10, [])
        self.assertEqual(mark['text'], first.replace('..”', '. .”') + ' ' + last)
        available.return_value = False
        with patch('scorereader.ocr._line') as line:
            self.assertEqual(scan_navigation.lower_margin(self.grey, raw, 45), 45)
            line.assert_not_called()
        available.return_value = True
        with patch('scorereader.ocr._line', return_value=[('After completing the verse', 3, 755, 92)]):
            self.assertEqual(scan_navigation.lower_margin(self.grey, raw, 45), 45)
            self.assertEqual(list(scan_navigation.read(self.grey, [staff], 10, [])), [])

    @patch('scorereader.ocr.available', return_value=True)
    def test_repeat_on_the_next_page_after_prayers(self, available):
        self.grey[262:282, 210:730:3] = 0
        self.grey[288:308, 145:795:3] = 0
        first = "Following St. Simeon's Prayer and the Trisagion Prayers,"
        last = 'sing the Troparion of the Feast, as on the next page, three times.'
        staff = dict(self.staff, x1=920)
        raw = dict(left=20, right=920, lines=[[(920, y)] for y in staff['rows']], space=10)
        with patch('scorereader.ocr._line', return_value=[(first, 3, 520, 89)]):
            self.assertGreater(scan_navigation.lower_margin(self.grey, raw, 45), 190)
        with patch('scorereader.ocr._line', side_effect=[[(t, 3, 520, 89)] for t in (first, last)]):
            mark, = scan_navigation.read(self.grey, [staff], 10, [])
        self.assertEqual(mark['text'], first + ' ' + last)
        note = dict(step='C', octave=4, alter=0, midi=60, onset=0, length=2, voice=1, x=840)
        bars = [dict(notes=[note], key=0, clef='G', system=0)]
        timed, = markings.attach([staff], {0: bars}, [mark])
        self.assertEqual((timed['mark'], timed['onset'], timed['placement']), ('repeat', 2, 'below'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})
        with patch('scorereader.ocr._line', side_effect=[[(t, 3, 520, 89)] for t in (first, last.removesuffix(', three times.'))]):
            self.assertEqual(list(scan_navigation.read(self.grey, [staff], 10, [])), [])

    def test_lyric_without_a_destination(self):
        words = [dict(text='proceed', x0=65, x1=100, top=144, bottom=160)]
        self.assertEqual(expression.vector(words, [self.staff]), [])

    def test_heading_before_the_next_system(self):
        self.grey[190:209, 24:208:3] = 0
        following = dict(self.staff, rows=[251, 261, 271, 281, 291])
        words = [dict(text='THIRD', x0=24, top=190)]
        with patch('scorereader.ocr._line', return_value=[('THIRD TIME: Clergy', 4, 180, 93)]):
            mark, = scan_navigation.read(self.grey, [self.staff, following], 10, words)
        self.assertEqual((mark['staff'], mark['target_x']), (1, 20))

    def test_keep_both_lines_of_a_repeat(self):
        self.grey[220:240, 20:470:3] = 0
        self.grey[244:264, 20:230:3] = 0
        lines = ['THIRD TIME: The Clergy sing “Alleluia,” and', 'repeat “We magnify.”']
        with patch('scorereader.ocr._line', side_effect=[[(t, 3, 210, 91)] for t in lines]):
            mark, = scan_navigation.read(self.grey, [self.staff], 10, [])
        self.assertEqual((mark['text'], mark['target_x']), (' '.join(lines), 520))
        with patch('scorereader.ocr._line', return_value=[('The third time we sing', 3, 210, 91)]):
            self.assertFalse(list(scan_navigation.read(self.grey, [self.staff], 10, [])))
