"""Check pencil repeat counts, printed tempo words, and the playback count."""
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import cv2
import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import expression, markings, scan_counts
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


class FalseCountTest(unittest.TestCase):
    def test_third_pass_with_singer(self):
        for text in ('THIRD TIME: Clergy', 'THIRD TIME: The Clergy sing “Alleluia,” and repeat “We magnify.”'):
            self.assertEqual(expression.normalize(text), 'repeat')
        self.assertIsNone(expression.normalize('THIRD TIME: The Clergy sing'))

    def test_optional_ending_starts_before_the_repeat_bar(self):
        staff = dict(x0=20, x1=490, rows=[100, 110, 120, 130, 140])
        words = [dict(text=t, x0=x, x1=x + w, top=78, bottom=92)
                 for t, x, w in [('when', 320, 35), ('repeated', 360, 50), ('immediately', 415, 72)]]
        mark, = expression.vector(words, [staff])
        self.assertEqual((mark['text'], mark['target_x']), ('when repeated immediately', 330))

    def test_count_after_a_spoken_response(self):
        staff = dict(x0=20, x1=500, rows=[100, 110, 120, 130, 140])
        words = [dict(text=t, x0=x, x1=x + 40, top=y, bottom=y + 20)
                 for t, x, y in [('Sing', 70, 160), ('now.', 210, 160), ('Hear', 20, 210),
                                 ('us.', 66, 210), ('Glory', 20, 250)]]
        count = dict(mark='repeat', text='(thrice)', x=150, y=220, box=[118, 210, 182, 230], staff=0)
        for partial in (words[1:], words[:-1], [*words[:3], dict(words[3], text='us'), words[4]]):
            mark = count.copy()
            scan_counts.spoken_response(mark, partial, staff)
            self.assertEqual(mark, count)
        scan_counts.spoken_response(count, words, staff)
        note = dict(x=160, midi=60, onset=0, length=3, step='C', alter=0, octave=4, voice=1)
        bars = [dict(notes=[note], rests=[dict(x=470, onset=3, length=1, voice=1)],
                     clef='G', key=0, system=0, repeat_backward=True)]
        mark, = markings.attach([staff], {0: bars}, [count])
        text = 'Hear us. (thrice)'
        self.assertEqual((mark['text'], mark['onset'], mark['placement']), (text, 4, 'below'))
        xml = musicxml([bars])
        self.assertIn(text, xml)
        self.assertIn(text, to_abc([bars]))
        self.assertIsNone(ElementTree.fromstring(xml).find('.//repeat').get('times'))

    def test_period_after_a_descender_before_a_spoken_count(self):
        import numpy as np

        staff = dict(x0=20, x1=500, rows=[80, 90, 100, 110, 120])
        words = [dict(text=t, x0=x, x1=x + w, top=y, bottom=y + 24)
                 for t, x, w, y in [('Sing', 70, 40, 144), ('now.', 210, 44, 144),
                                   ('Have', 20, 49, 202), ('mercy', 75, 64, 202),
                                   ('(thrice)', 153, 76, 202), ('Glory', 20, 51, 250)]]
        ink = np.zeros((290, 510), np.uint8)
        ink[206:221, 113:122] = 1
        ink[207:226, 126:139] = 1
        scan_counts.restore_response_period(ink, words, staff)
        self.assertEqual(words[3]['text'], 'mercy')
        ink[218:221, 141:144] = 1
        scan_counts.restore_response_period(ink, words[:-1], staff)
        self.assertEqual(words[3]['text'], 'mercy')
        scan_counts.restore_response_period(ink, words, staff)
        self.assertEqual(words[3]['text'], 'mercy.')
        mark, = expression.vector(words, [staff])
        scan_counts.spoken_response(mark, words, staff)
        self.assertEqual((mark['text'], mark['target_x']), ('Have mercy. (thrice)', 500))

    def test_widely_spaced_lyrics(self):
        staff = dict(x0=20, x1=500, rows=[100, 110, 120, 130, 140])
        count = dict(text='THRICE', x0=180, x1=257, top=175, bottom=191)
        for other in (dict(text='THE', x0=100, x1=130), dict(text='HO', x0=302, x1=326)):
            self.assertEqual(expression.vector([count, dict(other, top=175, bottom=191)], [staff]), [])
        for text in ('THRICE', 'Thrice', '3 times:'):
            mark, = expression.vector([dict(count, text=text)], [staff])
            self.assertEqual(mark['mark'], 'repeat')

    def test_lyric_across_voices(self):
        count = dict(text='THRICE', x0=50, x1=150, top=100)
        part = dict(count, top=278, x0=52)
        words = [count, part, dict(count, x0=470, text="HO'"), dict(count, x0=840, text='LY')]
        for first in (count, part):
            self.assertTrue(scan_counts.lyric_thrice(first, words, 20))
        for other in (dict(part, x0=90), dict(part, top=395)):
            self.assertFalse(scan_counts.lyric_thrice(other, words, 20))
        self.assertFalse(scan_counts.lyric_thrice(count, words[:-1], 20))

    def test_ledger_line_above_and_below_notes(self):
        staff = dict(rows=[100, 120, 140, 160, 180])
        for middle, line in [(50, 60), (200, 200), (210, 200)]:
            mark = dict(mark='repeat', staff=0, text='X 3', box=[30, middle - 11, 70, middle + 11], y=middle)
            ink = np.zeros((240, 110), np.uint8)
            cv2.ellipse(ink, (50, middle), (13, 10), -20, 0, 360, 1, -1)
            self.assertFalse(scan_counts.ledger_note(mark, [staff], ink))
            cv2.line(ink, (30, line), (70, line), 1, 2)
            self.assertTrue(scan_counts.ledger_note(mark, [staff], ink))

    def test_same_count_in_overlapping_system_images(self):
        grey = np.full((180, 120), 255, np.uint8)
        cv2.putText(grey, '3X', (30, 128), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        grey[50:62, 30:70] = grey[105:117, 30:70]
        part = dict(mark='repeat', text='7 X', x=50, y=56, staff=0, box=[30, 50, 70, 62])
        count = dict(mark='repeat', text='3X', x=50, y=119, staff=1, box=[30, 105, 70, 133])
        self.assertTrue(scan_counts.clipped_copy(part, count, grey, 20))
        self.assertFalse(scan_counts.clipped_copy(dict(part, staff=1), count, grey, 20))
        grey[:70] = 255
        cv2.putText(grey, '7X', (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        self.assertFalse(scan_counts.clipped_copy(part, count, grey, 20))

    def test_tenuto_and_ledger_note_in_the_same_repeat_box(self):
        staff = dict(rows=[100, 120, 140, 160, 180])
        mark = dict(mark='repeat', staff=0, text='X 2', box=[30, 61, 70, 92], y=76)
        ink = np.zeros((200, 120), np.uint8)
        ink[61:64, 36:64] = 1
        cv2.ellipse(ink, (50, 80), (13, 10), -20, 0, 360, 1, -1)
        self.assertFalse(scan_counts.ledger_note(mark, [staff], ink))
        ink[79:82, 30:70] = 1
        self.assertTrue(scan_counts.ledger_note(mark, [staff], ink))
        ink[61:64] = 0
        ink[61:67, 40:46] = 1
        self.assertFalse(scan_counts.ledger_note(mark, [staff], ink))

    def test_hollow_and_solid_notes_above_the_staff(self):
        staff = dict(rows=[100, 120, 140, 160, 180])
        for text, width in [('X 1', -1), ('x 3', -1), ('77X', 3)]:
            mark = dict(mark='repeat', staff=0, text=text, box=[30, 60, 70, 82], y=71)
            ink = np.zeros((200, 120), np.uint8)
            cv2.ellipse(ink, (50, 70), (13, 8), -20, 0, 360, 1, width)
            cv2.line(ink, (30, 80), (70, 80), 1, 2)
            self.assertTrue(scan_counts.ledger_note(mark, [staff], ink))
            ink.fill(0)
            cv2.putText(ink, '3X', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1, 2)
            self.assertFalse(scan_counts.ledger_note(mark, [staff], ink))


class ReminderTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((300, 780), 255, np.uint8)
        self.grey[106:144, 225:700] = 120
        cv2.putText(self.grey, 'SING THREE TIMES', (230, 139), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        self.staff = dict(x0=150, x1=760, rows=[150, 175, 200, 225, 250], space=25)
        self.source = dict(left=150, space=25, lines=[[(150, 150), (760, 150)]])
        self.words = [('SING', 20, 96, 90), ('THREE', 126, 235, 93), ('TIMES', 255, 369, 91)]
        cv2.polylines(self.grey, [np.array([(57, 74), (65, 68), (80, 65), (83, 67),
                                           (65, 96), (86, 90), (96, 96), (94, 106), (82, 118), (64, 126)])],
                      False, 26, 3)

    def _cross(self):
        cv2.line(self.grey, (125, 52), (111, 109), 38, 3)
        cv2.line(self.grey, (96, 62), (139, 91), 38, 3)

    def test_repeat_heading_above_the_first_staff(self):
        image = np.full((210, 670), 255, np.uint8)
        staff = dict(rows=[120, 130, 140, 150, 160], x0=10, x1=655)
        first = '(Sing the first set thrice, then sing the second set once, for a total of 12.'
        second = "Other versions may also be sung at the chanter's discretion.)"
        for lines in [[first, second], ['Repeat 4 times, quickly, when singing 40 LHMs.'], ['Repeat the question.']]:
            image.fill(255)
            for i in range(len(lines)):
                image[45 + 20 * i:59 + 20 * i, 40:550:3] = 0
            with patch('scorereader.ocr._line', side_effect=[[(text, 30, 540, 95)] for text in lines]):
                result = scan_counts.heading(image, staff, 10)
            if lines[0].startswith('Repeat the question'):
                self.assertIsNone(result)
            else:
                self.assertEqual((result['text'], result['target_x']), (' '.join(lines), 10))

    def test_separate_counts_one_playback_instruction(self):
        self._cross()
        clean = self.grey.copy()
        clean[:, :130] = 255
        scan_counts.keep_margin(self.grey, self.source, clean, 150, 150, 25)
        self.assertTrue((clean[:, :100] < 100).any())
        with patch('scorereader.ocr._line', return_value=self.words):
            result = list(expression._highlighted_counts(clean, [self.staff], 25))
        notes = [dict(x=258, midi=60, onset=0, length=4, step='C', alter=0, octave=4, voice=1)]
        bars = [dict(notes=notes, clef='G', key=0, system=0, repeat_forward=True, repeat_backward=True)]
        marks = markings.attach([self.staff], {0: bars}, result)
        self.assertCountEqual([(m['text'], m['onset']) for m in marks], [('3X', 0), ('SING THREE TIMES', 0)])
        xml = musicxml([bars])
        repeats = ElementTree.fromstring(xml).iter('repeat')
        self.assertEqual([(r.get('direction'), r.get('times')) for r in repeats],
                         [('forward', None), ('backward', '3')])
        abc = to_abc([bars])
        self.assertEqual((abc.count('|:'), abc.count(':|')), (1, 1))
        self.assertEqual(check_exports([bars], {}, xml), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_missing_multiplier_or_different_printed_count(self):
        with patch('scorereader.ocr._line', return_value=self.words) as read:
            self.assertFalse(list(scan_counts.reminders(self.grey, [self.staff], 25, set())))
            read.assert_not_called()
            self._cross()
            self.words[1] = ('FOUR', 126, 235, 90)
            self.assertFalse(list(scan_counts.reminders(self.grey, [self.staff], 25, set())))
            read.assert_called_once()

    def test_tempo_in_a_damaged_highlight(self):
        self._cross()
        self.words.insert(0, ('|', 0, 40, 16))
        self.words.append(('(Slowly}', 395, 507, 50))
        with patch('scorereader.ocr._line', return_value=self.words):
            (words, _), = scan_counts.reminders(self.grey, [self.staff], 25, {'Slowly', 'Quickly'})
        self.assertEqual(words[-1]['text'], '(Slowly)')


class CountSpeckTest(unittest.TestCase):
    def test_separate_small_spots_and_keep_a_footnote_symbol(self):
        ink = np.zeros((60, 260), np.uint8)
        for x in range(50, 230, 25):
            ink[14:50, x:x+12] = 1
        ink[19:25, 8:14] = 1
        word = dict(text='*(THRICE)', x0=0, x1=242, top=0, bottom=54)
        count = scan_counts.trim_specks(ink, word)
        self.assertEqual(count, dict(word, x0=50, top=14, bottom=50, text='(THRICE)'))
        ink[14:34, 8:14] = 1
        self.assertEqual(scan_counts.trim_specks(ink, word), word)
