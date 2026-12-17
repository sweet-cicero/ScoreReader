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
