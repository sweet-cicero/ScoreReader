"""Check singer names before the verse number in a scan."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import expression, markings, scan_directions


class VerseSingersTest(unittest.TestCase):
    def setUp(self):
        self.staff = dict(rows=[60, 80, 100, 120, 140], x0=60, x1=840, system=0, space=20)
        self.grey = np.full((330, 900), 250, np.uint8)
        self.name = dict(text='all:', x0=85, x1=132, top=186, bottom=210)

    def read(self, words):
        return list(scan_directions.verse_singers(self.grey, [self.staff], words))

    def test_keep_two_verse_numbers_on_the_same_chord(self):
        words = [self.name, dict(text='1', x0=169, x1=180, top=186, bottom=210),
                 dict(self.name, top=235, bottom=259),
                 dict(text='2.', x0=164, x1=185, top=235, bottom=259)]
        cues = self.read(words)
        self.assertEqual([c['text'] for c in cues], ['all: 1', 'all: 2.'])
        for c in cues:
            self.assertEqual(expression.normalize(c['text'], direction=True), c['mark'])
            self.assertIsNone(expression.normalize(c['text']))
        notes = [dict(x=248 - 2 * v, onset=0, length=1, voice=v, step='D', midi=74 - 12 * v,
                      alter=0, octave=5 - v) for v in (1, 2)]
        bars = [dict(notes=notes, clef='G', key=0, system=0)]
        actual = markings.attach([self.staff], {0: bars}, cues)
        self.assertEqual([(c['voice'], c['onset'], c['placement']) for c in actual], [(1, 0, 'below')] * 2)
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    @patch('scorereader.ocr._line', return_value=[('4.', 3, 20, 90)])
    def test_read_a_number_missing_from_the_text_row(self, read):
        cv2.putText(self.grey, '4.', (220, 210), cv2.FONT_HERSHEY_SIMPLEX, 1, 15, 2)
        cue, = self.read([dict(self.name, text='women:', x1=205)])
        self.assertEqual(cue['text'], 'women: 4.')
        self.assertEqual(cue['mark'], 'verse-singers')
        read.assert_called_once()

    @patch('scorereader.ocr._line')
    def test_ignore_a_lyric_and_a_distant_number(self, read):
        number = dict(text='3.', x0=168, x1=189, top=186, bottom=210)
        for label in ('all', 'SR', 'Alleluia:'):
            self.assertEqual(self.read([dict(self.name, text=label), number]), [])
        self.assertEqual(self.read([self.name, dict(number, x0=400, x1=420)]), [])
        self.assertEqual(self.read([self.name, dict(number, top=245, bottom=272)]), [])
        self.assertEqual(self.read([dict(self.name, x0=345, x1=392), dict(number, x0=400, x1=420)]), [])
        read.assert_not_called()

    def test_join_the_choir_midway_through_a_verse(self):
        staff = self.staff
        staff['rows'] = [180, 200, 220, 240, 260]
        words = [dict(text='Women:', x0=55, x1=185, top=97, bottom=122),
                 dict(text='All:', x0=580, x1=634, top=97, bottom=122)]
        cues = scan_directions.singer_headings([staff], words)
        self.assertEqual([(q['text'], q['staff']) for q in cues], [('Women:', 0), ('All:', 0)])
        for q in cues:
            self.assertEqual(expression.normalize(q['text'], direction=True), q['mark'])
        self.assertEqual(scan_directions.singer_headings([staff], words[1:]), [])
        self.assertEqual(scan_directions.singer_headings([staff], [dict(words[0], text='Women')]), [])
        self.assertEqual(scan_directions.singer_headings([staff], [dict(words[0], text='All.')]), [])

    def test_keep_both_words_of_a_unison_instruction(self):
        words = [dict(text='Men', x0=62, x1=108, top=12, bottom=35),
                 dict(text='(unison)', x0=117, x1=210, top=12, bottom=35)]
        cue, = scan_directions.singer_headings([self.staff], words)
        self.assertEqual(cue['text'], 'Men (unison)')
        self.assertEqual(expression.normalize(cue['text'], direction=True), 'unison')
        self.assertEqual(scan_directions.singer_headings([self.staff], words[:1]), [])
        words[1].update(top=50, bottom=70)
        self.assertEqual(scan_directions.singer_headings([self.staff], words), [])
