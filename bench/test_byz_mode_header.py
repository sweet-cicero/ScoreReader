"""Check printed Byzantine modes when the user disables lyric recognition."""
import subprocess
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import byz_scan, ocr


class ScannedModeTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((390, 480), 255, np.uint8)
        self.image[60:95, 20:77] = 112
        self.image[156:255, 80:217] = 0
        self.rows = [dict(y_top=160, y1=190, lyr_y0=214, lyr_y1=255)]
        self.languages = ('eng', {}, [], {'eng': '/local/english'}, {})

    def test_lyrics_off_uses_only_the_header(self):
        def recognize(command, **kwargs):
            heading = cv2.imread(command[1], cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(heading, self.image[:156])
            self.assertEqual(command[2:], ['stdout', '-l', 'eng', '--psm', '6',
                                           '--tessdata-dir', '/local/english'])
            return subprocess.CompletedProcess(command, 0, stdout='Plagal First Mode')

        detected = {}
        with patch.object(ocr, 'program', return_value='tesseract'), \
                patch.object(ocr, 'resolve_ocr_languages', return_value=self.languages), \
                patch.object(ocr, '_line', side_effect=AssertionError('Unexpected lyric band.')), \
                patch.object(ocr, 'detect_strips_language', side_effect=AssertionError('Unexpected lyric detection.')), \
                patch('subprocess.run', side_effect=recognize) as run:
            header, lyrics = byz_scan._ocr_header_and_lyrics(
                self.image, self.rows, 1, use_tesseract=False, language_spec='auto', detected=detected)
        self.assertEqual(header, 'Plagal First Mode')
        self.assertEqual(byz_scan._parse_scan_mode_text(header)[2], 'Plagal 1')
        self.assertEqual((lyrics, detected), ([], {}))
        run.assert_called_once()

    def test_no_header_or_no_local_program(self):
        with patch('subprocess.run') as run:
            with patch.object(ocr, 'program', return_value=None):
                self.assertEqual(byz_scan._ocr_header_and_lyrics(self.image, self.rows, 1), ('', []))
            with patch.object(ocr, 'program', return_value='tesseract'):
                for rows in ([], [dict(y_top=30)]):
                    self.assertEqual(byz_scan._ocr_header_and_lyrics(self.image, rows, 1), ('', []))
            run.assert_not_called()

    def test_unavailable_heading_keeps_the_fallback(self):
        with patch.object(ocr, 'program', return_value='tesseract'), \
                patch.object(ocr, 'resolve_ocr_languages', return_value=self.languages), \
                patch('subprocess.run', side_effect=subprocess.TimeoutExpired('tesseract', 15)):
            self.assertEqual(byz_scan._ocr_header_and_lyrics(self.image, self.rows, 1), ('', []))

    def test_small_capitals_in_plagal_headings(self):
        for text, mode in [('Pracar FourtH MoDe', 'Plagal 4'),
                           ('Piagai First Mode', 'Plagal 1'),
                           ('Fourth Mode', 'Tone 4'),
                           ('Prayer Fourth Mode', 'Tone 4'),
                           ('Pracar\nFourth Mode', 'Tone 4'),
                           ('Title Pracar Fourth Mode', 'Tone 4'),
                           ('Pracar Fourth Mode ends', 'Tone 4')]:
            with self.subTest(text=text), \
                    patch.object(ocr, 'program', return_value='tesseract'), \
                    patch.object(ocr, 'resolve_ocr_languages', return_value=self.languages), \
                    patch('subprocess.run', return_value=subprocess.CompletedProcess(
                        [], 0, stdout=f'Title\n{text}\n')):
                header, lyrics = byz_scan._ocr_header_and_lyrics(self.image, self.rows, 1)
                self.assertEqual(byz_scan._parse_scan_mode_text(header)[2], mode)
                self.assertFalse(lyrics)
