"""Test handwritten tempo words above the first system."""
import unittest

import cv2
import numpy as np

from scorereader.tempo_heading import heading


class HeadingTest(unittest.TestCase):
    def test_two_handwritten_tempo_lines_in_the_upper_margin(self):
        from unittest.mock import patch
        from scorereader.tempo_heading import paired_headings

        grey = np.full((620, 900), 255, np.uint8)
        for x, y, w, h in ((500, 80, 31, 38), (535, 95, 15, 18), (554, 79, 25, 33),
                           (750, 52, 7, 38), (738, 104, 5, 12), (515, 132, 22, 34),
                           (541, 128, 8, 36), (554, 142, 76, 20), (636, 120, 8, 33),
                           (633, 155, 5, 12)):
            grey[y:y+h, x:x+w] = 0
        grey[86:98, 596:646] = 0
        grey[70:109, 606:612] = 0
        grey[89:100, 657:744] = 0
        grey[62:104, 670:676] = 0
        grey[65:103, 715:722] = 0

        def read(first, second):
            with patch('scorereader.ocr._line', side_effect=[[(first, 0, 79, 90)], [(second, 0, 129, 90)]]):
                return paired_headings(grey, 450, 20)

        pair = read('Not', 'Slower!')
        self.assertEqual([(m['mark'], m['text']) for m in pair],
                         [('not-too-fast', 'Not too fast!'), ('slower', 'Slower!')])
        self.assertLess(pair[0]['y'], pair[1]['y'])
        self.assertEqual(read('Nor', 'Slower!'), [])
        self.assertEqual(read('Not', 'Softer!'), [])
        grey[65:88, 715:722] = 255
        self.assertEqual(read('Not', 'Slower!'), [])

    def test_two_descenders_in_quickly(self):
        grey = np.full((540, 800), 255, np.uint8)
        cv2.ellipse(grey, (100, 80), (18, 10), 0, 0, 360, 0, 3)
        cv2.line(grey, (110, 80), (110, 130), 0, 3)
        for x, h in [(130, 24), (157, 16), (180, 24), (210, 36), (237, 27)]:
            cv2.ellipse(grey, (x + 9, 95 - h // 2), (9, h // 2), 0, 70, 280, 0, 3)
        self.assertIsNone(heading(grey, 10, 480, 24))
        cv2.line(grey, (295, 99), (249, 146), 0, 3)
        self.assertEqual(heading(grey, 10, 480, 24)['mark'], 'quickly')

    def test_exclamation_after_slow(self):
        grey = np.full((600, 900), 255, np.uint8)
        for x, y, w, h in [(50, 75, 48, 50), (115, 90, 17, 28), (190, 94, 7, 28),
                           (210, 100, 16, 30), (240, 100, 16, 30), (300, 85, 43, 45),
                           (350, 100, 16, 30), (380, 100, 40, 32)]:
            cv2.rectangle(grey, (x, y), (x + w, y + h), 68, 2)
        self.assertIsNone(heading(grey, 10, 510, 25))
        cv2.line(grey, (450, 70), (450, 93), 165, 3)
        cv2.line(grey, (450, 120), (450, 130), 110, 3)
        self.assertEqual(heading(grey, 10, 510, 25)['text'], 'Not too slow!')
