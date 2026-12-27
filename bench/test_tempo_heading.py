"""Test handwritten tempo words above the first system."""
import unittest

import cv2
import numpy as np

from scorereader.tempo_heading import heading


class HeadingTest(unittest.TestCase):
    def test_rising_cursive_smooth(self):
        from scorereader.expression import normalize
        from scorereader.tempo_heading import smooth

        grey = np.full((365, 750), 255, np.uint8)

        def stroke(points):
            cv2.polylines(grey, [np.int32(points)], False, 0, 3)

        stroke([(83, 199), (57, 213), (56, 222), (94, 227), (109, 240),
                (102, 256), (86, 263), (67, 256)])
        stroke([(106, 228), (125, 246), (115, 213), (131, 219)])
        stroke([(138, 230), (143, 209), (152, 213), (162, 236), (179, 232)])
        cv2.ellipse(grey, (182, 219), (14, 17), 0, 0, 360, 0, 3)
        cv2.ellipse(grey, (222, 210), (14, 16), 0, 0, 360, 0, 3)
        self.assertIsNone(smooth(grey, 190, 286, 20))
        stroke([(242, 200), (247, 196), (257, 179), (255, 135), (290, 209),
                (285, 180), (299, 177), (317, 194), (334, 184)])
        stroke([(239, 155), (254, 205), (265, 211), (282, 206)])
        result = smooth(grey, 190, 286, 20)
        self.assertEqual((result['mark'], result['text']), ('smooth', 'Smooth'))
        self.assertEqual(normalize('Smooth'), 'smooth')
        grey[:, :105] = 255
        self.assertIsNone(smooth(grey, 190, 286, 20))

    def test_underlined_speed_without_a_beat_symbol(self):
        from unittest.mock import patch
        from bench.audit_markings import check_exports
        from bench.test_abc_roundtrip import _note
        from scorereader.abc_export import to_abc
        from scorereader.expression import normalize
        from scorereader.music import musicxml
        from scorereader.tempo_heading import speeds

        grey = np.full((420, 850), 255, np.uint8)
        for x, y, w, h in ((45, 119, 20, 34), (68, 114, 25, 32), (110, 100, 20, 38),
                           (136, 123, 15, 25), (154, 116, 35, 18)):
            grey[y:y+h, x:x+w] = 0
        with patch('scorereader.ocr._line', return_value=[('84', 0, 46, 88), ('bpm', 54, 134, 89)]) as words:
            self.assertEqual(speeds(grey, 190, 282, 20), [])
            words.assert_not_called()
            cv2.line(grey, (39, 175), (100, 152), 0, 3)
            mark, = speeds(grey, 190, 282, 20)
            self.assertEqual((mark['mark'], mark['text']), ('tempo', '84 bpm'))
            for text in ('84', '3 bpm', '72 bpn', '104 bpm extra', '67 bpm?'):
                words.return_value = [(text, 0, 100, 88)]
                self.assertEqual(speeds(grey, 190, 282, 20), [])
            words.side_effect = [[(rate, 0, 100, 88)] for rate in ('84 bpm', '94 bpm', '84 bpm')]
            self.assertEqual(speeds(grey, 190, 282, 20), [])
        for text in ('67 bpm', '120 BPM'):
            self.assertEqual(normalize(text), 'tempo')
            tempo = dict(mark='tempo', text=text, onset=0, placement='above', voice=1)
            parts = [[dict(notes=[_note(0, 1, 1, 'B', 4)], markings=[tempo], clef='G', key=0)]]
            self.assertIn(text, musicxml(parts))
            self.assertIn(text, to_abc(parts))
            self.assertEqual(check_exports(parts, {}), {})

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
