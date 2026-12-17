"""Check short choral responses in small PDF images."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import cli


class ShortSystemTest(unittest.TestCase):
    def is_noise(self, *, bar=True, shift=0, count=2, right=640, closing=0):
        grey = np.full((900, 1600), 255, np.uint8)
        for top in (250, 450)[:count]:
            for y in range(top, top + 65, 16):
                cv2.line(grey, (180, y), (right, y), 0, 2)
            for x in (right, right - 8)[:closing]:
                cv2.line(grey, (x, top), (x, top + 64), 0, 2)
            for x in ((380, 530) if right > 550 else (290, 400)):
                x += shift if top == 450 else 0
                cv2.ellipse(grey, (x, top + 40), (10, 7), -20, 0, 360, 0, 3)
                cv2.line(grey, (x + 10, top + 38), (x + 10, top - 16), 0, 2)
        if bar and count == 2:
            cv2.line(grey, (180, 250), (180, 514), 0, 2)
        staves = cli.find_staves(grey)
        self.assertEqual(len(staves), count)
        pg = SimpleNamespace(width=612, height=792, lines=[], rects=[], curves=[],
                             images=[dict(width=200, height=130)])
        with patch('pdfplumber.open') as pdf, patch.object(Path, 'is_file', return_value=True):
            pdf.return_value.__enter__.return_value.pages = [pg]
            return cli._is_pdf_cover_illustration_noise(Path('response.pdf'), 1, grey, staves)

    def test_short_response(self):
        self.assertFalse(self.is_noise())

    def test_separate_rows(self):
        self.assertTrue(self.is_noise(bar=False))

    def test_unaligned_marks(self):
        self.assertTrue(self.is_noise(shift=65))

    def test_single_row(self):
        self.assertTrue(self.is_noise(count=1))

    def test_single_closing_bar(self):
        self.assertTrue(self.is_noise(count=1, closing=1))

    def test_short_response_with_double_bar(self):
        self.assertFalse(self.is_noise(count=1, right=460, closing=2))


if __name__ == '__main__':
    unittest.main()
