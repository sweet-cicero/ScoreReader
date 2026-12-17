"""Check the staff direction in sideways photographs."""
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import cli


def _sheet(clefs):
    page = np.full((1600, 1000), 255, dtype=np.uint8)
    for y in (200, 400, 720, 920):
        for i in range(5):
            cv2.line(page, (90, y + 15 * i), (910, y + 15 * i), 0, 2)
        if clefs:
            cv2.ellipse(page, (118, y + 37), (16, 19), 0, 0, 360, 0, 6)
            cv2.line(page, (116, y - 15), (124, y + 78), 0, 4)
        for x in (180, 380, 620, 820):
            cv2.ellipse(page, (x, y + 45), (10, 7), -15, 0, 360, 0, -1)
            cv2.line(page, (x + 10, y + 44), (x + 10, y + 3), 0, 2)
    return page


class PhotoOrientationTest(unittest.TestCase):
    def test_reverse_both_quarter_turns(self):
        for turn in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            with self.subTest(turn=turn):
                page = _sheet(True)
                with patch.object(cli, 'load', return_value=(cv2.rotate(page, turn), 'photo')):
                    ready = cli.prepare(Path('photo.jpg'), 1)
                self.assertEqual(len(ready['staves']), 4)
                np.testing.assert_array_equal(ready['grey'], cli.flat_paper(page))
                self.assertTrue(ready['places'])

    def test_keep_unmarked_lines_and_blank_paper(self):
        for page in (_sheet(False), np.full((1600, 1000), 255, dtype=np.uint8)):
            image = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
            with patch.object(cli, 'load', return_value=(image, 'photo')):
                ready = cli.prepare(Path('photo.jpg'), 1)
            self.assertFalse(ready['staves'])
            self.assertEqual(ready['grey'].shape, image.shape)

    def test_keep_portrait_and_pdf_pages(self):
        for filename, page in [('photo.jpg', _sheet(True)), ('scan.pdf', _sheet(True).T.copy())]:
            with patch.object(cli, 'load', return_value=(page, 'page')):
                ready = cli.prepare(Path(filename), 1)
            self.assertEqual(ready['grey'].shape, page.shape)
