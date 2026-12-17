"""Check which PDF layer supplies the printed score."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pdfminer.layout import LTChar, LTImage
from pdfminer.pdftypes import PDFStream

from scorereader.vector import covered_score


class OverlayTest(unittest.TestCase):
    def test_rendered_size_for_each_rotation(self):
        from scorereader.cli import _pdf_page_sizes

        output = ''.join(f'Page {i} size: 792 x 612 pts\nPage {i} rot: {angle}\n'
                         for i, angle in enumerate((0, 90, 180, 270, -90), 1))
        with patch('scorereader.cli.subprocess.run', return_value=SimpleNamespace(stdout=output)):
            sizes = _pdf_page_sizes('rotated.pdf', 1, 5)
        self.assertEqual(sizes, {1: (792, 612), 2: (612, 792), 3: (792, 612), 4: (612, 792), 5: (612, 792)})

    def test_drawing_order(self):
        char = LTChar.__new__(LTChar)
        char.set_bbox((100, 200, 112, 215))
        chars = [char] * 10
        image = LTImage('scan', PDFStream({}, b''), (50, 170, 550, 240))
        page = SimpleNamespace(images=[image], width=600, height=800, layout=[image, *chars])
        self.assertFalse(covered_score(page))
        page.layout = [*chars, image]
        self.assertTrue(covered_score(page))
        self.assertFalse(covered_score(page, min_area=0.4))
        # The size and the drawing order must refer to the same image.
        large = LTImage('full', PDFStream({}, b''), (50, 70, 550, 740))
        page.layout = [large, *chars, image]
        self.assertFalse(covered_score(page, min_area=0.4))
        page.layout = [*chars, large]
        self.assertTrue(covered_score(page, min_area=0.4))
        page.layout = [*chars, image]
        image.imagemask = True
        self.assertFalse(covered_score(page))
        image.imagemask = False
        image.set_bbox((100, 190, 120, 230))
        self.assertFalse(covered_score(page))
