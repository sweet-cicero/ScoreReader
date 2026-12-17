"""Check which PDF layer supplies the printed score."""
import unittest
from types import SimpleNamespace

from pdfminer.layout import LTChar, LTImage
from pdfminer.pdftypes import PDFStream

from scorereader.vector import covered_score


class OverlayTest(unittest.TestCase):
    def test_drawing_order(self):
        char = LTChar.__new__(LTChar)
        char.set_bbox((100, 200, 112, 215))
        chars = [char] * 10
        image = LTImage('scan', PDFStream({}, b''), (50, 170, 550, 240))
        page = SimpleNamespace(images=[image], width=600, height=800, layout=[image, *chars])
        self.assertFalse(covered_score(page))
        page.layout = [*chars, image]
        self.assertTrue(covered_score(page))
        image.imagemask = True
        self.assertFalse(covered_score(page))
        image.imagemask = False
        image.set_bbox((100, 190, 120, 230))
        self.assertFalse(covered_score(page))
