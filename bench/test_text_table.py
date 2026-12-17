"""Keep text tables out of the score reader."""
from types import SimpleNamespace
import unittest

from scorereader.cli import _is_digital_prose_pg


def _grid():
    rects = [dict(x0=x, top=y, width=45, height=0.5)
             for y in range(0, 150, 15) for x in range(0, 225, 45)]
    rects += [dict(x0=x, top=y, width=0.5, height=15)
              for y in range(0, 135, 15) for x in range(0, 270, 45)]
    return SimpleNamespace(lines=[], rects=rects, curves=[], images=[])


class TextTableTest(unittest.TestCase):
    def setUp(self):
        self.page = _grid()
        self.chars = [dict(fontname='ABCDEF+TimesNewRomanPSMT', text=c) for c in 'Monday - Sunday ' * 40]

    def test_calendar(self):
        self.chars.append(dict(fontname='Symbol', text='\uf0b7'))
        self.assertTrue(_is_digital_prose_pg(self.page, self.chars))

    def test_staff_under_table(self):
        self.page.rects.extend(dict(x0=10, top=y, width=200, height=0.5) for y in range(200, 225, 5))
        self.assertFalse(_is_digital_prose_pg(self.page, self.chars))

    def test_music_symbols(self):
        for font, text in [('Sonata', 'q'), ('Unknown', 'a'), ('Arial', '♯'), ('Arial', '\ue000')]:
            with self.subTest(font=font, text=text):
                chars = self.chars + [dict(fontname=font, text=text)]
                self.assertFalse(_is_digital_prose_pg(self.page, chars))

    def test_music_insert(self):
        for field in ('images', 'curves', 'lines'):
            with self.subTest(field=field):
                page = _grid()
                getattr(page, field).append({})
                self.assertFalse(_is_digital_prose_pg(page, self.chars))
