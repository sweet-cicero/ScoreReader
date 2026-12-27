"""Check short choral responses in small PDF images."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import cli


class SystemLinkTest(unittest.TestCase):
    def test_ignore_a_footer_ornament_on_an_unused_staff(self):
        from scorereader.systems import _ruled_footer

        ink = np.zeros((220, 680), np.uint8)
        staff = dict(left=40, right=640, space=12, lines=[])
        for y in range(100, 149, 12):
            ink[y, 40:641] = 1
            staff['lines'].append([(40, y), (640, y)])
        cv2.circle(ink, (340, 124), 6, 1, -1)
        self.assertFalse(_ruled_footer(ink, staff))
        for y in (60, 88, 116, 144):
            cv2.ellipse(ink, (340, y), (24, 18), 0, 0, 360, 1, 3)
        self.assertTrue(_ruled_footer(ink, staff))
        cv2.circle(ink, (135, 118), 8, 1, -1)
        self.assertFalse(_ruled_footer(ink, staff))

    def test_continuous_choir_line_with_a_mark_above_it(self):
        from scorereader.systems import group_staves

        links = [dict(opening=0, bars=0, aligned=0.66, step=0.8, weight=1, shadow=True) for _ in range(9)]
        links[-1].update(bars=3, weight=2, step=0.45)
        links[-2].update(step=0.4, weight=0)
        self.assertEqual(group_staves(links, 10), [list(range(10))])
        links[4]['step'] = 0.02
        self.assertNotEqual(group_staves(links, 10), [list(range(10))])

    def test_single_margin_stroke_between_chant_lines(self):
        from scorereader.systems import group_staves

        links = [dict(opening=0, bars=0, aligned=None, step=0.06, weight=0) for _ in range(7)]
        links[1].update(opening=0.76, step=None, weight=2)
        self.assertEqual(group_staves(links, 8), [[i] for i in range(8)])
        links[1]['bars'] = 2
        self.assertIn([1, 2], group_staves(links, 8))


class ShortSystemTest(unittest.TestCase):
    def draw_response(self, *, bar=True, shift=0, count=2, right=640, closing=0, notes=True):
        grey = np.full((900, 1600), 255, np.uint8)
        for i, top in enumerate((250, 450)[:count]):
            for y in range(top, top + 65, 16):
                cv2.line(grey, (180, y), (right, y), 0, 2)
            end = closing[i] if isinstance(closing, tuple) else closing
            for x in (right, right - 8)[:end]:
                cv2.line(grey, (x, top), (x, top + 64), 0, 2)
            if not notes:
                continue
            columns = (380, 530) if right > 550 else (290, 400)
            if right <= 430:
                columns = (314,)
            for x in columns:
                x += shift if i else 0
                cv2.ellipse(grey, (x, top + 40), (10, 7), -20, 0, 360, 0, 3)
                cv2.line(grey, (x + 10, top + 38), (x + 10, top - 16), 0, 2)
        if bar and count == 2:
            cv2.line(grey, (180, 250), (180, 514), 0, 2)
        return grey

    def is_noise(self, *, count=2, **kwargs):
        grey = self.draw_response(count=count, **kwargs)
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

    def test_narrow_choir_response(self):
        self.assertFalse(self.is_noise(right=460, closing=2))
        grey = self.draw_response(right=460, closing=2)
        self.assertEqual(cli.find_systems(grey, cli.find_staves(grey)), [[0, 1]])

    def test_one_beat_response(self):
        self.assertFalse(self.is_noise(right=355, closing=2))
        for kwargs in (dict(count=1), dict(shift=20), dict(notes=False), dict(bar=False)):
            with self.subTest(**kwargs):
                self.assertEqual(cli.find_staves(self.draw_response(right=355, closing=2, **kwargs)), [])

    def test_narrow_unrelated_rows(self):
        for kwargs in (dict(closing=1), dict(closing=(2, 1)), dict(closing=2, bar=False),
                       dict(closing=2, shift=32), dict(closing=2, notes=False)):
            with self.subTest(**kwargs):
                self.assertEqual(cli.find_staves(self.draw_response(right=460, **kwargs)), [])

    def test_short_response_with_double_bar(self):
        self.assertFalse(self.is_noise(count=1, right=460, closing=2))


class OpeningSystemTest(unittest.TestCase):
    def groups(self, offset, different=False, short=False):
        grey = np.full((1050, 1100), 255, np.uint8)
        staves = []
        for j, y in enumerate((50, 280, 440, 570, 730, 860)):
            x = 50 - offset if j == 1 else 50
            end = x + (750 if j == 1 and short else 1000)
            lines = [[(x, y + 20 * k), (end, y + 20 * k)] for k in range(5)]
            for a, b in lines:
                cv2.line(grey, a, b, 0, 2)
            staves.append(dict(left=x, right=end, lines=lines, space=20.0))
            columns = [210, 252, 329, 478, 559, 647, 727, 818, 894]
            if j == 1 and different:
                columns = [280, 373, 427, 541, 611, 754, 805, 943]
            if j >= 2:
                columns = columns[4:]
            for u in columns:
                if x + u <= end:
                    cv2.ellipse(grey, (x + u, y + 38), (12, 8), -20, 0, 360, 0, -1)
                    cv2.line(grey, (x + u + 11, y + 35), (x + u + 11, y - 14), 0, 3)
            if j in (3, 5):
                cv2.line(grey, (x, y - 130), (x, y + 80), 0, 3)
        return [len(group) for group in cli.find_systems(grey, staves)]

    def test_one_pair_across_several_verses(self):
        for offset in (-15, 15):
            with self.subTest(offset=offset):
                self.assertEqual(self.groups(offset), [2, 2, 2])

    def test_separate_verses_before_choir(self):
        self.assertEqual(self.groups(15, different=True), [1, 1, 2, 2])

    def test_short_second_verse(self):
        self.assertEqual(self.groups(15, short=True), [1, 1, 2, 2])

    def test_indented_second_verse(self):
        self.assertEqual(self.groups(25), [1, 1, 2, 2])


if __name__ == '__main__':
    unittest.main()
