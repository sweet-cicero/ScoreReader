"""Read two synthetic score images and check both exports against the printed marks."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from bench import drawn_check
from bench.audit_markings import check_exports, page_marks


class ScanMarkingsTest(unittest.TestCase):
    def read(self, image):
        staves = drawn_check.find_staves(image)
        systems = drawn_check.find_systems(image, staves)
        result = drawn_check.read_page(*drawn_check.clean_page(image, staves, systems))
        self.assertEqual(len(result['notes']), 16)
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        return page_marks(result)

    def test_no_breath_letters_need_an_arc(self):
        from scorereader.expression import normalize
        from scorereader.page import _no_breaths

        grey = np.full((240, 560), 255, np.uint8)
        staff = dict(left=20, right=530, space=24, lines=[[(20, 175), (530, 175)]])
        cv2.polylines(grey, [np.int32([(221, 111), (221, 82), (242, 109), (242, 82)])], False, 150, 3)
        cv2.line(grey, (251, 81), (251, 114), 160, 3)
        for y in (89, 106):
            cv2.ellipse(grey, (251, y), (22, 9), 0, -90, 90, 155, 3)
        self.assertEqual(_no_breaths(grey, staff), [])
        cv2.ellipse(grey, (245, 151), (47, 23), 0, 184, 354, 117, 3)
        mark, = _no_breaths(grey, staff)
        self.assertEqual((mark['mark'], mark['text']), ('no-breath', 'NB'))
        self.assertLess(mark['target_x'], mark['x'])
        self.assertEqual(normalize('NB', direction=True), 'no-breath')
        self.assertIsNone(normalize('NB'))
        word = grey.copy()
        cv2.line(word, (286, 84), (286, 113), 160, 4)
        self.assertEqual(_no_breaths(word, staff), [])
        joined = grey.copy()
        cv2.line(joined, (270, 89), (288, 89), 160, 4)
        cv2.line(joined, (288, 89), (288, 112), 160, 4)
        self.assertEqual(_no_breaths(joined, staff), [])
        grey[:120, 216:246] = 255
        self.assertEqual(_no_breaths(grey, staff), [])

    def test_stroke_left_of_sharp(self):
        from scorereader.symbols import _glued_whole

        mask = np.ones((33, 70), dtype=np.uint8)
        layers = dict(space=28, head=(34.5, 24), thick=mask, holes=np.zeros_like(mask))
        mark = dict(x0=0, x1=69, y0=0, y1=32, blob=1)
        strokes = [dict(mid=-3, past=17, slim=17), dict(mid=-8, past=15, slim=15),
                   dict(mid=63, past=63, slim=63, length=79, inked=63), None]
        with patch('scorereader.symbols._way', side_effect=strokes):
            self.assertIsNone(_glued_whole(layers, mark))

    def test_flag_tip_between_two_voices(self):
        from scorereader.symbols import _share_stems

        def head(x, y, radius, blob, stems):
            return dict(kind='head', cx=x, cy=y, x0=x - radius, x1=x + radius,
                        y0=y - radius, y1=y + radius, blob=blob, stems=stems)

        stem_up = dict(direction='up', x=110, end=30)
        stem_down = dict(direction='down', x=90, end=190)
        high = head(100, 100, 10, 1, [stem_up, stem_down])
        low = head(100, 120, 10, 1, [stem_up, stem_down])
        tip = head(94, 174, 6, 2, [dict(direction='up', x=102, end=90)])
        _share_stems([high, low, tip], 20)
        self.assertEqual(high['stems'], [stem_up])
        self.assertEqual(low['stems'], [stem_down])

    def test_unmarked_score(self):
        self.assertEqual(self.read(drawn_check.draw()), [])

    def test_dynamics_and_articulations(self):
        image = drawn_check.draw()
        for x, mark in [(297, 'p'), (650, 'mf'), (905, 'ff')]:
            cv2.putText(image, mark, (x, 470), cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC,
                        1.1, 0, 2, cv2.LINE_AA)
        for end in (446, 474):
            cv2.line(image, (370, 460), (610, end), 0, 2, cv2.LINE_AA)
        cv2.polylines(image, [np.int32([(455, 271), (485, 281), (455, 291)])], False, 0, 2)
        cv2.circle(image, (670, 290), 4, 0, -1)

        marks = self.read(image)
        self.assertCountEqual([(m['mark'], m['staff'], m['voice'], m['bar'], m['onset'], m['placement'])
                               for m in marks], [
            ('p', 0, 1, 0, 0, 'below'), ('crescendo', 0, 1, 0, 1, 'below'),
            ('mf', 0, 1, 1, 0.5, 'below'), ('ff', 0, 1, 2, 0, 'below'),
            ('accent', 0, 1, 0, 2, 'above'), ('staccato', 0, 1, 1, 0.5, 'above'),
        ])
        wedge = next(m for m in marks if m['mark'] == 'crescendo')
        self.assertEqual((wedge['end_bar'], wedge['end_onset']), (1, 0))


if __name__ == '__main__':
    unittest.main()
