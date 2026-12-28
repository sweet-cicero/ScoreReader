"""Check light handwriting across the space between systems."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import expression, markings
from scorereader.pencil_directions import directions


class PencilDirectionsTest(unittest.TestCase):
    def setUp(self):
        self.staff = dict(space=20, left=40, right=1100, lines=[[(40, 280), (1100, 280)]])
        self.page = np.full((400, 1200), 252, np.uint8)
        cv2.line(self.page, (40, 280), (1100, 280), 0, 3)

    def write(self, text, value=224, thickness=4):
        cv2.putText(self.page, text, (340, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.1, value, thickness)

    @patch('scorereader.ocr.available', return_value=True)
    def test_slow_on_last_above_the_final_note(self, available):
        self.write('SLOW ON LAST')
        with patch('scorereader.ocr._line', return_value=[('Slow on Last', 12, 401, 82)]):
            cue, = directions(self.page, self.staff)
        self.assertEqual(cue['text'], 'SLOW ON LAST')
        self.assertEqual(cue['mark'], expression.normalize(cue['text'], direction=True))
        staff = dict(rows=[280, 300, 320, 340, 360], x0=40, x1=1100, system=0)
        notes = [dict(x=x, onset=i, length=1, voice=1, step='D', midi=62, alter=0, octave=4)
                 for i, x in enumerate((180, 350, 580))]
        bars = [dict(notes=notes, clef='G', key=0, system=0)]
        mark, = markings.attach([staff], {0: bars}, [dict(cue, staff=0)])
        self.assertEqual((mark['onset'], mark['placement']), (2, 'above'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    @patch('scorereader.ocr.available', return_value=True)
    def test_keep_dark_text_and_unrelated_pencil_out_of_the_score(self, available):
        self.write('SLOW ON LAST', value=20)
        with patch('scorereader.ocr._line') as read:
            self.assertEqual(directions(self.page, self.staff), [])
            read.assert_not_called()
        self.write('COUNT EACH BEAT')
        with patch('scorereader.ocr._line', return_value=[('COUNT EACH BEAT', 1, 230, 90)]):
            self.assertEqual(directions(self.page, self.staff), [])

    @patch('scorereader.ocr.available', return_value=True)
    def test_stagger_breathing_needs_both_words(self, available):
        self.write('stagger  breathing', thickness=1)
        with patch('scorereader.ocr._line', side_effect=[[('stagger', 9, 117, 91)], [('breathing', 9, 147, 86)]]):
            cue, = directions(self.page, self.staff)
        self.assertEqual(cue['mark'], 'stagger-breathing')
        self.assertLess(abs(cue['target_x'] - 340), 10)
        self.assertLess(cue['target_x'], cue['x'])
        with patch('scorereader.ocr._line', side_effect=[[('stagger', 9, 117, 91)], [('the', 9, 101, 88)], []]):
            self.assertEqual(directions(self.page, self.staff), [])

    def test_shared_breathing_instruction_above_two_parts(self):
        staff = dict(rows=[280, 300, 320, 340, 360], x0=40, x1=1100, system=0)
        notes = [dict(x=200 - v * 3, onset=0, length=1, voice=v, step='D', midi=74 - 12 * v,
                      alter=0, octave=5 - v) for v in (1, 2)]
        bars = [dict(notes=notes, clef='G', key=0, system=0)]
        cue = dict(mark='stagger-breathing', staff=0, x=404, y=223, target_x=150, text='Stagger breathing')
        mark, = markings.attach([staff], {0: bars}, [cue])
        self.assertEqual((mark['onset'], mark['voice'], mark['placement']), (0, 1, 'above'))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})

    def test_omit_unreadable_handwriting_without_ocr(self):
        self.write('SLOW ON LAST')
        with patch('scorereader.ocr.available', return_value=False), patch('scorereader.ocr._line') as read:
            self.assertEqual(directions(self.page, self.staff), [])
            read.assert_not_called()
