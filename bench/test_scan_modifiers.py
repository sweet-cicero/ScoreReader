"""Check the reading order of handwritten dynamic modifiers."""
import unittest

import cv2
import numpy as np

from scorereader import scan_modifiers
from scorereader.vector_dynamics import text_marks


def _words():
    return [dict(text=text, x0=x, x1=x + w, top=y, bottom=y + h) for text, x, w, y, h in (
        ('cresc.', 1002, 162, 209, 35), ('poco', 795, 136, 221, 49), ('a', 732, 31, 228, 25),
        ('poce', 561, 116, 229, 48))]


class ScanModifierTest(unittest.TestCase):
    def test_two_uncertain_copies_need_open_and_closed_letter_shapes(self):
        words = _words()
        words[1]['text'], words[3]['text'] = 'poce', 'poes'
        ink = np.zeros((300, 1200), np.uint8)
        for word in words[1], words[3]:
            x, y = word['x0'], word['top']
            for i in range(4):
                cv2.ellipse(ink, (x + 13 + i * 30, y + 16), (9, 11), 0, 50 if i == 2 else 0,
                            310 if i == 2 else 360, 1, 4)
            cv2.line(ink, (x + 5, y + 6), (x + 5, y + 45), 1, 4)
        changes, _ = text_marks(words)
        scan_modifiers.extend(words, changes, ink)
        self.assertEqual(changes[0]['text'], 'poco a poco cresc.')
        cv2.ellipse(ink, (x + 73, y + 16), (9, 11), 0, 0, 360, 1, 4)
        changes, _ = text_marks(words)
        scan_modifiers.extend(words, changes, ink)
        self.assertEqual(changes[0]['text'], 'cresc.')

    def test_slope_and_one_uncertain_letter(self):
        words = _words()
        changes, _ = text_marks(words)
        scan_modifiers.extend(words, changes)
        change, = changes
        self.assertEqual(change['text'], 'poco a poco cresc.')
        self.assertEqual(change['box'], [561, 209, 1164, 277])
        self.assertEqual((change['x'], change['y']), (1083, 226.5))

    def test_different_words_or_lines(self):
        for i, fields in [(1, dict(text='poce')), (2, dict(text='o')), (3, dict(text='pace')),
                          (3, dict(top=170, bottom=218)), (3, dict(x0=315, x1=441))]:
            words = _words()
            words[i].update(fields)
            changes, _ = text_marks(words)
            scan_modifiers.extend(words, changes)
            self.assertEqual(changes[0]['text'], 'cresc.')
