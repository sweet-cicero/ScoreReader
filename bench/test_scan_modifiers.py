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
    def test_hairpin_and_nearby_tempo_change(self):
        staff = dict(lines=[100, 110, 120, 130, 140], x0=20, x1=330)
        mark = dict(mark='crescendo', x=40, x2=94, y=73)
        words = [dict(text='poco', x0=102, x1=147, top=60, bottom=80)]
        scan_modifiers.hairpin_words(words, [mark], [staff])
        self.assertEqual(mark.pop('modifier'), 'poco')
        words.append(dict(text='rit.', x0=155, x1=190, top=60, bottom=80))
        scan_modifiers.hairpin_words(words, [mark], [staff])
        self.assertNotIn('modifier', mark)

    def test_hairpin_with_damaged_text_needs_two_parallel_copies(self):
        rows = (40, 200, 360, 520)
        ink = np.zeros((670, 330), np.uint8)
        for y in rows[:3]:
            cv2.putText(ink, 'poco', (112, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.84, 1, 2)
        words = [dict(text=t, x0=34, x1=183, top=y - 15, bottom=y + 17)
                 for t, y in zip(('~poco', '=poco', '~pogo'), rows)]
        staves = [dict(rows=[y + 42 + j * 14 for j in range(5)], x0=10, x1=320, system=0) for y in rows]
        for count, expected in [(1, [0]), (3, [0, 1, 2])]:
            hairpins = [dict(mark='crescendo', x=35, x2=108, y=y) for y in rows]
            scan_modifiers.hairpin_words(words[:count], hairpins, staves, ink)
            self.assertEqual([j for j, m in enumerate(hairpins) if 'modifier' in m], expected)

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
