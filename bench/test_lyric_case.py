"""Check capitalization when the lyric readers agree on the printed letters."""

import unittest

import numpy as np

from scorereader import ocr


class LyricCaseTests(unittest.TestCase):
    def read_row(self, first='Look', offset=0):
        band = dict(top=40., bottom=70., x0=20., x1=550.)
        grey = np.full((120, 640), 255, dtype=np.uint8)
        known = dict.fromkeys(('look', 'and', 'see', 'stars'), 10)

        def read(size):
            net = size <= -ocr.ENH_LYRICNET
            words = ('look', 'and', 'see', 'stars') if net else (first, 'and', 'see', 'Stars')
            result = []
            for i, word in enumerate(words):
                x = 50. + 110 * i + (offset if net else 0)
                confidence = 98. if net else (48., 90., 71., 90.)[i]
                result.append((word, x, x + 80., confidence))
            return result

        return ocr._pick(read, grey, band, known, more=(-ocr.ENH_LYRICNET - ocr.HIGH,))

    def test_keep_case_and_lyricnet_positions(self):
        row = self.read_row(offset=4)
        self.assertEqual([s['text'] for s in row], ['Look', 'and', 'see', 'Stars'])
        self.assertEqual(row[0]['x0'], 54.)
        self.assertEqual(row[0]['sure'], 98.)
        self.assertEqual(self.read_row(first='LOOK')[0]['text'], 'LOOK')

    def test_ignore_wrong_position_or_letters(self):
        self.assertEqual(self.read_row(offset=74)[0]['text'], 'look')
        self.assertEqual(self.read_row(first='Book')[0]['text'], 'look')
        self.assertEqual(self.read_row(first='lOoK')[0]['text'], 'look')
