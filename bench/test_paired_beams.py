"""Check thin stems between a pair of beams in unison."""
import unittest

import numpy as np

from scorereader.symbols import restore_unison_stems


class PairedBeamTest(unittest.TestCase):
    def setUp(self):
        ink = np.zeros((220, 240), dtype=np.uint8)
        ink[39:49, 92:163] = 1
        ink[171:181, 68:139] = 1
        grey = 255 - ink * 255
        self.heads = []
        for x in (80, 150):
            grey[49:110, x+11:x+13] = 175
            down = dict(direction='down', x=x-12, end=176, length=66, marks=[dict(beam=True)])
            self.heads.append(dict(staff=0, cx=x, cy=110, hollow=False, stems=[down], tails={'down': 1}))
        self.layers = dict(ink=ink, grey=grey, staves=[dict(space=20)], strokes=[dict(slim=False)],
                           _handwritten_page=True)

    def test_two_complete_stems(self):
        restore_unison_stems(self.layers, self.heads, {0: []})
        for head in self.heads:
            self.assertEqual(head['tails'], dict(up=1, down=1))
            self.assertEqual(len(head['stems']), 2)
            self.assertEqual(head['stems'][1]['end'], 44)

    def test_keep_a_single_voice(self):
        restore_unison_stems(self.layers, self.heads, {0: [114]})
        self.assertEqual(len(self.heads[0]['stems']), 1)
        self.layers['grey'][56:94, 150:185] = 255
        restore_unison_stems(self.layers, self.heads, {0: []})
        self.assertTrue(all(len(h['stems']) == 1 for h in self.heads))

    def test_reject_a_thin_line_or_a_missing_beam(self):
        self.layers['ink'][39:46] = 0
        restore_unison_stems(self.layers, self.heads, {0: []})
        self.assertEqual(len(self.heads[1]['stems']), 1)
        self.layers['ink'][39:46, 92:163] = 1
        self.layers['ink'][171:181] = 0
        restore_unison_stems(self.layers, self.heads, {0: []})
        self.assertEqual(len(self.heads[0]['stems']), 1)
