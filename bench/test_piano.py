"""Check whole notes on small staves below a choir."""
import unittest

import cv2
import numpy as np

from scorereader import piano


class PianoTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(system=0, space=24)] * 4
        self.ink = np.zeros((340, 300), np.uint8)
        for y in (80, 240):
            rows = list(range(y - 40, y + 41, 20))
            self.staves.append(dict(system=0, space=20, x0=0, x1=300, rows=rows))
            for row in rows:
                cv2.line(self.ink, (0, row), (299, row), 1, 2)
        self.layers = dict(ink=self.ink, staves=self.staves)
        self.clefs = ['G', 'G', 'G', 'F', 'G', 'F']

    def ring(self, x, y, line=False):
        cv2.ellipse(self.ink, (x, y), (14, 9), 0, 0, 360, 1, -1)
        cv2.ellipse(self.ink, (x, y), (5, 7), -14, 0, 360, 0, -1)
        if line:
            cv2.line(self.ink, (x - 15, y), (x + 15, y), 1, 2)

    def test_small_piano_pair(self):
        self.assertEqual(piano.reduced_pairs(self.staves, self.clefs), [(4, 5)])
        self.assertEqual(piano.reduced_pairs(self.staves, ['G'] * 6), [])
        self.staves[-1]['space'] = 24
        self.assertEqual(piano.reduced_pairs(self.staves, self.clefs), [])

    def test_chord_and_single_ring(self):
        self.ring(100, 110)
        self.ring(100, 130)
        self.ring(101, 240, line=True)
        self.ring(220, 240, line=True)
        notes = piano.whole_notes(self.layers, [], [(4, 5)])
        self.assertCountEqual([(n['staff'], n['place']) for n in notes], [(4, -3), (4, -5), (5, 0)])
        self.assertEqual(piano.whole_notes(self.layers, notes, [(4, 5)]), [])

    def test_second_on_a_shared_stem(self):
        for x, y in ((90, 120), (110, 110)):
            cv2.ellipse(self.ink, (x, y), (12, 6), -30, 0, 360, 1, -1)
            cv2.ellipse(self.ink, (x, y), (10, 3), -30, 0, 360, 0, -1)
        for row in self.staves[4]['rows']:
            cv2.line(self.ink, (0, row), (299, row), 1, 2)
        cv2.line(self.ink, (100, 40), (100, 120), 1, 2)
        bass = dict(staff=5, cx=94, hollow=True)

        def read(heads):
            return piano.paired_halves(self.layers, heads, [(4, 5)], {4: [50, 180]})

        self.assertEqual(read([]), [])
        notes = read([bass])
        self.assertEqual([n['place'] for n in notes], [-4, -3])
        self.assertEqual([n['stems'][0]['x'] for n in notes], [100, 100])
        self.assertEqual(read([bass] + notes), [])
        self.ink[:, 103:] = 0
        for row in self.staves[4]["rows"]:
            cv2.line(self.ink, (103, row), (299, row), 1, 2)
        self.assertEqual(read([bass]), [])
