"""Check handwritten half notes and displaced whole notes on two staves."""

import unittest

import cv2
import numpy as np

from scorereader import paired_notes


def _head(x, place, stem, hollow=True, staff=0):
    return dict(staff=staff, cx=x, cy=100 + staff * 150 - 10 * place, place=place, hollow=hollow,
                stems=[dict(direction=stem)] if stem else [], hole=0.2 if hollow else 0, tails={})


class PairedNotesTests(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((400, 500), np.uint8)
        staves = [dict(x0=10, x1=450, space=20, system=0, number=i,
                       rows=[y + 150 * i for y in (60, 80, 100, 120, 140)]) for i in (0, 1)]
        self.layers = dict(ink=self.ink, staves=staves, _handwritten_page=True)
        self.bars = {0: [], 1: []}
        self.top = [_head(100, -2, 'down', False), _head(200, -3, 'down'), _head(330, -2, None)]
        self.lower = [_head(80, 2, None, staff=1), _head(305, 0, None, staff=1)]
        cv2.circle(self.ink, (80, 110), 8, 1, 3)
        for x in (305, 330):
            cv2.circle(self.ink, (x, 120), 9, 1, 3)
        self.ink[119:122, :] = 1

    def test_displaced_second_and_two_whole_notes_in_unison(self):
        first, twin = paired_notes.recover(self.layers, self.top + self.lower, self.bars)
        self.assertEqual((first['cx'], first['place']), (80, -1))
        self.assertEqual((twin['cx'], twin['place']), (305, -2))
        self.assertTrue(self.top[0]['hollow'])

    def test_no_closed_head(self):
        self.ink[:, :100] = 0
        self.assertEqual(paired_notes.recover(self.layers, self.top + self.lower, self.bars), [])
        self.assertFalse(self.top[0]['hollow'])

    def test_unmatched_barlines(self):
        self.bars[0].append(250)
        self.assertEqual(paired_notes.recover(self.layers, self.top + self.lower, self.bars), [])

    def test_no_unison_without_the_second_head(self):
        self.ink[:, 290:317] = 0
        first, = paired_notes.recover(self.layers, self.top + self.lower, self.bars)
        self.assertEqual(first['place'], -1)

    def test_two_broken_upstems_on_a_repeated_chord(self):
        row = [_head(x, p, 'down', False) for x in (100, 200) for p in (0, -2)]
        for h in row:
            h['stems'][0]['x'] = h['cx'] - 10
        fragments = [dict(x=x, y0=45, y1=71, slim=True) for x in (110, 210)]
        for other in ([], [dict(fragments[1], slim=False)], [dict(fragments[1], y0=62)],
                      [fragments[1], fragments[1]]):
            paired_notes._broken_upstems(row, fragments[:1] + other, 20)
            self.assertTrue(all(h['stems'][0]['direction'] == 'down' for h in row))
        paired_notes._broken_upstems(row, fragments, 20)
        self.assertEqual([h['stems'][0]['direction'] for h in row], ['up', 'down', 'up', 'down'])
        self.assertEqual(row[0]['tails'], {'up': 0})

    def test_half_chord_requires_an_opening_and_aligned_notes(self):
        pair = [_head(100, 0, 'up', False), _head(105, -2, 'down', False)]
        top = [pair, [_head(210, 1, 'up')], [_head(320, 2, 'up')]]
        lower = [[_head(x, 0, 'down')] for x in (100, 210, 320)]
        paired_notes._half_chords(top, lower, 20)
        self.assertFalse(any(h['hollow'] for h in pair))
        pair[0]['hole'] = 0.04
        lower[1][0]['cx'] = 170
        paired_notes._half_chords(top, lower, 20)
        self.assertFalse(any(h['hollow'] for h in pair))
        lower[1][0]['cx'] = 210
        paired_notes._half_chords(top, lower, 20)
        self.assertTrue(all(h['hollow'] for h in pair))

    def test_ledger_note_keeps_a_connected_stem(self):
        high = _head(100, 7, 'up', staff=1)
        high['stems'][0].update(lost=True, x=110)
        high['y0'] = 170
        bottom = [[high, _head(100, -4, 'down', staff=1)], [_head(200, 0, 'down', staff=1)],
                  [_head(300, 1, 'down', staff=1)]]
        self.ink[125:170, 110] = 1
        paired_notes._lost_stem(self.ink, bottom, 20)
        self.assertTrue(high['stems'])
        self.ink[162:170, 110] = 0
        paired_notes._lost_stem(self.ink, bottom, 20)
        self.assertFalse(high['stems'])
