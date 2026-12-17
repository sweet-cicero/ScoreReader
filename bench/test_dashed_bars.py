"""Check the bar numbers of printed dynamics after dashed barlines."""
import unittest
from bisect import bisect_right

import numpy as np

from scorereader.dynamics import attach
from scorereader.symbols import bar_lines


class DashedBarsTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(system=0, space=18, rows=list(range(y, y + 73, 18)), x0=10, x1=500)
                       for y in (20, 200)]
        self.lines = np.zeros((300, 520), np.uint8)
        for staff in self.staves:
            self.lines[staff['rows'], 10:501] = 1
        self.ink = self.lines.copy()
        self.layers = dict(space=18, staves=self.staves, ink=self.ink, lines=self.lines)

    def draw(self, staff, x, count=3):
        top = self.staves[staff]['rows'][0]
        step = 72 // count
        for y in range(top, top + 72, step):
            self.ink[y:y + step // 2, x - 1:x + 2] = 1

    def test_shared_bars(self):
        for i, staff in enumerate(self.staves):
            self.draw(i, 150 + i)
            self.draw(i, 400 - i, 4)
            self.ink[staff['rows'][0]:staff['rows'][-1] + 1, 269:272] = 1
        edges = bar_lines(self.layers, [])
        self.assertEqual(edges, {0: [150, 270, 400], 1: [151, 270, 399]})
        self.staves[0]['barlines'] = edges[0]
        notes = [dict(x=x, voice=1, onset=0, length=1) for x in (100, 200, 300, 450)]
        bars = {0: [dict(notes=[]) for _ in range(len(edges[0]) + 1)]}
        for note in notes:
            bars[0][bisect_right(edges[0], note['x'])]['notes'].append(note)
        mark, = attach(self.staves, bars, [dict(x=300, y=5, mark='mf')])
        self.assertEqual((mark['bar'], mark['onset']), (2, 0))

    def test_unrelated_marks(self):
        self.draw(0, 150)
        self.draw(1, 200)
        for staff in self.staves:
            y = staff['rows'][0]
            self.ink[y:y + 36, 300:302] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_different_systems(self):
        self.staves[1]['system'] = 1
        self.draw(0, 180)
        self.draw(1, 180)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})


if __name__ == '__main__':
    unittest.main()
