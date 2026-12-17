"""Check shared barlines on a tilted scan."""
import unittest

import cv2
import numpy as np

from scorereader.symbols import _add_sloping_bars, bar_lines


class TiltedBarsTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(system=0, space=20, rows=list(range(y, y + 81, 20)), x0=15, x1=580)
                       for y in (40, 280)]
        lines = np.zeros((400, 600), np.uint8)
        for staff in self.staves:
            lines[staff['rows'], 15:581] = 1
        self.ink = lines.copy()
        self.layers = dict(space=20, staves=self.staves, ink=self.ink, lines=lines)

    def draw(self, index, x, tilt=-6, extension=0):
        top = self.staves[index]['rows'][0]
        cv2.line(self.ink, (x, top), (x + tilt, top + 80 + extension), 1, 2)

    def test_parallel_single_and_double_barlines(self):
        for i in range(2):
            for x in (205, 402, 412):
                self.draw(i, x - 18 * i)
        bars = bar_lines(self.layers, [])
        for i in range(2):
            self.assertEqual(len(bars[i]), 2)
            self.assertAlmostEqual(bars[i][0], 202 - 18 * i, delta=1)
            self.assertAlmostEqual(bars[i][1], 404 - 18 * i, delta=1)

    def test_tilted_barline_has_a_ragged_edge(self):
        for i in range(2):
            self.draw(i, 205 - 18 * i)
        # The fitted center crosses a white patch, but ink continues beside the patch.
        self.ink[61:67, 203] = 0
        bars = {0: [], 1: []}
        _add_sloping_bars(self.ink, self.staves, bars)
        for i in (0, 1):
            self.assertEqual(len(bars[i]), 1)
            self.assertAlmostEqual(bars[i][0], 202 - 18 * i, delta=1)
        self.ink[61:67, 198:208] = 0
        bars = {0: [], 1: []}
        _add_sloping_bars(self.ink, self.staves, bars)
        self.assertEqual(bars, {0: [], 1: []})

    def test_damaged_stroke_beside_a_hollow_head(self):
        for i in range(2):
            self.draw(i, 205 - 18 * i)
        self.ink[61:67, 203] = 0
        cv2.ellipse(self.ink, (216, 49), (8, 6), 0, 0, 360, 1, 2)
        bars = {0: [], 1: []}
        _add_sloping_bars(self.ink, self.staves, bars)
        self.assertEqual(bars, {0: [], 1: []})

    def test_small_tilt_on_one_staff(self):
        cv2.line(self.ink, (205, 40), (205, 120), 1, 4)
        cv2.line(self.ink, (207, 280), (209, 360), 1, 4)
        bars = {0: [], 1: []}
        _add_sloping_bars(self.ink, self.staves, bars)
        self.assertEqual(bars, {0: [205], 1: [208]})

    def test_hairpins_and_level_at_successive_downbeats(self):
        from bisect import bisect_right

        from bench.audit_markings import check_exports
        from scorereader.dynamics import attach

        for i in range(2):
            self.draw(i, 205 - 18 * i)
            self.draw(i, 405 - 18 * i)
        edges = bar_lines(self.layers, [])[0]
        self.staves[0]['barlines'] = edges
        bars = [dict(clef='G', key=0, notes=[]) for _ in range(len(edges) + 1)]
        for x in (100, 250, 450):
            notes = bars[bisect_right(edges, x)]['notes']
            notes.append(dict(x=x, onset=4 * len(notes), length=4, voice=1, step='C', octave=4, midi=60, alter=0))
        marks = [dict(x=100, x2=174, y=158, mark='crescendo'),
                 dict(x=250, x2=375, y=158, mark='diminuendo'), dict(x=450, y=158, mark='p')]
        result = attach(self.staves, {0: bars}, marks)
        self.assertEqual([(m['mark'], m['bar'], m['onset']) for m in result],
                         [('crescendo', 0, 0), ('diminuendo', 1, 0), ('p', 2, 0)])
        self.assertEqual([(m['end_bar'], m['end_onset']) for m in result[:2]], [(1, 0), (2, 0)])
        self.assertEqual(check_exports([bars], {}), {})

    def test_wide_middle_between_thin_ends(self):
        cv2.line(self.ink, (205, 40), (199, 120), 1, 4)
        cv2.line(self.ink, (187, 280), (181, 360), 1, 4)
        self.ink[303:317, 180:192] = 1
        bars = bar_lines(self.layers, [])
        self.assertAlmostEqual(bars[0][0], 202, delta=1)
        self.assertAlmostEqual(bars[1][0], 184, delta=1)

    def test_strokes_must_match_across_staves(self):
        self.draw(0, 205)
        self.draw(1, 250)
        self.draw(0, 420)
        self.draw(1, 402, tilt=6)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_stems_continue_below_the_staff(self):
        self.draw(0, 205, extension=25)
        self.draw(1, 187, extension=25)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_different_systems(self):
        self.draw(0, 205)
        self.draw(1, 187)
        self.staves[1]['system'] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})


if __name__ == '__main__':
    unittest.main()
