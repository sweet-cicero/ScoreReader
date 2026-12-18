"""Check whole rests on a staff with faint lines."""

from fractions import Fraction
import unittest

import numpy as np

from scorereader import layers, reader, rests


class FadedRestTests(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((220, 1100), dtype=np.uint8)
        self.rows = [60, 80, 100, 120, 140]

    def test_silent_pickup_on_two_lower_staves(self):
        edges = {0: [200, 480], 1: [202, 480], 2: [203, 477]}
        plans = {0: [[[dict(x=103)], [dict(x=147)]], [[dict(x=230)]]],
                 1: [[[dict(x=228)]]], 2: [[[dict(x=232)]]]}
        self.assertTrue(rests.delayed_pickup(edges, plans, [], 20))
        self.assertFalse(rests.delayed_pickup(edges, plans, [dict(staff=1, x=140)], 20))
        self.assertFalse(rests.delayed_pickup(edges, plans | {2: []}, [], 20))
        self.assertFalse(rests.delayed_pickup(edges | {1: [225, 480]}, plans, [], 20))
        self.assertFalse(rests.delayed_pickup(edges | {2: [202]}, plans, [], 20))
        plans[1][0].insert(0, [dict(x=115)])
        self.assertFalse(rests.delayed_pickup(edges, plans, [], 20))

    def test_five_silent_bars(self):
        for x in (140, 340, 540, 740, 940):
            self.ink[80:92, x - 12:x + 13] = 1
        thick = layers.line_thickness(self.ink, self.rows, 10, 1090)
        staff = dict(x0=10, x1=1090, rows=self.rows, space=20, thick=thick)
        lines = layers.staff_lines(self.ink, [staff])
        free = self.ink & (1 - lines)
        masks = dict(grey=255 - 255 * self.ink, ink=self.ink, free=free, bare=free, staves=[staff], space=20)
        blocks = rests.block_rests(masks, [80])
        plan, unused = reader._insert_shared_rests(staff, [], [240, 440, 640, 840], blocks, 20, Fraction(4))
        self.assertEqual(unused, [])
        self.assertEqual(len(plan), 5)
        for bar in plan:
            self.assertTrue(bar[0][0]['rest'])
            self.assertEqual(bar[0][0]['length'], 4)

    def test_keep_measured_thickness_on_dark_lines(self):
        for row in self.rows:
            self.ink[row - 5:row + 6] = 1
        self.assertEqual(layers.line_thickness(self.ink, self.rows, 10, 1090), 11)


class PickupTests(unittest.TestCase):
    def setUp(self):
        self.edges = {0: [240, 440], 1: [238, 438]}
        columns = [[dict(x=x, length=Fraction(1))] for x in (140, 190)]
        self.plans = {0: [columns], 1: []}
        self.blocks = [dict(x=x, x0=x - 12, x1=x + 12, staff=1, kind='block', hangs=True, length=Fraction(4))
                       for x in (176, 340, 540)]

    def test_whole_rest_spans_only_the_pickup(self):
        beats = Fraction(4)
        pickup = rests.pickup_length(self.edges, self.plans, self.blocks, beats)
        self.assertEqual(pickup, 2)
        plan, _ = reader._insert_shared_rests(dict(x0=10, x1=640), [], self.edges[1], self.blocks, 20,
                                               beats, sibling_bar_beats={0: pickup})
        self.assertEqual([bar[0][0]['length'] for bar in plan], [2, 4, 4])

    def test_gap_after_missing_note(self):
        self.plans[0][0][1][0]['x'] = 170
        self.assertIsNone(rests.pickup_length(self.edges, self.plans, self.blocks, Fraction(4)))

    def test_rest_in_active_part(self):
        self.blocks.append(dict(staff=0, x=80))
        self.assertIsNone(rests.pickup_length(self.edges, self.plans, self.blocks, Fraction(4)))

    def test_incomplete_series_of_whole_rests(self):
        self.assertIsNone(rests.pickup_length(self.edges, self.plans, self.blocks[:-1], Fraction(4)))

    def test_regular_bar(self):
        self.assertIsNone(rests.pickup_length(self.edges, self.plans, self.blocks, Fraction(2)))
