"""Check whole rests on a staff with faint lines."""

from fractions import Fraction
import unittest

import cv2
import numpy as np

from scorereader import layers, reader, rests


class FadedRestTests(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((220, 1100), dtype=np.uint8)
        self.rows = [60, 80, 100, 120, 140]

    def test_second_quarter_rest_in_the_same_column(self):
        for case in ('pair', 'alone', 'already present', 'a note', 'shifted', 'different', 'blank', 'weak'):
            with self.subTest(case=case):
                image = self.ink.copy()
                shape = np.int32([[94, 32], [105, 47], [94, 65], [104, 74], [95, 74], [99, 87]])
                cv2.polylines(image, [shape], False, 1, 4)
                if case == 'different':
                    image[106:152, 98:102] = 1
                elif case != 'alone':
                    cv2.polylines(image, [shape + [14 if case == 'shifted' else 0, 70]], False, 1, 4)
                mark = dict(staff=0, x=100, x0=90, x1=110, top=30, bottom=89, kind='quarter',
                            length=Fraction(1), middle=-2.0, neural=True, prob=0.997)
                if case == 'weak':
                    mark['prob'] = 0.85
                if case == 'blank':
                    image.fill(0)
                row = [mark]
                if case == 'already present':
                    row.append(dict(mark, top=100, bottom=159, middle=1.5))
                page = dict(staves=[dict(rows=self.rows, space=20)], bare=image)
                heads = [dict(staff=0, cx=100, cy=130)] if case == 'a note' else []
                found = rests.stacked_quarters(page, row, heads)
                if case == 'pair':
                    self.assertEqual(len(found), 1)
                    self.assertEqual(found[0]['middle'], 1.5)
                else:
                    self.assertFalse(found)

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

    def test_final_rest_after_a_break_in_the_lines(self):
        staves = [dict(system=1, x1=x, rows=self.rows) for x in (1040, 520)]
        masks = dict(staves=staves, space=20, ink=self.ink)
        edges = {0: [510, 1040], 1: [510]}
        blocks = [dict(staff=0, kind='block', x=780)]
        for y in (86, 106, 126):
            self.ink[y:y + 2, 525:1040] = 1
        self.ink[86:128, 1038:1041] = 1
        rests.restore_last_rests(masks, edges, [], blocks)
        self.assertEqual(len(blocks), 1)
        self.ink[114:126, 760:797] = 1
        rests.restore_last_rests(masks, edges, [dict(staff=1, cx=690)], blocks)
        self.assertEqual(staves[1]['x1'], 520)
        rests.restore_last_rests(masks, edges, [], blocks)
        self.assertEqual(len(blocks), 2)
        self.assertTrue(blocks[-1]['sits'])
        self.assertEqual(edges[1], [510, 1039])
        self.assertEqual(staves[1]['x1'], 1039)
        columns, extra = reader._insert_shared_rests(staves[1] | dict(x0=10), [], edges[1],
                                                       blocks[-1:], 20, Fraction(3))
        self.assertEqual(extra, [])
        self.assertEqual(columns[0][0][0]['length'], Fraction(3))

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
