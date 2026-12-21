"""Check the distinction between a barline and a half-note stem."""
import unittest

import cv2
import numpy as np

from scorereader import scan_half_stems


def _chant(down=False, barline=False, filled=False):
    ink = np.zeros((161, 321), np.uint8)
    rows = [40, 60, 80, 100, 120]
    for y in rows:
        cv2.line(ink, (15, y), (305, y), 1, 2)
    cv2.line(ink, (171, 40), (171, 120 if barline else 110), 1, 2)
    cv2.ellipse(ink, (160, 110), (12, 7), -25, 0, 360, 1, -1 if filled else 3)
    if down:
        ink = cv2.rotate(ink, cv2.ROTATE_180)
    staff = dict(system=0, rows=rows, space=20)
    heads = [dict(cx=x, staff=0, stems=[dict(direction='down' if down else 'up')], hollow=True)
             for x in (80, 240)]
    return dict(ink=ink, staves=[staff]), heads, {0: [15, 149 if down else 171, 305]}


class ScanHalfStemTest(unittest.TestCase):
    def test_a_solo_half_note_can_stop_short_of_the_opposite_line(self):
        for down in (False, True):
            for closed in (False, True):
                with self.subTest(down=down, closed=closed):
                    ink = np.zeros((161, 321), np.uint8)
                    rows = [40, 60, 80, 100, 120]
                    for y in rows:
                        cv2.line(ink, (10, y), (310, y), 1, 2)
                    cv2.line(ink, (171, 40 if closed else 50), (171, 120), 1, 2)
                    cv2.ellipse(ink, (160, 120), (12, 7), -25, 0, 360, 1, 3)
                    if down:
                        ink = cv2.rotate(ink, cv2.ROTATE_180)
                    edge = 149 if down else 171
                    staff = dict(rows=rows, system=0, space=20, x0=10, x1=310)
                    stem = dict(x=edge, direction='down' if down else 'up', end=110 if down else 50)
                    head = dict(cx=160, cy=40 if down else 120, hollow=True, hole=0.17, staff=0, stems=[stem])
                    bars = {0: [edge, 310]}
                    scan_half_stems.recover(dict(staves=[staff], ink=ink), [head], bars)
                    self.assertEqual(bars[0], [edge, 310] if closed else [310])

    def test_outer_line_and_first_space_on_paired_staves(self):
        for down in (False, True):
            for y in (110, 120):
                with self.subTest(down=down, y=y):
                    bare = np.zeros((161, 321), np.uint8)
                    cv2.line(bare, (171, y - 70), (171, y), 1, 2)
                    cv2.ellipse(bare, (160, y), (12, 8), -36, 0, 360, 1, 3)
                    cv2.line(bare, (245, 40), (245, 120), 1, 2)
                    if down:
                        bare = cv2.rotate(bare, cv2.ROTATE_180)
                    staff = dict(system=0, x0=0, x1=320, rows=[40, 60, 80, 100, 120], space=20)
                    layers = dict(bare=bare, staves=[staff, dict(staff)])
                    edge, other = (149, 75) if down else (171, 245)
                    bars = {0: [edge, other], 1: [edge]}
                    scan_half_stems.remove_line_stems(layers, bars)
                    self.assertEqual(bars[0], [edge, other])
                    bars[1].clear()
                    scan_half_stems.remove_line_stems(layers, bars)
                    self.assertEqual(bars[0], [other])
                    # A filled note beside a real barline has no open center.
                    cv2.line(bare, (edge, 40), (edge, 120), 1, 2)
                    cv2.circle(bare, (160, 160 - y if down else y), 5, 1, -1)
                    bars[0].append(edge)
                    scan_half_stems.remove_line_stems(layers, bars)
                    self.assertIn(edge, bars[0])

    def test_half_note_between_evenly_spaced_half_notes(self):
        for down in (True, False):
            layers, heads, bars = _chant(down=down)
            for _ in range(2):
                scan_half_stems.recover(layers, heads, bars)
            self.assertEqual(bars[0], [15, 305])
            self.assertEqual(len(heads), 3)
            self.assertEqual((heads[-1]['cx'], heads[-1]['place']), (160, 3 if down else -3))
            self.assertTrue(heads[-1]['hollow'])

    def test_continuous_barline_or_filled_notehead(self):
        for options in (dict(barline=True), dict(filled=True)):
            layers, heads, bars = _chant(**options)
            scan_half_stems.recover(layers, heads, bars)
            self.assertEqual(bars[0], [15, 171, 305])
            self.assertEqual(len(heads), 2)

    def test_require_an_isolated_barline_and_regular_spacing(self):
        for case in ('paired', 'unequal', 'other', 'double'):
            layers, heads, bars = _chant()
            if case == 'paired':
                layers['staves'].append(dict(system=0))
            if case == 'unequal':
                heads[0]['cx'] += 40
            if case == 'other':
                bars[0].insert(1, 100)
            if case == 'double':
                layers['staves'][0]['double_barlines'] = [171]
            scan_half_stems.recover(layers, heads, bars)
            self.assertIn(171, bars[0])
            self.assertEqual(len(heads), 2)
