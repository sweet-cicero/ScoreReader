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


def _held(cue=False):
    ink = np.zeros((201, 361), np.uint8)
    rows = [40, 60, 80, 100, 120]
    y = 90 if cue else 120
    for line in rows:
        cv2.line(ink, (10, line), (350, line), 1, 2)
    cv2.ellipse(ink, (220, y), (25, 10), -5, 0, 360, 1, 4)
    cv2.line(ink, (244, y - 54), (244, y + 3), 1, 5)
    staff = dict(system=0, rows=rows, space=20)
    stroke = dict(slim=True, x=244, y0=y - 54, y1=y + 3)
    heads = [dict(staff=0, cx=x, hollow=False, stems=[dict(direction='up')]) for x in (70, 130)]
    down = dict(direction='down', x=193, end=y + 19, words=(140, 155))
    wide = dict(staff=0, cx=216, cy=y, x0=191, x1=247, hollow=True, stems=[down], tails={'down': 0})
    heads.append(wide)
    if cue:
        wide.update(stems=[dict(direction='up', x=244, end=y - 54)], tails={'up': 0})
        heads.append(dict(wide, cx=228, x0=215, x1=239, from_handdet=True, tails={'down': 0},
                          stems=[dict(direction='down', x=231, end=y + 50)]))
        heads.append(dict(wide, cx=231, cy=y + 40, stems=[], tails={}))
    return dict(ink=ink, staves=[staff], strokes=[stroke], _handwritten_page=True), heads, [dict(
        dome=True, x=224, bottom=30)]


class HeldHalfTest(unittest.TestCase):
    def test_shared_stem_on_a_staff_line_between_two_open_heads(self):
        for hole in (0, 0.2):
            with self.subTest(hole=hole):
                high = dict(staff=0, cx=121, cy=90, hollow=True, hole=0.13, sign=-1, tails={'down': 1},
                            stems=[dict(direction='down', x=110, end=145)])
                low = dict(staff=0, cx=124, cy=110, hollow=True, hole=0.1, from_handdet=True,
                           tails={'up': 0}, stems=[dict(direction='up', x=138, end=40)])
                middle = dict(low, cx=130, cy=100, from_handdet=False, hole=hole, stems=[dict(low['stems'][0])])
                heads = [high, low, middle]
                layers = dict(staves=[dict(space=20, rows=[40, 60, 80, 100, 120])])
                scan_half_stems._crossed_halves(layers, heads)
                if hole:
                    self.assertEqual(len(heads), 3)
                else:
                    self.assertEqual(heads, [high, low])
                    self.assertEqual(high['tails'], {'up': 0})
                    self.assertEqual(low['tails'], {'down': 0})
                    self.assertEqual(low['stems'][0]['length'], 35)

    def test_a_short_pencil_line_cannot_replace_the_melody_stem(self):
        layers, heads, holds = _held()
        scan_half_stems.recover(layers, heads, {0: []}, holds)
        self.assertEqual(heads[2]['stems'][0]['x'], 244)
        self.assertEqual(heads[2]['tails'], {'up': 0})

    def test_one_wide_half_and_a_separate_drone_cue(self):
        layers, heads, holds = _held(cue=True)
        scan_half_stems.recover(layers, heads, {0: []}, holds)
        self.assertEqual(len(heads), 4)
        self.assertAlmostEqual(heads[2]['cx'], 220, delta=1)
        self.assertEqual(heads[3]['cx'], 231)

    def test_keep_independent_stems_and_closed_heads(self):
        for case in ('bar', 'filled', 'no cue', 'left stem', 'mixed voices'):
            with self.subTest(case=case):
                layers, heads, holds = _held(cue=True)
                if case == 'filled':
                    cv2.ellipse(layers['ink'], (220, 90), (25, 10), -5, 0, 360, 1, -1)
                if case == 'no cue':
                    heads.pop()
                if case == 'left stem':
                    heads[3]['stems'][0]['x'] = 216
                if case == 'mixed voices':
                    heads[1]['stems'][0]['direction'] = 'down'
                count = len(heads)
                scan_half_stems.recover(layers, heads, {0: [244] if case == 'bar' else []}, holds)
                self.assertEqual(len(heads), count)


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

    def test_half_below_a_ledger_line_and_above_a_lyric(self):
        for case in ('open', 'extra', 'chord', 'two stems', 'no lyric', 'short'):
            with self.subTest(case=case):
                stroke = dict(x=138, y0=100 if case == 'short' else 68, y1=135)
                down = dict(direction='down', x=108, end=142, words=case != 'no lyric')
                half = dict(cx=120, cy=130, staff=0, stems=[down], hollow=True, tails={'down': 0},
                            ledgers=[120], sign=0, place=-7)
                heads = [half]
                if case in ('extra', 'chord'):
                    heads.append(dict(cx=129, cy=120, staff=0, stems=[dict(x=137, end=68)],
                                      hollow=False, tails={'up': 0}, sign=1 if case == 'chord' else None, place=-6))
                strokes = [stroke]
                if case == 'two stems':
                    strokes.append(dict(x=108, y0=130, y1=190))
                layers = dict(staves=[dict(system=0, space=20)], _handwritten_page=True, strokes=strokes)
                scan_half_stems.recover(layers, heads, {})
                found = case in ('open', 'extra')
                self.assertEqual(len(heads), 2 if case == 'chord' else 1)
                self.assertEqual(half['stems'][0]['direction'], 'up' if found else 'down')
                self.assertEqual(half['tails'], {'up': 0} if found else {'down': 0})
                self.assertEqual((half['place'], half['sign']), (-7, 0))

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
