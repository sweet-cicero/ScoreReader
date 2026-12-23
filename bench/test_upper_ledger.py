"""Check the printed sharp and both ledger lines in a handwritten measure."""

import unittest

import cv2
import numpy as np

from scorereader.ledger import flat_quarter, remove_line_tips, restore_sharp_half, restore_upper_halves


class LedgerTipTest(unittest.TestCase):
    def test_heading_above_a_staff(self):
        from scorereader.symbols import without_row_letters

        ink = np.zeros((260, 340), np.uint8)
        layers = dict(ink=ink, staves=[dict(rows=[140, 160, 180, 200, 220], space=20)])
        stem = dict(x=132, direction='up', end=81, slim=18)
        head = dict(staff=0, place=6, hollow=False, ledgers=[121], cx=111, cy=124, stems=[stem])
        cv2.putText(ink, 'G', (85, 127), cv2.FONT_HERSHEY_TRIPLEX, 2.25, 1, 4)
        self.assertEqual(without_row_letters(layers, [head]), [head])
        cv2.putText(ink, '2', (140, 127), cv2.FONT_HERSHEY_TRIPLEX, 2.25, 1, 4)
        self.assertEqual(without_row_letters(layers, [head]), [])
        stem['slim'] = 4
        self.assertEqual(without_row_letters(layers, [head]), [head])
        stem.update(slim=18, direction='down')
        self.assertEqual(without_row_letters(layers, [head]), [head])

    def test_the_ledger_line_extends_past_the_down_stem(self):
        for case in ('tip', 'tall', 'separate stem', 'no opening', 'accidental'):
            with self.subTest(case=case):
                ink = np.zeros((200, 260), np.uint8)
                cv2.ellipse(ink, (140, 70), (14, 10), -18, 0, 360, 1, -1 if case == 'no opening' else 3)
                cv2.line(ink, (110, 70), (170, 70), 1, 4)
                cv2.line(ink, (127, 70), (127, 150), 1, 3)
                stem = dict(direction='down', x=127, end=150)
                lower = dict(staff=0, cx=140, cy=70, hollow=True, stems=[stem], ledgers=[70], tails={'down': 0})
                tip = dict(lower, cx=119, x0=110, x1=126, y0=66, y1=74, hollow=False, stems=[dict(stem)])
                if case == 'tall':
                    tip['y0'] = 60
                if case == 'separate stem':
                    tip['stems'][0]['end'] = 131
                if case == 'accidental':
                    tip['sign'] = 0
                heads = [tip, lower]
                remove_line_tips(ink, [dict(space=20, rows=[90, 110, 130, 150, 170])], heads)
                self.assertEqual(heads, [lower] if case == 'tip' else [tip, lower])


class PrintedLedgerTest(unittest.TestCase):
    def setUp(self):
        self.ink = ink = np.zeros((480, 560), np.uint8)
        staves = [dict(rows=list(range(y, y + 81, 20)), space=20, system=0) for y in (90, 320)]
        self.heads = [dict(staff=1, cx=x, cy=350, place=1, hollow=True, tails={'down': 0},
                           stems=[dict(direction='down')]) for x in (180, 300)]
        for x, y in [(180, 290), (300, 280)]:
            cv2.ellipse(ink, (x, y), (14, 9), -24, 0, 360, 1, -1)
            cv2.ellipse(ink, (x, y), (10, 5), -24, 0, 360, 0, -1)
            ink[299:302, x - 20:x + 21] = 1
        ink[279:282, 280:321] = 1
        cv2.ellipse(ink, (271, 279), (6, 8), 12, 0, 360, 1, 3)
        ink[243:292, 264:267] = 1
        grey = 255 - 255 * ink
        grey[240:290, 192] = grey[230:280, 312] = 185
        self.layers = dict(ink=ink, grey=grey, staves=staves, crisp_page=True,
                           strokes=[dict(x=265, y0=243, y1=292, slim=True)])

    def read(self, bars=(), rests=()):
        restore_upper_halves(self.layers, self.heads, {1: bars}, rests)
        return [(n['place'], n['sign']) for n in self.heads[2:]]

    def test_faint_stems_above_the_lower_halves(self):
        self.assertEqual(self.read(), [(7, None), (8, -1)])
        self.assertEqual(self.read(), [(7, None), (8, -1)])
        self.assertTrue(all(n['hollow'] and n['stems'][0]['direction'] == 'up' for n in self.heads[2:]))

    def test_require_both_stems_and_the_flat(self):
        self.layers['grey'][230:268, 312] = 255
        self.assertEqual(self.read(), [])
        self.layers['grey'][230:268, 312] = 185
        self.ink[267:293, 267:278] = 1
        self.assertEqual(self.read(), [])

    def test_stop_at_a_barline_or_rest(self):
        self.assertEqual(self.read([234]), [])
        self.assertEqual(self.read(rests=[dict(staff=1, x=232)]), [])
        self.ink[299:302, 280:321] = 0
        self.assertEqual(self.read(), [])

    def test_require_a_filled_head_above_a_whole_note(self):
        base = self.heads[1]
        base['stems'] = []
        high = dict(staff=1, cx=300, cy=280, place=8, hollow=False, sign=-1, stems=[dict(direction='up')], tails={})
        self.assertFalse(flat_quarter(self.layers, high, [base]))
        cv2.ellipse(self.ink, (300, 280), (12, 7), -24, 0, 360, 1, -1)
        self.assertTrue(flat_quarter(self.layers, high, [base]))
        self.assertFalse(flat_quarter(self.layers, high, []))
        self.assertFalse(flat_quarter(self.layers, dict(high, sign=0), [base]))


class UpperLedgerTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((480, 720), np.uint8)
        self.staves = [{'rows': list(range(y, y + 81, 20)), 'space': 20, 'system': 1} for y in (160, 350)]
        ink = self.ink
        # The first ledger line crosses an open notehead.
        cv2.ellipse(ink, (200, 135), (13, 15), 0, 0, 360, 1, -1)
        cv2.ellipse(ink, (200, 135), (6, 10), 0, 0, 360, 0, -1)
        ink[133:138, 166:234] = 1
        ink[138:198, 190:195] = 1
        # The sharp has two short vertical strokes and two crossbars.
        for x in (160, 172):
            ink[104:142, x - 2 : x + 3] = 1
        for y in (116, 127):
            ink[y - 2 : y + 2, 154:179] = 1
        # The last quarter crosses the second ledger line.
        cv2.ellipse(ink, (450, 118), (10, 11), -25, 0, 360, 1, -1)
        ink[115:121, 427:473] = 1
        ink[135:141, 427:473] = 1
        ink[119:200, 446:451] = 1
        self.layers = {
            'staves': self.staves,
            'ink': ink,
            '_handwritten_page': True,
            'strokes': [{'x': x, 'y0': 104, 'y1': 142, 'slim': True} for x in (160, 172)]
            + [{'x': 200, 'y0': 120, 'y1': 198, 'slim': True}],
        }
        self.last = {
            'staff': 0,
            'cx': 450,
            'cy': 118,
            'stems': [{'direction': 'down'}],
            'tails': {},
            'place': 8,
            'hollow': True,
        }
        self.heads = [
            self.last,
            {'staff': 0, 'cx': 600, 'place': 6, 'hollow': True, 'sign': 1},
            {'staff': 1, 'cx': 203, 'place': 1, 'hollow': True, 'dot': True, 'stems': [{}]},
        ]

    def read(self, rests=()):
        restore_sharp_half(self.layers, self.heads, {0: [110, 536]}, rests)

    def test_restore_pitch_and_duration(self):
        self.read()
        self.assertEqual(len(self.heads), 4)
        first = self.heads[-1]
        self.assertEqual((first['place'], first['sign'], first['hollow'], first['dot']), (6, 1, True, False))
        self.assertFalse(self.last['hollow'])
        self.read()
        self.assertEqual(len(self.heads), 4)

    def test_keep_a_hollow_note(self):
        self.last['hole'] = 0.12
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_sharp(self):
        self.ink[100:145, 150:177] = 0
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_filled_head(self):
        self.ink[100:115, 435:470] = 0
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_reject_a_dot(self):
        self.ink[121:127, 223:229] = 1
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_openings(self):
        self.ink[124:135, 194:207] = 1
        self.read()
        self.assertTrue(self.last['hollow'])

    def test_require_the_other_staff_and_no_rest(self):
        self.read([{'staff': 0, 'x': 199}])
        self.assertTrue(self.last['hollow'])
        self.heads.pop()
        self.read()
        self.assertTrue(self.last['hollow'])
