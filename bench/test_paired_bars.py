"""Check faded barlines and short double barlines in a two-staff system."""
import unittest

import numpy as np

from scorereader.scan_barlines import align_repeat_bars, restore_single_bars
from scorereader.symbols import bar_lines


class PairedBarsTest(unittest.TestCase):
    def setUp(self):
        self.staves = [dict(system=0, space=20, rows=list(range(y, y + 81, 20)), x0=10, x1=590)
                       for y in (40, 240)]
        lines = np.zeros((370, 600), np.uint8)
        for staff in self.staves:
            lines[staff['rows'], 10:591] = 1
        self.ink = lines.copy()
        self.grey = 255 - 255 * self.ink
        self.layers = dict(space=20, staves=self.staves, ink=self.ink, grey=self.grey, lines=lines)

    def test_a_blank_strip_cuts_the_barlines_on_one_staff(self):
        from scorereader.scan_barlines import add_paired_bars

        for fault in ('none', 'shift', 'stem', 'head', 'one missing', 'other gap', 'extra gap', 'short'):
            with self.subTest(fault=fault):
                ink = self.ink.copy()
                for x in (155, 307, 458):
                    ink[40:121, x - 1:x + 2] = 1
                    if x == 307 and fault == 'one missing':
                        continue
                    mid = x + (14 if x == 307 and fault == 'shift' else 3)
                    ink[240:321, mid - 1:mid + 2] = 1
                    y = 266 if fault == 'other gap' and x == 307 else 282 + x // 100
                    ink[y:y + 13, mid - 1:mid + 2] = 0
                if fault == 'stem':
                    ink[318:340, 310] = 1
                if fault == 'head':
                    ink[266:275, 310:325] = 1
                if fault == 'extra gap':
                    ink[255:265, 308:313] = 0
                bars = {0: [155, 307] if fault == 'short' else [155, 307, 458], 1: []}
                add_paired_bars(dict(staves=self.staves, ink=ink), bars)
                self.assertEqual(bars[1], [158, 310, 461] if fault == 'none' else [])

    def test_broken_pen_strokes_follow_the_offset_between_staves(self):
        from scorereader.scan_barlines import add_paired_bars

        for staff in self.staves:
            staff['thick'] = 5
        for case in ('complete', 'one staff', 'no anchor', 'stem', 'notehead', 'offset'):
            with self.subTest(case=case):
                ink = self.ink.copy()
                for index, top in enumerate((40, 240)):
                    for x in (150, 295, 480):
                        if index and x == 150 and case == 'one staff':
                            continue
                        mid = x + index * (14 if case == 'offset' and x == 150 else 6)
                        for y in range(81):
                            if y % 20 != 11:
                                start = mid - 1 + round((y - 40) / 18)
                                ink[top + y, start:start + 3] = 1
                if case == 'stem':
                    ink[20:40, 147:150] = 1
                if case == 'notehead':
                    ink[66:75, 136:149] = 1
                bars = {0: [480], 1: [] if case == 'no anchor' else [486]}
                add_paired_bars(dict(staves=self.staves, ink=ink), bars)
                if case == 'complete':
                    for i in (0, 1):
                        self.assertEqual(len(bars[i]), 3)
                        for expected, actual in zip((150, 295, 480), sorted(bars[i])):
                            self.assertAlmostEqual(actual, expected + i * 6, delta=1)
                else:
                    self.assertEqual(bars, {0: [480], 1: [] if case == 'no anchor' else [486]})

    def test_faded_upper_barline_before_a_natural(self):
        from scorereader.scan_barlines import restore_signed_bars

        bare = np.zeros_like(self.ink)
        bare[40:56, 460:462] = 1
        bare[92:321, 460:462] = 1
        stroke = dict(x=461, y0=92, y1=320, slim=True, width=2)
        for case in ('connected', 'no top', 'no bridge', 'stem', 'no accidental', 'separate systems'):
            with self.subTest(case=case):
                mask = bare.copy()
                if case == 'no top':
                    mask[:58] = 0
                if case == 'no bridge':
                    mask[160:200] = 0
                self.staves[1]['system'] = int(case == 'separate systems')
                notes = [dict(cx=428, staff=0), dict(cx=492, staff=0, sign=None if case == 'no accidental' else 0)]
                if case == 'stem':
                    notes.append(dict(cx=479, staff=1, stems=[dict(x=461)]))
                bars = {0: [240, 580], 1: [240, 580]}
                layers = dict(self.layers, bare=mask, strokes=[stroke], _handwritten_page=True)
                restore_signed_bars(layers, notes, bars)
                expected = [240, 461, 580] if case == 'connected' else [240, 580]
                self.assertEqual(bars, {0: expected, 1: expected})

    def test_a_beam_touches_the_barline_before_a_held_chord(self):
        from scorereader.scan_barlines import _beam_bar

        stroke = dict(x=480, y0=40, y1=120, slim=True)
        layers = dict(self.layers, strokes=[stroke])
        note = dict(cx=446, cy=110, x0=434, x1=458, staff=0, hollow=False, tails={'up': 1},
                    stems=[dict(direction='up', x=460, end=59)])
        joined = dict(note, cx=462, x1=485, stems=[dict(direction='up', x=479, end=40)])
        chord = dict(cx=536, staff=0, stems=[], hollow=True)
        heads = [note, joined, chord]
        bars = {0: [265, 585], 1: [265, 585]}

        def restore():
            _beam_bar(layers, heads, bars, 0, 536, 535)

        restore()
        self.assertEqual(len(heads), 3)
        bars[1].insert(1, 478)
        stroke['y0'] = 58
        restore()
        self.assertEqual(len(heads), 3)
        stroke['y0'] = 40
        restore()
        self.assertEqual(heads, [note, chord])
        self.assertEqual(bars[0], [265, 480, 585])

    def test_interrupted_bar_needs_both_staves_and_clearance(self):
        from scorereader.scan_barlines import _interrupted_pair

        bare = np.zeros_like(self.ink)
        stroke = dict(x=360, y0=240, y1=320, width=3, slim=True)
        layers = dict(self.layers, bare=bare, strokes=[stroke])
        aligned = [(120, 110), (240, 230)]
        bars = {0: [120, 240], 1: [110, 230]}

        def pairs(heads=(), anchors=aligned):
            return list(_interrupted_pair(layers, heads, bars, 0, 510, 500, anchors))

        for y in range(240, 321):
            x = 360 + round((280 - y) * 0.05)
            bare[y, x - 1:x + 2] = 1
        self.assertEqual(pairs(), [])
        for y in range(40, 121):
            if not 82 < y < 91:
                x = 370 + round((80 - y) * 0.05)
                bare[y, x - 1:x + 2] = 1
        self.assertEqual(pairs(), [(370, 360)])
        self.assertEqual(pairs(anchors=aligned[:1]), [])
        self.assertEqual(pairs([dict(staff=0, cx=381, stems=[])]), [])
        self.assertEqual(pairs([dict(staff=1, cx=390, stems=[dict(x=366)])]), [])

    def test_staff_size_changes_on_both_staves(self):
        from scorereader.scan_barlines import add_paired_bars

        def reduce_staff(y, x):
            self.ink[y - 5:y + 86, x + 3:] = 0
            for r in range(y + 7, y + 74, 16):
                self.ink[r:r + 3, x + 3:590] = 1

        for staff in self.staves:
            staff['thick'] = 4
        self.ink[40:121, 223:228] = 1
        self.ink[240:321, 214:219] = 1
        reduce_staff(40, 225)
        bars = {0: [], 1: []}
        add_paired_bars(self.layers, bars)
        self.assertEqual(bars, {0: [], 1: []})
        reduce_staff(240, 216)
        add_paired_bars(self.layers, bars)
        self.assertEqual(bars, {0: [225], 1: [216]})

    def test_faded_bar_in_one_space_before_a_shared_repeat(self):
        from scorereader.scan_barlines import align_before_repeat

        self.staves.extend([dict(system=1, repeat_edges=[(400, 'repeat_backward')]) for _ in range(2)])
        heads = [dict(staff=1, cx=x) for x in (310, 510)]
        bars = {0: [210, 425], 1: [210]}
        self.grey[240:321, 418:422] = 0
        self.grey[280:300, 418:422] = 255
        align_before_repeat(self.grey, self.staves, heads, bars)
        self.assertEqual(bars[1], [210])
        self.grey[280:290, 418:422] = 0
        align_before_repeat(self.grey, self.staves, heads, bars)
        self.assertEqual(bars[1], [210, 419.5])

    def test_require_diagonal_strokes_on_both_staves_to_discard_a_note(self):
        import cv2
        from scorereader.scan_barlines import align_before_repeat

        self.staves.extend([dict(system=1, repeat_edges=[(400, 'repeat_backward')]) for _ in range(2)])
        heads = [dict(staff=0, cx=x, hollow=True) for x in (180, 516)]
        bars = {0: [310], 1: [311]}
        for y in (40, 240):
            for x in (340, 382, 425, 470):
                cv2.line(self.grey, (x, y + 80), (x + 70, y), 0, 3)
            align_before_repeat(self.grey, self.staves, heads, bars)
            if y == 40:
                self.assertEqual(len(heads), 2)
        self.assertEqual([h['cx'] for h in heads], [180])

    def test_pair_before_a_backward_repeat(self):
        self.grey[40:121, 231:234] = 0
        self.grey[240:321, 237:241] = 0
        self.grey[40:121, 420:424] = 0
        edges = {0: [232], 1: []}

        def align(heads):
            align_repeat_bars(self.grey, self.staves, [0, 1], heads, edges)

        align([dict(staff=1, cx=232)])
        self.assertEqual(edges, {0: [232], 1: []})
        note = dict(staff=1, cx=209, cy=275, tails={'down': 1})
        heads = [note, dict(staff=1, cx=222, cy=274, stems=[dict(direction='up', x=237)])]
        align(heads)
        self.assertEqual(edges, {0: [232], 1: [238.5]})
        self.assertEqual(heads, [note])
        self.grey[295:315, 237:241] = 255
        edges[1] = []
        align([])
        self.assertEqual(edges[1], [])

    def test_first_ending_before_unused_staff_lines(self):
        staff = self.staves[0]
        staff.update(thick=4, end_bar=False)
        self.layers.update(staves=[staff], _handwritten_page=True)
        self.ink[40:121, 220:226] = 1
        for x in (450, 460):
            self.ink[40:121, x:x + 3] = 1
        heads = [dict(staff=0, cx=x, stems=[], hollow=False) for x in (166, 306, 380)]
        edges = {0: [130]}
        restore_single_bars(self.layers, heads, edges)
        self.assertEqual(edges[0], [130, 222.5, 456])
        self.assertEqual(staff['double_barlines'], [456])
        self.ink[90:121, 460:463] = 0
        edges = {0: [130]}
        restore_single_bars(self.layers, heads, edges)
        self.assertEqual(edges[0], [130])

    def test_double_barline_before_a_second_clef(self):
        staff = self.staves[0]
        staff.update(thick=4)
        self.layers.update(staves=[staff], _handwritten_page=True)
        heads = [dict(staff=0, cx=250, stems=[dict(x=262)], hollow=True),
                 dict(staff=0, cx=460, stems=[], hollow=False)]
        for x in (201, 321, 333, 511):
            self.ink[40:121, x:x + 4] = 1
        self.ink[40:57, 321:323] = 0
        self.ink[104:120, 323:325] = 0
        self.ink[10:41, 377:390] = 1
        self.ink[120:148, 359:381] = 1
        for case in ('clef', 'no hook', 'no loop', 'stem', 'short'):
            with self.subTest(case=case):
                layer = dict(self.layers, ink=self.ink.copy())
                if case == 'short':
                    layer['ink'][100:119, 333:337] = 0
                if case == 'no hook':
                    layer['ink'][125:, :] = 0
                if case == 'no loop':
                    layer['ink'][:35, :] = 0
                staff['double_barlines'] = []
                first = dict(heads[0], stems=[dict(x=323)]) if case == 'stem' else heads[0]
                edges = {0: [202.5, 512.5]}
                restore_single_bars(layer, [first, heads[1]], edges)
                expected = [328.5] if case == 'clef' else []
                self.assertEqual(staff['double_barlines'], expected)
                self.assertEqual(edges[0], [202.5, *expected, 512.5])

    def test_whole_note_before_a_new_section(self):
        staff = self.staves[0]
        staff.update(thick=3.5)
        self.layers.update(staves=[staff], _handwritten_page=True)
        for x in (201, 281, 361, 441, 453):
            self.ink[40:121, x:x + 4] = 1
        heads = [dict(staff=0, cx=400, stems=[], hollow=True),
                 dict(staff=0, cx=560, stems=[], hollow=False)]
        edges = {0: [202]}
        restore_single_bars(self.layers, heads, edges)
        self.assertEqual(edges[0], [202, 282.5, 362.5, 448.5])
        self.assertEqual(staff['double_barlines'], [448.5])
        for changed, known in [([dict(heads[0], stems=[dict(x=441)]), heads[1]], [202]),
                               (heads, []), (heads[1:], [202]), (heads[:1], [202])]:
            edges = {0: list(known)}
            restore_single_bars(self.layers, changed, edges)
            self.assertEqual(edges[0], known)
        self.ink[121:139, 453:457] = 1
        edges = {0: [202]}
        restore_single_bars(self.layers, heads, edges)
        self.assertEqual(edges[0], [202])

    def test_single_staff_cadence_with_a_thick_end_barline(self):
        staff = self.staves[0]
        staff['thick'] = 5
        self.layers['staves'] = [staff]
        # A line fragment beside the first stroke can hide the barline.
        self.ink[40:121, 200:206] = 1
        self.ink[56:65, 192:200] = 1
        self.ink[96:105, 192:200] = 1
        self.ink[40:121, 333:349] = 1
        self.ink[40:121, 276:281] = 1
        self.ink[108:132, 265:281] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [202.5, 340.5]})
        self.assertEqual(staff['double_barlines'], [340.5])
        # A stem can cross all five staff lines.
        self.ink[25:40, 200:206] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: []})

    def test_repeated_barlines_on_one_thick_staff(self):
        staff = self.staves[0]
        self.layers['staves'] = [staff]
        staff['thick'] = 5
        for x in (140, 300, 445):
            self.ink[40:121, x:x+6] = 1
        # The staff mask leaves ink beside the first two bars.
        self.ink[56:65, 133:140] = 1
        self.ink[96:105, 133:140] = 1
        self.ink[56:65, 306:312] = 1
        self.ink[76:85, 306:312] = 1
        self.ink[96:105, 306:312] = 1
        # A small ink spot touches one space beside a barline.
        self.ink[67:69, 131:135] = 1
        bars = bar_lines(self.layers, [])
        self.assertEqual(bars, {0: [447.5]})
        heads = [dict(staff=0, cx=151, stems=[]), dict(staff=0, cx=340, stems=[dict(x=300)])]
        restore_single_bars(self.layers, heads, bars)
        self.assertEqual(bars, {0: [447.5]})
        restore_single_bars(self.layers, [], bars)
        self.assertEqual(bars[0], [142.5, 302.5, 447.5])
        self.assertFalse(staff['double_barlines'])

    def test_reject_stems_between_thick_barlines(self):
        staff = self.staves[0]
        self.layers['staves'] = [staff]
        staff['thick'] = 5
        for x in (120, 240, 340, 440, 540):
            self.ink[40:121, x:x+6] = 1
        self.ink[105:123, 223:240] = 1
        self.ink[38:55, 446:460] = 1
        bars = bar_lines(self.layers, [])
        restore_single_bars(self.layers, [], bars)
        self.assertEqual(bars[0], [122.5, 342.5, 542.5])

    def test_barline_touches_the_four_in_a_time_signature(self):
        for staff in self.staves:
            staff['thick'] = 5
            y = staff['rows'][0]
            self.ink[y:y+81, 200:205] = 1
            for row in (y+20, y+60):
                self.ink[row-4:row+5, 205:238] = 1
                self.ink[row-17:row+14, 232:236] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [202], 1: [202]})
        self.ink[218:240, 200:205] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_faded_strokes(self):
        # The grayscale image still shows the barlines after the ink mask loses them.
        for i, y in enumerate((40, 240)):
            self.grey[y:y+81, 200+i:202+i] = 210
            self.grey[y:y+81, 350:352] = 170
            self.grey[y:y+81, 360:362] = 170
        bars = bar_lines(self.layers, [])
        for i in (0, 1):
            self.assertEqual(len(bars[i]), 2)
            self.assertAlmostEqual(bars[i][0], 200 + i, delta=1)
            self.assertAlmostEqual(bars[i][1], 355, delta=1)
            self.assertEqual(self.staves[i]['double_barlines'], bars[i][1:])

    def test_ignore_crease_stems_and_single_strokes(self):
        self.grey[:, 200:202] = 190
        self.grey[40:121, 300:302] = 190
        for y in (40, 240):
            self.grey[y:y+81, 410:412] = 190
            self.grey[y+42:y+59, 395:412] = 120
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def draw_short(self, x):
        for dx in (-6, 6):
            self.ink[80:121, x+dx-2:x+dx+3] = 1
            self.ink[240:281, x+dx+2:x+dx+7] = 1

    def test_short_pairs(self):
        for x in (165, 365):
            self.draw_short(x)
        bars = bar_lines(self.layers, [])
        self.assertEqual(bars, {0: [165, 365], 1: [169, 369]})
        for i in (0, 1):
            self.assertEqual(self.staves[i]['double_barlines'], bars[i])

    def test_breve_with_a_faint_right_side_on_one_staff(self):
        for x in (165, 225, 365):
            self.draw_short(x)
        full = self.ink.copy()
        for y in (80, 240):
            self.ink[:] = full
            self.ink[y:y + 41, 208:244] = 0
            # An empty gap can precede a hollow chord after a real double barline.
            self.assertEqual(bar_lines(self.layers, []), {0: [165, 365], 1: [169, 369]})
            self.ink[82:99, 186:205] = 1
            self.ink[242:259, 190:209] = 1
            self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})
            for staff in self.staves:
                self.assertFalse(staff['double_barlines'])

    def test_reject_breve_and_separate_systems(self):
        self.draw_short(165)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})
        self.draw_short(225)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})
        self.ink[:, 200:245] = 0
        self.draw_short(365)
        self.staves[1]['system'] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_double_bar_exports(self):
        from xml.etree import ElementTree

        from bench.audit_markings import check_exports, check_split
        from bench.test_abc_roundtrip import assert_abc_markings, parse_abc
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml
        from scorereader.symbols import apply_bar_styles

        for y in (40, 240):
            self.ink[y:y+81, 160:163] = 1
            self.ink[y:y+81, 170:173] = 1
        edges = bar_lines(self.layers, [])
        notes = [dict(step='C', octave=4, midi=60, alter=0, onset=0, length=4, voice=1),
                 dict(step='G', octave=3, midi=55, alter=0, onset=0, length=4, voice=2)]
        bars = [dict(clef='G', key=0, notes=notes) for _ in range(3)]
        apply_bar_styles(self.staves[0], edges[0], [0, 1, 2], bars)
        self.assertEqual(bars[0]['bar_style'], 'light-light')
        xml = musicxml([bars])
        root = ElementTree.fromstring(xml)
        self.assertEqual(root.findtext(".//barline[@location='right']/bar-style"), 'light-light')
        abc = to_abc([bars])
        self.assertEqual(abc.count('||'), 2)
        self.assertEqual(check_exports([bars], {}, xml), {})
        self.assertEqual(check_split([bars], {}), {})
        self.assertIn('musicxml', check_exports([bars], {}, xml.replace('light-light', 'regular')))
        with self.assertRaises(AssertionError):
            assert_abc_markings([bars], parse_abc(abc.replace('||', '|')))

    def test_repeat_priority(self):
        from bench.audit_markings import check_exports
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml
        from scorereader.symbols import apply_bar_styles

        notes = [dict(step='C', octave=4, midi=60, alter=0, onset=0, length=4, voice=1)]
        bars = [dict(clef='G', key=0, notes=notes) for _ in range(3)]
        bars[0]['repeat_backward'] = True
        bars[2]['repeat_forward'] = True
        self.staves[0]['double_barlines'] = [160, 340]
        apply_bar_styles(self.staves[0], [160, 340], [0, 1, 2], bars)
        self.assertFalse(any('bar_style' in bar for bar in bars))
        bars[0]['bar_style'] = bars[1]['bar_style'] = 'light-light'
        xml = musicxml([bars])
        self.assertIn('<bar-style>light-heavy</bar-style>', xml)
        abc = to_abc([bars])
        self.assertIn(':|', abc)
        self.assertIn('|:', abc)
        self.assertNotIn('||', abc)
        self.assertEqual(check_exports([bars], {}, xml), {})


class ShortBarTests(unittest.TestCase):
    def test_barline_under_a_slur_before_a_held_chord(self):
        from scorereader.scan_barlines import restore_held_bars

        def stroke(x):
            widths = [2] * 74
            widths[2:6] = [56] * 4
            return dict(x=x, xs=[x] * 74, left=widths, right=widths,
                        y0=48, y1=122, width=3, slim=True)

        staff = dict(system=0, space=20, rows=list(range(40, 121, 20)))
        layers = dict(staves=[staff], strokes=[stroke(200)], _handwritten_page=True)
        heads = [dict(staff=0, cx=166, hollow=False, stems=[dict(x=179, direction='up')]),
                 dict(staff=0, cx=280, hollow=True, stems=[dict(x=290, direction='up')]),
                 dict(staff=0, cx=281, hollow=True, stems=[dict(x=271, direction='down')])]
        holds = [dict(x=280, bottom=42, dome=True)]
        bars = {0: []}
        restore_held_bars(layers, heads[:2], bars, holds)
        self.assertEqual(bars[0], [])
        restore_held_bars(layers, heads, bars, holds)
        self.assertEqual(bars[0], [200])
        layers['strokes'] = [stroke(225), stroke(231)]
        bars = {0: []}
        restore_held_bars(layers, heads[:2], bars, holds)
        self.assertEqual(bars[0], [228])
        self.assertEqual(staff['double_barlines'], [228])
        layers['strokes'][0]['left'] = [18] * 74
        bars = {0: []}
        restore_held_bars(layers, heads[:2], bars, holds)
        self.assertEqual(bars[0], [])

    def test_flat_touches_the_barline_before_a_fermata(self):
        from scorereader.scan_barlines import restore_held_bars

        staff = dict(system=0, space=20, rows=list(range(40, 121, 20)))
        stroke = dict(x=200, xs=[200] * 81, left=[2] * 81, right=[2] * 20 + [19] * 21 + [2] * 40,
                      y0=40, y1=120, width=3, slim=True)
        layers = dict(staves=[staff], strokes=[stroke], _handwritten_page=True)
        heads = [dict(staff=0, cx=138, hollow=False, stems=[dict(x=150, direction='up')]),
                 dict(staff=0, cx=243, cy=80, hollow=True, stems=[dict(x=254, direction='up')]),
                 dict(staff=0, cx=242, cy=100, hollow=True, stems=[dict(x=230, direction='down')])]
        holds = [dict(x=250, bottom=21, dome=True)]
        bars = {0: []}
        restore_held_bars(layers, heads, bars, holds)
        self.assertEqual(bars[0], [])
        heads[1]['sign'] = -1
        restore_held_bars(layers, heads, bars, holds)
        self.assertEqual(bars[0], [200])
        stroke['left'] = stroke['right']
        bars = {0: []}
        restore_held_bars(layers, heads, bars, holds)
        self.assertEqual(bars[0], [])

    def test_tilt_before_a_paired_fermata(self):
        from scorereader.scan_barlines import restore_held_bars

        staves = [dict(x0=10, rows=list(range(y, y + 81, 20)), system=0, space=20) for y in (80, 280)]
        strokes = [dict(x=x, xs=np.linspace(x + 2, x - 2, 70), left=[2] * 70, right=[2] * 70,
                        y0=y + 6, y1=y + 75, width=3, slim=True)
                   for x, y in ((190, 80), (178, 280), (330, 80), (316, 280))]
        layers = dict(staves=staves, strokes=strokes, _handwritten_page=True)
        holds = [dict(x=430, bottom=70, dome=True), dict(x=414, top=376, dome=False)]
        bars = {0: [190], 1: [178]}
        restore_held_bars(layers, [], bars, holds[:1])
        self.assertEqual(bars[0], [190])
        restore_held_bars(layers, [dict(staff=1, cx=321)], bars, holds)
        self.assertEqual(bars[1], [178])
        restore_held_bars(layers, [], bars, holds)
        self.assertEqual(bars, {0: [190, 330], 1: [178, 316]})
