"""Check short barlines that cross the top staff line."""
import unittest

import numpy as np

from scorereader.symbols import apply_bar_styles, bar_lines


class TickBarsTest(unittest.TestCase):
    def setUp(self):
        staves = [dict(system=0, space=20, rows=list(range(y, y + 81, 20)), x0=10, x1=550)
                  for y in (35, 210)]
        lines = np.zeros((340, 560), np.uint8)
        for staff in staves:
            lines[staff['rows'], 10:551] = 1
        self.layers = dict(space=20, staves=staves, ink=lines.copy(), lines=lines, bare=np.zeros_like(lines))

    def tick(self, i, x, offset=0):
        y = self.layers['staves'][i]['rows'][0] + offset
        for name in ('ink', 'bare'):
            self.layers[name][y-10:y+11, x-1:x+2] = 1

    def short(self, i, x, extra=0):
        y = self.layers['staves'][i]['rows'][0]
        for name in ('ink', 'bare'):
            self.layers[name][y:y + 41 + extra, x:x + 2] = 1

    def test_short_barline_with_a_rough_edge(self):
        for i in (0, 1):
            self.short(i, 217)
            self.short(i, 357)
        # One edge has extra ink. The two central columns are continuous.
        for name in ('ink', 'bare'):
            self.layers[name][218:225, 219] = 1
            self.layers[name][218:225, 359] = 1
            self.layers[name][235, 357] = 0
        self.assertEqual(bar_lines(self.layers, []), {0: [217.5], 1: [217.5]})

    def test_short_strokes_with_rough_edges_on_both_sides(self):
        for i, staff in enumerate(self.layers['staves']):
            top = staff['rows'][0]
            for name in ('ink', 'bare'):
                mask = self.layers[name]
                for start in (170, 270, 390):
                    x = start + 4 * i
                    mask[top:top + 41, x:x + 3] = 1
                    mask[top:top + 19, x - 1] = 1
                    mask[top + 17:top + 30, x + 3] = 1
                # The outer columns of a tilted stroke can have small gaps.
                mask[top:top + 3, 270 + 4 * i] = 0
                mask[top + 37:top + 41, 272 + 4 * i] = 0
                # Reject a stroke with no continuous column.
                mask[top + 18, 390 + 4 * i:393 + 4 * i] = 0
        self.assertEqual(bar_lines(self.layers, []), {0: [171, 271], 1: [175, 275]})

    def test_paired_strokes_to_the_middle_line(self):
        for i in (0, 1):
            self.short(i, 217 + i)
            self.short(i, 549)
            self.short(i, 335, extra=9)
            self.tick(i, 420)
        self.tick(0, 130)
        self.short(1, 130)
        edges = bar_lines(self.layers, [])
        self.assertEqual(edges, {0: [217.5, 420, 549.5], 1: [218.5, 420, 549.5]})
        bars = [{}, {}, {}]
        apply_bar_styles(self.layers['staves'][0], edges[0][:2], [0, 1, 2], bars)
        self.assertEqual([bar['bar_style'] for bar in bars], ['short', 'tick', 'short'])

    def test_solo_stroke_before_a_signed_chord(self):
        from scorereader.scan_barlines import restore_signed_bars

        staff = self.layers['staves'][0]
        left = dict(cx=110, cy=95, tails={'up': 0}, staff=0)
        low = dict(cx=260, cy=120, tails={'down': 0}, sign=1, hollow=True, staff=0)
        high = dict(cx=263, cy=103, tails={'up': 0}, hollow=True, staff=0)
        for case in ('short', 'another staff', 'stem', 'missing accidental', 'only one note', 'broken stroke'):
            with self.subTest(case=case):
                group = self.layers['staves'] if case == 'another staff' else [staff]
                bare = np.zeros_like(self.layers['bare'])
                bare[35:56, 170:174] = 1
                if case == 'stem':
                    bare[68:98, 170:174] = 1
                if case == 'broken stroke':
                    bare[46:49, 170:174] = 0
                layers = dict(self.layers, staves=group, bare=bare, _handwritten_page=True)
                notes = [left, dict(low, sign=None) if case == 'missing accidental' else low, high]
                if case == 'only one note':
                    notes.pop()
                bars = {0: [55, 385], 1: []}
                restore_signed_bars(layers, notes, bars)
                self.assertEqual(bars[0], [55, 171.5, 385] if case == 'short' else [55, 385])
        self.assertEqual(staff['short_barlines'], [171.5])

    def test_short_barline_after_four_quarters(self):
        from scorereader.scan_barlines import restore_signed_bars

        for case in ('natural', 'two quarters', 'dot', 'full stroke', 'stem', 'only three', 'no end'):
            with self.subTest(case=case):
                staff = dict(self.layers['staves'][0])
                bare = np.zeros_like(self.layers['bare'])
                bare[34:58, 295:303] = 1
                if case == 'full stroke':
                    bare[58:116, 295:303] = 1
                if case == 'stem':
                    bare[22:34, 295:303] = 1
                layers = dict(self.layers, staves=[staff], bare=bare, _handwritten_page=True)
                notes = [dict(staff=0, cx=x, cy=110, hollow=False, tails={'up': 0}) for x in (60, 115, 181, 240)]
                if case == 'two quarters':
                    notes.extend([dict(notes[0], cx=368, sign=-1), dict(notes[0], cx=422)])
                else:
                    notes.append(dict(notes[0], cx=368, hollow=True, sign=0, tails={'down': 0}))
                if case == 'dot':
                    notes[0]['dot'] = True
                if case == 'only three':
                    notes.pop(0)
                bars = {0: [] if case == 'no end' else [467]}
                restore_signed_bars(layers, notes, bars)
                if case in ('natural', 'two quarters'):
                    self.assertEqual(bars[0], [298.5, 467])
                    self.assertEqual(staff['short_barlines'], [298.5])
                else:
                    self.assertNotIn(298.5, bars[0])

    def test_short_bar_after_staff_removal(self):
        for i in (0, 1):
            top = self.layers['staves'][i]['rows'][0]
            self.layers['ink'][top:top + 41, 180:184] = 1
            self.layers['bare'][top + 4:top + 37, 180:184] = 1
            self.layers['bare'][top + 6:top + 41, 380:384] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [181.5], 1: [181.5]})

    def test_short_stem_beside_a_note(self):
        for i in (0, 1):
            self.short(i, 345)
        head = dict(staff=1, x0=343, x1=368)
        self.assertEqual(bar_lines(self.layers, [head]), {0: [], 1: []})

    def test_shared_ticks_and_style(self):
        for i in (0, 1):
            for x in (120, 245, 370, 495):
                self.tick(i, x + i)
        edges = bar_lines(self.layers, [])
        self.assertEqual(edges, {0: [120, 245, 370, 495], 1: [121, 246, 371, 496]})
        bars = [{}, {}, {}, {}, {}]
        apply_bar_styles(self.layers['staves'][0], edges[0], range(5), bars)
        self.assertEqual(bars, [dict(bar_style='tick')] * 4 + [{}])

    def test_tick_at_the_right_margin(self):
        for i in (0, 1):
            self.tick(i, 550)
        edges = bar_lines(self.layers, [])
        self.assertEqual(edges, {0: [550], 1: [550]})
        bars = [{}]
        apply_bar_styles(self.layers['staves'][0], [], [0], bars)
        self.assertEqual(bars, [dict(bar_style='tick')])

    def test_keep_stems_and_separate_marks_out_of_barlines(self):
        self.tick(0, 120)
        self.tick(1, 245)
        for i in (0, 1):
            self.tick(i, 370, offset=7)
            self.tick(i, 495)
        self.assertEqual(bar_lines(self.layers, [dict(staff=0, x0=482, x1=504)]), {0: [], 1: []})
        self.layers['staves'][1]['system'] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_export_tick_and_next_measure(self):
        from bench.audit_markings import check_exports
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml

        note = dict(step='C', octave=4, midi=60, alter=0, onset=0, length=1, voice=1)
        parts = [[dict(clef='G', key=0, notes=[note], bar_style='tick'),
                  dict(clef='G', key=0, notes=[note])]]
        xml = musicxml(parts)
        self.assertIn('<bar-style>tick</bar-style>', xml)
        self.assertIn('C | C |]', to_abc(parts))
        self.assertEqual(check_exports(parts, {}, xml), {})
        self.assertIn('musicxml', check_exports(parts, {}, xml.replace('tick', 'regular')))
        parts[0][0]['bar_style'] = 'short'
        xml = musicxml(parts)
        self.assertIn('<bar-style>short</bar-style>', xml)
        self.assertIn('C | C |]', to_abc(parts))
        self.assertEqual(check_exports(parts, {}, xml), {})
        self.assertIn('musicxml', check_exports(parts, {}, xml.replace('short', 'tick')))
