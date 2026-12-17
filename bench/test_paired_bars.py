"""Check faded barlines and short double barlines in a two-staff system."""
import unittest

import numpy as np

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
