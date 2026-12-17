"""Check the bar numbers of printed dynamics after dashed barlines."""
import unittest
from bisect import bisect_right

import numpy as np

from scorereader.dynamics import attach
from scorereader.symbols import apply_bar_styles, bar_lines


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

    def test_style_after_bar_filtering(self):
        for i in (0, 1):
            self.draw(i, 150)
            self.draw(i, 400)
        edges = bar_lines(self.layers, [])
        bars = [{}, {}, {}]
        apply_bar_styles(self.staves[0], [100, *edges[0], 440], [1, 2, 3], bars)
        self.assertEqual(bars, [{'bar_style': 'dashed'}, {'bar_style': 'dashed'}, {}])
        bars = [{}, {'repeat_backward': True}, {}]
        apply_bar_styles(self.staves[0], [150, 400], [0, 1, 2], bars)
        self.assertEqual(bars, [{'bar_style': 'dashed'}, {'repeat_backward': True}, {}])

    def test_dashes_touch_both_outer_lines(self):
        for staff in self.staves:
            top = staff['rows'][0]
            # Four dashes and three gaps divide the height into seven equal sections.
            for k in (0, 2, 4, 6):
                a = top + round(k * 72 / 7)
                b = top + round((k + 1) * 72 / 7)
                self.ink[a:b, 149:152] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [150], 1: [150]})

    def test_unrelated_marks(self):
        self.draw(0, 150)
        self.draw(1, 200)
        for staff in self.staves:
            y = staff['rows'][0]
            self.ink[y:y + 36, 300:302] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_dashes_between_staves(self):
        # A tilted line changes columns as it crosses the gap between staves.
        for i, y in enumerate(range(99, 199, 20)):
            self.ink[y:y + 9, 300 + i:302 + i] = 1
        edges = bar_lines(self.layers, [])
        self.assertEqual([len(edges[i]) for i in (0, 1)], [1, 1])
        self.assertAlmostEqual(edges[0][0], 298, delta=1)
        self.assertAlmostEqual(edges[1][0], 307, delta=1)
        for i in (0, 1):
            self.assertEqual(self.staves[i]['dashed_barlines'], edges[i])

    def test_irregular_marks_between_staves(self):
        for y in (99, 110, 140, 151, 183):
            self.ink[y:y + 9, 300:302] = 1
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})

    def test_musicxml_style(self):
        from xml.etree import ElementTree as ET

        from bench.audit_markings import check_exports
        from scorereader.music import explode_voices, musicxml

        notes = [dict(step='C', octave=4, midi=60, alter=0, onset=0, length=1, voice=1),
                 dict(step='G', octave=3, midi=55, alter=0, onset=0, length=1, voice=2)]
        parts = [[dict(clef='G', key=0, notes=notes, bar_style='dashed'),
                  dict(clef='G', key=0, notes=notes, repeat_backward=True)]]
        xml = musicxml(parts)
        root = ET.fromstring(xml)
        self.assertEqual([n.text for n in root.findall(".//barline[@location='right']/bar-style")],
                         ['dashed', 'light-heavy'])
        self.assertEqual(check_exports(parts, {}, xml), {})
        self.assertIn('musicxml', check_exports(parts, {}, xml.replace('dashed', 'regular')))
        split, names = explode_voices(parts)
        self.assertEqual([part[0].get('bar_style') for part in split], ['dashed', 'dashed'])
        self.assertEqual(check_exports(split, names), {})

    def test_scanned_score(self):
        from xml.etree import ElementTree as ET

        import cv2

        from bench import drawn_check
        from bench.audit_markings import check_exports

        image = drawn_check.draw()
        # Replace the first barline on both staves. Keep the second barline solid.
        for top in (300, 540):
            image[top - 3:top + 84, 547:554] = 255
            for y in range(top, top + 81, 20):
                image[y - 1:y + 2, 547:554] = 0
            for y in range(top, top + 80, 27):
                image[y:y + 13, 549:552] = 0
        cv2.putText(image, 'mf', (650, 470), cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC, 1.1, 0, 2, cv2.LINE_AA)
        staves = drawn_check.find_staves(image)
        systems = drawn_check.find_systems(image, staves)
        result = drawn_check.read_page(*drawn_check.clean_page(image, staves, systems))
        self.assertEqual(len(result['notes']), 16)
        self.assertEqual([(m['mark'], m['bar']) for m in result['dynamics']], [('mf', 1)])
        root = ET.fromstring(result['musicxml'])
        styles = [[m.findtext("barline[@location='right']/bar-style") for m in part.findall('measure')]
                  for part in root.findall('part')]
        self.assertEqual(styles, [['dashed', None, None], ['dashed', None, None]])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_different_systems(self):
        self.staves[1]['system'] = 1
        self.draw(0, 180)
        self.draw(1, 180)
        self.assertEqual(bar_lines(self.layers, []), {0: [], 1: []})


if __name__ == '__main__':
    unittest.main()
