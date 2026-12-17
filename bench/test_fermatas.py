"""Check printed and hand-drawn fermatas on scanned staves."""
import unittest

import cv2
import numpy as np

from scorereader.fermatas import fermatas


class FermataTest(unittest.TestCase):
    def test_dot_with_a_thin_extension_across_the_top_line(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 66), (26, 20), 0, 180, 360, 1, 4)
        cv2.ellipse(ink, (100, 66), (3, 4), 0, 0, 360, 1, -1)
        ink[68:80, 99:102] = 1
        staff = dict(x0=0, x1=200, rows=[77, 97, 117, 137, 157])
        layers = dict(space=20, bare=ink, staves=[staff])
        hold, = fermatas(layers)
        self.assertAlmostEqual(hold['x'], 100, delta=1)
        ink[62:80, 97:104] = 1
        self.assertEqual(fermatas(layers), [])

    def test_tall_dot_under_hand_drawn_dome(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 70), (28, 31), 0, 180, 360, 1, 4)
        cv2.ellipse(ink, (100, 66), (4, 8), 0, 0, 360, 1, -1)
        staff = dict(x0=0, x1=200, rows=[84, 104, 124, 144, 164])
        layers = dict(space=20, bare=ink, staves=[staff])
        hold, = fermatas(layers)
        self.assertTrue(hold['dome'])
        self.assertAlmostEqual(hold['x'], 100, delta=1)
        self.assertEqual(fermatas(dict(layers, staves=[])), [])
        staff['rows'] = [30, 50, 70, 90, 110]
        self.assertEqual(fermatas(layers), [])

    def test_arc_without_a_centered_dot(self):
        ink = np.zeros((180, 200), np.uint8)
        cv2.ellipse(ink, (100, 70), (28, 31), 0, 180, 360, 1, 4)
        staff = dict(x0=0, x1=200, rows=[84, 104, 124, 144, 164])
        layers = dict(space=20, bare=ink, staves=[staff])
        self.assertEqual(fermatas(layers), [])
        cv2.ellipse(ink, (115, 66), (4, 8), 0, 0, 360, 1, -1)
        self.assertEqual(fermatas(layers), [])

    def test_release_after_adjacent_heads(self):
        from scorereader.markings import scan_holds, update_notes

        staff = dict(system=0, rows=[100, 110, 120, 130, 140])
        notes = [dict(voice=1, x=51, onset=0, length=1, fermata=True),
                 dict(voice=1, x=82, onset=1, length=1),
                 dict(voice=2, x=60, onset=0, length=2, fermata=True)]
        report = dict(fermata=True)
        hold = dict(x=60, top=150, bottom=165, dome=False)
        marks = scan_holds([staff], {0: [dict(notes=notes)]}, [hold], {0: [hold]})
        self.assertEqual([(m['voice'], m['onset']) for m in marks], [(2, 0)])
        self.assertEqual([n.get('fermata') for n in notes], [False, True, True])
        update_notes([(notes[0], report)])
        self.assertFalse(report['fermata'])

    def test_shared_final_chord(self):
        from scorereader.markings import scan_holds

        staves = [dict(system=0, rows=[top + j * 10 for j in range(5)]) for top in (100, 230)]
        notes = [dict(voice=1, x=51, onset=2, length=2), dict(voice=2, x=60, onset=2, length=2, fermata=True)]
        bass = dict(voice=1, x=56, onset=2, length=2)
        bars = {0: [dict(notes=notes)], 1: [dict(notes=[bass])]}
        hold = dict(x=60, top=73, bottom=90, dome=True)
        marks = scan_holds(staves, bars, [hold], {0: [hold]})
        self.assertTrue(all(n['fermata'] for n in [*notes, bass]))
        self.assertEqual([(m['staff'], m['voice']) for m in marks], [(0, 1)])

    def test_unique_hold_before_a_rest(self):
        from scorereader.markings import scan_holds

        staves = [dict(system=0, rows=[top + j * 10 for j in range(5)]) for top in (100, 230)]
        note = dict(voice=1, x=60, onset=2, length=2, fermata=True)
        bass = dict(voice=1, x=60, onset=2, length=2)
        rest = dict(voice=1, x=120, onset=4, length=1)
        bars = {0: [dict(notes=[note])], 1: [dict(notes=[bass], rests=[rest])]}
        hold = dict(x=60, top=73, bottom=90, dome=True)
        scan_holds(staves, bars, [hold], {0: [hold]})
        self.assertNotIn('fermata', bass)

    def test_ledger_fragment_inside_a_final_chord(self):
        from scorereader.symbols import ledger_fragment

        up = dict(direction='up', x=108)
        down = dict(direction='down', x=89)
        inner = dict(staff=0, cx=100, place=-4, y0=60, y1=80, hole=0.3, stems=[up])
        outer = dict(staff=0, cx=101, place=-7, y0=90, y1=110, hole=0.6, stems=[down])
        line = dict(staff=0, cx=100, place=-6, y0=85, y1=94, x0=90, x1=110,
                    hole=0, hollow=True, stems=[up])
        self.assertTrue(ledger_fragment(line, [inner, line, outer], 20))
        self.assertFalse(ledger_fragment(line, [line, outer], 20))
        self.assertFalse(ledger_fragment(line, [inner, line], 20))
        for change in (dict(hole=0.25), dict(cx=118), dict(y1=104), dict(place=-5)):
            self.assertFalse(ledger_fragment(dict(line, **change), [inner, outer], 20))
