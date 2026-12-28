"""Check scanned systems on a page with vector notation."""
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pdfminer.layout import LTChar, LTImage
from pdfminer.pdftypes import PDFStream

from scorereader import mixed_staves, vector
from bench.audit_markings import check_exports, check_split
from scorereader.page import MARGIN_X


def _response(curved=False):
    staff = dict(left=40, right=430, lines=[[(40, 60 + 12 * i)] for i in range(5)])
    if curved:
        for i, line in enumerate(staff['lines']):
            line.extend([(220, 72 + 13 * i), (430, 60 + 12 * i)])
    place = dict(left=40, lines=[[260 + 12 * i for i in range(5)]])
    notes = [dict(onset=Fraction(i), length=Fraction(1), voice=1, step='B', octave=4, alter=0,
                  midi=71, x=MARGIN_X + 120 + 40 * i, place=0) for i in range(2)]
    notes[1].update(articulations=['breath-mark'], mark_placement={'breath-mark': 'above'})
    mark = dict(mark='breath-mark', staff=0, bar=0, onset=1., voice=1, placement='above',
                x=MARGIN_X + 180, y=266 if curved else 250, box=(320, 240, 340, 260))
    result = dict(parts=[[dict(notes=notes, clef='G', key=0)]], part_notes=notes,
                  notes=[dict(n, staff=0, bar=0) for n in notes], bars={0: [MARGIN_X + 390]},
                  markings=[mark], dynamics=[])
    ison = dict(notes[0], step='F', midi=65, place=-3, length=Fraction(2))
    result['parts'].append([dict(notes=[ison], clef='G', key=0)])
    return mixed_staves._project(result, [staff], [place], 40, 216, 2, 2)


class MixedStaffTest(unittest.TestCase):
    def test_carry_the_previous_pitch_through_a_scanned_melody(self):
        scan = _response()[0]['scan']
        first = scan['parts'].pop()[0]['notes'][0]
        scan['pairs'].pop()
        scan['parts'][0][0]['rests'] = [dict(onset=2, length=1)]
        state = dict(note=dict(first), last=first)
        mixed_staves.continue_ison(scan, state, 6)
        active, = scan['parts'][1][0]['notes']
        self.assertTrue(first['tie_start'])
        self.assertTrue(active['tie_stop'])
        self.assertEqual((active['midi'], active['onset'], active['length']), (65, 0, 3))
        self.assertIs(state['last'], active)
        self.assertIs(scan['pairs'][-1][0], active)
        self.assertTrue(scan['pairs'][-1][1]['ison'])

    def test_change_pitch_partway_through_a_scanned_measure(self):
        scan = _response()[0]['scan']
        cue = scan['parts'][1][0]['notes'][0]
        cue.update(onset=Fraction(1), length=Fraction(1), accidental='natural')
        prior = dict(cue, step='D', midi=62, place=-5)
        state = dict(note=dict(prior), last=prior)
        mixed_staves.continue_ison(scan, state, 6)
        previous, current = scan['parts'][1][0]['notes']
        self.assertEqual((previous['midi'], previous['length']), (62, 1))
        self.assertTrue(previous['tie_stop'])
        self.assertFalse(previous['tie_start'])
        self.assertIs(state['last'], current)
        self.assertEqual(state['note']['midi'], 65)
        self.assertNotIn('accidental', state['note'])
        self.assertEqual(current['accidental'], 'natural')

    def test_keep_the_tie_when_the_scan_repeats_the_held_pitch(self):
        scan = _response()[0]['scan']
        cue = scan['parts'][1][0]['notes'][0]
        prior = dict(cue)
        state = dict(note=dict(prior), last=prior)
        mixed_staves.continue_ison(scan, state, 6)
        self.assertTrue(prior['tie_start'])
        self.assertTrue(cue['tie_stop'])
        self.assertEqual(scan['parts'][1][0]['notes'], [cue])
        self.assertIs(state['last'], cue)

    def test_a_scan_without_an_incoming_ison_stays_silent(self):
        scan = _response()[0]['scan']
        scan['parts'].pop()
        scan['pairs'].pop()
        state = {}
        mixed_staves.continue_ison(scan, state, 6)
        self.assertEqual(len(scan['parts']), 1)
        self.assertEqual(state, {})

    def test_end_a_hold_before_a_rest_or_an_indented_fragment(self):
        for indent, pause in ((0, True), (130, False)):
            with self.subTest(indent=indent, pause=pause):
                scan = _response()[0]['scan']
                pitch = scan['parts'].pop()[0]['notes'][0]
                scan['pairs'].pop()
                state = dict(note=dict(pitch), last=pitch)
                previous = dict(notes=[pitch])
                if pause:
                    previous['rests'] = [dict(onset=2, length=1)]
                mixed_staves.continue_ison(scan, state, 6, previous, indent)
                self.assertFalse(state)
                self.assertEqual(len(scan['parts']), 1)
                self.assertFalse(pitch.get('tie_start'))

    def test_unison_continues_with_the_scanned_melody(self):
        scan = _response()[0]['scan']
        scan['parts'].pop()
        scan['pairs'].pop()
        state = dict(unison=True)
        mixed_staves.continue_ison(scan, state, 6)
        self.assertEqual([n['midi'] for n in scan['parts'][1][0]['notes']], [71, 71])
        self.assertTrue(state['unison'])

    def test_encore_staff_above_an_inserted_scan(self):
        box = dict(x0=40, x1=574, top=379, bottom=451)
        glyph = dict(x0=48, x1=72, top=368, bottom=392, y0=400, fontname='ABC+Anastasia',
                     matrix=(24, 0, 0, 24, 48, 434))
        self.assertFalse(mixed_staves._contains(box, glyph))
        self.assertTrue(mixed_staves._contains(box, dict(glyph, fontname='Times')))
        covered = dict(glyph, top=438, bottom=462, y0=330, matrix=(24, 0, 0, 24, 48, 364))
        self.assertTrue(mixed_staves._contains(box, covered))


    def test_scan_beside_vector_system(self):
        signs = []
        level = []
        for top, clef in [(80, 'G'), (156, 'F')]:
            level.extend(dict(x0=330, x1=560, y=top + 6 * i, thick=0.4) for i in range(5))
            signs.append(dict(kind='clef ' + clef, x=336, y=top + (6 if clef == 'F' else 18),
                              size=24, wide=12))
            signs.append(dict(kind='head whole', x=400, y=top + 12, size=24, wide=8))
        staves = vector._staves(level, signs)
        staves[1:1] = _response()
        words = [dict(text='Quickly', x0=336, x1=375, top=132, bottom=144)]
        result = vector._read(staves, signs, level, [dict(x=330, top=80, bottom=180)], [], words, '')
        self.assertEqual([s['system'] for s in result['vec_staves']], [0, 1, 0])
        self.assertEqual(result['bars'][1], [235])
        scan_notes = [n for n in result['notes'] if n['staff'] == 1]
        self.assertEqual([(n['x'], n['ison']) for n in scan_notes], [(100, False), (120, False), (100, True)])
        self.assertEqual(result['names'], {2: 'Ison'})
        self.assertEqual([len(p) for p in result['parts']], [2, 2, 2])
        self.assertEqual(result['parts'][2][1]['notes'][0]['step'], 'F')
        self.assertEqual(len(result['notes']), len(result['part_notes']))
        self.assertEqual([(m['mark'], m['staff'], m['onset']) for m in result['markings']],
                         [('quickly', 2, 0), ('breath-mark', 1, 1)])
        mark = result['markings'][1]
        self.assertEqual((mark['x'], mark['y']), (130, 133))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_separate_chant_lines_with_two_matching_stems(self):
        image = np.zeros((250, 890), dtype=np.uint8)
        staves = []
        for top, xs, stems in [(50, range(120, 805, 63), (186, 375, 754)),
                               (170, range(150, 805, 63), (188, 345, 754))]:
            lines = [[(20, top + 10 * i), (860, top + 10 * i)] for i in range(5)]
            staves.append(dict(left=20, right=860, space=10, lines=lines))
            image[top:top + 41:10, 20:861] = 1
            for x in xs:
                image[top + 22:top + 30, x:x + 12] = 1
                image[top - 10:top + 26, x + 10:x + 12] = 1
            for x in stems:
                image[top:top + 41, x:x + 2] = 1
        self.assertEqual(mixed_staves._image_systems(255 - image * 255, image, staves), [[0], [1]])
        image[50:211, 20:22] = 1
        self.assertEqual(mixed_staves._image_systems(255 - image * 255, image, staves), [[0, 1]])

    def test_staff_curve_at_mark(self):
        mark = _response(curved=True)[0]['scan']['markings'][0]
        # The mark is halfway between the first two lines at x = 220 in the original scan.
        self.assertEqual(mark['x'], 130)
        self.assertEqual(mark['y'], (216 + (72 + 85) / 2) / 2)
        self.assertNotIn('box', mark)

    def test_image_order(self):
        char = LTChar.__new__(LTChar)
        char.set_bbox((100, 215, 110, 230))
        stream = PDFStream({}, b'')
        image = LTImage('scan', stream, (50, 200, 550, 270))
        box = dict(stream=stream, x0=50, x1=550, top=530, bottom=600)
        page = SimpleNamespace(layout=[image, char], height=800)
        self.assertFalse(mixed_staves._foreground(page, box))
        page.layout.reverse()
        self.assertTrue(mixed_staves._foreground(page, box))
        stream.attrs['SMask'] = 1
        self.assertFalse(mixed_staves._foreground(page, box))

    def test_short_strokes_in_an_illustration(self):
        staff = dict(left=20, right=220, lines=[[(20, 10 + 8 * i), (220, 20 + 8 * i)] for i in range(5)])
        ink = np.zeros((64, 240), np.uint8)
        for x in range(20, 220):
            y = 10 + round((x - 20) / 20)
            ink[y:y + 33:8, x] = 1
        # Faded areas can interrupt real staff lines.
        ink[:, 70:90] = 0
        self.assertTrue(mixed_staves._staff_lines(ink, staff))
        ink[:, 120:] = 0
        self.assertFalse(mixed_staves._staff_lines(ink, staff))

    def test_blank_image_keeps_vector_score(self):
        image = dict(x0=50, x1=550, top=530, bottom=600, width=500, height=70, imagemask=False)
        page = SimpleNamespace(width=600, height=800, images=[image], chars=[])
        grey = np.full((800, 600), 255, np.uint8)
        with patch('scorereader.cli.load', return_value=(grey, 'test')):
            self.assertEqual(mixed_staves.read('test.pdf', 1, page), (page, []))


if __name__ == '__main__':
    unittest.main()
