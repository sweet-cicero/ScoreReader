"""Check scanned ornaments and navigation symbols on drawn and engraved staves."""
from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import drawn_check
from scorereader.layers import read_layers
from scorereader.ornaments import detect


def _read(grey: np.ndarray) -> list[dict]:
    staves = drawn_check.find_staves(grey)
    systems = drawn_check.find_systems(grey, staves)
    clean, places = drawn_check.clean_page(grey, staves, systems)
    layers = read_layers(clean, places)
    return detect(layers, layers['staves'])


class OrnamentTest(unittest.TestCase):
    def test_separate_ornament_above_a_downstem(self):
        from scorereader.ornaments import without_symbol_heads

        ink = np.zeros((200, 340), np.uint8)
        staff = dict(rows=[80, 100, 120, 140, 160], space=20)
        box = (100, 40, 140, 75)
        up = dict(direction='up', x=130, end=40)
        down = dict(direction='down', x=110, end=160)
        note = dict(staff=0, cx=120, cy=90, stems=[up, down], tails=dict(up=0, down=1))
        loop = dict(staff=0, cx=112, cy=65, stems=[down])
        peak = dict(staff=0, cx=118, cy=53, stems=[up])
        ink[40:75, 115:132] = 1
        ink[90:160, 110] = 1

        def read(*heads):
            return without_symbol_heads(ink, [staff], list(heads), [box])

        self.assertEqual(read(loop, peak), [loop, peak])
        # Keep an independent stem and any real stem that crosses the gap.
        ink[75:90, 130] = 1
        self.assertEqual(read(note, loop), [note, loop])
        self.assertEqual(note['stems'], [up, down])
        ink[75:90, 130] = 0
        chord = dict(loop, stems=[dict(direction='down', x=102, end=145)])
        self.assertEqual(read(note, loop, peak, chord), [note, chord])
        self.assertEqual(note['stems'], [down])
        self.assertEqual(note['tails'], dict(down=1))

    def test_symbol_above_the_top_line_and_first_ledger(self):
        from scorereader.ornaments import without_symbol_heads

        staff = dict(rows=[100, 120, 140, 160, 180], space=20)
        for y in (100, 90, 80):
            with self.subTest(y=y):
                ink = np.zeros((200, 240), np.uint8)
                box = (72, y - 56, 120, y - 15)
                ink[y - 56:y - 15, 90:95] = 1
                ink[y - 9:y + 8, 82:106] = 1
                ink[y:y + 70, 82:85] = 1
                down = dict(direction='down', x=83, end=y + 69)
                up = dict(direction='up', x=92, end=y - 56)
                note = dict(staff=0, cx=94, cy=y, stems=[up, down])
                loop = dict(staff=0, cx=91, cy=y - 25, stems=[dict(down, x=85, end=y + 60)])
                independent = dict(loop, stems=[dict(down, x=107)])
                partial = dict(loop, stems=[dict(down, end=None)])
                heads = [note, loop, independent, partial]
                result = without_symbol_heads(ink, [staff], heads, [box])
                self.assertEqual(result, [note, independent, partial])
                self.assertEqual(note['stems'], [down])

    def test_keep_a_stem_that_connects_the_ledger_note_to_the_symbol(self):
        from scorereader.ornaments import without_symbol_heads

        ink = np.zeros((200, 240), np.uint8)
        staff = dict(rows=[100, 120, 140, 160, 180], space=20)
        ink[24:80, 106] = 1
        stems = [dict(direction='down', x=83, end=148), dict(direction='up', x=106, end=24)]
        note = dict(staff=0, cx=94, cy=80, stems=stems)
        result = without_symbol_heads(ink, [staff], [note], [(72, 24, 120, 65)])
        self.assertEqual(result, [note])
        self.assertEqual(note['stems'], stems)

    def test_hard_chromatic_fthora_below_the_note(self):
        from fractions import Fraction

        from bench.audit_markings import check_exports
        from scorereader.abc_export import to_abc
        from scorereader.markings import attach
        from scorereader.music import musicxml

        staff = dict(rows=[90, 110, 130, 150, 170], x0=20, x1=420, space=20)
        ink = np.zeros((260, 440), np.uint8)
        for y in staff['rows']:
            cv2.line(ink, (20, y), (420, y), 1, 2)
        # The first ring has a descending stroke. The second ring has a horizontal line.
        for x, slope in ((100, 5), (220, 0)):
            cv2.circle(ink, (x, 215), 10, 1, 1)
            cv2.line(ink, (x - 23, 215 - slope), (x + 23, 215 + slope), 1, 2)
            for side in (1, -1):
                cv2.line(ink, (x + side * 23, 215 + side * slope), (x + side * 27, 215), 1, 2)
                cv2.circle(ink, (x + side * 25, 215 - side * slope), 4, 1, -1)
        cv2.ellipse(ink, (340, 215), (15, 10), 20, 0, 360, 1, 4)
        cv2.line(ink, (313, 215), (367, 215), 1, 2)
        symbols = detect(dict(ink=ink, space=20), [staff])
        self.assertEqual([s['mark'] for s in symbols], ['fthora-hard-chromatic-pa'])
        note = dict(step='D', octave=4, alter=0, midi=62, length=Fraction(1, 2), onset=Fraction(0), voice=1, x=100)
        bar = dict(notes=[note], key=-2, clef='G')
        original = note.copy()
        marks = attach([staff], {0: [bar]}, symbols)
        self.assertEqual((marks[0]['placement'], marks[0]['onset']), ('below', 0))
        self.assertEqual(note, original)
        parts = [[bar]]
        self.assertIn('<words>𝃅</words>', musicxml(parts))
        self.assertIn('"_𝃅"', to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_vertical_stroke(self):
        staff = dict(rows=[150, 170, 190, 210, 230], x0=20, x1=690, space=20)
        ink = np.zeros((350, 720), np.uint8)
        for y in staff['rows']:
            cv2.line(ink, (20, y), (690, y), 1, 2)
        zigzag = np.array([[0, 18], [14, 0], [24, 10], [35, 0], [46, 11], [59, 0], [59, 3],
                           [45, 20], [34, 10], [24, 20], [13, 10], [0, 20]], dtype=np.int32)
        for x in (90, 240):
            cv2.fillPoly(ink, [zigzag + (x, 110)], 1)
        cv2.line(ink, (270, 104), (270, 136), 1, 2)
        cv2.ellipse(ink, (420, 92), (20, 31), 0, 0, 360, 1, 3)
        cv2.line(ink, (385, 92), (455, 92), 1, 2)
        cv2.line(ink, (420, 52), (420, 132), 1, 2)
        original = ink.copy()
        marks = detect({'space': 20, 'ink': ink}, [staff])
        self.assertEqual([m['mark'] for m in marks], ['inverted-mordent', 'mordent', 'coda'])
        self.assertEqual([m['x'] for m in marks], [120, 270, 420.5])
        np.testing.assert_array_equal(ink, original)

    def test_lyrics_and_ledger_notes(self):
        grey = drawn_check.draw()
        cv2.putText(grey, 'Christ is risen. Glory to Thee!', (520, 475), cv2.FONT_HERSHEY_TRIPLEX, 1.2, 0, 2)
        cv2.line(grey, (280, 280), (328, 280), 0, 2)
        cv2.ellipse(grey, (304, 280), (15, 9), 0, 0, 360, 0, 4)
        self.assertEqual(_read(grey), [])
        self.assertEqual(detect({}, []), [])

    def test_filled_heads_on_ledger_lines_do_not_form_a_coda(self):
        staff = dict(rows=[150, 170, 190, 210, 230], x0=20, x1=690, space=20)
        ink = np.zeros((320, 720), np.uint8)
        for y in staff['rows']:
            cv2.line(ink, (20, y), (690, y), 1, 2)
        for x in (90, 180, 260):
            cv2.ellipse(ink, (x, 98), (12, 20), 25, 0, 360, 1, -1)
            cv2.line(ink, (x - 21, 98), (x + 21, 98), 1, 3)
        self.assertEqual(detect({'space': 20, 'ink': ink}, [staff]), [])

    def test_breve_on_a_ledger_line_is_not_a_fthora(self):
        staff = dict(rows=[52, 80, 108, 136, 164], x0=20, x1=420, space=28)
        ink = np.zeros((260, 440), np.uint8)
        for y in staff['rows']:
            cv2.line(ink, (20, y), (420, y), 1, 2)
        for x in (254, 326):
            cv2.line(ink, (x, 177), (x, 207), 1, 5)
        cv2.ellipse(ink, (290, 192), (18, 14), -20, 0, 360, 1, 5)
        cv2.line(ink, (254, 192), (326, 192), 1, 4)
        self.assertEqual(detect({'space': 28, 'ink': ink}, [staff]), [])

    def test_noteheads_on_ledger_lines_do_not_form_mordents(self):
        staff = dict(rows=[140, 162, 184, 206, 228], x0=20, x1=690, space=22)
        ink = np.zeros((350, 720), np.uint8)
        for y in staff['rows']:
            cv2.line(ink, (20, y), (690, y), 1, 2)
        for x, y in ((110, 118), (320, 250), (510, 274)):
            cv2.ellipse(ink, (x, y), (13, 11), 30, 0, 360, 1, -1)
            cv2.line(ink, (x - 16, y), (x + 16, y), 1, 5)
        self.assertEqual(detect({'space': 22, 'ink': ink}, [staff]), [])

    @unittest.skipUnless(shutil.which('rsvg-convert'), 'Install rsvg-convert for the engraving test.')
    def test_engraved_fortissimo_preserves_notes_without_adding_a_segno(self):
        try:
            import verovio
        except ImportError:
            self.skipTest('Install Verovio for the engraving test.')
        from bench.audit_markings import check_exports, page_marks
        from bench.check_mark_exports import compare
        from tools.verovio_synth import _render_svg_to_grey

        levels = ('p', 'mf', 'ff', 'sfz')
        notes = ''.join(f'<direction placement="above"><direction-type><dynamics><{level}/></dynamics>'
                        '</direction-type></direction><note><pitch><step>C</step><octave>5</octave></pitch>'
                        '<duration>1</duration><type>quarter</type></note>' for level in levels)
        score = ('<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Voice</part-name>'
                 '</score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
                 '<time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef>'
                 f'</attributes>{notes}</measure></part></score-partwise>')
        labels = [dict(mark=level, staff=0, bar=0, voice=1, onset=i, placement='above')
                  for i, level in enumerate(levels)]
        for font, width, spacing in (('Leipzig', 1160, 0.75), ('Petaluma', 1478, 0.65)):
            with self.subTest(font=font):
                toolkit = verovio.toolkit()
                toolkit.setOptions(dict(font=font, adjustPageHeight=True, adjustPageWidth=True, breaks='none',
                                        header='none', footer='none', spacingLinear=spacing,
                                        spacingNonLinear=spacing, pageMarginTop=150))
                self.assertTrue(toolkit.loadData(score))
                grey = _render_svg_to_grey(toolkit.renderToSVG(1), width)
                staves = drawn_check.find_staves(grey)
                systems = drawn_check.find_systems(grey, staves)
                result = drawn_check.read_page(*drawn_check.clean_page(grey, staves, systems))
                self.assertCountEqual([m['mark'] for m in page_marks(result)], levels)
                self.assertEqual([(n['midi'], n['onset']) for n in result['notes']], [(72, i) for i in range(4)])
                abc = {}
                self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml'], parsed_abc=abc), {})
                counts, errors = compare(labels, result, abc)
                self.assertEqual(errors, [])
                self.assertEqual(counts['both'], len(labels))

    @unittest.skipUnless(shutil.which('rsvg-convert'), 'Install rsvg-convert for the engraving test.')
    def test_engraved_score(self):
        try:
            import verovio
        except ImportError:
            self.skipTest('Install Verovio for the engraving test.')
        from tools.verovio_synth import SMUFL_FONTS, _render_svg_to_grey

        expected = ['segno', 'trill-mark', 'mordent', 'inverted-mordent', 'turn', 'inverted-turn', 'coda']
        music = []
        for mark in expected:
            notation = ''
            if mark in ('segno', 'coda'):
                music.append(f'<direction placement="above"><direction-type><{mark}/></direction-type></direction>')
            else:
                notation = f'<notations><ornaments><{mark}/></ornaments></notations>'
            music.append('<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration>'
                         f'<type>quarter</type>{notation}</note>')
        score = ('<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Voice</part-name>'
                 '</score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
                 '<time><beats>7</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef>'
                 f'</attributes>{"".join(music)}</measure></part></score-partwise>')
        for font in SMUFL_FONTS:
            with self.subTest(font=font):
                toolkit = verovio.toolkit()
                toolkit.setOptions(dict(font=font, adjustPageHeight=True, adjustPageWidth=True, breaks='none',
                                        header='none', footer='none', spacingLinear=0.5, spacingNonLinear=0.5,
                                        pageMarginTop=150))
                self.assertTrue(toolkit.loadData(score))
                grey = _render_svg_to_grey(toolkit.renderToSVG(1), 1200)
                from bench.audit_markings import check_exports, page_marks
                from bench.check_mark_exports import compare

                staves = drawn_check.find_staves(grey)
                systems = drawn_check.find_systems(grey, staves)
                result = drawn_check.read_page(*drawn_check.clean_page(grey, staves, systems))
                labels = [dict(mark=name, staff=0, bar=0, voice=1, onset=i, placement='above')
                          for i, name in enumerate(expected)]
                self.assertCountEqual([{k: m[k] for k in labels[0]} for m in page_marks(result)], labels)
                abc = {}
                self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml'], parsed_abc=abc), {})
                counts, errors = compare(labels, result, abc)
                self.assertEqual(errors, [])
                self.assertEqual(counts['both'], len(labels))
                # The loops of a turn must not add a note to the chord below it.
                self.assertEqual([(n['step'], n['octave']) for n in result['notes']], [('C', 5)] * len(labels))


if __name__ == '__main__':
    unittest.main()
