"""Check the PDF reference pitch independently of reader pitch calculations."""
import unittest

from bench.accidental_reference import _anchors, _pitch, _staff_lines, pitch_labels


def symbol(char, x, y, size=24):
    return dict(font='Maestro', size=size, chars=[(ord(char), 0, (x - 3, y), (x - 3, y - 8, x + 3, y))])


class AccidentalReferenceTest(unittest.TestCase):
    def test_sonata_treble_clef_is_on_the_bottom_line(self):
        head = (130, 93, 24, 'Sonata')
        clefs = [(40, 96, 24, 'G4', 'Sonata')]
        staff = [(20, 200, [72, 78, 84, 90, 96])]
        self.assertEqual(_pitch(head, clefs, staff)[:2], ('F', 4))
        self.assertIsNone(_pitch(head, clefs))

    def test_repeat_print_of_clef_and_enlarged_head(self):
        clefs = [(40, 90, 20, 'Maestro'), (40.001, 90.001, 20, 'Maestro')]
        clefs = [(x, y, size, 'G4', face) for x, y, size, face in clefs]
        head = (100, 85, 23, 'Maestro')
        self.assertIsNone(_pitch(head, clefs))
        staff = [(20, 200, [75, 80, 85, 90, 95])]
        self.assertEqual(_pitch(head, clefs, staff)[:2], ('B', 4))

    def test_displaced_sign_requires_a_unique_head(self):
        spans = [symbol('&', 30, 90), symbol('n', 81, 88.4), symbol('œ', 90, 90)]
        mark = dict(mark='natural', x=81, y=88.4, target_x=90, target_y=90)
        labels, _ = pitch_labels([mark], spans)
        self.assertEqual(len(labels), 1)
        labels, skipped = pitch_labels([mark], [*spans, symbol('œ', 90, 87)])
        self.assertFalse(labels)
        self.assertEqual(skipped, {'uncertain_alignment': 1})

    def test_printed_tenor_label(self):
        cue = dict(font='Times', size=10, chars=[(ord(c), 0, (12, 90), (12, 80, 16, 90)) for c in 'T.'])
        clef = symbol('&', 30, 90)
        self.assertEqual(_anchors([cue, clef])[1][0][3], 'G3')
        self.assertEqual(_anchors([cue, symbol('&', 30, 170)])[1][0][3], 'G4')

    def test_repeat_the_tenor_only_with_the_same_staff_positions(self):
        cue = dict(font='Times', size=10, chars=[(ord('T'), 0, (12, 90), (12, 80, 16, 90))])
        spans = [cue]
        for x, y, gap in [(40, 90, 64), (30, 310, 64), (30, 530, 48)]:
            spans.extend([symbol('&', x, y - gap), symbol('&', x, y), symbol('?', x, y + 60)])
        self.assertEqual([c[3] for c in _anchors(spans)[1][1::3]], ['G3', 'G3', 'G4'])
        opening = []
        _anchors(spans[:4], tenor_patterns=opening)
        continuation = _anchors(spans[4:], tenor_patterns=opening)[1]
        self.assertEqual([c[3] for c in continuation[1::3]], ['G3', 'G4'])

    def test_noteworthy_composer_clefs_and_octave_mark(self):
        staff = [(20, 200, [72, 78, 84, 90, 96])]
        clefs = [dict(symbol(c, 40, y, 30), font='NWC2STDA') for c, y in [('a', 96), ('M', 111)]]
        self.assertEqual(_anchors(clefs)[1][0][3], 'G3')
        self.assertEqual(_pitch((100, 90, 30, 'NWC2STDA'), _anchors(clefs)[1], staff)[:2], ('G', 3))
        bass = [(40, 96, 30, 'F3', 'NWC2STDA')]
        self.assertEqual(_pitch((100, 81, 30, 'NWC2STDA'), bass, staff)[:2], ('E', 3))

    def test_small_head_uses_the_full_staff_size(self):
        spans = [symbol('&', 30, 90), symbol('b', 84, 81, 15), symbol('œ', 90, 81, 15)]
        mark = dict(mark='flat', x=84, y=81, target_x=90, target_y=81)
        labels, skipped = pitch_labels([mark], spans)
        self.assertFalse(skipped)
        note, = labels
        self.assertEqual((note['step'], note['octave'], note['small_head']), ('C', 5, True))

    def test_anastasia_clef_uses_bottom_line(self):
        spans = [dict(s, font='Anastasia') for s in (symbol('&', 30, 102), symbol('b', 81, 90),
                                                     symbol('œ', 90, 90))]
        labels, skipped = pitch_labels([dict(mark='flat', x=81, y=90, target_x=90, target_y=90)], spans)
        self.assertFalse(skipped)
        note, = labels
        self.assertEqual((note['step'], note['octave'], note['clef_y']), ('B', 4, 96))

    def test_petrucci_staff_height_can_exceed_the_font_size(self):
        paths = [dict(items=[('l', (20, y), (200, y))]) for y in (72, 78, 84, 90, 96)]
        staves = list(_staff_lines(paths))
        head, clefs = (100, 75, 20, 'Petrucci'), [(40, 90, 20, 'G4', 'Petrucci')]
        self.assertEqual(_pitch(head, clefs, staves)[:2], ('E', 5))
        self.assertIsNone(_pitch(head, clefs, list(_staff_lines(paths[:-1]))))
        self.assertIsNone(_pitch(head, clefs, staves + staves))

    def test_mixed_fonts_and_both_edges_of_each_printed_line(self):
        lines = [dict(items=[('l', (20, y + dy), (200, y + dy))])
                 for y in (72, 78, 84, 90, 96) for dy in (-0.12, 0.12)]
        staves = list(_staff_lines(lines))
        self.assertEqual(staves, [(20, 200, [72, 78, 84, 90, 96])])
        head, clefs = (100, 78, 24, 'Petrucci'), [(40, 90, 23, 'G4', 'Maestro')]
        self.assertEqual(_pitch(head, clefs, staves)[:2], ('D', 5))
        self.assertIsNone(_pitch(head, clefs))

    def test_ledger_and_vivo_bottom_line(self):
        staff = [(20, 200, [72, 78, 84, 90, 96])]
        clefs = [(40, 96, 24, 'F3', 'Vivo')]
        self.assertEqual(_pitch((100, 54, 24, 'Vivo'), clefs, staff)[:2], ('G', 4))
        self.assertIsNone(_pitch((100, 51, 24, 'Vivo'), clefs, staff))

    def test_rounded_internal_line(self):
        staff = [(20, 200, [72, 78, 84, 89.7, 96])]
        clefs = [(40, 89.7, 24, 'G4', 'Maestro')]
        self.assertEqual(_pitch((100, 80.5, 24, 'Maestro'), clefs, staff)[:2], ('C', 5))
        self.assertIsNone(_pitch((100, 79.5, 24, 'Maestro'), clefs, staff))

    def test_clef_line_and_diatonic_steps(self):
        for clef, y, pitch in [('&', 90, 'G4'), ('&', 81, 'C5'), ('&', 108, 'A3'),
                               ('?', 90, 'F3'), ('?', 105, 'A2'), ('V', 90, 'G3')]:
            with self.subTest(clef=clef, y=y):
                spans = [symbol(clef, 30, 90), symbol('#', 81, y), symbol('œ', 90, y)]
                # An input event or a decoded pitch must not determine the label.
                mark = dict(mark='sharp', x=81, y=y, target_x=90, target_y=y, step='E', octave=8, alter=-1)
                labels, skipped = pitch_labels([mark], spans)
                self.assertFalse(skipped)
                note, = labels
                self.assertEqual((note['step'], note['octave'], note['alter']), (pitch[0], int(pitch[1]), 1))

    def test_natural_and_flat_on_different_heads(self):
        spans = [symbol('&', 30, 90), symbol('b', 81, 84), symbol('n', 81, 90),
                 symbol('œ', 90, 84), symbol('œ', 90, 90)]
        marks = [dict(mark=name, x=81, y=y, target_x=90, target_y=y) for name, y in [('flat', 84), ('natural', 90)]]
        labels, _ = pitch_labels(marks, spans)
        self.assertEqual([(m['step'], m['octave'], m['alter']) for m in labels], [('B', 4, -1), ('G', 4, 0)])

    def test_reject_hidden_misaligned_and_ambiguous_signs(self):
        clef, sign, head = symbol('&', 30, 90), symbol('#', 81, 90), symbol('œ', 90, 90)
        mark = dict(mark='sharp', x=81, y=90, target_x=90, target_y=90)
        for symbols in [[clef, head], [clef, sign, dict(head, opacity=0)], [clef, dict(sign, type=3), head],
                        [clef, symbol('?', 30, 99), sign, head], [symbol('&', 105, 90), sign, head]]:
            labels, skipped = pitch_labels([mark], symbols)
            self.assertEqual(labels, [])
            self.assertEqual(sum(skipped.values()), 1)
        labels, skipped = pitch_labels([dict(mark, target_y=93)], [clef, sign, symbol('œ', 90, 93)])
        self.assertEqual(skipped, {'uncertain_alignment': 1})

    def test_arrow_needs_the_printed_direction_and_a_unique_pitch(self):
        for char, name, alter in [('j', 'flat-up', -1), ('L', 'sharp-down', 1)]:
            sign = dict(symbol(char, 81, 88), font='EngraverFontExtras')
            spans = [symbol('&', 30, 90), sign, symbol('œ', 90, 90)]
            mark = dict(mark=name, x=81, y=88, target_x=90, target_y=90)
            labels, skipped = pitch_labels([mark], spans)
            self.assertFalse(skipped)
            note, = labels
            self.assertEqual((note['step'], note['octave'], note['mark'], note['alter']), ('G', 4, name, alter))
            self.assertFalse(pitch_labels([dict(mark, mark='flat')], spans)[0])
            self.assertFalse(pitch_labels([mark], [*spans, symbol('œ', 90, 87)])[0])

    def test_ison_letter_and_sign_can_use_different_fonts(self):
        clef = symbol('&', 30, 90)
        letter = dict(symbol('B', 87, 63.3, 10), font='Times')
        sign = symbol('b', 93, 61, 12)
        mark = dict(mark='flat', ison=True, x=90, y=60, size=10, step='C', octave=2)
        labels, skipped = pitch_labels([mark], [clef, letter, sign])
        self.assertFalse(skipped)
        cue, = labels
        self.assertEqual((cue['step'], cue['octave'], cue['alter']), ('B', 4, -1))
        text_sign = dict(symbol('♭', 93, 63.3, 8), font='Times')
        self.assertEqual(pitch_labels([mark], [clef, letter, text_sign])[0], labels)
        for spans in ([clef, letter], [letter, sign], [clef, letter, dict(sign, opacity=0)],
                      [clef, letter, sign, symbol('?', 30, 105)], [clef, letter, symbol('#', 93, 61)]):
            self.assertEqual(pitch_labels([mark], spans), ([], {'uncertain_ison': 1}))

    def test_editorial_signs_do_not_change_pitch(self):
        signs = [dict(mark='sharp', editorial=True), dict(mark='flat', ison=True)]
        labels, skipped = pitch_labels(signs, [])
        self.assertFalse(labels or skipped)


if __name__ == '__main__':
    unittest.main()
