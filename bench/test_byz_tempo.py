"""Check Byzantine tempo signs, row timing, and export."""
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from bench.audit_markings import check_exports
from bench.test_abc_roundtrip import _note
from scorereader import byz_repeats, byz_tempo, byzantine, cli
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _header(speed='150'):
    sign = dict(text='\uf07a', x0=60, x1=71.36, top=86, bottom=102, size=16, fontname='ABCD+EZSpecial-I')
    digits = [dict(text=ch, x0=76 + 5 * i, x1=81 + 5 * i, top=82, bottom=92, size=10, fontname='EZOmega')
              for i, ch in enumerate(speed)]
    return [sign, *digits]


class ByzantineTempoTest(unittest.TestCase):
    def test_separate_mode_rows_do_not_count_as_staves(self):
        rows = [{}, dict(_mid_header=True), {}, dict(_mid_martyria=True), {}]
        notes = [dict(staff=i) for i in (0, 2, 4)]
        marks = [dict(mark='agogi-gorgi', staff=2), dict(mark='repeat', staff=4)]
        self.assertEqual(byzantine._number_staves(rows, notes, marks), 3)
        self.assertEqual([n['staff'] for n in notes], [0, 1, 2])
        self.assertEqual([m['staff'] for m in marks], [1, 2])

    def test_regular_tempo_font(self):
        sign, *digits = _header('92')
        regular = dict(sign, fontname='ABCDEF+EZ-Special-I-Regular')
        rate, = byz_tempo.words([regular, *digits])
        self.assertEqual(rate['text'], '♩ = 92')
        agogi, = byz_tempo.words([dict(regular, text='\uf058')])
        self.assertEqual(agogi['text'], '𝂠')
        self.assertEqual(byz_tempo.words([dict(sign, fontname='EZ-Special-II-Regular')]), [])

    def test_small_pitch_cue_before_a_verse(self):
        cue = dict(font='EZPsaltica', code=0x33, x0=100, x1=121, size=14)
        scale = dict(font='EZFthora', code=0x57, x0=117, size=16)
        tempo = dict(font='EZSpecialI', code=0x78, x0=130, size=20)
        pitch = dict(font='EZPsaltica', code=0x6d, x0=150, size=20)
        items = [cue, scale, tempo, pitch]
        self.assertTrue(byzantine._is_header_row(dict(items=items), 'EZ'))
        # A full-size final syllable must stay in the melody.
        for melody in ([dict(cue, size=20), scale, tempo, pitch], [cue, scale, pitch],
                       [cue, tempo, pitch], [cue, scale, tempo], [cue, *items]):
            self.assertFalse(byzantine._is_header_row(dict(items=melody), 'EZ'))

    def test_scan_over_a_different_tempo(self):
        old = byz_tempo.words(_header())
        grey = np.full((140, 150), 255, np.uint8)
        grey[32:42, 60:67] = 0
        grey[31:38, 73:77] = 0
        grey[31:38, 79:83] = 0
        # Without a stroke above the chi, the scan gives no tempo.
        self.assertEqual(byz_tempo.visible_words(grey, old, 1, 1), [])
        grey[27:30, 61:65] = 0
        with patch('scorereader.metronome._speed', return_value='84'):
            mark, = byz_tempo.visible_words(grey, old, 1, 1)
        self.assertEqual((mark['text'], mark['top']), ('♩ = 84', 27))

    def test_header_without_pdf_text(self):
        grey = np.full((792, 612), 255, np.uint8)
        grey[350:360, 508:515] = 0
        grey[349:356, 521:525] = 0
        grey[349:356, 527:531] = 0
        self.assertEqual(byz_tempo.scanned_header(grey), [])
        grey[345:348, 509:513] = 0
        with patch('scorereader.metronome._speed', return_value='88'):
            mark, = byz_tempo.scanned_header(grey)
            self.assertEqual((mark['text'], mark['x0'], mark['top']), ('♩ = 88', 508, 345))
            self.assertEqual(byz_tempo.scanned_header(np.roll(grey, 300, axis=0)), [])
            self.assertEqual(byz_tempo.scanned_header(np.roll(grey, -300, axis=1)), [])

    def test_separate_tempo_signs_in_a_scan(self):
        grey = np.full((980, 1200), 255, np.uint8)
        cv2.line(grey, (300, 300), (315, 325), 0, 3)
        cv2.line(grey, (313, 300), (300, 325), 0, 3)
        self.assertEqual(byz_tempo.scanned_words(grey), [])
        cases = [
            ('𝂜', [[(298, 285), (309, 285), (309, 292)]]),
            ('𝂟', [[(305, 292), (305, 285), (316, 285)]]),
            ('𝂠', [[(304, 292), (304, 287), (314, 287), (314, 282), (324, 282)]]),
            ('𝂝', [[(293, 285), (303, 285), (303, 292)], [(311, 292), (311, 285), (321, 285)]]),
        ]
        for symbol, strokes in cases:
            image = grey.copy()
            cv2.polylines(image, [np.array(s) for s in strokes], False, 0, 3)
            mark, = byz_tempo.scanned_words(image)
            self.assertEqual(mark['text'], symbol)
            # A printed rate already includes the sign beside the number.
            rate = dict(text='♩ = 88', x0=290, x1=370, top=280, bottom=330)
            with patch.object(byz_tempo, 'scanned_header', return_value=[rate]):
                self.assertEqual(byz_tempo.scanned_words(image), [rate])

    def test_accented_ison_in_an_opening_phrase(self):
        image = np.full((100, 140), 255, np.uint8)
        image[36:46, 25:112] = 0
        image[18:46, 25:33] = 0
        row = dict(y0=15, y1=65)
        sign = dict(text='𝂟', top=2)
        self.assertFalse(byz_tempo.opening_ison(image, row, 20, 120, [sign]))
        image[52:65, 20:120] = 0
        self.assertTrue(byz_tempo.opening_ison(image, row, 20, 120, [sign]))
        for other in [[], [dict(sign, top=80)], [dict(sign, text='♩ = 88')]]:
            self.assertFalse(byz_tempo.opening_ison(image, row, 20, 120, other))
        image[18:36, 25:33] = 255
        self.assertFalse(byz_tempo.opening_ison(image, row, 20, 120, [sign]))

    def test_staffless_page_keeps_original_image(self):
        original, flat = object(), object()
        with patch.object(cli, 'load', return_value=(original, 'test')), \
                patch.object(cli, 'flat_paper', return_value=flat), \
                patch.object(cli, 'find_staves', return_value=[]) as find:
            ready = cli.prepare(Path('test.pdf'), 1)
        find.assert_called_once_with(flat)
        self.assertIs(ready['grey'], original)

    def test_signs_and_overprinted_digits(self):
        sign, *digits = _header('84')
        for code in ('\uf061', '\uf073', '\uf078', '\uf07a'):
            chars = [dict(sign, text=code, fontname='EZ Special-I'), *digits, *digits]
            word, = byz_tempo.words(chars)
            self.assertEqual(word['text'], '♩ = 84')
        alias = dict(sign, fontname='ABCDEF+X0123ABCD', text='(cid:89)')
        word, = byz_tempo.words([alias, *digits])
        self.assertEqual(word['text'], '♩ = 84')
        self.assertEqual(byz_tempo.words([dict(alias, x1=68), *digits]), [])

    def test_reject_unrelated_numbers(self):
        sign, *digits = _header()
        for chars in (digits, _header('2005'), _header('0'), [dict(sign, text='\uf020'), *digits],
                      [dict(sign, fontname='Times'), *digits], [dict(sign, top=100), *digits],
                      [dict(sign, x1=50), *digits]):
            self.assertFalse(any(w['text'].startswith('♩') for w in byz_tempo.words(chars)))

    def test_inline_signs_follow_the_next_neume(self):
        sign = _header()[0]
        cases = [(dict(sign, text=chr(0xf000 + ord(code))), symbol)
                 for code, symbol in zip('SaszxX', '𝂚𝂛𝂜𝂝𝂟𝂠')]
        cases.extend((dict(sign, fontname='ABCDEF+Neanes', text=chr(0xe120 + offset)), symbol)
                     for offset, symbol in enumerate('𝂚𝂛𝂜𝂝𝂞𝂟𝂠𝂡'))
        self.assertEqual(byz_tempo.words([dict(sign, fontname='Times', text='\ue124')]), [])
        for glyph, symbol in cases:
            words = byz_tempo.words([glyph, glyph])
            events = [dict(row=0, cx=45), dict(row=0, cx=84), dict(row=1, cx=45)]
            lyrics, directions = byz_repeats.read(words, [dict(y=100), dict(y=160)], events)
            self.assertEqual(lyrics, [])
            notes = [_note(Fraction(i, 2), Fraction(1, 2), 1, 'G', 4, x=e['cx']) for i, e in enumerate(events)]
            parts = [[dict(notes=notes, key=0, clef='G')]]
            flat = [dict(staff=e['row'], bar=0) for e in events]
            mark, = byz_repeats.attach(parts, flat, directions)
            self.assertEqual((mark['text'], mark['onset']), (symbol, 0.5))
            self.assertIn(symbol, musicxml(parts))
            self.assertIn(symbol, to_abc(parts))
            self.assertEqual(check_exports(parts, {}), {})

    def test_sign_after_the_last_neume(self):
        word, = byz_tempo.words([_header()[0]])
        events = [dict(row=0, cx=44), dict(row=1, cx=12)]
        mark, = byz_tempo.directions([word], [dict(y=100), dict(y=160)], events)
        self.assertEqual(mark['staff'], 1)

    def test_sign_before_a_page_break(self):
        word, = byz_tempo.words([_header()[0]])
        marks = byz_tempo.directions([word], [dict(y=100)], [dict(row=0, cx=30)])
        parts = [[dict(notes=[_note(0, Fraction(3, 2), 1, 'G', 4, x=30)], key=0, clef='G')]]
        mark, = byz_repeats.attach(parts, [dict(staff=0, bar=0)], marks)
        self.assertEqual(mark['onset'], 1.5)
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(byz_tempo.directions([word], [dict(y=40)], [dict(row=0, cx=30)]), [])

    def test_tempo_beside_a_final_repeat(self):
        sign, = byz_tempo.words([_header()[0]])
        repeat = dict(text='Repeat', x0=5, x1=42, top=89, bottom=101)
        rows, events = [dict(y=34)], [dict(row=0, cx=30)]
        directions = byz_tempo.directions([repeat, sign], rows, events)
        parts = [[dict(notes=[_note(0, Fraction(3, 2), 1, 'G', 4, x=30)], key=0, clef='G')]]
        mark, = byz_repeats.attach(parts, [dict(staff=0, bar=0)], directions)
        self.assertEqual((mark['mark'], mark['onset']), ('agogi-metria', 1.5))
        self.assertEqual(check_exports(parts, {}), {})
        for other in [dict(repeat, text='Repeated'), dict(repeat, top=60, bottom=72),
                      dict(repeat, x0=90, x1=127)]:
            self.assertEqual(byz_tempo.directions([other, sign], rows, events), [])

    def test_tempo_after_mode_signature(self):
        page = SimpleNamespace(chars=_header(), annots=[])
        words = byz_repeats.annotations(page)
        words.extend([dict(text='150', x0=76, x1=91, top=82, bottom=92),
                      dict(text='(Repeat)', x0=20, x1=40, top=50, bottom=60),
                      dict(text='Amen', x0=76, x1=91, top=130, bottom=140)])
        rows = [dict(y=y) for y in (30, 100, 120)]
        lyrics, directions = byz_repeats.read(words, rows, [dict(row=0), dict(row=2)])
        self.assertEqual(lyrics, [words[-1]])
        notes = [_note(Fraction(i, 2), Fraction(1, 2), 1, 'G', 4, x=12 + 30 * i) for i in range(3)]
        parts = [[dict(notes=notes, key=0, clef='G')]]
        flat = [dict(staff=s, bar=0) for s in (0, 2, 2)]
        marks = byz_repeats.attach(parts, flat, directions)
        self.assertCountEqual([(m['mark'], m['staff'], m['onset']) for m in marks],
                              [('repeat', 0, 0.5), ('metronome', 2, 0.5)])
        self.assertEqual(check_exports(parts, {}), {})
        xml = ET.fromstring(musicxml(parts))
        self.assertEqual(xml.findtext('.//metronome/beat-unit'), 'quarter')
        self.assertEqual(xml.findtext('.//metronome/per-minute'), '150')
        self.assertIn('[Q:1/4=150]', to_abc(parts))


if __name__ == '__main__':
    unittest.main()
