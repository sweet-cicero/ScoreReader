"""Check Byzantine tempo signs, row timing, and export."""
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from bench.audit_markings import check_exports
from bench.test_abc_roundtrip import _note
from scorereader import byz_repeats, byz_tempo, cli
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _header(speed='150'):
    sign = dict(text='\uf07a', x0=60, x1=71.36, top=86, bottom=102, size=16, fontname='ABCD+EZSpecial-I')
    digits = [dict(text=ch, x0=76 + 5 * i, x1=81 + 5 * i, top=82, bottom=92, size=10, fontname='EZOmega')
              for i, ch in enumerate(speed)]
    return [sign, *digits]


class ByzantineTempoTest(unittest.TestCase):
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
        for chars in (digits, [sign], _header('2005'), _header('0'), [dict(sign, text='\uf020'), *digits],
                      [dict(sign, fontname='Times'), *digits], [dict(sign, top=100), *digits],
                      [dict(sign, x1=50), *digits]):
            self.assertEqual(byz_tempo.words(chars), [])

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
