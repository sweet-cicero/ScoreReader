"""Check the printed octaves of treble parts above a bass staff."""
import io
import unittest

from bench.audit_markings import check_exports
from bench.test_abc_roundtrip import musicxml_to_parts, parse_abc
from scorereader import vector
from scorereader.abc_export import to_abc


def _label(name, y, x=50):
    return dict(text=name, x0=x - 30, x1=x, top=y - 5, bottom=y + 5, fontname='Times-Roman')


def _score(names, *, opening=None, spacing=70, middle='clef G'):
    centers = [100, 100 + spacing, 100 + 2 * spacing]
    staves = [dict(lines=[y - 12, y - 6, y, y + 6, y + 12], gap=6, x0=62, x1=330) for y in centers]
    lines = [dict(x=62, top=88, bottom=centers[-1] + 12)]
    signs = []
    for y, clef in zip(centers, ('clef G', middle, 'clef F')):
        signs.extend([dict(kind=clef, x=68, y=y + (6 if clef != 'clef F' else -6), size=24, wide=12),
                      dict(kind='head black', x=116, y=y, size=24, wide=8)])
        lines.append(dict(x=124, top=y - 20, bottom=y))
    signs.append(dict(kind='sharp', x=106, y=centers[1], size=24, wide=6))
    words = [_label(name, centers[1] + 8 * i) for i, name in enumerate(names)]
    return vector._read(staves, signs, [], lines, [], words, 'Choir', opening_layout=opening)


class ChoirPitchTest(unittest.TestCase):
    def check_middle(self, score, clef, octave):
        parts = score['parts']
        self.assertEqual([part[0]['clef'] for part in parts], ['G', clef, 'F'])
        self.assertFalse(check_exports(parts, score['names'], score['musicxml']))
        restored = musicxml_to_parts(io.StringIO(score['musicxml']))[0]
        abc = parse_abc(to_abc(parts, names=score['names']), strict_meter=False)
        for note in (parts[1][0]['notes'][0], restored[1][0]['notes'][0],
                     abc['voices']['P2']['bars'][0]['events'][0]['notes'][0]):
            self.assertEqual((note['step'], note['octave'], note['alter'], note['accidental']),
                             ('B', octave, 1, 'sharp'))

    def test_alto_and_shared_soprano_keep_the_written_pitch(self):
        for names in (['Alto'], ['A'], ['Soprano', 'Tenor'], ['S.', 'T.']):
            with self.subTest(names=names):
                self.check_middle(_score(names), 'G', 4)

    def test_tenor_and_printed_octave_change(self):
        self.check_middle(_score(['Tenor']), 'G8vb', 3)
        self.check_middle(_score([]), 'G8vb', 3)
        self.check_middle(_score(['Alto'], middle='clef G8'), 'G8vb', 3)

    def test_continuation_requires_the_same_spacing(self):
        staves = [dict(lines=[y - 12, y - 6, y, y + 6, y + 12], x0=62, gap=6) for y in (100, 170, 240)]
        words = [_label('Soprano', 100), _label('Soprano', 165), _label('Tenor', 175), _label('Bass', 240)]
        layout = vector._treble_layout(staves, words)
        self.assertEqual(layout, (70, 70))
        self.check_middle(_score([], opening=layout), 'G', 4)
        self.check_middle(_score([], opening=layout, spacing=96), 'G8vb', 3)
        self.check_middle(_score(['Tenor'], opening=layout), 'G8vb', 3)

    def test_ignore_lyrics_and_another_staff(self):
        staff = dict(lines=[88, 94, 100, 106, 112], x0=62, gap=6)
        words = [_label('A', 123, x=145), _label('Alto', 165), _label('Tenor', 100)]
        self.assertEqual(vector._voice_labels(staff, words), {'t'})


if __name__ == '__main__':
    unittest.main()
