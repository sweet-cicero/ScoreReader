"""Check fermatas on grace notes before a pitch and before a barline."""
import unittest
from xml.etree import ElementTree

from bench.audit_markings import check_exports, check_split
from bench.test_abc_roundtrip import assert_abc_markings, parse_abc
from scorereader import vector
from scorereader.abc_export import to_abc


class GraceHoldTest(unittest.TestCase):
    def test_grace_pitch_uses_the_last_printed_sign_in_the_bar(self):
        from scorereader.music import grace_alter

        bar = dict(notes=[dict(x=20, place=0, alter=0, tie_stop=True),
                          dict(x=40, place=0, alter=0, accidental='natural', voice=2),
                          dict(x=50, place=7, alter=1, accidental='sharp'),
                          dict(x=80, place=0, alter=-1, accidental='flat')],
                   graces=[dict(x=60, place=0, alter=1, accidental='sharp')])
        self.assertEqual(grace_alter(bar, 0, 30, -1), -1)
        self.assertEqual(grace_alter(bar, 0, 55, -1), 0)
        self.assertEqual(grace_alter(bar, 0, 70, -1), 1)
        self.assertEqual(grace_alter(bar, 0, 90, -1), -1)

    def test_grace_notes_with_and_without_a_slash(self):
        from scorereader.music import musicxml

        parts = self.score(False)['parts']
        graces = parts[0][0]['graces']
        graces[0]['slash'] = False
        graces.append(dict(graces[0], x=110, step='D', slash=True, fermata=False))
        abc = to_abc(parts)
        self.assertIn('!invertedfermata!{c}{/d}', abc)
        xml = musicxml(parts)
        self.assertIn('<grace slash="no"/>', xml)
        self.assertEqual(check_exports(parts, {}, xml), {})
        self.assertEqual(check_split(parts, {}), {})
        damaged = abc.replace('{c}', '{/c}')
        with self.assertRaisesRegex(AssertionError, 'grace note slashes'):
            assert_abc_markings(parts, parse_abc(damaged))
        self.assertIn('musicxml', check_exports(parts, {}, xml.replace('slash="no"', 'slash="yes"')))

    def score(self, barline):
        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
        signs = [
            dict(kind='clef G', x=45, y=115, wide=13, size=20),
            dict(kind='head black', x=70, y=110, wide=6, size=20),
            dict(kind='head black', x=99, y=107.5, wide=4, size=12),
            dict(kind='flag up 1', x=103, y=95, wide=4, size=12),
            dict(kind='head black', x=130, y=110, wide=6, size=20),
        ]
        lines = [dict(x=103, top=95, bottom=107.5)]
        if barline:
            lines.append(dict(x=112, top=100, bottom=120))
        marks = [
            dict(mark='fermata', x=101, y=126, placement='below', fermata_inverted=True),
            dict(mark='fermata', x=73 if barline else 133, y=94, placement='above'),
        ]
        return vector._read([staff], signs, [], lines, [], [], '', other_marks=marks)

    def test_hold_before_barline(self):
        score = self.score(True)
        first, second = score['parts'][0]
        self.assertNotIn('graces', second)
        grace, = first['graces']
        self.assertEqual(grace['onset'], first['notes'][0]['length'])
        self.assertTrue(grace['fermata_inverted'])
        self.assertIn('!invertedfermata!{/c} |', to_abc(score['parts']))
        self.check_holds(score)

    def test_grace_and_main_note_at_one_onset(self):
        score = self.score(False)
        bar, = score['parts'][0]
        self.assertEqual(bar['graces'][0]['onset'], bar['notes'][1]['onset'])
        self.assertIn('!invertedfermata!{/c}!fermata!', to_abc(score['parts']))
        self.check_holds(score)

    def check_holds(self, score):
        self.assertEqual(len(score['markings']), 2)
        root = ElementTree.fromstring(score['musicxml'])
        self.assertEqual(len(root.findall('.//fermata')), 2)
        self.assertEqual(root.find('.//note[grace]/notations/fermata').get('type'), 'inverted')
        self.assertEqual(check_exports(score['parts'], score['names'], score['musicxml']), {})
        self.assertEqual(check_split(score['parts'], score['names']), {})
        damaged = to_abc(score['parts']).replace('!invertedfermata!', '')
        with self.assertRaisesRegex(AssertionError, 'grace note fermatas'):
            assert_abc_markings(score['parts'], parse_abc(damaged))


if __name__ == '__main__':
    unittest.main()
