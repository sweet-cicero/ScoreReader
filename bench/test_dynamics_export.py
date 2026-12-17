"""Check dynamic marks, voice routes, and musical time in both score formats."""
from __future__ import annotations

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.test_abc_roundtrip import _note, assert_roundtrip, musicxml_to_parts, parse_abc
from scorereader.abc_export import to_abc
from scorereader.dynamics import LEVELS, WORDS
from scorereader.music import explode_voices, musicxml


def _mark(mark, onset, voice=1, placement='below', **extra):
    return dict(mark=mark, onset=Fraction(onset), voice=voice, placement=placement, **extra)


class DynamicsExport(unittest.TestCase):
    def check_score(self, parts):
        before = deepcopy(parts)
        abc = to_abc(parts)
        xml = musicxml(parts)
        self.assertEqual(parts, before)
        assert_roundtrip(parts, parse_abc(abc))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'score.musicxml'
            path.write_text(xml, encoding='utf-8')
            restored, _, _ = musicxml_to_parts(path)
        for src, dst in zip(parts, restored, strict=True):
            for original, parsed in zip(src, dst, strict=True):
                self.assertEqual(original.get('dynamics', []), parsed.get('dynamics', []))
        return abc, ET.fromstring(xml)

    def test_all_levels_and_words(self):
        names = sorted(LEVELS | WORDS)
        bar = dict(key=0, clef='G', notes=[_note(i, 1, 1, 'C', 4) for i in range(len(names))],
                   dynamics=[_mark(name, i, placement='above') for i, name in enumerate(names)])
        abc, root = self.check_score([[bar]])
        self.assertIn('!mf!C', abc)
        self.assertIn('"^sffz"C', abc)
        self.assertIn('"^cresc."C', abc)
        self.assertEqual({n.tag for n in root.findall('.//dynamics/*')}, LEVELS)
        self.assertEqual({n.text for n in root.findall('.//words')}, WORDS)

    def test_time_across_bars_and_voices(self):
        first = dict(key=0, clef='G', system=0,
                     notes=[_note(0, 1, 1, 'G', 4), _note(0, 1, 1, 'B', 4, fermata=True)]
                     + [_note(Fraction(i, 3), Fraction(1, 3), 2, 'C', 4) for i in range(3)],
                     dynamics=[_mark('p', 0), _mark('crescendo', Fraction(1, 3), 2, number=2)])
        second = dict(key=0, clef='G', system=1, notes=[_note(0, 1, 1, 'F', 4)],
                      rests=[dict(onset=0, length=1, voice=2)],
                      dynamics=[_mark('crescendo-stop', 0, 2, number=2), _mark('ff', 0, 2)])
        abc, root = self.check_score([[first, second]])
        self.assertIn('!p!!fermata![GB]', abc)
        self.assertIn('!crescendo)!!ff!z', abc)
        self.assertEqual([e.text for e in root.findall('.//direction/offset')], ['0', '8', '0', '0'])
        self.assertEqual([e.get('type') for e in root.findall('.//wedge')], ['crescendo', 'stop'])

    def test_split_voices(self):
        first = dict(key=0, clef='G', notes=[_note(0, 2, 1, 'B', 4), _note(0, 2, 2, 'D', 4)],
                     dynamics=[_mark('p', 0, 2), _mark('diminuendo', 0, 2, number=1)])
        second = dict(key=0, clef='G', notes=[_note(0, 2, 1, 'A', 4)],
                      rests=[dict(onset=0, length=1, voice=2), dict(onset=1, length=1, voice=2)],
                      dynamics=[_mark('diminuendo-stop', 1, 2, number=1), _mark('pp', 1, 2)])
        parts, _ = explode_voices([[first, second]])
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(not bar.get('dynamics') for bar in parts[0]))
        abc, root = self.check_score(parts)
        self.assertIn('z !diminuendo)!!pp!z', abc)
        self.assertEqual(len(root.findall('.//direction')), 4)
        self.assertEqual(first['dynamics'][0]['voice'], 2)

    def test_bad_marks(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'B', 4)], dynamics=[_mark('p/><x', 0)])
        for export in (musicxml, to_abc):
            with self.assertRaises(ValueError):
                export([[bar]])
        bar['dynamics'] = [_mark('p', 0)]
        for bad in ('!crescendo(!', '!diminuendo)!', '!unknown!', '"_wrong"'):
            with self.assertRaises(AssertionError):
                parse_abc(to_abc([[bar]]).replace('!p!', bad))


if __name__ == '__main__':
    unittest.main()
