"""Verify the symbols and positions in both score formats."""
from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.test_abc_roundtrip import (
    _note, assert_abc_markings, assert_marking_roundtrip, assert_roundtrip, musicxml_to_parts, parse_abc,
)
from scorereader.abc_export import to_abc
from scorereader.markings import ACCIDENTALS, ARTICULATIONS, DIRECTIONS, ORNAMENTS
from scorereader.music import musicxml


class MarkingParserTest(unittest.TestCase):
    def check_score(self, bar):
        parts = [[bar]]
        abc = to_abc(parts)
        parsed = parse_abc(abc)
        assert_abc_markings(parts, parsed)
        assert_roundtrip(parts, parsed)
        xml = musicxml(parts)
        restored = musicxml_to_parts(StringIO(xml))[0]
        assert_marking_roundtrip(parts, restored)
        return abc, xml

    def test_cli_preserves_the_last_fermata_in_both_formats(self):
        from tempfile import TemporaryDirectory

        from bench.test_abc_e2e import assert_cli_roundtrip

        note = _note(0, 4, 1, 'G', 4, fermata=True)
        parts = [[dict(notes=[note], key=0, clef='G')]]
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'page.musicxml'
            path.write_text(musicxml(parts), encoding='utf-8')
            marked = parse_abc(to_abc(parts))
            assert_cli_roundtrip(path, None, marked)
            note.pop('fermata')
            plain = parse_abc(to_abc(parts))
            with self.assertRaises(AssertionError):
                assert_cli_roundtrip(path, None, plain)
            path.write_text(musicxml(parts), encoding='utf-8')
            with self.assertRaises(AssertionError):
                assert_cli_roundtrip(path, None, marked)

    def test_key_and_clef_change_between_hymns(self):
        parts = [[dict(key=1, clef='F', notes=[_note(0, 1, 1, 'D', 3)]),
                  dict(key=-2, clef='G', notes=[_note(0, 1, 1, 'G', 4)])]]
        abc, xml = to_abc(parts), musicxml(parts)
        assert_abc_markings(parts, parse_abc(abc))
        assert_marking_roundtrip(parts, musicxml_to_parts(StringIO(xml))[0])
        for field in ('key', 'clef'):
            parsed = parse_abc(abc)
            measures = parsed['voices']['P1']['bars']
            measures[1][field] = measures[0][field]
            with self.assertRaisesRegex(AssertionError, field):
                assert_abc_markings(parts, parsed)
            restored = musicxml_to_parts(StringIO(xml))[0]
            restored[0][1][field] = restored[0][0][field]
            with self.assertRaisesRegex(AssertionError, field):
                assert_marking_roundtrip(parts, restored)

    def test_missing_accidental_parentheses(self):
        note = _note(0, 1, 1, 'G', 4, accidental='natural', parentheses=True)
        parts = [[dict(notes=[note], key=0, clef='G')]]
        xml = musicxml(parts)
        assert_marking_roundtrip(parts, musicxml_to_parts(StringIO(xml))[0])
        damaged = xml.replace(' parentheses="yes"', '')
        with self.assertRaises(AssertionError):
            assert_marking_roundtrip(parts, musicxml_to_parts(StringIO(damaged))[0])

    def test_empty_part(self):
        from bench.audit_markings import check_exports

        self.assertEqual(check_exports([[]], {}), {})
        xml = musicxml([[]]).replace('</measure>', '<direction><direction-type><dynamics><p/></dynamics>'
                                     '</direction-type></direction></measure>', 1)
        self.assertIn('musicxml', check_exports([[]], {}, xml))
        with self.assertRaises(AssertionError):
            assert_abc_markings([[]], parse_abc(to_abc([[]]).replace('z4', '!p!z4')))

    def test_directions(self):
        marks = [dict(mark=kind, onset=i, voice=1, placement='below' if i % 2 else 'above')
                 for i, kind in enumerate(DIRECTIONS)]
        marks.append(dict(mark='ritardando', text='poco rit.', onset=0, voice=2, placement='below'))
        notes = [_note(i, 1, 1, 'G', 4) for i in range(len(DIRECTIONS))] + [_note(0, 1, 2, 'E', 4)]
        abc, xml = self.check_score(dict(key=0, clef='G', markings=marks, notes=notes))
        self.assertIn('"_poco rit."', abc)
        self.assertIn('<words>poco rit.</words>', xml)
        self.assertIn('!D.S.!', abc)
        self.assertIn('<coda/>', xml)

    def test_whole_and_eighth_cues_before_the_first_syllable(self):
        cues = [_note(0, 4, 1, 'D', 4, whole_cue=True, slash=False), _note(0, 0.5, 1, 'D', 4, slash=False)]
        bar = dict(key=0, clef='G', graces=cues, notes=[_note(0, 2, 1, 'G', 4, fermata=True)])
        abc, xml = self.check_score(bar)
        self.assertIn('{D8D}', abc)
        self.assertIn('<type size="cue">whole</type>', xml)
        self.assertNotIn('tremolo', xml)
        with self.assertRaises(AssertionError):
            assert_abc_markings([[bar]], parse_abc(abc.replace('{D8D}', '{DD}')))
        with self.assertRaises(AssertionError):
            damaged = xml.replace('whole</type>', 'eighth</type>')
            assert_marking_roundtrip([[bar]], musicxml_to_parts(StringIO(damaged))[0])

    def test_pitch_cue_before_the_first_syllable(self):
        cue = _note(0, 2, 1, 'G', 4, pitch_cue=True)
        bar = dict(key=-3, clef='G', graces=[cue], notes=[
            _note(0, 1, 1, 'G', 4), _note(1, 1, 1, 'B', 4, accidental='natural')])
        abc, xml = self.check_score(bar)
        self.assertIn('{/G4}', abc)
        self.assertIn('<type size="cue">half</type>', xml)
        self.assertIn('<tremolo type="single">2</tremolo>', xml)
        self.assertIn('<grace slash="no"/>', xml)
        with self.assertRaises(AssertionError):
            assert_abc_markings([[bar]], parse_abc(abc.replace('{/G4}', '{/G}')))
        with self.assertRaises(AssertionError):
            damaged = xml.replace('2</tremolo>', '1</tremolo>')
            assert_marking_roundtrip([[bar]], musicxml_to_parts(StringIO(damaged))[0])

    def test_strong_accent_preserves_the_direction(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'G', 4, articulations=['strong-accent'])])
        abc, xml = self.check_score(bar)
        self.assertIn('!marcato!', abc)
        self.assertIn('<strong-accent type="up"/>', xml)
        self.assertNotIn('<accent/>', xml)

    def test_breath_shape_above_the_second_note(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'C', 4),
                   _note(1, 1, 1, 'D', 4, articulations=['breath-mark-upbow'])])
        abc, xml = self.check_score(bar)
        self.assertIn('!breath!', abc)
        self.assertIn('<breath-mark>upbow</breath-mark>', xml)
        self.assertNotIn('<breath-mark/>', xml)

    def test_sides_of_abc_decorations(self):
        notes = [_note(0, 1, 1, 'D', 4, articulations=['accent', 'breath-mark'],
                       mark_placement={'breath-mark': 'above', 'accent': 'below'}),
                 _note(1, 1, 1, 'F', 4, ornaments=['turn'], mark_placement={'turn': 'below'}),
                 _note(2, 1, 1, 'G', 4, articulations=['staccato'], mark_placement={'staccato': 'above'})]
        bar = dict(key=0, clef='G', notes=notes,
                   markings=[dict(mark='fine', placement='below', voice=1, onset=3)])
        abc, _ = self.check_score(bar)
        self.assertIn('[I:ornament above]', abc)
        self.assertIn('[r:"side 1 accent below"]', abc)
        self.assertIn('!fine!', abc)
        for bad in (abc.replace('[r:"side 1 accent below"]', ''),
                    abc.replace('[I:ornament below]', '[I:ornament above]')):
            with self.assertRaises(AssertionError):
                assert_abc_markings([[bar]], parse_abc(bad))
        with self.assertRaises(AssertionError):
            parse_abc(abc.replace('side 1 accent', 'side 2 accent'))

    def test_positioned_symbols_below_notes_and_rests(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'D', 4, articulations=['caesura'],
                   ornaments=['tremblement'], mark_placement={'caesura': 'above', 'tremblement': 'below'})],
                   rests=[dict(onset=1, length=1, voice=1, articulations=['caesura'],
                               mark_placement={'caesura': 'below'})])
        abc, _ = self.check_score(bar)
        self.assertIn('"^//"', abc)
        self.assertIn('"_Tremblement"', abc)
        self.assertIn('"_//"z', abc)
        for text in ('//', 'Tremblement'):
            with self.subTest(text=text), self.assertRaises(AssertionError):
                assert_abc_markings([[bar]], parse_abc(abc.replace(f'"_{text}"', f'"^{text}"')))

    def test_asterisks_and_continuation_arrows(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'D', 4)], markings=[
            dict(mark='performance-note', text='❉❉', voice=1, onset=0, placement='above'),
            dict(mark='proceed', text='➔➔➔', voice=1, onset=1, placement='below')])
        abc, xml = self.check_score(bar)
        self.assertIn('"^❉❉"', abc)
        self.assertIn('"_➔➔➔"', abc)
        self.assertIn('>❉❉</words>', xml)
        self.assertIn('>➔➔➔</words>', xml)

    def test_single_wave(self):
        note = _note(0, 1, 1, 'D', 4, ornaments=['single-wave'], mark_placement={'single-wave': 'above'})
        abc, xml = self.check_score(dict(key=0, clef='G', notes=[note]))
        self.assertIn('"^~"', abc)
        self.assertIn('<other-ornament placement="above">~</other-ornament>', xml)
        with self.assertRaises(AssertionError):
            assert_abc_markings([[dict(notes=[note])]], parse_abc(abc.replace('"^~"', '')))

    def test_left_angle_on_a_single_note(self):
        note = _note(0, 1, 1, 'E', 4, articulations=['left-angle'], mark_placement={'left-angle': 'below'})
        abc, xml = self.check_score(dict(key=0, clef='G', notes=[note]))
        self.assertIn('"_<"', abc)
        self.assertIn('<other-articulation placement="below">&lt;</other-articulation>', xml)
        self.assertNotIn('<wedge', xml)
        with self.assertRaises(AssertionError):
            assert_abc_markings([[dict(notes=[note])]], parse_abc(abc.replace('"_<"', '"^<"')))

    def test_chord_rest_and_grace(self):
        marks = dict(articulations=['accent', 'tenuto', 'staccato'], ornaments=sorted(ORNAMENTS))
        bar = dict(key=1, clef='G', notes=[
            _note(0, 1, 1, 'C', 4, accidental='natural', fermata=True, **marks),
            _note(0, 1, 1, 'F', 4, alter=1, accidental='sharp', articulations=['accent']),
        ], graces=[_note(0, 1, 1, 'B', 4, accidental='natural')],
            rests=[dict(onset=1, length=1, voice=1, articulations=['breath-mark', 'caesura'], fermata=True)])
        abc, xml = self.check_score(bar)
        self.assertEqual(abc.count('!accent!'), 1)
        self.assertIn('[=C^F]', abc)
        self.assertIn('{/=B}', abc)
        self.assertEqual(xml.count('<fermata/>'), 2)
        self.assertIn('<other-ornament smufl="ornamentTremblementCouperin">Tremblement</other-ornament>', xml)
        self.assertIn('"^Tremblement"', abc)
        self.assertIn('<other-ornament>~</other-ornament>', xml)
        self.assertIn('"^~"', abc)
        for name in (ARTICULATIONS | ORNAMENTS) - {'tremblement', 'single-wave', 'strong-accent',
                                                       'breath-mark-upbow', 'left-angle'}:
            self.assertIn(f'<{name}/>', xml)

    def test_explicit_accidentals(self):
        notes = [_note(i, 1, 1, 'A', 4, alter=alt, accidental=name)
                 for i, (alt, name) in enumerate(ACCIDENTALS.items())]
        self.check_score(dict(key=0, clef='G', notes=notes))

    def test_wrong_position_and_missing_marks(self):
        notes = [_note(Fraction(i, 3), Fraction(1, 3), 1, 'B', 4, accidental='natural') for i in range(3)]
        notes[1].update(articulations=['tenuto'], ornaments=['turn'])
        parts = [[dict(key=0, clef='G', notes=notes,
                       dynamics=[dict(mark='mf', onset=Fraction(1, 3))],
                       markings=[dict(mark='dolce', onset=Fraction(1, 3))])]]
        abc, xml = self.check_score(parts[0][0])
        for old, new in [('!tenuto!', ''), ('!turn!', ''), ('=B', 'B'), ('!mf!', ''), ('"^dolce"', '"_dolce"')]:
            with self.subTest(abc=old), self.assertRaises(AssertionError):
                assert_abc_markings(parts, parse_abc(abc.replace(old, new, 1)))
        for old, new in [('<tenuto/>', ''), ('<turn/>', ''), ('<accidental>natural</accidental>', ''),
                         ('</offset>', '1</offset>'), ('<words>dolce</words>', '<words>legato</words>')]:
            with self.subTest(xml=old), self.assertRaises(AssertionError):
                assert_marking_roundtrip(parts, musicxml_to_parts(StringIO(xml.replace(old, new, 1)))[0])

    def test_extra_accidentals_and_moved_text(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'C', 4), _note(1, 1, 1, 'C', 4, alter=1)],
                   dynamics=[dict(mark='dim.', onset=0, placement='above')])
        abc, _ = self.check_score(bar)
        for old, new in [('"C', '"=C'), ('"C', '"^C'), ('^dim.', '_dim.')]:
            with self.subTest(change=new), self.assertRaises(AssertionError):
                assert_abc_markings([[bar]], parse_abc(abc.replace(old, new, 1)))

    def test_dynamic_with_jump_after_last_note(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'B', 4)],
                   markings=[dict(mark='da-capo', onset=1)], dynamics=[dict(mark='f', onset=1)])
        abc, xml = self.check_score(bar)
        self.assertIn('B !D.C.!!f! |]', abc)
        self.assertLess(xml.index('</note>'), xml.index('<words>D.C.</words>'))
        self.assertLess(xml.index('</words>'), xml.index('<dynamics><f/>'))
        with self.assertRaises(AssertionError):
            assert_abc_markings([[bar]], parse_abc(abc.replace('B !D.C.!!f!', '!f!B !D.C.!')))

    def test_invalid_decorations(self):
        abc = to_abc([[dict(key=0, clef='G', notes=[_note(0, 1, 1, 'B', 4)])]])
        for symbol in ('!unknown!', '!accent!', '!trill!', '"^unknowntempo"', '"^Allegro"', '.', '!coda!', '"_dim."'):
            with self.subTest(symbol=symbol), self.assertRaises(AssertionError):
                parse_abc(abc.replace('B |]', f'B {symbol} |]'))


if __name__ == '__main__':
    unittest.main()
