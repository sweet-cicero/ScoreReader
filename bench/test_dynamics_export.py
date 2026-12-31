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

from bench.test_abc_roundtrip import _note, assert_marking_roundtrip, assert_roundtrip, musicxml_to_parts, parse_abc
from scorereader.abc_export import to_abc
from scorereader.dynamics import LEVELS, WORDS
from scorereader.markings import ACCIDENTALS, ARTICULATIONS, DIRECTIONS, ORNAMENTS
from scorereader.music import build_staff, explode_voices, musicxml


def _mark(mark, onset, voice=1, placement='below', **extra):
    return dict(mark=mark, onset=Fraction(onset), voice=voice, placement=placement, **extra)


class DynamicsExport(unittest.TestCase):
    def test_marked_note_after_a_rest_and_meter_change(self):
        initial = dict(key=0, clef='G', time=(6, 8, None), notes=[_note(0, 3, 1, 'G', 4)])
        for rests in ([], [dict(voice=1, onset=0, length=4)]):
            with self.subTest(rests=rests):
                later = dict(key=0, clef='G', time=(3, 2, None), rests=rests,
                             notes=[_note(4, 2, 1, 'D', 4, 1, accidental='sharp', fermata=True)],
                             dynamics=[_mark('mf', 4)])
                abc, _ = self.check_score([[initial, later]])
                self.assertIn('[M:3/2] z2 z2 !mf!!fermata!^D2', abc)

    def test_tied_note_at_a_slur_end(self):
        notes = [_note(0, 2, 1, 'G', 4, slur_start=True),
                 _note(2, 2, 1, 'A', 4, slur_stop=True, tie_start=True)]
        bar = dict(key=0, clef='G', notes=notes, dynamics=[_mark('mf', 2)])
        following = dict(key=0, clef='G', notes=[_note(0, 4, 1, 'A', 4, tie_stop=True)])
        abc, root = self.check_score([[bar, following]])
        self.assertIn('(G2 !mf!A2-) | A4', abc)
        self.assertIsNotNone(root.find('.//slur[@type="stop"]'))
        self.assertIsNotNone(root.find('.//tie[@type="start"]'))

    def test_two_release_notes_in_reverse_draw_order(self):
        first = dict(_note(2, 0, 1, 'C', 4), after=True, fermata=True, x=110)
        last = dict(_note(2, 0, 1, 'B', 3, accidental='natural'), after=True, fermata=True, x=125)
        bar = dict(key=0, clef='G', notes=[_note(0, 2, 1, 'D', 4)], graces=[last, first])
        abc, root = self.check_score([[bar]])
        self.assertIn('!fermata!{/C}!fermata!{/=B,}', abc)
        self.assertEqual([n.findtext('pitch/step') for n in root.findall('.//note[grace]')], ['C', 'B'])

    def test_marked_rest_below_a_sustained_note(self):
        from bench.audit_markings import check_split
        from scorereader.music import explode_voices

        note = _note(0, 4, 1, 'G', 4)
        rest = dict(onset=1, length=1, voice=2, fermata=True, fermata_inverted=True)
        bar = dict(key=0, clef='G', notes=[note], rests=[rest])
        for count in (1, 4):
            parts = [[dict(bar, rests=[])] for _ in range(count - 1)] + [[bar]]
            split, _ = explode_voices(parts)
            held, = [r for r in split[-1][0]['rests'] if r.get('fermata')]
            self.assertEqual((held['voice'], held['onset'], held['length']), (1 if count == 1 else 2, 1, 1))
            self.assertTrue(held['fermata_inverted'])
            self.assertEqual(check_split(parts, {}), {})

    def test_split_audit_checks_the_source_note_and_rest(self):
        from unittest.mock import patch

        from bench.audit_markings import check_split

        note = dict(_note(0, 1, 1, 'G', 4), accidental='natural', articulations=['accent'], ornaments=['trill-mark'])
        rest = dict(onset=1, length=1, voice=1, fermata=True)
        parts = [[dict(key=0, clef='G', notes=[note], rests=[rest])]]
        self.assertEqual(check_split(parts, {}), {})
        for field in ('accidental', 'articulations', 'ornaments', 'fermata'):
            changed = deepcopy(parts)
            group = 'rests' if field == 'fermata' else 'notes'
            changed[0][0][group][0].pop(field)
            with patch('bench.audit_markings.explode_voices', return_value=(changed, {})):
                self.assertIn('split_notes', check_split(parts, {}))

    def test_split_audit_checks_source_directions(self):
        from unittest.mock import patch

        from bench.audit_markings import check_split

        bar = dict(key=0, clef='G', notes=[_note(0, 2, 1, 'G', 4), _note(0, 2, 2, 'C', 4)],
                   dynamics=[_mark('p', 0, voice=2)])
        parts = [[bar]]
        self.assertEqual(check_split(parts, {}), {})
        # Both exports can agree after a split loses a direction.
        without = [[dict(bar, dynamics=[])]]
        with patch('bench.audit_markings.explode_voices', return_value=(without, {})):
            self.assertIn('split', check_split(parts, {}))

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
        assert_marking_roundtrip(parts, restored)
        return abc, ET.fromstring(xml)

    def test_overlapping_hairpins_in_two_bars(self):
        notes = [_note(i, 1, 1, 'E', 4) for i in range(2)]
        first = dict(key=0, clef='G', notes=notes,
                     dynamics=[_mark('crescendo', 1, number=2), _mark('crescendo', 0, number=1)])
        last = dict(key=0, clef='G', notes=deepcopy(notes),
                    dynamics=[_mark('crescendo-stop', 0, number=2), _mark('crescendo-stop', 1, number=1)])
        parts = [[first, last]]
        abc, _ = self.check_score(parts)
        self.assertIn('[r:"wedge 2 2"]', abc)
        self.assertIn('[r:"wedge 1 2"]', abc)
        for code in ('', '[r:"wedge 1 3"]', '[r:"wedge 1 2 above"]', '[r:"wedge 3 2"]'):
            with self.subTest(code=code), self.assertRaises(AssertionError):
                parse_abc(abc.replace('[r:"wedge 1 2"]', code))

    def test_opposite_hairpins_on_the_same_chord(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 2, 1, 'E', 4), _note(0, 2, 1, 'C', 4)],
                   dynamics=[_mark('crescendo', 0, number=1),
                             _mark('diminuendo', 0, placement='above', number=2),
                             _mark('crescendo-stop', 2, number=1),
                             _mark('diminuendo-stop', 2, placement='above', number=2)])
        abc, _ = self.check_score([[bar]])
        self.assertIn('[r:"wedge 2 2 above"]', abc)
        self.assertIn('[r:"wedge 4 2 above"]', abc)

    def test_direction_sides_in_abc(self):
        bar = dict(key=0, clef='G', notes=[_note(i, 1, 1, 'D', 4) for i in range(4)],
                   dynamics=[_mark('f', 2), _mark('p', 0, placement='above'),
                             _mark('crescendo', 0, number=1), _mark('crescendo-stop', 2, number=1),
                             _mark('diminuendo', 3, placement='above', number=2),
                             _mark('diminuendo-stop', 4, placement='above', number=2)])
        abc, _ = self.check_score([[bar]])
        self.assertIn('[I:volume above]', abc)
        self.assertIn('[I:dynamic below]', abc)
        self.assertIn('[I:volume below]', abc)
        self.assertIn('[I:dynamic above]', abc)
        for field in ('volume', 'dynamic'):
            with self.subTest(field=field):
                bad = abc.replace(f'[I:{field} above]', f'[I:{field} below]')
                with self.assertRaises(AssertionError):
                    assert_roundtrip([[bar]], parse_abc(bad))

    def test_matching_levels_on_opposite_sides(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'D', 4)],
                   dynamics=[_mark('f', 0, placement='above'), _mark('f', 0)])
        abc, _ = self.check_score([[bar]])
        self.assertIn('[I:volume above]', abc)
        self.assertIn('!f!"_f"D', abc)
        self.assertEqual(abc.count('!f!'), 1)

    def test_remarks_do_not_add_notes_in_another_abc_reader(self):
        from bench.test_abc_roundtrip import verify_with_music21

        note = _note(0, 4, 1, 'G', 4, articulations=['breath-mark-upbow'])
        parts = [[dict(key=0, clef='G', notes=[note], dynamics=[_mark('p', 0, parentheses=True)])]]
        abc, _ = self.check_score(parts)
        parsed = parse_abc(abc)
        verify_with_music21(abc, parsed)
        self.assertIn('[r:"dyn()1"]', abc)
        self.assertIn('[r:"upbow1"]', abc)
        legacy = abc.replace('[r:"dyn()1"]', '[r:dyn()1]').replace('[r:"upbow1"]', '[r:upbow1]')
        self.assertEqual(parse_abc(legacy), parsed)
        with self.assertRaises(AssertionError):
            parse_abc(abc.replace('dyn()1"]', 'dyn()1]'))

    def test_parenthesized_levels(self):
        from scorereader.dynamics import attach
        from scorereader.vector_dynamics import text_marks

        staff = dict(x0=40, x1=400, lines=[100, 105, 110, 115, 120], system=0, number=0)
        words = [dict(x0=x, x1=x + 16, top=81, bottom=91, text=text, fontname='Italic')
                 for x, text in [(60, 'f'), (100, '(p)'), (140, '(sf)'), (180, '(cresc.)'), (220, '(mf)')]]
        marks, other = text_marks(words)
        self.assertFalse(other)
        bar = dict(key=0, clef='G', notes=[dict(_note(i, 1, 1, 'C', 4), x=w['x0'] + 8) for i, w in enumerate(words)])
        found = attach([staff], {0: [bar]}, marks)
        self.assertEqual([m['mark'] for m in found if m.get('parentheses')], ['p', 'sf', 'mf'])
        bar['dynamics'].reverse()
        abc, root = self.check_score([[bar]])
        self.assertIn('[r:"dyn()2"] [r:"dyn()3"]', abc)
        self.assertIn('!f!C !p!C "^(sf)"C "^(cresc.)"C !mf!C', abc)
        levels = root.findall('.//dynamics')
        self.assertEqual([(el.tag, el.text) for el in levels[1]],
                         [('other-dynamics', '('), ('p', None), ('other-dynamics', ')')])
        with self.assertRaises(AssertionError):
            parse_abc(abc.replace('dyn()3', 'dyn()4'))
        with self.assertRaises(AssertionError):
            assert_roundtrip([[bar]], parse_abc(abc.replace('[r:"dyn()2"]', '')))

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

    def test_printed_dynamic_change(self):
        from scorereader.vector_dynamics import text_marks

        words = [dict(text=t, x0=x, x1=x + 18, top=40, bottom=50)
                 for x, t in [(5, 'più'), (25, 'cres.'), (70, 'diminuendo')]]
        changes, lyrics = text_marks(words)
        self.assertEqual(lyrics, [])
        self.assertEqual([m['mark'] for m in changes], ['cresc.', 'dim.'])
        bar = dict(key=0, clef='G', notes=[_note(i, 1, 1, 'C', 4) for i in range(2)],
                   dynamics=[_mark(m['mark'], i, text=m['text']) for i, m in enumerate(changes)])
        abc, root = self.check_score([[bar]])
        self.assertIn('"_più cres."C', abc)
        self.assertEqual([n.text for n in root.findall('.//words')], ['più cres.', 'diminuendo'])

    def test_dynamic_punctuation(self):
        from scorereader.vector_dynamics import text_marks

        printed = ['(cresc)', '[dim.]', 'dim']
        words = [dict(text=t, x0=x, x1=x + 35, top=80, bottom=90)
                 for x, t in zip((10, 120, 230), printed)]
        changes, lyrics = text_marks(words)
        self.assertEqual(lyrics, [])
        self.assertEqual([m['text'] for m in changes], printed)
        bar = dict(key=0, clef='G', notes=[_note(i, 1, 1, 'C', 4) for i in range(3)],
                   dynamics=[_mark(m['mark'], i, text=m['text']) for i, m in enumerate(changes)])
        abc, root = self.check_score([[bar]])
        self.assertEqual([n.text for n in root.findall('.//words')], printed)
        for text in printed:
            self.assertIn(f'"_{text}"C', abc)

    def test_crescendo_to_the_end(self):
        from scorereader.dynamics import attach
        from scorereader.vector_dynamics import text_marks

        words = [dict(text=t, x0=10 + 23 * j, x1=30 + 23 * j, top=50, bottom=60)
                 for j, t in enumerate('poco a poco cresc. al fine'.split())]
        changes, lyrics = text_marks(words)
        self.assertEqual(lyrics, [])
        change, = changes
        self.assertEqual((change['text'], change['suffix']), ('poco a poco cresc.', 'al fine'))
        staff = dict(lines=[80, 90, 100, 110, 120], x0=0, x1=250)
        bar = dict(key=0, clef='G', notes=[_note(0, 4, 1, 'C', 4, x=53)])
        record, = attach([staff], {0: [bar]}, changes)
        self.assertEqual(record['suffix'], 'al fine')
        abc, root = self.check_score([[bar]])
        self.assertEqual(root.findtext('.//words'), 'poco a poco cresc. al fine')
        self.assertIn('"^poco a poco cresc. al fine"C', abc)
        words[-1]['top'] += 45
        self.assertEqual(text_marks(words)[1], words[-2:])

    def test_dynamic_modifier_after_the_mark(self):
        from scorereader.vector_dynamics import text_marks

        words = [dict(text=t, x0=x, x1=x + width, top=40, bottom=52)
                 for x, width, t in [(10, 26, 'cresc.'), (50, 22, 'poco'), (77, 5, 'a'), (87, 22, 'poco')]]
        words[0]['bottom'] = 51
        changes, lyrics = text_marks(words)
        change, = changes
        self.assertEqual(lyrics, [])
        self.assertEqual((change['x'], change['box']), (23, [10, 40, 109, 52]))
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'C', 4)],
                   dynamics=[_mark(change['mark'], 0, text=change['text'])])
        abc, root = self.check_score([[bar]])
        self.assertIn('"_cresc. poco a poco"C', abc)
        self.assertEqual(root.findtext('.//words'), 'cresc. poco a poco')
        words[-1]['top'] += 20
        self.assertEqual(text_marks(words)[1], words[1:])

    def test_split_dynamic_modifier(self):
        from scorereader.vector_dynamics import text_marks

        words = [dict(text=t, x0=x, x1=x + width, top=40, bottom=50)
                 for x, width, t in [(10, 22, 'poco'), (37, 5, 'a'), (47, 22, 'poco'), (74, 24, 'cresc.')]]
        changes, lyrics = text_marks(words)
        self.assertEqual(lyrics, [])
        change, = changes
        self.assertEqual(change['text'], 'poco a poco cresc.')
        self.assertEqual(change['box'], [10, 40, 98, 50])
        self.assertEqual(change['x'], 86)
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'C', 4)],
                   dynamics=[_mark(change['mark'], 0, text=change['text'])])
        abc, root = self.check_score([[bar]])
        self.assertIn('"_poco a poco cresc."C', abc)
        self.assertEqual(root.findtext('.//words'), 'poco a poco cresc.')

        # A word on another staff cannot extend the modifier.
        words[0].update(top=20, bottom=30)
        changes, lyrics = text_marks(words)
        self.assertEqual([m['text'] for m in changes], ['poco cresc.'])
        self.assertEqual(lyrics, words[:2])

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

    def test_level_modifier_uses_the_same_note_as_the_dynamic(self):
        from scorereader import dynamics, vector_dynamics

        staff = dict(lines=[100, 110, 120, 130, 140], x0=0, x1=300)
        word = dict(text='più', x0=76, x1=94, top=158, bottom=170)
        for x, y in [(150, 165), (100, 80), (80, 165)]:
            other = dict(mark='f', x=x, y=y)
            self.assertEqual(vector_dynamics.level_words([word], [other]), [word])
            self.assertNotIn('prefix', other)
        level = dict(mark='f', x=100, y=165)
        self.assertEqual(vector_dynamics.level_words([word], [level]), [])
        notes = [_note(0, 4, 1, 'G', 4, x=50)]
        notes.extend(_note(j, 1, 2, 'C', 4, x=50 + 50 * j) for j in range(4))
        bar = dict(key=0, clef='G', notes=notes)
        levels = dynamics.attach([staff], {0: [bar]}, [level])
        prefix, = vector_dynamics.level_directions(levels)
        self.assertEqual((prefix['x'], prefix['y'], prefix['text']), (85, 164, 'più'))
        self.assertEqual((prefix['voice'], prefix['onset'], prefix['placement']), (2, 1, 'below'))
        for parts in ([[bar]], explode_voices([[bar]], {})[0]):
            abc, root = self.check_score(parts)
            self.assertEqual(abc.count('"_più"'), 1)
            self.assertEqual(root.findtext('.//words'), 'più')
            self.assertEqual(len(root.findall('.//dynamics/f')), 1)

    def test_hairpin_modifier_follows_the_correct_voice(self):
        from scorereader.dynamics import attach

        staff = dict(lines=[100, 110, 120, 130, 140], x0=0, x1=300)
        notes = [_note(0, 4, 1, 'G', 4, x=50)]
        notes.extend(_note(j, 1, 2, 'C', 4, x=50 + 50 * j) for j in range(4))
        bar = dict(key=0, clef='G', notes=notes)
        wedge = dict(mark='crescendo', x=100, x2=150, y=166, modifier='poco')
        record, = attach([staff], {0: [bar]}, [wedge])
        self.assertEqual(record['modifier'], 'poco')
        word, = bar['markings']
        self.assertEqual((word['voice'], word['onset'], word['placement']), (2, 1, 'below'))
        for parts in ([[bar]], explode_voices([[bar]], {})[0]):
            abc, root = self.check_score(parts)
            self.assertEqual(abc.count('"_poco"'), 1)
            self.assertEqual(root.findtext('.//words'), 'poco')
            self.assertEqual(len(root.findall('.//wedge')), 2)

    def test_inline_wedge_positions(self):
        bar = dict(key=0, clef='G', notes=[_note(i, 1, 1, 'C', 4) for i in range(4)],
                   dynamics=[_mark('crescendo', 1, number=1), _mark('crescendo-stop', 3, number=1)])
        _, root = self.check_score([[bar]])
        measure = root.find('.//measure')
        self.assertEqual([e.tag for e in measure if e.tag in ('note', 'direction')],
                         ['note', 'direction', 'note', 'note', 'direction', 'note'])
        self.assertEqual([e.text for e in measure.findall('direction/offset')], ['0', '0'])

    def test_hairpins_on_a_sustained_chord(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 4, 1, 'C', 4, lyric='Peace', articulations=['tenuto']),
                                          _note(0, 4, 1, 'E', 4, ornaments=['turn'])],
                   dynamics=[_mark('crescendo', 0, number=1), _mark('crescendo-stop', 2, number=1),
                             _mark('diminuendo', 2, number=1), _mark('diminuendo-stop', 4, number=1)])
        abc, root = self.check_score([[bar]])
        self.assertIn('[CE]2- !crescendo)!!diminuendo(![CE]2 !diminuendo)!', abc)
        self.assertEqual(abc.count('!tenuto!'), 1)
        self.assertEqual(abc.count('!turn!'), 1)
        self.assertEqual(len(root.findall('.//note')), 2)

    def test_short_swell(self):
        for length in (Fraction(1, 8), Fraction(3, 8), Fraction(3, 16), Fraction(1, 12)):
            with self.subTest(length=length):
                bar = dict(key=0, clef='G', notes=[_note(0, length, 1, 'F', 4)],
                           dynamics=[_mark('crescendo', 0), _mark('crescendo-stop', length / 2),
                                     _mark('diminuendo', length / 2), _mark('diminuendo-stop', length)])
                _, root = self.check_score([[bar]])
                ticks = int(root.findtext('.//divisions'))
                self.assertEqual((length * ticks / 2).denominator, 1)

    def test_directions(self):
        marks = [_mark(mark, i, placement='above') for i, mark in enumerate(DIRECTIONS)]
        marks += [_mark('ritardando', len(marks), text='poco rit.')]
        bar = dict(key=0, clef='G', markings=marks, notes=[_note(i, 1, 1, 'D', 4) for i in range(len(marks))])
        abc, root = self.check_score([[bar]])
        self.assertIn('"_poco rit."D', abc)
        self.assertIn('!segno!D', abc)
        self.assertIn('!D.C.!D', abc)
        self.assertEqual(len(root.findall('.//direction')), len(marks))
        self.assertIsNotNone(root.find('.//direction-type/coda'))
        self.assertEqual(root.findall('.//words')[-1].text, 'poco rit.')
        bar['markings'] = [_mark('ritardando', 0, text='rit."|!ff!')]
        self.assertIn('"_ritardando"D', to_abc([[bar]]))
        self.assertNotIn('!ff!', musicxml([[bar]]))

    def test_placement_of_note_and_rest_marks(self):
        from scorereader.markings import attach

        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'F', 4, x=60)],
                   rests=[dict(onset=1, length=1, voice=1, x=150)])
        attach([dict(x0=0, x1=300, rows=[40, 50, 60, 70, 80])], {0: [bar]},
               [dict(mark='turn', x=60, y=20), dict(mark='staccato', x=60, y=100),
                dict(mark='breath-mark', x=170, y=24)])
        _, root = self.check_score([[bar]])
        self.assertEqual(root.find('.//turn').get('placement'), 'above')
        self.assertEqual(root.find('.//staccato').get('placement'), 'below')
        self.assertEqual(root.find('.//breath-mark').get('placement'), 'above')

    def test_articulations_and_ornaments(self):
        bar = dict(key=0, clef='G', notes=[_note(0, 1, 1, 'F', 4, articulations=sorted(ARTICULATIONS)),
                                          _note(0, 1, 1, 'D', 4, ornaments=sorted(ORNAMENTS))],
                   rests=[dict(onset=1, length=5, voice=1, articulations=['breath-mark'], fermata=True)])
        abc, root = self.check_score([[bar]])
        self.assertIn('!breath!!fermata!z4', abc)
        articulations = root.findall('.//articulations/*')
        self.assertEqual({n.tag for n in articulations},
                         (ARTICULATIONS - {'breath-mark-upbow', 'left-angle'}) | {'other-articulation'})
        self.assertEqual([n.text for n in articulations if n.tag == 'other-articulation'], ['<'])
        self.assertEqual([n.text for n in articulations if n.tag == 'breath-mark'].count('upbow'), 1)
        self.assertEqual([n.get('type') for n in articulations if n.tag == 'strong-accent'], ['up'])
        self.assertIn('[r:"upbow1"]', abc)
        self.assertIn('!marcato!', abc)
        self.assertEqual({n.tag for n in root.findall('.//ornaments/*')},
                         (ORNAMENTS - {'tremblement', 'single-wave'}) | {'other-ornament'})
        self.assertCountEqual([(n.text, n.get('smufl')) for n in root.findall('.//other-ornament')],
                              [('Tremblement', 'ornamentTremblementCouperin'), ('~', None)])
        self.assertEqual(len(root.findall('.//note/rest')), 1)

    def test_inverted_hold_on_a_chord_and_a_rest(self):
        from scorereader.markings import attach, scan_holds
        from scorereader.vector_marks import detect
        from types import SimpleNamespace

        staves = [dict(x0=0, x1=300, rows=[10, 20, 30, 40, 50])]
        notes = [_note(0, 1, 1, 'F', 4, x=60), _note(0, 1, 1, 'A', 4, x=60)]
        bar = dict(key=0, clef='G', notes=notes, rests=[dict(onset=1, length=1, voice=1, x=150)])
        signs = detect(SimpleNamespace(chars=[]), set(), [dict(kind='symbol fermata-below', x=56, y=65, wide=8)])
        mark, = attach(staves, {0: [bar]}, signs)
        self.assertTrue(mark['fermata_inverted'])
        hold = dict(top=62, bottom=72, dome=False, x=150)
        rest, = scan_holds(staves, {0: [bar]}, [hold], {0: [hold]})
        self.assertTrue(rest['fermata_inverted'])
        abc, root = self.check_score([[bar]])
        self.assertIn('!invertedfermata![FA] !invertedfermata!z', abc)
        self.assertEqual([el.get('type') for el in root.findall('.//fermata')], ['inverted', 'inverted'])

    def test_arrow_flat_and_plain_flat_in_one_chord(self):
        grace = _note(0, 0, 1, 'E', 4, -1, accidental='flat-up')
        notes = [_note(0, 1, 1, 'B', 4, -1, accidental='flat-up'),
                 _note(0, 1, 1, 'D', 5, -1, accidental='flat')]
        abc, root = self.check_score([[dict(key=0, clef='G', notes=notes, graces=[grace])]])
        self.assertIn('"^(E♭↑4)""^B♭↑4"[_B_d]', abc)
        self.assertEqual([n.text for n in root.findall('.//accidental')], ['flat-up', 'flat', 'flat-up'])

    def test_arrow_in_a_key_signature(self):
        plain = dict(key=-2, clef='G', notes=[_note(0, 1, 1, 'B', 4, -1)])
        marked = dict(plain, key_accidentals={'B': 'flat-up'})
        abc, root = self.check_score([[marked, marked, plain, marked]])
        self.assertEqual(abc.count('"^Key B♭↑"'), 2)
        self.assertEqual([el.text for el in root.findall('.//key-accidental')], ['flat-up', 'flat'] * 2)
        self.assertEqual(root.findtext('.//fifths'), '-2')
        self.assertIsNone(root.find('.//note/accidental'))

    def test_arrow_at_the_start_of_two_voices(self):
        notes = [_note(0, 1, voice, 'A', 4, -1) for voice in (1, 2)]
        marked = dict(key=0, clef='G', notes=notes, key_accidentals={'A': 'flat-up'})
        abc, _ = self.check_score([[marked, dict(marked, key_accidentals={})]])
        self.assertEqual(abc.count('"^Key A♭↑"'), 2)
        self.assertNotIn('\n[K:C] "^Key', abc)
        self.assertEqual(abc.count('[K:C]'), 2)

    def test_nontraditional_key(self):
        from bench.test_suite import _dummy_head, _dummy_staff

        staff = dict(_dummy_staff(), key_accidentals={'A': 'flat-up'})
        heads = [_dummy_head(200, -1), _dummy_head(260, 0), _dummy_head(320, -1, sign=0)]
        notes = build_staff(staff, heads, [], 'G', 0, 20.0, measure_keys=[0])[0]
        self.assertEqual([(n['step'], n['alter']) for n in notes], [('A', -1), ('B', 0), ('A', 0)])
        abc, root = self.check_score([[dict(key=0, key_accidentals=staff['key_accidentals'], clef='G', notes=notes)]])
        self.assertIn('"^Key A♭↑"_A B =A', abc)
        self.assertEqual(root.findtext('.//key-step'), 'A')
        self.assertEqual(root.findtext('.//key-accidental'), 'flat-up')

    def test_downward_arrow_sharp(self):
        note = _note(0, 1, 1, 'F', 4, 1, accidental='sharp-down')
        abc, root = self.check_score([[dict(key=1, clef='G', notes=[note])]])
        self.assertIn('"^F♯↓4"^F', abc)
        self.assertEqual(root.findtext('.//accidental'), 'sharp-down')

    def test_printed_accidentals(self):
        from bench.test_suite import _dummy_head, _dummy_staff

        heads = [_dummy_head(200 + i * 60, 0, sign=sign) for i, sign in enumerate((0, 0, 1, 1, None, -1, -2, 2))]
        heads[1]['parentheses'] = True
        notes = build_staff(_dummy_staff(), heads, [], 'G', 0, 20.0)[0]
        grace = _note(0, 0, 1, 'E', 4, accidental='natural', parentheses=True)
        bar = dict(key=0, clef='G', notes=notes, graces=[grace])
        abc, root = self.check_score([[bar]])
        self.assertIn('{/=E}=B =B ^B ^B B _B __B ^^B', abc)
        self.assertEqual([n.text for n in root.findall('.//accidental')],
                         [ACCIDENTALS[i] for i in (0, 0, 0, 1, 1, -1, -2, 2)])
        self.assertEqual([i for i, n in enumerate(root.findall('.//accidental')) if n.get('parentheses') == 'yes'],
                         [0, 2])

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
