"""Check printed pitch, accidental, position and event failures in both exports."""
from fractions import Fraction
from functools import partial
import unittest

import numpy as np

from bench.audit_markings import _source_position
from bench.check_accidental_exports import _routes, _xml_signs, compare
from bench.test_abc_roundtrip import parse_abc


def _abc(notes):
    text = f'X:1\nT:Test\nM:none\nL:1/4\n%%score P1\nV:P1 clef=treble\nK:C\n[V:P1]\n{notes} |\n'
    return parse_abc(text, strict_meter=False, strict_note_durs=False)


def _note(step, octave, alter, mark, *, voice=1, chord=False):
    return (f'<note>{"<chord/>" if chord else ""}<pitch><step>{step}</step><alter>{alter}</alter>'
            f'<octave>{octave}</octave></pitch><duration>1</duration><voice>{voice}</voice>'
            f'<accidental>{mark}</accidental></note>')


def _xml(body):
    return f'<score-partwise><part id="P1"><measure>{body}</measure></part></score-partwise>'


class ExportPitchTest(unittest.TestCase):
    def setUp(self):
        # The reader supplies the event position. Its pitch must have no effect on the result.
        self.head = dict(x=100, place=-3, onset=0, voice=1, step='E', octave=9, alter=-1, accidental='flat')
        self.label = dict(mark='sharp', target_x=100, target_y=109, size=24, step='F', octave=4, alter=1)
        self.bar = dict(system=0, notes=[self.head])
        self.page = dict(vec_staves=[dict(system=0, number=0, lines=[88, 94, 100, 106, 112])],
                         parts=[[self.bar]], musicxml=_xml(_note('F', 4, 1, 'sharp')))

    def test_courtesy_sign_needs_parentheses_in_both_exports(self):
        plain = self.page['musicxml']
        enclosed = plain.replace('<accidental>', '<accidental parentheses="yes">')
        for xml, abc, passed in [(plain, '^F', (0, 0)), (enclosed, '^F', (1, 0)),
                                 (plain, '[r:()1]^F', (0, 1)), (enclosed, '[r:()1]^F', (1, 1))]:
            self.page['musicxml'] = xml
            parsed = _abc(abc)
            counts, _ = compare([dict(self.label, parentheses=True)], self.page, parsed)
            self.assertEqual((counts['xml'], counts['abc']), passed)
            counts, _ = compare([dict(self.label, parentheses=False)], self.page, parsed)
            self.assertEqual((counts['xml'], counts['abc']), tuple(1 - value for value in passed))
            self.assertEqual(compare([self.label], self.page, parsed)[0]['both'], 1)

    def test_pitch_and_explicit_natural(self):
        self.bar['notes'].append(dict(self.head, x=130, onset=1))
        self.page['musicxml'] = _xml(_note('F', 4, 1, 'sharp') + _note('F', 4, 0, 'natural'))
        labels = [self.label, dict(self.label, target_x=130, mark='natural', alter=0)]
        counts, errors = compare(labels, self.page, _abc('^F =F'))
        self.assertFalse(errors)
        self.assertEqual(counts, dict(labels=2, xml=2, abc=2, both=2))
        counts, errors = compare(labels, self.page, _abc('^F F'))
        self.assertEqual(counts['both'], 1)
        self.assertEqual(errors[0]['observed'], dict(abc=[]))

    def test_printed_pitch_checks_the_supplied_event_fields(self):
        # A local staff and bar can have different numbers in the joined score.
        self.page.update(part_notes=[self.head], notes=[dict(staff=4, bar=2)])
        label = dict(self.label, staff=4, bar=2, voice=1, onset=0)
        counts, errors = compare([label], self.page, _abc('^F'))
        self.assertEqual((counts['both'], errors), (1, []))
        for field in ('staff', 'bar', 'voice', 'onset'):
            with self.subTest(field=field):
                wrong = dict(label, **{field: label[field] + 1})
                counts, errors = compare([wrong], self.page, _abc('^F'))
                self.assertEqual(counts['both'], 0)
                self.assertEqual(errors[0]['label'], wrong)

    def test_arrow_needs_a_matching_annotation_and_base_pitch(self):
        label = dict(self.label, mark='sharp-down')
        self.page['musicxml'] = _xml(_note('F', 4, 1, 'sharp-down'))
        counts, errors = compare([label], self.page, _abc('"^F♯↓4"^F'))
        self.assertEqual((counts['both'], errors), (1, []))
        counts, errors = compare([label], self.page, _abc('^F'))
        self.assertEqual((counts['xml'], counts['abc']), (1, 0))
        self.page['musicxml'] = _xml(_note('F', 4, 1, 'sharp'))
        counts, errors = compare([label], self.page, _abc('"^F♯↓4"^F'))
        self.assertEqual((counts['xml'], counts['abc']), (0, 1))

    def test_same_mark_wrong_pitch(self):
        self.page['musicxml'] = _xml(_note('F', 4, 0, 'sharp'))
        counts, errors = compare([self.label], self.page, _abc('^f'))
        self.assertFalse(counts['both'])
        self.assertEqual(set(errors[0]['observed']), {'xml', 'abc'})

    def test_wrong_event_and_neighboring_head(self):
        self.head['onset'] = 1
        counts, errors = compare([self.label], self.page, _abc('^F'))
        self.assertFalse(counts['both'])
        self.assertEqual(errors[0]['observed'], dict(xml=[], abc=[]))
        self.head.update(onset=0, place=-2)
        counts, _ = compare([self.label], self.page, _abc('^F'))
        self.assertEqual(counts['unrouted'], 1)

    def test_one_sign_cannot_pass_twice(self):
        self.bar['notes'].append(dict(self.head))
        counts, errors = compare([self.label, self.label], self.page, _abc('^F'))
        self.assertEqual(counts['both'], 1)
        self.assertEqual(errors[0]['observed'], dict(xml=[], abc=[]))

    def test_single_staff_with_separate_ison_part(self):
        self.page['parts'].insert(0, [])
        self.assertEqual(list(_routes(self.page)), [(100, 109, (1, 0, 1, 0), None, None)])

    def test_ison_pitch_uses_the_printed_letter_position(self):
        self.head.update(ison_x=98, ison_y=66)
        label = dict(self.label, ison=True, target_x=98, target_y=65, size=10)
        counts, errors = compare([label], self.page, _abc('^F'))
        self.assertEqual((counts['both'], errors), (1, []))
        for wrong in [self.label, dict(label, ison=False), dict(label, target_y=62)]:
            self.assertEqual(compare([wrong], self.page, _abc('^F'))[0]['unrouted'], 1)
        counts, errors = compare([label], self.page, _abc('^G'))
        self.assertEqual((counts['xml'], counts['abc']), (1, 0))

    def test_separate_editorial_and_local_signs_at_one_pitch(self):
        item = dict(mark='natural', placement='below', parentheses=True)
        label = dict(self.label, **item, editorial=True)
        self.head['accidental_marks'] = [item]
        symbol = '<accidental-mark placement="below" parentheses="yes">natural</accidental-mark>'
        xml = self.page['musicxml'].replace('</note>', f'<notations>{symbol}</notations></note>')
        self.page['musicxml'] = xml
        for labels in ([label, self.label], [self.label, label]):
            counts, errors = compare(labels, self.page, _abc('"_(♮)"^F'))
            self.assertEqual((counts['both'], errors), (2, []))
        for abc in ['"^(♮)"^F', '"_♮"^F', '"_(♮)"F', '^F']:
            counts, errors = compare([label], self.page, _abc(abc))
            self.assertEqual((counts['xml'], counts['abc']), (1, 0))
        self.page['musicxml'] = xml.replace('parentheses="yes"', 'parentheses="no"')
        counts, errors = compare([label], self.page, _abc('"_(♮)"^F'))
        self.assertEqual((counts['xml'], counts['abc']), (0, 1))
        self.head.pop('accidental_marks')
        self.assertEqual(compare([label], self.page, _abc('"_(♮)"^F'))[0]['unrouted'], 1)

    def test_two_signs_on_one_head(self):
        self.bar['notes'].append(dict(self.head, voice=2))
        self.page.update(part_notes=self.bar['notes'], notes=[dict(accidental_x=x, accidental_y=109)
                                                            for x in (91.2, 90.7)])
        self.page['musicxml'] = _xml(_note('F', 4, 0, 'natural') + '<backup><duration>1</duration></backup>'
                                     + _note('F', 4, 1, 'sharp', voice=2))
        abc = parse_abc('X:1\nT:Test\nM:none\nL:1/4\n%%score (P1V1 P1V2)\nV:P1V1 clef=treble\n'
                        'V:P1V2 clef=treble\nK:C\n[V:P1V1]\n=F |\n[V:P1V2]\n^F |\n',
                        strict_meter=False, strict_note_durs=False)
        labels = [dict(self.label, x=90.7, y=109), dict(self.label, x=91.2, y=109, mark='natural', alter=0)]
        counts, errors = compare(labels, self.page, abc)
        self.assertEqual((counts['both'], errors), (2, []))
        self.page['notes'].reverse()
        counts, errors = compare(labels, self.page, abc)
        self.assertEqual((counts['xml'], counts['abc'], len(errors)), (0, 0, 2))

    def test_shared_unison_sign_requires_both_exported_notes(self):
        self.head.update(unison_cue_x=88)
        cue = dict(self.head, x=88)
        self.page.update(part_notes=[self.head], notes=[dict(staff=0, bar=0)], names={1: 'Ison'},
                         layers=dict(staves=[dict(rows=[88, 94, 100, 106, 112])]))
        self.page['parts'].append([dict(notes=[cue])])
        self.page['musicxml'] = self.page['musicxml'].replace(
            '</score-partwise>', '<part id="P2"><measure>' + _note('F', 4, 1, 'sharp') +
            '</measure></part></score-partwise>')
        abc = _abc('^F')
        abc['voices']['P2'] = _abc('^F')['voices']['P1']
        label = dict(self.label, target_x=88, staff=0, bar=0, voice=1, onset=0)

        def check(*labels):
            return compare(labels, self.page, abc, source_position=lambda p: p)[0]

        self.assertEqual(check(label)['both'], 1)
        self.assertEqual(check(self.label)['both'], 1)
        self.assertEqual(check(label, self.label)['unrouted'], 1)
        self.assertEqual(check(dict(label, target_x=94))['unrouted'], 1)
        abc['voices']['P2'] = _abc('F')['voices']['P1']
        self.assertEqual((check(label)['xml'], check(label)['abc']), (1, 0))
        self.page['musicxml'] = _xml(_note('F', 4, 1, 'sharp'))
        self.assertEqual(check(label)['xml'], 0)
        cue['onset'] = 1
        self.assertEqual(check(label)['unrouted'], 1)

    def test_scan_uses_the_original_staff_and_pdf_scale(self):
        from scorereader.page import MARGIN_X

        self.page.pop('vec_staves')
        self.bar.pop('system')
        lines = [88, 94, 100, 106, 112]
        self.page.update(part_notes=[self.head], notes=[dict(staff=1)],
                         layers=dict(staves=[dict(rows=[28, 34, 40, 46, 52]), dict(rows=lines)]))
        # The image has a horizontal offset of 12 pixels and a vertical offset of 5 pixels.
        staff = dict(left=0, right=300, lines=[[(100, y + 5)] for y in lines])
        ready = dict(staves=[{}, staff], grey=np.zeros((360, 300), dtype=np.uint8),
                     places=[dict(top=75, bottom=130, left=MARGIN_X + 12, lines=[lines], staves=[1])])
        position = partial(_source_position, ready=ready, size=(150, 180))
        label = dict(self.label, size=12, target_x=56, target_y=57)
        counts, errors = compare([label], self.page, _abc('^F'), source_position=position)
        self.assertEqual((counts['both'], errors), (1, []))
        counts, _ = compare([label], self.page, _abc('^f'), source_position=position)
        self.assertEqual((counts['xml'], counts['abc']), (1, 0))
        self.page['notes'][0]['staff'] = 0
        counts, _ = compare([label], self.page, _abc('^F'), source_position=position)
        self.assertEqual(counts['unrouted'], 1)

    def test_grace_sign_cannot_match_an_ordinary_note_at_the_same_beat(self):
        counts, errors = compare([dict(self.label, grace=True)], self.page, _abc('^F'))
        self.assertEqual(counts['unrouted'], 1)
        self.assertTrue(errors[0]['label']['grace'])

    def test_scan_grace_has_its_own_staff(self):
        self.page.pop('vec_staves')
        self.page.update(part_notes=[], notes=[], layers=dict(staves=[dict(rows=[88, 94, 100, 106, 112])]))
        self.bar.update(notes=[], graces=[dict(self.head, staff=0)])
        self.assertEqual(list(_routes(self.page, lambda point: point)), [(100, 109, (0, 0, 1, 0, 1), None, None)])

    def test_order_of_grace_notes_at_the_same_onset(self):
        self.bar['notes'] = [dict(self.head, x=110, accidental=None)]
        self.bar['graces'] = [self.head, dict(self.head, x=93, accidental=None)]
        grace = '<note><grace/><pitch><step>G</step><octave>4</octave></pitch></note>'
        sharp = _note('F', 4, 1, 'sharp').replace('<duration>1</duration>', '').replace('<note>', '<note><grace/>')
        self.page['musicxml'] = _xml(grace + sharp + _note('G', 4, 0, 'natural'))
        counts, errors = compare([self.label], self.page, _abc('{G^F}G'))
        self.assertEqual((counts['graces'], counts['both'], errors), (1, 1, []))
        for abc in ('{^FG}G', '{GG}^F'):
            counts, errors = compare([self.label], self.page, _abc(abc))
            self.assertEqual(counts['xml'], 1)
            self.assertEqual(errors[0]['observed'], dict(abc=[]))

    def test_final_grace_after_the_main_note(self):
        self.bar['notes'] = [dict(self.head, x=90, accidental=None)]
        self.bar['graces'] = [dict(self.head, onset=1)]
        sharp = _note('F', 4, 1, 'sharp').replace('<duration>1</duration>', '').replace('<note>', '<note><grace/>')
        self.page['musicxml'] = _xml(_note('G', 4, 0, 'natural') + sharp)
        counts, errors = compare([self.label], self.page, _abc('G{^F}'))
        self.assertEqual((counts['both'], errors), (1, []))

    def test_xml_chord_and_backup(self):
        xml = _xml('<attributes><divisions>2</divisions></attributes>' + _note('C', 4, 0, 'natural')
                   + _note('E', 4, -1, 'flat', chord=True) + _note('F', 4, 1, 'sharp')
                   + '<backup><duration>2</duration></backup>' + _note('B', 3, -1, 'flat', voice=2))
        signs = _xml_signs(xml)
        self.assertEqual(signs[0, 0, 1, 0]['flat', 'E', 4, -1], 1)
        self.assertEqual(signs[0, 0, 1, Fraction(1, 2)]['sharp', 'F', 4, 1], 1)
        self.assertEqual(signs[0, 0, 2, 0]['flat', 'B', 3, -1], 1)


if __name__ == '__main__':
    unittest.main()
