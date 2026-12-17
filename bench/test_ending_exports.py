"""Verify the numbers and limits of printed endings in both exports."""
import io
import unittest
from fractions import Fraction

from bench.audit_markings import check_exports, check_split
from bench.test_abc_roundtrip import assert_abc_markings, assert_marking_roundtrip, musicxml_to_parts, parse_abc
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _bar(**flags):
    note = dict(onset=Fraction(0), length=Fraction(1), step='C', octave=4, alter=0, midi=60, voice=1)
    return dict(notes=[note], clef='G', key=0, **flags)


def _endings():
    return [[_bar(repeat_forward=True), _bar(ending_start='1,2'), _bar(ending_stop=True, ending_num='1,2',
                                                                     repeat_backward=True),
             _bar(ending_start='3', ending_stop=True), _bar()]]


class EndingTests(unittest.TestCase):
    def test_endings_span_measures_and_close_before_the_next_phrase(self):
        parts = _endings()
        abc = to_abc(parts)
        self.assertIn('[1,2 ', abc)
        self.assertIn('[3 ', abc)
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(check_split(parts, {}), {})

    def test_ending_starts_on_a_new_line_with_a_chord(self):
        parts = _endings()
        parts[0].insert(0, _bar())
        parts[0][4]['notes'].append(dict(parts[0][4]['notes'][0], step='E', midi=64))
        self.assertEqual(check_exports(parts, {}), {})
        self.assertEqual(check_split(parts, {}), {})

    def test_wrong_abc_number_fails_the_check(self):
        parts = _endings()
        abc = to_abc(parts).replace('[1,2 ', '[1 ')
        with self.assertRaises(AssertionError):
            assert_abc_markings(parts, parse_abc(abc))

    def test_wrong_xml_stop_fails_the_check(self):
        parts = _endings()
        xml = musicxml(parts).replace('number="1,2" type="stop"', 'number="2" type="stop"')
        with self.assertRaises(AssertionError):
            assert_marking_roundtrip(parts, musicxml_to_parts(io.StringIO(xml))[0])
