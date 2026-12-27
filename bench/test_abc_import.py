"""Check the evidence for markings that an ABC importer cannot read."""

import unittest
from copy import deepcopy
from fractions import Fraction

from bench import test_abc_roundtrip as abc


class ImportTest(unittest.TestCase):
    def setUp(self):
        self.voice = dict(bars=[dict(
            duration=4, events=[], tempos=[],
            annotations=[(0, 'Dolce', 'above')],
            dynamics=[dict(mark='crescendo', onset=Fraction(1, 3), placement='below'),
                      dict(mark='crescendo-stop', onset=4, placement='below')],
        )])
        self.warnings = [
            '[Warning] ABC import: Annotations are not fully support yet',
            '[Warning] ABC import: Decoration crescendo( not supported',
            '[Warning] ABC import: Decoration crescendo) not supported',
        ]
        self.result = dict(durations=[4], marks=[
            [0, 0, 'Dolce', 'above'],
            [0, 1 / 3, 'crescendo(', 'below'],
            [0, 4, 'crescendo)', 'below'],
        ])

    def test_match_the_reported_import_limits_to_the_unsupported_marks(self):
        abc.check_unsupported_marks(self.voice, self.warnings, self.result)

    def test_tempo_matches_the_beat_unit_and_speed(self):
        self.voice['bars'][0]['tempos'].append((2, Fraction(1, 2), 48))
        self.warnings.append('[Warning] ABC import: Tempo definitions are not fully supported yet')
        self.result['tempos'] = [[0, 2, 0.5, 48]]
        abc.check_unsupported_marks(self.voice, self.warnings, self.result)
        for wrong in ([0, 2, 0.25, 48], [0, 2, 0.5, 58], [0, 1, 0.5, 48]):
            self.result['tempos'] = [wrong]
            with self.assertRaises(AssertionError):
                abc.check_unsupported_marks(self.voice, self.warnings, self.result)

    def test_tempo_range_keeps_the_printed_limits_and_position(self):
        text = '♩ = 72–80'
        self.voice['bars'][0]['tempos'].append((2, None, text))
        self.warnings.append('[Warning] ABC import: Tempo definitions are not fully supported yet')
        self.result['tempos'] = [[0, 2, None, text]]
        abc.check_unsupported_marks(self.voice, self.warnings, self.result)
        for bad in ([0, 1, None, text], [0, 2, None, '♩ = 72'], [0, 2, 0.25, 72]):
            self.result['tempos'] = [bad]
            with self.assertRaises(AssertionError):
                abc.check_unsupported_marks(self.voice, self.warnings, self.result)

    def test_fine_at_the_end_of_the_measure(self):
        self.voice['bars'][0]['markings'] = [dict(mark='fine', onset=4, placement='below')]
        self.warnings.append('[Warning] ABC import: Decoration fine not supported')
        self.result['marks'].append([0, 4, 'fine', 'below'])
        abc.check_unsupported_marks(self.voice, self.warnings, self.result)
        for bad in ([0, 3, 'fine', 'below'], [0, 4, 'fine', 'above'], [1, 0, 'fine', 'below']):
            self.result['marks'][-1] = bad
            with self.assertRaises(AssertionError):
                abc.check_unsupported_marks(self.voice, self.warnings, self.result)

    def test_quoted_tempo_and_fine_have_separate_fields(self):
        score = 'X:1\nT:Test\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n'
        score += '[Q:"♩ = 72-80"]C4 [I:ornament below]!fine!|]\n'
        bar, = abc.parse_abc(score)['voices']['P1']['bars']
        self.assertEqual(bar['tempos'], [(0, None, '♩ = 72-80')])
        self.assertIn(dict(mark='fine', onset=4, placement='below'), bar['markings'])

    def test_breath_mark_requires_the_correct_time_and_side(self):
        self.voice['bars'][0]['events'].append(dict(
            onset=2, articulations=['breath-mark'], mark_placement={'breath-mark': 'above'}))
        self.warnings.append('[Warning] ABC import: Decoration breath not supported')
        self.result['marks'].append([0, 2, 'breath', 'above'])
        abc.check_unsupported_marks(self.voice, self.warnings, self.result)
        for bad in ([0, 2, 'breath', 'below'], [0, 3, 'breath', 'above']):
            self.result['marks'][-1] = bad
            with self.assertRaises(AssertionError):
                abc.check_unsupported_marks(self.voice, self.warnings, self.result)

    def test_unexpected_or_missing_warning(self):
        for messages in (self.warnings[:-1], self.warnings + self.warnings[:1],
                         self.warnings + ['[Warning] Dropped a note']):
            with self.subTest(messages=messages), self.assertRaises(AssertionError):
                abc.check_unsupported_marks(self.voice, messages, self.result)

    def test_reject_an_incomplete_or_changed_second_reading(self):
        for index, value in [(0, [0, 0, 'Dolce', 'below']), (0, [0, 0, 'Piano', 'above']),
                             (1, [0, 0, 'crescendo(', 'below']), (1, [0, 1 / 3, 'crescendo(', 'above']),
                             (2, [1, 0, 'crescendo)', 'below']), (2, [0, 4, 'crescendo)', '']),
                             (2, [0, 4, 'crescendo)', 'above']), (2, None)]:
            result = deepcopy(self.result)
            if value is None:
                result['marks'].pop(index)
            else:
                result['marks'][index] = value
            with self.subTest(value=value), self.assertRaises(AssertionError):
                abc.check_unsupported_marks(self.voice, self.warnings, result)
        with self.assertRaises(AssertionError):
            abc.check_unsupported_marks(self.voice, self.warnings, dict(self.result, durations=[3]))
