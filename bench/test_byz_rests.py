"""Check the silent beat of an EZPsaltica leimma."""

import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction

from scorereader import byz_repeats
from scorereader.abc_export import to_abc
from scorereader.byzantine import _build_bars_and_ison, _with_ez_rests
from scorereader.music import musicxml


def _note(x, length=1):
    return dict(row=0, cx=x, length=Fraction(length), midi=60, step='C', alter=0, octave=4, ison_mark=28)


class ByzantineRestTest(unittest.TestCase):
    def test_silent_beat_preserves_tempo_target_and_pitch(self):
        rest = dict(font='EZPsaltica', code=0x7C, cx=30)
        events = _with_ez_rests([dict(items=[rest, rest])], [_note(10), _note(50)])
        parts, names, notes = _build_bars_and_ison(events, 0, {})
        for part in parts:
            self.assertEqual([n['onset'] for n in part[0]['notes']], [0, 2])
            self.assertEqual(part[0]['rests'], [dict(onset=1, length=1, x=30, voice=1)])
        xml = ET.fromstring(musicxml(parts, '', names))
        self.assertEqual(len(xml.findall('.//note/rest')), 2)
        self.assertIn('z', to_abc(parts, '', names))
        mark = dict(mark='tempo', text='Moderato', placement='above', staff=0, _event=1)
        self.assertEqual(byz_repeats.attach(parts, notes, [mark])[0]['onset'], 2)

    def test_no_tie_over_a_rest_at_a_barline(self):
        items = [dict(font='EZPsaltica', code=c, cx=x) for c, x in [(0x4A, 20), (0x7C, 30)]]
        events = _with_ez_rests([dict(items=items)], [_note(10, 3), _note(50)])
        parts, _, _ = _build_bars_and_ison(events, 0, {})
        self.assertEqual(parts[0][1]['notes'][0]['onset'], 1)
        events = _with_ez_rests([dict(items=items[1:])], [_note(10, 15), _note(50)])
        parts, _, _ = _build_bars_and_ison(events, 0, {})
        self.assertEqual(parts[0][1]['notes'][0]['onset'], 0)
        self.assertFalse(parts[1][0]['notes'][-1]['tie_start'])
        self.assertFalse(parts[1][1]['notes'][0]['tie_stop'])

    def test_exclude_mode_signs_and_headings(self):
        rows = [dict(items=[dict(font='EZSpecialII', code=0x7C, cx=30)]),
                dict(items=[dict(font='EZPsaltica', code=0x7C, cx=30)], _mid_header=True)]
        notes = [_note(10)]
        self.assertEqual(_with_ez_rests(rows, notes), notes)

    def test_two_dots_add_two_beats_after_a_martyria(self):
        rows = [dict(items=[dict(font='EZPsaltica', code=0x6D, cx=35)]),
                dict(items=[dict(font='EZPsaltica', code=0x7C, cx=10),
                            dict(font='EZSpecialI', code=0x6A, cx=19),
                            dict(font='EZSpecialI', code=0x6A, cx=24),
                            dict(font='EZPsaltica', code=0x4A, cx=28)])]
        next_note = dict(_note(45), row=1, bar_before=True)
        events = _with_ez_rests(rows, [_note(10, 3), next_note])
        parts, _, _ = _build_bars_and_ison(events, 0, {})
        self.assertEqual(len(parts[0]), 3)
        self.assertEqual(parts[0][1]['rests'], [dict(onset=0, length=3, voice=1, x=10)])
        self.assertEqual(parts[0][2]['notes'][0]['onset'], 0)
