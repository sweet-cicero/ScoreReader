"""Check the EZSpecialII ison on an oligon."""

import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import byzantine, byz_repeats


def _row(codes):
    items = []
    for n, (font, code) in enumerate(codes):
        x = n * 30
        items.append(dict(font=font, code=ord(code), x0=x, x1=x + 20, cx=x + 10, size=20))
    return dict(items=items, y=60)


class EZIsonTest(unittest.TestCase):
    def test_ison_on_oligon_keeps_the_pitch_and_its_own_beat(self):
        row = _row([('EZPsaltica', '1'), ('EZSpecialII', '9'), ('EZPsaltica', '!')])
        events, _ = byzantine._attach_modifiers_and_emit([row], 'EZ', 32, 'diatonic_di')
        self.assertEqual([(n['dia'], n['length']) for n in events], [(33, 1), (33, 1), (32, 1)])
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        repeat = dict(mark='repeat', staff=0, text='(Twice)', placement='below')
        mark, = byz_repeats.attach(parts, notes, [repeat])
        self.assertEqual((mark['bar'], mark['onset']), (0, 3))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_ison_indicator_adds_no_note(self):
        row = _row([('EZSpecialII', '9'), ('EZSpecialII', 'm')])
        self.assertFalse(byzantine._is_header_row(row, 'EZ'))
        events, _ = byzantine._attach_modifiers_and_emit([row], 'EZ', 29, 'diatonic_pa')
        self.assertEqual([(n['dia'], n['ison_mark']) for n in events], [(29, 32)])

    def test_same_code_in_psaltica(self):
        self.assertEqual(byzantine.EZ_STEPS[ord('9')], (9,))
