"""Check the EZOxeia barline and the following beat."""

import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import byzantine, byz_repeats


def _item(font, code, x, width=18):
    return dict(font=font, code=ord(code), size=20, x0=x, x1=x + width, cx=x + width / 2)


class EZBarlineTest(unittest.TestCase):
    def test_short_barline_with_arch(self):
        items = [_item('EZPsaltica', '0', x) for x in (0, 30, 60)]
        items.append(_item('EZOxeia', 'r', 78, 0))
        items.extend(_item('EZPsaltica', '0', x) for x in (90, 120, 150))
        rows = [dict(items=items, y=60)]
        events, _ = byzantine._attach_modifiers_and_emit(rows, 'EZ', 32, 'diatonic_di')
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        self.assertEqual([len(b['notes']) for b in parts[0]], [3, 3])
        repeat = dict(mark='repeat', staff=0, text='(Twice)', placement='below')
        mark, = byz_repeats.attach(parts, notes, [repeat])
        self.assertEqual((mark['bar'], mark['onset']), (1, 3))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_barline_before_a_rest(self):
        row = dict(items=[_item('EZOxeia', 'r', 50, 0), _item('EZPsaltica', '|', 60)])
        rest, = byzantine._with_ez_rests([row], [])
        self.assertTrue(rest['bar_before'])

    def test_same_code_in_another_font(self):
        self.assertFalse(byzantine._is_ez_barline('EZPsaltica', ord('r')))
        self.assertEqual(byzantine.EZ_GID_MAPS['EZOxeia', 212][56], ord('r'))
