"""Check the three notes of the EZ Special I compound."""

from fractions import Fraction
import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import byz_repeats, byzantine


def _read(symbols):
    items = []
    x = 0
    for symbol in symbols:
        font, code = symbol if isinstance(symbol, tuple) else ('EZPsaltica', symbol)
        width = 20 if code not in 'ajsS' else 0
        items.append(dict(font=font, code=ord(code), x0=x, x1=x + width, cx=x + width / 2, size=20))
        x += width
    return byzantine._attach_modifiers_and_emit(
        [dict(y=80, items=items)], 'EZ', 29, 'diatonic_ni', init_ison=28)


_COMPOUND = ('EZSpecialI', 'o')
_HALF = Fraction(1, 2)


class CompoundBeatsTest(unittest.TestCase):
    def test_upper_note_repeats_before_the_descent(self):
        events, state = _read(['0', _COMPOUND, '!', 'S'])
        self.assertEqual([e['dia'] for e in events], [29, 30, 31, 31, 30])
        self.assertEqual([e['length'] for e in events], [1, 1, 1, _HALF, _HALF])
        self.assertEqual([e['melisma_cont'] for e in events], [False, False, True, True, False])
        self.assertEqual(state['dia'], 30)

    def test_psaltica_uses_two_notes_for_the_same_code(self):
        events, _ = _read(['0', 'o', '!', 'S'])
        self.assertEqual([e['dia'] for e in events], [29, 30, 31, 30])
        self.assertEqual([e['length'] for e in events], [1, 1, _HALF, _HALF])

    def test_lower_gorgon_divides_the_last_beat_of_a_hold(self):
        events, _ = _read(['1', 'a', _COMPOUND, 'j', 's', '!', 'S'])
        self.assertEqual([e['length'] for e in events], [1 + _HALF, _HALF, 1, _HALF, _HALF])
        self.assertEqual([i for i, e in enumerate(events) if e['bar_before']], [2])

    def test_repeat_after_a_compound_across_two_bars(self):
        events, _ = _read(['0'] * 15 + [_COMPOUND, '!', 'S'])
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        self.assertEqual([sum(n['length'] for n in bar['notes']) for bar in parts[0]], [16, 2])
        repeat = dict(mark='repeat', staff=0, text='(Twice)', placement='below')
        mark, = byz_repeats.attach(parts, notes, [repeat])
        self.assertEqual((mark['bar'], mark['onset']), (1, 2))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})
