"""Check held EZ signs before a repeat and their duration in both exports."""

from fractions import Fraction
import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import byzantine, byz_repeats


def _events(*lines):
    rows = []
    for y, groups in enumerate(lines, 1):
        items = []
        for n, group in enumerate(groups):
            left = 30 * n
            for i, code in enumerate(group):
                x = left + (18 if i else 0)
                width = 0 if i else 18
                items.append(dict(font='EZPsaltica', code=ord(code), size=20, x0=x, x1=x + width,
                                  cx=x + width / 2))
        rows.append(dict(items=items, y=y * 60))
    return byzantine._attach_modifiers_and_emit(rows, 'EZ', 32, 'diatonic_di', init_ison=29)[0]


class EZTimingTest(unittest.TestCase):
    def _check(self, events, lengths, bar, onset):
        self.assertEqual([e['length'] for e in events], lengths)
        parts, names, notes = byzantine._build_bars_and_ison(events, 0, {})
        repeat = dict(mark='repeat', staff=events[-1]['row'], text='(Twice)', placement='below')
        mark, = byz_repeats.attach(parts, notes, [repeat])
        self.assertEqual((mark['bar'], mark['onset']), (bar, onset))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_klasma_on_an_oligon_with_antikenoma(self):
        # The last three notes of “the Jordan” take five beats.
        for group in ('1a{', '1{a'):
            with self.subTest(group=group):
                self._check(_events(['@', group, '!A']), [1, 2, 2], 0, 5)

    def test_hapli_and_gorgon_across_rows_before_dipli(self):
        # The ending of “sustainest all” starts on the preceding row.
        for group in ('!:}', '!}:'):
            with self.subTest(group=group):
                self._check(_events([group], ['!S', '0k']), [Fraction(3, 2), Fraction(1, 2), 3], 0, 5)

    def test_dipli_before_a_dotted_gorgon(self):
        events = _events(['1k', '!:S', '0'])
        self._check(events, [Fraction(5, 2), Fraction(3, 2), 1], 0, 5)

    def test_hapli_with_antikenoma_inside_a_phrase(self):
        self._check(_events(['!:}', '!S', '1', '1']), [Fraction(3, 2), Fraction(1, 2), 1, 1], 0, 4)

    def test_held_petasti_before_a_running_elaphron(self):
        self._check(_events(['Q\x91', '_k']), [Fraction(3, 2), Fraction(1, 2), 3], 0, 5)

    def test_running_elaphron_after_a_row_break(self):
        self._check(_events(['Q\x91'], ['_a']), [Fraction(3, 2), Fraction(1, 2), 2], 0, 4)

    def test_petasti_without_the_running_elaphron(self):
        self._check(_events(['0', 'Q\x91', '1']), [1, Fraction(1, 2), 1], 0, Fraction(5, 2))

    def test_petasti_without_the_klasma(self):
        self._check(_events(['Q', '_k']), [Fraction(1, 2), Fraction(1, 2), 3], 0, 4)
