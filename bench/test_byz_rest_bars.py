"""Check Byzantine row boundaries, compound dividers, and final rests."""

from fractions import Fraction
import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import byzantine, byz_repeats


def _glyph(code, x, width=20, font='EZPsaltica'):
    return dict(font=font, code=ord(code), size=20, x0=x, x1=x + width, cx=x + width / 2)


def _score(*lines):
    rows = [dict(items=items, y=60 * i) for i, items in enumerate(lines, 1)]
    notes, _ = byzantine._attach_modifiers_and_emit(rows, 'EZ', 32, 'diatonic_di', init_ison=29)
    events = byzantine._with_ez_rests(rows, notes)
    parts, names, flat = byzantine._build_bars_and_ison(events, 0, {})
    return parts, names, flat, [e['row'] for e in events if e.get('rest')]


class ByzantineRestBarTest(unittest.TestCase):
    def test_spaced_ez_font_names(self):
        chars = [dict(fontname='ABCDEE+EZ Psaltica', text='\uf030')] * 10
        self.assertEqual(byzantine._detect_family(chars), 'EZ')
        for font in ('EZ Psaltica', 'EZ Special-II', 'EZ Fthora', 'EZ Oxeia'):
            self.assertTrue(byzantine._is_byz_font('ABCDEE+' + font, 'EZ'))
        self.assertFalse(byzantine._is_byz_font('EZ Omega', 'EZ'))

    def test_running_elaphron_with_kentemata(self):
        half = Fraction(1, 2)
        for font in ('EZPsaltica', 'EZSpecialI', None):
            with self.subTest(font=font):
                line = [_glyph('0', 0), _glyph('!', 25), _glyph('y', 50, 40, 'EZSpecialI')]
                if font:
                    line.append(_glyph('j', 70, 0, font))
                line.extend([_glyph('S', 90, 0), _glyph('0', 95)])
                parts, names, notes, _ = _score(line)
                lengths = [[n['length'] for n in bar['notes']] for bar in parts[0]]
                groups = [[1, half, half], [half, half, 1]]
                self.assertEqual(lengths, groups if font == 'EZPsaltica' else [groups[0] + groups[1]])
                repeat = dict(mark='repeat', text='(Twice)', placement='below', staff=0)
                mark, = byz_repeats.attach(parts, notes, [repeat])
                self.assertEqual((mark['bar'], mark['onset']), (len(lengths) - 1, sum(lengths[-1])))
                self.assertEqual(check_exports(parts, names), {})
                self.assertEqual(check_split(parts, names), {})

    def test_rest_before_the_next_row_in_the_same_bar(self):
        parts, names, notes, rows = _score(
            [_glyph('!', 0), _glyph('K', 20, 0), _glyph('|', 25)],
            [_glyph('|', 0), _glyph('j', 20, 0, 'EZSpecialI'), _glyph('1', 25)])
        repeat = dict(mark='repeat', text='(Twice)', placement='below', staff=0)
        tempo = dict(mark='agogi-metria', text='𝂝', placement='above', staff=1, _event=1)
        heading = dict(mark='repeat', text='Third time:', placement='above', staff=0, _event=0)
        release = dict(tempo, staff=0, _event=None)
        marks = byz_repeats.attach(parts, notes, [repeat, tempo, heading, release], rest_rows=rows)
        self.assertEqual([(m['bar'], m['onset']) for m in marks], [(0, 4), (0, 6), (0, 0), (0, 3)])
        self.assertEqual([n['length'] for n in parts[0][0]['notes']], [3, 1])
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_repeat_after_a_rest_in_a_new_bar(self):
        parts, names, notes, rows = _score([_glyph('0', 0), _glyph('0', 25), _glyph('J', 50, 3),
                                           _glyph('|', 60), _glyph('j', 80, 0, 'EZSpecialI')])
        repeat = dict(mark='repeat', text='(Twice)', placement='below', staff=0)
        mark, = byz_repeats.attach(parts, notes, [repeat], rest_rows=rows)
        self.assertEqual((mark['bar'], mark['onset']), (1, 2))
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})
