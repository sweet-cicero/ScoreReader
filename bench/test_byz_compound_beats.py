"""Check the three notes of the EZ Special I compound."""

from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from bench.audit_markings import check_exports, check_split
from scorereader import byz_repeats, byzantine
from scorereader.hymn import join_pages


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


def _page(symbols):
    chars = []
    for i, symbol in enumerate(symbols):
        font, code = symbol if isinstance(symbol, tuple) else ('EZ-Psaltica-Regular', symbol)
        x = 30 + 16 * i
        chars.append(dict(fontname=font, text=chr(0xF000 + ord(code)), size=20, x0=x,
                          x1=x + (0 if code == 'S' else 16), top=80, bottom=100))
    return SimpleNamespace(chars=chars, annots=[], extract_words=lambda **kwargs: [])


class CompoundPageTest(unittest.TestCase):
    def test_shared_character_codes_use_the_printed_note_width(self):
        page = _page(list('0000000000<=>?'))
        for char, width in zip(page.chars[-4:], (1.465, 1.515, 1.965, 1.319)):
            char['adv'] = char['size'] * width
        with patch('pdfplumber.open') as reader:
            reader.return_value.__enter__.return_value.pages = [page]
            result = byzantine.read_byzantine_page('chant.pdf', 1)
        notes = [n for bar in result['parts'][0] for n in bar['notes']]
        self.assertEqual(len(notes), 17)
        self.assertEqual([n['midi'] - notes[9]['midi'] for n in notes[10:]], [2, 3, 5, 7, 7, 9, 9])
        self.assertEqual(check_exports(result['parts'], result['names']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_keep_distinct_glyphs_with_the_same_codes(self):
        for char, width in zip(_page('<=>?').chars, (0, 1.578, 0, 0.084)):
            char['adv'] = char['size'] * width
            code = ord(char['text']) - 0xF000
            self.assertEqual(byzantine._ez_psaltica_code(code, char), code)

    def _read_pages(self, ending, start):
        pages = [_page(['0'] * 10 + [ending])]
        if start:
            pages.append(_page(list(start) + ['0'] * 10))
        with patch('pdfplumber.open') as reader:
            reader.return_value.__enter__.return_value.pages = pages
            first = byzantine.read_byzantine_page('chant.pdf', 1)
            if not start:
                return [first]
            second = byzantine.read_byzantine_page('chant.pdf', 2, state_before=first['byzantine_state'])
        return [first, second]

    def test_gorgon_on_the_next_page_divides_the_last_beat(self):
        pages = self._read_pages(_COMPOUND, '!S')
        parts, names = join_pages(pages)
        lengths = [n['length'] for bar in parts[0] for n in bar['notes']]
        self.assertEqual(lengths[9:14], [1, 1, 1, _HALF, _HALF])
        self.assertEqual(check_exports(parts, names), {})
        self.assertEqual(check_split(parts, names), {})

    def test_keep_the_full_note_without_a_continuation(self):
        for start in ('', '!', '0!S', '0S'):
            with self.subTest(start=start):
                first = self._read_pages(_COMPOUND, start)[0]
                self.assertEqual(first['parts'][0][-1]['notes'][-1]['length'], 1)

    def test_keep_unrelated_signs_unchanged(self):
        first = self._read_pages('o', '!S')[0]
        self.assertEqual(first['parts'][0][-1]['notes'][-1]['length'], 1)
