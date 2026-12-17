"""Check printed tempo words and their qualifiers."""
import unittest
from fractions import Fraction

from scorereader import expression, markings
from bench.audit_markings import check_exports, check_split


def _word(text, x, top=70, width=20):
    return dict(text=text, x0=x, x1=x + width, top=top, bottom=top + 12)


_STAFF = dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])


def _export(symbols):
    note = dict(onset=Fraction(0), length=Fraction(4), step='C', octave=4, alter=0, midi=60, voice=1, x=70)
    bars = {0: [dict(clef='G', key=0, notes=[note])]}
    records = markings.attach([_STAFF], bars, symbols)
    assert len(records) == len(symbols)
    assert all(m['onset'] == 0 for m in records)
    parts = [bars[0]]
    assert not check_exports(parts, {})
    assert not check_split(parts, {})


class TempoWordsTest(unittest.TestCase):
    def test_qualifier_keeps_the_main_word_position(self):
        for text, mark, x in (('Legato sempre', 'legato', 50), ('Più lento.', 'lento', 73),
                              ('Andante, ma con giubilo', 'andante', 50), ('Andante con moto,', 'andante', 50)):
            with self.subTest(text=text):
                words = [_word(w, 40 + i * 23) for i, w in enumerate(text.split())]
                symbol, = expression.vector(words, [_STAFF])
                self.assertEqual((symbol['text'], symbol['mark'], symbol['x']), (text, mark, x))
                self.assertEqual(symbol['box'][2], words[-1]['x1'])
                _export([symbol])

    def test_separate_period(self):
        words = [_word('Not', 40), _word('too', 63), _word('slowly', 86), _word('.', 106, width=3)]
        symbol, = expression.vector(words, [_STAFF])
        self.assertEqual(symbol['text'], 'Not too slowly.')
        _export([symbol])
        words[-1] = _word('.', 126, width=3)
        symbol, = expression.vector(words, [_STAFF])
        self.assertEqual(symbol['text'], 'Not too slowly')

    def test_footnote_does_not_repeat_the_heading(self):
        words = [_word('Largo*', 40), _word('*Largo:', 42, 162), _word('slow', 67, 162),
                 _word('tempo', 92, 162)]
        symbol, = expression.vector(words, [_STAFF])
        self.assertEqual((symbol['text'], symbol['staff']), ('Largo*', 0))
        _export([symbol])
