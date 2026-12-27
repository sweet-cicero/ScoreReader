"""Check pitch instructions in PDF headings."""
from types import SimpleNamespace

import pytest

from scorereader import expression
from scorereader.music import direction_text

_STAVES = [dict(lines=[y + 5 * i for i in range(5)], x0=45, x1=500) for y in (100, 220)]


def _word(text, x=100, y=165):
    return dict(text=text, x0=x, x1=x + 20, top=y, bottom=y + 10)


def _annotation(text, flags=4, subtype='FreeText', **attributes):
    data = dict(F=flags, Subtype=SimpleNamespace(name=subtype), **attributes)
    return dict(contents=text, x0=100, x1=300, top=22, bottom=34, data=data)


@pytest.mark.parametrize('text', [
    '(Sung with A-flat)', '(Typically sung with B-natural)', '(May be sung with F-sharp)',
    'Soft chromatic: sung with A-flat', '(Sung in soft chromatic with A-flat)',
    '(Soft chromatic, with "A" flat.)', '(Tone 2, Second Mode - Sung with A-flat)',
])
def test_pitch_instruction_at_the_next_staff(text):
    words = [_word(w, 100 + i * 22) for i, w in enumerate(text.split())]
    item, = expression.vector([_word('Composer', 400), *words], _STAVES)
    assert (item['mark'], item['staff'], item['target_x']) == ('pitch-cue', 1, 45)
    assert direction_text(item) == text
    assert expression.vector([dict(w, top=251, bottom=261) for w in words], _STAVES) == []


def test_only_printed_pitch_instructions():
    text = '(Soft chromatic is sung with A-flat)'
    items = [_annotation(text, flags=f) for f in (0, 1, 2, 5, 6, 32, 36)]
    items += [_annotation(text, subtype='Text'), _annotation(text, CA=0), _annotation(b'X'),
              _annotation('A-flat'), _annotation('This is sung with A-flat.'),
              _annotation('(Sung with A-flat) by the choir'), _annotation(text)]
    words = expression.printed_instructions(SimpleNamespace(annots=items))
    assert len(words) == 1
    item, = expression.vector(words, _STAVES)
    assert item['staff'] == 0 and item['text'] == text
    assert item['box'] == [100, 22, 300, 34]
    assert expression.printed_instructions(SimpleNamespace()) == []


def test_quote_remark_precedes_all_labels_in_the_same_measure():
    from fractions import Fraction

    from bench.audit_markings import check_exports, check_split
    from bench.test_abc_roundtrip import parse_abc
    from scorereader.abc_export import to_abc

    note = dict(step='C', octave=4, alter=0, midi=60, voice=1, onset=Fraction(0), length=Fraction(4))
    cue = dict(mark='pitch-cue', text='(Soft chromatic, with "A" flat.)', voice=1, onset=Fraction(0))
    tempo = dict(mark='allegro', text='Allegro', voice=1, onset=Fraction(0))
    parts = [[dict(clef='G', key=0, notes=[note], markings=[tempo, cue])]]
    abc = to_abc(parts)
    assert abc.index('[r:"quotes@2 22 24"]') < abc.index('"^Allegro"')
    assert check_exports(parts, {}) == {}
    assert check_split(parts, {}) == {}
    for replacement in ('quotes@1', 'quotes@3'):
        with pytest.raises(AssertionError, match='quote'):
            parse_abc(abc.replace('quotes@2', replacement))
