"""Keep a comma in a written direction separate from the comma in an ABC pitch."""
from fractions import Fraction
from unicodedata import normalize

import pytest

from bench.audit_markings import check_exports
from bench.test_abc_roundtrip import parse_abc, verify_with_music21
from scorereader.abc_export import to_abc


@pytest.mark.parametrize(('name', 'text', 'side'), [
    ('andante', 'Andante, ma con giubilo', 'above'),
    ('pitch-cue', '(Soft chromatic, with "A" flat.)', 'below'),
    ('quicker-in-unison', 'Quicker, in unison', 'above'),
])
def test_direction_with_a_comma(name, text, side):
    note = dict(step='C', octave=3, alter=0, midi=48, voice=1, onset=Fraction(0), length=Fraction(4))
    cue = dict(mark=name, text=text, voice=1, onset=Fraction(0), placement=side)
    parts = [[dict(clef='F', key=0, notes=[note], markings=[cue])]]
    abc = to_abc(parts)
    parsed = parse_abc(abc)
    verify_with_music21(abc, parsed)
    assert check_exports(parts, {}) == {}
    voice, = parsed['voices'].values()
    item, = voice['bars'][0]['markings']
    assert (item['text'], item['placement'], item['onset']) == (text, side, 0)
    assert normalize('NFKC', '\ufe50') == ','
    assert '\ufe50' in abc and 'C,' in abc
