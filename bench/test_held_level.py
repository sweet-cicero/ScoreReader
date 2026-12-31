"""Check a printed dynamic above two whole notes with different horizontal positions."""
from fractions import Fraction
import io

import pytest

from bench.test_abc_roundtrip import assert_roundtrip, musicxml_to_parts, parse_abc
from scorereader import dynamics, music
from scorereader.abc_export import to_abc


def _read(*, y=60, x=110, upper=158, length=4, delay=0, rest=False):
    staff = dict(space=20, x0=10, x1=490, rows=[120, 140, 160, 180, 200], number=0, system=0)
    notes = [
        dict(x=upper, length=Fraction(length), voice=1, onset=Fraction(delay), step='C', octave=5,
             alter=0, midi=72, rest=rest),
        dict(x=100, length=Fraction(4), voice=2, onset=Fraction(0), step='E', octave=4, alter=0, midi=64),
    ]
    parts = [[dict(notes=notes, clef='G', key=0, time=(2, 2, 'cut'))]]
    symbol = dict(x=x, y=y, mark='p', size=20)
    event, = dynamics.attach([staff], {0: parts[0]}, [symbol])
    return event, parts


def test_a_level_above_a_split_chord_uses_the_upper_voice_in_both_exports():
    event, parts = _read()
    assert (event['mark'], event['voice'], event['onset']) == ('p', 1, 0)
    xml = musicxml_to_parts(io.StringIO(music.musicxml(parts)))[0]
    abc = parse_abc(to_abc(parts))
    assert_roundtrip(xml, abc)
    for bar in (xml[0][0], abc['voices']['P1V1']['bars'][0]):
        level, = bar['dynamics']
        assert (level['mark'], level['onset']) == ('p', 0)
    assert not abc['voices']['P1V2']['bars'][0].get('dynamics')


@pytest.mark.parametrize('options', [
    dict(y=260), dict(x=94), dict(upper=240), dict(length=2),
    dict(delay=1), dict(rest=True),
])
def test_keep_an_independent_lower_level(options):
    event, _ = _read(**options)
    assert (event['voice'], event['onset']) == (2, 0)
