"""Keep isolated dynamic letters out of the lyrics of a short response."""
from __future__ import annotations

import numpy as np

from scorereader import words


def _example():
    ink = np.zeros((450, 560), np.uint8)
    # A wide group of letters can look like one connected word between the staves.
    ink[178:224, 160:226] = 1
    staff = dict(system=0, rows=[60, 80, 100, 120, 140], x0=35, x1=520)
    layers = dict(space=20, bare=ink, staves=[staff, dict(staff, rows=[260, 280, 300, 320, 340])])
    level = dict(mark='sfz', x=193, y=201, level_box=(160, 178, 226, 224))
    timed = dict(mark='sfz', x=193.0, y=201.0, staff=0, placement='below', bar=0, voice=1, onset=0)
    return layers, level, timed


def test_only_the_confirmed_level_supplies_the_lyric_row():
    layers, level, timed = _example()
    layers['words'] = words.word_rows(layers)
    band, = layers['words']
    assert band['few'] and (band['top'], band['bottom']) == (178, 223)
    original = layers['bare'].copy()
    assert words.lyric_rows(layers, [level], [timed]) == []
    assert np.array_equal(original, layers['bare'])
    for proposal in ([], [dict(timed, x=202)], [dict(timed, y=209)], [dict(timed, mark='pp')]):
        assert words.lyric_rows(layers, [level], proposal) == [band]
    assert words.lyric_rows(layers, [dict(timed)], [timed]) == [band]


def test_keep_words_on_the_same_line_or_next_to_a_dynamic():
    for left, top in [(305, 186), (225, 179), (195, 208)]:
        layers, level, timed = _example()
        layers['bare'][top:top + 24, left:left + 80] = 1
        layers['words'] = words.word_rows(layers)
        assert layers['words']
        assert words.lyric_rows(layers, [level], [timed]) == layers['words']
