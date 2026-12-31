"""Check octave changes between movements and keep the tenor clef on uncertain pages."""
from __future__ import annotations

import pytest

from scorereader import reader


def _page(width=2, systems=3, slot=0):
    staff = [dict(number=i, system=k) for k in range(systems) for i in range(width)]
    clefs = (['G'] * (width - 1) + ['F'] if width > 1 else ['G']) * systems
    prior = clefs[:width]
    prior[slot] = 'G8vb'
    starts = [dict(clef=c, over=1.3, under=1.7, eight=False) for c in clefs]
    return clefs, prior, staff, starts


def test_repeated_plain_upper_clefs_end_the_octave_shift():
    clefs, prior, staff, starts = _page()
    reader._carry_octaves(clefs, prior, staff, starts, 2)
    assert clefs == ['G', 'F'] * 3
    assert prior == ['G8vb', 'F']


@pytest.mark.parametrize('field,value', [
    ('eight', True), ('clef', None), ('over', -0.3), ('under', 0.4), ('under', 2.3),
])
def test_keep_the_octave_shift_if_a_treble_clef_is_unclear_or_has_an_eight(field, value):
    clefs, prior, staff, starts = _page()
    starts[2][field] = value
    reader._carry_octaves(clefs, prior, staff, starts, 2)
    assert clefs == ['G8vb', 'F'] * 3


@pytest.mark.parametrize('width,systems,slot', [(2, 1, 0), (1, 3, 0), (3, 4, 1), (4, 2, 2)])
def test_keep_a_tenor_part_on_a_continuation_page(width, systems, slot):
    clefs, prior, staff, starts = _page(width, systems, slot)
    reader._carry_octaves(clefs, prior, staff, starts, width)
    assert clefs == prior * systems


@pytest.mark.parametrize('before', [None, ['G8vb'], ['G', 'F'], ['G8vb', 'F']])
def test_keep_a_current_explicit_clef(before):
    clefs, _, staff, starts = _page()
    clefs[0] = 'G8vb'
    clefs[2] = 'F'
    starts[2]['clef'] = 'F'
    reader._carry_octaves(clefs, before, staff, starts, 2)
    assert clefs[0] == 'G8vb' and clefs[2] == 'F'
    assert clefs[4] == ('G8vb' if before == ['G8vb', 'F'] else 'G')
