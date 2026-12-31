"""Keep repeated time signatures across page turns in a scanned score."""
from __future__ import annotations

import pytest

from scorereader import meter


TRIPLE = (3, 2, None)
DUPLE = (2, 2, None)


def _part(*changes):
    return [dict(time=t) if t else {} for t in changes]


def test_the_next_page_starts_after_the_last_change():
    part = _part(TRIPLE, None, DUPLE, None, TRIPLE, DUPLE, None)
    assert meter.closing_meter([part, part, []], TRIPLE) == DUPLE
    assert meter.closing_meter([part, part], None) == DUPLE
    assert part[0]['time'] == TRIPLE


@pytest.mark.parametrize('parts', [
    [],
    [_part(TRIPLE, DUPLE, DUPLE)],
    [_part(TRIPLE, DUPLE), _part(TRIPLE, DUPLE)],
    [_part(TRIPLE, DUPLE, DUPLE), _part(TRIPLE, DUPLE, TRIPLE)],
    [_part(TRIPLE, DUPLE, DUPLE), _part(TRIPLE, DUPLE, None)],
    [_part(TRIPLE, DUPLE, DUPLE), _part(TRIPLE, DUPLE, DUPLE, TRIPLE)],
])
def test_keep_the_known_meter_when_the_last_change_is_uncertain(parts):
    assert meter.closing_meter(parts, TRIPLE) == TRIPLE


def test_a_later_change_on_another_part_has_priority_over_the_first_part():
    first = _part(TRIPLE, DUPLE, DUPLE, None)
    lower = _part(TRIPLE, DUPLE, DUPLE, TRIPLE)
    assert meter.closing_meter([first, lower, lower], TRIPLE) == TRIPLE
