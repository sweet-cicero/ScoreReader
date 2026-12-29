"""Verify the event checks for the optional standalone test."""
from copy import deepcopy

import pytest

from bench.packaged_markings import check_events


def _page():
    return dict(
        dynamics=[dict(mark='crescendo', staff=0, bar=0, onset=0, end_bar=0, end_onset=2, voice=1, placement='below')],
        markings=[],
        notes=[dict(onset=i, length=1, staff=0, voice=1, bar=0) for i in range(7)],
    )


@pytest.mark.parametrize('field,wrong', [('voice', 2), ('bar', 1), ('end_bar', 1), ('end_onset', 3),
                                         ('staff', 1), ('onset', 1), ('placement', 'above')])
def test_require_the_exact_hairpin(field, wrong):
    record = _page()
    request = {0: 'crescendo', 2: 'stop'}
    assert check_events(record, 'wedges', request) == 1
    record['dynamics'][0][field] = wrong
    with pytest.raises(AssertionError):
        check_events(record, 'wedges', request)


def test_do_not_count_a_duplicate_or_misplaced_accidental():
    record = _page()
    record['dynamics'].clear()
    record['notes'][1]['accidental'] = 'flat'
    assert check_events(record, 'accidentals', {1: 'flat'}) == 1
    for change in ({3: 'flat'}, {}, {1: 'sharp'}):
        with pytest.raises(AssertionError):
            check_events(record, 'accidentals', change)
    other = deepcopy(record)
    other['notes'][1]['length'] = .5
    with pytest.raises(AssertionError):
        check_events(other, 'accidentals', {1: 'flat'})
    record['notes'][3]['accidental'] = 'flat'
    with pytest.raises(AssertionError):
        check_events(record, 'accidentals', {1: 'flat'})
