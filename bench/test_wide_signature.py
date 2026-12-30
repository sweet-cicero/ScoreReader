"""Keep wide key signatures in front of the meter."""
from unittest.mock import patch

import pytest

from scorereader import starts


def _scan(count, clef='G', *, meter=True, first=4.9, step=1.7, wrong=False):
    staff = {'x0': 20, 'x1': 900, 'space': 20, 'rows': [80, 100, 120, 140, 160]}
    shape = {'x0': 30, 'x1': 92, 'clef': clef, 'wide': 3.1, 'under': 1.1, 'over': 1.3}
    kind = 'sharp' if count > 0 else 'flat'
    places = (starts.SHARP_PLACES if count > 0 else starts.FLAT_PLACES)[clef]
    signs = []
    for i in range(abs(count)):
        x = shape['x0'] + (first + i * step) * staff['space']
        signs.append({'kind': kind, 'x0': x, 'x1': x + 10, 'place': places[i]})
    if wrong:
        signs[-1]['place'] += 3
    times = signs[-1]['x1'] + 24

    def strokes(layers, staff, left, right):
        return [s for s in signs if left <= s['x0'] and s['x1'] <= right]

    def time(layers, staff, left, right):
        if meter and left < times and times + 30 <= right:
            return {'x0': times, 'x1': times + 30}
        return None

    with (patch.object(starts, 'clef_shape', return_value=shape),
          patch.object(starts, 'start_strokes', side_effect=strokes),
          patch.object(starts, 'sign_candidates', side_effect=lambda layers, staff, seen: seen),
          patch.object(starts, 'start_sign', side_effect=time),
          patch.object(starts, 'octave_mark', return_value=False),
          patch.object(starts, 'KEY_WORN', None),
          patch.object(starts.headnet, 'weights', return_value=None)):
        return starts.read_start({'staves': [staff]}, 0)


@pytest.mark.parametrize('count', [6, 7, -6, -7])
@pytest.mark.parametrize('clef', ['G', 'F'])
def test_keep_all_signs_before_the_meter(count, clef):
    row = _scan(count, clef)
    assert row['key'] == count
    assert row['end'] < row['time']['x0']


def test_do_not_extend_past_a_note_accidental_or_an_unconfirmed_sign():
    assert _scan(6, meter=False)['key'] == 5
    assert _scan(6, wrong=True)['key'] == 5
    assert _scan(4, first=3, step=1)['key'] == 4
