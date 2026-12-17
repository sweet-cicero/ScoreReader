"""Check hairpin ends at line breaks and tied chords."""
from bench.test_vector_tips import _bar, _staves
from scorereader.dynamics import attach


def test_continuation_after_a_system_break():
    staves = _staves(2)
    staves[1].update(number=0, system=1)
    bars = {0: [_bar((85, 0, 2, 1), (245, 2, 1, 1))],
            1: [_bar((80, 0, 1, 1), (155, 1, 1, 1), (205, 2, 1, 1))]}
    start = dict(mark='diminuendo', x=96, x2=278, y=75, staff=0)
    continuation = dict(mark='diminuendo', x=74, x2=158, y=205, staff=1)
    assert attach(staves, bars, [start])[0]['end_onset'] == 2
    assert attach(staves, bars, [start, continuation])[0]['end_onset'] == 3
    continuation['mark'] = 'crescendo'
    assert attach(staves, bars, [start, continuation])[0]['end_onset'] == 2
    staves[1]['number'] = 1
    continuation['mark'] = 'diminuendo'
    assert attach(staves, bars, [start, continuation])[0]['end_onset'] == 2


def test_taper_to_pianissimo_on_a_tied_downbeat():
    staff, = _staves(1)
    staff['barlines'] = [210]
    left = _bar((50, 0, 1, 1), (115, 1, 1, 1), (167, 2, 2, 1))
    right = _bar((231, 0, 1, 1), (272, 1, 1, 1))
    left['notes'][-1].update(tie_start=True, midi=64)
    right['notes'][0].update(tie_stop=True, midi=64)
    taper = dict(mark='diminuendo', x=40, x2=189, y=75)
    level = dict(mark='pp', x=242, y=170)
    result = attach([staff], {0: [left, right]}, [taper, level])[0]
    assert (result['end_bar'], result['end_onset']) == (1, 0)
    right['notes'][0]['midi'] = 65
    result = attach([staff], {0: [left, right]}, [taper, level])[0]
    assert (result['end_bar'], result['end_onset']) == (0, 2)
