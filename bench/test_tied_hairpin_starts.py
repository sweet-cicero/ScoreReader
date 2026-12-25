"""Check the estimated peak of paired wedges over tied downbeats."""
from bench.test_vector_tips import _bar, _rise, _staves
from scorereader.dynamics import attach


def _swell(pitch=64, edges=(20, 140, 260), opening=118):
    staves = _staves(1)
    staves[0]['barlines'] = edges
    first = _bar((36, 0, 4, 1))
    second = _bar((156, 0, 4, 1))
    first['notes'][0].update(midi=64, tie_start=True)
    second['notes'][0].update(midi=pitch, tie_stop=pitch is not None)
    marks = [_rise(0, 30, 96), dict(_rise(0, opening, 194), mark='diminuendo')]
    return attach(staves, {0: [first, second]}, marks)


def test_wedges_meet_before_the_barline_during_a_tie():
    rise, fall = _swell()
    assert (rise['end_bar'], rise['end_onset']) == (fall['bar'], fall['onset']) == (0, 3)
    assert (rise['bar'], rise['onset'], fall['end_bar'], fall['end_onset']) == (0, 0, 1, 4)


def test_keep_the_downbeat_without_a_tie_or_both_barlines():
    for options in (dict(pitch=None), dict(pitch=65), dict(edges=(140, 260)), dict(opening=146)):
        _, fall = _swell(**options)
        assert (fall['bar'], fall['onset']) == (1, 0)


def test_parallel_swells_interpolate_from_three_downbeats():
    def read(other_tip=190, other_system=0, next_x=276):
        staves = _staves(2)
        staves[1]['system'] = other_system
        marks, bars = [], {}
        for i, staff in enumerate(staves):
            staff.update(x1=380, barlines=(20, 140, 260, 380))
            first, second = _bar((36, 0, 4, 1)), _bar((156, 0, 4, 1))
            first['notes'][0].update(midi=64, tie_start=True)
            second['notes'][0].update(midi=64, tie_stop=True)
            bars[i] = [first, second, _bar((next_x, 0, 2, 1))]
            marks.extend([_rise(i, 30, 96), dict(_rise(i, 118, other_tip if i else 188), mark='diminuendo')])
        result = attach(staves, bars, marks)
        rise, fall = [m for m in result if m['staff'] == 0]
        return rise['end_onset'], fall['onset'], fall['end_onset']

    assert read() == (2.5, 2.5, 1)
    assert read(other_system=1) == (3, 3, 1.5)
    assert read(other_tip=220) == (3, 3, 1.5)
    assert read(next_x=297) == (3, 3, 1.5)


def test_taper_ends_inside_a_tied_whole_before_the_next_bar():
    staves = _staves(1)
    staves[0]['barlines'] = (20, 140, 260, 380)
    first = _bar((36, 0, 4, 1))
    second = _bar((156, 0, 4, 1))
    first['notes'][0].update(midi=64, tie_start=True)
    second['notes'][0].update(midi=64, tie_stop=True)

    def end_of_taper(tip):
        marks = [_rise(0, 30, 96), dict(_rise(0, 118, tip), mark='diminuendo')]
        _, fall = attach(staves, {0: [first, second, _bar((276, 0, 2, 1))]}, marks)
        return fall['end_bar'], fall['end_onset']

    assert end_of_taper(188) == (1, 1.5)
    assert end_of_taper(226) == (1, 3)
    assert end_of_taper(252) in ((1, 4), (2, 0))
