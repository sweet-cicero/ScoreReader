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
