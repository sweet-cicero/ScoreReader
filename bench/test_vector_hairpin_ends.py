"""Check hairpin ends against printed notes, levels, and breaks between systems."""
from bench.test_vector_tips import _bar, _rise, _staves
from scorereader.dynamics import attach


def _fall(i, start, tip):
    return dict(_rise(i, start, tip), mark='diminuendo')


def _end(staves, bars, marks, staff=0):
    event = next(m for m in attach(staves, bars, marks) if m['staff'] == staff and 'end_bar' in m)
    return event['end_bar'], event['end_onset']


def test_parallel_tapers_over_a_held_chord():
    staves = _staves(2)
    bars = {0: [_bar((50, 0, 4, 1)), _bar((145, 0, 2, 1), (222, 2, 2, 1))],
            1: [_bar((50, 0, 4, 1)), _bar((145, 0, 4, 1), (145, 0, 4, 2))]}
    marks = [_fall(0, 40, 230), _fall(1, 70, 228)]
    assert _end(staves, bars, marks, 1) == (1, 2)
    assert _end(staves, bars, marks[1:], 1) == (1, 0)
    staves[1]['system'] = 1
    assert _end(staves, bars, marks, 1) == (1, 0)


def test_parallel_rises_with_different_starts():
    bars = {0: [_bar((50, 0, 2, 1), (50, 0, 2, 2), (120, 2, 2, 1), (120, 2, 2, 2))],
            1: [_bar((50, 0, 2, 1), (120, 2, 1, 1), (155, 3, 1, 1))]}
    marks = [_rise(0, 78, 155), _rise(1, 92, 155)]
    assert _end(_staves(2), bars, marks) == (0, 3)
    assert _end(_staves(2), bars, marks[:1]) == (0, 2)


def test_upper_wedge_across_a_change_of_moving_voice():
    first = _bar((40, 0, 4, 1), (40, 0, 2, 2), (95, 2, 1, 2), (125, 3, 1, 2))
    last = _bar((180, 0, 1, 1), (180, 0, 4, 2), (225, 1, 1, 1), (270, 2, 2, 1))
    marks = [_rise(0, 94, 215)]
    assert _end(_staves(1), {0: [first, last]}, marks) == (1, 1)
    marks[0]['x2'] = 184
    assert _end(_staves(1), {0: [first, last]}, marks) == (1, 0)


def test_lower_eighth_inside_a_held_half_note():
    bars = {0: [_bar((55, 0, 2, 1)), _bar((135, 0, 2, 1), (235, 2, 2, 1))],
            1: [_bar((55, 0, 2, 1)), _bar((135, 0, 1.5, 1), (204, 1.5, 0.5, 1), (235, 2, 2, 1))]}
    marks = [_fall(0, 60, 196)]
    assert _end(_staves(2), bars, marks) == (1, 1.5)
    assert _end(_staves(1), {0: bars[0]}, marks) == (1, 2)


def test_parallel_eighth_notes_before_a_barline():
    staves = _staves(2)
    for staff in staves:
        staff['barlines'] = [195]
    bars = {i: [_bar((50, 0, 0.5, 1), (160, 0.5, 0.5, 1)), _bar((250, 0, 2, 1))] for i in range(2)}
    marks = [_rise(0, 84, 160), _rise(1, 80, 176)]
    assert _end(staves, bars, marks, 1) == (0, 0.5)
    marks[1]['x2'] = 193
    assert _end(staves, bars, marks, 1) == (1, 0)


def test_level_before_a_rest_marks_the_release():
    bar = _bar((55, 0, 1, 1), (140, 1, 0.5, 1), (250, 2, 1, 1))
    bar['rests'] = [dict(x=200, onset=1.5, length=0.5, voice=1)]
    marks = [_fall(0, 55, 165), dict(mark='p', x=172, y=97, staff=0)]
    assert _end(_staves(1), {0: [bar]}, marks) == (0, 1.5)
    assert _end(_staves(1), {0: [bar]}, marks[:1]) == (0, 1)


def test_separate_downbeat_after_a_taper():
    staves = _staves(1)
    staves[0]['barlines'] = [210]
    first = _bar((40, 0, 4, 2), (40, 0, 1.5, 1), (95, 1.5, 0.5, 1), (122, 2, 1, 1), (160, 3, 1, 1))
    bars = {0: [first, _bar((235, 0, 2, 1), (235, 0, 2, 2))]}
    marks = [_fall(0, 60, 177), dict(mark='p', x=228, y=75)]
    assert _end(staves, bars, marks) == (0, 3)
    marks[0]['x2'] = 204
    assert _end(staves, bars, marks) == (1, 0)


def test_peak_between_two_wedges():
    bars = {0: [_bar(*[(50 + 45 * i, i, 1, 1) for i in range(6)])]}
    marks = [_rise(0, 50, 161), _fall(0, 210, 274)]
    assert _end(_staves(1), bars, marks) == (0, 3)
    marks[0]['x2'] = 143
    assert _end(_staves(1), bars, marks) == (0, 2)


def test_rise_during_recitation_before_the_next_syllable():
    bar = _bar((40, 0, 1, 1), (220, 1, 1, 1), (265, 2, 1, 1))
    marks = [_rise(0, 166, 206)]
    bar['notes'][0]['lyric'] = 'as we sing'
    event, = attach(_staves(1), {0: [bar]}, marks)
    assert (event['onset'], event['end_onset']) == (0, 1)
    bar['notes'][0]['lyric'] = 'sing'
    assert _end(_staves(1), {0: [bar]}, marks) == (0, 2)


def test_continuation_before_the_first_attack():
    staves = _staves(2)
    staves[1].update(system=1, number=0)
    bars = {0: [_bar((70, 0, 2, 1), (240, 2, 1, 1))], 1: [_bar((100, 0, 2, 1), (198, 2, 1, 1))]}
    marks = [_rise(0, 70, 278), _rise(1, 60, 190)]
    assert _end(staves, bars, marks) == (0, 3)
    assert _end(staves, bars, marks[:1]) == (0, 2)


def test_lower_eighths_beneath_a_sustained_note():
    bars = {0: [_bar((45, 0, 4, 1)), _bar((250, 0, 4, 1))],
            1: [_bar((45, 0, 2, 1), (110, 2, 0.5, 1), (138, 2.5, 0.5, 1),
                     (175, 3, 0.5, 1), (204, 3.5, 0.5, 1))]}
    marks = [_fall(0, 108, 178)]
    assert _end(_staves(2), bars, marks) == (0, 3)
    marks[0]['x'] = 45
    assert _end(_staves(2), bars, marks) == (1, 0)
