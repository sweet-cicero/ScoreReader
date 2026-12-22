"""Test parallel dynamics across sustained notes and meter changes."""
from scorereader.dynamics import attach


def _staves(count):
    return [dict(x0=10, x1=430, rows=[100 + 120 * k + 10 * n for n in range(5)], system=0, number=k)
            for k in range(count)]


def _bar(*notes):
    return dict(notes=[dict(x=x, onset=t, length=d, voice=1) for x, t, d in notes])


def test_parallel_falls_end_before_the_next_syllable():
    staves = _staves(4)
    for staff in staves:
        staff['lines'] = staff.pop('rows')
        staff['barlines'] = [10, 175, 315, 460, 580]
        staff['x1'] = 580

    def read(tip, voices=4):
        endings = [[(334, 0, 4)], [(334, 0, 2), (400, 2, 2)], [(334, 0, 4)],
                   [(334, 0, 1), (370, 1, 2), (428, 3, 1)]]
        bars = {i: [_bar((32, 0, 4)), _bar((192, 0, 2), (254, 2, 2)), _bar(*notes), _bar((482, 0, 4))]
                for i, notes in enumerate(endings)}
        marks = []
        for i in range(voices):
            y = 75 + 120 * i
            marks.append(dict(staff=i, x=30, x2=tip, y=y, mark='diminuendo'))
            marks.append(dict(staff=i, x=470, y=y, mark='p'))
        result = attach(staves, bars, marks)
        assert [(m['bar'], m['onset']) for m in result if m['mark'] == 'p'] == [(3, 0)] * voices
        return [(m['end_bar'], m['end_onset']) for m in result if m['mark'] == 'diminuendo']

    assert read(420) == [(2, 4)] * 4
    assert read(456) == [(3, 0)] * 4


def test_diminuendo_stops_before_separate_level():
    bars = {0: [_bar((80, 0, 4)), _bar((180, 0, 2), (260, 2, 2))]}
    fall = dict(x=100, x2=202, y=75, mark='diminuendo')
    level = dict(x=250, y=75, mark='p')
    result = attach(_staves(1), bars, [fall, level])
    assert (result[0]['end_bar'], result[0]['end_onset'], result[1]['onset']) == (1, 0, 2)
    fall['x2'] = 226
    assert attach(_staves(1), bars, [fall, level])[0]['end_onset'] == 2


def test_two_soft_attacks_locate_a_level_on_a_whole_note():
    bars = {0: [_bar((80, 0, 4))],
            1: [_bar((80, 0, 2), (175, 2, 2))],
            2: [_bar((80, 0, 2), (183, 2, 2))]}
    levels = [dict(x=x, y=y, mark=mark) for x, y, mark in [(190, 75, 'p'), (187, 195, 'pp'), (188, 315, 'pp')]]
    result = attach(_staves(3), bars, levels)
    assert [(m['mark'], m['onset']) for m in result] == [('p', 2), ('pp', 2), ('pp', 2)]
    assert attach(_staves(3), bars, levels[:2])[0]['onset'] == 0


def test_parallel_eighth_notes_before_a_wide_meter_change():
    staves = _staves(2)
    for staff in staves:
        staff['barlines'] = [215]
    bars = {k: [_bar((80, 0, 0.5), (120, 0.5, 0.5), (160, 1, 0.5), (x, 1.5, 0.5)),
                _bar((300, 0, 1))] for k, x in enumerate((190, 198))}
    marks = [dict(x=80, x2=197, y=y, mark='crescendo') for y in (75, 195)]
    assert [(m['end_bar'], m['end_onset']) for m in attach(staves, bars, marks)] == [(0, 1.5)] * 2
    assert attach(staves, bars, marks[:1])[0]['end_bar'] == 1


def test_diminuendo_after_fortissimo_over_moving_eighths():
    staves = _staves(2)
    bars = {0: [_bar((80, 0, 4)), _bar((360, 0, 4))],
            1: [_bar(*[(80 + 30 * i, i / 2, 0.5) for i in range(8)]), _bar((360, 0, 4))]}
    level = dict(x=77, y=78, mark='ff')
    wedge = dict(x=151, x2=355, y=78, mark='diminuendo')

    def start(parts, notes, markings):
        return next(m['onset'] for m in attach(parts, notes, markings) if m['mark'] == 'diminuendo')

    assert start(staves, bars, [level, wedge]) == 1
    assert start(staves, bars, [level, dict(wedge, x=167)]) == 1.5
    assert start(staves, bars, [level, dict(wedge, x=110)]) == 0
    assert start(staves, bars, [wedge]) == 0
    assert start(staves[:1], {0: bars[0]}, [level, wedge]) == 0


def test_shared_diminuendo_start_in_a_held_note():
    bars = {k: [_bar((80, 0, 1), (130, 1, 1), (170, 2, 2)), _bar((280, 0, 4))] for k in (0, 1)}
    bars[2] = [_bar((80, 0, 4)), _bar((280, 0, 4))]
    marks = [dict(x=119, x2=265, y=y, mark='diminuendo') for y in (75, 195, 315)]
    assert [m['onset'] for m in attach(_staves(3), bars, marks)] == [1, 1, 1]
    assert attach(_staves(3), bars, marks[1:])[-1]['onset'] == 0


def test_level_matches_two_pickups_during_a_rest():
    staves = _staves(3)
    for staff in staves:
        staff['lines'] = staff.pop('rows')
    beat = _bar((70, 0, 2))
    beat['rests'] = [dict(x=190, onset=2, length=1, voice=1)]
    bars = {0: [beat], 1: [_bar((70, 0, 2.5), (220, 2.5, 0.5))],
            2: [_bar((70, 0, 2.5), (221, 2.5, 0.5))]}
    for system, expected in ((0, 2.5), (1, 2)):
        staves[2]['system'] = system
        mark = dict(x=220, y=75, staff=0, mark='mf')
        record, = attach(staves, bars, [mark])
        assert (record['staff'], record['bar'], record['onset']) == (0, 0, expected)
