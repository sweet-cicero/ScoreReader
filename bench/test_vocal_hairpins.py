"""Check printed hairpin starts between two vocal attacks."""
from bench.test_vector_tips import _bar, _rise, _staves
from scorereader.dynamics import attach


def _fall(i, start, end):
    return dict(_rise(i, start, end), mark='diminuendo')


def test_moving_part_sets_the_start_during_a_half_note():
    bars = {
        0: [_bar((50, 0, 1, 1), (100, 1, 0.5, 1), (140, 1.5, 0.5, 1), (180, 2, 1, 1), (240, 3, 1, 1))],
        1: [_bar((50, 0, 2, 1), (180, 2, 1, 1), (240, 3, 1, 1))],
    }
    marks = [_fall(i, 140, 240) for i in range(2)]
    assert [m['onset'] for m in attach(_staves(2), bars, marks)] == [1.5, 1.5]
    staves = _staves(2)
    staves[1]['system'] = 1
    assert [m['onset'] for m in attach(staves, bars, marks)] == [1.5, 2]
    assert attach(_staves(2), bars, [marks[1]])[0]['onset'] == 2


def test_crescendo_across_a_meter_change():
    staves = _staves(1)
    staves[0]['barlines'] = [110, 290]
    bars = {0: [_bar((80, 0, 1, 1)), _bar((175, 0, 2, 1), (235, 2, 1, 1))]}
    result, = attach(staves, bars, [_rise(0, 105, 175)])
    assert (result['bar'], result['end_bar'], result['end_onset']) == (0, 1, 0)
    assert attach(staves, bars, [_rise(0, 130, 175)])[0]['bar'] == 1


def test_pickup_between_two_sung_eighths():
    bar = _bar((100, 0, 0.5, 1), (130, 0.5, 0.5, 1))
    bar['notes'][0]['lyric'] = 'ly'
    bar['notes'][1]['lyric'] = 'to'
    bars = {0: [bar, _bar((180, 0, 3, 1))]}
    assert attach(_staves(1), bars, [_fall(0, 114, 180)])[0]['onset'] == 0.5
    assert attach(_staves(1), bars, [_fall(0, 101, 180)])[0]['onset'] == 0


def test_crescendo_over_a_new_syllable_after_a_slur():
    bar = _bar((100, 0, 1, 1), (150, 1, 1, 1), (200, 2, 1, 1))
    bar['notes'][1]['lyric'] = 'ho'
    bar['notes'][2]['lyric'] = 'ly'
    mark = _rise(0, 120, 173)
    result, = attach(_staves(1), {0: [bar]}, [mark])
    assert (result['onset'], result['end_onset']) == (1, 2)
    bar['notes'][1].pop('lyric')
    assert attach(_staves(1), {0: [bar]}, [mark])[0]['onset'] == 0


def test_crescendo_over_two_eighths():
    bar = _bar((100, 0, 1, 1), (150, 1, 0.5, 1), (185, 1.5, 0.5, 1))
    bar['notes'][1]['lyric'] = 'ing'
    result, = attach(_staves(1), {0: [bar]}, [_rise(0, 120, 185)])
    assert (result['onset'], result['end_onset']) == (1, 1.5)


def test_parallel_swells_after_a_printed_level():
    start = [(50, 0, 1, 1), (100, 1, 1, 1), (155, 2, 1, 1)]
    bars = {i: [_bar(*start, (205, 3, 0.5, 1), (240, 3.5, 0.5, 1))] for i in (0, 2)}
    bars[1] = [_bar(*start, (205, 3, 1, 1))]
    marks = []
    for i in range(3):
        marks.extend([dict(mark='pp', x=48, y=75 + 130 * i), _rise(i, 72, 126), _fall(i, 169, 240)])
    result = attach(_staves(3), bars, marks)
    for mark, span in [('crescendo', (1, 2)), ('diminuendo', (2, 3.5))]:
        assert [(m['onset'], m['end_onset']) for m in result if m['mark'] == mark] == [span] * 3


def test_crescendo_on_three_syllables_before_a_half_note():
    bar = _bar((65, 0, 1, 1), (110, 1, 1, 1), (150, 2, 1, 1), (190, 3, 1, 1), (230, 4, 2, 1))
    for n, text in zip(bar['notes'], ['our', 'Pass', 'ov', 'er', 'Christ']):
        n['lyric'] = text
    result, = attach(_staves(1), {0: [bar]}, [_rise(0, 86, 203)])
    assert (result['onset'], result['end_onset']) == (1, 4)
