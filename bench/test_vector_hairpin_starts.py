"""Check hairpin starts against the printed rhythm of each part."""
from bench.test_vector_tips import _bar, _rise, _staves
from scorereader.dynamics import attach


def test_moving_voice_during_a_held_note():
    staves = _staves(2)
    bars = {0: [_bar((40, 0, 2, 1), (175, 2, 1, 1), (245, 3, 1, 1))],
            1: [_bar((40, 0, 1.5, 1), (125, 1.5, 0.5, 1), (175, 2, 2, 1))]}
    mark = _rise(0, 120, 245)
    result, = attach(staves, bars, [mark])
    assert (result['staff'], result['voice'], result['onset'], result['end_onset']) == (0, 1, 1.5, 3)
    staves[1]['system'] = 1
    assert attach(staves, bars, [mark])[0]['onset'] == 2


def test_parallel_wedges_use_the_moving_inner_voice():
    staves = _staves(2)
    bars = {0: [_bar((60, 0, 2, 1), (145, 2, 2, 1), (60, 0, 1, 2), (100, 1, 1, 2), (145, 2, 2, 2))],
            1: [_bar((60, 0, 2, 1), (145, 2, 2, 1))]}
    marks = [dict(_rise(i, 88, 295), mark='diminuendo') for i in range(2)]
    result = attach(staves, bars, marks)
    assert [(p['onset'], p['voice']) for p in result] == [(1, 1), (1, 1)]
    assert attach(staves, bars, marks[1:])[0]['onset'] == 0


def test_moving_part_during_a_rest():
    staves = _staves(2)
    bars = {0: [_bar((50, 0, 2, 1), (125, 2, 1, 1), (175, 3, 1, 1)), _bar((240, 0, 1, 1))],
            1: [_bar((50, 0, 2, 1)), _bar((240, 0, 1, 1))]}
    bars[1][0]['rests'] = [dict(x=125, onset=2, length=2, voice=1)]
    event, = attach(staves, bars, [_rise(1, 174, 240)])
    assert (event['staff'], event['bar'], event['onset'], event['end_bar']) == (1, 0, 3, 1)


def test_upper_wedge_between_eighth_notes():
    bars = {0: [_bar((60, 0, 0.5, 1), (90, 0.5, 0.5, 1), (120, 1, 1, 1), (180, 2, 1, 1))]}
    assert attach(_staves(1), bars, [_rise(0, 74, 180)])[0]['onset'] == 0.5
    assert attach(_staves(1), bars, [_rise(0, 62, 180)])[0]['onset'] == 0


def test_new_syllable_on_the_last_shared_quarter():
    attacks = [(x, t, 1, voice) for t, x in enumerate((40, 80, 120)) for voice in (1, 2)]
    bar = _bar(*attacks)
    bars = {0: [bar, _bar((200, 0, 2, 1), (200, 0, 2, 2))]}
    mark = dict(_rise(0, 94, 200), mark='diminuendo')
    assert attach(_staves(1), bars, [mark])[0]['onset'] == 1
    bar['notes'][-2]['lyric'] = 'ly'
    assert attach(_staves(1), bars, [mark])[0]['onset'] == 2


def test_displaced_lower_notehead_before_shared_eighth_notes():
    notes = [(70, 0, 1, 1), (80, 0, 1, 2)]
    notes.extend((x, t, 0.5, voice) for t, x in ((1, 110), (1.5, 145)) for voice in (1, 2))
    event, = attach(_staves(1), {0: [_bar(*notes)]}, [dict(_rise(0, 92, 145), mark='diminuendo')])
    assert (event['voice'], event['onset'], event['end_onset']) == (1, 1, 1.5)


def test_taper_after_an_eighth_depends_on_the_arrival_note():
    fall = dict(_rise(0, 103, 175), mark='diminuendo')
    for duration, expected in [(1, 0.5), (2, 1)]:
        bar = _bar((60, 0, 0.5, 1), (90, 0.5, 0.5, 1), (120, 1, 1, 1), (175, 2, duration, 1))
        result, = attach(_staves(1), {0: [bar]}, [fall])
        assert result['onset'] == expected
