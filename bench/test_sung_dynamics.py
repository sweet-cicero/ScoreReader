"""Check the timing and voice of dynamics over sung phrases."""
from bench.test_vector_tips import _bar, _rise, _staves
from scorereader.dynamics import attach


def test_change_above_the_sustained_voice():
    notes = [(60, 0, 4, 1), (60, 0, 2, 2), (140, 2, 1, 2), (200, 3, 1, 2)]
    rise = _rise(0, 137, 202)
    for mark in [rise, dict(mark='dim.', x=137, y=75)]:
        bar = _bar(*notes)
        event, = attach(_staves(1), {0: [bar]}, [mark])
        assert (event['voice'], event['onset']) == (1, 2)
        assert bar['dynamics'][0]['voice'] == 1
    for mark in [dict(rise, y=165), dict(mark='mf', x=137, y=75)]:
        event, = attach(_staves(1), {0: [_bar(*notes)]}, [mark])
        assert event['voice'] == 2
    bar = _bar(*notes)
    bar['notes'][0]['tie_stop'] = True
    event, = attach(_staves(1), {0: [bar]}, [rise])
    assert event['voice'] == 2


def test_level_before_a_sung_downbeat():
    staves = _staves(1)
    staves[0]['barlines'] = [160]
    pickup = _bar((65, 0, 1, 1), (65, 0, 2, 2), (130, 1, 1, 1))
    pickup['notes'][0]['lyric'] = 'sing'
    entry = _bar((180, 0, 4, 1), (180, 0, 4, 2))
    entry['notes'][0]['lyric'] = 'now'
    for x, bar in [(136, 1), (122, 0)]:
        event, = attach(staves, {0: [pickup, entry]}, [dict(mark='mf', x=x, y=165)])
        assert event['bar'] == bar
    pickup['notes'][2]['lyric'] = 'out'
    event, = attach(staves, {0: [pickup, entry]}, [dict(mark='mf', x=136, y=165)])
    assert event['bar'] == 0


def test_level_before_a_held_syllable():
    bar = _bar((65, 0, 1, 1), (115, 1, 1, 1), (150, 2, 2, 1), (150, 2, 2, 2))
    bar['notes'][0]['lyric'] = 'sing'
    bar['notes'][2]['lyric'] = 'now'
    event, = attach(_staves(1), {0: [bar]}, [dict(mark='mf', x=126, y=165)])
    assert event['onset'] == 2


def test_abbreviation_starts_at_downbeat_before_a_long_note():
    bar = _bar((90, 0, 1, 1), (116, 1, 2, 1), (175, 3, 1, 1))
    mark = dict(mark='cresc.', x=112, y=165, box=[89, 159, 135, 171])
    event, = attach(_staves(1), {0: [bar]}, [mark])
    assert event['onset'] == 0
