"""Check shared printed levels across unequal rhythms."""
from bench.test_vector_tips import _bar, _staves
from scorereader.dynamics import attach


def test_word_at_the_attack_of_a_single_moving_voice():
    staves = _staves(4)
    bars = {i: [_bar((80, 0, 4, 1))] for i in range(4)}
    bars[2] = [_bar((80, 0, 2, 1), (124, 2, 2, 1))]
    changes = [dict(staff=i, mark='dim.', x=127, y=75 + i * 130) for i in range(4)]
    assert [m['onset'] for m in attach(staves, bars, changes)] == [2] * 4
    staves[2]['system'] = 1
    assert [m['onset'] for m in attach(staves, bars, changes)] == [0, 0, 2, 0]


def test_level_above_a_sustained_note_before_a_rest():
    staves = _staves(3)
    bars = {0: [_bar((70, 0, 6, 1))]}
    bars[0][0]['rests'] = [dict(x=225, onset=6, length=2, voice=1)]
    for i in (1, 2):
        bars[i] = [_bar((70, 0, 4, 1), (164, 4, 2, 1), (225, 6, 2, 1))]
    levels = [dict(staff=i, mark='pp', x=150, y=75 + i * 130) for i in range(3)]
    assert [m['onset'] for m in attach(staves, bars, levels)] == [4] * 3


def test_clearer_copy_of_a_level_between_attacks():
    staves = _staves(2)
    bars = {i: [_bar((90, 0, 1, 1), (160, 1, 1, 1))] for i in range(2)}
    marks = [dict(mark='f', staff=0, x=143, y=75), dict(mark='f', staff=1, x=119, y=205)]
    assert [m['onset'] for m in attach(staves, bars, marks)] == [1, 1]
    marks[0]['x'] = 102
    marks[1]['x'] = 126
    assert [m['onset'] for m in attach(staves, bars, marks)] == [0, 0]


def test_matching_levels_on_opposite_voices_under_sustained_notes():
    bars = {i: [_bar((50, 0, 2, 2 - i), (105, 1, 2, i + 1), (165, 2, 1, 2 - i))] for i in (0, 1)}
    levels = [dict(staff=0, mark='pp', x=133, y=75), dict(staff=1, mark='pp', x=157, y=205)]
    result = attach(_staves(2), bars, levels)
    assert [(m['voice'], m['onset']) for m in result] == [(2, 2), (1, 2)]
    levels[1]['mark'] = 'mf'
    result = attach(_staves(2), bars, levels)
    assert [(m['voice'], m['onset']) for m in result] == [(1, 1), (1, 2)]


def test_shared_level_after_a_full_bar_of_rests():
    first = dict(notes=[], rests=[dict(x=70, onset=0, length=4, voice=1)])
    chord = _bar((155, 0, 1, 1), (155, 0, 1, 2), (220, 1, 0.5, 1), (220, 1, 0.5, 2))
    mark = dict(mark='mf', x=183, y=75)
    staves = _staves(1)
    staves[0]['barlines'] = [130, 290]
    result, = attach(staves, {0: [first, chord]}, [mark])
    assert (result['bar'], result['onset'], result['voice']) == (1, 0, 1)
    # A level near the second attack still applies to that attack.
    assert attach(staves, {0: [first, chord]}, [dict(mark, x=215)])[0]['onset'] == 1
    # A sounding part in the preceding bar changes the interpretation.
    first['notes'] = _bar((70, 0, 4, 2))['notes']
    assert attach(staves, {0: [first, chord]}, [mark])[0]['onset'] == 1


def test_shared_level_during_a_sustained_soprano_note():
    top = _bar((50, 0, 1, 1), (50, 0, 1, 2), (120, 1, 4, 1), (120, 1, 2, 2), (220, 3, 2, 2))
    lower = _bar((50, 0, 1, 1), (50, 0, 1, 2), (120, 1, 2, 1), (120, 1, 2, 2),
                 (220, 3, 2, 1), (220, 3, 2, 2))
    bars = {0: [top], 1: [lower]}
    mark = dict(mark='mf', x=210, y=75)
    staves = _staves(2)
    result, = attach(staves, bars, [mark])
    assert (result['staff'], result['onset'], result['voice']) == (0, 3, 1)
    assert attach(staves, bars, [dict(mark, y=155)])[0]['voice'] == 2
    staves[1]['system'] = 1
    assert attach(staves, bars, [mark])[0]['voice'] == 2
    staves[1]['system'] = 0
    lower['notes'].pop()
    assert attach(staves, bars, [mark])[0]['voice'] == 2


def test_diminuendo_between_two_shared_piano_levels():
    staves = _staves(3)
    for i, staff in enumerate(staves):
        staff['gap'] = gap = 13 if i == 0 else 10
        staff['lines'] = [100 + 130 * i + gap * j for j in range(5)]
    bars = {i: [_bar((50, 0, 1, 1), (140, 1, 1, 1), (220, 2, 1, 1))] for i in range(3)}
    marks = [dict(mark='f', x=50, y=300), dict(mark='dim.', x=140, y=320), dict(mark='mf', x=220, y=300)]
    events = attach(staves, bars, marks)
    assert [(m['staff'], m['placement'], m['onset']) for m in events] == [(1, 'below', i) for i in range(3)]
    separate, = attach(staves, bars, marks[1:2])
    assert (separate['staff'], separate['placement']) == (2, 'above')
