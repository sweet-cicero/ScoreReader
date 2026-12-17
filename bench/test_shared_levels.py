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
