"""Check printed levels and changes at vocal entries."""
from fractions import Fraction

from bench.test_vector_tips import _bar, _staves
from scorereader.dynamics import attach


def test_level_between_a_quarter_rest_and_an_eighth_note():
    bar = _bar((40, 0, 1, 1), (185, 2, Fraction(1, 2), 1))
    bar['rests'] = [dict(x=92, onset=1, length=1)]
    level, = attach(_staves(1), {0: [bar]}, [dict(x=130, y=75, mark='mf')])
    assert level['onset'] == 2
    bar['notes'].append(dict(x=92, onset=1, length=2, voice=2))
    level, = attach(_staves(1), {0: [bar]}, [dict(x=130, y=75, mark='mf')])
    assert level['onset'] == 1


def test_level_before_an_eighth_rest_after_a_barline():
    staff, = _staves(1)
    staff['barlines'] = [100]
    bar = _bar((172, Fraction(1, 2), 1, 1))
    bar['rests'] = [dict(x=118, onset=0, length=Fraction(1, 2))]
    bars = {0: [_bar((42, 0, 2, 1)), bar]}
    level, = attach([staff], bars, [dict(x=110, y=75, mark='mf')])
    assert (level['bar'], level['onset']) == (1, 0.5)


def test_change_above_two_rests_after_a_barline():
    bar = _bar((226, 3, 1, 1))
    bar['rests'] = [dict(x=110, onset=0, length=2), dict(x=190, onset=2, length=1)]
    bars = {0: [_bar((45, 0, 4, 1)), bar]}
    change, = attach(_staves(1), bars, [dict(x=158, y=75, mark='cresc.')])
    assert (change['bar'], change['onset']) == (1, 3)


def test_gradual_change_after_a_level_above_a_pickup():
    bars = {0: [_bar((55, 0, 1, 1)), _bar((124, 0, 2, 1), (204, 2, 1, 1))]}
    word = dict(x=190, y=75, box=[86, 68, 220, 82], mark='cresc.', text='poco a poco cresc.')
    change, = attach(_staves(1), bars, [word])
    assert (change['bar'], change['onset']) == (0, 0)


def test_level_under_a_chord_tied_across_a_barline():
    staff, = _staves(1)
    staff['barlines'] = [180]
    left, right = _bar((96, 0, 3, 1)), _bar((199, 0, 1, 1))
    left['notes'][0].update(midi=64, tie_start=True)
    right['notes'][0].update(midi=64, tie_stop=True)
    level = dict(mark='fff', x=150, y=170)
    assert attach([staff], {0: [left, right]}, [level])[0]['bar'] == 0
    right['notes'][0]['tie_stop'] = False
    assert attach([staff], {0: [left, right]}, [level])[0]['bar'] == 1


def test_level_above_a_new_syllable_before_a_barline():
    staff, = _staves(1)
    staff['barlines'] = [180]
    bar = _bar((55, 0, 2, 1), (139, 2, 1, 1))
    bar['notes'][1]['lyric'] = 'O'
    bars = {0: [bar, _bar((201, 0, 1, 1))]}
    level, = attach([staff], bars, [dict(mark='f', x=161, y=75)])
    assert (level['bar'], level['onset']) == (0, 2)


def test_level_after_a_phrase_ending_on_a_dotted_half():
    bar = _bar((80, 0, 3, 1), (195, 3, 1, 1))
    bar['notes'][0]['lyric'] = 'thee:'
    bar['notes'][1]['lyric'] = 'Re'
    level, = attach(_staves(1), {0: [bar]}, [dict(mark='p', x=122, y=75)])
    assert level['onset'] == 3
