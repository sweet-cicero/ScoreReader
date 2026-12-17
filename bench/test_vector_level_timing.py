"""Check the timing of printed levels and words in vocal music."""
from bench.test_vector_tips import _bar, _staves
from scorereader.dynamics import attach


def test_word_over_a_held_chord_uses_the_moving_part():
    staves = _staves(2)
    bars = {0: [_bar((80, 0, 2, 1), (160, 2, 2, 1))],
            1: [_bar((80, 0, 1, 1), (120, 1, 1, 1), (160, 2, 2, 1))]}
    word = dict(mark='dim.', x=122, y=165, box=[102, 155, 142, 175])
    result, = attach(staves, bars, [word])
    assert (result['staff'], result['voice'], result['onset']) == (0, 1, 1)
    assert bars[0][0]['notes'][0]['length'] == 2
    staves[1]['system'] = 1
    assert attach(staves, bars, [word])[0]['onset'] == 2


def test_copies_of_a_word_overlap_at_one_notehead():
    bars = {0: [_bar((50, 0, 3, 1), (225, 3, 1, 1))],
            1: [_bar((50, 0, 1, 1), (120, 1, 2, 1), (225, 3, 1, 1))]}
    words = [dict(mark='cresc.', x=x, y=y, box=[x - 22, y - 10, x + 22, y + 10])
             for x, y in [(100, 75), (140, 205)]]
    assert [m['onset'] for m in attach(_staves(2), bars, words)] == [1, 1]
    assert attach(_staves(2), bars, words[:1])[0]['onset'] == 0


def test_short_word_covers_only_the_attack_after_a_half_note():
    bar = _bar((100, 0, 2, 1), (145, 2, 1, 1), (190, 3, 1, 1))
    word = dict(mark='dim.', x=132, y=75, box=[113, 65, 151, 85])
    assert attach(_staves(1), {0: [bar]}, [word])[0]['onset'] == 2


def test_paired_levels_on_one_alto_quarter():
    bars = {0: [_bar((50, 0, 2, 1), (50, 0, 1, 2), (100, 1, 1, 2), (145, 2, 2, 1))],
            1: [_bar((50, 0, 2, 1), (50, 0, 2, 2), (145, 2, 2, 1))]}
    levels = [dict(mark='mp', x=100, y=y) for y in (75, 205)]
    result = attach(_staves(2), bars, levels)
    assert [(m['voice'], m['onset']) for m in result] == [(1, 1), (1, 1)]
    assert attach(_staves(2), bars, levels[:1])[0]['voice'] == 2


def test_levels_above_and_below_the_choir_straddle_a_tenor_note():
    bars = {0: [_bar((50, 0, 4, 1), (50, 0, 2, 2), (140, 2, 2, 2))],
            1: [_bar((50, 0, 3, 1), (200, 3, 1, 1), (50, 0, 4, 2))]}
    levels = [dict(mark='mf', x=185, y=75), dict(mark='mf', x=215, y=295)]
    result = attach(_staves(2), bars, levels)
    assert [(m['voice'], m['onset']) for m in result] == [(1, 3), (1, 3)]


def test_three_parts_move_under_a_sustained_tenor():
    bars = {0: [_bar((60, 0, 2, 1), (60, 0, 2, 2), (155, 2, 1, 1), (155, 2, 1, 2))],
            1: [_bar((60, 0, 3, 1), (60, 0, 2, 2), (155, 2, 1, 2))]}
    level = dict(mark='mf', x=145, y=205)
    result, = attach(_staves(2), bars, [level])
    assert (result['staff'], result['voice'], result['onset']) == (1, 1, 2)


def test_one_level_above_two_matching_sustained_notes():
    bars = {i: [_bar((70, 0, 4, 1), (70, 0, 2, 2), (160, 2, 1, 2), (200, 3, 1, 2))] for i in (0, 1)}
    level = dict(mark='ff', x=145, y=75)
    result, = attach(_staves(2), bars, [level])
    assert (result['voice'], result['onset']) == (1, 2)
    separate = dict(mark='f', x=145, y=205)
    assert [m['voice'] for m in attach(_staves(2), bars, [level, separate])] == [2, 2]


def test_paired_diminuendos_reach_the_last_chord_before_a_rest():
    bars = {i: [_bar((50, 0, 2, 1)), _bar((140, 0, 2, 1), (140, 0, 2, 2))] for i in (0, 1)}
    bars[0][1]['rests'] = [dict(x=240, onset=2, length=2, voice=1)]
    bars[1][1]['notes'].append(dict(x=240, onset=2, length=2, voice=2))
    marks = [dict(mark='diminuendo', x=50, x2=140, y=y) for y in (75, 205)]
    marks.extend(dict(mark='mp', x=195, y=y) for y in (75, 205))
    levels = [m for m in attach(_staves(2), bars, marks) if m['mark'] == 'mp']
    assert [(m['bar'], m['voice'], m['onset']) for m in levels] == [(1, 1, 0), (1, 1, 0)]


def test_repeated_strokes_of_a_double_barline_after_a_shared_chord():
    staves = _staves(1)
    staves[0]['barlines'] = [120, 236, 236.2, 240, 240.2]
    bars = {0: [_bar((40, 0, 4, 1), (40, 0, 2, 2), (90, 2, 2, 2)),
                _bar((150, 0, 4, 1), (150, 0, 4, 2)), _bar((260, 0, 2, 1))]}
    marks = [dict(mark='diminuendo', x=90, x2=165, y=75), dict(mark='pp', x=210, y=75),
             dict(mark='p', x=260, y=75)]
    result = attach(staves, bars, marks)
    assert [(m['mark'], m['bar']) for m in result] == [('diminuendo', 0), ('pp', 1), ('p', 2)]
    staves[0]['barlines'] = [120, 236, 236.2]
    assert next(m for m in attach(staves, bars, marks) if m['mark'] == 'pp')['bar'] == 2


def test_new_word_starts_before_the_barline():
    staves = _staves(1)
    staves[0]['barlines'] = [165]
    pickup = _bar((50, 0, 3, 1), (130, 3, 1, 1), (50, 0, 3, 2), (130, 3, 1, 2))
    following = _bar((190, 0, 2, 1), (190, 0, 2, 2))
    pickup['notes'][0]['lyric'] = 'ends.'
    pickup['notes'][1]['lyric'] = 'Sing'
    following['notes'][0]['lyric'] = 'ing'
    marks = [dict(mark='mp', x=152, y=75)]
    result, = attach(staves, {0: [pickup, following]}, marks)
    assert (result['bar'], result['onset']) == (0, 3)
    pickup['notes'][0]['lyric'] = 'ends'
    assert attach(staves, {0: [pickup, following]}, marks)[0]['bar'] == 1


def test_level_between_the_last_two_syllables_of_a_measured_pickup():
    staves = _staves(1)
    bar = _bar((45, 0, 2, 1), (100, 2, 1, 1), (180, 3, 1, 1))
    for note, word in zip(bar['notes'], ['rest,', 'we', 'sing']):
        note['lyric'] = word
    level = dict(mark='mp', x=141, y=75)
    assert attach(staves, {0: [bar]}, [level])[0]['onset'] == 3
    staves[0]['barlines'] = [230]
    assert attach(staves, {0: [bar]}, [level])[0]['onset'] == 2
