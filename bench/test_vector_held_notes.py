"""Check printed fermatas, ison cues, and voices that share one rhythm."""
from fractions import Fraction

from scorereader import markings, vector


def _event(x, pitch, stem, *, lyric=None, whole=False, breve=False, voice=1):
    return dict(x=x, place=pitch, stem_x=stem, voice=voice, length=8 if breve else 4 if whole else 1,
                head=dict(hollow=whole or breve, whole=whole or breve, breve=breve, lyric=lyric))


def test_timed_rest_during_a_lower_whole_note():
    def read(duration):
        bar = [[_event(70, 4, 73), _event(70, -2, None, whole=True, voice=2)],
               [_event(115, 3, 118)], [_event(145, 4, 148)]]
        vector._rest_during_hold(bar, {92: duration}, 5)
        return [(n['voice'], n['length']) for col in bar for n in col if n.get('rest')]

    assert read(1) == [(1, 1)]
    assert read(Fraction(1, 2)) == []


def test_two_rests_complete_the_two_parts_at_different_positions():
    def read(end):
        first = dict(_event(70, 3, 73), length=Fraction(1, 2))
        held = dict(_event(70, -1, 67, voice=2), length=2)
        bar = [[first, held], [_event(120, 2, 123)], [_event(155, 3, 158)], [_event(185, 4, 188)]]
        vector._rest_during_hold(bar, {93: Fraction(1, 2), end: 2}, 5)
        return [(n['voice'], n['length']) for col in bar for n in col if n.get('rest')]

    assert read(155) == [(1, Fraction(1, 2)), (2, 2)]
    assert read(141) == []


def test_lower_half_rest_has_an_upper_whole_rest_in_the_same_measure():
    assert vector._below_whole_rest(70, 6, [50, 132], [(105, 1)])
    assert not vector._below_whole_rest(70, 6, [88], [(105, 1)])
    assert not vector._below_whole_rest(70, 6, [], [(105, 2)])
    assert not vector._below_whole_rest(70, 6, [], [(175, 1)])
    bar = {'notes': [dict(x=x, voice=2, onset=q, length=1) for x, q in [(113, 0), (129, 1)]]}
    assert not vector._leading_rest(bar, 2, {70: 2}, [], 6, [87])
    assert vector._leading_rest(bar, 2, {70: 2}, [], 6, [71])
    assert [n['onset'] for n in bar['notes']] == [2, 3]


def test_recited_halves_retain_their_shape_and_duration_beside_a_whole_note():
    def read(x, stem):
        half = dict(_event(x, 3, None), length=4, head={'hollow': True, 'whole': False})
        bar = [[_event(50, 1, None, whole=True)], [_event(90, 2, stem)], [half]]
        vector._recited_halves(bar, 5)
        return [column[0]['length'] for column in bar]

    assert read(120, None) == [4, 1, 2]
    assert read(120, 93) == [4, 1, 4]
    assert read(95, None) == [4, 1, 4]


def test_half_rest_between_a_shared_half_and_the_next_phrase():
    def read(x, duplicate=True):
        first = dict(_event(80, -5, 83), onset=0, length=2)
        bar = [first, dict(_event(140, -1, 143), onset=2), dict(_event(165, 0, 168), onset=3)]
        if duplicate:
            bar.insert(1, dict(first, voice=2))
        rests = vector._melody_rests(bar, [65, 185], {}, {x: 2}, 5)
        return [r['onset'] for r in rests], bar[-1]['onset']

    assert read(110) == ([2], 5)
    assert read(85) == ([], 3)
    assert read(110, False) == ([], 3)


def test_open_chord_head_interrupts_a_shared_upward_stem():
    def read(x, high=True):
        half = dict(staff=0, hollow=True, whole=False, place=3, cy=75, y0=72.5, gap=5, x1=83)
        heads = [half]
        if high:
            heads.append(dict(half, place=5, cy=70, y0=67.5))
        stem = dict(x=83, top=56, bottom=69.6)
        vector._join_half_stems(heads, [stem, dict(x=x, top=72.6, bottom=74.6)])
        return stem['bottom']

    assert read(83) == 74.6
    assert read(84) == 69.6
    assert read(83, False) == 69.6


def test_short_stems_in_the_middle_of_three_voices():
    def read(end):
        upper = _event(80, 4, 83)
        middle = _event(80, 0, None, voice=2)
        middle['head'].update(x0=77, cy=80)
        lower = _event(82, -4, 79, voice=2)
        other = _event(95, 1, None)
        other['head'].update(x0=92, cy=77.5)
        bar = [[upper, middle], [lower], [other]]
        shapes = [dict(points=[(77, 86), (end, 83.5), (end, 86), (77, 88.5)])]
        stems = [dict(x=77, top=80.5, bottom=87), dict(x=92, top=78, bottom=84.5)]
        vector._inner_eighths(bar, shapes, 5, stems)
        return len(bar), middle['voice'], other['length']

    assert read(92) == (2, 3, .5)
    assert read(90) == (3, 2, 1)


def test_lower_quarter_finishes_with_the_second_upper_half():
    def read(stem, length):
        top = dict(_event(80, -2, 83), length=3)
        low = dict(_event(80, -4, 77, voice=2), length=3)
        for e in (top, low):
            e['head'].update(dot=True, hollow=True)
        second = dict(_event(110, -3, 113), length=2)
        last = dict(_event(125, -5, stem, voice=2), length=length)
        vector._shared_dot([[[top, low], [second], [last]]], {id(n['head']): [55] for n in (top, low)})
        return top['length'], low['length']

    assert read(122, 1) == (2, 3)
    assert read(128, 1) == (3, 3)
    assert read(122, 2) == (3, 3)


def test_short_stem_near_a_ledger_line():
    head = dict(hollow=True, whole=False, gap=6, x0=60, x1=68, place=-8, cy=100)
    down = dict(x=60.4, top=101, bottom=109)
    up = dict(x=67.6, top=91, bottom=99)
    assert vector._short_half_stem(head, down)
    assert vector._short_half_stem(dict(head, place=7), up)
    for changed in (dict(head, whole=True), dict(head, hollow=False), dict(head, place=-4)):
        assert not vector._short_half_stem(changed, down)
    for stroke in (dict(down, bottom=106), dict(down, top=97), dict(down, x=68)):
        assert not vector._short_half_stem(head, stroke)


def test_slashed_half_before_a_chant():
    def note(x, size, hollow, whole):
        return dict(cx=x, cy=105, staff=0, gap=5, encore=True, small=size, hollow=hollow, whole=whole,
                    stems=[] if whole else [dict(x=x + 2, end=92, direction='up')])

    drone = note(62, 14, True, True)
    cue = note(74, 14, True, False)
    first = note(86, 20, False, False)
    slashes = dict(kind='pitch strokes', x=72, wide=6, y=100)
    notes = [drone, cue, first]
    assert list(vector._encore_pitch_cues(notes, [slashes], {0: []})) == [cue]
    assert not list(vector._encore_pitch_cues(notes, [], {0: []}))
    assert not list(vector._encore_pitch_cues(notes[1:], [slashes], {0: []}))
    assert not list(vector._encore_pitch_cues(notes, [slashes], {0: [82]}))
    later = dict(first, cx=93)
    assert not list(vector._encore_pitch_cues([drone, cue, later], [slashes], {0: []}))
    later['local_signs'] = [dict(kind='flat')]
    assert list(vector._encore_pitch_cues([drone, cue, later], [slashes], {0: []})) == [cue]
    assert not list(vector._encore_pitch_cues([drone, cue, later], [slashes], {0: [83]}))
    cue['small'] = 20
    assert not list(vector._encore_pitch_cues(notes, [slashes], {0: []}))


def test_small_flag_uses_its_own_stem_beside_a_beam():
    small = dict(staff=0, small=12, x1=96.2, cy=110, gap=5, hollow=False)
    melody = dict(small, small=20, x1=94.4)
    flag = dict(x=96, y=102.5, size=12, kind='flag up 2')
    beam = dict(x=94.4, top=98, bottom=112)
    stem = dict(x=96.2, top=99.5, bottom=109.6)
    notes = [small, melody]
    anchors = {}
    assert not vector._grace_stems(notes, [flag], [beam], anchors, {0: 20})
    assert not vector._grace_stems(notes, [flag], [beam, stem], anchors, {0: 12})
    assert not anchors
    assert vector._grace_stems(notes, [flag], [beam, stem], anchors, {0: 20}) == {id(stem): small}
    assert anchors == {id(flag): small}


def test_one_syllable_for_two_whole_notes_in_unison():
    first = _event(80, -4, None, whole=True, lyric='man.')
    second = _event(91, -4, None, whole=True)
    plan = [[[first], [second]]]
    marks, = vector._drones(plan, [], 5)
    assert plan == [[[first]]]
    assert marks == [dict(second, x=first['x'])]
    second['head']['lyric'] = 'O'
    plan = [[[first], [second]]]
    assert vector._drones(plan, [], 5) == [[]]
    assert len(plan[0]) == 2


def test_octave_ison_one_step_below_the_melody_after_a_unison():
    first = _event(60, -4, 63, lyric='O')
    unison = [first, dict(first, stem_x=57, voice=2)]
    note = _event(84, -1, 87, lyric='let')
    high = _event(94, -2, None, breve=True)
    low = _event(93, -9, None, breve=True)
    following = _event(116, -1, 119)
    plan = [[unison, [note], [high, low], [following]]]
    marks, = vector._drones(plan, [], 5)
    assert marks[-1] == dict(low, x=84, second_ison=high)
    assert plan == [[unison, [note], [following]]]
    high['head']['lyric'] = 'word'
    plan = [[unison, [note], [high, low], [following]]]
    vector._drones(plan, [], 5)
    assert high in plan[0][2]


def test_octave_ison_below_the_opening_note():
    note = _event(80, -1, 83, lyric='O')
    high = _event(89, -2, None, breve=True)
    low = _event(89, -9, None, breve=True)
    following = _event(101, 0, 104, lyric='Ho-')
    plan = [[[note], [high, low], [following]]]
    assert vector._drones(plan, [], 5) == [[dict(low, x=80)]]
    assert plan == [[[note], [following]]]
    high['head']['lyric'] = 'word'
    plan = [[[note], [high, low], [following]]]
    vector._drones(plan, [], 5)
    assert high in plan[0][1]


def test_dot_moves_a_pair_of_breves_away_from_the_first_note():
    first = _event(80, -2, 83, lyric='Lord')
    first['head']['dot'] = True
    first['length'] = Fraction(3, 2)
    high = _event(94, -2, None, breve=True)
    low = _event(94, -9, None, breve=True)
    following = _event(116, -3, 119)
    plan = [[[first], [high, low], [following]]]
    assert vector._drones(plan, [], 5) == [[dict(low, x=80)]]
    assert plan == [[[first], [following]]]


def test_breve_after_the_same_pitch():
    first = _event(80, -4, 83, lyric='Al')
    lower = _event(80, -9, None, breve=True)
    extra = _event(89, -4, None, breve=True)
    following = [_event(x, -1, x + 3) for x in (109, 138, 168)]
    melody = [[first], *[[n] for n in following]]
    plan = [[[first], [extra], *melody[1:]]]
    assert vector._drones(plan, [], 5) == [[dict(extra, x=80)]]
    assert plan == [melody]
    plan = [[[first, lower], [extra], *melody[1:]]]
    assert vector._drones(plan, [], 5) == [[dict(lower, second_ison=extra)]]
    assert plan == [melody]
    for other in (dict(extra, x=94), dict(extra, place=-3),
                  dict(extra, head=dict(extra['head'], lyrics_all=[(2, 'O', 'single')]))):
        plan = [[[first], [other], [_event(128, -2, 131)]]]
        assert vector._drones(plan, [], 5) == [[]]


def test_verse_numbers_under_the_ison():
    low = _event(65, -6, None, breve=True, lyric='1.')
    low['head']['lyrics_all'] = [(1, '1.', 'single'), (2, '2.', 'single')]
    note = _event(78, -4, 81, lyric='Re')
    note['head']['lyrics_all'] = [(1, 'Re', 'begin'), (2, 'When', 'single')]
    plan = [[[low], [note]]]
    assert vector._drones(plan, [], 5) == [[low]]
    assert plan == [[[note]]]
    assert note['head']['lyric'] == '1. Re'
    assert note['head']['lyrics_all'] == [(1, '1. Re', 'begin'), (2, '2. When', 'single')]
    low['head']['lyrics_all'][1] = (2, 'The', 'single')
    assert vector._drones([[[low], [note]]], [], 5) == [[]]


def test_ison_in_the_second_verse_with_unison_stems():
    first = _event(80, -1, 83)
    first['head']['lyrics_all'] = [(2, 'O', 'single')]
    high = _event(89, -2, None, breve=True)
    low = _event(89, -9, None, breve=True)
    later = _event(169, -2, None, breve=True)
    unisons = [[_event(x, -4, x + 3), _event(x, -4, x - 3, voice=2)] for x in (120, 140)]
    note = _event(160, -2, 163)
    plan = [[[first], [high, low], [_event(108, 0, 111)], *unisons, [note, later]]]
    assert vector._drones(plan, [], 5) == [[dict(low, x=80), dict(later, x=160)]]
    assert plan[0][-1] == [note]
    assert plan[0][2:4] == unisons


def test_held_breve_ends_when_the_two_voices_share_a_notehead():
    first = _event(80, -4, 83, lyric='We')
    lower = _event(80, -9, None, breve=True)
    following = _event(142, -2, 145)
    cue = _event(150, -2, None, breve=True)
    pairs = []
    for x in (100, 120):
        note = _event(x, -3, x + 3)
        pairs.append([note, dict(note, voice=2, stem_x=x - 3)])
    plan = [[[first, lower], *pairs, [following, cue]]]
    assert vector._drones(plan, [], 5) == [[lower, dict(x=100, stop_ison=True), dict(cue, x=142)]]
    assert plan == [[[first], *pairs, [following]]]


def test_pair_of_holds_on_release_notes():
    def note(x, size, hollow=False):
        return dict(staff=0, cx=x, cy=100, small=size, hollow=hollow, stems=[{}], gap=6)

    heads = [note(80, 24, True), note(100, 16), note(114, 16)]
    holds = [dict(mark='fermata', x=x, y=y) for x, y in [(80, 116), (100, 80), (114, 80)]]
    assert vector._release_graces(heads, [[122]], {0: 24}, holds) == {id(h) for h in heads[1:]}
    assert not vector._release_graces(heads, [[122]], {0: 24}, holds[:-1])
    assert not vector._release_graces(heads, [[92, 122]], {0: 24}, holds)
    heads[2]['small'] = 24
    assert not vector._release_graces(heads, [[122]], {0: 24}, holds)


def test_held_rest_under_an_upper_ledger_note():
    notes = [dict(onset=0, length=1, voice=1, place=6, x=100), dict(onset=1, length=1, voice=2, place=4, x=125)]
    rests = vector._held_rests(notes, [], {101: Fraction(1)}, 6)
    assert rests == [dict(x=101, onset=0, voice=2, length=1)]
    mark = dict(mark='fermata', x=99.8, fermata_inverted=True)
    _, held = markings._target([dict(notes=notes, rests=rests)], mark, 'below', 6)
    assert held is rests[0]
    notes[1]['onset'] = 0
    assert not vector._held_rests(notes, [], {101: Fraction(1)}, 6)


def test_single_printed_hold_over_a_moving_voice():
    bars = [dict(notes=[dict(x=100, voice=1, onset=0, length=2),
                        dict(x=100, voice=2, onset=0, length=1),
                        dict(x=130, voice=2, onset=1, length=1)])]
    staff = dict(x0=20, x1=180, lines=[80, 86, 92, 98, 104], gap=6)
    top = dict(mark='fermata', x=130, y=70)
    bottom = dict(mark='fermata', x=130, y=116, fermata_inverted=True)
    single, = markings.attach([staff], {0: bars}, [top])
    assert single['voice'] == 2 and single['onset'] == 1
    pair = markings.attach([staff], {0: bars}, [top, bottom])
    assert [(m['voice'], m['onset']) for m in pair] == [(1, 0), (2, 1)]


def test_one_stem_per_chord():
    chord = [_event(80, 2, 77), _event(80, 4, 77)]
    bar = [chord, [_event(112, -2, None, whole=True)]]
    assert vector._single_rhythm(bar, [145], 6)
    assert not vector._single_rhythm(bar, [81], 6)
    assert not vector._single_rhythm(bar, [96], 6)
    assert not vector._single_rhythm(bar, [50], 6)
    assert vector._single_rhythm(bar, [50], 6, [70])
    chord[0]['head']['tie_stop'] = True
    assert not vector._single_rhythm(bar, [], 6)
    chord[0]['head']['tie_stop'] = False
    chord[1]['stem_x'] = 83
    assert not vector._single_rhythm(bar, [], 6)


def test_whole_chord_in_one_line():
    a = [_event(80, pitch, 77) for pitch in (1, 4)]
    b = [_event(112, pitch, None, whole=True) for pitch in (0, 3)]
    c = [_event(144, pitch, 141) for pitch in (1, 3)]
    plan = [[a], [b], [c]]
    single = [vector._single_rhythm(bar, [], 6) for bar in plan]
    assert vector._whole_chord_in_line(plan, single)
    assert not vector._whole_chord_in_line([[a], [b], [c]], [False, False, True])
    assert not vector._whole_chord_in_line([[b], [a], [c]], [False, True, True])
    b[0]['head']['tie_stop'] = True
    assert not vector._whole_chord_in_line(plan, single)


def test_unison_label_covers_only_the_first_note_after_the_refrain():
    first, second = _event(96, -6, 99), _event(134, -4, 137)
    bar = [[first], [second]]
    word = dict(text='Un.', x0=94, x1=114)
    cue = vector._ison_pitch(word, 'G', [], bar)
    assert cue['unison'] and cue['x'] == first['x']
    assert vector._ison_pitch(dict(word, x0=98), 'G', [], bar)['x'] == 106
    assert vector._ison_pitch(dict(word, text='E'), 'G', [], bar)['x'] == 104
    second['x'] = 111
    assert vector._ison_pitch(word, 'G', [], bar)['x'] == 104
    assert vector._ison_pitch(word, 'G', [], [])['x'] == 104


def test_ison_letter_at_the_last_note_of_the_pickup():
    first, second = _event(110, -2, 113), _event(147, -2, 150)
    plan = [[[first]], [[second]]]

    def target(x, edge=138, letter=True):
        cue = dict(x=x, head={'ison_y': 73} if letter else {})
        return vector._ison_bar(cue, plan, [edge, 231], 5)

    assert target(113.3) == 0
    assert target(113.3, letter=False) == 1
    assert target(113.3, edge=112) == 1
    assert target(131) == 1
    assert target(145) == 1
    second['x'] = 120
    assert target(113.3) == 1


def test_small_whole_note_before_the_last_sung_whole_note():
    for merged in (False, True):
        for attached in (False, True):
            cue = _event(120, 1, None, whole=True)
            sung = _event(139, 1, None, whole=True)
            cue['head']['small'], sung['head']['small'] = 16.8, 24
            text = (cue if attached else sung)['head']
            text.update(lyric='day', lyrics_all=[(1, 'day', 'single')])
            stem = _event(110, 1, 113, lyric='the')
            unison = [stem, dict(stem, stem_x=107, voice=2)]
            bar = [unison + [cue, sung]] if merged else [unison, [cue], [sung]]
            marks, = vector._drones([bar], [], 6)
            assert bar == [unison, [sung]]
            assert sung['head']['lyrics_all'] == [(1, 'day', 'single')]
            assert sung['head']['lyric'] == 'day'
            assert len(marks) == 1 and marks[0]['head'] is cue['head']
            assert not cue['head'].get('lyric')


def test_keep_separate_words_and_full_size_whole_notes():
    for size, text in ((16.8, 'new'), (24, None)):
        first = _event(120, -1, None, whole=True, lyric=text)
        second = _event(140, -1, None, whole=True, lyric='day')
        first['head']['small'], second['head']['small'] = size, 24
        plan = [[[first], [second]]]
        assert vector._drones(plan, [], 6) == [[]]
        assert plan == [[[first], [second]]]


def test_small_whole_note_ends_at_the_next_written_unison():
    cue = _event(81, -1, None, whole=True, lyric='rest')
    sung = _event(90, -1, None, whole=True, voice=2)
    cue['head']['small'], sung['head']['small'] = 16.8, 24
    note = _event(120, -2, 123)
    unison = [note, dict(note, stem_x=117, voice=2)]
    plan = [[[cue, sung], unison]]
    marks, = vector._drones(plan, [], 6)
    assert plan == [[[sung], unison]]
    assert sung['voice'] == 1 and sung['head']['lyric'] == 'rest'
    assert marks == [cue, dict(x=120, stop_ison=True)]


def test_small_whole_note_beside_the_preceding_stem():
    previous = _event(80, -2, 83)
    cue = _event(87, -3, None, whole=True, voice=2)
    sung = _event(104, -3, None, whole=True, lyric='day')
    cue['head']['small'], sung['head']['small'] = 16.8, 24
    plan = [[[previous, cue], [sung]]]
    marks, = vector._drones(plan, [], 6)
    assert plan == [[[previous], [sung]]]
    assert marks == [dict(cue, x=104)]
