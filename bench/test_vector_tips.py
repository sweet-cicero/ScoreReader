"""Check the endpoints of printed hairpins in vocal scores."""
from scorereader.dynamics import attach


def _staves(n):
    return [dict(x0=10, x1=300, lines=[100 + 130 * i + 10 * j for j in range(5)],
                 system=0, number=i) for i in range(n)]


def _bar(*notes):
    return dict(notes=[dict(x=x, onset=t, length=d, voice=v) for x, t, d, v in notes])


def _rise(i, start, stop):
    return dict(mark='crescendo', staff=i, x=start, x2=stop, y=75 + 130 * i)


def test_crescendo_under_a_held_voice_with_a_separate_upper_wedge():
    staff, = _staves(1)
    staff.update(x1=335, barlines=[10, 162, 330])
    first = _bar((32, 0, 3, 2), (32, 0, 1, 1), (78, 1, 1, 1), (122, 2, 1, 1))
    second = _bar((184, 0, 3, 1), (184, 0, 1, 2), (229, 1, 1, 2), (275, 2, 1, 2))
    lower = dict(mark='crescendo', x=68, x2=144, y=164, staff=0)
    upper = dict(mark='diminuendo', x=86, x2=164, y=76, staff=0)
    result = attach([staff], {0: [first, second]}, [lower, upper])
    mark = next(m for m in result if m['mark'] == 'crescendo')
    assert (mark['voice'], mark['onset'], mark['end_bar'], mark['end_onset']) == (2, 1, 0, 3)


def test_crescendo_inside_a_held_note_before_a_change_in_rhythm():
    staff, = _staves(1)
    staff.update(x1=335, barlines=[10, 162, 330])

    def read(start=58, tip=146, tied=False, level=False):
        chord = _bar((32, 0, 3, 1), (32, 0, 3, 2))
        following = _bar((184, 0, 1, 1), (229, 1, 1, 1), (275, 2, 1, 1),
                         (184, 0, 2, 2), (275, 2, 1, 2))
        following['notes'][0]['tie_stop'] = tied
        marks = [_rise(0, start, tip)]
        if level:
            marks.append(dict(mark='f', staff=0, x=181, y=75))
        event = attach([staff], {0: [chord, following]}, marks)[0]
        return event['end_bar'], event['end_onset']

    assert read() == (0, 3)
    assert read(start=32) == (1, 0)
    assert read(tip=165) == (1, 0)
    assert read(tied=True) == (1, 0)
    assert read(level=True) == (1, 0)


def test_crescendo_across_the_barline_before_a_split_rhythm():
    staff, = _staves(1)
    staff.update(barlines=[10, 154, 310, 480], x1=480)

    def read(tip=294, lower=2):
        start = _bar(*[(x, t, 2, v) for v in (1, 2) for t, x in [(0, 40), (2, 98)]])
        held = _bar(*[(x, t, d, v) for v in (1, 2) for t, x, d in [(0, 176, 2), (2, 237, 1), (3, 277, 1)]])
        split = _bar((330, 0, 1, 1), (330, 0, lower, 2), (370, 1, 1, 1))
        event, = attach([staff], {0: [start, held, split]}, [_rise(0, 119, tip)])
        return event['bar'], event['onset'], event['end_bar'], event['end_onset']

    assert read() == (0, 2, 1, 4)
    assert read(lower=1) == (0, 2, 2, 0)
    assert read(tip=312) == (0, 2, 2, 0)


def test_crescendo_before_a_change_of_voice_rhythm():
    staff, = _staves(1)
    staff['barlines'] = [10, 160, 299]

    def read(lower=2, tied=False, tip=148, short=False):
        upper = [(40, 0, 2, 1), (89, 2, 1, 1), (120, 3, 1, 1)]
        first = _bar(*upper, (40, 0, 3, 2), (120, 3, 0.5 if short else 1, 2))
        after = _bar((188, 0, 2, 1))
        if lower:
            after['notes'].append(dict(x=188, onset=0, length=lower, voice=2, tie_stop=tied))
        mark = dict(mark='crescendo', x=89, x2=tip, y=76, staff=0)
        event, = attach([staff], {0: [first, after]}, [mark])
        return event['end_bar'], event['end_onset']

    assert read(3) == (0, 4)
    assert read(0) == (0, 4)
    assert read(tied=True) == (0, 4)
    assert read() == (1, 0)
    assert read(0.5) == (1, 0)
    assert read(3, short=True) == (1, 0)
    assert read(3, tip=168) == (1, 0)


def test_interior_start_on_a_held_chord_is_not_a_voice_change():
    from fractions import Fraction

    from scorereader.dynamics import _Anchor, _vector_tips

    staves = _staves(2)
    downbeat = _Anchor(1, Fraction(0), 1, 204, Fraction(1))
    chord = _Anchor(0, Fraction(0), 1, 59, Fraction(3))
    first = _Anchor(0, Fraction(1), 1, 109, Fraction(2))
    release = _Anchor(0, Fraction(3), 1, 184, Fraction(0))
    marks = [(0, _rise(0, 109, 184), first, release, 'above', 10),
             (1, _rise(1, 104, 176), first, downbeat, 'above', 10)]
    _vector_tips(marks, staves, {0: [chord, downbeat], 1: [first, downbeat]})
    assert marks[0][3] == release


def test_swell_in_the_measure_before_the_final_chord():
    staff, = _staves(1)
    staff.update(x1=526, barlines=[10, 248, 524])

    def read(tip=243, target=False, chord_length=4):
        held = _bar((42, 0, 1, 1), (42, 0, 2, 2), (115, 1, 1, 1),
                    (180, 2, 2, 1), (180, 2, 2, 2))
        after = _bar((290, 0, chord_length, 1), (290, 0, chord_length, 2))
        marks = [dict(staff=0, mark='crescendo', y=166, x=12, x2=103),
                 dict(staff=0, mark='diminuendo', y=166, x=148, x2=tip)]
        if target:
            marks.append(dict(staff=0, mark='p', y=164, x=282))
        result = attach([staff], {0: [held, after]}, marks)
        fall = next(m for m in result if m['mark'] == 'diminuendo')
        return fall['end_bar'], fall['end_onset']

    assert read() == (0, 4)
    assert read(target=True) == (1, 0)
    assert read(tip=256) == (1, 0)
    assert read(chord_length=2) == (1, 0)


def test_diminuendo_after_forte_ends_before_the_barline():
    staff, = _staves(1)
    staff['barlines'] = [10, 128, 292]

    def read(tip, start=True, target=False):
        bars = {0: [_bar((35, 0, 2, 1), (79, 2, 2, 1)), _bar((162, 0, 4, 1))]}
        marks = [dict(mark='diminuendo', x=49, x2=tip, y=75, staff=0)]
        if start:
            marks.append(dict(mark='f', x=23, y=75, staff=0))
        if target:
            marks.append(dict(mark='p', x=157, y=75, staff=0))
        fall = next(m for m in attach([staff], bars, marks) if m['mark'] == 'diminuendo')
        return fall['end_bar'], fall['end_onset']

    assert read(117) == (0, 4)
    assert read(117, target=True) == (1, 0)
    assert read(117, start=False) == (1, 0)
    assert read(140) == (1, 0)


def test_release_before_a_second_rest():
    staves = _staves(2)
    for staff in staves:
        staff['barlines'] = [20, 190, 282]
    lead = [_bar((45, 0, 2, 1), (128, 2, 1, 1), (165, 3, 1, 1)), _bar((228, 0, 4, 1))]
    lower = [dict(notes=[], rests=[dict(x=104, onset=0, length=4, voice=1)]),
             dict(notes=[dict(x=253, onset=2, length=2, voice=1)], rests=[dict(x=223, onset=0, length=2, voice=1)])]

    def read(tip):
        bars = {0: lead, 1: lower}
        mark = dict(mark='diminuendo', x=128, x2=tip, y=298, staff=1)
        event, = attach(staves, bars, [mark])
        return event['onset'], event['end_bar'], event['end_onset']

    assert read(185) == (2, 0, 4)
    assert read(200) == (2, 1, 0)


def test_parallel_hairpins_over_dotted_whole_notes():
    bars = {i: [_bar((100, 0, 6, 1))] for i in range(3)}
    bars[3] = [_bar((100, 0, 2, 1), (160, 2, 2, 1), (201, 4, 2, 1))]
    rises = [_rise(i, 85, 200) for i in range(4)]
    result = attach(_staves(4), bars, rises)
    assert [m['end_onset'] for m in result] == [4] * 4
    alone = _staves(4)
    alone[3]['system'] = 1
    assert [m['end_onset'] for m in attach(alone, bars, rises)] == [6, 6, 6, 4]


def test_long_fall_to_a_level_below_a_single_held_chord():
    def read(level=True, lower=0, edge=255):
        staff, = _staves(1)
        staff.update(x1=350, barlines=[10, 95, 175, edge, 350])
        bars = [_bar((30, 0, 2, 1), (70, 2, 1, 1)), _bar((110, 0, 2, 1), (150, 2, 1, 1)),
                _bar((190, 0, 3, 1)), _bar((270, 0, 3, 1))]
        if lower:
            bars[2]['notes'].append(dict(x=190, onset=0, length=lower, voice=2))
        marks = [dict(mark='diminuendo', x=35, x2=232, y=75, staff=0)]
        if level:
            marks.append(dict(mark='mf', x=219, y=167, staff=0))
        taper = next(m for m in attach([staff], {0: bars}, marks) if m['mark'] == 'diminuendo')
        return taper['end_bar'], taper['end_onset']

    assert read() == (2, 0)
    assert read(False) == (3, 0)
    assert read(lower=3) == (2, 0)
    assert read(lower=2) == (3, 0)
    assert read(edge=236) == (3, 0)


def test_parallel_eighth_before_a_shared_quarter():
    normal = [(70, 0, 1, 1), (120, 1, 1, 1), (180, 2, 1, 1), (230, 3, 1, 1)]
    bars = {i: [_bar(*normal)] for i in range(4)}
    bars[2] = [_bar(normal[0], (120, 1, 0.5, 1), (155, 1.5, 0.5, 1), *normal[2:])]
    rises = [_rise(i, 70, 166) for i in range(4)]
    assert [m['end_onset'] for m in attach(_staves(4), bars, rises)] == [2] * 4
    assert attach(_staves(4), bars, [rises[2]])[0]['end_onset'] == 1.5


def test_final_eighth_releases_at_the_margin():
    bars = {0: [_bar((80, 0, 3, 1), (220, 3, 0.5, 1), (265, 3.5, 0.5, 1))]}
    assert attach(_staves(1), bars, [_rise(0, 80, 282)])[0]['end_onset'] == 4
    assert attach(_staves(1), bars, [_rise(0, 80, 267)])[0]['end_onset'] == 3.5


def test_downbeat_between_attacks_after_barline():
    bars = {0: [_bar((100, 0, 1, 1)), _bar((150, 0, 1, 1), (200, 1, 1, 1))]}
    result = attach(_staves(1), bars, [_rise(0, 100, 176)])
    assert (result[0]['end_bar'], result[0]['end_onset']) == (1, 0)
    assert attach(_staves(1), bars, [_rise(0, 100, 184)])[0]['end_onset'] == 1


def test_diminuendo_ends_before_a_new_phrase():
    bars = {0: [_bar((50, 0, 4, 1)), _bar((120, 0, 4, 1), (120, 0, 4, 2)), _bar((200, 0, 2, 1))]}
    fall = dict(mark='diminuendo', x=50, x2=140, y=75)
    level = dict(mark='p', x=195, y=75)
    result = attach(_staves(1), bars, [fall, level])
    assert [m.get('end_bar', m['bar']) for m in result] == [1, 2]


def test_short_crescendo_before_a_new_section():
    bars = {0: [_bar((50, 0, 1, 1), (110, 1, 1, 1)), _bar((200, 0, 1, 1))]}
    level = dict(mark='mf', x=185, y=75)
    result = attach(_staves(1), bars, [_rise(0, 50, 120), level])
    assert (result[0]['end_bar'], result[0]['end_onset']) == (0, 1)


def _cadence(lines, tip=139, level=174, moving=False):
    staves = _staves(1)
    staves[0]['barlines'] = [10, 100, *lines, 300]
    held = _bar((120, 0, 3, 1), (120, 0, 3, 2))
    if moving:
        held = _bar((120, 0, 3, 1), (120, 0, 2, 2), (155, 2, 1, 2))
    bars = {0: [_bar((46, 0, 2, 1), (68, 2, 1, 1), (68, 2, 1, 2)), held, _bar((212, 0, 1, 1), (247, 1, 2, 1))]}
    marks = [dict(mark='mp', x=level, y=75)]
    if tip:
        marks.append(dict(mark='diminuendo', x=50, x2=tip, y=76))
    result = attach(staves, bars, marks)
    return next(m for m in result if m['mark'] == 'mp')['bar']


def test_diminuendo_before_double_barline():
    assert _cadence([188, 193]) == 1
    assert _cadence([188]) == 2
    assert _cadence([188, 193], tip=None) == 2
    assert _cadence([188, 193], level=200) == 2
    assert _cadence([188, 193], moving=True) == 2


def test_final_shared_quarter_before_the_margin():
    staves = _staves(1)
    staves[0]['barlines'] = [10, 300]
    bars = {0: [_bar(*[(x, beat, length, v) for v in (1, 2)
                       for x, beat, length in [(180, 0, 2), (225, 2, 1), (272, 3, 1)]])]}
    fall = dict(mark='diminuendo', x=190, x2=285.5, y=75)
    assert attach(staves, bars, [fall])[0]['end_onset'] == 3
    fall['x2'] = 294
    assert attach(staves, bars, [fall])[0]['end_onset'] == 4


def test_two_half_notes_over_a_held_whole_note():
    staves = _staves(1)
    staves[0]['barlines'] = [10, 190, 300]
    bars = {0: [_bar((104, 0, 2, 1), (105, 0, 4, 2), (150, 2, 2, 1)), _bar((211, 0, 1, 1))]}
    rise = dict(mark='crescendo', x=92, x2=172, y=75)
    mark = attach(staves, bars, [rise])[0]
    assert (mark['end_bar'], mark['end_onset']) == (0, 2)
    rise['x2'] = 179
    assert attach(staves, bars, [rise])[0]['end_bar'] == 1


def test_opening_over_the_key_signature_ends_on_a_moving_part():
    staves = _staves(3)
    chord = _bar((100, 0, 2, 1), (100, 0, 2, 1), (216, 2, 1, 1))
    moving = _bar((100, 0, 1, 1), (146, 1, 0.5, 1), (182, 1.5, 0.5, 1), (216, 2, 1, 1))
    bars = {0: [moving], 1: [chord]}
    mark = _rise(1, 42, 124)
    rise, = attach(staves[:2], bars, [mark])
    assert (rise['onset'], rise['end_onset']) == (0, 1)
    bars[2] = [_bar((100, 0, 0.5, 1), (124, 0.5, 1.5, 1), (216, 2, 1, 1))]
    uncertain, = attach(staves, bars, [mark])
    assert uncertain['end_onset'] == 2
