"""Check the timing of double whole notes, eighth-note triplets, and tied ornaments."""
from fractions import Fraction

from bench.audit_markings import check_exports
from scorereader import music, vector


def _staff():
    return dict(x0=40, x1=280, lines=[80, 86, 92, 98, 104], gap=6)


def _sign(kind, x, y):
    return dict(kind=kind, x=x, y=y, size=24, wide=7)


def test_seven_eighths_confirm_the_double_dot_in_the_other_part():
    def read(count, sources):
        held = dict(voice=2, head={'dot': True}, length=Fraction(3))
        moving = dict(voice=1, head={}, length=Fraction(1, 2))
        bar = [[moving, held]] + [[moving] for _ in range(count - 1)] + [[moving, dict(moving, voice=2)]]
        vector._shared_dot([bar], {id(held['head']): sources})
        return held['length'], held['head'].get('dots')

    assert read(7, [1, 2]) == (Fraction(7, 2), 2)
    assert read(7, [1]) == (3, None)
    assert read(6, [1, 2]) == (3, None)


def test_breve_duration_and_following_fermata():
    signs = [_sign('head breve', 80, 92), _sign('head whole', 200, 92)]
    marks = [dict(mark='fermata', x=203, y=70)]
    score = vector._read([_staff()], signs, [], [], [], [], '', other_marks=marks)
    assert [n['length'] for n in score['notes']] == [8, 4]
    assert score['markings'][0]['onset'] == 8
    assert not check_exports(score['parts'], score['names'], score['musicxml'])
    assert music.length_of(dict(breve=True, hollow=True, stems=[], dot=True), 0) == 12
    assert music.length_of(dict(breve=False, hollow=True, stems=[{}]), 0) == 2


def _triplet(*, beam=True, number=True, extra=False):
    signs, lines, shapes, words = [], [], [], []
    for i, x in enumerate([80, 100, 120, 140] if extra else [80, 100, 120]):
        signs.append(_sign('head black', x, 92))
        lines.append(dict(x=x + 7, top=71 - i, bottom=92))
        if not beam:
            signs.append(_sign('flag up 1', x + 7, 71 - i))
    signs.append(_sign('head black', 180, 92))
    lines.append(dict(x=187, top=71, bottom=92))
    if beam:
        end = 147 if extra else 127
        shapes.append(dict(points=[(87, 70), (end, 68), (end, 71), (87, 73)]))
    if number == 'encore':
        signs.append(_sign('triplet number', 104, 66))
    elif number:
        words.append(dict(text='3', x0=105, x1=109, top=58, bottom=66, fontname='Times-Italic', size=8))
    marks = [dict(mark='fermata', x=183, y=60)]
    return vector._read([_staff()], signs, [], lines, shapes, words, '', other_marks=marks)


def test_overlapping_seconds_with_a_short_beam():
    def count(end, stem=110):
        notes = []
        for x, y, place, edge in [(100, 92, 0, 107), (103, 95, -1, stem)]:
            head = dict(stems=[dict(x=edge, direction='up', end=71)])
            notes.append(dict(x=x, place=place, length=Fraction(1, 2), head=head))
        measure = [notes]
        beam = dict(points=[(107, 70), (end, 70), (end, 73), (107, 73)])
        vector._split_short_beams(measure, [beam], 6)
        return len(measure)

    assert count(110) == 2
    assert count(110, stem=107) == 1
    assert count(130) == 1


def test_two_short_beams_restore_both_singers():
    notes, lines, shapes = [], [], []
    for x, y, place in [(100, 92, 0), (101.5, 95, -1)]:
        head = dict(x0=x - 3, x1=x + 3, cy=y, tails={'up': 0, 'down': 0})
        notes.append(dict(x=x, place=place, length=1, head=head))
        lines.extend([dict(x=x + 3, top=76, bottom=y), dict(x=x - 3, top=y, bottom=110)])
    for x, y in [(103, 75), (97, 109)]:
        shapes.append(dict(points=[(x - .3, y), (x + 1.8, y), (x + 1.8, y + 3), (x - .3, y + 3)]))
    assert vector._beamed_unisons(notes, lines[:-1], shapes, 6) is None
    assert vector._beamed_unisons(notes, lines, shapes[:1], 6) is None
    measure = [notes]
    vector._split_short_beams(measure, shapes, 6, lines)
    assert [[n['voice'] for n in col] for col in measure] == [[1, 2], [1, 2]]
    assert all(n['length'] == Fraction(1, 2) for col in measure for n in col)


def test_high_eighth_rest_before_a_voice_entry():
    def read(rest_y):
        signs = [_sign('rest 1/2', 80, rest_y), _sign('head black', 80, 80),
                 _sign('head black', 105, 80), _sign('flag up 1', 112, 65),
                 _sign('head black', 130, 77), _sign('head black', 133, 101)]
        lines = [dict(x=80, top=80, bottom=100), dict(x=112, top=59, bottom=80),
                 dict(x=137, top=56, bottom=77), dict(x=133, top=101, bottom=121)]
        for x in (80, 130):
            signs.append(_sign('head half', x, 164))
            lines.append(dict(x=x, top=164, bottom=185))
        staves = [_staff(), dict(_staff(), lines=[152, 158, 164, 170, 176])]
        lines.append(dict(x=40, top=80, bottom=176))
        score = vector._read(staves, signs, [], lines, [], [], '')
        return [n['onset'] for n in score['notes'] if n['staff'] == 0 and n['x'] > 125]

    assert read(71) == [1, 1]
    assert read(64) != [1, 1]


def test_encore_triplet_with_music_font_number():
    score = _triplet(number='encore')
    assert [n['length'] for n in score['parts'][0][0]['notes']] == [Fraction(1, 3)] * 3 + [1]
    assert score['markings'][0]['onset'] == 1
    assert not check_exports(score['parts'], score['names'], score['musicxml'])
    assert _triplet(number='encore', extra=True)['markings'][0]['onset'] == 2


def test_beamed_and_flagged_eighth_triplets():
    for beam in (True, False):
        score = _triplet(beam=beam)
        assert [n['length'] for n in score['parts'][0][0]['notes']] == [Fraction(1, 3)] * 3 + [1]
        assert score['markings'][0]['onset'] == 1
        assert not check_exports(score['parts'], score['names'], score['musicxml'])


def test_ordinary_eighths_need_a_number_and_a_three_note_group():
    assert _triplet(number=False)['markings'][0]['onset'] == 1.5
    assert _triplet(extra=True)['markings'][0]['onset'] == 2


def _mordent(*, split=True, x=95, step=0):
    signs = [_sign('head black', 80, 92), _sign('head black', 98, 92 + step)]
    lines = [dict(x=87, top=71, bottom=92), dict(x=105, top=71, bottom=92 + step)]
    shapes = [dict(bow=True, points=[(84, 96), (92, 99)])]
    if split:
        shapes.append(dict(bow=True, points=[(92.00001, 99), (101, 96)]))
    marks = [dict(mark='inverted-mordent', x=x, y=65)]
    return vector._read([_staff()], signs, [], lines, shapes, [], '', other_marks=marks)


def test_mordent_over_split_tie_starts_on_the_attack():
    score = _mordent()
    assert score['markings'][0]['onset'] == 0
    assert score['notes'][0]['tie_start'] and score['notes'][1]['tie_stop']
    assert not check_exports(score['parts'], score['names'], score['musicxml'])


def test_mordent_requires_a_complete_tie_at_one_pitch_and_space_from_both_heads():
    assert _mordent(split=False)['markings'][0]['onset'] == 1
    assert _mordent(step=3)['markings'][0]['onset'] == 1
    assert _mordent(x=101)['markings'][0]['onset'] == 1


def test_one_triplet_number_above_two_beams_on_shared_heads():
    words = [dict(text='3', x0=101, x1=105, top=52, bottom=60)]
    up = dict(points=[(87, 70), (127, 70), (127, 73), (87, 73)])
    down = dict(points=[(80, 111), (120, 111), (120, 114), (80, 114)])
    for shared in (True, False):
        heads = []
        for x in (80, 100, 120):
            first = dict(x=x + 7, direction='up', end=71)
            second = dict(x=x, direction='down', end=112)
            head = dict(staff=0, cx=x + 3, gap=6, hollow=False)
            if shared:
                heads.append(dict(head, stems=[first, second], tails={'up': 1, 'down': 1}))
            else:
                heads.append(dict(head, stems=[first], tails={'up': 1}))
                heads.append(dict(head, stems=[second], tails={'down': 1}))
        unused = vector._triplets(heads, words, [], [up, down])
        if shared:
            assert not unused
            assert all(set(h['triplet']) == {'up', 'down'} for h in heads)
        else:
            assert unused == words
            assert not any('triplet' in h for h in heads)


def test_stacked_numbers_require_an_aligned_group_in_the_second_voice():
    shapes = [dict(points=[(87, 70), (127, 70), (127, 73), (87, 73)]),
              dict(points=[(80, 111), (120, 111), (120, 114), (80, 114)])]
    words = [dict(text='3', x0=x, x1=x + 4, top=y, bottom=y + 8) for x, y in [(105, 59), (103, 67)]]
    for paired in (False, True):
        heads = []
        for x in (80, 100, 120):
            for direction, shift, end in [('up', 7, 71), ('down', 0, 112)]:
                stem = dict(x=x + shift, direction=direction, end=end)
                heads.append(dict(staff=0, cx=x + 3, gap=6, hollow=False, stems=[stem], tails={direction: 1}))
        if not paired:
            heads[-1]['cx'] += 6
        unused = vector._triplets(heads, words, [], shapes)
        assert sum(bool(h.get('triplet')) for h in heads) == (6 if paired else 3)
        assert len(unused) == (0 if paired else 1)
