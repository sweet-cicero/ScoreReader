"""Check the first note of a printed wedge between attacks."""
from scorereader.dynamics import attach


def _staff(top=100, system=0):
    return dict(x0=10, x1=400, lines=[top + 10 * j for j in range(5)], system=system, number=0)


def _bar(*notes):
    return dict(notes=[dict(x=x, onset=t, length=d, voice=v) for x, t, d, v in notes])


def _fall(x, stop, **kwargs):
    return dict(mark='diminuendo', x=x, x2=stop, y=75, **kwargs)


def test_entry_after_rest():
    bar = _bar((80, 0, 2, 1), (180, 3, 1, 1))
    bar['rests'] = [dict(x=140, onset=2, length=1, voice=1)]
    rise = dict(mark='crescendo', x=158, x2=240, y=75)
    bars = {0: [bar, _bar((240, 0, 1, 1))]}
    assert attach([_staff()], bars, [rise])[0]['onset'] == 3


def test_chord_before_downbeat_after_stem_change():
    bar = _bar((100, 2, 1, 1), (100, 2, 1, 1), (140, 3, 1, 2), (140, 3, 1, 2))
    bars = {0: [bar, _bar((200, 0, 1, 1))]}
    mark = attach([_staff()], bars, [_fall(138, 201)])[0]
    assert (mark['onset'], mark['voice'], mark['end_bar']) == (3, 1, 1)


def test_diminuendo_after_level_on_sustained_upper_note():
    start = _bar((100, 0, 2, 1), (100, 0, 1, 2), (144, 1, 2, 2), (180, 2, 2, 1))
    bars = {0: [start, _bar((240, 0, 4, 1), (240, 0, 4, 2))]}
    marks = [dict(x=98, y=75, mark='ff'), _fall(130, 238)]
    fall = next(m for m in attach([_staff()], bars, marks) if m['mark'] == 'diminuendo')
    assert (fall['onset'], fall['voice']) == (0, 1)


def test_shared_chord_after_lower_passing_note():
    bar = _bar((80, 0, 1, 1), (80, 0, 0.5, 2), (115, 0.5, 0.5, 2),
               (150, 1, 0.5, 1), (150, 1, 0.5, 2), (220, 2, 1, 1), (220, 2, 1, 2))
    mark = dict(x=123, x2=218, y=170, mark='diminuendo')
    result = attach([_staff()], {0: [bar]}, [mark])[0]
    assert (result['onset'], result['voice']) == (1, 1)


def test_diminuendo_starts_with_a_new_syllable():
    bar = _bar((80, 0, 0.5, 1), (110, 0.5, 0.5, 1), (140, 1, 2, 1), (245, 3, 1, 1))
    fall = _fall(123, 245)
    assert attach([_staff()], {0: [bar]}, [fall])[0]['onset'] == 0.5
    bar['notes'][2]['lyric'] = 'Lord'
    assert attach([_staff()], {0: [bar]}, [fall])[0]['onset'] == 1
    bar['notes'][1]['lyric'] = 'the'
    assert attach([_staff()], {0: [bar]}, [fall])[0]['onset'] == 0.5


def test_change_to_a_held_lower_voice():
    bar = _bar((80, 0, 1, 1), (80, 0, 1, 2), (110, 1, 1, 1), (110, 1, 2, 2),
               (140, 2, 0.5, 1), (160, 2.5, 0.5, 1), (200, 3, 2, 1))
    result = attach([_staff()], {0: [bar]}, [_fall(93, 200)])[0]
    assert (result['onset'], result['voice']) == (1, 1)


def test_moving_part_confirms_a_start_in_a_held_note():
    bars = {0: [_bar((80, 0, 2, 1), (200, 2, 4, 1))],
            1: [_bar((80, 0, 1, 1), (153, 1, 1, 1), (200, 2, 4, 1))]}
    fall = _fall(130, 200)
    assert attach([_staff(), _staff(250, 1)], bars, [fall])[0]['onset'] == 0
    assert attach([_staff(), _staff(250)], bars, [fall])[0]['onset'] == 1
