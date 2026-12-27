"""Check the space between a clef and a flat before the first attack."""
from scorereader import vector


def _first_flat(*, place=0, space=1.65, pitch=-4):
    gap = 6
    staves = [dict(x0=30, x1=290, lines=[80 + i * gap for i in range(5)], gap=gap)]
    x = 55 + space * gap
    y = 92 - pitch * gap / 2
    signs = [dict(kind='clef G', x=40, y=98, wide=15, size=24),
             dict(kind='flat', x=x, y=92 - place * gap / 2, wide=5.4, size=24),
             dict(kind='head black', x=x + 2.3 * gap, y=y, wide=6, size=24)]
    stem = dict(x=x + 2.3 * gap + 6, top=y - 21, bottom=y)
    return vector._read(staves, signs, [], [stem], [], [], '')


def test_flat_in_the_key_on_a_widely_spaced_staff():
    result = _first_flat()
    assert result['keys'] == [-1]
    assert result['parts'][0][0]['key'] == -1


def test_leave_a_local_flat_on_the_first_note():
    result = _first_flat(pitch=0)
    assert result['keys'] == [0]
    assert result['notes'][0]['accidental'] == 'flat'


def test_exclude_a_flat_at_the_wrong_pitch_or_far_from_the_clef():
    assert _first_flat(place=1)['keys'] == [0]
    assert _first_flat(space=2.8)['keys'] == [0]


def test_opening_double_bar_without_a_clef():
    staff = dict(middle=110, gap=5, x0=0, x1=400)
    heads = [dict(x0=44)]
    first = dict(kind='sharp', x=18.5, wide=4.5, y=100)
    second = dict(kind='sharp', x=24, wide=4.5, y=107.5)
    for bars, key in (([10, 12.5], 1), ([10, 12.5], -2), ([12.5], 2)):
        signs = [dict(first), dict(second)]
        assert not vector._key_changes(staff, bars, heads, signs, 'G', 0, opening=key)
        assert all(not s.get('in_key') for s in signs)
    signs = [first, second]
    assert vector._key_changes(staff, [10, 12.5], heads, signs, 'G', 0, opening=2) == [(12.5, 2)]
    assert all(s['in_key'] for s in signs)


def test_single_flat_after_a_double_bar_matches_the_next_system():
    staff = dict(middle=110, gap=5, x0=0, x1=400)
    heads = [dict(x0=80, cy=115), dict(x0=122, cy=117.5)]
    for following in (None, 0, -2, -1):
        flat = dict(kind='flat', x=108, wide=4.5, y=110)
        changes = vector._key_changes(staff, [100, 103], heads, [flat], 'G', 0, following=following)
        assert changes == ([(103, -1)] if following == -1 else [])
        assert bool(flat.get('in_key')) == (following == -1)
    heads[-1]['cy'] = 110
    flat = dict(kind='flat', x=108, wide=4.5, y=110)
    assert not vector._key_changes(staff, [100, 103], heads, [flat], 'G', 0, following=-1)


def test_cancel_a_key_at_a_single_or_thick_bar():
    staff = dict(middle=110, gap=5, x0=0, x1=400)
    heads = [dict(x0=80, cy=115), dict(x0=144, cy=117.5)]
    for bars in ([100], [99.8, 100, 100.1]):
        for following in (1, -2, None):
            signs = [dict(kind='natural', x=106, wide=4, y=110),
                     dict(kind='natural', x=112, wide=4, y=102.5),
                     dict(kind='sharp', x=118, wide=4, y=100)]
            result = vector._key_changes(staff, bars, heads, signs, 'G', -2, following=following)
            assert [k for x, k in result] == ([1] if following == 1 else [])
            assert all(bool(s.get('in_key')) == (following == 1) for s in signs)


def test_cancel_only_the_old_flat_that_leaves_the_key():
    staff = dict(middle=110, gap=5, x0=0, x1=400)
    heads = [dict(x0=80, cy=115), dict(x0=144, cy=117.5)]
    for y in (102.5, 110):
        signs = [dict(kind='natural', x=106, wide=4, y=y), dict(kind='flat', x=112, wide=4, y=110)]
        result = vector._key_changes(staff, [100], heads, signs, 'G', -2, following=-1)
        assert result == ([(100, -1)] if y == 102.5 else [])


def test_a_natural_after_a_double_bar_can_cancel_a_single_sharp():
    staff = dict(middle=110, gap=5, x0=0, x1=400)
    for y, target in [(100, 115), (100, 100), (107.5, 115)]:
        heads = [dict(x0=80, cy=115), dict(x0=118, cy=target)]
        sign = dict(kind='natural', x=108, wide=4, y=y)
        changes = vector._key_changes(staff, [100, 103], heads, [sign], 'G', 1)
        assert changes == ([(103, 0)] if y == 100 and target != y else [])
    heads = [dict(x0=80, cy=115), dict(x0=118, cy=115)]
    assert not vector._key_changes(staff, [100], heads, [dict(kind='natural', x=108, wide=4, y=100)], 'G', 1)


def test_cancel_the_previous_flat_at_the_opening():
    staves = [dict(x0=30, x1=290, lines=[80 + i * 6 for i in range(5)], gap=6)]
    signs = [dict(kind='clef G', x=40, y=98, wide=15, size=24),
             dict(kind='natural', x=61, y=92, wide=5, size=24),
             dict(kind='head black', x=105, y=104, wide=6, size=24)]
    result = vector._read(staves, signs, [], [dict(x=111, top=83, bottom=104)], [], [], '')
    assert result['parts'][0][0]['key_cancel'] == [('B', 4)]
    assert result['keys'] == [0]
    assert 'accidental' not in result['notes'][0]


def test_keep_the_position_of_a_cancelled_sharp_after_a_double_bar():
    staff = dict(middle=110, gap=5, x0=0, x1=400)
    heads = [dict(x0=80, cy=115), dict(x0=118, cy=115)]
    sign = dict(kind='natural', x=108, wide=4, y=100)
    assert vector._key_changes(staff, [100, 103], heads, [sign], 'G', 1) == [(103, 0)]
    assert staff['key_cancellations'] == {103: [('F', 5)]}


def test_print_the_next_key_after_the_final_bar_without_retuning_the_staff():
    heads = [dict(x0=80, cy=115)]
    for width, bars, key, symbols, expected in (
        (115, [100, 103], -1, [('natural', 110)], dict(key=0, key_cancel=[('B', 4)])),
        (115, [103], 0, [('flat', 110)], dict(key=-1)),
        (135, [100, 103], 0, [('flat', 110), ('flat', 102.5)], dict(key=-2)),
        (120, [100, 103], 2, [('natural', 107.5), ('sharp', 100)], dict(key=1, key_cancel=[('C', 5)])),
    ):
        staff = dict(middle=110, gap=5, x0=0, x1=width)
        signs = [dict(kind=k, x=108 + i * 5, wide=4, y=y) for i, (k, y) in enumerate(symbols)]
        assert vector._key_changes(staff, bars, heads, signs, 'G', key) == []
        assert staff['courtesy_key'] == expected
        assert all(s.get('in_key') for s in signs)


def test_exclude_an_isolated_sign_without_a_final_bar_or_without_a_valid_key():
    for bars, y in (([], 110), ([103], 102.5), ([90], 110)):
        staff = dict(middle=110, gap=5, x0=0, x1=115)
        sign = dict(kind='flat', x=108, wide=4, y=y)
        assert not vector._key_changes(staff, bars, [dict(x0=80, cy=115)], [sign], 'G', 0)
        assert 'courtesy_key' not in staff
        assert not sign.get('in_key')


def test_keep_the_cancellation_when_only_rests_follow_the_change():
    staff = dict(middle=110, gap=5, x0=0, x1=230)
    heads = [dict(x0=80, cy=115)]
    signs = [dict(kind='natural', x=108, wide=4, y=102.5), dict(kind='flat', x=113, wide=4, y=110)]
    result = vector._key_changes(staff, [103, 160, 230], heads, signs, 'G', -2, following=-1)
    assert result == [(103, -1)]
    assert staff['key_cancellations'] == {103: [('E', 5)]}
    assert 'courtesy_key' not in staff


def test_read_the_complete_preview_after_a_double_bar_with_many_strokes():
    staff = dict(middle=110, gap=5, x0=0, x1=135)
    signs = [dict(kind='natural', x=108 + 5 * i, wide=4, y=y) for i, y in enumerate([110, 102.5, 112.5, 105])]
    signs.append(dict(kind='flat', x=128, wide=4, y=110))
    result = vector._key_changes(staff, [100, 102.8, 103], [dict(x0=80)], signs, 'G', -4, following=-1)
    assert result == []
    assert staff['courtesy_key'] == dict(key=-1, key_cancel=[('B', 4), ('E', 5), ('A', 4), ('D', 5)])


def test_restate_the_same_signature_after_the_response():
    for y, following, expected in [(117.5, -1, True), (110, -1, False), (117.5, 0, False)]:
        staff = dict(middle=110, gap=5, x0=0, x1=400)
        heads = [dict(x0=80, cy=115), dict(x0=116, cy=y)]
        flat = dict(kind='flat', x=103, wide=4.2, y=110)
        assert not vector._key_changes(staff, [100, 399], heads, [flat], 'G', -1, following=following)
        assert bool(flat.get('in_key')) == expected
        assert staff.get('key_repeats', []) == ([100] if expected else [])
