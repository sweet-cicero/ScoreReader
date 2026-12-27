"""Check independent key signatures on the printed staff."""
from collections import Counter

from bench.key_reference import _signatures


def _read(signs, *, heads=(), clefs=()):
    counts = Counter()
    labels = _signatures(signs, clefs or [(20, 115, 20, 'G4', 'Maestro')], heads, counts)
    assert sum(len(label['signs']) for label in labels) + sum(counts.values()) == len(signs)
    return labels


def _sign(mark, x, step, *, y=100, anchor=115, clef='G4'):
    pitch = (step, 4, clef, anchor) if step else None
    return (mark, x, y, 20, pitch)


def test_count_the_signature_once_after_a_repeated_clef():
    clefs = [(20, 115, 20, 'G4', 'Maestro')] * 2
    flat = _sign('flat', 34, 'B', y=110)
    label, = _read([_sign('flat', 39, 'E', y=102.5), flat], clefs=clefs)
    assert label['fifths'] == -2
    assert label['center'] == 110
    assert label['signs'] == [['flat', 34, 110], ['flat', 39, 102.5]]


def test_keep_the_key_on_each_staff():
    clefs = [(20, 115, 20, 'G4', 'Maestro'), (20, 200, 20, 'F3', 'Maestro')]
    signs = [_sign('sharp', 33, 'F'), _sign('sharp', 39, 'C', y=107.5),
             _sign('flat', 33, 'B', y=210, anchor=200, clef='F3')]
    labels = _read(signs, clefs=clefs)
    assert [(l['center'], l['fifths']) for l in labels] == [(110, 2), (205, -1)]


def test_do_not_complete_an_uncertain_key():
    start = _sign('sharp', 33, 'F')
    for sign in [_sign('sharp', 38, None), _sign('natural', 38, 'C'), _sign('sharp', 38, 'A')]:
        assert not _read([start, sign])
    assert not _read([start], heads=[(30, 107, 20)])
    assert not _read([_sign('flat', 73, 'B')])
    assert not _read([_sign('natural', 35, 'F')])


def test_keep_a_later_key_change_separate():
    start = _sign('flat', 33, 'B')
    labels = _read([start, _sign('sharp', 108, 'F')])
    assert [label['fifths'] for label in labels] == [-1]


def test_flat_with_an_arrow_can_change_a_single_pitch():
    arrow, = _read([_sign('flat-up', 33, 'A', y=112.5)])
    assert arrow['fifths'] == 0
    assert arrow['key_accidentals'] == {'A': 'flat-up'}
    key, = _read([_sign('flat-up', 33, 'B', y=110)])
    assert key['fifths'] == -1
    assert key['key_accidentals'] == {'B': 'flat-up'}


def test_use_the_printed_lines_for_a_sign_in_a_different_font():
    from bench.key_reference import _line_pitch

    clefs = [(20, 115, 20, 'G4', 'Petrucci')]
    staff = [(13, 400, [100, 105, 110, 115, 120])]
    assert _line_pitch((34, 112.5, 22, 'EngraverFontExtras'), clefs, staff)[:2] == ('A', 4)
    assert _line_pitch((34, 110, 22, 'EngraverFontExtras'), clefs, staff)[:2] == ('B', 4)
    assert _line_pitch((34, 111.25, 22, 'EngraverFontExtras'), clefs, staff) is None
    assert _line_pitch((34, 112.5, 22, 'EngraverFontExtras'), clefs, []) is None
    clefs.append((20, 215, 20, 'G4', 'Petrucci'))
    staff.append((13, 400, [200, 205, 210, 215, 220]))
    assert _line_pitch((34, 112.5, 22, 'EngraverFontExtras'), clefs, staff)[:2] == ('A', 4)


def test_use_the_staff_height_for_a_clef_on_the_bottom_line():
    marks = [_sign('flat', 36, 'B', y=115, anchor=105, clef='F3')]
    clefs = [(20, 120, 25, 'F3', 'NWC2STDA')]
    lines = [(12, 400, [100, 105, 110, 115, 120])]
    labels = _signatures(marks, clefs, [], Counter(), lines)
    assert len(labels) == 1
    assert labels[0]['center'] == 110
    assert labels[0]['height'] == 20


def test_one_key_can_have_two_prints_of_the_same_sign():
    counts = Counter()
    row = [_sign('sharp', 33, 'F'), _sign('sharp', 38, 'C', y=107.5), _sign('sharp', 38.01, 'C', y=107.5)]
    label, = _signatures(row, [(20, 115, 20, 'G4', 'Maestro')], [], counts)
    assert label['fifths'] == 2
    assert len(label['signs']) == 2
    assert counts == {'overprint': 1}
    row[-1] = _sign('sharp', 39, 'C', y=107.5)
    assert not _read(row)


def test_two_columns_can_start_at_the_same_height():
    clefs = [(x, 115, 20, 'G4', 'Maestro') for x in (20, 230)]
    signs = [_sign('flat', 34, 'B', y=110), _sign('sharp', 244, 'F')]
    lines = [(12, 210, [100, 105, 110, 115, 120]), (222, 400, [100, 105, 110, 115, 120])]
    labels = _signatures(signs, clefs, [], Counter(), lines)
    assert [label['fifths'] for label in labels] == [-1, 1]
    higher = [clefs[0], (230, 108, 20, 'G4', 'Maestro')]
    offset = [lines[0], (222, 400, [93, 98, 103, 108, 113])]
    aligned = [signs[0], _sign('sharp', 244, 'F', y=93, anchor=108)]
    assert len(_signatures(aligned, higher, [], Counter(), offset)) == 2
    # Two clefs on a continuous line do not start separate columns.
    joined = [(12, 400, [100, 105, 110, 115, 120])]
    labels = _signatures(signs, clefs, [], Counter(), joined)
    assert [label['fifths'] for label in labels] == [-1]


def test_small_printing_offsets_on_a_rounded_staff():
    from bench.key_reference import _line_pitch

    clefs = [(20, 115, 20, 'G4', 'Maestro')]
    lines = [(12, 400, [100, 105, 110, 115, 120])]
    assert _line_pitch((34, 109.5, 19, 'Maestro'), clefs, lines)[:2] == ('B', 4)
    assert _line_pitch((34, 109.0, 19, 'Maestro'), clefs, lines) is None
    assert _line_pitch((34, 109.5, 19, 'Other'), clefs, lines) is None
