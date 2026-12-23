"""Check the number and pitch of the printed accidentals in a chord."""

import cv2
import numpy as np
import pytest

from scorereader.sign_pairs import _flat_over_third, resolve


def _scene():
    staff = dict(rows=[80, 100, 120, 140, 160], space=20)
    return dict(staves=[staff], bare=np.zeros((240, 300), np.uint8))


def _head(y, sign, x=180):
    return dict(staff=0, place=(120 - y) / 10, cx=x, cy=y, sign=sign)


@pytest.mark.parametrize('copied', [-1, None])
@pytest.mark.parametrize('extra', [False, True])
def test_flat_on_upper_eighth_of_a_third(copied, extra):
    layers = _scene()
    bare = layers['bare']
    for y in (120, 140):
        cv2.ellipse(bare, (180, y), (12, 10), 0, 0, 360, 1, -1)
    for x, y in [(147, 120)] + ([(126, 140)] if extra else []):
        cv2.line(bare, (x, y - 32), (x, y + 14), 1, 2)
        cv2.rectangle(bare, (x, y - 10), (x + 10, y), 1, 2)
    upper, lower = _head(120, -1), _head(134, copied)
    upper.update(tails={'up': 1}, stems=[dict(direction='up', end=60)])
    lower.update(tails={'down': 1}, stems=[dict(direction='down', end=205)])

    _flat_over_third(bare, layers['staves'][0], upper, [upper, lower])
    assert lower['sign'] == (copied if extra else None)
    assert lower['cy'] == (134 if extra else 140)
    assert upper['sign'] == -1


def _sharp(ink, x, y):
    for side in (-1, 1):
        cv2.line(ink, (x + side * 4, y - 24), (x + side * 4, y + 24), 1, 2)
        cv2.line(ink, (x - 9, y + side * 7 + 2), (x + 9, y + side * 7 - 2), 1, 4)


@pytest.mark.parametrize('copied', [None, 1])
@pytest.mark.parametrize('offset', [0, 5])
@pytest.mark.parametrize('x', [135, 150])
def test_sharp_on_lower_note(copied, offset, x):
    layers = _scene()
    _sharp(layers['bare'], x, 140 + offset)
    notes = [_head(120, 1), _head(140, copied)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [None, 1]


@pytest.mark.parametrize('pitch', [120, 140])
def test_broken_sharp_changes_only_the_note_between_the_crossbars(pitch):
    layers = _scene()
    ink = layers['bare']
    _sharp(ink, 150, pitch)
    ink[pitch - 3:pitch + 4] = 0
    notes = [_head(120, 1 if pitch == 140 else None), _head(140, 1 if pitch == 120 else None)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == ([1, None] if pitch == 120 else [None, 1])


def test_lower_crossbar_cannot_take_the_sharp_from_the_upper_voice():
    layers = _scene()
    ink = layers['bare']
    for top, bottom in ((99, 115), (123, 152)):
        cv2.line(ink, (147, top), (147, bottom), 1, 1)
        cv2.line(ink, (156, top), (156, bottom), 1, 1)
    for y in (113, 133):
        cv2.line(ink, (143, y + 2), (160, y - 2), 1, 5)
    notes = [_head(120, 1), _head(140, None)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [1, None]


@pytest.mark.parametrize('case', ['both', 'upper', 'lower', 'same pitch', 'closed'])
def test_staggered_sharps_before_a_third(case):
    layers = _scene()
    ink = layers['bare']
    if case != 'lower':
        _sharp(ink, 148, 120)
    if case != 'upper':
        _sharp(ink, 118, 120 if case == 'same pitch' else 140)
    if case == 'closed':
        ink[134:147, 115:122] = 1
    notes = [_head(120, 1), _head(140, None)]
    resolve(layers, notes)
    assert notes[1]['sign'] == (1 if case == 'both' else None)
    if case == 'both':
        assert notes[0]['sign'] == 1


def test_one_crossbar_does_not_move_a_sharp():
    layers = _scene()
    _sharp(layers['bare'], 150, 120)
    layers['bare'][:124] = 0
    notes = [_head(120, None), _head(140, 1)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [None, 1]


def test_unison_uses_one_printed_sharp():
    layers = _scene()
    _sharp(layers['bare'], 150, 120)
    notes = [_head(120, 1), _head(120, 1)]
    notes[0]['stems'] = [dict(direction='down')]
    notes[1]['stems'] = [dict(direction='up')]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [None, 1]


def _draw_flat(ink, x, y):
    cv2.line(ink, (x, y - 31), (x, y + 9), 1, 2)
    cv2.ellipse(ink, (x + 5, y), (5, 8), 10, 0, 360, 1, 2)


@pytest.mark.parametrize('height', [100, 110])
def test_flat_between_opposite_stems(height):
    layers = _scene()
    _draw_flat(layers['bare'], 149, height)
    upper = dict(_head(100, -1), hollow=True, stems=[dict(x=189, direction='up')])
    lower = dict(_head(110, None, 199), hollow=True, stems=[dict(x=190, direction='down')])
    resolve(layers, [upper, lower])
    assert (upper['sign'], lower['sign']) == ((None, -1) if height == 110 else (-1, None))


@pytest.mark.parametrize('printed', [True, False])
def test_flat_on_the_middle_whole_note(printed):
    layers = _scene()
    _draw_flat(layers['bare'], 149, 70)
    _draw_flat(layers['bare'], 129, 120)
    if printed:
        _draw_flat(layers['bare'], 110, 90)
    notes = [dict(_head(70, -1), hollow=True, stems=[dict(direction='up', x=190)]),
             dict(_head(90, None), hollow=True, stems=[]), dict(_head(120, -1), hollow=True, stems=[])]
    resolve(layers, notes)
    assert [h.get('sign') for h in notes] == [-1, -1 if printed else None, -1]


def test_flat_pitch_uses_bowl():
    layers = _scene()
    ink = layers['bare']
    cv2.line(ink, (145, 107), (145, 148), 1, 3)
    cv2.ellipse(ink, (151, 140), (6, 8), 0, 0, 360, 1, 3)
    notes = [_head(140, -1), _head(120, -1)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [-1, None]


@pytest.mark.parametrize('touching', [True, False])
def test_natural_on_upper_note(touching):
    layers = _scene()
    ink = layers['bare']
    cv2.line(ink, (144, 92), (144, 128), 1, 3)
    cv2.line(ink, (155, 112), (155, 148), 1, 3)
    for y in (112, 128):
        cv2.line(ink, (144, y), (155, y), 1, 4)
    if touching:
        cv2.line(ink, (155, 120), (180, 120), 1, 3)
        cv2.line(ink, (163, 116), (163, 196), 1, 2)
    notes = [_head(120, None), _head(140, 0)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [0, None]


def test_keep_two_sharps():
    layers = _scene()
    notes = [_head(120, 1), _head(140, 1)]
    for x, y in ((150, 120), (124, 140)):
        _sharp(layers['bare'], x, y)
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [1, 1]


@pytest.mark.parametrize('filled', [True, False])
def test_flat_on_a_head_between_two_notes_on_a_long_stem(filled):
    layers = _scene()
    ink = layers['bare']
    stem = dict(direction='up', x=190, end=30)
    top = dict(_head(100, -1), stems=[stem], from_long_stem_grid=True,
               hollow=False, tails={'up': 0}, y0=92, y1=108)
    right = dict(_head(110, -1, 200), from_orphan_stem=True, hollow=False)
    bottom = dict(_head(150, -1), stems=[stem])
    notes = [top, right, bottom]
    cv2.line(ink, (146, 89), (146, 128), 1, 3)
    cv2.ellipse(ink, (152, 120), (6, 8), 0, 0, 360, 1, 3)
    cv2.line(ink, (190, 30), (190, 150), 1, 2)
    for h in notes:
        cv2.ellipse(ink, (h['cx'], h['cy']), (10, 9), 0, 0, 360, 1, -1)
    if filled:
        cv2.ellipse(ink, (180, 120), (10, 9), 0, 0, 360, 1, -1)
    resolve(layers, notes)
    if filled:
        assert [h['sign'] for h in notes] == [None, None, -1, -1]
        assert notes[-1]['cy'] == 120 and notes[-1]['place'] == 0
        assert all(h['paired_attack'] == 180 for h in notes)
    else:
        assert len(notes) == 3


@pytest.mark.parametrize('stem, attached', [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize('sign', [None, 0])
def test_natural_above_whole_note(stem, attached, sign):
    layers = _scene()
    ink = layers['bare']
    note = dict(_head(140, sign), y0=110, y1=150, hollow=True, stems=[])
    if attached:
        note.update(stems=[dict(direction='up', x=187, end=50)], tails={'up': 0})
    notes = [note]
    cv2.ellipse(ink, (180, 140), (15, 10), 0, 0, 360, 1, 3)
    cv2.ellipse(ink, (176, 120), (12, 10), 0, 0, 360, 1, -1)
    if stem:
        cv2.line(ink, (187, 50), (187, 120), 1, 2)
    cv2.line(ink, (144, 92), (144, 128), 1, 3)
    cv2.line(ink, (155, 112), (155, 148), 1, 3)
    for y in (112, 128):
        cv2.line(ink, (144, y), (155, y), 1, 4)
    resolve(layers, notes)
    resolve(layers, notes)
    if stem:
        assert [h['sign'] for h in notes] == [None, 0]
        assert notes[1]['cy'] == 120 and not notes[1]['hollow']
        assert notes[1]['stems'][0]['direction'] == 'up'
        assert not notes[0]['stems']
    else:
        assert [h['sign'] for h in notes] == [sign]


def test_sharp_above_a_whole_note_does_not_create_a_natural():
    layers = _scene()
    ink = layers['bare']
    notes = [dict(_head(140, None), y0=110, y1=150, hollow=True, stems=[])]
    cv2.ellipse(ink, (180, 140), (15, 10), 0, 0, 360, 1, 3)
    cv2.ellipse(ink, (176, 120), (12, 10), 0, 0, 360, 1, -1)
    cv2.line(ink, (187, 50), (187, 120), 1, 2)
    _sharp(ink, 150, 120)
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [None]


@pytest.mark.parametrize('count', [1, 2, 3])
def test_natural_on_the_lower_head_of_a_merged_chord(count):
    layers = _scene()
    ink = layers['bare']
    note = dict(_head(100, 0), y0=90, y1=119, hollow=False, tails={'down': 0},
                stems=[dict(direction='down', x=170, end=185)])
    notes = [note]
    for k in range(count):
        cv2.ellipse(ink, (180, 100 + k * 20), (12, 10), 0, 0, 360, 1, -1)
    if count == 3:
        notes.append(dict(_head(140, None), hollow=False))
    cv2.line(ink, (144, 92), (144, 128), 1, 3)
    cv2.line(ink, (155, 112), (155, 148), 1, 3)
    for y in (112, 128):
        cv2.line(ink, (144, y), (155, y), 1, 4)
    resolve(layers, notes)
    assert len(notes) == count
    if count > 1:
        assert note['sign'] is None
        assert notes[-1]['sign'] == 0 and notes[-1]['cy'] == 120
    else:
        assert note['sign'] == 0


@pytest.mark.parametrize('stem', [True, False])
def test_missing_lower_note_with_a_sharp(stem):
    layers = _scene()
    ink = layers['bare']
    note = dict(_head(100, 1), y0=90, y1=110, hollow=False, tails={'up': 1},
                stems=[dict(direction='up', x=190, end=40)])
    notes = [note]
    _sharp(ink, 150, 120)
    for y in (100, 120):
        cv2.ellipse(ink, (180, y), (11, 9), 0, 0, 360, 1, -1)
    if stem:
        cv2.line(ink, (170, 120), (170, 185), 1, 3)
        cv2.line(ink, (170, 185), (125, 180), 1, 5)
    resolve(layers, notes)
    if stem:
        assert [h['sign'] for h in notes] == [None, 1]
        assert notes[1]['cy'] == 120 and notes[1]['tails'] == {'down': 1}
    else:
        assert [h['sign'] for h in notes] == [1]


def test_flat_on_the_upper_voice_of_a_collapsed_chord():
    layers = _scene()
    ink = layers['bare']
    upper = dict(_head(140, -1), hollow=False, stems=[dict(direction='up', end=60, x=190)],
                 y0=118, y1=135, tails={'up': 0})
    lower = dict(_head(140, None), hollow=False, stems=[dict(direction='down', end=200, x=170)])
    for y in (120, 140):
        cv2.ellipse(ink, (180, y), (12, 10), 0, 0, 360, 1, -1)
    cv2.line(ink, (145, 87), (145, 128), 1, 3)
    cv2.ellipse(ink, (151, 120), (6, 8), 0, 0, 360, 1, 3)
    resolve(layers, [upper, lower])
    assert upper['place'] == 0 and upper['sign'] == -1
    assert lower['place'] == -2 and lower['sign'] is None


@pytest.mark.parametrize('sign', [-1, 0])
def test_missing_half_note_at_a_staff_line(sign):
    layers = _scene()
    ink = layers['bare']
    if sign == -1:
        y, direction, end = 90, 'up', 40
        cv2.line(ink, (145, 87), (145, 128), 1, 3)
        cv2.ellipse(ink, (151, 120), (6, 8), 0, 0, 360, 1, 3)
    else:
        y, direction, end = 140, 'down', 210
        cv2.line(ink, (144, 92), (144, 128), 1, 3)
        cv2.line(ink, (155, 112), (155, 148), 1, 3)
        for row in (112, 128):
            cv2.line(ink, (144, row), (155, row), 1, 4)
    note = dict(_head(y, sign), hollow=True, stems=[dict(direction=direction, end=end, x=190)],
                tails={direction: 0})
    notes = [note]
    cv2.line(ink, (190, 50), (190, 120), 1, 3)
    cv2.ellipse(ink, (180, 120), (13, 8), -25, 0, 360, 1, 4)
    cv2.line(ink, (160, 120), (200, 120), 1, 2)
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [None, sign]
    assert notes[1]['place'] == 0 and notes[1]['hollow']


def test_long_lower_stroke_does_not_change_the_pitch_of_a_natural():
    layers = _scene()
    ink = layers['bare']
    # The two crossbars stay near the upper note.
    cv2.line(ink, (144, 111), (144, 133), 1, 3)
    cv2.line(ink, (155, 117), (155, 158), 1, 3)
    for y in (117, 133):
        cv2.line(ink, (144, y), (155, y), 1, 4)
    notes = [_head(120, 0), _head(140, None)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [0, None]


def _printed_natural(ink, y, divided=False):
    cv2.line(ink, (145, y - 26), (145, y + 8), 1, 2)
    cv2.line(ink, (155, y - 8), (155, y + 26), 1, 2)
    for offset in (-8, 8):
        cv2.line(ink, (145, y + offset), (155, y + offset), 1, 3)
    if divided:
        cv2.line(ink, (145, y), (155, y), 1, 2)


@pytest.mark.parametrize('divided', [False, True])
def test_natural_and_half_note_on_a_staff_line(divided):
    layers = _scene()
    ink = layers['bare']
    _printed_natural(ink, 120, divided)
    stem = dict(direction='up', x=190, end=40)
    notes = [dict(_head(y, sign), crisp_page=True, y0=y - 9, y1=y + 9,
                  hollow=True, stems=[stem], tails={'up': 0})
             for y, sign in ((110, 0), (140, None), (160, None))]
    for y in (120, 140, 160):
        cv2.ellipse(ink, (180, y), (11, 8), -25, 0, 360, 1, 3)
    resolve(layers, notes)
    assert [n['place'] for n in notes] == [0 if divided else 1, -2, -4]
    assert [n['sign'] for n in notes] == [0, None, None]
    if divided:
        assert notes[0]['stems'][0]['length'] == 80


def test_natural_on_a_whole_note_above_a_quarter_note():
    layers = _scene()
    ink = layers['bare']
    _printed_natural(ink, 120, divided=True)
    stem = dict(direction='down', x=168, end=210)
    notes = [dict(_head(100, None), hollow=True, stems=[]),
             dict(_head(110, 0), crisp_page=True, y0=92, y1=128, hollow=True, stems=[stem], tails={'down': 0}),
             dict(_head(140, None), hollow=False, stems=[stem])]
    for y in (100, 120):
        cv2.ellipse(ink, (180, y), (11, 8), 0, 0, 360, 1, 3)
    cv2.ellipse(ink, (180, 140), (11, 9), 0, 0, 360, 1, -1)
    resolve(layers, notes)
    assert [n['place'] for n in notes] == [2, 0, -2]
    assert [n['sign'] for n in notes] == [None, 0, None]
    assert [len(n['stems']) for n in notes] == [0, 0, 1]


@pytest.mark.parametrize('filled', [True, False])
def test_natural_above_a_merged_third(filled):
    layers = _scene()
    ink = layers['bare']
    _printed_natural(ink, 110)
    notes = [dict(_head(120, 0), crisp_page=True, y0=101, y1=139, hollow=False,
                  stems=[dict(direction='down', x=170, end=210)], tails={'down': 0})]
    for y in ([110, 130] if filled else [110]):
        cv2.ellipse(ink, (180, y), (12, 10), 0, 0, 360, 1, -1)
    resolve(layers, notes)
    resolve(layers, notes)
    if filled:
        assert [(n['place'], n['sign']) for n in notes] == [(1, 0), (-1, None)]
        assert all(n['paired_attack'] == 180 for n in notes)
    else:
        assert len(notes) == 1


@pytest.mark.parametrize('filled', [True, False])
@pytest.mark.parametrize('flags', [0, 1])
def test_natural_in_a_three_note_chord_with_opposite_stems(filled, flags):
    layers = _scene()
    ink = layers['bare']
    _printed_natural(ink, 120, divided=True)
    up = dict(direction='up', x=190, end=40)
    down = dict(direction='down', x=170, end=205)
    notes = [dict(_head(110, 0, 170), crisp_page=True, y0=91, y1=128, hollow=False,
                  stems=[up, down], tails={'up': flags, 'down': flags} if flags else {}),
             dict(_head(130, None), hollow=False, stems=[up], tails={'up': 1})]
    for y in ([100, 120, 140] if filled else [100, 140]):
        cv2.ellipse(ink, (180, y), (12, 10), 0, 0, 360, 1, -1)
    resolve(layers, notes)
    resolve(layers, notes)
    if filled:
        assert [(n['place'], n['sign']) for n in notes] == [(0, 0), (-2, None), (2, None)]
        assert [n['tails'] for n in notes] == [{'up': flags}, {'down': flags}, {'up': 1}]
        assert all(n['paired_attack'] == 180 for n in notes)
    else:
        assert len(notes) == 2


@pytest.mark.parametrize('both, second', [(False, 1), (True, None), (True, 1)])
def test_sharps_that_share_a_crossbar(both, second):
    layers = _scene()
    ink = layers['bare']
    for x in (145, 155):
        cv2.line(ink, (x, 95 if both else 99), (x, 165 if both else 168), 1, 2)
    for y in ([110, 130, 150] if both else [130, 150]):
        cv2.line(ink, (140, y + 2), (160, y - 2), 1, 4)
    notes = [dict(_head(120, 1), crisp_page=True), _head(140, second)]
    resolve(layers, notes)
    resolve(layers, notes)
    assert [n['sign'] for n in notes] == [1 if both else None, 1]


def test_natural_divides_one_half_note_above_two_lower_notes():
    layers = _scene()
    ink = layers['bare']
    _printed_natural(ink, 120, divided=True)
    ink[:, 7:] = ink[:, :-7].copy()
    for y in (117, 124):
        ink[y - 2:y + 2, 177:185] = 0
        cv2.rectangle(ink, (175, y - 3), (186, y + 2), 1, 1)
    stem = dict(direction='up', x=190, end=40)
    notes = [dict(_head(y, sign, x), crisp_page=True, hollow=True, stems=[stem], tails={'up': 0},
                  x0=x - 11, x1=x + 11, y0=y - 8, y1=y + 8)
             for x, y, sign in [(175, 110, 0), (175, 130, None), (181, 150, None), (181, 170, None)]]
    resolve(layers, notes)
    assert [n['place'] for n in notes] == [0, -3, -5]
    assert [n['sign'] for n in notes] == [0, None, None]


@pytest.mark.parametrize('lower_y', [130, 140])
@pytest.mark.parametrize('missing', [None, 'shared stem', 'lower opening', 'staff line', 'wide head',
                                     'upper stem position', 'lower stem end'])
def test_natural_touching_a_pair_of_half_notes(lower_y, missing):
    layers = _scene()
    ink = layers['bare']
    _printed_natural(ink, 120, divided=missing != 'staff line')
    ink[:, 7:] = ink[:, :-7].copy()
    for y in (120, 140):
        cv2.ellipse(ink, (180, y), (11, 8), -20, 0, 360, 1, -1)
        if y == 120 or missing != 'lower opening':
            ink[y - 2:y + 3, 176:185] = 0
    stem = dict(direction='up', x=190, end=40)
    notes = [dict(_head(y, sign, 173), crisp_page=True, hollow=True, stems=[stem], tails={'up': 0},
                  x0=152, x1=191, y0=y - 15, y1=y + 15)
             for y, sign in ((110, 0), (lower_y, None))]
    if missing == 'shared stem':
        notes[1]['stems'] = [dict(stem, x=182)]
    if missing == 'upper stem position':
        notes[0]['stems'] = [dict(direction='up', end=40)]
    if missing == 'lower stem end':
        notes[1]['stems'] = [dict(direction='up', x=190)]
    if missing == 'wide head':
        for note in notes:
            note['x0'] = 166
    resolve(layers, notes)
    resolve(layers, notes)
    assert [n['sign'] for n in notes] == [0, None]
    if missing is None:
        assert [n['place'] for n in notes] == [0, -2]
        assert [n['stems'][0]['length'] for n in notes] == [80, 100]
    else:
        assert [n['place'] for n in notes] == [1, (120 - lower_y) / 10]


@pytest.mark.parametrize('whole', [True, False])
def test_sharp_on_whole_note_below_half_note(whole):
    layers = _scene()
    ink = layers['bare']
    notes = [dict(_head(110, None), hollow=True, stems=[dict(direction='up', x=190, end=54)])]
    _sharp(ink, 149, 130)
    cv2.ellipse(ink, (180, 110), (10, 7), -30, 0, 360, 1, 2)
    if whole:
        cv2.ellipse(ink, (180, 130), (15, 10), 0, 0, 360, 1, -1)
        cv2.ellipse(ink, (180, 130), (5, 7), 0, 0, 360, 0, -1)
    resolve(layers, notes)
    assert notes[0]['sign'] is None
    assert len(notes) == 1 + whole
    if whole:
        assert notes[1]['sign'] == 1 and notes[1]['place'] == -1
        assert notes[1]['stems'] == [] and notes[1]['hollow']


@pytest.mark.parametrize('stem', [True, False])
def test_flat_beside_second_on_a_staff_line(stem):
    layers = _scene()
    ink = layers['bare']
    notes = [dict(_head(110, None, 200), hollow=True, stems=[])]
    for x, y in [(180, 120), (200, 110)]:
        cv2.ellipse(ink, (x, y), (11, 6), -30, 0, 360, 1, 2)
    cv2.line(ink, (166, 120), (190, 120), 1, 2)
    cv2.line(ink, (150, 89), (150, 128), 1, 2)
    cv2.ellipse(ink, (156, 120), (6, 7), 30, 0, 360, 1, 2)
    if stem:
        cv2.line(ink, (190, 43), (190, 120), 1, 2)
    resolve(layers, notes)
    assert len(notes) == 1 + stem
    if stem:
        assert notes[1]['place'] == 0 and notes[1]['sign'] == -1
        assert notes[1]['paired_attack'] == notes[0]['paired_attack']
        assert notes[1]['stems'][0]['direction'] == 'up'


@pytest.mark.parametrize('printed', [True, False])
def test_natural_on_inner_head_of_beamed_chord(printed):
    layers = _scene()
    ink = layers['bare']
    notes = [dict(_head(y, None), hollow=False, y0=y - 8, tails={'down': 1},
                  stems=[dict(direction='down', x=169, end=205)]) for y in (90, 160)]
    for y in (90, 110, 160):
        cv2.ellipse(ink, (180, y), (12, 10), 0, 0, 360, 1, -1)
    if printed:
        _printed_natural(ink, 110)
    resolve(layers, notes)
    assert len(notes) == 2 + printed
    if printed:
        assert notes[-1]['sign'] == 0 and notes[-1]['cy'] == 110
        assert notes[-1]['tails'] == {'down': 1}


@pytest.mark.parametrize('center', [50, 60])
def test_natural_between_notes_on_opposite_stems(center):
    layers = _scene()
    notes = [dict(_head(50, 0), hollow=False, y0=40, stems=[dict(direction='up', x=190, end=5)]),
             dict(_head(60, None, 200), hollow=False, y0=50, stems=[dict(direction='down', x=190, end=140)])]
    _printed_natural(layers['bare'], center)
    resolve(layers, notes)
    assert [n['sign'] for n in notes] == ([None, 0] if center == 60 else [0, None])
