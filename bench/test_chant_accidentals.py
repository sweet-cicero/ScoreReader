"""Check the time of an accidental after a rest in unbarred chant."""

from fractions import Fraction

import cv2
import numpy as np
import pytest

from scorereader import beams, meter, reader


def _staff():
    staff = dict(x0=10, x1=410, space=16, rows=[64, 80, 96, 112, 128])
    return staff, np.zeros((200, 430), np.uint8)


def test_ison_under_opening_note():
    staff, bare = _staff()
    sign = dict(x0=104, x1=120)
    cv2.ellipse(bare, (114, 136), (12, 6), 0, 0, 360, 1, 2)
    assert meter._ison_cue(dict(bare=bare), staff, sign)
    assert not meter._ison_cue(dict(bare=bare), staff, dict(sign, cut=True))
    assert not meter._ison_cue(dict(bare=bare), staff, dict(x0=164, x1=180))


def test_quarter_rest_across_a_staff_line():
    staff, bare = _staff()
    cv2.polylines(bare, [np.int32([(154, 80), (158, 85), (141, 97)])], False, 1, 3)
    layers = dict(staves=[staff], bare=bare)
    row = [dict(staff=0, cx=65), dict(staff=0, cx=225, sign=-1)]
    pauses = []
    beams._unbarred(layers, row, {}, pauses)
    assert not pauses
    cv2.line(bare, (163, 96), (143, 122), 1, 3)
    beams._unbarred(layers, row, {0: [160]}, pauses)
    assert not pauses
    for _ in range(2):
        beams._unbarred(layers, row, {}, pauses)
    rest, = pauses
    assert abs(rest['x'] - 152) < 4 and rest['length'] == 1


@pytest.mark.parametrize('length', [2, 4])
def test_rest_while_ison_continues(length):
    staff, _ = _staff()
    melody = [dict(x=x, voice=1, length=Fraction(1)) for x in (50, 100, 150, 250)]
    plan = [[[n] for n in melody]]
    plan[0][0].append(dict(x=50, voice=2, length=Fraction(length)))
    rest = dict(x=200, x0=188, x1=212, kind='quarter', hand_zig=True, length=Fraction(1))
    measures, unused = reader._insert_shared_rests(staff, plan, [], [rest], 16, None)
    assert not unused
    assert [ev['voice'] for col in measures[0] for ev in col if ev.get('rest')] == (
        [1] if length == 4 else [1, 2])


def test_beam_below_a_staff_line_before_a_sharp():
    staff, bare = _staff()
    notes = []
    for x, y, place, flags in [(80, 75, -2, 1), (122, 67, -1, 1), (165, 80, -2, 0), (225, 88, -3, 1)]:
        stem = dict(direction='up', x=x, end=y, length=32)
        notes.append(dict(cx=x - 5, stems=[stem], place=place, tails={'up': flags}))
    notes[-1]['sign'] = 1
    beams._interrupted_beam(bare, notes, staff)
    assert notes[-2]['tails']['up'] == 0
    cv2.line(bare, (201, 81), (225, 88), 1, 2)
    beams._interrupted_beam(bare, notes, staff)
    assert notes[-2]['tails']['up'] == 1


def test_handwritten_quarter_rest_between_two_unsigned_notes():
    staff, bare = _staff()
    layers = dict(staves=[staff], bare=bare, _handwritten_page=True)
    heads = [dict(staff=0, cx=x) for x in (78, 200)]
    pauses = []
    cv2.polylines(bare, [np.int32([(136, 80), (147, 89), (132, 100), (147, 100), (130, 126)])], False, 1, 2)
    bare[96:98] = 0
    bare[112] = 0
    beams._unbarred(layers, heads, {}, pauses)
    beams._unbarred(layers, heads, {}, pauses)
    rest, = pauses
    assert abs(rest['x'] - 139) < 3 and rest['length'] == 1
    # A flat has a vertical stroke instead of a zigzag.
    bare.fill(0)
    cv2.line(bare, (134, 80), (134, 124), 1, 2)
    cv2.ellipse(bare, (140, 112), (7, 10), 20, 0, 360, 1, 2)
    pauses.clear()
    beams._unbarred(layers, heads, {}, pauses)
    assert not pauses


def _up(x, y, place, flags):
    stem = dict(direction='up', x=x, end=y, length=32)
    return dict(staff=0, cx=x - 5, cy=y + 32, stems=[stem], place=place, tails={'up': flags})


def test_short_flags_on_repeated_notes():
    staff, bare = _staff()
    layers = dict(staves=[staff], bare=bare, _handwritten_page=True)
    left, right = _up(90, 88, -3, 1), _up(165, 88, -3, 0)
    left['sign'] = right['sign'] = 1
    bare[95:106, 99:101] = 1
    beams._unbarred(layers, [left, right], {}, [])
    assert right['tails']['up'] == 0
    bare[95:106, 174:176] = 1
    beams._unbarred(layers, [left, right], {0: [120]}, [])
    assert right['tails']['up'] == 0
    beams._unbarred(layers, [left, right], {}, [])
    assert right['tails']['up'] == 1


@pytest.mark.parametrize('forward', [True, False])
def test_partial_beam_between_downward_steps(forward):
    staff, bare = _staff()
    left, right = _up(90, 80, -2, int(forward)), _up(141, 88, -3, int(not forward))
    source = (left if forward else right)['stems'][0]
    source['marks'] = [dict(right=forward, far=1.45, thick=0.2)]
    beams._handwritten_flags(dict(bare=bare), staff, [left, right])
    assert left['tails'] != right['tails']
    cv2.line(bare, (90, 80), (141, 88), 1, 2)
    if forward:
        bare[:, 128:140] = 0
    else:
        bare[:, 91:107] = 0
    beams._handwritten_flags(dict(bare=bare), staff, [left, right])
    assert left['tails'] == right['tails'] == {'up': 1}
    source['marks'].append(dict(right=not forward, witness=True))
    (right if forward else left)['tails']['up'] = 0
    beams._handwritten_flags(dict(bare=bare), staff, [left, right])
    assert left['tails'] != right['tails']


def test_sloping_double_beam_requires_two_separate_lines():
    staff, bare = _staff()
    row = [_up(60 + 40 * i, 60 + 8 * i, -i, 2 if i < 2 else 1) for i in range(4)]
    cv2.line(bare, (60, 60), (180, 84), 1, 2)
    cv2.line(bare, (60, 70), (100, 78), 1, 2)
    beams._handwritten_flags(dict(bare=bare), staff, row)
    assert [h['tails']['up'] for h in row] == [2, 2, 1, 1]
    cv2.line(bare, (100, 78), (180, 94), 1, 2)
    beams._handwritten_flags(dict(bare=bare), staff, row)
    assert all(h['tails']['up'] == 2 for h in row)
    # A local stem prediction can miss the second beam between stems.
    from scorereader import grammar
    note = dict(length=Fraction(1, 4), head=row[2], voice=1, stem_x=140, stemnet=[0.01, 0.98, 0.01])
    assert grammar.event_log_likelihood(note, Fraction(1, 4)) > grammar.event_log_likelihood(note, Fraction(1, 2))


def test_pale_beam_needs_ink_on_both_sides_of_the_staff_line():
    staff, bare = _staff()
    grey = np.full_like(bare, 255)
    grey[64, :] = 0
    left, right = _up(90, 76, -1, 0), _up(136, 59, 0, 1)
    left['cy'], right['cy'], right['sign'] = 105, 96, -1
    layers = dict(bare=bare, grey=grey)
    beams._handwritten_flags(layers, staff, [left, right])
    assert left['tails']['up'] == 0
    cv2.line(grey, (90, 69), (136, 60), 160, 1)
    beams._handwritten_flags(layers, staff, [left, right])
    assert left['tails']['up'] == 1
