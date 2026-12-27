"""Keep small flagged notes separate from accidentals and timed notes."""

import cv2
import numpy as np

from scorereader import scan_graces


def _score(sign=-1):
    image = np.zeros((128, 224), np.uint8)
    staff = dict(rows=[24, 44, 64, 84, 104], space=20)
    note = dict(staff=0, cx=160, cy=64, place=0, sign=sign, hollow=False)
    if sign == -1:
        cv2.line(image, (136, 39), (136, 74), 1, 2)
        cv2.ellipse(image, (130, 74), (6, 5), -20, 0, 360, 1, -1)
        cv2.polylines(image, [np.array([(136, 40), (145, 50), (143, 60)])], False, 1, 2)
        cv2.ellipse(image, (144, 82), (14, 8), 0, 15, 175, 1, 1)
    else:
        cv2.ellipse(image, (130, 53), (8, 6), -20, 0, 360, 1, -1)
        cv2.ellipse(image, (130, 64), (7, 8), 0, 0, 360, 1, 2)
        cv2.polylines(image, [np.array([(124, 70), (129, 83), (135, 70)])], False, 1, 2)
    return dict(bare=image, staves=[staff]), note


def _flagged_pair(slash=True):
    staff = dict(rows=[50, 70, 90, 110, 130], space=20, _printed_photocopy=True)
    image = np.zeros((160, 240), np.uint8)
    cv2.ellipse(image, (80, 90), (8, 6), -20, 0, 360, 1, -1)
    cv2.line(image, (87, 45), (87, 90), 1, 2)
    cv2.polylines(image, [np.array([(87, 45), (98, 64), (99, 80)])], False, 1, 2)
    if slash:
        cv2.line(image, (81, 71), (100, 55), 1, 2)
    small = dict(staff=0, cx=80, cy=90, x0=72, x1=88, y0=84, y1=96, sign=-1, place=0,
                 hollow=False, tails={'up': 1}, stems=[dict(direction='up', x=87, end=45)])
    main = dict(staff=0, cx=125, cy=100, x0=113, x1=137, sign=None, place=-1, hollow=False)
    return dict(bare=image, staves=[staff]), [small, main]


def test_parenthesized_starting_notes_need_both_sides_and_a_second_example():
    bare = np.zeros((370, 450), np.uint8)
    heads = []
    layers = dict(staves=[], bare=bare, _handwritten_page=True)
    for i, y in enumerate((130, 300)):
        layers['staves'].append(dict(x0=0, space=20, rows=list(range(y - 90, y, 20)), system=i))
        first = dict(staff=i, cx=120, cy=y, x0=100, x1=140, place=-5, hollow=True, stems=[], tails={})
        if i:
            first['stems'] = [dict(direction='down', x=101, end=y + 28)]
        second = dict(first, cx=160, x0=148, x1=172, hollow=False, tails={'up': 1},
                      stems=[dict(direction='up', x=171, end=y - 50)])
        heads.extend((first, second, dict(second, cx=310, x0=297, x1=323, tails={'up': 0})))
        cv2.ellipse(bare, (102, y), (18, 21), 0, 100, 260, 1, 4)
        cv2.ellipse(bare, (176, y), (20, 21), 0, -80, 80, 1, 4)
    graces = []
    scan_graces.recover(layers, heads[:3], graces)
    assert not graces
    bare[288:312, 180:220] = 0
    scan_graces.recover(layers, heads, graces)
    assert not graces and len(heads) == 6
    cv2.ellipse(bare, (176, 300), (20, 21), 0, -80, 80, 1, 4)
    scan_graces.recover(layers, heads, graces)
    assert [n['cx'] for n in heads] == [310, 310]
    assert [n.get('whole_cue', False) for n in graces] == [True, False] * 2
    assert not any(n['slash'] for n in graces)


def test_opening_whole_and_slashed_pitch_cue_before_a_flat():
    bare = np.zeros((220, 340), np.uint8)
    staff = dict(rows=[45, 70, 95, 120, 145], system=0, space=25)
    layers = dict(staves=[staff], bare=bare)
    whole = dict(staff=0, cx=70, cy=170, x0=54, x1=86, place=-6, hollow=True, stems=[], tails={})
    stem = dict(x=135, end=58, direction='up')
    cue = dict(staff=0, cx=125, cy=120, x0=114, x1=136, place=-2, hollow=True, stems=[stem], tails={'up': 0})
    fragment = dict(cue, cx=134, cy=81, place=1, tails={'down': 1}, stems=[dict(direction='down', x=124, end=121)])
    main = dict(staff=0, cx=210, cy=107, x0=195, x1=225, place=-1, hollow=False, sign=-1,
                stems=[dict(direction='up', x=221, end=19)], tails={'up': 0})
    cv2.line(bare, (135, 58), (135, 120), 1, 2)
    cv2.line(bare, (118, 77), (146, 63), 1, 6)
    heads = [whole, cue, fragment, main]
    graces = []
    scan_graces._pitch_cues(layers, heads, graces, set())
    assert not graces
    cv2.line(bare, (118, 89), (146, 75), 1, 6)
    scan_graces._pitch_cues(layers, [whole, cue, dict(fragment, sign=0), main], graces, set())
    assert not graces
    scan_graces.recover(layers, heads, graces)
    assert heads == [main]
    assert main['sign'] == -1
    assert graces == [dict(staff=0, cx=70, cy=170, place=-6, whole_cue=True, slash=False),
                      dict(staff=0, cx=125, cy=120, place=-2, pitch_cue=True)]


def test_pitch_cue_needs_two_strokes_and_a_smaller_opening_note():
    bare = np.zeros((170, 260), np.uint8)
    staff = dict(rows=[45, 70, 95, 120, 145], system=0, space=25)
    layers = dict(staves=[staff], bare=bare)
    stem = dict(x=90, end=58, direction='up')
    cue = dict(staff=0, cx=80, cy=120, x0=69, x1=91, place=-2, hollow=True, stems=[stem], tails={'up': 0})
    main = dict(staff=0, cx=160, cy=107, x0=145, x1=175, place=-1, hollow=False,
                stems=[dict(direction='up', x=171, end=19)], tails={'up': 0})
    cv2.line(bare, (90, 58), (90, 120), 1, 2)
    cv2.line(bare, (73, 77), (101, 63), 1, 6)
    graces = []
    heads = [cue, main]
    scan_graces.recover(layers, heads, graces)
    assert not graces and heads == [cue, main]
    cv2.line(bare, (73, 89), (101, 75), 1, 6)
    scan_graces.recover(layers, [dict(cue, x0=60), main], graces)
    assert not graces
    scan_graces.recover(layers, heads, graces)
    assert heads == [main]
    assert graces == [dict(staff=0, cx=80, cy=120, place=-2, pitch_cue=True)]


def test_crossed_note_inside_a_beam_does_not_extend_the_first_eighth():
    staff = dict(rows=[50, 70, 90, 110, 130], space=20, _printed_photocopy=True)
    ink = np.zeros((160, 240), np.uint8)
    left = dict(direction='up', x=80, end=28, marks=[dict(right=True, beam=True)])
    right = dict(direction='up', x=158, end=28, marks=[dict(right=False, beam=True)])
    first = dict(cx=69, cy=100, staff=0, hollow=False, stems=[left], tails={'up': 1}, dot=True)
    second = dict(first, cx=147, stems=[right], dot=False)
    layers = dict(staves=[staff], bare=ink)
    graces = []
    cv2.ellipse(ink, (106, 90), (5, 4), -20, 0, 360, 1, -1)
    scan_graces.recover(layers, [first, second], graces)
    assert first['dot'] and not graces
    cv2.line(ink, (112, 54), (112, 90), 1, 2)
    cv2.line(ink, (112, 57), (119, 69), 1, 2)
    scan_graces.recover(layers, [first, second], graces)
    assert first['dot'] and not graces
    cv2.line(ink, (107, 74), (128, 61), 1, 2)
    scan_graces.recover(layers, [first, second], graces)
    assert not first['dot']
    grace, = graces
    assert grace['slash'] and grace['place'] == 0
    assert abs(grace['cx'] - 106) < 2
    first['dot'] = True
    scan_graces.recover(layers, [first, second], graces)
    assert not first['dot'] and len(graces) == 1


def test_crossed_eighth_preserves_its_flat_on_the_grace_note():
    layers, heads = _flagged_pair()
    graces = []
    scan_graces.recover(layers, heads, graces)
    assert len(heads) == 1 and heads[0]['cx'] == 125
    assert graces == [dict(staff=0, cx=80, cy=90, place=0, slash=True, sign=-1)]


def test_keep_eighth_without_a_slash_or_a_larger_main_note():
    for slash in (False, True):
        layers, heads = _flagged_pair(slash)
        if slash:
            heads[1].update(x0=117, x1=133)
        graces = []
        scan_graces.recover(layers, heads, graces)
        assert len(heads) == 2 and not graces


def test_small_head_moves_from_timed_notes_to_grace_notes():
    layers, note = _score()
    small = dict(staff=0, cx=130, cy=74, x0=124, x1=136, sign=None, hollow=False)
    heads = [small, note]
    graces = []
    scan_graces.recover(layers, heads, graces)
    assert heads == [note]
    assert note['sign'] is None
    assert len(graces) == 1
    assert graces[0]['place'] == -1
    assert graces[0]['slash'] is False


def test_keep_large_timed_head():
    layers, note = _score()
    large = dict(staff=0, cx=130, cy=74, x0=117, x1=143, sign=None, hollow=False)
    heads = [large, note]
    graces = []
    scan_graces.recover(layers, heads, graces)
    assert heads == [large, note]
    assert note['sign'] == -1
    assert not graces


def test_keep_flat_without_the_slur():
    layers, note = _score()
    layers['bare'][81:] = 0
    graces = []
    scan_graces.recover(layers, [note], graces)
    assert note['sign'] == -1
    assert not graces


def test_keep_only_one_grace_with_a_crossed_flag():
    layers, note = _score(1)
    grace = dict(staff=0, cx=130, cy=54, place=1)
    graces = [grace]
    scan_graces.recover(layers, [note], graces)
    assert note['sign'] is None
    assert graces == [grace]
    assert grace['slash'] is True


def test_quarter_rest_before_a_barline_does_not_add_a_grace_note():
    for case in ('center', 'lower rest', 'other staff', 'pitch cue', 'main note', 'weak', 'offset'):
        staff = dict(rows=[60, 80, 100, 120, 140], space=20)
        layers = dict(staves=[staff], bare=np.zeros((200, 260), np.uint8))
        rests = [dict(staff=int(case == 'other staff'), x=113 if case == 'offset' else 100, kind='quarter',
                      top=49, bottom=113, prob=0.6 if case == 'weak' else 0.998, neural=True)]
        grace = dict(staff=0, cx=100, cy=141 if case == 'lower rest' else 101, place=0)
        if case == 'pitch cue':
            grace['pitch_cue'] = True
        notes = [dict(staff=0, cx=131 if case == 'main note' else 195, cy=90, x0=183,
                      x1=207, stems=[], hollow=False, sign=None, tails={}, place=1)]
        group = [grace]
        scan_graces.recover(layers, notes, group, bars={0: [30, 160, 230]}, rests=rests)
        assert group == ([] if case in ('center', 'lower rest') else [grace])
