"""Check the pitch and the placement of scanned accidentals."""

import cv2
import numpy as np
import pytest

from scorereader.scan_signs import recover


def test_long_upper_head_with_a_flat_over_a_lower_quarter_note():
    from scorereader.scan_signs import _split_upper_head

    for case in ('separate', 'duplicate', 'extra note', 'no stem', 'no lower note'):
        bare = np.zeros((230, 220), np.uint8)
        bare[37:101, 122:126] = 1
        bare[121:163, 92:96] = 1
        down = dict(x=94, direction='down', end=162)
        top = dict(cx=100, cy=100, sign=-1, tails={'down': 0}, stems=[down], hollow=False)
        low = dict(cx=106, cy=124, tails={'down': 0}, stems=[down], hollow=False)
        row = [top, low]
        if case in ('duplicate', 'extra note'):
            row.append(dict(cx=126, cy=101, tails={'up': 0}, from_handdet=case == 'duplicate'))
        if case == 'no stem':
            bare[:101] = 0
        if case == 'no lower note':
            row.pop()
        duplicate = _split_upper_head(bare, row, top, 24)
        assert duplicate is (row[-1] if case == 'duplicate' else None)
        assert top['sign'] == -1 and low['stems'] == [down]
        assert top['tails'] == ({'up': 0} if case in ('separate', 'duplicate') else {'down': 0})


def test_dotted_half_with_a_sharp_and_a_separate_stem_above():
    from scorereader.scan_signs import _separate_ledger_half

    ink = np.zeros((320, 400), np.uint8)
    ink[50:123, 118:122] = 1
    stem = dict(x=120, end=50, direction='up')
    pair = dict(stems=[stem], dot=True, tails={'up': 0}, hollow=True)
    upper = dict(cx=96, cy=120, y0=110, y1=131, place=-3, **pair)
    lower = dict(cx=101, cy=154, y0=142, ledgers=[153], place=-6, sign=1, **pair)
    next_chord = [dict(cx=260, stems=[stem]), dict(cx=275, stems=[dict(direction='down')])]

    def separate(following):
        low = lower.copy()
        _separate_ledger_half(ink, dict(space=28), [upper, low, *following], upper, low)
        return low.get('half_stemless')

    assert separate(next_chord)
    assert not separate(next_chord[:1])
    ink[122:155, 118:122] = 1
    assert not separate(next_chord)


def test_arrow_points_to_an_open_cue_below_the_melody():
    from scorereader.scan_signs import _cue_arrows

    for case in ('arrow', 'no cue', 'no melody', 'short arc', 'real stem', 'filled cue'):
        bare = np.zeros((250, 280), np.uint8)
        points = [(106, 60), (124, 68), (137, 94), (137, 126), (127, 154), (108, 180)]
        cv2.polylines(bare, [np.int32(points[3:] if case == 'short arc' else points)], False, 1, 3)
        cv2.polylines(bare, [np.int32([(112, 152), (108, 180), (130, 171)])], False, 1, 3)
        end = 100 if case == 'real stem' else 140
        tip = dict(cx=115, cy=165, x0=109, x1=121, tails={'up': 0}, hollow=False,
                   stems=[dict(direction='up', end=end)], crisp_page=True)
        row = [tip]
        if case != 'no melody':
            row.append(dict(cx=87, cy=165, hollow=False, tails={'up': 0}))
        if case != 'no cue':
            row.append(dict(cx=88, cy=185, hollow=case != 'filled cue', stems=[]))
        assert list(_cue_arrows(bare, row, 20)) == ([tip] if case == 'arrow' else [])


def test_tilted_sharp_at_a_half_note_below_the_staff():
    from scorereader.scan_signs import _tilted_ledger_sharp

    for case in ('sharp', 'natural', 'one bar', 'distant', 'high'):
        ink = np.zeros((200, 300), np.uint8)
        for x in (87, 113):
            top = 90 if case == 'natural' and x == 113 else 65
            bottom = 110 if case == 'natural' and x == 87 else 135
            cv2.line(ink, (x, top), (x, bottom), 1, 3)
        for y in (92, 108):
            end = 113 if case == 'one bar' and y == 108 else 132
            cv2.line(ink, (68, y), (end, y), 1, 6)
        note = dict(cx=204 if case == 'distant' else 169, cy=116 if case == 'high' else 100)
        for angle in (15, -20):
            rotated = cv2.warpAffine(ink, cv2.getRotationMatrix2D((100, 100), angle, 1), (300, 200),
                                     flags=cv2.INTER_NEAREST)
            assert _tilted_ledger_sharp(rotated, note, 28) == (case == 'sharp')


def test_natural_in_the_space_above_two_ledger_lines():
    from scorereader.scan_signs import _ledger_naturals

    def read(case):
        ink = np.zeros((480, 320), np.uint8)
        low = dict(staff=0, cx=144, cy=200, place=-1, tails={'down': 1}, hollow=False)
        heads = [low]
        for x in (80, 230):
            heads.append(dict(staff=0, cx=x, cy=108, place=8, ledgers=[108, 128], tails={'up': 1}))
        for y in (100, 310):
            cv2.ellipse(ink, (150, y), (11, 7), -25, 0, 360, 1, -1)
            cv2.line(ink, (161, y), (161, y - 40), 1, 3)
            for yy in (y + 8, y + 28):
                ink[yy - 1:yy + 2, 133:172] = 1
            if y == 100 and case == 'no sign':
                continue
            cv2.rectangle(ink, (124, y - 8), (134, y + 8), 1, 2)
            ink[y - 18:y, 123:126] = 1
            ink[y:y + 20, 133:136] = 1
        if case != 'no sample':
            heads.append(dict(staff=1, cx=150, cy=310, place=9, sign=0, ledgers=[318, 338],
                              hollow=False, tails={'up': 0}))
        if case in ('displaced', 'flat'):
            heads.append(dict(staff=0, cx=148, cy=104, place=8, sign=-1 if case == 'flat' else 0,
                              hollow=False, tails={'up': 0}))
            low['tails'] = {'down': 0}
        layers = dict(bare=ink, staves=[dict(space=20)] * 2,
                      strokes=[dict(slim=case != 'no stem', x=161, y0=60, y1=106)])
        _ledger_naturals(layers, heads)
        return [(n['place'], n['sign'], n['tails']) for n in heads if n['staff'] == 0 and 'sign' in n]

    assert read('missing') == [(9, 0, {'up': 1})]
    assert read('displaced') == [(9, 0, {'up': 0})]
    assert read('flat') == [(8, -1, {'up': 0})]
    for case in ('no sign', 'no stem', 'no sample'):
        assert not read(case)


def test_handwritten_flat_between_two_voices_of_a_unison():
    from scorereader.scan_signs import _dotted_flats

    def read(case):
        ink = np.zeros((260, 570), np.uint8)
        if case != 'no dot':
            cv2.circle(ink, (118, 136), 3, 1, -1)
        if case != 'no flat':
            cv2.line(ink, (129, 128), (129, 166), 1, 2)
            cv2.ellipse(ink, (135, 158), (6, 7), 0, 0, 360, 1, 2)
        half = dict(cx=100, cy=150, place=5, tails={'up': 0}, hollow=True)
        low = [dict(cx=x, cy=150, place=5, tails={'down': 0}, hollow=False) for x in (170, 260, 350, 460)]
        high = dict(cx=462, cy=150, place=5, tails={'up': 0}, hollow=False)
        if case == 'third':
            half['place'] = 7
        _dotted_flats(ink, [half, *low, high], 34, [120] if case == 'bar' else [])
        return half, low[0]

    half, low = read('unison')
    assert low['sign'] == -1 and half['dot']
    assert half['paired_attack'] == low['paired_attack']
    for case in ('no dot', 'no flat', 'bar', 'third'):
        half, low = read(case)
        assert 'sign' not in low and 'paired_attack' not in half


def test_flat_that_touches_a_dotted_half_note_chord():
    from scorereader.scan_signs import _flat_on_shared_stem

    for case in ('both', 'no dot', 'no shaft', 'other stem', 'no opening'):
        layers = _scene()
        ink = layers['bare']
        low = dict(_note(layers, 220, 176, 'up', True), x0=159, x1=255)
        high = dict(_note(layers, 220, 144, 'up', True), dot_near=True)
        if case == 'other stem':
            high['stems'][0]['x'] += 12
        cv2.ellipse(ink, (220, 176), (20, 11), 0, 0, 360, 1, 4)
        cv2.ellipse(ink, (180, 179), (7, 8), 0, 0, 360, 1, -1 if case == 'no opening' else 3)
        if case != 'no shaft':
            cv2.line(ink, (173, 145), (173, 199), 1, 4)
        if case != 'no dot':
            cv2.circle(ink, (280, 144), 9, 1, -1)
        _flat_on_shared_stem(ink, [low, high], 32)
        assert (low.get('sign') == -1) == (case == 'both')
        assert all(bool(n.get('dot')) == (case == 'both') for n in (low, high))


def test_small_flat_before_the_dotted_notes_of_a_chord():
    from scorereader.scan_signs import _dotted_flats

    ink = np.zeros((270, 370), np.uint8)
    cv2.line(ink, (107, 131), (107, 169), 1, 3)
    cv2.ellipse(ink, (115, 159), (7, 7), 0, 0, 360, 1, 3)
    notes = [dict(cx=x, cy=y, tails={direction: flags}, dot=not flags, hollow=False)
             for x, flags in ((170, 0), (297, 1)) for y, direction in ((116, 'up'), (150, 'down'))]
    _dotted_flats(ink, notes, 34, [230])
    assert all('sign' not in n for n in notes)
    _dotted_flats(ink, notes, 34, [])
    assert [n.get('sign') for n in notes] == [None, -1, None, None]


def test_sharp_beside_a_dotted_third():
    from scorereader.scan_signs import _dotted_sharp

    def quarter(x, y, direction):
        return dict(cx=x, cy=y, dot=True, hollow=False, tails={direction: 0},
                    stems=[dict(x=x - 16, end=y + 33, direction=direction)])

    part = quarter(87, 110, 'down')
    low = dict(quarter(100, 110, 'down'), sign=1)
    high = quarter(100, 90, 'up')
    ink = np.zeros((200, 200), np.uint8)
    row = [part, low, high]
    cv2.line(ink, (92, 110), (92, 164), 1, 2)
    cv2.line(ink, (71, 90), (71, 143), 1, 2)
    assert _dotted_sharp(ink, row, low, 20) is None
    cv2.line(ink, (80, 83), (80, 135), 1, 2)
    assert _dotted_sharp(ink, row, low, 20) is part
    assert _dotted_sharp(ink, [part, low], low, 20) is None
    cv2.line(ink, (71, 140), (71, 170), 1, 2)
    assert _dotted_sharp(ink, row, low, 20) is None


def test_clipped_lower_stem_on_the_last_third():
    from scorereader.scan_signs import _signed_thirds

    def read(edge=212, end_bar=False, length=45):
        ink = np.zeros((240, 260), np.uint8)
        staff = dict(space=20, x1=edge, end_bar=end_bar, rows=[40, 60, 80, 100, 120])
        up = dict(direction='up', x=209, end=78, length=42)
        high = dict(cx=200, cy=120, x1=212, place=-4, hollow=False, stems=[up], tails={'up': 0})
        low = dict(high, cy=140, place=-6, sign=0)
        cv2.line(ink, (209, 78), (209, 120), 1, 2)
        cv2.line(ink, (190, 140), (190, 140 + length), 1, 2)
        _signed_thirds(ink, staff, [high, low])
        return high['tails'], low['tails']

    assert read() == ({'up': 0}, {'down': 0})
    assert read(edge=245)[1] == {'up': 0}
    assert read(end_bar=True)[1] == {'up': 0}
    assert read(length=24)[1] == {'up': 0}


def test_shared_quarter_below_a_false_half_note():
    from scorereader.scan_signs import _shared_quarter

    def read(extra=False, strokes=True, other=False, edges=()):
        ink = np.zeros((240, 260), np.uint8)
        first = dict(cx=60, place=1, tails={'up': 0, 'down': 0}, hollow=False)
        note = dict(cx=140, cy=120, place=0, sign=1, hollow=False, tails={'down': 0},
                    stems=[dict(direction='down', x=132, end=170)])
        high = dict(cx=131, cy=108, place=1, hollow=True, tails={'up': 0},
                    stems=[dict(direction='up', x=148, end=64)])
        cv2.line(ink, (132, 120), (132, 170), 1, 2)
        if strokes:
            cv2.line(ink, (148, 64), (148, 120), 1, 2)
        if other:
            cv2.ellipse(ink, (131, 108), (12, 7), -15, 0, 360, 1, 3)
        row = [first, note] + ([high] if extra else [])
        dropped = _shared_quarter(ink, row, note, 20, edges)
        return dropped is high, note['tails']

    assert read() == (False, {'up': 0, 'down': 0})
    assert read(extra=True) == (True, {'up': 0, 'down': 0})
    assert read(extra=True, other=True) == (False, {'down': 0})
    assert read(strokes=False) == (False, {'down': 0})
    assert read(edges=[80]) == (False, {'down': 0})


def test_flag_and_sharp_beside_a_dotted_quarter():
    from scorereader.scan_signs import _sharp_after_dot

    staff = dict(space=20, rows=[60, 80, 100, 120, 140])
    for case in ('sharp', 'no flag', 'no sign', 'no dot', 'existing note', 'no upper note'):
        ink = np.zeros((245, 320), np.uint8)
        lower = dict(cx=90, cy=120, staff=1, tails={'down': 0}, hollow=False, dot=case != 'no dot')
        row = [lower]
        if case != 'no upper note':
            row.append(dict(cx=90, cy=60, tails={'up': 0}, hollow=True))
        if case == 'existing note':
            row.append(dict(cx=200))
        if case != 'no sign':
            for x in (165, 175):
                cv2.line(ink, (x, 84), (x, 137), 1, 2)
            for y in (104, 116):
                cv2.line(ink, (159, y + 2), (181, y - 2), 1, 3)
        cv2.ellipse(ink, (196, 110), (12, 9), -20, 0, 360, 1, -1)
        cv2.line(ink, (185, 110), (185, 164), 1, 2)
        if case != 'no flag':
            cv2.line(ink, (185, 161), (197, 141), 1, 5)
        notes = list(_sharp_after_dot(ink, staff, row, [224]))
        if case == 'sharp':
            note, = notes
            assert note['place'] == -1 and note['sign'] == 1 and note['tails'] == {'down': 1}
        else:
            assert not notes, case


def test_capital_letter_under_an_altered_dotted_half():
    from scorereader.scan_signs import _lyrics_below_half

    bare = np.zeros((240, 600), np.uint8)
    staff = dict(rows=[40, 60, 80, 100, 120], space=20)
    part = dict(cx=102, cy=125, place=-4.5, stems=[dict(direction='down', length=34, end=159)])
    held = dict(cx=122, cy=15, place=6.5, hollow=True, sign=1, dot=True, stems=[dict(direction='down')])

    def found(*other):
        return list(_lyrics_below_half(bare, staff, [part, held, *other], [50, 420]))

    cv2.ellipse(bare, (102, 140), (11, 19), 0, 0, 360, 1, 3)
    cv2.circle(bare, (138, 149), 10, 1, 3)
    assert not found()
    cv2.circle(bare, (171, 149), 10, 1, 3)
    assert found() == [part]
    held.update(place=4, cy=40, sign=None)
    assert found() == [part]
    held.update(place=3, cy=50)
    assert not found()
    held.update(place=4, cy=40)
    assert not found(dict(cx=325))
    part['stems'][0]['end'] = 172
    assert not found()
    part['stems'][0]['end'] = 159
    held['dot'] = False
    assert not found()


def test_short_arc_between_chords_before_a_sharp():
    from scorereader.scan_signs import _slur_under_chord

    def quarter(x, up, down):
        tails = {k: 0 for k, active in [('up', up), ('down', down)] if active}
        return dict(cx=x, cy=90 if up else 112, tails=tails)

    first = [quarter(100, True, False), quarter(100, False, True)]
    arc = dict(quarter(125, True, False), cy=160, place=-4, from_handdet=True,
               stems=[dict(handdet_stem=True, end=136)])
    notes = first + [arc, quarter(171, True, True), dict(quarter(232, False, True), sign=1),
                     quarter(232, True, False), quarter(306, True, False), quarter(306, False, True)]

    def fragments(row):
        return list(_slur_under_chord(row, [60, 340], 20))

    assert fragments(notes) == [arc]
    assert fragments(notes[:-1]) == []
    for change in (dict(sign=0), dict(stems=[dict(handdet_stem=True, end=102)]), dict(place=-2),
                   dict(cy=125), dict(from_handdet=False)):
        assert not fragments(first + [dict(arc, **change)] + notes[3:])


def test_broken_natural_between_ledger_chords():
    from scorereader.scan_signs import _ledger_thirds

    def read(sign=100, lost=False, closed=False):
        ink = np.zeros((240, 320), np.uint8)
        staff = dict(space=20, rows=[40, 60, 80, 100, 120])
        notes = []
        for x, p, high, low in [(60, -6, 140, 140), (132, -5, 130, 150), (206, -7, 120, 140)]:
            notes.append(dict(cx=x, cy=80 - p * 10, y0=70 - p * 10, y1=90 - p * 10, place=p,
                              tails={'up' if p == -7 else 'down': 0}, from_handdet=True, sign=0 if p == -7 else None))
            ink[high - 46:high - 14, x + 8:x + 12] = 1
            if not lost or x != 132:
                ink[low + 11:low + 31, x - 12:x - 8] = 1
        for h in (120, 140):
            cv2.circle(ink, (206, h), 10, 1, -1 if closed else 3)
        ink[146:164, sign:sign + 6] = 1
        return list(_ledger_thirds(ink, staff, notes, [10, 260])), notes

    lower, notes = read()
    assert [(n['place'], n['sign'], n['hollow']) for n in lower] == [(-7, 0, False), (-6, None, True)]
    assert [n['place'] for n in notes] == [-6, -5, -4]
    assert notes[0]['tails'] == {'up': 0, 'down': 0}
    assert all(n['sign'] is None for n in notes)
    assert read(sign=174)[0] == []
    assert read(lost=True)[0] == []
    assert read(closed=True)[0] == []


def test_flat_bowl_below_the_top_of_a_dotted_chord():
    from scorereader.sign_pairs import _flat_groups

    def read(direction, remove_shaft=False, separate=False):
        layers = _scene()
        ink = layers['bare']
        cv2.circle(ink, (175, 80), 8, 1, 4)
        if not remove_shaft:
            cv2.line(ink, (167, 36), (167, 95), 1, 3)
        high = dict(_note(layers, 220, 48 if direction == 'down' else 64, direction, True), sign=-1, dot=True)
        low = dict(_note(layers, 220 if direction == 'down' else 252, 80, direction, direction == 'down'),
                   sign=None)
        if not separate:
            low['stems'] = high['stems']
        _flat_groups(ink, layers['staves'][0], [high, low])
        return high['sign'], low['sign']

    assert read('down') == (None, -1)
    assert read('up') == (None, -1)
    assert read('up', separate=True) == (-1, None)
    assert read('down', remove_shaft=True) == (-1, None)


def test_flat_outside_a_sharp_and_a_lower_flat():
    from scorereader.scan_signs import _displaced_flat

    layers = _scene()
    ink = layers['bare']
    cv2.line(ink, (169, 81), (169, 140), 1, 3)
    cv2.circle(ink, (178, 121), 8, 1, 3)
    cv2.line(ink, (168, 128), (196, 128), 1, 2)

    def read(high=1, low=-1, x=332):
        chord = [dict(_note(layers, u, y, 'up', True), stems=[], sign=sign)
                 for u, y, sign in [(x, 112, high), (294, 128, None), (294, 176, low)]]
        _displaced_flat(ink, layers['staves'][0], chord)
        return chord[1]['sign']

    assert read() == -1
    assert read(high=0) is None
    assert read(low=None) is None
    assert read(x=294) is None
    ink[:110] = 0
    assert read() is None


def test_sharp_in_the_space_above_the_lower_note():
    from scorereader.scan_signs import _sharp_in_second

    for y, offset, move in [(144, 0, True), (160, 0, False), (144, 12, False)]:
        layers = _scene()
        ink = layers['bare']
        for side in (-1, 1):
            cv2.line(ink, (170 + side * 8, y - 36), (170 + side * 8, y + 36), 1, 4)
            cv2.line(ink, (157, y + side * 13), (183, y + side * 13), 1, 7)
        low = dict(_note(layers, 234, 160, 'up'), sign=1)
        high = dict(_note(layers, 266, 144, 'up'), stems=[dict(low['stems'][0])])
        high['stems'][0]['x'] += offset
        _sharp_in_second(ink, layers['staves'][0], [low, high])
        assert low['sign'] == (None if move else 1)
        assert high.get('sign') == (1 if move else None)


def test_sharp_between_two_naturals_on_a_tied_chord():
    layers = _scene()
    bare = layers['bare']
    for x, y in [(218, 112), (186, 176)]:
        cv2.line(bare, (x - 7, y - 39), (x - 7, y + 10), 1, 4)
        cv2.line(bare, (x + 7, y - 10), (x + 7, y + 39), 1, 4)
        for side in [-1, 1]:
            cv2.line(bare, (x - 7, y + side * 10), (x + 7, y + side * 10), 1, 5)
    x = 154
    for side in [-1, 1]:
        cv2.line(bare, (x + side * 7, 108), (x + side * 7, 180), 1, 4)
        cv2.line(bare, (x - 11, 144 + side * 13), (x + 11, 144 + side * 13), 1, 7)

    def read(dotted=False):
        chord = [dict(_note(layers, 260, y, 'up', True), stems=[], sign=sign, tie_start=True,
                      dot=dotted or y > 112, dot_sure=dotted) for y, sign in [(112, 0), (144, None), (176, 0)]]
        recover(layers, chord)
        return chord

    group = read()
    assert [h['sign'] for h in group] == [0, 1, 0]
    assert not any(h['dot'] for h in group)
    assert all(h['dot'] for h in read(True))
    bare[:, 130:170] = 0
    assert read()[1]['sign'] is None


def _scene():
    staff = dict(rows=[64, 96, 128, 160, 192], space=32)
    return dict(staves=[staff], bare=np.zeros((320, 480), np.uint8))


def _note(layers, x, y, direction, hollow=False):
    side = 1 if direction == 'up' else -1
    stem = dict(direction=direction, x=x + 20 * side, end=y - 80 * side)
    return dict(staff=0, staff_ref=layers['staves'][0], cx=x, cy=y, place=(128 - y) / 16,
                stems=[stem], tails={direction: 0}, hollow=hollow)


def _natural(ink, x, y, slant=0.5):
    def point(a, b):
        return round(x + a - slant * b), y + b

    for side in (-1, 1):
        cv2.line(ink, point(side * 13, side * 38), point(side * 13, -side * 12), 1, 5)
        cv2.line(ink, point(-13, side * 12), point(13, side * 12), 1, 5)


def _hand_staff():
    layers = _scene()
    layers['_handwritten_page'] = True
    layers['staves'][0].update(x0=4, x1=468, thick=6, system=0)
    return layers


def test_an_ison_cue_divided_by_a_staff_line_is_not_a_sharp():
    for y in (99, 128):
        layers = _hand_staff()
        bare = layers['bare']
        for x in (246, 262):
            cv2.line(bare, (x + 12, 104), (x - 12, 152), 1, 3)
        for row in (104, 120, 136, 152):
            x = 254 - (row - 128) // 2
            cv2.line(bare, (x - 9, row), (x + 9, row), 1, 3)
        note = _note(layers, 320, 128, 'up')
        note.update(x0=300, x1=340, y0=112, y1=144, dot=False)
        layers.update(ocr_breves=[dict(staff=0, cx=254, cy=y)], ink=bare)
        recover(layers, [note], {0: []})
        assert note.get('sign') == (None if y == 128 else 1)
        assert bool(note.get('preceding_breve')) == (y == 128)


def test_sharp_and_natural_in_a_third():
    from scorereader.scan_signs import _sharp_beside_natural

    layers = _hand_staff()
    bare = layers['bare']
    staff = layers['staves'][0]
    upper = dict(_note(layers, 280, 48, 'up'), sign=0)
    lower = _note(layers, 280, 80, 'down')
    _natural(bare, 233, 48, slant=0)
    for y in (64, 96):
        cv2.line(bare, (182, y), (246, y), 1, 3)
    for x in (190, 205):
        cv2.line(bare, (x, 33), (x, 127), 1, 3)
    row = [upper, lower]
    _sharp_beside_natural(bare, staff, upper, row)
    assert upper['sign'] == 0 and lower['sign'] == 1
    lower['sign'] = None
    bare[:60, :213] = 0
    _sharp_beside_natural(bare, staff, upper, row)
    assert lower['sign'] is None


def test_sharp_touches_an_upper_note_and_a_staff_line():
    from scorereader.scan_signs import _upper_sharp

    layers = _hand_staff()
    bare = layers['bare']
    staff = layers['staves'][0]
    low = _note(layers, 240, 224, 'down')
    row = [low]
    for x in (112, 366):
        row.extend((_note(layers, x, 224, 'down'), _note(layers, x, 160, 'up')))
    # The upper stem and staff line connect the sharp to the note.
    cv2.line(bare, (263, 75), (263, 167), 1, 5)
    cv2.line(bare, (186, 160), (263, 160), 1, 4)
    cv2.line(bare, (219, 184), (263, 167), 1, 6)
    for x in (186, 199):
        cv2.line(bare, (x, 151), (x, 195), 1, 4)
    for y in (167, 185):
        cv2.line(bare, (169, y), (222, y), 1, 5)
    cv2.rectangle(bare, (167, 182), (222, 194), 1, 3)
    assert _upper_sharp(bare, staff, low, row[:-1]) is None
    high = _upper_sharp(bare, staff, low, row)
    assert high and high['sign'] == 1 and high['place'] == -3
    assert high['paired_attack'] == low['paired_attack']
    assert _upper_sharp(bare, staff, low, row + [high]) is None
    bare[:146] = 0
    assert _upper_sharp(bare, staff, low, row) is None


def test_ledger_line_beside_a_low_natural():
    layers = _hand_staff()
    bare = layers['bare']
    _natural(bare, 250, 240)
    cv2.line(bare, (264, 220), (365, 220), 1, 4)
    note = _note(layers, 322, 240, 'up')
    recover(layers, [note])
    assert note['sign'] == 0


def test_natural_beside_a_half_note_that_touches_the_lyrics():
    layers = _hand_staff()
    bare = layers['bare']
    cv2.ellipse(bare, (326, 246), (24, 13), 0, 0, 360, 1, 5)
    cv2.line(bare, (277, 224), (356, 224), 1, 4)
    cv2.line(bare, (319, 261), (319, 282), 1, 3)
    bare[245:247, 297:311] = 0
    row = []
    recover(layers, row)
    assert not row
    _natural(bare, 230, 240)
    recover(layers, row)
    assert not row
    cv2.line(bare, (349, 153), (349, 244), 1, 5)
    recover(layers, row)
    recover(layers, row)
    half, = row
    assert half['place'] == -7 and half['hollow'] and half['sign'] == 0
    assert half['stems'][0]['direction'] == 'up'


def test_broken_flat_needs_the_hook_and_another_flat_on_the_same_pitch():
    from scorereader.scan_signs import _broken_hand_signs

    layers = _hand_staff()
    bare = layers['bare']
    a = _note(layers, 175, 112, 'up')
    b = dict(_note(layers, 350, 112, 'up'), thin=True)
    bare[76:98, 299:305] = 1
    bare[104:125, 297:303] = 1

    def read():
        assert not list(_broken_hand_signs(bare, [a, b], 32, []))
        return b.get('sign')

    a['sign'] = -1
    assert read() is None
    cv2.line(bare, (310, 114), (320, 98), 1, 4)
    a['sign'] = 1
    assert read() is None
    a['sign'] = -1
    assert read() == -1


def test_short_natural_before_a_split_head_requires_a_sharp_in_the_same_bar():
    from scorereader.scan_signs import _broken_hand_signs

    layers = _hand_staff()
    bare = layers['bare']
    a = dict(_note(layers, 150, 112, 'down'), sign=1)
    b = _note(layers, 350, 112, 'down')
    tip = _note(layers, 371, 108, 'down')
    tip['stems'][0].update(x=333, end=144)
    row = [a, b, tip]
    cv2.rectangle(bare, (282, 108), (300, 126), 1, 5)

    def read(edges=()):
        return list(_broken_hand_signs(bare, row, 32, edges))

    assert not read()
    cv2.line(bare, (298, 127), (288, 149), 1, 6)
    assert not read([240])
    assert b.get('sign') is None
    assert read() == [tip]
    assert b['sign'] == 0
    assert not read()


def test_natural_cancels_a_sharp_in_the_same_voice():
    from scorereader.scan_signs import _cancel_sharps

    layers = _hand_staff()
    bare = layers['bare']
    _natural(bare, 310, 144)
    a = dict(_note(layers, 180, 144, 'down'), sign=1)
    b = dict(_note(layers, 380, 144, 'down'), sign=1)
    _cancel_sharps(bare, layers['staves'], [a, b], {0: [211]})
    assert b['sign'] == 1
    _cancel_sharps(bare, layers['staves'], [a, b], {})
    assert (a['sign'], b['sign']) == (1, 0)
    b['sign'] = 1
    cv2.line(bare, (343, 106), (307, 182), 1, 6)
    cv2.line(bare, (315, 106), (277, 182), 1, 6)
    _cancel_sharps(bare, layers['staves'], [a, b], {})
    assert b['sign'] == 1


def test_sharp_under_a_ledger_line_is_not_a_second_stem():
    from scorereader.music import staff_columns
    from scorereader.scan_signs import _sharp_columns

    layers = _hand_staff()
    staff = layers['staves'][0]
    upper = _note(layers, 132, 16, 'up')
    upper['stems'].append(dict(direction='down', x=104, end=84))
    upper['tails']['down'] = 0
    lower = dict(_note(layers, 164, 80, 'down'), sign=1)
    first = _note(layers, 278, 32, 'up')
    second = _note(layers, 309, 80, 'down')
    heads = [upper, lower, first, second]
    for n in heads:
        n.update(x0=n['cx'] - 20, x1=n['cx'] + 20)
    _sharp_columns(heads, staff, [236])
    assert len(upper['stems']) == 2
    upper['stems'][1]['end'] = 132
    _sharp_columns(heads, staff, [])
    assert len(upper['stems']) == 2
    upper['stems'][1]['end'] = 84
    _sharp_columns(heads, staff, [])
    assert [s['direction'] for s in upper['stems']] == ['up']
    assert lower['sign'] == 1
    columns, = staff_columns(staff, heads, [], 32)
    assert [[n['voice'] for n in col] for col in columns] == [[1, 2], [1, 2]]


def test_pencil_circle_across_a_natural():
    for thickness in (2, 7):
        layers = _hand_staff()
        bare = layers['bare']
        _natural(bare, 244, 128)
        cv2.line(bare, (221, 139), (221, 211), 1, thickness)
        ghost = _note(layers, 241, 151, 'down', hollow=True)
        real = _note(layers, 324, 128, 'up')
        row = [ghost, real]
        recover(layers, row)
        if thickness == 2:
            assert row == [real] and real['sign'] == 0
        else:
            # A solid stem can belong to another note. Keep both notes.
            assert row == [ghost, real]


def test_sloped_natural_with_a_broken_crossbar():
    from scorereader.scan_signs import _angled_naturals

    layers = _scene()
    ink = layers['bare']
    first = _note(layers, 250, 144, 'up')
    other = _note(layers, 413, 144, 'up')
    _natural(ink, 190, 144)
    _natural(ink, 350, 144)
    ink[127:138, 351:361] = 0
    other['sign'] = 1
    _angled_naturals(layers, [first, other])
    assert other['sign'] == 1
    first['sign'] = 0
    _angled_naturals(layers, [first, other])
    assert other['sign'] == 0
    # A real sharp has two upper and two lower extensions.
    other['sign'] = 1
    cv2.line(ink, (382, 106), (344, 182), 1, 6)
    cv2.line(ink, (356, 106), (318, 182), 1, 6)
    _angled_naturals(layers, [first, other])
    assert other['sign'] == 1


def test_sloped_natural_and_meter_digit():
    layers = _scene()
    ink = layers['bare']
    first = _note(layers, 145, 144, 'up')
    other = _note(layers, 345, 144, 'up')
    _natural(ink, 80, 144)
    _natural(ink, 280, 144)
    cv2.line(ink, (262, 80), (262, 208), 1, 3)
    recover(layers, [first, other])
    assert first['sign'] == 0
    assert other.get('sign') is None


def test_distant_natural_on_the_same_pitch():
    layers = _scene()
    note = _note(layers, 370, 144, 'up')
    _natural(layers['bare'], 254, 144)
    recover(layers, [note])
    assert note['sign'] == 0


def test_distant_sign_beside_a_clef_or_on_another_pitch():
    for x, y in ((112, 144), (240, 156)):
        layers = _scene()
        note = _note(layers, x + 116, 144, 'up')
        _natural(layers['bare'], x, y)
        recover(layers, [note])
        assert note.get('sign') is None


def test_do_not_copy_a_natural_to_a_second_note():
    layers = _scene()
    notes = [_note(layers, x, 144, 'up') for x in (300, 380)]
    _natural(layers['bare'], 264, 144)
    recover(layers, notes)
    assert notes[0]['sign'] == 0
    assert notes[1].get('sign') is None


def test_ignore_a_loop_in_a_tall_clef_before_a_chord():
    layers = _scene()
    ink = layers['bare']
    _natural(ink, 96, 158)
    # The upper and lower strokes of the clef extend past the staff.
    cv2.line(ink, (102, 120), (102, 23), 1, 6)
    cv2.line(ink, (90, 196), (90, 250), 1, 6)
    notes = [_note(layers, 192, 158, 'down'), _note(layers, 192, 126, 'up')]
    recover(layers, notes)
    assert all(note.get('sign') is None for note in notes)


def test_natural_on_touching_half_notes():
    layers = _scene()
    ink = layers['bare']
    _natural(ink, 100, 144)
    upper = _note(layers, 200, 128, 'up', True)
    lower = _note(layers, 164, 144, 'down', True)
    upper['stems'].extend(lower['stems'])
    for head in (upper, lower):
        cv2.ellipse(ink, (head['cx'], head['cy']), (20, 11), 0, 0, 360, 1, 4)
    heads = [upper]
    recover(layers, heads)
    assert len(heads) == 1
    cv2.line(ink, (144, 144), (144, 224), 1, 4)
    recover(layers, heads)
    assert len(heads) == 2
    assert heads[1]['place'] == -1 and heads[1]['sign'] == 0
    assert heads[0]['paired_attack'] == heads[1]['paired_attack']
    assert [note['stems'][0]['direction'] for note in heads] == ['up', 'down']


def test_parenthesized_natural_on_lower_second():
    layers = _scene()
    ink = layers['bare']
    _natural(ink, 100, 144, slant=0)
    upper = _note(layers, 170, 128, 'up')
    lower = _note(layers, 202, 144, 'down')
    upper['sign'] = 0
    cv2.ellipse(ink, (79, 144), (18, 30), 0, 100, 260, 1, 3)
    recover(layers, [upper, lower])
    assert upper['sign'] == 0 and 'parentheses' not in upper
    cv2.ellipse(ink, (121, 144), (18, 30), 0, -80, 80, 1, 3)
    recover(layers, [upper, lower])
    assert upper['sign'] is None
    assert lower['sign'] == 0 and lower['parentheses']


def test_repeated_sharps_require_ink_inside_one_bar():
    layers = _scene()
    notes = [_note(layers, x, 144, 'down') for x in (90, 190, 290, 390)]
    for note in notes:
        note.update(x0=note['cx'] - 20, x1=note['cx'] + 20, sign=1)
    for x in (234, 246):
        cv2.line(layers['bare'], (x, 108), (x, 180), 1, 3)
    for y in (132, 156):
        cv2.line(layers['bare'], (224, y), (256, y - 4), 1, 5)
    recover(layers, notes, {0: [350]})
    assert [n['sign'] for n in notes] == [1, None, 1, 1]


def test_flat_and_up_stem_correct_a_misspelled_third():
    from unittest.mock import patch

    layers = _scene()
    ink = layers['bare']
    cv2.line(ink, (150, 95), (150, 153), 1, 4)
    cv2.ellipse(ink, (160, 144), (10, 10), 0, 0, 360, 1, 4)
    pair = [_note(layers, 205, y, 'down') for y in (128, 160)]
    for note in pair:
        note.update(x0=185, x1=225, y0=note['cy'] - 15, y1=note['cy'] + 15, sign=1, from_orphan_stem=True)
    scores = np.eye(19)[[10]]
    with patch('scorereader.classify.load_hand_weights', return_value={}), \
            patch('scorereader.classify.load_weights', return_value={}), \
            patch('scorereader.classify.classify_points', return_value=scores):
        recover(layers, pair)
        assert [n['sign'] for n in pair] == [1, 1]
        cv2.line(ink, (226, 32), (226, 112), 1, 4)
        recover(layers, pair)
    assert [n['sign'] for n in pair] == [None, -1]
    assert [n['place'] for n in pair] == [1, -1]
    assert [n['stems'][0]['direction'] for n in pair] == ['up', 'down']


def test_damaged_sharp_at_a_ledger_line_requires_two_checks():
    from unittest.mock import patch

    layers = _scene()
    note = _note(layers, 205, 224, 'down')
    note.update(x0=185, x1=225)
    ink = layers['bare']
    for x in (126, 140):
        cv2.line(ink, (x, 201), (x, 247), 1, 3)
    for y in (216, 234):
        cv2.line(ink, (117, y), (150, y - 6), 1, 3)
    cv2.line(ink, (142, 224), (224, 224), 1, 2)
    sharp = np.eye(19)[[9] * 9]
    with patch('scorereader.classify.load_hand_weights', return_value={}), \
            patch('scorereader.classify.load_weights', return_value={}), \
            patch('scorereader.classify.classify_points', side_effect=[sharp, sharp * 0, sharp, sharp]):
        recover(layers, [note])
        assert note.get('sign') is None
        recover(layers, [note])
    assert note['sign'] == 1


def test_abc_parentheses_keep_one_accidental_per_pitch():
    from bench.audit_markings import page_marks
    from bench.test_abc_roundtrip import assert_abc_markings, parse_abc
    from scorereader.abc_export import to_abc

    def pitch(step, onset=0, **extra):
        return dict(voice=1, step=step, octave=4, onset=onset, length=1, alter=0, **extra)

    chord = [pitch('C'), pitch('E', accidental='natural', parentheses=True)]
    grace = pitch('F', accidental='natural', parentheses=True)
    notes = chord + [pitch('G', 1, accidental='natural', parentheses=True)]
    parts = [[dict(key=0, clef='G', notes=notes, graces=[grace])]]
    abc = to_abc(parts)
    assert abc.splitlines()[-1].count('=') == 3
    assert '[r:()1] [r:()3] [r:()4]' in abc
    assert_abc_markings(parts, parse_abc(abc))
    with np.testing.assert_raises(AssertionError):
        assert_abc_markings(parts, parse_abc(abc.replace('[r:()1] ', '')))
    result = dict(layers=_scene(), notes=[dict(notes[1], bar=0, staff=0, x=172, place=-4)])
    assert page_marks(result)[0]['parentheses'] is True


def _line_scene(*, dotted=False):
    layers = _scene()
    bare = layers['bare']
    layers['strokes'] = [dict(x=240, y0=80, y1=206), dict(x=180, y0=144, y1=205)]
    cv2.line(bare, (240, 80), (240, 196), 1, 3)
    cv2.line(bare, (180, 144), (180, 205), 1, 3)
    cv2.circle(bare, (189, 186), 8, 1, 3)
    cv2.ellipse(bare, (225, 192), (16, 14), 0, 0, 360, 1, -1)
    cv2.ellipse(bare, (231, 186), (5, 3), 0, 0, 360, 0, -1)
    cv2.ellipse(bare, (219, 198), (5, 3), 0, 0, 360, 0, -1)
    if dotted:
        cv2.circle(bare, (262, 176), 5, 1, -1)
    return layers


def test_flat_and_half_note_joined_by_a_line():
    from scorereader.scan_signs import _line_flats

    for dotted in (False, True):
        layers = _line_scene(dotted=dotted)
        row = []
        note, = _line_flats(layers, layers['staves'][0], 0, row)
        assert note['place'] == -4 and note['sign'] == -1
        assert note['hollow'] and note['dot'] == dotted
        assert note['stems'][0]['length'] == 112
        assert not list(_line_flats(layers, layers['staves'][0], 0, row))


def test_half_note_on_a_line_needs_both_openings_and_a_flat():
    from scorereader.scan_signs import _line_flats

    for cut, color in [(np.s_[:170, :200], 0), (np.s_[193:203, 212:227], 1)]:
        layers = _line_scene()
        layers['bare'][cut] = color
        assert not list(_line_flats(layers, layers['staves'][0], 0, []))


def test_lower_flat_in_a_stack_of_thirds():
    from scorereader.scan_signs import _line_flats

    layers = _line_scene()
    bare = layers['bare']
    bare[146:175, 208:239] = bare[178:207, 208:239]
    lower = dict(_note(layers, 220, 176, 'up', True), sign=-1)
    upper = _note(layers, 220, 128, 'up', True)
    row = [upper, lower]
    middle, = _line_flats(layers, layers['staves'][0], 0, row)
    assert lower['place'] == -4 and lower['sign'] == -1
    assert middle['place'] == -2 and middle['sign'] is None
    assert upper['place'] == 0


def test_sharp_touching_a_down_stem_needs_the_split_openings():
    from scorereader.scan_signs import _line_sharps

    for missing in (False, True):
        layers = _line_scene()
        ink = layers['bare']
        ink[:, :206] = 0
        layers['strokes'] = [dict(x=208, y0=184, y1=285)]
        cv2.line(ink, (208, 184), (208, 285), 1, 3)
        for x in (176, 190):
            cv2.line(ink, (x, 150), (x, 234), 1, 4)
        for y in (180, 204):
            cv2.line(ink, (170, y), (196, y), 1, 5)
        if not missing:
            cv2.line(ink, (174, 192), (193, 192), 1, 3)
        result = list(_line_sharps(layers, layers['staves'][0], 0, []))
        if missing:
            assert not result
        else:
            note, = result
            assert note['place'] == -4 and note['sign'] == 1 and note['hollow']
            assert note['stems'][0]['direction'] == 'down'
            cv2.ellipse(ink, (225, 192), (16, 14), 0, 0, 360, 1, -1)
            quarter, = _line_sharps(layers, layers['staves'][0], 0, [])
            assert quarter['place'] == -4 and quarter['sign'] == 1
            assert not quarter['hollow'] and not quarter['hole']
            assert not list(_line_sharps(layers, layers['staves'][0], 0, [quarter]))
            natural = ink.copy()
            natural[:178, 186:197] = natural[207:, 170:181] = 0
            assert not list(_line_sharps(dict(layers, bare=natural), layers['staves'][0], 0, []))
            ink[:, 214:] = 0
            assert not list(_line_sharps(layers, layers['staves'][0], 0, []))


def _printed_octave():
    layers = _scene()
    bare = layers['bare']
    upper = dict(_note(layers, 220, 80, 'up'), sign=-1, x0=205, x1=241, y0=65, y1=95)
    lower = dict(_note(layers, 207, 176, 'up', True), sign=-1, x0=173, x1=241, y0=160, y1=208)
    lower['stems'] = [dict(upper['stems'][0])]
    cv2.ellipse(bare, (224, 192), (16, 14), 0, 0, 360, 1, -1)
    cv2.line(bare, (180, 144), (180, 205), 1, 3)
    cv2.circle(bare, (189, 186), 8, 1, 3)
    return layers, upper, lower


def test_flat_on_a_line_touches_the_lower_head_of_an_octave():
    from scorereader.scan_signs import _octave_flats

    layers, upper, lower = _printed_octave()
    assert not list(_octave_flats(layers['bare'], layers['staves'][0], [upper, lower]))
    assert (upper['place'], lower['place']) == (3, -4)
    assert lower['cy'] == 192 and lower['cx'] == upper['cx']
    assert not lower['hollow'] and lower['sign'] == -1


def test_flat_needs_a_shaft_and_a_head_on_the_same_line():
    from scorereader.scan_signs import _octave_flats

    for cut in (np.s_[:170, :190], np.s_[:, 200:]):
        layers, upper, lower = _printed_octave()
        layers['bare'][cut] = 0
        assert not list(_octave_flats(layers['bare'], layers['staves'][0], [upper, lower]))
        assert lower['place'] == -3


def test_two_open_heads_share_a_stem_but_only_the_lower_one_has_a_flat():
    from scorereader.scan_signs import _octave_flats

    layers, upper, lower = _printed_octave()
    upper['hollow'] = True
    lower['y0'] = 145
    for y in (160, 192):
        cv2.ellipse(layers['bare'], (224, y), (16, 14), 0, 0, 360, 1, -1)
        cv2.ellipse(layers['bare'], (224, y), (11, 6), -25, 0, 360, 0, -1)
    middle, = _octave_flats(layers['bare'], layers['staves'][0], [upper, lower])
    assert middle['sign'] is None and lower['sign'] == -1
    assert middle['place'] == -2 and lower['place'] == -4
    assert middle['hollow'] and lower['hollow']


def test_long_stem_search_above_a_flat_on_a_line():
    from scorereader.scan_signs import _octave_flats

    layers, near, far = _printed_octave()
    near.update(cy=176, place=-3, from_long_stem_grid=True)
    far.update(cy=304, place=-11, cx=220, x0=205)
    assert not list(_octave_flats(layers['bare'], layers['staves'][0], [near, far]))
    assert near['place'] == -4 and near['cy'] == 192
    assert far['place'] == -11 and far['cy'] == 304


def test_flat_pitch_requires_ink_at_the_higher_staff_position():
    from unittest.mock import patch
    from scorereader import scan_signs

    layers = _scene()
    upper = _note(layers, 195, 160, 'up')
    upper.update(sign=-1, x0=177, x1=213, y0=155, y1=165)
    lower = _note(layers, 195, 184, 'down')
    reference = _note(layers, 330, 144, 'up')
    reference.update(sign=-1, x0=310, x1=350, y0=130, y1=158)
    with patch.object(scan_signs, '_flat_place', return_value=-1):
        recover(layers, [upper, lower, reference])
        assert upper['place'] == -2
        cv2.ellipse(layers['bare'], (195, 144), (17, 9), 0, 0, 360, 1, -1)
        recover(layers, [upper, lower, reference])
    assert upper['place'] == -1 and upper['sign'] == -1


def test_accent_above_sharp_and_upstem():
    from scorereader.articulations import detect

    layers = _scene()
    staff = layers['staves'][0]
    staff.update(x0=20, x1=460)
    ink = layers['bare']
    note = _note(layers, 240, 36, 'down')
    note.update(thin=True, x0=217, x1=263, y0=18, y1=54, tails={'down': 1})
    note['stems'][0]['end'] = 208
    cv2.polylines(ink, [np.int32([(219, 20), (261, 36), (219, 52)])], False, 1, 4)
    cv2.ellipse(ink, (240, 176), (20, 14), -20, 0, 360, 1, -1)
    cv2.line(ink, (258, 64), (258, 176), 1, 4)
    # A long stem alone cannot establish the accidental.
    recover(layers, [note])
    assert note['cy'] == 36
    for x in (190, 206):
        cv2.line(ink, (x, 138), (x, 214), 1, 4)
    for y in (165, 187):
        cv2.line(ink, (180, y + 3), (216, y - 3), 1, 6)
    recover(layers, [note])
    assert note['place'] == -3 and note['sign'] == 1
    assert note['tails'] == {'up': 0}
    assert note['stems'][0]['direction'] == 'up'
    marks = detect(layers, [staff], [note])
    assert [(m['mark'], m['target_x']) for m in marks] == [('accent', note['cx'])]


def test_meter_digits_do_not_form_a_sloped_natural():
    layers = _scene()
    ink = layers['bare']
    note = _note(layers, 209, 144, 'up')
    # The lower curve of the three and the diagonal of the four can look like a natural.
    three = np.array([(91, 71), (109, 71), (109, 83), (100, 95), (109, 98), (109, 108), (91, 112)])
    four = np.array([(110, 196), (123, 129), (110, 129), (95, 158), (114, 158)])
    cv2.polylines(ink, [three], False, 1, 11)
    cv2.polylines(ink, [four], False, 1, 6)
    recover(layers, [note])
    assert note.get('sign') is None


def test_flat_touching_a_whole_note_has_no_lower_right_stroke():
    layers = _scene()
    ink = layers['bare']
    notes = []
    for x in (150, 350):
        note = _note(layers, x, 96, 'up', True)
        note.update(sign=0, stems=[], tails={})
        notes.append(note)
        cv2.ellipse(ink, (x, 96), (21, 12), 0, 0, 360, 1, 5)
        cv2.line(ink, (x - 38, 65), (x - 38, 105), 1, 4)
        bowl = np.array([(x - 38, 86), (x - 20, 90), (x - 38, 105)])
        cv2.polylines(ink, [bowl], False, 1, 4)
    cv2.line(ink, (330, 90), (330, 130), 1, 4)
    recover(layers, notes)
    assert [n['sign'] for n in notes] == [-1, 0]


def test_meter_against_a_barline_is_not_a_flat():
    for shaft, edge in ((False, True), (True, True), (False, False)):
        layers = _scene()
        ink = layers['bare']
        note = dict(_note(layers, 200, 48, 'up'), sign=-1)
        cv2.line(ink, (128, 0), (128, 194), 1, 5)
        cv2.ellipse(ink, (137, 67), (9, 11), 0, 0, 360, 1, 3)
        if shaft:
            cv2.line(ink, (152, 8), (152, 60), 1, 3)
            cv2.ellipse(ink, (162, 48), (10, 12), 0, 0, 360, 1, 3)
        recover(layers, [note], {0: [128] if edge else []})
        assert note['sign'] == (-1 if shaft or not edge else None)


def test_natural_and_sharp_on_a_staff_line():
    for sharp in (False, True):
        layers = _scene()
        ink = layers['bare']
        note = dict(_note(layers, 200, 64, 'down'), sign=1)
        _natural(ink, 144, 64, slant=0)
        if sharp:
            for x in (131, 157):
                cv2.line(ink, (x, 26), (x, 102), 1, 5)
        recover(layers, [note])
        assert note['sign'] == int(sharp)


def test_natural_with_a_detached_lower_stroke():
    for tip in (False, True):
        layers = _scene()
        ink = layers['bare']
        note = dict(_note(layers, 200, 128, 'up'), sign=-1)
        cv2.line(ink, (134, 88), (134, 141), 1, 4)
        cv2.line(ink, (154, 95), (154, 144), 1, 4)
        for y in (93, 109, 128, 140):
            cv2.line(ink, (134, y), (154, y), 1, 3)
        if tip:
            cv2.line(ink, (151, 153), (151, 161), 1, 3)
        recover(layers, [note])
        assert note['sign'] == (0 if tip else -1)


def _sharp_on_line(ink, x, y):
    for height in (-32, 0, 32):
        cv2.line(ink, (x - 45, y + height), (x + 45, y + height), 1, 3)
    for side in (-1, 1):
        u = x + side * 10
        cv2.line(ink, (u + 19, y - 38), (u - 19, y + 38), 1, 3)
        cv2.line(ink, (x - 27, y + side * 14), (x + 27, y + side * 14), 1, 3)


def test_handwritten_sharp_on_a_line():
    for hollow in (True, False):
        layers = _scene()
        note = _note(layers, 355, 96, 'up', hollow)
        if hollow:
            note['stems'] = []
        _sharp_on_line(layers['bare'], 285, 96)
        recover(layers, [note])
        assert note['sign'] == 1


def test_sharp_at_the_clef_and_on_a_different_pitch():
    for x, y in ((110, 96), (285, 112)):
        layers = _scene()
        note = _note(layers, x + 70, y, 'up', True)
        _sharp_on_line(layers['bare'], x, 96)
        recover(layers, [note])
        assert note.get('sign') is None


def test_gap_between_a_sharp_and_two_half_notes():
    layers = _scene()
    notes = [_note(layers, 350, y, direction, True) for y, direction in [(96, 'up'), (128, 'down')]]
    gap = _note(layers, 312, 117, 'up', True)
    gap.update(stems=[], x0=291, x1=333)
    _sharp_on_line(layers['bare'], 298, 96)
    notes.append(gap)
    recover(layers, notes)
    assert len(notes) == 2
    assert notes[0]['sign'] == 1
    assert notes[1].get('sign') is None


def test_short_natural_above_a_ledger_line():
    layers = _scene()
    ink = layers['bare']
    note = _note(layers, 350, 224, 'down')
    _natural(ink, 269, 224)
    ink[:193] = 0
    cv2.line(ink, (287, 224), (372, 224), 1, 3)
    recover(layers, [note])
    assert note['sign'] == 0


def _parentheses(ink, x, y, width):
    for side in (-1, 1):
        points = [(x + side * (width - dx), y + dy) for dx, dy in
                  [(8, -14), (3, -9), (0, -3), (0, 3), (3, 9), (8, 14)]]
        cv2.polylines(ink, [np.int32(points)], False, 1, 2)


@pytest.mark.parametrize('sign,side', [('flat', 'above'), ('natural', 'below'), ('sharp', 'above')])
def test_editorial_accidental_keeps_the_written_pitch(sign, side):
    from scorereader import cautionary

    layers = _scene()
    layers['staves'][0].update(rows=[96, 112, 128, 144, 160], space=16)
    ink = layers['bare']
    upper = dict(staff=0, x=200, place=0, voice=1, step='B', octave=4, alter=0, midi=71)
    lower = dict(upper, place=-2, voice=2, step='G', midi=67)
    other = dict(upper, x=233)
    pairs = [(dict(n), n) for n in (upper, lower, other)]
    y = 64 if side == 'above' else 192
    if sign == 'flat':
        cv2.line(ink, (195, y - 21), (195, y + 10), 1, 2)
        path = [(195, y - 4), (199, y - 7), (204, y - 6), (205, y), (202, y + 5), (195, y + 10)]
        cv2.polylines(ink, [np.int32(path)], False, 1, 3)
    elif sign == 'natural':
        cv2.line(ink, (196, y - 20), (196, y + 7), 1, 2)
        cv2.line(ink, (204, y - 7), (204, y + 20), 1, 2)
        for dy in (-6, 7):
            cv2.line(ink, (196, y + dy), (204, y + dy - 2), 1, 3)
    else:
        for direction in (-1, 1):
            x = 200 + 4 * direction
            cv2.line(ink, (x, y - 19), (x, y + 19), 1, 2)
            cv2.line(ink, (191, y + 2 + 6 * direction), (209, y - 2 + 6 * direction), 1, 3)
    cautionary.editorial(layers, pairs)
    assert all('accidental_marks' not in note for _, note in pairs)
    _parentheses(ink, 200, y, 16 if sign == 'flat' else 20)
    cautionary.editorial(layers, pairs)
    for event, note in pairs:
        assert event == note
        assert note['alter'] == 0 and note['midi'] == (67 if note is lower else 71)
        if note is (upper if side == 'above' else lower):
            mark, = note['accidental_marks']
            assert mark['mark'] == sign and mark['placement'] == side and mark['parentheses']
            assert abs(mark['x'] - 200) < 2 and abs(mark['y'] - y) < 2
        else:
            assert 'accidental_marks' not in note


def test_parenthesized_piano_is_not_an_editorial_flat():
    from scorereader import cautionary

    layers = _scene()
    layers['staves'][0].update(rows=[96, 112, 128, 144, 160], space=16)
    ink = layers['bare']
    _parentheses(ink, 200, 64, 16)
    cv2.line(ink, (195, 57), (195, 84), 1, 2)
    cv2.ellipse(ink, (200, 64), (5, 7), 0, 0, 360, 1, 3)
    note = dict(staff=0, x=200, place=0, voice=1)
    cautionary.editorial(layers, [(dict(note), note)])
    assert 'accidental_marks' not in note


def test_parentheses_around_a_known_sharp():
    from scorereader import cautionary

    layers = _scene()
    layers['staves'][0].update(rows=[96, 112, 128, 144, 160], space=16)
    ink = layers['bare']
    sharp = _note(layers, 220, 128, 'up')
    sharp['sign'] = 1
    for side in (-1, 1):
        cv2.line(ink, (182 + 4 * side, 108), (182 + 4 * side, 148), 1, 2)
        cv2.line(ink, (173, 130 + 6 * side), (191, 126 + 6 * side), 1, 3)
    cautionary.recover(layers, [sharp])
    assert not sharp.get('parentheses')
    _parentheses(ink, 182, 128, 18)
    cautionary.recover(layers, [sharp])
    assert sharp['parentheses'] and sharp['sign'] == 1


def test_parenthesized_flat_beside_a_chord():
    from scorereader import cautionary

    layers = _scene()
    layers['staves'][0].update(rows=[96, 112, 128, 144, 160], space=16)
    ink = layers['bare']
    first = _note(layers, 220, 128, 'up')
    other = _note(layers, 220, 144, 'down')
    other['place'] = -2
    cv2.line(ink, (180, 104), (180, 137), 1, 2)
    path = [(180, 125), (184, 121), (189, 121), (190, 127), (187, 132), (180, 137)]
    cv2.polylines(ink, [np.int32(path)], False, 1, 3)
    cautionary.recover(layers, [first, other])
    assert first.get('sign') is None
    _parentheses(ink, 185, 128, 16)
    cautionary.recover(layers, [first, other])
    assert first['parentheses'] and first['sign'] == -1
    assert other.get('sign') is None


def test_slur_and_staff_line_above_a_natural():
    from scorereader.scan_signs import _slur_over_natural

    layers = _scene()
    ink = layers['bare']
    note = dict(_note(layers, 224, 128, 'up'), sign=0)
    slur = dict(_note(layers, 198, 90, 'down', True), x0=172, x1=226)
    slur['stems'][0].update(x=192, end=165)
    cv2.ellipse(ink, (198, 96), (21, 14), 0, 180, 360, 1, 4)
    cv2.line(ink, (164, 96), (235, 96), 1, 3)
    cv2.line(ink, (192, 96), (192, 165), 1, 3)

    def parts():
        return list(_slur_over_natural(ink, [slur, note], 32))

    assert not parts()
    cv2.rectangle(ink, (181, 123), (192, 134), 1, 3)
    assert parts() == [slur]
    slur['stems'][0]['x'] = 178
    assert not parts()
    slur['stems'][0]['x'] = 192
    note['sign'] = -1
    assert not parts()


def test_large_opening_between_a_flat_and_the_stem():
    from scorereader.scan_signs import _flat_enclosures

    layers = _scene()
    image = layers['bare']
    flat = dict(_note(layers, 220, 160, 'up'), sign=-1)
    half = dict(_note(layers, 208, 144, 'up', True), x0=176, x1=240, stems=[dict(flat['stems'][0])])
    cv2.rectangle(image, (176, 128), (240, 160), 1, 4)
    cv2.ellipse(image, (220, 160), (17, 13), 0, 0, 360, 1, -1)

    def find():
        return list(_flat_enclosures(image, [flat, half], 32))

    assert find() == [half]
    half['stems'][0]['x'] += 15
    assert not find()
    half['stems'][0]['x'] -= 15
    cv2.line(image, (208, 128), (208, 160), 1, 3)
    assert not find()


def test_accidental_on_two_fragments_of_the_same_head():
    for duplicate in (None, -1):
        layers = _scene()
        note = _note(layers, 200, 144, 'up')
        note['sign'] = -1
        extra = dict(note, cx=219, sign=duplicate)
        heads = [extra, note]
        recover(layers, heads)
        assert len(heads) == 1
        assert heads[0]['sign'] == -1


def test_natural_on_a_half_note_above_a_lyric():
    layers = _scene()
    note = _note(layers, 200, 240, 'up', hollow=True)
    extra = _note(layers, 190, 247, 'down', hollow=True)
    extra['stems'][0]['end'] = 268
    note['sign'] = extra['sign'] = 0
    heads = [note, extra]
    recover(layers, heads)
    assert heads == [note]


def test_preserve_separate_stems_and_intervals():
    layers = _scene()
    a = _note(layers, 200, 144, 'up')
    a.update(sign=-1, y0=128, y1=160)
    b = _note(layers, 204, 144, 'down')
    c = _note(layers, 220, 144, 'up')
    d = dict(a, cy=176, place=-3, sign=None)
    heads = [a, b, c, d]
    recover(layers, heads)
    assert heads == [a, b, c, d]


def _third(layers, sign):
    upper = _note(layers, 240, 128, 'up')
    lower = _note(layers, 240, 160, 'up')
    lower.update(sign=sign, stems=[dict(upper['stems'][0])])
    upper['stems'].append(_note(layers, 240, 160, 'down')['stems'][0])
    upper['tails']['down'] = 0
    return [upper, lower]


def test_eighth_notes_in_a_third_require_both_flags():
    from scorereader.music import staff_columns
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    staff, bare = layers['staves'][0], layers['bare']
    staff.update(x0=0, x1=480)
    row = _third(layers, 1)
    for note in row:
        note.update(stems=[dict(row[0]['stems'][0])], tails={'up': 1})
    cv2.line(bare, (260, 48), (260, 128), 1, 3)
    cv2.line(bare, (220, 160), (220, 240), 1, 3)
    cv2.line(bare, (260, 58), (282, 91), 1, 10)
    _signed_thirds(bare, staff, row)
    assert row[1]['tails'] == {'up': 1}
    cv2.line(bare, (220, 230), (242, 197), 1, 10)
    _signed_thirds(bare, staff, row)
    assert row[1]['tails'] == {'down': 1}
    [[column]] = staff_columns(staff, row, [], 32)
    assert sorted((n['voice'], n['length'], n['head'].get('sign')) for n in column) == [(1, 0.5, None), (2, 0.5, 1)]


@pytest.mark.parametrize('end', [12, 32])
def test_two_signed_quarters_need_separate_stem_ink(end):
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    staff, bare = layers['staves'][0], layers['bare']
    upper, lower = _third(layers, 1)
    upper.update(stems=upper['stems'][:1], tails={'up': 0}, sign=1)
    upper['stems'][0]['end'] = 12
    lower['stems'][0]['end'] = end
    cv2.line(bare, (260, 12), (260, 128), 1, 3)
    _signed_thirds(bare, staff, [upper, lower])
    assert lower['tails'] == {'up': 0}
    cv2.line(bare, (224, 160), (224, 230), 1, 3)
    _signed_thirds(bare, staff, [upper, lower])
    assert lower['tails'] == {'down': 0}
    assert abs(lower['stems'][0]['x'] - 224) <= 2


def test_short_flag_above_a_lyric_requires_an_open_gap_and_two_more_stems():
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    staff, bare = layers['staves'][0], layers['bare']
    upper, lower = _third(layers, 1)
    upper.update(sign=1, stems=upper['stems'][:1], tails={'up': 1})
    upper['stems'][0].update(marks=[dict(right=True, far=1.2)])
    lower.update(tails={'up': 1})
    row = [upper, lower]
    cv2.line(bare, (226, 160), (226, 203), 1, 7)
    cv2.line(bare, (226, 201), (241, 201), 1, 7)
    cv2.line(bare, (241, 201), (268, 183), 1, 7)
    _signed_thirds(bare, staff, row)
    assert lower['tails'] == {'up': 1}
    for y, direction in ((116, 'up'), (148, 'down')):
        row.append(dict(_note(layers, 380, y, direction), tails={direction: 1}))
    closed = bare.copy()
    closed[170:201, 240:260] = 1
    _signed_thirds(closed, staff, row)
    assert lower['tails'] == {'up': 1}
    _signed_thirds(bare, staff, row)
    assert lower['tails'] == {'down': 1}
    assert lower['stems'][0]['x'] == 226


def test_only_the_note_on_the_ledger_line_takes_the_natural():
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    staff, bare = layers['staves'][0], layers['bare']
    top = _note(layers, 210, 32, 'up')
    top.update(sign=0, x0=194, x1=226, y0=18, y1=46)
    middle = _note(layers, 240, 32, 'down')
    bottom = _note(layers, 240, 64, 'down')
    middle['stems'] = bottom['stems']
    row = [top, middle, bottom]
    cv2.line(bare, (181, 32), (263, 32), 1, 3)
    cv2.ellipse(bare, (240, 32), (18, 14), -20, 0, 360, 1, -1)
    _signed_thirds(bare, staff, row)
    assert top['sign'] == 0 and top['place'] == 6
    cv2.ellipse(bare, (210, 16), (18, 14), -20, 0, 360, 1, -1)
    _signed_thirds(bare, staff, row)
    assert [h['place'] for h in row] == [7, 6, 4]
    assert [h.get('sign') for h in row] == [None, 0, None]
    assert top['cy'] == 16 and top['stems'][0]['length'] == 64
    assert middle['stems'] == bottom['stems']


def test_two_stems_above_a_sharp_require_ink_on_the_ledger_line():
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    staff, bare = layers['staves'][0], layers['bare']
    upper = _note(layers, 240, 192, 'up')
    lower = _note(layers, 224, 230, 'up')
    lower.update(sign=1, x0=207, x1=241, y0=215, y1=245)
    upper['stems'].extend(_note(layers, 240, 224, 'down')['stems'])
    row = [upper, lower]
    cv2.line(bare, (205, 224), (270, 224), 1, 3)
    _signed_thirds(bare, staff, row)
    assert len(upper['stems']) == 2
    cv2.ellipse(bare, (240, 224), (18, 14), -20, 0, 360, 1, -1)
    _signed_thirds(bare, staff, row)
    assert [(h['place'], h['stems'][0]['direction']) for h in row] == [(-4, 'up'), (-6, 'down')]
    assert lower['sign'] == 1 and lower['cx'] == upper['cx']
    assert lower['stems'][0]['length'] == 80
    assert len(upper['stems']) == 1


def test_the_lower_accidental_stays_on_the_down_stem():
    from scorereader.music import staff_columns
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    staff = layers['staves'][0]
    staff.update(x0=0, x1=480)
    for sign in (0, 1, -1):
        row = _third(layers, sign)
        _signed_thirds(layers['bare'], staff, row)
        [[column]] = staff_columns(staff, row, [], 32)
        assert sorted((n['voice'], n['head'].get('sign')) for n in column) == [(1, None), (2, sign)]
        assert row[1]['stems'][0]['length'] == 80


def test_an_accidental_is_not_the_lower_stem():
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    staff, bare = layers['staves'][0], layers['bare']
    row = _third(layers, None)
    row[0]['sign'] = 1
    row[0]['stems'][1].update(end=138)
    _signed_thirds(bare, staff, row)
    assert len(row[0]['stems']) == 2
    cv2.line(bare, (226, 162), (225, 194), 1, 3)
    _signed_thirds(bare, staff, row)
    assert [n['stems'][0]['direction'] for n in row] == ['up', 'down']
    assert row[1]['stems'][0]['end'] > 190


def test_separate_stems_and_different_durations_keep_their_voices():
    from scorereader.scan_signs import _signed_thirds

    layers = _scene()
    for change in (dict(hollow=True), dict(dot=True), dict(tails={'up': 1}),
                   dict(stems=[dict(direction='up', x=259, end=80)])):
        row = _third(layers, 1)
        row[1].update(change)
        _signed_thirds(layers['bare'], layers['staves'][0], row)
        assert [len(n['stems']) for n in row] == [2, 1]


def test_two_stems_on_a_third_when_the_lower_stem_is_short():
    from scorereader.scan_signs import _signed_thirds

    for case in ('both', 'no upper ink', 'no lower ink', 'shared'):
        layers = _scene()
        bare = layers['bare']
        upper = _note(layers, 210, 128, 'up')
        lower = dict(_note(layers, 210, 160, 'up'), sign=1)
        upper['stems'][0]['orphan_symnet'] = case != 'shared'
        lower['stems'] = upper['stems']
        if case != 'no upper ink':
            cv2.line(bare, (230, 128), (230, 36), 1, 5)
        if case != 'no lower ink':
            cv2.line(bare, (199, 160), (199, 204), 1, 9)
        _signed_thirds(bare, layers['staves'][0], [upper, lower])
        assert lower['tails'] == ({'down': 0} if case == 'both' else {'up': 0})


def test_opposite_stem_at_the_right_of_a_flat_third():
    from scorereader.scan_signs import _opposite_stem

    for case in ('both', 'no upper ink', 'no lower ink', 'no sign'):
        layers = _scene()
        bare = layers['bare']
        upper = dict(_note(layers, 220, 128, 'down'), from_handdet=True, sign=None if case == 'no sign' else -1)
        lower = _note(layers, 240, 160, 'down')
        lower['stems'][0].update(orphan_symnet=True)
        upper['stems'] = lower['stems']
        if case != 'no upper ink':
            cv2.line(bare, (252, 128), (252, 44), 1, 5)
        if case != 'no lower ink':
            cv2.line(bare, (220, 160), (220, 215), 1, 4)
        _opposite_stem(layers, upper, lower, layers['staves'][0])
        assert upper['tails'] == ({'up': 0} if case == 'both' else {'down': 0})


def test_shared_stem_needs_ink_on_the_opposite_side():
    from scorereader.scan_signs import _signed_thirds

    for direction in ('up', 'down'):
        layers = _scene()
        staff, bare = layers['staves'][0], layers['bare']
        row = _third(layers, 1)
        shared = next(s for s in row[0]['stems'] if s['direction'] == direction)
        for head in row:
            head.update(stems=[shared], tails={direction: 0})
        _signed_thirds(bare, staff, row)
        assert [n['stems'][0] for n in row] == [shared, shared]
        x, start, end = (220, 160, 260) if direction == 'up' else (260, 128, 28)
        cv2.line(bare, (x, start), (x, end), 1, 3)
        _signed_thirds(bare, staff, row)
        assert [n['stems'][0]['direction'] for n in row] == ['up', 'down']


def _ledger_pair():
    layers = _scene()
    bare, staff = layers['bare'], layers['staves'][0]
    staff.update(rows=[152, 184, 216, 248, 280], x0=0, x1=480)
    whole = dict(cx=240, cy=184, staff=0, place=2, stems=[], hollow=True, dot=False, tails={})
    quarter = dict(_note(layers, 334, 120, 'up'), place=6)
    cv2.line(bare, (190, 120), (271, 120), 1, 4)
    cv2.ellipse(bare, (231, 108), (19, 12), 0, 0, 360, 1, 5)
    cv2.line(bare, (245, 57), (253, 86), 1, 6)
    cv2.line(bare, (154, 80), (163, 123), 1, 6)
    cv2.ellipse(bare, (170, 111), (9, 10), 0, 0, 360, 1, 5)
    return bare, staff, [whole, quarter]


def test_a_flat_and_a_ledger_line_above_a_whole_note():
    from scorereader.music import staff_columns
    from scorereader.scan_signs import _flat_halves

    bare, staff, row = _ledger_pair()
    added, = _flat_halves(bare, staff, row, [])
    assert added['sign'] == -1 and added['place'] == 7
    row.append(added)
    assert not list(_flat_halves(bare, staff, row, []))
    [bar] = staff_columns(staff, row, [], 32)
    assert sorted((n['voice'], n['length']) for n in bar[0]) == [(1, 2), (2, 4)]


def test_a_broken_ledger_note_requires_the_flat_stem_and_next_note():
    from scorereader.scan_signs import _flat_halves

    bare, staff, row = _ledger_pair()
    assert not list(_flat_halves(bare, staff, row, [295]))
    assert not list(_flat_halves(bare, staff, row[:1], []))
    for left, top, right, bottom in ((140, 60, 189, 132), (228, 45, 266, 92), (180, 117, 282, 124)):
        sample = bare.copy()
        sample[top:bottom, left:right] = 0
        assert not list(_flat_halves(sample, staff, row, []))


@pytest.mark.parametrize('hollow', (True, False))
def test_detached_downstem_below_a_displaced_third(hollow):
    from scorereader.scan_signs import _displaced_thirds

    def read(stroke, shift=0):
        layers = _scene()
        ink = layers['bare']
        high = _note(layers, 188, 128, 'up', hollow)
        low = dict(_note(layers, 212, 160, 'up', hollow), sign=1)
        low['stems'] = high['stems'][:]
        down = dict(direction='down', x=179, end=244)
        if hollow:
            high['stems'].append(down)
            high['tails']['down'] = 0
        cv2.line(ink, (208, 48), (208, 112), 1, 4)
        if stroke:
            cv2.line(ink, (179 + shift, 182), (179 + shift, 244), 1, 4)
        _displaced_thirds(ink, [high, low], 32)
        return high['tails'], low['tails']

    assert read(True) == ({'up': 0}, {'down': 0})
    assert read(False)[1] == {'up': 0}
    assert read(True, -30)[1] == {'up': 0}


def test_flat_on_an_upper_chord_note_with_a_detached_stem():
    from scorereader.scan_signs import _signed_overlaps

    layers = _scene()
    ink = layers['bare']
    note = dict(_note(layers, 176, 128, 'down'), sign=-1)
    upper = _note(layers, 188, 128, 'up')
    lower = _note(layers, 176, 160, 'down')
    upper['stems'][0]['orphan_symnet'] = True
    note['stems'][0]['end'] = lower['stems'][0]['end']
    ink[176:241, 155:158] = 1
    row = [note, lower, upper]
    assert not list(_signed_overlaps(ink, row, 32))
    ink[49:102, 207:210] = 1
    assert not list(_signed_overlaps(ink, [note, upper], 32))
    assert list(_signed_overlaps(ink, row, 32)) == [upper]
    assert note['tails'] == {'up': 0}
    assert lower['tails'] == {'down': 0}


def test_check_the_ink_before_splitting_a_signed_unison():
    from scorereader.scan_signs import _signed_overlaps

    def read(wide=False, down=False, extra=False):
        ink = _scene()['bare']
        hand = dict(_note(_scene(), 200, 160, 'down'), from_handdet=True, sign=1)
        hand['stems'][0].update(handdet_stem=True, lost=True)
        up = dict(_note(_scene(), 188 if wide else 200, 144 if wide else 160, 'up'), x0=148, x1=224)
        up['stems'][0].update(x=220, end=69)
        cv2.ellipse(ink, (200, 160), (18, 11), 0, 0, 360, 1, -1)
        cv2.line(ink, (220, 69), (220, 160), 1, 4)
        if wide:
            up.update(tails={'up': 0, 'down': 0})
            up['stems'].append(dict(direction='down', x=180, end=241))
        if extra:
            cv2.ellipse(ink, (188, 144), (15, 11), 0, 0, 360, 1, -1)
        if down:
            cv2.line(ink, (180, 160), (180, 241), 1, 4)
        drop = list(_signed_overlaps(ink, [hand, up], 32))
        return [h['tails'] for h in drop], hand, up

    dropped, _, up = read()
    assert dropped == [{'down': 0}] and up['sign'] == 1
    assert not read(down=True)[0]
    dropped, hand, _ = read(wide=True, down=True)
    assert dropped == [{'up': 0, 'down': 0}]
    assert hand['tails'] == {'up': 0, 'down': 0}
    assert not read(wide=True, down=True, extra=True)[0]
    assert not read(wide=True)[0]


def test_cut_edge_removes_the_upstem_after_a_dotted_half_chord():
    from scorereader.scan_signs import _signed_thirds

    def read(edge=326, join=False, dotted=True):
        layers = _scene()
        ink = layers['bare']
        staff = dict(layers['staves'][0], x1=edge)
        upper = dict(_note(layers, 310, 144, 'down'), sign=-1, x1=324, y1=155)
        lower = dict(_note(layers, 310, 176, 'down'), x1=325, y0=165)
        upper['stems'] = lower['stems']
        before = [dict(_note(layers, 150, y, side, True), dot=dotted)
                  for y, side in ((144, 'up'), (208, 'down'))]
        cv2.line(ink, (290, 144 if join else 176), (290, 256), 1, 4)
        _signed_thirds(ink, staff, [*before, upper, lower])
        return upper['tails'], lower['tails']

    assert read() == ({'up': 0}, {'down': 0})
    assert read(edge=360)[0] == {'down': 0}
    assert read(join=True)[0] == {'down': 0}
    assert read(dotted=False)[0] == {'down': 0}


def test_filled_flat_with_a_short_left_shaft_before_an_upper_quarter():
    from scorereader.scan_signs import _flat_strokes

    for case in ('detected', 'floating', 'no bowl', 'long stem', 'no shaft', 'barline'):
        layers = _scene()
        ink = layers['bare']
        upper = _note(layers, 264, 144, 'up')
        lower = _note(layers, 262, 176, 'down')
        part = _note(layers, 184, 145, 'up')
        part['stems'][0].update(x=174, end=56 if case == 'long stem' else 94, floating=True)
        if case == 'detected':
            upper['sign'] = -1
            part['stems'][0].update(handdet_stem=True, floating=False)
        if case != 'no shaft':
            cv2.line(ink, (174, 94), (174, 155), 1, 5)
        if case != 'no bowl':
            cv2.rectangle(ink, (174, 132), (199, 151), 1, -1)
        edges = [229] if case == 'barline' else []
        found = list(_flat_strokes(ink, [upper, lower, part], 32, edges))
        if case in ('detected', 'floating'):
            assert found == [part] and upper['sign'] == -1
        else:
            assert not found and upper.get('sign') is None


def test_flat_shaft_is_not_a_separate_stem_before_a_handwritten_chord():
    from scorereader.scan_signs import _flat_strokes

    for case in ('flat', 'missing chord stem', 'separate note', 'barline'):
        layers = _scene()
        ink = layers['bare']
        upper = _note(layers, 264, 144, 'up')
        lower = _note(layers, 262, 176, 'down')
        part = dict(_note(layers, 184, 145, 'up'), from_handdet=True)
        part['stems'][0].update(x=174, end=94, handdet_stem=True)
        cv2.line(ink, (174, 94), (174, 155), 1, 5)
        cv2.rectangle(ink, (174, 132), (199, 151), 1, -1)
        if case != 'missing chord stem':
            cv2.line(ink, (284, 48), (284, 144), 1, 4)
        if case == 'separate note':
            cv2.line(ink, (204, 52), (204, 145), 1, 4)
        edges = [228] if case == 'barline' else []
        found = list(_flat_strokes(ink, [upper, lower, part], 32, edges))
        if case == 'flat':
            assert found == [part] and upper['sign'] == -1
        else:
            assert not found and upper.get('sign') is None


def test_short_flat_before_two_offset_heads():
    from scorereader.scan_signs import _flat_strokes

    layers = _scene()
    ink = layers['bare']
    upper = dict(_note(layers, 264, 144, 'up'), sign=-1)
    lower = _note(layers, 278, 176, 'down')
    part = _note(layers, 184, 144, 'up')
    part['stems'][0].update(x=181, end=93, handdet_stem=True)
    row = [part, upper, lower]
    cv2.line(ink, (181, 93), (181, 155), 1, 5)
    assert not list(_flat_strokes(ink, row, 32, []))
    cv2.rectangle(ink, (181, 132), (205, 151), 1, -1)
    assert list(_flat_strokes(ink, row, 32, [])) == [part]
    assert not list(_flat_strokes(ink, row, 32, [217]))
    upper['sign'] = None
    assert not list(_flat_strokes(ink, row, 32, []))


def test_centered_flat_shaft_before_a_chord_does_not_add_a_beat():
    from scorereader.scan_signs import _flat_strokes

    layers = _scene()
    ink = layers['bare']
    upper = dict(_note(layers, 264, 144, 'up'), sign=-1)
    lower = _note(layers, 262, 176, 'down')
    part = _note(layers, 184, 145, 'up')
    part['stems'][0].update(x=184, end=82, handdet_stem=True)
    row = [lower, upper, part]

    def fragments(edges=()):
        return list(_flat_strokes(ink, row, 32, edges))

    assert not fragments()
    cv2.line(ink, (184, 82), (184, 151), 1, 3)
    assert fragments() == [part]
    assert not fragments([221])
    assert not list(_flat_strokes(ink, [upper, part], 32, []))
    cv2.line(ink, (201, 67), (201, 143), 1, 3)
    assert not fragments()


def test_extra_detection_between_a_flat_and_an_eighth_above_a_half_note():
    from scorereader.scan_signs import _extra_flat_attacks

    layers = _scene()
    ink = layers['bare']
    part = dict(_note(layers, 208, 144, 'up'), tails={'up': 1}, from_handdet=True)
    part['stems'][0]['handdet_stem'] = True
    note = dict(_note(layers, 240, 144, 'up'), sign=-1, tails={'up': 1})
    half = _note(layers, 240, 222, 'down', hollow=True)
    row = [part, half, note]

    def extras(edges=()):
        return list(_extra_flat_attacks(ink, row, 32, edges))

    cv2.line(ink, (260, 144), (260, 61), 1, 4)
    assert not extras()
    cv2.ellipse(ink, (178, 144), (7, 9), 0, 0, 360, 1, 3)
    assert extras() == [part]
    assert not extras([226])
    assert not list(_extra_flat_attacks(ink, [part, note], 32, []))
    cv2.line(ink, (226, 144), (226, 61), 1, 4)
    assert not extras()


def test_flat_shaft_next_to_a_barline_or_a_beamed_head():
    from scorereader.scan_signs import _merged_flats

    staff = dict(rows=[40, 60, 80, 100, 120])
    staff['space'] = 20
    flat = dict(x=150, y0=54, y1=92)
    bar = dict(x=126, y0=41, y1=121)
    half = dict(cx=144, cy=70, x0=124, x1=165, stems=[dict(x=126, end=121)], hollow=True, tails={'down': 0})
    note = dict(cx=200, cy=80, hollow=False, sign=-1, stems=[dict(x=214, end=25)], tails={'up': 0})

    def fragments(strokes, left, right):
        return list(_merged_flats(strokes, staff, [left, right]))

    assert fragments([bar, flat], half, note) == [half]
    assert not fragments([bar], half, note)
    assert not fragments([dict(bar, y0=68), flat], half, note)
    assert not fragments([bar, flat], dict(half, sign=0), note)
    shaft = dict(flat, x=172)
    stroke = dict(x=218, y0=26, y1=81)
    wide = dict(cx=186, cy=78, x0=158, x1=217, hollow=False, stems=[dict(x=218, end=26)], tails={'up': 1})
    right = dict(note, tails={'up': 1}, stems=[dict(x=211, end=35, handdet_stem=True)])
    assert not fragments([shaft, stroke, dict(stroke, x=210)], wide, right)
    assert not fragments([shaft, stroke], dict(wide, cy=68), right)
    assert fragments([shaft, stroke], wide, right) == [wide]
    assert right['stems'] == wide['stems']


def test_short_stroke_of_a_flat_does_not_add_a_beat():
    from scorereader.scan_signs import _sign_fragments

    layers = _scene()
    note = dict(_note(layers, 264, 144, 'up'), sign=-1)
    part = _note(layers, 239, 145, 'up')
    part['stems'][0].update(x=215, end=93)
    assert list(_sign_fragments([note, part], 32, [])) == [part]
    assert not list(_sign_fragments([note, part], 32, [248]))
    part['stems'][0].update(x=259)
    assert not list(_sign_fragments([note, part], 32, []))


def test_slanted_sharp_with_a_short_stroke_below_the_crossbars():
    from scorereader.scan_signs import _sign_fragments

    layers = _scene()
    note = dict(_note(layers, 264, 176, 'up'), sign=1)
    part = dict(_note(layers, 206, 178, 'down'), x0=183, x1=229, y0=155, y1=199)
    part['stems'][0].update(x=195, end=223)
    assert list(_sign_fragments([part, note], 32, [])) == [part]
    assert not list(_sign_fragments([part, note], 32, [235]))
    assert not list(_sign_fragments([dict(part, y1=185), note], 32, []))
    assert not list(_sign_fragments([part, dict(note, sign=-1)], 32, []))
    part['stems'][0]['end'] = 252
    assert not list(_sign_fragments([part, note], 32, []))


def test_keep_a_note_with_its_own_stem_before_a_sharp():
    from scorereader.scan_signs import _sign_fragments

    layers = _scene()
    note = dict(_note(layers, 264, 176, 'up'), sign=1)
    part = _note(layers, 222, 174, 'up')
    part['stems'][0].update(x=226, end=139)
    assert list(_sign_fragments([part, note], 32, [])) == [part]
    part['stems'][0].update(end=90)
    assert not list(_sign_fragments([part, note], 32, []))


def test_sixteenth_rest_before_a_note_is_not_a_natural():
    from scorereader.scan_signs import _rest_naturals

    for case in ('two bulbs', 'upright', 'gap', 'weak', 'flat', 'other staff'):
        bare = np.zeros((180, 230), np.uint8)
        cv2.line(bare, (101, 64), (82, 118), 1, 3)
        for x, y in [(83, 68), (77, 88)]:
            cv2.circle(bare, (x, y), 6, 1, -1)
            cv2.line(bare, (x, y + 5), (x + 15, y + 2), 1, 2)
        if case == 'upright':
            bare[62:102, 105:108] = 1
        rest = dict(staff=int(case == 'other staff'), x=86, x0=70, x1=102, top=62, bottom=118,
                    neural=True, kind='16th', prob=0.65 if case == 'weak' else 0.998)
        note = dict(staff=0, x0=130 if case == 'gap' else 110, cy=80, sign=-1 if case == 'flat' else 0,
                    notenet=dict(acc=[0.01, 0, 0, 0.99]))
        _rest_naturals(bare, [note], [rest], 20)
        if case == 'two bulbs':
            assert note.get('sign') is None
        else:
            assert note['sign'] == (-1 if case == 'flat' else 0)
