"""Check note fragments in handwritten melodies."""

import cv2
import numpy as np

from scorereader import scan_fragments


def test_opening_group_with_two_sloping_beams():
    for case in ('two', 'single', 'broken', 'no sign', 'two quarters'):
        ink = np.zeros((240, 560), np.uint8)
        row = []
        for j in range(6):
            x, y = 64 + 80 * j, 42 + 8 * j
            stem = dict(x=x, end=y if j else 69, direction='up')
            row.append(dict(cx=x - 12, hollow=j == 4, stems=[stem], tails={'up': int(j < 4)}))
            cv2.line(ink, (x, y), (x, y + 60), 1, 3)
        cv2.line(ink, (64, 42), (304, 66), 1, 4)
        if case != 'single':
            end = (224, 68) if case == 'broken' else (304, 76)
            cv2.line(ink, (64, 52), end, 1, 4)
        if case != 'no sign':
            row[2]['sign'] = -1
        if case == 'two quarters':
            row[4]['hollow'] = False
        scan_fragments._opening_sixteenths(ink, row, 20)
        assert [n['tails']['up'] for n in row[:4]] == [2 if case == 'two' else 1] * 4


def test_open_half_before_a_sharp_needs_a_dot_and_a_matching_rhythm():
    staff = dict(space=20, x0=10, rows=[40, 60, 80, 100, 120], number=1)
    for test in ('half', 'filled', 'no dot', 'quarter', 'extra', 'other beat'):
        ink = np.zeros((200, 420), np.uint8)
        cv2.line(ink, (96, 60), (96, 112), 1, 3)
        cv2.ellipse(ink, (106, 60), (11, 9), 0, 0, 360, 1, -1 if test == 'filled' else 3)
        if test != 'no dot':
            cv2.circle(ink, (130, 50), 3, 1, -1)
        layers = dict(bare=ink, strokes=[dict(x=96, y0=60, y1=112, slim=True)])
        final = dict(cx=280, cy=70, sign=1, staff=1, tails={'down': 0}, hollow=False)
        row = [final] if test != 'extra' else [dict(final, cx=130), final]
        upper = [dict(staff=0, cx=x, tails={'up': int(j == 1)}, hollow=False, dot=j == 0)
                 for j, x in enumerate((96, 156, 220, 280))]
        if test == 'quarter':
            upper[1]['tails']['up'] = 0
        if test == 'other beat':
            upper[-1]['cx'] -= 30
        notes = list(scan_fragments.missing_notes(layers, staff, row, [310], upper))
        if test == 'half':
            note, = notes
            assert note['hollow'] and note['dot'] and note['place'] == 2 and note['tails'] == {'down': 0}
        else:
            assert not notes, test


def test_wide_half_pickup_needs_a_stem_and_a_short_barline():
    staff = dict(x0=10, rows=[40, 60, 80, 100, 120], space=20, system=0)
    for case in ('half', 'no stem', 'no opening', 'no barline', 'rest', 'short bar'):
        ink = np.zeros((200, 680), np.uint8)
        ink[staff['rows'], :] = 1
        cv2.ellipse(ink, (185, 110), (19, 9), 0, 0, 360, 1, -1 if case == 'no opening' else 2)
        bare = np.zeros_like(ink)
        if case != 'no barline':
            bare[40:61, 255:261] = 1
        stems = [] if case == 'no stem' else [dict(x=205, y0=50, y1=121, width=4)]
        layers = dict(staves=[dict(staff)], bare=bare, ink=ink, strokes=stems)
        heads = [dict(cx=x, cy=110, staff=0, hollow=False, tails={'up': 0}) for x in (346, 426, 489, 562)]
        heads[1]['sign'] = 0
        bars = {0: [540 if case == 'short bar' else 625]}
        rests = [dict(staff=0, x=173)] if case == 'rest' else []
        scan_fragments.measured(layers, heads, bars, rests)
        if case == 'half':
            assert bars[0] == [257.5, 625]
            assert len(heads) == 5
            assert heads[-1]['hollow'] and heads[-1]['from_fragment'] and heads[-1]['place'] == -3
        else:
            assert len(heads) == 4 and len(bars[0]) == 1, case


def test_melody_with_several_rejected_notes_and_a_possible_drone():
    staff = dict(space=20)
    notes = []
    for index in range(6):
        x = 80 + index * 75
        hollow = index in (3, 5)
        stem = dict(direction='up', x=x + 12, end=64, inked=49, slim=46)
        scores = [0.0, 0.0, 0.0, 0.0]
        scores[int(hollow)] = 0.98
        notes.append(dict(staff=0, cx=x, cy=130, place=-2, hollow=hollow, symnet=scores,
                          stems=[stem], tails={'up': 0}))
    notes[-1].update(_nn_fp_diam_defer=True, dot=True)
    kept = [notes[1], notes[-1]]

    def read(edges=()):
        return scan_fragments.restore_phrases([staff], {0: edges}, notes, kept)

    assert read([250]) == kept
    for key, value in [('place', 6), ('stems', []), ('cx', 88), ('symnet', [0.1, 0.1, 0, 0])]:
        original = notes[2][key]
        notes[2][key] = value
        assert read() == kept
        notes[2][key] = original
    assert notes[-1]['_nn_fp_diam_defer']
    assert read() == notes
    assert '_nn_fp_diam_defer' not in notes[-1]
    assert notes[-1]['dot']


def test_two_downstems_beside_a_beamed_natural():
    from scorereader.music import staff_columns

    staff = dict(x0=0, x1=600, rows=[80, 100, 120, 140, 160], space=20)
    for case in ('pair', 'no beam', 'no quarter', 'no natural', 'no head', 'no sample'):
        bare = np.zeros((260, 600), np.uint8)
        a, b = [dict(staff=0, cx=x, cy=y, place=p, stems=[dict(direction='down', x=160)],
                     tails={'down': 1}, hollow=False, x0=x - 10, x1=x + 10, dot=False)
                for x, y, p in [(160, 140, -2), (173, 110, 1)]]
        c = dict(staff=0, cx=392, place=-1)
        d = dict(staff=0, cx=520, place=0, sign=None if case == 'no sample' else 0)
        for x, y in [(140, 140), (160, 110), (265, 120)]:
            if x != 140 or case != 'no quarter':
                cv2.line(bare, (x, y), (x, 190), 1, 5)
        if case != 'no beam':
            cv2.line(bare, (160, 178), (265, 184), 1, 10)
        if case != 'no head':
            cv2.ellipse(bare, (278, 120), (11, 7), -29, 0, 360, 1, -1)
        for x in ([520] if case == 'no natural' else [278, 520]):
            pts = [(x - 36, 92), (x - 36, 131), (x - 24, 127), (x - 24, 148)]
            cv2.polylines(bare, [np.int32(pts)], False, 1, 5)
            cv2.line(bare, (x - 36, 113), (x - 24, 108), 1, 6)
            cv2.line(bare, (x - 24, 108), (x - 24, 129), 1, 5)
        last = scan_fragments._lower_beam(bare, staff, [a, b, c, d], a, b, c)
        if case != 'pair':
            assert last is None
            assert a['tails'] == {'down': 1}
            continue
        assert last['sign'] == 0 and last['place'] == 0
        assert last['stems'][0]['direction'] == 'down'
        columns = staff_columns(staff, [a, b, last], [], 20)[0]
        assert [[(n['voice'], n['place'], n['length']) for n in col] for col in columns] == [
            [(2, -2, 1), (1, 1, 0.5)], [(1, 0, 0.5)]]


def test_dot_at_staff_lines_over_a_held_lower_part():
    for case in ('complete', 'no gap', 'no hole', 'no sign', 'long stem', 'wrong count'):
        bare = np.zeros((260, 620), np.uint8)
        staff = dict(space=20, rows=[80, 100, 120, 140, 160])
        high = dict(cx=80, cy=130, place=-1, tails={'up': 0}, stems=[dict(direction='up', end=58)])
        low = dict(cx=80, cy=170, place=-5, tails={'up': 0}, stems=[dict(direction='up', end=148)])
        cv2.ellipse(bare, (80, 170), (17, 11), -22, 0, 360, 1, -1)
        if case != 'no hole':
            cv2.ellipse(bare, (80, 170), (8, 4), -22, 0, 360, 0, -1)
        bare[125:136, 70:89] = 1
        bare[125:136, 89 if case == 'no gap' else 93:102] = 1
        for y in (120, 140):
            bare[y - 2:y + 3] = 1
        run = [dict(cx=180 + j * 100, cy=140, tails={'up': n}, stems=[dict(direction='up')])
               for j, n in enumerate([1, 0, 1, 0 if case == 'wrong count' else 1])]
        signed = run[2]
        signed['tails']['down'] = 0
        signed['stems'].append(dict(direction='down', x=358, end=210 if case == 'long stem' else 172))
        if case != 'no sign':
            signed['sign'] = 0
        scan_fragments._held_below(bare, staff, [high, low, *run])
        assert bool(high.get('dot')) == (case == 'complete')
        assert bool(low.get('hollow')) == (case == 'complete')
        assert ('down' in signed['tails']) == (case != 'complete')


def _measure():
    staff = dict(rows=[80, 100, 120, 140, 160], space=20)
    bare = np.zeros((240, 380), np.uint8)
    left = dict(cx=60, place=-1, staff=0, stems=[dict(x=70, end=90, direction='up')], tails={'up': 1})
    right = dict(cx=170, place=-1, staff=0, stems=[dict(x=180, end=90, direction='up')], tails={'up': 0})
    return staff, dict(bare=bare), [left, right]


def test_eighth_note_requires_a_stem_flat_head_and_beam():
    staff, layers, notes = _measure()
    bare = layers['bare']
    layers['strokes'] = [dict(x=120, y0=76, y1=120)]
    cv2.line(bare, (120, 76), (120, 120), 1, 2)
    cv2.ellipse(bare, (112, 120), (8, 6), -35, 0, 360, 1, -1)
    cv2.line(bare, (70, 90), (120, 76), 1, 2)
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))
    cv2.line(bare, (89, 105), (89, 131), 1, 2)
    cv2.ellipse(bare, (93, 120), (5, 4), -20, 0, 360, 1, 2)
    bare[120] = 0
    note, = scan_fragments.missing_notes(layers, staff, notes, [])
    assert note['sign'] == -1 and note['tails'] == {'up': 1}
    assert note['place'] == 0 and abs(note['cx'] - 112) < 2
    assert not list(scan_fragments.missing_notes(layers, staff, [*notes, note], []))
    assert not list(scan_fragments.missing_notes(layers, staff, notes, [105]))
    bare[:95, 73:116] = 0
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))


def test_two_offset_strokes_and_a_flat_between_quarters():
    staff, layers, notes = _measure()
    notes[0]['tails']['up'] = 0
    notes[1]['cx'] = 320
    layers['strokes'] = [dict(x=184, y0=80, y1=188, slim=True)]
    bare = layers['bare']
    cv2.line(bare, (196, 120), (196, 188), 1, 4)
    cv2.ellipse(bare, (207, 120), (12, 9), -28, 0, 360, 1, -1)
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))
    cv2.line(bare, (172, 80), (172, 130), 1, 4)
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))
    cv2.ellipse(bare, (182, 120), (11, 8), -22, 0, 360, 1, -1)
    note, = scan_fragments.missing_notes(layers, staff, notes, [])
    assert (note['place'], note['sign'], note['tails']) == (0, -1, {'down': 0})
    assert not list(scan_fragments.missing_notes(layers, staff, notes, [220]))
    bare[:, 200:] = 0
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))


def test_hollow_head_needs_two_aligned_stem_fragments():
    staff, layers, notes = _measure()
    bare = layers['bare']
    notes[0]['tails']['up'] = 0
    notes[1].update(cx=300, sign=1)
    cv2.line(bare, (173, 125), (168, 135), 1, 2)
    bare[119:132, 188:190] = 1
    bare[134:137, 181:184] = 1
    bare[105:109, 186:189] = 1
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))
    bare[91:94, 186:189] = 1
    head, = scan_fragments.missing_notes(layers, staff, notes, [])
    assert head['hollow'] and head['tails'] == {'up': 0}
    assert head['place'] == -1 and abs(head['cx'] - 178) < 2
    bare[130, 177:180] = 1
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))


def test_natural_on_a_quarter_note_above_an_open_head():
    from scorereader import scan_signs

    staff, layers, _ = _measure()
    bare = layers['bare']
    note = dict(staff=0, cx=141, cy=134, place=-1.4, y0=113, y1=150,
                hollow=True, sign=0, dot=False, tails={'up': 0},
                stems=[dict(direction='up', x=140, end=78)])
    cv2.ellipse(bare, (141, 139), (14, 8), 0, 0, 360, 1, 2)
    cv2.rectangle(bare, (128, 113), (140, 127), 1, -1)
    cv2.line(bare, (140, 78), (140, 120), 1, 2)
    assert scan_signs._touching_melody(bare, staff, [note]) is None
    cv2.polylines(bare, [np.int32([(91, 96), (91, 129), (104, 123), (104, 144)])], False, 1, 2)
    cv2.line(bare, (91, 115), (104, 109), 1, 2)
    melody = scan_signs._touching_melody(bare, staff, [note])
    assert melody['sign'] == 0 and melody['place'] == 0 and not melody['hollow']
    assert note['sign'] is None and note['place'] == -2 and not note['stems']


def test_stem_between_dotted_halves_requires_ink():
    from scorereader import music, scan_signs

    staff, layers, _ = _measure()
    staff.update(x0=0, x1=380)
    bare = layers['bare']
    upper = dict(cx=140, cy=150, place=-3, y0=138, y1=162, hollow=True, dot=True,
                 stems=[dict(direction='up', x=155, end=85)], tails={'up': 0})
    lower = dict(cx=141, cy=188, place=-6, y0=174, y1=201, hollow=True, sign=1, dot=True,
                 stems=[dict(direction='up', x=142, end=138)], tails={'up': 0})
    row = [upper, lower, dict(cx=300, stems=[dict(direction='up')]), dict(cx=302, stems=[dict(direction='down')])]
    bare[138:190, 142] = 1
    scan_signs._signed_thirds(bare, staff, row)
    assert lower['stems']
    bare[164:175, 142] = 0
    scan_signs._signed_thirds(bare, staff, row)
    assert not lower['stems']
    column = music.staff_columns(staff, row[:2], [], 20)[0][0]
    assert {(n['place'], n['voice'], n['length']) for n in column} == {(-3, 1, 3), (-6, 2, 3)}


def test_faded_quarters_require_two_heads_and_two_stems_without_rests():
    staff, layers, heads = _measure()
    layers.update(staves=[staff], strokes=[])
    left, right = heads
    left.update(tails={'up': 0})
    right.update(cx=330, sign=-1)
    bars = {0: [25, 360]}
    for sx, end in [(167, 150), (257, 140)]:
        layers['strokes'].append(dict(x=sx, y0=end - 62, y1=end))
        cv2.line(layers['bare'], (sx, end - 62), (sx, end), 1, 4)
    scan_fragments.measured(layers, heads, bars, [])
    assert len(heads) == 2
    for sx, end in [(167, 150), (257, 140)]:
        cv2.ellipse(layers['bare'], (sx - 16, end), (16, 9), -20, 0, 360, 1, -1)
    scan_fragments.measured(layers, heads, bars, [dict(staff=0, x=152)])
    assert len(heads) == 2
    for _ in range(2):
        scan_fragments.measured(layers, heads, bars, [])
    assert [(n['place'], n['tails']) for n in heads[2:]] == [(-3, {'up': 0}), (-2, {'up': 0})]


def test_two_notes_above_a_half_note_need_a_continuous_slur():
    first = dict(cx=60, stems=[dict(x=70, end=40, beam_only=True)], tails={'up': 1})
    second = dict(cx=150, stems=[dict(x=160, end=60)], tails={'up': 0})
    last = dict(cx=240, stems=[dict(x=250, end=52)], tails={'up': 0}, sign=1)
    rows = [first, second, last]
    bass = [dict(cx=61, hollow=True, tails={'down': 0}), dict(cx=238)]
    ink = np.zeros((160, 300), np.uint8)
    ink[39:42, 70:124] = 1
    scan_fragments._paired_slur(ink, rows, bass, 20)
    assert first['tails'] == {'up': 1}
    ink[40:43, 115:154] = 1
    scan_fragments._paired_slur(ink, rows, [], 20)
    assert first['tails'] == {'up': 1}
    scan_fragments._paired_slur(ink, rows, bass, 20)
    assert first['tails'] == {'up': 0}


def test_descending_quarters_under_a_slur_need_a_head_and_a_stem():
    staff = dict(space=20, rows=[80, 100, 120, 140, 160])
    row = [dict(cx=x, cy=y, staff=0, tails={direction: 0}) for x, y, direction in
           [(40, 140, 'up'), (120, 120, 'down'), (280, 140, 'up'), (360, 130, 'up')]]
    ink = np.zeros((210, 400), np.uint8)
    layers = dict(bare=ink, strokes=[dict(x=208, y0=94, y1=132)])
    ink[94:132, 206:211] = 1
    ink[76:82, 150:234] = 1

    def notes():
        return list(scan_fragments._descending_quarters(layers, staff, row))

    assert not notes()
    cv2.line(ink, (196, 136), (208, 123), 1, 7)
    note, = notes()
    assert note['place'] == -1 and note['tails'] == {'up': 0}
    ink[76:82] = 0
    assert not notes()
    ink[76:82, 150:234] = 1
    layers['strokes'].clear()
    assert not notes()


def test_beam_above_half_note_does_not_add_an_eighth():
    held = dict(cx=55, cy=168, hollow=True, tails={'down': 0})
    first = dict(cx=62, cy=90, tails={'down': 1}, stems=[dict(marks=[dict(witness=True, right=True)])])
    tip = dict(cx=130, cy=136, tails={'up': 1}, stems=[dict(x=142, end=87, orphan_symnet=True)])
    last = dict(cx=155, cy=82, tails={'down': 1},
                stems=[dict(x=139, end=144, marks=[dict(witness=True, right=False)])])

    def tips():
        return list(scan_fragments._beam_tips([held, first, tip, last], 20))

    assert tips() == [tip]
    tip['stems'][0]['x'] = 122
    assert not tips()
    tip['stems'][0].update(x=142, marks=[dict(witness=True)])
    assert not tips()
    tip['stems'][0]['marks'] = []
    held['hollow'] = False
    assert not tips()


def test_dot_and_flag_require_separate_ink():
    staff, layers, row = _measure()
    first, short = row
    first.update(tails={'up': 0}, cy=110)
    short.update(cy=120, stems=[dict(x=186, end=51, direction='up')])
    tip = dict(staff=0, cx=194, cy=80, tails={'down': 1}, stems=[dict(direction='down', x=177, end=121)])
    row.extend([tip, dict(staff=0, cx=290, sign=-1, tails={'up': 1}), dict(staff=0, cx=355, tails={'up': 1})])
    layers.update(staves=[staff])
    bare = layers['bare']
    bare[51:121, 183:189] = 1
    bare[75:86, 186:205] = 1
    scan_fragments.measured(layers, row, {}, [])
    assert tip in row
    bare[104:118, 100:109] = 1
    scan_fragments.measured(layers, row, {0: [250]}, [])
    assert tip in row
    scan_fragments.measured(layers, row, {}, [])
    assert first['dot'] and tip not in row and short['tails'] == {'up': 1}
