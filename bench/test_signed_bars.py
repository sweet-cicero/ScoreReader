"""Test barlines near printed accidentals and pencil marks."""
import numpy as np

from scorereader.scan_barlines import restore_signed_bars


def score():
    ink = np.zeros((170, 300), np.uint8)
    staff = dict(rows=list(range(40, 121, 20)), space=20, system=0)
    ink[40:121:20, :] = 1
    ink[40:121, 119:122] = 1
    notes = [dict(cx=60, staff=0), dict(cx=156, staff=0, sign=-1)]
    return dict(ink=ink, staves=[staff]), notes, {0: [280.]}


def test_barline_that_extends_below_a_handwritten_chord():
    from scorereader.scan_barlines import _bars_between_quarters

    staff = dict(rows=list(range(40, 121, 20)), space=20)
    notes = [dict(cx=x, tails={d: 0}, stems=[dict(x=x + dx)])
             for x, d, dx in [(68, 'up', 10), (72, 'down', -10), (161, 'up', 10), (165, 'down', -10)]]
    notes[-1]['sign'] = -1
    stroke = dict(slim=True, width=4, y0=37, y1=136, x=117)
    edges = [10, 285]
    _bars_between_quarters([stroke], staff, notes, edges)
    assert sorted(edges) == [10, 117, 285]
    for changes in [dict(y1=154), dict(y0=62), dict(x=135), dict(width=16)]:
        edges = [10, 285]
        _bars_between_quarters([dict(stroke, **changes)], staff, notes, edges)
        assert edges == [10, 285]


def test_wide_bars_between_complete_handwritten_measures():
    from scorereader.scan_barlines import restore_thick_bars

    staff = dict(space=24, thick=7, rows=[50, 74, 98, 122, 146])
    stroke = dict(x=322, y0=47, y1=157, width=11, slim=True)
    layers = dict(staves=[staff], strokes=[stroke], _handwritten_page=True)
    notes = [dict(staff=0, cx=x, hollow=x == 110, dot=x == 110, stems=[dict(x=x + 13)], tails={'up': 0})
             for x in (110, 270, 440, 560, 690, 820)]

    def read():
        bars = {0: [20, 910]}
        restore_thick_bars(layers, notes, bars, 4)
        return bars[0]

    assert read() == [20, 322, 910]
    notes[0]['dot'] = False
    assert read() == [20, 910]
    notes[0]['dot'] = True
    stroke['y1'] += 24
    assert read() == [20, 910]
    stroke.update(y1=146, x=488)
    assert read() == [20, 910]
    stroke.update(x=322)
    notes[1]['stems'][0]['x'] = 313
    assert read() == [20, 910]


def test_keep_the_bar_before_an_ison_on_the_melody_pitch():
    layers, notes, edges = score()
    notes[1].update(sign=None, preceding_breve=True)
    restore_signed_bars(layers, notes, edges)
    assert edges[0] == [120, 280]


def test_curved_barlines_on_a_handwritten_pair():
    from scorereader.scan_barlines import _curved_pair

    staves = [dict(rows=list(range(y, y + 81, 20)), space=20) for y in (60, 250)]
    for case in ('pair', 'opposite', 'head', 'flag', 'gap', 'existing'):
        bare = np.zeros((400, 400), np.uint8)
        strokes = []
        notes = [dict(staff=i, cx=x) for i in (0, 1) for x in (90, 310)]
        for y, x, last in ((60, 200, 192), (250, 190, 196 if case == 'opposite' else 185)):
            xs = np.linspace(x, last, 81).round().astype(int)
            strokes.append(dict(x=x, xs=xs, y0=y, y1=y + 80, width=4, slim=True))
            for row, col in enumerate(xs, y):
                bare[row, col - 2:col + 2] = 1
        if case == 'head':
            notes.append(dict(staff=0, cx=220))
        if case == 'flag':
            bare[270:290, 176:192] = 1
        if case == 'gap':
            bare[100:103] = 0
        bars = {0: [198] if case == 'existing' else [], 1: []}
        _curved_pair(bare, strokes, notes, bars, 0, *staves)
        assert bars[1] == ([190] if case == 'pair' else [])
        if case == 'pair':
            assert bars[0] == [200]


def test_tilted_bars_around_a_whole_chord():
    from scorereader.scan_barlines import _whole_chord_bars

    staves = [dict(space=20, rows=list(range(y, y + 81, 20))) for y in (60, 250)]
    strokes = [dict(x=x, y0=y, y1=y + 80, slim=True, width=3)
               for x, y in ((134, 45), (270, 51), (130, 249), (265, 246))]
    notes = [dict(staff=i, cx=x, sign=-1 if x == 470 else None) for i in (0, 1) for x in (64, 470)]
    notes.extend(dict(staff=i, cx=180, hollow=True, stems=[]) for i in (0, 0, 1))
    notes.extend(dict(staff=1, cx=x, hollow=x == 185, stems=[dict(direction='down')], tails={'down': 0})
                 for x in (185, 221, 251))

    def read(lines, heads=notes):
        edges = {0: [421], 1: [130, 421]}
        _whole_chord_bars(lines, heads, edges, 0, *staves)
        return edges

    unchanged = {0: [421], 1: [130, 421]}
    assert read(strokes) == {0: [134, 270, 421], 1: [130, 265, 421]}
    assert read(strokes[:-1]) == unchanged
    assert read(strokes, notes[:-1]) == unchanged
    assert read(strokes, notes + [dict(staff=0, cx=200)]) == unchanged
    assert read(strokes, [dict(n, sign=None) for n in notes]) == unchanged


def test_shift_between_two_thick_barlines():
    from scorereader.scan_barlines import _shifted_bars

    staves = [dict(space=20, thick=8, rows=list(range(y, y + 81, 20))) for y in (40, 280)]
    strokes = [dict(x=360, y0=36, y1=127, width=10, slim=True),
               dict(x=372, y0=278, y1=366, width=9, slim=True)]
    notes = [dict(staff=i, cx=x, sign=1 if x == 435 else None) for i in (0, 1) for x in (272, 435)]

    def read(lines, heads=notes):
        edges = {0: [120, 600], 1: [130, 614]}
        _shifted_bars(lines, heads, edges, 0, *staves)
        return edges

    empty = {0: [120, 600], 1: [130, 614]}
    assert read(strokes) == {0: [120, 360, 600], 1: [130, 372, 614]}
    assert read(strokes[:-1]) == empty
    assert read(strokes, notes + [dict(staff=0, cx=379)]) == empty
    assert read(strokes, [dict(h, sign=None) for h in notes]) == empty
    assert read([strokes[0], dict(strokes[1], x=389)]) == empty


def test_partial_barlines_on_shifted_staves():
    def stroke(x, y):
        return dict(x=x, slim=True, width=4, y0=y, y1=y + 80)

    ink = np.zeros((410, 840), np.uint8)
    staves = [dict(rows=list(range(y, y + 81, 20)), space=20, system=0) for y in (40, 280)]
    notes = [dict(staff=i, cx=x) for i in (0, 1) for x in (44, 176, 422, 730)]
    notes[-2]['sign'] = -1
    strokes = [stroke(142, 40), stroke(122, 280), stroke(490, 40), stroke(474, 280)]

    def read(lines, heads=notes):
        edges = {0: [280, 490, 590, 700], 1: [262, 575, 686]}
        layers = dict(ink=ink, bare=ink, strokes=lines, staves=staves, _handwritten_page=True)
        restore_signed_bars(layers, heads, edges)
        return edges

    assert read(strokes) == {0: [142, 280, 490, 590, 700], 1: [122, 262, 474, 575, 686]}
    assert read(strokes[:-1])[1] == [122, 262, 575, 686]
    for change in (dict(x=465), dict(y0=310), dict(width=10)):
        assert read(strokes[:-1] + [dict(strokes[-1], **change)])[1] == [122, 262, 575, 686]
    extra = dict(staff=1, cx=454, stems=[dict(x=472)])
    assert read(strokes, notes + [extra])[1] == [122, 262, 575, 686]
    near = dict(staff=1, cx=488, stems=[dict(x=474, direction='down')], from_handdet=True)
    assert read(strokes, notes + [near])[1] == [122, 262, 575, 686]
    short = dict(x=518, y0=238, y1=279)
    assert read(strokes + [short], notes + [near])[1] == [122, 262, 474, 575, 686]


def test_faded_bars_on_two_tilted_staves():
    from scorereader.scan_barlines import _tilted_bars

    def stroke(x, y):
        return dict(x=x, slim=True, width=2, y0=y + 10, y1=y + 74,
                    xs=np.linspace(x + 1.5, x - 1.5, 65), left=[2], right=[2])

    top = dict(space=20, rows=[40, 60, 80, 100, 120])
    bottom = dict(space=20, rows=[280, 300, 320, 340, 360])
    notes = [dict(staff=i, cx=x, sign=0 if i == 0 and x > 140 else None)
             for i in (0, 1) for x in (44, 166, 296, 460)]
    strokes = [stroke(x, 40) for x in (110, 240, 400)] + [stroke(x, 280) for x in (98, 228, 388)]

    def read(lines, heads=notes):
        bars = {0: [], 1: []}
        _tilted_bars(lines, heads, bars, 0, top, bottom)
        return bars

    empty = {0: [], 1: []}
    assert read(strokes) == {0: [110, 240, 400], 1: [98, 228, 388]}
    assert read(strokes[:-1]) == empty
    assert read(strokes, notes + [dict(staff=1, cx=360, stems=[dict(x=385)])]) == empty
    for change in (dict(x=382), dict(width=5), dict(right=[12]), dict(xs=[0, 0])):
        assert read(strokes[:-1] + [dict(strokes[-1], **change)]) == empty


def test_flat_against_barline():
    layers, notes, edges = score()
    ink = layers['ink']
    ink[43:96, 125:129] = 1
    ink[80:85, 127:138] = 1
    restore_signed_bars(layers, notes, edges)
    restore_signed_bars(layers, notes, edges)
    assert edges[0] == [120, 280]


def test_natural_before_barline():
    layers, notes, edges = score()
    notes[0]['sign'] = 0
    notes[1]['sign'] = None
    restore_signed_bars(layers, notes, edges)
    assert edges[0] == [120, 280]


def test_keep_stems_and_meter_digits_out_of_bars():
    for other in ('stem', 'digit', 'long', 'short', 'ordinary'):
        layers, notes, edges = score()
        if other == 'stem':
            notes[1]['stems'] = [{'x': 121}]
        elif other == 'digit':
            layers['ink'][54:110, 110:121] = 1
        elif other == 'long':
            layers['ink'][20:140, 118:122] = 1
        elif other == 'short':
            layers['ink'][40:59, 119:122] = 0
        else:
            notes[1]['sign'] = None
        restore_signed_bars(layers, notes, edges)
        assert edges[0] == [280], other


def test_circle_around_flat():
    layers, notes, edges = score()
    notes[0]['sign'] = -1
    edges[0].insert(0, 120.)
    for j in range(1, 16):
        x = 120 - j // 4
        layers['ink'][[40 - j, 120 + j], x - 1:x + 2] = 1
    restore_signed_bars(layers, notes, edges)
    assert edges[0] == [280]
