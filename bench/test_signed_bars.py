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


def test_keep_the_bar_before_an_ison_on_the_melody_pitch():
    layers, notes, edges = score()
    notes[1].update(sign=None, preceding_breve=True)
    restore_signed_bars(layers, notes, edges)
    assert edges[0] == [120, 280]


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
