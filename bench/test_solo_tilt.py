"""Check tilted barlines in single-staff systems."""
import cv2
import numpy as np

from scorereader.symbols import restore_solo_bars


def measure():
    staff = dict(rows=[40, 60, 80, 100, 120], x0=5, x1=395, system=0, space=20, thick=4)
    ink = np.zeros((160, 400), np.uint8)
    for row in staff['rows']:
        cv2.line(ink, (5, row), (395, row), 1, 3)
    heads = [dict(staff=0, cx=x, stems=[]) for x in (95, 335)]
    return dict(staves=[staff], ink=ink), heads, {0: [5., 395.]}


def test_tilted_line_and_meter():
    layers, heads, bars = measure()
    for x in (166, 204):
        cv2.line(layers['ink'], (x + 4, 40), (x - 4, 120), 1, 5)
    restore_solo_bars(layers, heads, bars)
    restore_solo_bars(layers, heads, bars)
    assert len(bars[0]) == 3
    assert abs(bars[0][1] - 166) < 1


def test_reject_stem_beam_and_partial_line():
    for kind in ('stem', 'beam', 'partial', 'head', 'system'):
        layers, heads, bars = measure()
        cv2.line(layers['ink'], (180, 40), (180, 100 if kind == 'partial' else 120), 1, 4)
        if kind == 'stem':
            heads[1]['stems'].append(dict(x=186))
        if kind == 'beam':
            cv2.line(layers['ink'], (170, 61), (180, 91), 1, 8)
        if kind == 'head':
            heads[0]['cx'] = 167
        if kind == 'system':
            layers['staves'].append(layers['staves'][0])
        restore_solo_bars(layers, heads, bars)
        assert bars[0] == [5, 395], kind


def test_stem_next_to_barline():
    layers, heads, bars = measure()
    heads[0].update(cx=165, stems=[dict(x=180)])
    cv2.line(layers['ink'], (180, 40), (180, 120), 1, 3)
    restore_solo_bars(layers, heads, bars)
    assert bars[0] == [5, 395]
    cv2.line(layers['ink'], (161, 45), (161, 104), 1, 3)
    restore_solo_bars(layers, heads, bars)
    assert bars[0] == [5, 180, 395]


def test_lyrics_over_a_blank_measure():
    from scorereader.scan_barlines import retain_recitation

    layers, heads, bars = measure()
    staff = layers['staves'][0]
    plan = [[[{"x": n['cx']}]] for n in heads]
    edges = [5, 130, 290, 395]
    ink = layers['ink']
    assert retain_recitation(ink, staff, edges, plan) == plan
    ink[143:153, 145:265:3] = 1
    assert retain_recitation(ink, staff, edges, plan) == [plan[0], [], plan[1]]
    ink[60:80, 190:210] = 1
    assert retain_recitation(ink, staff, edges, plan) == plan
