"""Check worn flats at the start of paired staves."""
import cv2
import numpy as np

from scorereader.scan_keys import faded_flats


def _page():
    staves = []
    bare = np.zeros((680, 300), np.uint8)
    for i in range(4):
        y = 80 + 160 * i
        staves.append(dict(space=20, x0=20, rows=list(range(y - 40, y + 41, 20)), system=i // 2))
        center = y + 20 * (i % 2)
        cv2.polylines(bare, [np.int32([(90, center - 9), (100, center - 9),
                                      (101, center - 2), (98, center + 4), (90, center + 10)])], False, 1, 2)
    return dict(staves=staves, bare=bare)


def test_one_damaged_bowl_does_not_cancel_the_key():
    layers = _page()
    layers['bare'][:160] = 0
    assert faded_flats(layers, list('GFGF')) == {1: 103, 2: 103, 3: 103}


def test_both_clefs_must_show_the_same_key():
    layers = _page()
    assert not faded_flats(layers, list('GGGG'))
    assert not faded_flats(layers, list('FGFG'))
    layers['bare'][:320] = 0
    assert not faded_flats(layers, list('GFGF'))


def test_closed_noteheads_do_not_change_the_key():
    layers = _page()
    for i in range(4):
        y = 80 + 160 * i + 20 * (i % 2)
        cv2.line(layers['bare'], (90, y - 9), (90, y + 10), 1, 2)
    assert not faded_flats(layers, list('GFGF'))
