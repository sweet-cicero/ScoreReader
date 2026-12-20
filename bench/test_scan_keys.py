"""Check worn flats at the start of paired staves."""
import cv2
import numpy as np

from scorereader.scan_keys import faded_flats, paired_flats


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


def _row_of_flats(count=3):
    layers = _page()
    bare = layers['bare']
    bare.fill(0)
    starts = []
    for i, staff in enumerate(layers['staves']):
        staff['number'] = i % 2
        starts.append(dict(clef='F' if i % 2 else 'G', x1=73))
        y = staff['rows'][2 + i % 2]
        for j, shift in enumerate((0, -30, 10, -20)[:count]):
            x = 82 + 16 * j
            center = y + shift
            cv2.line(bare, (x, center - 42), (x, center + 10), 1, 3)
            cv2.polylines(bare, [np.int32([(x, center - 5), (x + 6, center - 9), (x + 12, center - 7),
                                          (x + 12, center), (x, center + 10)])], False, 1, 3)
    return layers, starts


def test_touching_flats_establish_the_key_after_a_damaged_clef():
    layers, starts = _row_of_flats()
    starts[0].update(clef=None, x1=20)
    layers['bare'][60:70, 78:91] = 0
    ends = paired_flats(layers, starts)
    assert set(ends) == {0, 1, 2, 3}
    assert all(123 <= end <= 137 for end in ends.values())


def test_the_clef_and_a_fourth_flat_do_not_count_as_three_flats():
    for count in (1, 2, 4):
        assert not paired_flats(*_row_of_flats(count))
    layers, starts = _row_of_flats()
    for s in starts:
        s['x1'] = 112
    assert not paired_flats(layers, starts)
