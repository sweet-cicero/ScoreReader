"""Check the printed sharp and quarter note on repeated staff positions."""
import cv2
import numpy as np
from scorereader.scan_signs import recover


def _sharp_scene():
    staff = dict(space=20, rows=[120, 140, 160, 180, 200])
    paper = np.zeros((480, 440), np.uint8)
    layers = dict(staves=[staff, dict(space=20, rows=[320, 340, 360, 380, 400])], bare=paper)
    heads = [dict(staff=0, cx=x, cy=180, place=-2, hollow=False, stems=[dict(direction='up', x=x + 12, end=110)],
                  tails={'up': 0}, crisp_page=True) for x in (80, 300, 390)]
    heads.append(dict(heads[0], staff=1, cy=390, place=-3, sign=1, stems=[dict(direction='up', x=92, end=320)]))
    for x in (166, 178):
        cv2.line(paper, (x, 168), (x, 212), 1, 2)
    for y in (182, 198):
        cv2.line(paper, (160, y + 2), (185, y - 2), 1, 4)
    cv2.ellipse(paper, (200, 190), (13, 10), -16, 0, 360, 1, -1)
    cv2.line(paper, (212, 120), (212, 190), 1, 3)
    return layers, heads


def test_quarter_note_after_a_repeated_sharp():
    layers, heads = _sharp_scene()
    recover(layers, heads)
    assert len(heads) == 5
    note = heads[-1]
    assert (note['staff'], note['place'], note['sign']) == (0, -3, 1)
    assert note['stems'][0]['direction'] == 'up' and note['tails'] == {'up': 0}
    recover(layers, heads)
    assert len(heads) == 5


def test_sharp_and_head_that_look_like_one_whole_note():
    layers, heads = _sharp_scene()
    note = dict(staff=0, cx=188, cy=190, place=-3, sign=1, hollow=True, stems=[], tails={}, slur_stop=True)
    heads.append(note)
    recover(layers, heads)
    assert len(heads) == 5 and note['slur_stop']
    assert not note['hollow'] and note['tails'] == {'up': 0}


def test_repeated_sharp_requires_the_printed_strokes_and_the_filled_head():
    for cut in (np.s_[154:180, 150:190], np.s_[118:168, 201:216], np.s_[186:195, 193:205]):
        layers, heads = _sharp_scene()
        layers['bare'][cut] = 0
        recover(layers, heads)
        assert len(heads) == 4
    layers, heads = _sharp_scene()
    heads[-1]['place'] = -1
    recover(layers, heads)
    assert len(heads) == 4


def test_beam_at_the_tip_of_the_stem():
    layers, heads = _sharp_scene()
    cv2.line(layers['bare'], (212, 120), (278, 120), 1, 5)
    recover(layers, heads)
    assert len(heads) == 4
