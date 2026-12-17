"""Check the number and pitch of the printed accidentals in a chord."""

import cv2
import numpy as np
import pytest

from scorereader.sign_pairs import resolve


def _scene():
    staff = dict(rows=[80, 100, 120, 140, 160], space=20)
    return dict(staves=[staff], bare=np.zeros((240, 300), np.uint8))


def _head(y, sign, x=180):
    return dict(staff=0, place=(120 - y) / 10, cx=x, cy=y, sign=sign)


def _sharp(ink, x, y):
    for side in (-1, 1):
        cv2.line(ink, (x + side * 4, y - 24), (x + side * 4, y + 24), 1, 2)
        cv2.line(ink, (x - 9, y + side * 7 + 2), (x + 9, y + side * 7 - 2), 1, 4)


@pytest.mark.parametrize('copied', [None, 1])
def test_sharp_on_lower_note(copied):
    layers = _scene()
    _sharp(layers['bare'], 150, 140)
    notes = [_head(120, 1), _head(140, copied)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [None, 1]


def test_unison_uses_one_printed_sharp():
    layers = _scene()
    _sharp(layers['bare'], 150, 120)
    notes = [_head(120, 1), _head(120, 1)]
    notes[0]['stems'] = [dict(direction='down')]
    notes[1]['stems'] = [dict(direction='up')]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [None, 1]


def test_flat_pitch_uses_bowl():
    layers = _scene()
    ink = layers['bare']
    cv2.line(ink, (145, 107), (145, 148), 1, 3)
    cv2.ellipse(ink, (151, 140), (6, 8), 0, 0, 360, 1, 3)
    notes = [_head(140, -1), _head(120, -1)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [-1, None]


def test_natural_on_upper_note():
    layers = _scene()
    ink = layers['bare']
    cv2.line(ink, (144, 92), (144, 128), 1, 3)
    cv2.line(ink, (155, 112), (155, 148), 1, 3)
    for y in (112, 128):
        cv2.line(ink, (144, y), (155, y), 1, 4)
    notes = [_head(120, None), _head(140, 0)]
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [0, None]


def test_keep_two_sharps():
    layers = _scene()
    notes = [_head(120, 1), _head(140, 1)]
    for x, y in ((150, 120), (124, 140)):
        _sharp(layers['bare'], x, y)
    resolve(layers, notes)
    assert [h['sign'] for h in notes] == [1, 1]
