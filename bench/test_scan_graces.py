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
