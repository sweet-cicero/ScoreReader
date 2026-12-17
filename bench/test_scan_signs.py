"""Check the pitch and the placement of scanned accidentals."""

import cv2
import numpy as np

from scorereader.scan_signs import recover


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
