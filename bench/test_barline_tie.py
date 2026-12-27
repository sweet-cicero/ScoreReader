"""Read a broken tie where the arc crosses the lowest staff line."""
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import tienet, ties


def _read(*, arc=True, dot=False, sign=None, bar=True):
    bare = np.zeros((220, 360), np.uint8)
    lines = np.zeros_like(bare)
    for y in range(60, 141, 20):
        lines[y:y+2, :] = 1
    if arc:
        cv2.ellipse(bare, (145, 126), (35, 21), 0, 28, 152, 1, 3)
        bare[139:143, :] = 0
    if bar:
        bare[60:142, 160:163] = 1
    if dot:
        cv2.circle(bare, (125, 130), 3, 1, -1)
    heads = []
    for x in (95, 195):
        cv2.ellipse(bare, (x, 130), (12, 10), -15, 0, 360, 1, -1)
        bare[60:131, x+10:x+13] = 1
        stem = dict(x=x + 11, end=60, direction='up')
        heads.append(dict(cx=x, cy=130, x0=x-12, y0=120, x1=x+12, y1=140,
                          staff=0, place=-3, hollow=False, stems=[stem]))
    heads[0].update(sign=1, dot=True, dot_sure=False)
    heads[1]['sign'] = sign
    staff = dict(x0=0, x1=359, rows=[60, 80, 100, 120, 140], number=0, system=0, space=20, thick=2)
    layers = dict(staves=[staff], space=20, ink=bare | lines, black=bare | lines, lines=lines, bare=bare,
                  grey=255 * (1 - (bare | lines)), tie_bars={0: [161] if bar else []}, crisp_page=True)
    with patch.object(tienet, 'predict', return_value=None):
        found = ties.read_ties(layers, heads)
    return len(found), heads[0]['dot']


def test_broken_arc_carries_an_accidental_across_the_bar():
    assert _read() == (1, False)


def test_separate_dot_and_explicit_natural():
    assert _read(arc=False) == (0, True)
    assert _read(sign=0)[0] == 0
    assert _read(dot=True)[1]
    assert _read(bar=False)[1]
