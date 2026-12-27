"""Check the key when a sharp has thick bars and two close upright strokes."""
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import starts


def _read(meter=160, bars=2, place=4, note=False, strokes=2):
    ink = np.zeros((260, 480), np.uint8)
    y = 120 - 10 * place
    for x in (116, 124)[:strokes]:
        cv2.line(ink, (x, y - 29), (x, y + 29), 1, 3)
    for offset in (-11, 10)[:bars]:
        cv2.line(ink, (106, y + offset + 3), (134, y + offset - 3), 1, 8)
    if note:
        cv2.ellipse(ink, (143, y), (11, 8), -15, 0, 360, 1, -1)
    staff = dict(x0=20, x1=450, space=20, rows=[80, 100, 120, 140, 160])
    layers = dict(ink=ink, bare=ink, staves=[staff], lines=np.zeros_like(ink))
    clef = dict(clef='G', x0=25, x1=80, wide=2.75, under=1.2, over=1.2)
    sign = dict(kind='sharp', x0=113, x1=127, top=y-30, bottom=y+30, joined=True, place=place)
    time = dict(x0=meter, x1=meter + 40) if meter else None
    with patch.object(starts, 'clef_shape', return_value=clef), \
            patch.object(starts, 'start_sign', return_value=time), \
            patch.object(starts, 'sign_candidates', return_value=[sign]), \
            patch.object(starts.headnet, 'weights', return_value=None):
        return starts.vote_key([starts.read_start(layers, 0)])


def test_thick_crossbars_before_the_meter():
    assert _read() == 1


def test_note_accidental_and_broken_strokes():
    assert _read(meter=None, note=True) == 0
    assert _read(meter=87) == 0
    assert _read(bars=1) == 0
    assert _read(strokes=1) == 0
    assert _read(place=2) == 0
