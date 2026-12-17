"""Check triplet brackets on descending lines of a choir score."""

import cv2
import numpy as np

from scorereader import triplets


def _descending_score(rows, *, hook=True, digit=True):
    bare = np.zeros((500, 300), np.uint8)
    heads = []
    staves = []
    for i, y in enumerate(rows):
        staves.append(dict(system=0))
        cv2.line(bare, (60, y), (120, y + 8), 1, 3)
        if hook:
            cv2.line(bare, (60, y), (60, y + 10), 1, 3)
        if digit:
            cv2.putText(bare, '3', (126, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1, 2)
        cv2.line(bare, (150, y + 12), (210, y + 20), 1, 3)
        cv2.line(bare, (210, y + 20), (210, y + 30), 1, 3)
        cv2.line(bare, (50, y + 20), (139, y - 3), 1, 2)
        for j, x in enumerate((70, 135, 200)):
            direction = 'up' if j else 'down'
            stem = dict(direction=direction, x=x, end=y + 30 if j else y + 120)
            heads.append(dict(cx=x, cy=y + 72 + 10 * j, staff=i, stems=[stem]))
    layers = dict(bare=bare, staves=staves, space=20, words=[])
    return triplets.mark_triplets(layers, heads), heads


def test_triplets_with_a_slur_and_a_stem_change():
    brackets, heads = _descending_score([50, 260])
    assert [b['heads'] for b in brackets] == [3, 3]
    assert [h['triplet'] for h in heads] == [['down'], ['up'], ['up']] * 2


def test_require_both_hooks_the_number_and_a_matching_bracket():
    assert not _descending_score([50])[0]
    assert not _descending_score([50, 260], hook=False)[0]
    assert not _descending_score([50, 260], digit=False)[0]
