"""Check the ink for accidentals before scan pitch calculation."""

from unittest.mock import patch

import numpy as np

from scorereader import scan_signs


def _flat():
    image = np.zeros((128, 224), np.uint8)
    staff = dict(rows=[24, 44, 64, 84, 104], space=20)
    layers = dict(grey=image, bare=image, staves=[staff])
    note = dict(staff=0, cx=160, cy=64, place=0, sign=-1, stems=[], hollow=True, crisp_page=True)
    return layers, note


def _model_scores(kind, columns):
    def classify(layers, points, weights):
        scores = np.zeros((len(points), 19))
        for i, (_, x, y) in enumerate(points):
            if x in columns and y == 64:
                scores[i, kind] = 0.99
        return scores
    return classify


def test_two_models_confirm_the_accidental():
    for kind, sign in [(9, 1), (10, -1), (11, 0)]:
        layers, note = _flat()
        with patch('scorereader.classify.load_hand_weights', return_value={}), \
                patch('scorereader.classify.load_weights', return_value={}), \
                patch('scorereader.classify.classify_points', side_effect=_model_scores(kind, [125, 130])):
            scan_signs.recover(layers, [note])
        assert note['sign'] == sign


def test_keep_flat_if_only_one_column_supports_the_sharp():
    layers, note = _flat()
    with patch('scorereader.classify.classify_points', side_effect=_model_scores(9, [125])):
        scan_signs.recover(layers, [note])
    assert note['sign'] == -1


def test_keep_flat_if_the_models_disagree():
    layers, note = _flat()
    hand, printed = object(), object()

    def classify(layers, points, weights):
        kind = 9 if weights is hand else 11
        return _model_scores(kind, [125, 130])(layers, points, weights)

    with patch('scorereader.classify.load_hand_weights', return_value=hand), \
            patch('scorereader.classify.load_weights', return_value=printed), \
            patch('scorereader.classify.classify_points', side_effect=classify):
        scan_signs.recover(layers, [note])
    assert note['sign'] == -1
