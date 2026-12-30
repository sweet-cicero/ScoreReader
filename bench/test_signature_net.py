"""Check the key signature model and the conditions for a change in a scanned book."""

from __future__ import annotations

import numpy as np
import pytest

from scorereader import signature_net, starts


def _rows(keys):
    return [{'key': k, 'clef': 'G', 'key_clef': 'G' if k else None, 'weak': True, 'miss': 0.2} for k in keys]


def _decide(keys, detected, printed, width):
    staves = [{'system': i // width} for i in range(len(keys))]
    return signature_net.confirm(staves, _rows(detected), keys, printed, starts.KEY_SYSTEM)


def test_two_staff_systems_can_show_different_signatures():
    initial = [2, 2, 2, 2, -1, -1]
    found = _decide(initial, [2, 2, 3, 1, -1, 0], [2, 2, 3, 3, -1, -1], 2)
    assert found == [2, 2, 3, 3, -1, -1]
    assert initial == [2, 2, 2, 2, -1, -1]


def test_repeated_signs_survive_an_unreadable_staff_in_a_single_section():
    assert _decide([0] * 4, [0, -2, 0, 0], [-2, -2, 0, -2], 2) == [-2] * 4


@pytest.mark.parametrize(
    'events',
    [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 1, 0],
        [1, -1, 1, 0],
        [1, None, 1, 1],
        [1, 2, 1, 1],
    ],
)
def test_reject_a_tie_or_a_conflict_on_one_system(events):
    assert _decide([-3] * 4, [1, 1, 0, 0], events, 4) == [-3] * 4


def test_require_a_matching_rule_candidate():
    assert _decide([0, 0], [2, -1], [1, 1], 2) == [0, 0]


def test_an_independent_clear_conflict_blocks_the_network():
    rows = _rows([1, 3])
    rows[1]['weak'] = False
    staves = [{'system': 0}, {'system': 0}]
    assert signature_net.confirm(staves, rows, [3, 3], [1, 1], starts.KEY_SYSTEM) == [3, 3]


def test_do_not_move_a_single_staff_to_another_movement():
    assert _decide([2, -2, -2], [1, 1, 1], [1, 1, 0], 1) == [2, -2, -2]


def test_count_each_sign_once_and_reject_mixed_predictions():
    assert signature_net.decode([0, 1, 1, 0, 1, 0]) == 2
    assert signature_net.decode([2, 0, 2, 2]) == -2
    assert signature_net.decode([0, 0, 0]) == 0
    assert signature_net.decode([2, 0, 1]) is None
    assert signature_net.decode([1, 0] * 8) is None


def test_do_not_run_on_a_single_page_or_an_agreed_key(monkeypatch):
    def unexpected(*args):
        pytest.fail('No network check is necessary for this key.')

    monkeypatch.setattr(signature_net, 'predict', unexpected)
    for book, vote in [(None, 1), (1, 1), (-2, 0)]:
        rows = _rows([vote, vote])
        key = book if book is not None else vote
        assert starts._confirm_signature({}, rows, [key, key], key, book) == [key, key]


def test_switch_off_the_model_before_loading_the_weights(monkeypatch):
    def unexpected():
        pytest.fail('The fallback must not load the weights.')

    monkeypatch.setattr(signature_net, 'weights', unexpected)
    monkeypatch.setattr(starts.headnet, 'weights', lambda: None)
    assert starts._confirm_signature({}, _rows([1, 1]), [2, 2], 2, 2) == [2, 2]


def test_missing_weights_preserve_the_book_key(monkeypatch):
    monkeypatch.setattr(starts.headnet, 'weights', lambda: 'enabled')
    monkeypatch.setattr(signature_net, 'weights', lambda: None)
    assert starts._confirm_signature({}, _rows([-1, -1]), [2, 2], 2, 2) == [2, 2]


def test_model_size_and_blank_controls():
    params = signature_net.weights()
    assert params and sum(a.nbytes for a in params.values()) < 100_000
    staff = {'x0': 2, 'space': 8, 'rows': [16, 24, 32, 40, 48]}
    blank = np.full((64, 128), 255, np.uint8)
    blank[16:49:8] = 0
    assert signature_net.predict({'grey': blank, 'staves': [staff] * 34}, params) == [0] * 34


def test_use_the_model_only_to_confirm_a_change_in_a_book(monkeypatch):
    rows = _rows([1, 1])
    layers = {'staves': [{'system': 0}, {'system': 0}]}
    assert starts.vote_key(rows) == 1
    assert starts.page_key(rows, 1, 2) == 2
    monkeypatch.setattr(starts.headnet, 'weights', lambda: 'enabled')
    monkeypatch.setattr(signature_net, 'predict', lambda layers, params: [1, 1])
    assert starts._confirm_signature(layers, rows, [2, 2], 2, 2) == [1, 1]
    assert starts._confirm_signature(layers, rows, [3, 3], 3, 2) == [3, 3]


def test_a_model_conflict_on_one_system_preserves_the_other_systems():
    keys = _decide([2, 2, 2, 2], [2, 0, -1, -1], [2, None, -1, -1], 2)
    assert keys == [2, 2, -1, -1]
