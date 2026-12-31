"""Compare the key signature on the current page with the signature from the book."""
from __future__ import annotations

import pytest

from scorereader import signature_net, starts


def _read(monkeypatch, signs, predictions, *, book=-1, width=2, times=(), obscured=False, faint=()):
    rows = [
        dict(clef='G', under=1.6, over=1.3, wide=6.0 if obscured else 2.8,
             key=k, key_clef='G' if k else None, miss=0.9 if i in faint else 0.1, time={'common': True} if i in times else None)
        for i, k in enumerate(signs)
    ]
    layers = {'staves': [dict(system=i // width) for i in range(len(rows))]}
    monkeypatch.setattr(starts.headnet, 'weights', lambda: 'enabled')
    monkeypatch.setattr(signature_net, 'weights', lambda: {})
    monkeypatch.setattr(signature_net, 'predict', lambda data, weights: predictions)
    return starts._unsigned_page(layers, rows, book)


def test_a_page_can_have_no_signs_between_movements_in_the_same_key(monkeypatch):
    assert _read(monkeypatch, [0] * 6, [0] * 6) == (True, None)
    assert _read(monkeypatch, [0] * 6, [0, 0, -1, 0, 0, 0]) == (True, None)


def test_confirm_a_signature_that_begins_in_the_middle_of_a_page(monkeypatch):
    first = [0] * 4
    later = [-2] * 4
    assert _read(monkeypatch, first + [0, -2, -2, -2], first + later, book=1) == (True, first + later)


def test_keep_a_signed_opening_before_a_series_of_time_signatures(monkeypatch):
    assert _read(monkeypatch, [-1, 0, 0, 0, 0], [-1, 0, 0, 0, 0],
                 width=1, times=(1, 3, 4)) == (True, [-1, 0, 0, 0, 0])
    assert _read(monkeypatch, [-1, -1, 0, 0, 0, 0], [-1, -1, -1, 0, 0, 0],
                 width=1, times=(3, 4, 5), faint=(0,)) == (True, [-1, -1, 0, 0, 0, 0])


@pytest.mark.parametrize('signs,readings', [
    ([0, 0, 0, 0], [-1] * 4),
    ([-1, 0, 0, 0], [-1, 0, -1, 0]),
    ([0, 0, 0, 0], [None] * 4),
    ([-1, -1, -1, -1], [0] * 4),
])
def test_keep_a_confirmed_book_key_or_an_uncertain_page(monkeypatch, signs, readings):
    assert _read(monkeypatch, signs, readings) == (False, None)


@pytest.mark.parametrize('signs,readings', [
    ([0, 0, 0, 0, 0, 1], [0, 0, 1, 1, 1, 1]),
    ([0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1]),
    ([0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, -1]),
])
def test_do_not_split_a_system_or_assume_a_change_from_one_staff(monkeypatch, signs, readings):
    _, keys = _read(monkeypatch, signs, readings)
    assert keys is None


@pytest.mark.parametrize('length', [1, 4])
def test_keep_the_book_key_if_ink_hides_the_end_of_every_clef(monkeypatch, length):
    assert _read(monkeypatch, [0] * length, [0] * length, obscured=True) == (False, None)


def test_an_unavailable_model_or_missing_book_keeps_the_current_reader(monkeypatch):
    def unexpected(*args):
        pytest.fail('These checks must not run the local network.')

    rows = [dict(clef='G', key=0, miss=0.0, wide=2.8, over=1.5, under=1.7)] * 4
    monkeypatch.setattr(signature_net, 'predict', unexpected)
    monkeypatch.setattr(starts.headnet, 'weights', lambda: None)
    assert starts._unsigned_page({}, rows, -1) == (False, None)
    monkeypatch.setattr(starts.headnet, 'weights', lambda: 'enabled')
    monkeypatch.setattr(signature_net, 'weights', lambda: None)
    assert starts._unsigned_page({}, rows, 1) == (False, None)
    for book in (None, 0):
        assert starts._unsigned_page({}, rows, book) == (False, None)
