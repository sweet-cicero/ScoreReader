"""Test movements with no printed key signature inside a book of several hymns."""
from __future__ import annotations

import pytest

from scorereader import starts


def _page(key):
    return [dict(clef='G', over=1.4, under=1.7, wide=2.8, key_clef='G' if key else None, key=key, miss=0.0) for _ in range(4)]


def _pages(keys):
    return [_page(k) if k is not None else None for k in keys]


def test_two_repeated_signatures_with_a_natural_section_between_them():
    pages = _pages([-2, -2, 0, 0, 0, 1, 1, 1, 1])
    whole, votes = starts.hymn_page_keys(pages)
    assert whole == starts.hymn_key(pages) and whole
    assert votes == [whole, whole, 0, 0, 0, whole, whole, whole, whole]
    assert starts.page_key(pages[2], starts.vote_key(pages[2], -2), votes[2]) == 0
    assert starts.page_key(pages[1], -2, votes[1]) == -2


@pytest.mark.parametrize('keys', [
    [], [0], [-2, -2, 0, 0], [0, 0, 2, 2],
    [-2, -2, 0, 0, -2, -2], [-2, -2, 0, 1, 1],
    [-2, 0, 0, 1, 1], [-2, -2, 0, 0, 1],
    [-2, -2, None, 0, 0, 1, 1], [-2, -2, 0, None, 0, 1, 1],
])
def test_a_gap_or_uncertain_transition_keeps_the_hymn_vote(keys):
    pages = _pages(keys)
    whole, votes = starts.hymn_page_keys(pages)
    assert whole == starts.hymn_key([p for p in pages if p])
    assert votes == [whole] * len(pages)


@pytest.mark.parametrize('field,value', [('clef', None), ('weak', True), ('gaps', 1), ('miss', 0.9)])
def test_a_section_needs_a_majority_of_clear_staves(field, value):
    pages = _pages([-2, -2, 0, 0, 1, 1, 1])
    for page in pages[2:4]:
        for staff in page[2:]:
            staff[field] = value
    whole, votes = starts.hymn_page_keys(pages)
    assert whole and votes == [whole] * len(pages)


def test_multiple_transitions_keep_page_numbers_after_a_gap():
    pages = _pages([None, 1, 1, 0, 0, -1, -1, 0, 0, 1, 1, 1])
    whole, votes = starts.hymn_page_keys(pages)
    assert whole
    assert [i for i, k in enumerate(votes) if k == 0] == [3, 4, 7, 8]


def _book_vote(page, book):
    pages = _pages([book] * 4) + [page]
    whole, votes = starts.hymn_page_keys(pages)
    assert whole == book
    return votes[-1]


@pytest.mark.parametrize('book, local', [(-1, 1), (2, -1), (0, 1), (0, -1), (2, 1), (-3, -2)])
def test_repeated_faint_signatures_can_change_the_key_of_a_book_page(book, local):
    page = [dict(row, weak=True) for row in _page(local)]
    page[-1] = _page(0)[0]
    assert starts.vote_key(page) == local
    assert _book_vote(page, book) == local


def test_a_different_key_needs_a_clef_that_agrees_with_the_signs():
    page = [dict(row, weak=True) for row in _page(1)]
    page[-1] = _page(-1)[0]
    assert _book_vote(page, -1) == -1
    page[-1]['key_clef'] = 'F'
    assert _book_vote(page, -1) == 1


def test_preserve_a_second_sharp_if_the_first_is_the_only_clear_sign():
    page = [dict(row, weak=True) for row in _page(1)]
    for row in page[1:]:
        row['miss'] = 0.8
    assert _book_vote(page, 2) == 2
    page = _page(1)[:2] + _page(0)[:2]
    assert _book_vote(page, 2) == 2


def test_one_row_alone_cannot_change_the_book_vote():
    page = [dict(_page(-1)[0], weak=True)]
    assert _book_vote(page, 1) == 1


def test_an_unmarked_movement_starts_on_either_side_of_a_divider():
    pages = _pages([0, 0, None, -1, -1, -1, None, 0, 0, 2, 2])
    book, keys = starts.hymn_page_keys(pages, dividers={2, 6})
    assert book == -1
    assert keys[:2] == keys[7:9] == [0, 0]
    assert keys[3:6] == [book] * 3
    assert starts.page_key(pages[7], starts.vote_key(pages[7], -1), keys[7]) == 0
    assert starts.page_key(pages[9], starts.vote_key(pages[9], 0), keys[9]) == 2


def test_unmarked_opening_with_one_damaged_staff_or_one_false_sign():
    pages = _pages([2, 2, 2, None, 0, 0])
    pages[4][0] = _page(-1)[0]
    pages[5][1]['clef'] = pages[5][2]['clef'] = None
    book, keys = starts.hymn_page_keys(pages, dividers={3})
    assert book == 2
    assert keys[4:] == [0, 0]


@pytest.mark.parametrize('clefs', [0, 1])
def test_a_divider_needs_at_least_two_clear_clefs(clefs):
    pages = _pages([-2, -2, None, 0])
    for row in pages[-1][clefs:]:
        row['clef'] = None
    book, keys = starts.hymn_page_keys(pages, dividers={2})
    assert book == -2 and keys[-1] == book


def test_keep_the_signature_within_a_movement_and_after_a_digital_page():
    pages = _pages([1, 1, None, 1, 0, None, 0])
    book, keys = starts.hymn_page_keys(pages, dividers={2})
    assert keys == [book] * len(pages)
    assert book == 1


def test_a_cover_or_a_final_blank_page_is_not_a_divider():
    pages = _pages([None, 0, 1, 1, None])
    book, keys = starts.hymn_page_keys(pages, dividers={0, 4})
    assert book == 1 and keys == [book] * len(pages)


def test_a_wide_clef_can_hide_a_flat_at_the_start_of_a_movement():
    pages = _pages([-1, -1, None, 0, 0])
    for page in pages[-2:]:
        for row in page:
            row.update(over=1.4, under=1.2, wide=5.2)
        page[1].update(over=-0.3, under=0.7, wide=1.6)
        page[-1].update(clef=None)
    pages[-1][0].update(wide=2.8)
    book, keys = starts.hymn_page_keys(pages, dividers={2})
    assert book == -1 and keys[-2:] == [book, 0]
