"""Check the key boundary between two hymns on one page."""
from scorereader.starts import system_keys


def _sections(width=570, gap=135, last_key=0, signs=False, weak=False, key=-2):
    rows = [dict(clef='G', key=k, miss=0.1) for k in (key, key, 0, 0, 0, last_key)]
    rows[1]['weak'] = weak
    if signs:
        rows[2]['signs'] = [dict(kind='flat')]
    staves = []
    y = 0
    for i in range(len(rows)):
        staves.append(dict(x0=100, x1=100 + (width if i == 1 else 1000), rows=[y + j * 10 for j in range(5)]))
        y += 40 + (gap if i == 1 else 100)
    return system_keys(rows, list(range(len(rows))), key, staves)


def test_short_final_staff_precedes_a_hymn_without_a_signature():
    assert _sections() == [-2, -2, 0, 0, 0, 0]
    assert _sections(key=1) == [1, 1, 0, 0, 0, 0]


def test_keep_the_key_without_a_clear_section_break():
    assert _sections(width=1000) == [-2] * 6
    assert _sections(gap=110) == [-2] * 6
    assert _sections(weak=True) == [-2] * 6


def test_keep_the_key_when_the_later_staves_show_signs():
    assert _sections(last_key=-2) == [-2] * 6
    assert _sections(signs=True) == [-2] * 6


def test_a_wide_gap_still_separates_full_width_hymns():
    assert _sections(width=1000, gap=200) == [-2, -2, 0, 0, 0, 0]
