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


def test_separate_examples_can_have_a_single_flat_signature():
    flat = dict(kind='flat', x0=105, bowl_place=-0.1)
    first = dict(clef='G', key_clef='G', key=-1, x1=80, miss=0.38, chains={('G', 'flat'): ([flat], 0.38)})
    plain = dict(clef='G', key=0, miss=0)
    rows = [first, plain, plain]

    def keys(gap=320, closed=True):
        staves = [dict(rows=[i * gap + j * 20 for j in range(5)], space=20, end_bar=closed) for i in range(3)]
        return system_keys(rows, [0, 1, 2], 0, staves)

    assert keys(gap=400) == [-1, 0, 0]
    assert keys(gap=400, closed=False) == [0, 0, 0]
    assert keys(gap=260) == [0, 0, 0]
    flat['bowl_place'] = -1
    assert keys(gap=400) == [0, 0, 0]
    flat.update(bowl_place=0, x0=145)
    assert keys(gap=400) == [0, 0, 0]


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


def test_later_signature_does_not_hide_the_opening_note_of_the_first_hymn():
    rows = [dict(clef='G', key=k, miss=0.03) for k in (0, 0, -2, -2, -2)]
    rows[0]['signs'] = [dict(kind='flat', place=8)]

    def keys(gap):
        staves = [dict(x0=0, x1=1000, rows=[140 * i + 10 * j + (gap if i >= 2 else 0) for j in range(5)])
                  for i in range(5)]
        return system_keys(rows, list(range(5)), -2, staves)

    assert keys(200) == [0, 0, -2, -2, -2]
    assert keys(0) == [-2] * 5
    rows[3]['weak'] = True
    assert keys(200) == [-2] * 5
    rows[3]['weak'] = False
    rows[0]['signs'][0]['place'] = 0
    assert keys(200) == [-2] * 5
