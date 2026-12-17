"""Check a row of wedges over a recitation between two systems."""
from bench.test_vector_tips import _bar, _staves
from scorereader.dynamics import attach


def _recitation(level=True, pair=True, rest=False, divide=False):
    staves = _staves(4)
    for i, staff in enumerate(staves):
        staff.update(system=i // 2, number=i % 2, x1=600)
    bars = {1: [_bar((62, 0, 2, 1), (127, 2, 3, 1), (190, 5, 1, 1), (271, 6, 1, 1))],
            2: [_bar((62, 0, 1, 1), (341, 1, 1, 1), (422, 2, 1, 1), (490, 3, 1, 1))]}
    if divide:
        staves[2]['barlines'] = [96]
    if rest:
        bars[2][0]['notes'][0]['rest'] = True
    marks = [dict(mark='crescendo', x=112, x2=289, y=325)]
    if level:
        marks.append(dict(mark='mf', x=43, y=337))
    if pair:
        marks.append(dict(mark='diminuendo', x=315, x2=420, y=326))
    return next(m for m in attach(staves, bars, marks) if m['mark'] == 'crescendo')


def test_keep_a_wedge_in_the_row_above_a_recitation():
    result = _recitation()
    assert (result['staff'], result['placement'], result['onset'], result['end_onset']) == (2, 'above', 0, 1)


def test_prefer_the_sounding_part_for_an_isolated_wedge_or_rest():
    for args in [dict(level=False), dict(pair=False), dict(rest=True), dict(divide=True)]:
        result = _recitation(**args)
        assert (result['staff'], result['placement']) == (1, 'below')
