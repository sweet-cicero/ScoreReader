"""Check parallel hairpin starts in printed vocal parts."""
from bench.test_vector_tips import _bar, _rise, _staves
from scorereader.dynamics import attach


def _fall(i, start, end):
    return dict(_rise(i, start, end), mark='diminuendo')


def test_parallel_openings_between_two_half_notes():
    bars = {i: [_bar((45, 0, 2, 1), (110, 2, 2, 1)), _bar((165, 0, 2, 1), (245, 2, 2, 1))]
            for i in range(2)}
    marks = [_fall(0, 74, 250), _fall(1, 79, 248)]
    assert [m['onset'] for m in attach(_staves(2), bars, marks)] == [2, 2]
    assert attach(_staves(2), bars, [marks[0]])[0]['onset'] == 0


def test_start_during_a_dotted_half_before_the_barline():
    bars = {
        0: [_bar((45, 0, 1, 1), (100, 1, 1, 1), (150, 2, 1, 1)), _bar((210, 0, 2, 1), (270, 2, 1, 1))],
        1: [_bar((45, 0, 3, 1)), _bar((210, 0, 2, 1), (270, 2, 1, 1))],
    }
    marks = [_fall(i, 155, 270) for i in range(2)]
    assert [(m['bar'], m['onset']) for m in attach(_staves(2), bars, marks)] == [(0, 2), (0, 2)]
    assert attach(_staves(2), bars, [marks[1]])[0]['bar'] == 1


def test_sixteenth_marks_the_start_during_a_half_note():
    bars = {
        0: [_bar((40, 0, 1, 1), (90, 1, 0.5, 1), (132, 1.5, 0.25, 1), (160, 1.75, 0.25, 1),
                 (195, 2, 1, 1), (250, 3, 1, 1))],
        1: [_bar((40, 0, 2, 1), (195, 2, 1, 1), (250, 3, 1, 1))],
    }
    marks = [_fall(i, 120, 250) for i in range(2)]
    assert [m['onset'] for m in attach(_staves(2), bars, marks)] == [1.5, 1.5]


def test_quarters_lead_to_a_sustained_peak():
    bars = {0: [_bar((45, 0, 1, 1), (102, 1, 1, 1), (160, 2, 1, 1), (220, 3, 2, 1), (280, 5, 1, 1))]}
    rise = _rise(0, 70, 197)
    result = attach(_staves(1), bars, [rise, _fall(0, 244, 280)])
    assert [(m['onset'], m['end_onset']) for m in result] == [(1, 3), (3, 5)]
    assert attach(_staves(1), bars, [rise])[0]['onset'] == 0
