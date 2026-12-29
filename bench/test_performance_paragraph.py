"""Check the text after a printed performance heading below the last staff."""
from copy import deepcopy

import pytest

from bench.audit_markings import check_exports, check_split
from scorereader import expression, markings


def _row(text, y, x=24):
    words = []
    for token in text.split():
        right = x + len(token) * 5
        words.append(dict(text=token, x0=x, x1=right, top=y, bottom=y + 10))
        x = right + 3
    return words


_STAFF = dict(x0=20, x1=520, lines=[100, 105, 110, 115, 120], system=0)


@pytest.mark.parametrize('lines', [
    ['PERFORMANCE NOTE: Sing the last verse twice.'],
    ['Performance note: Sing the first verse', 'with the full choir.'],
    ['PERFORMANCE NOTE: Keep the initial pitch,', 'then sing the next two phrases', 'a step lower.'],
])
def test_keep_complete_paragraph_and_both_exports(lines):
    words = [w for i, line in enumerate(lines) for w in _row(line, 158 + 14 * i)]
    footer = _row('Edition 2030', 158 + 14 * len(lines))
    source = words + footer
    before = deepcopy(source)
    cue, = expression.vector(source, [_STAFF])
    assert source == before
    text = ' '.join(lines)
    assert cue['text'] == text
    assert cue['mark'] == expression.normalize(text, direction=True) == 'performance-note'
    assert expression.without_markings(source, [cue]) == footer
    heading, = expression.vector(_row('PERFORMANCE NOTE:', 158), [_STAFF])
    for key in ('x', 'y', 'target_x', 'staff'):
        assert cue[key] == heading[key]
    notes = [dict(step='E', octave=4, alter=0, midi=64, x=55, voice=1, onset=0, length=2)]
    bars = [dict(key=0, clef='G', notes=notes, system=0)]
    mark, = markings.attach([_STAFF], {0: bars}, [cue])
    assert mark['placement'] == 'below' and mark['onset'] == 0 and mark['text'] == text
    assert check_exports([bars], {}) == {}
    assert check_split([bars], {}) == {}


def test_keep_unrelated_text_separate():
    row = _row('PERFORMANCE NOTE: Keep the pitch', 158)
    for other in (_row('Credit.', 210), _row('Credit.', 172, x=392), _row('Credit.', 158, x=414)):
        cue, = expression.vector(row + other, [_STAFF])
        assert cue['text'] == 'PERFORMANCE NOTE'
        assert all(w in expression.without_markings(row + other, [cue]) for w in other)
    for text in ('Sing only the first verse.', 'Note: Sing quietly.', 'Performance note: No ending'):
        assert expression.normalize(text, direction=True) != 'performance-note'


def test_do_not_join_text_between_two_staves():
    lower = dict(_STAFF, lines=[225, 230, 235, 240, 245], system=1)
    text = _row('PERFORMANCE NOTE: Start softly.', 158)
    assert not any(c['text'].endswith('softly.') for c in expression.vector(text, [_STAFF, lower]))


def test_stop_before_another_column_or_the_next_footer():
    left = _row('PERFORMANCE NOTE: Use the first pitch.', 158)
    right = _row('Second column.', 158, 350)
    assert not any('Second column.' in m['text'] for m in expression.vector(left + right, [_STAFF]))
    footer = _row('Printed in 2025.', 172)
    cue, = expression.vector(left + footer, [_STAFF])
    assert cue['text'] == 'PERFORMANCE NOTE: Use the first pitch.'
    assert expression.without_markings(left + footer, [cue]) == footer
