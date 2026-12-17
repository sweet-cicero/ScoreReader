"""Check a dotted half rest at the start of a three-beat measure."""
import io
from fractions import Fraction

from bench.audit_markings import check_exports, check_split
from bench.test_abc_roundtrip import musicxml_to_parts, parse_abc
from scorereader import vector
from scorereader.abc_export import to_abc


def _entry(dot=True, count=3):
    staves = [dict(x0=30, x1=450, lines=[top + i * 6 for i in range(5)], gap=6)
              for top in (80, 170)]
    lines = [dict(x=x, top=80, bottom=194) for x in (30, 200, 420)]
    signs = [dict(kind='dynamic f', x=x, y=y, wide=6, size=24) for x, y in [(70, 154), (245, 68)]]
    for x, y in ((80, 92), (80, 164), (245, 182)):
        signs.append(dict(kind='rest 2', x=x, y=y, wide=6, size=24))
        if dot:
            signs.append(dict(kind='dot', x=x + 9, y=y - 2.5, wide=3, size=24))
    for i in range(count):
        for x, y, down in [(80 + 30 * i, 188, True), (245 + 30 * i, 83, False), (245 + 30 * i, 170, False)]:
            signs.append(dict(kind='head black', x=x, y=y, wide=6, size=24))
            lines.append(dict(x=x if down else x + 6, top=y if down else y - 21, bottom=y + 21 if down else y))
    return vector._read(staves, signs, [], lines, [], [], '')


def test_dotted_half_before_entry_and_in_silent_voice():
    result = _entry()
    parts = result['parts']
    assert [(i, j, r['voice'], r['length']) for i, part in enumerate(parts)
            for j, bar in enumerate(part) for r in bar.get('rests', [])] == [
        (0, 0, 1, 3), (1, 0, 1, 3), (1, 1, 2, 3)]
    assert [(m['staff'], m['bar'], m['voice']) for m in result['dynamics']] == [(0, 1, 1), (1, 0, 2)]
    assert not check_exports(parts, result['names'], result['musicxml'])
    assert not check_split(parts, result['names'])
    xml = musicxml_to_parts(io.StringIO(result['musicxml']))[0]
    assert xml[0][0]['rests'][0]['length'] == 3
    abc = parse_abc(to_abc(parts), strict_meter=False)['voices']
    assert [e['length'] for e in abc['P1']['bars'][0]['events']] == [3]


def test_require_dot_and_three_beats():
    for result in (_entry(dot=False), _entry(count=2), _entry(count=4)):
        assert result['parts'][0][0]['rests'][0]['length'] == Fraction(2)
        assert not result['parts'][1][0].get('rests')
