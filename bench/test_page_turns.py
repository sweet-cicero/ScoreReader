"""Check the printed destination and the last event before a page turn."""
from fractions import Fraction
import io
from types import SimpleNamespace

import pytest

from bench.test_abc_roundtrip import _note, assert_abc_markings, musicxml_to_parts, parse_abc
from scorereader import expression, markings
from scorereader.abc_export import to_abc
from scorereader.music import direction_text, musicxml

_STAVES = [dict(lines=[top + i * 5 for i in range(5)], x0=50, x1=480) for top in (100, 200)]


def _words(lines, top=260):
    words = []
    for row, line in enumerate(lines):
        y = top + 12 * row
        for i, text in enumerate(line.split()):
            x = 170 + 28 * i
            words.append(dict(text=text, x0=x, x1=x + 24, top=y, bottom=y + 10))
    return words


@pytest.mark.parametrize('lines', [
    ['(Continue on next page.)'],
    ['Continue on the next page.'],
    ['(Continue on the next page with the Kathisma)'],
    ['(Continue on the next', 'page with verse 4.)'],
    ['Continue on to either page 2 (long version)', 'or page 5 (short version)'],
])
def test_page_turn_after_last_rest(lines):
    cue, = expression.vector(_words(lines), _STAVES)
    text = ' '.join(lines)
    assert (cue['mark'], cue['staff'], cue['target_x']) == ('proceed', 1, 480)
    assert direction_text(cue) == text
    note = dict(_note(0, 2, 1, 'F', 4), x=300)
    rest = dict(x=400, voice=1, onset=Fraction(2), length=Fraction(1))
    bar = dict(key=0, clef='G', notes=[note], rests=[rest])
    record, = markings.attach(_STAVES, {1: [bar]}, [cue])
    assert (record['text'], record['onset'], record['placement']) == (text, 3, 'below')
    parts = [[bar]]
    xml = musicxml_to_parts(io.StringIO(musicxml(parts)))[0]
    assert xml[0][0]['markings'][0]['text'] == text
    assert xml[0][0]['markings'][0]['onset'] == 3
    assert_abc_markings(parts, parse_abc(to_abc(parts), strict_meter=False))


def test_page_turn_must_follow_the_last_staff():
    words = _words(['(Continue on the next page.)'], 355)
    assert len(expression.vector(words, _STAVES)) == 1
    assert expression.vector(_words(['(Continue on the next page.)'], 155), _STAVES) == []
    assert expression.vector(_words(['(Continue on the next page.)'], 510), _STAVES) == []


def test_ignore_unrelated_or_incomplete_instructions():
    for text in ('Continue on the next', 'Continue on the next page of the handout',
                 '(Continue on the next page', 'Continue on to either page 3 (long version)'):
        assert expression.vector(_words([text]), _STAVES) == []
        assert expression.normalize(text, direction=True) is None
    rows = _words(['(Continue on the next', 'page with verse 4.)'])
    for word in rows[4:]:
        word['top'] += 35
        word['bottom'] += 35
    assert expression.vector(rows, _STAVES) == []


def test_visible_page_turn_annotation():
    label = '(Continue on next page.)'
    items = [dict(contents=label, x0=140, x1=320, top=348, bottom=362,
                  data=dict(Subtype=SimpleNamespace(name='FreeText'), F=flags)) for flags in (0, 4, 6)]
    words = expression.printed_instructions(SimpleNamespace(annots=items))
    assert len(words) == 1
    cue, = expression.vector(words, _STAVES)
    assert (cue['text'], cue['target_x'], cue['staff']) == (label, 480, 1)


@pytest.mark.parametrize('first, tail', [
    ('(Continue with the following stichoi (verses)', 'and troparia of the First Canon of the 6th Ode)'),
    ('(Continue with the following verses and katavasiae of the 3rd Odes', 'of the 1st & 2nd Festal Canon)'),
])
def test_scanned_destination_after_the_last_system(first, tail):
    from scorereader import cli

    def staff(y):
        return dict(left=50, right=480, lines=[[(0, y + k), (500, y + k)] for k in range(0, 25, 5)])

    places = [dict(staves=[0], x=[[50, 480]], lines=[list(range(100, 125, 5))]),
              dict(staves=[1, 2], x=[[50, 480], [60, 410]],
                   lines=[list(range(175, 200, 5)), list(range(225, 250, 5))])]
    ready = dict(grey=SimpleNamespace(shape=(600, 500)), staves=[staff(100), staff(150), staff(200)], places=places)
    cue = dict(contents=first + ' \r\r' + tail, x0=110, x1=390, top=245, bottom=281,
               data=dict(Subtype=SimpleNamespace(name='FreeText'), F=4))
    page = SimpleNamespace(width=500, height=600, annots=[cue])
    cli._map_pdf_instructions(page, ready)
    assert 'system_directions' not in places[0]
    item, = places[1]['system_directions']
    assert (item['text'], item['target_x'], item['y']) == (first + ' ' + tail, 410, 276)
    assert expression.vector(_words([first]), _STAVES) == []
    assert expression.vector(_words(['(Continue with the following verses of a poem)']), _STAVES) == []
