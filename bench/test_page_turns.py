"""Check the printed destination and the last event before a page turn."""
from fractions import Fraction
import io
from types import SimpleNamespace

import pytest

from bench.test_abc_roundtrip import _note, assert_abc_markings, assert_marking_roundtrip, musicxml_to_parts, parse_abc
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


@pytest.mark.parametrize('show', [True, False])
def test_visible_catchword_on_a_scanned_page(monkeypatch, show):
    import numpy as np
    from scorereader import cli, vector

    words = [dict(text='[old', x0=378, x1=405, top=248, bottom=258),
             dict(text='line…]', x0=406, x1=468, top=248, bottom=258),
             dict(text='[new', x0=410, x1=429, top=249, bottom=259),
             dict(text='line…]', x0=432, x1=456, top=249, bottom=259)]
    monkeypatch.setattr(vector, 'extract_decoded_pdf_words', lambda page: (words, []))
    page = SimpleNamespace(width=500, height=300, annots=[], chars=[dict(text='[', x0=410, top=249)])
    grey = np.full((600, 1000), 255, np.uint8)
    # A patch can leave the tops of two old brackets visible.
    grey[497:499, 758:766] = 0
    grey[497:499, 930:936] = 0
    if show:
        grey[500:513, 822:857:5] = 0
        grey[500:513, 866:912:5] = 0
    staff = dict(left=100, right=960, lines=[[(0, y), (1000, y)] for y in range(400, 441, 10)])
    place = dict(staves=[0], x=[[120, 980]], lines=[list(range(424, 465, 10))])
    cli._map_pdf_instructions(page, dict(grey=grey, staves=[staff], places=[place]))
    if not show:
        assert 'system_directions' not in place
        return
    cue, = place['system_directions']
    assert cue['text'] == '[new line…]'
    assert (cue['x'], cue['y'], cue['target_x']) == (886, 532, 980)
    assert cue['page_turn'] and cue['after_note']


def test_preserve_printed_brackets_and_hyphens_when_ocr_truncates_a_cue(monkeypatch):
    import numpy as np
    from scorereader import ocr, scan_tempo

    staff = dict(rows=[100, 110, 120, 130, 140], x0=10, x1=480)
    words = [dict(x0=365, x1=480, top=174, bottom=189, text='[New line.')]
    visible = [dict(words[0], text='[New - line…]')]
    cue, = expression.vector(visible, [staff])
    monkeypatch.setattr(ocr, 'program', lambda: 'tesseract')
    monkeypatch.setattr(expression, '_crops', lambda *args: [None])
    monkeypatch.setattr(expression, '_scan_words', lambda *args: words)
    monkeypatch.setattr(scan_tempo, 'changes', lambda *args, **kwargs: [])
    layers = dict(ink=np.zeros((240, 540), dtype=np.uint8), space=10)
    result, = expression.scan(layers, [staff], [])
    assert result['text'] == '[New line.'
    annotated = dict(staff, system_directions=[cue])
    result, = expression.scan(layers, [annotated], [])
    assert result['text'] == '[New - line…]'


@pytest.mark.parametrize('with_cue', [False, True])
@pytest.mark.parametrize('hidden_left', [52, 320, -115, 502])
def test_pronunciation_below_scanned_staff(monkeypatch, with_cue, hidden_left):
    import numpy as np
    from scorereader import cli, ocr, vector

    footnotes = ['Pronounced “LAY-lo”', '*Pronounced RAY-lo']
    words = _words(footnotes, 238)
    words.append(dict(text='*Pronounced HIDDEN-word', x0=hidden_left, x1=hidden_left + 90,
                      top=266, bottom=276))
    if with_cue:
        words.extend([dict(text=t, x0=x, x1=x + w, top=250, bottom=260)
                      for t, x, w in [('[Continue', 390, 36), ('.', 429, 3), ('.', 436, 3), ('.', 443, 3), (']', 458, 3)]])
    monkeypatch.setattr(vector, 'extract_decoded_pdf_words', lambda page: (words, []))
    chars = [dict(text=c, x0=w['x0'], top=w['top']) for w in words for c in w['text']]
    page = SimpleNamespace(width=500, height=300, annots=[], chars=chars)
    grey = np.full((600, 1000), 255, np.uint8)
    # Letters across the page must not make a cropped instruction visible.
    grey[532:552, 820:940:3] = 0
    for word in words:
        if 'HIDDEN' not in word['text']:
            y = 2 * word['top']
            start = 15 if word['text'] == '.' else 3
            grey[y + start:y + 16, 2 * word['x0']:2 * word['x1']:4] = 0
    staff = dict(left=100, right=960, lines=[[(0, y), (1000, y)] for y in range(400, 441, 10)])
    place = dict(staves=[0], x=[[120, 980]], lines=[list(range(424, 465, 10))])
    cli._map_pdf_instructions(page, dict(grey=grey, staves=[staff], places=[place]))
    monkeypatch.setattr(ocr, 'program', lambda: None)
    upper = dict(rows=[310, 320, 330, 340, 350], x0=120, x1=980,
                 system_directions=place.get('system_directions', []))
    lower = dict(upper, rows=place['lines'][0], system_directions=[])
    controls = dict(ink=np.zeros_like(grey), space=10)
    result = expression.scan(controls, [upper, lower], [])
    assert [q['text'] for q in result if q.get('final_release')] == footnotes
    cues = [q['text'] for q in result if q.get('page_turn')]
    assert cues == (['[Continue . . . ]'] if with_cue else [])
    for cue in result:
        assert (cue['staff'], cue['target_x']) == (1, 980)
        assert expression.normalize(cue['text'], direction=True) == cue['mark']
    for text in ['Pronounced more slowly', 'Pronounced non-legato']:
        assert not expression.vector(_words([text]), _STAVES)


def test_language_guide_stops_before_the_credit():
    lines = ['In the first language:', 'A is pronounced AH.',
             'The letter a has a long sound. Let the sound continue until the next consonant.',
             'B is pronounced BEE.', 'The letter b has a short sound at the start of each syllable,',
             'so use the same sound in the second syllable and keep the vowel short.']
    words = []
    for j, line in enumerate(lines + ['Printed by the choir.']):
        y = 255 + 12 * j + (12 if j >= 3 else 0)
        words.append(dict(text=line, x0=50, x1=50 + 5 * len(line), top=y, bottom=y + 10))
    guide, = expression.vector(words, _STAVES)
    text = ' '.join(lines)
    assert len(text) > 256
    assert guide['final_release'] and guide['staff'] == 1
    assert guide['text'] == direction_text(guide) == text
    assert expression.normalize(text) is None
    assert expression.normalize(text + 'x' * 1024 + '.', direction=True) is None
    assert not expression.vector([words[0], words[-1]], _STAVES)
    bar = dict(key=0, clef='F', notes=[dict(_note(0, 2, 1, 'F', 3), x=320)])
    record, = markings.attach(_STAVES, {1: [bar]}, [guide])
    assert (record['placement'], record['onset']) == ('below', 2)
    parts = [[bar]]
    xml = musicxml_to_parts(io.StringIO(musicxml(parts)))[0]
    assert xml[0][0]['markings'][0]['text'] == text
    assert_abc_markings(parts, parse_abc(to_abc(parts), strict_meter=False))


def test_refrain_with_a_dynamic_change_starts_inside_the_system():
    text = 'Refrain (softer each time)'
    cue, = expression.vector(_words([text], 80), _STAVES)
    assert cue['mark'] == 'refrain' and direction_text(cue) == text
    first, second = [dict(key=0, clef='G', notes=[dict(_note(0, 1, 1, 'B', 4), x=x)]) for x in (100, 176)]
    mark, = markings.attach(_STAVES, {0: [first, second]}, [cue])
    assert (mark['bar'], mark['onset'], mark['placement']) == (1, 0, 'above')
    assert not expression.vector(_words(['Refrain (at each time)'], 80), _STAVES)
    assert_abc_markings([[first, second]], parse_abc(to_abc([[first, second]]), strict_meter=False))


@pytest.mark.parametrize('parts', [['After the verse, sing again from the beginning.'],
                                   ['After the verse, sing again', 'from the beginning.']])
def test_return_beside_a_short_staff(parts):
    staff = dict(_STAVES[0], x1=150)
    cue, = expression.vector(_words(parts, 96), [staff])
    assert cue['mark'] == 'repeat' and direction_text(cue) == ' '.join(parts)
    bar = dict(key=0, clef='G', notes=[dict(_note(0, 3, 1, 'B', 4), x=140)])
    mark, = markings.attach([staff], {0: [bar]}, [cue])
    assert mark['onset'] == 3
    assert not expression.vector(_words(['After the verse, sing again'], 96), [staff])
    assert_abc_markings([[bar]], parse_abc(to_abc([[bar]]), strict_meter=False))


@pytest.mark.parametrize('lines', [['Priest: With strength!'], ['Deacon: Dhinamis! or With strength!'],
                                   ['Priest:', 'With strength!'], ['Deacon: With strength!', 'or Dynamis!']])
def test_spoken_call_is_separate_from_the_sung_response(lines):
    words = _words(lines, 158)
    response = _words(['With strength!'], 236)
    cue, = expression.vector(words + response, _STAVES)
    assert cue['mark'] == 'performance-note'
    assert direction_text(cue) == ' '.join(lines)
    assert expression.without_markings(words + response, [cue]) == response
    assert not expression.vector(_words(['Priest: Text'], 158), _STAVES)
    assert (cue['staff'], cue['target_x']) == (1, words[0]['x0'])
    bar = dict(key=0, clef='G', notes=[dict(_note(0, 2, 1, 'A', 4), x=170)])
    event, = markings.attach(_STAVES, {1: [bar]}, [cue])
    assert (event['voice'], event['onset'], event['placement']) == (1, 0, 'above')
    assert_abc_markings([[bar]], parse_abc(to_abc([[bar]]), strict_meter=False))


@pytest.mark.parametrize('edges,expected', [([190, 193], 1), ([190], 0), ([240, 243], 0), ([190, 203], 0)])
def test_spoken_call_across_a_double_bar(edges, expected):
    staff = dict(_STAVES[0], barlines=[50, *edges, 480])
    words = _words(['Deacon: With strength!'], 72)
    cue, = expression.vector(words, [staff])
    # The held chord is closer to the first word than the new phrase.
    bars = [dict(key=0, clef='G', notes=[dict(_note(0, 4, 1, 'A', 4), x=x)]) for x in (145, 210)]
    record, = markings.attach([staff], {0: bars}, [cue])
    assert (record['bar'], record['onset']) == (expected, 0)
    assert_abc_markings([bars], parse_abc(to_abc([bars]), strict_meter=False))
    restored = musicxml_to_parts(io.StringIO(musicxml([bars])))[0]
    assert_marking_roundtrip([bars], restored)


def test_singer_passes_and_credit_above_the_same_staff():
    text = 'Choir: 1st, 2nd, & 4th time'
    words = _words([text], 70)
    credit = dict(text='Arranger', x0=358, x1=402, top=70, bottom=80)
    staff = dict(_STAVES[0], barlines=[167, 171], repeat_edges=[(171, 'repeat_forward')])
    cue, = expression.vector([*words, credit], [staff])
    assert (cue['mark'], cue['text']) == ('repeat', text)
    assert cue['target_x'] > 171
    assert expression.without_markings([*words, credit], [cue]) == [credit]
    assert not expression.vector([*words, credit], [dict(staff, repeat_edges=[])])


def test_spoken_call_to_the_right_of_a_short_staff():
    staff = dict(_STAVES[0], x1=150)
    cue, = expression.vector(_words(['Priest:', 'With strength!'], 100), [staff])
    assert cue['target_x'] == 150
    bar = dict(key=0, clef='G', notes=[dict(_note(0, 3, 1, 'B', 4), x=140)])
    record, = markings.attach([staff], {0: [bar]}, [cue])
    assert record['onset'] == 3


@pytest.mark.parametrize('include_boxes', [False, True])
def test_scanned_pdf_keeps_lyrics_outside_the_instruction_boxes(include_boxes):
    import numpy as np
    from scorereader import cli

    lines = [[(10, y), (490, y)] for y in range(90, 131, 10)]
    staff = dict(left=10, right=490, space=10, lines=lines)
    place = dict(top=25, bottom=205, staves=[0], x=[[30, 510]], lines=[[70, 80, 90, 100, 110]])
    ready = dict(grey=np.zeros((280, 540), dtype=np.uint8), staves=[staff], places=[place])
    if include_boxes:
        place['system_directions'] = [
            dict(mark='performance-note', box=[40, 171, 212, 184], text='*Pronounced ZEE'),
            dict(mark='proceed', box=[391, 171, 510, 184], text='[sing now …]', page_turn=True),
        ]

    def word(text, left, right, top=192):
        return dict(text=text, fontname='Times', x0=left, x1=right, top=top, bottom=top + 12)

    words = [word('sing', 380, 410, 150), word('*Pronounced', 20, 138), word('ZEE', 147, 191),
             word('home', 245, 280), word('[sing', 372, 413), word('now', 417, 451), word('…]', 460, 480)]
    bands, notes = cli.map_pdf_words_to_clean(words, (540, 280), ready, page_idx=3)
    if include_boxes:
        assert [s['text'] for s in notes] == ['sing', 'home']
        assert [s['band'] for s in notes] == [(3, 0), (3, 1)]
        assert (bands[1]['x0'], bands[1]['x1']) == (265, 300)
    else:
        assert len(notes) == len(words)


@pytest.mark.parametrize('text,left,top', [('REFRAIN:', 433, 129), ('Refrain', 490, 104),
                                            ('Refrain', 455, 151)])
def test_return_to_the_refrain_at_the_last_release(text, left, top):
    staves = [_STAVES[0], dict(_STAVES[1], number=1)]
    word = dict(text=text, x0=left, x1=left + 48, top=top, bottom=top + 10)
    words = _words(['Amen.'], top) + [word]
    cue, = expression.vector(words, staves)
    assert (cue['mark'], cue['staff'], cue['final_release']) == ('refrain', 0, True)
    assert expression.without_markings(words, [cue]) == words[:-1]
    notes = [dict(_note(0, 1, 1, 'F', 4), x=390), dict(_note(1, 2, 1, 'E', 4), x=430)]
    bar = dict(key=0, clef='G', notes=notes)
    mark, = markings.attach(staves, {0: [bar]}, [cue])
    assert (mark['onset'], mark['placement'], mark['text']) == (3, 'below', text)
    parts = [[bar]]
    parsed = musicxml_to_parts(io.StringIO(musicxml(parts)))[0]
    result, = parsed[0][0]['markings']
    assert (result['text'], result['onset']) == (text, 3)
    assert_abc_markings(parts, parse_abc(to_abc(parts), strict_meter=False))


def test_keep_refrain_words_in_prose_separate_from_a_return():
    word = dict(text='Refrain', x0=455, x1=500, top=135, bottom=145)
    adjacent = dict(word, text='the', x0=431, x1=452)
    assert not expression.vector([adjacent, word], _STAVES)
    assert not expression.vector([dict(word, text='(Refrain)')], _STAVES)
    assert not expression.vector([dict(word, top=280, bottom=290)], _STAVES)
    assert not expression.vector([dict(word, x0=240, x1=285)], _STAVES)
    assert not expression.vector([dict(word, x0=442, x1=471, top=105, bottom=115)], _STAVES)


def test_a_refrain_heading_needs_a_following_event():
    bar = dict(key=0, clef='G', notes=[dict(_note(0, 1, 1, 'G', 4), x=400)])
    abc = to_abc([[bar]])
    for text in ('"^Refrain"', '"^(Refrain)"', '"_Refrain 2"'):
        with pytest.raises(AssertionError, match='A marking has no event'):
            parse_abc(abc.replace('G |', 'G ' + text + ' |'), strict_meter=False)


@pytest.mark.parametrize('pause,side', [(False, 'above'), (True, 'above'), (True, 'below')])
def test_refrain_over_the_last_event_or_between_measure_rests(pause, side):
    staff = dict(_STAVES[0], barlines=[380, 383, 477, 480])
    staves = [staff, dict(_STAVES[1], number=1)]
    x, y = (410, 140) if side == 'below' else (440, 84)
    word = dict(text='Refrain', x0=x, x1=x + 38, top=y, bottom=y + 10)
    cue, = expression.vector([word], staves)
    bar = dict(key=0, clef='G', notes=[dict(_note(0, 1, 1, 'B', 4), x=360)])
    if pause:
        bar['rests'] = [dict(x=432, onset=Fraction(1), voice=1, length=Fraction(2))]
    else:
        bar['notes'].append(dict(_note(1, 2, 1, 'A', 4), x=410))
    mark, = markings.attach(staves, {0: [bar]}, [cue])
    assert (mark['mark'], mark['onset'], mark['placement']) == ('refrain', 1, side)
    parts = [[bar]]
    parsed = musicxml_to_parts(io.StringIO(musicxml(parts)))[0]
    result, = parsed[0][0]['markings']
    assert (result['text'], result['onset']) == ('Refrain', 1)
    assert_abc_markings(parts, parse_abc(to_abc(parts), strict_meter=False))


def test_a_word_between_verses_does_not_start_a_refrain():
    word = dict(text='Refrain', x0=410, x1=448, top=140, bottom=150)
    staves = [dict(_STAVES[0], barlines=[383, 480]), dict(_STAVES[1], number=1)]
    assert not expression.vector([word], staves)


@pytest.mark.parametrize('text,left,top,bar', [('Refrain', 220, 82, 1), ('Refrain:', 22, 108, 0),
                                                ('Intercessory Refrain', 213, 68, 0)])
def test_refrain_entry_at_a_double_bar_or_the_opening(text, left, top, bar):
    staves = [dict(_STAVES[0], barlines=[218, 221])]
    words = [dict(w, x0=left + 29 * i, x1=left + 29 * i + 26)
             for i, w in enumerate(_words([text], top))]
    cue, = expression.vector(words, staves)
    assert expression.normalize(text, direction=True) == 'refrain'
    assert direction_text(cue) == text
    bars = [dict(key=0, clef='G', notes=[dict(_note(0, 1, 1, 'C', 4), x=x)]) for x in (209, 241)]
    record, = markings.attach(staves, {0: bars}, [cue])
    assert (record['bar'], record['onset'], record['placement']) == (bar, 0, 'above')
    parsed = musicxml_to_parts(io.StringIO(musicxml([bars])))[0]
    assert parsed[0][bar]['markings'][0]['text'] == text
    assert_abc_markings([bars], parse_abc(to_abc([bars]), strict_meter=False))


def test_an_interior_refrain_starts_at_the_first_note_under_the_word():
    cue, = expression.vector(_words(['Refrain'], 81), _STAVES)
    notes = [dict(_note(i, 1, 1, 'E', 4), x=x) for i, x in enumerate((151, 171, 190))]
    record, = markings.attach(_STAVES, {0: [dict(notes=notes)]}, [cue])
    assert (record['bar'], record['onset']) == (0, 1)
    assert not expression.vector(_words(['the Refrain'], 81), _STAVES)
    assert not expression.vector(_words(['Refrain'], 61), _STAVES)


def test_refrain_in_a_gap_starts_after_the_previous_release():
    staff = dict(_STAVES[0], barlines=[197, 200, 250, 253])
    staves = [staff, dict(_STAVES[1], number=1)]
    word = dict(text='Refrain', x0=210, x1=240, top=140, bottom=150)
    words = [dict(word, text='Amen.', x0=143, x1=164), word, dict(word, text='Sing', x0=267, x1=287)]
    cue, = expression.vector(words, staves)
    assert expression.without_markings(words, [cue]) == words[::2]
    bars = [dict(key=0, clef='G', notes=[dict(_note(0, 4, 1, 'D', 4), x=x)]) for x in (153, 265)]
    result, = markings.attach(staves, {0: bars}, [cue])
    assert (result['bar'], result['onset'], result['placement']) == (0, 4, 'below')
    parsed = musicxml_to_parts(io.StringIO(musicxml([bars])))[0]
    mark, = parsed[0][0]['markings']
    assert (mark['text'], mark['onset']) == ('Refrain', 4)
    assert_abc_markings([bars], parse_abc(to_abc([bars]), strict_meter=False))
    assert not expression.vector(words, [dict(staff, barlines=[200, 250])])
    assert not expression.vector([dict(word, x0=223, x1=253)], staves)


def test_caption_below_the_last_bar_starts_with_the_sung_entry():
    staff = dict(_STAVES[0], barlines=[400, 477, 480])
    word = dict(text='Refrain', x0=405, x1=433, top=142, bottom=152)
    cue, = expression.vector([word], [staff])
    first = dict(notes=[dict(_note(0, 1, 1, 'G', 4), x=390)])
    notes = [dict(_note(i, 1, 1, 'F', 4), x=x) for i, x in enumerate((410, 422, 439, 453))]
    mark, = markings.attach([staff], {0: [first, dict(notes=notes)]}, [cue])
    assert (mark['bar'], mark['onset'], mark['placement']) == (1, 0, 'below')
    assert not expression.vector([word], [dict(staff, barlines=[477, 480])])


def test_keep_a_psalm_reference_separate_from_the_opening_drone_letter():
    staff = _STAVES[0]
    words = [dict(text=text, x0=x, x1=x + w, top=87, bottom=95)
             for text, x, w in [('F', 83, 6), ('Psalm', 96, 24), ('8:2', 123, 13)]]
    cue, = expression.vector(words, [staff])
    assert cue['mark'] == 'performance-note' and cue['staff'] == 0
    assert direction_text(cue) == 'Psalm 8:2'
    assert expression.without_markings(words, [cue]) == words[:1]
    assert not expression.vector(words[1:], [staff])
    assert not expression.vector(words[:2], [staff])
    assert not expression.vector([words[0], words[1], dict(words[2], text='2025')], [staff])
    notes = [dict(_note(i, 1, 1, 'F', 4), x=x) for i, x in enumerate((86, 116))]
    bar = dict(notes=notes, key=0, clef='G')
    mark, = markings.attach([staff], {0: [bar]}, [cue])
    assert (mark['onset'], mark['placement']) == (0, 'above')
    parsed = musicxml_to_parts(io.StringIO(musicxml([[bar]])))[0]
    assert parsed[0][0]['markings'][0]['text'] == 'Psalm 8:2'
    assert_abc_markings([[bar]], parse_abc(to_abc([[bar]]), strict_meter=False))


def test_a_verse_number_can_separate_the_pitch_from_the_psalm_reference():
    number = dict(text='4', x0=51, x1=56, top=79, bottom=90)
    letter = dict(text='A', x0=91, x1=98, top=87, bottom=94)
    title = dict(text='Psalm', x0=110, x1=134, top=86, bottom=92)
    verse = dict(text='1:2', x0=136, x1=149, top=86, bottom=92)
    cue, = expression.vector([number, letter, title, verse], _STAVES)
    assert cue['target_x'] == 94.5
    assert cue['text'] == 'Psalm 1:2'
    assert not expression.vector([dict(letter, top=70, bottom=79), title, verse], _STAVES)


@pytest.mark.parametrize('text,role', [('Choir:', 'choir'), ('CHORUS:', 'choir'), ('clergy:', 'clergy'),
                                        ('People:', 'people'), ('Choir and People:', 'choir'), ('3. Trio:', 'trio'),
                                        ('Choir: (Refrain)', 'choir'), ('Choir: 1st, 2nd & 4th time', 'repeat'),
                                        ('Choir: 1st, 2nd, & 4th time', 'repeat'),
                                        ('Clergy: 2nd, 4th, and 6th times', 'repeat')])
def test_singer_label_with_a_colon(text, role):
    row = [dict(w, x0=58 + i * 31, x1=86 + i * 31) for i, w in enumerate(_words([text], 80))]
    cue, = expression.vector(row, _STAVES)
    assert (cue['mark'], cue['text']) == (role, text)
    assert expression.normalize(text, direction=True) == role
    assert not expression.without_markings(row, [cue])
    notes = [dict(_note(i, 1, 1, 'E', 4), x=x) for i, x in enumerate((90, 122))]
    bar = dict(key=0, clef='G', notes=notes)
    record, = markings.attach(_STAVES, {0: [bar]}, [cue])
    assert (record['bar'], record['onset']) == (0, 0)
    parsed = musicxml_to_parts(io.StringIO(musicxml([[bar]])))[0]
    assert parsed[0][0]['markings'][0]['text'] == text
    assert_abc_markings([[bar]], parse_abc(to_abc([[bar]]), strict_meter=False))


def test_choir_label_above_a_repeat_and_spoken_lines():
    word = dict(text='Choir:', x0=231, x1=258, top=84, bottom=93)
    staff = dict(_STAVES[0], barlines=[227, 229])
    cue, = expression.vector([word], [staff])
    assert 229 <= cue['target_x'] < 252
    assert not expression.vector([word], _STAVES)
    word = dict(word, x0=51, x1=77)
    spoken = dict(word, text='Amen.', x0=106, x1=134)
    assert not expression.vector([word, spoken], _STAVES)
    assert not expression.vector([dict(word, text='choir:', top=135, bottom=145)], _STAVES)


def test_singer_label_in_the_left_margin_of_an_indented_system():
    staff = dict(_STAVES[0], x0=104)
    word = dict(text='CHORUS:', x0=55, x1=90, top=73, bottom=85)
    cue, = expression.vector([word], [staff])
    bar = dict(notes=[dict(_note(0, 2, 1, 'E', 4), x=170)])
    mark, = markings.attach([staff], {0: [bar]}, [cue])
    assert (mark['mark'], mark['text'], mark['onset']) == ('choir', 'CHORUS:', 0)


def test_numbered_repeats_share_a_release_and_keep_their_order():
    lines = ['2. Choir: Repeats No. 1.', '3. Clergy: Repeats No. 1.']
    words = _words([' '.join(lines)], 139)
    cues = expression.vector(words, _STAVES)
    assert [c['text'] for c in cues] == lines
    bar = dict(key=0, clef='G', notes=[dict(_note(0, 4, 1, 'E', 4), x=400)])
    marks = markings.attach(_STAVES, {0: [bar]}, cues)
    assert [(m['staff'], m['onset'], m['text']) for m in marks] == [(0, 4, t) for t in lines]
    restored = musicxml_to_parts(io.StringIO(musicxml([[bar]])))[0]
    assert [m['text'] for m in restored[0][0]['markings']] == lines
    assert_abc_markings([[bar]], parse_abc(to_abc([[bar]]), strict_meter=False))


def test_numbered_return_can_follow_a_short_staff():
    short = [dict(_STAVES[0], x1=145)]
    words = _words(['4. Choir: Repeats No . 2.'], 142)
    cue, = expression.vector(words, short)
    assert cue['target_x'] == 145
    assert cue['text'] == '4. Choir: Repeats No. 2.'
    for text in ('4. Choir: Repeats No.', '4. Choir: Repeats No. two.', '4. Choir: Repeats No. 5.'):
        assert not expression.vector(_words([text], 142), short)


def test_remove_only_the_printed_refrain_from_pdf_lyrics():
    import numpy as np
    from scorereader import cli

    lines = [[(10, y), (490, y)] for y in range(90, 131, 10)]
    staff = dict(left=10, right=490, space=10, lines=lines)
    place = dict(top=25, bottom=205, staves=[0], x=[[30, 510]], lines=[[70, 80, 90, 100, 110]])
    ready = dict(grey=np.zeros((280, 540), dtype=np.uint8), staves=[staff], places=[place])
    words = [dict(text=text, fontname='Times', x0=x, x1=x + 48, top=y, bottom=y + 12)
             for text, x, y in [('Refrain', 50, 150), ('sing', 134, 150), ('Final', 190, 150),
                                 ('Refrain', 250, 150), ('Refrain', 250, 180)]]
    marks = [dict(mark='refrain', box=[70, 130, 118, 142], text='Refrain'),
             dict(mark='repeat', box=[210, 130, 318, 142], text='Final Refrain')]
    _, notes = cli.map_pdf_words_to_clean(words, (540, 280), ready, markings=marks)
    assert [s['text'] for s in notes] == ['sing', 'Refrain']
