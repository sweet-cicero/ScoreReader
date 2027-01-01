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


def test_spoken_call_to_the_right_of_a_short_staff():
    staff = dict(_STAVES[0], x1=150)
    cue, = expression.vector(_words(['Priest:', 'With strength!'], 100), [staff])
    assert cue['target_x'] == 150
    bar = dict(key=0, clef='G', notes=[dict(_note(0, 3, 1, 'B', 4), x=140)])
    record, = markings.attach([staff], {0: [bar]}, [cue])
    assert record['onset'] == 3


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
                                        ('Choir: (Refrain)', 'choir'), ('Choir: 1st, 2nd & 4th time', 'repeat')])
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
