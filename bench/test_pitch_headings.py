"""Check pitch instructions in PDF headings."""
from types import SimpleNamespace

import pytest

from scorereader import expression
from scorereader.music import direction_text

_STAVES = [dict(lines=[y + 5 * i for i in range(5)], x0=45, x1=500) for y in (100, 220)]


def _word(text, x=100, y=165):
    return dict(text=text, x0=x, x1=x + 20, top=y, bottom=y + 10)


def _annotation(text, flags=4, subtype='FreeText', **attributes):
    data = dict(F=flags, Subtype=SimpleNamespace(name=subtype), **attributes)
    return dict(contents=text, x0=100, x1=300, top=22, bottom=34, data=data)


@pytest.mark.parametrize('text', [
    '(Sung with A-flat)', '(Typically sung with B-natural)', '(May be sung with F-sharp)',
    'Soft chromatic: sung with A-flat', '(Sung in soft chromatic with A-flat)',
    '(Soft chromatic, with "A" flat.)', '(Tone 2, Second Mode - Sung with A-flat)',
])
def test_pitch_instruction_at_the_next_staff(text):
    words = [_word(w, 100 + i * 22) for i, w in enumerate(text.split())]
    item, = expression.vector([_word('Composer', 400), *words], _STAVES)
    assert (item['mark'], item['staff'], item['target_x']) == ('pitch-cue', 1, 45)
    assert direction_text(item) == text
    assert expression.vector([dict(w, top=251, bottom=261) for w in words], _STAVES) == []


def test_only_printed_pitch_instructions():
    text = '(Soft chromatic is sung with A-flat)'
    items = [_annotation(text, flags=f) for f in (0, 1, 2, 5, 6, 32, 36)]
    items += [_annotation(text, subtype='Text'), _annotation(text, CA=0), _annotation(b'X'),
              _annotation('A-flat'), _annotation('This is sung with A-flat.'),
              _annotation('(Sung with A-flat) by the choir'), _annotation(text)]
    words = expression.printed_instructions(SimpleNamespace(annots=items))
    assert len(words) == 1
    item, = expression.vector(words, _STAVES)
    assert item['staff'] == 0 and item['text'] == text
    assert item['box'] == [100, 22, 300, 34]
    assert expression.printed_instructions(SimpleNamespace()) == []


def test_quote_remark_precedes_all_labels_in_the_same_measure():
    from fractions import Fraction

    from bench.audit_markings import check_exports, check_split
    from bench.test_abc_roundtrip import parse_abc
    from scorereader.abc_export import to_abc

    note = dict(step='C', octave=4, alter=0, midi=60, voice=1, onset=Fraction(0), length=Fraction(4))
    cue = dict(mark='pitch-cue', text='(Soft chromatic, with "A" flat.)', voice=1, onset=Fraction(0))
    tempo = dict(mark='allegro', text='Allegro', voice=1, onset=Fraction(0))
    parts = [[dict(clef='G', key=0, notes=[note], markings=[tempo, cue])]]
    abc = to_abc(parts)
    assert abc.index('[r:"quotes@2 22 24"]') < abc.index('"^Allegro"')
    assert check_exports(parts, {}) == {}
    assert check_split(parts, {}) == {}
    for replacement in ('quotes@1', 'quotes@3'):
        with pytest.raises(AssertionError, match='quote'):
            parse_abc(abc.replace('quotes@2', replacement))


def test_scanned_pitch_instruction_follows_the_staff():
    from scorereader import cli

    # The second staff moves up and to the right when the reader removes the page margins.
    staff = dict(left=90, right=900, lines=[[(0, y), (1000, y + 10)] for y in (400, 410, 420, 430, 440)])
    place = dict(staves=[1], lines=[[200, 210, 220, 230, 240]], x=[[150, 960]])
    ready = dict(grey=SimpleNamespace(shape=(1200, 1000)), staves=[{}, staff], places=[place])
    cue = _annotation('(Sung with A-flat)')
    cue.update(top=160, bottom=170)
    page = SimpleNamespace(width=500, height=600, annots=[cue])
    cli._map_pdf_instructions(page, ready)
    item, = place['system_directions']
    assert item['text'] == cue['contents'] and item['target_x'] == 150
    assert item['x'] == 460 and item['y'] == 126
    assert item['box'] == [260, 116, 660, 136]


def test_image_only_mode_ignores_pdf_annotations(tmp_path, monkeypatch):
    from scorereader import cli

    source = tmp_path / 'image.pdf'
    source.touch()
    monkeypatch.setattr(cli, 'load', lambda *a, **kw: ('image', 'name'))
    monkeypatch.setattr(cli, 'flat_paper', lambda image: image)
    monkeypatch.setattr(cli, 'find_staves', lambda image: [{}] * 3)
    monkeypatch.setattr(cli, 'find_systems', lambda *a: [[0, 1, 2]])
    monkeypatch.setattr(cli, 'lost_staves', lambda grey, staves, systems: (staves, systems))
    monkeypatch.setattr(cli, 'clean_page', lambda *a: ('clean', [{}]))
    calls = []
    monkeypatch.setattr(cli, '_pdf_instructions', lambda *a: calls.append(a[1]))
    cli.prepare(source, 1, drawing='off')
    assert not calls
    cli.prepare(source, 1)
    assert calls == [1]


def test_repeat_on_a_separate_line_after_a_verse():
    text = 'And Repeat:  "Refrain..."'
    annotation = _annotation('Verse 1.\r' + text)
    annotation.update(top=160, bottom=182)
    words = expression.printed_instructions(SimpleNamespace(annots=[annotation]))
    item, = expression.vector(words, _STAVES)
    assert (item['text'], item['target_x'], item['staff']) == (text, 500, 0)
    assert item['box'] == [100, 171, 300, 182]
    assert expression.vector([_word(text, y=10)], _STAVES) == []
    assert not expression.printed_instructions(SimpleNamespace(annots=[dict(annotation, contents='And Repeat:')]))


def test_ode_entry_after_the_title():
    for label in ('[Sung after the 3rd Ode]', 'Sung after the Third Ode'):
        words = [_word(w, 100 + 21 * i, 65) for i, w in enumerate(label.split())]
        if label.startswith('['):
            words.insert(0, _word('8', 76, 65))
        item, = expression.vector(words, _STAVES)
        assert (item['mark'], item['staff'], item['target_x']) == ('proceed', 0, 45)
        assert direction_text(item) == label
        assert expression.vector(words[:-1], _STAVES) == []


def test_sung_entry_with_a_liturgical_cue():
    label = '(Sung after Glory, now and ever)'
    words = [_word(w, 100 + 22 * i, 75) for i, w in enumerate(label.split())]
    words.append(_word('Chant', 425, 75))
    item, = expression.vector(words, _STAVES)
    assert (item['mark'], item['staff'], item['target_x']) == ('proceed', 0, 45)
    assert direction_text(item) == label
    assert expression.vector(words[:-2], _STAVES) == []
    split = [dict(words[0], text='(', x1=104, top=72, bottom=86), dict(words[0], text='Sung', x0=104)]
    assert expression.vector(split + words[1:], _STAVES) == [dict(item, box=[100, 72, 230, 86], y=79)]
    assert expression.normalize('Sung after the concert') is None
