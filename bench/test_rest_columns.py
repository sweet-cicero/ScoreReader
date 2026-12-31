"""Check a late entry over a silent voice in a scanned measure."""
from fractions import Fraction
import io

import numpy as np
import pytest

from bench.test_abc_roundtrip import assert_roundtrip, musicxml_to_parts, parse_abc
from scorereader import classify, dynamics, music, reader, rests
from scorereader.abc_export import to_abc


def _bar(monkeypatch, *, beats=4, printed=False, probability=0.98, lower=1.4, ink=True, voice=1,
         inherited=False, changes=None, extra=False, dotted=False):
    staff = dict(space=20, x0=10, x1=490, rows=[120, 140, 160, 180, 200], number=0, system=0)
    note = dict(x=400, length=Fraction(1), voice=voice, head={}, stem_x=None, place=6)
    bare = np.zeros((280, 500), np.uint8)
    if ink:
        bare[80:120, 293:307] = 1
    if extra:
        bare[80:120, 193:207] = 1
    layers = dict(staves=[staff], bare=bare, grey=255 - bare * 255)
    signs = [
        dict(kind='block', staff=0, x=110, x0=98, x1=122, length=Fraction(2), middle=-3, sits=True),
        dict(kind='block', staff=0, x=245, x0=233, x1=257, length=Fraction(4), middle=lower, hangs=True),
    ]
    if dotted:
        signs[0]['dot'] = True
    if printed:
        signs.append(dict(kind='quarter', staff=0, x=300, x0=293, x1=307, length=Fraction(1), middle=-3))

    def classify_rest(image, points, weights):
        assert image is layers and points == [(0, 300, 100)]
        assert probability is not None and not printed
        row = np.zeros((1, 20))
        row[0, 6], row[0, 0] = probability, 1 - probability
        return row

    monkeypatch.setattr(rests, '_symnet_weights', lambda: None if probability is None else {})
    monkeypatch.setattr(classify, 'classify_points', classify_rest)
    plan, _ = reader._insert_shared_rests(staff, [[[note]]], [], list(signs), 20, beats,
                                          layers=layers, detected=signs, inherited_meter=inherited,
                                          meter_changes=changes)
    built, = music.build_staff(staff, [], [], 'G', 0, 20, plan)
    return staff, built, signs


@pytest.mark.parametrize('meter', [4, None])
@pytest.mark.parametrize('printed', [False, True])
def test_delayed_entry_over_a_whole_rest(monkeypatch, meter, printed):
    staff, notes, signs = _bar(monkeypatch, beats=meter, printed=printed)
    assert len(signs) == 3
    assert [r['x'] for r in signs] == [110, 245, 300]
    assert [(n['voice'], n['onset'], n['length']) for n in notes if n.get('rest')] == [(1, 0, 2), (2, 0, 4), (1, 2, 1)]
    note, = [n for n in notes if not n.get('rest')]
    assert note['onset'] == 3 and note['length'] == 1
    parts = [[dict(notes=notes, clef='G', key=0, time=(4, 4, None))]]
    mark = dict(x=400, y=52, mark='mf', size=20)
    event, = dynamics.attach([staff], {0: parts[0]}, [mark])
    assert (event['voice'], event['onset']) == (1, 3)
    xml = musicxml_to_parts(io.StringIO(music.musicxml(parts)))[0]
    abc = parse_abc(to_abc(parts))
    assert_roundtrip(xml, abc)
    for bar in (xml[0][0], abc['voices']['P1V1']['bars'][0]):
        level, = bar['dynamics']
        assert (level['mark'], level['onset']) == ('mf', 3)
    assert not abc['voices']['P1V2']['bars'][0].get('dynamics')
    assert [n['onset'] for n in xml[0][0]['notes'] if not n.get('rest')] == [3]


@pytest.mark.parametrize('options', [
    dict(beats=6), dict(beats=3), dict(beats=3, inherited=True, changes=[(16, (3, 4, None))]),
    dict(lower=-1), dict(ink=False), dict(voice=2),
    dict(probability=None), dict(probability=0.2), dict(probability=0.75),
    dict(probability=0.92), dict(extra=True), dict(dotted=True),
])
def test_do_not_add_an_uncertain_rest(monkeypatch, options):
    _, _, signs = _bar(monkeypatch, **options)
    assert len(signs) == 2


def test_printed_rests_cover_four_beats_after_an_inherited_three_beat_meter(monkeypatch):
    _, notes, signs = _bar(monkeypatch, beats=3, inherited=True)
    assert len(signs) == 3
    assert [n['onset'] for n in notes if not n.get('rest')] == [3]
    assert max(n['onset'] + n['length'] for n in notes) == 4
