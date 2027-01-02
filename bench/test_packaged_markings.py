"""Verify the event checks for the optional standalone test."""
from copy import deepcopy
import io
import json
from xml.etree import ElementTree

import pytest

from bench import packaged_markings
from bench.engraved_markings import _score
from bench.packaged_markings import check_events, check_files
from bench.test_abc_roundtrip import musicxml_to_parts
from scorereader.abc_export import to_abc


def _page():
    return dict(
        dynamics=[dict(mark='crescendo', staff=0, bar=0, onset=0, end_bar=0, end_onset=2, voice=1, placement='below')],
        markings=[],
        notes=[dict(onset=i, length=1, staff=0, voice=1, bar=0) for i in range(7)],
    )


@pytest.mark.parametrize('field,wrong', [('voice', 2), ('bar', 1), ('end_bar', 1), ('end_onset', 3),
                                         ('staff', 1), ('onset', 1), ('placement', 'above')])
def test_require_the_exact_hairpin(field, wrong):
    record = _page()
    request = {0: 'crescendo', 2: 'stop'}
    assert check_events(record, 'wedges', request) == 1
    record['dynamics'][0][field] = wrong
    with pytest.raises(AssertionError):
        check_events(record, 'wedges', request)


def test_do_not_count_a_duplicate_or_misplaced_accidental():
    record = _page()
    record['dynamics'].clear()
    record['notes'][1]['accidental'] = 'flat'
    assert check_events(record, 'accidentals', {1: 'flat'}) == 1
    for change in ({3: 'flat'}, {}, {1: 'sharp'}):
        with pytest.raises(AssertionError):
            check_events(record, 'accidentals', change)
    other = deepcopy(record)
    other['notes'][1]['length'] = .5
    with pytest.raises(AssertionError):
        check_events(other, 'accidentals', {1: 'flat'})
    record['notes'][3]['accidental'] = 'flat'
    with pytest.raises(AssertionError):
        check_events(record, 'accidentals', {1: 'flat'})


@pytest.mark.parametrize('file', ['notes', 'page', 'score'])
def test_reject_a_dynamic_on_a_different_pitch(tmp_path, file):
    marks = {0: 'p'}
    score = _score('levels', marks)
    parts = musicxml_to_parts(io.StringIO(score))[0]
    abc = to_abc(parts)
    record = _page()
    record['dynamics'] = [dict(mark='p', staff=0, bar=0, onset=0, voice=1, placement='below')]
    for note in record['notes']:
        note.update(step='C', alter=0, octave=5)
    data = tmp_path / 'Level-p1.notes.json'
    data.write_text(json.dumps(record), encoding='utf-8')
    for stem in ('Level', 'Level-p1'):
        (tmp_path / f'{stem}.musicxml').write_text(score, encoding='utf-8')
        (tmp_path / f'{stem}.abc').write_text(abc, encoding='utf-8')
    assert check_files(tmp_path, 'Level', 'levels', marks, score, 7) == 1
    if file == 'notes':
        record['notes'][0]['step'] = 'D'
        data.write_text(json.dumps(record), encoding='utf-8')
    else:
        stem = 'Level-p1' if file == 'page' else 'Level'
        changed = score.replace('<step>C</step>', '<step>D</step>', 1)
        (tmp_path / f'{stem}.musicxml').write_text(changed, encoding='utf-8')
    with pytest.raises(AssertionError):
        check_files(tmp_path, 'Level', 'levels', marks, score, 7)


def test_markings_cover_both_stem_directions_from_low_c_to_high_a():
    cases = list(packaged_markings.positioned_exercises('Leipzig'))
    assert len({row[0] for row in cases}) == len(cases) == 252
    positions = {}
    for _, _, kind, marks, score, beats in cases:
        notes = ElementTree.fromstring(score).findall('.//note')
        assert len(notes) == beats == 7
        note, = {(n.findtext('pitch/step') + n.findtext('pitch/octave'), n.findtext('stem')) for n in notes}
        trial = (kind, tuple(sorted(marks.items())))
        positions.setdefault(note, set()).add(trial)
        if kind == 'words' and 'ritardando' in marks.values():
            assert marks == {3: 'ritardando'}
    assert set(positions) == {
        ('C4', 'up'), ('D4', 'up'), ('E4', 'up'), ('F4', 'up'), ('G4', 'up'), ('A4', 'up'),
        ('B4', 'down'), ('D5', 'down'), ('E5', 'down'), ('F5', 'down'), ('G5', 'down'), ('A5', 'down'),
    }
    assert len(positions['G4', 'up']) == 21
    assert all(trials == positions['G4', 'up'] for trials in positions.values())
    assert sum(mark != 'stop' for _, _, _, marks, _, _ in cases for mark in marks.values()) == 432
