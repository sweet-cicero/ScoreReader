"""Check the standalone reader and both export formats against independent generated scores."""
from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path
import subprocess

import cv2

from bench.check_accidental_exports import _abc_signs, _xml_signs
from bench.engraved_markings import SHORT_RESPONSES, _GROUPS, _WORDS, _response, _score, render
from bench.test_abc_roundtrip import (
    assert_abc_markings, assert_marking_roundtrip, assert_roundtrip, musicxml_to_parts, parse_abc,
)


def exercises():
    from tools.verovio_synth import SMUFL_FONTS

    for font in SMUFL_FONTS:
        for kind, marks in _GROUPS.items():
            yield f'{font}-{kind}', font, kind, marks, _score(kind, marks), 7
        for beat, words in ((0, _WORDS), (3, ('crescendo', 'diminuendo'))):
            for word in words:
                slug = word.replace(' ', '-').replace('.', '')
                yield f'{font}-words-{slug}-{beat}', font, 'words', {beat: word}, _score('words', {beat: word}), 7
        for beats, level, onset in SHORT_RESPONSES:
            title = f'{font}-response-{beats}-{level}-{onset}'
            yield title, font, 'response', {onset: level}, _response(beats, level, onset), beats


def check_events(record: dict, kind: str, marks: dict[int, str], beats: int = 7) -> int:
    """Require the exact staff, bar, voice, beat and placement. A hairpin must also have the correct end."""
    aliases = {'D.C.': 'da-capo', 'D.S.': 'dal-segno', 'crescendo': 'cresc.', 'diminuendo': 'dim.'}
    side = 'below' if kind in ('levels', 'wedges', 'response') else 'above'
    expected = Counter()
    for beat, name in marks.items():
        if name == 'stop':
            continue
        if kind == 'words':
            name = aliases.get(name, name.lower().replace(' ', '-'))
        end = None
        if kind == 'wedges':
            end = min(t for t, value in marks.items() if value == 'stop' and t > beat)
        expected[name, 0, 0, 1, beat, 0 if end is not None else None, end, None if kind == 'accidentals' else side] += 1

    actual = Counter()
    notes = Counter()
    for note in record['notes']:
        notes[note['staff'], note['voice'], note['bar'], note['onset'], note['length']] += 1
        if note.get('accidental'):
            actual[note['accidental'], note['staff'], note['bar'], note['voice'], note['onset'], None, None, None] += 1
    width = 2 if kind == 'response' else 1
    assert notes == Counter((i, 1, 0, beat, 1) for i in range(width) for beat in range(beats))
    for item in record['markings'] + record['dynamics']:
        actual[item['mark'], item['staff'], item['bar'], item['voice'], item['onset'],
               item.get('end_bar'), item.get('end_onset'), item['placement']] += 1
    assert expected == actual, (expected - actual, actual - expected)
    return sum(expected.values())


def check_files(folder: Path, name: str, kind: str, marks: dict, score: str, beats: int) -> int:
    record = json.loads((folder / f'{name}-p1.notes.json').read_bytes())
    count = check_events(record, kind, marks, beats)
    source = musicxml_to_parts(io.StringIO(score))[0]
    signs = _xml_signs(score)
    for stem in (name, name + '-p1'):
        xml = (folder / f'{stem}.musicxml').read_text(encoding='utf-8')
        abc = (folder / f'{stem}.abc').read_text(encoding='utf-8')
        assert_marking_roundtrip(source, musicxml_to_parts(io.StringIO(xml))[0])
        assert _xml_signs(xml) == signs
        parsed = parse_abc(abc, strict_meter=True, strict_note_durs=True)
        assert_roundtrip(source, parsed)
        assert_abc_markings(source, parsed)
        assert _abc_signs(parsed) == {(p, b, None, t): v for (p, b, _, t), v in signs.items()}
    return count


def verify(program: Path, root: Path, env: dict) -> None:
    inputs = root / 'Test scores'
    outputs = root / 'Test exports'
    inputs.mkdir()
    cases = list(exercises())
    for name, font, kind, _, score, _ in cases:
        image = render(score, font, short=kind == 'response')
        if not cv2.imwrite(str(inputs / f'{name}.png'), image):
            raise OSError(f'Cannot write {name}.')
    command = [str(program), 'batch', str(inputs), '--out', str(outputs), '--abc', '--jobs', '1']
    subprocess.run(command, env=env, cwd=root, check=True, stdout=subprocess.DEVNULL)
    results = json.loads((outputs / 'batch_summary.json').read_bytes())
    assert results['ok'] == results['pages'] == len(cases)
    total = 0
    for name, _, kind, marks, score, beats in cases:
        try:
            total += check_files(outputs / name, name, kind, marks, score, beats)
        except AssertionError as exc:
            raise AssertionError(f'Failed the marking check for {name}. {exc}') from exc
    print(f'The reader and both exports matched {total} markings on {len(cases)} generated pages.')
