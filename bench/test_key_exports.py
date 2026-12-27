"""Check printed key signatures before export and in every exported voice."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from bench.audit_markings import _audit, _reference_jobs
from bench.check_key_exports import compare
from bench.test_abc_roundtrip import build_synthetic_fixtures, parse_abc
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _sample():
    _, parts, *_ = build_synthetic_fixtures()[0]
    parts[0][0]['system'] = 0
    staff = dict(index=0, x0=5, x1=400, lines=[100, 105, 110, 115, 120], gap=5, system=0, number=0)
    page = dict(parts=parts, keys=[1], notes=[], part_notes=[], musicxml=musicxml(parts), vec_staves=[staff])
    label = dict(x=18, center=110, height=20, clef='G4', fifths=1, signs=[['sharp', 33, 100]])
    return page, parse_abc(to_abc(parts)), label


def test_match_a_key_in_both_voices():
    page, parsed, label = _sample()
    counts, errors = compare([label], page, parsed)
    assert not errors
    assert counts['labels'] == counts['signs'] == counts['read'] == counts['xml'] == counts['abc'] == counts['both'] == 1


@pytest.mark.parametrize('target', ['read', 'xml', 'abc', 'missing voice', 'unknown staff', 'duplicate'])
def test_require_one_route_and_all_voices(target):
    page, parsed, label = _sample()
    labels = [label]
    if target == 'read':
        page['keys'][0] = 0
    elif target == 'xml':
        page['musicxml'] = page['musicxml'].replace('<fifths>1</fifths>', '<fifths>0</fifths>')
    elif target == 'abc':
        parsed['voices']['P1V2']['bars'][0]['key'] = 0
    elif target == 'missing voice':
        del parsed['voices']['P1V1']
    elif target == 'unknown staff':
        label['center'] += 40
    else:
        labels.append(label.copy())
    counts, errors = compare(labels, page, parsed)
    assert errors and counts['both'] < counts['labels']
    if target in ('read', 'xml', 'abc'):
        assert counts[target] == 0
        assert all(counts[k] == 1 for k in ('read', 'xml', 'abc') if k != target)


def test_do_not_lose_a_key_on_a_page_without_a_staff(tmp_path):
    path = Path('score.pdf')
    ref = tmp_path / 'keys.jsonl'
    label = _sample()[2]
    ref.write_text(json.dumps(dict(pdf=str(path), page=1, labels=[label])))
    job, = _reference_jobs([(path, [1], 'vector', {}, {})], ref, 'key')
    with patch('bench.audit_markings.cli._pdf_page_sizes', return_value={}), patch(
            'bench.audit_markings.cli.drawn', return_value=None):
        result = _audit(job)
    row = result['pages'][0]
    assert row['key_check']['skipped'] == 1
    assert 'key_reference' in row['errors']


def test_a_missing_arrow_fails_even_if_the_number_of_fifths_matches():
    page, parsed, label = _sample()
    label.update(key_accidentals={'F': 'sharp-down'}, signs=[['sharp-down', 33, 100]])
    counts, errors = compare([label], page, parsed)
    assert errors
    assert counts['read'] == counts['xml'] == counts['abc'] == counts['both'] == 0
