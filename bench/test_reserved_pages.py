"""Keep reserved pages out of development audits and reference extraction."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from bench import audit_markings, dynamics_reference, markings_reference, reserved_pages


def manifest(folder: Path, pdf: Path, pages):
    split = 'clean_holdout'
    path = folder / (split + '.json')
    path.write_text(json.dumps(dict(split=split, cases=[dict(pdf=str(pdf), pages=pages)])))
    return path


def test_select_mixed_documents(tmp_path, monkeypatch, capsys):
    pdf = tmp_path / 'collection.pdf'
    pdf.touch()
    other = tmp_path / 'different.pdf'
    other.touch()
    alias = tmp_path / 'alias'
    alias.symlink_to(pdf)
    monkeypatch.setattr(reserved_pages, 'DIRECTORY', tmp_path)
    manifest(tmp_path, pdf, [1, 3])
    monkeypatch.setattr(audit_markings.cli, 'page_numbers', lambda *_: [1, 2, 3, 4])
    jobs = audit_markings._jobs([tmp_path], 'auto')
    assert sorted(jobs) == [(pdf, [2, 4], 'auto'), (other, [], 'auto')]
    assert '2 reserved' in capsys.readouterr().err
    assert audit_markings._jobs([alias], 'scan') == [(alias, [2, 4], 'scan')]
    labels = tmp_path / 'labels.jsonl'
    rows = [dict(pdf=str(pdf), page=p) for p in (1, 3)]
    labels.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    # An empty selection normally means the entire PDF.
    assert not audit_markings._jobs([labels], 'scan')
    assert not list(reserved_pages.eligible(rows))
    manifest(tmp_path, pdf, [1, 2, 3, 4])
    assert audit_markings._jobs([pdf], 'auto') == []


def test_reject_a_bad_manifest_before_reading_a_score(tmp_path, monkeypatch):
    monkeypatch.setattr(reserved_pages, 'DIRECTORY', tmp_path)
    pdf = tmp_path / 'collection.pdf'
    pdf.touch()
    assert audit_markings._jobs([pdf], 'auto') == [(pdf, [], 'auto')]
    entry = manifest(tmp_path, pdf, [0])
    with pytest.raises(ValueError):
        audit_markings._jobs([pdf], 'auto')
    entry.write_text(json.dumps(dict(split='clean_dev', cases=[])))
    with pytest.raises(ValueError):
        audit_markings._jobs([pdf], 'auto')


@pytest.mark.parametrize('reader', [dynamics_reference._pages, markings_reference._document])
def test_reference_excludes_reserved_pages_before_rendering(tmp_path, reader, monkeypatch):
    monkeypatch.setattr(reserved_pages, 'DIRECTORY', tmp_path)
    pdf = tmp_path / 'score.pdf'
    manifest(tmp_path, pdf, [1, 3])
    with patch.dict(sys.modules) as modules:
        from unittest.mock import MagicMock
        modules['pymupdf'] = mock = MagicMock()
        doc = mock.open.return_value.__enter__.return_value
        doc.__len__.return_value = 3
        result = reader(str(pdf))
        assert [r['page'] for r in result] == [2]
        doc.__getitem__.assert_called_once_with(1)
