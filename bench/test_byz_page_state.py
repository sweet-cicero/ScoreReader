"""Check the mode after a scanned chant page and after a new section heading."""
from collections import Counter
import json
from pathlib import Path

import pytest

from scorereader import cli
from scorereader.music import musicxml


# Use s for a scan, d for a digital page, h for a heading and f for a fallback scan.
@pytest.mark.parametrize('threads', [1, 3])
@pytest.mark.parametrize('order, expected', [
    ('sddd', [-1, -1, -1, -1]),
    ('dsdd', [0, -1, -1, -1]),
    ('dsdhdd', [0, -1, -1, 0, 0, 0]),
    ('dsdshd', [0, -1, -1, -1, 0, 0]),
    ('sfdsd', [-1, -1, -1, -1, -1]),
    ('dddd', [0, 0, 0, 0]),
])
def test_mode_across_page_types(tmp_path: Path, monkeypatch, threads, order, expected):
    """A scan gives the next page its key. A new heading sets its own key."""
    monkeypatch.setenv('SCOREREADER_THREADS', str(threads))
    sources = [tmp_path / f'{i}{kind}.pdf' for i, kind in enumerate(order)]
    for path in sources:
        path.touch()
    calls = Counter()

    def score(alter, name):
        note = dict(voice=1, step='B', octave=4, alter=alter, midi=71 + alter, onset=0, length=1, x=10)
        parts = [[dict(key=alter, clef='G', notes=[note])]]
        return dict(parts=parts, notes=[dict(note, staff=0, bar=0)], names={}, key=alter,
                    systems=1, staves=1, clefs=['G'], byzantine=True, byzantine_state=dict(key=alter),
                    musicxml=musicxml(parts, name))

    def digital(source, page, name, state_before=None):
        calls[source] += 1
        if source.stem.endswith('s') or (source.stem.endswith('f') and state_before):
            return None
        key = 0 if source.stem.endswith('h') else (state_before or {}).get('key', 0)
        return score(key, name)

    def scan(source, page, name, **kwargs):
        assert source.stem.endswith(('s', 'f'))
        return score(-1, name)

    meta = dict(byz_family='EZ', skip_vec_west=True, pure_bz=False, digital_prose=False)
    monkeypatch.setattr(cli, 'page_numbers', lambda *args: [1])
    monkeypatch.setattr(cli, '_pdf_page_sizes', lambda *args: {})
    monkeypatch.setattr(cli, '_prescan_pdf_pages', lambda *args: {1: meta})
    monkeypatch.setattr(cli, '_is_non_byzantine_pdf_page', lambda *args: False)
    monkeypatch.setattr(cli, 'drawn', lambda *args: None)
    monkeypatch.setattr(cli, 'drawn_byzantine', digital)
    monkeypatch.setattr(cli, 'scanned_byzantine', scan)
    monkeypatch.setattr(cli, 'prepare', lambda *args, **kwargs: dict(grey=None, staves=[]))
    for notation in ('auto', 'byzantine'):
        folder = tmp_path / notation
        calls.clear()
        code, summary = cli.read_hymn(sources, folder, name='Test', notation=notation, write_abc=True)
        assert code == 0 and summary['notes'] == len(expected)
        records = [json.loads((folder / f'Test-p{n}.notes.json').read_text()) for n in range(1, len(expected) + 1)]
        assert [r['key'] for r in records] == expected
        assert [r['notes'][0]['alter'] for r in records] == expected
        if notation == 'auto' and 's' not in order:
            assert calls == Counter(sources)
        if notation == 'auto' and 'h' in order:
            assert calls[sources[-1]] == 1
    for suffix in ('abc', 'musicxml'):
        for name in ('Test', *(f'Test-p{i + 1}' for i in range(len(expected)))):
            path = f'{name}.{suffix}'
            assert (tmp_path / 'auto' / path).read_bytes() == (tmp_path / 'byzantine' / path).read_bytes()
