"""Check the lifetime of scanned pages during a complete hymn conversion."""
from __future__ import annotations

import json
import weakref
from pathlib import Path

import cv2
import pytest

from bench.drawn_check import draw
from scorereader import cli


@pytest.mark.parametrize('threads', [1, 4])
def test_scan_storage_is_bounded(tmp_path: Path, monkeypatch, threads: int) -> None:
    """Measure live page images without depending on the operating system memory allocator."""
    monkeypatch.setenv('SCOREREADER_THREADS', str(threads))
    monkeypatch.setenv('SCOREREADER_HEADNET', 'off')
    scan = tmp_path / 'exercise.png'
    assert cv2.imwrite(str(scan), draw())
    out = tmp_path / 'out'
    pages = 5
    images = []
    masks = []
    preparation = cli.prepare
    write = cli.write_page
    peaks = [0, 0]

    def track(array, refs, index):
        refs.append(weakref.ref(array))
        peaks[index] = max(peaks[index], sum(ref() is not None for ref in refs))

    def prepare(*args, **kwargs):
        ready = preparation(*args, **kwargs)
        track(ready['grey'], images, 0)
        return ready

    def export(folder, name, result, **kwargs):
        track(result['layers']['ink'], masks, 1)
        return write(folder, name, result, **kwargs)

    monkeypatch.setattr(cli, 'prepare', prepare)
    monkeypatch.setattr(cli, 'write_page', export)
    code, summary = cli.read_hymn([scan] * pages, out, drawing='off', write_abc=True,
                                  write_review=True, split_voices=True)
    assert code == 0
    assert summary['notes'] == 16 * pages
    assert [p['name'] for p in summary['pages']] == [f'exercise-p{i + 1}' for i in range(pages)]
    for suffix in ('abc', 'musicxml', 'review.html'):
        assert (out / f'exercise.{suffix}').stat().st_size > 0
    for page in summary['pages']:
        record = json.loads((out / (page['name'] + '.notes.json')).read_bytes())
        assert len(record['notes']) == 16
    assert len(images) >= pages and len(masks) == pages
    assert max(peaks) <= 3, peaks
