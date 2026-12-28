"""Check the offline desktop conversion without opening a window."""
from pathlib import Path

import cv2

from bench.drawn_check import draw
from scorereader import desktop


def test_desktop_keeps_earlier_exports(tmp_path: Path):
    source = tmp_path / '-two parts.png'
    assert cv2.imwrite(str(source), draw())
    old = tmp_path / source.stem
    old.mkdir()
    prior = old / 'first.musicxml'
    prior.write_text('Keep this file.')
    job = desktop.convert([source, source], tmp_path, notation='western', threads=1,
                          ocr=False, split=True)
    try:
        assert job.process.wait(timeout=180) == 0, job.last_message()
        assert job.folder != old and job.folder.parent == tmp_path
        for suffix in ('.musicxml', '.abc', '.review.html', '.hymn.json', '-p2.notes.json'):
            assert (job.folder / (source.stem + suffix)).stat().st_size > 0
        assert prior.read_text() == 'Keep this file.'
    finally:
        if job.process.poll() is None:
            job.cancel()
            job.process.wait(timeout=15)
        job.close()
