"""Verify the installed reader with generated pages and no external program search path."""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
from xml.etree import ElementTree

import cv2
from PIL import Image

from bench.drawn_check import draw
from bench.test_suite import _assert_offline_review


def exercise(folder: Path) -> tuple[Path, Path]:
    image = draw()
    png = folder / 'Étude 1.png'
    pdf = folder / 'Two pages.pdf'
    assert cv2.imwrite(str(png), image)
    page = Image.fromarray(image)
    page.save(pdf, resolution=300, quality=100, save_all=True, append_images=[page])
    return png, pdf


def check(program: Path, *, markings: bool = False) -> None:
    program = program.resolve(strict=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('SCOREREAD_', 'SCOREREADER_', 'PYTHON', 'TESSDATA'))}
    env.update(PATH='', OMP_THREAD_LIMIT='1', OPENBLAS_NUM_THREADS='1', SCOREREADER_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='score test ') as folder:
        root = Path(folder)
        png, pdf = exercise(root)
        out = root / 'Converted files'
        for path, count in ((png, 1), (pdf, 2)):
            command = [str(program), 'hymn', str(path), '--out', str(out), '--abc', '--review', '--tesseract']
            completed = subprocess.run(command, env=env, cwd=root, check=True, text=True, stdout=subprocess.PIPE,
                                       timeout=300)
            summary = json.loads(completed.stdout)
            assert len(summary['pages']) == count
            assert summary['notes'] == 16 * count
            stem = out / path.stem
            xml = ElementTree.parse(str(stem) + '.musicxml')
            assert len(xml.findall('.//note/pitch')) == 16 * count
            assert 'X:' in Path(str(stem) + '.abc').read_text(encoding='utf-8')
            _, images, files = _assert_offline_review(Path(str(stem) + '.review.html'))
            assert len(images) == count and all(images)
            for kind in ('abc', 'musicxml'):
                text = files[kind]
                assert base64.urlsafe_b64decode(text + '=' * (-len(text) % 4)) == Path(f'{stem}.{kind}').read_bytes()
            print(f'Passed {path.suffix} with {summary["notes"]} notes.')

        if markings:
            from bench.packaged_markings import verify
            verify(program, root, env)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path)
    parser.add_argument('--markings', action='store_true', help='Check generated score markings with Verovio.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Enable Python assertions for verification.')
    check(args.program, markings=args.markings)
