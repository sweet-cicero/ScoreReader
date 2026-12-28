"""Local desktop conversion. Run each hymn in a separate, cancellable process."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from typing import BinaryIO


@dataclass
class Conversion:
    process: subprocess.Popen
    folder: Path
    name: str
    log: BinaryIO

    def cancel(self, force: bool = False) -> None:
        """Stop the reader and its local OCR and PDF tools."""
        if self.process.poll() is not None:
            return
        try:
            if os.name == 'posix':
                os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                self.process.kill()
            else:
                self.process.terminate()
        except ProcessLookupError:
            pass

    def last_message(self) -> str:
        self.log.seek(max(0, self.log.seek(0, 2) - 4096))
        lines = self.log.read().decode('utf-8', errors='replace').strip().splitlines()
        return lines[-1][:400] if lines else 'The reader did not return a score.'

    def close(self) -> None:
        self.log.close()


def _new_folder(parent: Path, name: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        folder = parent / (name if index == 1 else f'{name} ({index})')
        try:
            folder.mkdir(mode=0o700)
            return folder
        except FileExistsError:
            index += 1


def convert(sources: list[Path], destination: Path, *, notation: str, threads: int,
            ocr: bool, split: bool) -> Conversion:
    """Start a single hymn. Keep earlier exports, even when two titles match."""
    if not sources or not all(source.is_file() for source in sources):
        raise ValueError('Select the pages of one score.')
    if threads not in (1, 2, 4):
        raise ValueError('Select one, two, or four CPU threads.')
    if notation not in ('western', 'byzantine', 'auto'):
        raise ValueError('Select a notation.')
    name = sources[0].stem
    if not name.strip('. '):
        name = 'Score'
    folder = _new_folder(destination.resolve(), name)
    command = [sys.executable]
    if not getattr(sys, 'frozen', False):
        command.extend(['-m', 'scorereader.desktop'])
    command.extend(['--desktop-worker', 'hymn', *(str(p.resolve()) for p in sources),
                    '--name=' + name, '--out', str(folder), '--notation', notation, '--abc', '--review'])
    if ocr:
        command.append('--tesseract')
    if split:
        command.append('--split-voices')
    env = dict(os.environ, SCOREREADER_THREADS=str(threads), OPENCV_FOR_THREADS_NUM='1',
               OMP_THREAD_LIMIT='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['SCOREREADER_OCR'] = 'tesseract' if ocr else 'off'
    log = tempfile.TemporaryFile()
    try:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   env=env, start_new_session=os.name == 'posix')
    except OSError:
        log.close()
        raise
    return Conversion(process, folder, name, log)


def _run_worker(args: list[str]) -> int:
    # Limit this process before OpenCV or NumPy starts its worker threads.
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
        count = max(1, int(os.environ.get('SCOREREADER_THREADS', '2')))
        try:
            os.sched_setaffinity(0, cpus[:count])
        except OSError:
            pass
    from .cli import main as reader
    return reader(args)


def main() -> int:
    if sys.argv[1:2] == ['--desktop-worker']:
        return _run_worker(sys.argv[2:])
    from .window import show
    return show()


if __name__ == '__main__':
    sys.exit(main())
