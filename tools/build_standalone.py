"""Build the offline ScoreReader folder for this computer."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
# Include only the files that the reader uses. Local training weights must stay private.
ASSETS = (
    'accnet.npz', 'byznet.npz', 'dynamic_templates.npz', 'handdet.npz', 'lexicon.txt.gz',
    'lyricnet.npz', 'notenet.npz', 'notenet_v13.npz', 'notenet_xl.npz', 'ornament_templates.npz',
    'signature_net.npz', 'stemnet.npz', 'symnet.npz', 'symnet_hand.npz', 'tienet.npz', 'tienet_v4.npz', 'timenet.npz',
)


def programs() -> dict[str, Path]:
    paths = {}
    for tool in ('pdfinfo', 'pdftoppm', 'tesseract'):
        path = shutil.which(tool)
        if not path:
            raise SystemExit(f'Install {tool} on the build computer.')
        paths[tool] = Path(path).absolute()
    return paths


def data_directory(program: Path) -> Path:
    output = subprocess.check_output([str(program), '--list-langs'], text=True, stderr=subprocess.STDOUT)
    match = re.search(r'"([^"]+)"', output)
    if not match:
        raise SystemExit('Specify the OCR data directory with --tessdata.')
    return Path(match[1])


def build(target: Path, data: Path, tools: dict[str, Path], languages: list[str]) -> Path:
    import PyInstaller.__main__

    app = target / 'ScoreReader'
    if app.exists():
        raise SystemExit(f'{app} already exists. Select a new output directory.')
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='scorereader-build-', dir=target) as folder:
        work = Path(folder)
        args = ['--onedir', '--name', 'ScoreReader', '--noupx', '--log-level', 'WARN',
                '--paths', str(ROOT), '--distpath', str(work / 'dist'), '--workpath', str(work / 'temp'),
                '--specpath', str(work), '--exclude-module', 'torch', '--exclude-module', 'jax',
                '--exclude-module', 'scipy', '--exclude-module', 'pytest']
        for path in tools.values():
            args.extend(['--add-binary', f'{path}:bin'])
        for asset in ASSETS:
            path = ROOT / 'scorereader' / asset
            args.extend(['--add-data', f'{path}:scorereader'])
        for code in languages:
            if not re.fullmatch('[a-zA-Z0-9_]+', code):
                raise SystemExit(f'Invalid OCR language code {code!r}.')
            args.extend(['--add-data', f'{data}/{code}.traineddata:tessdata'])
        args.extend(['--add-data', f'{data}/configs/tsv:tessdata/configs'])
        for package in ('pdfplumber', 'pdfminer.six', 'pypdfium2', 'pillow', 'numpy', 'opencv-python-headless'):
            args.extend(['--copy-metadata', package])
        PyInstaller.__main__.run([*args, str(ROOT / 'tools' / 'standalone.py')])
        built = work / 'dist' / 'ScoreReader'
        internal = built / '_internal'
        for name in ASSETS:
            src = ROOT / 'scorereader' / name
            dst = internal / 'scorereader' / name
            if sha256(src.read_bytes()).digest() != sha256(dst.read_bytes()).digest():
                raise SystemExit(f'The build changed {name}.')
        # Use an empty search path to catch missing bundled executables.
        env = dict(os.environ, PATH='', TESSDATA_PREFIX=str(internal / 'tessdata'))
        env['LD_LIBRARY_PATH'] = str(internal)
        versions = {}
        for name, path in tools.items():
            local = internal / 'bin' / path.name
            value = subprocess.check_output([str(local), '-v'], env=env, text=True, stderr=subprocess.STDOUT)
            versions[name] = value.splitlines()[0]
        listed = subprocess.check_output(
            [str(internal / 'bin' / tools['tesseract'].name), '--list-langs'], env=env, text=True,
        ).splitlines()
        if not set(languages).issubset(listed):
            raise SystemExit('The OCR program could not find all requested language packs.')
        executable = built / ('ScoreReader.exe' if os.name == 'nt' else 'ScoreReader')
        subprocess.run([str(executable), '--help'], env=env, check=True, stdout=subprocess.DEVNULL)
        shutil.copy2(ROOT / 'docs' / 'standalone.md', built / 'README.md')
        for dependency in ('poppler', 'leptonica', 'tesseract'):
            notices = Path('/usr/share/licenses') / dependency
            if notices.is_dir():
                shutil.copytree(notices, built / 'notices' / dependency)
        info = dict(platform=platform.platform(), python=platform.python_version(), tools=versions,
                    reader=ASSETS, languages=languages, pyinstaller=metadata.version('pyinstaller'))
        (built / 'build.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
        built.rename(app)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'out' / 'standalone')
    parser.add_argument('--tessdata', type=Path)
    parser.add_argument('--language', action='append', default=[], help='Add an installed OCR language.')
    args = parser.parse_args()
    tools = programs()
    data = args.tessdata or data_directory(tools['tesseract'])
    languages = sorted({'eng', *args.language})
    app = build(args.output.resolve(), data.resolve(), tools, languages)
    size = sum(f.stat().st_size for f in app.rglob('*') if f.is_file() and not f.is_symlink())
    print(f'Built {app} ({size / (1 << 20):.1f} MiB).')


if __name__ == '__main__':
    main()
