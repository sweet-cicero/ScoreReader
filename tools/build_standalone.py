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


FONTS = tuple(f'Liberation{family}-{style}.ttf'
              for family in ('Sans', 'Serif', 'Mono') for style in ('Regular', 'Italic', 'Bold', 'BoldItalic'))


def font_sources(folder: Path | None, license_file: Path | None) -> tuple[Path, Path]:
    """Use the local Liberation fonts with their license. Keep other fonts out of the package."""
    locations = {
        Path('/usr/share/fonts/liberation'): Path('/usr/share/licenses/ttf-liberation/LICENSE'),
        Path('/usr/share/fonts/truetype/liberation2'): Path('/usr/share/doc/fonts-liberation2/copyright'),
        Path('/usr/share/fonts/truetype/liberation'): Path('/usr/share/doc/fonts-liberation/copyright'),
        Path('/usr/share/fonts/liberation-fonts'): Path('/usr/share/licenses/liberation-fonts-common/LICENSE'),
    }
    candidates = [folder] if folder is not None else locations
    source = next((p for p in candidates if all((p / name).is_file() for name in FONTS)), None)
    if source is None:
        raise SystemExit('Install the Liberation TrueType fonts or specify their folder with --font-dir.')
    choices = [license_file] if license_file is not None else [
        source / 'LICENSE', source / 'OFL.txt', source / 'LICENSE.txt', locations.get(source),
    ]
    notice = next((p for p in choices if p and p.is_file() and p.stat().st_size), None)
    if notice is None:
        raise SystemExit('Specify the license for the Liberation fonts with --font-license.')
    return source, notice


def install_fonts(app: Path, source: Path, notice: Path) -> tuple[str, ...]:
    """Keep the fonts and their configuration together when the user moves the application."""
    directory = app / '_internal' / 'fonts'
    directory.mkdir(parents=True, exist_ok=True)
    for name in FONTS:
        shutil.copyfile(source / name, directory / name)
    shutil.copyfile(ROOT / 'tools' / 'pdf-fonts.conf', directory / 'fonts.conf')
    notices = app / 'notices' / 'liberation'
    notices.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(notice, notices / 'LICENSE')
    return FONTS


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


def build(target: Path, data: Path, tools: dict[str, Path], languages: list[str], *,
          font_dir: Path | None = None, font_license: Path | None = None) -> Path:
    import PyInstaller.__main__

    app = target / 'ScoreReader'
    if app.exists():
        raise SystemExit(f'{app} already exists. Select a new output directory.')
    fonts = font_sources(font_dir, font_license) if platform.system() == 'Linux' else None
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
        font_names = install_fonts(built, *fonts) if fonts else ()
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
                    reader=ASSETS, languages=languages, fonts=font_names,
                    pyinstaller=metadata.version('pyinstaller'))
        (built / 'build.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
        built.rename(app)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'out' / 'standalone')
    parser.add_argument('--tessdata', type=Path)
    parser.add_argument('--language', action='append', default=[], help='Add an installed OCR language.')
    parser.add_argument('--font-dir', type=Path, help='Use the Liberation TrueType fonts in this folder on Linux.')
    parser.add_argument('--font-license', type=Path, help='Include the license file for these fonts.')
    args = parser.parse_args()
    tools = programs()
    data = args.tessdata or data_directory(tools['tesseract'])
    languages = sorted({'eng', *args.language})
    app = build(args.output.resolve(), data.resolve(), tools, languages,
                font_dir=args.font_dir, font_license=args.font_license)
    size = sum(f.stat().st_size for f in app.rglob('*') if f.is_file() and not f.is_symlink())
    print(f'Built {app} ({size / (1 << 20):.1f} MiB).')


if __name__ == '__main__':
    main()
