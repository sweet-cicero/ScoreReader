"""Check the PDF fonts in a Linux package without a desktop or a network."""
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

import pytest

from tools import build_standalone, standalone


def _source(folder: Path):
    folder.mkdir()
    filenames = set()
    for family in ('Sans', 'Serif', 'Mono'):
        for style in ('Regular', 'Italic', 'Bold', 'BoldItalic'):
            name = f'Liberation{family}-{style}.ttf'
            (folder / name).write_bytes(name.encode('ascii'))
            filenames.add(name)
    (folder / 'private.ttf').write_bytes(b'unrelated')
    (folder / 'LICENSE').write_text('Sample font license')
    return filenames


def test_pack_only_the_required_fonts_with_their_notice(tmp_path):
    src = tmp_path / 'source'
    expected = _source(src)
    dest = tmp_path / 'distribution with spaces'
    dest.mkdir()
    source, notice = build_standalone.font_sources(src, None)
    names = build_standalone.install_fonts(dest, source, notice)
    assert set(names) == expected
    output = dest / '_internal' / 'fonts'
    assert {p.name for p in output.iterdir()} == expected | {'fonts.conf'}
    for name in expected:
        assert (output / name).read_bytes() == (src / name).read_bytes()
    assert (dest / 'notices' / 'liberation' / 'LICENSE').read_text() == 'Sample font license'
    config = ElementTree.parse(output / 'fonts.conf')
    assert config.find('dir').get('prefix') == 'relative'
    assert config.findtext('dir') == '.'
    assert config.find('include').get('ignore_missing') == 'yes'
    aliases = {v.findtext('family'): v.findtext('accept/family') for v in config.findall('alias')}
    assert aliases['Arial'] == 'Liberation Sans'
    assert aliases['Times New Roman'] == 'Liberation Serif'
    assert aliases['Courier New'] == 'Liberation Mono'


def test_incomplete_font_directory_or_missing_license(tmp_path):
    src = tmp_path / 'fonts'
    _source(src)
    (src / 'LICENSE').unlink()
    with pytest.raises(SystemExit, match='--font-license'):
        build_standalone.font_sources(src, None)
    license_file = tmp_path / 'OFL.txt'
    license_file.write_text('Notice')
    assert build_standalone.font_sources(src, license_file) == (src, license_file)
    (src / 'LiberationSerif-Bold.ttf').unlink()
    with pytest.raises(SystemExit, match='--font-dir'):
        build_standalone.font_sources(src, license_file)


def test_font_setup_respects_the_user_and_the_desktop(tmp_path, monkeypatch):
    path = tmp_path / 'fonts' / 'fonts.conf'
    path.parent.mkdir()
    path.touch()
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    monkeypatch.delenv('FONTCONFIG_FILE', raising=False)
    monkeypatch.setattr(sys, 'argv', ['ScoreReader'])
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, '_MEIPASS', str(tmp_path), raising=False)
    monkeypatch.setenv('PATH', '')
    monkeypatch.setenv('TESSDATA_PREFIX', str(tmp_path))
    from scorereader import desktop, cli
    monkeypatch.setattr(desktop, 'main', lambda: 0)
    monkeypatch.setattr(cli, 'main', lambda: 0)
    assert standalone.main() == 0
    assert 'FONTCONFIG_FILE' not in os.environ
    monkeypatch.setattr(sys, 'argv', ['ScoreReader', '--desktop-worker', 'hymn'])
    assert standalone.main() == 0
    assert os.environ.get('FONTCONFIG_FILE') == str(path)
    monkeypatch.setenv('FONTCONFIG_FILE', '/custom/fonts.conf')
    monkeypatch.setattr(sys, 'argv', ['ScoreReader', 'read'])
    assert standalone.main() == 0
    assert os.environ['FONTCONFIG_FILE'] == '/custom/fonts.conf'
