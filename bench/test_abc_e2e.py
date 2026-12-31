#!/usr/bin/env python3
"""4-Tier Opaque-Box Standalone ABC 2.1 (--abc) E2E Test Suite for ScoreReader.

Exercises `python -m scorereader read --abc` and `python -m scorereader hymn --abc`
100% offline with zero PyTorch runtime across four tiers:
  Tier 1 (Feature Coverage): >=40 isolated happy-path checks across F1-F8.
  Tier 2 (Boundary & Corner Cases): >=35 boundary/corner + negative CLI checks.
  Tier 3 (Cross-Feature Combinations): >=8 multi-page PDF & multi-feature scenarios.
  Tier 4 (Real-World Dev Scans): 15 representative live PDFs + full 191/191 dev
      scores (52 clean_dev + 15 thick_dev + 124 hand_dev), with --in-repo-only
      fallback when external LitChoir PDFs are outside sandbox.

Usage:
  PYTHONDONTWRITEBYTECODE=1 out/tools/omr-bench/verovio-venv/bin/python bench/test_abc_e2e.py --in-repo-only --verbose
  PYTHONDONTWRITEBYTECODE=1 out/tools/omr-bench/verovio-venv/bin/python bench/test_abc_e2e.py --full-dev --all-dev --jobs 10 --verbose
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.drawn_check import draw as draw_check_png  # noqa: E402
from bench.test_abc_roundtrip import (  # noqa: E402
    NEGATIVE_ABC_SAMPLES,
    _note,
    _parts_strict_flags,
    assert_roundtrip,
    musicxml_to_parts,
    parse_abc,
    verify_with_music21,
    verify_with_verovio,
)
from bench.test_verovio_roundtrip import (  # noqa: E402
    RSVG_CONVERT,
    SMUFL_FONTS,
    _attrs,
    _barline,
    _n,
    _r,
    _satb_bar,
    _wrap,
    degrade_mild_scan,
    render_musicxml_to_png,
)
from scorereader import headnet  # noqa: E402
from scorereader.abc_export import to_abc  # noqa: E402

try:
    import verovio  # type: ignore
except ImportError:
    verovio = None

try:
    import music21  # type: ignore
except ImportError:
    music21 = None

PDFUNITE = '/usr/bin/pdfunite'

DEV_MANIFESTS: tuple[tuple[str, str], ...] = (
    ('clean_dev', 'out/eval/clean_dev.json'),
    ('thick_dev', 'out/eval/thick_dev.json'),
    ('hand_dev', 'out/eval/hand_dev.json'),
)

REPRESENTATIVE_15: tuple[tuple[str, str, dict], ...] = (
    ('clean_dev', 'all-saints-troparion', {'expect_notes_min': 40}),
    ('clean_dev', 'non-liturgical-jesus-prayer', {'expect_notes_min': 80}),
    ('clean_dev', 'trisagion-jerusalem', {'expect_notes_min': 40}),
    ('clean_dev', 'pascha-christos-voskrese', {'expect_notes_min': 40}),
    ('clean_dev', 'pascha-hypakoe', {'expect_notes_min': 20}),
    ('thick_dev', 'carol-gladly-sing', {'expect_notes_min': 40, 'expect_fermata': True}),
    ('thick_dev', 'trisagion-soroka', {'expect_notes_min': 60}),
    ('thick_dev', 'koinonikon-rimsky-korsakov', {'expect_notes_min': 80}),
    ('thick_dev', 'troparia-eanswythe--s2', {'expect_notes_min': 20}),
    ('hand_dev', 'annunciation-troparion', {'expect_notes_min': 40}),
    ('hand_dev', 'resurrection-troparion-1--s2', {'expect_notes_min': 40}),
    ('hand_dev', 'wedding-come-bless', {'expect_notes_min': 100}),
    ('hand_dev', 'carol-joy-in-bethlehem', {'expect_notes_min': 40}),
    ('hand_dev', 'dormition-lamentations', {'expect_notes_min': 15}),
    ('hand_dev', 'wedding-service--s2', {'expect_notes_min': 1}),
)


@dataclass
class CaseResult:
    tier: int
    feature: str
    name: str
    passed: bool
    elapsed: float
    detail: str = ''


class RunnerStats:
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.results: list[CaseResult] = []
        self.strict_meter_ok = 0
        self.strict_meter_relaxed = 0
        self.strict_durs_ok = 0
        self.strict_durs_relaxed = 0

    def record(self, tier: int, feature: str, name: str, fn: Callable[[], str | None]) -> None:
        t0 = time.time()
        try:
            detail = fn() or ''
            dt = time.time() - t0
            self.results.append(CaseResult(tier, feature, name, True, dt, detail))
            if self.verbose:
                extra = f' ({detail})' if detail else ''
                print(f'  [T{tier}/{feature}] PASS {name} [{dt:.2f}s]{extra}', flush=True)
        except Exception as exc:
            dt = time.time() - t0
            tb = traceback.format_exc(limit=4)
            self.results.append(CaseResult(tier, feature, name, False, dt, f'{exc}\n{tb}'))
            print(f'  [T{tier}/{feature}] FAIL {name} [{dt:.2f}s]: {exc}', flush=True)
            if self.verbose:
                print(tb, flush=True)


# ---------------------------------------------------------------------------
# Offline MusicXML Builders, Rendering & Degradation Helpers
# ---------------------------------------------------------------------------

def _mv_note(
    step: str,
    octave: int,
    dur: int,
    ntype: str,
    verses: list[str] | None = None,
    *,
    syllabics: list[str] | None = None,
    fermata: bool = False,
    **kw,
) -> str:
    """Builds a MusicXML <note> with optional multi-verse lyrics and upright fermata."""
    xml = _n(step, octave, dur, ntype, **kw)
    if fermata:
        if '</notations>' in xml:
            xml = xml.replace('</notations>', '<fermata type="upright"/></notations>')
        else:
            xml = xml.replace('</note>', '<notations><fermata type="upright"/></notations></note>')
    if verses:
        lyr_xml = []
        for v_idx, txt in enumerate(verses, 1):
            if txt:
                syl = syllabics[v_idx - 1] if (syllabics and v_idx - 1 < len(syllabics)) else ''
                syl_tag = f'<syllabic>{syl}</syllabic>' if syl else ''
                lyr_xml.append(f'<lyric number="{v_idx}">{syl_tag}<text>{txt}</text></lyric>')
        if lyr_xml:
            xml = xml.replace('</note>', ''.join(lyr_xml) + '</note>')
    return xml


def _render_verovio_svgs(musicxml_text: str, font_name: str = 'Leipzig', adjust_height: bool = True) -> list[str]:
    assert verovio is not None, 'verovio is required for offline E2E rendering'
    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit()
    tk.setOptions({
        'font': font_name,
        'scale': 42,
        'pageWidth': 2100,
        'pageHeight': 2970,
        'adjustPageHeight': adjust_height,
        'footer': 'none',
        'header': 'none',
        'svgViewBox': True,
    })
    ok = tk.loadData(musicxml_text)
    assert ok, f'Verovio failed to load synthetic MusicXML: {tk.getLog()}'
    return [tk.renderToSVG(p) for p in range(1, tk.getPageCount() + 1)]


def render_musicxml_pages_to_pdf(
    musicxml_pages: list[str],
    out_pdf: Path,
    font_name: str = 'Leipzig',
    degrade_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
    seed: int = 100,
    blank_indices: set[int] | None = None,
) -> Path:
    """Renders 1+ MusicXML docs (or blank text pages) into a multi-page PDF 100% offline."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if degrade_fn is None:
            page_pdfs: list[str] = []
            p_counter = 0
            for idx, mxml in enumerate(musicxml_pages):
                if blank_indices and idx in blank_indices:
                    p_counter += 1
                    blank_png = tmp_dir / f'p{p_counter}.png'
                    blank_pdf = tmp_dir / f'p{p_counter}.pdf'
                    img = np.full((2200, 1700), 255, dtype=np.uint8)
                    cv2.putText(img, mxml or 'Title Page', (250, 500), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 0, 4, cv2.LINE_AA)
                    cv2.imwrite(str(blank_png), img)
                    Image.fromarray(img).convert('RGB').save(blank_pdf, 'PDF', resolution=300.0)
                    page_pdfs.append(str(blank_pdf))
                    continue
                for svg in _render_verovio_svgs(mxml, font_name=font_name, adjust_height=True):
                    p_counter += 1
                    p_pdf = tmp_dir / f'p{p_counter}.pdf'
                    subprocess.run(
                        [RSVG_CONVERT, '-f', 'pdf', '-o', str(p_pdf)],
                        input=svg.encode('utf-8'),
                        stderr=subprocess.PIPE,
                        check=True,
                    )
                    page_pdfs.append(str(p_pdf))
            assert page_pdfs, 'no PDF pages generated'
            if len(page_pdfs) == 1:
                Path(page_pdfs[0]).replace(out_pdf)
            else:
                subprocess.run([PDFUNITE, *page_pdfs, str(out_pdf)], check=True)
        else:
            pil_pages: list[Image.Image] = []
            p_counter = 0
            for idx, mxml in enumerate(musicxml_pages):
                if blank_indices and idx in blank_indices:
                    img = np.full((2200, 1700), 255, dtype=np.uint8)
                    cv2.putText(img, mxml or 'Title Page', (250, 500), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 0, 4, cv2.LINE_AA)
                    pil_pages.append(Image.fromarray(img).convert('L'))
                    continue
                for svg in _render_verovio_svgs(mxml, font_name=font_name, adjust_height=True):
                    p_counter += 1
                    raw_png = tmp_dir / f'p{p_counter}.png'
                    subprocess.run(
                        [RSVG_CONVERT, '-b', 'white', '-w', '2480', '-o', str(raw_png)],
                        input=svg.encode('utf-8'),
                        stderr=subprocess.PIPE,
                        check=True,
                    )
                    grey = cv2.imread(str(raw_png), cv2.IMREAD_GRAYSCALE)
                    deg = degrade_fn(grey, seed + p_counter)
                    pil_pages.append(Image.fromarray(deg).convert('L'))
            assert pil_pages, 'no raster PDF pages generated'
            pil_pages[0].save(
                str(out_pdf), 'PDF', resolution=300.0,
                save_all=True, append_images=pil_pages[1:],
            )
    return out_pdf


def degrade_photocopy(grey: np.ndarray, seed: int) -> np.ndarray:
    """Applies thick photocopy ink bleed, uneven 2D shading, toner dust, blur, and noise."""
    rng = np.random.default_rng(seed)
    # Mild ink bleed (erode white background -> thicker black ink)
    kernel = np.ones((2, 2), np.uint8)
    thick = cv2.erode(grey, kernel, iterations=1)
    out = thick.astype(np.float32)
    h, w = out.shape
    # Uneven 2D lighting gradient across page
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    shade = 1.0 - 0.10 * (0.5 * xx + 0.5 * yy + 0.35 * xx * xx)
    out = out * shade
    # Sparse toner dust specks on light paper
    n_dust = max(30, (h * w) // 45000)
    dy = rng.integers(0, h, size=n_dust)
    dx = rng.integers(0, w, size=n_dust)
    out[dy, dx] = rng.uniform(40.0, 110.0, size=n_dust)
    out = cv2.GaussianBlur(out, (0, 0), 0.7)
    out = 16.0 + (np.clip(out, 0.0, 255.0) / 255.0) * (244.0 - 16.0)
    out = out + rng.normal(0.0, 3.5, out.shape)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def degrade_tilted_scan(grey: np.ndarray, seed: int, angle_deg: float = 0.9) -> np.ndarray:
    """Applies small scanner rotation + mild scan degradation."""
    h, w = grey.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rot = cv2.warpAffine(grey, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    return degrade_mild_scan(rot, seed)


def make_blank_png(out_png: Path, text: str = '') -> Path:
    img = np.full((1200, 1000), 255, dtype=np.uint8)
    if text:
        cv2.putText(img, text, (120, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 0, 3, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)
    return out_png


# ---------------------------------------------------------------------------
# CLI Runner & Validation Oracle
# ---------------------------------------------------------------------------

def run_cli(
    cli_args: list[str],
    *,
    env_overrides: dict[str, str] | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',
    )
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return subprocess.run(
        [sys.executable, '-m', 'scorereader', *cli_args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def assert_cli_roundtrip(
    xml_path: Path,
    hymn_json_path: Path | None,
    parsed_abc: dict,
    title: str = '',
) -> None:
    """Compare the entire ABC result with the MusicXML file, including fermatas."""
    parts, _, _ = musicxml_to_parts(xml_path, hymn_json_path)
    assert_roundtrip(parts, parsed_abc, title=title)


def validate_abc_outputs(
    abc_path: Path,
    xml_path: Path | None = None,
    hymn_json_path: Path | None = None,
    *,
    use_external: bool = True,
    force_strict: bool = False,
    stats: RunnerStats | None = None,
) -> tuple[dict, bool, bool]:
    """Runs parse_abc + assert_cli_roundtrip + verify_with_verovio + verify_with_music21."""
    assert abc_path.exists(), f'Missing ABC file: {abc_path}'
    abc_text = abc_path.read_text(encoding='utf-8')
    parts: list[list[dict]] = []
    if xml_path is not None:
        assert xml_path.exists(), f'Missing MusicXML file: {xml_path}'
        parts, _, _ = musicxml_to_parts(xml_path, hymn_json_path)
    if force_strict or not parts:
        strict_m, strict_d = True, True
    else:
        strict_m, strict_d = _parts_strict_flags(parts)

    # Probe whether strict_meter=True / strict_note_durs=True also pass outright
    full_strict_m = strict_m
    full_strict_d = strict_d
    if not strict_m or not strict_d:
        try:
            parse_abc(abc_text, strict_meter=True, strict_note_durs=True)
            full_strict_m = True
            full_strict_d = True
        except AssertionError:
            pass

    if stats is not None:
        if full_strict_m:
            stats.strict_meter_ok += 1
        else:
            stats.strict_meter_relaxed += 1
        if full_strict_d:
            stats.strict_durs_ok += 1
        else:
            stats.strict_durs_relaxed += 1

    parsed = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=strict_d)
    if xml_path is not None:
        assert_cli_roundtrip(xml_path, hymn_json_path, parsed)
    if use_external:
        verify_with_verovio(abc_text, parsed)
        verify_with_music21(abc_text, parsed)
    return parsed, full_strict_m, full_strict_d


def validate_parts_abc(
    parts: list[list[dict]],
    *,
    title: str = 'Boundary Test',
    names: dict[int, str] | None = None,
    use_external: bool = True,
    strict_meter: bool = True,
    strict_note_durs: bool = True,
) -> tuple[str, dict]:
    """Validates `to_abc(parts)` through parse_abc, assert_roundtrip, Verovio, and music21."""
    abc_text = to_abc(parts, title=title, names=names)
    parsed = parse_abc(abc_text, strict_meter=strict_meter, strict_note_durs=strict_note_durs)
    assert_roundtrip(parts, parsed, title=title)
    if use_external:
        verify_with_verovio(abc_text, parsed)
        verify_with_music21(abc_text, parsed)
    return abc_text, parsed


_UNSET = object()


def _assert_parsed(
    parsed: dict,
    *,
    voices: int | None = None,
    bars: int | None = None,
    min_notes: int | None = None,
    meter: tuple | None | object = _UNSET,
    key: int | None = None,
    abc_text: str | None = None,
    score_line: str | None = None,
) -> None:
    """Asserts ground-truth structure on parsed ABC outputs."""
    if voices is not None:
        assert len(parsed['voices']) == voices, f'expected {voices} voices, got {list(parsed["voices"])}'
    if bars is not None:
        for vid, v in parsed['voices'].items():
            assert len(v['bars']) == bars, f'voice {vid}: expected {bars} bars, got {len(v["bars"])}'
    if min_notes is not None:
        n_notes = sum(
            len(ev['notes'])
            for v in parsed['voices'].values()
            for b in v['bars']
            for ev in b['pitched_events']
        )
        assert n_notes >= min_notes, f'expected >= {min_notes} notes, got {n_notes}'
    if meter is not _UNSET:
        assert parsed['header']['M'] == meter, f'expected header M={meter}, got {parsed["header"]["M"]}'
    if key is not None:
        assert parsed['header']['K'] == key, f'expected header K={key}, got {parsed["header"]["K"]}'
    if score_line is not None:
        assert abc_text is not None
        assert any(ln == score_line for ln in abc_text.splitlines()), (
            f'missing {score_line!r} in ABC:\n{abc_text}'
        )


# ---------------------------------------------------------------------------
# Reusable Synthetic MusicXML Generators
# ---------------------------------------------------------------------------

def _mxml_simple_melody(
    fifths: int = 0,
    time_sig: tuple[int, int, str | None] = (4, 4, None),
    clef: tuple[int, str, int] | tuple[int, str, int, int] = (1, 'G', 2),
    title: str = 'Melody',
    lyrics: list[list[str]] | None = None,
    repeat: bool = False,
) -> str:
    b, bt, _ = time_sig
    beat_q = Fraction(b * 4, bt)
    div = 4
    # Build 2 bars matching any meter nicely
    if clef[1] == 'F':
        notes_p = [('F', 3), ('G', 3), ('A', 3), ('G', 3), ('F', 3), ('C', 3)]
    else:
        notes_p = [('G', 4), ('A', 4), ('B', 4), ('A', 4), ('G', 4), ('D', 4)]

    def _bar_notes(bar_idx: int) -> str:
        rem = beat_q
        items = []
        idx = bar_idx * 3
        while rem > 0:
            step, octv = notes_p[idx % len(notes_p)]
            idx += 1
            vs = None
            if lyrics and bar_idx * 2 + len(items) < len(lyrics):
                vs = lyrics[bar_idx * 2 + len(items)]
            if rem >= 2:
                dur, ntype, take = 8, 'half', Fraction(2)
            elif rem >= 1:
                dur, ntype, take = 4, 'quarter', Fraction(1)
            else:
                dur, ntype, take = 2, 'eighth', Fraction(1, 2)
            stem = 'up' if octv <= 4 and clef[1] != 'F' else 'down'
            alt = 1 if (fifths >= 1 and step == 'F') or (fifths >= 2 and step == 'C') else (
                -1 if (fifths <= -1 and step == 'B') or (fifths <= -2 and step == 'E') or (fifths <= -3 and step == 'A') else 0
            )
            items.append(_mv_note(step, octv, dur, ntype, verses=vs, alter=alt, stem=stem))
            rem -= take
        return ''.join(items)

    b1 = _attrs(divisions=div, fifths=fifths, time_sig=time_sig, staves=1, clefs=[clef])
    if repeat:
        b1 += _barline('left', 'heavy-light', repeat='forward')
    b1 += _bar_notes(0)
    b2 = _bar_notes(1)
    if repeat:
        b2 += _barline('right', 'light-heavy', repeat='backward')
    return _wrap([b1, b2], title)


def _mxml_satb_hymn(title: str = 'SATB Hymn', verses: int = 2, fifths: int = 1) -> str:
    f_alt = 1 if fifths >= 1 else 0
    def _v(s1: str, s2: str) -> list[str] | None:
        if verses <= 0:
            return None
        return [s1, s2][:verses]

    b1 = _satb_bar(
        [_mv_note('G', 4, 4, 'quarter', _v('Lord', 'Save'), stem='up', voice=1, staff=1, slur='start'),
         _mv_note('A', 4, 4, 'quarter', None, stem='up', voice=1, staff=1, slur='stop'),
         _mv_note('B', 4, 8, 'half', _v('God', 'us'), stem='up', voice=1, staff=1, tie='start')],
        [_n('D', 4, 4, 'quarter', stem='down', voice=2, staff=1),
         _n('D', 4, 4, 'quarter', stem='down', voice=2, staff=1),
         _n('D', 4, 8, 'half', stem='down', voice=2, staff=1)],
        [_n('B', 3, 4, 'quarter', stem='up', voice=5, staff=2),
         _n('C', 4, 4, 'quarter', stem='up', voice=5, staff=2),
         _n('G', 3, 8, 'half', stem='up', voice=5, staff=2)],
        [_n('G', 3, 4, 'quarter', stem='down', voice=6, staff=2),
         _n('F', 3, 4, 'quarter', alter=f_alt, stem='down', voice=6, staff=2),
         _n('G', 3, 8, 'half', stem='down', voice=6, staff=2)],
        16,
        prefix=_attrs(divisions=4, fifths=fifths, time_sig=(4, 4, None), staves=2, clefs=[(1, 'G', 2), (2, 'F', 4)]),
    )
    b2 = _satb_bar(
        [_mv_note('B', 4, 4, 'quarter', None, stem='up', voice=1, staff=1, tie='stop'),
         _mv_note('A', 4, 4, 'quarter', _v('have', 'all'), stem='up', voice=1, staff=1),
         _mv_note('G', 4, 8, 'half', _v('now', 'here'), stem='up', voice=1, staff=1)],
        [_n('D', 4, 4, 'quarter', stem='down', voice=2, staff=1),
         _n('C', 4, 4, 'quarter', stem='down', voice=2, staff=1),
         _n('B', 3, 8, 'half', stem='down', voice=2, staff=1)],
        [_n('G', 3, 4, 'quarter', stem='up', voice=5, staff=2),
         _n('F', 3, 4, 'quarter', alter=f_alt, stem='up', voice=5, staff=2),
         _n('G', 3, 8, 'half', stem='up', voice=5, staff=2)],
        [_n('G', 3, 4, 'quarter', stem='down', voice=6, staff=2),
         _n('D', 3, 4, 'quarter', stem='down', voice=6, staff=2),
         _n('G', 2, 8, 'half', stem='down', voice=6, staff=2)],
        16,
    )
    return _wrap([b1, b2], title)


# ---------------------------------------------------------------------------
# Tier 1 — Feature Coverage (>=40 isolated happy-path checks across F1-F8)
# ---------------------------------------------------------------------------

def run_tier1(stats: RunnerStats, use_external: bool, tmp_dir: Path) -> None:
    print('\n=== Tier 1: Feature Coverage (F1-F8) ===', flush=True)
    t1_dir = tmp_dir / 'tier1'
    t1_dir.mkdir(parents=True, exist_ok=True)

    # Pre-render reusable PNGs & PDFs
    drawn_png = t1_dir / 'drawn.png'
    cv2.imwrite(str(drawn_png), draw_check_png(space=20))
    satb_png = render_musicxml_to_png(_mxml_satb_hymn('SATB', verses=2), 'Leipzig', t1_dir / 'satb.png')
    p1_xml = _mxml_simple_melody(fifths=1, time_sig=(4, 4, None), title='Page1')
    p2_xml = _mxml_simple_melody(fifths=1, time_sig=(4, 4, None), title='Page2')
    p3_xml = _mxml_simple_melody(fifths=1, time_sig=(4, 4, None), title='Page3')
    p1_png = render_musicxml_to_png(p1_xml, 'Leipzig', t1_dir / 'p1.png')
    p2_png = render_musicxml_to_png(p2_xml, 'Leipzig', t1_dir / 'p2.png')
    pdf_3p = render_musicxml_pages_to_pdf([p1_xml, p2_xml, p3_xml], t1_dir / 'three_pages.pdf')

    # ---- F1: CLI read --abc / hymn --abc (6 cases) ----
    def t1_f1_read_abc_png() -> str:
        out = t1_dir / 'f1_read'
        p = run_cli(['read', str(drawn_png), '--out', str(out), '--abc'])
        assert p.returncode == 0, f'exit {p.returncode}: {p.stderr}'
        summary = json.loads(p.stdout.strip())
        assert summary['staves'] == 2
        assert (out / 'drawn.abc').exists() and (out / 'drawn.musicxml').exists() and (out / 'drawn.notes.json').exists()
        abc = (out / 'drawn.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'drawn.abc', out / 'drawn.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=2, bars=3, meter=None, key=0, abc_text=abc, score_line='%%score P1 P2')
        for vid, v in parsed['voices'].items():
            assert [b['duration'] for b in v['bars']] == [Fraction(4), Fraction(9, 2), Fraction(1)], vid
        return 'read --abc exit 0'

    def t1_f1_read_name_title() -> str:
        out = t1_dir / 'f1_name'
        p = run_cli(['read', str(p1_png), '--out', str(out), '--name', 'Cherubic Hymn', '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / 'Cherubic Hymn.abc', out / 'Cherubic Hymn.musicxml', use_external=use_external, force_strict=True,
        )
        assert parsed['header']['T'] == 'Cherubic Hymn'
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=1)
        return 'T:Cherubic Hymn'

    def t1_f1_hymn_abc_single_pdf() -> str:
        out = t1_dir / 'f1_hymn_pdf'
        p = run_cli(['hymn', str(pdf_3p), '--out', str(out), '--name', 'MyHymn', '--abc'])
        assert p.returncode == 0, p.stderr
        assert (out / 'MyHymn.abc').exists() and (out / 'MyHymn.musicxml').exists() and (out / 'MyHymn.hymn.json').exists()
        page_bars = []
        for number in (1, 2, 3):
            page = out / f'MyHymn-p{number}'
            parsed_page, _, _ = validate_abc_outputs(
                page.with_suffix('.abc'), page.with_suffix('.musicxml'),
                use_external=use_external, force_strict=True,
            )
            _assert_parsed(parsed_page, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=1)
            page_bars.extend(parsed_page['voices']['P1']['bars'])
        parsed, _, _ = validate_abc_outputs(
            out / 'MyHymn.abc', out / 'MyHymn.musicxml', out / 'MyHymn.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=6, min_notes=12, meter=(4, 4, None), key=1)
        for index, (page_bar, joined) in enumerate(zip(page_bars, parsed['voices']['P1']['bars'])):
            for field in ('events', 'dynamics', 'markings', 'w_lines'):
                assert joined[field] == page_bar[field], f'Bar {index + 1} changed {field} at the page join.'
        return '3 pages and 6 joined bars'

    def t1_f1_hymn_pages_subset() -> str:
        out = t1_dir / 'f1_pages'
        p = run_cli(['hymn', str(pdf_3p), '--pages', '2-3', '--out', str(out), '--name', 'SubPages', '--abc'])
        assert p.returncode == 0, p.stderr
        summary = json.loads(p.stdout.strip())
        assert len(summary['pages']) == 2 and [pg['page'] for pg in summary['pages']] == [2, 3]
        parsed, _, _ = validate_abc_outputs(
            out / 'SubPages.abc', out / 'SubPages.musicxml', out / 'SubPages.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=4, min_notes=8, meter=(4, 4, None), key=1)
        return '--pages 2-3 -> 4 bars'

    def t1_f1_hymn_multi_source_pngs() -> str:
        out = t1_dir / 'f1_multi_src'
        p = run_cli(['hymn', str(p1_png), str(p2_png), '--out', str(out), '--name', 'TwoImgs', '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / 'TwoImgs.abc', out / 'TwoImgs.musicxml', out / 'TwoImgs.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=4, min_notes=8, meter=(4, 4, None), key=1)
        return '2 pngs -> 4 bars'

    def t1_f1_read_pdf_page_select() -> str:
        out = t1_dir / 'f1_read_p2'
        p = run_cli(['read', str(pdf_3p), '--page', '2', '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / 'three_pages-p2.abc', out / 'three_pages-p2.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=1)
        return '--page 2'

    for name, fn in (
        ('t1_f1_read_abc_png', t1_f1_read_abc_png),
        ('t1_f1_read_name_title', t1_f1_read_name_title),
        ('t1_f1_hymn_abc_single_pdf', t1_f1_hymn_abc_single_pdf),
        ('t1_f1_hymn_pages_subset', t1_f1_hymn_pages_subset),
        ('t1_f1_hymn_multi_source_pngs', t1_f1_hymn_multi_source_pngs),
        ('t1_f1_read_pdf_page_select', t1_f1_read_pdf_page_select),
    ):
        stats.record(1, 'F1', name, fn)

    # ---- F2: Clefs, Keys, Meters (8 cases) ----
    def t1_f2_clefs_treble_and_bass() -> str:
        out = t1_dir / 'f2_gf'
        p = run_cli(['read', str(satb_png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'satb.abc').read_text(encoding='utf-8')
        assert 'clef=treble' in abc and 'clef=bass' in abc
        parsed, _, _ = validate_abc_outputs(
            out / 'satb.abc', out / 'satb.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=24, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        assert parsed['voices']['P1V1']['meta']['clef'] == 'G'
        assert parsed['voices']['P2V1']['meta']['clef'] == 'F'
        return 'treble + bass'

    def t1_f2_clef_g8vb_tenor() -> str:
        xml = _mxml_simple_melody(fifths=2, time_sig=(3, 4, None), clef=(1, 'G', 2, -1), title='Tenor')
        png = render_musicxml_to_png(xml, 'Leipzig', t1_dir / 'g8vb.png')
        out = t1_dir / 'f2_g8vb'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'g8vb.abc').read_text(encoding='utf-8')
        assert 'clef=treble-8' in abc, f'missing treble-8:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'g8vb.abc', out / 'g8vb.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(3, 4, None), key=2)
        assert parsed['voices']['P1']['meta']['clef'] == 'G8vb'
        return 'clef=treble-8'

    def t1_f2_clef_alto_c() -> str:
        parts = [[
            {'clef': 'C', 'key': 0, 'time': (4, 4, None),
             'notes': [_note(Fraction(0), Fraction(2), 1, 'C', 4), _note(Fraction(2), Fraction(2), 1, 'D', 4)]},
        ]]
        abc, parsed = validate_parts_abc(parts, title='Alto Clef', use_external=use_external)
        assert 'clef=alto' in abc and parsed['voices']['P1']['bars'][0]['clef'] == 'C'
        _assert_parsed(parsed, voices=1, bars=1, min_notes=2, meter=(4, 4, None), key=0)
        return 'clef=alto'

    def _check_key_cli(fifths: int, expected_k: str) -> str:
        xml = _mxml_simple_melody(fifths=fifths, time_sig=(4, 4, None), title=f'Key_{expected_k}')
        png = render_musicxml_to_png(xml, 'Leipzig', t1_dir / f'key_{expected_k}.png')
        out = t1_dir / f'f2_key_{expected_k}'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / f'key_{expected_k}.abc', out / f'key_{expected_k}.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=fifths)
        return f'K:{expected_k}'

    def _check_meter_cli(ts: tuple[int, int, str | None], label: str) -> str:
        xml = _mxml_simple_melody(fifths=0, time_sig=ts, title=f'Meter_{label}')
        png = render_musicxml_to_png(xml, 'Leipzig', t1_dir / f'meter_{label}.png')
        out = t1_dir / f'f2_meter_{label}'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / f'meter_{label}.abc', out / f'meter_{label}.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=ts, key=0)
        return f'M:{label}'

    def t1_f2_meter_C_cut() -> str:
        xml = _mxml_satb_hymn('Meter_C_cut', verses=0, fifths=0).replace(
            '<time><beats>4</beats><beat-type>4</beat-type></time>',
            '<time symbol="cut"><beats>2</beats><beat-type>2</beat-type></time>',
        )
        png = render_musicxml_to_png(xml, 'Leipzig', t1_dir / 'meter_C_cut.png')
        out = t1_dir / 'f2_meter_C_cut'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'meter_C_cut.abc').read_text(encoding='utf-8')
        assert 'M:C|\n' in abc, f'missing M:C|:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'meter_C_cut.abc', out / 'meter_C_cut.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=24, meter=(2, 2, 'cut'), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return 'M:C_cut'

    stats.record(1, 'F2', 't1_f2_clefs_treble_and_bass', t1_f2_clefs_treble_and_bass)
    stats.record(1, 'F2', 't1_f2_clef_g8vb_tenor', t1_f2_clef_g8vb_tenor)
    stats.record(1, 'F2', 't1_f2_clef_alto_c', t1_f2_clef_alto_c)
    stats.record(1, 'F2', 't1_f2_key_D_2sharps', lambda: _check_key_cli(2, 'D'))
    stats.record(1, 'F2', 't1_f2_key_Bb_2flats', lambda: _check_key_cli(-2, 'Bb'))
    stats.record(1, 'F2', 't1_f2_meter_3_4', lambda: _check_meter_cli((3, 4, None), '3_4'))
    stats.record(1, 'F2', 't1_f2_meter_C_cut', t1_f2_meter_C_cut)
    stats.record(1, 'F2', 't1_f2_meter_6_8', lambda: _check_meter_cli((6, 8, None), '6_8'))

    # ---- F3: Ties, Slurs, Chords, Rests, Fermatas (5 cases) ----
    def t1_f3_ties_across_barline() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 8, 'half', stem='up') + _n('A', 4, 8, 'half', stem='up', tie='start'),
            _n('A', 4, 8, 'half', stem='up', tie='stop') + _n('G', 4, 8, 'half', stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Tie'), 'Leipzig', t1_dir / 'tie.png')
        out = t1_dir / 'f3_tie'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'tie.abc').read_text(encoding='utf-8')
        assert '-' in abc, f'missing tie -:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'tie.abc', out / 'tie.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        bars = parsed['voices']['P1']['bars']
        assert any(n['tie_start'] for ev in bars[0]['pitched_events'] for n in ev['notes'])
        assert any(n['tie_stop'] for ev in bars[1]['pitched_events'] for n in ev['notes'])
        return 'barline tie'

    def t1_f3_slurs_phrase() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 4, 'quarter', stem='up', slur='start')
            + _n('A', 4, 4, 'quarter', stem='up')
            + _n('B', 4, 4, 'quarter', stem='down', slur='stop')
            + _n('G', 4, 4, 'quarter', stem='up'),
            _n('G', 4, 8, 'half', stem='up') + _n('G', 4, 8, 'half', stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Slur'), 'Leipzig', t1_dir / 'slur.png')
        out = t1_dir / 'f3_slur'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'slur.abc').read_text(encoding='utf-8')
        assert '(' in abc and ')' in abc, f'missing slur:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'slur.abc', out / 'slur.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=6, meter=(4, 4, None), key=0)
        bars = parsed['voices']['P1']['bars']
        assert any(ev['slur_start'] for ev in bars[0]['pitched_events'])
        assert any(ev['slur_stop'] for ev in bars[0]['pitched_events'])
        return '3-note slur'

    def t1_f3_chords_harmonic() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 8, 'half', stem='up')
            + _n('B', 4, 8, 'half', stem='up', chord=True)
            + _n('F', 4, 8, 'half', stem='up')
            + _n('A', 4, 8, 'half', stem='up', chord=True),
            _n('G', 4, 16, 'whole'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Chords'), 'Leipzig', t1_dir / 'chords.png')
        out = t1_dir / 'f3_chords'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'chords.abc').read_text(encoding='utf-8')
        assert '[GB]' in abc and '[FA]' in abc, f'missing expected chords [GB]/[FA]:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'chords.abc', out / 'chords.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=5, meter=(4, 4, None), key=0)
        chord_evs = [ev for b in parsed['voices']['P1']['bars'] for ev in b['pitched_events'] if len(ev['notes']) >= 2]
        assert len(chord_evs) == 2, f'expected 2 chord events, got {len(chord_evs)}'
        return 'dyad chords'

    def t1_f3_rests_all_types() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 4, 'quarter', stem='up')
            + _r(4, 'quarter')
            + _n('A', 4, 2, 'eighth', stem='up')
            + _r(2, 'eighth')
            + _r(4, 'quarter'),
            _r(8, 'half') + _n('G', 4, 8, 'half', stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Rests'), 'Leipzig', t1_dir / 'rests.png')
        out = t1_dir / 'f3_rests'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'rests.abc').read_text(encoding='utf-8')
        assert 'z' in abc, f'missing rest z:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'rests.abc', out / 'rests.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=3, meter=(4, 4, None), key=0)
        rest_count = sum(1 for b in parsed['voices']['P1']['bars'] for ev in b['events'] if ev['rest'])
        assert rest_count >= 4, f'expected >=4 rest events, got {rest_count}'
        return 'half+quarter+eighth rests'

    def t1_f3_fermata_live_png() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _mv_note('G', 4, 8, 'half', stem='up')
            + _mv_note('A', 4, 8, 'half', stem='up'),
            _mv_note('G', 4, 8, 'half', stem='up')
            + _mv_note('A', 4, 8, 'half', stem='up', fermata=True),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Fermata'), 'Leipzig', t1_dir / 'fermata.png')
        out = t1_dir / 'f3_fermata'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'fermata.abc').read_text(encoding='utf-8')
        assert '!fermata!' in abc, f'missing !fermata!:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'fermata.abc', out / 'fermata.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        assert any(ev['fermata'] for b in parsed['voices']['P1']['bars'] for ev in b['events'])
        return '!fermata! verified'

    for name, fn in (
        ('t1_f3_ties_across_barline', t1_f3_ties_across_barline),
        ('t1_f3_slurs_phrase', t1_f3_slurs_phrase),
        ('t1_f3_chords_harmonic', t1_f3_chords_harmonic),
        ('t1_f3_rests_all_types', t1_f3_rests_all_types),
        ('t1_f3_fermata_live_png', t1_f3_fermata_live_png),
    ):
        stats.record(1, 'F3', name, fn)

    # ---- F4: Tuplets, Grace Notes, Repeats (5 cases) ----
    def t1_f4_triplet_3note() -> str:
        m = [
            _attrs(divisions=6, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 6, 'quarter', stem='up')
            + _n('A', 4, 2, 'eighth', stem='up', beam1='begin', tuplet='start', time_mod=(3, 2))
            + _n('B', 4, 2, 'eighth', stem='up', beam1='continue', time_mod=(3, 2))
            + _n('A', 4, 2, 'eighth', stem='up', beam1='end', tuplet='stop', time_mod=(3, 2))
            + _n('G', 4, 12, 'half', stem='up'),
            _n('G', 4, 24, 'whole'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Triplet'), 'Leipzig', t1_dir / 'triplet.png')
        out = t1_dir / 'f4_triplet'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'triplet.abc').read_text(encoding='utf-8')
        assert '(3' in abc, f'missing (3 triplet:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'triplet.abc', out / 'triplet.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=6, meter=(4, 4, None), key=0)
        assert any(ev['length'] == Fraction(1, 3) for ev in parsed['voices']['P1']['bars'][0]['pitched_events'])
        return '(3 triplet'

    def t1_f4_triplet_2note_and_1note() -> str:
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None),
             'notes': [
                 _note(Fraction(0), Fraction(2, 3), 1, 'G', 4),
                 _note(Fraction(2, 3), Fraction(1, 3), 1, 'A', 4),
                 _note(Fraction(1), Fraction(3), 1, 'G', 4),
             ]},
            {'clef': 'G', 'key': 0, 'time': (4, 4, None),
             'notes': [
                 _note(Fraction(0), Fraction(1, 3), 1, 'B', 4),
                 _note(Fraction(1, 3), Fraction(1), 1, 'C', 5),
                 _note(Fraction(4, 3), Fraction(2, 3), 1, 'D', 5),
                 _note(Fraction(2), Fraction(2), 1, 'G', 4),
             ]},
        ]]
        abc, parsed = validate_parts_abc(parts, title='Partial Triplets', use_external=use_external)
        assert '(3:2:2GA/2' in abc and '(3:2:1B/2' in abc, f'unexpected triplets:\n{abc}'
        _assert_parsed(parsed, voices=1, bars=2, min_notes=7, meter=(4, 4, None), key=0)
        return '(3:2:2 and (3:2:1'

    def t1_f4_repeats_forward_backward() -> str:
        xml = _mxml_simple_melody(fifths=0, time_sig=(4, 4, None), title='Repeats', repeat=True)
        png = render_musicxml_to_png(xml, 'Leipzig', t1_dir / 'repeats.png')
        out = t1_dir / 'f4_repeats'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'repeats.abc').read_text(encoding='utf-8')
        assert '|:' in abc and ':|' in abc, f'missing repeats:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'repeats.abc', out / 'repeats.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        bars = parsed['voices']['P1']['bars']
        assert bars[0]['repeat_forward'] and bars[1]['repeat_backward']
        return '|: and :|'

    def t1_f4_grace_notes_and_bar_accidental() -> str:
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None),
             'graces': [{'onset': Fraction(0), 'voice': 1, 'step': 'F', 'alter': 1, 'octave': 4, 'x': 10.0}],
             'notes': [
                 _note(Fraction(0), Fraction(2), 1, 'G', 4),
                 _note(Fraction(2), Fraction(2), 1, 'F', 4, alter=1),
             ]},
        ]]
        abc, parsed = validate_parts_abc(parts, title='Grace Bar Acc', use_external=use_external)
        assert '{/^F}G2 F2' in abc
        assert parsed['voices']['P1']['bars'][0]['pitched_events'][1]['notes'][0]['alter'] == 1
        _assert_parsed(parsed, voices=1, bars=1, min_notes=2, meter=(4, 4, None), key=0)
        return '{/^F}G2 propagates alter'

    def t1_f4_final_barline_marker() -> str:
        out = t1_dir / 'f4_final'
        p = run_cli(['read', str(p1_png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'p1.abc').read_text(encoding='utf-8')
        assert abc.strip().endswith('|]')
        parsed, _, _ = validate_abc_outputs(
            out / 'p1.abc', out / 'p1.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=1)
        return 'ends with |]'

    for name, fn in (
        ('t1_f4_triplet_3note', t1_f4_triplet_3note),
        ('t1_f4_triplet_2note_and_1note', t1_f4_triplet_2note_and_1note),
        ('t1_f4_repeats_forward_backward', t1_f4_repeats_forward_backward),
        ('t1_f4_grace_notes_and_bar_accidental', t1_f4_grace_notes_and_bar_accidental),
        ('t1_f4_final_barline_marker', t1_f4_final_barline_marker),
    ):
        stats.record(1, 'F4', name, fn)

    # ---- F5: Multi-Voice Part Splitting & Grouping (6 cases) ----
    def t1_f5_unison_1staff() -> str:
        out = t1_dir / 'f5_unison'
        p = run_cli(['read', str(p1_png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'p1.abc').read_text(encoding='utf-8')
        assert '%%score' not in abc and 'V:P1 ' in abc
        parsed, _, _ = validate_abc_outputs(
            out / 'p1.abc', out / 'p1.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=1)
        return 'single P1'

    def t1_f5_sa_1staff_2voice() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('C', 5, 8, 'half', stem='up', voice=1, staff=1)
            + _n('B', 4, 8, 'half', stem='up', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 8, 'half', stem='down', voice=2, staff=1)
            + _n('D', 4, 8, 'half', stem='down', voice=2, staff=1),
            _n('C', 5, 16, 'whole', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 16, 'whole', voice=2, staff=1),
        ]
        png = render_musicxml_to_png(_wrap(m, 'SA 1-staff'), 'Leipzig', t1_dir / 'sa1.png')
        out = t1_dir / 'f5_sa1'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'sa1.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'sa1.abc', out / 'sa1.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=2, bars=2, min_notes=6, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2)',
        )
        return '%%score (P1V1 P1V2)'

    def t1_f5_satb_2staff_4voice() -> str:
        out = t1_dir / 'f5_satb'
        p = run_cli(['read', str(satb_png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'satb.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'satb.abc', out / 'satb.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=24, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return '(P1V1 P1V2) (P2V1 P2V2)'

    def t1_f5_3staff_sa_t_b() -> str:
        b_s3 = (
            _n('C', 5, 8, 'half', stem='up', voice=1, staff=1)
            + _n('B', 4, 8, 'half', stem='up', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 8, 'half', stem='down', voice=2, staff=1)
            + _n('D', 4, 8, 'half', stem='down', voice=2, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('G', 3, 8, 'half', stem='up', voice=5, staff=2)
            + _n('G', 3, 8, 'half', stem='up', voice=5, staff=2)
            + '<backup><duration>16</duration></backup>'
            + _n('C', 3, 8, 'half', stem='down', voice=6, staff=3)
            + _n('G', 2, 8, 'half', stem='down', voice=6, staff=3)
        )
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=3, clefs=[(1, 'G', 2), (2, 'G', 2, -1), (3, 'F', 4)])
            + b_s3,
            b_s3,
        ]
        png = render_musicxml_to_png(_wrap(m, '3-Staff'), 'Leipzig', t1_dir / 's3.png')
        out = t1_dir / 'f5_s3'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 's3.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 's3.abc', out / 's3.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=16, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2) P2 P3',
        )
        return '(P1V1 P1V2) P2 P3'

    def t1_f5_4staff_s_a_t_b() -> str:
        b_s4 = (
            _n('C', 5, 16, 'whole', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 16, 'whole', voice=2, staff=2)
            + '<backup><duration>16</duration></backup>'
            + _n('G', 3, 16, 'whole', voice=5, staff=3)
            + '<backup><duration>16</duration></backup>'
            + _n('C', 3, 16, 'whole', voice=6, staff=4)
        )
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=4,
                   clefs=[(1, 'G', 2), (2, 'G', 2), (3, 'G', 2, -1), (4, 'F', 4)])
            + b_s4,
            b_s4,
        ]
        png = render_musicxml_to_png(_wrap(m, '4-Staff'), 'Leipzig', t1_dir / 's4.png')
        out = t1_dir / 'f5_s4'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 's4.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 's4.abc', out / 's4.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=8, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score P1 P2 P3 P4',
        )
        return '%%score P1 P2 P3 P4'

    def t1_f5_2staff_melody_ison() -> str:
        out = t1_dir / 'f5_drawn2'
        p = run_cli(['read', str(drawn_png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'drawn.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'drawn.abc', out / 'drawn.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=2, bars=3, meter=None, key=0, abc_text=abc, score_line='%%score P1 P2')
        for v in parsed['voices'].values():
            assert [b['duration'] for b in v['bars']] == [Fraction(4), Fraction(9, 2), Fraction(1)]
        return '%%score P1 P2'

    for name, fn in (
        ('t1_f5_unison_1staff', t1_f5_unison_1staff),
        ('t1_f5_sa_1staff_2voice', t1_f5_sa_1staff_2voice),
        ('t1_f5_satb_2staff_4voice', t1_f5_satb_2staff_4voice),
        ('t1_f5_3staff_sa_t_b', t1_f5_3staff_sa_t_b),
        ('t1_f5_4staff_s_a_t_b', t1_f5_4staff_s_a_t_b),
        ('t1_f5_2staff_melody_ison', t1_f5_2staff_melody_ison),
    ):
        stats.record(1, 'F5', name, fn)

    # ---- F6: Multi-Verse OCR & w: Lyrics (5 cases) ----
    def t1_f6_tesseract_1verse() -> str:
        xml = _mxml_simple_melody(fifths=0, time_sig=(4, 4, None), title='V1',
                                  lyrics=[['Lord'], ['have'], ['mer'], ['cy']])
        png = render_musicxml_to_png(xml, 'Leipzig', t1_dir / 'v1.png')
        out = t1_dir / 'f6_v1'
        p = run_cli(['read', str(png), '--out', str(out), '--tesseract', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'v1.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines in (['w: Lord have | mer cy'], ['w: Lord have | mer- cy']), f'unexpected 1-verse w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'v1.abc', out / 'v1.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        return '1 verse w:'

    def t1_f6_tesseract_2verse() -> str:
        out = t1_dir / 'f6_v2'
        p = run_cli(['read', str(satb_png), '--out', str(out), '--tesseract', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'satb.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines == [
            'w: Lord _ God | _ have now',
            'w: Save _ us | _ all here',
        ], f'unexpected 2-verse w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'satb.abc', out / 'satb.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=24, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return '2 verses w:'

    def t1_f6_tesseract_3verse() -> str:
        xml = _mxml_simple_melody(
            fifths=1, time_sig=(4, 4, None), title='V3',
            lyrics=[['Praise', 'Sing', 'Bless'], ['the', 'to', 'our'], ['Lord', 'God', 'King'], ['now', 'all', 'here']],
        )
        png = render_musicxml_to_png(xml, 'Leipzig', t1_dir / 'v3.png')
        out = t1_dir / 'f6_v3'
        p = run_cli(['read', str(png), '--out', str(out), '--tesseract', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'v3.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines == [
            'w: Praise the | Lord now',
            'w: Sing to | God all',
            'w: Bless our | King here',
        ], f'unexpected 3-verse w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'v3.abc', out / 'v3.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=1)
        return '3 verses w:'

    def t1_f6_hyphen_and_melisma_ocr() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _mv_note('G', 4, 4, 'quarter', ['mer'], syllabics=['begin'], stem='up')
            + _mv_note('A', 4, 4, 'quarter', ['cy'], syllabics=['end'], stem='up')
            + _mv_note('B', 4, 4, 'quarter', ['Lord'], stem='down', slur='start')
            + _mv_note('G', 4, 4, 'quarter', None, stem='up', slur='stop'),
            _mv_note('A', 4, 8, 'half', ['now'], stem='up')
            + _mv_note('G', 4, 8, 'half', ['all'], stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Melisma'), 'Leipzig', t1_dir / 'melisma.png')
        out = t1_dir / 'f6_melisma'
        p = run_cli(['read', str(png), '--out', str(out), '--tesseract', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'melisma.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert len(w_lines) == 1, f'expected 1 w: line, got {w_lines}\n{abc}'
        w_tok_strs = w_lines[0][3:].split()
        assert '_' in w_tok_strs, f'missing melisma "_" in w: tokens: {w_lines}\n{abc}'
        assert 'mer-' in w_tok_strs and 'cy' in w_tok_strs, f'missing hyphenated mer-/cy: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'melisma.abc', out / 'melisma.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=6, meter=(4, 4, None), key=0)
        w_toks = [tok for b in parsed['voices']['P1']['bars'] for wl in b['w_lines'] for tok in wl]
        assert ('_', False) in w_toks and ('mer', True) in w_toks and ('cy', False) in w_toks, w_toks
        return 'slur melisma _ + mer-/cy'

    def t1_f6_multipage_hymn_tesseract() -> str:
        x1 = _mxml_simple_melody(fifths=0, time_sig=(4, 4, None), title='MP1',
                                 lyrics=[['Glo', 'Sing'], ['ry', 'now'], ['to', 'to'], ['God', 'Him']])
        x2 = _mxml_simple_melody(fifths=0, time_sig=(4, 4, None), title='MP2',
                                 lyrics=[['for', 'both'], ['ev', 'now'], ['er', 'and'], ['more', 'aye']])
        pdf_2p = render_musicxml_pages_to_pdf([x1, x2], t1_dir / 'mp_lyrics.pdf')
        out = t1_dir / 'f6_mp'
        p = run_cli(['hymn', str(pdf_2p), '--out', str(out), '--tesseract', '--abc', '--name', 'MP_Lyrics'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'MP_Lyrics.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines in (
            [
                'w: Glo ry | to God | for ev | er more',
                'w: Sing now | to Him | both now | and aye',
            ],
            [
                'w: Glo- ry | to God | for ev- | er more',
                'w: Sing now | to Him | both now | and aye',
            ],
        ), f'unexpected multipage w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'MP_Lyrics.abc', out / 'MP_Lyrics.musicxml', out / 'MP_Lyrics.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=4, min_notes=8, meter=(4, 4, None), key=0)
        return '2p PDF multi-verse'

    for name, fn in (
        ('t1_f6_tesseract_1verse', t1_f6_tesseract_1verse),
        ('t1_f6_tesseract_2verse', t1_f6_tesseract_2verse),
        ('t1_f6_tesseract_3verse', t1_f6_tesseract_3verse),
        ('t1_f6_hyphen_and_melisma_ocr', t1_f6_hyphen_and_melisma_ocr),
        ('t1_f6_multipage_hymn_tesseract', t1_f6_multipage_hymn_tesseract),
    ):
        stats.record(1, 'F6', name, fn)

    # ---- F7: Offline Local Model Control (--headnet off vs default, zero PyTorch) (5 cases) ----
    def t1_f7_zero_torch_runtime() -> str:
        code = (
            "import sys; "
            "assert 'torch' not in sys.modules; "
            "from scorereader.cli import main; "
            "rc = main(['read', " + repr(str(drawn_png)) + ", '--out', " + repr(str(t1_dir / 'f7_notorch')) + ", '--abc']); "
            "assert rc == 0 and 'torch' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            cwd=str(ROOT), capture_output=True, text=True,
            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'),
            check=False,
        )
        assert proc.returncode == 0, f'torch leak or error:\n{proc.stderr}\n{proc.stdout}'
        return 'zero torch imported'

    def t1_f7_models_and_marking_templates() -> str:
        files = {p.stem: p for p in (ROOT / 'scorereader').glob('*.npz')}
        # The original 2 MiB budget covered these four classifiers.
        original = {'stemnet', 'symnet', 'accnet', 'timenet'}
        models = {'handdet', 'notenet', 'notenet_v13', 'notenet_xl', 'tienet', 'tienet_v4',
                  'symnet_hand', 'lyricnet', 'byznet', 'signature_net'}
        templates = {
            'dynamic_templates': {'p', 'mf', 'ff', 'sfz', 'cresc.', 'dim.'},
            'ornament_templates': {'trill-mark', 'mordent', 'turn', 'coda', 'segno'},
        }
        expected = original | models | set(templates)
        assert set(files) == expected, f'Missing {expected - files.keys()}. Unexpected {files.keys() - expected}.'
        size = sum(files[name].stat().st_size for name in original)
        assert size < 2_097_152, f'Original classifiers total {size} bytes. Limit is 2 MiB.'
        for name, signs in templates.items():
            with np.load(files[name], allow_pickle=False) as data:
                names = data['names']
                assert signs <= set(names), f'{name} lacks {signs - set(names)}.'
                assert len(names) == len(data['ratios']) == len(data['features']), name
        total = sum(path.stat().st_size for path in files.values())
        return f'Original classifiers {size} B. All {len(files)} model and template files total {total} B.'

    def t1_f7_cli_headnet_off_drawn() -> str:
        out = t1_dir / 'f7_drawn_off'
        p = run_cli(['read', str(drawn_png), '--out', str(out), '--headnet', 'off', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'drawn.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'drawn.abc', out / 'drawn.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=2, bars=3, meter=None, key=0, abc_text=abc, score_line='%%score P1 P2')
        for v in parsed['voices'].values():
            assert [b['duration'] for b in v['bars']] == [Fraction(4), Fraction(9, 2), Fraction(1)]
        return '--headnet off drawn'

    def t1_f7_env_headnet_off_satb() -> str:
        out = t1_dir / 'f7_satb_off'
        p = run_cli(['read', str(satb_png), '--out', str(out), '--abc'], env_overrides={'SCOREREADER_HEADNET': 'off'})
        assert p.returncode == 0, p.stderr
        abc = (out / 'satb.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'satb.abc', out / 'satb.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=24, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return 'SCOREREADER_HEADNET=off SATB'

    def t1_f7_hymn_headnet_off_pdf() -> str:
        out = t1_dir / 'f7_hymn_off'
        p = run_cli(['hymn', str(pdf_3p), '--out', str(out), '--headnet', 'off', '--abc', '--name', 'OffPdf'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / 'OffPdf.abc', out / 'OffPdf.musicxml', out / 'OffPdf.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=6, min_notes=12, meter=(4, 4, None), key=1)
        return 'hymn --headnet off 3p PDF'

    for name, fn in (
        ('t1_f7_zero_torch_runtime', t1_f7_zero_torch_runtime),
        ('t1_f7_models_and_marking_templates', t1_f7_models_and_marking_templates),
        ('t1_f7_cli_headnet_off_drawn', t1_f7_cli_headnet_off_drawn),
        ('t1_f7_env_headnet_off_satb', t1_f7_env_headnet_off_satb),
        ('t1_f7_hymn_headnet_off_pdf', t1_f7_hymn_headnet_off_pdf),
    ):
        stats.record(1, 'F7', name, fn)

    # ---- F8: Scan Degradation Resilience (5 cases) ----
    def _check_font_cli(font: str) -> str:
        png = render_musicxml_to_png(_mxml_satb_hymn(f'Font {font}', verses=0), font, t1_dir / f'font_{font}.png')
        out = t1_dir / f'f8_font_{font}'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / f'font_{font}.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / f'font_{font}.abc', out / f'font_{font}.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=24, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return f'font={font}'

    def t1_f8_degraded_mild_scan_png() -> str:
        clean = cv2.imread(str(satb_png), cv2.IMREAD_GRAYSCALE)
        deg_png = t1_dir / 'satb_mild_deg.png'
        cv2.imwrite(str(deg_png), degrade_mild_scan(clean, seed=42))
        out = t1_dir / 'f8_mild_deg'
        p = run_cli(['read', str(deg_png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'satb_mild_deg.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'satb_mild_deg.abc', out / 'satb_mild_deg.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=2, min_notes=24, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return 'mild scan degraded'

    def t1_f8_degraded_photocopy_pdf() -> str:
        pdf_deg = render_musicxml_pages_to_pdf(
            [_mxml_satb_hymn('Photo1', verses=0), _mxml_satb_hymn('Photo2', verses=0)],
            t1_dir / 'photo_deg.pdf',
            degrade_fn=degrade_photocopy,
            seed=77,
        )
        out = t1_dir / 'f8_photo_pdf'
        p = run_cli(['hymn', str(pdf_deg), '--out', str(out), '--abc', '--name', 'PhotoHymn'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'PhotoHymn.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'PhotoHymn.abc', out / 'PhotoHymn.musicxml', out / 'PhotoHymn.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=4, min_notes=48, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return 'photocopy 2p PDF'

    stats.record(1, 'F8', 't1_f8_font_Bravura', lambda: _check_font_cli('Bravura'))
    stats.record(1, 'F8', 't1_f8_font_Petaluma', lambda: _check_font_cli('Petaluma'))
    stats.record(1, 'F8', 't1_f8_font_Leland', lambda: _check_font_cli('Leland'))
    stats.record(1, 'F8', 't1_f8_degraded_mild_scan_png', t1_f8_degraded_mild_scan_png)
    stats.record(1, 'F8', 't1_f8_degraded_photocopy_pdf', t1_f8_degraded_photocopy_pdf)


# ---------------------------------------------------------------------------
# Tier 2 — Boundary & Corner Cases (>=35 boundary + negative CLI checks)
# ---------------------------------------------------------------------------

def run_tier2(stats: RunnerStats, use_external: bool, tmp_dir: Path) -> None:
    print('\n=== Tier 2: Boundary & Corner Cases ===', flush=True)
    t2_dir = tmp_dir / 'tier2'
    t2_dir.mkdir(parents=True, exist_ok=True)

    blank_png = make_blank_png(t2_dir / 'blank.png', text='No Music Here')
    sample_xml = _mxml_simple_melody(fifths=0, time_sig=(4, 4, None), title='Sample')
    sample_png = render_musicxml_to_png(sample_xml, 'Leipzig', t2_dir / 'sample.png')
    sample_pdf = render_musicxml_pages_to_pdf([sample_xml], t2_dir / 'sample.pdf')

    # ---- F1 CLI Boundaries & Negative Exit Codes (7 cases) ----
    def t2_f1_blank_png_read_exit1() -> str:
        out = t2_dir / 'neg_blank_read'
        p = run_cli(['read', str(blank_png), '--out', str(out), '--abc'])
        assert p.returncode == 1, f'expected 1, got {p.returncode}'
        assert not (out / 'blank.abc').exists()
        return 'exit 1, no .abc'

    def t2_f1_blank_png_hymn_exit1() -> str:
        out = t2_dir / 'neg_blank_hymn'
        p = run_cli(['hymn', str(blank_png), '--out', str(out), '--abc'])
        assert p.returncode == 1, f'expected 1, got {p.returncode}'
        assert not (out / 'blank.abc').exists()
        return 'exit 1, no .abc'

    def t2_f1_missing_file_read_exit2() -> str:
        p = run_cli(['read', str(t2_dir / 'does_not_exist.png'), '--out', str(t2_dir / 'neg_miss_r'), '--abc'])
        assert p.returncode == 2, f'expected 2, got {p.returncode}'
        p_pdf = run_cli(['read', str(t2_dir / 'does_not_exist.pdf'), '--out', str(t2_dir / 'neg_miss_r_pdf'), '--abc'])
        assert p_pdf.returncode == 2, f'expected 2 for missing pdf, got {p_pdf.returncode}'
        return 'png->exit 2, pdf->exit 2'

    def t2_f1_missing_file_hymn_exit2() -> str:
        p_png = run_cli(['hymn', str(t2_dir / 'does_not_exist.png'), '--out', str(t2_dir / 'neg_miss_h_png'), '--abc'])
        assert p_png.returncode == 2, f'expected 2 for missing png, got {p_png.returncode}'
        p_pdf = run_cli(['hymn', str(t2_dir / 'does_not_exist.pdf'), '--out', str(t2_dir / 'neg_miss_h_pdf'), '--abc'])
        assert p_pdf.returncode == 2, f'expected 2 for missing pdf, got {p_pdf.returncode}'
        return 'png->exit 2, pdf->exit 2'

    def t2_f1_multi_source_read_exit2() -> str:
        p = run_cli(['read', str(sample_png), str(blank_png), '--out', str(t2_dir / 'neg_multi'), '--abc'])
        assert p.returncode == 2, f'expected 2, got {p.returncode}'
        return 'argparse exit 2'

    def t2_f1_special_percent_title_escaping() -> str:
        out = t2_dir / 'pct_title'
        p = run_cli(['read', str(sample_png), '--out', str(out), '--name', 'Hymn 50% & 100%', '--abc'])
        assert p.returncode == 0, p.stderr
        abc_path = out / 'Hymn 50% & 100%.abc'
        abc_text = abc_path.read_text(encoding='utf-8')
        assert 'T:Hymn 50\\% & 100\\%' in abc_text, f'bad % escape:\n{abc_text}'
        parsed, _, _ = validate_abc_outputs(
            abc_path, out / 'Hymn 50% & 100%.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        return '50% -> 50\\%'

    def t2_f1_out_of_range_page_exit2() -> str:
        p = run_cli(['read', str(sample_pdf), '--page', '99', '--out', str(t2_dir / 'neg_p99'), '--abc'])
        assert p.returncode == 2, f'expected 2, got {p.returncode}'
        return 'exit 2'

    for name, fn in (
        ('t2_f1_blank_png_read_exit1', t2_f1_blank_png_read_exit1),
        ('t2_f1_blank_png_hymn_exit1', t2_f1_blank_png_hymn_exit1),
        ('t2_f1_missing_file_read_exit2', t2_f1_missing_file_read_exit2),
        ('t2_f1_missing_file_hymn_exit2', t2_f1_missing_file_hymn_exit2),
        ('t2_f1_multi_source_read_exit2', t2_f1_multi_source_read_exit2),
        ('t2_f1_special_percent_title_escaping', t2_f1_special_percent_title_escaping),
        ('t2_f1_out_of_range_page_exit2', t2_f1_out_of_range_page_exit2),
    ):
        stats.record(2, 'F1', name, fn)

    # ---- F2: Clefs, Keys & Meters Boundaries (7 cases: 6 live CLI + 1 abc_export-only) ----
    def t2_f2_meter_none_unmetered() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=None, staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 4, 'quarter', stem='up') + _n('A', 4, 8, 'half', stem='up'),
            _n('G', 4, 16, 'whole'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Unmetered'), 'Leipzig', t2_dir / 'f2_none.png')
        out = t2_dir / 'f2_none_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f2_none.abc').read_text(encoding='utf-8')
        assert 'M:none\n' in abc, f'missing M:none:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f2_none.abc', out / 'f2_none.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=3, meter=None, key=0)
        return 'M:none CLI'

    def t2_f2_meter_common_and_9_8() -> str:
        xml_c = _mxml_satb_hymn('CommonTime', verses=0, fifths=0).replace(
            '<time><beats>4</beats><beat-type>4</beat-type></time>',
            '<time symbol="common"><beats>4</beats><beat-type>4</beat-type></time>',
        )
        png_c = render_musicxml_to_png(xml_c, 'Leipzig', t2_dir / 'f2_mc.png')
        out_c = t2_dir / 'f2_mc_out'
        p_c = run_cli(['read', str(png_c), '--out', str(out_c), '--abc'])
        assert p_c.returncode == 0, p_c.stderr
        abc_c = (out_c / 'f2_mc.abc').read_text(encoding='utf-8')
        assert 'M:C\n' in abc_c, f'missing M:C:\n{abc_c}'
        parsed_c, _, _ = validate_abc_outputs(
            out_c / 'f2_mc.abc', out_c / 'f2_mc.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed_c, voices=4, bars=2, min_notes=24, meter=(4, 4, 'common'), key=0,
            abc_text=abc_c, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )

        xml_98 = _mxml_simple_melody(fifths=1, time_sig=(9, 8, None), title='NineEight')
        png_98 = render_musicxml_to_png(xml_98, 'Leipzig', t2_dir / 'f2_m98.png')
        out_98 = t2_dir / 'f2_m98_out'
        p_98 = run_cli(['read', str(png_98), '--out', str(out_98), '--abc'])
        assert p_98.returncode == 0, p_98.stderr
        abc_98 = (out_98 / 'f2_m98.abc').read_text(encoding='utf-8')
        assert 'M:9/8\n' in abc_98, f'missing M:9/8:\n{abc_98}'
        parsed_98, _, _ = validate_abc_outputs(
            out_98 / 'f2_m98.abc', out_98 / 'f2_m98.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed_98, voices=1, bars=2, min_notes=6, meter=(9, 8, None), key=1)
        return 'M:C and M:9/8 CLI'

    def t2_f2_midscore_meter_change_cross_voice() -> str:
        s2_p1 = _mxml_satb_hymn('MeterSync1', verses=0, fifths=0)
        s2_p2 = _wrap([
            _attrs(divisions=4, fifths=0, time_sig=(3, 4, None), staves=2, clefs=[(1, 'G', 2), (2, 'F', 4)])
            + _n('A', 4, 8, 'half', stem='up', voice=1, staff=1)
            + _n('G', 4, 4, 'quarter', stem='up', voice=1, staff=1)
            + '<backup><duration>12</duration></backup>'
            + _n('D', 3, 8, 'half', stem='down', voice=5, staff=2)
            + _n('C', 3, 4, 'quarter', stem='down', voice=5, staff=2),
            _n('G', 4, 12, 'half', dot=True, stem='up', voice=1, staff=1)
            + '<backup><duration>12</duration></backup>'
            + _n('C', 3, 12, 'half', dot=True, stem='down', voice=5, staff=2),
        ], 'MeterSync2')
        pdf_ms = render_musicxml_pages_to_pdf([s2_p1, s2_p2], t2_dir / 'f2_meter_sync.pdf')
        out = t2_dir / 'f2_meter_sync_out'
        p = run_cli(['hymn', str(pdf_ms), '--out', str(out), '--abc', '--name', 'MeterSync'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'MeterSync.abc').read_text(encoding='utf-8')
        assert abc.count('[M:3/4]') == 4, f'expected 4 synced [M:3/4]:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'MeterSync.abc', out / 'MeterSync.musicxml', out / 'MeterSync.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=4, min_notes=16, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        for v in parsed['voices'].values():
            assert v['bars'][2]['time'] == (3, 4, None)
        return 'synced [M:3/4] CLI'

    def t2_f2_midscore_clef_bass_cli() -> str:
        kx1 = _mxml_simple_melody(fifths=-2, time_sig=(4, 4, None), clef=(1, 'G', 2), title='ClefG')
        kx2 = _mxml_simple_melody(fifths=-2, time_sig=(4, 4, None), clef=(1, 'F', 4), title='ClefF')
        pdf_kc = render_musicxml_pages_to_pdf([kx1, kx2], t2_dir / 'f2_clef_chg.pdf')
        out = t2_dir / 'f2_clef_chg_out'
        p = run_cli(['hymn', str(pdf_kc), '--out', str(out), '--abc', '--name', 'ClefChg'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'ClefChg.abc').read_text(encoding='utf-8')
        assert '[K:clef=bass]' in abc, f'missing [K:clef=bass]:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'ClefChg.abc', out / 'ClefChg.musicxml', out / 'ClefChg.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=4, min_notes=8, meter=(4, 4, None), key=-2)
        bars = parsed['voices']['P1']['bars']
        assert bars[0]['clef'] == 'G' and bars[2]['clef'] == 'F'
        return '[K:clef=bass] CLI'

    def t2_f2_midscore_key_and_alto_clef() -> str:
        # abc_export-only: scorereader/signs.py has no C-clef reader and hymn votes one global key
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 4)]},
            {'clef': 'C', 'key': -2, 'time': (4, 4, None), 'notes': [_note(Fraction(0), Fraction(4), 1, 'B', 3, alter=-1)]},
            {'clef': 'F', 'key': 2, 'time': (4, 4, None), 'notes': [_note(Fraction(0), Fraction(4), 1, 'F', 3, alter=1)]},
        ]]
        abc, _ = validate_parts_abc(parts, title='KeyClefChange', use_external=use_external)
        assert '[K:Bb]' in abc and '[K:clef=alto]' in abc and '[K:D]' in abc and '[K:clef=bass]' in abc
        return '[K:Bb]/[K:D]/alto'

    def t2_f2_extreme_keys_minus7_plus7() -> str:
        for fifths, kname, slug in ((-7, 'Cb', 'cb'), (7, 'C#', 'cs')):
            xml = _mxml_simple_melody(fifths=fifths, time_sig=(4, 4, None), title=f'Key_{slug}')
            png = render_musicxml_to_png(xml, 'Leipzig', t2_dir / f'f2_{slug}.png')
            out = t2_dir / f'f2_{slug}_out'
            p = run_cli(['read', str(png), '--out', str(out), '--abc'])
            assert p.returncode == 0, p.stderr
            abc = (out / f'f2_{slug}.abc').read_text(encoding='utf-8')
            assert f'K:{kname}' in abc, f'missing K:{kname}:\n{abc}'
            parsed, _, _ = validate_abc_outputs(
                out / f'f2_{slug}.abc', out / f'f2_{slug}.musicxml', use_external=use_external, force_strict=True,
            )
            _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=fifths)
        return 'Cb (-7) & C# (+7) CLI'

    def t2_f2_meter_3_2_and_2_2() -> str:
        for ts, slug in (((3, 2, None), '32'), ((2, 2, None), '22')):
            xml = _mxml_simple_melody(fifths=0, time_sig=ts, title=f'M_{slug}')
            png = render_musicxml_to_png(xml, 'Leipzig', t2_dir / f'f2_m{slug}.png')
            out = t2_dir / f'f2_m{slug}_out'
            p = run_cli(['read', str(png), '--out', str(out), '--abc'])
            assert p.returncode == 0, p.stderr
            parsed, _, _ = validate_abc_outputs(
                out / f'f2_m{slug}.abc', out / f'f2_m{slug}.musicxml', use_external=use_external, force_strict=True,
            )
            _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=ts, key=0)
        return '3/2 & 2/2 CLI'

    for name, fn in (
        ('t2_f2_meter_none_unmetered', t2_f2_meter_none_unmetered),
        ('t2_f2_meter_common_and_9_8', t2_f2_meter_common_and_9_8),
        ('t2_f2_midscore_meter_change_cross_voice', t2_f2_midscore_meter_change_cross_voice),
        ('t2_f2_midscore_clef_bass_cli', t2_f2_midscore_clef_bass_cli),
        ('t2_f2_midscore_key_and_alto_clef', t2_f2_midscore_key_and_alto_clef),
        ('t2_f2_extreme_keys_minus7_plus7', t2_f2_extreme_keys_minus7_plus7),
        ('t2_f2_meter_3_2_and_2_2', t2_f2_meter_3_2_and_2_2),
    ):
        stats.record(2, 'F2', name, fn)

    # ---- F3: Ties, Slurs, Chords, Rests, Fermatas Boundaries (7 cases: 5 live CLI + 2 abc_export-only) ----
    def t2_f3_pickup_anacrusis_and_trailing_incomplete() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 4, 'quarter', stem='up'),
            _n('A', 4, 16, 'whole'),
            _n('G', 4, 12, 'half', dot=True),
        ]
        png = render_musicxml_to_png(_wrap(m, 'Pickup'), 'Leipzig', t2_dir / 'f3_pickup.png')
        out = t2_dir / 'f3_pickup_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / 'f3_pickup.abc', out / 'f3_pickup.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=3, min_notes=3, meter=(4, 4, None), key=0)
        durs = [b['duration'] for b in parsed['voices']['P1']['bars']]
        assert durs == [Fraction(1), Fraction(4), Fraction(3)], f'unexpected pickup durations: {durs}'
        return 'pickup=1, end=3 CLI'

    def t2_f3_incomplete_voice_padding() -> str:
        p1 = _wrap([
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('C', 5, 8, 'half', stem='up', voice=1, staff=1)
            + _n('B', 4, 8, 'half', stem='up', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 8, 'half', stem='down', voice=2, staff=1)
            + _n('D', 4, 8, 'half', stem='down', voice=2, staff=1),
            _n('C', 5, 16, 'whole', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 16, 'whole', voice=2, staff=1),
        ], 'Inc1')
        p2 = _mxml_simple_melody(fifths=0, time_sig=(4, 4, None), title='Inc2')
        pdf_inc = render_musicxml_pages_to_pdf([p1, p2], t2_dir / 'f3_inc.pdf')
        out = t2_dir / 'f3_inc_out'
        p = run_cli(['hymn', str(pdf_inc), '--out', str(out), '--abc', '--name', 'IncPad'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'IncPad.abc').read_text(encoding='utf-8')
        assert 'z4' in abc, f'missing padded z4:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'IncPad.abc', out / 'IncPad.musicxml', out / 'IncPad.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=2, bars=4, min_notes=10, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2)',
        )
        assert parsed['voices']['P1V2']['bars'][2]['duration'] == Fraction(4)
        assert all(ev['rest'] for ev in parsed['voices']['P1V2']['bars'][2]['events'])
        return 'short voice padded z4 CLI'

    def t2_f3_chord_fermata_cli() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _mv_note('C', 4, 8, 'half', stem='up', fermata=True)
            + _n('E', 4, 8, 'half', stem='up', chord=True)
            + _n('G', 4, 8, 'half', stem='up'),
            _n('G', 4, 16, 'whole'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'ChordFerm'), 'Leipzig', t2_dir / 'f3_cferm.png')
        out = t2_dir / 'f3_cferm_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f3_cferm.abc').read_text(encoding='utf-8')
        assert '!fermata![CE]2' in abc, f'missing !fermata![CE]2:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f3_cferm.abc', out / 'f3_cferm.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        ev0 = parsed['voices']['P1']['bars'][0]['pitched_events'][0]
        assert ev0['fermata'] and len(ev0['notes']) == 2
        return '!fermata![CE]2 CLI'

    def t2_f3_tied_accidental_across_barline() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 8, 'half', stem='up')
            + _n('F', 4, 8, 'half', alter=1, acc='sharp', stem='up', tie='start'),
            _n('F', 4, 8, 'half', alter=1, stem='up', tie='stop')
            + _n('F', 4, 4, 'quarter', alter=1, acc='sharp', stem='up')
            + _n('F', 4, 4, 'quarter', acc='natural', stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'TieAcc'), 'Leipzig', t2_dir / 'f3_tieacc.png')
        out = t2_dir / 'f3_tieacc_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f3_tieacc.abc').read_text(encoding='utf-8')
        assert '^F2- | F2 ^F =F' in abc, f'bad tied accidental:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f3_tieacc.abc', out / 'f3_tieacc.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=5, meter=(4, 4, None), key=0)
        return '^F2- | F2 ^F =F CLI'

    def t2_f3_long_rest_split_cli() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(3, 2, None), staves=1, clefs=[(1, 'G', 2)])
            + _r(24, 'whole', measure=True),
            _n('G', 4, 8, 'half', stem='up') + _n('A', 4, 16, 'whole'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'LongRest'), 'Leipzig', t2_dir / 'f3_lrest.png')
        out = t2_dir / 'f3_lrest_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f3_lrest.abc').read_text(encoding='utf-8')
        assert 'z4 z2' in abc, f'missing z4 z2 split:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f3_lrest.abc', out / 'f3_lrest.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=2, meter=(3, 2, None), key=0)
        return 'z4 z2 split CLI'

    def t2_f3_unclosed_slur_before_tie_and_rest() -> str:
        # abc_export-only: MusicXML cannot encode an unclosed slur or a tie directly into a rest
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None),
             'notes': [_note(Fraction(0), Fraction(2), 1, 'G', 4, slur_start=True),
                       _note(Fraction(2), Fraction(2), 1, 'A', 4, tie_start=True)],
             'rests': []},
            {'clef': 'G', 'key': 0, 'time': (4, 4, None),
             'notes': [], 'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]},
        ]]
        abc, _ = validate_parts_abc(parts, title='SlurTieRest', use_external=use_external)
        assert '(G2 A2-)' in abc, f'bad slur-tie close:\n{abc}'
        return '(G2 A2-) before rest'

    def t2_f3_same_onset_note_rest_and_triplet_rest() -> str:
        # abc_export-only: defensive same-onset note+rest overlap & triplet rest splitting
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None),
             'notes': [
                 {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'rest': True},
                 _note(Fraction(0), Fraction(2), 1, 'C', 4, alter=-1, tie_start=True),
                 {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'rest': True, 'fermata': True},
             ]},
            {'clef': 'G', 'key': 0, 'time': (3, 2, None),
             'notes': [_note(Fraction(0), Fraction(1, 3), 1, 'G', 4),
                       _note(Fraction(1, 3), Fraction(1, 3), 1, 'A', 4),
                       _note(Fraction(2, 3), Fraction(1, 3), 1, 'B', 4)],
             'rests': [{'onset': Fraction(1), 'length': Fraction(5), 'voice': 1}]},
        ]]
        abc, _ = validate_parts_abc(parts, title='OverlapTripletRest', use_external=use_external)
        assert '_C2- !fermata!z2' in abc and 'z4 z' in abc, f'unexpected:\n{abc}'
        return '_C2- !fermata!z2 & z4 z'

    for name, fn in (
        ('t2_f3_pickup_anacrusis_and_trailing_incomplete', t2_f3_pickup_anacrusis_and_trailing_incomplete),
        ('t2_f3_incomplete_voice_padding', t2_f3_incomplete_voice_padding),
        ('t2_f3_chord_fermata_cli', t2_f3_chord_fermata_cli),
        ('t2_f3_tied_accidental_across_barline', t2_f3_tied_accidental_across_barline),
        ('t2_f3_long_rest_split_cli', t2_f3_long_rest_split_cli),
        ('t2_f3_unclosed_slur_before_tie_and_rest', t2_f3_unclosed_slur_before_tie_and_rest),
        ('t2_f3_same_onset_note_rest_and_triplet_rest', t2_f3_same_onset_note_rest_and_triplet_rest),
    ):
        stats.record(2, 'F3', name, fn)

    # ---- F4: Tuplets, Grace Notes & Repeats Boundaries (6 cases: 3 live CLI + 3 abc_export-only) ----
    def t2_f4_back_to_back_double_colon_repeat() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('G', 4, 8, 'half', stem='up') + _n('A', 4, 8, 'half', stem='up')
            + _barline('right', 'light-heavy', repeat='backward'),
            _barline('left', 'heavy-light', repeat='forward')
            + _n('B', 4, 8, 'half', stem='down') + _n('G', 4, 8, 'half', stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'DoubleColon'), 'Leipzig', t2_dir / 'f4_dcolon.png')
        out = t2_dir / 'f4_dcolon_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f4_dcolon.abc').read_text(encoding='utf-8')
        assert '::' in abc and ':| |:' not in abc, f'expected :: repeat:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f4_dcolon.abc', out / 'f4_dcolon.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        bars = parsed['voices']['P1']['bars']
        assert bars[0]['repeat_backward'] and bars[1]['repeat_forward']
        return ':: (no :| |:) CLI'

    def t2_f4_leading_repeat_bar0() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _barline('left', 'heavy-light', repeat='forward')
            + _n('G', 4, 8, 'half', stem='up') + _n('A', 4, 8, 'half', stem='up')
            + _barline('right', 'light-heavy', repeat='backward'),
            _n('G', 4, 16, 'whole'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'LeadTrailRep'), 'Leipzig', t2_dir / 'f4_leadrep.png')
        out = t2_dir / 'f4_leadrep_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f4_leadrep.abc').read_text(encoding='utf-8')
        assert '|: G2 A2 :|' in abc, f'unexpected leading repeat:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f4_leadrep.abc', out / 'f4_leadrep.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=3, meter=(4, 4, None), key=0)
        b0 = parsed['voices']['P1']['bars'][0]
        assert b0['repeat_forward'] and b0['repeat_backward']
        return '|: ... :| bar 0 CLI'

    def t2_f4_slurred_triplet_cli() -> str:
        m = [
            _attrs(divisions=6, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('B', 4, 2, 'eighth', stem='down', beam1='begin', slur='start', tuplet='start', time_mod=(3, 2))
            + _n('A', 4, 2, 'eighth', stem='down', beam1='continue', slur='stop', time_mod=(3, 2))
            + _n('B', 4, 2, 'eighth', stem='down', beam1='end', tuplet='stop', time_mod=(3, 2))
            + _n('G', 4, 6, 'quarter', stem='up')
            + _n('G', 4, 12, 'half', stem='up'),
            _n('G', 4, 24, 'whole'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'SlurTrip'), 'Leipzig', t2_dir / 'f4_slurtrip.png')
        out = t2_dir / 'f4_slurtrip_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f4_slurtrip.abc').read_text(encoding='utf-8')
        assert '((3B/2A/2)B/2' in abc, f'missing slurred triplet:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f4_slurtrip.abc', out / 'f4_slurtrip.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=6, meter=(4, 4, None), key=0)
        return '((3B/2A/2)B/2 CLI'

    def t2_f4_two_note_triplet_3_2_2() -> str:
        # abc_export-only: OMR triplets.py requires 3-note beamed brackets
        parts = [[{'clef': 'G', 'key': 0, 'time': (4, 4, None),
                   'notes': [_note(Fraction(0), Fraction(2, 3), 1, 'G', 4),
                             _note(Fraction(2, 3), Fraction(1, 3), 1, 'A', 4),
                             _note(Fraction(1), Fraction(3), 1, 'G', 4)]}]]
        abc, parsed = validate_parts_abc(parts, title='2NoteTrip', use_external=use_external)
        assert '(3:2:2GA/2' in abc and '(3:2:1' not in abc, f'unexpected:\n{abc}'
        _assert_parsed(parsed, voices=1, bars=1, min_notes=3, meter=(4, 4, None), key=0)
        return '(3:2:2GA/2'

    def t2_f4_line_break_repeat_split() -> str:
        # abc_export-only: explicit per-bar system index line-break formatting
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0, 'repeat_backward': True,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 4)]},
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 1, 'repeat_forward': True,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'A', 4)]},
        ]]
        abc, _ = validate_parts_abc(parts, title='LineBreakRepeat', use_external=use_external)
        assert ':|\n|: ' in abc
        return ':|\\n|: across systems'

    def t2_f4_grace_before_fermata_and_tuplet() -> str:
        # abc_export-only: grace-note + fermata + tuplet emission syntax
        parts = [[{'clef': 'G', 'key': 0, 'time': (4, 4, None),
                   'graces': [{'onset': Fraction(0), 'voice': 1, 'step': 'F', 'alter': 0, 'octave': 4, 'x': 10.0}],
                   'notes': [_note(Fraction(0), Fraction(1, 3), 1, 'G', 4, fermata=True),
                             _note(Fraction(1, 3), Fraction(1, 3), 1, 'A', 4),
                             _note(Fraction(2, 3), Fraction(1, 3), 1, 'B', 4),
                             _note(Fraction(1), Fraction(3), 1, 'C', 5)]}]]
        abc, _ = validate_parts_abc(parts, title='GraceFermTrip', use_external=use_external)
        assert '{/F}(3!fermata!G/2A/2B/2' in abc
        return '{/F}(3!fermata!G/2A/2B/2'

    for name, fn in (
        ('t2_f4_back_to_back_double_colon_repeat', t2_f4_back_to_back_double_colon_repeat),
        ('t2_f4_leading_repeat_bar0', t2_f4_leading_repeat_bar0),
        ('t2_f4_slurred_triplet_cli', t2_f4_slurred_triplet_cli),
        ('t2_f4_two_note_triplet_3_2_2', t2_f4_two_note_triplet_3_2_2),
        ('t2_f4_line_break_repeat_split', t2_f4_line_break_repeat_split),
        ('t2_f4_grace_before_fermata_and_tuplet', t2_f4_grace_before_fermata_and_tuplet),
    ):
        stats.record(2, 'F4', name, fn)

    # ---- F5: Multi-Voice & Structural Boundaries (5 cases: 2 live CLI + 3 abc_export-only) ----
    def t2_f5_empty_parts_minimal_header() -> str:
        # abc_export-only: empty parts=[] (CLI returns exit 1 on blank pages)
        abc = to_abc([], title='Empty Score')
        parsed = parse_abc(abc)
        assert parsed['voices'] == {} and parsed['header']['M'] is None
        return 'minimal header'

    def t2_f5_asymmetric_empty_parts() -> str:
        # abc_export-only: empty part list in multi-part input
        parts = [
            [{'clef': 'G', 'key': 0, 'time': (4, 4, None), 'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 4)]},
             {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'notes': [_note(Fraction(0), Fraction(4), 1, 'A', 4)]}],
            [],
        ]
        _, parsed = validate_parts_abc(parts, title='AsymEmpty', use_external=use_external)
        assert len(parsed['voices']['P2']['bars']) == 2
        return 'empty P2 padded to 2 bars'

    def t2_f5_voice2_only_bar_in_2voice_staff() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _n('C', 5, 8, 'half', stem='up', voice=1, staff=1)
            + _n('B', 4, 8, 'half', stem='up', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 8, 'half', stem='down', voice=2, staff=1)
            + _n('D', 4, 8, 'half', stem='down', voice=2, staff=1),
            _r(16, 'whole', voice=1, staff=1, display=('E', 5))
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 16, 'whole', voice=2, staff=1),
        ]
        png = render_musicxml_to_png(_wrap(m, 'V2Only'), 'Leipzig', t2_dir / 'f5_v2only.png')
        out = t2_dir / 'f5_v2only_out'
        p = run_cli(['read', str(png), '--out', str(out), '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f5_v2only.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'f5_v2only.abc', out / 'f5_v2only.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=2, bars=2, min_notes=5, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2)',
        )
        assert all(ev['rest'] for ev in parsed['voices']['P1V1']['bars'][1]['events'])
        assert parsed['voices']['P1V2']['bars'][1]['pitched_events']
        return 'V1 rest bar + V2 active CLI'

    def t2_f5_overlapping_same_voice_notes() -> str:
        # abc_export-only: defensive trimming of overlapping same-voice notes
        parts = [[{'clef': 'G', 'key': 0, 'time': (4, 4, None),
                   'notes': [_note(Fraction(0), Fraction(2), 1, 'G', 4),
                             _note(Fraction(1), Fraction(3), 1, 'A', 4)]}]]
        _, parsed = validate_parts_abc(parts, title='OverlapTrim', use_external=use_external)
        assert parsed['voices']['P1']['bars'][0]['duration'] == Fraction(4)
        return 'G1 A3 trimmed cleanly'

    def t2_f5_join_pages_mixed_staff_counts() -> str:
        p_4s = _wrap([
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=4,
                   clefs=[(1, 'G', 2), (2, 'G', 2), (3, 'G', 2, -1), (4, 'F', 4)])
            + _n('C', 5, 8, 'half', stem='up', voice=1, staff=1) + _n('B', 4, 8, 'half', stem='down', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 8, 'half', stem='up', voice=2, staff=2) + _n('D', 4, 8, 'half', stem='up', voice=2, staff=2)
            + '<backup><duration>16</duration></backup>'
            + _n('G', 3, 8, 'half', stem='up', voice=5, staff=3) + _n('G', 3, 8, 'half', stem='up', voice=5, staff=3)
            + '<backup><duration>16</duration></backup>'
            + _n('C', 3, 8, 'half', stem='down', voice=6, staff=4) + _n('G', 2, 8, 'half', stem='down', voice=6, staff=4),
            _n('C', 5, 16, 'whole', voice=1, staff=1)
            + '<backup><duration>16</duration></backup>' + _n('E', 4, 16, 'whole', voice=2, staff=2)
            + '<backup><duration>16</duration></backup>' + _n('G', 3, 16, 'whole', voice=5, staff=3)
            + '<backup><duration>16</duration></backup>' + _n('C', 3, 16, 'whole', voice=6, staff=4),
        ], 'P4S')
        p_2s = _mxml_satb_hymn('P2S', verses=0, fifths=0)
        pdf_mix = render_musicxml_pages_to_pdf([p_4s, p_2s], t2_dir / 'f5_mixed_join.pdf')
        out = t2_dir / 'f5_mixed_join_out'
        p = run_cli(['hymn', str(pdf_mix), '--out', str(out), '--abc', '--name', 'MixedJoin'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'MixedJoin.abc').read_text(encoding='utf-8')
        parsed, _, _ = validate_abc_outputs(
            out / 'MixedJoin.abc', out / 'MixedJoin.musicxml', out / 'MixedJoin.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=6, bars=4, min_notes=36, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2) P2 P3 (P4V1 P4V2)',
        )
        return '4-staff + 2-staff -> 6 voices CLI'

    for name, fn in (
        ('t2_f5_empty_parts_minimal_header', t2_f5_empty_parts_minimal_header),
        ('t2_f5_asymmetric_empty_parts', t2_f5_asymmetric_empty_parts),
        ('t2_f5_voice2_only_bar_in_2voice_staff', t2_f5_voice2_only_bar_in_2voice_staff),
        ('t2_f5_overlapping_same_voice_notes', t2_f5_overlapping_same_voice_notes),
        ('t2_f5_join_pages_mixed_staff_counts', t2_f5_join_pages_mixed_staff_counts),
    ):
        stats.record(2, 'F5', name, fn)

    # ---- F6: Multi-Verse Lyrics Boundaries (5 cases: 3 live CLI + 2 abc_export-only) ----
    def t2_f6_all_rest_bar_empty_w_slot() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _mv_note('G', 4, 8, 'half', ['Lord', 'Save'], stem='up')
            + _mv_note('A', 4, 8, 'half', ['God', 'us'], stem='up'),
            _r(16, 'whole', measure=True),
            _mv_note('G', 4, 8, 'half', ['have', 'bless'], stem='up')
            + _mv_note('A', 4, 8, 'half', ['now', 'all'], stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'AllRestW'), 'Leipzig', t2_dir / 'f6_allrest.png')
        out = t2_dir / 'f6_allrest_out'
        p = run_cli(['read', str(png), '--out', str(out), '--tesseract', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f6_allrest.abc').read_text(encoding='utf-8')
        assert 'w: Lord God | | have now' in abc and 'w: Save us | | bless all' in abc, f'unexpected w:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f6_allrest.abc', out / 'f6_allrest.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=3, min_notes=4, meter=(4, 4, None), key=0)
        return 'empty slot | | on rest CLI'

    def t2_f6_hyphenated_tie_star_not_underscore() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _mv_note('G', 4, 8, 'half', ['Lord'], stem='up')
            + _mv_note('A', 4, 8, 'half', ['mer'], syllabics=['begin'], stem='up', tie='start'),
            _mv_note('A', 4, 8, 'half', None, stem='up', tie='stop')
            + _mv_note('G', 4, 8, 'half', ['cy'], syllabics=['end'], stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'HyphenTie'), 'Leipzig', t2_dir / 'f6_htie.png')
        out = t2_dir / 'f6_htie_out'
        p = run_cli(['read', str(png), '--out', str(out), '--tesseract', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f6_htie.abc').read_text(encoding='utf-8')
        assert 'w: Lord mer- | * cy' in abc, f'expected mer- | * cy:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f6_htie.abc', out / 'f6_htie.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        return 'mer- | * cy CLI'

    def t2_f6_multinote_melisma_slur() -> str:
        m = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=1, clefs=[(1, 'G', 2)])
            + _mv_note('G', 4, 4, 'quarter', ['hal'], syllabics=['begin'], stem='up', slur='start')
            + _mv_note('A', 4, 4, 'quarter', None, stem='up')
            + _mv_note('B', 4, 4, 'quarter', None, stem='down', slur='stop')
            + _mv_note('G', 4, 4, 'quarter', ['le'], syllabics=['middle'], stem='up'),
            _mv_note('A', 4, 8, 'half', ['lu'], syllabics=['end'], stem='up')
            + _mv_note('G', 4, 8, 'half', ['ia'], stem='up'),
        ]
        png = render_musicxml_to_png(_wrap(m, 'SlurMelisma'), 'Leipzig', t2_dir / 'f6_mel.png')
        out = t2_dir / 'f6_mel_out'
        p = run_cli(['read', str(png), '--out', str(out), '--tesseract', '--abc'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'f6_mel.abc').read_text(encoding='utf-8')
        assert 'w: hal- _ _ le- | lu ia' in abc, f'expected hal- _ _ le-:\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'f6_mel.abc', out / 'f6_mel.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=6, meter=(4, 4, None), key=0)
        return 'hal- _ _ le- CLI'

    def t2_f6_lyric_special_char_escaping() -> str:
        # abc_export-only: Tesseract strips/normalizes meta characters (~, |, \, *, _)
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None),
             'notes': [_note(Fraction(0), Fraction(2), 1, 'G', 4, lyrics=[(1, '100% Lord_God*', 'single')]),
                       _note(Fraction(2), Fraction(2), 1, 'A', 4, lyrics=[(1, 'a-b|c~d\\e', 'single')])]},
        ]]
        abc, _ = validate_parts_abc(parts, title='LyricEscape', use_external=use_external)
        assert r'100\%~Lord\_God\*' in abc and r'a\-b\|c\~d\\e' in abc
        return 'all meta chars escaped'

    def t2_f6_trailing_inactive_verse_omitted() -> str:
        # abc_export-only: explicit multi-system slicing omitting inactive trailing verse line
        parts = [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 4, lyrics=[(1, 'One', 'single'), (2, 'Two', 'single')])]},
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 1,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'A', 4, lyrics=[(1, 'Amen', 'single')])]},
        ]]
        abc, _ = validate_parts_abc(parts, title='TrailVerse', use_external=use_external)
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines == ['w: One', 'w: Two', 'w: Amen'], f'unexpected w_lines: {w_lines}'
        return '3 w: lines (sys2 omits v2)'

    for name, fn in (
        ('t2_f6_all_rest_bar_empty_w_slot', t2_f6_all_rest_bar_empty_w_slot),
        ('t2_f6_hyphenated_tie_star_not_underscore', t2_f6_hyphenated_tie_star_not_underscore),
        ('t2_f6_multinote_melisma_slur', t2_f6_multinote_melisma_slur),
        ('t2_f6_lyric_special_char_escaping', t2_f6_lyric_special_char_escaping),
        ('t2_f6_trailing_inactive_verse_omitted', t2_f6_trailing_inactive_verse_omitted),
    ):
        stats.record(2, 'F6', name, fn)

    # ---- F7 & F8: Negative ABC Parser, Headnet Env, Skew/Shading/Non-Music Boundaries (6 cases) ----
    def t2_f7_negative_parse_abc_corpus() -> str:
        for neg_name, bad in NEGATIVE_ABC_SAMPLES:
            try:
                parse_abc(bad)
            except AssertionError:
                continue
            raise AssertionError(f'parse_abc accepted invalid {neg_name}')
        for extra_name, bad, strict_m in (
            ('cross_voice_meter', 'X:1\nT:Bad\nM:4/4\nL:1/4\n%%score P1 P2\nV:P1 clef=treble\nV:P2 clef=bass\nK:C\n[V:P1]\nG4 | [M:3/4] A3 |]\n[V:P2]\nC,4 | D,3 |]\n', False),
            ('three_note_hyphen_tie_underscore', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nA4- | A4- | A2 B2 |]\nw: mer- | * | _ cy\n', True),
        ):
            try:
                parse_abc(bad, strict_meter=strict_m)
            except AssertionError:
                continue
            raise AssertionError(f'parse_abc accepted {extra_name}')
        return f'{len(NEGATIVE_ABC_SAMPLES) + 2} negative samples rejected'

    def t2_f7_headnet_off_values_and_default() -> str:
        prev = os.environ.get('SCOREREADER_HEADNET')
        try:
            for val in ('off', 'none', 'no', '0'):
                os.environ['SCOREREADER_HEADNET'] = val
                assert headnet.weights() is None, f'HEADNET={val} did not disable'
            os.environ.pop('SCOREREADER_HEADNET', None)
            assert headnet.weights() is not None, 'default headnet.weights() should load'
        finally:
            if prev is None:
                os.environ.pop('SCOREREADER_HEADNET', None)
            else:
                os.environ['SCOREREADER_HEADNET'] = prev
        return 'off/none/no/0 verified'

    def t2_f8_tilted_scan_with_headnet_off() -> str:
        clean = cv2.imread(str(sample_png), cv2.IMREAD_GRAYSCALE)
        tilt_png = t2_dir / 'tilted.png'
        cv2.imwrite(str(tilt_png), degrade_tilted_scan(clean, seed=19, angle_deg=0.9))
        out = t2_dir / 'f8_tilt_off'
        p = run_cli(['read', str(tilt_png), '--out', str(out), '--headnet', 'off', '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / 'tilted.abc', out / 'tilted.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        return '0.9deg tilt + --headnet off'

    def t2_f8_mixed_blank_and_music_pdf() -> str:
        pdf_mix = render_musicxml_pages_to_pdf(
            ['Title Page Only', sample_xml],
            t2_dir / 'mixed_blank.pdf',
            blank_indices={0},
        )
        out = t2_dir / 'f8_mix'
        p = run_cli(['hymn', str(pdf_mix), '--out', str(out), '--abc', '--name', 'MixedBlank'])
        assert p.returncode == 0, p.stderr
        summary = json.loads(p.stdout.strip())
        assert [pg['read'] for pg in summary['pages']] == [False, True], f'unexpected page read flags: {summary}'
        parsed, _, _ = validate_abc_outputs(
            out / 'MixedBlank.abc', out / 'MixedBlank.musicxml', out / 'MixedBlank.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        return 'page 1 skipped, page 2 exported'

    def t2_f8_heavy_photocopy_with_headnet_off() -> str:
        clean = cv2.imread(str(sample_png), cv2.IMREAD_GRAYSCALE)
        photo_png = t2_dir / 'photo.png'
        cv2.imwrite(str(photo_png), degrade_photocopy(clean, seed=55))
        out = t2_dir / 'f8_photo_off'
        p = run_cli(['read', str(photo_png), '--out', str(out), '--headnet', 'off', '--abc'])
        assert p.returncode == 0, p.stderr
        parsed, _, _ = validate_abc_outputs(
            out / 'photo.abc', out / 'photo.musicxml', use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=2, min_notes=4, meter=(4, 4, None), key=0)
        return 'photocopy + --headnet off'

    def t2_f7_tesseract_invalid_flag_comb_exit2() -> str:
        p = run_cli(['read', str(sample_png), '--out', str(t2_dir / 'bad_draw'), '--drawing', 'bogus', '--abc'])
        assert p.returncode == 2
        return 'invalid choice exit 2'

    for name, fn in (
        ('t2_f7_negative_parse_abc_corpus', t2_f7_negative_parse_abc_corpus),
        ('t2_f7_headnet_off_values_and_default', t2_f7_headnet_off_values_and_default),
        ('t2_f8_tilted_scan_with_headnet_off', t2_f8_tilted_scan_with_headnet_off),
        ('t2_f8_mixed_blank_and_music_pdf', t2_f8_mixed_blank_and_music_pdf),
        ('t2_f8_heavy_photocopy_with_headnet_off', t2_f8_heavy_photocopy_with_headnet_off),
        ('t2_f7_tesseract_invalid_flag_comb_exit2', t2_f7_tesseract_invalid_flag_comb_exit2),
    ):
        stats.record(2, 'F7/F8', name, fn)


# ---------------------------------------------------------------------------
# Tier 3 — Cross-Feature Combinations (>=8 multi-feature E2E scenarios)
# ---------------------------------------------------------------------------

def run_tier3(stats: RunnerStats, use_external: bool, tmp_dir: Path) -> None:
    print('\n=== Tier 3: Cross-Feature Combinations ===', flush=True)
    t3_dir = tmp_dir / 'tier3'
    t3_dir.mkdir(parents=True, exist_ok=True)

    # Rich 2-page SATB PDF with repeats, slurs, ties, accidentals, 2 verses
    satb_p1 = _mxml_satb_hymn('SATB P1', verses=2, fifths=1)
    satb_p2 = _mxml_satb_hymn('SATB P2', verses=2, fifths=1).replace(
        '<barline location="left">', '',
    )
    # Add repeats on page 1 bar 1 and page 2 bar 2
    satb_p1_rep = satb_p1.replace(
        '</attributes>', '</attributes>' + _barline('left', 'heavy-light', repeat='forward'), 1,
    )
    satb_p2_rep = satb_p2.replace(
        '</measure></part>', _barline('right', 'light-heavy', repeat='backward') + '</measure></part>', 1,
    )
    pdf_satb_2p = render_musicxml_pages_to_pdf([satb_p1_rep, satb_p2_rep], t3_dir / 'satb_2p.pdf')

    # Rich 3-page 3-verse PDF with meter change & 3-verse lyrics
    p1_3v = _mxml_simple_melody(
        fifths=0, time_sig=(4, 4, None), title='P1',
        lyrics=[['Praise', 'Sing', 'Bless'], ['the', 'to', 'our'], ['Lord', 'God', 'King'], ['now', 'all', 'here']],
    )
    p2_3v = _mxml_simple_melody(
        fifths=1, time_sig=(3, 4, None), title='P2',
        lyrics=[['ev', 'for', 'both'], ['er', 'aye', 'now'], ['more', 'now', 'and']],
    )
    p3_3v = _mxml_simple_melody(
        fifths=0, time_sig=(4, 4, None), title='P3',
        lyrics=[['A', 'A', 'A'], ['men', 'men', 'men'], ['a', 'a', 'a'], ['men', 'men', 'men']],
    )
    pdf_3p_3v = render_musicxml_pages_to_pdf([p1_3v, p2_3v, p3_3v], t3_dir / 'mv_3p.pdf')

    def _norm_title(abc_txt: str) -> str:
        return re.sub(r'^T:.*$', 'T:NORM', abc_txt, count=1, flags=re.M)

    def t3_1_satb_2p_repeats_slurs_ties_2v_tess() -> str:
        out = t3_dir / 't3_1'
        p = run_cli(['hymn', str(pdf_satb_2p), '--out', str(out), '--tesseract', '--abc', '--name', 'Combo1'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'Combo1.abc').read_text(encoding='utf-8')
        assert '|:' in abc and ':|' in abc, f'missing repeats:\n{abc}'
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines == [
            'w: Lord _ God | _ have now | Lord _ God | _ have now',
            'w: Save _ us | _ all here | Save _ us | _ all here',
        ], f'unexpected Combo1 w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'Combo1.abc', out / 'Combo1.musicxml', out / 'Combo1.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=4, min_notes=48, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return '2p SATB+repeats+slurs+ties+2v'

    def t3_2_satb_2p_headnet_off_parity() -> str:
        out = t3_dir / 't3_2'
        p = run_cli(['hymn', str(pdf_satb_2p), '--out', str(out), '--headnet', 'off', '--tesseract', '--abc', '--name', 'Combo2'])
        assert p.returncode == 0, p.stderr
        abc2 = (out / 'Combo2.abc').read_text(encoding='utf-8')
        parsed2, _, _ = validate_abc_outputs(
            out / 'Combo2.abc', out / 'Combo2.musicxml', out / 'Combo2.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed2, voices=4, bars=4, min_notes=48, meter=(4, 4, None), key=1,
            abc_text=abc2, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        combo1_abc = t3_dir / 't3_1' / 'Combo1.abc'
        assert combo1_abc.exists(), 'Combo1.abc missing for parity check'
        abc1 = combo1_abc.read_text(encoding='utf-8')
        assert _norm_title(abc2) == _norm_title(abc1), (
            f'Combo2 (--headnet off) diverged from Combo1 (default):\n--- Combo1 ---\n{abc1}\n--- Combo2 ---\n{abc2}'
        )
        return '2p SATB --headnet off exact parity'

    def t3_3_3p_pages_subset_meter_change_3v() -> str:
        out = t3_dir / 't3_3'
        p = run_cli(['hymn', str(pdf_3p_3v), '--pages', '1,2', '--out', str(out), '--tesseract', '--abc', '--name', 'Combo3'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'Combo3.abc').read_text(encoding='utf-8')
        assert '[M:3/4]' in abc and '[K:G]' in abc, f'missing meter or key change:\n{abc}'
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines in (
            [
                'w: Praise the | Lord now | ev er | more *',
                'w: Sing to | God all | for aye | now *',
                'w: Bless our | King here | both now | and *',
            ],
            [
                'w: Praise the | Lord now | ev- er | more *',
                'w: Sing to | God all | for aye | now *',
                'w: Bless our | King here | both now | and *',
            ],
        ), f'unexpected Combo3 w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'Combo3.abc', out / 'Combo3.musicxml', out / 'Combo3.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=4, min_notes=8, meter=(4, 4, None), key=0)
        # The first page has no sharps. The second page starts with one sharp and a new meter.
        bars = parsed['voices']['P1']['bars']
        assert [bar['key'] for bar in bars] == [0, 0, 1, 1]
        assert [bar['time'] for bar in bars] == [(4, 4, None)] * 2 + [(3, 4, None)] * 2
        for page, fifths in ((1, 0), (2, 1)):
            name = f'Combo3-p{page}'
            local, _, _ = validate_abc_outputs(
                out / f'{name}.abc', out / f'{name}.musicxml', use_external=False, force_strict=True,
            )
            assert local['header']['K'] == fifths
            assert [bar['key'] for bar in local['voices']['P1']['bars']] == [fifths, fifths]
        return '--pages 1,2 + [M:3/4] + K:C to K:G + 3v'

    def t3_4_degraded_photocopy_2p_satb_2v() -> str:
        pdf_deg = render_musicxml_pages_to_pdf([satb_p1, satb_p2], t3_dir / 'satb_photo_2p.pdf', degrade_fn=degrade_photocopy, seed=88)
        out = t3_dir / 't3_4'
        p = run_cli(['hymn', str(pdf_deg), '--out', str(out), '--tesseract', '--abc', '--name', 'Combo4'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'Combo4.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines == [
            'w: Lord _ God | _ have now | Lord _ God | _ have now',
            'w: Save _ us | _ all here | Save _ us | _ all here',
        ], f'unexpected Combo4 w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'Combo4.abc', out / 'Combo4.musicxml', out / 'Combo4.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=4, min_notes=48, meter=(4, 4, None), key=1,
            abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
        )
        return '2p photocopy SATB+2v'

    def t3_5_petaluma_handstyle_2p_repeats_rests() -> str:
        m_a = _mxml_simple_melody(fifths=-1, time_sig=(4, 4, None), title='Pet1',
                                  lyrics=[['Have', 'Save'], ['mer', 'us'], ['cy', 'O'], ['Lord', 'God']], repeat=True)
        m_b = _mxml_simple_melody(fifths=-1, time_sig=(4, 4, None), title='Pet2',
                                  lyrics=[['hear', 'grant'], ['us', 'Thy'], ['now', 'peace'], ['all', 'now']])
        pdf_pet = render_musicxml_pages_to_pdf([m_a, m_b], t3_dir / 'petaluma_2p.pdf', font_name='Petaluma')
        out = t3_dir / 't3_5'
        p = run_cli(['hymn', str(pdf_pet), '--out', str(out), '--tesseract', '--abc', '--name', 'Combo5'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'Combo5.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert len(w_lines) == 2 and 'Have' in w_lines[0] and 'Lord' in w_lines[0] and 'Save' in w_lines[1] and 'peace' in w_lines[1], (
            f'unexpected Combo5 w: {w_lines}\n{abc}'
        )
        parsed, _, _ = validate_abc_outputs(
            out / 'Combo5.abc', out / 'Combo5.musicxml', out / 'Combo5.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=4, min_notes=8, meter=(4, 4, None), key=-1)
        bars = parsed['voices']['P1']['bars']
        assert bars[0]['repeat_forward'] and bars[1]['repeat_backward']
        return 'Petaluma 2p repeats+2v'

    def t3_6_3staff_fermata_slurs_2p_pdf() -> str:
        b1_s3 = (
            _mv_note('C', 5, 4, 'quarter', ['Lord', 'Save'], stem='up', voice=1, staff=1, slur='start')
            + _mv_note('B', 4, 4, 'quarter', None, stem='up', voice=1, staff=1, slur='stop')
            + _mv_note('A', 4, 8, 'half', ['God', 'us'], stem='up', voice=1, staff=1, fermata=True)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 8, 'half', stem='down', voice=2, staff=1)
            + _n('C', 4, 8, 'half', stem='down', voice=2, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('G', 3, 8, 'half', stem='up', voice=5, staff=2)
            + _n('E', 3, 8, 'half', stem='up', voice=5, staff=2)
            + '<backup><duration>16</duration></backup>'
            + _n('C', 3, 8, 'half', stem='down', voice=6, staff=3)
            + _n('A', 2, 8, 'half', stem='down', voice=6, staff=3)
        )
        b2_s3 = (
            _mv_note('G', 4, 16, 'whole', ['now', 'all'], voice=1, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('E', 4, 16, 'whole', voice=2, staff=1)
            + '<backup><duration>16</duration></backup>'
            + _n('C', 4, 16, 'whole', voice=5, staff=2)
            + '<backup><duration>16</duration></backup>'
            + _n('C', 3, 16, 'whole', voice=6, staff=3)
        )
        m1 = [
            _attrs(divisions=4, fifths=0, time_sig=(4, 4, None), staves=3, clefs=[(1, 'G', 2), (2, 'G', 2, -1), (3, 'F', 4)])
            + b1_s3,
            b2_s3,
        ]
        x3 = _wrap(m1, 'ThreeStaffFerm')
        pdf_3s = render_musicxml_pages_to_pdf([x3, x3], t3_dir / 'three_staff_2p.pdf')
        out = t3_dir / 't3_6'
        p = run_cli(['hymn', str(pdf_3s), '--out', str(out), '--tesseract', '--abc', '--name', 'Combo6'])
        assert p.returncode == 0, p.stderr
        abc = (out / 'Combo6.abc').read_text(encoding='utf-8')
        assert '!fermata!' in abc
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines == [
            'w: Lord _ God | now | Lord _ God | now',
            'w: Save _ us | all | Save _ us | all',
        ], f'unexpected Combo6 w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'Combo6.abc', out / 'Combo6.musicxml', out / 'Combo6.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(
            parsed, voices=4, bars=4, min_notes=26, meter=(4, 4, None), key=0,
            abc_text=abc, score_line='%%score (P1V1 P1V2) P2 P3',
        )
        return '3-staff + !fermata! + slurs + 2v'

    def t3_7_mixed_blank_and_music_3p_pdf() -> str:
        pdf_mix = render_musicxml_pages_to_pdf([p1_3v, 'Interlude Text', p3_3v], t3_dir / 'mix_3p.pdf', blank_indices={1})
        out = t3_dir / 't3_7'
        p = run_cli(['hymn', str(pdf_mix), '--out', str(out), '--tesseract', '--abc', '--name', 'Combo7'])
        assert p.returncode == 0, p.stderr
        summary = json.loads(p.stdout.strip())
        assert [pg['read'] for pg in summary['pages']] == [True, False, True]
        abc = (out / 'Combo7.abc').read_text(encoding='utf-8')
        w_lines = [ln for ln in abc.splitlines() if ln.startswith('w: ')]
        assert w_lines == [
            'w: Praise the | Lord now | A men | a men',
            'w: Sing to | God all | A men | a men',
            'w: Bless our | King here | A men | a men',
        ], f'unexpected Combo7 w: {w_lines}\n{abc}'
        parsed, _, _ = validate_abc_outputs(
            out / 'Combo7.abc', out / 'Combo7.musicxml', out / 'Combo7.hymn.json',
            use_external=use_external, force_strict=True,
        )
        _assert_parsed(parsed, voices=1, bars=4, min_notes=8, meter=(4, 4, None), key=0)
        return 'skips blank p2 cleanly'

    def t3_8_all_5_smufl_fonts_cross_check() -> str:
        m_xml = _mxml_satb_hymn('CrossFont', verses=0, fifths=-1)
        for font in SMUFL_FONTS:
            png = render_musicxml_to_png(m_xml, font, t3_dir / f'cf_{font}.png')
            out = t3_dir / f't3_8_{font}'
            p = run_cli(['read', str(png), '--out', str(out), '--abc'])
            assert p.returncode == 0, f'{font}: {p.stderr}'
            abc = (out / f'cf_{font}.abc').read_text(encoding='utf-8')
            parsed, _, _ = validate_abc_outputs(
                out / f'cf_{font}.abc', out / f'cf_{font}.musicxml', use_external=use_external, force_strict=True,
            )
            _assert_parsed(
                parsed, voices=4, bars=2, min_notes=24, meter=(4, 4, None), key=-1,
                abc_text=abc, score_line='%%score (P1V1 P1V2) (P2V1 P2V2)',
            )
        return '5/5 SMuFL fonts'

    for name, fn in (
        ('t3_1_satb_2p_repeats_slurs_ties_2v_tess', t3_1_satb_2p_repeats_slurs_ties_2v_tess),
        ('t3_2_satb_2p_headnet_off_parity', t3_2_satb_2p_headnet_off_parity),
        ('t3_3_3p_pages_subset_meter_change_3v', t3_3_3p_pages_subset_meter_change_3v),
        ('t3_4_degraded_photocopy_2p_satb_2v', t3_4_degraded_photocopy_2p_satb_2v),
        ('t3_5_petaluma_handstyle_2p_repeats_rests', t3_5_petaluma_handstyle_2p_repeats_rests),
        ('t3_6_3staff_fermata_slurs_2p_pdf', t3_6_3staff_fermata_slurs_2p_pdf),
        ('t3_7_mixed_blank_and_music_3p_pdf', t3_7_mixed_blank_and_music_3p_pdf),
        ('t3_8_all_5_smufl_fonts_cross_check', t3_8_all_5_smufl_fonts_cross_check),
    ):
        stats.record(3, 'Combo', name, fn)


# ---------------------------------------------------------------------------
# Tier 4 — Real-World Application Scenarios (Clean, Thick, Hand-Copied Dev)
# ---------------------------------------------------------------------------

def _load_dev_manifests() -> dict[str, list[dict]]:
    manifests: dict[str, list[dict]] = {}
    for split, rel_path in DEV_MANIFESTS:
        p = ROOT / rel_path
        assert p.exists(), f'Missing dev manifest {p}'
        data = json.loads(p.read_text(encoding='utf-8'))
        assert data.get('split') == split and 'holdout' not in split and not split.endswith('_all')
        manifests[split] = data['cases']
    return manifests


def _run_live_pdf_cli_only(
    split: str,
    case: dict,
    out_dir: Path,
) -> float:
    """Runs `python -m scorereader hymn ... --abc` in a subprocess (thread-safe)."""
    cid = case['id']
    pages_arg = ','.join(str(p) for p in case['pages'])
    t0 = time.time()
    proc = run_cli(
        [
            'hymn', case['pdf'],
            '--pages', pages_arg,
            '--name', cid,
            '--out', str(out_dir),
            '--drawing', 'off',
            '--tesseract',
            '--abc',
        ],
        timeout=300,
    )
    dt = time.time() - t0
    assert proc.returncode == 0, (
        f'{split}/{cid} CLI exit {proc.returncode}:\n'
        f'cmd: python -m scorereader hymn {case["pdf"]!r} --pages {pages_arg} --name {cid} --out {out_dir} --drawing off --tesseract --abc\n'
        f'stderr: {proc.stderr}\nstdout: {proc.stdout}'
    )
    return dt


def _validate_live_pdf_outputs(
    split: str,
    case: dict,
    out_dir: Path,
    dt: float,
    *,
    use_external: bool,
    extra_checks: dict | None = None,
    stats: RunnerStats | None = None,
) -> str:
    """Validates generated <id>.abc/.musicxml/.hymn.json on the main thread (Verovio fd-2 safe)."""
    cid = case['id']
    abc_path = out_dir / f'{cid}.abc'
    xml_path = out_dir / f'{cid}.musicxml'
    hj_path = out_dir / f'{cid}.hymn.json'
    parsed, sm, _ = validate_abc_outputs(abc_path, xml_path, hj_path, use_external=use_external, stats=stats)
    summary = json.loads(hj_path.read_text(encoding='utf-8'))
    if extra_checks:
        min_notes = extra_checks.get('expect_notes_min', 0)
        assert summary.get('notes', 0) >= min_notes, f'{cid}: notes {summary.get("notes")} < {min_notes}'
        if extra_checks.get('expect_fermata'):
            assert '!fermata!' in abc_path.read_text(encoding='utf-8'), f'{cid}: missing expected !fermata!'
    n_voices = len(parsed['voices'])
    n_bars = len(next(iter(parsed['voices'].values()))['bars']) if parsed['voices'] else 0
    return f'voices={n_voices} bars={n_bars} notes={summary.get("notes", 0)} strict_m={sm} [{dt:.1f}s]'


def _validate_cached_191_dev(stats: RunnerStats, use_external: bool, verbose: bool) -> int:
    """Validates all 191 cached dev scores (52 clean_dev + 15 thick_dev + 124 hand_dev) via to_abc()."""
    manifests = _load_dev_manifests()
    total = 0
    for split, cases in manifests.items():
        if split == 'clean_dev':
            base_dir = ROOT / 'out/eval/baseline_clean_dev_tess'
        elif split == 'thick_dev':
            base_dir = ROOT / 'out/eval/baseline_thick_dev_tess'
        else:
            base_dir = ROOT / 'out/eval/baseline_hand_dev_tess'

        for case in cases:
            cid = case['id']
            d = base_dir
            hj_path = d / f'{cid}.hymn.json'
            xml_path = d / f'{cid}.musicxml'
            if not xml_path.exists() and split == 'hand_dev' and cid == 'wedding-service--s2':
                # M1 baseline_hand_dev_tess crashed on wedding-service--s2 (fixed in M5); fallback to baseline_hand_dev
                d = ROOT / 'out/eval/baseline_hand_dev'
                hj_path = d / f'{cid}.hymn.json'
                xml_path = d / f'{cid}.musicxml'
            assert xml_path.exists(), f'Missing cached MusicXML for {split}/{cid}: {xml_path}'
            parts, title, names = musicxml_to_parts(xml_path, hj_path if hj_path.exists() else None)
            abc_text = to_abc(parts, title=title, names=names)
            strict_m, strict_d = _parts_strict_flags(parts)
            full_sm, full_sd = strict_m, strict_d
            if not strict_m or not strict_d:
                try:
                    parse_abc(abc_text, strict_meter=True, strict_note_durs=True)
                    full_sm, full_sd = True, True
                except AssertionError:
                    pass
            if full_sm:
                stats.strict_meter_ok += 1
            else:
                stats.strict_meter_relaxed += 1
            if full_sd:
                stats.strict_durs_ok += 1
            else:
                stats.strict_durs_relaxed += 1
            parsed = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=strict_d)
            assert_roundtrip(parts, parsed, title=title)
            if use_external:
                verify_with_verovio(abc_text, parsed)
                verify_with_music21(abc_text, parsed)
            total += 1
            if verbose and total % 50 == 0:
                print(f'  [T4/cached-191] ... validated {total}/191 cached dev scores', flush=True)
    return total


def run_tier4(
    stats: RunnerStats,
    *,
    mode: str,
    all_dev: bool,
    dev_abc_dir: Path | None,
    jobs: int,
    use_external: bool,
    tmp_dir: Path,
) -> None:
    print(f'\n=== Tier 4: Real-World Dev Scans (mode={mode}) ===', flush=True)
    t4_dir = tmp_dir / 'tier4'
    t4_dir.mkdir(parents=True, exist_ok=True)
    manifests = _load_dev_manifests()

    if mode == 'in_repo':
        # 1. Live CLI on drawn_check + smoke + representative cached .clean.png pages
        drawn_png = t4_dir / 'drawn_t4.png'
        cv2.imwrite(str(drawn_png), draw_check_png(space=20))
        live_pngs: list[tuple[str, Path, bool, bool]] = [
            ('drawn_default', drawn_png, False, False),
            ('drawn_headnet_off', drawn_png, False, True),
            ('smoke_saturday_p1', ROOT / 'out/smoke/saturday-of-souls-troparion-p1.clean.png', True, False),
            ('clean_all_saints_p1', ROOT / 'out/eval/baseline_clean_dev_tess/all-saints-troparion-p1.clean.png', True, False),
            ('clean_jesus_prayer_p1', ROOT / 'out/eval/baseline_clean_dev_tess/non-liturgical-jesus-prayer-p1.clean.png', True, False),
            ('thick_carol_gladly_p1', ROOT / 'out/eval/baseline_thick_dev_tess/carol-gladly-sing-p1.clean.png', True, False),
            ('thick_trisagion_soroka_p1', ROOT / 'out/eval/baseline_thick_dev_tess/trisagion-soroka-p1.clean.png', True, False),
            ('hand_annunciation_p1', ROOT / 'out/eval/baseline_hand_dev_tess/annunciation-troparion-p1.clean.png', True, False),
            ('hand_resurrection_p1', ROOT / 'out/eval/baseline_hand_dev_tess/resurrection-troparion-1--s2-p1.clean.png', True, False),
        ]
        for label, png_path, use_tess, off in live_pngs:
            def _run_png(lbl=label, p_in=png_path, tess=use_tess, hn_off=off) -> str:
                assert p_in.exists(), f'Missing in-repo PNG: {p_in}'
                out = t4_dir / lbl
                cmd = ['read', str(p_in), '--out', str(out), '--abc', '--name', lbl]
                if tess:
                    cmd.append('--tesseract')
                if hn_off:
                    cmd.extend(['--headnet', 'off'])
                proc = run_cli(cmd)
                assert proc.returncode == 0, proc.stderr
                abc_path = out / f'{lbl}.abc'
                xml_path = out / f'{lbl}.musicxml'
                validate_abc_outputs(abc_path, xml_path, use_external=use_external, stats=stats)
                if 'carol_gladly' in lbl:
                    assert '!fermata!' in abc_path.read_text(encoding='utf-8'), 'carol-gladly-sing missing !fermata!'
                return f'{p_in.name} ok'
            stats.record(4, 'InRepoLive', label, _run_png)

        def _sweep_191() -> str:
            n = _validate_cached_191_dev(stats, use_external=use_external, verbose=stats.verbose)
            assert n == 191, f'expected 191 dev scores, got {n}'
            return f'{n}/191 cached dev scores (strict_meter={stats.strict_meter_ok}, relaxed={stats.strict_meter_relaxed})'
        stats.record(4, 'Cached191', 't4_cached_191_dev_sweep', _sweep_191)
        return

    # Full-dev mode: verify all 191 PDFs are accessible
    case_index: dict[tuple[str, str], dict] = {}
    for split, cases in manifests.items():
        for c in cases:
            assert Path(c['pdf']).exists(), f'PDF not accessible for {split}/{c["id"]}: {c["pdf"]}'
            case_index[(split, c['id'])] = c

    if dev_abc_dir is not None:
        # Validate pre-generated live .abc outputs in dev_abc_dir
        def _validate_pregen_191() -> str:
            checked = 0
            for split, cases in manifests.items():
                sdir = dev_abc_dir / split if (dev_abc_dir / split).is_dir() else dev_abc_dir
                for c in cases:
                    cid = c['id']
                    abc_p = sdir / f'{cid}.abc'
                    xml_p = sdir / f'{cid}.musicxml'
                    hj_p = sdir / f'{cid}.hymn.json'
                    validate_abc_outputs(abc_p, xml_p, hj_p if hj_p.exists() else None, use_external=use_external, stats=stats)
                    checked += 1
                    if stats.verbose and checked % 50 == 0:
                        print(f'  [T4/pregen-191] ... validated {checked}/191 live dev .abc files', flush=True)
            assert checked == 191
            return f'{checked}/191 pregen live .abc validated'
        stats.record(4, 'Dev191', 't4_pregen_191_dev_validation', _validate_pregen_191)
        return

    # Run 15 representative live PDFs in parallel (CLI subprocesses only; validate sequentially for Verovio safety)
    rep_out = t4_dir / 'rep15'
    rep_out.mkdir(parents=True, exist_ok=True)
    rep_cli: dict[tuple[str, str], tuple[bool, float | str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = {}
        for split, cid, _ in REPRESENTATIVE_15:
            case = case_index[(split, cid)]
            split_out = rep_out / split
            split_out.mkdir(parents=True, exist_ok=True)
            fut = pool.submit(_run_live_pdf_cli_only, split, case, split_out)
            futs[fut] = (split, cid)
        for fut in concurrent.futures.as_completed(futs):
            split, cid = futs[fut]
            try:
                rep_cli[(split, cid)] = (True, fut.result())
            except Exception as exc:
                rep_cli[(split, cid)] = (False, f'{exc}\n{traceback.format_exc(limit=3)}')

    for split, cid, checks in REPRESENTATIVE_15:
        ok_cli, val = rep_cli[(split, cid)]
        case = case_index[(split, cid)]
        split_out = rep_out / split

        def _rep_record(passed_cli=ok_cli, cli_val=val, s=split, c=case, o=split_out, chk=checks) -> str:
            assert passed_cli, str(cli_val)
            return _validate_live_pdf_outputs(
                s, c, o, float(cli_val), use_external=use_external, extra_checks=chk, stats=stats,
            )

        stats.record(4, f'LivePDF:{split}', cid, _rep_record)

    if all_dev:
        # Run remaining 176 live PDFs across clean_dev (52), thick_dev (15), hand_dev (124)
        rep_keys = {(s, cid) for s, cid, _ in REPRESENTATIVE_15}
        rem_cases = [
            (split, c)
            for split, cases in manifests.items()
            for c in cases
            if (split, c['id']) not in rep_keys
        ]
        all_out = rep_out
        all_cli: dict[tuple[str, str], tuple[bool, float | str]] = {}
        print(f'  [T4/all-dev] Running remaining {len(rem_cases)} live M5 hymn --abc --tesseract PDFs (jobs={jobs})...', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            futs = {}
            for split, c in rem_cases:
                split_out = all_out / split
                split_out.mkdir(parents=True, exist_ok=True)
                fut = pool.submit(_run_live_pdf_cli_only, split, c, split_out)
                futs[fut] = (split, c['id'])
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                split, cid = futs[fut]
                done += 1
                try:
                    all_cli[(split, cid)] = (True, fut.result())
                except Exception as exc:
                    all_cli[(split, cid)] = (False, f'{exc}\n{traceback.format_exc(limit=3)}')
                if stats.verbose and done % 25 == 0:
                    print(f'  [T4/all-dev] ... completed {done}/{len(rem_cases)} remaining PDFs', flush=True)

        for split, c in rem_cases:
            cid = c['id']
            ok_cli, val = all_cli[(split, cid)]
            split_out = all_out / split

            def _all_record(passed_cli=ok_cli, cli_val=val, s=split, case_obj=c, o=split_out) -> str:
                assert passed_cli, str(cli_val)
                return _validate_live_pdf_outputs(
                    s, case_obj, o, float(cli_val), use_external=use_external, extra_checks=None, stats=stats,
                )

            stats.record(4, f'LiveAll:{split}', cid, _all_record)
    else:
        def _sweep_191_cached() -> str:
            n = _validate_cached_191_dev(stats, use_external=use_external, verbose=stats.verbose)
            assert n == 191, f'expected 191 dev scores, got {n}'
            return f'{n}/191 cached dev scores'
        stats.record(4, 'Cached191', 't4_cached_191_dev_sweep', _sweep_191_cached)


def _detect_mode(args: argparse.Namespace) -> str:
    if args.in_repo_only and args.full_dev:
        raise SystemExit('Cannot combine --in-repo-only and --full-dev')
    if args.in_repo_only:
        return 'in_repo'
    manifests = _load_dev_manifests()
    all_exist = all(Path(c['pdf']).exists() for cases in manifests.values() for c in cases)
    if args.full_dev:
        assert all_exist, 'Requested --full-dev but LitChoir PDFs are not accessible in this environment'
        return 'full_dev'
    return 'full_dev' if all_exist else 'in_repo'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='4-Tier Opaque-Box Standalone ABC 2.1 E2E Suite')
    parser.add_argument('--in-repo-only', action='store_true', help='Run Tier 4 using in-repo PNGs + 191 cached dev scores')
    parser.add_argument('--full-dev', action='store_true', help='Run Tier 4 live CLI on external LitChoir dev PDFs')
    parser.add_argument('--all-dev', action='store_true', help='In full-dev mode, run ALL 191 dev PDFs live with --abc --tesseract')
    parser.add_argument('--dev-abc-dir', type=Path, default=None, help='Validate pre-generated live .abc outputs in this dir')
    parser.add_argument('--jobs', type=int, default=10, help='Parallel jobs for Tier 4 live PDF runs')
    parser.add_argument('--tier', choices=['1', '2', '3', '4', 'all'], default='all', help='Which tier(s) to run')
    parser.add_argument('--no-external', action='store_true', help='Skip Verovio, abcjs, and music21 external checks')
    parser.add_argument('--verbose', action='store_true', help='Print per-test results')
    args = parser.parse_args(argv)

    use_external = not args.no_external
    if use_external:
        assert verovio is not None, 'verovio not installed in active Python'
        assert music21 is not None, 'music21 not installed in active Python'

    mode = _detect_mode(args)
    stats = RunnerStats(verbose=args.verbose)
    t_start = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.tier in ('1', 'all'):
            run_tier1(stats, use_external=use_external, tmp_dir=tmp_dir)
        if args.tier in ('2', 'all'):
            run_tier2(stats, use_external=use_external, tmp_dir=tmp_dir)
        if args.tier in ('3', 'all'):
            run_tier3(stats, use_external=use_external, tmp_dir=tmp_dir)
        if args.tier in ('4', 'all'):
            run_tier4(
                stats,
                mode=mode,
                all_dev=args.all_dev,
                dev_abc_dir=args.dev_abc_dir,
                jobs=args.jobs,
                use_external=use_external,
                tmp_dir=tmp_dir,
            )

    total_time = time.time() - t_start
    print('\n=== Standalone ABC 2.1 E2E Summary ===')
    for t in (1, 2, 3, 4):
        sub = [r for r in stats.results if r.tier == t]
        if not sub:
            continue
        ok = sum(1 for r in sub if r.passed)
        fail = len(sub) - ok
        print(f'  Tier {t}: {ok}/{len(sub)} passed, {fail} failed ({sum(r.elapsed for r in sub):.1f}s cpu/sum)')
    if stats.strict_meter_ok + stats.strict_meter_relaxed > 0:
        print(
            f'  Tier 4 parse_abc strictness: '
            f'strict_meter=True passed {stats.strict_meter_ok}, relaxed {stats.strict_meter_relaxed}; '
            f'strict_note_durs=True passed {stats.strict_durs_ok}, relaxed {stats.strict_durs_relaxed}'
        )

    total_ok = sum(1 for r in stats.results if r.passed)
    total_fail = len(stats.results) - total_ok
    print(f'  TOTAL: {total_ok}/{len(stats.results)} passed, {total_fail} failed in {total_time:.1f}s wall')

    if total_fail > 0:
        print('\nFailed cases:')
        for r in stats.results:
            if not r.passed:
                print(f'  - [T{r.tier}/{r.feature}] {r.name}: {r.detail.splitlines()[0]}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
