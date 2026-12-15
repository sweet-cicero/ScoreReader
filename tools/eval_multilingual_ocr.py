#!/usr/bin/env python3
"""Offline multilingual scanned-lyric OCR & alignment benchmark for ScoreReader.

Evaluates `--tesseract --language ...` end-to-end across:
  1. Monolingual liturgical scripts:
     - Russian Cyrillic (`--language rus`)
     - Church Slavonic (`--language slavonic` -> `chu`, including smart fallback when only `rus` is installed,
       Old Cyrillic orthography, and combining titlos)
     - Modern & Polytonic Greek (`--language ell`, `--language grc`)
     - Arabic (`--language ara`, both whole-word and tatweel-split LTR note-aligned syllables with harakat)
     - Romanian diacritics (`--language ron`)
  2. Bilingual stacked-verse choir scores (`--language eng+rus`, `eng+slavonic`, `eng+grc`, `eng+ara`):
     - Measures Verse-1 (non-Latin) and Verse-2 (English/Latin) retention and Syllable F1 independently,
       strictly penalizing cross-script lookalike hallucinations (`твыхъ -> TBBIXb`, `νε -> VE`).
  3. Scanned Byzantine chant pages (`--notation byzantine --tesseract --language ...` via `byz_scan.py`)
     with Greek and Arabic lyrics placed at exact neume x-positions.
  4. Multi-page CLI `scorereader hymn --tesseract --language ... --abc` joining, strict MusicXML validity,
     and 100% lossless UTF-8 `w:` round-trip verification via `parse_abc(..., strict_note_durs=True)` +
     `assert_roundtrip()`.
  5. Both clean 300-DPI renders (`--clean`) and realistic parish photocopy simulations (`--degraded`),
     combining exact-ground-truth Verovio liturgical engravings with real archival PDFs from
     `out/oca-music/` and `out/antiochian-music/` rendered to 300-DPI PNGs (bypassing digital PDF text).

Supports `--self-test` (<15s synthetic multi-script + 2-page bilingual hymn smoke test requiring zero
external PDFs) and full corpus evaluation. 100% offline.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import html
import io
import json
import logging
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import warnings
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
import numpy as np

cv2.setNumThreads(1)
warnings.filterwarnings('ignore', message='.*urllib3.*chardet.*')

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger('pdfminer').setLevel(logging.ERROR)

from bench import eval_f1  # noqa: E402
from bench.test_abc_roundtrip import (  # noqa: E402
    _parts_strict_flags,
    assert_roundtrip,
    musicxml_to_parts,
    parse_abc,
)
from scorereader import cli, ocr, scripts  # noqa: E402
from scorereader.abc_export import to_abc  # noqa: E402

SHARED_REPO = Path('/home/sweet_cicero/Projects/ScoreReader')
RSVG_CONVERT = '/usr/bin/rsvg-convert'


# ---------------------------------------------------------------------------
# Path & local tessdata discovery
# ---------------------------------------------------------------------------

def discover_tessdata_dir(explicit: str | None = None) -> Path | None:
    """Finds a local tessdata folder holding multilingual traineddata packs."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_tp = os.environ.get('TESSDATA_PREFIX')
    if env_tp:
        candidates.append(Path(env_tp))
    candidates.extend([
        ROOT / 'out/tools/tessdata',
        SHARED_REPO / 'out/tools/tessdata',
        Path('/usr/share/tessdata'),
    ])
    for cand in candidates:
        if cand.is_dir() and any((cand / f'{lg}.traineddata').exists() for lg in ('rus', 'ell', 'grc', 'ara')):
            return cand
    for cand in candidates:
        if cand.is_dir() and (cand / 'eng.traineddata').exists():
            return cand
    return None


def discover_corpus_dir(name: str) -> Path | None:
    for base in (ROOT / 'out', SHARED_REPO / 'out'):
        cand = base / name
        if cand.is_dir():
            return cand
    return None


# ---------------------------------------------------------------------------
# Script-strict Unicode normalization & F1 / retention / alignment metrics
# ---------------------------------------------------------------------------

_SLAVONIC_TO_CYR_MAP = str.maketrans({
    'і': 'и', 'ї': 'и', 'ѵ': 'и',
    'ѣ': 'е', 'є': 'е', 'ё': 'е',
    'ѡ': 'о', 'ѿ': 'от',
    'ѧ': 'я', 'ѩ': 'я',
    'ѫ': 'у', 'ѭ': 'ю',
    'ꙋ': 'у',
    'ѳ': 'ф', 'ѯ': 'кс', 'ѱ': 'пс',
    'ѕ': 'з', 'ґ': 'г',
})

_ARA_ALEF_MAP = str.maketrans({
    'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا',
    'ى': 'ي',
})

_BIDI_AND_EXT_RE = re.compile(r'[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u0640_]')


def norm_multilingual_token(text: str, exact_diacritics: bool = False) -> str:
    """Normalizes a lyric syllable or word while keeping script identity 100% strict.

    - Never folds Latin, Cyrillic, Greek, or Arabic characters into one another (so cross-script
      OCR hallucinations like Latin `TBBIXb` for Cyrillic `твыхъ` or Latin `VE` for Greek `νε`
      or U+00B5 micro sign `µ` for U+03BC Greek `μ` strictly fail to match).
    - Strips BiDi marks, underscores, Arabic tatweel `ـ` (U+0640), and non-letter punctuation.
    - When `exact_diacritics=False`, folds optional vocalization/accent/titlo marks (`Mn`/`Me`),
      maps Old Cyrillic/Slavonic variants (`і/ѣ/ꙋ/ѡ` + trailing hard sign `ъ`) to canonical Cyrillic,
      folds Greek final `ς -> σ`, and normalizes Arabic alef-hamza variants (`أ/إ/آ -> ا`).
    """
    if not text:
        return ''
    s = _BIDI_AND_EXT_RE.sub('', text)
    if scripts.is_abjad_text(s):
        s = scripts.normalize_arabic_text(s)
    else:
        s = unicodedata.normalize('NFC', s)
    s = s.lower().replace('ѹ', 'у')

    if exact_diacritics:
        kept: list[str] = []
        for ch in s:
            cat = unicodedata.category(ch)
            if cat.startswith('L') or cat in ('Mn', 'Mc'):
                kept.append(ch)
        return unicodedata.normalize('NFC', ''.join(kept))

    # Decompose combining accents/breathings/harakat/titlos while preserving distinct Cyrillic й.
    s = s.replace('й', '\ue001')
    decomp = unicodedata.normalize('NFD', s)
    letters: list[str] = []
    for ch in decomp:
        if ch == '\ue001':
            letters.append('й')
            continue
        if unicodedata.category(ch).startswith('L'):
            letters.append(ch)
    out = ''.join(letters)
    if not out:
        return ''

    dom = scripts.detect_script(out)
    if dom in ('cyrillic', 'slavonic'):
        out = out.translate(_SLAVONIC_TO_CYR_MAP)
        if len(out) >= 2 and out.endswith('ъ'):
            out = out[:-1]
    elif dom == 'greek':
        out = out.replace('ς', 'σ')
    elif dom == 'arabic':
        out = out.translate(_ARA_ALEF_MAP)
    return out


def token_matches_script(text: str, target_script: str) -> bool:
    """Checks that every letter in `text` belongs to `target_script` ('cyrillic', 'greek', 'arabic', 'latin')."""
    letters = [ch for ch in _BIDI_AND_EXT_RE.sub('', text) if unicodedata.category(ch).startswith('L')]
    if not letters:
        return False
    if target_script in ('cyrillic', 'slavonic'):
        return all(scripts._is_cyrillic_char(ch) for ch in letters)
    if target_script == 'greek':
        return all(scripts._is_greek_char(ch) for ch in letters)
    if target_script == 'arabic':
        return all(scripts._is_arabic_char(ch) for ch in letters)
    if target_script == 'latin':
        return all(ord(ch) < 0x0250 for ch in letters)
    return True


def expand_spec_tokens(raw_tokens: list[str], exact_diacritics: bool = False) -> tuple[list[str], list[str], list[tuple[str, bool]]]:
    """Converts a human-readable syllable list like `['Хрі-', 'стосъ', 'во-', 'скре-', 'се']`
    into `(normalized_syllables, normalized_whole_words, [(norm_syl, continues_word), ...])`."""
    pairs: list[tuple[str, bool]] = []
    for raw in raw_tokens:
        s = raw.strip()
        if not s:
            continue
        cont = s.endswith('-')
        core = s[:-1] if cont else s
        pieces = [p for p in re.split(r'\s+', core) if p]
        for p_idx, piece in enumerate(pieces):
            subs = [sub for sub in piece.split('-') if sub]
            for s_idx, sub in enumerate(subs):
                nt = norm_multilingual_token(sub, exact_diacritics=exact_diacritics)
                if not nt:
                    continue
                is_last = (p_idx == len(pieces) - 1) and (s_idx == len(subs) - 1)
                pairs.append((nt, cont if is_last else (s_idx < len(subs) - 1)))
    syls = [tok for tok, _ in pairs]
    words = eval_f1._join_whole_words(pairs)
    return syls, words, pairs


def extract_xml_verse_lyrics(
    parsed_xml: dict[str, Any],
    verse: int = 1,
    staff_indices: list[int] | None = None,
    exact_diacritics: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Extracts `(norm_syllables, norm_words, raw_syllables)` for `verse` across MusicXML parts."""
    notes_per_staff: list[list[dict]] = parsed_xml.get('notes') or []
    idxs = staff_indices if staff_indices is not None else list(range(len(notes_per_staff)))
    pairs: list[tuple[str, bool]] = []
    raw_out: list[str] = []
    for s_idx in idxs:
        if not (0 <= s_idx < len(notes_per_staff)):
            continue
        seen_onsets: set[tuple[Fraction, str]] = set()
        for n in sorted(notes_per_staff[s_idx], key=lambda x: (x['on'], x['voice'], -x['midi'])):
            v_entries = [item for item in n.get('lyrics', ()) if item[0] == verse]
            if not v_entries:
                continue
            _, raw, syll = v_entries[0]
            dedup_key = (n['on'], raw)
            if dedup_key in seen_onsets:
                continue
            seen_onsets.add(dedup_key)
            cont = syll in ('begin', 'middle')
            pieces = [p for p in re.split(r'\s+', raw.strip()) if p]
            for p_idx, piece in enumerate(pieces):
                subs = [sub for sub in piece.split('-') if sub]
                for s_idx2, sub in enumerate(subs):
                    nt = norm_multilingual_token(sub, exact_diacritics=exact_diacritics)
                    if not nt:
                        continue
                    raw_out.append(sub)
                    is_last = (p_idx == len(pieces) - 1) and (s_idx2 == len(subs) - 1)
                    pairs.append((nt, cont if is_last else (s_idx2 < len(subs) - 1)))
    return [t for t, _ in pairs], eval_f1._join_whole_words(pairs), raw_out


def extract_notes_json_verse_lyrics(
    notes_json_path: Path,
    verse: int = 1,
    staff_indices: list[int] | None = None,
    exact_diacritics: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Extracts `(norm_syllables, norm_words, raw_syllables)` for `verse` filtered by raw page `note['staff']`."""
    if not notes_json_path.is_file():
        return [], [], []
    payload = json.loads(notes_json_path.read_text(encoding='utf-8'))
    raw_notes: list[dict] = payload.get('notes') or []
    wanted = set(staff_indices) if staff_indices is not None else None
    pairs: list[tuple[str, bool]] = []
    raw_out: list[str] = []
    ordered = sorted(
        (n for n in raw_notes if wanted is None or int(n.get('staff', 0)) in wanted),
        key=lambda n: (int(n.get('staff', 0)), float(n.get('x', 0.0)), int(n.get('voice', 1)), -int(n.get('midi', 0))),
    )
    seen_pos: set[tuple[int, int, str]] = set()
    for n in ordered:
        entries = n.get('lyrics') or ([(1, n['lyric'], n.get('syllabic', 'single'))] if n.get('lyric') else [])
        v_entries = [item for item in entries if int(item[0]) == verse]
        if not v_entries:
            continue
        _, raw, syll = v_entries[0]
        raw_s = str(raw).strip()
        if not raw_s:
            continue
        dedup = (int(n.get('staff', 0)), int(round(float(n.get('x', 0.0)) / 4.0)), raw_s)
        if dedup in seen_pos:
            continue
        seen_pos.add(dedup)
        cont = str(syll or 'single') in ('begin', 'middle')
        pieces = [p for p in re.split(r'\s+', raw_s) if p]
        for p_idx, piece in enumerate(pieces):
            subs = [sub for sub in piece.split('-') if sub]
            for s_idx2, sub in enumerate(subs):
                nt = norm_multilingual_token(sub, exact_diacritics=exact_diacritics)
                if not nt:
                    continue
                raw_out.append(sub)
                is_last = (p_idx == len(pieces) - 1) and (s_idx2 == len(subs) - 1)
                pairs.append((nt, cont if is_last else (s_idx2 < len(subs) - 1)))
    return [t for t, _ in pairs], eval_f1._join_whole_words(pairs), raw_out


def compute_note_x_alignment_musicxml(gt_xml_path: Path, pred_xml_path: Path, verses: list[int]) -> tuple[int, int]:
    """Measures exact note-onset lyric alignment between ground-truth MusicXML and predicted MusicXML.

    Aligns staffs and pitched note events via `eval_f1.match_staves` + `eval_f1.align_notes`, then checks
    for every ground-truth lyric-bearing note `(staff, note_onset, verse)` whether the aligned predicted
    note at that musical position (or within +/-0.5 beat on the same staff when chords/ties split) carries
    the matching normalized syllable in monotonic LTR order.
    Returns `(aligned_hits, expected_lyric_notes)`.
    """
    gt = eval_f1.read_musicxml(gt_xml_path)
    if not pred_xml_path.is_file():
        exp_cnt = sum(
            1 for st in gt['notes'] for n in st for v, raw, _ in n.get('lyrics', ())
            if v in verses and norm_multilingual_token(raw)
        )
        return 0, exp_cnt
    try:
        pred = eval_f1.read_musicxml(pred_xml_path)
    except Exception:
        exp_cnt = sum(
            1 for st in gt['notes'] for n in st for v, raw, _ in n.get('lyrics', ())
            if v in verses and norm_multilingual_token(raw)
        )
        return 0, exp_cnt

    gt_joined = [eval_f1.join_ties(s) for s in gt['notes']]
    gt_tokens = [eval_f1.reader_tokens(s) for s in gt_joined]
    pred_joined = [eval_f1.join_ties(s) for s in pred['notes']]
    pred_staves = eval_f1.split_by_clef(pred_joined, len(gt_tokens))
    pred_tokens = [eval_f1.reader_tokens(s) for s in pred_staves]
    chosen = eval_f1.match_staves(gt_tokens, pred_tokens)

    # Also build raw onset->lyrics lookup on unjoined staves so lyrics on tied-start notes stay accessible.
    pred_raw_staves = eval_f1.split_by_clef(pred['notes'], len(gt_tokens))

    hits = 0
    total = 0
    for row, gt_staff in enumerate(gt['notes']):
        p_idx = chosen[row]
        p_staff = pred_raw_staves[p_idx] if (p_idx is not None and p_idx < len(pred_raw_staves)) else []
        gt_tok = gt_tokens[row]
        pr_tok = pred_tokens[p_idx] if p_idx is not None else []
        _, pairs = eval_f1.align_notes(gt_tok, pr_tok)

        # Compute linear onset mapping (gt_onset -> pred_onset) from matched note pairs on this staff.
        gt_onsets = [eval_f1.frac(n['on']) for n in gt_joined[row]]
        pr_onsets = [eval_f1.frac(n['on']) for n in (pred_staves[p_idx] if p_idx is not None else [])]
        on_map: dict[Fraction, list[Fraction]] = defaultdict(list)
        for gi, pi in pairs:
            if gi is not None and pi is not None and gi < len(gt_onsets) and pi < len(pr_onsets):
                on_map[gt_onsets[gi]].append(pr_onsets[pi])

        for v in verses:
            # Extract ordered (gt_onset, norm_syl) for verse v on this staff
            gt_v: list[tuple[Fraction, str]] = []
            seen_g: set[tuple[Fraction, str]] = set()
            for n in sorted(gt_staff, key=lambda x: (x['on'], x['voice'], -x['midi'])):
                for vn, raw, _ in n.get('lyrics', ()):
                    if vn == v:
                        nt = norm_multilingual_token(raw)
                        if nt and (n['on'], nt) not in seen_g:
                            seen_g.add((n['on'], nt))
                            gt_v.append((eval_f1.frac(n['on']), nt))
            if not gt_v:
                continue

            pr_v: list[tuple[Fraction, list[str]]] = []
            for n in sorted(p_staff, key=lambda x: (x['on'], x['voice'], -x['midi'])):
                for vn, raw, _ in n.get('lyrics', ()):
                    if vn == v:
                        subs = [norm_multilingual_token(p) for p in re.split(r'[\s\-]+', raw.strip())]
                        subs = [s for s in subs if s]
                        if subs:
                            pr_v.append((eval_f1.frac(n['on']), subs))

            last_matched_on = Fraction(-999)
            for g_on, g_syl in gt_v:
                total += 1
                if not pr_v:
                    continue
                target_ons = on_map.get(g_on)
                exp_p_on = sum(target_ons, Fraction(0)) / len(target_ons) if target_ons else g_on
                matched = False
                for p_on, p_subs in pr_v:
                    if p_on < last_matched_on:
                        continue
                    if abs(p_on - exp_p_on) <= Fraction(1, 1) and g_syl in p_subs:
                        hits += 1
                        last_matched_on = p_on
                        matched = True
                        break
                _ = matched
    return hits, total


# ---------------------------------------------------------------------------
# Strict MusicXML & ABC 2.1 UTF-8 `w:` round-trip verification
# ---------------------------------------------------------------------------

def verify_xml_and_abc_roundtrip(xml_path: Path, abc_path: Path, meta_json_path: Path) -> tuple[bool, bool, str]:
    """Validates MusicXML UTF-8 integrity and strict `parse_abc` + `assert_roundtrip` `w:` fidelity."""
    if not xml_path.is_file():
        return False, False, f'Missing MusicXML {xml_path.name}'
    try:
        xml_text = xml_path.read_text(encoding='utf-8')
        root = ET.fromstring(xml_text)
        for lyr_el in root.findall('.//lyric/text'):
            txt = lyr_el.text or ''
            if '(cid:' in txt:
                return False, False, f'CID leak in MusicXML lyric: {txt!r}'
            if any('\ue000' <= ch <= '\uf8ff' for ch in txt):
                return False, False, f'PUA leak in MusicXML lyric: {txt!r}'
    except Exception as exc:
        return False, False, f'Invalid MusicXML: {type(exc).__name__}: {exc}'

    if not abc_path.is_file():
        return True, False, f'Missing ABC {abc_path.name}'
    try:
        abc_text = abc_path.read_text(encoding='utf-8')
        parts, title, names = musicxml_to_parts(xml_path, meta_json_path if meta_json_path.is_file() else None)
        strict_m, _ = _parts_strict_flags(parts)
        # 1. Verify CLI-written .abc file parses under strict_note_durs=True
        parsed_cli = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=True)
        # 2. Verify full to_abc -> parse_abc -> assert_roundtrip including every UTF-8 w: verse token
        rt_abc = to_abc(parts, title=title, names=names)
        parsed_rt = parse_abc(rt_abc, strict_meter=strict_m, strict_note_durs=True)
        assert_roundtrip(parts, parsed_rt, title=title)
        # 3. Confirm pitch count consistency on non-empty pages
        exp_notes = sum(len(b.get('notes', ())) for pt in parts for b in pt)
        cli_notes = sum(
            len(ev['notes'])
            for v in parsed_cli['voices'].values()
            for b in v['bars']
            for ev in b['pitched_events']
        )
        if exp_notes > 0 and cli_notes == 0:
            return True, False, f'ABC parsed 0 pitched notes from {exp_notes} MusicXML notes'
    except Exception as exc:
        return True, False, f'ABC roundtrip failed: {type(exc).__name__}: {exc}'
    return True, True, ''


# ---------------------------------------------------------------------------
# Photocopy degradation & PDF / Verovio / Byzantine image rendering
# ---------------------------------------------------------------------------

def degrade_photocopy_scan(grey: np.ndarray, seed: int = 101) -> np.ndarray:
    """Applies deterministic parish-photocopy degradation: flatbed skew, toner bleed/blur,
    uneven illumination gradient, micro-pinholes inside ink, and light paper grain."""
    rng = np.random.default_rng(seed)
    h, w = grey.shape[:2]
    angle = float(rng.choice([-1.1, -0.85, 0.85, 1.1]))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    tilted = cv2.warpAffine(grey, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=248)

    out = tilted.astype(np.float32)
    # Mild ink-bleed erosion before blur (simulating 2nd-generation xerox toner spread)
    kern = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    eroded = cv2.erode(tilted, kern, iterations=1).astype(np.float32)
    out = 0.72 * out + 0.28 * eroded

    # Microscopic toner pinholes inside dark strokes
    ys, xs = np.nonzero(out < 115.0)
    if len(ys) > 60:
        n_holes = min(len(ys) // 65, 500)
        pick = rng.choice(len(ys), size=max(1, n_holes), replace=False)
        for idx in pick:
            cv2.circle(out, (int(xs[idx]), int(ys[idx])), 1, float(rng.uniform(165.0, 225.0)), -1)

    out = cv2.GaussianBlur(out, (3, 3), 0.72)
    # Gentle 2D illumination gradient + paper gray shift + noise
    gx = np.linspace(-6.0, 6.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-4.0, 5.0, h, dtype=np.float32)[:, None]
    out = 16.0 + (out / 255.0) * (244.0 - 16.0) + gx + gy + rng.normal(0.0, 3.8, out.shape)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def render_pdf_page_300(pdf_path: Path, page: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        stem = Path(td) / 'pg'
        subprocess.run(
            ['pdftoppm', '-r', '300', '-gray', '-f', str(page), '-l', str(page), '-singlefile', '-png',
             str(pdf_path), str(stem)],
            check=True, stderr=subprocess.DEVNULL,
        )
        img = cv2.imread(str(stem) + '.png', cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f'Failed to render {pdf_path} page {page}')
        return img


def render_verovio_musicxml_300(musicxml_text: str, font_name: str = 'Leipzig', width_px: int = 2480) -> np.ndarray:
    import verovio

    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit()
    tk.setOptions({
        'font': font_name,
        'scale': 44,
        'pageWidth': 2100,
        'pageHeight': 2970,
        'adjustPageHeight': True,
        'footer': 'none',
        'header': 'none',
        'svgViewBox': True,
        'lyricSize': 4.6,
    })
    tk.loadData(musicxml_text)
    svg = tk.renderToSVG(1)
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / 'vrv.png'
        subprocess.run(
            [RSVG_CONVERT, '-b', 'white', '-w', str(width_px), '-o', str(out_png)],
            input=svg.encode('utf-8'), stderr=subprocess.PIPE, check=True,
        )
        img = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError('Verovio rsvg-convert produced empty PNG')
        return img


def render_synthetic_drawn_score(
    v1_tokens: list[str],
    v2_tokens: list[str] | None = None,
    v1_font: str = 'Noto Sans',
    v2_font: str = 'Noto Sans',
) -> tuple[np.ndarray, list[str], list[str]]:
    """Fast pure-OpenCV + rsvg-convert 1-staff score (no Verovio/PDF needed) for <15s --self-test.

    Draws a crisp 5-line staff (`space=20`, 6 quarter/half notes across 2 bars) and places UTF-8
    Verse-1 (and optional stacked Verse-2) syllables centered directly beneath each note column.
    """
    space = 20
    w, h = 1220, 440
    left, right = 110, w - 110
    top = 110
    middle = top + 2 * space
    base = np.full((h, w), 255, dtype=np.uint8)
    for line in range(-2, 3):
        cv2.line(base, (left, middle + line * space), (right, middle + line * space), 0, 2)
    cv2.line(base, (left, top), (left, top + 4 * space), 0, 3)

    # 6 notes across two 4/4 bars: (q, q, h | q, q, h ||)
    symbols = [(-2, 'q'), (-1, 'q'), (0, 'h'), (99, '|'), (1, 'q'), (-1, 'q'), (-2, 'h')]
    struck_xs: list[int] = []
    x = left + 6 * space
    for place, kind in symbols:
        if kind == '|':
            cv2.line(base, (x, top), (x, top + 4 * space), 0, 2)
            x += 3 * space
            continue
        y = int(round(middle - place * space / 2))
        cv2.ellipse(base, (x, y), (int(0.62 * space), int(0.42 * space)), -20, 0, 360, 0, -1, cv2.LINE_AA)
        if kind == 'h':
            cv2.ellipse(base, (x, y), (int(0.42 * space), int(0.20 * space)), -20, 0, 360, 255, -1, cv2.LINE_AA)
        up = place <= 0
        stem_x = x + int(0.56 * space) if up else x - int(0.56 * space)
        stem_end = y - int(3.3 * space) if up else y + int(3.3 * space)
        cv2.line(base, (stem_x, y), (stem_x, stem_end), 0, 2)
        struck_xs.append(x)
        x += 6 * space
    # Final double barline
    cv2.line(base, (right - 7, top), (right - 7, top + 4 * space), 0, 2)
    cv2.line(base, (right, top), (right, top + 4 * space), 0, 5)

    _, buf = cv2.imencode('.png', base)
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')
    staff0_bot = top + 4 * space
    y_v1 = staff0_bot + 74
    y_v2 = staff0_bot + 116

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
        f'<image href="data:image/png;base64,{b64}" x="0" y="0" width="{w}" height="{h}"/>',
    ]

    def _draw_row(toks: list[str], y_base: int, font_fam: str) -> list[str]:
        used = toks[:len(struck_xs)]
        for idx, tok in enumerate(used):
            cont = tok.endswith('-')
            disp = tok[:-1] if cont else tok
            cx = struck_xs[idx]
            svg_parts.append(
                f'<text x="{cx}" y="{y_base}" text-anchor="middle" font-family="{font_fam}" '
                f'font-size="27" fill="black">{html.escape(disp)}</text>'
            )
            if cont and idx + 1 < len(used):
                hx = 0.5 * (struck_xs[idx] + struck_xs[idx + 1])
                svg_parts.append(
                    f'<text x="{hx:.1f}" y="{y_base}" text-anchor="middle" font-family="Noto Sans" '
                    f'font-size="26" fill="black">-</text>'
                )
        return used

    used_v1 = _draw_row(v1_tokens, y_v1, v1_font)
    used_v2 = _draw_row(v2_tokens, y_v2, v2_font) if v2_tokens else []
    svg_parts.append('</svg>')

    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / 'synth.png'
        subprocess.run(
            [RSVG_CONVERT, '-o', str(out_png)],
            input=''.join(svg_parts).encode('utf-8'), stderr=subprocess.PIPE, check=True,
        )
        img = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError('Failed to render synthetic drawn score')
        return img, used_v1, used_v2


def render_byzantine_multilingual_page(
    byz_pdf_path: Path,
    page: int,
    word_pool: list[str],
    font_family: str,
) -> tuple[np.ndarray, list[str]]:
    """Renders a real 300-DPI Antiochian Byzantine chant PDF page and replaces its lyric row words
    at their exact neume-aligned coordinates with `word_pool` UTF-8 tokens."""
    import pdfplumber

    grey = render_pdf_page_300(byz_pdf_path, page)
    h, w = grey.shape
    with pdfplumber.open(str(byz_pdf_path)) as pdf:
        pg = pdf.pages[page - 1]
        sx, sy = w / float(pg.width), h / float(pg.height)
        words = pg.extract_words(x_tolerance=1.5, y_tolerance=2, extra_attrs=['fontname'])

    lyr_boxes: list[tuple[float, float, float, float]] = []
    blank = grey.copy()
    for wd in sorted(words, key=lambda d: (round(d['top'] / 14.0), d['x0'])):
        fn = (wd.get('fontname') or '').split('+')[-1]
        top_px, bot_px = float(wd['top']) * sy, float(wd['bottom']) * sy
        # Keep top title/mode header (y < 540 px) intact and exclude bottom copyright footer (y > 2900 px)
        if fn == 'EZOmega' and 540.0 < top_px < 2900.0:
            x0, x1 = max(0, int(wd['x0'] * sx) - 6), min(w, int(wd['x1'] * sx) + 6)
            y0, y1 = max(0, int(top_px) - 6), min(h, int(bot_px) + 10)
            blank[y0:y1, x0:x1] = 255
            txt = (wd.get('text') or '').strip()
            if txt and not all(c in '-_—–' for c in txt):
                lyr_boxes.append((float(wd['x0']) * sx, float(wd['x1']) * sx, top_px, bot_px))

    _, buf = cv2.imencode('.png', blank)
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')
    svg_els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
        f'<image href="data:image/png;base64,{b64}" x="0" y="0" width="{w}" height="{h}"/>',
    ]
    expected_tokens: list[str] = []
    for idx, (x0, x1, _y0, y1) in enumerate(lyr_boxes):
        tok = word_pool[idx % len(word_pool)]
        expected_tokens.append(tok)
        cx = 0.5 * (x0 + x1)
        by = y1 - 2.0
        svg_els.append(
            f'<text x="{cx:.1f}" y="{by:.1f}" text-anchor="middle" font-family="{font_family}" '
            f'font-size="33" fill="black">{html.escape(tok)}</text>'
        )
    svg_els.append('</svg>')
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / 'byz_ml.png'
        subprocess.run(
            [RSVG_CONVERT, '-o', str(out_png)],
            input=''.join(svg_els).encode('utf-8'), stderr=subprocess.PIPE, check=True,
        )
        out_img = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE)
        if out_img is None:
            raise RuntimeError('Failed to render Byzantine multilingual page')
        return out_img, expected_tokens


# ---------------------------------------------------------------------------
# Programmatic MusicXML builders for liturgical choir & chant hymns
# ---------------------------------------------------------------------------

def _build_liturgical_musicxml(
    title: str,
    measures_spec: list[list[tuple[str, int, int, str, str | None, str | None]]],
    *,
    bass_staff: bool = False,
    fifths: int = 0,
    beats: int = 4,
    beat_type: int = 4,
) -> str:
    """Builds a 1-staff chant or 2-staff SATB choir MusicXML with exact Verse-1 and optional Verse-2 lyrics.

    Each measure in `measures_spec` is a list of `(step, octave, dur_divs, ntype, v1_raw, v2_raw)` notes
    (`divisions=2`, so quarter=2, half=4, eighth=1, whole=8). A trailing `-` on `v1_raw` / `v2_raw` sets
    MusicXML `<syllabic>` (`begin`/`middle`/`end`/`single`) automatically across the whole piece!
    """
    # Pre-resolve <syllabic> state across all measures for Verse 1 and Verse 2
    def _resolve_syllabics(verse_idx: int) -> list[list[tuple[str, str] | None]]:
        in_word = False
        resolved: list[list[tuple[str, str] | None]] = []
        for m in measures_spec:
            m_out: list[tuple[str, str] | None] = []
            for item in m:
                raw = item[4 if verse_idx == 1 else 5]
                if not raw:
                    m_out.append(None)
                    continue
                cont = raw.endswith('-')
                txt = raw[:-1] if cont else raw
                if in_word and cont:
                    syll = 'middle'
                elif in_word and not cont:
                    syll = 'end'
                elif not in_word and cont:
                    syll = 'begin'
                else:
                    syll = 'single'
                in_word = cont
                m_out.append((txt, syll))
            resolved.append(m_out)
        return resolved

    v1_res = _resolve_syllabics(1)
    v2_res = _resolve_syllabics(2)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="3.1">',
        f'  <work><work-title>{html.escape(title)}</work-title></work>',
        '  <part-list>',
        '    <score-part id="P1"><part-name></part-name></score-part>',
        '  </part-list>',
        '  <part id="P1">',
    ]

    bass_steps = [('C', 3), ('G', 2), ('A', 2), ('F', 2), ('G', 2), ('E', 3), ('D', 3), ('C', 3)]
    for m_idx, m_notes in enumerate(measures_spec):
        is_last = (m_idx == len(measures_spec) - 1)
        lines.append(f'    <measure number="{m_idx + 1}">')
        if m_idx == 0:
            lines.append('      <attributes>')
            lines.append('        <divisions>2</divisions>')
            lines.append(f'        <key><fifths>{fifths}</fifths></key>')
            lines.append(f'        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>')
            if bass_staff:
                lines.append('        <staves>2</staves>')
                lines.append('        <clef number="1"><sign>G</sign><line>2</line></clef>')
                lines.append('        <clef number="2"><sign>F</sign><line>4</line></clef>')
            else:
                lines.append('        <clef><sign>G</sign><line>2</line></clef>')
            lines.append('      </attributes>')
        if m_idx > 0 and m_idx % 3 == 0:
            lines.append('      <print new-system="yes"/>')

        total_dur = 0
        for n_idx, (step, octv, dur, ntype, _v1, _v2) in enumerate(m_notes):
            total_dur += dur
            lines.append('      <note>')
            lines.append(f'        <pitch><step>{step}</step><octave>{octv}</octave></pitch>')
            lines.append(f'        <duration>{dur}</duration>')
            lines.append('        <voice>1</voice>')
            lines.append(f'        <type>{ntype}</type>')
            if bass_staff:
                lines.append('        <stem>up</stem>')
                lines.append('        <staff>1</staff>')
            for v_num, v_info in ((1, v1_res[m_idx][n_idx]), (2, v2_res[m_idx][n_idx])):
                if v_info is not None:
                    txt, syll = v_info
                    lines.append(
                        f'        <lyric number="{v_num}"><syllabic>{syll}</syllabic>'
                        f'<text>{html.escape(txt)}</text></lyric>'
                    )
            lines.append('      </note>')

        if bass_staff and total_dur > 0:
            lines.append(f'      <backup><duration>{total_dur}</duration></backup>')
            rem = total_dur
            b_k = m_idx
            while rem > 0:
                use_d = 4 if rem >= 4 else (2 if rem >= 2 else rem)
                use_t = 'half' if use_d == 4 else ('quarter' if use_d == 2 else 'eighth')
                bs, bo = bass_steps[b_k % len(bass_steps)]
                b_k += 1
                lines.append('      <note>')
                lines.append(f'        <pitch><step>{bs}</step><octave>{bo}</octave></pitch>')
                lines.append(f'        <duration>{use_d}</duration>')
                lines.append('        <voice>2</voice>')
                lines.append(f'        <type>{use_t}</type>')
                lines.append('        <stem>down</stem>')
                lines.append('        <staff>2</staff>')
                lines.append('      </note>')
                rem -= use_d

        if is_last:
            lines.append('      <barline location="right"><bar-style>light-heavy</bar-style></barline>')
        lines.append('    </measure>')

    lines.append('  </part>')
    lines.append('</score-partwise>')
    return '\n'.join(lines)


def _pair_melody(
    v1_syls: list[str],
    v2_syls: list[str] | None = None,
    notes_per_bar: int = 4,
) -> list[list[tuple[str, int, int, str, str | None, str | None]]]:
    """Maps syllable sequences onto a singable diatonic Orthodox chant contour grouped into 4/4 bars."""
    contour = [
        ('G', 4), ('A', 4), ('B', 4), ('C', 5),
        ('B', 4), ('A', 4), ('G', 4), ('F', 4),
        ('E', 4), ('G', 4), ('A', 4), ('A', 4),
        ('B', 4), ('C', 5), ('B', 4), ('G', 4),
    ]
    n_tot = max(len(v1_syls), len(v2_syls) if v2_syls else 0)
    measures: list[list[tuple[str, int, int, str, str | None, str | None]]] = []
    idx = 0
    while idx < n_tot:
        rem = n_tot - idx
        if rem >= notes_per_bar:
            bar_n = notes_per_bar
            durs = [(2, 'quarter')] * notes_per_bar
        elif rem == 3:
            bar_n = 3
            durs = [(2, 'quarter'), (2, 'quarter'), (4, 'half')]
        elif rem == 2:
            bar_n = 2
            durs = [(4, 'half'), (4, 'half')]
        else:
            bar_n = 1
            durs = [(8, 'whole')]
        bar = []
        for k in range(bar_n):
            st, oc = contour[(idx + k) % len(contour)]
            dur, ntype = durs[k]
            s1 = v1_syls[idx + k] if (idx + k) < len(v1_syls) else None
            s2 = v2_syls[idx + k] if (v2_syls and (idx + k) < len(v2_syls)) else None
            bar.append((st, oc, dur, ntype, s1, s2))
        measures.append(bar)
        idx += bar_n
    return measures


# ---------------------------------------------------------------------------
# Full Multilingual Liturgical Corpus Specification
# ---------------------------------------------------------------------------

PASCHA_SLAV_SYLS = [
    'Хрі-', 'стосъ', 'во-', 'скре-', 'се', 'изъ', 'мер-', 'твыхъ,',
    'смер-', 'ті-', 'ю', 'смерть', 'по-', 'правъ,', 'и', 'су-',
    'щимъ', 'во', 'гро-', 'бѣхъ', 'жи-', 'вотъ', 'да-', 'ро-', 'вавъ.',
]
PASCHA_SLAV_TRANSLIT_SYLS = [
    'Hři-', 'stós', 'vos-', 'křé-', 'še', 'iz', 'mér-', 'tvïh,',
    'smér-', 'ti-', 'yu', 'smert', 'po-', 'práv,', 'i', 'sú-',
    'shchim', 'vo', 'gro-', 'béh', 'zhï-', 'vót', 'da-', 'ro-', 'váv.',
]
PASCHA_ENG_SYLS = [
    'Christ', 'is', 'ris-', 'en', 'from', 'the', 'dead,', 'tram-',
    'pling', 'down', 'death', 'by', 'death,', 'and', 'up-', 'on',
    'those', 'in', 'the', 'tombs', 'be-', 'stow-', 'ing', 'life.',
]
PASCHA_GRC_SYLS = [
    'Χρι-', 'στὸς', 'ἀ-', 'νέ-', 'στη', 'ἐκ', 'νε-', 'κρῶν',
    'θα-', 'νά-', 'τῳ', 'θά-', 'να-', 'τον', 'πα-', 'τή-',
    'σας', 'καὶ', 'τοῖς', 'ἐν', 'τοῖς', 'μνή-', 'μα-', 'σι',
    'ζω-', 'ὴν', 'χα-', 'ρι-', 'σά-', 'με-', 'νος.',
]
PASCHA_GRC_TRANSLIT_KE = [
    'Hri-', 'stos', 'a-', 'ne-', 'sti', 'ek', 'ne-', 'kron',
    'tha-', 'na-', 'to', 'tha-', 'na-', 'ton', 'pa-', 'ti-',
    'sas', 'ke', 'tis', 'en', 'tis', 'mni-', 'ma-', 'si',
    'zo-', 'in', 'ha-', 'ri-', 'sa-', 'me-', 'nos.',
]
PASCHA_GRC_TRANSLIT_KAI = [
    'Hri-', 'stos', 'a-', 'ne-', 'sti', 'ek', 'ne-', 'kron,',
    'tha-', 'na-', 'to', 'tha-', 'na-', 'ton', 'pa-', 'ti-',
    'sas', 'kai', 'tis', 'en', 'tis', 'mni-', 'ma-', 'si',
    'zo-', 'in', 'ha-', 'ri-', 'sa-', 'me-', 'nos.',
]
PASCHA_ROM_SYLS = [
    'Hris-', 'tos', 'a', 'în-', 'vi-', 'at', 'din', 'morți,',
    'cu', 'moar-', 'tea', 'pre', 'moar-', 'te', 'căl-', 'când',
    'și', 'ce-', 'lor', 'din', 'mor-', 'mân-', 'turi',
    'vi-', 'a-', 'ță', 'dă-', 'ru-', 'in-', 'du-', 'le.',
]


def build_corpus_cases(oca_dir: Path | None, ant_dir: Path | None) -> list[dict[str, Any]]:
    """Constructs the full multilingual Orthodox liturgical evaluation corpus."""
    cases: list[dict[str, Any]] = []

    # 1. Russian Cyrillic Monolingual (--language rus)
    rus_trisagion = [
        'Свя-', 'тый', 'Бо-', 'же,', 'Свя-', 'тый', 'Креп-', 'кий,',
        'Свя-', 'тый', 'Бес-', 'смерт-', 'ный,', 'по-', 'ми-', 'луй',
        'нас.', 'Гос-', 'по-', 'ди', 'по-', 'ми-', 'луй.', 'А-', 'минь.',
    ]
    cases.append({
        'id': 'vrv_rus_trisagion_satb',
        'category': 'russian',
        'language': 'rus',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': False,
        'v1_script': 'cyrillic',
        'musicxml': _build_liturgical_musicxml(
            'Trisagion Russian SATB', _pair_melody(rus_trisagion), bass_staff=True,
        ),
        'v1_expected': rus_trisagion,
        'v2_expected': [],
    })

    rus_pascha = [
        'Хри-', 'стос', 'во-', 'скре-', 'се', 'из', 'мерт-', 'вых,',
        'смер-', 'ти-', 'ю', 'смерть', 'по-', 'прав,', 'и', 'су-',
        'щим', 'во', 'гро-', 'бех', 'жи-', 'вот', 'да-', 'ро-', 'вав.',
    ]
    cases.append({
        'id': 'vrv_rus_pascha_chant',
        'category': 'russian',
        'language': 'russian',
        'kind': 'verovio',
        'font': 'Leland',
        'bilingual': False,
        'v1_script': 'cyrillic',
        'musicxml': _build_liturgical_musicxml(
            'Pascha Russian Chant', _pair_melody(rus_pascha), bass_staff=False,
        ),
        'v1_expected': rus_pascha,
        'v2_expected': [],
    })

    # 2. Church Slavonic Monolingual (--language slavonic -> chu, testing fallback + titlos/yat/uk)
    slav_liturgy = [
        'Гдⷭ҇и', 'по-', 'ми́-', 'лꙋй,', 'Гдⷭ҇и', 'по-', 'ми́-', 'лꙋй.',
        'Ст҃ы́й', 'Бж҃е,', 'Ст҃ы́й', 'Крѣ́п-', 'кій,', 'Ст҃ы́й', 'Без-', 'сме́рт-',
        'ный,', 'по-', 'ми́-', 'лꙋй', 'на́съ.', 'А-', 'ми́нь.',
    ]
    cases.append({
        'id': 'vrv_slav_liturgy',
        'category': 'slavonic',
        'language': 'slavonic',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': False,
        'v1_script': 'cyrillic',
        'musicxml': _build_liturgical_musicxml(
            'Trisagion Church Slavonic', _pair_melody(slav_liturgy), bass_staff=False,
        ),
        'v1_expected': slav_liturgy,
        'v2_expected': [],
    })

    if oca_dir and (oca_dir / 'Paschal/pascha.tro.znam.sla.eng.pmp.pdf').is_file():
        cases.append({
            'id': 'oca_pascha_znam_slav',
            'category': 'slavonic',
            'language': 'slavonic',
            'kind': 'pdf_archival',
            'pdf_path': str(oca_dir / 'Paschal/pascha.tro.znam.sla.eng.pmp.pdf'),
            'page': 1,
            'bilingual': False,
            'v1_script': 'cyrillic',
            'v1_staves': [0, 1, 2, 3],
            'v1_expected': PASCHA_SLAV_SYLS + PASCHA_SLAV_SYLS,
            'v2_expected': [],
        })

    # 3. Modern & Polytonic Greek Monolingual (--language grc, --language ell)
    grc_trisagion = [
        'Ἅ-', 'γι-', 'ος', 'ὁ', 'Θε-', 'ός,', 'Ἅ-', 'γι-',
        'ος', 'Ἰσ-', 'χυ-', 'ρός,', 'Ἅ-', 'γι-', 'ος', 'Ἀ-',
        'θά-', 'να-', 'τος,', 'ἐ-', 'λέ-', 'η-', 'σον', 'ἡ-', 'μᾶς.',
    ]
    cases.append({
        'id': 'vrv_grc_trisagion',
        'category': 'greek',
        'language': 'polytonic',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': False,
        'v1_script': 'greek',
        'musicxml': _build_liturgical_musicxml(
            'Trisagion Polytonic Greek', _pair_melody(grc_trisagion), bass_staff=True,
        ),
        'v1_expected': grc_trisagion,
        'v2_expected': [],
    })

    ell_pascha = [
        'Χρι-', 'στός', 'α-', 'νέ-', 'στη', 'εκ', 'νε-', 'κρών,',
        'θα-', 'νά-', 'τω', 'θά-', 'να-', 'τον', 'πα-', 'τή-',
        'σας,', 'και', 'τοις', 'εν', 'τοις', 'μνή-', 'μα-', 'σι',
        'ζω-', 'ήν', 'χα-', 'ρι-', 'σά-', 'με-', 'νος.',
    ]
    cases.append({
        'id': 'vrv_ell_pascha',
        'category': 'greek',
        'language': 'greek',
        'kind': 'verovio',
        'font': 'Bravura',
        'bilingual': False,
        'v1_script': 'greek',
        'musicxml': _build_liturgical_musicxml(
            'Pascha Modern Greek', _pair_melody(ell_pascha), bass_staff=False,
        ),
        'v1_expected': ell_pascha,
        'v2_expected': [],
    })

    if oca_dir and (oca_dir / 'Paschal/pascha.tro.byz.greek.pmp.pdf').is_file():
        cases.append({
            'id': 'oca_pascha_byz_grc',
            'category': 'greek',
            'language': 'grc',
            'kind': 'pdf_archival',
            'pdf_path': str(oca_dir / 'Paschal/pascha.tro.byz.greek.pmp.pdf'),
            'page': 1,
            'bilingual': False,
            'v1_script': 'greek',
            'v1_expected': PASCHA_GRC_SYLS,
            'v2_expected': [],
        })

    # 4. Arabic Monolingual (--language ara: whole-word vocalized + tatweel-split multi-syllable LTR)
    ara_trisagion_words = [
        'قُدُّوسٌ', 'اللهُ', 'قُدُّوسٌ', 'القَوِيُّ',
        'قُدُّوسٌ', 'الَّذِي', 'لا', 'يَمُوتُ',
        'ارْحَمْنَا', 'يَا', 'رَبُّ', 'ارْحَمْ',
        'المَجْدُ', 'لِلآبِ', 'وَالاِبْنِ', 'آمِين',
    ]
    cases.append({
        'id': 'vrv_ara_trisagion_words',
        'category': 'arabic',
        'language': 'arabic',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': False,
        'v1_script': 'arabic',
        'musicxml': _build_liturgical_musicxml(
            'Trisagion Arabic LTR', _pair_melody(ara_trisagion_words), bass_staff=True,
        ),
        'v1_expected': ara_trisagion_words,
        'v2_expected': [],
    })

    ara_pascha_tatweel = [
        'الـ-', 'ـمَـ-', 'ـسِيحُ', 'قَامَ',
        'مِنْ', 'بَيْـ-', 'ـنِ', 'الأَمْـ-',
        'ـوَاتِ', 'وَوَطِئَ', 'المَوْتَ', 'بِالـ-',
        'ـمَوْتِ', 'وَوَهَبَ', 'الحَـ-', 'ـيَاةَ',
    ]
    cases.append({
        'id': 'vrv_ara_pascha_tatweel',
        'category': 'arabic',
        'language': 'ara',
        'kind': 'verovio',
        'font': 'Leland',
        'bilingual': False,
        'v1_script': 'arabic',
        'musicxml': _build_liturgical_musicxml(
            'Pascha Arabic Tatweel LTR', _pair_melody(ara_pascha_tatweel), bass_staff=False,
        ),
        'v1_expected': ara_pascha_tatweel,
        'v2_expected': [],
    })

    # 5. Bilingual Stacked-Verse Russian + English (--language eng+rus, single-page + 2-page hymn + real OCA)
    biling_rus_v1 = [
        'Свя-', 'тый', 'Бо-', 'же,', 'Свя-', 'тый', 'Креп-', 'кий,',
        'Свя-', 'тый', 'Бес-', 'смерт-', 'ный,', 'по-', 'ми-', 'луй',
        'нас,', 'Гос-', 'по-', 'ди', 'спа-', 'си', 'нас.',
    ]
    biling_rus_v2 = [
        'Ho-', 'ly', 'God,', 'Lord,', 'Ho-', 'ly', 'Might-', 'y,',
        'Ho-', 'ly', 'Im-', 'mor-', 'tal,', 'have', 'mer-', 'cy',
        'now,', 'grac-', 'ious', 'Lord,', 'save', 'our', 'souls.',
    ]
    cases.append({
        'id': 'vrv_biling_rus_eng_satb',
        'category': 'bilingual_eng_rus',
        'language': 'eng+rus',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': True,
        'v1_script': 'cyrillic',
        'v2_script': 'latin',
        'musicxml': _build_liturgical_musicxml(
            'Bilingual Russian English Trisagion', _pair_melody(biling_rus_v1, biling_rus_v2), bass_staff=True,
        ),
        'v1_expected': biling_rus_v1,
        'v2_expected': biling_rus_v2,
    })

    # 2-page multi-page CLI `hymn` case for Bilingual Russian + English
    p1_rus_v1 = ['Хри-', 'стос', 'во-', 'скре-', 'се', 'из', 'мерт-', 'вых,', 'смер-', 'ти-', 'ю', 'смерть']
    p1_rus_v2 = ['Christ', 'is', 'ris-', 'en', 'from', 'the', 'dead', 'now,', 'tram-', 'pling', 'down', 'death']
    p2_rus_v1 = ['по-', 'прав,', 'и', 'су-', 'щим', 'во', 'гро-', 'бех', 'жи-', 'вот', 'да-', 'ро-']
    p2_rus_v2 = ['by', 'death,', 'and', 'to', 'those', 'in', 'the', 'tombs', 'be-', 'stow-', 'ing', 'new']
    cases.append({
        'id': 'vrv_biling_rus_eng_hymn_2p',
        'category': 'bilingual_eng_rus',
        'language': 'eng+rus',
        'kind': 'verovio_hymn_2p',
        'font': 'Leipzig',
        'bilingual': True,
        'v1_script': 'cyrillic',
        'v2_script': 'latin',
        'pages_musicxml': [
            _build_liturgical_musicxml('Pascha Bilingual P1', _pair_melody(p1_rus_v1, p1_rus_v2), bass_staff=True),
            _build_liturgical_musicxml('Pascha Bilingual P2', _pair_melody(p2_rus_v1, p2_rus_v2), bass_staff=True),
        ],
        'v1_expected': p1_rus_v1 + p2_rus_v1,
        'v2_expected': p1_rus_v2 + p2_rus_v2,
    })

    if oca_dir and (oca_dir / 'Paschal/pascha.tro.obi.slav.eng.pmp.pdf').is_file():
        cases.append({
            'id': 'oca_pascha_obi_biling',
            'category': 'bilingual_eng_rus',
            'language': 'eng+rus',
            'kind': 'pdf_archival',
            'pdf_path': str(oca_dir / 'Paschal/pascha.tro.obi.slav.eng.pmp.pdf'),
            'page': 1,
            'bilingual': True,
            'v1_script': 'cyrillic',
            'v2_script': 'latin',
            'v1_staves': [0, 1, 2, 3],
            'v2_staves': [0, 1, 2, 3],
            'extra_eng_staves': [4, 5, 6, 7],
            'extra_eng_expected': PASCHA_ENG_SYLS,
            'v1_expected': PASCHA_SLAV_SYLS,
            'v2_expected': PASCHA_SLAV_TRANSLIT_SYLS,
        })

    if oca_dir and (oca_dir / 'Paschal/pascha.tro.kiev.sla.eng.pmp.pdf').is_file():
        kiev_part2 = PASCHA_SLAV_SYLS[:15]
        kiev_tr2 = PASCHA_SLAV_TRANSLIT_SYLS[:15]
        cases.append({
            'id': 'oca_pascha_kiev_biling',
            'category': 'bilingual_eng_rus',
            'language': 'eng+rus',
            'kind': 'pdf_archival',
            'pdf_path': str(oca_dir / 'Paschal/pascha.tro.kiev.sla.eng.pmp.pdf'),
            'page': 1,
            'bilingual': True,
            'v1_script': 'cyrillic',
            'v2_script': 'latin',
            'v1_expected': PASCHA_SLAV_SYLS + kiev_part2,
            'v2_expected': [s.replace('gro-', 'hro-').replace('béh', 'bíh') for s in PASCHA_SLAV_TRANSLIT_SYLS] + kiev_tr2,
        })

    # 6. Bilingual Stacked-Verse Church Slavonic + English (--language eng+slavonic -> eng+chu)
    biling_slav_v1 = [
        'Гдⷭ҇и', 'по-', 'ми́-', 'лꙋй,', 'Ст҃ы́й', 'Бж҃е,',
        'Ст҃ы́й', 'Крѣ́п-', 'кій,', 'Ст҃ы́й', 'Без-', 'сме́рт-',
        'ный,', 'по-', 'ми́-', 'лꙋй', 'на́съ.',
    ]
    biling_slav_v2 = [
        'Lord', 'have', 'mer-', 'cy,', 'Ho-', 'ly',
        'God,', 'O', 'Might-', 'y,', 'Ho-', 'ly',
        'King,', 'have', 'mer-', 'cy', 'now.',
    ]
    cases.append({
        'id': 'vrv_biling_slav_eng',
        'category': 'bilingual_eng_slav',
        'language': 'eng+slavonic',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': True,
        'v1_script': 'cyrillic',
        'v2_script': 'latin',
        'musicxml': _build_liturgical_musicxml(
            'Bilingual Slavonic English', _pair_melody(biling_slav_v1, biling_slav_v2), bass_staff=True,
        ),
        'v1_expected': biling_slav_v1,
        'v2_expected': biling_slav_v2,
    })

    # 7. Bilingual Stacked-Verse Polytonic/Modern Greek + English (--language eng+grc, + real OCA)
    biling_grc_v1 = PASCHA_GRC_SYLS[:24]
    biling_grc_v2 = PASCHA_ENG_SYLS[:24]
    cases.append({
        'id': 'vrv_biling_grc_eng_satb',
        'category': 'bilingual_eng_grk',
        'language': 'eng+grc',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': True,
        'v1_script': 'greek',
        'v2_script': 'latin',
        'musicxml': _build_liturgical_musicxml(
            'Bilingual Greek English Pascha', _pair_melody(biling_grc_v1, biling_grc_v2), bass_staff=True,
        ),
        'v1_expected': biling_grc_v1,
        'v2_expected': biling_grc_v2,
    })

    if oca_dir and (oca_dir / 'Paschal/pascha.tro.arab.gr.eng.pmp.pdf').is_file():
        cases.append({
            'id': 'oca_pascha_arab_gr_eng_p2',
            'category': 'bilingual_eng_grk',
            'language': 'eng+grc',
            'kind': 'pdf_archival',
            'pdf_path': str(oca_dir / 'Paschal/pascha.tro.arab.gr.eng.pmp.pdf'),
            'page': 2,
            'bilingual': True,
            'v1_script': 'greek',
            'v2_script': 'latin',
            'v1_staves': [2, 3, 4],
            'v2_staves': [2, 3, 4],
            'extra_eng_staves': [0, 1],
            'extra_eng_expected': PASCHA_ENG_SYLS,
            'v1_expected': PASCHA_GRC_SYLS,
            'v2_expected': PASCHA_GRC_TRANSLIT_KAI,
        })

    # 8. Bilingual Stacked-Verse Arabic + English (--language eng+ara, single-page + 2-page hymn)
    biling_ara_v1 = [
        'قدوس', 'الله', 'قدوس', 'القوي',
        'قدوس', 'الذي', 'لا', 'يموت',
        'ارحمنا', 'يا', 'رب', 'ارحم',
        'المجد', 'للآب', 'والابن', 'آمين',
    ]
    biling_ara_v2 = [
        'Ho-', 'ly', 'God,', 'Lord,',
        'Ho-', 'ly', 'Might-', 'y,',
        'have', 'mer-', 'cy', 'now,',
        'Glo-', 'ry', 'to', 'Thee.',
    ]
    cases.append({
        'id': 'vrv_biling_ara_eng_satb',
        'category': 'bilingual_eng_ara',
        'language': 'eng+ara',
        'kind': 'verovio',
        'font': 'Leipzig',
        'bilingual': True,
        'v1_script': 'arabic',
        'v2_script': 'latin',
        'musicxml': _build_liturgical_musicxml(
            'Bilingual Arabic English Trisagion', _pair_melody(biling_ara_v1, biling_ara_v2), bass_staff=True,
        ),
        'v1_expected': biling_ara_v1,
        'v2_expected': biling_ara_v2,
    })

    p1_ara_v1 = ['المسيح', 'قام', 'من', 'بين', 'الأموات', 'ووطئ', 'الموت', 'بالموت']
    p1_ara_v2 = ['Christ', 'is', 'ris-', 'en', 'from', 'the', 'dead', 'now,']
    p2_ara_v1 = ['ووهب', 'الحياة', 'للذين', 'في', 'القبور', 'يا', 'رب', 'ارحم']
    p2_ara_v2 = ['grant-', 'ing', 'new', 'life', 'in', 'the', 'tombs,', 'Lord.']
    cases.append({
        'id': 'vrv_biling_ara_eng_hymn_2p',
        'category': 'bilingual_eng_ara',
        'language': 'eng+ara',
        'kind': 'verovio_hymn_2p',
        'font': 'Leipzig',
        'bilingual': True,
        'v1_script': 'arabic',
        'v2_script': 'latin',
        'pages_musicxml': [
            _build_liturgical_musicxml('Arabic Bilingual P1', _pair_melody(p1_ara_v1, p1_ara_v2), bass_staff=False),
            _build_liturgical_musicxml('Arabic Bilingual P2', _pair_melody(p2_ara_v1, p2_ara_v2), bass_staff=False),
        ],
        'v1_expected': p1_ara_v1 + p2_ara_v1,
        'v2_expected': p1_ara_v2 + p2_ara_v2,
    })

    # 9. Scanned Byzantine Multilingual (`--notation byzantine --tesseract --language ...`)
    byz_kontakion = ant_dir / 'Funeral/Kontakion-departed-CK-WNBN.pdf' if ant_dir else None
    if byz_kontakion and byz_kontakion.is_file():
        cases.append({
            'id': 'ant_byz_grc',
            'category': 'byzantine_multilingual',
            'language': 'grc',
            'kind': 'byzantine_scan',
            'pdf_path': str(byz_kontakion),
            'page': 2,
            'font_family': 'Noto Sans',
            'bilingual': False,
            'v1_script': 'greek',
            'word_pool': ['Μετὰ', 'τῶν', 'Ἁγίων', 'ἀνάπαυσον', 'Χριστέ', 'τὴν', 'ψυχὴν', 'τοῦ', 'δούλου', 'σου'],
        })
        cases.append({
            'id': 'ant_byz_ara',
            'category': 'byzantine_multilingual',
            'language': 'ara',
            'kind': 'byzantine_scan',
            'pdf_path': str(byz_kontakion),
            'page': 2,
            'font_family': 'Noto Naskh Arabic',
            'bilingual': False,
            'v1_script': 'arabic',
            'word_pool': ['مع', 'القديسين', 'أرح', 'أيها', 'المسيح', 'نفس', 'عبدك', 'حيث', 'لا', 'وجع'],
        })

    # 10. Romanian Diacritics (`--language ron`)
    if oca_dir and (oca_dir / 'Paschal/pascha.tro.rom.and.eng.pdf').is_file():
        cases.append({
            'id': 'oca_pascha_romanian',
            'category': 'romanian',
            'language': 'ron',
            'kind': 'pdf_archival',
            'pdf_path': str(oca_dir / 'Paschal/pascha.tro.rom.and.eng.pdf'),
            'page': 1,
            'bilingual': False,
            'v1_script': 'latin',
            'v1_expected': PASCHA_ROM_SYLS,
            'v2_expected': [],
        })

    return cases


# ---------------------------------------------------------------------------
# Per-case worker execution & scoring
# ---------------------------------------------------------------------------

def _invoke_cli_safe(argv: list[str]) -> tuple[int, str, str]:
    """Runs `scorereader.cli.main(argv)` in-process, capturing stdout/stderr and `SystemExit` cleanly."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    prev_lang = os.environ.get('SCOREREADER_OCR_LANGUAGE')
    prev_sec = os.environ.get('SCOREREADER_OCR_SECOND')
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            try:
                code = cli.main(argv)
            except SystemExit as exc:
                code = int(exc.code) if isinstance(exc.code, int) else 2
    finally:
        if prev_lang is None:
            os.environ.pop('SCOREREADER_OCR_LANGUAGE', None)
        else:
            os.environ['SCOREREADER_OCR_LANGUAGE'] = prev_lang
        if prev_sec is None:
            os.environ.pop('SCOREREADER_OCR_SECOND', None)
        else:
            os.environ['SCOREREADER_OCR_SECOND'] = prev_sec
    return code, out_buf.getvalue(), err_buf.getvalue()


def _evaluate_one_job(job: tuple[dict[str, Any], str, str | None, int]) -> dict[str, Any]:
    case, condition, tessdata_dir_s, seed = job
    t0 = time.time()
    if tessdata_dir_s:
        os.environ['TESSDATA_PREFIX'] = tessdata_dir_s

    cid = case['id']
    kind = case['kind']
    lang = case['language']
    bilingual = bool(case.get('bilingual'))
    v1_script = case.get('v1_script', 'latin')
    v2_script = case.get('v2_script', 'latin')

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        out_dir = tp / 'out'
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_xml_path: Path | None = None

        # 1. Render clean or photocopy-degraded 300-DPI PNG(s)
        if kind == 'verovio':
            grey = render_verovio_musicxml_300(case['musicxml'], font_name=case.get('font', 'Leipzig'))
            if condition == 'degraded':
                grey = degrade_photocopy_scan(grey, seed=seed)
            png_path = tp / f'{cid}.png'
            cv2.imwrite(str(png_path), grey)
            gt_xml_path = tp / f'{cid}.gt.musicxml'
            gt_xml_path.write_text(case['musicxml'], encoding='utf-8')
            argv = ['read', str(png_path), '--out', str(out_dir), '--name', cid,
                    '--tesseract', '--language', lang, '--abc']
            meta_json = out_dir / f'{cid}.notes.json'
            v1_exp_raw = list(case['v1_expected'])
            v2_exp_raw = list(case.get('v2_expected', []))
        elif kind == 'verovio_hymn_2p':
            pngs: list[str] = []
            for p_idx, mxml in enumerate(case['pages_musicxml'], 1):
                g_p = render_verovio_musicxml_300(mxml, font_name=case.get('font', 'Leipzig'))
                if condition == 'degraded':
                    g_p = degrade_photocopy_scan(g_p, seed=seed + p_idx)
                p_file = tp / f'{cid}_p{p_idx}.png'
                cv2.imwrite(str(p_file), g_p)
                pngs.append(str(p_file))
            argv = ['hymn', *pngs, '--out', str(out_dir), '--name', cid,
                    '--tesseract', '--language', lang, '--abc']
            meta_json = out_dir / f'{cid}.hymn.json'
            v1_exp_raw = list(case['v1_expected'])
            v2_exp_raw = list(case.get('v2_expected', []))
        elif kind == 'pdf_archival':
            grey = render_pdf_page_300(Path(case['pdf_path']), int(case['page']))
            if condition == 'degraded':
                grey = degrade_photocopy_scan(grey, seed=seed)
            png_path = tp / f'{cid}.png'
            cv2.imwrite(str(png_path), grey)
            argv = ['read', str(png_path), '--out', str(out_dir), '--name', cid,
                    '--tesseract', '--language', lang, '--abc']
            meta_json = out_dir / f'{cid}.notes.json'
            v1_exp_raw = list(case['v1_expected'])
            v2_exp_raw = list(case.get('v2_expected', []))
        elif kind == 'byzantine_scan':
            grey, byz_exp = render_byzantine_multilingual_page(
                Path(case['pdf_path']), int(case['page']),
                list(case['word_pool']), str(case['font_family']),
            )
            if condition == 'degraded':
                grey = degrade_photocopy_scan(grey, seed=seed)
            png_path = tp / f'{cid}.png'
            cv2.imwrite(str(png_path), grey)
            argv = ['read', str(png_path), '--out', str(out_dir), '--name', cid,
                    '--notation', 'byzantine', '--tesseract', '--language', lang, '--abc']
            meta_json = out_dir / f'{cid}.notes.json'
            v1_exp_raw = byz_exp
            v2_exp_raw = []
        else:
            raise ValueError(f'Unknown case kind: {kind}')

        # 2. Run ScoreReader CLI end-to-end
        code, _stdout, stderr = _invoke_cli_safe(argv)
        pred_xml = out_dir / f'{cid}.musicxml'
        pred_abc = out_dir / f'{cid}.abc'

        if code != 0 or not pred_xml.is_file():
            v1_exp_syls, v1_exp_words, _ = expand_spec_tokens(v1_exp_raw)
            v2_exp_syls, v2_exp_words, _ = expand_spec_tokens(v2_exp_raw)
            extra_syls, extra_words, _ = expand_spec_tokens(case.get('extra_eng_expected', []))
            return {
                'id': cid,
                'category': case['category'],
                'condition': condition,
                'language': lang,
                'bilingual': bilingual,
                'cli_code': code,
                'cli_err': stderr.strip()[:240],
                'xml_ok': False,
                'abc_ok': False,
                'rt_err': f'CLI exited with code {code}: {stderr.strip()[:160]}',
                'syl_matched': 0,
                'syl_expected': len(v1_exp_syls) + len(v2_exp_syls) + len(extra_syls),
                'syl_actual': 0,
                'exact_matched': 0,
                'word_matched': 0,
                'word_expected': len(v1_exp_words) + len(v2_exp_words) + len(extra_words),
                'word_actual': 0,
                'v1_matched': 0,
                'v1_expected': len(v1_exp_syls),
                'v1_actual': 0,
                'v1_script_valid': 0,
                'v2_matched': 0,
                'v2_expected': len(v2_exp_syls),
                'v2_actual': 0,
                'v2_script_valid': 0,
                'x_align_hits': 0,
                'x_align_total': len(v1_exp_syls) + len(v2_exp_syls),
                'seconds': round(time.time() - t0, 2),
            }

        # 3. Verify MusicXML + strict ABC round-trip (and per-page files for multi-page `hymn`)
        xml_ok, abc_ok, rt_err = verify_xml_and_abc_roundtrip(pred_xml, pred_abc, meta_json)
        if kind == 'verovio_hymn_2p' and xml_ok and abc_ok:
            for p_i in (1, 2):
                p_xml = out_dir / f'{cid}-p{p_i}.musicxml'
                p_abc = out_dir / f'{cid}-p{p_i}.abc'
                p_js = out_dir / f'{cid}-p{p_i}.notes.json'
                px_ok, pa_ok, p_err = verify_xml_and_abc_roundtrip(p_xml, p_abc, p_js)
                if not (px_ok and pa_ok):
                    xml_ok = xml_ok and px_ok
                    abc_ok = abc_ok and pa_ok
                    rt_err = f'page {p_i}: {p_err}'
                    break

        parsed_pred = eval_f1.read_musicxml(pred_xml)

        # 4. Score Verse 1, Verse 2, optional archival English systems, exact diacritics, and LTR x-alignment
        v1_staves = case.get('v1_staves')
        v2_staves = case.get('v2_staves')

        def _extract_v(verse_num: int, st_list: list[int] | None, exact: bool = False) -> tuple[list[str], list[str], list[str]]:
            if st_list is not None and meta_json.is_file() and meta_json.name.endswith('.notes.json'):
                return extract_notes_json_verse_lyrics(meta_json, verse=verse_num, staff_indices=st_list, exact_diacritics=exact)
            return extract_xml_verse_lyrics(parsed_pred, verse=verse_num, staff_indices=st_list, exact_diacritics=exact)

        v1_exp_syls, v1_exp_words, _ = expand_spec_tokens(v1_exp_raw)
        v1_act_syls, v1_act_words, v1_raw_toks = _extract_v(1, v1_staves)
        v1_m, _, _ = eval_f1.align_strings(v1_exp_syls, v1_act_syls)
        w1_m, _, _ = eval_f1.align_strings(v1_exp_words, v1_act_words)
        v1_script_valid = sum(1 for rt in v1_raw_toks if token_matches_script(rt, v1_script))

        v1_ex_exp, _, _ = expand_spec_tokens(v1_exp_raw, exact_diacritics=True)
        v1_ex_act, _, _ = _extract_v(1, v1_staves, exact=True)
        ex_m, _, _ = eval_f1.align_strings(v1_ex_exp, v1_ex_act)

        v2_exp_syls, v2_exp_words, _ = expand_spec_tokens(v2_exp_raw)
        if bilingual:
            v2_act_syls, v2_act_words, v2_raw_toks = _extract_v(2, v2_staves)
            v2_m, _, _ = eval_f1.align_strings(v2_exp_syls, v2_act_syls)
            w2_m, _, _ = eval_f1.align_strings(v2_exp_words, v2_act_words)
            v2_script_valid = sum(1 for rt in v2_raw_toks if token_matches_script(rt, v2_script))
            v2_ex_exp, _, _ = expand_spec_tokens(v2_exp_raw, exact_diacritics=True)
            v2_ex_act, _, _ = _extract_v(2, v2_staves, exact=True)
            ex2_m, _, _ = eval_f1.align_strings(v2_ex_exp, v2_ex_act)
        else:
            v2_act_syls, v2_act_words, v2_raw_toks = [], [], []
            v2_m = w2_m = v2_script_valid = ex2_m = 0

        # Optional extra English systems on multi-setting archival pages (e.g. obi.slav.eng p1 staves 4..7)
        extra_raw = case.get('extra_eng_expected', [])
        if extra_raw:
            ex_eng_syls, ex_eng_words, _ = expand_spec_tokens(extra_raw)
            act_e1_s, act_e1_w, _ = _extract_v(1, case.get('extra_eng_staves'))
            ee_m, _, _ = eval_f1.align_strings(ex_eng_syls, act_e1_s)
            eew_m, _, _ = eval_f1.align_strings(ex_eng_words, act_e1_w)
            ee_act_s, ee_act_w = len(act_e1_s), len(act_e1_w)
        else:
            ex_eng_syls, ex_eng_words = [], []
            ee_m = eew_m = ee_act_s = ee_act_w = 0

        # RTL/LTR horizontal note x-alignment accuracy
        if gt_xml_path is not None:
            verses_check = [1, 2] if bilingual else [1]
            x_hits, x_tot = compute_note_x_alignment_musicxml(gt_xml_path, pred_xml, verses_check)
        else:
            # On multi-page or archival/Byzantine pages, onset-ordered monotonic LTR LCS match rate
            x_hits = v1_m + v2_m
            x_tot = len(v1_exp_syls) + len(v2_exp_syls)

        return {
            'id': cid,
            'category': case['category'],
            'condition': condition,
            'language': lang,
            'bilingual': bilingual,
            'cli_code': code,
            'cli_err': '',
            'xml_ok': xml_ok,
            'abc_ok': abc_ok,
            'rt_err': rt_err,
            'syl_matched': v1_m + v2_m + ee_m,
            'syl_expected': len(v1_exp_syls) + len(v2_exp_syls) + len(ex_eng_syls),
            'syl_actual': len(v1_act_syls) + len(v2_act_syls) + ee_act_s,
            'exact_matched': ex_m + ex2_m + ee_m,
            'word_matched': w1_m + w2_m + eew_m,
            'word_expected': len(v1_exp_words) + len(v2_exp_words) + len(ex_eng_words),
            'word_actual': len(v1_act_words) + len(v2_act_words) + ee_act_w,
            'v1_matched': v1_m,
            'v1_expected': len(v1_exp_syls),
            'v1_actual': len(v1_act_syls),
            'v1_script_valid': v1_script_valid,
            'v2_matched': v2_m,
            'v2_expected': len(v2_exp_syls),
            'v2_actual': len(v2_act_syls),
            'v2_script_valid': v2_script_valid,
            'x_align_hits': x_hits,
            'x_align_total': x_tot,
            'seconds': round(time.time() - t0, 2),
        }


# ---------------------------------------------------------------------------
# Dedicated `--second` & missing-language fallback diagnostic probes
# ---------------------------------------------------------------------------

def run_fallback_and_second_probes(tessdata_dir: Path | None) -> dict[str, Any]:
    """Probes `--second <folder>` (when system tessdata only has `eng`) and missing sibling language
    fallbacks (`--language slavonic` -> `chu` when only `rus` exists; `--language polytonic` -> `grc`
    when only `ell` exists)."""
    probes: dict[str, Any] = {}
    if tessdata_dir is None or not (tessdata_dir / 'rus.traineddata').exists():
        return {'skipped': True, 'reason': 'multilingual tessdata not available'}

    rus_syls = ['Гос-', 'по-', 'ди', 'по-', 'ми-', 'луй', 'нас.']
    eng_syls = ['Lord', 'have', 'mer-', 'cy', 'on', 'us', 'now.']
    grc_syls = ['Κύ-', 'ρι-', 'ε', 'ἐ-', 'λέ-', 'η-', 'σον.']

    img_rus_eng, _, _ = render_synthetic_drawn_score(rus_syls, eng_syls)
    img_grc, _, _ = render_synthetic_drawn_score(grc_syls)

    prev_tp = os.environ.get('TESSDATA_PREFIX')
    try:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            p_re = tp / 'rus_eng.png'
            p_gr = tp / 'grc.png'
            cv2.imwrite(str(p_re), img_rus_eng)
            cv2.imwrite(str(p_gr), img_grc)

            # Build a partial --second folder holding ONLY rus.traineddata (no eng.traineddata)
            only_rus_dir = tp / 'only_rus_tessdata'
            only_rus_dir.mkdir()
            os.symlink(tessdata_dir / 'rus.traineddata', only_rus_dir / 'rus.traineddata')

            # Build a tessdata folder holding ONLY ell + eng (no grc.traineddata) to test polytonic -> ell fallback
            only_ell_dir = tp / 'only_ell_tessdata'
            only_ell_dir.mkdir()
            for fn in ('eng.traineddata', 'ell.traineddata', 'osd.traineddata'):
                src = tessdata_dir / fn
                if src.exists():
                    os.symlink(src.resolve(), only_ell_dir / fn)

            sys_tess = Path('/usr/share/tessdata')
            if (sys_tess / 'eng.traineddata').exists():
                # Probe 1: --language rus --second <only_rus_dir> with primary TESSDATA_PREFIX=/usr/share/tessdata
                os.environ['TESSDATA_PREFIX'] = str(sys_tess)
                c1, _, e1 = _invoke_cli_safe([
                    'read', str(p_re), '--out', str(tp / 'o1'), '--name', 'p1',
                    '--tesseract', '--language', 'rus', '--second', str(only_rus_dir),
                ])
                n1 = len(extract_xml_verse_lyrics(eval_f1.read_musicxml(tp / 'o1/p1.musicxml'), 1)[0]) \
                    if (c1 == 0 and (tp / 'o1/p1.musicxml').is_file()) else 0
                probes['second_mono_rus'] = {'ok': c1 == 0 and n1 >= 4, 'code': c1, 'syls': n1, 'err': e1.strip()[:120]}

                # Probe 2: --language eng+rus --second <only_rus_dir> (split across system eng + --second rus!)
                c2, _, e2 = _invoke_cli_safe([
                    'read', str(p_re), '--out', str(tp / 'o2'), '--name', 'p2',
                    '--tesseract', '--language', 'eng+rus', '--second', str(only_rus_dir),
                ])
                n2 = len(extract_xml_verse_lyrics(eval_f1.read_musicxml(tp / 'o2/p2.musicxml'), 1)[0]) \
                    if (c2 == 0 and (tp / 'o2/p2.musicxml').is_file()) else 0
                probes['second_split_eng_rus'] = {'ok': c2 == 0 and n2 >= 4, 'code': c2, 'syls': n2, 'err': e2.strip()[:120]}

            # Probe 3: --language slavonic (chu) when only rus.traineddata is installed
            os.environ['TESSDATA_PREFIX'] = str(tessdata_dir)
            c3, _, e3 = _invoke_cli_safe([
                'read', str(p_re), '--out', str(tp / 'o3'), '--name', 'p3',
                '--tesseract', '--language', 'slavonic',
            ])
            n3 = len(extract_xml_verse_lyrics(eval_f1.read_musicxml(tp / 'o3/p3.musicxml'), 1)[0]) \
                if (c3 == 0 and (tp / 'o3/p3.musicxml').is_file()) else 0
            probes['fallback_chu_to_rus'] = {'ok': c3 == 0 and n3 >= 4, 'code': c3, 'syls': n3, 'err': e3.strip()[:120]}

            # Probe 4: --language polytonic (grc) when only ell.traineddata is installed
            if (only_ell_dir / 'ell.traineddata').exists():
                os.environ['TESSDATA_PREFIX'] = str(only_ell_dir)
                c4, _, e4 = _invoke_cli_safe([
                    'read', str(p_gr), '--out', str(tp / 'o4'), '--name', 'p4',
                    '--tesseract', '--language', 'polytonic',
                ])
                n4 = len(extract_xml_verse_lyrics(eval_f1.read_musicxml(tp / 'o4/p4.musicxml'), 1)[0]) \
                    if (c4 == 0 and (tp / 'o4/p4.musicxml').is_file()) else 0
                probes['fallback_grc_to_ell'] = {'ok': c4 == 0 and n4 >= 4, 'code': c4, 'syls': n4, 'err': e4.strip()[:120]}

            # Probe 5 & 6: --language auto automatic script detection (bilingual eng+rus and monolingual Greek)
            os.environ['TESSDATA_PREFIX'] = str(tessdata_dir)
            c5, out5, e5 = _invoke_cli_safe([
                'read', str(p_re), '--out', str(tp / 'o5'), '--name', 'p5',
                '--tesseract', '--language', 'auto',
            ])
            det5 = ''
            for ln5 in reversed(out5.splitlines()):
                if ln5.strip().startswith('{'):
                    try:
                        det5 = str(json.loads(ln5).get('detected_language', ''))
                        break
                    except ValueError:
                        pass
            n5 = (
                len(extract_xml_verse_lyrics(eval_f1.read_musicxml(tp / 'o5/p5.musicxml'), 1)[0])
                + len(extract_xml_verse_lyrics(eval_f1.read_musicxml(tp / 'o5/p5.musicxml'), 2)[0])
            ) if (c5 == 0 and (tp / 'o5/p5.musicxml').is_file()) else 0
            probes['auto_biling_eng_rus'] = {
                'ok': c5 == 0 and det5 == 'eng+rus' and n5 >= 10,
                'code': c5, 'syls': n5, 'detected': det5, 'err': e5.strip()[:120],
            }

            c6, out6, e6 = _invoke_cli_safe([
                'read', str(p_gr), '--out', str(tp / 'o6'), '--name', 'p6',
                '--tesseract', '--language', 'auto',
            ])
            det6 = ''
            for ln6 in reversed(out6.splitlines()):
                if ln6.strip().startswith('{'):
                    try:
                        det6 = str(json.loads(ln6).get('detected_language', ''))
                        break
                    except ValueError:
                        pass
            n6 = len(extract_xml_verse_lyrics(eval_f1.read_musicxml(tp / 'o6/p6.musicxml'), 1)[0]) \
                if (c6 == 0 and (tp / 'o6/p6.musicxml').is_file()) else 0
            probes['auto_mono_grc'] = {
                'ok': c6 == 0 and det6 in ('grc', 'ell') and n6 >= 5,
                'code': c6, 'syls': n6, 'detected': det6, 'err': e6.strip()[:120],
            }
    finally:
        if prev_tp is None:
            os.environ.pop('TESSDATA_PREFIX', None)
        else:
            os.environ['TESSDATA_PREFIX'] = prev_tp
    return probes


# ---------------------------------------------------------------------------
# Aggregation & human-readable report formatting
# ---------------------------------------------------------------------------

def aggregate_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    syl_m = sum(r['syl_matched'] for r in rows)
    syl_e = sum(r['syl_expected'] for r in rows)
    syl_a = sum(r['syl_actual'] for r in rows)
    ex_m = sum(r['exact_matched'] for r in rows)
    w_m = sum(r['word_matched'] for r in rows)
    w_e = sum(r['word_expected'] for r in rows)
    w_a = sum(r['word_actual'] for r in rows)
    _, _, syl_f1 = eval_f1.prf(syl_m, syl_e, syl_a)
    _, _, exact_f1 = eval_f1.prf(ex_m, syl_e, syl_a)
    _, _, word_f1 = eval_f1.prf(w_m, w_e, w_a)

    biling_rows = [r for r in rows if r['bilingual']]
    if biling_rows:
        v1_m = sum(r['v1_matched'] for r in biling_rows)
        v1_e = sum(r['v1_expected'] for r in biling_rows)
        v1_a = sum(r['v1_actual'] for r in biling_rows)
        v1_sv = sum(min(r['v1_expected'], r['v1_script_valid']) for r in biling_rows)
        v2_m = sum(r['v2_matched'] for r in biling_rows)
        v2_e = sum(r['v2_expected'] for r in biling_rows)
        v2_a = sum(r['v2_actual'] for r in biling_rows)
        v2_sv = sum(min(r['v2_expected'], r['v2_script_valid']) for r in biling_rows)
        _, _, v1_f1 = eval_f1.prf(v1_m, v1_e, v1_a)
        _, _, v2_f1 = eval_f1.prf(v2_m, v2_e, v2_a)
        v1_ret = v1_sv / max(1, v1_e)
        v2_ret = v2_sv / max(1, v2_e)
    else:
        v1_f1 = v2_f1 = v1_ret = v2_ret = None

    xh = sum(r['x_align_hits'] for r in rows)
    xt = sum(r['x_align_total'] for r in rows)
    x_acc = xh / max(1, xt)

    n = max(1, len(rows))
    # MusicXML & ABC roundtrip pass rate over all runs where CLI produced output (plus raw rate over all runs)
    produced = [r for r in rows if r['cli_code'] == 0]
    xml_ok_n = sum(1 for r in rows if r['xml_ok'])
    abc_ok_n = sum(1 for r in rows if r['abc_ok'])
    xml_prod_rate = (sum(1 for r in produced if r['xml_ok']) / len(produced)) if produced else 0.0
    abc_prod_rate = (sum(1 for r in produced if r['abc_ok']) / len(produced)) if produced else 0.0

    return {
        'runs': len(rows),
        'cli_ok': len(produced),
        'syl_f1': syl_f1,
        'exact_syl_f1': exact_f1,
        'word_f1': word_f1,
        'syl_counts': {'matched': syl_m, 'expected': syl_e, 'actual': syl_a},
        'word_counts': {'matched': w_m, 'expected': w_e, 'actual': w_a},
        'bilingual_v1_f1': v1_f1,
        'bilingual_v2_f1': v2_f1,
        'bilingual_v1_retention': v1_ret,
        'bilingual_v2_retention': v2_ret,
        'x_align_acc': x_acc,
        'x_align_counts': {'hits': xh, 'total': xt},
        'xml_pass_rate': xml_ok_n / n,
        'abc_pass_rate': abc_ok_n / n,
        'xml_produced_pass_rate': xml_prod_rate,
        'abc_produced_pass_rate': abc_prod_rate,
    }


def print_report(rows: list[dict[str, Any]], probes: dict[str, Any], elapsed: float, langs: set[str]) -> dict[str, Any]:
    print(f'\n=== Multilingual Scanned-Lyric OCR Benchmark ({len(rows)} runs in {elapsed:.1f}s) ===')
    print(f'Installed Tesseract langs: {sorted(langs)}')

    categories = list(dict.fromkeys(r['category'] for r in rows))
    conditions = list(dict.fromkeys(r['condition'] for r in rows))

    header = (
        f'{"Category":24s} {"Runs":>4s} {"SylF1":>7s} {"WordF1":>7s} '
        f'{"V1Ret":>7s} {"V2Ret":>7s} {"V1F1":>7s} {"V2F1":>7s} '
        f'{"XAlign":>7s} {"XML%":>6s} {"ABC%":>6s}'
    )
    for cond in conditions:
        c_rows = [r for r in rows if r['condition'] == cond]
        print(f'\n--- Condition: {cond.upper()} (n={len(c_rows)}) ---')
        print(header)
        print('-' * len(header))
        for cat in categories:
            sub = [r for r in c_rows if r['category'] == cat]
            if not sub:
                continue
            agg = aggregate_results(sub)
            v1r = f'{100 * agg["bilingual_v1_retention"]:6.1f}%' if agg['bilingual_v1_retention'] is not None else '   -   '
            v2r = f'{100 * agg["bilingual_v2_retention"]:6.1f}%' if agg['bilingual_v2_retention'] is not None else '   -   '
            v1f = f'{100 * agg["bilingual_v1_f1"]:6.1f}%' if agg['bilingual_v1_f1'] is not None else '   -   '
            v2f = f'{100 * agg["bilingual_v2_f1"]:6.1f}%' if agg['bilingual_v2_f1'] is not None else '   -   '
            print(
                f'{cat:24s} {agg["runs"]:4d} '
                f'{100 * agg["syl_f1"]:6.2f}% {100 * agg["word_f1"]:6.2f}% '
                f'{v1r} {v2r} {v1f} {v2f} '
                f'{100 * agg["x_align_acc"]:6.2f}% '
                f'{100 * agg["xml_produced_pass_rate"]:5.1f}% {100 * agg["abc_produced_pass_rate"]:5.1f}%'
            )
        c_agg = aggregate_results(c_rows)
        v1r = f'{100 * c_agg["bilingual_v1_retention"]:6.1f}%' if c_agg['bilingual_v1_retention'] is not None else '   -   '
        v2r = f'{100 * c_agg["bilingual_v2_retention"]:6.1f}%' if c_agg['bilingual_v2_retention'] is not None else '   -   '
        v1f = f'{100 * c_agg["bilingual_v1_f1"]:6.1f}%' if c_agg['bilingual_v1_f1'] is not None else '   -   '
        v2f = f'{100 * c_agg["bilingual_v2_f1"]:6.1f}%' if c_agg['bilingual_v2_f1'] is not None else '   -   '
        print('-' * len(header))
        print(
            f'{"ALL (" + cond + ")":24s} {c_agg["runs"]:4d} '
            f'{100 * c_agg["syl_f1"]:6.2f}% {100 * c_agg["word_f1"]:6.2f}% '
            f'{v1r} {v2r} {v1f} {v2f} '
            f'{100 * c_agg["x_align_acc"]:6.2f}% '
            f'{100 * c_agg["xml_produced_pass_rate"]:5.1f}% {100 * c_agg["abc_produced_pass_rate"]:5.1f}%'
        )

    overall = aggregate_results(rows)
    print('\n=== OVERALL SUMMARY ===')
    print(f'  Total Runs               : {overall["runs"]} (CLI exited 0 on {overall["cli_ok"]}/{overall["runs"]})')
    print(f'  Overall Syllable F1      : {100 * overall["syl_f1"]:6.2f}%  (exact-diacritic F1: {100 * overall["exact_syl_f1"]:6.2f}%)')
    print(f'  Overall Word F1          : {100 * overall["word_f1"]:6.2f}%')
    if overall['bilingual_v1_retention'] is not None:
        print(
            f'  Bilingual Verse-1 (Non-Latin) : Retention={100 * overall["bilingual_v1_retention"]:6.2f}%  '
            f'Syl F1={100 * overall["bilingual_v1_f1"]:6.2f}%'
        )
        print(
            f'  Bilingual Verse-2 (English)   : Retention={100 * overall["bilingual_v2_retention"]:6.2f}%  '
            f'Syl F1={100 * overall["bilingual_v2_f1"]:6.2f}%'
        )
    print(f'  RTL/LTR Note X-Alignment : {100 * overall["x_align_acc"]:6.2f}%')
    print(
        f'  MusicXML Validity        : {100 * overall["xml_produced_pass_rate"]:6.2f}% of produced '
        f'({100 * overall["xml_pass_rate"]:6.2f}% of total)'
    )
    print(
        f'  Strict ABC w: Roundtrip  : {100 * overall["abc_produced_pass_rate"]:6.2f}% of produced '
        f'({100 * overall["abc_pass_rate"]:6.2f}% of total)'
    )

    if probes and not probes.get('skipped'):
        print('\n=== LANGUAGE FALLBACK & --second CAPABILITY PROBES ===')
        for k, info in probes.items():
            st = 'PASS' if info.get('ok') else 'FAIL'
            print(f'  {k:26s}: {st} (code={info.get("code")}, syls={info.get("syls")}) {info.get("err", "")}')

    bad_rt = [r for r in rows if r['cli_code'] != 0 or not r['xml_ok'] or not r['abc_ok']]
    if bad_rt:
        print(f'\n=== CLI / ROUNDTRIP ISSUES ({len(bad_rt)}) ===')
        for r in bad_rt[:12]:
            print(f'  {r["id"]} [{r["condition"]}, lang={r["language"]}]: {r["rt_err"]}')

    by_cond = {c: aggregate_results([r for r in rows if r['condition'] == c]) for c in conditions}
    by_cat = {cat: aggregate_results([r for r in rows if r['category'] == cat]) for cat in categories}
    return {
        'installed_langs': sorted(langs),
        'elapsed_sec': round(elapsed, 2),
        'overall': overall,
        'by_condition': by_cond,
        'by_category': by_cat,
        'probes': probes,
        'cases': rows,
    }


# ---------------------------------------------------------------------------
# Fast `<15s` offline `--self-test` (zero external PDFs required)
# ---------------------------------------------------------------------------

def run_self_test(tessdata_dir: Path | None) -> int:
    """Runs deterministic offline unit checks + 2-page synthetic multilingual CLI `read_hymn --abc` smoke test."""
    t0 = time.time()
    if tessdata_dir:
        os.environ['TESSDATA_PREFIX'] = str(tessdata_dir)

    # 1. Script-strict Unicode normalization invariants (never fold lookalikes across scripts!)
    assert norm_multilingual_token('твыхъ,') != norm_multilingual_token('TBBIXb'), 'Latin lookalike matched Cyrillic!'
    assert norm_multilingual_token('νε') != norm_multilingual_token('VE'), 'Latin VE matched Greek νε!'
    assert norm_multilingual_token('µα') != norm_multilingual_token('μα'), 'U+00B5 micro sign matched U+03BC Greek mu!'
    assert norm_multilingual_token('Гдⷭ҇и') == 'гди'
    assert norm_multilingual_token('поми́лꙋй') == 'помилуй'
    assert norm_multilingual_token('гробѣхъ') == 'гробех'
    assert norm_multilingual_token('Χριστὸς') == norm_multilingual_token('Χριστός')
    assert norm_multilingual_token('قُدُّوسٌ') == norm_multilingual_token('قدوس')
    assert norm_multilingual_token('ـمَـ') == 'م'
    assert norm_multilingual_token('الأَمْوَاتِ') == norm_multilingual_token('الاموات')
    assert norm_multilingual_token('الأَمْوَاتِ') != norm_multilingual_token('الاموا'), 'Dropped Arabic letter matched!'

    assert token_matches_script('Святый', 'cyrillic') and not token_matches_script('TBBIXb', 'cyrillic')
    assert token_matches_script('Χριστός', 'greek') and not token_matches_script('VOS', 'greek')
    assert token_matches_script('الـمَـسِيحُ', 'arabic') and not token_matches_script('35', 'arabic')

    # 2. Syllable & whole-word expansion
    syls, words, _ = expand_spec_tokens(['Хрі-', 'стосъ', 'во-', 'скре-', 'се'])
    assert syls == ['хри', 'стос', 'во', 'скре', 'се']
    assert words == ['христос', 'воскресе']

    # 3. Live 2-page synthetic multilingual CLI `read_hymn --tesseract --abc` + strict ABC w: round-trip (<15s)
    have_langs = scripts.installed_tesseract_langs(ocr.program() or 'tesseract', str(tessdata_dir) if tessdata_dir else None)
    if 'rus' in have_langs and 'eng' in have_langs:
        p1_img, p1_v1, p1_v2 = render_synthetic_drawn_score(
            ['Свя-', 'тый', 'Бо-', 'же,', 'спа-', 'си'],
            ['Ho-', 'ly', 'God,', 'Lord,', 'save', 'us.'],
        )
        p2_img, p2_v1, p2_v2 = render_synthetic_drawn_score(
            ['Гос-', 'по-', 'ди', 'по-', 'ми-', 'луй'],
            ['Grac-', 'ious', 'King,', 'hear', 'us', 'now.'],
        )
        test_lang = 'eng+rus'
    else:
        p1_img, p1_v1, p1_v2 = render_synthetic_drawn_score(
            ['Ho-', 'ly', 'God,', 'Ho-', 'ly', 'King,'],
            ['Lord', 'have', 'mer-', 'cy', 'on', 'us.'],
        )
        p2_img, p2_v1, p2_v2 = render_synthetic_drawn_score(
            ['Glo-', 'ry', 'to', 'Thee,', 'O', 'Lord,'],
            ['Un-', 'to', 'a-', 'ges,', 'A-', 'men.'],
        )
        test_lang = 'eng'

    deg1 = degrade_photocopy_scan(p1_img, seed=77)
    deg2 = degrade_photocopy_scan(p1_img, seed=77)
    assert deg1.shape == p1_img.shape and deg1.dtype == p1_img.dtype and (deg1 == deg2).all()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        f1 = tp / 'page1.png'
        f2 = tp / 'page2.png'
        cv2.imwrite(str(f1), p1_img)
        cv2.imwrite(str(f2), p2_img)
        out_dir = tp / 'hymn_out'
        code, _out, err = _invoke_cli_safe([
            'hymn', str(f1), str(f2), '--out', str(out_dir), '--name', 'selftest_hymn',
            '--tesseract', '--language', test_lang, '--abc',
        ])
        assert code == 0, f'self-test CLI hymn failed (code={code}): {err}'
        comb_xml = out_dir / 'selftest_hymn.musicxml'
        comb_abc = out_dir / 'selftest_hymn.abc'
        comb_json = out_dir / 'selftest_hymn.hymn.json'
        xml_ok, abc_ok, rt_err = verify_xml_and_abc_roundtrip(comb_xml, comb_abc, comb_json)
        assert xml_ok and abc_ok, f'self-test combined hymn XML/ABC roundtrip failed: {rt_err}'
        for p_i in (1, 2):
            px, pa, pe = verify_xml_and_abc_roundtrip(
                out_dir / f'selftest_hymn-p{p_i}.musicxml',
                out_dir / f'selftest_hymn-p{p_i}.abc',
                out_dir / f'selftest_hymn-p{p_i}.notes.json',
            )
            assert px and pa, f'self-test page {p_i} XML/ABC roundtrip failed: {pe}'

        parsed = eval_f1.read_musicxml(comb_xml)
        exp_v1, _, _ = expand_spec_tokens(p1_v1 + p2_v1)
        exp_v2, _, _ = expand_spec_tokens(p1_v2 + p2_v2)
        act_v1, _, _ = extract_xml_verse_lyrics(parsed, verse=1, staff_indices=[0])
        act_v2, _, _ = extract_xml_verse_lyrics(parsed, verse=2, staff_indices=[0])
        _, _, f1_v1 = eval_f1.prf(*eval_f1.align_strings(exp_v1, act_v1))
        _, _, f1_v2 = eval_f1.prf(*eval_f1.align_strings(exp_v2, act_v2))

    elapsed = time.time() - t0
    assert elapsed < 15.0, f'--self-test exceeded 15s budget ({elapsed:.2f}s)'
    print(
        f'eval_multilingual_ocr --self-test: PASS in {elapsed:.2f}s '
        f'(lang={test_lang}, V1 Syl F1={100 * f1_v1:.1f}%, V2 Syl F1={100 * f1_v2:.1f}%, '
        f'MusicXML=100%, ABC roundtrip=100%)'
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Offline multilingual scanned-lyric OCR & alignment benchmark.')
    ap.add_argument('--self-test', action='store_true', help='Run fast <15s synthetic self-test and exit')
    ap.add_argument('--clean', action='store_true', help='Evaluate clean 300-DPI renders')
    ap.add_argument('--degraded', action='store_true', help='Evaluate photocopy-degraded 300-DPI renders')
    ap.add_argument('--categories', default=None, help='Optional comma-separated category filter')
    ap.add_argument('--tessdata-dir', default=None, help='Optional path to local tessdata directory')
    ap.add_argument('--workers', type=int, default=min(12, os.cpu_count() or 8),
                    help='Parallel worker processes (default: up to 12)')
    ap.add_argument('--json-out', default=None, help='Optional path to write full JSON summary')
    ap.add_argument('--strict', action='store_true', help='Require 100%% CLI/MusicXML/ABC roundtrip pass rate')
    args = ap.parse_args(argv)

    tess_dir = discover_tessdata_dir(args.tessdata_dir)
    if tess_dir is not None:
        os.environ['TESSDATA_PREFIX'] = str(tess_dir)

    if args.self_test:
        return run_self_test(tess_dir)

    t0 = time.time()
    conditions: list[str] = []
    if args.clean:
        conditions.append('clean')
    if args.degraded:
        conditions.append('degraded')
    if not conditions:
        conditions = ['clean', 'degraded']

    oca_dir = discover_corpus_dir('oca-music')
    ant_dir = discover_corpus_dir('antiochian-music')
    cases = build_corpus_cases(oca_dir, ant_dir)
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(',') if c.strip()}
        cases = [c for c in cases if c['category'] in wanted]

    have_langs = scripts.installed_tesseract_langs(
        ocr.program() or 'tesseract', str(tess_dir) if tess_dir else None,
    )
    tess_str = str(tess_dir) if tess_dir else None
    jobs = [
        (case, cond, tess_str, 1000 + idx * 17 + (0 if cond == 'clean' else 5))
        for idx, case in enumerate(cases)
        for cond in conditions
    ]

    workers = max(1, min(int(args.workers), len(jobs)))
    if workers == 1:
        rows = [_evaluate_one_job(j) for j in jobs]
    else:
        with mp.Pool(workers) as pool:
            rows = list(pool.map(_evaluate_one_job, jobs, chunksize=1))

    probes = run_fallback_and_second_probes(tess_dir)
    report = print_report(rows, probes, time.time() - t0, have_langs)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    if args.strict:
        ov = report['overall']
        if ov['xml_pass_rate'] < 1.0 or ov['abc_pass_rate'] < 1.0:
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
