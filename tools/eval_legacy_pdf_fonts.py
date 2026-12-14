#!/usr/bin/env python3
"""Benchmark & archival audit for legacy non-Unicode PDF lyric font decoding and 300-DPI OCR fallback.

Verifies ScoreReader Item 1A end-to-end:
  1. Deterministic decoding of legacy non-Unicode Cyrillic/Church Slavonic (`VremyaFWF`, `CyrillicLasCC`,
     `Church-Slavonic`, Adobe `afii10017`..`afii10846`), Polytonic Greek (`GreekOldFace` `/Differences`
     PostScript glyph names, `SymbolGreek`, `SuperGreek`, `GraecaII` ASCII/PUA/stripped-`ToUnicode`,
     `Sgreek-Medium`), Romanian (`Rimes-Italic` + 4x faux-bold overlay deduplication), visual Arabic
     (`ArabicNaskhSSK`), embedded CFF (`FontFile3` Type1C / CIDFontType0C), and stripped-`ToUnicode`
     TrueType (`FontFile2` `PalatinoLinotype` `TTE*t00`, `TimesNewRoman`, partial-`ToUnicode` GID delta).
  2. Automatic 300-DPI lyric-band OCR fallback (`cli.attach_ocr_lyrics_to_vector`) when a vector PDF page's
     lyric font lacks a deterministic glyph map (e.g. unnamed Type3 bitmap font emitting `(cid:...)`) and
     `--tesseract` (`ocr=True`) is enabled — attaching OCR'd lyric rows onto the exact vector notes.
  3. Zero `(cid:...)` or Private-Use-Area (`U+E000..U+F8FF`) leaks in MusicXML, ABC 2.1, or `notes.json`,
     valid MusicXML (`xml.etree.ElementTree`), and 100% lossless `parse_abc` + `assert_roundtrip` across
     both `--self-test` (<10s, zero external files) and the OCA / Antiochian liturgical PDF archives.

100% offline. Never touches any holdout manifest.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
warnings.filterwarnings('ignore', message='.*urllib3.*chardet.*')

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger('pdfminer').setLevel(logging.ERROR)

from bench.test_abc_roundtrip import (  # noqa: E402
    _parts_strict_flags,
    assert_roundtrip,
    musicxml_to_parts,
    parse_abc,
)
from scorereader import cli, ocr, scripts, vector  # noqa: E402
from scorereader.abc_export import to_abc  # noqa: E402

SHARED_REPO = Path('/home/sweet_cicero/Projects/ScoreReader')


def discover_archive_out() -> Path | None:
    """Locates `out/` holding `oca-music/` and `antiochian-music/` (worktree or shared repo)."""
    for base in (ROOT / 'out', SHARED_REPO / 'out'):
        if (base / 'oca-music').is_dir() and (base / 'antiochian-music').is_dir():
            return base
    return None


def discover_tessdata_dir(explicit: str | None = None) -> Path | None:
    """Locates offline tessdata holding `eng`, `rus`, `ell`, `grc`, `ara`, `ron`."""
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_tp = os.environ.get('TESSDATA_PREFIX')
    if env_tp:
        cands.append(Path(env_tp))
    cands.extend([
        ROOT / 'out' / 'tools' / 'tessdata',
        SHARED_REPO / 'out' / 'tools' / 'tessdata',
        Path('/usr/share/tessdata'),
        Path('/usr/share/tesseract-ocr/5/tessdata'),
    ])
    for c in cands:
        if c.is_dir() and (c / 'eng.traineddata').is_file():
            return c
    return None


# ---------------------------------------------------------------------------
# Strict output & round-trip validators
# ---------------------------------------------------------------------------

def assert_clean_musicxml_and_abc(
    parts: list[list[dict]],
    xml_text: str,
    abc_text: str,
    notes_json_text: str = '',
    label: str = '',
) -> None:
    """Verifies 0 `(cid:)` / PUA leaks, well-formed MusicXML, and lossless strict `parse_abc` round-trip."""
    for kind, blob in (('MusicXML', xml_text), ('ABC', abc_text), ('notes.json', notes_json_text)):
        if not blob:
            continue
        assert '(cid:' not in blob, f'{label}: `(cid:...)` leaked into {kind}!'
        pua_hits = [hex(ord(ch)) for ch in blob if '\ue000' <= ch <= '\uf8ff']
        assert not pua_hits, f'{label}: Private-Use-Area chars {pua_hits[:5]} leaked into {kind}!'

    root = ET.fromstring(xml_text)
    assert root.tag == 'score-partwise', f'{label}: unexpected XML root {root.tag!r}'
    xml_notes = root.findall('.//note')
    assert xml_notes, f'{label}: MusicXML contains 0 <note> elements'

    strict_m, strict_d = _parts_strict_flags(parts)
    parsed = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=strict_d)
    assert_roundtrip(parts, parsed)


def collect_part_lyrics(parts: list[list[dict]], verse: int | None = None) -> list[str]:
    """Collects lyric tokens across all non-rest notes in `parts` (optionally filtered to `verse`)."""
    out: list[str] = []
    for part in parts:
        for bar in part:
            for note in bar.get('notes') or ():
                if note.get('rest'):
                    continue
                entries = note.get('lyrics') or ()
                if entries:
                    for v_num, txt, _syl in entries:
                        if verse is None or v_num == verse:
                            out.append(txt)
                elif (verse in (None, 1)) and note.get('lyric'):
                    out.append(note['lyric'])
    return out


# ---------------------------------------------------------------------------
# Suite 1: Deterministic unit tests (`scorereader.scripts`)
# ---------------------------------------------------------------------------

def run_unit_tests(verbose: bool = False) -> dict[str, Any]:
    """Exhaustive deterministic unit tests for `scripts.decode_ps_glyph_name` and `scripts.normalize_lyric`."""
    checks = 0

    # 1. PostScript `/Differences` & CFF glyph names (GreekOldFace, Adobe afii Cyrillic/Slavonic, AGLFN, CFF smallcaps)
    ps_cases = [
        # GreekOldFace 11 missing-ToUnicode Polytonic accents/breathings + base letters
        ('omicrongrave', 'ὸ'),
        ('alphalenis', 'ἀ'),
        ('epsilonacute', 'έ'),
        ('epsilonlenis', 'ἐ'),
        ('omegacircum', 'ῶ'),
        ('alphaacute', 'ά'),
        ('omegaiota', 'ῳ'),
        ('etaacute', 'ή'),
        ('iotagrave', 'ὶ'),
        ('iotacircum', 'ῖ'),
        ('etagrave', 'ὴ'),
        ('Alphaasperacute', 'Ἅ'),
        ('omegaperispomeniypogegrammeni', 'ῷ'),
        ('sigma1', 'ς'),
        ('Chi', 'Χ'),
        # Adobe afii10017..afii10196 Cyrillic & Old Cyrillic (yat, decimal i, fita, izhitsa)
        ('afii10017', 'А'),
        ('afii10039', 'Х'),
        ('afii10066', 'б'),
        ('afii10087', 'х'),
        ('afii10092', 'ъ'),
        ('afii10103', 'і'),
        ('afii10146', 'Ѣ'),
        ('afii10194', 'ѣ'),
        ('afii10195', 'ѳ'),
        ('afii10196', 'ѵ'),
        # Church Slavonic UCS names
        ('Her', 'Х'),
        ('slovotitlo', '\u2ded\u0487'),
        ('jat', 'ѣ'),
        # AGLFN uniXXXX / uXXXX, ligatures, CFF oldstyle digits & smallcaps
        ('uni0463', 'ѣ'),
        ('uni04350301', 'е́'),
        ('u1F00', 'ἀ'),
        ('f_f_i', 'ffi'),
        ('T_h', 'Th'),
        ('Asmall', 'A'),
        ('Eacutesmall', 'É'),
        ('sevenoldstyle', '7'),
        ('R.sc', 'R'),
        ('quotedblleft', '“'),
        ('quotedblright', '”'),
    ]
    for gname, expected in ps_cases:
        got = scripts.decode_ps_glyph_name(gname)
        assert got == expected, f'decode_ps_glyph_name({gname!r}) -> {got!r}, expected {expected!r}'
        checks += 1

    # 2. Legacy Slavonic fonts (`VremyaFWF`, `CyrillicLasCC`, `Church-Slavonic`) + idempotency
    slav_cases = [
        ('(cid:213)(cid:240)i', 'FDKDBB+VremyaFWF', 'Хрі'),
        ('æ(cid:242)(cid:238)æœ', 'FDKDBB+VremyaFWF', 'стосъ'),
        ('(cid:226)(cid:238)', 'FDKDBB+VremyaFWF', 'во'),
        ('æ(cid:234)(cid:240)(cid:229)', 'FDKDBB+VremyaFWF', 'скре'),
        ('æ(cid:229)', 'FDKDBB+VremyaFWF', 'се'),
        ('ª(cid:240)(cid:238)', 'FDKDBB+VremyaFWF', 'гро'),
        ('Æ', 'FDKDBB+VremyaFWF', 'б'),
        ('(cid:246)', 'CFNBBB+CyrillicLasCC', 'ѣ'),
        ('ıœ', 'FDKDBB+VremyaFWF', 'хъ'),
        ('Õðiñòîñú', 'VremyaFWF', 'Хрістосъ'),
        (':h1nj2c]', 'FDOBBB+Church-Slavonic', 'Хр\u2ded\u0487то́съ'),
        ('djcrh%ct', 'FDOBBB+Church-Slavonic', 'воскре́се'),
        (':h(cid:215)cnj2c]', 'Church-Slavonic', 'Хрісто́съ'),
    ]
    for raw, fn, expected in slav_cases:
        got = scripts.normalize_lyric(raw, fn)
        assert got == expected, f'normalize_lyric({raw!r}, {fn!r}) -> {got!r}, expected {expected!r}'
        # Idempotency check
        again = scripts.normalize_lyric(got, fn)
        assert again == expected, f'normalize_lyric not idempotent on ({got!r}, {fn!r}) -> {again!r}'
        checks += 1

    # 3. Legacy Greek (`SymbolGreek`, `SuperGreek`, `GraecaII`, `Sgreek-Medium`), Romanian (`Rimes-Italic`),
    #    and visual Arabic (`ArabicNaskhSSK`) + residual `(cid:)` / PUA stripping
    other_cases = [
        ('Cristo;" ajnevsth', 'SymbolGreek', 'Χριστὸς ἀνέστη'),
        ('@O Qeo;" hJmw\'n', 'SuperGreek', 'Ὁ Θεὸς ἡμῶν'),
        ('!Hsai?a"', 'SymbolGreek', 'Ἠσαΐας'),
        ('Daui?d', 'SymbolGreek', 'Δαυΐδ'),
        ('Mwu>shv"', 'SymbolGreek', 'Μωϋσής'),
        ('Mwu>sh\'"', 'SymbolGreek', 'Μωϋσῆς'),
        ('\uf043\uf065\uf069\uf076\uf072', 'BCDEEE+GraecaII,BoldItalic', 'Χείρ'),
        ('(cid:40)(cid:76)(cid:77)(cid:5)', 'SymbolGreek', 'Εἰς'),
        ('XRISTOS ANESTH', 'Sgreek-Medium', 'ΧΡΙΣΤΟΣ ΑΝΕΣΤΗ'),
        ('mor\ufb02i,', 'BLGKFA+Rimes-Italic', 'morți,'),
        ('cæl-când', 'Rimes-Italic', 'căl-când'),
        ('øi', 'Rimes-Italic', 'și'),
        ('via\ufb02æ', 'Rimes-Italic', 'viață'),
        ('ÂB³ \\ÎnÀ»A', 'ArabicNaskhSSK', 'المسيح قام'),
        ('Clean(cid:999)\ue050Word', 'TimesNewRoman', 'CleanWord'),
    ]
    for raw, fn, expected in other_cases:
        got = scripts.normalize_lyric(raw, fn)
        assert got == expected, f'normalize_lyric({raw!r}, {fn!r}) -> {got!r}, expected {expected!r}'
        again = scripts.normalize_lyric(got, fn)
        assert again == expected, f'normalize_lyric not idempotent on ({got!r}, {fn!r}) -> {again!r}'
        checks += 1

    if verbose:
        print(f'  [PASS] Unit tests: {checks} legacy font & PostScript glyph-name assertions passed.')
    return {'unit_checks': checks}


# ---------------------------------------------------------------------------
# Suite 2: Synthetic PDF 1.4 Vector Scores (Deterministic + 300-DPI Type3 OCR)
# ---------------------------------------------------------------------------

def _assemble_pdf(objects: list[bytes]) -> bytes:
    """Serializes numbered PDF indirect objects `1..N` with an exact byte-offset `xref` table."""
    buf = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f'{idx} 0 obj\n'.encode('ascii'))
        buf.extend(body)
        buf.extend(b'\nendobj\n')
    xref_pos = len(buf)
    cnt = len(objects) + 1
    buf.extend(f'xref\n0 {cnt}\n0000000000 65535 f \n'.encode('ascii'))
    for off in offsets[1:]:
        buf.extend(f'{off:010d} 00000 n \n'.encode('ascii'))
    buf.extend(
        f'trailer\n<< /Size {cnt} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n'.encode('ascii')
    )
    return bytes(buf)


def _staff_and_notes_stream_cmds() -> str:
    """Draws a 5-line treble staff (gap=7pt, y_pdf=222..250, x=60..550), 3 barlines, 4 quarter notes + 2 half notes."""
    cmds = ['0.8 w']
    for y_line in (250, 243, 236, 229, 222):
        cmds.append(f'60 {y_line} m 550 {y_line} l S')
    # Left, middle, and right barlines
    cmds.append('1.0 w')
    for bx in (60, 320, 550):
        cmds.append(f'{bx} 222 m {bx} 250 l S')
    # Upward stems at x + 8.4 (matching advance width 300/1000 * 28pt = 8.4pt)
    cmds.append('0.9 w')
    for nx in (130, 178, 226, 274, 365, 455):
        cmds.append(f'{nx + 8.4:.1f} 229 m {nx + 8.4:.1f} 254 l S')
    # Music glyphs in /F1 (Maestro WinAnsi: '&'=clef G, <CF>=quarter head, <FA>=half head)
    cmds.append('BT /F1 28 Tf 1 0 0 1 70 229 Tm (&) Tj ET')
    for nx in (130, 178, 226, 274):
        cmds.append(f'BT /F1 28 Tf 1 0 0 1 {nx} 229 Tm <CF> Tj ET')
    for nx in (365, 455):
        cmds.append(f'BT /F1 28 Tf 1 0 0 1 {nx} 229 Tm <FA> Tj ET')
    return '\n'.join(cmds)


def _font_desc_obj(font_name: bytes) -> bytes:
    return (
        b'<< /Type /FontDescriptor /FontName /' + font_name
        + b' /Flags 32 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 750 /Descent -200 /CapHeight 700 /StemV 80 >>'
    )


def build_synthetic_deterministic_pdf(dest: Path) -> None:
    """Builds a vector PDF score with `/Differences` Polytonic Greek (`omicrongrave`) + Slavonic (`jat`, `afii`)
    + 4x faux-bold `Rimes-Italic`."""
    stream_lines = [_staff_and_notes_stream_cmds()]
    # /F2: Custom Type1 with /Differences (no ToUnicode):
    #   1..4 -> Χ ρ ι - ; 5..8 -> σ τ ὸ ς (using GreekOldFace /omicrongrave!) ;
    #   9..11,4 -> г р о - ; 12..15 -> б ѣ х ъ (using Slavonic /jat + /afii!)
    syl_hex = [
        (124, '01020304'),
        (172, '05060708'),
        (220, '090A0B04'),
        (270, '0C0D0E0F'),
    ]
    for sx, hx in syl_hex:
        stream_lines.append(f'BT /F2 12 Tf 1 0 0 1 {sx} 194 Tm <{hx}> Tj ET')

    # /F3: Rimes-Italic with 4x faux-bold 0.35pt grid ('mor\x94i' -> 'morți', 'via\x94\xf1' -> 'viață')
    for dx in (0.0, 0.35):
        for dy in (0.0, 0.35):
            stream_lines.append(f'BT /F3 12 Tf 1 0 0 1 {358 + dx:.2f} {194 + dy:.2f} Tm <6D6F729469> Tj ET')
            stream_lines.append(f'BT /F3 12 Tf 1 0 0 1 {448 + dx:.2f} {194 + dy:.2f} Tm <76696194F1> Tj ET')

    content = '\n'.join(stream_lines).encode('latin1')
    tounicode_f3 = (
        b'/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n'
        b'/CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange\n'
        b'6 beginbfchar\n'
        b'<61> <0061>\n<69> <0069>\n<6D> <006D>\n<6F> <006F>\n<72> <0072>\n<76> <0076>\n'
        b'endbfchar\n'
        b'2 beginbfchar\n<94> <FB02>\n<F1> <00E6>\nendbfchar\n'
        b'endcmap CMapName currentdict /CMap defineresource pop end end'
    )
    widths_maestro = ' '.join(['300'] * 256).encode('ascii')
    widths_256 = ' '.join(['500'] * 256).encode('ascii')
    objs = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        (
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 320] '
            b'/Resources << /Font << /F1 4 0 R /F2 5 0 R /F3 6 0 R >> >> '
            b'/Contents 8 0 R >>'
        ),
        (
            b'<< /Type /Font /Subtype /Type1 /BaseFont /Maestro /Encoding /WinAnsiEncoding '
            b'/FirstChar 0 /LastChar 255 /Widths [' + widths_maestro + b'] /FontDescriptor 9 0 R >>'
        ),
        (
            b'<< /Type /Font /Subtype /Type1 /BaseFont /LegacyPolySlav '
            b'/FirstChar 0 /LastChar 255 /Widths [' + widths_256 + b'] /FontDescriptor 10 0 R '
            b'/Encoding << /Type /Encoding /Differences [ '
            b'1 /Chi /rho /iota /hyphen /sigma /tau /omicrongrave /sigma1 '
            b'/afii10068 /afii10082 /afii10080 /afii10066 /jat /afii10087 /afii10092 '
            b'] >> >>'
        ),
        (
            b'<< /Type /Font /Subtype /Type1 /BaseFont /BLGKFA+Rimes-Italic '
            b'/FirstChar 0 /LastChar 255 /Widths [' + widths_256 + b'] /FontDescriptor 11 0 R '
            b'/Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding '
            b'/Differences [ 148 /fl 241 /ae ] >> '
            b'/ToUnicode 7 0 R >>'
        ),
        b'<< /Length ' + str(len(tounicode_f3)).encode('ascii') + b' >>\nstream\n' + tounicode_f3 + b'\nendstream',
        b'<< /Length ' + str(len(content)).encode('ascii') + b' >>\nstream\n' + content + b'\nendstream',
        _font_desc_obj(b'Maestro'),
        _font_desc_obj(b'LegacyPolySlav'),
        _font_desc_obj(b'BLGKFA+Rimes-Italic'),
    ]
    dest.write_bytes(_assemble_pdf(objs))


def _render_type3_char_bitmap(ch: str) -> tuple[bytes, int]:
    """Renders a crisp 1-bit Type3 glyph image mask for character `ch` using OpenCV."""
    canvas = np.zeros((64, 48), dtype=np.uint8)
    if ch == '-':
        cv2.rectangle(canvas, (10, 34), (36, 40), 255, -1)
        adv = 36
    else:
        (tw, _), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.55, 3)
        cv2.putText(canvas, ch, (3, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.55, 255, 3, cv2.LINE_AA)
        adv = max(28, min(46, int(tw) + 6))
    # PDF ImageMask with default Decode [0 1] paints current color where bit == 0 and leaves background where bit == 1
    bits = np.where(canvas >= 96, 0, 1).astype(np.uint8)
    packed = np.packbits(bits, axis=1).tobytes()
    return packed, adv


def build_synthetic_unmapped_type3_pdf(dest: Path, pages: int = 1) -> None:
    """Builds a vector PDF score whose notes are vector Maestro while lyrics are in an unnamed Type3 bitmap font
    (no `/BaseFont`, no `/ToUnicode`, arbitrary glyph names `/g1..`) so `pdfplumber` emits `fontname='unknown'`
    and `(cid:1)..(cid:N)`, exercising ScoreReader's 300-DPI lyric-band OCR fallback on `--tesseract`."""
    alphabet = list('Lordhavemcy-')
    code_of = {ch: idx + 1 for idx, ch in enumerate(alphabet)}
    charproc_objs: list[bytes] = []
    widths = [0] * 32
    diffs_parts = [b'1']
    # Objects: 1=Catalog, 2=Pages, 3=F1(Maestro), 4=F1Descriptor, 5=F2(Type3), 6=CharProcs dict, 7..=glyph streams
    first_cp_obj = 7
    cp_dict_entries: list[bytes] = []
    for idx, ch in enumerate(alphabet):
        code = idx + 1
        gname = f'g{code}'.encode('ascii')
        diffs_parts.append(b'/' + gname)
        mask_bytes, adv = _render_type3_char_bitmap(ch)
        widths[code] = adv
        cp_stream = (
            f'{adv} 0 0 0 48 64 d1\nq 48 0 0 64 0 0 cm\nBI /W 48 /H 64 /BPC 1 /IM true\nID '.encode('ascii')
            + mask_bytes
            + b'\nEI Q'
        )
        obj_num = first_cp_obj + idx
        cp_dict_entries.append(b'/' + gname + f' {obj_num} 0 R'.encode('ascii'))
        charproc_objs.append(
            b'<< /Length ' + str(len(cp_stream)).encode('ascii') + b' >>\nstream\n' + cp_stream + b'\nendstream'
        )

    # Words aligned under the 6 vector notes at x = (130, 178, 226, 274, 365, 455)
    placed_words = [
        (120, 'Lord'),
        (168, 'have'),
        (218, 'mer'),
        (256, '-'),
        (272, 'cy'),
        (356, 'Lord'),
        (444, 'have'),
    ]
    stream_lines = [_staff_and_notes_stream_cmds()]
    for wx, word in placed_words:
        hx = ''.join(f'{code_of[c]:02X}' for c in word)
        stream_lines.append(f'BT /F2 13.5 Tf 1 0 0 1 {wx} 188 Tm <{hx}> Tj ET')
    content_bytes = '\n'.join(stream_lines).encode('latin1')

    first_page_obj = first_cp_obj + len(charproc_objs)
    content_obj_num = first_page_obj + pages
    kids_refs = ' '.join(f'{first_page_obj + p} 0 R' for p in range(pages)).encode('ascii')
    widths_bytes = ' '.join(str(w) for w in widths).encode('ascii')
    widths_maestro = ' '.join(['300'] * 256).encode('ascii')

    objs: list[bytes] = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [' + kids_refs + f'] /Count {pages} >>'.encode('ascii'),
        (
            b'<< /Type /Font /Subtype /Type1 /BaseFont /Maestro /Encoding /WinAnsiEncoding '
            b'/FirstChar 0 /LastChar 255 /Widths [' + widths_maestro + b'] /FontDescriptor 4 0 R >>'
        ),
        _font_desc_obj(b'Maestro'),
        (
            b'<< /Type /Font /Subtype /Type3 /FontBBox [0 0 48 64] '
            b'/FontMatrix [0.015625 0 0 0.015625 0 0] '
            b'/FirstChar 0 /LastChar 31 /Widths [' + widths_bytes + b'] '
            b'/Encoding << /Type /Encoding /Differences [' + b' '.join(diffs_parts) + b'] >> '
            b'/CharProcs 6 0 R >>'
        ),
        b'<< ' + b' '.join(cp_dict_entries) + b' >>',
        *charproc_objs,
    ]
    for _ in range(pages):
        objs.append(
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 320] '
            b'/Resources << /Font << /F1 3 0 R /F2 5 0 R >> >> '
            + f'/Contents {content_obj_num} 0 R >>'.encode('ascii')
        )
    objs.append(
        b'<< /Length ' + str(len(content_bytes)).encode('ascii') + b' >>\nstream\n' + content_bytes + b'\nendstream'
    )
    dest.write_bytes(_assemble_pdf(objs))


def run_synthetic_pdf_tests(tessdata_dir: Path | None = None, verbose: bool = False) -> dict[str, Any]:
    """Runs end-to-end synthetic vector PDF decoding + 300-DPI Type3 OCR fallback tests."""
    if tessdata_dir is not None:
        os.environ['TESSDATA_PREFIX'] = str(tessdata_dir)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # Test A: Deterministic `/Differences` Polytonic Greek + `afii` Slavonic + 4x faux-bold `Rimes-Italic`
        pdf_a = tmp_dir / 'synthetic_legacy_fonts.pdf'
        out_a = tmp_dir / 'out_a'
        build_synthetic_deterministic_pdf(pdf_a)
        code_a, sum_a, res_a = cli.read_one('read', pdf_a, 1, out_a, name='syn_a', ocr=False, write_abc=True)
        assert code_a == 0 and res_a is not None, f'Synthetic PDF A failed: code={code_a}'
        assert sum_a.get('symbols') == 'drawing', f'Expected vector drawing symbols, got {sum_a}'
        assert not res_a.get('needs_lyric_ocr'), f'Synthetic PDF A should not need OCR: {res_a.get("ocr_target_staves")}'

        xml_a = (out_a / 'syn_a.musicxml').read_text(encoding='utf-8')
        abc_a = (out_a / 'syn_a.abc').read_text(encoding='utf-8')
        json_a = (out_a / 'syn_a.notes.json').read_text(encoding='utf-8')
        assert_clean_musicxml_and_abc(res_a['parts'], xml_a, abc_a, json_a, label='synthetic_deterministic')

        syls_a = collect_part_lyrics(res_a['parts'], verse=1)
        expected_a = ['Χρι', 'στὸς', 'гро', 'бѣхъ', 'morți', 'viață']
        assert syls_a == expected_a, f'Synthetic PDF A lyrics {syls_a!r} != {expected_a!r}'
        if verbose:
            print(f'  [PASS] Synthetic Vector PDF A (deterministic Greek/Slavonic/faux-bold Romanian): {syls_a}')

        # Test B: Unmapped Type3 bitmap lyric font -> 0 `(cid:)` without OCR + 300-DPI OCR attachment with `--tesseract`
        pdf_b = tmp_dir / 'synthetic_unmapped_type3.pdf'
        out_b_no_ocr = tmp_dir / 'out_b_no_ocr'
        build_synthetic_unmapped_type3_pdf(pdf_b, pages=2)

        code_b0, sum_b0, res_b0 = cli.read_one('read', pdf_b, 1, out_b_no_ocr, name='syn_b0', ocr=False, write_abc=True)
        assert code_b0 == 0 and res_b0 is not None, f'Synthetic PDF B (no OCR) failed: code={code_b0}'
        assert res_b0.get('needs_lyric_ocr') is True, 'Expected needs_lyric_ocr=True on unmapped Type3 lyric PDF'
        assert sum_b0.get('syllables') == 0, f'Expected 0 digital syllables without OCR, got {sum_b0}'
        assert_clean_musicxml_and_abc(
            res_b0['parts'],
            (out_b_no_ocr / 'syn_b0.musicxml').read_text(encoding='utf-8'),
            (out_b_no_ocr / 'syn_b0.abc').read_text(encoding='utf-8'),
            (out_b_no_ocr / 'syn_b0.notes.json').read_text(encoding='utf-8'),
            label='synthetic_type3_no_ocr',
        )

        ocr_ran = False
        ocr_syls_b: list[str] = []
        if ocr.available():
            out_b_ocr = tmp_dir / 'out_b_ocr'
            lex = cli.word_list(None, ocr=True, language='eng')
            code_b1, sum_b1, res_b1 = cli.read_one(
                'read', pdf_b, 1, out_b_ocr, name='syn_b1', lex=lex, ocr=True, write_abc=True, language='eng',
            )
            assert code_b1 == 0 and res_b1 is not None, f'Synthetic PDF B (with OCR) failed: code={code_b1}'
            assert sum_b1.get('symbols') == 'drawing', f'Expected vector notes with OCR lyrics, got {sum_b1}'
            assert res_b1.get('ocr_lyrics') is True, 'Expected result["ocr_lyrics"] == True after 300-DPI fallback'
            assert int(sum_b1.get('syllables', 0)) >= 4, f'Expected >=4 OCR syllables attached, got {sum_b1}'

            xml_b1 = (out_b_ocr / 'syn_b1.musicxml').read_text(encoding='utf-8')
            abc_b1 = (out_b_ocr / 'syn_b1.abc').read_text(encoding='utf-8')
            json_b1 = (out_b_ocr / 'syn_b1.notes.json').read_text(encoding='utf-8')
            assert_clean_musicxml_and_abc(res_b1['parts'], xml_b1, abc_b1, json_b1, label='synthetic_type3_ocr_read')
            ocr_syls_b = collect_part_lyrics(res_b1['parts'], verse=1)
            joined_b = ' '.join(s.lower() for s in ocr_syls_b)
            assert 'lord' in joined_b and 'have' in joined_b, f'Unexpected OCR lyrics on Synthetic PDF B: {ocr_syls_b}'

            # Also verify multi-page `read_hymn(..., ocr=True, write_abc=True)` propagates OCR lyrics into joined hymn
            out_b_hymn = tmp_dir / 'out_b_hymn'
            code_bh, sum_bh = cli.read_hymn(
                [pdf_b], out_b_hymn, name='syn_bh', lex=lex, ocr=True, write_abc=True, language='eng',
            )
            assert code_bh == 0 and int(sum_bh.get('syllables', 0)) >= 8, f'Multi-page Type3 hymn OCR failed: {sum_bh}'
            h_parts, _, _ = musicxml_to_parts(out_b_hymn / 'syn_bh.musicxml', out_b_hymn / 'syn_bh.hymn.json')
            assert_clean_musicxml_and_abc(
                h_parts,
                (out_b_hymn / 'syn_bh.musicxml').read_text(encoding='utf-8'),
                (out_b_hymn / 'syn_bh.abc').read_text(encoding='utf-8'),
                (out_b_hymn / 'syn_bh.hymn.json').read_text(encoding='utf-8'),
                label='synthetic_type3_ocr_hymn',
            )
            ocr_ran = True
            if verbose:
                print(f'  [PASS] Synthetic Vector PDF B (300-DPI Type3 OCR fallback on vector notes): {ocr_syls_b}')

    return {'synthetic_deterministic_syls': syls_a, 'synthetic_ocr_tested': ocr_ran, 'synthetic_ocr_syls': ocr_syls_b}


# ---------------------------------------------------------------------------
# Suite 3: Full OCA & Antiochian Archival Legacy-Font Audit
# ---------------------------------------------------------------------------

def _find_archive_file(archive_out: Path, rel_or_name: str) -> Path:
    direct = archive_out / rel_or_name
    if direct.is_file():
        return direct
    matches = sorted(archive_out.rglob(Path(rel_or_name).name))
    if not matches:
        raise FileNotFoundError(f'Archive PDF not found under {archive_out}: {rel_or_name}')
    return matches[0]


def run_archival_audit(
    archive_out: Path,
    tessdata_dir: Path | None = None,
    strict: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Audits OCA & Antiochian legacy-font PDFs end-to-end (0 `(cid:)` leaks, expected UTF-8 tokens, MusicXML & ABC)."""
    if tessdata_dir is not None:
        os.environ['TESSDATA_PREFIX'] = str(tessdata_dir)

    vector_cases: list[dict[str, Any]] = [
        # 1. OCA Paschal Slavonic (`VremyaFWF` + `CyrillicLasCC` inline yat `ѣ` + `TimesNewRomanBdMS` CFF)
        {
            'path': 'oca-music/Paschal/pascha.tro.obi.slav.eng.pmp.pdf',
            'page': 1,
            'family': 'VremyaFWF+CyrillicLasCC',
            'expect_tokens': ('Хрі', 'стосъ', 'скре', 'твыхъ,', 'ті', 'бѣхъ'),
            'forbid_tokens': ('Ł', 'Æ', 'ıœ'),
        },
        {
            'path': 'oca-music/Paschal/pascha.tro.znam.sla.eng.pmp.pdf',
            'page': 1,
            'family': 'VremyaFWF+CyrillicLasCC',
            'expect_tokens': ('Хрі', 'стосъ', 'скре', 'бѣхъ'),
            'forbid_tokens': ('Ł', 'Æ', 'ıœ'),
        },
        {
            'path': 'oca-music/Paschal/pascha.tro.carp.sla.eng.pmp.pdf',
            'page': 1,
            'family': 'VremyaFWF+CyrillicLasCC',
            'expect_tokens': ('Хрі', 'стосъ', 'скре', 'бѣхъ'),
            'forbid_tokens': ('Ł', 'Æ', 'ıœ'),
        },
        {
            'path': 'oca-music/Paschal/pascha.tro.kiev.sla.eng.pmp.pdf',
            'page': 1,
            'family': 'VremyaFWF+CyrillicLasCC',
            'expect_tokens': ('Хрі', 'стосъ', 'скре', 'бѣхъ'),
            'forbid_tokens': ('Ł', 'Æ', 'ıœ'),
        },
        # 2. OCA Paschal Polytonic Greek (`GreekOldFace` `/Differences` accents/breathings/iota-subscript)
        {
            'path': 'oca-music/Paschal/pascha.tro.arab.gr.eng.pmp.pdf',
            'page': 2,
            'family': 'GreekOldFace',
            'expect_tokens': ('Χρι', 'στὸς', 'ἀ', 'νέ', 'στη', 'κρῶν', 'νά', 'τῳ', 'τοῖς', 'μνή'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/Paschal/pascha.tro.byz.greek.pmp.pdf',
            'page': 1,
            'family': 'GreekOldFace',
            'expect_tokens': ('Χρι', 'στὸς', 'ἀ', 'νέ', 'στη', 'κρῶν', 'νά', 'τῳ', 'τοῖς', 'μνή'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/Paschal/pascha.tro.byz.arabic.pmp.pdf',
            'page': 2,
            'family': 'GreekOldFace',
            'expect_tokens': ('Χρι', 'στὸς', 'ἀ', 'νέ', 'στη'),
            'forbid_tokens': (),
        },
        # 3. OCA Paschal Romanian (`Rimes-Italic` diacritics + 4x faux-bold stack deduplication)
        {
            'path': 'oca-music/Paschal/pascha.tro.rom.and.eng.pdf',
            'page': 1,
            'family': 'Rimes-Italic-FauxBold',
            'expect_tokens': ('Hris', 'tos', 'în', 'morți,'),
            'forbid_tokens': ('HHHH', 'morflli'),
        },
        # 4. OCA Stripped-ToUnicode `PalatinoLinotype` `TTE*t00` & `OptimaLTStd` CID CFF scores (previously 0 syls)
        {
            'path': 'oca-music/Dormition/08.15.communion.pdf',
            'page': 1,
            'family': 'PalatinoLinotype-TTE',
            'expect_tokens': ('will', 'ceive', 'cup', 'sal', 'tion'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/MajorFeasts/MeetingLord/02.02.magnification.pdf',
            'page': 1,
            'family': 'PalatinoLinotype-TTE',
            'expect_tokens': ('We', 'ni', 'You', 'Christ,'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/MajorFeasts/MeetingLord/02.02.magnification.znamenny.pdf',
            'page': 1,
            'family': 'PalatinoLinotype-TTE',
            'expect_tokens': ('We', 'mag', 'ni', 'fy', 'Christ,'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/MajorFeasts/TheotokosTemple/11.21.Vespers_LIC_Glory_Kievan.pdf',
            'page': 1,
            'family': 'PalatinoLinotype-TTE',
            'expect_tokens': ('Af', 'ter', 'Bride', 'God,'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/September/0908-nativitytheotokos/0908.communion_kievanarchangelsky.pdf',
            'page': 1,
            'family': 'PalatinoLinotype-TTE',
            'expect_tokens': ('will', 'ceive', 'cup', 'sal', 'tion'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/Nasts/0809-stherman-moleben.pdf',
            'page': 9,
            'family': 'PalatinoLinotype-Type0',
            'expect_tokens': ('Mag', 'ni', 'soul,', 'Lord', 'ured'),
            'forbid_tokens': (),
        },
        {
            'path': 'oca-music/Burial/burial-of-layperson.pdf',
            'page': 35,
            'family': 'OptimaLTStd-CID+PartialTU',
            'expect_tokens': ('Give', 'rest', 'Sav', 'ior,'),
            'forbid_tokens': (),
        },
        # 5. Antiochian Legacy Greek (`SymbolGreek` stripped-ToUnicode, `GraecaII` PUA/ASCII) & `TimesNewRoman` CID
        {
            'path': 'apoly-st_basil-0101-stam.pdf',
            'page': 1,
            'family': 'SymbolGreek-StrippedTU',
            'expect_tokens': ('Thy', 'sound', 'forth', 'earth,'),
            'forbid_tokens': (),
        },
        {
            'path': '03_11-apoly-st_sophronios-t4.pdf',
            'page': 1,
            'family': 'GraecaII-PUA',
            'expect_tokens': ('Thy', 'work', 'jus', 'tice'),
            'forbid_tokens': (),
        },
        {
            'path': 'apolytikion-theodore_the_branded-1227.pdf',
            'page': 1,
            'family': 'GraecaII-ASCII',
            'expect_tokens': ('Thou', 'hast', 'shown'),
            'forbid_tokens': (),
        },
        {
            'path': 'antiochian-music/Vespers/vespers-kazan-15-litany_of_fervant_supplication_p115.pdf',
            'page': 1,
            'family': 'TimesNewRoman-StrippedTU',
            'expect_tokens': ('mer', 'cy.', 'Lord', 'Almighty,'),
            'forbid_tokens': (),
        },
    ]

    results: list[dict[str, Any]] = []
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        for idx, case in enumerate(vector_cases):
            pdf_path = _find_archive_file(archive_out, case['path'])
            pno = int(case['page'])
            stem = f'arch_{idx:02d}_{pdf_path.stem}_p{pno}'
            sub_out = tmp_dir / stem
            try:
                code, summary, res = cli.read_one('read', pdf_path, pno, sub_out, name=stem, ocr=False, write_abc=True)
                assert code == 0 and res is not None, f'read_one returned code={code}'
                xml_txt = (sub_out / f'{stem}.musicxml').read_text(encoding='utf-8')
                abc_txt = (sub_out / f'{stem}.abc').read_text(encoding='utf-8')
                json_txt = (sub_out / f'{stem}.notes.json').read_text(encoding='utf-8')
                assert_clean_musicxml_and_abc(res['parts'], xml_txt, abc_txt, json_txt, label=stem)

                all_syls = collect_part_lyrics(res['parts'])
                joined = ' '.join(all_syls)
                for tok in case['expect_tokens']:
                    assert tok in all_syls or tok in joined, (
                        f'{pdf_path.name} p{pno}: missing expected token {tok!r} in {all_syls[:25]}'
                    )
                for bad in case['forbid_tokens']:
                    assert bad not in joined, f'{pdf_path.name} p{pno}: forbidden mojibake {bad!r} present in lyrics!'

                rec = {
                    'file': pdf_path.name,
                    'page': pno,
                    'family': case['family'],
                    'notes': int(summary.get('notes', 0)),
                    'syllables': int(summary.get('syllables', 0)),
                    'sample_lyrics': all_syls[:12],
                    'status': 'PASS',
                }
                results.append(rec)
                if verbose:
                    print(
                        f"  [PASS] {pdf_path.name} p{pno} [{case['family']}]: "
                        f"notes={rec['notes']} syls={rec['syllables']} sample={rec['sample_lyrics'][:8]}"
                    )
            except Exception as exc:
                msg = f"{pdf_path.name} p{pno} [{case['family']}]: {exc}"
                failures.append(msg)
                results.append({'file': pdf_path.name, 'page': pno, 'family': case['family'], 'status': 'FAIL', 'error': str(exc)})
                if verbose:
                    print(f'  [FAIL] {msg}')

        # Also audit `pascha.tro.gal1.sla.eng.pmp.pdf` & `pascha.tro.gal2.sla.eng.pmp.pdf` (Type3 bitmap music + lyrics
        # on pp. 1-2 -> automatic 300-DPI OMR + bilingual `eng+slavonic` Tesseract OCR, plus vector on gal2 pp. 3-4!)
        if ocr.available():
            for gal_name in ('pascha.tro.gal1.sla.eng.pmp.pdf', 'pascha.tro.gal2.sla.eng.pmp.pdf'):
                gal_path = _find_archive_file(archive_out, f'oca-music/Paschal/{gal_name}')
                gal_stem = gal_path.stem
                gal_out = tmp_dir / gal_stem
                try:
                    lex = cli.word_list(None, ocr=True, language='eng+slavonic')
                    code_g, sum_g = cli.read_hymn(
                        [gal_path], gal_out, name=gal_stem, lex=lex, ocr=True,
                        write_abc=True, language='eng+slavonic',
                    )
                    assert code_g == 0 and int(sum_g.get('syllables', 0)) >= 25, (
                        f'{gal_name}: expected >=25 syllables via 300-DPI OMR+OCR, got {sum_g}'
                    )
                    g_xml = (gal_out / f'{gal_stem}.musicxml').read_text(encoding='utf-8')
                    g_abc = (gal_out / f'{gal_stem}.abc').read_text(encoding='utf-8')
                    g_json = (gal_out / f'{gal_stem}.hymn.json').read_text(encoding='utf-8')
                    g_parts, _, _ = musicxml_to_parts(gal_out / f'{gal_stem}.musicxml', gal_out / f'{gal_stem}.hymn.json')
                    assert_clean_musicxml_and_abc(g_parts, g_xml, g_abc, g_json, label=gal_stem)
                    g_syls = collect_part_lyrics(g_parts)
                    has_cyr = any(scripts._is_cyrillic_char(c) for w in g_syls for c in w)
                    has_lat = any('a' <= c.lower() <= 'z' for w in g_syls for c in w)
                    assert has_cyr and has_lat, f'{gal_name}: expected bilingual Cyrillic + English lyrics, got {g_syls[:20]}'
                    rec_g = {
                        'file': gal_name,
                        'page': 'all',
                        'family': 'Type3-OMR+Bilingual-OCR',
                        'notes': int(sum_g.get('notes', 0)),
                        'syllables': int(sum_g.get('syllables', 0)),
                        'sample_lyrics': g_syls[:12],
                        'status': 'PASS',
                    }
                    results.append(rec_g)
                    if verbose:
                        print(
                            f"  [PASS] {gal_name} [Type3-OMR+Bilingual-OCR]: "
                            f"notes={rec_g['notes']} syls={rec_g['syllables']} sample={rec_g['sample_lyrics'][:8]}"
                        )
                except Exception as exc:
                    msg = f'{gal_name} [Type3-OMR+Bilingual-OCR]: {exc}'
                    failures.append(msg)
                    results.append({'file': gal_name, 'page': 'all', 'family': 'Type3-OMR+Bilingual-OCR', 'status': 'FAIL', 'error': str(exc)})
                    if verbose:
                        print(f'  [FAIL] {msg}')

    if strict and failures:
        raise AssertionError(f'{len(failures)} archival legacy-font checks failed:\n  ' + '\n  '.join(failures))

    return {
        'audited': len(results),
        'passed': sum(1 for r in results if r['status'] == 'PASS'),
        'failed': len(failures),
        'failures': failures,
        'results': results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Evaluate legacy non-Unicode PDF font decoding & 300-DPI OCR fallback.')
    parser.add_argument('--self-test', action='store_true', help='Run fast (<10s) self-contained unit + synthetic PDF tests.')
    parser.add_argument('--strict', action='store_true', help='Exit non-zero if any archival audit check fails.')
    parser.add_argument('--tessdata', default=None, help='Optional path to offline tessdata directory.')
    parser.add_argument('--json-out', default=None, help='Optional path to write JSON summary report.')
    parser.add_argument('--quiet', action='store_true', help='Suppress per-case PASS lines.')
    args = parser.parse_args(argv)

    t0 = time.time()
    verbose = not args.quiet
    tess_dir = discover_tessdata_dir(args.tessdata)

    if verbose:
        print('=== ScoreReader Legacy PDF Font & 300-DPI OCR Fallback Evaluation ===')
    unit_res = run_unit_tests(verbose=verbose)
    syn_res = run_synthetic_pdf_tests(tessdata_dir=tess_dir, verbose=verbose)

    report: dict[str, Any] = {
        'mode': 'self-test' if args.self_test else 'full',
        **unit_res,
        **syn_res,
    }

    if not args.self_test:
        arch_out = discover_archive_out()
        if arch_out is None:
            print('Archive directory out/{oca-music,antiochian-music} not found; skipping archival audit.', file=sys.stderr)
            if args.strict:
                return 1
        else:
            arch_res = run_archival_audit(arch_out, tessdata_dir=tess_dir, strict=args.strict, verbose=verbose)
            report['archival_audit'] = arch_res
            if arch_res['failed'] > 0:
                report['elapsed_s'] = round(time.time() - t0, 2)
                if args.json_out:
                    Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
                return 1

    elapsed = round(time.time() - t0, 2)
    report['elapsed_s'] = elapsed
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    if verbose:
        arch_msg = ''
        if 'archival_audit' in report:
            aa = report['archival_audit']
            arch_msg = f", archival={aa['passed']}/{aa['audited']} PASS"
        print(
            f"=== ALL LEGACY PDF FONT CHECKS PASSED in {elapsed:.2f}s "
            f"(unit={unit_res['unit_checks']}, synthetic_ocr={syn_res['synthetic_ocr_tested']}{arch_msg}) ==="
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
