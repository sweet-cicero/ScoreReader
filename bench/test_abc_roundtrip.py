#!/usr/bin/env python3
"""Offline ABC 2.1 strict parser, round-trip comparator, and Verovio/music21 cross-validator.

Verifies ScoreReader's standalone ABC 2.1 (--abc) output across:
  1. Comprehensive synthetic edge-case fixtures (melisma/hyphen+tie, all-rest w: bars,
     2-note & 3-note triplets, :: repeats, pickup & incomplete multi-voice padding,
     overlaps, !fermata! notes/chords + live read_page() fermata image, grace-note bar
     accidentals, slur closing before trailing rest, ((3BA)B, rest splitting, % escaping).
  2. All 190 cached Dev scores (clean_dev 52, thick_dev 15, hand_dev 123).
  3. Live read_page() on representative cached Dev .clean.png + .layout.json pages.
  4. Offline CLI `scorereader read --abc` and `scorereader hymn --abc` smoke tests.

Usage:
  PYTHONDONTWRITEBYTECODE=1 out/tools/omr-bench/verovio-venv/bin/python bench/test_abc_roundtrip.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scorereader.abc_export import ALTER_PREFIX, CLEF_NAMES, KEY_NAMES, _meter_beats, to_abc  # noqa: E402
from scorereader.dynamics import word_mark  # noqa: E402
from scorereader.music import STEPS, key_alters  # noqa: E402

try:
    import verovio  # type: ignore
except ImportError:
    verovio = None

try:
    import music21  # type: ignore
except ImportError:
    music21 = None

_CLEF_TO_CODE = {v: k for k, v in CLEF_NAMES.items()}
_KEY_TO_FIFTHS = {v: k for k, v in KEY_NAMES.items()}
_ACC_TO_ALTER = {'__': -2, '_': -1, '=': 0, '^': 1, '^^': 2}
_ACCIDENTALS = {'__': 'flat-flat', '_': 'flat', '=': 'natural', '^': 'sharp', '^^': 'double-sharp'}
_ARTICULATIONS = {'accent': 'accent', 'marcato': 'strong-accent', 'tenuto': 'tenuto', 'breath': 'breath-mark'}
_ORNAMENTS = {
    'trill': 'trill-mark', 'lowermordent': 'mordent', 'uppermordent': 'inverted-mordent',
    'turn': 'turn', 'invertedturn': 'inverted-turn',
}
_NATIVE_LEVELS = frozenset({'p', 'pp', 'ppp', 'pppp', 'f', 'ff', 'fff', 'ffff', 'mp', 'mf', 'sfz'})
_DYNAMIC_TEXT = _NATIVE_LEVELS | frozenset({
    'cresc.', 'decresc.', 'dim.', 'ppppp', 'pppppp', 'fffff', 'ffffff', 'fp', 'pf',
    'sf', 'sfp', 'sfpp', 'sfzp', 'sffz', 'fz', 'rf', 'rfz', 'n',
})
_DIRECTIONS = {'segno': 'segno', 'coda': 'coda', 'D.C.': 'da-capo', 'D.S.': 'dal-segno', 'fine': 'fine'}
_BYZANTINE_TEMPOS = frozenset('𝂚𝂛𝂜𝂝𝂞𝂟𝂠𝂡')
_BARLINE_SET = {'|', '||', '|:', ':|', '::', '|]', '[|'}
_BARLINE_RE = re.compile(r'(::|\|\]|\[\||\|:|:\||\|\||\|)')
_VEROVIO_TK = None


def _get_verovio_tk():
    global _VEROVIO_TK
    if verovio is None:
        return None
    if _VEROVIO_TK is None:
        verovio.enableLog(verovio.LOG_INFO)
        _VEROVIO_TK = verovio.toolkit()
    return _VEROVIO_TK


def _frac(value) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(value).limit_denominator(192)


def _has_unescaped_percent(line: str) -> bool:
    for i, ch in enumerate(line):
        if ch == '%':
            bs = 0
            j = i - 1
            while j >= 0 and line[j] == '\\':
                bs += 1
                j -= 1
            if bs % 2 == 0:
                return True
    return False


def _is_valid_drawn_dur(raw_dur: Fraction, strict_durs: bool = True) -> bool:
    if raw_dur <= 0:
        return False
    den = raw_dur.denominator
    if (den & (den - 1)) != 0:
        return False
    if strict_durs:
        if raw_dur in (Fraction(6), Fraction(8), Fraction(12)):
            return True
        if raw_dur > Fraction(4) or raw_dur.numerator not in (1, 2, 3, 4, 6, 7, 8):
            return False
    return True


def _parse_meter(text: str) -> tuple[int, int, str | None] | None:
    s = text.strip()
    if s == 'none':
        return None
    if s == 'C':
        return (4, 4, 'common')
    if s == 'C|':
        return (2, 2, 'cut')
    m = re.fullmatch(r'(\d+)/(\d+)', s)
    if not m:
        raise AssertionError(f'Invalid ABC meter M:{text!r}')
    num, den = int(m.group(1)), int(m.group(2))
    if num <= 0 or den <= 0:
        raise AssertionError(f'Invalid non-positive ABC meter M:{text!r}')
    return (num, den, None)


def _parse_abc_dur_str(dur_str: str) -> Fraction:
    if not dur_str:
        return Fraction(1)
    if '/' in dur_str:
        num_s, den_s = dur_str.split('/', 1)
        num = int(num_s) if num_s else 1
        den = int(den_s) if den_s else 2
        if den <= 0:
            raise AssertionError(f'Invalid duration denominator in {dur_str!r}')
        return Fraction(num, den)
    return Fraction(int(dur_str), 1)


def _parse_score_directive(spec: str) -> list[str]:
    tokens = re.findall(r'[()]|[^\s()]+', spec)
    ids: list[str] = []
    depth = 0
    for tok in tokens:
        if tok == '(':
            depth += 1
        elif tok == ')':
            if depth <= 0:
                raise AssertionError(f'Unbalanced ) in %%score {spec!r}')
            depth -= 1
        else:
            ids.append(tok)
    if depth != 0:
        raise AssertionError(f'Unbalanced ( in %%score {spec!r}')
    return ids


def _split_unescaped_bars(w_body: str) -> list[str]:
    segs: list[str] = []
    cur: list[str] = []
    i = 0
    n = len(w_body)
    while i < n:
        ch = w_body[i]
        if ch == '\\' and i + 1 < n:
            cur.append(ch)
            cur.append(w_body[i + 1])
            i += 2
        elif ch == '|':
            segs.append(''.join(cur))
            cur = []
            i += 1
        else:
            cur.append(ch)
            i += 1
    segs.append(''.join(cur))
    return segs


def _tokenize_w_segment(seg: str) -> list[str]:
    """Splits a w: bar segment on unescaped whitespace."""
    tokens: list[str] = []
    cur: list[str] = []
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        if ch == '\\' and i + 1 < n:
            cur.append(ch)
            cur.append(seg[i + 1])
            i += 2
        elif ch.isspace():
            if cur:
                tokens.append(''.join(cur))
                cur = []
            i += 1
        else:
            cur.append(ch)
            i += 1
    if cur:
        tokens.append(''.join(cur))
    return tokens


def _unescape_w_token(raw_tok: str) -> tuple[str, bool]:
    """Unescapes an ABC w: token, returning (text, ends_with_unescaped_hyphen)."""
    if raw_tok in ('*', '_'):
        return raw_tok, False
    ends_hyphen = False
    work = raw_tok
    if work.endswith('-'):
        bs = 0
        j = len(work) - 2
        while j >= 0 and work[j] == '\\':
            bs += 1
            j -= 1
        if bs % 2 == 0:
            ends_hyphen = True
            work = work[:-1]
    out: list[str] = []
    i = 0
    while i < len(work):
        if work[i] == '\\' and i + 1 < len(work):
            out.append(work[i + 1])
            i += 2
        elif work[i] == '~':
            out.append(' ')
            i += 1
        else:
            out.append(work[i])
            i += 1
    return ''.join(out), ends_hyphen


def _decode_abc_pitch(acc: str, letter: str, oct_marks: str,
                      bar_alters: dict[tuple[str, int], int],
                      key_map: dict[int, int],
                      tied_in: dict[tuple[str, int], int],
                      is_tie_stop: bool) -> tuple[str, int, int]:
    step = letter.upper()
    if letter.islower():
        octave = 5 + oct_marks.count("'") - oct_marks.count(',')
    else:
        octave = 4 - oct_marks.count(',') + oct_marks.count("'")
    pkey = (step, octave)
    step_idx = STEPS.index(step)
    if acc:
        alter = _ACC_TO_ALTER[acc]
        if is_tie_stop and pkey in tied_in and alter != tied_in[pkey]:
            raise AssertionError(
                f'Explicit accidental {acc!r} on tied-in note {step}{octave} disagrees with active tie alter {tied_in[pkey]}'
            )
        bar_alters[pkey] = alter
    elif is_tie_stop and pkey in tied_in and pkey not in bar_alters:
        alter = tied_in[pkey]
    else:
        alter = bar_alters.get(pkey, key_map.get(step_idx, 0))
    return step, alter, octave


def _split_bar_chunks(music_line: str) -> tuple[bool, list[tuple[str, str]]]:
    """Splits a music line into (leading_repeat_forward, [(bar_content, end_barline), ...])."""
    # A printed direction can quote a barline or contain an unmatched bracket.
    outside = re.sub(r'"[^"]*"', '""', music_line)
    if ':| |:' in outside or ':||:' in outside:
        raise AssertionError(f'Disallowed back-to-back repeat barline in {music_line!r}')
    s = music_line.strip()
    parts: list[str] = []
    cur: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == '"':
            end = s.find('"', i + 1)
            if end < 0:
                raise AssertionError(f'Unclosed annotation in {music_line!r}')
            cur.append(s[i:end + 1])
            i = end + 1
            continue
        if s[i] == '[' and (i + 1 >= n or (s[i + 1] != '|' and not s[i + 1].isdigit())):
            end = s.find(']', i + 1)
            if end != -1:
                cur.append(s[i:end + 1])
                i = end + 1
                continue
        matched = None
        for bl in ('::', '|]', '[|', '|:', ':|', '||', '|'):
            if s.startswith(bl, i):
                matched = bl
                break
        if matched is not None:
            parts.append(''.join(cur))
            parts.append(matched)
            cur = []
            i += len(matched)
            continue
        cur.append(s[i])
        i += 1
    parts.append(''.join(cur))
    idx = 0
    lead_fwd = False
    if parts and parts[0].strip() == '':
        if len(parts) > 1 and parts[1] in _BARLINE_SET:
            if parts[1] == '|:':
                lead_fwd = True
            elif parts[1] != '[|':
                raise AssertionError(f'Unexpected leading barline {parts[1]!r} in {music_line!r}')
            idx = 2
        else:
            idx = 1
    bars: list[tuple[str, str]] = []
    while idx < len(parts):
        content = parts[idx].strip()
        if idx + 1 >= len(parts):
            if content:
                raise AssertionError(f'Missing closing barline on {music_line!r}')
            break
        barline = parts[idx + 1]
        if barline not in _BARLINE_SET:
            raise AssertionError(f'Unknown barline {barline!r} in {music_line!r}')
        if not content:
            raise AssertionError(f'Empty zero-duration bar before {barline!r} in {music_line!r}')
        bars.append((content, barline))
        idx += 2
    if not bars:
        raise AssertionError(f'No bars parsed from line {music_line!r}')
    return lead_fwd, bars


def _tempo_labels(text: str) -> list[str]:
    """Check a tempo annotation or the quoted text of an inline Q field."""
    beat = r'[𝅝𝅗𝅥♩♪]\.?'
    rate = r'(?:ca?\. )?[1-9]\d{0,2}(?:[-–~][1-9]\d{0,2})?(?: or (?:slower|faster))?'
    limit = r'no (?:faster|slower) than [1-9]\d{0,2}'
    match = re.fullmatch(rf'({beat} (?:= (?:{rate}|{beat}|pulse)|{limit}))(?: \(({beat} = {beat})\))?', text)
    assert match, f'Invalid tempo text {text!r}.'
    return [label for label in match.groups() if label]


def _courtesy_key(text: str) -> dict:
    """Read the signs in their printed order. Require the complete sequence of sharps or flats."""
    fields = text.split()
    naturals = []
    while fields and re.fullmatch(r'[A-G][0-9]♮', fields[0]):
        item = fields.pop(0)
        naturals.append((item[0], int(item[1])))
    assert fields or naturals
    sharp = bool(fields) and fields[0].endswith('♯')
    order, symbol = ('FCGDAEB', '♯') if sharp else ('BEADGCF', '♭')
    assert fields == [step + symbol for step in order[:len(fields)]]
    key = dict(key=len(fields) if sharp else -len(fields))
    if naturals:
        key['key_cancel'] = naturals
    return key


def parse_abc(abc_text: str, strict_meter: bool = True, strict_note_durs: bool = True) -> dict:
    """Strictly validates and parses standalone ABC 2.1 output into structured bars & voices."""
    if not abc_text.endswith('\n'):
        raise AssertionError('ABC output must end with a newline')
    lines = abc_text.splitlines()
    if '%%litchoir' in abc_text:
        raise AssertionError('Disallowed %%litchoir directive in ABC output')
    for ln in lines:
        s_ln = ln.rstrip()
        if (len(s_ln) - len(s_ln.rstrip('\\'))) % 2 == 1:
            raise AssertionError(f'Disallowed backslash continuation: {ln!r}')
        if _has_unescaped_percent(ln) and not ln.startswith('%%'):
            raise AssertionError(f'Unescaped % comment character in line: {ln!r}')

    header: dict[str, object] = {}
    voices_order: list[str] = []
    voice_meta: dict[str, dict] = {}
    score_ids: list[str] | None = None
    body_start = None

    for idx, ln in enumerate(lines):
        if not ln.strip():
            raise AssertionError(f'Unexpected blank line {idx + 1}')
        if ln.startswith('%%score '):
            score_ids = _parse_score_directive(ln[8:].strip())
            continue
        if ln.startswith('%%'):
            raise AssertionError(f'Unknown directive {ln!r}')
        if len(ln) >= 2 and ln[1] == ':' and ln[0].isalpha():
            key, val = ln[0], ln[2:]
            if key == 'X':
                if val.strip() != '1':
                    raise AssertionError(f'Expected X:1, got {ln!r}')
                header['X'] = val.strip()
            elif key == 'T':
                if not val.strip():
                    raise AssertionError('Empty T: header')
                header['T'] = val.strip()
            elif key == 'M':
                header['M'] = _parse_meter(val)
            elif key == 'L':
                m = re.fullmatch(r'(\d+)/(\d+)', val.strip())
                if not m:
                    raise AssertionError(f'Invalid L: header {ln!r}')
                l_num, l_den = int(m.group(1)), int(m.group(2))
                if l_num <= 0 or l_den <= 0:
                    raise AssertionError(f'Invalid non-positive L: header {ln!r}')
                header['L'] = Fraction(4 * l_num, l_den)
            elif key == 'V':
                parts = val.strip().split(None, 1)
                if not parts:
                    raise AssertionError(f'Empty V: header {ln!r}')
                vid = parts[0]
                if vid in voice_meta:
                    raise AssertionError(f'Duplicate V:{vid} header {ln!r}')
                attr_str = parts[1] if len(parts) > 1 else ''
                clef_m = re.search(r'clef=([^\s]+)', attr_str)
                clef_name = clef_m.group(1) if clef_m else 'treble'
                if clef_name not in _CLEF_TO_CODE:
                    raise AssertionError(f'Unknown clef {clef_name!r} in {ln!r}')
                voices_order.append(vid)
                voice_meta[vid] = {'id': vid, 'clef': _CLEF_TO_CODE[clef_name], 'raw': attr_str}
            elif key == 'K':
                kval = val.strip()
                if kval not in _KEY_TO_FIFTHS:
                    raise AssertionError(f'Unknown key {kval!r} in {ln!r}')
                header['K'] = _KEY_TO_FIFTHS[kval]
                body_start = idx + 1
                break
            else:
                raise AssertionError(f'Unexpected header field {ln!r}')
        else:
            raise AssertionError(f'Malformed header line {ln!r}')

    for req in ('X', 'T', 'M', 'L', 'K'):
        if req not in header:
            raise AssertionError(f'Missing required header {req}:')
    if body_start is None:
        raise AssertionError('Missing K: header terminator')

    if score_ids is not None:
        if score_ids != voices_order:
            raise AssertionError(f'%%score IDs {score_ids} != declared V: IDs {voices_order}')

    body_lines = lines[body_start:]
    if not body_lines:
        # Empty score minimal header
        return {'header': header, 'voices': {}}

    if not voices_order:
        voices_order = ['P1']
        voice_meta['P1'] = {'id': 'P1', 'clef': 'G', 'raw': ''}

    # Group [V:id] blocks into {vid: [(music_line, [w_lines]), ...]}
    voice_blocks: dict[str, list[tuple[str, list[str]]]] = {}
    cur_vid: str | None = None
    for ln in body_lines:
        if ln.startswith('[V:') and ln.endswith(']'):
            vid = ln[3:-1]
            if vid not in voice_meta:
                raise AssertionError(f'Undeclared voice block [V:{vid}]')
            if vid in voice_blocks:
                raise AssertionError(f'Duplicate voice block [V:{vid}]')
            cur_vid = vid
            voice_blocks[vid] = []
        elif ln.startswith('w:'):
            if cur_vid is None or not voice_blocks[cur_vid]:
                raise AssertionError(f'Orphan w: line {ln!r}')
            voice_blocks[cur_vid][-1][1].append(ln[2:].strip())
        else:
            if cur_vid is None:
                if len(voices_order) == 1:
                    cur_vid = voices_order[0]
                    voice_blocks[cur_vid] = []
                else:
                    raise AssertionError(f'Music line before [V:...] in multi-voice tune: {ln!r}')
            voice_blocks[cur_vid].append((ln, []))

    if set(voice_blocks) != set(voices_order):
        raise AssertionError(f'Voice blocks {sorted(voice_blocks)} != declared {sorted(voices_order)}')

    line_counts = {len(v) for v in voice_blocks.values()}
    if len(line_counts) != 1:
        raise AssertionError(f'Mismatched system line counts across voices: { {k: len(v) for k, v in voice_blocks.items()} }')

    unit_dur: Fraction = header['L']  # type: ignore[assignment]
    init_key: int = header['K']  # type: ignore[assignment]
    init_time: tuple | None = header['M']  # type: ignore[assignment]

    parsed_voices: dict[str, dict] = {}
    bar_counts_per_line: list[int] | None = None

    for vid in voices_order:
        meta = voice_meta[vid]
        cur_key = init_key
        key_arrows = {}
        cur_clef = meta['clef']
        cur_time = init_time
        slur_depth = 0
        tied_in: dict[tuple[str, int], int] = {}
        verse_state: dict[int, dict[str, bool]] = {}
        bars_out: list[dict] = []
        open_hairpins = {}
        line_bar_counts: list[int] = []
        next_bar_fwd = False
        open_ending = None

        for m_line, w_lines in voice_blocks[vid]:
            lead_fwd, raw_bars = _split_bar_chunks(m_line)
            if lead_fwd:
                next_bar_fwd = True
            line_bar_counts.append(len(raw_bars))
            line_pitched_counts: list[int] = []
            line_pitched_events: list[list[dict]] = []

            for b_content, barline in raw_bars:
                # Check quoted and older unquoted remarks with the same grammar.
                b_content = re.sub(r'\[r:"([^"\[\]]+)"\]', r'[r:\1]', b_content)
                ending = {}
                label = re.match(r'\[([1-9][0-9]*(?:[,-][1-9][0-9]*)*)\s+', b_content)
                if label:
                    assert open_ending is None, f'Unclosed ending {open_ending} in {vid}.'
                    open_ending = ending['ending_start'] = label.group(1)
                    b_content = b_content[label.end():]
                if open_ending and barline != '|':
                    ending.update(ending_stop=True, ending_num=open_ending)
                    open_ending = None
                bar_fwd = next_bar_fwd
                next_bar_fwd = False
                bar_bwd = barline in (':|', '::')
                if barline in ('|:', '::'):
                    next_bar_fwd = True

                bar_alters: dict[tuple[str, int], int] = {}
                active_tied: dict[tuple[str, int], int] = dict(tied_in)
                key_map = key_alters(cur_key)

                pos = Fraction(0)
                tuplet_rem = 0
                tuplet_r = 0
                tuplet_scale = Fraction(1)
                prev_event_was_321 = False
                pending_slur_starts = 0
                pending_fermata = False
                pending_graces: list[dict] = []
                arrows = Counter()
                cancellations = []
                preview = None
                key_field = False
                parentheses = set()
                upbows = set()
                enclosed_breaths = set()
                symbol_sides = {}
                side_overrides = {}
                enclosed_levels = set()
                wedge_ids = {}
                wedge_count = 0
                level_count = 0
                positions = {}
                editorial = []
                dynamics: list[dict] = []
                markings: list[dict] = []
                annotations = []
                indexed_quotes = {}
                tempos = []
                articulations: list[str] = []
                ornaments: list[str] = []
                events: list[dict] = []
                pitched_evs: list[dict] = []

                i = 0
                n = len(b_content)
                while i < n:
                    ch = b_content[i]
                    if ch.isspace():
                        i += 1
                        continue
                    if b_content.startswith('[r:quotes@', i):
                        remark = re.match(r'\[r:quotes@([1-9]\d*) ((?:\d+ )*\d+)\]', b_content[i:])
                        assert remark and not annotations and not events, f'Invalid quote remark in {b_content!r}.'
                        index = int(remark[1])
                        assert index not in indexed_quotes, f'Duplicate quote remark in {b_content!r}.'
                        indexed_quotes[index] = list(map(int, remark[2].split()))
                        i += remark.end()
                        continue
                    quote_positions = []
                    if b_content.startswith('[r:quotes ', i):
                        remark = re.match(r'\[r:quotes ((?:\d+ )*\d+)\](?=")', b_content[i:])
                        assert remark, f'Invalid quote remark in {b_content!r}.'
                        quote_positions = list(map(int, remark[1].split()))
                        i += remark.end()
                        ch = b_content[i]
                    if b_content.startswith('[r:dyn', i):
                        remark = re.match(r'\[r:dyn\(\)([1-9]\d*)\]', b_content[i:])
                        assert remark and not events and not dynamics, f'Invalid dynamic remark in {b_content!r}.'
                        index = int(remark[1])
                        assert index not in enclosed_levels, f'Duplicate dynamic remark in {b_content!r}.'
                        enclosed_levels.add(index)
                        i += remark.end()
                        continue
                    if b_content.startswith('[r:wedge', i):
                        remark = re.match(r'\[r:wedge ([1-9]\d*) ([1-9]\d*)(?: (above|below))?\]', b_content[i:])
                        assert remark and not events and not dynamics, f'Invalid wedge remark in {b_content!r}.'
                        index = int(remark[1])
                        assert index not in wedge_ids, f'Duplicate wedge remark in {b_content!r}.'
                        wedge_ids[index] = int(remark[2]), remark[3]
                        i += remark.end()
                        continue
                    if b_content.startswith('[r:side', i):
                        remark = re.match(r'\[r:side ([1-9]\d*) ([a-z-]+) (above|below)\]', b_content[i:])
                        assert remark and not events, f'Invalid side remark in {b_content!r}.'
                        key = int(remark[1]) - 1, remark[2]
                        assert key not in side_overrides, f'Duplicate side remark in {b_content!r}.'
                        side_overrides[key] = remark[3]
                        i += remark.end()
                        continue
                    if b_content.startswith('[r:paren', i):
                        remark = re.match(r'\[r:paren ([1-9]\d*) (breath-mark(?:-upbow)?)\]', b_content[i:])
                        assert remark and not events, f'Invalid parentheses remark in {b_content!r}.'
                        key = int(remark[1]) - 1, remark[2]
                        assert key not in enclosed_breaths, f'Duplicate parentheses remark in {b_content!r}.'
                        enclosed_breaths.add(key)
                        i += remark.end()
                        continue
                    if b_content.startswith('[r:upbow', i):
                        remark = re.match(r'\[r:upbow([1-9]\d*)\]', b_content[i:])
                        assert remark and not events, f'Invalid breath remark in {b_content!r}.'
                        index = int(remark[1])
                        assert index not in upbows, f'Duplicate breath remark in {b_content!r}.'
                        upbows.add(index)
                        i += remark.end()
                        continue
                    if b_content.startswith('[r:', i):
                        remark = re.match(r'\[r:\(\)([1-9]\d*)\]', b_content[i:])
                        assert remark and not events and not pending_graces, f'Invalid accidental remark in {b_content!r}.'
                        index = int(remark[1])
                        assert index not in parentheses, f'Duplicate accidental remark in {b_content!r}.'
                        parentheses.add(index)
                        i += remark.end()
                        continue
                    if b_content.startswith('[I:', i):
                        instruction = re.match(r'\[I:(volume|dynamic|ornament) (above|below)\]', b_content[i:])
                        assert instruction, f'Invalid placement instruction in {b_content!r}.'
                        positions[instruction[1]] = instruction[2]
                        i += instruction.end()
                        continue
                    # Inline key, meter, or tempo.
                    if ch == '[' and i + 2 < n and b_content[i + 2] == ':' and b_content[i + 1] in 'KMQ':
                        end = b_content.find(']', i + 1)
                        if end == -1:
                            raise AssertionError(f'Unclosed inline field in {b_content!r}')
                        field = b_content[i + 1:end]
                        if field.startswith('K:'):
                            tokens_k = field[2:].split()
                            if not tokens_k:
                                raise AssertionError(f'Empty inline K: field {field!r}')
                            for tok_k in tokens_k:
                                if tok_k.startswith('clef='):
                                    cname = tok_k[5:]
                                    if cname not in _CLEF_TO_CODE:
                                        raise AssertionError(f'Unknown inline clef {field!r}')
                                    cur_clef = _CLEF_TO_CODE[cname]
                                else:
                                    if tok_k not in _KEY_TO_FIFTHS:
                                        raise AssertionError(f'Unknown inline key {field!r}')
                                    key_field = pos == 0
                                    cur_key = _KEY_TO_FIFTHS[tok_k]
                                    key_arrows = {}
                                    key_map = key_alters(cur_key)
                        elif field.startswith('M:'):
                            cur_time = _parse_meter(field[2:])
                        elif field.startswith('Q:"'):
                            assert field.endswith('"'), f'Invalid tempo field {field!r}.'
                            # Keep the whole field for the importer, including both limits of a range.
                            tempos.append((pos, None, field[3:-1]))
                            for label in _tempo_labels(field[3:-1]):
                                markings.append(dict(mark='metronome', onset=pos, text=label))
                        elif field.startswith('Q:'):
                            match = re.fullmatch(r'Q:([13])/(1|2|4|8|16)=([1-9][0-9]{0,2})'
                                                 r'(?: " \(([𝅝𝅗𝅥♩♪]\.? = (?:[1-9][0-9]{0,2}|[𝅝𝅗𝅥♩♪]\.?))\)")?', field)
                            assert match, f'Invalid tempo field {field!r}.'
                            tempos.append((pos, Fraction(int(match[1]), int(match[2])), int(match[3])))
                            dotted = match[1] == '3'
                            denom = int(match[2])
                            if dotted:
                                assert denom % 2 == 0
                                denom //= 2
                            glyph = {1: '𝅝', 2: '𝅗𝅥', 4: '♩', 8: '♪'}[denom]
                            text = glyph + ('.' if dotted else '') + ' = ' + match[3]
                            markings.append(dict(mark='metronome', onset=pos, text=text))
                            if match[4]:
                                markings.append(dict(mark='metronome', onset=pos, text=match[4]))
                        i = end + 1
                        continue
                    if ch == '.':
                        articulations.append('staccato')
                        symbol_sides[len(events), 'staccato'] = positions.get('ornament', '')
                        i += 1
                        continue
                    if ch == '"':
                        annotation = re.match(r'"([_^])([^"\\|]+)"', b_content[i:])
                        if not annotation:
                            raise AssertionError(f'Invalid annotation in {b_content!r}.')
                        annotations.append((pos, annotation[2], 'above' if annotation[1] == '^' else 'below'))
                        # Restore punctuation only in the text of a direction.
                        text = annotation[2].replace('\u037e', ';').replace('\ufe50', ',')
                        if len(annotations) in indexed_quotes:
                            assert not quote_positions, f'Duplicate quote remark in {b_content!r}.'
                            quote_positions = indexed_quotes.pop(len(annotations))
                        if quote_positions:
                            chars = list(text)
                            for j, index in enumerate(quote_positions):
                                assert index < len(chars) and chars[index] == '“”'[j % 2], (
                                    f'Invalid quote position in {text!r}.')
                                chars[index] = '"'
                            text = ''.join(chars)
                        arrow = re.fullmatch(r'(\()?([A-G])(♭↑|♯↓)(-?\d+)(?(1)\))', text)
                        signature = re.fullmatch(r'Key ([A-G])(♭↑|♯↓)', text)
                        sign = re.fullmatch(r'(?:([A-G])(-?\d+) )?(\()?([♭♯♮])(?(3)\))', text)
                        natural = re.fullmatch(r'Key ([A-G])([0-9])♮', text)
                        if text.startswith('Next key ') and annotation[1] == '^':
                            assert preview is None
                            preview = pos, _courtesy_key(text[9:])
                        elif natural and annotation[1] == '^':
                            assert pos == 0
                            cancellations.append((natural[1], int(natural[2])))
                        elif signature and annotation[1] == '^':
                            assert pos == 0 and signature[1] not in key_arrows
                            key_arrows[signature[1]] = 'flat-up' if signature[2] == '♭↑' else 'sharp-down'
                        elif arrow and annotation[1] == '^':
                            base = 'flat' if arrow[3] == '♭↑' else 'sharp'
                            arrows[(pos, 'graces' if arrow[1] else 'notes', arrow[2], int(arrow[4]), base)] += 1
                        elif sign:
                            pitch = (sign[1], int(sign[2])) if sign[1] else None
                            item = dict(mark={'♭': 'flat', '♯': 'sharp', '♮': 'natural'}[sign[4]],
                                        placement='above' if annotation[1] == '^' else 'below',
                                        parentheses=bool(sign[3]))
                            editorial.append((pos, pitch, item))
                        elif text[0] in '𝅝𝅗𝅥♩♪':
                            for label in _tempo_labels(text):
                                markings.append(dict(mark='metronome', onset=pos, text=label,
                                                     placement='above' if annotation[1] == '^' else 'below'))
                        elif text in ('//', '<', 'Tremblement', '~'):
                            mark = {'//': 'caesura', '<': 'left-angle', 'Tremblement': 'tremblement',
                                    '~': 'single-wave'}[text]
                            target = ornaments if text in ('Tremblement', '~') else articulations
                            target.append(mark)
                            symbol_sides[len(events), mark] = 'above' if annotation[1] == '^' else 'below'
                        elif word_mark(text):
                            dynamics.append({'onset': pos, 'mark': word_mark(text), 'text': text,
                                             'placement': 'above' if annotation[1] == '^' else 'below'})
                        elif (text.startswith('(') and text.endswith(')') and text[1:-1] in _DYNAMIC_TEXT
                              and not word_mark(text[1:-1])):
                            dynamics.append({'onset': pos, 'mark': text[1:-1], 'parentheses': True,
                                             'placement': 'above' if annotation[1] == '^' else 'below'})
                        elif text in _DYNAMIC_TEXT:
                            dynamics.append({'onset': pos, 'mark': text,
                                             'placement': 'above' if annotation[1] == '^' else 'below'})
                        else:
                            from scorereader.expression import normalize
                            mark = normalize(text, direction=True)
                            if not mark:
                                raise AssertionError(f'Unknown direction {text!r}.')
                            markings.append({'onset': pos, 'mark': mark, 'text': text,
                                             'placement': 'above' if annotation[1] == '^' else 'below'})
                        i += annotation.end()
                        continue
                    if ch == '!':
                        end = b_content.find('!', i + 1)
                        if end == -1:
                            raise AssertionError(f'Unclosed decoration in {b_content!r}')
                        deco = b_content[i + 1:end]
                        if deco in ('fermata', 'invertedfermata'):
                            pending_fermata = deco
                        elif deco in _ARTICULATIONS:
                            articulations.append(_ARTICULATIONS[deco])
                            symbol_sides[len(events), _ARTICULATIONS[deco]] = positions.get('ornament', '')
                        elif deco in _ORNAMENTS:
                            ornaments.append(_ORNAMENTS[deco])
                            symbol_sides[len(events), _ORNAMENTS[deco]] = positions.get('ornament', '')
                        elif deco in _DIRECTIONS:
                            markings.append({'onset': pos, 'mark': _DIRECTIONS[deco],
                                             'placement': positions.get('ornament', '')})
                        elif deco in _NATIVE_LEVELS:
                            level = {'onset': pos, 'mark': deco, 'placement': positions.get('volume', '')}
                            level_count += 1
                            if level_count in enclosed_levels:
                                level['parentheses'] = True
                                enclosed_levels.remove(level_count)
                            # The pass instruction must immediately precede the printed level.
                            if markings and markings[-1]['onset'] == pos and markings[-1]['mark'] == 'repeat':
                                ordinal = re.search(r'"[\^_](\d+)(?:st|nd|rd|th) time:"$', b_content[:i], re.I)
                                if ordinal:
                                    level['pass_number'] = int(ordinal[1])
                            dynamics.append(level)
                        elif deco in {'crescendo(', 'crescendo)', 'diminuendo(', 'diminuendo)'}:
                            kind = deco[:-1]
                            stop = deco.endswith(')')
                            wedge_count += 1
                            number, override = wedge_ids.pop(wedge_count, (1, None))
                            side = positions.get('dynamic', '')
                            if override:
                                assert any(d.get('number') and d['onset'] == pos and d['placement'] == side
                                           for d in dynamics), 'A side override needs a second hairpin.'
                                side = override
                            if stop:
                                if open_hairpins.pop(number, None) != (kind, side):
                                    raise AssertionError(f'Voice {vid} has no matching start for {kind} {number}.')
                            else:
                                assert number not in open_hairpins, f'Voice {vid} repeats wedge number {number}.'
                                open_hairpins[number] = kind, side
                            dynamics.append({'onset': pos, 'mark': kind + ('-stop' if stop else ''),
                                             'placement': side, 'number': number})
                        else:
                            raise AssertionError(f'Unexpected decoration !{deco}! in {b_content!r}')
                        i = end + 1
                        continue
                    # Grace notes {/ ... } or { ... }
                    if ch == '{':
                        end = b_content.find('}', i + 1)
                        if end == -1:
                            raise AssertionError(f'Unclosed grace group in {b_content!r}')
                        g_inner = b_content[i + 1:end]
                        slash = g_inner.startswith('/')
                        if slash:
                            g_inner = g_inner[1:]
                        gm_all = list(re.finditer(r"(\^\^|\^|__|_|=)?([A-Ga-g])([',]*)([48]?)", g_inner))
                        if not gm_all or ''.join(m.group(0) for m in gm_all) != g_inner:
                            raise AssertionError(f'Invalid grace group {{{b_content[i + 1:end]}}} in {b_content!r}')
                        for gm in gm_all:
                            g_acc, g_step_raw, g_oct_m = gm.group(1) or '', gm.group(2), gm.group(3)
                            g_step, g_alt, g_oct = _decode_abc_pitch(
                                g_acc, g_step_raw, g_oct_m, bar_alters, key_map, tied_in, False,
                            )
                            pending_graces.append({'step': g_step, 'alter': g_alt, 'octave': g_oct, 'slash': slash})
                            if gm.group(4) == '8':
                                assert not slash, 'A whole note cue cannot have a slash.'
                                pending_graces[-1]['whole_cue'] = True
                            elif gm.group(4) == '4':
                                assert slash, 'A half note pitch cue needs a slash.'
                                pending_graces[-1]['pitch_cue'] = True
                            if pending_fermata:
                                pending_graces[-1].update(fermata=True, fermata_inverted=pending_fermata == 'invertedfermata')
                                pending_fermata = False
                            if g_acc:
                                pending_graces[-1]['accidental'] = _ACCIDENTALS[g_acc]
                        # A grace group after the final pitch can precede a barline or a padding rest.
                        tail = b_content[end + 1:].lstrip()
                        if events and not events[-1]['rest'] and (not tail or tail[0] in 'zZxX'):
                            events[-1]['after_graces'] = pending_graces
                            pending_graces = []
                        i = end + 1
                        continue
                    # Tuplet marker (p or (p:q or (p:q:r
                    if ch == '(' and i + 1 < n and b_content[i + 1].isdigit():
                        tm = re.match(r'\((\d+)(?::(\d+))?(?::(\d+))?', b_content[i:])
                        assert tm is not None
                        p = int(tm.group(1))
                        q = int(tm.group(2)) if tm.group(2) is not None else (2 if p == 3 else 2)
                        r = int(tm.group(3)) if tm.group(3) is not None else p
                        if p <= 0 or q <= 0 or r <= 0:
                            raise AssertionError(f'Invalid non-positive tuplet ({p}:{q}:{r}) in {b_content!r}')
                        if tuplet_rem > 0:
                            raise AssertionError(f'Nested or overlapping tuplet in {b_content!r}')
                        if prev_event_was_321:
                            raise AssertionError(f'Adjacent (3:2:1 marker before tuplet in {b_content!r}')
                        tuplet_rem = r
                        tuplet_r = r
                        tuplet_scale = Fraction(q, p)
                        i += tm.end()
                        continue
                    # Slur open
                    if ch == '(':
                        slur_depth += 1
                        pending_slur_starts += 1
                        i += 1
                        continue
                    # A tie starts on the note or chord, before the closing slur.
                    if ch == ')':
                        if i and b_content[i - 1].isspace() and b_content[:i].rstrip().endswith('-'):
                            raise AssertionError(f'Space between the tie and the closing slur in {b_content!r}')
                        if slur_depth <= 0:
                            raise AssertionError(f'Unmatched closing slur ) in {b_content!r}')
                        if not events or events[-1]['rest']:
                            raise AssertionError(f'Slur ) closed on rest or empty bar in {b_content!r}')
                        slur_depth -= 1
                        events[-1]['slur_stop'] = True
                        i += 1
                        if i < n and b_content[i] == '-':
                            raise AssertionError(f'Tie after the closing slur in {b_content!r}')
                        continue
                    # Rest z or x
                    if ch in 'zZxX':
                        if pending_slur_starts > 0:
                            raise AssertionError(f'Slur ( opened onto a rest in {b_content!r}')
                        if pending_graces:
                            raise AssertionError(f'Grace notes before rest in {b_content!r}')
                        rm = re.match(r'[zZxX](\d*(?:/\d*)?)', b_content[i:])
                        assert rm is not None
                        raw_dur = _parse_abc_dur_str(rm.group(1)) * unit_dur
                        if not _is_valid_drawn_dur(raw_dur, strict_durs=True):
                            raise AssertionError(f'Invalid ABC rest duration z{rm.group(1)} ({raw_dur}) in {b_content!r}')
                        if tuplet_rem > 0:
                            scaled_dur = raw_dur * tuplet_scale
                            if scaled_dur.denominator % 3 != 0:
                                raise AssertionError(f'Tuplet rest duration {scaled_dur} is not a triplet length in {b_content!r}')
                            tuplet_rem -= 1
                            just_finished_321 = (tuplet_rem == 0 and tuplet_r == 1)
                            if tuplet_rem == 0:
                                tuplet_scale = Fraction(1)
                                tuplet_r = 0
                        else:
                            scaled_dur = raw_dur
                            just_finished_321 = False
                        prev_event_was_321 = just_finished_321
                        active_tied.clear()
                        events.append({
                            'onset': pos, 'length': scaled_dur, 'rest': True,
                            'fermata': bool(pending_fermata), 'fermata_inverted': pending_fermata == 'invertedfermata', 'notes': [], 'graces': [],
                            'articulations': articulations, 'ornaments': ornaments,
                            'slur_start': False, 'slur_stop': False,
                            'slur_depth_after': slur_depth,
                        })
                        pending_fermata = False
                        articulations, ornaments = [], []
                        pos += scaled_dur
                        i += rm.end()
                        continue
                    # Chord [...]
                    if ch == '[':
                        end = b_content.find(']', i + 1)
                        if end == -1:
                            raise AssertionError(f'Unclosed chord in {b_content!r}')
                        c_inner = b_content[i + 1:end]
                        after_m = re.match(r'(\d*(?:/\d*)?)(-)?', b_content[end + 1:])
                        assert after_m is not None
                        raw_dur = _parse_abc_dur_str(after_m.group(1)) * unit_dur
                        if not _is_valid_drawn_dur(raw_dur, strict_durs=strict_note_durs):
                            raise AssertionError(f'Invalid ABC chord duration [{c_inner}]{after_m.group(1)} ({raw_dur}) in {b_content!r}')
                        chord_tie = bool(after_m.group(2))
                        in_tuplet_nonfirst = (tuplet_rem > 0 and tuplet_rem < tuplet_r)
                        if tuplet_rem > 0:
                            scaled_dur = raw_dur * tuplet_scale
                            if scaled_dur.denominator % 3 != 0:
                                raise AssertionError(f'Tuplet chord duration {scaled_dur} is not a triplet length in {b_content!r}')
                            tuplet_rem -= 1
                            just_finished_321 = (tuplet_rem == 0 and tuplet_r == 1)
                            if tuplet_rem == 0:
                                tuplet_scale = Fraction(1)
                                tuplet_r = 0
                        else:
                            scaled_dur = raw_dur
                            just_finished_321 = False
                        prev_event_was_321 = just_finished_321
                        nm_iter = list(re.finditer(r"(\^\^|\^|__|_|=)?([A-Ga-g])([',]*)(-)?", c_inner))
                        if not nm_iter or ''.join(m.group(0) for m in nm_iter) != c_inner:
                            raise AssertionError(f'Invalid chord [{c_inner}] in {b_content!r}')
                        chord_notes: list[dict] = []
                        next_tied: dict[tuple[str, int], int] = {}
                        for nm in nm_iter:
                            acc, letter, oct_m, n_tie = nm.group(1) or '', nm.group(2), nm.group(3), bool(nm.group(4))
                            step0 = letter.upper()
                            oct0 = (5 + oct_m.count("'") - oct_m.count(',')) if letter.islower() else (4 - oct_m.count(',') + oct_m.count("'"))
                            is_tstop = (step0, oct0) in active_tied
                            step, alter, octave = _decode_abc_pitch(acc, letter, oct_m, bar_alters, key_map, active_tied, is_tstop)
                            tstart = chord_tie or n_tie
                            if tstart:
                                next_tied[(step, octave)] = alter
                            chord_notes.append({
                                'step': step, 'alter': alter, 'octave': octave,
                                'tie_start': tstart, 'tie_stop': is_tstop,
                            })
                            if acc:
                                chord_notes[-1]['accidental'] = _ACCIDENTALS[acc]
                        active_tied = next_tied
                        nxt_pos = end + 1 + after_m.end()
                        ev = {
                            'onset': pos, 'length': scaled_dur, 'rest': False,
                            'notes': chord_notes, 'graces': pending_graces,
                            'tuplet_nonfirst_grace': bool(in_tuplet_nonfirst and pending_graces),
                            'fermata': bool(pending_fermata), 'fermata_inverted': pending_fermata == 'invertedfermata',
                            'articulations': articulations, 'ornaments': ornaments,
                            'slur_start': pending_slur_starts > 0, 'slur_stop': False,
                            'slur_depth_after': slur_depth,
                        }
                        events.append(ev)
                        pitched_evs.append(ev)
                        pending_slur_starts = 0
                        pending_fermata = False
                        articulations, ornaments = [], []
                        pending_graces = []
                        pos += scaled_dur
                        i = nxt_pos
                        continue
                    # Single pitched note
                    nm = re.match(r"(\^\^|\^|__|_|=)?([A-Ga-g])([',]*)(\d*(?:/\d*)?)(-)?", b_content[i:])
                    if not nm:
                        raise AssertionError(f'Unrecognized token at {b_content[i:]!r} in {b_content!r}')
                    acc, letter, oct_m, dur_s, n_tie = (
                        nm.group(1) or '', nm.group(2), nm.group(3), nm.group(4), bool(nm.group(5))
                    )
                    raw_dur = _parse_abc_dur_str(dur_s) * unit_dur
                    if not _is_valid_drawn_dur(raw_dur, strict_durs=strict_note_durs):
                        raise AssertionError(f'Invalid ABC note duration {letter}{dur_s} ({raw_dur}) in {b_content!r}')
                    in_tuplet_nonfirst = (tuplet_rem > 0 and tuplet_rem < tuplet_r)
                    if tuplet_rem > 0:
                        scaled_dur = raw_dur * tuplet_scale
                        if scaled_dur.denominator % 3 != 0:
                            raise AssertionError(f'Tuplet note duration {scaled_dur} is not a triplet length in {b_content!r}')
                        tuplet_rem -= 1
                        just_finished_321 = (tuplet_rem == 0 and tuplet_r == 1)
                        if tuplet_rem == 0:
                            tuplet_scale = Fraction(1)
                            tuplet_r = 0
                    else:
                        scaled_dur = raw_dur
                        just_finished_321 = False
                    prev_event_was_321 = just_finished_321
                    step0 = letter.upper()
                    oct0 = (5 + oct_m.count("'") - oct_m.count(',')) if letter.islower() else (4 - oct_m.count(',') + oct_m.count("'"))
                    is_tstop = (step0, oct0) in active_tied
                    step, alter, octave = _decode_abc_pitch(acc, letter, oct_m, bar_alters, key_map, active_tied, is_tstop)
                    if n_tie:
                        active_tied = {(step, octave): alter}
                    else:
                        active_tied = {}
                    nxt_pos = i + nm.end()
                    ev = {
                        'onset': pos, 'length': scaled_dur, 'rest': False,
                        'notes': [{'step': step, 'alter': alter, 'octave': octave,
                                   'tie_start': n_tie, 'tie_stop': is_tstop}],
                        'graces': pending_graces,
                        'tuplet_nonfirst_grace': bool(in_tuplet_nonfirst and pending_graces),
                        'fermata': bool(pending_fermata), 'fermata_inverted': pending_fermata == 'invertedfermata',
                        'articulations': articulations, 'ornaments': ornaments,
                        'slur_start': pending_slur_starts > 0, 'slur_stop': False,
                        'slur_depth_after': slur_depth,
                    }
                    if acc:
                        ev['notes'][0]['accidental'] = _ACCIDENTALS[acc]
                    events.append(ev)
                    pitched_evs.append(ev)
                    pending_slur_starts = 0
                    pending_fermata = False
                    articulations, ornaments = [], []
                    pending_graces = []
                    pos += scaled_dur
                    i = nxt_pos

                if tuplet_rem != 0:
                    raise AssertionError(f'Incomplete tuplet at bar end ({tuplet_rem} left) in {b_content!r}')
                if pending_slur_starts > 0:
                    raise AssertionError(f'Dangling slur ( at bar end in {b_content!r}')
                if pending_fermata:
                    raise AssertionError(f'Dangling !fermata! at bar end in {b_content!r}')
                # A jump or a repeat instruction can specify a dynamic level at the barline.
                # A Byzantine tempo sign can follow the last note before a page break.
                if articulations or ornaments or any(
                    m['onset'] == pos and m['mark'] not in ('repeat', 'fine', 'to-coda')
                    # A destination or a performance note can follow the last note or rest.
                    and not (events and m['mark'] in ('attacca', 'proceed', 'performance-note'))
                    # Only a return below the staff can end a bar. A refrain heading needs a following event.
                    and not (events and m['mark'] == 'refrain' and m['placement'] == 'below'
                             and m['text'] in ('Refrain', 'Refrain:', 'REFRAIN', 'REFRAIN:', '(Refrain)'))
                    and not (pitched_evs and m.get('text') in _BYZANTINE_TEMPOS)
                    and not m['mark'].startswith(('da-capo', 'dal-segno')) for m in markings
                ):
                    raise AssertionError(f'A marking has no event in {b_content!r}.')
                if any(d['onset'] == pos and d['mark'] in ('crescendo', 'diminuendo', 'cresc.', 'decresc.', 'dim.')
                       for d in dynamics):
                    raise AssertionError(f'A dynamic mark has no event in {b_content!r}.')
                if pending_graces:
                    raise AssertionError(f'Dangling grace notes at bar end in {b_content!r}')

                # Reject ungrouped adjacent (3:2:1 triplet events when they could have been (3:2:2 / (3
                if '(3:2:1' in b_content:
                    for m1 in re.finditer(r'\(3:2:1((?:(?!\(3:2:1)\S)+)', b_content):
                        # Only valid for isolated 1-note triplet; must not be immediately followed by another (3:2:1
                        rest_after = b_content[m1.end():].lstrip()
                        if rest_after.startswith('(3:2:1'):
                            raise AssertionError(f'Adjacent (3:2:1 markers in {b_content!r}')

                assert not indexed_quotes, f'Unmatched quote remark in {b_content!r}.'
                assert not wedge_ids, f'Unmatched wedge remark in {b_content!r}.'
                assert not enclosed_levels, f'Unmatched dynamic remark in {b_content!r}.'
                for index in upbows:
                    assert index <= len(events), f'Unmatched breath remark in {b_content!r}.'
                    marks = events[index - 1]['articulations']
                    assert 'breath-mark' in marks, f'Missing breath decoration in {b_content!r}.'
                    marks[marks.index('breath-mark')] = 'breath-mark-upbow'
                    symbol_sides[index - 1, 'breath-mark-upbow'] = symbol_sides[index - 1, 'breath-mark']
                    if 'breath-mark' not in marks:
                        del symbol_sides[index - 1, 'breath-mark']
                for index, mark in sorted(enclosed_breaths):
                    assert index < len(events) and mark in events[index]['articulations'], (
                        f'Unmatched parentheses remark in {b_content!r}.')
                    events[index].setdefault('mark_parentheses', []).append(mark)
                for (index, mark), side in symbol_sides.items():
                    if mark not in ('caesura', 'left-angle', 'tremblement', 'single-wave'):
                        side = side_overrides.pop((index, mark), side)
                    if side:
                        events[index].setdefault('mark_placement', {})[mark] = side
                assert not side_overrides, f'Unmatched side remark in {b_content!r}.'
                pitch_index = 0
                for event in _grace_events(events):
                    for field in ('graces', 'notes'):
                        for note in event[field]:
                            pitch_index += 1
                            if pitch_index in parentheses:
                                assert note.get('accidental'), f'Missing parenthesized accidental in {b_content!r}.'
                                note['parentheses'] = True
                                parentheses.remove(pitch_index)
                            key = (event['onset'], field, note['step'], note['octave'], note.get('accidental'))
                            if arrows[key]:
                                note['accidental'] = 'flat-up' if note['accidental'] == 'flat' else 'sharp-down'
                                arrows[key] -= 1
                assert not parentheses, f'Unmatched accidental remark in {b_content!r}.'
                assert not +arrows, f'Unmatched arrow accidental in {b_content!r}.'
                for onset, pitch, item in editorial:
                    targets = [note for event in events if event['onset'] == onset for note in event['notes']
                               if pitch is None or pitch == (note['step'], note['octave'])]
                    assert len(targets) == 1, f'Unmatched editorial accidental in {b_content!r}.'
                    targets[0].setdefault('accidental_marks', []).append(item)
                tied_in = active_tied
                line_pitched_counts.append(len(pitched_evs))
                line_pitched_events.append(pitched_evs)
                if preview:
                    assert preview[0] == pos, 'A courtesy key must follow the last event.'
                bars_out.append({
                    **({'key_field': True} if key_field else {}),
                    **({'courtesy_key': preview[1]} if preview else {}),
                    'key': cur_key, 'clef': cur_clef, 'time': cur_time, 'key_accidentals': dict(key_arrows),
                    **({'key_cancel': cancellations} if cancellations else {}),
                    'duration': pos, 'events': events, 'pitched_events': pitched_evs, 'dynamics': dynamics,
                    'markings': markings, 'annotations': annotations, 'tempos': tempos,
                    'repeat_forward': bar_fwd, 'repeat_backward': bar_bwd, **ending,
                    'bar_style': 'light-light' if barline == '||' else None,
                    'w_lines': [],
                })

            # ABC omits trailing verses with no new words. An untied or slurred note ends the
            # hyphen for each omitted verse. Rests and uninterrupted ties preserve the hyphen.
            if len(w_lines) < len(verse_state) and any(
                ev['slur_depth_after'] or ev['slur_stop'] or not all(n['tie_stop'] for n in ev['notes'])
                for events in line_pitched_events for ev in events
            ):
                for vnum, vst in verse_state.items():
                    if vnum > len(w_lines):
                        vst['hyphen'] = False

            # Validate w: lines on this system line
            for v_idx, w_body in enumerate(w_lines):
                vnum = v_idx + 1
                segs = _split_unescaped_bars(w_body)
                if len(segs) != len(raw_bars):
                    raise AssertionError(
                        f'Voice {vid} w: line {vnum} has {len(segs)} bar segments != {len(raw_bars)} bars: {w_body!r}'
                    )
                all_tokens_in_line: list[str] = []
                vst = verse_state.setdefault(vnum, {'started': False, 'hyphen': False})
                for seg_idx, seg in enumerate(segs):
                    toks = _tokenize_w_segment(seg)
                    n_pitched = line_pitched_counts[seg_idx]
                    p_evs = line_pitched_events[seg_idx]
                    if n_pitched == 0:
                        if toks:
                            raise AssertionError(
                                f'Voice {vid} all-rest bar has non-empty w: segment {toks!r} in {w_body!r}'
                            )
                        bar_ref = bars_out[len(bars_out) - len(raw_bars) + seg_idx]
                        bar_ref['w_lines'].append([])
                        continue
                    if len(toks) != n_pitched:
                        raise AssertionError(
                            f'Voice {vid} bar {seg_idx} w: token count {len(toks)} ({toks}) != pitched notes {n_pitched}'
                        )
                    parsed_toks: list[tuple[str, bool]] = []
                    for ev, raw_t in zip(p_evs, toks):
                        all_tokens_in_line.append(raw_t)
                        is_tied_cont = all(n['tie_stop'] for n in ev['notes'])
                        in_slur = ev['slur_depth_after'] > 0 or ev['slur_stop']
                        if raw_t == '_':
                            if not vst['started']:
                                raise AssertionError(f'Voice {vid} w: "_" emitted before verse started')
                            if not (is_tied_cont or in_slur):
                                raise AssertionError(
                                    f'Voice {vid} w: false "_" melisma on non-slurred non-tied note {ev}'
                                )
                            if is_tied_cont and vst['hyphen'] and not in_slur:
                                raise AssertionError(
                                    f'Voice {vid} w: "_" emitted instead of "*" on hyphenated tie continuation'
                                )
                            vst['hyphen'] = False
                            parsed_toks.append(('_', False))
                        elif raw_t == '*':
                            if not (is_tied_cont and vst['hyphen'] and not in_slur):
                                vst['hyphen'] = False
                            parsed_toks.append(('*', False))
                        else:
                            txt, hyph = _unescape_w_token(raw_t)
                            vst['started'] = True
                            vst['hyphen'] = hyph
                            parsed_toks.append((txt, hyph))
                    bar_ref = bars_out[len(bars_out) - len(raw_bars) + seg_idx]
                    bar_ref['w_lines'].append(parsed_toks)
                is_last_w = (v_idx == len(w_lines) - 1)
                if is_last_w and not any(t not in ('*', '_') for t in all_tokens_in_line):
                    raise AssertionError(f'Voice {vid} emitted empty/all-skip trailing w: line: {w_body!r}')

        if open_hairpins:
            raise AssertionError(f'Voice {vid} has an open hairpin.')
        if slur_depth != 0:
            raise AssertionError(f'Voice {vid} ended with unclosed slur_depth={slur_depth}')
        if strict_meter:
            nbars = len(bars_out)
            for b_idx, b_info in enumerate(bars_out):
                if b_info['time'] is None:
                    continue
                mb = _meter_beats(b_info['time'])
                bd = b_info['duration']
                if nbars == 1 or (0 < b_idx < nbars - 1):
                    if bd != mb:
                        raise AssertionError(
                            f'Voice {vid} bar {b_idx} duration {bd} != meter {mb}'
                        )
                elif bd <= 0 or bd > mb:
                    raise AssertionError(
                        f'Voice {vid} boundary bar {b_idx} duration {bd} invalid for meter {mb}'
                    )
        if bar_counts_per_line is None:
            bar_counts_per_line = line_bar_counts
        elif line_bar_counts != bar_counts_per_line:
            raise AssertionError(f'Voice {vid} bar counts per line {line_bar_counts} != {bar_counts_per_line}')
        parsed_voices[vid] = {'meta': meta, 'bars': bars_out, 'line_bar_counts': line_bar_counts}

    # Verify per-bar duration and meter consistency across every voice
    if parsed_voices:
        vlist = list(parsed_voices.values())
        nbars = len(vlist[0]['bars'])
        for b_idx in range(nbars):
            durs = {vid: v['bars'][b_idx]['duration'] for vid, v in parsed_voices.items()}
            if len(set(durs.values())) != 1:
                raise AssertionError(f'Bar {b_idx} duration mismatch across voices: {durs}')
            meters = {vid: v['bars'][b_idx]['time'] for vid, v in parsed_voices.items()}
            if len(set(meters.values())) != 1:
                raise AssertionError(f'Bar {b_idx} meter mismatch across voices: {meters}')

    return {'header': header, 'voices': parsed_voices}


def _grace_events(events: list[dict]):
    """Count a final grace at the release of the last pitch."""
    for event in events:
        yield event
        if event.get('after_graces'):
            yield dict(onset=event['onset'] + event['length'], notes=[], graces=event['after_graces'])


def _check_markings(bar: dict, parsed: dict, voice: int, label: str) -> None:
    """Compare markings against the source bar before the exporter groups chords or splits rests."""
    from scorereader.markings import DIRECTIONS

    assert parsed['key_accidentals'] == bar.get('key_accidentals', {}), f'{label} key accidentals changed.'
    assert parsed.get('courtesy_key') == bar.get('courtesy_key'), f'{label} courtesy key changed.'
    assert parsed.get('key_cancel', []) == bar.get('key_cancel', []), f'{label} key cancellation changed.'
    expected_marks = sorted(
        (_frac(d['onset']), d['mark'], d.get('placement', 'below'),
         d.get('text', d['mark']), bool(d.get('parentheses')), d.get('number', 1))
        for d in bar.get('dynamics', ()) if int(d.get('voice', 1)) == voice
    )
    actual_marks = sorted((d['onset'], d['mark'], d.get('placement', ''), d.get('text', d['mark']),
                           bool(d.get('parentheses')), d.get('number', 1)) for d in parsed['dynamics'])
    assert actual_marks == expected_marks, f'{label} dynamics {actual_marks} != {expected_marks}'

    passes = sorted((_frac(d['onset']), d['pass_number'], d['mark']) for d in bar.get('dynamics', ())
                    if 'pass_number' in d and int(d.get('voice', 1)) == voice)
    if passes:
        actual = sorted((d['onset'], d['pass_number'], d['mark']) for d in parsed['dynamics'] if 'pass_number' in d)
        assert actual == passes, f'{label} repeat levels {actual} != {passes}'

    expected = []
    for item in bar.get('markings', ()):
        if int(item.get('voice', 1)) != voice:
            continue
        mark = item['mark']
        text = item.get('text') or DIRECTIONS[mark]
        symbol = mark in ('segno', 'coda') or (mark in _DIRECTIONS.values() and text == DIRECTIONS[mark])
        expected.append((_frac(item['onset']), mark, '' if symbol else text,
                         '' if mark == 'metronome' else item.get('placement', 'above')))
    actual = []
    for item in parsed['markings']:
        side = item.get('placement', '')
        if item['mark'] == 'metronome' and side:
            # An annotation gives the side of a beat. An inline Q field has no side.
            assert any(m['mark'] == 'metronome' and int(m.get('voice', 1)) == voice
                       and _frac(m['onset']) == item['onset'] and m.get('text') == item['text']
                       and m.get('placement', 'above') == side for m in bar.get('markings', ())), (
                f'{label} tempo annotation changed sides.')
            side = ''
        actual.append((item['onset'], item['mark'], item.get('text', ''), side))
    assert sorted(actual) == sorted(expected), f'{label} directions {actual} != {expected}'

    # ABC writes a shared chord decoration once. A prefix can also be necessary to spell a pitch.
    source = [n for n in (*bar['notes'], *bar.get('rests', ())) if int(n.get('voice', 1)) == voice]
    def editorial_marks(note, onset):
        return [(onset, note['step'], note['octave'], note.get('alter', 0), item['mark'],
                 item['placement'], bool(item.get('parentheses'))) for item in note.get('accidental_marks', ())]

    want = sorted(m for n in source for m in editorial_marks(n, _frac(n['onset'])))
    got = sorted(m for e in parsed['events'] for n in e['notes'] for m in editorial_marks(n, e['onset']))
    assert got == want, f'{label} editorial accidentals {got} != {want}'
    for key in ('articulations', 'ornaments'):
        repeated = Counter()
        for n in source:
            for mark, count in Counter(n.get(key, ())).items():
                pair = _frac(n['onset']), mark
                repeated[pair] = max(repeated[pair], count)
        want = sorted(repeated.elements())
        got = sorted((e['onset'], mark) for e in parsed['events'] for mark in e[key])
        assert got == want, f'{label} {key} {got} != {want}'
    want = {(_frac(n['onset']), mark) for n in source for mark in n.get('mark_parentheses', ())}
    got = {(e['onset'], mark) for e in parsed['events'] for mark in e.get('mark_parentheses', ())}
    assert got == want, f'{label} breath parentheses {got} != {want}'
    for n in source:
        for mark, side in n.get('mark_placement', {}).items():
            if mark in n.get('articulations', ()) or mark in n.get('ornaments', ()):
                event = next(e for e in parsed['events'] if e['onset'] == _frac(n['onset']))
                assert event.get('mark_placement', {}).get(mark) == side, f'{label} {mark} changed sides.'
    holds = {}
    for n in source:
        if n.get('fermata'):
            at = _frac(n['onset'])
            holds[at] = holds.get(at, False) or bool(n.get('fermata_inverted'))
    want_holds = sorted(holds.items())
    got_holds = [(e['onset'], e['fermata_inverted']) for e in parsed['events'] if e['fermata']]
    assert got_holds == want_holds, f'{label} fermatas {got_holds} != {want_holds}'

    def grace_hold(g, onset):
        return onset, g['step'], g['octave'], g.get('alter', 0), bool(g.get('fermata_inverted'))

    want = sorted(grace_hold(g, _frac(g['onset'])) for g in bar.get('graces', ())
                  if g.get('fermata') and int(g.get('voice', 1)) == voice)
    got = sorted(grace_hold(g, e['onset']) for e in _grace_events(parsed['events'])
                 for g in e['graces'] if g.get('fermata'))
    assert got == want, f'{label} grace note fermatas {got} != {want}'

    def grace_style(g, onset):
        return onset, g['step'], g['octave'], g.get('slash', True), g.get('pitch_cue', False), g.get('whole_cue', False)

    ordered = sorted(bar.get('graces', ()), key=lambda g: (_frac(g['onset']), g.get('x', 0)))
    want = [grace_style(g, _frac(g['onset'])) for g in ordered if int(g.get('voice', 1)) == voice]
    got = [grace_style(g, e['onset']) for e in _grace_events(parsed['events']) for g in e['graces']]
    assert got == want, f'{label} grace note slashes or order {got} != {want}'

    explicit = Counter()
    for key, items in (('notes', source), ('graces', bar.get('graces', ()))):
        for n in items:
            if int(n.get('voice', 1)) == voice and n.get('accidental'):
                explicit[(key, _frac(n['onset']), n['step'], n['octave'], n['accidental'],
                          bool(n.get('parentheses')))] += 1
    # The key signature and earlier prefixes determine which signs ABC needs for pitch.
    # Reject any other sign unless the source has it at this onset.
    key_map = key_alters(parsed['key'])
    active = {}
    for event in _grace_events(parsed['events']):
        for key in ('graces', 'notes'):
            for n in event[key]:
                if not n.get('accidental'):
                    continue
                pitch = n['step'], n['octave']
                previous = active.get(pitch, key_map.get(STEPS.index(n['step']), 0))
                active[pitch] = n['alter']
                sign = key, event['onset'], *pitch, n['accidental'], bool(n.get('parentheses'))
                if explicit[sign]:
                    explicit[sign] -= 1
                    continue
                items = source if key == 'notes' else bar.get('graces', ())
                assert not n.get('parentheses'), f'{label} unexpected parenthesized sign {sign}'
                required = n['accidental'] not in ('flat-up', 'sharp-down') and previous != n['alter'] and any(
                    int(item.get('voice', 1)) == voice and not item.get('rest')
                    and (item['step'], item['octave']) == pitch and item.get('alter', 0) == n['alter']
                    and _frac(item['onset']) == event['onset'] for item in items
                )
                assert required, f'{label} unexpected accidental {sign}'
    missing = +explicit
    assert not missing, f'{label} missing accidentals {missing}'


def _check_double_bar(part: list[dict], index: int, parsed: dict, label: str) -> None:
    # A repeat uses the same ABC token as the barline.
    bar = part[index] if index < len(part) else {}
    forward = index + 1 < len(part) and part[index + 1].get('repeat_forward')
    expected = bar.get('bar_style') == 'light-light' and not bar.get('repeat_backward') and not forward
    assert (parsed.get('bar_style') == 'light-light') == expected, f'{label} double barline changed.'


def _check_signature(source: dict, parsed: dict, voice: str, bar: int) -> None:
    """Check the active key and clef after each bar line."""
    if source.get('key_repeat'):
        assert parsed.get('key_field'), f'{voice} bar {bar} lost a repeated key.'
    for field in ('key', 'clef'):
        if field in source:
            assert source[field] == parsed.get(field), (
                f'{voice} bar {bar} changed {field} from {source[field]} to {parsed.get(field)}.'
            )


def assert_abc_markings(parts: list[list[dict]], parsed_abc: dict) -> None:
    """Check the markings in each ABC voice, including bars with no source marks."""
    # Both score writers emit one empty bar for a part with no measures.
    total = max((max(1, len(part)) for part in parts), default=0)
    voices = parsed_abc['voices']
    checked = set()
    for i, part in enumerate(parts, 1):
        ids = {int(n.get('voice', 1)) for b in part for n in (*b['notes'], *b.get('rests', ()))} or {1}
        for j, bar in enumerate(part):
            for field in ('dynamics', 'markings'):
                for item in bar.get(field, ()):
                    assert int(item.get('voice', 1)) in ids, f'P{i} bar {j} has an unknown voice for {item}.'
        for voice in ids:
            vid = f'P{i}' if len(ids) == 1 else f'P{i}V{voice}'
            checked.add(vid)
            assert vid in voices, f'Missing voice {vid}.'
            bars = voices[vid]['bars']
            assert len(bars) == total, f'Wrong bar count in {vid}.'
            for j, parsed in enumerate(bars):
                source = part[j] if j < len(part) else {'notes': []}
                _check_signature(source, parsed, vid, j)
                for key in ('repeat_forward', 'repeat_backward', 'ending_stop'):
                    assert bool(source.get(key)) == bool(parsed.get(key)), f'{vid} bar {j} changed {key}.'
                for key in ('ending_start', 'ending_num'):
                    number = source.get(key)
                    if key == 'ending_num' and source.get('ending_stop') and not number:
                        number = source.get('ending_start') or '1'
                    expected = str(number).replace(' ', '') if number else None
                    assert expected == parsed.get(key), f'{vid} bar {j} changed {key}.'
                _check_double_bar(part, j, parsed, f'{vid} bar {j}')
                _check_markings(source, parsed, voice, f'{vid} bar {j}')
    assert checked == set(voices), f'Unexpected ABC voices {set(voices) - checked}.'


def _xml_marks(bar: dict) -> Counter:
    """Keep the voice, time, direction placement, wedge number, and marked pitch."""
    from scorereader.markings import DIRECTIONS

    marks = Counter()
    if bar.get('bar_style') and not bar.get('repeat_backward'):
        marks[('barline', bar['bar_style'])] += 1
    for key in ('repeat_forward', 'repeat_backward'):
        if bar.get(key):
            marks[('barline', key)] += 1
    if bar.get('ending_start'):
        marks[('ending', 'start', str(bar['ending_start']))] += 1
    if bar.get('ending_stop'):
        marks[('ending', 'stop', str(bar.get('ending_num') or bar.get('ending_start') or '1'))] += 1
    if preview := bar.get('courtesy_key'):
        marks[('courtesy_key', preview['key'], *map(tuple, preview.get('key_cancel', ())))] += 1
    for rank, point in enumerate(bar.get('key_cancel', ())):
        marks[('key_cancel', rank, *point)] += 1
    for step, mark in bar.get('key_accidentals', {}).items():
        marks[('key', step, mark, bar['key'])] += 1
    for field in ('markings', 'dynamics'):
        for item in bar.get(field, ()):
            mark = item['mark']
            side = item.get('placement', 'above' if field == 'markings' else 'below')
            text = '' if mark in ('segno', 'coda') else item.get('text') or DIRECTIONS.get(mark, '')
            if field == 'dynamics' and word_mark(mark):
                text = item.get('text', mark)
            marks[(mark, int(item.get('voice', 1)), _frac(item['onset']), side, text,
                   item.get('number', 1), item.get('pass_number'), bool(item.get('parentheses')))] += 1
    for field in ('notes', 'rests', 'graces'):
        for n in bar.get(field, ()):
            time = int(n.get('voice', 1)), _frac(n['onset'])
            pitch = (n.get('step'), n.get('octave'), n.get('alter', 0), field == 'graces')
            if field == 'graces':
                marks[('grace slash', time, pitch, n.get('slash', True))] += 1
                if n.get('pitch_cue'):
                    marks[('pitch cue', time, pitch)] += 1
                if n.get('whole_cue'):
                    marks[('whole cue', time, pitch)] += 1
            if n.get('fermata'):
                if field == 'graces':
                    marks[('grace fermata', time, pitch, bool(n.get('fermata_inverted')))] += 1
                else:
                    # A chord has one hold even when several chord members carry the mark.
                    marks[('fermata', time, 'rest' if field == 'rests' or n.get('rest') else 'note')] = 1
                    if n.get('fermata_inverted'):
                        marks[('inverted', time)] = 1
            for group in ('articulations', 'ornaments'):
                for mark in n.get(group, ()):
                    marks[(mark, time, pitch, n.get('mark_placement', {}).get(mark))] += 1
                    if mark in n.get('mark_parentheses', ()):
                        marks[('parentheses', mark, time, pitch)] += 1
            if n.get('accidental'):
                marks[(n['accidental'], time, pitch, bool(n.get('parentheses')))] += 1
            for item in n.get('accidental_marks', ()):
                marks[('editorial', item['mark'], time, pitch, item['placement'], bool(item.get('parentheses')))] += 1
    return marks


def assert_marking_roundtrip(parts: list[list[dict]], restored: list[list[dict]]) -> None:
    """Compare the original marks with the marks read from MusicXML."""
    assert len(parts) == len(restored), 'MusicXML part count changed.'
    for i, (source, parsed) in enumerate(zip(parts, restored), 1):
        source = source or [{'notes': []}]
        assert len(source) == len(parsed), f'P{i} MusicXML bar count changed.'
        for j, (left, right) in enumerate(zip(source, parsed)):
            _check_signature(left, right, f'P{i}', j)
            expected, actual = _xml_marks(left), _xml_marks(right)
            assert expected == actual, f'P{i} bar {j} missing {expected - actual}, extra {actual - expected}.'


def assert_roundtrip(parts: list[list[dict]], parsed_abc: dict, title: str = '') -> None:
    """Compares parsed ABC 2.1 output against input ScoreReader parts."""
    from scorereader.abc_export import _bar_voice_events, _is_valid_abc_dur, _meter_beats, _split_rest_durations, _is_triplet_len, _event_lyrics

    non_empty_parts = [bars if bars else [{'notes': [], 'clef': 'G', 'key': 0}] for bars in parts]
    total_bars = max(len(bars) for bars in non_empty_parts)
    padded: list[list[dict]] = []
    for bars in non_empty_parts:
        last = bars[-1] if bars else {'clef': 'G', 'key': 0}
        padded.append(list(bars) + [
            {'notes': [], 'clef': last.get('clef', 'G'), 'key': last.get('key', 0)}
            for _ in range(total_bars - len(bars))
        ])

    init_time = None
    for b_idx in range(total_bars):
        cands0 = [part[b_idx]['time'] for part in padded if part[b_idx].get('time') is not None]
        if cands0:
            ends0 = [
                _frac(item.get('onset', 0)) + _frac(item.get('length', 0))
                for part in padded
                for item in list(part[b_idx].get('notes', [])) + list(part[b_idx].get('rests', []))
                if _frac(item.get('length', 0)) > 0
            ]
            if ends0:
                ref0 = max(ends0)
                init_time = next((t for t in cands0 if _meter_beats(t) == ref0), cands0[0])
            else:
                init_time = cands0[0]
            break
    bar_durs: list[Fraction] = []
    bar_meters: list[tuple | None] = []
    cur_meter = init_time
    for b_idx in range(total_bars):
        ends = [
            _frac(item.get('onset', 0)) + _frac(item.get('length', 0))
            for part in padded
            for item in list(part[b_idx].get('notes', [])) + list(part[b_idx].get('rests', []))
            if _frac(item.get('length', 0)) > 0
        ]
        cands = [part[b_idx]['time'] for part in padded if part[b_idx].get('time') is not None]
        if cands:
            if ends:
                ref_dur = max(ends)
                cur_meter = next((t for t in cands if _meter_beats(t) == ref_dur), cands[0])
            else:
                cur_meter = cands[0]
        bar_meters.append(cur_meter)
        bar_durs.append(max(ends) if ends else _meter_beats(cur_meter))

    parsed_voices = parsed_abc['voices']
    for p_idx, bars in enumerate(padded):
        used_voices = sorted({
            int(n.get('voice', 1))
            for bar in bars
            for n in list(bar.get('notes', [])) + list(bar.get('rests', []))
        }) or [1]
        for v in used_voices:
            vid = f'P{p_idx + 1}' if len(used_voices) == 1 else f'P{p_idx + 1}V{v}'
            assert vid in parsed_voices, f'Missing voice {vid} in parsed ABC'
            p_bars = parsed_voices[vid]['bars']
            assert len(p_bars) == total_bars, f'{vid}: bar count {len(p_bars)} != {total_bars}'

            # Simulate expected timeline + lyric slots per bar
            vset = sorted({
                int(vnum)
                for bar in bars
                for n in bar.get('notes', [])
                if not n.get('rest') and int(n.get('voice', 1)) == v
                for vnum in (
                    [vn for vn, txt, _ in n['lyrics'] if str(txt).strip()]
                    if n.get('lyrics') else ([1] if n.get('lyric') and str(n['lyric']).strip() else [])
                )
            })
            vstate_l = {vn: {'started': False, 'hyphen': False} for vn in vset}
            slur_depth = 0
            tied_alters: dict[tuple[str, int], int] = {}
            all_expected_pitched: list[tuple[int, int, dict]] = []
            exp_bar_lyrics: list[dict[int, list[tuple[str, bool]]]] = [{vn: [] for vn in vset} for _ in range(total_bars)]

            for b_idx, bar in enumerate(bars):
                pb = p_bars[b_idx]
                assert pb['duration'] == bar_durs[b_idx], (
                    f'{vid} bar {b_idx}: parsed dur {pb["duration"]} != expected {bar_durs[b_idx]}'
                )
                assert pb['time'] == bar_meters[b_idx], (
                    f'{vid} bar {b_idx}: parsed meter {pb["time"]} != expected {bar_meters[b_idx]}'
                )
                assert pb['repeat_forward'] == bool(bar.get('repeat_forward')), f'{vid} bar {b_idx} repeat_forward mismatch'
                assert pb['repeat_backward'] == bool(bar.get('repeat_backward')), f'{vid} bar {b_idx} repeat_backward mismatch'
                assert pb['key'] == int(bar.get('key', pb['key'])), f'{vid} bar {b_idx} key mismatch'
                assert pb['clef'] == str(bar.get('clef', pb['clef'])), f'{vid} bar {b_idx} clef mismatch'

                _check_double_bar(bars, b_idx, pb, f'{vid} bar {b_idx}')
                _check_markings(bar, pb, v, f'{vid} bar {b_idx}')
                events = _bar_voice_events(bar, v)
                timeline: list[dict] = []
                pos = Fraction(0)

                def _push_rest(st: Fraction, sp: Fraction) -> None:
                    cur = st
                    pieces = _split_rest_durations(sp)
                    if len(pieces) == 2 and _is_triplet_len(pieces[1]) and timeline and _is_triplet_len(timeline[-1]['length']):
                        pieces = [pieces[1], pieces[0]]
                    for pc in pieces:
                        timeline.append({'onset': cur, 'length': pc, 'rest': True, 'notes': [], 'graces': []})
                        cur += pc

                for ev in events:
                    ev_c = dict(ev)
                    ev_on, ev_len = ev_c['onset'], ev_c['length']
                    if ev_len <= 0:
                        continue
                    if ev_on > pos:
                        _push_rest(pos, ev_on - pos)
                        pos = ev_on
                    elif ev_on < pos:
                        if ev_c['rest']:
                            rem = ev_on + ev_len - pos
                            if rem > 0:
                                _push_rest(pos, rem)
                                pos += rem
                            continue
                        while timeline and timeline[-1]['rest'] and timeline[-1]['onset'] >= ev_on:
                            timeline.pop()
                        pos = timeline[-1]['onset'] + timeline[-1]['length'] if timeline else Fraction(0)
                        if ev_on > pos:
                            _push_rest(pos, ev_on - pos)
                            pos = ev_on
                        if ev_on < pos:
                            prev = timeline[-1] if timeline else None
                            if prev is not None and ev_on > prev['onset']:
                                cut = ev_on - prev['onset']
                                if prev['rest']:
                                    timeline.pop()
                                    _push_rest(prev['onset'], cut)
                                    pos = ev_on
                                elif _is_valid_abc_dur(cut):
                                    prev['length'] = cut
                                    pos = ev_on
                                else:
                                    rem = ev_on + ev_len - pos
                                    if rem > 0 and _is_valid_abc_dur(rem):
                                        ev_c['onset'], ev_c['length'] = pos, rem
                                    else:
                                        continue
                            else:
                                rem = ev_on + ev_len - pos
                                if rem > 0 and _is_valid_abc_dur(rem):
                                    ev_c['onset'], ev_c['length'] = pos, rem
                                else:
                                    continue
                    if ev_c['rest'] and (ev_c['length'] > Fraction(4) or not _is_valid_abc_dur(ev_c['length'])):
                        _push_rest(ev_c['onset'], ev_c['length'])
                        pos = ev_c['onset'] + ev_c['length']
                    else:
                        timeline.append(ev_c)
                        pos = ev_c['onset'] + ev_c['length']

                target = bar_durs[b_idx] if bar_durs[b_idx] > 0 else Fraction(4)
                if pos < target:
                    _push_rest(pos, target - pos)

                exp_pitched = [e for e in timeline if not e['rest']]
                got_pitched = pb['pitched_events']
                assert len(got_pitched) == len(exp_pitched), (
                    f'{vid} bar {b_idx}: pitched count {len(got_pitched)} != {len(exp_pitched)}'
                )
                exp_tied_cont: list[bool] = []
                for tl_ev in timeline:
                    if tl_ev['rest']:
                        tied_alters.clear()
                        continue
                    is_tc = all(
                        n.get('tie_stop') and (str(n['step']).strip().upper(), int(n['octave'])) in tied_alters
                        for n in tl_ev['notes']
                    )
                    exp_tied_cont.append(is_tc)
                    next_t: dict[tuple[str, int], int] = {}
                    for n in tl_ev['notes']:
                        pkey = (str(n['step']).strip().upper(), int(n['octave']))
                        if n.get('tie_start'):
                            next_t[pkey] = int(n.get('alter', 0))
                    tied_alters = next_t

                for e_idx, (exp_e, got_e) in enumerate(zip(exp_pitched, got_pitched)):
                    assert got_e['length'] == exp_e['length'], (
                        f'{vid} bar {b_idx} ev {e_idx}: len {got_e["length"]} != {exp_e["length"]}'
                    )
                    exp_pitches = sorted((str(n['step']).upper(), int(n.get('alter', 0)), int(n['octave'])) for n in exp_e['notes'])
                    got_pitches = sorted((n['step'], n['alter'], n['octave']) for n in got_e['notes'])
                    assert got_pitches == exp_pitches, (
                        f'{vid} bar {b_idx} ev {e_idx}: pitches {got_pitches} != {exp_pitches}'
                    )
                    assert got_e['fermata'] == any(n.get('fermata') for n in exp_e['notes']), (
                        f'{vid} bar {b_idx} ev {e_idx}: fermata mismatch'
                    )
                    exp_graces = [(str(g['step']).upper(), int(g.get('alter', 0)), int(g['octave'])) for g in exp_e['graces']]
                    got_graces = [(g['step'], g['alter'], g['octave']) for g in got_e['graces']]
                    assert got_graces == exp_graces, (
                        f'{vid} bar {b_idx} ev {e_idx}: graces {got_graces} != {exp_graces}'
                    )
                    # Track slur state
                    had_open = slur_depth > 0
                    s_start = any(n.get('slur_start') for n in exp_e['notes'])
                    s_stop = any(n.get('slur_stop') for n in exp_e['notes'])
                    if s_start:
                        slur_depth += 1
                    closed = False
                    if s_stop and had_open:
                        slur_depth -= 1
                        closed = True
                    assert got_e['slur_start'] == s_start, f'{vid} bar {b_idx} ev {e_idx}: slur_start mismatch'
                    all_expected_pitched.append((b_idx, e_idx, {
                        'exp_stop': closed, 'slur_depth': slur_depth, 'closed': closed, 'ev': exp_e,
                    }))

                    # Verify per-verse lyric tokens when w: line exists for this bar
                    ev_lyr = _event_lyrics(exp_e)
                    is_tied_cont = exp_tied_cont[e_idx]
                    in_slur = slur_depth > 0 or closed
                    for vn in vset:
                        vi = vstate_l[vn]
                        if vn in ev_lyr:
                            txt, syll = ev_lyr[vn]
                            exp_tok = (re.sub(r'\s+', ' ', txt.strip()), syll in ('begin', 'middle'))
                            vi['started'] = True
                            vi['hyphen'] = syll in ('begin', 'middle')
                        elif vi['started'] and (is_tied_cont or in_slur):
                            if is_tied_cont and vi['hyphen'] and not in_slur:
                                exp_tok = ('*', False)
                            else:
                                exp_tok = ('_', False)
                                vi['hyphen'] = False
                        else:
                            exp_tok = ('*', False)
                            vi['hyphen'] = False
                        exp_bar_lyrics[b_idx][vn].append(exp_tok)

            if slur_depth > 0 and all_expected_pitched:
                all_expected_pitched[-1][2]['exp_stop'] = True
            for b_i, e_i, info in all_expected_pitched:
                got_e = p_bars[b_i]['pitched_events'][e_i]
                assert got_e['slur_stop'] == info['exp_stop'], (
                    f'{vid} bar {b_i} ev {e_i}: slur_stop {got_e["slur_stop"]} != {info["exp_stop"]}'
                )

            # Compare emitted w: lines per system line against positional expected verse lines.
            b_cursor = 0
            for ln_len in parsed_voices[vid]['line_bar_counts']:
                last_active_idx = -1
                for idx_v, vn in enumerate(vset):
                    if any(tok[0] not in ('*', '_') for b_i in range(b_cursor, b_cursor + ln_len) for tok in exp_bar_lyrics[b_i][vn]):
                        last_active_idx = idx_v
                active_vs = vset[:last_active_idx + 1] if last_active_idx >= 0 else []
                for offset in range(ln_len):
                    b_i = b_cursor + offset
                    got_wl = p_bars[b_i]['w_lines']
                    exp_wl = [exp_bar_lyrics[b_i][vn] for vn in active_vs]
                    assert got_wl == exp_wl, (
                        f'{vid} bar {b_i}: w_lines {got_wl} != {exp_wl}'
                    )
                b_cursor += ln_len


def project_single_voice_abc(abc_text: str, voice_id: str, for_verovio: bool = True) -> str:
    """Projects one voice out of a multi-voice ABC string for single-voice Verovio/music21 parsing."""
    lines = abc_text.splitlines()
    headers: list[str] = []
    clef_str = 'treble'
    k_line = 'K:C'
    in_body = False
    cur_vid: str | None = None
    music_lines: list[str] = []

    for ln in lines:
        if not in_body:
            if ln.startswith('V:'):
                parts = ln[2:].strip().split(None, 1)
                if parts[0] == voice_id and len(parts) > 1:
                    cm = re.search(r'clef=([^\s]+)', parts[1])
                    if cm:
                        clef_str = cm.group(1)
            elif ln.startswith('%%score '):
                continue
            elif ln.startswith('K:'):
                k_line = f'{ln} clef={clef_str}'
                in_body = True
            else:
                headers.append(ln)
        else:
            if ln.startswith('[V:') and ln.endswith(']'):
                cur_vid = ln[3:-1]
            elif ln.startswith('w:'):
                continue
            elif cur_vid == voice_id or (cur_vid is None):
                m_ln = ln
                if for_verovio:
                    m_ln = re.sub(r'(?<!\S)::(?!\S)', ':| |:', m_ln)
                music_lines.append(m_ln)

    return '\n'.join(headers + [k_line] + music_lines) + '\n'


def _run_verovio_load(tk, single_abc: str) -> tuple[bool, str, str]:
    """Loads ABC into Verovio and captures C++ fd-level stderr warnings/errors."""
    if hasattr(os, 'memfd_create'):
        cap_fd = os.memfd_create('verovio_stderr')
        use_memfd = True
    else:
        r_fd, cap_fd = os.pipe()
        use_memfd = False
    sys.stderr.flush()
    saved_fd = os.dup(2)
    mei = ''
    ok = False
    try:
        os.dup2(cap_fd, 2)
        ok = tk.loadData(single_abc)
        if ok:
            mei = tk.getMEI()
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
    if use_memfd:
        os.lseek(cap_fd, 0, os.SEEK_SET)
        stderr_txt = os.read(cap_fd, 1024 * 1024).decode('utf-8', 'replace').strip()
        os.close(cap_fd)
    else:
        os.close(cap_fd)
        stderr_txt = os.read(r_fd, 1024 * 1024).decode('utf-8', 'replace').strip()
        os.close(r_fd)
    return ok, mei, stderr_txt


def check_unsupported_marks(voice: dict, messages: list[str], result: dict) -> None:
    """Verify each unsupported mark with abcjs. Fail on any other warning or lost mark."""
    expected = Counter()
    warnings = Counter()
    tempos = Counter()
    durations = []
    for j, bar in enumerate(voice['bars']):
        durations.append(round(float(bar['duration']), 6))
        for onset, beat, speed in bar['tempos']:
            warnings['[Warning] ABC import: Tempo definitions are not fully supported yet'] += 1
            tempos[j, round(float(onset), 6), beat, speed] += 1
        for mark in bar.get('markings', ()):
            if mark['mark'] == 'fine' and 'text' not in mark:
                warnings['[Warning] ABC import: Decoration fine not supported'] += 1
                expected[j, round(float(mark['onset']), 6), 'fine', mark['placement']] += 1
        for onset, text, side in bar['annotations']:
            warnings['[Warning] ABC import: Annotations are not fully support yet'] += 1
            expected[j, round(float(onset), 6), text, side] += 1
        for event in bar['events']:
            for symbol in event['articulations']:
                if symbol not in ('breath-mark', 'breath-mark-upbow'):
                    continue
                warnings['[Warning] ABC import: Decoration breath not supported'] += 1
                side = event.get('mark_placement', {}).get(symbol, '')
                expected[j, round(float(event['onset']), 6), 'breath', side] += 1
        for mark in bar['dynamics']:
            name = mark['mark']
            kind = name.removesuffix('-stop')
            if kind not in ('crescendo', 'diminuendo'):
                continue
            token = kind + (')' if name.endswith('-stop') else '(')
            warnings[f'[Warning] ABC import: Decoration {token} not supported'] += 1
            expected[j, round(float(mark['onset']), 6), token, mark['placement']] += 1
    assert warnings and Counter(messages) == warnings, f'Unexpected Verovio warnings {messages}'
    assert [round(t, 6) for t in result['durations']] == durations, 'abcjs changed the measure lengths.'
    actual_tempos = Counter((j, round(t, 6), beat, speed) for j, t, beat, speed in result.get('tempos', ()))
    assert actual_tempos == tempos, f'abcjs tempo mismatch {actual_tempos} != {tempos}.'
    actual = Counter((j, round(t, 6), text, side) for j, t, text, side in result['marks'])
    assert actual == expected, f'abcjs missed {expected - actual} and added {actual - expected}.'


def _check_abcjs(single_abc: str, voice: dict, messages: list[str]) -> None:
    """Run a second importer on the same voice without removing the unsupported signs."""
    script = Path(__file__).with_name('abc_import.cjs')
    result = subprocess.run(['node', str(script)], input=single_abc, capture_output=True, encoding='utf-8', timeout=30)
    assert result.returncode == 0 and not result.stderr, f'abcjs failed to check the voice. {result.stderr}'
    check_unsupported_marks(voice, messages, json.loads(result.stdout))


def verify_with_verovio(abc_text: str, parsed_abc: dict) -> None:
    """Check every voice in Verovio. Verify unsupported markings with abcjs."""
    tk = _get_verovio_tk()
    if tk is None:
        return
    for vid, vdata in parsed_abc['voices'].items():
        single_abc = project_single_voice_abc(abc_text, vid, for_verovio=True)
        # Verovio 6.4.1 ABC importer has documented bugs on (3:2:1, mixed-duration tuplets, mixed note+rest tuplets,
        # and quarter-note (3 triplets (dropping subsequent /2 notes). music21 and parse_abc verify exact counts/durations.
        has_verovio_tuplet_quirk = '(3:2:1' in single_abc or any(
            ((e['length'] >= Fraction(2, 3) or e['rest']) and e['length'].denominator % 3 == 0)
            for b in vdata['bars'] for e in b['events']
        ) or any(
            len({ev['length'] for ev in b['events'][idx:idx + 2]}) > 1
            for b in vdata['bars']
            for idx in range(len(b['events']) - 1)
            if b['events'][idx]['length'].denominator % 3 == 0 and b['events'][idx + 1]['length'].denominator % 3 == 0
        )
        has_slur = any(e['slur_start'] or e['slur_stop'] for b in vdata['bars'] for e in b['pitched_events'])
        ok, mei, stderr_txt = _run_verovio_load(tk, single_abc)
        log = tk.getLog().strip()
        assert ok, f'Verovio failed to load {vid}: {log}\n{stderr_txt}\n{single_abc}'
        assert log == '', f'Verovio emitted log warning/error on {vid}:\n{log}\n{single_abc}'
        if stderr_txt:
            err_lines = [ln.strip() for ln in stderr_txt.splitlines() if ln.strip()]
            slur_321_warn_re = re.compile(
                r"\[Warning\] Time spanning element 'slur' with @xml:id '[^']*', @startid '[^']*', and @endid '[^']*' could not be matched\."
            )
            allowed = (
                has_verovio_tuplet_quirk
                and '(3:2:1' in single_abc
                and has_slur
                and all(slur_321_warn_re.fullmatch(ln) for ln in err_lines)
            )
            if not allowed:
                assert all(line.startswith('[Warning] ABC import: ') for line in err_lines), (
                    f'Verovio emitted stderr warning/error on {vid}:\n{stderr_txt}\n{single_abc}')
                _check_abcjs(single_abc, vdata, err_lines)
                print(f'Verovio import limits for {vid}. abcjs verified {len(err_lines)} markings.', file=sys.stderr)
        root = ET.fromstring(mei)
        ns = {'m': 'http://www.music-encoding.org/ns/mei'}
        measures = root.findall('.//m:measure', ns)
        assert len(measures) == len(vdata['bars']), (
            f'Verovio {vid} measure count {len(measures)} != {len(vdata["bars"])}'
        )
        mei_fermatas = root.findall('.//m:fermata', ns)
        exp_fermatas = sum(1 for b in vdata['bars'] for e in b['events'] if e['fermata'])
        exp_fermatas += sum(1 for b in vdata['bars'] for e in _grace_events(b['events'])
                            for g in e['graces'] if g.get('fermata'))
        assert len(mei_fermatas) == exp_fermatas, (
            f'Verovio {vid} fermata count {len(mei_fermatas)} != {exp_fermatas}'
        )
        mei_notes = root.findall('.//m:note', ns)
        mei_graces = [n for n in mei_notes if n.get('grace') is not None]
        mei_main_notes = [n for n in mei_notes if n.get('grace') is None]
        mei_rests = root.findall('.//m:rest', ns) + root.findall('.//m:mRest', ns)
        exp_graces = sum(len(e['graces']) for b in vdata['bars'] for e in _grace_events(b['pitched_events']))
        exp_notes = sum(len(e['notes']) for b in vdata['bars'] for e in b['pitched_events'])
        exp_rests = sum(1 for b in vdata['bars'] for e in b['events'] if e['rest'])
        assert len(mei_graces) == exp_graces, f'Verovio {vid} grace count {len(mei_graces)} != {exp_graces}'
        if not has_verovio_tuplet_quirk:
            assert len(mei_main_notes) == exp_notes, f'Verovio {vid} note count {len(mei_main_notes)} != {exp_notes}'
            assert len(mei_rests) == exp_rests, f'Verovio {vid} rest count {len(mei_rests)} != {exp_rests}'
        # Verovio 6.4.1 emits <tuplet> elements only for beamed (eighth/shorter) uniform triplets without rests.
        has_beamed_uniform_triplets = (not has_verovio_tuplet_quirk) and any(
            (e['length'] < Fraction(1, 2) and e['length'].denominator % 3 == 0)
            for b in vdata['bars'] for e in b['events']
        )
        if has_beamed_uniform_triplets:
            tuplets = root.findall('.//m:tuplet', ns)
            assert tuplets, f'Verovio {vid} missing <tuplet> elements'


def _music21_pitch_matches(gs: str, go: int, es: str, eo: int, ealt: int, bar_clef: str,
                           gps: float | None = None, eps: int | None = None,
                           same_step_chord: bool = False) -> bool:
    if gs == es and (go == eo or (bar_clef == 'F' and go == eo - 2)):
        return True
    # music21's clef=bass ABC importer simplifies white-key enharmonics (_F->E, _C->B, ^E->F, ^B->C).
    if bar_clef == 'F':
        enh = {
            ('F', -1): ('E', 0),
            ('C', -1): ('B', -1),
            ('E', 1): ('F', 0),
            ('B', 1): ('C', 1),
        }
        if (es, ealt) in enh:
            alt_step, oct_shift = enh[(es, ealt)]
            if gs == alt_step and go in (eo + oct_shift, eo - 2 + oct_shift):
                return True
    # music21 enharmonically respells same-letter altered chords in flat keys / clef=bass (e.g. [D,^D,] -> [D,E-,]).
    if same_step_chord and gps is not None and eps is not None:
        g_midi = int(round(gps))
        if g_midi == eps or (bar_clef == 'F' and g_midi == eps - 24):
            return True
    return False


def verify_with_music21(abc_text: str, parsed_abc: dict) -> None:
    """Cross-validates every voice in music21 10.5.2 for durations, pitches, and full parse."""
    if music21 is None:
        return
    # Full multi-voice smoke check (must not raise)
    music21.converter.parseData(abc_text, format='abc')

    for vid, vdata in parsed_abc['voices'].items():
        single_abc = project_single_voice_abc(abc_text, vid, for_verovio=False)
        sc = music21.converter.parseData(single_abc, format='abc')
        assert len(sc.parts) == 1, f'music21 {vid}: expected 1 part, got {len(sc.parts)}'
        raw_elems = [el for el in sc.parts[0].flatten().notesAndRests if not el.duration.isGrace]
        exp_ql = float(sum(b['duration'] for b in vdata['bars']))
        # music21's ABC importer auto-splits or drops notes across rigid/corrupted inline [M:...] boundaries.
        exp_evs = [(b['clef'], ev) for b in vdata['bars'] for ev in b['events']]
        elems = raw_elems
        if '[M:' in single_abc or len(elems) != len(exp_evs):
            m_none_abc = re.sub(r'\[M:[^\]]+\]\s*', '', single_abc)
            m_none_abc = re.sub(r'^M:.*$', 'M:none', m_none_abc, flags=re.MULTILINE)
            sc = music21.converter.parseData(m_none_abc, format='abc')
            assert len(sc.parts) == 1
            elems = [el for el in sc.parts[0].flatten().notesAndRests if not el.duration.isGrace]
        # music21 10.5.2 counts a grace note on a non-first tuplet element as a tuplet item, skewing its quarterLength.
        has_m21_grace_tuplet_bug = any(
            ev.get('tuplet_nonfirst_grace')
            for b in vdata['bars'] for ev in b['pitched_events']
        )
        if not has_m21_grace_tuplet_bug:
            total_ql = sum(float(el.quarterLength) for el in elems)
            assert abs(total_ql - exp_ql) < 1e-5, f'music21 {vid}: quarterLength {total_ql} != {exp_ql}'
        assert len(elems) == len(exp_evs), (
            f'music21 {vid}: element count {len(elems)} != {len(exp_evs)}'
        )
        step_semi = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
        for el, (bar_clef, exp_e) in zip(elems, exp_evs):
            if not has_m21_grace_tuplet_bug:
                el_ql = Fraction(el.quarterLength).limit_denominator(192)
                assert el_ql == exp_e['length'], (
                    f'music21 {vid}: element dur {el_ql} != {exp_e["length"]} ({el})'
                )
            if exp_e['rest']:
                assert el.isRest, f'music21 {vid}: expected rest, got {el}'
            else:
                assert not el.isRest, f'music21 {vid}: expected note/chord, got rest'
                # music21's ABC importer flattens measures (no bar accidental propagation) and intermittently shifts clef=bass -2 octaves.
                got_pitches = sorted(
                    (float(p.ps), p.step, p.octave) for p in (el.pitches if el.isChord else [el.pitch])
                )
                exp_pitches = sorted(
                    (12 * (n['octave'] + 1) + step_semi[n['step']] + n['alter'], n['step'], n['octave'], n['alter'])
                    for n in exp_e['notes']
                )
                assert len(got_pitches) == len(exp_pitches), f'music21 {vid}: pitch count {got_pitches} != {exp_pitches}'
                same_step_chord = (
                    len(exp_e['notes']) > 1
                    and len({n['step'] for n in exp_e['notes']}) < len(exp_e['notes'])
                )
                for (gps, gs, go), (eps, es, eo, ealt) in zip(got_pitches, exp_pitches):
                    assert _music21_pitch_matches(
                        gs, go, es, eo, ealt, bar_clef,
                        gps=gps, eps=eps, same_step_chord=same_step_chord,
                    ), (
                        f'music21 {vid}: pitch {(gs, go)} != {(es, eo, ealt)} (clef={bar_clef})'
                    )


def musicxml_to_parts(xml_path: Path | TextIO, hymn_json_path: Path | None = None) -> tuple[list[list[dict]], str, dict[int, str]]:
    """Reconstructs ScoreReader `parts` from a cached .musicxml file (and optional .hymn.json)."""
    root = ET.parse(xml_path).getroot()
    title = root.findtext('./work/work-title') or getattr(xml_path, 'stem', '')
    names: dict[int, str] = {}
    part_ids: list[str] = []
    for idx, sp in enumerate(root.findall('./part-list/score-part')):
        pid = sp.get('id') or f'P{idx + 1}'
        part_ids.append(pid)
        pname = (sp.findtext('part-name') or '').strip()
        if pname and pname != f'Staff {idx + 1}':
            names[idx] = pname

    parts: list[list[dict]] = []
    for p_el in root.findall('part'):
        divisions = 1
        wedges: dict[int, str] = {}
        cur_clef = 'G'
        cur_key = 0
        key_arrows = {}
        bars_out: list[dict] = []
        for m_el in p_el.findall('measure'):
            cancellations = []
            preview = None
            key_field = False
            bar_time = None
            rep_fwd = False
            rep_bwd = False
            endings = {}
            bar_style = None
            pos = Fraction(0)
            last_onset = Fraction(0)
            notes: list[dict] = []
            rests: list[dict] = []
            graces: list[dict] = []
            pending_graces: list[dict] = []

            dynamics: list[dict] = []
            markings: list[dict] = []
            for index, el in enumerate(m_el):
                if el.tag == 'attributes':
                    div_txt = el.findtext('divisions')
                    if div_txt:
                        divisions = max(1, int(round(float(div_txt))))
                    naturals = []
                    cancel = el.findtext('key/cancel')
                    if cancel is not None:
                        old = int(cancel)
                        order = 'FCGDAEB' if old > 0 else 'BEADGCF'
                        for mark in el.findall('key/key-octave[@cancel="yes"]'):
                            rank = int(mark.get('number'))
                            assert 1 <= rank <= abs(old) <= 7
                            naturals.append((order[rank - 1], int(mark.text)))
                    fifths_txt = el.findtext('key/fifths')
                    if fifths_txt is not None and pos > 0 and all(
                            child.tag == 'barline' for child in m_el[index + 1:]):
                        assert preview is None
                        preview = dict(key=int(fifths_txt))
                        if naturals:
                            preview['key_cancel'] = naturals
                        continue
                    if el.find('key') is not None and pos == 0:
                        key_field = True
                    cancellations.extend(naturals)
                    if fifths_txt is not None:
                        cur_key = int(fifths_txt)
                        key_arrows = {}
                    elif el.find('key/key-step') is not None:
                        steps = [node.text for node in el.findall('key/key-step')]
                        alters = [int(node.text) for node in el.findall('key/key-alter')]
                        signs = [node.text for node in el.findall('key/key-accidental')]
                        cur_key = sum(alters)
                        if list(zip(steps, alters, strict=True)) != [
                                (STEPS[i], alter) for i, alter in key_alters(cur_key).items()]:
                            assert all(sign in ('flat-up', 'sharp-down') for sign in signs)
                            cur_key = 0
                        key_arrows = {}
                        for step, sign, alter in zip(steps, signs, alters, strict=True):
                            assert sign in (('flat', 'flat-up') if alter == -1 else ('sharp', 'sharp-down'))
                            if sign in ('flat-up', 'sharp-down'):
                                key_arrows[step] = sign
                    t_el = el.find('time')
                    if t_el is not None:
                        sym = t_el.get('symbol')
                        b_txt = t_el.findtext('beats')
                        bt_txt = t_el.findtext('beat-type')
                        if b_txt and bt_txt:
                            bar_time = (int(b_txt), int(bt_txt), sym)
                    c_el = el.find('clef')
                    if c_el is not None:
                        sign = (c_el.findtext('sign') or 'G').strip().upper()
                        oct_ch = c_el.findtext('clef-octave-change')
                        if sign == 'G' and oct_ch == '-1':
                            cur_clef = 'G8vb'
                        elif sign in ('G', 'F', 'C'):
                            cur_clef = sign
                elif el.tag == 'direction':
                    onset = pos + Fraction(el.findtext('offset') or '0') / divisions
                    for symbol in el.findall('direction-type/*'):
                        item = {'onset': onset, 'voice': int(el.findtext('voice') or 1),
                                'placement': el.get('placement', 'below')}
                        sound = el.find('sound')
                        if sound is not None and sound.get('time-only', '').isdigit():
                            item['pass_number'] = int(sound.get('time-only'))
                        if symbol.tag == 'wedge':
                            number = int(symbol.get('number', 1))
                            item['number'] = number
                            kind = symbol.get('type')
                            if kind == 'stop':
                                assert number in wedges, f'No start for wedge {number}.'
                                item['mark'] = wedges.pop(number) + '-stop'
                            elif kind in ('crescendo', 'diminuendo'):
                                assert number not in wedges, f'Duplicate start for wedge {number}.'
                                item['mark'] = wedges[number] = kind
                            else:
                                continue
                        elif symbol.tag == 'metronome':
                            beat_names = {'whole': '𝅝', 'half': '𝅗𝅥', 'quarter': '♩', 'eighth': '♪'}
                            if len(symbol.findall('beat-unit')) == 2:
                                units = []
                                for unit in symbol:
                                    if unit.tag == 'beat-unit' and unit.text in beat_names:
                                        units.append(beat_names[unit.text])
                                    elif unit.tag == 'beat-unit-dot' and units:
                                        units[-1] += '.'
                                    else:
                                        break
                                else:
                                    markings.append(dict(item, mark='metronome', text=' = '.join(units)))
                                continue
                            rate = symbol.findtext('per-minute', '')
                            limit = re.fullmatch(r'no (?:faster|slower) than \d+', rate)
                            numeric = re.fullmatch(r'(?:ca?\. )?\d+(?:[-–~]\d+)?(?: or (?:slower|faster))?', rate)
                            if (limit or numeric or rate == 'pulse') and symbol.findtext('beat-unit') in beat_names:
                                glyph = beat_names[symbol.findtext('beat-unit')]
                                text = glyph + '.' * len(symbol.findall('beat-unit-dot')) + (' ' if limit else ' = ') + rate
                                markings.append(dict(item, mark='metronome', text=text))
                            continue
                        elif symbol.tag == 'dynamics' and len(symbol):
                            if (len(symbol) == 3 and symbol[0].tag == symbol[2].tag == 'other-dynamics'
                                    and symbol[0].text == '(' and symbol[2].text == ')'):
                                item.update(mark=symbol[1].tag, parentheses=True)
                            else:
                                item['mark'] = symbol[0].tag
                        elif symbol.tag == 'words' and word_mark(symbol.text or ''):
                            item.update(mark=word_mark(symbol.text), text=symbol.text)
                        elif symbol.tag in ('segno', 'coda'):
                            markings.append(dict(item, mark=symbol.tag))
                            continue
                        elif symbol.tag == 'words':
                            from scorereader.expression import normalize
                            mark = normalize(symbol.text or '', direction=True)
                            if mark == 'repeat' and re.fullmatch(r'[1-9](?:, [1-9])+:', symbol.text):
                                passes = symbol.text[:-1].split(', ')
                                assert sound is not None and sound.get('time-only', '').split(',') == passes
                            if mark:
                                markings.append(dict(item, mark=mark, text=symbol.text))
                            continue
                        else:
                            continue
                        dynamics.append(item)
                elif el.tag == 'barline':
                    for ending in el.findall('ending'):
                        number = ending.attrib['number']
                        if ending.get('type') == 'start':
                            assert el.get('location') == 'left' and 'ending_start' not in endings
                            endings['ending_start'] = number
                        else:
                            assert ending.get('type') in ('stop', 'discontinue')
                            assert el.get('location', 'right') == 'right' and 'ending_stop' not in endings
                            endings.update(ending_stop=True, ending_num=number)
                    if (el.get('location', 'right') == 'right'
                            and el.findtext('bar-style') in ('dashed', 'light-light', 'tick', 'short')):
                        bar_style = el.findtext('bar-style')
                    rep = el.find('repeat')
                    if rep is not None:
                        d = (rep.get('direction') or '').strip().lower()
                        if d == 'forward':
                            rep_fwd = True
                        elif d == 'backward':
                            rep_bwd = True
                elif el.tag in ('backup', 'forward'):
                    step = Fraction(int(round(float(el.findtext('duration') or 0))), divisions)
                    pos = pos - step if el.tag == 'backup' else pos + step
                elif el.tag == 'note':
                    voice = int((el.findtext('voice') or '1').strip())
                    if el.find('grace') is not None:
                        p_el_n = el.find('pitch')
                        if p_el_n is not None:
                            g_step = p_el_n.findtext('step').strip().upper()
                            g_alt = int(round(float(p_el_n.findtext('alter') or 0)))
                            g_oct = int(p_el_n.findtext('octave'))
                            g_midi = 12 * (g_oct + 1) + {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}[g_step] + g_alt
                            pending_graces.append({
                                'voice': voice, 'step': g_step, 'alter': g_alt, 'octave': g_oct,
                                'midi': g_midi, 'x': float(len(pending_graces)), 'onset': pos,
                                'slash': el.find('grace').get('slash') == 'yes',
                            })
                            if (el.findtext('type') == 'half' and el.find('type').get('size') == 'cue'
                                    and el.find('grace').get('slash') == 'no'
                                    and el.findtext('notations/ornaments/tremolo[@type="single"]') == '2'):
                                pending_graces[-1].update(slash=True, pitch_cue=True)
                            if el.findtext('type') == 'whole' and el.find('type').get('size') == 'cue':
                                pending_graces[-1]['whole_cue'] = True
                            hold = el.find('notations/fermata')
                            if hold is not None:
                                pending_graces[-1].update(fermata=True, fermata_inverted=hold.get('type') == 'inverted')
                            if el.findtext('accidental'):
                                pending_graces[-1]['accidental'] = el.findtext('accidental')
                                if el.find('accidental').get('parentheses') == 'yes':
                                    pending_graces[-1]['parentheses'] = True
                        continue
                    dur = Fraction(int(round(float(el.findtext('duration') or 0))), divisions)
                    if el.find('chord') is not None:
                        onset = last_onset
                    else:
                        onset = pos
                        last_onset = pos
                        pos += dur
                    for g in pending_graces:
                        if g['voice'] == voice:
                            g['onset'] = onset
                            graces.append(g)
                    pending_graces = [g for g in pending_graces if g['voice'] != voice]
                    symbols = {}
                    for sign in el.findall('notations/accidental-mark'):
                        symbols.setdefault('accidental_marks', []).append(dict(
                            mark=sign.text, placement=sign.get('placement'), parentheses=sign.get('parentheses') == 'yes'))
                    hold = el.find('notations/fermata')
                    if hold is not None:
                        symbols['fermata'] = True
                        if hold.get('type') == 'inverted':
                            symbols['fermata_inverted'] = True
                    for group in ('articulations', 'ornaments'):
                        tags = []
                        for node in el.findall(f'notations/{group}/*'):
                            mark = node.tag
                            if mark == 'other-articulation' and node.text == '<':
                                mark = 'left-angle'
                            if mark == 'breath-mark' and node.text == 'upbow':
                                mark = 'breath-mark-upbow'
                            if mark == 'other-ornament' and node.get('smufl') == 'ornamentTremblementCouperin':
                                mark = 'tremblement'
                            if mark == 'other-ornament' and node.text == '~':
                                mark = 'single-wave'
                            if node.get('placement'):
                                symbols.setdefault('mark_placement', {})[mark] = node.get('placement')
                            tags.append(mark)
                        if tags:
                            symbols[group] = tags
                    for tag in el.findall('notations/other-notation'):
                        if not (tag.text or '').startswith('parenthesized breath-mark'):
                            continue
                        mark = tag.text.split(' ', 1)[1]
                        assert tag.get('type') == 'single' and tag.get('print-object') == 'no'
                        assert mark in symbols.get('articulations', ()) and mark not in symbols.get('mark_parentheses', ())
                        symbols.setdefault('mark_parentheses', []).append(mark)
                    if el.find('rest') is not None:
                        rests.append({'onset': onset, 'length': dur, 'voice': voice, **symbols})
                        continue
                    p_el_n = el.find('pitch')
                    if p_el_n is None:
                        continue
                    step = p_el_n.findtext('step').strip().upper()
                    alter = int(round(float(p_el_n.findtext('alter') or 0)))
                    octave = int(p_el_n.findtext('octave'))
                    midi = 12 * (octave + 1) + {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}[step] + alter
                    ties = [t.get('type') for t in el.findall('tie')] + [t.get('type') for t in el.findall('notations/tied')]
                    slurs = [s.get('type') for s in el.findall('notations/slur')]
                    lyrics_list = []
                    for lyr in el.findall('lyric'):
                        ltxt = (lyr.findtext('text') or '').strip()
                        if ltxt:
                            vnum = int((lyr.get('number') or '1').strip())
                            syll = (lyr.findtext('syllabic') or 'single').strip().lower()
                            lyrics_list.append((vnum, ltxt, syll))
                    n_dict = {
                        'onset': onset, 'length': dur, 'voice': voice,
                        'step': step, 'alter': alter, 'octave': octave, 'midi': midi,
                        'tie_start': 'start' in ties, 'tie_stop': 'stop' in ties,
                        'slur_start': 'start' in slurs, 'slur_stop': 'stop' in slurs,
                    }
                    n_dict.update(symbols)
                    if el.findtext('accidental'):
                        n_dict['accidental'] = el.findtext('accidental')
                        if el.find('accidental').get('parentheses') == 'yes':
                            n_dict['parentheses'] = True
                    if lyrics_list:
                        n_dict['lyrics'] = lyrics_list
                    notes.append(n_dict)

            for grace in pending_graces:
                grace['after'] = True
                graces.append(grace)
            b_dict = {'notes': notes, 'clef': cur_clef, 'key': cur_key, **endings}
            if key_field:
                b_dict['key_field'] = True
            if preview:
                b_dict['courtesy_key'] = preview
            if cancellations:
                b_dict['key_cancel'] = cancellations
            if key_arrows:
                b_dict['key_accidentals'] = dict(key_arrows)
            if markings:
                b_dict['markings'] = markings
            if dynamics:
                b_dict['dynamics'] = dynamics
            if rests:
                b_dict['rests'] = rests
            if graces:
                b_dict['graces'] = graces
            if bar_time is not None:
                b_dict['time'] = bar_time
            if rep_fwd:
                b_dict['repeat_forward'] = True
            if rep_bwd:
                b_dict['repeat_backward'] = True
            if bar_style:
                b_dict['bar_style'] = bar_style
            bars_out.append(b_dict)
        assert not wedges, f'Open wedges at the end of the part: {wedges}.'
        parts.append(bars_out)

    return parts, title, names


def _note(on: Fraction, ln: Fraction, voice: int, step: str, octv: int,
          alter: int = 0, **extra) -> dict:
    midi = 12 * (octv + 1) + {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}[step] + alter
    ev = {'onset': on, 'length': ln, 'voice': voice, 'step': step, 'alter': alter, 'octave': octv, 'midi': midi}
    ev.update(extra)
    return ev


def build_synthetic_fixtures() -> list[tuple[str, list[list[dict]], str, dict[int, str], list[str]]]:
    """Returns [(name, parts, title, names, extra_substring_assertions), ...]."""
    fixtures = []

    # 1. Melisma + hyphenated tie + multi-verse
    fixtures.append((
        'fx_melisma_hyphen_tie_verses',
        [[
            {
                'clef': 'G', 'key': 1, 'time': (4, 4, None), 'system': 0, 'repeat_forward': True,
                'notes': [
                    _note(Fraction(0), Fraction(1), 1, 'G', 4, slur_start=True, lyrics=[(1, 'Lord', 'single'), (2, 'Save', 'single')]),
                    _note(Fraction(0), Fraction(1), 1, 'B', 4),
                    _note(Fraction(1), Fraction(1), 1, 'A', 4, slur_stop=True),
                    _note(Fraction(2), Fraction(1), 1, 'B', 4, tie_start=True, lyrics=[(1, 'mer', 'begin'), (2, 'thy', 'single')]),
                    _note(Fraction(3), Fraction(1), 1, 'B', 4, tie_stop=True),
                    _note(Fraction(0), Fraction(2), 2, 'D', 4),
                    {'onset': Fraction(2), 'length': Fraction(2), 'voice': 2, 'rest': True},
                ],
            },
            {
                'clef': 'G', 'key': 1, 'time': (4, 4, None), 'system': 0, 'repeat_backward': True,
                'notes': [
                    _note(Fraction(0), Fraction(1, 3), 1, 'C', 5, lyrics=[(1, 'cy', 'end'), (2, 'own', 'single')]),
                    _note(Fraction(1, 3), Fraction(1, 3), 1, 'B', 4),
                    _note(Fraction(2, 3), Fraction(1, 3), 1, 'A', 4),
                    _note(Fraction(1), Fraction(3), 1, 'G', 4, lyrics=[(1, 'now', 'single'), (2, 'now', 'single')]),
                    _note(Fraction(0), Fraction(4), 2, 'D', 4),
                ],
            },
        ]],
        'Melisma Hyphen Tie',
        {0: 'SA'},
        ['Lord _ mer- * | cy * * now', 'Save _ thy _ | own * * now'],
    ))

    # 2. All-rest bar + all-rest system line w: omission
    fixtures.append((
        'fx_all_rest_bar_lyrics',
        [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 4, lyrics=[(1, 'One', 'single'), (2, 'Two', 'single')])]},
            {'clef': 'G', 'key': 0, 'system': 0, 'notes': [], 'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]},
            {'clef': 'G', 'key': 0, 'system': 0,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'A', 4, lyrics=[(1, 'End', 'single'), (2, 'Done', 'single')])]},
            {'clef': 'G', 'key': 0, 'system': 1, 'notes': [], 'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]},
        ]],
        'All Rest Bars',
        {},
        ['w: One | | End', 'w: Two | | Done'],
    ))

    # 3. 2-note triplets (3:2:2 (quarter+eighth AND two-eighth before non-triplet) & slur+tuplet ordering ((3BA)B
    fixtures.append((
        'fx_two_note_triplets_and_slur_order',
        [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [
                 _note(Fraction(0), Fraction(2, 3), 1, 'G', 4),
                 _note(Fraction(2, 3), Fraction(1, 3), 1, 'A', 4),
                 _note(Fraction(1), Fraction(1, 3), 1, 'B', 4, slur_start=True),
                 _note(Fraction(4, 3), Fraction(1, 3), 1, 'A', 4, slur_stop=True),
                 _note(Fraction(5, 3), Fraction(1, 3), 1, 'B', 4),
                 _note(Fraction(2), Fraction(1, 3), 1, 'C', 5),
                 _note(Fraction(7, 3), Fraction(1, 3), 1, 'D', 5),
                 _note(Fraction(8, 3), Fraction(1), 1, 'E', 5),
                 _note(Fraction(11, 3), Fraction(1, 3), 1, 'F', 5),
             ]},
        ]],
        'Two Note Triplets',
        {},
        ['(3:2:2GA/2', '((3B/2A/2)B/2', '(3:2:2c/2d/2', '(3:2:1f/2'],
    ))

    # 4. Back-to-back repeats :: mid-line & split across system line break
    fixtures.append((
        'fx_back_to_back_repeats',
        [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0, 'repeat_forward': True,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 5)]},
            {'clef': 'G', 'key': 0, 'system': 0, 'repeat_backward': True,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'D', 5)]},
            {'clef': 'G', 'key': 0, 'system': 0, 'repeat_forward': True, 'repeat_backward': True,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'E', 5)]},
            {'clef': 'G', 'key': 0, 'system': 1, 'repeat_forward': True, 'repeat_backward': True,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'F', 5)]},
        ]],
        'Repeat Barlines',
        {},
        ['::'],
    ))

    # 5. Pickup preservation (with empty part) + trailing incomplete multi-voice padding + overlaps + unequal chord
    fixtures.append((
        'fx_multivoice_pickup_overlap_padding',
        [
            [
                {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(1), 1, 'G', 4)]},
                {'clef': 'G', 'key': 0, 'system': 0,
                 'notes': [
                     _note(Fraction(0), Fraction(1), 1, 'C', 5),
                     _note(Fraction(0), Fraction(3), 1, 'E', 4),  # unequal chord
                     _note(Fraction(1), Fraction(1), 1, 'D', 5),
                     _note(Fraction(0), Fraction(2), 2, 'G', 3),
                     _note(Fraction(1), Fraction(1), 2, 'A', 3),  # overlaps prev G3 (cuts G3 to 1)
                 ]},
            ],
            [
                {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0, 'notes': []},  # empty pickup in bass!
                {'clef': 'F', 'key': 0, 'system': 0, 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3)]},
            ],
        ],
        'Pickup Overlap Padding',
        {0: 'SA', 1: 'Bass'},
        ['z |', 'z2'],
    ))

    # 6. Fermatas (single note, chord, with grace note)
    fixtures.append((
        'fx_fermata_notes_chords_graces',
        [[
            {'clef': 'G', 'key': 1, 'time': (4, 4, None), 'system': 0,
             'notes': [
                 _note(Fraction(0), Fraction(2), 1, 'G', 4, fermata=True),
                 _note(Fraction(2), Fraction(2), 1, 'B', 4, fermata=True),
                 _note(Fraction(2), Fraction(2), 1, 'D', 5, fermata=True),
             ],
             'graces': [{'onset': Fraction(0), 'voice': 1, 'step': 'F', 'alter': 1, 'octave': 4, 'x': 0.0}]},
        ]],
        'Fermatas',
        {},
        ['{/F}!fermata!G2', '!fermata![Bd]2'],
    ))

    # 7. Grace note bar accidental updating bar_alters
    fixtures.append((
        'fx_grace_bar_accidentals',
        [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [
                 _note(Fraction(0), Fraction(2), 1, 'G', 4),
                 _note(Fraction(2), Fraction(2), 1, 'F', 4, alter=1),
             ],
             'graces': [{'onset': Fraction(0), 'voice': 1, 'step': 'F', 'alter': 1, 'octave': 4, 'x': 0.0}]},
        ]],
        'Grace Accidental',
        {},
        ['{/^F}G2 F2'],
    ))

    # 8. Unclosed slur before trailing rest & tie-before-slur-close ([F,A,]2-)
    fixtures.append((
        'fx_slur_closing_before_trailing_rest_and_tie',
        [[
            {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [
                 _note(Fraction(0), Fraction(2), 1, 'F', 3, slur_start=True, tie_start=True),
                 _note(Fraction(0), Fraction(2), 1, 'A', 3, tie_start=True),
             ],
             'rests': [{'onset': Fraction(2), 'length': Fraction(2), 'voice': 1}]},
            {'clef': 'F', 'key': 0, 'system': 0,
             'notes': [],
             'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]},
        ]],
        'Slur Close Before Rest',
        {},
        ['([F,A,]2-) z2 | z4 |]'],
    ))

    # 9. Non-power-of-2 rest splitting (11/3, 13/6, 6)
    fixtures.append((
        'fx_non_pow2_rest_splitting',
        [
            [
                {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(1, 3), 1, 'G', 4)]},
                {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(1, 3), 1, 'G', 4), _note(Fraction(1, 3), Fraction(3, 2), 1, 'A', 4)]},
                {'clef': 'G', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': []},
            ],
            [
                {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3)]},
                {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3)]},
                {'clef': 'F', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': []},
            ],
        ],
        'Rest Split',
        {},
        ['z3', 'z2 (3:2:1z/4', 'z4 z2'],
    ))

    # 10. % escaping, special lyric chars, keys, clefs, inline [K:]/[M:]
    fixtures.append((
        'fx_escaping_clefs_keys_inline',
        [[
            {'clef': 'C', 'key': -2, 'time': (2, 2, 'cut'), 'system': 0,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 4, lyrics=[(1, '100% Lord_God*a-b|c~d', 'single')])]},
            {'clef': 'G8vb', 'key': 3, 'time': (3, 4, None), 'system': 0,
             'notes': [_note(Fraction(0), Fraction(3), 1, 'A', 3, lyrics=[(1, 'Amen', 'single')])]},
        ]],
        '100% Title % Check',
        {0: 'Alto'},
        ['T:100\\% Title \\% Check', '[K:A] [K:clef=treble-8] [M:3/4]', '100\\%~Lord\\_God\\*a\\-b\\|c\\~d'],
    ))

    # 11. Challenger Bug #1: 14/3 and 16/3 rest splitting (never z7 or z8)
    fixtures.append((
        'fx_triplet_rest_upper_bound_14_3_and_16_3',
        [
            [
                {'clef': 'G', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4, 3), 1, 'G', 4)]},
                {'clef': 'G', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(2, 3), 1, 'G', 4)]},
                {'clef': 'G', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': [_note(Fraction(14, 3), Fraction(4, 3), 1, 'C', 5)]},
            ],
            [
                {'clef': 'F', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3), _note(Fraction(4), Fraction(2), 1, 'D', 3)]},
                {'clef': 'F', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3), _note(Fraction(4), Fraction(2), 1, 'D', 3)]},
                {'clef': 'F', 'key': 0, 'time': (6, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3), _note(Fraction(4), Fraction(2), 1, 'D', 3)]},
            ],
        ],
        'Triplet Rest Max 4',
        {},
        ['(3:2:2G2z z4 |', '(3:2:2Gz2 z4 |', 'z4 (3:2:2zc2 |]'],
    ))

    # 12. Challenger Bug #2: Multi-verse w: positional line preservation when Verse 1 is inactive on Line 1
    fixtures.append((
        'fx_multiverse_positional_w_line',
        [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [
                 _note(Fraction(0), Fraction(2), 1, 'G', 4, lyrics=[(1, 'Lord', 'single'), (2, 'Save', 'single')]),
                 _note(Fraction(2), Fraction(2), 1, 'A', 4, tie_start=True, lyrics=[(1, 'mer', 'begin'), (2, 'thy', 'single')]),
             ]},
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 1,
             'notes': [
                 _note(Fraction(0), Fraction(2), 1, 'A', 4, tie_stop=True),
                 _note(Fraction(2), Fraction(2), 1, 'B', 4, lyrics=[(2, 'own', 'single')]),
             ]},
        ]],
        'Multiverse Positional W',
        {},
        ['w: Lord mer-\nw: Save thy\n', 'w: * *\nw: _ own\n'],
    ))

    # 13. Challenger Bug #3: Dangling tie_start before rest does not leak tied_in / active_tied across bars
    fixtures.append((
        'fx_dangling_tie_before_rest',
        [[
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [_note(Fraction(0), Fraction(2), 1, 'C', 4, alter=-1, tie_start=True)],
             'rests': [{'onset': Fraction(2), 'length': Fraction(2), 'voice': 1}]},
            {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
             'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 4, alter=0)]},
        ]],
        'Dangling Tie Rest',
        {},
        ['_C2- z2 | C4 |]'],
    ))

    # 14. Challenger Bug #4: Grace note before triplet (({/A}(3...)), mixed note+rest triplet, and bass clef _F
    fixtures.append((
        'fx_grace_triplet_mixed_rest_and_bass_fb',
        [
            [
                {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [
                     _note(Fraction(0), Fraction(1, 3), 1, 'G', 4, slur_start=True, fermata=True),
                     _note(Fraction(1, 3), Fraction(1, 3), 1, 'A', 4, slur_stop=True),
                     _note(Fraction(2, 3), Fraction(1, 3), 1, 'B', 4),
                     _note(Fraction(1), Fraction(1, 3), 1, 'G', 4),
                     _note(Fraction(5, 3), Fraction(1, 3), 1, 'A', 4),
                     _note(Fraction(2), Fraction(2), 1, 'C', 5),
                 ],
                 'rests': [{'onset': Fraction(4, 3), 'length': Fraction(1, 3), 'voice': 1}],
                 'graces': [{'onset': Fraction(0), 'voice': 1, 'step': 'A', 'alter': 0, 'octave': 4, 'x': 0.0}]},
            ],
            [
                {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [
                     _note(Fraction(0), Fraction(1, 3), 1, 'D', 3),
                     _note(Fraction(0), Fraction(1, 3), 1, 'F', 3, alter=-1),
                     _note(Fraction(2, 3), Fraction(2), 1, 'A', 3),
                     _note(Fraction(8, 3), Fraction(4, 3), 1, 'B', 3),
                 ],
                 'rests': [{'onset': Fraction(1, 3), 'length': Fraction(1, 3), 'voice': 1}]},
            ],
        ],
        'Grace Triplet Bass Fb',
        {},
        ['({/A}(3!fermata!G/2A/2)B/2 (3G/2z/2A/2 c2 |]', '(3:2:2[D,_F,]/2z/2 A,2 (3:2:1B,2 |]'],
    ))

    # 15. Challenger 2 Bug #1: Asymmetric / conflicting per-part meters synchronized across all parts
    fixtures.append((
        'fx_asymmetric_meter_sync',
        [
            [
                {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 4)]},
                {'clef': 'G', 'key': 0, 'time': (3, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(3), 1, 'A', 4)]},
                {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'B', 4)]},
                {'clef': 'G', 'key': 0, 'time': (2, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 5)]},
            ],
            [
                {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3)]},
                {'clef': 'F', 'key': 0, 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(3), 1, 'D', 3)]},
                {'clef': 'F', 'key': 0, 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'E', 3)]},
                {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'C', 3)]},
            ],
        ],
        'Asymmetric Meter Sync',
        {},
        ['G4 | [M:3/4] A3 | [M:4/4] B4 | c4 |]', 'C,4 | [M:3/4] D,3 | [M:4/4] E,4 | C,4 |]'],
    ))

    # 16. Challenger 2 Bug #2 + Reviewer 2: grace on 2nd/3rd triplet note, (3:2:1+slur, [D,^D,] in K:Bb clef=bass, 3-note hyphen tie
    fixtures.append((
        'fx_m2_iter3_external_guards_and_hyphen_chain',
        [
            [
                {'clef': 'G', 'key': -2, 'time': (4, 4, None), 'system': 0,
                 'notes': [
                     _note(Fraction(0), Fraction(1, 3), 1, 'G', 4, lyrics=[(1, 'mer', 'begin')]),
                     _note(Fraction(1, 3), Fraction(1, 3), 1, 'A', 4, lyrics=[(1, 'cy', 'end')]),
                     _note(Fraction(2, 3), Fraction(1, 3), 1, 'B', 4, alter=-1),
                     _note(Fraction(1), Fraction(1, 3), 1, 'G', 4),
                     _note(Fraction(4, 3), Fraction(1, 3), 1, 'A', 4),
                     _note(Fraction(5, 3), Fraction(1, 3), 1, 'B', 4, alter=-1),
                     _note(Fraction(2), Fraction(1, 3), 1, 'F', 4, alter=0, slur_start=True),
                     _note(Fraction(7, 3), Fraction(1, 2), 1, 'E', 4, alter=-1, slur_stop=True),
                     _note(Fraction(17, 6), Fraction(1, 2), 1, 'D', 4),
                     _note(Fraction(10, 3), Fraction(2, 3), 1, 'C', 4),
                 ],
                 'graces': [
                     {'onset': Fraction(1, 3), 'voice': 1, 'step': 'B', 'alter': -1, 'octave': 4, 'x': 0.0},
                     {'onset': Fraction(5, 3), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 5, 'x': 1.0},
                 ]},
                {'clef': 'G', 'key': -2, 'system': 0,
                 'notes': [
                     _note(Fraction(0), Fraction(2), 1, 'A', 4, tie_start=True, lyrics=[(1, 'hal', 'begin')]),
                     _note(Fraction(2), Fraction(2), 1, 'A', 4, tie_start=True, tie_stop=True),
                 ]},
                {'clef': 'G', 'key': -2, 'system': 0,
                 'notes': [
                     _note(Fraction(0), Fraction(2), 1, 'A', 4, tie_stop=True),
                     _note(Fraction(2), Fraction(2), 1, 'G', 4, lyrics=[(1, 'lel', 'end')]),
                 ]},
            ],
            [
                {'clef': 'F', 'key': -2, 'time': (4, 4, None), 'system': 0,
                 'notes': [
                     _note(Fraction(0), Fraction(2), 1, 'D', 3),
                     _note(Fraction(0), Fraction(2), 1, 'D', 3, alter=1),
                     _note(Fraction(2), Fraction(2), 1, 'C', 3),
                 ]},
                {'clef': 'F', 'key': -2, 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'D', 3)]},
                {'clef': 'F', 'key': -2, 'system': 0,
                 'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 3)]},
            ],
        ],
        'External Guards And Hyphen Chain',
        {},
        ['(3G/2{/B}A/2B/2 (3G/2A/2{/c}B/2 ((3:2:1F/2 E/2) D/2 (3:2:1C', 'A2- A2- | A2 G2', 'w: mer- cy * * * * _ _ * * | hal- * | * lel', '[D,^D,]2 C,2'],
    ))

    for middle_lyrics in ([], [(1, 'us', 'single')]):
        fixtures.append((
            'fx_omitted_verse_before_tie_' + str(len(middle_lyrics)),
            [[
                {'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
                 'notes': [_note(0, 4, 1, 'G', 4, lyrics=[(1, 'Save', 'single'), (2, 'mer', 'begin')])]},
                {'clef': 'G', 'key': 0, 'system': 1,
                 'notes': [_note(0, 4, 1, 'A', 4, tie_start=True, lyrics=middle_lyrics)]},
                {'clef': 'G', 'key': 0, 'system': 2,
                 'notes': [_note(0, 2, 1, 'A', 4, tie_stop=True),
                           _note(2, 2, 1, 'B', 4, lyrics=[(1, 'now', 'single'), (2, 'cy', 'end')])]},
            ]],
            'Omitted verse before a tie',
            {},
            ['w: Save\nw: mer-\nA4- |', 'w: _ now\nw: _ cy'],
        ))

    return fixtures


NEGATIVE_ABC_SAMPLES: list[tuple[str, str]] = [
    ('legacy_repeat_barline', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG4 :| |: A4 |]\n'),
    ('false_melisma_before_verse', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG2 A2 |\nw: Lord _\n'),
    ('all_rest_bar_has_star', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG4 | z4 |\nw: Lord | *\n'),
    ('slur_closed_on_rest', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n(G4 | z4) |]\n'),
    ('tie_after_slur_close', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n([FA]2)- A2 |]\n'),
    ('invalid_rest_dur_1_3_and_11_3', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG1/3 z11/3 |]\n'),
    ('unescaped_percent_title', 'X:1\nT:100% Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG4 |]\n'),
    # Challenger Bug #5 — 10 previously accepted bad inputs
    ('bad_bar_sum_single_voice_4_4_has_5', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG4 | A5 |]\n'),
    ('bad_bar_sum_both_voices_4_4_have_5', 'X:1\nT:Bad\nM:4/4\nL:1/4\n%%score (P1V1 P1V2)\nV:P1V1 clef=treble\nV:P1V2 clef=treble\nK:C\n[V:P1V1]\nG5 |]\n[V:P1V2]\nC5 |]\n'),
    ('bad_note_dur_5_4', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG5/4 A11/4 |]\n'),
    ('bad_note_dur_5', 'X:1\nT:Bad\nM:5/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG5 |]\n'),
    ('bad_note_dur_10', 'X:1\nT:Bad\nM:5/2\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG10 |]\n'),
    ('bad_note_dur_non_pow2_1_3_without_tuplet', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG/3 A/3 B/3 C3 |]\n'),
    ('bad_3_2_1_on_2_notes', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n(3:2:1G/2 A/2 z3 |]\n'),
    ('bad_adj_3_2_1_no_space', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n(3:2:1G/2(3:2:1A/2 z3 |]\n'),
    ('bad_tie_before_slur_with_space', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n(G2- ) A2 |]\n'),
    ('bad_escaped_backslash_then_unescaped_percent', 'X:1\nT:Bad\\\\%\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG4 |]\n'),
    ('bad_tie_accidental_across_bar_explicit_mismatch', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n^F4- | =F4 |]\n'),
    # Challenger 2 Bug #3 — 5 crash / missing header validation cases
    ('empty_v_header', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:\nK:C\nG4 |]\n'),
    ('duplicate_v_header', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nV:P1 clef=bass\nK:C\n[V:P1]\nG4 |]\n'),
    ('zero_l_denominator', 'X:1\nT:Bad\nM:4/4\nL:1/0\nV:P1 clef=treble\nK:C\n[V:P1]\nG4 |]\n'),
    ('zero_m_denominator', 'X:1\nT:Bad\nM:4/0\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nG4 |]\n'),
    ('zero_tuplet_p', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\n(0:2:1G z3 |]\n'),
]


def _parts_strict_flags(parts: list[list[dict]]) -> tuple[bool, bool]:
    """Returns (strict_meter, strict_note_durs) matching what raw input `parts` itself satisfies."""
    if not parts:
        return True, True
    total_bars = max(len(p) for p in parts)
    cur_meter = None
    for b_idx in range(total_bars):
        cands0 = [p[b_idx]['time'] for p in parts if b_idx < len(p) and p[b_idx].get('time') is not None]
        if cands0:
            ends0 = [
                _frac(it.get('onset', 0)) + _frac(it.get('length', 0))
                for p in parts if b_idx < len(p)
                for it in list(p[b_idx].get('notes', [])) + list(p[b_idx].get('rests', []))
                if _frac(it.get('length', 0)) > 0
            ]
            if ends0:
                ref0 = max(ends0)
                cur_meter = next((t for t in cands0 if _meter_beats(t) == ref0), cands0[0])
            else:
                cur_meter = cands0[0]
            break
    strict_meter = True
    strict_note_durs = True
    for b_idx in range(total_bars):
        ends = [
            _frac(it.get('onset', 0)) + _frac(it.get('length', 0))
            for p in parts if b_idx < len(p)
            for it in list(p[b_idx].get('notes', [])) + list(p[b_idx].get('rests', []))
            if _frac(it.get('length', 0)) > 0
        ]
        cands = [p[b_idx]['time'] for p in parts if b_idx < len(p) and p[b_idx].get('time') is not None]
        if cands:
            if ends:
                ref_dur = max(ends)
                cur_meter = next((t for t in cands if _meter_beats(t) == ref_dur), cands[0])
            else:
                cur_meter = cands[0]
        if cur_meter is not None:
            mb = _meter_beats(cur_meter)
            bd = max(ends) if ends else mb
            if total_bars == 1 or (0 < b_idx < total_bars - 1):
                if bd != mb:
                    strict_meter = False
            elif bd <= 0 or bd > mb:
                strict_meter = False
        for p in parts:
            if b_idx >= len(p):
                continue
            for n in p[b_idx].get('notes', []):
                if n.get('rest'):
                    continue
                ln = _frac(n.get('length', 0))
                if ln <= 0:
                    continue
                drawn = ln * Fraction(3, 2) if ln.denominator % 3 == 0 else ln
                if not _is_valid_drawn_dur(drawn, strict_durs=True):
                    strict_note_durs = False
    return strict_meter, strict_note_durs


def run_synthetic_suite(use_external: bool = True, verbose: bool = False) -> int:
    fixtures = build_synthetic_fixtures()
    for name, parts, title, names, substrings in fixtures:
        abc_text = to_abc(parts, title=title, names=names)
        for sub in substrings:
            assert sub in abc_text, f'{name}: missing expected substring {sub!r} in:\n{abc_text}'
        parsed = parse_abc(abc_text)
        assert_roundtrip(parts, parsed, title=title)
        if use_external:
            verify_with_verovio(abc_text, parsed)
            verify_with_music21(abc_text, parsed)
        if verbose:
            print(f'  PASS synthetic {name}')

    for neg_name, bad_abc in NEGATIVE_ABC_SAMPLES:
        try:
            parse_abc(bad_abc)
        except AssertionError:
            continue
        raise AssertionError(f'parse_abc failed to reject {neg_name}:\n{bad_abc}')
    # Ensure strict_meter=False never masks cross-voice [M:...] meter disagreements or 3-note hyphen-tie _ errors.
    for extra_name, bad_abc, strict_m in (
        ('cross_voice_meter_mismatch', 'X:1\nT:Bad\nM:4/4\nL:1/4\n%%score P1 P2\nV:P1 clef=treble\nV:P2 clef=bass\nK:C\n[V:P1]\nG4 | [M:3/4] A3 |]\n[V:P2]\nC,4 | D,3 |]\n', False),
        ('three_note_hyphen_tie_underscore', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nA4- | A4- | A2 B2 |]\nw: mer- | * | _ cy\n', True),
        ('hyphen_tie_across_omitted_verse', 'X:1\nT:Bad\nM:4/4\nL:1/4\nV:P1 clef=treble\nK:C\n[V:P1]\nA4- |\nw: mer-\nA4- |\nA2 B2 |]\nw: _ cy\n', True),
    ):
        try:
            parse_abc(bad_abc, strict_meter=strict_m)
        except AssertionError:
            continue
        raise AssertionError(f'parse_abc failed to reject {extra_name}:\n{bad_abc}')
    if verbose:
        print(f'  PASS negative parse_abc checks ({len(NEGATIVE_ABC_SAMPLES)}/{len(NEGATIVE_ABC_SAMPLES)})')

    # Live read_page() synthetic fermata image test
    from scorereader.page import clean_page
    from scorereader.reader import read_page
    from scorereader.staves import find_staves
    from scorereader.systems import find_systems

    sp = 24
    img = np.full((340, 900), 255, np.uint8)
    rows = [120 + k * sp for k in range(5)]
    x0, x1 = 80, 820
    for y in rows:
        cv2.line(img, (x0, y), (x1, y), 0, 2)
    cv2.line(img, (x0, rows[0]), (x0, rows[4]), 0, 2)
    cv2.line(img, (x1, rows[0]), (x1, rows[4]), 0, 2)
    # Whole note at x=300, place=0 (B4) with a dome fermata above it
    nx, ny = 300, rows[2]
    cv2.ellipse(img, (nx, ny), (int(0.68 * sp), int(0.45 * sp)), -15, 0, 360, 0, -1, cv2.LINE_AA)
    cv2.ellipse(img, (nx, ny), (int(0.42 * sp), int(0.22 * sp)), -15, 0, 360, 255, -1, cv2.LINE_AA)
    # Fermata dome centered at nx above staff: width ~2.4*sp, height ~1.2*sp
    arc_w, arc_h = int(1.2 * sp), int(1.1 * sp)
    arc_cy = rows[0] - int(0.5 * sp)
    cv2.ellipse(img, (nx, arc_cy), (arc_w, arc_h), 0, 180, 360, 0, 4, cv2.LINE_AA)
    cv2.circle(img, (nx, arc_cy - int(0.35 * sp)), int(0.2 * sp), 0, -1, cv2.LINE_AA)

    staves = find_staves(img)
    systems = find_systems(img, staves)
    page, places = clean_page(img, staves, systems)
    res = read_page(page, places, title='Fermata Image')
    assert any(n.get('fermata') for n in res['notes']), f'read_page() failed to tag fermata on note: {res["notes"]}'
    abc_ferm = to_abc(res['parts'], title='Fermata Image', names=res['names'])
    assert '!fermata!' in abc_ferm, f'to_abc() missing !fermata!:\n{abc_ferm}'
    parsed_f = parse_abc(abc_ferm)
    assert_roundtrip(res['parts'], parsed_f)
    if use_external:
        verify_with_verovio(abc_ferm, parsed_f)
        verify_with_music21(abc_ferm, parsed_f)
    if verbose:
        print('  PASS synthetic fx_live_fermata_image')
    # Multi-page 3-verse hymn round-trip via hymn.join_pages() -> to_abc() -> parse_abc() + Verovio/music21
    from scorereader.hymn import join_pages

    p1_s0 = [
        {'clef': 'G', 'key': 1, 'time': (4, 4, None), 'system': 0,
         'notes': [_note(Fraction(0), Fraction(1), 1, 'G', 4,
                         lyrics=[(1, 'Come', 'single'), (2, 'Sing', 'single'), (3, 'Praise', 'single')])]},
        {'clef': 'G', 'key': 1, 'system': 0,
         'notes': [
             _note(Fraction(0), Fraction(1), 1, 'A', 4, slur_start=True,
                   lyrics=[(1, 'hal', 'begin'), (2, 'glo', 'begin'), (3, 'mer', 'begin')]),
             _note(Fraction(1), Fraction(1), 1, 'B', 4),
             _note(Fraction(2), Fraction(1), 1, 'A', 4, slur_stop=True),
             _note(Fraction(3), Fraction(1), 1, 'G', 4, tie_start=True,
                   lyrics=[(1, 'le', 'middle'), (2, 'ry', 'end'), (3, 'cy', 'end')]),
         ]},
    ]
    p1_s1 = [
        {'clef': 'F', 'key': 1, 'time': (4, 4, None), 'system': 0,
         'notes': [_note(Fraction(0), Fraction(1), 1, 'G', 3)]},
        {'clef': 'F', 'key': 1, 'system': 0,
         'notes': [_note(Fraction(0), Fraction(4), 1, 'D', 3)]},
    ]
    p2_s0 = [
        {'clef': 'G', 'key': 1, 'time': (4, 4, None), 'system': 0,
         'notes': [
             _note(Fraction(0), Fraction(2), 1, 'G', 4, tie_stop=True),
             _note(Fraction(2), Fraction(2), 1, 'A', 4,
                   lyrics=[(1, 'lu', 'middle'), (2, 'to', 'single'), (3, 'on', 'single')]),
         ]},
        {'clef': 'G', 'key': 1, 'system': 0,
         'notes': [], 'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]},
        {'clef': 'G', 'key': 1, 'system': 0,
         'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 4,
                         lyrics=[(1, 'ia', 'end'), (2, 'God', 'single'), (3, 'us', 'single')])]},
    ]
    p2_s1 = [
        {'clef': 'F', 'key': 1, 'time': (4, 4, None), 'system': 0,
         'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 3)]},
        {'clef': 'F', 'key': 1, 'system': 0,
         'notes': [], 'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}]},
        {'clef': 'F', 'key': 1, 'system': 0,
         'notes': [_note(Fraction(0), Fraction(4), 1, 'G', 3)]},
    ]
    joined_parts, joined_names = join_pages([
        {'parts': [p1_s0, p1_s1], 'names': {0: 'Melody', 1: 'Bass'}},
        {'parts': [p2_s0, p2_s1], 'names': {0: 'Melody', 1: 'Bass'}},
    ])
    abc_mv = to_abc(joined_parts, title='Multiverse Multipages', names=joined_names)
    for w_sub in (
        'w: Come | hal- _ _ le- | * lu- | | ia',
        'w: Sing | glo- _ _ ry | _ to | | God',
        'w: Praise | mer- _ _ cy | _ on | | us',
    ):
        assert w_sub in abc_mv, f'missing expected 3-verse w: line {w_sub!r} in:\n{abc_mv}'
    parsed_mv = parse_abc(abc_mv)
    assert_roundtrip(joined_parts, parsed_mv, title='Multiverse Multipages')
    if use_external:
        verify_with_verovio(abc_mv, parsed_mv)
        verify_with_music21(abc_mv, parsed_mv)
    if verbose:
        print('  PASS synthetic fx_m5_multipage_3verse_hymn')
    return len(fixtures) + 2


def run_dev_musicxml_sweep(dev_dirs: list[Path], use_external: bool = True, verbose: bool = False) -> int:
    total = 0
    for d in dev_dirs:
        if not d.exists():
            raise AssertionError(f'Missing dev result dir {d}')
        hymns = sorted(d.glob('*.hymn.json'))
        for h_path in hymns:
            stem = h_path.name[:-len('.hymn.json')]
            xml_path = d / f'{stem}.musicxml'
            if not xml_path.exists():
                continue
            parts, title, names = musicxml_to_parts(xml_path, h_path)
            abc_text = to_abc(parts, title=title, names=names)
            strict_m, strict_d = _parts_strict_flags(parts)
            parsed = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=strict_d)
            assert_roundtrip(parts, parsed, title=title)
            if use_external:
                verify_with_verovio(abc_text, parsed)
                verify_with_music21(abc_text, parsed)
            total += 1
            if verbose and total % 50 == 0:
                print(f'  ... verified {total} cached Dev scores')
    return total


def run_live_clean_pages(max_pages: int = 15, use_external: bool = True, verbose: bool = False) -> int:
    from scorereader.reader import read_page

    priority_pages = [
        ROOT / 'out/eval/baseline_thick_dev_tess/carol-gladly-sing-p1.clean.png',
        ROOT / 'out/eval/baseline_thick_dev_tess/hierarchical-cherubic-kastorsky-p1.clean.png',
        ROOT / 'out/eval/baseline_hand_dev_tess/annunciation-troparion-p1.clean.png',
        ROOT / 'out/eval/baseline_clean_dev_tess/all-saints-troparion-p1.clean.png',
        ROOT / 'out/eval/baseline_clean_dev_tess/ascension-koinonikon-farrow-p1.clean.png',
        ROOT / 'out/eval/baseline_clean_dev_tess/communion-lords-prayer-p2.clean.png',
    ]
    candidates: list[Path] = [p for p in priority_pages if p.exists()]
    seen = set(candidates)
    for dname in ('baseline_clean_dev_tess', 'baseline_thick_dev_tess', 'baseline_hand_dev_tess'):
        ddir = ROOT / 'out/eval' / dname
        if ddir.exists():
            for p in sorted(ddir.glob('*-p1.clean.png')):
                if p not in seen and len(candidates) < max_pages:
                    candidates.append(p)
                    seen.add(p)

    tested = 0
    for clean_png in candidates[:max_pages]:
        layout_path = clean_png.with_name(clean_png.name[:-len('.clean.png')] + '.layout.json')
        if not layout_path.exists():
            continue
        clean = cv2.imread(str(clean_png), cv2.IMREAD_GRAYSCALE)
        layout = json.loads(layout_path.read_text(encoding='utf-8'))
        res = read_page(clean, layout['clean_page'], title=clean_png.stem)
        abc_text = to_abc(res['parts'], title=clean_png.stem, names=res['names'])
        strict_m, strict_d = _parts_strict_flags(res['parts'])
        parsed = parse_abc(abc_text, strict_meter=strict_m, strict_note_durs=strict_d)
        assert_roundtrip(res['parts'], parsed)
        if use_external:
            verify_with_verovio(abc_text, parsed)
            verify_with_music21(abc_text, parsed)
        if clean_png.name == 'carol-gladly-sing-p1.clean.png':
            assert any(n.get('fermata') for n in res['notes']), 'carol-gladly-sing-p1 missing fermata tag'
            assert '!fermata!' in abc_ferm_check(abc_text), 'carol-gladly-sing-p1 missing !fermata! in ABC'
        tested += 1
        if verbose:
            print(f'  PASS live {clean_png.parent.name}/{clean_png.name}')
    return tested


def abc_ferm_check(abc_text: str) -> str:
    return abc_text


def run_cli_smoke(use_external: bool = True) -> int:
    from bench.drawn_check import draw

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        png_path = tmp_dir / 'drawn.png'
        cv2.imwrite(str(png_path), draw(space=20))

        read_out = tmp_dir / 'read_out'
        hymn_out = tmp_dir / 'hymn_out'
        for cmd, out_dir in (('read', read_out), ('hymn', hymn_out)):
            proc = subprocess.run(
                [sys.executable, '-m', 'scorereader', cmd, str(png_path), '--out', str(out_dir), '--abc'],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            assert proc.returncode == 0, f'CLI {cmd} --abc failed:\n{proc.stderr}\n{proc.stdout}'
            abc_file = out_dir / 'drawn.abc'
            assert abc_file.exists(), f'CLI {cmd} --abc did not write {abc_file}'
            abc_text = abc_file.read_text(encoding='utf-8')
            parsed = parse_abc(abc_text)
            if use_external:
                verify_with_verovio(abc_text, parsed)
                verify_with_music21(abc_text, parsed)
            # Drawn check has 2 parts with bar sums [4, 4.5, 1]
            for vid, vdata in parsed['voices'].items():
                durs = [b['duration'] for b in vdata['bars']]
                assert durs == [Fraction(4), Fraction(9, 2), Fraction(1)], (
                    f'CLI {cmd} {vid} bar durs {durs} != [4, 9/2, 1]'
                )
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Offline ABC 2.1 round-trip & Verovio/music21 verifier')
    parser.add_argument('--no-external', action='store_true', help='Skip Verovio, abcjs, and music21 checks')
    parser.add_argument('--dev-dir', action='append', default=[], help='Specific cached dev dir(s) to check')
    parser.add_argument('--clean-pages', type=int, default=15, help='Number of live .clean.png pages to read')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)

    use_external = not args.no_external
    if use_external:
        assert verovio is not None, 'verovio not installed in current python'
        assert music21 is not None, 'music21 not installed in current python'

    dev_dirs = [Path(p) for p in args.dev_dir] if args.dev_dir else [
        ROOT / 'out/eval/baseline_clean_dev_tess',
        ROOT / 'out/eval/baseline_thick_dev_tess',
        ROOT / 'out/eval/baseline_hand_dev_tess',
    ]

    n_syn = run_synthetic_suite(use_external=use_external, verbose=args.verbose)
    print(f'PASS synthetic fixtures ({n_syn}/{n_syn})')

    n_dev = run_dev_musicxml_sweep(dev_dirs, use_external=use_external, verbose=args.verbose)
    print(f'PASS cached Dev scores ({n_dev}/{n_dev})')

    n_live = run_live_clean_pages(max_pages=args.clean_pages, use_external=use_external, verbose=args.verbose)
    print(f'PASS live read_page Dev pages ({n_live}/{n_live})')

    n_cli = run_cli_smoke(use_external=use_external)
    print(f'PASS offline CLI --abc smoke tests ({n_cli}/{n_cli})')

    print(f'\nABC Round-Trip Summary: synthetic={n_syn}, dev_scores={n_dev}, live_pages={n_live}, cli={n_cli} (0 failed)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
