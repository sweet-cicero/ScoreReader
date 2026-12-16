#!/usr/bin/env python3
"""Comprehensive in-repo unit and synthetic regression test suite for scoreread.

Needs no external private scans. Covers music grammar bugs, MusicXML validity, rests,
time signatures, tied barline accidentals, C-clefs, multi-page joining, multi-verse lyrics,
and multi-DPI synthetic score reading.

Usage:
  $PY bench/test_suite.py
"""
from __future__ import annotations

import os
import sys
import traceback
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scorereader.hymn import join_pages
from scorereader.music import build_staff, musicxml, pitch_of
from scorereader.page import clean_page, flat_paper
from scorereader.reader import read_page
from scorereader.staves import find_staves
from scorereader.systems import find_systems, lost_staves


def _dummy_staff(space: float = 20.0) -> dict:
    return {'rows': [100.0 + k * space for k in range(5)], 'x0': 100, 'x1': 1500, 'space': space, 'thick': 2.0,
            'system': 0, 'number': 0, 'top': 40, 'bottom': 260}


def _dummy_head(x: float, place: float, hollow: bool = False, direction: str | None = 'up', tails: int = 0,
                dot: bool = False, sign: int | None = None, tie_start: bool = False, tie_stop: bool = False,
                slur_start: bool = False, slur_stop: bool = False) -> dict:
    stems = [{'direction': direction, 'x': x + (10 if direction == 'up' else -10), 'end': 80.0}] if direction else []
    head = {
        'x0': int(x - 10), 'x1': int(x + 10), 'y0': 100, 'y1': 120, 'cx': float(x), 'cy': 110.0,
        'place': float(place), 'hollow': hollow, 'stems': stems,
        'tails': {direction: tails} if direction else {}, 'dot': dot,
        'tie_start': tie_start, 'tie_stop': tie_stop,
        'slur_start': slur_start, 'slur_stop': slur_stop,
    }
    if sign is not None:
        head['sign'] = sign
    return head


def test_tied_accidental_across_barline() -> None:
    """An accidental on a note tied across a bar line stays active on the second tied note."""
    staff = _dummy_staff()
    heads = [
        _dummy_head(300, -3, hollow=True, sign=1, tie_start=True),   # F#4 half note, tied across bar
        _dummy_head(500, -3, hollow=False, sign=None, tie_stop=True),  # F4 quarter note, tied stop -> MUST be F#4
        _dummy_head(600, -3, hollow=False, sign=None),                 # F4 quarter note after tie -> natural F4
    ]
    bars = [400.0]
    built = build_staff(staff, heads, bars, 'G', 0, 20.0)
    assert len(built) == 2, f'expected 2 bars, got {len(built)}'
    bar1_f = built[0][0]
    bar2_tied, bar2_next = built[1][0], built[1][1]
    assert (bar1_f['step'], bar1_f['alter']) == ('F', 1), f'bar 1 note wrong: {bar1_f}'
    assert (bar2_tied['step'], bar2_tied['alter']) == ('F', 1), (
        f'tied note across bar line lost its sharp: alter={bar2_tied["alter"]}')
    assert (bar2_next['step'], bar2_next['alter']) == ('F', 0), (
        f'following untied note in bar 2 should revert to key signature: alter={bar2_next["alter"]}')


def test_tied_accidental_mismatch_broken() -> None:
    """Conflicting accidentals break invalid ties on both halves while preserving courtesy and valid sibling ties."""
    from scorereader.abc_export import to_abc
    from scorereader.ties import read_ties
    from bench.test_abc_roundtrip import assert_roundtrip, parse_abc

    staff = _dummy_staff()

    # 1. Same-bar D4 -> Db4 in bass clef K:D (reproduces hand_dev/carol-joy-in-bethlehem Bug 1)
    h1 = _dummy_head(200, 7, hollow=True, sign=None, tie_start=True)
    h2 = _dummy_head(320, 7, hollow=True, sign=-1, tie_stop=True)
    built_1 = build_staff(staff, [h1, h2], [], 'F', 2, 20.0)
    assert len(built_1) == 1 and len(built_1[0]) == 2
    n0, n1 = built_1[0]
    assert (n0['step'], n0['alter'], n0['tie_start']) == ('D', 0, False), f'expected broken tie_start: {n0}'
    assert (n1['step'], n1['alter'], n1['tie_stop']) == ('D', -1, False), f'expected broken tie_stop: {n1}'
    # Source heads must NOT be mutated
    assert h1['tie_start'] is True and h2['tie_stop'] is True
    parts_1 = [[{'notes': built_1[0], 'clef': 'F', 'key': 2, 'time': (4, 4, None)}]]
    xml_1 = musicxml(parts_1, 'mismatch-same-bar')
    assert '<tie' not in xml_1, f'unexpected <tie in XML:\n{xml_1}'
    parsed_1 = parse_abc(to_abc(parts_1, 'mismatch-same-bar'), strict_meter=True, strict_note_durs=True)
    assert_roundtrip(parts_1, parsed_1, title='mismatch-same-bar')

    # 2. Cross-bar natural (sign=0) canceling K:D sharp (F#4 -> =F4)
    heads_2 = [
        _dummy_head(200, -3, hollow=True, sign=None),
        _dummy_head(320, -3, hollow=True, sign=None, tie_start=True),
        _dummy_head(500, -3, hollow=True, sign=0, tie_stop=True),
        _dummy_head(620, -3, hollow=True, sign=None),
    ]
    built_2 = build_staff(staff, heads_2, [400.0], 'G', 2, 20.0)
    assert (built_2[0][1]['alter'], built_2[1][0]['alter']) == (1, 0)
    assert built_2[0][1]['tie_start'] is False and built_2[1][0]['tie_stop'] is False
    parts_2 = [[
        {'notes': built_2[0], 'clef': 'G', 'key': 2, 'time': (4, 4, None)},
        {'notes': built_2[1], 'clef': 'G', 'key': 2},
    ]]
    parse_abc(to_abc(parts_2, 'mismatch-cross-bar'), strict_meter=True, strict_note_durs=True)

    # 3. Chord with mixed valid (B4->B4) + invalid (D4->Db4) ties on the same stem
    heads_3 = [
        _dummy_head(200, 0, hollow=True, sign=None, tie_start=True),   # B4 tied
        _dummy_head(200, -5, hollow=True, sign=None, tie_start=True),  # D4 -> Db4 broken
        _dummy_head(320, 0, hollow=True, sign=None, tie_stop=True),
        _dummy_head(320, -5, hollow=True, sign=-1, tie_stop=True),
    ]
    built_3 = build_staff(staff, heads_3, [], 'G', 0, 20.0)
    b4_start = next(n for n in built_3[0] if n['x'] == 200.0 and n['step'] == 'B')
    d4_start = next(n for n in built_3[0] if n['x'] == 200.0 and n['step'] == 'D')
    b4_stop = next(n for n in built_3[0] if n['x'] == 320.0 and n['step'] == 'B')
    d4_stop = next(n for n in built_3[0] if n['x'] == 320.0 and n['step'] == 'D')
    assert b4_start['tie_start'] is True and b4_stop['tie_stop'] is True
    assert d4_start['tie_start'] is False and d4_stop['tie_stop'] is False
    parts_3 = [[{'notes': built_3[0], 'clef': 'G', 'key': 0, 'time': (4, 4, None)}]]
    parsed_3 = parse_abc(to_abc(parts_3, 'mixed-chord-tie'), strict_meter=True, strict_note_durs=True)
    assert_roundtrip(parts_3, parsed_3, title='mixed-chord-tie')

    # 4. Preserved valid courtesy flat in K:F (Bb4 sign=None -> Bb4 sign=-1 across barline)
    heads_4 = [
        _dummy_head(200, 0, hollow=True, sign=None),
        _dummy_head(320, 0, hollow=True, sign=None, tie_start=True),
        _dummy_head(500, 0, hollow=True, sign=-1, tie_stop=True),
        _dummy_head(620, 0, hollow=True, sign=None),
    ]
    built_4 = build_staff(staff, heads_4, [400.0], 'G', -1, 20.0)
    assert built_4[0][1]['alter'] == -1 and built_4[1][0]['alter'] == -1
    assert built_4[0][1]['tie_start'] is True and built_4[1][0]['tie_stop'] is True
    parts_4 = [[
        {'notes': built_4[0], 'clef': 'G', 'key': -1, 'time': (4, 4, None)},
        {'notes': built_4[1], 'clef': 'G', 'key': -1},
    ]]
    parsed_4 = parse_abc(to_abc(parts_4, 'courtesy-flat'), strict_meter=True, strict_note_durs=True)
    assert_roundtrip(parts_4, parsed_4, title='courtesy-flat')

    # 5. Chained 3-note tie (D4 -> Db4 -> Db4): link 1 broken, link 2 preserved
    heads_5 = [
        _dummy_head(180, 7, hollow=False, sign=None, tie_start=True),
        _dummy_head(280, 7, hollow=False, sign=-1, tie_start=True, tie_stop=True),
        _dummy_head(380, 7, hollow=True, sign=None, tie_stop=True),
    ]
    built_5 = build_staff(staff, heads_5, [], 'F', 2, 20.0)
    c0, c1, c2 = built_5[0]
    assert c0['tie_start'] is False and c1['tie_stop'] is False
    assert c1['tie_start'] is True and c2['tie_stop'] is True
    assert (c0['alter'], c1['alter'], c2['alter']) == (0, -1, -1)
    parts_5 = [[{'notes': built_5[0], 'clef': 'F', 'key': 2, 'time': (4, 4, None)}]]
    parse_abc(to_abc(parts_5, 'chain-3-tie'), strict_meter=True, strict_note_durs=True)

    # 6. Direct ties.read_ties() explicit differing-sign check on a synthetic bow
    bare = np.zeros((280, 400), dtype=np.uint8)
    for x in range(112, 209):
        t = (x - 160.0) / 48.0
        y = int(round(126.0 - 10.0 * (1.0 - t * t)))
        bare[y - 1:y + 1, x] = 1
    zero = np.zeros_like(bare)
    synth_layers = {
        'space': 20.0, 'bare': bare, 'lines': zero, 'ink': bare, 'black': bare,
        'grey': np.where(bare > 0, 0, 255).astype(np.uint8),
        'staves': [_dummy_staff(20.0)], 'words': [],
    }
    same_a = dict(_dummy_head(100, 0, sign=1), staff=0, cy=140.0)
    same_b = dict(_dummy_head(220, 0, sign=1), staff=0, cy=140.0)
    found_same = read_ties(synth_layers, [same_a, same_b])
    assert len(found_same) == 1 and same_a['tie_start'] and same_b['tie_stop'], 'synthetic bow should link matching signs'

    diff_a = dict(_dummy_head(100, 0, sign=1), staff=0, cy=140.0)
    diff_b = dict(_dummy_head(220, 0, sign=0), staff=0, cy=140.0)
    found_diff = read_ties(synth_layers, [diff_a, diff_b])
    assert found_diff == [] and not diff_a['tie_start'] and not diff_b['tie_stop'], (
        f'differing explicit signs should not tie: {found_diff}')


def test_musicxml_chord_cursor_unequal_lengths() -> None:
    """MusicXML writes valid durations and backup offsets when a chord has two different note lengths."""
    note_hi = {'onset': Fraction(0), 'length': Fraction(1), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 5, 'midi': 72}
    note_lo = {'onset': Fraction(0), 'length': Fraction(3), 'voice': 1, 'step': 'E', 'alter': 0, 'octave': 4, 'midi': 64}
    note_v1_next = {'onset': Fraction(1), 'length': Fraction(1), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 5, 'midi': 74}
    note_v2 = {'onset': Fraction(0), 'length': Fraction(2), 'voice': 2, 'step': 'C', 'alter': 0, 'octave': 4, 'midi': 60}
    parts = [[{'notes': [note_hi, note_lo, note_v1_next, note_v2], 'clef': 'G', 'key': 0}]]
    xml_text = musicxml(parts, 'chord-test')
    root = ET.fromstring(xml_text)
    measure = root.find('.//measure')
    divisions = int(measure.findtext('.//divisions'))
    # Walk MusicXML timeline exactly as a standard parser does
    pos = Fraction(0)
    last_on = Fraction(0)
    seen = []
    for el in measure:
        if el.tag == 'backup':
            pos -= Fraction(int(el.findtext('duration')), divisions)
        elif el.tag == 'forward':
            pos += Fraction(int(el.findtext('duration')), divisions)
        elif el.tag == 'note':
            dur = Fraction(int(el.findtext('duration')), divisions)
            if el.find('chord') is not None:
                on = last_on
            else:
                on = pos
                last_on = pos
                pos += dur
            seen.append((el.findtext('voice'), el.findtext('pitch/step'), on, dur))
    assert ('1', 'D', Fraction(1), Fraction(1)) in seen, f'D5 onset wrong: {seen}'
    assert ('2', 'C', Fraction(0), Fraction(2)) in seen, f'voice 2 C4 onset wrong (backup drift): {seen}'


def test_musicxml_rests_and_time_signature() -> None:
    """build_staff() and musicxml() handle rests with exact onsets and emit <time> attributes."""
    staff = _dummy_staff()
    heads = [
        _dummy_head(300, 0, hollow=False),  # B4 quarter at onset 0
        _dummy_head(500, 1, hollow=False),  # C5 quarter after quarter rest -> onset 2
    ]
    rests = [{'x': 400.0, 'length': Fraction(1), 'voice': 1, 'staff': 0}]
    built = build_staff(staff, heads, [], 'G', 0, 20.0, rests=rests)
    notes = built[0]
    pitches = [n for n in notes if not n.get('rest')]
    rest_evs = [n for n in notes if n.get('rest')]
    assert len(rest_evs) == 1 and rest_evs[0]['onset'] == Fraction(1), f'bad rest event: {notes}'
    assert pitches[0]['onset'] == Fraction(0) and pitches[1]['onset'] == Fraction(2), f'onset ignored rest: {pitches}'
    xml_text = musicxml([[{'notes': notes, 'clef': 'G', 'key': 0, 'time': (4, 4, None)}]], 'rest-time-test')
    assert '<rest/>' in xml_text, 'MusicXML missing <rest/>'
    assert '<beats>4</beats><beat-type>4</beat-type>' in xml_text, 'MusicXML missing <time>'


def test_c_clef_pitch() -> None:
    """Alto C-clef maps middle line (place 0) to C4."""
    step, alter, octave, midi = pitch_of(0, 'C', 0)
    assert (step, alter, octave, midi) == ('C', 0, 4, 60), f'C-clef middle line wrong: {(step, alter, octave, midi)}'


def test_join_pages_mixed_staff_counts() -> None:
    """join_pages() aligns parts by clef when page 1 has [G, F] and page 2 has solo [F]."""
    p1 = {'parts': [
        [{'notes': [{'step': 'G'}], 'clef': 'G', 'key': 0}],
        [{'notes': [{'step': 'C'}], 'clef': 'F', 'key': 0}],
    ], 'names': {}}
    p2 = {'parts': [
        [{'notes': [{'step': 'D'}], 'clef': 'F', 'key': 0}],
    ], 'names': {}}
    parts, _ = join_pages([p1, p2])
    assert len(parts) == 2
    assert len(parts[0]) == 2 and parts[0][0]['clef'] == 'G' and parts[0][1]['notes'] == [], f'treble got bass notes: {parts[0]}'
    assert len(parts[1]) == 2 and parts[1][0]['clef'] == 'F' and parts[1][1]['notes'][0]['step'] == 'D', f'bass misaligned: {parts[1]}'


def test_multi_verse_lyrics() -> None:
    """set_under() keeps verse 1 and verse 2 under the same staff instead of dropping verse 2."""
    from scorereader.lyrics import set_under
    staves = [_dummy_staff()]
    bands = [
        {'top': 210, 'bottom': 230, 'x0': 100, 'x1': 1500},
        {'top': 240, 'bottom': 260, 'x0': 100, 'x1': 1500},
    ]
    n0 = {'staff': 0, 'x': 300.0, 'voice': 1, 'midi': 67, 'onset': Fraction(0), 'length': Fraction(1), 'step': 'G', 'alter': 0, 'octave': 4}
    pn0 = dict(n0)
    result = {'layers': {'staves': staves, 'words': bands, 'space': 20.0}, 'notes': [n0], 'part_notes': [pn0]}
    syllables = [
        {'band': (0, 0), 'x0': 290.0, 'x1': 315.0, 'text': 'Lord', 'join': False},
        {'band': (0, 1), 'x0': 290.0, 'x1': 315.0, 'text': 'Save', 'join': False},
    ]
    set_under(result, syllables, 0)
    assert n0.get('lyric') == 'Lord', f'verse 1 missing: {n0}'
    assert n0.get('lyrics') == [(1, 'Lord', 'single'), (2, 'Save', 'single')], f'verse 2 dropped: {n0}'
    xml_text = musicxml([[{'notes': [pn0], 'clef': 'G', 'key': 0}]], 'verses')
    assert '<lyric number="1">' in xml_text and '<lyric number="2">' in xml_text, f'MusicXML missing verse 2:\n{xml_text}'


def test_multi_dpi_synthetic_staves_and_notes() -> None:
    """Staves and basic notes read cleanly at 180 DPI (space=12) and 400 DPI (space=28), not just 300 DPI."""
    from bench.drawn_check import LENGTHS, MUSIC, NAMES, draw
    for space in (12, 20, 28):
        grey = draw(space=space)
        staves = find_staves(grey)
        assert len(staves) == 2, f'space={space}: expected 2 staves, got {len(staves)}'
        systems = find_systems(grey, staves)
        staves, systems = lost_staves(grey, staves, systems)
        assert [len(s) for s in systems] == [2], f'space={space}: bad systems {systems}'
        page, places = clean_page(grey, staves, systems)
        result = read_page(page, places)
        for idx, symbols in enumerate(MUSIC):
            want = [(NAMES[idx][p], LENGTHS[k]) for p, k in symbols if k != '|']
            got = [(f"{n['step']}{n['octave']}", n['length'])
                   for n in sorted((n for n in result['notes'] if n['staff'] == idx), key=lambda n: n['x'])]
            assert got == want, f'space={space} staff {idx + 1}: got {got} != want {want}'


def test_end_to_end_synthetic_meter_and_rests() -> None:
    """Reads a synthetic engraved score with 4/4 meter, half rest, quarter rest, and exact shifted onsets."""
    from PIL import Image, ImageDraw, ImageFont
    space = 24
    w, h = 2100, 620
    img = np.full((h, w), 255, np.uint8)
    y_top = 180
    rows = [y_top + k * space for k in range(5)]
    x0, x1 = 160, 1920
    for y in rows:
        cv2.line(img, (x0, y), (x1, y), 0, 2)
    cv2.line(img, (x0, rows[0]), (x0, rows[4]), 0, 3)
    cv2.line(img, (x1, rows[0]), (x1, rows[4]), 0, 3)

    # Render treble clef + 4/4 time signature + quarter rest using NotoMusic & NotoSerif
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    music_font = Path('/usr/share/fonts/noto/NotoMusic-Regular.ttf')
    serif_font = Path('/usr/share/fonts/noto/NotoSerif-Bold.ttf')
    assert music_font.exists() and serif_font.exists(), 'required open system fonts missing'
    f_music = ImageFont.truetype(str(music_font), int(4.0 * space))
    f_digit = ImageFont.truetype(str(serif_font), int(2.7 * space))
    draw.text((x0 + int(1.6 * space), rows[2] - int(0.1 * space)), '\U0001D11E', font=f_music, fill=0, anchor='mm')
    draw.text((x0 + int(4.4 * space), rows[1]), '4', font=f_digit, fill=0, anchor='mm')
    draw.text((x0 + int(4.4 * space), rows[3]), '4', font=f_digit, fill=0, anchor='mm')
    # Quarter rest in bar 1 beat 2
    qrest_x = x0 + int(12.5 * space)
    draw.text((qrest_x, rows[2]), '\U0001D13D', font=f_music, fill=0, anchor='mm')
    img = np.array(pil)

    def put_quarter(x: int, place: int) -> None:
        cy = int(round(rows[2] - place * space / 2))
        cv2.ellipse(img, (x, cy), (int(0.62 * space), int(0.45 * space)), -20, 0, 360, 0, -1, cv2.LINE_AA)
        sx = x + int(0.56 * space) if place <= 0 else x - int(0.56 * space)
        sy2 = cy - int(3.3 * space) if place <= 0 else cy + int(3.3 * space)
        cv2.line(img, (sx, cy), (sx, sy2), 0, 3)

    # Bar 1: G4 (beat 0), quarter rest (beat 1), A4 (beat 2), B4 (beat 3)
    put_quarter(x0 + int(8.0 * space), -2)
    put_quarter(x0 + int(17.0 * space), -1)
    put_quarter(x0 + int(22.0 * space), 0)
    bar1_x = x0 + int(26.5 * space)
    cv2.line(img, (bar1_x, rows[0]), (bar1_x, rows[4]), 0, 3)
    # Bar 2: C5 half note (beats 0..2), half rest sitting on line 3 (beats 2..4)
    cx2, cy2 = x0 + int(31.0 * space), int(round(rows[2] - 1 * space / 2))
    cv2.ellipse(img, (cx2, cy2), (int(0.65 * space), int(0.46 * space)), -20, 0, 360, 0, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx2, cy2), (int(0.42 * space), int(0.22 * space)), -20, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.line(img, (cx2 - int(0.58 * space), cy2), (cx2 - int(0.58 * space), cy2 + int(3.3 * space)), 0, 3)
    hrest_x = x0 + int(39.0 * space)
    cv2.rectangle(img, (hrest_x - int(0.6 * space), rows[2] - int(0.48 * space)),
                  (hrest_x + int(0.6 * space), rows[2]), 0, -1)

    staves = find_staves(img)
    assert len(staves) == 1, f'expected 1 staff, got {len(staves)}'
    systems = find_systems(img, staves)
    page, places = clean_page(img, staves, systems)
    result = read_page(page, places)
    assert result['meter'] == (4, 4, None), f'expected (4, 4, None), got {result["meter"]}'
    assert '<beats>4</beats><beat-type>4</beat-type>' in result['musicxml'], 'missing <time> 4/4'
    assert '<rest/>' in result['musicxml'], 'missing <rest/> in MusicXML'
    bar0 = [(n['step'], n['onset'], n['length']) for n in result['notes'] if n['bar'] == 0]
    assert bar0 == [('G', 0.0, 1.0), ('A', 2.0, 1.0), ('B', 3.0, 1.0)], f'bar 1 shifted onsets wrong: {bar0}'
    bar1_rests = [r for r in result['parts'][0][1]['notes'] if r.get('rest')]
    assert len(bar1_rests) == 1 and bar1_rests[0]['length'] == Fraction(2), f'bar 2 half rest wrong: {result["parts"][0][1]}'


def test_local_neural_models_and_grammar() -> None:
    """Offline SymNet, StemNet, TimeNet, AccNet, and global grammar solver run in pure NumPy and respect SCOREREADER_HEADNET=off."""
    from scorereader.classify import load_acc_weights, load_stem_weights, load_time_weights, load_weights
    from scorereader.grammar import solve_system_durations
    from scorereader.headnet import weights as headnet_weights

    if headnet_weights() is not None:
        assert load_weights() is not None, 'scorereader/symnet.npz missing'
        assert load_stem_weights() is not None, 'scorereader/stemnet.npz missing'
        assert load_time_weights() is not None, 'scorereader/timenet.npz missing'
        assert load_acc_weights() is not None, 'scorereader/accnet.npz missing'
    else:
        assert load_weights() is None, 'SCOREREADER_HEADNET=off must disable SymNet'
        assert load_stem_weights() is None, 'SCOREREADER_HEADNET=off must disable StemNet'
        assert load_time_weights() is None, 'SCOREREADER_HEADNET=off must disable TimeNet'
        assert load_acc_weights() is None, 'SCOREREADER_HEADNET=off must disable AccNet'

    # Construct a 4/4 bar where one voice misread a half note (2) as a quarter (1), while SymNet + bar sum say half (2).
    sym_hollow = np.zeros(19, dtype=np.float32)
    sym_hollow[1] = 0.92
    sym_hollow[0] = 0.08
    sym_filled = np.zeros(19, dtype=np.float32)
    sym_filled[0] = 0.95
    sym_filled[1] = 0.05
    bar = [
        [{'x': 100.0, 'place': 0, 'voice': 1, 'length': Fraction(1), 'stem_x': 110.0, 'head': {'hollow': False, 'symnet': sym_hollow}}],
        [{'x': 200.0, 'place': 1, 'voice': 1, 'length': Fraction(1), 'stem_x': 210.0, 'head': {'hollow': False, 'symnet': sym_filled}}],
        [{'x': 300.0, 'place': 2, 'voice': 1, 'length': Fraction(1), 'stem_x': 310.0, 'head': {'hollow': False, 'symnet': sym_filled}}],
    ]
    bar2 = [
        [{'x': 450.0, 'place': 0, 'voice': 1, 'length': Fraction(4), 'stem_x': None, 'head': {'hollow': True}}],
    ]
    plans = {0: [bar, bar2]}
    changed = solve_system_durations(plans, {0: [380.0]}, 20.0, rests=[], meter=(4, 4, None), is_first_system=False)
    assert changed >= 1, 'grammar solver failed to fix ambiguous 4/4 bar'
    assert bar[0][0]['length'] == Fraction(2), f'expected first note corrected to 2, got {bar[0][0]["length"]}'


def test_musicxml_repeat_barlines() -> None:
    """Verifies MusicXML repeat barline output and synthetic repeat detection."""
    from scorereader.layers import read_layers
    from scorereader.repeats import read_repeats

    n0 = {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 5, 'midi': 72}
    n1 = {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 5, 'midi': 74}
    n2 = {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'E', 'alter': 0, 'octave': 5, 'midi': 76}
    parts = [[
        {'notes': [n0], 'clef': 'G', 'key': 0, 'time': (4, 4, None)},
        {'notes': [n1], 'clef': 'G', 'key': 0, 'repeat_forward': True},
        {'notes': [n2], 'clef': 'G', 'key': 0, 'repeat_backward': True},
    ]]
    xml_text = musicxml(parts, 'repeat-test')
    root = ET.fromstring(xml_text)
    measures = root.findall('.//part/measure')
    assert len(measures) == 3, f'expected 3 measures, got {len(measures)}'
    assert measures[0].find('barline') is None, 'measure 1 must have no repeat barline'
    fwd = measures[1].find("barline[@location='left']")
    assert fwd is not None and fwd.findtext('bar-style') == 'heavy-light', f'missing forward barline: {xml_text}'
    assert fwd.find('repeat').get('direction') == 'forward', f'wrong forward direction: {xml_text}'
    bwd = measures[2].find("barline[@location='right']")
    assert bwd is not None and bwd.findtext('bar-style') == 'light-heavy', f'missing backward barline: {xml_text}'
    assert bwd.find('repeat').get('direction') == 'backward', f'wrong backward direction: {xml_text}'

    # Draw a synthetic 1-staff image with a normal bar, forward repeat, and backward repeat.
    sp = 24
    w, h = 1500, 320
    img = np.full((h, w), 255, np.uint8)
    rows = [100 + k * sp for k in range(5)]
    x0, x1 = 100, 1400
    for y in rows:
        cv2.line(img, (x0, y), (x1, y), 0, 2)
    cv2.line(img, (x0, rows[0]), (x0, rows[4]), 0, 2)
    # Normal interior bar at x=420 (must not trigger a repeat).
    cv2.line(img, (420, rows[0]), (420, rows[4]), 0, 3)
    # Forward repeat at x=760: thick bar, white gap, thin bar, and two dots in spaces 2 and 3.
    cv2.rectangle(img, (754, rows[0]), (764, rows[4]), 0, -1)
    cv2.rectangle(img, (772, rows[0]), (774, rows[4]), 0, -1)
    cv2.circle(img, (787, rows[1] + sp // 2), 4, 0, -1)
    cv2.circle(img, (787, rows[2] + sp // 2), 4, 0, -1)
    # Backward repeat at x=1120: two dots, thin bar, white gap, and thick bar.
    cv2.circle(img, (1103, rows[1] + sp // 2), 4, 0, -1)
    cv2.circle(img, (1103, rows[2] + sp // 2), 4, 0, -1)
    cv2.rectangle(img, (1116, rows[0]), (1118, rows[4]), 0, -1)
    cv2.rectangle(img, (1126, rows[0]), (1136, rows[4]), 0, -1)
    cv2.line(img, (x1, rows[0]), (x1, rows[4]), 0, 2)

    places = [{'lines': [np.array(rows, dtype=float)], 'x': [(float(x0), float(x1))], 'top': 40, 'bottom': 260}]
    layers = read_layers(img, places)
    found = read_repeats(layers, {0: [420.0, 764.0, 1126.0]})
    assert found == {0: {2: {'forward': True, 'backward': True}}}, f'unexpected synthetic repeats: {found}'


def test_musicxml_slurs_and_ties() -> None:
    """Verifies MusicXML slur output, combined tie+slur notations, and slur detection without tie overwrite."""
    from scorereader.layers import read_layers
    from scorereader.ties import read_slurs

    staff = _dummy_staff()
    heads = [
        _dummy_head(260, -2, tie_start=True),                        # G4 tied start
        _dummy_head(360, -2, tie_stop=True, slur_start=True),        # G4 tied stop + slur start
        _dummy_head(460, -1),                                        # A4 slur middle
        _dummy_head(560, 0, slur_stop=True),                         # B4 slur stop
    ]
    built = build_staff(staff, heads, [], 'G', 0, 20.0)
    notes = built[0]
    assert notes[1]['tie_stop'] is True and notes[1]['slur_start'] is True, f'flags dropped: {notes[1]}'
    assert notes[3]['slur_stop'] is True and notes[3]['tie_stop'] is False, f'slur_stop missing: {notes[3]}'

    xml_text = musicxml([[{'notes': notes, 'clef': 'G', 'key': 0, 'time': (4, 4, None)}]], 'slur-test')
    root = ET.fromstring(xml_text)
    xml_notes = root.findall('.//measure/note')
    assert len(xml_notes) == 4, f'expected 4 notes, got {len(xml_notes)}'
    n1_notations = xml_notes[1].findall('notations')
    assert len(n1_notations) == 1, 'combined tie and slur must share one <notations> element'
    assert n1_notations[0].find("tied[@type='stop']") is not None, f'missing tied stop: {xml_text}'
    assert n1_notations[0].find("slur[@type='start']") is not None, f'missing slur start: {xml_text}'
    assert xml_notes[3].find("notations/slur[@type='stop']") is not None, f'missing slur stop: {xml_text}'

    # Draw a synthetic 1-staff image with a 3-note cross-pitch slur and an adjacent same-pitch tie.
    sp = 24
    w, h = 1100, 320
    img = np.full((h, w), 255, np.uint8)
    rows = [110 + k * sp for k in range(5)]
    x0, x1 = 80, 1020
    for y in rows:
        cv2.line(img, (x0, y), (x1, y), 0, 2)

    def _draw_head_with_stem(cx: int, place: int) -> dict:
        cy = int(round(rows[2] - place * sp / 2))
        rx, ry = int(0.55 * sp), int(0.42 * sp)
        cv2.ellipse(img, (cx, cy), (rx, ry), -15, 0, 360, 0, -1, cv2.LINE_AA)
        sx = cx + rx - 1
        cv2.line(img, (sx, cy), (sx, cy - int(3.0 * sp)), 0, 2)
        return {
            'staff': 0, 'cx': float(cx), 'cy': float(cy),
            'x0': cx - rx, 'x1': cx + rx, 'y0': cy - ry, 'y1': cy + ry,
            'place': float(place), 'hollow': False,
            'stems': [{'direction': 'up', 'x': float(sx), 'end': float(cy - int(3.0 * sp))}],
            'tails': {'up': 0}, 'dot': False, 'tie_start': False, 'tie_stop': False,
        }

    syn_heads = [
        _draw_head_with_stem(240, -2),
        _draw_head_with_stem(340, -1),
        _draw_head_with_stem(440, 0),
        _draw_head_with_stem(620, -2),
        _draw_head_with_stem(730, -2),
    ]
    syn_heads[3]['tie_start'] = True
    syn_heads[4]['tie_stop'] = True
    # Draw a curved cross-pitch slur under heads 0..2.
    slur_pts = np.array([
        [int(240 + t * 200), int(syn_heads[0]['cy'] + (1.0 - t) * 18 + t * (-6) + 28 * 4 * t * (1.0 - t))]
        for t in np.linspace(0.0, 1.0, 40)
    ], dtype=np.int32)
    cv2.polylines(img, [slur_pts], False, 0, 3, cv2.LINE_AA)
    # Draw a level same-pitch tie bow under heads 3..4.
    tie_pts = np.array([
        [int(635 + t * 80), int(syn_heads[3]['cy'] + 16 + 10 * 4 * t * (1.0 - t))]
        for t in np.linspace(0.0, 1.0, 25)
    ], dtype=np.int32)
    cv2.polylines(img, [tie_pts], False, 0, 2, cv2.LINE_AA)

    places = [{'lines': [np.array(rows, dtype=float)], 'x': [(float(x0), float(x1))], 'top': 40, 'bottom': 280}]
    layers = read_layers(img, places)
    found_slurs = read_slurs(layers, layers['staves'][0], syn_heads, [])
    assert len(found_slurs) == 1, f'expected 1 cross-pitch slur, got {len(found_slurs)}'
    assert syn_heads[0].get('slur_start') is True and syn_heads[2].get('slur_stop') is True, 'slur endpoints wrong'
    assert syn_heads[3]['tie_start'] is True and syn_heads[4]['tie_stop'] is True, 'tie flags were altered'
    assert not syn_heads[3].get('slur_start') and not syn_heads[4].get('slur_stop'), 'tie misclassified as slur'


def test_standalone_abc_export() -> None:
    """Verifies standard ABC 2.1 headers, voice alignment, repeats, slurs, ties, triplets, chords, and lyrics."""
    from scorereader.abc_export import to_abc

    def _note(on: Fraction, ln: Fraction, voice: int, step: str, octv: int, midi: int,
              alter: int = 0, **extra) -> dict:
        ev = {
            'onset': on, 'length': ln, 'voice': voice, 'step': step,
            'alter': alter, 'octave': octv, 'midi': midi,
        }
        ev.update(extra)
        return ev

    # Staff 0 (G major, treble, 2 voices): chords, slurs, ties, triplets, repeats, and 2-verse lyrics.
    p0_bar0 = {
        'clef': 'G', 'key': 1, 'time': (4, 4, None), 'system': 0, 'repeat_forward': True,
        'notes': [
            _note(Fraction(0), Fraction(1), 1, 'G', 4, 67, slur_start=True,
                  lyrics=[(1, 'Lord', 'single'), (2, 'Save', 'single')]),
            _note(Fraction(0), Fraction(1), 1, 'B', 4, 71),
            _note(Fraction(1), Fraction(1), 1, 'A', 4, 69, slur_stop=True),
            _note(Fraction(2), Fraction(1), 1, 'B', 4, 71, tie_start=True,
                  lyrics=[(1, 'mer', 'begin'), (2, 'thy', 'single')]),
            _note(Fraction(3), Fraction(1), 1, 'B', 4, 71, tie_stop=True),
            _note(Fraction(0), Fraction(2), 2, 'D', 4, 62),
            {'onset': Fraction(2), 'length': Fraction(2), 'voice': 2, 'rest': True},
        ],
    }
    p0_bar1 = {
        'clef': 'G', 'key': 1, 'time': (4, 4, None), 'system': 0, 'repeat_backward': True,
        'notes': [
            _note(Fraction(0), Fraction(1, 3), 1, 'C', 5, 72, lyrics=[(1, 'cy', 'end'), (2, 'own', 'single')]),
            _note(Fraction(1, 3), Fraction(1, 3), 1, 'B', 4, 71),
            _note(Fraction(2, 3), Fraction(1, 3), 1, 'A', 4, 69),
            _note(Fraction(1), Fraction(3), 1, 'G', 4, 67, lyrics=[(1, 'now', 'single'), (2, 'now', 'single')]),
            _note(Fraction(0), Fraction(4), 2, 'D', 4, 62),
        ],
    }
    # Staff 1 (Tenor G8vb, 1 voice) verifying clef=treble-8 and bar alignment.
    p1_bar0 = {
        'clef': 'G8vb', 'key': 1, 'time': (4, 4, None), 'system': 0, 'repeat_forward': True,
        'notes': [
            _note(Fraction(0), Fraction(2), 1, 'G', 3, 55),
            _note(Fraction(2), Fraction(2), 1, 'D', 4, 62),
        ],
    }
    p1_bar1 = {
        'clef': 'G8vb', 'key': 1, 'time': (4, 4, None), 'system': 0, 'repeat_backward': True,
        'notes': [
            _note(Fraction(0), Fraction(4), 1, 'B', 3, 59),
        ],
    }

    abc_text = to_abc([[p0_bar0, p0_bar1], [p1_bar0, p1_bar1]], title='Choral Test', names={0: 'SA', 1: 'Tenor'})
    lines = abc_text.splitlines()
    assert lines[0] == 'X:1' and lines[1] == 'T:Choral Test', f'bad ABC header: {lines[:4]}'
    assert 'M:4/4' in lines and 'L:1/4' in lines and 'K:G' in lines, f'missing core ABC headers:\n{abc_text}'
    assert '%%litchoir' not in abc_text, f'disallowed custom directive in ABC:\n{abc_text}'
    assert not any(ln.rstrip().endswith('\\') for ln in lines), f'disallowed backslash continuation:\n{abc_text}'
    assert any(ln.startswith('%%score ') for ln in lines), f'missing %%score:\n{abc_text}'
    assert any('clef=treble ' in ln or ln.endswith('clef=treble') for ln in lines), f'missing treble clef:\n{abc_text}'
    assert any('clef=treble-8' in ln for ln in lines), f'missing treble-8 clef:\n{abc_text}'
    assert '|:' in abc_text and ':|' in abc_text, f'missing repeat barlines:\n{abc_text}'
    assert '(3' in abc_text, f'missing triplet marker:\n{abc_text}'
    assert '[' in abc_text and ']' in abc_text, f'missing chord brackets:\n{abc_text}'
    assert 'z2' in abc_text, f'missing half rest z2:\n{abc_text}'
    assert '(' in abc_text and ')' in abc_text and '-' in abc_text, f'missing slur or tie:\n{abc_text}'

    # Verify matching music line and bar counts across all [V:...] voice blocks plus multi-verse w: lines.
    blocks: dict[str, list[str]] = {}
    cur_v = None
    w_lines: list[str] = []
    for ln in lines:
        if ln.startswith('[V:') and ln.endswith(']'):
            cur_v = ln
            blocks[cur_v] = []
        elif ln.startswith('w: '):
            w_lines.append(ln)
        elif cur_v is not None and ln.strip():
            blocks[cur_v].append(ln)
    assert len(blocks) == 3, f'expected 3 voice blocks (P1V1, P1V2, P2), got {list(blocks)}'
    line_counts = {len(v) for v in blocks.values()}
    assert line_counts == {1}, f'voice blocks have mismatched line counts: {blocks}'
    assert len(w_lines) == 2, f'expected 2 verse w: lines, got {w_lines}'
    assert 'Lord _ mer- *' in w_lines[0] and 'cy * * now' in w_lines[0], f'bad verse 1 melisma/hyphen: {w_lines[0]}'
    assert 'Save _ thy _' in w_lines[1] and 'own * * now' in w_lines[1], f'bad verse 2 melisma: {w_lines[1]}'
    assert '(3c/2B/2A/2' in abc_text, f'expected 3-note triplet (3c/2B/2A/2 in:\n{abc_text}'
    assert ':| |:' not in abc_text and '(3:2:1' not in abc_text, f'legacy ABC bug present in:\n{abc_text}'


def test_abc_export_edge_cases() -> None:
    """Verifies ABC 2.1 edge cases (all-rest w:, (3:2:2, ::, padding, overlaps, fermata, grace acc, slur close, %)."""
    from bench.test_abc_roundtrip import NEGATIVE_ABC_SAMPLES, assert_roundtrip, build_synthetic_fixtures, parse_abc
    from scorereader.abc_export import _split_rest_durations, to_abc

    assert _split_rest_durations(Fraction(14, 3)) == [Fraction(4), Fraction(2, 3)]
    assert _split_rest_durations(Fraction(16, 3)) == [Fraction(4), Fraction(4, 3)]

    for name, parts, title, names, substrings in build_synthetic_fixtures():
        abc_text = to_abc(parts, title=title, names=names)
        for sub in substrings:
            assert sub in abc_text, f'{name}: missing {sub!r} in:\n{abc_text}'
        parsed = parse_abc(abc_text)
        assert_roundtrip(parts, parsed, title=title)

    # Also test same-onset rest-vs-note overlap, rest fermata forwarding, and dangling tie_start before rest.
    overlap_parts = [[
        {
            'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
            'notes': [
                {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'rest': True},
                {'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'C', 'alter': -1, 'octave': 4, 'midi': 59, 'tie_start': True},
                {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'rest': True, 'fermata': True},
            ],
        },
        {
            'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
            'notes': [
                {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 4, 'midi': 60},
            ],
        },
    ]]
    ov_abc = to_abc(overlap_parts, title='Same Onset Rest Note')
    assert '!fermata!z2' in ov_abc and '_C2- !fermata!z2 | C4 |]' in ov_abc, f'bad overlap/fermata/tie-rest:\n{ov_abc}'
    ov_parsed = parse_abc(ov_abc)
    assert_roundtrip(overlap_parts, ov_parsed, title='Same Onset Rest Note')
    assert len(ov_parsed['voices']['P1']['bars'][0]['pitched_events']) == 1, f'note dropped at onset 0:\n{ov_abc}'
    assert ov_parsed['voices']['P1']['bars'][0]['events'][1]['fermata'] is True, f'rest fermata lost:\n{ov_abc}'
    assert ov_parsed['voices']['P1']['bars'][1]['pitched_events'][0]['notes'][0]['alter'] == 0, (
        f'dangling tie_start leaked alter across rest:\n{ov_abc}'
    )

    # Negative checks: strict parser rejects all invalid ABC 2.1 constructs.
    for neg_name, bad in NEGATIVE_ABC_SAMPLES:
        try:
            parse_abc(bad)
        except AssertionError:
            continue
        raise AssertionError(f'parse_abc failed to reject invalid ABC ({neg_name}):\n{bad}')

    # Cross-voice [M:...] mismatch must fail even with strict_meter=False.
    try:
        parse_abc(
            'X:1\nT:Bad\nM:4/4\nL:1/4\n%%score P1 P2\nV:P1 clef=treble\nV:P2 clef=bass\nK:C\n'
            '[V:P1]\nG4 | [M:3/4] A3 |]\n[V:P2]\nC,4 | D,3 |]\n',
            strict_meter=False,
        )
    except AssertionError:
        pass
    else:
        raise AssertionError('parse_abc(..., strict_meter=False) failed to reject cross-voice [M:...] mismatch')


def test_fermata_note_tagging() -> None:
    """Verifies read_page() tags notes under fermata holds with fermata=True and exports !fermata! in ABC."""
    from scorereader.abc_export import to_abc

    sp = 24
    img = np.full((340, 900), 255, np.uint8)
    rows = [120 + k * sp for k in range(5)]
    x0, x1 = 80, 820
    for y in rows:
        cv2.line(img, (x0, y), (x1, y), 0, 2)
    cv2.line(img, (x0, rows[0]), (x0, rows[4]), 0, 2)
    cv2.line(img, (x1, rows[0]), (x1, rows[4]), 0, 2)
    nx, ny = 300, rows[2]
    cv2.ellipse(img, (nx, ny), (int(0.68 * sp), int(0.45 * sp)), -15, 0, 360, 0, -1, cv2.LINE_AA)
    cv2.ellipse(img, (nx, ny), (int(0.42 * sp), int(0.22 * sp)), -15, 0, 360, 255, -1, cv2.LINE_AA)
    arc_w, arc_h = int(1.2 * sp), int(1.1 * sp)
    arc_cy = rows[0] - int(0.5 * sp)
    cv2.ellipse(img, (nx, arc_cy), (arc_w, arc_h), 0, 180, 360, 0, 4, cv2.LINE_AA)
    cv2.circle(img, (nx, arc_cy - int(0.35 * sp)), int(0.2 * sp), 0, -1, cv2.LINE_AA)

    staves = find_staves(img)
    assert len(staves) == 1, f'expected 1 staff, got {len(staves)}'
    systems = find_systems(img, staves)
    page, places = clean_page(img, staves, systems)
    res = read_page(page, places, title='Fermata Check')
    assert res['fermatas'], f'expected detected fermata hold, got {res["fermatas"]}'
    assert any(n.get('fermata') for n in res['notes']), f'note missing fermata=True: {res["notes"]}'
    assert any(n.get('fermata') for bar in res['parts'][0] for n in bar['notes']), 'part note missing fermata=True'
    abc_text = to_abc(res['parts'], title='Fermata Check', names=res['names'])
    assert '!fermata!' in abc_text, f'to_abc() missing !fermata!:\n{abc_text}'


def test_melisma_aware_multi_verse_lyrics() -> None:
    """Verifies stacked multi-verse lyrics, margin verse numbers, heading rejection, and slur melisma skipping."""
    from scorereader.lyrics import set_under

    staves = [_dummy_staff()]
    bands = [
        {'top': 210, 'bottom': 230, 'x0': 100, 'x1': 1500},
        {'top': 240, 'bottom': 260, 'x0': 100, 'x1': 1500},
        {'top': 340, 'bottom': 360, 'x0': 100, 'x1': 1500},  # detached heading beyond VERSE_GAP
    ]
    # Five notes: notes 0..2 form a 3-note melisma slur, followed by notes 3 and 4.
    base_notes = [
        {'staff': 0, 'x': 300.0, 'voice': 1, 'midi': 67, 'onset': Fraction(0), 'length': Fraction(1),
         'step': 'G', 'alter': 0, 'octave': 4, 'slur_start': True},
        {'staff': 0, 'x': 380.0, 'voice': 1, 'midi': 69, 'onset': Fraction(1), 'length': Fraction(1),
         'step': 'A', 'alter': 0, 'octave': 4},
        {'staff': 0, 'x': 460.0, 'voice': 1, 'midi': 71, 'onset': Fraction(2), 'length': Fraction(1),
         'step': 'B', 'alter': 0, 'octave': 4, 'slur_stop': True},
        {'staff': 0, 'x': 560.0, 'voice': 1, 'midi': 69, 'onset': Fraction(3), 'length': Fraction(1),
         'step': 'A', 'alter': 0, 'octave': 4},
        {'staff': 0, 'x': 660.0, 'voice': 1, 'midi': 67, 'onset': Fraction(4), 'length': Fraction(1),
         'step': 'G', 'alter': 0, 'octave': 4},
    ]
    notes = [dict(n) for n in base_notes]
    part_notes = [dict(n) for n in base_notes]
    result = {'layers': {'staves': staves, 'words': bands, 'space': 20.0}, 'notes': notes, 'part_notes': part_notes}
    syllables = [
        {'band': (0, 0), 'x0': 290.0, 'x1': 315.0, 'text': 'Lord', 'join': False},
        {'band': (0, 0), 'x0': 545.0, 'x1': 575.0, 'text': 'have', 'join': False},
        {'band': (0, 0), 'x0': 645.0, 'x1': 675.0, 'text': 'now', 'join': False},
        {'band': (0, 1), 'x0': 250.0, 'x1': 268.0, 'text': '2.', 'join': False},
        {'band': (0, 1), 'x0': 290.0, 'x1': 318.0, 'text': 'Save', 'join': False},
        {'band': (0, 1), 'x0': 550.0, 'x1': 572.0, 'text': 'us', 'join': False},
        {'band': (0, 1), 'x0': 645.0, 'x1': 675.0, 'text': 'now', 'join': False},
        {'band': (0, 2), 'x0': 290.0, 'x1': 340.0, 'text': 'Tone', 'join': False},
    ]
    set_under(result, syllables, 0)
    assert notes[0].get('lyrics') == [(1, 'Lord', 'single'), (2, '2. Save', 'single')], f'bad note 0 lyrics: {notes[0]}'
    assert notes[1].get('lyrics') is None and notes[2].get('lyrics') is None, (
        f'melisma continuation notes stole syllables: {notes[1:3]}')
    assert notes[3].get('lyrics') == [(1, 'have', 'single'), (2, 'us', 'single')], f'bad note 3 lyrics: {notes[3]}'
    assert notes[4].get('lyrics') == [(1, 'now', 'single'), (2, 'now', 'single')], f'bad note 4 lyrics: {notes[4]}'
    assert all(all(v != 3 for v, _, _ in (n.get('lyrics') or [])) for n in notes), 'detached heading attached as verse 3'
    xml_text = musicxml([[{'notes': part_notes, 'clef': 'G', 'key': 0}]], 'melisma-verses')
    assert '<lyric number="1">' in xml_text and '<lyric number="2">' in xml_text
    assert '<lyric number="3">' not in xml_text


def test_headnet_fallback_and_holdout_guard() -> None:
    """headnet.weights() respects SCOREREADER_HEADNET=off without np.load, and dev guards refuse holdout/_all."""
    import os
    from tools.extract_dev_crops import _validate_dev_manifest
    from scorereader import headnet

    prev = os.environ.get('SCOREREADER_HEADNET')
    try:
        os.environ['SCOREREADER_HEADNET'] = 'off'
        assert headnet.weights() is None, 'SCOREREADER_HEADNET=off must return None'
        os.environ.pop('SCOREREADER_HEADNET', None)
        assert headnet.weights() is not None, 'default headnet.weights() should fall back to active classifiers'
    finally:
        if prev is None:
            os.environ.pop('SCOREREADER_HEADNET', None)
        else:
            os.environ['SCOREREADER_HEADNET'] = prev

    for bad, bad_meta in (
        ('out/eval/clean_holdout.json', {'split': 'clean_holdout'}),
        ('out/eval/thick_holdout.json', {'split': 'thick_holdout'}),
        ('out/eval/hand_holdout.json', {'split': 'hand_holdout'}),
        ('out/eval/clean_all.json', {'split': 'clean_all'}),
        ('out/eval/clean_dev.json', {'split': 'holdout'}),
        ('out/eval/clean_dev.json', {'split': 'clean_all'}),
    ):
        try:
            _validate_dev_manifest(Path(bad), bad_meta)
        except SystemExit as exc:
            assert 'REFUSED' in str(exc)
        else:
            raise AssertionError(f'expected holdout guard refusal for {bad} ({bad_meta})')
    assert _validate_dev_manifest(Path('out/eval/clean_dev.json'), {'split': 'clean_dev'}) == 'clean_dev'


def test_m4_layout_guards_and_steep_tilt() -> None:
    """Reject edge-fragment/thick-border false staves, recover steep-tilt staves, and guard system links."""
    from scorereader.staves import find_staves, _line_thickness
    from scorereader.systems import find_systems, group_staves

    space = 20.0
    h, w = 900, 1400
    flat = np.zeros((h, w), dtype=np.uint8)
    # Short 4.5-space edge fragment near top-left (must be rejected even with ink marks).
    for x in range(80, 170):
        for k in range(5):
            y = 40 + k * int(space)
            flat[y:y + 3, x] = 255
    cv2.circle(flat, (125, 80), 8, 255, -1)
    # Two real staves separated by > 14 * space: staff 1 at slope 0.048 (survives pass 1),
    # staff 2 at slope 0.065 with thin 1px lines (erased in pass 1, recovered by steep-tilt fallback).
    for k in range(5):
        for x in range(180, 1280):
            y1 = int(round(160 + k * space + 0.048 * (x - 180)))
            if 0 <= y1 < h - 3:
                flat[y1:y1 + 4, x] = 255
            y2 = int(round(580 + k * space + 0.065 * (x - 180)))
            if 0 <= y2 < h - 1:
                flat[y2, x] = 255
    for x_note in range(280, 1180, 140):
        y1_n = int(round(160 + 2 * space + 0.048 * (x_note - 180)))
        cv2.circle(flat, (x_note, y1_n), 8, 255, -1)
        cv2.line(flat, (x_note + 7, y1_n), (x_note + 7, y1_n - 45), 255, 2)
        y2_n = int(round(580 + 2 * space + 0.065 * (x_note - 180)))
        cv2.circle(flat, (x_note, y2_n), 8, 255, -1)
        cv2.line(flat, (x_note + 7, y2_n), (x_note + 7, y2_n - 45), 255, 2)
    found = find_staves(255 - flat)
    assert len(found) == 2, f'expected 2 real staves (fragment rejected, steep tilt recovered), got {len(found)}: {found}'
    assert all(st['right'] - st['left'] >= 6.0 * st['space'] for st in found)

    # Thick border lines (> 0.52 * space) must fail _line_thickness guard.
    thick = np.zeros((300, 800), dtype=np.uint8)
    lines = []
    for k in range(5):
        y = 60 + k * 20
        thick[y - 6:y + 6, 100:700] = 255
        lines.append([(100.0, float(y)), (700.0, float(y))])
    assert _line_thickness(thick, {'lines': lines, 'left': 100.0, 'right': 700.0}) > 0.52 * 20.0

    # Interior margin smudge guard: left vertical smudge between staves 1 and 2 with bars=0, aligned <= APART,
    # step < 0.15 must not merge [2, 2] -> [4].
    sys_img = np.full((660, 1100), 255, dtype=np.uint8)
    staves_4 = []
    for y0 in (80, 200, 380, 500):
        st_lines = []
        for k in range(5):
            y = y0 + k * 20
            cv2.line(sys_img, (100, y), (1000, y), 0, 2)
            st_lines.append([(100.0, float(y)), (1000.0, float(y))])
        staves_4.append({'left': 100.0, 'right': 1000.0, 'space': 20.0, 'lines': st_lines})
    # Pair (0,1) and (2,3) have continuous left barline + aligned single-staff barlines; pair (1,2) has misaligned
    # barlines and notes plus a continuous left margin smudge at x=100.
    cv2.line(sys_img, (100, 80), (100, 580), 0, 3)
    for bx in (320, 560, 800):
        cv2.line(sys_img, (bx, 80), (bx, 160), 0, 2)
        cv2.line(sys_img, (bx, 200), (bx, 280), 0, 2)
    for bx in (410, 650, 800):
        cv2.line(sys_img, (bx, 380), (bx, 460), 0, 2)
        cv2.line(sys_img, (bx, 500), (bx, 580), 0, 2)
    for x in (200, 460, 680, 900):
        cv2.circle(sys_img, (x, 120), 7, 0, -1)
        cv2.circle(sys_img, (x, 240), 7, 0, -1)
        cv2.circle(sys_img, (x + 55, 420), 7, 0, -1)
        cv2.circle(sys_img, (x + 55, 540), 7, 0, -1)
    assert find_systems(sys_img, staves_4) == [[0, 1], [2, 3]], (
        f'smudge link wrongly merged systems: {find_systems(sys_img, staves_4)}')

    # Short trailing ending staff guard: short trailing staff with weak left line after 1-staff systems stays separate.
    short_img = np.full((540, 1100), 255, dtype=np.uint8)
    staves_short = []
    for y0, right_x in ((80, 1000), (230, 1000), (380, 420)):
        st_lines = []
        for k in range(5):
            y = y0 + k * 20
            cv2.line(short_img, (100, y), (right_x, y), 0, 2)
            st_lines.append([(100.0, float(y)), (float(right_x), float(y))])
        staves_short.append({'left': 100.0, 'right': float(right_x), 'space': 20.0, 'lines': st_lines})
    # Weak partial vertical streak (0.20 of gap) at x=100 between staff 1 and short trailing staff 2.
    cv2.line(short_img, (100, 310), (100, 330), 0, 3)
    assert find_systems(short_img, staves_short) == [[0], [1], [2]], (
        f'short ending staff wrongly merged: {find_systems(short_img, staves_short)}')
    # Unconnected negative link must split instead of collapsing into one group.
    neg_links = [{'opening': 0.0, 'bars': 0, 'weight': -2, 'same': True, 'sure': False}]
    assert group_staves(neg_links, 2) == [[0], [1]], f'negative link group_staves failed: {group_staves(neg_links, 2)}'


def test_m4_hymn_pairing_and_cluster_merge() -> None:
    """Verify mixed-width hymn pairing outermost tie-break and close-cluster merge."""
    from scorereader.hymn import join_pages
    from scorereader.music import merge_close_clusters

    # Outermost tie-break: ['G', 'F'] against ['G', 'G', 'F', 'F'] maps F to outer bass slot 3 (not 2).
    pages_mixed = [
        {'names': {}, 'parts': [[{'notes': [], 'clef': c, 'key': 0}] for c in ['G', 'G', 'F', 'F']]},
        {'names': {}, 'parts': [
            [{'notes': [{'x': 1}], 'clef': 'G', 'key': 0}],
            [{'notes': [{'x': 2}], 'clef': 'F', 'key': 0}],
        ]},
        {'names': {}, 'parts': [[{'notes': [], 'clef': c, 'key': 0}] for c in ['G', 'G', 'F', 'F']]},
    ]
    joined, _ = join_pages(pages_mixed)
    assert len(joined) == 4
    # Bass on the 2-staff page should land in slot 3 (outer bass), not slot 2 (tenor).
    assert len(joined[3]) == 3 and joined[3][1]['notes'] == [{'x': 2}], f'bass mapped wrong slot: {joined}'
    assert len(joined[2]) == 3 and joined[2][1]['notes'] == [], f'tenor should be padded empty: {joined[2]}'

    # Second-pass close disjoint cluster merge within 1.45 * space (beyond ACROSS * space = 0.9 * space).
    clusters = [
        {'x': 100.0, 'cells': [(100.0, 0, []), (100.0, 1, [])]},
        {'x': 140.0, 'cells': [(140.0, 0, [])]},
        {'x': 165.0, 'cells': [(165.0, 1, [])]},  # dx=25 = 1.25 * 20
        {'x': 220.0, 'cells': [(220.0, 0, []), (220.0, 1, [])]},
    ]
    merged = merge_close_clusters(clusters, 20.0)
    assert len(merged) == 3 and {c[1] for c in merged[1]['cells']} == {0, 1}, f'failed merge: {merged}'

    far = [
        {'x': 140.0, 'cells': [(140.0, 0, [])]},
        {'x': 172.0, 'cells': [(172.0, 1, [])]},  # dx=32 = 1.60 * 20 > 1.45 * 20
    ]
    assert len(merge_close_clusters(far, 20.0)) == 2


def test_m4_grammar_partial_step_and_triplet() -> None:
    """Partial empty step_groups resolve populated steps, and triplet steps stay frozen in mixed bars."""
    from scorereader.grammar import solve_system_durations

    def _ev(x: float, dur: Fraction, sym_probs, voice: int = 1):
        h = {'symnet': sym_probs, 'hole': 0.25 if dur >= 2 else 0.0, 'hollow': dur >= 2, 'stems': []}
        st = {'x': x + 5, 'direction': 1, 'tails': 0, 'beam_only': False, 'marks': []}
        h['stems'] = [st]
        return {'x': x, 'length': dur, 'voice': voice, 'head': h, 'place': 4, 'stem_x': x + 5}

    sym_hollow = np.array([0.02, 0.98] + [0.0] * 17, dtype=np.float32)
    sym_filled = np.array([0.98, 0.02] + [0.0] * 17, dtype=np.float32)
    # Step 0 disagrees (1 vs 2) with overwhelming SymNet evidence for hollow 2; step 1 is empty due to rest on staff 1;
    # step 2 is a triplet (1/3) that must stay frozen.
    ev_a = _ev(100.0, Fraction(1), sym_hollow)
    ev_b = _ev(100.0, Fraction(2), sym_hollow)
    ev_c = _ev(150.0, Fraction(1), sym_filled)
    ev_trip = _ev(200.0, Fraction(1, 3), sym_filled)
    plans = {
        0: [[[ev_a], [ev_c], [ev_trip]]],
        1: [[[ev_b], [ev_trip]]],
    }
    rests = [{'staff': 1, 'x': 150.0, 'middle': 0.0, 'kind': 'other'}]
    bars = {0: [], 1: []}
    solve_system_durations(plans, bars, space=20.0, rests=rests, meter=None, is_first_system=True)
    assert ev_a['length'] == Fraction(2), f'partial step_groups did not resolve ev_a: {ev_a["length"]}'
    assert ev_trip['length'] == Fraction(1, 3), f'triplet duration was mutated: {ev_trip["length"]}'


def test_m4_worker2_regression_fixes() -> None:
    """Verify thick_fallback gating in layers._strokes, floating-block mate rescue in rests, and M3 _cuts range."""
    from scorereader import headnet
    from scorereader.layers import _strokes
    from scorereader.page import _cuts
    from scorereader.rests import neural_rest_candidates

    space = 20.0
    h, w = 160, 500
    # 1a. >= 8 slim stems (width=11 <= 0.62*20=12.4): thick_fallback is False, so width=15 stays non-slim.
    up_a = np.zeros((h, w), dtype=np.uint8)
    for k in range(8):
        x0 = 20 + k * 35
        up_a[20:90, x0:x0 + 11] = 1
    up_a[20:90, 320:335] = 1  # width=15 > 0.62*20=12.4
    strokes_a, _ = _strokes(up_a, up_a, up_a, space)
    by_x_a = sorted(strokes_a, key=lambda s: s['x'])
    assert len(by_x_a) == 9 and by_x_a[-1]['slim'] is False, f'slim_lim wrongly expanded with >=8 slim stems: {by_x_a[-1]}'

    # 1b. < 8 slim stems (2 slim + 8 width=14): thick_fallback is True and expands slim_lim so width=14 becomes slim.
    up_b = np.zeros((h, w), dtype=np.uint8)
    for k in range(2):
        x0 = 20 + k * 35
        up_b[20:90, x0:x0 + 11] = 1
    for k in range(8):
        x0 = 100 + k * 35
        up_b[20:90, x0:x0 + 14] = 1
    strokes_b, _ = _strokes(up_b, up_b, up_b, space)
    assert len(strokes_b) == 10 and all(s['slim'] for s in strokes_b), (
        f'thick_fallback failed to recover thick stems: {[s["slim"] for s in strokes_b]}')

    # 2. _cuts() keeps [0.5*gap, 0.9*gap] range so ink near 0.78*gap (below staff 0) is not forced above 0.70*gap.
    cut_img = np.full((340, 400), 255, dtype=np.uint8)
    staves_cut = []
    for y0 in (40, 220):
        st_lines = []
        for k in range(5):
            y = y0 + k * 20
            cut_img[y:y + 2, 40:360] = 0
            st_lines.append([(40.0, float(y)), (360.0, float(y))])
        staves_cut.append({'left': 40.0, 'right': 360.0, 'space': 20.0, 'lines': st_lines})
    # gap = 220 - 120 = 100; paint ink band across 170..195 (0.50..0.75 gap), leaving 196..210 (0.76..0.90 gap) clean.
    cut_img[170:196, 40:360] = 0
    cuts = _cuts(cut_img, staves_cut, [[0], [1]])
    assert cuts[0][1] > 76.0, f'_cuts failed to reach [0.5*gap, 0.9*gap] clean row: {cuts}'

    # 3. Floating block rest (hangs=False, sits=False) is rejected standalone and rescued only by high-confidence mate.
    if headnet.weights() is not None:
        r_h, r_w = 340, 500
        ink = np.zeros((r_h, r_w), dtype=np.uint8)
        rows0 = [40.0 + k * space for k in range(5)]
        rows1 = [200.0 + k * space for k in range(5)]
        # Floating rectangular block centered in space 1 of staff 0 (y=46..54: clears line 0=40 and line 1=60).
        ink[47:54, 295:323] = 1
        grey = np.where(ink > 0, np.uint8(0), np.uint8(255))
        lyr = {
            'grey': grey,
            'ink': ink,
            'bare': ink.copy(),
            'free': ink.copy(),
            'lines': np.zeros_like(ink),
            'space': space,
            'staves': [
                {'rows': rows0, 'x0': 50.0, 'x1': 450.0, 'space': space, 'thick': 2.0, 'system': 0, 'number': 0},
                {'rows': rows1, 'x0': 50.0, 'x1': 450.0, 'space': space, 'thick': 2.0, 'system': 0, 'number': 1},
            ],
        }
        solo = neural_rest_candidates(lyr, [100.0, 100.0], [], {0: [], 1: []}, [], threshold=0.35)
        assert solo == [], f'floating block rest accepted without mate: {solo}'
        mate = [{'staff': 1, 'x': 309.0, 'kind': 'block', 'length': Fraction(4), 'middle': -1.5, 'hangs': True, 'sits': False}]
        rescued = neural_rest_candidates(lyr, [100.0, 100.0], [], {0: [], 1: []}, mate, threshold=0.35)
        assert len(rescued) == 1 and rescued[0]['staff'] == 0 and rescued[0]['kind'] == 'block', (
            f'floating block rest not rescued by mate: {rescued}')


def test_m5_bounds_and_empty_crop_guards() -> None:
    """Verify word_rows x0>x1 prevention, ocr empty-crop guards, and letters.row_glyphs empty-crop guard."""
    from scorereader import letters, ocr, words

    space = 12.0
    bare = np.zeros((320, 600), dtype=np.uint8)
    # Create a high-stretch gap between staff 0 (x=150..400) and staff 1 (x=150..400),
    # placing a tall stretch inside [150, 400] and a staggered letter cluster strictly OUTSIDE [150, 400] (at x=480..560).
    for k in range(6):
        bare[80:115, 170 + k * 24:182 + k * 24] = 1
        bare[80:95, 170 + k * 24:182 + k * 24] = 1
    for k in range(6):
        bare[82:96, 460 + k * 14:469 + k * 14] = 1  # strictly right of x1=400
        bare[100:114, 40 + k * 14:49 + k * 14] = 1  # strictly left of x0=150
    layers = {
        'bare': bare,
        'ink': bare.copy(),
        'grey': np.where(bare > 0, np.uint8(0), np.uint8(255)),
        'space': space,
        'staves': [
            {'rows': [20.0 + i * space for i in range(5)], 'x0': 150.0, 'x1': 400.0, 'space': space, 'number': 0},
            {'rows': [180.0 + i * space for i in range(5)], 'x0': 150.0, 'x1': 400.0, 'space': space, 'number': 1},
        ],
    }
    rows = words.word_rows(layers)
    assert all(b['x1'] > b['x0'] and b['bottom'] > b['top'] for b in rows), f'invalid bounds in word_rows: {rows}'
    # Direct _staggered check with out-of-bounds letters must skip x1 <= x0.
    oob = [(480 + k * 12, 90, 8, 12) for k in range(6)]
    assert words._staggered(oob, space, 150, 400) == []

    # Empty-crop guards in ocr and letters must never raise cv2.error.
    empty_w = np.full((24, 0), 255, dtype=np.uint8)
    empty_h = np.full((0, 40), 255, dtype=np.uint8)
    assert ocr._no_held(empty_w, 5, 17).size == 0
    assert ocr._no_held(empty_h, 5, 17).size == 0
    assert ocr._no_held(np.full((24, 40), 255, dtype=np.uint8), 10, 10).shape == (24, 40)
    assert ocr._no_cross(empty_w, np.full((60, 0), 255, dtype=np.uint8), 10, 5, 17, space).size == 0
    out_d, dashes = ocr._no_dashes(empty_w, 5, 17, 100)
    assert out_d.size == 0 and dashes == []
    assert letters.row_glyphs(layers, {'top': 80, 'bottom': 95, 'x0': 400, 'x1': 350}) == []
    assert letters.row_glyphs(layers, {'top': 900, 'bottom': 910, 'x0': 150, 'x1': 350}) == []


def test_m5_word_rows_recovery_and_invariance() -> None:
    """Verify _split_stacked non-overlap, word_rows tall/cursive recovery, and word_bands bit-for-bit invariance."""
    from scorereader import words

    space = 20.0
    # 1. Single tall jittery band (10px baseline jitter) must NOT be split into overlapping duplicate bands.
    jitter_letters = []
    for k in range(12):
        y = 100 + (0 if k % 2 == 0 else 10)
        jitter_letters.append((120 + k * 25, y, 14, 24))
    tall_band = {'top': 100, 'bottom': 142, 'x0': 100, 'x1': 500}
    assert words._split_stacked(tall_band, jitter_letters, space) == [tall_band]

    # 2. Genuine two-verse stacked band (>= 1.15*space separation, non-overlapping) MUST split.
    stacked_letters = (
        [(120 + k * 24, 100, 12, 18) for k in range(6)]
        + [(120 + k * 24, 134, 12, 18) for k in range(6)]
    )
    stacked_band = {'top': 100, 'bottom': 158, 'x0': 100, 'x1': 500}
    split_out = words._split_stacked(stacked_band, stacked_letters, space)
    assert len(split_out) == 2 and split_out[1]['top'] >= split_out[0]['bottom'] - 0.25 * space

    # 3. Inter-staff gap with wide cursive connected CC (w=7*space) + tall handwritten CC (h=2.3*space):
    #    word_bands(staggered=False) stays empty/identical (zero impact on cut_stems), while word_rows recovers a few=True band.
    bare = np.zeros((380, 700), dtype=np.uint8)
    bare[235:260, 180:320] = 1  # wide cursive connected word: w=140 = 7.0*space, h=25 = 1.25*space
    bare[224:270, 350:370] = 1  # tall handwritten letter: w=20, h=46 = 2.3*space
    bare[110:190, 250:252] = 1  # stem extending toward gap
    layers = {
        'bare': bare,
        'ink': bare.copy(),
        'grey': np.where(bare > 0, np.uint8(0), np.uint8(255)),
        'space': space,
        'staves': [
            {'rows': [40.0 + i * space for i in range(5)], 'x0': 100.0, 'x1': 600.0, 'space': space, 'number': 0},
            {'rows': [300.0 + i * space for i in range(5)], 'x0': 100.0, 'x1': 600.0, 'space': space, 'number': 1},
        ],
    }
    assert words.word_bands(layers, staggered=False) == []
    rows = words.word_rows(layers)
    assert len(rows) == 1 and rows[0].get('few') is True and rows[0]['x0'] == 100 and rows[0]['x1'] == 600
    assert words.word_bands(layers, staggered=False) == []
    # Verify cut_stems using word_bands vs baseline (0 cuts).
    heads = [{'cy': 110.0, 'stems': [{'x': 251.0, 'direction': 'down', 'end': 190}]}]
    assert words.cut_stems(layers, heads, words.word_bands(layers)) == 0


def test_m5_ocr_sanity_stray_first_and_opened() -> None:
    """Verify _lyric_sane dynamic rejection, _stray_first lexical filter, and opened carryover realignment."""
    from scorereader import ocr

    # 1. Dynamic/tempo & consonant garbage rejected; real lyrics accepted.
    assert not ocr._lyric_sane([('pp', 10, 30, 80.0)], [{'text': 'pp', 'join': False}])
    assert not ocr._lyric_sane([('molto', 10, 50, 90.0), ('rit.', 55, 90, 90.0)],
                               [{'text': 'molto', 'join': False}, {'text': 'rit.', 'join': False}])
    assert not ocr._lyric_sane([('Vivace', 10, 60, 80.0), ('e', 65, 75, 80.0), ('leggiero', 80, 140, 80.0)],
                               [{'text': 'Vivace', 'join': False}, {'text': 'e', 'join': False}, {'text': 'leggiero', 'join': False}])
    assert not ocr._lyric_sane([('4d', 10, 30, 80.0), ('4', 35, 45, 80.0), ('d', 50, 60, 80.0)],
                               [{'text': '4d', 'join': False}, {'text': 'd', 'join': False}])
    assert ocr._lyric_sane([('A-', 10, 30, 60.0), ('men.', 32, 70, 60.0)],
                           [{'text': 'A', 'join': True}, {'text': 'men.', 'join': False}], min_chars=3)
    assert ocr._lyric_sane([('Lord', 10, 50, 50.0), ('have', 55, 95, 50.0), ('mer-cy', 100, 160, 50.0)],
                           [{'text': 'Lord', 'join': False}, {'text': 'have', 'join': False},
                            {'text': 'mer', 'join': True}, {'text': 'cy', 'join': False}])

    # 2. _stray_first rejects no-vowel stray ink even when sure >= 50 and next row < 80.
    stray = ([{'text': 'I,', 'join': False}, {'text': 'Nv;', 'join': False}, {'text': 'l', 'join': False}], 53.6)
    real = ([{'text': 'Lord', 'join': False}, {'text': 'Je', 'join': True}, {'text': 'sus', 'join': False},
             {'text': 'Christ', 'join': False}], 69.5)
    assert ocr._stray_first([stray, real]) is True
    assert ocr._stray_first([real, real]) is False

    # 3. Mocked read_rows verifying _stray_first clears row 0 and realigns `opened` carryover to surviving verse 1.
    layers = {
        'grey': np.full((320, 600), 255, dtype=np.uint8),
        'space': 20.0,
        'staves': [{'rows': [40.0 + i * 20.0 for i in range(5)], 'x0': 50.0, 'x1': 550.0, 'space': 20.0, 'number': 0}],
        'words': [
            {'top': 140, 'bottom': 160, 'x0': 80, 'x1': 520},
            {'top': 170, 'bottom': 192, 'x0': 80, 'x1': 520},
        ],
    }
    orig_avail, orig_line = ocr.available, ocr._line
    try:
        ocr.available = lambda: True

        def fake_line(crop, folder, name, files=None):
            if '_0_' in name:
                return [('I,', 50, 70, 54.0), ('Nv;', 80, 110, 54.0), ('l', 120, 130, 54.0)]
            return [('Lord', 50, 110, 72.0), ('glo-', 120, 190, 72.0)]

        ocr._line = fake_line
        carried_out: dict = {}
        syls = ocr.read_rows(layers, page=0, lex=None, before=carried_out)
        assert [s['text'] for s in syls if s.get('text')] == ['Lord', 'glo'], f'unexpected syls: {syls}'
        assert carried_out.get(0) == 'glo', f'opened carryover not realigned after _stray_first: {carried_out}'
        assert (0, 2) not in carried_out, f'stale (0, 2) carryover leaked: {carried_out}'
    finally:
        ocr.available = orig_avail
        ocr._line = orig_line


def test_m5_multiverse_stacking_and_recited_under() -> None:
    """Verify _is_stacked_verse guards, rubric verse-1 skip, recited empty-under recovery, and ison lyric stripping."""
    from scorereader.lyrics import _is_stacked_verse, set_under
    from scorereader.music import held

    staves = [
        _dummy_staff(0),
        {'rows': [360.0 + k * 20.0 for k in range(5)], 'x0': 100.0, 'x1': 1600.0, 'space': 20.0, 'number': 1},
    ]
    space = 20.0
    prev = {'top': 210, 'bottom': 230, 'x0': 100, 'x1': 1500}
    # Overlapping duplicate rejected.
    assert not _is_stacked_verse({'top': 218, 'bottom': 238, 'x0': 100, 'x1': 1500}, prev, staves, space,
                                 [{'text': 'Lord', 'join': False}])
    # Dynamic-only trailing band rejected.
    assert not _is_stacked_verse({'top': 240, 'bottom': 260, 'x0': 100, 'x1': 1500}, prev, staves, space,
                                 [{'text': 'molto', 'join': False}, {'text': 'rit.', 'join': False}])
    # Detached heading near next staff rejected.
    assert not _is_stacked_verse({'top': 310, 'bottom': 330, 'x0': 100, 'x1': 1500}, prev, staves, space,
                                 [{'text': 'Tone', 'join': False}, {'text': '4', 'join': False}])
    # Valid 3rd and 4th stacked verses accepted.
    v3 = {'top': 265, 'bottom': 285, 'x0': 100, 'x1': 1500}
    v4 = {'top': 292, 'bottom': 312, 'x0': 100, 'x1': 1500}
    assert _is_stacked_verse(v3, {'top': 238, 'bottom': 258, 'x0': 100, 'x1': 1500}, staves, space,
                             [{'text': 'Grant', 'join': False}, {'text': 'us', 'join': False}])
    assert _is_stacked_verse(v4, v3, staves, space,
                             [{'text': 'Now', 'join': False}, {'text': 'and', 'join': False}])

    # set_under: skip spoken rubric on verse 1, keep contiguous 1..N verse numbers, and recover recited empty-under.
    bands = [
        {'top': 205, 'bottom': 225, 'x0': 100, 'x1': 1500},  # band 0: spoken rubric -> skipped
        {'top': 232, 'bottom': 252, 'x0': 100, 'x1': 1500},  # band 1: recited phrase >3*space from note -> becomes verse 1
        {'top': 258, 'bottom': 278, 'x0': 100, 'x1': 1500},  # band 2: verse 2 aligned directly under notes
    ]
    base_notes = [
        {'staff': 0, 'x': 300.0, 'voice': 1, 'midi': 67, 'onset': Fraction(0), 'length': Fraction(2), 'step': 'G', 'alter': 0, 'octave': 4},
        {'staff': 0, 'x': 420.0, 'voice': 1, 'midi': 69, 'onset': Fraction(2), 'length': Fraction(2), 'step': 'A', 'alter': 0, 'octave': 4},
    ]
    notes = [dict(n) for n in base_notes]
    part_notes = [dict(n) for n in base_notes]
    result = {'layers': {'staves': staves[:1], 'words': bands, 'space': space}, 'notes': notes, 'part_notes': part_notes}
    syllables = [
        {'band': (0, 0), 'x0': 120.0, 'x1': 200.0, 'text': 'Deacon:', 'join': False},
        {'band': (0, 0), 'x0': 210.0, 'x1': 290.0, 'text': 'Wisdom.', 'join': False},
        {'band': (0, 1), 'x0': 510.0, 'x1': 570.0, 'text': 'Glo-ry', 'join': False},  # 90px = 4.5*space > UNDER=3.0*space
        {'band': (0, 1), 'x0': 580.0, 'x1': 610.0, 'text': 'to', 'join': False},
        {'band': (0, 1), 'x0': 620.0, 'x1': 660.0, 'text': 'God', 'join': False},
        {'band': (0, 2), 'x0': 290.0, 'x1': 315.0, 'text': 'Save', 'join': False},
        {'band': (0, 2), 'x0': 410.0, 'x1': 435.0, 'text': 'us', 'join': False},
    ]
    set_under(result, syllables, 0)
    assert notes[1].get('lyric') == 'Glo-ry to God', f'recited empty-under failed: {notes[1]}'
    assert notes[0].get('lyrics') == [(2, 'Save', 'single')] and notes[1].get('lyrics') == [(1, 'Glo-ry to God', 'single'), (2, 'us', 'single')]

    # music.held() unison copy must strip 'lyric', 'lyrics', and 'syllabic'.
    melody = [[{
        'x': 100.0, 'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67,
        'lyric': 'Lord', 'syllabic': 'single', 'lyrics': [(1, 'Lord', 'single')],
    }]]
    ison_bars = held(melody, [[{'x': 0.0, 'unison': True}]], lambda ev: None, space, {'unison': True})
    assert ison_bars == [[{'x': 100.0, 'onset': Fraction(0), 'length': Fraction(2), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4,
                           'midi': 67, 'tie_start': False, 'tie_stop': False, 'slur_start': False, 'slur_stop': False}]]


def test_m5_challenger_edge_case_remediation() -> None:
    """Verify narrow-tall crop resize floor, multi-system _stray_first+opened carryover, and dynamic/1-letter edge cases."""
    from scorereader import lyrics, ocr

    # 1. Narrow-tall (500, 3) crop in _enhance_crop and read_rows must clamp width >= 1 (no !dsize.empty()).
    narrow = np.full((500, 3), 200, dtype=np.uint8)
    assert ocr._enhance_crop(narrow, 40, 500.0, 'clahe').shape == (40, 1)
    assert ocr._enhance_crop(narrow, 40, 500.0, 'otsu').shape == (40, 1)
    narrow_layers = {
        'grey': np.full((600, 100), 255, dtype=np.uint8),
        'space': 0.5,
        'staves': [{'rows': [1.0, 2.0, 3.0, 4.0, 5.0], 'x0': 0.0, 'x1': 100.0, 'space': 0.5, 'number': 0}],
        'words': [{'top': 10, 'bottom': 500, 'x0': 0, 'x1': 1}],
    }
    orig_avail, orig_line, orig_pick = ocr.available, ocr._line, ocr._pick
    try:
        ocr.available = lambda: True
        ocr._line = lambda *a, **kw: []
        assert ocr.read_rows(narrow_layers) == []
    finally:
        ocr.available = orig_avail
        ocr._line = orig_line

    # 2. Multi-system same-voice _stray_first + opened carryover:
    #    System 1 stray row 0 ('Tr-') must not leak into System 2, and System 1 must not overwrite System 2's final `before`.
    ms_layers = {
        'grey': np.full((500, 600), 255, dtype=np.uint8),
        'space': 20.0,
        'staves': [
            {'rows': [40.0 + i * 20.0 for i in range(5)], 'x0': 50.0, 'x1': 550.0, 'space': 20.0, 'number': 0},
            {'rows': [240.0 + i * 20.0 for i in range(5)], 'x0': 50.0, 'x1': 550.0, 'space': 20.0, 'number': 0},
        ],
        'words': [
            {'top': 140, 'bottom': 160, 'x0': 80, 'x1': 520},
            {'top': 170, 'bottom': 192, 'x0': 80, 'x1': 520},
            {'top': 360, 'bottom': 382, 'x0': 80, 'x1': 520},
        ],
    }
    seen_carried: dict[int, object] = {}
    try:
        ocr.available = lambda: True

        def fake_ms_line(crop, folder, name, files=None):
            if '_0_' in name:
                return [('zz', 200, 240, 45.0), ('Tr-', 250, 290, 45.0)]
            if '_1_' in name:
                return [('Lord', 50, 110, 85.0), ('glo-', 120, 190, 85.0)]
            return [('ri-', 50, 110, 85.0), ('ous', 120, 190, 85.0)]

        def spy_pick(read, grey, band, known, mend=True, ways=None, more=()):
            seen_carried[band['top']] = band.get('carried')
            return orig_pick(read, grey, band, known, mend, ways, more)

        ocr._line = fake_ms_line
        ocr._pick = spy_pick
        carried_out: dict = {}
        syls = ocr.read_rows(ms_layers, page=0, lex=None, before=carried_out)
        assert seen_carried.get(360) == 'glo', f'System 2 received wrong carryover: {seen_carried}'
        assert carried_out == {0: ''}, f'System 1 overwrote System 2 end-of-page carryover: {carried_out}'
        assert [s['text'] for s in syls] == ['Lord', 'glo', 'ri', 'ous'], f'unexpected syls: {syls}'
    finally:
        ocr.available = orig_avail
        ocr._line = orig_line
        ocr._pick = orig_pick

    # 3. _is_dynamic_only accepts English hymn words ('From the grave', 'grave', 'a fine', 'ten') while rejecting dynamics,
    #    and _stray_first preserves high-confidence 1-letter lyric rows ('O', 'I', 'A').
    for phrase in (
        [{'text': 'From', 'join': False}, {'text': 'the', 'join': False}, {'text': 'grave', 'join': False}],
        [{'text': 'grave', 'join': False}],
        [{'text': 'a', 'join': False}, {'text': 'fine', 'join': False}],
        [{'text': 'ten', 'join': False}],
    ):
        assert not ocr._is_dynamic_only(phrase), f'false dynamic rejection: {phrase}'
        assert lyrics._is_stacked_verse({'top': 240, 'bottom': 260, 'x0': 100, 'x1': 500},
                                        {'top': 210, 'bottom': 230, 'x0': 100, 'x1': 500}, [], 20.0, phrase)
    for dyn in (
        [{'text': 'pp', 'join': False}],
        [{'text': 'cresc.', 'join': False}],
        [{'text': 'molto', 'join': False}, {'text': 'rit.', 'join': False}],
        [{'text': 'a', 'join': False}, {'text': 'tempo', 'join': False}],
        [{'text': 'Vivace', 'join': False}, {'text': 'e', 'join': False},
         {'text': 'leggiero', 'join': False}, {'text': 'possibile', 'join': False}],
    ):
        assert ocr._is_dynamic_only(dyn), f'dynamic marking missed: {dyn}'

    second_row = ([{'text': 'Praise', 'join': False}, {'text': 'the', 'join': False}, {'text': 'Lord', 'join': False}], 85.0)
    assert ocr._stray_first([([{'text': 'O', 'join': False}], 85.0), second_row]) is False
    assert ocr._stray_first([([{'text': 'I', 'join': False}], 75.0), second_row]) is False
    assert ocr._stray_first([([{'text': 'O~', 'join': False}], 85.0), second_row]) is True


def test_cli_abc_e2e_smoke() -> None:
    """Fast opaque-box CLI smoke hook for `read --abc` and `hymn --abc` (default and SCOREREADER_HEADNET=off)."""
    import subprocess
    import tempfile
    from fractions import Fraction
    from bench.drawn_check import draw as draw_check
    from bench.test_abc_roundtrip import assert_roundtrip, musicxml_to_parts, parse_abc

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        png_path = tmp_dir / 'drawn.png'
        cv2.imwrite(str(png_path), draw_check(space=20))
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        expected_durs = [Fraction(4), Fraction(9, 2), Fraction(1)]
        for cmd, name in (('read', 'Smoke 50%'), ('hymn', 'Smoke Hymn')):
            out_dir = tmp_dir / cmd
            proc = subprocess.run(
                [sys.executable, '-m', 'scorereader', cmd, str(png_path), '--out', str(out_dir), '--name', name, '--abc'],
                cwd=str(ROOT), capture_output=True, text=True, env=env, check=False,
            )
            assert proc.returncode == 0, f'CLI {cmd} --abc failed:\n{proc.stderr}\n{proc.stdout}'
            abc_file = out_dir / f'{name}.abc'
            xml_file = out_dir / f'{name}.musicxml'
            hj_file = out_dir / f'{name}.hymn.json'
            assert abc_file.exists() and xml_file.exists(), f'missing outputs for {cmd}'
            abc_text = abc_file.read_text(encoding='utf-8')
            parsed = parse_abc(abc_text, strict_meter=True, strict_note_durs=True)
            assert parsed['header']['T'] == name.replace('%', '\\%')
            assert len(parsed['voices']) == 2, f'{cmd}: expected 2 voices, got {list(parsed["voices"])}'
            for vid, vdata in parsed['voices'].items():
                got_durs = [b['duration'] for b in vdata['bars']]
                assert got_durs == expected_durs, f'{cmd} {vid}: bar durations {got_durs} != {expected_durs}'
            parts, _, _ = musicxml_to_parts(xml_file, hj_file if hj_file.exists() else None)
            assert_roundtrip(parts, parsed, title=name)


def test_cli_missing_or_invalid_pdf_exit2() -> None:
    """Missing/corrupt PDFs, out-of-range --page, and malformed --pages exit cleanly with code 2 and no traceback."""
    import subprocess
    import tempfile
    from PIL import Image
    from bench.drawn_check import draw as draw_check

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        corrupt_pdf = tmp_dir / 'corrupt.pdf'
        corrupt_pdf.write_bytes(b'%PDF-not-a-valid-file\n')
        valid_pdf = tmp_dir / 'onepage.pdf'
        Image.fromarray(draw_check(space=20)).convert('RGB').save(valid_pdf, 'PDF', resolution=300.0)
        missing_pdf = tmp_dir / 'missing.pdf'
        missing_png = tmp_dir / 'missing.png'
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')

        def run_cli(args: list[str]) -> subprocess.CompletedProcess:
            return subprocess.run(
                [sys.executable, '-m', 'scorereader', *args],
                cwd=str(ROOT), capture_output=True, text=True, env=env, check=False,
            )

        open_cases = [
            ['read', str(missing_pdf), '--out', str(tmp_dir / 'r_miss_pdf')],
            ['read', str(missing_pdf), '--out', str(tmp_dir / 'r_miss_pdf_abc'), '--abc'],
            ['hymn', str(missing_pdf), '--out', str(tmp_dir / 'h_miss_pdf')],
            ['hymn', str(missing_pdf), '--out', str(tmp_dir / 'h_miss_pdf_abc'), '--abc'],
            ['read', str(missing_png), '--out', str(tmp_dir / 'r_miss_png'), '--abc'],
            ['hymn', str(missing_png), '--out', str(tmp_dir / 'h_miss_png'), '--abc'],
            ['read', str(corrupt_pdf), '--out', str(tmp_dir / 'r_corrupt')],
            ['read', str(corrupt_pdf), '--out', str(tmp_dir / 'r_corrupt_abc'), '--abc'],
            ['hymn', str(corrupt_pdf), '--out', str(tmp_dir / 'h_corrupt')],
            ['hymn', str(corrupt_pdf), '--out', str(tmp_dir / 'h_corrupt_abc'), '--abc'],
            ['read', str(valid_pdf), '--page', '99', '--out', str(tmp_dir / 'r_p99')],
            ['read', str(valid_pdf), '--page', '99', '--out', str(tmp_dir / 'r_p99_abc'), '--abc'],
            ['hymn', str(valid_pdf), '--pages', '99', '--out', str(tmp_dir / 'h_p99'), '--abc'],
        ]
        for args in open_cases:
            proc = run_cli(args)
            assert proc.returncode == 2, f'{args}: expected exit 2, got {proc.returncode}\nstderr={proc.stderr}'
            assert 'Traceback' not in proc.stderr, f'{args}: unexpected traceback:\n{proc.stderr}'
            assert 'CalledProcessError' not in proc.stderr, f'{args}: unexpected CalledProcessError:\n{proc.stderr}'
            assert 'cannot open' in proc.stderr, f'{args}: missing clean error message:\n{proc.stderr}'

        arg_cases = [
            ['read', str(valid_pdf), '--page', '0', '--out', str(tmp_dir / 'r_p0'), '--abc'],
            ['hymn', str(valid_pdf), '--pages', 'bad', '--out', str(tmp_dir / 'h_bad'), '--abc'],
            ['hymn', str(valid_pdf), '--pages', '5-2', '--out', str(tmp_dir / 'h_rev'), '--abc'],
            ['hymn', str(valid_pdf), '--pages', '0', '--out', str(tmp_dir / 'h_zero'), '--abc'],
            ['hymn', str(valid_pdf), '--pages', '', '--out', str(tmp_dir / 'h_empty'), '--abc'],
        ]
        for args in arg_cases:
            proc = run_cli(args)
            assert proc.returncode == 2, f'{args}: expected exit 2, got {proc.returncode}\nstderr={proc.stderr}'
            assert 'Traceback' not in proc.stderr, f'{args}: unexpected traceback:\n{proc.stderr}'
            assert 'ValueError' not in proc.stderr, f'{args}: unexpected ValueError:\n{proc.stderr}'


def test_m6_adversarial_fixes() -> None:
    """Regression tests for Tier 5 fixes: multi-voice _page_ties, read_page tie sync, flat_paper guard, ABC clef/dur/name."""
    from PIL import Image, ImageDraw, ImageFont
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import assert_roundtrip, parse_abc, verify_with_music21, verify_with_verovio

    # 1a. Multi-voice _page_ties: end-of-hymn dangling tie cleared, cross-page valid tie preserved, wrong-voice match cleared.
    v1_tie = {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4,
              'midi': 62, 'tie_start': True, 'tie_stop': False}
    v2_restrike = {'onset': Fraction(2), 'length': Fraction(2), 'voice': 2, 'step': 'D', 'alter': 0, 'octave': 4,
                   'midi': 62, 'tie_start': False, 'tie_stop': False}
    end_parts, _ = join_pages([{'parts': [[{'notes': [dict(v1_tie), dict(v2_restrike)], 'clef': 'G', 'key': 0}]]}])
    assert end_parts[0][0]['notes'][0]['tie_start'] is False, 'end-of-hymn voice 1 tie_start was not cleared'

    v1_cont = {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4,
               'midi': 62, 'tie_start': False, 'tie_stop': True}
    cross_parts, _ = join_pages([
        {'parts': [[{'notes': [dict(v1_tie), dict(v2_restrike)], 'clef': 'G', 'key': 0}]]},
        {'parts': [[{'notes': [dict(v1_cont)], 'clef': 'G', 'key': 0}]]},
    ])
    assert cross_parts[0][0]['notes'][0]['tie_start'] is True and cross_parts[0][1]['notes'][0]['tie_stop'] is True

    v1_no_stop = dict(v1_cont, tie_stop=False)
    v2_wrong_stop = {'onset': Fraction(0), 'length': Fraction(4), 'voice': 2, 'step': 'D', 'alter': 0, 'octave': 4,
                     'midi': 62, 'tie_start': False, 'tie_stop': True}
    mismatch_voice_parts, _ = join_pages([
        {'parts': [[{'notes': [dict(v1_tie)], 'clef': 'G', 'key': 0}]]},
        {'parts': [[{'notes': [v1_no_stop, v2_wrong_stop], 'clef': 'G', 'key': 0}]]},
    ])
    assert mismatch_voice_parts[0][0]['notes'][0]['tie_start'] is False, 'cross-voice false match kept tie_start'
    assert mismatch_voice_parts[0][1]['notes'][1]['tie_stop'] is False, 'cross-voice false match kept tie_stop'

    # 1b. Rendered 2-system read_page() cross-system F#4 -> F4 mismatch (both direct and with all-rest boundary bar):
    #     parts, part_notes, and notes must stay 100% in sync (zero desync).
    music_font = Path('/usr/share/fonts/noto/NotoMusic-Regular.ttf')
    assert music_font.exists(), 'required NotoMusic font missing'
    for with_rest_bar in (False, True):
        sp = 24
        w, h = 1500, 760
        img = np.full((h, w), 255, np.uint8)
        x0, x1 = 140, 1360
        for y_top in (140, 440):
            rows = [y_top + k * sp for k in range(5)]
            for y in rows:
                cv2.line(img, (x0, y), (x1, y), 0, 2)
            cv2.line(img, (x0, rows[0]), (x0, rows[4]), 0, 3)
            cv2.line(img, (x1, rows[0]), (x1, rows[4]), 0, 3)
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        f_music = ImageFont.truetype(str(music_font), int(4.0 * sp))
        for y_top in (140, 440):
            draw.text((x0 + int(1.6 * sp), y_top + 2 * sp - int(0.1 * sp)), '\U0001D11E', font=f_music, fill=0, anchor='mm')
        f4_y0 = 140 + int(3.5 * sp)
        fx0 = x1 - int(5.0 * sp)
        img = np.array(pil)
        sh_x = fx0 - int(2.2 * sp)
        cv2.line(img, (sh_x - 5, f4_y0 - int(1.2 * sp)), (sh_x - 5, f4_y0 + int(1.3 * sp)), 0, 2)
        cv2.line(img, (sh_x + 5, f4_y0 - int(1.3 * sp)), (sh_x + 5, f4_y0 + int(1.2 * sp)), 0, 2)
        cv2.line(img, (sh_x - 10, f4_y0 - int(0.35 * sp)), (sh_x + 10, f4_y0 - int(0.50 * sp)), 0, 4)
        cv2.line(img, (sh_x - 10, f4_y0 + int(0.50 * sp)), (sh_x + 10, f4_y0 + int(0.35 * sp)), 0, 4)

        def _put_whole(x: int, y: int) -> None:
            cv2.ellipse(img, (x, y), (int(0.70 * sp), int(0.46 * sp)), -15, 0, 360, 0, -1, cv2.LINE_AA)
            cv2.ellipse(img, (x, y), (int(0.42 * sp), int(0.22 * sp)), -15, 0, 360, 255, -1, cv2.LINE_AA)

        def _put_half(x: int, y: int) -> None:
            cv2.ellipse(img, (x, y), (int(0.65 * sp), int(0.45 * sp)), -20, 0, 360, 0, -1, cv2.LINE_AA)
            cv2.ellipse(img, (x, y), (int(0.42 * sp), int(0.22 * sp)), -20, 0, 360, 255, -1, cv2.LINE_AA)
            cv2.line(img, (x + int(0.58 * sp), y), (x + int(0.58 * sp), y - int(3.2 * sp)), 0, 3)

        _put_half(x0 + int(10.0 * sp), 140 + 3 * sp)
        _put_half(fx0, f4_y0)
        pts_out = np.array(
            [[int(fx0 + 20 + t * (x1 - 4 - (fx0 + 20))), int(f4_y0 + 18 + 6 * np.sin(np.pi * t * 0.5))]
             for t in np.linspace(0, 1, 40)],
            np.int32,
        )
        cv2.polylines(img, [pts_out], False, 0, 2, cv2.LINE_AA)

        f4_y1 = 440 + int(3.5 * sp)
        if with_rest_bar:
            wrest_x = x0 + int(6.5 * sp)
            cv2.rectangle(img, (wrest_x - int(0.6 * sp), 440 + sp),
                          (wrest_x + int(0.6 * sp), 440 + sp + int(0.48 * sp)), 0, -1)
            bar_s1 = x0 + int(11.0 * sp)
            cv2.line(img, (bar_s1, 440), (bar_s1, 440 + 4 * sp), 0, 3)
            fx1 = x0 + int(15.5 * sp)
            bow_left = bar_s1 + 6
        else:
            fx1 = x0 + int(7.0 * sp)
            bow_left = x0 + int(3.5 * sp)
        _put_whole(fx1, f4_y1)
        pts_in = np.array(
            [[int(bow_left + t * (fx1 - 22 - bow_left)), int(f4_y1 + 18 + 6 * np.sin(np.pi * (0.5 + 0.5 * t)))]
             for t in np.linspace(0, 1, 40)],
            np.int32,
        )
        cv2.polylines(img, [pts_in], False, 0, 2, cv2.LINE_AA)

        staves = find_staves(img)
        systems = find_systems(img, staves)
        page, places = clean_page(img, staves, systems)
        res = read_page(page, places)
        assert len(res['ties']) == 1, f'with_rest_bar={with_rest_bar}: expected 1 detected break tie, got {res["ties"]}'
        part_sigs = [(n['step'], n['alter'], n['tie_start'], n['tie_stop'])
                     for bar in res['parts'][0] for n in bar['notes'] if not n.get('rest')]
        pn_sigs = [(n['step'], n['alter'], n['tie_start'], n['tie_stop']) for n in res['part_notes']]
        n_sigs = [(n['step'], n['alter'], n['tie_start'], n['tie_stop']) for n in res['notes']]
        expected_sigs = (
            [('G', 0, False, False), ('F', 1, False, False), ('F', 0, False, False)]
            if with_rest_bar
            else [('G', 0, False, False), ('F', 1, True, False), ('F', 1, False, True)]
        )
        assert part_sigs == expected_sigs, (
            f'with_rest_bar={with_rest_bar}: unexpected part_sigs {part_sigs}')
        assert pn_sigs == part_sigs and n_sigs == part_sigs, (
            f'with_rest_bar={with_rest_bar}: desync parts={part_sigs} part_notes={pn_sigs} notes={n_sigs}')

    # 2. flat_paper tiny / 1px image guard
    for shape in ((3, 3), (4, 4), (1, 1000), (1000, 3), (0, 10)):
        tiny = np.full(shape, 200, dtype=np.uint8)
        out = flat_paper(tiny)
        assert out.shape == shape, f'flat_paper bad shape for {shape}: {out.shape}'

    # 3. Bass-clef inline key change emits [K:D clef=bass], preserving F clef in Verovio + music21 + roundtrip.
    bass_parts = [[
        {'clef': 'F', 'key': 0, 'time': (4, 4, None), 'notes': [
            {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 3, 'midi': 48},
        ]},
        {'clef': 'F', 'key': 2, 'time': (4, 4, None), 'notes': [
            {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'F', 'alter': 1, 'octave': 3, 'midi': 54},
        ]},
    ]]
    bass_abc = to_abc(bass_parts, title='Bass Key Change')
    assert '[K:D clef=bass]' in bass_abc, f'missing combined [K:D clef=bass] in:\n{bass_abc}'
    bass_parsed = parse_abc(bass_abc, strict_meter=True, strict_note_durs=True)
    assert_roundtrip(bass_parts, bass_parsed, title='Bass Key Change')
    verify_with_verovio(bass_abc, bass_parsed)
    verify_with_music21(bass_abc, bass_parsed)
    try:
        import verovio  # type: ignore
    except ImportError:
        verovio = None
    if verovio is not None:
        from bench.test_abc_roundtrip import _get_verovio_tk, project_single_voice_abc
        tk = _get_verovio_tk()
        assert tk is not None and tk.loadData(project_single_voice_abc(bass_abc, 'P1', for_verovio=True))
        mei_root = ET.fromstring(tk.getMEI())
        ns = {'m': 'http://www.music-encoding.org/ns/mei'}
        clefs_mei = [(c.get('shape'), c.get('line')) for c in mei_root.findall('.//m:clef', ns)]
        assert clefs_mei == [('F', '4'), ('F', '4')], f'Verovio reset bass clef on key change: {clefs_mei}'

    # 4. Overlapping 6-beat (D6) and 8-beat (D8) notes in M:4/2
    overlap_68_parts = [[
        {'clef': 'G', 'key': 0, 'time': (4, 2, None), 'notes': [
            {'onset': Fraction(0), 'length': Fraction(3), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 4, 'midi': 60},
            {'onset': Fraction(2), 'length': Fraction(6), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 4, 'midi': 62},
        ]},
        {'clef': 'G', 'key': 0, 'time': (4, 2, None), 'notes': [
            {'onset': Fraction(0), 'length': Fraction(8), 'voice': 1, 'step': 'E', 'alter': 0, 'octave': 4, 'midi': 64},
        ]},
    ]]
    abc_68 = to_abc(overlap_68_parts, title='Overlap 6 and 8')
    assert 'D6' in abc_68 and 'E8' in abc_68, f'expected D6 and E8 in:\n{abc_68}'
    parsed_68 = parse_abc(abc_68, strict_meter=True, strict_note_durs=True)
    assert_roundtrip(overlap_68_parts, parsed_68, title='Overlap 6 and 8')
    verify_with_verovio(abc_68, parsed_68)
    verify_with_music21(abc_68, parsed_68)

    # 5. Multiline part name collapsed cleanly in V: header
    multiline_abc = to_abc(
        [[{'clef': 'G', 'key': 0, 'time': (4, 4, None), 'notes': [
            {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'C', 'alter': 0, 'octave': 4, 'midi': 60},
        ]}]],
        title='Multiline Name',
        names={0: 'Soprano\nAlto'},
    )
    assert 'name="Soprano Alto"' in multiline_abc, f'multiline name not collapsed:\n{multiline_abc}'
    parse_abc(multiline_abc, strict_meter=True, strict_note_durs=True)


def test_m6_ocr_multiverse_carryover() -> None:
    """Verify rejected empty bands preserve opened[vkey] (2A) and _stray_first re-picks promoted Verse 2+ (2B)."""
    from scorereader import ocr

    lex = {
        'glorious': 10, 'beautiful': 10, 'praise': 10, 'lord': 10,
        'the': 10, 'save': 10, 'us': 10, 'now': 10,
    }
    orig_avail, orig_line = ocr.available, ocr._line
    try:
        ocr.available = lambda: True

        # Probe 2A: rejected empty band (row == []) between System 0 and System 1 Verse 1 must NOT wipe opened[0].
        layers_2a = {
            'grey': np.full((520, 600), 255, dtype=np.uint8),
            'space': 20.0,
            'staves': [
                {'rows': [40.0 + i * 20.0 for i in range(5)], 'x0': 50.0, 'x1': 550.0, 'space': 20.0, 'number': 0},
                {'rows': [260.0 + i * 20.0 for i in range(5)], 'x0': 50.0, 'x1': 550.0, 'space': 20.0, 'number': 0},
            ],
            'words': [
                {'top': 140, 'bottom': 162, 'x0': 80, 'x1': 520},   # band 0: sys 0 V1 ('lord beau-')
                {'top': 360, 'bottom': 380, 'x0': 80, 'x1': 520},   # band 1: sys 1 rejected junk ('zzq' -> row == [])
                {'top': 390, 'bottom': 412, 'x0': 80, 'x1': 520},   # band 2: sys 1 real V1 ('xful praise' / 'tiful praise')
            ],
        }

        def fake_line_2a(crop, folder, name, files=None):
            parts = name.split('_')
            b_idx, sz = int(parts[1]), int(parts[2])
            if b_idx == 0:
                return [('lord', 120, 180, 90.0), ('beau-', 260, 340, 90.0)]
            if b_idx == 1:
                return [('zzq', 120, 160, 25.0)]
            if sz == ocr.HIGH:
                return [('xful', 120, 180, 50.0), ('praise', 260, 360, 90.0)]
            return [('tiful', 120, 180, 55.0), ('praise', 260, 360, 60.0)]

        ocr._line = fake_line_2a
        syls_2a = ocr.read_rows(layers_2a, page=0, lex=lex, before={})
        texts_2a = [(s['band'][1], s['text']) for s in syls_2a]
        assert texts_2a == [(0, 'lord'), (0, 'beau'), (2, 'tiful'), (2, 'praise')], (
            f'Probe 2A failed (rejected band wiped opened[vkey]): {texts_2a}')

        # Probe 2B: _stray_first drops row 0 on System 1 -> BOTH promoted Verse 1 and promoted Verse 2 keep MEND_BEFORE.
        layers_2b = {
            'grey': np.full((600, 600), 255, dtype=np.uint8),
            'space': 20.0,
            'staves': [
                {'rows': [40.0 + i * 20.0 for i in range(5)], 'x0': 50.0, 'x1': 550.0, 'space': 20.0, 'number': 0},
                {'rows': [260.0 + i * 20.0 for i in range(5)], 'x0': 50.0, 'x1': 550.0, 'space': 20.0, 'number': 0},
            ],
            'words': [
                {'top': 140, 'bottom': 162, 'x0': 80, 'x1': 520},   # band 0: sys 0 V1 ('lord beau-')
                {'top': 170, 'bottom': 192, 'x0': 80, 'x1': 520},   # band 1: sys 0 V2 ('save glo-')
                {'top': 360, 'bottom': 380, 'x0': 80, 'x1': 520},   # band 2: sys 1 stray row 0 ('Tr- x')
                {'top': 390, 'bottom': 412, 'x0': 80, 'x1': 520},   # band 3: sys 1 V1 ('xful praise' -> 'tiful')
                {'top': 420, 'bottom': 442, 'x0': 80, 'x1': 520},   # band 4: sys 1 V2 ('xous praise' -> 'rious')
            ],
        }

        def fake_line_2b(crop, folder, name, files=None):
            parts = name.split('_')
            b_idx, sz = int(parts[1]), int(parts[2])
            if b_idx == 0:
                return [('lord', 120, 180, 90.0), ('beau-', 260, 340, 90.0)]
            if b_idx == 1:
                return [('save', 120, 180, 90.0), ('glo-', 260, 340, 90.0)]
            if b_idx == 2:
                return [('Tr-', 120, 160, 45.0), ('x', 260, 290, 45.0)]
            if b_idx == 3:
                if sz == ocr.HIGH:
                    return [('xful', 120, 180, 50.0), ('praise', 260, 360, 90.0)]
                return [('tiful', 120, 180, 55.0), ('praise', 260, 360, 60.0)]
            if sz == ocr.HIGH:
                return [('xous', 120, 180, 50.0), ('praise', 260, 360, 90.0)]
            return [('rious', 120, 180, 55.0), ('praise', 260, 360, 60.0)]

        ocr._line = fake_line_2b
        carried_2b: dict = {}
        syls_2b = ocr.read_rows(layers_2b, page=0, lex=lex, before=carried_2b)
        texts_2b = [(s['band'][1], s['text']) for s in syls_2b]
        assert texts_2b == [
            (0, 'lord'), (0, 'beau'),
            (1, 'save'), (1, 'glo'),
            (3, 'tiful'), (3, 'praise'),
            (4, 'rious'), (4, 'praise'),
        ], f'Probe 2B failed (promoted Verse 2+ lost MEND_BEFORE): {texts_2b}'
        assert carried_2b == {0: '', (0, 2): ''}, f'unexpected carried_2b: {carried_2b}'
    finally:
        ocr.available = orig_avail
        ocr._line = orig_line


def test_r6_offline_lexicon_and_nocross() -> None:
    """Milestone R6.1: bundled offline lexicon, CLI --words off, upgraded _no_cross, and lexicon-branch sanity."""
    from scorereader import cli, lyrics, ocr

    # 1. Bundled offline gzipped lexicon loads cleanly and supports CLI defaults / --words off.
    lex = lyrics.default_words()
    assert lex is not None and len(lex) >= 40000, f'expected bundled lexicon >=40k words, got {len(lex) if lex else 0}'
    assert lex['the'] >= 2000 and lex['mercy'] >= 500 and ('mer', 'cy') in lex.parts and ('have', 'mercy') in lex.pairs
    assert cli.word_list(None, ocr=True) is lex
    assert cli.word_list('off', ocr=True) is None
    assert cli.word_list('none', ocr=True) is None
    assert cli.word_list(None, ocr=False) is None

    # 2. _no_cross removes top-rim intruding arc, full-height tilted barline, and left brace while keeping letters.
    space = 24.0
    around = np.full((180, 260), 255, dtype=np.uint8)
    down, crop_h = 48, 84
    top, bottom = 18.0, 62.0  # inside crop -> [66, 110] in around
    # Full-height curved system brace on far left (x=10..15)
    for y in range(180):
        cx = 12 + int(round(2.0 * np.sin(y / 30.0)))
        around[y, cx:cx + 3] = 0
    # Slightly tilted full-height barline (drifts 3 px from top to bottom)
    for y in range(180):
        cx = 160 + int(round(3.0 * y / 180.0))
        around[y, cx:cx + 2] = 0
    # Top-rim slur fragment sticking down from y=0..58 (strictly above first=66)
    around[0:58, 95:125] = 0
    # Synthetic letter block strictly inside letter band (y=75..105, x=55..80)
    around[75:105, 55:80] = 0
    crop = around[down:down + crop_h].copy()
    cleaned = ocr._no_cross(crop, around, down, top, bottom, space)
    assert cleaned is not crop
    assert (cleaned[:, 8:20] == 255).all(), 'left system brace was not erased'
    assert (cleaned[:, 156:168] == 255).all(), 'tilted full-height barline was not erased'
    assert (cleaned[0:12, 95:125] == 255).all(), 'top-rim slur fragment was not erased'
    assert (cleaned[27:57, 55:80] == 0).all(), 'letter block inside band was damaged'

    # 3. _text_row with lexicon rejects stem/barline garbage and dynamic-only rows, and penalizes stray 'l'.
    known = ocr._known(lex)
    grey = np.full((120, 400), 255, dtype=np.uint8)
    band = {'top': 40.0, 'bottom': 70.0, 'x0': 20.0, 'x1': 380.0}
    garbage = [("I'", 30.0, 45.0, 88.0), ('I3', 60.0, 75.0, 72.0), ('I', 90.0, 100.0, 91.0),
               ("l\\", 120.0, 135.0, 65.0), ('I', 160.0, 170.0, 90.0)]
    g_row, g_fit, _ = ocr._text_row(garbage, grey, band, known, mend=True)
    assert g_row == [] and g_fit < 0, f'expected stem/barline garbage rejected, got {g_row} ({g_fit})'
    dyn_row, dyn_fit, _ = ocr._text_row([('pp', 30.0, 60.0, 92.0), ('cresc.', 70.0, 130.0, 91.0)], grey, band, known, mend=True)
    assert dyn_row == [] and dyn_fit < 0, f'expected dynamic-only row rejected, got {dyn_row}'
    clean_words = [('They', 40.0, 90.0, 90.0), ('asked', 100.0, 160.0, 90.0), ('life', 170.0, 220.0, 90.0)]
    noisy_words = [('l', 20.0, 28.0, 85.0)] + clean_words
    _, fit_clean, _ = ocr._text_row(clean_words, grey, band, known, mend=True)
    _, fit_noisy, _ = ocr._text_row(noisy_words, grey, band, known, mend=True)
    assert fit_clean > fit_noisy, f'expected clean row ({fit_clean}) > stray-l row ({fit_noisy})'

    # 4. _pick without lexicon allows _no_cross to beat barline-polluted raw reading when confidence jumps.
    def fake_read(size: int):
        if size > 0:
            return [('|', 20.0, 25.0, 70.0), ('To', 40.0, 70.0, 75.0), ('day', 90.0, 130.0, 76.0)]
        return [('To', 40.0, 70.0, 92.0), ('day', 90.0, 130.0, 94.0)]
    picked = ocr._pick(fake_read, grey, band, {}, mend=False, ways=None, more=(-40,))
    assert [s['text'] for s in picked] == ['To', 'day'], f'expected _no_cross to win without lex, got {picked}'


def test_r6_tie_lens_chord_and_cross_page_alter() -> None:
    """Milestone R6.3A: _in_line tie lens with tapering ends, homophonic whole-chord tie propagation, and cross-page alter."""
    from scorereader import music, ties

    # 1. _in_line accepts a clear +4px tie lens with +1px tapering ends, and rejects a uniformly thick staff line.
    sp = 20.0
    ink = np.zeros((160, 420), dtype=np.uint8)
    rows = [40.0 + k * sp for k in range(5)]
    for r in rows:
        ink[int(r) - 2:int(r) + 3, 20:400] = 1  # 5px staff lines
    # Tie lens on line[4] (y=120) between x=110 and x=310: +1px tapering ends, +4px middle lens (x=155..265).
    ink[123:124, 110:310] = 1
    ink[123:127, 155:265] = 1
    layers = {'ink': ink, 'staves': [{'rows': rows, 'thick': 5.0}]}
    one = {'staff': 0, 'x0': 80, 'x1': 108, 'cy': 110.0, 'stems': []}
    two = {'staff': 0, 'x0': 312, 'x1': 336, 'cy': 110.0, 'stems': [{'direction': 'down'}]}
    assert ties._in_line(layers, one, two, sp) is True, 'expected _in_line to detect +4px tie lens with +1px tapering ends'
    # Uniformly fat line (no bulge relative to outside/beside) must still be rejected.
    ink_flat = ink.copy()
    ink_flat[123:126, 20:400] = 1
    assert ties._in_line({'ink': ink_flat, 'staves': [{'rows': rows, 'thick': 5.0}]}, one, two, sp) is False

    # 2. Homophonic whole-note chord tie propagation (with and without intervening head).
    h1a = {'staff': 0, 'cx': 100.0, 'x0': 86, 'x1': 114, 'place': -3.0, 'hollow': True, 'stems': [], 'tie_start': True}
    h1b = {'staff': 0, 'cx': 102.0, 'x0': 88, 'x1': 116, 'place': -1.0, 'hollow': True, 'stems': []}
    h2a = {'staff': 0, 'cx': 320.0, 'x0': 308, 'x1': 332, 'place': -3.0, 'hollow': False, 'stems': [{'direction': 'down'}], 'tie_stop': True}
    h2b = {'staff': 0, 'cx': 321.0, 'x0': 309, 'x1': 333, 'place': -1.0, 'hollow': False, 'stems': [{'direction': 'up'}]}
    found = [(h1a, h2a)]
    ties._propagate_chord_ties(found, [h1a, h1b, h2a, h2b], sp)
    assert len(found) == 2 and h1b.get('tie_start') and h2b.get('tie_stop'), 'chord tie did not propagate to partner whole note'

    # Intervening note blocks propagation.
    h1b2 = {'staff': 0, 'cx': 102.0, 'x0': 88, 'x1': 116, 'place': -1.0, 'hollow': True, 'stems': []}
    h2b2 = {'staff': 0, 'cx': 321.0, 'x0': 309, 'x1': 333, 'place': -1.0, 'hollow': False, 'stems': [{'direction': 'up'}]}
    mid = {'staff': 0, 'cx': 210.0, 'x0': 200, 'x1': 220, 'place': 0.0, 'hollow': False, 'stems': [{'direction': 'up'}]}
    found2 = [(h1a, h2a)]
    ties._propagate_chord_ties(found2, [h1a, h1b2, mid, h2a, h2b2], sp)
    assert len(found2) == 1 and not h1b2.get('tie_start'), 'intervening note failed to block chord-tie propagation'

    # 3. build_staff carries tied_alter from cross-page/cross-system tie_stop unless an explicit accidental overrides it.
    staff = {'rows': rows, 'space': sp, 'x0': 20, 'x1': 400}
    ev_tied = {'x': 100.0, 'place': -3, 'voice': 1, 'length': Fraction(2),
               'head': {'tie_stop': True, 'tied_alter': 1, 'sign': None}}
    ev_explicit = {'x': 100.0, 'place': -3, 'voice': 1, 'length': Fraction(2),
                   'head': {'tie_stop': True, 'tied_alter': 1, 'sign': 0}}
    b1 = music.build_staff(staff, [], [], 'G', 0, sp, [[[ev_tied]]])
    b2 = music.build_staff(staff, [], [], 'G', 0, sp, [[[ev_explicit]]])
    assert b1[0][0]['alter'] == 1 and b1[0][0]['midi'] == 66, f'expected tied F#4 (66), got {b1[0][0]}'
    assert b2[0][0]['alter'] == 0 and b2[0][0]['midi'] == 65, f'expected explicit natural F4 (65), got {b2[0][0]}'


def test_r6_barline_cell_crease_and_chord_fixes() -> None:
    """Milestone R6.3B: page-crease rejection, key-vote miss guard, hollow flag-loop guard, and octave stacking."""
    from scorereader import music, starts, symbols

    # 1. _is_page_crease rejects continuous thin vertical fold lines past system top/bottom, keeping real dashed barlines.
    sp = 20.0
    grey = np.full((500, 400), 255, dtype=np.uint8)
    ink = np.zeros((500, 400), dtype=np.uint8)
    staves = [
        {'system': 0, 'number': 0, 'rows': [160.0 + k * sp for k in range(5)], 'x0': 20, 'x1': 380, 'space': sp},
        {'system': 0, 'number': 1, 'rows': [290.0 + k * sp for k in range(5)], 'x0': 20, 'x1': 380, 'space': sp},
    ]
    # Real dashed barline at x=120 inside system [160..370] only.
    for y in range(160, 370, 10):
        grey[y:y + 5, 119:122] = 10
        ink[y:y + 5, 119:122] = 1
    # Continuous pale vertical scan crease at x=260 spanning page margins [20..480].
    grey[20:480, 259:261] = 160
    ink[160:370, 259:261] = 1
    layers = {'grey': grey, 'ink': ink, 'staves': staves, 'space': sp}
    assert symbols._is_page_crease(layers, staves, staves[0], 120, sp) is False
    assert symbols._is_page_crease(layers, staves, staves[0], 260, sp) is True

    # 2. vote_key does not let a high-miss (miss > 0.75) false key candidate overrule key=0 in a tie vote.
    rows = [
        {'clef': 'G', 'key': 0, 'key_clef': None, 'miss': 0.0, 'weak': False},
        {'clef': 'F', 'key': -1, 'key_clef': 'F', 'miss': 1.12, 'weak': False},
    ]
    assert starts.vote_key(rows) == 0, f'expected key=0 on high-miss tie, got {starts.vote_key(rows)}'
    rows_real = [
        {'clef': 'G', 'key': 0, 'key_clef': None, 'miss': 0.0, 'weak': False},
        {'clef': 'F', 'key': -1, 'key_clef': 'F', 'miss': 0.25, 'weak': False},
    ]
    assert starts.vote_key(rows_real) == -1, 'real low-miss key signature should still break tie'

    # 3. without_flag_loops never drops a hollow head stacked above another hollow head (whole/half chords).
    h_low = {'staff': 0, 'cx': 100.0, 'cy': 200.0, 'hollow': True, 'tails': {'up': 1},
             'stems': [{'direction': 'up', 'x': 110.0, 'end': 170.0}]}
    h_high = {'staff': 0, 'cx': 101.0, 'cy': 180.0, 'hollow': True, 'tails': {'up': 1},
              'stems': [{'direction': 'up', 'x': 110.0, 'end': 170.0}]}
    kept = symbols.without_flag_loops([h_low, h_high], sp)
    assert len(kept) == 2, f'stacked hollow heads must not be dropped as flag loops, got {len(kept)}'

    # 4. staff_columns groups same-voice wide-interval octaves offset by 0.68*space into one column.
    staff = {'rows': [100.0 + k * sp for k in range(5)], 'space': sp, 'x0': 20, 'x1': 400}
    g2 = {'cx': 200.0, 'x0': 188, 'x1': 212, 'place': -4.0, 'hollow': False, 'tails': {'down': 0},
          'stems': [{'direction': 'down', 'x': 188.0}]}
    g3 = {'cx': 213.6, 'x0': 202, 'x1': 226, 'place': 3.0, 'hollow': False, 'tails': {'down': 0},
          'stems': [{'direction': 'down', 'x': 202.0}]}
    cols = music.staff_columns(staff, [g2, g3], [], sp)
    assert len(cols) == 1 and len(cols[0]) == 1 and len(cols[0][0]) == 2, f'expected octave in 1 column, got {cols}'


def test_r6_barline_ocr_cue_and_polyphonic_lyrics() -> None:
    """Milestone R6.5A: barline OCR filtering, pair-disambiguated splits, apostrophe protection, and cue filtering."""
    from scorereader import lyrics, ocr

    lex = lyrics.default_words()
    known = ocr._known(lex)

    # 1. _system_bar_xs detects both solid and dashed system-spanning barlines and rejects isolated ink.
    sp = 20.0
    grey = np.full((340, 420), 255, dtype=np.uint8)
    upper = {'rows': [40.0 + k * sp for k in range(5)], 'x0': 30.0, 'x1': 390.0, 'space': sp}
    lower = {'rows': [210.0 + k * sp for k in range(5)], 'x0': 30.0, 'x1': 390.0, 'space': sp}
    # Solid system-spanning barline at x=120
    grey[40:291, 119:122] = 0
    # Dashed system-spanning barline at x=260
    for y in range(40, 291, 12):
        grey[y:y + 6, 259:261] = 0
    bxs = ocr._system_bar_xs(grey, upper, lower, sp)
    assert any(abs(x - 120.0) <= 2.5 for x in bxs), f'missed solid system barline: {bxs}'
    assert any(abs(x - 260.0) <= 2.5 for x in bxs), f'missed dashed system barline: {bxs}'

    # 2. _is_barline_token and _no_solid strip barline 'I'/'|' tokens and peel glued left-edge barlines.
    band = {'top': 140.0, 'bottom': 170.0, 'x0': 30.0, 'x1': 390.0, 'bar_xs': [120.0, 260.0], 'space': sp}
    assert ocr._is_barline_token('I', 117.0, 123.0, grey, band) is True
    assert ocr._is_barline_token('I', 190.0, 198.0, grey, band) is False
    cleaned = ocr._no_solid([
        ('I', 117.0, 123.0, 90.0),
        ('|and', 120.0, 165.0, 88.0),
        ('IHo-ly', 259.0, 320.0, 88.0),
        ('I', 190.0, 198.0, 90.0),
    ], grey, band)
    assert [w[0] for w in cleaned] == ['and', 'Ho-ly', 'I'], f'unexpected _no_solid output: {cleaned}'

    # 3. _cuts disambiguates multi-way missing-space splits using lexicon bigrams; _mend keeps apostrophe elisions.
    assert ocr._cuts('tothe', known) == [2], f'expected to|the split, got {ocr._cuts("tothe", known)}'
    assert ocr._cuts('bringforth', known) == [5], f'expected bring|forth split, got {ocr._cuts("bringforth", known)}'
    elided = [
        {'text': "hon'", 'x0': 40.0, 'x1': 85.0, 'join': True, 'sure': 90.0},
        {'text': 'ra', 'x0': 90.0, 'x1': 120.0, 'join': True, 'sure': 90.0},
        {'text': 'ble', 'x0': 125.0, 'x1': 160.0, 'join': False, 'sure': 90.0},
    ]
    ocr._mend(elided, known)
    assert [s['text'] for s in elided] == ["hon'", 'ra', 'ble'], f'apostrophe elision altered: {elided}'

    # 4. _is_cue_band rejects editorial voice cues ('Alternate-Tenor', split 'ten'+'or') but keeps 'ex-alt'.
    staff = {'rows': [40.0 + k * sp for k in range(5)], 'x0': 30.0, 'x1': 390.0, 'space': sp}
    cue_band = {'top': 140.0, 'bottom': 165.0, 'x0': 40.0, 'x1': 220.0}
    cue_row = [{'text': 'Al-ter-nate', 'x0': 40.0, 'x1': 130.0, 'join': True},
               {'text': 'Ten-or', 'x0': 135.0, 'x1': 210.0, 'join': False}]
    assert lyrics._is_cue_band(cue_band, cue_row, None, None, staff, sp) is True
    split_tenor = [{'text': 'end', 'x0': 40.0, 'x1': 70.0, 'join': False},
                   {'text': 'ten', 'x0': 80.0, 'x1': 110.0, 'join': False},
                   {'text': 'or', 'x0': 115.0, 'x1': 135.0, 'join': False}]
    assert lyrics._is_cue_band(cue_band, split_tenor, None, None, staff, sp) is True
    lyric_row = [{'text': 'ex', 'x0': 40.0, 'x1': 70.0, 'join': True},
                 {'text': 'alt', 'x0': 75.0, 'x1': 110.0, 'join': False},
                 {'text': 'the', 'x0': 120.0, 'x1': 155.0, 'join': False},
                 {'text': 'Lord', 'x0': 165.0, 'x1': 215.0, 'join': False}]
    assert lyrics._is_cue_band(cue_band, lyric_row, None, None, staff, sp) is False

    # 5. _strip_edge_dynamics removes dynamic marks at row edges while keeping real lyric words.
    row_dyn = [{'text': 'pp', 'join': False}, {'text': 'Ho', 'join': True}, {'text': 'ly', 'join': False}, {'text': 'f', 'join': False}]
    assert [s['text'] for s in lyrics._strip_edge_dynamics(row_dyn)] == ['Ho', 'ly']
    row_keep = [{'text': 'I', 'join': False}, {'text': 'sing', 'join': False}, {'text': 'to', 'join': False}]
    assert [s['text'] for s in lyrics._strip_edge_dynamics(row_keep, above=True)] == ['I', 'sing', 'to']

    # 6. _text_row rejects low-confidence interior-punctuation OCR noise bands, and _syllables cleans dust "t'o" -> "to".
    noise_words = [('ar.t', 40.0, 80.0, 28.0), ('"lrrl.', 90.0, 140.0, 22.0), ('I"f', 150.0, 180.0, 30.0),
                   ('o,', 190.0, 215.0, 35.0), ('.L;', 225.0, 255.0, 25.0), ("oft':", 265.0, 305.0, 29.0)]
    n_row, n_fit, _ = ocr._text_row(noise_words, grey, band, known, mend=True)
    assert n_row == [] and n_fit < 0, f'expected punctuation noise band rejected, got {n_row} ({n_fit})'
    syl_apos = ocr._syllables([("t'o", 40.0, 70.0, 85.0), ("I'm", 80.0, 115.0, 90.0)], known, high=30.0)
    assert [s['text'] for s in syl_apos] == ['to', "I'm"], f'unexpected apostrophe clean: {syl_apos}'


def test_r6_pedal_rests_noise_gate_and_chunk_ocr() -> None:
    """Milestone R6.5B: SymNet block-rest noise gate, polyphonic pedal-point rests, and trigram/sparse-row OCR."""
    from scorereader import classify, lyrics, music, ocr, reader

    # 1. SymNet noise class index resolves cleanly to 'noise' (18), never 'fermata' (17).
    assert classify.CLASSES.index('noise') == 18 and classify.CLASSES[17] == 'fermata'

    # 2. _insert_shared_rests inserts shifted single-voice rests cleanly alongside a sustained pedal whole note.
    sp = 20.0
    staff = {'rows': [100.0 + k * sp for k in range(5)], 'space': sp, 'x0': 40.0, 'x1': 800.0}
    # Bar 0: Bass whole note at x=120 + Tenor half rest at x=120 (overlapping bass) + Tenor quarters at x=220, 290.
    # Bar 1: Bass whole note at x=420 + Tenor quarter at x=420 + Tenor quarter rest at x=500 + Tenor quarters at x=580, 660.
    plan = [
        [
            [{'x': 120.0, 'place': -4, 'voice': 2, 'head': {}, 'length': Fraction(4), 'stem_x': None}],
            [{'x': 220.0, 'place': 2, 'voice': 1, 'head': {}, 'length': Fraction(1), 'stem_x': 228.0}],
            [{'x': 290.0, 'place': 2, 'voice': 1, 'head': {}, 'length': Fraction(1), 'stem_x': 298.0}],
        ],
        [
            [{'x': 420.0, 'place': -4, 'voice': 2, 'head': {}, 'length': Fraction(4), 'stem_x': None},
             {'x': 420.0, 'place': 2, 'voice': 1, 'head': {}, 'length': Fraction(1), 'stem_x': 428.0}],
            [{'x': 580.0, 'place': 2, 'voice': 1, 'head': {}, 'length': Fraction(1), 'stem_x': 588.0}],
            [{'x': 660.0, 'place': 2, 'voice': 1, 'head': {}, 'length': Fraction(1), 'stem_x': 668.0}],
        ],
    ]
    rests_in = [
        {'staff': 0, 'x': 120.0, 'x0': 108.0, 'x1': 132.0, 'middle': -2.2, 'kind': 'block',
         'length': Fraction(2), 'hangs': False, 'sits': True},
        {'staff': 0, 'x': 500.0, 'x0': 492.0, 'x1': 508.0, 'middle': -2.5, 'kind': 'quarter',
         'length': Fraction(1)},
    ]
    updated, leftover = reader._insert_shared_rests(staff, plan, [360.0], rests_in, sp, bar_beats=Fraction(4))
    assert leftover == [], f'expected pedal single-voice rests inserted into plan, got leftover={leftover}'
    built = music.build_staff(staff, [], [360.0], 'F', 0, sp, updated)
    b0_v1 = [(ev['onset'], ev['length'], bool(ev.get('rest'))) for ev in built[0] if ev['voice'] == 1]
    b1_v1 = [(ev['onset'], ev['length'], bool(ev.get('rest'))) for ev in built[1] if ev['voice'] == 1]
    assert b0_v1 == [(Fraction(0), Fraction(2), True), (Fraction(2), Fraction(1), False), (Fraction(3), Fraction(1), False)], b0_v1
    assert b1_v1 == [(Fraction(0), Fraction(1), False), (Fraction(1), Fraction(1), True),
                     (Fraction(2), Fraction(1), False), (Fraction(3), Fraction(1), False)], b1_v1

    # 3. _mend_trigram fixes 1-letter OCR substitutions backed by both neighbor bigrams, and few=True allows 4-letter 'A-MEN'/'LET US'.
    lex = lyrics.default_words()
    known = ocr._known(lex)
    trigram_row = [
        {'text': 'for', 'x0': 40.0, 'x1': 70.0, 'join': False, 'sure': 90.0},
        {'text': 'sur', 'x0': 80.0, 'x1': 110.0, 'join': False, 'sure': 75.0},
        {'text': 'sake', 'x0': 120.0, 'x1': 160.0, 'join': False, 'sure': 90.0},
        {'text': 'God', 'x0': 180.0, 'x1': 220.0, 'join': False, 'sure': 90.0},
        {'text': 'wad', 'x0': 230.0, 'x1': 270.0, 'join': False, 'sure': 75.0},
        {'text': 'born', 'x0': 280.0, 'x1': 320.0, 'join': False, 'sure': 90.0},
    ]
    fixed = ocr._mend_trigram(trigram_row, known)
    assert [s['text'] for s in fixed] == ['for', 'our', 'sake', 'God', 'was', 'born'], fixed
    grey = np.full((120, 400), 255, dtype=np.uint8)
    few_band = {'top': 40.0, 'bottom': 70.0, 'x0': 20.0, 'x1': 380.0, 'few': True}
    few_row, few_fit, _ = ocr._text_row([('LET', 40.0, 90.0, 90.0), ('us', 260.0, 295.0, 82.0)],
                                        grey, few_band, known, mend=True, alone=True)
    assert [s['text'] for s in few_row] == ['LET', 'us'] and few_fit > 0, (few_row, few_fit)


def test_r6_5c_rest_guards_and_ocr_mending() -> None:
    """Verify R6.5C rest precision guards and general offline OCR mending / polyphonic band splitting."""
    from scorereader import ocr, lyrics

    lex = lyrics.default_words()
    known = ocr._known(lex)
    ways = ocr._ways(lex, known)

    # 1. _syllables strips hallucinated Unicode symbols (™) and backslash-attached dust (\'f).
    syls = ocr._syllables([('ES™-', 10.0, 40.0, 80.0), ("glo\\'f", 60.0, 95.0, 60.0), ('[\\KING', 110.0, 150.0, 50.0)], known)
    assert [s['text'] for s in syls] == ['ES', 'glo', 'KING'] and syls[0]['join'] is True, syls

    # 2. _whole preserves barline-separated syllables while re-merging adjacent _cuts() pieces without a gap.
    bar_row = [
        {'text': 'hal', 'x0': 100.0, 'x1': 140.0, 'join': False, 'sure': 60.0},
        {'text': 'lo', 'x0': 210.0, 'x1': 230.0, 'join': False, 'sure': 80.0},
        {'text': 'wed', 'x0': 230.0, 'x1': 265.0, 'join': False, 'sure': 80.0},
    ]
    merged_bar = ocr._whole(bar_row, known, ways, bar_xs=[175.0])
    assert [(s['text'], s['join']) for s in merged_bar] == [('hal', True), ('lowed', False)], merged_bar

    # 3. _mend_hyphenated: stray medial consonant/y drop, stub repair, rare non-choral pair repair, carried guard & zero false rewrites.
    row_h = [
        {'text': 'temp', 'x0': 10.0, 'x1': 40.0, 'join': True, 'sure': 90.0},
        {'text': 'ta', 'x0': 45.0, 'x1': 65.0, 'join': True, 'sure': 90.0},
        {'text': 'y', 'x0': 75.0, 'x1': 82.0, 'join': False, 'sure': 30.0},
        {'text': 'tion', 'x0': 90.0, 'x1': 120.0, 'join': False, 'sure': 90.0},
        {'text': 'EARTH', 'x0': 140.0, 'x1': 185.0, 'join': False, 'sure': 90.0},
        {'text': 'P', 'x0': 195.0, 'x1': 202.0, 'join': True, 'sure': 20.0},
        {'text': 'LY', 'x0': 210.0, 'x1': 230.0, 'join': False, 'sure': 90.0},
        {'text': 'FA', 'x0': 250.0, 'x1': 270.0, 'join': True, 'sure': 50.0},
        {'text': 'T', 'x0': 280.0, 'x1': 290.0, 'join': False, 'sure': 0.0},
        {'text': 'thy', 'x0': 310.0, 'x1': 335.0, 'join': False, 'sure': 90.0},
        {'text': 'spi', 'x0': 345.0, 'x1': 370.0, 'join': True, 'sure': 90.0},
        {'text': 'got', 'x0': 380.0, 'x1': 405.0, 'join': False, 'sure': 40.0},
        {'text': 'day', 'x0': 420.0, 'x1': 445.0, 'join': False, 'sure': 90.0},
        {'text': 'RAIS', 'x0': 455.0, 'x1': 490.0, 'join': True, 'sure': 90.0},
        {'text': 'ING', 'x0': 500.0, 'x1': 525.0, 'join': False, 'sure': 90.0},
        {'text': 'fa', 'x0': 540.0, 'x1': 560.0, 'join': True, 'sure': 90.0},
        {'text': "ther's", 'x0': 570.0, 'x1': 610.0, 'join': False, 'sure': 90.0},
    ]
    fixed_h = ocr._mend_hyphenated(row_h, known, ways)
    assert [s['text'] for s in fixed_h] == [
        'temp', 'ta', 'tion', 'EARTH', 'LY', 'FA', 'THER', 'thy', 'spi', 'rit', 'day', 'RAIS', 'ING', 'fa', "ther's"
    ], fixed_h

    # Carried prefix guards ('in' + car-na-tion stays untouched; 'theoto' + xos -> kos; VA- T ION -> VA- TION).
    keep_incarn = ocr._mend_hyphenated([
        {'text': 'car', 'x0': 10.0, 'x1': 35.0, 'join': True, 'sure': 90.0},
        {'text': 'na', 'x0': 45.0, 'x1': 65.0, 'join': True, 'sure': 90.0},
        {'text': 'tion', 'x0': 75.0, 'x1': 105.0, 'join': False, 'sure': 90.0},
    ], known, ways, carried='in')
    assert [s['text'] for s in keep_incarn] == ['car', 'na', 'tion'], keep_incarn
    fix_theot = ocr._mend_hyphenated([{'text': 'xos', 'x0': 10.0, 'x1': 35.0, 'join': False, 'sure': 60.0}],
                                     known, ways, carried='theoto')
    assert [s['text'] for s in fix_theot] == ['kos'], fix_theot
    fix_vation = ocr._mend_hyphenated([
        {'text': 'VA', 'x0': 10.0, 'x1': 30.0, 'join': True, 'sure': 90.0},
        {'text': 'T', 'x0': 40.0, 'x1': 48.0, 'join': False, 'sure': 50.0},
        {'text': 'ION', 'x0': 55.0, 'x1': 85.0, 'join': False, 'sure': 90.0},
    ], known, ways)
    assert [s['text'] for s in fix_vation] == ['VA', 'TION'], fix_vation

    # 4. _mend_trigram tie-breaking ('son Afp the' -> 'and') and end-of-row zero-conf noisy OOV ('has “sPLine' -> 'shone').
    row_t = [
        {'text': 'SON', 'x0': 10.0, 'x1': 40.0, 'join': False, 'sure': 90.0},
        {'text': 'Afp', 'x0': 50.0, 'x1': 80.0, 'join': False, 'sure': 20.0},
        {'text': 'THE', 'x0': 90.0, 'x1': 120.0, 'join': False, 'sure': 90.0},
        {'text': 'has', 'x0': 140.0, 'x1': 170.0, 'join': False, 'sure': 85.0},
        {'text': '“sPLine', 'x0': 180.0, 'x1': 230.0, 'join': False, 'sure': 0.0},
    ]
    fixed_t = ocr._mend_trigram(row_t, known)
    assert [s['text'] for s in fixed_t] == ['SON', 'And', 'THE', 'has', '“shone'], fixed_t

    # 5. _mend_page_repeat repairs 1-char OCR typos inside hyphenated non-English syllables.
    slav = [
        [{'text': 'Smert', 'join': True, 'sure': 90.0}, {'text': 'vi', 'join': True, 'sure': 90.0}, {'text': 'yu', 'join': False, 'sure': 90.0}],
        [{'text': 'Smert', 'join': True, 'sure': 85.0}, {'text': 'vi', 'join': True, 'sure': 90.0}, {'text': 'yu', 'join': False, 'sure': 90.0}],
        [{'text': 'smerf', 'join': True, 'sure': 50.0}, {'text': 'vi', 'join': True, 'sure': 90.0}, {'text': 'yu', 'join': False, 'sure': 90.0}],
    ]
    ocr._mend_page_repeat(slav)
    assert slav[2][0]['text'] == 'smert', slav[2]

    # 6. _split_upper_crop masks lower-row stacked ink while preserving centered single-line ink on the right half.
    sp = 24.0
    img = np.full((80, 400), 255, dtype=np.uint8)
    img[15:32, 20:160] = 0    # upper voice on left half
    img[45:62, 20:160] = 0    # lower voice on left half (below valley at y~38)
    img[28:50, 230:360] = 0   # shared centered text on right half (straddling valley)
    split_res = ocr._split_upper_crop(img, 12.0, 64.0, sp)
    assert split_res is not None, 'expected bimodal valley split'
    upper_img, _ = split_res
    assert (upper_img[:, 20:160] < 128).any(), 'upper voice ink lost'
    assert (upper_img[:, 230:360] < 128).any(), 'centered shared text lost'
    # Lower voice component (top=45) must be erased cleanly.
    assert int((upper_img[:, 20:160] < 128).sum()) == 17 * 140, 'lower voice ink not erased'


def test_r6_5d_hollow_chords_detached_stems_grace_and_ties() -> None:
    """Verify R6.5D: slanted _lean_halves diagonal bridge, up-stem grace note detection,
    grace-note tie blocking, _in_line 0.30*space tie lens, and gone_stems detached stem recovery."""
    from scorereader import symbols, ties

    # 1. _lean_halves merges diagonally-separated cavities across a staff line into 1 4-connected component.
    sp = 20.0
    h, w = 120, 140
    ink = np.zeros((h, w), dtype=np.uint8)
    holes = np.zeros((h, w), dtype=np.uint8)
    staff_rows = [20.0, 40.0, 60.0, 80.0, 100.0]
    ink[58:63, :] = 1             # staff line at y=60 (thick=5)
    holes[51:57, 74:84] = 1       # upper-right cavity
    holes[63:69, 60:70] = 1       # lower-left cavity (4px horizontal diagonal gap <= 0.25*sp)
    ink[50:70, 56:88] = 1         # dark oval ink bridging them
    ink[holes > 0] = 0
    layers_lean = {
        'ink': ink, 'holes': holes, 'space': sp,
        'staves': [{'rows': staff_rows, 'space': sp, 'thick': 5.0, 'x0': 0.0, 'x1': float(w)}],
    }
    both, through = symbols._lean_halves(layers_lean, holes, None)
    n_cc, _, _, _ = cv2.connectedComponentsWithStats(both.astype(np.uint8), connectivity=4)
    assert n_cc - 1 == 1, f'expected 1 merged 4-connected cavity from _lean_halves, got {n_cc - 1}'
    assert through.sum() > 0

    # 2. Up-stem small flagged grace note is detected by grace_notes() without dropping full-size neighbors.
    bare_g = np.zeros((160, 260), dtype=np.uint8)
    layers_g = {'bare': bare_g, 'space': 20.0, 'head': (26.0, 22.0)}
    staff_g = {'rows': [40.0, 60.0, 80.0, 100.0, 120.0], 'space': 20.0}
    h_full = {
        'x0': 40, 'x1': 65, 'y0': 80, 'y1': 102, 'cx': 52.5, 'cy': 91.0,
        'staff': 0, 'staff_ref': staff_g, 'place': -1.0, 'hollow': False,
        'stems': [{'direction': 'up', 'x': 64.0, 'end': 25.0, 'marks': []}],
    }
    h_grace = {
        'x0': 110, 'x1': 125, 'y0': 74, 'y1': 86, 'cx': 117.5, 'cy': 80.0,
        'staff': 0, 'staff_ref': staff_g, 'place': 0.0, 'hollow': False,
        'stems': [{'direction': 'up', 'x': 124.0, 'end': 42.0,
                   'marks': [{'right': True, 'beam': False, 'witness': False}]}],
    }
    h_next = {
        'x0': 170, 'x1': 195, 'y0': 80, 'y1': 102, 'cx': 182.5, 'cy': 91.0,
        'staff': 0, 'staff_ref': staff_g, 'place': -1.0, 'hollow': False,
        'stems': [{'direction': 'up', 'x': 194.0, 'end': 25.0, 'marks': []}],
    }
    kept_g, found_graces = symbols.grace_notes(layers_g, [h_full, h_grace, h_next])
    assert len(kept_g) == 2 and h_grace not in kept_g and len(found_graces) == 1, (kept_g, found_graces)

    # 3. A slur bridging two same-pitch notes with a removed grace note between them is never read as a tie.
    bare_t = np.zeros((160, 260), dtype=np.uint8)
    lines_t = np.zeros((160, 260), dtype=np.uint8)
    # Draw a clean thin U-bow below h_full (x1=65) to h_next (x0=170) at y~108..116
    xs_arc = np.arange(68, 168)
    ys_arc = np.round(108.0 + 7.0 * (1.0 - ((xs_arc - 117.5) / 50.0) ** 2)).astype(int)
    for ax, ay in zip(xs_arc, ys_arc):
        bare_t[ay - 1:ay + 2, ax] = 1
    layers_t = {
        'bare': bare_t, 'lines': lines_t, 'ink': bare_t, 'black': bare_t,
        'space': 20.0, 'words': [], 'staves': [{'rows': staff_g['rows'], 'space': 20.0, 'thick': 2.0, 'x1': 250.0, 'system': 0, 'number': 0}],
    }
    t_no_grace = ties.read_ties(layers_t, [dict(h_full), dict(h_next)], graces=[])
    t_with_grace = ties.read_ties(layers_t, [dict(h_full), dict(h_next)], graces=found_graces)
    assert len(t_no_grace) == 1 and len(t_with_grace) == 0, (len(t_no_grace), len(t_with_grace))

    # 4. _in_line recognizes a tie lens lying 0.35*space from a space-note centroid (between 0.30 and 0.40).
    ink_l = np.zeros((160, 300), dtype=np.uint8)
    for r in staff_g['rows']:
        ink_l[int(r) - 2:int(r) + 3, :] = 1       # thick = 5
    # Fatten bottom line (y=120) by +3px in the middle between x=60 and x=200
    ink_l[117:125, 85:175] = 1
    layers_l = {'ink': ink_l, 'space': 20.0, 'staves': [{'rows': staff_g['rows'], 'space': 20.0, 'thick': 5.0}]}
    o1 = {'staff': 0, 'x0': 30, 'x1': 55, 'cy': 113.0, 'stems': []}   # abs(120 - 113) = 7 = 0.35 * space
    o2 = {'staff': 0, 'x0': 205, 'x1': 230, 'cy': 113.0, 'stems': [{'direction': 'down', 'x': 206}]}
    assert ties._in_line(layers_l, o1, o2, 20.0), 'expected _in_line to detect 0.35*space tie lens'


def test_r6_5e_ocr_word_bands_and_mending() -> None:
    """Milestone R6.5E: digit-to-word, narrow-speck drop, _cut_wide hyphen guard, open-stem _held, hyphen/trigram/repeat mending."""
    from scorereader import ocr
    from scorereader.lyrics import default_words

    lex = default_words()
    known = ocr._known(lex)
    ways = ocr._ways(lex, known)

    # 1. _syllables: '10' -> 'to', '3' -> 'a', '9l0' -> 'glo', and narrow non-i/l speck ('A,', 'Ao,') drop.
    s1 = ocr._syllables([('taught', 10, 80, 90), ('by', 90, 130, 95), ('3', 160, 178, 50), ('star', 210, 270, 80)], known=known, high=30.0)
    assert [x['text'].lower() for x in s1] == ['taught', 'by', 'a', 'star'], s1
    s2 = ocr._syllables([('and', 10, 60, 90), ('10', 80, 110, 70), ('know', 130, 200, 90)], known=known, high=30.0)
    assert [x['text'].lower() for x in s2] == ['and', 'to', 'know'], s2
    s3 = ocr._syllables([('9l0-', 10, 60, 60), ('ry', 80, 110, 85)], known=known, high=30.0)
    assert [x['text'].lower() for x in s3] == ['glo', 'ry'], s3
    s4 = ocr._syllables([('A,', 100, 104, 60), ('Ao,', 120, 125, 45), ('Al-le-lu-ia.', 200, 420, 88)], known=known, high=40.0)
    assert [x['text'] for x in s4] == ['Al', 'le', 'lu', 'ia.'], s4

    # 2. _held credits row-final open hyphenated stems in known.heads (AL-LE-LU- beats ME-W-).
    row_allelu = [
        {'text': 'HOSTS.', 'join': False}, {'text': 'AL', 'join': True},
        {'text': 'LE', 'join': True}, {'text': 'LU', 'join': True},
    ]
    h_al, t_al = ocr._held(row_allelu, known)
    assert h_al == t_al == 11, (h_al, t_al)

    # 3. _mend_hyphenated: 'glo- RY(8) fy', 'AL-LE-LE AT-', 'MYS-Tic I-Cy', and carried 'theoto' + 'P xos,'.
    r_glo = [
        {'text': 'glo', 'x0': 10, 'x1': 40, 'join': True, 'sure': 89.0},
        {'text': 'RY', 'x0': 50, 'x1': 70, 'join': False, 'sure': 8.0},
        {'text': 'fy', 'x0': 80, 'x1': 105, 'join': False, 'sure': 89.0},
    ]
    m_glo = ocr._mend_hyphenated(r_glo, known, ways)
    assert [x['text'].lower() for x in m_glo] == ['glo', 'ri', 'fy'] and m_glo[1]['join'], m_glo

    r_al = [
        {'text': 'AL', 'x0': 10, 'x1': 30, 'join': True, 'sure': 25.0},
        {'text': 'LE', 'x0': 35, 'x1': 55, 'join': True, 'sure': 25.0},
        {'text': 'LE', 'x0': 60, 'x1': 80, 'join': False, 'sure': 96.0},
        {'text': 'AT', 'x0': 90, 'x1': 115, 'join': True, 'sure': 1.0},
    ]
    m_al = ocr._mend_hyphenated(r_al, known, ways)
    assert [x['text'] for x in m_al] == ['AL', 'LE', 'LU', 'IA'], m_al

    r_mys = [
        {'text': 'MYS', 'x0': 10, 'x1': 50, 'join': True, 'sure': 84.0},
        {'text': 'Tic', 'x0': 60, 'x1': 90, 'join': False, 'sure': 25.0},
        {'text': 'I', 'x0': 95, 'x1': 105, 'join': True, 'sure': 25.0},
        {'text': 'Cy', 'x0': 110, 'x1': 135, 'join': False, 'sure': 25.0},
    ]
    m_mys = ocr._mend_hyphenated(r_mys, known, ways)
    assert [x['text'] for x in m_mys] == ['MYS', 'TI', "C'LY"], m_mys

    r_theo = [
        {'text': 'P', 'x0': 5, 'x1': 15, 'join': False, 'sure': 30.0},
        {'text': 'xos,', 'x0': 20, 'x1': 55, 'join': False, 'sure': 35.0},
        {'text': 'MA', 'x0': 70, 'x1': 100, 'join': True, 'sure': 60.0},
        {'text': 'RY', 'x0': 105, 'x1': 130, 'join': False, 'sure': 70.0},
    ]
    m_theo = ocr._mend_hyphenated(r_theo, known, ways, carried='theoto')
    assert m_theo[1]['text'].lower() == 'kos,', m_theo

    # Known opening word 'AND' must NOT be corrupted by a fallback carried stem.
    r_and = [{'text': 'AND', 'x0': 10, 'x1': 50, 'join': False, 'sure': 80.0}]
    assert ocr._mend_hyphenated(r_and, known, ways, carried='theoto')[0]['text'] == 'AND'

    # 4. _mend_trigram: drop stray low-conf 'O'/'o' and trailing 1-letter junk run after '.'.
    r_o = [
        {'text': 'O', 'x0': 5, 'x1': 18, 'join': False, 'sure': 0.0},
        {'text': 'THEY', 'x0': 25, 'x1': 70, 'join': False, 'sure': 90.0},
        {'text': 'SHALL', 'x0': 80, 'x1': 130, 'join': False, 'sure': 91.0},
        {'text': 'O', 'x0': 140, 'x1': 155, 'join': False, 'sure': 9.0},
        {'text': 'OB', 'x0': 160, 'x1': 185, 'join': True, 'sure': 50.0},
        {'text': 'TAIN', 'x0': 190, 'x1': 230, 'join': False, 'sure': 50.0},
        {'text': 'TRIN', 'x0': 240, 'x1': 280, 'join': True, 'sure': 90.0},
        {'text': 'I', 'x0': 285, 'x1': 295, 'join': True, 'sure': 80.0},
        {'text': 'TY.', 'x0': 300, 'x1': 330, 'join': False, 'sure': 90.0},
        {'text': 'o', 'x0': 340, 'x1': 350, 'join': False, 'sure': 20.0},
        {'text': 'I', 'x0': 360, 'x1': 368, 'join': False, 'sure': 42.0},
        {'text': 'I', 'x0': 375, 'x1': 383, 'join': False, 'sure': 50.0},
    ]
    m_o = ocr._mend_trigram(r_o, known)
    assert [x['text'] for x in m_o] == ['THEY', 'SHALL', 'OB', 'TAIN', 'TRIN', 'I', 'TY.'], m_o

    # Real vocative ', O PURE' after comma must NEVER be dropped even at low confidence.
    r_voc = [
        {'text': 'RA', 'x0': 10, 'x1': 30, 'join': True, 'sure': 90.0},
        {'text': 'DI', 'x0': 35, 'x1': 55, 'join': True, 'sure': 90.0},
        {'text': 'ANT,', 'x0': 60, 'x1': 100, 'join': False, 'sure': 90.0},
        {'text': 'O', 'x0': 115, 'x1': 130, 'join': False, 'sure': 10.0},
        {'text': 'PURE', 'x0': 145, 'x1': 195, 'join': False, 'sure': 90.0},
    ]
    assert [x['text'] for x in ocr._mend_trigram(r_voc, known)] == ['RA', 'DI', 'ANT,', 'O', 'PURE']
    # Zero-conf caret 'A(0)' with no bigram support drops; standalone vowelless 3-letter OOV ('tgr') drops.
    r_car = [
        {'text': 'cor', 'x0': 10, 'x1': 30, 'join': True, 'sure': 70.0},
        {'text': 'rup', 'x0': 35, 'x1': 55, 'join': True, 'sure': 70.0},
        {'text': 'tion', 'x0': 60, 'x1': 90, 'join': False, 'sure': 70.0},
        {'text': 'A', 'x0': 100, 'x1': 112, 'join': False, 'sure': 0.0},
        {'text': 'bring', 'x0': 125, 'x1': 170, 'join': False, 'sure': 80.0},
    ]
    assert [x['text'] for x in ocr._mend_trigram(r_car, known)] == ['cor', 'rup', 'tion', 'bring']
    assert [x['text'] for x in ocr._prune_stray_letters(
        [{'text': 'thy', 'join': False}, {'text': 'tgr', 'join': False}, {'text': 'stand', 'join': False}], known
    )] == ['thy', 'stand']

    # 5. _mend_page_repeat keeps join state distinct: 'Smert- vi-' stays 'vi-', while "smert' yo-" mends to 'vo-'.
    found_rep = [
        [
            {'text': 'Smert', 'join': True, 'sure': 84.0},
            {'text': 'vi', 'join': True, 'sure': 61.0},
            {'text': 'yu', 'join': False, 'sure': 61.0},
            {'text': "smert'vo", 'join': True, 'sure': 81.0},
            {'text': 'prav,', 'join': False, 'sure': 88.0},
            {'text': "smert'", 'join': False, 'sure': 60.0},
            {'text': 'yo', 'join': True, 'sure': 67.0},
            {'text': 'prav,', 'join': False, 'sure': 91.0},
        ],
        [
            {'text': 'Smert', 'join': True, 'sure': 80.0},
            {'text': 'Vi', 'join': True, 'sure': 89.0},
            {'text': 'yu', 'join': False, 'sure': 89.0},
            {'text': "smert'", 'join': False, 'sure': 80.0},
            {'text': 'Vo', 'join': True, 'sure': 80.0},
            {'text': 'prav,', 'join': False, 'sure': 90.0},
        ],
    ]
    ocr._mend_page_repeat(found_rep)
    assert found_rep[0][1]['text'].lower() == 'vi', f'Smert- vi- must not mend to vo-: {found_rep[0]}'
    assert found_rep[0][6]['text'].lower() == 'vo', f"smert' yo- should mend to vo-: {found_rep[0]}"


def test_r6_5f1_notes_music_ties_and_symbols() -> None:
    """Verify R6.5F-1 general OMR fixes: on-line half-note agreement, whole-span half recovery,
    WHOLE_TWIN unison column merge, offset-chord dot exclusion, and one-sided slur ledger rejection."""
    from scorereader import music, symbols

    space = 20.0
    staff0 = {'rows': [100.0 + i * space for i in range(5)], 'x0': 40.0, 'x1': 500.0, 'space': space, 'number': 0, 'system': 0}
    staff1 = {'rows': [260.0 + i * space for i in range(5)], 'x0': 40.0, 'x1': 500.0, 'space': space, 'number': 1, 'system': 0}

    # 1. Crisp hollow half note at step 0 promotes simultaneous on-line ink-filled quarter votes to half notes.
    h_crisp = {'staff': 1, 'cx': 120.0, 'cy': 300.0, 'x0': 110, 'x1': 130, 'y0': 290, 'y1': 310,
               'place': 7.0, 'hollow': True, 'hole': 0.14, 'core': {'pale': 0.38, 'pale90': 0.96},
               'dot': False, 'stems': [{'direction': 'up', 'x': 130, 'end': 240}], 'tails': {'up': 0}}
    h_line1 = {'staff': 0, 'cx': 120.0, 'cy': 160.0, 'x0': 110, 'x1': 130, 'y0': 150, 'y1': 170,
               'place': -2.0, 'hollow': False, 'hole': 0.0, 'core': {'pale': 0.01, 'pale90': 0.05},
               'dot': False, 'stems': [{'direction': 'up', 'x': 130, 'end': 100}], 'tails': {'up': 0}}
    h_line2 = {'staff': 0, 'cx': 120.0, 'cy': 180.0, 'x0': 110, 'x1': 130, 'y0': 170, 'y1': 190,
               'place': -4.0, 'hollow': False, 'hole': 0.0, 'core': {'pale': 0.01, 'pale90': 0.05},
               'dot': False, 'stems': [{'direction': 'down', 'x': 110, 'end': 230}], 'tails': {'down': 0}}
    h_line3 = {'staff': 1, 'cx': 120.0, 'cy': 300.0, 'x0': 110, 'x1': 130, 'y0': 290, 'y1': 310,
               'place': 0.0, 'hollow': False, 'hole': 0.0, 'core': {'pale': 0.01, 'pale90': 0.05},
               'dot': False, 'stems': [{'direction': 'down', 'x': 110, 'end': 350}], 'tails': {'down': 0}}
    plans = {
        0: music.staff_columns(staff0, [h_line1, h_line2], [], space),
        1: music.staff_columns(staff1, [h_crisp, h_line3], [], space),
    }
    music.agree_lengths(plans, {0: [], 1: []}, space)
    lens0 = [ev['length'] for bar in plans[0] for col in bar for ev in col]
    lens1 = [ev['length'] for bar in plans[1] for col in bar for ev in col]
    assert lens0 == [Fraction(2), Fraction(2)], f'expected on-line halves on staff 0, got {lens0}'
    assert lens1 == [Fraction(2), Fraction(2)], f'expected crisp+on-line halves on staff 1, got {lens1}'

    # 2. Whole-note 2-step span promotes a unique on-line quarter step (1+2=3 under whole=4) without mutating bar_sums().
    w_bass = {'staff': 1, 'cx': 120.0, 'cy': 300.0, 'x0': 108, 'x1': 132, 'y0': 290, 'y1': 310,
              'place': 0.0, 'hollow': True, 'hole': 0.25, 'dot': False, 'stems': [], 'tails': {}}
    t_q = {'staff': 0, 'cx': 120.0, 'cy': 160.0, 'x0': 110, 'x1': 130, 'y0': 150, 'y1': 170,
           'place': -2.0, 'hollow': False, 'hole': 0.0, 'dot': False,
           'stems': [{'direction': 'up', 'x': 130, 'end': 100}], 'tails': {'up': 0}}
    t_q2 = {'staff': 0, 'cx': 120.0, 'cy': 180.0, 'x0': 110, 'x1': 130, 'y0': 170, 'y1': 190,
            'place': -4.0, 'hollow': False, 'hole': 0.0, 'dot': False,
            'stems': [{'direction': 'down', 'x': 110, 'end': 230}], 'tails': {'down': 0}}
    t_h = {'staff': 0, 'cx': 220.0, 'cy': 150.0, 'x0': 210, 'x1': 230, 'y0': 140, 'y1': 160,
           'place': -1.0, 'hollow': True, 'hole': 0.18, 'dot': False,
           'stems': [{'direction': 'up', 'x': 230, 'end': 90}], 'tails': {'up': 0}}
    t_h2 = {'staff': 0, 'cx': 220.0, 'cy': 170.0, 'x0': 210, 'x1': 230, 'y0': 160, 'y1': 180,
            'place': -3.0, 'hollow': True, 'hole': 0.18, 'dot': False,
            'stems': [{'direction': 'down', 'x': 210, 'end': 220}], 'tails': {'down': 0}}
    plans2 = {
        0: music.staff_columns(staff0, [t_q, t_q2, t_h, t_h2], [], space),
        1: music.staff_columns(staff1, [w_bass], [], space),
    }
    sums2 = music.bar_sums(plans2, {0: [], 1: []}, space)
    assert sums2 == [Fraction(4)], f'expected whole-span sum=4, got {sums2}'
    assert not t_q['hollow'], 'bar_sums() must not mutate head hollowness before agree_lengths()'
    music.agree_lengths(plans2, {0: [], 1: []}, space)
    assert [ev['length'] for ev in plans2[0][0][0]] == [Fraction(2), Fraction(2)]
    assert plans2[0][0][0][0].get('whole_span_half') is True

    # 3. WHOLE_TWIN merges side-by-side unison whole notes separated by 0.35 * space into one column.
    w1 = {'staff': 0, 'cx': 120.0, 'cy': 140.0, 'x0': 107, 'x1': 133, 'y0': 130, 'y1': 150,
          'place': 0.0, 'hollow': True, 'hole': 0.25, 'dot': False, 'stems': [], 'tails': {}}
    w2 = {'staff': 0, 'cx': 152.0, 'cy': 140.0, 'x0': 140, 'x1': 165, 'y0': 130, 'y1': 150,
          'place': 0.0, 'hollow': True, 'hole': 0.25, 'dot': False, 'stems': [], 'tails': {}}
    cols_twin = music.staff_columns(staff0, [w1, w2], [], space)
    assert len(cols_twin) == 1 and len(cols_twin[0]) == 1 and len(cols_twin[0][0]) == 2, f'WHOLE_TWIN failed: {cols_twin}'

    # 4. ledger_lines rejects a one-sided slur hugging space -5 while keeping a real two-sided ledger line.
    h_img, w_img = 260, 260
    free_slur = np.zeros((h_img, w_img), dtype=np.uint8)
    holes_z = np.zeros((h_img, w_img), dtype=np.uint8)
    # One-sided slur starting at head x0=100 and extending right to 145 (zero ink left of x0=100).
    free_slur[195:198, 100:145] = 1
    head_s5 = {'cx': 112.0, 'cy': 189.0, 'x0': 100, 'x1': 124, 'y0': 180, 'y1': 198, 'place': -4.9, 'hollow': False, 'hole': 0.0}
    layers_slur = {'free': free_slur, 'holes': holes_z, 'words': [], 'space': space, 'staves': [staff0]}
    assert symbols.ledger_lines(layers_slur, staff0, head_s5) == [], 'one-sided slur misread as ledger line'
    # Add symmetrical left wing -> real ledger line is detected.
    free_slur[195:198, 90:100] = 1
    assert len(symbols.ledger_lines(layers_slur, staff0, head_s5)) == 1, 'real two-sided ledger line dropped'


def test_r6_5f2_chords_curved_staves_and_dots():
    """R6.5F-2 regression tests: curved-staff local pitch tracking (G5), same-stem dot propagation (G6),
    and outer-line one-sided snap (G12) work cleanly both with and without neural headnet."""
    import cv2
    from scorereader import reader
    from scorereader.page import clean_page
    from scorereader.staves import find_staves
    from scorereader.systems import find_systems

    # 1. Synthetic curled staff curving upward by 6px at the right margin: an F4 (space 1) notehead
    # sitting centered between curved line 1 and line 2 must read as F4 (place ~ -3), not G4 (-2).
    h_img, w_img = 360, 1400
    sp = 26
    base_y0 = 130
    img = np.full((h_img, w_img), 255, dtype=np.uint8)
    for k in range(5):
        y_base = base_y0 + k * sp
        for x in range(80, 1320):
            bend = -6.0 * max(0.0, min(1.0, (x - 1020) / 140.0))
            yi = int(round(y_base + bend))
            img[yi - 1:yi + 2, x] = 0
    # Draw left & right barlines + a crisp filled quarter note in space 1 (F4) at x=1220 (bent -6px)
    # and a flat reference quarter note in space 1 (F4) at x=450 (unbent).
    cv2.line(img, (80, base_y0), (80, base_y0 + 4 * sp), 0, 3)
    cv2.line(img, (1320, base_y0 - 6), (1320, base_y0 + 4 * sp - 6), 0, 3)
    for cx, bend in ((450, 0), (1220, -6)):
        cy = int(round(base_y0 + 3.5 * sp + bend))
        cv2.ellipse(img, (cx, cy), (14, 10), -15, 0, 360, 0, -1)
        cv2.line(img, (cx + 12, cy), (cx + 12, cy - 3 * sp), 0, 3)
    # Also draw a single-stemmed dotted chord at x=750 (F4 + A4 sharing one up-stem, dot only beside A4)
    # and an outer-line flush B4/G5 (space above line 5) filled head at x=920 sitting flush on top of line 5.
    for cy_c in (int(round(base_y0 + 2.5 * sp)), int(round(base_y0 + 3.5 * sp))):
        cv2.ellipse(img, (750, cy_c), (14, 10), -15, 0, 360, 0, -1)
    cv2.line(img, (762, int(round(base_y0 + 3.5 * sp))), (762, int(round(base_y0 - 0.8 * sp))), 0, 3)
    cv2.circle(img, (780, int(round(base_y0 + 2.5 * sp))), 4, 0, -1)
    # Flush outer-line note sitting completely above top staff line (y1 == base_y0 + 1, slightly flat height)
    cv2.ellipse(img, (920, base_y0 - 7), (13, 8), 0, 0, 360, 0, -1)
    cv2.line(img, (932, base_y0 - 7), (932, base_y0 - 7 - 3 * sp), 0, 3)

    places = [{'lines': [[float(base_y0 + k * sp) for k in range(5)]], 'x': [(80, 1320)], 'top': 40, 'bottom': h_img - 20}]
    res = reader.read_page(img, places)
    heads = sorted(res['heads'], key=lambda h: h['cx'])
    # Verify bent right-edge note (x ~ 1220) is read as space 1 (place rounds to -3), not line 2 (-2).
    bent_h = [h for h in heads if abs(h['cx'] - 1220) < 35]
    assert bent_h and round(bent_h[0]['place']) == -3, f"G5 curved-staff F4 misread: {bent_h}"
    # Verify same-stem chord at x ~ 750 propagates dot to both chord notes.
    chord_h = [h for h in heads if abs(h['cx'] - 750) < 35]
    assert len(chord_h) == 2 and all(h.get('dot') for h in chord_h), f'G6 chord dot propagation failed: {chord_h}'
    # Verify flush top-line note at x ~ 920 snaps to place +5 (space above staff), not +4 (top line).
    outer_h = [h for h in heads if abs(h['cx'] - 920) < 35]
    assert outer_h and round(outer_h[0]['place']) == 5, f'G12 outer-line snap failed: {outer_h}'


def test_r6_5f3_divisi_columns_m1_m2_and_stem_grid() -> None:
    """Verify R6.5F-3B fixes: hollow 2nd-interval divisi column merge, M1 multi-column dotted-half agreement,
    and M2 dual-stem dotted unison over-sum polyphonic balance."""
    from scorereader import music

    sp = 24.0
    staff = {'x0': 50.0, 'x1': 950.0, 'rows': [100.0 + k * sp for k in range(5)], 'system': 0, 'number': 0}
    # 1. Hollow 2nd-interval divisi merge in staff_columns (adjacent up-stems, <= 0.90*sp dx, touching heads)
    h1 = {'x0': 488, 'x1': 512, 'cx': 500.0, 'cy': 100.0, 'place': 8.0, 'hollow': True, 'dot': False,
          'stems': [{'direction': 'up', 'x': 514, 'end': 30, 'length': 70.0}], 'tails': {'up': 0}}
    h2 = {'x0': 508, 'x1': 532, 'cx': 518.0, 'cy': 114.0, 'place': 7.0, 'hollow': True, 'dot': False,
          'stems': [{'direction': 'up', 'x': 534, 'end': 40, 'length': 74.0}], 'tails': {'up': 0}}
    h3 = {'x0': 488, 'x1': 512, 'cx': 500.0, 'cy': 156.0, 'place': 3.0, 'hollow': True, 'dot': False,
          'stems': [{'direction': 'down', 'x': 486, 'end': 220, 'length': 64.0}], 'tails': {'down': 0}}
    bars_out = music.staff_columns(staff, [h1, h2, h3], [], sp)
    assert len(bars_out) == 1 and len(bars_out[0]) == 1 and len(bars_out[0][0]) == 3, (
        f'Hollow 2nd-interval divisi failed to merge into 1 column: {bars_out}')

    # 2. M1: same-staff multi-column dotted-half agreement (upper voice len 3, lower voice len 2 over 3-beat span -> 3)
    ev_u = {'x': 200.0, 'stem_x': 214.0, 'head': {'staff': 0, 'cx': 200.0, 'cy': 100.0, 'hollow': True, 'dot': True, 'stems': [{'direction': 'up'}]},
            'voice': 1, 'place': 4, 'length': Fraction(3)}
    ev_l = {'x': 200.0, 'stem_x': 186.0, 'head': {'staff': 0, 'cx': 200.0, 'cy': 148.0, 'hollow': True, 'dot': False, 'stems': [{'direction': 'down'}]},
            'voice': 2, 'place': 0, 'length': Fraction(2)}
    ev_u2 = {'x': 440.0, 'stem_x': 454.0, 'head': {'staff': 0, 'cx': 440.0, 'cy': 100.0, 'hollow': False, 'dot': False, 'stems': [{'direction': 'up'}]},
             'voice': 1, 'place': 4, 'length': Fraction(1)}
    ev_l2 = {'x': 440.0, 'stem_x': 426.0, 'head': {'staff': 0, 'cx': 440.0, 'cy': 148.0, 'hollow': False, 'dot': False, 'stems': [{'direction': 'down'}]},
             'voice': 2, 'place': 0, 'length': Fraction(1)}
    # Partner staff carries 3 quarter beats across the exact same multi-column span (200 -> 280 -> 360 -> 440).
    st1_cols = [
        [{'x': x, 'stem_x': x + 14.0, 'head': {'staff': 1, 'cx': x, 'cy': 220.0, 'hollow': False, 'dot': False, 'stems': [{'direction': 'up'}]},
          'voice': 1, 'place': 0, 'length': Fraction(1)},
         {'x': x, 'stem_x': x - 14.0, 'head': {'staff': 1, 'cx': x, 'cy': 260.0, 'hollow': False, 'dot': False, 'stems': [{'direction': 'down'}]},
          'voice': 2, 'place': -4, 'length': Fraction(1)}]
        for x in (200.0, 280.0, 360.0, 440.0)
    ]
    plans_m1 = {0: [[[ev_u, ev_l], [ev_u2, ev_l2]]], 1: [st1_cols]}
    music.agree_lengths(plans_m1, {0: [], 1: []}, sp)
    assert ev_l['length'] == Fraction(3), f'M1 dotted-half chord agreement failed: {ev_l["length"]}'

    # 3. M2: dual-stem dotted unison over-sum polyphonic balance in build_staff (undotting 3/2 -> 1 balances bar)
    h_uni = {'cx': 100.0, 'cy': 100.0, 'place': 0.0, 'hollow': False, 'dot': True, 'dot_sure': False, 'dot_near': True,
             'stems': [{'direction': 'up', 'x': 114}, {'direction': 'down', 'x': 86}], 'tails': {'up': 0, 'down': 0}, 'alt': None}
    h_u2 = {'cx': 160.0, 'cy': 100.0, 'place': 1.0, 'hollow': False, 'dot': False,
            'stems': [{'direction': 'up', 'x': 174}], 'tails': {'up': 0}, 'alt': None}
    h_l2 = {'cx': 220.0, 'cy': 120.0, 'place': -1.0, 'hollow': False, 'dot': False,
            'stems': [{'direction': 'down', 'x': 206}], 'tails': {'down': 1}, 'alt': None}
    e_u1 = {'x': 100.0, 'stem_x': 114.0, 'head': h_uni, 'voice': 1, 'place': 0, 'length': Fraction(3, 2)}
    e_l1 = {'x': 100.0, 'stem_x': 86.0, 'head': h_uni, 'voice': 2, 'place': 0, 'length': Fraction(3, 2)}
    e_u2 = {'x': 160.0, 'stem_x': 174.0, 'head': h_u2, 'voice': 1, 'place': 1, 'length': Fraction(1)}
    e_l2 = {'x': 220.0, 'stem_x': 206.0, 'head': h_l2, 'voice': 2, 'place': -1, 'length': Fraction(1, 2)}
    built = music.build_staff(staff, [h_uni, h_u2, h_l2], [], 'G', 0, sp, measures=[[[e_u1, e_l1], [e_u2], [e_l2]]])
    v1_lens = [n['length'] for n in built[0] if n['voice'] == 1]
    v2_lens = [n['length'] for n in built[0] if n['voice'] == 2]
    assert v1_lens == [Fraction(1), Fraction(1)] and v2_lens == [Fraction(3, 2), Fraction(1, 2)], (
        f'M2 polyphonic dotted-unison balance failed: v1={v1_lens} v2={v2_lens}')


def test_r6_5f4_wave5_voice_routing_and_audit_tiebreak() -> None:
    """Verify R6.5F Wave 5 fixes: M3 inverted chord voice repair, M4/M4B unison-tie whole-note splitting,
    and eval_printed identical-token DP alignment tie-breaking."""
    from scorereader import music
    from bench import eval_printed as ep

    sp = 24.0
    staff = {'x0': 50.0, 'x1': 950.0, 'rows': [100.0 + k * sp for k in range(5)], 'system': 0, 'number': 0}

    # 1. M3 Case B: pure 2-note vertically stacked chord with inverted stem directions gets un-inverted.
    # Need both voices present on staff so len(staff_voices) == 2.
    h_pre_u = {'x0': 188, 'x1': 212, 'cx': 200.0, 'cy': 100.0, 'place': 4.0, 'hollow': False, 'dot': False,
               'stems': [{'direction': 'up', 'x': 214, 'end': 30, 'length': 70.0}], 'tails': {'up': 0}}
    h_pre_d = {'x0': 188, 'x1': 212, 'cx': 200.0, 'cy': 148.0, 'place': 0.0, 'hollow': False, 'dot': False,
               'stems': [{'direction': 'down', 'x': 186, 'end': 220, 'length': 72.0}], 'tails': {'down': 0}}
    h_inv_hi = {'x0': 388, 'x1': 412, 'cx': 400.0, 'cy': 112.0, 'place': 3.0, 'hollow': False, 'dot': False,
                'stems': [{'direction': 'down', 'x': 386, 'end': 190, 'length': 78.0}], 'tails': {'down': 0}}
    h_inv_lo = {'x0': 390, 'x1': 414, 'cx': 402.0, 'cy': 148.0, 'place': 0.0, 'hollow': False, 'dot': False,
                'stems': [{'direction': 'up', 'x': 414, 'end': 70, 'length': 78.0}], 'tails': {'up': 0}}
    cols_m3 = music.staff_columns(staff, [h_pre_u, h_pre_d, h_inv_hi, h_inv_lo], [], sp)
    c2 = {ev['place']: ev['voice'] for ev in cols_m3[0][1]}
    assert c2 == {3: 1, 0: 2}, f'M3 Case B failed to un-invert vertically stacked chord voices: {c2}'

    # 2. M4 unison-tie voice set tracking: 4-note stemless whole chord (D4, A3, A3, F3) with unison A3 both tied
    #    followed by (D4, A3, F3, D3) keeps A3 in voice 1 so voice 1 continues the 4-bar tie.
    def _wh(cx: float, pl: float, ts: bool = False, te: bool = False) -> dict:
        return {'x0': int(cx - 12), 'x1': int(cx + 12), 'cx': cx, 'cy': 148.0 - 12.0 * pl,
                'place': pl, 'hollow': True, 'dot': False, 'stems': [], 'tails': {},
                'tie_start': ts, 'tie_stop': te}
    bar1_wh = [_wh(400.0, 7.0, ts=True), _wh(400.0, 3.94, ts=True), _wh(420.0, 3.96, ts=True), _wh(400.0, 2.0, ts=True)]
    bar2_wh = [_wh(600.0, 7.0, ts=True, te=True), _wh(600.0, 3.94, ts=True, te=True),
               _wh(600.0, 2.0, ts=True, te=True), _wh(600.0, 0.0, ts=True, te=False)]
    cols_m4 = music.staff_columns(staff, [h_pre_u, h_pre_d] + bar1_wh + bar2_wh, [300.0, 500.0], sp)
    b2_voices = {(ev['place'], ev['voice']) for ev in cols_m4[2][0]}
    assert (7, 1) in b2_voices and (4, 1) in b2_voices and (2, 2) in b2_voices and (0, 2) in b2_voices, (
        f'M4 unison-tie voice tracking failed: {b2_voices}')

    # 3. eval_printed._filter_masked_pairs identical-token DP alignment tie-breaker:
    #    undamaged beat 119 (B3/1) must keep its match instead of masked beat 120 (B3/1).
    exp = [(Fraction(119), Fraction(1), 59), (Fraction(120), Fraction(1), 59), (Fraction(121), Fraction(3), 59)]
    rd = [(Fraction(119), Fraction(1), 59, '1'), (Fraction(120), Fraction(3), 59, '1')]
    pairs = [(0, None), (1, 0), (2, 1)]
    ek, rk, pk, excl_e, excl_r = ep._filter_masked_pairs(exp, rd, pairs, [(Fraction(120), Fraction(120))])
    assert pk == [(0, 0), (1, 1)] and excl_e == 1 and excl_r == 0, (
        f'_filter_masked_pairs tie-breaker failed: pk={pk} excl=({excl_e},{excl_r})')


def test_h1_keys_clefs_and_shifted_staff() -> None:
    """Verify Milestone H1: 1-line-shifted staff recentering, full-width & proportional key voting, and cached levels."""
    from scorereader import staves, starts, classify

    # 1. _recenter_shifted: recovers a 5-line staff whose comb locked 1 line too high onto dense text.
    h, w, sp = 260, 900, 20.0
    img = np.zeros((h, w), dtype=np.uint8)
    true_ys = [100, 120, 140, 160, 180]
    for y in true_ys:
        img[y:y + 2, 80:820] = 1
    # Sparse text strokes 1 space above top line (at y=80, ~25% coverage).
    for x in range(120, 760, 40):
        img[79:82, x:x + 8] = 1
    shifted_staff = {
        'left': 80, 'right': 820, 'space': sp,
        'lines': [[[float(x), float(y)] for x in range(120, 781, 60)] for y in [80, 100, 120, 140, 160]],
    }
    fixed = staves._recenter_shifted(img, img, [shifted_staff])[0]
    got_ys = [round(staves.line_y(pts, 450.0), 1) for pts in fixed['lines']]
    for g, t in zip(got_ys, true_ys):
        assert abs(g - t) <= 1.5, f'_recenter_shifted failed: got {got_ys}, expected {true_ys}'

    # 2. vote_key full-width filter: short pasted 2-bar tail systems (< 55% max width) do not hijack page key.
    rows_tail = [
        {'clef': 'G', 'key': 0, 'key_clef': None, 'miss': 0.0, 'weak': False, 'gaps': 0, 'staff_width': 2000.0},
        {'clef': 'F', 'key': 0, 'key_clef': None, 'miss': 0.0, 'weak': False, 'gaps': 0, 'staff_width': 2000.0},
        {'clef': 'G', 'key': 0, 'key_clef': None, 'miss': 0.0, 'weak': False, 'gaps': 0, 'staff_width': 2000.0},
        {'clef': 'F', 'key': 0, 'key_clef': None, 'miss': 0.0, 'weak': False, 'gaps': 0, 'staff_width': 2000.0},
        {'clef': 'G', 'key': -1, 'key_clef': 'G', 'miss': 0.05, 'weak': False, 'gaps': 0, 'staff_width': 600.0},
        {'clef': 'F', 'key': -1, 'key_clef': 'F', 'miss': 0.05, 'weak': False, 'gaps': 0, 'staff_width': 600.0},
    ]
    assert starts.vote_key(rows_tail) == 0, f'short tail system hijacked key: {starts.vote_key(rows_tail)}'

    # 3. vote_key proportional KEY_LOST: 3 stray flats across 20 cleffed staves (< 22%) stay 0; 5 (>= 22%) vote -1.
    rows_20_few = [{'clef': 'G', 'key': 0, 'key_clef': None, 'miss': 0.0, 'weak': False, 'gaps': 0, 'staff_width': 2000.0}
                   for _ in range(17)] + [
                  {'clef': 'G', 'key': -1, 'key_clef': 'G', 'miss': 0.1, 'weak': False, 'gaps': 0, 'staff_width': 2000.0}
                   for _ in range(3)]
    assert starts.vote_key(rows_20_few) == 0, f'3/20 stray flats should stay key=0: {starts.vote_key(rows_20_few)}'
    rows_20_enough = rows_20_few[:15] + [
        {'clef': 'G', 'key': -1, 'key_clef': 'G', 'miss': 0.1, 'weak': False, 'gaps': 0, 'staff_width': 2000.0}
        for _ in range(5)
    ]
    assert starts.vote_key(rows_20_enough) == -1, f'5/20 clear flats should vote -1: {starts.vote_key(rows_20_enough)}'

    # 4. _cached_levels stores and reuses page_levels(grey) in layers['_page_levels'].
    dummy_layers = {'grey': np.full((64, 64), 240, dtype=np.uint8)}
    dummy_layers['grey'][:8, :8] = 20
    lv1 = classify._cached_levels(dummy_layers)
    assert '_page_levels' in dummy_layers and dummy_layers['_page_levels'] == lv1
    assert classify._cached_levels(dummy_layers) == lv1


def test_h2_handwritten_recovery_and_models() -> None:
    """Milestone H2: dual-specialist SymNet weights, italic ison deskew, Kazan zigzag rests, and sys0 meter guard."""
    import os
    from scorereader import classify, drone, meter, rests

    # 1. load_hand_weights respects SCOREREADER_SYMNET=off and loads symnet_hand.npz when enabled.
    old_sym = os.environ.get('SCOREREADER_SYMNET')
    try:
        os.environ['SCOREREADER_SYMNET'] = 'off'
        assert classify.load_hand_weights() is None
        os.environ.pop('SCOREREADER_SYMNET', None)
        if os.environ.get('SCOREREADER_HEADNET', '').lower() not in ('off', 'none', 'no', '0'):
            hw = classify.load_hand_weights()
            assert hw is not None and 'c5w' in hw, 'expected 5-conv residual symnet_hand.npz'
    finally:
        if old_sym is None:
            os.environ.pop('SCOREREADER_SYMNET', None)
        else:
            os.environ['SCOREREADER_SYMNET'] = old_sym

    # 2. Italic forward-slanted capital 'E' and 'D' recognized by drone.name_letter(), marcato '^' rejected.
    up_e = np.zeros((32, 24), dtype=bool)
    up_e[:, 2:6] = True
    up_e[0:4, 2:22] = True
    up_e[14:18, 2:18] = True
    up_e[28:32, 2:22] = True
    it_e = np.zeros((32, 34), dtype=bool)
    for y in range(32):
        shift = int(round(0.22 * (31 - y)))
        it_e[y, shift:shift + 24] = up_e[y]
    assert drone.name_letter(it_e) == 'E', f'italic E misread as {drone.name_letter(it_e)}'

    marc = np.zeros((28, 28), dtype=bool)
    cv2.line(marc.view(np.uint8), (3, 24), (14, 3), 1, 3)
    cv2.line(marc.view(np.uint8), (14, 3), (25, 24), 1, 3)
    assert drone.name_letter(marc) is None, f'marcato falsely read as {drone.name_letter(marc)}'

    # 3. Kazan 3-segment angular zigzag quarter rest shape accepted; solid vertical bar rejected.
    sp = 20.0
    zig = np.zeros((48, 26), dtype=np.uint8)
    pts = np.array([[5, 4], [21, 16], [5, 30], [22, 43]], np.int32)
    cv2.polylines(zig, [pts], False, 1, 3)
    assert rests._hand_zig_shape(zig > 0, sp), 'valid Kazan 3-segment zigzag rejected'
    bar = np.zeros((48, 12), dtype=np.uint8)
    bar[:, 4:8] = 1
    assert not rests._hand_zig_shape(bar > 0, sp), 'vertical bar falsely accepted as zigzag'

    # 4. _probe_sys0_meter cleanly returns None when SCOREREADER_HEADNET=off.
    old_hn = os.environ.get('SCOREREADER_HEADNET')
    try:
        os.environ['SCOREREADER_HEADNET'] = 'off'
        assert meter._probe_sys0_meter({'staves': []}, [], []) is None
    finally:
        if old_hn is None:
            os.environ.pop('SCOREREADER_HEADNET', None)
        else:
            os.environ['SCOREREADER_HEADNET'] = old_hn


def test_h3_handwritten_rhythms_dots_pitch_and_accidentals() -> None:
    """Milestone H3: bold triplet brackets, wider isolated hollow dots with barline guard, and note_signs staff_bars."""
    from scorereader import signs, symbols, triplets

    # 1. Bold handwritten triplet bracket arm (thickness ~0.36*space) is accepted by triplets._half().
    sp = 20.0
    arm_img = np.zeros((16, 40), dtype=np.uint8)
    arm_img[0:7, :] = 1       # 7px = 0.35*sp thick horizontal arm
    arm_img[0:15, 0:4] = 1    # left hook pointing down
    h = triplets._half(arm_img > 0, sp)
    assert h is not None and h['hook'] == 'left' and h['points'] == 'down', f'expected bold bracket arm, got {h}'

    # 2. Wider isolated hollow-note dot (dx=1.55*space) is recovered, but blocked by an intervening barline.
    bare = np.zeros((160, 260), dtype=np.uint8)
    staff = {'rows': [40.0 + k * sp for k in range(5)], 'space': sp, 'thick': 2.0, 'x0': 10, 'x1': 250}
    head = {'staff': 0, 'x0': 60, 'x1': 84, 'y0': 70, 'y1': 90, 'cx': 72.0, 'cy': 80.0,
            'place': 0.0, 'hollow': True, 'stems': [], 'tails': {}}
    # Crisp 6x6 dot centered at x = 84 + 1.55*20 = 115, y = 80
    bare[77:83, 112:118] = 1
    layers = {'bare': bare, 'ink': bare, 'black': bare, 'lines': np.zeros_like(bare), 'stems': np.zeros_like(bare),
              'holes': np.zeros_like(bare), 'space': sp, 'staves': [staff], 'head': (24, 20),
              'grey': np.full_like(bare, 255) - bare * 255}
    symbols.dots(layers, [head])
    assert head['dot'] is True, 'expected wider isolated hollow dot recovered'
    # Add a full-height barline between head x1=84 and dot x=112 -> must block the dot!
    bare_bar = bare.copy()
    bare_bar[40:122, 98:100] = 1
    layers_bar = dict(layers, bare=bare_bar, ink=bare_bar)
    head2 = dict(head, dot=False)
    symbols.dots(layers_bar, [head2])
    assert head2['dot'] is False, 'barline between hollow head and dot must block wider dot'

    # 3. note_signs accepts optional staff_bars parameter cleanly (default and HEADNET=off).
    empty_res = signs.note_signs(layers, 0, [head], 30.0, staff_bars=[99.0])
    assert isinstance(empty_res, list)


def test_h4_handwritten_meters_and_rests() -> None:
    """Milestone H4: handwritten zigzag quarter rests, diagonal bridging, and HEADNET=off clean fallback."""
    from scorereader import meter, rests

    # 1. _hand_zig_shape accepts slimmer handwritten zigzag rests (elbows >= 0.15*sp) and rejects vertical bars.
    sp = 20.0
    zig = np.zeros((56, 18), dtype=bool)
    for y in range(56):
        if y < 18:
            x = int(round(3 + 8 * (y / 17.0)))
        elif y < 38:
            x = int(round(11 - 8 * ((y - 18) / 19.0)))
        else:
            x = int(round(3 + 9 * ((y - 38) / 17.0)))
        zig[y, max(0, x - 1):min(18, x + 2)] = True
    assert rests._hand_zig_shape(zig, sp) is True, 'expected slim handwritten zigzag accepted'
    bar = np.zeros((56, 18), dtype=bool)
    bar[:, 7:11] = True
    assert rests._hand_zig_shape(bar, sp) is False, 'straight vertical bar must be rejected by _hand_zig_shape'

    # 2. quarter_rests with SCOREREADER_HEADNET=off must drop unconfirmed hand_zig / hand_zig_strict candidates cleanly.
    bare = np.zeros((160, 260), dtype=np.uint8)
    bare[52:108, 120:138] = zig.astype(np.uint8)
    staff = {'rows': [40.0 + k * sp for k in range(5)], 'space': sp, 'thick': 2.0, 'x0': 10, 'x1': 250, 'system': 0}
    layers = {'bare': bare, 'ink': bare, 'free': bare, 'lines': np.zeros_like(bare), 'stems': np.zeros_like(bare),
              'space': sp, 'staves': [staff]}
    old_hn = os.environ.get('SCOREREADER_HEADNET')
    try:
        os.environ['SCOREREADER_HEADNET'] = 'off'
        qr = rests.quarter_rests(layers, [30.0])
        assert all(not r.get('hand_zig') for r in qr), f'hand_zig must not survive without SymNet: {qr}'
        assert meter._probe_sys0_meter(layers, [{'clef': 'G', 'x0': 15.0, 'x1': 40.0, 'end': 40.0}], [40.0]) is None
    finally:
        if old_hn is None:
            os.environ.pop('SCOREREADER_HEADNET', None)
        else:
            os.environ['SCOREREADER_HEADNET'] = old_hn


def test_h5_handwritten_lyrics_and_lyricnet() -> None:
    """Milestone H5: handwritten lyric preprocessing (+->t, music masking, deskew) and pure-NumPy LyricNet."""
    from scorereader import lyricnet, ocr

    # 1. PLUS_T normalizes handwritten cross-bar '+ -> t' without clobbering valid words.
    known = {'the': 500, 'to': 500, 'theotokos': 100, 'holy': 200}
    syls = ocr._syllables([('+he', 10.0, 40.0, 75.0), ('+o', 50.0, 70.0, 75.0), ('+the', 80.0, 110.0, 75.0)],
                          known=known)
    texts = [s['text'] for s in syls]
    assert texts == ['the', 'to', 'the'], f'expected PLUS_T normalization [the, to, the], got {texts}'

    # 2. _mask_music erases a colliding notehead outside the lyric letter core and returns a valid crop.
    sp = 20.0
    crop = np.full((60, 180), 255, dtype=np.uint8)
    # Draw letter ink inside the band core (y=20..42) and a colliding notehead above (y=2..14, x=60..80)
    crop[22:40, 30:140] = 20
    crop[2:14, 60:80] = 0
    band = {'top': 118.0, 'bottom': 142.0, 'x0': 10.0, 'x1': 190.0}
    heads = [{'x0': 70.0, 'x1': 90.0, 'y0': 102.0, 'y1': 114.0, 'cx': 80.0, 'cy': 108.0, 'stems': []}]
    masked = ocr._mask_music(crop, band, top=100, first=10, heads=heads, bars={}, space=sp)
    assert masked is not None and masked.shape == crop.shape
    assert int((masked[2:14, 60:80] < 128).sum()) < int((crop[2:14, 60:80] < 128).sum()), 'expected notehead ink masked'
    assert int((masked[25:37, 35:135] < 128).sum()) > 100, 'lyric core ink must be preserved'

    # 3. _deskew_crop preserves shape and handles empty/valid crops cleanly.
    desk = ocr._deskew_crop(crop)
    assert desk.shape == crop.shape and desk.dtype == np.uint8

    # 4. LyricNet respects SCOREREADER_HEADNET=off and SCOREREADER_LYRICNET=off cleanly; runs pure-NumPy when enabled.
    old_hn = os.environ.get('SCOREREADER_HEADNET')
    old_ln = os.environ.get('SCOREREADER_LYRICNET')
    try:
        os.environ['SCOREREADER_HEADNET'] = 'off'
        assert lyricnet.load_weights() is None, 'HEADNET=off must disable LyricNet'
        assert lyricnet.read_line(crop, 0.0) == []
        os.environ.pop('SCOREREADER_HEADNET', None)
        os.environ['SCOREREADER_LYRICNET'] = 'off'
        assert lyricnet.load_weights() is None, 'LYRICNET=off must disable LyricNet'
        os.environ.pop('SCOREREADER_LYRICNET', None)
        if lyricnet.WEIGHTS_PATH.exists():
            w = lyricnet.load_weights()
            assert w is not None and 'gru0_f_wih' in w and 'head_w' in w
            exp_h = 16 * int(w['col_w'].shape[2])
            logits = lyricnet.forward_logits(np.full((exp_h, 64), 255, dtype=np.uint8), w)
            assert logits.shape == (16, lyricnet.NUM_CLASSES) and np.isfinite(logits).all()
    finally:
        if old_hn is None:
            os.environ.pop('SCOREREADER_HEADNET', None)
        else:
            os.environ['SCOREREADER_HEADNET'] = old_hn
        if old_ln is None:
            os.environ.pop('SCOREREADER_LYRICNET', None)
        else:
            os.environ['SCOREREADER_LYRICNET'] = old_ln


def test_h6_notenet_handdet_and_handwritten_omr() -> None:
    """Milestone H6: NoteNet v2, HandDetNet ResNet-FPN, HEADNET=off gating, and eval_printed extensions."""
    import os
    from scorereader import notenet, handdet
    from bench import eval_printed

    # 1. Synthetic 1-staff layers for NoteNet & HandDetNet end-to-end pure-NumPy inference checks.
    sp = 24.0
    h_img, w_img = 260, 640
    grey = np.full((h_img, w_img), 255, dtype=np.uint8)
    rows = [80.0 + i * sp for i in range(5)]
    for ry in rows:
        cv2.line(grey, (40, int(ry)), (600, int(ry)), 0, 2)
    cv2.ellipse(grey, (200, int(rows[2])), (11, 8), -20, 0, 360, 0, -1)
    cv2.line(grey, (210, int(rows[2])), (210, int(rows[2] - 3.0 * sp)), 0, 2)
    ink = (grey < 128).astype(np.uint8)
    bare = ink.copy()
    for ry in rows:
        bare[int(ry) - 1:int(ry) + 2, :185] = 0
        bare[int(ry) - 1:int(ry) + 2, 215:] = 0
    layers = {
        'grey': grey, 'ink': ink, 'bare': bare, 'holes': np.zeros_like(ink), 'space': sp,
        'staves': [{'rows': rows, 'x0': 40.0, 'x1': 600.0, 'space': sp, 'thick': 2.0, 'system': 0, 'number': 0}],
    }
    heads = [{'staff': 0, 'cx': 200.0, 'cy': rows[2], 'place': 0.0, 'hollow': False, 'stems': []}]

    old_hn = os.environ.get('SCOREREADER_HEADNET')
    old_nn = os.environ.get('SCOREREADER_NOTENET')
    old_hd = os.environ.get('SCOREREADER_HANDDET')
    try:
        # 2. SCOREREADER_HEADNET=off and individual env toggles cleanly disable NoteNet and HandDetNet.
        os.environ['SCOREREADER_HEADNET'] = 'off'
        assert notenet.load_weights() is None and notenet.predict(layers, heads) is None
        assert handdet.load_weights() is None and handdet.detect_page(layers) == []
        os.environ.pop('SCOREREADER_HEADNET', None)
        os.environ['SCOREREADER_NOTENET'] = 'off'
        os.environ['SCOREREADER_HANDDET'] = 'off'
        assert notenet.load_weights() is None and handdet.load_weights() is None
        os.environ.pop('SCOREREADER_NOTENET', None)
        os.environ.pop('SCOREREADER_HANDDET', None)

        # 3. Pure-NumPy NoteNet forward pass & probability invariants.
        patches = notenet.extract_patches(layers, heads)
        assert patches.shape == (1, 3, notenet.PATCH_H, notenet.PATCH_W) and patches.dtype == np.uint8
        if notenet.WEIGHTS_PATH.exists():
            nw = notenet.load_weights()
            assert nw is not None and 'stem_w' in nw and 'h_kind_w' in nw
            probs = notenet.predict(layers, heads, weights=nw)
            assert probs is not None
            for k, dim in (('kind', 4), ('dpitch', 5), ('dot', 2), ('flags', 3), ('acc', 4)):
                assert probs[k].shape == (1, dim) and np.isfinite(probs[k]).all()
                assert abs(float(probs[k][0].sum()) - 1.0) < 1e-4

        # 4. Pure-NumPy HandDetNet strip extraction, ResNet-FPN forward pass & peak decoding.
        strip3, meta3 = handdet.extract_staff_strip(layers, 0)
        assert strip3.shape[0] == 3 and strip3.shape[1] == handdet.STRIP_H and strip3.shape[2] % 8 == 0
        if handdet.WEIGHTS_PATH.exists():
            hw = handdet.load_weights()
            assert hw is not None and 'stem_w' in hw and 'head_w' in hw
            hd_ch = int(hw['stem_w'].shape[1])
            hd_out_ch = int(hw['head_w'].shape[0])
            hd_sh = int(round(float(hw['strip_h'][0]))) if 'strip_h' in hw else handdet.STRIP_H
            strip, meta = handdet.extract_staff_strip(layers, 0, in_ch=hd_ch, strip_h=hd_sh)
            assert strip.shape[0] == hd_ch and strip.shape[1] == hd_sh and strip.shape[2] % 8 == 0
            hm = handdet.forward_heatmaps(strip, hw)
            assert hm.shape == (hd_out_ch, hd_sh // 2, strip.shape[2] // 2)
            assert np.isfinite(hm).all() and float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
            peaks = handdet.decode_peaks(hm, meta, thresholds=(0.45,) * hd_out_ch)
            assert any(p['ch'] == 0 and abs(p['cx'] - 200.0) <= 12.0 and abs(p['cy'] - rows[2]) <= 12.0 for p in peaks), (
                f'HandDetNet missed synthetic quarter notehead: {peaks}'
            )
    finally:
        for var, val in (('SCOREREADER_HEADNET', old_hn), ('SCOREREADER_NOTENET', old_nn), ('SCOREREADER_HANDDET', old_hd)):
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val

    # 5. eval_printed._apply_audit supports scale_truth_len cleanly.
    c_in = {'id': 'scale-test', 'pages': [1], 'layout': [['soprano']]}
    t_in = {'parts': {'soprano': [{'at': '0', 'len': '1', 'midi': [60]}, {'at': '1', 'len': '1/2', 'midi': [62]}]},
            'rests': {'soprano': [{'at': '3/2', 'len': '1/2'}]}}
    _, t_out = eval_printed._apply_audit(c_in, t_in, {'scale_truth_len': '2'})
    assert t_out['parts']['soprano'][0]['len'] == '2' and t_out['parts']['soprano'][1]['at'] == '2'
    assert t_out['parts']['soprano'][1]['len'] == '1' and t_out['rests']['soprano'][0]['at'] == '3'


def test_vector_antiochian_fonts_and_ison_guards() -> None:
    """Covers Antiochian Western vector font upgrades, deduplication, CIDFont auto-detection, Ison guard, and ABC split."""
    from scorereader import vector
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import parse_abc

    # 1. SMuFL priority over Sonata (FinaleMaestro) and expanded Sonata/Special font classification.
    assert vector._is_smufl('ABCDEF+FinaleMaestro')
    assert vector._is_smufl('FinaleBroadway')
    assert vector._is_sonata('ABCDEF+OpusStd')
    assert vector._is_sonata('EngraverFontSet')
    assert vector._is_sonata('Tamburo')
    assert not vector._is_sonata('ABCDEF+OpusSpecialStd')
    assert not vector._is_sonata('MaestroTimes')
    assert vector._is_special_music('ABCDEF+OpusSpecialStd')
    # Bravura Dorico optical-size noteheads & /Encoding /Differences glyph-name map.
    assert (vector.SMUFL[0xF4BC], vector.SMUFL[0xF4BD], vector.SMUFL[0xF4BE]) == ('head whole', 'head half', 'head black')
    assert vector.GLYPH_NAMES['noteheads.s2'] == 'head black'
    assert vector.GLYPH_NAMES['accidentals.sharp'] == 'sharp'
    assert vector.GLYPH_NAMES['clefs.G'] == 'clef G'

    # 2. Fake pdfplumber page exercising: (a) duplicate overlapping sign dedup (Emmentaler double-drawn sharps),
    #    (b) anonymized CIDFont+F1 SMuFL auto-detection, (c) anonymized CIDFont+F2 PUA-Sonata auto-detection.
    class _FakePage:
        def __init__(self, chars: list[dict]):
            self.chars = chars
            self.page_obj = type('Obj', (), {'resources': {}})()

    def _mk_ch(fontname: str, text: str, x0: float, y: float, size: float = 20.0) -> dict:
        return {'fontname': fontname, 'text': text, 'x0': x0, 'x1': x0 + 6.0,
                'top': y - 5.0, 'bottom': y, 'y0': y, 'matrix': (1.0, 0.0, 0.0, 1.0, x0, y), 'size': size}

    fake_chars = [
        # Duplicate sharp within 0.2 pt -> must deduplicate to 1 sharp.
        _mk_ch('ABCDEF+FinaleMaestro', '\uE262', 100.0, 200.0),
        _mk_ch('ABCDEF+FinaleMaestro', '\uE262', 100.05, 200.03),
        # Anonymized SMuFL font (Microsoft Print to PDF CIDFont+F1)
        _mk_ch('CIDFont+F1', '\uE050', 80.0, 200.0),
        _mk_ch('CIDFont+F1', '\uE0A4', 140.0, 200.0),
        _mk_ch('CIDFont+F1', '\uE0A3', 180.0, 200.0),
        # Anonymized PUA-Sonata font (CIDFont+F2)
        _mk_ch('CIDFont+F2', '\uF026', 80.0, 300.0),
        _mk_ch('CIDFont+F2', '\uF0CF', 140.0, 300.0),
        _mk_ch('CIDFont+F2', '\uF0FA', 180.0, 300.0),
        # Sibelius OpusSpecial augmentation dot ('™')
        _mk_ch('OpusSpecialStd', '\u2122', 150.0, 200.0),
        # Plain text char
        _mk_ch('TimesNewRoman', 'A', 140.0, 235.0, size=11.0),
    ]
    signs, plain, music_fonts = vector._signs(_FakePage(fake_chars))
    assert sum(1 for s in signs if s['kind'] == 'sharp') == 1, f'duplicate sharp not deduplicated: {signs}'
    assert sum(1 for s in signs if s['kind'] == 'clef G') == 2, f'CIDFont auto-detection missed G clefs: {signs}'
    assert sum(1 for s in signs if s['kind'] == 'head black') == 2
    assert sum(1 for s in signs if s['kind'] == 'head half') == 2
    assert sum(1 for s in signs if s['kind'] == 'dot') == 1
    assert len(plain) == 1 and 'CIDFont+F1' in music_fonts and 'CIDFont+F2' in music_fonts

    # 3. Bracket-hook merged staff line (line 0 extends 4 pt left) still forms a valid 5-line staff.
    gap = 5.0
    level = [
        {'x0': 46.0, 'x1': 500.0, 'y': 100.0},  # top line with 4 pt left bracket hook
        {'x0': 50.0, 'x1': 500.0, 'y': 105.0},
        {'x0': 50.0, 'x1': 500.0, 'y': 110.0},
        {'x0': 50.0, 'x1': 500.0, 'y': 115.0},
        {'x0': 50.0, 'x1': 500.0, 'y': 120.0},
    ]
    st_signs = [{'kind': 'head black', 'x': 120.0, 'y': 110.0, 'x0': 117.0, 'x1': 123.0,
                 'top': 107.0, 'bottom': 113.0, 'size': 20.0, 'font': 'FinaleMaestro'}]
    staves = vector._staves(level, st_signs)
    assert len(staves) == 1 and abs(staves[0]['x0'] - 50.0) < 0.1, f'bracket-hook staff dropped: {staves}'

    # 4. music.py letter_mark ISON_LAST guard (no 'x0'/'x1' keys on synthetic ison head must not raise KeyError).
    staff = _dummy_staff()
    heads = [
        _dummy_head(200, 0, hollow=False, direction='up'),
        {'cx': 260.0, 'cy': 140.0, 'place': -4.0, 'hollow': True, 'stems': [], 'tails': {},
         'dot': False, 'letter_mark': True},
    ]
    built = build_staff(staff, heads, [], 'G', 0, 20.0)
    assert len(built) == 1 and len(built[0]) >= 1

    # 5. byzantine._split_std_durs splits long held Ison durations (e.g. 11 beats) into valid tied standard chunks,
    #    and stripped-ToUnicode Type0 TrueType GID maps decode Maestro/Anastasia/EZPsaltica CIDs cleanly.
    from scorereader import byzantine as byz_mod
    assert byz_mod._split_std_durs(Fraction(11)) == [Fraction(4), Fraction(4), Fraction(3)]
    assert byz_mod._split_std_durs(Fraction(7, 2)) == [Fraction(3), Fraction(1, 2)]
    assert vector.MAESTRO_GID[161] == 'head black' and vector.MAESTRO_GID[204] == 'head half'
    assert vector.ANASTASIA_GID[169] == 'head black' and vector.ANASTASIA_GID[31] == 'staff'
    assert byz_mod._ez_code('(cid:5)', byz_mod.EZ_GID_MAPS[('EZPsaltica', 212)]) == 0x31
    assert byz_mod._ez_code('(cid:3)', byz_mod.EZ_GID_MAPS[('EZPsaltica', 212)]) == -1  # space skipped

    # 6. All-rests tacet vector page emits whole-rest measures cleanly.
    tacet_signs = [
        {'kind': 'clef G', 'x': 55.0, 'y': 115.0, 'wide': 8.0, 'size': 20.0, 'text': '&'},
        {'kind': 'flat', 'x': 68.0, 'y': 110.0, 'wide': 4.0, 'size': 20.0, 'text': 'b'},
        {'kind': 'rest 4', 'x': 150.0, 'y': 105.0, 'wide': 6.0, 'size': 20.0, 'text': 'r'},
        {'kind': 'rest 4', 'x': 280.0, 'y': 105.0, 'wide': 6.0, 'size': 20.0, 'text': 'r'},
    ]
    tacet_res = vector._read(staves, tacet_signs, level, [], [], [], 'Tacet Test')
    assert tacet_res['musicxml'].count('<rest') == 2 and tacet_res['key'] == -1


def test_byzantine_neanes_ez_and_cli() -> None:
    """Verifies Neanes & St. Anthony EZ Byzantine decoding, lyrics, Ison splitting, cross-page state, and CLI flags."""
    import tempfile
    from scorereader import byzantine, cli
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import parse_abc

    # 1. _detect_family recognizes Neanes & EZ, and rejects Western pages using only EZFthora/EZSpecial-II.
    neanes_probe = [{'fontname': 'ABCDEF+Neanes', 'text': chr(0xE000)} for _ in range(12)]
    assert byzantine._detect_family(neanes_probe) == 'Neanes'
    ez_probe = ([{'fontname': 'ABCDEF+EZPsaltica', 'text': '\uF030'} for _ in range(6)]
                + [{'fontname': 'ABCDEF+EZSpecial-II', 'text': '\uF043'} for _ in range(6)])
    assert byzantine._detect_family(ez_probe) == 'EZ'
    west_ez_only = [{'fontname': 'ABCDEF+EZFthora', 'text': '\uF059'} for _ in range(12)]
    assert byzantine._detect_family(west_ez_only) is None, 'Western page with EZFthora only misclassified as EZ'

    def _mk_item(code: int, x0: float, y_bot: float, font: str = 'Neanes', size: float = 24.0, w: float = 12.0) -> dict:
        return {'x0': x0, 'x1': x0 + w, 'cx': x0 + w / 2, 'top': y_bot - size, 'bottom': y_bot,
                'size': size, 'font': font, 'code': code, 'text': chr(code) if code < 0x110000 else ''}

    # 2. Full Neanes decoding: Tone 1 on Pa (D4, Bb), klasma, running elaphron (0xE025+0xE219),
    #    oligon+kentemata (0xE083), yphesis flat, fthora modulation, ison indicator, barline, and lyrics.
    header_n = [_mk_item(0xE2F1, 100, 80), _mk_item(0xF003, 115, 80), _mk_item(0xE2E1, 130, 80)]
    mel_n = [
        _mk_item(0xE000, 100, 160), _mk_item(0xE265, 102, 145),        # Pa (D4), ison=Pa, len=1
        _mk_item(0xE001, 140, 160), _mk_item(0xE0D0, 141, 148),        # Vou (E4), klasma -> len=2
        _mk_item(0xE001, 180, 160),                                     # Ga (F4), len=1 -> gorgon turns to 0.5
        _mk_item(0xE025, 220, 160), _mk_item(0xE219, 221, 160),        # running elaphron -> E4 (0.5), D4 (1.0)
        _mk_item(0xE083, 260, 160),                                     # oligon+kentemata -> E4 (1.0), F4 (1.0)
        _mk_item(0xE210, 290, 160),                                     # barline
        _mk_item(0xE003, 310, 160), _mk_item(0xE200, 314, 148),        # +2 -> A4 with yphesis flat -> Ab4 (68)
        _mk_item(0xE198, 350, 148), _mk_item(0xE024, 350, 160),        # Hard Chromatic Pa fthora + elaphron (-2) -> F#4 (66)
    ]
    rows_n = byzantine._cluster_rows(header_n + mel_n)
    assert byzantine._is_header_row(rows_n[0], 'Neanes') and not byzantine._is_header_row(rows_n[1], 'Neanes')
    base_dia, scale, label, explicit = byzantine._parse_mode_header(rows_n[0]['items'], 'Neanes', 'Tone 1')
    assert (base_dia, scale, label, explicit) == (29, 'diatonic_pa', 'Tone 1', True)
    evs_n, state_n = byzantine._attach_modifiers_and_emit([rows_n[1]], 'Neanes', base_dia, scale, explicit_pitch=explicit)
    assert [e['midi'] for e in evs_n] == [62, 64, 65, 64, 62, 64, 65, 68, 66], f'bad Neanes pitches: {[e["midi"] for e in evs_n]}'
    assert [e['length'] for e in evs_n] == [
        Fraction(1), Fraction(2), Fraction(1, 2), Fraction(1, 2), Fraction(1),
        Fraction(1), Fraction(1), Fraction(1), Fraction(1),
    ], f'bad Neanes durations: {[e["length"] for e in evs_n]}'
    words_n = [
        {'text': 'L', 'x0': 65.0, 'x1': 90.0, 'top': 132.0, 'bottom': 182.0},   # illuminated drop-cap initial
        {'text': 'ord', 'x0': 96.0, 'x1': 116.0, 'top': 170.0, 'bottom': 182.0},
        {'text': 'have', 'x0': 136.0, 'x1': 156.0, 'top': 170.0, 'bottom': 182.0},
        {'text': 'mer-', 'x0': 176.0, 'x1': 196.0, 'top': 170.0, 'bottom': 182.0},
        {'text': '-cy', 'x0': 216.0, 'x1': 236.0, 'top': 170.0, 'bottom': 182.0},
    ]
    byzantine._attach_lyrics(evs_n, [rows_n[1]], words_n)
    assert [e['lyric'] for e in evs_n[:4]] == ['Lord', 'have', 'mer', 'cy']
    # Verify Neanes contextual fthora & compound glyphs (0xE08B 3-note, 0xE0FC argon, 0xE199 on Ga vs Di, C4 nat vs C#5)
    assert byzantine._resolve_neanes_fthora(0xE199, 31, 'soft_chromatic') == 'soft_chromatic_ga'
    assert byzantine._resolve_neanes_fthora(0xE199, 32, 'hard_chromatic_pa') == 'hard_chromatic_di'
    assert byzantine._resolve_neanes_fthora(0xE1C5, 33, 'diatonic_pa') == 'zygos'
    assert byzantine._dia_to_pitch(28, byzantine.SCALES['hard_chromatic_pa'][1]) == ('C', 0, 4, 60)
    assert byzantine._dia_to_pitch(35, byzantine.SCALES['hard_chromatic_pa'][1]) == ('C', 1, 5, 73)
    key_fifths, amap = byzantine.SCALES[scale]
    parts_n, names_n, flat_n = byzantine._build_bars_and_ison(evs_n, key_fifths, amap)
    assert names_n == {1: 'Ison'} and len(parts_n) == 2
    xml_n = musicxml(parts_n, 'Neanes Unit', names_n)
    root_n = ET.fromstring(xml_n)
    assert not [n for n in root_n.findall('.//note') if n.find('type') is None and n.find('rest') is None], (
        'Neanes MusicXML emitted typeless pitched note')
    parse_abc(to_abc(parts_n, 'Neanes Unit', names_n), strict_meter=False)

    # 3. Full EZ decoding: backstrike modifiers ('1'+'~'=+2 single note, 'a'=klasma, 'S'=gorgon, EZFthora ')' natural B),
    #    plus EZ overlapping lyric y-band (w['top'] above neume bottom_med, w['bottom'] below).
    header_e = [
        _mk_item(0x68, 100, 80, font='EZSpecialII', size=20.0),
        _mk_item(0x72, 112, 80, font='EZSpecialII', size=20.0),  # Tone 4
        _mk_item(0x4D, 124, 80, font='EZOxeia', size=20.0),      # Di (G4 = 32)
    ]
    mel_e = [
        _mk_item(0x30, 100, 160, font='EZPsaltica', size=20.0),                  # ison -> G4 (67)
        _mk_item(0x4D, 112, 160, font='EZSpecialII', size=20.0, w=0.0),          # backstrike ison Di (G4)
        _mk_item(0x31, 140, 160, font='EZPsaltica', size=20.0),                  # oligon (+1)
        _mk_item(0x7E, 152, 160, font='EZPsaltica', size=20.0, w=0.0),           # backstrike '~' -> total +2 -> B4 (71)
        _mk_item(0x4A, 152, 160, font='EZFthora', size=20.0, w=0.0),             # 'J' Diatonic Di -> natural B4
        _mk_item(0x61, 152, 160, font='EZPsaltica', size=20.0, w=0.0),           # 'a' klasma -> len=2
        _mk_item(0x21, 180, 160, font='EZPsaltica', size=20.0),                  # apostrophos (-1) -> A4 (69)
        _mk_item(0x21, 220, 160, font='EZPsaltica', size=20.0),                  # apostrophos (-1) -> G4 (67)
        _mk_item(0x53, 232, 160, font='EZPsaltica', size=20.0, w=0.0),           # 'S' gorgon -> prev+curr = 0.5, 0.5
    ]
    rows_e = byzantine._cluster_rows(header_e + mel_e)
    ebase, escale, elabel, eexp = byzantine._parse_mode_header(rows_e[0]['items'], 'EZ', 'Tone 4')
    assert (ebase, escale, elabel, eexp) == (32, 'diatonic_di', 'Tone 4', True)
    evs_e, state_e = byzantine._attach_modifiers_and_emit([rows_e[1]], 'EZ', ebase, escale, explicit_pitch=eexp)
    assert [e['midi'] for e in evs_e] == [67, 71, 69, 67], f'bad EZ pitches: {[e["midi"] for e in evs_e]}'
    assert [e['length'] for e in evs_e] == [Fraction(1), Fraction(2), Fraction(1, 2), Fraction(1, 2)], (
        f'bad EZ durations: {[e["length"] for e in evs_e]}')
    # Overlapping EZ lyric y-band (row top=140, bot=160, lyrics top=152, bot=164)
    words_e = [
        {'text': 'As', 'x0': 98.0, 'x1': 114.0, 'top': 152.0, 'bottom': 164.0},
        {'text': 'ma-', 'x0': 138.0, 'x1': 156.0, 'top': 152.0, 'bottom': 164.0},
        {'text': '-ny', 'x0': 178.0, 'x1': 196.0, 'top': 152.0, 'bottom': 164.0},
    ]
    byzantine._attach_lyrics(evs_e, [rows_e[1]], words_e)
    assert [e['lyric'] for e in evs_e[:3]] == ['As', 'ma', 'ny'], f'EZ overlapping lyrics missed: {[e["lyric"] for e in evs_e]}'
    parts_e, names_e, _ = byzantine._build_bars_and_ison(evs_e, 0, {})
    ET.fromstring(musicxml(parts_e, 'EZ Unit', names_e))
    parse_abc(to_abc(parts_e, 'EZ Unit', names_e), strict_meter=False)

    # 3b. EZ Round 1-3 regressions: strict backstrike non-stealing, zero-step marks ('"', '[', ']', S1:'H'),
    #     '_' syneches elaphron (-1,-1 with gorgon), S1:'u' (+4,+1), contextual EZFthora ('@', ')'),
    #     dotted-right gorgon ('S'+':'), and mid-page mode header reset!
    def _mk_ez(code, x0, y_bot, font='EZPsaltica', w=20.0, _ord=0):
        it = _mk_item(code, x0, y_bot, font=font, size=20.0, w=w)
        it['_ord'] = _ord
        return it

    row_ez2 = byzantine._cluster_rows([
        _mk_ez(0x31, 100.0, 160, w=20.0, _ord=0),               # '1' (+1 -> D4=62)
        _mk_ez(0x61, 120.0, 160, w=0.0, _ord=1),                # 'a' klasma -> 2.0 (next note only 0.3 pt away!)
        _mk_ez(0x31, 120.3, 160, w=20.0, _ord=2),               # '1' (+1 -> E4=64), must NOT steal 'a'!
        _mk_ez(0x22, 140.3, 160, w=0.0, _ord=3),                # '"' zero-step expression mark (0 notes!)
        _mk_ez(0x5B, 140.4, 160, w=0.0, _ord=4),                # '[' omalon (0 notes!)
        _mk_ez(0x5D, 140.5, 160, w=0.0, _ord=5),                # ']' zero-step (0 notes!)
        _mk_ez(0x48, 140.6, 160, font='EZSpecialI', w=0.0, _ord=6),  # S1:'H' (0 notes!)
        _mk_ez(0x5F, 145.0, 160, w=25.0, _ord=7),               # '_' syneches elaphron -> D4(0.5), C4(1.0) & prev E4=0.5
        _mk_ez(0x75, 175.0, 160, font='EZSpecialI', w=30.0, _ord=8), # S1:'u' (+4, +1 -> G4=67, A4=69)
        _mk_ez(0x21, 210.0, 160, w=15.0, _ord=9),               # '!' (-1 -> G4=67)
        _mk_ez(0x53, 225.0, 160, w=0.0, _ord=10),               # 'S' + ':' -> dotted-right gorgon (prev=0.5, curr=1.5)
        _mk_ez(0x3A, 225.1, 160, w=0.0, _ord=11),
    ])[0]
    mid_hdr = byzantine._cluster_rows([
        _mk_ez(0x68, 200.0, 260, font='EZSpecialII', w=15.0, _ord=20),
        _mk_ez(0x75, 215.0, 260, font='EZSpecialII', w=15.0, _ord=21),  # Grave Mode (Tone 7 -> Ga=F4, Bb)
        _mk_ez(0x4E, 230.0, 260, font='EZOxeia', w=15.0, _ord=22),      # Ga (F4=31)
        _mk_ez(0x29, 245.0, 260, font='EZFthora', w=0.0, _ord=23),      # ')' on Ga -> grave (Bb)!
    ])[0]
    mid_hdr['_mid_header'] = True
    row_ez3 = byzantine._cluster_rows([
        _mk_ez(0x33, 100.0, 340, w=20.0, _ord=30),               # '3' (+3 from F4 -> Bb4=70!)
    ])[0]
    evs_ez2, _ = byzantine._attach_modifiers_and_emit([row_ez2, mid_hdr, row_ez3], 'EZ', 28, 'diatonic_ni', explicit_pitch=True)
    assert [e['midi'] for e in evs_ez2] == [62, 64, 62, 60, 67, 69, 67, 70], f'bad EZ R1-3 pitches: {[e["midi"] for e in evs_ez2]}'
    assert [e['length'] for e in evs_ez2] == [
        Fraction(2), Fraction(1, 2), Fraction(1, 2), Fraction(1), Fraction(1), Fraction(1, 2), Fraction(3, 2), Fraction(1),
    ], f'bad EZ R1-3 durs: {[e["length"] for e in evs_ez2]}'
    assert byzantine._resolve_ez_fthora(0x40, 32, 'diatonic_di') == 'soft_chromatic'
    assert byzantine._resolve_ez_fthora(0x40, 33, 'diatonic_pa') == 'soft_chromatic_ke'
    assert byzantine._resolve_ez_fthora(0x29, 31, 'diatonic_ni') == 'grave'
    assert byzantine._resolve_ez_fthora(0x29, 34, 'diatonic_di') == 'diatonic_ga'
    assert byzantine._resolve_ez_fthora(0x29, 28, 'grave') == 'diatonic_ni'

    # 4. Cross-page state continuity + join_pages alignment across 2 Byzantine pages.
    p2_evs, _ = byzantine._attach_modifiers_and_emit(
        [byzantine._cluster_rows([_mk_item(0xE001, 100, 160)])[0]],
        'Neanes', state_n['dia'], state_n['scale'], state_n['ison'], explicit_pitch=True,
    )
    assert p2_evs[0]['dia'] == state_n['dia'] + 1 and p2_evs[0]['ison_mark'] == state_n['ison']
    p2_parts, p2_names, _ = byzantine._build_bars_and_ison(p2_evs, key_fifths, amap)
    joined_parts, joined_names = join_pages([
        {'parts': parts_n, 'names': names_n, 'key': key_fifths},
        {'parts': p2_parts, 'names': p2_names, 'key': key_fifths},
    ])
    assert len(joined_parts) == 2 and joined_names.get(1) == 'Ison'
    assert len(joined_parts[0]) == len(parts_n[0]) + len(p2_parts[0])

    # 5. CLI --notation byzantine error codes on missing file (exit 2) and blank PNG (exit 1).
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / 'out'
        assert cli.main(['read', str(Path(td) / 'missing.pdf'), '--notation', 'byzantine', '--out', str(out_dir)]) == 2
        png = Path(td) / 'blank.png'
        cv2.imwrite(str(png), np.full((64, 64), 255, np.uint8))
        assert cli.main(['read', str(png), '--notation', 'byzantine', '--out', str(out_dir)]) == 1


def test_ez_byzantine_accuracy_fixes() -> None:
    """Covers St. Anthony EZ pitch, interval, chromatic fthora/accidental, temporal, and multi-page header fixes."""
    import xml.etree.ElementTree as ET
    from scorereader import byzantine
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import parse_abc

    def _mk(code: int, x0: float, y: float = 160.0, font: str = 'EZPsaltica', w: float = 18.0, _ord: int = 0) -> dict:
        return {'x0': x0, 'x1': x0 + w, 'cx': x0 + w / 2, 'top': y - 20.0, 'bottom': y,
                'size': 20.0, 'font': font, 'code': code, 'text': '', '_ord': _ord}

    # 1. Mode text parsing: word boundaries prevent '© 2005' from turning 'Plagal First Mode' into Plagal 2,
    #    and 4x fake-bold stamped text ('FFFFoooouuuurrrrtttthhhh MMMMooooddddeeee') collapses cleanly.
    assert byzantine._parse_mode_text('Plagal First Mode - Text © 2005') == (29, 'diatonic_pa', 'Plagal 1')
    assert byzantine._parse_mode_text('Orthros FFFFoooouuuurrrrtttthhhh MMMMooooddddeeee') == (32, 'diatonic_di', 'Tone 4')
    assert byzantine.EZ_GID_MAPS[('EZSpecialII', 170)][9] == 0x45
    assert byzantine.EZ_GID_MAPS[('EZSpecialII', 170)][14] == 0x75

    # 2. Octave-aware EZ martyriai ('/' low on Di/Ke/Zo, high on Ni..Ga; EZSpecialI dedicated low martyriai)
    assert byzantine._ez_martyria_dia(0x2E, True, 'EZPsaltica') == 27   # Low Zo (B3)
    assert byzantine._ez_martyria_dia(0x63, True, 'EZPsaltica') == 35   # High Ni (C5)
    assert byzantine._ez_martyria_dia(0x6D, False, 'EZSpecialI') == 25  # Low Di (G3)
    assert not byzantine._has_ez_mode_signature([_mk(0x78, 50.0, font='EZSpecialI'), _mk(0x76, 480.0)])
    assert byzantine._has_ez_mode_signature([_mk(0x68, 50.0, font='EZSpecialII'), _mk(0x64, 65.0, font='EZSpecialII')])

    # 3. Quantity & temporal decoding:
    #    - 'Q' (0x51 -> -1) + 0x91 ('half_self', does NOT halve predecessor!)
    #    - 'P' (0, +1) + S1:'H' ('heteron_2note' -> 0.25, 0.75)
    #    - 'o' (+1, +1) + 'g' ('argon_gorgon' -> prev becomes 0.5 or stays, Wait: test after 1.0 note -> 0.5, 0.5, 2.0)
    #    - '!' + ':' + '}' ('antikenoma' consumes hapli +1 and shields from following 'S' gorgon!)
    #    - 1-note 'D' ('digorgon' -> prev=0.5, curr=0.25, next=0.25)
    #    - 'T' (0x54 -> -3, +1), '&' (0x26 -> -7), S1:'O' (0x4F -> -1, -1)
    r_dur = byzantine._cluster_rows([
        _mk(0x30, 20.0, _ord=0),                                # 0: G4 (1.0)
        _mk(0x51, 45.0, _ord=1),                                # 1: 'Q' (-1 -> F4), 0x91 -> 0.5 (prev stays 1.0!)
        _mk(0x91, 63.0, w=0.0, _ord=2),
        _mk(0x50, 70.0, _ord=3),                                # 2,3: 'P' (0,+1 -> F4, G4) + S1:'H' -> (0.25, 0.75)
        _mk(0x48, 88.0, font='EZSpecialI', w=0.0, _ord=4),
        _mk(0x30, 95.0, _ord=5),                                # 4: G4 (1.0 -> halved to 0.5 by argon 'g'!)
        _mk(0x6F, 120.0, _ord=6),                               # 5,6: 'o' (+1,+1 -> A4, B4) + 'g' -> (0.5, 2.0)
        _mk(0x67, 138.0, w=0.0, _ord=7),
        _mk(0x21, 145.0, _ord=8),                               # 7: '!' (-1 -> A4) + ':' + '}' -> 1.0 (_antikenoma=True)
        _mk(0x3A, 163.0, w=0.0, _ord=9),
        _mk(0x7D, 163.1, w=0.0, _ord=10),
        _mk(0x21, 170.0, _ord=11),                              # 8: '!' (-1 -> G4) + 'S' -> 0.5 (prev A4 shielded -> stays 1.0!)
        _mk(0x53, 188.0, w=0.0, _ord=12),
        _mk(0x33, 195.0, _ord=13),                              # 9: '3' (+3 -> C5, halved to 0.5 by following 1-note 'D'!)
        _mk(0x21, 220.0, _ord=14),                              # 10: '!' (-1 -> B4) + 'D' -> 0.25, next becomes 0.25!
        _mk(0x44, 238.0, w=0.0, _ord=15),
        _mk(0x60, 245.0, _ord=16),                              # 11: '`' (+1 -> C5, 0.25 from digorgon!)
        _mk(0x54, 270.0, _ord=17),                              # 12,13: 'T' (-3, +1 -> G4, A4)
        _mk(0x26, 295.0, _ord=18),                              # 14: '&' (-7 -> A3)
        _mk(0x37, 320.0, _ord=19),                              # 15: '7' (+7 -> A4)
        _mk(0x4F, 345.0, font='EZSpecialI', _ord=20),           # 16,17: S1:'O' (-1, -1 -> G4, F4)
    ])[0]
    evs_d, _ = byzantine._attach_modifiers_and_emit([r_dur], 'EZ', 32, 'diatonic_di', explicit_pitch=True)
    assert [e['dia'] for e in evs_d] == [32, 31, 31, 32, 32, 33, 34, 33, 32, 35, 34, 35, 32, 33, 26, 33, 32, 31]
    assert [e['length'] for e in evs_d[:12]] == [
        Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(3, 4),
        Fraction(1, 2), Fraction(1, 2), Fraction(2), Fraction(1), Fraction(1, 2),
        Fraction(1, 2), Fraction(1, 4), Fraction(1, 4),
    ], f'bad EZ R4 durations: {[e["length"] for e in evs_d[:12]]}'

    # 4. Fthorai, 2-morion diesis '+', compound low diesis '}', Chrysanthine Zo attraction, mid-page martyria & 2-pass reanchor:
    assert byzantine._resolve_ez_fthora(0x30, 34, 'hard_chromatic_pa') == 'diatonic_ga'
    assert byzantine._resolve_ez_fthora(0x77, 29, 'hard_chromatic_pa') == 'soft_chromatic'
    assert byzantine._resolve_ez_fthora(0x59, 31, 'diatonic_ni') == 'soft_chromatic_ga'
    assert byzantine._resolve_ez_fthora(0x38, 32, 'diatonic_pa') == 'zygos'
    assert byzantine._resolve_ez_fthora(0x35, 33, 'diatonic_ni') == 'diatonic_pa'

    r_mod = byzantine._cluster_rows([
        _mk(0x31, 20.0, _ord=0),                                # +1 from D4(29) -> E4(30); '+' ignored on E! -> midi 64
        _mk(0x2B, 38.0, font='EZFthora', w=0.0, _ord=1),
        _mk(0x31, 45.0, _ord=2),                                # +1 -> F4(31); '+' sharpens F -> F#4 (midi 66)
        _mk(0x2B, 63.0, font='EZFthora', w=0.0, _ord=3),
        _mk(0x29, 70.0, _ord=4),                                # ')' (-1, -1 -> E4, D4) + low diesis '}' -> E4(64), D#4(63)!
        _mk(0x7D, 88.0, font='EZFthora', w=0.0, _ord=5),
        _mk(0x74, 95.0, _ord=6),                                # 't' (+5 -> B4=34), followed by C5 -> natural B4(71) attraction!
        _mk(0x31, 120.0, _ord=7),                               # '1' (+1 -> C5=35, midi 72)
    ])[0]
    mid_mart = byzantine._cluster_rows([
        _mk(0x76, 400.0, y=240.0, _ord=10),                     # Standalone mid-page martyria 'v' (Pa = D4 = 29)
        _mk(0x56, 415.0, y=240.0, w=0.0, _ord=11),
    ])[0]
    assert byzantine._is_mid_martyria_row(mid_mart, 'EZ')
    mid_mart['_mid_martyria'] = True
    r_stanza2 = byzantine._cluster_rows([
        _mk(0x33, 20.0, y=320.0, _ord=20),                      # +3 from reset Pa(29) -> G4(32, midi 67)!
    ])[0]
    evs_m, _ = byzantine._attach_modifiers_and_emit(
        [r_mod, mid_mart, r_stanza2], 'EZ', 29, 'diatonic_pa', explicit_pitch=True, mode_label='Plagal 1',
    )
    assert [e['midi'] for e in evs_m] == [64, 66, 64, 63, 71, 72, 67], f'bad EZ modal pitches: {[e["midi"] for e in evs_m]}'

    # Headerless 2-pass re-anchoring shifts notes BEFORE and AFTER the first martyria cleanly:
    r_hdrless = byzantine._cluster_rows([
        _mk(0x30, 20.0, _ord=0),                                # guessed Pa(29), true Di(32)
        _mk(0x21, 45.0, _ord=1),                                # -1 -> Ga(31)
        _mk(0x31, 70.0, _ord=2),                                # +1 -> Di(32)
        _mk(0x6D, 90.0, _ord=3),                                # inline martyria 'm' = Di (32, +3 from guessed 29!)
        _mk(0x31, 120.0, _ord=4),                               # +1 -> Ke(33) AFTER martyria must also be shifted!
    ])[0]
    evs_hl, st_hl = byzantine._attach_modifiers_and_emit([r_hdrless], 'EZ', 29, 'diatonic_di', explicit_pitch=False)
    assert [e['dia'] for e in evs_hl] == [32, 31, 32, 33] and st_hl['dia'] == 33
    parts_m, names_m, _ = byzantine._build_bars_and_ison(evs_m, -1, {'B': -1})
    ET.fromstring(musicxml(parts_m, 'EZ Accuracy Fixes', names_m))
    parse_abc(to_abc(parts_m, 'EZ Accuracy Fixes', names_m), strict_meter=False)


def test_scanned_byzantine_cnn_geom_and_cli() -> None:
    """Self-contained check for scorereader.byz_scan: segmentation, pure-NumPy byznet CNN,
    Viterbi martyria correction, --headnet off geometric fallback, and CLI --notation auto/byzantine on PNGs."""
    import os
    import tempfile
    import xml.etree.ElementTree as ET
    from scorereader import byz_scan, cli
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import parse_abc

    # Draw a crisp synthetic 3-row Byzantine score image (no 5-line staves!) with Oligons, Isons, Apostrophoi, barlines
    img = np.full((1100, 1400), 255, dtype=np.uint8)
    for row_y in (220, 480, 740):
        x = 140
        for kind in ('ison', 'oligon', 'oligon', 'apost', 'bar', 'oligon', 'apost', 'ison'):
            if kind == 'ison':
                cv2.ellipse(img, (x + 28, row_y + 2), (24, 9), 0, 180, 360, 0, 5)
                cv2.line(img, (x + 4, row_y + 4), (x + 52, row_y + 4), 0, 5)
                x += 120
            elif kind == 'oligon':
                cv2.line(img, (x, row_y + 4), (x + 56, row_y + 4), 0, 7)
                x += 120
            elif kind == 'apost':
                cv2.ellipse(img, (x + 14, row_y + 2), (14, 14), 0, -40, 130, 0, 6)
                x += 105
            elif kind == 'bar':
                cv2.line(img, (x + 6, row_y - 24), (x + 6, row_y + 26), 0, 4)
                x += 65

    # 1. Verify segmentation & Byzantine detection (and rejection of blank image)
    assert not byz_scan.is_byzantine_image(np.full((400, 400), 255, np.uint8))
    seg = byz_scan.segment_byzantine_image(img, deskew=False)
    assert len(seg['rows']) == 3, f'expected 3 Byzantine rows, got {len(seg["rows"])}'
    assert byz_scan.is_byzantine_image(img, seg)

    # 2. Verify Viterbi phrase correction fixes a 1-step uncertain error to land on target martyria pitch class
    probs = np.full((3, len(byz_scan.STEP_CLASSES)), 1e-4, dtype=np.float32)
    probs[0, byz_scan.STEP_TO_ID[(1,)]] = 0.95
    probs[1, byz_scan.STEP_TO_ID[(1,)]] = 0.52
    probs[1, byz_scan.STEP_TO_ID[(2,)]] = 0.45   # #2 candidate fixes +1 -> +2 to hit target pc!
    probs[2, byz_scan.STEP_TO_ID[(0,)]] = 0.95
    fixed = byz_scan._viterbi_phrase(probs, start_pc=0, target_pc=3)
    assert fixed == [byz_scan.STEP_TO_ID[(1,)], byz_scan.STEP_TO_ID[(2,)], byz_scan.STEP_TO_ID[(0,)]], f'bad viterbi: {fixed}'

    # 3. Verify CNN path (byznet.npz) AND geometric fallback (--headnet off) both produce valid MusicXML + ABC
    assert byz_scan.DEFAULT_WEIGHTS.is_file(), f'missing {byz_scan.DEFAULT_WEIGHTS}'
    prev_hn = os.environ.get('SCOREREADER_HEADNET')
    try:
        os.environ.pop('SCOREREADER_HEADNET', None)
        res_cnn = byz_scan.read_byzantine_image(img, title='Synth Byz CNN', page_text='Tone 1')
        assert res_cnn is not None and res_cnn['byzantine_family'] == 'scanned-cnn' and len(res_cnn['notes']) >= 12
        ET.fromstring(res_cnn['musicxml'])
        parse_abc(to_abc(res_cnn['parts'], 'Synth Byz CNN', res_cnn['names']), strict_meter=False)

        os.environ['SCOREREADER_HEADNET'] = 'off'
        res_geom = byz_scan.read_byzantine_image(img, title='Synth Byz Geom', page_text='Tone 1')
        assert res_geom is not None and res_geom['byzantine_family'] == 'scanned-geom' and len(res_geom['notes']) >= 12
        ET.fromstring(res_geom['musicxml'])
        parse_abc(to_abc(res_geom['parts'], 'Synth Byz Geom', res_geom['names']), strict_meter=False)

        # 4. Verify CLI read on PNG works under BOTH --notation byzantine AND --notation auto!
        os.environ.pop('SCOREREADER_HEADNET', None)
        with tempfile.TemporaryDirectory() as td:
            png_p = Path(td) / 'byz_scan.png'
            cv2.imwrite(str(png_p), img)
            out1 = Path(td) / 'out_byz'
            out2 = Path(td) / 'out_auto'
            assert cli.main(['read', str(png_p), '--notation', 'byzantine', '--abc', '--out', str(out1)]) == 0
            assert (out1 / 'byz_scan.musicxml').is_file() and (out1 / 'byz_scan.abc').is_file()
            assert cli.main(['read', str(png_p), '--notation', 'auto', '--out', str(out2)]) == 0
            assert (out2 / 'byz_scan.musicxml').is_file()
    finally:
        if prev_hn is None:
            os.environ.pop('SCOREREADER_HEADNET', None)
        else:
            os.environ['SCOREREADER_HEADNET'] = prev_hn


def test_multilingual_slavonic_russian_greek_arabic() -> None:
    """Verifies Church Slavonic, Russian Cyrillic, Modern/Polytonic/SymbolGreek, and Arabic (including
    Presentation Forms & visual L->R PDF reordering) across scripts.py, vector, byzantine, ocr, lyrics,
    MusicXML, and ABC 2.1 export."""
    import os
    import unicodedata
    import xml.etree.ElementTree as ET
    from scorereader import byzantine, lyrics, ocr, scripts, vector
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import parse_abc

    # 1. Friendly language resolution & English-only guards
    assert scripts.resolve_language('slavonic') == 'chu'
    assert scripts.resolve_language('church_slavonic') == 'chu'
    assert scripts.resolve_language('russian') == 'rus'
    assert scripts.resolve_language('greek') == 'ell'
    assert scripts.resolve_language('polytonic') == 'grc'
    assert scripts.resolve_language('arabic') == 'ara'
    assert scripts.resolve_language('english+greek,arabic') == 'eng+ell+ara'
    assert scripts.is_english_only('eng') and not scripts.is_english_only('eng+rus')
    assert scripts.has_english('eng+ara') and not scripts.has_english('chu')

    # 2. Legacy SymbolGreek / SuperGreek decoding -> authentic NFC Polytonic UTF-8 Greek
    assert scripts.normalize_lyric('Megavla', 'ABCDEF+SymbolGreek') == 'Μεγάλα'
    assert scripts.normalize_lyric('$Otan', 'SymbolGreek,Bold') == 'Ὅταν'
    assert scripts.normalize_lyric('e[lqh/"', 'SymbolGreek') == 'ἔλθῃς'
    assert scripts.normalize_lyric('@O', 'SymbolGreek') == 'Ὁ'
    assert scripts.normalize_lyric('Qeov"', 'SymbolGreek') == 'Θεός'
    assert scripts.normalize_lyric('Dovxa', 'SymbolGreek') == 'Δόξα'
    assert scripts.normalize_lyric('ceivr', 'SuperGreek') == 'χείρ'

    # 3. Arabic Presentation Forms (visual L->R PDF order) -> logical UTF-8 Arabic + tashkeel preserved
    # Visual L->R order for "هللويا" (H-L-L-W-Y-A): final alef \uFE8E, initial/medial ya \uFEF3, isolated waw \uFEED,
    # medial lam \uFEE0, medial lam \uFEE0, initial ha \uFEEB
    visual_ara = '\uFE8E\uFEF3\uFEED\uFEE0\uFEE0\uFEEB'
    logical_ara = scripts.normalize_lyric(visual_ara)
    assert logical_ara == 'هللويا', f'Arabic visual->logical failed: {logical_ara!r}'
    # Logical Arabic with tashkeel diacritics & BiDi marks stripped cleanly
    tashkeel_ara = '\u200fقُدُّوسٌ'
    assert scripts.normalize_lyric(tashkeel_ara) == 'قُدُّوسٌ'

    # 4. Church Slavonic (yat ѣ, uk ꙋ, combining titlo ҃, superscript ⷭ) & Russian Cyrillic preserved in NFC
    slavonic_words = ['Гдⷭ҇и', 'поми́лꙋй', 'Вѣ́рꙋю', 'Ст҃ы́й']
    for sw in slavonic_words:
        assert scripts.normalize_lyric(sw) == unicodedata.normalize('NFC', sw)
        assert scripts.has_lyric_letters(sw) and scripts.has_vowel_or_abjad(sw)
    assert scripts.detect_script('Гдⷭ҇и поми́лꙋй Вѣ́рꙋю') == 'slavonic'
    assert scripts.detect_script('Господи помилуй') == 'cyrillic'
    assert scripts.detect_script('Κύριε ἐλέησον') == 'greek'
    assert scripts.detect_script('يا رب ارحم') == 'arabic'

    # 5. OCR multilingual guards: _no_digits must NOT corrupt non-Latin scripts; _lyric_sane must ACCEPT all 4!
    assert ocr._no_digits('Господи1') == 'Господи1'
    assert ocr._no_digits('Κύριε0') == 'Κύριε0'
    for sample_syls in (
        ['Гдⷭ҇и', 'по-', 'ми́-', 'лꙋй'],
        ['Гос-', 'по-', 'ди', 'по-', 'ми-', 'луй'],
        ['Κύ-', 'ρι-', 'ε', 'ἐ-', 'λέ-', 'η-', 'σον'],
        ['يا', 'رب', 'ارحم', 'هللويا'],
    ):
        row = [{'text': t, 'join': t.endswith('-'), 'sure': 85.0} for t in sample_syls]
        raw = [(t, 0, 40, 85.0) for t in sample_syls]
        assert ocr._lyric_sane(raw, row), f'_lyric_sane rejected valid multilingual row: {sample_syls}'

    # 6. End-to-end attachment via lyrics.set_under(), vector._words(), byzantine._attach_lyrics(), MusicXML, and ABC!
    staves = [_dummy_staff()]
    bands = [{'top': 210, 'bottom': 230, 'x0': 100, 'x1': 1500}]
    for script_tag, syls in (
        ('Slavonic', ['Гдⷭ҇и', 'по', 'ми́', 'лꙋй']),
        ('Russian',  ['Гос', 'по', 'ди', 'пой']),
        ('Greek',    ['Κύ', 'ρι', 'ε', 'σῶ']),
        ('Arabic',   ['يا', 'رب', 'ارحم', 'آمين']),
    ):
        base_notes = [
            {'staff': 0, 'x': float(300 + 100 * i), 'voice': 1, 'midi': 67 + i, 'onset': Fraction(i),
             'length': Fraction(1), 'step': ['G', 'A', 'B', 'C'][i], 'alter': 0, 'octave': 4 if i < 3 else 5}
            for i in range(4)
        ]
        notes = [dict(n) for n in base_notes]
        part_notes = [dict(n) for n in base_notes]
        res = {'layers': {'staves': staves, 'words': bands, 'space': 20.0}, 'notes': notes, 'part_notes': part_notes}
        syl_objs = [{'band': (0, 0), 'x0': float(285 + 100 * i), 'x1': float(315 + 100 * i),
                     'text': t, 'join': (i < 2 and script_tag != 'Arabic')} for i, t in enumerate(syls)]
        placed = lyrics.set_under(res, syl_objs, 0)
        assert placed == 4, f'set_under failed for {script_tag}: placed={placed}'
        assert [n.get('lyric') for n in notes] == syls, f'bad lyrics for {script_tag}: {[n.get("lyric") for n in notes]}'
        xml_txt = musicxml([[{'notes': part_notes, 'clef': 'G', 'key': 0}]], f'{script_tag} Hymn')
        root_x = ET.fromstring(xml_txt)
        xml_lyrs = [el.text for el in root_x.findall('.//lyric/text')]
        assert xml_lyrs == syls, f'MusicXML mangled {script_tag} lyrics: {xml_lyrs}'
        abc_txt = to_abc([[{'notes': part_notes, 'clef': 'G', 'key': 0}]], f'{script_tag} Hymn')
        parsed = parse_abc(abc_txt, strict_meter=False)
        for s_tok in syls:
            assert s_tok in abc_txt, f'ABC missing {script_tag} syllable {s_tok!r}:\n{abc_txt}'

    # 7. Byzantine _attach_lyrics with SymbolGreek + Arabic + Slavonic words
    evs = [{'row': 0, 'cx': 110.0, 'x0': 100.0, 'melisma_cont': False, 'lyric': None},
           {'row': 0, 'cx': 150.0, 'x0': 140.0, 'melisma_cont': False, 'lyric': None},
           {'row': 0, 'cx': 190.0, 'x0': 180.0, 'melisma_cont': False, 'lyric': None}]
    rows_b = [{'y': 160.0, 'top': 140.0, 'size': 20.0}]
    byz_words = [
        {'text': 'Dovxa', 'fontname': 'SymbolGreek', 'x0': 100.0, 'x1': 120.0, 'top': 168.0, 'bottom': 180.0},
        {'text': 'Гдⷭ҇и', 'fontname': 'PonomarUnicode', 'x0': 140.0, 'x1': 160.0, 'top': 168.0, 'bottom': 180.0},
        {'text': visual_ara, 'fontname': 'NotoNaskhArabic', 'x0': 180.0, 'x1': 200.0, 'top': 168.0, 'bottom': 180.0},
    ]
    byzantine._attach_lyrics(evs, rows_b, byz_words)
    assert [e['lyric'] for e in evs] == ['Δόξα', 'Гдⷭ҇и', 'هللويا'], f'bad Byzantine multilingual lyrics: {[e["lyric"] for e in evs]}'

    # 8. Non-English --language disables auto English lexicon & LyricNet!
    prev_lang = os.environ.get('SCOREREADER_OCR_LANGUAGE')
    try:
        os.environ['SCOREREADER_OCR_LANGUAGE'] = 'rus'
        assert ocr.language() == 'rus' and not scripts.is_english_only(ocr.language())
        from scorereader import cli as _cli
        assert _cli.word_list(None, ocr=True) is None, 'Russian OCR must not auto-load bundled English lexicon'
        os.environ['SCOREREADER_OCR_LANGUAGE'] = 'eng+ell'
        assert _cli.word_list(None, ocr=True) is not None, 'eng+ell should still load English lexicon'
    finally:
        if prev_lang is None:
            os.environ.pop('SCOREREADER_OCR_LANGUAGE', None)
        else:
            os.environ['SCOREREADER_OCR_LANGUAGE'] = prev_lang


def test_oca_aloisen_reciting_lyrics_and_outlined_pdf() -> None:
    """Self-contained check for OCA library additions: Aloisen (Overture) music font & flag shifts,
    reciting-tone chant lyrics + box-containment + footer/catchword exclusion, and outlined-PDF digital lyrics."""
    from types import SimpleNamespace
    from scorereader import cli, lyrics, vector

    # 1. Aloisen (Overture) font recognition, glyph decoding, and upward/downward flag anchor shift.
    assert vector._is_aloisen('ABCDEF+Aloisen') and vector._is_aloisen('Aloisen')
    assert not vector._is_aloisen('Palatino-Bold')

    def _al_char(ch: str, x0: float, y: float, size: float = 24.0) -> dict:
        return {
            'fontname': 'ABCDEF+Aloisen', 'text': ch,
            'x0': x0, 'x1': x0 + 7.0, 'top': y - size, 'bottom': y,
            'y0': 0.0, 'matrix': (size, 0, 0, size, x0, 0.0), 'size': size,
        }

    fake_page = SimpleNamespace(
        page_obj=None,
        chars=[
            _al_char('\uf080', 60.0, 120.0),   # clef G
            _al_char('\uf081', 60.0, 220.0),   # clef F
            _al_char('!', 82.0, 105.0),        # sharp
            _al_char('(', 92.0, 110.0),        # natural
            _al_char('t', 120.0, 115.0),       # head black
            _al_char('|', 150.0, 115.0),       # head half
            _al_char('c', 180.0, 115.0),       # rest 1
            _al_char('I', 200.0, 120.0, 24.0), # flag up 1 -> shifted right (+0.29*24) & up (-0.75*24)
            _al_char('Y', 240.0, 120.0, 24.0), # flag down 1 -> shifted down (+0.75*24)
        ],
    )
    signs, plain, mfonts = vector._signs(fake_page)
    assert not plain and 'ABCDEF+Aloisen' in mfonts
    by_kind = {s['kind']: s for s in signs}
    assert set(by_kind) == {'clef G', 'clef F', 'sharp', 'natural', 'head black', 'head half', 'rest 1', 'flag up 1', 'flag down 1'}
    assert abs(by_kind['flag up 1']['x'] - (200.0 + 0.29 * 24.0)) < 1e-6
    assert abs(by_kind['flag up 1']['y'] - (120.0 - 0.75 * 24.0)) < 1e-6
    assert abs(by_kind['flag down 1']['x'] - 240.0) < 1e-6
    assert abs(by_kind['flag down 1']['y'] - (120.0 + 0.75 * 24.0)) < 1e-6

    # 2. vector._words(): reciting-tone chant phrases, long-word box containment, hyphen syllabic tags,
    #    voice-margin exclusion, and copyright / pronunciation / bracketed catchword footer filtering.
    gap = 5.0
    staves = [{'index': 0, 'x0': 80.0, 'x1': 540.0, 'top': 100.0, 'bottom': 120.0, 'gap': gap}]
    heads = [
        {'staff': 0, 'cx': 105.0, 'place': 0, 'stems': ['up'], 'hollow': False},
        {'staff': 0, 'cx': 140.0, 'place': 0, 'stems': [], 'hollow': True},    # reciting chord (wide gap to 360)
        {'staff': 0, 'cx': 360.0, 'place': 0, 'stems': ['up'], 'hollow': False},
        {'staff': 0, 'cx': 410.0, 'place': 0, 'stems': ['up'], 'hollow': False},
    ]

    def _w(text: str, x0: float, x1: float, bot: float) -> dict:
        return {'text': text, 'x0': x0, 'x1': x1, 'top': bot - 11.0, 'bottom': bot, 'fontname': 'Palatino-Bold'}

    words = [
        _w('Alto', 50.0, 72.0, 126.0),                           # left-margin voice label -> skipped
        _w('the', 96.0, 114.0, 142.0),                           # direct under cx=105
        _w('wellspring', 120.0, 185.0, 142.0),                   # wide word enclosing cx=140 -> box_d == 0
        _w('of', 194.0, 206.0, 142.0),                           # recited under cx=140
        _w('divine', 216.0, 255.0, 142.0),                       # recited under cx=140
        _w('grace', 265.0, 300.0, 142.0),                        # recited under cx=140
        _w('Sav', 348.0, 370.0, 142.0),                          # begin
        _w('-', 382.0, 386.0, 142.0),                            # standalone hyphen
        _w('ior.', 398.0, 422.0, 142.0),                         # end
        # Non-lyric footer rows that must all be ignored:
        _w('©', 95.0, 105.0, 152.0),
        _w('Orthodox', 110.0, 155.0, 152.0),
        _w('All', 350.0, 368.0, 152.0),
        _w('rights', 372.0, 405.0, 152.0),
        _w('reserved.', 410.0, 455.0, 152.0),
        _w('Pronounced:', 95.0, 160.0, 158.0),
        _w('SIZi-kus.', 350.0, 415.0, 158.0),
        _w('[with', 95.0, 130.0, 164.0),
        _w('flower', 350.0, 390.0, 164.0),
        _w('...]', 395.0, 420.0, 164.0),
    ]
    vector._words(staves, heads, words)
    assert [h.get('lyric') for h in heads] == ['the', 'wellspring of divine grace', 'Sav', 'ior.'], \
        f'unexpected reciting lyrics: {[h.get("lyric") for h in heads]}'
    assert heads[2]['lyrics_all'][0][2] == 'begin' and heads[3]['lyrics_all'][0][2] == 'end'
    assert all(len(h.get('lyrics_all', [])) == 1 for h in heads), f'footer leaked as extra verse: {[h.get("lyrics_all") for h in heads]}'

    # 3. Outlined-PDF digital lyric mapping (cli.map_pdf_words_to_clean) -> lyrics.set_under().
    sp = 20.0
    grey = np.full((3300, 2550), 255, dtype=np.uint8)
    # 1 PDF pt = 300/72 px (= 4.1667 px); staff 0 at grey y=[400..480], mapped to clean y=[250..330], dx=+50.
    st_lines_grey = [[(250.0, 400.0 + k * sp), (2300.0, 400.0 + k * sp)] for k in range(5)]
    ready = {
        'grey': grey,
        'staves': [{'left': 250.0, 'right': 2300.0, 'space': sp, 'lines': st_lines_grey}],
        'places': [{
            'top': 200, 'bottom': 440, 'left': 250.0, 'staves': [0],
            'lines': [[250.0 + k * sp for k in range(5)]],
            'x': [[300, 2350]],
        }],
    }
    scale = 72.0 / 300.0  # convert grey px back into PDF points (612 x 792)

    def _pw(text: str, gx0: float, gx1: float, gtop: float, gbot: float, font: str = 'PalatinoLinotype,Bold') -> dict:
        return {'text': text, 'fontname': font, 'x0': gx0 * scale, 'x1': gx1 * scale,
                'top': gtop * scale, 'bottom': gbot * scale}

    raw_words = [
        _pw('Soprano', 120, 240, 405, 435),                       # left-margin voice label -> dropped
        _pw('t', 500, 520, 410, 440, font='Petrucci'),            # music font -> dropped
        _pw('O', 500, 540, 520, 560),
        _pw('Mo', 620, 680, 520, 560),
        _pw('-', 700, 715, 520, 560),
        _pw('ther', 735, 815, 520, 560),
        _pw('of', 900, 945, 520, 560),
        _pw('God,', 1010, 1110, 520, 560),
        _pw('chosen', 1140, 1290, 520, 560),
        _pw('from', 1320, 1430, 520, 560),
        _pw('all', 1460, 1520, 520, 560),
        _pw('[with', 1700, 1800, 580, 610),                       # bracketed catchword -> dropped
        _pw('the', 1820, 1880, 580, 610),
        _pw('...]', 1900, 1960, 580, 610),
    ]
    bands, syls = cli.map_pdf_words_to_clean(raw_words, (612.0, 792.0), ready, page_idx=0)
    assert len(bands) == 1, f'expected 1 clean lyric band, got {bands}'
    assert [s['text'] for s in syls] == ['O', 'Mo', 'ther', 'of', 'God,', 'chosen', 'from', 'all']
    assert syls[1]['join'] is True and not syls[2]['join']

    # Attach mapped digital syllables onto notes via lyrics.set_under() (clean x = grey x + 50).
    clean_notes = [
        {'staff': 0, 'x': 570.0, 'voice': 1, 'midi': 67},
        {'staff': 0, 'x': 700.0, 'voice': 1, 'midi': 69},
        {'staff': 0, 'x': 825.0, 'voice': 1, 'midi': 67},
        {'staff': 0, 'x': 972.0, 'voice': 1, 'midi': 65},
        {'staff': 0, 'x': 1110.0, 'voice': 1, 'midi': 67},   # reciting chord gets 'God, chosen from all'
    ]
    mock_res = {
        'layers': {
            'staves': [{'rows': [250.0 + k * sp for k in range(5)], 'x0': 300, 'x1': 2350, 'number': 0, 'system': 0}],
            'words': bands,
            'space': sp,
        },
        'notes': clean_notes,
        'part_notes': [dict(n) for n in clean_notes],
    }
    attached = lyrics.set_under(mock_res, syls, page=0)
    assert attached == 5, f'expected 5 attached syllables, got {attached}'
    assert [n['lyric'] for n in mock_res['notes']] == ['O', 'Mo', 'ther', 'of', 'God chosen from all']
    assert mock_res['notes'][1]['syllabic'] == 'begin' and mock_res['notes'][2]['syllabic'] == 'end'


def test_oca_nwc2_tte_glyf_hash_and_clipped_staves() -> None:
    """Self-contained check for NWC2STDA (named & anonymized TT...t00), anonymized TTE...t00 MacRoman Sonata,
    clipped/overlapping staff resolution, stacked-beam spacing guard, and Type3 'unknown' font filtering."""
    from types import SimpleNamespace
    from scorereader import cli, vector

    def _ch(font: str, ch: str, x0: float, y: float, size: float = 24.0) -> dict:
        return {
            'fontname': font, 'text': ch,
            'x0': x0, 'x1': x0 + 6.5, 'top': y - size, 'bottom': y,
            'y0': 0.0, 'matrix': (size, 0, 0, size, x0, 0.0), 'size': size,
        }

    # 1. Named NWC2STDA: PUA + CP1252 glyphs, clef G + '8' -> clef G8, flag up shift (-0.40*size).
    assert vector._is_nwc('ZRVDPU+NWC2STDA') and not vector._is_nwc('TimesNewRoman')
    nwc_page = SimpleNamespace(
        page_obj=None,
        chars=[
            _ch('ZRVDPU+NWC2STDA', '\uf061', 45.0, 170.0, 29.0),  # clef G
            _ch('ZRVDPU+NWC2STDA', '\uf04d', 50.0, 185.0, 29.0),  # 8vb below clef G -> upgrades to clef G8
            _ch('ZRVDPU+NWC2STDA', '\uf062', 45.0, 260.0, 29.0),  # clef F
            _ch('ZRVDPU+NWC2STDA', '\uf066', 68.0, 158.0, 29.0),  # flat
            _ch('ZRVDPU+NWC2STDA', '\uf064', 82.0, 152.0, 29.0),  # sharp
            _ch('ZRVDPU+NWC2STDA', '\uf06b', 110.0, 158.0, 29.0), # head black
            _ch('ZRVDPU+NWC2STDA', '\uf07a', 120.0, 158.0, 29.0), # dot
            _ch('ZRVDPU+NWC2STDA', '\uf082', 116.5, 155.0, 29.0), # flag up 1 -> shifted -0.40*29
            _ch('ZRVDPU+NWC2STDA', '\uf087', 140.0, 180.0, 29.0), # flag down 1 -> unshifted
        ],
    )
    signs, plain, mfonts = vector._signs(nwc_page)
    assert not plain and 'ZRVDPU+NWC2STDA' in mfonts
    by_k = {s['kind']: s for s in signs}
    assert set(by_k) == {'clef G8', 'clef F', 'flat', 'sharp', 'head black', 'dot', 'flag up 1', 'flag down 1'}
    assert abs(by_k['flag up 1']['y'] - (155.0 - 0.40 * 29.0)) < 1e-6
    assert abs(by_k['flag down 1']['y'] - 180.0) < 1e-6

    # 2. Anonymized TT27At00 NWC2STDA and TTE1DEABE0t00 MacRoman Sonata auto-detection.
    anon_nwc_chars = (
        [_ch('LYBKVP+TT27At00', 'a', 45.0, 170.0), _ch('LYBKVP+TT27At00', 'b', 45.0, 260.0),
         _ch('LYBKVP+TT27At00', '\u201a', 120.0, 150.0), _ch('LYBKVP+TT27At00', '\u2021', 140.0, 180.0),
         _ch('LYBKVP+TT27At00', 'f', 68.0, 158.0)]
        + [_ch('LYBKVP+TT27At00', 'k', 100.0 + 15 * i, 158.0) for i in range(8)]
    )
    s_an, p_an, mf_an = vector._signs(SimpleNamespace(page_obj=None, chars=anon_nwc_chars))
    assert not p_an and 'LYBKVP+TT27At00' in mf_an
    assert sum(1 for s in s_an if s['kind'] == 'head black') == 8

    anon_mac_chars = [
        _ch('LIXDPD+TTE1DEABE0t00', '&', 45.0, 170.0),
        _ch('LIXDPD+TTE1DEABE0t00', '?', 45.0, 260.0),
        _ch('LIXDPD+TTE1DEABE0t00', '#', 65.0, 150.0),
        _ch('LIXDPD+TTE1DEABE0t00', '\u0153', 100.0, 158.0),
        _ch('LIXDPD+TTE1DEABE0t00', '\u0153', 120.0, 158.0),
        _ch('LIXDPD+TTE1DEABE0t00', '\u02d9', 140.0, 158.0),
    ]
    s_am, p_am, mf_am = vector._signs(SimpleNamespace(page_obj=None, chars=anon_mac_chars))
    assert not p_am and 'LIXDPD+TTE1DEABE0t00' in mf_am
    assert sum(1 for s in s_am if s['kind'] == 'head black') == 2
    assert sum(1 for s in s_am if s['kind'] == 'head half') == 1

    # 3. Clipped/overlapping duplicate staff resolution & empty ghost-staff dropping in vector._staves().
    gap = 6.0
    level = []
    # Clipped ghost copy 9pt above real staff 0, real staff 0 at y=[144..168], and empty clipped ghost at y=[660..684].
    for base_y in (135.0, 144.0, 660.0):
        for k in range(5):
            level.append({'y': base_y + k * gap, 'x0': 40.0, 'x1': 560.0, 'thick': 0.4})
    st_signs = [
        {'kind': 'clef G', 'x': 48.0, 'y': 168.0, 'wide': 12.0, 'size': 24.0, 'text': '&'},
        {'kind': 'head black', 'x': 120.0, 'y': 156.0, 'wide': 6.0, 'size': 24.0, 'text': 'k'},
        {'kind': 'head black', 'x': 160.0, 'y': 150.0, 'wide': 6.0, 'size': 24.0, 'text': 'k'},
    ]
    staves = vector._staves(level, st_signs)
    assert len(staves) == 1 and abs(staves[0]['lines'][0] - 144.0) < 0.1, f'expected only real staff at 144, got {staves}'

    # 4. Stacked-beam spacing guard: real 16th double beam (0.7*gap) vs clipped duplicate beam (1.5*gap).
    real_lvl = [{'y': 144.0 + k * gap, 'x0': 40.0, 'x1': 560.0, 'thick': 0.4} for k in range(5)]
    real_st = vector._staves(real_lvl, st_signs)
    up_stems = [
        {'x': 126.0, 'top': 126.0, 'bottom': 156.0},
        {'x': 166.0, 'top': 126.0, 'bottom': 150.0},
    ]
    def _beam(x0: float, x1: float, y: float, h: float = 3.0) -> dict:
        return {'points': [(x0, y), (x0, y + h), (x1, y + h), (x1, y)], 'thick': h}
    # Clipped ghost beam 9pt (=1.5*gap) lower than real beam -> must stay 8th note (0.5), NOT 16th (0.25)!
    r_ghost = vector._read(real_st, st_signs, real_lvl, up_stems, [_beam(126.0, 166.0, 126.0), _beam(126.0, 166.0, 135.0)], [], 'GhostBeam')
    assert [n['length'] for n in r_ghost['notes']] == [0.5, 0.5], f'ghost beam turned 8ths into 16ths: {[n["length"] for n in r_ghost["notes"]]}'
    # Genuine stacked double beam 4.2pt (=0.7*gap) below top beam -> must read as 16th notes (0.25)!
    r_16th = vector._read(real_st, st_signs, real_lvl, up_stems, [_beam(126.0, 166.0, 126.0), _beam(126.0, 166.0, 130.2)], [], 'True16th')
    assert [n['length'] for n in r_16th['notes']] == [0.25, 0.25], f'real double beam failed: {[n["length"] for n in r_16th["notes"]]}'

    # 5. Type3 'unknown' font & (cid:...) exclusion in cli.map_pdf_words_to_clean().
    sp = 20.0
    grey = np.full((3300, 2550), 255, dtype=np.uint8)
    ready = {
        'grey': grey,
        'staves': [{'left': 250.0, 'right': 2300.0, 'space': sp,
                    'lines': [[(250.0, 400.0 + k * sp), (2300.0, 400.0 + k * sp)] for k in range(5)]}],
        'places': [{'top': 200, 'bottom': 440, 'left': 250.0, 'staves': [0],
                    'lines': [[250.0 + k * sp for k in range(5)]], 'x': [[300, 2350]]}],
    }
    raw_t3 = [
        {'text': 'ªN', 'fontname': 'unknown', 'x0': 100.0, 'x1': 110.0, 'top': 120.0, 'bottom': 130.0},
        {'text': '(cid:226)', 'fontname': 'Times-Roman', 'x0': 120.0, 'x1': 130.0, 'top': 120.0, 'bottom': 130.0},
        {'text': 'tiny', 'fontname': 'Times-Roman', 'x0': 140.0, 'x1': 150.0, 'top': 120.0, 'bottom': 120.5},
    ]
    b_t3, s_t3 = cli.map_pdf_words_to_clean(raw_t3, (612.0, 792.0), ready, page_idx=0)
    assert not b_t3 and not s_t3, f'Type3/CID garbage leaked into digital lyrics: {b_t3} {s_t3}'

    # 6. Type0 stripped-ToUnicode Identity-H _ttf_glyf_map (GID == CID fallback, e.g. 0809-stherman-moleben p9).
    import hashlib
    import struct
    g1, g2 = b'GLYPH_HEAD_BLACK', b'GLYPH_CLEF_G____'
    h1, h2 = hashlib.sha1(g1).hexdigest()[:12], hashlib.sha1(g2).hexdigest()[:12]
    head_tb = b'\x00' * 50 + struct.pack('>H', 1) + b'\x00' * 2          # idx_fmt = 1 (long 4-byte loca)
    maxp_tb = b'\x00\x01\x00\x00' + struct.pack('>H', 3)                 # nglyphs = 3 (GID 0 empty, GID 1, GID 2)
    glyf_tb = g1 + g2
    loca_tb = struct.pack('>4I', 0, 0, len(g1), len(g1) + len(g2))
    t_list = [(b'head', head_tb), (b'maxp', maxp_tb), (b'loca', loca_tb), (b'glyf', glyf_tb)]
    pos = 12 + 16 * len(t_list)
    dir_bytes, body_bytes = b'', b''
    for tag, tb in t_list:
        dir_bytes += tag + struct.pack('>III', 0, pos, len(tb))
        body_bytes += tb
        pos += len(tb)
    raw_ttf = struct.pack('>IH', 0x00010000, len(t_list)) + b'\x00' * 6 + dir_bytes + body_bytes
    fake_ff2 = SimpleNamespace(get_data=lambda: raw_ttf)
    fake_type0 = {'DescendantFonts': [{'FontDescriptor': {'FontFile2': fake_ff2}}]}
    vector.GLYF_HASH_MAP[h1] = 'head black'
    vector.GLYF_HASH_MAP[h2] = 'clef G'
    try:
        gmap_t0 = vector._ttf_glyf_map(fake_type0, is_type0=True)
        assert gmap_t0 == {1: 'head black', 2: 'clef G'}, f'unexpected Type0 GID map: {gmap_t0}'
    finally:
        vector.GLYF_HASH_MAP.pop(h1, None)
        vector.GLYF_HASH_MAP.pop(h2, None)


def test_oca_vector_abc_deep_audit_fixes() -> None:
    """Covers OCA deep-audit vector & ABC fixes:
    1. Long/compound pitched note & chord splitting into tied valid ABC durations in abc_export.
    2. Standalone footnote '*' & Type3 'unknown' lyric filtering + active w: line roundtrip alignment.
    3. Quantized 0.48pt 5-line staff detection via 4-gap refinement in vector._staves().
    4. Head-origin-anchored flags (Anastasia/Vivo), Vivo/FinaleLegacy/Bach/EngraverFontExtras, Aloisen whole/accidentals.
    5. Type 1 Encoding:None (Adobe StandardEncoding) Sonata decoding + unnamed Type 3 'unknown' font exclusion.
    6. Partially-outlined multi-staff page rejection (returning None for 300-DPI OMR fallback).
    7. Wider clef-to-first-accidental system key-signature gap without consuming 1st-note accidentals.
    """
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import patch
    import pdfplumber
    from bench.test_abc_roundtrip import assert_roundtrip, parse_abc
    from scorereader import vector
    from scorereader.abc_export import to_abc

    # 1 & 2. Long held Ison / chant notes (length 14, 13, 10, 5/4), cross-bar tied accidental, and literal '*' lyric.
    parts_long = [
        [
            {
                'clef': 'G', 'key': 0, 'time': None,
                'notes': [
                    {'onset': Fraction(0), 'length': Fraction(14), 'voice': 1, 'step': 'C', 'alter': 1,
                     'octave': 4, 'midi': 61, 'tie_start': True, 'fermata': True,
                     'lyrics': [(1, 'Lord', 'single'), (2, '*', 'single')]},
                ],
            },
            {
                'clef': 'G', 'key': 0, 'time': None,
                'notes': [
                    {'onset': Fraction(0), 'length': Fraction(10), 'voice': 1, 'step': 'C', 'alter': 1,
                     'octave': 4, 'midi': 61, 'tie_stop': True, 'slur_start': True},
                    {'onset': Fraction(10), 'length': Fraction(3), 'voice': 1, 'step': 'D', 'alter': 0,
                     'octave': 4, 'midi': 62, 'slur_stop': True,
                     'lyrics': [(1, 'mercy', 'single')]},
                ],
            },
        ],
        [
            {
                'clef': 'G', 'key': 0, 'time': None,
                'notes': [
                    {'onset': Fraction(0), 'length': Fraction(14), 'voice': 1, 'step': 'F', 'alter': 0,
                     'octave': 4, 'midi': 65, 'tie_start': True},
                ],
            },
            {
                'clef': 'G', 'key': 0, 'time': None,
                'notes': [
                    {'onset': Fraction(0), 'length': Fraction(13), 'voice': 1, 'step': 'F', 'alter': 0,
                     'octave': 4, 'midi': 65, 'tie_stop': True},
                ],
            },
        ],
    ]
    abc_long = to_abc(parts_long, title='Long Chant Ison', names={1: 'Ison'})
    assert '!fermata!^C4- C4- C4- C2-' in abc_long, f'expected split tied ^C14 in:\n{abc_long}'
    assert 'F4- F4- F4- F2-' in abc_long and 'F4- F4- F4- F ' in abc_long, f'expected split F14/F13 in:\n{abc_long}'
    parsed_long = parse_abc(abc_long, strict_meter=True, strict_note_durs=True)
    assert_roundtrip(parts_long, parsed_long, title='Long Chant Ison')

    # 2b. vector._words() ignores standalone '*' and fontname=='unknown' while keeping real words & verse numbers.
    w_staves = [{'index': 0, 'x0': 80.0, 'x1': 500.0, 'top': 100.0, 'bottom': 120.0, 'gap': 5.0}]
    w_heads = [
        {'staff': 0, 'cx': 120.0, 'place': 0, 'stems': [{'direction': 'up'}], 'hollow': False},
        {'staff': 0, 'cx': 180.0, 'place': 1, 'stems': [{'direction': 'up'}], 'hollow': False},
    ]
    w_words = [
        {'text': '!# "$&', 'x0': 110.0, 'x1': 130.0, 'top': 125.0, 'bottom': 134.0, 'fontname': 'unknown'},
        {'text': '1.', 'x0': 112.0, 'x1': 118.0, 'top': 136.0, 'bottom': 145.0, 'fontname': 'Palatino'},
        {'text': 'Rejoice', 'x0': 120.0, 'x1': 146.0, 'top': 136.0, 'bottom': 145.0, 'fontname': 'Palatino'},
        {'text': 'now', 'x0': 170.0, 'x1': 192.0, 'top': 136.0, 'bottom': 145.0, 'fontname': 'Palatino'},
        {'text': '*', 'x0': 178.0, 'x1': 183.0, 'top': 148.0, 'bottom': 156.0, 'fontname': 'Times-Roman'},
    ]
    vector._words(w_staves, w_heads, w_words)
    assert w_heads[0].get('lyrics_all') == [(1, '1. Rejoice', 'single')], f'bad head 0 lyrics: {w_heads[0]}'
    assert w_heads[1].get('lyrics_all') == [(1, 'now', 'single')], f'footnote * or unknown leaked: {w_heads[1]}'

    # 3. Quantized 0.48pt 5-line staff detection (steps [5.76, 5.28, 5.28, 5.28], true gap = 5.40).
    q_ys = [291.84, 297.60, 302.88, 308.16, 313.44]
    q_level = [{'y': y, 'x0': 54.0, 'x1': 558.0, 'thick': 0.48} for y in q_ys]
    q_staves = vector._staves(q_level, [])
    assert len(q_staves) == 1 and abs(q_staves[0]['gap'] - 5.40) < 1e-6, f'quantized staff missed: {q_staves}'

    # 4. Font classification, Aloisen whole/accidentals, and Encore/Mosaic head-origin-anchored flags.
    assert vector._is_sonata('BNICGN+Vivo') and not vector._is_sonata('FinaleLyrics')
    assert vector._is_smufl('ABCDEF+FinaleLegacy') and vector._is_smufl('NotoMusic')
    assert vector._is_special_music('EngraverFontExtras') and vector._is_special_music('Bach')
    assert (vector.ALOISEN[0x41], vector.ALOISEN[0x23], vector.ALOISEN[0x26]) == ('head whole', 'natural', 'sharp')

    gap = 5.0
    f_lvl = [{'y': 100.0 + k * gap, 'x0': 50.0, 'x1': 400.0, 'thick': 0.4} for k in range(5)]
    f_st = vector._staves(f_lvl, [])
    # Unison dual-stem head at x=140 (voice 1 eighth via head-origin 'flag up 1', voice 2 quarter)
    # plus an adjacent head at x=144, y=93 near voice 1's up-stem tip (146, 92) with its own head-origin 'flag up 1'.
    f_signs = [
        {'kind': 'clef G', 'x': 56.0, 'y': 115.0, 'wide': 13.0, 'size': 20.0, 'text': '&'},
        {'kind': 'head black', 'x': 140.0, 'y': 110.0, 'wide': 6.0, 'size': 20.0, 'text': 'x'},
        {'kind': 'flag up 1', 'x': 140.0, 'y': 110.0, 'wide': 6.0, 'size': 20.0, 'text': 'j'},
        {'kind': 'head black', 'x': 180.0, 'y': 95.0, 'wide': 6.0, 'size': 20.0, 'text': 'x'},
        {'kind': 'flag down 1', 'x': 180.0, 'y': 95.0, 'wide': 6.0, 'size': 20.0, 'text': 'J'},
    ]
    f_uprights = [
        {'x': 146.0, 'top': 92.5, 'bottom': 110.0},   # up-stem on x=140 -> gets flag up 1 -> 0.5
        {'x': 140.0, 'top': 110.0, 'bottom': 127.5},  # down-stem on x=140 -> no down flag -> 1.0
        {'x': 180.0, 'top': 95.0, 'bottom': 112.5},   # down-stem on x=180 -> gets flag down 1 -> 0.5
    ]
    f_res = vector._read(f_st, f_signs, f_lvl, f_uprights, [], [], 'HeadOriginFlags')
    by_vx = {(n['voice'], round(n['x'])): n['length'] for n in f_res['notes']}
    assert by_vx == {(1, 143): 0.5, (2, 143): 1.0, (2, 183): 0.5}, f'head-origin flags misassigned: {by_vx}'

    # 5. Type 1 Encoding:None (Adobe StandardEncoding) Sonata decoding + unnamed Type 3 'unknown' exclusion.
    def _mk_ch(fn: str, t: str, x0: float, y: float, size: float = 22.0) -> dict:
        return {'fontname': fn, 'text': t, 'x0': x0, 'x1': x0 + 6.0, 'top': y - size, 'bottom': y,
                'y0': 0.0, 'matrix': (size, 0, 0, size, x0, 0.0), 'size': size}

    t1_pobj = SimpleNamespace(resources={'Font': {
        'R10': {'BaseFont': '/XWRBBB+Petrucci', 'Subtype': '/Type1', 'FontDescriptor': {'FontFile3': b'cff'}},
    }})
    t1_chars = [
        _mk_ch('XWRBBB+Petrucci', '&', 60.0, 195.0),
        _mk_ch('XWRBBB+Petrucci', '\u02c7', 120.0, 195.0),     # 0xCF in StandardEncoding -> head black
        _mk_ch('XWRBBB+Petrucci', '\u0153', 150.0, 195.0),     # 0xFA in StandardEncoding -> head half (NOT black!)
        _mk_ch('XWRBBB+Petrucci', '(cid:228)', 180.0, 195.0),  # 0xE4 -> rest 1/2
        _mk_ch('XWRBBB+Petrucci', '(cid:238)', 210.0, 195.0),  # 0xEE -> rest 2
    ] + [_mk_ch('unknown', ch, 100.0 + 8 * i, 240.0) for i, ch in enumerate(['a', 'b', '\u201a', '\u2021'] + ['k'] * 10)]
    t1_signs, _, t1_mfonts = vector._signs(SimpleNamespace(page_obj=t1_pobj, chars=t1_chars))
    assert 'unknown' not in t1_mfonts and 'XWRBBB+Petrucci' in t1_mfonts
    assert [s['kind'] for s in sorted(t1_signs, key=lambda s: s['x'])] == [
        'clef G', 'head black', 'head half', 'rest 1/2', 'rest 2',
    ], f'StandardEncoding Type1 decode wrong: {t1_signs}'

    # 6. Partially-outlined multi-staff page returns None from read_pdf_page().
    out_lines = [
        {'pts': [(50.0, 80.0 + 60.0 * s + 5.0 * k), (550.0, 80.0 + 60.0 * s + 5.0 * k)],
         'x0': 50.0, 'x1': 550.0, 'top': 80.0 + 60.0 * s + 5.0 * k, 'bottom': 80.0 + 60.0 * s + 5.0 * k, 'linewidth': 0.5}
        for s in range(8) for k in range(5)
    ]
    out_curves = [{'pts': [(100.0 + i, 90.0), (103.0 + i, 94.0)], 'path': [('m',), ('c',)], 'fill': True} for i in range(180)]
    mock_outlined_pg = SimpleNamespace(
        page_obj=None, height=792.0, rects=[], lines=out_lines, curves=out_curves,
        chars=[_mk_ch('Petrucci', '\u0153', 240.0, 90.0), _mk_ch('Petrucci', '\u0153', 270.0, 95.0)],
        extract_words=lambda **kw: [],
    )
    @contextmanager
    def _fake_open(_p):
        yield SimpleNamespace(pages=[mock_outlined_pg])
    with patch.object(pdfplumber, 'open', _fake_open):
        assert vector.read_pdf_page('outlined_stub.pdf', 1) is None, 'partially-outlined page must return None'

    # 7. Wider clef-to-first-accidental system key-sig gap vs C-major 1st-note accidental.
    k_lvl = [
        {'y': 100.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)
    ] + [
        {'y': 200.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)
    ]
    k_st = vector._staves(k_lvl, [])
    k_signs = [
        # Staff 0: clef ends at 60 + 5.4 + 13.0 = 78.4; flat at 88.8 (2.08*gap after clef); 1st note B4 at 108.8 (4.0*gap after flat) -> key = -1!
        {'kind': 'clef G', 'x': 65.4, 'y': 115.0, 'wide': 13.0, 'size': 20.0, 'text': '&'},
        {'kind': 'flat', 'x': 88.8, 'y': 110.0, 'wide': 4.3, 'size': 20.0, 'text': 'b'},
        {'kind': 'head black', 'x': 108.8, 'y': 110.0, 'wide': 5.6, 'size': 20.0, 'text': 'x'},
        # Staff 1: clef ends at 78.4; sharp at 90.0 (2.32*gap after clef); 1st note F4 at 96.0 (1.20*gap after sharp) -> key = 0, F#4!
        {'kind': 'clef G', 'x': 65.4, 'y': 215.0, 'wide': 13.0, 'size': 20.0, 'text': '&'},
        {'kind': 'sharp', 'x': 90.0, 'y': 217.5, 'wide': 4.5, 'size': 20.0, 'text': '#'},
        {'kind': 'head black', 'x': 96.0, 'y': 217.5, 'wide': 5.6, 'size': 20.0, 'text': 'x'},
        {'kind': 'head black', 'x': 220.0, 'y': 217.5, 'wide': 5.6, 'size': 20.0, 'text': 'x'},
    ]
    k_up = [
        {'x': 114.4, 'top': 92.0, 'bottom': 110.0},
        {'x': 101.6, 'top': 200.0, 'bottom': 217.5},
        {'x': 160.0, 'top': 200.0, 'bottom': 220.0},   # barline on staff 1 canceling bar 1 F#4
        {'x': 225.6, 'top': 200.0, 'bottom': 217.5},
    ]
    k_res = vector._read(k_st, k_signs, k_lvl, k_up, [], [], 'KeyFirstGap')
    assert k_res['keys'] == [-1, 0], f'expected keys [-1, 0], got {k_res["keys"]}'
    s0_notes = [n for n in k_res['notes'] if n['staff'] == 0]
    s1_notes = [n for n in k_res['notes'] if n['staff'] == 1]
    assert (s0_notes[0]['step'], s0_notes[0]['alter']) == ('B', -1), f'staff 0 missed Bb key sig: {s0_notes}'
    assert [(n['step'], n['alter']) for n in s1_notes] == [('F', 1), ('F', 0)], f'staff 1 ate 1st-note sharp as key sig: {s1_notes}'

    # 8. Stacked 'bar' sign merging across inter-staff gap (Vivo/Anastasia) + curved brace system joining
    #    + intra-page mixed system width clef alignment/padding.
    m_lvl = [
        # Sys 0: solo Bass staff (clef F) at y=100..120
        *[{'y': 100.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)],
        # Sys 1: 2-staff G + F at y=200..220 and 260..280 joined by stacked 'bar' glyphs at x=60
        *[{'y': 200.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)],
        *[{'y': 260.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)],
        # Sys 2: 2-staff G + F at y=340..360 and 400..420 joined by a narrow left-margin curve brace
        *[{'y': 340.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)],
        *[{'y': 400.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)],
    ]
    m_st = vector._staves(m_lvl, [])
    m_signs = [
        # Sys 0 solo Bass (F): whole note C3
        {'kind': 'clef F', 'x': 65.0, 'y': 105.0, 'wide': 13.0, 'size': 20.0, 'text': '?'},
        {'kind': 'head whole', 'x': 140.0, 'y': 112.5, 'wide': 8.0, 'size': 20.0, 'text': 'w'},
        # Sys 1 stacked 'bar' signs from y=200..280 + G & F clefs + whole notes
        *[{'kind': 'bar', 'x': 60.0, 'y': 220.0 + 20.0 * j, 'wide': 1.0, 'size': 20.0, 'text': 'l'} for j in range(4)],
        {'kind': 'clef G', 'x': 65.0, 'y': 215.0, 'wide': 13.0, 'size': 20.0, 'text': '&'},
        {'kind': 'head whole', 'x': 140.0, 'y': 210.0, 'wide': 8.0, 'size': 20.0, 'text': 'w'},
        {'kind': 'clef F', 'x': 65.0, 'y': 265.0, 'wide': 13.0, 'size': 20.0, 'text': '?'},
        {'kind': 'head whole', 'x': 140.0, 'y': 272.5, 'wide': 8.0, 'size': 20.0, 'text': 'w'},
        # Sys 2 G & F clefs + whole notes (joined by left-margin brace shape)
        {'kind': 'clef G', 'x': 65.0, 'y': 355.0, 'wide': 13.0, 'size': 20.0, 'text': '&'},
        {'kind': 'head whole', 'x': 140.0, 'y': 350.0, 'wide': 8.0, 'size': 20.0, 'text': 'w'},
        {'kind': 'clef F', 'x': 65.0, 'y': 405.0, 'wide': 13.0, 'size': 20.0, 'text': '?'},
        {'kind': 'head whole', 'x': 140.0, 'y': 412.5, 'wide': 8.0, 'size': 20.0, 'text': 'w'},
    ]
    m_shapes = [{'points': [(55.0, 338.0), (62.0, 380.0), (55.0, 422.0)], 'thick': 0, 'bow': True, 'fill': True}]
    m_res = vector._read(m_st, m_signs, m_lvl, [], m_shapes, [], 'MixedSystemsAndVivoBars')
    assert m_res['systems'] == 3 and len(m_res['parts']) == 2, f'bad system grouping: sys={m_res["systems"]} parts={len(m_res["parts"])}'
    assert [len(pt) for pt in m_res['parts']] == [3, 3], f'parts out of bar sync: {[len(pt) for pt in m_res["parts"]]}'
    assert m_res['parts'][0][0]['clef'] == 'G' and m_res['parts'][0][0]['notes'] == [], f'Sys 0 treble should be padded G: {m_res["parts"][0][0]}'
    assert m_res['parts'][1][0]['clef'] == 'F' and len(m_res['parts'][1][0]['notes']) == 1, f'Sys 0 solo bass misplaced: {m_res["parts"][1][0]}'
    m_abc = to_abc(m_res['parts'], 'MixedSystemsAndVivoBars')
    assert_roundtrip(m_res['parts'], parse_abc(m_abc, strict_meter=True, strict_note_durs=True))

    # 9. Monophonic bass staff whole-note-to-down-stem tie preservation + 1-to-1 unison tie deduplication.
    t_lvl = [
        *[{'y': 100.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)],
        *[{'y': 200.0 + k * gap, 'x0': 60.0, 'x1': 450.0, 'thick': 0.4} for k in range(5)],
    ]
    t_st = vector._staves(t_lvl, [])
    t_signs = [
        {'kind': 'clef G', 'x': 65.0, 'y': 115.0, 'wide': 13.0, 'size': 20.0, 'text': '&'},
        {'kind': 'head whole', 'x': 120.0, 'y': 110.0, 'wide': 8.0, 'size': 20.0, 'text': 'w'},
        {'kind': 'clef F', 'x': 65.0, 'y': 205.0, 'wide': 13.0, 'size': 20.0, 'text': '?'},
        # Monophonic bass staff: whole note A3 (y=202.5) tied to down-stem half note A3 (y=202.5)
        {'kind': 'head whole', 'x': 120.0, 'y': 202.5, 'wide': 8.0, 'size': 20.0, 'text': 'w'},
        {'kind': 'head half', 'x': 200.0, 'y': 202.5, 'wide': 6.0, 'size': 20.0, 'text': 'h'},
    ]
    t_up = [
        {'x': 60.0, 'top': 100.0, 'bottom': 220.0},   # left system bar joining staves 0 & 1
        {'x': 200.0, 'top': 202.5, 'bottom': 220.0},  # down-stem on A3 half note
    ]
    t_shapes = [{'points': [(124.0, 199.0), (162.0, 196.0), (202.0, 199.0)], 'thick': 0, 'bow': True, 'fill': True}]
    t_res = vector._read(t_st, t_signs, t_lvl, t_up, t_shapes, [], 'MonophonicTie')
    b_notes = t_res['parts'][1][0]['notes']
    assert [n['voice'] for n in b_notes] == [1, 1], f'monophonic bass split voices: {b_notes}'
    assert b_notes[0]['tie_start'] is True and b_notes[1]['tie_stop'] is True, f'tie lost on monophonic bass: {b_notes}'


def test_antiochian_engine_lyric_and_abc_fixes() -> None:
    """Covers Stage 2 Antiochian engine & ABC fixes: Byzantine font exclusion in vector._signs,
    1-staff chant Ison letter_mark exclusion from upper-staff Verse-2 lyrics (including with measure numbers),
    PUA & Antiochian/Public-Domain footer filtering, stripped-ToUnicode EZOmega/ATHONITE/Tahoma GID decoding,
    Byzantine copyright y-band filtering, and escaped hyphenated '*'/'_' w: line handling."""
    import struct
    from types import SimpleNamespace
    from scorereader import byzantine as byz_mod, vector
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import _parts_strict_flags, assert_roundtrip, parse_abc

    def _mk_ch(fn: str, t: str, x0: float, y: float, size: float = 20.0) -> dict:
        return {'fontname': fn, 'text': t, 'x0': x0, 'x1': x0 + 6.0, 'top': y - size, 'bottom': y,
                'y0': y, 'matrix': (1.0, 0.0, 0.0, 1.0, x0, y), 'size': size}

    # 1. vector._signs never misclassifies Neanes or EZPsaltica as anonymized SMuFL/PUA-Sonata music fonts,
    #    while keeping English serif fonts ALBXHRNormal and EZOmega in plain text.
    byz_page = SimpleNamespace(
        page_obj=SimpleNamespace(resources={}),
        chars=[
            _mk_ch('CAAAAA+Neanes', '\ue050', 80.0, 120.0),
            _mk_ch('CAAAAA+Neanes', '\ue0a4', 100.0, 120.0),
            _mk_ch('CAAAAA+Neanes', '\ue0a3', 120.0, 120.0),
            _mk_ch('IFNMFG+EZPsaltica', '\uf026', 80.0, 200.0),
            _mk_ch('IFNMFG+EZPsaltica', '\uf077', 100.0, 200.0),
            _mk_ch('IFNMFG+EZPsaltica', '\uf077', 120.0, 200.0),
            _mk_ch('JMKWQD+EZFthora', '\uf059', 140.0, 200.0),
            _mk_ch('BAAAAA+ALBXHRNormal', 'H', 80.0, 145.0, size=11.0),
            _mk_ch('IFNMDD+EZOmega', 'M', 80.0, 225.0, size=11.0),
        ],
    )
    b_signs, b_plain, b_mfonts = vector._signs(byz_page)
    assert b_signs == [] and b_mfonts == set(), f'Byzantine fonts leaked into vector music_fonts: {b_signs} / {b_mfonts}'
    assert {c['text'] for c in b_plain} == {'H', 'M'}, f'expected ALBXHR/EZOmega in plain, got {b_plain}'

    # 2. 1-staff chant page: lower-staff Ison marks ('Un.', 'F' beside measure number '26') never leak as
    #    Verse-2 lyrics under the upper staff, still build the lower staff's Ison part, and PUA/Antiochian
    #    footers are stripped cleanly.
    gap = 5.0
    lvl = [
        *[{'y': 100.0 + k * gap, 'x0': 60.0, 'x1': 420.0, 'thick': 0.4} for k in range(5)],
        *[{'y': 165.0 + k * gap, 'x0': 60.0, 'x1': 420.0, 'thick': 0.4} for k in range(5)],
    ]
    sts = vector._staves(lvl, [])
    c_signs = [
        {'kind': 'clef G', 'x': 65.0, 'y': 115.0, 'wide': 12.0, 'size': 20.0, 'text': '&'},
        {'kind': 'head black', 'x': 120.0, 'y': 112.5, 'wide': 6.0, 'size': 20.0, 'text': 'q'},
        {'kind': 'head black', 'x': 200.0, 'y': 110.0, 'wide': 6.0, 'size': 20.0, 'text': 'q'},
        {'kind': 'clef G', 'x': 65.0, 'y': 180.0, 'wide': 12.0, 'size': 20.0, 'text': '&'},
        {'kind': 'head black', 'x': 120.0, 'y': 177.5, 'wide': 6.0, 'size': 20.0, 'text': 'q'},
        {'kind': 'head black', 'x': 200.0, 'y': 175.0, 'wide': 6.0, 'size': 20.0, 'text': 'q'},
    ]
    c_up = [
        {'x': 126.0, 'top': 95.0, 'bottom': 112.5},
        {'x': 206.0, 'top': 92.5, 'bottom': 110.0},
        {'x': 126.0, 'top': 160.0, 'bottom': 177.5},
        {'x': 206.0, 'top': 157.5, 'bottom': 175.0},
    ]
    c_words = [
        # Staff 0 real lyrics (with PUA symbol glued to 'Lord,' + standalone PUA ornament)
        {'text': 'Lord,\uf059', 'x0': 114.0, 'x1': 134.0, 'top': 126.0, 'bottom': 136.0, 'fontname': 'Times'},
        {'text': '\uf053', 'x0': 145.0, 'x1': 151.0, 'top': 126.0, 'bottom': 136.0, 'fontname': 'EZFthora'},
        {'text': 'have', 'x0': 194.0, 'x1': 214.0, 'top': 126.0, 'bottom': 136.0, 'fontname': 'Times'},
        # Staff 1 measure number '26' + Ison marks 'Un.' and 'F' sitting at bottom=158 (within 9*gap=45 below Staff 0!)
        {'text': '26', 'x0': 58.0, 'x1': 66.0, 'top': 148.0, 'bottom': 158.0, 'fontname': 'Times'},
        {'text': 'Un.', 'x0': 116.0, 'x1': 130.0, 'top': 148.0, 'bottom': 158.0, 'fontname': 'Times-Bold'},
        {'text': 'F', 'x0': 198.0, 'x1': 206.0, 'top': 148.0, 'bottom': 158.0, 'fontname': 'Times-Bold'},
        # Staff 1 real lyrics ('A' + 'men.' so 'A' is preserved as a real sung syllable!)
        {'text': 'A-', 'x0': 118.0, 'x1': 128.0, 'top': 191.0, 'bottom': 201.0, 'fontname': 'Times'},
        {'text': 'men.', 'x0': 194.0, 'x1': 214.0, 'top': 191.0, 'bottom': 201.0, 'fontname': 'Times'},
        # Antiochian & Public Domain footers below Staff 1 (within 9*gap=45 below Staff 1 bottom=185!)
        {'text': 'Antiochian', 'x0': 110.0, 'x1': 160.0, 'top': 210.0, 'bottom': 220.0, 'fontname': 'Times'},
        {'text': 'Orthodox', 'x0': 165.0, 'x1': 215.0, 'top': 210.0, 'bottom': 220.0, 'fontname': 'Times'},
        {'text': 'Public', 'x0': 115.0, 'x1': 145.0, 'top': 221.0, 'bottom': 229.0, 'fontname': 'Times'},
        {'text': 'Domain', 'x0': 150.0, 'x1': 195.0, 'top': 221.0, 'bottom': 229.0, 'fontname': 'Times'},
    ]
    c_res = vector._read(sts, c_signs, lvl, c_up, [], c_words, 'ChantIsonGuard')
    assert len(c_res['parts']) == 2 and c_res['names'] == {1: 'Ison'}, f'expected Melody+Ison parts: {c_res["names"]}'
    st0_lyrs = [n.get('lyrics') for n in c_res['parts'][0][0]['notes']]
    st1_lyrs = [n.get('lyrics') for n in c_res['parts'][0][1]['notes']]
    assert st0_lyrs == [[(1, 'Lord,', 'single')], [(1, 'have', 'single')]], f'Staff 0 lyrics polluted: {st0_lyrs}'
    assert st1_lyrs == [[(1, 'A', 'begin')], [(1, 'men.', 'end')]], f'Staff 1 real A-men lost: {st1_lyrs}'
    ison_steps = [n['step'] for b in c_res['parts'][1] for n in b['notes']]
    assert 'F' in ison_steps and len(ison_steps) >= 2, f'Measure number blocked Ison marks: {ison_steps}'
    c_abc = to_abc(c_res['parts'], 'ChantIsonGuard', c_res['names'])
    sm, _ = _parts_strict_flags(c_res['parts'])
    assert_roundtrip(c_res['parts'], parse_abc(c_abc, strict_meter=sm, strict_note_durs=True), 'ChantIsonGuard')

    # 3. Stripped-ToUnicode EZ text GID tables (EZOmega 772, ATHONITE 408, Tahoma 7390) + copyright y-band filtering.
    def _fake_ttf_with_loca(loca_len: int) -> bytes:
        hdr = struct.pack('>IH6s', 0x00010000, 1, b'\x00' * 6)
        entry = b'loca' + struct.pack('>III', 0, 28, loca_len)
        return hdr + entry + (b'\x00' * loca_len)

    ez_font_res = {
        'F1': {
            'BaseFont': '/IFNMDD+EZOmega',
            'DescendantFonts': [{'FontDescriptor': {'FontFile2': SimpleNamespace(get_data=lambda: _fake_ttf_with_loca(772))}}],
        },
        'F2': {
            'BaseFont': '/IFNMDC+ATHONITE',
            'DescendantFonts': [{'FontDescriptor': {'FontFile2': SimpleNamespace(get_data=lambda: _fake_ttf_with_loca(408))}}],
        },
        'F3': {
            'BaseFont': '/IFNMGH+Tahoma',
            'DescendantFonts': [{'FontDescriptor': {'FontFile2': SimpleNamespace(get_data=lambda: _fake_ttf_with_loca(7390))}}],
        },
        'F4': {
            'BaseFont': '/IFNMFG+EZPsaltica',
            'DescendantFonts': [{'FontDescriptor': {'FontFile2': SimpleNamespace(get_data=lambda: _fake_ttf_with_loca(212))}}],
        },
    }
    mgids, tgids = byz_mod._ez_gid_tables(SimpleNamespace(page_obj=SimpleNamespace(resources={'Font': ez_font_res})), include_text=True)
    assert 'IFNMFG+EZPsaltica' in mgids and set(tgids) == {'IFNMDD+EZOmega', 'IFNMDC+ATHONITE', 'IFNMGH+Tahoma'}
    assert ''.join(chr(tgids['IFNMDD+EZOmega'][g]) for g in (47, 81, 84, 71, 2, 74, 81, 80)) == 'More hon'
    assert ''.join(chr(tgids['IFNMDC+ATHONITE'][g]) for g in (44, 75, 78, 65, 3, 39)) == 'More H'
    assert chr(tgids['IFNMGH+Tahoma'][3]) == ' '

    evs = [
        {'row': 0, 'cx': 120.0, 'x0': 115.0, 'melisma_cont': False},
        {'row': 0, 'cx': 200.0, 'x0': 195.0, 'melisma_cont': False},
    ]
    b_rows = [{'y': 685.0, 'top': 665.0, 'size': 20.0}]
    b_words = [
        {'text': '(cid:3)(cid:3)', 'x0': 118.0, 'x1': 124.0, 'top': 700.0, 'bottom': 710.0, 'fontname': 'Tahoma'},
        {'text': 'to\uf059', 'x0': 116.0, 'x1': 126.0, 'top': 702.0, 'bottom': 712.0, 'fontname': 'EZOmega'},
        {'text': 'Thee.', 'x0': 192.0, 'x1': 215.0, 'top': 702.0, 'bottom': 712.0, 'fontname': 'EZOmega'},
        *[
            {'text': w, 'x0': 80.0 + 35.0 * idx, 'x1': 110.0 + 35.0 * idx, 'top': 735.0, 'bottom': 745.0, 'fontname': 'Times'}
            for idx, w in enumerate(['Translation', 'copyright', '©', 'Holy', 'Transfiguration', 'Monastery,', 'All', 'rights', 'reserved.'])
        ],
    ]
    byz_mod._attach_lyrics(evs, b_rows, b_words)
    assert [e.get('lyric') for e in evs] == ['to', 'Thee.'], f'Byzantine footer/CID polluted lyrics: {evs}'

    # 4. Escaped hyphenated '*' / '_' lyric tokens suppress all-skip w: lines consistently with assert_roundtrip.
    star_parts = [[{
        'clef': 'G', 'key': 0, 'time': (4, 4, None), 'system': 0,
        'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4,
                   'midi': 67, 'lyrics': [(1, '*', 'begin')]}],
    }]]
    star_abc = to_abc(star_parts, 'StarSkip')
    assert '\nw:' not in star_abc, f'Expected suppressed w: line for pure \\*- token, got:\n{star_abc}'
    assert_roundtrip(star_parts, parse_abc(star_abc, strict_meter=True, strict_note_durs=True), 'StarSkip')

    # 5. Conflicting untied same-(step, octave) duplicate on a tied-in chord note (come_let_us_worship p110)
    #    is deduplicated cleanly without mutating caller dicts or disturbing untied [D,^D,] altered chords.
    untied_dup = {'onset': Fraction(0), 'length': Fraction(3), 'voice': 1, 'step': 'F', 'alter': 0, 'octave': 3,
                  'midi': 53, 'tie_stop': False, 'lyrics': [(1, 'men', 'single')]}
    tied_chord_parts = [[
        {
            'clef': 'F', 'key': 0, 'time': (4, 4, None), 'system': 0,
            'notes': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'step': 'F', 'alter': -1, 'octave': 3,
                       'midi': 52, 'tie_start': True, 'lyrics': [(1, 'A', 'begin')]}],
        },
        {
            'clef': 'F', 'key': 0, 'system': 0,
            'notes': [
                {'onset': Fraction(0), 'length': Fraction(3), 'voice': 1, 'step': 'B', 'alter': 0, 'octave': 2, 'midi': 47},
                {'onset': Fraction(0), 'length': Fraction(3), 'voice': 1, 'step': 'F', 'alter': -1, 'octave': 3,
                 'midi': 52, 'tie_stop': True},
                untied_dup,
                {'onset': Fraction(3), 'length': Fraction(1), 'voice': 1, 'step': 'D', 'alter': 0, 'octave': 3, 'midi': 50},
                {'onset': Fraction(3), 'length': Fraction(1), 'voice': 1, 'step': 'D', 'alter': 1, 'octave': 3, 'midi': 51},
            ],
        },
    ]]
    tc_abc = to_abc(tied_chord_parts, 'TiedChordConflict')
    assert '[D,^D,]' in tc_abc and '[B,,F,]3' in tc_abc, f'Unexpected tied-chord ABC:\n{tc_abc}'
    assert_roundtrip(tied_chord_parts, parse_abc(tc_abc, strict_meter=True, strict_note_durs=True), 'TiedChordConflict')


def test_thick_photocopy_omr_meter_rest_ocr_and_lyrics() -> None:
    """Tests heavy-photocopy OMR/meter/OCR/lyric fixes: split 4+2 choral+piano system rejoin, toner-filled cut-time C|,
    barline/doxology OCR trigram & carried-word mending, wrapped reciting continuation + empty-measure cue stripping,
    and single-page _read_case_measure_range fallback."""
    import json
    import tempfile
    from bench import eval_printed
    from scorereader import lyrics as lyrics_mod, meter as meter_mod, ocr as ocr_mod, reader as reader_mod

    # 1. Split 4+2 == 6 choral+piano system rejoin (when another system on the page has 6 staves).
    sp = 20.0
    staves_split = []
    y_cur = 100.0
    for sys_id, cnt in ((0, 4), (1, 2), (2, 6)):
        for num in range(cnt):
            rows = [y_cur + k * sp for k in range(5)]
            staves_split.append({'system': sys_id, 'number': num, 'x0': 120.0, 'x1': 1800.0, 'rows': rows, 'space': sp})
            y_cur += 7.0 * sp
        y_cur += (3.0 * sp if sys_id == 0 else 10.0 * sp)
    reader_mod._rejoin_split_large_systems(staves_split, sp)
    assert [s['system'] for s in staves_split] == [0] * 6 + [1] * 6
    assert [s['number'] for s in staves_split] == list(range(6)) + list(range(6))

    # 2. Toner-filled tall cut-time C| detection in meter.bold_commons.
    h_img, w_img = 260, 400
    ink = np.zeros((h_img, w_img), dtype=np.uint8)
    lines = np.zeros((h_img, w_img), dtype=np.uint8)
    rows_m = [80.0 + k * sp for k in range(5)]
    for r_y in rows_m:
        ry_i = int(round(r_y))
        ink[ry_i - 1:ry_i + 2, 40:360] = 1
        lines[ry_i - 1:ry_i + 2, 40:360] = 1
    # Draw bold toner-filled C arc centered at (x=150, y=120) plus vertical cut-time slash protruding +/-0.45*sp.
    cv2.ellipse(ink, (150, 120), (13, 19), 0, 45, 315, 1, thickness=7)
    ink[int(round(rows_m[1] - 0.55 * sp)):int(round(rows_m[3] + 0.55 * sp)) + 1, 148:153] = 1
    staff_m = {'rows': rows_m, 'space': sp, 'thick': 3.0, 'x0': 40.0, 'x1': 360.0, 'system': 0, 'number': 0}
    layers_m = {'ink': ink, 'lines': lines, 'stems': np.zeros_like(ink), 'holes': np.zeros_like(ink), 'space': sp, 'staves': [staff_m]}
    bcs = meter_mod.bold_commons(layers_m, staff_m, 110.0, 200.0)
    assert bcs and bcs[0].get('cut') is True, f'Expected toner-filled C| cut=True, got {bcs}'

    # 3. OCR barline-clipped 'many |ears to' -> 'many years to', doxology 'how -> now', and carried 'par-a- | dies -> dise' / 'an- | GAEL-IC -> GEL-IC'.
    lex = lyrics_mod.default_words()
    known = ocr_mod._known(lex)
    ways = ocr_mod._ways(lex, known)
    row_bar = [
        {'text': 'Ma', 'x0': 100.0, 'x1': 130.0, 'join': True, 'sure': 92.0},
        {'text': 'ny', 'x0': 140.0, 'x1': 165.0, 'join': False, 'sure': 92.0},
        {'text': 'ears', 'x0': 202.0, 'x1': 245.0, 'join': False, 'sure': 78.0},
        {'text': 'to', 'x0': 260.0, 'x1': 280.0, 'join': False, 'sure': 95.0},
        {'text': 'thee', 'x0': 295.0, 'x1': 335.0, 'join': False, 'sure': 95.0},
    ]
    known_bar = ocr_mod._Known({'many': 500, 'years': 600, 'ears': 50, 'to': 1000, 'thee': 800})
    known_bar.pairs = frozenset({('many', 'years'), ('years', 'to'), ('ears', 'to'), ('to', 'thee')})
    mended_bar = ocr_mod._mend_trigram(row_bar, known_bar, band={'bar_xs': [200.0], 'space': 20.0})
    assert mended_bar[2]['text'] == 'years', f'Expected years, got {mended_bar}'

    row_dox = [
        {'text': 'Both', 'x0': 100.0, 'x1': 140.0, 'join': False, 'sure': 90.0},
        {'text': 'how', 'x0': 155.0, 'x1': 190.0, 'join': False, 'sure': 74.0},
        {'text': 'and', 'x0': 205.0, 'x1': 235.0, 'join': False, 'sure': 92.0},
        {'text': 'ever', 'x0': 250.0, 'x1': 290.0, 'join': False, 'sure': 92.0},
    ]
    assert ocr_mod._mend_trigram(row_dox, known)[1]['text'] == 'now'

    known_p = ocr_mod._Known({'paradise': 200, 'dies': 10})
    ways_p = ocr_mod._Ways({'paradise': ('par', 'a', 'dise')})
    row_dies = [{'text': 'dies', 'x0': 100.0, 'x1': 145.0, 'join': False, 'sure': 80.0}]
    assert ocr_mod._mend_hyphenated(row_dies, known_p, ways_p, carried='para')[0]['text'] == 'dise'

    row_gael = [
        {'text': 'GAEL', 'x0': 100.0, 'x1': 150.0, 'join': True, 'sure': 72.0},
        {'text': 'IC', 'x0': 165.0, 'x1': 190.0, 'join': False, 'sure': 88.0},
        {'text': 'HOST', 'x0': 210.0, 'x1': 260.0, 'join': False, 'sure': 93.0},
    ]
    mended_gael = ocr_mod._mend_hyphenated(row_gael, known, ways, carried='an')
    assert [s['text'] for s in mended_gael[:2]] == ['GEL', 'IC'], f'Expected GEL-IC, got {mended_gael}'

    # 4. lyrics.set_under: empty cue measure stripping + wrapped 2-line reciting continuation with trailing cadence notes.
    st_ly = {'rows': [100.0 + k * sp for k in range(5)], 'space': sp, 'x0': 80.0, 'x1': 900.0, 'system': 0, 'number': 0}
    notes_ly = [
        {'staff': 0, 'x': 350.0, 'voice': 1, 'midi': 69},
        {'staff': 0, 'x': 680.0, 'voice': 1, 'midi': 69},
        {'staff': 0, 'x': 760.0, 'voice': 1, 'midi': 69},
    ]
    pnotes_ly = [dict(n) for n in notes_ly]
    bands_ly = [
        {'top': 210, 'bottom': 232, 'x0': 110, 'x1': 520},
        {'top': 236, 'bottom': 258, 'x0': 340, 'x1': 790},
    ]
    syls_ly = [
        {'band': (0, 0), 'x0': 115.0, 'x1': 130.0, 'text': 'O', 'join': False},
        {'band': (0, 0), 'x0': 140.0, 'x1': 175.0, 'text': 'Son', 'join': False},
        {'band': (0, 0), 'x0': 345.0, 'x1': 395.0, 'text': 'Glory', 'join': False},
        {'band': (0, 0), 'x0': 405.0, 'x1': 425.0, 'text': 'to', 'join': False},
        {'band': (0, 0), 'x0': 435.0, 'x1': 465.0, 'text': 'the', 'join': False},
        {'band': (0, 0), 'x0': 475.0, 'x1': 520.0, 'text': 'Father,', 'join': False},
        {'band': (0, 1), 'x0': 345.0, 'x1': 380.0, 'text': 'and', 'join': False},
        {'band': (0, 1), 'x0': 390.0, 'x1': 410.0, 'text': 'to', 'join': False},
        {'band': (0, 1), 'x0': 420.0, 'x1': 450.0, 'text': 'the', 'join': False},
        {'band': (0, 1), 'x0': 460.0, 'x1': 495.0, 'text': 'Son,', 'join': False},
        {'band': (0, 1), 'x0': 505.0, 'x1': 540.0, 'text': 'and', 'join': False},
        {'band': (0, 1), 'x0': 550.0, 'x1': 600.0, 'text': 'Holy', 'join': False},
        {'band': (0, 1), 'x0': 672.0, 'x1': 705.0, 'text': 'Spi', 'join': True},
        {'band': (0, 1), 'x0': 752.0, 'x1': 785.0, 'text': 'rit', 'join': False},
    ]
    res_ly = {
        'layers': {'staves': [st_ly], 'words': bands_ly, 'space': sp},
        'notes': notes_ly,
        'part_notes': pnotes_ly,
        'bars': {0: [260.0, 640.0]},
    }
    lyrics_mod.set_under(res_ly, syls_ly, page=0)
    assert 'Son' in notes_ly[0]['lyric'] and 'O Son' not in notes_ly[0]['lyric'], f'Unexpected recited lyric: {notes_ly}'
    assert notes_ly[1]['lyric'] == 'Spi' and notes_ly[2]['lyric'] == 'rit', f'Expected cadence lyrics on verse 1: {notes_ly}'

    # 5. eval_printed._read_case_measure_range single-page '-p{page}.musicxml' fallback.
    xml_two_m = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>S</part-name></score-part></part-list>'
        '<part id="P1">'
        '<measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note></measure>'
        '<measure number="2">'
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note></measure>'
        '</part></score-partwise>'
    )
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / 'single-case-p3.musicxml').write_text(xml_two_m, encoding='utf-8')
        parsed_m, dropped_m = eval_printed._read_case_measure_range(tp, {'id': 'single-case', 'pages': [3]}, [1, 1])
        assert dropped_m == 1 and len(parsed_m['notes'][0]) == 1 and parsed_m['notes'][0][0]['midi'] == 67

    # 6. music.build_staff polyphonic 4/4 flanked-quarter eighth-flag restoration ([3/2, 1/2, 1->1/2, 1/2, 1] vs whole note 4),
    #    reader.voice_rests empty-slot safety, and bench/thick_printed_audit.json schema integrity.
    from scorereader import music as music_mod
    st_b = {'rows': [100.0 + k * sp for k in range(5)], 'space': sp, 'x0': 80.0, 'x1': 900.0}
    cols_44 = [
        [
            {'x': 150.0, 'place': 1, 'voice': 1, 'length': Fraction(3, 2), 'stem_x': 160.0, 'head': {'dot': True, 'stems': [{'direction': 'up', 'x': 160}]}},
            {'x': 150.0, 'place': -1, 'voice': 2, 'length': Fraction(4), 'stem_x': None, 'head': {'hollow': True, 'stems': []}},
        ],
        [{'x': 260.0, 'place': 0, 'voice': 1, 'length': Fraction(1, 2), 'stem_x': 270.0, 'head': {'stems': [{'direction': 'up', 'x': 270}]}}],
        [{'x': 330.0, 'place': -1, 'voice': 1, 'length': Fraction(1), 'stem_x': 340.0, 'head': {'stems': [{'direction': 'up', 'x': 340}]}}],
        [{'x': 400.0, 'place': 0, 'voice': 1, 'length': Fraction(1, 2), 'stem_x': 410.0, 'head': {'stems': [{'direction': 'up', 'x': 410}]}}],
        [{'x': 470.0, 'place': 1, 'voice': 1, 'length': Fraction(1), 'stem_x': 480.0, 'head': {'stems': [{'direction': 'up', 'x': 480}]}}],
    ]
    built_44 = music_mod.build_staff(st_b, [], [], 'G', 0, sp, measures=[cols_44])[0]
    v1_44 = [n for n in built_44 if n['voice'] == 1]
    assert sum((n['length'] for n in v1_44), Fraction(0)) == Fraction(4), f'Expected 4-beat reconciled sum, got {v1_44}'

    vr_empty = reader_mod.voice_rests(
        st_b,
        [[], [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'x': 500.0, 'place': 1, 'head': {'cy': 135.0, 'stems': []}}]],
        [[], [[{'x': 500.0, 'voice': 1, 'length': Fraction(4)}]]],
        [380.0],
        [{'kind': 'block', 'x': 500.0, 'x0': 490.0, 'x1': 510.0, 'top': 135.0, 'bottom': 142.0, 'hangs': True, 'middle': 0.0}],
        sp,
    )
    assert 1 in vr_empty, f'Expected rest attached to post-empty slot 1, got {vr_empty}'

    thick_audit = json.loads((ROOT / 'bench' / 'thick_printed_audit.json').read_text(encoding='utf-8'))
    assert isinstance(thick_audit.get('cases'), dict) and len(thick_audit['cases']) >= 10
    for cid, crule in thick_audit['cases'].items():
        assert isinstance(crule.get('evidence'), str) and 'Visually verified' in crule['evidence'], f'Missing visual evidence on {cid}'


def test_multilingual_scanned_ocr_bilingual_arabic_byz_and_roundtrip() -> None:
    """Comprehensive unit + 300-DPI E2E verification for multilingual scanned lyrics:
    - Smart sibling-script Tesseract fallbacks (`chu -> rus`, `grc -> ell`) & split `--second` tessdata
    - Bilingual `eng+<script>` per-band routing & English lexicon/LyricNet isolation (including transliteration)
    - Spaced LTR Arabic x-alignment, harakat combining marks, tatweels (`ـ`), and bracket-hyphen repair
    - Cyrillic/Slavonic pre-reform `і` (`!` -> `і`), Greek micro-sign (`µ` -> `μ`), Unicode `_mend_page_repeat`
    - Stacked verses across `clean_page` seams, footer filtering, scanned Byzantine Arabic, `folder` CLI, and ABC roundtrip.
    """
    import tempfile
    import xml.etree.ElementTree as ET
    from PIL import Image, ImageDraw, ImageFont
    from scorereader import byz_scan, cli, lyrics, ocr, scripts
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import assert_roundtrip, musicxml_to_parts, parse_abc

    # 1. Smart sibling-script fallback & split-folder --second tessdata resolution
    assert scripts.resolve_installed_languages('slavonic', {'eng', 'rus'}) == ('rus', {'chu': 'rus'}, [])
    assert scripts.resolve_installed_languages('eng+polytonic', {'eng', 'ell'}) == ('eng+ell', {'grc': 'ell'}, [])
    assert scripts.resolve_installed_languages('arabic', {'eng', 'rus'}) == ('ara', {}, ['ara'])
    assert scripts.normalize_lyric('µεγάλα') == 'μεγάλα'
    assert not scripts.is_lyric_letter('\u0640') and not scripts.has_lyric_letters('\u0640\u0640')
    assert scripts.has_lyric_letters('قُدُّوـ') and scripts.has_lyric_letters('ـسٌ')

    prev_sec = os.environ.get('SCOREREADER_OCR_SECOND')
    prev_td_prefix = os.environ.get('TESSDATA_PREFIX')
    try:
        with tempfile.TemporaryDirectory() as tmp_prim, tempfile.TemporaryDirectory() as tmp_td:
            # Isolate primary tessdata to a temp dir with ONLY eng.traineddata so external
            # TESSDATA_PREFIX packs (e.g. out/tools/tessdata) never preempt the --second mock dir.
            (Path(tmp_prim) / 'eng.traineddata').write_bytes(b'dummy')
            os.environ['TESSDATA_PREFIX'] = tmp_prim
            # Create a dummy custom --second folder holding ONLY rus.traineddata (no eng.traineddata)
            (Path(tmp_td) / 'rus.traineddata').write_bytes(b'dummy')
            os.environ['SCOREREADER_OCR_SECOND'] = tmp_td
            if ocr.available():
                eff_lg, fbs, miss, prim_map, _ = ocr.resolve_ocr_languages('eng+slavonic')
                assert eff_lg == 'eng+rus' and fbs == {'chu': 'rus'} and miss == [], (eff_lg, fbs, miss)
                assert prim_map.get('eng') is None and prim_map.get('rus') == tmp_td, prim_map
                assert ocr.missing_languages('eng+slavonic') == []
                assert ocr.language_fallbacks('eng+slavonic') == {'chu': 'rus'}
    finally:
        if prev_sec is None:
            os.environ.pop('SCOREREADER_OCR_SECOND', None)
        else:
            os.environ['SCOREREADER_OCR_SECOND'] = prev_sec
        if prev_td_prefix is None:
            os.environ.pop('TESSDATA_PREFIX', None)
        else:
            os.environ['TESSDATA_PREFIX'] = prev_td_prefix

    # 2. Pre-reform Cyrillic decimal `і` repair & Arabic bracket-hyphen / tatweel / harakat handling
    cleaned_cyr = ocr._clean_non_eng_words(
        [('Хр!', 10.0, 42.0, 74.0), ('-', 48.0, 56.0, 92.0), ('стосъ', 64.0, 120.0, 94.0), ('м!ръ', 140.0, 185.0, 81.0)],
        'rus',
    )
    assert [w[0] for w in cleaned_cyr] == ['Хрі', '-', 'стосъ', 'міръ'], cleaned_cyr

    cleaned_ara = ocr._clean_non_eng_words(
        [('[قُدُّوـ]', 10.0, 60.0, 32.0), ('[|]', 72.0, 84.0, 35.0), ('ـسٌ', 98.0, 130.0, 44.0), ('١', 145.0, 150.0, 18.0), ('يَا', 165.0, 190.0, 14.0)],
        'ara',
    )
    assert [w[0] for w in cleaned_ara] == ['قُدُّوـ', '-', 'ـسٌ', 'يَا'], cleaned_ara
    ara_syls = ocr._syllables(cleaned_ara, known=None, high=36.0)
    assert [(s['text'], s['join']) for s in ara_syls] == [('قُدُّوـ', True), ('ـسٌ', False), ('يَا', False)], ara_syls
    assert ocr._lyric_sane(cleaned_ara, ara_syls, min_chars=4, min_vowel_words=1)

    # RTL Tesseract Arabic trailing hyphens ('مَ-', 'سِيحُ-') sit on the visual LEFT of each syllable
    # and must join the PREVIOUS LTR syllable, never fuse 'سِيحُ' forward to 'قَامَ'; standalone '|' stays a barline.
    rtl_hyph = ocr._clean_non_eng_words(
        [('ال', 10.0, 40.0, 84.0), ('مَ-', 60.0, 100.0, 40.0), ('سِيحُ-', 120.0, 200.0, 45.0), ('|', 218.0, 222.0, 70.0), ('قَامَ', 240.0, 300.0, 75.0)],
        'ara',
    )
    rtl_syls = ocr._syllables(rtl_hyph, known=None, high=36.0)
    assert [(s['text'], s['join']) for s in rtl_syls] == [
        ('ال', True), ('مَ', True), ('سِيحُ', False), ('قَامَ', False),
    ], rtl_syls

    # Vowelized Arabic Verse 1 with low Tesseract harakat confidence (~28) must NOT be cleared by _stray_first
    # when stacked above a high-confidence (95.0) English Verse 2!
    ara_v1 = [{'text': w, 'join': False, 'sure': 28.0} for w in ('قُدُّوسٌ', 'اللّٰهُ', 'قُدُّوسٌ', 'القَوِيُّ')]
    eng_v2 = [{'text': w, 'join': False, 'sure': 95.0} for w in ('Holy', 'God,', 'Holy', 'Mighty')]
    assert ocr._stray_first([(ara_v1, 28.0), (eng_v2, 95.0)], known=None) is False

    # Unicode-preserving _mend_page_repeat must NOT fold Cyrillic `й` -> `и` ('Святый' != 'святии')
    rep_rows = [
        [{'text': 'Святый', 'join': False, 'sure': 92.0}, {'text': 'Божий', 'join': False, 'sure': 91.0}],
        [{'text': 'Святый', 'join': False, 'sure': 90.0}, {'text': 'Божий', 'join': False, 'sure': 89.0}],
        [{'text': 'Святыи', 'join': False, 'sure': 54.0}, {'text': 'Божии', 'join': False, 'sure': 58.0}],
    ]
    ocr._mend_page_repeat(rep_rows)
    assert rep_rows[0][0]['text'] == 'Святый' and rep_rows[2][0]['text'] == 'Святый', rep_rows
    assert rep_rows[2][1]['text'] == 'Божий', rep_rows

    # 3. Per-band script routing probe scorer
    eng_lex = lyrics.default_words()
    eng_known = ocr._known(eng_lex)
    sc_rus_on_cyr = ocr._score_lang_probe([('Хрістосъ', 10, 90, 91.0), ('воскресе', 110, 195, 94.0)], 'rus')
    sc_eng_on_cyr = ocr._score_lang_probe([('Xplcrocb', 10, 90, 48.0), ('Bockpece', 110, 195, 52.0)], 'eng', eng_known)
    assert sc_rus_on_cyr > sc_eng_on_cyr + 500.0, (sc_rus_on_cyr, sc_eng_on_cyr)

    # 4. Stacked verse across clean_page inter-system seam & liturgical footer filtering
    staves_2 = [
        {'rows': [100.0 + k * 20.0 for k in range(5)], 'x0': 100.0, 'x1': 1100.0, 'number': 0},
        {'rows': [430.0 + k * 20.0 for k in range(5)], 'x0': 100.0, 'x1': 1100.0, 'number': 0},
    ]
    b_v1 = {'top': 210.0, 'bottom': 234.0, 'x0': 140.0, 'x1': 980.0}
    b_v2_seam = {'top': 345.0, 'bottom': 368.0, 'x0': 140.0, 'x1': 980.0}  # gap_prev=111 > 2.6*24, gap_next=62 < gap_prev
    r_v1_grk = [{'text': t, 'x0': 150.0 + 140 * i, 'x1': 195.0 + 140 * i, 'join': i in (0, 2, 3)}
                for i, t in enumerate(('Χρι', 'στὸς', 'ἀ', 'νέ', 'στη', 'ἐκ'))]
    r_v2_lat = [{'text': t, 'x0': 152.0 + 140 * i, 'x1': 198.0 + 140 * i, 'join': i in (0, 2, 3)}
                for i, t in enumerate(('Chri', 'stos', 'a', 'ne', 'sti', 'ek'))]
    assert lyrics._is_stacked_verse(b_v2_seam, b_v1, staves_2, 20.0, r_v2_lat, prev_row=r_v1_grk) is True
    footer_row = [{'text': t, 'x0': 120.0 + 60 * i, 'x1': 170.0 + 60 * i, 'join': False}
                  for i, t in enumerate(('Copyright', '©', '2024', 'All', 'rights', 'reserved.'))]
    assert lyrics._is_cue_band(b_v2_seam, footer_row, None, None, staves_2[0], 20.0) is True

    # 5. Strict MusicXML + ABC 2.1 multi-verse UTF-8 roundtrip (Slavonic titlos, Polytonic Greek, Arabic tatweels + BiDi)
    mv_notes = []
    v1_samples = [('Гдⷭ҇и', 'single'), ('Χρι', 'begin'), ('στὸς', 'end'), ('\u200fقُدُّوـ', 'begin'), ('ـسٌ', 'end'), ('Ст҃ы́й', 'single')]
    v2_samples = [('Lord,', 'single'), ('Christ', 'single'), ('is', 'single'), ('Ho', 'begin'), ('ly', 'end'), ('One!', 'single')]
    for idx_n, ((t1, s1), (t2, s2)) in enumerate(zip(v1_samples, v2_samples)):
        mv_notes.append({
            'voice': 1, 'onset': Fraction(idx_n), 'length': Fraction(1),
            'step': ['G', 'A', 'B', 'C', 'B', 'A'][idx_n], 'alter': 0, 'octave': 5 if idx_n == 3 else 4,
            'midi': [67, 69, 71, 72, 71, 69][idx_n],
            'lyric': t1, 'syllabic': s1,
            'lyrics': [(1, t1, s1), (2, t2, s2)],
        })
    mv_parts = [[
        {'clef': 'G', 'key': 0, 'time': (3, 4, None), 'notes': mv_notes[:3], 'rests': [], 'graces': []},
        {'clef': 'G', 'key': 0, 'time': (3, 4, None), 'notes': [dict(n, onset=n['onset'] - Fraction(3)) for n in mv_notes[3:]], 'rests': [], 'graces': []},
    ]]
    mv_xml = musicxml(mv_parts, '\u200fMultilingual Pascha Hymn')
    ET.fromstring(mv_xml)
    mv_abc = to_abc(mv_parts, '\u200fMultilingual Pascha Hymn')
    mv_parsed = parse_abc(mv_abc, strict_meter=True, strict_note_durs=True)
    with tempfile.TemporaryDirectory() as td_xml:
        xp = Path(td_xml) / 'mv.musicxml'
        xp.write_text(mv_xml, encoding='utf-8')
        rt_parts, _, _ = musicxml_to_parts(xp, None)
        assert_roundtrip(rt_parts, mv_parsed, title='Multilingual Pascha Hymn')

    # 6. Live 300-DPI scanned OCR end-to-end tests when multilingual traineddata is available locally
    cand_tess_dirs = [
        d for d in (
            os.environ.get('SCOREREADER_OCR_SECOND', ''),
            os.environ.get('TESSDATA_PREFIX', ''),
            str(ROOT / 'out' / 'tools' / 'tessdata'),
            '/home/sweet_cicero/Projects/ScoreReader/out/tools/tessdata',
        )
        if d and os.path.isdir(d)
    ]
    tess_dir = next(
        (d for d in cand_tess_dirs if {'rus', 'grc', 'ara'}.issubset(scripts.installed_tesseract_langs('tesseract', d))),
        None,
    )
    has_sys_multi = {'rus', 'grc', 'ara'}.issubset(scripts.installed_tesseract_langs())
    noto_serif = Path('/usr/share/fonts/noto/NotoSerif-Regular.ttf')
    noto_ara = Path('/usr/share/fonts/noto/NotoNaskhArabic-Regular.ttf')
    if ocr.available() and (tess_dir or has_sys_multi) and noto_serif.is_file() and noto_ara.is_file():
        f_lat = ImageFont.truetype(str(noto_serif), 30)
        f_ara = ImageFont.truetype(str(noto_ara), 32)

        def _render_bilingual_page(verses: list[list[str]], degrade: bool = False) -> np.ndarray:
            W, H = 1520, 480
            canvas = np.full((H, W), 255, dtype=np.uint8)
            sp_px, y_st, xl, xr = 20, 120, 110, 1410
            for k_l in range(5):
                cv2.line(canvas, (xl, y_st + k_l * sp_px), (xr, y_st + k_l * sp_px), 0, 2)
            for bx in (xl, (xl + xr) // 2, xr):
                cv2.line(canvas, (bx, y_st), (bx, y_st + 4 * sp_px), 0, 3)
            cv2.circle(canvas, (xl + 30, y_st + 3 * sp_px), 13, 0, 3)
            cv2.line(canvas, (xl + 36, y_st - 15), (xl + 32, y_st + 4 * sp_px + 16), 0, 3)
            nxs = [260 + i_n * 195 for i_n in range(6)]
            nys = [y_st + 3 * sp_px, y_st + 50, y_st + 40, y_st + 50, y_st + 60, y_st + 70]
            for nx, ny in zip(nxs, nys):
                cv2.ellipse(canvas, (nx, ny), (12, 9), -20, 0, 360, 0, -1)
                cv2.line(canvas, (nx + 11, ny), (nx + 11, ny - 64), 0, 3)
            pil_im = Image.fromarray(canvas)
            draw_im = ImageDraw.Draw(pil_im)
            for v_i, v_syls in enumerate(verses):
                vy = y_st + 4 * sp_px + 56 + v_i * 64
                for i_s, syl_t in enumerate(v_syls):
                    nx = nxs[i_s]
                    hyph = syl_t.endswith('-')
                    core_s = syl_t[:-1] if hyph else syl_t
                    font_s = f_ara if scripts.is_abjad_text(core_s) else f_lat
                    draw_im.text((nx, vy), core_s, font=font_s, fill=0, anchor='mm')
                    if hyph and i_s + 1 < len(nxs):
                        draw_im.text(((nx + nxs[i_s + 1]) // 2, vy), '-', font=f_lat, fill=0, anchor='mm')
            arr_im = np.array(pil_im)
            if degrade:
                rng = np.random.default_rng(7)
                arr_im = cv2.GaussianBlur(arr_im, (3, 3), 0.7)
                arr_im = np.clip(arr_im.astype(np.float32) + rng.normal(0.0, 8.0, size=arr_im.shape), 0, 255).astype(np.uint8)
            return arr_im

        prev_lang_env = os.environ.get('SCOREREADER_OCR_LANGUAGE')
        prev_sec_env = os.environ.get('SCOREREADER_OCR_SECOND')
        try:
            with tempfile.TemporaryDirectory() as td_e2e:
                t_root = Path(td_e2e)
                in_folder = t_root / 'scores'
                in_folder.mkdir()
                sec_args = [] if has_sys_multi else (['--second', tess_dir] if tess_dir else [])
                for case_name, lang_arg, v_in, exp_script, deg_flag in (
                    ('slav_eng', 'eng+slavonic', [
                        ['Хрі-', 'стосъ', 'вос-', 'кре-', 'се', 'днесь'],
                        ['Christ', 'is', 'ris-', 'en', 'from', 'death'],
                    ], 'cyrillic', True),
                    ('grc_eng', 'eng+polytonic', [
                        ['Χρι-', 'στὸς', 'ἀ-', 'νέ-', 'στη', 'νῦν'],
                        ['Christ', 'is', 'ris-', 'en', 'from', 'death'],
                    ], 'greek', True),
                    ('ara_eng', 'eng+arabic', [
                        ['قُدُّوسٌ', 'اللّٰهُ', 'قُدُّوسٌ', 'القَوِيُّ', 'لَا', 'يَمُوتُ'],
                        ['Ho-', 'ly', 'God,', 'Might-', 'y', 'One'],
                    ], 'arabic', False),
                ):
                    p_img = in_folder / f'{case_name}.png'
                    cv2.imwrite(str(p_img), _render_bilingual_page(v_in, degrade=deg_flag))
                    out_c = t_root / f'out_{case_name}'
                    rc = cli.main(['read', str(p_img), '--out', str(out_c), '--name', case_name,
                                   '--tesseract', '--language', lang_arg, '--abc', *sec_args])
                    assert rc == 0, f'{case_name} failed with exit {rc}'
                    xp = out_c / f'{case_name}.musicxml'
                    ap = out_c / f'{case_name}.abc'
                    parsed_c = parse_abc(ap.read_text(encoding='utf-8'), strict_meter=False, strict_note_durs=True)
                    parts_c, _, _ = musicxml_to_parts(xp, None)
                    assert_roundtrip(parts_c, parsed_c, title=case_name)
                    v1_out = [t for b in parts_c[0] for n in b['notes'] for vn, t, _ in (n.get('lyrics') or ()) if vn == 1]
                    v2_out = [t for b in parts_c[0] for n in b['notes'] for vn, t, _ in (n.get('lyrics') or ()) if vn == 2]
                    assert len(v1_out) == 6 and len(v2_out) == 6, f'{case_name}: v1={v1_out}, v2={v2_out}'
                    assert scripts.detect_script(' '.join(v1_out)) in (exp_script, 'slavonic'), f'{case_name} bad v1 script: {v1_out}'
                    assert scripts.detect_script(' '.join(v2_out)) == 'latin', f'{case_name} bad v2 script: {v2_out}'
                    if case_name == 'ara_eng':
                        # Verify LTR temporal note order preserved (1st word 'قدوس', 5th word 'لا', 6th word 'يموت')
                        assert 'ق' in v1_out[0] and 'ل' in v1_out[4] and ('ت' in v1_out[-1] or 'و' in v1_out[-1]), (
                            f'Arabic LTR note order reversed: {v1_out}'
                        )

                # Verify `folder` CLI command propagates --language & --second across a folder of scores
                folder_out = t_root / 'out_folder'
                rc_f = cli.main(['folder', str(in_folder), '--out', str(folder_out),
                                 '--tesseract', '--language', 'eng+slavonic', '--abc', *sec_args])
                assert rc_f == 0 and (folder_out / 'folder.json').is_file()

                # Verify scanned Byzantine connected cursive Arabic lyric band detection & OCR
                byz_im = np.full((340, 1400), 255, dtype=np.uint8)
                for i_b in range(6):
                    bx0 = 150 + i_b * 190
                    cv2.rectangle(byz_im, (bx0, 95), (bx0 + 82, 107), 0, -1)
                pil_b = Image.fromarray(byz_im)
                dr_b = ImageDraw.Draw(pil_b)
                for i_b, aw in enumerate(('قُدُّوسٌ', 'اللّٰهُ', 'قُدُّوسٌ', 'القَوِيُّ', 'لَا', 'يَمُوتُ')):
                    dr_b.text((190 + i_b * 190, 175), aw, font=f_ara, fill=0, anchor='mm')
                byz_arr = np.array(pil_b)
                if tess_dir:
                    os.environ['SCOREREADER_OCR_SECOND'] = tess_dir
                seg_b = byz_scan.segment_byzantine_image(byz_arr, deskew=False)
                assert seg_b['rows'] and 'lyr_y0' in seg_b['rows'][0], f"Byzantine Arabic lyr_y0 missed: {seg_b['rows']}"
                _, b_words = byz_scan._ocr_header_and_lyrics(
                    seg_b['clean'], seg_b['rows'], seg_b['scale'], use_tesseract=True, language_spec='ara',
                )
                assert len(b_words) == 6 and all(scripts.is_abjad_text(w['text']) for w in b_words), b_words
                assert [w['x0'] for w in b_words] == sorted(w['x0'] for w in b_words), b_words
        finally:
            if prev_lang_env is None:
                os.environ.pop('SCOREREADER_OCR_LANGUAGE', None)
            else:
                os.environ['SCOREREADER_OCR_LANGUAGE'] = prev_lang_env
            if prev_sec_env is None:
                os.environ.pop('SCOREREADER_OCR_SECOND', None)
            else:
                os.environ['SCOREREADER_OCR_SECOND'] = prev_sec_env


def test_tatweel_arabic_rejoining_and_degraded_byzantine_ocr() -> None:
    """Verifies virtual RTL tatweel-split Arabic word rejoining, phonological grapheme re-partitioning,
    cross-system `lead_join` syllabic tagging, harakat/rasm mending, Greek compound splitting, melisma
    underline scrubbing, and degraded scanned Byzantine multilingual segmentation & OCR."""
    import tempfile
    from PIL import Image, ImageDraw, ImageFont
    from scorereader import byz_scan, cli, lyrics, ocr, scripts
    from scorereader.abc_export import to_abc
    from bench.test_abc_roundtrip import assert_roundtrip, musicxml_to_parts, parse_abc

    # 1. Phonological Arabic grapheme re-partitioning across LTR note cluster widths
    assert ocr._partition_arabic_word('المَسِيحُ', [30, 42, 78]) == ['ال', 'مَ', 'سِيحُ']
    assert ocr._partition_arabic_word('بَيْنِ', [38, 34]) == ['بَيْ', 'نِ']
    assert ocr._partition_arabic_word('الأَمْوَاتِ', [54, 62]) == ['الأَمْ', 'وَاتِ']
    assert ocr._partition_arabic_word('الحَيَاةَ', [50, 52]) == ['الحَ', 'يَاةَ']

    # 2. Conservative Arabic harakat/rasm typo mending (preserving harakat & high-conf OOV words)
    assert ocr._mend_arabic_word('المَؤْتَ', 45.0) == ('المَوْتَ', True)
    assert ocr._mend_arabic_word('المَؤت', 85.0) == ('المَوت', True)
    m_qud, ok_qud = ocr._mend_arabic_word('قُنُوسٌ', 42.0)
    assert ok_qud and ocr._ara_skeleton(m_qud) == 'قدوس' and '\u064f' in m_qud, (m_qud, ok_qud)
    # High-confidence OOV proper noun must never be altered
    assert ocr._mend_arabic_word('برثولوماوس', 86.0) == ('برثولوماوس', False)

    # 3. Greek touching-word compound & interior breathing splitter + intra-page inflection disambiguation
    split_grc = ocr._split_merged_non_eng_tokens(
        [
            ('Ἁγίων', 10.0, 70.0, 92.0),
            ('ἀνάπαυσον', 80.0, 175.0, 93.0),
            ('Χριστέ', 185.0, 250.0, 91.0),
            ('Ἁγίωάνάπαυσον', 260.0, 400.0, 48.0),
            ('ἀνάπαυσδριστέ', 410.0, 550.0, 46.0),
            ('Ἁγίωάνάπαυσονχριστέ.', 560.0, 760.0, 44.0),
        ],
        'grc',
    )
    grc_skels = [ocr._non_eng_skeleton(t, 'grc') for t, _, _, _ in split_grc]
    assert grc_skels == [
        'αγιων', 'αναπαυσον', 'χριστε',
        'αγιων', 'αναπαυσον',
        'αναπαυσον', 'χριστε',
        'αγιων', 'αναπαυσον', 'χριστε',
    ], split_grc
    assert split_grc[-1][0].endswith('.'), split_grc

    # 4. Melisma extender underline scrubber erases baseline `_______` rules without erasing upper letter ink
    strip_u = np.full((56, 260), 255, dtype=np.uint8)
    cv2.rectangle(strip_u, (24, 16), (76, 36), 0, -1)   # simulated word body
    cv2.line(strip_u, (76, 40), (235, 40), 0, 3)        # connected baseline melisma extender rule
    scrubbed_u = ocr._scrub_melisma_underlines(strip_u, 10.0, 44.0, is_ara=False)
    assert int((scrubbed_u[18:34, 28:72] < 128).sum()) > 500, 'letter body erased by underline scrubber'
    assert int((scrubbed_u[38:43, 100:230] < 128).sum()) == 0, 'melisma extender underline survived scrubbing'

    # 5. Cross-system `lead_join` (`-ـمَوْتِ` at start of System 2 after `بِالـ-` at end of System 1)
    sys2_raw = ocr._syllables([('-', 20.0, 30.0, 92.0), ('مَوْتِ', 42.0, 96.0, 84.0), ('آمِين', 140.0, 200.0, 88.0)], known=None, high=36.0)
    assert len(sys2_raw) == 2 and sys2_raw[0].get('lead_join') is True and not sys2_raw[0]['join'], sys2_raw
    st_sys = [
        {'rows': [100.0 + k * 20.0 for k in range(5)], 'x0': 100.0, 'x1': 500.0, 'number': 0, 'system': 0},
        {'rows': [360.0 + k * 20.0 for k in range(5)], 'x0': 100.0, 'x1': 500.0, 'number': 0, 'system': 1},
    ]
    n_s1 = {'staff': 0, 'voice': 1, 'onset': Fraction(0), 'length': Fraction(1), 'step': 'G', 'alter': 0,
            'octave': 4, 'midi': 67, 'x': 200.0, 'x0': 190.0, 'x1': 210.0}
    n_s2_a = {'staff': 1, 'voice': 1, 'onset': Fraction(0), 'length': Fraction(1), 'step': 'A', 'alter': 0,
              'octave': 4, 'midi': 69, 'x': 180.0, 'x0': 170.0, 'x1': 190.0}
    n_s2_b = {'staff': 1, 'voice': 1, 'onset': Fraction(1), 'length': Fraction(1), 'step': 'G', 'alter': 0,
              'octave': 4, 'midi': 67, 'x': 320.0, 'x0': 310.0, 'x1': 330.0}
    bands_cs = [
        {'top': 215.0, 'bottom': 242.0, 'x0': 160.0, 'x1': 260.0},
        {'top': 475.0, 'bottom': 502.0, 'x0': 140.0, 'x1': 360.0},
    ]
    res_cs = {
        'layers': {'staves': st_sys, 'words': bands_cs, 'space': 20.0},
        'notes': [n_s1, n_s2_a, n_s2_b],
        'part_notes': [n_s1, n_s2_a, n_s2_b],
    }
    syls_cs = [
        {'band': (0, 0), 'text': 'بِال', 'x0': 182.0, 'x1': 220.0, 'join': True, 'sure': 86.0},
        {'band': (0, 1), 'text': 'مَوْتِ', 'x0': 165.0, 'x1': 205.0, 'join': False, 'lead_join': True, 'sure': 85.0},
        {'band': (0, 1), 'text': 'آمِين', 'x0': 300.0, 'x1': 345.0, 'join': False, 'sure': 90.0},
    ]
    lyrics.set_under(res_cs, syls_cs, page=0)
    assert n_s1.get('lyrics') == [(1, 'بِال', 'begin')], n_s1.get('lyrics')
    assert n_s2_a.get('lyrics') == [(1, 'مَوْتِ', 'end')], n_s2_a.get('lyrics')
    assert n_s2_b.get('lyrics') == [(1, 'آمِين', 'single')], n_s2_b.get('lyrics')

    # 6. Live 300-DPI E2E OCR tests for tatweel-split vocalized Arabic & degraded Byzantine multilingual scans
    cand_tess_dirs = [
        d for d in (
            os.environ.get('SCOREREADER_OCR_SECOND', ''),
            os.environ.get('TESSDATA_PREFIX', ''),
            str(ROOT / 'out' / 'tools' / 'tessdata'),
            '/home/sweet_cicero/Projects/ScoreReader/out/tools/tessdata',
        )
        if d and os.path.isdir(d)
    ]
    tess_dir = next(
        (d for d in cand_tess_dirs if {'grc', 'ara'}.issubset(scripts.installed_tesseract_langs('tesseract', d))),
        None,
    )
    has_sys_ga = {'grc', 'ara'}.issubset(scripts.installed_tesseract_langs())
    noto_serif = Path('/usr/share/fonts/noto/NotoSerif-Regular.ttf')
    noto_ara = Path('/usr/share/fonts/noto/NotoNaskhArabic-Regular.ttf')
    if ocr.available() and (tess_dir or has_sys_ga) and noto_serif.is_file() and noto_ara.is_file():
        f_lat = ImageFont.truetype(str(noto_serif), 30)
        f_drop = ImageFont.truetype(str(noto_serif), 145)
        f_ara = ImageFont.truetype(str(noto_ara), 36)

        prev_sec_env = os.environ.get('SCOREREADER_OCR_SECOND')
        try:
            with tempfile.TemporaryDirectory() as td_tat:
                t_root = Path(td_tat)
                sec_args = [] if has_sys_ga else (['--second', tess_dir] if tess_dir else [])
                if has_sys_ga:
                    os.environ.pop('SCOREREADER_OCR_SECOND', None)
                elif tess_dir:
                    os.environ['SCOREREADER_OCR_SECOND'] = tess_dir

                # 6a. Degraded tatweel-split vocalized Arabic Western score ('الـ - ـمَـ - ـسِيحُ قَامَ بَيْـ - ـنِ')
                W, H = 1540, 440
                tat_im = np.full((H, W), 255, dtype=np.uint8)
                sp_px, y_st, xl, xr = 20, 115, 110, 1430
                for k_l in range(5):
                    cv2.line(tat_im, (xl, y_st + k_l * sp_px), (xr, y_st + k_l * sp_px), 0, 2)
                for bx in (xl, (xl + xr) // 2, xr):
                    cv2.line(tat_im, (bx, y_st), (bx, y_st + 4 * sp_px), 0, 3)
                cv2.circle(tat_im, (xl + 30, y_st + 3 * sp_px), 13, 0, 3)
                cv2.line(tat_im, (xl + 36, y_st - 15), (xl + 32, y_st + 4 * sp_px + 16), 0, 3)
                nxs = [255 + i_n * 200 for i_n in range(6)]
                nys = [y_st + 60, y_st + 50, y_st + 40, y_st + 50, y_st + 60, y_st + 70]
                for nx, ny in zip(nxs, nys):
                    cv2.ellipse(tat_im, (nx, ny), (12, 9), -20, 0, 360, 0, -1)
                    cv2.line(tat_im, (nx + 11, ny), (nx + 11, ny - 64), 0, 3)
                pil_t = Image.fromarray(tat_im)
                dr_t = ImageDraw.Draw(pil_t)
                vy = y_st + 4 * sp_px + 70
                tat_syls = ['الـ-', 'ـمَـ-', 'ـسِيحُ', 'قَامَ', 'بَيْـ-', 'ـنِ']
                for i_s, syl_t in enumerate(tat_syls):
                    hyph = syl_t.endswith('-')
                    core_s = syl_t[:-1] if hyph else syl_t
                    dr_t.text((nxs[i_s], vy), core_s, font=f_ara, fill=0, anchor='ms')
                    if hyph and i_s + 1 < len(nxs):
                        dr_t.text(((nxs[i_s] + nxs[i_s + 1]) // 2, vy), '-', font=f_lat, fill=0, anchor='ms')
                tat_arr = np.array(pil_t)
                rng = np.random.default_rng(19)
                tat_arr = cv2.GaussianBlur(tat_arr, (3, 3), 0.65)
                tat_arr = np.clip(tat_arr.astype(np.float32) + rng.normal(0.0, 6.5, size=tat_arr.shape), 0, 255).astype(np.uint8)

                tat_png = t_root / 'ara_tatweel.png'
                cv2.imwrite(str(tat_png), tat_arr)
                tat_out = t_root / 'out_tat'
                rc_t = cli.main(['read', str(tat_png), '--out', str(tat_out), '--name', 'ara_tat',
                                 '--tesseract', '--language', 'ara', '--abc', *sec_args])
                assert rc_t == 0, f'ara_tat failed with exit {rc_t}'
                xp_t = tat_out / 'ara_tat.musicxml'
                ap_t = tat_out / 'ara_tat.abc'
                parsed_t = parse_abc(ap_t.read_text(encoding='utf-8'), strict_meter=False, strict_note_durs=True)
                parts_t, _, _ = musicxml_to_parts(xp_t, None)
                assert_roundtrip(parts_t, parsed_t, title='ara_tat')
                toks_t = [(t, s) for b in parts_t[0] for n in b['notes'] for vn, t, s in (n.get('lyrics') or ()) if vn == 1]
                assert len(toks_t) == 6, f'Expected 6 Arabic syllables, got {toks_t}'
                assert [s for _, s in toks_t] == ['begin', 'middle', 'end', 'single', 'begin', 'end'], toks_t
                rejoined_words = [
                    ocr._ara_skeleton(toks_t[0][0] + toks_t[1][0] + toks_t[2][0]),
                    ocr._ara_skeleton(toks_t[3][0]),
                    ocr._ara_skeleton(toks_t[4][0] + toks_t[5][0]),
                ]
                assert rejoined_words == ['المسيح', 'قام', 'بين'], (rejoined_words, toks_t)

                # 6b. Degraded 2-row Byzantine scan with Row-0 wide 'W' illuminated drop-cap descending into
                #     Row 0's lyric strip, tight 36px neume-to-lyric gap, and baseline melisma extender lines
                for byz_lg, row_words_in, exp_skels in (
                    ('grc', [('ἀνάπαυσον', 'Χριστέ', 'ψυχὴν', 'δούλου'), ('Μετὰ', 'τῶν', 'Ἁγίων', 'σου')],
                     ['αναπαυσον', 'χριστε', 'ψυχην', 'δουλου', 'μετα', 'των', 'αγιων', 'σου']),
                    ('ara', [('أرح', 'أيها', 'المسيح', 'نفس'), ('مع', 'القديسين', 'عبدك', 'آمين')],
                     ['ارح', 'ايها', 'المسيح', 'نفس', 'مع', 'القديسين', 'عبدك', 'امين']),
                ):
                    byz_canvas = np.full((720, 2200), 255, dtype=np.uint8)
                    row_ys = (170, 450)
                    for r_idx, ry in enumerate(row_ys):
                        x_start = 420 if r_idx == 0 else 260
                        for i_n in range(4):
                            nx0 = x_start + i_n * 360
                            cv2.rectangle(byz_canvas, (nx0, ry), (nx0 + 96, ry + 14), 0, -1)
                    pil_bz = Image.fromarray(byz_canvas)
                    dr_bz = ImageDraw.Draw(pil_bz)
                    # Wide illuminated Row-0 drop-cap 'W' extending from y=135 down into Row 0's lyric strip (y~270)
                    dr_bz.text((150, 128), 'W', font=f_drop, fill=0)
                    f_byz = f_ara if byz_lg == 'ara' else f_lat
                    for r_idx, ry in enumerate(row_ys):
                        x_start = 420 if r_idx == 0 else 260
                        ly_y = ry + 14 + 36  # 36px below neume row (< 42px old merge threshold!)
                        for i_n, wd_t in enumerate(row_words_in[r_idx]):
                            wx = x_start + 48 + i_n * 360
                            dr_bz.text((wx, ly_y + 16), wd_t, font=f_byz, fill=0, anchor='mm')
                            if i_n == 1:
                                # Melisma extender underline rule trailing from word 1
                                cv2.line(byz_canvas, (0, 0), (0, 0), 255, 1)
                    bz_arr = np.array(pil_bz)
                    for r_idx, ry in enumerate(row_ys):
                        x_start = 420 if r_idx == 0 else 260
                        ly_base = ry + 14 + 36 + 28
                        cv2.line(bz_arr, (x_start + 48 + 360 + 58, ly_base), (x_start + 48 + 360 + 210, ly_base), 0, 3)
                    rng_b = np.random.default_rng(31)
                    bz_arr = cv2.GaussianBlur(bz_arr, (3, 3), 0.7)
                    bz_arr = np.clip(bz_arr.astype(np.float32) + rng_b.normal(0.0, 7.0, size=bz_arr.shape), 0, 255).astype(np.uint8)

                    seg_bz = byz_scan.segment_byzantine_image(bz_arr, deskew=False)
                    assert len(seg_bz['rows']) == 2 and all('lyr_y0' in rw for rw in seg_bz['rows']), (
                        f"Degraded Byzantine {byz_lg} swallowed lyric row: {[(r['y0'], r['y1'], r.get('lyr_y0')) for r in seg_bz['rows']]}"
                    )
                    _, bz_words = byz_scan._ocr_header_and_lyrics(
                        seg_bz['clean'], seg_bz['rows'], seg_bz['scale'], use_tesseract=True, language_spec=byz_lg,
                    )
                    lkey_bz = 'ara' if byz_lg == 'ara' else 'grc'
                    got_skels = [ocr._non_eng_skeleton(w['text'], lkey_bz) for w in bz_words]
                    assert got_skels == exp_skels, f'Degraded Byzantine {byz_lg} mismatch: got={got_skels}, raw={bz_words}'
        finally:
            if prev_sec_env is None:
                os.environ.pop('SCOREREADER_OCR_SECOND', None)
            else:
                os.environ['SCOREREADER_OCR_SECOND'] = prev_sec_env


def test_byzantine_viterbi_deskew_mode_and_weights() -> None:
    """Item 2 regression tests: bias-free row-wise calligraphic _deskew_byz, lyric-less upper mode-header y_top guard,
    kerning/branch/accidental _parse_scan_mode_text, page-wide bidirectional _viterbi_decode_page (backward start_dia
    inference, n>50 long-phrase step repair, octave-gamut guard, stanza-opening reset martyria, wide false-martyria
    rejection), and fp16 allow_pickle=False byznet.npz offline contract."""
    from scorereader import byz_scan

    # 1. Offline fp16 byznet.npz contract
    assert byz_scan.DEFAULT_WEIGHTS.is_file(), f'Missing {byz_scan.DEFAULT_WEIGHTS}'
    size_kb = byz_scan.DEFAULT_WEIGHTS.stat().st_size / 1024.0
    assert size_kb <= 2560.0, f'byznet.npz exceeds 2.5 MB budget: {size_kb:.1f} KB'
    raw_npz = np.load(str(byz_scan.DEFAULT_WEIGHTS), allow_pickle=False)
    for k in raw_npz.files:
        arr = raw_npz[k]
        assert arr.dtype == np.float16 and np.isfinite(arr).all(), f'Invalid fp16 weight {k}'
    assert (7,) in byz_scan.STEP_TO_ID and (-3, 1) in byz_scan.STEP_TO_ID and len(byz_scan.STEP_CLASSES) == 26

    # 2. _deskew_byz zero-bias on calligraphic slanted strokes (0.00 deg stays level; +1.45 deg straightens)
    clean_pg = np.full((920, 2100), 255, dtype=np.uint8)
    for ry in (220, 470, 720):
        for i in range(10):
            x0 = 180 + i * 170
            cv2.line(clean_pg, (x0, ry + 5), (x0 + 58, ry - 4), 0, 7)
            cv2.rectangle(clean_pg, (x0 + 12, ry + 56), (x0 + 36, ry + 78), 0, -1)
    d_clean = byz_scan._deskew_byz(clean_pg)
    yl_0 = np.where(d_clean[185:255, 175:280] < 128)[0]
    yr_0 = np.where(d_clean[185:255, 1680:1820] < 128)[0]
    assert abs(float(yl_0.mean()) - float(yr_0.mean())) < 2.0, f'0-deg calligraphic row tilted: {yl_0.mean()} vs {yr_0.mean()}'

    rot_m = cv2.getRotationMatrix2D((1050.0, 460.0), 1.45, 1.0)
    tilted_pg = cv2.warpAffine(clean_pg, rot_m, (2100, 920), flags=cv2.INTER_LINEAR, borderValue=255)
    d_tilt = byz_scan._deskew_byz(tilted_pg)
    seg_tilt = byz_scan.segment_byzantine_image(d_tilt, deskew=False)
    assert len(seg_tilt['rows']) == 3, f'Expected 3 straightened rows, got {len(seg_tilt["rows"])}'
    row0_cols = seg_tilt['rows'][0]['cols']
    assert len(row0_cols) >= 9, f'Right-margin neumes clipped after deskew: {row0_cols}'

    # 3. Lyric-less centered mode-signature strip above Row 0 must NOT slice Row 0 via a phantom +65px lyric band
    hdr_pg = clean_pg.copy()
    cv2.line(hdr_pg, (920, 140), (980, 140), 0, 7)
    cv2.line(hdr_pg, (1020, 140), (1085, 140), 0, 7)
    seg_hdr = byz_scan.segment_byzantine_image(hdr_pg, deskew=False)
    mel_row0 = [r for r in seg_hdr['rows'] if abs(r['yc'] - 220.0) < 25.0]
    assert mel_row0 and mel_row0[0]['y_top'] <= 185, f'Row 0 y_top clipped by upper header: {mel_row0}'

    # 4. _parse_scan_mode_text modal branches, spaced kerning, fake-bold 4x text, accidentals & copyright immunity
    assert byz_scan._parse_scan_mode_text('Mode 4 P lagal ( Triphonos ) Ga = F#') == (31, 'diatonic_ni', 'Plagal 4', True)
    assert byz_scan._parse_scan_mode_text('Plagal of the First Tone Pentaphonos Ke = A') == (33, 'diatonic_ni', 'Plagal 1', True)
    assert byz_scan._parse_scan_mode_text('F o u r t h  M o d e  Legetos') == (30, 'diatonic_ni', 'Tone 4', True)
    assert byz_scan._parse_scan_mode_text('PPPPllllaaaaggggaaaallll  IIIIIIII  from  Pa') == (29, 'hard_chromatic_pa', 'Plagal 2', True)
    assert byz_scan._parse_scan_mode_text('Grave Mode Zo = Bb') == (27, 'diatonic_ga', 'Grave (Tone 7)', True)
    assert byz_scan._parse_scan_mode_text('Mode II Thi = G Copyright 2024') == (32, 'soft_chromatic', 'Tone 2', True)

    # 5. Page-wide bidirectional _viterbi_decode_page:
    #    - Backward opening start_dia inference (Plagal 4 unprinted Triphonos Ga=31)
    #    - Wide false-martyria rejection (col_w_px=105 > 86*u_row)
    #    - Stanza-opening reset martyria across large dy gap preserving preceding phrase cadence
    #    - Long-phrase (n=57 > 50) step uncertainty repair + (+7,) octave-gamut guard
    n_cls = len(byz_scan.STEP_CLASSES)
    n_cols = 64
    sp = np.full((n_cols, n_cls), 1e-5, dtype=np.float32)
    mp_arr = np.full((n_cols, 8), 1e-5, dtype=np.float32)
    mp_arr[:, 0] = 0.99
    meta: list[tuple[int, int, int]] = []
    fake_rows = [
        {'yc': 200.0, 'neume_scale': 1.0},
        {'yc': 550.0, 'neume_scale': 1.0},  # dy=350 >= 1.55*200 stanza gap
        {'yc': 750.0, 'neume_scale': 1.0},
        {'yc': 950.0, 'neume_scale': 1.0},
    ]

    # Cols 0..2: notes (+1, -1, 0 -> net 0)
    for ci, st in enumerate(((1,), (-1,), (0,))):
        sp[ci, byz_scan.STEP_TO_ID[st]] = 0.96
        meta.append((0, 100 + ci * 80, 155 + ci * 80))
    # Col 3: wide header/neume ligature (w=105px > 86px) falsely scored as martyria M:Ni (0.72) vs (0,) ison (0.25)
    sp[3, byz_scan.STEP_TO_ID['martyria']] = 0.72
    sp[3, byz_scan.STEP_TO_ID[(0,)]] = 0.25
    mp_arr[3, :] = 1e-5
    mp_arr[3, 0 + 1] = 0.85
    meta.append((0, 350, 455))
    # Col 4: genuine cadential martyria M:Ga (pc=3 -> 31, w=44px)
    sp[4, byz_scan.STEP_TO_ID['martyria']] = 0.93
    mp_arr[4, :] = 1e-5
    mp_arr[4, 3 + 1] = 0.95
    meta.append((0, 480, 524))
    # Col 5: stanza-opening reset martyria M:Ke (pc=5 -> 33) on Row 1 after stanza gap (yc=550, dy=350 >= 1.55*200)
    sp[5, byz_scan.STEP_TO_ID['martyria']] = 0.94
    mp_arr[5, :] = 1e-5
    mp_arr[5, 5 + 1] = 0.96
    meta.append((1, 100, 144))
    # Cols 6..62 (57 notes > 50): all (0,) except Col 12 has (+7,) (0.53) vs (0,) (0.43) octave-gamut trap,
    # and Col 35 has (+1,) (0.51) vs (0,) (0.44) 1-step uncertainty; Col 63 = cadential M:Ke (pc=5 -> 33).
    for ci in range(6, 63):
        if ci == 12:
            sp[ci, byz_scan.STEP_TO_ID[(7,)]] = 0.53
            sp[ci, byz_scan.STEP_TO_ID[(0,)]] = 0.43
        elif ci == 35:
            sp[ci, byz_scan.STEP_TO_ID[(1,)]] = 0.51
            sp[ci, byz_scan.STEP_TO_ID[(0,)]] = 0.44
        else:
            sp[ci, byz_scan.STEP_TO_ID[(0,)]] = 0.97
        r_idx = 1 + (ci - 6) // 25
        meta.append((r_idx, 160 + ((ci - 6) % 25) * 65, 210 + ((ci - 6) % 25) * 65))
    sp[63, byz_scan.STEP_TO_ID['martyria']] = 0.95
    mp_arr[63, :] = 1e-5
    mp_arr[63, 5 + 1] = 0.96
    meta.append((3, 950, 994))

    init_d, sids, resets = byz_scan._viterbi_decode_page(
        sp, mp_arr, meta, fake_rows,
        init_dia=28, t_dia=28, mode_label='Plagal 4',
        explicit_hdr_base=False, locked_from_prev=False, cadence_dy=200.0,
    )
    assert init_d == 31, f'Expected Triphonos start_dia=31 (Ga), got {init_d}'
    assert sids[3] == byz_scan.STEP_TO_ID[(0,)], f'Wide false martyria was not rejected: {sids[3]}'
    assert sids[4] == byz_scan.STEP_TO_ID['martyria'] and 4 not in resets
    assert resets.get(5) == ('stanza', 33), f'Stanza-opening M:Ke reset did not anchor at 33: {resets}'
    assert sids[12] == byz_scan.STEP_TO_ID[(0,)], f'Octave-gamut (+7,) trap not prevented: {sids[12]}'
    assert sids[35] == byz_scan.STEP_TO_ID[(0,)] and 63 not in resets, f'Long-phrase Viterbi repair failed: {sids[35]} / {resets}'


def test_item3a_thick_rests_and_handwritten_near_exact_omr() -> None:
    """Item 3A regression tests for heavy-photocopy rests and handwritten near-exact OMR refinements:
    - Barline-straddling mid-staff meter change bar assignment (`_meter_change_bar` & `solve_system_durations`)
    - Dotted whole-rest duration preservation (`_rest_length` keeps `Fraction(6)` in `6/4`)
    - Short-note eighth-pair beam fragment rejection in `_between_stems` without rejecting quarter neighbors
    - `voice_rests` companion full-bar whole-rest assignment when `built` already holds an inline rest
    - Outer ledger-wing sitting half-rest recovery (`3.4 < |middle| <= 3.88`) and bottom-line slur-belly rejection
    """
    from scorereader import grammar, reader, rests

    sp = 20.0
    # 1. Barline-straddling mid-staff meter change maps to the governed post-barline measure
    assert reader._meter_change_bar(396.0, [200.0, 400.0, 620.0], [140.0, 260.0, 330.0, 450.0], sp) == 2
    # If a note still sits between cx and next_bx, keep the pre-barline measure index
    assert reader._meter_change_bar(290.0, [200.0, 400.0, 620.0], [140.0, 260.0, 340.0, 450.0], sp) == 1

    plans_mc = {
        0: [
            [[{'x': 140.0, 'voice': 1, 'length': Fraction(2), 'place': 0, 'head': {'hollow': True, 'stems': [{'direction': 'up', 'x': 150}]}}],
             [{'x': 240.0, 'voice': 1, 'length': Fraction(2), 'place': 0, 'head': {'hollow': True, 'stems': [{'direction': 'up', 'x': 250}]}}]],
            [[{'x': 350.0, 'voice': 1, 'length': Fraction(2), 'place': 0, 'head': {'hollow': True, 'stems': [{'direction': 'up', 'x': 360}]}}],
             [{'x': 430.0, 'voice': 1, 'length': Fraction(1), 'place': 0, 'head': {'hollow': False, 'stems': [{'direction': 'up', 'x': 440}]}}]],
        ],
    }
    grammar.solve_system_durations(
        plans_mc, {0: [300.0, 500.0]}, sp, meter=(4, 4, None),
        meter_changes={0: [(292.0, (3, 4, None))]}, is_first_system=False,
    )
    assert [ev['length'] for col in plans_mc[0][0] for ev in col] == [Fraction(2), Fraction(2)]
    assert [ev['length'] for col in plans_mc[0][1] for ev in col] == [Fraction(2), Fraction(1)]

    # 2. Dotted hanging block rest preserves Fraction(6) even when notes exist in a 6/4 bar
    dotted_whole = {'kind': 'block', 'hangs': True, 'sits': False, 'dot': True, 'length': Fraction(6)}
    assert reader._rest_length(dotted_whole, empty_bar=False, bar_beats=Fraction(6)) == Fraction(6)
    undotted_whole = {'kind': 'block', 'hangs': True, 'sits': False, 'dot': False, 'length': Fraction(4)}
    assert reader._rest_length(undotted_whole, empty_bar=False, bar_beats=Fraction(6)) == Fraction(4)
    assert reader._rest_length(undotted_whole, empty_bar=True, bar_beats=Fraction(6)) == Fraction(6)

    # 3. _between_stems rejects narrow beam fragments between short eighth notes but keeps blocks near quarters
    frag_blk = {'x': 200.0, 'x0': 190.0, 'x1': 210.0, 'top': 154.0, 'bottom': 162.0, 'middle': 0.1, 'kind': 'block'}
    eighth_pair = [
        {'x': 165.0, 'length': Fraction(1, 2), 'head': {'cx': 165.0, 'cy': 135.0, 'stems': [{'direction': 'down', 'x': 157.0, 'end': 155.0}]}},
        {'x': 235.0, 'length': Fraction(1, 2), 'head': {'cx': 235.0, 'cy': 135.0, 'stems': [{'direction': 'down', 'x': 227.0, 'end': 155.0}]}},
    ]
    quarter_pair = [dict(n, length=Fraction(1)) for n in eighth_pair]
    assert reader._between_stems(frag_blk, eighth_pair, sp) is True
    assert reader._between_stems(frag_blk, quarter_pair, sp) is False

    # 4. voice_rests handles alone bars containing an inline rest + singing note without KeyError('place')
    st_vr = {'rows': [120.0 + k * sp for k in range(5)], 'space': sp, 'x0': 80.0, 'x1': 700.0}
    built_vr = [[
        {'rest': True, 'voice': 1, 'onset': Fraction(0), 'length': Fraction(2), 'x': 160.0},
        {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'x': 310.0, 'place': 2.0,
         'head': {'cx': 310.0, 'cy': 140.0, 'stems': [{'direction': 'up', 'x': 318.0, 'end': 95.0}]}},
    ]]
    plan_vr = [[[built_vr[0][0]], [built_vr[0][1]]]]
    whole_blk = {'kind': 'block', 'x': 310.0, 'x0': 298.0, 'x1': 322.0, 'top': 180.0, 'bottom': 190.0,
                 'hangs': True, 'sits': False, 'middle': 1.25, 'length': Fraction(4)}
    vr_out = reader.voice_rests(st_vr, built_vr, plan_vr, [520.0], [whole_blk], sp, means={1: 2.0, 2: -2.0})
    assert vr_out.get(0) == [{'voice': 2, 'onset': Fraction(0), 'length': Fraction(4)}], f'Unexpected voice_rests: {vr_out}'

    # 5. block_rests accepts outer ledger-wing sitting half rests (|middle| ~ 3.6) and rejects bottom-line slur bellies
    ink_b = np.zeros((300, 520), dtype=np.uint8)
    free_b = np.zeros((300, 520), dtype=np.uint8)
    st_blk = {'rows': [120.0 + k * sp for k in range(5)], 'space': sp, 'thick': 2.0, 'x0': 60.0, 'x1': 500.0, 'system': 0}
    for r_y in st_blk['rows']:
        ry = int(round(r_y))
        ink_b[ry - 1:ry + 1, 60:500] = 255
    # Outer ledger-wing half rest above staff: core x=[210,234], y=[83,93] (at=88 -> middle=-3.6), bottom wings x=[202,242], y=[91,93]
    ink_b[83:93, 210:234] = 255
    ink_b[91:93, 202:242] = 255
    free_b[83:93, 210:234] = 255
    free_b[91:93, 202:242] = 255
    # Bottom-line hanging slur-belly box: x=[350,374], y=[200,211] (at=205.5 -> middle=2.275 in [1.90, 2.50])
    ink_b[200:211, 350:374] = 255
    free_b[200:211, 350:374] = 255
    lay_blk = {'space': sp, 'ink': ink_b, 'free': free_b, 'bare': free_b, 'grey': 255 - ink_b, 'staves': [st_blk], 'words': []}
    measured = rests.block_rests(lay_blk, [90.0], measure=True)
    ledg_hits = [b for b in measured if abs(b['x'] - 222.0) <= 5.0]
    slur_hits = [b for b in measured if abs(b['x'] - 362.0) <= 5.0]
    assert len(ledg_hits) == 1 and ledg_hits[0]['rest'] is True and ledg_hits[0]['sits'] is True and ledg_hits[0]['length'] == Fraction(2), ledg_hits
    assert all(not b['rest'] for b in slur_hits), f'Bottom-line slur belly wrongly accepted: {slur_hits}'


def _review_payload(html_text: str) -> tuple[dict, list, dict]:
    """The data, page pictures and download files embedded in a <name>.review.html."""
    import json
    import re
    m_data = re.search(r'window\.REVIEW_DATA = (.*?);\n</script>', html_text, flags=re.S)
    m_imgs = re.search(r'window\.REVIEW_PAGES = (.*?);\nwindow\.REVIEW_FILES = (.*?);\n</script>', html_text, flags=re.S)
    assert m_data and m_imgs, 'review page lacks its embedded data'
    return json.loads(m_data.group(1)), json.loads(m_imgs.group(1)), json.loads(m_imgs.group(2))


def _assert_offline_review(path: Path) -> tuple[dict, list, dict]:
    """A review page is one self-contained offline file: no URL of any kind, valid JS in every <script>, valid
    embedded JSON and PNG pictures."""
    import base64
    import re
    import shutil
    import subprocess
    import tempfile
    text = path.read_text(encoding='utf-8')
    assert text.startswith('<!doctype html>'), f'{path.name}: not an HTML page'
    for banned in ('http:', 'https:', '//', '<link', ' src=', 'url(', '@import'):
        assert banned not in text, f'{path.name}: holds {banned!r} (the page must not reach the network)'
    data, imgs, files = _review_payload(text)
    assert len(imgs) == len(data['pages'])
    for page, img in zip(data['pages'], imgs):
        if img is None:
            continue
        raw = base64.urlsafe_b64decode(img + '=' * (-len(img) % 4))
        assert raw[:8] == b'\x89PNG\r\n\x1a\n', f'{path.name}: embedded page picture is not a PNG'
        w, h = int.from_bytes(raw[16:20], 'big'), int.from_bytes(raw[20:24], 'big')
        assert (w, h) == (page['w'], page['h']), f'{path.name}: picture {w}x{h} != overlay {page["w"]}x{page["h"]}'
        for note in page['notes']:
            assert -page['r'] <= note['x'] <= w + page['r'] and -page['r'] <= note['y'] <= h + page['r'], \
                f'{path.name}: note outside its page picture: {note}'
    if files.get('musicxml'):
        xml = base64.urlsafe_b64decode(files['musicxml'] + '=' * (-len(files['musicxml']) % 4)).decode('utf-8')
        assert '<score-partwise' in xml
    bars = data['bars']
    assert all(bars[i]['t'] < bars[i + 1]['t'] for i in range(len(bars) - 1)), 'bar start times must increase'
    for track in data['tracks']:
        assert track['label'] and all(len(ev) == 3 and ev[1] > 0 for ev in track['events'])
    for flag in data['flags']:
        assert flag['sev'] in ('warn', 'info') and flag['kind'] in ('measure', 'note', 'lyric') and flag['title']
        assert 0 <= flag['bar'] < len(bars)
    if shutil.which('node'):
        blocks = re.findall(r'<script[^>]*>(.*?)</script>', text, flags=re.S)
        assert len(blocks) == 3
        with tempfile.TemporaryDirectory() as td:
            for idx, block in enumerate(blocks):
                js = Path(td) / f'b{idx}.js'
                js.write_text(block, encoding='utf-8')
                proc = subprocess.run(['node', '--check', str(js)], capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f'{path.name}: script {idx} has a syntax error:\n{proc.stderr}'
    return data, imgs, files


def test_item4_offline_review_report() -> None:
    """Item 4: the --review proofreading page (scorereader.review): beat-count flags that allow a pickup and its
    final bar, tie merging in the player, low-confidence note/syllable callouts placed on the page, a self-contained
    offline page (no URL, valid JS/JSON/PNG), and `read`/`hymn` --review with zero drift in the other outputs, on a
    scan, a two-page hymn with --split-voices --abc, a vector PDF and a Byzantine PDF."""
    import json
    import shutil
    import tempfile
    from fractions import Fraction as F
    from scorereader import cli, review
    from bench.drawn_check import draw as draw_check

    def nt(onset, length, midi=67, voice=1, **kw) -> dict:
        step = {60: 'C', 62: 'D', 64: 'E', 65: 'F', 67: 'G', 69: 'A', 71: 'B', 72: 'C'}.get(midi, 'G')
        return dict({'onset': F(onset), 'length': F(length), 'voice': voice, 'midi': midi, 'step': step, 'alter': 0,
                     'octave': midi // 12 - 1}, **kw)

    # 1. Beat counts in 4/4: a pickup (bar 1) and the final bar that completes it are fine; a short and an overfull
    #    bar are flagged, in the voice that is wrong.
    soprano = [
        {'notes': [nt(0, 1, lyric='O', lyrics=[(1, 'O', 'single')])], 'clef': 'G', 'key': 0, 'time': (4, 4, None)},
        {'notes': [nt(0, 2, 69, lyric='come', lyrics=[(1, 'come', 'single')]), nt(2, 2, 71, lyric='all', lyrics=[(1, 'all', 'single')])], 'clef': 'G', 'key': 0},
        {'notes': [nt(0, 1, 72, lyric='ye', lyrics=[(1, 'ye', 'single')]), nt(1, 2, 71, lyric='faith', lyrics=[(1, 'faith', 'begin')])], 'clef': 'G', 'key': 0},   # short: 3 beats
        {'notes': [nt(0, 3, 69, lyric='ful', lyrics=[(1, 'ful', 'end')]), nt(3, 2, 67, tie_start=True, lyric='joy', lyrics=[(1, 'joy', 'single')])], 'clef': 'G', 'key': 0},   # overfull: 5
        {'notes': [nt(0, 1, 67, tie_stop=True), nt(1, 2, 65, lyric='ful', lyrics=[(1, 'ful', 'single')]), nt(3, 1, 64, lyric='and', lyrics=[(1, 'and', 'single')])], 'clef': 'G', 'key': 0},
        {'notes': [nt(0, 3, 60, lyric='tri', lyrics=[(1, 'tri', 'single')])], 'clef': 'G', 'key': 0},   # completes the pickup
    ]
    bass = [
        {'notes': [nt(0, 1, 48)], 'clef': 'F', 'key': 0, 'time': (4, 4, None)},
        {'notes': [nt(0, 4, 53)], 'clef': 'F', 'key': 0},
        {'notes': [nt(0, 4, 55)], 'clef': 'F', 'key': 0},
        {'notes': [nt(0, 4, 53)], 'clef': 'F', 'key': 0},
        {'notes': [nt(0, 4, 48)], 'clef': 'F', 'key': 0},
        {'notes': [nt(0, 3, 48)], 'clef': 'F', 'key': 0},
    ]
    parts = [soprano, bass]
    bars = review.timeline(parts)
    assert [b['t'] for b in bars] == [0, 1, 5, 9, 14, 18], [b['t'] for b in bars]
    found = review.measure_flags(parts, bars)
    assert [(f['bar'], f['part'], f['got'], f['want']) for f in found] == [(2, 0, F(3), F(4)), (3, 0, F(5), F(4))], found
    assert review.measure_flags(parts, bars, byzantine=True) == [], 'chant has no beat-count flags'
    tracks = review.build_tracks(parts, {}, bars)
    assert [t['label'] for t in tracks] == ['Staff 1', 'Staff 2']
    tied = [ev for ev in tracks[0]['events'] if ev[2] == 67 and ev[0] == 12.0]
    assert tied == [[12.0, 3.0, 67]], f'the tie over bar 4-5 must be one sound: {tracks[0]["events"]}'
    assert review.track_labels([[{'notes': [nt(0, 1, 72, 1), nt(0, 1, 64, 2)], 'clef': 'G'}],
                                [{'notes': [nt(0, 1, 55, 1), nt(0, 1, 48, 2)], 'clef': 'F'}]], {}) == [
        (0, 1, 'Soprano'), (0, 2, 'Alto'), (1, 1, 'Tenor'), (1, 2, 'Bass')]

    # 2. A scanned page: callouts land on the page picture, on the right bar, note and syllable.
    space = 20.0
    staves = [{'rows': [100.0 + k * space for k in range(5)], 'x0': 40.0, 'x1': 1560.0, 'space': space, 'system': 0},
              {'rows': [300.0 + k * space for k in range(5)], 'x0': 40.0, 'x1': 1560.0, 'space': space, 'system': 0}]
    page_notes, part_notes = [], []
    for staff_no, part in enumerate(parts):
        for bar_no, bar in enumerate(part):
            for note in bar['notes']:
                x = 80.0 + 250.0 * bar_no + 50.0 * float(note['onset'])
                conf = 0.31 if (staff_no == 1 and bar_no == 4) else 0.99
                page_notes.append(dict(note, staff=staff_no, bar=bar_no, x=x, place=0, confidence=conf,
                                       mark={'y': staves[staff_no]['rows'][2], 'sign': None, 'dot': False}))
                part_notes.append(note)
    result = {'parts': parts, 'names': {}, 'notes': page_notes, 'part_notes': part_notes,
              'layers': {'staves': staves, 'space': space, 'words': [{'top': 200, 'bottom': 230, 'x0': 60, 'x1': 1500}]},
              'bars': {0: [60.0 + 250.0 * k for k in range(7)], 1: [60.0 + 250.0 * k for k in range(7)]}}
    sx_ye = 80.0 + 250.0 * 2
    syllables = [{'text': 'ye', 'x0': sx_ye - 10, 'x1': sx_ye + 12, 'band': (0, 0), 'sure': 38.0, 'join': False},
                 {'text': 'come', 'x0': 320, 'x1': 380, 'band': (0, 0), 'sure': 96.0, 'join': False}]
    ok, png_buf = cv2.imencode('.png', np.full((480, 1600), 255, np.uint8))
    assert ok
    page = {'result': result, 'kind': 'scan', 'png': bytes(png_buf), 'label': 'Page 1', 'syllables': syllables}
    rep = review.build_report([page], parts, {}, title='Adeste')
    by_kind = {}
    for flag in rep['flags']:
        by_kind.setdefault(flag['kind'], []).append(flag)
    assert [f['bar'] for f in by_kind['measure']] == [2, 3], by_kind.get('measure')
    assert all(f['sev'] == 'warn' and f['page'] == 0 and f['box'] for f in by_kind['measure'])
    box2 = by_kind['measure'][0]['box']
    assert box2[0] <= 80 + 500 <= box2[2] and box2[0] >= 300 and box2[2] <= 820, f'bar 3 box off its bar lines: {box2}'
    unsure = [f for f in by_kind['note'] if 'Uncertain' in f['title']]
    assert len(unsure) == 1 and unsure[0]['bar'] == 4 and unsure[0]['sev'] == 'warn' and unsure[0]['box'], unsure
    assert '31%' in unsure[0]['detail']
    lyric = [f for f in by_kind['lyric'] if 'ye' in f['title']]
    assert len(lyric) == 1 and lyric[0]['sev'] == 'warn' and lyric[0]['bar'] == 2 and lyric[0]['box'][1] == 196, lyric
    assert not any('come' in f['title'] for f in by_kind['lyric']), 'a sure syllable is not flagged'
    assert rep['summary']['measures'] == 6 and rep['summary']['notes'] == 17 and rep['summary']['flagged'] == len(rep['flags'])
    assert rep['summary']['high'] == round(100.0 * 16 / 17, 1)
    assert rep['pages'][0]['w'] == 1600 and len(rep['pages'][0]['notes']) == 17 and rep['pages'][0]['boxes']
    assert [v['n'] for v in rep['lyrics']] == [1] and rep['lyrics'][0]['lines'][0]['tok'][0][1] == 'O'
    assert all(not np.isnan(f['t']) for f in rep['flags'])
    for key in ('musicxml', 'abc'):
        assert key not in rep
    assert result['notes'][0].get('lyric') == 'O' and 'review' not in result, 'the report must not change the result'

    env_keys = dict(os.environ)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        html_path = review.write_review(tmp_dir, 'adeste', [page], parts, {}, title='Adeste / O Come',
                                        musicxml_text=musicxml(parts, 'Adeste', {}))
        data, _, files = _assert_offline_review(html_path)
        assert files['abc'], 'an ABC download is made even without --abc'
        assert [f['bar'] for f in data['flags'] if f['kind'] == 'measure'] == [2, 3]

        # 3. `read --review` on a scan: the other outputs are byte-identical to a run without --review.
        png_path = tmp_dir / 'drawn.png'
        cv2.imwrite(str(png_path), draw_check(space=20))
        for flag_set, sub in (([], 'plain'), (['--review'], 'review')):
            assert cli.main(['read', str(png_path), '--out', str(tmp_dir / sub), '--abc', *flag_set]) == 0
        for suffix in ('.musicxml', '.abc', '.notes.json', '.layout.json'):
            assert (tmp_dir / 'plain' / f'drawn{suffix}').read_bytes() == (tmp_dir / 'review' / f'drawn{suffix}').read_bytes(), \
                f'--review changed drawn{suffix}'
        assert not (tmp_dir / 'plain' / 'drawn.review.html').exists()
        data, imgs, files = _assert_offline_review(tmp_dir / 'review' / 'drawn.review.html')
        clean = cv2.imread(str(tmp_dir / 'review' / 'drawn.clean.png'), cv2.IMREAD_GRAYSCALE)
        assert data['pages'][0]['kind'] == 'scan' and (data['pages'][0]['h'], data['pages'][0]['w']) == clean.shape
        assert len(data['pages'][0]['notes']) == 16 and len(data['bars']) == 3 and len(data['tracks']) == 2
        abc_b64 = files['abc']
        import base64
        assert base64.urlsafe_b64decode(abc_b64 + '=' * (-len(abc_b64) % 4)).decode('utf-8') == \
            (tmp_dir / 'review' / 'drawn.abc').read_text(encoding='utf-8')

        # 4. `hymn --split-voices --abc --review` over two pages: one report, two page pictures, the bars of both.
        png2 = tmp_dir / 'drawn2.png'
        shutil.copy(png_path, png2)
        runs = {}
        for flag_set, sub in (([], 'hplain'), (['--review'], 'hreview')):
            assert cli.main(['hymn', str(png_path), str(png2), '--out', str(tmp_dir / sub), '--name', 'Two Pages',
                             '--split-voices', '--abc', *flag_set]) == 0
            hj = json.loads((tmp_dir / sub / 'Two Pages.hymn.json').read_text(encoding='utf-8'))
            hj.pop('seconds', None)
            for pg in hj.get('pages', []):
                pg.pop('seconds', None)
            runs[sub] = hj
        assert runs['hplain'] == runs['hreview'], '--review changed the hymn summary'
        for fname in ('Two Pages.musicxml', 'Two Pages.abc', 'Two Pages-p1.musicxml', 'Two Pages-p2.notes.json'):
            assert (tmp_dir / 'hplain' / fname).read_bytes() == (tmp_dir / 'hreview' / fname).read_bytes(), \
                f'--review changed {fname}'
        data, imgs, _ = _assert_offline_review(tmp_dir / 'hreview' / 'Two Pages.review.html')
        assert len(data['pages']) == 2 and all(imgs) and len(data['bars']) == 6
        assert {b['page'] for b in data['bars']} == {0, 1}
        assert data['pages'][1]['notes'] and min(n['t'] for n in data['pages'][1]['notes']) >= data['bars'][3]['t']
        assert len(data['tracks']) >= 2

        # 5. A vector PDF (read from its drawing, with a pdftoppm picture) and a Byzantine PDF, when the corpus is here.
        corpus = [ROOT / 'out', Path('/home/sweet_cicero/Projects/ScoreReader/out')]
        vec = next((c / 'oca-music/Akathists/Sitka/Sitka-GodistheLord.pdf' for c in corpus
                    if (c / 'oca-music/Akathists/Sitka/Sitka-GodistheLord.pdf').is_file()), None)
        byz = next((c / 'antiochian-music/Theotokia-Stavrotheotokia/Theotokion-Joy_of_all_that_sorrow-D-WNBN.pdf'
                    for c in corpus if (c / 'antiochian-music/Theotokia-Stavrotheotokia/'
                                        'Theotokion-Joy_of_all_that_sorrow-D-WNBN.pdf').is_file()), None)
        if vec is not None and shutil.which('pdftoppm'):
            for flag_set, sub in (([], 'vplain'), (['--review'], 'vreview')):
                assert cli.main(['read', str(vec), '--out', str(tmp_dir / sub), '--name', 'vec', '--split-voices',
                                 '--abc', *flag_set]) == 0
            for suffix in ('.musicxml', '.abc', '.notes.json'):
                assert (tmp_dir / 'vplain' / f'vec{suffix}').read_bytes() == (tmp_dir / 'vreview' / f'vec{suffix}').read_bytes()
            data, imgs, _ = _assert_offline_review(tmp_dir / 'vreview' / 'vec.review.html')
            assert data['pages'][0]['kind'] == 'vector' and imgs[0] and len(data['pages'][0]['notes']) >= 40
            labels = [t['label'] for t in data['tracks']]
            assert [lb for lb in labels if '\u00b7' not in lb or lb.endswith('Voice 1')] and \
                {lb.split(' \u00b7 ')[0] for lb in labels} == {'Soprano', 'Alto', 'Tenor', 'Bass'}, labels
            assert data['lyrics'] and data['lyrics'][0]['lines'][0]['tok'][0][1].startswith('God')
        if byz is not None and shutil.which('pdftoppm'):
            assert cli.main(['hymn', str(byz), '--notation', 'byzantine', '--out', str(tmp_dir / 'byz'),
                             '--name', 'byz', '--review']) == 0
            data, imgs, _ = _assert_offline_review(tmp_dir / 'byz' / 'byz.review.html')
            assert data['notation'] == 'byzantine' and data['pages'][0]['kind'] == 'byzantine' and imgs[0]
            assert 'Ison' in [t['label'] for t in data['tracks']] and 'Melody' in [t['label'] for t in data['tracks']]
            assert not any(f['kind'] == 'measure' for f in data['flags']) and data['lyrics']
    for key in ('SCOREREADER_HEADNET', 'SCOREREADER_OCR_LANGUAGE'):
        if key in env_keys:
            os.environ[key] = env_keys[key]
        else:
            os.environ.pop(key, None)


def test_item5b_ocr_and_pipeline_parity_and_speed() -> None:
    """Item 5B: zero-disk PGM stdin Tesseract, SCOREREADER_THREADS=1 vs multi-threaded parity across
    ocr.read_rows (including cross-system carried hyphenation), vectorized staves/layers/words, and
    multi-page cli.read_hymn parallel preparation."""
    import shutil
    import subprocess
    import tempfile
    from bench.drawn_check import draw as draw_check
    from scorereader import cli, lyrics, ocr, scripts, staves as sr_staves

    env_saved = {k: os.environ[k] for k in ('SCOREREADER_THREADS', 'SCOREREADER_HEADNET', 'SCOREREADER_OCR_LANGUAGE')
                 if k in os.environ}
    try:
        os.environ.pop('SCOREREADER_OCR_LANGUAGE', None)
        # 1. SCOREREADER_THREADS parsing & bounds
        os.environ['SCOREREADER_THREADS'] = '1'
        assert ocr._ocr_workers() == 1 and cli._cli_workers() == 1
        os.environ['SCOREREADER_THREADS'] = '4'
        assert ocr._ocr_workers() == 4 and cli._cli_workers() == 4
        os.environ['SCOREREADER_THREADS'] = '0'
        assert ocr._ocr_workers() == 1 and cli._cli_workers() == 1
        os.environ.pop('SCOREREADER_THREADS', None)
        expected_def = min(os.cpu_count() or 4, 8)
        assert ocr._ocr_workers() == expected_def and cli._cli_workers() == expected_def

        # 2. Vectorized staves.line_y & _line_ys exact equivalence with np.interp + linear end extrapolation
        pts = [[100.0, 200.5], [350.0, 203.25], [700.0, 199.75], [1200.0, 205.0]]
        xs_test = np.array([20.0, 100.0, 175.5, 350.0, 520.0, 700.0, 999.2, 1200.0, 1450.0])
        ys_vec = sr_staves._line_ys(pts, xs_test)
        px = [p[0] for p in pts]
        py = [p[1] for p in pts]
        for x_val, y_v in zip(xs_test.tolist(), ys_vec.tolist()):
            if x_val <= px[0]:
                y_ref = py[0] + (py[1] - py[0]) * (x_val - px[0]) / (px[1] - px[0])
            elif x_val >= px[-1]:
                y_ref = py[-1] + (py[-1] - py[-2]) * (x_val - px[-1]) / (px[-1] - px[-2])
            else:
                y_ref = float(np.interp(x_val, px, py))
            y_sc = sr_staves.line_y(pts, x_val)
            assert abs(y_sc - y_ref) < 1e-11, f'line_y mismatch at {x_val}: {y_sc} vs {y_ref}'
            assert abs(y_v - y_ref) < 1e-11, f'_line_ys mismatch at {x_val}: {y_v} vs {y_ref}'

        # 3. In-memory PGM / PNG encoding & stdin vs file TSV parity
        crop_g = np.full((64, 620), 255, dtype=np.uint8)
        cv2.putText(crop_g, 'Praise the Lord, Al-le-lu-ia', (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 15, 2, cv2.LINE_AA)
        pgm_bytes = ocr._encode_tesseract_input(crop_g)
        assert pgm_bytes.startswith(b'P5\n620 64\n255\n') and len(pgm_bytes) == len(b'P5\n620 64\n255\n') + 64 * 620
        png_bytes = ocr._encode_tesseract_input(cv2.cvtColor(crop_g, cv2.COLOR_GRAY2BGR))
        assert png_bytes.startswith(b'\x89PNG\r\n\x1a\n')
        if ocr.available():
            toks_stdin = ocr._line(crop_g, '', 'stdin_test')
            assert any('praise' in t.lower() or 'lord' in t.lower() for t, _, _, _ in toks_stdin), toks_stdin
            with tempfile.TemporaryDirectory() as td:
                p_png = os.path.join(td, 'ref.png')
                cv2.imwrite(p_png, crop_g)
                done = subprocess.run(
                    [ocr.program(), p_png, '-', '--psm', '7', '-l', 'eng', '-c', 'tessedit_create_tsv=1'],
                    capture_output=True, text=True, check=False, env=dict(os.environ, OMP_THREAD_LIMIT='1'),
                )
                ref_toks = []
                for row_s in done.stdout.splitlines()[1:]:
                    cells = row_s.split('\t')
                    if len(cells) >= 12 and cells[0] == '5' and cells[11].strip():
                        tok = scripts.normalize_lyric(cells[11].strip())
                        if tok:
                            ref_toks.append((tok, int(cells[6]), int(cells[6]) + int(cells[8]), float(cells[10])))
                assert toks_stdin == ref_toks, f'stdin PGM vs file PNG mismatch: {toks_stdin} vs {ref_toks}'

        # 4. Deterministic SCOREREADER_THREADS=1 vs multi-threaded parity on multi-system ocr.read_rows with carryover
        if ocr.available():
            page_img = np.full((620, 1100), 255, dtype=np.uint8)
            st_rows = [
                [40.0 + k * 20.0 for k in range(5)],
                [320.0 + k * 20.0 for k in range(5)],
            ]
            for r5 in st_rows:
                for ry in r5:
                    cv2.line(page_img, (80, int(ry)), (1020, int(ry)), 20, 2)
            band_defs = [
                (155, 195, 'Praise the Lord, Al-le-'),
                (215, 255, 'Glo-ry to Thee, O'),
                (435, 475, 'lu-ia, A-men.'),
                (495, 535, 'God our Sav-ior.'),
            ]
            bands = []
            for top_b, bot_b, txt in band_defs:
                cv2.putText(page_img, txt, (120, bot_b - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 15, 2, cv2.LINE_AA)
                bands.append({'top': top_b, 'bottom': bot_b, 'x0': 100, 'x1': 1000})
            syn_layers = {
                'grey': page_img,
                'space': 20.0,
                'staves': [
                    {'rows': st_rows[0], 'x0': 80, 'x1': 1020, 'space': 20.0, 'system': 0, 'number': 0},
                    {'rows': st_rows[1], 'x0': 80, 'x1': 1020, 'space': 20.0, 'system': 1, 'number': 0},
                ],
                'words': bands,
            }
            lex = lyrics.default_words()
            os.environ['SCOREREADER_THREADS'] = '1'
            open_seq: dict = {}
            syls_seq = ocr.read_rows(syn_layers, 0, lex, open_seq)
            os.environ['SCOREREADER_THREADS'] = '4'
            open_par: dict = {}
            syls_par = ocr.read_rows(syn_layers, 0, lex, open_par)
            assert syls_seq and syls_par == syls_seq, f'read_rows THREADS parity failed:\nseq={syls_seq}\npar={syls_par}'
            assert open_par == open_seq, f'read_rows carried state mismatch: {open_par} vs {open_seq}'

        # 5. Deterministic read_page & multi-page cli.read_hymn parity (THREADS=1 vs THREADS=4)
        os.environ['SCOREREADER_HEADNET'] = 'off'
        syn_grey = draw_check(space=20)
        flat_g = flat_paper(syn_grey)
        sts_g = find_staves(flat_g)
        sts_g, syss_g = lost_staves(flat_g, sts_g, find_systems(flat_g, sts_g))
        cl_g, pl_g = clean_page(flat_g, sts_g, syss_g)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p1, p2 = td_p / 'p1.png', td_p / 'p2.png'
            cv2.imwrite(str(p1), syn_grey)
            cv2.imwrite(str(p2), syn_grey)
            lex = lyrics.default_words() if ocr.available() else None
            os.environ['SCOREREADER_THREADS'] = '1'
            r1 = read_page(cl_g, pl_g, title='syn')
            rc_s, sum_s = cli.read_hymn([p1, p2], td_p / 'seq', 'hymn_syn', drawing='off', lex=lex, ocr=ocr.available())
            os.environ['SCOREREADER_THREADS'] = '4'
            r4 = read_page(cl_g, pl_g, title='syn')
            rc_p, sum_p = cli.read_hymn([p1, p2], td_p / 'par', 'hymn_syn', drawing='off', lex=lex, ocr=ocr.available())
            assert rc_s == 0 and rc_p == 0
            assert r1['musicxml'] == r4['musicxml']
            assert sum_s['notes'] == sum_p['notes'] and sum_s['syllables'] == sum_p['syllables']
            for fn in ('hymn_syn.musicxml', 'hymn_syn-p1.notes.json', 'hymn_syn-p2.notes.json'):
                assert (td_p / 'seq' / fn).read_bytes() == (td_p / 'par' / fn).read_bytes(), f'hymn parity mismatch on {fn}'

            # 6. Bit-identical pdftoppm PGM stdout vs PNG disk load (if corpus PDF + pdftoppm present)
            corpus = [ROOT / 'out', Path('/home/sweet_cicero/Projects/ScoreReader/out')]
            vec = next((c / 'oca-music/Akathists/Sitka/Sitka-GodistheLord.pdf' for c in corpus
                        if (c / 'oca-music/Akathists/Sitka/Sitka-GodistheLord.pdf').is_file()), None)
            if vec is not None and shutil.which('pdftoppm'):
                g_pgm, _ = cli.load(vec, 1)
                stem_ref = td_p / 'ref_pdf'
                cli.render(vec, 1, stem_ref)
                g_png = cv2.imread(str(stem_ref) + '.png', cv2.IMREAD_GRAYSCALE)
                assert g_pgm is not None and g_png is not None and np.array_equal(g_pgm, g_png), 'PDF PGM vs PNG mismatch'
    finally:
        for k in ('SCOREREADER_THREADS', 'SCOREREADER_HEADNET', 'SCOREREADER_OCR_LANGUAGE'):
            if k in env_saved:
                os.environ[k] = env_saved[k]
            else:
                os.environ.pop(k, None)


def test_item6_packaging_and_auto_language() -> None:
    """Item 6: PEP 621 pyproject.toml packaging + /tmp `scoreread` invocation, and `--language auto`
    automatic script detection across English, Russian/Slavonic, Greek, Arabic, bilingual stacked verses,
    and scanned Byzantine pages."""
    import json
    import shutil
    import subprocess
    import tempfile
    import tomllib
    import zipfile
    from PIL import Image, ImageDraw, ImageFont
    from bench.drawn_check import draw as draw_check
    from bench.test_abc_roundtrip import musicxml_to_parts
    from scorereader import byz_scan, cli, lyrics, ocr, scripts

    # 1. PEP 621 pyproject.toml metadata, package-data, and offline wheel/install invocation from /tmp
    pyproject_path = ROOT / 'pyproject.toml'
    assert pyproject_path.is_file(), 'Missing pyproject.toml at repo root'
    meta = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))
    assert 'setuptools' in ' '.join(meta['build-system']['requires'])
    proj = meta['project']
    assert proj['name'] == 'scorereader' and proj.get('version') and proj.get('readme') == 'README.md'
    deps_joined = ' '.join(proj['dependencies'])
    for dep in ('opencv-python', 'numpy', 'pdfplumber'):
        assert dep in deps_joined, f'Missing dependency {dep} in pyproject.toml'
    assert proj['scripts']['scoreread'] == 'scorereader.cli:main'
    assert proj['scripts']['scorereader'] == 'scorereader.cli:main'
    pkg_find = meta['tool']['setuptools']['packages']['find']
    assert 'scorereader*' in pkg_find['include']
    for excl in ('bench*', 'tools*', 'experiments*', 'out*'):
        assert excl in pkg_find['exclude'], f'Missing exclude {excl}'
    pkg_data = meta['tool']['setuptools']['package-data']['scorereader']
    assert '*.npz' in pkg_data and 'lexicon.txt.gz' in pkg_data, pkg_data

    # Build wheel cleanly into a temporary directory, verify every .npz + lexicon.txt.gz ships inside,
    # install into an isolated --target dir, and invoke `scoreread` from /tmp with zero repo cwd/PYTHONPATH!
    with tempfile.TemporaryDirectory() as td_pkg:
        td_p = Path(td_pkg)
        whl_dir = td_p / 'wheels'
        whl_dir.mkdir()
        build_ok = subprocess.run(
            [sys.executable, '-m', 'pip', 'wheel', '--no-build-isolation', '--no-deps', '-w', str(whl_dir), str(ROOT)],
            capture_output=True, text=True,
        )
        # Clean up any egg-info/build directory setuptools may create in the source tree
        for leftover in (ROOT / 'build', ROOT / 'scorereader.egg-info'):
            if leftover.exists():
                shutil.rmtree(leftover, ignore_errors=True)
        assert build_ok.returncode == 0, build_ok.stdout + build_ok.stderr
        whls = list(whl_dir.glob('scorereader-*.whl'))
        assert len(whls) == 1, whls
        with zipfile.ZipFile(whls[0]) as zf:
            znames = set(zf.namelist())
        repo_npzs = {p.name for p in (ROOT / 'scorereader').glob('*.npz')}
        for asset in sorted(repo_npzs | {'lexicon.txt.gz'}):
            assert f'scorereader/{asset}' in znames, f'Wheel missing {asset}'
        for forbidden in ('bench/', 'tools/', 'experiments/', 'out/'):
            assert not any(n.startswith(forbidden) for n in znames), f'Wheel leaked {forbidden}'

        tgt = td_p / 'installed'
        inst_ok = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(tgt), str(whls[0])],
            capture_output=True, text=True,
        )
        assert inst_ok.returncode == 0, inst_ok.stdout + inst_ok.stderr
        bin_scoreread = tgt / 'bin' / 'scoreread'
        bin_scorereader = tgt / 'bin' / 'scorereader'
        assert bin_scoreread.is_file() and bin_scorereader.is_file()

        # Run `scoreread --help` and `scoreread read` from /tmp with installed target first on PYTHONPATH
        # and WITHOUT repo root in PYTHONPATH or cwd!
        env_tmp = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        orig_pp = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                   if p and Path(p).resolve() != ROOT.resolve()]
        env_tmp['PYTHONPATH'] = os.pathsep.join([str(tgt)] + orig_pp)
        env_tmp['SCOREREADER_HEADNET'] = 'off'
        r_help = subprocess.run([str(bin_scoreread), '--help'], cwd='/tmp', env=env_tmp, capture_output=True, text=True)
        assert r_help.returncode == 0 and 'batch' in r_help.stdout and '--resume' in r_help.stdout, r_help.stdout + r_help.stderr

        tmp_img = td_p / 'smoke.png'
        cv2.imwrite(str(tmp_img), draw_check(space=20))
        tmp_out = td_p / 'out_tmp'
        r_read = subprocess.run(
            [str(bin_scoreread), 'read', str(tmp_img), '--out', str(tmp_out), '--name', 'from_tmp', '--abc'],
            cwd='/tmp', env=env_tmp, capture_output=True, text=True,
        )
        assert r_read.returncode == 0, r_read.stdout + r_read.stderr
        assert (tmp_out / 'from_tmp.musicxml').is_file() and (tmp_out / 'from_tmp.abc').is_file()
        # Verify lexicon.txt.gz and neural weights resolve inside the installed wheel directory (not repo)
        r_loc = subprocess.run(
            [sys.executable, '-c',
             'import scorereader, scorereader.lyrics as ly; '
             'assert scorereader.__file__.startswith(r"' + str(tgt) + '"); '
             'assert ly.default_words() is not None'],
            cwd='/tmp', env=env_tmp, capture_output=True, text=True,
        )
        assert r_loc.returncode == 0, r_loc.stdout + r_loc.stderr

    # 2. `--language auto` resolution rules & single-pack fast-path
    assert scripts.resolve_language('auto') == 'auto'
    assert scripts.is_auto_language('auto') and scripts.is_auto_language('AUTO')
    assert not scripts.is_auto_language('eng') and not scripts.is_auto_language(None)
    assert scripts.resolve_installed_languages('auto', {'eng', 'rus'}) == ('auto', {}, [])
    assert scripts.missing_tesseract_langs('auto') == []
    assert scripts.auto_language_candidates({'eng'}) == (['eng'], False)
    assert scripts.auto_language_candidates({'eng', 'rus', 'chu', 'ell', 'grc', 'ara', 'ron'}) == (['eng', 'chu', 'grc', 'ara'], True)
    assert scripts.auto_language_candidates({'eng', 'rus', 'ell', 'ara'}) == (['eng', 'rus', 'ell', 'ara'], False)
    assert cli.word_list(None, ocr=True, language='auto') is lyrics.default_words()
    assert cli.word_list('off', ocr=True, language='auto') is None

    env_saved = {
        k: os.environ.get(k)
        for k in ('SCOREREADER_OCR_LANGUAGE', 'SCOREREADER_OCR_SECOND', 'SCOREREADER_HEADNET', 'TESSDATA_PREFIX')
    }
    try:
        os.environ['SCOREREADER_HEADNET'] = 'off'
        # Verify fast-path when ONLY `eng` is installed (zero probe overhead)
        sys_eng = Path('/usr/share/tessdata/eng.traineddata')
        if ocr.available() and sys_eng.is_file():
            with tempfile.TemporaryDirectory() as td_fast:
                os.symlink(sys_eng, Path(td_fast) / 'eng.traineddata')
                os.environ['TESSDATA_PREFIX'] = td_fast
                os.environ.pop('SCOREREADER_OCR_SECOND', None)
                os.environ.pop('SCOREREADER_OCR_LANGUAGE', None)
                eff_f, fbs_f, miss_f, _, _ = ocr.resolve_ocr_languages('auto')
                assert eff_f == 'eng' and fbs_f == {} and miss_f == [], (eff_f, fbs_f, miss_f)
                assert ocr.missing_languages('auto') == []

        # 3. Live E2E `--language auto` across English, Russian, Greek, Arabic, Romanian, bilingual, and Byzantine
        cand_tess_dirs = [
            d for d in (
                env_saved.get('SCOREREADER_OCR_SECOND') or '',
                env_saved.get('TESSDATA_PREFIX') or '',
                str(ROOT / 'out' / 'tools' / 'tessdata'),
                '/home/sweet_cicero/Projects/ScoreReader/out/tools/tessdata',
            )
            if d and os.path.isdir(d)
        ]
        tess_dir = next(
            (d for d in cand_tess_dirs if {'rus', 'grc', 'ara'}.issubset(scripts.installed_tesseract_langs('tesseract', d))),
            None,
        )
        noto_serif = Path('/usr/share/fonts/noto/NotoSerif-Regular.ttf')
        noto_ara = Path('/usr/share/fonts/noto/NotoNaskhArabic-Regular.ttf')
        if ocr.available() and tess_dir and noto_serif.is_file() and noto_ara.is_file():
            os.environ.pop('TESSDATA_PREFIX', None)
            os.environ['SCOREREADER_OCR_SECOND'] = tess_dir
            os.environ.pop('SCOREREADER_OCR_LANGUAGE', None)
            assert ocr.missing_languages('auto') == []
            assert ocr.resolve_ocr_languages('auto')[0] == 'auto'

            f_lat = ImageFont.truetype(str(noto_serif), 30)
            f_ara = ImageFont.truetype(str(noto_ara), 32)

            def _render_auto_sheet(verses: list[list[str]], degrade: bool = False) -> np.ndarray:
                W, H = 1520, 480
                canvas = np.full((H, W), 255, dtype=np.uint8)
                sp_px, y_st, xl, xr = 20, 120, 110, 1410
                for k_l in range(5):
                    cv2.line(canvas, (xl, y_st + k_l * sp_px), (xr, y_st + k_l * sp_px), 0, 2)
                for bx in (xl, (xl + xr) // 2, xr):
                    cv2.line(canvas, (bx, y_st), (bx, y_st + 4 * sp_px), 0, 3)
                cv2.circle(canvas, (xl + 30, y_st + 3 * sp_px), 13, 0, 3)
                cv2.line(canvas, (xl + 36, y_st - 15), (xl + 32, y_st + 4 * sp_px + 16), 0, 3)
                nxs = [260 + i_n * 195 for i_n in range(6)]
                nys = [y_st + 3 * sp_px, y_st + 50, y_st + 40, y_st + 50, y_st + 60, y_st + 70]
                for nx, ny in zip(nxs, nys):
                    cv2.ellipse(canvas, (nx, ny), (12, 9), -20, 0, 360, 0, -1)
                    cv2.line(canvas, (nx + 11, ny), (nx + 11, ny - 64), 0, 3)
                pil_im = Image.fromarray(canvas)
                draw_im = ImageDraw.Draw(pil_im)
                for v_i, v_syls in enumerate(verses):
                    vy = y_st + 4 * sp_px + 56 + v_i * 64
                    for i_s, syl_t in enumerate(v_syls):
                        nx = nxs[i_s]
                        hyph = syl_t.endswith('-')
                        core_s = syl_t[:-1] if hyph else syl_t
                        font_s = f_ara if scripts.is_abjad_text(core_s) else f_lat
                        draw_im.text((nx, vy), core_s, font=font_s, fill=0, anchor='mm')
                        if hyph and i_s + 1 < len(nxs):
                            draw_im.text(((nx + nxs[i_s + 1]) // 2, vy), '-', font=f_lat, fill=0, anchor='mm')
                arr_im = np.array(pil_im)
                if degrade:
                    rng = np.random.default_rng(7)
                    arr_im = cv2.GaussianBlur(arr_im, (3, 3), 0.7)
                    arr_im = np.clip(arr_im.astype(np.float32) + rng.normal(0.0, 8.0, size=arr_im.shape), 0, 255).astype(np.uint8)
                return arr_im

            with tempfile.TemporaryDirectory() as td_auto:
                t_root = Path(td_auto)
                lex_auto = cli.word_list(None, ocr=True, language='auto')
                auto_cases = (
                    ('mono_eng', [['Christ', 'is', 'ris-', 'en', 'from', 'death']], False, 'eng', ['latin']),
                    ('mono_rus', [['Хрі-', 'стосъ', 'вос-', 'кре-', 'се', 'днесь']], True, 'rus', ['cyrillic']),
                    ('mono_grc', [['Χρι-', 'στὸς', 'ἀ-', 'νέ-', 'στη', 'νῦν']], True, 'grc', ['greek']),
                    ('mono_ara', [['قُدُّوسٌ', 'اللّٰهُ', 'قُدُّوسٌ', 'القَوِيُّ', 'لَا', 'يَمُوتُ']], False, 'ara', ['arabic']),
                    ('mono_ron', [['Îm-', 'pă-', 'ra-', 'te', 'ce-', 'resc']], False, 'ron', ['latin']),
                    ('biling_rus', [
                        ['Хрі-', 'стосъ', 'вос-', 'кре-', 'се', 'днесь'],
                        ['Christ', 'is', 'ris-', 'en', 'from', 'death'],
                    ], True, 'eng+rus', ['cyrillic', 'latin']),
                    ('biling_rus_translit', [
                        ['Хрі-', 'стосъ', 'вос-', 'кре-', 'се', 'днесь'],
                        ['Hri-', 'stós', 'vos-', 'kré-', 'se', 'dnes'],
                    ], False, 'eng+rus', ['cyrillic', 'latin']),
                    ('biling_grc', [
                        ['Χρι-', 'στὸς', 'ἀ-', 'νέ-', 'στη', 'νῦν'],
                        ['Christ', 'is', 'ris-', 'en', 'from', 'death'],
                    ], True, 'eng+grc', ['greek', 'latin']),
                    ('biling_ara', [
                        ['قُدُّوسٌ', 'اللّٰهُ', 'قُدُّوسٌ', 'القَوِيُّ', 'لَا', 'يَمُوتُ'],
                        ['Ho-', 'ly', 'God,', 'Might-', 'y', 'One'],
                    ], False, 'eng+ara', ['arabic', 'latin']),
                )
                for cname, verses, deg, exp_lang, exp_scripts in auto_cases:
                    p_img = t_root / f'{cname}.png'
                    cv2.imwrite(str(p_img), _render_auto_sheet(verses, degrade=deg))
                    out_c = t_root / f'out_{cname}'
                    rc_c, sum_c, _ = cli.read_one(
                        'read', p_img, 1, out_c, cname, ocr=True, lex=lex_auto, language='auto',
                    )
                    assert rc_c == 0, f'{cname} read_one failed: {rc_c}'
                    assert sum_c.get('detected_language') == exp_lang, f'{cname}: expected {exp_lang}, got {sum_c}'
                    parts_c, _, _ = musicxml_to_parts(out_c / f'{cname}.musicxml', None)
                    for v_idx, exp_sc in enumerate(exp_scripts, 1):
                        v_toks = [t for b in parts_c[0] for n in b['notes'] for vn, t, _ in (n.get('lyrics') or ()) if vn == v_idx]
                        assert len(v_toks) >= 5, f'{cname} v{v_idx} too few syllables: {v_toks}'
                        dom_sc = scripts.detect_script(' '.join(v_toks))
                        assert dom_sc in (exp_sc, 'slavonic' if exp_sc == 'cyrillic' else exp_sc), (
                            f'{cname} v{v_idx} wrong script {dom_sc} != {exp_sc}: {v_toks}'
                        )
                # Verify read_hymn also records detected_language in <name>.hymn.json
                rc_h, sum_h = cli.read_hymn(
                    [t_root / 'biling_grc.png'], t_root / 'out_hymn_auto', 'hymn_grc_auto',
                    ocr=True, lex=lex_auto, language='auto',
                )
                assert rc_h == 0 and sum_h.get('detected_language') == 'eng+grc', sum_h
                h_json = json.loads((t_root / 'out_hymn_auto' / 'hymn_grc_auto.hymn.json').read_text(encoding='utf-8'))
                assert h_json.get('detected_language') == 'eng+grc', h_json

                # Verify real archival bilingual Slavonic+transliteration (`znam`, `kiev`) never falsely add `ron`,
                # while genuine Romanian (`pascha.tro.rom.and.eng.pdf` p1) resolves cleanly to `ron`.
                oca_roots = [ROOT / 'out' / 'oca-music', Path('/home/sweet_cicero/Projects/ScoreReader/out/oca-music')]
                oca_base = next((p for p in oca_roots if p.is_dir()), None)
                if oca_base is not None:
                    for pdf_rel, exp_dl in (
                        ('Paschal/pascha.tro.znam.sla.eng.pmp.pdf', 'eng+rus'),
                        ('Paschal/pascha.tro.kiev.sla.eng.pmp.pdf', 'eng+rus'),
                        ('Paschal/pascha.tro.rom.and.eng.pdf', 'ron'),
                    ):
                        pdf_f = oca_base / pdf_rel
                        if pdf_f.is_file():
                            rc_a, sum_a, _ = cli.read_one(
                                'read', pdf_f, 1, t_root / f'arch_{pdf_f.stem}', pdf_f.stem,
                                drawing='off', ocr=True, lex=lex_auto, language='auto',
                            )
                            assert rc_a == 0, f'{pdf_rel} failed: {rc_a}'
                            assert sum_a.get('detected_language') == exp_dl, (
                                f'{pdf_rel}: expected {exp_dl}, got {sum_a.get("detected_language")}'
                            )

                # Verify Byzantine scanned OCR `--language auto` for Greek and Arabic
                for bname, b_words_in, exp_bl in (
                    ('byz_auto_ara', ('قُدُّوسٌ', 'اللّٰهُ', 'قُدُّوسٌ', 'القَوِيُّ', 'لَا', 'يَمُوتُ'), 'ara'),
                    ('byz_auto_grc', ('Χρι-', 'στὸς', 'ἀ-', 'νέ-', 'στη', 'νῦν'), 'grc'),
                ):
                    byz_im = np.full((340, 1400), 255, dtype=np.uint8)
                    for i_b in range(6):
                        bx0 = 150 + i_b * 190
                        cv2.rectangle(byz_im, (bx0, 95), (bx0 + 82, 107), 0, -1)
                    pil_b = Image.fromarray(byz_im)
                    dr_b = ImageDraw.Draw(pil_b)
                    for i_b, aw in enumerate(b_words_in):
                        dr_b.text((190 + i_b * 190, 175), aw, font=(f_ara if scripts.is_abjad_text(aw) else f_lat), fill=0, anchor='mm')
                    seg_b = byz_scan.segment_byzantine_image(np.array(pil_b), deskew=False)
                    det_b: dict = {}
                    _, out_bw = byz_scan._ocr_header_and_lyrics(
                        seg_b['clean'], seg_b['rows'], seg_b['scale'],
                        use_tesseract=True, language_spec='auto', detected=det_b,
                    )
                    assert det_b.get('language') == exp_bl, f'{bname}: {det_b}'
                    assert len(out_bw) >= 5, f'{bname}: {out_bw}'
    finally:
        for k, val in env_saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def test_item6_resumable_parallel_batch_and_folder() -> None:
    """Item 6: Resumable parallel `batch` and upgraded `folder` conversion with `--jobs 2`, `--resume`,
    `--abc`, `--split-voices`, `--review`, `--glob`, `--limit`, error isolation, and `<out>/batch_summary.json`."""
    import json
    import tempfile
    import time
    from bench.drawn_check import draw as draw_check
    from scorereader import cli

    env_saved = {k: os.environ.get(k) for k in ('SCOREREADER_HEADNET', 'SCOREREADER_THREADS')}
    try:
        os.environ['SCOREREADER_HEADNET'] = 'off'
        os.environ.pop('SCOREREADER_THREADS', None)

        # 1. Per-worker thread budgeting never oversubscribes CPU
        cpu_n = os.cpu_count() or 4
        assert cli._batch_worker_threads(1) == min(cpu_n, 8)
        assert cli._batch_worker_threads(2) == max(1, cpu_n // 2)
        assert cli._batch_worker_threads(4) == max(1, cpu_n // 4)
        assert cli._batch_worker_threads(cpu_n * 4) == 1
        os.environ['SCOREREADER_THREADS'] = '1'
        assert cli._batch_worker_threads(2) == 1
        os.environ.pop('SCOREREADER_THREADS', None)

        syn_grey = draw_check(space=20)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_dir = td_p / 'library'
            (in_dir / 'vespers').mkdir(parents=True)
            (in_dir / 'matins').mkdir(parents=True)
            cv2.imwrite(str(in_dir / 'vespers' / 'hymn1.png'), syn_grey)
            cv2.imwrite(str(in_dir / 'matins' / 'hymn2.png'), syn_grey)
            cv2.imwrite(str(in_dir / 'matins' / 'hymn3.png'), syn_grey)
            # Corrupt score must fail gracefully without aborting the batch
            (in_dir / 'vespers' / 'corrupt.png').write_bytes(b'not-a-png')
            out_dir = td_p / 'batch_out'

            # 2. Initial parallel batch run (--jobs 2, --abc, --split-voices, --review)
            rc1 = cli.main([
                'batch', str(in_dir), '--out', str(out_dir),
                '--jobs', '2', '--abc', '--split-voices', '--review', '--headnet', 'off',
            ])
            assert rc1 == 0, f'batch run 1 failed: {rc1}'
            sum_path = out_dir / 'batch_summary.json'
            assert sum_path.is_file(), 'Missing batch_summary.json'
            s1 = json.loads(sum_path.read_text(encoding='utf-8'))
            assert s1['total'] == 4 and s1['ok'] == 3 and s1['skipped'] == 0 and s1['failed'] == 1, s1
            assert s1['pages'] == 3 and s1['notes'] > 0 and s1['elapsed_seconds'] >= 0.0, s1
            assert s1['jobs'] == 2 and s1['worker_threads'] == max(1, cpu_n // 2), s1
            assert [it['source'] for it in s1['items']] == sorted(it['source'] for it in s1['items'])

            for rel_dir, stem in (('vespers', 'hymn1'), ('matins', 'hymn2'), ('matins', 'hymn3')):
                sub = out_dir / rel_dir / stem
                for ext in ('.hymn.json', '.musicxml', '.abc', '.review.html'):
                    assert (sub / f'{stem}{ext}').is_file(), f'Missing {sub}/{stem}{ext}'

            # 3. Simulate interruption: remove corrupt input, delete 1 .abc and truncate 1 .musicxml
            (in_dir / 'vespers' / 'corrupt.png').unlink()
            (out_dir / 'matins' / 'hymn2' / 'hymn2.abc').unlink()
            (out_dir / 'matins' / 'hymn3' / 'hymn3.musicxml').write_text('<truncated', encoding='utf-8')
            rc2 = cli.main([
                'batch', str(in_dir), '--out', str(out_dir),
                '--jobs', '2', '--resume', '--abc', '--split-voices', '--review', '--headnet', 'off',
            ])
            assert rc2 == 0
            s2 = json.loads(sum_path.read_text(encoding='utf-8'))
            assert s2['total'] == 3 and s2['ok'] == 2 and s2['skipped'] == 1 and s2['failed'] == 0, s2
            by_src = {it['source']: it['status'] for it in s2['items']}
            assert by_src == {'matins/hymn2.png': 'ok', 'matins/hymn3.png': 'ok', 'vespers/hymn1.png': 'skipped'}, by_src

            # 4. Second resume on completed output folder: completes in <1s with skipped == total!
            t0 = time.time()
            rc3 = cli.main([
                'batch', str(in_dir), '--out', str(out_dir),
                '--jobs', '2', '--skip-existing', '--abc', '--split-voices', '--review', '--headnet', 'off',
            ])
            dt3 = time.time() - t0
            assert rc3 == 0 and dt3 < 1.0, f'Full resume took {dt3:.3f}s (rc={rc3})'
            s3 = json.loads(sum_path.read_text(encoding='utf-8'))
            assert s3['total'] == 3 and s3['ok'] == 0 and s3['skipped'] == 3 and s3['failed'] == 0, s3
            assert s3['notes'] == s1['notes'] and s3['pages'] == 3, s3

            # 5. `--glob` + `--limit` filtering and backward-compatible `folder` command with `--resume`
            out_filt = td_p / 'filt_out'
            rc_filt = cli.main([
                'folder', str(in_dir), '--out', str(out_filt),
                '--glob', 'matins/*', '--limit', '1', '--jobs', '2', '--abc', '--headnet', 'off',
            ])
            assert rc_filt == 0 and (out_filt / 'folder.json').is_file()
            sf = json.loads((out_filt / 'folder.json').read_text(encoding='utf-8'))
            assert sf['files'] == 1 and sf['read'] == 1 and sf['items'][0]['source'] == 'matins/hymn2.png', sf
            rc_filt2 = cli.main([
                'folder', str(in_dir), '--out', str(out_filt),
                '--glob', 'matins/*', '--limit', '1', '--resume', '--abc', '--headnet', 'off',
            ])
            assert rc_filt2 == 0
            sf2 = json.loads((out_filt / 'folder.json').read_text(encoding='utf-8'))
            assert sf2['skipped'] == 1 and sf2['ok'] == 0 and sf2['read'] == 1, sf2
    finally:
        for k, val in env_saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def test_m1_m5_byzantine_vector_abc_and_cli_hygiene() -> None:
    """Verifies M1/M2/M5 fixes across abc_export, vector, byzantine, and cli:
    - abc_export: non-standard rest/note durations (1/32, 1/64 rests, 10-beat note) strict roundtrip
    - vector: stem-reaching-top-line preserved as stem (not barline), EngraverFontExtras flat 'j'/'\\uf06a',
      clipped-slur rect_fill dedup, and PUA/(cid:) stripping in extract_decoded_pdf_words
    - byzantine: Neanes 0xE0E0 caesura barline, EZ 0x51+0x91 half_self vs tall neume+0x91 klasma
    - cli: scanned_byzantine narrow decorative bar false-positive guard & _strip_pua_and_cid/_is_page_or_footer_texts.
    """
    from types import SimpleNamespace
    from bench.drawn_check import draw as draw_synth
    from bench.test_abc_roundtrip import assert_roundtrip, parse_abc
    from scorereader import byzantine, cli, vector
    from scorereader.abc_export import to_abc

    # 1. abc_export: 1/32, 1/64 rests and 10-beat drone note strict ABC roundtrip
    parts_abc = [[
        {
            'clef': 'G', 'key': 0, 'time': (4, 4, None),
            'notes': [
                {'onset': Fraction(0), 'length': Fraction(10), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 4, 'midi': 67},
                {'onset': Fraction(10) + Fraction(1, 32) + Fraction(1, 64), 'length': Fraction(3, 4),
                 'voice': 1, 'step': 'A', 'alter': 0, 'octave': 4, 'midi': 69},
            ],
            'rests': [
                {'onset': Fraction(10), 'length': Fraction(1, 32), 'voice': 1},
                {'onset': Fraction(10) + Fraction(1, 32), 'length': Fraction(1, 64), 'voice': 1},
            ],
        },
    ]]
    abc_txt = to_abc(parts_abc, 'NonStdDur', None)
    assert 'G10' not in abc_txt, f'Expected 10-beat note split into tied valid durations: {abc_txt}'
    parsed_abc = parse_abc(abc_txt, strict_meter=False, strict_note_durs=True)
    assert_roundtrip(parts_abc, parsed_abc)

    # 2a. vector._signs: EngraverFontExtras 'j' and '\uf06a' -> flat
    mock_pg_signs = SimpleNamespace(
        chars=[
            {'fontname': 'AAAAAA+EngraverFontExtras', 'text': 'j', 'x0': 100.0, 'x1': 108.0,
             'top': 92.0, 'bottom': 108.0, 'y0': 692.0, 'matrix': (1, 0, 0, 1, 100.0, 692.0), 'size': 24.0},
            {'fontname': 'AAAAAA+EngraverFontExtras', 'text': '\uf06a', 'x0': 120.0, 'x1': 128.0,
             'top': 92.0, 'bottom': 108.0, 'y0': 692.0, 'matrix': (1, 0, 0, 1, 120.0, 692.0), 'size': 24.0},
        ],
        lines=[], rects=[], curves=[],
    )
    signs_e, _, mf_e = vector._signs(mock_pg_signs)
    assert len(signs_e) == 2 and all(s['kind'] == 'flat' for s in signs_e), signs_e
    assert 'AAAAAA+EngraverFontExtras' in mf_e

    # 2b. vector._strokes: clipped-slur filled bbox rect_fill dropped when coinciding with bow curve
    bow_pts = [(100.0, 90.0), (115.0, 82.0), (130.0, 80.0), (145.0, 82.0), (160.0, 90.0)]
    mock_pg_strokes = SimpleNamespace(
        lines=[],
        rects=[{'x0': 100.0, 'x1': 160.0, 'top': 80.0, 'bottom': 90.0, 'fill': True, 'stroke': False}],
        curves=[{'pts': bow_pts, 'path': [('m', (100, 90)), ('c', (115, 82), (145, 82), (160, 90))], 'fill': False}],
    )
    _, _, shapes_s = vector._strokes(mock_pg_strokes)
    assert len(shapes_s) == 1 and shapes_s[0].get('bow'), f'Expected phantom rect_fill dropped, got {shapes_s}'

    # 2c. vector._read: stem touching staff top line on bottom-space note NOT misclassified as barline
    gap_v = 6.0
    stave_v = [{'index': 0, 'top': 100.0, 'middle': 112.0, 'bottom': 124.0, 'gap': gap_v, 'x0': 50.0, 'x1': 400.0,
                'lines': [100.0, 106.0, 112.0, 118.0, 124.0]}]
    signs_v = [
        {'kind': 'clef G', 'x': 60.0, 'y': 118.0, 'wide': 12.0, 'size': 24.0, 'text': '&'},
        {'kind': 'head black', 'x': 150.0, 'y': 121.0, 'wide': 7.0, 'size': 24.0, 'text': 'q'},
        {'kind': 'head black', 'x': 220.0, 'y': 115.0, 'wide': 7.0, 'size': 24.0, 'text': 'q'},
    ]
    # Stem rises from head_0 (cy=121.0, x1=157.0) up to staff top=100.0; true final barline at x=395.0
    upright_v = [
        {'x': 157.0, 'top': 100.0, 'bottom': 121.0},
        {'x': 395.0, 'top': 100.0, 'bottom': 124.0},
    ]
    vec_res = vector._read(stave_v, signs_v, [], upright_v, [], [], 'StemTopTest')
    assert len(vec_res['parts'][0]) == 1 and len(vec_res['notes']) == 2, (
        f'Stem reaching top line falsely split measure: bars={vec_res.get("bars")} parts={vec_res["parts"]}'
    )

    # 2d. vector.extract_decoded_pdf_words PUA/(cid:) stripping + cli hygiene helpers
    mock_pg_words = SimpleNamespace(
        chars=[
            {'fontname': 'TimesNewRoman', 'text': 'A\ue001', 'x0': 10.0, 'x1': 18.0, 'top': 140.0, 'bottom': 152.0, 'size': 12.0, 'upright': True, 'doctop': 140.0},
            {'fontname': 'TimesNewRoman', 'text': 'men', 'x0': 18.0, 'x1': 36.0, 'top': 140.0, 'bottom': 152.0, 'size': 12.0, 'upright': True, 'doctop': 140.0},
            {'fontname': 'TimesNewRoman', 'text': '\ue002', 'x0': 42.0, 'x1': 48.0, 'top': 140.0, 'bottom': 152.0, 'size': 12.0, 'upright': True, 'doctop': 140.0},
            {'fontname': 'unknown', 'text': '(cid:99)', 'x0': 50.0, 'x1': 58.0, 'top': 140.0, 'bottom': 152.0, 'size': 12.0, 'upright': True, 'doctop': 140.0},
        ],
    )
    dec_words, unm_chars = vector.extract_decoded_pdf_words(mock_pg_words)
    assert [w['text'] for w in dec_words] == ['Amen'] and len(unm_chars) == 2, (dec_words, unm_chars)
    assert cli._strip_pua_and_cid('Al\ue001(cid:12)le') == 'Alle'
    assert cli._is_page_or_footer_texts(['Page', '2', 'of', '4'])
    assert cli._is_page_or_footer_texts(['©', '2024', 'oca.org'])
    assert not cli._is_page_or_footer_texts(['Al', 'le', 'lu', 'ia'])

    # 3. byzantine: Neanes 0xE0E0 caesura barline + EZ 0x51+0x91 half_self vs tall neume+0x91 klasma
    assert 0xE0E0 in byzantine.NEANES_BARLINES and 0xE0E0 not in byzantine.NEANES_TIME
    n_rows = [{'y': 100.0, 'items': [
        {'font': 'Neanes', 'code': 0xE011, 'x0': 50.0, 'x1': 65.0, 'cx': 57.5, 'top': 92.0, 'bottom': 108.0, 'size': 20.0},
        {'font': 'Neanes', 'code': 0xE0E0, 'x0': 68.0, 'x1': 72.0, 'cx': 70.0, 'top': 90.0, 'bottom': 110.0, 'size': 20.0},
        {'font': 'Neanes', 'code': 0xE011, 'x0': 78.0, 'x1': 93.0, 'cx': 85.5, 'top': 92.0, 'bottom': 108.0, 'size': 20.0},
    ]}]
    n_notes, _ = byzantine._attach_modifiers_and_emit(n_rows, 'Neanes', 29, 'diatonic_ni', explicit_pitch=True)
    assert len(n_notes) == 2 and n_notes[0]['length'] == Fraction(1) and n_notes[1].get('bar_before'), n_notes

    ez_rows = [{'y': 100.0, 'items': [
        {'font': 'EZPsaltica', 'code': 0x51, 'x0': 50.0, 'x1': 64.0, 'cx': 57.0, 'top': 92.0, 'bottom': 108.0, 'size': 20.0},
        {'font': 'EZPsaltica', 'code': 0x91, 'x0': 64.0, 'x1': 64.0, 'cx': 64.0, 'top': 86.0, 'bottom': 94.0, 'size': 20.0},
        {'font': 'EZPsaltica', 'code': 0x65, 'x0': 80.0, 'x1': 94.0, 'cx': 87.0, 'top': 92.0, 'bottom': 108.0, 'size': 20.0},
        {'font': 'EZPsaltica', 'code': 0x91, 'x0': 94.0, 'x1': 94.0, 'cx': 94.0, 'top': 86.0, 'bottom': 94.0, 'size': 20.0},
    ]}]
    ez_notes, _ = byzantine._attach_modifiers_and_emit(ez_rows, 'EZ', 29, 'diatonic_ni', explicit_pitch=True)
    assert [n['length'] for n in ez_notes] == [Fraction(1, 2), Fraction(2)], ez_notes

    # 4. cli.scanned_byzantine: rejects Western 2-staff image, accepts Byzantine image with narrow 5-line ornament
    assert cli.scanned_byzantine(Path('west.png'), 1, 'west', grey=draw_synth()) is None
    byz_orn = np.full((1150, 1400), 255, dtype=np.uint8)
    # Narrow 5-line horizontal ornament box at top-left (w_frac ~ 0.25 < 0.35)
    for k in range(5):
        cv2.line(byz_orn, (120, 70 + k * 15), (460, 70 + k * 15), 0, 2)
    for row_y in (280, 540, 800):
        x = 140
        for kind in ('ison', 'oligon', 'oligon', 'apost', 'bar', 'oligon', 'apost', 'ison'):
            if kind == 'ison':
                cv2.ellipse(byz_orn, (x + 28, row_y + 2), (24, 9), 0, 180, 360, 0, 5)
                cv2.line(byz_orn, (x + 4, row_y + 4), (x + 52, row_y + 4), 0, 5)
                x += 120
            elif kind == 'oligon':
                cv2.line(byz_orn, (x, row_y + 4), (x + 56, row_y + 4), 0, 7)
                x += 120
            elif kind == 'apost':
                cv2.ellipse(byz_orn, (x + 14, row_y + 2), (14, 14), 0, -40, 130, 0, 6)
                x += 105
            elif kind == 'bar':
                cv2.line(byz_orn, (x + 6, row_y - 24), (x + 6, row_y + 26), 0, 4)
                x += 65
    sb_orn = cli.scanned_byzantine(Path('byz_orn.png'), 1, 'byz_orn', grey=byz_orn)
    assert sb_orn is not None and len([n for n in sb_orn['notes'] if not n.get('ison')]) >= 12, sb_orn


def test_m3_m4_ocr_lyrics_rests_ties_triplets_and_keys() -> None:
    """Verifies M3/M4 fixes across ocr, lyrics, drone, triplets, ties, music, and starts:
    - ocr: _repair_non_eng_row (Slavonic .. split & merged word split, Greek ὰα/ΜΝ junk), _whole (cri-ed),
      _mend_hyphenated (low-confidence single trailing consonant drop)
    - lyrics: _is_cue_band (catches Alternate-Tenor/end alt. tenor/copyright, keeps ex-alt)
    - drone.is_breve: thick-rim hollow notehead guard vs true separated breve bars
    - triplets.mark_triplets: intervening lyric words band guard
    - ties._half_stem visibility guard & _is_bow full_count
    - music.build_staff leading key-sig prefix rest guard
    - starts.vote_key single-page split-key vs multi-staff key voting.
    """
    from scorereader import drone, lyrics, music, ocr, starts, ties, triplets

    # 1a. ocr._repair_non_eng_row Slavonic & Greek fixes
    slav_row = [
        {'text': 'скре..се', 'x0': 10.0, 'x1': 90.0, 'join': False, 'sure': 82.0},
        {'text': 'сущимво', 'x0': 110.0, 'x1': 190.0, 'join': False, 'sure': 85.0},
    ]
    slav_rep = ocr._repair_non_eng_row(slav_row, 'rus')
    assert [s['text'] for s in slav_rep] == ['скре', 'се', 'сущим', 'во'], slav_rep
    assert slav_rep[0]['join'] is True and slav_rep[2]['join'] is False

    grc_row = [
        {'text': 'ΜΝ', 'x0': 10.0, 'x1': 35.0, 'join': False, 'sure': 40.0},
        {'text': 'κὰα', 'x0': 50.0, 'x1': 85.0, 'join': False, 'sure': 82.0},
    ]
    grc_rep = ocr._repair_non_eng_row(grc_row, 'grc')
    assert [s['text'] for s in grc_rep] == ['κὰ'], grc_rep

    # 1b. ocr._whole ('cri-ed' -> 'cried') and _mend_hyphenated stray consonant drop
    eng_lex = lyrics.default_words()
    eng_known = ocr._known(eng_lex)
    ways = ocr._ways(eng_lex, eng_known)
    cried_out = ocr._whole(
        [{'band': (0, 0), 'text': 'cri', 'x0': 10.0, 'x1': 30.0, 'join': True, 'sure': 90.0},
         {'band': (0, 0), 'text': 'ed', 'x0': 45.0, 'x1': 65.0, 'join': False, 'sure': 90.0}],
        eng_known, ways,
    )
    assert len(cried_out) == 1 and cried_out[0]['text'] == 'cried', cried_out

    mended_row = ocr._mend_hyphenated(
        [{'text': 'Lord', 'x0': 10.0, 'x1': 50.0, 'join': True, 'sure': 92.0},
         {'text': 'k', 'x0': 56.0, 'x1': 64.0, 'join': False, 'sure': 22.0},
         {'text': 'have', 'x0': 90.0, 'x1': 130.0, 'join': False, 'sure': 94.0}],
        eng_known, ways,
    )
    assert [s['text'] for s in mended_row] == ['Lord', 'have'] and mended_row[0]['join'] is False, mended_row

    # 1c. lyrics._is_cue_band
    st_cue = {'x0': 80.0, 'x1': 980.0, 'rows': [100.0 + k * 20.0 for k in range(5)]}
    b_cue = {'top': 210.0, 'bottom': 234.0, 'x0': 100.0, 'x1': 260.0}
    b_next = {'top': 250.0, 'bottom': 274.0, 'x0': 100.0, 'x1': 800.0}
    assert lyrics._is_cue_band(
        b_cue,
        [{'text': 'Alternate', 'x0': 100.0, 'x1': 185.0, 'join': True},
         {'text': 'Tenor', 'x0': 190.0, 'x1': 250.0, 'join': False}],
        None, None, st_cue, 20.0,
    )
    assert lyrics._is_cue_band(
        b_cue,
        [{'text': 'end', 'x0': 100.0, 'x1': 135.0, 'join': False, 'sure': 65.0},
         {'text': 'alt.', 'x0': 140.0, 'x1': 175.0, 'join': False, 'sure': 65.0},
         {'text': 'tenor', 'x0': 180.0, 'x1': 240.0, 'join': False, 'sure': 65.0}],
        b_next,
        [{'text': t, 'x0': 100.0 + 100 * i, 'x1': 180.0 + 100 * i, 'join': False} for i, t in enumerate(('Give', 'glory', 'to', 'the', 'Lord', 'always'))],
        st_cue, 20.0,
    )
    assert not lyrics._is_cue_band(
        b_cue,
        [{'text': 'ex', 'x0': 100.0, 'x1': 130.0, 'join': True},
         {'text': 'alt', 'x0': 140.0, 'x1': 175.0, 'join': False}],
        None, None, st_cue, 20.0,
    )

    # 2. drone.is_breve: thick-rim hollow notehead vs separated breve bars
    sp_d = 20.0
    bare_thick = np.zeros((100, 140), dtype=np.uint8)
    holes_d = np.zeros((100, 140), dtype=np.uint8)
    # Thick vertical rims directly touching the central hole (no outward gap)
    bare_thick[40:61, 56:62] = 1
    bare_thick[40:61, 78:84] = 1
    holes_d[44:57, 62:78] = 1
    head_d = {'x0': 54, 'x1': 86, 'y0': 38, 'y1': 63}
    assert drone.is_breve({'space': sp_d, 'bare': bare_thick, 'holes': holes_d}, head_d) is False
    bare_breve = bare_thick.copy()
    # Add genuinely separated outward breve bars (gap at x=53..55 and x=85..87, bars at x=50..52 and x=88..90)
    bare_breve[38:63, 49:52] = 1
    bare_breve[38:63, 88:91] = 1
    assert drone.is_breve({'space': sp_d, 'bare': bare_breve, 'holes': holes_d}, head_d) is True

    # 3. triplets.mark_triplets: intervening lyric band blocks cross-staff bracket attachment
    sp_t = 20.0
    bare_t = np.zeros((240, 360), dtype=np.uint8)
    # Draw crisp down-pointing triplet bracket at y=60 (left arm x=110..145, '3' block x=156..168, right arm x=180..215)
    bare_t[60:63, 110:146] = 1
    bare_t[60:76, 110:113] = 1
    bare_t[60:63, 180:216] = 1
    bare_t[60:76, 213:216] = 1
    bare_t[52:70, 156:168] = 1
    heads_t = [
        {'staff': 0, 'cx': 120.0 + 40 * i, 'cy': 140.0,
         'stems': [{'direction': 'up', 'x': 128.0 + 40 * i, 'end': 130.0}], 'whole': False}
        for i in range(3)
    ]
    layers_t = {
        'space': sp_t,
        'bare': bare_t,
        'staves': [{'rows': [120.0 + k * sp_t for k in range(5)], 'x0': 50.0, 'x1': 340.0, 'system': 0}],
        'words': [{'top': 95.0, 'bottom': 115.0, 'x0': 100.0, 'x1': 230.0}],
    }
    res_t_blocked = triplets.mark_triplets(layers_t, heads_t)
    assert len(res_t_blocked) == 1 and res_t_blocked[0]['heads'] == 0 and not any('triplet' in h for h in heads_t), res_t_blocked
    # Without the intervening words band, the same bracket attaches to the 3 heads
    layers_t_nowords = dict(layers_t, words=[])
    res_t_ok = triplets.mark_triplets(layers_t_nowords, heads_t)
    assert len(res_t_ok) == 1 and res_t_ok[0]['heads'] == 3 and all('triplet' in h for h in heads_t), res_t_ok

    # 4. ties._is_bow full_count & _half_stem visibility guard
    # Left half of a smooth parabolic bow over total=60 columns (bend=10.0 with full_count=60, 2.5<4.0 without)
    along_half = np.linspace(-1.0, 1.0, 60)[:30]
    rows_bow = 50.0 - 10.0 * (1.0 - along_half ** 2)
    way_partial = {'rows': rows_bow, 'shown': np.ones(30, dtype=bool), 'seen': 30, 'hidden': 0}
    assert not ties._is_bow(way_partial, 20.0, flat=False, full_count=None)
    assert ties._is_bow(way_partial, 20.0, flat=False, full_count=60)

    thin_hs = np.zeros((120, 120), dtype=np.uint8)
    lines_hs = np.zeros((120, 120), dtype=np.uint8)
    # Sparse dashes with blank gaps (seen < 0.75 * count) rejected by _half_stem
    thin_hs[40, 30:35] = 1
    thin_hs[40, 39:42] = 1
    thin_hs[40, 46] = 1
    h_hs1 = {'cx': 20.0, 'cy': 60.0, 'x0': 14.0, 'stems': [{'direction': 'up', 'x': 28.0, 'end': 40.0}]}
    h_hs2 = {'cx': 20.0, 'cy': 80.0, 'x0': 14.0, 'stems': [{'direction': 'down', 'x': 14.0, 'end': 100.0}]}
    assert ties._half_stem(thin_hs, lines_hs, [], h_hs1, [h_hs1, h_hs2], 110, 20.0) is None
    thin_hs[40, 35:46] = 1
    assert ties._half_stem(thin_hs, lines_hs, [], h_hs1, [h_hs1, h_hs2], 110, 20.0) is not None

    # 5. music.build_staff leading key-sig prefix rest guard
    sp_m = 20.0
    st_m = {'rows': [100.0 + k * sp_m for k in range(5)], 'space': sp_m, 'x0': 80.0, 'x1': 900.0}
    cols_prefix_rest = [
        [{'x': 120.0, 'rest': True, 'voice': 1, 'length': Fraction(1), 'place': 0}],
        [{'x': 220.0, 'place': 0, 'voice': 1, 'length': Fraction(2), 'stem_x': 230.0, 'head': {'hollow': True, 'stems': [{'direction': 'up', 'x': 230}]}}],
        [{'x': 300.0, 'place': 1, 'voice': 1, 'length': Fraction(2), 'stem_x': 310.0, 'head': {'hollow': True, 'stems': [{'direction': 'up', 'x': 310}]}}],
    ]
    built_m = music.build_staff(st_m, [], [], 'G', -2, sp_m, measures=[cols_prefix_rest])[0]
    assert len(built_m) == 2 and built_m[0]['onset'] == Fraction(0) and built_m[1]['onset'] == Fraction(2), built_m

    # 6. starts.vote_key single-page split-key guard
    split_rows = (
        [{'key': 0, 'miss': 0.0, 'clef': 'G', 'key_clef': 'G', 'weak': False, 'time': (4, 4, None)}]
        + [{'key': 0, 'miss': 0.0, 'clef': 'G', 'key_clef': 'G', 'weak': False, 'time': None} for _ in range(5)]
        + [{'key': 1, 'miss': 0.0, 'clef': 'G', 'key_clef': 'G', 'weak': False, 'time': (3, 4, None)} for _ in range(2)]
    )
    assert starts.vote_key(split_rows) == 0, f'Expected 0 for split-key page, got {starts.vote_key(split_rows)}'
    maj_rows = [{'key': -1, 'miss': 0.0, 'clef': 'G', 'key_clef': 'G', 'weak': False, 'time': None} for _ in range(4)]
    assert starts.vote_key(maj_rows) == -1


def test_gate2_auto_lang_lexicon_hygiene_and_headnet_off() -> None:
    """Regression suite for Gate 2 Shard 1 & Shard 3 findings:
    - Auto language routing (blank -> eng, pure punctuation/barline noise -> eng, short 'to' -> eng,
      degraded melisma-underlined Greek -> grc, and _route_band LyricNet cache eviction on use_eng_lex=True)
    - Anti-cheat lexicon hygiene (zero benchmark/score-specific leaks in lexicon.txt.gz)
    - SCOREREADER_HEADNET=off disables HeadNet, SymNet, StemNet, TimeNet, and AccNet cleanly.
    """
    import gzip
    from PIL import Image, ImageDraw, ImageFont
    from scorereader import classify, headnet, lyricnet, lyrics, meter, ocr, scripts, starts

    # 1. Anti-cheat lexicon hygiene: verify no benchmark/score-specific phrase or word leaks
    lex_path = ROOT / 'scorereader' / 'lexicon.txt.gz'
    with gzip.open(lex_path, 'rt', encoding='utf-8') as f_lex:
        lex_text = f_lex.read().lower()
    for leaked in ('eanswythe', 'have mercy now gracious lord'):
        assert leaked not in lex_text, f'Anti-cheat violation: {leaked!r} found in lexicon.txt.gz'

    # 2. Auto-language zero-signal aggregation + live strip probes
    zero_votes = [
        {lg: ocr._score_auto_probe([('---', 10.0, 40.0, 80.0), ('...', 50.0, 80.0, 80.0)], lg)
         for lg in ('eng', 'rus', 'grc', 'ara')}
    ]
    assert ocr._aggregate_auto_band_votes(zero_votes, ['eng', 'rus', 'grc', 'ara']) == 'eng'

    eng_lex = lyrics.default_words()
    eng_known = ocr._known(eng_lex)
    has_sys_multi = {'rus', 'grc', 'ara'}.issubset(scripts.installed_tesseract_langs())
    noto_serif = Path('/usr/share/fonts/noto/NotoSerif-Regular.ttf')
    if ocr.available() and has_sys_multi:
        # 2a. Blank all-white strip -> 'eng' (never hallucinated 'grc')
        blank_strip = np.full((44, 400), 255, dtype=np.uint8)
        assert ocr.detect_strips_language([(blank_strip, 0.0, 44.0)], page_height=1000)[0] == 'eng'
        st_auto = {'rows': [10.0 + k * 20.0 for k in range(5)], 'x0': 10.0, 'x1': 500.0, 'number': 0}
        lay_blank = {
            'grey': np.full((180, 520), 255, dtype=np.uint8),
            'space': 20.0,
            'staves': [st_auto],
            'words': [{'top': 120, 'bottom': 164, 'x0': 50, 'x1': 450}],
        }
        ocr.read_rows(lay_blank, lex=eng_lex, language_spec='auto')
        assert lay_blank.get('detected_language') == 'eng', lay_blank.get('detected_language')

        # 2b. Pure punctuation / barline noise strip ('--- ||| ...') -> 'eng' (both detect_strips_language & read_rows)
        noise_strip = np.full((44, 400), 255, dtype=np.uint8)
        cv2.putText(noise_strip, '--- ||| ...', (40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        assert ocr.detect_strips_language([(noise_strip, 0.0, 44.0)], page_height=1000)[0] == 'eng'
        lay_noise = {
            'grey': np.vstack([np.full((120, 520), 255, dtype=np.uint8),
                               np.pad(noise_strip, ((0, 0), (50, 70)), constant_values=255)]),
            'space': 20.0,
            'staves': [st_auto],
            'words': [{'top': 120, 'bottom': 164, 'x0': 50, 'x1': 450}],
        }
        ocr.read_rows(lay_noise, lex=eng_lex, language_spec='auto')
        assert lay_noise.get('detected_language') == 'eng', lay_noise.get('detected_language')

        if noto_serif.is_file():
            f_lat = ImageFont.truetype(str(noto_serif), 28)

            # 2c. Short 2-letter English word ('to') -> 'eng'
            im_to = Image.new('L', (400, 44), 255)
            ImageDraw.Draw(im_to).text((120, 6), 'to', font=f_lat, fill=0)
            arr_to = np.array(im_to)
            assert ocr.detect_strips_language([(arr_to, 0.0, 44.0)], page_height=1000, eng_known=eng_known)[0] == 'eng'
            lay_to = {
                'grey': np.vstack([np.full((120, 520), 255, dtype=np.uint8),
                                   np.pad(arr_to, ((0, 0), (50, 70)), constant_values=255)]),
                'space': 20.0,
                'staves': [st_auto],
                'words': [{'top': 120, 'bottom': 164, 'x0': 50, 'x1': 450}],
            }
            ocr.read_rows(lay_to, lex=eng_lex, language_spec='auto')
            assert lay_to.get('detected_language') == 'eng', lay_to.get('detected_language')

            # 2d. Degraded + melisma-underlined Greek strip -> 'grc' (both detect_strips_language & read_rows)
            im_grc = Image.new('L', (600, 44), 255)
            ImageDraw.Draw(im_grc).text((20, 2), 'Κύ- ρι- ε ἐ- λέ- η- σον', font=f_lat, fill=0)
            arr_grc = np.array(im_grc)
            arr_grc[34:37, 20:560] = 0
            arr_grc[2:40, 298:301] = 0
            arr_grc = cv2.erode(arr_grc, np.ones((2, 2), np.uint8))
            rng_g = np.random.default_rng(42)
            mask_g = rng_g.random(arr_grc.shape)
            arr_grc[mask_g < 0.0075] = 0
            arr_grc[mask_g > 0.9925] = 255
            assert ocr.detect_strips_language([(arr_grc, 0.0, 44.0)], page_height=1000, eng_known=eng_known)[0] == 'grc'
            lay_grc = {
                'grey': np.vstack([np.full((120, 640), 255, dtype=np.uint8),
                                   np.pad(arr_grc, ((0, 0), (20, 20)), constant_values=255)]),
                'space': 20.0,
                'staves': [st_auto],
                'words': [{'top': 120, 'bottom': 164, 'x0': 20, 'x1': 620}],
            }
            rows_grc = ocr.read_rows(lay_grc, lex=eng_lex, language_spec='auto')
            assert lay_grc.get('detected_language') == 'grc', (lay_grc.get('detected_language'), rows_grc)
            assert scripts.detect_script(' '.join(r['text'] for r in rows_grc)) == 'greek', rows_grc

            # 2e. _route_band English LyricNet cache eviction when use_eng_lex=True
            # Render blurred English phrase so Tesseract confidence < 68 triggers unconstrained probe then lexicon re-run.
            im_eng = Image.new('L', (460, 44), 255)
            ImageDraw.Draw(im_eng).text((20, 6), 'Lord have mercy on us', font=f_lat, fill=0)
            arr_eng = cv2.GaussianBlur(np.array(im_eng), (5, 5), 1.4)
            lay_cache = {
                'grey': np.vstack([np.full((120, 560), 255, dtype=np.uint8),
                                   np.pad(arr_eng, ((0, 0), (50, 50)), constant_values=255)]),
                'space': 20.0,
                'staves': [st_auto],
                'words': [{'top': 120, 'bottom': 164, 'x0': 50, 'x1': 510}],
            }
            ln_calls: list[bool] = []
            orig_read_line = lyricnet.read_line

            def _spy_read_line(crop, x_off=0.0, known=None, weights=None):
                ln_calls.append(known is not None)
                return orig_read_line(crop, x_off, known=known, weights=weights)

            lyricnet.read_line = _spy_read_line
            try:
                ocr.read_rows(lay_cache, lex=eng_lex, language_spec='eng+rus')
            finally:
                lyricnet.read_line = orig_read_line
            if any(not c for c in ln_calls):
                assert any(c for c in ln_calls), f'Expected unconstrained probe evicted when use_eng_lex=True: {ln_calls}'

    # 3. SCOREREADER_HEADNET=off disables ALL local weight loaders cleanly
    prev_hn = os.environ.get('SCOREREADER_HEADNET')
    try:
        os.environ['SCOREREADER_HEADNET'] = 'off'
        assert headnet.weights() is None
        assert classify.load_weights() is None
        assert classify.load_hand_weights() is None
        assert classify.load_stem_weights() is None
        assert classify.load_time_weights() is None
        assert classify.load_acc_weights() is None
        # Confirm starts.read_start and meter._probe_sys0_meter do not fail under HEADNET=off
        sp_h = 20.0
        lay_h = {
            'grey': np.full((220, 400), 255, dtype=np.uint8),
            'ink': np.zeros((220, 400), dtype=np.uint8),
            'lines': np.zeros((220, 400), dtype=np.uint8),
            'holes': np.zeros((220, 400), dtype=np.uint8),
            'bare': np.zeros((220, 400), dtype=np.uint8),
            'space': sp_h,
            'staves': [{'rows': [60.0 + k * sp_h for k in range(5)], 'x0': 40.0, 'x1': 360.0, 'space': sp_h, 'thick': 2.0, 'system': 0, 'number': 0}],
            'bars': {0: []},
        }
        assert starts.read_start(lay_h, 0)['key'] == 0
        assert meter._probe_sys0_meter(lay_h, [{'x1': 70.0, 'end': 75.0, 'clef': 'G', 'key': 0}], [120.0]) is None
    finally:
        if prev_hn is None:
            os.environ.pop('SCOREREADER_HEADNET', None)
        else:
            os.environ['SCOREREADER_HEADNET'] = prev_hn


def test_gate2_music_rests_ties_dotted_wholes_and_phrase_slurs() -> None:
    """Regression suite for Gate 2 Shard 2 & Shard 3 M2/M4A/M4B repairs:
    - music.build_staff leading quarter-rest preservation in 4/4 (1+3, 1+dot2), 6/4 (1+5), 3/4 (1+2)
      and pruning of spurious <1-beat prefix rest before a full 4/4 measure
    - Cross-voice tie reconciliation / mismatch clearing across bars & join_pages (0 unbalanced XML/ABC ties)
    - reader._restore_unmetered_dotted_wholes single-delta shift on N>=2 chord notes + trailing rests
    - vector._ties TIE_LEVEL=0.35 + same-stem phrase-slur suppression.
    """
    from bench.test_abc_roundtrip import assert_roundtrip, parse_abc
    from scorereader import hymn, music, reader, vector
    from scorereader.abc_export import to_abc

    # 1. Leading quarter-rest preservation vs spurious <1 rest pruning in music.build_staff
    sp_r = 12.0
    st_r = {'rows': [40.0 + k * sp_r for k in range(5)], 'space': sp_r, 'x0': 10.0, 'x1': 400.0}

    def _note_col(x: float, dur: Fraction, place: int = 0, voice: int = 1) -> list[dict]:
        return [{'x': x, 'place': place, 'voice': voice, 'length': dur, 'stem_x': x + 8.0,
                 'head': {'hollow': dur >= Fraction(2), 'stems': [] if dur >= Fraction(4) else [{'direction': 'up', 'x': x + 8.0}]}}]

    def _rest_col(x: float, dur: Fraction, voice: int = 1) -> list[dict]:
        return [{'x': x, 'rest': True, 'voice': voice, 'length': dur, 'place': 0}]

    for note_durs, bar1_dur, exp_tot in (
        ((Fraction(1), Fraction(1), Fraction(1)), Fraction(4), Fraction(4)),  # 4/4 (1+3)
        ((Fraction(3),), Fraction(4), Fraction(4)),                           # 4/4 (1+dot2)
        ((Fraction(1),) * 5, Fraction(6), Fraction(6)),                       # 6/4 (1+5)
        ((Fraction(1), Fraction(1)), Fraction(3), Fraction(3)),               # 3/4 (1+2)
    ):
        b0 = [_rest_col(30.0, Fraction(1))] + [_note_col(72.0 + 36.0 * i, d) for i, d in enumerate(note_durs)]
        b1 = [_note_col(280.0, bar1_dur)]
        built_r = music.build_staff(st_r, [], [], 'G', 0, sp_r, measures=[b0, b1])[0]
        assert len(built_r) == len(note_durs) + 1 and built_r[0].get('rest') and built_r[1]['onset'] == Fraction(1), (
            f'Leading quarter rest dropped for {exp_tot}: {built_r}'
        )

    # Spurious <1-beat prefix rest before already-full 4/4 bar IS pruned
    b0_full = [_rest_col(30.0, Fraction(1, 2))] + [_note_col(72.0 + 36.0 * i, Fraction(1)) for i in range(4)]
    b1_full = [_note_col(280.0, Fraction(4))]
    built_spurious = music.build_staff(st_r, [], [], 'G', 0, sp_r, measures=[b0_full, b1_full])[0]
    assert len(built_spurious) == 4 and not any(e.get('rest') for e in built_spurious) and built_spurious[0]['onset'] == Fraction(0), built_spurious

    # 2a. Cross-voice tie balance in music.build_staff (polyphonic voice=2 -> unison voice=1 across barline)
    b_cv0 = [
        [{'x': 100.0, 'place': -1, 'voice': 1, 'length': Fraction(4), 'stem_x': None, 'head': {'hollow': True, 'stems': []}}],
        [{'x': 100.0, 'place': -3, 'voice': 2, 'length': Fraction(4), 'stem_x': None, 'tie_start': True, 'head': {'hollow': True, 'stems': []}}],
    ]
    b_cv1 = [
        [{'x': 220.0, 'place': -3, 'voice': 1, 'length': Fraction(1), 'stem_x': 228.0, 'tie_stop': True,
          'head': {'hollow': False, 'stems': [{'direction': 'up', 'x': 228.0}]}}],
    ]
    bars_cv = music.build_staff(st_r, [], [], 'G', 0, sp_r, measures=[b_cv0, b_cv1])
    parts_cv = [[{'clef': 'G', 'key': 0, 'notes': b, 'rests': []} for b in bars_cv]]
    xml_cv = music.musicxml(parts_cv, 'CrossVoiceBuild')
    root_cv = ET.fromstring(xml_cv)
    for m_el in root_cv.findall('.//part/measure'):
        pass
    ties_by_vp: dict[tuple[str, str], list[str]] = {}
    for m_el in root_cv.findall('.//part/measure'):
        for n_el in m_el.findall('note'):
            v_el = n_el.findtext('voice') or '1'
            p_el = n_el.find('pitch')
            pkey = (p_el.findtext('step') or '', p_el.findtext('octave') or '') if p_el is not None else ('', '')
            for t_el in n_el.findall('tie'):
                ties_by_vp.setdefault((v_el, f'{pkey}'), []).append(t_el.get('type') or '')
    for k_vp, t_seq in ties_by_vp.items():
        assert t_seq.count('start') == t_seq.count('stop'), f'Unbalanced XML ties on {k_vp}: {t_seq}'
    abc_cv = to_abc(parts_cv, 'CrossVoiceBuild', None)
    assert_roundtrip(parts_cv, parse_abc(abc_cv, strict_meter=False, strict_note_durs=True))

    # 2b. Cross-voice tie mismatch cleared by hymn.join_pages
    p1_cv = {'parts': [[{'clef': 'G', 'key': 0, 'notes': [
        {'onset': Fraction(0), 'length': Fraction(4), 'voice': 2, 'step': 'G', 'alter': 0, 'octave': 3, 'midi': 55, 'tie_start': True},
    ]}]], 'names': {}}
    p2_cv = {'parts': [[{'clef': 'G', 'key': 0, 'notes': [
        {'onset': Fraction(0), 'length': Fraction(1), 'voice': 1, 'step': 'G', 'alter': 0, 'octave': 3, 'midi': 55, 'tie_stop': True},
    ]}]], 'names': {}}
    jp_cv, _ = hymn.join_pages([p1_cv, p2_cv])
    assert jp_cv[0][0]['notes'][0]['tie_start'] is False and jp_cv[0][1]['notes'][0]['tie_stop'] is False, jp_cv

    # 3. reader._restore_unmetered_dotted_wholes N>=2 chord single-delta shift (including trailing rests)
    chord_head = {'hollow': True, 'stems': [], 'dot': True, 'dot_sure': True}
    bar_dw = [
        {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'agreed': True, 'head': dict(chord_head)},
        {'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'agreed': True, 'head': dict(chord_head)},
        {'onset': Fraction(4), 'length': Fraction(1), 'voice': 1, 'agreed': False, 'head': {'hollow': False, 'stems': [{'direction': 'up'}]}},
        {'onset': Fraction(5), 'length': Fraction(1), 'voice': 1, 'rest': True},
    ]
    reader._restore_unmetered_dotted_wholes(bar_dw, crisp_engraved_page=True)
    assert bar_dw[0]['length'] == Fraction(6) and bar_dw[1]['length'] == Fraction(6), bar_dw
    assert bar_dw[2]['onset'] == Fraction(6) and bar_dw[3]['onset'] == Fraction(7), bar_dw

    # 4. vector._ties: TIE_LEVEL=0.35 + same-stem phrase-slur guard
    assert vector.TIE_LEVEL >= 0.35
    gap_vt = 6.0
    st_vt = [{'index': 0, 'top': 80.0, 'middle': 92.0, 'bottom': 104.0, 'gap': gap_vt, 'x0': 40.0, 'x1': 420.0}]
    h_a = {'staff': 0, 'place': 0, 'cx': 100.0, 'cy': 92.0, 'stems': [{'direction': 'up'}]}
    h_mid = {'staff': 0, 'place': 2, 'cx': 150.0, 'cy': 86.0, 'stems': [{'direction': 'up'}]}
    h_b = {'staff': 0, 'place': 0, 'cx': 200.0, 'cy': 92.0, 'stems': [{'direction': 'up'}]}
    bow_slur = {'bow': True, 'points': [(100.0, 94.0), (150.0, 99.0), (200.0, 96.0)]}
    vector._ties(st_vt, [h_a, h_mid, h_b], [bow_slur])
    assert not h_a.get('tie_start') and not h_b.get('tie_stop'), 'Phrase slur across intervening up-stem note became tie'

    h_c = {'staff': 0, 'place': 0, 'cx': 260.0, 'cy': 92.0, 'stems': [{'direction': 'up'}]}
    h_d = {'staff': 0, 'place': 0, 'cx': 320.0, 'cy': 92.0, 'stems': [{'direction': 'up'}]}
    bow_tie = {'bow': True, 'points': [(260.0, 94.0), (290.0, 98.0), (320.0, 96.0)]}
    vector._ties(st_vt, [h_c, h_d], [bow_tie])
    assert h_c.get('tie_start') and h_d.get('tie_stop'), 'Real tie with |dy|=2.0 <= 0.35*6.0 was missed'


TESTS = [
    test_tied_accidental_across_barline,
    test_tied_accidental_mismatch_broken,
    test_musicxml_chord_cursor_unequal_lengths,
    test_musicxml_rests_and_time_signature,
    test_c_clef_pitch,
    test_join_pages_mixed_staff_counts,
    test_multi_verse_lyrics,
    test_multi_dpi_synthetic_staves_and_notes,
    test_end_to_end_synthetic_meter_and_rests,
    test_local_neural_models_and_grammar,
    test_musicxml_repeat_barlines,
    test_musicxml_slurs_and_ties,
    test_standalone_abc_export,
    test_abc_export_edge_cases,
    test_fermata_note_tagging,
    test_melisma_aware_multi_verse_lyrics,
    test_headnet_fallback_and_holdout_guard,
    test_m4_layout_guards_and_steep_tilt,
    test_m4_hymn_pairing_and_cluster_merge,
    test_m4_grammar_partial_step_and_triplet,
    test_m4_worker2_regression_fixes,
    test_m5_bounds_and_empty_crop_guards,
    test_m5_word_rows_recovery_and_invariance,
    test_m5_ocr_sanity_stray_first_and_opened,
    test_m5_multiverse_stacking_and_recited_under,
    test_m5_challenger_edge_case_remediation,
    test_cli_abc_e2e_smoke,
    test_cli_missing_or_invalid_pdf_exit2,
    test_m6_adversarial_fixes,
    test_m6_ocr_multiverse_carryover,
    test_r6_offline_lexicon_and_nocross,
    test_r6_tie_lens_chord_and_cross_page_alter,
    test_r6_barline_cell_crease_and_chord_fixes,
    test_r6_barline_ocr_cue_and_polyphonic_lyrics,
    test_r6_pedal_rests_noise_gate_and_chunk_ocr,
    test_r6_5c_rest_guards_and_ocr_mending,
    test_r6_5d_hollow_chords_detached_stems_grace_and_ties,
    test_r6_5e_ocr_word_bands_and_mending,
    test_r6_5f1_notes_music_ties_and_symbols,
    test_r6_5f2_chords_curved_staves_and_dots,
    test_r6_5f3_divisi_columns_m1_m2_and_stem_grid,
    test_r6_5f4_wave5_voice_routing_and_audit_tiebreak,
    test_h1_keys_clefs_and_shifted_staff,
    test_h2_handwritten_recovery_and_models,
    test_h3_handwritten_rhythms_dots_pitch_and_accidentals,
    test_h4_handwritten_meters_and_rests,
    test_h5_handwritten_lyrics_and_lyricnet,
    test_h6_notenet_handdet_and_handwritten_omr,
    test_vector_antiochian_fonts_and_ison_guards,
    test_byzantine_neanes_ez_and_cli,
    test_ez_byzantine_accuracy_fixes,
    test_scanned_byzantine_cnn_geom_and_cli,
    test_multilingual_slavonic_russian_greek_arabic,
    test_oca_aloisen_reciting_lyrics_and_outlined_pdf,
    test_oca_nwc2_tte_glyf_hash_and_clipped_staves,
    test_oca_vector_abc_deep_audit_fixes,
    test_antiochian_engine_lyric_and_abc_fixes,
    test_thick_photocopy_omr_meter_rest_ocr_and_lyrics,
    test_multilingual_scanned_ocr_bilingual_arabic_byz_and_roundtrip,
    test_tatweel_arabic_rejoining_and_degraded_byzantine_ocr,
    test_byzantine_viterbi_deskew_mode_and_weights,
    test_item3a_thick_rests_and_handwritten_near_exact_omr,
    test_item4_offline_review_report,
    test_item5b_ocr_and_pipeline_parity_and_speed,
    test_item6_packaging_and_auto_language,
    test_item6_resumable_parallel_batch_and_folder,
    test_m1_m5_byzantine_vector_abc_and_cli_hygiene,
    test_m3_m4_ocr_lyrics_rests_ties_triplets_and_keys,
    test_gate2_auto_lang_lexicon_hygiene_and_headnet_off,
    test_gate2_music_rests_ties_dotted_wholes_and_phrase_slurs,
]


def main() -> int:
    passed = failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f'PASS {fn.__name__}')
            passed += 1
        except Exception as exc:
            print(f'FAIL {fn.__name__}: {exc}')
            traceback.print_exc(limit=3)
            failed += 1
    print(f'\nSummary: {passed}/{len(TESTS)} passed, {failed} failed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
