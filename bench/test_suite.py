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
    """Offline SymNet, StemNet, TimeNet, and global grammar solver run in pure NumPy and fix an ambiguous bar."""
    from scorereader.classify import load_stem_weights, load_time_weights, load_weights
    from scorereader.grammar import solve_system_durations

    assert load_weights() is not None, 'scorereader/symnet.npz missing'
    assert load_stem_weights() is not None, 'scorereader/stemnet.npz missing'
    assert load_time_weights() is not None, 'scorereader/timenet.npz missing'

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


TESTS = [
    test_tied_accidental_across_barline,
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
