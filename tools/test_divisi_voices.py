#!/usr/bin/env python3
"""Verification and archival benchmark suite for 3-/4-voice divisi & `--split-voices` export.

Covers:
  1. `scorereader.music.musicxml()` multi-voice (`voice >= 3`) `<backup>` timing and `<fermata/>`
     emission on single notes, chords, and rests, cross-validated in `eval_f1.read_musicxml`,
     Verovio (MEI note & fermata counts), and music21 (voices, durations, pitches, Fermata).
  2. `scorereader.music.explode_voices()` lossless vocal part extraction across:
     - 2-staff closed-score SATB + temporary 3- & 4-note divisi + shared-stem chords + `Ison`,
     - 2-staff `G8vb + F` men's TTBB scores,
     - 1-staff 2-, 3-, and 4-voice scores (`Melody`/`Harmony` and `Voice 1..4`),
     - 3-staff (`G + G8vb + F`) choral scores,
     - 4-staff open SATB scores with single-staff divisi chords,
     verifying 100% note conservation, cross-bar divisi tie continuity, onset-aligned lyric
     propagation across singing vocal parts, gap-free bar rest timelines, MusicXML 4.0 validity,
     and 100% lossless `to_abc()` -> `parse_abc()` -> `assert_roundtrip()` + Verovio/music21.
  3. End-to-end CLI `--split-voices` subprocess verification (`read`, `hymn`, `folder`) and
     100% backward-compatibility invariance when `--split-voices` is omitted.
  4. Full archival sweep (default mode without `--self-test`) over real 2-staff divisi PDFs from
     `out/antiochian-music/` and `out/oca-music/`.

Usage:
  python tools/test_divisi_voices.py --self-test
  python tools/test_divisi_voices.py --limit 12
"""
from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = Path(__file__).resolve().parent.parent
SHARED_REPO = Path('/home/sweet_cicero/Projects/ScoreReader')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger('pdfminer').setLevel(logging.ERROR)

from bench import eval_f1  # noqa: E402
from bench.drawn_check import draw as draw_check_page  # noqa: E402
from bench.test_abc_roundtrip import (  # noqa: E402
    _get_verovio_tk,
    _parts_strict_flags,
    _run_verovio_load,
    assert_roundtrip,
    music21,
    parse_abc,
    verovio,
    verify_with_music21,
    verify_with_verovio,
)
from scorereader.abc_export import to_abc  # noqa: E402
from scorereader.hymn import join_pages  # noqa: E402
from scorereader.music import STEPS, explode_voices, musicxml  # noqa: E402
from scorereader.vector import read_pdf_page  # noqa: E402

import cv2  # noqa: E402


_SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def _mk_note(
    onset: Fraction | int | float,
    length: Fraction | int | float,
    voice: int,
    step: str,
    octave: int,
    alter: int = 0,
    **extra,
) -> dict:
    step_u = step.strip().upper()
    assert step_u in STEPS
    midi = 12 * (int(octave) + 1) + _SEMI[step_u] + int(alter)
    d = {
        'onset': Fraction(onset).limit_denominator(192),
        'length': Fraction(length).limit_denominator(192),
        'voice': int(voice),
        'step': step_u,
        'alter': int(alter),
        'octave': int(octave),
        'midi': midi,
    }
    d.update(extra)
    return d


def _resolve_corpus_dir(rel_subpath: str) -> Path | None:
    cand = ROOT / rel_subpath
    if cand.is_dir():
        return cand.resolve()
    git_entry = ROOT / '.git'
    if git_entry.is_file():
        txt = git_entry.read_text(encoding='utf-8', errors='ignore').strip()
        if txt.startswith('gitdir:'):
            gitdir = Path(txt.split(':', 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (ROOT / gitdir).resolve()
            if gitdir.parent.name == 'worktrees' and gitdir.parent.parent.name == '.git':
                wt_cand = gitdir.parent.parent.parent / rel_subpath
                if wt_cand.is_dir():
                    return wt_cand.resolve()
    shared_cand = SHARED_REPO / rel_subpath
    if shared_cand.is_dir():
        return shared_cand.resolve()
    return None


def _count_pitched(parts: list[list[dict]]) -> int:
    return sum(
        1 for pt in parts for b in pt for n in b.get('notes', ())
        if not n.get('rest') and Fraction(n.get('length', 0)) > 0
    )


def _pitch_multiset(parts: list[list[dict]]) -> list[tuple[int, Fraction, int]]:
    items: list[tuple[int, Fraction, int]] = []
    for pt in parts:
        for b_idx, b in enumerate(pt):
            for n in b.get('notes', ()):
                if not n.get('rest') and Fraction(n.get('length', 0)) > 0:
                    items.append((
                        b_idx,
                        Fraction(n['onset']).limit_denominator(192),
                        int(n['midi']),
                    ))
    items.sort()
    return items


def _assert_monophonic_gapfree_parts(parts: list[list[dict]], label: str) -> None:
    """Asserts every sub-voice in every exploded part is strictly monophonic and gap-free."""
    assert parts, f'{label}: empty parts'
    nbars = len(parts[0])
    for p_idx, pt in enumerate(parts):
        assert len(pt) == nbars, f'{label}: part {p_idx} bar count {len(pt)} != {nbars}'

    for b_idx in range(nbars):
        bar_durs_across: set[Fraction] = set()
        for p_idx, pt in enumerate(parts):
            bar = pt[b_idx]
            notes = [n for n in bar.get('notes', ()) if not n.get('rest')]
            rests = [r for r in bar.get('rests', ()) if Fraction(r.get('length', 0)) > 0]
            voices = sorted({1} | {int(n['voice']) for n in notes} | {int(r['voice']) for r in rests})
            for v in voices:
                v_evs = sorted(
                    [(Fraction(n['onset']), Fraction(n['length']), False) for n in notes if int(n['voice']) == v]
                    + [(Fraction(r['onset']), Fraction(r['length']), True) for r in rests if int(r['voice']) == v],
                    key=lambda x: (x[0], x[2]),
                )
                assert v_evs, f'{label}: part {p_idx} bar {b_idx} voice {v} has zero events'
                pos = Fraction(0)
                for on, ln, is_r in v_evs:
                    assert ln > 0, f'{label}: non-positive duration in part {p_idx} bar {b_idx} voice {v}'
                    assert on == pos, (
                        f'{label}: gap or overlap in part {p_idx} bar {b_idx} voice {v}: '
                        f'event at {on} (rest={is_r}) != cursor {pos}'
                    )
                    pos += ln
                bar_durs_across.add(pos)
        assert len(bar_durs_across) == 1, (
            f'{label}: bar {b_idx} mismatched voice/part sums: {sorted(bar_durs_across)}'
        )


def _verify_musicxml_and_abc(
    parts: list[list[dict]],
    names: dict[int, str] | None,
    title: str,
    use_external: bool = True,
    expect_fermatas: int | None = None,
) -> tuple[str, str, dict]:
    xml_str = musicxml(parts, title=title, names=names)
    root = ET.fromstring(xml_str)
    sp_list = root.findall('./part-list/score-part')
    assert len(sp_list) == len(parts), f'{title}: score-part count {len(sp_list)} != {len(parts)}'

    tmp_xml_info = None
    with tempfile.NamedTemporaryFile('w', suffix='.musicxml', encoding='utf-8', delete=False) as tf:
        tf.write(xml_str)
        tmp_path = Path(tf.name)
    try:
        tmp_xml_info = eval_f1.read_musicxml(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    xml_notes_total = sum(len(st) for st in tmp_xml_info['notes'])
    exp_notes_total = _count_pitched(parts)
    assert xml_notes_total == exp_notes_total, (
        f'{title}: MusicXML note count {xml_notes_total} != input {exp_notes_total}'
    )

    if expect_fermatas is not None:
        xml_ferms = root.findall('.//notations/fermata')
        assert len(xml_ferms) == expect_fermatas, (
            f'{title}: XML <fermata/> count {len(xml_ferms)} != {expect_fermatas}'
        )

    if use_external and verovio is not None:
        tk = _get_verovio_tk()
        ok, mei, stderr_txt = _run_verovio_load(tk, xml_str)
        log = tk.getLog().strip()
        assert ok, f'{title}: Verovio failed on MusicXML: {log}\n{stderr_txt}'
        assert log == '', f'{title}: Verovio MusicXML warning/error: {log}'
        assert stderr_txt == '', f'{title}: Verovio MusicXML stderr: {stderr_txt}'
        mei_root = ET.fromstring(mei)
        ns = {'m': 'http://www.music-encoding.org/ns/mei'}
        mei_main = [n for n in mei_root.findall('.//m:note', ns) if n.get('grace') is None]
        assert len(mei_main) == exp_notes_total, (
            f'{title}: Verovio MusicXML MEI note count {len(mei_main)} != {exp_notes_total}'
        )
        if expect_fermatas is not None:
            mei_ferms = mei_root.findall('.//m:fermata', ns)
            assert len(mei_ferms) == expect_fermatas, (
                f'{title}: Verovio MusicXML MEI fermata count {len(mei_ferms)} != {expect_fermatas}'
            )

    if use_external and music21 is not None:
        sc_xml = music21.converter.parseData(xml_str, format='musicxml')
        assert len(sc_xml.parts) == len(parts), (
            f'{title}: music21 MusicXML part count {len(sc_xml.parts)} != {len(parts)}'
        )

    abc_str = to_abc(parts, title=title, names=names)
    strict_m, strict_d = _parts_strict_flags(parts)
    parsed = parse_abc(abc_str, strict_meter=strict_m, strict_note_durs=strict_d)
    assert_roundtrip(parts, parsed, title=title)
    if use_external:
        verify_with_verovio(abc_str, parsed)
        verify_with_music21(abc_str, parsed)
    return xml_str, abc_str, parsed


def test_four_voice_musicxml_and_fermata(use_external: bool = True) -> None:
    """Tests 1-staff 3- & 4-voice MusicXML <backup>, non-consecutive voices (1, 3, 4), and <fermata/>."""
    bar1 = {
        'clef': 'G',
        'key': -1,
        'time': (4, 4, None),
        'repeat_forward': True,
        'graces': [{'onset': Fraction(0), 'voice': 1, 'step': 'E', 'alter': 0, 'octave': 5, 'x': 10.0}],
        'notes': [
            # Voice 1: grace E5 -> F5 half (fermata) -> [F5, D5] half chord (fermata on inner note D5)
            _mk_note(0, 2, 1, 'F', 5, fermata=True, lyrics=[(1, 'Ho', 'begin')]),
            _mk_note(2, 2, 1, 'F', 5, tie_start=True, lyrics=[(1, 'ly', 'end')]),
            _mk_note(2, 2, 1, 'D', 5, fermata=True),
            # Voice 2: C5 quarter -> Bb4 quarter -> A4 half (tied across barline)
            _mk_note(0, 1, 2, 'C', 5),
            _mk_note(1, 1, 2, 'B', 4, alter=-1),
            _mk_note(2, 2, 2, 'A', 4, tie_start=True),
            # Voice 3: A4 half -> G#4 quarter -> A4 quarter
            _mk_note(0, 2, 3, 'A', 4),
            _mk_note(2, 1, 3, 'G', 4, alter=1),
            _mk_note(3, 1, 3, 'A', 4),
            # Voice 4: F4 whole
            _mk_note(0, 4, 4, 'F', 4),
        ],
    }
    # Bar 2 intentionally omits voice 3 and tests non-consecutive voices (1, 2, 4) + rest fermata!
    bar2 = {
        'clef': 'G',
        'key': -1,
        'repeat_backward': True,
        'notes': [
            _mk_note(0, 2, 1, 'F', 5, tie_stop=True),
            _mk_note(0, 2, 2, 'A', 4, tie_stop=True),
            _mk_note(2, 2, 2, 'G', 4, lyrics=[(1, 'Lord', 'single')]),
            _mk_note(0, 4, 4, 'C', 4, fermata=True),
        ],
        'rests': [
            {'onset': Fraction(2), 'length': Fraction(2), 'voice': 1, 'fermata': True},
        ],
    }
    parts = [[bar1, bar2]]
    xml_str, abc_str, _ = _verify_musicxml_and_abc(
        parts, {0: 'Choir'}, 'FourVoiceFermata', use_external=use_external, expect_fermatas=4,
    )
    assert '<voice>3</voice>' in xml_str and '<voice>4</voice>' in xml_str
    assert '%%score (P1V1 P1V2 P1V3 P1V4)' in abc_str
    assert abc_str.count('!fermata!') == 4

    if use_external and music21 is not None:
        sc = music21.converter.parseData(xml_str, format='musicxml')
        m1_voices = {v.id: v for v in sc.parts[0].measure(1).voices}
        assert set(m1_voices) == {'1', '2', '3', '4'}, f'Expected 4 voices in m1, got {set(m1_voices)}'
        m2_voices = {v.id: v for v in sc.parts[0].measure(2).voices}
        assert set(m2_voices) == {'1', '2', '4'}, f'Expected voices 1,2,4 in m2, got {set(m2_voices)}'
        v1_exprs = [
            [type(e).__name__ for e in el.expressions]
            for el in m1_voices['1'].notesAndRests
            if not el.duration.isGrace
        ]
        assert v1_exprs == [['Fermata'], ['Fermata']], f'Expected Fermata on note+chord, got {v1_exprs}'


def test_explode_voices_synthetic(use_external: bool = True) -> None:
    """Tests `explode_voices()` across 2-staff SATB+divisi+Ison, 1-staff 2/3/4-voice, 3-staff, and 4-staff."""
    # 1. 2-staff closed SATB + 3-note & 4-note divisi + Bass whole-note octave + cross-bar divisi ties + Ison
    treble_bars = [
        {
            'clef': 'G', 'key': -1, 'time': (4, 4, None), 'system': 0, 'repeat_forward': True,
            'notes': [
                # Beat 0..2: shared-stem homorhythmic dyad [C5, A4] with lyrics only on C5
                _mk_note(0, 2, 1, 'C', 5, slur_start=True,
                         lyrics=[(1, 'Bless', 'single'), (2, 'Praise', 'single')]),
                _mk_note(0, 2, 1, 'A', 4),
                # Beat 2..4: 3-note S1 + S2 + A divisi (S2 C5 tied across barline!)
                _mk_note(2, 2, 1, 'F', 5, slur_stop=True,
                         lyrics=[(1, 'the', 'single'), (2, 'ye', 'single')]),
                _mk_note(2, 2, 1, 'C', 5, tie_start=True),
                _mk_note(2, 2, 2, 'A', 4),
            ],
        },
        {
            'clef': 'G', 'key': -1, 'system': 0, 'repeat_backward': True,
            'notes': [
                # Beat 0..2: S1 moves E5->F5 while S2 holds tied C5 and Alto divides A1+A2 (4 simultaneous voices!)
                _mk_note(0, 1, 1, 'E', 5, lyrics=[(1, 'Lord,', 'single'), (2, 'God,', 'single')]),
                _mk_note(1, 1, 1, 'F', 5, lyrics=[(1, 'O', 'single'), (2, 'all', 'single')]),
                _mk_note(0, 2, 1, 'C', 5, tie_stop=True),
                _mk_note(0, 2, 2, 'A', 4),
                _mk_note(0, 2, 2, 'F', 4),
                # Beat 2..4: 4-note shared-stem final chord with fermata
                _mk_note(2, 2, 1, 'F', 5, fermata=True,
                         lyrics=[(1, 'soul!', 'single'), (2, 'earth!', 'single')]),
                _mk_note(2, 2, 1, 'C', 5),
                _mk_note(2, 2, 1, 'A', 4),
                _mk_note(2, 2, 1, 'F', 4),
            ],
        },
        {
            # Bar 3: whole-note cadence testing Bass 2+1 whole-note octave [C4(v1), F3(v1), F2(v2)]
            'clef': 'G', 'key': -1, 'system': 1,
            'notes': [
                _mk_note(0, 4, 1, 'A', 4, fermata=True,
                         lyrics=[(1, 'A-men.', 'single'), (2, 'A-men.', 'single')]),
                _mk_note(0, 4, 2, 'F', 4, fermata=True),
            ],
        },
    ]
    bass_bars = [
        {
            'clef': 'F', 'key': -1, 'time': (4, 4, None), 'system': 0, 'repeat_forward': True,
            'notes': [
                # Beat 0..2: shared-stem [F4, F3]
                _mk_note(0, 2, 1, 'F', 4),
                _mk_note(0, 2, 1, 'F', 3),
                # Beat 2..4: Tenor C4 + Bass octave [F3, F2] (F2 tied across barline!)
                _mk_note(2, 2, 1, 'C', 4),
                _mk_note(2, 2, 2, 'F', 3),
                _mk_note(2, 2, 2, 'F', 2, tie_start=True),
            ],
        },
        {
            'clef': 'F', 'key': -1, 'system': 0, 'repeat_backward': True,
            'notes': [
                # Beat 0..2: Tenor C4, Bass I C3, Bass II tied F2 -> moves at beat 2
                _mk_note(0, 2, 1, 'C', 4),
                _mk_note(0, 2, 2, 'C', 3),
                _mk_note(0, 2, 2, 'F', 2, tie_stop=True),
                # Beat 2..4: Tenor C4 + Bass octave [F3, F2] with fermata
                _mk_note(2, 2, 1, 'C', 4, fermata=True),
                _mk_note(2, 2, 2, 'F', 3, fermata=True),
                _mk_note(2, 2, 2, 'F', 2, fermata=True),
            ],
        },
        {
            'clef': 'F', 'key': -1, 'system': 1,
            'notes': [
                # Stemless 3-whole-note chord as produced by staff_columns: [C4(v1), F3(v1), F2(v2)]
                _mk_note(0, 4, 1, 'C', 4, fermata=True),
                _mk_note(0, 4, 1, 'F', 3, fermata=True),
                _mk_note(0, 4, 2, 'F', 2, fermata=True),
            ],
        },
    ]
    ison_bars = [
        {'clef': 'F', 'key': -1, 'system': 0, 'notes': [_mk_note(2, 2, 1, 'F', 3, tie_start=True)]},
        {'clef': 'F', 'key': -1, 'system': 0, 'notes': [_mk_note(0, 4, 1, 'F', 3, tie_stop=True, tie_start=True)]},
        {'clef': 'F', 'key': -1, 'system': 1, 'notes': [_mk_note(0, 4, 1, 'F', 3, tie_stop=True)]},
    ]
    orig_parts = [treble_bars, bass_bars, ison_bars]
    orig_names = {2: 'Ison'}
    snapshot = copy.deepcopy(orig_parts)

    exp_parts, exp_names = explode_voices(orig_parts, orig_names)
    assert orig_parts == snapshot, 'explode_voices() mutated input parts in place!'
    assert exp_names == {0: 'Soprano', 1: 'Alto', 2: 'Tenor', 3: 'Bass', 4: 'Ison'}, f'Bad names: {exp_names}'
    assert _pitch_multiset(exp_parts) == _pitch_multiset(orig_parts), 'Pitch/onset multiset altered by explode_voices!'
    _assert_monophonic_gapfree_parts(exp_parts, '2-staff SATB+divisi+Ison')

    # Verify Soprano II cross-bar tie on C5 (bar 0 -> bar 1) and Bass II cross-bar tie on F2 (bar 0 -> bar 1)
    sop_b0_c5 = [n for n in exp_parts[0][0]['notes'] if n['onset'] == 2 and n['midi'] == 72]
    sop_b1_c5 = [n for n in exp_parts[0][1]['notes'] if n['onset'] == 0 and n['midi'] == 72]
    assert len(sop_b0_c5) == 1 and len(sop_b1_c5) == 1
    assert sop_b0_c5[0]['tie_start'] and sop_b1_c5[0]['tie_stop']
    assert sop_b0_c5[0]['voice'] == sop_b1_c5[0]['voice'] == 2

    bass_b0_f2 = [n for n in exp_parts[3][0]['notes'] if n['onset'] == 2 and n['midi'] == 41]
    bass_b1_f2 = [n for n in exp_parts[3][1]['notes'] if n['onset'] == 0 and n['midi'] == 41]
    assert len(bass_b0_f2) == 1 and len(bass_b1_f2) == 1
    assert bass_b0_f2[0]['tie_start'] and bass_b1_f2[0]['tie_stop']
    assert bass_b0_f2[0]['voice'] == bass_b1_f2[0]['voice'] == 2

    # Verify bar 2 stemless 3-whole-note Bass octave split: Tenor gets ONLY C4, Bass gets F3 (v1) + F2 (v2)
    assert [n['midi'] for n in exp_parts[2][2]['notes']] == [60], f'Tenor bar 2 wrong: {exp_parts[2][2]["notes"]}'
    assert sorted((n['voice'], n['midi']) for n in exp_parts[3][2]['notes']) == [(1, 53), (2, 41)]

    # Verify onset-aligned lyrics propagated to Soprano, Alto, Tenor, Bass, and NOT to Ison
    for vocal_idx in (0, 1, 2, 3):
        lyr_count = sum(1 for b in exp_parts[vocal_idx] for n in b['notes'] if n.get('lyrics'))
        assert lyr_count >= 5, f'Part {exp_names[vocal_idx]} missing propagated lyrics ({lyr_count})'
    assert sum(1 for b in exp_parts[4] for n in b['notes'] if n.get('lyrics') or n.get('lyric')) == 0

    _verify_musicxml_and_abc(exp_parts, exp_names, 'ExplodedSATBIson', use_external=use_external)

    # 2. 1-staff 3-voice and 4-voice divisi explosion
    one_staff_4v = [[{
        'clef': 'G', 'key': 1, 'time': (3, 4, None),
        'notes': [
            _mk_note(0, 3, 1, 'G', 5, lyrics=[(1, 'Tri', 'begin')]),
            _mk_note(0, 3, 2, 'D', 5),
            _mk_note(0, 3, 3, 'B', 4),
            _mk_note(0, 3, 4, 'G', 4),
        ],
    }, {
        'clef': 'G', 'key': 1,
        'notes': [
            _mk_note(0, 3, 1, 'F', 5, alter=1, fermata=True, lyrics=[(1, 'as', 'end')]),
            _mk_note(0, 3, 1, 'D', 5),
            _mk_note(0, 3, 1, 'A', 4),
            _mk_note(0, 3, 1, 'D', 4),
        ],
    }]]
    e4_parts, e4_names = explode_voices(one_staff_4v)
    assert e4_names == {0: 'Voice 1', 1: 'Voice 2', 2: 'Voice 3', 3: 'Voice 4'}
    assert _pitch_multiset(e4_parts) == _pitch_multiset(one_staff_4v)
    _assert_monophonic_gapfree_parts(e4_parts, '1-staff 4-voice')
    _verify_musicxml_and_abc(e4_parts, e4_names, 'Exploded1Staff4V', use_external=use_external)

    # 3. 3-staff (G + G8vb + F) and 4-staff open SATB with Bass divisi
    three_staff = [
        [{'clef': 'G', 'key': 0, 'time': (4, 4, None),
          'notes': [_mk_note(0, 4, 1, 'E', 5, lyrics=[(1, 'All', 'single')]), _mk_note(0, 4, 2, 'C', 5)]}],
        [{'clef': 'G8vb', 'key': 0, 'time': (4, 4, None), 'notes': [_mk_note(0, 4, 1, 'G', 3)]}],
        [{'clef': 'F', 'key': 0, 'time': (4, 4, None),
          'notes': [_mk_note(0, 4, 1, 'C', 3), _mk_note(0, 4, 1, 'C', 2)]}],
    ]
    e3_parts, e3_names = explode_voices(three_staff)
    assert e3_names == {0: 'Soprano', 1: 'Alto', 2: 'Tenor', 3: 'Bass'}
    assert sorted((n['voice'], n['midi']) for n in e3_parts[3][0]['notes']) == [(1, 48), (2, 36)]
    _assert_monophonic_gapfree_parts(e3_parts, '3-staff choral')
    _verify_musicxml_and_abc(e3_parts, e3_names, 'Exploded3Staff', use_external=use_external)

    open_4staff, open_4names = explode_voices(e3_parts, e3_names)
    assert open_4names == {0: 'Soprano', 1: 'Alto', 2: 'Tenor', 3: 'Bass'}
    assert _pitch_multiset(open_4staff) == _pitch_multiset(e3_parts)
    _assert_monophonic_gapfree_parts(open_4staff, '4-staff open SATB')
    _verify_musicxml_and_abc(open_4staff, open_4names, 'Exploded4StaffOpen', use_external=use_external)


def _build_synthetic_satb_divisi_pdf(dest: Path) -> None:
    """Builds a standalone 1-page 2-staff SATB + 3-voice divisi vector PDF (Maestro + Helvetica)."""
    # PDF coords: y=0 at bottom. gap=7pt, font=28pt (advance width 300/1000 * 28 = 8.4pt).
    # Treble staff: lines at y_pdf = 340, 333, 326 (B4), 319 (G4), 312
    # Bass staff:   lines at y_pdf = 220, 213 (F3), 206 (D3), 199, 192
    cmds = ['0.8 w']
    for top_y in (340, 220):
        for k in range(5):
            y = top_y - k * 7
            cmds.append(f'60 {y} m 520 {y} l S')
    cmds.append('1.0 w')
    for bx in (60, 290, 520):
        cmds.append(f'{bx} 192 m {bx} 340 l S')

    # G clef '&' at G4 (319) and F clef '?' at F3 (213)
    cmds.append('BT /F1 28 Tf 1 0 0 1 70 319 Tm (&) Tj ET')
    cmds.append('BT /F1 28 Tf 1 0 0 1 70 213 Tm (?) Tj ET')

    def _note(x: float, y: float, up: bool, half: bool = False, stem: bool = True) -> None:
        hx = 'FA' if half else 'CF'
        cmds.append(f'BT /F1 28 Tf 1 0 0 1 {x:.1f} {y:.1f} Tm <{hx}> Tj ET')
        if stem:
            sx = (x + 8.4) if up else x
            sy0, sy1 = (y, y + 24.5) if up else (y - 24.5, y)
            cmds.append(f'0.9 w {sx:.1f} {sy0:.1f} m {sx:.1f} {sy1:.1f} l S')

    # Bar 1 (4/4): two half-note chords (x=145, x=220)
    # Treble: S=C5(329.5), A=A4(322.5) -> S=D5(333.0), A=B4(326.0)
    _note(145, 329.5, up=True, half=True)
    _note(145, 322.5, up=False, half=True)
    _note(220, 333.0, up=True, half=True)
    _note(220, 326.0, up=False, half=True)
    # Bass: T=A3(220.0), B=F3(213.0) -> T=G3(216.5), B=C3(202.5)
    _note(145, 220.0, up=True, half=True)
    _note(145, 213.0, up=False, half=True)
    _note(220, 216.5, up=True, half=True)
    _note(220, 202.5, up=False, half=True)

    # Bar 2 (4/4): two half-note 3-voice divisi chords (x=345, x=430)
    for nx in (345, 430):
        # Treble S1=F5(340.0) + S2=C5(329.5) on shared up-stem, A=A4(322.5) on down-stem
        _note(nx, 340.0, up=True, half=True, stem=False)
        _note(nx, 329.5, up=True, half=True, stem=False)
        cmds.append(f'0.9 w {nx + 8.4:.1f} 329.5 m {nx + 8.4:.1f} 364.5 l S')
        _note(nx, 322.5, up=False, half=True)
        # Bass T=C4(227.0) on up-stem, B1=F3(213.0) + B2=F2(188.5) octave divisi on shared down-stem
        _note(nx, 227.0, up=True, half=True)
        _note(nx, 213.0, up=False, half=True, stem=False)
        _note(nx, 188.5, up=False, half=True, stem=False)
        cmds.append(f'0.9 w {nx:.1f} 164.0 m {nx:.1f} 213.0 l S')

    # Shared closed-score lyrics printed once between Treble and Bass staves (y=282)
    for lx, word in ((141, 'Lord,'), (216, 'have'), (341, 'mer-'), (428, 'cy.')):
        cmds.append(f'BT /F2 11 Tf 1 0 0 1 {lx} 282 Tm ({word}) Tj ET')

    content = '\n'.join(cmds).encode('latin1')
    w_m = b' '.join([b'300'] * 256)
    w_h = b' '.join([b'500'] * 256)
    fdesc_m = (
        b'<< /Type /FontDescriptor /FontName /Maestro /Flags 32 /FontBBox [0 -200 1000 800] '
        b'/ItalicAngle 0 /Ascent 750 /Descent -200 /CapHeight 700 /StemV 80 >>'
    )
    fdesc_h = (
        b'<< /Type /FontDescriptor /FontName /Helvetica /Flags 32 /FontBBox [0 -200 1000 800] '
        b'/ItalicAngle 0 /Ascent 750 /Descent -200 /CapHeight 700 /StemV 80 >>'
    )
    objs = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        (
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 580 420] '
            b'/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>'
        ),
        (
            b'<< /Type /Font /Subtype /Type1 /BaseFont /Maestro /Encoding /WinAnsiEncoding '
            b'/FirstChar 0 /LastChar 255 /Widths [' + w_m + b'] /FontDescriptor 7 0 R >>'
        ),
        (
            b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding '
            b'/FirstChar 0 /LastChar 255 /Widths [' + w_h + b'] /FontDescriptor 8 0 R >>'
        ),
        b'<< /Length ' + str(len(content)).encode('ascii') + b' >>\nstream\n' + content + b'\nendstream',
        fdesc_m,
        fdesc_h,
    ]
    buf = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(buf))
        buf.extend(f'{idx} 0 obj\n'.encode('ascii') + body + b'\nendobj\n')
    xref_pos = len(buf)
    cnt = len(objs) + 1
    buf.extend(f'xref\n0 {cnt}\n0000000000 65535 f \n'.encode('ascii'))
    for off in offsets[1:]:
        buf.extend(f'{off:010d} 00000 n \n'.encode('ascii'))
    buf.extend(f'trailer\n<< /Size {cnt} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n'.encode('ascii'))
    dest.write_bytes(bytes(buf))


def test_cli_split_voices(use_external: bool = True) -> None:
    """Tests `python -m scorereader {read,hymn,folder} --split-voices --abc`, raster write_page, and default invariance."""
    from scorereader.cli import write_page

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_dir = tmp_dir / 'scores'
        in_dir.mkdir()
        pdf_path = in_dir / 'satb_divisi.pdf'
        _build_synthetic_satb_divisi_pdf(pdf_path)

        # 1. Default without --split-voices must preserve exact 2-staff layout
        def_out = tmp_dir / 'default_hymn'
        proc_def = subprocess.run(
            [sys.executable, '-m', 'scorereader', 'hymn', str(pdf_path), '--out', str(def_out), '--abc'],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        assert proc_def.returncode == 0, f'Default CLI hymn failed:\n{proc_def.stderr}'
        def_summary = json.loads((def_out / 'satb_divisi.hymn.json').read_text(encoding='utf-8'))
        assert def_summary['parts'] == 2, f'Expected 2 parts by default, got {def_summary}'
        def_xml = ET.fromstring((def_out / 'satb_divisi.musicxml').read_text(encoding='utf-8'))
        assert [el.text for el in def_xml.findall('./part-list/score-part/part-name')] == ['Staff 1', 'Staff 2']

        # 2. --split-voices on read, hymn, and folder subprocesses must emit Soprano, Alto, Tenor, Bass + divisi + lyrics
        for cmd, src_arg, out_sub in (
            ('read', str(pdf_path), tmp_dir / 'split_read'),
            ('hymn', str(pdf_path), tmp_dir / 'split_hymn'),
            ('folder', str(in_dir), tmp_dir / 'split_folder'),
        ):
            proc = subprocess.run(
                [sys.executable, '-m', 'scorereader', cmd, src_arg, '--out', str(out_sub), '--split-voices', '--abc'],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            assert proc.returncode == 0, f'CLI {cmd} --split-voices failed:\n{proc.stderr}\n{proc.stdout}'
            base_dir = (out_sub / 'satb_divisi') if cmd == 'folder' else out_sub
            stem = 'satb_divisi-p1' if cmd == 'read' else 'satb_divisi'
            xml_file = base_dir / f'{stem}.musicxml'
            abc_file = base_dir / f'{stem}.abc'
            assert xml_file.is_file() and abc_file.is_file(), f'Missing outputs in {base_dir}'
            s_xml = ET.fromstring(xml_file.read_text(encoding='utf-8'))
            p_names = [el.text for el in s_xml.findall('./part-list/score-part/part-name')]
            assert p_names == ['Soprano', 'Alto', 'Tenor', 'Bass'], f'{cmd}: unexpected part names {p_names}'
            # Every one of the 4 vocal parts must carry propagated lyrics ("Lord, have mer- cy.")
            for p_idx, p_el in enumerate(s_xml.findall('./part')):
                p_lyrs = [t.text for t in p_el.findall('.//lyric/text') if t.text]
                assert len(p_lyrs) == 4, f'{cmd}: part {p_names[p_idx]} lyrics {p_lyrs} != 4 syllables'
            abc_text = abc_file.read_text(encoding='utf-8')
            for expected_name in ('name="Soprano"', 'name="Alto"', 'name="Tenor"', 'name="Bass"'):
                assert expected_name in abc_text, f'{cmd}: missing {expected_name} in ABC:\n{abc_text}'
            assert '(P1V1 P1V2)' in abc_text and '(P4V1 P4V2)' in abc_text, (
                f'{cmd}: expected Soprano & Bass divisi voice groups in ABC:\n{abc_text}'
            )
            parsed = parse_abc(abc_text, strict_meter=False, strict_note_durs=True)
            if use_external:
                verify_with_verovio(abc_text, parsed)
                verify_with_music21(abc_text, parsed)

        # 3. Also verify raster image `write_page(..., split_voices=True, write_abc=True)` export path
        vec_res = read_pdf_page(pdf_path, 1, title='RasterProxy')
        assert vec_res is not None
        raster_proxy = dict(vec_res, layers={'space': 16.0})
        rast_out = tmp_dir / 'split_raster_page'
        rast_out.mkdir()
        write_page(rast_out, 'rast', raster_proxy, write_abc=True, split_voices=True)
        r_xml = ET.fromstring((rast_out / 'rast.musicxml').read_text(encoding='utf-8'))
        assert [el.text for el in r_xml.findall('./part-list/score-part/part-name')] == [
            'Soprano', 'Alto', 'Tenor', 'Bass',
        ]
        r_parsed = parse_abc((rast_out / 'rast.abc').read_text(encoding='utf-8'), strict_meter=False)
        if use_external:
            verify_with_verovio((rast_out / 'rast.abc').read_text(encoding='utf-8'), r_parsed)


def _discover_two_staff_divisi_pdfs(corpus_dir: Path, limit: int) -> list[tuple[Path, list[dict], dict[int, str]]]:
    """Finds real 2-staff closed-score PDFs containing >=3-note divisi chords in `corpus_dir`."""
    inv_file = corpus_dir / 'library_inventory.json'
    if inv_file.is_file():
        inv = json.loads(inv_file.read_text(encoding='utf-8'))
        pdf_paths = [
            corpus_dir / r['rel_path']
            for r in inv.get('files', ())
            if r.get('category') in ('vector_western', 'vector_dual')
        ]
    else:
        pdf_paths = sorted(corpus_dir.rglob('*.pdf'))

    selected: list[tuple[Path, list[dict], dict[int, str]]] = []
    for pdf_p in pdf_paths:
        if len(selected) >= limit:
            break
        if not pdf_p.is_file():
            continue
        p1 = read_pdf_page(pdf_p, 1, title=pdf_p.stem)
        if not p1 or not p1.get('parts'):
            continue
        names1 = p1.get('names') or {}
        non_ison = [i for i in range(len(p1['parts'])) if names1.get(i) != 'Ison']
        if len(non_ison) != 2:
            continue
        # Read up to 4 pages of the hymn to test multi-page join_pages + explode_voices too.
        pages_read = [p1]
        for pno in range(2, 5):
            pn = read_pdf_page(pdf_p, pno, title=f'{pdf_p.stem}-p{pno}')
            if pn is None or not pn.get('parts'):
                break
            nn = pn.get('names') or {}
            ni = [i for i in range(len(pn['parts'])) if nn.get(i) != 'Ison']
            if len(ni) != 2:
                break
            pages_read.append(pn)
        joined_parts, joined_names = join_pages(pages_read) if len(pages_read) > 1 else (p1['parts'], names1)
        has_divisi = False
        for pi in [i for i in range(len(joined_parts)) if (joined_names or {}).get(i) != 'Ison']:
            for b in joined_parts[pi]:
                by_on: dict[Fraction, int] = {}
                for n in b.get('notes', ()):
                    if not n.get('rest') and Fraction(n.get('length', 0)) > 0:
                        on = Fraction(n['onset']).limit_denominator(192)
                        by_on[on] = by_on.get(on, 0) + 1
                if any(cnt >= 3 for cnt in by_on.values()) or any(
                    int(n.get('voice', 1)) >= 3 for n in b.get('notes', ()) if not n.get('rest')
                ):
                    has_divisi = True
                    break
            if has_divisi:
                break
        if has_divisi:
            selected.append((pdf_p, joined_parts, joined_names or {}))
    return selected


def run_archival_divisi_check(limit_per_corpus: int = 12, use_external: bool = True, verbose: bool = False) -> dict:
    """Verifies real 2-staff divisi PDFs from `out/antiochian-music/` and `out/oca-music/`."""
    stats = {'antiochian': 0, 'oca': 0, 'cli_checked': 0}
    corpora = [
        ('antiochian', _resolve_corpus_dir('out/antiochian-music')),
        ('oca', _resolve_corpus_dir('out/oca-music')),
    ]
    for tag, cdir in corpora:
        assert cdir is not None and cdir.is_dir(), f'Could not locate {tag} corpus directory'
        found = _discover_two_staff_divisi_pdfs(cdir, limit=limit_per_corpus)
        assert found, f'No 2-staff divisi PDFs discovered in {cdir}'
        cli_done_for_tag = False
        for pdf_p, j_parts, j_names in found:
            rel = pdf_p.relative_to(cdir)
            exp_parts, exp_names = explode_voices(j_parts, j_names)
            non_ison_names = [nm for idx, nm in sorted(exp_names.items()) if nm != 'Ison']
            assert len(non_ison_names) == 4, f'{rel}: expected 4 vocal parts, got {exp_names}'
            assert _pitch_multiset(exp_parts) == _pitch_multiset(j_parts), (
                f'{rel}: pitch/onset multiset mismatch after explode_voices'
            )
            _assert_monophonic_gapfree_parts(exp_parts, str(rel))
            _verify_musicxml_and_abc(
                exp_parts, exp_names, title=pdf_p.stem, use_external=use_external,
            )
            if not cli_done_for_tag:
                with tempfile.TemporaryDirectory() as td:
                    out_d = Path(td) / 'cli_hymn'
                    proc = subprocess.run(
                        [
                            sys.executable, '-m', 'scorereader', 'hymn', str(pdf_p),
                            '--pages', '1', '--out', str(out_d), '--split-voices', '--abc',
                        ],
                        cwd=str(ROOT), capture_output=True, text=True, check=False,
                    )
                    assert proc.returncode == 0, f'CLI hymn --split-voices failed on {rel}:\n{proc.stderr}'
                    h_json = json.loads((out_d / f'{pdf_p.stem}.hymn.json').read_text(encoding='utf-8'))
                    assert h_json['parts'] >= 4, f'Expected >=4 exploded parts in {h_json}'
                    cli_abc = (out_d / f'{pdf_p.stem}.abc').read_text(encoding='utf-8')
                    cli_parsed = parse_abc(cli_abc, strict_meter=False, strict_note_durs=True)
                    if use_external:
                        verify_with_verovio(cli_abc, cli_parsed)
                        verify_with_music21(cli_abc, cli_parsed)
                cli_done_for_tag = True
                stats['cli_checked'] += 1
            stats[tag] += 1
            if verbose:
                print(f'  PASS [{tag}] {rel} -> {list(exp_names.values())} ({_count_pitched(exp_parts)} notes)')
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='3-/4-voice divisi and --split-voices verifier')
    parser.add_argument('--self-test', action='store_true', help='Run fast (<10s) self-test suite')
    parser.add_argument('--limit', type=int, default=12, help='Max 2-staff divisi PDFs per archival corpus')
    parser.add_argument('--no-external', action='store_true', help='Skip Verovio and music21 validation')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)

    t0 = time.time()
    use_external = not args.no_external
    if use_external:
        assert verovio is not None, 'verovio is required unless --no-external is passed'
        assert music21 is not None, 'music21 is required unless --no-external is passed'

    test_four_voice_musicxml_and_fermata(use_external=use_external)
    print('PASS 3-/4-voice MusicXML <backup> & <fermata/> roundtrip (eval_f1 + parse_abc + Verovio + music21)')

    test_explode_voices_synthetic(use_external=use_external)
    print('PASS explode_voices() synthetic 1/2/3/4-staff divisi, cross-bar ties, lyrics & Ison')

    test_cli_split_voices(use_external=use_external)
    print('PASS CLI --split-voices (read, hymn, folder) + default 2-staff invariance')

    if args.self_test:
        elapsed = time.time() - t0
        print(f'SELF-TEST PASS in {elapsed:.2f}s')
        return 0

    stats = run_archival_divisi_check(
        limit_per_corpus=args.limit, use_external=use_external, verbose=args.verbose,
    )
    elapsed = time.time() - t0
    print(
        f'ARCHIVAL DIVISI PASS: antiochian={stats["antiochian"]}, '
        f'oca={stats["oca"]}, cli_hymns={stats["cli_checked"]} in {elapsed:.2f}s'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
