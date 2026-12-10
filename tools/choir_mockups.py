#!/usr/bin/env python3
"""Realistic Modern English Choir Mockup Suite & Live-Aligned Training Generator.

Generates realistic multi-font Orthodox / modern English choir MusicXML scores
(2-staff SATB hymns with multi-verse lyrics, open-bar chant, 4-staff choral motets,
melody + drone, dense chords & ties vs slurs, multi-meter/repeats/triplets/ledgers),
renders them via Verovio across 5 SMuFL fonts (Leipzig, Bravura, Petaluma, Leland,
Gootville), and applies realistic parish photocopy & scan degradations:

  - heavy_bleed       : thick anisotropic photocopy ink bleed + interior hole closing + specks/pinholes
  - binder_shadow     : dark curved book-binding spine shadow + uneven 2D lighting + streaks + double-strike
  - copy_of_copy      : tilted 2nd-gen photocopy + bleed + threshold crush + gray paper + 3-ring punch holes
  - faint_broken      : washed-out low-contrast toner + broken staff-line dropouts + thin stems/ties
  - skew_and_curl     : flatbed tilt (±1.4°..2.4°) + gentle book-spine page curl + resample blur
  - low_dpi_upscale   : old 165-200 DPI scan upscaled to 300 DPI + mild bleed + threshold crush
  - petaluma_copyist  : handwritten-style Petaluma font + elastic hand-wobble + uneven ink weight
  - heavy_warp_bleed  : elastic hand-wobble + heavy photocopy bleed + uneven lighting

Modes:
  --mode bench    : Run end-to-end Hard Choir Mockup Stress Benchmark (unseen seeds 90000+).
  --mode extract  : Generate diverse degraded choir pages (seeds 10000+), run live ScoreReader
                    detection/layers, and extract exact SVG/MusicXML-aligned NoteNet (4x80x80)
                    and TieNet (4x48x96) training datasets for photocopy/font generalization.

Zero holdout data is ever touched. 100% offline.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import verovio

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.test_verovio_roundtrip import (
    RSVG_CONVERT,
    SMUFL_FONTS,
    _aggregate,
    _attrs,
    _barline,
    _n,
    _r,
    _satb_bar,
    _wrap,
    run_scorereader_on_png,
    score_musicxml_pair,
)
from tools.verovio_synth import _photocopy_bleed_pass, _photocopy_shade_pass

_STEPS = ('C', 'D', 'E', 'F', 'G', 'A', 'B')
_CHOIR_SYLLABLES = (
    'Lord', 'have', 'mer-', 'cy', 'up-', 'on', 'us', 'now',
    'Ho-', 'ly', 'God', 'Might-', 'y', 'Im-', 'mor-', 'tal',
    'Al-', 'le-', 'lu-', 'ia', 'A-', 'men', 'Glo-', 'ry',
    'to', 'the', 'Fa-', 'ther', 'and', 'Son', 'Spir-', 'it',
    'Praise', 'ye', 'name', 'of', 'our', 'King', 'save', 'souls',
    'Christ', 'is', 'ris-', 'en', 'from', 'the', 'dead', 'life',
    'Bless', 'O', 'my', 'soul', 'sing', 'un-', 'to', 'Thee',
)
_VERSE2_SYLLABLES = (
    'Now', 'and', 'ev-', 'er', 'un-', 'to', 'a-', 'ges',
    'Grant', 'this', 'O', 'Lord', 'in', 'Thy', 'great', 'peace',
    'More', 'hon-', 'or-', 'a-', 'ble', 'than', 'Cher-', 'u-',
    'bim', 'with-', 'out', 'com-', 'pare', 'we', 'mag-', 'ni-',
    'fy', 'Thee', 'true', 'The-', 'o-', 'to-', 'kos', 'hear',
)
_DYNAMICS = ('p', 'pp', 'mp', 'mf', 'f', 'ff')

HARD_DEG_MODES = (
    'heavy_bleed',
    'binder_shadow',
    'copy_of_copy',
    'faint_broken',
    'skew_and_curl',
    'low_dpi_upscale',
    'petaluma_copyist',
    'heavy_warp_bleed',
)

# Key signature alteration map (fifths -> set of sharpened/flattened step letters)
_SHARP_ORDER = ('F', 'C', 'G', 'D', 'A', 'E', 'B')
_FLAT_ORDER = ('B', 'E', 'A', 'D', 'G', 'C', 'F')


def _key_alter_map(fifths: int) -> dict[str, int]:
    amap = {s: 0 for s in _STEPS}
    if fifths > 0:
        for s in _SHARP_ORDER[:fifths]:
            amap[s] = 1
    elif fifths < 0:
        for s in _FLAT_ORDER[:-fifths]:
            amap[s] = -1
    return amap


def _step_shift(step: str, octave: int, delta: int) -> tuple[str, int]:
    pos = octave * 7 + _STEPS.index(step) + delta
    return _STEPS[pos % 7], pos // 7


def _diatonic_pool(lo_step: str, lo_oct: int, hi_step: str, hi_oct: int) -> list[tuple[str, int]]:
    p0 = lo_oct * 7 + _STEPS.index(lo_step)
    p1 = hi_oct * 7 + _STEPS.index(hi_step)
    return [(_STEPS[p % 7], p // 7) for p in range(p0, p1 + 1)]


def _walk_melody(
    rng: np.random.Generator,
    pool: list[tuple[str, int]],
    n: int,
    start_idx: int | None = None,
) -> list[tuple[str, int]]:
    idx = int(rng.integers(len(pool) // 3, (2 * len(pool)) // 3)) if start_idx is None else start_idx
    out = []
    for _ in range(n):
        idx = int(np.clip(idx, 0, len(pool) - 1))
        out.append(pool[idx])
        step = int(rng.choice([-2, -1, -1, 0, 0, 1, 1, 2]))
        idx = int(np.clip(idx + step, 0, len(pool) - 1))
    return out


def _n_multi(
    step: str,
    octave: int,
    dur: int,
    ntype: str,
    *,
    alter: int = 0,
    acc: str | None = None,
    dot: bool = False,
    stem: str | None = None,
    voice: int = 1,
    staff: int = 1,
    chord: bool = False,
    beam1: str | None = None,
    beam2: str | None = None,
    tie: str | None = None,
    slur: str | None = None,
    tuplet: str | None = None,
    time_mod: tuple[int, int] | None = None,
    fermata: str | None = None,
    lyrics: list[str] | None = None,
) -> str:
    """Extended MusicXML note builder supporting multi-verse lyrics and fermatas."""
    xml = _n(
        step, octave, dur, ntype,
        alter=alter, acc=acc, dot=dot, stem=stem, voice=voice, staff=staff,
        chord=chord, beam1=beam1, beam2=beam2, tie=tie, slur=slur,
        tuplet=tuplet, time_mod=time_mod, lyric=None,
    )
    extra = []
    if fermata in ('upright', 'inverted'):
        f_tag = f'<fermata type="{fermata}"/>'
        if '</notations>' in xml:
            xml = xml.replace('</notations>', f'{f_tag}</notations>')
        else:
            extra.append(f'<notations>{f_tag}</notations>')
    if lyrics:
        for li, text in enumerate(lyrics, 1):
            if text:
                extra.append(f'<lyric number="{li}"><text>{text}</text></lyric>')
    if extra:
        xml = xml.replace('</note>', ''.join(extra) + '</note>')
    return xml


def _mxml_dynamic(mark: str, staff: int = 1, placement: str = 'below') -> str:
    return (
        f'<direction placement="{placement}"><direction-type>'
        f'<dynamics><{mark}/></dynamics></direction-type><staff>{staff}</staff></direction>'
    )


def _wrap_multi_part(parts_measures: list[list[str]], title: str) -> str:
    plist = []
    pbody = []
    for pi, measures in enumerate(parts_measures, 1):
        plist.append(f'<score-part id="P{pi}"><part-name></part-name></score-part>')
        body = ''.join(f'<measure number="{mi}">{m}</measure>' for mi, m in enumerate(measures, 1))
        pbody.append(f'<part id="P{pi}">{body}</part>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        f'<work><work-title>{title}</work-title></work>'
        f'<part-list>{"".join(plist)}</part-list>'
        f'{"".join(pbody)}'
        '</score-partwise>'
    )


def _acc_for(step: str, base_alt: int, rng: np.random.Generator, prob: float) -> tuple[int, str | None]:
    if rng.random() >= prob:
        return base_alt, None
    choices = []
    if base_alt != 1:
        choices.append((1, 'sharp'))
    if base_alt != -1:
        choices.append((-1, 'flat'))
    if base_alt != 0:
        choices.append((0, 'natural'))
    return choices[int(rng.integers(0, len(choices)))]


# ---------------------------------------------------------------------------
# 6 Realistic Modern English Choir Score Builders
# ---------------------------------------------------------------------------

def build_satb_hymn_dense(rng: np.random.Generator) -> dict[str, Any]:
    """2-staff SATB hymn (12-16 bars) with multi-verse lyrics, dense 2nd/3rd chords, ties, dots, accidentals."""
    fifths = int(rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4]))
    amap = _key_alter_map(fifths)
    meter_pool = [(4, 4, None), (4, 4, 'common'), (3, 4, None), (2, 2, 'cut'), (3, 2, None)]
    mb, mt, msym = meter_pool[int(rng.integers(0, len(meter_pool)))]
    bar_q = int(round(mb * (4 / mt)))  # quarter beats per bar
    bar_dur = bar_q * 4                # divisions=4
    n_verses = int(rng.choice([1, 2, 2, 3]))
    n_bars = 12 if bar_q >= 4 else 16

    s_pool = _diatonic_pool('G', 4, 'G', 5)
    t_pool = _diatonic_pool('C', 4, 'G', 4)
    b_pool = _diatonic_pool('F', 2, 'D', 3)
    s_mel = _walk_melody(rng, s_pool, n_bars * 4)
    t_mel = _walk_melody(rng, t_pool, n_bars * 4)
    b_mel = _walk_melody(rng, b_pool, n_bars * 4)

    measures: list[str] = []
    m_i = 0
    tie_carry_s: tuple[str, int, int] | None = None
    tie_carry_b: tuple[str, int, int] | None = None

    for bi in range(n_bars):
        prefix = ''
        if bi == 0:
            prefix = _attrs(
                divisions=4, fifths=fifths, time_sig=(mb, mt, msym),
                staves=2, clefs=[(1, 'G', 2), (2, 'F', 4)],
            )
        elif bi % 4 == 0:
            prefix = '<print new-system="yes"/>'
        if bi % 4 == 0:
            prefix += _mxml_dynamic(str(rng.choice(_DYNAMICS)), staff=1, placement='below')

        # Build bar rhythms summing exactly to bar_dur
        s_notes, a_notes, t_notes, b_notes = [], [], [], []
        # Track measure-local accidental state per (staff, step, oct) so Verovio & truth stay 100% consistent
        local_alt: dict[tuple[int, str, int], int] = {}

        def _get_pitch_acc(st_i: int, stp: str, octv: int, allow_acc: bool = True) -> tuple[int, str | None]:
            key = (st_i, stp, octv)
            cur = local_alt.get(key, amap[stp])
            if not allow_acc:
                return cur, None
            na, acc_s = _acc_for(stp, cur, rng, 0.14)
            if acc_s is not None:
                local_alt[key] = na
            return na, acc_s

        # Choose rhythm pattern for this bar
        rem = bar_dur
        beat_slots: list[tuple[int, str, bool, bool]] = []  # (dur, type, dot, beam_pair)
        while rem > 0:
            if rem >= 16 and bi == n_bars - 1:
                beat_slots.append((16, 'whole', False, False)); rem -= 16
            elif rem >= 12 and rng.random() < 0.25:
                beat_slots.append((12, 'half', True, False)); rem -= 12
            elif rem >= 8 and rng.random() < 0.35:
                beat_slots.append((8, 'half', False, False)); rem -= 8
            elif rem >= 8 and rng.random() < 0.30:
                # dotted quarter + flagged eighth
                beat_slots.append((6, 'quarter', True, False))
                beat_slots.append((2, 'eighth', False, False))
                rem -= 8
            elif rem >= 4 and rng.random() < 0.35:
                beat_slots.append((2, 'eighth', False, True))
                beat_slots.append((2, 'eighth', False, True))
                rem -= 4
            elif rem >= 4:
                beat_slots.append((4, 'quarter', False, False)); rem -= 4
            else:
                beat_slots.append((rem, 'eighth', False, False)); rem = 0

        # Emit Soprano + Alto on staff 1, Tenor + Bass on staff 2
        j = 0
        while j < len(beat_slots):
            dur, ntype, dot, is_bp = beat_slots[j]
            s_step, s_oct = s_mel[m_i % len(s_mel)]
            t_step, t_oct = t_mel[m_i % len(t_mel)]
            b_step, b_oct = b_mel[m_i % len(b_mel)]
            # Alto sits 2..4 diatonic steps below soprano (including dense 2nds!)
            a_gap = int(rng.choice([-1, -2, -2, -3, -4])) if ntype != 'whole' else int(rng.choice([-2, -3]))
            a_step, a_oct = _step_shift(s_step, s_oct, a_gap)
            # Keep bass cleanly below tenor
            if (b_oct * 7 + _STEPS.index(b_step)) >= (t_oct * 7 + _STEPS.index(t_step)) - 1:
                b_step, b_oct = _step_shift(t_step, t_oct, int(rng.choice([-3, -4, -5])))

            # Multi-verse English syllables on soprano
            lyrs = None
            if ntype != 'eighth' or not is_bp or (j == 0 or not beat_slots[j - 1][3]):
                v1 = str(_CHOIR_SYLLABLES[(bi * 7 + j) % len(_CHOIR_SYLLABLES)])
                lyrs = [v1]
                if n_verses >= 2:
                    lyrs.append(str(_VERSE2_SYLLABLES[(bi * 5 + j) % len(_VERSE2_SYLLABLES)]))
                if n_verses >= 3:
                    lyrs.append(str(_CHOIR_SYLLABLES[(bi * 3 + j + 11) % len(_CHOIR_SYLLABLES)]))

            beam_s = None
            if is_bp and j + 1 < len(beat_slots) and beat_slots[j + 1][3]:
                # Check if start or end of pair
                prev_bp = (j > 0 and beat_slots[j - 1][3] and len(s_notes) > 0 and 'begin' in s_notes[-1])
                beam_s = 'end' if prev_bp else 'begin'
            elif is_bp:
                beam_s = 'end'

            is_last_slot = (j == len(beat_slots) - 1)
            is_first_slot = (j == 0)
            fer_u = 'upright' if (bi == n_bars - 1 and is_last_slot) else None
            fer_d = 'inverted' if (bi == n_bars - 1 and is_last_slot) else None

            # Soprano tie across barline
            s_tie = None
            if is_first_slot and tie_carry_s is not None:
                s_step, s_oct, s_alt = tie_carry_s
                s_acc = None
                s_tie = 'stop'
                tie_carry_s = None
                # Recompute alto below tied soprano
                a_step, a_oct = _step_shift(s_step, s_oct, int(rng.choice([-2, -3])))
            else:
                s_alt, s_acc = _get_pitch_acc(1, s_step, s_oct, allow_acc=(not is_bp))
                if is_last_slot and bi < n_bars - 1 and (bi + 1) % 4 != 0 and ntype in ('quarter', 'half') and rng.random() < 0.30:
                    s_tie = 'start'
                    tie_carry_s = (s_step, s_oct, s_alt)

            b_tie = None
            if is_first_slot and tie_carry_b is not None:
                b_step, b_oct, b_alt = tie_carry_b
                b_acc = None
                b_tie = 'stop'
                tie_carry_b = None
                if (b_oct * 7 + _STEPS.index(b_step)) >= (t_oct * 7 + _STEPS.index(t_step)) - 1:
                    t_step, t_oct = _step_shift(b_step, b_oct, 4)
            else:
                b_alt, b_acc = _get_pitch_acc(2, b_step, b_oct, allow_acc=(not is_bp))
                if is_last_slot and bi < n_bars - 1 and (bi + 1) % 4 != 0 and ntype in ('quarter', 'half') and rng.random() < 0.25:
                    b_tie = 'start'
                    tie_carry_b = (b_step, b_oct, b_alt)

            a_alt, a_acc = _get_pitch_acc(1, a_step, a_oct, allow_acc=(s_acc is None and not is_bp))
            t_alt, t_acc = _get_pitch_acc(2, t_step, t_oct, allow_acc=(b_acc is None and not is_bp))

            st_u = None if ntype == 'whole' else 'up'
            st_d = None if ntype == 'whole' else 'down'

            s_notes.append(_n_multi(s_step, s_oct, dur, ntype, alter=s_alt, acc=s_acc, dot=dot,
                                    stem=st_u, voice=1, staff=1, beam1=beam_s, tie=s_tie,
                                    fermata=fer_u, lyrics=lyrs))
            a_notes.append(_n_multi(a_step, a_oct, dur, ntype, alter=a_alt, acc=a_acc, dot=dot,
                                    stem=st_d, voice=2, staff=1, beam1=beam_s))
            t_notes.append(_n_multi(t_step, t_oct, dur, ntype, alter=t_alt, acc=t_acc, dot=dot,
                                    stem=st_u, voice=5, staff=2, beam1=beam_s))
            b_notes.append(_n_multi(b_step, b_oct, dur, ntype, alter=b_alt, acc=b_acc, dot=dot,
                                    stem=st_d, voice=6, staff=2, beam1=beam_s, tie=b_tie, fermata=fer_d))
            m_i += 1
            j += 1

        measures.append(_satb_bar(s_notes, a_notes, t_notes, b_notes, bar_dur, prefix=prefix))

    return {
        'id': 'satb_hymn_dense',
        'musicxml': _wrap(measures, 'SATB Dense Choir Hymn'),
        'staves': 2,
        'voices_per_staff': [2, 2],
        'features': ['satb', 'multi_verse', 'dense_chords', 'ties', 'dots', 'accidentals'],
    }


def build_open_chant_irregular(rng: np.random.Generator) -> dict[str, Any]:
    """Orthodox open-bar SATB chant: irregular bar lengths, reciting wholes/breves, dotted halves, fermatas."""
    fifths = int(rng.choice([-2, -1, 0, 1, 2]))
    amap = _key_alter_map(fifths)
    s_pool = _diatonic_pool('G', 4, 'D', 5)
    b_pool = _diatonic_pool('G', 2, 'C', 3)
    measures: list[str] = []
    # Irregular chant bar lengths in quarters: 5, 6, 7, 4, 8, 6, 5, 4
    bar_lens_q = [int(x) for x in rng.choice([4, 5, 6, 7, 8], size=9)]
    bar_lens_q[-1] = 4

    for bi, bq in enumerate(bar_lens_q):
        bar_dur = bq * 4
        prefix = ''
        if bi == 0:
            prefix = _attrs(divisions=4, fifths=fifths, time_sig=(4, 4, None),
                            staves=2, clefs=[(1, 'G', 2), (2, 'F', 4)])
        elif bi % 3 == 0:
            prefix = '<print new-system="yes"/>'

        # Fill irregular bar with chant rhythms (whole notes, dotted halves, halves, quarters)
        slots: list[tuple[int, str, bool]] = []
        rem = bar_dur
        while rem > 0:
            if rem >= 16 and rng.random() < 0.45:
                slots.append((16, 'whole', False)); rem -= 16
            elif rem >= 12 and rng.random() < 0.35:
                slots.append((12, 'half', True)); rem -= 12
            elif rem >= 8 and rng.random() < 0.45:
                slots.append((8, 'half', False)); rem -= 8
            elif rem >= 4:
                slots.append((4, 'quarter', False)); rem -= 4
            else:
                slots.append((rem, 'eighth', False)); rem = 0

        s_notes, a_notes, t_notes, b_notes = [], [], [], []
        rec_s = s_pool[int(rng.integers(1, len(s_pool) - 1))]
        rec_b = b_pool[int(rng.integers(0, len(b_pool)))]
        for si, (dur, ntype, dot) in enumerate(slots):
            # Chant mostly hovers around reciting tone then cadences
            delta = 0 if (si < len(slots) - 1 and rng.random() < 0.55) else int(rng.choice([-2, -1, 1]))
            s_st, s_oc = _step_shift(rec_s[0], rec_s[1], delta)
            a_st, a_oc = _step_shift(s_st, s_oc, int(rng.choice([-2, -3])))
            t_st, t_oc = _step_shift(s_st, s_oc, -5)
            b_st, b_oc = _step_shift(rec_b[0], rec_b[1], 0 if si < len(slots) - 1 else int(rng.choice([-1, 0, 1])))
            st_u = None if ntype == 'whole' else 'up'
            st_d = None if ntype == 'whole' else 'down'
            fer_u = 'upright' if (bi == len(bar_lens_q) - 1 and si == len(slots) - 1) else None
            lyr = [str(_CHOIR_SYLLABLES[(bi * 6 + si) % len(_CHOIR_SYLLABLES)])]
            s_notes.append(_n_multi(s_st, s_oc, dur, ntype, alter=amap[s_st], dot=dot, stem=st_u,
                                    voice=1, staff=1, fermata=fer_u, lyrics=lyr))
            a_notes.append(_n_multi(a_st, a_oc, dur, ntype, alter=amap[a_st], dot=dot, stem=st_d,
                                    voice=2, staff=1))
            t_notes.append(_n_multi(t_st, t_oc, dur, ntype, alter=amap[t_st], dot=dot, stem=st_u,
                                    voice=5, staff=2))
            b_notes.append(_n_multi(b_st, b_oc, dur, ntype, alter=amap[b_st], dot=dot, stem=st_d,
                                    voice=6, staff=2))
        measures.append(_satb_bar(s_notes, a_notes, t_notes, b_notes, bar_dur, prefix=prefix))

    return {
        'id': 'open_chant_irregular',
        'musicxml': _wrap(measures, 'Orthodox Open Chant'),
        'staves': 2,
        'voices_per_staff': [2, 2],
        'features': ['satb', 'open_chant', 'whole_notes', 'dots'],
    }


def build_four_staff_motet(rng: np.random.Generator) -> dict[str, Any]:
    """4-staff open-score SATB choral motet (S, A, T G8vb, B) with independent voice rests & ties."""
    fifths = int(rng.choice([-3, -2, -1, 0, 1, 2, 3]))
    amap = _key_alter_map(fifths)
    n_bars = 8
    pools = [
        _diatonic_pool('G', 4, 'G', 5),
        _diatonic_pool('B', 3, 'B', 4),
        _diatonic_pool('E', 3, 'E', 4),
        _diatonic_pool('G', 2, 'C', 3),
    ]
    clefs = [(1, 'G', 2), (1, 'G', 2), (1, 'G', 2, -1), (1, 'F', 4)]
    mels = [_walk_melody(rng, p, n_bars * 4) for p in pools]
    parts_m: list[list[str]] = [[] for _ in range(4)]

    for pi in range(4):
        idx = 0
        for bi in range(n_bars):
            m = []
            if bi == 0:
                m.append(_attrs(divisions=4, fifths=fifths, time_sig=(4, 4, None), staves=1, clefs=[clefs[pi]]))
            elif bi % 4 == 0:
                m.append('<print new-system="yes"/>')

            pat = (bi + pi) % 4
            if pat == 0:
                # quarter rest + 3 quarters (one accidental)
                m.append(_r(4, 'quarter', voice=1, staff=1))
                for k in range(3):
                    st, oc = mels[pi][idx % len(mels[pi])]; idx += 1
                    st_dir = 'down' if (pi == 0 and oc >= 5) else 'up'
                    m.append(_n_multi(st, oc, 4, 'quarter', alter=amap[st], stem=st_dir, voice=1, staff=1,
                                      lyrics=[str(_CHOIR_SYLLABLES[(bi * 4 + k + pi) % len(_CHOIR_SYLLABLES)])]))
            elif pat == 1:
                # dotted half + quarter
                st1, oc1 = mels[pi][idx % len(mels[pi])]; idx += 1
                st2, oc2 = mels[pi][idx % len(mels[pi])]; idx += 1
                m.append(_n_multi(st1, oc1, 12, 'half', alter=amap[st1], dot=True, stem='up', voice=1, staff=1,
                                  lyrics=[str(_CHOIR_SYLLABLES[(bi * 3 + pi) % len(_CHOIR_SYLLABLES)])]))
                m.append(_n_multi(st2, oc2, 4, 'quarter', alter=amap[st2], stem='up', voice=1, staff=1,
                                  lyrics=[str(_CHOIR_SYLLABLES[(bi * 3 + pi + 1) % len(_CHOIR_SYLLABLES)])]))
            elif pat == 2:
                # tied half -> quarter + quarter
                st1, oc1 = mels[pi][idx % len(mels[pi])]; idx += 1
                st2, oc2 = mels[pi][idx % len(mels[pi])]; idx += 1
                m.append(_n_multi(st1, oc1, 8, 'half', alter=amap[st1], stem='up', voice=1, staff=1, tie='start',
                                  lyrics=[str(_CHOIR_SYLLABLES[(bi * 5 + pi) % len(_CHOIR_SYLLABLES)])]))
                m.append(_n_multi(st1, oc1, 4, 'quarter', alter=amap[st1], stem='up', voice=1, staff=1, tie='stop'))
                m.append(_n_multi(st2, oc2, 4, 'quarter', alter=amap[st2], stem='up', voice=1, staff=1))
            else:
                # 2 beamed eighths + quarter + half
                st1, oc1 = mels[pi][idx % len(mels[pi])]; idx += 1
                st2, oc2 = mels[pi][idx % len(mels[pi])]; idx += 1
                st3, oc3 = mels[pi][idx % len(mels[pi])]; idx += 1
                st4, oc4 = mels[pi][idx % len(mels[pi])]; idx += 1
                m.append(_n_multi(st1, oc1, 2, 'eighth', alter=amap[st1], stem='up', voice=1, staff=1, beam1='begin',
                                  lyrics=[str(_CHOIR_SYLLABLES[(bi * 4 + pi) % len(_CHOIR_SYLLABLES)])]))
                m.append(_n_multi(st2, oc2, 2, 'eighth', alter=amap[st2], stem='up', voice=1, staff=1, beam1='end'))
                m.append(_n_multi(st3, oc3, 4, 'quarter', alter=amap[st3], stem='up', voice=1, staff=1))
                m.append(_n_multi(st4, oc4, 8, 'half', alter=amap[st4], stem='up', voice=1, staff=1))
            parts_m[pi].append(''.join(m))

    return {
        'id': 'four_staff_motet',
        'musicxml': _wrap_multi_part(parts_m, 'Four-Staff Choral Motet'),
        'staves': 4,
        'voices_per_staff': [1, 1, 1, 1],
        'features': ['four_staff', 'clef_g8vb', 'rests', 'ties', 'beamed_8th'],
    }


def build_melody_ison_ornament(rng: np.random.Generator) -> dict[str, Any]:
    """2-staff Byzantine/Antiochian style melody + sustained ison drone with 16ths, triplets, dots, ties."""
    fifths = int(rng.choice([-2, -1, 0, 1, 2]))
    amap = _key_alter_map(fifths)
    drone_choices = [('D', 3), ('F', 3), ('G', 3), ('A', 3), ('C', 3)]
    d_st, d_oc = drone_choices[int(rng.integers(0, len(drone_choices)))]
    s_pool = _diatonic_pool('E', 4, 'F', 5)
    mel = _walk_melody(rng, s_pool, 80)
    measures: list[str] = []
    mi = 0
    n_bars = 12
    for bi in range(n_bars):
        m = []
        if bi == 0:
            m.append(_attrs(divisions=12, fifths=fifths, time_sig=(4, 4, None),
                            staves=2, clefs=[(1, 'G', 2), (2, 'F', 4)]))
        elif bi % 4 == 0:
            m.append('<print new-system="yes"/>')

        pat = bi % 4
        if pat == 0:
            # Dotted 8th + 16th hook + quarter + half
            s1, o1 = mel[mi]; mi += 1
            s2, o2 = _step_shift(s1, o1, 1)
            s3, o3 = mel[mi]; mi += 1
            s4, o4 = mel[mi]; mi += 1
            m.append(_n_multi(s1, o1, 9, 'eighth', alter=amap[s1], dot=True, stem='up', voice=1, staff=1, beam1='begin',
                              lyrics=[str(_CHOIR_SYLLABLES[(bi * 4) % len(_CHOIR_SYLLABLES)])]))
            m.append(_n_multi(s2, o2, 3, '16th', alter=amap[s2], stem='up', voice=1, staff=1, beam1='end', beam2='backward hook'))
            m.append(_n_multi(s3, o3, 12, 'quarter', alter=amap[s3], stem='up', voice=1, staff=1,
                              lyrics=[str(_CHOIR_SYLLABLES[(bi * 4 + 1) % len(_CHOIR_SYLLABLES)])]))
            m.append(_n_multi(s4, o4, 24, 'half', alter=amap[s4], stem='up', voice=1, staff=1,
                              lyrics=[str(_CHOIR_SYLLABLES[(bi * 4 + 2) % len(_CHOIR_SYLLABLES)])]))
        elif pat == 1:
            # 8th triplet + quarter + 2 beamed eighths + quarter
            s0, o0 = mel[mi]; mi += 1
            for k in range(3):
                sk, ok = _step_shift(s0, o0, k - 1)
                bm = 'begin' if k == 0 else ('end' if k == 2 else 'continue')
                tp = 'start' if k == 0 else ('stop' if k == 2 else None)
                m.append(_n_multi(sk, ok, 4, 'eighth', alter=amap[sk], stem='up', voice=1, staff=1,
                                  beam1=bm, tuplet=tp, time_mod=(3, 2),
                                  lyrics=[str(_CHOIR_SYLLABLES[(bi * 4) % len(_CHOIR_SYLLABLES)])] if k == 0 else None))
            s2, o2 = mel[mi]; mi += 1
            s3, o3 = mel[mi]; mi += 1
            s4, o4 = _step_shift(s3, o3, -1)
            s5, o5 = mel[mi]; mi += 1
            m.append(_n_multi(s2, o2, 12, 'quarter', alter=amap[s2], stem='up', voice=1, staff=1))
            m.append(_n_multi(s3, o3, 6, 'eighth', alter=amap[s3], stem='up', voice=1, staff=1, beam1='begin'))
            m.append(_n_multi(s4, o4, 6, 'eighth', alter=amap[s4], stem='up', voice=1, staff=1, beam1='end'))
            m.append(_n_multi(s5, o5, 12, 'quarter', alter=amap[s5], stem='up', voice=1, staff=1))
        elif pat == 2:
            # 4 beamed 16ths + dotted quarter + flagged 8th + quarter
            s0, o0 = mel[mi]; mi += 1
            for k in range(4):
                sk, ok = _step_shift(s0, o0, k % 2)
                bm = 'begin' if k == 0 else ('end' if k == 3 else 'continue')
                m.append(_n_multi(sk, ok, 3, '16th', alter=amap[sk], stem='up', voice=1, staff=1, beam1=bm, beam2=bm))
            s1, o1 = mel[mi]; mi += 1
            s2, o2 = mel[mi]; mi += 1
            s3, o3 = mel[mi]; mi += 1
            m.append(_n_multi(s1, o1, 18, 'quarter', alter=amap[s1], dot=True, stem='up', voice=1, staff=1,
                              lyrics=[str(_CHOIR_SYLLABLES[(bi * 3 + 1) % len(_CHOIR_SYLLABLES)])]))
            m.append(_n_multi(s2, o2, 6, 'eighth', alter=amap[s2], stem='up', voice=1, staff=1))
            m.append(_n_multi(s3, o3, 12, 'quarter', alter=amap[s3], stem='up', voice=1, staff=1))
        else:
            # Quarter + tied half-quarter + quarter
            s1, o1 = mel[mi]; mi += 1
            s2, o2 = mel[mi]; mi += 1
            m.append(_n_multi(s1, o1, 12, 'quarter', alter=amap[s1], stem='up', voice=1, staff=1))
            m.append(_n_multi(s2, o2, 24, 'half', alter=amap[s2], stem='up', voice=1, staff=1, tie='start'))
            m.append(_n_multi(s2, o2, 12, 'quarter', alter=amap[s2], stem='up', voice=1, staff=1, tie='stop'))

        # Staff 2: sustained ison whole note tied across pairs of measures
        m.append('<backup><duration>48</duration></backup>')
        d_tie = 'start' if (bi % 2 == 0 and bi < n_bars - 1) else ('stop' if bi % 2 == 1 else None)
        m.append(_n_multi(d_st, d_oc, 48, 'whole', alter=amap[d_st], voice=5, staff=2, tie=d_tie))
        measures.append(''.join(m))

    return {
        'id': 'melody_ison_ornament',
        'musicxml': _wrap(measures, 'Melody and Ison Chant'),
        'staves': 2,
        'voices_per_staff': [1, 1],
        'features': ['chant_ison', 'beamed_16th', 'triplets', 'dots', 'ties'],
    }


def build_chords_ties_slurs_stress(rng: np.random.Generator) -> dict[str, Any]:
    """Dense tie vs non-tie vs slur, hollow half vs whole, 2nd-interval chords, and chord accidentals."""
    fifths = int(rng.choice([-3, -1, 0, 1, 2]))
    amap = _key_alter_map(fifths)
    s_pool = _diatonic_pool('G', 4, 'F', 5)
    b_pool = _diatonic_pool('G', 2, 'D', 3)
    measures: list[str] = []
    n_bars = 12

    for bi in range(n_bars):
        prefix = ''
        if bi == 0:
            prefix = _attrs(divisions=4, fifths=fifths, time_sig=(4, 4, None),
                            staves=2, clefs=[(1, 'G', 2), (2, 'F', 4)])
        elif bi % 4 == 0:
            prefix = '<print new-system="yes"/>'

        s_notes, a_notes, t_notes, b_notes = [], [], [], []
        mode = bi % 4
        s0, o0 = s_pool[int(rng.integers(2, len(s_pool) - 2))]
        b0, bo0 = b_pool[int(rng.integers(1, len(b_pool) - 1))]

        if mode == 0:
            # Same-pitch TIED notes vs same-pitch UNTIED repeated notes side-by-side!
            a0, ao0 = _step_shift(s0, o0, -2)
            t0, to0 = _step_shift(b0, bo0, 4)
            # Tied quarter -> quarter, then UNTIED repeated quarter -> quarter
            s_notes.append(_n_multi(s0, o0, 4, 'quarter', alter=amap[s0], stem='up', voice=1, staff=1, tie='start',
                                    lyrics=[str(_CHOIR_SYLLABLES[bi % len(_CHOIR_SYLLABLES)])]))
            s_notes.append(_n_multi(s0, o0, 4, 'quarter', alter=amap[s0], stem='up', voice=1, staff=1, tie='stop'))
            s1, o1 = _step_shift(s0, o0, 1)
            s_notes.append(_n_multi(s1, o1, 4, 'quarter', alter=amap[s1], stem='up', voice=1, staff=1,
                                    lyrics=[str(_CHOIR_SYLLABLES[(bi + 1) % len(_CHOIR_SYLLABLES)])]))
            s_notes.append(_n_multi(s1, o1, 4, 'quarter', alter=amap[s1], stem='up', voice=1, staff=1,
                                    lyrics=[str(_CHOIR_SYLLABLES[(bi + 2) % len(_CHOIR_SYLLABLES)])]))

            a_notes.append(_n_multi(a0, ao0, 8, 'half', alter=amap[a0], stem='down', voice=2, staff=1, tie='start'))
            a_notes.append(_n_multi(a0, ao0, 8, 'half', alter=amap[a0], stem='down', voice=2, staff=1, tie='stop'))

            t_notes.append(_n_multi(t0, to0, 8, 'half', alter=amap[t0], stem='up', voice=5, staff=2))
            t_notes.append(_n_multi(t0, to0, 8, 'half', alter=amap[t0], stem='up', voice=5, staff=2))
            b_notes.append(_n_multi(b0, bo0, 4, 'quarter', alter=amap[b0], stem='down', voice=6, staff=2, tie='start'))
            b_notes.append(_n_multi(b0, bo0, 12, 'half', alter=amap[b0], dot=True, stem='down', voice=6, staff=2, tie='stop'))
        elif mode == 1:
            # Dense 2nd-interval & 3rd-interval chords (filled & hollow!)
            for k in range(2):
                sk, ok = _step_shift(s0, o0, k)
                ak, aok = _step_shift(sk, ok, -1)  # 2nd interval!
                tk, tok = _step_shift(b0, bo0, 3 + k)
                bk, bok = _step_shift(tk, tok, -1)  # 2nd interval on bass staff!
                ntype = 'half' if k == 0 else 'quarter'
                dur = 8 if k == 0 else 4
                s_notes.append(_n_multi(sk, ok, dur, ntype, alter=amap[sk], stem='up', voice=1, staff=1))
                a_notes.append(_n_multi(ak, aok, dur, ntype, alter=amap[ak], stem='down', voice=2, staff=1))
                t_notes.append(_n_multi(tk, tok, dur, ntype, alter=amap[tk], stem='up', voice=5, staff=2))
                b_notes.append(_n_multi(bk, bok, dur, ntype, alter=amap[bk], stem='down', voice=6, staff=2))
            # Finish bar with quarter
            s_notes.append(_n_multi(s0, o0, 4, 'quarter', alter=amap[s0], stem='up', voice=1, staff=1))
            a2, ao2 = _step_shift(s0, o0, -2)
            a_notes.append(_n_multi(a2, ao2, 4, 'quarter', alter=amap[a2], stem='down', voice=2, staff=1))
            t2, to2 = _step_shift(b0, bo0, 4)
            t_notes.append(_n_multi(t2, to2, 4, 'quarter', alter=amap[t2], stem='up', voice=5, staff=2))
            b_notes.append(_n_multi(b0, bo0, 4, 'quarter', alter=amap[b0], stem='down', voice=6, staff=2))
        elif mode == 2:
            # Whole notes in one voice vs moving halves/quarters in other voice + slurs
            s_notes.append(_n_multi(s0, o0, 16, 'whole', alter=amap[s0], voice=1, staff=1))
            for k in range(4):
                ak, aok = _step_shift(s0, o0, -3 - (k % 2))
                sl = 'start' if k == 0 else ('stop' if k == 1 else None)
                a_notes.append(_n_multi(ak, aok, 4, 'quarter', alter=amap[ak], stem='down', voice=2, staff=1, slur=sl))
            for k in range(2):
                tk, tok = _step_shift(b0, bo0, 4 + k)
                t_notes.append(_n_multi(tk, tok, 8, 'half', alter=amap[tk], stem='up', voice=5, staff=2))
            b_notes.append(_n_multi(b0, bo0, 16, 'whole', alter=amap[b0], voice=6, staff=2))
        else:
            # Dotted halves, dotted quarters, and explicit sharp/flat/natural accidentals
            s_alt, s_acc = _acc_for(s0, amap[s0], rng, 0.90)
            a0, ao0 = _step_shift(s0, o0, -3)
            t0, to0 = _step_shift(b0, bo0, 5)
            b_alt, b_acc = _acc_for(b0, amap[b0], rng, 0.90)
            s_notes.append(_n_multi(s0, o0, 12, 'half', alter=s_alt, acc=s_acc, dot=True, stem='up', voice=1, staff=1))
            s2, o2 = _step_shift(s0, o0, 1)
            s_notes.append(_n_multi(s2, o2, 4, 'quarter', alter=amap[s2], stem='up', voice=1, staff=1))
            a_notes.append(_n_multi(a0, ao0, 6, 'quarter', alter=amap[a0], dot=True, stem='down', voice=2, staff=1))
            a2, ao2 = _step_shift(a0, ao0, 1)
            a_notes.append(_n_multi(a2, ao2, 2, 'eighth', alter=amap[a2], stem='down', voice=2, staff=1))
            a_notes.append(_n_multi(a0, ao0, 8, 'half', alter=amap[a0], stem='down', voice=2, staff=1))
            t_notes.append(_n_multi(t0, to0, 12, 'half', alter=amap[t0], dot=True, stem='up', voice=5, staff=2))
            t_notes.append(_n_multi(t0, to0, 4, 'quarter', alter=amap[t0], stem='up', voice=5, staff=2))
            b_notes.append(_n_multi(b0, bo0, 12, 'half', alter=b_alt, acc=b_acc, dot=True, stem='down', voice=6, staff=2))
            b_notes.append(_n_multi(b0, bo0, 4, 'quarter', alter=b_alt, stem='down', voice=6, staff=2))

        measures.append(_satb_bar(s_notes, a_notes, t_notes, b_notes, 16, prefix=prefix))

    return {
        'id': 'chords_ties_slurs_stress',
        'musicxml': _wrap(measures, 'Dense Chords and Ties Stress'),
        'staves': 2,
        'voices_per_staff': [2, 2],
        'features': ['satb', 'ties', 'slurs', 'dense_chords', 'whole_notes', 'accidentals'],
    }


def build_meters_rests_repeats_ledgers(rng: np.random.Generator) -> dict[str, Any]:
    """Mid-piece meter changes, repeat barlines, stacked rests, high/low ledger lines."""
    fifths = int(rng.choice([-2, -1, 0, 1, 2]))
    amap = _key_alter_map(fifths)
    measures: list[str] = []

    # 3 systems x 3 bars: Sys1=4/4 (repeat), Sys2=3/4 (stacked rests & ledgers), Sys3=6/8 (compound beams)
    # System 1: 4/4 with forward/backward repeat
    for bi in range(3):
        prefix = ''
        if bi == 0:
            prefix = _attrs(divisions=4, fifths=fifths, time_sig=(4, 4, None),
                            staves=2, clefs=[(1, 'G', 2), (2, 'F', 4)])
            prefix += _barline('left', bar_style='heavy-light', repeat='forward')
        s_n = [
            _n_multi('A', 5, 4, 'quarter', alter=amap['A'], stem='down', voice=1, staff=1),
            _n_multi('G', 5, 4, 'quarter', alter=amap['G'], stem='down', voice=1, staff=1),
            _n_multi('F', 5, 8, 'half', alter=amap['F'], stem='down', voice=1, staff=1),
        ]
        b_n = [
            _n_multi('D', 2, 8, 'half', alter=amap['D'], stem='up', voice=5, staff=2),
            _n_multi('E', 2, 4, 'quarter', alter=amap['E'], stem='up', voice=5, staff=2),
            _n_multi('F', 2, 4, 'quarter', alter=amap['F'], stem='up', voice=5, staff=2),
        ]
        suffix = _barline('right', bar_style='light-heavy', repeat='backward') if bi == 2 else ''
        measures.append(prefix + ''.join(s_n) + '<backup><duration>16</duration></backup>' + ''.join(b_n) + suffix)

    # System 2: 3/4 with rests (quarter, 8th, half) + high/low ledger chords
    for bi in range(3):
        prefix = ''
        if bi == 0:
            prefix = '<print new-system="yes"/>' + _attrs(time_sig=(3, 4, None))
        if bi == 0:
            s_n = [_r(4, 'quarter', voice=1, staff=1),
                   _n_multi('C', 5, 4, 'quarter', alter=amap['C'], stem='down', voice=1, staff=1),
                   _n_multi('B', 4, 4, 'quarter', alter=amap['B'], stem='down', voice=1, staff=1)]
            b_n = [_n_multi('G', 3, 8, 'half', alter=amap['G'], stem='down', voice=5, staff=2),
                   _r(4, 'quarter', voice=5, staff=2)]
        elif bi == 1:
            s_n = [_n_multi('A', 4, 4, 'quarter', alter=amap['A'], stem='up', voice=1, staff=1),
                   _r(2, 'eighth', voice=1, staff=1),
                   _n_multi('B', 4, 2, 'eighth', alter=amap['B'], stem='up', voice=1, staff=1),
                   _n_multi('C', 5, 4, 'quarter', alter=amap['C'], stem='down', voice=1, staff=1)]
            b_n = [_r(8, 'half', voice=5, staff=2),
                   _n_multi('C', 3, 4, 'quarter', alter=amap['C'], stem='up', voice=5, staff=2)]
        else:
            s_n = [_n_multi('B', 5, 4, 'quarter', alter=amap['B'], stem='down', voice=1, staff=1),
                   _n_multi('A', 5, 8, 'half', alter=amap['A'], stem='down', voice=1, staff=1)]
            b_n = [_n_multi('C', 2, 12, 'half', alter=amap['C'], dot=True, stem='up', voice=5, staff=2)]
        measures.append(prefix + ''.join(s_n) + '<backup><duration>12</duration></backup>' + ''.join(b_n))

    # System 3: 6/8 with beamed eighth triples and dotted quarters
    for bi in range(3):
        prefix = ''
        if bi == 0:
            prefix = '<print new-system="yes"/>' + _attrs(time_sig=(6, 8, None))
        s_n = [
            _n_multi('G', 4, 2, 'eighth', alter=amap['G'], stem='up', voice=1, staff=1, beam1='begin'),
            _n_multi('A', 4, 2, 'eighth', alter=amap['A'], stem='up', voice=1, staff=1, beam1='continue'),
            _n_multi('B', 4, 2, 'eighth', alter=amap['B'], stem='up', voice=1, staff=1, beam1='end'),
            _n_multi('C', 5, 6, 'quarter', alter=amap['C'], dot=True, stem='down', voice=1, staff=1),
        ]
        b_n = [
            _n_multi('G', 3, 6, 'quarter', alter=amap['G'], dot=True, stem='down', voice=5, staff=2),
            _n_multi('C', 3, 6, 'quarter', alter=amap['C'], dot=True, stem='up', voice=5, staff=2),
        ]
        measures.append(prefix + ''.join(s_n) + '<backup><duration>12</duration></backup>' + ''.join(b_n))

    return {
        'id': 'meters_rests_repeats_ledgers',
        'musicxml': _wrap(measures, 'Meters Rests Repeats Ledgers'),
        'staves': 2,
        'voices_per_staff': [1, 1],
        'features': ['mid_meter_change', 'repeats', 'rests', 'ledger_lines', 'meter_6_8'],
    }


CHOIR_BUILDERS = (
    ('satb_hymn_dense', build_satb_hymn_dense),
    ('open_chant_irregular', build_open_chant_irregular),
    ('four_staff_motet', build_four_staff_motet),
    ('melody_ison_ornament', build_melody_ison_ornament),
    ('chords_ties_slurs_stress', build_chords_ties_slurs_stress),
    ('meters_rests_repeats_ledgers', build_meters_rests_repeats_ledgers),
)


# ---------------------------------------------------------------------------
# Realistic Parish Photocopy & Scan Degradation Engine
# ---------------------------------------------------------------------------

def _add_binder_shadow(out: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Adds a realistic dark book-binding spine shadow on left or right page margin."""
    h, w = out.shape
    side = 'left' if rng.random() < 0.70 else 'right'
    shadow_w = int(rng.uniform(0.045, 0.095) * w)
    xs = np.arange(shadow_w, dtype=np.float32) / max(1.0, float(shadow_w))
    # Steep exponential darkness near spine edge
    strength = float(rng.uniform(95.0, 175.0))
    prof = strength * np.exp(-3.4 * xs)
    # Slight vertical modulation (curved book page)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    vmod = 1.0 + float(rng.uniform(0.05, 0.18)) * (ys ** 2)
    band = vmod[:, None] * prof[None, :]
    if side == 'left':
        out[:, :shadow_w] = np.clip(out[:, :shadow_w] - band, 0.0, 255.0)
        # Occasional narrow dark binder edge strip (3-8 px)
        if rng.random() < 0.65:
            ew = int(rng.integers(3, 9))
            out[:, :ew] = np.minimum(out[:, :ew], float(rng.uniform(15.0, 55.0)))
    else:
        band = band[:, ::-1]
        out[:, w - shadow_w:] = np.clip(out[:, w - shadow_w:] - band, 0.0, 255.0)
        if rng.random() < 0.65:
            ew = int(rng.integers(3, 9))
            out[:, w - ew:] = np.minimum(out[:, w - ew:], float(rng.uniform(15.0, 55.0)))
    return out


def _add_punch_holes(out: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Adds 3-ring choir binder dark punch circles along the left margin."""
    h, w = out.shape
    rad = int(round(w * rng.uniform(0.012, 0.017)))
    cx = int(round(w * rng.uniform(0.020, 0.036)))
    for frac_y in (0.16, 0.50, 0.84):
        cy = int(round(h * (frac_y + rng.uniform(-0.015, 0.015))))
        cv2.circle(out, (cx, cy), rad, float(rng.uniform(12.0, 50.0)), -1)
    return out


def _elastic_warp_only(grey: np.ndarray, rng: np.random.Generator, amp_scale: float = 1.0) -> np.ndarray:
    """Applies smooth low-frequency page warp + subtle hand-wobble."""
    h, w = grey.shape
    sp = max(12.0, w / 115.0)
    ax = float(rng.uniform(0.08, 0.18) * sp * amp_scale)
    ay = float(rng.uniform(0.06, 0.14) * sp * amp_scale)

    def _gf(gh: int, gw: int, mx: float, my: float) -> tuple[np.ndarray, np.ndarray]:
        gx = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        gy = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        gx[[0, -1], :] = 0.0; gx[:, [0, -1]] = 0.0
        gy[[0, -1], :] = 0.0; gy[:, [0, -1]] = 0.0
        fx = cv2.resize(gx, (w, h), interpolation=cv2.INTER_CUBIC)
        fy = cv2.resize(gy, (w, h), interpolation=cv2.INTER_CUBIC)
        fx *= mx / max(1e-3, float(np.abs(fx).max()))
        fy *= my / max(1e-3, float(np.abs(fy).max()))
        return fx, fy

    dx, dy = _gf(8, 12, ax, ay)
    fdx, fdy = _gf(26, 34, 0.045 * sp * amp_scale, 0.045 * sp * amp_scale)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = np.clip(xx - (dx + fdx), 0.0, w - 1.0)
    map_y = np.clip(yy - (dy + fdy), 0.0, h - 1.0)
    return cv2.remap(grey, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=255)


def _apply_curl_and_skew(grey: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Applies flatbed scan skew (±1.3°..2.3°) plus gentle book-spine vertical arch curl."""
    h, w = grey.shape
    # Gentle arch curl across x (strongest near one margin)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(1.0, float(w - 1))
    curl_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 16.0))
    if rng.random() < 0.5:
        dy = curl_amp * ((1.0 - xn) ** 2.5)
    else:
        dy = curl_amp * (xn ** 2.5)
    curled = cv2.remap(grey, xx, np.clip(yy - dy, 0.0, h - 1.0),
                       interpolation=cv2.INTER_CUBIC, borderValue=255)
    ang = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 2.2))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    return cv2.warpAffine(curled, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def apply_hard_choir_degradation(grey: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Applies one of 8 realistic parish photocopy/scan degradations to a full rendered choir page."""
    h, w = grey.shape
    out = grey.astype(np.float32)

    if mode == 'heavy_bleed':
        out = _photocopy_bleed_pass(out, rng)
    elif mode == 'binder_shadow':
        out = _photocopy_shade_pass(out, rng)
        out = _add_binder_shadow(out, rng)
    elif mode == 'copy_of_copy':
        # Slight tilt + heavy bleed + uneven paper + 3-ring binder holes
        ang = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.8))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255.0)
        out = _photocopy_bleed_pass(out, rng)
        # Gray copier paper cast + subtle streaks
        paper_cast = float(rng.uniform(210.0, 238.0))
        out = np.clip(out * (paper_cast / 255.0), 0.0, 255.0)
        out = _add_punch_holes(out, rng)
    elif mode == 'faint_broken':
        # Thin/faded ink + broken horizontal dropouts (faint photocopy)
        if rng.random() < 0.70:
            out = cv2.dilate(out, np.ones((2, 2), np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.45, 0.90)))
        dark = float(rng.uniform(55.0, 108.0))
        paper = float(rng.uniform(232.0, 252.0))
        out = dark + (out / 255.0) * (paper - dark)
        # Punch small faint horizontal dropouts across the page
        for _ in range(int(rng.integers(55, 110))):
            ry = int(rng.integers(2, max(3, h - 3)))
            rx = int(rng.integers(0, max(1, w - 50)))
            seg = int(rng.integers(12, 48))
            out[ry - 1:ry + 2, rx:min(w, rx + seg)] = np.maximum(
                out[ry - 1:ry + 2, rx:min(w, rx + seg)],
                float(rng.uniform(175.0, 240.0)),
            )
    elif mode == 'skew_and_curl':
        warped = _apply_curl_and_skew(grey, rng)
        out = warped.astype(np.float32)
        if rng.random() < 0.50:
            out = cv2.erode(out, np.ones((2, 2), np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.45, 0.85)))
        out = _add_binder_shadow(out, rng) if rng.random() < 0.45 else out
    elif mode == 'low_dpi_upscale':
        # Downscale to 170-210 DPI then upscale back to 300 DPI + copier threshold crunch
        sc = float(rng.uniform(0.60, 0.74))
        small = cv2.resize(grey, (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
                           interpolation=cv2.INTER_AREA)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        gain = float(rng.uniform(1.6, 2.8))
        mid = float(rng.uniform(128.0, 155.0))
        out = np.clip(127.5 + gain * (up - mid), 0.0, 255.0)
        out = cv2.GaussianBlur(out, (0, 0), 0.45)
    elif mode == 'petaluma_copyist':
        warped = _elastic_warp_only(grey, rng, amp_scale=0.95)
        out = warped.astype(np.float32)
        if rng.random() < 0.55:
            out = cv2.erode(out, np.ones((2, 2), np.uint8))
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.35, 0.75)))
        dark = float(rng.uniform(18.0, 62.0))
        paper = float(rng.uniform(228.0, 252.0))
        out = dark + (out / 255.0) * (paper - dark)
    elif mode == 'heavy_warp_bleed':
        warped = _elastic_warp_only(grey, rng, amp_scale=1.10)
        out = _photocopy_bleed_pass(warped.astype(np.float32), rng)
        if rng.random() < 0.50:
            out = _add_binder_shadow(out, rng)
    else:
        return grey.copy()

    noise = rng.normal(0.0, float(rng.uniform(2.0, 6.5)), out.shape)
    return np.clip(out + noise, 0.0, 255.0).astype(np.uint8)


def render_choir_mxml(
    musicxml_text: str,
    font_name: str,
    rng: np.random.Generator,
    thick_bias: bool = False,
) -> tuple[np.ndarray, str]:
    """Renders MusicXML to 300-DPI grayscale page and returns (grey, svg_text)."""
    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit()
    scale_opt = int(rng.integers(38, 45))
    staff_w = round(float(rng.uniform(0.16, 0.25) if thick_bias else rng.uniform(0.11, 0.20)), 3)
    tk.setOptions({
        'font': font_name,
        'scale': scale_opt,
        'pageWidth': 2100,
        'pageHeight': 2970,
        'adjustPageHeight': True,
        'footer': 'none',
        'header': 'none',
        'staffLineWidth': staff_w,
        'stemWidth': round(float(rng.uniform(0.10, 0.16)), 3),
        'spacingStaff': int(rng.integers(8, 14)),
        'svgViewBox': True,
        'svgBoundingBoxes': True,
    })
    tk.loadData(musicxml_text)
    svg = tk.renderToSVG(1)
    width_px = int(rng.choice([2240, 2380, 2480, 2600]))
    proc = subprocess.run(
        [RSVG_CONVERT, '-b', 'white', '-w', str(width_px)],
        input=svg.encode('utf-8'),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    grey = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return grey, svg


# ---------------------------------------------------------------------------
# Mode 1: End-to-End Hard Choir Mockup Stress Benchmark
# ---------------------------------------------------------------------------

def _bench_one(task: tuple[str, str, str, int, str]) -> dict[str, Any]:
    cv2.setNumThreads(1)
    tname, font_name, deg_mode, seed, out_dir_s = task
    out_dir = Path(out_dir_s)
    rng = np.random.default_rng(seed)

    # Always use Petaluma for petaluma_copyist mode
    eff_font = 'Petaluma' if deg_mode == 'petaluma_copyist' else font_name
    builder = dict(CHOIR_BUILDERS)[tname]
    case = builder(rng)
    tag = f'{tname}__{deg_mode}__{eff_font}__s{seed}'

    gt_path = out_dir / f'{tag}.gt.musicxml'
    gt_path.write_text(case['musicxml'], encoding='utf-8')

    thick_bias = deg_mode in ('heavy_bleed', 'copy_of_copy', 'heavy_warp_bleed')
    clean_grey, _ = render_choir_mxml(case['musicxml'], eff_font, rng, thick_bias=thick_bias)
    deg_grey = apply_hard_choir_degradation(clean_grey, deg_mode, rng)
    png_path = out_dir / f'{tag}.png'
    cv2.imwrite(str(png_path), deg_grey)

    pred_path = out_dir / f'{tag}.pred.musicxml'
    xml_text, sec = run_scorereader_on_png(png_path, title=tag)
    if xml_text:
        pred_path.write_text(xml_text, encoding='utf-8')

    scored = score_musicxml_pair(gt_path, pred_path, case['voices_per_staff'])
    scored.update({
        'id': tag,
        'template': tname,
        'font': eff_font,
        'condition': deg_mode,
        'features': case['features'],
        'seconds': round(sec, 2),
        'png': str(png_path),
        'gt_xml': str(gt_path),
    })
    return scored


def run_benchmark(out_dir: Path, workers: int = 8, seed_base: int = 90000) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, str, str, int, str]] = []
    idx = 0
    # 6 choir templates x 8 hard degradation profiles = 48 unseen stress pages across all 5 fonts
    for ti, (tname, _) in enumerate(CHOIR_BUILDERS):
        for di, deg in enumerate(HARD_DEG_MODES):
            font = SMUFL_FONTS[(ti * 3 + di) % len(SMUFL_FONTS)]
            tasks.append((tname, font, deg, seed_base + idx * 137, str(out_dir)))
            idx += 1

    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_bench_one, tasks))
    else:
        rows = [_bench_one(t) for t in tasks]
    elapsed = time.time() - t0

    overall = _aggregate(rows)
    print(f'=== HARD CHOIR MOCKUP STRESS BENCHMARK ({len(rows)} unseen pages in {elapsed:.1f}s) ===')
    print(f"Overall Staff F1={overall['staff_f1']:6.2%} (P={overall['staff_prec']:6.2%} R={overall['staff_rec']:6.2%}) | "
          f"Parts F1={overall['parts_f1']:6.2%} | Rest F1={overall['rest_f1']:6.2%} "
          f"({overall['rests'].get('matched',0)}/{overall['rests'].get('expected',0)}, em={overall['rests'].get('actual',0)}) | "
          f"Onset={overall['onset_exact']:6.2%} | Meter={overall['meter_ok']}/{overall['meter_total']}")

    print('\n--- By Degradation Mode ---')
    by_mode = {}
    for deg in HARD_DEG_MODES:
        agg = _aggregate([r for r in rows if r['condition'] == deg])
        by_mode[deg] = agg
        st = agg['staff']
        print(f"  {deg:18s}: Staff F1={agg['staff_f1']:6.2%} Parts F1={agg['parts_f1']:6.2%} | "
              f"Rest F1={agg['rest_f1']:6.2%} | Meter={agg['meter_ok']}/{agg['meter_total']} | "
              f"miss={st.get('missed',0):3d} ext={st.get('extra',0):3d} p={st.get('pitch_only',0):2d} l={st.get('len_only',0):3d} b={st.get('both',0):2d}")

    print('\n--- By Choir Template ---')
    by_tpl = {}
    for tname, _ in CHOIR_BUILDERS:
        agg = _aggregate([r for r in rows if r['template'] == tname])
        by_tpl[tname] = agg
        st = agg['staff']
        print(f"  {tname:28s}: Staff F1={agg['staff_f1']:6.2%} Parts F1={agg['parts_f1']:6.2%} | "
              f"Rest F1={agg['rest_f1']:6.2%} | Meter={agg['meter_ok']}/{agg['meter_total']} | "
              f"miss={st.get('missed',0):3d} ext={st.get('extra',0):3d} p={st.get('pitch_only',0):2d} l={st.get('len_only',0):3d}")

    print('\n--- By SMuFL Font ---')
    by_font = {}
    for font in SMUFL_FONTS:
        sub = [r for r in rows if r['font'] == font]
        if not sub:
            continue
        agg = _aggregate(sub)
        by_font[font] = agg
        print(f"  {font:10s} ({len(sub):2d}p): Staff F1={agg['staff_f1']:6.2%} Parts F1={agg['parts_f1']:6.2%} | "
              f"Rest F1={agg['rest_f1']:6.2%} | Meter={agg['meter_ok']}/{agg['meter_total']}")

    print('\n--- Worst 15 Pages ---')
    def _err(r: dict[str, Any]) -> int:
        s = r['staff']
        return int(s.get('missed', 0) + s.get('extra', 0) + s.get('pitch_only', 0) + s.get('len_only', 0) + s.get('both', 0))

    for r in sorted(rows, key=_err, reverse=True)[:15]:
        s = r['staff']
        print(f"  {r['id']:58s} F1={r['staff_f1']:6.2%} | err={_err(r):3d} "
              f"(m={s.get('missed',0):3d} e={s.get('extra',0):3d} p={s.get('pitch_only',0):2d} l={s.get('len_only',0):2d} b={s.get('both',0):2d}) "
              f"m={r['meter_actual']}/{r['meter_expected']}")

    print(f"\nTop length confusions: {overall['len_conf']}")
    print(f"Pitch error breakdown: {overall['pitch_err']}")

    summary_path = out_dir / 'hard_mockup_summary.json'
    summary_path.write_text(json.dumps({
        'overall': overall,
        'by_mode': by_mode,
        'by_template': by_tpl,
        'by_font': by_font,
        'runs': rows,
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote JSON summary -> {summary_path}')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description='Realistic Choir Mockup Stress Benchmark & Training Generator.')
    parser.add_argument('--mode', choices=('bench',), default='bench')
    parser.add_argument('--out-dir', default='/tmp/choir_mockups_bench')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=90000)
    args = parser.parse_args()

    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

    return run_benchmark(Path(args.out_dir), workers=args.workers, seed_base=args.seed)


if __name__ == '__main__':
    sys.exit(main())
