"""Reads a Byzantine notation PDF page written with vector Byzantine fonts (no model, no image).

Supports the two main Byzantine font ecosystems used across the Antiochian Archdiocese library
(99.4% of all Byzantine PDFs):
  - Neanes / SBMuFL (Standard Byzantine Music Font Layout, Unicode PUA U+E000..U+E2FF, U+F000..U+F00F)
  - St. Anthony's Monastery EZ family (EZPsaltica / EZ-Psaltica-Regular, EZSpecial-I, EZSpecial-II,
    EZFthora, EZOxeia — Private Use Area U+F000 + ASCII)

Converts Byzantine quantity neumes, compound melisma neumes, temporal marks (klasma, dipli, gorgon,
digorgon, parestigmene), mode signatures, inline martyriai, fthorai (diatonic, soft/hard chromatic,
enharmonic), accidentals, ison indicators, barlines, and English lyrics into standard MusicXML using
the exact same return schema as scorereader.vector.read_pdf_page() and scorereader.reader.read_page().

Pure Python (needs pdfplumber only). Returns None when a page is not a vector Byzantine page.
"""
from __future__ import annotations

import logging
import re
from fractions import Fraction

from . import byz_prefix, byz_repeats
from .music import STEPS, musicxml
from .scripts import has_lyric_letters, normalize_lyric

# ---------------------------------------------------------------------------
# Diatonic pitch utilities (C4 = 28 = Ni, D4 = 29 = Pa, ..., B4 = 34 = Zo)
# ---------------------------------------------------------------------------
NAT_SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
BYZ_BASE_DIA = {
    'Ni': 28, 'Pa': 29, 'Vou': 30, 'Ga': 31, 'Di': 32, 'Ke': 33, 'Zo': 34,
    'C': 28, 'D': 29, 'E': 30, 'F': 31, 'G': 32, 'A': 33, 'B': 34,
}
STEP_TO_BYZ = ['Ni', 'Pa', 'Vou', 'Ga', 'Di', 'Ke', 'Zo']

# Byzantine scale alteration presets (maps diatonic letter 'C'..'B' or octave-specific 'C5' -> semitone alter)
SCALES: dict[str, tuple[int, dict[str, int]]] = {
    'diatonic_ni': (0, {}),                                            # Tone 8 / Plagal 4 / Diatonic C major
    'diatonic_pa': (-1, {'B': -1}),                                    # Tone 1 / Plagal 1 (D minor / Bb)
    'diatonic_ga': (-1, {'B': -1}),                                    # Tone 3 / Enharmonic (F major / Bb)
    'diatonic_di': (0, {}),                                            # Tone 4 Diatonic (G)
    'soft_chromatic': (0, {'A': -1}),                                  # Tone 2 / Legetos / Soft Chromatic on Di (Ab)
    'soft_chromatic_ga': (0, {'A': -1, 'D': -1}),                      # Soft/Hard Chromatic on Ga/Ni (Db, Ab)
    'soft_chromatic_ke': (-1, {'B': -1}),                              # Soft Chromatic on Ke (A4, Bb)
    'hard_chromatic_pa': (0, {'E': -1, 'F': 1, 'B': -1, 'C5': 1}),     # Plagal 2 Hard Chromatic on Pa (C4 nat, D Eb F# G A Bb C#5 D5)
    'hard_chromatic_t2': (0, {'E': -1, 'F': 1, 'C5': 1}),              # Tone 2 Hard Chromatic on Pa ("House of Ephratha": B natural!)
    'hard_chromatic_di': (0, {'E': -1, 'F': 1, 'B': -1, 'C5': 1}),     # Hard Chromatic on Di (Eb F# Bb C#5, C4 nat)
    'hard_chromatic_ke_nat': (0, {'E': -1, 'F': 1, 'B': -1}),          # Hard Chromatic with diatonic Ke (Eb F# Bb, C5 nat)
    'soft_chromatic_bb': (-1, {'A': -1, 'B': -1}),                     # Chromatic dip on Zo/Ke inside Bb modes (Ab, Bb)
    'zygos': (0, {'F': 1, 'B': -1}),                                   # Zygos / Kliton modulation (F#, Bb)
    'grave': (-1, {'B': -1}),                                          # Tone 7 Grave / Varys (F / B-flat)
}


def _dia_to_pitch(dia: int, alter_map: dict[str, int], local_alter: int | None = None) -> tuple[str, int, int, int]:
    """Converts diatonic index `dia` (C4=28) -> (step, alter, octave, midi)."""
    octave, idx = divmod(dia, 7)
    step = STEPS[idx]
    if local_alter is not None:
        alter = local_alter
    elif f'{step}{octave}' in alter_map:
        alter = alter_map[f'{step}{octave}']
    else:
        alter = alter_map.get(step, 0)
    midi = 12 * (octave + 1) + NAT_SEMI[step] + alter
    return step, alter, octave, midi


def _snap_to_pitch_class(cur_dia: int, target_pc: int) -> int:
    """Snaps cur_dia to the nearest octave whose pitch class (dia % 7) == target_pc."""
    best = cur_dia
    best_dist = 999
    base_oct = cur_dia // 7
    for oct_ in (base_oct - 1, base_oct, base_oct + 1):
        cand = 7 * oct_ + target_pc
        d = abs(cand - cur_dia)
        if d < best_dist:
            best_dist = d
            best = cand
    return best


# ---------------------------------------------------------------------------
# NEANES (SBMuFL) GLYPH TABLES  (1,870 Antiochian PDFs = 75.2%)
# ---------------------------------------------------------------------------
# Quantity neumes: codepoint -> tuple of diatonic step deltas emitted by this glyph.
# Empirically verified at 99.9%-100% purity across 115 dual Western+Byzantine PDFs (8,288 syllables).
NEANES_STEPS: dict[int, tuple[int, ...]] = {
    # Oligon ascending series (0xE000..0xE01F)
    0xE000: (0,),       # ison
    0xE001: (1,),       # oligon (+1)
    0xE002: (2,),       # oligon + kentema below (+2)
    0xE003: (2,),       # oligon + kentema right (+2)
    0xE004: (3,),       # oligon + kentema above (+3)
    0xE005: (4,),       # oligon + hypsili right (+4)
    0xE006: (5,),       # oligon + hypsili left (+5)
    0xE007: (6,),       # oligon + kentema + hypsili right (+6)
    0xE008: (7,),       # oligon + kentema + hypsili left (+7)
    0xE009: (8,),       # oligon + 2 hypsili (+8)
    0xE00A: (9,),
    0xE00B: (10,),
    0xE010: (1,),       # oligon variant
    0xE011: (-1,),      # apostrophos + oligon / descending variant (verified 4/4 = -1)
    # Descending series (0xE020..0xE03F)
    0xE021: (-1,),      # apostrophos (-1)
    0xE022: (-1, -1),   # hyporrhoe (-1, -1)
    0xE023: (-1, -1),   # running elaphron / hyporrhoe (-1, -1)
    0xE024: (-2,),      # elaphron (-2)
    0xE025: (-1, -1),   # syneches elaphron / running elaphron (-1, -1 with gorgon on prev+first)
    0xE026: (-3,),      # elaphron + apostrophos (-3, verified 52/52)
    0xE027: (-4,),      # chamili (-4, verified 15/15)
    0xE028: (-5,),      # chamili + apostrophos (-5)
    0xE029: (-6,),      # chamili + elaphron (-6)
    0xE02A: (-7,),      # chamili + elaphron + apostrophos (-7)
    0xE02B: (-8,),      # double chamili (-8)
    # Petasti series (0xE040..0xE05F)
    0xE040: (0,),       # petasti + ison (0, verified 89/89)
    0xE041: (1,),       # petasti (+1, verified 275/276)
    0xE042: (2,),       # petasti + kentema (+2, verified 61/61)
    0xE043: (3,),       # petasti + kentema above (+3, verified 26/26)
    0xE044: (4,),       # petasti + hypsili right (+4, verified 4/4)
    0xE045: (5,),       # petasti + hypsili left (+5)
    0xE046: (6,),       # petasti + kentema + hypsili right (+6)
    0xE047: (7,),       # petasti + kentema + hypsili left (+7)
    # Oxeia / rare variants (0xE060..0xE06F)
    0xE060: (-1,),      # The apostrophos on a petasti descends one step. The running elaphron has its own sign.
    0xE061: (1,),
    0xE062: (2,),
    # Kentemata & 2-note compounds (0xE080..0xE08F)
    0xE080: (1,),       # standalone kentemata (+1)
    0xE081: (1,),       # trailing kentemata (+1, verified 77/77)
    0xE082: (1, 1),     # kentemata below oligon (+1, +1)
    0xE083: (1, 1),     # oligon + kentemata above (+1, +1, verified 136/145)
    0xE084: (0, 1),     # ison + kentemata (0, +1, verified 31/31)
    0xE085: (2, 1),     # oligon + kentema + kentemata (+2, +1)
    0xE086: (4, 1),     # oligon + hypsili + kentemata (+4, +1)
    0xE087: (3, 1),     # oligon + kentema above + kentemata (+3, +1)
    0xE088: (-1, 1),    # apostrophos + kentemata (-1, +1, verified 22/22)
    0xE089: (-2, 1),    # elaphron + kentemata (-2, +1)
    0xE08A: (-2, 1),    # elaphron + kentemata variant (-2, +1)
    0xE08B: (-1, -1, 1),  # syneches elaphron + kentemata (-1, -1, +1 with gorgon on prev+first)
    # Special Neanes running flourishes (verified on Exapost-0103 & Trisagion-3rdMode)
    0xF008: (1, -1),    # upper-neighbor trigorgon flourish (+1, -1 at 0.5 each with prev/next 0.5)
    0xF009: (-1, -1),   # running hyporrhoe / double apostrophos (-1, -1)
}

# Temporal modifiers in Neanes
NEANES_TIME: dict[int, str] = {
    0xE0D0: 'klasma',       # +1 beat (2 beats total)
    0xE0D1: 'klasma',       # klasma below (+1 beat)
    0xE0D2: 'hapli',        # +1 beat (or dotted 1.5 with gorgon)
    0xE0D3: 'dipli',        # +2 beats (3 beats total)
    0xE0D4: 'dipli',
    0xE0D6: 'tripli',       # +3 beats (4 beats total)
    0xE0F0: 'gorgon',       # halves prev + curr (0.5 + 0.5)
    0xE0F1: 'gorgon',       # gorgon below
    0xE0F2: 'digorgon',     # 3 notes in 1 beat (or 0.5, 0.25, 0.25)
    0xE0F3: 'trigorgon',    # 4 notes in 1 beat (0.25 x 4)
    0xE0F4: 'digorgon_triplet',  # Three notes share one beat.
    0xE0FC: 'argon_gorgon', # argon = gorgon on (prev, first) + klasma (+1) on second note (0.5, 0.5, 2.0)
    0xE0FD: 'gorgon_dot_l',
    0xE0FE: 'gorgon_dot_r',
    0xF002: 'parestigmene', # dot modifier before/with hapli+gorgon (1.5 + 0.5)
}

# Inline martyria note letters in Neanes -> exact diatonic pitch index (C4=28..E5=37)
NEANES_MARTYRIA: dict[int, int] = {
    0xE135: 25,  # Low Di (G3)
    0xE136: 26,  # Low Ke (A3)
    0xE137: 27,  # Low Zo (B3)
    0xE138: 28,  # Ni (C4)
    0xE139: 29,  # Pa (D4)
    0xE13A: 30,  # Vou (E4)
    0xE13B: 31,  # Ga (F4)
    0xE13C: 32,  # Di (G4)
    0xE13D: 33,  # Ke (A4)
    0xE13E: 34,  # Zo (B4)
    0xE13F: 35,  # High Ni (C5)
    0xE140: 36,  # High Pa (D5)
    0xE141: 37,  # High Vou (E5)
}

# Mode header base pitch in Neanes (0xE2E0..0xE2E7) -> exact diatonic pitch
NEANES_MODE_NOTE: dict[int, int] = {
    0xE2D8: 28,  # Plagal 4th Ni (C4)
    0xE2E0: 28,  # Ni (C4)
    0xE2E1: 29,  # Pa (D4)
    0xE2E2: 30,  # Vou (E4)
    0xE2E3: 31,  # Ga (F4)
    0xE2E4: 32,  # Di (G4)
    0xE2E5: 33,  # Ke (A4)
    0xE2E6: 34,  # Zo (B4)
    0xE2E7: 35,  # Ni' (C5)
}

# Fthorai (scale modulations) in Neanes
NEANES_FTHORA: dict[int, str] = {
    0xE190: 'diatonic_ga',        # Diatonic Ni/Ga (Bb)
    0xE191: 'diatonic_pa',        # Diatonic Pa (Bb)
    0xE192: 'diatonic_ni',        # Diatonic Vou
    0xE193: 'diatonic_ga',        # Enharmonic Ga (Bb)
    0xE194: 'diatonic_pa',        # Diatonic Di (contextually Bb in return from chromatic)
    0xE195: 'diatonic_pa',        # Diatonic Ke (Bb; preserves lower Eb/F# in Plagal 2)
    0xE196: 'diatonic_ga',        # Diatonic Zo
    0xE197: 'diatonic_ga',        # Enharmonic Zo (Bb)
    0xE198: 'hard_chromatic_pa',  # Hard Chromatic Pa (Eb, F#, Bb, C#5)
    0xE199: 'hard_chromatic_di',  # Hard Chromatic Di (on G: Eb/F#/Bb; on F/C: Db/Ab)
    0xE19A: 'soft_chromatic',     # Soft Chromatic Di (Ab; on Ke: Bb)
    0xE19B: 'soft_chromatic',     # Soft Chromatic Vou
    0xE19C: 'hard_chromatic_pa',  # Kliton / Hard Chromatic Zo (Bb, C#5)
    0xE1C5: 'zygos',              # Zygos (F#, Bb — verified 100%)
    0xE1C9: 'hard_chromatic_di',  # Chromatic modulation variant
    0xE1CA: 'soft_chromatic',     # Soft chromatic / general flat return (context-dependent on host)
}


def _resolve_neanes_fthora(code: int, host_dia: int, cur_scale: str) -> str:
    """Resolves a Neanes fthora codepoint into a scale preset using the pitch class it lands on."""
    pc = host_dia % 7  # 0=C/Ni, 1=D/Pa, 2=E/Vou, 3=F/Ga, 4=G/Di, 5=A/Ke, 6=B/Zo
    if code == 0xE199:
        # On Ga (F) or Ni (C), Hard Chromatic Di shifts the chromatic tetrachord to Db / Ab!
        if pc in (0, 3):
            return 'soft_chromatic_ga'
        return 'hard_chromatic_di'
    if code == 0xE1CA:
        if pc == 1:  # Pa (D4) -> Hard Chromatic Di (Eb, F#, Bb, natural C4)
            return 'hard_chromatic_di'
        if pc == 3:  # Ga (F4) -> Bb
            return 'diatonic_ga'
        return 'soft_chromatic'
    if code == 0xE195:
        # Diatonic Ke (A) inside Plagal 2 cancels high C#5 while keeping lower Eb/F#/Bb!
        if cur_scale in ('hard_chromatic_pa', 'hard_chromatic_di', 'hard_chromatic_ke_nat'):
            return 'hard_chromatic_ke_nat'
        return 'diatonic_pa'
    if code == 0xE19C:
        # Kliton inside Plagal 2 cancels high C#5 (natural C5) while keeping Bb4/F#4/Eb4
        if cur_scale in ('hard_chromatic_pa', 'hard_chromatic_di', 'hard_chromatic_ke_nat'):
            return 'hard_chromatic_ke_nat'
        return 'diatonic_ga'
    if code == 0xE19A and pc == 5:
        return 'soft_chromatic_ke'
    return NEANES_FTHORA.get(code, cur_scale)

# Local accidentals in Neanes (above-neume yphesis/diesis; note 0xE1F0/E1F1 below-neume are syndesmos/expression)
NEANES_ACCIDENTAL: dict[int, int] = {
    0xE200: -1,  # yphesis (flat, placed right/above the modified note)
    0xE201: -1,
    0xE202: -1,
    0xE204: +1,  # diesis (sharp)
    0xE205: +1,
}

# Ison indicators in Neanes -> ('unison' | diatonic pitch int)
NEANES_ISON: dict[int, str | int] = {
    0xE260: 'unison',
    0xE261: 25,  # Low Di (G3)
    0xE262: 26,  # Low Ke (A3)
    0xE263: 27,  # Low Zo (B3)
    0xE264: 28,  # Ni (C4)
    0xE265: 29,  # Pa (D4)
    0xE266: 30,  # Vou (E4)
    0xE267: 31,  # Ga (F4)
    0xE268: 32,  # Di (G4)
    0xE269: 33,  # Ke (A4)
    0xE26A: 34,  # Zo (B4)
}

NEANES_BARLINES = {0xE0E0, 0xE210, 0xE213, 0xE214, 0xE215, 0xE21A, 0xE21B}


# ---------------------------------------------------------------------------
# ST. ANTHONY'S EZ FAMILY GLYPH TABLES (602 Antiochian PDFs = 24.2%)
# All codes normalized by stripping 0xF000 (so 0xF031 -> 0x31 = '1').
# ---------------------------------------------------------------------------
EZ_STEPS: dict[int, tuple[int, ...]] = {
    # Oligon ascending row (0..9)
    0x30: (0,),       # '0' ison (verified 99.7%)
    0x31: (1,),       # '1' oligon (+1, verified 98.2%)
    0x32: (2,),       # '2' oligon + kentema (+2, verified 100%)
    0x33: (3,),       # '3' oligon + kentema above (+3, verified 95%)
    0x34: (4,),       # '4' oligon + hypsili right (+4, verified 100%)
    0x35: (5,),       # '5' oligon + hypsili left (+5, verified 100%)
    0x36: (6,),       # '6' +6
    0x37: (7,),       # '7' +7
    0x38: (8,),       # '8' +8
    0x39: (9,),       # '9' +9
    # Descending (Shift + 1..6)
    0x21: (-1,),      # '!' apostrophos (-1, verified 99.7%)
    0x40: (-2,),      # '@' elaphron (-2, verified 98.7%)
    0x23: (-3,),      # '#' elaphron + apostrophos (-3, verified 100%)
    0x24: (-4,),      # '$' chamili (-4)
    0x25: (-5,),      # '%' chamili + apostrophos (-5)
    0x5E: (-6,),      # '^' chamili + elaphron (-6)
    0x26: (-7,),      # '&' chamili + elaphron + apostrophos (-7)
    0x2A: (-8,),      # '*' double chamili (-8)
    0x5F: (-1, -1),   # '_' syneches elaphron (-1, -1 with gorgon on prev+first; verified 324/350)
    0x29: (-1, -1),   # ')' hyporrhoe (-1, -1)
    0x2D: (-1, -1),   # '-' descending hyporrhoe variant (-1, -1; verified 4/4 = -2)
    # Petasti ascending row (p, q, w, e, r, t, y, u, i) & shifted descending row (Q, W, E)
    0x70: (0,),       # 'p' petasti + ison (0, verified 100%)
    0x71: (1,),       # 'q' petasti (+1, verified 100%)
    0x77: (2,),       # 'w' petasti + kentema (+2, verified 100%)
    0x65: (3,),       # 'e' petasti + kentema above (+3, verified 100%)
    0x72: (4,),       # 'r' petasti + hypsili right (+4)
    0x74: (5,),       # 't' petasti + hypsili left (+5)
    0x79: (6,),       # 'y' petasti +6
    0x75: (7,),       # 'u' petasti +7
    0x69: (8,),       # 'i' petasti +8
    0x51: (-1,),      # 'Q' petasti + apostrophos (-1; net displacement -1, verified across 469 occurrences)
    0x57: (-2,),      # 'W' petasti + elaphron (-2)
    0x45: (-3,),      # 'E' petasti + elaphron + apostrophos (-3)
    # Compound kentemata (O, P, U, Y, T, R) & additional verified quantity neumes
    0x60: (1,),       # '`' standalone kentemata (+1)
    0x3D: (2,),       # '=' oligon + kentema variant (+2; verified 9/12)
    0x49: (-1,),      # 'I' apostrophos / petasti-apostrophos variant (-1; verified 9/10)
    0x4F: (1, 1),     # 'O' oligon + kentemata (+1, +1)
    0x6F: (1, 1),     # 'o' kentemata below oligon (+1, +1)
    0x50: (0, 1),     # 'P' ison + kentemata (0, +1)
    0x55: (-1, 1),    # 'U' apostrophos + kentemata (-1, +1)
    0x59: (-2, 1),    # 'Y' elaphron + kentemata (-2, +1)
    0x54: (-3, 1),    # 'T' elaphron + apostrophos + kentemata (-3, +1)
    0x52: (-4, 1),    # 'R' chamili + kentemata (-4, +1)
    0xD7: (1, 1),     # The oligon and kentemata share a beat only with a separate gorgon.
    0xCE: (1, 1),     # 0xF0CE kentemata below oligon (+1, +1)
}

EZ_SPEC1_STEPS: dict[int, tuple[int, ...]] = {
    0x75: (4, 1),       # 'u' hypsili + kentemata (+4, +1; verified 6/6 = +5)
    0x79: (-1, -1, 1),  # 'y' syneches elaphron + kentemata (-1, -1, +1; verified 15/15 = -1)
    0x6F: (1, 1, 0),    # Repeat the upper note before the descent.
    0x74: (-1, -1, 1),  # 't' descending-ascending compound (-1, -1, +1; verified 2/2 = -1)
    0x47: (-1, -1),     # 'G' hyporrhoe variant (-1, -1; verified 4/4 = -2)
    0x4F: (-1, -1),     # 'O' wide double-apostrophos / hyporrhoe variant (-1, -1; verified 26 occurrences)
    0x3D: (2,),         # '=' oligon + kentema variant (+2)
    0x50: (0, -1),      # 'P' ison followed by apostrophos
}

EZ_SPEC2_STEPS: dict[int, tuple[int, ...]] = {
    0x39: (0,),  # An ison on an oligon repeats the preceding pitch.
}

# Combining pitch-adding modifier in EZPsaltica: '~' adds +1 step to the preceding oligon ('1'+'~' = +2, single note)
EZ_ADD_STEP: dict[int, int] = {
    0x7E: 1,  # '~' combining kentema right of oligon
}

EZ_PRECOMP_DUR: dict[int, str] = {
    0x2D: 'gorgon_first_pair',  # The descending hyporrhoe includes a gorgon above its first note.
    0x5F: 'gorgon',       # '_' = syneches elaphron (-1, -1 with gorgon on prev+first)
}

EZ_TIME: dict[int, str] = {
    0x61: 'klasma',       # 'a' klasma above (+1 beat, backstrike on preceding neume)
    0x41: 'klasma',       # 'A' klasma below (+1 beat, backstrike on preceding apostrophos/elaphron)
    0x7A: 'klasma',       # 'z' klasma variant for high/jump neumes (+1 beat)
    0x5A: 'klasma',       # 'Z' klasma variant on high jumps (+1 beat)
    0x67: 'argon_gorgon', # 'g' argon on 'o'/0xCE kentemata-oligon (0.5 prev, 0.5 first, +1 beat second)
    0x47: 'argon_gorgon', # 'G' argon variant on 'o'/0xCE kentemata-oligon
    0x48: 'argon_gorgon', # 'H' argon on ')' hyporrhoe
    0x6B: 'dipli',        # 'k' dipli above (+2 beats)
    0x4B: 'dipli',        # 'K' dipli below (+2 beats)
    0x53: 'gorgon',       # 'S' gorgon above (0.5 + 0.5)
    0x73: 'gorgon',       # 's' gorgon below
    0x58: 'gorgon',       # 'X' gorgon on standalone kentemata '`' / apostrophos
    0x44: 'digorgon_1note',  # 'D' digorgon (0.5, 0.25, 0.25) on 1-note neumes; gorgon on 2-note ')'/'o'
    0x64: 'gorgon',       # 'd' gorgon variant on 2-note 'o'
    0x3A: 'hapli',        # ':' hapli (+1 beat alone; 1.5+0.5 before gorgon; 0.5+1.5 with gorgon on same note)
    0x78: 'gorgon',       # 'x' gorgon variant (0.5 + 0.5, or 1.5 + 0.5 after 2-beat note)
    0x7D: 'antikenoma',   # '}' antikenoma below a hapli or klasma
    0x7B: 'antikenoma',   # '{' antikenoma on oligon/kentemata + klasma
    0x3B: 'turn_gorgon_next',  # ';' gorgon on '"' upper-neighbor turn (host stays 1.0, following note becomes 0.5)
    0xF8: 'gorgon',       # 0xF0F8 gorgon companion to 0xF0D7
    0x91: 'half_self',    # A running elaphron after 'Q' activates the klasma below the petasti.
    0xD0: 'gorgon',       # 0xF0D0 gorgon on hyporrhoe
}

EZ_SPEC1_TIME: dict[int, str] = {
    0x48: 'heteron_2note',  # 'H' heteron / dotted-right gorgon on 2-note kentemata compounds (0.25, 0.75)
    0x68: 'heteron_2note',  # 'h' heteron variant on 'O'/0xD7 (0.25, 0.75)
    0x44: 'digorgon',       # 'D' digorgon on hyporrhoe (0.5, 0.25, 0.25)
    0x64: 'digorgon',       # 'd' digorgon variant
    0x67: 'digorgon_triplet',  # Digorgon above a hyporrhoe.
    0x2E: 'digorgon_left',     # Dotted digorgon above a hyporrhoe.
    0x47: 'argon_gorgon',   # 'G' argon variant
    0x2A: 'gorgon',         # '*' gorgon on S1:'G' hyporrhoe (0.5, 0.5)
    0x53: 'gorgon',         # 'S' gorgon variant
    0x61: 'klasma',         # 'a' klasma variant
    0x3A: 'hapli',          # ':' hapli variant
}

# Bottom QWERTY row c, v, b, n, m, ,, . -> Ni, Pa, Vou, Ga, Di, Ke, Zo
EZ_MARTYRIA: dict[int, int] = {
    0x63: 28,  # 'c' Ni (C4)
    0x76: 29,  # 'v' Pa (D4)
    0x62: 30,  # 'b' Vou (E4)
    0x6E: 31,  # 'n' Ga (F4)
    0x6D: 32,  # 'm' Di (G4)
    0x2C: 33,  # ',' Ke (A4)
    0x2E: 34,  # '.' Zo (B4)
}

# EZOxeia mode base note (shifted bottom row C, V, B, N, M, <)
EZOXEIA_MODE_NOTE: dict[int, int] = {
    0x43: 28,  # 'C' Ni (C4)
    0x56: 29,  # 'V' Pa (D4)
    0x42: 30,  # 'B' Vou (E4)
    0x4E: 31,  # 'N' Ga (F4)
    0x4D: 32,  # 'M' Di (G4)
    0x3C: 33,  # '<' Ke (A4)
}

# EZSpecialII ison indicators (same c/v/b/n/m/C/V/B/N/M convention)
EZSPEC2_ISON: dict[int, str | int] = {
    0x43: 28, 0x63: 28,  # C/c -> Ni (C4)
    0x56: 29, 0x76: 29,  # V/v -> Pa (D4)
    0x42: 30, 0x62: 30,  # B/b -> Vou (E4)
    0x4E: 31, 0x6E: 31,  # N/n -> Ga (F4)
    0x4D: 32, 0x6D: 32,  # M/m -> Di (G4)
    0x3C: 33, 0x2C: 33,  # </, -> Ke (A4)
    0x3F: 'unison', 0x2F: 'unison',  # '?' / '/' unison
}

# EZFthora scale codes & local accidentals
EZ_FTHORA: dict[int, str] = {
    # Diatonic Pa / Ke column (F, f, 5, %, t)
    0x46: 'diatonic_pa',       # 'F' Diatonic Pa (Bb; on Ke -> natural B)
    0x66: 'diatonic_pa',       # 'f' Diatonic Pa/Ke variant (on Ke -> natural B)
    0x35: 'diatonic_pa',       # '5' Diatonic Pa placed on Ke (forces Bb upper tetrachord)
    0x25: 'diatonic_pa',       # '%' Diatonic Pa placed on Ke
    0x74: 'diatonic_pa',       # 't' Diatonic Pa placed on Ke
    # Diatonic Vou / Ga / Di / Ke (G, g, D, d, H, h, J, j, K, k)
    0x47: 'diatonic_ni',       # 'G' Diatonic Vou
    0x67: 'diatonic_ni',       # 'g' Diatonic Vou
    0x44: 'diatonic_ga',       # 'D' Diatonic Ga (Bb on Ga; natural on Ni/Di)
    0x64: 'diatonic_ga',       # 'd' Diatonic Ga/Ni variant
    0x48: 'diatonic_ga',       # 'H' contextual: Ni(C)->diatonic_ni, Ga(F)->diatonic_ga
    0x68: 'diatonic_ga',       # 'h' Diatonic Ga/Ni variant
    0x6A: 'diatonic_di',       # 'j' Diatonic Di
    0x4A: 'diatonic_di',       # 'J' Diatonic Di
    0x4B: 'diatonic_pa',       # 'K' Diatonic Ke
    0x6B: 'diatonic_pa',       # 'k' Diatonic Ke
    # Soft Chromatic column (2, @, w, W, R, $, 4)
    0x40: 'soft_chromatic',    # '@' Soft Chromatic Di (Ab; on Ke -> Bb)
    0x32: 'soft_chromatic',    # '2' Soft Chromatic Di
    0x77: 'soft_chromatic',    # 'w' Soft Chromatic Di
    0x57: 'soft_chromatic',    # 'W' Soft Chromatic variant
    0x52: 'soft_chromatic',    # 'R' Soft Chromatic variant
    0x24: 'soft_chromatic',    # '$' Soft Chromatic modulation on Ke/Di
    0x34: 'soft_chromatic',    # '4' Soft Chromatic variant
    # General flat / return fthorai ('_', '{')
    0x5F: 'diatonic_pa',       # '_' General flat return / chromatic dip on Ke
    0x7B: 'diatonic_ga',       # '{' General flat return / chromatic dip on Zo/Ke
    # Hard Chromatic Pa column (1, !, q, Q)
    0x31: 'hard_chromatic_pa', # '1' Hard Chromatic Pa (on Di -> soft_chromatic)
    0x21: 'hard_chromatic_pa', # '!' Hard Chromatic Pa
    0x71: 'hard_chromatic_pa', # 'q' Hard Chromatic Pa
    0x51: 'hard_chromatic_pa', # 'Q' Hard Chromatic Pa
    # Hard Chromatic Di column (6, ^, y, Y)
    0x5E: 'hard_chromatic_di', # '^' Hard Chromatic Di (on Ga/Ni -> soft_chromatic_ga Db/Ab)
    0x36: 'hard_chromatic_di', # '6' Hard Chromatic Di
    0x79: 'hard_chromatic_di', # 'y' Hard Chromatic Di
    0x59: 'hard_chromatic_di', # 'Y' Hard Chromatic Di
    # Enharmonic / Varys column (0, ), p, P)
    0x29: 'diatonic_ga',       # ')' Varys/Enharmonic (on Ga -> grave Bb; on Zo -> Bb; on Ni -> natural B)
    0x30: 'diatonic_ga',       # '0' Enharmonic Zo/Ga (Bb, cancels chromatic C#5/F#/Eb)
    0x50: 'diatonic_ga',       # 'P' Enharmonic Zo/Ga
    0x70: 'diatonic_ga',       # 'p' Enharmonic Zo/Ga
    # Zygos / Spathi column (8, *, (, <)
    0x38: 'zygos',             # '8' Zygos on Di (F#, Bb, natural E)
    0x2A: 'zygos',             # '*' Zygos on Di
    0x28: 'zygos',             # '(' Zygos/Spathi on Di
    0x3C: 'zygos',             # '<' Zygos/Spathi on Di
}


def _ez_martyria_dia(code: int, has_slash: bool, font: str = 'EZPsaltica') -> int:
    """Maps an EZPsaltica/EZSpecialI martyria letter + optional '/' (0x2F) octave tick to exact diatonic index.
    In EZ, '/' denotes the low octave (G3..B3 = 25..27) on Di/Ke/Zo and the high octave (C5..F5 = 35..38) on Ni..Ga;
    EZSpecialI 'm' / ',' / '.' are dedicated low-octave (25..27) martyria glyphs.
    """
    base = EZ_MARTYRIA[code]
    if font == 'EZSpecialI' and code in (0x6D, 0x2C, 0x2E):
        return base - 7
    if not has_slash:
        return base
    return base - 7 if code in (0x6D, 0x2C, 0x2E) else base + 7


def _resolve_ez_fthora(code: int, host_dia: int, cur_scale: str) -> str:
    """Resolves an EZFthora codepoint into a scale preset using the pitch class it lands on."""
    pc = host_dia % 7  # 0=C/Ni, 1=D/Pa, 2=E/Vou, 3=F/Ga, 4=G/Di, 5=A/Ke, 6=B/Zo
    if code in (0x40, 0x32, 0x77, 0x57):
        if pc == 5:
            return 'soft_chromatic_ke'
        return 'soft_chromatic'
    if code in (0x31, 0x21, 0x71, 0x51):
        if pc == 4:
            return 'soft_chromatic'
        if pc in (0, 3):
            return 'soft_chromatic_ga'
        return 'hard_chromatic_pa'
    if code in (0x5E, 0x36, 0x79, 0x59):
        if pc in (0, 3):
            return 'soft_chromatic_ga'
        return 'hard_chromatic_di'
    if code in (0x29, 0x30, 0x50, 0x70):
        if pc == 3:
            return 'grave'
        if code == 0x29 and pc == 0:
            return 'diatonic_ni'
        return 'diatonic_ga'
    if code in (0x5F, 0x7B):
        return 'diatonic_ga' if code == 0x7B else 'diatonic_pa'
    if code in (0x44, 0x64, 0x48, 0x68):
        return 'diatonic_ni' if pc == 0 else 'diatonic_ga'
    if code in (0x46, 0x66):
        return 'diatonic_ni' if pc == 5 else 'diatonic_pa'
    if code in (0x4B, 0x6B):
        if cur_scale in ('hard_chromatic_pa', 'hard_chromatic_di', 'hard_chromatic_ke_nat'):
            return 'hard_chromatic_ke_nat'
        return 'diatonic_ni' if pc == 5 else 'diatonic_pa'
    return EZ_FTHORA.get(code, cur_scale)


# Full chromatic accidentals vs 2-morion microtonal attraction sharps ('+', '=', ']', '}')
EZ_MICRO_SHARP = {0x2B, 0x3D, 0x5D, 0x7D}
EZ_ACCIDENTAL: dict[int, int] = {
    0x5D: +1,  # ']' diesis (sharp) in EZFthora
    0x7D: +1,  # '}' diesis variant (low/below neume)
    0x2B: +1,  # '+' 2-morion attraction diesis (non-StAM only, never on E/B)
    0x3D: +1,  # '=' 2-morion attraction diesis (non-StAM only, never on E/B)
    0x3A: +1,  # ':' diesis variant on Ga (F#)
    0x2D: -1,  # '-' yphesis (flat) in EZFthora
    0x5B: -1,  # '[' yphesis variant
}

EZ_BARLINES = {0x4A}  # 'J' single barline in EZPsaltica
NEANES_BARLINES = {0xE0E0, 0xE210, 0xE213, 0xE214, 0xE215, 0xE21A, 0xE21B}  # Note: 0xE219 is running-elaphron modifier on 0xE025!

# Fixed TrueType GID -> EZ code maps for stripped-ToUnicode Type0 Identity-H EZ subsets,
# keyed by (normalized font name, TrueType `loca` table byte length).
EZ_GID_MAPS: dict[tuple[str, int], dict[int, int]] = {
    ('EZPsaltica', 212): {
        3: 0x20, 5: 0x31, 6: 0x60, 7: 0x7E, 8: 0xF8, 9: 0xD0, 10: 0xD7, 11: 0x33, 12: 0x32, 13: 0xCE,
        14: 0x34, 15: 0x35, 17: 0x37, 18: 0x36, 19: 0x49, 20: 0x40, 21: 0x23, 22: 0x5F, 24: 0x61, 25: 0x7A,
        26: 0x5A, 27: 0x7C, 28: 0x5C, 29: 0x6A, 30: 0x3D, 31: 0x22, 32: 0x5D, 33: 0x27, 34: 0x41, 36: 0x6B,
        37: 0x4B, 38: 0x91, 40: 0x55, 47: 0x24, 48: 0x57, 49: 0x71, 51: 0x77, 52: 0x74, 53: 0x51, 54: 0x79,
        55: 0x65, 56: 0x72, 57: 0x7D, 58: 0x29, 59: 0x73, 60: 0x78, 61: 0x58, 62: 0x44, 63: 0x64, 68: 0x3A,
        69: 0x3B, 70: 0x4F, 71: 0x6F, 72: 0x50, 73: 0x70, 74: 0x67, 75: 0x47, 76: 0x30, 77: 0x76, 78: 0x4E,
        79: 0x6E, 80: 0x4D, 81: 0x2C, 82: 0x2E, 83: 0x42, 84: 0x3E, 85: 0x2F, 86: 0x63, 87: 0x43, 88: 0x62,
        89: 0x3C, 90: 0x3F, 91: 0x5B, 92: 0x7B, 93: 0x53, 96: 0x56, 97: 0x6D, 98: 0x75, 100: 0x48, 101: 0x68,
        102: 0x4A, 103: 0x21, 104: 0x59,
    },
    ('EZSpecialII', 170): {
        3: 0x20, 5: 0x72, 7: 0x77, 8: 0x65, 9: 0x45, 10: 0x62, 14: 0x75, 15: 0x63, 16: 0x76, 17: 0x6E,
        18: 0x6D, 19: 0x2C, 20: 0x2E, 21: 0x2F, 24: 0x34, 25: 0x24, 26: 0x33, 27: 0x23, 30: 0x57, 31: 0x79,
        35: 0x68, 38: 0x4E, 39: 0x3F, 40: 0x42, 41: 0x56, 42: 0x47, 43: 0x67, 46: 0x49, 47: 0x3C, 48: 0x3E,
        51: 0x71, 52: 0x43, 53: 0x30, 54: 0x29, 57: 0x39, 61: 0x48, 62: 0x54, 65: 0x5C, 66: 0x7C, 71: 0x4D,
        73: 0x70, 80: 0x7E, 81: 0x21, 82: 0x31, 83: 0x60,
    },
    ('EZFthora', 194): {
        3: 0x20, 4: 0x5F, 5: 0x2D, 6: 0x3D, 7: 0x2B, 10: 0x44, 11: 0x64, 14: 0x6B, 15: 0x4B, 16: 0x3C,
        18: 0x46, 19: 0x66, 20: 0x56, 22: 0x47, 23: 0x67, 28: 0x2E, 30: 0x48, 31: 0x68, 34: 0x6D, 35: 0x4D,
        36: 0x6A, 37: 0x4A, 38: 0x7B, 40: 0x5D, 41: 0x7D, 44: 0x32, 45: 0x40, 46: 0x77, 47: 0x57, 48: 0x21,
        49: 0x51, 50: 0x31, 51: 0x71, 52: 0x29, 53: 0x30, 54: 0x50, 55: 0x70, 56: 0x28, 57: 0x39, 60: 0x2A,
        61: 0x38, 63: 0x49, 64: 0x26, 71: 0x61, 73: 0x78, 75: 0x5A, 80: 0x35, 86: 0x73, 88: 0x36, 89: 0x79,
        90: 0x59, 91: 0x5E, 94: 0x2F,
    },
    ('EZOxeia', 212): {
        3: 0x20, 56: 0x72, 75: 0x47, 78: 0x4E, 80: 0x4D, 83: 0x42, 87: 0x43, 89: 0x3C, 96: 0x56,
    },
}

# Fixed TrueType GID -> Unicode codepoint maps for stripped-ToUnicode Type0 text/lyric fonts on EZ PDFs.
EZ_TEXT_GID_MAPS: dict[tuple[str, int], dict[int, int]] = {
    ('EZOmega', 772): {gid: gid + 30 for gid in range(2, 97)},
    ('ATHONITE', 408): {
        3: 0x20,
        **{gid: gid + 33 for gid in range(32, 58)},
        **{gid: gid + 36 for gid in range(61, 87)},
    },
    ('Tahoma', 7390): {gid: gid + 29 for gid in range(3, 98)},
}


def _ez_gid_tables(page, include_text: bool = False):
    """Returns {raw_fontname: {cid: ez_code}} (and optional text GID tables) for stripped-ToUnicode Type0 fonts."""
    import struct
    out: dict[str, dict[int, int]] = {}
    text_out: dict[str, dict[int, int]] = {}
    res = getattr(getattr(page, 'page_obj', None), 'resources', None)
    if not res:
        return (out, text_out) if include_text else out
    fonts = res.get('Font')
    if hasattr(fonts, 'resolve'):
        fonts = fonts.resolve()
    if not isinstance(fonts, dict):
        return (out, text_out) if include_text else out
    for val in fonts.values():
        fobj = val.resolve() if hasattr(val, 'resolve') else val
        if not isinstance(fobj, dict) or 'ToUnicode' in fobj:
            continue
        bf = fobj.get('BaseFont')
        if bf is None:
            continue
        fname = bf.name if hasattr(bf, 'name') else str(bf).lstrip('/')
        nfont = _norm_font(fname)
        desc = fobj.get('DescendantFonts')
        if hasattr(desc, 'resolve'):
            desc = desc.resolve()
        if not isinstance(desc, (list, tuple)) or not desc:
            continue
        d0 = desc[0].resolve() if hasattr(desc[0], 'resolve') else desc[0]
        if not isinstance(d0, dict):
            continue
        fd = d0.get('FontDescriptor')
        if hasattr(fd, 'resolve'):
            fd = fd.resolve()
        if not isinstance(fd, dict) or 'FontFile2' not in fd:
            continue
        ff = fd['FontFile2']
        if hasattr(ff, 'resolve'):
            ff = ff.resolve()
        try:
            raw = ff.get_data()
        except Exception:
            continue
        if len(raw) < 12:
            continue
        _, nt = struct.unpack('>IH', raw[:6])
        loca_len = next(
            (struct.unpack('>I', raw[12 + i * 16 + 12:12 + i * 16 + 16])[0]
             for i in range(nt) if 12 + (i + 1) * 16 <= len(raw) and raw[12 + i * 16:12 + i * 16 + 4] == b'loca'),
            None,
        )
        if loca_len is not None:
            if (nfont, loca_len) in EZ_GID_MAPS:
                out[fname] = EZ_GID_MAPS[(nfont, loca_len)]
            elif include_text and (nfont, loca_len) in EZ_TEXT_GID_MAPS:
                text_out[fname] = EZ_TEXT_GID_MAPS[(nfont, loca_len)]
    return (out, text_out) if include_text else out


# ---------------------------------------------------------------------------
# Font classification helpers
# ---------------------------------------------------------------------------
def _norm_font(fontname: str) -> str:
    name = fontname.split('+')[-1].replace('-Regular', '').replace('-', '')
    return name.replace(' ', '') if name.startswith('EZ ') else name


def _detect_family(chars: list[dict]) -> str | None:
    """Returns 'Neanes' or 'EZ' if page holds vector Byzantine notation, else None."""
    n_neanes = 0
    n_ez = 0
    n_ez_psaltica = 0
    for c in chars:
        ch = c.get('text') or ''
        if not ch or ch in (' ', '\uF020'):
            continue
        fn = _norm_font(c.get('fontname', ''))
        if 'Neanes' in fn and len(ch) == 1 and (0xE000 <= ord(ch) <= 0xE2FF or 0xF000 <= ord(ch) <= 0xF00F):
            n_neanes += 1
        elif fn.startswith(('EZPsaltica', 'EZSpecial', 'EZFthora', 'EZOxeia')):
            n_ez += 1
            if fn.startswith('EZPsaltica'):
                n_ez_psaltica += 1
    # A final syllable can occupy a page. Require a note, a duration sign and a martyria.
    if 4 <= n_neanes < 10:
        codes = {ord(c['text']) for c in chars if 'Neanes' in _norm_font(c.get('fontname', ''))
                 and len(c.get('text') or '') == 1}
        if codes.intersection(NEANES_STEPS) and codes.intersection(NEANES_TIME) and codes.intersection(NEANES_MARTYRIA):
            return 'Neanes'
    if 4 <= n_ez_psaltica <= n_ez < 10:
        codes = {_ez_code(c.get('text') or '') for c in chars if _norm_font(c.get('fontname', '')) == 'EZPsaltica'}
        if codes.intersection(EZ_STEPS) and codes.intersection(EZ_TIME) and codes.intersection(EZ_MARTYRIA):
            return 'EZ'
    if n_neanes >= 10:
        return 'Neanes'
    if n_ez >= 10 and n_ez_psaltica >= 3:
        return 'EZ'
    return None


def _is_byz_font(fontname: str, family: str) -> bool:
    fn = _norm_font(fontname)
    if family == 'Neanes':
        return 'Neanes' in fn
    if family == 'EZ':
        return fn.startswith(('EZPsaltica', 'EZSpecial', 'EZFthora', 'EZOxeia'))
    return False


# Some PDF producers assign four consecutive Unicode values to different EZ Psaltica glyphs.
# The advance in em units separates each full note from the mark with the same code.
_EZ_ALIASES = {
    0x3C: (1.465, 0x4F),  # oligon with kentemata above
    0x3D: (1.515, 0x6F),  # oligon with kentemata below
    0x3E: (1.965, 0x50),  # ison with kentemata
    0x3F: (1.319, 0x70),  # petasti with ison
}


def _ez_psaltica_code(code: int, char: dict) -> int:
    if code in _EZ_ALIASES and char.get('size'):
        width, note = _EZ_ALIASES[code]
        advance = char.get('adv', char['x1'] - char['x0']) / char['size']
        if abs(advance - width) < 0.005:
            return note
    return code


def _ez_code(ch: str, gid_map: dict[int, int] | None = None) -> int:
    if gid_map and ch.startswith('(cid:') and ch.endswith(')'):
        try:
            code = gid_map.get(int(ch[5:-1]), -1)
            return -1 if code == 0x20 else code
        except ValueError:
            return -1
    if len(ch) != 1:
        return -1
    o = ord(ch)
    return o - 0xF000 if 0xF000 <= o <= 0xF0FF else o


# ---------------------------------------------------------------------------
# Mode signature & header parsing
# ---------------------------------------------------------------------------
def _parse_mode_text(text: str) -> tuple[int | None, str | None, str]:
    """Fallback parser for English mode titles ('Tone 4', 'Plagal Second Mode', etc.)."""
    t = (text or '').lower()
    # Collapse 4x fake-bold stamped characters (e.g. 'FFFFoooouuuurrrrtttthhhh MMMMooooddddeeee')
    if re.search(r'([a-z])\1{3}', t):
        t = re.sub(r'([a-z0-9])\1{3}', r'\1', t)
    if re.search(r'\bplagal\s+(?:of\s+(?:the\s+)?)?(?:second|2nd|2|ii|sixth|6th|6)\b', t):
        return 29, 'hard_chromatic_pa', 'Plagal 2'
    if re.search(r'\bplagal\s+(?:of\s+(?:the\s+)?)?(?:first|1st|1|i|fifth|5th|5)\b', t):
        return 29, 'diatonic_pa', 'Plagal 1'
    if re.search(r'\bplagal\s+(?:of\s+(?:the\s+)?)?(?:fourth|4th|4|iv|eighth|8th|8)\b', t):
        return 28, 'diatonic_ni', 'Plagal 4'
    if re.search(r'\bgrave\b|\bvarys\b|\b(?:tone|mode)\s*(?:7|vii)\b|\bseventh\s+(?:tone|mode)\b', t):
        return 31, 'grave', 'Grave (Tone 7)'
    if re.search(r'\b(?:tone|mode)\s*(?:6|vi)\b|\bsixth\s+(?:tone|mode)\b', t):
        return 29, 'hard_chromatic_pa', 'Tone 6'
    if re.search(r'\b(?:tone|mode)\s*(?:5|v)\b|\bfifth\s+(?:tone|mode)\b', t):
        return 29, 'diatonic_pa', 'Tone 5'
    if re.search(r'\b(?:tone|mode)\s*(?:8|viii)\b|\beighth\s+(?:tone|mode)\b', t):
        return 28, 'diatonic_ni', 'Tone 8'
    if re.search(r'\b(?:tone|mode)\s*(?:2|ii)\b|\bsecond\s+(?:tone|mode)\b', t):
        return 32, 'soft_chromatic', 'Tone 2'
    if re.search(r'\b(?:tone|mode)\s*(?:3|iii)\b|\bthird\s+(?:tone|mode)\b', t):
        return 31, 'diatonic_ga', 'Tone 3'
    if re.search(r'\b(?:tone|mode)\s*(?:4|iv)\b|\bfourth\s+(?:tone|mode)\b', t):
        return 32, 'diatonic_di', 'Tone 4'
    if re.search(r'\b(?:tone|mode)\s*(?:1|i)\b|\bfirst\s+(?:tone|mode)\b', t):
        return 29, 'diatonic_pa', 'Tone 1'
    return None, None, ''


def _parse_mode_header(header_items: list[dict], family: str, page_text: str) -> tuple[int, str, str, bool]:
    """Determines (base_dia, scale_name, mode_label, explicit_pitch) from the Byzantine mode header + page text."""
    base_dia: int | None = None
    scale: str | None = None
    label = ''
    explicit_pitch = False

    if family == 'Neanes':
        codes = [it['code'] for it in header_items]
        cset = set(codes)
        # Base pitch note from header: explicit NEANES_MODE_NOTE takes priority over any trailing
        # parenthetical vocal-range martyriai (e.g. `(Ni - Vou')` in Nicholas-Habib / All-Saints).
        mode_notes = [NEANES_MODE_NOTE[cd] for cd in codes if cd in NEANES_MODE_NOTE]
        if mode_notes:
            base_dia = mode_notes[-1]
            explicit_pitch = True
        else:
            for cd in codes:
                if cd in NEANES_MARTYRIA:
                    base_dia = NEANES_MARTYRIA[cd]
                    explicit_pitch = True
                    break
        # Tone 4 Legetos uses [E2F1, F004, E025] with no E2E* letter -> base Vou (E4 = 30)
        if base_dia is None and 0xF004 in cset and 0xE025 in cset:
            base_dia = 30
            explicit_pitch = True
        # Mode header may apply an ascending interval offset (e.g. Plagal 4th Ni + E004 (+3) -> Ga/F4!)
        if base_dia is not None:
            for cd in codes:
                if cd in NEANES_STEPS and sum(NEANES_STEPS[cd]) > 0:
                    base_dia += sum(NEANES_STEPS[cd])
        # Explicit fthora in mode header takes priority for scale
        for cd in codes:
            if cd in NEANES_FTHORA:
                scale = _resolve_neanes_fthora(cd, base_dia if base_dia is not None else 29, scale or 'diatonic_ni')
        # Mode number indicators
        is_plagal = 0xE2F0 in cset
        if 0xE2A8 in cset:
            label = 'Tone 2'
            # Tone 2 on Pa with Hard Chromatic fthora ("House of Ephratha") keeps upper Zo (B) natural!
            if 0xE198 in cset and base_dia == 29:
                scale = 'hard_chromatic_t2'
            else:
                scale = scale or 'soft_chromatic'
            base_dia = base_dia if base_dia is not None else 32
        elif 0xE2B0 in cset or 0xE2B1 in cset:
            label = 'Tone 3'
            scale = scale or 'diatonic_ga'
            base_dia = base_dia if base_dia is not None else 31
        elif 0xE2BA in cset:
            label = 'Grave (Tone 7)'
            scale = scale or 'grave'
            base_dia = base_dia if base_dia is not None else 31
        elif 0xE2C0 in cset:
            label = 'Plagal 1'
            # Plagal 1 on Ke (A4) uses natural B (Zo); on Pa (D4) uses Bb
            scale = scale or ('diatonic_ni' if base_dia == 33 else 'diatonic_pa')
            base_dia = base_dia if base_dia is not None else 29
        elif 0xE2C8 in cset:
            label = 'Plagal 2'
            scale = scale or ('soft_chromatic' if base_dia in (30, 32) else 'hard_chromatic_pa')
            base_dia = base_dia if base_dia is not None else 29
        elif 0xE2D8 in cset:
            label = 'Plagal 4'
            scale = scale or 'diatonic_ni'
            base_dia = base_dia if base_dia is not None else 28
        elif 0xF003 in cset:
            label = 'Plagal 1' if is_plagal else 'Tone 1'
            scale = scale or ('diatonic_ni' if base_dia == 33 else 'diatonic_pa')
            base_dia = base_dia if base_dia is not None else 29
        elif 0xF004 in cset:
            label = 'Plagal 4' if is_plagal else 'Tone 4'
            scale = scale or ('diatonic_di' if base_dia not in (28, 30) else 'diatonic_ni')
            base_dia = base_dia if base_dia is not None else 32

    elif family == 'EZ':
        oxeia_dia: int | None = None
        mart_dia: int | None = None
        last_pitch_idx = -1
        ez_fthora_codes: list[int] = []
        for hi, it in enumerate(header_items):
            fn, cd = it['font'], it['code']
            if fn == 'EZOxeia' and cd in EZOXEIA_MODE_NOTE:
                oxeia_dia = EZOXEIA_MODE_NOTE[cd]
                last_pitch_idx = hi
            elif fn == 'EZPsaltica' and cd in EZ_MARTYRIA:
                mart_dia = EZ_MARTYRIA[cd]
                last_pitch_idx = hi
            elif fn == 'EZFthora' and cd in EZ_FTHORA:
                ez_fthora_codes.append(cd)
        # EZOxeia base pitch takes priority over earlier EZPsaltica martyria letters
        base_dia = oxeia_dia if oxeia_dia is not None else mart_dia
        if base_dia is not None:
            explicit_pitch = True
        for fcd in ez_fthora_codes:
            scale = _resolve_ez_fthora(fcd, base_dia if base_dia is not None else 29, scale or 'diatonic_ni')
        # Check EZSpecialII mode digits ('q'=1, 'w'/'W'=2, 'p'=3, 'r'=4, 'H'=Plagal, 'g'=hard chrom, 'G'/'y'=soft chrom)
        s2 = {it['code'] for it in header_items if it['font'] == 'EZSpecialII'}
        is_plagal = 0x48 in s2  # 'H'
        is_soft_s2 = bool(s2 & {0x47, 0x79})  # 'G' or 'y' -> Soft Chromatic on Di (G4)
        if is_soft_s2 and base_dia is None:
            base_dia = 32
        if 0x77 in s2 or 0x57 in s2:  # 'w' or 'W'
            label = 'Plagal 2' if is_plagal else 'Tone 2'
            # Hard chromatic when 'g' is present, or Plagal 2 starting on Pa (D4) / unspecified without G/y.
            # Tone 2 / Plagal 2 starting on Di (G4=32) or Vou (E4=30) or with G/y is Soft Chromatic (Ab)!
            if 0x67 in s2:
                scale = 'hard_chromatic_pa'
                if base_dia is None:
                    base_dia = 29
            elif base_dia in (30, 32) or is_soft_s2 or not is_plagal:
                scale = 'soft_chromatic'
                if base_dia is None:
                    base_dia = 32
            else:
                scale = 'hard_chromatic_pa'
                if base_dia is None:
                    base_dia = 29
        elif 0x71 in s2:  # 'q'
            label = 'Plagal 1' if is_plagal else 'Tone 1'
            scale = scale or ('diatonic_ni' if base_dia == 33 else 'diatonic_pa')
            if base_dia is None:
                base_dia = 29
        elif 0x70 in s2 or 0x64 in s2 or 0x65 in s2:  # 'p' / 'd' / 'e' -> Tone 3
            label = 'Tone 3'
            scale = scale or 'diatonic_ga'
            if base_dia is None:
                base_dia = 31
        elif 0x75 in s2 or 0x45 in s2:  # 'u' / 'E' -> Grave (Tone 7 / Varys)
            label = 'Grave (Tone 7)'
            scale = 'grave'
            if base_dia is None:
                base_dia = 31
        elif 0x72 in s2:  # 'r'
            label = 'Plagal 4' if is_plagal else 'Tone 4'
            scale = scale or ('diatonic_ni' if base_dia in (28, 30) or is_plagal else 'diatonic_di')
            if base_dia is None:
                base_dia = 28 if is_plagal else 32
        elif 0x47 in s2 or 0x79 in s2:  # 'G' or 'y' -> Soft Chromatic Di (G4)
            label = 'Plagal 2' if is_plagal else 'Tone 2'
            scale = scale or 'soft_chromatic'
            if base_dia is None:
                base_dia = 32
        elif 0x67 in s2:  # 'g' -> Hard Chromatic Pa (D4)
            label = 'Plagal 2' if is_plagal else 'Tone 2'
            scale = 'hard_chromatic_pa'
            if base_dia is None:
                base_dia = 29
        # Add interval offset neumes in header when they appear AFTER any explicit pitch letter
        # (both ascending like '3' -> +3 for Plagal 4 on Ga, and descending like '_' -> -2 for Legetos on Vou or Tone 3 on Pa!)
        if base_dia is not None:
            for hi, it in enumerate(header_items):
                if hi > last_pitch_idx and it['font'] == 'EZPsaltica' and it['code'] in EZ_STEPS and sum(EZ_STEPS[it['code']]) != 0:
                    base_dia += sum(EZ_STEPS[it['code']])
                    explicit_pitch = True
        if s2 & {0x77, 0x57, 0x71, 0x70, 0x64, 0x65, 0x75, 0x45, 0x72, 0x47, 0x79, 0x67}:
            explicit_pitch = True
        # Headerless / martyria-only Soft Chromatic header (e.g. [P:b, P:<, P:?] -> Vou Soft Chromatic!)
        if scale is None and any(it['font'] == 'EZPsaltica' and it['code'] == 0x3F for it in header_items):
            scale = 'hard_chromatic_pa' if base_dia == 29 else 'soft_chromatic'
        # St. Anthony's Monastery Intonation #4 always ends on Di (G4 = 32), even when a Tone 1 Tetraphonos header shows Ke
        if re.search(r'\bintonation\s*:?\s*#?\s*4\b', page_text or '', re.I) and base_dia == 33:
            base_dia = 32
            explicit_pitch = True

    # Fill any gaps from page text ("Tone 4", "First Mode", etc.)
    t_dia, t_scale, t_label = _parse_mode_text(page_text)
    if base_dia is None:
        base_dia = t_dia if t_dia is not None else 29  # default Pa (D4)
    if scale is None:
        scale = t_scale or 'diatonic_ni'
    if not label:
        label = t_label or f'Byzantine ({STEP_TO_BYZ[base_dia % 7]})'
    return base_dia, scale, label, explicit_pitch


# ---------------------------------------------------------------------------
# Row & column parsing -> ordered musical events
# ---------------------------------------------------------------------------
def _cluster_rows(items: list[dict]) -> list[dict]:
    """Groups Byzantine characters into horizontal lines (rows) sorted top-to-bottom."""
    if not items:
        return []
    sizes = sorted(it['size'] for it in items)
    med_size = sizes[len(sizes) // 2]
    row_gap = max(22.0, 0.95 * med_size)
    rows: list[dict] = []
    for it in sorted(items, key=lambda z: z['bottom']):
        if not rows or it['bottom'] - rows[-1]['y_max'] > row_gap:
            rows.append({'y_min': it['bottom'], 'y_max': it['bottom'], 'items': [it]})
        else:
            rows[-1]['y_max'] = max(rows[-1]['y_max'], it['bottom'])
            rows[-1]['items'].append(it)
    for row in rows:
        row['items'].sort(key=lambda z: (round(z['x0'], 2), z.get('_ord', 0), z['bottom']))
        ys = sorted(z['bottom'] for z in row['items'])
        ts = sorted(z['top'] for z in row['items'])
        ss = sorted(z['size'] for z in row['items'])
        row['y'] = ys[len(ys) // 2]
        row['top'] = ts[len(ts) // 2]
        row['size'] = ss[len(ss) // 2]
    return rows


def _is_ez_barline(font: str, code: int) -> bool:
    # The short barline with an arch uses the EZOxeia font.
    return ((font in ('EZPsaltica', 'EZSpecialI') and code in EZ_BARLINES)
            or (font == 'EZOxeia' and code == 0x72))


def _is_quantity(it: dict, family: str) -> bool:
    if family == 'Neanes':
        return it['code'] in NEANES_STEPS
    if it['font'] == 'EZPsaltica':
        return it['code'] in EZ_STEPS
    if it['font'] == 'EZSpecialI':
        return it['code'] in EZ_SPEC1_STEPS
    if it['font'] == 'EZSpecialII':
        return it['code'] in EZ_SPEC2_STEPS
    return False


def _is_mid_header_row(row: dict, family: str) -> bool:
    """True when a row is an explicit mode-signature line (starting a new hymn mid-page)."""
    items = row['items']
    q_count = sum(1 for it in items if _is_quantity(it, family))
    if family == 'Neanes':
        has_prefix = any(it['code'] in (0xE2F1, 0xE2F0, 0xE2A8, 0xE2B0, 0xE2C0, 0xE2C8, 0xE2D8) for it in items)
        return has_prefix and q_count <= 2
    if family == 'EZ':
        has_prefix = any(it['font'] == 'EZSpecialII' and it['code'] == 0x68 for it in items)
        return has_prefix and q_count <= 2
    return False


def _is_header_row(row: dict, family: str) -> bool:
    """True when a row is a mode-signature / title line rather than a melody line."""
    if _is_mid_header_row(row, family):
        return True
    quantities = [it for it in row['items'] if _is_quantity(it, family)]
    if family == 'EZ' and len(quantities) == 1:
        # A small pitch cue can precede the tempo and martyria in a verse heading.
        cue = quantities[0]
        items = row['items']
        if (any(it['font'] == 'EZFthora' and it['code'] in EZ_FTHORA for it in items)
                and any(it['font'] == 'EZSpecialI' and chr(it['code']) in 'SaszxX'
                        and it['x0'] > cue['x1'] for it in items)
                and any(it['font'] == 'EZPsaltica' and it['code'] in EZ_MARTYRIA
                        and it['size'] > 1.25 * cue['size'] and it['x0'] > cue['x1'] for it in items)):
            return True
    return not quantities


def _has_ez_mode_signature(items: list[dict]) -> bool:
    """True when an EZ header item list holds a genuine mode signature rather than a decorative cross or confirming martyria."""
    return any(
        (it['font'] == 'EZSpecialII' and it['code'] in (0x68, 0x77, 0x57, 0x71, 0x70, 0x64, 0x65, 0x75, 0x45, 0x72, 0x47, 0x79, 0x67))
        or (it['font'] == 'EZOxeia' and it['code'] in EZOXEIA_MODE_NOTE)
        for it in items
    )


def _is_mid_martyria_row(row: dict, family: str) -> bool:
    """True when an EZ non-melody row (0 quantity neumes) is a standalone starting martyria line between stanzas."""
    if family != 'EZ' or _is_mid_header_row(row, family):
        return False
    items = row['items']
    if any(_is_quantity(it, family) for it in items):
        return False
    return any(
        (it['font'] in ('EZPsaltica', 'EZSpecialI') and it['code'] in EZ_MARTYRIA)
        or (it['font'] == 'EZOxeia' and it['code'] in EZOXEIA_MODE_NOTE)
        for it in items
    )


def _shorten_for_gorgon(note: dict) -> None:
    # The gorgon divides only the last beat. Keep the extension from an apli or dipli.
    if note.get('_antikenoma'):
        return
    if note.get('_dotted'):
        note['length'] = Fraction(3, 2)
    else:
        note['length'] = max(Fraction(1, 2), note['length'] - Fraction(1, 2))


def _attach_modifiers_and_emit(rows: list[dict], family: str, init_dia: int, init_scale: str,
                               init_ison: int | str | None = None,
                               explicit_pitch: bool = True,
                               stam_12tet: bool = False,
                               mode_label: str = '',
                               allow_intonation_reanchor: bool = False,
                               _reanchored: bool = False,
                               home_dia: int | None = None,
                               home_scale: str | None = None,
                               has_mode_header: bool = False) -> tuple[list[dict], dict]:
    """Walks all melody rows left-to-right and produces raw note/barline/martyria events."""
    events: list[dict] = []
    scale_name = 'diatonic_di' if (stam_12tet and init_scale == 'soft_chromatic') else init_scale
    _, alter_map = SCALES.get(scale_name, (0, {}))
    alter_map = dict(alter_map)
    cur_dia = init_dia
    cur_ison: int | str | None = init_ison
    cur_mode = mode_label
    cur_base_dia = init_dia
    h_dia = init_dia if home_dia is None else home_dia
    h_scale = scale_name if home_scale is None else ('diatonic_di' if (stam_12tet and home_scale == 'soft_chromatic') else home_scale)
    pending_bar = False
    pending_acc: int | None = None
    pending_gorgon_next = False
    pending_half_next = False
    pending_quarter_next = False
    first_martyria_anchor: tuple[int, int, bool] | None = None  # (raw_dia_before_snap, target_dia, exact_oct)
    mart_checks: list[tuple[int, int]] = []

    mel_rows_plain = [r for r in rows if not r.get('_mid_header') and not r.get('_mid_martyria') and r.get('items')]
    mel_dys = [
        mel_rows_plain[k + 1]['y'] - mel_rows_plain[k]['y']
        for k in range(len(mel_rows_plain) - 1)
        if 25.0 <= (mel_rows_plain[k + 1]['y'] - mel_rows_plain[k]['y']) <= 105.0
    ]
    med_mel_dy = sorted(mel_dys)[len(mel_dys) // 2] if mel_dys else 60.0
    body_left_x0 = min((min(it['x0'] for it in r['items']) for r in mel_rows_plain), default=90.0)
    first_mel_x0 = min(it['x0'] for it in mel_rows_plain[0]['items']) if mel_rows_plain else body_left_x0
    has_mid_mart = any(r.get('_mid_martyria') for r in rows)
    prev_mel_y: float | None = None

    for row_idx, row in enumerate(rows):
        if row.get('_mid_header'):
            new_dia, new_scale, new_mode, _ = _parse_mode_header(row['items'], family, '')
            if stam_12tet and new_scale == 'soft_chromatic':
                new_scale = 'diatonic_di'
            cur_dia = new_dia
            cur_base_dia = new_dia
            h_dia = new_dia
            h_scale = new_scale
            cur_mode = new_mode or cur_mode
            scale_name = new_scale
            _, alter_map = SCALES.get(scale_name, (0, {}))
            alter_map = dict(alter_map)
            cur_ison = None
            pending_bar = True
            pending_acc = None
            pending_gorgon_next = False
            pending_half_next = False
            pending_quarter_next = False
            prev_mel_y = None
            continue
        if row.get('_mid_martyria'):
            m_items = row['items']
            has_sl = any(it['font'] == 'EZPsaltica' and it['code'] == 0x2F for it in m_items)
            for it in m_items:
                if it['font'] == 'EZOxeia' and it['code'] in EZOXEIA_MODE_NOTE:
                    cur_dia = EZOXEIA_MODE_NOTE[it['code']]
                elif it['font'] in ('EZPsaltica', 'EZSpecialI') and it['code'] in EZ_MARTYRIA:
                    mdia = _ez_martyria_dia(it['code'], has_sl, it['font'])
                    if has_sl or it['font'] == 'EZSpecialI':
                        cur_dia = mdia
                    elif cur_dia % 7 != mdia % 7:
                        cur_dia = _snap_to_pitch_class(cur_base_dia, mdia % 7)
                elif it['font'] == 'EZFthora' and it['code'] in EZ_FTHORA:
                    scale_name = _resolve_ez_fthora(it['code'], cur_dia, scale_name)
                    if stam_12tet and scale_name == 'soft_chromatic':
                        scale_name = 'diatonic_di'
                    _, alter_map = SCALES.get(scale_name, (0, {}))
                    alter_map = dict(alter_map)
            pending_bar = True
            pending_acc = None
            pending_gorgon_next = False
            pending_half_next = False
            pending_quarter_next = False
            prev_mel_y = None
            continue
        items = row['items']
        if not items:
            continue
        med_size = sorted(it['size'] for it in items)[len(items) // 2]
        attach_tol = max(10.0, 0.45 * med_size)

        q_indices = [i for i, it in enumerate(items) if _is_quantity(it, family)]
        if not q_indices:
            continue
        row_x0 = min(it['x0'] for it in items)
        if (has_mode_header and not has_mid_mart and prev_mel_y is not None
                and (row['y'] - prev_mel_y) >= max(105.0, 1.85 * med_mel_dy)
                and first_mel_x0 >= body_left_x0 + 25.0
                and abs(row_x0 - first_mel_x0) <= 6.0
                and len(q_indices) >= 6):
            cur_dia = h_dia
            cur_base_dia = h_dia
            scale_name = h_scale
            _, alter_map = SCALES.get(scale_name, (0, {}))
            alter_map = dict(alter_map)
            pending_bar = True
            pending_acc = None
            pending_gorgon_next = False
            pending_half_next = False
            pending_quarter_next = False
        prev_mel_y = row['y']

        bound_mods: dict[int, list[dict]] = {qi: [] for qi in q_indices}
        standalone: dict[int, list[dict]] = {}

        for idx, it in enumerate(items):
            if idx in bound_mods:
                continue
            fn, cd = it['font'], it['code']
            is_bar = (family == 'Neanes' and cd in NEANES_BARLINES) or (family == 'EZ' and _is_ez_barline(fn, cd))
            is_mart = (family == 'Neanes' and cd in NEANES_MARTYRIA) or (family == 'EZ' and fn in ('EZPsaltica', 'EZSpecialI') and cd in EZ_MARTYRIA)
            is_high_mart_mark = (family == 'EZ' and fn == 'EZPsaltica' and cd == 0x2F)
            # The zero-width dot in EZSpecialI is a dotted digorgon above a hyporrhoe.
            if family == 'EZ' and fn == 'EZSpecialI' and cd == 0x2E and it['x1'] - it['x0'] < 0.2 * it['size']:
                is_mart = False
            if is_bar or is_mart or is_high_mart_mark:
                if family == 'EZ':
                    prev_q = [qi for qi in q_indices if items[qi]['x0'] < it['x0'] - 0.05 or (abs(items[qi]['x0'] - it['x0']) <= 0.05 and qi < idx)]
                else:
                    prev_q = [qi for qi in q_indices if items[qi]['x0'] <= it['x0'] + 2.0]
                slot = prev_q[-1] if prev_q else -1
                standalone.setdefault(slot, []).append(it)
                continue
            if family == 'EZ':
                # In St. Anthony's EZ fonts, ALL combining marks (klasma a/A, dipli k/K, gorgon S/s/0xF8,
                # isons EZSpecialII, fthorai EZFthora) are zero-width backstrike glyphs typed immediately
                # AFTER their host neume (so x0 == prev_neume.x1). Use strict x0/stream-order check so a
                # tightly-kerned following neume (0.0-0.8 pt away) never steals the preceding backstrike!
                prev_q = [qi for qi in q_indices if items[qi]['x0'] < it['x0'] - 0.05 or (abs(items[qi]['x0'] - it['x0']) <= 0.05 and qi < idx)]
                if prev_q:
                    bound_mods[prev_q[-1]].append(it)
                else:
                    bound_mods[q_indices[0]].append(it)
                continue
            # Neanes: above-neume accidentals (0xE200..0xE205) sit at the right edge of their host note
            # (sometimes right before the next neume's x0); bind to the preceding quantity neume!
            if cd in NEANES_ACCIDENTAL:
                prev_q = [qi for qi in q_indices if items[qi]['x0'] <= it['x0'] + 1.0]
                if prev_q:
                    bound_mods[prev_q[-1]].append(it)
                continue
            # Other Neanes modifiers (klasma, gorgon, ison, fthora): first prefer any quantity neume whose
            # horizontal span [x0 - 2, x1 + 3] encloses this modifier (crucial for wide compounds like 0xE08B!),
            # otherwise bind to the nearest quantity neume within tolerance.
            enclosing = [qi for qi in q_indices if items[qi]['x0'] - 2.0 <= it['cx'] <= items[qi]['x1'] + 3.0]
            if enclosing:
                bound_mods[enclosing[-1]].append(it)
            else:
                nearest_q = min(q_indices, key=lambda qi: abs(items[qi]['cx'] - it['cx']))
                max_tol = attach_tol * (3.2 if cd in NEANES_FTHORA else 2.2)
                if abs(items[nearest_q]['cx'] - it['cx']) <= max_tol:
                    bound_mods[nearest_q].append(it)

        # Handle any barline/martyria at the very start of the row (slot -1)
        for st_it in standalone.get(-1, []):
            fn, cd = st_it['font'], st_it['code']
            if family == 'Neanes' and cd in NEANES_BARLINES:
                pending_bar = True
            elif family == 'EZ' and _is_ez_barline(fn, cd):
                pending_bar = True
            elif family == 'Neanes' and cd in NEANES_MARTYRIA:
                pending_bar = True
                cur_dia = _snap_to_pitch_class(cur_dia, NEANES_MARTYRIA[cd] % 7)
            elif family == 'EZ' and fn in ('EZPsaltica', 'EZSpecialI') and cd in EZ_MARTYRIA:
                pending_bar = True
                cur_dia = _snap_to_pitch_class(cur_dia, EZ_MARTYRIA[cd] % 7)

        for qi in q_indices:
            it = items[qi]
            fn, cd = it['font'], it['code']
            mods = bound_mods[qi]
            # A short divider separates the first two notes of these compounds.
            inner_bar = (family == 'EZ'
                         and (fn, cd) in (('EZPsaltica', 0x5F), ('EZSpecialI', 0x79), ('EZSpecialI', 0x6F))
                         and any(m['font'] == 'EZPsaltica' and m['code'] == 0x6A for m in mods))
            if family == 'Neanes':
                steps = NEANES_STEPS[cd]
            elif fn == 'EZSpecialI':
                steps = EZ_SPEC1_STEPS[cd]
            elif fn == 'EZSpecialII':
                steps = EZ_SPEC2_STEPS[cd]
            else:
                steps = EZ_STEPS[cd]

            # Extract modifiers bound to this host neume
            times: list[str] = []
            if family == 'EZ' and fn == 'EZPsaltica' and cd in EZ_PRECOMP_DUR:
                times.append(EZ_PRECOMP_DUR[cd])
            if (family == 'EZ' and fn == 'EZPsaltica' and cd == 0x6F
                    and any(m['font'] == 'EZOxeia' and m['code'] == 0x47 for m in mods)):
                # The argon divides the first beat and adds one beat to the final note.
                times.append('argon_gorgon')
            local_acc = pending_acc
            pending_acc = None
            add_step = 0
            has_running_e219 = False
            has_explicit_fthora = False
            ez_varia_gorgon = (
                family == 'EZ'
                and any(m['font'] == 'EZPsaltica' and m['code'] == 0x22 for m in mods)
                and any(m['font'] == 'EZPsaltica' and m['code'] == 0x3B for m in mods)
            )
            consumed_varia_gorgon = False

            for m in mods:
                mfn, mcd = m['font'], m['code']
                if family == 'Neanes':
                    if mcd == 0xE219:
                        has_running_e219 = True
                    elif mcd in NEANES_TIME:
                        times.append(NEANES_TIME[mcd])
                    elif mcd in NEANES_FTHORA:
                        host_dia_est = cur_dia + (steps[0] if steps else 0)
                        scale_name = _resolve_neanes_fthora(mcd, host_dia_est, scale_name)
                        _, alter_map = SCALES.get(scale_name, (0, {}))
                        alter_map = dict(alter_map)
                    elif mcd in NEANES_ACCIDENTAL:
                        local_acc = NEANES_ACCIDENTAL[mcd]
                    elif mcd in NEANES_ISON:
                        cur_ison = NEANES_ISON[mcd]
                else:
                    if mfn == 'EZPsaltica' and mcd in EZ_ADD_STEP:
                        add_step += EZ_ADD_STEP[mcd]
                    elif mfn == 'EZPsaltica' and mcd in EZ_TIME:
                        if ez_varia_gorgon and not consumed_varia_gorgon and mcd == 0x3B:
                            consumed_varia_gorgon = True
                            times.append('varia_gorgon_next')
                            continue
                        t_kind = EZ_TIME[mcd]
                        # A lower gorgon on this compound joins its first note to the previous beat.
                        if fn == 'EZSpecialI' and cd == 0x6F and mcd == 0x73:
                            t_kind = 'gorgon_first_pair'
                        if mcd == 0x91 and cd != 0x51:
                            t_kind = 'klasma'
                        if t_kind == 'digorgon_1note':
                            t_kind = 'digorgon' if len(steps) == 1 else 'gorgon'
                        times.append(t_kind)
                    elif mfn == 'EZSpecialI' and mcd in EZ_SPEC1_TIME:
                        # Full-width S and a are tempo signs. Their narrow forms change the note duration.
                        if mcd in (0x53, 0x61) and m['x1'] - m['x0'] >= 0.45 * m['size']:
                            continue
                        times.append(EZ_SPEC1_TIME[mcd])
                    elif mfn == 'EZFthora' and mcd in EZ_ACCIDENTAL:
                        if mcd in EZ_MICRO_SHARP:
                            # 2-morion attraction sharps ('+', '=') sharpen D/F/G/C/A, never Vou (E) or Zo (B);
                            # keep on 2-note compounds when the second note is alterable (e.g. hyporrhoe E4 -> D#4).
                            target_pc0 = (cur_dia + (steps[0] if steps else 0)) % 7
                            target_pc1 = (cur_dia + steps[0] + steps[1]) % 7 if len(steps) >= 2 else target_pc0
                            if target_pc0 not in (2, 6) or target_pc1 not in (2, 6):
                                local_acc = EZ_ACCIDENTAL[mcd]
                        else:
                            local_acc = EZ_ACCIDENTAL[mcd]
                    elif mfn == 'EZFthora' and mcd in EZ_FTHORA:
                        # On ascending 2-note kentemata compounds (e.g. 'P' 0,+1), upper fthora '_'/'{' lands on the top note
                        host_dia_est = cur_dia + (sum(steps) if (len(steps) == 2 and steps[-1] > 0 and mcd in (0x5F, 0x7B)) else (steps[0] if steps else 0))
                        has_explicit_fthora = True
                        scale_name = _resolve_ez_fthora(mcd, host_dia_est, scale_name)
                        if stam_12tet and scale_name == 'soft_chromatic':
                            scale_name = 'diatonic_di'
                        _, alter_map = SCALES.get(scale_name, (0, {}))
                        alter_map = dict(alter_map)
                    elif mfn == 'EZSpecialII' and mcd in EZSPEC2_ISON:
                        cur_ison = EZSPEC2_ISON[mcd]

            # Neanes syneches elaphron (0xE025), syneches elaphron + kentemata (0xE08B), and 0xF008 flourish
            if family == 'Neanes' and cd in (0xE025, 0xE08B, 0xF008):
                if cd == 0xE025:
                    times.append('gorgon')
                elif cd == 0xF008:
                    times.append('flourish_f008')
                else:
                    times.append('gorgon_first_pair')
            # EZSpecialI 'y'/'t' (syneches elaphron + kentemata, -1, -1, +1) -> gorgon on (prev, first)
            if family == 'EZ' and fn == 'EZSpecialI' and cd in (0x79, 0x74):
                times.append('gorgon_first_pair')
            # EZ combining kentema '~' adds +1 to preceding neume's first step ('1'+'~' -> +2, 'O'+'~' -> (+2, +1))
            if add_step and steps:
                steps = (steps[0] + add_step,) + steps[1:]

            # Emit 1, 2, or 3 notes for this neume
            # On 2-note compounds (e.g. hyporrhoe E4 -> D#4 with low diesis '}'), avoid placing a sharp on E/B
            # or a flat on C/F when the second note of the compound is the alterable pitch!
            acc_target_idx = 0
            if local_acc is not None and len(steps) >= 2:
                pc0 = (cur_dia + steps[0]) % 7
                pc1 = (cur_dia + steps[0] + steps[1]) % 7
                if (local_acc > 0 and pc0 in (2, 6) and pc1 not in (2, 6)) or (local_acc < 0 and pc0 in (0, 3) and pc1 not in (0, 3)):
                    acc_target_idx = 1
            is_standalone_kentemata = (family == 'Neanes' and cd in (0xE080, 0xE081)) or (family == 'EZ' and fn == 'EZPsaltica' and cd == 0x60)
            emitted_indices: list[int] = []
            for s_idx, delta in enumerate(steps):
                cur_dia += delta
                step_l, alt, oct_, midi = _dia_to_pitch(cur_dia, alter_map, local_acc if s_idx == acc_target_idx else None)
                ev = {
                    'row': row_idx,
                    'x0': it['x0'],
                    'x1': it['x1'],
                    'cx': it['cx'],
                    'y': row['y'],
                    'dia': cur_dia,
                    'step': step_l,
                    'alter': alt,
                    'octave': oct_,
                    'midi': midi,
                    'length': Fraction(1),
                    'bar_before': (pending_bar and s_idx == 0) or (inner_bar and s_idx == 1),
                    'ison_mark': cur_ison,
                    'melisma_cont': (s_idx > 0) or is_standalone_kentemata,
                    'scale': scale_name,
                    '_mode': cur_mode,
                    '_base_dia': cur_base_dia,
                    '_explicit_pitch_mod': (local_acc is not None and s_idx == acc_target_idx) or has_explicit_fthora,
                    'lyric': None,
                }
                pending_bar = False
                events.append(ev)
                emitted_indices.append(len(events) - 1)

            # Apply pending gorgon from a preceding gorgon_next or turn_gorgon_next
            first_i = emitted_indices[0]
            last_i = emitted_indices[-1]
            if pending_gorgon_next:
                pending_gorgon_next = False
                if first_i > 0:
                    events[first_i - 1]['length'] = Fraction(1, 2)
                events[first_i]['length'] = Fraction(1, 2)
            elif pending_half_next:
                pending_half_next = False
                events[first_i]['length'] = Fraction(1, 2)
            elif pending_quarter_next:
                pending_quarter_next = False
                events[first_i]['length'] = Fraction(1, 4)

            # Apply temporal modifiers to the emitted note(s) and predecessor!
            # An antikenoma changes the ornament. Keep the written klasma or hapli.
            has_antikenoma = 'antikenoma' in times and 'klasma' not in times and 'hapli' not in times
            if 'half_self' in times:
                events[last_i]['length'] = Fraction(1, 2)
                events[last_i]['_half_self'] = True
            if 'klasma' in times:
                events[last_i]['length'] += Fraction(1)
            if 'dipli' in times:
                events[last_i]['length'] += Fraction(2)
            if 'tripli' in times:
                events[last_i]['length'] += Fraction(3)
            if 'argon' in times:
                events[last_i]['length'] += Fraction(1)
            # On these compounds the gorgon divides the previous beat and the first note.
            # The hapli extends the second note. Preserve any hold on the previous beat.
            first_pair = family == 'Neanes' and cd in (0xE082, 0xE023, 0xF009, 0xE025)
            if first_pair and len(emitted_indices) == 2 and 'gorgon' in times and 'hapli' in times:
                events[last_i]['length'] += Fraction(1)
            # Both signs on a single note give a dotted gorgon.
            elif 'gorgon' in times and ('parestigmene' in times or 'hapli' in times) and not has_antikenoma:
                times = [t for t in times if t not in ('gorgon', 'parestigmene', 'hapli')] + ['gorgon_dot_r']
            elif 'hapli' in times and 'gorgon' not in times and 'parestigmene' not in times and not has_antikenoma:
                events[last_i]['length'] += Fraction(1)

            # On a running elaphron with kentemata, the dotted gorgon divides the last pair.
            if ('heteron_2note' in times
                    and (len(emitted_indices) == 2 or len(emitted_indices) == 3 and 'gorgon_first_pair' in times)):
                events[emitted_indices[-2]]['length'] = Fraction(1, 4)
                events[last_i]['length'] = Fraction(3, 4)
            if 'flourish_f008' in times:
                if first_i > 0:
                    events[first_i - 1]['length'] = Fraction(1, 2)
                for ei_f in emitted_indices:
                    events[ei_f]['length'] = Fraction(1, 2)
                pending_gorgon_next = True
            if 'gorgon_first_pair' in times and first_i > 0:
                _shorten_for_gorgon(events[first_i - 1])
                events[first_i]['length'] = Fraction(1, 2)
            if 'argon_gorgon' in times:
                if len(emitted_indices) == 2 and first_i > 0:
                    _shorten_for_gorgon(events[first_i - 1])
                    events[first_i]['length'] = Fraction(1, 2)
                    if not has_antikenoma:
                        events[last_i]['length'] += Fraction(1)
                elif first_i > 0:
                    events[first_i - 1]['length'] = Fraction(1, 2)
                    events[first_i]['length'] = Fraction(3, 2)
            if 'varia_gorgon_next' in times:
                events[last_i]['length'] = Fraction(3, 2)
                events[last_i]['_dotted'] = True
                pending_half_next = True
            if 'turn_gorgon_next' in times:
                pending_half_next = True
                has_antikenoma = True
            if 'gorgon_next' in times:
                pending_gorgon_next = True
            elif 'gorgon_dot_l' in times:
                if first_i > 0:
                    events[first_i - 1]['length'] = Fraction(3, 2)
                events[first_i]['length'] = Fraction(1, 2)
            elif 'gorgon_dot_r' in times:
                if first_i > 0:
                    # The dotted gorgon divides the last beat. Keep the two beats from a dipli.
                    previous = events[first_i - 1]
                    if previous['length'] >= 3:
                        _shorten_for_gorgon(previous)
                    else:
                        previous['length'] = Fraction(1, 2)
                events[first_i]['length'] = Fraction(3, 2)
            elif ('digorgon_triplet' in times or 'digorgon_left' in times) and len(emitted_indices) == 2:
                # The preceding note and both notes of the compound share the last beat.
                part = Fraction(1, 4) if 'digorgon_left' in times else Fraction(1, 3)
                if first_i > 0:
                    prev = events[first_i - 1]
                    prev['length'] = max(1 - 2 * part, prev['length'] - 2 * part)
                events[first_i]['length'] = part
                events[last_i]['length'] += part - 1
            elif 'digorgon' in times:
                if family == 'EZ' and len(emitted_indices) == 1:
                    # Single-note EZ digorgon sits on the middle note of a 3-note figure (prev=0.5, curr=0.25, next=0.25)
                    if first_i >= 1:
                        events[first_i - 1]['length'] = Fraction(1, 2)
                    events[first_i]['length'] = Fraction(1, 4)
                    pending_quarter_next = True
                else:
                    end_i = last_i if family == 'EZ' else first_i
                    if end_i >= 2:
                        events[end_i - 2]['length'] = Fraction(1, 2)
                        events[end_i - 1]['length'] = Fraction(1, 4)
                        events[end_i]['length'] = Fraction(1, 4)
            elif 'trigorgon' in times:
                if len(emitted_indices) == 2:
                    events[first_i]['length'] = Fraction(1, 4)
                    events[last_i]['length'] = Fraction(3, 4)
                elif first_i >= 3:
                    for k in range(first_i - 3, first_i + 1):
                        events[k]['length'] = Fraction(1, 4)
            elif 'gorgon' in times or ('gorgon_nobar' in times and not events[first_i].get('bar_before')):
                if len(emitted_indices) == 3:
                    # 3-note compound (e.g. 0xE08B with trailing 0xE0F0): gorgon on (second, third)!
                    events[emitted_indices[1]]['length'] = Fraction(1, 2)
                    events[emitted_indices[2]]['length'] = Fraction(1, 2)
                elif len(emitted_indices) == 2:
                    first_half = first_pair or \
                                 (family == 'EZ' and ((fn == 'EZPsaltica' and cd in (0x6F, 0x29, 0x5F)) or (fn == 'EZSpecialI' and cd in (0x47, 0x4F))))
                    if first_half and first_i > 0:
                        previous = events[first_i - 1]
                        if (family == 'EZ' and fn == 'EZPsaltica' and cd == 0x5F
                                and previous.get('_half_self') and not events[first_i]['bar_before']):
                            # The gorgon divides the last beat of the held petasti.
                            previous['length'] = Fraction(3, 2)
                        else:
                            _shorten_for_gorgon(previous)
                        events[first_i]['length'] = Fraction(1, 2)
                    else:
                        events[first_i]['length'] = Fraction(1, 2)
                        events[last_i]['length'] = Fraction(1, 2)
                else:
                    # The preceding note can be on the previous page.
                    if first_i > 0:
                        _shorten_for_gorgon(events[first_i - 1])
                    events[first_i]['length'] = Fraction(1, 2)

            if 'parestigmene' in times:
                events[last_i]['_dotted'] = True
            if has_antikenoma:
                events[last_i]['_antikenoma'] = True

            # Handle barlines and inline martyriai immediately following this neume!
            slot_items = standalone.get(qi, [])
            has_high_oct = any(s['font'] == 'EZPsaltica' and s['code'] == 0x2F for s in slot_items)
            for st_it in slot_items:
                sfn, scd = st_it['font'], st_it['code']
                if (family == 'Neanes' and scd in NEANES_BARLINES) or (family == 'EZ' and _is_ez_barline(sfn, scd)):
                    pending_bar = True
                elif (family == 'Neanes' and scd in NEANES_MARTYRIA) or (family == 'EZ' and sfn in ('EZPsaltica', 'EZSpecialI') and scd in EZ_MARTYRIA):
                    target_dia = NEANES_MARTYRIA[scd] if family == 'Neanes' else _ez_martyria_dia(scd, has_high_oct, sfn)
                    exact_oct = has_high_oct or (family == 'EZ' and sfn == 'EZSpecialI' and scd in (0x6D, 0x2C, 0x2E))
                    if first_martyria_anchor is None and events:
                        first_martyria_anchor = (cur_dia, target_dia, exact_oct)
                    if len(mart_checks) < 2 and events:
                        mart_checks.append((cur_dia, target_dia))
                    snapped = _snap_to_pitch_class(cur_dia, target_dia % 7)
                    if snapped != cur_dia:
                        if abs(snapped - cur_dia) <= 2:
                            cur_dia = snapped
                            step_l, alt, oct_, midi = _dia_to_pitch(cur_dia, alter_map)
                            events[-1].update(dia=cur_dia, step=step_l, alter=alt, octave=oct_, midi=midi)
                    pending_bar = True

    # Two-pass pitch re-anchoring:
    # 1) When the page lacked an explicit header base pitch, re-run from init_dia + shift so ALL notes
    #    (before and after the first martyria) and contextual fthorai resolve at the true pitch!
    # 2) On a fresh EZ header page whose chanter intonation ends a fourth/fifth (±3 steps) away from the
    #    written mode base (e.g. Tone 1 Tetraphonos Intonation #1 ending on Di=32 with Pa=29 header),
    #    re-run when the first two independent inline martyriai both confirm the exact same ±3 shift.
    if not _reanchored and events:
        reanchor_shift = 0
        if not explicit_pitch and first_martyria_anchor is not None:
            raw_dia, target_dia, exact_oct = first_martyria_anchor
            if exact_oct:
                sh = target_dia - raw_dia
                if 0 < abs(sh) <= 6:
                    reanchor_shift = sh
            elif raw_dia % 7 != target_dia % 7:
                sh = _snap_to_pitch_class(raw_dia, target_dia % 7) - raw_dia
                if 0 < abs(sh) <= 3:
                    reanchor_shift = sh
        elif family == 'EZ' and allow_intonation_reanchor and len(mart_checks) >= 2:
            sh1 = _snap_to_pitch_class(mart_checks[0][0], mart_checks[0][1] % 7) - mart_checks[0][0]
            sh2 = _snap_to_pitch_class(mart_checks[1][0], mart_checks[1][1] % 7) - mart_checks[1][0]
            if abs(sh1) == 3 and sh1 == sh2 and 28 <= init_dia + sh1 <= 34:
                reanchor_shift = sh1
        if reanchor_shift != 0:
            return _attach_modifiers_and_emit(
                rows, family, init_dia + reanchor_shift, init_scale, init_ison,
                explicit_pitch=True, stam_12tet=stam_12tet, mode_label=mode_label,
                allow_intonation_reanchor=False, _reanchored=True,
            )

    # Chrysanthine unwritten Zo (B4 = 34) attraction rule (applies to both Neanes and EZ):
    #   - In Tone 1 / Plagal 1 (diatonic_pa), Zo is natural (B4) when ascending to Ni' (C5+), or as an upper neighbor returning to Ni'.
    #   - In Plagal 2 / Tone 6 (hard_chromatic_pa/di), Zo is natural (B4) when ascending through Ke -> Zo -> Ni'+ (C5+).
    #   - In Plagal 4 on Ni (diatonic_ni, base 28), Zo is flattened (Bb4) when acting as a strict upper-neighbor peak.
    if events:
        n_evs = len(events)
        for idx_e, ev in enumerate(events):
            if ev['dia'] != 34 or ev.get('_explicit_pitch_mod'):
                continue
            prev_d = events[idx_e - 1]['dia'] if idx_e > 0 else 34
            next_d = events[idx_e + 1]['dia'] if idx_e + 1 < n_evs else 34
            sc = ev['scale']
            if sc == 'diatonic_pa' or (sc == 'diatonic_ga' and ev.get('_mode') in ('Plagal 1', 'Tone 5', 'Tone 1')):
                if next_d >= 35 or (prev_d >= 35 and next_d >= 34):
                    ev['alter'] = 0
                    ev['midi'] = 71
            elif sc in ('hard_chromatic_pa', 'hard_chromatic_di') and prev_d < 34 and next_d >= 35:
                next_alt = events[idx_e + 1]['alter'] if idx_e + 1 < n_evs else 0
                if next_alt == 0:
                    ev['alter'] = 0
                    ev['midi'] = 71
            elif family == 'EZ' and sc == 'diatonic_ni' and (ev.get('_base_dia') == 28 or ev.get('_mode') in ('Plagal 4', 'Tone 8')):
                if prev_d < 34 and next_d < 34:
                    ev['alter'] = -1
                    ev['midi'] = 70

    end_state = {'dia': cur_dia, 'scale': scale_name, 'ison': cur_ison}
    return events, end_state


_CID_TOKEN_RE = re.compile(r'\(cid:\d+\)')
_BYZ_FOOTER_PHRASES = (
    '©', 'copyright', 'rights reserved', 'all other rights', 'permission is granted',
    'duplicate for', 'liturgical use', 'department of liturgical', 'www.', 'http://', 'https://',
    'oca.org', 'antiochian.org', 'antiochian orthodox', 'archdiocese of north america',
    'stanthonysmonastery', 'public domain', '.org/', '.com/', 'used by permission',
    'used with permission',
)


def _clean_byz_lyric_word(raw_text: str, fontname: str = '') -> str:
    cleaned = _CID_TOKEN_RE.sub('', raw_text or '')
    cleaned = ''.join(ch for ch in cleaned if not ('\ue000' <= ch <= '\uf8ff'))
    return normalize_lyric(cleaned, fontname)


def _is_byz_footer_band(band: list[dict]) -> bool:
    joined = ' '.join(w['text'] for w in band).strip().lower()
    if any(p in joined for p in _BYZ_FOOTER_PHRASES):
        return True
    if '@' in joined and any(ext in joined for ext in ('.com', '.org', '.net', '.edu')):
        return True
    return False


def _attach_lyrics(events: list[dict], rows: list[dict], words: list[dict]) -> None:
    """Pairs English lyric syllables beneath each Byzantine neume row with their host notes."""
    if not events or not rows or not words:
        return
    by_row: dict[int, list[dict]] = {}
    for ev in events:
        by_row.setdefault(ev['row'], []).append(ev)

    previous = None
    for row_idx, row in enumerate(rows):
        row_evs = [ev for ev in by_row.get(row_idx, []) if not ev.get('melisma_cont')]
        if not row_evs:
            continue
        ry = row['y']
        rtop = row.get('top', ry - 20.0)
        rsize = row.get('size', 20.0)
        next_ry = rows[row_idx + 1]['y'] if row_idx + 1 < len(rows) else ry + 60.0
        next_top = rows[row_idx + 1].get('top', next_ry - 20.0) if row_idx + 1 < len(rows) else ry + 60.0
        max_dy = min(44.0, max(18.0, (next_ry - ry) * 0.72))
        top_lo = min(ry - 4.0, rtop + 0.35 * rsize)
        top_hi = min(ry + max_dy, next_top - 2.0)
        cands = [dict(w, text=_clean_byz_lyric_word(w['text'], w.get('fontname', '')))
                 for w in words if top_lo <= w['top'] <= top_hi and w['bottom'] >= ry - 2.0]
        # A lyric extender helps locate a short line of text above the next verse heading.
        # The syllable check below excludes the extender from the notes.
        cands = [w for w in cands if (has_lyric_letters(w['text'])
                 or (w.get('fontname', '').rsplit('+', 1)[-1] == 'EZOmega' and w['text'].startswith('_')))
                 and 'www.' not in w['text'].lower() and 'http' not in w['text'].lower()]
        if not cands:
            continue
        # Cluster candidates into horizontal y-bands and drop copyright/footer bands before picking the lyric line.
        cands_sorted = sorted(cands, key=lambda w: (w['top'], w['x0']))
        ybands: list[list[dict]] = []
        for w in cands_sorted:
            if ybands and abs(w['top'] - ybands[-1][-1]['top']) <= 8.0:
                ybands[-1].append(w)
            else:
                ybands.append([w])
        ybands = [b for b in ybands if not _is_byz_footer_band(b)]
        if not ybands:
            continue
        best_band = max(ybands, key=lambda b: (len(b), -b[0]['top']))
        wy_med = sorted(w['top'] for w in best_band)[len(best_band) // 2]
        rwords = sorted([w for w in cands if abs(w['top'] - wy_med) <= 10.0], key=lambda w: w['x0'])
        if len(rwords) < 1 or _is_byz_footer_band(rwords):
            continue
        # Merge illuminated Neanes drop-cap initial (large single letter aligned at baseline to rwords[0])
        if row_idx == 0 and rwords:
            first_w = rwords[0]
            # A hyphen after a large initial can carry the first syllable on its own note.
            dash = max((w for w in words if w['x1'] <= first_w['x0']
                        and abs(w['bottom'] - first_w['bottom']) <= 3.0
                        and w.get('fontname', '').rsplit('+', 1)[-1] == 'EZOmega'
                        and normalize_lyric(w['text'], w['fontname']) == '-'), key=lambda w: w['x1'], default=None)
            if dash:
                first_w = dict(dash, text='-')
            drop_cands = [
                w for w in words
                if len(w['text'].strip()) == 1 and w['text'].strip().isalpha()
                and w['top'] < first_w['top'] - 10.0
                and abs(w['bottom'] - first_w['bottom']) <= 8.0
                and -4.0 <= first_w['x0'] - w['x1'] <= 36.0
            ]
            if drop_cands:
                dc = min(drop_cands, key=lambda w: abs(first_w['x0'] - w['x1']))
                if dash:
                    # The initial starts at the left of the first note. The hyphen can lie over the next note.
                    first_w = dict(first_w, x0=dc['x1'])
                    rwords.insert(0, first_w)
                rwords[0] = dict(first_w, text=dc['text'].strip() + first_w['text'])

        # Assign each syllable to the nearest primary note in the row (monotonically preferred)
        used_evs: set[int] = set()
        for wd in rwords:
            raw = wd['text'].strip()
            clean = raw.strip('-–—_*†‡§')
            # The punctuation at the end of a lyric extender belongs to the previous syllable.
            if raw.startswith('_') and clean in (',', '.', ':', ';', '!', '?'):
                if previous and previous['row'] >= row_idx - 1 and not previous['lyric'].endswith(clean):
                    previous['lyric'] += clean
                    verse, _, syllable = previous['lyrics_all'][0]
                    previous['lyrics_all'] = [(verse, previous['lyric'], syllable)]
                continue
            if not clean:
                continue
            wmid = (wd['x0'] + wd['x1']) / 2
            best_i = None
            best_d = 28.0
            for ei, ev in enumerate(row_evs):
                if ei in used_evs:
                    continue
                d = min(abs(ev['cx'] - wmid), abs(ev['x0'] - wd['x0']))
                if d < best_d:
                    best_d = d
                    best_i = ei
            if best_i is not None:
                used_evs.add(best_i)
                ev = row_evs[best_i]
                ev['lyric'] = clean
                # Infer MusicXML syllabic tag from leading/trailing hyphen
                lead = raw.startswith(('-', '–', '—'))
                trail = raw.endswith(('-', '–', '—'))
                syl_type = 'middle' if (lead and trail) else ('begin' if trail else ('end' if lead else 'single'))
                ev['lyrics_all'] = [(1, clean, syl_type)]
                previous = ev


def _final_pitch_cue(rows: list[dict], events: list[dict], directions: list[dict]) -> bool:
    """Check for an isolated pitch cue after a sung cadence."""
    if len(events) < 2:
        return False
    last, cue = events[-2:]
    row = rows[cue['row']]
    if (last['row'] != cue['row'] or not cue['bar_before'] or cue['lyric'] or cue['length'] != 1
            or last['length'] < 2 or cue['x0'] - last['x1'] < 4 * row['size']):
        return False
    # Keep any note that has its own direction. A repeat after the verse belongs to the cadence.
    if any(d.get('_event') == len(events) - 1 for d in directions):
        return False
    if not any(d['mark'] == 'repeat' and d['staff'] == cue['row'] and '_event' not in d for d in directions):
        return False
    if not any(e['lyric'] for e in events if e['row'] == cue['row']):
        return False
    signs = [it['x0'] for it in row['items'] if it['font'] == 'EZPsaltica' and it['code'] in EZ_MARTYRIA]
    return any(last['x0'] < x < cue['x0'] for x in signs) and any(x >= cue['x1'] for x in signs)


_STD_NOTE_DURS: tuple[Fraction, ...] = (
    Fraction(4), Fraction(3), Fraction(2), Fraction(3, 2), Fraction(1),
    Fraction(3, 4), Fraction(1, 2), Fraction(1, 4),
)


def _split_std_durs(length: Fraction) -> list[Fraction]:
    """Splits a long or compound duration into standard MusicXML/ABC note values."""
    rem = length
    out: list[Fraction] = []
    for unit in _STD_NOTE_DURS:
        while rem >= unit:
            out.append(unit)
            rem -= unit
    if rem > 0:
        out.append(rem)
    return out


def _with_ez_rests(rows: list[dict], events: list[dict]) -> list[dict]:
    # A leimma adds one silent beat. Keep the note indices for lyrics and repeats.
    rests = {}
    # A martyria can end the row before a rest at the start of the next row.
    boundary = False
    for i, row in enumerate(rows):
        if row.get('_mid_header') or row.get('_mid_martyria'):
            boundary = True
            continue
        previous_rest = None
        for item in row['items']:
            # Each EZSpecialI dot after the leimma adds one beat.
            if previous_rest and item['font'] == 'EZSpecialI' and item['code'] == 0x6A:
                previous_rest['length'] += 1
                continue
            previous_rest = None
            if _is_quantity(item, 'EZ'):
                boundary = False
            elif (_is_ez_barline(item['font'], item['code'])
                  or (item['font'] == 'EZPsaltica' and item['code'] in EZ_MARTYRIA)):
                boundary = True
            elif item['font'] == 'EZPsaltica' and item['code'] == 0x7C:
                x = item['cx']
                previous_rest = rests.setdefault((i, x), dict(row=i, cx=x, rest=True,
                                                              length=Fraction(1), bar_before=boundary))
                boundary = False
    if not rests:
        return events
    result = list(events)
    result.extend(rests.values())
    result.sort(key=lambda ev: (ev['row'], ev['cx']))
    return result


def _build_bars_and_ison(events: list[dict], key_fifths: int, alter_map_init: dict[str, int]) -> tuple[list[list[dict]], dict[int, str], list[dict]]:
    """Splits events into MusicXML measures and builds an optional Ison part."""
    melody_bars: list[dict] = []
    ison_bars: list[dict] = []
    flat_notes: list[dict] = []

    # Group events into bars using bar_before markers (cap bar length at 16 beats so notation tools stay happy)
    bar_groups: list[list[dict]] = []
    cur_bar: list[dict] = []
    cur_beats = Fraction(0)
    for ev in events:
        if cur_bar and (ev.get('bar_before') and cur_beats >= Fraction(2) or cur_beats >= Fraction(16)):
            bar_groups.append(cur_bar)
            cur_bar = []
            cur_beats = Fraction(0)
        cur_bar.append(ev)
        cur_beats += ev['length']
    if cur_bar:
        bar_groups.append(cur_bar)

    has_any_ison = any(ev.get('ison_mark') is not None for ev in events)
    prev_ison_note: dict | None = None

    for b_idx, grp in enumerate(bar_groups):
        bar_notes: list[dict] = []
        bar_rests: list[dict] = []
        bar_ison: list[dict] = []
        onset = Fraction(0)
        # Track runs of identical ison within this bar so ison holds smoothly as tied notes!
        ison_runs: list[tuple[Fraction, Fraction, int | str | None, dict]] = []

        for ev in grp:
            if ev.get('rest'):
                bar_rests.append(dict(onset=onset, length=ev['length'], voice=1, x=ev['cx']))
                onset += ev['length']
                continue
            n_dict = {
                'onset': onset,
                'length': ev['length'],
                'midi': ev['midi'],
                'step': ev['step'],
                'alter': ev['alter'],
                'octave': ev['octave'],
                'voice': 1,
                'x': ev['cx'],
                'tie_start': False,
                'tie_stop': False,
            }
            if ev.get('lyric'):
                n_dict['lyric'] = ev['lyric']
            if ev.get('lyrics_all'):
                n_dict['lyrics'] = ev['lyrics_all']
            bar_notes.append(n_dict)
            flat_notes.append(dict(n_dict, staff=ev['row'], bar=b_idx,
                                   onset=float(onset), length=float(ev['length']), ison=False))

            if has_any_ison:
                im = ev.get('ison_mark')
                if im == 'unison':
                    ison_runs.append((onset, ev['length'], 'unison', n_dict))
                elif isinstance(im, int):
                    if ison_runs and ison_runs[-1][2] == im and ison_runs[-1][0] + ison_runs[-1][1] == onset:
                        o0, l0, m0, ref0 = ison_runs[-1]
                        ison_runs[-1] = (o0, l0 + ev['length'], m0, ref0)
                    else:
                        ison_runs.append((onset, ev['length'], im, ev))
            onset += ev['length']

        melody_bars.append({'notes': bar_notes, 'clef': 'G', 'key': key_fifths})

        if bar_rests:
            melody_bars[-1]['rests'] = bar_rests

        if has_any_ison:
            for r_on, r_len, r_mark, r_ref in ison_runs:
                if r_mark == 'unison':
                    inote = {
                        'onset': r_on, 'length': r_len, 'midi': r_ref['midi'],
                        'step': r_ref['step'], 'alter': r_ref['alter'], 'octave': r_ref['octave'],
                        'voice': 1, 'x': r_ref['x'], 'tie_start': False, 'tie_stop': False,
                    }
                    prev_ison_note = None
                else:
                    _, amap = SCALES.get(r_ref.get('scale', 'diatonic_ni'), (0, {}))
                    istep, ialt, ioct, imidi = _dia_to_pitch(r_mark, amap)
                    chunks = _split_std_durs(r_len)
                    c_on = r_on
                    for ci, clen in enumerate(chunks):
                        is_first = (ci == 0)
                        is_last = (ci == len(chunks) - 1)
                        tie_stop = (
                            (prev_ison_note is not None and prev_ison_note['midi'] == imidi and c_on == Fraction(0))
                            if is_first else True
                        )
                        if is_first and tie_stop and prev_ison_note is not None:
                            prev_ison_note['tie_start'] = True
                        inote = {
                            'onset': c_on, 'length': clen, 'midi': imidi,
                            'step': istep, 'alter': ialt, 'octave': ioct,
                            'voice': 1, 'x': r_ref['cx'], 'tie_start': not is_last, 'tie_stop': tie_stop,
                        }
                        prev_ison_note = inote
                        bar_ison.append(inote)
                        flat_notes.append(dict(inote, staff=0, bar=b_idx,
                                               onset=float(c_on), length=float(clen), ison=True))
                        c_on += clen
                    continue
                bar_ison.append(inote)
                flat_notes.append(dict(inote, staff=0, bar=b_idx,
                                       onset=float(r_on), length=float(r_len), ison=True))
            ison_bars.append({'notes': bar_ison, 'clef': 'G', 'key': key_fifths})

            if bar_rests:
                ison_bars[-1]['rests'] = [r.copy() for r in bar_rests]
                if grp[-1].get('rest'):
                    prev_ison_note = None

    parts = [melody_bars]
    names: dict[int, str] = {}
    if has_any_ison and any(b['notes'] for b in ison_bars):
        parts.append(ison_bars)
        names = {1: 'Ison'}
    return parts, names, flat_notes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _number_staves(rows: list[dict], notes: list[dict], markings: list[dict]) -> int:
    """Exclude mode headings and separate martyria rows from the staff numbers."""
    numbers = {}
    for i, row in enumerate(rows):
        if not row.get('_mid_header') and not row.get('_mid_martyria'):
            numbers[i] = len(numbers)
    if len(numbers) != len(rows):
        for group in (notes, markings):
            for item in group:
                if item.get('ison'):
                    continue
                item['staff'] = numbers[item['staff']]
    return len(numbers)


def _continues_ez_compound(page) -> bool:
    """Check for an apostrophos and its gorgon at the start of the next page."""
    from .vector import covered_score
    if _detect_family(page.chars) != 'EZ' or covered_score(page, min_area=0.4):
        return False
    tables = _ez_gid_tables(page)
    first = None
    for char in page.chars:
        raw = char.get('fontname', '')
        text = char.get('text') or ''
        if not text or text in (' ', '\uF020') or not _is_byz_font(raw, 'EZ'):
            continue
        if _norm_font(raw) != 'EZPsaltica':
            return False
        code = _ez_code(text, tables.get(raw))
        if first is not None:
            return (code == 0x53 and abs(char['bottom'] - first['bottom']) <= first['size']
                    and abs(char['x0'] - first['x1']) <= first['size'] / 2)
        if code != 0x21:
            return False
        first = char
    return False


def read_byzantine_page(path, number: int, title: str = '', state_before: dict | None = None) -> dict | None:
    """Reads page `number` (1-indexed) of a vector Byzantine PDF (Neanes or EZ family).

    Returns a score dict matching scorereader.vector.read_pdf_page(), or None when the page
    does not contain decodable vector Byzantine notation.
    """
    import pdfplumber

    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    with pdfplumber.open(str(path)) as pdf:
        if not 1 <= number <= len(pdf.pages):
            return None
        page = pdf.pages[number - 1]
        family = _detect_family(page.chars)
        if family is None:
            return None

        # A small insert can cover a few glyphs while the rest of the chant remains visible.
        from .vector import covered_score
        if covered_score(page, min_area=0.4):
            return None

        if family == 'EZ':
            gid_tables, text_gid_tables = _ez_gid_tables(page, include_text=True)
        else:
            gid_tables, text_gid_tables = {}, {}
        byz_items: list[dict] = []
        seen_ez_pos: dict[tuple[str, int], list[tuple[float, float]]] = {}
        for c in page.chars:
            ch = c.get('text') or ''
            if not ch or ch in (' ', '\uF020'):
                continue
            raw_fn = c.get('fontname', '')
            if _is_byz_font(raw_fn, family):
                code = ord(ch) if (family == 'Neanes' and len(ch) == 1) else _ez_code(ch, gid_tables.get(raw_fn))
                if code < 0:
                    continue
                x0_f = float(c['x0'])
                bot_f = float(c['bottom'])
                nfn = _norm_font(c['fontname'])
                if nfn == 'EZPsaltica':
                    code = _ez_psaltica_code(code, c)
                # Skip stacked fake-bold duplicate glyphs stamped at the same (x0, bottom) anywhere on the page
                if family == 'EZ':
                    prev_pts = seen_ez_pos.setdefault((nfn, code), [])
                    if any(abs(px - x0_f) < 0.6 and abs(pb - bot_f) < 0.6 for px, pb in prev_pts):
                        continue
                    prev_pts.append((x0_f, bot_f))
                byz_items.append({
                    'x0': x0_f,
                    'x1': float(c['x1']),
                    'cx': (x0_f + float(c['x1'])) / 2,
                    'top': float(c['top']),
                    'bottom': bot_f,
                    'size': float(c['size']),
                    'font': nfn,
                    'code': code,
                    'text': ch,
                    '_ord': len(byz_items),
                })

        split_compound = (family == 'EZ' and byz_items and number < len(pdf.pages)
                          and byz_items[-1]['font'] == 'EZSpecialI' and byz_items[-1]['code'] == 0x6F
                          and _continues_ez_compound(pdf.pages[number]))

        if text_gid_tables:
            import pdfplumber.utils
            decoded_text_chars: list[dict] = []
            seen_txt_pos: dict[tuple[str, str], list[tuple[float, float]]] = {}
            for c in page.chars:
                raw_fn = c.get('fontname', '')
                if _is_byz_font(raw_fn, family):
                    continue
                ch = c.get('text') or ''
                tmap = text_gid_tables.get(raw_fn)
                if tmap is not None and ch.startswith('(cid:') and ch.endswith(')'):
                    try:
                        uni = tmap.get(int(ch[5:-1]))
                    except ValueError:
                        uni = None
                    if uni is None:
                        continue
                    ch = chr(uni)
                    c = dict(c, text=ch)
                if ch.strip():
                    x0_t, bot_t = float(c['x0']), float(c['bottom'])
                    pts_t = seen_txt_pos.setdefault((raw_fn, ch), [])
                    if any(abs(px - x0_t) < 0.6 and abs(pb - bot_t) < 0.6 for px, pb in pts_t):
                        continue
                    pts_t.append((x0_t, bot_t))
                decoded_text_chars.append(c)
            words = pdfplumber.utils.extract_words(
                decoded_text_chars, x_tolerance=1.5, y_tolerance=2,
                keep_blank_chars=False, extra_attrs=['fontname', 'size'],
            )
        else:
            words = page.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False, extra_attrs=['fontname', 'size'])
            words = [w for w in words if not _is_byz_font(w.get('fontname', ''), family)]
        words.extend(byz_repeats.annotations(page, words))
        page_text = ' '.join(w['text'] for w in words[:40])

    all_rows = _cluster_rows(byz_items)
    if not all_rows:
        return None

    header_items: list[dict] = []
    melody_rows: list[dict] = []
    for row in all_rows:
        if not melody_rows and _is_header_row(row, family):
            header_items.extend(row['items'])
        elif melody_rows and _is_mid_header_row(row, family):
            row['_mid_header'] = True
            melody_rows.append(row)
        elif melody_rows and _is_mid_martyria_row(row, family):
            row['_mid_martyria'] = True
            melody_rows.append(row)
        elif sum(1 for it in row['items'] if _is_quantity(it, family)) >= 1:
            melody_rows.append(row)

    if not any(not r.get('_mid_header') and not r.get('_mid_martyria') for r in melody_rows):
        return None

    stam_12tet = (
        family == 'EZ' and (
            'stanthonysmonastery' in page_text.lower()
            or any(it['font'] == 'EZSpecialI' for it in header_items)
            or (state_before is not None and bool(state_before.get('stam_12tet')))
        )
    )
    has_new_hdr = bool(header_items) if family == 'Neanes' else _has_ez_mode_signature(header_items)

    if state_before is not None and not has_new_hdr:
        init_dia = state_before['dia']
        init_scale = state_before['scale']
        home_dia = state_before.get('home_dia', init_dia)
        home_scale = state_before.get('home_scale', init_scale)
        init_ison = state_before.get('ison')
        mode_label = state_before.get('mode', '')
        explicit_pitch = True
        if family == 'EZ' and header_items:
            has_hdr_slash = any(it['font'] == 'EZPsaltica' and it['code'] == 0x2F for it in header_items)
            has_hdr_chrom = any(it['font'] == 'EZPsaltica' and it['code'] == 0x3F for it in header_items)
            has_hdr_fthora = any(it['font'] == 'EZFthora' and it['code'] in EZ_FTHORA for it in header_items)
            for it in header_items:
                if it['font'] in ('EZPsaltica', 'EZSpecialI') and it['code'] in EZ_MARTYRIA:
                    mart_dia = _ez_martyria_dia(it['code'], has_hdr_slash, it['font'])
                    if init_dia % 7 != mart_dia % 7 or has_hdr_slash or it['font'] == 'EZSpecialI':
                        init_dia = mart_dia
                    if not has_hdr_fthora and not has_hdr_chrom:
                        init_scale = home_scale
                elif it['font'] == 'EZFthora' and it['code'] in EZ_FTHORA:
                    init_scale = _resolve_ez_fthora(it['code'], init_dia, init_scale)
    else:
        init_dia, init_scale, mode_label, explicit_pitch = _parse_mode_header(header_items, family, page_text)
        init_ison = state_before.get('ison') if state_before is not None else None
        home_dia = init_dia
        home_scale = 'diatonic_di' if (stam_12tet and init_scale == 'soft_chromatic') else init_scale

    # On a headerless EZ page (e.g. standalone Katavasia, or resuming a Chromatic Canon after a 1-page
    # diatonic Kathisma interlude), infer chromatic genus when ALL inline martyriai before any fthora are chromatic ('?')!
    if family == 'EZ' and not has_new_hdr and init_scale in ('diatonic_ni', 'diatonic_pa', 'diatonic_di', 'diatonic_ga', 'grave', 'soft_chromatic_ke'):
        has_hdr_mart = any(
            (it['font'] in ('EZPsaltica', 'EZSpecialI') and it['code'] in EZ_MARTYRIA)
            or (it['font'] == 'EZFthora' and it['code'] in EZ_FTHORA)
            for it in header_items
        )
        if not has_hdr_mart:
            pa_q = 0
            soft_q = 0
            dia_q = 0
            stop_scan = False
            for rw in melody_rows:
                if stop_scan or rw.get('_mid_header'):
                    break
                r_its = rw['items']
                for k, it in enumerate(r_its):
                    if it['font'] == 'EZFthora' and it['code'] in EZ_FTHORA:
                        stop_scan = True
                        break
                    if it['font'] == 'EZPsaltica':
                        prev_m = [r_its[j]['code'] for j in range(max(0, k - 2), k)
                                  if r_its[j]['font'] in ('EZPsaltica', 'EZSpecialI') and r_its[j]['code'] in EZ_MARTYRIA]
                        if not prev_m:
                            continue
                        if it['code'] == 0x3F:
                            if 0x76 in prev_m:  # 'v' = Pa + '?' -> Hard Chromatic Pa
                                pa_q += 1
                            elif any(c in (0x62, 0x6D, 0x63) for c in prev_m):  # Vou/Di/Ni + '?' -> Soft Chromatic
                                soft_q += 1
                        elif it['code'] in (0x43, 0x56, 0x42, 0x4E, 0x4D):  # Diatonic martyria squiggles C/V/B/N/M
                            dia_q += 1
            if state_before is None or dia_q == 0:
                if pa_q >= 2 and soft_q == 0:
                    init_scale = 'hard_chromatic_pa'
                    if state_before is None:
                        home_scale = init_scale
                elif soft_q >= 2 and pa_q == 0:
                    init_scale = 'soft_chromatic'
                    if state_before is None:
                        home_scale = 'diatonic_di' if stam_12tet else init_scale

    if stam_12tet and init_scale == 'soft_chromatic':
        init_scale = 'diatonic_di'

    events, end_state = _attach_modifiers_and_emit(
        melody_rows, family, init_dia, init_scale, init_ison,
        explicit_pitch=explicit_pitch, stam_12tet=stam_12tet, mode_label=mode_label,
        allow_intonation_reanchor=(state_before is None or has_new_hdr),
        home_dia=home_dia, home_scale=home_scale, has_mode_header=has_new_hdr,
    )
    if not events:
        return None
    # The next page already gives the descending note half a beat.
    if split_compound and melody_rows[-1]['items'][-1] is byz_items[-1]:
        _shorten_for_gorgon(events[-1])
    end_state['mode'] = mode_label
    end_state['stam_12tet'] = stam_12tet
    end_state['home_dia'] = home_dia
    end_state['home_scale'] = home_scale

    words, repeats = byz_repeats.read(words, melody_rows, events)
    _attach_lyrics(events, melody_rows, words)
    # Keep the cue pitch for the next page. Exclude its duration from the verse.
    if family == 'EZ' and _final_pitch_cue(melody_rows, events, repeats):
        events.pop()
    if family == 'EZ':
        events = _with_ez_rests(melody_rows, events)
    key_fifths, alter_map_init = SCALES.get(init_scale, (0, {}))
    parts, names, flat_notes = _build_bars_and_ison(events, key_fifths, alter_map_init)
    rest_rows = [ev['row'] for ev in events if ev.get('rest')]
    printed_marks = byz_repeats.attach(parts, flat_notes, repeats, rest_rows=rest_rows)
    xml = musicxml(parts, title, names)

    n_staves = _number_staves(melody_rows, flat_notes, printed_marks)
    return {
        'musicxml': xml,
        'parts': parts,
        'names': names,
        'notes': flat_notes,
        'markings': printed_marks,
        'staves': n_staves,
        'systems': n_staves,
        'key': key_fifths,
        'clefs': ['G'] * n_staves,
        'keys': [key_fifths] * n_staves,
        'vector': True,
        'byzantine': True,
        'byzantine_family': family,
        **({'_scan_prefix': cue} if (cue := byz_prefix.find(words, melody_rows, page)) else {}),
        'mode': mode_label,
        'byzantine_state': end_state,
    }
