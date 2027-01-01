"""Reads a page that notation software wrote into a PDF, from the PDF's own drawing. Use the scan reader for inserted images.

Such a PDF keeps every sign as a character of a music font at its exact place: a note head, a clef, a sharp, a flag,
a dot. The staff lines, the stems and the bar lines are drawn lines, the beams are filled shapes, and the words are
plain text. So nothing has to be recognised: the step looks each sign up in a table and applies the same music rules
as the reader of scans (scorereader.music). A scan has no such signs, and this step then gives None.

Two ways of drawing are read:
- Finale (fonts Maestro, Petrucci) and MuseScore (Leland, a SMuFL font): lines for the staves, stems and bar lines.
- Encore (font Anastasia): the staff, the stems and the bar lines are characters too ('=' is a piece of staff, a
  stem is a pile of short pieces), and a beam is a thick stroke.

The step needs pdfplumber (pure Python). read_pdf_page() gives the same kind of result as reader.read_page().
"""
from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction
from typing import NamedTuple

from . import dynamics, expression, markings, metronome, vector_dynamics, vector_endings
from . import vector_marks, vector_repeats, vector_voices
from .music import FLATS, MIDDLE, SHARPS, STEPS, build_staff, held, letter_mark, musicxml, staff_columns
from .scripts import (
    _unfold_pua_and_std_cid,
    decode_legacy_romanian,
    decode_legacy_slavonic,
    decode_ps_glyph_name,
    has_lyric_letters,
    is_legacy_greek_font,
    is_legacy_romanian_font,
    is_legacy_slavonic_font,
    normalize_lyric,
)

# The signs of the fonts that follow Adobe's Sonata (Maestro, Petrucci, Anastasia), by their code.
SONATA = {**vector_dynamics.SONATA, 0x26: 'clef G', 0x3F: 'clef F', 0x56: 'clef G8', 0x42: 'clef C',
          0xCF: 'head black', 0xF6: 'head black', 0xFA: 'head half', 0x77: 'head whole', 0x57: 'head breve',
          0x23: 'sharp', 0x62: 'flat', 0x6E: 'natural', 0x4E: 'natural', 0x2E: 'dot',
          0x6A: 'flag up 1', 0x4A: 'flag down 1', 0x72: 'flag up 2', 0x52: 'flag down 2',
          0xCE: 'rest 1', 0xEE: 'rest 2', 0xB7: 'rest 4', 0xE4: 'rest 1/2', 0xC5: 'rest 1/4',
          0x3D: 'staff', 0x6C: 'bar', 0x5F: 'ledger', 0xC7: 'stem up', 0xC8: 'stem down'}
# Some PDF writers name these signs after other characters (the code of the sign is lost): what each one shows.
ODD = {'α': 0x62, 'µ': 0x6E, 'ϖ': 0x77, '−': 0x2E, '∀': 0x23, 'Ι': 0x4A, 'ι': 0x6A}
ODD_CLEFS = {'%': 'clef G', '>': 'clef F'}     # these two only where a clef stands: at the start of a staff
# These glyphs include both parentheses. Other Sonata fonts can use the same codes for different signs.
PARENTHESIZED = {
    'Maestro': {'a': 'sharp', '[': 'sharp', 'A': 'flat', 'N': 'natural'},
    'Petrucci': {'a': 'sharp', 'A': 'flat', 'N': 'natural'},
    'EngraverFontSet': {'A': 'flat', 'N': 'natural'},
    'EngraverFontExtras': {'A': 'flat', 'a': 'sharp'},
}
# Subset fonts can reuse these codes. Check the full advance of the sign with its parentheses.
_MAESTRO_COURTESIES = {
    '{': ('flat', 0.364), '“': ('natural', 0.384), '\u039c': ('natural', 0.435), '\uf8e5': ('sharp', 0.480),
}
_FINALE_COURTESIES = {'\uf5d5': 'flat', '\uf5d6': 'natural', '\uf5d7': 'sharp'}

# The signs of a SMuFL font (Leland, Bravura, FinaleMaestro), by their code point.
SMUFL = {**vector_dynamics.SMUFL, 0xE050: 'clef G', 0xE052: 'clef G8', 0xE062: 'clef F', 0xE05C: 'clef C',
         0xE0A4: 'head black', 0xE0A3: 'head half', 0xE0A2: 'head whole', 0xE0A0: 'head breve',
         0xF4BE: 'head black', 0xF4BD: 'head half', 0xF4BC: 'head whole', 0xF4BA: 'head breve', 0xF4BB: 'head breve',
         0xE262: 'sharp', 0xE260: 'flat', 0xE261: 'natural', 0xE1E7: 'dot', 0xE044: 'repeat dot',
         0xE240: 'flag up 1', 0xE241: 'flag down 1', 0xE242: 'flag up 2', 0xE243: 'flag down 2',
         0xE4E5: 'rest 1', 0xE4E4: 'rest 2', 0xE4E3: 'rest 4', 0xE4E6: 'rest 1/2', 0xE4E7: 'rest 1/4'}
# Glyph names stored in PDF /Encoding /Differences tables (LilyPond Emmentaler and subsetted Type 1 Sonata/Maestro).
GLYPH_NAMES = {
    **vector_marks.GLYPH_NAMES,
    'noteheads.s2': 'head black', 'noteheads.s1': 'head half', 'noteheads.s0': 'head whole',
    'noteheads.sM1': 'head breve', 'noteheads.sM2': 'head breve',
    'clefs.G': 'clef G', 'clefs.G_change': 'clef G', 'clefs.F': 'clef F', 'clefs.F_change': 'clef F',
    'clefs.C': 'clef C', 'clefs.C_change': 'clef C',
    'accidentals.sharp': 'sharp', 'accidentals.2': 'sharp',
    'accidentals.flat': 'flat', 'accidentals.M2': 'flat',
    'accidentals.natural': 'natural', 'accidentals.0': 'natural',
    'flags.u3': 'flag up 1', 'flags.d3': 'flag down 1', 'flags.u4': 'flag up 2', 'flags.d4': 'flag down 2',
    'flags.u5': 'flag up 2', 'flags.d5': 'flag down 2',
    'dots.dot': 'dot',
    'rests.0': 'rest 4', 'rests.0o': 'rest 4', 'rests.1': 'rest 2', 'rests.1o': 'rest 2',
    'rests.2': 'rest 1', 'rests.3': 'rest 1/2', 'rests.4': 'rest 1/4',
    'quarternotehead': 'head black', 'halfnotehead': 'head half', 'wholenotehead': 'head whole',
    'doublewhole': 'head breve', 'brevenotehead': 'head breve',
    'trebleclef': 'clef G', 'gclef': 'clef G', 'trebleclef8vb': 'clef G8',
    'bassclef': 'clef F', 'fclef': 'clef F', 'cclef': 'clef C', 'altoclef': 'clef C',
    'sharp': 'sharp', 'flat': 'flat', 'natural': 'natural', 'dot': 'dot',
    'eighthflagup': 'flag up 1', 'eighthflagdown': 'flag down 1',
    'sixteenthflagup': 'flag up 2', 'sixteenthflagdown': 'flag down 2',
    'quarterrest': 'rest 1', 'halfrest': 'rest 2', 'wholerest': 'rest 4',
    'eighthrest': 'rest 1/2', 'sixteenthrest': 'rest 1/4',
    'staff': 'staff', 'barline': 'bar',
}
SONATA_FONTS = ('Maestro', 'Petrucci', 'Anastasia', 'Sonata', 'EngraverFontSet', 'OpusStd', 'Opus', 'Tamburo', 'Vivo')
SONATA_EXCLUDE = ('MaestroTimes', 'OpusText', 'OpusChords', 'OpusSpecial', 'EngraverText', 'EngraverFontExtras', 'FinaleLyrics')
SMUFL_FONTS = ('FinaleMaestro', 'FinaleBroadway', 'FinaleJazz', 'FinaleAsh', 'FinaleLegacy', 'Leland', 'Bravura', 'Petaluma', 'Emmentaler', 'Gonville', 'MScore', 'NotoMusic')
SPECIAL_MUSIC_FONTS = ('OpusSpecial', 'EngraverFontExtras', 'Bach')
ALOISEN_FONTS = ('Aloisen',)
NWC_FONTS = ('NWC2STDA', 'NWC2SwingD')
BYZANTINE_FONTS = (
    'BZByzantina', 'BZFthores', 'BZIson', 'BZLoipa', 'BZXronos', 'BZPalaia',
    'EZPsaltica', 'EZ-Psaltica', 'EZ Psaltica', 'EZSpecial', 'EZ-Special', 'EZ Special',
    'EZFthora', 'EZ-Fthora', 'EZ Fthora', 'EZOxeia', 'EZ-Oxeia', 'EZ Oxeia', 'EZIson', 'EZ-Ison',
    'Neanes', 'Psaltica', 'Byzant',
)
ALL_MUSIC_FONTS = SMUFL_FONTS + SONATA_FONTS + SPECIAL_MUSIC_FONTS + ALOISEN_FONTS + NWC_FONTS
HEADS = ('head black', 'head half', 'head whole', 'head breve')

# Reverse lookup for non-identity codepoints of Adobe StandardEncoding (used by PDF Type 1 fonts without /Encoding).
_STD_ENC_REV = {
    '’': 39, '‘': 96, 'ƒ': 166, '⁄': 164, '¤': 168, "'": 169, '“': 170, '‹': 172, '›': 173,
    'ﬁ': 174, 'ﬂ': 175, '–': 177, '†': 178, '‡': 179, '·': 180, '•': 183, '‚': 184, '„': 185,
    '”': 186, '…': 188, '‰': 189, '`': 193, '´': 194, 'ˆ': 195, '˜': 196, '¯': 197, '˘': 198,
    '˙': 199, '¨': 200, '˚': 202, '¸': 203, '˝': 205, '˛': 206, 'ˇ': 207, '—': 208, 'Æ': 225,
    'ª': 227, 'Ł': 232, 'Ø': 233, 'Œ': 234, 'º': 235, 'æ': 241, 'ı': 245, 'ł': 248, 'ø': 249,
    'œ': 250, 'ß': 251,
}

# GenieSoft Overture / ScoreWriter `Aloisen` / `AloisenNew` music font glyph table
ALOISEN = {
    0x2022: 'dynamic f', 0xF095: 'dynamic f', 0xF090: 'dynamic p',
    0x74: 'head black', 0x7C: 'head half', 0x41: 'head whole', 0x77: 'head whole', 0x57: 'head breve',
    0x63: 'rest 1', 0x62: 'rest 2', 0x61: 'rest 4', 0x64: 'rest 1/2', 0x65: 'rest 1/4',
    0xC7: 'dot', 0x49: 'flag up 1', 0x59: 'flag down 1', 0x4A: 'flag up 2', 0x5A: 'flag down 2',
    0x21: 'sharp', 0x26: 'sharp', 0x22: 'flat', 0x23: 'natural', 0x28: 'natural',
    0xF080: 'clef G', 0xF081: 'clef F', 0xF082: 'clef C',
}

# NoteWorthy Composer 2 (`NWC2STDA` / `NWC2SwingD`) glyph table (low byte after stripping 0xF000 / cp1252 decode)
NWC2 = {
    0x61: 'clef G', 0x62: 'clef F', 0x63: 'clef C',
    0x4D: 'clef 8vb',
    0x64: 'sharp', 0x65: 'natural', 0x66: 'flat',
    0x69: 'head whole', 0x6A: 'head half', 0x6B: 'head black',
    0x6C: 'rest 4', 0x6D: 'rest 2', 0x6E: 'rest 1', 0x6F: 'rest 1/2', 0x70: 'rest 1/4',
    0x7A: 'dot',
    0x79: 'symbol fermata', 0x74: 'symbol fermata-below', 0x49: 'symbol breath-mark',
    0x82: 'flag up 1', 0x83: 'flag up 2', 0x84: 'flag up 3',
    0x87: 'flag down 1', 0x88: 'flag down 2', 0x89: 'flag down 3',
}

# SHA-1 (first 12 hex chars) TrueType `glyf` contour fingerprints for sequentially re-encoded Petrucci & Maestro
# subset fonts whose /ToUnicode maps glyphs to sequential ASCII/CID/PUA codes (0x01..0x4F / 0xF001..0xF04F).
GLYF_HASH_MAP = {
    **vector_marks.GLYF_HASH_MAP,
    '075bb0e440d9': 'clef F', '4de6b2388caf': 'clef F', '677a8b49b238': 'clef F', '8aaa41e78762': 'clef F',
    '27c794f72354': 'clef G', '8cf9531a7984': 'clef G', '914340492b9c': 'clef G', 'f939e6748245': 'clef G',
    '21b86c9ac427': 'dot', '61cab81a1572': 'dot', 'c01b846a300a': 'dot', 'e348c4e7c04d': 'dot',
    '14dac91b65c5': 'flag down 1', 'd48ade35505e': 'flag down 1',
    '5c92bb64f1cc': 'flag up 1', '8793fd7b5f57': 'flag up 1', 'a997e5079e0a': 'flag up 1',
    '5944128d2263': 'flat', 'a59dac6eb1fa': 'flat', 'def1b62bb7b9': 'flat',
    '063af8e79186': 'head black', '7daf401a511f': 'head black', 'b723eac868ef': 'head black', 'f2fabd965551': 'head black',
    '29b97d1eace6': 'head half', '3f7809de2481': 'head half', '93dc9812b146': 'head half',
    '0fd6403c4e47': 'head whole', '78e23bb8a286': 'head whole', 'f67fe921716c': 'head whole', 'f8db3da49f80': 'head whole',
    '59ac912d9fe1': 'natural', '69949e927666': 'natural', 'acbb574fe671': 'natural',
    'ae4340bc0822': 'natural', 'b5c60347fab6': 'natural', 'ba40b4efd561': 'natural',
    '1952ef22c711': 'parenthesized natural',
    '5e5ce7c53761': 'rest 1', 'cd08738a087d': 'rest 1', 'd14c6c2d78de': 'rest 1',
    '2f40ce320c90': 'rest 1/2',
    '0adceb88329d': 'sharp', '1e9ee83fb5b5': 'sharp', '42e270547743': 'sharp', 'a2a9d524fb9f': 'sharp',
    '9017c8ce8599': 'stem down',
    '82f0729b3ca6': 'dynamic mf', 'bb2ccc9048e7': 'dynamic mp', '854add828e2e': 'dynamic f',
    '5da39a64d00e': 'dynamic p', 'd8d44e6bcc3d': 'dynamic sfz', '1d416bb9ac79': 'dynamic mf',
    '1fe2a2a9afd4': 'dynamic mp', '6383285de0d4': 'dynamic f', '6b528d2f854f': 'dynamic p',
    'f7463876c176': 'dynamic pp',
    'd3736def8305': 'dynamic ff', 'd78d3e144670': 'dynamic pp',
}

# Fixed TrueType GID -> sign maps for Type0 Identity-H fonts whose /ToUnicode CMap was stripped (verified by
# full-font TrueType `loca` table length: 828 bytes for Maestro.ttf, 864 bytes for Anastasia.ttf).
MAESTRO_GID = {
    **vector_marks.MAESTRO_GID,
    36: 'dynamic mf', 46: 'dynamic mp', 67: 'dynamic f', 77: 'dynamic p', 116: 'dynamic sfz',
    6: 'sharp', 9: 'clef G', 17: 'dot', 34: 'clef F', 44: 'flag down 1', 52: 'flag down 2',
    57: 'head breve', 68: 'flat', 75: 'flag up 1', 79: 'natural', 88: 'head whole',
    160: 'rest 1', 161: 'head black', 182: 'rest 1/2', 192: 'rest 2', 204: 'head half',
}
ANASTASIA_GID = {
    **vector_marks.ANASTASIA_GID,
    5: 'sharp', 8: 'clef G', 16: 'dot', 31: 'staff', 33: 'clef F', 44: 'flag down 1',
    57: 'head breve', 65: 'ledger', 68: 'flat', 76: 'flag up 1', 78: 'bar', 80: 'natural',
    89: 'head whole', 145: 'rest 4', 161: 'stem up', 162: 'stem down', 168: 'rest 1',
    169: 'head black', 187: 'rest 1/2', 197: 'rest 2', 205: 'head black', 209: 'head half',
}

LONG = 60.0           # points: a drawn staff line is at least this long (a ledger line is short)
GAPS = (2.5, 12.0)    # points: the lines of a staff stand this far apart
EVEN = 0.12           # the four gaps of a staff differ by at most this share of a gap
THIN = 1.6            # points: a filled box this thin is a line
ON_GRID = 0.3         # a head stands on a line or in a space: at most this share of half a gap off
NEAR_STAFF = 8.5      # a head belongs to a staff at most this many gaps from its middle line
STEM_SIDE = 0.3       # a stem stands at most this many gaps from the left or right edge of its head
STEM_END = 0.75       # and passes the head, or ends at most this many gaps from its middle
STEM_LEAST = 1.5      # a stem is at least this many gaps long
FLAG_NEAR = (0.6, 1.2)    # a flag stands this near its stem's free end, sideways and along the stem, in gaps
BEAM_THICK = (0.25, 1.0)  # a beam is this thick, in gaps
BEAM_REACH = 2.6      # the beams of a stem lie within this many gaps of its free end
DOT_AT = (0.1, 2.2, 0.7)  # a dot stands this far right of its head (from, to), and at most this far over or under it
SIGN_AT = (3.2, 0.3)  # a sharp, flat or natural stands at most this far left of its head, and this far off its height
KEY_STEP = 1.6        # the signs of a key signature follow the clef, each at most this many gaps after the last
KEY_FIRST = 3.2       # max gaps from clef right edge to the first key-signature sign when well left of the first note
TIE_END = 1.9         # a tie begins and ends at most this many gaps from the middle of its heads, sideways
TIE_LEVEL = 0.35      # the two ends of a tie are at one height: at most this many gaps apart
TIE_OFF = 1.2         # and passes at most this many gaps over or under them
DRONE_REST = (2.6, 0.6)  # gaps: an open head without a stem at most this far after a rest, or before it, is the ison
PILE = 0.2              # pt: maximum spacing for thin lines that do not touch
TWICE = 0.1             # gaps: two heads at one height this near to each other are one head, drawn twice
LETTERS = (5.0, 1.0, 10.0)  # gaps: the letter of an ison stands at most this far over the top line of its staff, or this
#                             far under it, and alone: no word of its row within this distance (None: off)
DRONE_AHEAD = 3.0       # gaps: or one that stands this near before the next note
WORDS_UNDER = 9.0     # a row of words belongs to a staff at most this many gaps under its last line
WORD_NEAR = 1.6       # a syllable stands under its note: its middle or its start at most this many gaps from the head


def _codec(texts: Counter) -> str:
    """How a Sonata font's characters were turned into text: as Mac Roman, Windows Latin, or Adobe StandardEncoding.
    The codes of the note heads are the same in every such font, and a page of music is full of heads: the reading
    that finds more heads is the right one."""
    if texts.get('\u02c7', 0) >= 2:
        return 'standard'
    best, count = 'mac_roman', -1
    for codec in ('mac_roman', 'cp1252'):
        heads = 0
        for text, number in texts.items():
            try:
                code = text.encode(codec)[0]
            except (UnicodeEncodeError, IndexError):
                continue
            if SONATA.get(code, '').startswith('head'):
                heads += number
        if heads > count:
            best, count = codec, heads
    return best


def _is_smufl(name: str) -> bool:
    base = name.split('+')[-1]
    return any(font in base for font in SMUFL_FONTS)


def _is_sonata(name: str) -> bool:
    base = name.split('+')[-1]
    if _is_smufl(name) or any(bad in base for bad in SONATA_EXCLUDE):
        return False
    return any(font in base for font in SONATA_FONTS)


def _is_special_music(name: str) -> bool:
    base = name.split('+')[-1]
    return any(font in base for font in SPECIAL_MUSIC_FONTS)


def _is_aloisen(name: str) -> bool:
    base = name.split('+')[-1]
    return any(font in base for font in ALOISEN_FONTS)


def _is_nwc(name: str) -> bool:
    base = name.split('+')[-1]
    return any(font in base for font in NWC_FONTS)


def _is_byzantine(name: str) -> bool:
    base = name.split('+')[-1]
    return any(font in base for font in BYZANTINE_FONTS)


def _ttf_glyf_map(fobj: dict, is_type0: bool = False) -> dict[int, str]:
    """Decodes sequentially re-encoded TrueType / Type0 subset music fonts (e.g. InDesign/Acrobat/PScript
    Petrucci & Maestro subsets with codes 0x01..0x4F or PUA 0xF001..0xF04F) by SHA-1 hashing each glyph's
    TrueType `glyf` contour bytes."""
    import hashlib
    import re
    import struct
    src = fobj
    if is_type0:
        desc = fobj.get('DescendantFonts')
        if hasattr(desc, 'resolve'):
            desc = desc.resolve()
        if not isinstance(desc, (list, tuple)) or not desc:
            return {}
        src = desc[0].resolve() if hasattr(desc[0], 'resolve') else desc[0]
        if not isinstance(src, dict):
            return {}
    fd = src.get('FontDescriptor')
    if hasattr(fd, 'resolve'):
        fd = fd.resolve()
    if not isinstance(fd, dict):
        return {}
    ff2 = fd.get('FontFile2')
    if hasattr(ff2, 'resolve'):
        ff2 = ff2.resolve()
    if ff2 is None or not hasattr(ff2, 'get_data'):
        return {}
    try:
        raw = ff2.get_data()
    except Exception:
        return {}
    if not raw or len(raw) < 12:
        return {}
    _, nt = struct.unpack('>IH', raw[:6])
    tabs: dict[str, tuple[int, int]] = {}
    for i in range(nt):
        off = 12 + i * 16
        if off + 16 <= len(raw):
            tag = raw[off:off + 4].decode('latin1', errors='ignore')
            tabs[tag] = struct.unpack('>II', raw[off + 8:off + 16])
    if not all(k in tabs for k in ('head', 'maxp', 'loca', 'glyf')):
        return {}
    head_off = tabs['head'][0]
    maxp_off = tabs['maxp'][0]
    loca_off, loca_len = tabs['loca']
    glyf_off = tabs['glyf'][0]
    if head_off + 52 > len(raw) or maxp_off + 6 > len(raw):
        return {}
    idx_fmt = struct.unpack('>H', raw[head_off + 50:head_off + 52])[0]
    nglyphs = struct.unpack('>H', raw[maxp_off + 4:maxp_off + 6])[0]
    if idx_fmt == 0:
        if loca_off + 2 * (nglyphs + 1) > len(raw):
            return {}
        offs = [2 * x for x in struct.unpack(f'>{nglyphs + 1}H', raw[loca_off:loca_off + 2 * (nglyphs + 1)])]
    else:
        if loca_off + 4 * (nglyphs + 1) > len(raw):
            return {}
        offs = list(struct.unpack(f'>{nglyphs + 1}I', raw[loca_off:loca_off + 4 * (nglyphs + 1)]))

    c2g: dict[int, int] = {}
    if is_type0:
        tu = fobj.get('ToUnicode')
        if hasattr(tu, 'resolve'):
            tu = tu.resolve()
        if tu is None:
            # Identity-H Type0 with stripped /ToUnicode: (cid:N) maps directly to GID N in DescendantFonts[0].
            c2g = {gid: gid for gid in range(1, nglyphs)}
        elif hasattr(tu, 'get_data'):
            try:
                tu_txt = tu.get_data().decode('latin1', errors='ignore')
            except Exception:
                return {}
            for m in re.finditer(r'<([0-9A-Fa-f]{2,4})>\s*<([0-9A-Fa-f]{4})>', tu_txt):
                gid, uni = int(m.group(1), 16), int(m.group(2), 16)
                if 0xF001 <= uni <= 0xF04F and 0 < gid < nglyphs:
                    c2g[uni] = gid
        else:
            return {}
    else:
        if 'cmap' not in tabs:
            return {}
        cmap_off = tabs['cmap'][0]
        if cmap_off + 4 > len(raw):
            return {}
        _, nsub = struct.unpack('>HH', raw[cmap_off:cmap_off + 4])
        for j in range(nsub):
            sub_hdr = cmap_off + 4 + j * 8
            if sub_hdr + 8 > len(raw):
                break
            _pid, _eid, so = struct.unpack('>HHI', raw[sub_hdr:sub_hdr + 8])
            st = cmap_off + so
            if st + 10 > len(raw):
                continue
            fmt = struct.unpack('>H', raw[st:st + 2])[0]
            if fmt == 6:
                fc, ec = struct.unpack('>HH', raw[st + 6:st + 10])
                if st + 10 + 2 * ec <= len(raw):
                    for k, g in enumerate(struct.unpack(f'>{ec}H', raw[st + 10:st + 10 + 2 * ec])):
                        if g:
                            c2g[fc + k] = g
            elif fmt == 0 and st + 262 <= len(raw):
                for k, g in enumerate(raw[st + 6:st + 262]):
                    if g:
                        c2g[k] = g
        # Only engage fingerprint mapping on sequentially re-encoded subsets (all codes <= 0x4F).
        if not c2g or max(c2g) > 0x4F:
            return {}
    if not c2g:
        return {}
    cmap: dict[int, str] = {}
    maestro_hits = 0
    for code, gid in c2g.items():
        if gid < nglyphs and offs[gid + 1] > offs[gid] and glyf_off + offs[gid + 1] <= len(raw):
            blob = raw[glyf_off + offs[gid]:glyf_off + offs[gid + 1]]
            kind = GLYF_HASH_MAP.get(hashlib.sha1(blob).hexdigest()[:12])
            if kind:
                cmap[code] = kind
                if MAESTRO_GID.get(gid) == kind:
                    maestro_hits += 1
    if not cmap:
        return {}
    # Maestro has 206 glyph slots. A subset can keep the original IDs with short or long offsets.
    # Confirm the font from two contours before using IDs for other symbols, such as flags and rests.
    if maestro_hits >= 2 and nglyphs == 206 and loca_len == 207 * (2 if idx_fmt == 0 else 4):
        for code, gid in c2g.items():
            if code not in cmap and gid in MAESTRO_GID:
                cmap[code] = MAESTRO_GID[gid]
    return cmap


def _ttf_loca_len(fobj: dict) -> int | None:
    """Returns the TrueType `loca` table byte length of an embedded Type0 FontFile2 stream, or None."""
    import struct
    desc = fobj.get('DescendantFonts')
    if hasattr(desc, 'resolve'):
        desc = desc.resolve()
    if not isinstance(desc, (list, tuple)) or not desc:
        return None
    d0 = desc[0].resolve() if hasattr(desc[0], 'resolve') else desc[0]
    if not isinstance(d0, dict):
        return None
    fd = d0.get('FontDescriptor')
    if hasattr(fd, 'resolve'):
        fd = fd.resolve()
    if not isinstance(fd, dict) or 'FontFile2' not in fd:
        return None
    ff = fd['FontFile2']
    if hasattr(ff, 'resolve'):
        ff = ff.resolve()
    try:
        raw = ff.get_data()
    except Exception:
        return None
    if len(raw) < 12:
        return None
    _, ntables = struct.unpack('>IH', raw[:6])
    for i in range(ntables):
        off = 12 + i * 16
        if off + 16 <= len(raw) and raw[off:off + 4] == b'loca':
            return struct.unpack('>I', raw[off + 12:off + 16])[0]
    return None


def _font_glyph_maps(page) -> dict[str, tuple[dict[int, str], str | None]]:
    """Extracts {fontname: ({raw_code: kind}, base_codec)} from PDF /Encoding /Differences arrays and
    fixed TrueType GID maps for stripped-ToUnicode Type0 Maestro/Anastasia subsets."""
    out: dict[str, tuple[dict[int, str], str | None]] = {}
    res = getattr(getattr(page, 'page_obj', None), 'resources', None)
    if not res:
        return out
    fonts = res.get('Font')
    if hasattr(fonts, 'resolve'):
        fonts = fonts.resolve()
    if not isinstance(fonts, dict):
        return out
    # Gather raw text chars per font first so we only invoke TrueType glyf fingerprinting on fonts whose extracted
    # PDF text is actually sequentially re-encoded (all code points <= 0x4F, no normal Sonata noteheads).
    chars_by_font: dict[str, set[str]] = {}
    for char in getattr(page, 'chars', ()):
        t = char.get('text') or ''
        if t.strip():
            chars_by_font.setdefault(char['fontname'], set()).add(t)

    for val in fonts.values():
        fobj = val.resolve() if hasattr(val, 'resolve') else val
        if not isinstance(fobj, dict):
            continue
        bf = fobj.get('BaseFont')
        if bf is None:
            continue
        fname = bf.name if hasattr(bf, 'name') else str(bf).lstrip('/')
        sub = fobj.get('Subtype')
        sub_name = sub.name if hasattr(sub, 'name') else str(sub or '').lstrip('/')
        if sub_name == 'Type0' and 'ToUnicode' not in fobj:
            base = fname.split('+')[-1]
            if not _is_smufl(fname) and not any(bad in base for bad in SONATA_EXCLUDE):
                loca_len = _ttf_loca_len(fobj)
                if 'Maestro' in base and loca_len == 828:
                    out[fname] = (dict(MAESTRO_GID), None)
                    continue
                if 'Anastasia' in base and loca_len == 864:
                    out[fname] = (dict(ANASTASIA_GID), None)
                    continue
                gmap = _ttf_glyf_map(fobj, is_type0=True)
                if gmap:
                    out[fname] = (gmap, None)
                    continue
        enc = fobj.get('Encoding')
        if hasattr(enc, 'resolve'):
            enc = enc.resolve()
        if sub_name in ('Type1', 'Type1C') and 'ToUnicode' not in fobj and _is_sonata(fname):
            fd = fobj.get('FontDescriptor')
            if hasattr(fd, 'resolve'):
                fd = fd.resolve()
            enc_str = enc.name if hasattr(enc, 'name') else str(enc or '')
            if (enc is None and not (isinstance(fd, dict) and 'FontFile' in fd)) \
                    or (not isinstance(enc, dict) and 'StandardEncoding' in enc_str):
                son_map = dict(SONATA)
                if 'Tamburo' in fname:
                    son_map[0x33] = 'head half'
                out[fname] = (son_map, 'standard')
                continue
        fchars = chars_by_font.get(fname, set())
        if sub_name == 'Type0' and fchars and all(ch.startswith('(cid:') for ch in fchars) and _is_sonata(fname):
            # An empty ToUnicode table can leave a separate subset for just one dynamic mark.
            gmap = _ttf_glyf_map({k: v for k, v in fobj.items() if k != 'ToUnicode'}, is_type0=True)
            if gmap:
                out[fname] = (gmap, None)
                continue
        if sub_name == 'Type0' and fchars and all(len(ch) == 1 and 0xF001 <= ord(ch) <= 0xF04F for ch in fchars):
            gmap = _ttf_glyf_map(fobj, is_type0=True)
            if gmap:
                out[fname] = (gmap, None)
                continue
        if sub_name == 'TrueType' and (_is_sonata(fname) or '+' in fname) and fchars:
            is_seq_text = all(
                (ch.startswith('(cid:') and ch.endswith(')'))
                or (len(ch) == 1 and 0x01 <= ord(ch) <= 0x4F)
                for ch in fchars
            )
            if is_seq_text:
                gmap = _ttf_glyf_map(fobj, is_type0=False)
                if gmap:
                    out[fname] = (gmap, None)
                    continue
        if not isinstance(enc, dict) or 'Differences' not in enc:
            continue
        diffs = enc.get('Differences')
        if hasattr(diffs, 'resolve'):
            diffs = diffs.resolve()
        if not isinstance(diffs, (list, tuple)):
            continue
        base_enc = enc.get('BaseEncoding')
        base_str = base_enc.name if hasattr(base_enc, 'name') else str(base_enc or '')
        if 'WinAnsi' in base_str:
            codec = 'cp1252'
        elif 'MacRoman' in base_str:
            codec = 'mac_roman'
        elif 'Standard' in base_str or (not base_str and sub_name in ('Type1', 'Type1C')):
            codec = 'standard'
        else:
            codec = None
        code, cmap = 0, {}
        for item in diffs:
            if isinstance(item, int):
                code = item
            else:
                gname = item.name if hasattr(item, 'name') else str(item).lstrip('/')
                if gname in GLYPH_NAMES:
                    cmap[code] = GLYPH_NAMES[gname]
                code += 1
        if cmap:
            prev, prev_codec = out.get(fname, ({}, codec))
            prev.update(cmap)
            out[fname] = (prev, prev_codec or codec)
    return out


def _raw_code(text: str, codec: str | None) -> int | None:
    if text.startswith('(cid:') and text.endswith(')'):
        try:
            return int(text[5:-1])
        except ValueError:
            return None
    if len(text) == 1:
        if codec == 'standard':
            return _STD_ENC_REV.get(text, ord(text) if ord(text) < 256 else None)
        if codec:
            try:
                return text.encode(codec)[0]
            except (UnicodeEncodeError, IndexError):
                pass
        code = ord(text)
        return code if (code < 256 or 0xF000 <= code <= 0xF0FF) else None
    return None


# Adobe CFF Standard Strings (SIDs 0..390, Adobe Technical Note #5176 Appendix A)
_CFF_STD_STRINGS = (
    '.notdef', 'space', 'exclam', 'quotedbl', 'numbersign', 'dollar', 'percent', 'ampersand',
    'quoteright', 'parenleft', 'parenright', 'asterisk', 'plus', 'comma', 'hyphen', 'period',
    'slash', 'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
    'colon', 'semicolon', 'less', 'equal', 'greater', 'question', 'at', 'A', 'B', 'C', 'D',
    'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
    'W', 'X', 'Y', 'Z', 'bracketleft', 'backslash', 'bracketright', 'asciicircum', 'underscore',
    'quoteleft', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
    'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'braceleft', 'bar', 'braceright',
    'asciitilde', 'exclamdown', 'cent', 'sterling', 'fraction', 'yen', 'florin', 'section',
    'currency', 'quotesingle', 'quotedblleft', 'guillemotleft', 'guilsinglleft', 'guilsinglright',
    'fi', 'fl', 'endash', 'dagger', 'daggerdbl', 'periodcentered', 'paragraph', 'bullet',
    'quotesinglbase', 'quotedblbase', 'quotedblright', 'guillemotright', 'ellipsis', 'perthousand',
    'questiondown', 'grave', 'acute', 'circumflex', 'tilde', 'macron', 'breve', 'dotaccent',
    'dieresis', 'ring', 'cedilla', 'hungarumlaut', 'ogonek', 'caron', 'emdash', 'AE',
    'ordfeminine', 'Lslash', 'Oslash', 'OE', 'ordmasculine', 'ae', 'dotlessi', 'lslash', 'oslash',
    'oe', 'germandbls', 'onesuperior', 'logicalnot', 'mu', 'trademark', 'Eth', 'onehalf',
    'plusminus', 'Thorn', 'onequarter', 'divide', 'brokenbar', 'degree', 'thorn', 'threequarters',
    'twosuperior', 'registered', 'minus', 'eth', 'multiply', 'threesuperior', 'copyright',
    'Aacute', 'Acircumflex', 'Adieresis', 'Agrave', 'Aring', 'Atilde', 'Ccedilla', 'Eacute',
    'Ecircumflex', 'Edieresis', 'Egrave', 'Iacute', 'Icircumflex', 'Idieresis', 'Igrave',
    'Ntilde', 'Oacute', 'Ocircumflex', 'Odieresis', 'Ograve', 'Otilde', 'Scaron', 'Uacute',
    'Ucircumflex', 'Udieresis', 'Ugrave', 'Yacute', 'Ydieresis', 'Zcaron', 'aacute', 'acircumflex',
    'adieresis', 'agrave', 'aring', 'atilde', 'ccedilla', 'eacute', 'ecircumflex', 'edieresis',
    'egrave', 'iacute', 'icircumflex', 'idieresis', 'igrave', 'ntilde', 'oacute', 'ocircumflex',
    'odieresis', 'ograve', 'otilde', 'scaron', 'uacute', 'ucircumflex', 'udieresis', 'ugrave',
    'yacute', 'ydieresis', 'zcaron', 'exclamsmall', 'Hungarumlautsmall', 'dollaroldstyle',
    'dollarsuperior', 'ampersandsmall', 'Acutesmall', 'parenleftsuperior', 'parenrightsuperior',
    'twodotenleader', 'onedotenleader', 'zerooldstyle', 'oneoldstyle', 'twooldstyle',
    'threeoldstyle', 'fouroldstyle', 'fiveoldstyle', 'sixoldstyle', 'sevenoldstyle',
    'eightoldstyle', 'nineoldstyle', 'commasuperior', 'threequartersemdash', 'periodsuperior',
    'questionsmall', 'asuperior', 'bsuperior', 'centsuperior', 'dsuperior', 'esuperior',
    'isuperior', 'lsuperior', 'msuperior', 'nsuperior', 'osuperior', 'rsuperior', 'ssuperior',
    'tsuperior', 'ff', 'ffi', 'ffl', 'parenleftinferior', 'parenrightinferior', 'Circumflexsmall',
    'hyphensuperior', 'Gravesmall', 'Asmall', 'Bsmall', 'Csmall', 'Dsmall', 'Esmall', 'Fsmall',
    'Gsmall', 'Hsmall', 'Ismall', 'Jsmall', 'Ksmall', 'Lsmall', 'Msmall', 'Nsmall', 'Osmall',
    'Psmall', 'Qsmall', 'Rsmall', 'Ssmall', 'Tsmall', 'Usmall', 'Vsmall', 'Wsmall', 'Xsmall',
    'Ysmall', 'Zsmall', 'colonmonetary', 'onefitted', 'rupiah', 'Tildesmall', 'exclamdownsmall',
    'centoldstyle', 'Lslashsmall', 'Scaronsmall', 'Zcaronsmall', 'Dieresissmall', 'Brevesmall',
    'Caronsmall', 'Dotaccentsmall', 'Macronsmall', 'figuredash', 'hypheninferior', 'Ogoneksmall',
    'Ringsmall', 'Cedillasmall', 'questiondownsmall', 'oneeighth', 'threeeighths', 'fiveeighths',
    'seveneighths', 'onethird', 'twothirds', 'zerosuperior', 'foursuperior', 'fivesuperior',
    'sixsuperior', 'sevensuperior', 'eightsuperior', 'ninesuperior', 'zeroinferior', 'oneinferior',
    'twoinferior', 'threeinferior', 'fourinferior', 'fiveinferior', 'sixinferior', 'seveninferior',
    'eightinferior', 'nineinferior', 'centinferior', 'dollarinferior', 'periodinferior',
    'commainferior', 'Agravesmall', 'Aacutesmall', 'Acircumflexsmall', 'Atildesmall',
    'Adieresissmall', 'Aringsmall', 'AEsmall', 'Ccedillasmall', 'Egravesmall', 'Eacutesmall',
    'Ecircumflexsmall', 'Edieresissmall', 'Igravesmall', 'Iacutesmall', 'Icircumflexsmall',
    'Idieresissmall', 'Ethsmall', 'Ntildesmall', 'Ogravesmall', 'Oacutesmall', 'Ocircumflexsmall',
    'Otildesmall', 'Odieresissmall', 'OEsmall', 'Oslashsmall', 'Ugravesmall', 'Uacutesmall',
    'Ucircumflexsmall', 'Udieresissmall', 'Yacutesmall', 'Thornsmall', 'Ydieresissmall',
    '001.000', '001.001', '001.002', '001.003', 'Black', 'Bold', 'Book', 'Light', 'Medium',
    'Regular', 'Roman', 'Semibold',
)

# Standard Macintosh TrueType `post` format 2.0 glyph order (indices 0..257)
_MAC_POST_NAMES = (
    '.notdef', '.null', 'nonmarkingreturn', 'space', 'exclam', 'quotedbl', 'numbersign', 'dollar',
    'percent', 'ampersand', 'quotesingle', 'parenleft', 'parenright', 'asterisk', 'plus', 'comma',
    'hyphen', 'period', 'slash', 'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven',
    'eight', 'nine', 'colon', 'semicolon', 'less', 'equal', 'greater', 'question', 'at', 'A', 'B',
    'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U',
    'V', 'W', 'X', 'Y', 'Z', 'bracketleft', 'backslash', 'bracketright', 'asciicircum',
    'underscore', 'grave', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n',
    'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'braceleft', 'bar', 'braceright',
    'asciitilde', 'Adieresis', 'Aring', 'Ccedilla', 'Eacute', 'Ntilde', 'Odieresis', 'Udieresis',
    'aacute', 'agrave', 'acircumflex', 'adieresis', 'atilde', 'aring', 'ccedilla', 'eacute',
    'egrave', 'ecircumflex', 'edieresis', 'iacute', 'igrave', 'icircumflex', 'idieresis', 'ntilde',
    'oacute', 'ograve', 'ocircumflex', 'odieresis', 'otilde', 'uacute', 'ugrave', 'ucircumflex',
    'udieresis', 'dagger', 'degree', 'cent', 'sterling', 'section', 'bullet', 'paragraph',
    'germandbls', 'registered', 'copyright', 'trademark', 'acute', 'dieresis', 'notequal', 'AE',
    'Oslash', 'infinity', 'plusminus', 'lessequal', 'greaterequal', 'yen', 'mu', 'partialdiff',
    'summation', 'product', 'pi', 'integral', 'ordfeminine', 'ordmasculine', 'Omega', 'ae',
    'oslash', 'questiondown', 'exclamdown', 'logicalnot', 'radical', 'florin', 'approxequal',
    'Delta', 'guillemotleft', 'guillemotright', 'ellipsis', 'nonbreakingspace', 'Agrave', 'Atilde',
    'Otilde', 'OE', 'oe', 'endash', 'emdash', 'quotedblleft', 'quotedblright', 'quoteleft',
    'quoteright', 'divide', 'lozenge', 'ydieresis', 'Ydieresis', 'fraction', 'currency',
    'guilsinglleft', 'guilsinglright', 'fi', 'fl', 'daggerdbl', 'periodcentered', 'quotesinglbase',
    'quotedblbase', 'perthousand', 'Acircumflex', 'Ecircumflex', 'Aacute', 'Edieresis', 'Egrave',
    'Iacute', 'Icircumflex', 'Idieresis', 'Igrave', 'Oacute', 'Ocircumflex', 'apple', 'Ograve',
    'Uacute', 'Ucircumflex', 'Ugrave', 'dotlessi', 'circumflex', 'tilde', 'macron', 'breve',
    'dotaccent', 'ring', 'cedilla', 'hungarumlaut', 'ogonek', 'caron', 'Lslash', 'lslash',
    'Scaron', 'scaron', 'Zcaron', 'zcaron', 'brokenbar', 'Eth', 'eth', 'Yacute', 'yacute',
    'Thorn', 'thorn', 'minus', 'multiply', 'onesuperior', 'twosuperior', 'threesuperior',
    'onehalf', 'onequarter', 'threequarters', 'franc', 'Gbreve', 'gbreve', 'Idotaccent',
    'Scedilla', 'scedilla', 'Cacute', 'cacute', 'Ccaron', 'ccaron', 'dcroat',
)

# PalatinoLinotype (`nglyphs == 1328`) un-renumbered TrueType GID -> Unicode table
_PALATINO_PUNCT_GIDS: dict[int, str] = {
    495: '.', 496: ',', 497: ':', 498: ';', 501: '?', 503: '!',
    507: '(', 508: ')', 509: '[', 510: ']',
    519: "'", 520: '"', 521: '‘', 522: '’', 523: '“', 524: '”',
    536: '*', 538: '©', 550: '/', 556: '-', 557: '–', 558: '—', 561: ' ',
}
_STD_TTF_EXTRA_GIDS: dict[int, str] = {
    179: '“', 180: '”', 181: '‘', 182: '’', 192: 'fi', 193: 'fl',
}
_SYMBOLIC_ORNAMENT_FONTS = (
    'wingdings', 'webdings', 'zapfdingbats', 'dingbats', 'ornament',
    'woodtypeornaments', 'marlett', 'bookshelfsymbol', 'mtextra',
)


def _is_symbolic_ornament_font(fontname: str) -> bool:
    fn = (fontname or '').split('+')[-1].lower()
    return any(tag in fn for tag in _SYMBOLIC_ORNAMENT_FONTS)


def _cff_text_glyph_map(fobj: dict, is_type0: bool = False) -> dict[int, str]:
    """Pure-Python CFF (`FontFile3` / `OTTO` OpenType) `Charset` & `Encoding` glyph-name decoder."""
    import struct
    src = fobj
    if is_type0:
        desc = fobj.get('DescendantFonts')
        if hasattr(desc, 'resolve'):
            desc = desc.resolve()
        if not isinstance(desc, (list, tuple)) or not desc:
            return {}
        src = desc[0].resolve() if hasattr(desc[0], 'resolve') else desc[0]
        if not isinstance(src, dict):
            return {}
    fd = src.get('FontDescriptor')
    if hasattr(fd, 'resolve'):
        fd = fd.resolve()
    if not isinstance(fd, dict):
        return {}
    ff3 = fd.get('FontFile3')
    if hasattr(ff3, 'resolve'):
        ff3 = ff3.resolve()
    if ff3 is None or not hasattr(ff3, 'get_data'):
        return {}
    try:
        raw = ff3.get_data()
    except Exception:
        return {}
    if not raw or len(raw) < 16:
        return {}
    if raw[:4] == b'OTTO':
        nt = struct.unpack('>H', raw[4:6])[0]
        cff_slice = None
        for i in range(nt):
            off = 12 + i * 16
            if off + 16 <= len(raw) and raw[off:off + 4] == b'CFF ':
                t_off, t_len = struct.unpack('>II', raw[off + 8:off + 16])
                if t_off + t_len <= len(raw):
                    cff_slice = raw[t_off:t_off + t_len]
                break
        if not cff_slice:
            return {}
        raw = cff_slice
    if len(raw) < 8 or raw[0] != 1:
        return {}
    hdr_size = raw[2]

    def _read_idx(pos: int) -> tuple[list[bytes], int] | None:
        if pos + 2 > len(raw):
            return None
        cnt = struct.unpack('>H', raw[pos:pos + 2])[0]
        if cnt == 0:
            return [], pos + 2
        if pos + 3 > len(raw):
            return None
        osz = raw[pos + 2]
        if not 1 <= osz <= 4:
            return None
        off_start = pos + 3
        off_end = off_start + (cnt + 1) * osz
        if off_end > len(raw):
            return None
        offs = [int.from_bytes(raw[off_start + k * osz:off_start + (k + 1) * osz], 'big') for k in range(cnt + 1)]
        base = off_end - 1
        if base + offs[-1] > len(raw) or offs[0] < 1:
            return None
        items = [raw[base + o0:base + o1] for o0, o1 in zip(offs, offs[1:]) if o1 >= o0]
        if len(items) != cnt:
            return None
        return items, base + offs[-1]

    r_name = _read_idx(hdr_size)
    if r_name is None:
        return {}
    r_top = _read_idx(r_name[1])
    if r_top is None or not r_top[0]:
        return {}
    r_str = _read_idx(r_top[1])
    if r_str is None:
        return {}
    str_items = r_str[0]

    def _sid_str(sid: int) -> str:
        if 0 <= sid < len(_CFF_STD_STRINGS):
            return _CFF_STD_STRINGS[sid]
        idx = sid - len(_CFF_STD_STRINGS)
        if 0 <= idx < len(str_items):
            return str_items[idx].decode('latin1', errors='ignore')
        return ''

    top_b = r_top[0][0]
    stack: list[int | float] = []
    charset_off = 0
    encoding_off = 0
    charstrings_off = -1
    ros_tuple: tuple[str, str] | None = None
    p = 0
    while p < len(top_b):
        b0 = top_b[p]
        if b0 == 12:
            if p + 1 >= len(top_b):
                break
            b1 = top_b[p + 1]
            if b1 == 30 and len(stack) >= 2:
                ros_tuple = (_sid_str(int(stack[0])), _sid_str(int(stack[1])))
            stack.clear()
            p += 2
        elif b0 <= 21:
            if b0 == 15 and stack:
                charset_off = int(stack[-1])
            elif b0 == 16 and stack:
                encoding_off = int(stack[-1])
            elif b0 == 17 and stack:
                charstrings_off = int(stack[-1])
            stack.clear()
            p += 1
        elif b0 == 28:
            if p + 3 > len(top_b):
                break
            stack.append(struct.unpack('>h', top_b[p + 1:p + 3])[0])
            p += 3
        elif b0 == 29:
            if p + 5 > len(top_b):
                break
            stack.append(struct.unpack('>i', top_b[p + 1:p + 5])[0])
            p += 5
        elif b0 == 30:
            p += 1
            while p < len(top_b):
                nb = top_b[p]
                p += 1
                if (nb & 0xF0) == 0xF0 or (nb & 0x0F) == 0x0F:
                    break
            stack.append(0.0)
        elif 32 <= b0 <= 246:
            stack.append(b0 - 139)
            p += 1
        elif 247 <= b0 <= 250:
            if p + 2 > len(top_b):
                break
            stack.append((b0 - 247) * 256 + top_b[p + 1] + 108)
            p += 2
        elif 251 <= b0 <= 254:
            if p + 2 > len(top_b):
                break
            stack.append(-(b0 - 251) * 256 - top_b[p + 1] - 108)
            p += 2
        else:
            p += 1

    if charstrings_off <= 0 or charstrings_off >= len(raw):
        return {}
    r_cs = _read_idx(charstrings_off)
    if r_cs is None or not r_cs[0]:
        return {}
    cs_items = r_cs[0]
    nglyphs = len(cs_items)

    # Parse Charset (gid -> SID or CID)
    gid_ids = [0]
    if charset_off == 0:
        gid_ids.extend(range(1, min(nglyphs, 229)))
    elif charset_off > 2 and charset_off < len(raw):
        cfmt = raw[charset_off]
        cp = charset_off + 1
        if cfmt == 0:
            need = min(nglyphs - 1, (len(raw) - cp) // 2)
            gid_ids.extend(struct.unpack(f'>{need}H', raw[cp:cp + 2 * need]))
        elif cfmt in (1, 2):
            step_sz = 3 if cfmt == 1 else 4
            while len(gid_ids) < nglyphs and cp + step_sz <= len(raw):
                first = struct.unpack('>H', raw[cp:cp + 2])[0]
                nleft = raw[cp + 2] if cfmt == 1 else struct.unpack('>H', raw[cp + 2:cp + 4])[0]
                cp += step_sz
                rem = min(nleft + 1, nglyphs - len(gid_ids))
                gid_ids.extend(range(first, first + rem))

    if ros_tuple is not None:
        # CID-keyed CFF (`Adobe-Identity-0`): Standard Latin OpenType CIDs map 1..95 -> ASCII 32..126 when CID 1 is space
        if ros_tuple[1] == 'Identity':
            cid_set = set(gid_ids[1:])
            space_ok = True
            if 1 in cid_set:
                g1 = gid_ids.index(1)
                space_ok = g1 < len(cs_items) and len(cs_items[g1]) <= 5
            if space_ok and cid_set and all(1 <= cid <= 380 for cid in cid_set):
                return {cid: chr(cid + 31) for cid in cid_set if 1 <= cid <= 95}
        return {}

    gid_names = {gid: _sid_str(sid) for gid, sid in enumerate(gid_ids) if gid > 0}
    out: dict[int, str] = {}
    if is_type0:
        for gid, gname in gid_names.items():
            dec = decode_ps_glyph_name(gname)
            if dec is not None:
                out[gid] = dec
        return out

    # Type1C encoding table (code -> gid, plus optional supplement code -> sid)
    if encoding_off > 1 and encoding_off < len(raw):
        efmt = raw[encoding_off]
        has_supp = bool(efmt & 0x80)
        low_fmt = efmt & 0x7F
        ep = encoding_off + 1
        if low_fmt == 0 and ep < len(raw):
            ncodes = raw[ep]
            ep += 1
            for k in range(min(ncodes, len(raw) - ep)):
                code = raw[ep + k]
                dec = decode_ps_glyph_name(gid_names.get(k + 1, ''))
                if dec is not None:
                    out[code] = dec
            ep += ncodes
        elif low_fmt == 1 and ep < len(raw):
            nranges = raw[ep]
            ep += 1
            gid = 1
            for _ in range(nranges):
                if ep + 2 > len(raw):
                    break
                first, nleft = raw[ep], raw[ep + 1]
                ep += 2
                for k in range(nleft + 1):
                    dec = decode_ps_glyph_name(gid_names.get(gid, ''))
                    if dec is not None and (first + k) <= 255:
                        out[first + k] = dec
                    gid += 1
        if has_supp and ep < len(raw):
            nsupp = raw[ep]
            ep += 1
            for _ in range(nsupp):
                if ep + 3 > len(raw):
                    break
                code = raw[ep]
                sid = struct.unpack('>H', raw[ep + 1:ep + 3])[0]
                ep += 3
                dec = decode_ps_glyph_name(_sid_str(sid))
                if dec is not None:
                    out[code] = dec
    return out


# The embedded ToUnicode table can assign a dollar sign to a double t.
# Identify the printed characters by the TrueType outline, independent of the word.
_TEXT_LIGATURES = {'0b8793a946f60fd19ffb11040525': 'tt'}


def _ttf_advance(raw: bytes, tables: dict[str, tuple[int, int]], glyph: int) -> float | None:
    """Get the horizontal advance in em units. Ignore incomplete font metrics."""
    import struct

    def unsigned(name, index):
        start, length = tables.get(name, (0, 0))
        if index + 2 <= length and start + index + 2 <= len(raw):
            return struct.unpack_from('>H', raw, start + index)[0]

    units = unsigned('head', 18)
    count = unsigned('hhea', 34)
    if units and count:
        advance = unsigned('hmtx', 4 * min(glyph, count - 1))
        if advance:
            return advance / units
    return None


def _ttf_text_glyph_map(fobj: dict, is_type0: bool = False, fname: str = '',
                        code32_widths: dict[str, float] | None = None) -> dict[int, str]:
    """Pure-Python TrueType (`FontFile2`) text glyph decoder for subset / stripped-`ToUnicode` fonts."""
    import re
    import struct
    if _is_symbolic_ornament_font(fname):
        return {}
    src = fobj
    cid_to_gid_obj = None
    if is_type0:
        desc = fobj.get('DescendantFonts')
        if hasattr(desc, 'resolve'):
            desc = desc.resolve()
        if not isinstance(desc, (list, tuple)) or not desc:
            return {}
        src = desc[0].resolve() if hasattr(desc[0], 'resolve') else desc[0]
        if not isinstance(src, dict):
            return {}
        cid_to_gid_obj = src.get('CIDToGIDMap')
        if hasattr(cid_to_gid_obj, 'resolve'):
            cid_to_gid_obj = cid_to_gid_obj.resolve()
    fd = src.get('FontDescriptor')
    if hasattr(fd, 'resolve'):
        fd = fd.resolve()
    if not isinstance(fd, dict):
        return {}
    ff2 = fd.get('FontFile2')
    if hasattr(ff2, 'resolve'):
        ff2 = ff2.resolve()
    if ff2 is None or not hasattr(ff2, 'get_data'):
        return {}
    try:
        raw = ff2.get_data()
    except Exception:
        return {}
    if not raw or len(raw) < 12:
        return {}
    _, nt = struct.unpack('>IH', raw[:6])
    tabs: dict[str, tuple[int, int]] = {}
    for i in range(nt):
        off = 12 + i * 16
        if off + 16 <= len(raw):
            tag = raw[off:off + 4].decode('latin1', errors='ignore')
            tabs[tag] = struct.unpack('>II', raw[off + 8:off + 16])
    if 'maxp' not in tabs or tabs['maxp'][0] + 6 > len(raw):
        return {}
    nglyphs = struct.unpack('>H', raw[tabs['maxp'][0] + 4:tabs['maxp'][0] + 6])[0]
    if nglyphs <= 0:
        return {}

    offs: list[int] | None = None
    if 'head' in tabs and 'loca' in tabs and 'glyf' in tabs and tabs['head'][0] + 52 <= len(raw):
        idx_fmt = struct.unpack('>H', raw[tabs['head'][0] + 50:tabs['head'][0] + 52])[0]
        loca_off = tabs['loca'][0]
        if idx_fmt == 0 and loca_off + 2 * (nglyphs + 1) <= len(raw):
            offs = [2 * x for x in struct.unpack(f'>{nglyphs + 1}H', raw[loca_off:loca_off + 2 * (nglyphs + 1)])]
        elif idx_fmt != 0 and loca_off + 4 * (nglyphs + 1) <= len(raw):
            offs = list(struct.unpack(f'>{nglyphs + 1}I', raw[loca_off:loca_off + 4 * (nglyphs + 1)]))

    def _has_contour(gid: int) -> bool:
        return offs is None or (0 <= gid < nglyphs and offs[gid + 1] > offs[gid])

    def _is_empty_contour(gid: int) -> bool:
        return offs is None or (0 <= gid < nglyphs and offs[gid + 1] == offs[gid])

    # Parse FontFile2 `cmap` subtables (both Unicode gid<-cp maps and sequential code->gid subset maps)
    gid_to_uni: dict[int, str] = {}
    seq_c2g: dict[int, int] = {}
    if 'cmap' in tabs and tabs['cmap'][0] + 4 <= len(raw):
        cmap_off = tabs['cmap'][0]
        _, nsub = struct.unpack('>HH', raw[cmap_off:cmap_off + 4])
        for j in range(nsub):
            sh = cmap_off + 4 + j * 8
            if sh + 8 > len(raw):
                break
            pid, eid, so = struct.unpack('>HHI', raw[sh:sh + 8])
            st = cmap_off + so
            if st + 6 > len(raw):
                continue
            fmt = struct.unpack('>H', raw[st:st + 2])[0]
            entries: list[tuple[int, int]] = []
            if fmt == 0 and st + 262 <= len(raw):
                entries = [(k, g) for k, g in enumerate(raw[st + 6:st + 262]) if g]
            elif fmt == 6 and st + 10 <= len(raw):
                fc, ec = struct.unpack('>HH', raw[st + 6:st + 10])
                if st + 10 + 2 * ec <= len(raw):
                    entries = [(fc + k, g) for k, g in enumerate(struct.unpack(f'>{ec}H', raw[st + 10:st + 10 + 2 * ec])) if g]
            elif fmt == 4 and st + 14 <= len(raw):
                seg_cnt = struct.unpack('>H', raw[st + 6:st + 8])[0] // 2
                arr_base = st + 14
                if seg_cnt > 0 and arr_base + 8 * seg_cnt + 2 <= len(raw):
                    ends = struct.unpack(f'>{seg_cnt}H', raw[arr_base:arr_base + 2 * seg_cnt])
                    starts = struct.unpack(f'>{seg_cnt}H', raw[arr_base + 2 * seg_cnt + 2:arr_base + 4 * seg_cnt + 2])
                    deltas = struct.unpack(f'>{seg_cnt}h', raw[arr_base + 4 * seg_cnt + 2:arr_base + 6 * seg_cnt + 2])
                    ro_pos = arr_base + 6 * seg_cnt + 2
                    ros = struct.unpack(f'>{seg_cnt}H', raw[ro_pos:ro_pos + 2 * seg_cnt])
                    for s_i in range(seg_cnt):
                        sc_c, ec_c = starts[s_i], ends[s_i]
                        if sc_c == 0xFFFF or ec_c - sc_c > 4096:
                            continue
                        for cp in range(sc_c, ec_c + 1):
                            if ros[s_i] == 0:
                                g = (cp + deltas[s_i]) & 0xFFFF
                            else:
                                g_off = ro_pos + 2 * s_i + ros[s_i] + 2 * (cp - sc_c)
                                if g_off + 2 > len(raw):
                                    continue
                                g = struct.unpack('>H', raw[g_off:g_off + 2])[0]
                                if g:
                                    g = (g + deltas[s_i]) & 0xFFFF
                            if 0 < g < nglyphs:
                                entries.append((cp, g))
            elif fmt == 12 and st + 16 <= len(raw):
                ngrp = struct.unpack('>I', raw[st + 12:st + 16])[0]
                if ngrp <= 2048 and st + 16 + 12 * ngrp <= len(raw):
                    for g_i in range(ngrp):
                        go = st + 16 + 12 * g_i
                        sc_c, ec_c, sg = struct.unpack('>III', raw[go:go + 12])
                        if ec_c - sc_c <= 4096:
                            for cp in range(sc_c, ec_c + 1):
                                g = sg + (cp - sc_c)
                                if 0 < g < nglyphs:
                                    entries.append((cp, g))
            is_uni_plat = (pid == 0) or (pid == 3 and eid in (1, 10))
            if is_uni_plat:
                # Check if genuine Unicode (no codes < 0x20) vs sequential subset encoding starting at 0x01..0x1F
                has_low_seq = any(1 <= cp < 0x20 for cp, _ in entries)
                if not has_low_seq:
                    for cp, g in entries:
                        if 0x20 <= cp < 0xE000 or 0xF900 <= cp <= 0x10FFFF:
                            gid_to_uni.setdefault(g, ' ' if cp == 0x00A0 else chr(cp))
            for cp, g in entries:
                if 0 <= cp <= 0xFF:
                    seq_c2g.setdefault(cp, g)
                elif 0xF000 <= cp <= 0xF0FF:
                    seq_c2g.setdefault(cp, g)
                    seq_c2g.setdefault(cp - 0xF000, g)

    # Parse `post` format 2.0 glyph names when present
    if 'post' in tabs and tabs['post'][0] + 34 <= len(raw):
        po = tabs['post'][0]
        p_end = min(len(raw), po + tabs['post'][1])
        pfmt = struct.unpack('>I', raw[po:po + 4])[0]
        if pfmt == 0x00020000:
            num_g = struct.unpack('>H', raw[po + 32:po + 34])[0]
            if po + 34 + 2 * num_g <= p_end:
                g_idx = struct.unpack(f'>{num_g}H', raw[po + 34:po + 34 + 2 * num_g])
                sp = po + 34 + 2 * num_g
                extra_names: list[str] = []
                while sp < p_end:
                    slen = raw[sp]
                    sp += 1
                    if sp + slen > p_end:
                        break
                    extra_names.append(raw[sp:sp + slen].decode('latin1', errors='ignore'))
                    sp += slen
                for gid, ni in enumerate(g_idx[:nglyphs]):
                    if gid == 0 or gid in gid_to_uni:
                        continue
                    gname = _MAC_POST_NAMES[ni] if ni < 258 else (extra_names[ni - 258] if ni - 258 < len(extra_names) else '')
                    dec = decode_ps_glyph_name(gname)
                    if dec is not None:
                        gid_to_uni[gid] = dec

    # Parse existing partial `ToUnicode` CMap (if present) to infer constant ASCII GID offset when glyphs were omitted
    known_tu: dict[int, int] = {}
    has_tu = 'ToUnicode' in fobj
    if has_tu:
        tu = fobj.get('ToUnicode')
        if hasattr(tu, 'resolve'):
            tu = tu.resolve()
        if hasattr(tu, 'get_data'):
            try:
                tu_txt = tu.get_data().decode('latin1', errors='ignore')
            except Exception:
                tu_txt = ''
            for m in re.finditer(r'beginbfchar(.*?)endbfchar', tu_txt, re.DOTALL):
                for pm in re.finditer(r'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', m.group(1)):
                    known_tu[int(pm.group(1), 16)] = int(pm.group(2), 16)
            for m in re.finditer(r'beginbfrange(.*?)endbfrange', tu_txt, re.DOTALL):
                for rm in re.finditer(r'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', m.group(1)):
                    c0, c1, u0 = int(rm.group(1), 16), int(rm.group(2), 16), int(rm.group(3), 16)
                    if 0 <= c1 - c0 <= 512:
                        for k in range(c1 - c0 + 1):
                            known_tu[c0 + k] = u0 + k

    if not is_type0 and offs and 'palatinolinotype' in fname.lower():
        import hashlib

        for code, gid in seq_c2g.items():
            if known_tu.get(code) != ord('$') or not _has_contour(gid):
                continue
            start = tabs['glyf'][0]
            blob = raw[start + offs[gid]:start + offs[gid + 1]]
            if letters := _TEXT_LIGATURES.get(hashlib.sha256(blob).hexdigest()[:28]):
                gid_to_uni[gid] = letters

    # Fallback GID -> Unicode tables for un-renumbered full/subset TrueType fonts
    if not gid_to_uni:
        if (nglyphs == 1328 and _is_empty_contour(561)
                and ('palatinolinotype' in fname.lower() or _has_contour(556)
                     or any(_has_contour(g) for g in range(3, 29))
                     or any(_has_contour(g) for g in range(138, 164)))):
            # PalatinoLinotype un-renumbered TrueType GID layout
            for g in range(3, 29):
                gid_to_uni[g] = chr(ord('A') + g - 3)
            for g in range(138, 164):
                gid_to_uni[g] = chr(ord('a') + g - 138)
            for g in range(342, 352):
                gid_to_uni[g] = chr(ord('0') + g - 342)
            gid_to_uni.update(_PALATINO_PUNCT_GIDS)
        elif known_tu:
            letter_deltas = {
                uni - cid for cid, uni in known_tu.items()
                if (0x41 <= uni <= 0x5A or 0x61 <= uni <= 0x7A) and cid > 0
            }
            if len(letter_deltas) == 1:
                delta = next(iter(letter_deltas))
                sp_gid = 32 - delta
                if 1 <= sp_gid <= 32 and _is_empty_contour(sp_gid):
                    for g in range(sp_gid, min(nglyphs, 126 - delta + 1)):
                        if g == sp_gid or _has_contour(g):
                            gid_to_uni[g] = chr(g + delta)
        elif not has_tu and nglyphs >= 200 and _is_empty_contour(3):
            # Standard TrueType ASCII GID layout (GID 3 == ' ', GID 4..97 == '!'..'~')
            for g in range(3, min(nglyphs, 98)):
                if g == 3 or _has_contour(g):
                    gid_to_uni[g] = chr(g + 29)
            for g, ch in _STD_TTF_EXTRA_GIDS.items():
                if g < nglyphs and _has_contour(g):
                    gid_to_uni[g] = ch

    if not gid_to_uni:
        return {}

    if is_type0:
        if hasattr(cid_to_gid_obj, 'get_data'):
            try:
                cg_raw = cid_to_gid_obj.get_data()
                n_cids = len(cg_raw) // 2
                c2g = {cid: g for cid, g in enumerate(struct.unpack(f'>{n_cids}H', cg_raw[:2 * n_cids])) if g}
            except Exception:
                c2g = {}
        else:
            c2g = {g: g for g in gid_to_uni}
    else:
        c2g = seq_c2g

    if code32_widths is not None and 32 in c2g and c2g[32] == c2g.get(0xf020):
        if width := _ttf_advance(raw, tabs, c2g[32]):
            code32_widths[fname] = width
    return {code: gid_to_uni[gid] for code, gid in c2g.items() if gid in gid_to_uni}


def _text_font_char_maps(
        page, music_fonts: set[str], code32_widths: dict[str, float] | None = None,
) -> dict[str, tuple[dict[int, str], str | None, bool]]:
    """Builds `{fontname: ({raw_code: unicode_str}, base_codec, has_tounicode)}` for non-music text fonts from
    `/Encoding /Differences`, embedded CFF `FontFile3`, and embedded TrueType `FontFile2` tables."""
    out: dict[str, tuple[dict[int, str], str | None, bool]] = {}
    res = getattr(getattr(page, 'page_obj', None), 'resources', None)
    if not res:
        return out
    fonts = res.get('Font')
    if hasattr(fonts, 'resolve'):
        fonts = fonts.resolve()
    if not isinstance(fonts, dict):
        return out

    for val in fonts.values():
        fobj = val.resolve() if hasattr(val, 'resolve') else val
        if not isinstance(fobj, dict):
            continue
        bf = fobj.get('BaseFont')
        if bf is None:
            continue
        fname = bf.name if hasattr(bf, 'name') else str(bf).lstrip('/')
        if (fname in music_fonts or _is_smufl(fname) or _is_sonata(fname) or _is_special_music(fname)
                or _is_aloisen(fname) or _is_nwc(fname) or _is_byzantine(fname)
                or _is_symbolic_ornament_font(fname)):
            continue
        sub = fobj.get('Subtype')
        sub_name = sub.name if hasattr(sub, 'name') else str(sub or '').lstrip('/')
        is_type0 = sub_name == 'Type0'
        has_tu = 'ToUnicode' in fobj

        enc = fobj.get('Encoding')
        if hasattr(enc, 'resolve'):
            enc = enc.resolve()
        codec: str | None = None
        diff_map: dict[int, str] = {}
        if isinstance(enc, dict):
            base_enc = enc.get('BaseEncoding')
            base_str = base_enc.name if hasattr(base_enc, 'name') else str(base_enc or '')
            if 'WinAnsi' in base_str:
                codec = 'cp1252'
            elif 'MacRoman' in base_str:
                codec = 'mac_roman'
            elif 'Standard' in base_str or (not base_str and sub_name in ('Type1', 'Type1C')):
                codec = 'standard'
            diffs = enc.get('Differences')
            if hasattr(diffs, 'resolve'):
                diffs = diffs.resolve()
            if isinstance(diffs, (list, tuple)):
                code = 0
                for item in diffs:
                    if isinstance(item, int):
                        code = item
                    else:
                        gname = item.name if hasattr(item, 'name') else str(item).lstrip('/')
                        dec = decode_ps_glyph_name(gname)
                        if dec is not None:
                            diff_map[code] = dec
                        code += 1
        elif not is_type0:
            enc_str = enc.name if hasattr(enc, 'name') else str(enc or '')
            if 'WinAnsi' in enc_str:
                codec = 'cp1252'
            elif 'MacRoman' in enc_str:
                codec = 'mac_roman'
            elif sub_name in ('Type1', 'Type1C'):
                codec = 'standard'

        cmap: dict[int, str] = {}
        if not (is_legacy_slavonic_font(fname) or is_legacy_romanian_font(fname) or is_legacy_greek_font(fname)):
            cmap.update(_cff_text_glyph_map(fobj, is_type0=is_type0))
            if not cmap:
                cmap.update(_ttf_text_glyph_map(fobj, is_type0=is_type0, fname=fname,
                                                code32_widths=code32_widths))
        elif is_type0 and not has_tu and is_legacy_greek_font(fname):
            # Type0 SymbolGreek without ToUnicode: unfold GIDs 3..97 -> ASCII 32..126 before word-level SymbolGreek decode
            cmap.update(_ttf_text_glyph_map(fobj, is_type0=True, fname=fname))
        cmap.update(diff_map)
        # PDFMiner already applied the Differences table. Do not map a decoded character twice.
        if codec == 'cp1252' and sub_name == 'TrueType':
            for decoded in diff_map.values():
                if len(decoded) == 1 and decoded.isprintable():
                    cmap.pop(ord(decoded), None)
        if cmap or codec is not None:
            out[fname] = (cmap, codec, has_tu)
    return out


def extract_decoded_pdf_words(page, music_fonts: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Extracts deterministic UTF-8 text words from `page.chars`, decoding `/Differences` glyph names, embedded
    CFF/TrueType tables, legacy Slavonic/Romanian/Greek fonts, deduplicating faux-bold glyph stacks, and rejoining
    mid-word inline font switches (e.g. `VremyaFWF` + `CyrillicLasCC` yat `ѣ` -> `бѣхъ`).

    Returns `(words, unmapped_chars)` where `unmapped_chars` holds any residual non-ornament `unknown` / `(cid:...)`
    characters so vector pages with undecodable Type3/CID lyric fonts can trigger 300-DPI OCR when requested.
    """
    from pdfplumber.utils import extract_words as _extract_words

    mfonts = set(music_fonts or ())
    code32_widths: dict[str, float] = {}
    tmaps = _text_font_char_maps(page, mfonts, code32_widths)
    decoded_chars: list[dict] = []
    unmapped_chars: list[dict] = []

    for char in getattr(page, 'chars', ()):
        fname = char.get('fontname') or ''
        if (fname in mfonts or _is_smufl(fname) or _is_sonata(fname) or _is_special_music(fname)
                or _is_aloisen(fname) or _is_nwc(fname) or _is_byzantine(fname)):
            continue
        txt = char.get('text') or ''
        if not txt:
            continue
        if not fname or fname == 'unknown':
            if txt.strip():
                unmapped_chars.append(char)
            continue
        if _is_symbolic_ornament_font(fname):
            continue

        f_codec = None
        raw_space = False
        if fname in tmaps:
            cmap, f_codec, has_tu = tmaps[fname]
            # In a symbolic TrueType subset, raw code 32 can print a letter or punctuation.
            # Keep a decoded space unless the font confirms the same glyph at U+F020.
            raw_space = (txt == ' ' and not has_tu and f_codec is None and 32 in cmap
                         and cmap[32] == cmap.get(0xf020))
            if cmap and (txt != ' ' or raw_space):
                needs_map = (
                    not has_tu
                    or (txt == '$' and cmap.get(ord('$')) == 'tt')
                    or '(cid:' in txt
                    or any('\ue000' <= c <= '\uf8ff' or ord(c) < 0x20 for c in txt)
                )
                if needs_map:
                    rc = _raw_code(txt, f_codec)
                    if rc is not None:
                        mapped = cmap.get(rc)
                        if mapped is None and 0xF000 <= rc <= 0xF0FF:
                            mapped = cmap.get(rc - 0xF000)
                        # WinAnsi 133 represents an ellipsis. The font can map it to a control character.
                        if mapped is not None and not (f_codec == 'cp1252' and txt == '…' and mapped == '\x85'):
                            txt = mapped

        if is_legacy_slavonic_font(fname):
            pref_std = True if f_codec == 'standard' else (False if f_codec == 'cp1252' else None)
            txt = decode_legacy_slavonic(txt, fname, prefer_std_enc=pref_std)
        elif is_legacy_romanian_font(fname):
            txt = decode_legacy_romanian(txt)
        elif is_legacy_greek_font(fname):
            txt = _unfold_pua_and_std_cid(txt, std_ascii_gid=True)

        if '(cid:' in txt or (txt.strip() and all('\ue000' <= c <= '\uf8ff' or c.isspace() for c in txt)):
            unmapped_chars.append(char)
            continue
        if any('\ue000' <= c <= '\uf8ff' for c in txt):
            txt = ''.join(c for c in txt if not ('\ue000' <= c <= '\uf8ff'))
            if not txt.strip():
                unmapped_chars.append(char)
                continue
        if not txt:
            continue
        c_new = dict(char, text=txt) if txt != char.get('text') else char
        # A subset can give punctuation the default width of a missing glyph in the PDF.
        if (raw_space and txt != ' ' and fname in code32_widths and char.get('upright')
                and (size := char.get('size', 0)) > 0):
            c_new['x1'] = min(char['x1'], char['x0'] + code32_widths[fname] * size)
        decoded_chars.append(c_new)

    if not decoded_chars:
        return [], unmapped_chars

    # Deduplicate faux-bold stacked duplicate glyphs (e.g. 4x 0.48pt-offset overlays in `pascha.tro.rom.and.eng.pdf`)
    deduped_chars: list[dict] = []
    buckets: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for ch in decoded_chars:
        txt = ch['text']
        if not txt.strip():
            deduped_chars.append(ch)
            continue
        x0 = float(ch['x0'])
        top = float(ch['top'])
        sz = max(4.0, float(ch.get('size') or (float(ch['bottom']) - top) or 10.0))
        tol = max(0.75, 0.07 * sz)
        y_bin = int(round(top / 2.0))
        is_dup = False
        for yb in (y_bin - 1, y_bin, y_bin + 1):
            for px0, ptop in buckets.get((txt, yb), ()):
                if abs(x0 - px0) <= tol and abs(top - ptop) <= tol:
                    is_dup = True
                    break
            if is_dup:
                break
        if not is_dup:
            buckets.setdefault((txt, y_bin), []).append((x0, top))
            deduped_chars.append(ch)

    raw_words = _extract_words(
        deduped_chars, x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False, extra_attrs=['fontname', 'size'],
    )
    # A large font descent can put the box center near the bottom of a short tempo instruction.
    descents = {(c['fontname'], c['size']): c['matrix'][5] - c['y0'] for c in deduped_chars
                if c.get('upright') and c.get('matrix') and 'y0' in c}
    norm_words: list[dict] = []
    for w in raw_words:
        fn = w.get('fontname') or ''
        nt = normalize_lyric(w.get('text', ''), fn)
        if not nt.strip():
            continue
        # An italic instruction can touch a measure number on a different baseline.
        if (nt[-1].isdigit() and re.search('italic|oblique', fn, re.I)
                and (pair := re.fullmatch(r'([a-zA-Z]{3,}\.?)([1-9]\d*)', nt)) and expression.normalize(pair[1])):
            chars = [c for c in deduped_chars if c['fontname'] == fn and c['size'] == w['size']
                     and w['x0'] <= c['x0'] and c['x1'] <= w['x1'] and w['top'] <= c['top'] and c['bottom'] <= w['bottom']]
            pieces = _extract_words(chars, x_tolerance=1.5, y_tolerance=0.3, extra_attrs=['fontname', 'size'])
            if tuple(piece['text'] for piece in pieces) == pair.groups():
                norm_words.extend(pieces)
                continue
        word = dict(w, text=nt)
        descent = descents.get((fn, w['size']))
        if descent is not None and 0.3 * w['size'] < descent < 0.5 * w['size']:
            word['ink_y'] = w['bottom'] - descent - 0.33 * w['size']
        norm_words.append(word)

    # Merge touching same-baseline word fragments split solely by an inline mid-word font/size switch
    # (e.g. `VremyaFWF` 'б' + `CyrillicLasCC` 'ѣ' + `VremyaFWF` 'хъ' -> 'бѣхъ').
    merged_words: list[dict] = []
    for w in norm_words:
        if merged_words:
            prev = merged_words[-1]
            attr_switch = (prev.get('fontname') != w.get('fontname')) or (prev.get('size') != w.get('size'))
            if attr_switch and abs(float(w['bottom']) - float(prev['bottom'])) <= 1.5:
                min_sz = max(4.0, min(float(prev.get('size') or 10.0), float(w.get('size') or 10.0)))
                dx = float(w['x0']) - float(prev['x1'])
                if (-0.6 <= dx <= max(1.0, 0.10 * min_sz)
                        and has_lyric_letters(prev['text']) and has_lyric_letters(w['text'])
                        and prev['text'][-1:] not in _HYPHENS and w['text'][:1] not in _HYPHENS):
                    prev['text'] = prev['text'] + w['text']
                    prev['x1'] = max(float(prev['x1']), float(w['x1']))
                    prev['top'] = min(float(prev['top']), float(w['top']))
                    prev['bottom'] = max(float(prev['bottom']), float(w['bottom']))
                    prev['fontname'] = w.get('fontname')
                    prev['size'] = w.get('size')
                    continue
        merged_words.append(w)

    return merged_words, unmapped_chars


def _signs(page) -> tuple[list[dict], list[dict], set[str]]:
    """(the signs of the music fonts, the other characters, detected music font names). Each sign: 'kind', 'x'
    (its origin), 'y' (its baseline, from the top of the page), 'wide' (its advance), 'size'."""
    music, plain = [], []
    glyph_maps = _font_glyph_maps(page)
    fonts: dict[str, Counter] = {}
    other_chars: dict[str, Counter] = {}
    for char in page.chars:
        name = char['fontname']
        if name in glyph_maps or _is_smufl(name) or _is_special_music(name) or _is_aloisen(name) or _is_nwc(name):
            continue
        if _is_sonata(name):
            fonts.setdefault(name, Counter())[char['text']] += 1
        elif name != 'unknown' and not _is_byzantine(name):
            other_chars.setdefault(name, Counter())[char['text']] += 1
    # Detect anonymized music fonts (e.g. Microsoft Print to PDF 'CIDFont+F1' or Windows PScript 'TTE...t00')
    # by their unambiguous SMuFL, Private-Use-Area Sonata, MacRoman/WinAnsi Sonata, or NWC2STDA code points.
    auto_smufl: set[str] = set()
    auto_pua_sonata: set[str] = set()
    auto_nwc: set[str] = set()
    for name, cnt in other_chars.items():
        smufl_heads = sum(v for ch, v in cnt.items() if len(ch) == 1 and SMUFL.get(ord(ch)) in HEADS)
        if smufl_heads >= 2:
            auto_smufl.add(name)
            continue
        pua_heads = sum(v for ch, v in cnt.items()
                        if len(ch) == 1 and 0xF000 <= ord(ch) <= 0xF0FF and SONATA.get(ord(ch) - 0xF000) in HEADS)
        pua_other = sum(v for ch, v in cnt.items()
                        if len(ch) == 1 and 0xF000 <= ord(ch) <= 0xF0FF
                        and (SONATA.get(ord(ch) - 0xF000) or '').startswith(('clef', 'flag', 'sharp', 'flat', 'natural', 'rest')))
        if pua_heads >= 2 and pua_other >= 1:
            auto_pua_sonata.add(name)
            continue
        mac_heads = sum(v for ch, v in cnt.items() if ch in ('\u0153', '\u02d9', '\u00cf', '\u00fa'))
        son_other = sum(v for ch, v in cnt.items() if ch in ('&', '?', '#', 'b', 'n', 'j', 'J', 'w'))
        tot_m = max(1, sum(cnt.values()))
        if mac_heads >= 2 and son_other >= 1 and sum(cnt.get(v, 0) for v in ('a', 'e', 'i', 'o')) <= 0.10 * tot_m:
            fonts[name] = cnt
            continue
        tot_c = sum(v for ch, v in cnt.items() if ch.strip())
        nwc_heads = sum(v for ch, v in cnt.items() if ch in ('k', 'j', 'i', '\uf06b', '\uf06a', '\uf069'))
        nwc_flags = sum(v for ch, v in cnt.items() if ch in ('\u201a', '\u2021', '\uf082', '\uf087'))
        nwc_clefs = sum(v for ch, v in cnt.items() if ch in ('a', 'b', '\uf061', '\uf062'))
        if tot_c >= 10 and nwc_heads >= 4 and nwc_heads >= 0.35 * tot_c and nwc_flags >= 1 and nwc_clefs >= 1:
            auto_nwc.add(name)
    codecs = {name: _codec(texts) for name, texts in fonts.items()}
    music_fonts = set(glyph_maps) | set(codecs) | auto_smufl | auto_pua_sonata | auto_nwc
    parentheses = []
    frames = []
    extra_flags = []
    pitch_descents = {}
    for char in page.chars:
        name, text = char['fontname'], char['text']
        y = char['bottom'] - (char['matrix'][5] - char['y0'])
        sign = {'x': float(char['x0']), 'y': float(y), 'wide': float(char['x1'] - char['x0']), 'size': float(char['size']),
                'text': text}
        if (name.split('+')[-1] == 'Petrucci' and text == '˚' and sign['size'] > 0
                and abs(sign['wide'] / sign['size'] - .331) < .002):
            extra_flags.append(sign)
            continue
        if (name.split('+')[-1] == 'Petrucci' and text == '}' and sign['size'] > 0
                and abs(sign['wide'] / sign['size'] - 0.597) < .002):
            # This glyph supplies both parentheses for an accidental in another font.
            frames.append(sign)
            continue
        if name in glyph_maps:
            cmap, gcodec = glyph_maps[name]
            rc = _raw_code(text, gcodec)
            kind = cmap.get(rc) if rc is not None else None
            if kind and kind.startswith('parenthesized '):
                kind = kind.removeprefix('parenthesized ')
                sign['parentheses'] = True
        elif _is_smufl(name) or name in auto_smufl:
            music_fonts.add(name)
            if text in ('\ue26a', '\ue26b'):
                parentheses.append(sign)
                continue
            kind = SMUFL.get(ord(text[0])) if len(text) == 1 else None
            if name.split('+')[-1] == 'FinaleMaestro' and text in _FINALE_COURTESIES:
                kind = _FINALE_COURTESIES[text]
                sign['parentheses'] = True
        elif _is_aloisen(name):
            music_fonts.add(name)
            kind = ALOISEN.get(ord(text[0])) if len(text) == 1 else None
            # Aloisen flags ('I' up, 'Y' down) are anchored at the notehead left/baseline rather than the stem tip,
            # so shift toward the free end of the stem (upward stems sit on the right side of the notehead).
            if kind and kind.startswith('flag '):
                shift = 0.75 * sign['size']
                if 'up' in kind:
                    sign['x'] += 0.29 * sign['size']
                    sign['y'] -= shift
                else:
                    sign['y'] += shift
        elif _is_nwc(name) or name in auto_nwc:
            music_fonts.add(name)
            kind = None
            if len(text) == 1:
                cp = ord(text)
                if 0xF000 <= cp <= 0xF0FF:
                    nwc_code = cp - 0xF000
                elif cp < 256:
                    nwc_code = cp
                else:
                    try:
                        nwc_code = text.encode('cp1252')[0]
                    except (UnicodeEncodeError, IndexError):
                        nwc_code = None
                kind = NWC2.get(nwc_code) if nwc_code is not None else None
                if kind and kind.startswith('symbol '):
                    sign['symbol_font'] = 'NWC2STDA'
            # NWC2STDA upward flags sit ~2 staff spaces (0.40 * size) below the stem tip; downward flags sit right at it.
            if kind and kind.startswith('flag up '):
                sign['y'] -= 0.40 * sign['size']
        elif (text == 'c' and name.split('+')[-1] == 'Toccata' and sign['size'] > 0
              and abs(sign['wide'] - .969 * sign['size']) < .002 * sign['size']):
            # A single glyph prints the complete crescendo instruction.
            music_fonts.add(name)
            kind = 'dynamic cresc.'
        elif _is_special_music(name):
            music_fonts.add(name)
            # Sibelius OpusSpecial / OpusSpecialStd puts augmentation dots at U+2122 ('™').
            if text == '\u2122':
                kind = 'dot'
            elif (name.split('+')[-1] == 'Bach' and text in ('!', '\uf021')
                  and abs(sign['wide'] - .336 * sign['size']) < .002 * sign['size']):
                # This sign gives an option. It cannot set the key or change a written pitch.
                kind = 'editorial sharp'
            elif 'EngraverFontExtras' in name:
                # Keep the printed arrow. Its tuning depends on the chant tradition.
                ch = chr(ord(text) - 0xF000) if len(text) == 1 and 0xF000 <= ord(text) <= 0xF0FF else text
                kind = {'j': 'flat', 'L': 'sharp'}.get(ch)
                if kind:
                    sign['accidental'] = 'flat-up' if kind == 'flat' else 'sharp-down'
            else:
                kind = None
        elif name in auto_pua_sonata:
            kind = SONATA.get(ord(text) - 0xF000) if len(text) == 1 and 0xF000 <= ord(text) <= 0xF0FF else None
        elif name in codecs:
            kind = None
            if codecs[name] == 'standard':
                code = _raw_code(text, 'standard')
                kind = (ODD_CLEFS.get(text) and 'maybe ' + ODD_CLEFS[text]) if len(text) == 1 else None
                kind = kind or SONATA.get(code)
                if kind is None and 'Tamburo' in name and code == 0x33:
                    kind = 'head half'
            elif len(text) == 1:
                if 0xF000 <= ord(text) <= 0xF0FF:
                    code = ord(text) - 0xF000
                elif text in ODD:
                    code = ODD[text]
                else:
                    try:
                        code = text.encode(codecs[name])[0]
                    except UnicodeEncodeError:
                        code = None
                kind = ODD_CLEFS.get(text) and 'maybe ' + ODD_CLEFS[text] or SONATA.get(code)
                if kind is None and 'Tamburo' in name and code == 0x33:
                    kind = 'head half'
        else:
            if text.strip() and not _is_byzantine(name):
                plain.append(char)
            continue
        if len(text) == 1 and (name in codecs or name in auto_pua_sonata or 'EngraverFontExtras' in name
                               or (name in glyph_maps and kind is None)):
            ch = chr(ord(text) - 0xF000) if 0xF000 <= ord(text) <= 0xF0FF else text
            family = name.split('+')[-1]
            # Encore prints the two strokes and the two dots as separate Anastasia glyphs.
            if family == 'Anastasia':
                size = sign['size']
                if ch in ('Ó', '”') and abs(sign['wide'] - 0.455 * size) < 0.002 * size:
                    music.extend(dict(sign, kind='bar', x=sign['x'] + offset * size) for offset in (0.2155, 0.38))
                    continue
                if ch in ('(', ')') and abs(sign['wide'] - 0.165 * size) < 0.002 * size:
                    # Encore puts the parentheses one staff space below the pitch baseline.
                    side = '\ue26a' if ch == '(' else '\ue26b'
                    parentheses.append(dict(sign, text=side, y=sign['y'] - 0.25 * size))
                    continue
                if ch == '{' and abs(sign['wide'] - 0.126 * size) < 0.002 * size:
                    music.extend(dict(sign, kind='repeat dot', y=sign['y'] - offset * size) for offset in (0.632, 0.37))
                    continue
            # A Maestro subset can map the combined mp to Greek capital omicron.
            if family == 'Maestro' and ch == '\u039f' and abs(sign['wide'] - 0.859 * sign['size']) < 0.002 * sign['size']:
                kind = 'dynamic mp'
            if family == 'Maestro' and ch == 'O' and abs(sign['wide'] - 0.30 * sign['size']) < 0.005 * sign['size']:
                kind = 'ison diamond'
            # A PDF can omit the Maestro name. Check the full advance of the sign and its parentheses.
            if (name in codecs or name in auto_pua_sonata) and not _is_sonata(name) and ch in ('a', 'A', 'N'):
                width = {'a': 0.480, 'A': 0.436, 'N': 0.435}[ch]
                if abs(sign['wide'] - width * sign['size']) <= 0.002 * sign['size']:
                    family = 'Maestro'
            # This small glyph uses the full staff font size. It can sit above a slur.
            if family == 'Maestro' and ch == 'i' and abs(sign['wide'] - 0.156 * sign['size']) < 0.002 * sign['size']:
                kind = 'editorial flat'
            accidental = PARENTHESIZED.get(family, {}).get(ch)
            if family == 'Maestro' and ch in _MAESTRO_COURTESIES:
                mark, width = _MAESTRO_COURTESIES[ch]
                if abs(sign['wide'] - width * sign['size']) < 0.002 * sign['size']:
                    accidental = mark
            if accidental:
                kind = accidental
                sign['parentheses'] = True
        # An explicit font map can identify the natural but omit its parentheses.
        if (kind == 'natural' and text in ('N', '\uf04e')
                and any(abs(sign['wide'] - width * sign['size']) < 0.002 * sign['size'] for width in (0.435, 0.664))):
            sign['parentheses'] = True
        if (name.split('+')[-1] == 'Anastasia' and text == '£'
                and abs(sign['wide'] - .244 * sign['size']) < .002 * sign['size']):
            kind = 'triplet number'
        if (name.split('+')[-1] == 'Anastasia' and text == 'Á'
                and abs(sign['wide'] - 0.30 * sign['size']) < 0.01 * sign['size']):
            kind = 'pitch strokes'
        if kind is None and name in codecs:
            # Some ToUnicode entries give both the Mac Roman and private-use forms of one sign.
            if len(text) == 2 and 0xF000 <= ord(text[1]) <= 0xF0FF:
                kind = vector_dynamics.SONATA.get(ord(text[1]) - 0xF000)
            if 'Maestro' in name and (text == '\uf0a7' or _raw_code(text, codecs[name]) == 0xA7):
                kind = 'dynamic sfz'
        if kind:
            # A PDF text rise can lift a note and its sign above the lyrics. The matrix omits the rise.
            if (kind in HEADS or kind in ('flat', 'sharp', 'natural')) and char.get('upright') \
                    and char['matrix'][5] < char['y0']:
                key = name, round(sign['size'], 2)
                if key not in pitch_descents:
                    descents = Counter(round(c['matrix'][5] - c['y0'], 4) for c in page.chars
                                       if c['fontname'] == name and c.get('upright') and round(c['size'], 2) == key[1])
                    descent, count = descents.most_common(1)[0]
                    pitch_descents[key] = descent if descent >= 0 and count > sum(descents.values()) / 2 else None
                if pitch_descents[key] is not None:
                    sign['y'] = float(char['bottom'] - pitch_descents[key])
            # Finale can draw each voice separately. Two adjacent heads on one line can have different signs.
            if music and kind in ('sharp', 'flat', 'natural') and (
                    music[-1]['kind'] in HEADS or music[-1]['kind'] == 'ison diamond'):
                previous = music[-1]
                if abs(previous['y'] - sign['y']) < 0.05 * sign['size'] and 0 < previous['x'] - sign['x'] <= 1.25 * sign['size']:
                    if previous['kind'] == 'ison diamond':
                        # The melody can have another sign beside the same column.
                        previous['local_signs'] = [dict(sign, kind=kind)]
                        continue
                    sign['paired_head'] = previous['x']
                    sign['paired_order'] = len(music)
            if kind in HEADS and name.split('+')[-1] == 'Anastasia':
                sign['encore'] = True
            music.append(dict(sign, kind=kind))
    for upper in extra_flags:
        # The upper flag uses the same origin on the stem, one staff space above the eighth flag.
        size = upper['size']
        lower = [s for s in music if s['kind'] == 'flag up 1' and s['text'] == 'j'
                 and abs(s['x'] - upper['x']) < .015 * size and abs(s['size'] - size) < .01 * size
                 and abs(s['wide'] - upper['wide']) < .01 * size and abs(s['y'] - upper['y'] - size / 4) < .025 * size]
        if len(lower) == 1:
            lower[0].update(kind='flag up 2', y=upper['y'])
    # Check both sides at the pitch of the accidental.
    if parentheses or frames:
        for s in music:
            if s['kind'] not in ('sharp', 'flat', 'natural'):
                continue
            size = s['size']
            left, right = s['x'], s['x'] + s['wide']
            if s.get('accidental') in ('flat-up', 'sharp-down') and any(
                    abs(p['y'] - s['y']) < .035 * size and p['x'] < left < right < p['x'] + p['wide']
                    and abs(p['x'] + p['wide'] / 2 - (left + right) / 2) < .08 * size for p in frames):
                s['parentheses'] = True
            near = [p for p in parentheses if abs(p['y'] - s['y']) < 0.05 * size]
            if (any(p['text'] == '\ue26a' and 0 < left - p['x'] < 0.25 * size for p in near)
                    and any(p['text'] == '\ue26b' and abs(p['x'] - right) < 0.12 * size for p in near)):
                s['parentheses'] = True
    # Upgrade NoteWorthy Composer treble clefs paired with a small '8' below them (`clef 8vb`) to `clef G8` (G8vb).
    oct8 = [s for s in music if s['kind'] == 'clef 8vb']
    if oct8:
        music = [s for s in music if s['kind'] != 'clef 8vb']
        for o in oct8:
            for s in music:
                if s['kind'] == 'clef G' and abs(o['x'] - s['x']) <= 0.8 * s['size'] and 0 < o['y'] - s['y'] <= 1.2 * s['size']:
                    s['kind'] = 'clef G8'
                    break
    # Some PDF writers (e.g. LilyPond / Emmentaler) emit identical glyphs twice at the exact same position
    # (for instance doubling clefs and key-signature sharps); keep one copy per (kind, x, y).
    if music:
        music.sort(key=lambda s: (s['kind'], round(s['x'], 1), round(s['y'], 1)))
        deduped = [music[0]]
        for s in music[1:]:
            prev = deduped[-1]
            if s['kind'] == prev['kind'] and abs(s['x'] - prev['x']) <= 0.2 and abs(s['y'] - prev['y']) <= 0.2:
                continue
            deduped.append(s)
        music = deduped
    return music, plain, music_fonts


def _beam_corners(points):
    """Recognize a sloped beam with short horizontal caps at its ends."""
    if len(points) not in (5, 6):
        return
    left, right = min(x for x, _ in points), max(x for x, _ in points)
    if right - left < 3 or any(min(x - left, right - x) > 0.35 for x, _ in points):
        return
    a = [y for x, y in points if x - left <= 0.35]
    b = [y for x, y in points if right - x <= 0.35]
    if (min(len(a), len(b)) < 2 or min(max(a) - min(a), max(b) - min(b)) < 1
            or abs((max(a) - min(a)) - (max(b) - min(b))) > 0.25):
        return
    return [(left, min(a)), (right, min(b)), (right, max(b)), (left, max(a))]


def _strokes(page) -> tuple[list[dict], list[dict], list[dict]]:
    """The drawn lines of a page as (level strokes, upright strokes, slanted thick strokes and filled shapes).
    A level stroke: 'y', 'x0', 'x1', 'thick'. An upright stroke: 'x', 'top', 'bottom'. A shape: its corner points."""
    level, upright, shapes = [], [], []
    pg_h = float(getattr(page, 'height', 0) or 0)

    def add(x0, top, x1, bottom, thick):
        if pg_h > 0 and (bottom < -5.0 or top > pg_h + 5.0):
            return
        if abs(bottom - top) <= THIN and x1 - x0 > abs(bottom - top):
            level.append({'y': (top + bottom) / 2, 'x0': x0, 'x1': x1, 'thick': max(thick, abs(bottom - top))})
        elif abs(x1 - x0) <= THIN:
            upright.append({'x': (x0 + x1) / 2, 'top': top, 'bottom': bottom})

    # A printer driver draws a thick stroke (a beam, a ledger line) as a pile of hair lines, one under the other:
    # a pile is one stroke, or one shape when it is slanted or thick.
    hairs = []
    for line in page.lines:
        points = sorted((float(x), float(y)) for x, y in line.get('pts') or [])
        if len(points) == 2 and points[1][0] - points[0][0] > THIN:
            hairs.append((round(points[0][0], 1), round(points[1][0], 1), points[0][1], points[1][1], line.get('linewidth') or 0))
        else:
            add(line['x0'], line['top'], line['x1'], line['bottom'], line.get('linewidth') or 0)
    piles: list[list[tuple]] = []
    for hair in sorted(hairs):
        last = piles[-1][-1] if piles else None
        if last and hair[:2] == last[:2]:
            # At 300 dpi, adjacent strokes touch at a spacing of 0.24 points.
            limit = max(PILE, min(hair[4], last[4], 0.5) + 1e-6)
            if (0 <= hair[2] - last[2] <= limit
                    and abs((hair[3] - hair[2]) - (last[3] - last[2])) <= PILE):
                piles[-1].append(hair)
                continue
        piles.append([hair])
    for pile in piles:
        (x0, x1, y0, y1, thick), last = pile[0], pile[-1]
        high = last[2] - y0 + thick
        if len(pile) >= 3 and (abs(y1 - y0) > 0.3 or high > THIN):
            half = thick / 2
            shapes.append({'points': [(x0, y0 - half), (x1, y1 - half), (x1, last[3] + half), (x0, last[2] + half)], 'thick': high})
        elif abs(y1 - y0) <= 0.3:
            add(x0, min(y0, y1), x1, max(last[2], last[3]), high)
    for box in page.rects:
        if box.get('fill') or box.get('stroke'):
            if min(box['x1'] - box['x0'], box['bottom'] - box['top']) <= THIN:
                add(box['x0'], box['top'], box['x1'], box['bottom'], 0)
            else:
                shapes.append({'points': [(box['x0'], box['top']), (box['x1'], box['top']), (box['x1'], box['bottom']),
                                          (box['x0'], box['bottom'])], 'thick': 0,
                               'rect_fill': bool(box.get('fill') and not box.get('stroke'))})
    for curve in page.curves:
        points = [(float(x), float(y)) for x, y in curve.get('pts', [])]
        if any(step[0] in 'cvy' for step in curve.get('path') or []) and len(points) >= 2:
            # A drawn curve is a bow (a tie, a slur) or a brace, never a line or a beam. Its points are the ends of
            # its pieces: a bow of two curves has its two ends only.
            shapes.append({'points': points, 'thick': 0, 'bow': True, 'fill': bool(curve.get('fill'))})
            continue
        if len(points) >= 2 and points[0] == points[-1]:
            points = points[:-1]
        if len(points) == 2:
            (x0, y0), (x1, y1) = sorted(points)
            thick = curve.get('linewidth') or 0
            if abs(y1 - y0) <= 0.3 or abs(x1 - x0) <= 0.3:
                add(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), thick)
            elif curve.get('stroke') and thick > 0:
                # A thick slanted stroke (a beam of Encore): the shape that the stroke covers.
                half = thick / 2
                shapes.append({'points': [(x0, y0 - half), (x1, y1 - half), (x1, y1 + half), (x0, y0 + half)], 'thick': thick})
        elif len(points) == 4 and curve.get('fill'):
            shapes.append({'points': points, 'thick': 0})
        elif len(points) > 4:
            corners = _beam_corners(points) if curve.get('fill') else None
            if corners:
                shapes.append({'points': corners, 'thick': 0})
            else:
                shapes.append({'points': points, 'thick': 0, 'bow': True, 'fill': bool(curve.get('fill'))})
    # Some PDF generators (e.g. Encore/Quartz) draw curved slurs/ties via a Bezier clipping path (W* n)
    # followed by a filled bounding-box rectangle (re f), which pdfplumber exposes as an unclipped rect_fill
    # sitting inside the same bounding box as the bow curves. Drop those phantom rects so they are never read as beams.
    bow_boxes = [
        (min(pt[0] for pt in s['points']), max(pt[0] for pt in s['points']),
         min(pt[1] for pt in s['points']), max(pt[1] for pt in s['points']))
        for s in shapes if s.get('bow') and s['points']
    ]
    if bow_boxes:
        kept_shapes = []
        for s in shapes:
            if s.get('rect_fill') and s['points']:
                rx0 = min(pt[0] for pt in s['points'])
                rx1 = max(pt[0] for pt in s['points'])
                ry0 = min(pt[1] for pt in s['points'])
                ry1 = max(pt[1] for pt in s['points'])
                if any(abs(rx0 - bx0) <= 2.0 and abs(rx1 - bx1) <= 2.0
                       and abs(ry0 - by0) <= 2.0 and abs(ry1 - by1) <= 2.0
                       for bx0, bx1, by0, by1 in bow_boxes):
                    continue
            kept_shapes.append(s)
        shapes = kept_shapes
    return level, upright, shapes


def _joined(level: list[dict]) -> list[dict]:
    """Level strokes that meet end to end at one height are one line (MuseScore draws a staff line bar by bar)."""
    out: list[dict] = []
    for stroke in sorted(level, key=lambda stroke: (round(stroke['y'], 1), stroke['x0'])):
        last = out[-1] if out else None
        if last and abs(last['y'] - stroke['y']) <= 0.25 and stroke['x0'] - last['x1'] <= 1.0 and last['x0'] - stroke['x1'] <= 1.0:
            if stroke['x1'] - stroke['x0'] > last['x1'] - last['x0']:
                last['y'] = stroke['y']
            last['x0'], last['x1'] = min(last['x0'], stroke['x0']), max(last['x1'], stroke['x1'])
        else:
            out.append(dict(stroke))
    return out


def _staves(level: list[dict], signs: list[dict]) -> list[dict]:
    """The staves: {'lines': the heights of the five lines from the top, 'gap', 'x0', 'x1'}."""
    staves = []
    long = [line for line in _joined(level) if line['x1'] - line['x0'] >= LONG]
    # Join hairlines and small breaks. Keep separate columns apart even if some lines have the same height.
    rows: list[dict] = []
    for line in sorted(long, key=lambda line: line['y']):
        row = next((r for r in reversed(rows) if line['y'] - r['ys'][-1] <= 0.9
                    and max(line['x0'], r['x0']) - min(line['x1'], r['x1']) <= GAPS[1]), None)
        if row:
            row['ys'].append(line['y'])
            row['x0'], row['x1'] = min(row['x0'], line['x0']), max(row['x1'], line['x1'])
        else:
            rows.append({'ys': [line['y']], 'x0': line['x0'], 'x1': line['x1']})
    for row in rows:
        row['y'] = (row['ys'][0] + row['ys'][-1]) / 2
    # The five lines of a staff begin and end together: another long line between them (the line that holds a
    # syllable, a hairpin) does not.
    used: set[int] = set()
    for first in rows:
        if id(first) in used:
            continue
        span = first['x1'] - first['x0']
        edge_tol = max(1.5, min(12.0, 0.05 * span))
        like = [row for row in rows if id(row) not in used and abs(row['x0'] - first['x0']) <= edge_tol
                and abs(row['x1'] - first['x1']) <= edge_tol and 0 <= row['y'] - first['y'] <= 4.2 * GAPS[1]]
        five = None
        for fifth in like[4:]:
            gap = (fifth['y'] - first['y']) / 4
            if gap < GAPS[0]:
                continue
            if gap > GAPS[1]:
                break
            found = [first]
            for step in range(1, 4):
                near = [row for row in like if abs(row['y'] - (first['y'] + step * gap)) <= EVEN * gap]
                if not near:
                    break
                found.append(min(near, key=lambda row: abs(row['y'] - (first['y'] + step * gap))))
            if len(found) == 4:
                five = found + [fifth]
                break
        if five:
            used.update(id(row) for row in five)
            staves.append({'lines': [row['y'] for row in five], 'gap': (five[4]['y'] - five[0]['y']) / 4,
                           'x0': sorted(row['x0'] for row in five)[2], 'x1': sorted(row['x1'] for row in five)[2]})
    # Encore: the staff is a run of '=' signs. The baseline is the bottom line, and the sign is four gaps high.
    runs: dict[tuple, list[dict]] = {}
    for sign in signs:
        if sign['kind'] == 'staff':
            runs.setdefault((round(sign['y'], 1), round(sign['size'], 1)), []).append(sign)
    for (y, size), run in runs.items():
        if len(run) >= 3:
            gap = size / 4
            staves.append({'lines': [y - 4 * gap + step * gap for step in range(5)], 'gap': gap,
                           'x0': min(sign['x'] for sign in run), 'x1': max(sign['x'] + sign['wide'] for sign in run)})
    staves.sort(key=lambda staff: staff['lines'][0])
    if len(staves) > 1 and signs:
        def _staff_score(st: dict) -> tuple[int, int]:
            g = st['gap']
            top_l, bot_l, mid_l = st['lines'][0], st['lines'][-1], st['lines'][2]
            clefs_rests = 0
            on_grid_heads = 0
            for s in signs:
                if not (st['x0'] - 2 * g <= s['x'] <= st['x1'] + 2 * g):
                    continue
                k = s['kind'].replace('maybe ', '')
                if k in HEADS and top_l - 3.5 * g <= s['y'] <= bot_l + 3.5 * g:
                    place = (mid_l - s['y']) / (g / 2)
                    if abs(place - round(place)) <= ON_GRID:
                        on_grid_heads += 1
                elif (k.startswith('clef') or k.startswith('rest')) and top_l - 2.0 * g <= s['y'] <= bot_l + 2.0 * g:
                    # Bonus when a clef sits squarely on a staff line (distinguishes visible vs shifted clipped copy)
                    if k.startswith('clef') and any(abs(s['y'] - ly) <= 0.35 * g for ly in st['lines']):
                        clefs_rests += 4
                    else:
                        clefs_rests += 1
            return (clefs_rests * 2 + on_grid_heads, on_grid_heads + clefs_rests)

        scored = [(st, _staff_score(st)) for st in staves]
        # 1. Resolve vertically overlapping staves from clipped/pasted PDF graphic frames: keep the one matching glyphs.
        resolved: list[tuple[dict, tuple[int, int]]] = []
        for st, sc in scored:
            if resolved:
                prev_st, prev_sc = resolved[-1]
                x_ov = min(st['x1'], prev_st['x1']) - max(st['x0'], prev_st['x0'])
                y_ov = st['lines'][0] < prev_st['lines'][-1] + 0.5 * min(st['gap'], prev_st['gap'])
                if y_ov and x_ov > 0.5 * min(st['x1'] - st['x0'], prev_st['x1'] - prev_st['x0']):
                    if sc > prev_sc:
                        resolved[-1] = (st, sc)
                    continue
            resolved.append((st, sc))
        # 2. Drop clipped-out ghost staves (0 clefs, 0 rests, 0 heads) when real staves exist on the page.
        if any(sc[1] > 0 for _, sc in resolved):
            staves = [st for st, sc in resolved if sc[1] > 0]
        else:
            staves = [st for st, _ in resolved]
    return staves


def _uprights(upright: list[dict]) -> list[dict]:
    """Upright strokes on one line that meet end to end are one stroke."""
    out: list[dict] = []
    for stroke in sorted(upright, key=lambda stroke: (round(stroke['x'], 1), stroke['top'])):
        last = out[-1] if out else None
        if last and abs(last['x'] - stroke['x']) <= 0.25 and stroke['top'] - last['bottom'] <= 0.6 and last['top'] - stroke['bottom'] <= 0.6:
            last['top'], last['bottom'] = min(last['top'], stroke['top']), max(last['bottom'], stroke['bottom'])
            if stroke.get('bar'):
                last['bar'] = True
        else:
            out.append(dict(stroke))
    return out


def _at(points: list[tuple], x: float) -> tuple[float, float] | None:
    """The top and the bottom of a shape at a column, or None where the shape does not reach."""
    xs = [point[0] for point in points]
    if not min(xs) - 0.8 <= x <= max(xs) + 0.8:
        return None
    x = min(max(x, min(xs)), max(xs))
    rows = []
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        if x0 != x1 and min(x0, x1) <= x <= max(x0, x1):
            rows.append(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    return (min(rows), max(rows)) if rows else None


from contextlib import contextmanager


@contextmanager
def _whole_spacing():
    """Temporarily makes pdfminer include character spacing after the last character, restoring on exit."""
    import pdfplumber.page
    from pdfminer.pdfdevice import PDFTextDevice
    from pdfminer.utils import apply_matrix_pt

    plain = PDFTextDevice.render_string_horizontal
    interpreter = pdfplumber.page.PDFPageInterpreter

    class ScoreInterpreter(interpreter):
        # A pasted score can contain entire hidden systems. pdfminer ignores PDF clipping operators.
        clip = None

        def get_current_state(self):
            return super().get_current_state(), self.clip

        def set_current_state(self, state):
            saved, self.clip = state
            super().set_current_state(saved)

        def do_W(self):
            if [s[0] for s in self.curpath] != ['m', 'l', 'l', 'l', 'h']:
                return
            points = [apply_matrix_pt(self.ctm, s[1:]) for s in self.curpath[:4]]
            xs, ys = map(set, zip(*points))
            if len(xs) == len(ys) == 2 and len(set(points)) == 4:
                left, right = sorted(xs)
                bottom, top = sorted(ys)
                if self.clip:
                    x0, y0, x1, y1 = self.clip
                    left, bottom, right, top = max(x0, left), max(y0, bottom), min(x1, right), min(y1, top)
                self.clip = left, bottom, right, top

        do_W_a = do_W

        def do_TJ(self, seq):
            if self.clip is None:
                return super().do_TJ(seq)
            left, bottom, right, top = self.clip
            original = self.device.render_char

            def visible(matrix, font, fontsize, scaling, rise, cid, *args):
                x, y = apply_matrix_pt(matrix, (0, rise))
                # Keep partially visible glyphs. Advance past hidden glyphs without adding them to the layout.
                pad = abs(fontsize) * max(map(abs, matrix[:4]))
                if x < left - pad or x > right + pad or y < bottom - pad or y > top + pad:
                    return font.char_width(cid) * fontsize * scaling
                return original(matrix, font, fontsize, scaling, rise, cid, *args)

            self.device.render_char = visible
            try:
                return super().do_TJ(seq)
            finally:
                self.device.render_char = original

    def render(self, seq, matrix, pos, font, fontsize, scaling, charspace, wordspace, *more):
        x, y = plain(self, seq, matrix, pos, font, fontsize, scaling, charspace, wordspace, *more)
        if charspace and seq and isinstance(seq[-1], bytes) and seq[-1]:
            x += charspace
        return x, y

    PDFTextDevice.render_string_horizontal = render
    pdfplumber.page.PDFPageInterpreter = ScoreInterpreter
    try:
        yield
    finally:
        pdfplumber.page.PDFPageInterpreter = interpreter
        PDFTextDevice.render_string_horizontal = plain


def covered_score(page, *, min_area: float = 0.0) -> bool:
    """Use the visible scan if a large opaque image covers earlier PDF text or music."""
    if not getattr(page, 'images', None):
        return False
    from pdfminer.layout import LTChar, LTContainer, LTImage

    def objects(container):
        for item in container:
            if isinstance(item, LTContainer):
                yield from objects(item)
            else:
                yield item

    # PDF drawing order distinguishes a scan over old notation from a background under the score.
    centers = []
    for item in objects(page.layout):
        if isinstance(item, LTChar):
            centers.append(((item.x0 + item.x1) / 2, (item.y0 + item.y1) / 2))
        elif (isinstance(item, LTImage) and not item.imagemask
              and item.width >= page.width * 0.5 and item.height >= page.height * 0.08
              and item.width * item.height > min_area * page.width * page.height
              and not item.stream.get_any(('SMask', 'Mask'))):
            if sum(item.x0 <= x <= item.x1 and item.y0 <= y <= item.y1 for x, y in centers) >= 8:
                return True
    return False


def read_pdf_page(path, number: int, title: str = '') -> dict | None:
    """Reads page `number` (from 1) of a PDF that notation software wrote. None when the page is not such a page:
    it has no signs of a music font, or no staff. The result is as reader.read_page() gives it; each note has its
    'lyric' where a syllable stands under it."""
    import logging
    import pdfplumber

    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    with _whole_spacing(), pdfplumber.open(str(path)) as pdf:
        if not 1 <= number <= len(pdf.pages):
            return None
        page = pdf.pages[number - 1]
        signs, plain, music_fonts = _signs(page)
        has_heads = any(sign['kind'] in HEADS for sign in signs)
        has_tacet = (sum(1 for sign in signs if sign['kind'].startswith('rest ')) >= 2
                     and any(sign['kind'].startswith('clef ') for sign in signs))
        if not (has_heads or has_tacet):
            return None
        inserts = []
        if getattr(page, 'images', None):
            from . import mixed_staves
            visible, inserts = mixed_staves.read(path, number, page)
            if covered_score(visible):
                return None
            if visible is not page:
                page = visible
                signs, plain, music_fonts = _signs(page)
        other_marks = vector_marks.detect(page, music_fonts, signs)
        instructions = expression.printed_instructions(page)
        signs = [s for s in signs if not s['kind'].startswith('symbol ')]
        level, upright, shapes = _strokes(page)
        n_curves = len(getattr(page, 'curves', ()) or ())
        words, unmapped_chars = extract_decoded_pdf_words(page, music_fonts)
        wedges = vector_dynamics.hairpins(page)
        endings = vector_endings.brackets(page)
        chars = page.chars
        opening_layout = None
        optional_sharp = None
        if number > 1:
            # Read the opening instruction only if a reduced sharp can belong to this page.
            head_size = max((s['size'] for s in signs if s['kind'] in HEADS), default=0)
            if any(s['kind'] == 'editorial sharp' or s['kind'] == 'sharp' and s['size'] < .92 * head_size
                   for s in signs):
                optional_sharp = _opening_sharp(pdf.pages[0])
            # A choir score can print the part names only on its first system.
            clefs = [s for s in signs if s['kind'].startswith('clef ')]
            order = ''.join(s['kind'][-1] for s in sorted(clefs, key=lambda s: s['y']))
            if 'GGF' in order:
                first = pdf.pages[0]
                opening_layout = _treble_layout(_staves(_strokes(first)[0], [])[:3], first.extract_words())
        pw = float(getattr(page, 'width', 0) or 0)
        ph = float(getattr(page, 'height', 0) or 0)
        page_size = (pw, ph) if (pw > 0 and ph > 0) else None
    staves = _staves(level, signs)
    if not staves:
        return None
    if not has_tacet and n_curves >= 50:
        n_heads = sum(1 for sign in signs if sign['kind'] in HEADS)
        has_clef = any(sign['kind'].replace('maybe ', '').startswith('clef') for sign in signs)
        if not has_clef and n_curves >= 8 * max(1, n_heads):
            return None
        raw_staves = _staves(level, [])
        if len(raw_staves) >= 4 and len(staves) * 2 <= len(raw_staves) \
                and n_curves >= 15 * len(raw_staves) and n_heads < 2 * len(raw_staves):
            return None
    if inserts:
        staves.extend(inserts)
        staves.sort(key=lambda staff: staff['lines'][0])
    tempos = metronome.vector(chars, music_fonts, staves)
    other_marks.extend(tempos)
    other_marks.extend(vector_marks.pointers(chars, staves, signs))
    other_marks.extend(expression.vector(instructions, staves))
    words = expression.without_markings(words, tempos)
    return _read(staves, signs, level, _uprights(upright), shapes, words, title,
                 unmapped_chars=unmapped_chars, page_size=page_size, wedges=wedges, other_marks=other_marks,
                 opening_layout=opening_layout, endings=endings, optional_sharp=optional_sharp)


def _align_system_staves(sys_clefs: list[str], width: int, ref_clefs: list[str | None]) -> dict[int, int]:
    """Maps a shorter system's staves (0..count-1) to strictly increasing full-page part slots (0..width-1) by clef."""
    count = len(sys_clefs)
    if count == width:
        return {i: i for i in range(width)}
    if count == 0:
        return {}
    neg_inf = -1e18
    dp = [[neg_inf] * (width + 1) for _ in range(count + 1)]
    take = [[False] * (width + 1) for _ in range(count + 1)]
    for j in range(width + 1):
        dp[0][j] = 0.0
    for i in range(1, count + 1):
        sc = sys_clefs[i - 1]
        for j in range(i, width + 1):
            dc = ref_clefs[j - 1]
            score = 0.01 * (j - 1) if (i - 1 == count - 1 and count >= 2) else -0.01 * (j - 1)
            if sc and dc:
                if sc == dc:
                    score += 20.0
                elif sc[0] == dc[0]:
                    score += 10.0
            skip_val = dp[i][j - 1]
            use_val = dp[i - 1][j - 1] + score
            if use_val > skip_val:
                dp[i][j] = use_val
                take[i][j] = True
            else:
                dp[i][j] = skip_val
    mapping: dict[int, int] = {}
    i, j = count, width
    while i > 0 and j > 0:
        if take[i][j]:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        else:
            j -= 1
    return mapping


def _reconcile_part_ties(part_bars: list[dict]) -> None:
    """Ensures every intra-page tie_start pairs 1-to-1 with a matching tie_stop in the same (voice, midi) timeline."""
    voices = sorted({
        int(n.get('voice', 1))
        for bar in part_bars
        for n in bar.get('notes', ())
        if not n.get('rest')
    })
    for voice in voices:
        per_bar = [
            sorted(
                (n for n in bar.get('notes', ()) if not n.get('rest') and int(n.get('voice', 1)) == voice),
                key=lambda n: (Fraction(n['onset']), Fraction(n['length']), int(n['midi'])),
            )
            for bar in part_bars
        ]
        per_bar_rest_onsets = [
            [
                Fraction(r['onset'])
                for r in bar.get('rests', ())
                if int(r.get('voice', 1)) == voice and Fraction(r.get('length', 0)) > 0
            ]
            for bar in part_bars
        ]
        matched_starts: set[int] = set()
        matched_stops: set[int] = set()
        for b_idx, v_notes in enumerate(per_bar):
            if not v_notes:
                continue
            bar_end = max(Fraction(n['onset']) + Fraction(n['length']) for n in v_notes)
            rest_ons = per_bar_rest_onsets[b_idx]
            for n1 in v_notes:
                if not n1.get('tie_start'):
                    continue
                on1 = Fraction(n1['onset'])
                end1 = on1 + Fraction(n1['length'])
                cands = []
                if not any(on1 < Fraction(nm['onset']) < end1 for nm in v_notes) \
                        and not any(on1 < ron < end1 for ron in rest_ons):
                    cands = [
                        n2 for n2 in v_notes
                        if n2 is not n1 and id(n2) not in matched_stops and n2.get('tie_stop')
                        and n2['midi'] == n1['midi'] and Fraction(n2['onset']) == end1
                    ]
                if not cands and end1 == bar_end and b_idx + 1 < len(per_bar) \
                        and not any(Fraction(nm['onset']) > on1 for nm in v_notes) \
                        and not any(ron > on1 for ron in rest_ons):
                    cands = [
                        n2 for n2 in per_bar[b_idx + 1]
                        if id(n2) not in matched_stops and n2.get('tie_stop')
                        and n2['midi'] == n1['midi'] and Fraction(n2['onset']) == 0
                    ]
                if cands:
                    matched_starts.add(id(n1))
                    matched_stops.add(id(cands[0]))
        for v_notes in per_bar:
            for n in v_notes:
                if n.get('tie_start') and id(n) not in matched_starts:
                    n['tie_start'] = False
                if n.get('tie_stop') and id(n) not in matched_stops:
                    n['tie_stop'] = False


def _detect_unmapped_lyric_rows(
    staves: list[dict],
    heads: list[dict],
    unmapped_chars: list[dict],
) -> dict[int, list[tuple[float, float]]]:
    """Identifies below-staff lyric rows consisting of undecodable Type3 (`unknown`) or stripped-`ToUnicode` `(cid:...)`
    glyphs, returning `{staff_index: [(top_pt, bottom_pt), ...]}` for automatic 300-DPI lyric-band OCR fallback."""
    if not unmapped_chars or not staves or not heads:
        return {}
    active_staves = {h['staff'] for h in heads}
    by_staff: dict[int, list[dict]] = {}
    for ch in unmapped_chars:
        if _is_symbolic_ornament_font(ch.get('fontname', '')):
            continue
        c_top = float(ch.get('top', 0.0))
        c_bot = float(ch.get('bottom', 0.0))
        c_x0 = float(ch.get('x0', 0.0))
        c_x1 = float(ch.get('x1', c_x0))
        if ch.get('fontname') != 'unknown' and (c_bot - c_top) < 1.5 and float(ch.get('size') or 0.0) < 4.0:
            continue
        over = [
            st for st in staves
            if st['index'] in active_staves
            and st['bottom'] < c_bot <= st['bottom'] + WORDS_UNDER * st['gap']
            and st['x0'] - 2.0 * st['gap'] <= c_x0 <= st['x1']
        ]
        if not over:
            continue
        staff = max(over, key=lambda st: st['bottom'])
        under = [
            other for other in staves
            if other['top'] > staff['bottom'] and other['x0'] <= c_x1 and other['x1'] >= c_x0
        ]
        if under and c_bot > min(other['top'] for other in under) + 0.5 * staff['gap']:
            continue
        by_staff.setdefault(staff['index'], []).append(ch)

    out: dict[int, list[tuple[float, float]]] = {}
    for s_idx, chars_s in by_staff.items():
        gap = float(staves[s_idx]['gap'])
        chars_s.sort(key=lambda c: (float(c['bottom']), float(c['x0'])))
        clusters: list[list[dict]] = []
        bots: list[float] = []
        for c in chars_s:
            cb = float(c['bottom'])
            if clusters and abs(cb - bots[-1]) <= 0.65 * gap:
                clusters[-1].append(c)
                bots[-1] = sorted(float(it['bottom']) for it in clusters[-1])[len(clusters[-1]) // 2]
            else:
                clusters.append([c])
                bots.append(cb)
        spans: list[tuple[float, float]] = []
        for cl in clusters:
            span_w = max(float(it['x1']) for it in cl) - min(float(it['x0']) for it in cl)
            if len(cl) >= 3 and span_w >= 2.0 * gap:
                spans.append((min(float(it['top']) for it in cl), max(float(it['bottom']) for it in cl)))
        if spans:
            out[s_idx] = spans
    return out


def _pitch_options(words: list[dict], signs: list[dict], staff: dict) -> dict | None:
    """A performance instruction can offer two pitches without changing any printed note."""
    glyphs = {'natural': '♮', 'flat': '♭', 'sharp': '♯'}
    for word in words:
        if word['text'].lower() != 'either' or word['bottom'] >= staff['lines'][0]:
            continue
        height = word['bottom'] - word['top']
        row = sorted((w for w in words if abs(w['bottom'] - word['bottom']) < 0.2 * height),
                     key=lambda w: w['x0'])
        tokens = []
        for w in row:
            token = w['text']
            if len(token) == 1 and token in 'ABCDEFG':
                # The PDF can use a music font for the sign and a text font for the pitch letter.
                token += next((glyphs[s['kind']] for s in signs if s['kind'] in glyphs
                               and abs(s['x'] - w['x1']) < 0.15 * height and w['top'] <= s['y'] <= w['bottom']), '')
            tokens.append(token)
        phrase = ' '.join(tokens)
        if expression.normalize(phrase) == 'pitch-options':
            left, right = row[0]['x0'], row[-1]['x1']
            top, bottom = min(w['top'] for w in row), max(w['bottom'] for w in row)
            return dict(mark='pitch-options', text=phrase, x=(left + right) / 2, y=(top + bottom) / 2,
                        box=[left, top, right, bottom], target_x=staff['x0'], opening=True, staff=0)
    return None


def _pitch_footnote(words: list[dict], signs: list[dict], staves: list[dict]) -> dict | None:
    """Read a pitch option below the last system. The sharp uses a different font from the words."""
    staff = staves[-1]
    edge = staff['lines'][4]
    symbols = [s for s in signs if s['kind'] == 'editorial sharp' and s['y'] > edge]
    if not symbols:
        return None
    lines = []
    for sign in sorted(symbols, key=lambda s: s['y']):
        if not lines or sign['y'] - lines[-1][0]['y'] > .3 * sign['size']:
            lines.append([])
        lines[-1].append(sign)
    for first, second in zip(lines, lines[1:]):
        if second[0]['y'] - first[0]['y'] > 1.6 * first[0]['size']:
            continue
        block, tokens = [], []
        for row in (first, second):
            y = row[0]['y']
            nearby = [w for w in words if edge < w['top'] <= y < w['bottom']]
            block.extend(nearby)
            pieces = [(w['x0'], w['text']) for w in nearby] + [(s['x'], '♯') for s in row]
            tokens.extend(t for _, t in sorted(pieces))
        text = re.sub(r'([A-G]) ♯', r'\1♯', ' '.join(tokens)).replace('♯ ,', '♯,')
        if not (step := expression.optional_sharp(text)):
            continue
        left, right = min(w['x0'] for w in block), max(w['x1'] for w in block)
        top, bottom = min(w['top'] for w in block), max(w['bottom'] for w in block)
        return dict(mark='performance-note', text=text, x=(left + right) / 2, y=(top + bottom) / 2,
                    box=[left, top, right, bottom], staff=len(staves) - 1, target_x=staff['x1'], after_note=True,
                    optional_sharp=step)
    return None


def _opening_sharp(page) -> str | None:
    """Carry an explicit pitch instruction across pages without copying its text to later systems."""
    if not any(c['fontname'].split('+')[-1] == 'Bach' for c in page.chars) or covered_score(page):
        return None
    signs, _, fonts = _signs(page)
    staves = _staves(_strokes(page)[0], signs)
    if staves:
        words, _ = extract_decoded_pdf_words(page, fonts)
        if cue := _pitch_footnote(words, signs, staves):
            return cue['optional_sharp']
    return None


def _join_ison_signs(words: list[dict]) -> list[dict]:
    """Join a smaller accidental to a bold pitch letter when the PDF separates the two font sizes."""
    signs = [w for w in words if w['text'] in ('b', '♭', '#', '♯') and 'bold' in (w.get('fontname') or '').lower()]
    if not signs:
        return words
    merged = {}
    for letter in words:
        if len(letter['text']) != 1 or letter['text'] not in 'ABCDEFG':
            continue
        height = letter['bottom'] - letter['top']
        for sign in signs:
            if (id(sign) not in merged and letter.get('fontname') == sign['fontname']
                    and 0.55 * height <= sign['bottom'] - sign['top'] < 0.95 * height
                    and abs(letter['bottom'] - sign['bottom']) < 0.15 * height
                    and abs(letter['x1'] - sign['x0']) < 0.08 * height):
                merged[id(letter)] = dict(letter, text=letter['text'] + sign['text'], x1=sign['x1'])
                merged[id(sign)] = None
                break
    return [word for w in words if (word := merged.get(id(w), w)) is not None]


def _accidental_position(head: dict, voice: int) -> dict:
    """Two voices can share one head and one sign, or each voice can have a separate sign."""
    signs = head.get('local_signs', ())
    if not signs:
        return {}
    sign = signs[min(voice, len(signs)) - 1]
    return dict(accidental_x=float(sign['x'] + sign['wide'] / 2), accidental_y=float(sign['y']))


def _ison_bar(cue, plan, edges, gap):
    """Keep an ison letter above a pickup in the same measure as its note."""
    x = cue['x']
    target = next((i for i, bar in enumerate(plan)
                   if any(col[0]['x'] >= x - 0.6 * gap for col in bar)), len(plan) - 1)
    if (target == 1 and 'ison_y' in cue['head'] and len(plan[0]) == 1 and plan[1]
            and edges and x < edges[0]):
        # Use the same distance limits as held() before the barline separates the two candidates.
        offset = x - plan[0][0][0]['x']
        if offset <= 1.35 * gap and plan[1][0][0]['x'] - x >= 2.2 * offset:
            return 0
    return target


def _ison_pitch(word, clef, signs, opening=()) -> dict | None:
    """The letter of a pitch can use a text font and its sign can use a music font."""
    x = (word['x0'] + word['x1']) / 2
    cue = letter_mark(word['text'], x, clef)
    if cue and cue.get('unison') and opening:
        # A wide unison label can start over the first note and end far to its right.
        first = opening[0][0]['x']
        if word['x0'] <= first < x and (len(opening) == 1 or word['x1'] < opening[1][0]['x']):
            cue['x'] = first
    if not cue or len(word['text']) != 1:
        return cue
    for sign in signs:
        size = sign['size']
        if (abs(word['x1'] - sign['x']) <= 0.1 * size
                and 0 <= word['bottom'] - sign['y'] <= 0.5 * size
                and 0.5 * size <= word['bottom'] - word['top'] <= 1.3 * size):
            cue['x'] = cue['head']['cx'] = (word['x0'] + sign['x'] + sign['wide']) / 2
            cue['head']['sign'] = {'flat': -1, 'natural': 0, 'sharp': 1}[sign['kind']]
            sign['ison'] = True
            break
    return cue


def _editorial_signs(signs, heads, staves, note_pairs, optional_sharp=None) -> None:
    """Keep an accidental above or below a note separate from the prefix that sets its pitch."""
    used = {id(s) for h in heads for s in h.get('local_signs', ())}
    for sign in signs:
        small_flat = sign['kind'] == 'editorial flat'
        if (not small_flat and sign['kind'] not in ('sharp', 'flat', 'natural', 'editorial sharp')
                or sign.get('in_key') or sign.get('ison') or id(sign) in used):
            continue
        x, y = sign['x'] + sign['wide'] / 2, sign['y']
        candidates = []
        for event, note in note_pairs:
            if note.get('ison'):
                continue
            staff = staves[note['staff']]
            gap = staff['gap']
            dx = abs(note['x'] - x) / gap
            if dx > (1.2 if small_flat else 1.1):
                continue
            # A font can supply a small glyph or scale down a standard sign.
            size = sign['size'] / gap
            if not 2.8 <= size <= (4.3 if small_flat or sign.get('parentheses') else 3.65):
                continue
            offset = (staff['middle'] - y) / gap
            distance = abs(offset - note['place'] / 2)
            if not (2.3 <= abs(offset) <= 6 and 1.5 <= distance <= 7.5):
                continue
            side = 'above' if offset > 0 else 'below'
            # Between two systems, choose the closer staff before comparing horizontal alignment.
            rank = (abs(offset), round(dx, 2), distance, note['voice'] != (1 if side == 'above' else 2))
            candidates.append((rank, event, note, side))
        if candidates:
            _, event, note, side = min(candidates, key=lambda c: c[0])
            mark = sign['kind'].removeprefix('editorial ')
            if optional_sharp and mark == 'sharp' and side == 'above':
                # The sign sits above the chord even when the instruction names the lower note.
                chord = [c for c in candidates
                         if c[2]['staff'] == note['staff'] and c[2]['step'] == optional_sharp
                         and c[1].get('onset') == event.get('onset')
                         and abs(c[2]['x'] - note['x']) < .25 * staves[note['staff']]['gap']]
                if len(chord) == 1:
                    _, event, note, side = chord[0]
            item = dict(mark=mark, placement=side,
                        parentheses=bool(sign.get('parentheses')), x=x, y=y)
            event.setdefault('accidental_marks', []).append(item)
            note['accidental_marks'] = event['accidental_marks']


def _arrow_keys(staves, heads, signs, clefs, keys) -> None:
    """Keep the pitch of an arrow sign even when the signature does not follow the circle of fifths."""
    arrows = [s for s in signs if s.get('accidental')]
    if not arrows:
        return
    candidates = []
    votes = Counter()
    for i, staff in enumerate(staves):
        if clefs[i] is None:
            continue
        gap = staff['gap']
        first = min((h['x0'] for h in heads if h['staff'] == i), default=staff['x1'])
        for sign in arrows:
            if not (staff['x0'] < sign['x'] < min(first, staff['x0'] + 6 * gap)
                    and abs(staff['middle'] - sign['y']) <= 2.5 * gap):
                continue
            place = round(2 * (staff['middle'] - sign['y']) / gap)
            step = STEPS[(MIDDLE[clefs[i]] + place) % 7]
            candidates.append((i, sign, step))
            if sign.get('in_key'):
                votes[sign['accidental'], step] += 1
    for i, sign, step in candidates:
        # A repeated signature can sit close to the first note in one system.
        if not sign.get('in_key') and (keys[i] or votes[sign['accidental'], step] < 2):
            continue
        sign['in_key'] = True
        staves[i].setdefault('key_accidentals', {})[step] = sign['accidental']
        order = SHARPS if sign['kind'] == 'sharp' else FLATS
        if STEPS.index(step) not in order[:abs(keys[i])]:
            keys[i] = 0


def _printed_naturals(staff, clef, signs):
    """Keep the pitch and octave of each natural in a key signature."""
    pitches = []
    for sign in signs:
        if sign['kind'] != 'natural':
            continue
        place = round(2 * (staff['middle'] - sign['y']) / staff['gap'])
        octave, step = divmod(MIDDLE[clef] + place, 7)
        pitches.append((STEPS[step], octave))
    return pitches


def _key_changes(staff, bars, heads, signs, clef, key, *, opening=None, following=None) -> list[tuple[float, int]]:
    """Check a new signature after a bar. Keep signs in the next chord separate."""
    gap = staff['gap']
    changes = []
    for i, right in enumerate(bars):
        left = bars[i - 1] if i else right
        double = 0.2 * gap <= right - left <= gap
        if not double:
            # A single bar can consist of many thin strokes. Use the last stroke.
            if opening is not None or (i + 1 < len(bars) and (
                    following is None or (following == key == 0) or bars[i + 1] - right <= gap)):
                continue
            left = right
        before = any(h['x0'] < left for h in heads)
        if opening is not None:
            if before or right > staff['x0'] + 4 * gap:
                continue
        elif not before:
            continue
        first = min((h['x0'] for h in heads if h['x0'] > right), default=staff['x1'])
        if first == staff['x1'] and i + 1 < len(bars) and bars[i + 1] - right < 0.2 * gap:
            continue
        last_bar = opening is None and i + 1 == len(bars) and first == staff['x1']
        candidates = sorted((s for s in signs if s['kind'] in ('natural', 'sharp', 'flat')
                             and not s.get('parentheses') and right < s['x']
                             and ((last_bar and s['x'] + s['wide'] <= first) or s['x'] <= first - 2 * gap or
                                  (double and abs(key) == 1 and s['kind'] == 'natural'
                                   and s['x'] + s['wide'] <= first - 0.5 * gap))
                             and abs(s['y'] - staff['middle']) <= 2.6 * gap), key=lambda s: s['x'])
        sequence = []
        old = (SHARPS if key > 0 else FLATS)[:abs(key)]
        new_key = 0
        cancelled = []
        edge = right
        for s in candidates:
            if s['x'] - edge > 1.8 * gap:
                break
            place = round((staff['middle'] - s['y']) * 2 / gap)
            name = (MIDDLE[clef] + place) % 7
            if s['kind'] == 'natural':
                if new_key or name not in old or name in cancelled:
                    break
                cancelled.append(name)
            else:
                step = 1 if s['kind'] == 'sharp' else -1
                order = SHARPS if step == 1 else FLATS
                if step * new_key < 0 or abs(new_key) >= len(order) or name != order[abs(new_key)]:
                    break
                new_key += step
            edge = s['x']
            sequence.append(s)
        if not sequence:
            continue
        if key == new_key:
            # A new section can print the same key. Exclude signs for the next chord.
            if (key and following == key and not cancelled and first < staff['x1']
                    and not any(right < h['x0'] <= first + gap and abs(h['cy'] - s['y']) < 0.4 * gap
                                for h in heads for s in sequence)):
                staff.setdefault('key_repeats', []).append(right)
                for s in sequence:
                    s['in_key'] = True
            continue
        if cancelled and cancelled != list(old):
            # A move from two flats to one can cancel E alone.
            if key * new_key <= 0 or cancelled != list(old[abs(new_key):]):
                continue
        if last_bar and first - (sequence[-1]['x'] + sequence[-1]['wide']) <= 4 * gap:
            # A time signature can follow the preview. The current measure keeps its key.
            if len(sequence) != len(candidates) or following not in (None, new_key):
                continue
            preview = dict(key=new_key)
            if cancelled:
                preview['key_cancel'] = _printed_naturals(staff, clef, sequence)
            staff['courtesy_key'] = preview
            for s in sequence:
                s['in_key'] = True
            continue
        if not double and (not cancelled or new_key != following or len(sequence) < 2):
            continue
        if len(sequence) == 1:
            # One natural can cancel the entire key. A new flat or sharp needs a second signature.
            if first == staff['x1'] or (not cancelled and new_key != following):
                continue
            if any(right < h['x0'] <= first + gap and abs(h['cy'] - sequence[0]['y']) < 0.4 * gap for h in heads):
                continue
        if opening is not None and new_key != opening:
            continue
        for s in sequence:
            s['in_key'] = True
        if cancelled:
            staff.setdefault('key_cancellations', {})[right] = _printed_naturals(staff, clef, sequence)
        key = new_key
        changes.append((right, key))
    return changes


def _shared_rests(staves: list[dict], centered: dict[int, dict]) -> dict[int, dict]:
    """A central rest on matching staves of one system stops all voices in that column."""
    shared = {}
    for staff in staves:
        i, gap = staff['index'], staff['gap']
        others = [s['index'] for s in staves if s['system'] == staff['system'] and s['index'] != i]
        for x, length in centered.get(i, {}).items():
            if any(abs(x - other_x) < 0.75 * gap and length == other_length
                   for j in others for other_x, other_length in centered.get(j, {}).items()):
                shared.setdefault(i, {})[x] = length
    return shared


def _silent_opening(staff: dict, system: list[dict], bars: dict, heads: list[dict], first: float) -> list[float]:
    """A chanter can sing alone before the other staves enter after a shared barline."""
    index, gap = staff['index'], staff['gap']
    edges = sorted(x for x in bars[index] if staff['x0'] + 2 * gap < x < first)
    if not edges:
        return []
    peers = {s['index'] for s in system if s['index'] != index and bars[s['index']] == bars[index]}
    columns = [h['cx'] for h in heads if h['staff'] in peers]
    if not any(abs(x - first) < 0.75 * gap for x in columns):
        return []
    # Use one position per occupied measure. A double barline has no notes between its strokes.
    return sorted({next(edge for edge in edges if x < edge) for x in columns if x < edges[-1]})


def _whole_entry(x: float, heads: list[float], rests: list[float], edges: list[float], gap: float) -> bool:
    """Check for a whole rest before the first note in the same bar."""
    left = max((edge for edge in edges if edge < x), default=float('-inf'))
    right = min((edge for edge in edges if edge > x), default=float('inf'))
    # A whole rest over earlier notes or shorter rests can silence only one voice.
    if any(left < rest < x for rest in rests):
        return False
    first = min((head for head in heads if left < head < right), default=None)
    return first is not None and x + 0.75 * gap < first


def _measure_rests(positions: list[float], heads: list[dict], edges: list[float], halves=()) -> list[dict]:
    """Keep whole and half rests in silent measures."""
    if not positions and not halves:
        return []

    def measure(x):
        return sum(edge < x for edge in edges)

    occupied = {measure(head['cx']) for head in heads}
    rests = []
    for x in sorted([*positions, *halves]):
        bar = measure(x)
        if bar not in occupied:
            # Count the dot only after another part confirms a three-beat measure.
            rests.append(dict(x=x, voice=1, length=Fraction(2 if x in halves else 4)))
            occupied.add(bar)
    return rests


def _delayed_entry(bar, x, length, voice, space, peer_rests):
    """Check a rest that the engraver moved to clear a sustained note in the other voice."""
    if len(bar) < 3 or len(bar[0]) != 1 or len(bar[1]) != 1:
        return False
    held, entry = bar[0][0], bar[1][0]
    if (held.get('rest') or entry.get('rest') or held['voice'] == voice or entry['voice'] != voice
            or abs(held['x'] - x) > 1.5 * space or x >= entry['x'] - 0.75 * space):
        return False
    # The rest and entry must fill the sustained note up to the next shared attack.
    if (held['length'] != length + entry['length']
            or {e['voice'] for e in bar[2] if not e.get('rest')} != {1, 2}):
        return False
    return any(size == length and abs(held['x'] - rx) < 0.75 * space
               for rests in peer_rests for rx, size in rests.items())


def _entry_under_chord(bar: list, length: Fraction, voice: int) -> bool:
    """Check whether a rest delays one voice during a sustained opening chord."""
    held = bar[0]
    if len(bar) < 2 or any(e.get('rest') or e['length'] != held[0]['length'] for e in held):
        return False
    # A stemless note has no voice until the rest identifies the silent part.
    direction = 'down' if voice == 1 else 'up'
    for event in held:
        head = event['head']
        if not head.get('whole') and [s['direction'] for s in head.get('stems', ())] != [direction]:
            return False
    remaining = held[0]['length'] - length
    for i, column in enumerate(bar[1:], 1):
        if len(column) != 1 or column[0].get('rest') or column[0]['voice'] != voice or remaining <= 0:
            return False
        remaining -= column[0]['length']
        if remaining == 0:
            return True
        if remaining < 0:
            # The last note in each voice can end together after the sustained note.
            return (i == len(bar) - 2 and len(bar[-1]) == 1 and not bar[-1][0].get('rest')
                    and bar[-1][0]['voice'] != voice and bar[-1][0]['length'] == -remaining)
    return False


def _recited_halves(bar, space):
    """Keep the printed half-note value in an unstemmed chant passage."""
    if len(bar) < 3 or any(len(column) != 1 for column in bar):
        return
    notes = [column[0] for column in bar]
    if (any(n.get('rest') or n.get('stem_x') is not None or n['head'].get('dot') for n in notes)
            or any(b['x'] - a['x'] < 2.5 * space for a, b in zip(notes, notes[1:]))
            or not any(n['length'] == 1 for n in notes)):
        return
    # The open sloped head and the wide whole note have different font codes.
    for n in notes:
        head = n['head']
        if n['length'] == 4 and head.get('hollow') and not head.get('whole'):
            head['half_stemless'] = True
            n['length'] = Fraction(2)


def _rest_during_hold(bar, printed, space):
    """Restore one rest when the shorter part fills the other part's sustained note."""
    if (len(bar) < 3 or len(bar[0]) != 2 or any(len(col) != 1 for col in bar[1:])
            or any(note.get('rest') for col in bar for note in col)):
        return
    moving, held = sorted(bar[0], key=lambda n: n['length'])
    if (moving['voice'] == held['voice'] or held['length'] not in (2, 4)
            or moving['length'] >= held['length']
            or any(col[0]['voice'] != moving['voice'] for col in bar[1:])):
        return
    start, second = moving['x'], bar[1][0]['x']
    pauses = [(x, length) for x, length in printed.items() if start + 2 * space < x < second - 2 * space]
    if len(pauses) != 1:
        return
    x, length = pauses[0]
    if length not in (Fraction(1, 2), 1):
        return
    total = moving['length'] + length
    for i, (note,) in enumerate(bar[1:], 1):
        total += note['length']
        if total >= held['length']:
            if total != held['length']:
                return
            if i + 1 < len(bar):
                # A second rest in the held part must cover the remaining notes.
                tail = bar[i + 1:]
                duration = sum(col[0]['length'] for col in tail)
                endings = [a for a, size in printed.items() if size == duration and abs(a - tail[0][0]['x']) < .4 * space]
                if len(endings) != 1:
                    return
                tail[0].append(_voice_rest(endings[0], duration, held['voice']))
            bar.insert(1, [_voice_rest(x, length, moving['voice'])])
            return


def _centered_entry(plan, centered, space):
    """Use a central rest when the opposite stem and the following notes confirm its voice."""
    for bar in plan:
        if len(bar) < 2 or len(bar[0]) != 1 or len(bar[1]) != 1:
            continue
        held, entry = bar[0][0], bar[1][0]
        if held.get('rest') or entry.get('rest') or not held['head'].get('hollow'):
            continue
        voice = entry['voice']
        if held['voice'] == voice or held['head'].get('whole'):
            continue
        for x, length in centered.items():
            if abs(held['x'] - x) < 0.5 * space and _entry_under_chord(bar, length, voice):
                bar[0].append(_voice_rest(x, length, voice))
                break


def _voice_rest(x, length, voice):
    return dict(x=x, length=length, voice=voice, rest=True, head={}, stem_x=None, place=0)


def _closing_rests(bar: list, offsets: dict, edges: list[float], space: float) -> None:
    """Keep separate rest sequences when both voices stop and finish together."""
    chord = bar[-1]
    if ({e['voice'] for e in chord} != {1, 2} or any(e.get('rest') for e in chord)
            or len({e['length'] for e in chord}) != 1):
        return
    last = max(e['x'] for e in chord)
    ends = {1: Fraction(0), 2: Fraction(0)}
    columns = {}
    for (x, length), voices in sorted(offsets.items()):
        if x <= last + space or any(last < edge < x for edge in edges):
            continue
        if len(voices) != 1:
            return
        voice = next(iter(voices))
        columns.setdefault(ends[voice], []).append(_voice_rest(x, length, voice))
        ends[voice] += length
    if len(columns) < 2 or ends[1] != ends[2]:
        return
    previous = last
    for _, column in sorted(columns.items()):
        left, right = min(e['x'] for e in column), max(e['x'] for e in column)
        if left <= previous + space or right - left >= space:
            return
        previous = right
    bar.extend(column for _, column in sorted(columns.items()))


def _offset_entry(bar: list, x: float, length: Fraction, voice: int, space: float) -> bool:
    """Check a displaced entry against the full duration of a half note or breve."""
    opening = bar[0]
    if len(opening) > 2 or any(e.get('rest') for e in opening):
        return False
    held = opening[0]
    if not held['head'].get('hollow') or abs(held['x'] - x) > 1.5 * space:
        return False
    # A second can put the first two heads in one column even when the rest separates their attacks.
    split = len(opening) == 2
    if split and (opening[1]['voice'] != voice or opening[1]['x'] < x + space):
        return False
    trial = [[held], *([[opening[1]]] if split else []), *bar[1:]]
    if held['head'].get('breve'):
        trial[0] = [dict(held, length=Fraction(8))]
    if not _entry_under_chord(trial, length, voice):
        return False
    if split:
        bar.insert(1, [opening.pop()])
    held['length'] = trial[0][0]['length']
    held['voice'] = 3 - voice
    return True


def _alternating_rests(bar: list, offsets: dict, centered: dict, space: float) -> bool:
    """Check a rest after the shorter note of a chord against rests in the other voice."""
    if len(bar[0]) != 2 or {n['voice'] for n in bar[0]} != {1, 2}:
        return False
    short, long = sorted(bar[0], key=lambda note: note['length'])
    if short['length'] == long['length'] or not all(
            len(col) == 1 and col[0]['voice'] == short['voice'] for col in bar[1:]):
        return False
    # The first rest fills the interval before the next attack in both voices.
    pauses = [(x, length) for x, length in centered.items()
              if max(short['x'], long['x']) + space < x < bar[1][0]['x'] - space]
    if len(pauses) != 1 or short['length'] + pauses[0][1] != long['length']:
        return False
    # Each later rest must align with a note. Both voices must end together.
    pending = []
    remaining = 0
    for column in bar[1:]:
        note = column[0]
        rests = [(x, length) for (x, length), voices in offsets.items()
                 if voices == {long['voice']} and abs(x - note['x']) < 0.75 * space]
        if remaining == 0:
            if len(rests) != 1:
                return False
            x, remaining = rests[0]
            pending.append((column, _voice_rest(x, remaining, long['voice'])))
        elif rests:
            return False
        remaining -= note['length']
        if remaining < 0:
            return False
    if remaining:
        return False
    for column, rest in pending:
        column.append(rest)
    bar.insert(1, [_voice_rest(*pauses[0], short['voice'])])
    return True


def _split_pauses(bar: list, offsets: dict, centered: dict, space: float) -> None:
    """Check two rests of different lengths against the notes in each voice."""
    if len(bar) < 2 or any(e.get('rest') for col in bar for e in col):
        return
    if _alternating_rests(bar, offsets, centered, space):
        return
    first, second = bar[:2]
    start, end = first[0]['x'], second[0]['x']
    for (x, length), voices in offsets.items():
        if len(voices) != 1:
            continue
        voice = next(iter(voices))
        # One voice sings a short note and then rests until the next chord.
        if (len(first) == 1 and first[0]['voice'] != voice and abs(start - x) < 0.75 * space
                and {e['voice'] for e in second} == {1, 2}):
            for rx, size in centered.items():
                if start + space < rx < end - space and size + first[0]['length'] == length:
                    first.append(_voice_rest(x, length, voice))
                    bar.insert(1, [_voice_rest(rx, size, 3 - voice)])
                    return
        # After a chord, the shorter rest and the last notes fill the longer rest.
        if not (start + space < x < end - space and {e['voice'] for e in first} == {1, 2}
                and len({e['length'] for e in first}) == 1
                and all(len(col) == 1 and col[0]['voice'] == voice for col in bar[1:])):
            continue
        span = length + sum(col[0]['length'] for col in bar[1:])
        other = [rx for (rx, size), pair in offsets.items() if size == span and pair == {3 - voice}]
        other.extend(rx for rx, size in centered.items() if size == span)
        for rx in other:
            if abs(rx - x) < 1.2 * space and start + space < rx < end - space:
                bar.insert(1, [_voice_rest(x, length, voice), _voice_rest(rx, span, 3 - voice)])
                return


def _add_voice_rests(plan: list, barlines: list[float], index: int, space: float, offsets: dict,
                     peer_rests=(), centered=None) -> None:
    """Use matching rests in two voices or on two staves to confirm a rest column."""
    for (x, length), voices in sorted(offsets.get(index, {}).items()):
        paired = len(voices) == 2
        matching = paired or any(
            other != index and voices <= pair and size == length and abs(rx - x) < 0.5 * space
            for other, columns in offsets.items() for (rx, size), pair in columns.items()
        )
        for bar in plan:
            first = bar[0][0]['x']
            if any(min(x, first) < edge < max(x, first) for edge in barlines):
                continue
            column = next((c for c in bar if abs(c[0]['x'] - x) < 0.75 * space), None)
            if not paired and _offset_entry(bar, x, length, next(iter(voices)), space):
                column = bar[0]
            elif column is bar[0] and not paired and _entry_under_chord(bar, length, next(iter(voices))):
                for event in column:
                    event['voice'] = 3 - next(iter(voices))
            elif not matching:
                if not _delayed_entry(bar, x, length, next(iter(voices)), space, peer_rests):
                    continue
                column = bar[0]
            elif paired:
                if column:
                    continue
                column = []
                bar.insert(sum(c[0]['x'] < x for c in bar), column)
            elif column and not any(e.get('rest') for e in column):
                # A rest in the other voice identifies a stemless chord as a single voice.
                if all(e['head'].get('whole') for e in column):
                    singing_voice = 3 - next(iter(voices))
                    for event in column:
                        event['voice'] = singing_voice
                elif any(e['voice'] in voices for e in column):
                    continue
            else:
                continue
            for voice in sorted(voices):
                column.append(_voice_rest(x, length, voice))
            break
    if index in offsets:
        for bar in plan:
            _split_pauses(bar, offsets[index], centered or {}, space)
            _closing_rests(bar, offsets[index], barlines, space)


def _head_id(note):
    # Two accidentals can give the same printed head a separate copy for each voice.
    head = note.get('head')
    return id(head.get('voice_signs') or head) if head else None


def _melody_rests(notes: list[dict], edges: list[float], held_rests: dict, centered: dict, space: float) -> list[dict]:
    """Restore rests in one melody before the reader calculates the ison durations."""
    rests = held_rests
    if not centered or not notes:
        return _held_rests(notes, edges, rests, space)
    # A double stem can put a second copy of a melody note in voice 2.
    upper = {(_head_id(n), n['onset'], n['length']) for n in notes if n['voice'] == 1 and n.get('head')}
    unison = upper and all(n['voice'] == 1 or (_head_id(n), n['onset'], n['length']) in upper for n in notes)
    if unison or len({n['voice'] for n in notes}) == 1:
        # In one melody a short centered rest can separate phrases or complete a bar.
        first = min(n['x'] for n in notes)
        # A half rest can separate a shared half note from the next phrase.
        shared = unison and any(n['voice'] == 2 and not n['onset'] and n['length'] == 2 for n in notes)
        following = min((n['x'] for n in notes if n['onset'] == 2), default=first)
        # A half note and a centered half rest can end a melody before the next hymn.
        single_half = (len(notes) == 1 and not notes[0].get('rest') and not notes[0]['onset']
                       and notes[0]['length'] == 2 and not notes[0].get('tie_start'))
        rests = {**rests, **{x: d for x, d in centered.items()
                            if x + space < first or (d <= 1 and x > first + space)
                            or (single_half and d == 2 and x > first + 3 * space)
                            or (shared and d == 2 and first + 3 * space < x < following - 3 * space)}}
    else:
        # The two voices can share the opening head or sing together after a solo entry.
        entry = [n for n in notes if not n['onset']]
        shared = False
        if len(entry) == 2 and {n['voice'] for n in entry} == {1, 2}:
            head = entry[0].get('head')
            shared = (head and head is entry[1].get('head')
                      and {s['direction'] for s in head.get('stems', ())} == {'up', 'down'})
        elif len(entry) == 1 and entry[0]['voice'] == 1:
            lower = min((n for n in notes if n['voice'] == 2), key=lambda n: n['onset'], default=None)
            shared = lower and any(n['voice'] == 1 and n['onset'] == lower['onset']
                                   and abs(n['x'] - lower['x']) < 0.75 * space for n in notes)
        if shared:
            first = entry[0]['x']
            rests = {**rests, **{x: d for x, d in centered.items() if x + space < first and d <= 1}}
    return _held_rests(notes, edges, rests, space)


def _held_rests(notes: list[dict], barlines: list[float], rests: dict, space: float) -> list[dict]:
    """Restore shared rests and rests with fermatas in bars that also contain notes."""
    if not notes or not rests:
        return []
    events = []
    start = min(n['x'] for n in notes)
    for x, length in sorted(rests.items()):
        if any(min(start, x) < edge < max(start, x) for edge in barlines):
            continue
        # Two voices can print the same rest with a small horizontal shift.
        if events and x - events[-1]['x'] < 0.25 * space and events[-1]['length'] == length:
            continue
        # The note plan omits rests. A rest shared by all voices moves all later notes in this bar.
        aligned = [n for n in notes if abs(n['x'] - x) < 0.75 * space]
        if aligned:
            # A rest below an upper ledger note can carry its own fermata before the lower voice enters.
            first = aligned[0]
            if (len(aligned) == 1 and first.get('voice') == 1 and first.get('place', 0) >= 5
                    and not first['onset'] and first['length'] == length
                    and min((n['onset'] for n in notes if n.get('voice') == 2), default=None) == length):
                events.append(dict(x=x, voice=2, onset=Fraction(0), length=length))
            continue
        preceding = [n for n in notes if n['x'] < x] + events
        onset = max((n['onset'] + n['length'] for n in preceding), default=Fraction(0))
        # A sustained note across the column rules out silence in all voices.
        if any(n['x'] > x and n['onset'] < onset for n in notes):
            continue
        voice = min(n['voice'] for n in notes)
        for note in notes:
            if note['x'] > x:
                note['onset'] += length
        events.append(dict(x=x, voice=voice, onset=onset, length=length))
    return events


class _Pause(NamedTuple):
    bar: dict
    x: float
    length: Fraction
    onset: Fraction
    end: Fraction
    next_x: float | None
    centered: bool
    voice_entry: bool


def _alternate_rests(a: _Pause, b: _Pause, gap: float) -> bool:
    """Check a rest at the start of one part and at the end of the other."""
    first, last = (a, b) if a.onset == 0 else (b, a)
    if first.onset or last.next_x is not None or not last.centered:
        return False
    if not (first.centered or first.voice_entry):
        return False
    return (any(not n['onset'] and abs(n['x'] - first.x) < 0.75 * gap for n in last.bar['notes'])
            and any(n['onset'] + first.length == last.onset and abs(n['x'] - last.x) < 0.75 * gap
                    for n in first.bar['notes']))


def _paired_pauses(parts: list[tuple[dict, dict, list]], centered: dict, printed: dict,
                   voice_leading: dict | None = None) -> None:
    """Check aligned rests when both staves need the same total duration."""
    candidates = []
    for staff, bar, edges in parts:
        notes = bar['notes']
        index, gap = staff['index'], staff['gap']
        if not notes or bar.get('rests') or bar.get('graces'):
            continue
        for x, length in printed.get(index, {}).items():
            if any(min(x, notes[0]['x']) < edge < max(x, notes[0]['x']) for edge in edges):
                continue
            before = [n for n in notes if n['x'] < x]
            if any(abs(n['x'] - x) < 0.75 * gap for n in notes):
                continue
            onset = max((n['onset'] + n['length'] for n in before), default=Fraction(0))
            after = [n for n in notes if n['x'] > x]
            if after and min(n['onset'] for n in after) != onset:
                continue
            end = max(n['onset'] + n['length'] for n in notes) + length
            central = centered.get(index, {}).get(x) == length
            next_x = min((n['x'] for n in after), default=None)
            # A whole rest in the silent voice confirms an offset rest before a solo entry.
            entry = ((voice_leading or {}).get(index, {}).get(x) == length
                     and len({n['voice'] for n in notes}) == 1)
            current = _Pause(bar, x, length, onset, end, next_x, central, entry)
            for other in candidates:
                if bar is other.bar or other.bar.get('rests') or not (central or other.centered) or end != other.end:
                    continue
                if not onset or not other.onset:
                    if not _alternate_rests(current, other, gap):
                        continue
                elif abs(x - other.x) >= 0.75 * gap or onset != other.onset:
                    continue
                elif length == other.length:
                    # An offset rest needs matching entries on both staves.
                    if next_x is None or other.next_x is None or abs(next_x - other.next_x) >= 0.75 * gap:
                        continue
                elif not (central and other.centered and (next_x is None) != (other.next_x is None)):
                    continue
                for rest in (current, other):
                    rest.bar['rests'] = _held_rests(rest.bar['notes'], [], {rest.x: rest.length}, gap)
                break
            if bar.get('rests'):
                break
            candidates.append(current)

    # A whole rest in the other part gives no start column for the singers.
    if len(parts) < 2 or len(candidates) != 1:
        return
    rest = candidates[0]
    if rest.onset or not rest.centered or rest.bar.get('rests'):
        return
    for staff, bar, edges in parts:
        if bar is rest.bar:
            space = staff['gap']
            continue
        pauses = bar.get('rests', ())
        if bar['notes'] or len(pauses) != 1 or pauses[0]['length'] != 4:
            return
    entry = [n for n in rest.bar['notes'] if not n['onset']]
    if ({n['voice'] for n in entry} == {1, 2} and all(n['x'] - rest.x > space for n in entry)
            and max(n['x'] for n in entry) - min(n['x'] for n in entry) < 0.75 * space):
        rest.bar['rests'] = _held_rests(rest.bar['notes'], [], {rest.x: rest.length}, space)


def _dotted_half_rest(bar: dict, staff: dict, dotted: dict) -> None:
    """Keep a dotted half rest when the notes confirm a three-beat measure."""
    pauses = bar.get('rests', ())
    if not bar['notes']:
        if len(pauses) == 1 and pauses[0]['length'] == 2 and pauses[0]['x'] in dotted:
            pauses[0]['length'] = Fraction(3)
            bar.pop('pad_to', None)
        return
    if pauses or len({n['voice'] for n in bar['notes']}) != 1:
        return
    first = min(bar['notes'], key=lambda n: n['onset'])
    if first['onset'] != 0 or max(n['onset'] + n['length'] for n in bar['notes']) != 3:
        return
    for x, offset in dotted.items():
        if abs(x - first['x']) >= 0.75 * staff['gap']:
            continue
        # The silent voice must be on the other side of the moving line.
        distance = offset + first['place'] / 2
        if ((first['voice'] == 1 and distance >= 1.25)
                or (first['voice'] == 2 and distance <= -1.25)):
            bar['rests'] = [dict(x=x, voice=3 - first['voice'], onset=Fraction(0), length=Fraction(3))]
            return


def _below_whole_rest(x, space, edges, wholes):
    """Check for a silent upper part above an opening half rest on a ledger line."""
    return any(voice == 1 and 3 * space < rx - x < 10 * space
               and not any(x < edge < rx for edge in edges) for rx, voice in wholes)


def _leading_rest(bar: dict, missing: Fraction, centered: dict, edges: list[float],
                  space: float, starts: list[float]) -> bool:
    """Use a rest before the first note if the rest fills the missing beats."""
    if not centered or not bar['notes'] or bar.get('rests'):
        return False
    first = min(n['x'] for n in bar['notes'])
    for x, length in centered.items():
        if length != missing or x >= first - 0.75 * space:
            continue
        # A note or rest on another staff must confirm the start of the bar.
        if not any(abs(x - start) < 0.75 * space for start in starts):
            continue
        pauses = _held_rests(bar['notes'], edges, {x: length}, space)
        if pauses:
            bar['rests'] = pauses
            for grace in bar.get('graces', ()):
                grace['onset'] += length
            return True
    return False


def _dotted_entry(bar, duration, missing, dotted, wholes, edges, space, starts):
    """Check a dotted half rest against the whole rest in the other voice."""
    if missing != 3 or not dotted or not wholes or not bar['notes']:
        return False
    first = min(n['x'] for n in bar['notes'])
    for x, voice in wholes:
        if any(n['voice'] == voice for n in bar['notes']):
            continue
        if any(min(first, x) < edge < max(first, x) for edge in edges):
            continue
        pauses = {rx: Fraction(3) for rx, offset in dotted.items()
                  if abs(offset) < 0.55 or (offset > 0) == (voice == 1)}
        if _leading_rest(bar, missing, pauses, edges, space, starts):
            bar['rests'].append(dict(x=x, voice=voice, onset=Fraction(0), length=duration))
            return True
    return False


def _phrase_rest(bar, missing, centered, edges, space, peers):
    """Check an opening whole rest against the longer phrase on another staff."""
    if missing <= 4 or not centered or bar.get('rests') or bar.get('graces'):
        return False
    notes = bar['notes']
    starts = sorted({n['onset'] for n in notes})
    if len(starts) < 3 or starts[0] != 0:
        return False
    first = min(n['x'] for n in notes)
    rests = [x for x, length in centered.items() if length == 4 and first - x > 8 * space
             and not any(x < edge < first for edge in edges)]
    if len(rests) != 1:
        return False
    x = rests[0]
    for peer in peers:
        other = peer.get('notes', ())
        if not any(n['x'] < x and n['onset'] == 0 for n in other):
            continue
        entry = [p for p in other if p['onset'] >= missing]
        # The other part can hold its last pitch while this part moves.
        if ({p['onset'] - missing for p in entry}.issuperset(starts[:3])
                and all(any(abs(n['x'] - p['x']) < .35 * space and p['onset'] == n['onset'] + missing
                            for n in notes) for p in entry)):
            bar['rests'] = _held_rests(notes, edges, {x: missing}, space)
            return bool(bar['rests'])
    return False


def _entry_rests(bar: dict, missing: Fraction, centered: dict, edges: list[float],
                 space: float, peers: list[dict]) -> bool:
    """Use aligned rest columns to complete a short measure."""
    notes = bar['notes']
    if not notes or not centered or bar.get('graces'):
        return False
    existing = bar.get('rests', ())
    first = min(n['x'] for n in notes)
    last = max(n['x'] for n in notes)
    rests = {x: length for x, length in sorted(centered.items()) if abs(x - last) > 0.75 * space
             and not any(abs(r['x'] - x) < 0.75 * space for r in existing)
             and not any(min(x, first) < edge < max(x, first) for edge in edges)}
    if not rests or sum(rests.values()) != missing:
        return False
    peer_notes = [n for peer in peers for n in peer.get('notes', ())]

    def aligned(x, onset):
        return (any(n['onset'] == onset and abs(n['x'] - x) < 0.75 * space for n in peer_notes)
                or any(r['onset'] == onset and abs(r['x'] - x) < 0.75 * space
                       for peer in peers for r in peer.get('rests', ())))

    if min(rests) > last:
        # A printed rest can precede the next entry across a barline.
        if any(r['x'] > last for r in existing):
            return False
        onset = max(n['onset'] + n['length'] for n in (*notes, *existing))
        for x, length in rests.items():
            if not aligned(x, onset):
                return False
            onset += length
    elif max(rests) > last:
        return False
    elif len(rests) >= 2 and max(rests) < first - 0.75 * space:
        # A sustained note can confirm an intermediate rest between two aligned attacks.
        if existing or not aligned(first, missing):
            return False
        onset = Fraction(0)
        for x, length in rests.items():
            if not aligned(x, onset) and not any(
                    n['x'] < x and n['onset'] < onset < n['onset'] + n.get('length', 0) for n in peer_notes):
                return False
            onset += length
    elif len(rests) == 1:
        x, length = next(iter(rests.items()))
        before = [n for n in (*notes, *existing) if n['x'] < x]
        after = [n for n in notes if n['x'] > x]
        if not before or any(r['x'] > x for r in existing) or any(abs(n['x'] - x) < 0.75 * space for n in notes):
            return False
        onset = max(n['onset'] + n['length'] for n in before)
        entry = min(after, key=lambda n: n['x'])
        if entry['onset'] != onset:
            return False
        if not (aligned(x, onset) and aligned(entry['x'], onset + length)):
            # A shorter rest in one part can end before the other singers resume.
            span = length + entry['length']
            matches = sum(any(r['onset'] == onset and r['length'] == span and abs(r['x'] - x) < 0.75 * space
                              for r in other.get('rests', ())) for other in peers)
            if len(after) != 1 or matches < 2:
                return False
    else:
        return False
    pauses = _held_rests([*notes, *existing], edges, rests, space)
    if not pauses:
        return False
    bar['rests'] = [*existing, *pauses]
    return True


def _voice_labels(staff: dict, words: list[dict]) -> set[str]:
    """Read only names to the left of this staff."""
    gap = staff['gap']
    labels = set()
    for word in words:
        text = word.get('text', '').strip().lower()
        if text not in _VOICE_MARGIN_LABELS:
            continue
        if not staff['x0'] - 15 * gap <= word['x1'] <= staff['x0'] + 0.5 * gap:
            continue
        center = (word['top'] + word['bottom']) / 2
        if abs(center - staff['lines'][2]) <= 2.5 * gap:
            labels.add(text[0])
    return labels


def _staff_distances(group: list[dict]) -> tuple[float, float]:
    top, middle, bottom = (s['lines'][2] for s in group)
    return middle - top, bottom - middle


def _treble_layout(group: list[dict], words: list[dict]) -> tuple[float, float] | None:
    """Identify a three-staff system with an alto or soprano part in the middle."""
    if len(group) == 3:
        upper, middle, lower = (_voice_labels(s, words) for s in group)
        if 's' in upper and middle.intersection(('s', 'a')) and 'b' in lower:
            return _staff_distances(group)
    return None


def _choir_clefs(staves, clefs, words, width, opening_layout):
    """Use the tenor octave above a bass staff unless a printed voice name specifies the written octave."""
    systems = {}
    for staff in staves:
        systems.setdefault(staff['system'], []).append(staff)
    for group in systems.values():
        if len(group) != width or clefs[group[-1]['index']] != 'F':
            continue
        staff = group[-2]
        if clefs[staff['index']] != 'G':
            continue
        names = _voice_labels(staff, words)
        # A shared soprano and tenor staff uses the written treble pitch.
        if names.intersection(('s', 'a')):
            opening_layout = _treble_layout(group, words) or opening_layout
            continue
        if width == 3 and not names and opening_layout:
            gaps = _staff_distances(group)
            if all(abs(a - b) <= 0.5 * staff['gap'] for a, b in zip(gaps, opening_layout)):
                continue
        clefs[staff['index']] = 'G8vb'


def _shared_dot(plan: list, sources: dict[int, list[int]] | None = None) -> None:
    """Use the next shared attack to identify which stem takes the dot."""
    for bar in plan:
        for i, column in enumerate(bar):
            if len(column) != 2:
                continue
            if sources:
                # Two dots on a held half must agree with the other part at the next shared beat.
                for held, moving in (column, column[::-1]):
                    if (held['length'] != 3 or not held['head'].get('dot')
                            or len(sources.get(id(held['head']), ())) != 2 or held['voice'] == moving['voice']):
                        continue
                    elapsed = moving['length']
                    for following in bar[i + 1:]:
                        if any(n.get('rest') for n in following):
                            break
                        if len(following) != 1 or following[0]['voice'] != moving['voice']:
                            if elapsed == Fraction(7, 2) and {n['voice'] for n in following} == {1, 2}:
                                held['length'] = elapsed
                                held['head']['dots'] = 2
                            break
                        elapsed += following[0]['length']
            if not column[0]['head'].get('dot'):
                continue
            first, second = column
            shared_head = first['head'] is second['head']
            if shared_head:
                if first['length'] == second['length']:
                    continue
                short, long = sorted(column, key=lambda event: event['length'])
            else:
                # A single dot between two half notes or whole notes can extend the lower voice alone.
                if (not sources or first['length'] != second['length'] or first['length'] not in (3, 6)
                        or {first['voice'], second['voice']} != {1, 2}):
                    continue
                short, long = sorted(column, key=lambda event: event['voice'])
                dots = sources.get(id(short['head']), ())
                if (len(dots) != 1 or dots != sources.get(id(long['head'])) or short['place'] % 2
                        or short['place'] - long['place'] != 2):
                    continue
            plain = short['length'] * Fraction(2, 3)
            if not shared_head and plain == 2 and i + 3 == len(bar) and len(bar[-2]) == len(bar[-1]) == 1:
                upper, lower = bar[-2][0], bar[-1][0]
                if (not upper.get('rest') and not lower.get('rest') and upper['voice'] == 1 and lower['voice'] == 2
                        and upper['length'] == 2 and lower['length'] == 1 and upper['place'] > lower['place']
                        and upper.get('stem_x') and upper['stem_x'] > upper['x']
                        and lower.get('stem_x') and lower['stem_x'] < lower['x']):
                    # The lower quarter finishes with the second upper half.
                    short['length'] = plain
                    short['head'].pop('dot', None)
                    continue
            elapsed = plain
            for following in bar[i + 1:]:
                if any(e.get('rest') for e in following):
                    break
                voices = {e['voice'] for e in following}
                if voices == {1, 2} and elapsed == long['length']:
                    short['length'] = plain
                    if not shared_head:
                        short['head'].pop('dot', None)
                if len(following) != 1 or voices != {short['voice']}:
                    break
                elapsed += following[0]['length']


def _join_unisons(bar: list, gap: float) -> None:
    """Keep an offset whole in the lower voice while the upper voice moves."""
    if not any({n['voice'] for n in col} == {1, 2} for col in bar):
        return
    for i in range(len(bar) - 1, 0, -1):
        if len(bar[i]) != 1 or len(bar[i - 1]) != 1:
            continue
        upper, lower = bar[i - 1][0], bar[i][0]
        whole = lower.get('head')
        if (not upper.get('head') or upper['voice'] != 1 or not whole or not whole.get('whole')
                or whole.get('breve') or lower['length'] != 4 or upper['place'] != lower['place']
                or not 0 < whole['cx'] - upper['head']['cx'] <= 2.2 * gap):
            continue
        # Both voices must fill the same four beats before the next shared column.
        duration = upper['length']
        for col in bar[i + 1:]:
            if len(col) != 1 or col[0]['voice'] != 1 or col[0].get('rest'):
                break
            duration += col[0]['length']
        if duration == 4:
            lower['voice'] = 2
            bar[i - 1].extend(bar.pop(i))


def _displaced_wholes(plan: list, gap: float) -> None:
    """Join a displaced whole note to the first of two lower half notes."""
    for bar in plan:
        for i in range(len(bar) - 3, -1, -1):
            first, second, last = bar[i:i + 3]
            upper, lower = (first, second) if first[0]['length'] == 4 else (second, first)
            if len(upper) != 1 or upper[0]['voice'] != 1 or upper[0]['length'] != 4:
                continue
            head = upper[0]['head']
            if not head.get('whole') or head.get('breve'):
                continue
            if not all(e['voice'] == 2 and e['length'] == 2 and not e.get('rest') for e in lower + last):
                continue
            # The whole note can touch only the highest head on the lower stem.
            high = max(lower, key=lambda e: e['place'])['head']
            if (0 <= head['place'] - high['place'] <= 2
                    and max(head['x0'], high['x0']) <= min(head['x1'], high['x1']) + 0.15 * gap):
                first.extend(second)
                del bar[i + 1]
        _join_unisons(bar, gap)


def _short_barlines(staves: list[dict], upright: list[dict], heads: list[dict]) -> dict[int, int]:
    """Find short barlines that repeat across staves or systems."""
    groups, single, bars = {}, {}, {}
    for staff in staves:
        staff['short_styles'] = {}
        gap = staff['gap']
        index = staff['index']
        local = [h for h in heads if h['staff'] == index]
        # A second staff can carry only the sustained ison.
        solo = not any(h['staff'] != index and not h.get('whole')
                       and staves[h['staff']]['system'] == staff['system'] for h in heads)
        for number, stroke in enumerate(upright):
            x = stroke['x']
            if not staff['x0'] < x <= staff['x1'] + 0.2 * gap:
                continue
            start = (stroke['top'] - staff['top']) / gap
            end = (stroke['bottom'] - staff['top']) / gap
            # Three equal dashes can span the staff with an equal gap between them.
            if abs(start) <= 0.1 and 0.65 < end - start < 0.9 and number + 2 < len(upright):
                middle, bottom = upright[number + 1:number + 3]
                if (abs(bottom['bottom'] - staff['bottom']) < 0.3 * gap
                        and all(abs(part['x'] - x) < 0.1 * gap
                                and abs(part['top'] - stroke['top'] - step * gap) < 0.25 * gap
                                and abs(part['bottom'] - stroke['bottom'] - step * gap) < 0.25 * gap
                                for part, step in ((middle, 1.5), (bottom, 3)))):
                    bars[number] = index
                    staff['short_styles'][x] = 'dashed'
            # Some chant scores use a tick across the top line or a stroke down to the middle line.
            # Longer ticks can extend farther above or below the line. Check their center.
            tick = 0.78 <= end - start <= 1.26 and abs(start + end) <= 0.26
            # A pair of aligned strokes can miss the staff lines by a fraction of a space.
            error = max(abs(start), abs(end - 2))
            if not tick and error > 0.15:
                continue
            if any(h['x0'] - 0.2 * gap <= x <= h['x1'] + 0.2 * gap for h in local):
                continue
            groups.setdefault((staff['system'], tick), []).append((number, index, x, gap))
            if (solo and any(h['cx'] < x for h in local)
                    and not any(h['x0'] - gap <= x <= h['x1'] + gap for h in local)):
                single.setdefault(tick, []).append((number, index, x, gap))
    for (_, tick), group in groups.items():
        for number, index, x, gap in group:
            if any(other != index and abs(x - xx) <= 0.1 * gap for _, other, xx, _ in group):
                bars[number] = index
                if tick:
                    staves[index]['short_styles'][x] = 'tick'
    for tick, group in single.items():
        if len({staves[index]['system'] for _, index, _, _ in group}) < 3:
            continue
        for number, index, x, gap in group:
            # A tick at the right edge confirms the pattern without starting another measure.
            if x < staves[index]['x1'] - gap:
                bars[number] = index
            if tick:
                staves[index]['short_styles'][x] = 'tick'
    return bars


def _single_rhythm(bar, rests, gap, edges=()):
    """Identify a melody or a sequence of chords with one stem at each attack."""
    if sum(map(len, bar)) < 2:
        return False
    # A rest before the first attack can identify a silent upper voice.
    left = max((edge for edge in edges if edge < bar[0][0]['x']), default=0)
    if any(left < x < bar[-1][0]['x'] + 0.8 * gap for x in rests):
        return False
    for column in bar:
        first = column[0]
        for note in column:
            if (note.get('rest') or note['head'].get('tie_start') or note['head'].get('tie_stop')
                    or note['length'] != first['length'] or note['stem_x'] != first['stem_x']):
                return False
            if len(column) > 1 and first['stem_x'] is None:
                return False
    return True


def _whole_chord_in_line(plan, single):
    """Keep a whole chord in a line of chords with one stem per attack."""
    if len(plan) < 3 or sum(not same for same in single) != 1:
        return False
    index = single.index(False)
    if index == 0 or index == len(plan) - 1 or len(plan[index]) != 1:
        return False
    chord = plan[index][0]
    if len(chord) < 2 or any(note.get('rest') or note['stem_x'] is not None or note['length'] != 4
                             or not note['head'].get('whole') or note['head'].get('tie_start')
                             or note['head'].get('tie_stop') for note in chord):
        return False
    return all(len(column) == len(chord) and column[0]['stem_x'] is not None
               for bar in (plan[index - 1], plan[index + 1]) for column in bar)


def _release_graces(heads, bars, sizes, marks):
    """Identify a pair of small release notes with separate fermatas after a held half note."""
    holds = [m for m in marks if m['mark'] == 'fermata']
    if len(holds) < 3:
        return set()
    releases = set()
    for staff, size in sizes.items():
        own = sorted((h for h in heads if h['staff'] == staff), key=lambda h: h['cx'])
        for first, a, b in zip(own, own[1:], own[2:]):
            if (not first['hollow'] or not first['stems'] or first['small'] < 0.9 * size
                    or any(h['hollow'] or not h['stems'] or h['small'] > 0.72 * size for h in (a, b))):
                continue
            gap = first['gap']
            edge = min((x for x in bars[staff] if x > first['cx']), default=None)
            if edge is None or not first['cx'] < a['cx'] < b['cx'] < edge < b['cx'] + 2 * gap:
                continue
            if all(any(abs(h['cx'] - m['x']) < 0.5 * gap and abs(h['cy'] - m['y']) < 5 * gap for m in holds)
                   for h in (first, a, b)):
                releases.update((id(a), id(b)))
    return releases


def _dot_heads(candidates: list[dict]) -> list[dict]:
    """Assign a dot between two staff lines to the longer lower voice."""
    if len(candidates) != 2:
        return candidates
    upper, lower = sorted(candidates, key=lambda h: h['cy'])
    # An upper line note has its own dot in the space above it. Keep shared dots on chords.
    if (upper['staff'] == lower['staff'] and upper['place'] % 2 == 0
            and upper['place'] - lower['place'] == 2
            and abs(upper['cx'] - lower['cx']) <= 0.2 * upper['gap']
            and set(upper['tails']) == {'up'} and set(lower['tails']) == {'down'}
            and not upper['hollow'] and (lower['hollow'] or upper['tails']['up'] > lower['tails']['down'])):
        return [lower]
    return candidates


def _encore_pitch_cues(heads, signs, bars):
    """Find a small slashed half note between an ison and the first sung note."""
    strokes = [s for s in signs if s['kind'] == 'pitch strokes']
    if not strokes:
        return
    for cue in heads:
        if (not cue.get('encore') or not cue['hollow'] or cue['whole'] or cue.get('dot')
                or len(cue['stems']) != 1 or cue['stems'][0]['direction'] != 'up'
                or cue['small'] >= 3.2 * cue['gap']):
            continue
        x, y, i, gap = cue['cx'], cue['cy'], cue['staff'], cue['gap']
        stem = cue['stems'][0]
        if not any(s['x'] < stem['x'] < s['x'] + s['wide']
                   and stem['end'] < s['y'] < y - 0.4 * gap for s in strokes):
            continue
        # Leave room for an accidental between the slashes and the first sung note.
        row = [h for h in heads if h['staff'] == i and h is not cue
               and abs(h['cx'] - x) < (4.1 if h.get('local_signs') and h['cx'] > x else 3.4) * gap]
        drones = [h for h in row if h['whole'] and not h.get('breve') and h['small'] < 3.2 * gap
                  and h['cx'] <= x + 0.5 * gap]
        melody = [h for h in row if h['stems'] and h['small'] > 3.5 * gap and h['cx'] > x + gap]
        if (len(drones) == len(melody) == 1 and len(row) == 2
                and not any(min(x, drones[0]['cx']) < a < melody[0]['cx'] for a in bars[i])):
            yield cue


def _join_half_stems(heads, stems):
    """Join a stem across the open center of a half note in a chord."""
    pieces = [s for s in stems if 1.5 < s['bottom'] - s['top'] < 5]
    if not pieces:
        return
    halves = [h for h in heads if h['hollow'] and not h['whole']]
    for head in halves:
        gap = head['gap']
        for piece in pieces:
            if (abs(piece['x'] - head['x1']) > .08 * gap or abs(piece['bottom'] - head['cy']) > .15 * gap
                    or abs(piece['top'] - head['y0']) > .09 * gap):
                continue
            if not any(h['staff'] == head['staff'] and h['place'] == head['place'] + 2
                       and abs(h['x1'] - head['x1']) < .05 * gap for h in halves):
                continue
            outer = [s for s in stems if abs(s['x'] - piece['x']) < .04 * gap
                     and abs(s['bottom'] - head['cy'] + gap) < .15 * gap
                     and 2 * gap < s['bottom'] - s['top'] < 4 * gap]
            if len(outer) == 1:
                outer[0]['bottom'] = piece['bottom']


def _short_half_stem(head, stem):
    """Check the edge of a half note when the stem stops near a lyric or ledger line."""
    gap = head['gap']
    if (not head['hollow'] or head['whole'] or abs(head['place']) < 6
            or stem['bottom'] - stem['top'] < 1.2 * gap):
        return False
    return ((abs(stem['x'] - head['x0']) < 0.15 * gap and abs(stem['top'] - head['cy']) < 0.25 * gap)
            or (abs(stem['x'] - head['x1']) < 0.15 * gap and abs(stem['bottom'] - head['cy']) < 0.25 * gap))


def _grace_stems(heads, flags, stems, anchors, staff_norm_sz):
    """Separate a small flag and its stem from a nearby beam."""
    small = {}
    for flag in flags:
        if id(flag) in anchors or flag['kind'] != 'flag up 2':
            continue
        size = flag.get('size', 0)
        if size <= 0:
            continue
        for head in heads:
            if (head['hollow'] or head['small'] > 0.72 * staff_norm_sz[head['staff']] or abs(head['small'] - size) > 0.05 * size
                    or abs(head['x1'] - flag['x']) > 0.08 * size
                    or not 0.45 * size < head['cy'] - flag['y'] < 0.8 * size):
                continue
            matches = [s for s in stems if abs(s['x'] - flag['x']) < 0.06 * size
                       and abs(s['bottom'] - head['cy']) < 0.09 * size
                       and abs(s['top'] + 0.25 * size - flag['y']) < 0.1 * size]
            if len(matches) == 1:
                small[id(matches[0])] = head
                anchors[id(flag)] = head
                break
    return small


def _flag_head(sign: dict, anchor: dict, heads: list[dict], pieces: list[dict], flags: list[dict]) -> dict:
    """Match two Encore flags at one origin to the separate stem pieces."""
    direction = sign['kind'].split()[1]
    if not pieces or not any(f['x'] == sign['x'] and f['y'] == sign['y']
                             and f['kind'].split()[1] != direction for f in flags):
        return anchor
    gap = anchor['gap']
    candidates = [h for h in heads if h['staff'] == anchor['staff'] and not h['hollow']
                  and abs(h['x0'] - anchor['x0']) < 0.18 * gap
                  and any(p['kind'] == 'stem ' + direction and abs(p['x'] - h['x0']) < 0.2 * gap
                          and abs(p['y'] - h['cy']) < 0.3 * gap for p in pieces)]
    return candidates[0] if len(candidates) == 1 else anchor


def _paired_barline(stroke, staff, staves, upright, heads):
    """Check a full barline near a head against a clear barline on a joined staff."""
    x = stroke['x']
    if (abs(stroke['top'] - staff['top']) > 0.12 * staff['gap']
            or abs(stroke['bottom'] - staff['bottom']) > 0.12 * staff['gap']):
        return False
    for peer in staves:
        if peer is staff or peer['system'] != staff['system']:
            continue
        gap = peer['gap']
        if any(h['staff'] == peer['index'] and abs(h['cx'] - x) < gap for h in heads):
            continue
        if any(abs(s['x'] - x) < 0.08 * gap and abs(s['top'] - peer['top']) < 0.12 * gap
               and abs(s['bottom'] - peer['bottom']) < 0.12 * gap for s in upright):
            return True
    return False


def _overprinted_unison(first, second, signs):
    """Check the two Encore stem origins when two voices use different note sizes."""
    gap = first['gap']
    if (second['hollow'] or not first.get('encore') or not second.get('encore')
            or not 0.6 * second['small'] < first['small'] < 0.8 * second['small']
            or abs(first['x0'] - second['x0']) > 0.2 * gap or abs(first['cy'] - second['cy']) > .05 * gap):
        return False
    return all(any(s['kind'] == kind and abs(s['x'] - h['x0']) < .05 * gap
                   and abs(s['y'] - h['cy']) < .1 * gap and abs(s['size'] - h['small']) < .1
                   for s in signs) for kind, h in [('stem down', first), ('stem up', second)])


def _unique_heads(heads, signs=()):
    """Keep one head for two copies of a unison. Keep both stem origins in range."""
    unique = []
    for head in sorted(heads, key=lambda h: (h['staff'], h['place'], h['cx'])):
        if unique:
            first = unique[-1]
            distance = head['cx'] - first['cx']
            if first['staff'] == head['staff'] and first['place'] == head['place']:
                if first['hollow'] != head['hollow']:
                    # A small half note can share the left edge and lower stem of a filled note.
                    if (first['hollow'] and not first['whole'] and abs(first['x0'] - head['x0']) < .05 * head['gap']
                            and _overprinted_unison(first, head, signs)):
                        unique[-1] = head
                    else:
                        unique.append(head)
                    continue
                if distance <= TWICE * head['gap']:
                    continue
                if distance < 0.45 * head['gap'] and _overprinted_unison(first, head, signs):
                    unique[-1] = dict(head, x0=first['x0'], cx=(head['cx'] + first['cx']) / 2)
                    continue
                # Two Encore voices can print the same head at slightly different origins.
                if (head.get('encore') and first.get('encore') and first['whole'] == head['whole']
                        and abs(first['small'] - head['small']) < 0.1 and distance <= 0.21 * head['gap']):
                    for edge in ('x0', 'x1', 'cx'):
                        first[edge] += distance / 2
                    continue
        unique.append(head)
    return unique


def _shared_stem_heads(column: list[dict]) -> None:
    """Keep one note in each voice if two copies of a head use the same two stems."""
    if len(column) != 4 or any(e.get('rest') for e in column):
        return
    heads = {id(e['head']): e['head'] for e in column}
    if len(heads) != 2:
        return
    first, second = sorted(heads.values(), key=lambda h: h['cx'])
    if (abs(first['cx'] - second['cx']) > 0.21 * first['gap']
            or {s['direction'] for s in first['stems']} != {'up', 'down'}
            or any(first.get(k) != second.get(k) for k in (
                'cy', 'small', 'place', 'hollow', 'whole', 'stems', 'tails', 'dot', 'sign', 'local_signs'))):
        return
    pairs = [[e for e in column if e['head'] is h] for h in (first, second)]
    if any({e['voice'] for e in pair} != {1, 2} for pair in pairs):
        return
    if sorted((e['voice'], e['length']) for e in pairs[0]) != sorted((e['voice'], e['length']) for e in pairs[1]):
        return
    column[:] = pairs[1] if second.get('lyrics_all') and not first.get('lyrics_all') else pairs[0]


def _read(staves, signs, level, upright, shapes, words, title,
          unmapped_chars: list[dict] | None = None,
          page_size: tuple[float, float] | None = None, wedges: list[dict] | None = None,
          other_marks: list[dict] | None = None, opening_layout: tuple[float, float] | None = None,
          endings: list[vector_endings.Bracket] | None = None, optional_sharp: str | None = None) -> dict:
    # Stems and bar lines of Encore/Mosaic are signs: a bar line at its origin, a stem as a pile of pieces at the head.
    upright = list(upright)
    has_bar_signs = False
    for sign in signs:
        if sign['kind'] == 'bar':
            upright.append({'x': sign['x'], 'top': sign['y'] - sign['size'], 'bottom': sign['y'], 'bar': True})
            has_bar_signs = True
    if has_bar_signs:
        upright = _uprights(upright)
    for index, staff in enumerate(staves):
        staff['index'] = index
        staff['top'], staff['bottom'], staff['middle'] = staff['lines'][0], staff['lines'][4], staff['lines'][2]
    # Systems: an upright stroke (or narrow left-margin brace/bracket shape) at the left that runs from one staff
    # to the next joins them.
    left_braces = []
    for shape in shapes:
        pts = shape.get('points') or ()
        if len(pts) >= 2:
            sx0 = min(p[0] for p in pts)
            sx1 = max(p[0] for p in pts)
            stop = min(p[1] for p in pts)
            sbot = max(p[1] for p in pts)
            left_braces.append((sx0, sx1, stop, sbot))
    system = -1
    for index, staff in enumerate(staves):
        # A short response in another column can sit between the two staves of a system.
        upper = next((s for s in reversed(staves[:index])
                      if max(s['x0'], staff['x0']) < min(s['x1'], staff['x1'])), None)
        joins = False
        if upper:
            ug = upper['gap']
            joins = any(stroke['top'] <= upper['bottom'] + 0.5 * ug and stroke['bottom'] >= staff['top'] - 0.5 * staff['gap']
                        and upper['x0'] - 3 * ug <= stroke['x'] <= upper['x1'] + ug
                        and staff['x0'] - 3 * staff['gap'] <= stroke['x'] <= staff['x1'] + staff['gap']
                        for stroke in upright)
            if not joins and abs(staff['x0'] - upper['x0']) <= 2.0 * ug:
                joins = any(
                    sx1 - sx0 <= 3.5 * ug
                    and upper['x0'] - 4.0 * ug <= sx0 and sx1 <= upper['x0'] + 2.0 * ug
                    and stop <= upper['top'] + 1.5 * ug and sbot >= staff['bottom'] - 1.5 * staff['gap']
                    for sx0, sx1, stop, sbot in left_braces
                )
        if joins:
            staff['system'] = upper['system']
        else:
            system += 1
            staff['system'] = system
    for staff in staves:
        staff['number'] = sum(1 for other in staves if other['system'] == staff['system'] and other['index'] < staff['index'])
    # Heads: each on the staff whose lines and spaces it fits, the nearest first.
    heads = []
    diamonds = []
    for sign in signs:
        if sign['kind'] not in HEADS and sign['kind'] != 'ison diamond':
            continue
        fits = []
        for staff in staves:
            if not staff['x0'] - staff['gap'] <= sign['x'] <= staff['x1'] + staff['gap']:
                continue
            place = (staff['middle'] - sign['y']) / (staff['gap'] / 2)
            if abs(place) <= 2 * NEAR_STAFF:
                fits.append((abs(place - round(place)) > ON_GRID, abs(place), staff, int(round(place))))
        if not fits:
            continue
        _, _, staff, place = min(fits, key=lambda fit: fit[:2])
        gap = staff['gap']
        if sign['kind'] == 'ison diamond':
            x = sign['x'] + sign['wide'] / 2
            head = dict(hollow=True, stems=[], cx=x, place=place)
            if sign.get('local_signs'):
                head['local_signs'] = sign['local_signs']
                prefix = sign['local_signs'][0]
                head['sign'] = {'flat': -1, 'sharp': 1, 'natural': 0}[prefix['kind']]
                if prefix.get('parentheses'):
                    head['parentheses'] = True
            diamonds.append(dict(staff=staff['index'], place=place, x=x, head=head, voice=1,
                                 length=Fraction(4), stem_x=None))
            continue
        heads.append({'staff': staff['index'], 'place': place, 'x0': sign['x'], 'x1': sign['x'] + sign['wide'],
                      'cx': sign['x'] + sign['wide'] / 2, 'cy': sign['y'], 'y0': sign['y'] - gap / 2, 'y1': sign['y'] + gap / 2,
                      'hollow': sign['kind'] != 'head black', 'whole': sign['kind'] in ('head whole', 'head breve'),
                      'breve': sign['kind'] == 'head breve', 'stems': [], 'tails': {}, 'small': sign['size'], 'gap': gap})
        if sign.get('encore'):
            heads[-1]['encore'] = True
    heads = _unique_heads(heads, signs)
    bars = {staff['index']: [] for staff in staves}
    stems = []
    short = _short_barlines(staves, upright, heads)
    for number, stroke in enumerate(upright):
        if number in short:
            bars[short[number]].append(stroke['x'])
            continue
        # A stem that reaches the outer line can look like a full barline.
        crossed = [staff for staff in staves if stroke['top'] <= staff['top'] + 0.3 * staff['gap']
                   and stroke['bottom'] >= staff['bottom'] - 0.3 * staff['gap']
                   and staff['x0'] - staff['gap'] <= stroke['x'] <= staff['x1'] + staff['gap']]
        exact = [staff for staff in crossed if stroke.get('bar') or len(crossed) > 1
                 or (abs(stroke['top'] - staff['top']) <= 0.3 * staff['gap'] and abs(stroke['bottom'] - staff['bottom']) <= 0.3 * staff['gap'])]
        if exact and len(exact) == 1 and not stroke.get('bar'):
            st = exact[0]
            g = st['gap']
            if any(
                head['staff'] == st['index'] and not head['whole']
                and (
                    (abs(stroke['bottom'] - head['cy']) <= 0.45 * g
                     and head['x0'] + 0.4 * g <= stroke['x'] <= head['x1'] + STEM_SIDE * g)
                    or
                    (abs(stroke['top'] - head['cy']) <= 0.45 * g
                     and head['x0'] - STEM_SIDE * g <= stroke['x'] <= head['x1'] - 0.4 * g)
                )
                for head in heads
            ) and not _paired_barline(stroke, st, staves, upright, heads):
                exact = []
        if exact:
            for staff in exact:
                bars[staff['index']].append(stroke['x'])
        else:
            stems.append(stroke)
    _join_half_stems(heads, stems)
    repeats = vector_repeats.edges(staves, bars, signs)
    # Stems of Encore: the pieces that stand at a head's origin. In a chord Encore starts the pile of stem pieces
    # one step inward (at the inner chord head), so a same-hollowness chord neighbor 1 gap below an up-stem (or
    # above a down-stem) with no opposite stem of its own shares that stem.
    pieces = [sign for sign in signs if sign['kind'] in ('stem up', 'stem down')]
    for head in heads:
        gap = head['gap']
        for direction in ('up', 'down'):
            own = [piece for piece in pieces if piece['kind'] == 'stem ' + direction and abs(piece['x'] - head['x0']) <= 0.2 * gap
                   and -0.3 * gap <= (head['cy'] - piece['y'] if direction == 'up' else piece['y'] - head['cy']) <= 5 * gap]
            if own and any(abs(piece['y'] - head['cy']) <= 0.3 * gap for piece in own):
                opp = 'stem down' if direction == 'up' else 'stem up'
                if direction == 'up':
                    end = min(piece['y'] for piece in own) - gap
                    low = head['cy']
                    for other in heads:
                        if other['staff'] == head['staff'] and not other['whole'] and other['hollow'] == head['hollow'] \
                                and abs(other['x0'] - head['x0']) <= 0.2 * gap and 0 < other['cy'] - head['cy'] <= 1.15 * gap \
                                and not any(p['kind'] == opp and abs(p['x'] - other['x0']) <= 0.2 * gap and abs(p['y'] - other['cy']) <= 0.3 * gap for p in pieces):
                            low = max(low, other['cy'])
                    stems.append({'x': head['x1'], 'top': end, 'bottom': low, 'pieces': True})
                else:
                    end = max(piece['y'] for piece in own) + gap
                    high = head['cy']
                    for other in heads:
                        if other['staff'] == head['staff'] and not other['whole'] and other['hollow'] == head['hollow'] \
                                and abs(other['x0'] - head['x0']) <= 0.2 * gap and 0 < head['cy'] - other['cy'] <= 1.15 * gap \
                                and not any(p['kind'] == opp and abs(p['x'] - other['x0']) <= 0.2 * gap and abs(p['y'] - other['cy']) <= 0.3 * gap for p in pieces):
                            high = min(high, other['cy'])
                    stems.append({'x': head['x0'], 'top': high, 'bottom': end, 'pieces': True})
    # Encore (Anastasia) and Mosaic (Vivo) emit flag glyphs at the exact notehead origin (head.x0, head.cy)
    # rather than at the free end of the stem; bind head-origin flags directly so they are never orphaned or stolen.
    head_flag_anchors: dict[int, dict] = {}
    flags = [s for s in signs if s['kind'].startswith('flag ')]
    for sign in flags:
        for head in heads:
            if not head['whole'] and abs(sign['x'] - head['x0']) <= 0.18 * head['gap'] \
                    and abs(sign['y'] - head['cy']) <= 0.18 * head['gap']:
                head_flag_anchors[id(sign)] = _flag_head(sign, head, heads, pieces, flags)
                break
    staff_norm_sz: dict[int, float] = {}
    for staff in staves:
        own_s = [h['small'] for h in heads if h['staff'] == staff['index']]
        if len(own_s) >= 3:
            own_s.sort()
            staff_norm_sz[staff['index']] = own_s[(3 * len(own_s)) // 4]
        else:
            staff_norm_sz[staff['index']] = 4.0 * staff['gap']
    grace_stems = _grace_stems(heads, flags, stems, head_flag_anchors, staff_norm_sz)
    grace_ids = {id(h) for h in grace_stems.values()}
    # A stem and its heads: the stem stands at an edge of the head and passes it or ends at it.
    for stem in stems:
        own = []
        grace = grace_stems.get(id(stem))
        for head in heads:
            if (grace is not None and head is not grace) or (grace is None and id(head) in grace_ids):
                continue
            gap = head['gap']
            if head['whole'] or (stem['bottom'] - stem['top'] < STEM_LEAST * gap
                                 and not _short_half_stem(head, stem)):
                continue
            # A stem that passes a head holds it on either side. A stem that ends at a head stands at the head's
            # right edge and goes up, or at its left edge and goes down. Some fonts (e.g. Sibelius Opus) pad the
            # glyph advance width with trailing right sidebearing, so the up-stem sits inside [x0 + 1.2*gap, x1].
            left = abs(stem['x'] - head['x0'])
            right_lo = min(head['x1'], head['x0'] + 1.2 * gap)
            right = 0.0 if right_lo <= stem['x'] <= head['x1'] else min(abs(stem['x'] - right_lo), abs(stem['x'] - head['x1']))
            if head['cy'] > stem['bottom']:
                side = right
            elif head['cy'] < stem['top']:
                side = left
            else:
                side = min(left, right)
            if side <= STEM_SIDE * gap and stem['top'] - STEM_END * gap <= head['cy'] <= stem['bottom'] + STEM_END * gap:
                own.append(head)
        if not own:
            continue
        above = min(head['cy'] for head in own) - stem['top']
        below = stem['bottom'] - max(head['cy'] for head in own)
        direction = 'up' if above >= below else 'down'
        end = stem['top'] if direction == 'up' else stem['bottom']
        gap = own[0]['gap']
        # Flags at the free end (or anchored at a chord head's origin in Encore/Mosaic), and beams near it.
        tails = 0
        flag_prefix = 'flag ' + direction
        shift = gap if direction == 'down' else -gap
        for sign in signs:
            if not sign['kind'].startswith(flag_prefix):
                continue
            anchored_head = head_flag_anchors.get(id(sign))
            if anchored_head is not None:
                if any(h is anchored_head for h in own):
                    tails = max(tails, int(sign['kind'][-1]))
            elif (stem.get('pieces') and sign['kind'].endswith(' 1')
                  and abs(sign['y'] + shift * 3.5 - end) < 0.15 * gap
                  and any(abs(sign['x'] - h['x0']) < 0.18 * gap and abs(sign['y'] + shift - h['cy']) < 0.15 * gap
                          for h in own if not h['hollow'])):
                # Encore moves the flag origin by one staff space on a short stem.
                tails = max(tails, 1)
            elif abs(sign['x'] - stem['x']) <= FLAG_NEAR[0] * gap and abs(sign['y'] - end) <= FLAG_NEAR[1] * gap:
                tails = max(tails, int(sign['kind'][-1]))
        reaches: list[float] = []
        for shape in shapes:
            if shape.get('bow'):
                continue
            rows = _at(shape['points'], stem['x'])
            if rows is None:
                continue
            thick = rows[1] - rows[0]
            xs = [point[0] for point in shape['points']]
            middle = (rows[0] + rows[1]) / 2
            reach = (middle - end) if direction == 'up' else (end - middle)
            if BEAM_THICK[0] * gap <= thick <= BEAM_THICK[1] * gap and max(xs) - min(xs) >= 0.7 * gap \
                    and -0.6 * gap <= reach <= BEAM_REACH * gap and all(abs(reach - other) > 0.3 * gap for other in reaches):
                reaches.append(reach)
        reaches.sort()
        # Consecutive multi-beams (16th/32nd) stack tightly (~0.6-0.95*gap apart) from the free end of the stem;
        # skip isolated distant shapes separated by > 1.15*gap (e.g. clipped duplicate graphic frames).
        chained: list[float] = []
        for r in reaches:
            if not chained:
                if r <= 1.2 * gap:
                    chained.append(r)
            elif r - chained[-1] <= 1.15 * gap:
                chained.append(r)
        tails = max(tails, len(chained))
        for head in own:
            vector_voices.add_stem(head, direction, stem['x'], end, tails)
    # Dots, and the sharps, flats and naturals before a head.
    clefs, keys, ends = [], [], []
    for staff in staves:
        gap = staff['gap']
        near = [sign for sign in signs if staff['top'] - 4 * gap <= sign['y'] <= staff['bottom'] + 4 * gap
                and staff['x0'] - gap <= sign['x'] <= staff['x1']]
        clef_signs = sorted((sign for sign in near if sign['kind'].replace('maybe ', '').startswith('clef')
                             and sign['x'] <= staff['x0'] + 8 * gap), key=lambda sign: sign['x'])
        clef, edge = None, staff['x0']
        if clef_signs:
            sign = clef_signs[0]
            clef = {'clef G': 'G', 'clef G8': 'G8vb', 'clef F': 'F', 'clef C': 'C'}[sign['kind'].replace('maybe ', '')]
            edge = sign['x'] + max(sign['wide'], 2 * gap)
        first_heads = [head for head in heads if head['staff'] == staff['index']]
        first = min((head['x0'] for head in first_heads), default=staff['x1'])
        first_col = [head for head in first_heads if head['x0'] <= first + 0.5 * gap]
        count = 0
        opening_naturals = []
        for sign in sorted((sign for sign in near if sign['kind'] in ('sharp', 'flat', 'natural')), key=lambda sign: sign['x']):
            if sign.get('parentheses'):
                break
            # A local sign can follow the key without a gap. The opening chord can include a displaced head.
            target = next((h for h in first_heads if h['x0'] <= first + 1.5 * gap
                           and 0 <= h['x0'] - sign['x'] <= SIGN_AT[0] * gap
                           and abs(sign['y'] - h['cy']) <= SIGN_AT[1] * gap), None)
            if target is not None:
                order = SHARPS if sign['kind'] == 'sharp' else FLATS
                if sign['kind'] == 'natural' or (clef and (abs(count) >= len(order)
                        or (MIDDLE[clef] + target['place']) % 7 != order[abs(count)])):
                    break
            step_lim = KEY_STEP * gap
            if count == 0 and clef is not None and first - sign['x'] > SIGN_AT[0] * gap \
                    and sign['x'] + sign['wide'] <= first - 2.0 * gap:
                step_lim = KEY_FIRST * gap
            on_first_pitch = any(abs(sign['y'] - head['cy']) <= 0.6 * gap for head in first_col)
            # Some editions leave extra space between the treble clef and the first flat.
            # Require B on the middle line and clear space before a different pitch.
            if (count == 0 and clef in ('G', 'G8vb') and sign['kind'] == 'flat'
                    and not on_first_pitch and target is None
                    and abs(sign['y'] - staff['middle']) < 0.2 * gap
                    and first - sign['x'] - sign['wide'] >= gap):
                step_lim = max(step_lim, 1.75 * gap)
            right_lim = first - (0.5 * gap if on_first_pitch else 0.1 * gap)
            if sign['x'] - edge > step_lim or (sign['x'] + sign['wide'] > right_lim and (on_first_pitch or sign['x'] >= first - 0.1 * gap)):
                break
            sign['in_key'] = True
            edge = sign['x'] + sign['wide']
            if sign['kind'] == 'natural' and clef and not count:
                opening_naturals.append(sign)
            count += {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
        if opening_naturals:
            points = _printed_naturals(staff, clef, opening_naturals)
            letters = ''.join(step for step, _ in points)
            if 'FCGDAEB'.startswith(letters) or 'BEADGCF'.startswith(letters):
                staff.setdefault('key_cancellations', {})[None] = points
        if 'scan' in staff:
            first_bar = staff['scan']['parts'][0][0]
            clef, count = first_bar['clef'], first_bar['key']
        clefs.append(clef)
        keys.append(count)
        ends.append(edge)
    _arrow_keys(staves, heads, signs, clefs, keys)
    # A staff without a clef of its own (a page that shows the clefs on its first system only) keeps the clef and the
    # key of the staff over it at the same place in the system.
    for staff in staves:
        if clefs[staff['index']] is None:
            earlier = [other for other in staves if other['index'] < staff['index'] and other['number'] == staff['number']
                       and clefs[other['index']] is not None]
            clefs[staff['index']] = clefs[earlier[-1]['index']] if earlier else 'G'
            # A short opening staff can start with a double bar in place of a clef.
            # Require the same signature on the next staff in this part.
            i = staff['index']
            if not earlier and not keys[i]:
                later = next((s['index'] for s in staves[i + 1:] if s['number'] == staff['number']), None)
                if later is not None and clefs[later] and abs(keys[later]) >= 2:
                    initial = _key_changes(staff, bars[i], [h for h in heads if h['staff'] == i],
                                           signs, clefs[later], 0, opening=keys[later])
                    if initial:
                        clefs[i], keys[i] = clefs[later], initial[0][1]
            if earlier and keys[staff['index']] == 0 and not staff.get('key_accidentals'):
                keys[staff['index']] = keys[earlier[-1]['index']]
                if earlier[-1].get('key_accidentals'):
                    staff['key_accidentals'] = earlier[-1]['key_accidentals'].copy()
    changes = {}
    for i, staff in enumerate(staves):
        following = next((keys[s['index']] for s in staves[i + 1:] if s['number'] == staff['number']), None)
        changes[i] = _key_changes(staff, bars[i], [h for h in heads if h['staff'] == i],
                                  signs, clefs[i], keys[i], following=following)
    dot_heads: dict[int, list[dict]] = {}
    for head in heads:
        gap = head['gap']
        for sign in signs:
            if sign['kind'] == 'dot' and DOT_AT[0] * gap <= sign['x'] - head['x1'] + 0.3 * gap <= DOT_AT[1] * gap \
                    and -DOT_AT[2] * gap <= head['cy'] - sign['y'] <= DOT_AT[2] * gap:
                # A full-size dot can sit directly under a grace note.
                if id(head) in grace_ids and sign.get('size', 0) > 1.25 * head['small']:
                    continue
                between = [other for other in heads if other is not head and other['staff'] == head['staff']
                           and id(other) not in grace_ids and head['x1'] < other['cx'] < sign['x'] and abs(other['cy'] - sign['y']) <= DOT_AT[2] * gap]
                if not between:
                    dot_heads.setdefault(id(sign), []).append(head)
            if sign['kind'] in ('sharp', 'flat', 'natural') and not sign.get('in_key') \
                    and abs(sign['y'] - head['cy']) <= (0.4 if sign.get('accidental') else SIGN_AT[1]) * gap:
                # A wide pair of parentheses can extend past the normal limit, especially before a chord.
                reach = SIGN_AT[0] * gap
                if sign.get('parentheses'):
                    reach = max(reach, sign['wide'] + 1.6 * gap)
                if not 0 <= head['x0'] - sign['x'] <= reach:
                    continue
                # An arrow can have a shifted baseline. Prefer the closer pitch in a chord.
                # The same arrow must not change a later grace note or a nearby ison at another pitch.
                if sign.get('accidental') and any(
                        h['staff'] == head['staff'] and (
                            abs(h['cx'] - head['cx']) < gap
                            or (h['place'] != head['place'] and sign['x'] <= h['x0'] < head['x0']))
                        and abs(h['cy'] - sign['y']) < abs(head['cy'] - sign['y']) for h in heads):
                    continue
                between = [other for other in heads if other is not head and other['staff'] == head['staff']
                           and sign['x'] < other['cx'] < head['x0'] and other['place'] == head['place']]
                if not between:
                    head.setdefault('local_signs', []).append(sign)
    dot_sources = {}
    for source, candidates in dot_heads.items():
        for head in _dot_heads(candidates):
            head['dot'] = True
            dot_sources.setdefault(id(head), []).append(source)
    for head in heads:
        local = head.get('local_signs', [])
        if len(local) == 1 and local[0].get('paired_head', head['x0']) > head['x0']:
            # Finale can put a stemless ison on either side of a melody head at the same pitch.
            target = next((h for h in heads if h['staff'] == head['staff'] and h['place'] == head['place']
                           and h['x0'] == local[0]['paired_head'] and 0 < h['x0'] - head['x0'] <= 2 * head['gap']
                           and not h.get('local_signs') and (
                               (head['hollow'] and not head['stems'] and h['stems']) or
                               (h['hollow'] and not h['stems'] and head['stems']))), None)
            if target is not None:
                target['local_signs'] = head.pop('local_signs')
                if head['stems']:
                    # The melody takes the pitch of the shared sign. Print the sign only on the paired head.
                    head['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[local[0]['kind']]
                    head['shared_sign'] = True
        elif len(local) == 2 and all('paired_head' in s for s in local):
            positions = {s['paired_head'] for s in local}
            # Finale draws the upper voice first. The two heads can coincide but have different pitches.
            if positions == {head['x0']} and local[0]['kind'] != local[1]['kind'] \
                    and {s['direction'] for s in head['stems']} == {'up', 'down'}:
                head['voice_signs'] = sorted(local, key=lambda s: s.get('paired_order', 0))
                continue
            pairs = [h for h in heads if h['staff'] == head['staff'] and h['place'] == head['place']
                     and h['x0'] in positions]
            if len(pairs) == 2 and head in pairs and all(h is head or not h.get('local_signs') for h in pairs):
                for h in pairs:
                    h['local_signs'] = [s for s in local if s['paired_head'] == h['x0']]
    for head in heads:
        if head.get('local_signs') and 'voice_signs' not in head:
            head['local_signs'].sort(key=lambda s: s['x'], reverse=True)
            sign = head['local_signs'][0]
            head['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
            if sign.get('accidental'):
                head['accidental'] = sign['accidental']
            # Finale can print an arrow directly over an accidental in parentheses.
            if any(s.get('parentheses') and s['kind'] == sign['kind'] for s in head['local_signs']):
                head['parentheses'] = True
    # Separate small flagged/beamed grace notes (acciaccaturas) before ties, lyric placement, and rhythmic column building.
    grace_heads: list[dict] = []
    releases = _release_graces(heads, bars, staff_norm_sz, other_marks or ())
    for cue in _encore_pitch_cues(heads, signs, bars):
        cue['pitch_cue'] = True
    kept_heads: list[dict] = []
    for head in heads:
        norm_sz = staff_norm_sz.get(head['staff'], 4.0 * head['gap'])
        if (head.get('pitch_cue') or (
                not head['hollow'] and not head['whole'] and head['small'] <= 0.72 * norm_sz
                and (id(head) in releases or any(t >= 1 for t in head['tails'].values())))):
            grace_heads.append(head)
        else:
            kept_heads.append(head)
    heads = kept_heads
    _ties(staves, heads, shapes)
    _mordent_ties(heads, shapes, other_marks or ())
    words = _triplets(heads, words, signs, shapes)
    width = max(staff['number'] for staff in staves) + 1
    if width >= 3:
        _choir_clefs(staves, clefs, words, width, opening_layout)
    if wedges:
        from .scan_modifiers import hairpin_words

        hairpin_words(words, wedges, staves)
    text_dynamics, words = vector_dynamics.text_marks(words)
    dynamic_marks = vector_dynamics.glyphs(signs) + text_dynamics + (wedges or [])
    words = vector_dynamics.level_words(words, dynamic_marks)
    for staff in staves:
        # Use the printed double bars to locate refrain cues before lyric assignment.
        staff['barlines'] = bars[staff['index']]
        if repeats[staff['index']]:
            staff['repeat_edges'] = sorted(repeats[staff['index']])
    heading_words = words
    directions = expression.vector(words, staves, text_dynamics, page_size=page_size)
    if options := _pitch_options(words, signs, staves[0]):
        directions.append(options)
    if footnote := _pitch_footnote(words, signs, staves):
        optional_sharp = footnote.pop('optional_sharp')
        directions.append(footnote)
    directions.extend(vector_marks.text_breaths(words, staves))
    words = expression.without_markings(words, directions)
    staff_bars: dict[int, list[dict]] = {}
    # On 1-staff chant pages, words that act as Ison drone marks over a lower staff belong to that staff's Ison
    # rather than as a second verse of lyrics under the staff above.
    ison_word_ids: set[int] = set()
    if width == 1 and LETTERS:
        words = _join_ison_signs(words)
        used = {id(s) for h in heads + grace_heads for s in h.get('local_signs', ())}
        ison_signs = [s for s in signs if s['kind'] in ('sharp', 'flat', 'natural') and not s.get('in_key')
                      and not s.get('parentheses') and id(s) not in used]
        for staff in staves:
            gap = staff['gap']
            clef = clefs[staff['index']] if clefs[staff['index']] in ('G', 'G8vb', 'F', 'C') else 'G'
            if not any(head['staff'] == staff['index'] for head in heads):
                continue
            for word in words:
                mark = letter_mark(word['text'], (word['x0'] + word['x1']) / 2, clef)
                if mark is None or not staff['x0'] - gap <= mark['x'] <= staff['x1'] \
                        or not -LETTERS[1] * gap <= staff['top'] - word['bottom'] <= LETTERS[0] * gap:
                    continue
                # Italic instructions such as "(soft chromatic)" can flank a bold ison cue.
                font = (word.get('fontname') or '').lower()
                signed_cue = 'sign' in mark['head'] and 'bold' in font and 'italic' not in font
                if any((has_lyric_letters(other['text']) or any(ch in _HYPHENS for ch in other['text']))
                       and letter_mark(other['text'], 0, clef) is None
                       and not (signed_cue and 'italic' in (other.get('fontname') or '').lower())
                       and abs(other['top'] + other['bottom'] - word['top'] - word['bottom']) <= gap
                       and other['x0'] - word['x1'] <= LETTERS[2] * gap and word['x0'] - other['x1'] <= LETTERS[2] * gap for other in words):
                    continue      # a syllable of the words ("A - men")
                ison_word_ids.add(id(word))
    _words(staves, heads, [w for w in words if id(w) not in ison_word_ids] if ison_word_ids else words)
    parts = [[] for _ in range(width + 1)]      # the last part is the ison of a chant page, where there is one
    rests = {}
    holds = {}
    for symbol in other_marks or ():
        if symbol['mark'] == 'fermata':
            owner = dynamics._staff(staves, symbol)
            if owner:
                holds.setdefault(owner[0], []).append(symbol['x'])
    held_rests = {}
    centered = {}
    printed_rests = {}
    whole_rests = {}
    voice_wholes = {}
    low_halves = []
    whole_entries = []
    dotted_halves = {}
    dotted_bars = []
    dots = [s for s in signs if s['kind'] == 'dot']
    offsets = {}
    for sign in signs:
        if sign['kind'].startswith('rest'):
            x = sign['x'] + sign['wide'] / 2
            length = Fraction(sign['kind'].split()[1])
            for staff in staves:
                # The engraver can move a half rest to the second ledger line to clear a whole note.
                offset = (sign['y'] - staff['middle']) / staff['gap']
                outer = (width >= 2 and length == 2 and 3.1 < abs(offset) <= 4.1
                         and any(h['staff'] == staff['index'] and h.get('whole')
                                 and abs(h['cx'] - x) < 0.75 * staff['gap'] for h in heads))
                if width >= 2 and length == 2 and 3.1 < offset < 3.8 and staff['x0'] <= x <= staff['x1']:
                    low_halves.append((staff['index'], x, staff['gap']))
                if width >= 2 and length <= 1 and 3.1 < abs(offset) <= 4.6:
                    outer = any(h['staff'] == staff['index'] and (h['hollow'] or h.get('dot'))
                                and abs(h['cx'] - x) < 1.5 * staff['gap'] for h in heads)
                if width >= 2 and length == Fraction(1, 2) and abs(offset + 3.5) < .15:
                    # An eighth rest can sit above a quarter on the top line.
                    outer = outer or any(h['staff'] == staff['index'] and not h['hollow']
                                         and abs(h['cx'] - x) < .25 * staff['gap']
                                         and abs(h['cy'] - staff['top']) < .15 * staff['gap']
                                         and h['tails'] == {'down': 0} for h in heads)
                if (abs(offset) <= 3.1 or outer) and staff['x0'] <= sign['x'] <= staff['x1']:
                    index = staff['index']
                    rests.setdefault(index, []).append(x)
                    if length < 4:
                        printed_rests.setdefault(index, {})[x] = length
                    if (length == 2 and any(0.65 < (dot['x'] - x) / staff['gap'] < 1.5
                                            and abs(dot['y'] - sign['y']) < 0.7 * staff['gap'] for dot in dots)):
                        dotted_halves.setdefault(index, {})[x] = offset
                    # A whole rest can delay an entry by four quarters or fill a silent bar.
                    # A quarter rest can sit above the staff when an ison is on the lower ledger line.
                    over_ison = (width == 1 and length == 1 and abs(offset + 3) < .2
                                 and any(h['staff'] == index and h.get('whole')
                                         and abs(h['cx'] - x) < .5 * staff['gap']
                                         and abs(h['cy'] - staff['middle'] - 3 * staff['gap']) < .2 * staff['gap']
                                         for h in heads))
                    if length < 4 and (abs(offset) < 0.55 or over_ison):
                        centered.setdefault(index, {})[x] = length
                    elif length == 4 and abs(offset) <= 1.1:
                        whole_rests.setdefault(index, []).append(x)
                        if width >= 2 and abs(offset) < 0.55:
                            whole_entries.append((index, x, staff['gap']))
                    elif width >= 2 and length == 4 and abs(offset) >= 1.49:
                        voice_wholes.setdefault(index, []).append((x, 1 if offset < 0 else 2))
                    elif width >= 2 and length < 4 and abs(offset) >= 1.49:
                        columns = offsets.setdefault(staff['system'], {}).setdefault(index, {})
                        columns.setdefault((x, length), set()).add(1 if offset < 0 else 2)
                    if any(abs(x - hx) <= staff['gap'] for hx in holds.get(index, ())):
                        held_rests.setdefault(index, {})[x] = length
    for index, x, gap in whole_entries:
        xs = [head['cx'] for head in heads if head['staff'] == index]
        if _whole_entry(x, xs, rests[index], bars[index], gap):
            centered.setdefault(index, {})[x] = Fraction(4)
    # A whole rest in the silent voice leaves the shorter rest for the singers.
    voice_leading = {}
    for index, x, gap in low_halves:
        if _below_whole_rest(x, gap, bars[index], voice_wholes.get(index, ())):
            voice_leading.setdefault(index, {})[x] = Fraction(2)
    for system in offsets.values():
        for index, columns in system.items():
            for rx, voice in voice_wholes.get(index, ()):
                for (x, size), voices in columns.items():
                    if voices == {3 - voice} and not any(min(x, rx) < edge < max(x, rx) for edge in bars[index]):
                        voice_leading.setdefault(index, {})[x] = size
    for index, shared in _shared_rests(staves, centered).items():
        held_rests.setdefault(index, {}).update(shared)
    notes = []
    note_pairs: list[tuple[dict, dict]] = []
    second_ison = {}
    holding = {}        # the ison mark that holds, from one line of a chant page to the next
    has_ison = width == 1 or any('scan' in st and len(st['scan']['parts']) == 2 for st in staves)
    sys_ids = sorted({staff['system'] for staff in staves})
    clef_votes = [Counter() for _ in range(width)]
    for sys_id in sys_ids:
        sys_st = [s for s in staves if s['system'] == sys_id]
        if len(sys_st) == width:
            for slot, s in enumerate(sys_st):
                c = clefs[s['index']]
                if c in ('G', 'G8vb', 'F', 'C'):
                    clef_votes[slot][c] += 1
    ref_clefs: list[str | None] = [v.most_common(1)[0][0] if v else None for v in clef_votes]

    for sys_id in sys_ids:
        sys_st = [s for s in staves if s['system'] == sys_id]
        sys_clefs = [clefs[s['index']] if clefs[s['index']] in ('G', 'G8vb', 'F', 'C') else 'G' for s in sys_st]
        src_to_dst = _align_system_staves(sys_clefs, width, ref_clefs) if width >= 2 else {0: 0}
        slot_bars: dict[int, list[dict]] = {}
        ison_bars: list[dict] = []

        for src_idx, staff in enumerate(sys_st):
            dst_slot = src_to_dst[src_idx]
            staff['number'] = dst_slot
            index, gap = staff['index'], staff['gap']
            if scan := staff.get('scan'):
                if width == 1 and index and parts[0]:
                    from .mixed_staves import continue_ison
                    indent = staff['x0'] - staves[index - 1]['x0']
                    continue_ison(scan, holding, gap, parts[0][-1], indent)
                slot_bars[dst_slot] = staff_bars[index] = scan['parts'][0]
                if len(scan['parts']) == 2:
                    ison_bars = scan['parts'][1]
                for bar in slot_bars[dst_slot] + ison_bars:
                    bar['system'] = sys_id
                    for grace in bar.get('graces', ()):
                        grace['staff'] = index
                bars[index] = scan['bars']
                for pn, note in scan['pairs']:
                    note['staff'] = index
                    notes.append(note)
                    note_pairs.append((pn, note))
                continue
            own = [head for head in heads if head['staff'] == index]
            clef = sys_clefs[src_idx]
            halves = []
            if width >= 2:
                # A half rest can fill a short measure when the other staff starts on the same beat.
                peers = {s['index'] for s in sys_st if s is not staff and bars[s['index']] == bars[index]}
                for x, length in centered.get(index, {}).items():
                    if length == 2 and (x in dotted_halves.get(index, {}) or any(
                            h['staff'] in peers and abs(h['cx'] - x) < 0.75 * gap for h in heads)):
                        halves.append(x)
            # A single tacet staff can have one whole rest per measure without any barlines.
            tacet = width == 1 and not own and not printed_rests.get(index)
            silent = [] if tacet else _measure_rests(whole_rests.get(index, []), own, bars[index], halves)
            plan = staff_columns(staff, own, bars[index], gap, rests=silent)
            for measure in plan:
                if width == 1:
                    _split_short_beams(measure, shapes, gap, stems)
                else:
                    _inner_eighths(measure, shapes, gap, stems)
                _recited_halves(measure, gap)
            _shared_dot(plan, dot_sources)
            _displaced_wholes(plan, gap)
            if width > 1:
                vector_voices.align(plan, gap)
            if any('voice_signs' in h for h in own):
                for event in (e for bar in plan for column in bar for e in column):
                    head = event['head']
                    if 'voice_signs' in head:
                        sign = head['voice_signs'][event['voice'] - 1]
                        event['head'] = dict(head, local_signs=[sign],
                                             sign={'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']])
                        for field in ('accidental', 'parentheses'):
                            if field in sign:
                                event['head'][field] = sign[field]

            def key_at(x: float) -> int:
                return next((key for edge, key in reversed(changes[index]) if edge < x), keys[index])

            measure_keys = [key_at(bar[0][0]['x']) if bar else keys[index] for bar in plan]
            marks = _drones(plan, rests.get(index, []), gap, edges=bars[index]) if width == 1 else []
            cues = [cue for cue in diamonds if cue['staff'] == index] if width == 1 and plan else []
            if (width >= 2 and plan and all(len(col) == 1 for bar in plan for col in bar)
                    and not (index in voice_wholes and index in dotted_halves)
                    and not any(abs(rx - col[0]['x']) <= 0.8 * gap for rx in rests.get(index, ())
                                for bar in plan for col in bar if not col[0].get('rest'))):
                # On a purely monophonic staff, stems flip up and down by pitch height while whole notes have
                # no stem: keep the single melodic/bass line in voice 1 so intra-staff ties are never split.
                for bar in plan:
                    for col in bar:
                        col[0]['voice'] = 1
            elif width >= 2 and plan and not rests.get(index):
                # A single line of chords can have downward stems throughout the staff.
                events = [e for bar in plan for col in bar for e in col]
                if all(e['voice'] == 2 for e in events):
                    for event in events:
                        event['voice'] = 1
            if width > 1 and any(len(col) > 1 for bar in plan for col in bar):
                # A single voice can continue with chords and change the stem direction.
                single = [_single_rhythm(bar, rests.get(index, ()), gap, bars[index]) for bar in plan]
                if not rests.get(index) and _whole_chord_in_line(plan, single):
                    single = [True] * len(plan)
                for bar, shared in zip(plan, single):
                    if shared and (width >= 3 or all(single)):
                        for col in bar:
                            for event in col:
                                event['voice'] = 1
                if not (rests.get(index) or whole_rests.get(index) or printed_rests.get(index)):
                    vector_voices.opening_melody(plan, gap)
            if width == 1 and LETTERS and plan:
                # The ison as a letter over the staff: the name of its note, or "Un." where it sings with the melody.
                for word in words:
                    if id(word) not in ison_word_ids:
                        continue
                    mark = _ison_pitch(word, clef, ison_signs, plan[0])
                    if mark is None or not staff['x0'] - gap <= mark['x'] <= staff['x1'] \
                            or not -LETTERS[1] * gap <= staff['top'] - word['bottom'] <= LETTERS[0] * gap:
                        continue
                    mark['head']['ison_y'] = float((word['top'] + word['bottom']) / 2)
                    cues.append(mark)
            for cue in cues:
                target = _ison_bar(cue, plan, bars[index], gap)
                marks[target].append(cue)
            if sys_id in offsets:
                peers = [centered[s['index']] for s in sys_st if s is not staff and s['index'] in centered]
                _add_voice_rests(plan, bars[index], index, gap, offsets[sys_id], peers, centered.get(index))
            if width > 1 and index in centered:
                _centered_entry(plan, centered[index], gap)
            if width > 1 and index in printed_rests:
                for column_bar in plan:
                    _rest_during_hold(column_bar, printed_rests[index], gap)
            # Identify the ison and the vocal parts before removing a second copy of the same unison.
            for measure in plan:
                for column in measure:
                    _shared_stem_heads(column)
            melody = build_staff(staff, [], bars[index], clef, keys[index], gap, plan, measure_keys=measure_keys)
            opening = []
            if len(sys_st) > 1 and melody and melody[0]:
                opening = _silent_opening(staff, sys_st, bars, heads, min(n['x'] for n in melody[0]))
                melody[:0] = [[] for _ in opening]
                measure_keys[:0] = [key_at(edge) for edge in opening]
            built_slot: list[dict] = []
            if not melody and rests.get(index):
                for rest_x in sorted(set(rests[index])):
                    built_slot.append({
                        'notes': [],
                        'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1, 'x': rest_x}],
                        'clef': clef,
                        'key': key_at(rest_x),
                        'system': sys_id,
                    })
            pauses_by_bar = [_melody_rests(bar, bars[index], held_rests.get(index, {}),
                                           centered.get(index, {}) if len(sys_st) == 1 else {}, gap) for bar in melody]

            def cue_pitch(event):
                return build_staff(staff, [], [], clef, key_at(event['x']), gap, [[[dict(event, voice=1)]]])[0][0]

            ison = held(melody, marks, cue_pitch, gap, holding) if width == 1 else []
            if width == 1 and (second_ison or any('second_ison' in m for row in marks for m in row)):
                # Two simultaneous isons can hold different pitches until the next cue.
                cues = [[dict(m.get('second_ison', {'stop_ison': True}), x=m['x']) for m in row] for row in marks]
                harmony = held(melody, cues, cue_pitch, gap, second_ison)
                for bar, extra in zip(ison, harmony, strict=True):
                    bar.extend(extra)
                    bar.sort(key=lambda n: n['onset'])
            for number, bar in enumerate(melody):
                pauses = pauses_by_bar[number]
                if number < len(opening):
                    # A tempo can start on a printed rest before any notes on this staff.
                    left = opening[number - 1] if number else staff['x0']
                    onset = Fraction(0)
                    for x, length in sorted(centered.get(index, {}).items()):
                        if left < x < opening[number]:
                            pauses.append(dict(x=x, voice=1, onset=onset, length=length))
                            onset += length
                if any(n.get('rest') for n in bar):
                    pauses.extend(n for n in bar if n.get('rest'))
                    bar = [n for n in bar if not n.get('rest')]
                built_slot.append({'notes': bar, 'clef': clef, 'key': measure_keys[number], 'system': sys_id})
                if pauses:
                    built_slot[-1]['rests'] = pauses
                for note in bar:
                    head = note.pop('head')
                    if head.get('shared_sign'):
                        note.pop('accidental', None)
                    if head.get('lyrics_all') and note['voice'] == min(other['voice'] for other in bar if other['x'] == note['x']):
                        note['lyrics'] = head['lyrics_all']
                        if head.get('lyric'):
                            note['lyric'] = head['lyric']
                    notes.append(dict(note, staff=index, bar=number, onset=float(note['onset']), length=float(note['length']),
                                      ison=False, **_accidental_position(head, note['voice'])))
                    note_pairs.append((note, notes[-1]))
            for g in (gh for gh in grace_heads if gh['staff'] == index):
                nearby = [
                    (number, note) for number, b_entry in enumerate(built_slot)
                    for note in b_entry.get('notes', ())
                    if not note.get('rest') and not any(
                        min(note['x'], g['cx']) < edge < max(note['x'], g['cx']) for edge in bars[index])
                ]
                if not nearby:
                    continue
                # A small note before a repeat can end the phrase. Keep the note on its side of the barline.
                number, note = min(nearby, key=lambda item: (item[1]['x'] < g['cx'],
                                                             abs(item[1]['x'] - g['cx']), -item[1]['midi']))
                after = note['x'] < g['cx']
                gn = build_staff(
                    staff, [], [], clef, measure_keys[number], gap,
                    [[[{'head': g, 'x': g['cx'], 'place': g['place'], 'voice': 1, 'length': Fraction(1, 2)}]]],
                )[0][0]
                if g.get('sign') is None:
                    prev_same = [
                        n0 for n0 in built_slot[number].get('notes', ())
                        if not n0.get('rest') and n0['x'] < g['cx'] and n0.get('place') == g['place']
                    ]
                    if prev_same:
                        p_alt = int(prev_same[-1]['alter'])
                        if p_alt != int(gn['alter']):
                            gn['midi'] += p_alt - int(gn['alter'])
                            gn['alter'] = p_alt
                built_slot[number].setdefault('graces', []).append({
                    'onset': note['onset'] + (note['length'] if after else 0), 'voice': note['voice'],
                    **({'after': True} if after else {}),
                    'step': gn['step'], 'alter': gn['alter'], 'octave': gn['octave'], 'midi': gn['midi'],
                    'staff': index, 'bar': number, 'place': g['place'], 'x': float(g['cx']), 'y': float(g['cy']),
                    **_accidental_position(g, note['voice']),
                    **({'pitch_cue': True} if g.get('pitch_cue') else {}),
                    **({'accidental': gn['accidental']} if 'accidental' in gn else {}),
                    **({'parentheses': True} if g.get('parentheses') else {}),
                })
            for edge, points in staff.get('key_cancellations', {}).items():
                # The opening key starts in the first measure, even when it starts with a rest.
                target = 0 if edge is None else next((j for j, row in enumerate(plan)
                                                       if row and row[0][0]['x'] > edge), None)
                if target is not None and target < len(built_slot):
                    built_slot[target]['key_cancel'] = points
            for edge in staff.get('key_repeats', ()):
                target = next((j for j, row in enumerate(plan) if row and row[0][0]['x'] > edge), None)
                if target is not None and target < len(built_slot):
                    built_slot[target]['key_repeat'] = True
            if built_slot and staff.get('courtesy_key'):
                built_slot[-1]['courtesy_key'] = staff['courtesy_key']
            vector_repeats.attach(built_slot, repeats[index], staff.get('short_styles'))
            slot_bars[dst_slot] = built_slot
            staff_bars[index] = built_slot
            if staff.get('key_accidentals'):
                for entry in built_slot:
                    entry['key_accidentals'] = staff['key_accidentals'].copy()
            if width == 1:
                for number, bar in enumerate(ison):
                    ison_bars.append({'notes': bar, 'clef': clef, 'key': measure_keys[number], 'system': sys_id})
                    if built_slot[number].get('key_repeat'):
                        ison_bars[-1]['key_repeat'] = True
                    if built_slot[number].get('courtesy_key'):
                        ison_bars[-1]['courtesy_key'] = dict(built_slot[number]['courtesy_key'])
                    if built_slot[number].get('key_cancel'):
                        ison_bars[-1]['key_cancel'] = list(built_slot[number]['key_cancel'])
                    if staff.get('key_accidentals'):
                        ison_bars[-1]['key_accidentals'] = staff['key_accidentals'].copy()
                    for note in bar:
                        head = note.pop('head', {})
                        if 'ison_y' in head and (not note.get('tie_stop') or 'accidental' in note):
                            # The cue is above the staff, separate from the inferred pitch of the ison.
                            note.update(ison_x=float(head['cx']), ison_y=head['ison_y'])
                        notes.append(dict(note, staff=index, bar=number, onset=float(note['onset']), length=float(note['length']),
                                          ison=True, **(_accidental_position(head, note['voice']) if 'accidental' in note else {})))
                        note_pairs.append((note, notes[-1]))

        sys_nbars = max((len(bs) for bs in slot_bars.values()), default=0)
        if sys_nbars == 0:
            continue
        sys_key = Counter(keys[s['index']] for s in sys_st).most_common(1)[0][0]
        uniform_active = len(slot_bars) >= 2 and len({len(bs) for bs in slot_bars.values()}) == 1
        for bi in range(sys_nbars):
            if uniform_active and printed_rests:
                _paired_pauses([(s, slot_bars[s['number']][bi], bars[s['index']]) for s in sys_st],
                               centered, printed_rests, voice_leading)
            active_durs = []
            measure_rests = []
            for bs in slot_bars.values():
                if bi < len(bs):
                    pauses = bs[bi].get('rests', ())
                    if not bs[bi]['notes'] and len(pauses) == 1 and pauses[0]['length'] == 4:
                        measure_rests.append(pauses[0])
                        continue
                    d = max(
                        (Fraction(ev['onset']) + Fraction(ev['length'])
                         for ev in (*bs[bi].get('notes', ()), *bs[bi].get('rests', ()))),
                        default=Fraction(0),
                    )
                    if d > 0:
                        active_durs.append(d)
            ref_dur = max(active_durs) if active_durs else Fraction(4)
            for rest in measure_rests:
                rest['length'] = ref_dur
            if uniform_active and ref_dur == 3 and dotted_halves:
                for staff in sys_st:
                    dotted = dotted_halves.get(staff['index'])
                    measures = slot_bars.get(staff['number'], ())
                    if dotted and bi < len(measures):
                        dotted_bars.append((measures[bi], staff, dotted))
            for slot in range(width):
                if slot in slot_bars and bi < len(slot_bars[slot]):
                    b_entry = slot_bars[slot][bi]
                    if not b_entry['notes'] and not b_entry.get('rests'):
                        b_entry['pad_length'] = ref_dur
                    elif uniform_active and ref_dur <= Fraction(24):
                        d_cur = max(
                            (Fraction(ev['onset']) + Fraction(ev['length'])
                             for ev in (*b_entry.get('notes', ()), *b_entry.get('rests', ()))),
                            default=Fraction(0),
                        )
                        if d_cur == 0:
                            b_entry['pad_length'] = ref_dur
                        elif d_cur < ref_dur:
                            staff = next(s for s in sys_st if s['number'] == slot)
                            index = staff['index']
                            peers = [bs[bi] for other, bs in slot_bars.items() if other != slot]
                            starts = [n['x'] for peer in peers for n in (*peer['notes'], *peer.get('rests', ()))
                                      if n['onset'] == 0]
                            missing = ref_dur - d_cur
                            pauses = centered.get(index, {})
                            leading = pauses
                            if index in voice_leading and len({n['voice'] for n in b_entry['notes']}) == 1:
                                leading = {**pauses, **voice_leading[index]}
                            if not (_dotted_entry(b_entry, ref_dur, missing, dotted_halves.get(index),
                                                  voice_wholes.get(index), bars[index], staff['gap'], starts)
                                    or _leading_rest(b_entry, missing, leading, bars[index], staff['gap'], starts)
                                    or _entry_rests(b_entry, missing, leading, bars[index], staff['gap'], peers)
                                    or _phrase_rest(b_entry, missing, leading, bars[index], staff['gap'], peers)):
                                b_entry['pad_to'] = ref_dur
                    parts[slot].append(b_entry)
                else:
                    pad_clef = parts[slot][-1]['clef'] if parts[slot] else (ref_clefs[slot] or 'G')
                    pad_key = parts[slot][-1]['key'] if parts[slot] else sys_key
                    parts[slot].append({
                        'notes': [], 'clef': pad_clef, 'key': pad_key, 'system': sys_id, 'pad_length': ref_dur,
                    })
            if has_ison:
                if bi < len(ison_bars):
                    drone = ison_bars[bi]
                    if drone.get('courtesy_key') and not drone['notes'] and not drone.get('rests'):
                        # Position the preview after the full measure of silence.
                        drone['pad_length'] = ref_dur
                    parts[width].append(drone)
                else:
                    pad_clef = parts[width][-1]['clef'] if parts[width] else sys_clefs[0]
                    parts[width].append({
                        'notes': [], 'clef': pad_clef, 'key': sys_key, 'system': sys_id, 'pad_length': ref_dur,
                    })

            # The printed repeat applies to the entire system, including the inferred ison.
            vector_repeats.share([part[-1] for part in parts if part])

    for slot in range(width):
        _reconcile_part_ties(parts[slot])
    for pn, rn in note_pairs:
        rn['onset'] = float(pn['onset'])
        rn['tie_start'] = pn.get('tie_start', False)
        rn['tie_stop'] = pn.get('tie_stop', False)
    names = {width: 'Ison'}
    if not any(bar['notes'] for bar in parts[width]):
        parts.pop()
        names = {}
    key = Counter(keys).most_common(1)[0][0] if keys else 0
    unmapped_rows = _detect_unmapped_lyric_rows(staves, heads, unmapped_chars or [])
    ocr_target_staves: list[int] = []
    for s_idx in sorted(unmapped_rows):
        own_h = sorted((h for h in heads if h['staff'] == s_idx), key=lambda h: h['cx'])
        if not own_h:
            continue
        gap_s = float(staves[s_idx]['gap'])
        cols_s: list[list[dict]] = []
        for h in own_h:
            if cols_s and h['cx'] - cols_s[-1][0]['cx'] <= 0.75 * gap_s:
                cols_s[-1].append(h)
            else:
                cols_s.append([h])
        lyric_cols = sum(1 for col in cols_s if any(h.get('lyrics_all') or h.get('lyric') for h in col))
        if lyric_cols < 0.35 * len(cols_s):
            ocr_target_staves.append(s_idx)
    for staff in staves:
        staff['barlines'] = bars[staff['index']]
        staff['rest_x'] = rests.get(staff['index'], ())
    vector_endings.attach(parts, staves, heading_words, endings or [])
    dynamics.link_repeats(dynamic_marks, directions)
    timed_marks = dynamics.attach(staves, staff_bars, dynamic_marks)
    markings.align_headings(staves, staff_bars, directions, heading_words)
    printed_marks = markings.attach(staves, staff_bars, directions + (other_marks or []))
    printed_marks.extend(vector_dynamics.level_directions(timed_marks))
    # The scan reader already attached these marks to the notes and bars.
    for staff in staves:
        if scan := staff.get('scan'):
            printed_marks.extend(dict(m, staff=staff['index']) for m in scan['markings'])
            timed_marks.extend(dict(m, staff=staff['index']) for m in scan['dynamics'])
    # A rest in the silent voice must not take the dynamic from a simultaneous note.
    for bar, staff, dotted in dotted_bars:
        _dotted_half_rest(bar, staff, dotted)
    markings.update_notes(note_pairs)
    _editorial_signs(signs, heads + grace_heads, staves, note_pairs, optional_sharp)
    res_out = {
        'dynamics': timed_marks, 'markings': printed_marks,
        'musicxml': musicxml(parts, title, names), 'parts': parts, 'names': names,
        'notes': notes, 'part_notes': [pn for pn, _ in note_pairs],
        'staves': len(staves), 'systems': len({staff['system'] for staff in staves}),
        'key': key, 'clefs': clefs, 'keys': keys, 'heads': heads, 'bars': bars, 'vector': True,
        'vec_staves': [
            {
                'index': int(st['index']),
                'lines': [float(y) for y in st['lines']],
                'x0': float(st['x0']),
                'x1': float(st['x1']),
                'gap': float(st['gap']),
                'system': int(st['system']),
                'number': int(st['number']),
            }
            for st in staves
        ],
        'needs_lyric_ocr': bool(ocr_target_staves),
        'ocr_target_staves': ocr_target_staves,
        'ocr_unmapped_rows': unmapped_rows,
    }
    if page_size is not None:
        res_out['page_size'] = page_size
    return res_out


def _common_beam(stems, shapes, gap):
    """Check all stem tips against the ends and thickness of one beam."""
    left, right = stems[0], stems[-1]
    tolerance = (.15 if len(stems) == 2 else .35) * gap
    for shape in shapes:
        if shape.get('bow') or not shape['points']:
            continue
        points = shape['points']
        if abs(min(points)[0] - left['x']) > tolerance or abs(max(points)[0] - right['x']) > tolerance:
            continue
        for stem in stems:
            span = _at(points, stem['x'])
            if not span or not BEAM_THICK[0] * gap <= span[1] - span[0] <= BEAM_THICK[1] * gap:
                break
            if abs(sum(span) / 2 - stem['end']) > 0.65 * gap:
                break
        else:
            return True
    return False


def _beamed_unisons(column, lines, shapes, gap):
    """Recover both voices when narrow beams put two attacks in one column."""
    first, second = column
    if (first['length'] != 1 or second['length'] != 1 or abs(first['place'] - second['place']) != 1
            or not .2 * gap < second['x'] - first['x'] < .5 * gap
            or any(set(n['head']['tails']) != {'up', 'down'} for n in column)):
        return
    parts = [[], []]
    for voice, up in enumerate((True, False), 1):
        stems = []
        for n in column:
            head = n['head']
            matches = [s for s in lines if abs(s['x'] - head['x1' if up else 'x0']) < .15 * gap
                       and abs(s['bottom' if up else 'top'] - head['cy']) < .24 * gap
                       and 1.5 * gap < s['bottom'] - s['top'] < 5 * gap]
            if len(matches) != 1:
                return
            stem = matches[0]
            stems.append(dict(x=stem['x'], end=stem['top' if up else 'bottom']))
        if stems[1]['x'] - stems[0]['x'] < .2 * gap or not _common_beam(stems, shapes, gap):
            return
        for i, (n, stem) in enumerate(zip(column, stems)):
            parts[i].append(dict(n, voice=voice, length=Fraction(1, 2), stem_x=stem['x']))
    return parts


def _inner_eighths(measure, shapes, gap, lines):
    """Check for short stems between two sustained outer voices."""
    for i in range(len(measure) - 3, -1, -1):
        first, offset, following = measure[i:i + 3]
        if (len(first) != 2 or len(offset) != 1 or len(following) != 1
                or any(e.get('rest') or e['length'] != 1 for e in first + offset + following)):
            continue
        high, middle = sorted(first, key=lambda e: -e['place'])
        low, other = offset[0], following[0]
        if (not high.get('stem_x') or high['stem_x'] < high['x'] or high['voice'] != 1
                or not low.get('stem_x') or low['stem_x'] > low['x'] or low['voice'] != 2
                or not .28 * gap < low['x'] - high['x'] < .6 * gap
                or not 2 * gap < other['x'] - middle['x'] < 4 * gap
                or any(e.get('stem_x') or e['head'].get('hollow') or e['head'].get('voice_signs')
                       or not low['place'] < e['place'] < high['place'] for e in (middle, other))):
            continue
        pair = []
        for note in (middle, other):
            head = note['head']
            stems = [s for s in lines if 1 < (s['bottom'] - s['top']) / gap < 1.5
                     and abs(s['x'] - head['x0']) < .1 * gap and abs(s['top'] - head['cy']) < .22 * gap]
            if len(stems) == 1:
                pair.append(dict(x=stems[0]['x'], end=stems[0]['bottom']))
        if len(pair) == 2 and _common_beam(pair, shapes, gap):
            for note, stem in zip((middle, other), pair):
                note.update(voice=3, length=Fraction(1, 2), stem_x=stem['x'])
            first.extend(measure.pop(i + 1))


def _split_short_beams(measure, shapes, gap, lines=()):
    """Separate two overlapping eighth notes when a short beam connects their stems."""
    for i in range(len(measure) - 1, -1, -1):
        column = measure[i]
        if len(column) != 2 or any(n.get('rest') for n in column):
            continue
        unisons = _beamed_unisons(column, lines, shapes, gap)
        if unisons:
            measure[i:i + 1] = unisons
            continue
        if any(n['length'] != Fraction(1, 2) or len(n['head']['stems']) != 1 for n in column):
            continue
        first, second = column
        if abs(first['place'] - second['place']) != 1 or not .5 * gap <= second['x'] - first['x'] < .9 * gap:
            continue
        left, right = (n['head']['stems'][0] for n in column)
        if (left['direction'] == right['direction'] and right['x'] - left['x'] > .4 * gap
                and _common_beam([left, right], shapes, gap)):
            measure[i:i + 1] = [[first], [second]]


def _triplet_group(stems, shapes, flags, gap):
    """Require one common beam or a separate flag on each stem."""
    if _common_beam(stems, shapes, gap):
        return True
    # Finale draws brackets over three separate eighth notes. The stems can extend past the flags.
    return all(any(sign['kind'] == 'flag ' + stem['direction'] + ' 1'
                   and abs(sign['x'] - stem['x']) <= FLAG_NEAR[0] * gap
                   and abs(sign['y'] - stem['end']) <= FLAG_NEAR[1] * gap for sign in flags)
               for stem in stems)


def _plain_eighth(head, direction):
    return (direction not in head.get('triplet', ()) and not head['hollow']
            and not head.get('dot') and head['tails'].get(direction) == 1)


def _triplets(heads, words, signs, shapes):
    """Use the printed 3 and the stem direction to limit each triplet to one voice."""
    numbers = [w for w in words if w['text'] == '3']
    # Encore prints the number above the baseline of its music font.
    numbers.extend(dict(x0=s['x'], x1=s['x'] + s['wide'], top=s['y'] - .3 * s['size'], bottom=s['y'])
                   for s in signs if s['kind'] == 'triplet number')
    if not numbers:
        return words
    flags = [s for s in signs if s['kind'].startswith('flag ')]
    groups = {}
    for head in heads:
        for stem in head['stems']:
            direction = stem['direction']
            group = groups.setdefault((head['staff'], direction), {})
            group.setdefault(stem['x'], (stem, []))[1].append(head)
    used = set()
    paired = []
    for (staff, direction), group in groups.items():
        side = -1 if direction == 'up' else 1
        columns = sorted(group.values(), key=lambda col: col[0]['x'])
        for i in range(len(columns) - 2):
            triplet = columns[i:i + 3]
            notes = [h for _, chord in triplet for h in chord]
            if not all(_plain_eighth(h, direction) for h in notes):
                continue
            stems = [stem for stem, _ in triplet]
            left, middle, right = stems
            gap = notes[0]['gap']
            center = (left['x'] + right['x']) / 2
            opposite = 'down' if direction == 'up' else 'up'
            shared = all(_plain_eighth(h, opposite) for h in notes)
            reach = (2.65 if shared else 2.2) * gap
            if abs(middle['x'] - center) > gap:
                continue
            for word in numbers:
                if id(word) in used:
                    continue
                x, y = (word['x0'] + word['x1']) / 2, (word['top'] + word['bottom']) / 2
                if abs(x - center) > 0.85 * gap or not 0.45 * gap <= side * (y - middle['end']) <= reach:
                    continue
                if not _triplet_group(stems, shapes, flags, gap):
                    continue
                for head in notes:
                    head.setdefault('triplet', []).append(direction)
                used.add(id(word))
                if (staff, opposite) in groups:
                    paired.append((groups[staff, opposite], opposite, triplet, x, y, gap))
                break
    # Some engravers place both numbers over the upper beam. Require three aligned notes in the other voice.
    for group, direction, triplet, x, y, gap in paired:
        other = next((w for w in numbers if id(w) not in used
                      and abs((w['x0'] + w['x1']) / 2 - x) < 0.5 * gap
                      and abs((w['top'] + w['bottom']) / 2 - y) < 1.8 * gap), None)
        centers = [chord[0]['cx'] for _, chord in triplet]
        columns = [col for col in group.values() if centers[0] - 0.4 * gap < col[1][0]['cx'] < centers[2] + 0.4 * gap]
        columns.sort(key=lambda col: col[0]['x'])
        if len(columns) != 3 or any(abs(chord[0]['cx'] - cx) > 0.4 * gap for (_, chord), cx in zip(columns, centers)):
            continue
        notes = [h for _, chord in columns for h in chord]
        # One number can cover both beams when all three attacks share the same heads.
        if other is None and {id(h) for h in notes} != {id(h) for _, chord in triplet for h in chord}:
            continue
        if not all(_plain_eighth(h, direction) for h in notes):
            continue
        if _triplet_group([s for s, _ in columns], shapes, flags, gap):
            for head in notes:
                head.setdefault('triplet', []).append(direction)
            if other is not None:
                used.add(id(other))
    return [w for w in words if id(w) not in used]


def _split_tie(left, right, shapes, gap):
    """Some PDF writers draw each half of a tie as a separate curve."""
    joins = set()
    ends = set()
    for shape in shapes:
        if not shape.get('bow') or len(shape['points']) != 2:
            continue
        a, b = sorted(shape['points'])
        for head, end, join, found in ((left, a, b, joins), (right, b, a, ends)):
            if abs(end[0] - head['cx']) > 0.45 * gap:
                continue
            offset = end[1] - head['cy']
            rise = join[1] - end[1]
            if 0.3 * gap < abs(offset) < 1.3 * gap and 0.2 * gap < abs(rise) < gap and rise * offset > 0:
                found.add((join, end[1]))
    return any(abs(a[0] - b[0]) + abs(a[1] - b[1]) < 0.05 * gap and abs(y - z) < 0.2 * gap
               for a, y in joins for b, z in ends)


def _mordent_ties(heads, shapes, marks):
    """Attach a mordent at the center of a tie to the first note."""
    for mark in marks:
        if mark['mark'] not in ('inverted-mordent', 'mordent') or 'target_x' in mark:
            continue
        x, y = mark['x'], mark['y']
        nearby = [h for h in heads if abs(h['cx'] - x) < 2.2 * h['gap'] and abs(h['cy'] - y) < 7 * h['gap']]
        if len(nearby) != 2:
            continue
        left, right = sorted(nearby, key=lambda h: h['cx'])
        gap = left['gap']
        if left['staff'] != right['staff'] or left['place'] != right['place'] or right.get('sign') is not None:
            continue
        if min(x - left['cx'], right['cx'] - x) < 0.65 * gap:
            continue
        if [s['direction'] for s in left['stems']] != [s['direction'] for s in right['stems']]:
            continue
        if not (left.get('tie_start') and right.get('tie_stop')):
            if not _split_tie(left, right, shapes, gap):
                continue
            left['tie_start'] = right['tie_stop'] = True
        mark['target_x'] = left['cx']


def _ties(staves: list[dict], heads: list[dict], shapes: list[dict]) -> None:
    """Marks the tied heads: 'tie_start' and 'tie_stop'. A tie is a bow from a head to the next head at the same
    height on its staff; a bow between two heights is a slur. A tie over the end of a line is two bows: one from
    the last note to the end of the staff, one from the start of the next line to its first note."""
    open_ties = {}       # (the staff's place in its system, the head's height) -> a tie runs over the end of the line
    for staff in staves:
        gap = staff['gap']
        own = sorted((head for head in heads if head['staff'] == staff['index']), key=lambda head: head['cx'])
        if not own:
            continue
        carried = {place for (number, place) in open_ties if number == staff['number']}
        open_ties = {key: value for key, value in open_ties.items() if key[0] != staff['number']}
        for shape in shapes:
            if not shape.get('bow'):
                continue
            xs = [point[0] for point in shape['points']]
            ys = [point[1] for point in shape['points']]
            x0, x1, top, bottom = min(xs), max(xs), min(ys), max(ys)
            if not (staff['top'] - 6 * gap <= (top + bottom) / 2 <= staff['bottom'] + 6 * gap) or x1 - x0 < 0.8 * gap:
                continue
            if abs(min(shape['points'])[1] - max(shape['points'])[1]) > TIE_LEVEL * gap:
                continue        # its two ends are at two heights: a slur
            left = [head for head in own if abs(head['cx'] - x0) <= TIE_END * gap and top - TIE_OFF * gap <= head['cy'] <= bottom + TIE_OFF * gap]
            right = [head for head in own if abs(head['cx'] - x1) <= TIE_END * gap and top - TIE_OFF * gap <= head['cy'] <= bottom + TIE_OFF * gap]
            done = False
            for first in left:
                first_dirs = {s['direction'] for s in first.get('stems', ())}
                for second in right:
                    if second is first or second['place'] != first['place'] or second['cx'] <= first['cx']:
                        continue
                    shared_dirs = first_dirs & {s['direction'] for s in second.get('stems', ())}
                    between = [
                        head for head in own
                        if first['cx'] + 0.5 * gap < head['cx'] < second['cx'] - 0.5 * gap
                        and (head['place'] == first['place']
                             or (len(shared_dirs) == 1 and {s['direction'] for s in head.get('stems', ())} == shared_dirs))
                    ]
                    if not between:
                        first['tie_start'] = second['tie_stop'] = True
                        done = True
            if done:
                continue
            last, first = own[-1], own[0]
            if left and not right and x1 > last['x1'] + 0.5 * gap:
                for head in left:
                    if head['cx'] >= last['cx'] - 0.75 * gap:
                        open_ties[(staff['number'], head['place'])] = head
            if right and not left and x0 < first['x0'] - 0.5 * gap:
                for head in right:
                    if head['cx'] <= first['cx'] + 0.75 * gap and head['place'] in carried:
                        head['tie_stop'] = True
                        carried.discard(head['place'])
        # A tie that left the line before and did not arrive here was a slur or the end of a page: nothing is tied.
    # The heads that a tie left over the end of a line are tied when the next line took the tie up.
    _close_open_ties(staves, heads, shapes)


def _close_open_ties(staves: list[dict], heads: list[dict], shapes: list[dict]) -> None:
    """Sets 'tie_start' on the last head of a line where the next line of the same part begins with a tied head."""
    for staff in staves:
        later = [other for other in staves if other['index'] > staff['index'] and other['number'] == staff['number']]
        if not later:
            continue
        own = sorted((head for head in heads if head['staff'] == staff['index']), key=lambda head: head['cx'])
        after = sorted((head for head in heads if head['staff'] == later[0]['index']), key=lambda head: head['cx'])
        if not own or not after:
            continue
        gap = staff['gap']
        for head in own:
            if head['cx'] < own[-1]['cx'] - 0.75 * gap:
                continue
            for other in after:
                if other['cx'] <= after[0]['cx'] + 0.75 * gap and other.get('tie_stop') and other['place'] == head['place'] \
                        and not any(earlier.get('tie_start') and earlier['place'] == other['place'] and earlier['cx'] < other['cx']
                                    for earlier in after):
                    head['tie_start'] = True


def _encore_ison(bare, column, following, gap):
    """A reduced whole note can precede the chant by a rest or share an attack with it."""
    if not all(n['head'].get('encore') and n['head'].get('whole') and not n['head'].get('breve')
               and (n['head'].get('lyric') or '').casefold() in ('', 'ison')
               and n['head']['small'] < 3.2 * gap for n in bare):
        return False
    if len(bare) > 1 and (len(bare) != 2 or abs(bare[0]['place'] - bare[1]['place']) != 7):
        return False
    target = column if len(column) > len(bare) else following
    return any(n['stem_x'] is not None and n['head'].get('small', 0) >= 3.6 * gap for n in target)


def _ison_cue(column: list[dict], following: list[dict], gap: float) -> bool:
    """A label or a small whole note can identify an ison before a unison."""
    if not following or following[0]['stem_x'] is None:
        return False
    note = following[0]
    if len(column) == 2:
        # An octave pair of small whole notes shows the same ison in two registers.
        low, high = sorted(column, key=lambda n: n['place'])
        return (high['place'] == low['place'] + 7 and len(following) == 1
                and all(e['stem_x'] is None and e['head'].get('whole') and not e['head'].get('lyric')
                        and e['head'].get('small', 0) and e['head']['small'] <= 0.8 * note['head']['small']
                        and 0 < note['x'] - e['x'] <= 3.6 * gap for e in column))
    if len(column) != 1:
        return False
    cue = column[0]
    head = cue['head']
    lyric = head.get('lyric') or ''
    # A printed label also identifies a stemless half note or a cue before a wide space.
    if lyric.casefold() == 'ison':
        return note['place'] == cue['place'] or (head.get('whole') and note['x'] - cue['x'] < 5.5 * gap)
    if note['place'] != cue['place']:
        return False
    # A local accidental needs space between the cue and the melody.
    distance = 4.1 if note['head'].get('local_signs') else 3.1
    return (not lyric and head.get('whole') and note['x'] - cue['x'] <= distance * gap
            and head['small'] <= 0.8 * note['head']['small'])


def _offset_half(bar, gap):
    """Align a small lower half note with two quarter notes before a shared attack."""
    for i in range(len(bar) - 4, -1, -1):
        lower, first, second, shared = bar[i:i + 4]
        if (len(lower) != 1 or len(first) != 1 or len(second) != 1
                or {n['voice'] for n in shared} != {1, 2}):
            continue
        held, upper = lower[0], first[0]
        if (held['voice'] != 2 or held.get('length') != 2 or held['stem_x'] is None
                or not held['head'].get('hollow') or held['place'] >= upper['place']
                or not 0 < upper['x'] - held['x'] <= 1.8 * gap
                or not all(n['voice'] == 1 and n.get('length') == 1 and n['stem_x'] is not None
                           and 0 < held['head'].get('small', 0) <= 0.8 * n['head']['small'] for n in first + second)):
            continue
        if not upper['head'].get('lyrics_all') and not upper['head'].get('lyric'):
            for key in ('lyrics', 'lyric', 'lyrics_all'):
                if key in held['head']:
                    upper['head'][key] = held['head'].pop(key)
        first.extend(bar.pop(i))


def _closing_voices(plan, gap):
    """Find two written voices that move from a chord to a final unison."""
    if len(plan) < 3 or len(plan[-2]) != 1 or len(plan[-3]) < 2:
        return None
    chord = plan[-2][0]
    final = [n for col in plan[-1] for n in col]
    if (len(chord) != 2 or len(final) != 2 or chord[0]['place'] == chord[1]['place']
            or final[0]['place'] != final[1]['place'] or abs(final[0]['x'] - final[1]['x']) > 2.4 * gap
            or any(n.get('length') != 4 or not n['head'].get('whole') for n in chord + final)):
        return None
    # Opposite stems in consecutive columns confirm the second voice before the whole notes.
    pairs = []
    for column in reversed(plan[-3]):
        if (len(column) != 2 or {n['voice'] for n in column} != {1, 2}
                or any(n['stem_x'] is None for n in column)):
            break
        pairs.append(column)
    if len(pairs) < 2:
        return None
    final[0]['voice'], final[1]['voice'] = 1, 2
    plan[-1][:] = [final]
    return min(n['x'] for n in pairs[-1])


def _separate_last_sixteenth(bar, gap):
    """Keep the end of a rising beam separate from the next quarter note in a chant melody."""
    for i in range(len(bar) - 1, 0, -1):
        if len(bar[i]) != 2 or len(bar[i - 1]) != 1:
            continue
        previous = bar[i - 1][0]
        first, second = bar[i]
        if (previous.get('length') == first.get('length') == Fraction(1, 4)
                and second.get('length') == 1 and second['place'] > first['place']
                and 1.5 * gap < second['x'] - first['x'] < 2 * gap
                and previous['voice'] == first['voice'] == 1 and second['voice'] == 2
                and first.get('stem_x') is not None and second.get('stem_x') is not None
                and first['stem_x'] < second['stem_x']):
            bar[i:i + 1] = [[first], [second]]


def _recitation_ison(cue, following, gap):
    """Keep a labeled pitch cue out of the melody before a recitation on a breve."""
    head = cue['head']
    if (len(following) != 1 or not head.get('encore') or head.get('breve')
            or not 0 < head.get('small', 0) < 3.2 * gap or (head.get('lyric') or '').casefold() != 'ison'):
        return False
    start = following[0]['head']
    if (not start.get('breve') or start.get('small', 0) < 3.6 * gap
            or not 2 * gap < following[0]['x'] - cue['x'] < 12 * gap):
        return False
    # The words of the recitation can start under the cue on a separate line.
    words = start.get('lyrics_all', ())
    prefixes = {i: text for i, text, _ in head.get('lyrics_all', ()) if text.casefold() != 'ison'}
    if not words or not prefixes.keys() <= {i for i, _, _ in words}:
        return False
    if prefixes:
        start['lyrics_all'] = [(i, f'{prefixes[i]} {text}' if i in prefixes else text, kind)
                               for i, text, kind in words]
    return True


def _verse_ison(cue: dict, following: list[dict], gap: float, rests=()) -> bool:
    """Keep each verse number or choir label with the first syllable after an ison."""
    # A rest leaves more space between the label and the first sung note.
    pause = any(abs(x - cue['x']) < 2.6 * gap for x in rests)
    if not cue['head'].get('breve') and not pause:
        return False
    if (len(following) != 1 or following[0]['stem_x'] is None
            or following[0]['x'] - cue['x'] >= (10 if pause else 3) * gap):
        return False
    numbers = {i: t for i, t, _ in cue['head'].get('lyrics_all', ())}
    head = following[0]['head']
    words = head.get('lyrics_all', ())
    pattern = r'\d+\.|\((?:all|[mw]|men|women)\)' if pause else r'\d+\.'
    if (not numbers or not all(re.fullmatch(pattern, t, re.I) for t in numbers.values())
            or not numbers.keys() <= {i for i, _, _ in words}):
        return False
    head['lyrics_all'] = [(i, f'{numbers[i]} {t}' if i in numbers else t, kind) for i, t, kind in words]
    if 1 in numbers:
        head['lyric'] = head['lyrics_all'][0][1]
    return True


def _chant_with_open_heads(columns):
    """Check for open ison heads on a chant staff with double stems on unisons."""
    paired = False
    for column in columns:
        if len(column) < 2:
            continue
        sung = [n for n in column if n['stem_x'] is not None]
        if not sung:
            if len(column) != 2 or column[0]['place'] != column[1]['place']:
                return False
            continue
        if any(_head_id(n) != _head_id(sung[0]) for n in sung[1:]) or len(column) - len(sung) > 1:
            return False
        for cue in column:
            if cue['stem_x'] is not None:
                continue
            head = cue['head']
            if (not head.get('hollow') or cue['place'] > sung[0]['place']
                    or head.get('lyric') or head.get('lyrics_all')):
                return False
            if not head.get('breve'):
                paired = True
    return paired


def _ison_after_unisons(bar, unisons, gap):
    """Identify the labeled ison pitch that returns after a passage in unison."""
    if len(bar) < 4 or len(bar[0]) != 1 or 1 not in unisons:
        return
    j = 1
    while j in unisons:
        j += 1
    if j + 1 >= len(bar) or len(bar[j]) != 1 or len(bar[j + 1]) != 1:
        return
    legend, cue, next_note = bar[0][0], bar[j][0], bar[j + 1][0]
    if ((legend['head'].get('lyric') or '').casefold() != 'ison'
            or cue['head'].get('lyric') or cue['head'].get('lyrics_all')
            or not all(n.get('stem_x') is None and n['head'].get('encore') and n['head'].get('hollow')
                       and not n['head'].get('whole') and n['head']['small'] < 3.2 * gap for n in (legend, cue))
            or not legend['place'] == cue['place'] == bar[j - 1][0]['place']
            or next_note['stem_x'] is None or not 0 < next_note['x'] - cue['x'] < 4 * gap):
        return
    # The label identifies the pitch. The two printed stems supply the notes before the ison starts.
    bar[0].clear()
    bar[j].clear()
    return [dict(x=bar[1][0]['x'], stop_ison=True), dict(cue, x=next_note['x'])]


def _unison_above_ison(bar, marks, gap):
    """Join a quarter and a half on the same pitch above a breve ison."""
    if len(bar) < 3 or any(len(c) != 1 for c in bar[:3]):
        return
    upper, lower, next_note = (c[0] for c in bar[:3])
    if not any(n.get('head', {}).get('breve') and abs(n['x'] - upper['x']) < gap for n in marks):
        return
    if (upper['voice'] == next_note['voice'] == 1 and lower['voice'] == 2
            and upper['place'] == lower['place'] and upper.get('length') == next_note.get('length') == 1
            and lower.get('length') == 2 and lower['head'].get('hollow')
            and upper['stem_x'] is not None and lower['stem_x'] is not None
            and upper['x'] < upper['stem_x'] <= lower['stem_x'] < lower['x']
            and lower['stem_x'] - upper['stem_x'] < 0.25 * gap):
        bar[0].extend(bar.pop(1))


def _ison_on_stem(column, gap):
    """Check a stemless half note beside the right edge of a lower quarter note."""
    if len(column) != 2:
        return
    sung, cue = sorted(column, key=lambda n: n['x'])
    if (sung['stem_x'] is not None and sung['stem_x'] == cue['stem_x']
            and sung['x'] < sung['stem_x'] < cue['x'] and sung['voice'] == cue['voice'] == 1
            and gap < cue['x'] - sung['x'] < 1.35 * gap and cue['place'] - sung['place'] == 2
            and sung.get('length') == 1 and sung['head'].get('lyric') and not sung['head'].get('hollow')
            and cue.get('length') == 2 and cue['head'].get('hollow') and not cue['head'].get('whole')
            and not cue['head'].get('lyric') and not cue['head'].get('lyrics_all')):
        column.remove(cue)
        return dict(cue, x=sung['x'], stem_x=None)


def _written_unison(column):
    return (len(column) == 2 and column[0]['head'] is column[1]['head']
            and all(n['stem_x'] is not None for n in column))


def _ison_whole_pair(bar, gap):
    """Separate a small ison cue from a whole note at the same pitch."""
    end = len(bar)
    while end and _written_unison(bar[end - 1]):
        end -= 1
    if not end:
        return []
    # The two heads can share a column with the unison that precedes them.
    start = end - 1
    if len(bar[start]) == 1 and start:
        start -= 1
    events = [n for col in bar[start:end] for n in col]
    if len(events) < 2:
        return []
    previous = events[:-2]
    if previous and not (_written_unison(previous) or len(previous) == 1 and previous[0]['stem_x'] is not None):
        return []
    cue, sung = events[-2:]
    if (cue['place'] != sung['place'] or not 0 < sung['x'] - cue['x'] < 4 * gap
            or any(n['stem_x'] is not None or n.get('length') != 4 or not n['head'].get('whole')
                   for n in (cue, sung))):
        return []
    small, large = cue['head'], sung['head']
    if not 0 < small.get('small', 0) <= 0.8 * large.get('small', 0):
        return []
    if small.get('lyric') or small.get('lyrics_all'):
        if large.get('lyric') or large.get('lyrics_all'):
            return []
        # The syllable can start under the cue. Keep it with the sung note.
        for field in ('lyric', 'lyrics_all'):
            if field in small:
                large[field] = small.pop(field)
    sung['voice'] = 1
    # Start the cue with the whole note even if the preceding stem touches it.
    marks = [dict(cue, x=sung['x']) if previous else cue]
    if end < len(bar):
        marks.append(dict(x=bar[end][0]['x'], stop_ison=True))
    bar[start:end] = [previous, [sung]] if previous else [[sung]]
    return marks


def _drones(plan: list[list[list[dict]]], rests: list[float], gap: float, *, edges=()) -> list[list[dict]]:
    """Takes the ison marks out of the notes of a chant staff: for each bar of `plan`, the marks that stand in it.

    A chant staff holds one voice, so a column holds one note. The ison is drawn where it begins or moves, as an
    open head without a stem and without a syllable: under the melody's note, just before it, or under or after a
    rest of the melody."""
    columns = [column for bar in plan for column in bar]
    single = sum(1 for column in columns if len(column) == 1)
    melody = single >= 0.7 * len(columns) or _chant_with_open_heads(columns)
    closing = _closing_voices(plan, gap)
    out = []
    for i, bar in enumerate(plan):
        if closing is not None and i >= len(plan) - 2:
            out.append([])
            continue
        found = []
        paired = _ison_whole_pair(bar, gap)
        # Opposite stems on a shared head mark a written unison between held pitches.
        unisons = {j for j, c in enumerate(bar) if _written_unison(c)}
        if melody:
            _separate_last_sixteenth(bar, gap)
        else:
            _offset_half(bar, gap)
        if resumed := _ison_after_unisons(bar, unisons, gap):
            found.extend(resumed)
        if melody and len(bar) == 2 and all(len(c) == 1 for c in bar):
            # A final unison can have separate whole notes for the melody and the ison.
            first, second = bar[0][0], bar[1][0]
            if (first['place'] == second['place'] and 0 < second['x'] - first['x'] < 2.4 * gap
                    and first['head'].get('lyric') and not second['head'].get('lyric')
                    and all(e['head'].get('whole') and e.get('length') == 4 for e in (first, second))):
                found.append(dict(second, x=first['x']))
                bar.pop()
        for place, column in enumerate(bar):
            bare = [event for event in column if event['stem_x'] is None and event['head'].get('hollow')]
            if not bare:
                if melody and (cue := _ison_on_stem(column, gap)):
                    found.append(cue)
                    continue
                if place in unisons and found and found[-1].get('head', {}).get('breve'):
                    found.append(dict(x=column[0]['x'], stop_ison=True))
                continue
            low = min(bare, key=lambda event: event['place'])
            if (place and len(column) == len(bare) == 2 and len(bar[place - 1]) == 1
                    and all(e['head'].get('breve') and not e['head'].get('lyric') for e in column)):
                # An octave pair can show the ison just after a unison on the upper pitch.
                previous = bar[place - 1][0]
                high = max(bare, key=lambda event: event['place'])
                below = (previous['place'] == high['place'] + 1 and high['place'] == low['place'] + 7
                         and abs(high['x'] - low['x']) < 0.5 * gap and high['x'] - previous['x'] < 2.2 * gap
                         and place + 1 < len(bar) and len(bar[place + 1]) == 1
                         and bar[place + 1][0]['stem_x'] is not None)
                if (place - 2 in unisons and previous['stem_x'] is not None and previous['head'].get('lyric')
                        and (previous['place'] == high['place'] or below) and high['place'] > low['place']
                        and all(not n['head'].get('lyrics_all') and 0 < n['x'] - previous['x'] < 3 * gap for n in bare)):
                    # After unison, the two ison pitches start on the next sung syllable.
                    found.append(dict(low, x=previous['x'], second_ison=high))
                    column.clear()
                    continue
                # The octave pair can start one step below the opening syllable.
                opening = (place == 1 and previous['place'] == high['place'] + 1
                           and len(bar) > 2 and len(bar[2]) == 1 and bar[2][0]['stem_x'] is not None
                           and (previous['head'].get('lyric') or previous['head'].get('lyrics_all')))
                # An augmentation dot pushes the stacked breves to the right.
                dotted = (place == 1 and previous['head'].get('dot') and previous['head'].get('lyric')
                          and abs(high['x'] - low['x']) < 0.5 * gap)
                if (previous['stem_x'] is not None and high['place'] == low['place'] + 7
                        and (previous['place'] == high['place'] or opening)
                        and high['x'] - previous['x'] < (3 if dotted else 2.2) * gap):
                    found.append(dict(low, x=previous['x']))
                    column.clear()
                    continue
            following = bar[place + 1] if place + 1 < len(bar) else []
            after = following[0]['x'] if following else None
            alone = len(column) == 1 and not low['head'].get('lyric') and (
                any(-DRONE_REST[1] * gap <= low['x'] - x <= DRONE_REST[0] * gap for x in rests)
                or (after is not None and after - low['x'] <= DRONE_AHEAD * gap))
            if (not alone and melody and len(column) == 1 and not low['head'].get('whole')
                    and not low['head'].get('lyric') and not low['head'].get('lyrics_all')
                    and not low['head'].get('tie_start') and not low['head'].get('tie_stop')
                    and len(following) == 1 and DRONE_AHEAD * gap < after - low['x'] < 4.4 * gap):
                # A printed accidental can separate a lower ison from its syllable.
                next_note = following[0]
                alone = (next_note['stem_x'] is not None and next_note['head'].get('lyric')
                         and next_note['head'].get('local_signs') and 1 <= next_note['place'] - low['place'] <= 4)
            if (not alone and len(column) == 1 and low['head'].get('whole')
                    and not low['head'].get('lyric') and not low['head'].get('lyrics_all')
                    and after is not None and after - low['x'] < 8 * gap and following[0]['stem_x'] is not None):
                # A rest or an accidental can push the first syllable farther from the ison.
                next_note = following[0]
                after_rest = any(abs(low['x'] - x) < 3.8 * gap and x < after - gap for x in rests)
                entry = (not place and next_note['head'].get('lyric')
                         and not low['head'].get('tie_stop') and not low['head'].get('tie_start'))
                alone = after_rest or (entry and (
                    (next_note['place'] == low['place'] and after - low['x'] < 3.65 * gap)
                    or (next_note['head'].get('local_signs') and 0 <= next_note['place'] - low['place'] <= 2
                        and after - low['x'] < 4.65 * gap)))
                if (after_rest and entry and not melody and next_note['place'] == low['place']
                        and all(len(c) == 1 and c[0]['stem_x'] is not None for c in bar[1:])):
                    # A solo chant can follow a bar with double stems.
                    found.append(low)
                    column.clear()
                    continue
            if (len(column) == 2 and len(bare) == 1 and low['head'].get('breve')
                    and not low['head'].get('lyrics_all') and not low['head'].get('lyric')
                    and any(n['stem_x'] is not None for n in column)
                    and (len(unisons) >= 2 or any(n.get('head', {}).get('breve') for n in found))):
                # A later ison can align with a note in a passage with double stems.
                anchor = next(n for n in column if n is not low)
                found.append(dict(low, x=anchor['x']))
                column.remove(low)
                continue
            if (not place and len(column) == 1 and low['head'].get('whole')
                    and (_recitation_ison(low, following, gap) or _verse_ison(low, following, gap, rests))):
                found.append(low)
                column.clear()
                continue
            if len(column) == 1 and low['head'].get('breve'):
                if (place and not low['head'].get('lyric') and not low['head'].get('lyrics_all')
                        and len(bar[place - 1]) == 1):
                    previous = bar[place - 1][0]
                    after_unison = place - 2 in unisons and previous['head'].get('lyric')
                    # A breve can start one step below the first syllable before a written unison.
                    opening = (place == 1 and len(unisons) >= 2 and previous['place'] == low['place'] + 1
                               and previous['head'].get('lyric') and len(following) == 1
                               and following[0]['stem_x'] is not None and following[0]['head'].get('lyric')
                               and following[0]['x'] - low['x'] > 2 * gap)
                    if (previous['stem_x'] is not None and (previous['place'] == low['place'] or opening)
                            and 1.3 * gap < low['x'] - previous['x'] < (3 if after_unison else 2.45) * gap):
                        # Start the ison with the syllable to its left.
                        if found and abs(found[-1]['x'] - previous['x']) < 0.2 * gap:
                            found[-1]['second_ison'] = low
                        else:
                            found.append(dict(low, x=previous['x']))
                        column.clear()
                        continue
            if _encore_ison(bare, column, following, gap):
                for event in bare:
                    column.remove(event)
                found.append(low)
            elif _ison_cue(column, following, gap):
                column.clear()
                found.append(low)
            elif melody and (len(column) > 1 or alone):
                column.remove(low)
                found.append(low)
        found.extend(paired)
        out.append(found)
        bar[:] = [column for column in bar if column]
        if not melody:
            continue
        if edges and found and len(bar) > 1 and len(bar[0]) == len(bar[1]) == 1:
            # An ison on a barline can repeat just before the first sung note.
            first, entry = bar[0][0], bar[1][0]
            head = first['head']
            if (first.get('stem_x') is None and head.get('hollow') and not head.get('whole')
                    and not head.get('lyric') and head.get('sign') is None and entry.get('stem_x') is not None
                    and any(abs(x - first['x']) < .35 * gap for x in edges)
                    and any(n.get('place') == first['place'] and n['x'] - first['x'] > 3 * gap
                            and 0 < entry['x'] - n['x'] < 1.5 * gap for n in found)):
                bar.pop(0)
        _unison_above_ison(bar, found, gap)
        # The melody is one voice, whichever way its stems go.
        for column in bar:
            if len(column) == 1:
                column[0]['voice'] = 1
    if closing is not None:
        out[-3].append(dict(x=closing, stop_ison=True))
    return out


_HYPHENS = '-_–—\u2010\u2011\u2212'
_VOICE_MARGIN_LABELS = frozenset({'soprano', 'alto', 'tenor', 'bass', 'sop.', 'ten.', 's.', 'a.', 't.', 'b.', 's', 'a', 't', 'b'})
_FOOTER_PHRASES = (
    '©', 'copyright', 'rights reserved', 'all other rights', 'permission is granted',
    'duplicate for', 'liturgical use', 'department of liturgical', 'www.', 'http://', 'https://',
    'oca.org', 'antiochian.org', 'antiochian orthodox', 'antiochian christian orthodox',
    'christian orthodox archdiocese', 'orthodox archdiocese', 'archdiocese of north america',
    'stanthonysmonastery', 'public domain', '.org/', '.com/', 'used by permission',
    'used with permission', 'pronounced:', 'pronunciation guide', 'excerpted from', 'a publication of',
)


def _is_footer_row(row: list[dict]) -> bool:
    joined = ' '.join(w['text'] for w in row).strip().lower()
    if any(p in joined for p in _FOOTER_PHRASES):
        return True
    if 'archdiocese' in joined and ('antiochian' in joined or 'orthodox' in joined):
        return True
    # Bracketed page-turn catchwords (e.g. '[with the flower . . . ]' at the foot of OCA pages).
    if joined.startswith('[') and joined.endswith(']') and ('...' in joined or '. .' in joined or '…' in joined):
        return True
    return False


def _words(staves: list[dict], heads: list[dict], words: list[dict]) -> None:
    """Sets each syllable under its note: head['lyric'] = [the syllables of the rows under the head, from the top].
    A row of words belongs to the staff over it; a syllable to the head it stands under, including multi-word
    reciting-tone chant phrases sitting under a single held/reciting chord."""
    rows: dict[tuple, list[dict]] = {}
    row_hyphs: dict[tuple, list[float]] = {}
    for word in words:
        fname = word.get('fontname') or ''
        raw_txt = word.get('text', '')
        if fname == 'unknown':
            continue
        if '(cid:' in raw_txt and not (is_legacy_greek_font(fname) or is_legacy_slavonic_font(fname)):
            continue
        raw_norm = normalize_lyric(raw_txt, fname)
        raw_norm = ''.join(ch for ch in raw_norm if not ('\ue000' <= ch <= '\uf8ff'))
        if '(cid:' in raw_norm or not raw_norm.strip():
            continue
        over = [staff for staff in staves if staff['bottom'] < word['bottom'] <= staff['bottom'] + (WORDS_UNDER + 1.5) * staff['gap']
                and staff['x0'] - 2 * staff['gap'] <= word['x0'] <= staff['x1']]
        if not over:
            continue
        staff = max(over, key=lambda staff: staff['bottom'])
        # The row must end over the next staff of the page.
        under = [other for other in staves if other['top'] > staff['bottom'] and other['x0'] <= word['x1'] and other['x1'] >= word['x0']]
        if under and word['bottom'] > min(other['top'] for other in under) + 0.5 * staff['gap']:
            continue
        rkey = (staff['index'], round(word['bottom'] / 2))
        text = raw_norm.strip(_HYPHENS)
        if not text:
            if any(ch in _HYPHENS for ch in raw_norm):
                row_hyphs.setdefault(rkey, []).append((word['x0'] + word['x1']) / 2)
            continue
        # Skip left-margin voice labels ('Alto', 'Bass', 'Soprano', 'Tenor') standing before the staff's notes
        if word['x1'] <= staff['x0'] + 0.5 * staff['gap'] and text.lower() in _VOICE_MARGIN_LABELS:
            continue
        rows.setdefault(rkey, []).append(dict(
            word, text=text,
            _lead_h=raw_norm[:1] in _HYPHENS,
            _trail_h=raw_norm[-1:] in _HYPHENS,
        ))
    by_staff: dict[int, list[tuple[tuple, list[dict]]]] = {}
    for rkey, row in sorted(rows.items()):
        by_staff.setdefault(rkey[0], []).append((rkey, sorted(row, key=lambda w: w['x0'])))
    for index, staff_rows in by_staff.items():
        gap = staves[index]['gap']
        own = sorted((head for head in heads if head['staff'] == index), key=lambda head: head['cx'])
        if not own:
            continue
        # Distinct note columns left-to-right for reciting-tone gap detection
        col_reps: list[dict] = []
        for h in own:
            if not col_reps or h['cx'] - col_reps[-1]['cx'] > 0.75 * gap:
                col_reps.append(h)
        verse = 0
        last_row_bot = None
        for rkey, row in staff_rows:
            if _is_footer_row(row):
                continue
            row_bot = sum(float(w['bottom']) for w in row) / max(1, len(row))
            if row_bot > staves[index]['bottom'] + WORDS_UNDER * gap:
                if verse == 0 or last_row_bot is None or (row_bot - last_row_bot) > 4.5 * gap:
                    continue
            row = [w for w in row if w['text'].strip('*†‡§')]
            if not row or not any(has_lyric_letters(w['text']) for w in row):
                continue
            hyphs = row_hyphs.get(rkey, [])
            direct_placed: list[tuple[int, dict, dict]] = []   # (word_idx, head, word)
            unmatched: list[tuple[int, dict]] = []
            for wi, word in enumerate(row):
                middle = (word['x0'] + word['x1']) / 2
                # The nearest head, a head with a stem before an open head without one: that can be an ison mark,
                # which stands beside the melody's note and has no syllable of its own. Also match long words whose
                # horizontal span directly encloses the notehead (common on Orthodox chant reciting tones).
                near = []
                for number, head in enumerate(own):
                    hx = head['cx']
                    d = min(abs(hx - middle), abs(hx - word['x0'] - 0.5 * gap))
                    box_d = 0.0 if word['x0'] <= hx <= word['x1'] else min(abs(hx - word['x0']), abs(hx - word['x1']))
                    if d <= WORD_NEAR * gap or box_d <= 0.5 * gap:
                        near.append((not head['stems'] and head['hollow'], box_d > 0.5 * gap, d, number))
                if near:
                    direct_placed.append((wi, own[min(near)[3]], word))
                else:
                    unmatched.append((wi, word))

            # Reciting-tone recovery: in Orthodox chant (Obikhod, Kievan, Common), multiple recited words stretch
            # across a wide gap after one reciting chord (breve/whole/stemless or >= 4.5-gap span to next chord).
            recited_placed: list[tuple[int, dict, dict]] = []
            if direct_placed and unmatched:
                for wi, word in unmatched:
                    middle = (word['x0'] + word['x1']) / 2
                    prev_cols = [c for c in col_reps if c['cx'] <= word['x0'] + 0.5 * gap]
                    if not prev_cols:
                        continue
                    prev_h = prev_cols[-1]
                    next_cols = [c for c in col_reps if c['cx'] > prev_h['cx'] + 0.75 * gap]
                    next_h = next_cols[0] if next_cols else None
                    span = (next_h['cx'] - prev_h['cx']) if next_h is not None else (staves[index]['x1'] - prev_h['cx'])
                    is_reciting_span = span >= 4.5 * gap and (
                        middle <= (next_h['cx'] - 0.5 * gap if next_h is not None else staves[index]['x1'] + 2.0 * gap)
                    )
                    if is_reciting_span:
                        recited_placed.append((wi, prev_h, word))

            all_placed = sorted(direct_placed + recited_placed, key=lambda t: t[0])
            # A row of words stands under the notes: most of its words find a note (directly or recited).
            # Require at least 1 direct hit (and >= 2 direct hits when reciting words are present and >= 2 cols exist)
            # so page titles, rubrics, and composer lines never falsely attach.
            min_direct = min(2, len(col_reps)) if recited_placed else 1
            if len(direct_placed) < min_direct or len(all_placed) < max(1, 0.6 * len(row)):
                continue

            # Determine hyphen links between consecutive words in this row (from trailing/leading or standalone '-')
            link_after: set[int] = set()
            for wi in range(len(row) - 1):
                w0, w1 = row[wi], row[wi + 1]
                if w0['_trail_h'] or w1['_lead_h'] or any(w0['x1'] - 1.0 <= hx <= w1['x0'] + 1.0 for hx in hyphs):
                    link_after.add(wi)

            for wi, head, word in all_placed:
                column = [other for other in own if abs(other['cx'] - head['cx']) <= 0.75 * gap]
                top = max(column, key=lambda other: other['place'])
                lead = (wi - 1) in link_after or word['_lead_h']
                trail = wi in link_after or word['_trail_h']
                top.setdefault('lyrics', {}).setdefault(verse, []).append((word['text'], lead, trail))
            last_row_bot = row_bot
            verse += 1
    for head in heads:
        if head.get('lyrics'):
            ordered = []
            for v in sorted(head['lyrics']):
                pieces = head['lyrics'][v]
                buf = pieces[0][0]
                for prev_p, cur_p in zip(pieces, pieces[1:]):
                    sep = '' if (prev_p[2] or cur_p[1]) else ' '
                    buf += sep + cur_p[0]
                lead0, trail_last = pieces[0][1], pieces[-1][2]
                syll = 'middle' if (lead0 and trail_last) else ('begin' if trail_last else ('end' if lead0 else 'single'))
                ordered.append((v + 1, buf, syll))
            head['lyrics_all'] = ordered
            head['lyric'] = ordered[0][1] if ordered[0][0] == 1 else None
