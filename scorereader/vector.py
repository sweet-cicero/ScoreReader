"""Reads a page that notation software wrote into a PDF, from the PDF's own drawing. No model, and no image.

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

from collections import Counter
from fractions import Fraction

from .music import build_staff, held, letter_mark, musicxml, staff_columns
from .scripts import has_lyric_letters, normalize_lyric

# The signs of the fonts that follow Adobe's Sonata (Maestro, Petrucci, Anastasia), by their code.
SONATA = {0x26: 'clef G', 0x3F: 'clef F', 0x56: 'clef G8', 0x42: 'clef C',
          0xCF: 'head black', 0xF6: 'head black', 0xFA: 'head half', 0x77: 'head whole', 0x57: 'head breve',
          0x23: 'sharp', 0x62: 'flat', 0x6E: 'natural', 0x4E: 'natural', 0x2E: 'dot',
          0x6A: 'flag up 1', 0x4A: 'flag down 1', 0x72: 'flag up 2', 0x52: 'flag down 2',
          0xCE: 'rest 1', 0xEE: 'rest 2', 0xB7: 'rest 4', 0xE4: 'rest 1/2', 0xC5: 'rest 1/4',
          0x3D: 'staff', 0x6C: 'bar', 0x5F: 'ledger', 0xC7: 'stem up', 0xC8: 'stem down'}
# Some PDF writers name these signs after other characters (the code of the sign is lost): what each one shows.
ODD = {'α': 0x62, 'µ': 0x6E, 'ϖ': 0x77, '−': 0x2E, '∀': 0x23, 'Ι': 0x4A, 'ι': 0x6A}
ODD_CLEFS = {'%': 'clef G', '>': 'clef F'}     # these two only where a clef stands: at the start of a staff
# The signs of a SMuFL font (Leland, Bravura, FinaleMaestro), by their code point.
SMUFL = {0xE050: 'clef G', 0xE052: 'clef G8', 0xE062: 'clef F', 0xE05C: 'clef C',
         0xE0A4: 'head black', 0xE0A3: 'head half', 0xE0A2: 'head whole', 0xE0A0: 'head breve',
         0xF4BE: 'head black', 0xF4BD: 'head half', 0xF4BC: 'head whole', 0xF4BA: 'head breve', 0xF4BB: 'head breve',
         0xE262: 'sharp', 0xE260: 'flat', 0xE261: 'natural', 0xE1E7: 'dot',
         0xE240: 'flag up 1', 0xE241: 'flag down 1', 0xE242: 'flag up 2', 0xE243: 'flag down 2',
         0xE4E5: 'rest 1', 0xE4E4: 'rest 2', 0xE4E3: 'rest 4', 0xE4E6: 'rest 1/2', 0xE4E7: 'rest 1/4'}
# Glyph names stored in PDF /Encoding /Differences tables (LilyPond Emmentaler and subsetted Type 1 Sonata/Maestro).
GLYPH_NAMES = {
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
    0x82: 'flag up 1', 0x83: 'flag up 2', 0x84: 'flag up 3',
    0x87: 'flag down 1', 0x88: 'flag down 2', 0x89: 'flag down 3',
}

# SHA-1 (first 12 hex chars) TrueType `glyf` contour fingerprints for sequentially re-encoded Petrucci & Maestro
# subset fonts whose /ToUnicode maps glyphs to sequential ASCII/CID/PUA codes (0x01..0x4F / 0xF001..0xF04F).
GLYF_HASH_MAP = {
    '075bb0e440d9': 'clef F', '4de6b2388caf': 'clef F', '677a8b49b238': 'clef F', '8aaa41e78762': 'clef F',
    '27c794f72354': 'clef G', '8cf9531a7984': 'clef G', '914340492b9c': 'clef G', 'f939e6748245': 'clef G',
    '21b86c9ac427': 'dot', '61cab81a1572': 'dot', 'c01b846a300a': 'dot', 'e348c4e7c04d': 'dot',
    '14dac91b65c5': 'flag down 1', 'd48ade35505e': 'flag down 1',
    '5c92bb64f1cc': 'flag up 1', '8793fd7b5f57': 'flag up 1', 'a997e5079e0a': 'flag up 1',
    '5944128d2263': 'flat', 'a59dac6eb1fa': 'flat',
    '063af8e79186': 'head black', '7daf401a511f': 'head black', 'b723eac868ef': 'head black', 'f2fabd965551': 'head black',
    '29b97d1eace6': 'head half', '3f7809de2481': 'head half', '93dc9812b146': 'head half',
    '0fd6403c4e47': 'head whole', '78e23bb8a286': 'head whole', 'f67fe921716c': 'head whole', 'f8db3da49f80': 'head whole',
    '59ac912d9fe1': 'natural', '69949e927666': 'natural', 'acbb574fe671': 'natural',
    'ae4340bc0822': 'natural', 'b5c60347fab6': 'natural',
    '5e5ce7c53761': 'rest 1', 'cd08738a087d': 'rest 1', 'd14c6c2d78de': 'rest 1',
    '2f40ce320c90': 'rest 1/2',
    '0adceb88329d': 'sharp', '1e9ee83fb5b5': 'sharp', '42e270547743': 'sharp', 'a2a9d524fb9f': 'sharp',
    '9017c8ce8599': 'stem down',
}

# Fixed TrueType GID -> sign maps for Type0 Identity-H fonts whose /ToUnicode CMap was stripped (verified by
# full-font TrueType `loca` table length: 828 bytes for Maestro.ttf, 864 bytes for Anastasia.ttf).
MAESTRO_GID = {
    6: 'sharp', 9: 'clef G', 17: 'dot', 34: 'clef F', 44: 'flag down 1', 52: 'flag down 2',
    57: 'head breve', 68: 'flat', 75: 'flag up 1', 79: 'natural', 88: 'head whole',
    160: 'rest 1', 161: 'head black', 182: 'rest 1/2', 192: 'rest 2', 204: 'head half',
}
ANASTASIA_GID = {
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
TIE_LEVEL = 0.25      # the two ends of a tie are at one height: at most this many gaps apart
TIE_OFF = 1.2         # and passes at most this many gaps over or under them
DRONE_REST = (2.6, 0.6)  # gaps: an open head without a stem at most this far after a rest, or before it, is the ison
PILE = 0.2              # pt: the hair lines of one pile are at most this far apart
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
    # When a subset is confirmed Maestro.ttf (loca_len==828 / >=2 GID-aligned hash hits), decode any remaining
    # rare Maestro glyphs (flat, natural, flags, rests) directly via MAESTRO_GID.
    if maestro_hits >= 2 and loca_len == 828:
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
    for char in page.chars:
        name, text = char['fontname'], char['text']
        y = char['bottom'] - (char['matrix'][5] - char['y0'])
        sign = {'x': float(char['x0']), 'y': float(y), 'wide': float(char['x1'] - char['x0']), 'size': float(char['size']),
                'text': text}
        if name in glyph_maps:
            cmap, gcodec = glyph_maps[name]
            rc = _raw_code(text, gcodec)
            kind = cmap.get(rc) if rc is not None else None
        elif _is_smufl(name) or name in auto_smufl:
            music_fonts.add(name)
            kind = SMUFL.get(ord(text[0])) if len(text) == 1 else None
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
            # NWC2STDA upward flags sit ~2 staff spaces (0.40 * size) below the stem tip; downward flags sit right at it.
            if kind and kind.startswith('flag up '):
                sign['y'] -= 0.40 * sign['size']
        elif _is_special_music(name):
            music_fonts.add(name)
            # Sibelius OpusSpecial / OpusSpecialStd puts augmentation dots at U+2122 ('™').
            kind = 'dot' if text == '\u2122' else None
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
        if kind:
            music.append(dict(sign, kind=kind))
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
        if last and hair[:2] == last[:2] and 0 <= hair[2] - last[2] <= PILE and abs((hair[3] - hair[2]) - (last[3] - last[2])) <= PILE:
            piles[-1].append(hair)
        else:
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
                                          (box['x0'], box['bottom'])], 'thick': 0})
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
            shapes.append({'points': points, 'thick': 0, 'bow': True, 'fill': bool(curve.get('fill'))})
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
    # Lines at one height (a thick line drawn as hairlines, or the two halves of a line) are one line.
    rows: list[dict] = []
    for line in sorted(long, key=lambda line: line['y']):
        if rows and line['y'] - rows[-1]['ys'][-1] <= 0.9:
            rows[-1]['ys'].append(line['y'])
            rows[-1]['x0'], rows[-1]['x1'] = min(rows[-1]['x0'], line['x0']), max(rows[-1]['x1'], line['x1'])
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
    from pdfminer.pdfdevice import PDFTextDevice

    plain = PDFTextDevice.render_string_horizontal

    def render(self, seq, matrix, pos, font, fontsize, scaling, charspace, wordspace, *more):
        x, y = plain(self, seq, matrix, pos, font, fontsize, scaling, charspace, wordspace, *more)
        if charspace and seq and isinstance(seq[-1], bytes) and seq[-1]:
            x += charspace
        return x, y

    PDFTextDevice.render_string_horizontal = render
    try:
        yield
    finally:
        PDFTextDevice.render_string_horizontal = plain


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
        level, upright, shapes = _strokes(page)
        n_curves = len(getattr(page, 'curves', ()) or ())
        words = page.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False, extra_attrs=['fontname', 'size']) \
            if plain else []
        words = [word for word in words if word['fontname'] not in music_fonts and word['fontname'] != 'unknown'
                 and not (_is_smufl(word['fontname']) or _is_sonata(word['fontname'])
                          or _is_special_music(word['fontname']) or _is_aloisen(word['fontname'])
                          or _is_nwc(word['fontname']) or _is_byzantine(word['fontname']))]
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
    return _read(staves, signs, level, _uprights(upright), shapes, words, title)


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
        matched_starts: set[int] = set()
        matched_stops: set[int] = set()
        for b_idx, v_notes in enumerate(per_bar):
            if not v_notes:
                continue
            bar_end = max(Fraction(n['onset']) + Fraction(n['length']) for n in v_notes)
            for n1 in v_notes:
                if not n1.get('tie_start'):
                    continue
                end1 = Fraction(n1['onset']) + Fraction(n1['length'])
                cands = [
                    n2 for n2 in v_notes
                    if n2 is not n1 and id(n2) not in matched_stops and n2.get('tie_stop')
                    and n2['midi'] == n1['midi'] and Fraction(n2['onset']) == end1
                ]
                if not cands and end1 == bar_end and b_idx + 1 < len(per_bar):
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


def _read(staves, signs, level, upright, shapes, words, title) -> dict:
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
    system = 0
    for index, staff in enumerate(staves):
        if index:
            upper = staves[index - 1]
            ug = upper['gap']
            joins = any(stroke['top'] <= upper['bottom'] + 0.5 * ug and stroke['bottom'] >= staff['top'] - 0.5 * staff['gap']
                        and upper['x0'] - 3 * ug <= stroke['x'] <= upper['x1'] + ug for stroke in upright)
            if not joins and abs(staff['x0'] - upper['x0']) <= 2.0 * ug:
                joins = any(
                    sx1 - sx0 <= 3.5 * ug
                    and upper['x0'] - 4.0 * ug <= sx0 and sx1 <= upper['x0'] + 2.0 * ug
                    and stop <= upper['top'] + 1.5 * ug and sbot >= staff['bottom'] - 1.5 * staff['gap']
                    for sx0, sx1, stop, sbot in left_braces
                )
            if not joins:
                system += 1
        staff['system'] = system
    for staff in staves:
        staff['number'] = sum(1 for other in staves if other['system'] == staff['system'] and other['index'] < staff['index'])
    # Bar lines: upright strokes over the whole height of a staff.
    bars = {staff['index']: [] for staff in staves}
    stems = []
    for stroke in upright:
        crossed = [staff for staff in staves if stroke['top'] <= staff['top'] + 0.3 * staff['gap']
                   and stroke['bottom'] >= staff['bottom'] - 0.3 * staff['gap']
                   and staff['x0'] - staff['gap'] <= stroke['x'] <= staff['x1'] + staff['gap']]
        exact = [staff for staff in crossed if stroke.get('bar') or len(crossed) > 1
                 or (abs(stroke['top'] - staff['top']) <= 0.3 * staff['gap'] and abs(stroke['bottom'] - staff['bottom']) <= 0.3 * staff['gap'])]
        if exact:
            for staff in exact:
                bars[staff['index']].append(stroke['x'])
        else:
            stems.append(stroke)
    # Heads: each on the staff whose lines and spaces it fits, the nearest first.
    heads = []
    for sign in signs:
        if sign['kind'] not in HEADS:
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
        heads.append({'staff': staff['index'], 'place': place, 'x0': sign['x'], 'x1': sign['x'] + sign['wide'],
                      'cx': sign['x'] + sign['wide'] / 2, 'cy': sign['y'], 'y0': sign['y'] - gap / 2, 'y1': sign['y'] + gap / 2,
                      'hollow': sign['kind'] != 'head black', 'whole': sign['kind'] in ('head whole', 'head breve'),
                      'breve': sign['kind'] == 'head breve', 'stems': [], 'tails': {}, 'small': sign['size'], 'gap': gap})
    # Two voices on one note with one stem are drawn as one head twice: the head counts once.
    heads.sort(key=lambda head: (head['staff'], head['place'], head['cx']))
    heads = [head for number, head in enumerate(heads)
             if not (number and heads[number - 1]['staff'] == head['staff'] and heads[number - 1]['place'] == head['place']
                     and heads[number - 1]['hollow'] == head['hollow'] and head['cx'] - heads[number - 1]['cx'] <= TWICE * head['gap'])]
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
                    stems.append({'x': head['x1'], 'top': end, 'bottom': low})
                else:
                    end = max(piece['y'] for piece in own) + gap
                    high = head['cy']
                    for other in heads:
                        if other['staff'] == head['staff'] and not other['whole'] and other['hollow'] == head['hollow'] \
                                and abs(other['x0'] - head['x0']) <= 0.2 * gap and 0 < head['cy'] - other['cy'] <= 1.15 * gap \
                                and not any(p['kind'] == opp and abs(p['x'] - other['x0']) <= 0.2 * gap and abs(p['y'] - other['cy']) <= 0.3 * gap for p in pieces):
                            high = min(high, other['cy'])
                    stems.append({'x': head['x0'], 'top': high, 'bottom': end})
    # Encore (Anastasia) and Mosaic (Vivo) emit flag glyphs at the exact notehead origin (head.x0, head.cy)
    # rather than at the free end of the stem; bind head-origin flags directly so they are never orphaned or stolen.
    head_flag_anchors: dict[int, dict] = {}
    for sign in signs:
        if sign['kind'].startswith('flag '):
            for head in heads:
                if not head['whole'] and abs(sign['x'] - head['x0']) <= 0.18 * head['gap'] \
                        and abs(sign['y'] - head['cy']) <= 0.18 * head['gap']:
                    head_flag_anchors[id(sign)] = head
                    break
    # A stem and its heads: the stem stands at an edge of the head and passes it or ends at it.
    for stem in stems:
        own = []
        for head in heads:
            gap = head['gap']
            if head['whole'] or stem['bottom'] - stem['top'] < STEM_LEAST * gap:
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
        for sign in signs:
            if not sign['kind'].startswith(flag_prefix):
                continue
            anchored_head = head_flag_anchors.get(id(sign))
            if anchored_head is not None:
                if any(h is anchored_head for h in own):
                    tails = max(tails, int(sign['kind'][-1]))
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
            if all(other['direction'] != direction for other in head['stems']):
                head['stems'].append({'direction': direction, 'x': stem['x'], 'end': end})
                head['tails'][direction] = tails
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
        first = min((head['x0'] for head in heads if head['staff'] == staff['index']), default=staff['x1'])
        count = 0
        for sign in sorted((sign for sign in near if sign['kind'] in ('sharp', 'flat', 'natural')), key=lambda sign: sign['x']):
            step_lim = KEY_STEP * gap
            if count == 0 and clef is not None and first - sign['x'] > SIGN_AT[0] * gap \
                    and sign['x'] + sign['wide'] <= first - 2.0 * gap:
                step_lim = KEY_FIRST * gap
            if sign['x'] - edge > step_lim or sign['x'] + sign['wide'] > first - 0.5 * gap:
                break
            sign['in_key'] = True
            edge = sign['x'] + sign['wide']
            count += {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
        clefs.append(clef)
        keys.append(count)
        ends.append(edge)
    # A staff without a clef of its own (a page that shows the clefs on its first system only) keeps the clef and the
    # key of the staff over it at the same place in the system.
    for staff in staves:
        if clefs[staff['index']] is None:
            earlier = [other for other in staves if other['index'] < staff['index'] and other['number'] == staff['number']
                       and clefs[other['index']] is not None]
            clefs[staff['index']] = clefs[earlier[-1]['index']] if earlier else 'G'
            if earlier and keys[staff['index']] == 0:
                keys[staff['index']] = keys[earlier[-1]['index']]
    for head in heads:
        gap = head['gap']
        for sign in signs:
            if sign['kind'] == 'dot' and DOT_AT[0] * gap <= sign['x'] - head['x1'] + 0.3 * gap <= DOT_AT[1] * gap \
                    and -DOT_AT[2] * gap <= head['cy'] - sign['y'] <= DOT_AT[2] * gap:
                between = [other for other in heads if other is not head and other['staff'] == head['staff']
                           and head['x1'] < other['cx'] < sign['x'] and abs(other['cy'] - sign['y']) <= DOT_AT[2] * gap]
                if not between:
                    head['dot'] = True
            if sign['kind'] in ('sharp', 'flat', 'natural') and not sign.get('in_key') \
                    and 0 <= head['x0'] - sign['x'] <= SIGN_AT[0] * gap and abs(sign['y'] - head['cy']) <= SIGN_AT[1] * gap:
                between = [other for other in heads if other is not head and other['staff'] == head['staff']
                           and sign['x'] < other['cx'] < head['x0'] and other['place'] == head['place']]
                if not between:
                    head['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
    _ties(staves, heads, shapes)
    # Choir rule, as in the reader of scans: in a system of three or more staves, a treble staff over the bass
    # staff is the tenors'.
    width = max(staff['number'] for staff in staves) + 1
    if width >= 3:
        low = {staff['system']: clefs[staff['index']] for staff in staves if staff['number'] == width - 1}
        for staff in staves:
            if staff['number'] == width - 2 and clefs[staff['index']] == 'G' and low.get(staff['system']) == 'F':
                clefs[staff['index']] = 'G8vb'
    # On 1-staff chant pages, words that act as Ison drone marks over a lower staff belong to that staff's Ison
    # rather than as a second verse of lyrics under the staff above.
    ison_word_ids: set[int] = set()
    if width == 1 and LETTERS:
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
                if any((has_lyric_letters(other['text']) or any(ch in _HYPHENS for ch in other['text']))
                       and letter_mark(other['text'], 0, clef) is None
                       and abs(other['top'] + other['bottom'] - word['top'] - word['bottom']) <= gap
                       and other['x0'] - word['x1'] <= LETTERS[2] * gap and word['x0'] - other['x1'] <= LETTERS[2] * gap for other in words):
                    continue      # a syllable of the words ("A - men")
                ison_word_ids.add(id(word))
    _words(staves, heads, [w for w in words if id(w) not in ison_word_ids] if ison_word_ids else words)
    parts = [[] for _ in range(width + 1)]      # the last part is the ison of a chant page, where there is one
    rests = {}
    for sign in signs:
        if sign['kind'].startswith('rest'):
            for staff in staves:
                if staff['top'] - staff['gap'] <= sign['y'] <= staff['bottom'] + staff['gap'] and staff['x0'] <= sign['x'] <= staff['x1']:
                    rests.setdefault(staff['index'], []).append(sign['x'] + sign['wide'] / 2)
    notes = []
    note_pairs: list[tuple[dict, dict]] = []
    holding = {}        # the ison mark that holds, from one line of a chant page to the next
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
            own = [head for head in heads if head['staff'] == index]
            clef = sys_clefs[src_idx]
            plan = staff_columns(staff, own, bars[index], gap)
            marks = _drones(plan, rests.get(index, []), gap) if width == 1 else []
            if width >= 2 and plan and all(len(col) == 1 for bar in plan for col in bar) and not any(
                abs(rx - col[0]['x']) <= 0.8 * gap
                for rx in rests.get(index, ()) for bar in plan for col in bar
            ):
                # On a purely monophonic staff, stems flip up and down by pitch height while whole notes have
                # no stem: keep the single melodic/bass line in voice 1 so intra-staff ties are never split.
                for bar in plan:
                    for col in bar:
                        col[0]['voice'] = 1
            if width == 1 and LETTERS and plan:
                # The ison as a letter over the staff: the name of its note, or "Un." where it sings with the melody.
                for word in words:
                    if id(word) not in ison_word_ids:
                        continue
                    mark = letter_mark(word['text'], (word['x0'] + word['x1']) / 2, clef)
                    if mark is None or not staff['x0'] - gap <= mark['x'] <= staff['x1'] \
                            or not -LETTERS[1] * gap <= staff['top'] - word['bottom'] <= LETTERS[0] * gap:
                        continue
                    later = [number for number, bar in enumerate(plan) if any(column[0]['x'] >= mark['x'] - 0.6 * gap for column in bar)]
                    marks[later[0] if later else len(plan) - 1].append(mark)
            melody = build_staff(staff, [], bars[index], clef, keys[index], gap, plan)
            built_slot: list[dict] = []
            if not melody and rests.get(index):
                for _ in rests[index]:
                    built_slot.append({
                        'notes': [],
                        'rests': [{'onset': Fraction(0), 'length': Fraction(4), 'voice': 1}],
                        'clef': clef,
                        'key': keys[index],
                        'system': sys_id,
                    })
            ison = held(melody, marks, lambda event: build_staff(staff, [], [], clef, keys[index], gap, [[[dict(event, voice=1)]]])[0][0],
                         gap, holding) if width == 1 else []
            for number, bar in enumerate(melody):
                built_slot.append({'notes': bar, 'clef': clef, 'key': keys[index], 'system': sys_id})
                for note in bar:
                    head = note.pop('head')
                    if head.get('lyrics_all') and note['voice'] == min(other['voice'] for other in bar if other['x'] == note['x']):
                        note['lyrics'] = head['lyrics_all']
                        if head.get('lyric'):
                            note['lyric'] = head['lyric']
                    notes.append(dict(note, staff=index, bar=number, onset=float(note['onset']), length=float(note['length']),
                                      ison=False))
                    note_pairs.append((note, notes[-1]))
            slot_bars[dst_slot] = built_slot
            if width == 1:
                for number, bar in enumerate(ison):
                    ison_bars.append({'notes': bar, 'clef': clef, 'key': keys[index], 'system': sys_id})
                    for note in bar:
                        note.pop('head', None)
                        notes.append(dict(note, staff=index, bar=number, onset=float(note['onset']), length=float(note['length']),
                                          ison=True))
                        note_pairs.append((note, notes[-1]))

        sys_nbars = max((len(bs) for bs in slot_bars.values()), default=0)
        if sys_nbars == 0:
            continue
        sys_key = Counter(keys[s['index']] for s in sys_st).most_common(1)[0][0]
        uniform_active = len(slot_bars) >= 2 and len({len(bs) for bs in slot_bars.values()}) == 1
        for bi in range(sys_nbars):
            active_durs = []
            for bs in slot_bars.values():
                if bi < len(bs):
                    d = max(
                        (Fraction(ev['onset']) + Fraction(ev['length'])
                         for ev in (*bs[bi].get('notes', ()), *bs[bi].get('rests', ()))),
                        default=Fraction(0),
                    )
                    if d > 0:
                        active_durs.append(d)
            ref_dur = max(active_durs) if active_durs else Fraction(4)
            for slot in range(width):
                if slot in slot_bars and bi < len(slot_bars[slot]):
                    b_entry = slot_bars[slot][bi]
                    if uniform_active and ref_dur <= Fraction(24):
                        d_cur = max(
                            (Fraction(ev['onset']) + Fraction(ev['length'])
                             for ev in (*b_entry.get('notes', ()), *b_entry.get('rests', ()))),
                            default=Fraction(0),
                        )
                        if d_cur == 0:
                            b_entry['pad_length'] = ref_dur
                        elif d_cur < ref_dur:
                            b_entry['pad_to'] = ref_dur
                    parts[slot].append(b_entry)
                else:
                    pad_clef = parts[slot][-1]['clef'] if parts[slot] else (ref_clefs[slot] or 'G')
                    pad_key = parts[slot][-1]['key'] if parts[slot] else sys_key
                    parts[slot].append({
                        'notes': [], 'clef': pad_clef, 'key': pad_key, 'system': sys_id, 'pad_length': ref_dur,
                    })
            if width == 1:
                if bi < len(ison_bars):
                    parts[width].append(ison_bars[bi])
                else:
                    pad_clef = parts[width][-1]['clef'] if parts[width] else sys_clefs[0]
                    parts[width].append({
                        'notes': [], 'clef': pad_clef, 'key': sys_key, 'system': sys_id, 'pad_length': ref_dur,
                    })

    for slot in range(width):
        _reconcile_part_ties(parts[slot])
    for pn, rn in note_pairs:
        rn['tie_start'] = pn.get('tie_start', False)
        rn['tie_stop'] = pn.get('tie_stop', False)
    names = {width: 'Ison'}
    if not any(bar['notes'] for bar in parts[width]):
        parts.pop()
        names = {}
    key = Counter(keys).most_common(1)[0][0] if keys else 0
    return {'musicxml': musicxml(parts, title, names), 'parts': parts, 'names': names, 'notes': notes, 'staves': len(staves),
            'systems': len({staff['system'] for staff in staves}), 'key': key, 'clefs': clefs, 'keys': keys,
            'heads': heads, 'bars': bars, 'vector': True}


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
                for second in right:
                    between = [head for head in own if first['cx'] + 0.5 * gap < head['cx'] < second['cx'] - 0.5 * gap
                               and head['place'] == first['place']]
                    if second is not first and second['place'] == first['place'] and second['cx'] > first['cx'] and not between:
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


def _drones(plan: list[list[list[dict]]], rests: list[float], gap: float) -> list[list[dict]]:
    """Takes the ison marks out of the notes of a chant staff: for each bar of `plan`, the marks that stand in it.

    A chant staff holds one voice, so a column holds one note. The ison is drawn where it begins or moves, as an
    open head without a stem and without a syllable: under the melody's note, just before it, or under or after a
    rest of the melody."""
    columns = [column for bar in plan for column in bar]
    single = sum(1 for column in columns if len(column) == 1)
    if not columns or single < 0.7 * len(columns):
        return [[] for _ in plan]
    out = []
    for bar in plan:
        found = []
        for place, column in enumerate(bar):
            bare = [event for event in column if event['stem_x'] is None and event['head'].get('hollow')]
            if not bare:
                continue
            low = min(bare, key=lambda event: event['place'])
            after = bar[place + 1][0]['x'] if place + 1 < len(bar) else None
            alone = len(column) == 1 and not low['head'].get('lyric') and (
                any(-DRONE_REST[1] * gap <= low['x'] - x <= DRONE_REST[0] * gap for x in rests)
                or (after is not None and after - low['x'] <= DRONE_AHEAD * gap))
            if len(column) > 1 or alone:
                column.remove(low)
                found.append(low)
        out.append(found)
        bar[:] = [column for column in bar if column]
        # The melody is one voice, whichever way its stems go.
        for column in bar:
            if len(column) == 1:
                column[0]['voice'] = 1
    return out


_HYPHENS = '-_–—\u2010\u2011\u2212'
_VOICE_MARGIN_LABELS = frozenset({'soprano', 'alto', 'tenor', 'bass', 'sop.', 'ten.', 's.', 'a.', 't.', 'b.', 's', 'a', 't', 'b'})
_FOOTER_PHRASES = (
    '©', 'copyright', 'rights reserved', 'all other rights', 'permission is granted',
    'duplicate for', 'liturgical use', 'department of liturgical', 'www.', 'http://', 'https://',
    'oca.org', 'antiochian.org', 'antiochian orthodox', 'archdiocese of north america',
    'stanthonysmonastery', 'public domain', '.org/', '.com/', 'used by permission',
    'used with permission', 'pronounced:',
)


def _is_footer_row(row: list[dict]) -> bool:
    joined = ' '.join(w['text'] for w in row).strip().lower()
    if any(p in joined for p in _FOOTER_PHRASES):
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
        if word.get('fontname') == 'unknown' or '(cid:' in word.get('text', ''):
            continue
        clean_txt = ''.join(ch for ch in word.get('text', '') if not ('\ue000' <= ch <= '\uf8ff'))
        if not clean_txt.strip():
            continue
        raw_norm = normalize_lyric(clean_txt, word.get('fontname', ''))
        over = [staff for staff in staves if staff['bottom'] < word['bottom'] <= staff['bottom'] + WORDS_UNDER * staff['gap']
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
        for rkey, row in staff_rows:
            if _is_footer_row(row):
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
