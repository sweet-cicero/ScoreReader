"""Read articulations, ornaments, pauses, and navigation signs from music fonts."""
from __future__ import annotations

# Some PDF writers replace the character codes with glyph indices.
# Only the corresponding full Maestro and Anastasia font tables use these indices.
MAESTRO_GID = {
    15: 'symbol breath-mark', 16: 'symbol tenuto',
    33: 'symbol accent', 55: 'symbol fermata', 86: 'symbol fermata',
}
ANASTASIA_GID = {
    4: 'symbol caesura', 14: 'symbol breath-mark', 15: 'symbol tenuto', 32: 'symbol accent',
    55: 'symbol fermata', 79: 'symbol inverted-mordent', 87: 'symbol fermata',
}

# Contour hashes identify the symbols in subsets with arbitrary glyph indices.
GLYF_HASH_MAP = {
    '22510f9157d6': 'symbol caesura', '8f7e778b2b2e': 'symbol caesura',
    '59e32589532a': 'symbol segno', 'b1c00cfd3b04': 'symbol coda',
    '4470afef032b': 'symbol breath-mark', '6022ecdf3ac4': 'symbol breath-mark',
    'dc31dc93466c': 'symbol breath-mark', '000bb46a1fe1': 'symbol breath-mark',
    'ac136cff46df': 'symbol tenuto', '61dd01a95762': 'symbol tenuto',
    '5034e0d1dd50': 'symbol tenuto', 'f43069c76a6f': 'symbol tenuto',
    'ee1d05e2a114': 'symbol accent', '46ef9657bb43': 'symbol accent',
    '731d91b06949': 'symbol fermata', '94275577abfb': 'symbol fermata',
    '60ce8e66b7b5': 'symbol fermata', '109ea1a5b58b': 'symbol fermata',
    'd5a0d3cf538b': 'symbol fermata', '3cfe38b104f8': 'symbol fermata',
    'd86e86ccbe87': 'symbol inverted-mordent',
}

GLYPH_NAMES = {
    'scripts.' + name: 'symbol ' + mark for name, mark in {
        'ufermata': 'fermata', 'dfermata': 'fermata', 'sforzato': 'accent',
        'staccato': 'staccato', 'tenuto': 'tenuto', 'rcomma': 'breath-mark',
        'caesura.curved': 'caesura', 'caesura.straight': 'caesura',
        'trill': 'trill-mark', 'mordent': 'mordent', 'prall': 'inverted-mordent',
        'turn': 'turn', 'reverseturn': 'inverted-turn', 'segno': 'segno', 'coda': 'coda',
    }.items()
}

_SMUFL = {
    0xE045: 'dal-segno', 0xE046: 'da-capo', 0xE047: 'segno', 0xE048: 'coda', 0xE049: 'coda',
    0xE04A: 'segno', 0xE04B: 'segno',
    0xE4A0: 'accent', 0xE4A1: 'accent', 0xE4A2: 'staccato', 0xE4A3: 'staccato',
    0xE4A4: 'tenuto', 0xE4A5: 'tenuto',
    **dict.fromkeys(range(0xE4C0, 0xE4CE), 'fermata'),
    0xE4CE: 'breath-mark', 0xE4CF: 'breath-mark', 0xE4D0: 'breath-mark', 0xE4D5: 'breath-mark',
    **dict.fromkeys(range(0xE4D1, 0xE4D5), 'caesura'), 0xE4D7: 'caesura',
    0xE566: 'trill-mark', 0xE567: 'turn', 0xE568: 'inverted-turn',
    # MusicXML calls the zigzag without a vertical line an inverted mordent.
    0xE56C: 'inverted-mordent', 0xE56D: 'mordent', 0xE589: 'inverted-mordent',
    0x1D109: 'dal-segno', 0x1D10A: 'da-capo', 0x1D10B: 'segno', 0x1D10C: 'coda',
    0x1D110: 'fermata', 0x1D111: 'fermata', 0x1D112: 'breath-mark', 0x1D113: 'caesura',
    0x1D17B: 'accent', 0x1D17C: 'staccato', 0x1D17D: 'tenuto',
    0x1D196: 'trill-mark', 0x1D197: 'turn', 0x1D198: 'inverted-turn',
}
_COMBINED = {
    0xE4B0: ('accent', 'staccato'), 0xE4B1: ('accent', 'staccato'),
    0xE4B2: ('tenuto', 'staccato'), 0xE4B3: ('tenuto', 'staccato'),
    0xE4B4: ('tenuto', 'accent'), 0xE4B5: ('tenuto', 'accent'),
}
# The same legacy codes can also represent clefs, accidentals, flags, or noteheads
# in reencoded fonts. Use the advance in em units to distinguish these shapes.
_SONATA = {
    'U': ('fermata', 0.50, 0.74), 'u': ('fermata', 0.50, 0.74),
    '>': ('accent', 0.34, 0.48), '-': ('tenuto', 0.22, 0.32),
    ',': ('breath-mark', 0.13, 0.24), '"': ('caesura', 0.40, 0.56),
    '%': ('segno', 0.47, 0.64), 'm': ('inverted-mordent', 0.50, 0.86),
    'M': ('mordent', 0.50, 0.86), 'ﬁ': ('coda', 0.39, 0.66),
    'Þ': ('coda', 0.39, 0.66), 'Ù': ('trill-mark', 0.22, 0.90),
}
_LEGACY = ('Maestro', 'Petrucci', 'Anastasia', 'Sonata', 'EngraverFontSet', 'OpusStd', 'Opus', 'Vivo')


def _staccato(x: float, y: float, size: float, heads: list[dict]) -> bool:
    """A staccato dot aligns with the head. A duration dot stands to its right."""
    aligned = False
    space = size / 4
    for head in heads:
        dx = x - (head['x'] + head['wide'] / 2)
        dy = abs(y - head['y'])
        if 0.6 * space < dx < 2.5 * space and dy <= 0.85 * space:
            return False
        if abs(dx) < 0.36 * space and 0.85 * space <= dy <= 4.8 * space:
            aligned = True
    return aligned


def detect(page, music_fonts: set[str], signs: list[dict] | None = None) -> list[dict]:
    """Return symbol centers in PDF points from the upper left corner of the page."""
    marks = []
    seen = set()

    def add(mark: str, x: float, y: float) -> None:
        key = (mark, round(x, 1), round(y, 1))
        if key not in seen:
            seen.add(key)
            marks.append(dict(mark=mark, x=x, y=y))

    heads = []
    for sign in signs or ():
        if sign['kind'].startswith('symbol '):
            add(sign['kind'][7:], sign['x'] + sign['wide'] / 2, sign['y'])
        elif sign['kind'].startswith('head '):
            heads.append(sign)

    legacy = {name for name in music_fonts if name.split('+')[-1] in _LEGACY}
    for char in page.chars:
        text = char['text']
        if len(text) == 2 and 0xF000 <= ord(text[1]) <= 0xF0FF:
            text = text[1]
        if len(text) != 1:
            continue
        code = ord(text)
        name = char['fontname']
        if code < 0x10000 and name not in music_fonts:
            continue
        mark = _SMUFL.get(code)
        combined = _COMBINED.get(code)
        if mark is None and combined is None and name not in legacy:
            continue
        if 0xF000 <= code <= 0xF0FF:
            text = chr(code - 0xF000)
        if not mark and not combined and text not in _SONATA and text not in ('.', '*'):
            continue
        size = float(char['size'])
        if size <= 0:
            continue
        width = float(char['x1'] - char['x0'])
        x = float(char['x0']) + width / 2
        y = float(char['bottom'] - (char['matrix'][5] - char['y0']))
        if combined:
            for part in combined:
                add(part, x, y)
        elif mark:
            add(mark, x, y)
        elif 'Petrucci' in name and text in ('*', ',') and 0.65 <= width / size <= 0.70:
            add('fermata', x, y)
        elif text == '*':
            continue
        elif text == '.':
            if _staccato(x, y, size, heads):
                add('staccato', x, y)
        else:
            mark, low, high = _SONATA[text]
            if low <= width / size <= high:
                add(mark, x, y)
    return marks
