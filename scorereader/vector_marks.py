"""Read articulations, ornaments, pauses, and navigation signs from music fonts."""
from __future__ import annotations

# Some PDF writers replace the character codes with glyph indices.
# Only the corresponding full Maestro and Anastasia font tables use these indices.
MAESTRO_GID = {
    15: 'symbol breath-mark', 16: 'symbol tenuto',
    33: 'symbol accent', 55: 'symbol fermata', 86: 'symbol fermata-below',
}
ANASTASIA_GID = {
    4: 'symbol caesura', 14: 'symbol breath-mark', 15: 'symbol tenuto', 32: 'symbol accent',
    55: 'symbol fermata', 79: 'symbol inverted-mordent', 87: 'symbol fermata-below',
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
    '731d91b06949': 'symbol fermata', '94275577abfb': 'symbol fermata-below',
    '60ce8e66b7b5': 'symbol fermata', '109ea1a5b58b': 'symbol fermata-below',
    'd5a0d3cf538b': 'symbol fermata', '3cfe38b104f8': 'symbol fermata-below',
    'b89d22de4424': 'symbol breath-mark', 'a8d4221bd86d': 'symbol accent',
    'e817481fd73d': 'symbol accent', 'e916785e24d2': 'symbol caesura',
    'd40c5a304c03': 'symbol fermata', 'c20295516444': 'symbol fermata-below',
    '62333322b2e5': 'symbol fermata-below',
    'd86e86ccbe87': 'symbol inverted-mordent',
}

GLYPH_NAMES = {
    'scripts.' + name: 'symbol ' + mark for name, mark in {
        'ufermata': 'fermata', 'dfermata': 'fermata-below', 'sforzato': 'accent',
        'staccato': 'staccato', 'tenuto': 'tenuto', 'rcomma': 'breath-mark',
        'caesura.curved': 'caesura', 'caesura.straight': 'caesura',
        'trill': 'trill-mark', 'mordent': 'mordent', 'prall': 'inverted-mordent',
        'turn': 'turn', 'reverseturn': 'inverted-turn', 'segno': 'segno', 'coda': 'coda',
    }.items()
}
# A Type 1 Sonata subset gives each glyph a local code in its PDF Differences table.
GLYPH_NAMES.update({'accent': 'symbol accent', 'pause': 'symbol breath-mark'})

_SMUFL = {
    0xE045: 'dal-segno', 0xE046: 'da-capo', 0xE047: 'segno', 0xE048: 'coda', 0xE049: 'coda',
    0xE04A: 'segno', 0xE04B: 'segno',
    0xE4A0: 'accent', 0xE4A1: 'accent', 0xE4A2: 'staccato', 0xE4A3: 'staccato',
    0xE4A4: 'tenuto', 0xE4A5: 'tenuto', 0xE4AC: 'strong-accent', 0xE4AD: 'strong-accent-below',
    **dict.fromkeys(range(0xE4C0, 0xE4CE), 'fermata'),
    0xE4CE: 'breath-mark', 0xE4CF: 'breath-mark', 0xE4D0: 'upbow', 0xE4D5: 'breath-mark',
    **dict.fromkeys(range(0xE4D1, 0xE4D5), 'caesura'), 0xE4D7: 'caesura',
    0xE566: 'trill-mark', 0xE567: 'turn', 0xE568: 'inverted-turn',
    # MusicXML calls the zigzag without a vertical line an inverted mordent.
    0xE56C: 'inverted-mordent', 0xE56D: 'mordent', 0xE589: 'tremblement',
    0x1D109: 'dal-segno', 0x1D10A: 'da-capo', 0x1D10B: 'segno', 0x1D10C: 'coda',
    0x1D110: 'fermata', 0x1D111: 'fermata', 0x1D112: 'breath-mark', 0x1D113: 'caesura',
    0x1D17B: 'accent', 0x1D17C: 'staccato', 0x1D17D: 'tenuto', 0x1D17F: 'strong-accent',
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
    'U': ('fermata', 0.50, 0.74), 'u': ('fermata-below', 0.50, 0.74),
    '>': ('accent', 0.34, 0.48), '-': ('tenuto', 0.22, 0.32),
    ',': ('breath-mark', 0.13, 0.24), '"': ('caesura', 0.40, 0.56),
    '%': ('segno', 0.47, 0.64), 'm': ('inverted-mordent', 0.50, 0.86),
    'T': ('turn', 0.34, 0.90), 'ﬁ': ('coda', 0.39, 0.66),
    'Þ': ('coda', 0.39, 0.66), 'Ù': ('trill-mark', 0.22, 0.90),
}
_LEGACY = ('Maestro', 'Petrucci', 'Anastasia', 'Sonata', 'EngraverFontSet', 'OpusStd', 'Opus', 'Vivo')


_UPBOW_WIDTH = {'Maestro': .241, 'Anastasia': .229, 'EngraverFontSet': .206}


_OTHER = {
    'NWC2STDA': {'t': 'fermata-below', 'y': 'fermata', 'I': 'breath-mark'},
    'NWC2SwingD': {'t': 'fermata-below', 'y': 'fermata', 'I': 'breath-mark'},
    'Aloisen': {'²': 'fermata', '³': 'fermata-below'},
    'AloisenNew': {'²': 'fermata', '³': 'fermata-below'},
}

# Offsets from the baseline to the center of the embedded glyph bounds, in em units.
# PDF coordinates increase downward. The advance gives the horizontal center.
_OFFSET = {
    'Maestro': {'upbow': -.221, 'accent': -.153, 'tenuto': -.031, 'breath-mark': .082, 'segno': -.347, 'coda': -.240},
    'Anastasia': {'upbow': -.209, 'accent': -.131, 'breath-mark': .060, 'inverted-mordent': -.119},
    'Petrucci': {'accent': -.085, 'tenuto': -.025, 'breath-mark': .082},
    'EngraverFontSet': {'upbow': -.176, 'accent': -.098, 'tenuto': -.019},
    'Leland': {'accent': -.117, 'tenuto': .023, 'breath-mark': -.160},
    'Bravura': {'breath-mark': -.126},
    'NWC2STDA': {'breath-mark': .053},
    'Aloisen': {'strong-accent': -.2085},
}
_FERMATA = {'Petrucci': .192, 'OpusStd': .188, 'Bravura': .163, 'Leland': .184,
            'NWC2STDA': .096, 'NWC2SwingD': .096}


def _offset(font: str, mark: str) -> float:
    if mark in ('fermata', 'fermata-below'):
        return _FERMATA.get(font, .177) * (1 if mark == 'fermata-below' else -1)
    if mark == 'caesura' and font in _LEGACY:
        return -.254
    return _OFFSET.get(font, {}).get(mark, 0)


def _tenuto(x: float, y: float, size: float, heads: list[dict], vowels: list[tuple], digits: list[tuple]) -> bool:
    # A dash can cross a breve head or indicate a long vowel in the lyrics.
    for head in heads:
        if head['kind'] != 'head breve' or not head['x'] <= x <= head['x'] + head['wide']:
            continue
        # A second oversize dash forms a ledger line above or below a breve.
        limit = .5 * head['size'] if size > 1.6 * head.get('size', size) else .2 * head['wide']
        if abs(y - head['y']) < limit:
            return False
    # Some engravers print a tempo range such as 72-76 entirely in the music font.
    sides = {cx < x for cx, cy in digits if abs(x - cx) < .45 * size and abs(cy - y) < .06 * size}
    if len(sides) == 2:
        return False
    return not any(abs(x - cx) < .42 * height and .15 * height < cy - y < .96 * height
                   for cx, cy, height in vowels)


def _staccato(x: float, y: float, size: float, heads: list[dict]) -> bool:
    """A staccato dot aligns with the head. A duration dot stands to its right."""
    aligned = False
    space = size / 4
    for head in heads:
        dx = x - (head['x'] + head['wide'] / 2)
        dy = abs(y - head['y'])
        # A second voice can cover the dot with a notehead.
        if abs(dx) < 0.45 * space and dy < 0.35 * space:
            return False
        if 0.6 * space < dx < 2.5 * space and dy <= 0.85 * space:
            return False
        # A dot on the stem side can stand above the flag, offset toward the stem.
        if abs(dx) < 0.50 * space and 0.85 * space <= dy <= 5 * space:
            aligned = True
    return aligned


def _drawn_accents(lines, heads):
    """Find an open caret above a note when the PDF draws the arms as separate strokes."""
    rising, falling = [], []
    for line in lines:
        pts = line.get('pts', ())
        if len(pts) != 2 or not line.get('stroke'):
            continue
        (x, y), (end, bottom) = sorted(pts)
        height = abs(y - bottom)
        if 2 <= height <= 12 and .38 * height <= end - x <= .65 * height:
            (rising if y > bottom else falling).append((x, y, end, bottom))
    found = []
    for left, foot, x, y in rising:
        height = foot - y
        for tip, top, right, base in falling:
            if (abs(x - tip) > .12 * height or abs(y - top) > .1 * height or abs(foot - base) > .1 * height
                    or abs(x - left - (right - tip)) > .15 * height):
                continue
            cx, cy = (x + tip) / 2, (y + foot) / 2
            # Some drivers thicken each arm with several overlapping strokes.
            if any(abs(cx - a) < .25 * height and abs(cy - b) < .25 * height for a, b in found):
                break
            if any(.19 * head['size'] < height < .32 * head['size']
                   and abs(cx - head['x'] - head['wide'] / 2) < .9 * height
                   and 1.2 * height < head['y'] - cy < 7 * height for head in heads if head.get('size')):
                found.append((cx, cy))
            break
    return found


def _left_angles(lines, heads, marks):
    """Keep a short, left-pointing angle on one note opposite an earlier accent."""
    accents = [m for m in marks if m['mark'] == 'accent']
    if not accents:
        return
    upper, lower = [], []
    for line in lines:
        points = line.get('pts', ())
        if len(points) != 2 or not line.get('stroke'):
            continue
        (x, y), (end, tip) = sorted(points)
        width = end - x
        if 4 < width < 11 and .04 * width < abs(tip - y) < .6 * width:
            (upper if y > tip else lower).append((x, y, end, tip))
    for x, y, end, top in upper:
        width = end - x
        for start, base, right, bottom in lower:
            # The ends of a short crescendo line up. The two strokes here have different lengths.
            if (abs(start - x) > .1 * width or abs(base - y) > .14 * width
                    or not .3 < abs(right - end) < .2 * width
                    or not .35 * width < bottom - top < .85 * width):
                continue
            cx, cy = (x + start + end + right) / 4, (y + top + base + bottom) / 4
            if not any(2 * width < cx - a['x'] < 24 * width and abs(a['y'] - cy) < .4 * width for a in accents):
                continue
            if any(.3 * head['size'] < width < .5 * head['size']
                   and abs(head['x'] + .5 * head['wide'] - cx) < .4 * width
                   and .5 * width < abs(head['y'] - cy) < 5 * width for head in heads if head.get('size')):
                yield cx, cy
                break


def text_breaths(words: list[dict], staves: list[dict]) -> list[dict]:
    """Some scores use a large bold comma just above the top staff line."""
    marks = []
    for word in words:
        if word['text'] != ',' or 'bold' not in word.get('fontname', '').lower():
            continue
        x = (word['x0'] + word['x1']) / 2
        size = word['bottom'] - word['top']
        y = word['bottom'] - 0.22 * size
        if any(w is not word and abs(w['bottom'] - word['bottom']) < 0.12 * size
               and 0 <= word['x0'] - w['x1'] < 0.5 * size for w in words):
            continue
        for i, staff in enumerate(staves):
            top = staff['lines'][0]
            space = (staff['lines'][4] - top) / 4
            if (0 < 3 * space <= size <= 4.8 * space and staff['x0'] <= x <= staff['x1']
                    and -0.3 * space <= top - y <= 3 * space):
                marks.append(dict(mark='breath-mark', x=x, y=y, staff=i,
                                  box=[word['x0'], word['top'], word['x1'], word['bottom']]))
                break
    return marks


def pointers(chars: list[dict], staves: list[dict], signs: list[dict]) -> list[dict]:
    """Keep groups of asterisks and arrows as printed directions."""
    glyphs = []
    for c in chars:
        if c['text'] not in ('*', '\uf02a', '\uf0e8') or c['size'] <= 0:
            continue
        size = c['size']
        width = (c['x1'] - c['x0']) / size
        font = c['fontname'].split('+')[-1]
        if font == 'Maestro' and c['text'] in ('*', '\uf02a') and abs(width - .432) < .001:
            text, offset = '❉', .195
        elif font == 'Wingdings' and c['text'] == '\uf0e8' and abs(width - 1.067) < .003:
            text, offset = '➔', .36
        else:
            continue
        y = c['bottom'] - (c['matrix'][5] - c['y0']) - offset * size
        glyphs.append((y, c['x0'], c['x1'], size, text))
    groups = []
    for y, left, right, size, text in sorted(set(glyphs), key=lambda g: (g[1], g[0])):
        for index, (py, x0, x1, height, prior) in enumerate(groups):
            if prior[0] == text and abs(y - py) < .15 * height and abs(left - x1) < .18 * height:
                groups[index] = (min(py, y), x0, right, height, prior + text)
                break
        else:
            groups.append((y, left, right, size, text))
    marks = []
    for y, left, right, size, text in groups:
        arrow = text[0] == '➔'
        x = (left + right) / 2
        mark = dict(mark='proceed' if arrow else 'performance-note', text=text, x=x, y=y)
        if arrow:
            # An alternate line can follow a continuation arrow on the same page.
            rows = [i for i, staff in enumerate(staves) if staff['lines'][4] < y
                    and staff['x0'] + .7 * (staff['x1'] - staff['x0']) < x <= staff['x1'] + size]
            if not rows:
                continue
            i = rows[-1]
            mark.update(staff=i, target_x=staves[i]['x1'], after_note=True)
        elif y > staves[-1]['lines'][4] + 2 * size:
            mark.update(staff=len(staves) - 1, target_x=staves[-1]['x1'], after_note=True)
        else:
            # An asterisk beside an editorial accidental refers to the same note.
            nearby = [s['x'] + s['wide'] / 2 for s in signs if s.get('parentheses') and s['kind'] == 'sharp'
                      and abs(s['y'] - y) < .4 * size and abs(s['x'] + s['wide'] / 2 - x) < size]
            if len(nearby) == 1:
                mark['target_x'] = nearby[0]
        marks.append(mark)
    return marks


def detect(page, music_fonts: set[str], signs: list[dict] | None = None) -> list[dict]:
    """Return symbol centers in PDF points from the upper left corner of the page."""
    marks = []
    seen = set()
    heads = []
    vowels = []
    digits = []
    symbols = {}

    def add(mark: str, x: float, y: float, font: str, size: float) -> None:
        if mark == 'tenuto' and not _tenuto(x, y, size, heads, vowels, digits):
            return
        y += size * _offset(font, mark)
        inverted = mark in ('fermata-below', 'strong-accent-below')
        if inverted:
            mark = mark.removesuffix('-below')
        upbow = mark == 'upbow'
        if upbow:
            # A V overprinted on a notehead cannot indicate a break between words.
            if any(h['x'] <= x <= h['x'] + h['wide'] and abs(h['y'] - y) < .14 * size for h in heads):
                return
            mark = 'breath-mark'
        key = (mark, round(x, 1), round(y, 1))
        if key not in seen:
            seen.add(key)
            marks.append(dict(mark=mark, x=x, y=y))
            if upbow:
                marks[-1].update(shape='upbow', placement='above')
            if mark in ('fermata', 'strong-accent'):
                # A mark between systems can lie closer to the other staff.
                marks[-1]['placement'] = 'below' if inverted else 'above'
            if inverted and mark == 'fermata':
                marks[-1]['fermata_inverted'] = True

    for sign in signs or ():
        if sign['kind'].startswith('symbol '):
            symbols[sign['x'], sign['y'], sign['wide']] = sign
        elif sign['kind'].startswith('head '):
            heads.append(sign)

    fonts = {name: name.split('+')[-1] for name in music_fonts}
    for char in page.chars:
        # Anonymous Sonata subsets retain private character codes and the notehead advance.
        name = char['fontname']
        if name in fonts and char['text'] in ('\uf0cf', '\uf0fa') and char['size'] > 0:
            advance = (char['x1'] - char['x0']) / char['size']
            if fonts[name] not in _LEGACY and fonts[name] not in _OTHER:
                if .288 <= advance <= .294:
                    fonts[name] = 'Petrucci'
                elif .316 <= advance <= .320:
                    fonts[name] = 'Maestro'
        code = ord(char['text']) if len(char['text']) == 1 else 0
        if 0x30 <= code <= 0x39 or 0xF030 <= code <= 0xF039 or 0xE080 <= code <= 0xE089:
            digits.append(((char['x0'] + char['x1']) / 2, char['bottom'] - (char['matrix'][5] - char['y0'])))
        if char['fontname'] not in fonts and len(char['text']) == 1 and char['text'] in 'aeiouyAEIOUY':
            vowels.append(((char['x0'] + char['x1']) / 2, char['bottom'] - (char['matrix'][5] - char['y0']),
                           char['size']))
    for char in page.chars:
        text = char['text']
        font = fonts.get(char['fontname'], '')
        if len(text) == 2 and 0xF000 <= ord(text[1]) <= 0xF0FF:
            text = text[1]
        code = ord(text) if len(text) == 1 else 0
        # Some PDF writers put only the two fermatas in a separate font.
        if (heads and code in (0xF055, 0xF075) and char['fontname'].startswith('CIDFont+') and char['size'] > 0
                and round(1000 * (char['x1'] - char['x0']) / char['size']) == (662 if code == 0xF055 else 664)):
            font = 'Maestro'
        if code < 0x10000 and not font:
            continue
        if 0xF000 <= code <= 0xF0FF:
            text = chr(code - 0xF000)
        meter_comma = font == 'FinaleMaestro' and code == 0xE096
        if (not symbols and not meter_comma and code not in _SMUFL and code not in _COMBINED and font not in _OTHER
                and text not in _SONATA and text not in ('.', '*', '≤', '~')):
            continue
        y = float(char['bottom'] - (char['matrix'][5] - char['y0']))
        size = float(char['size'])
        if size <= 0:
            continue
        width = float(char['x1'] - char['x0'])
        x = float(char['x0']) + width / 2
        # A known glyph shape takes priority over a reused character code.
        sign = symbols.pop((char['x0'], y, width), None)
        if sign:
            add(sign['kind'][7:], x, y, sign.get('symbol_font', font), size)
        elif font == 'Maestro' and text == '~' and abs(width / size - .286) < .001:
            # Keep the printed wave. The same sign can separate two metronome speeds.
            if (any(abs(h['x'] + h['wide'] / 2 - x) < .25 * size and .3 * size < h['y'] - y < 1.8 * size
                    for h in heads)
                    and not any(abs(cx - x) < size and abs(cy - y) < .2 * size for cx, cy in digits)
                    and not any(len(c['text']) == 1 and c['text'] in 'º¡™£¢∞§¶•ª'
                                and abs(c['x0'] - x) < size
                                and abs(c['bottom'] - (c['matrix'][5] - c['y0']) - y) < .2 * size
                                for c in page.chars)):
                add('single-wave', x, y, font, size)
        elif meter_comma:
            # A meter comma above the staff can indicate a breath after a note.
            if (abs(width / size - .165) < .002
                    and any(s['kind'] in ('clef G', 'clef G8') and s['x'] < x
                            and .75 < (s['y'] - y) / size < 1.25 for s in signs or ())
                    and any(.2 < (x - h['x'] - h['wide'] / 2) / size < 2
                            and .15 < (h['y'] - y) / size < 1.9 for h in heads)
                    and not any(abs(cx - x) < .6 * size and abs(cy - y) < .35 * size for cx, cy in digits)):
                add('breath-mark', x, y + .0055 * size, font, size)
        elif code in _COMBINED:
            for part in _COMBINED[code]:
                add(part, x, y, font, size)
        elif code in _SMUFL:
            mark = _SMUFL[code]
            if mark == 'fermata' and code % 2:
                mark = 'fermata-below'
            add(mark, x, y, font, size)
        elif font == 'Aloisen' and text == 'Â' and abs(width / size - .265) < .002:
            add('strong-accent', x, y, font, size)
        elif font in _OTHER:
            mark = _OTHER[font].get(text)
            if mark:
                add(mark, x, y, font, size)
        elif font in _LEGACY:
            if text == '≤' and font in _UPBOW_WIDTH and abs(width / size - _UPBOW_WIDTH[font]) < .002:
                add('upbow', x, y, font, size)
            elif font == 'Petrucci' and text in ('*', ',') and .65 <= width / size <= .70:
                add('fermata' if text == '*' else 'fermata-below', x, y, font, size)
            elif text == '.' and _staccato(x, y, size, heads):
                add('staccato', x, y, font, size)
            elif text in _SONATA:
                mark, low, high = _SONATA[text]
                if low <= width / size <= high:
                    add(mark, x, y, font, size)
    for x, y in _drawn_accents(getattr(page, 'lines', ()), heads):
        add('strong-accent', x, y, '', 0)
    for sign in symbols.values():
        add(sign['kind'][7:], sign['x'] + sign['wide'] / 2, sign['y'], '', sign.get('size', 0))
    for x, y in _left_angles(getattr(page, 'lines', ()), heads, marks):
        add('left-angle', x, y, '', 0)
    return marks
