"""Read a beat unit and a numeric tempo as one score direction."""
from __future__ import annotations

import re
from fractions import Fraction

_BEATS = {'𝅝': ('whole', 1), '𝅗𝅥': ('half', 2), '♩': ('quarter', 4), '♪': ('eighth', 8)}


def tempo(text: str) -> tuple[str, bool, Fraction, str]:
    """Return the beat name, dot, duration in whole notes, and beats per minute."""
    match = re.fullmatch(r'([𝅝𝅗𝅥♩♪])(\.?) = ([1-9][0-9]{0,2}(?:[-–][1-9][0-9]{0,2})?)', text)
    if not match:
        raise ValueError(f'Invalid metronome mark {text!r}. Give the beat and a positive tempo.')
    name, denominator = _BEATS[match[1]]
    dotted = bool(match[2])
    beat = Fraction(3, 2 * denominator) if dotted else Fraction(1, denominator)
    return name, dotted, beat, match[3]


def _direction(staves: list[dict], box: list[float], text: str) -> dict | None:
    left, top, right, bottom = box
    x, y = (left + right) / 2, (top + bottom) / 2
    for index, staff in enumerate(staves):
        lines = staff.get('rows') or staff['lines']
        space = (lines[4] - lines[0]) / 4
        if space <= 0 or not staff['x0'] - 3 * space <= x <= staff['x1'] + 2 * space:
            continue
        if 0.1 * space < lines[0] - y <= 16 * space:
            opening = index == 0 and left <= staff['x0'] + 4 * space
            return dict(mark='metronome', x=x, y=y, box=box, text=text, staff=index, opening=opening,
                        target_x=staff['x0'] if opening else left)
    return None


# SMuFL has separate codes for the two stem directions of a metronome note.
_GLYPHS = {'\ueca2': '𝅝', '\ueca3': '𝅗𝅥', '\ueca4': '𝅗𝅥', '\ueca5': '♩', '\ueca6': '♩',
           '\ueca7': '♪', '\ueca8': '♪', '𝅘𝅥': '♩', '𝅘𝅥𝅮': '♪', **{char: char for char in _BEATS}}
_LETTERS = {'q': '♩', 'h': '𝅗𝅥', 'e': '♪', 'w': '𝅝'}


def _unpack(text: str) -> str:
    if len(text) == 1 and 0xf000 <= ord(text) < 0xf100:
        return chr(ord(text) - 0xf000)
    return text


def _beat(char: dict, fonts: set) -> str | None:
    glyph = char['text']
    if glyph in _GLYPHS:
        return _GLYPHS[glyph]
    font = char['fontname']
    if font in fonts or glyph != _unpack(glyph) or re.search(r'Maestro|Petrucci|EngraverText|Anastasia|Vivo', font, re.I):
        return _LETTERS.get(_unpack(glyph))
    return None


def vector(chars: list[dict], music_fonts: set, staves: list[dict]) -> list[dict]:
    """Join a music glyph with digits from a separate text font."""
    marks = []
    for eq in chars:
        if eq['text'] not in ('=', '\uf03d', '\uf0f2') or 'Anastasia' in eq['fontname']:
            continue
        x, y, size = eq['x0'], eq['bottom'], eq['size']
        if size < 1:
            continue
        # The reported baseline of a music font can differ by one em from the text baseline.
        beats = [(c['x0'], c, beat) for c in chars if x - 2.2 * size <= c['x0'] < x
                 and abs(c['bottom'] - y) < max(c['size'], 1.7 * size) and (beat := _beat(c, music_fonts))]
        # Some Finale fonts combine the quarter note and equals sign in one glyph.
        if eq['text'] == '\uf0f2':
            beats = [(x, eq, '♩')]
        if not beats:
            continue
        left, note, beat = max(beats, key=lambda b: b[0])
        if any(left < c['x0'] < x and c['text'] in ('.', '\uf02e', '\uecb7')
               and abs(c['bottom'] - note['bottom']) < 0.5 * size for c in chars):
            beat += '.'
        digits = sorted((c for c in chars if x < c['x0'] <= x + 7 * size and abs(c['bottom'] - y) <= 0.5 * size
                         and (c['fontname'] not in music_fonts or c['fontname'] == eq['fontname'])
                         and _unpack(c['text']).strip()), key=lambda c: c['x0'])
        right = eq['x1']
        rate = ''
        for c in digits:
            digit = _unpack(c['text'])
            if c['x0'] - right > 0.9 * size or not re.fullmatch(r'[0-9–-]', digit):
                break
            rate += digit
            right = c['x1']
        if not re.fullmatch(r'[1-9][0-9]{1,2}(?:[-–][1-9][0-9]{1,2})?', rate):
            continue
        mark = _direction(staves, [left, eq['top'], right, y], f'{beat} = {rate}')
        if mark:
            marks.append(mark)
    return marks
