"""Find printed metronome marks in the visible PyMuPDF character stream."""
from __future__ import annotations

import re

_BEATS = {'♩': '♩', '𝅘𝅥': '♩', '♪': '♪', '𝅘𝅥𝅮': '♪', '𝅝': '𝅝', '𝅗𝅥': '𝅗𝅥',
          '\ueca2': '𝅝', '\ueca3': '𝅗𝅥', '\ueca4': '𝅗𝅥', '\ueca5': '♩', '\ueca6': '♩',
          '\ueca7': '♪', '\ueca8': '♪', '\uf0f2': '♩='}
_LETTERS = {'h': '𝅗𝅥', 'q': '♩', 'w': '𝅝', 'e': '♪'}
_FONTS = ('Maestro', 'Petrucci', 'EngraverText', 'Vivo', 'Anastasia')
_ITALIC_NUMBER = {'º': '0', '¡': '1', '™': '2', '£': '3', '¢': '4',
                  '∞': '5', '§': '6', '¶': '7', '•': '8', 'ª': '9'}
# Maestro uses the low bytes of these private codes for its italic tempo digits.
_PRIVATE_NUMBER = dict(zip((0xf0bc, 0xf0c1, 0xf0aa, 0xf0a3, 0xf0a2, 0xf0b0, 0xf0a4, 0xf0a6, 0xf0a5, 0xf0bb), '0123456789'))
_TEMPO = re.compile(r'([𝅝𝅗𝅥♩♪]\.?)=((?:ca?\.?)?)([1-9]\d{1,2}(?:[–~-][1-9]\d{1,2})?)(?!\d)')


def tempo_marks(spans: list[dict]) -> list[dict]:
    """Use the baseline of the beat glyph to reconstruct a printed equation."""
    limits = []
    for span in spans:
        glyphs = span['chars']
        if len(glyphs) < 16 or glyphs[0][0] != ord('n') or span.get('type') == 3 or not span.get('opacity', 1):
            continue
        text = ''.join(chr(c[0]) for c in glyphs).strip()
        if re.fullmatch(r'no (?:faster|slower) than [1-9]\d{1,2}', text):
            limits.append((*glyphs[0][2], glyphs[-1][3][2], text))
    if not limits and not any(code in (61, 187, 218, 0xf03d, 0xf0bb, 0xf0c8, 0xf0f2) for span in spans for code, _, _, _ in span['chars']):
        return []
    chars, beats, tails = [], [], []
    for span in spans:
        if span.get('type') == 3 or not span.get('opacity', 1) or span['size'] < 1:
            continue
        glyphs = span['chars']
        if len(glyphs) >= 9 and glyphs[0][0] == ord('o'):
            phrase = ''.join(chr(c[0]) for c in glyphs).strip()
            if phrase in ('or slower', 'or faster'):
                tails.append((*glyphs[0][2], glyphs[-1][3][2], phrase))
        for code, _, (x, y), box in glyphs:
            private = 0xf000 <= code < 0xf100
            ch = chr(code & 255 if private else code)
            # Anastasia prints a staff segment at the equals sign code.
            if ch == '=' and span['font'].startswith('Anastasia'):
                continue
            beat = _BEATS.get(chr(code))
            if code == 169 and span['font'].startswith('Maestro'):
                beat = '♩'
            if span['font'].startswith(('Maestro', 'Petrucci')):
                if code == 218:
                    beat = '♩='
                if code == 0xf0c8:
                    ch = '='
                elif private:
                    ch = _PRIVATE_NUMBER.get(code, ch)
                else:
                    ch = _ITALIC_NUMBER.get(ch, ch)
            if not beat and (private or span['font'].startswith(_FONTS)):
                beat = _LETTERS.get(ch)
            if beat:
                beats.append((x, y, span['size'], beat))
                chars.append((x, y, box[2], beat))
            elif ch == 'k' and span['font'].startswith('Petrucci'):
                chars.append((x, y, box[2], '.'))
            elif ch == '»' and span['font'].startswith(('Maestro', 'Petrucci')):
                chars.append((x, y, box[2], '='))
            elif ch in 'ca=.-–~0123456789\uecb7':
                chars.append((x, y, box[2], '.' if ch == '\uecb7' else ch))
    entries = {}
    for x, y, size, beat in beats:
        for left, baseline, right, text in limits:
            if 0 < left - x <= 1.5 * size and abs(baseline - y) <= 0.2 * size and beat != '♩=':
                label = beat + ' ' + text
                entries[round(x, 1), round(y, 1), label] = dict(
                    mark='metronome', text=label, x=round((x + right) / 2, 2),
                    y=round(y - 0.24 * size, 2), size=round(size, 2))
        row = sorted({c for c in chars if x < c[0] <= x + 8 * size and abs(c[1] - y) < 0.27 * size})
        text = beat
        ends = [x] * len(beat)
        for left, _, right, ch in row:
            if left - ends[-1] > 1.35 * size:
                break
            text += ch
            ends.append(right)
        match = _TEMPO.match(text)
        if not match and (relation := re.match(r'([𝅝𝅗𝅥♩♪]\.?)=([𝅝𝅗𝅥♩♪]\.?)', text)):
            label = f'{relation[1]} = {relation[2]}'
            end = ends[relation.end() - 1]
            entries[round(x, 1), round(y, 1), label] = dict(
                mark='metronome', text=label, x=round((x + end) / 2, 2),
                y=round(y - 0.24 * size, 2), size=round(size, 2))
        if match:
            end = ends[match.end() - 1]
            rate = (match[2].rstrip('.') + '. ' if match[2] else '') + match[3]
            for left, baseline, right, phrase in tails:
                if -0.1 * size <= left - end < size and abs(baseline - y) < 0.4 * size:
                    rate += ' ' + phrase
                    end = right
                    break
            center = (x + end) / 2
            label = f'{match[1]} = {rate}'
            entries[round(x, 1), round(y, 1), label] = dict(
                mark='metronome', text=label, x=round(center, 2), y=round(y - 0.24 * size, 2), size=round(size, 2))
    return list(entries.values())
