"""Collect independent, partial PDF references with PyMuPDF.

Run with a local copy of each library and the optional pymupdf package.
Coordinates use PDF points from the upper left corner. Page numbers start at one.
A partial reference can identify missed symbols. It cannot establish precision or
prove that a page has no marks. Review ambiguous signs against the printed page.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import re

from bench import reserved_pages
from bench.metronome_reference import tempo_marks

# SMuFL 1.4, tables for articulation, holds, common ornaments, repeats and accidentals.
_SMUFL = {
    0xE045: 'dal-segno', 0xE046: 'da-capo', 0xE047: 'segno', 0xE048: 'coda',
    0xE049: 'coda', 0xE04A: 'segno', 0xE04B: 'segno',
    0xE4A0: 'accent', 0xE4A1: 'accent', 0xE4A2: 'staccato', 0xE4A3: 'staccato',
    0xE4A4: 'tenuto', 0xE4A5: 'tenuto', 0xE4AC: 'strong-accent', 0xE4AD: 'strong-accent',
    **dict.fromkeys(range(0xE4C0, 0xE4CE), 'fermata'),
    **dict.fromkeys(range(0xE4CE, 0xE4D1), 'breath-mark'),
    **dict.fromkeys(range(0xE4D1, 0xE4D5), 'caesura'),
    0xE4D5: 'breath-mark', 0xE4D7: 'caesura',
    0xE566: 'trill-mark', 0xE567: 'turn', 0xE568: 'inverted-turn',
    0xE56C: 'inverted-mordent', 0xE56D: 'mordent', 0xE589: 'tremblement',
    0xE260: 'flat', 0xE261: 'natural', 0xE262: 'sharp',
    0xE050: 'treble', 0xE052: 'treble', 0xE062: 'bass',
    **dict.fromkeys((0xE0A0, 0xE0A2, 0xE0A3, 0xE0A4, 0xF4BC, 0xF4BD, 0xF4BE), 'head'),
}
_SMUFL_FONTS = {'Bravura', 'Leland', 'FinaleMaestro', 'FinaleLegacy', 'MScore'}
_LEGACY_FONTS = {'Maestro', 'Petrucci', 'Anastasia', 'EngraverFontSet', 'Vivo', 'Opus', 'OpusStd'}
_LEGACY = {
    '&': 'treble', 'V': 'treble', '?': 'bass', '#': 'sharp', 'b': 'flat', 'n': 'natural',
    '∀': 'sharp', 'α': 'flat', 'µ': 'natural', 'U': 'fermata', 'u': 'fermata',
    ',': 'breath-mark', '"': 'caesura', '-': 'tenuto', '>': 'accent',
    **dict.fromkeys('œ˙wWϖ', 'head'),
}
_OTHER = {
    'EngraverFontExtras': {'j': 'flat-up', 'L': 'sharp-down', 'A': 'flat', 'a': 'sharp'},
    'Aloisen': {'²': 'fermata', '³': 'fermata', '!': 'sharp', '&': 'sharp', '"': 'flat',
                '#': 'natural', '(': 'natural', 't': 'head', '|': 'head', 'A': 'head',
                '\uf080': 'treble', '\uf081': 'bass'},
    'NWC2STDA': {'t': 'fermata', 'y': 'fermata', 'I': 'breath-mark', 'd': 'sharp', 'e': 'natural',
                 'f': 'flat', 'a': 'treble', 'b': 'bass', 'i': 'head', 'j': 'head', 'k': 'head'},
    'Sonata': {'♭': 'flat', '♯': 'sharp', '♮': 'natural'},
    'Bach': {'!': 'sharp'},
}
# These subsets use U+FFFD for all glyphs. Advances are in thousandths of an em.
# For anonymous fonts, require a clef and noteheads before using these values.
_SUBSET_WIDTHS = {
    'MaestroSubset': {708: 'treble', 709: 'treble', 723: 'bass', 319: 'head', 328: 'head',
                      209: 'flat', 210: 'flat', 236: 'sharp', 198: 'natural', 435: 'natural',
                      662: 'fermata'},
    'Emmentaler': {641: 'treble', 670: 'bass', 671: 'bass', 329: 'head', 346: 'head',
                   498: 'head', 501: 'head', 274: 'sharp', 275: 'sharp'},
    'Anastasia': {611: 'treble', 687: 'bass', 300: 'head', 412: 'head', 198: 'flat',
                  224: 'sharp', 658: 'fermata'},
}
_FONTS = _SMUFL_FONTS | _LEGACY_FONTS | _OTHER.keys() | _SUBSET_WIDTHS.keys()
_ARROWS = {'flat-up': 'flat', 'sharp-down': 'sharp'}
_ACCIDENTALS = {'sharp', 'flat', 'natural', *_ARROWS}
_TERMS = {
    'allamarcia': 'alla-marcia', 'andant': 'andante', 'raggiante': 'raggiante',
    'allegro': 'allegro', 'andante': 'andante', 'moderato': 'moderato',
    'presto': 'presto', 'allegretto': 'allegretto', 'adagio': 'adagio', 'andantino': 'andantino',
    'largo': 'largo', 'lento': 'lento', 'maestoso': 'maestoso', 'marcato': 'marcato',
    'rall': 'rallentando', 'rallentando': 'rallentando', 'piumosso': 'piu-mosso', 'menomosso': 'meno-mosso',
    'ritardando': 'ritardando', 'ritard': 'ritardando', 'rit': 'ritardando',
    'accel': 'accelerando', 'accelerando': 'accelerando', 'atempo': 'a-tempo',
    'allarg': 'allargando', 'allargando': 'allargando', 'conmotto': 'con-moto',
    'intempo': 'in-tempo', 'tempoio': 'tempo-primo',
    'dolce': 'dolce', 'espressivo': 'espressivo', 'espress': 'espressivo', 'espr': 'espressivo',
    'agitato': 'agitato', 'cantabile': 'cantabile', 'segno': 'segno', 'coda': 'coda', 'tocoda': 'to-coda',
    'legato': 'legato', 'tranquillo': 'tranquillo', 'sostenuto': 'sostenuto',
    'dc': 'da-capo', 'ds': 'dal-segno', 'dacapo': 'da-capo', 'dalsegno': 'dal-segno',
    'fine': 'fine', 'dcalfine': 'da-capo-al-fine', 'dsalfine': 'dal-segno-al-fine',
    'dcalcoda': 'da-capo-al-coda', 'dsalcoda': 'dal-segno-al-coda',
}
_PHRASE = re.compile(
    r'\b(?:d\s*\.\s*[cs]\.(?:\s*al\s*(?:fine|coda)\b)?|'
    r'(?:presto|allegretto|adagio|andantino|largo|lento|maestoso|marcato|'
    r'rall(?:entando)?|(?:pi[uù]|meno)\s+mosso)\b\.?|'
    r'(?:alla\s+marcia|raggiante|allegro|andante?|moderato|rit(?:ard(?:ando)?)?|accel(?:erando)?|a\s+tempo|'
    r'in\s+tempo|tempo\s+io|allarg(?:ando)?|con\s+motto|'
    r'agitato|dolce|espr(?:ess(?:ivo)?)?|cantabile|legato|tranquillo|sostenuto|'
    r'segno|(?:to\s+)?coda|da\s+capo|dal\s+segno|fine)\b\.?)',
    re.I,
)
_MODIFIER = re.compile(r'\b(?:poco a poco|poco|molto|sempre|gradual)\s+$', re.I)
_REPEAT = re.compile(
    r'[\[(]?\s*repeat(?:\s+(?:as\s+(?:needed|necessary)|(?:two|three|four|\d+)(?: more)? times|'
    r'first verse and refrain|after each (?:verse|of the following verses)|after the next two petitions|'
    r'the one above|the (?:previous|same|first) (?:sticheron|idiomelon)))?[.,:]?\s*[\])]?', re.I,
)
_REPEAT_TITLE = re.compile(r'\(?repeat\s+the\s+(?:[\w-]+\s+){0,4}[\w-]+[,.:)]?', re.I)
# A quotation can continue on the next line. Use the first line as the anchor.
_REPEAT_QUOTE = re.compile(r'(?:(?:clergy|choir)\s+)?repeat:?\s*[“"][^”"]+[”"]?', re.I)
_REPEAT_CUE = re.compile(
    r'\(?\brepeat\s+(?:(?:idiomelon|prosomion)\s+\d+,|the previous idiomelon:|the preceding sticheron[,:]'
    r'|the above sticher(?:on|a)[,:]|(?:first|second|third|fourth) sticheron:|the refrain)?'
    r'\s*[“"][^”"]+[”"](?:\s+above\))?'
    r'|\brepeat\s+(?:idiomelon|prosomion)\s+\d+\.?(?=\s*$)', re.I,
)
_SINGING = re.compile(
    r'sing (?:the )?(?:fourth|fifth|sixth|[4-9]th) time(?: only)?|(?:sing|sung) (?:after each (?:psalm )?verse'
    r'|before and after the (?:gospel reading|reading of the gospel))'
    r'|repeat as (?:necessary|needed) alternating with (?:the )?verses(?: below)?'
    r'|repeat [a-z0-9]+ times for a total of [a-z0-9]+', re.I)
_REPEAT_COUNT = re.compile(r'\((?:twice|thrice)(?: without a verse in between)?\)|(?:twice|thrice):?', re.I)
_REPEAT_FACTOR = re.compile(r'(\()?([x×]\s*[1-9]\d?|[1-9]\d?\s*[x×])(?(1)\))', re.I)
_PART_PASSES = re.compile(r'(?:choir: first and third|clergy: second and fourth) time', re.I)
_SHORT_COUNT = re.compile(
    r'(?:^\s*(?:(?:prokeimenon,|refrain:)\s+)?|[-–]\s*|\btone\s+\d+[:,]\s*|\bverse\s+\d+\s*)'
    r'((?:\(\s*)?(?:sing|sung)\s+(?:twice|thrice)\)?|(?:1st and 2nd|first and second) times)\s*$', re.I)
_SUNG_COUNT = re.compile(
    r'(?:^\s*|[-–]\s*|\btone\s+\d+[:,]\s*|\bverse\s+\d+\s*)'
    r'(\(?(?:sing|sung)(?:\s+first\s+part)?\s+(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+times\)?)'
    r'(?:\s+\((quickly|slowly)\))?\s*$', re.I)
_REPEAT_TIMES = re.compile(r'(?:repeat\s+)?\d+\s+times(?:,\s+quickly,\s+when\s+singing\s+\d+\s+LHMs\.'
                           r'|\s+\(final time [\w ]+\))', re.I)
_ENGLISH_TEMPO = {
    'steady march like tempo',
    'dynamic', 'dynamic crisp', 'dynamic joyful', 'dynamic with life', 'dynamic with much life',
    'moving', 'sustained', 'gentle then build',
    'with life', 'crisp with life', 'crisp', 'gentle', 'distinctly', 'delicately',
    'more quickly', 'still slower', 'fervently', 'more fervently', 'with vigor rhythm strongly marked',
    'dont hurry', 'in a brisk 4', 'beat halves',
    'evenly', 'evenly with forward motion', 'festively', 'with energy', 'not hurriedly', 'tranquil',
    'with joyful dignity', 'sing softly as though spoken', 'with awe and wonder', 'with gentle joy',
    'serenely', 'simply', 'stately', 'tenderly', 'with a bright serenity', 'with spirit',
    'intonation', 'spoken rhythm', 'recitative', 'slowly peacefully', 'not too slow with motion',
    'not fast', 'not too slowly', 'slowly', 'with motion', 'with stately motion',
    'with expression', 'freely and boldly',
    'calmly', 'calmly but not too slowly', 'lively', 'joyfully', 'joyously',
    'gently', 'gently flowing', 'flowing', 'quietly flowing', 'fluidly',
    'majestically', 'reverently', 'with reverence', 'quicker', 'a little faster', 'gently slower',
    'slow', 'very slow', 'slower', 'slightly slower', 'a little slower', 'rather slowly',
    'more slowly', 'very slowly', 'not slowly', 'moderately slow', 'faster', 'fast', 'not too fast',
    'a little quicker', 'quicker in unison', 'quickly', 'quietly', 'brightly', 'smoothly',
    'very gently', 'more lively', 'with joy', 'more majestic', 'sung freely', 'sing slowly',
    'sing slowly twice', 'slowly and reverently', 'slowly and quietly reverently',
    'slowly solemnly with reverence', 'slowly solemnly with great reverence', 'not too fast smoothly',
    'jubilantly twice as fast', 'very slowly continuously flowing', 'may be sung slightly faster',
    'broaden', 'broad and majestic', 'sung slowly', 'quickly with no ritard', 'maestoso slowly',
    'rather quickly', 'sung quickly', 'simply joyously', 'sweetly not too fast',
    'simply not too fast', 'gently joyfully', 'meditatively joyfully', 'gently not too fast',
    'meditatively moderate tempo', 'chant like',
    'joyously but not too fast', 'gently and evenly',
    'very fast', 'briskly', 'calmly and unhurriedly', 'slowly and softly', 'quietly but with intensity',
    'majestic', 'brisk quarters', 'brisk rhythmic', 'joyous',
    'may be sung somewhat faster', 'with joyful vigor', 'allegretto gently and not too fast',
    'with majesty not too fast', 'with dignity', 'with animation', 'with majesty',
}
_TEMPO_PREFIX = re.compile(
    r'^(?:(?:vers?e|stichos|prosomion|idiomelon|glory|both now|after psalm)\b.*?[\s,–-]+'
    r'|.*?\btone\s+\d+[\s,–-]*|\d+\.?\s*)'
    r'(?=\(?(?:very\s+)?(?:fast|slow|slower|quicker|quickly)\b)', re.I,
)
_TEMPO_SUFFIX = re.compile(r'(?:[\s,–-]+tone\s+\d+|\s+\(suggested tempo)$', re.I)
_ISON_SIGNS = {'#': 'sharp', '♯': 'sharp', '♮': 'natural', 'b': 'flat', '♭': 'flat'}


def _glyph(font: str, code: int, width: float) -> str | None:
    """Check the advance in em units for subset fonts that reuse a code."""
    if font == 'FinaleMaestro' and 0xF5D5 <= code <= 0xF5D7:
        # These private glyphs include both parentheses.
        return ('flat', 'natural', 'sharp')[code - 0xF5D5]
    if font == 'FinaleMaestro' and code == 0xE096 and round(width * 1000) == 165:
        return 'breath-mark'
    if font in _SMUFL_FONTS:
        return _SMUFL.get(code)
    if font in _SUBSET_WIDTHS and code == 0xFFFD:
        return _SUBSET_WIDTHS[font].get(round(width * 1000))
    ch = chr(code - 0xF000 if 0xF000 <= code <= 0xF0FF else code)
    if font == 'Sonata' and code == 0xFFFD:
        return {611: 'treble', 300: 'head', 417: 'accent', 182: 'breath-mark'}.get(round(width * 1000))
    if ch == '≤' and round(width * 1000) in {'Maestro': (241, 242), 'Anastasia': (229,),
                                              'EngraverFontSet': (206,)}.get(font, ()):
        return 'breath-mark'
    if font == 'Aloisen' and ch == 'Â' and abs(width - 0.265) < 0.002:
        return 'strong-accent'
    if font == 'Bach' and round(width * 1000) != 336:
        return None
    if font in _OTHER:
        return _OTHER[font].get(chr(code)) or _OTHER[font].get(ch)
    if font not in _LEGACY_FONTS:
        return None
    if code in (0xF0CF, 0xF0FA, 0xF0F6):
        return 'head'
    if font == 'Maestro':
        if ch == '~' and abs(width - .286) < .001:
            return 'single-wave'
        if ch == 'O' and abs(width - 0.300) < 0.002:
            return 'head'
        if ch == '\ufffd':
            # The replacement character can stand for two different signs
            # with nearly equal advances. The comma is wider than the flat.
            if abs(width - 0.214) < 0.001:
                return 'breath-mark'
            if abs(width - 0.390) < 0.002:
                return 'accent'
        if ch == '%':
            return 'segno' if 0.55 < width < 0.59 else 'treble'
        if ch == '>' and width > 0.6:
            return 'bass'
        if code == 0xF0DE or (ch == 'ﬁ' and abs(width - 0.482) < 0.002):
            return 'coda'
        if ch in ('[', 'a'):
            return 'sharp'
        if ch == 'i' and abs(width - 0.156) < 0.002:
            return 'flat'
        if ch == '{' and abs(width - 0.364) < 0.002:
            return 'flat'
        if (code == 0x201C and abs(width - 0.384) < 0.002) or (code == 0x39C and abs(width - 0.435) < 0.002):
            return 'natural'
        if code == 0xF8E5 and abs(width - 0.480) < 0.002:
            return 'sharp'
    if font == 'Petrucci':
        # Some subsets remap music glyphs to ASCII punctuation. A filled
        # head and a half head have the same advance in this engraving.
        if ch in '!$%&\ufffd' and 0.28 < width < 0.30:
            return 'head'
        if ch in "$%&'()-" and 0.40 < width < 0.42:
            return 'head'
        if ch == '!' and 0.66 < width < 0.70:
            return 'treble'
        if ch in "%&'(" and 0.19 < width < 0.21:
            return 'natural'
        # The ordinary left parenthesis has an advance of 0.241 em.
        if ch == '(' and abs(width - 0.241) < 0.001:
            return None
        if ch in '%&(' and 0.23 < width < 0.25:
            return 'sharp'
        if ch == '"' and width > 0.6:
            return 'bass'
        if ch in ('*', ',') and 0.66 < width < 0.7:
            return 'fermata'
        if (ch == ',' and width > 0.22) or (ch == '-' and width > 0.28):
            return None
        if ch == '&' and width < 0.6:
            return None
        if ch == '#' and width < 0.23:
            return 'flat'
        if ch == 'a':
            return 'sharp'
    if font in ('Maestro', 'Petrucci', 'EngraverFontSet'):
        if ch == 'N':
            return 'natural'
        if ch == 'A':
            return 'flat'
    if font == 'Anastasia':
        # In the Kazan engravings a dash marks a long vowel in the lyrics.
        if ch == '-':
            return None
        if ch in ('«', 'ˆ'):
            return 'head'
        if ch == 'm':
            return 'inverted-mordent'
    return _LEGACY.get(ch)


def _entry(mark: str, x: float, y: float, size: float) -> dict:
    return {'mark': mark, 'x': round(x, 2), 'y': round(y, 2), 'size': round(size, 2)}


def _offset(font: str, code: int, mark: str) -> float:
    """Estimate the vertical center in em units from rendered glyph samples.

    Keep the pitch line as the anchor for a note or accidental.
    """
    if mark == 'fermata':
        if font == 'NWC2STDA':
            return 0.10 if (code & 255) == ord('t') else -0.10
        if font in _SMUFL_FONTS:
            below = code % 2 == 1
        else:
            below = (code & 255) == ord('u') or (font == 'Petrucci' and code == ord(','))
            below = below or (font == 'Aloisen' and code == 0xB3)
        height = 0.20 if font == 'Petrucci' else 0.18
        return height if below else -height
    if mark == 'strong-accent' and font == 'Aloisen':
        return -0.21
    if mark == 'accent':
        if code == 0xE4A1:
            return 0.12
        return {'Petrucci': -0.08, 'Maestro': -0.15, 'EngraverFontSet': -0.09}.get(font, -0.12)
    if mark == 'breath-mark':
        if code == 0xE096:
            return 0.0055
        if code == 0x2264:
            return {'Maestro': -0.22, 'Anastasia': -0.21, 'EngraverFontSet': -0.18}[font]
        return -0.14 if font in _SMUFL_FONTS else 0.08
    if mark == 'tenuto':
        return 0.02 if code == 0xE4A5 else -0.03
    if mark == 'caesura' and font in _LEGACY_FONTS:
        return -0.25
    if mark == 'inverted-mordent':
        return -0.12
    if mark == 'tremblement':
        return -0.08
    if mark == 'segno' and font == 'Maestro':
        return -0.35
    if mark == 'coda' and font == 'Maestro':
        return -0.25
    return 0.0


_ENDING_TITLE = re.compile(r'(?:[1-9]\d*(?:st|nd|rd|th)|alternate (?:first|second|third)|ikos) ending'
                           r'|final refrain:|finale:', re.I)


def _ending_titles(spans, clefs):
    """Find section titles at the start of a staff. Omit the same words in prose."""
    if not clefs:
        return
    for i, span in enumerate(spans):
        chars, size = span['chars'], span['size']
        if (not 1 <= len(chars) <= 32 or span['font'] in _FONTS or size <= 0
                or span.get('type') == 3 or span.get('opacity') == 0):
            continue
        # Small capitals and ligatures can require separate print operations.
        if chr(chars[0][0]).lower() not in '123456789aifﬁ':
            continue
        _, y = chars[0][2]
        for extra in spans[i + 1:i + 5]:
            part = extra['chars']
            if (not part or extra['font'] != span['font'] or extra.get('type') == 3 or extra.get('opacity') == 0
                    or abs(part[0][2][1] - y) > 0.1 * size or abs(part[0][2][0] - chars[-1][3][2]) > 0.2 * size):
                break
            chars = [*chars, *part]
        text = ''.join((' ' if j and c[2][1] - chars[j - 1][2][1] > 0.5 * size else '') + chr(c[0])
                       for j, c in enumerate(chars))
        text = ' '.join(text.replace('ﬁ', 'fi').split())
        if not _ENDING_TITLE.fullmatch(text):
            continue
        x0 = min(c[2][0] for c in chars)
        x1 = max(c[3][2] for c in chars)
        bottom = chars[-1][2][1]
        if not 0 <= bottom - y <= 1.5 * size:
            continue
        for clef in clefs:
            height, dx, dy = clef['size'], x0 - clef['x'], clef['y'] - y
            above = -height < dx < 1.8 * height and height < dy < 2.2 * height
            beside = 0 < clef['x'] - x1 < 1.5 * height and 0 < dy < 0.75 * height
            if above or beside:
                yield dict(_entry('repeat', (x0 + x1) / 2, (y + bottom) / 2 - size * .33, size), text=text)
                break


def _ending_bracket(page, x: float, y: float, size: float) -> bool:
    """Require a long horizontal line and a downward hook at its left end."""
    for path in page.get_cdrawings():
        if path.get('type') != 's':
            continue
        lines = [item[1:] for item in path['items'] if item[0] == 'l']
        for a, b in lines:
            left, right = sorted((a, b))
            if abs(left[1] - right[1]) > .04 * size or right[0] - left[0] < 6 * size:
                continue
            if not (0 <= x - left[0] <= 2 * size and abs(y - left[1]) < 3.5 * size):
                continue
            for start, end in lines:
                top, bottom = sorted((start, end), key=lambda p: p[1])
                if (top == left and abs(bottom[0] - left[0]) < .04 * size
                        and .25 * size < bottom[1] - left[1] < 3 * size):
                    return True
    return False


def _text_marks(span: dict, spans: list[dict], tempos: list[dict], page=None):
    if span['font'].startswith(('Type3', 'EZ', 'BZX', 'BZByz', 'Neanes')):
        # EZOmega can print a complete repeat instruction beside the lyrics.
        text = ''.join(chr(c[0]) for c in span['chars']).strip()
        if span['font'].startswith('EZOmega') and re.fullmatch(r'for the ending:|\*?finale:', text, re.I):
            from bench.byz_tempo_targets import melody_rows

            # An ending can start to the right of its title or on the next melody line.
            chars = [c for c in span['chars'] if not chr(c[0]).isspace()]
            size = span['size']
            left, baseline = chars[0][2]
            right = chars[-1][3][2]
            for row in melody_rows(spans, 1.5 * size):
                x, y, _, _ = row[0]
                if (-size / 2 <= y - baseline <= size / 2 and x >= right
                        or size / 2 < y - baseline <= 3.5 * size):
                    yield dict(_entry('repeat', (left + right) / 2, baseline - .33 * size, size), text=text)
                    break
            return
        if not (_REPEAT_COUNT.fullmatch(text)
                or (span['font'].startswith('EZOmega') and (_REPEAT.fullmatch(text) or _REPEAT_FACTOR.fullmatch(text)))):
            return
    chars = span['chars']
    if page is not None and len(chars) in (5, 15, 16):
        text = ''.join(chr(c[0]) for c in chars)
        if text.lower() in ('final', 'original ending', 'alternate ending'):
            left, y = chars[0][2]
            size = span['size']
            if _ending_bracket(page, left, y, size):
                x = (left + chars[-1][3][2]) / 2
                yield dict(_entry('repeat', x, y - size * .33, size), text=text)
                return
    # A single text operation can put the verse number below the stop instruction.
    if chars and chars[0][0] == ord('E') and len(chars) <= 30:
        size = span['size']
        text = ''.join((' ' if i and c[2][1] - chars[i - 1][2][1] > 0.5 * size else '') + chr(c[0])
                       for i, c in enumerate(chars))
        if (re.fullmatch(r'End here after [Vv]erse [1-9][0-9]?\.?', text)
                and 0 <= chars[-1][2][1] - chars[0][2][1] <= 1.9 * size
                and all(b[2][0] - a[3][2] <= size for a, b in zip(chars, chars[1:]))):
            x = (min(c[2][0] for c in chars) + max(c[3][2] for c in chars)) / 2
            y = (chars[0][2][1] + chars[-1][2][1]) / 2 - size * 0.33
            yield dict(_entry('fine', x, y, size), text=text)
            return
    # A PDF can use a single text operation for the same direction on
    # separate staves. Split at the change in baseline before matching words.
    # On a rotated page the baseline runs vertically. Keep prose punctuation with the preceding word.
    vertical = abs(span.get('dir', (1, 0))[1]) > 0.95
    if vertical and len(span['chars']) > 40:
        # A rotated booklet can put a spoken prayer and its count in one text operation.
        text = ''.join(chr(c[0]) for c in span['chars'])
        if re.match(r'\s*(?:reader|priest|choir):', text, re.I) and not any(s['font'] in _FONTS for s in spans):
            return
    for run in _text_rows(span):
        yield from _line_marks(run, span['size'], span['font'], spans, tempos)


def _text_rows(span):
    """Split a PDF text operation at a baseline change or a wide gap."""
    vertical = abs(span.get('dir', (1, 0))[1]) > 0.95
    run = []
    for char in span['chars']:
        if vertical:
            separate = run and (abs(run[-1][2][0] - char[2][0]) > 0.25 * span['size']
                                or abs(run[-1][2][1] - char[2][1]) > 2 * span['size'])
        else:
            separate = run and (abs(run[-1][2][1] - char[2][1]) > 0.25 * span['size']
                                or abs(run[-1][3][2] - char[2][0]) > 2 * span['size'])
        if separate:
            yield run
            run = []
        run.append(char)
    if run:
        yield run


def _inline_word(x: float, y: float, size: float, spans: list[dict]) -> bool:
    """Check for the end of a word or sentence just before the candidate."""
    for span in spans:
        if (span['font'] in _FONTS or span.get('type') == 3 or span.get('opacity') == 0
                or abs(span['size'] - size) > 0.2 * size):
            continue
        for code, _, (_, baseline), box in reversed(span['chars']):
            # A printer can switch to italics inside the parentheses of a spoken response.
            if chr(code).isspace() or chr(code) == '(':
                continue
            if (abs(y - baseline) < 0.1 * size and -0.05 * size <= x - box[2] < size
                    and (chr(code).isalpha() or chr(code) in '.!?"”')):
                return True
            break
    return False


def _instruction_end(x: float, y: float, size: float, spans: list[dict]) -> float:
    """Include the title and any other text after a font change in a repeat instruction."""
    continuations = []
    for span in spans:
        if (span['font'] in _FONTS or span.get('type') == 3 or span.get('opacity') == 0
                or abs(span['size'] - size) > 0.05 * size):
            continue
        for code, _, (left, baseline), box in span['chars']:
            if left >= x - 0.05 * size and abs(y - baseline) <= 0.1 * size and not chr(code).isspace():
                continuations.append((left, box[2]))
    for left, right in sorted(continuations):
        if left - x > 0.6 * size:
            break
        x = max(x, right)
    return x


def _in_sentence(x0: float, x1: float, y: float, size: float, font: str, spans: list[dict], *,
                 numbered=False) -> bool:
    """Find adjacent lyrics and prose, including syllables that use separate hyphens."""
    for span in spans:
        if (span['font'] in _FONTS or span.get('type') == 3 or span.get('opacity') == 0
                or abs(span['size'] - size) > 0.05 * size):
            continue
        for code, _, (left, baseline), box in span['chars']:
            if abs(y - baseline) > 0.1 * size:
                continue
            gap = max(left - x1, x0 - box[2])
            if chr(code) in '-‐' and gap < size and not (numbered and x0 < left < x1):
                return True
            # Lyrics in bold type can have a large gap between notes.
            limit = 2.5 if span['font'] == font and 'bold' in font.lower() else 0.8
            if chr(code).isalpha() and -0.05 * size <= gap < limit * size:
                return True
    return False


def _english_direction(text: str, chars: list, size: float, font: str, spans: list[dict], tempos: list[dict]):
    source = text.strip().lstrip('[; ').rstrip(' ([')
    phrase = _TEMPO_SUFFIX.sub('', _TEMPO_PREFIX.sub('', source))
    words = phrase.lower().replace('ﬂ', 'fl')
    words = re.sub(r'\s+\((?:beat quarters|in (?:2|4|one))\)$', '', words)
    key = ' '.join(re.findall('[a-z]+', words))
    if words.startswith('(sung slowly to cover ') and words.endswith(')'):
        key = 'sung slowly'
    if words.strip('() ') == 'in a brisk 4':
        key = 'in a brisk 4'
    if key == 'sl slower':
        key = 'slightly slower'
    if key == 'don t hurry':
        key = 'dont hurry'
    if key == 'intonation' and words.strip('() ') != key:
        return None
    if key not in _ENGLISH_TEMPO or phrase.endswith(('-', '‐')):
        return None
    start = text.rindex(phrase)
    x0, y = chars[start][2]
    x1 = chars[start + len(phrase) - 1][3][2]
    if key == 'not too fast':
        for span in spans:
            run = span['chars']
            if (run and 0 <= run[0][2][0] - x1 < 2 * size and abs(run[0][2][1] - y) < 0.1 * size
                    and ''.join(chr(a[0]) for a in run).strip().lower() == '(beat quarters)'):
                x1 = run[-1][3][2]
                break
    entry = _entry(key.replace(' ', '-'), (x0 + x1) / 2, y - size * 0.33, size)
    if not any(x0 - 7 * size <= t['x'] <= x1 + 7 * size and abs(t['y'] - y) < 1.5 * size for t in tempos):
        # A word such as "fast" can also be a lyric. Verse headings disambiguate the word.
        if key in ('fast', 'quickly', 'with joy', 'brightly', 'reverently', 'flowing', 'joyous', 'joyously'):
            if phrase == source and phrase[0].islower():
                return None
        if key in ('fast', 'slow', 'majestic', 'slowly', 'joyfully', 'tranquil', 'tenderly',
                   'simply', 'fervently', 'more fervently', 'gentle', 'moving', 'sustained', 'with life',
                   'with dignity', 'with animation', 'with majesty') and phrase == source:
            if phrase.endswith((',', ';')) or _in_sentence(x0, x1, y, size, font, spans):
                return None
        # An appendix can repeat the tempo in a section title above the actual direction.
        if source.lower().startswith('glory &') and ('bold' in font.lower() or size > 18):
            return None
        # A score can use outlines for the notation and text for a full instruction.
        if ' ' not in key or key == 'with joy':
            entry['_check_staff'] = True
    return entry


def _above_staff(entry: dict, groups: dict) -> bool:
    """Find the staff under a tempo word, including a staff that starts without a clef."""
    x, y = entry['x'], entry['y']
    if entry['mark'] == 'breath-mark':
        return (any(c['x'] < x and .75 < (c['y'] - y) / c['size'] < 1.25 for c in groups['treble'])
                and any(0 < x - h['x'] < 2 * h['size'] and 0 < h['y'] - y < 2 * h['size']
                        for h in groups['head']))
    reach = 3.1 if entry['mark'] == 'majestically' else 2.65
    if entry['mark'] in ('chanter', 'tutti'):
        # A bass part can switch between the chanter above the staff and the full choir below.
        if any(c['x'] < x and 0.55 < abs(c['y'] - y) / c['size'] < 2 for c in groups['bass']):
            return True
    if entry['mark'] == 'choir' and entry.get('text', '').endswith('Choir:'):
        reach = 4
    if entry['mark'] in ('fast', 'majestic'):
        reach = 1.98
    if any(c['x'] - c['size'] < x and 0.72 < (c['y'] - y) / c['size'] < reach for c in groups['treble']):
        return True
    return any(abs(x - h['x']) < 3 * h['size'] and 0.45 < (h['y'] - y) / h['size'] < reach
               for h in groups['head'])


def _line_marks(chars: list, size: float, font: str, spans: list[dict], tempos: list[dict]):
    text = ''.join(chr(c[0]) for c in chars)
    cue = text.strip().lower()
    # A footnote can define a term that has an asterisk in the score.
    if cue.startswith('*') and ':' in cue:
        term, _, meaning = cue[1:].partition(':')
        if (_PHRASE.fullmatch(term.strip()) and len(meaning.split()) >= 3
                and any(s['chars'] and s.get('type') != 3 and s.get('opacity') != 0
                        and ''.join(chr(c[0]) for c in s['chars']).strip().lower().startswith(term.strip() + '*')
                        for s in spans)):
            return
    name = None
    if cue in ('attos', 'attos*', 'ttos'):
        # Small capitals can put the initial and the footnote symbol into separate font runs.
        x0, y = chars[0][2]
        x1 = chars[-1][3][2]
        if cue == 'ttos':
            first = next((s['chars'][0] for s in spans if s['font'] == font and len(s['chars']) == 1
                          and s['chars'][0][0] == ord('A') and abs(s['chars'][0][2][1] - y) < 0.1 * size
                          and abs(s['chars'][0][3][2] - x0) < 0.1 * size), None)
            if not first:
                return
            x0 = first[2][0]
        for span in spans:
            run = span['chars']
            if (len(run) == 1 and run[0][0] == ord('*') and 0 <= run[0][2][0] - x1 < 0.5 * size
                    and abs(run[0][2][1] - y) < 0.5 * size):
                x1 = run[0][3][2]
                break
        yield _entry('at-the-tempo-of-speech', (x0 + x1) / 2, y - size * 0.33, size)
        return
    if cue in ('(ad lib)', '(ad lib.)', 'tempo') and (cue != 'tempo' or re.search('italic|oblique', font, re.I)):
        start = len(text) - len(text.lstrip())
        yield _entry('tempo' if cue == 'tempo' else 'ad-lib', (chars[start][2][0] + chars[-1][3][2]) / 2,
                     chars[start][2][1] - size * 0.33, size)
        return
    if re.fullmatch(r'sing twice, then ["“][^"”]+["”],? and (?:sing a third time|repeat again); '
                    r'then ["“][^"”]+["”],?', cue):
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        instruction = text.strip()
        if instruction.endswith(','):
            # A trailing comma requires a destination on the next baseline in the same typeface.
            rows = (run for span in spans if span['font'] == font and span.get('type') != 3
                    and span.get('opacity') != 0 for run in _text_rows(span))
            for run in rows:
                x, baseline = run[0][2]
                if abs(x - x0) > 2 * size or not .7 * size <= baseline - y <= 1.6 * size:
                    continue
                tail = ''.join(chr(c[0]) for c in run).strip()
                if re.fullmatch(r'and continue with ["“][^"”]+["”]', tail, re.I):
                    instruction += ' ' + tail
                    break
            else:
                return
        yield dict(_entry('repeat', (x0 + x1) / 2, y - .33 * size, size), text=instruction)
        return
    if re.fullmatch(r'(?:now )?repeat (?:the (?:first|second|third|previous|preceding) '
                    r'(?:idiomelon|sticheron|troparion|hymn)(?: on page [1-9]\d*)?|'
                    r'(?:prosomia|prosomion|stichera) [1-9]\d*), (?:and )?then continue with '
                    r'(?:the )?(?:following[.:]|glory(?:/both now)?[.:]|["“][^"”]+["”]\.?)', cue):
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        yield dict(_entry('repeat', (x0 + x1) / 2, y - .33 * size, size), text=text.strip())
        return
    if (_SINGING.fullmatch(cue.strip('()').rstrip('.'))
            or re.fullmatch(r'\(for the ending[-–](?:first|second|third) time\)', cue)):
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        yield dict(_entry('repeat', (x0 + x1) / 2, y - .33 * size, size), text=text.strip())
        return
    if re.fullmatch(r'proceed to one of the (?:two|three) refrains on the(?: (?:following|next) page\.?)?', cue):
        start = len(text) - len(text.lstrip())
        x0, y = chars[start][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        destination = text.strip()
        if cue.endswith(' on the'):
            # A narrow margin can put the destination on a second line.
            rows = (run for span in spans if span['font'] == font and span.get('type') != 3
                    and span.get('opacity') != 0 for run in _text_rows(span))
            for run in rows:
                x, baseline = run[0][2]
                if abs(x - x0) > 2 * size or not .7 * size <= baseline - y <= 1.6 * size:
                    continue
                tail = ''.join(chr(c[0]) for c in run).strip()
                if re.fullmatch(r'(?:following|next) page\.?', tail, re.I):
                    destination += ' ' + tail
                    break
            else:
                return
        yield dict(_entry('proceed', (x0 + x1) / 2, y - .33 * size, size), text=destination)
        return
    if cue == 'continue to' or cue == 'continue with':
        # The title can start a new font run on the same line as the command.
        start = len(text) - len(text.lstrip())
        x0, y = chars[start][2]
        for span in spans:
            run = span['chars']
            if (not run or span.get('type') == 3 or span.get('opacity') == 0
                    or abs(run[0][2][1] - y) > size * .1 or abs(run[0][2][0] - chars[-1][3][2]) > size * .7):
                continue
            title = ''.join(chr(c[0]) for c in run).strip()
            if re.fullmatch(r'["“][^"”]+["”]\.?', title):
                x1 = run[-1][3][2]
                yield dict(_entry('proceed', (x0 + x1) / 2, y - .33 * size, size), text=text.strip() + ' ' + title)
                break
        return
    if (re.fullmatch(r'\(?continue (?:to|with) ["“][^"”]+["”](?: etc)?\.?\)?', cue)
            or re.fullmatch(r'\(then continue with (?:"[^"]+"|“[^”]+”)\)?', cue)
            or re.fullmatch(r'proceed to (?:"[^"]+"|“[^”]+”) in tone [1-8]\.?', cue)
            or re.fullmatch(r'(?i:proceed immediately (?:to|with))(?: [A-Z][\w-]+)+\.?', text.strip())
            or re.fullmatch(r'sing (?:the )?(?:alleluia|chorus|refrain) only at (?:the )?(?:very )?end\.?', cue)):
        start, end = len(text) - len(text.lstrip()), len(text.rstrip())
        x0, y = chars[start][2]
        x1 = chars[end - 1][3][2]
        name = 'repeat' if cue.startswith('sing') else 'proceed'
        yield dict(_entry(name, (x0 + x1) / 2, y - .33 * size, size), text=text.strip())
        return
    if cue in ('più', 'piu'):
        x0, y = chars[0][2]
        x1 = chars[-1][3][2]
        for s in spans:
            if not s['chars'] or s.get('type') == 3 or s.get('opacity') == 0:
                continue
            code, _, (x, baseline), _ = s['chars'][0]
            level = ((s['font'] in _LEGACY_FONTS and chr(code) in 'fpFP')
                     or (s['font'] in _SMUFL_FONTS and 0xE520 <= code <= 0xE539))
            if level and abs(x - x1) < 0.5 * size and abs(baseline - y) < 0.5 * size:
                yield _entry('piu', (x0 + x1) / 2, y - size * 0.33, size)
                break
        return
    if cue in ('ten.', 'tenuto', 'no breath', 'strongly', 'cascading'):
        name = 'tenuto-text' if cue.startswith('ten') else cue.replace(' ', '-')
        if cue == 'ten.' and not (re.search('italic|oblique', font, re.I) or font.startswith('CIDFont+')):
            return
        if any(s['font'] == font and s.get('type') != 3 and s.get('opacity') != 0 and s['chars']
               and abs(s['chars'][0][2][1] - chars[0][2][1]) < 0.1 * size
               and size < abs(s['chars'][0][2][0] - chars[0][2][0]) < 9 * size
               and any(chr(c[0]).isalpha() for c in s['chars']) for s in spans):
            return
        x0, y = chars[0][2]
        yield _entry(name, (x0 + chars[-1][3][2]) / 2, y - size * 0.33, size)
        return
    # Separate font runs can split an italic heading before its final letter.
    if cue == 'tri' and re.search('italic|oblique', font, re.I):
        end = chars[-1][3][2]
        for span in spans:
            if span['font'] != font or span.get('type') == 3 or span.get('opacity') == 0 or len(span['chars']) != 1:
                continue
            last = span['chars'][0]
            if (chr(last[0]) == 'o' and abs(end - last[2][0]) < 0.1 * size
                    and abs(chars[-1][2][1] - last[2][1]) < 0.1 * size):
                text, cue, chars = text + 'o', 'trio', [*chars, last]
                break
    title = ' '.join(text.split())
    title = re.sub(r'^([1-9]\.) *(?=[A-Z])', r'\1 ', title)
    group = re.sub(r'^(?:[1-9]\. |#[1-9] [-–] )', '', title.lower())
    numbered = group != title.lower()
    if (re.search('bold|italic|oblique', font, re.I) and title[:1].isupper()
            or numbered and 'bold' in font.lower()):
        if group in ('choir', 'choir to end', 'first choir:', 'second choir:'):
            name = 'choir'
        elif group == 'clergy':
            name = 'clergy'
        elif group in ('trio', 'female trio', 'male trio', "women's trio:", 'women’s trio:'):
            name = 'trio'
    if cue in ('tutti', '(tutti)', '( tutti )'):
        name = 'tutti'
    elif cue in ('(stagger breathing)', 'stagger breathing'):
        name = 'stagger-breathing'
    elif cue in ('(solo)', '(optional solo)', 'chanter (solo)', '(may be sung as a solo)'):
        name = 'solo'
    elif (cue == 'chanter' and re.search('italic|oblique', font, re.I)
          and any(''.join(chr(c[0]) for c in s['chars']).strip(' ()').lower() == 'tutti' for s in spans)):
        name = 'chanter'
    elif cue in ('solo', '(echo)') and re.search('italic|oblique', font, re.I):
        name = cue.strip('()')
    elif cue.startswith('(optional; if the ') and cue.endswith(' part is sung as a solo, may be hummed.)'):
        name = 'may-be-hummed'
    if name:
        # A part name or a prose sentence can also contain the word "solo".
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        if not _in_sentence(x0, x1, y, size, font, spans, numbered=numbered):
            label = title if numbered else text.strip()
            yield dict(_entry(name, (x0 + x1) / 2, y - size * 0.33, size), text=label, _check_staff=True)
        return
    if 4 <= len(text) <= 100 and (direction := _english_direction(text, chars, size, font, spans, tempos)):
        yield direction
        return
    count = text.strip()
    written = re.fullmatch(r'[(][a-z]+ times[)]|[*]?[a-z]+ times', count, re.I)
    if (written and count.strip('()*').lower().split()[0] in
            ('two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')
            and (count.startswith('(') or re.search('italic|oblique', font, re.I))):
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        if not _in_sentence(x0, x1, y, size, font, spans):
            yield dict(_entry('repeat', (x0 + x1) / 2, y - size * .33, size), text=count)
        return
    if (_PART_PASSES.fullmatch(' '.join(count.split()))
            or re.fullmatch(r'third time \((?:clergy|choir|cantor|people)\):', cue)):
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        yield dict(_entry('repeat', (x0 + x1) / 2, y - size * 0.33, size), text=' '.join(count.split()))
    elif short := _SHORT_COUNT.search(text):
        x0, y = chars[short.start(1)][2]
        x1 = chars[short.end(1) - 1][3][2]
        yield dict(_entry('repeat', (x0 + x1) / 2, y - size * 0.33, size), text=short[1])
    elif sung := _SUNG_COUNT.search(text):
        x0, y = chars[sung.start(1)][2]
        x1 = chars[sung.end(1) - 1][3][2]
        yield _entry('repeat', (x0 + x1) / 2, y - size * 0.33, size)
        if sung[2]:
            left = chars[sung.start(2) - 1][2][0]
            right = chars[sung.end(2)][3][2]
            yield _entry(sung[2].lower(), (left + right) / 2, y - size * 0.33, size)
    elif (re.fullmatch(r'[1-9]\d?\s+times', count, re.I)
          or (re.fullmatch(r'Alleluia\s+\d+[xX]', count) and re.search('italic|oblique', font, re.I))
          or (count in ('Twice', 'Third time') and re.search('italic|oblique', font, re.I)
              and any(s['font'] == font and ''.join(chr(c[0]) for c in s['chars']).strip()
                      == ('Twice' if count == 'Third time' else 'Third time') for s in spans))):
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        if not _inline_word(x0, y, size, spans):
            yield _entry('repeat', (x0 + x1) / 2, y - size * 0.33, size)
    factor = _REPEAT_FACTOR.fullmatch(count)
    if factor or _REPEAT_COUNT.fullmatch(count):
        x0, y = chars[len(text) - len(text.lstrip())][2]
        x1 = chars[len(text.rstrip()) - 1][3][2]
        command = bool(factor) or count.startswith('(') or count.isupper() or count.endswith(':')
        if not command:
            # A PDF can use separate font subsets for the two parentheses.
            edges = {chr(s['chars'][0][0]) for s in spans
                     if s.get('type') != 3 and s.get('opacity') != 0 and len(s['chars']) == 1
                     and abs(s['chars'][0][2][1] - y) < 0.05 * size
                     and ((s['chars'][0][0] == ord('(') and abs(s['chars'][0][3][2] - x0) < 0.1 * size)
                          or (s['chars'][0][0] == ord(')') and abs(s['chars'][0][2][0] - x1) < 0.1 * size))}
            command = edges == {'(', ')'}
        neumes = font.startswith('EZOmega')
        if neumes:
            # The count can occur above or below the neumes.
            command = command and any(
                s['font'].startswith(('EZ-', 'EZPsaltica')) and any(abs(y - a[2][1]) < size * 3 for a in s['chars'])
                for s in spans)
        elif count.startswith('('):
            # A count on the next line can belong to a paragraph of spoken text.
            command = command and not any(
                s['font'] == font and s['size'] == size and s['chars']
                and len(''.join(chr(a[0]) for a in s['chars']
                                if 0.85 * size < y - a[2][1] < 1.5 * size).split()) > 4 for s in spans)
        elif count.isupper() and not count.startswith('('):
            # A lyric can divide "THRICE-HOLY" between two notes.
            command = command and not any(
                s['font'] == font and s['chars'] and s['chars'][0][0] == ord('-')
                and abs(s['chars'][0][2][1] - y) < size * 0.1
                and 0 <= s['chars'][0][2][0] - x1 < size * 5 for s in spans)
        if command and (neumes or not _inline_word(x0, y, size, spans)):
            yield _entry('repeat', (x0 + x1) / 2, y - size * 0.33, size)
    if 'bold' in font.lower() and re.fullmatch(r'(?:Un\.|[A-G][#♯♮b♭]?|\s)+', text):
        # A printed ison cue has no notehead. Use the center of the pitch name.
        for cue in re.finditer(r'[A-G]([#♯♮b♭])', text):
            letter, sign = chars[cue.start():cue.end()]
            x, y = letter[2]
            # A separate hyphen can identify a lyric syllable such as "Ab-ra".
            if cue[1] == 'b' and any(
                    s['font'] == font and s.get('type') != 3 and s.get('opacity') != 0
                    and s['chars'] and s['chars'][0][0] == ord('-')
                    and abs(s['chars'][0][2][1] - y) < 0.1 * size
                    and 0 <= s['chars'][0][2][0] - sign[3][2] < size for s in spans):
                continue
            if abs(sign[2][0] - letter[3][2]) <= 0.15 * size:
                position = _entry(_ISON_SIGNS[cue[1]], (x + sign[3][2]) / 2, y - 0.33 * size, size)
                yield dict(position, ison=True)
    # Some editions place a large bold comma above the staff as a breath mark.
    if (size >= 16 and font.startswith('TimesNewRoman') and 'Bold' in font and text.strip() == ','):
        _, _, (x, y), box = chars[text.index(',')]
        yield _entry('breath-mark', (x + box[2]) / 2, y, size)
    if (_REPEAT.fullmatch(text.strip()) or _REPEAT_QUOTE.fullmatch(text.strip())
            or _REPEAT_TIMES.fullmatch(text.strip())
            or (_REPEAT_TITLE.fullmatch(text.strip()) and re.search('bold|italic|oblique', font, re.I))):
        start = len(text) - len(text.lstrip())
        x0, y = chars[start][2]
        end = chars[len(text.rstrip()) - 1][3][2]
        if text.strip().lower() not in ('repeat', '(repeat)') or not _inline_word(x0, y, size, spans):
            x1 = _instruction_end(end, y, size, spans)
            yield _entry('repeat', (x0 + x1) / 2, y - size * 0.33, size)
    elif cue := _REPEAT_CUE.search(text):
        # A page of prose can give instructions for a score on another page.
        if (not text[:cue.start()].strip() or re.search('italic|oblique', font, re.I)
                or any(s['font'] in _FONTS for s in spans)):
            x0, y = chars[cue.start()][2]
            x1 = chars[cue.end() - 1][3][2]
            yield _entry('repeat', (x0 + x1) / 2, y - size * 0.33, size)
    for match in _PHRASE.finditer(text):
        key = re.sub(r'[\s.]', '', match[0]).lower().replace('ù', 'u')
        if key not in _TERMS:
            continue
        if (key == 'rit' and not re.search('italic|bold|oblique', font, re.I)
                and not (font.startswith('CIDFont+') and match[0].endswith('.'))):
            continue
        # Short abbreviations and common words can be syllables in the lyrics.
        if key in ('accel', 'espr', 'espress') and not match[0].endswith('.'):
            continue
        if key == 'ritard' and not match[0].endswith('.'):
            # Prose can refer to a ritard at a different point in the score.
            if ((text[:match.start()].strip() and not _MODIFIER.search(text[:match.start()]))
                    or _inline_word(*chars[match.start()][2], size, spans)):
                continue
        if key == 'rit':
            # A separate text run can end with the hyphen in "SPI - RIT".
            x, y = chars[match.start()][2]
            if text[:match.start()].rstrip().endswith('-') or any(
                    s['font'] == font and s.get('type') != 3 and s.get('opacity') != 0
                    and s['chars'] and s['chars'][-1][0] == ord('-')
                    and abs(s['chars'][-1][2][1] - y) < 0.1 * size
                    and 0 <= x - s['chars'][-1][3][2] < 2 * size for s in spans):
                continue
        if key == 'fine' and (text.strip() != match[0] or not match[0][0].isupper()):
            continue
        before = text[:match.start()]
        prefix = _MODIFIER.search(before)
        x0, y = chars[prefix.start() if prefix else match.start()][2]
        if key in ('allarg', 'allargando') and prefix and before[:prefix.start()].endswith('e '):
            x0 = chars[prefix.start() - 2][2][0]
        # A font size change or a separate initial can split a tempo modifier.
        if not prefix and before.endswith(' '):
            for span in spans:
                left = span['chars']
                if (not left or span['font'] != font or span.get('type') == 3 or span.get('opacity') == 0
                        or abs(left[-1][2][1] - y) > size * 0.1
                        or abs(left[-1][3][2] - chars[0][2][0]) > size * 0.1):
                    continue
                if _MODIFIER.fullmatch(''.join(chr(c[0]) for c in left) + before):
                    x0 = left[0][2][0]
                    break
        # Include an attached footnote sign in the printed word box.
        end = match.end()
        if text[end:end + 1] == '*' and chars[end][2][0] - chars[end - 1][3][2] < 0.2 * size:
            end += 1
        x1 = chars[end - 1][3][2]
        # A lesson can define ritardando in a different font inside a sentence.
        if (key == 'ritardando' and not any(s['font'] in _FONTS for s in spans)
                and _in_sentence(x0, x1, y, size, font, spans)):
            continue
        yield _entry(_TERMS[key], (x0 + x1) / 2, y - size * 0.33, size)


def _classify_signs(signs: list[dict], clefs: list[dict], heads: list[dict]) -> tuple[list, list, list]:
    """Separate key signatures from signs on the same line or space as a note."""
    keys = []
    local = []
    unclear = []
    arrows = [s for s in signs if s['mark'] in _ARROWS]
    for sign in sorted(signs, key=lambda s: s['x']):
        x, y, size = sign['x'], sign['y'], sign['size']
        if sign.pop('_editorial', False):
            unclear.append(sign)
            continue
        # A parenthesized accidental can share its printed position with an arrow glyph.
        if any(sign['mark'] == _ARROWS[a['mark']] and abs(x - a['x']) < 0.06 * size
               and abs(y - a['y']) < 0.06 * size for a in arrows):
            continue
        # Accidentals in a smaller font and arrow glyphs can have a shifted baseline.
        tolerance = 0.10 if sign.pop('_parenthesized', False) or sign['mark'] in _ARROWS else 0.05
        same_pitch = [h for h in heads if 0 < h['x'] - x <= size
                      and abs(h['y'] - y) < size * (0.10 if size < 0.95 * h['size'] else tolerance)]
        # A PDF can draw each voice separately. Its adjacent sign and head can
        # belong together even when the other voice has a closer head.
        paired = sign.pop('_paired', None)
        note = paired or min(same_pitch, key=lambda h: h['x'], default=None)
        if sign.pop('_signature', False):
            keys.append(sign)
            continue
        # A signature starts after the clef and precedes the first chord.
        preceding_clefs = [
            c for c in clefs if
            0.30 * size <= x - c['x'] <= 1.15 * size and abs(c['y'] - y) <= size * 1.05
            and not any(c['x'] < h['x'] < x and abs(h['y'] - c['y']) < size for h in heads)
        ]
        after_key = any(
            k['mark'] == sign['mark'] and 0.1 * size < x - k['x'] <= 0.43 * size
            and abs(k['y'] - y) <= size * 0.65 for k in keys
        )
        # A sign can belong to the first note. An engraving can leave
        # extra space for a second voice. Keep dense signatures separate.
        close_arrow = sign['mark'] in _ARROWS and note and note['x'] - x < size * 0.42
        if close_arrow and preceding_clefs and sum(
                a['mark'] == sign['mark'] and abs(a['x'] - x) < 0.1 * size and abs(a['y'] - y) > size
                and any(0.30 * size <= a['x'] - c['x'] <= 1.15 * size
                        and abs(a['y'] - c['y']) < size for c in clefs) for a in arrows) >= 2:
            # A repeated key can share a line or space with the first note.
            keys.append(sign)
            continue
        first_note = (note and note['x'] - x < size * 0.50
                      and (paired or close_arrow
                           or (not after_key and all(x - c['x'] > size * 0.65 for c in preceding_clefs))))
        if (preceding_clefs or after_key) and sign['mark'] != 'natural' and not first_note:
            if note and note['x'] - x < size * 0.50:
                unclear.append(sign)
            else:
                keys.append(sign)
        elif note:
            local.append(dict(sign, target_x=note['x'], target_y=note['y']))
        else:
            unclear.append(sign)
    return local, keys, unclear


def _check_run(entries: list[dict]) -> None:
    """Use the PDF text run to distinguish a voice from a change of key."""
    # One voice can include several heads in a single run. A sign can follow its head in paint order.
    for head, sign in zip(entries, entries[1:]):
        if (head['mark'] == 'head' and sign['mark'] in _ACCIDENTALS
                and abs(head['y'] - sign['y']) < sign['size'] * 0.05
                and 0 < head['x'] - sign['x'] < 1.5 * sign['size']):
            sign['_paired'] = head
    # A natural cancels the old key. A sequence of fourths and fifths gives
    # the new key. The first note can be on the same line as the last sign.
    if len(entries) < 3 or entries[0]['mark'] != 'natural':
        return
    kind = entries[1]['mark']
    if kind not in ('flat', 'sharp') or any(s['mark'] != kind for s in entries[1:]):
        return
    size = entries[0]['size']
    if not all(0.15 * size < b['x'] - a['x'] < 0.45 * size for a, b in zip(entries, entries[1:])):
        return
    if all(0.33 * size < abs(b['y'] - a['y']) < 0.55 * size for a, b in zip(entries[1:], entries[2:])):
        for sign in entries:
            sign['_signature'] = True


def _bar_lines(page, spans: list[dict]):
    """Find vertical staff bars in the drawing paths and in the Anastasia font."""
    for span in spans:
        if span['font'] == 'Anastasia':
            for code, _, (x, y), _ in span['chars']:
                if code == ord('l'):
                    yield x, y - span['size'], y
    if page is not None:
        for path in page.get_cdrawings():
            for item in path['items']:
                if item[0] == 'l':
                    (x, y), (end_x, end_y) = item[1:3]
                elif item[0] == 're':
                    x, y, end_x, end_y = item[1]
                else:
                    continue
                if abs(end_x - x) < 0.15 * abs(end_y - y):
                    yield max(x, end_x), min(y, end_y), max(y, end_y)


def _key_change(sign: dict, signs: list[dict], clefs: list[dict], bars: list[tuple]) -> bool:
    """Check for a cancellation after a clef or a new key after a bar line."""
    x, y, size = sign['x'], sign['y'], sign['size']
    if any(0.3 < (x - c['x']) / size < 1.12 and abs(y - c['y']) < size for c in clefs):
        return True
    if any(0.15 < (x - left) / size < 0.75 and top - size * 0.1 <= y <= bottom + size * 0.1
           and 0.9 < (bottom - top) / size < 1.1 for left, top, bottom in bars):
        return True
    # A key signature proceeds in fourths or fifths. Natural signs can cancel the old key.
    def neighbors(origin):
        return [a for a in signs if a['size'] == size and 0.15 < abs(a['x'] - origin['x']) / size < 0.42
                and abs(a['y'] - origin['y']) < 0.65 * size]

    def in_key(a, b):
        return a['mark'] == b['mark'] and 0.34 < abs(a['y'] - b['y']) / size < 0.55

    for other in neighbors(sign):
        if in_key(sign, other):
            return True
        left, right = sorted((sign, other), key=lambda a: a['x'])
        if left['mark'] == 'natural' and right['mark'] in ('flat', 'sharp'):
            if any(in_key(other, a) for a in neighbors(other)):
                return True
    return False


def _ison_letter(x: float, y: float, size: float, spans: list[dict]):
    """A pitch letter can use a different font from its accidental."""
    for span in spans:
        if span['font'] in _FONTS or span.get('type') == 3 or span.get('opacity') == 0:
            continue
        for code, _, (left, base), box in span['chars']:
            if (chr(code) in 'ABCDEFG' and -0.08 < (x - box[2]) / size < 0.12
                    and -0.05 < (base - y) / size < 0.35):
                return left, base, span['size']
    return None


def _named_chord_pitch(head, targets, clefs, spans, page):
    """Check whether the first page assigns the editorial sharp to a specific chord member."""
    source = spans
    if page is not None and getattr(page, 'number', 0):
        name = getattr(page.parent, 'name', None)
        if name and 1 in reserved_pages.index().get(Path(name).resolve(), ()):
            return head
        source = _visible_spans(page.parent[0])
    letters = []
    for run in source:
        if run.get('type') == 3 or run.get('opacity') == 0:
            continue
        for code, _, _, _ in run['chars']:
            if run['font'] == 'Bach' and code in (33, 0xF021):
                letters.append('♯')
            elif run['font'] not in _FONTS:
                letters.append(chr(code))
    text = ' '.join(''.join(letters).split())
    choice = re.search(r'use of an? ([A-G])♯ in the places marked with ♯ is optional\b', text, re.I)
    if not choice:
        return head
    nearby = [c for c in clefs if c['x'] < head['x'] and abs(c['y'] - head['y']) < head['size']]
    if not nearby:
        return head
    clef = min(nearby, key=lambda c: (abs(c['y'] - head['y']), -c['x']))
    steps = 'CDEFGAB'
    base = steps.index('G' if clef['mark'] == 'treble' else 'F')
    for note in targets:
        if abs(note['x'] - head['x']) > .06 * head['size']:
            continue
        places = (clef['y'] - note['y']) * 8 / head['size']
        if abs(places - round(places)) < .12 and steps[(base + round(places)) % 7] == choice[1].upper():
            return note
    return head


def _resolve_signs(unclear: list, local: list, keys: list, signs: list, groups: dict, spans: list,
                   origins: dict, page) -> list:
    """Resolve signs that do not precede a regular head at the same pitch."""
    if not unclear:
        return []
    bars = list(_bar_lines(page, spans))
    clefs = groups['treble'] + groups['bass']
    remaining = []
    for sign in unclear:
        x, y, size = sign['x'], sign['y'], sign['size']
        if page is not None and not page.rect.contains((x, y)):
            continue
        font, symbol, width = origins[x, y, sign['mark']]
        if font == 'Maestro' and symbol in 'bn#':
            letter = _ison_letter(x - width / 2, y, size, spans)
            if letter:
                left, base, height = letter
                cue = _entry(sign['mark'], (left + x + width / 2) / 2, base - height * 0.33, height)
                local.append(dict(cue, ison=True))
                continue
        # These editions put editorial accidentals directly above or below the printed note.
        enclosed = font in ('Maestro', 'Petrucci') and symbol in 'AN['
        key_change = _key_change(sign, signs, clefs, bars)
        small_flat = font == 'Maestro' and symbol == 'i'
        if enclosed or small_flat or font == 'Bach' or (font == 'Petrucci' and symbol == '#' and not key_change):
            targets = [h for h in groups['head'] if abs(x - h['x']) < 0.3 * size
                       and 0.9 < h['size'] / size < 1.5 and (0.45 < (h['y'] - y) / size < 2
                       or (enclosed and -1.5 < (h['y'] - y) / size < -0.4))]
            if targets:
                note = min(targets, key=lambda h: abs(h['y'] - y))
                if len(targets) > 1 and sign['mark'] == 'sharp' and y < note['y']:
                    note = _named_chord_pitch(note, targets, clefs, spans, page)
                local.append(dict(sign, target_x=note['x'], target_y=note['y'], editorial=True,
                                  placement='above' if y < note['y'] else 'below'))
                continue
        if key_change:
            keys.append(sign)
        else:
            remaining.append(sign)
    return remaining


def _pitch_options(sign: dict, unclear: list, row: list):
    """A sentence can offer two pitches without changing the pitch of a specific note."""
    y, size = sign['y'], sign['size']
    glyphs = {'sharp': '♯', 'natural': '♮', 'flat': '♭'}
    options = [s for s in unclear if s['mark'] in glyphs and abs(s['y'] - y) < 0.1 * size
               and any(c in 'ABCDEFG' and 0 < s['x'] - end < 0.25 * size for _, end, _, c in row)]
    if sign not in options or len(options) != 2:
        return None
    chars = [(left, c) for left, _, _, c in row] + [(s['x'], glyphs[s['mark']] + ' ') for s in options]
    phrase = ' '.join(''.join(c for _, c in sorted(chars)).split())
    if not re.search(r'\beither [A-G][♯♮♭] or [A-G][♯♮♭]', phrase, re.I):
        return None
    entry = _entry('pitch-options', (row[0][0] + row[-1][1]) / 2, row[0][2] - 0.33 * size, size)
    return dict(entry, text=phrase, staff=0, bar=0, onset=0, placement='above')


def _off_staff_signs(unclear: list, spans: list, anchors: list, marks: list) -> list:
    """Keep a record of small signs in prose or outside the final staff."""
    if not unclear or not anchors:
        return []
    other = []
    height = max(h['size'] for h in anchors)
    for sign in unclear:
        x, y, size = sign['x'], sign['y'], sign['size']
        if size > 0.65 * height or any(max(abs(h['x'] - x), abs(h['y'] - y)) < 1.5 * h['size'] for h in anchors):
            continue
        row = []
        for span in spans:
            if (span['font'] in _FONTS or span.get('type') == 3 or span.get('opacity') == 0
                    or not 0.9 * size < span['size'] < 1.1 * size):
                continue
            for code, _, (left, base), box in span['chars']:
                if 0.2 * size < base - y < 0.7 * size:
                    row.append((left, box[2], base, chr(code)))
        if len(row) >= 6 and any(0 < x - right < 0.25 * size for _, right, _, _ in row):
            choice = _pitch_options(sign, unclear, sorted(row)) if y < min(h['y'] for h in anchors) else None
            if choice and choice not in marks:
                marks.append(choice)
            context = 'pitch-options' if choice else 'prose'
        elif (sign['mark'] == 'sharp' and x > max(h['x'] for h in anchors) + height
              and y > max(h['y'] for h in anchors) + 0.5 * height):
            context = 'margin'
        else:
            continue
        other.append(dict(sign, context=context))
    return other


def _above_vowel(mark: dict, spans: list[dict]) -> bool:
    """A dash above a lyric vowel can indicate vowel length."""
    for span in spans:
        if span['font'] in _FONTS or span.get('type') == 3 or span.get('opacity') == 0:
            continue
        size = span['size']
        for code, _, (_, y), box in span['chars']:
            if (chr(code).lower() in 'aeiouy' and 0.4 * size <= y - mark['y'] <= 0.9 * size
                    and abs((box[0] + box[2]) / 2 - mark['x']) < size * 0.25):
                return True
    return False


def _subset_fonts(spans: list[dict]) -> dict:
    """Identify anonymous fonts from clefs and noteheads or exact symbol widths."""
    codes = {}
    replacements = {}
    for span in spans:
        name, size = span['font'], span['size']
        if size <= 0 or not name.startswith(('CIDFont+', 'TT', 'font', 'F0', 'Emmentaler-')):
            continue
        # Some PDF writers assign the same subset name to music and lyric
        # fonts. Only the matching size carries the music notation.
        key = (name, round(size, 1)) if name.startswith('font') else name
        widths = codes.setdefault(key, {})
        for code, _, _, box in span['chars']:
            widths[code] = (box[2] - box[0]) / size
            if code == 0xFFFD:
                replacements.setdefault(key, set()).add(round(widths[code] * 1000))
    aliases = {}
    for name, widths in codes.items():
        if widths.keys() & {0xE050, 0xE052, 0xE062} and widths.keys() & {0xE0A3, 0xE0A4}:
            aliases[name] = 'FinaleMaestro'
        elif widths.keys() & {0xF026, 0xF03F} and 0.28 < widths.get(0xF0CF, 0) < 0.34:
            aliases[name] = 'Petrucci' if widths[0xF0CF] < 0.30 else 'Maestro'
        elif (isinstance(name, str) and name.startswith('CIDFont+') and widths
              and all((code, round(width * 1000)) in {(0xF055, 662), (0xF075, 664)}
                      for code, width in widths.items())):
            aliases[name] = 'Maestro'
        elif (abs(widths.get(ord('&'), 0) - 0.709) < 0.002
              and (abs(widths.get(ord('œ'), 0) - 0.319) < 0.002
                   or abs(widths.get(ord('˙'), 0) - 0.328) < 0.002)):
            aliases[name] = 'Maestro'
        elif (abs(widths.get(ord('&'), 0) - 0.676) < 0.002
              and abs(widths.get(ord('œ'), 0) - 0.291) < 0.002):
            aliases[name] = 'Petrucci'
        elif (abs(widths.get(ord('&'), 0) - 0.681) < 0.002
              and abs(widths.get(ord('œ'), 0) - 0.358) < 0.002):
            aliases[name] = 'EngraverFontSet'
        elif (abs(widths.get(ord('a'), 0) - 0.535) < 0.002
              and abs(widths.get(ord('k'), 0) - 0.244) < 0.002):
            aliases[name] = 'NWC2STDA'
        elif name in replacements:
            sizes = replacements[name]
            if sizes & {708, 709, 723} and {319, 328} <= sizes:
                aliases[name] = 'MaestroSubset'
            elif sizes & {641, 670, 671} and {329, 346} <= sizes:
                aliases[name] = 'Emmentaler'
    return aliases


def _printed_carets(page, heads):
    """Find symmetric peaks within a stroked path above the printed music."""
    if page is None or not heads:
        return
    for path in page.get_cdrawings():
        if path.get('type') != 's':
            continue
        left, right = [], []
        for item in path['items']:
            if item[0] != 'l':
                continue
            (_, base), (x, tip) = sorted(item[1:], key=lambda pt: -pt[1])
            height = base - tip
            span = item[2][0] - item[1][0]
            if height > 1 and .4 < abs(span) / height < .6:
                (left if min(item[1][0], item[2][0]) < x else right).append((x, tip, base))
        positions = []
        for x, y, base in left:
            if not any(abs(x - u) + abs(y - v) + abs(base - z) < .6 for u, v, z in right):
                continue
            center = (y + base) / 2
            if any(abs(x - u) + abs(center - v) < 1 for u, v in positions):
                continue
            for note in heads:
                size = note['size']
                if (.20 * size < base - y < .30 * size and abs(note['x'] - x) < .20 * size
                        and .32 * size <= note['y'] - center < 1.65 * size):
                    positions.append((x, center))
                    yield _entry('strong-accent', x, center, size)
                    break


def _staccato_rows(dots: list[dict], heads: list[dict]):
    """Label groups of dots above or below consecutive noteheads."""
    candidates = []
    for dot in dots:
        x, y, size = dot['x'], dot['y'], dot['size']
        # A dot to the right of a notehead can extend its duration.
        if any(0.15 * size < x - h['x'] < size and abs(h['y'] - y) < 0.16 * size for h in heads):
            continue
        if any(abs(x - h['x']) < 0.14 * size and 0.2 * size < abs(y - h['y']) < 1.45 * size for h in heads):
            candidates.append(dot)
    for dot in candidates:
        size = dot['size']
        if sum(0.4 * size < abs(other['x'] - dot['x']) < 4 * size
               and abs(other['y'] - dot['y']) < 0.25 * size for other in candidates) >= 2:
            yield dot


def _type3_count(spans: list[dict], index: int):
    """The printer can use separate Type 3 fonts for words, digits and parentheses."""
    size = spans[index]['size']
    run = []
    words = []
    for span in spans[index:index + 5]:
        if (not span['font'].startswith('Type3') or span['size'] != size or span.get('type') == 3
                or span.get('opacity') == 0):
            return
        run.extend(span['chars'])
        words.extend(''.join(chr(c[0]) for c in span['chars']).split())
        text = ' '.join(words)
        if not re.fullmatch(r'Sung \d+ times(?: on the Feast)?', text, re.I):
            continue
        ink = [c for c in run if not chr(c[0]).isspace()]
        left, right = min(c[2][0] for c in ink), max(c[3][2] for c in ink)
        top, bottom = min(c[2][1] for c in ink), max(c[2][1] for c in ink)
        if bottom - top <= 2 * size and right - left <= 12 * size:
            yield _entry('repeat', (left + right) / 2, (top + bottom) / 2 - size * 0.33, size)
        return


def _letter_tempos(spans: list[dict], tempos: list[dict]):
    """Some PDF writers draw each character of a direction separately."""
    run = []
    font, size = '', 0
    for span in spans:
        chars = span['chars']
        single = (len(chars) == 1 and span['font'] not in _FONTS and span['size'] > 0
                  and span.get('type') != 3 and span.get('opacity') != 0 and chr(chars[0][0]).isalnum())
        if run and (not single or span['font'] != font or span['size'] != size
                    or abs(chars[0][2][1] - run[0][2][1]) > 0.05 * size
                    or abs(chars[0][2][0] - run[-1][3][2]) > 0.15 * size):
            yield from _tempo_word(run, size, font, spans, tempos)
            run = []
        if single:
            font, size = span['font'], span['size']
            run.append(chars[0])
    if run:
        yield from _tempo_word(run, size, font, spans, tempos)


def _tempo_word(run, size, font, spans, tempos):
    if len(run) in (2, 3) and _REPEAT_FACTOR.fullmatch(''.join(chr(c[0]) for c in run)):
        yield from _line_marks(run, size, font, spans, tempos)
    if len(run) >= 4:
        word = ''.join(chr(c[0]) for c in run)
        if direction := _english_direction(word, run, size, font, spans, tempos):
            yield direction


def _references(spans, heads):
    """Read the number of printed pointers, including pointers in separate text spans."""
    if not heads:
        return
    shapes = {('Maestro', 42): (432, '❉', .195), ('Maestro', 0xF02A): (432, '❉', .195),
              ('Wingdings', 0xF0E8): (1067, '➔', .36)}
    symbols = set()
    for s in spans:
        if (s['font'] not in ('Maestro', 'Wingdings') or s['size'] <= 0
                or s.get('type') == 3 or s.get('opacity') == 0):
            continue
        for code, _, (x, y), box in s['chars']:
            shape = shapes.get((s['font'], code))
            if shape and round((box[2] - x) * 1000 / s['size']) == shape[0]:
                level = round(y - s['size'] * shape[2], 2)
                symbols.add((shape[1], s['size'], level, x, box[2]))
    rows = []
    for sign, size, y, left, right in sorted(symbols):
        if not rows or rows[-1][:2] != (sign, size) or y - rows[-1][2] > .1 * size:
            rows.append((sign, size, y, []))
        rows[-1][3].append((left, right))
    for sign, size, y, positions in rows:
        runs = []
        for x, end in sorted(positions):
            if runs and abs(x - runs[-1][-1][1]) < .2 * size:
                runs[-1].append((x, end))
            else:
                runs.append([(x, end)])
        for run in runs:
            center = (run[0][0] + run[-1][1]) / 2
            if sign == '➔' and not any(h['x'] < center and 0 < y - h['y'] < 7 * size for h in heads):
                continue
            item = _entry('proceed' if sign == '➔' else 'performance-note', center, y, size)
            yield dict(item, text=sign * len(run))


def _page(spans: list[dict], page=None) -> dict:
    groups = {'head': [], 'treble': [], 'bass': [], 'single-wave': []}
    marks = []
    signs = []
    prose_signs = []
    origins = {}
    dots = []
    captions = []
    seen = set()
    known = False
    tempos = tempo_marks(spans)
    aliases = _subset_fonts(spans)
    last_head = None
    for index, span in enumerate(spans):
        name, size = span['font'], span['size']
        font = aliases.get((name, round(size, 1)), aliases.get(name, name)) if aliases else name
        previous, last_head = last_head, None
        if size <= 0 or span.get('type') == 3 or span.get('opacity') == 0:
            continue
        if font not in _FONTS:
            if (font.startswith('Type3') and 4 <= len(span['chars']) <= 10
                    and ''.join(chr(c[0]) for c in span['chars']).strip().lower() == 'sung'):
                marks.extend(_type3_count(spans, index))
            # A PDF can print the words on either side of a nonbreaking space separately.
            if index + 2 < len(spans) and len(span['chars']) in (1, 2, 4):
                space, following = spans[index + 1:index + 3]
                first = ''.join(chr(c[0]) for c in span['chars']).lower()
                if ((first == 'with' or first.isdigit())
                        and len(space['chars']) == 1 and chr(space['chars'][0][0]).isspace()
                        and following['font'] == font and following.get('type') != 3 and following.get('opacity') != 0
                        and ''.join(chr(c[0]) for c in following['chars']).lower() == ('motion' if first == 'with' else 'times')):
                    span = dict(span, chars=[*span['chars'], *space['chars'], *following['chars']])
            # An ison name can use a smaller accidental on the same baseline.
            if (index and 'bold' in font.lower() and len(span['chars']) == 1
                    and chr(span['chars'][0][0]) in _ISON_SIGNS):
                left = spans[index - 1]
                if (left['font'] == font and left['size'] > size and left.get('type') != 3
                        and left.get('opacity') != 0 and len(left['chars']) == 1
                        and chr(left['chars'][0][0]) in 'ABCDEFG'
                        and abs(left['chars'][0][2][1] - span['chars'][0][2][1]) < 0.05 * size):
                    span = dict(left, chars=[left['chars'][0], span['chars'][0]])
            for entry in _text_marks(span, spans, tempos, page):
                # Some PDF writers paint a bold instruction twice at the same location.
                key = ('text', entry['mark'], entry['x'], entry['y'])
                if key in seen:
                    continue
                seen.add(key)
                if entry['mark'] in ('coda', 'segno'):
                    captions.append(entry)
                else:
                    marks.append(entry)
            continue
        entries = []
        chars = span['chars']
        for index, (code, _, (x, y), box) in enumerate(chars):
            width = box[2] - box[0]
            if font in ('Maestro', 'Petrucci') and code in (0x2E, 0xF02E):
                key = ('dot', round(x, 1), round(y, 1))
                if key not in seen:
                    dots.append(_entry('staccato', x + width / 2, y, size))
                    seen.add(key)
                continue
            mark = _glyph(font, code, width / size)
            if mark == 'tenuto' and 0 < index < len(chars) - 1:
                # A metronome range can use the tenuto glyph for the dash.
                if all(48 <= (chars[j][0] & 255) <= 57 for j in (index - 1, index + 1)):
                    continue
            # Oversize dash glyphs can mask part of a breve in legacy files.
            if mark == 'tenuto' and font == 'Petrucci' and size > 36:
                continue
            if not mark:
                continue
            known = True
            # A second print operation can paint the same symbol twice.
            key = (mark, round(x, 1), round(y, 1))
            if key in seen:
                continue
            seen.add(key)
            y += size * _offset(font, code, mark)
            target = signs if mark in _ACCIDENTALS else groups.get(mark, marks)
            entry = _entry(mark, x + width / 2, y, size)
            if code == 0xE096 and mark == 'breath-mark':
                # Exclude commas between numbers in a time signature.
                if any(0xE080 <= c <= 0xE089 and abs(lx - x) < size * .65 and abs(ly - y) < size * .4
                       for s in spans if s['font'] == font for c, _, (lx, ly), _ in s['chars']):
                    continue
                entry['_check_staff'] = True
            if mark == 'breath-mark' and code in (0x2264, 0xE4D0):
                # A typesetter can overprint the same V with small horizontal shifts.
                if any(m.get('shape') == 'upbow' and abs(m['x'] - entry['x']) < size * 0.04
                       and abs(m['y'] - entry['y']) < size * 0.04 for m in marks):
                    continue
                entry.update(shape='upbow', placement='above')
            if mark in _ACCIDENTALS:
                symbol = chr(code - 0xF000 if 0xF000 <= code < 0xF100 else code)
                origins[entry['x'], entry['y'], mark] = font, symbol, width
                # The Bach sharp sits one eighth of an em above the baseline of the pitch letter.
                if font == 'Bach' and _in_sentence(x, x + width, y + size / 8, size, font, spans):
                    prose_signs.append(dict(entry, context='prose'))
                    continue
                if font == 'Bach' or (font == 'Maestro' and symbol == 'i'):
                    entry['_editorial'] = True
            if font == 'Maestro' and code in (ord('['), 0xF05B, ord('{'), 0xF07B, 0x201C, 0x39C, 0xF8E5):
                entry['_parenthesized'] = True
            if mark == 'tenuto' and font in _LEGACY_FONTS and _above_vowel(entry, spans):
                continue
            target.append(entry)
            if entries and abs(entry['y'] - entries[-1]['y']) > size * 1.5:
                _check_run(entries)
                entries = []
            entries.append(entry)
        _check_run(entries)
        if len(entries) == 1 and len(chars) == 1 and font in _LEGACY_FONTS:
            # An exporter can use separate text commands for the melody head
            # and its sign, then draw the closer ison head at the same pitch.
            if entries[0]['mark'] == 'head':
                last_head = entries[0]
            elif previous and previous['size'] == entries[0]['size']:
                _check_run([previous, entries[0]])
    marks = [m for m in marks if m.get('shape') != 'upbow' or not any(
        abs(h['x'] - m['x']) < .15 * m['size'] and abs(h['y'] - m['y']) < .15 * m['size']
        for h in groups['head'])]
    # A symbol with its name alongside it denotes one navigation target.
    standalone = []
    for caption in captions:
        candidates = [m for m in marks if m['mark'] == caption['mark'] and 'caption' not in m
                      and 0 < caption['x'] - m['x'] < 1.6 * m['size']
                      and abs(caption['y'] - m['y']) < 0.25 * m['size']]
        if candidates:
            symbol = max(candidates, key=lambda m: m['x'])
            symbol['caption'] = caption
        else:
            standalone.append(caption)
    marks.extend(standalone)
    marks.extend(_ending_titles(spans, groups['treble'] + groups['bass']))
    marks.extend(_letter_tempos(spans, tempos))
    marks = [m for m in marks if not m.pop('_check_staff', False) or _above_staff(m, groups)]
    marks.extend(tempos)
    local, keys, unclear = _classify_signs(signs, groups['treble'] + groups['bass'], groups['head'])
    unclear = _resolve_signs(unclear, local, keys, signs, groups, spans, origins, page)
    anchors = groups['head'] + groups['treble'] + groups['bass']
    other = _off_staff_signs(unclear, spans, anchors, marks) + prose_signs
    if other:
        positions = {(s['x'], s['y'], s['mark']) for s in other}
        unclear = [s for s in unclear if (s['x'], s['y'], s['mark']) not in positions]
    marks.extend(_staccato_rows(dots, groups['head']))
    for wave in groups['single-wave']:
        x, y, size = wave['x'], wave['y'], wave['size']
        if any(abs(x - u) < .8 * size and abs(y - v) < .15 * size
               and (chr(c) in 'º¡™£¢∞§¶•ª0123456789' or 0xF030 <= c <= 0xF039 or 0xE080 <= c <= 0xE089)
               for row in spans for c, _, (u, v), _ in row['chars']):
            continue
        if any(abs(x - h['x']) < .25 * size and 0 < h['y'] - y < 2 * size for h in groups['head']):
            marks.append(wave)
    marks.extend(_printed_carets(page, groups['head']))
    marks.extend(_references(spans, groups['head']))
    return {'coverage': 'partial' if known or marks else 'unsupported', 'marks': marks + local,
            'key_accidentals': keys, 'unclear_accidentals': unclear, **({'non_note_accidentals': other} if other else {})}


def _visible_spans(page) -> list[dict]:
    """Omit glyphs outside a clipping path or under a later image."""
    spans = page.get_texttrace()
    if not spans:
        return spans
    # The trace can include a complete score behind a clip that shows one system.
    # MuPDF applies the active clip when it extracts structured text.
    origins = None
    if re.search(rb'(?:^|\s)W\*?\s', page.read_contents()):
        blocks = page.get_text('rawdict')['blocks']
        origins = {(round(x, 1), round(y, 1)) for block in blocks for line in block.get('lines', ())
                   for run in line['spans'] for char in run['chars'] for x, y in [char['origin']]}
    images = ([(i, box) for i, (kind, box) in enumerate(page.get_bboxlog()) if kind == 'fill-image']
              if page.get_images() else [])
    if not images and origins is None:
        return spans
    visible = []
    for span in spans:
        covers = [box for i, box in images if i > span['seqno']]
        if not covers and origins is None:
            visible.append(span)
            continue
        chars = []
        for char in span['chars']:
            x0, y0, x1, y1 = char[3]
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            clipped = origins is not None and (round(char[2][0], 1), round(char[2][1], 1)) not in origins
            if not clipped and not any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in covers):
                chars.append(char)
            elif chars:
                visible.append(dict(span, chars=chars))
                chars = []
        if chars:
            visible.append(dict(span, chars=chars))
    return visible


def _document(path: str) -> list[dict]:
    import pymupdf

    reserved = reserved_pages.index().get(Path(path).resolve(), ())
    rows = []
    try:
        with pymupdf.open(path) as doc:
            reserved_pages.omit(sum(n <= len(doc) for n in reserved))
            for number in range(1, len(doc) + 1):
                if number in reserved:
                    continue
                try:
                    page = doc[number - 1]
                    result = _page(_visible_spans(page), page)
                except Exception as exc:
                    result = {'coverage': 'error', 'error': repr(exc), 'marks': []}
                rows.append(dict(pdf=path, page=number, **result))
    except Exception as exc:
        rows.append(dict(pdf=path, page=0, coverage='error', error=repr(exc), marks=[]))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Specify at least one worker.')
    files = sorted({str(p) for folder in args.directories for p in folder.rglob('*')
                    if p.is_file() and p.suffix.lower() == '.pdf'})
    if not files:
        parser.error('No PDFs found. Check the input directories.')
    counts = Counter()
    labels = Counter()
    keys = unclear = 0
    non_note = Counter()
    if args.output.resolve() in {Path(name).resolve() for name in files}:
        parser.error('Select an output path outside the input PDFs.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as stream, mp.Pool(args.workers) as pool:
        for rows in pool.imap(_document, files):
            for row in rows:
                counts[row['coverage']] += 1
                labels.update(m['mark'] for m in row['marks'])
                keys += len(row.get('key_accidentals', ()))
                unclear += len(row.get('unclear_accidentals', ()))
                non_note.update(s['context'] for s in row.get('non_note_accidentals', ()))
                print(json.dumps(row, ensure_ascii=False), file=stream)
    print(json.dumps({'pdfs': len(files), 'pages': counts, 'marks': labels,
                      'key_accidentals': keys, 'unclear_accidentals': unclear, 'non_note_accidentals': non_note}, indent=2))
    return int(bool(counts['error']))


if __name__ == '__main__':
    raise SystemExit(main())
