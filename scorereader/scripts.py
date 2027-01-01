"""Multilingual script, normalization, and language helpers for liturgical lyrics.

Supports English/Latin plus the four Orthodox liturgical scripts:
  - Church Slavonic (Cyrillic + Old Cyrillic letters + combining titlo/accent marks U+0400..052F,
    U+2DE0..2DFF, U+A640..A69F)
  - Cyrillic / Russian (modern Cyrillic U+0400..04FF)
  - Greek (Modern & Polytonic Greek U+0370..03FF, U+1F00..1FFF, plus legacy SymbolGreek / SuperGreek
    PDF font decoding used across 241 Antiochian Archdiocese PDFs)
  - Arabic (U+0600..06FF, combining tashkeel harakat, Presentation Forms U+FB50..FEFF -> NFKC
    logical Unicode Arabic, and visual-to-logical RTL glyph run reordering for PDF text)

Pure Python standard library only (zero third-party or network dependencies).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import unicodedata

# Friendly CLI / env language aliases -> Tesseract traineddata code
LANGUAGE_ALIASES: dict[str, str] = {
    'auto': 'auto',
    'english': 'eng', 'en': 'eng', 'eng': 'eng',
    'russian': 'rus', 'ru': 'rus', 'rus': 'rus', 'cyrillic': 'rus',
    'slavonic': 'chu', 'church_slavonic': 'chu', 'church-slavonic': 'chu',
    'old_slavonic': 'chu', 'old-slavonic': 'chu', 'cu': 'chu', 'chu': 'chu',
    'greek': 'ell', 'el': 'ell', 'ell': 'ell',
    'polytonic': 'grc', 'ancient_greek': 'grc', 'ancient-greek': 'grc', 'grc': 'grc',
    'arabic': 'ara', 'ar': 'ara', 'ara': 'ara',
    'romanian': 'ron', 'ro': 'ron', 'ron': 'ron',
    'serbian': 'srp', 'sr': 'srp', 'srp': 'srp',
    'bulgarian': 'bul', 'bg': 'bul', 'bul': 'bul',
    'ukrainian': 'ukr', 'uk': 'ukr', 'ukr': 'ukr',
}

# Human-readable install hints when a requested Tesseract traineddata pack is not installed locally
TESSERACT_HINTS: dict[str, str] = {
    'rus': 'Russian Cyrillic (e.g. tesseract-data-rus / tesseract-ocr-rus)',
    'chu': 'Church Slavonic (chu.traineddata; or use --language rus for Cyrillic approximations)',
    'ell': 'Modern Greek (e.g. tesseract-data-ell / tesseract-ocr-ell)',
    'grc': 'Polytonic / Ancient Greek (e.g. tesseract-data-grc / tesseract-ocr-grc)',
    'ara': 'Arabic (e.g. tesseract-data-ara / tesseract-ocr-ara)',
}

# Ordered sibling-script traineddata fallbacks when an exact liturgical dialect pack is not installed
LANGUAGE_FALLBACKS: dict[str, tuple[str, ...]] = {
    'chu': ('rus', 'ukr', 'bul', 'srp'),
    'rus': ('ukr', 'bul', 'chu', 'srp'),
    'grc': ('ell',),
    'ell': ('grc',),
}

_DEFAULT_TESS_CACHE: dict[tuple[str, str], tuple[set[str], str | None]] = {}

# Base vowels (after NFD stripping of combining diacritics) across Latin, Cyrillic/Slavonic, and Greek.
# Arabic is an abjad (short vowels are optional combining marks) and handled via is_abjad_text().
_BASE_VOWELS = frozenset(
    'aeiouy'                        # Latin
    'аеиоуыэюяѣѵѧѫѩѭєіїѡѿѹꙋ'        # Russian & Church Slavonic Cyrillic
    'αεηιουω'                       # Greek (all polytonic vowels strip to these 7 base letters in NFD!)
)

# Directional / invisible PDF formatting characters to strip from lyrics
_BIDI_CTRL_RE = re.compile(r'[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]')
_CID_TOKEN_RE = re.compile(r'\(cid:(\d+)\)')
_PUA_RE = re.compile(r'[\ue000-\uf8ff]')

# Reverse lookup for non-ASCII characters of Adobe StandardEncoding (used by PDF Type 1 fonts without /Encoding).
_STD_ENC_REV: dict[str, int] = {
    '’': 39, '‘': 96, '¡': 161, '¢': 162, '£': 163, '⁄': 164, '¥': 165, 'ƒ': 166, '§': 167,
    '¤': 168, "'": 169, '“': 170, '«': 171, '‹': 172, '›': 173, 'ﬁ': 174, 'ﬂ': 175, '–': 177,
    '†': 178, '‡': 179, '·': 180, '¶': 182, '•': 183, '‚': 184, '„': 185, '”': 186, '»': 187,
    '…': 188, '‰': 189, '¿': 191, '`': 193, '´': 194, 'ˆ': 195, '˜': 196, '¯': 197, '˘': 198,
    '˙': 199, '¨': 200, '˚': 202, '¸': 203, '˝': 205, '˛': 206, 'ˇ': 207, '—': 208, 'Æ': 225,
    'ª': 227, 'Ł': 232, 'Ø': 233, 'Œ': 234, 'º': 235, 'æ': 241, 'ı': 245, 'ł': 248, 'ø': 249,
    'œ': 250, 'ß': 251,
}

# ---------------------------------------------------------------------------
# Legacy SymbolGreek / SuperGreek / GraecaII (SPIonic / St. Anthony's) & SGreek -> Polytonic UTF-8 Greek
# ---------------------------------------------------------------------------
_SYM_GREEK_LETTERS: dict[str, str] = {
    'a': 'α', 'b': 'β', 'c': 'χ', 'd': 'δ', 'e': 'ε', 'f': 'φ', 'g': 'γ', 'h': 'η',
    'i': 'ι', 'k': 'κ', 'l': 'λ', 'm': 'μ', 'n': 'ν', 'o': 'ο', 'p': 'π', 'q': 'θ',
    'r': 'ρ', 's': 'σ', 't': 'τ', 'u': 'υ', 'w': 'ω', 'x': 'ξ', 'y': 'ψ', 'z': 'ζ',
    '"': 'ς',
    'A': 'Α', 'B': 'Β', 'C': 'Χ', 'D': 'Δ', 'E': 'Ε', 'F': 'Φ', 'G': 'Γ', 'H': 'Η',
    'I': 'Ι', 'K': 'Κ', 'L': 'Λ', 'M': 'Μ', 'N': 'Ν', 'O': 'Ο', 'P': 'Π', 'Q': 'Θ',
    'R': 'Ρ', 'S': 'Σ', 'T': 'Τ', 'U': 'Υ', 'W': 'Ω', 'X': 'Ξ', 'Y': 'Ψ', 'Z': 'Ζ',
}
# Post-vowel combining accents/breathings in SymbolGreek / SuperGreek / GraecaII
_SYM_GREEK_POST: dict[str, str] = {
    'v': '\u0301',          # acute
    ';': '\u0300',          # grave
    "'": '\u0342',          # circumflex
    'j': '\u0313',          # smooth breathing
    'J': '\u0314',          # rough breathing
    '[': '\u0313\u0301',    # smooth + acute
    '{': '\u0314\u0301',    # rough + acute
    ']': '\u0313\u0300',    # smooth + grave
    '}': '\u0314\u0300',    # rough + grave
    '\\': '\u0313\u0342',   # smooth + circumflex
    '|': '\u0314\u0342',    # rough + circumflex
    '/': '\u0345',          # iota subscript
    'V': '\u0308',          # diaeresis
    '>': '\u0308',          # diaeresis (e.g. Mwu>shv" -> Μωϋσῆς)
    '?': '\u0308\u0301',    # diaeresis + acute (e.g. !Hsai?a" -> Ἠσαΐας, Daui?d -> Δαυΐδ)
    '<': '\u0308\u0300',    # diaeresis + grave
}
# Pre-capital combining breathings/accents in SymbolGreek (placed immediately BEFORE an uppercase letter)
_SYM_GREEK_PRE: dict[str, str] = {
    '@': '\u0314',          # rough breathing before capital (e.g. @O -> Ὁ, @R -> Ῥ)
    '!': '\u0313',          # smooth breathing before capital
    '$': '\u0314\u0301',    # rough + acute before capital (e.g. $O -> Ὅ)
    '#': '\u0313\u0301',    # smooth + acute before capital
    '%': '\u0314\u0300',    # rough + grave before capital
    '^': '\u0313\u0300',    # smooth + grave before capital
    '&': '\u0314\u0342',    # rough + circumflex before capital
    '*': '\u0313\u0342',    # smooth + circumflex before capital
}

# Silver Mountain Software SGreek (`Sgreek-Medium`) Beta-Code keyboard layout (where X/x -> Χ/χ, C/c -> Ξ/ξ, V/v -> ς)
_SGREEK_LETTERS: dict[str, str] = {
    'a': 'α', 'b': 'β', 'c': 'ξ', 'd': 'δ', 'e': 'ε', 'f': 'φ', 'g': 'γ', 'h': 'η',
    'i': 'ι', 'j': 'ς', 'k': 'κ', 'l': 'λ', 'm': 'μ', 'n': 'ν', 'o': 'ο', 'p': 'π',
    'q': 'θ', 'r': 'ρ', 's': 'σ', 't': 'τ', 'u': 'υ', 'v': 'ς', 'w': 'ω', 'x': 'χ',
    'y': 'ψ', 'z': 'ζ',
    'A': 'Α', 'B': 'Β', 'C': 'Ξ', 'D': 'Δ', 'E': 'Ε', 'F': 'Φ', 'G': 'Γ', 'H': 'Η',
    'I': 'Ι', 'K': 'Κ', 'L': 'Λ', 'M': 'Μ', 'N': 'Ν', 'O': 'Ο', 'P': 'Π', 'Q': 'Θ',
    'R': 'Ρ', 'S': 'Σ', 'T': 'Τ', 'U': 'Υ', 'W': 'Ω', 'X': 'Χ', 'Y': 'Ψ', 'Z': 'Ζ',
}

# ---------------------------------------------------------------------------
# Legacy Church Slavonic (`Church-Slavonic` UCS8 keyboard layout, `VremyaFWF`, `CyrillicLasCC`)
# ---------------------------------------------------------------------------
# Keyboard-mapped UCS8 `Church-Slavonic` (ЙЦУКЕН on QWERTY + Slavonic diacritics/titlos/precomposed vowels)
_CHURCH_SLAVONIC_BYTES: dict[int, str] = {
    0x20: ' ', 0x2C: 'б', 0x2E: 'ю', 0x2F: '.',
    0x25: 'е\u0301',        # precomposed accented е́ ('djcrh%ct' -> 'воскре́се')
    0x31: '\u2ded\u0487',   # slovotitlo ('ⷭ҇': ':h1nj2c]' -> 'Хрⷭ҇то́съ')
    0x32: '\u0301',         # oxia (acute accent)
    0x33: '\u0300',         # varia (grave accent)
    0x34: '\u0486',         # psili (smooth breathing)
    0x35: '\u0486\u0301',   # iso (psili + oxia)
    0x36: '\u0486\u0300',   # apostrof (psili + varia)
    0x37: '\u0483',         # titlo
    0x38: '\u0311',         # kamora (inverted breve)
    0x3A: 'Х',              # capital Her (':h1nj2c]' / ':h(cid:215)cnj2c]')
    0x3B: 'ж',
    0x3C: 'Б', 0x3E: 'Ю',
    0x41: 'Ф', 0x42: 'И', 0x43: 'С', 0x44: 'В', 0x45: 'У', 0x46: 'А', 0x47: 'П', 0x48: 'Р',
    0x49: 'Ш', 0x4A: 'О', 0x4B: 'Л', 0x4C: 'Д', 0x4D: 'Ь', 0x4E: 'Т', 0x4F: 'Щ', 0x50: 'З',
    0x51: 'Й', 0x52: 'К', 0x53: 'Ы', 0x54: 'Е', 0x55: 'Г', 0x56: 'М', 0x57: 'Ц', 0x58: 'Ч',
    0x59: 'Н', 0x5A: 'Я',
    0x5B: 'х', 0x5D: 'ъ',
    0x61: 'ф', 0x62: 'и', 0x63: 'с', 0x64: 'в', 0x65: 'у', 0x66: 'а', 0x67: 'п', 0x68: 'р',
    0x69: 'ш', 0x6A: 'о', 0x6B: 'л', 0x6C: 'д', 0x6D: 'ь', 0x6E: 'т', 0x6F: 'щ', 0x70: 'з',
    0x71: 'й', 0x72: 'к', 0x73: 'ы', 0x74: 'е', 0x75: 'г', 0x76: 'м', 0x77: 'ц', 0x78: 'ч',
    0x79: 'н', 0x7A: 'я',
    0x7B: 'Х', 0x7D: 'Ъ',
    0xD7: 'і', 0xB7: 'І',   # idotless / decimal і (e.g. ':h(cid:215)cnj2c]' -> 'Хрісто́съ')
    0xE3: 'ѣ', 0xC3: 'Ѣ',
    0xF6: 'ѣ', 0xD6: 'Ѣ',
}

# Linguist's Software `CyrillicLasCC` (LaserCyrillic pre-reform font: MacCyrillic + pre-reform yat/fita/izhitsa)
_CYRILLIC_LAS_OVERRIDES: dict[int, str] = {
    0xD6: 'Ѣ', 0xF6: 'ѣ',   # pre-reform yat (e.g. 'ª(cid:240)(cid:238)- Æ(cid:246)ıœ' -> 'гро- бѣхъ')
    0xD7: 'І', 0xF7: 'і',
    0xD8: 'Ѳ', 0xF8: 'ѳ',
    0xD9: 'Ѵ', 0xF9: 'ѵ',
}

# Legacy Romanian `Rimes` (`Rimes-Italic`, `Rimes-Roman`, `Rimes-Bold`) diacritic substitutions
_RIMES_ROMANIAN_MAP = str.maketrans({
    '\u00e6': 'ă', '\u00c6': 'Ă',   # ae / AE -> ă / Ă
    '\u00f8': 'ș', '\u00d8': 'Ș',   # oslash / Oslash -> ș / Ș
    '\ufb02': 'ț', '\u0094': 'ț',   # fl ligature / 0x94 -> ț
    '\ufb01': 'Ț', '\u0093': 'Ț',   # fi ligature / 0x93 -> Ț
})

# Legacy `ArabicNaskhSSK` visual-order ASCII/Latin-1 glyph mapping
_ARABIC_NASKH_SSK_MAP: dict[str, str] = {
    'A': 'ا', 'B': 'ا', 'À': 'م', 'Â': 'م', '»': 'ل', 'Î': 'ي',
    'n': 'س', '\\': 'ح', '³': 'ق', ' ': ' ', '-': '-', '.': '.', '،': '،', ',': '،',
}

# ---------------------------------------------------------------------------
# PostScript / Adobe Glyph List / afii / Polytonic Greek / Slavonic glyph-name table
# ---------------------------------------------------------------------------
# Official Adobe Glyph List `afii10017`..`afii10846` Cyrillic & Old Cyrillic mapping
_AFII_CYRILLIC: dict[int, str] = {
    10017: 'А', 10018: 'Б', 10019: 'В', 10020: 'Г', 10021: 'Д', 10022: 'Е', 10023: 'Ё', 10024: 'Ж',
    10025: 'З', 10026: 'И', 10027: 'Й', 10028: 'К', 10029: 'Л', 10030: 'М', 10031: 'Н', 10032: 'О',
    10033: 'П', 10034: 'Р', 10035: 'С', 10036: 'Т', 10037: 'У', 10038: 'Ф', 10039: 'Х', 10040: 'Ц',
    10041: 'Ч', 10042: 'Ш', 10043: 'Щ', 10044: 'Ъ', 10045: 'Ы', 10046: 'Ь', 10047: 'Э', 10048: 'Ю',
    10049: 'Я', 10050: 'Ґ', 10051: 'Ђ', 10052: 'Ѓ', 10053: 'Є', 10054: 'Ѕ', 10055: 'І', 10056: 'Ї',
    10057: 'Ј', 10058: 'Љ', 10059: 'Њ', 10060: 'Ћ', 10061: 'Ќ', 10062: 'Ў', 10063: 'Џ',
    10065: 'а', 10066: 'б', 10067: 'в', 10068: 'г', 10069: 'д', 10070: 'е', 10071: 'ё', 10072: 'ж',
    10073: 'з', 10074: 'и', 10075: 'й', 10076: 'к', 10077: 'л', 10078: 'м', 10079: 'н', 10080: 'о',
    10081: 'п', 10082: 'р', 10083: 'с', 10084: 'т', 10085: 'у', 10086: 'ф', 10087: 'х', 10088: 'ц',
    10089: 'ч', 10090: 'ш', 10091: 'щ', 10092: 'ъ', 10093: 'ы', 10094: 'ь', 10095: 'э', 10096: 'ю',
    10097: 'я', 10098: 'ґ', 10099: 'ђ', 10100: 'ѓ', 10101: 'є', 10102: 'ѕ', 10103: 'і', 10104: 'ї',
    10105: 'ј', 10106: 'љ', 10107: 'њ', 10108: 'ћ', 10109: 'ќ', 10110: 'ў', 10111: 'џ',
    10145: 'Ѕ', 10146: 'Ѣ', 10147: 'Ѳ', 10148: 'Ѵ', 10193: 'ѕ', 10194: 'ѣ', 10195: 'ѳ', 10196: 'ѵ',
    10846: 'ә',
}

_PS_GREEK_BASES: dict[str, str] = {
    'Alpha': 'Α', 'Beta': 'Β', 'Gamma': 'Γ', 'Delta': 'Δ', 'Epsilon': 'Ε', 'Zeta': 'Ζ',
    'Eta': 'Η', 'Theta': 'Θ', 'Iota': 'Ι', 'Kappa': 'Κ', 'Lambda': 'Λ', 'Lamda': 'Λ',
    'Mu': 'Μ', 'Nu': 'Ν', 'Xi': 'Ξ', 'Omicron': 'Ο', 'Pi': 'Π', 'Rho': 'Ρ',
    'Sigma': 'Σ', 'Tau': 'Τ', 'Upsilon': 'Υ', 'Phi': 'Φ', 'Chi': 'Χ', 'Psi': 'Ψ', 'Omega': 'Ω',
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ε', 'zeta': 'ζ',
    'eta': 'η', 'theta': 'θ', 'iota': 'ι', 'kappa': 'κ', 'lambda': 'λ', 'lamda': 'λ',
    'mu': 'μ', 'nu': 'ν', 'xi': 'ξ', 'omicron': 'ο', 'pi': 'π', 'rho': 'ρ',
    'sigma': 'σ', 'sigma1': 'ς', 'finalsigma': 'ς', 'varsigma': 'ς', 'sigmafinal': 'ς',
    'tau': 'τ', 'upsilon': 'υ', 'phi': 'φ', 'phi1': 'ϕ', 'theta1': 'ϑ',
    'chi': 'χ', 'psi': 'ψ', 'omega': 'ω', 'omega1': 'ϖ',
}
_PS_GREEK_BASE_RE = re.compile(
    r'^(' + '|'.join(sorted(_PS_GREEK_BASES, key=len, reverse=True)) + r')([A-Za-z0-9_]*)$'
)
_PS_GREEK_MOD_RE = re.compile(
    r'(iotasubscript|ypogegrammeni|prosgegrammeni|iotasub|circumflex|perispomeni|diaeresis|dieresis|'
    r'smooth|lenis|psili|rough|asper|dasia|circum|tilde|acute|tonos|oxia|grave|varia|macron|breve|iota)'
)
_PS_GREEK_MODS: dict[str, str] = {
    'lenis': '\u0313', 'psili': '\u0313', 'smooth': '\u0313',
    'asper': '\u0314', 'dasia': '\u0314', 'rough': '\u0314',
    'dieresis': '\u0308', 'diaeresis': '\u0308',
    'acute': '\u0301', 'tonos': '\u0301', 'oxia': '\u0301',
    'grave': '\u0300', 'varia': '\u0300',
    'circumflex': '\u0342', 'circum': '\u0342', 'perispomeni': '\u0342', 'tilde': '\u0342',
    'macron': '\u0304', 'breve': '\u0306',
    'iotasubscript': '\u0345', 'iotasub': '\u0345', 'iota': '\u0345',
    'ypogegrammeni': '\u0345', 'prosgegrammeni': '\u0345',
}

_PS_SLAVONIC_NAMES: dict[str, str] = {
    'Az': 'А', 'az': 'а', 'Buki': 'Б', 'buki': 'б', 'Vede': 'В', 'vede': 'в',
    'Glagol': 'Г', 'glagol': 'г', 'Dobro': 'Д', 'dobro': 'д',
    'Est': 'Е', 'est': 'е', 'Jesta': 'Е', 'jesta': 'е', 'Estwide': 'Є', 'estwide': 'є',
    'Zhivete': 'Ж', 'zhivete': 'ж', 'Zelo': 'Ѕ', 'zelo': 'ѕ',
    'Zemlja': 'З', 'zemlja': 'з', 'Zemlya': 'З', 'zemlya': 'з',
    'Izhe': 'И', 'izhe': 'и', 'Izhei': 'І', 'izhei': 'і', 'Idotless': 'І', 'idotless': 'і',
    'Yi': 'Ї', 'yi': 'ї', 'Ishort': 'Й', 'ishort': 'й',
    'Kako': 'К', 'kako': 'к', 'Ljudi': 'Л', 'ljudi': 'л', 'Lyudi': 'Л', 'lyudi': 'л',
    'Myslete': 'М', 'myslete': 'м', 'Nash': 'Н', 'nash': 'н',
    'On': 'О', 'on': 'о', 'Onwide': 'Ѻ', 'onwide': 'ѻ',
    'Pokoj': 'П', 'pokoj': 'п', 'Rtsy': 'Р', 'rtsy': 'р',
    'Slovo': 'С', 'slovo': 'с', 'Tverdo': 'Т', 'tverdo': 'т',
    'Uk': 'Ѹ', 'uk': 'ѹ', 'Monographuk': 'Ꙋ', 'monographuk': 'ꙋ', 'Udigraph': 'Ѹ', 'udigraph': 'ѹ',
    'Fert': 'Ф', 'fert': 'ф', 'Her': 'Х', 'her': 'х', 'Kher': 'Х', 'kher': 'х',
    'Ot': 'Ѿ', 'ot': 'ѿ', 'Tsy': 'Ц', 'tsy': 'ц', 'Cherv': 'Ч', 'cherv': 'ч',
    'Sha': 'Ш', 'sha': 'ш', 'Shta': 'Щ', 'shta': 'щ', 'Shcha': 'Щ', 'shcha': 'щ',
    'Jer': 'Ъ', 'jer': 'ъ', 'Yer': 'Ъ', 'yer': 'ъ',
    'Jery': 'Ы', 'jery': 'ы', 'Yery': 'Ы', 'yery': 'ы',
    'Jersoft': 'Ь', 'jersoft': 'ь', 'Yersoft': 'Ь', 'yersoft': 'ь', 'Ery': 'Ь', 'ery': 'ь',
    'Jat': 'Ѣ', 'jat': 'ѣ', 'Yat': 'Ѣ', 'yat': 'ѣ',
    'Ju': 'Ю', 'ju': 'ю', 'Yu': 'Ю', 'yu': 'ю', 'Ja': 'Я', 'ja': 'я', 'Ya': 'Я', 'ya': 'я',
    'Jussmall': 'Ѧ', 'jussmall': 'ѧ', 'Jus_small': 'Ѧ', 'jus_small': 'ѧ', 'Littleyus': 'Ѧ', 'littleyus': 'ѧ',
    'Jusbig': 'Ѫ', 'jusbig': 'ѫ', 'Bigyus': 'Ѫ', 'bigyus': 'ѫ',
    'Ksi': 'Ѯ', 'ksi': 'ѯ', 'Psi': 'Ѱ', 'psi': 'ѱ',
    'Fita': 'Ѳ', 'fita': 'ѳ', 'Izhitsa': 'Ѵ', 'izhitsa': 'ѵ',
    'oxia': '\u0301', 'varia': '\u0300', 'kamora': '\u0311',
    'psili': '\u0486', 'dasia': '\u0485', 'iso': '\u0486\u0301', 'apostrof': '\u0486\u0300',
    'titlo': '\u0483', 'titlolow': '\u0483', 'pokrytie': '\u0487',
    'dobrotitlo': '\u2de3\u0487', 'glagoltitlo': '\u2de2\u0487', 'ontitlo': '\u2dea\u0487',
    'rtsytitlo': '\u2dec\u0487', 'slovotitlo': '\u2ded\u0487', 'chervtitlo': '\u2df1\u0487',
    'hertitlo': '\u2def\u0487',
}

_PS_COMMON_NAMES: dict[str, str] = {
    'space': ' ', 'nbspace': ' ', 'nonbreakingspace': ' ',
    'hyphen': '-', 'minus': '−', 'endash': '–', 'emdash': '—', 'underscore': '_',
    'period': '.', 'comma': ',', 'colon': ':', 'semicolon': ';', 'exclam': '!', 'question': '?',
    'quotesingle': "'", 'quotedbl': '"', 'quoteleft': '‘', 'quoteright': '’',
    'quotedblleft': '“', 'quotedblright': '”', 'quotesinglbase': '‚', 'quotedblbase': '„',
    'guillemotleft': '«', 'guillemotright': '»', 'guilsinglleft': '‹', 'guilsinglright': '›',
    'parenleft': '(', 'parenright': ')', 'bracketleft': '[', 'bracketright': ']',
    'braceleft': '{', 'braceright': '}', 'slash': '/', 'backslash': '\\',
    'asterisk': '*', 'dagger': '†', 'daggerdbl': '‡', 'bullet': '•', 'ellipsis': '…',
    'copyright': '©', 'registered': '®', 'trademark': '™', 'Euro': '€', 'sterling': '£',
    'ampersand': '&', 'at': '@', 'numbersign': '#', 'percent': '%', 'plus': '+', 'equal': '=',
    'dollar': '$', 'dollaroldstyle': '$', 'cent': '¢', 'centoldstyle': '¢', 'yen': '¥',
    'less': '<', 'greater': '>', 'bar': '|', 'brokenbar': '¦', 'asciitilde': '~', 'asciicircum': '^',
    'grave': '`', 'acute': '´', 'dieresis': '¨', 'macron': '¯', 'cedilla': '¸',
    'section': '§', 'paragraph': '¶', 'periodcentered': '·', 'currency': '¤',
    'degree': '°', 'plusminus': '±', 'multiply': '×', 'divide': '÷', 'logicalnot': '¬',
    'ordfeminine': 'ª', 'ordmasculine': 'º', 'exclamdown': '¡', 'questiondown': '¿',
    'onequarter': '¼', 'onehalf': '½', 'threequarters': '¾',
    'onesuperior': '¹', 'twosuperior': '²', 'threesuperior': '³',
    'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
    'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
    'zerooldstyle': '0', 'oneoldstyle': '1', 'twooldstyle': '2', 'threeoldstyle': '3', 'fouroldstyle': '4',
    'fiveoldstyle': '5', 'sixoldstyle': '6', 'sevenoldstyle': '7', 'eightoldstyle': '8', 'nineoldstyle': '9',
    'ff': 'ff', 'fi': 'fi', 'fl': 'fl', 'ffi': 'ffi', 'ffl': 'ffl',
    'ae': 'æ', 'AE': 'Æ', 'oe': 'œ', 'OE': 'Œ', 'oslash': 'ø', 'Oslash': 'Ø',
    'Eth': 'Ð', 'eth': 'ð', 'Thorn': 'Þ', 'thorn': 'þ',
    'germandbls': 'ß', 'dotlessi': 'ı', 'lslash': 'ł', 'Lslash': 'Ł',
    'aacute': 'á', 'agrave': 'à', 'acircumflex': 'â', 'adieresis': 'ä', 'atilde': 'ã', 'aring': 'å',
    'amacron': 'ā', 'abreve': 'ă', 'aogonek': 'ą',
    'Aacute': 'Á', 'Agrave': 'À', 'Acircumflex': 'Â', 'Adieresis': 'Ä', 'Atilde': 'Ã', 'Aring': 'Å',
    'Amacron': 'Ā', 'Abreve': 'Ă', 'Aogonek': 'Ą',
    'cacute': 'ć', 'ccaron': 'č', 'ccedilla': 'ç', 'Cacute': 'Ć', 'Ccaron': 'Č', 'Ccedilla': 'Ç',
    'dcaron': 'ď', 'dcroat': 'đ', 'Dcaron': 'Ď', 'Dcroat': 'Đ',
    'eacute': 'é', 'egrave': 'è', 'ecircumflex': 'ê', 'edieresis': 'ë', 'emacron': 'ē', 'ebreve': 'ĕ',
    'ecaron': 'ě', 'eogonek': 'ę',
    'Eacute': 'É', 'Egrave': 'È', 'Ecircumflex': 'Ê', 'Edieresis': 'Ë', 'Emacron': 'Ē', 'Ecaron': 'Ě', 'Eogonek': 'Ę',
    'gbreve': 'ğ', 'Gbreve': 'Ğ',
    'iacute': 'í', 'igrave': 'ì', 'icircumflex': 'î', 'idieresis': 'ï', 'imacron': 'ī',
    'Iacute': 'Í', 'Igrave': 'Ì', 'Icircumflex': 'Î', 'Idieresis': 'Ï', 'Imacron': 'Ī',
    'nacute': 'ń', 'ncaron': 'ň', 'ntilde': 'ñ', 'Nacute': 'Ń', 'Ncaron': 'Ň', 'Ntilde': 'Ñ',
    'oacute': 'ó', 'ograve': 'ò', 'ocircumflex': 'ô', 'odieresis': 'ö', 'otilde': 'õ', 'omacron': 'ō',
    'ohungarumlaut': 'ő',
    'Oacute': 'Ó', 'Ograve': 'Ò', 'Ocircumflex': 'Ô', 'Odieresis': 'Ö', 'Otilde': 'Õ', 'Omacron': 'Ō',
    'Ohungarumlaut': 'Ő',
    'racute': 'ŕ', 'rcaron': 'ř', 'Racute': 'Ŕ', 'Rcaron': 'Ř',
    'sacute': 'ś', 'scaron': 'š', 'scedilla': 'ş', 'scommaaccent': 'ș',
    'Sacute': 'Ś', 'Scaron': 'Š', 'Scedilla': 'Ş', 'Scommaaccent': 'Ș',
    'tcaron': 'ť', 'tcedilla': 'ţ', 'tcommaaccent': 'ț',
    'Tcaron': 'Ť', 'Tcedilla': 'Ţ', 'Tcommaaccent': 'Ț',
    'uacute': 'ú', 'ugrave': 'ù', 'ucircumflex': 'û', 'udieresis': 'ü', 'umacron': 'ū', 'uring': 'ů',
    'uhungarumlaut': 'ű',
    'Uacute': 'Ú', 'Ugrave': 'Ù', 'Ucircumflex': 'Û', 'Udieresis': 'Ü', 'Umacron': 'Ū', 'Uring': 'Ů',
    'Uhungarumlaut': 'Ű',
    'yacute': 'ý', 'ydieresis': 'ÿ', 'Yacute': 'Ý', 'Ydieresis': 'Ÿ',
    'zacute': 'ź', 'zcaron': 'ž', 'zdotaccent': 'ż', 'Zacute': 'Ź', 'Zcaron': 'Ž', 'Zdotaccent': 'Ż',
}


def resolve_language(spec: str | None, default: str = 'eng') -> str:
    """Normalizes friendly language names ('slavonic', 'russian', 'greek', 'arabic', 'eng+ell')
    into canonical Tesseract language codes ('chu', 'rus', 'ell', 'ara', 'eng+ell')."""
    raw = (spec or '').strip()
    if not raw:
        return default
    parts: list[str] = []
    for piece in re.split(r'[+,;\s]+', raw):
        tok = piece.strip().lower()
        if not tok:
            continue
        code = LANGUAGE_ALIASES.get(tok, tok)
        if code not in parts:
            parts.append(code)
    return '+'.join(parts) if parts else default


def is_auto_language(lang_spec: str | None) -> bool:
    """True when automatic script detection (`--language auto`) is requested."""
    if not lang_spec:
        return False
    return resolve_language(lang_spec) == 'auto'


def auto_language_candidates(installed: set[str] | frozenset[str]) -> tuple[list[str], bool]:
    """Selects supported liturgical Tesseract script candidates from `installed` packs for `--language auto`.

    Returns `(primary_candidates, ron_secondary)` where `primary_candidates` spans distinct scripts
    (`eng`, `chu` preferred over `rus`, `grc` preferred over `ell`, `ara`) and `ron_secondary` flags
    whether Romanian (`ron`) is available as a secondary Latin-script candidate.
    """
    if not installed:
        return ['eng'], False
    primary: list[str] = []
    if 'eng' in installed:
        primary.append('eng')
    if 'chu' in installed:
        primary.append('chu')
    elif 'rus' in installed:
        primary.append('rus')
    if 'grc' in installed:
        primary.append('grc')
    elif 'ell' in installed:
        primary.append('ell')
    if 'ara' in installed:
        primary.append('ara')
    has_ron = 'ron' in installed
    if has_ron and 'eng' not in primary:
        primary.append('ron')
        has_ron = False
    if not primary:
        return ['eng'], False
    return primary, has_ron


def is_english_only(lang_spec: str | None) -> bool:
    """True only when every active OCR language is English ('eng')."""
    codes = resolve_language(lang_spec).split('+')
    return all(c == 'eng' for c in codes)


def has_english(lang_spec: str | None) -> bool:
    """True when English ('eng') is one of the active OCR languages."""
    return 'eng' in resolve_language(lang_spec).split('+')


def _query_default_tesseract(tesseract_bin: str = 'tesseract') -> tuple[set[str], str | None]:
    key = (tesseract_bin, os.environ.get('TESSDATA_PREFIX', ''))
    cached = _DEFAULT_TESS_CACHE.get(key)
    if cached is not None:
        return set(cached[0]), cached[1]
    try:
        done = subprocess.run([tesseract_bin, '--list-langs'], capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return set(), None
    langs: set[str] = set()
    detected_dir: str | None = None
    for line in (done.stdout + '\n' + done.stderr).splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith('List') or ':' in s or ' ' in s:
            m = re.search(r'"([^"]+)"', s)
            if m and os.path.isdir(m.group(1)):
                detected_dir = os.path.normpath(m.group(1))
            continue
        langs.add(s)
    if detected_dir is None:
        env_p = os.environ.get('TESSDATA_PREFIX', '').strip()
        for cand in (
            env_p,
            os.path.join(env_p, 'tessdata') if env_p else '',
            '/usr/share/tessdata',
            '/usr/share/tesseract-ocr/5/tessdata',
            '/usr/share/tesseract-ocr/4.00/tessdata',
            '/usr/local/share/tessdata',
        ):
            if cand and os.path.isdir(cand) and any(fn.endswith('.traineddata') for fn in os.listdir(cand)):
                detected_dir = os.path.normpath(cand)
                break
    _DEFAULT_TESS_CACHE[key] = (set(langs), detected_dir)
    return langs, detected_dir


def default_tessdata_dir(tesseract_bin: str = 'tesseract') -> str | None:
    """Returns the default system tessdata directory used by `tesseract_bin`, if detectable."""
    _, detected = _query_default_tesseract(tesseract_bin)
    return detected


def installed_tesseract_langs(tesseract_bin: str = 'tesseract', tessdata_dir: str | None = None) -> set[str]:
    """Queries installed Tesseract language codes (optionally in a specific `tessdata_dir`)."""
    if tessdata_dir:
        if not (shutil.which(tesseract_bin) or os.path.isfile(tesseract_bin)):
            return set()
        if os.path.isdir(tessdata_dir):
            try:
                return {
                    fn[:-12]
                    for fn in os.listdir(tessdata_dir)
                    if fn.endswith('.traineddata') and len(fn) > 12
                }
            except OSError:
                return set()
        return set()
    langs, _ = _query_default_tesseract(tesseract_bin)
    return langs


def resolve_installed_languages(
    lang_spec: str | None,
    installed: set[str] | frozenset[str],
) -> tuple[str, dict[str, str], list[str]]:
    """Resolves `lang_spec` against `installed` Tesseract language packs, applying sibling-script
    fallbacks (e.g. `chu -> rus`, `grc -> ell`) when an exact liturgical dialect pack is absent.

    Returns `(resolved_spec, fallbacks_used, missing_codes)`.
    """
    resolved_raw = resolve_language(lang_spec)
    if resolved_raw == 'auto':
        return 'auto', {}, []
    wanted = resolved_raw.split('+')
    if not installed:
        return '+'.join(wanted), {}, []
    resolved: list[str] = []
    fallbacks: dict[str, str] = {}
    missing: list[str] = []
    for code in wanted:
        chosen = code
        if code not in installed:
            fb_hit = next((fb for fb in LANGUAGE_FALLBACKS.get(code, ()) if fb in installed), None)
            if fb_hit is not None:
                chosen = fb_hit
                fallbacks[code] = fb_hit
            else:
                missing.append(code)
        if chosen not in resolved:
            resolved.append(chosen)
    return '+'.join(resolved), fallbacks, missing


def missing_tesseract_langs(lang_spec: str | None, tesseract_bin: str = 'tesseract',
                            tessdata_dir: str | None = None,
                            allow_fallbacks: bool = False) -> list[str]:
    """Returns any requested Tesseract language codes that are not installed locally."""
    resolved_raw = resolve_language(lang_spec)
    if resolved_raw == 'auto':
        return []
    wanted = resolved_raw.split('+')
    have = installed_tesseract_langs(tesseract_bin, tessdata_dir)
    if not have:
        return []
    if allow_fallbacks:
        _, _, missing = resolve_installed_languages(lang_spec, have)
        return missing
    return [c for c in wanted if c not in have]


def format_missing_langs_message(missing: list[str]) -> str:
    details = ', '.join(f'{c} ({TESSERACT_HINTS.get(c, c + ".traineddata")})' for c in missing)
    return (f'Tesseract language data missing for: {details}. '
            f'Install the corresponding *.traineddata files into your tessdata folder (or pass --second <folder>).')


# ---------------------------------------------------------------------------
# Script detection & vowel/letter predicates (Unicode-safe)
# ---------------------------------------------------------------------------
def _is_arabic_char(ch: str) -> bool:
    o = ord(ch)
    return (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F) or (0x08A0 <= o <= 0x08FF) \
        or (0xFB50 <= o <= 0xFDFF) or (0xFE70 <= o <= 0xFEFF)


def _is_cyrillic_char(ch: str) -> bool:
    o = ord(ch)
    return (0x0400 <= o <= 0x052F) or (0x1C80 <= o <= 0x1C8F) or (0x2DE0 <= o <= 0x2DFF) \
        or (0xA640 <= o <= 0xA69F) or (0xFE20 <= o <= 0xFE2F)


def _is_greek_char(ch: str) -> bool:
    o = ord(ch)
    return (0x0370 <= o <= 0x03FF) or (0x1F00 <= o <= 0x1FFF)


def is_lyric_letter(ch: str) -> bool:
    """True for any Unicode letter (Latin, Cyrillic/Slavonic, Greek, Arabic, etc.), excluding standalone tatweel."""
    return bool(ch) and ch != '\u0640' and unicodedata.category(ch).startswith('L')


def has_lyric_letters(text: str) -> bool:
    """True when `text` contains at least one Unicode letter (preserving combining marks, excluding lone tatweel)."""
    return any(is_lyric_letter(ch) for ch in text)


def is_latin_only(text: str) -> bool:
    """True when every letter in `text` is ASCII/Latin (safe for English/transliteration checks)."""
    letters = [ch for ch in text if is_lyric_letter(ch)]
    if not letters:
        return True
    return all(ord(ch) < 0x0250 or (0x1E00 <= ord(ch) <= 0x1EFF) for ch in letters)


def count_lang_script_letters(lang_code: str, text: str) -> tuple[int, int]:
    """Counts `(native_letters, foreign_script_letters)` in `text` for a monolingual Tesseract code."""
    code = LANGUAGE_ALIASES.get(lang_code.lower(), lang_code.lower())
    native = 0
    foreign = 0
    for ch in text:
        if not is_lyric_letter(ch):
            continue
        if code == 'ara':
            ok = _is_arabic_char(ch)
        elif code in ('rus', 'chu', 'ukr', 'bul', 'srp'):
            ok = _is_cyrillic_char(ch)
        elif code in ('ell', 'grc'):
            ok = _is_greek_char(ch)
        else:
            ok = ord(ch) < 0x0250 or (0x1E00 <= ord(ch) <= 0x1EFF)
        if ok:
            native += 1
        else:
            foreign += 1
    return native, foreign


_ROMANIAN_DIACRITICS = frozenset('ăâîșțşţĂÂÎȘȚŞŢ')


def count_romanian_diacritics(text: str) -> int:
    """Counts Romanian-specific Latin diacritic letters (`ăâîșțşţ`) in `text`."""
    return sum(1 for ch in text if ch in _ROMANIAN_DIACRITICS)


def is_abjad_text(text: str) -> bool:
    """True when `text` contains Arabic script (an abjad where short vowels are optional)."""
    return any(_is_arabic_char(ch) for ch in text)


def is_vowel(ch: str) -> bool:
    """True for any Latin, Russian/Church Slavonic Cyrillic, or Modern/Polytonic Greek vowel."""
    if not ch or not unicodedata.category(ch).startswith('L'):
        return False
    base = unicodedata.normalize('NFD', ch)[0].lower()
    return base in _BASE_VOWELS


def has_vowel_or_abjad(text: str) -> bool:
    """True when `text` holds a vowel in Latin/Cyrillic/Slavonic/Greek OR is Arabic abjad text."""
    if is_abjad_text(text):
        return has_lyric_letters(text)
    return any(is_vowel(ch) for ch in text)


def detect_script(text: str) -> str:
    """Returns the dominant liturgical script of `text`: 'arabic', 'slavonic', 'cyrillic', 'greek', or 'latin'."""
    n_ara = n_cyr = n_slav = n_grk = n_lat = 0
    for ch in text:
        o = ord(ch)
        if _is_arabic_char(ch):
            n_ara += 1
        elif _is_cyrillic_char(ch):
            n_cyr += 1
            # Church Slavonic extended letters & combining titlo/pokrytie marks
            if (0x0460 <= o <= 0x0489) or (0x2DE0 <= o <= 0x2DFF) or (0xA640 <= o <= 0xA69F):
                n_slav += 1
        elif _is_greek_char(ch):
            n_grk += 1
        elif unicodedata.category(ch).startswith('L'):
            n_lat += 1
    if n_ara > max(n_cyr, n_grk, n_lat):
        return 'arabic'
    if n_cyr > max(n_grk, n_lat):
        return 'slavonic' if n_slav > 0 else 'cyrillic'
    if n_grk > n_lat:
        return 'greek'
    return 'latin'


# ---------------------------------------------------------------------------
# Legacy font decoding & Unicode script normalization (PDF & OCR lyrics)
# ---------------------------------------------------------------------------
def decode_ps_glyph_name(gname: str) -> str | None:
    """Decodes a PostScript / PDF `/Differences` or CFF glyph name into UTF-8 Unicode, or None if unmapped.

    Supports:
      - Single ASCII characters ('A'..'Z', 'a'..'z'), stylistic suffixes ('.sc', '.oldstyle', '.taboldstyle', '.alt'),
        and underscore ligatures ('f_f', 'f_i', 'f_l', 'f_t', 'T_h', 'uni0463_uni0301')
      - AGLFN `uniXXXX[YYYY...]` and `uXXXX..uXXXXXX` hex names (e.g. `uni0463` -> `ѣ`, `uni04630301` -> `ѣ́`)
      - Adobe `afii10017`..`afii10846` Cyrillic & Old Cyrillic names (`afii10194` -> `ѣ`, `afii10103` -> `і`)
      - Monotonic & Polytonic Greek glyph names (`GreekOldFace`, `Genesis`, etc.: `omicrongrave` -> `ὸ`,
        `alphalenis` -> `ἀ`, `omegacircum` -> `ῶ`, `omegaiota` -> `ῳ`, `sigma1` -> `ς`, `etatonos` -> `ή`)
      - Church Slavonic UCS / CFF glyph names (`Her` -> `Х`, `rtsy` -> `р`, `slovotitlo` -> `ⷭ҇`, `oxia` -> `\u0301`)
    """
    if not gname or gname == '.notdef':
        return None
    name = gname.lstrip('/').strip()
    if not name or name == '.notdef':
        return None

    # Strip stylistic OpenType/PostScript variant suffixes (e.g. 'R.sc', 'six.taboldstyle', 'v.alt')
    if '.' in name:
        stem, _ = name.split('.', 1)
        if stem:
            name = stem

    if len(name) == 1 and ('A' <= name <= 'Z' or 'a' <= name <= 'z'):
        return name
    if name in _PS_COMMON_NAMES:
        return _PS_COMMON_NAMES[name]
    if name in _PS_SLAVONIC_NAMES:
        return _PS_SLAVONIC_NAMES[name]
    if len(name) >= 6 and name.endswith('small') and 'A' <= name[0] <= 'Z':
        sc_base = decode_ps_glyph_name(name[:-5])
        if sc_base is not None:
            return sc_base

    # Adobe `afiiNNNNN` Cyrillic & Old Cyrillic names
    if name.startswith('afii') and name[4:].isdigit():
        return _AFII_CYRILLIC.get(int(name[4:]))

    # AGLFN `uniXXXX[YYYY...]` (one or more 4-hex-digit UTF-16 code units)
    if name.startswith('uni') and len(name) >= 7 and (len(name) - 3) % 4 == 0:
        hex_part = name[3:]
        if all(c in '0123456789ABCDEFabcdef' for c in hex_part):
            chars: list[str] = []
            for i in range(0, len(hex_part), 4):
                cp = int(hex_part[i:i + 4], 16)
                if 0xD800 <= cp <= 0xDFFF or (0xE000 <= cp <= 0xF8FF):
                    return None
                chars.append(' ' if cp == 0x00A0 else chr(cp))
            return unicodedata.normalize('NFC', ''.join(chars))

    # AGLFN `uXXXX`..`uXXXXXX`
    if name.startswith('u') and 5 <= len(name) <= 7 and all(c in '0123456789ABCDEFabcdef' for c in name[1:]):
        cp = int(name[1:], 16)
        if cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF) and not (0xE000 <= cp <= 0xF8FF):
            return ' ' if cp == 0x00A0 else chr(cp)

    # Monotonic & Polytonic Greek compositional glyph names (`GreekOldFace`, `Athenian`, `Gentium`, etc.)
    m_gr = _PS_GREEK_BASE_RE.match(name)
    if m_gr:
        base_ch = _PS_GREEK_BASES[m_gr.group(1)]
        rest = m_gr.group(2).lower().replace('_', '')
        if not rest:
            return base_ch
        pos = 0
        marks: list[str] = []
        ok = True
        while pos < len(rest):
            mm = _PS_GREEK_MOD_RE.match(rest, pos)
            if not mm:
                ok = False
                break
            marks.append(_PS_GREEK_MODS[mm.group(1)])
            pos = mm.end()
        if ok and marks:
            return unicodedata.normalize('NFC', base_ch + ''.join(marks))

    # Multi-component ligature names joined by '_' (e.g. 'f_f_l', 'T_h', 'f_t', 'uni0463_uni0301')
    if '_' in name:
        pieces = [p for p in name.split('_') if p]
        if len(pieces) >= 2:
            decoded_pieces: list[str] = []
            for piece in pieces:
                dp = decode_ps_glyph_name(piece)
                if dp is None:
                    decoded_pieces = []
                    break
                decoded_pieces.append(dp)
            if decoded_pieces:
                return unicodedata.normalize('NFC', ''.join(decoded_pieces))

    return None


def _unfold_pua_and_std_cid(text: str, std_ascii_gid: bool = False) -> str:
    """Unfolds Windows Symbol-PUA `U+F020..U+F0FF -> U+0020..U+00FF` and optional standard TrueType
    ASCII GIDs `(cid:3)..(cid:97) -> chr(gid + 29)` on legacy ASCII-remapped fonts."""
    s = text
    if any('\uf020' <= c <= '\uf0ff' for c in s):
        s = ''.join(chr(ord(c) - 0xF000) if '\uf020' <= c <= '\uf0ff' else c for c in s)
    if std_ascii_gid and '(cid:' in s:
        def _rep_gid(m: re.Match) -> str:
            gid = int(m.group(1))
            if 3 <= gid <= 97:
                return chr(gid + 29)
            return m.group(0)
        s = _CID_TOKEN_RE.sub(_rep_gid, s)
    return s


def is_legacy_greek_font(fontname: str) -> bool:
    """True for ASCII/PUA-remapped legacy Greek PDF fonts (`SymbolGreek`, `SuperGreek`, `GraecaII`, `Sgreek`)."""
    fn = (fontname or '').split('+')[-1].lower()
    return ('symbolgreek' in fn or 'supergreek' in fn or 'graeca' in fn
            or fn.startswith('sgreek'))


def _is_sgreek_font(fontname: str) -> bool:
    fn = (fontname or '').split('+')[-1].lower()
    return fn.startswith('sgreek')


def is_legacy_slavonic_font(fontname: str) -> bool:
    """True for legacy non-Unicode Cyrillic / Church Slavonic PDF fonts (`VremyaFWF`, `CyrillicLasCC`, `Church-Slavonic`)."""
    fn = (fontname or '').split('+')[-1].lower()
    return ('vremya' in fn or 'cyrillicl' in fn or 'church-slavonic' in fn
            or 'churchslavonic' in fn or fn in ('izhitsa', 'hirmos', 'orthodox'))


def is_legacy_romanian_font(fontname: str) -> bool:
    """True for pre-Unicode Romanian `Rimes` (`Rimes-Italic`, `Rimes-Roman`, `Rimes-Bold`) PDF fonts."""
    fn = (fontname or '').split('+')[-1].lower()
    return fn == 'rimes' or fn.startswith('rimes-') or fn.startswith('rimes,')


def is_legacy_arabic_font(fontname: str) -> bool:
    """True for legacy ASCII/Latin-1 visual-order Arabic PDF fonts (`ArabicNaskhSSK`)."""
    fn = (fontname or '').split('+')[-1].lower()
    return 'arabicnaskhssk' in fn


def decode_symbol_greek(text: str) -> str:
    """Decodes St. Anthony / WinGreek `SymbolGreek` / `SuperGreek` / `GraecaII` text into NFC Polytonic UTF-8 Greek."""
    if not text:
        return ''
    s = _unfold_pua_and_std_cid(text, std_ascii_gid=True)
    # Idempotency guard: if already decoded to Unicode Greek with no ASCII letters or PUA/CID tokens, keep as-is.
    if (any(_is_greek_char(c) for c in s)
            and not any('A' <= c <= 'Z' or 'a' <= c <= 'z' for c in s)
            and '(cid:' not in s):
        return unicodedata.normalize('NFC', s)
    out: list[str] = []
    pending_pre = ''
    for ch in s:
        if ch in _SYM_GREEK_PRE:
            pending_pre += _SYM_GREEK_PRE[ch]
            continue
        if ch in _SYM_GREEK_LETTERS:
            out.append(_SYM_GREEK_LETTERS[ch])
            if pending_pre:
                out.append(pending_pre)
                pending_pre = ''
            continue
        if ch in _SYM_GREEK_POST:
            out.append(_SYM_GREEK_POST[ch])
            continue
        if pending_pre:
            out.append(pending_pre)
            pending_pre = ''
        out.append(ch)
    if pending_pre:
        out.append(pending_pre)
    return unicodedata.normalize('NFC', ''.join(out))


def decode_sgreek(text: str) -> str:
    """Decodes Silver Mountain `SGreek` (`Sgreek-Medium`) Beta-Code text into NFC UTF-8 Greek."""
    if not text:
        return ''
    s = _unfold_pua_and_std_cid(text, std_ascii_gid=True)
    if any(_is_greek_char(c) for c in s) and not any('A' <= c <= 'Z' or 'a' <= c <= 'z' for c in s):
        return unicodedata.normalize('NFC', s)
    out = [_SGREEK_LETTERS.get(ch, ch) for ch in s]
    return unicodedata.normalize('NFC', ''.join(out))


def _iter_legacy_bytes_or_chars(text: str, prefer_std_enc: bool | None = None) -> list[int | str]:
    """Tokenizes `text` containing `(cid:N)` tokens and StandardEncoding / WinAnsi characters into raw byte ints `0..255`
    (or str for already-decoded Unicode characters)."""
    if prefer_std_enc is None:
        has_non_std_latin1 = any(0xC0 <= ord(c) <= 0xFF and c not in _STD_ENC_REV for c in text)
        use_std = (
            '(cid:' in text
            or any(c in _STD_ENC_REV and ord(c) > 0x00FF for c in text)
            or (any(c in _STD_ENC_REV and ord(c) >= 0xA1 for c in text) and not has_non_std_latin1)
        )
    else:
        use_std = prefer_std_enc
    tokens: list[int | str] = []
    pos = 0
    for m in _CID_TOKEN_RE.finditer(text):
        if m.start() > pos:
            for ch in text[pos:m.start()]:
                tokens.append(_char_to_legacy_byte(ch, use_std=use_std))
        cid = int(m.group(1))
        tokens.append(cid if 0 <= cid <= 255 else '')
        pos = m.end()
    for ch in text[pos:]:
        tokens.append(_char_to_legacy_byte(ch, use_std=use_std))
    return tokens


def _char_to_legacy_byte(ch: str, use_std: bool = True) -> int | str:
    o = ord(ch)
    if 0xF000 <= o <= 0xF0FF:
        return o - 0xF000
    if _is_cyrillic_char(ch) or (0x2DE0 <= o <= 0x2DFF) or (0x0300 <= o <= 0x036F):
        return ch
    if use_std and ch in _STD_ENC_REV:
        return _STD_ENC_REV[ch]
    if o < 128:
        return o
    if not use_std:
        try:
            return ch.encode('cp1252')[0]
        except UnicodeEncodeError:
            pass
    if ch in _STD_ENC_REV:
        return _STD_ENC_REV[ch]
    if o < 256:
        return o
    try:
        return ch.encode('cp1252')[0]
    except UnicodeEncodeError:
        return ch


def decode_legacy_slavonic(text: str, fontname: str = '', prefer_std_enc: bool | None = None) -> str:
    """Decodes legacy non-Unicode Cyrillic & Church Slavonic PDF fonts (`VremyaFWF`, `CyrillicLasCC`, `Church-Slavonic`)
    into canonical NFC UTF-8 Cyrillic/Slavonic."""
    if not text:
        return ''
    fn = (fontname or '').split('+')[-1].lower()

    if 'church-slavonic' in fn or 'churchslavonic' in fn or fn in ('izhitsa', 'hirmos', 'orthodox'):
        # Idempotency guard: already-decoded Slavonic with no raw ASCII letters or (cid:) tokens
        if (any(_is_cyrillic_char(c) for c in text)
                and not any('A' <= c <= 'Z' or 'a' <= c <= 'z' for c in text)
                and '(cid:' not in text):
            return unicodedata.normalize('NFC', text)
        out_cs: list[str] = []
        for tok in _iter_legacy_bytes_or_chars(text, prefer_std_enc=prefer_std_enc):
            if isinstance(tok, str):
                out_cs.append(tok)
            elif tok in _CHURCH_SLAVONIC_BYTES:
                out_cs.append(_CHURCH_SLAVONIC_BYTES[tok])
            elif 0x20 <= tok < 0x7F:
                out_cs.append(chr(tok))
        return unicodedata.normalize('NFC', ''.join(out_cs))

    if 'cyrillicl' in fn:
        if any(_is_cyrillic_char(c) for c in text) and '(cid:' not in text \
                and not any(0x0080 <= ord(c) <= 0x024F for c in text):
            return unicodedata.normalize('NFC', text)
        out_cl: list[str] = []
        for tok in _iter_legacy_bytes_or_chars(text, prefer_std_enc=prefer_std_enc):
            if isinstance(tok, str):
                out_cl.append(tok)
            elif tok in _CYRILLIC_LAS_OVERRIDES:
                out_cl.append(_CYRILLIC_LAS_OVERRIDES[tok])
            elif 0 <= tok <= 255:
                out_cl.append(bytes([tok]).decode('mac_cyrillic', errors='ignore'))
        return unicodedata.normalize('NFC', ''.join(out_cl))

    # Default legacy CP1251 pre-reform Slavonic/Russian (`VremyaFWF`, etc.)
    if (any(_is_cyrillic_char(c) for c in text)
            and '(cid:' not in text
            and not any(0x0080 <= ord(c) <= 0x024F or c in _STD_ENC_REV for c in text if c not in ("'", '’', '‘', '“', '”', '–', '—'))):
        return unicodedata.normalize('NFC', text.replace('i', 'і').replace('I', 'І'))

    out_vr: list[str] = []
    for tok in _iter_legacy_bytes_or_chars(text, prefer_std_enc=prefer_std_enc):
        if isinstance(tok, str):
            out_vr.append('і' if tok == 'i' else ('І' if tok == 'I' else tok))
        elif tok == 0x69:      # ASCII 'i' -> Slavonic decimal 'і' (U+0456)
            out_vr.append('і')
        elif tok == 0x49:      # ASCII 'I' -> Slavonic decimal 'І' (U+0406)
            out_vr.append('І')
        elif 0 <= tok <= 255:
            out_vr.append(bytes([tok]).decode('cp1251', errors='ignore'))
    return unicodedata.normalize('NFC', ''.join(out_vr))


def decode_legacy_romanian(text: str) -> str:
    """Decodes pre-Unicode Romanian `Rimes` (`Rimes-Italic`, `Rimes-Bold`) text (`æ->ă`, `ø->ș`, `ﬂ->ț`)."""
    if not text:
        return ''
    return unicodedata.normalize('NFC', text.translate(_RIMES_ROMANIAN_MAP))


def decode_legacy_arabic(text: str) -> str:
    """Decodes visual-order `ArabicNaskhSSK` glyph bytes (`'ÂB³ \\\\ÎnÀ»A'` -> `'المسيح قام'`)."""
    if not text:
        return ''
    if any(_is_arabic_char(c) for c in text):
        return normalize_arabic_text(text)
    if not all(ch in _ARABIC_NASKH_SSK_MAP for ch in text):
        return text
    mapped = ''.join(_ARABIC_NASKH_SSK_MAP[ch] for ch in text)
    # Reverse visual L->R order across the Arabic run into logical R->L reading order
    parts = mapped.split(' ')
    rev_words = [''.join(reversed(p)) for p in reversed(parts)]
    return ' '.join(rev_words)


def _normalize_arabic_run(run: str) -> str:
    """Normalizes one contiguous Arabic character run:
    - Detects visual L->R PDF glyph ordering on Arabic Presentation Forms (FINAL at start / INITIAL at end)
      and reverses the grapheme clusters to logical RTL reading order before applying NFKC!
    - Preserves combining tashkeel marks (U+064B..065F) attached to their base letters."""
    has_pres = any((0xFB50 <= ord(c) <= 0xFDFF) or (0xFE70 <= ord(c) <= 0xFEFF) for c in run)
    if not has_pres:
        return run

    # Group into base-char + trailing combining marks (grapheme clusters)
    clusters: list[str] = []
    for ch in run:
        if unicodedata.category(ch).startswith('M') and clusters:
            clusters[-1] += ch
        else:
            clusters.append(ch)

    # Check visual L->R vs logical R->L orientation using Presentation Form positional names
    visual_votes = 0
    logical_votes = 0
    n = len(clusters)
    if n >= 2:
        first_name = unicodedata.name(clusters[0][0], '')
        last_name = unicodedata.name(clusters[-1][0], '')
        if 'FINAL FORM' in first_name:
            visual_votes += 2
        elif 'INITIAL FORM' in first_name:
            logical_votes += 2
        if 'INITIAL FORM' in last_name:
            visual_votes += 2
        elif 'FINAL FORM' in last_name:
            logical_votes += 2
        # Check adjacent pairs: in visual L->R order, FINAL precedes MEDIAL/INITIAL; in logical, INITIAL precedes MEDIAL/FINAL
        for a, b in zip(clusters, clusters[1:]):
            na = unicodedata.name(a[0], '')
            nb = unicodedata.name(b[0], '')
            if 'FINAL FORM' in na and ('MEDIAL FORM' in nb or 'INITIAL FORM' in nb):
                visual_votes += 1
            elif 'INITIAL FORM' in na and ('MEDIAL FORM' in nb or 'FINAL FORM' in nb):
                logical_votes += 1
    if visual_votes > logical_votes:
        clusters.reverse()

    # Convert Arabic Presentation Forms -> canonical Unicode Arabic (U+0600..06FF) via NFKC
    return unicodedata.normalize('NFKC', ''.join(clusters))


def normalize_arabic_text(text: str) -> str:
    """Normalizes Arabic Presentation Forms & visual L->R PDF glyph runs within `text`."""
    if not any(_is_arabic_char(c) for c in text):
        return text
    # Process contiguous Arabic runs (including combining marks) independently so punctuation/hyphens stay put
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if _is_arabic_char(ch) or (buf and unicodedata.category(ch).startswith('M')):
            buf.append(ch)
        else:
            if buf:
                out.append(_normalize_arabic_run(''.join(buf)))
                buf = []
            out.append(ch)
    if buf:
        out.append(_normalize_arabic_run(''.join(buf)))
    return ''.join(out)


def normalize_lyric(text: str, fontname: str = '') -> str:
    """Normalizes a single lyric word/syllable from a digital PDF or OCR line across all supported scripts.

    - Decodes legacy `SymbolGreek` / `SuperGreek` / `GraecaII` / `SGreek` PDF fonts into NFC Polytonic UTF-8 Greek.
    - Decodes legacy `VremyaFWF` / `CyrillicLasCC` / `Church-Slavonic` PDF fonts into NFC UTF-8 Cyrillic/Slavonic.
    - Decodes legacy `Rimes` Romanian (`æ->ă`, `ø->ș`, `ﬂ->ț`) and `ArabicNaskhSSK` visual Arabic PDF fonts.
    - Converts Arabic Presentation Forms & visual L->R PDF glyph runs into clean logical UTF-8 Arabic.
    - Applies NFC normalization to preserve Church Slavonic combining titlos, Greek breathings/accents,
      and Cyrillic diacritics cleanly without destructive NFKC folding.
    - Strips invisible BiDi control marks, unmapped Private-Use-Area glyphs, and residual `(cid:...)` artifacts.
    """
    if not text:
        return ''
    s = _BIDI_CTRL_RE.sub('', text)
    if '\u00b5' in s:
        s = s.replace('\u00b5', '\u03bc')
    if fontname:
        # EZOmega prints a blank at the WinAnsi code for ƒ and a short extender at the code for Ì.
        if fontname.rsplit('+', 1)[-1] == 'EZOmega':
            # Some PDF text maps keep the original byte for the WinAnsi space glyph.
            s = s.replace('Ì', '_').replace('\x83', 'ƒ')
            if 'ƒ' in s:
                s = re.sub(r'ƒ+', ' ', s).strip()
                s = re.sub(r' *([-–—_]) *', r'\1', s)
        if is_legacy_greek_font(fontname):
            s = decode_sgreek(s) if _is_sgreek_font(fontname) else decode_symbol_greek(s)
        elif is_legacy_slavonic_font(fontname):
            s = decode_legacy_slavonic(s, fontname)
        elif is_legacy_romanian_font(fontname):
            s = decode_legacy_romanian(s)
        elif is_legacy_arabic_font(fontname):
            s = decode_legacy_arabic(s)
    if '(cid:' in s:
        s = _CID_TOKEN_RE.sub('', s)
    if any('\ue000' <= ch <= '\uf8ff' for ch in s):
        s = _PUA_RE.sub('', s)
    if is_abjad_text(s):
        s = normalize_arabic_text(s)
    else:
        s = unicodedata.normalize('NFC', s)
    return s
