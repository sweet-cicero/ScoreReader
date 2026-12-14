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

# ---------------------------------------------------------------------------
# Legacy SymbolGreek / SuperGreek (SPIonic / St. Anthony's) -> Polytonic UTF-8 Greek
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
# Post-vowel combining accents/breathings in SymbolGreek / SuperGreek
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
    wanted = resolve_language(lang_spec).split('+')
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
    wanted = resolve_language(lang_spec).split('+')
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
def is_legacy_greek_font(fontname: str) -> bool:
    """True for ASCII-remapped SymbolGreek / SuperGreek PDF fonts."""
    fn = (fontname or '').split('+')[-1].lower()
    return 'symbolgreek' in fn or 'supergreek' in fn


def decode_symbol_greek(text: str) -> str:
    """Decodes St. Anthony / WinGreek `SymbolGreek` / `SuperGreek` ASCII text into NFC Polytonic UTF-8 Greek."""
    out: list[str] = []
    pending_pre = ''
    for ch in text:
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

    - Decodes legacy `SymbolGreek` / `SuperGreek` ASCII PDF fonts into NFC Polytonic UTF-8 Greek.
    - Converts Arabic Presentation Forms & visual L->R PDF glyph runs into clean logical UTF-8 Arabic.
    - Applies NFC normalization to preserve Church Slavonic combining titlos, Greek breathings/accents,
      and Cyrillic diacritics cleanly without destructive NFKC folding.
    - Strips invisible BiDi control marks that can disrupt MusicXML/ABC viewers.
    """
    if not text:
        return ''
    s = _BIDI_CTRL_RE.sub('', text)
    if '\u00b5' in s:
        s = s.replace('\u00b5', '\u03bc')
    if fontname and is_legacy_greek_font(fontname):
        s = decode_symbol_greek(s)
    elif is_abjad_text(s):
        s = normalize_arabic_text(s)
    else:
        s = unicodedata.normalize('NFC', s)
    return s
