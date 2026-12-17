"""Read tempo, expression, and navigation instructions near a staff."""
from __future__ import annotations

import re
from functools import lru_cache

from .markings import DIRECTIONS

_NAMES = {text.lower().replace('.', ''): mark for mark, text in DIRECTIONS.items()}
_NAMES.update({
    'rit': 'ritardando', 'ritard': 'ritardando', 'accel': 'accelerando',
    'acceler': 'accelerando', 'rall': 'rallentando', 'riten': 'ritenuto',
    'espr': 'espressivo', 'espress': 'espressivo', 'cantab': 'cantabile',
    'tempo i': 'tempo-primo', 'piu mosso': 'piu-mosso', 'atempo': 'a-tempo',
    'da capo': 'da-capo', 'dal segno': 'dal-segno',
    'da capo al fine': 'da-capo-al-fine', 'da capo al coda': 'da-capo-al-coda',
    'dal segno al fine': 'dal-segno-al-fine', 'dal segno al coda': 'dal-segno-al-coda',
})
_STARTS = {s.split()[0] for s in _NAMES} | {'poco', 'molto', 'sempre', 'd', 'gradual'}
_MODIFIERS = ('poco a poco ', 'poco ', 'molto ', 'sempre ', 'gradual ')


@lru_cache(maxsize=512)
def normalize(text: str) -> str | None:
    """Return the direction name only if the complete phrase is a score instruction."""
    if not text or len(text) > 80 or re.search(r'[^a-zA-ZùÙ .(),*&]', text):
        return None
    key = ' '.join(text.lower().strip('() *,').replace('.', '').split())
    key = re.sub(r'^d ([cs])\b', r'd\1', key)
    for prefix in _MODIFIERS:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return _NAMES.get(key)


def _key(text: str) -> str:
    return text.lower().strip('() ,.*')


def _phrase(row: list[dict], start: int) -> tuple[int, str, str] | None:
    """Prefer a complete navigation instruction over separate D.C. and Fine marks."""
    words = []
    match = None
    first = row[start]
    height = first['bottom'] - first['top']
    for j in range(start, min(start + 5, len(row))):
        word = row[j]
        if j > start and word['x0'] - row[j - 1]['x1'] > 1.1 * height:
            break
        token = word['text'].strip()
        if not token or (j > start and not any(c.isalpha() for c in token)):
            break
        words.append(token)
        text = ' '.join(words)
        mark = normalize(text)
        if mark:
            match = j + 1, mark, text
    return match


def _in_lyrics(row: list[dict], i: int, end: int, mark: str, height: float) -> bool:
    word = row[i]
    before = row[i - 1] if i > 0 else None
    after = row[end] if end < len(row) else None
    if mark == 'fine':
        # A lyric can contain "fine linen". A standalone Fine usually has a capital F.
        if not word['text'].strip('(').startswith('F'):
            return True
        if before and word['x0'] - before['x1'] < 2 * height:
            return True
        if after and after['x0'] - word['x1'] < 2 * height:
            return True
    if mark == 'ritardando' and _key(word['text']) == 'rit':
        # The last syllable of "spi-rit" can have a period at the end of a verse.
        if before and word['x0'] - before['x1'] < 5 * height:
            previous = before['text'].lower().rstrip('-‐–')
            if previous in ('spi', 'spí', 'me', 'inhe') or before['text'].endswith(('-', '‐', '–')):
                return True
        if after and after['text'].startswith(('-', '‐', '–')) and after['x0'] - word['x1'] < height:
            return True
    return False


def vector(words: list[dict], staves: list[dict]) -> list[dict]:
    """Read complete phrases in baseline order. Keep the box for lyric exclusion."""
    if not words or not staves:
        return []
    rows = []
    for w in sorted(words, key=lambda word: word['bottom']):
        height = w['bottom'] - w['top']
        if not rows or w['bottom'] - rows[-1][0]['bottom'] > 0.32 * height:
            rows.append([])
        rows[-1].append(w)
    marks = []
    for row in rows:
        row.sort(key=lambda w: w['x0'])
        end = 0
        for i, word in enumerate(row):
            if i < end or _key(word['text']).split(' ')[0] not in _STARTS:
                continue
            phrase = _phrase(row, i)
            if not phrase:
                continue
            end, mark, text = phrase
            x0, x1 = word['x0'], row[end - 1]['x1']
            top, bottom = min(w['top'] for w in row[i:end]), max(w['bottom'] for w in row[i:end])
            height = bottom - top
            if _in_lyrics(row, i, end, mark, height):
                continue
            x, y = (x0 + x1) / 2, (top + bottom) / 2
            choices = []
            for index, staff in enumerate(staves):
                lines = staff['lines'] if 'lines' in staff else staff['rows']
                space = (lines[4] - lines[0]) / 4
                if space <= 0 or not staff['x0'] - 2 * space <= x <= staff['x1'] + 2 * space:
                    continue
                distance = abs(y - lines[2]) / space
                if 2.1 <= distance <= 12 and 0.38 * space <= height <= 4.5 * space:
                    choices.append((distance, index, space))
            if choices:
                _, index, space = min(choices)
                # A long phrase starts at the affected note. Navigation commands end at the jump.
                jump = mark.startswith(('da-capo', 'dal-segno')) or mark in ('fine', 'to-coda')
                target = max(x, x1 - space) if jump else min(x, x0 + space)
                marks.append(dict(mark=mark, text=text, x=x, y=y, target_x=target, staff=index,
                                  box=[x0, top, x1, bottom]))
    return marks


def without_markings(words: list[dict], marks: list[dict], bands: list[dict] | None = None) -> list[dict]:
    """Remove words inside instruction boxes. Keep lyrics at the same horizontal position on other rows."""
    boxes = [m['box'] for m in marks if m['mark'] in DIRECTIONS and 'box' in m]
    if not boxes:
        return words
    keep = []
    for word in words:
        loc = word
        if bands is not None and 'band' in word:
            loc = bands[word['band'][1]]
        x = (word['x0'] + word['x1']) / 2
        y = (loc['top'] + loc['bottom']) / 2
        if not any(x0 <= x <= x1 and top <= y <= bottom for x0, top, x1, bottom in boxes):
            keep.append(word)
    return keep
