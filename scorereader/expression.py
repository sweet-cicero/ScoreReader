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
_STARTS = {s.split()[0] for s in _NAMES} | {'poco', 'molto', 'sempre', 'd', 'dcal', 'dsal', 'gradual'}
_MODIFIERS = ('poco a poco ', 'poco ', 'molto ', 'sempre ', 'gradual ')
_REPEAT = re.compile(
    r'repeat (?:(?:(?:the|this) )?(?:[a-z]+ ){0,3}'
    r'(?:hymn|verse|chorus|refrain|section|idiomelon|sticheron|troparion|kathisma|antiphon)'
    r'|once|twice|(?:two|three|four) times|as (?:needed|necessary))'
)
_TEMPOS = frozenset({
    'allegro', 'andante', 'moderato', 'adagio', 'allegretto', 'andantino',
    'largo', 'larghetto', 'lento', 'presto', 'vivace', 'maestoso',
})


@lru_cache(maxsize=512)
def normalize(text: str) -> str | None:
    """Return the direction name only if the complete phrase is a score instruction."""
    if not text or len(text) > 80 or re.search(r'[^a-zA-ZùÙ .(),*&]', text):
        return None
    key = ' '.join(text.lower().strip('() *,').replace('.', '').split())
    # Two separate pitch letters above consecutive notes can specify an ison.
    if key == 'd c' and '.' not in text:
        return None
    key = re.sub(r'^d ([cs])\b', r'd\1', key)
    key = re.sub(r'^d([cs])al\b', r'd\1 al', key)
    if _REPEAT.fullmatch(key):
        return 'repeat'
    for prefix in _MODIFIERS:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return _NAMES.get(key)


def _key(text: str) -> str:
    return text.lower().strip('() ,*:;').replace('.', '')


def _phrase(row: list[dict], start: int) -> tuple[int, str, str] | None:
    """Prefer a complete navigation instruction over separate D.C. and Fine marks."""
    words = []
    match = None
    first = row[start]
    height = first['bottom'] - first['top']
    for j in range(start, min(start + 6, len(row))):
        word = row[j]
        if j > start and word['x0'] - row[j - 1]['x1'] > 1.1 * height:
            break
        token = word['text'].strip().rstrip(':;')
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
    if mark == 'repeat':
        # Do not turn a word in prose into a command to repeat the music.
        return bool((before and word['x0'] - before['x1'] < height)
                    or (after and after['x0'] - row[end - 1]['x1'] < height))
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
        if before:
            previous = before['text'].lower().rstrip('-‐–')
            gap = (word['x0'] - before['x1']) / max(height, 1)
            # A melisma can separate two syllables by several note columns.
            if previous in ('spi', 'spí', 'me', 'inhe') and gap < 16 and before.get('fontname') == word.get('fontname'):
                return True
            if gap < 5 and before['text'].endswith(('-', '‐', '–')):
                return True
        if after and after['text'].startswith(('-', '‐', '–')) and after['x0'] - word['x1'] < height:
            return True
    return False


def _opening(x0: float, x1: float, y: float, staff: dict, space: float) -> bool:
    # An opening tempo can precede a long introduction or start above an indented staff.
    top = (staff['lines'] if 'lines' in staff else staff['rows'])[0]
    return y < top and x0 <= staff['x0'] + 4 * space and x1 >= staff['x0'] - space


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
                opening = index == 0 and mark in _TEMPOS and _opening(x0, x1, y, staff, space)
                if space <= 0:
                    continue
                distance = abs(y - lines[2]) / space
                if mark == 'repeat':
                    # A short system can leave the entire instruction beyond the final barline.
                    if (x0 <= staff['x1'] + 6 * space and x1 >= staff['x1'] - 2 * space
                            and distance <= 12 and 0.38 * space <= height <= 4.5 * space):
                        choices.append((distance, index, space, False))
                    continue
                if not (opening or staff['x0'] - 2 * space <= x <= staff['x1'] + 2 * space):
                    continue
                # The first tempo can sit over the part labels at the left edge of a system.
                reach = 18 if y < lines[0] and abs(x0 - staff['x0']) <= 4 * space else 12
                if distance >= 2.1 and (opening or distance <= reach) and 0.38 * space <= height <= 4.5 * space:
                    choices.append((distance, index, space, opening))
            if choices:
                _, index, space, opening = min(choices)
                # A long phrase starts at the affected note. Navigation commands end at the jump.
                jump = mark.startswith(('da-capo', 'dal-segno')) or mark in ('fine', 'to-coda')
                target = max(x, x1 - space) if jump else min(x, x0 + space)
                if opening:
                    target = staves[0]['x0']
                elif mark == 'repeat':
                    target = staves[index]['x1']
                marks.append(dict(mark=mark, text=text, x=x, y=y, target_x=target, staff=index, opening=opening,
                                  box=[x0, top, x1, bottom]))
    return marks


def without_markings(words: list[dict], marks: list[dict], bands: list[dict] | None = None) -> list[dict]:
    """Remove words inside instruction boxes. Keep lyrics at the same horizontal position on other rows."""
    boxes = [m['box'] for m in marks if 'box' in m]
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


def _text_ink(ink, space: float):
    import cv2
    import numpy as np

    # A bracket or staff line can connect a direction to a complete system.
    length = max(3, round(2.5 * space))
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, length * 2), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    return ink & ~(horizontal | vertical)


def _crops(ink, space: float, staves: list[dict]):
    import cv2
    import numpy as np

    # Join adjacent letters. Small vertical gaps occur at the dots of i and in abbreviations.
    rx, ry = max(1, round(0.45 * space)), max(1, round(0.13 * space))
    # Dots beside a letter belong to the word. A long dotted extension line does not.
    bodies = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(2, round(0.35 * space)), 1), np.uint8))
    near_text = cv2.dilate(bodies, np.ones((2 * rx + 1, 2 * rx + 1), np.uint8))
    mask = cv2.dilate(ink & near_text, np.ones((2 * ry + 1, 2 * rx + 1), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        x, y = x + rx, y + ry
        w, h = w - 2 * rx, h - 2 * ry
        if not (0.48 * space <= h <= 3.5 * space and 1.2 * space <= w <= 28 * space and 0.95 <= w / h <= 18):
            continue
        cx, cy = x + w / 2, y + h / 2
        d = min((abs(s['rows'][2] - cy) for s in staves if s['x0'] - space <= cx <= s['x1'] + space),
                default=float('inf'))
        beyond = any(s['x1'] < cx <= s['x1'] + 45 * space and abs(s['rows'][2] - cy) <= 12 * space
                     for s in staves)
        if not (beyond or 2.35 * space <= d <= 18 * space or _opening(x, x + w, cy, staves[0], space)):
            continue
        crop = ink[y:y + h, x:x + w]
        if 0.07 <= cv2.countNonZero(crop) / crop.size <= 0.63:
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def _scan_words(ink, boxes: list[tuple], program: str) -> list[dict]:
    import os
    import subprocess

    import cv2
    import numpy as np

    from .ocr import _encode_tesseract_input, _line

    # A single column keeps Tesseract from joining different staff rows.
    height, pitch, pad = 36, 72, 16
    widths = [round(w * height / h) for x, y, w, h in boxes]
    page = np.full((pitch * len(boxes), max(widths) + 2 * pad), 255, dtype=np.uint8)
    for i, (x, y, w, h) in enumerate(boxes):
        top = i * pitch + pad
        crop = np.where(ink[y:y + h, x:x + w], 0, 255).astype(np.uint8)
        page[top:top + height, pad:pad + widths[i]] = cv2.resize(crop, (widths[i], height))
    try:
        proc = subprocess.run([program, 'stdin', 'stdout', '--psm', '6', '-l', 'eng',
                               '-c', 'tessedit_create_tsv=1'],
                              input=_encode_tesseract_input(page), capture_output=True,
                              env=dict(os.environ, OMP_THREAD_LIMIT='1'), timeout=12)
    except (OSError, subprocess.TimeoutExpired):
        return []
    words = []
    for line in proc.stdout.decode('utf-8', errors='replace').splitlines():
        fields = line.split('\t', 11)
        if len(fields) != 12 or fields[0] != '5' or not fields[11].strip():
            continue
        left, top, width, high = map(int, fields[6:10])
        i = (top + high // 2) // pitch
        if not 0 <= i < len(boxes):
            continue
        x, y, w, h = boxes[i]
        text = fields[11].strip()
        # Italic r can look like an f. Require a second reading before changing the word.
        if re.fullmatch(r'[fFtTnN]it\.', text) and width >= 0.8 * widths[i]:
            raw = np.where(ink[y:y + h, x:x + w], 0, 255).astype(np.uint8)
            raw = cv2.copyMakeBorder(raw, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                retry = _line(cv2.resize(raw, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC), lang='eng')
            except OSError:
                retry = []
            if len(retry) == 1 and normalize(retry[0][0]) == 'ritardando':
                text = retry[0][0]
        words.append(dict(x0=x + (left - pad) * w / widths[i], x1=x + (left + width - pad) * w / widths[i],
                          top=y, bottom=y + h, text=text))
    return words


def scan(layers: dict, staves: list[dict], dynamic_marks: list[dict] | None = None) -> list[dict]:
    """Read printed instructions outside the staves if English Tesseract is available."""
    from .dynamics import WORDS
    from .ocr import program
    from .vector_dynamics import text_marks

    exe = program()
    if not staves or not exe:
        return []
    ink = _text_ink(layers['ink'], layers['space'])
    boxes = _crops(ink, layers['space'], staves)
    words = []
    for i in range(0, len(boxes), 100):
        words.extend(_scan_words(ink, boxes[i:i + 100], exe))
    if dynamic_marks is not None:
        # The symbol reader handles short levels such as f. OCR can confuse these with music glyphs.
        changes, _ = text_marks(words)
        dynamic_marks.extend(m for m in changes if m['mark'] in WORDS)
    return vector(words, staves)
