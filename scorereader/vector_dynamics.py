"""Read dynamic marks from music fonts, text, and straight PDF strokes."""
from __future__ import annotations

import re
from itertools import chain

from .dynamics import HAIRPINS, LEVELS, WORDS, word_mark

# SMuFL uses separate letters and complete marks. A font can use both forms on one page.
_SMUFL_NAMES = (
    'p', 'm', 'f', 'r', 's', 'z', 'n', 'pppppp', 'ppppp', 'pppp', 'ppp', 'pp',
    'mp', 'mf', 'pf', 'ff', 'fff', 'ffff', 'fffff', 'ffffff', 'fp', 'fz', 'sf', 'sfp',
    'sfpp', 'sfz', 'sfzp', 'sffz', 'rf', 'rfz', 'crescendo', 'diminuendo',
)
SMUFL = {0xE520 + i: 'dynamic ' + name for i, name in enumerate(_SMUFL_NAMES)}
SMUFL.update({0x1D18C + i: 'dynamic ' + name for i, name in enumerate(
    ('r', 's', 'z', 'p', 'm', 'f', 'crescendo', 'diminuendo'))})
SONATA = {
    0x70: 'dynamic p', 0x50: 'dynamic mp', 0x66: 'dynamic f', 0x46: 'dynamic mf',
    0xB9: 'dynamic pp', 0xB8: 'dynamic ppp', 0xC4: 'dynamic ff', 0xEC: 'dynamic fff',
}


def glyphs(signs: list[dict]) -> list[dict]:
    """Join adjacent letters on the same baseline before assigning a mark to a staff."""
    pieces = sorted((s for s in signs if s['kind'].startswith('dynamic ')), key=lambda s: s['x'])
    runs = []
    for s in pieces:
        mark = s['kind'].split()[1]
        x, y, size = s['x'], s['y'], s['size']
        right = x + s['wide']
        for run in reversed(runs):
            combined = run['mark'] + mark
            if (abs(y - run['y']) <= 0.08 * size and abs(x - run['right']) <= 0.1 * size
                    and any(level.startswith(combined) for level in LEVELS)):
                run['mark'] = combined
                run['right'] = right
                break
        else:
            runs.append(dict(x=x, y=y, size=size, right=right, mark=mark))

    marks = []
    for run in runs:
        mark = run['mark']
        if mark in HAIRPINS:
            marks.append(dict(mark=mark, x=run['x'], x2=run['right'], y=run['y']))
        elif mark in WORDS:
            # Toccata prints the complete word as one glyph.
            marks.append(dict(mark=mark, text=mark, x=(run['x'] + run['right']) / 2, y=run['y'] - .1 * run['size']))
        elif mark in LEVELS:
            # The music font baseline passes through the bottom of the letter body.
            marks.append(dict(mark=mark, x=(run['x'] + run['right']) / 2, y=run['y'] - 0.13 * run['size']))
    return marks


def text_marks(words: list[dict]) -> tuple[list[dict], list[dict]]:
    """Separate performance directions from lyrics and ison pitch names."""
    marks, other = [], []
    modifiers = set()
    for w in words:
        raw = w['text'].strip('()[]')
        mark = word_mark(raw)
        if mark is None and raw in LEVELS and raw != 'n':
            mark = raw
        if mark:
            # The first syllable of "Cres-cens" can look like an abbreviated crescendo.
            ambiguous = raw.lower() in ('dim', 'cres', 'decres')
            if (len(raw) == 1 or ambiguous) and 'italic' not in w.get('fontname', '').lower():
                size = float(w.get('size') or w['bottom'] - w['top'])
                # A melisma can separate a lyric from the next word by several note columns.
                reach = (5 if ambiguous else 2) * size
                if any(k is not w and abs(k['bottom'] - w['bottom']) < 0.3 * size
                       and max(k['x0'] - w['x1'], w['x0'] - k['x1']) < reach
                       and k['text'] not in LEVELS for k in words):
                    mark = None
        if mark:
            item = dict(mark=mark, x=(w['x0'] + w['x1']) / 2, y=(w['top'] + w['bottom']) / 2)
            if mark in LEVELS and w['text'] == f'({mark})':
                item['parentheses'] = True
            if mark in WORDS:
                left = w['x0']
                height = w['bottom'] - w['top']
                # OCR can split "poco a poco" into three words. Keep the longest valid modifier.
                prefix = []
                start = left
                text = raw
                for _ in range(3):
                    previous = max((p for p in words if p['x0'] < left
                                    and -0.1 * height <= left - p['x1'] < height
                                    and abs(w['bottom'] - p['bottom']) < 0.35 * height),
                                   key=lambda p: p['x1'], default=None)
                    if previous is None:
                        break
                    left = previous['x0']
                    prefix.append(id(previous))
                    text = previous['text'] + ' ' + text
                    if word_mark(text) == mark:
                        modifiers.update(prefix)
                        raw = text
                        start = left
                # With a trailing modifier, the p descenders can lower the OCR baseline.
                end = w['x1']
                bottom = w['bottom']
                tail = []
                for candidate in sorted((p for p in words if p['x0'] >= end
                                         and p['x0'] < end + 16 * height
                                         and abs(p['top'] - w['top']) < 0.35 * height), key=lambda p: p['x0']):
                    if candidate['x0'] - (tail[-1]['x1'] if tail else end) > 1.3 * height:
                        break
                    tail.append(candidate)
                    phrase = ' '.join([raw] + [p['text'] for p in tail])
                    if word_mark(phrase) == mark:
                        suffix = ' '.join(p['text'] for p in tail)
                        if re.fullmatch(r'al fine[.!]?', suffix, re.I):
                            item['suffix'] = suffix
                        else:
                            raw = phrase
                        modifiers.update(map(id, tail))
                        end = candidate['x1']
                        bottom = max(bottom, *(p['bottom'] for p in tail))
                        break
                    if len(tail) == 3:
                        break
                if word_mark(w['text']) == mark and start == w['x0'] and end == w['x1']:
                    raw = w['text']
                item.update(text=raw, box=[start, w['top'], end, bottom])
            marks.append(item)
        else:
            other.append(w)
    return marks, [w for w in other if id(w) not in modifiers]


def level_words(words: list[dict], marks: list[dict]) -> list[dict]:
    """Keep più with the dynamic level immediately after it. Return the other words."""
    remaining = []
    for word in words:
        if word['text'].lower() in ('più', 'piu'):
            x0, top, x1, bottom = (word[k] for k in ('x0', 'top', 'x1', 'bottom'))
            h = bottom - top
            candidates = [m for m in marks if m['mark'] in LEVELS and 'prefix' not in m
                          and 0 <= m['x'] - x1 <= 1.25 * h and top <= m['y'] <= bottom]
            if candidates:
                level = min(candidates, key=lambda m: m['x'])
                level['prefix'] = dict(mark='piu', text=word['text'], x=(x0 + x1) / 2,
                                       y=(top + bottom) / 2, box=[x0, top, x1, bottom])
                continue
        remaining.append(word)
    return remaining


def level_directions(levels: list[dict]) -> list[dict]:
    """Report the word at its printed location and at the time of its dynamic."""
    return [dict(m['prefix'], staff=m['staff'], bar=m['bar'], voice=m['voice'],
                 onset=m['onset'], placement=m['placement']) for m in levels if 'prefix' in m]


def hairpins(page) -> list[dict]:
    """Find pairs of opposite slopes with one closed end and one open end."""
    arms = []
    for obj in chain(page.lines, page.curves):
        # The PDF line width can use local units. Test the page coordinates instead.
        if any(step[0] in ('c', 'v', 'y') for step in obj.get('path') or ()):
            continue
        points = obj.get('pts') or []
        if obj.get('fill') and not obj.get('stroke'):
            # In a filled hairpin, the two inner edges meet at a second, false tip.
            if len(points) != 7 or abs(points[0][0] - points[1][0]) < 11:
                continue
            edges = [(points[0], points[1]), (points[-2], points[-1])]
        else:
            edges = zip(points, points[1:])
        for a, b in edges:
            (x, y), (x2, y2) = sorted((a, b))
            if x2 - x >= 8 and 0.25 < abs(y2 - y) <= 0.5 * (x2 - x):
                arms.append((x, x2, y, y2))
    arms.sort()
    found = []
    for i, (x, x2, y, y2) in enumerate(arms):
        for j in range(i + 1, len(arms)):
            a, a2, b, b2 = arms[j]
            if a - x > 2.0:
                break
            if abs(a2 - x2) > 2.0 or (b2 - b) * (y2 - y) >= 0:
                continue
            # On a tilted wedge, the arms meet at the tip and have unequal vertical spans.
            # Limit the total opening below instead of limiting each arm separately.
            left, right = abs(y - b), abs(y2 - b2)
            # At a system break, a hairpin can continue with a partially open tip.
            opening = max(left, right)
            if min(left, right) > 0.42 * opening or not 2.4 <= opening <= 24:
                continue
            # A short accent can have two strokes of different lengths.
            if x2 - x < 11 and (abs(x - a) > 0.3 or abs(x2 - a2) > 0.3):
                continue
            mark = 'crescendo' if left < right else 'diminuendo'
            mid = (y + y2 + b + b2) / 4
            # Some drivers print both arms repeatedly with small offsets.
            if any(m['mark'] == mark and abs(m['y'] - mid) <= 1.5 and abs(m['x'] - x) <= 1.5
                   and abs(m['x2'] - x2) <= 1.5 for m in found):
                continue
            found.append(dict(mark=mark, x=(x + a) / 2, x2=(x2 + a2) / 2, y=mid))
    return found
