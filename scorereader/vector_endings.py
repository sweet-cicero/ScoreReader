"""Read printed ending numbers and the measures under their brackets."""
from __future__ import annotations

import re
from itertools import chain
from typing import NamedTuple


class Bracket(NamedTuple):
    x0: float
    x1: float
    y: float
    left: float
    right: float


def brackets(page) -> list[Bracket]:
    """Read straight paths separately so their hooks cannot become note stems."""
    lines, hooks = [], {}
    for path in chain(page.lines, page.curves):
        if not path.get('stroke') or path.get('fill') or any(op[0] not in ('m', 'l') for op in path.get('path') or ()):
            continue
        points = path.get('pts') or ()
        for (x, y), (u, v) in zip(points, points[1:]):
            if abs(y - v) <= 0.25 and abs(x - u) > 2:
                lines.append(((y + v) / 2, min(x, u), max(x, u)))
            elif abs(x - u) <= 0.25 and abs(y - v) > 1:
                col = (x + u) / 2
                hooks.setdefault(round(col), []).append((col, min(y, v), abs(y - v)))

    # Some PDF writers fill a thin rectangle for each side of the bracket.
    for box in getattr(page, 'rects', ()):
        if not box.get('fill'):
            continue
        x, u, y, v = box['x0'], box['x1'], box['top'], box['bottom']
        if 0 < v - y <= 1.2 and u - x >= 4:
            lines.append(((y + v) / 2, x, u))
        elif 0 < u - x <= 1.2 and v - y >= 4:
            col = (x + u) / 2
            hooks.setdefault(round(col), []).append((col, y, v - y))

    def depth(x, y):
        nearby = (hooks.get(col, ()) for col in range(round(x) - 1, round(x) + 2))
        return max((h for u, v, h in chain.from_iterable(nearby) if abs(x - u) <= 0.6 and abs(y - v) <= 0.6), default=0)

    # Join segments at a barline. A hook at the junction separates adjacent endings.
    spans = []
    for y, x0, x1 in sorted(set(lines)):
        if spans:
            prev = spans[-1]
            if abs(y - prev.y) <= 0.25 and prev.x0 <= x0 <= prev.x1 + 1.0:
                if x1 <= prev.x1:
                    continue
                if not prev.right and not depth(x0, y):
                    x0 = spans.pop().x0
        spans.append(Bracket(x0, x1, y, depth(x0, y), depth(x1, y)))

    # Exclude boxes around section numbers.
    def closed(s):
        return s.left and s.right and any(abs(t.y - s.y - s.left) <= 0.6 and abs(t.y - s.y - s.right) <= 0.6
                                          and abs(t.x0 - s.x0) <= 0.6 and abs(t.x1 - s.x1) <= 0.6 for t in spans)

    return [span for span in spans if (span.left or span.right) and not closed(span)]


_ORDINALS = {'first': '1', 'second': '2', 'third': '3', 'fourth': '4',
             '1st': '1', '2nd': '2', '3rd': '3', '4th': '4'}


def _number(text: str) -> str | None:
    """Expand only the passes that the score gives explicitly."""
    if text.lower().endswith(' ending'):
        return _ORDINALS.get(text.lower().removesuffix(' ending'))
    if re.fullmatch(r'(?:[1-9]\. +)+[1-9]\.', text):
        text = re.sub(r' +', ',', text)
    if re.search(r'[0-9]\.? +[0-9]', text):
        return None
    text = re.sub('[–—−]', '-', text.replace(' ', ''))
    if not re.fullmatch(r'[1-9][0-9]?\.?(?:[,-][1-9][0-9]?\.?)*', text):
        return None
    passes = []
    for group in text.replace('.', '').split(','):
        ends = list(map(int, group.split('-')))
        if len(ends) > 2 or (len(ends) == 2 and ends[0] >= ends[1]) or (passes and ends[0] <= passes[-1]):
            return None
        passes.extend(range(ends[0], ends[-1] + 1))
    return ','.join(map(str, passes))


def _label(line: Bracket, words: list[dict], gap: float) -> tuple[str, float] | None:
    """A number can sit below the left corner or just before the horizontal line."""
    row = sorted((w for w in words if line.x0 - 0.2 * gap <= w['x0'] < line.x1
                  and 0.6 * gap <= (w['top'] + w['bottom']) / 2 - line.y <= 2.6 * gap), key=lambda w: w['x0'])
    if max(line.left, line.right) >= 1.2 * gap:
        # A heading such as "1st and 2nd Ending" can sit near the right hook.
        for i, word in enumerate(row):
            if word['text'].lower() != 'ending' or not i:
                continue
            group = row[i - 3:i + 1] if i >= 3 and row[i - 2]['text'].lower() == 'and' else row[i - 1:i + 1]
            if any(b['x0'] - a['x1'] > gap or abs(b['bottom'] - a['bottom']) > 0.4 * gap
                   for a, b in zip(group, group[1:])):
                continue
            passes = [_ORDINALS.get(w['text'].lower(), '') for w in group[::2]]
            if all(passes) and (number := _number(','.join(passes))):
                return number, line.x0
        for i, word in enumerate(row):
            # A tuplet number usually sits in the center.
            if word['x0'] - line.x0 > min(4.3 * gap, 0.25 * (line.x1 - line.x0)):
                break
            text = word['text']
            if not (text[:1].isdigit() or text.lower().split(' ')[0] in _ORDINALS):
                # A pitch or a tempo instruction can precede the number.
                if text in ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'Un.', 'rit.', 'rall.'):
                    continue
                return None
            end = word['x1']
            for nxt in row[i + 1:]:
                if nxt['x0'] - end > gap or abs(nxt['bottom'] - word['bottom']) > 0.4 * gap:
                    break
                if not (text.endswith((',', '-', '–', '—', '−')) or nxt['text'].startswith((',', '-', '–', '—', '−'))
                        or nxt['text'].lower() == 'ending'
                        or text.endswith('.') and re.fullmatch(r'[1-9]\.', nxt['text'])):
                    if nxt['text'][:1].isdigit():
                        return None
                    break
                text += ' ' + nxt['text']
                end = nxt['x1']
            if number := _number(text):
                return number, line.x0
            return None
    if not line.left and line.right >= 0.4 * gap:
        for word in words:
            if (0 <= line.x0 - word['x1'] <= 1.3 * gap
                    and abs((word['top'] + word['bottom']) / 2 - line.y) <= 0.6 * gap
                    and not word['text'].isdigit() and (number := _number(word['text']))):
                return number, word['x0']
    return None


def _measures(part: list[dict], system: int, left: float, right: float, gap: float) -> tuple[int, int] | None:
    """Use printed events. A double barline can have an empty space between its strokes."""
    indices = []
    for i, bar in enumerate(part):
        if bar['system'] != system:
            continue
        xs = [e['x'] for e in (*bar['notes'], *bar.get('rests', ())) if 'x' in e]
        if any(left <= x <= right for x in xs):
            if min(xs) < left - 0.2 * gap or max(xs) > right + 0.2 * gap:
                return None
            indices.append(i)
    if indices:
        return indices[0], indices[-1]
    return None


def _closing_line(line: Bracket, staff: dict, words: list[dict]) -> bool:
    """A continued bracket can have chord letters below it."""
    gap = staff['gap']
    if line.right < 1.2 * gap:
        return False
    return not any(line.x0 <= w['x0'] < min(line.x1, line.x0 + 5 * gap)
                   and line.y < w['bottom'] < staff['top']
                   and w['text'] not in ('.', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'Un.') for w in words)


def _system_brackets(staff: dict, staves: list[dict], words: list[dict],
                     lines: list[Bracket]) -> list[tuple[Bracket, tuple[str, float] | None]]:
    """Join a broken line only when the closing segment has no separate instruction."""
    if staff.get('scan'):
        return []
    gap = staff['gap']
    selected = []
    for line in lines:
        if not (1.8 * gap <= staff['top'] - line.y <= 7.5 * gap and line.x1 - line.x0 >= 4 * gap
                and staff['x0'] - 3 * gap <= line.x0 and line.x1 <= staff['x1'] + 3 * gap
                and max(line.left, line.right) <= 7.5 * gap):
            continue
        if any(s['x0'] < line.x1 and s['x1'] > line.x0 and any(abs(y - line.y) < 0.2 * gap for y in s['lines'])
               for s in staves):
            continue
        label = _label(line, words, gap)
        if selected and label is None and _closing_line(line, staff, words):
            prev, number = selected[-1]
            if (number and not prev.right and abs(prev.y - line.y) <= 0.2 * gap
                    and -gap <= line.x0 - prev.x1 <= 4 * gap and (not line.left or line.x0 < prev.x1)
                    and abs(prev.left - line.right) <= gap and abs(line.x1 - staff['x1']) <= 2 * gap):
                selected[-1] = prev._replace(x1=line.x1, right=line.right), number
                continue
        selected.append((line, label))
    return selected


def attach(parts: list[list[dict]], staves: list[dict], words: list[dict], lines: list[Bracket]) -> None:
    """Use the upper staff for the measure positions. Apply the ending to each part."""
    if not lines or not parts:
        return
    systems = {}
    for staff in staves:
        systems.setdefault(staff['system'], staff)
    lines = sorted(lines, key=lambda line: (line.x0, -line.x1))
    brackets_by_system = {i: _system_brackets(s, staves, words, lines) for i, s in systems.items()}
    closing = {}
    for i, group in brackets_by_system.items():
        if group:
            line, label = group[0]
            staff = systems[i]
            if (not label and not line.left and line.x0 <= staff['x0'] + 10 * staff['gap']
                    and _closing_line(line, staff, words)):
                closing[i] = line
    endings = []
    continuation = None
    for system, group in brackets_by_system.items():
        if not group:
            continue
        staff = systems[system]
        gap = staff['gap']
        part = parts[staff['number']]
        for line, label in group:
            if label:
                number, left = label
            elif continuation == system and closing.get(system) == line:
                number, left = endings[-1][2], line.x0
            else:
                continue
            # An open line can stop short of the margin when the next system carries the closing hook.
            continues = (not line.right and line.x1 >= staff['x1'] - 12 * gap
                         and system + 1 in closing and line == group[-1][0])
            right = staff['x1'] if continues else line.x1
            span = _measures(part, system, left, right, gap)
            if span is None:
                continue
            first, last = span
            if label:
                if endings and first <= endings[-1][1]:
                    continue
                endings.append((first, last, number))
            elif first == endings[-1][1] + 1:
                endings[-1] = endings[-1][0], last, number
            continuation = system + 1 if continues else None
    for first, last, number in endings:
        for part in parts:
            part[first]['ending_start'] = number
            part[last].update(ending_num=number, ending_stop=True)
