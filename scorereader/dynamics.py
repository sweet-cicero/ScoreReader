"""Assign printed dynamics to staff events without changing note timing."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from fractions import Fraction
from statistics import median

LEVELS = frozenset({
    'p', 'pp', 'ppp', 'pppp', 'ppppp', 'pppppp', 'f', 'ff', 'fff', 'ffff', 'fffff', 'ffffff',
    'mp', 'mf', 'fp', 'pf', 'sf', 'sfp', 'sfpp', 'sfz', 'sfzp', 'sffz', 'fz', 'rf', 'rfz', 'n',
})
WORDS = frozenset({'cresc.', 'decresc.', 'dim.'})
HAIRPINS = frozenset({'crescendo', 'diminuendo'})


def word_mark(text: str) -> str | None:
    """Keep the original spelling of a dynamic change separate from the type of change."""
    if (text.startswith('(') and text.endswith(')')) or (text.startswith('[') and text.endswith(']')):
        text = text[1:-1]
    match = re.fullmatch(r'(?:(?:pi[uù]|poco|molto|sempre|gradual|poco a poco) )?'
                         r'(cres(?:c(?:endo)?)?|decres(?:c(?:endo)?)?|dim(?:in(?:uendo)?)?)\.?(?: poco a poco)?'
                         r'(?: al fine[.!]?)?', text, re.I)
    if not match:
        return None
    word = match[1].lower()
    if word.startswith('dim'):
        return 'dim.'
    return 'decresc.' if word.startswith('de') else 'cresc.'


def word_text(item: dict) -> str:
    """Allow only text that identifies the same dynamic change."""
    text = item.get('text')
    return text if isinstance(text, str) and word_mark(text) == item['mark'] else item['mark']


@dataclass(frozen=True)
class _Anchor:
    bar: int
    onset: Fraction
    voice: int
    x: float
    length: Fraction
    rest: bool = False

    @property
    def time(self) -> tuple[int, Fraction]:
        return self.bar, self.onset


def _anchors(bars: list[dict]) -> list[_Anchor]:
    points = []
    for i, bar in enumerate(bars):
        events = [(event, event.get('rest', False)) for event in bar['notes']]
        events.extend((event, True) for event in bar.get('rests', ()))
        for event, rest in events:
            if 'x' in event and event.get('length', 0) > 0:
                points.append(_Anchor(i, Fraction(event['onset']), int(event.get('voice', 1)),
                                      float(event['x']), Fraction(event['length']), rest))
    return points


def _end(bars: list[dict]) -> _Anchor | None:
    """Locate the release of the last note or rest before a repeat."""
    point = max(_anchors(bars), key=lambda p: (p.bar, p.onset + p.length, -p.voice), default=None)
    if point is not None:
        return replace(point, onset=point.onset + point.length, length=Fraction(0))
    return None


def link_repeats(marks: list[dict], directions: list[dict]) -> None:
    """Assign a dynamic that follows a repeat instruction to the same barline."""
    for direction in directions:
        if (direction['mark'] != 'repeat' or 'box' not in direction
                or 'staff' not in direction or 'target_x' not in direction):
            continue
        _, top, right, bottom = direction['box']
        # The music font can place a dynamic beyond the end of a short system.
        candidates = [m for m in marks if m['mark'] in LEVELS and 'staff' not in m
                      and right < m['x'] <= right + 1.5 * (bottom - top) and top <= m['y'] <= bottom]
        if candidates:
            level = min(candidates, key=lambda m: m['x'])
            level.update(staff=direction['staff'], target_x=direction['target_x'], repeat=True)
            if 'pass_number' in direction:
                level['pass_number'] = direction['pass_number']


def _staff(staves: list[dict], symbol: dict) -> tuple[int, str, float] | None:
    opening = symbol.get('opening') and symbol.get('staff') == 0
    repeat = 'staff' in symbol and (symbol['mark'] == 'repeat' or symbol.get('repeat'))
    x = symbol.get('target_x', symbol['x']) if opening or repeat or symbol.get('before_staff') else symbol['x']
    # A direction beside a short staff can start above the center line and extend below it.
    y = symbol.get('target_y', symbol['y'])
    choices = []
    for i, staff in enumerate(staves):
        if symbol.get('staff', i) != i:
            continue
        lines = staff['rows'] if 'rows' in staff else staff['lines']
        space = (lines[4] - lines[0]) / 4
        # A scan can lose the ends of the staff lines before the last printed level.
        overhang = 2.75 if 'rows' in staff and symbol['mark'] in LEVELS else 2
        # An indented system can have its first level in the margin beside the clef.
        margin = 6 if ('lines' in staff and staff.get('number') == 0 and symbol['mark'] in LEVELS
                       and lines[0] <= y <= lines[4]) else 2
        if space <= 0 or not staff['x0'] - margin * space <= x <= staff['x1'] + overhang * space:
            continue
        side = 'above' if y < lines[2] else 'below'
        if symbol.get('placement', side) != side:
            continue
        distance = abs(y - lines[2]) / space
        limit = 18 if repeat or ('staff' in symbol and symbol.get('text')) else 12
        if (symbol['mark'] == 'performance-note'
                and (i == len(staves) - 1 and side == 'below' or side == 'above' and symbol.get('staff') == i)):
            # An accidental legend can share the footer with the page number.
            limit = 48
        # A page turn can appear in the footer, well below the last line of lyrics.
        if symbol.get('page_turn') and symbol['mark'] == 'proceed' and i == len(staves) - 1 and side == 'below':
            # The destination arrow can follow a full block of spoken text.
            limit = 46 if symbol.get('after_note') else 34
            if symbol.get('destination_arrow'):
                limit = 64
        # A repeat instruction between prose verses can be far from its assigned staff.
        if distance <= limit or opening or (repeat and symbol.get('section_repeat')):
            choices.append((distance, i, side, space))
    if choices:
        _, i, side, space = min(choices)
        return i, side, space
    return None


def _levels_below_choir(staves: list[dict], marks: list[dict]) -> bool:
    """Check whether several systems put levels below the last line of lyrics."""
    if not any('rows' in s and s.get('number', 0) >= 3 for s in staves):
        return False
    bottoms = set()
    for mark in marks:
        if mark['mark'] not in LEVELS:
            continue
        owner = _staff(staves, mark)
        if not owner:
            continue
        i, side, _ = owner
        staff = staves[i]
        if staff.get('number') == 0 and side == 'above':
            return False
        if (side == 'below' and staff.get('number', 0) >= 3
                and (i + 1 == len(staves) or staves[i + 1].get('system') != staff.get('system'))):
            bottoms.add(i)
    return len(bottoms) >= 2


def _piano_row(staves: list[dict], i: int, marks: list[dict], symbol: dict, space: float) -> bool:
    """Check for one row of piano dynamics under a choir with equal staff sizes."""
    if staves[i].get('number', 0) < 5 or symbol['mark'] not in LEVELS:
        return False
    upper, lower = staves[i - 1]['rows'][2], staves[i]['rows'][2]
    if sum(upper + 2 * space < m['y'] < lower - 2 * space
           and abs(m['y'] - symbol['y']) < 2 * space for m in marks) < 3:
        return False
    singers = set()
    for m in marks:
        if m['mark'] == symbol['mark'] and abs(m['x'] - symbol['x']) <= 3 * space:
            owner = _staff(staves, m)
            if owner and owner[0] < i - 1 and staves[owner[0]].get('system') == staves[i].get('system'):
                singers.add(owner[0])
    return len(singers) >= 3


def _between_staves(staves: list[dict], symbol: dict, marks: list[dict], anchors: dict[int, list[_Anchor]],
                    owner: tuple[int, str, float], row: list[float]) -> tuple[int, str, float] | None:
    """Check the other parts before assigning a direction between two printed staves."""
    i, side, space = owner
    staff = staves[i]
    other = i + (1 if side == 'below' else -1)
    if ('lines' in staff and 'system' in staff and 0 <= other < len(staves)
            and 'lines' in staves[other] and anchors.get(other)):
        x, y = symbol['x'], symbol['y']
        near = staves[other]
        delta = abs(y - near['lines'][2]) - abs(y - staff['lines'][2])
        if side == 'below' and staff['system'] == near.get('system'):
            # A rest in the upper part can place a lower entry directly below the mark.
            own = anchors.get(i, ())
            moving = [a for a in anchors[other] if not a.rest]
            if symbol['mark'] in HAIRPINS:
                right = symbol['x2']
                if (not any(not a.rest and x - space < a.x < right + space for a in own)
                        and any(x < r < right for r in staff.get('rest_x', ()))
                        and all(any(abs(a.x - end) < 1.5 * space for a in moving) for end in (x, right))):
                    return _staff(staves, dict(symbol, staff=other)) or owner
            if (symbol['mark'] in LEVELS and any(a.rest and not a.onset and abs(a.x - x) < space for a in own)
                    and not any(not a.rest and abs(a.x - x) < 3 * space for a in own)
                    and any(not a.onset and a.voice == 2 and abs(a.x - x) < space for a in moving)):
                return _staff(staves, dict(symbol, staff=other)) or owner
        if side == 'below' and staff['system'] != near.get('system') and symbol['mark'] in HAIRPINS:
            # Keep a short wedge under the first of two equal beats in the bass.
            # The next system has only a sustained chord at the same position.
            if delta > 0.5 * space and x < symbol['x2'] < x + 8 * space:
                chords = [p for p in anchors[other] if not p.rest and x <= p.x <= symbol['x2']]
                if len(chords) > 1 and all(not p.onset for p in chords):
                    duration = min(p.length for p in chords)
                    bass = [p for p in anchors.get(i, ()) if not p.rest]
                    if any(not a.onset and x <= a.x <= symbol['x2'] and 2 * a.length == duration
                           and any(q.bar == a.bar and q.voice == a.voice and q.onset == q.length == a.length
                                   and q.x > symbol['x2'] for q in bass) for a in bass):
                        return owner
            # Keep opposing wedges in separate systems when each has its own following level.
            right = symbol['x2']
            if (any(m['mark'] in HAIRPINS and m['mark'] != symbol['mark']
                    and y + 2 * space < m['y'] < near['lines'][0]
                    and max(x, m['x']) < min(right, m['x2']) for m in marks)
                    and any(m['mark'] in LEVELS and abs(m['y'] - y) < space
                            and 0 <= m['x'] - right < 6 * space for m in marks)):
                return owner
            # A heading can push the wedge above a double bar on the next system.
            edges = [e for e in near.get('barlines', ()) if abs(e - x) < space]
            if (edges and max(edges) - min(edges) >= 0.4 * space and near['lines'][2] - y <= 10 * space
                    and any(not a.onset and not a.rest and x < a.x < x + 3 * space for a in anchors[other])
                    and sum(m['mark'] in HAIRPINS and y < m['y'] < near['lines'][0] for m in marks) >= 2):
                return _staff(staves, dict(symbol, staff=other)) or owner
        if staff['system'] != near.get('system') and side == 'below' and delta <= 2 * space:
            # A mark between systems can belong to the melody on the next staff.
            top = [s['lines'][2] for s in staves if s.get('number') == 0 and 'lines' in s]
            above = [m for m in marks if m is not symbol and any(2 * space < h - m['y'] < 8 * space for h in top)]
            if symbol['mark'] in HAIRPINS:
                # Keep the bass wedge when the upper voices have a matching wedge.
                paired = any(m['mark'] == symbol['mark'] and abs(m['x'] - x) < 3 * space
                             and abs(m['x2'] - symbol['x2']) < 3 * space and m['y'] < y
                             and any(s.get('system') == staff['system'] and 'lines' in s
                                     and 2 * space < s['lines'][2] - m['y'] < 8 * space for s in staves)
                             for m in marks)
                above_melody = any(m['mark'] in HAIRPINS for m in above)
                under_melody = any(m['mark'] in LEVELS and any(2 * space < m['y'] - h < 5 * space for h in top)
                                   for m in marks)
                if not paired and (above_melody or under_melody) and (
                        delta <= 1.5 * space or any(y < m['y'] <= y + 2.5 * space for m in above)):
                    return _staff(staves, dict(symbol, staff=other)) or owner
            elif symbol['mark'] in LEVELS and len(row) == 1 and delta <= space and (
                    any(m['mark'] == symbol['mark'] for m in above)
                    or any(not a.rest and not a.onset and abs(a.x - x) < space for a in anchors[other])):
                return _staff(staves, dict(symbol, staff=other)) or owner
        elif staff['system'] == near.get('system'):
            group = [j for j, s in enumerate(staves) if s.get('system') == staff['system'] and 'lines' in s]
            if len(group) >= 3:
                # A choir can have one copy of a direction above every part.
                column = sorted(m['y'] for m in marks if m['mark'] == symbol['mark']
                                and abs(m['x'] - x) < 3 * space
                                and abs(m.get('x2', 0) - symbol.get('x2', 0)) < 3 * space
                                and staves[group[0]]['lines'][2] - 8 * space < m['y'] < staves[group[-1]]['lines'][2])
                if len(column) == len(group) and y in column and all(
                        2 * space < staves[j]['lines'][2] - level < 7 * space for j, level in zip(group, column)):
                    return _staff(staves, dict(symbol, staff=group[column.index(y)])) or owner
            # Printed words between two levels can share the upper piano staff.
            if (symbol['mark'] in WORDS and side == 'above' and i == group[-1] and len(group) >= 3
                    and delta <= 1.5 * space and staves[group[-3]].get('gap', 0) > 1.1 * space
                    and abs(near.get('gap', 0) - space) < 0.1 * space):
                levels = [m['x'] for m in marks if m['mark'] in LEVELS
                          and near['lines'][-1] < m['y'] < (near['lines'][2] + staff['lines'][2]) / 2]
                if levels and min(levels) < x < max(levels):
                    return _staff(staves, dict(symbol, staff=other)) or owner
            if symbol['mark'] in LEVELS and delta <= 1.5 * space:
                own = anchors.get(i, ())
                # A level before the first note of both parts usually belongs to the melody.
                if len(group) == 2 and side == 'above' and own and x < min(
                        a.x for j in group for a in anchors.get(j, ())) - 2 * space:
                    return _staff(staves, dict(symbol, staff=other)) or owner
                if (any(a.rest and not a.bar for a in own) and not any(
                        not a.rest and not a.bar for a in own) and any(
                        not a.rest and not a.bar and abs(a.x - x) < 5 * space for a in anchors[other])):
                    return _staff(staves, dict(symbol, staff=other)) or owner
                # Repeated levels below the lyrics establish the side on other systems.
                if side == 'above' and len(group) >= 3 and sum(
                        m['mark'] in LEVELS and any(s.get('number') == near.get('number') and 'lines' in s
                        and 3 * space < m['y'] - s['lines'][2] < 6.5 * space for s in staves)
                        for m in marks) >= 2:
                    return _staff(staves, dict(symbol, staff=other)) or owner

    return None


def _owner(staves: list[dict], symbol: dict, marks: list[dict],
           anchors: dict[int, list[_Anchor]], below_choir: bool) -> tuple[int, str, float] | None:
    owner = _staff(staves, symbol)
    if not owner or 'staff' in symbol:
        return owner
    _, _, space = owner
    # The descender of a p can put its center on the opposite side of the gap between two staves.
    row = [m['y'] for m in marks if abs(m['y'] - symbol['y']) <= 0.65 * space]
    if len(row) > 1:
        owner = _staff(staves, dict(symbol, y=median(row))) or owner
    i, side, space = owner
    adjacent = _between_staves(staves, symbol, marks, anchors, owner, row)
    if adjacent:
        return adjacent
    if (side == 'below' and i + 1 < len(staves) and 'rows' not in staves[i]
            and symbol['mark'] in HAIRPINS and staves[i].get('number', 0) > 0):
        # In a choral score, the text and stems can displace a wedge above the following system.
        lower = staves[i + 1]
        if (lower.get('number') == 0 and 'lines' in lower and anchors.get(i + 1)
                and lower['lines'][2] - symbol['y'] <= 7 * space
                and any(s.get('number') == 0 and 'lines' in s and s is not lower
                        and any(2 * space < s['lines'][2] - m['y'] < 7 * space for m in marks)
                        for s in staves)
                and any(2 * space < lower['lines'][2] - m['y'] < 7 * space
                        and m['mark'] in LEVELS for m in marks)):
            return _staff(staves, dict(symbol, staff=i + 1)) or owner
    if (side == 'below' and 'rows' in staves[i] and symbol['mark'] in LEVELS
            and i + 2 < len(staves) and 'system' in staves[i] and anchors.get(i + 1)
            and staves[i]['system'] == staves[i + 2].get('system')
            and 'rows' in staves[i + 1] and 'rows' in staves[i + 2]
            and staves[i + 1]['rows'][2] - symbol['y'] <= symbol['y'] - staves[i]['rows'][2] + space):
        # Two lower parts can repeat a level after a crescendo above the middle staff.
        middle, bottom = staves[i + 1:i + 3]
        if (any(m['mark'] == symbol['mark'] and abs(m['x'] - symbol['x']) <= 3 * space
                and 2 * space < bottom['rows'][2] - m['y'] < 5 * space for m in marks)
                and any(m['mark'] == 'crescendo' and 0 < symbol['x'] - m['x2'] < 10 * space
                        and 2 * space < middle['rows'][2] - m['y'] < 5 * space for m in marks)):
            return _staff(staves, dict(symbol, staff=i + 1)) or owner
    if (side == 'below' and symbol['mark'] in HAIRPINS and 'rows' in staves[i]
            and i + 1 < len(staves) and 'rows' in staves[i + 1] and anchors.get(i + 1)
            and 'system' in staves[i] and staves[i]['system'] == staves[i + 1].get('system')
            and staves[i + 1]['rows'][2] - symbol['y'] <= symbol['y'] - staves[i]['rows'][2] + space):
        # Two parallel wedges can appear on opposite sides of the same staff.
        if any(m['mark'] == symbol['mark'] and abs(m['x'] - symbol['x']) <= 3 * space
               and abs(m['x2'] - symbol['x2']) <= 3 * space
               and 2 * space < staves[i]['rows'][2] - m['y'] < 7 * space for m in marks):
            return _staff(staves, dict(symbol, staff=i + 1)) or owner
    if side == 'below' and i + 1 < len(staves) and (len(row) >= 2 or symbol['mark'] in HAIRPINS):
        # A row of dynamics above the next system can be closer to the preceding bass staff.
        upper, lower = staves[i:i+2]
        lines = 'rows' if 'rows' in upper else 'lines'
        y = symbol['y']
        if (lower.get('number') == 0 and lower.get('system') != upper.get('system')
                and lines in lower and lines in staves[0] and anchors.get(i + 1)):
            # The scan places a white strip between systems. Compare the original distances.
            padding = lower.get('top', 0) - upper.get('bottom', 0) if lines == 'rows' else 0
            top = staves[0][lines][2]
            if (len(row) >= 2 and (lines == 'lines' or (padding > 0 and y < upper['bottom']))
                    and lower[lines][2] - y - padding <= y - upper[lines][2] + 1.5 * space
                    and sum(2 * space < top - m['y'] < 6 * space for m in marks) >= 2):
                return _staff(staves, dict(symbol, staff=i + 1, y=y + padding)) or owner
            # A single wedge can follow the placement of dynamics above other systems.
            distance = lower[lines][2] - y - padding
            # A lone tip can line up with a barline only on the following system.
            if (symbol['mark'] in HAIRPINS and padding > 0 and y < upper['bottom']
                    and 2.5 * space <= distance <= 6 * space
                    and abs(distance - (y - upper[lines][2])) <= space
                    and any(abs(edge - symbol['x2']) <= space for edge in lower.get('barlines', ()))
                    and not any(abs(edge - symbol['x2']) <= 2 * space for edge in upper.get('barlines', ()))
                    and not any(not p.rest and abs(p.x - symbol['x']) <= 3 * space for p in anchors.get(i, ()))
                    and any(not p.rest and abs(p.x - symbol['x']) <= 3 * space for p in anchors[i + 1])):
                return _staff(staves, dict(symbol, staff=i + 1, y=y + padding)) or owner
            if (symbol['mark'] in HAIRPINS and padding > 0 and y < upper['bottom']
                    and 2.5 * space <= distance <= 6 * space
                    and distance <= y - upper[lines][2] + 0.75 * space
                    and any(m is not symbol and m['mark'] in LEVELS | HAIRPINS
                            and any(s.get('number') == 0 and lines in s
                                    and 2 * space < s[lines][2] - m['y'] < 6 * space for s in staves)
                            for m in marks)):
                return _staff(staves, dict(symbol, staff=i + 1, y=y + padding)) or owner
    if symbol['mark'] in LEVELS and 'lines' in staves[i] and staves[i].get('system') is not None:
        # A shared level can be centered over two rests below a sounding chord.
        other = i + (1 if side == 'below' else -1)
        own = anchors.get(i, ())
        x, y = symbol['x'], symbol['y']
        rests = [p for p in own if p.rest and p.onset == 0 and abs(p.x - x) <= space]
        if (len({p.voice for p in rests}) >= 2 and len({p.bar for p in rests}) == 1
                and 0 <= other < len(staves) and staves[other].get('system') == staves[i]['system']
                and 'lines' in staves[other]
                and abs(y - staves[other]['lines'][2]) <= abs(y - staves[i]['lines'][2]) + space
                and not any(not p.rest and p.time == rests[0].time for p in own)
                and any(not p.rest and p.time == rests[0].time and abs(p.x - x) <= space
                        for p in anchors.get(other, ()))):
            return _staff(staves, dict(symbol, staff=other)) or owner
    # A single row between the two smaller piano staves can follow a lower attack.
    if symbol['mark'] in LEVELS and 'rows' in staves[i]:
        low = i if side == 'above' else i + 1
        if (2 <= low < len(staves) and staves[low].get('number', 0) >= 5
                and staves[low].get('system') == staves[low - 2].get('system')
                and (low + 1 == len(staves) or staves[low + 1].get('system') != staves[low].get('system'))
                and staves[low - 2].get('space', 0) >= 1.1 * space):
            x = symbol['x']
            upper = anchors.get(low - 1, ())
            lower = anchors.get(low, ())
            if (any(not p.rest and abs(p.x - x) < 1.5 * space for p in lower)
                    and not any(not p.rest and abs(p.x - x) < 2 * space for p in upper)):
                return _staff(staves, dict(symbol, staff=low)) or owner
    if symbol['mark'] in LEVELS and 'rows' in staves[i] and 'system' in staves[i]:
        # A level above an entry can be closer to the staff with a full bar of rest.
        other = i + (1 if side == 'below' else -1)
        x, y = symbol['x'], symbol['y']
        own = anchors.get(i, ())
        nearest = min(own, key=lambda p: abs(p.x - x), default=None)
        if (nearest and nearest.rest and abs(nearest.x - x) < 7 * space
                and 0 <= other < len(staves) and staves[other]['system'] == staves[i]['system']
                and abs(y - staves[other]['rows'][2]) <= abs(y - staves[i]['rows'][2]) + 3 * space
                and not any(not p.rest and p.bar == nearest.bar for p in own)
                and any(not p.rest and p.bar == nearest.bar and abs(p.x - x) <= 2.5 * space
                        for p in anchors.get(other, ()))):
            return _staff(staves, dict(symbol, staff=other)) or owner
    if side == 'above' and i and 'rows' in staves[i] and symbol['mark'] in LEVELS:
        upper, lower = staves[i - 1:i+1]
        if (upper.get('system') is not None and upper.get('system') == lower.get('system')
                and 'rows' in upper and upper['rows'][2] < symbol['y'] and anchors.get(i - 1)):
            gap = lower['rows'][2] - upper['rows'][2]
            offset = (symbol['y'] - upper['rows'][2]) / gap
            # A piano reduction can form a separate two-staff system below the choir.
            if (lower.get('number') == 1 and i >= 2 and offset <= 0.55
                    and staves[i - 2].get('space', 0) >= 1.1 * space and gap >= 8 * space
                    and (i + 1 == len(staves) or staves[i + 1].get('system') != lower['system'])
                    and any(not p.rest and p.onset == 0 and abs(p.x - symbol['x']) < space
                            for p in anchors[i - 1])):
                return _staff(staves, dict(symbol, staff=i - 1)) or owner
            # A shared opening level between two staves belongs to the upper staff.
            if (lower.get('number') == 1 and offset <= 0.58
                    and (i + 1 == len(staves) or staves[i + 1].get('system') != lower['system'])
                    and symbol['x'] < min(p.x for j in (i - 1, i) for p in anchors.get(j, ())) - 2 * space):
                return _staff(staves, dict(symbol, staff=i - 1)) or owner
            if below_choir and offset <= 0.70 and gap >= 8 * space:
                return _staff(staves, dict(symbol, staff=i - 1)) or owner
    if side == 'above' and i >= 2 and 'rows' in staves[i]:
        # A pair of piano staves below the choir can share one row of dynamics.
        choir, upper, lower = staves[i - 2:i + 1]
        system = lower.get('system')
        if (system is not None and choir.get('system') == upper.get('system') == system
                and (i + 1 == len(staves) or staves[i + 1].get('system') != system)
                and 0.95 * space <= upper.get('space', 0) <= 1.05 * space
                and upper['rows'][2] < lower['rows'][2]
                and anchors.get(i - 1)
                and not any(m['mark'] in LEVELS and abs(m['x'] - symbol['x']) <= 2 * space
                            and 2 * space < upper['rows'][2] - m['y'] < 8 * space for m in marks)):
            offset = (lower['rows'][2] - symbol['y']) / (lower['rows'][2] - upper['rows'][2])
            smaller = choir.get('space', 0) >= 1.1 * space and offset >= 0.38
            if 0.35 <= offset <= 0.55 and (smaller or _piano_row(staves, i, marks, symbol, space)):
                owner = _staff(staves, dict(symbol, staff=i - 1)) or owner
    if symbol['mark'] not in HAIRPINS:
        return owner
    i, side, space = owner
    x, x2 = symbol['x'], symbol['x2']
    if any(x - 2 * space <= p.x <= x2 + 2 * space for p in anchors.get(i, ())):
        return owner
    # If the adjacent system has only rests here, prefer the row of notes under the wedge.
    other = i - 1 if side == 'above' else i + 1
    if 0 <= other < len(staves):
        a, b = staves[i], staves[other]
        # A recitation can span a complete wedge within a row of dynamics.
        if ('lines' in a and a.get('system') != b.get('system') and side == 'above'
                and any(m is not symbol and m['mark'] in HAIRPINS and abs(m['y'] - symbol['y']) < space
                        for m in marks)
                and any(m['mark'] in LEVELS and abs(m['y'] - symbol['y']) < 2 * space
                        and 0 < x - m['x'] < 10 * space for m in marks)
                and any(not n.rest and x - 6 * space < n.x < x
                        and not any(n.x < edge < x2 for edge in a.get('barlines', ())) for n in anchors.get(i, ()))):
            return owner
        y0 = (a.get('rows') or a['lines'])[2]
        y1 = (b.get('rows') or b['lines'])[2]
        if abs(y1 - symbol['y']) <= abs(y0 - symbol['y']) + 2 * space and any(
                x - space <= p.x <= x2 + space for p in anchors.get(other, ())):
            return _staff(staves, dict(symbol, staff=other)) or owner
    # A printed full-bar rest can leave the lower part without any event in that bar.
    # Assign the wedge to the active staves of the same system only when the rest confirms the gap.
    staff = staves[i]
    edges = staff.get('barlines', ())
    lo = max((edge for edge in edges if edge < x), default=staff['x0'])
    hi = min((edge for edge in edges if edge > x), default=staff['x1'])
    if (x2 <= hi + space and any(lo < rx < hi for rx in staff.get('rest_x', ()))
            and not any(lo < p.x < hi for p in anchors.get(i, ()))):
        active = [j for j, s in enumerate(staves) if s.get('system') == staff.get('system')
                  and any(x - space <= p.x <= x2 + space for p in anchors.get(j, ()))]
        if active:
            j = min(active, key=lambda j: abs(j - i))
            lines = staves[j].get('rows') or staves[j]['lines']
            return j, side, (lines[4] - lines[0]) / 4
    return owner


def _beside_rest(points: list[_Anchor], nearest: _Anchor, x: float, above: bool, space: float) -> _Anchor | None:
    # A level above or below the opening rest can lead into a separate voice.
    preferred = 1 if above else 2
    for rest in points:
        if (rest.rest and rest.voice == preferred and rest.onset == 0 and rest.length == 1
                and -0.5 * space <= x - rest.x <= 4 * space
                and any(not p.rest and p.time == rest.time and p.length > rest.length for p in points)):
            entry = next((p for p in points if not p.rest and p.voice == preferred and p.bar == rest.bar
                          and p.onset == rest.length and x < p.x <= x + 6 * space), None)
            if entry is not None:
                return entry
    # A rest in the upper part can be slightly closer than a note on the same beat.
    for rest in points:
        if not rest.rest:
            continue
        follows = (rest.voice != preferred and nearest.bar == rest.bar
                   and nearest.onset + nearest.length == rest.onset and x - nearest.x > 1.5 * space
                   and 0 < rest.x - x <= x - nearest.x + 1.5 * space)
        if rest is not nearest and not follows:
            continue
        chord = [p for p in points if not p.rest and p.time == rest.time and abs(p.x - rest.x) < 0.5 * space]
        if chord:
            return min(chord, key=lambda p: p.voice)
    return None


def _nearest(points: list[_Anchor], symbol: dict, staff: dict, space: float) -> _Anchor:
    x = float(symbol['x'])
    # A rest can separate a level from the nearest note on the far side of a barline.
    edges = staff.get('barlines', ())
    rests = staff.get('rest_x', ())
    # A long modifier can start a full bar before the abbreviation.
    if ('rows' in staff and symbol['mark'] in WORDS and 'box' in symbol
            and symbol.get('text', '').lower().startswith('poco a poco ')):
        left = symbol['box'][0]
        if sum(left < edge < x for edge in edges) >= 2:
            entries = [p for p in points if not p.rest and left <= p.x <= x]
            if entries:
                return min(entries, key=lambda p: (p.time, p.voice))
    nearest = min(points, key=lambda p: abs(p.x - x))
    if 'rows' not in staff and symbol['mark'] in LEVELS:
        # A section heading can push the level to the left of the forward repeat.
        for edge, kind in staff.get('repeat_edges', ()):
            if kind == 'repeat_forward' and 0 < edge - x <= 4 * space and x - nearest.x > 3 * space:
                starts = [p for p in points if not p.rest and not p.onset and 0 < p.x - edge <= 5 * space]
                if starts:
                    return min(starts, key=lambda p: (p.time, p.voice))
        entry = _beside_rest(points, nearest, x, symbol['y'] < staff['lines'][0], space)
        if entry is not None:
            return entry
    opening = (nearest.bar == 0 and nearest.onset == 0 and -4 * space < x - nearest.x <= 0
               and (nearest.length < 1 or x < nearest.x - 0.5 * space))
    before_entry = (symbol['mark'] in WORDS and nearest.onset > 0 and -4 * space < x - nearest.x <= 0)
    if nearest.rest and 'rows' not in staff and (opening or before_entry or 0.5 * space < x - nearest.x <= 5 * space):
        # A change between the opening rests and the first note applies to the vocal entry.
        end = nearest.onset + nearest.length
        sounding = [p for p in points if p.bar == nearest.bar and not p.rest]
        entries = [p for p in sounding if p.onset == end and x < p.x <= x + (12 if opening else 7) * space]
        if entries and not any(p.onset < end for p in sounding):
            return min(entries, key=lambda p: (p.voice, p.x))
    if ('rows' not in staff and symbol['mark'] in LEVELS and symbol['y'] > staff['lines'][-1]
            and nearest.voice == 2 and not nearest.rest and x - nearest.x > 1.5 * space
            and any(p.voice == 1 and p.time == nearest.time and not p.rest
                    and p.length > nearest.length for p in points)):
        entry = next((p for p in points if p.voice == 2 and not p.rest and p.bar == nearest.bar
                      and p.onset == nearest.onset + nearest.length and x < p.x <= x + 4 * space), None)
        if entry is not None:
            return entry
    if symbol['mark'] in LEVELS:
        # A level under a held upper note can precede the first moving chord.
        if ('rows' in staff and symbol['y'] > staff['rows'][-1] and nearest.voice == 1 and not nearest.rest
                and nearest.length >= 4 and x - nearest.x > 1.5 * space):
            for p in points:
                if (p.voice == 2 and p.bar == nearest.bar and not p.rest
                        and nearest.onset < p.onset < nearest.onset + nearest.length
                        and 0 < p.x - x <= x - nearest.x + 0.5 * space
                        and any(q.voice == 2 and q.time == nearest.time and not q.rest
                                and q.onset + q.length == p.onset for q in points)):
                    return p
        # A level centered on the opening half rest applies from the start of the part.
        if (nearest.rest and nearest.bar == 0 and nearest.onset == 0 and nearest.length >= 2
                and abs(x - nearest.x) <= 0.25 * space):
            return nearest
        short_rest = 'rows' not in staff and nearest.length <= 1
        if nearest.rest and -2 * space <= x - nearest.x <= (4 if short_rest else 2.5) * space:
            # An entry can follow several rests in the same bar.
            end = nearest.onset + nearest.length
            entries = [p for p in points if p.bar == nearest.bar and not p.rest]
            opening = nearest.onset == 0
            if ((not opening or short_rest or nearest.length == 1 or nearest.x <= x <= nearest.x + 2 * space)
                    and not any(p.onset < end and p.onset + p.length > nearest.onset for p in entries)
                    and any(p.onset == end and x < p.x <= x + 7 * space for p in entries)):
                points = [p for p in entries if p.onset == end]
        # A level over the final rest can anticipate the entry just beyond the barline.
        for edge in edges:
            if x - space <= edge <= x + 2.5 * space:
                after = [p for p in points if not p.rest and edge + 0.5 * space < p.x <= edge + 5 * space]
                if (after and min(p.onset for p in after) == 0
                        and any(p.rest and edge - 10 * space <= p.x < edge for p in points)
                        and not any(not p.rest and x - 1.25 * space <= p.x <= edge - 0.5 * space for p in points)):
                    points = after
                    break
    if 'rows' not in staff and symbol['mark'] in LEVELS:
        for edge, following in zip(edges, edges[1:]):
            if not 0.2 * space <= following - edge <= space:
                continue
            # A level well inside a sustained chord belongs to that chord before a double barline.
            if x + 3 * space < edge < nearest.x and not nearest.onset and not nearest.rest:
                held = [p for p in points if p.bar == nearest.bar - 1 and p.x < x and not p.rest
                        and not p.onset and p.length >= 3 and x - p.x <= nearest.x - x + space]
                if held:
                    return min(held, key=lambda p: p.voice)
            if x < edge <= x + 2.5 * space:
                before = [p for p in points if x - 6 * space <= p.x < edge and p.length >= 2]
                if not before:
                    continue
                # A new phrase can have its level just before the double barline.
                prev = max(before, key=lambda p: p.x)
                after = [p for p in points if p.bar == prev.bar + 1 and p.onset == 0 and not p.rest
                         and following < p.x <= 2 * x - prev.x + 0.5 * space]
                if any(p.voice == prev.voice for p in after):
                    points = after
                elif edge - x <= 2 * space:
                    points = before
                break
    if edges and any(abs(rx - x) <= 3 * space for rx in rests):
        local = [p for p in points if not any(min(p.x, x) < bx < max(p.x, x) for bx in edges)]
        if local:
            points = local
    if 'rows' in staff and symbol['mark'] in WORDS and 'box' in symbol:
        # A change centered on a barline starts with the new bar.
        left, _, right, _ = symbol['box']
        for edge in edges:
            if left < edge < right and abs(edge - x) <= 0.5 * space:
                following = [p for p in points if edge < p.x <= edge + 6 * space]
                if following:
                    points = following
                    break
    first = min(points, key=lambda p: (abs(p.x - x), p.voice, p.time))

    if 'rows' in staff and 'level_box' in symbol and not first.rest and first.onset > 0:
        # The first letter of a wide level can align with one note while the last letter extends past the next note.
        left, _, right, _ = symbol['level_box']
        if x + 0.25 * space <= first.x <= right:
            for lead in points:
                if (lead.bar == first.bar and not lead.rest and lead.voice == first.voice
                        and lead.onset + lead.length == first.onset and left <= lead.x <= left + space
                        and lead.x < x):
                    first = lead
                    break

    if 'rows' in staff and symbol['mark'] in WORDS and 'box' in symbol:
        # A complete word can start over a note and extend over the next beat.
        left, _, right, _ = symbol['box']
        lead = min(points, key=lambda p: (abs(p.x - left), p.voice))
        full_word = symbol.get('text', '').lower().strip('()[].') in ('crescendo', 'decrescendo', 'diminuendo')
        aligned = full_word and not lead.rest and abs(lead.x - left) <= space
        if (right - left >= 6 * space and lead.bar == first.bar
                and (aligned or (lead.onset == 0 and abs(lead.x - left) <= 1.5 * space))):
            first = lead
        # A word above a held upper note can extend over the second attack of the lower voice.
        if (first.voice == 2 and first.onset > 0 and lead.bar == first.bar and lead.onset == 0
                and not lead.rest and abs(lead.x - left) < space and symbol['y'] < staff['rows'][0]
                and any(p.bar == lead.bar and p.onset == 0 and p.voice == 1 and not p.rest
                        and abs(p.x - lead.x) <= 1.3 * space and p.length > first.onset for p in points)):
            first = lead
    if 'rows' not in staff and symbol['mark'] in WORDS and 'box' in symbol:
        # A prefix can place the first word over the downbeat and the abbreviation over the next note.
        left = symbol['box'][0]
        lead = min(points, key=lambda p: (abs(p.x - left), p.voice))
        gradual = symbol.get('text', '').lower().startswith('poco a poco ') and not lead.rest
        # A level can precede the first word above a pickup.
        limit = 3.25 if gradual and lead.bar == 0 and lead.length <= 1 else 1.5
        # Keep the attack under a short word after a sustained downbeat.
        covered = (lead.length > 1 and lead.x + space < left <= first.x <= symbol['box'][2]
                   and not first.rest and ' ' not in symbol.get('text', ''))
        if (not covered and (lead.bar == first.bar or gradual) and lead.onset == 0
                and abs(lead.x - left) <= limit * space
                and (' ' in symbol.get('text', '') or abs(first.x - x) > space
                     or (first.onset == 1 and first.length >= 2 and abs(left - lead.x) < space))):
            first = lead

    def column(point):
        # Simultaneous voices can have adjacent heads when their note lengths differ.
        return [p for p in points if p.time == point.time and abs(p.x - point.x) <= 1.3 * space]

    near_edge = any(abs(bx - x) <= 1.35 * space for bx in edges)
    if 'rows' not in staff and not near_edge and first.onset > 0:
        near_edge = any(x < edge <= x + 2.5 * space and edge - x < x - first.x for edge in edges)
    at_word = ('rows' not in staff and symbol['mark'] in WORDS and 'box' in symbol
               and x - first.x > 2 * space and any(x < edge < symbol['box'][2] for edge in edges))
    if ((symbol['mark'] in LEVELS and near_edge) or at_word) and first.x < x - 1.25 * space:
        # A level just above the barline can precede the next downbeat by several spaces.
        after = [p for p in points if p.bar == first.bar + 1 and p.onset == 0
                 and not p.rest and x < p.x <= x + 6 * space]
        if after and not any(p.bar == first.bar and p.onset > first.onset for p in points):
            first = min(after, key=lambda p: (p.voice, abs(p.x - x)))
    shared = column(first)
    scan = 'rows' in staff
    # A print can place simultaneous whole notes side by side.
    # A level above both heads belongs to the upper voice when both voices hold the same chord.
    if (scan and symbol['mark'] in LEVELS and symbol['y'] < staff['rows'][0] and first.voice == 2
            and not first.rest and not first.onset and first.length >= 4):
        chord = [p for p in points if p.bar == first.bar]
        if all(not p.rest and not p.onset and p.length == first.length for p in chord):
            for upper in chord:
                if (upper.voice == 1 and abs(upper.x - first.x) <= 3 * space
                        and min(first.x, upper.x) <= x <= max(first.x, upper.x)):
                    return upper
    # A level under the first moving quarter belongs to that line when the upper voice holds a whole note.
    if (scan and symbol['mark'] in LEVELS and symbol['y'] > staff['rows'][-1] and not first.onset
            and any(p.voice == 1 and not p.rest and p.length == 4 for p in shared)):
        lower = [p for p in points if p.bar == first.bar and p.voice == 2 and not p.rest]
        if (len(lower) == 4 and all(p.length == 1 for p in lower)
                and {p.onset for p in lower} == {0, 1, 2, 3}):
            start = min(lower, key=lambda p: p.onset)
            if abs(start.x - x) < 0.5 * space:
                return start
    # A dynamic nearest a sounding note belongs to that voice if the other voice rests.
    if not scan and symbol['mark'] in LEVELS and not first.rest:
        shared = [p for p in shared if not p.rest]
    passing = scan and x - first.x > space and len({p.voice for p in shared}) == 1
    between = not scan and x - first.x > (1.25 if first.length < 1 else 2) * space
    if symbol['mark'] in LEVELS and (passing or between):
        # A level above the first chord after a full bar of rests can clear an upward stem.
        if (between and not first.onset and first.bar and symbol['y'] < staff['lines'][0]
                and len({p.voice for p in shared}) > 1):
            previous = [p for p in points if p.bar == first.bar - 1]
            if previous and all(p.rest for p in previous):
                return min(shared, key=lambda p: p.voice)
        # Near the midpoint, prefer a shared entry after the preceding note.
        after = min((p for p in points if p.bar == first.bar and p.x > x), key=lambda p: p.x, default=None)
        if (after and after.x - x <= x - first.x + (0.25 if scan or first.length > 2 else 1.25) * space
                and (passing or after.onset == first.onset + first.length)):
            entry = column(after)
            if (len({p.voice for p in entry}) > 1 or (not scan and first.length == 2
                    and after.length == 1 and after.x - x <= x - first.x + 0.25 * space)):
                shared = entry
                if not scan and any(not p.rest for p in shared):
                    shared = [p for p in shared if not p.rest]
    return min(shared, key=lambda p: (p.voice, abs(p.x - x)))


def _at_barline(own: list[_Anchor], point: _Anchor, x: float, edges: list[float], space: float,
                clearance: float = 2) -> _Anchor:
    # A hairpin can start or stop just before a barline to clear the line or a time signature.
    if point.x + 0.5 * space < x and any(x - space <= edge <= x + clearance * space for edge in edges):
        following = min((p for p in own if p.x > point.x + 0.5 * space), key=lambda p: p.x, default=None)
        if (following and following.bar == point.bar + 1 and following.onset == 0
                and any(max(point.x, x - space) < edge < min(following.x, x + clearance * space) for edge in edges)):
            return following
    return point


def _chord_tip(points: list[_Anchor], note: _Anchor, x: float, space: float) -> bool:
    """A tip on a shared chord can precede a separate level on the next downbeat."""
    if note.rest or abs(x - note.x) > space:
        return False
    for p in points:
        if p.voice == note.voice or p.rest or p.bar != note.bar:
            continue
        if p.onset == note.onset and abs(p.x - note.x) < 0.35 * space:
            return True
        # The last quarter can end with a sustained whole note in the other voice.
        if p.onset == 0 and p.length == 4 and note.length == 1 and note.onset + note.length == p.length:
            return True
    return False


def _held_start(own: list[_Anchor], right: _Anchor, edges: list, x: float, space: float) -> _Anchor | None:
    """Estimate the beat when a wedge starts late in a sustained whole note."""
    if right.rest or right.onset or right.bar == 0:
        return None
    edge = max((e for e in edges if x + space < e < right.x), default=None)
    if edge is None:
        return None
    previous = [p for p in own if p.bar == right.bar - 1]
    if len(previous) != 1:
        return None
    held = previous[0]
    if held.rest or held.onset or held.length != 4 or x - held.x < 4 * space:
        return None
    # The next attack can lie several spaces beyond the barline.
    fraction = (x - held.x) / (edge - held.x)
    if 0.5 <= fraction < 1:
        return replace(held, onset=Fraction(min(3, round(4 * fraction))), x=x)
    return None


def _span(points: list[_Anchor], x: float, x2: float, space: float, staff: dict) -> tuple[_Anchor, _Anchor] | None:
    # A wedge can cross a barline. Both ends must stay in the same ABC voice.
    pairs = []
    for voice in sorted({p.voice for p in points}):
        own = [p for p in points if p.voice == voice]
        left = min(own, key=lambda p: abs(p.x - x))
        right = min(own, key=lambda p: abs(p.x - x2))
        distance = abs(left.x - x) + abs(right.x - x2)
        edges = staff.get('barlines', [])
        # A wedge over the final sustained note can extend from before the barline to the release.
        final = ('rows' not in staff and right.length >= 2 and right.onset == 0
                 and x2 - right.x > 3 * space and not any(p.time > right.time for p in own))
        start = _at_barline(own, left, x, edges, space, clearance=2.5 if final else 2)
        if (('rows' in staff and not _chord_tip(points, right, x2, space)) or x2 - right.x > 1.5 * space
                or (x2 - right.x > space and any(abs(x2 - edge) < 0.5 * space for edge in edges))):
            # A long hairpin can stop short of a dashed barline.
            if (right.bar > left.bar and x2 - right.x > 3 * space and any(
                    x2 < edge <= x2 + 3 * space for edge in staff.get('dashed_barlines', ()))):
                right = _at_barline(own, right, x2, edges, space, clearance=3)
            else:
                # A wedge that covers both chords can stop halfway to the barline.
                paired = ('rows' in staff and x <= left.x and left.bar == right.bar and left.length == right.length == 1
                          and right.onset == left.onset + 1 and x2 - right.x >= 1.5 * space
                          and all(_chord_tip(points, p, p.x, space) for p in (left, right)))
                right = _at_barline(own, right, x2, edges, space, clearance=2.5 if paired else 2)
                # A large meter change can move the downbeat far from the preceding barline.
                if 'rows' in staff and right.x + 0.5 * space < x2:
                    distant = _at_barline(own, right, x2, edges, space, clearance=2.5)
                    if distant.x - x2 > 8 * space:
                        right = distant
        # If the tip reaches the downbeat, keep the preceding attack near the other end.
        pickup = ('rows' not in staff and left.time == (0, 0) and left.length == 1
                  and abs(x2 - start.x) <= 1.5 * space
                  and (x - left.x <= space or (x - left.x <= 3 * space and abs(x2 - start.x) <= space
                                               and any(x < e < start.x - 3 * space for e in edges))))
        if ((pickup or ('rows' in staff and x - left.x <= 2 * space and abs(x2 - start.x) <= space))
                and start.time == right.time and start.bar == left.bar + 1
                and not left.rest and not start.rest and x2 - x > 2.5 * space):
            start = left
        # Keep a short wedge before the barline on the note that it covers.
        if start.x <= x2:
            left = start
        # A wedge over one held note ends at its release. The following note can be in another voice.
        # At the right margin, the end of the last note can be closer than its onset.
        single = left.time == right.time
        if single and 'rows' in staff and abs(x2 - right.x) < 1.5 * space:
            if held := _held_start(own, right, edges, x, space):
                left = held
                distance = abs(right.x - x2)
                single = False
        # A courtesy meter can extend the staff beyond the final barline.
        at_line = ('rows' in staff and edges and abs(x2 - edges[-1]) <= space and right.x < edges[-1])
        # A hairpin over the final quarter note can stop short of the right margin.
        clearance = 3 if 'rows' in staff and left.bar == right.bar and right.length == 1 else 1.5
        at_end = ((at_line or x2 >= staff['x1'] - clearance * space) and x2 > right.x + space
                  and not any(p.time > right.time for p in own))
        # A tip nearer the final shared quarter than the barline can mark the attack.
        if (at_end and 'rows' not in staff and edges and left.time < right.time and right.length == 1
                and x2 - right.x < edges[-1] - x2 and _chord_tip(points, right, right.x, space)):
            at_end = False
        if single or at_end:
            if single and (left.x > x2 + 3 * space or left.x < x - max(12 * space, x2 - x)):
                continue
            right = replace(right, onset=right.onset + right.length, x=x2)
        if left.time < right.time:
            pairs.append((distance, left, right))
    if pairs:
        distance, first, last = min(pairs, key=lambda pair: pair[0])
        # A second voice can enter a bar after a shared hairpin starts.
        # At the right margin, use the full bar duration in the starting voice.
        if ('rows' in staff and first.x > x + 3 * space and x2 >= staff['x1'] - 2.5 * space
                and x2 > max(p.x for p in points) + space):
            start = min(points, key=lambda p: (abs(p.x - x), p.voice))
            if start.bar < first.bar and abs(start.x - x) <= space:
                end = max(points, key=lambda p: (p.bar, p.onset + p.length))
                return start, replace(end, voice=start.voice, onset=end.onset + end.length, x=x2)
        # A shared column can contain a rest in one voice and a pitched note in another.
        # Prefer two pitched endpoints. For equal spans, prefer the first voice.
        # Scan positions can vary by half a space. Keep a real attack ahead of an estimated release.
        choices = []
        for score, start, end in pairs:
            if start.time != first.time or end.time != last.time:
                continue
            tolerance = (0.5 if 'rows' in staff and end in points else 0.35) * space
            # Two simultaneous whole notes can occupy adjacent columns.
            if ('rows' in staff and start.length == end.length == first.length == last.length == 4
                    and not (start.rest or end.rest or first.rest or last.rest)):
                tolerance = 1.8 * space
            if max(abs(start.x - first.x), abs(end.x - last.x)) <= tolerance or score <= distance + tolerance:
                choices.append((start, end))
        first, last = min(choices, key=lambda pair: (pair[0].rest or pair[1].rest, pair[0].voice))
        if 'rows' in staff:
            return _scan_span(first, last, points, x, x2, space, staff['x1'])
        return first, last
    return None


def _upper_vector_span(points: list[_Anchor], pair: tuple[_Anchor, _Anchor], x: float,
                       space: float) -> tuple[_Anchor, _Anchor]:
    # Before a shared downbeat, an upper wedge can start between a lower passing note and the next chord.
    first, last = pair
    if (first.voice == 2 and first.length == 1 and not first.rest and first.x + space < x
            and last.bar == first.bar + 1 and last.onset == 0 and not last.rest):
        upper = [p for p in points if p.voice == 1 and not p.rest]
        if (any(p.bar == first.bar and p.onset < first.onset < p.onset + p.length for p in upper)
                and any(p.time == last.time for p in upper)):
            for start in upper:
                if (start.bar == first.bar and start.onset == first.onset + first.length
                        and 0 < start.x - x <= 3 * space
                        and any(p.voice == 2 and not p.rest and p.time == start.time for p in points)):
                    return start, replace(last, voice=1)
    return pair


def _upper_span(points: list[_Anchor], pair: tuple[_Anchor, _Anchor], x: float, x2: float,
                space: float) -> tuple[_Anchor, _Anchor]:
    """Keep an upper hairpin with the sustained voice over moving eighth notes."""
    first, last = pair
    if first.voice != 1 and last.bar == first.bar + 1 and last.onset == 0:
        # A short hairpin can move to a shared quarter note after the initial voice selection.
        upper = [p for p in points if p.voice == 1 and not p.rest]
        if (first.length == 1 and any(p.time == first.time and abs(p.x - first.x) < space for p in upper)
                and any(p.time == last.time and abs(p.x - last.x) < space for p in upper)):
            return replace(first, voice=1), replace(last, voice=1)
    if first.voice != 2 or first.length != 0.5 or first.rest:
        return pair
    upper = [p for p in points if p.voice == 1 and not p.rest]
    if first.bar + 1 == last.bar and last.onset == 0:
        # The moving voice gives the start time inside a held note.
        if (any(p.bar == first.bar and p.onset < first.onset < p.onset + p.length
                and p.length >= 4 for p in upper)
                and any(p.time == last.time and abs(p.x - last.x) < space for p in upper)):
            return replace(first, voice=1), replace(last, voice=1)
    if first.bar != last.bar:
        return pair
    eighths = {p.onset for p in points if p.bar == first.bar and p.voice == 2 and p.length == 0.5 and not p.rest}
    for start in upper:
        if (start.bar != first.bar or start.length != 2 or abs(start.x - x) > 1.6 * space
                or not start.onset <= first.onset <= start.onset + 0.5):
            continue
        if not all(start.onset + Fraction(t, 2) in eighths for t in range(4)):
            continue
        for end in upper:
            if (end.bar == start.bar and end.onset == start.onset + start.length
                    and abs(end.x - x2) <= 2 * space and abs(end.onset - last.onset) <= 0.5):
                return start, end
    return pair


def _scan_span(first: _Anchor, last: _Anchor, points: list[_Anchor], x: float, x2: float,
               space: float, margin: float) -> tuple[_Anchor, _Anchor]:
    # The last beamed eighth can share a release with a quarter in the other voice.
    if (first.bar == last.bar and last in points and last.length == 0.5
            and margin - space <= x2 and last.x + 0.5 * space <= x2
            and not any(p.time > last.time for p in points)
            and any(p.bar == last.bar and p.voice != last.voice and p.length == 1 and not p.rest
                    and p.onset + p.length == last.onset + last.length for p in points)):
        last = replace(last, onset=last.onset + last.length, x=x2)
    # A wedge that spans most of a final dotted whole note ends at its release.
    if (first.bar < last.bar and last.length >= 6 and not last.rest and last in points
            and x2 - last.x > 6 * space and x2 - last.x >= 1.5 * (margin - x2)
            and not any(p.voice == last.voice and p.time > last.time for p in points)):
        last = replace(last, onset=last.onset + last.length, x=x2)
    # At the end of a system, the tip can be closer to the barline than to the last note.
    if (first.bar < last.bar and last.onset > 0 and x2 >= margin - 2.5 * space
            and x2 - last.x > 2.5 * space and not any(p.time > last.time for p in points)):
        last = replace(last, onset=last.onset + last.length, x=x2)
    # A wedge over two final quarters can stop short of the right barline.
    if (first.bar < last.bar and last in points and last.length == 1 and not last.rest
            and 0 <= margin - x2 <= 4 * space and x2 - last.x > max(margin - x2, 3 * space)
            and not any(p.time > last.time for p in points)
            and any(p.voice != last.voice and p.time == last.time and p.length == last.length
                    and not p.rest for p in points)):
        last = replace(last, onset=last.onset + last.length, x=x2)
    # A shared wedge can start to the right of a chord when one part holds the whole bar.
    if first.onset > 0 and first.x - x >= space and last.bar == first.bar + 1 and last.onset == 0:
        opening = [p for p in points if p.bar == first.bar and p.onset == 0 and not p.rest]
        length = max(p.onset + p.length for p in points if p.bar == first.bar)
        for p in opening:
            if (p.voice == first.voice and p.length == first.onset and 0 < x - p.x <= 3 * space
                    and any(q.voice != first.voice and abs(q.x - p.x) < space and q.length == length
                            for q in opening)):
                first = p
                break
    # A short wedge can cover only the last note although its start is near the preceding note.
    if x > first.x + 1.5 * space and not first.rest:
        covered = [p for p in points if p.voice == first.voice and not p.rest and x <= p.x < x2]
        if len(covered) == 1:
            note = covered[0]
            if (note.x - x <= x - first.x + 0.8 * space and x2 - note.x <= note.x - first.x
                    and first.bar == note.bar and note.onset == first.onset + first.length
                    and not any(p.voice == note.voice and p.bar == note.bar and p.onset > note.onset
                                for p in points)):
                first = note
                if last.time == first.time:
                    last = replace(first, onset=first.onset + first.length, x=x2)
    return first, last


def _slurred_fall(bars: list[dict], points: list[_Anchor], first: _Anchor, end: _Anchor,
                  symbol: dict, space: float, edges: list[float]) -> tuple[_Anchor, _Anchor]:
    """Distinguish a diminuendo over a slur from one after the slur."""
    x, tip = symbol['x'], symbol['x2']
    if first.rest or first.length != 1 or not any(tip < edge < tip + 1.5 * space for edge in edges):
        return first, end
    notes = [n for n in bars[first.bar]['notes'] if n.get('voice', 1) == first.voice]
    starts = {n['onset'] for n in notes if n.get('slur_start')}
    stops = {n['onset'] for n in notes if n.get('slur_stop')}
    if not starts or not stops:
        return first, end
    own = [p for p in points if p.voice == first.voice and p.bar == first.bar and not p.rest]
    last = max(own, key=lambda p: p.onset, default=first)
    if last.length != 1 or last.onset - 1 not in stops or not space < tip - last.x < 3 * space:
        return first, end
    if first.onset + 1 == last.onset and end.time == last.time and min(starts) < first.onset:
        # A short fall after the slur covers the final syllable up to the barline.
        downbeat = next((p for p in points if p.time == (last.bar + 1, 0) and p.x > tip), None)
        if downbeat is not None:
            return first, replace(downbeat, voice=first.voice)
    if end.time == (first.bar + 1, 0) and first.onset < last.onset - 1:
        # A slur can displace the opening. The next syllable follows the slur.
        for p in own:
            if (p.onset in starts and p.onset + p.length == first.onset and p.length == 1
                    and 0 < x - p.x < 3 * space and first.x - x > space):
                return p, last
    return first, end


def _phrase_tip(bars: list[dict], points: list[_Anchor], first: _Anchor, end: _Anchor,
                x: float, space: float) -> _Anchor:
    """Check the end of a tie or slur when the printed tip falls between two notes."""
    for p in points:
        if p.voice != first.voice or p.rest or not first.time < p.time < end.time or p.x >= x:
            continue
        notes = bars[p.bar]['notes']
        closing = [n for n in notes if n.get('voice', 1) == p.voice and n.get('onset') == p.onset]
        if (p.length == 4 and end.rest and end.bar == p.bar + 1 and x - p.x < 2.25 * space
                and any(n.get('tie_stop') for n in closing)):
            return p
        if (first.bar != p.bar or end.bar != p.bar or p.onset != first.onset + first.length
                or not any(n.get('slur_stop') for n in closing)
                or not any(n.get('slur_start') and n.get('voice', 1) == first.voice
                           and n.get('onset') == first.onset for n in notes)):
            continue
        if ((p.length == first.length == 1 and 0 < end.x - x and x - p.x < end.x - x + space)
                or (p.length == first.length == 2 and end not in points and x - p.x < 2.5 * space)):
            return p
    return end


def _scanned_choir_fall(i: int, symbol: dict, first: _Anchor, end: _Anchor, space: float,
                        staves: list[dict], anchors: dict[int, list[_Anchor]],
                        staff_bars: dict[int, list[dict]]) -> tuple[_Anchor, _Anchor]:
    """Check a diminuendo above the choir against shared attacks and slurs."""
    system = staves[i].get('system')
    if system is None or first.rest or end.rest:
        return first, end
    peers = [k for k in anchors if k != i and staves[k].get('system') == system]
    if not peers:
        return first, end
    own = [p for p in anchors[i] if p.bar == first.bar and p.voice == first.voice and not p.rest]
    x, tip = symbol['x'], symbol['x2']
    # Between two eighths, favor the new syllable when other parts rejoin the upper part there.
    if first.length == 0.5 and x - first.x >= 0.5 * space:
        for p in own:
            if (p.onset == first.onset + first.length and p.length == 0.5 and p.time < end.time
                    and 0 < p.x - x <= x - first.x + 0.5 * space):
                parts = {k for k in peers for q in anchors[k]
                         if q.time == p.time and q.length == p.length and not q.rest and abs(q.x - p.x) < space
                         and any(a.bar == p.bar and a.voice == q.voice and not a.rest and a.length == 1
                                 and a.onset + a.length == p.onset for a in anchors[k])}
                if len(parts) >= 2:
                    first = p
                    break
    # A shared slur can end on either side of the tip between an eighth and a quarter.
    if first.bar == end.bar and end.length == 0.5 and abs(end.x - tip) >= 0.5 * space:
        for p in own:
            if (p.length != 1 or p.time <= first.time or (p.x - tip) * (end.x - tip) >= 0
                    or abs(p.x - tip) > min(2.5 * space, 3 * abs(end.x - tip))
                    or (p.onset + p.length != end.onset and end.onset + end.length != p.onset)):
                continue
            stops = {k for k in [i, *peers] if p.bar < len(staff_bars[k])
                     for n in staff_bars[k][p.bar]['notes']
                     if n.get('slur_stop') and n['onset'] == p.onset and abs(n.get('x', 0) - p.x) < space}
            if len(stops) >= 2:
                return first, p
    # The lower parts can hold through an upper attack, then move together before the barline.
    if end.time == (first.bar + 1, 0) and end.x - tip > 2 * space:
        attacks = {}
        for k in peers:
            for q in anchors[k]:
                if q.rest or q.bar != first.bar or abs(q.x - tip) > space or q.onset <= first.onset:
                    continue
                if any(p.x < tip and p.onset < q.onset < p.onset + p.length and a.onset < p.onset
                       and not a.rest and a.bar == q.bar and a.voice == q.voice and a.onset + a.length == q.onset
                       for p in own for a in anchors[k]):
                    attacks.setdefault(q.onset, set()).add(k)
        times = [t for t, parts in attacks.items() if len(parts) >= 2]
        if len(times) == 1:
            return first, replace(first, onset=times[0], length=Fraction(0), x=tip)
    return first, end


def _after_fortissimo(symbol: dict, first: _Anchor, last: _Anchor, side: str, space: float,
                      levels: list, points: list[_Anchor]) -> tuple[_Anchor, _Anchor]:
    """A wide fortissimo on the downbeat can push a diminuendo over the next note."""
    for level, attack, placement in levels:
        if (placement != side or level['mark'] not in ('ff', 'fff') or attack.rest or attack.onset != 0
                or attack.bar != first.bar or first.onset <= 0 or not 0 < symbol['x'] - level['x'] <= 5.5 * space
                or abs(level['x'] - attack.x) > space or abs(level['y'] - symbol['y']) > space):
            continue
        if (attack.voice == first.voice and attack.length == first.onset
                and attack.length >= 1.5 and symbol['x'] < first.x):
            return attack, last
        # Two printed levels can bracket a moving second voice.
        if (attack.voice == 1 and first.voice == 2 and attack.length >= 2 and first.onset <= 0.5
                and last.bar > first.bar and any(
                    m['mark'] in ('p', 'pp', 'ppp') and pos == side and event.voice == 1
                    and last.time < event.time and 0 < m['x'] - symbol['x2'] < 6 * space
                    for m, event, pos in levels)):
            # A taper under a run of eighths can start exactly on the second lower note.
            if (side == 'below' and abs(symbol['x'] - first.x) < 0.5 * space and any(
                    not p.rest and p.voice == first.voice and p.time == attack.time
                    and p.length == first.length == first.onset for p in points)):
                return replace(first, voice=attack.voice), replace(last, voice=attack.voice)
            return attack, replace(last, voice=attack.voice)
    return first, last


def _vector_end(symbol: dict, first: _Anchor, last: _Anchor, side: str, space: float,
                levels: list, points: list[_Anchor], staff: dict) -> _Anchor | None:
    """Check for a printed attack or release before extending a wedge to a later level."""
    x = symbol['x2']
    delta = (x - last.x) / space
    shared = any(p.voice != last.voice and p.time == last.time and not p.rest for p in points)
    # A level on the opposite side can end a long wedge over the only chord in a measure.
    if first.bar + 1 < last.bar and not last.onset and not last.rest and x < last.x:
        for level, event, placement in levels:
            if (placement != side and event.bar + 1 == last.bar and event.voice == first.voice
                    and not event.onset and not event.rest and event.length >= 2
                    and abs(level['x'] - x) < 1.5 * space and event.x < min(x, level['x'])
                    and any(max(x, level['x']) + space < edge < last.x for edge in staff.get('barlines', ()))
                    and all(not p.rest and p.time == event.time and p.length == event.length
                            for p in points if p.bar == event.bar)
                    and not any(other.time == last.time for _, other, _ in levels)):
                return event
    # A level between a note and its rest marks the release.
    if not last.rest and delta > 1:
        for level, event, placement in levels:
            if (placement == side and event.rest and event.voice == first.voice and event.bar == last.bar
                    and event.onset == last.onset + last.length and x < level['x'] < event.x
                    and level['x'] - x < space):
                return event
    # An upper wedge can start on a lower attack and end on an upper attack across a barline.
    if (side == 'above' and first.voice == 2 and first.bar < last.bar
            and any(p.voice == 1 and p.bar == first.bar and not p.rest
                    and p.onset < first.onset < p.onset + p.length for p in points)):
        for p in points:
            if (p.voice == 1 and p.bar == last.bar and not p.rest and abs(p.x - x) <= 1.5 * space
                    and abs(p.x - x) < abs(last.x - x) and any(
                        q.voice == first.voice and q.bar == p.bar and not q.rest
                        and q.onset < p.onset < q.onset + q.length for q in points)):
                return replace(p, voice=first.voice)
    # A double barline can mark the release of a final half or dotted half.
    if (last in points and not last.rest and 2 <= last.length <= 3 and delta > 3
            and x >= staff['x1'] - 3 * space and not any(p.time > last.time for p in points)
            and sum(0 <= e - x <= 3 * space for e in staff.get('barlines', ())) >= 2):
        return replace(last, onset=last.onset + last.length, x=x, length=Fraction(0))
    # A new stem direction can hide the downbeat from the current voice.
    if delta > 2 and not last.rest:
        beat = _at_barline(points, last, x, staff.get('barlines', ()), space, clearance=2.5)
        if (beat != last and not beat.rest and (first.bar < last.bar
                or not any(p.time == beat.time and p.voice == first.voice for p in points))):
            return replace(beat, voice=first.voice)
    # A later level can start a separate phrase after the final attack of a long wedge.
    if first.bar < last.bar and last.onset and not last.rest and abs(delta) <= 1.5:
        if last.length >= 2 or (last.length == 0.5 and any(
                placement == side and event.bar == last.bar + 1 and 4 * space < level['x'] - x <= 10 * space
                for level, event, placement in levels)):
            return last
    if first.bar == last.bar:
        # Two heads on one stem can mark the tip before a separate level on the next downbeat.
        if not last.rest and abs(delta) <= 0.35 and points.count(last) > 1:
            return last
        # In a single melody an isolated down stem can fall between two up stems.
        # Keep the upper wedge on that melody when it reaches the next barline.
        if (side == 'above' and first.voice == 2 and not first.rest and not last.rest
                and abs(first.x - symbol['x']) < space and last.x + space < x):
            upper = [p for p in points if p.bar == first.bar and p.voice == 1 and not p.rest]
            if (any(p.onset + p.length == first.onset for p in upper)
                    and any(p.onset == first.onset + first.length for p in upper)
                    and not any(p.onset <= first.onset < p.onset + p.length for p in upper)):
                beat = _at_barline(points, last, x, staff.get('barlines', ()), space, clearance=1)
                if beat.bar == last.bar + 1 and not beat.rest:
                    return replace(beat, voice=1)
        # At the margin a wedge can cover the full final note.
        if (last.length <= 1 and x >= staff['x1'] - 2 * space and delta > 3 * last.length
                and not any(p.time > last.time for p in points)):
            return replace(last, onset=last.onset + last.length, x=x, length=Fraction(0))
        # The last quarter over a sustained chord can end a taper before a separate downbeat.
        if (side == 'above' and symbol['mark'] == 'diminuendo' and last.length == 1 and x > last.x
                and not shared and _chord_tip(points, last, last.x, space)
                and any(x - last.x < edge - x and edge < level['x']
                        for level, event, placement in levels if placement == side and event.time == (last.bar + 1, 0)
                        for edge in staff.get('barlines', ()))):
            return last
        # The level on the next syllable can be separate from the wedge over two quarters.
        if first.length == last.length == 1 and last.onset == first.onset + 1:
            if shared and 0 <= delta <= 2:
                return last
            if abs(delta) < 1.5 and any(
                    level['x'] - x >= 5 * space and event.bar == last.bar + 1 and event.onset == 0
                    for level, event, placement in levels if placement == side):
                return last
        # The next level can sit between the tip and the next attack.
        if (symbol['mark'] == 'crescendo' and shared and last.length == 1 and 0 < delta < 3
                and any(placement == side and event.bar == last.bar and event.onset == last.onset + 1
                        and 0 < level['x'] - x < event.x - x and event.x - x > x - last.x
                        for level, event, placement in levels)):
            return last
        if last.length == 2 and delta > 4:
            downbeat = _at_barline([p for p in points if p.voice == first.voice], last, x,
                                    staff.get('barlines', ()), space, clearance=3)
            if not downbeat.rest and 0 < downbeat.x - x <= x - last.x + 0.5 * space:
                return downbeat
    if first.bar < last.bar and shared and 0 < delta <= 3 and last.length >= 2:
        return last
    if first.bar + 1 == last.bar and x < last.x:
        # An upper whole note can cover a dotted half and a quarter in the lower part.
        if (side == 'above' and first.voice == 2 and first.length == 3 and not last.onset
                and any(p.voice == 1 and p.time == first.time and p.length == 4 and not p.rest for p in points)
                and any(0 < edge - x <= 2 * space for edge in staff.get('barlines', ()))):
            return replace(last, voice=1)
        for p in points:
            if p.voice != first.voice or p.rest:
                continue
            # Near the midpoint between attacks, prefer the downbeat.
            if (p.bar == last.bar and not p.onset and p.length == last.onset
                    and 0 < x - p.x <= last.x - x + 0.25 * space):
                return p
            # A pair of half notes can move above a held whole note before a new phrase.
            if (not first.onset and first.length == p.length == 2 and p.time == (first.bar, 2)
                    and not last.onset and 0 < x - p.x < min(2.5 * space, last.x - x)
                    and any(x + space < edge < last.x for edge in staff.get('barlines', ()))
                    and any(q.voice != first.voice and q.time == first.time and q.length == 4
                            and not q.rest for q in points)):
                return p
            # A short crescendo can cover two eighths before a separate downbeat.
            if (symbol['mark'] == 'crescendo' and not last.onset and p.bar == first.bar
                    and abs(first.x - symbol['x']) < space
                    and first.length == p.length == 0.5 and p.onset == first.onset + first.length
                    and 0 < x - p.x < last.x - x):
                return p
            # A wedge over a dotted rhythm can end on its last quarter before the barline.
            if (last.onset == 0 and last.x - x > 3 * space and p.bar == first.bar
                    and p.onset > first.onset and p.length == 1 and 0 < x - p.x < 2 * space
                    and first.length in (0.5, 3) and not any(
                            placement == side and event.time == last.time and 0 < level['x'] - x <= 3 * space
                            for level, event, placement in levels)):
                return p
    return None


def _target_level(symbol: dict, first: _Anchor, last: _Anchor, side: str, space: float,
                  levels: list, points: list[_Anchor], staff: dict) -> _Anchor:
    """End a hairpin at the level printed just beyond its tip, including across a barline."""
    x = symbol['x2']
    if first.bar == last.bar and _chord_tip(points, last, x, space):
        return last
    if 'rows' not in staff:
        if tip := _vector_end(symbol, first, last, side, space, levels, points, staff):
            return tip
    # A lower eighth note can mark the exact tip during a sustained upper note.
    if ('rows' not in staff and side == 'above' and first.voice == 2 and first.bar == last.bar
            and not first.rest and not last.rest and last.length == 0.5 and abs(x - last.x) <= 0.5 * space
            and any(p.voice == 1 and not p.rest and p.time == first.time for p in points)
            and any(p.voice == 1 and not p.rest and p.bar == last.bar
                    and p.onset < last.onset < p.onset + p.length for p in points)):
        return replace(last, voice=1)
    # When both voices have a head at the printed tip, a later level can be a separate entry.
    if 'rows' not in staff and abs(x - last.x) <= 1.5 * space and len({
            p.voice for p in points if p.time == last.time and abs(p.x - last.x) <= space}) > 1:
        return last
    # A tip at the first note across a barline can precede a separate level on the second note.
    if first.bar < last.bar and last.onset == 0 and (last.length < 1 or x <= last.x + 0.5 * space):
        return last
    # A level after a long downbeat can start the next phrase.
    if ('rows' in staff and symbol['mark'] == 'diminuendo' and first.bar < last.bar
            and not last.rest and last.onset == 0 and last.length == 2 and 0 < x - last.x < 2.5 * space
            and any(not event.rest and event.bar == last.bar and event.voice == first.voice and event.onset == last.length
                    and placement == side and 3.5 * space < level['x'] - x <= 6 * space
                    and abs(level['y'] - symbol['y']) <= 2 * space for level, event, placement in levels)):
        return last
    if 'rows' in staff and last.x > x + 0.5 * space:
        # A tip just before a level can be nearer the next note than the held note.
        for level, event, placement in levels:
            if (placement == side and first.voice == event.voice and first.time < event.time
                    and last.bar == event.bar and x < level['x'] <= x + 3.5 * space
                    and abs(event.x - level['x']) <= space and abs(symbol['y'] - level['y']) <= 2 * space
                    and not any(p.voice == event.voice and last.time < p.time < event.time for p in points)):
                return event
    if last.x > x + space or (first.bar == last.bar and last.onset < first.onset + first.length):
        return last
    for level, event, placement in levels:
        # A forte on the next word need not extend a diminuendo past the last half note.
        if ('rows' in staff and symbol['mark'] == 'diminuendo' and level['mark'] in ('f', 'ff', 'fff')
                and first.bar < last.bar and last.length == 2 and abs(last.x - x) <= space
                and event.bar == last.bar + 1 and level['x'] - x > 4 * space):
            continue
        # A barline can separate the tip from a level on the next downbeat.
        if (side == placement and x < level['x'] <= x + 10 * space and last.x <= x + 0.5 * space
                and abs(level['y'] - symbol['y']) <= 2.25 * space and event.x <= x + 10 * space
                and event.bar == last.bar + 1 and event.onset == 0
                and not any(last.time < p.time < event.time for p in points)
                and any(p.voice == event.voice and p.time == first.time
                        and abs(p.x - first.x) <= space for p in points)):
            return event
        # A tip on an eighth note can precede a separate level on the next beat.
        if ('rows' in staff and first.bar == last.bar == event.bar and last.length <= 0.5
                and abs(last.x - x) < 0.5 * space and event.x > x + 3 * space):
            continue
        if (side != placement or not x < level['x'] <= x + 6 * space
                or abs(level['y'] - symbol['y']) > 2 * space or event.voice != first.voice
                or event.time <= last.time or event.x > x + 8 * space):
            continue
        if not any(p.voice == first.voice and last.time < p.time < event.time for p in points):
            return event
    return last


def _choir_level(i: int, symbol: dict, first: _Anchor, space: float, events: list,
                 staves: list[dict], anchors: dict[int, list[_Anchor]]) -> _Anchor | None:
    """Use two moving parts to locate a common level within a held chord."""
    system = staves[i]['system']
    repeated = {k: (m['x'], other) for k, m, other, _, _, _ in events
                if staves[k].get('system') == system and m['mark'] == symbol['mark']
                and abs(m['x'] - symbol['x']) <= 2 * space}
    # A solo entrance can align with an attack on the lower piano staff and a release on the upper staff.
    if (len(repeated) == 2 and staves[i].get('number', 0) >= 4 and symbol['y'] > staves[i]['rows'][-1]
            and i + 1 in anchors and staves[i + 1].get('system') == system
            and (i + 2 == len(staves) or staves[i + 2].get('system') != system)
            and symbol['x'] - first.x > 2 * space):
        for p in anchors[i + 1]:
            if (p.rest or p.bar != first.bar or not first.onset < p.onset < first.onset + first.length
                    or abs(p.x - symbol['x']) > space or not any(
                        k < i and not q.rest and q.time == p.time for k, (_, q) in repeated.items())):
                continue
            for q in anchors[i]:
                if q.bar == p.bar and q.voice == 1 and not q.rest and q.onset + q.length == p.onset:
                    return replace(q, onset=p.onset, x=p.x, length=Fraction(0))
    # One level above a choir can apply to two moving parts below a held whole note.
    if (len(repeated) == 1 and first.length == 4 and first.onset == 0
            and staves[i].get('number') == 0 and symbol['y'] < staves[i]['rows'][0]
            and symbol['x'] > first.x + 2 * space):
        matches = {}
        for k, points in anchors.items():
            if k <= i or staves[k].get('system') != system:
                continue
            for p in points:
                if (p.bar == first.bar and not p.rest and 0 < p.onset < first.length
                        and abs(p.x - symbol['x']) < space and p.onset + p.length == first.length):
                    matches.setdefault(p.onset, set()).add(k)
        if len(matches) == 1:
            onset, parts = next(iter(matches.items()))
            if len(parts) >= 2:
                return replace(first, onset=onset, x=symbol['x'], length=first.length - onset)
    if len(repeated) < 3:
        return None
    # A level halfway between two notes can align with a shared attack in the other parts.
    if len(repeated) >= 4:
        for point in anchors[i]:
            if (point.bar != first.bar or point.rest or point.voice != first.voice
                    or point.onset != first.onset + first.length
                    or not first.x < symbol['x'] < point.x
                    or point.x - symbol['x'] > symbol['x'] - first.x + 0.35 * space):
                continue
            if sum(k != i and not q.rest and q.time == point.time for k, (_, q) in repeated.items()) >= 3:
                return point
    # A level between two attacks can apply to the held downbeat in all parts.
    if first.onset >= 2 and first.x > symbol['x'] + 2 * space:
        for point in anchors[i]:
            if (point.bar == first.bar and point.onset == 0 and point.voice == first.voice
                    and not point.rest and point.length == first.onset
                    and 0 < symbol['x'] - point.x < first.x - symbol['x'] + 1.5 * space):
                parts = {k for k, (_, other) in repeated.items() if k != i and not other.rest
                         and other.time == point.time and other.length == point.length}
                if len(parts) >= 2:
                    return point
    center = median(x for x, _ in repeated.values())
    columns = {}
    for k, points in anchors.items():
        if staves[k].get('system') == system:
            for p in points:
                if p.bar == first.bar and not p.rest and abs(p.x - center) <= space:
                    columns.setdefault(p.onset, set()).add(k)
    confirmed = [t for t, parts in columns.items() if len(parts) >= 2]
    if len(confirmed) != 1:
        return None
    onset = confirmed[0]
    # Three repeated levels need a moving part that also carries the level.
    if len(repeated) == 3 and columns[onset].isdisjoint(repeated):
        return None
    for p in anchors[i]:
        if (p.bar == first.bar and p.voice == first.voice and not p.rest
                and p.onset < onset < p.onset + p.length and p.x + space < symbol['x']):
            return replace(p, onset=onset, x=symbol['x'], length=p.onset + p.length - onset)
    return None


def _parallel_levels(events: list, wedges: dict, staves: list[dict]) -> None:
    """Align levels with nearby wedges and parallel diminuendos."""
    targets = []
    for j, (i, symbol, first, _, side, space) in enumerate(events):
        if 'rows' not in staves[i] or 'system' not in staves[i]:
            continue
        # A level between two notes can mark the peak before a diminuendo.
        group = wedges.get(i, ())
        if symbol['mark'] in LEVELS and not first.rest and first.x > symbol['x'] + space:
            for (rise, _, peak, rise_side, _), (fall, start, _, fall_side, _) in zip(group, group[1:]):
                held = first.length > 1 and start.time == first.time
                quarters = (first.length == peak.length == 1 and start.bar == first.bar
                            and start.onset == first.onset + first.length and start.voice == first.voice)
                if (rise['mark'] == 'crescendo' and fall['mark'] == 'diminuendo' and rise_side == fall_side == side
                        and peak.bar == first.bar and peak.onset + peak.length == first.onset and not peak.rest
                        and peak.voice == first.voice and (held or quarters)
                        and rise['x2'] <= peak.x < symbol['x'] < fall['x'] and abs(fall['x'] - start.x) < space
                        and abs(first.x + peak.x - 2 * symbol['x']) < 1.1 * space):
                    events[j] = i, symbol, peak, None, side, space
                    break
        if symbol['mark'] not in ('p', 'pp', 'mp') or events[j][2] is not first:
            continue
        for wedge, start, end, placement, _ in wedges.get(i, ()):
            if (wedge['mark'] == 'diminuendo' and placement == side and start.bar < end.bar == first.bar
                    and end.onset == 0 and not end.rest and first.voice == end.voice
                    and 0 < symbol['x'] - wedge['x2'] <= 2 * space and abs(wedge['x2'] - end.x) <= space):
                targets.append((j, i, symbol, first, end, space))
    for j, i, symbol, first, end, space in targets:
        if first.onset == 0 or first.onset != end.length:
            continue
        if any(k != i and staves[k]['system'] == staves[i]['system'] and level['mark'] == symbol['mark']
               and attack.time == end.time and abs(level['x'] - symbol['x']) < 1.5 * space
               for _, k, level, attack, _, _ in targets):
            events[j] = i, symbol, end, None, events[j][4], space


def _opening_tips(events: list, staves: list[dict]) -> set[int]:
    """Identify a diminuendo that ends on the first chord of the page."""
    tips = {}
    for j, (i, wedge, start, _, side, space) in enumerate(events):
        if (wedge['mark'] != 'diminuendo' or 'rows' not in staves[i] or staves[i].get('system') != 0
                or start.time != (0, 0) or start.rest or start.length < 2
                or not wedge['x'] < start.x <= wedge['x2'] <= start.x + space
                or wedge['x2'] - wedge['x'] > 4 * space):
            continue
        for k, level, point, _, position, _ in events:
            if (k == i and side == position and level['mark'] in ('p', 'pp', 'ppp', 'mp')
                    and point.time == start.time and point.voice == start.voice
                    and 0 < level['x'] - wedge['x2'] < 4 * space and abs(level['y'] - wedge['y']) < space):
                tips[j] = i, wedge['x2'], space, level['mark']
                break
    # A second choir part must show the same tip and level.
    return {j for j, (i, x, space, level) in tips.items() if any(
        k != i and other == level and abs(tip - x) < space for k, tip, _, other in tips.values())}


def _choir_piano_wedges(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]],
                        bars: dict[int, list[dict]]) -> None:
    """Use the choir and the lower piano staff to check a displaced piano wedge."""
    for j, (i, wedge, first, end, side, space) in enumerate(events):
        system = staves[i].get('system')
        if (system is None or 'rows' not in staves[i] or i + 1 not in anchors
                or staves[i + 1].get('system') != system or side != 'below'
                or wedge['mark'] != 'diminuendo' or first.rest or end.rest):
            continue
        # A box under the first chord can move the opening past the first short note.
        if first.bar == end.bar and 0 < first.onset == first.length <= Fraction(1, 2):
            chord = [p for p in anchors[i] if not p.rest and p.voice == first.voice and p.bar == first.bar
                     and p.onset == 0 and p.length == first.onset and 0 < wedge['x'] - p.x < 7 * space]
            if (len(chord) < 2 or not any(p.time == chord[0].time and p.length == end.onset and not p.rest
                                         for p in anchors[i + 1])):
                continue
            voices = {k for k, other, start, stop, _, gap in events
                      if k < i and staves[k].get('system') == system and other['mark'] == wedge['mark']
                      and start.time == chord[0].time and stop.time == end.time and not start.rest
                      and abs(other['x'] - chord[0].x) < 2 * gap and abs(other['x2'] - wedge['x2']) < 2 * gap}
            if len(voices) >= 3:
                events[j] = i, wedge, chord[0], end, side, space
        # A tip between two tied chords can lead to a shared level in the choir.
        elif first.bar < end.bar and end.x < wedge['x2']:
            target = next((p for p in anchors[i] if p.bar == end.bar and p.onset == end.onset + end.length
                           and p.voice == first.voice and not p.rest and 0 < p.x - wedge['x2'] < 4 * space), None)
            if not target or end.bar >= len(bars[i + 1]):
                continue
            if not all(any(n.get('tie_stop') and n['onset'] == target.onset
                           and 'x' in n and abs(n['x'] - target.x) < space
                           for n in bars[k][end.bar]['notes']) for k in (i, i + 1)):
                continue
            levels = {}
            for k, level, point, _, _, gap in events:
                if (k < i and staves[k].get('system') == system and level['mark'] in ('p', 'pp', 'ppp')
                        and point.time == target.time and not point.rest and abs(level['x'] - target.x) < 2 * gap):
                    levels.setdefault(level['mark'], set()).add(k)
            if any(len(voices) >= 2 for voices in levels.values()):
                events[j] = i, wedge, first, target, side, space


def _before_tie(events: list, staves: list[dict], staff_bars: dict[int, list[dict]]) -> None:
    """A wedge before a tied continuation can end at the start of a new system."""
    for j, (i, wedge, first, _, side, space) in enumerate(events):
        staff = staves[i]
        if (wedge['mark'] != 'diminuendo' or first.time != (0, 0) or first.rest or 'rows' not in staff
                or staff.get('number') is None or not staff.get('system')
                or not 0 < first.x - wedge['x2'] < 2 * space):
            continue
        if not any(k == i and position == side and m['mark'] in LEVELS and point.time == first.time
                   and point.voice == first.voice and abs(m['x'] - first.x) < space
                   and abs(m['y'] - wedge['y']) < space for k, m, point, _, position, _ in events):
            continue
        pitches = {n['midi'] for n in staff_bars[i][0]['notes'] if n.get('tie_stop') and 'midi' in n
                   and n['onset'] == 0 and n.get('voice', 1) == first.voice}
        if not pitches:
            continue
        k = next((k for k in range(i - 1, -1, -1) if staves[k].get('number') == staff['number']), None)
        if k is None or staves[k].get('system') != staff['system'] - 1 or not staff_bars.get(k):
            continue
        end = _end(staff_bars[k])
        if end is None:
            continue
        for note in staff_bars[k][end.bar]['notes']:
            if (note.get('tie_start') and note.get('midi') in pitches and note.get('voice', 1) == first.voice
                    and note['onset'] + note['length'] == end.onset and note['length'] > 0):
                start = replace(end, onset=note['onset'], voice=first.voice, length=note['length'])
                events[j] = k, wedge, start, replace(end, voice=first.voice), side, space
                break


def _choir_targets(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """Use a repeated choir level to check a short wedge on the same beat."""
    levels = {}
    for i, symbol, note, end, _, space in events:
        if (symbol['mark'] in LEVELS and 'rows' in staves[i] and 'system' in staves[i]
                and not note.rest and abs(symbol['x'] - note.x) <= 1.5 * space):
            key = staves[i]['system'], symbol['mark'], note.time
            levels.setdefault(key, {})[i] = (symbol, note)
    original = tuple(events)
    for (system, _, time), group in levels.items():
        if len(group) < 3:
            continue
        center = median(level['x'] for level, _ in group.values())
        # A short tip can stop before the shared attack to leave room for a level or a slur.
        for j, (i, wedge, start, end, side, space) in enumerate(original):
            if (end is None or staves[i].get('system') != system or end.time >= time
                    or end.rest or center <= wedge['x2']):
                continue
            # A meter change can leave a wide gap before the same level in several parts.
            across = (time == (end.bar + 1, 0) and i in group and wedge['mark'] == 'crescendo'
                      and end.length == 0.5 and not any(
                          p.voice == end.voice and p.bar == end.bar and p.onset > end.onset + end.length
                          for p in anchors[i]) and any(
                          p.voice == end.voice and p.bar == end.bar and p.onset == end.onset + end.length
                          and p.length == end.length and not p.rest and 0 < p.x - wedge['x2'] < 3 * space
                          for p in anchors[i]))
            if not across and (end.bar != time[0] or center - wedge['x2'] > 6 * space):
                continue
            if across or (time[1] == end.onset + end.length and end.length == 1):
                peers = {k for k, other, a, z, _, _ in original if k in group and z is not None and k != i
                         and other['mark'] == wedge['mark'] and a.time == start.time and z.time == time
                         and abs(other['x'] - wedge['x']) <= 3 * space
                         and abs(other['x2'] - wedge['x2']) <= 5 * space}
                if len(peers) < 3:
                    continue
                target = next((p for p in anchors[i] if p.voice == start.voice and p.time == time
                               and not p.rest and abs(p.x - center) <= 1.5 * space), None)
            elif (side == 'below' and i + 1 in group and end.onset < time[1] < end.onset + end.length
                  and staves[i].get('number', 0) >= 4):
                # A level between the piano staves can align with an attack in the lower staff.
                level, lower = group[i + 1]
                if (abs(level['y'] - wedge['y']) > space or abs(lower.x - center) > space
                        or not any(k < i and k in group and z is not None and z.time == time and a.time == start.time
                                   and other['mark'] == wedge['mark'] and abs(other['x2'] - wedge['x2']) < 2 * space
                                   for k, other, a, z, _, _ in original)):
                    continue
                target = replace(end, onset=time[1], x=lower.x, length=Fraction(0))
            else:
                continue
            if target is not None:
                events[j] = i, wedge, start, target, side, space


def _levels_before_rest(events: list, staves: list[dict]) -> None:
    """Keep paired levels at the ends of parallel diminuendos before a rest."""
    candidates = []
    for j, (i, level, point, _, side, space) in enumerate(events):
        if ('rows' in staves[i] or 'system' not in staves[i] or level['mark'] not in LEVELS
                or level.get('repeat') or side != 'above' or not (point.rest or point.voice == 2)):
            continue
        for k, wedge, _, end, position, _ in events:
            if (k == i and wedge['mark'] == 'diminuendo' and position == side and not end.rest
                    and end.bar == point.bar and end.onset + end.length == point.onset
                    and abs(end.x - wedge['x2']) <= space and wedge['x2'] < level['x'] < point.x):
                candidates.append((j, i, level, point, end, space))
    for j, i, level, point, end, space in candidates:
        if any(k != i and staves[k]['system'] == staves[i]['system'] and (point.rest or near.rest)
               and near.time == point.time and target.time == end.time and other['mark'] == level['mark']
               and abs(level['x'] - other['x']) <= space for _, k, other, near, target, _ in candidates):
            events[j] = i, level, end, None, 'above', space


def _cadence_levels(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """Keep the level at the end of a diminuendo before a double barline."""
    for j, (i, level, point, _, side, space) in enumerate(events):
        if ('rows' in staves[i] or level['mark'] not in LEVELS or point.onset or point.rest
                or level.get('repeat')):
            continue
        x = level['x']
        edges = [e for e in staves[i].get('barlines', ()) if x < e < point.x]
        # A vector printer can draw each stroke of a double barline several times.
        if (sum(b - a > 0.2 * space for a, b in zip(edges, edges[1:])) != 1
                or edges[-1] - edges[0] >= space):
            continue
        for k, wedge, _, end, position, _ in events:
            if (k == i and side == position and wedge['mark'] == 'diminuendo'
                    and abs(level['y'] - wedge['y']) <= space and 0 < x - wedge['x2'] < 5 * space
                    and end.time == (point.bar - 1, 0) and not end.rest and end.length >= 3
                    and end.x <= wedge['x2'] and not any(p.bar == end.bar and p.onset for p in anchors[i])):
                # The moving voice can finish the wedge on a shared chord.
                target = next((p for p in anchors[i] if p.time == end.time and not p.rest
                               and p.voice == point.voice and p.length == end.length), None)
                if target is not None:
                    events[j] = i, level, target, None, side, space
                    break


def _section_release(symbol: dict, first: _Anchor, end: _Anchor, space: float,
                     staff: dict, points: list[_Anchor]) -> _Anchor:
    """Close a diminuendo on a held chord before a double barline."""
    if end.onset or end.bar <= first.bar or end.rest:
        return end
    tip = symbol['x2']
    edges = sorted(e for e in staff.get('barlines', ()) if tip < e < end.x)
    if not edges or not .2 * space < edges[-1] - edges[0] < space:
        return end
    held = [p for p in points if p.bar == end.bar - 1]
    if (not held or any(p.rest or p.onset or p.x >= tip for p in held)
            or len({p.length for p in held}) != 1):
        return end
    # The next section can start with a separate level on the other side of the double barline.
    return replace(end, bar=end.bar - 1, onset=held[0].length, length=Fraction(0), x=tip)


def _lower_wedge(symbol: dict, first: _Anchor, side: str, points: list[_Anchor], group: list) -> bool:
    """A second wedge below a separate upper wedge identifies the lower voice."""
    return (side == 'below'
            and any(p.voice == 2 and not p.rest and p.bar == first.bar
                    and p.onset <= first.onset < p.onset + p.length for p in points)
            and any(place == 'above' and max(m['x'], symbol['x']) < min(m['x2'], symbol['x2'])
                    for m, _, _, place, _ in group))


def _final_chord_release(symbol: dict, first: _Anchor, end: _Anchor, space: float,
                         levels: list, staff: dict, bars: list[dict], voice: int) -> _Anchor:
    """Keep a crescendo with the final chord before a change in the voice rhythm."""
    if (first.rest or end.onset or end.bar <= first.bar or end.bar >= len(bars)
            or any(start.time == end.time for _, start, _ in levels)):
        return end
    tip = symbol['x2']
    if not any(0 < edge - tip < 2 * space and edge < end.x for edge in staff.get('barlines', ())):
        return end
    # The crescendo can start in an earlier measure. Check the chord just before the tip.
    last_bar = end.bar - 1
    notes = [n for n in bars[last_bar]['notes'] if not n.get('rest') and n.get('length') and 'x' in n]
    voices = {n.get('voice', 1) for n in notes}
    if len(voices) < 2:
        return end
    # A wedge inside a single held note can end before the voice starts a faster rhythm.
    own = [n for n in notes if n.get('voice', 1) == voice]
    if (last_bar == first.bar and len(own) == 1 and not own[0]['onset'] and own[0]['length'] >= 2
            and own[0]['x'] + space < symbol['x'] and tip + space < end.x
            and not own[0].get('tie_start')):
        length = own[0]['length']
        after = [n for n in bars[end.bar]['notes'] if n.get('voice', 1) == voice and not n['onset']]
        if (after and all(not n.get('tie_stop') and 0 < n['length'] < length for n in after)
                and not any(n['onset'] + n['length'] > length
                            for n in [*notes, *bars[last_bar].get('rests', ())])):
            return replace(first, x=tip, onset=Fraction(length), length=Fraction(0))
    if not first.onset:
        return end
    onset = max(n['onset'] for n in notes)
    chord = [n for n in notes if n['onset'] == onset]
    if ({n.get('voice', 1) for n in chord} != voices or len({n['length'] for n in chord}) != 1
            or max(n['x'] for n in chord) + space >= tip):
        return end
    release = onset + chord[0]['length']
    if first.time >= (last_bar, release) or any(
            n['onset'] + n['length'] > release for n in [*notes, *bars[last_bar].get('rests', ())]):
        return end
    # The next bar can start with a tie, a single voice or different note lengths.
    after = [n for n in bars[end.bar]['notes'] if not n.get('rest') and not n['onset'] and n.get('length')]
    if not any(n.get('tie_stop') for n in after):
        # A run of shorter notes can start at the peak on the next downbeat.
        if not after or min(n['length'] for n in after) < chord[0]['length']:
            return end
        if {n.get('voice', 1) for n in after} == voices and len({n['length'] for n in after}) == 1:
            return end
    return replace(first, x=tip, bar=last_bar, onset=Fraction(release), length=Fraction(0))


def _fall_before_barline(symbol: dict, first: _Anchor, end: _Anchor, side: str, space: float,
                         levels: list, staff: dict, points: list[_Anchor], group: list) -> _Anchor:
    """Keep the end of a printed swell or a fall after a level in the same measure."""
    if first.rest or end.time != (first.bar + 1, 0) or not staff.get('barlines'):
        return end
    x, tip = symbol['x'], symbol['x2']
    if not any(0 < edge - tip < 2 * space and edge < end.x for edge in staff['barlines']):
        return end
    # A full swell can end before a sustained closing chord with its own syllable.
    if (first.onset and end.length >= 4 and first.x + space < tip
            and any(rise['mark'] == 'crescendo' and place == side and start.bar == first.bar
                    and not start.onset and stop.time <= first.time and rise['x2'] < x
                    for rise, start, stop, place, _ in group)
            and not any(start.time == end.time for _, start, _ in levels)):
        chord = [p for p in points if p.bar == first.bar and p.time >= first.time]
        if (len({p.voice for p in chord}) >= 2 and all(not p.rest and p.time == first.time
                and p.length == first.length for p in chord)):
            return replace(first, x=tip, onset=first.onset + first.length, length=Fraction(0))
    if not any(position == side and start.time == first.time and 0 < x - level['x'] < 4 * space
               and abs(level['y'] - symbol['y']) < 2 * space for level, start, position in levels):
        return end
    # A printed target on the next downbeat takes precedence over the gap at the barline.
    if any(position == side and start.time == end.time for _, start, position in levels):
        return end
    notes = [p for p in points if p.bar == first.bar and p.voice == first.voice]
    last = max(notes, key=lambda p: p.onset + p.length, default=None)
    if (last is None or last.rest or last.onset <= first.onset or last.x + space >= tip
            or any(p.bar == first.bar and p.onset + p.length > last.onset + last.length for p in points)):
        return end
    return replace(last, x=tip, onset=last.onset + last.length, length=Fraction(0))


def _rest_release(symbol: dict, first: _Anchor, end: _Anchor, space: float,
                  staff: dict, points: list[_Anchor]) -> _Anchor:
    """Keep a wedge before the barline when both measures have rests."""
    if not first.rest or not end.rest or end.time != (first.bar + 1, 0):
        return end
    tip = symbol['x2']
    if not any(0 <= edge - tip < space and edge < end.x for edge in staff.get('barlines', ())):
        return end
    release = first.onset + first.length
    if any(p.bar == first.bar and (not p.rest or p.onset + p.length > release) for p in points):
        return end
    return replace(first, x=tip, onset=release, length=Fraction(0))


def _rest_start(i: int, symbol: dict, first: _Anchor, last: _Anchor, space: float,
                staves: list[dict], anchors: dict[int, list[_Anchor]]) -> _Anchor:
    """Use a sung beat to time a wedge printed under a full measure of rest."""
    system = staves[i].get('system')
    if (system is None or first.onset or first.length < 2 or first.bar + 1 != last.bar or last.onset
            or any(p.bar == first.bar and not p.rest for p in anchors[i])):
        return first
    if not any(abs(edge - symbol['x2']) < space for edge in staves[i].get('barlines', ())):
        return first
    beats = set()
    for k, points in anchors.items():
        if k == i or staves[k].get('system') != system:
            continue
        bar = [p for p in points if p.bar == first.bar]
        if not bar or max(p.onset + p.length for p in bar) != first.length:
            continue
        beats.update(p.onset for p in bar if not p.rest and abs(p.x - symbol['x']) < space)
    if len(beats) == 1:
        onset, = beats
        if 0 < onset < first.length:
            return replace(first, onset=onset, length=first.length - onset, x=symbol['x'])
    return first


def _release_levels(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """Keep a level at the release of a held chord before a barline."""
    for j, (i, level, point, _, side, space) in enumerate(events):
        if 'rows' not in staves[i] or level['mark'] not in LEVELS or level.get('repeat'):
            continue
        if level['mark'] in ('p', 'pp', 'ppp'):
            change = 'diminuendo'
        elif point.rest and not point.onset and level['mark'] in ('mf', 'f', 'ff', 'fff'):
            change = 'crescendo'
        else:
            continue
        x = level['x']
        edge = min((e for e in staves[i].get('barlines', ()) if e > x), default=None)
        if edge is None or not 0.75 * space < edge - x < 5 * space:
            continue
        points = anchors[i]
        note = max((p for p in points if p.x < edge), key=lambda p: (p.time, -p.voice), default=None)
        if (not note or note.rest or note.onset or note.length != 4 or x - note.x < 5 * space
                or x - note.x < 1.4 * (edge - x) or any(note.x < e < x for e in staves[i]['barlines'])):
            continue
        if change == 'crescendo' and (point.bar != note.bar + 1 or point.x <= edge):
            continue
        # Keep a beat established by another voice during the sustained chord.
        if point.bar == note.bar and 0 < point.onset < note.length:
            continue
        for index, (k, wedge, start, end, position, gap) in enumerate(events):
            if (k == i and position == side and wedge['mark'] == change
                    and abs(level['y'] - wedge['y']) <= 2 * space and 0 < x - wedge['x2'] < 5 * space
                    and start.time <= note.time and end.time >= note.time and start.voice == note.voice):
                release = replace(note, onset=note.length, x=x, length=Fraction(0), voice=start.voice)
                events[j] = i, level, release, None, side, space
                events[index] = i, wedge, start, release, position, gap
                break


def _choir_releases(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """Check the moving choir for a beat before the other choir releases a held chord."""
    groups = {}
    for j, (i, wedge, start, end, side, space) in enumerate(events):
        system = staves[i].get('system')
        if system is None or 'rows' not in staves[i] or wedge['mark'] != 'diminuendo' or not end:
            continue
        held = next((p for p in anchors[i] if p.voice == start.voice and not p.rest and p.length >= 3
                     and p.bar == end.bar and p.onset + p.length == end.onset), None)
        # A new attack in the same part gives a local target for the level.
        if not held or any(not p.rest and p.time == end.time for p in anchors[i]):
            continue
        for k, (staff, level, point, _, position, _) in enumerate(events):
            if (staff == i and position == side and point.time == end.time and level['mark'] in ('p', 'pp', 'ppp')
                    and 0 < level['x'] - wedge['x2'] < 4 * space and abs(level['y'] - wedge['y']) < 2 * space):
                key = system, start.time, end.time
                groups.setdefault(key, {})[i] = j, k, held
                break
    for (system, _, stop), parts in groups.items():
        if len(parts) < 3:
            continue
        tip = median(events[j][1]['x2'] for j, _, _ in parts.values())
        gap = median(events[j][-1] for j, _, _ in parts.values())
        if any(abs(events[j][1]['x2'] - tip) > 2 * gap for j, _, _ in parts.values()):
            continue
        # The moving parts must agree on one beat inside each held note.
        lower = max(held.onset for _, _, held in parts.values())
        support = {}
        for i, points in anchors.items():
            if i in parts or staves[i].get('system') != system:
                continue
            for p in points:
                if (not p.rest and p.bar == stop[0] and lower < p.onset < stop[1]
                        and abs(p.x - tip) < 1.5 * gap):
                    support.setdefault(p.onset, set()).add(i)
        beats = [beat for beat, voices in support.items() if len(voices) >= 3]
        if len(beats) != 1:
            continue
        beat = beats[0]
        # The printed level can follow the tip during a held note. Check the next attack in the moving parts.
        level_x = median(events[k][1]['x'] for _, k, _ in parts.values())
        later = {}
        if all(events[k][1]['x'] - events[j][1]['x2'] > 2 * gap
               and abs(events[k][1]['x'] - level_x) < gap for j, k, _ in parts.values()):
            for staff in support[beat]:
                nearest = min((p for p in anchors[staff] if not p.rest and p.bar == stop[0]
                               and beat <= p.onset < stop[1]), key=lambda p: abs(p.x - level_x))
                if beat < nearest.onset and abs(nearest.x - level_x) < 1.5 * gap:
                    later.setdefault(nearest.onset, set()).add(staff)
        confirmed = [t for t, voices in later.items() if len(voices) >= 2]
        for i, (j, k, held) in parts.items():
            _, wedge, start, _, side, space = events[j]
            if start.time >= (stop[0], beat):
                continue
            target = replace(held, x=tip, onset=beat, length=Fraction(0))
            events[j] = i, wedge, start, target, side, space
            if len(confirmed) == 1:
                target = replace(target, x=level_x, onset=confirmed[0])
            events[k] = i, events[k][1], target, None, side, space


def _paired_entry(i: int, symbol: dict, first: _Anchor, space: float,
                  events: list, staves: list[dict], points: list[_Anchor]) -> _Anchor | None:
    """Use the other parts to identify a shared entry before a phrase."""
    x = symbol['x']
    if first.x >= x:
        return None
    peers = [a for k, m, a, *_ in events if k != i and staves[k].get('system') == staves[i]['system']
            and m['mark'] == symbol['mark'] and abs(m['x'] - x) <= 2 * space and not a.rest]
    if not peers:
        return None
    after = [p for p in points if not p.rest and p.time > first.time and x < p.x <= x + 7 * space]
    if not after:
        return None
    entry = min(after, key=lambda p: (p.time, p.voice))
    if ((entry.bar == first.bar + 1 and x - first.x > 1.25 * space or first.voice == 2 and entry.voice == 1)
            and any(a.time == entry.time for a in peers)):
        return entry
    if (first.onset and entry.bar == first.bar + 1 and entry.onset == 0 and x - first.x >= 3 * space
            and any(x < edge <= x + 3.5 * space for edge in staves[i].get('barlines', ()))
            and any(a.time == first.time for a in peers)):
        return entry
    return None


def _held_word(i: int, symbol: dict, first: _Anchor, space: float, events: list,
               staves: list[dict], anchors: dict[int, list[_Anchor]]) -> _Anchor | None:
    """Use a note on another staff to time a word during a held chord."""
    left, _, right, _ = symbol['box']
    if any(left <= p.x <= right and not p.rest for p in anchors[i]):
        return None
    system = staves[i]['system']
    beats = {p.onset for k, points in anchors.items() if k != i and staves[k].get('system') == system
             for p in points if p.bar == first.bar and not p.rest and abs(p.x - symbol['x']) <= space / 2}
    # Two copies of the same word can overlap at the shared notehead.
    for k, other, attack, *_ in events:
        if (k == i or staves[k].get('system') != system or other['mark'] != symbol['mark']
                or 'box' not in other or attack.rest or attack.bar != first.bar):
            continue
        lo, hi = max(left, other['box'][0]), min(right, other['box'][2])
        if lo <= hi and lo - space / 2 <= attack.x <= hi + space / 2:
            beats.add(attack.onset)
    if len(beats) == 1:
        onset, = beats
        for p in anchors[i]:
            if (p.bar == first.bar and not p.rest and p.voice == 1 and p.x < left
                    and p.onset < onset < p.onset + p.length):
                return replace(p, onset=onset, x=symbol['x'], length=p.onset + p.length - onset)
    return None


def _held_level(i: int, symbol: dict, first: _Anchor, space: float, events: list,
                staves: list[dict], anchors: dict[int, list[_Anchor]]) -> _Anchor | None:
    """Time paired levels when one voice moves and the other three hold their notes."""
    for k, other, second, *_ in events:
        if (k == i or staves[k].get('system') != staves[i]['system'] or other['mark'] != symbol['mark']
                or other.get('repeat') or second.rest or second.bar != first.bar or second.time == first.time):
            continue
        center = (symbol['x'] + other['x']) / 2
        for beat in (first, second):
            if (abs(beat.x - center) > space / 2
                    or max(abs(beat.x - m['x']) for m in (symbol, other)) > 2 * space):
                continue
            held = {(staff, p.voice): p for staff in (i, k) for p in anchors[staff]
                    if p.bar == beat.bar and p.voice in (1, 2) and not p.rest
                    and p.onset < beat.onset < p.onset + p.length}
            if len(held) == 3 and (i, 1) in held:
                p = held[i, 1]
                return replace(p, onset=beat.onset, x=beat.x, length=p.onset + p.length - beat.onset)
    return None


def _parallel_beat(i: int, symbol: dict, first: _Anchor, space: float,
                   events: list, staves: list[dict], points: list[_Anchor]) -> _Anchor | None:
    """Use a repeated marking to resolve a beat between two notes or within a sustained note."""
    x = symbol['x']
    distance = abs(first.x - x)
    peers = [(a, abs(a.x - m['x'])) for k, m, a, *_ in events
             if k != i and staves[k].get('system') == staves[i]['system'] and not a.rest
             and m['mark'] == symbol['mark'] and abs(m['x'] - x) <= 2.5 * space]
    if first.rest or symbol['mark'] in WORDS:
        # A moving part can give the beat while the other parts sustain a chord.
        aligned = [a for a, offset in peers if offset <= 1.5 * space]
        if len({a.time for a in aligned}) != 1:
            return None
        if len(aligned) == 1 and not any(offset <= 0.5 * space for _, offset in peers):
            return None
        beat = aligned[0]
        for p in points:
            if (not p.rest and p.bar == first.bar == beat.bar and p.x < x
                    and p.onset < beat.onset < p.onset + p.length):
                return replace(p, x=x, onset=beat.onset, length=p.onset + p.length - beat.onset)
    elif distance > 2.5 * space and len({a.time for a, _ in peers}) == 1:
        # Prefer the clearer copy when a level is midway between two chord attacks.
        other, offset = min(peers, key=lambda pair: pair[1])
        if first.bar == other.bar and first.time != other.time and offset + space < distance:
            for p in points:
                if (not p.rest and p.time == other.time and abs(p.x - x) <= distance + 1.5 * space
                        and (not p.onset or p.onset == first.onset + first.length
                             or (p.voice != first.voice and first.onset < p.onset < first.onset + first.length
                                 and abs(p.x - other.x) <= space))):
                    return p
    return None


def _shared_attack(i: int, first: _Anchor, space: float, events: list, staves: list[dict],
                   anchors: dict[int, list[_Anchor]]) -> bool:
    """Check for a shared level above a sustained upper voice."""
    upper = next((p for p in anchors[i] if p.bar == first.bar and p.voice == 1 and not p.rest
                  and p.onset < first.onset < p.onset + p.length), None)
    if upper is None:
        return False
    for k in (i - 1, i + 1):
        if k not in anchors or staves[k].get('system') != staves[i]['system']:
            continue
        attack = {p.voice for p in anchors[k] if p.time == first.time and not p.rest
                  and abs(p.x - first.x) <= space}
        # Three voices move together and release with the held voice.
        if len(attack) >= 2 and upper.onset + upper.length == first.onset + first.length:
            return True
        # One level over both staves can time two lower parts under matching sustained notes.
        if (k > i and attack == {2} and any(p.time == upper.time and p.voice == 1 and not p.rest
                                           and p.length == upper.length for p in anchors[k])
                and not any(h == k and m['mark'] in LEVELS and a.time == first.time for h, m, a, *_ in events)):
            return True
    return False


def _align_levels(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """Align repeated dynamics across the staves of a system."""
    original = events.copy()
    for j, (i, symbol, first, _, side, space) in enumerate(original):
        if 'rows' not in staves[i] and 'system' in staves[i] and not symbol.get('repeat'):
            shared = _parallel_beat(i, symbol, first, space, original, staves, anchors[i])
            if shared is None and symbol['mark'] in WORDS and 'box' in symbol:
                shared = _held_word(i, symbol, first, space, original, staves, anchors)
            if (shared is None and first.rest and symbol['mark'] in LEVELS
                    and symbol['x'] - first.x > space):
                # Two other parts can enter together during a rest in this part.
                beats = {}
                for k, points in anchors.items():
                    if k == i or staves[k].get('system') != staves[i]['system']:
                        continue
                    for p in points:
                        if (not p.rest and p.bar == first.bar and abs(p.x - symbol['x']) < space
                                and first.onset < p.onset < first.onset + first.length):
                            beats.setdefault(p.onset, set()).add(k)
                if len(beats) == 1:
                    beat, parts = next(iter(beats.items()))
                    if len(parts) >= 2:
                        shared = replace(first, x=symbol['x'], onset=beat, length=first.onset + first.length - beat)
            if shared is None and symbol['mark'] in LEVELS and not first.rest:
                shared = _held_level(i, symbol, first, space, original, staves, anchors)
            if shared is not None:
                events[j] = i, symbol, shared, None, side, space
                continue
        if ('rows' not in staves[i] and symbol['mark'] in WORDS and 'box' in symbol
                and 'system' in staves[i] and first.x < symbol['x']):
            # Two copies of a word across a barline can share the next downbeat.
            left, _, right, _ = symbol['box']
            if not any(left < edge < right for edge in staves[i].get('barlines', ())):
                continue
            if any(k != i and staves[k].get('system') == staves[i]['system'] and m['mark'] == symbol['mark']
                   and abs(m['x'] - symbol['x']) < space and a.bar == first.bar + 1 and a.onset == 0
                   for k, m, a, *_ in original):
                starts = [a for a in anchors[i] if not a.rest and a.bar == first.bar + 1 and a.onset == 0
                          and symbol['x'] < a.x <= right + 3 * space]
                if starts:
                    events[j] = i, symbol, min(starts, key=lambda a: a.voice), None, side, space
        if symbol['mark'] not in LEVELS or 'system' not in staves[i] or first.rest:
            continue
        if 'rows' not in staves[i]:
            paired = _paired_entry(i, symbol, first, space, original, staves, anchors[i])
            if paired is not None:
                events[j] = i, symbol, paired, None, side, space
                continue
            if (side == 'above' and first.voice == 2 and not symbol.get('repeat')
                    and _shared_attack(i, first, space, original, staves, anchors)):
                events[j] = i, symbol, replace(first, voice=1), None, side, space
                continue
        # Piano dynamics can sit before a shared entrance after a dotted half note.
        if (side == 'below' and 'rows' in staves[i] and i + 1 in anchors and first.length == Fraction(1, 2)
                and staves[i + 1].get('system') == staves[i]['system'] and staves[i].get('number', 0) >= 4
                and (i + 2 == len(staves) or staves[i + 2].get('system') != staves[i]['system'])
                and first.x < symbol['x'] < first.x + 2 * space):
            onset = first.onset + first.length
            for attack in anchors[i]:
                if (attack.voice == first.voice and not attack.rest and attack.bar == first.bar
                        and attack.onset == onset and 0 < attack.x - symbol['x'] <= 3 * space
                        and all(any(p.bar == first.bar and not p.rest and p.length == 3
                                    and p.onset + p.length == onset for p in anchors[k]) for k in (i, i + 1))
                        and any(p.time == attack.time and not p.rest and abs(p.x - attack.x) < space
                                for p in anchors[i + 1])):
                    events[j] = i, symbol, attack, None, side, space
                    break
            if events[j][2] is not first:
                continue
        if 'rows' in staves[i] and abs(first.x - symbol['x']) > space:
            aligned = _choir_level(i, symbol, first, space, original, staves, anchors)
            if aligned is not None:
                events[j] = i, symbol, aligned, None, side, space
                continue
        if first.length <= 1 or symbol['x'] <= first.x + 1.5 * space:
            continue
        matches = {}
        for k, level, other, _, _, _ in original:
            # Two pp attacks can time a simultaneous p during a sustained whole note.
            softer = ('rows' in staves[i] and first.length == 4
                      and symbol['mark'] == 'p' and level['mark'] == 'pp')
            if (i != k and staves[i]['system'] == staves[k].get('system')
                    and (softer or level['mark'] == symbol['mark']) and abs(level['x'] - symbol['x']) <= space
                    and not other.rest and abs(other.x - symbol['x']) <= (2 if softer else 1) * space
                    and first.bar == other.bar and first.onset < other.onset < first.onset + first.length):
                matches.setdefault(other.onset, set()).add(k)
        if len(matches) == 1:
            onset, sources = next(iter(matches.items()))
            if len(sources) >= 2:
                aligned = replace(first, onset=onset, x=symbol['x'], length=first.length - (onset - first.onset))
                events[j] = i, symbol, aligned, None, side, space


def _tied_target(end: _Anchor, symbol: dict, levels: list, bars: list[dict], space: float) -> _Anchor:
    """Use the level on the tied downbeat when the taper ends between the tied notes."""
    if (symbol['mark'] != 'diminuendo' or end.rest or end.length < 2
            or symbol['x2'] - end.x < space or end.bar + 1 >= len(bars)):
        return end
    for level, point, _ in levels:
        if (point.time != (end.bar + 1, 0) or level['mark'] not in ('p', 'pp', 'ppp')
                or not 0 < point.x - symbol['x2'] <= 5 * space):
            continue
        tied = {n['midi'] for n in bars[end.bar]['notes'] if n.get('tie_start') and 'midi' in n
                and n['onset'] == end.onset and n.get('voice', 1) == end.voice}
        if any(n.get('tie_stop') and not n['onset'] and n.get('midi') in tied
               and n.get('voice', 1) == end.voice for n in bars[point.bar]['notes']):
            return replace(point, voice=end.voice)
    return end


def _continued_wedges(events: list, staves: list[dict], bars: dict[int, list[dict]]) -> None:
    """Carry a printed wedge through the last note when the next system continues the change."""
    for j, (i, mark, start, end, side, space) in enumerate(events):
        staff = staves[i]
        if (end is None or 'rows' in staff or staff.get('number') is None or staff.get('system') is None
                or end.rest or not end.length or not 0 <= staff.get('x1', 0) - mark['x2'] < 2.5 * space
                or mark['x2'] - end.x < 2 * space):
            continue
        release = _end(bars[i])
        if not release or release.time != (end.bar, end.onset + end.length):
            continue
        for k, other, attack, tip, position, gap in events:
            if (tip is not None and other['mark'] == mark['mark'] and position == side
                    and staves[k].get('number') == staff['number'] and staves[k].get('system') == staff['system'] + 1
                    and attack.time == (0, 0) and other['x'] < attack.x + 2 * gap):
                events[j] = i, mark, start, replace(release, voice=end.voice), side, space
                break


def _separate_choir_level(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """End parallel diminuendos at the release before a new level on the next syllable."""
    levels = {(i, p.time, side): symbol['x'] for i, symbol, p, _, side, _ in events
              if symbol['mark'] in LEVELS}
    groups = {}
    for j, (i, wedge, first, end, side, space) in enumerate(events):
        staff = staves[i]
        if ('rows' in staff or staff.get('system') is None or wedge['mark'] != 'diminuendo'
                or end is None or end.onset or end.bar - first.bar < 2 or end.rest):
            continue
        target = levels.get((i, end.time, side))
        tip = wedge['x2']
        if target is None or not any(tip + 3 * space < x < min(target, end.x)
                                     for x in staff.get('barlines', ())):
            continue
        notes = [p for p in anchors[i] if p.bar == end.bar - 1]
        last = max((p for p in notes if p.voice == first.voice), key=lambda p: p.onset, default=None)
        if not last or last.rest or any(p.onset + p.length > last.onset + last.length for p in notes):
            continue
        release = replace(last, onset=last.onset + last.length, length=Fraction(0), x=tip)
        key = staff['system'], first.time, release.time, side
        groups.setdefault(key, []).append((j, i, release, last, space))

    for group in groups.values():
        if len({i for _, i, *_ in group}) < 3:
            continue
        # A moving part must confirm the tip during the sustained notes of the other parts.
        center = median(p.x for _, _, p, _, _ in group)
        if (any(abs(p.x - center) > 2 * space for _, _, p, _, space in group)
                or not any(abs(last.x - p.x) < 2 * space for _, _, p, last, space in group)):
            continue
        for j, i, release, _, space in group:
            _, wedge, first, _, side, _ = events[j]
            events[j] = i, wedge, first, release, side, space


def _vector_tips(events: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """Use parallel attacks to locate shared hairpin tips in a printed system."""
    groups = {}
    for index, (i, symbol, first, last, _, space) in enumerate(events):
        system = staves[i].get('system')
        if last is not None and system is not None and 'rows' not in staves[i]:
            key = system, symbol['mark'], first.time
            groups.setdefault(key, []).append((index, i, symbol, first, last, space))
    for group in groups.values():
        if len(group) < 2:
            continue
        for index, i, symbol, first, last, space in group:
            tip = symbol['x2']
            peers = {}
            attacks = {}
            for _, k, other, _, end, gap in group:
                if (k == i or abs(other['x2'] - tip) > 2.5 * space
                        or abs(other['x'] - symbol['x']) > 2.5 * space):
                    continue
                peers.setdefault(end.time, {})[k] = abs(end.x - other['x2']) / gap
                for p in anchors[k]:
                    if (not p.rest and p.time > first.time and abs(p.x - other['x2']) <= gap
                            and abs(other['x2'] - tip) <= space):
                        attacks.setdefault(p.time, set()).add(k)
            voices = {p.voice for p in anchors[i] if p.time == first.time and not p.rest}
            # A change of stem direction can put the downbeat in a different voice.
            # A lower line can also move while the upper line holds the downbeat.
            downbeat = (first.bar + 1, 0)
            # Parallel wedges over held whole notes can end at a lower attack before the barline.
            if (not first.onset and voices == {1, 2} and peers
                    and any(p.voice == 1 and not p.rest and p.time == first.time and p.length >= 4
                            for p in anchors[i])):
                matching = [p for p in anchors[i] if p.bar == first.bar and not p.rest and first.time < p.time
                            and abs(p.x - tip) < 1.5 * space and any(
                                k != i and abs(tip - other['x2']) < 2 * space
                                and any(q.time == p.time and not q.rest and abs(q.x - other['x2']) < 1.5 * gap
                                        for q in anchors[k]) for _, k, other, _, _, gap in group)]
                if matching and len({p.time for p in matching}) == 1:
                    new = replace(matching[0], voice=1)
                    events[index] = i, symbol, replace(first, voice=1), new, events[index][4], space
                    continue
            if len(peers) == 1 and downbeat in peers and last.time != downbeat:
                next_bar = [p for p in anchors[i] if p.time == downbeat]
                # A crescendo can start inside a held chord without a new attack.
                sounding = voices or {p.voice for p in anchors[i] if not p.rest and p.bar == first.bar
                                     and p.onset < first.onset < p.onset + p.length}
                switched = last.bar == first.bar and bool(sounding) and not any(p.voice in sounding for p in next_bar)
                for p in next_bar:
                    held = (last.bar == p.bar and p.voice == 1 and p.voice in voices
                            and last.voice != p.voice and last.onset < p.length)
                    if (switched or held) and not p.rest and abs(tip - p.x) <= 3 * space:
                        voice = first.voice if switched else p.voice
                        new = replace(p, voice=voice)
                        events[index] = i, symbol, replace(first, voice=voice), new, events[index][4], space
                        break
                if events[index][3] != last:
                    continue
            # Other voices can sustain the last quarter while this voice has two eighth notes.
            votes = len(peers.get(downbeat, {})) + (last.time == downbeat)
            if votes >= 2 and any(abs(edge - tip) <= space for edge in staves[i].get('barlines', ())):
                if last.time == downbeat:
                    continue
                if last.length == 0.5 and last.time < downbeat:
                    beat = next((p for p in anchors[i] if p.time == downbeat and not p.rest), None)
                    if beat:
                        events[index] = i, symbol, first, replace(beat, voice=first.voice), events[index][4], space
                        continue
            # A parallel eighth can locate the tip within a sustained note before a barline.
            if len(peers) == 1 and last.time == downbeat and last.x - tip > 3 * space:
                beat = next(iter(peers))
                # In a pickup, the second eighth can be closer than the barline.
                if (first.length == 0.5 and beat == (first.bar, first.onset + first.length)
                        and min(peers[beat].values()) <= 1):
                    match = next((p for p in anchors[i] if p.time == beat and p.voice == first.voice
                                  and not p.rest and p.length == first.length and any(
                                      0 < tip - p.x < edge - tip < last.x - tip
                                      for edge in staves[i].get('barlines', ()))), None)
                    if match:
                        events[index] = i, symbol, first, match, events[index][4], space
                        continue
                if (beat in attacks and beat[0] == first.bar and beat[1].denominator == 2
                        and any(p.voice == first.voice and p.bar == beat[0] and not p.rest
                                and p.onset < beat[1] < p.onset + p.length for p in anchors[i])):
                    new = replace(last, bar=beat[0], onset=beat[1], x=tip, length=Fraction(0))
                    events[index] = i, symbol, first, new, events[index][4], space
                    continue
            # A quarter can continue through a tip on the second eighth in two other parts.
            if (last in anchors[i] and not last.rest and last.bar == first.bar and last.length == 1
                    and tip > last.x + space
                    and len(attacks.get((last.bar, last.onset + Fraction(1, 2)), ())) >= 2):
                new = replace(last, onset=last.onset + Fraction(1, 2), x=tip, length=Fraction(0))
                events[index] = i, symbol, first, new, events[index][4], space
                continue
            # A parallel voice can place the tip on the final syllable before a rest.
            if last.rest and symbol['mark'] == 'diminuendo':
                sung = {end.time for _, k, other, _, end, gap in group
                        if k != i and not end.rest and end.bar == last.bar and first.time < end.time < last.time
                        and abs(other['x2'] - tip) <= space and abs(other['x'] - symbol['x']) <= 2 * space
                        and abs(end.x - other['x2']) <= 2.5 * gap}
                if len(sung) == 1:
                    beat = sung.pop()
                    held = next((p for p in anchors[i] if p.bar == last.bar and p.voice == first.voice
                                 and not p.rest and p.onset <= beat[1] < p.onset + p.length == last.onset), None)
                    if held and (held.onset != beat[1] or abs(held.x - tip) <= 3 * space):
                        new = replace(held, onset=beat[1], x=tip, length=Fraction(0))
                        events[index] = i, symbol, first, new, events[index][4], space
                        continue
            # Resolve a near tie between two columns when another part has an unambiguous attack.
            candidates = []
            for p in anchors[i]:
                if p.time == last.time or p.voice not in voices or p.time not in peers or p.rest:
                    continue
                support = peers[p.time]
                distance = abs(p.x - tip) / space
                # Two parts can confirm a half note before the next downbeat.
                half = (len(support) >= 2 and distance <= 2 and last.time == downbeat
                        and first.bar == p.bar and p.length == 2 and last.x - tip > 3 * space)
                # Use the clearer part when two voices share an entrance near the midpoint.
                chord = (p.bar == last.bar and p.onset > last.onset and p.length <= 1
                         and distance <= 4 and len(voices) > 1 and distance < abs(last.x - tip) / space + 1.5)
                close = (first.bar == last.bar == p.bar and last in anchors[i]
                         and distance < 3.5 and distance <= abs(last.x - tip) / space + 0.5)
                # A shared chord can precede a passing note in only one voice.
                prior = (p.bar == last.bar and first.time < p.time < last.time and len(voices) > 1
                         and distance <= 2.5
                         and distance < abs(last.x - tip) / space + 0.5
                         and any(q.voice != p.voice and q.time == p.time and not q.rest for q in anchors[i])
                         and (min(support.values()) <= 1 or
                              not any(q.voice != last.voice and q.time == last.time for q in anchors[i])))
                if (len(support) >= 3 or half or (len(peers) == 1 and prior)
                        or (len(peers) == 1 and (chord or close)
                        and min(support.values()) + 0.5 < distance)):
                    candidates.append(p)
            if candidates:
                if len({p.time for p in candidates}) != 1:
                    continue
                new = min(candidates, key=lambda p: p.voice)
            else:
                # A sustained note can have no attack at the end of the shared wedge.
                times = {time for time, parts in attacks.items() if time[1].denominator == 1
                         and (len(parts) >= 3 or time[0] == first.bar and (time[0] == last.bar or len(parts) >= 2))}
                if not times:
                    times = {time for time, parts in peers.items() if len(parts) >= 2}
                if len(times) != 1 or (last in anchors[i] and abs(last.x - tip) <= 3.5 * space):
                    continue
                beat = times.pop()
                if beat == last.time or not any(
                        p.voice == first.voice and p.bar == beat[0] and p.onset < beat[1] < p.onset + p.length
                        and not p.rest and abs(p.x - tip) > 3 * space for p in anchors[i]):
                    continue
                new = replace(last, bar=beat[0], onset=beat[1], x=tip, length=Fraction(0))
            events[index] = i, symbol, replace(first, voice=new.voice), new, events[index][4], space


def _held_note_tip(i: int, symbol: dict, first: _Anchor, end: _Anchor, space: float,
                   staves: list[dict], anchors: dict[int, list[_Anchor]], wedges: dict) -> _Anchor:
    """Use an aligned attack in a moving part to locate a tip within a held note."""
    system = staves[i].get('system')
    x = symbol['x2']
    # A second voice can move before the shared peak of two parallel swells.
    if (system is not None and symbol['mark'] == 'crescendo' and first.voice == 2
            and first.bar == end.bar and not end.rest and end.x < x):
        for fall, peak, _, _, _ in wedges[i]:
            if (fall['mark'] != 'diminuendo' or peak.rest or peak.bar != end.bar or peak.time <= end.time
                    or not x < peak.x < fall['x'] <= x + 6 * space or abs(fall['y'] - symbol['y']) > space):
                continue
            if (any(p.time == first.time and p.voice == 1 and not p.rest
                    and p.onset + p.length == peak.onset for p in anchors[i])
                    and any(m['mark'] == 'crescendo' and abs(m['x'] - symbol['x']) < 2 * space
                            and abs(m['x2'] - x) < 2 * space and tip.time == peak.time
                            for k in wedges if k != i and staves[k].get('system') == system
                            for m, _, tip, _, _ in wedges[k])):
                return peak
    if system is None or abs(end.x - x) <= 1.5 * space:
        return end
    beats = set()
    for k, part in anchors.items():
        if k == i or staves[k].get('system') != system:
            continue
        for q in part:
            if q.rest or q.time <= first.time or abs(q.x - x) > 1.5 * space:
                continue
            held = {p.voice for p in anchors[i] if p.bar == q.bar and not p.rest and p.x < x
                    and p.onset < q.onset < p.onset + p.length
                    and end.time in (p.time, (p.bar, p.onset + p.length), (p.bar + 1, 0))}
            if first.voice not in held:
                continue
            # The parts can start on different beats and still end together.
            if len(held) > 1 and any(m['mark'] == symbol['mark'] and abs(m['x2'] - x) <= space
                                     and tip.time == q.time for m, _, tip, _, _ in wedges.get(k, ())):
                beats.add(q.time)
                continue
            # A lower part can supply both beats during a held note or the last eighth before a new attack.
            if k <= i or symbol['mark'] != 'diminuendo' or q.length != 0.5:
                continue
            if ((first.bar < q.bar and end.time == (q.bar, q.onset + q.length))
                    or any(p.bar == q.bar and p.voice == q.voice and not p.rest and first.time < p.time < q.time
                           and abs(p.x - symbol['x']) <= space for p in part)):
                beats.add(q.time)
    if len(beats) == 1:
        bar, onset = beats.pop()
        return replace(end, bar=bar, onset=onset, x=x, length=Fraction(0))
    return end


def _sustained_peak(i: int, symbol: dict, first: _Anchor, end: _Anchor, space: float,
                    staves: list[dict], anchors: dict[int, list[_Anchor]]) -> _Anchor:
    """Check for an attack in another part during a held note."""
    system = staves[i].get('system')
    x = symbol['x2']
    if system is None or end.length not in (2, 3):
        return end
    # A crescendo can start over the key signature and end during the first chord.
    if (first.time == (0, 0) and first.length == end.length and end.time == (0, first.length)
            and symbol['x'] < first.x - 3 * space and first.x + space < x < first.x + 4 * space
            and not first.rest):
        beats = {p.onset for k, points in anchors.items()
                 if k != i and staves[k].get('system') == system for p in points
                 if not p.rest and not p.bar and 0 < p.onset < first.length
                 and abs(p.x - x) <= 2.5 * space}
        if len(beats) == 1:
            return replace(end, x=x, onset=beats.pop(), length=Fraction(0))
    for p in anchors[i]:
        if (p.bar != end.bar or p.voice != first.voice or p.length != end.length or p.rest
                or end.onset not in (p.onset, p.onset + p.length) or x - p.x < 4 * space):
            continue
        beats = {q.onset for k, points in anchors.items()
                 if k != i and staves[k].get('system') == system for q in points
                 if not q.rest and q.bar == p.bar and p.onset < q.onset < p.onset + p.length
                 and abs(q.x - x) <= 1.5 * space}
        if len(beats) == 1:
            return replace(end, onset=beats.pop(), x=x, length=Fraction(0))
    return end


def _choir_tip(i: int, symbol: dict, first: _Anchor, last: _Anchor, space: float,
               wedges: dict, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> _Anchor:
    """Check the final release and shared tips near a downbeat."""
    system = staves[i].get('system')
    edges = staves[i].get('barlines', ())
    if system is not None and 'rows' in staves[i] and edges:
        tip = symbol['x2']
        own = [p for p in anchors[i] if p.voice == first.voice]
        if (last in own and not last.rest and last.time == max(p.time for p in own)
                and abs(tip - edges[-1]) <= 4.5 * space and edges[-1] >= last.x
                and 0 <= staves[i]['x1'] - edges[-1] <= 9 * space):
            # A courtesy meter can separate the last barline from the right margin.
            peers = {k for k, group in wedges.items() if staves[k].get('system') == system
                     for other, _, _, _, _ in group if other['mark'] == symbol['mark']
                     and abs(other['x2'] - tip) <= 3 * space
                     and any(p.bar == last.bar and p.onset + p.length == last.onset + last.length
                             and other['x2'] > p.x + 0.5 * space and not p.rest for p in anchors[k])}
            if ((len(peers) >= 3 and tip >= last.x - 0.5 * space)
                    or (last.length == 4 and tip > last.x + 8 * space)):
                return replace(last, onset=last.onset + last.length, x=tip)
    # A short tip over the first whole note can end at a shared entrance in the other parts.
    if (system is not None and 'rows' in staves[i] and symbol['mark'] == 'diminuendo'
            and first.time == (0, 0) and first.length == 4 and not first.rest
            and symbol['x'] < first.x <= symbol['x2'] < first.x + space
            and last.time == (0, 4)):
        beats = {}
        for k, points in anchors.items():
            if k != i and staves[k].get('system') == system:
                for p in points:
                    if p.bar == 0 and 0 < p.onset < 4 and not p.rest and 0 < p.x - symbol['x2'] < 3.5 * space:
                        beats.setdefault(p.onset, set()).add(k)
        if len(beats) == 1:
            onset, parts = next(iter(beats.items()))
            if len(parts) >= 3:
                return replace(last, onset=onset, length=Fraction(0))
    # A large meter change can separate a shared tip on an eighth from the next downbeat.
    if (system is not None and 'rows' in staves[i] and symbol['mark'] == 'crescendo'
            and first.bar + 1 == last.bar and last.onset == 0 and last.x - symbol['x2'] > 8 * space):
        for p in anchors[i]:
            if (p.bar != first.bar or p.voice != first.voice or p.rest or p.length != 0.5
                    or p.onset <= first.onset or abs(p.x - symbol['x2']) > space):
                continue
            if any(k != i and staves[k].get('system') == system and other['mark'] == symbol['mark']
                   and start.time == first.time and end.time == p.time and end.length == p.length
                   and not end.rest and abs(end.x - other['x2']) <= space and abs(other['x2'] - symbol['x2']) <= space
                   for k, group in wedges.items() for other, start, end, _, _ in group):
                return p
    if (system is None or 'rows' not in staves[i] or first.onset == 0
            or last.bar != first.bar + 1 or last.onset != 0):
        return last
    attacks = {}
    for k, group in wedges.items():
        if staves[k].get('system') != system:
            continue
        for other, start, _, _, gap in group:
            if (other['mark'] != symbol['mark'] or start.time != first.time
                    or abs(other['x2'] - symbol['x2']) > 3 * space):
                continue
            for p in anchors[k]:
                if (p.bar == first.bar and p.onset > first.onset and not p.rest
                        and abs(p.x - other['x2']) <= gap):
                    attacks.setdefault(p.onset, set()).add(k)
    # A sustained voice can lack a note at the shared tip.
    times = [t for t, parts in attacks.items() if len(parts) >= 3]
    if len(times) == 1 and any(p.bar == first.bar and p.voice == first.voice and not p.rest
                               and p.onset <= times[0] < p.onset + p.length for p in anchors[i]):
        return replace(first, onset=times[0], x=symbol['x2'], length=Fraction(0))
    return last


def _held_tip(i: int, symbol: dict, first: _Anchor, space: float, original: list,
              staves: list[dict], anchors: dict[int, list[_Anchor]]) -> _Anchor | None:
    """Check for a shared attack on another staff while both voices hold a chord."""
    x = symbol['x2']
    tips = set()
    for k, other, start, end, _, _ in original:
        if (k == i or staves[k].get('system') != staves[i]['system'] or end.rest
                or other['mark'] != symbol['mark'] or start.time != first.time
                or end.bar not in (first.bar, first.bar + 1) or abs(other['x2'] - x) >= space
                or abs(end.x - x) > space or abs(other['x'] - symbol['x']) >= 2 * space):
            continue
        moving = {p.voice for p in anchors[k] if p.time == end.time and not p.rest}
        # The sustained chord can start on the next downbeat. Its voices can release at different times.
        opening = first.time if end.bar == first.bar else (end.bar, 0)
        held = {p.voice for p in anchors[i] if p.time == opening and not p.rest
                and p.onset < end.onset < p.onset + p.length}
        if len(moving) >= 2 and len(held) >= 2 and first.voice in held:
            tips.add(end.time)
    if len(tips) == 1:
        bar, onset = tips.pop()
        voice = 1 if any(p.time == first.time and p.voice == 1 and not p.rest for p in anchors[i]) else first.voice
        return replace(first, bar=bar, onset=onset, voice=voice, x=x, length=Fraction(0))
    return None


def _shared_peak(i: int, symbol: dict, first: _Anchor, last: _Anchor, space: float, original: list,
                 staves: list[dict], anchors: dict[int, list[_Anchor]]) -> tuple[_Anchor, _Anchor]:
    """Check parallel crescendos with tips between attacks."""
    if (symbol['mark'] != 'crescendo' or first.bar != last.bar or first.voice != last.voice
            or first.rest or last.rest or first.length != 1 or last.length != 1):
        return first, last
    for k, other, start, end, _, _ in original:
        if (k == i or staves[k].get('system') != staves[i]['system'] or other['mark'] != symbol['mark']
                or start.bar != first.bar or end.bar != last.bar or start.rest or end.rest
                or abs(symbol['x'] - other['x']) > space or abs(last.onset - end.onset) != 1
                or abs(symbol['x2'] - other['x2']) > (1.5 if first.time == start.time else 1) * space
                or abs(first.onset - start.onset) not in (0, 1)):
            continue
        left, right = max(first.time, start.time), min(last.time, end.time)
        if left >= right or start.voice != end.voice:
            continue
        # Both rows of notes must confirm the same rhythm on either side of each endpoint.
        own = {p.time: p for p in anchors[i] if not p.rest and p.length == 1 and p.voice == first.voice}
        peers = {p.time: p for p in anchors[k] if not p.rest and p.length == 1 and p.voice == start.voice}
        times = [first.time, start.time, last.time, end.time]
        if not all(t in own and t in peers and abs(own[t].x - peers[t].x) < space for t in times):
            continue
        if first.time == start.time:
            # Two later diminuendos must confirm that both parts share the phrase.
            after = max(last.onset, end.onset) + 1
            falls = {j for j, mark, attack, _, _, _ in original
                     if j in (i, k) and mark['mark'] == 'diminuendo' and not attack.rest
                     and attack.time == (first.bar, after) and abs(mark['x'] - attack.x) < space}
            if len(falls) != 2:
                continue
            center = sum(own[t].x + peers[t].x for t in (last.time, end.time)) / 4
            tip = (symbol['x2'] + other['x2']) / 2
            if (min(symbol['x2'], other['x2']) < center < max(symbol['x2'], other['x2'])
                    and abs(tip - center) > space / 5):
                target = max(last.time, end.time) if tip > center else right
                return first, own[target]
            continue
        if all(abs(own[a.time].x + own[b.time].x - symbol[key] - other[key]) < space
               for a, b, key in ((first, start, 'x'), (last, end, 'x2'))):
            return own[left], own[right]
    return first, last


def _dotted_falls(group: list, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> dict:
    """Use the common timing of short parallel wedges over a dotted half and a quarter."""
    choices = {}
    for i, symbol, first, _, side, space in group:
        system = staves[i].get('system')
        if system is None or 'rows' not in staves[i] or symbol['mark'] != 'diminuendo':
            continue
        x, tip = symbol['x'], symbol['x2']
        for p in anchors[i]:
            if p.voice != first.voice or p.rest or p.length != 3 or not p.x + space < x < tip:
                continue
            q = next((n for n in anchors[i] if n.bar == p.bar and n.onset == p.onset + p.length and n.length == 1
                      and n.voice == p.voice and not n.rest and x + space < n.x < tip < n.x + 2 * space), None)
            if q is None:
                continue
            beat = 3 * (x - p.x) / (q.x - p.x)
            choices.setdefault((system, p.time, side), []).append((i, symbol, p, q, beat))
    updates = {}
    for columns in choices.values():
        if len({i for i, *_ in columns}) < 3:
            continue
        # Use the first beat common to all wedges. The openings can differ by a beat across the choir.
        offset = round(max(col[-1] for col in columns))
        if 0 < offset < 3 and all(abs(beat - offset) < 1.25 for *_, beat in columns):
            for i, symbol, p, q, _ in columns:
                start = replace(p, onset=p.onset + offset, length=p.length - offset, x=symbol['x'])
                updates[i, symbol['x'], symbol['y']] = start, q
    return updates


def _divided_falls(wedges: dict, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> dict:
    """Use a second attack in one part to time a diminuendo over a held note in another part."""
    pairs = {}
    for i, group in wedges.items():
        system = staves[i].get('system')
        if system is None or 'rows' not in staves[i]:
            continue
        for (rise, start, at, side, space), (fall, _, _, placement, _) in zip(group, group[1:]):
            if (rise['mark'] != 'crescendo' or fall['mark'] != 'diminuendo' or side != placement
                    or at.rest or at.onset or at.bar != start.bar + 1 or at.length < 1
                    or not 0 < fall['x'] - rise['x2'] <= 4 * space or abs(fall['y'] - rise['y']) > space
                    or abs(rise['x2'] - at.x) > space):
                continue
            notes = [p for p in anchors[i] if p.voice == at.voice and not p.rest]
            end = next((p for p in notes if p.bar == at.bar + 1 and p.onset == 0
                        and abs(p.x - fall['x2']) < 2 * space), None)
            if end is None:
                continue
            second = next((p for p in notes if p.bar == at.bar and p.onset == p.length == at.length
                           and abs(p.x - fall['x']) < 2 * space), None)
            pairs.setdefault((system, start.time, at.bar), []).append((i, fall, at, second, end, space))
    updates = {}
    for group in pairs.values():
        for i, fall, held, attack, end, space in group:
            if attack or held.x + space >= fall['x']:
                continue
            for k, other, first, second, stop, _ in group:
                if (i == k or second is None or held.length != 2 * first.length or abs(held.x - first.x) > space
                        or abs(second.x - fall['x']) >= 2 * space or abs(end.x - stop.x) > space):
                    continue
                start = replace(held, x=fall['x'], onset=second.onset, length=second.length)
                updates[i, fall['x'], fall['y']] = start, end
                updates[k, other['x'], other['y']] = second, stop
    return updates


def _align_wedges(wedges: dict, staves: list[dict], anchors: dict[int, list[_Anchor]]) -> None:
    """Use parallel hairpins to resolve a tip between adjacent notes."""
    original = [(i, *item) for i, group in wedges.items() for item in group]
    aligned = _dotted_falls(original, staves, anchors)
    aligned.update(_divided_falls(wedges, staves, anchors))
    for i, group in wedges.items():
        system = staves[i].get('system')
        if system is None or 'rows' not in staves[i]:
            continue
        for j, (symbol, first, last, side, space) in enumerate(group):
            # Two moving parts can mark a shared opening during a whole note.
            if (first.length == 4 and not first.rest and first.x + 2 * space < symbol['x']
                    and first.bar < last.bar and last.onset == 0):
                starts = {}
                for k, other, start, end, _, _ in original:
                    if (k != i and staves[k].get('system') == system and symbol['mark'] == other['mark']
                            and start.bar == first.bar and not start.rest and end.time == last.time
                            and first.onset < start.onset < first.onset + first.length
                            and abs(other['x'] - symbol['x']) <= 1.5 * space
                            and abs(other['x2'] - symbol['x2']) <= 1.5 * space
                            and abs(start.x - symbol['x']) <= 2 * space):
                        starts.setdefault(start.onset, set()).add(k)
                if len(starts) == 1:
                    onset, parts = next(iter(starts.items()))
                    if len(parts) >= 2:
                        first = replace(first, x=symbol['x'], onset=onset, length=first.onset + first.length - onset)
            # The piano wedge can start earlier on the page than the choir wedges over the same chord.
            if (side == 'below' and first.bar == last.bar and symbol['x'] > first.x + space
                    and first.onset + first.length < last.onset):
                chord = [p for p in anchors[i] if p.voice == first.voice and p.bar == first.bar and not p.rest
                         and p.onset == first.onset + first.length and p.onset + p.length == last.onset
                         and 0 < p.x - symbol['x'] <= 3 * space]
                if len(chord) >= 2:
                    peers = {k for k, other, start, end, _, _ in original
                             if k != i and staves[k].get('system') == system and other['mark'] == symbol['mark']
                             and not start.rest and not end.rest and start.time == chord[0].time and end.time == last.time
                             and abs(other['x2'] - symbol['x2']) <= 4 * space}
                    if len(peers) >= 3:
                        first = chord[0]
            for key, point in [('x', first), ('x2', last)]:
                x = symbol[key]
                delta = abs(x - point.x)
                if (key == 'x2' and delta > 2 * space and first.voice == last.voice
                        and last.bar <= first.bar + 1):
                    tip = _held_tip(i, symbol, first, space, original, staves, anchors)
                    if tip is not None:
                        last = tip
                        continue
                if not 0.75 * space <= delta <= 3 * space:
                    continue
                votes = {}
                for k, other, start, end, _, _ in original:
                    if (i == k or staves[k].get('system') != system or symbol['mark'] != other['mark']
                            or abs(other[key] - x) > 2 * space):
                        continue
                    target = start if key == 'x' else end
                    if target.bar == point.bar and not target.rest:
                        votes.setdefault(target.onset, {})[k] = abs(target.x - other[key])
                if len(votes) != 1 or point.onset in votes:
                    continue
                onset, parts = next(iter(votes.items()))
                # If two parallel hairpins cross a full bar, check the pickup before this bar.
                if (key == 'x' and last.bar >= first.bar + 2 and last.onset == 0
                        and onset == first.onset + first.length and min(parts.values()) <= 2 * space):
                    pickup = max((p for p in anchors[i] if p.bar == first.bar and p.voice == first.voice),
                                 key=lambda p: p.onset, default=first)
                    if pickup.onset == onset and not pickup.rest and 0 < pickup.x - x <= delta + space:
                        first = pickup
                        continue
                if len(parts) == 1 and min(parts.values()) > space:
                    continue
                margin = (1 if len(parts) >= 2 else 0.3) * space
                candidate = next((p for p in anchors[i] if p.voice == point.voice and p.bar == point.bar
                                  and p.onset == onset and not p.rest and abs(p.x - x) <= delta + margin), None)
                # A parallel wedge can reach the release at the right margin.
                if (candidate is None and key == 'x2' and not point.rest and point.onset + point.length == onset
                        and point.x < x and abs(x - staves[i]['x1']) < space
                        and not any(p.time > point.time for p in anchors[i])):
                    last = replace(point, onset=onset, x=x, length=Fraction(0))
                if candidate is not None:
                    if key == 'x' and candidate.time < last.time:
                        first = candidate
                    if key == 'x2' and candidate.time > first.time:
                        last = candidate
            first, last = _shared_peak(i, symbol, first, last, space, original, staves, anchors)
            first, last = aligned.get((i, symbol['x'], symbol['y']), (first, last))
            group[j] = symbol, first, last, side, space


def _peak(symbol: dict, first: _Anchor, last: _Anchor, side: str, space: float,
          group: list, levels: list, points: list[_Anchor]) -> _Anchor:
    """Join a crescendo to the next diminuendo across a barline."""
    if symbol['mark'] != 'crescendo' or first.bar >= last.bar or not last.onset:
        return last
    if any(p.bar == last.bar and p.onset > last.onset and p.voice == first.voice for p in points):
        return last
    tip = symbol['x2']
    for other, start, _, placement, _ in group:
        if (other['mark'] != 'diminuendo' or side != placement or first.voice != start.voice
                or start.time != (last.bar + 1, 0) or not tip < other['x'] < tip + 12 * space
                or abs(symbol['y'] - other['y']) > 3 * space):
            continue
        if (other['x'] - tip <= 5 * space or any(
                m['mark'] in LEVELS and tip < m['x'] < other['x'] and event.time == start.time and loc == side
                for m, event, loc in levels)):
            return start
    return last


def _upper_swells(group: list, points: list[_Anchor]) -> None:
    """Use the midpoint of a held upper note for a pair of balanced hairpins."""
    for j, (rise, _, _, side, space) in enumerate(group[:-1]):
        fall, _, _, placement, _ = group[j + 1]
        if (side != 'above' or placement != side or rise['mark'] != 'crescendo' or fall['mark'] != 'diminuendo'
                or not 0 <= fall['x'] - rise['x2'] <= 3.5 * space or abs(rise['y'] - fall['y']) > space):
            continue
        middle = (rise['x2'] + fall['x']) / 2
        if abs(2 * middle - rise['x'] - fall['x2']) > 1.5 * space:
            continue
        upper = [p for p in points if p.voice == 1 and not p.rest]
        for start in upper:
            if start.length < 2 or abs(start.x - rise['x']) > 2 * space:
                continue
            end = next((p for p in upper if p.bar == start.bar and p.onset == start.onset + start.length
                        and abs(p.x - fall['x2']) < space), None)
            if end is None or abs((start.x + end.x) / 2 - middle) > space:
                continue
            peak = replace(start, onset=start.onset + start.length / 2, x=middle)
            group[j] = rise, start, peak, side, space
            group[j + 1] = fall, peak, end, side, space
            break


def _full_bar_swells(group: list, edges: list[float], points: list[_Anchor]) -> None:
    """Keep a balanced swell at the center of a bar when the last attack comes later."""
    for j, (rise, first, last, side, space) in enumerate(group[:-1]):
        fall, entry, stop, placement, gap = group[j + 1]
        if (rise['mark'] != 'crescendo' or fall['mark'] != 'diminuendo' or side != placement
                or first.rest or entry.rest or first.voice != entry.voice or first.onset
                or first.bar != entry.bar or last.time != entry.time or entry.onset != first.length
                or first.length <= entry.length or stop.time != (first.bar + 1, 0)
                or not 0 < fall['x'] - rise['x2'] <= 3 * space or abs(rise['y'] - fall['y']) > space):
            continue
        left = max((x for x in edges if x < first.x), default=None)
        right = min((x for x in edges if x > first.x), default=None)
        if (left is None or right is None or not left <= rise['x'] < first.x < rise['x2']
                or not fall['x'] + space < entry.x < fall['x2'] <= right
                or max(rise['x'] - left, right - fall['x2']) > space):
            continue
        middle = (rise['x2'] + fall['x']) / 2
        if abs(middle - (left + right) / 2) > 0.65 * space:
            continue
        # Both voices must hold the opening note through the printed peak.
        if any(p.bar == first.bar and p.onset not in (0, entry.onset) for p in points):
            continue
        duration = first.length + entry.length
        if any(p.bar == first.bar and p.onset + p.length > duration for p in points):
            continue
        beat = duration / 2
        peak = replace(first, x=middle, onset=beat, length=first.length - beat)
        group[j] = rise, first, replace(peak, length=Fraction(0)), side, space
        # The narrow end precedes the barline. Keep it at the release in this bar.
        release = replace(entry, x=fall['x2'], onset=duration, length=Fraction(0))
        group[j + 1] = fall, peak, release, placement, gap


def _parallel_tie(first, entry, bars, edges, rise, fall, peers, space):
    """Use equally spaced downbeats when several parts show the same swell on tied whole notes."""
    if first.length != 4 or entry.length != 4 or entry.bar + 1 >= len(bars):
        return None
    if any(n['onset'] or n['length'] != 4 for bar in (first.bar, entry.bar) for n in bars[bar]['notes']):
        return None
    left, right, edge = edges
    if edge is None or abs((right - left) - (edge - right)) > space:
        return None
    after = next((n['x'] for n in bars[entry.bar + 1]['notes']
                  if not n['onset'] and n.get('voice', 1) == first.voice and n.get('x') is not None), None)
    if after is None or after <= edge:
        return None
    width = entry.x - first.x
    if max(abs(right - left - width), abs(after - entry.x - width)) > 1.25 * space:
        return None
    center = (rise['x2'] + fall['x']) / 2
    if not any(a['mark'] == 'crescendo' and b['mark'] == 'diminuendo'
               and abs(a['x'] - rise['x']) < space and abs(b['x2'] - fall['x2']) < space
               and abs((a['x2'] + b['x']) / 2 - center) < space for a, b in peers):
        return None
    # Use the same spacing rule on both sides of the tie. The barlines precede the noteheads.
    beat = Fraction(round(8 * (center - first.x) / width), 2)
    end = Fraction(round(8 * (fall['x2'] - entry.x) / (after - entry.x)), 2)
    if 0 < beat < 4 and 0 < end < 4:
        return beat, end
    return None


def _tied_swells(group: list, bars: list[dict], edges: list[float], peers=()) -> None:
    """Estimate the common peak of two wedges before a tie crosses a barline."""
    for j, (rise, first, end, side, space) in enumerate(group[:-1]):
        fall, entry, stop, placement, gap = group[j + 1]
        if (rise['mark'] != 'crescendo' or fall['mark'] != 'diminuendo' or side != placement
                or first.rest or entry.rest or first.voice != entry.voice or first.onset
                or entry.time != (first.bar + 1, 0) or end.time not in (entry.time, (first.bar, first.length))
                or not 0 < fall['x'] - rise['x2'] <= 6 * space or abs(rise['y'] - fall['y']) > space):
            continue
        # A tie must connect the two downbeats in the same voice.
        tied = {n['midi'] for n in bars[first.bar]['notes'] if n.get('tie_start') and 'midi' in n
                and not n['onset'] and n.get('voice', 1) == first.voice}
        if not any(n.get('tie_stop') and n.get('midi') in tied and not n['onset']
                   and n.get('voice', 1) == first.voice for n in bars[entry.bar]['notes']):
            continue
        left = max((e for e in edges if e < first.x), default=None)
        right = min((e for e in edges if e > first.x), default=None)
        if (left is None or right is None or not first.x < rise['x2'] < fall['x'] < right < entry.x
                or fall['x2'] <= entry.x):
            continue
        middle = (rise['x2'] + fall['x']) / 2
        edge = min((e for e in edges if e > entry.x), default=None)
        shared = _parallel_tie(first, entry, bars, (left, right, edge), rise, fall, peers, space)
        beat = shared[0] if shared else Fraction(round(first.length * (middle - left) / (right - left)))
        if 0 < beat < first.length:
            peak = replace(first, x=middle, onset=beat, length=first.length - beat)
            group[j] = rise, first, replace(peak, length=Fraction(0)), side, space
            # A short taper can end inside the tied note, well before the next downbeat.
            if (edge and entry.bar + 1 < len(bars) and entry.length >= 2
                    and stop.time in ((entry.bar, entry.length), (entry.bar + 1, 0))
                    and entry.x + gap < fall['x2'] < edge - 3 * gap
                    and all(n['onset'] == 0 and n['length'] == entry.length
                            for n in bars[entry.bar]['notes'])):
                # Quantize the printed distance between barlines to the nearest eighth note.
                ticks = round(2 * entry.length * (fall['x2'] - right) / (edge - right))
                offset = shared[1] if shared else Fraction(ticks, 2)
                if 0 < offset < entry.length:
                    stop = replace(entry, x=fall['x2'], onset=offset, length=Fraction(0))
            group[j + 1] = fall, peak, stop, placement, gap


def _swells(wedges: list[tuple[dict, _Anchor, _Anchor, str, float]], scan: bool) -> None:
    # A swell on one sustained note has no printed onset at its peak. Divide the note at its midpoint.
    for j, (symbol, first, last, side, space) in enumerate(wedges[:-1]):
        other, start, end, placement, gap = wedges[j + 1]
        # Keep the peak on the eighth note before a sixteenth note.
        if (scan and symbol['mark'] == 'crescendo' and other['mark'] == 'diminuendo' and side == placement
                and first.voice == start.voice and last.bar == start.bar and not last.rest and not start.rest
                and last.length == Fraction(1, 2) and start.length == Fraction(1, 4)
                and last.onset + last.length == start.onset and abs(symbol['y'] - other['y']) < space
                and abs(symbol['x2'] - last.x) <= 0.5 * space and 0 < other['x'] - symbol['x2'] < 3 * space
                and other['x'] < start.x):
            wedges[j + 1] = other, last, end, placement, gap
            continue
        if (symbol['mark'] == other['mark'] or side != placement or first.voice != start.voice
                or first.time != start.time or last.time != end.time or first.bar != last.bar
                or last.onset != first.onset + first.length
                or not -space <= other['x'] - symbol['x2'] <= 6 * space):
            continue
        middle = replace(first, onset=first.onset + first.length / 2)
        wedges[j] = symbol, first, middle, side, space
        wedges[j + 1] = other, middle, end, placement, gap


def _sung_rise(first: _Anchor, last: _Anchor, symbol: dict, space: float, points: list,
               bar: dict, levels: list, group: list) -> tuple[_Anchor, _Anchor]:
    """Use a new syllable or a printed level to locate a crescendo between notes."""
    x, tip = symbol['x'], symbol['x2']
    # A recitation can spread several words across the space before the next attack.
    if not first.rest and first.x > tip + space and first.bar == last.bar:
        for p in points:
            if (p.bar == first.bar and p.voice == first.voice and not p.rest and p.x < x
                    and p.onset + p.length == first.onset and first.x - tip < tip - x
                    and any(n['onset'] == p.onset and n.get('voice', 1) == first.voice
                            and len(re.findall(r'[^\W\d_]+', n.get('lyric') or '')) > 1 for n in bar['notes'])):
                return p, first
    # A shared peak can fall on the only note between two wedges.
    for fall, start, _, _, _ in group:
        if (fall['mark'] != 'diminuendo' or start.voice != first.voice or last.rest or start.rest
                or not first.bar == last.bar == start.bar or start.onset != last.onset + 2
                or not last.x < tip < fall['x'] < start.x or abs(fall['y'] - symbol['y']) >= space):
            continue
        peak = [p for p in points if p.voice == first.voice and p.bar == first.bar
                and not p.rest and tip < p.x < fall['x']]
        if (len(peak) == 1 and peak[0].length == last.length == 1 and peak[0].onset == last.onset + 1
                and peak[0].x - tip <= tip - last.x + space
                and fall['x'] - peak[0].x <= start.x - fall['x'] + space
                and abs(peak[0].x - (tip + fall['x']) / 2) <= space):
            return first, peak[0]
    if first.bar != last.bar or first.rest or first.length != 1 or x <= first.x + space:
        return first, last
    sung = {n['onset'] for n in bar['notes'] if n.get('lyric')}
    own = [p for p in points if p.voice == first.voice and p.bar == first.bar and not p.rest]
    entry = next((p for p in own if p.onset == first.onset + 1 and x < p.x < tip
                  and p.x - x <= x - first.x + 1.5 * space), None)
    if not entry:
        return first, last
    # Place the peak on the attack between the wedges. A held peak can follow two quarter notes.
    level_at_start = any(a.time == first.time and abs(a.x - level['x']) < space
                         and abs(level['y'] - symbol['y']) < space for level, a, _ in levels)
    for fall, peak, _, _, _ in group:
        if (fall['mark'] != 'diminuendo' or peak.bar != first.bar or peak.voice != first.voice or peak.rest
                or not tip < peak.x < fall['x'] or abs(fall['y'] - symbol['y']) >= space
                or fall['x'] - tip >= 6 * space):
            continue
        if level_at_start and peak.onset == entry.onset + 1:
            return entry, peak
        if (peak.time == last.time and peak.length >= 2 and peak.onset == entry.onset + 2
                and entry.length == 1 and any(p.onset == entry.onset + 1 and p.length == 1 for p in own)):
            return entry, peak
    if entry.onset not in sung:
        return first, last
    if first.onset not in sung and entry.length == 0.5 and last.onset == entry.onset + entry.length:
        return entry, last
    # The right end can fall between the final syllable and a new word.
    if last.onset >= entry.onset and last.onset in sung and last.length == 1 and tip > last.x + space:
        for p in own:
            if (p.onset == last.onset + 1 and p.onset in sung and 0 < p.x - tip <= 3.5 * space
                    and (first.onset not in sung or p.length >= 2)):
                return entry, p
    return first, last


def _moving_start(i: int, symbol: dict, first: _Anchor, last: _Anchor, space: float,
                  anchors: dict, staves: list, wedges: dict) -> _Anchor:
    """Use a moving part to time a wedge during a sustained note or rest."""
    system = staves[i].get('system')
    x = symbol['x']
    if system is None or abs(x - first.x) <= 2 * space:
        return first
    # Use the same clearance as for a sustained peak. A matching wedge can confirm a closer attack.
    if not first.rest and abs(x - first.x) <= 4 * space and not any(
            k != i and staves[k].get('system') == system and m['mark'] == symbol['mark']
            and a.bar == first.bar and b.time == last.time
            and abs(m['x'] - x) < space and abs(m['x2'] - symbol['x2']) < space
            for k, group in wedges.items() for m, a, b, _, _ in group):
        return first
    # The nearest attack in this voice can follow the start of the wedge.
    for p in anchors[i]:
        if (p.voice != first.voice or p.bar != first.bar or p.x >= x
                or not (p.onset == first.onset or (x < first.x and p.onset + p.length == first.onset))):
            continue
        beats = [q for j, points in anchors.items() if staves[j].get('system') == system
                 for q in points if not q.rest and q.bar == p.bar and q.time < last.time
                 and p.onset < q.onset < p.onset + p.length and abs(q.x - x) <= 2 * space]
        if beats:
            beat = min(beats, key=lambda q: abs(q.x - x))
            return replace(p, x=x, onset=beat.onset, length=p.onset + p.length - beat.onset)
    return first


def _upper_entry(symbol: dict, first: _Anchor, last: _Anchor, space: float,
                 bar: dict, points: list[_Anchor]) -> _Anchor:
    """Check the upper line when a wedge starts between two attacks."""
    x = symbol['x']
    if first.rest or x <= first.x + space:
        return first
    upper = [p for p in points if p.bar == first.bar and p.voice == 1 and not p.rest]
    start = next((p for p in upper if p.onset == first.onset and p.length == first.length), None)
    if not start:
        return first
    entry = next((p for p in upper if p.onset == start.onset + start.length
                  and p.time < last.time and x < p.x < symbol['x2']), None)
    if not entry:
        return first
    # A displaced lower notehead can hide the closer upper attack.
    if first.voice != 1 and entry.x - x < x - start.x:
        return entry
    if last.bar == first.bar and first.length == 0.5 and entry.length < last.length and last.length >= 1:
        # Use the end of an eighth-note pair when the wedge leads to a longer note.
        if abs(symbol['x2'] - last.x) < space and entry.x - x <= x - start.x + space:
            return entry
    # A new syllable can begin on the last shared quarter after a slur.
    if (symbol['mark'] == 'diminuendo' and last.bar == first.bar + 1 and start.length == entry.length == 1
            and entry.onset == max(p.onset for p in upper) and entry.x - x <= x - start.x + 1.5 * space):
        lyrics = {n['onset'] for n in bar['notes'] if n.get('lyric')}
        if start.onset not in lyrics and entry.onset in lyrics and all(
                any(p.voice == 2 and not p.rest and p.time == a.time and p.length == a.length for p in points)
                for a in (start, entry)):
            return entry
    return first


def _vector_start(i: int, symbol: dict, first: _Anchor, last: _Anchor, side: str, space: float,
                  levels: list, anchors: dict, staves: list, bar: dict, wedges: dict) -> _Anchor:
    """Use the vocal attack when a printed wedge starts between voices."""
    x = symbol['x']
    own = [p for p in anchors[i] if p.bar == first.bar and not p.rest and p.time < last.time]
    if first.rest:
        entry = [p for p in own if p.onset == first.onset + first.length and first.x < x < p.x <= x + 3 * space]
        return min(entry, key=lambda p: p.voice, default=first)
    # A moving part can mark the start of a hairpin during a sustained note.
    system = staves[i].get('system')
    if system is not None and abs(x - first.x) > 2 * space and last.bar <= first.bar + 1:
        peers = [(k, other, start) for k, group in wedges.items() if i != k and staves[k].get('system') == system
                 for other, start, *_ in group if other['mark'] == symbol['mark']
                 and abs(other['x'] - x) <= 3 * space and abs(other['x2'] - symbol['x2']) <= space]
        # An opening midway between two shared attacks can sit closer to the second attack on another staff.
        if first.x < x:
            times = {start.time for _, other, start in peers if not start.rest and abs(other['x'] - x) < space}
            for p in own:
                if (p.voice == first.voice and p.onset == first.onset + first.length and times == {p.time}
                        and 0 < p.x - x <= x - first.x + space):
                    return p
        if abs(x - first.x) > 3 * space:
            # If the next downbeat is closer, check for a held note in the preceding bar.
            beats = {p.time for k, _, start in peers for p in anchors[k] if not p.rest and p.time < last.time
                     and (p.bar == first.bar or (not first.onset and p.bar + 1 == first.bar))
                     and abs(p.x - x) < (1.5 if p.time == start.time else 1) * space}
            if len(beats) == 1:
                index, beat = beats.pop()
                for p in anchors[i]:
                    if (p.bar == index and p.voice == first.voice and not p.rest
                            and p.onset < beat < p.onset + p.length):
                        return replace(p, x=x, onset=beat, length=p.onset + p.length - beat)
    # A stem change can put the pickup chord in the other voice before a shared downbeat.
    if last.bar > first.bar and x - first.x > 2 * space:
        chord = [p for p in own if p.voice != first.voice and abs(p.x - x) < space]
        if len(chord) >= 2 and len({p.time for p in chord}) == 1:
            return replace(chord[0], voice=first.voice)
    if symbol['mark'] != 'diminuendo':
        return first
    # A wedge after a level above the staff can start on a sustained upper note.
    for level, attack, placement in levels:
        if (not attack.rest and placement == side and attack.bar == first.bar and attack.voice != first.voice
                and attack.onset < first.onset < attack.onset + attack.length
                and 0 <= x - level['x'] <= 4 * space and abs(level['y'] - symbol['y']) < space):
            return attack
    if first.length == 0.5:
        # Prefer the pickup when the opening is midway between two sung eighths.
        if last.bar == first.bar + 1 and not last.onset and first.x + space < x:
            sung = {n['onset'] for n in bar['notes'] if n.get('lyric')}
            for p in own:
                if (p.voice == first.voice and p.length == first.length and p.onset == first.onset + first.length
                        and first.onset in sung and p.onset in sung and 0 < p.x - x < x - first.x + 0.5 * space
                        and p.onset == max(q.onset for q in own)):
                    return p
        # A passing eighth in the lower voice can precede the next shared attack.
        if first.voice == 2 and x > first.x and any(
                p.voice == 1 and p.onset < first.onset < p.onset + p.length for p in own):
            entry = [p for p in own if p.onset == first.onset + first.length and 0 < p.x - x <= 3 * space]
            if len({p.voice for p in entry}) == 2:
                return min(entry, key=lambda p: p.voice)
        # Between two notes, prefer the beat with the new syllable.
        lyrics = {n['onset'] for n in bar['notes'] if n.get('lyric')}
        if first.onset.denominator == 2 and first.onset not in lyrics and abs(x - first.x) > space:
            adjacent = [p for p in own if p.voice == first.voice and p.onset.denominator == 1 and p.onset in lyrics
                        and abs(p.onset - first.onset) == first.length and abs(x - p.x) < abs(x - first.x) + space
                        and min(p.x, first.x) < x < max(p.x, first.x)]
            if adjacent:
                return adjacent[0]
    # The lower voice can sustain the next chord while the upper voice changes to eighth notes.
    if first.length == 1 and first.x + space < x and first.voice == 1:
        for p in own:
            if (p.voice == 2 and p.onset == first.onset + 1 and p.length >= 2
                    and 0 < p.x - x < x - first.x + space):
                return next((q for q in own if q.time == p.time and q.voice == 1), first)
    if first.length == 2 and first.x + 4 * space < x and last.bar == first.bar and last.onset == first.onset + 2:
        # Use the quarter in the moving part when the other part holds a half note.
        for j, points in anchors.items():
            if i == j or 'system' not in staves[i] or staves[i]['system'] != staves[j].get('system'):
                continue
            if any(p.bar == first.bar and p.onset == first.onset + 1 and p.length == 1
                   and not p.rest and abs(x - p.x) <= 3 * space for p in points):
                return replace(first, x=x, onset=first.onset + 1, length=Fraction(1))
    return first


def _pickup_level(first: _Anchor, points: list[_Anchor], bars: list[dict], edges: list,
                  x: float, space: float) -> _Anchor | None:
    """Check for a level between the first two syllables of a phrase."""
    if first.voice != 1 or first.x <= x:
        return None
    previous = {p.time: p for p in points if p.voice == first.voice and p.time < first.time}
    if len(previous) < 2:
        return None
    before, pickup = (previous[t] for t in sorted(previous)[-2:])
    if (pickup.rest or before.rest or pickup.bar != before.bar or pickup.x >= x
            or before.onset + before.length != pickup.onset):
        return None

    def syllable(p):
        return next((n['lyric'].strip() for n in bars[p.bar]['notes'] if n.get('lyric')
                     and n.get('voice', 1) == p.voice and n['onset'] == p.onset), '')

    ending, start, continuation = map(syllable, (before, pickup, first))
    if not (ending and start and continuation):
        return None
    # A capital after punctuation can start a word that continues over the barline.
    if (first.bar == pickup.bar + 1 and not first.onset and any(x < e < first.x for e in edges)
            and x - pickup.x < first.x - x and ending[-1] in '.!?:;)' and start[0].isupper()
            and continuation[0].islower()):
        return pickup
    # A level between the two notes of a pickup can start the pair after a longer syllable.
    if (first.bar == pickup.bar and pickup.onset + pickup.length == first.onset
            and before.length > pickup.length == first.length and abs(pickup.x + first.x - 2 * x) <= space
            and any(e > first.x for e in edges)
            and not any(p.bar == first.bar and p.onset > first.onset for p in points)):
        return pickup
    return None


def _phrase_level(first: _Anchor, points: list[_Anchor], bars: list[dict], staff: dict,
                  x: float, space: float) -> _Anchor:
    """Use the printed syllables to separate a phrase ending from the next entry."""
    if first.rest:
        return first
    pickup = _pickup_level(first, points, bars, staff.get('barlines', ()), x, space)
    if pickup is not None:
        return pickup
    if first.length >= 3 and x - first.x > 3 * space and any(
            n['onset'] == first.onset and (n.get('lyric') or '').rstrip().endswith((':', '!', '.'))
            for n in bars[first.bar]['notes']):
        for p in points:
            if (p.bar == first.bar and p.onset == first.onset + first.length and p.voice == first.voice
                    and not p.rest and 0 < p.x - x <= 8 * space
                    and any(n['onset'] == p.onset and n.get('lyric') for n in bars[p.bar]['notes'])):
                return p
    # A single voice can start a syllable just before the barline.
    if not first.onset and first.bar and first.x - x > 3 * space:
        previous = [p for p in points if p.bar == first.bar - 1 and not p.rest]
        if previous and len({p.voice for p in previous}) == 1:
            p = max(previous, key=lambda p: p.onset)
            if (p.length == 1 and 0 < x - p.x <= 2.5 * space and any(
                    n['onset'] == p.onset and n.get('lyric') for n in bars[p.bar]['notes'])):
                return p
    return first


def _sung_level(first: _Anchor, points: list[_Anchor], bars: list[dict], symbol: dict,
                staff: dict, space: float) -> _Anchor:
    """Check for a new syllable after a group of notes on one syllable."""
    x = symbol['x']
    # The attack of a tied chord can be farther from a level than its continuation.
    if not first.onset and first.bar and first.x - x > 3 * space:
        tied = {n['midi'] for n in bars[first.bar]['notes'] if 'midi' in n and n.get('tie_stop')
                and not n['onset'] and n.get('voice', 1) == first.voice}
        for p in points:
            if (p.bar == first.bar - 1 and p.voice == first.voice and p.length >= 3
                    and 0 < x - p.x < first.x - x + space and any(
                        n.get('tie_start') and n.get('midi') in tied and n['onset'] == p.onset
                        and n.get('voice', 1) == p.voice
                        for n in bars[p.bar]['notes'])):
                return p
    # A lower passing note under a whole note can precede a new syllable after the barline.
    if (not first.rest and first.voice == 2 and first.length == 2 and first.onset and first.x + 2 * space < x
            and any(x < e < x + 3 * space for e in staff.get('barlines', ()))
            and any(p.voice == 1 and p.bar == first.bar and not p.onset and p.length == 4 for p in points)
            and not any(n.get('lyric') and n['onset'] == first.onset for n in bars[first.bar]['notes'])):
        opening = [p for p in points if p.bar == first.bar + 1 and not p.rest and not p.onset]
        if (len({p.voice for p in opening}) == 2 and any(
                n.get('lyric') and not n['onset'] for n in bars[first.bar + 1]['notes'])):
            return min(opening, key=lambda p: p.voice)
    if first.rest or not first.onset or first.length > 1 or abs(x - first.x) > 1.5 * space:
        return first
    notes = bars[first.bar]['notes']
    if not any(n.get('lyric') and n['onset'] < first.onset for n in notes):
        return first
    if any(n.get('lyric') and n['onset'] == first.onset for n in notes):
        return first
    after = min((p for p in points if p.time > first.time), key=lambda p: (p.time, p.voice), default=None)
    if (not after or after.rest or not any(n.get('lyric') and n['onset'] == after.onset
                                           for n in bars[after.bar]['notes'])):
        return first
    if not any(p.voice != after.voice and not p.rest and p.time == after.time for p in points):
        return first
    if after.bar != first.bar:
        if (not after.onset and 0 < after.x - x <= 6 * space
                and any(x <= e <= x + 2.5 * space for e in staff.get('barlines', ()))
                and not any(p.voice == 2 and p.time == first.time for p in points)):
            return after
    elif after.length >= 2 and first.x + space < x < after.x and after.x - x <= 2.5 * space:
        return after
    return first


def _vector_dynamic_voice(first: _Anchor, last: _Anchor | None, side: str, points: list[_Anchor],
                          staff: dict, bar: dict, changing: bool = False, *, aligned: bool = False) -> _Anchor:
    """Use voice 1 for a shared attack or one line with downward stems."""
    current = [p for p in points if p.bar == first.bar]
    if first.rest or not current:
        return first
    upper = [p for p in current if p.voice == 1]
    shared = [p for p in upper if not p.rest and p.onset == first.onset]
    if shared:
        # A short wedge can follow the lower line while the upper note continues.
        if last and last.bar == first.bar and any(p.onset + p.length > last.onset for p in shared):
            tied = any(n.get('tie_stop') and n['onset'] == first.onset for n in bar['notes'])
            if tied or (side == 'below' and any(p.length >= 2 * first.length for p in shared)):
                return first
        return replace(first, voice=1)
    # A lower attack can give the beat of a change over a sustained upper line.
    if changing and side == 'above' and first.onset:
        # A new syllable can identify a separate entry under a held upper note.
        if any(not p.rest and p.onset < first.onset < p.onset + p.length for p in upper) and any(
                n.get('voice') == 2 and n['onset'] == first.onset and n.get('lyric')
                and any(c.isalpha() for c in n['lyric']) for n in bar['notes']):
            return first
        # The opening must line up with a lower note. The wedge continues into the next measure.
        if (aligned and last and last.bar == first.bar + 1 and last.onset and last.voice == 2 and not last.rest
                and any(not p.rest and p.onset < first.onset < p.onset + p.length for p in upper)
                and {n.get('voice', 1) for n in bar['notes'] if n['onset'] <= first.onset
                     and any(c.isalpha() for c in n.get('lyric') or '')} == {2}):
            return first
        # A passing eighth can mark the last half of a syllable that both voices release together.
        if (last and last.bar == first.bar and first.length == Fraction(1, 2)
                and first.onset + first.length == last.onset
                and any(not p.rest and p.onset < first.onset and p.onset + p.length == last.onset
                        and any(n['onset'] == p.onset and n.get('voice', 1) == 1 and n.get('lyric')
                                for n in bar['notes']) for p in upper)):
            return replace(first, voice=1)
        if last and any(p.onset == last.onset and p.bar == last.bar and not p.rest and p.voice == 1
                        for p in points) and last.bar > first.bar and first.length >= 2:
            return replace(first, voice=1)
        if last and last.bar == first.bar and any(first.onset < p.onset < last.onset for p in upper):
            return replace(first, voice=1)
        for p in upper:
            if (not p.rest and not p.onset and p.length >= 3 and p.length > first.onset
                    and any(q.voice == 2 and not q.rest and not q.onset for q in current)
                    and not any(n.get('tie_stop') and not n['onset'] for n in bar['notes'])):
                return replace(first, voice=1)
    if any(p.onset <= first.onset < p.onset + p.length for p in upper):
        return first

    # A rest above an independent lower entry can be absent from the timed events.
    gap = staff.get('gap', 0)
    left = min(p.x for p in current) - gap
    right = max(p.x for p in current) + gap
    timed = {p.x for p in current if p.rest}
    if any(left <= x <= right and x not in timed for x in staff.get('rest_x', ())):
        return first
    chord = [p for p in current if p.onset == first.onset and p.voice == 2 and not p.rest]
    if len(chord) > 1 or (not upper and len(current) > 1):
        return replace(first, voice=1)
    return first


def attach(staves: list[dict], staff_bars: dict[int, list[dict]], marks: list[dict]) -> list[dict]:
    """Add directions to the source bars. Return one JSON record per printed mark.

    Staff and bar indices start at zero on each page. Each bar index is local to its staff.
    Onsets use quarter notes from the start of the bar. A full hairpin has two timed directions.
    A continuation that ends on the first chord has no local onset. Keep its tip in the page record.
    """
    detected = []
    if not marks:
        return detected
    anchors = {i: _anchors(bars) for i, bars in staff_bars.items()}
    spans = {}
    seen = set()
    wedges = {}
    events = []
    below_choir = _levels_below_choir(staves, marks)
    for symbol in sorted(marks, key=lambda m: (m['x'], m['y'])):
        mark = symbol['mark']
        # The text reader and the glyph reader can both report the same word.
        if mark in WORDS and 'box' not in symbol and any(
                m['mark'] == mark and 'box' in m and m['box'][0] <= symbol['x'] <= m['box'][2]
                and m['box'][1] <= symbol['y'] <= m['box'][3] for m in marks):
            continue
        if mark not in LEVELS and mark not in WORDS and mark not in HAIRPINS:
            continue
        owner = _owner(staves, symbol, marks, anchors, below_choir)
        if owner is None:
            continue
        i, side, space = owner
        points = anchors.get(i)
        if not points:
            continue
        x = float(symbol['x'])
        if mark in HAIRPINS:
            x2 = float(symbol['x2'])
            pair = _span(points, x, x2, space, staves[i]) if x2 > x else None
            if pair is not None:
                if side == 'above' and 'rows' in staves[i]:
                    pair = _upper_span(points, pair, x, x2, space)
                elif side == 'above':
                    pair = _upper_vector_span(points, pair, x, space)
                wedges.setdefault(i, []).append((symbol, *pair, side, space))
        elif 'pass_number' in symbol:
            first = min(points, key=lambda p: (p.time, p.voice))
            events.append((i, symbol, first, None, side, space))
        elif symbol.get('repeat'):
            first = _end(staff_bars[i])
            if first is not None:
                events.append((i, symbol, first, None, side, space))
        else:
            first = _nearest(points, symbol, staves[i], space)
            if mark in LEVELS and 'rows' not in staves[i]:
                first = _phrase_level(first, points, staff_bars[i], staves[i], x, space)
                if side == 'below':
                    first = _sung_level(first, points, staff_bars[i], symbol, staves[i], space)
            events.append((i, symbol, first, None, side, space))
    _align_levels(events, staves, anchors)
    _align_wedges(wedges, staves, anchors)
    _parallel_levels(events, wedges, staves)
    for i, group in wedges.items():
        if 'rows' in staves[i]:
            _upper_swells(group, anchors[i])
        else:
            _full_bar_swells(group, staves[i].get('barlines', []), anchors[i])
            if len(group) >= 2:
                system = staves[i].get('system')
                peers = [(a[0], b[0]) for k, pairs in wedges.items()
                         if k != i and system is not None and staves[k].get('system') == system
                         for a, b in zip(pairs, pairs[1:])]
                _tied_swells(group, staff_bars[i], staves[i].get('barlines', []), peers)
        _swells(group, 'rows' in staves[i])
        levels = [(m, a, side) for j, m, a, _, side, _ in events
                  if j == i and m['mark'] in LEVELS and not m.get('repeat')]
        for symbol, first, last, side, space in group:
            if first.rest and 'rows' in staves[i]:
                first = _rest_start(i, symbol, first, last, space, staves, anchors)
                # A rest can separate the printed level from the first sung triplet.
                for level, attack, placement in levels:
                    if (placement == side and attack.voice == first.voice and attack.bar == first.bar
                            and attack.onset == first.onset + first.length and not attack.rest
                            and abs(level['x'] - symbol['x']) < 2 * space
                            and 0 < attack.x - symbol['x'] <= 5 * space and attack.time < last.time):
                        first = attack
                        break
            if 'rows' in staves[i] and symbol['mark'] == 'diminuendo':
                first, last = _after_fortissimo(symbol, first, last, side, space, levels, anchors[i])
            end = _target_level(symbol, first, last, side, space, levels, anchors[i], staves[i])
            if first.rest and end.rest and 'rows' not in staves[i]:
                end = _rest_release(symbol, first, end, space, staves[i], anchors[i])
            if 'rows' in staves[i]:
                # A later level cannot extend a wedge past the start of the opposite wedge.
                if end.time > last.time and any(
                        m['mark'] != symbol['mark'] and start.time == last.time and start.voice == first.voice
                        and position == side and 0 < m['x'] - symbol['x2'] < 4 * space
                        and abs(m['y'] - symbol['y']) < space
                        for m, start, _, position, _ in group):
                    end = last
                end = _peak(symbol, first, end, side, space, group, levels, anchors[i])
            end = _choir_tip(i, symbol, first, end, space, wedges, staves, anchors)
            if 'rows' not in staves[i] and symbol['mark'] == 'crescendo':
                end = _sustained_peak(i, symbol, first, end, space, staves, anchors)
            if 'rows' in staves[i]:
                if symbol['mark'] == 'diminuendo':
                    first, end = _slurred_fall(staff_bars[i], anchors[i], first, end, symbol, space,
                                               staves[i].get('barlines', ()))
                end = _phrase_tip(staff_bars[i], anchors[i], first, end, symbol['x2'], space)
                if side == 'above' and symbol['mark'] == 'diminuendo':
                    first, end = _scanned_choir_fall(i, symbol, first, end, space, staves, anchors, staff_bars)
                    # A later taper on a sustained note can start with an attack in the accompaniment.
                    if (not first.rest and first.length >= 4 and first.bar < end.bar
                            and symbol['x'] - first.x > 5.5 * space
                            and any(s == side and a.time == first.time and m['mark'] in ('ff', 'fff')
                                    and abs(m['x'] - first.x) < space for m, a, s in levels)):
                        first = _moving_start(i, symbol, first, end, space, anchors, staves, wedges)
            # An upper wedge can start on a chord and end during a held soprano note.
            if (side == 'above' and first.voice != 1 and first.bar == end.bar
                    and any(p.voice == 1 and not p.rest and p.time == first.time
                            and abs(p.x - first.x) < 0.35 * space and p.length == 2 * first.length
                            and end.onset == first.onset + first.length
                            for p in anchors[i])):
                # A fermata on the next soprano note can mark the end of the diminuendo.
                if symbol['mark'] == 'diminuendo' and symbol['x2'] > end.x + space:
                    notes = staff_bars[i][end.bar]['notes']
                    for p in anchors[i]:
                        if (p.voice == 1 and p.bar == end.bar and p.onset == first.onset + 2 * first.length
                                and 0 < p.x - symbol['x2'] < 2 * space and not p.rest
                                and any(n.get('fermata') and n.get('voice', 1) == 1 and n['onset'] == p.onset
                                        for n in notes)):
                            end = p
                            break
                end = replace(end, voice=1)
            if 'rows' not in staves[i]:
                if symbol['mark'] == 'crescendo':
                    first, end = _sung_rise(first, end, symbol, space, anchors[i],
                                            staff_bars[i][first.bar], levels, group)
                else:
                    end = _fall_before_barline(symbol, first, end, side, space, levels, staves[i], anchors[i], group)
                end = _tied_target(end, symbol, levels, staff_bars[i], space)
                end = _held_note_tip(i, symbol, first, end, space, staves, anchors, wedges)
                start = _vector_start(i, symbol, first, end, side, space, levels, anchors, staves,
                                      staff_bars[i][first.bar], wedges)
                if start == first:
                    start = _moving_start(i, symbol, first, end, space, anchors, staves, wedges)
                if start == first and side == 'above':
                    start = _upper_entry(symbol, first, end, space, staff_bars[i][first.bar], anchors[i])
                if start != first:
                    first = start
                    end = replace(end, voice=first.voice)
                if symbol['mark'] == 'crescendo':
                    voice = 2 if _lower_wedge(symbol, first, side, anchors[i], group) else first.voice
                    end = _final_chord_release(symbol, first, end, space, levels, staves[i], staff_bars[i], voice)
                else:
                    end = _section_release(symbol, first, end, space, staves[i], anchors[i])
            if end.voice != first.voice:
                first = replace(first, voice=end.voice)
            events.append((i, symbol, first, end, side, space))
    _vector_tips(events, staves, anchors)
    _continued_wedges(events, staves, staff_bars)
    _choir_targets(events, staves, anchors)
    _levels_before_rest(events, staves)
    _cadence_levels(events, staves, anchors)
    _release_levels(events, staves, anchors)
    _choir_releases(events, staves, anchors)
    _before_tie(events, staves, staff_bars)
    _choir_piano_wedges(events, staves, anchors, staff_bars)
    _separate_choir_level(events, staves, anchors)
    tips = _opening_tips(events, staves)
    for j, (i, symbol, first, last, side, space) in enumerate(events):
        bars = staff_bars[i]
        mark = symbol['mark']
        record = dict(mark=mark, staff=i, placement=side, x=float(symbol['x']), y=float(symbol['y']))
        if last is not None:
            record.update(x2=float(symbol['x2']), end_bar=last.bar, end_onset=float(last.onset))
        identity = (i, side, first.time, mark, last.time if last else None, symbol.get('pass_number'))
        if identity in seen:
            continue
        seen.add(identity)
        # A tied note can end just before a rest on the new page. Its level closes the preceding wedge.
        tip = symbol.get('leading_tip')
        if (tip and 'rows' in staves[i] and staves[i].get('system') == 0 and first.time == (0, 0)
                and not first.rest and first.length <= 1 and abs(first.x - symbol['x']) < space
                and 0.5 * space < first.x - tip['x2'] < 2 * space
                and any(p.rest and p.voice == first.voice and p.time == (0, first.length) for p in anchors[i])
                and not any(abs(other['x2'] - tip['x2']) < space for other, *_ in wedges.get(i, ()))):
            detected.append(dict(tip, mark='diminuendo', continuation=True, staff=i, placement=side,
                                 bar=0, voice=first.voice, end_bar=0, end_onset=0.0))
        if j in tips:
            # The preceding page already ends this wedge at the barline.
            record.update(continuation=True, bar=first.bar, voice=first.voice,
                          end_bar=first.bar, end_onset=float(first.onset))
            detected.append(record)
            continue
        if 'rows' not in staves[i]:
            if last and _lower_wedge(symbol, first, side, anchors[i], wedges[i]):
                first = replace(first, voice=2)
            elif first.voice == 2:
                solo = (not last and side == 'above' and not first.onset and i > 0
                        and staves[i - 1].get('system') == staves[i].get('system')
                        and not any(p.voice == 1 and p.bar == first.bar for p in anchors[i])
                        and any(p.voice == 1 and not p.rest for p in anchors[i])
                        and any(p.rest and p.time == first.time and abs(p.x - first.x) < space
                                for p in anchors.get(i - 1, ())))
                if not solo:
                    first = _vector_dynamic_voice(first, last, side, anchors[i], staves[i], bars[first.bar],
                                                  changing=last is not None or mark in WORDS,
                                                  aligned=abs(symbol['x'] - first.x) <= 0.5 * space)
        record.update(bar=first.bar, onset=float(first.onset), voice=first.voice)
        direction = dict(mark=mark, placement=side, voice=first.voice, onset=first.onset)
        if mark in LEVELS and 'prefix' in symbol:
            prefix = record['prefix'] = symbol['prefix']
            bars[first.bar].setdefault('markings', []).append(
                dict(mark=prefix['mark'], text=prefix['text'], onset=first.onset, voice=first.voice, placement=side))
        if mark in LEVELS and symbol.get('parentheses'):
            direction['parentheses'] = record['parentheses'] = True
        if 'pass_number' in symbol:
            direction['pass_number'] = record['pass_number'] = symbol['pass_number']
        if mark in WORDS:
            if symbol.get('text'):
                record['text'] = direction['text'] = word_text(symbol)
                # Keep the extent of the change separate from its name. Print both as one instruction.
                suffix = symbol.get('suffix')
                if isinstance(suffix, str) and re.fullmatch(r'al fine[.!]?', suffix, re.I):
                    record['suffix'] = suffix
                    direction['text'] += ' ' + suffix
            if 'box' in symbol:
                record['box'] = list(map(float, symbol['box']))
        if last is not None:
            # Place the printed modifier with its hairpin in the same voice.
            modifier = symbol.get('modifier')
            if isinstance(modifier, str) and modifier.lower() == 'poco':
                record['modifier'] = modifier
                bars[first.bar].setdefault('markings', []).append(
                    dict(mark='poco', text=modifier, onset=first.onset, voice=first.voice, placement=side))
            # MusicXML distinguishes simultaneous wedges by number within each part.
            used = {n for start, end, n in spans.get(i, ()) if start < last.time and first.time < end}
            number = next(n for n in range(1, len(used) + 2) if n not in used)
            spans.setdefault(i, []).append((first.time, last.time, number))
            direction['number'] = number
            # Keep the detected downbeat in the page coordinates. Put the stop before a repeat boundary
            # so each pass closes the hairpin, even when playback skips the first ending.
            stop_bar, stop_onset = last.time
            if first.bar < stop_bar and not stop_onset:
                previous, following = bars[stop_bar - 1], bars[stop_bar]
                if (following.get('ending_start') or following.get('repeat_forward')
                        or previous.get('repeat_backward') or previous.get('ending_stop')):
                    release = _end([previous])
                    if release is not None:
                        stop_bar -= 1
                        stop_onset = release.onset
            stop = dict(direction, mark=mark + '-stop', onset=stop_onset)
            bars[stop_bar].setdefault('dynamics', []).append(stop)
        bars[first.bar].setdefault('dynamics', []).append(direction)
        detected.append(record)
    for i in anchors:
        for bar in staff_bars.get(i, ()):
            if 'dynamics' in bar:
                bar['dynamics'].sort(key=lambda d: (d['onset'], not d['mark'].endswith('-stop')))
    return sorted(detected, key=lambda m: (m['staff'], m['bar'], m.get('onset', 0)))
