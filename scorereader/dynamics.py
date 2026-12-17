"""Assign printed dynamics to staff events without changing note timing."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

LEVELS = frozenset({
    'p', 'pp', 'ppp', 'pppp', 'ppppp', 'pppppp', 'f', 'ff', 'fff', 'ffff', 'fffff', 'ffffff',
    'mp', 'mf', 'fp', 'pf', 'sf', 'sfp', 'sfpp', 'sfz', 'sfzp', 'sffz', 'fz', 'rf', 'rfz', 'n',
})
WORDS = frozenset({'cresc.', 'decresc.', 'dim.'})
HAIRPINS = frozenset({'crescendo', 'diminuendo'})


@dataclass(frozen=True)
class _Anchor:
    bar: int
    onset: Fraction
    voice: int
    x: float

    @property
    def time(self) -> tuple[int, Fraction]:
        return self.bar, self.onset


def _anchors(bars: list[dict]) -> list[_Anchor]:
    points = []
    for i, bar in enumerate(bars):
        for event in (*bar['notes'], *bar.get('rests', ())):
            if 'x' in event and event.get('length', 0) > 0:
                points.append(_Anchor(i, Fraction(event['onset']), int(event.get('voice', 1)), float(event['x'])))
    return points


def _staff(staves: list[dict], symbol: dict) -> tuple[int, str, float] | None:
    x, y = symbol['x'], symbol['y']
    choices = []
    for i, staff in enumerate(staves):
        if symbol.get('staff', i) != i:
            continue
        lines = staff['rows'] if 'rows' in staff else staff['lines']
        space = (lines[4] - lines[0]) / 4
        if space <= 0 or not staff['x0'] - 2 * space <= x <= staff['x1'] + 2 * space:
            continue
        side = 'above' if y < lines[2] else 'below'
        if symbol.get('placement', side) != side:
            continue
        distance = abs(y - lines[2]) / space
        if distance <= 12:
            choices.append((distance, i, side, space))
    if choices:
        _, i, side, space = min(choices)
        return i, side, space
    return None


def _span(points: list[_Anchor], x: float, x2: float, space: float) -> tuple[_Anchor, _Anchor] | None:
    # A wedge can cross a barline. Both ends must stay in the same ABC voice.
    pairs = []
    for voice in sorted({p.voice for p in points}):
        own = [p for p in points if p.voice == voice]
        left = min(own, key=lambda p: abs(p.x - x))
        right = min(own, key=lambda p: abs(p.x - x2))
        if left.time >= right.time:
            # Short wedges can fit between a note and its neighbor.
            earlier = [p for p in own if p.time < right.time]
            later = [p for p in own if p.time > left.time]
            alternatives = []
            if earlier:
                alternatives.append((min(earlier, key=lambda p: abs(p.x - x)), right))
            if later:
                alternatives.append((left, min(later, key=lambda p: abs(p.x - x2))))
            if not alternatives:
                continue
            left, right = min(alternatives, key=lambda pair: abs(pair[0].x - x) + abs(pair[1].x - x2))
        if left.x < right.x and max(abs(left.x - x), abs(right.x - x2)) <= max(6 * space, x2 - x):
            pairs.append((abs(left.x - x) + abs(right.x - x2), left, right))
    if pairs:
        _, first, last = min(pairs, key=lambda pair: pair[0])
        return first, last
    return None


def attach(staves: list[dict], staff_bars: dict[int, list[dict]], marks: list[dict]) -> list[dict]:
    """Add directions to the source bars. Return one JSON record per printed mark.

    Staff and bar indices start at zero on each page. Each bar index is local to its staff.
    Onsets use quarter notes from the start of the bar. A hairpin has two timed directions.
    """
    detected = []
    anchors = {}
    spans = {}
    seen = set()
    for symbol in sorted(marks, key=lambda m: (m['x'], m['y'])):
        mark = symbol['mark']
        if mark not in LEVELS and mark not in WORDS and mark not in HAIRPINS:
            continue
        owner = _staff(staves, symbol)
        if owner is None:
            continue
        i, side, space = owner
        bars = staff_bars.get(i, [])
        if i not in anchors:
            anchors[i] = _anchors(bars)
        points = anchors[i]
        if not points:
            continue
        x = float(symbol['x'])
        record = dict(mark=mark, staff=i, placement=side, x=x, y=float(symbol['y']))
        if mark in HAIRPINS:
            x2 = float(symbol['x2'])
            pair = _span(points, x, x2, space) if x2 > x else None
            if pair is None:
                continue
            first, last = pair
            record.update(x2=x2, end_bar=last.bar, end_onset=float(last.onset))
        else:
            first = min(points, key=lambda p: (abs(p.x - x), p.voice, p.time))
            last = None
        identity = (i, side, first.time, mark, last.time if last else None)
        if identity in seen:
            continue
        seen.add(identity)
        record.update(bar=first.bar, onset=float(first.onset), voice=first.voice)
        direction = dict(mark=mark, placement=side, voice=first.voice, onset=first.onset)
        if last is not None:
            # MusicXML distinguishes simultaneous wedges by number within each part.
            used = {n for start, end, n in spans.get(i, ()) if start < last.time and first.time < end}
            number = next(n for n in range(1, len(used) + 2) if n not in used)
            spans.setdefault(i, []).append((first.time, last.time, number))
            direction['number'] = number
            stop = dict(direction, mark=mark + '-stop', onset=last.onset)
            bars[last.bar].setdefault('dynamics', []).append(stop)
        bars[first.bar].setdefault('dynamics', []).append(direction)
        detected.append(record)
    for i in anchors:
        for bar in staff_bars.get(i, ()):
            if 'dynamics' in bar:
                bar['dynamics'].sort(key=lambda d: (d['onset'], not d['mark'].endswith('-stop')))
    return sorted(detected, key=lambda m: (m['staff'], m['bar'], m['onset']))
