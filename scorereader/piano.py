"""Read chords on the smaller piano staves below a choir."""
from __future__ import annotations

from collections import defaultdict
from statistics import median

import cv2
import numpy as np


def reduced_pairs(staves: list[dict], clefs: list[str], *, include_treble: bool = False) -> list[tuple[int, int]]:
    groups = defaultdict(list)
    for i, staff in enumerate(staves):
        groups[staff['system']].append(i)
    pairs = []
    for group in groups.values():
        if len(group) < 5:
            continue
        upper, lower = group[-2:]
        scale = median(staves[i]['space'] for i in group[:-2])
        a, b = staves[upper]['space'], staves[lower]['space']
        if (max(a, b) < 0.92 * scale and abs(a - b) < 0.06 * scale
                and clefs[upper] == 'G' and (clefs[lower] == 'F' or include_treble and clefs[lower] == 'G')):
            pairs.append((upper, lower))
    return pairs


def _small_bass_clef(bare, staff, edge):
    """Check the curve and both dots of a bass clef immediately before a barline."""
    space, top = staff['space'], staff['rows'][0]
    left, first = round(edge - 3.2 * space), round(top)
    if left < 0 or first < 0 or space < 10:
        return False
    tile = bare[first:round(top + 3.5 * space), left:round(edge - 0.18 * space)]
    if not tile.size:
        return False
    _, labels, stats, centers = cv2.connectedComponentsWithStats(tile)
    dots = []
    curves = []
    for i, (a, b, w, h, area) in enumerate(stats[1:], 1):
        dx, dy = (edge - left - centers[i, 0]) / space, (centers[i, 1] + first - top) / space
        if (0.23 < dx < 1.15 and 0.15 * space < w < 0.48 * space
                and 0.15 * space < h < 0.6 * space and area > 0.43 * w * h):
            dots.append((dx, dy))
        if (1.05 * space < w < 1.93 * space and 1.65 * space < h < 2.75 * space
                and 0.08 * space < b < 0.6 * space and 0.23 < area / (w * h) < 0.65):
            # A round first stroke lies on the fourth line. The curve turns down on the right.
            mark = labels[b:b + h, a:a + w] == i
            if (mark[h // 4:h // 2, :w // 3].mean() > 0.42
                    and mark[h // 2:h * 3 // 4, -w // 3:].mean() > 0.36
                    and mark[h // 2:, :w // 3].mean() < 0.12):
                curves.append((edge - left - a - w) / space)
    return any(0.39 < y < 0.89 and 1.1 < v < 1.65 and abs(x - u) < 0.15 and 0 < c - x < 0.5
               for x, y in dots for u, v in dots for c in curves)


def bass_changes(layers, pairs, clefs, bars, heads):
    """Find a change to bass clef on the lower staff of a piano reduction."""
    changes = {}
    for _, i in pairs:
        if clefs[i] != 'G':
            continue
        staff = layers['staves'][i]
        space, top = staff['space'], staff['rows'][0]
        for edge in sorted(bars[i]):
            if not staff['x0'] + 6 * space < edge < staff['x1'] - 2 * space:
                continue
            if not _small_bass_clef(layers['bare'], staff, edge):
                continue
            changes[i] = edge
            # The first stroke in the clef can look like an open note.
            heads[:] = [n for n in heads if not (
                n['staff'] == i and n['hollow'] and not n.get('stems') and n.get('sign') is None
                and 0.8 * space < edge - n['cx'] < 2.6 * space and top < n['cy'] < top + 1.8 * space)]
            break
    return changes


def held_bass(bar, above, space):
    """Check the entry over a held bass note against the notes in the choir."""
    if len(bar) < 3 or any(n.get('rest') or n.get('tie_start') or n.get('tie_stop') for n in bar):
        return
    low, *line = bar
    if (low['onset'] or low['length'] != 4 or not low['head']['hollow'] or low['head']['stems']
            or line[0]['onset'] != 4 or any(n['voice'] != 1 or n['place'] <= low['place']
                                            or not _shared_stem([n], 1) for n in line)
            or any(a['onset'] + a['length'] != b['onset'] for a, b in zip(line, line[1:]))):
        return
    shift = line[-1]['onset'] + line[-1]['length'] - 4
    if not 0 < shift < 4:
        return
    if all(any(abs(a['x'] - n['x']) < 0.7 * space and a['onset'] == n['onset'] - shift
               for a in above) for n in line):
        low['voice'] = 2
        for n in line:
            n['onset'] -= shift


def _shared_stem(group: list[dict], voice: int) -> bool:
    """Check that a note or chord has a single printed stem."""
    stems = set()
    for note in group:
        found = (note.get('head') or {}).get('stems', ())
        if (note.get('rest') or note['voice'] != voice or len(found) != 1
                or note.get('tie_start') or note.get('tie_stop')
                or note.get('slur_start') or note.get('slur_stop')):
            return False
        stem = found[0]
        if stem.get('end') is None or stem['direction'] != ('up' if voice == 1 else 'down'):
            return False
        stems.add((stem['x'], stem['end'], note['length']))
    return len(stems) == 1


def _tied_chord(previous: list[dict], groups: list[list[dict]]) -> None:
    """Keep the tied pitch and its new chord in the same voice."""
    if not previous or len(groups[0]) < 2 or groups[0][0]['onset'] != 0:
        return
    stop = [n for n in groups[0] if (n.get('head') or {}).get('tie_stop')]
    if len(stop) != 1 or stop[0].get('midi') is None:
        return
    end = max(n['onset'] + n['length'] for n in previous)
    start = [n for n in previous if n.get('midi') == stop[0]['midi'] and n['onset'] + n['length'] == end
             and (n.get('head') or {}).get('tie_start')]
    if len(start) != 1 or start[0]['voice'] != 1 or start[0].get('tie_start'):
        return
    move = []
    for group in groups:
        if not _shared_stem(group, 2):
            if not _shared_stem(group, 1):
                return
            break
        move.extend(group)
    if not move:
        return
    for note in move:
        note['voice'] = 1
    start[0]['tie_start'] = stop[0]['tie_stop'] = True


def _between_upstems(previous: list[dict], groups: list[list[dict]], following: list[dict]) -> bool:
    """Check for a single piano line that changes stem direction for one bar."""
    if (not previous or len(groups[0]) < 2 or groups[0][0]['onset'] != 0
            or not all(_shared_stem(group, 2) for group in groups)):
        return False
    end = max(n['onset'] + n['length'] for n in previous)
    before = [n for n in previous if n['onset'] + n['length'] == end]
    after = [n for n in following if n['onset'] == 0]
    # The scan can place the same stem one pixel apart on adjacent heads.
    return bool(after) and all(_shared_stem([n], 1) for n in before + after)


def _inner_half(groups: list[list[dict]]) -> bool:
    """Separate a downstem between a whole chord and a displaced inner half note."""
    if [len(g) for g in groups] != [2, 1, 1] or any('place' not in n or 'x' not in n for g in groups for n in g):
        return False
    high, low = sorted(groups[0], key=lambda n: -n['place'])
    first, second = groups[1][0], groups[2][0]
    if (high['onset'] != 0 or high['length'] != 4 or low['length'] != 2 or low['voice'] != 1
            or first['onset'] != 4 or second['onset'] != 6 or first['length'] != 2 or second['length'] != 2
            or high['place'] - first['place'] != 1 or min(first['place'], second['place']) <= low['place']
            or not _shared_stem([low], 1) or not all(_shared_stem([n], 2) for n in (first, second))):
        return False
    head = low['head']
    kind = (head.get('notenet') or {}).get('kind')
    upper = high.get('head') or {}
    if kind is None or len(kind) < 3 or kind[2] < 0.85 or not {'x0', 'x1', 'cy'} <= head.keys():
        return False
    width = head['x1'] - head['x0']
    stem = first['head']['stems'][0]
    # A downstem that continues below the lower whole note can also look like its upstem.
    if (not head.get('hollow') or not upper.get('hollow')
            or upper.get('stems') or abs(high['x'] - low['x']) > 0.15 * width
            or not 0.6 * width < first['x'] - high['x'] < 1.2 * width
            or abs(stem['x'] - head['x1']) > 0.25 * width or stem['end'] < head['cy'] + 0.4 * width):
        return False
    head.update(stems=[], tails={})
    high['voice'] = 1
    low['length'] = high['length']
    first['onset'] = high['onset']
    second['onset'] = first['length']
    return True


def _displaced_wholes(groups: list[list[dict]]) -> bool:
    """Start a whole chord with an adjacent upper note when their heads would touch."""
    moving = groups[:1] + groups[2:]
    if len(groups) < 3 or len(groups[1]) < 2 or any(len(g) != 1 for g in moving):
        return False
    chord = groups[1]
    melody = [g[0] for g in moving]
    first = melody[0]
    if any(n.get('rest') or not n.get('head') or n.get('place') is None or n.get('x') is None
           for n in melody + chord):
        return False
    if (first['onset'] != 0 or sum(n['length'] for n in melody) != 4
            or any(a['onset'] + a['length'] != b[0]['onset'] for g, b in zip(groups, groups[1:]) for a in g)
            or any(n['voice'] != 1 or len(n['head'].get('stems', ())) != 1
                   or n['head']['stems'][0]['direction'] != 'up' for n in melody)
            or any(n['length'] != 4 or not n['head'].get('hollow') or n['head'].get('stems') for n in chord)):
        return False
    high = max(chord, key=lambda n: n['place'])
    head = high['head']
    width = head.get('x1', 0) - head.get('x0', 0)
    if (first['place'] - high['place'] != 1 or not 0.5 * width < high['x'] - first['x'] < 1.2 * width
            or any(abs(n['x'] - high['x']) > 0.2 * width for n in chord)
            or melody[1]['x'] - high['x'] < width):
        return False
    for note in chord:
        note.update(onset=first['onset'], voice=2)
    for note in melody[1:]:
        note['onset'] -= 4
    return True


def normalize_chord_voice(bars: list[list[dict]]) -> None:
    """Keep a piano chord in voice 1 when only the stem direction changes."""
    for i, bar in enumerate(bars):
        columns = defaultdict(list)
        for note in bar:
            columns[note['onset']].append(note)
        groups = [columns[t] for t in sorted(columns)]
        if len(groups) < 2 or _inner_half(groups) or _displaced_wholes(groups):
            continue
        if i and all(n['onset'] + n['length'] == group[0]['onset']
                     for prev, group in zip(groups, groups[1:]) for n in prev):
            if i + 1 < len(bars) and _between_upstems(bars[i - 1], groups, bars[i + 1]):
                for note in bar:
                    note['voice'] = 1
                continue
            _tied_chord(bars[i - 1], groups)
        first = len(groups)
        while first and len(groups[first - 1]) >= 2 and _shared_stem(groups[first - 1], 2):
            first -= 1
        if first == 0 or first == len(groups):
            continue
        lead = groups[first - 1]
        if (any(n['onset'] + n['length'] > lead[0]['onset'] for group in groups[:first - 1] for n in group)
                or any(n['onset'] + n['length'] != group[0]['onset']
                       for prev, group in zip(groups[first - 1:], groups[first:]) for n in prev)):
            continue
        shared_rest = (len(lead) == 2 and all(n.get('rest') for n in lead)
                       and {n['voice'] for n in lead} == {1, 2} and lead[0]['length'] == lead[1]['length'])
        if shared_rest:
            if first < 2 or any(n['voice'] != 1 or n.get('rest') or n['onset'] + n['length'] != lead[0]['onset']
                                for n in groups[first - 2]):
                continue
        elif first != 1 or len(lead) < 2 or not _shared_stem(lead, 1):
            continue
        for column in groups[first:]:
            for note in column:
                note['voice'] = 1


def _rings(ink: np.ndarray, staff: dict):
    space = staff['space']
    pad = round(space)
    half = round(0.55 * space)
    left = max(0, int(staff['x0']))
    right = int(staff['x1'])
    y, x = np.mgrid[-half:half+1, -pad:pad+1] / space
    # A whole note has thick sides and a narrow, tilted opening.
    oval = (x / 0.69)**2 + (y / 0.45)**2 <= 1
    hole = ((x - 0.22 * y) / 0.25)**2 + (y / 0.36)**2 < 1
    for place in range(-8, 9):
        cy = round(staff['rows'][2] - place * space / 2)
        # A staff line crosses a note on a line. Only the inner edge of the first outside space has a line.
        lines = np.abs(y) <= 0.08
        if place % 2:
            lines = np.abs(np.abs(y) - 0.5) <= 0.08
            if abs(place) == 5:
                lines &= place * y > 0
            elif abs(place) > 5:
                lines[:] = False
        model = ((oval & ~hole) | lines).astype(np.uint8)
        image = ink[max(0, cy - half - 2):cy + half + 3, left:right]
        if image.shape[0] < model.shape[0] or image.shape[1] < model.shape[1]:
            continue
        scores = cv2.matchTemplate(image, model, cv2.TM_CCOEFF_NORMED).max(axis=0)
        peaks = cv2.dilate(scores[None], np.ones((1, pad), np.uint8))[0]
        for i in np.flatnonzero((scores >= 0.725) & (peaks == scores)):
            yield int(i) + left + pad, place, float(scores[i])


def _held_ring(heads, candidates, staff, x, place, space):
    """Look for a whole note above four moving quarters and the same pitch in the next chord."""
    ends = [u for i, u, p, _ in candidates if i == staff and p == place and 8 * space < u - x < 30 * space]
    if not ends:
        return False
    stop = min(ends)
    if not any(i == staff and p < place and abs(u - stop) < 1.55 * space for i, u, p, _ in candidates):
        return False
    lower = sorted((h for h in heads if h['staff'] == staff and x - space < h['cx'] < stop - 1.6 * space),
                   key=lambda h: h['cx'])
    if (len(lower) != 4 or abs(lower[0]['cx'] - x) > 0.3 * space or place - round(lower[0]['place']) < 2
            or any(h['hollow'] or h.get('dot') or h['place'] >= place or len(h['stems']) != 1
                   or h['stems'][0]['direction'] != 'down' or any(h.get('tails', {}).values()) for h in lower)):
        return False
    steps = np.diff([h['cx'] for h in lower])
    return min(steps) > 1.6 * space and max(steps) < 1.5 * min(steps)


def whole_notes(layers: dict, heads: list[dict], pairs: list[tuple[int, int]]) -> list[dict]:
    """Recover whole notes when staff lines or ties divide the openings in a chord."""
    staves = layers['staves']
    added = []
    for pair in pairs:
        candidates = [(i, x, p, score) for i in pair for x, p, score in _rings(layers['ink'], staves[i])]
        for i, x, place, score in candidates:
            staff = staves[i]
            space = staff['space']
            # Require a second whole note in the same column. A single rest can resemble a ring.
            chord = any(abs(x - x2) < 0.35 * space and (j != i or abs(p2 - place) >= 2)
                        and max(score, score2) >= 0.80 for j, x2, p2, score2 in candidates)
            if not chord and not (i == pair[0] and score >= 0.78
                                  and _held_ring(heads, candidates, i, x, place, space)):
                continue
            if any(h['staff'] == i and abs(h['cx'] - x) < space and abs(h['place'] - place) < 0.8
                   for group in (heads, added) for h in group):
                continue
            y = staff['rows'][2] - place * space / 2
            w, h = round(0.68 * space), round(0.46 * space)
            added.append(dict(staff=i, cx=x, cy=y, place=place, x0=x-w, y0=round(y)-h, x1=x+w, y1=round(y)+h,
                              hollow=True, hole=0.2, stems=[], tails={}, ledgers=[], sign=None, dot=False))
    return added


def _seconds(ink: np.ndarray, staff: dict):
    """Find adjacent half notes on opposite sides of a shared up-stem."""
    space = staff['space']
    pad = round(1.35 * space)
    left, right = max(0, int(staff['x0'])), int(staff['x1'])
    y, x = np.mgrid[-pad:pad+1, -pad:pad+1] / space
    shape = (abs(x) < 0.1) & (y < 0.1)
    # Both tilted openings must agree with the local staff size.
    for side in (-1, 1):
        dx, dy = x - side * 0.51, y + (side + 1) / 4
        u, v = 0.87 * dx - 0.50 * dy, 0.50 * dx + 0.87 * dy
        ring = (u / 0.64)**2 + (v / 0.34)**2 < 1
        hole = (u / 0.50)**2 + (v / 0.16)**2 < 1
        shape |= ring & ~hole
    for place in range(-5, 1):
        cy = round(staff['rows'][2] - place * space / 2)
        model = shape.copy()
        for row in staff['rows']:
            model |= abs(y - (row - cy) / space) <= 0.09
        strip = ink[max(0, cy-pad-2):cy+pad+3, left:right]
        if min(strip.shape) < model.shape[0]:
            continue
        scores = cv2.matchTemplate(strip, model.astype(np.uint8), cv2.TM_CCOEFF_NORMED).max(axis=0)
        peaks = cv2.dilate(scores[None], np.ones((1, pad), np.uint8))[0]
        for i in np.flatnonzero((scores >= 0.78) & (peaks == scores)):
            cx = left + pad + int(i)
            yield cx, cy, place


def paired_halves(layers: dict, heads: list[dict], pairs: list[tuple[int, int]], bars: dict) -> list[dict]:
    """Recover a second in an empty treble measure if the bass confirms the attack."""
    ink = layers['ink']
    added = []
    for upper, lower in pairs:
        staff = layers['staves'][upper]
        space = staff['space']
        edges = bars.get(upper, ())
        empty = [(left, right) for left, right in zip(edges, edges[1:])
                 if not any(h['staff'] == upper and left < h['cx'] < right for h in heads)]
        if not empty:
            continue
        for x, y, place in _seconds(ink, staff):
            if not any(h['staff'] == lower and h['hollow'] and abs(h['cx'] - x) < space for h in heads):
                continue
            if not any(left + space < x < right - space and
                       not any(h['staff'] == upper and left < h['cx'] < right for h in added)
                       for left, right in empty):
                continue
            strip = ink[max(0, y - round(5 * space)):y, x-1:x+2]
            if strip.shape[0] < 4 * space:
                continue
            gaps = np.flatnonzero(~strip.any(axis=1))
            if not len(gaps):
                continue
            length = len(strip) - int(gaps[-1]) - 1
            if length < 2.75 * space:
                continue
            # A single stemmed note can match the staff lines of the template.
            # Require ink at both outer rims between the staff lines.
            rim = round(0.85 * space)
            radius = max(1, round(0.23 * space))
            rims = ((x - rim, y), (x + rim, round(y - space / 2)))
            if any(ink[cy-radius:cy+radius+1, cx-1:cx+2].mean() < 0.32 for cx, cy in rims):
                continue
            for k in (0, 1):
                cx = x + (k - 0.5) * space
                cy = y - k * space / 2
                stem = dict(direction='up', x=x, end=y-length, length=cy-y+length, marks=[], beam_only=False)
                added.append(dict(staff=upper, cx=cx, cy=cy, place=place+k, x0=round(cx-0.5*space),
                                  x1=round(cx+0.5*space), y0=round(cy-0.4*space), y1=round(cy+0.4*space),
                                  hollow=True, hole=0.2, stems=[stem], tails={'up': 0}, ledgers=[], sign=None, dot=False))
    return added
