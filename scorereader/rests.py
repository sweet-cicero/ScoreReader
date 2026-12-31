"""Finds the printed quarter rests of a page. No model is used.

A printed quarter rest is one piece of ink of its own, about three staff spaces high and one wide, that closes in no
paper: a stroke that swings to the right, back to the left, to the right again, and ends in a hook at the left. Its
thick middle is as fat as a filled head and its thin strokes stand like a stem, so the symbol step reads it as a
quarter note. The note with a stem has one straight edge, the stem's, from end to end; a pair of sharps, a natural
at its head and a clef close in paper; the rest has neither.

A rest is no note, and it says where a voice is silent: the note before it is not as long as the way to the next
note of its voice (scorereader.music.agree_lengths).

One older print sets its quarter rest as an X on the middle line of the staff, with a short upright through the
crossing (CROSS). The staff lines close the paper between its arms, and those cells were read as whole notes.

Only the printed quarter rest is read. The rests of a hand, the eighth rest and the rests that hang on a staff line
are not read yet.
"""
from __future__ import annotations

from fractions import Fraction

import cv2
import numpy as np

QUARTER = (2.0, 3.6, 0.52, 1.35)     # a quarter rest is from this to this many staff spaces high and from this to this
#                                      many wide (None: the rests are not read)
SWING = (0.12, 0.12, 0.03, 0.08)     # the middle of its ink, in eight parts from top to bottom: it goes right by this
#                                      many staff spaces in the first three parts, back left by this much in parts four
#                                      and five, right again by this much, and left by this much in the last two
EDGE = (0.15, 0.85)                  # neither its left nor its right edge is straight: within this many staff spaces of
#                                      its middle place over at most this share of the rows (a stem is straight)
HOLE = 0.02                          # it closes in no paper larger than this many square staff spaces
HOOK = (0.06, 0.7)                   # ... but the hook at its lower end can close: one piece of paper of at most this
#                                      many square staff spaces whose middle lies this far down the rest or further
#                                      (four rests of LitChoir's pages, 0.024 to 0.043 at 0.8; None: off)
CROSS = (1.9, 2.5, 1.3, 1.9, 0.3, 0.75, 0.35, 0.7, 0.1, 1.6, 0.5, 0.35)
#                                      the quarter rest of one older print is an X with a short upright through its
#                                      crossing, on the middle line of the staff (None: not read). The staff lines
#                                      close the paper between its arms, and those cells were read as whole notes. It
#                                      is from the first to the second number of staff spaces high and from the third
#                                      to the fourth wide; its middle lies at most [4] staff spaces from the middle
#                                      line. Its waist, the narrowest row of the middle two fifths, is at most [5]
#                                      staff spaces wide and stands from [6] to [7] of the way across; in the three
#                                      tenths of the rows around the middle the ink keeps [8] of the width clear at
#                                      both sides (the sides of two whole notes one over the other, an 8, fill the
#                                      width there, and the C of common time stands at the left); the ink at the top
#                                      and at the bottom is [9] times as wide as the waist, and in [10] of the rows of
#                                      the last quarter its legs stand apart, by [11] staff spaces or more at one row.
#                                      A rule for one print. The census: 753 pieces of ink of LitChoir's scan pages
#                                      have a waist; 43 of them are of this size, in the middle of a staff, with two
#                                      legs: the six rests (three scans of one hymn), 22 signs of common time, 13
#                                      pairs of whole notes, a number and an eighth rest. The rule reads the six.
OUTSIDE = 1.45                       # its middle lies in the staff or at most this many staff spaces outside it
REACH = 0.2                          # a head whose middle lies in the rest, or this many staff spaces outside it, is no note


def triplet_rests(staves: list[dict], plans: dict, brackets: list[dict], rests: list[dict]) -> None:
    """Complete a printed triplet when two rests share a bracket with one note."""
    for bracket in brackets:
        if bracket.get('heads') != 0:
            continue
        above = bracket['points'] == 'down'
        for i, staff in enumerate(staves):
            space = staff['space']
            gap = staff['rows'][0] - bracket['y'] if above else bracket['y'] - staff['rows'][4]
            if not 0 < gap < 4 * space:
                continue
            left, right = bracket['x0'], bracket['x1']
            pauses = [r for r in rests if r['staff'] == i and left < r['x'] < right]
            if len(pauses) != 2 or any(r.get('kind') != 'quarter' or r['length'] != 1 for r in pauses):
                continue
            notes = [n for bar in plans.get(i, ()) for col in bar for n in col if left < n['x'] < right]
            if len(notes) != 1 or notes[0].get('rest') or notes[0]['length'] != 1:
                continue
            note = notes[0]
            stems = note['head'].get('stems', ())
            if len(stems) != 1 or note['head'].get('triplet'):
                continue
            # The printed hooks clear the two outer events by less than a staff space.
            a, b, c = sorted(n['x'] for n in pauses + notes)
            if (a - left > space or right - c > space or c - a < 3 * space
                    or abs(b - (a + c) / 2) > 0.5 * space):
                continue
            for n in pauses + notes:
                n['length'] = Fraction(2, 3)
            note['head']['triplet'] = [stems[0]['direction']]
            bracket.update(heads=1, rests=2)
            break


def _outer_eighth(ink: np.ndarray, staff: dict, x: float, *, below: bool) -> dict | None:
    """Look for an eighth rest just outside the staff."""
    space = staff['space']
    left, right = round(x - 1.25 * space), round(x + 1.25 * space)
    if below:
        row = staff['rows'][-1]
        top, bottom = round(row + 0.18 * space), round(row + 2.5 * space)
    else:
        row = staff['rows'][0]
        top, bottom = round(row - 2.5 * space), round(row - 0.18 * space)
    if space < 8 or left < 0 or top < 0 or right > ink.shape[1] or bottom > ink.shape[0]:
        return None
    strip = ink[top:bottom, left:right].astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strip)
    for index, (a, b, w, h, _) in enumerate(stats[1:], 1):
        gap = b if below else len(strip) - (b + h)
        if (not 0.65 * space < w < 1.25 * space or not 1.25 * space < h < 1.95 * space
                or abs(a + left + w / 2 - x) > 0.5 * space or gap > 0.2 * space):
            continue
        piece = labels[b:b+h, a:a+w] == index
        tail = piece[h//2:]
        # A thick bulb lies to the left of a thin stroke that slopes down to the left.
        if (piece[:h//2, :w//2].mean() < 0.45 or piece[:h//2, -w//4:].mean() < 0.15
                or tail.sum(axis=1).max() > 0.4 * space
                or np.nonzero(tail[:3])[1].mean() - np.nonzero(tail[-3:])[1].mean() < 0.1 * space):
            continue
        x0, y0 = int(left + a), int(top + b)
        return dict(x=float(x0 + w / 2), x0=x0, x1=int(x0 + w), top=y0, bottom=int(y0 + h),
                    middle=float((y0 + h / 2 - staff['rows'][2]) / space), kind='eighth', length=Fraction(1, 2))
    return None


def _lower_entry(ink: np.ndarray, staff: dict, bar: list[list[dict]], rests: list[dict], i: int) -> None:
    """Keep a closing whole note with the lower voice after a printed eighth rest."""
    if any(len(col) != 1 or col[0].get('rest') for col in bar):
        return
    first, *moving, last = (col[0] for col in bar)
    if (last['length'] != 4 or first.get('stem_x') is not None or last.get('stem_x') is not None
            or last['place'] >= first['place']
            or any(n['place'] >= first['place'] or n['voice'] != 2 for n in moving)
            or sum(n['length'] for n in moving) + last['length'] + Fraction(1, 2) != first['length']):
        return
    x = first['x']
    printed = [r for r in rests if r['staff'] == i and abs(r['x'] - x) <= 0.6 * staff['space']]
    if not printed:
        found = _outer_eighth(ink, staff, x, below=True)
        if not found:
            return
        found['staff'] = i
        rests.append(found)
        printed.append(found)
    if len(printed) == 1 and printed[0].get('middle', 0) >= 2 and printed[0].get('kind') == 'eighth':
        first['voice'], last['voice'] = 1, 2


def piano_entries(layers: dict, plans: dict, pairs: list[tuple[int, int]], rests: list[dict]) -> None:
    """Assign sustained notes to the voice opposite a printed rest."""
    for pair in pairs:
        for i in pair:
            staff = layers['staves'][i]
            space = staff['space']
            for bar in plans.get(i, ()):
                if len(bar) < 3 or not all(bar):
                    continue
                opening = bar[0]
                if len(opening) == 1 and opening[0]['length'] > 4:
                    _lower_entry(layers['ink'], staff, bar, rests, i)
                    continue
                x = opening[0]['x']
                if (any(n.get('rest') or n['place'] >= 0 or n['length'] != opening[0]['length']
                        or n['length'] not in (3, 4) or abs(n['x'] - x) > 0.4 * space for n in opening)
                        or any(n.get('rest') or n['voice'] != 1 for col in bar[1:3] for n in col)):
                    continue
                above = [r for r in rests if r['staff'] == i and abs(r['x'] - x) <= 0.6 * space]
                if (not above and len(opening) >= 2
                        and all(n['length'] == Fraction(1, 2) for col in bar[1:3] for n in col)):
                    found = _outer_eighth(layers['ink'], staff, x, below=False)
                    if found:
                        found['staff'] = i
                        rests.append(found)
                        above.append(found)
                if (len(above) == 1 and above[0].get('middle', 0) <= -2
                        and above[0].get('length') in (Fraction(1, 2), 2)):
                    for n in opening:
                        n['voice'] = 2


def _upper_quarter(layers: dict, staff: dict, half: dict, first: float) -> dict | None:
    """Check the row of a raised half rest for a quarter rest before the entry."""
    from . import classify

    space = staff['space']
    center = staff['rows'][2] + half['middle'] * space
    left, right = round(half['x1'] + 0.5 * space), round(first - space)
    top, bottom = round(center - 2 * space), round(center + 2 * space)
    if left < 0 or right <= left or top < 0 or bottom > layers['bare'].shape[0]:
        return None
    band = layers['bare'][top:bottom, left:right].astype(np.uint8)
    if not band.size:
        return None
    candidates = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(band)[2][1:]:
        cy = top + y + h / 2
        if (0.25 * space <= w <= 1.25 * space and 1.2 * space <= h <= 3 * space
                and abs(cy - center) <= 0.75 * space and 0 < x and x + w < band.shape[1]):
            candidates.append((int(left + x), int(top + y), int(w), int(h)))
    if len(candidates) != 1:
        return None
    weights = _symnet_weights()
    if weights is None:
        return None
    x, y, w, h = candidates[0]
    cx, cy = x + w / 2, y + h / 2
    scores, = classify.classify_points(layers, [(half['staff'], cx, cy)], weights)
    if not (scores[6] >= 0.90 and sum(scores[:4]) < 0.05):
        return None
    return dict(staff=half['staff'], x=cx, x0=x, x1=x + w, top=y, bottom=y + h, kind='quarter',
                middle=(cy - staff['rows'][2]) / space, length=Fraction(1), neural=True, prob=float(scores[6]))


def parallel_rests(layers: dict, staff: dict, columns: list, signs: list[dict],
                   beats: Fraction | None, detected: list[dict] | None) -> list:
    """A silent lower voice can have a centered whole rest under two rests in the upper voice."""
    if (beats not in (None, 4) or len(signs) not in (2, 3) or len(columns) != 1 or not columns[0]
            or any(n.get('rest') or n['voice'] != 1 or n['length'] != 1 for n in columns[0])):
        return []
    first = min(n['x'] for n in columns[0])
    if any(s.get('dot') or s['x1'] >= first for s in signs):
        return []
    blocks = [s for s in signs if s.get('kind') == 'block']
    if len(blocks) != 2:
        return []
    half, whole = sorted(blocks, key=lambda s: s.get('middle', 0))
    if (not half.get('sits') or half.get('hangs') or half.get('length') != 2 or half.get('middle', 0) > -1.15
            or not whole.get('hangs') or whole.get('sits') or whole.get('length') != 4
            or whole.get('middle', 0) < 1.15 or half['x'] >= whole['x']):
        return []
    if len(signs) == 3:
        quarter, = [s for s in signs if s.get('kind') != 'block']
        if (quarter.get('kind') != 'quarter' or quarter.get('length') != 1 or quarter['x0'] <= half['x1']
                or abs(quarter.get('middle', 0) - half['middle']) > 0.75):
            return []
    else:
        quarter = _upper_quarter(layers, staff, half, first)
        if quarter is None:
            return []
        if detected is not None:
            detected.append(quarter)

    def event(rest, voice):
        return dict(x=rest['x'], voice=voice, length=rest['length'], place=0, head={}, stem_x=None, rest=True)

    return [[event(half, 1), event(whole, 2)], [event(quarter, 1)]]


def _entry_symbols(bare, staff, edge, first):
    """Check two small rests before the first note of a handwritten bar."""
    space, rows = staff['space'], staff['rows']
    left, right = round(edge + 0.55 * space), round(first - 0.73 * space)
    top, bottom = round(rows[0]), round(rows[4])
    if not 2.4 * space < right - left < 6 * space or top < 0 or left < 0:
        return []
    tile = bare[top:bottom, left:right]
    if not tile.size:
        return []
    joined = cv2.morphologyEx(tile, cv2.MORPH_CLOSE, np.ones((round(0.18 * space) | 1, 1), np.uint8))
    boxes = sorted(tuple(box) for box in cv2.connectedComponentsWithStats(joined)[2][1:]
                   if box[4] >= 0.12 * space ** 2)
    if len(boxes) != 2:
        return []
    result = []
    for (a, b, w, h, area), kind, length in zip(boxes, ('quarter', 'eighth'), (Fraction(1), Fraction(1, 2))):
        middle = (top + b + h / 2 - rows[2]) / space
        if (abs(middle) > 0.65 or not 0.46 * space < w < 1.3 * space
                or not space < h < 2 * space or not 0.25 < area / (w * h) < 0.72):
            return []
        result.append(dict(kind=kind, length=length, x0=left + a, x1=left + a + w, x=left + a + w / 2,
                           top=top + b, bottom=top + b + h, middle=middle))
    if boxes[0][3] < 1.15 * boxes[1][3] or result[1]['x0'] - result[0]['x1'] < 0.28 * space:
        return []
    return result


def paired_entry_rests(layers, plans, bars, rests, beats):
    """Restore a quarter rest and an eighth rest when both staves enter halfway through a three-beat bar."""
    if beats not in (None, 3) or not layers.get('_handwritten_page') or 'bare' not in layers:
        return
    entries = {}
    for i, staff in enumerate(layers['staves']):
        space = staff['space']
        if space < 12:
            continue
        plan = plans.get(i, ())
        for slot, bar in enumerate(plan):
            if len(bar) != 3 or any(len(col) != 2 or {n['voice'] for n in col} != {1, 2} for col in bar):
                continue
            if any(n.get('rest') or n['length'] != Fraction(1, 2) for col in bar for n in col):
                continue
            # Without a readable meter, require three beats on both sides.
            if beats is None and (slot == 0 or slot + 1 == len(plan)
                                  or any(sum(min(n['length'] for n in col) for col in neighbor if col) != 3
                                         for neighbor in (plan[slot - 1], plan[slot + 1]))):
                continue
            first, last = min(n['x'] for n in bar[0]), max(n['x'] for n in bar[-1])
            edge = max((x for x in bars.get(i, ()) if x < first), default=None)
            if edge is None or any(r['staff'] == i and edge < r['x'] < last for r in rests):
                continue
            pair = _entry_symbols(layers['bare'], staff, edge, first)
            if pair:
                entries.setdefault(staff['system'], []).append((i, pair, space))
    for matches in entries.values():
        for i, pair, space in matches:
            if any(j != i and all(abs(r['x'] - s['x']) < 0.9 * space for r, s in zip(pair, other))
                   for j, other, _ in matches):
                rests.extend(dict(r, staff=i) for r in pair)


def align_delayed_entries(staves: list[dict], plans: dict, bars: dict, rests: list[dict],
                          beats: Fraction | None) -> None:
    """Infer the silent half bar before a tenor entry over a sustained bass chord."""
    if beats != 4:
        return
    for rest in rests:
        if (rest.get('kind') != 'block' or rest.get('length') != 2 or not rest.get('sits')
                or rest.get('hangs') or rest.get('dot') or rest.get('sibling_block')):
            continue
        i, x = rest['staff'], rest['x']
        top = staves[i]
        if top['number'] != 0 or i + 1 >= len(staves) or staves[i + 1]['system'] != top['system']:
            continue
        if i + 2 < len(staves) and staves[i + 2]['system'] == top['system']:
            continue
        space = top['space']
        for bass in plans.get(i + 1, ()):
            if (len(bass) != 3 or len(bass[0]) < 2 or not all(bass)
                    or any(n.get('rest') or n['voice'] != 2 or n['length'] != 4 or abs(n['x'] - x) > space
                           for n in bass[0])
                    or any(n.get('rest') or n['voice'] != 1 or n['length'] != 1 for col in bass[1:] for n in col)):
                continue
            # Both staves enter together after the rest. Keep the inferred rest out of the printed symbol list.
            if (any(x < edge < bass[-1][0]['x'] for edge in bars.get(i, ()))
                    or any(r['staff'] == i + 1 and x - space < r['x'] < bass[-1][0]['x'] + space for r in rests)
                    or not any(len(bar) == 2 and all(bar)
                               and all(n['length'] == 1 and not n.get('rest') for col in bar for n in col)
                               and all(abs(a[0]['x'] - b[0]['x']) < space for a, b in zip(bar, bass[1:]))
                               for bar in plans.get(i, ()))):
                continue
            bass[0].append(dict(x=min(n['x'] for n in bass[0]), place=0, voice=1, head={}, length=Fraction(2),
                                stem_x=None, rest=True))


def _last_block(ink: np.ndarray, staff: dict, x: float, end: float, space: float) -> tuple | None:
    """Find a rest on a short staff fragment after a break in the staff lines."""
    mid = staff['rows'][2]
    top, bottom = max(0, round(mid - 3 * space)), round(mid + 3 * space)
    left, right = round(staff['x1'] + 1.5 * space), round(end - 1.5 * space)
    if right - left < 4 * space:
        return None
    fragment = ink[top:bottom, left:right] > 0
    ruled = np.flatnonzero(fragment.mean(axis=1) >= 0.65)
    lines = np.split(ruled, np.where(np.diff(ruled) > 1)[0] + 1)
    if not 3 <= len(lines) <= 5 or not all(0.8 * space < d < 1.2 * space for d in np.diff([r.mean() for r in lines])):
        return None
    y0, y1 = top + lines[0][0], top + lines[-1][-1]
    upright = ink[y0:y1 + 1, right:round(end + space)] > 0
    columns = np.flatnonzero(upright.mean(axis=0) >= 0.9)
    if not columns.size or np.ptp(columns) > 0.6 * space:
        return None
    # Remove the staff lines. Require one solid block between two adjacent lines.
    margin = max(1, round(0.10 * space))
    for line in lines:
        fragment[max(0, line[0] - margin):line[-1] + margin + 1] = False
    for above, below in zip(lines, lines[1:]):
        start, stop = above[-1] + 1, below[0]
        strip = fragment[start:stop]
        dense = np.flatnonzero(strip.mean(axis=0) >= 0.38)
        if not dense.size or not 0.9 * space <= np.ptp(dense) <= 2.6 * space:
            continue
        first, last = dense[0], dense[-1]
        if abs(left + (first + last) / 2 - x) > 0.65 * space:
            continue
        rows = np.flatnonzero(strip[:, first:last + 1].mean(axis=1) >= 0.72)
        if not 0.32 * space <= len(rows) <= 0.8 * space:
            continue
        if fragment[lines[0][0]:lines[-1][-1]].sum() - strip[:, first:last + 1].sum() > 0.45 * space ** 2:
            continue
        return (float(right + columns.mean()), int(left + first), int(left + last),
                int(top + start + rows[0]), int(top + start + rows[-1]), bool(rows[0] < len(strip) - 1 - rows[-1]))
    return None


def restore_last_rests(layers: dict, bars: dict, heads: list[dict], rests: list[dict]) -> None:
    """Keep the final silent measure when a staff stops at a change of key."""
    staves, space = layers['staves'], layers['space']
    for rest in list(rests):
        if rest.get('kind') != 'block' or rest.get('dot'):
            continue
        src, x = rest['staff'], rest['x']
        other = staves[src]
        for k, staff in enumerate(staves):
            if staff['system'] != other['system'] or x - staff['x1'] < 3 * space:
                continue
            if not bars[k] or abs(bars[k][-1] - staff['x1']) > space:
                continue
            edge = bars[k][-1]
            if not any(abs(edge - a) < space for a in bars[src]):
                continue
            end = other['x1']
            if end - x < 3 * space or any(edge + space < a < end - space for a in bars[src]):
                continue
            if any(h['staff'] in (src, k) and h['cx'] > edge + space for h in heads):
                continue
            if any(r is not rest and r['staff'] in (src, k) and r['x'] > edge + space for r in rests):
                continue
            block = _last_block(layers['ink'], staff, x, end, space)
            if block is None:
                continue
            finish, x0, x1, top, bottom, hangs = block
            staff['x1'] = round(finish)
            bars[k].append(finish)
            rests.append(dict(staff=k, kind='block', x=(x0 + x1) / 2, x0=x0, x1=x1, top=top, bottom=bottom,
                              length=Fraction(4 if hangs else 2), whole_bar=True, hangs=hangs, sits=not hangs,
                              middle=(0.5 * (top + bottom) - staff['rows'][2]) / space))


def delayed_pickup(edges: dict[int, list[float]], plans: dict, rests: list[dict], space: float) -> bool:
    """Identify a shared pickup where the lower staves start with an empty measure."""
    if len(edges) < 3 or len({len(xs) for xs in edges.values()}) != 1:
        return False
    if any(len(xs) < 2 for xs in edges.values()):
        return False
    # Each barline must agree across the system. An isolated stem cannot define a measure.
    if any(max(xs) - min(xs) > 0.75 * space for xs in zip(*edges.values())):
        return False
    if any(r['staff'] in edges and r['x'] < edges[r['staff']][0] for r in rests):
        return False
    entries = []
    for i, (first, second, *_) in edges.items():
        xs = [col[0]['x'] for bar in plans.get(i, ()) for col in bar if col]
        if not any(first < x < second for x in xs):
            return False
        pickup = [x for x in xs if x < first]
        if pickup:
            if len(pickup) > 3 or first - min(pickup) >= 0.7 * (second - first):
                return False
            entries.append(i)
    return entries == [min(edges)]


def pickup_length(edges: dict[int, list[float]], plans: dict, rests: list[dict],
                  beats: Fraction | None) -> Fraction | None:
    """Find the pickup duration for a silent staff beside a single active staff."""
    if not beats or len(edges) != 2 or any(len(xs) < 2 for xs in edges.values()):
        return None
    active = [i for i in edges if any(plans.get(i, ()))]
    if len(active) != 1:
        return None
    singer = active[0]
    silent = next(i for i in edges if i != singer)
    # Repeated whole rests indicate a silent part. A single block can be a half rest.
    blocks = [r for r in rests if r['staff'] == silent]
    if len(blocks) != len(edges[silent]) + 1:
        return None
    for slot, block in enumerate(sorted(blocks, key=lambda r: r['x'])):
        if (block.get('kind') != 'block' or not block.get('hangs') or block.get('sits')
                or sum(x < block['x'] for x in edges[silent]) != slot):
            return None
    first, second = edges[singer][:2]
    if any(r['staff'] == singer and r['x'] < first for r in rests):
        return None
    columns = plans[singer][0]
    if len(columns) < 2 or any(not col for col in columns):
        return None
    lengths = {n['length'] for col in columns for n in col}
    if len(lengths) != 1 or any(n.get('rest') for col in columns for n in col):
        return None
    duration = len(columns) * next(iter(lengths))
    xs = [col[0]['x'] for col in columns] + [first]
    # A missing note can also shorten a bar. Require a narrow bar with regular spacing to the barline.
    gaps = [b - a for a, b in zip(xs, xs[1:])]
    if (0 < duration < beats and first - xs[0] < 0.7 * (second - first)
            and 0 < max(gaps) <= 1.4 * min(gaps)):
        return duration
    return None


def _symnet_weights(weights: dict | None = None) -> dict | None:
    """Returns SymNet weights when neural classification is enabled, or None when disabled."""
    if weights is not None:
        return weights
    try:
        from . import classify, headnet
        if headnet.weights() is None:
            return None
        return classify.load_weights()
    except Exception:
        return None


def _overlaps_music(x0: float, x1: float, y0: float, y1: float, space: float,
                    staff_heads: list[dict], staff_bars: list[float],
                    staff_existing: list[dict] | None = None) -> bool:
    """Returns True when a candidate box intersects a barline, notehead, stem, or existing rest."""
    if any(x0 - 0.2 * space <= bx <= x1 + 0.2 * space for bx in staff_bars):
        return True
    if any(x0 <= h['x1'] + 0.15 * space and x1 >= h['x0'] - 0.15 * space
           and y0 <= h['y1'] + 0.2 * space and y1 >= h['y0'] - 0.2 * space
           for h in staff_heads):
        return True
    if any(x0 - 0.25 * space <= s['x'] <= x1 + 0.25 * space
           and y0 <= max(h['cy'], s['end']) and y1 >= min(h['cy'], s['end'])
           for h in staff_heads for s in h.get('stems', [])):
        return True
    if staff_existing and any(
            x0 <= r['x1'] + 0.15 * space and x1 >= r['x0'] - 0.15 * space
            and y0 <= r['bottom'] + 0.2 * space and y1 >= r['top'] - 0.2 * space
            for r in staff_existing):
        return True
    return False


def _bridged_sixteenth_rests(layers: dict, ends: list[float], seen: list[tuple[int, float, float]],
                             sym_w: dict) -> list[dict]:
    """Recovers sixteenth rests fused to a neighboring note by a thin horizontal staff-line bridge.

    Only emits candidates whose unstripped component was oversized so unmerged rests are never duplicated
    with eighth_rests(), allowing reader.py's in_rest() filter to strip phantom heads on the rest.
    """
    from . import classify
    space = layers['space']
    bare = layers['bare'].astype(np.uint8)
    cands: list[dict] = []
    for index, staff in enumerate(layers['staves']):
        rows = staff['rows']
        y0 = max(0, int(rows[0] - 0.8 * space))
        y1 = min(bare.shape[0], int(rows[4] + 0.8 * space) + 1)
        if y1 <= y0:
            continue
        bridge_h = max(3, int(round(staff['thick'] + 2))) | 1
        close_k = np.ones((bridge_h, 1), np.uint8)
        strip = np.ascontiguousarray(bare[y0:y1])
        raw_reg = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, close_k)
        _, rlab, rstats, _ = cv2.connectedComponentsWithStats(raw_reg, connectivity=8)
        # Zero pure thin horizontal staff-line bridges (paper directly above and below the staff line).
        cleaned = strip.copy()
        half_t = max(2, int(round(staff['thick'] / 2.0)) + 2)
        for row_y in rows:
            ry = int(round(row_y - y0))
            r0, r1 = max(0, ry - half_t), min(cleaned.shape[0], ry + half_t + 1)
            if r0 > 0 and r1 < cleaned.shape[0]:
                thin = (cleaned[r0 - 1] == 0) & (cleaned[r1] == 0)
                cleaned[r0:r1, thin] = 0
        s_reg = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)
        cnt, lab, stats, _ = cv2.connectedComponentsWithStats(s_reg, connectivity=8)
        for k in range(1, cnt):
            x, y, wide, high, _ = (int(v) for v in stats[k])
            if x <= ends[index] + 0.3 * space or x + wide > staff['x1']:
                continue
            if not (0.85 * space <= wide <= 1.55 * space and 2.0 * space <= high <= 3.2 * space):
                continue
            gy = y + y0
            cx, cy = x + wide / 2.0, gy + high / 2.0
            middle = (cy - rows[2]) / space
            if abs(middle) > 1.25:
                continue
            if any(si == index and abs(sx - cx) <= 0.6 * space and abs(sy - cy) <= 1.2 * space for si, sx, sy in seen):
                continue
            piece = lab[y:y + high, x:x + wide] == k
            raw_ids = [int(i) for i in np.unique(rlab[y:y + high, x:x + wide][piece]) if i > 0]
            raw_max_w = max((int(rstats[i][2]) for i in raw_ids), default=0)
            raw_max_h = max((int(rstats[i][3]) for i in raw_ids), default=0)
            if raw_max_w <= 1.60 * space and raw_max_h <= 3.5 * space:
                continue
            if _max_hole_area(piece, space) >= 0.42:
                continue
            cands.append({
                'staff': index, 'x': cx, 'cy': cy, 'x0': x, 'x1': x + wide, 'top': gy, 'bottom': gy + high,
                'middle': middle,
            })
    if not cands:
        return []
    pts = [(c['staff'], float(c['x']), float(c['cy'])) for c in cands]
    probs_all = classify.classify_points(layers, pts, sym_w)
    out: list[dict] = []
    for cand, probs in zip(cands, probs_all):
        p_head = float(probs[0] + probs[1] + probs[2] + probs[3])
        if float(probs[8]) >= 0.96 and p_head < 0.02:
            out.append({
                'staff': cand['staff'], 'x': cand['x'], 'x0': cand['x0'], 'x1': cand['x1'],
                'top': cand['top'], 'bottom': cand['bottom'], 'middle': cand['middle'],
                'kind': '16th', 'length': Fraction(1, 4), 'neural': True, 'prob': float(probs[8]),
            })
    return out


def _broken_quarter(bare, staff, left, right):
    """Check the two diagonal strokes of a handwritten rest across a staff line."""
    space, y = staff['space'], staff['rows'][2]
    if not 5 * space < right - left < 16 * space:
        return
    shape = np.zeros((55, 43), np.uint8)
    cv2.polylines(shape, [np.int32([(23, 7), (27, 12), (11, 25)])], False, 1, 3)
    cv2.line(shape, (33, 24), (10, 51), 1, 3)
    step = space / 16
    transform = np.float32([[step, 0, left], [0, step, y - 31 * step]])
    ink = cv2.warpAffine(bare, transform, (round((right - left) / step), 71),
                         flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
    _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(ink, shape, cv2.TM_CCOEFF_NORMED))
    x = left + (u + 21) * step
    if score < 0.55 or abs(v - 7) > 5 or not left + 2.3 * space < x < right - 2.3 * space:
        return
    overlap = cv2.bitwise_and(ink[v:v + 55, u:u + 43], shape)
    if all(cv2.countNonZero(arm) >= 0.4 * cv2.countNonZero(mask)
           for arm, mask in ((overlap[:24], shape[:24]), (overlap[26:], shape[26:]))):
        return dict(x=x, x0=round(x - 0.8 * space), x1=round(x + 0.8 * space),
                    top=round(y + (v - 24) * step), bottom=round(y + (v + 20) * step),
                    middle=(v - 2) / 16, kind='quarter', length=Fraction(1), hand_zig=True)


def _zigzag_quarter(bare, staff, left, right):
    """Find a handwritten quarter rest when the staff lines split its strokes."""
    space, y = staff['space'], staff['rows'][2]
    if not 5 * space < right - left < 12 * space or y < 2 * space:
        return
    a, b = round(left + 1.25 * space), round(right - 1.25 * space)
    top = round(y - 1.7 * space)
    strip = bare[top:round(y + 2.25 * space), a:b]
    if not strip.size:
        return
    cols = np.flatnonzero(strip.any(axis=0))
    if not cols.size:
        return
    for band in np.split(cols, np.flatnonzero(np.diff(cols) > 0.2 * space) + 1):
        start, stop = int(band[0]), int(band[-1]) + 1
        if not 0.8 * space < stop - start < 1.7 * space or not start or stop == b - a:
            continue
        piece = strip[:, start:stop]
        v, u = np.nonzero(piece)
        upper, lower = v.min(), v.max() + 1
        height = lower - upper
        if (not 2.15 * space < height < 3.4 * space or not 0.45 * space < y - top - upper < 1.5 * space
                or not 0.35 * space ** 2 < len(u) < 1.35 * space ** 2
                or np.count_nonzero(piece, axis=0).max() > 1.6 * space
                or np.count_nonzero(piece.any(axis=1)) < 0.85 * height):
            continue
        # Check both turns to the right and the long descending tail to the left.
        segments = (v - upper) * 14 // height
        count = np.bincount(segments, minlength=14)
        if np.any(count == 0):
            continue
        center = np.bincount(segments, weights=u) / count / space
        peak, trough, turn = max(center[1:4]), min(center[4:7]), max(center[7:10])
        if (peak - center[0] < 0.28 or peak - trough < 0.19 or turn - trough < 0.15
                or turn - center[-1] < 0.5 or center[-1] > trough - 0.22
                or np.any(np.diff(center[9:]) > 0.08)):
            continue
        x = a + (start + stop) / 2
        return dict(x=x, x0=a + start, x1=a + stop, top=top + int(upper), bottom=top + int(lower),
                    middle=float((top + (upper + lower) / 2 - y) / space), kind='quarter',
                    length=Fraction(1), hand_zig=True)


def opening_quarter(bare, staff, first):
    """Look for a thick handwritten quarter rest between the clef and the accidental."""
    space, mid = staff['space'], staff['rows'][2]
    left = max(0, round(staff['x0'] + 4.5 * space))
    right, top = round(first['cx'] - 2.5 * space), round(mid - 2.8 * space)
    if top < 0 or not 2 * space < right - left < 12 * space:
        return
    patch = bare[top:round(mid + 2.6 * space), left:right]
    if not patch.size:
        return
    _, ids, boxes, _ = cv2.connectedComponentsWithStats(patch)
    found = []
    for k, (x, y, w, h, area) in enumerate(boxes[1:].tolist(), 1):
        if (not x or x + w >= patch.shape[1] or not space < w < 1.55 * space
                or not 3.1 * space < h < 4.1 * space or not 0.48 < area / (w * h) < 0.78
                or abs(top + y - staff['rows'][0]) > 0.45 * space):
            continue
        # A narrow first stroke turns right. The two lower strokes touch on a thick copy.
        ink = ids[y:y + h, x:x + w] == k
        tip, elbow, body, tail = np.array_split(ink, 4)
        if (not 0.18 < tip.mean() < 0.5 or min(elbow.mean(), body.mean(), tail.mean()) < 0.54
                or np.nonzero(elbow)[1].mean() - np.nonzero(tip)[1].mean() < 0.06 * space
                or ink[-1].sum() > 0.65 * w):
            continue
        found.append(dict(x=left + x + w / 2, x0=left + x, x1=left + x + w,
                          top=top + y, bottom=top + y + h, middle=(top + y + h / 2 - mid) / space,
                          kind='quarter', length=Fraction(1), hand_zig=True))
    if len(found) == 1:
        return found[0]


def before_accidentals(layers, staff, index, row, rests):
    """Find a rest that separates a note and a printed accidental on an unbarred staff."""
    for a, b in zip(row, row[1:]):
        if any(r['staff'] == index and a['cx'] < r['x'] < b['cx'] for r in rests):
            continue
        rest = None
        if b.get('sign') is not None:
            rest = _broken_quarter(layers['bare'], staff, a['cx'], b['cx'])
        if not rest and layers.get('_handwritten_page') and not b.get('hollow'):
            rest = _zigzag_quarter(layers['bare'], staff, a['cx'], b['cx'])
        if rest:
            rests.append(dict(rest, staff=index))


def stacked_quarters(layers: dict, rests: list[dict], heads: list[dict]) -> list[dict]:
    """Find a matching quarter rest below the upper voice in the same column."""
    bare = layers.get('bare')
    if bare is None:
        return []
    found = []
    for rest in rests:
        middle = rest.get('middle', 0)
        if rest.get('kind') != 'quarter' or rest.get('length') != 1 or not -2.5 <= middle <= -1.2:
            continue
        if rest.get('neural') and rest.get('prob', 0) < 0.98:
            continue
        index = rest['staff']
        staff = layers['staves'][index]
        space = staff['space']
        x = round(rest['x'])
        if any(h['staff'] == index and abs(h['cx'] - x) <= 0.65 * space for h in heads):
            continue
        if any(r is not rest and r['staff'] == index and abs(r['x'] - x) <= 0.65 * space for r in rests):
            continue
        y = round(staff['rows'][2] + space * middle)
        h, w = round(1.4 * space), round(0.65 * space)
        margin = round(0.2 * space)
        low, high = round(2.75 * space), round(4.3 * space)
        if not (0 <= y - h and y + high + h <= bare.shape[0] and w + margin <= x <= bare.shape[1] - w - margin):
            continue
        upper = bare[y - h:y + h, x - w:x + w]
        # A blank template can give a perfect match. Check the ink on both sides of the rest.
        if min(np.count_nonzero(upper[:, :w]), np.count_nonzero(upper[:, w:])) < 0.08 * space ** 2:
            continue
        below = bare[y + low - h:y + high + h, x - w - margin:x + w + margin]
        matches = cv2.matchTemplate(below, upper, cv2.TM_CCOEFF_NORMED)
        _, quality, _, (col, row) = cv2.minMaxLoc(matches)
        if quality < 0.85:
            continue
        dx, dy = col - margin, low + row
        found.append(dict(staff=index, x=rest['x'] + dx, x0=rest['x0'] + dx, x1=rest['x1'] + dx,
                          top=rest['top'] + dy, bottom=rest['bottom'] + dy, middle=middle + dy / space,
                          kind='quarter', length=Fraction(1)))
    return found


def quarter_rests(layers: dict, ends: list[float], weights: dict | None = None) -> list[dict]:
    """The printed quarter rests of a page: [{'staff', 'x', 'x0', 'x1', 'top', 'bottom', 'middle', 'kind', 'length'}],
    where 'middle' is how many staff spaces the rest's middle lies under the middle line of its staff.
    Closes thin vertical staff-line breaks per staff so printed quarter rests cut by staff lines stay whole."""
    if QUARTER is None:
        return []
    space = layers['space']
    bare = layers['bare'].astype(np.uint8)
    out = []
    seen: list[tuple[int, float, float]] = []

    def _scan_mask(mask: np.ndarray, staff_filter: int | None = None, y_offset: int = 0,
                   zig_only: bool = False, diag_zig: bool = False) -> None:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for number in range(1, count):
            x, y, wide, high = (int(value) for value in stats[number][:4])
            is_std = (not zig_only and QUARTER[0] * space <= high <= QUARTER[1] * space
                      and QUARTER[2] * space <= wide <= QUARTER[3] * space)
            is_zig_box = (not is_std and 1.45 * space <= high <= 4.10 * space
                          and 0.42 * space <= wide <= 1.75 * space)
            if not (is_std or is_zig_box):
                continue
            gy = y + y_offset
            at = gy + high / 2
            if staff_filter is not None:
                index = staff_filter
                staff = layers['staves'][index]
                if not (staff['rows'][0] - OUTSIDE * space <= at <= staff['rows'][4] + OUTSIDE * space
                        and staff['x0'] <= x and x + wide <= staff['x1']):
                    continue
            else:
                index = next((i for i, staff in enumerate(layers['staves'])
                              if staff['rows'][0] - OUTSIDE * space <= at <= staff['rows'][4] + OUTSIDE * space
                              and staff['x0'] <= x and x + wide <= staff['x1']), None)
                if index is None:
                    continue
            if x <= ends[index]:
                continue
            cx = x + wide / 2
            if any(si == index and abs(sx - cx) <= 0.6 * space and abs(sy - at) <= 1.2 * space for si, sx, sy in seen):
                continue
            piece = labels[y:y + high, x:x + wide] == number
            mid_off = (at - layers['staves'][index]['rows'][2]) / space
            if is_std and _rest_shape(piece, space):
                seen.append((index, cx, at))
                out.append({'staff': index, 'x': cx, 'x0': x, 'x1': x + wide, 'top': gy, 'bottom': gy + high,
                            'middle': mid_off, 'kind': 'quarter', 'length': Fraction(1)})
            elif abs(mid_off) <= 1.25 and _hand_zig_shape(piece, space):
                seen.append((index, cx, at))
                out.append({'staff': index, 'x': cx, 'x0': x, 'x1': x + wide, 'top': gy, 'bottom': gy + high,
                            'middle': mid_off, 'hand_zig': True, 'hand_zig_diag': diag_zig,
                            'kind': 'quarter', 'length': Fraction(1)})

    # First scan raw bare mask (exact compatibility), then scan staff-line-bridged bare mask for cut rests,
    # and finally a diagonal-bridged scan exclusively for thin handwritten zigzag rests cut across staff lines.
    _scan_mask(bare)
    bw_diag = max(3, int(round(0.24 * space)) | 1)
    for index, staff in enumerate(layers['staves']):
        y0 = max(0, int(staff['rows'][0] - (OUTSIDE + 1.8) * space))
        y1 = min(bare.shape[0], int(staff['rows'][4] + (OUTSIDE + 1.8) * space) + 1)
        if y1 <= y0:
            continue
        bridge_h = max(3, int(round(staff['thick'] + 2))) | 1
        sub_b = np.ascontiguousarray(bare[y0:y1])
        bridged = cv2.morphologyEx(sub_b, cv2.MORPH_CLOSE, np.ones((bridge_h, 1), np.uint8))
        _scan_mask(bridged, staff_filter=index, y_offset=y0)
        diag_bridged = cv2.morphologyEx(sub_b, cv2.MORPH_CLOSE, np.ones((bridge_h + 2, bw_diag), np.uint8))
        _scan_mask(diag_bridged, staff_filter=index, y_offset=y0, zig_only=True, diag_zig=True)

    if CROSS:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(bare, connectivity=8)
        for number in range(1, count):
            x, y, wide, high = (int(value) for value in stats[number][:4])
            if not (CROSS[0] * space <= high <= CROSS[1] * space and CROSS[2] * space <= wide <= CROSS[3] * space):
                continue
            at = y + high / 2
            index = next((index for index, staff in enumerate(layers['staves'])
                          if abs(at - staff['rows'][2]) <= CROSS[4] * staff['space']
                          and staff['x0'] <= x and x + wide <= staff['x1']), None)
            if index is None or x <= ends[index]:
                continue
            cx = x + wide / 2
            if any(si == index and abs(sx - cx) <= 0.6 * space and abs(sy - at) <= 1.2 * space for si, sx, sy in seen):
                continue
            if _cross_shape(labels[y:y + high, x:x + wide] == number, space):
                seen.append((index, cx, at))
                out.append({'staff': index, 'x': cx, 'x0': x, 'x1': x + wide, 'top': y, 'bottom': y + high,
                            'middle': (at - layers['staves'][index]['rows'][2]) / space,
                            'cross': True, 'kind': 'quarter', 'length': Fraction(1)})
    # Reject clear eighth or sixteenth rests that accidentally pass _rest_shape, and confirm handwritten
    # 3-segment zigzag rests (hand_zig) with SymNet when neural models are enabled.
    sym_w = _symnet_weights(weights)
    if sym_w is not None and out:
        from . import classify
        hand_w = classify.load_hand_weights() if weights is None else sym_w
        pts_std = [(i, r['staff'], float(r['x']), float((r['top'] + r['bottom']) / 2.0))
                   for i, r in enumerate(out) if not r.get('hand_zig')]
        pts_zig = [(i, r['staff'], float(r['x']), float((r['top'] + r['bottom']) / 2.0))
                   for i, r in enumerate(out) if r.get('hand_zig')]
        probs_map: dict[int, np.ndarray] = {}
        if pts_std:
            p_std = classify.classify_points(layers, [(s, x, y) for _, s, x, y in pts_std], sym_w)
            for (i, _, _, _), pr in zip(pts_std, p_std):
                probs_map[i] = pr
        if pts_zig:
            p_zig = classify.classify_points(layers, [(s, x, y) for _, s, x, y in pts_zig], hand_w or sym_w)
            for (i, _, _, _), pr in zip(pts_zig, p_zig):
                probs_map[i] = pr
        kept_out = []
        for i, rest in enumerate(out):
            probs = probs_map[i]
            if rest.get('hand_zig'):
                min_q = 0.88 if rest.get('hand_zig_diag') else 0.85
                max_h = 0.06 if rest.get('hand_zig_diag') else 0.10
                if float(probs[6]) >= min_q and float(probs[0] + probs[1] + probs[2] + probs[3]) <= max_h \
                        and float(probs[18]) <= 0.06:
                    kept_out.append(rest)
            elif not (not rest.get('cross') and (float(probs[7]) >= 0.85 or float(probs[8]) >= 0.85) and float(probs[6]) < 0.15):
                kept_out.append(rest)
        out = kept_out
    elif out:
        out = [rest for rest in out if not rest.get('hand_zig')]
    if sym_w is not None:
        out = out + _bridged_sixteenth_rests(layers, ends, seen, sym_w)
    return out


def _cross_shape(piece: np.ndarray, space: float) -> bool:
    """Whether a piece of ink has the shape of the X of an older quarter rest (see CROSS)."""
    high, wide = piece.shape
    spans = []
    for row in piece:
        columns = np.nonzero(row)[0]
        spans.append((int(columns[0]), int(columns[-1])) if len(columns) else None)
    # The waist: the crossing of the two strokes.
    middle = [(last - first + 1, (first + last) / 2) for first, last in
              (span for span in spans[int(0.3 * high):max(int(0.3 * high) + 1, int(0.7 * high))] if span)]
    if not middle:
        return False
    waist, where = min(middle)
    if waist > CROSS[5] * space or not CROSS[6] * wide <= where <= CROSS[7] * wide:
        return False
    # Around the middle the ink stands clear of both sides of the box.
    band = np.nonzero(piece[int(0.35 * high):max(int(0.35 * high) + 1, int(0.65 * high))].any(axis=0))[0]
    if not len(band) or band[0] < CROSS[8] * wide or band[-1] > (1 - CROSS[8]) * wide:
        return False
    # The arms: the ink is wide at the top and at the bottom, and two legs stand apart at the bottom.
    for part in (spans[:max(1, high // 4)], spans[high - max(1, high // 4):]):
        reach = [span for span in part if span]
        if not reach or max(last for _, last in reach) - min(first for first, _ in reach) + 1 < CROSS[9] * waist:
            return False
    rows = piece[high - max(1, high // 4):]
    gaps = [int(np.diff(columns).max()) - 1 for columns in (np.nonzero(row)[0] for row in rows) if len(columns) >= 2]
    gaps = [gap for gap in gaps if gap > 0]
    return len(gaps) >= CROSS[10] * len(rows) and max(gaps) >= CROSS[11] * space


def _rest_shape(piece: np.ndarray, space: float) -> bool:
    """Whether a piece of ink has the shape of a quarter rest (see SWING, EDGE and HOLE)."""
    high = piece.shape[0]
    # No paper closed in.
    paper = (~np.pad(piece, 1)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    closed = [number for number in range(1, count) if labels[0, 0] != number and stats[number][4] >= HOLE * space * space]
    if closed and not (HOOK and len(closed) == 1 and stats[closed[0]][4] <= HOOK[0] * space * space
                       and stats[closed[0]][1] + stats[closed[0]][3] / 2 - 1 >= HOOK[1] * high):
        return False
    # No straight edge.
    rows = [np.nonzero(row)[0] for row in piece]
    rows = [row for row in rows if len(row)]
    for edge in (np.array([row[0] for row in rows]), np.array([row[-1] for row in rows])):
        if (np.abs(edge - np.median(edge)) <= EDGE[0] * space).mean() > EDGE[1]:
            return False
    # The swing of the stroke.
    middle = np.array([np.nonzero(row)[0].mean() if row.any() else np.nan for row in piece]) / space
    parts = []
    for number in range(8):
        part = middle[int(high * number / 8):max(int(high * number / 8) + 1, int(high * (number + 1) / 8))]
        if np.isnan(part).all():
            return False
        parts.append(float(np.nanmean(part)))
    right = max(parts[1], parts[2])
    back = min(parts[3], parts[4])
    again = max(parts[4], parts[5])
    return right - parts[0] >= SWING[0] and right - back >= SWING[1] and again - back >= SWING[2] \
        and again - min(parts[6], parts[7]) >= SWING[3]


def _hand_zig_shape(piece: np.ndarray, space: float) -> bool:
    """Whether a piece of ink has the 3-segment angular zigzag shape (\\ / \\) of a handwritten quarter rest
    (e.g. Kazan notation) that ends sweeping right rather than hooking left at the bottom."""
    high, wide = piece.shape
    if high < 10 or wide < 6:
        return False
    if _max_hole_area(piece, space) >= 0.08:
        return False
    rows = [np.nonzero(row)[0] for row in piece]
    rows = [row for row in rows if len(row)]
    if len(rows) < int(0.82 * high):
        return False
    for edge in (np.array([row[0] for row in rows]), np.array([row[-1] for row in rows])):
        if (np.abs(edge - np.median(edge)) <= EDGE[0] * space).mean() > EDGE[1]:
            return False
    middle = np.array([np.nonzero(row)[0].mean() if row.any() else np.nan for row in piece]) / space
    parts = []
    for number in range(8):
        part = middle[int(high * number / 8):max(int(high * number / 8) + 1, int(high * (number + 1) / 8))]
        if np.isnan(part).all():
            return False
        parts.append(float(np.nanmean(part)))
    # Top-left -> upper-right peak -> mid-left trough -> bottom-right tail.
    p_idx = max((1, 2, 3), key=lambda i: parts[i])
    peak = parts[p_idx]
    t_candidates = [i for i in (3, 4, 5) if i > p_idx]
    if not t_candidates:
        return False
    t_idx = min(t_candidates, key=lambda i: parts[i])
    trough = parts[t_idx]
    tail = max(parts[6], parts[7])
    return (peak - parts[0] >= 0.15 and peak - trough >= 0.15 and tail - trough >= 0.15)


def in_rest(head: dict, rests: list[dict], space: float) -> bool:
    """Whether the middle of a head lies in a rest of its staff."""
    return any(rest['staff'] == head['staff'] and rest['x0'] - REACH * space <= head['cx'] <= rest['x1'] + REACH * space
               and rest['top'] - REACH * space <= head['cy'] <= rest['bottom'] + REACH * space for rest in rests)


BLOCK = (0.95, 1.8, 0.5, 0.9, 0.82, 0.8, 2.25)
#                                    a whole or a half rest is a block from the first to the second number of staff
#                                    spaces wide and from the third to the fourth high, whose box is at least the fifth
#                                    number ink, whose columns are nearly all ink over its height (at least the sixth
#                                    number of them), and whose middle lies at most the last number of staff spaces from
#                                    the middle line of its staff (None: the blocks are not read)


HANG = (0.15, 0.1)                   # a block hangs from a line where its top is at most the first number of staff spaces
#                                      over the line and the second under it (the top of a whole rest), and
SIT = (0.0, 0.2)                     # sits on a line where its bottom is from the first to the second number under it
#                                      (the bottom of a half rest: the line is ink under the block)


def _block_core(box: np.ndarray, space: float) -> tuple[int, int, float, float]:
    """Computes core column bounds, fill, and squareness, ignoring thin ledger-line wings."""
    high, wide = box.shape
    col_heights = box.sum(axis=0)
    core_cols = np.nonzero(col_heights >= min(0.35 * space, 0.65 * high))[0]
    if len(core_cols) and high >= 0.22 * space:
        cx0, cx1 = int(core_cols[0]), int(core_cols[-1]) + 1
        core_box = box[:, cx0:cx1]
    else:
        cx0, cx1 = 0, wide
        core_box = box
    fill = float(core_box.mean()) if core_box.size else 0.0
    square = float((core_box.sum(axis=0) >= 0.8 * high).mean()) if core_box.size else 0.0
    return cx0, cx1, fill, square


def _is_tie_arc_belly(box: np.ndarray, cx0: int, cx1: int, space: float) -> bool:
    """Returns True when a free-ink block is actually a concave-up tie/slur arc belly hanging below a line."""
    bwide = cx1 - cx0
    high = box.shape[0]
    if bwide < 1.15 * space or high > 0.65 * space:
        return False
    c_box = box[:, cx0:cx1]
    c_hs = c_box.sum(axis=0)
    q_w = max(1, bwide // 5)
    h_l = float(c_hs[:q_w].mean()) / space
    h_m = float(c_hs[bwide // 3:max(bwide // 3 + 1, 2 * bwide // 3)].mean()) / space
    h_r = float(c_hs[-q_w:].mean()) / space
    c_bots = np.array([int(np.nonzero(c_box[:, j])[0][-1]) if c_box[:, j].any() else 0 for j in range(bwide)])
    b_l = float(c_bots[:q_w].mean()) / space
    b_m = float(c_bots[bwide // 3:max(bwide // 3 + 1, 2 * bwide // 3)].mean()) / space
    b_r = float(c_bots[-q_w:].mean()) / space
    return h_m >= max(h_l, h_r) + 0.05 and b_m >= max(b_l, b_r) + 0.035


def _slur_over_line(ink: np.ndarray, block: dict, space: float) -> bool:
    """Check for a slur whose top looks like a half rest above a staff line."""
    if space < 12 or not block.get('sits') or block.get('hangs'):
        return False
    x = round(block['x'])
    top, line = block['top'], block['bottom']
    radius = round(2.25 * space)
    if (not 0.36 * space <= line - top <= 0.7 * space or x < radius or x + radius >= ink.shape[1]
            or top < 0 or line + space >= ink.shape[0]):
        return False
    for direction in (-1, 1):
        side = ink[:, x:x + direction * radius:direction]
        # The arch widens as it approaches the line. A half rest has straight sides.
        crown = np.flatnonzero(side[top + round(0.08 * space)] == 0)
        base = np.flatnonzero(side[line - round(0.25 * space)] == 0)
        if (not len(crown) or not len(base) or crown[0] < 0.25 * space
                or base[0] - crown[0] < 0.22 * space or base[0] < 0.78 * space):
            return False
        # Both arms must continue below the line and move away from the center.
        arm = side[line + round(0.26 * space):line + round(0.7 * space)]
        edges = (arm != 0).argmax(axis=1)
        if (edges.min() < space or edges[-1] - base[0] < 0.3 * space
                or np.abs(np.diff(edges)).max() > 0.24 * space):
            return False
    return True


def _block_length(box: np.ndarray, y: int, high: int, rows: list[float], hangs: bool, sits: bool,
                  core_wide: int) -> Fraction:
    """Returns whole-rest (4) or half-rest (2) duration from line attachment and ledger wings."""
    if hangs and not sits:
        return Fraction(4)
    if sits and not hangs:
        return Fraction(2)
    if box.shape[1] > core_wide + 2 and high >= 4:
        top_w = int(box[:2].any(axis=0).sum())
        bot_w = int(box[-2:].any(axis=0).sum())
        if top_w >= bot_w + 3:
            return Fraction(4)
        if bot_w >= top_w + 3:
            return Fraction(2)
    return Fraction(4) if abs(y - rows[1]) < abs(y + high - rows[2]) else Fraction(2)


def block_rests(layers: dict, ends: list[float], measure: bool = False,
                weights: dict | None = None) -> list[dict]:
    """The printed whole and half rests of a page, as quarter_rests() gives the quarter rests, with 'kind' 'block'.
    With measure, every piece of the size of a block with its measures ('fill', 'square', 'middle'), and 'rest'
    whether it passes."""
    if BLOCK is None:
        return []
    space = layers['space']
    ink = layers['ink'] > 0
    free = layers['free'].astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=8)
    out = []
    for number in range(1, count):
        x, y, wide, high = (int(value) for value in stats[number][:4])
        if not (0.8 * space <= wide <= 3.0 * space and 0.25 * space <= high <= 0.95 * space):
            continue
        at = y + high / 2
        index = next((index for index, staff in enumerate(layers['staves'])
                      if staff['rows'][0] - 2 * space <= at <= staff['rows'][4] + 2 * space
                      and staff['x0'] <= x and x + wide <= staff['x1']), None)
        if index is None or x <= ends[index]:
            continue
        box = ink[y:y + high, x:x + wide]
        middle = (at - layers['staves'][index]['rows'][2]) / space
        if abs(middle) > BLOCK[6] or wide > BLOCK[1] * space:
            cx0, cx1, fill, square = _block_core(box, space)
        else:
            cx0, cx1 = 0, wide
            fill = float(box.mean())
            square = float((box.sum(axis=0) >= 0.8 * high).mean())
        bwide = cx1 - cx0
        bx0, bx1 = x + cx0, x + cx1
        rows = layers['staves'][index]['rows']
        lines = [rows[0] + step * (rows[4] - rows[0]) / 4 for step in range(-2, 7)]
        hangs = any(-HANG[0] * space <= y - line <= HANG[1] * space for line in lines)
        sits = any(SIT[0] * space <= y + high - line <= SIT[1] * space for line in lines)

        def _open_side_clear(is_hanging: bool) -> bool:
            pad_h = max(2, int(round(0.25 * space)))
            cy0, cy1 = (y + high + 1, min(ink.shape[0], y + high + 1 + pad_h)) if is_hanging else (max(0, y - pad_h), y)
            return cy1 > cy0 and float(ink[cy0:cy1, bx0:bx1].mean()) <= 0.12

        # Engraved whole/half rests can be 0.36..0.50 spaces tall; accept crisp rectangles sitting on line 3 or hanging from line 4.
        min_slim_h = 0.30 * space if (float(layers['staves'][index]['thick']) >= 0.18 * space and hangs and not sits and fill >= 0.90 and square >= 0.90) else 0.36 * space
        slim_block = (0.90 * space <= bwide <= 1.80 * space and min_slim_h <= high < BLOCK[2] * space
                      and fill >= 0.84 and square >= 0.82
                      and ((abs(y - rows[1]) <= 0.22 * space and hangs) or (abs(y + high - rows[2]) <= 0.22 * space and sits)))
        if slim_block and not _open_side_clear(hangs and not sits):
            slim_block = False
        # Accept ledger-line whole and half rests outside the staff up to |middle| <= 3.4,
        # or up to |middle| <= 3.88 when explicit horizontal ledger-line wings flank both sides of the block core.
        word_bands_blk = layers.get('words') or []
        in_word_blk = abs(middle) > 2.25 and any(
            wb['top'] - 0.30 * space <= at <= wb['bottom'] + 0.30 * space
            and wb['x0'] - 0.4 * space <= x + wide / 2.0 <= wb['x1'] + 0.4 * space
            for wb in word_bands_blk
        )
        has_ledger_wings = (
            cx0 >= 0.22 * space and (wide - cx1) >= 0.22 * space
            and wide >= bwide + 0.55 * space and high >= 4
        )
        wing_top = int(box[:2].any(axis=0).sum()) if has_ledger_wings else 0
        wing_bot = int(box[-2:].any(axis=0).sum()) if has_ledger_wings else 0
        if has_ledger_wings and abs(middle) > BLOCK[6]:
            if wing_bot >= wing_top + 3:
                sits, hangs = True, False
            elif wing_top >= wing_bot + 3:
                hangs, sits = True, False
        ledger_block = (
            not in_word_blk
            and BLOCK[0] * space <= bwide <= BLOCK[1] * space
            and 0.42 * space <= high <= BLOCK[3] * space
            and (
                (BLOCK[6] < abs(middle) <= 3.4
                 and ((fill >= BLOCK[4] and square >= BLOCK[5]) or (fill >= 0.80 and square >= 0.85))
                 and (hangs or sits))
                or (3.4 < abs(middle) <= 3.88 and has_ledger_wings
                    and fill >= 0.84 and square >= 0.85 and (hangs or sits))
            )
        )
        if ledger_block and not _open_side_clear(hangs and not sits):
            ledger_block = False
        # Wide engraved or handwritten whole and half rests up to 2.25 spaces wide.
        wide_fill = 0.84 if (hangs and not sits and abs(y - rows[1]) <= 0.22 * space) else 0.88
        wide_block = (BLOCK[1] * space < bwide <= 2.25 * space
                      and 0.36 * space <= high <= BLOCK[3] * space
                      and (high >= 0.44 * space or abs(middle) <= 1.35)
                      and fill >= wide_fill and square >= 0.85
                      and abs(middle) <= BLOCK[6]
                      and (hangs or sits)
                      and _open_side_clear(hangs and not sits))
        in_staff_block = (BLOCK[0] * space <= bwide <= BLOCK[1] * space
                          and BLOCK[2] * space <= high <= BLOCK[3] * space
                          and fill >= BLOCK[4] and square >= BLOCK[5]
                          and abs(middle) <= BLOCK[6])
        rest = in_staff_block or slim_block or ledger_block or wide_block
        if rest and not sits:
            if 1.90 <= middle <= 2.50:
                rest = False
            elif not ledger_block and middle > -0.15 and (_is_tie_arc_belly(box, cx0, cx1, space) or _is_tie_arc_belly(box, 0, wide, space)):
                rest = False
        if rest or (measure and wide <= 1.9 * space):
            length = _block_length(box, y, high, rows, hangs, sits, bwide)
            found = {'staff': index, 'x': (bx0 + bx1) / 2, 'x0': bx0, 'x1': bx1, 'top': y, 'bottom': y + high,
                     'middle': middle, 'kind': 'block', 'length': length,
                     'hangs': hangs, 'sits': sits, 'slim': bool(slim_block and not in_staff_block)}
            if measure:
                found.update(fill=fill, square=square, wide=bwide / space, high=high / space, rest=rest)
            out.append(found)
    # Heavy-photocopy thick-line recovery: when staff lines are >= 0.18*sp thick, layers.staff_lines()
    # strips thick/2 + 2 px around each line, shaving or swallowing hanging/sitting block rests.
    # Scan a locally line-core-peeled mask (stripping only round(row +/- thick/2)) and require high SymNet block probability.
    if not measure and any(float(st['thick']) >= 0.18 * space for st in layers['staves']):
        sym_w_p = _symnet_weights(weights)
        if sym_w_p is not None:
            from . import classify
            ink_u8 = ink.astype(np.uint8)
            peeled = ink_u8.copy()
            grey_nb = layers['grey'].copy() if layers.get('grey') is not None else None
            bar_cols_peel: dict[int, list[int]] = {}
            for st_idx_p, st in enumerate(layers['staves']):
                if float(st['thick']) < 0.18 * space:
                    continue
                ht = int(np.floor(float(st['thick']) / 2.0 + 0.5))
                px0 = max(0, int(st['x0'] - space))
                px1 = min(ink_u8.shape[1], int(st['x1'] + space))
                for r_y in st['rows']:
                    ry = int(round(r_y))
                    peeled[max(0, ry - ht):min(ink_u8.shape[0], ry + ht + 1), px0:px1] = 0
                # Also detach full-staff vertical barline strokes so barline-touching rests separate cleanly.
                r0_p = max(0, int(round(float(st['rows'][0]))))
                r4_p = min(ink_u8.shape[0] - 1, int(round(float(st['rows'][4]))))
                c0_p = max(0, int(round(float(st['x0']) + 1.5 * space)))
                c1_p = min(ink_u8.shape[1], int(round(float(st['x1']) + 2)))
                if r4_p > r0_p + 4 and c1_p > c0_p + 4:
                    sub_b = (ink_u8[r0_p:r4_p + 1, c0_p:c1_p] > 0).astype(np.uint8)
                    b_cov = cv2.dilate(sub_b, np.ones((1, 3), np.uint8)).mean(axis=0)
                    for bj in np.nonzero(b_cov >= 0.84)[0]:
                        bc = c0_p + int(bj)
                        if float(sub_b[:, bj].mean()) >= 0.50:
                            bar_cols_peel.setdefault(st_idx_p, []).append(bc)
                            y_b0 = max(0, r0_p - int(0.35 * space))
                            y_b1 = min(ink_u8.shape[0], r4_p + int(0.35 * space) + 1)
                            x_b0 = max(0, bc - 2)
                            x_b1 = min(ink_u8.shape[1], bc + 3)
                            peeled[y_b0:y_b1, x_b0:x_b1] = 0
                            if grey_nb is not None:
                                grey_nb[y_b0:y_b1, x_b0:x_b1] = 255
            p_cnt, p_labels, p_stats, _ = cv2.connectedComponentsWithStats(peeled, connectivity=8)
            peel_cands: list[dict] = []
            pad_c = max(2, int(round(0.20 * space)))
            for k in range(1, p_cnt):
                x, y, wide, high, _ = (int(v) for v in p_stats[k])
                min_peel_cc_h = max(3, int(round(0.11 * space))) if wide >= 1.1 * space else 0.22 * space
                if not (0.85 * space <= wide <= 2.45 * space and min_peel_cc_h <= high <= 1.55 * space):
                    continue
                if high > 0.62 * space:
                    # Trim thin 1-2 px vertical scratch whiskers extending above/below a solid block core.
                    cc_mask = (p_labels[y:y + high, x:x + wide] == k)
                    thick_rows = np.nonzero(cc_mask.sum(axis=1) >= max(3, int(round(0.35 * min(wide, 1.5 * space)))))[0]
                    if len(thick_rows) < 3:
                        continue
                    tr0, tr1 = int(thick_rows[0]), int(thick_rows[-1]) + 1
                    y += tr0
                    high = tr1 - tr0
                min_peel_h = max(3, int(round(0.13 * space))) if wide >= 1.1 * space else 0.22 * space
                if not (min_peel_h <= high <= 0.85 * space):
                    continue
                at = y + high / 2.0
                index = next((i for i, st in enumerate(layers['staves'])
                              if float(st['thick']) >= 0.18 * space
                              and st['rows'][0] - 1.5 * space <= at <= st['rows'][4] + 1.5 * space
                              and st['x0'] <= x and x + wide <= st['x1']), None)
                if index is None or x <= ends[index] + 0.3 * space:
                    continue
                if any(b['staff'] == index and abs(float(b['x']) - (x + wide / 2.0)) <= 0.8 * space
                       and abs(0.5 * (float(b['top']) + float(b['bottom'])) - at) <= 0.8 * space for b in out):
                    continue
                st = layers['staves'][index]
                ht = int(np.floor(float(st['thick']) / 2.0 + 0.5))
                p_box = peeled[y:y + high, x:x + wide]
                p_cols = np.nonzero(p_box.sum(axis=0) >= max(2, int(np.ceil(0.60 * high))))[0]
                cx0_p, cx1_p = (int(p_cols[0]), int(p_cols[-1]) + 1) if len(p_cols) >= 2 else (0, wide)
                if (cx1_p - cx0_p) < 0.80 * space:
                    cx0_p, cx1_p = 0, wide
                bx0_p, bx1_p = x + cx0_p, x + cx1_p
                hangs = sits = False
                for r_y in st['rows']:
                    ry = int(round(r_y))
                    r0, r1 = max(0, ry - ht), min(ink_u8.shape[0], ry + ht + 1)
                    line_ink = float(np.logical_and(ink_u8[r0:r1, bx0_p:bx1_p] > 0,
                                                    grey_nb[r0:r1, bx0_p:bx1_p] < 250 if grey_nb is not None else True).mean())
                    if abs(y - r1) <= 1:
                        if (line_ink >= 0.72
                                and float(peeled[max(0, r0 - pad_c):r0, bx0_p:bx1_p].mean()) <= 0.18
                                and float(peeled[min(ink_u8.shape[0], y + high + 1):min(ink_u8.shape[0], y + high + 1 + pad_c), bx0_p:bx1_p].mean()) <= 0.18):
                            hangs = True
                            break
                    if abs((y + high) - r0) <= 1:
                        if (line_ink >= 0.72
                                and float(peeled[r1:min(ink_u8.shape[0], r1 + pad_c), bx0_p:bx1_p].mean()) <= 0.18
                                and float(peeled[max(0, y - pad_c):y, bx0_p:bx1_p].mean()) <= 0.18):
                            sits = True
                            break
                if not (hangs or sits):
                    continue
                y_f0 = max(0, y - ht) if (hangs and not sits) else y
                y_f1 = min(ink.shape[0], y + high + ht) if (sits and not hangs) else (y + high)
                high_f = y_f1 - y_f0
                if (bx1_p - bx0_p) > BLOCK[1] * space:
                    sub_cx0, sub_cx1, fill, square = _block_core(ink[y_f0:y_f1, bx0_p:bx1_p], space)
                    bx0, bx1 = bx0_p + sub_cx0, bx0_p + sub_cx1
                else:
                    bx0, bx1 = bx0_p, bx1_p
                    c_box = ink[y_f0:y_f1, bx0:bx1]
                    fill = float(c_box.mean()) if c_box.size else 0.0
                    square = float((c_box.sum(axis=0) >= 0.75 * high_f).mean()) if c_box.size else 0.0
                bwide = bx1 - bx0
                if not (0.88 * space <= bwide <= 2.20 * space and fill >= 0.80 and square >= 0.75):
                    continue
                mx0, mx1 = bx0 + bwide // 4, max(bx0 + bwide // 4 + 1, bx1 - bwide // 4)
                adj_y = (y + high - 1) if (sits and not hangs) else y
                if float(ink[adj_y, mx0:mx1].mean()) < 0.85:
                    continue
                peel_ink_box = ink[y:y + high, x:x + wide]
                if _is_tie_arc_belly(peel_ink_box, bx0 - x, bx1 - x, space) or _is_tie_arc_belly(peel_ink_box, 0, wide, space):
                    continue
                at_f = 0.5 * (y_f0 + y_f1)
                middle = (at_f - st['rows'][2]) / space
                if not sits and 1.90 <= middle <= 2.50:
                    continue
                peel_cands.append({
                    'staff': index, 'x': (bx0 + bx1) / 2.0, 'x0': bx0, 'x1': bx1,
                    'top': y_f0, 'bottom': y_f1, 'middle': middle, 'kind': 'block',
                    'length': Fraction(4) if hangs else Fraction(2),
                    'hangs': hangs, 'sits': sits, 'slim': False,
                    'fill': fill, 'square': square, 'bwide': bwide,
                })
            if peel_cands:
                p_pts = [(c['staff'], float(c['x']), 0.5 * (float(c['top']) + float(c['bottom']))) for c in peel_cands]
                lay_peel = dict(layers, grey=grey_nb) if grey_nb is not None else layers
                p_prs = classify.classify_points(lay_peel, p_pts, sym_w_p)
                noise_idx = classify.CLASSES.index('noise')
                staves_p = layers['staves']
                for cand, pr in zip(peel_cands, p_prs):
                    p_blk = float(pr[4] + pr[5])
                    p_hd = float(pr[0] + pr[1] + pr[2] + pr[3])
                    p_ns = float(pr[noise_idx])
                    min_p_blk = 0.70 if (cand.get('hangs') and not cand.get('sits') and p_hd <= 0.05) else 0.75
                    sys_c = staves_p[cand['staff']]['system']
                    has_sys_mate = p_hd <= 0.05 and any(
                        o['staff'] != cand['staff'] and staves_p[o['staff']]['system'] == sys_c
                        and bool(o.get('hangs')) == bool(cand.get('hangs'))
                        and bool(o.get('sits')) == bool(cand.get('sits'))
                        and abs(float(o['x']) - float(cand['x'])) <= 0.65 * space
                        for o in out
                    )
                    empty_peel_solo = False
                    if (not has_sys_mate and cand.get('hangs') and not cand.get('sits')
                            and p_hd <= 0.02
                            and 1.30 * space <= cand.get('bwide', 0.0) <= 2.15 * space
                            and cand.get('fill', 0.0) >= 0.80 and cand.get('square', 0.0) >= 0.75
                            and abs(float(cand['middle']) + 0.80) <= 0.25):
                        si_e = cand['staff']
                        st_e = staves_p[si_e]
                        cx_e = float(cand['x'])
                        b_edges = [bc for bc in sorted(bar_cols_peel.get(si_e, ())) if bc > ends[si_e] + 0.3 * space]
                        b_l = max((bc for bc in b_edges if bc < cx_e - 0.3 * space), default=float(ends[si_e]))
                        b_r = min((bc for bc in b_edges if bc > cx_e + 0.3 * space), default=float(st_e['x1']))
                        if b_r - b_l >= 2.5 * space:
                            ry_e0 = max(0, int(round(float(st_e['rows'][0]) - 1.2 * space)))
                            ry_e1 = min(ink_u8.shape[0], int(round(float(st_e['rows'][4]) + 1.2 * space)))
                            rx_l0 = max(0, int(round(b_l + 0.25 * space)))
                            rx_l1 = max(rx_l0, int(round(float(cand['x0']) - 0.25 * space)))
                            rx_r0 = min(ink_u8.shape[1], int(round(float(cand['x1']) + 0.25 * space)))
                            rx_r1 = max(rx_r0, int(round(b_r - 0.25 * space)))
                            has_tall = False
                            for s_x0, s_x1 in ((rx_l0, rx_l1), (rx_r0, rx_r1)):
                                if s_x1 > s_x0 + 2:
                                    oc_n, _, oc_st, _ = cv2.connectedComponentsWithStats(peeled[ry_e0:ry_e1, s_x0:s_x1], connectivity=8)
                                    if any(int(oc_st[j, cv2.CC_STAT_HEIGHT]) >= max(4, int(round(0.20 * space)))
                                           and int(oc_st[j, cv2.CC_STAT_AREA]) >= 6 for j in range(1, oc_n)):
                                        has_tall = True
                                        break
                            if not has_tall:
                                empty_peel_solo = True
                    if ((abs(float(cand['middle'])) <= 1.50 or has_sys_mate)
                            and ((p_blk >= min_p_blk and p_hd <= 0.14 and p_ns <= 0.15) or has_sys_mate)) or empty_peel_solo:
                        cand['bar_peeled'] = True
                        out.append(cand)
    # Barline-touching block rest recovery: detach full-staff vertical barline strokes from `free`
    # when a photocopy merges a barline-adjacent hanging/sitting block rest into the barline CC.
    if not measure:
        sym_w_b = _symnet_weights(weights)
        if sym_w_b is not None:
            from . import classify
            free_nb = free.copy()
            bar_cols_by_st: dict[int, list[int]] = {}
            for st_idx, st in enumerate(layers['staves']):
                r0_b = max(0, int(round(float(st['rows'][0]))))
                r4_b = min(ink.shape[0] - 1, int(round(float(st['rows'][4]))))
                c0_b = max(0, int(round(float(ends[st_idx]) + 0.5 * space)))
                c1_b = min(ink.shape[1], int(round(float(st['x1']) + 2)))
                if r4_b <= r0_b + 4 or c1_b <= c0_b + 4:
                    continue
                col_cov = ink[r0_b:r4_b + 1, c0_b:c1_b].mean(axis=0)
                b_cols = [c0_b + int(j) for j in np.nonzero(col_cov >= 0.85)[0]]
                if b_cols:
                    bar_cols_by_st[st_idx] = b_cols
                    for bc in b_cols:
                        free_nb[max(0, r0_b - int(0.4 * space)):min(ink.shape[0], r4_b + int(0.4 * space) + 1),
                                max(0, bc - 2):min(ink.shape[1], bc + 3)] = 0
            if bar_cols_by_st:
                nb_cnt, _, nb_stats, _ = cv2.connectedComponentsWithStats(free_nb, connectivity=8)
                nb_cands: list[dict] = []
                for k in range(1, nb_cnt):
                    x, y, wide, high, _ = (int(v) for v in nb_stats[k])
                    if not (0.85 * space <= wide <= 2.35 * space and 0.34 * space <= high <= 0.92 * space):
                        continue
                    at = y + high / 2.0
                    index = next((i for i, st in enumerate(layers['staves'])
                                  if i in bar_cols_by_st
                                  and st['rows'][0] - 1.5 * space <= at <= st['rows'][4] + 1.5 * space
                                  and st['x0'] <= x and x + wide <= st['x1']), None)
                    if index is None or x <= ends[index] + 0.3 * space:
                        continue
                    # Only inspect CCs that actually touched a zeroed barline column.
                    if not any(x - 4 <= bc <= x + wide + 4 for bc in bar_cols_by_st[index]):
                        continue
                    if any(b['staff'] == index and abs(float(b['x']) - (x + wide / 2.0)) <= 0.8 * space
                           and abs(0.5 * (float(b['top']) + float(b['bottom'])) - at) <= 0.8 * space for b in out):
                        continue
                    box = ink[y:y + high, x:x + wide]
                    cx0, cx1, fill, square = _block_core(box, space) if wide > BLOCK[1] * space else (
                        0, wide, float(box.mean()), float((box.sum(axis=0) >= 0.78 * high).mean())
                    )
                    bwide = cx1 - cx0
                    bx0, bx1 = x + cx0, x + cx1
                    if not (0.88 * space <= bwide <= 2.25 * space and fill >= 0.82 and square >= 0.78):
                        continue
                    rows = layers['staves'][index]['rows']
                    middle = (at - rows[2]) / space
                    if abs(middle) > 1.85:
                        continue
                    hangs = any(-HANG[0] * space <= y - line <= HANG[1] * space for line in rows)
                    sits = any(SIT[0] * space <= y + high - line <= SIT[1] * space for line in rows)
                    if not (hangs or sits):
                        continue
                    pad_h = max(2, int(round(0.25 * space)))
                    is_hg = hangs and not sits
                    cy0, cy1 = (y + high + 1, min(ink.shape[0], y + high + 1 + pad_h)) if is_hg else (max(0, y - pad_h), y)
                    if cy1 <= cy0 or float(ink[cy0:cy1, bx0:bx1].mean()) > 0.12:
                        continue
                    if _is_tie_arc_belly(box, cx0, cx1, space) or _is_tie_arc_belly(box, 0, wide, space):
                        continue
                    nb_cands.append({
                        'staff': index, 'x': (bx0 + bx1) / 2.0, 'x0': bx0, 'x1': bx1,
                        'top': y, 'bottom': y + high, 'middle': middle, 'kind': 'block',
                        'length': _block_length(box, y, high, rows, hangs, sits, bwide),
                        'hangs': hangs, 'sits': sits, 'slim': False,
                    })
                if nb_cands:
                    nb_pts = [(c['staff'], float(c['x']), 0.5 * (float(c['top']) + float(c['bottom']))) for c in nb_cands]
                    nb_prs = classify.classify_points(layers, nb_pts, sym_w_b)
                    noise_idx = classify.CLASSES.index('noise')
                    for cand, pr in zip(nb_cands, nb_prs):
                        p_blk = float(pr[4] + pr[5])
                        p_hd = float(pr[0] + pr[1] + pr[2] + pr[3])
                        p_ns = float(pr[noise_idx])
                        if p_blk >= 0.85 and p_hd <= 0.08 and p_ns <= 0.12:
                            out.append(cand)
    if not measure and out:
        sym_w = _symnet_weights(weights)
        if sym_w is not None:
            from . import classify
            pts = [(r['staff'], float(r['x']), float((r['top'] + r['bottom']) / 2.0)) for r in out]
            probs_all = classify.classify_points(layers, pts, sym_w)
            drop = set()
            noise_idx = classify.CLASSES.index('noise')
            staves_d = layers['staves']
            grey_src = layers.get('grey')
            for i, (r, pr) in enumerate(zip(out, probs_all)):
                if r.get('bar_peeled'):
                    if _slur_over_line(ink, r, space):
                        drop.add(i)
                    continue
                p_block = float(pr[4] + pr[5])
                p_noise = float(pr[noise_idx])
                p_head = float(pr[0] + pr[1] + pr[2] + pr[3])
                if ((r.get('slim') and p_noise >= 0.90 and p_block < 0.05)
                        or (p_noise >= 0.95 and p_block < 0.03)
                        or (p_block < 0.03 and (p_noise + p_head) >= 0.90)
                        or (abs(float(r['middle'])) >= 1.50 and p_block < 0.05 and (p_noise + p_head) >= 0.85)):
                    # In narrow empty measures (<= 3 spaces between barlines), flanking vertical barlines can
                    # enter SymNet's patch and look like noise; re-score after masking flanking full-staff bars.
                    if grey_src is not None and abs(float(r['middle'])) < 1.50 and r.get('hangs') != r.get('sits'):
                        st_r = staves_d[r['staff']]
                        r0_r = max(0, int(round(float(st_r['rows'][0]))))
                        r4_r = min(ink.shape[0] - 1, int(round(float(st_r['rows'][4]))))
                        wx0 = max(0, int(round(float(r['x']) - 2.6 * space)))
                        wx1 = min(ink.shape[1], int(round(float(r['x']) + 2.6 * space)) + 1)
                        if r4_r > r0_r + 4 and wx1 > wx0 + 4:
                            col_cov_r = (ink[r0_r:r4_r + 1, wx0:wx1]).mean(axis=0)
                            bar_cs = [wx0 + int(bj) for bj in np.nonzero(col_cov_r >= 0.85)[0]
                                      if wx0 + int(bj) < int(r['x0']) - 1 or wx0 + int(bj) > int(r['x1']) + 1]
                            if bar_cs:
                                grey_nb_r = grey_src.copy()
                                yb0 = max(0, r0_r - int(0.4 * space))
                                yb1 = min(ink.shape[0], r4_r + int(0.4 * space) + 1)
                                for bc in bar_cs:
                                    grey_nb_r[yb0:yb1, max(0, bc - 2):min(ink.shape[1], bc + 3)] = 255
                                pr_nb = classify.classify_points(dict(layers, grey=grey_nb_r), [pts[i]], sym_w)[0]
                                if float(pr_nb[4] + pr_nb[5]) >= 0.70 and float(pr_nb[0] + pr_nb[1] + pr_nb[2] + pr_nb[3]) <= 0.10 and float(pr_nb[noise_idx]) <= 0.15:
                                    out[i]['bar_peeled'] = True
                                    continue
                    drop.add(i)
            if drop:
                out = [r for i, r in enumerate(out) if i not in drop]
    return out


def rest_dot(layers: dict, rest: dict, bars: list[float] | None = None) -> bool:
    """Returns True when an augmentation dot stands immediately to the right of a rest."""
    bare, space = layers['bare'], layers['space']
    h, w = bare.shape
    dx0 = float(rest['x1']) + 0.18 * space
    dx1 = float(rest['x1']) + 1.15 * space
    dy0 = float(rest['top']) - 0.35 * space
    dy1 = float(rest['bottom']) + 0.35 * space
    # For a quarter rest, an augmentation dot always sits near the vertical center of the rest (Space 3/2 or the
    # voice-shifted rest's own middle), never at the very bottom hook or outside the staff lines.
    staves = layers.get('staves') or []
    st_i = rest.get('staff')
    if rest.get('kind') == 'quarter':
        rest_cy = 0.5 * (float(rest['top']) + float(rest['bottom']))
        dy0 = max(dy0, rest_cy - 1.05 * space)
        dy1 = min(dy1, rest_cy + 0.85 * space)
        if st_i is not None and 0 <= int(st_i) < len(staves):
            rows = staves[int(st_i)]['rows']
            if abs(float(rest.get('middle', 0.0))) <= 1.85:
                dy0 = max(dy0, float(rows[0]) + 0.10 * space)
                dy1 = min(dy1, float(rows[4]) - 0.10 * space)
    # Pad the CC window so a real dot near dx0/dx1 is wholly inside while clipped pieces of the rest,
    # barlines, stems, or noteheads touch the padded border (or grow larger than a dot) and are rejected.
    px0 = max(0, int(rest['x1'] + 0.08 * space))
    px1 = min(w, int(rest['x1'] + 1.35 * space))
    py0 = max(0, int(rest['top'] - 0.55 * space))
    py1 = min(h, int(rest['bottom'] + 0.55 * space))
    win_h, win_w = py1 - py0, px1 - px0
    if win_w < 3 or win_h < 3:
        return False
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(bare[py0:py1, px0:px1].astype(np.uint8)), connectivity=8
    )
    bar_xs = bars or ()
    for k in range(1, count):
        dx, dy, dw, dh, area = (int(v) for v in stats[k])
        if dx == 0 or dy == 0 or dx + dw >= win_w or dy + dh >= win_h:
            continue
        if 0.18 * space <= dw <= 0.55 * space and 0.18 * space <= dh <= 0.55 * space:
            if area >= 0.55 * dw * dh and 0.55 <= dw / dh <= 1.65:
                gx = px0 + dx + 0.5 * dw
                gy = py0 + dy + 0.5 * dh
                if dx0 <= gx <= dx1 and dy0 <= gy <= dy1:
                    if any(float(rest['x1']) - 0.10 * space <= bx <= gx + 0.20 * space for bx in bar_xs):
                        continue
                    # Reject specks past an undetected barline / double-barline stroke between rest and dot.
                    if rest.get('kind') == 'quarter' and st_i is not None and 0 <= int(st_i) < len(staves):
                        rows_b = staves[int(st_i)]['rows']
                        by_top = max(0, int(rows_b[0] - 0.15 * space))
                        by_bot = min(h, int(rows_b[4] + 0.15 * space) + 1)
                        sx0 = max(0, int(round(float(rest['x1']) + 0.05 * space)))
                        sx1 = min(w, int(round(gx + 0.25 * space)) + 1)
                        if sx1 > sx0 and by_bot > by_top:
                            col_sums = (layers['ink'][by_top:by_bot, sx0:sx1] > 0).sum(axis=0)
                            if col_sums.size and int(col_sums.max()) >= int(round(3.1 * space)):
                                continue
                    return True
    return False


def eighth_rests(layers: dict, ends: list[float], heads: list[dict], bars: dict[int, list[float]],
                 weights: dict | None = None) -> list[dict]:
    """Detects printed eighth rests (1/2 beat) and sixteenth rests (1/4 beat) standing free of notes and barlines."""
    space = layers['space']
    bare = layers['bare'].astype(np.uint8)
    out = []
    for index, staff in enumerate(layers['staves']):
        rows = staff['rows']
        y0 = max(0, int(rows[0] - 0.6 * space))
        y1 = min(bare.shape[0], int(rows[4] + 0.6 * space) + 1)
        if y1 <= y0:
            continue
        bridge_h = max(3, int(round(staff['thick'] + 2))) | 1
        region = cv2.morphologyEx(np.ascontiguousarray(bare[y0:y1]), cv2.MORPH_CLOSE, np.ones((bridge_h, 1), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
        staff_heads = [h for h in heads if h['staff'] == index]
        staff_bars = bars.get(index, [])
        for k in range(1, count):
            x, y, wide, high, area = (int(v) for v in stats[k])
            if x <= ends[index] + 0.3 * space or x + wide > staff['x1']:
                continue
            if not (1.45 * space <= high <= 3.1 * space and 0.60 * space <= wide <= 1.45 * space):
                continue
            gy = y + y0
            cx, cy = x + wide / 2.0, gy + high / 2.0
            if abs(cy - rows[2]) > 1.25 * space:
                continue
            # Reject any candidate that overlaps a barline, notehead bbox, or stem span.
            if _overlaps_music(x, x + wide, gy, gy + high, space, staff_heads, staff_bars):
                continue
            piece = labels[y:y + high, x:x + wide] == k
            fill = float(piece.mean())
            if not (0.16 <= fill <= 0.52):
                continue
            # Must close no large hole (rules out clefs, hollow notes, flats, sharps, naturals).
            pad = (~np.pad(piece, 1)).astype(np.uint8)
            hc, hlab, hstats, _ = cv2.connectedComponentsWithStats(pad, connectivity=4)
            if any(hlab[0, 0] != j and hstats[j, cv2.CC_STAT_AREA] >= 0.03 * space * space for j in range(1, hc)):
                continue
            # Eighth / sixteenth rests slant forward from bottom-left to top-right and have a heavy bulb at top-left.
            top_half = piece[:high // 2]
            bot_half = piece[high // 2:]
            top_cols = np.nonzero(top_half)[1]
            bot_cols = np.nonzero(bot_half)[1]
            if len(top_cols) < 5 or len(bot_cols) < 5:
                continue
            # Bottom half must be narrow (a single diagonal tail) and lie left/center of top-right hook.
            bot_widths = bot_half.sum(axis=1)
            bot_widths = bot_widths[bot_widths > 0]
            if not len(bot_widths) or float(np.median(bot_widths)) > 0.38 * space:
                continue
            top_right_x = float(np.percentile(np.nonzero(piece[:max(2, high // 3)])[1], 90)) if piece[:max(2, high // 3)].any() else 0.0
            bot_end_x = float(np.mean(np.nonzero(piece[max(0, high - max(2, high // 4)):])[1])) if piece[max(0, high - max(2, high // 4)):].any() else wide
            if top_right_x - bot_end_x < 0.25 * space:
                continue
            # Top-left bulb has substantial ink mass compared to bottom-right quadrant (which is empty paper).
            tl_mass = float(piece[:high // 2, :max(1, wide // 2)].mean())
            br_mass = float(piece[high // 2:, max(1, wide // 2):].mean())
            if tl_mass < 0.20 or br_mass > 0.14:
                continue
            # Distinguish 16th rest (two stacked bulbs -> taller and ink in middle-left) from 8th rest.
            mid_left = float(piece[int(0.35 * high):int(0.68 * high), :max(1, int(0.55 * wide))].mean())
            is_16th = high >= 2.25 * space and mid_left >= 0.28
            out.append({
                'staff': index, 'x': cx, 'x0': x, 'x1': x + wide, 'top': gy, 'bottom': gy + high,
                'middle': (cy - rows[2]) / space,
                'kind': '16th' if is_16th else 'eighth',
                'length': Fraction(1, 4) if is_16th else Fraction(1, 2),
            })
    sym_w = _symnet_weights(weights)
    if sym_w is not None and out:
        from . import classify
        pts = [(r['staff'], float(r['x']), float((r['top'] + r['bottom']) / 2.0)) for r in out]
        probs_all = classify.classify_points(layers, pts, sym_w)
        gated = []
        noise_idx_e = classify.CLASSES.index('noise')
        for rest, probs in zip(out, probs_all):
            p_head = float(probs[0] + probs[1] + probs[2] + probs[3])
            p_rest = float(probs[4] + probs[5] + probs[6] + probs[7] + probs[8])
            if p_head >= 0.45 or p_rest < 0.15:
                continue
            if float(probs[noise_idx_e]) >= 0.50 and float(probs[7] + probs[8]) < 0.15:
                continue
            # Reject quarter rests misread as eighth rests so neural_rest_candidates keeps their 1-beat duration.
            if float(probs[6]) >= 0.70 and float(probs[7] + probs[8]) < 0.25:
                continue
            gated.append(rest)
        out = gated
    return out


_NEURAL_REST_MAP = {
    4: ('block', Fraction(4)),
    5: ('block', Fraction(2)),
    6: ('quarter', Fraction(1)),
    7: ('eighth', Fraction(1, 2)),
    8: ('16th', Fraction(1, 4)),
}


def _max_hole_area(piece: np.ndarray, space: float) -> float:
    """Returns the largest interior paper hole area in square staff spaces."""
    pad = (~np.pad(piece, 1)).astype(np.uint8)
    hc, hlab, hstats, _ = cv2.connectedComponentsWithStats(pad, connectivity=4)
    areas = [float(hstats[j, cv2.CC_STAT_AREA]) / (space * space) for j in range(1, hc) if hlab[0, 0] != j]
    return max(areas) if areas else 0.0


def _slim_rest_swing(piece: np.ndarray, space: float) -> bool:
    """Returns True when a slim isolated stroke shows the vertical zig-zag swing of a quarter rest."""
    high, wide = piece.shape
    if high < 8 or wide < 3:
        return False
    rows = [np.nonzero(row)[0] for row in piece]
    rows = [row for row in rows if len(row)]
    if len(rows) < int(0.8 * high):
        return False
    for edge in (np.array([row[0] for row in rows]), np.array([row[-1] for row in rows])):
        if (np.abs(edge - np.median(edge)) <= 0.12 * space).mean() > 0.88:
            return False
    middle = np.array([np.nonzero(row)[0].mean() if row.any() else np.nan for row in piece]) / space
    parts = []
    for number in range(8):
        part = middle[int(high * number / 8):max(int(high * number / 8) + 1, int(high * (number + 1) / 8))]
        if np.isnan(part).all():
            return False
        parts.append(float(np.nanmean(part)))
    right = max(parts[1], parts[2])
    back = min(parts[3], parts[4])
    again = max(parts[4], parts[5])
    return (right - parts[0] >= 0.05 and right - back >= 0.05
            and again - back >= 0.02 and again - min(parts[6], parts[7]) >= 0.04)


def neural_rest_candidates(layers: dict, ends: list[float], heads: list[dict],
                           bars: dict[int, list[float]], existing: list[dict],
                           weights: dict | None = None, threshold: float = 0.85) -> list[dict]:
    """Finds isolated non-head marks and near-miss blocks, and classifies them with local SymNet.

    Uses cross-staff system alignment for mid-confidence candidates and returns an empty list when SymNet
    weights are disabled or unavailable.
    """
    sym_w = _symnet_weights(weights)
    if sym_w is None:
        return []
    from . import classify
    space = layers['space']
    bare = layers['bare'].astype(np.uint8)
    free = layers['free'].astype(np.uint8)
    ink = layers['ink'] > 0
    staves = layers['staves']
    heads_by_staff = {i: [h for h in heads if h['staff'] == i] for i in range(len(staves))}
    existing_by_staff = {i: [r for r in existing if r['staff'] == i] for i in range(len(staves))}
    cands: list[dict] = []

    # Group A: isolated non-head connected components on staff-line-bridged bare ink.
    for index, staff in enumerate(staves):
        rows = staff['rows']
        y0 = max(0, int(rows[0] - 3.2 * space))
        y1 = min(bare.shape[0], int(rows[4] + 3.2 * space) + 1)
        if y1 <= y0:
            continue
        bridge_h = max(3, int(round(staff['thick'] + 2))) | 1
        region = cv2.morphologyEx(np.ascontiguousarray(bare[y0:y1]), cv2.MORPH_CLOSE, np.ones((bridge_h, 1), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
        sh = heads_by_staff[index]
        sb = bars.get(index, [])
        se = existing_by_staff[index]
        small_frags: list[tuple[int, int, int, int, int]] = []
        for k in range(1, count):
            x, y, wide, high, _ = (int(v) for v in stats[k])
            if x <= ends[index] + 0.2 * space or x + wide > staff['x1']:
                continue
            gy = y + y0
            cx, cy = x + wide / 2.0, gy + high / 2.0
            middle = (cy - rows[2]) / space
            if 0.20 * space <= wide <= 1.25 * space and 0.20 * space <= high < 1.05 * space and abs(middle) <= 2.2:
                if not _overlaps_music(x, x + wide, gy, gy + high, space, sh, sb, se):
                    small_frags.append((x, y, wide, high, k))
                continue
            if not (0.35 * space <= wide <= 1.45 * space and 1.05 * space <= high <= 3.6 * space):
                continue
            if abs(middle) > 3.5:
                continue
            if _overlaps_music(x, x + wide, gy, gy + high, space, sh, sb, se):
                continue
            piece = labels[y:y + high, x:x + wide] == k
            hole_area = _max_hole_area(piece, space)
            if hole_area >= 0.42:
                continue
            has_swing = hole_area < 0.09 and (_slim_rest_swing(piece, space) or _rest_shape(piece, space)
                                              or _hand_zig_shape(piece, space))
            zig_swing = hole_area < 0.09 and _slim_rest_swing(piece, space)
            _rows_nz = [np.nonzero(r)[0] for r in piece]
            _rows_nz = [r for r in _rows_nz if len(r)]
            _straight_edge = len(_rows_nz) >= int(0.8 * high) and any(
                (np.abs(e - np.median(e)) <= 0.12 * space).mean() > 0.85
                for e in (np.array([r[0] for r in _rows_nz]), np.array([r[-1] for r in _rows_nz]))
            )
            cands.append({
                'staff': index, 'x': cx, 'cy': cy, 'x0': x, 'x1': x + wide, 'top': gy, 'bottom': gy + high,
                'middle': middle, 'is_block': False, 'hole_area': hole_area, 'has_swing': has_swing,
                'zig_swing': zig_swing,
                'straight_stem': (not has_swing and _straight_edge and wide <= 0.55 * space),
                'slim_swing': (has_swing and 0.35 * space <= wide <= 0.72 * space
                               and 1.70 * space <= high <= 2.40 * space),
            })
        # Reconnect diagonal eighth rests split in two across a removed staff line without merging adjacent notes.
        small_frags.sort(key=lambda f: (f[1], f[0]))
        used_frags: set[int] = set()
        for fi, (ax, ay, aw, ah, ak) in enumerate(small_frags):
            if fi in used_frags:
                continue
            for fj in range(fi + 1, len(small_frags)):
                if fj in used_frags:
                    continue
                bx, by, bw, bh, bk = small_frags[fj]
                vgap = by - (ay + ah)
                if vgap > 0.42 * space:
                    break
                if vgap < -0.15 * space:
                    continue
                if min(ax + aw, bx + bw) < max(ax, bx) - 0.15 * space:
                    continue
                mx0, mx1 = min(ax, bx), max(ax + aw, bx + bw)
                my0, my1 = min(ay, by), max(ay + ah, by + bh)
                mw, mh = mx1 - mx0, my1 - my0
                if not (0.40 * space <= mw <= 1.35 * space and 1.05 * space <= mh <= 2.45 * space):
                    continue
                mgy0, mgy1 = y0 + my0, y0 + my1
                if _overlaps_music(mx0, mx1, mgy0, mgy1, space, sh, sb, se):
                    continue
                merged_piece = (labels[my0:my1, mx0:mx1] == ak) | (labels[my0:my1, mx0:mx1] == bk)
                if _max_hole_area(merged_piece, space) >= 0.09:
                    continue
                used_frags.add(fi)
                used_frags.add(fj)
                mcx, mcy = (mx0 + mx1) / 2.0, (mgy0 + mgy1) / 2.0
                cands.append({
                    'staff': index, 'x': mcx, 'cy': mcy, 'x0': mx0, 'x1': mx1, 'top': mgy0, 'bottom': mgy1,
                    'middle': (mcy - rows[2]) / space, 'is_block': False, 'hole_area': 0.0, 'slim_swing': False,
                })
                break

    # Group B: near-miss rectangular blocks on free ink (including ledger-line wings and wide handwritten blocks).
    word_bands_b = layers.get('words') or []
    count, _, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=8)
    for k in range(1, count):
        x, y, wide, high = (int(v) for v in stats[k][:4])
        if not (0.8 * space <= wide <= 4.1 * space and 0.28 * space <= high <= 1.48 * space):
            continue
        at = y + high / 2.0
        index = next((i for i, staff in enumerate(staves)
                      if staff['rows'][0] - 2.0 * space <= at <= staff['rows'][4] + 2.0 * space
                      and staff['x0'] <= x and x + wide <= staff['x1']), None)
        if index is None or x <= ends[index]:
            continue
        rows = staves[index]['rows']
        middle = (at - rows[2]) / space
        if abs(middle) > 3.5:
            continue
        if abs(middle) > 2.25 and any(
            wb['top'] - 0.35 * space <= at <= wb['bottom'] + 0.35 * space
            and wb['x0'] - 0.5 * space <= x + wide / 2.0 <= wb['x1'] + 0.5 * space
            for wb in word_bands_b
        ):
            continue
        box = ink[y:y + high, x:x + wide]
        cx0, cx1, fill, square = _block_core(box, space)
        bwide = cx1 - cx0
        bx0, bx1 = x + cx0, x + cx1
        is_wide_hw = bwide > 2.35 * space
        if is_wide_hw:
            if not (bwide <= 3.90 * space and abs(middle) <= 1.20 and fill >= 0.60 and square >= 0.18):
                continue
        elif not (0.80 * space <= bwide <= 2.35 * space and high <= 1.05 * space and fill >= 0.65 and square >= 0.20):
            continue
        sh = heads_by_staff[index]
        sb = bars.get(index, [])
        se = existing_by_staff[index]
        if _overlaps_music(bx0, bx1, y, y + high, space, sh, sb, se):
            continue
        lines = [rows[0] + step * (rows[4] - rows[0]) / 4 for step in range(-2, 7)]
        hangs = any(-HANG[0] * space <= y - line <= HANG[1] * space for line in lines)
        sits = any(SIT[0] * space <= y + high - line <= SIT[1] * space for line in lines)
        sits_thick = any(0.0 <= y + high - line <= 0.35 * space for line in lines) or any(
            -0.25 * space <= y - line <= 0.15 * space for line in lines
        )
        # Reject horizontal slurs hanging directly under the top/bottom staff lines (rows[0]/rows[4]) or curved tie-arc bellies.
        if hangs and not sits and (-2.15 <= middle <= -1.45 or 1.90 <= middle <= 2.50):
            continue
        if not sits and 1.90 <= middle <= 2.50:
            continue
        if middle > -0.15 and not sits and (_is_tie_arc_belly(box, cx0, cx1, space) or _is_tie_arc_belly(box, 0, wide, space)):
            continue
        # Check whether this wide handwritten block stands alone in an otherwise completely empty measure.
        empty_bar_solo = False
        if is_wide_hw and (hangs or sits or sits_thick) and abs(middle) <= 0.85 and fill >= 0.60 and square >= 0.22:
            st_edges = [bx for bx in sorted(sb) if staves[index]['x0'] + 2 * space < bx < staves[index]['x1'] - space]
            cx_m = 0.5 * (bx0 + bx1)
            m_left = max((bx for bx in st_edges if bx < cx_m), default=float(ends[index]))
            m_right = min((bx for bx in st_edges if bx > cx_m), default=float(staves[index]['x1']))
            m_left_chk = m_left
            if m_left == float(ends[index]):
                sys_id_b = staves[index]['system']
                sys_end_max = max((float(ends[j]) for j, stj in enumerate(staves) if stj['system'] == sys_id_b), default=m_left)
                m_left_chk = max(m_left, sys_end_max - 0.5 * space)
            if m_right - m_left >= 4.0 * space and not any(m_left_chk < float(h['cx']) < m_right for h in sh):
                empty_bar_solo = True
        if high > 1.05 * space and not empty_bar_solo:
            continue
        cands.append({
            'staff': index, 'x': (bx0 + bx1) / 2.0, 'cy': at, 'x0': bx0, 'x1': bx1, 'top': y, 'bottom': y + high,
            'middle': middle, 'is_block': True, 'hangs': hangs, 'sits': sits, 'sits_thick': sits_thick,
            'bwide': bwide, 'is_wide_hw': is_wide_hw, 'empty_bar_solo': empty_bar_solo,
            'block_length': _block_length(box, y, high, rows, hangs, sits, bwide),
            'has_swing': False, 'slim_swing': False,
        })

    scored: list[tuple[dict, int, float, np.ndarray]] = []
    sys_counts = {i: sum(1 for st in staves if st['system'] == staves[i]['system']) for i in range(len(staves))}
    if cands:
        pts = [(c['staff'], float(c['x']), float(c['cy'])) for c in cands]
        probs_all = classify.classify_points(layers, pts, sym_w)

    for cand, probs in (zip(cands, probs_all) if cands else ()):
        cand['sym_probs'] = probs
        cls_idx = int(np.argmax(probs))
        prob = float(probs[cls_idx])
        if cand['is_block']:
            if cand.get('empty_bar_solo'):
                # Wide handwritten whole-bar block rest (> 2.35 sp) standing alone in a completely empty bar
                # spans beyond SymNet's 3.5-space window; accept directly when notehead prob is near zero.
                if float(probs[0] + probs[1] + probs[2] + probs[3]) < 0.05:
                    scored.append((cand, 4, max(threshold, float(probs[4] + probs[5])), probs))
                continue
            if cls_idx not in (4, 5):
                continue
            p_block = float(probs[4] + probs[5])
            if not (cand['hangs'] or cand['sits']):
                if not (abs(cand['middle']) <= 1.85 and p_block >= 0.95
                        and cand.get('bwide', 0.0) >= 0.95 * space and cand.get('sits_thick')):
                    if p_block < min(threshold, 0.38):
                        continue
                    cand['needs_mate'] = True
            if (abs(cand['middle']) <= 1.85 and cand['hangs'] != cand['sits']
                    and abs(cand['middle'] - round(cand['middle'])) < 0.15):
                # Reject horizontal slurs/ties straddling an interior staff line rather than sitting above or hanging below it.
                st_rows_c = staves[cand['staff']]['rows']
                near_line_y = st_rows_c[2] + round(cand['middle']) * space
                if float(cand['top']) < near_line_y - 0.08 * space and float(cand['bottom']) > near_line_y + 0.08 * space:
                    continue
            if p_block >= threshold or cand.get('needs_mate'):
                if cand['hangs'] != cand['sits']:
                    cls_idx = 4 if cand['hangs'] else 5
                else:
                    cls_idx = 4 if cand['block_length'] == Fraction(4, 1) else 5
                prob = p_block
        if not cand['is_block']:
            hole_area = cand.get('hole_area', 0.0)
            if hole_area >= 0.09:
                # Allow curled sixteenth rests with closed loops only at very high SymNet confidence inside the staff.
                if cls_idx == 8 and prob >= 0.95 and abs(cand['middle']) <= 1.85:
                    scored.append((cand, cls_idx, prob, probs))
                continue
            if cls_idx in (7, 8) and abs(cand['middle']) > 1.85:
                continue
            if cls_idx == 6 and sys_counts[cand['staff']] == 1 and not cand.get('has_swing'):
                # On single-staff melody systems, require a quarter-rest zig-zag swing to reject ornament hooks and detached flags.
                continue
            if cls_idx not in (6, 7, 8):
                # Keep zig-zag quarter-rest candidates for cross-staff mate rescue when SymNet rules out noteheads.
                p_head = float(probs[0] + probs[1] + probs[2] + probs[3])
                if cand.get('slim_swing') and abs(cand['middle']) <= 0.45 and p_head < 0.20:
                    scored.append((cand, 6, float(probs[6]), probs))
                elif cand.get('zig_swing') and abs(cand['middle']) <= 0.90 and float(probs[6]) >= 0.14 and p_head < 0.32:
                    scored.append((cand, 6, float(probs[6]), probs))
                continue
        scored.append((cand, cls_idx, prob, probs))

    # Build system-level mate tables: high-confidence rests (existing + >= threshold) and mid-confidence candidates.
    high_anchors = list(existing)
    for cand, cls_idx, prob, _ in scored:
        if prob >= threshold and not cand.get('needs_mate'):
            kind, _ = _NEURAL_REST_MAP[cls_idx]
            high_anchors.append({'staff': cand['staff'], 'x': cand['x'], 'kind': kind})
    mid_anchors = [
        {'staff': cand['staff'], 'x': cand['x'], 'kind': _NEURAL_REST_MAP[cls_idx][0]}
        for cand, cls_idx, prob, _ in scored
        if prob >= min(threshold, 0.48) and not cand.get('needs_mate')
    ]

    def _has_mate(staff_idx: int, x_pos: float, kind: str, pool: list[dict], tol: float) -> bool:
        sys_id = staves[staff_idx]['system']
        return any(
            o['staff'] != staff_idx and staves[o['staff']]['system'] == sys_id
            and o['kind'] == kind and abs(o['x'] - x_pos) <= tol * space
            for o in pool
        )

    found: list[dict] = []
    for cand, cls_idx, prob, probs in scored:
        kind, length = _NEURAL_REST_MAP[cls_idx]
        if cand.get('needs_mate'):
            keep = prob >= min(threshold, 0.38) and _has_mate(cand['staff'], cand['x'], kind, high_anchors, 0.85)
        else:
            keep = prob >= threshold
            if not keep and cls_idx == 6 and cand.get('has_swing') and prob >= min(threshold, 0.56) and abs(cand['middle']) <= 0.35:
                # Accept centered slim zig-zag quarter rests above 0.56.
                keep = True
            if not keep and cls_idx == 6 and cand.get('has_swing') and prob >= min(threshold, 0.78) and abs(cand['middle']) <= 1.35:
                # Accept geometrically verified zigzag quarter rests inside the staff above 0.78.
                keep = True
            if not keep and prob >= min(threshold, 0.38):
                # Accept rests corroborated directly above or below a high-confidence mate rest on the same system.
                if _has_mate(cand['staff'], cand['x'], kind, high_anchors, 0.85):
                    keep = True
            if not keep and prob >= min(threshold, 0.48):
                # Accept mid-confidence rests corroborated by a same-kind mate candidate on the same system.
                if _has_mate(cand['staff'], cand['x'], kind, mid_anchors, 0.95):
                    keep = True
            if not keep and cls_idx == 6 and cand.get('slim_swing') and abs(cand['middle']) <= 0.45:
                # Rescue slim zig-zag quarter rests paired directly above or below a high-confidence mate quarter rest.
                p_head = float(probs[0] + probs[1] + probs[2] + probs[3])
                if p_head < 0.20 and _has_mate(cand['staff'], cand['x'], 'quarter', high_anchors, 0.85):
                    keep = True
            if not keep and cls_idx == 6 and cand.get('zig_swing') and abs(cand['middle']) <= 0.90 and float(probs[6]) >= 0.14:
                # Rescue barline-adjacent zig-zag quarter rests directly corroborated by a mate quarter rest.
                p_head = float(probs[0] + probs[1] + probs[2] + probs[3])
                if p_head < 0.32 and _has_mate(cand['staff'], cand['x'], 'quarter', high_anchors, 0.70):
                    keep = True
            if keep and cls_idx == 6 and cand.get('straight_stem'):
                if not _has_mate(cand['staff'], cand['x'], 'quarter', high_anchors, 0.95):
                    keep = False
            if keep and cls_idx == 6 and abs(cand['middle']) > 2.15:
                # Out-of-staff quarter rests (middle outside [-2.15, 2.15]) must be corroborated by a system mate.
                if not _has_mate(cand['staff'], cand['x'], 'quarter', high_anchors, 0.95):
                    keep = False
            if (keep and cls_idx == 6 and cand['middle'] <= -1.35 and not cand.get('has_swing')
                    and (float(cand['x1']) - float(cand['x0'])) <= 0.78 * space):
                # Narrow smooth breath-mark ticks (')') straddling the top staff line lack a quarter-rest zig-zag swing.
                if not _has_mate(cand['staff'], cand['x'], 'quarter', high_anchors, 0.95):
                    keep = False
        if not keep:
            continue
        # Prevent duplicate overlapping detections inside this neural batch.
        if any(r['staff'] == cand['staff']
               and cand['x0'] <= r['x1'] + 0.15 * space and cand['x1'] >= r['x0'] - 0.15 * space
               and cand['top'] <= r['bottom'] + 0.2 * space and cand['bottom'] >= r['top'] - 0.2 * space
               for r in found):
            continue
        entry = {
            'staff': cand['staff'], 'x': cand['x'], 'x0': cand['x0'], 'x1': cand['x1'],
            'top': cand['top'], 'bottom': cand['bottom'], 'middle': cand['middle'],
            'kind': kind, 'length': length, 'neural': True, 'prob': prob,
        }
        if cand['is_block']:
            entry['hangs'] = cand['hangs']
            entry['sits'] = cand['sits']
            if cand.get('empty_bar_solo'):
                entry['whole_bar'] = True
            if cand['hangs'] != cand['sits']:
                entry['length'] = cand['block_length']
        found.append(entry)

    # Dual-specialist handwritten rest rescue: score remaining isolated non-head candidates with symnet_hand
    # at ultra-high confidence (>= 0.94 quarter, >= 0.95 eighth/block) and near-zero head/noise probability.
    hand_w = classify.load_hand_weights() if (weights is None or weights is classify.load_weights()) else None
    if hand_w is not None and hand_w is not sym_w and cands:
        leftovers = [
            c for c in cands
            if not any(r['staff'] == c['staff']
                       and c['x0'] <= r['x1'] + 0.15 * space and c['x1'] >= r['x0'] - 0.15 * space
                       and c['top'] <= r['bottom'] + 0.2 * space and c['bottom'] >= r['top'] - 0.2 * space
                       for r in found)
        ]
        if leftovers:
            l_pts = [(c['staff'], float(c['x']), float(c['cy'])) for c in leftovers]
            l_probs = classify.classify_points(layers, l_pts, hand_w)
            for cand, pr_h in zip(leftovers, l_probs):
                p_head_h = float(pr_h[0] + pr_h[1] + pr_h[2] + pr_h[3])
                p_noise_h = float(pr_h[18]) if len(pr_h) > 18 else 0.0
                if cand['is_block'] and cand.get('is_wide_hw'):
                    p_blk = float(pr_h[4] + pr_h[5])
                    if p_blk >= 0.90 and p_head_h <= 0.08 and p_noise_h <= 0.05 and (cand['hangs'] or cand['sits']):
                        blen = cand['block_length'] if cand['hangs'] == cand['sits'] else (Fraction(4) if cand['hangs'] else Fraction(2))
                        entry_h = {
                            'staff': cand['staff'], 'x': cand['x'], 'x0': cand['x0'], 'x1': cand['x1'],
                            'top': cand['top'], 'bottom': cand['bottom'], 'middle': cand['middle'],
                            'kind': 'block', 'length': blen, 'hangs': cand['hangs'], 'sits': cand['sits'],
                            'neural': True, 'prob': p_blk,
                        }
                        if not any(
                            r['staff'] == cand['staff']
                            and cand['x0'] <= r['x1'] + 0.15 * space and cand['x1'] >= r['x0'] - 0.15 * space
                            and cand['top'] <= r['bottom'] + 0.2 * space and cand['bottom'] >= r['top'] - 0.2 * space
                            for r in found
                        ):
                            found.append(entry_h)
                    continue
                if p_head_h > 0.02 or p_noise_h > 0.02:
                    continue
                cls_h = int(np.argmax(pr_h))
                entry_h = None
                if cand['is_block']:
                    p_blk = float(pr_h[4] + pr_h[5])
                    if cls_h in (4, 5) and p_blk >= 0.95 and (cand['hangs'] or cand['sits']) \
                            and not (abs(cand['middle']) <= 1.85 and cand['hangs'] != cand['sits']
                                     and abs(cand['middle'] - round(cand['middle'])) < 0.15):
                        blen = cand['block_length'] if cand['hangs'] == cand['sits'] else (Fraction(4) if cand['hangs'] else Fraction(2))
                        entry_h = {
                            'staff': cand['staff'], 'x': cand['x'], 'x0': cand['x0'], 'x1': cand['x1'],
                            'top': cand['top'], 'bottom': cand['bottom'], 'middle': cand['middle'],
                            'kind': 'block', 'length': blen, 'hangs': cand['hangs'], 'sits': cand['sits'],
                            'neural': True, 'prob': p_blk,
                        }
                elif cand.get('hole_area', 0.0) < 0.09:
                    has_vh = any(
                        h['staff'] == cand['staff'] and abs(float(h['cx']) - float(cand['x'])) <= 0.65 * space
                        and 1.20 * space <= abs(float(h['cy']) - float(cand['cy'])) <= 3.50 * space
                        for h in heads
                    )
                    sp_sym = cand.get('sym_probs')
                    mid_ok = abs(cand['middle']) <= 1.35 or (
                        abs(cand['middle']) <= 2.15 and has_vh
                        and sp_sym is not None and float(sp_sym[6]) >= 0.50
                        and float(sp_sym[0] + sp_sym[1] + sp_sym[2] + sp_sym[3]) <= 0.05
                    )
                    if cls_h == 6 and float(pr_h[6]) >= 0.94 and mid_ok and not cand.get('straight_stem'):
                        if sys_counts[cand['staff']] > 1 or cand.get('has_swing') or has_vh:
                            entry_h = {
                                'staff': cand['staff'], 'x': cand['x'], 'x0': cand['x0'], 'x1': cand['x1'],
                                'top': cand['top'], 'bottom': cand['bottom'], 'middle': cand['middle'],
                                'kind': 'quarter', 'length': Fraction(1), 'neural': True, 'prob': float(pr_h[6]),
                            }
                    elif cls_h == 7 and float(pr_h[7]) >= 0.95 and abs(cand['middle']) <= 1.45:
                        entry_h = {
                            'staff': cand['staff'], 'x': cand['x'], 'x0': cand['x0'], 'x1': cand['x1'],
                            'top': cand['top'], 'bottom': cand['bottom'], 'middle': cand['middle'],
                            'kind': 'eighth', 'length': Fraction(1, 2), 'neural': True, 'prob': float(pr_h[7]),
                        }
                if entry_h is not None and not any(
                    r['staff'] == cand['staff']
                    and cand['x0'] <= r['x1'] + 0.15 * space and cand['x1'] >= r['x0'] - 0.15 * space
                    and cand['top'] <= r['bottom'] + 0.2 * space and cand['bottom'] >= r['top'] - 0.2 * space
                    for r in found
                ):
                    found.append(entry_h)

    return found


def system_mate_quarter_rests(layers: dict, ends: list[float], heads: list[dict], bars: dict[int, list[float]],
                              existing: list[dict], weights: dict | None = None) -> list[dict]:
    """System-mate quarter-rest rescue probe: catches barline-touching or out-of-staff quarter rests
    directly aligned with a verified quarter rest on another staff of the same system (including
    rests recovered by HandDetNet)."""
    sym_w = _symnet_weights(weights)
    if sym_w is None:
        return []
    from . import classify
    hand_w = classify.load_hand_weights() if (weights is None or weights is classify.load_weights()) else None
    staves = layers['staves']
    space = layers['space']
    bare = layers['bare'].astype(np.uint8)
    sys_counts = {i: sum(1 for st in staves if st['system'] == staves[i]['system']) for i in range(len(staves))}
    heads_by_staff: dict[int, list[dict]] = {i: [] for i in range(len(staves))}
    for h in heads:
        if 0 <= h['staff'] < len(staves):
            heads_by_staff[h['staff']].append(h)
    found: list[dict] = []
    all_quarter_anchors = [r for r in existing if r.get('kind') == 'quarter']
    if all_quarter_anchors:
        probe_meta: list[tuple[int, float, float, float, int, int, int, int, bool]] = []
        probe_pts: list[tuple[int, float, float]] = []
        bh, bw = bare.shape
        for si, staff in enumerate(staves):
            if sys_counts[si] < 2:
                continue
            sys_id = staff['system']
            rows = staff['rows']
            mate_xs = sorted({
                float(r['x']) for r in all_quarter_anchors
                if r['staff'] != si and staves[r['staff']]['system'] == sys_id
                and ends[si] + 0.3 * space < float(r['x']) < staff['x1'] - 0.3 * space
            })
            if not mate_xs:
                continue
            cur_rests = [r for r in existing if r['staff'] == si]
            sh = heads_by_staff[si]
            y_cands = (
                float(rows[2]),
                float(rows[4] + 1.15 * space),
                float(rows[4] + 1.50 * space),
                float(rows[0] - 1.15 * space),
                float(rows[0] - 1.50 * space),
                float(rows[0] - 1.90 * space),
                float(rows[0] - 2.35 * space),
                float(rows[0] - 2.80 * space),
            )
            for mx in mate_xs:
                if any(abs(float(r['x']) - mx) <= 0.85 * space for r in cur_rests):
                    continue
                for dx in (0.0, -0.35 * space, 0.35 * space, -0.70 * space, 0.70 * space):
                    px = mx + dx
                    if not (ends[si] + 0.25 * space < px < staff['x1'] - 0.25 * space):
                        continue
                    for py in y_cands:
                        # Do not collide vertically with a detected notehead at the same x-column.
                        if any(abs(float(h['cx']) - px) <= 0.65 * space and abs(float(h['cy']) - py) <= 1.20 * space
                               for h in sh):
                            continue
                        wx0 = max(0, int(round(px - 0.55 * space)))
                        wx1 = min(bw, int(round(px + 0.55 * space)) + 1)
                        wy0 = max(0, int(round(py - 1.40 * space)))
                        wy1 = min(bh, int(round(py + 1.40 * space)) + 1)
                        if wx1 <= wx0 or wy1 <= wy0:
                            continue
                        win = bare[wy0:wy1, wx0:wx1]
                        ink_px = int(win.sum())
                        if ink_px < int(0.32 * space * space):
                            continue
                        ys_ink, xs_ink = np.nonzero(win)
                        span_h = int(ys_ink.max() - ys_ink.min() + 1)
                        if span_h < int(1.15 * space):
                            continue
                        bx0, bx1 = wx0 + int(xs_ink.min()), wx0 + int(xs_ink.max()) + 1
                        by0, by1 = wy0 + int(ys_ink.min()), wy0 + int(ys_ink.max()) + 1
                        has_voice_head = any(
                            abs(float(h['cx']) - px) <= 0.65 * space and 1.20 * space < abs(float(h['cy']) - py) <= 2.60 * space
                            for h in sh
                        )
                        probe_pts.append((si, px, py))
                        probe_meta.append((si, mx, px, py, bx0, bx1, by0, by1, has_voice_head))
        if probe_pts:
            p_probs = classify.classify_points(layers, probe_pts, sym_w)
            p_probs_h = classify.classify_points(layers, probe_pts, hand_w) if hand_w is not None else p_probs
            best_by_slot: dict[tuple[int, float], tuple[float, tuple]] = {}
            for meta, pr, pr_h in zip(probe_meta, p_probs, p_probs_h):
                p_q_s = float(pr[6])
                p_q_h = float(pr_h[6])
                p_q = max(p_q_s, p_q_h)
                p_head_s = float(pr[0] + pr[1] + pr[2] + pr[3])
                p_head_h = float(pr_h[0] + pr_h[1] + pr_h[2] + pr_h[3])
                p_ns_h = float(pr_h[18]) if len(pr_h) > 18 else 0.0
                si_m, _, _, py_m, bx0_m, bx1_m, by0_m, by1_m, has_vh = meta
                rows_m = staves[si_m]['rows']
                bw_m, bh_m = bx1_m - bx0_m, by1_m - by0_m
                out_voice_ok = (
                    has_vh and abs(py_m - rows_m[2]) >= 2.8 * space
                    and 0.25 * space <= bw_m <= 0.85 * space
                    and 1.30 * space <= bh_m <= 2.50 * space
                    and p_q_s >= 0.45 and p_head_s < 0.03 and int(np.argmax(pr)) == 6
                )
                hand_mate_ok = (
                    p_q_h >= 0.92 and p_head_h <= 0.03 and p_ns_h <= 0.03
                    and p_head_s <= 0.12 and int(np.argmax(pr_h)) == 6
                    and 0.25 * space <= bw_m <= 1.25 * space
                    and 1.20 * space <= bh_m <= 3.00 * space
                )
                if (p_q_s >= 0.90 and p_head_s < 0.05 and int(np.argmax(pr)) == 6) or out_voice_ok or hand_mate_ok:
                    slot = (meta[0], meta[1])
                    if slot not in best_by_slot or p_q > best_by_slot[slot][0]:
                        best_by_slot[slot] = (p_q, meta)
            for (si, _), (p_q, (_, _, px, py, bx0, bx1, by0, by1, _)) in sorted(best_by_slot.items()):
                if any(r['staff'] == si and abs(float(r['x']) - px) <= 0.75 * space for r in found):
                    continue
                rows = staves[si]['rows']
                found.append({
                    'staff': si, 'x': (bx0 + bx1) / 2.0, 'x0': bx0, 'x1': bx1,
                    'top': by0, 'bottom': by1, 'middle': ((by0 + by1) / 2.0 - rows[2]) / space,
                    'kind': 'quarter', 'length': Fraction(1), 'neural': True, 'prob': p_q,
                })
    return found


def rest_above_ison(cols: list[list[dict]], rest: dict, space: float, beats: Fraction | None) -> bool:
    """Start the upper rest and the low ison together in a chant measure."""
    if (rest.get('kind') != 'quarter' or rest.get('length', 1) != 1 or len(cols) < 2
            or any(len(col) != 1 or col[0].get('rest') or col[0]['voice'] != 1 for col in cols)):
        return False
    low = cols[0][0]
    head = low.get('head') or {}
    if (not head.get('hollow') or head.get('dot') or low['place'] > -4.5
            or abs(rest['x'] - low['x']) > 0.48 * space or 'bottom' not in rest or 'cy' not in head
            or not 0.55 * space < head['cy'] - rest['bottom'] < 1.6 * space):
        return False
    # The rest can look like an up stem in the center of the hollow head.
    stems = head.get('stems', ())
    if stems and (len(stems) != 1 or stems[0]['direction'] != 'up' or 'top' not in rest
                  or abs(stems[0]['x'] - low['x']) > 0.37 * space
                  or abs(stems[0]['end'] - rest['top']) > 0.48 * space):
        return False
    melody = [col[0] for col in cols[1:]]
    if any(ev['place'] < low['place'] or not (ev.get('head') or {}).get('stems') for ev in melody):
        return False
    duration = 1 + sum(ev['length'] for ev in melody)
    if not 2 <= duration <= 4 or (beats is not None and duration != beats):
        return False
    low.update(voice=2, length=duration, stem_x=None)
    head.update(stems=[], tails={})
    cols[0].append(dict(x=rest['x'], place=0, voice=1, head={}, length=Fraction(1), stem_x=None, rest=True))
    return True
