"""Finds the brackets of triplets, and the notes that stand under them. No model is used.

Three notes that sound in the time of two stand under a bracket with a number: a flat stroke over or under the
notes, with a short hook at each end that points to them, and broken in the middle for the number. Each half of the
bracket is a free piece of ink of its own: a long thin arm with a hook at its outer end. Two such halves at one
height, with a small piece of ink in the break between them, are a bracket; a slur, a tie, the line after a
syllable and a hairpin have no hooks, and the bracket of a first ending has no break.

The number is not read: it is taken for a 3, the only one in the hymns so far. The notes between the hooks, on the
side the hooks point to, are each two thirds as long as they are drawn. Where two voices stand there, the bracket
belongs to the voice on its side: over the staff to the stems that go up, under it to the stems that go down.
"""
from __future__ import annotations

from fractions import Fraction

import cv2
import numpy as np

TRIPLETS = True
ARM = (1.0, 0.45, 0.35)        # the arm of a half bracket is at least this many staff spaces long, at most this thick,
#                                and its height changes by at most this much along it
HOOK = (0.3, 2.0, 0.4)         # the hook is from this to this many staff spaces high, and lies in this much of the outer end
BREAK = (0.4, 3.5)             # the break between the two arms is from this to this many staff spaces wide
LEVEL = 0.35                   # the two arms lie at one height, at most this many staff spaces apart
NUMBER = (0.6, 1.9)            # the number in the break is from this to this many staff spaces high
FAR = 6.0                      # a bracket lies at most this many staff spaces from the nearest end of its notes
REACH = 0.9                    # a note of the bracket stands at most this many staff spaces outside the hooks
MEND = 0.25                    # breaks of an arm up to this many staff spaces wide are closed for a second look (0: off)
TOGETHER = 0.6                 # the other voices of the system sing a triplet too when their notes stand in its columns, at most
#                                this many staff spaces off (0: off)
IN_WORDS = (0.3, 1.2, 4.0, 0.5, 0.2, 0.08)   # the hyphens of the words with a syllable between them and an l at each
#  outer end look like a bracket (Al-le-lu). A bracket whose row lies in a band of the words, or at most this many
#  staff spaces outside it, is a piece of the words when the words go on at both of its sides (in the rows up to this
#  many staff spaces over and under its row, the columns up to this many staff spaces beside each hook hold this
#  much ink or more, in squares of a staff space) and its arms are not whole: within this many staff spaces of its
#  row, this share or more of the columns between the hooks is bare beside the two widest gaps. The arms of a
#  bracket are two unbroken lines, and the number in the break between them leaves a gap at each of its sides
#  (at most 0.02 on the pages the limit was set on, 0.16 in the words). (None: off)
RATIO = Fraction(2, 3)         # a note of a triplet has this share of its drawn length


def _half(piece: np.ndarray, space: float) -> dict | None:
    """A free piece of ink as one half of a bracket: {'hook': 'left' | 'right', 'points': 'down' | 'up', 'row': the
    arm's row in the piece}, or None when it is something else."""
    high, wide = piece.shape
    if wide < ARM[0] * space or not HOOK[0] * space <= high <= HOOK[1] * space:
        return None
    top = piece.argmax(axis=0)
    bottom = high - 1 - piece[::-1].argmax(axis=0)
    thick = bottom - top + 1
    tall = np.flatnonzero(thick >= 0.7 * high)
    end = HOOK[2] * space
    if len(tall) == 0:
        return None
    if tall.max() <= end:
        side, arm = 'left', slice(int(end) + 1, wide)
    elif tall.min() >= wide - 1 - end:
        side, arm = 'right', slice(0, wide - 1 - int(end))
    else:
        return None
    flat = thick[arm] <= ARM[1] * space
    if len(flat) < 0.5 * ARM[0] * space or flat.mean() < 0.9:
        return None
    middle = ((top[arm] + bottom[arm]) / 2)[flat]
    if middle.max() - middle.min() > ARM[2] * space:
        return None
    row = float(np.median(middle))
    # The arm lies at one edge of the piece, and the hook goes from it to the other edge.
    if min(row, high - 1 - row) > max(ARM[1] * space, 0.3 * high):
        return None
    return {'hook': side, 'points': 'down' if row < high / 2 else 'up', 'row': row}


def brackets(layers: dict) -> list[dict]:
    """The brackets of a page: {'x0', 'x1' (the hooks), 'y' (the arm's row), 'points': 'down' when the hooks point
    down (the notes stand under the bracket) or 'up'} each."""
    if not TRIPLETS:
        return []
    space = layers['space']
    found = _brackets(layers['bare'], space)
    if MEND:
        # A faint print breaks an arm, or parts the arm from its hook: the breaks are closed, and the brackets that
        # show only then are added.
        size = max(3, int(round(MEND * space)) | 1)
        mended = cv2.morphologyEx(layers['bare'].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, size), np.uint8))
        for bracket in _brackets(mended, space):
            if not any(bracket['x0'] <= other['x1'] and other['x0'] <= bracket['x1'] and abs(bracket['y'] - other['y']) <= space
                       for other in found):
                found.append(bracket)
    return found


def _inclined(bare: np.ndarray, labels: np.ndarray, stats: np.ndarray, space: float) -> list[dict]:
    """Find a sloping triplet bracket when a slur touches its number or left hook."""
    found = []
    if space < 8:
        return found
    pad = round(0.28 * space)
    widths, heights = stats[1:, 2], stats[1:, 3]
    arms = ((1.8 * space < widths) & (widths < 5 * space)
            & (0.55 * space < heights) & (heights < 1.9 * space))
    for index in np.flatnonzero(arms) + 1:
        x, y, w, h, _ = map(int, stats[index])
        part = labels[y:y+h, x:x+w] == index
        if part[:, -pad:].sum(axis=0).max() < 0.45 * space:
            continue
        cols = np.arange(w)[pad:-pad]
        middle = (part.argmax(axis=0) + h - 1 - part[::-1].argmax(axis=0)) / 2
        slope, offset = np.polyfit(cols, middle[cols], 1)
        if (not 0.055 < slope < 0.24 or abs(middle[cols] - slope * cols - offset).max() > 0.1 * space
                or part[:, pad:-pad].sum(axis=0).max() > 0.32 * space
                or not 0.34 * space < h - offset - slope * w < 0.95 * space):
            continue
        for gap in range(round(space), round(1.85 * space)):
            left = x - w - gap
            row = round(y + offset + slope * (left - x))
            if left < pad or row < pad or row + 2 * pad > len(bare):
                continue
            # The opposite arm and hook can share ink with a slur.
            arm = np.arange(left, left + w - pad)
            ys = np.rint(y + offset + slope * (arm - x)).astype(int)
            if (ys[-1] + 2 >= len(bare) or bare[row:row+2*pad, left:left+3].any(axis=1).mean() < 0.80
                    or bare[ys[:, None] + np.arange(-2, 3), arm[:, None]].any(axis=1).mean() < 0.97):
                continue
            cx = x - gap // 2
            cy = round(y + offset - slope * gap / 2)
            if cy < 2 * pad or cy + 2 * pad > len(bare):
                continue
            number = bare[cy-2*pad:cy+2*pad, cx-pad:cx+pad]
            if number.any(axis=1).mean() < 0.70 or number.mean() < 0.15:
                continue
            found.append(dict(x0=left, x1=x+w-1, y=cy, points='down', inclined=True))
            break
    # Require the same bracket on another staff. A lyric dash can touch a letter.
    return [a for a in found if any(abs(a['y'] - b['y']) > 4 * space and abs(a['x0'] - b['x0']) < space
                                    and abs(a['x1'] - b['x1']) < space for b in found)]


def _brackets(bare: np.ndarray, space: float) -> list[dict]:
    """The brackets in one picture of the page's ink without its staff lines."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bare.astype(np.uint8), connectivity=8)
    halves, small = [], []
    for label in range(1, count):
        x, y, w, h, _ = (int(value) for value in stats[label])
        if NUMBER[0] * space <= h <= NUMBER[1] * space and w <= 1.6 * space:
            small.append((x, y, w, h))
        if w < ARM[0] * space or h > HOOK[1] * space:
            continue
        half = _half(labels[y:y + h, x:x + w] == label, space)
        if half:
            halves.append(dict(half, x0=x, x1=x + w - 1, y=y + half['row']))
    found = []
    for left in halves:
        if left['hook'] != 'left':
            continue
        for right in halves:
            if right['hook'] != 'right' or right['points'] != left['points']:
                continue
            gap = right['x0'] - left['x1']
            if not BREAK[0] * space <= gap <= BREAK[1] * space or abs(left['y'] - right['y']) > LEVEL * space:
                continue
            row = (left['y'] + right['y']) / 2
            # The number stands in the break, on the arms' row.
            if any(left['x1'] < x + w / 2 < right['x0'] and y - 0.5 * space <= row <= y + h + 0.5 * space
                   for x, y, w, h in small):
                found.append({'x0': left['x0'], 'x1': right['x1'], 'y': row, 'points': left['points']})
                break
    for bracket in _inclined(bare, labels, stats, space):
        if not any(abs(b['x0'] - bracket['x0']) < space and abs(b['y'] - bracket['y']) < space for b in found):
            found.append(bracket)
    return found


def mark_triplets(layers: dict, heads: list[dict]) -> list[dict]:
    """Gives each head under a bracket head['triplet']: the directions of its stems that the bracket holds ('' for a
    head without a stem). Returns the brackets, each with 'heads': how many heads it holds."""
    space = layers['space']
    found = [bracket for bracket in brackets(layers) if not _in_words(layers, bracket)]
    for bracket in found:
        down = bracket['points'] == 'down'
        near = []
        for head in heads:
            ends = [head['cy']] + [stem['end'] for stem in head['stems']]
            xs = [head['cx']] + [stem['x'] for stem in head['stems']]
            if not any(bracket['x0'] - REACH * space <= x <= bracket['x1'] + REACH * space for x in xs):
                continue
            apart = (min(ends) - bracket['y']) if down else (bracket['y'] - max(ends))
            if -0.5 * space <= apart <= FAR * space:
                near.append((apart, head))
        bracket['heads'] = 0
        if not near:
            continue
        staff = min(near, key=lambda item: item[0])[1]['staff']
        own = [head for _, head in near if head['staff'] == staff]
        if len(own) < 2:
            continue
        # A bracket separated from its candidate notes by an entire lyric text band belongs to the
        # inter-staff text/phrase area above/below the lyrics rather than across the words to that staff.
        words = layers.get('words') or []
        if words:
            if down:
                note_top = min(float(head['cy']) for head in own)
                if any(bracket['y'] + 0.2 * space <= band['top']
                       and band['bottom'] <= note_top - 0.2 * space
                       and band['x0'] <= bracket['x1'] and bracket['x0'] <= band['x1']
                       for band in words):
                    continue
            else:
                note_bot = max(float(head['cy']) for head in own)
                if any(note_bot + 0.2 * space <= band['top']
                       and band['bottom'] <= bracket['y'] - 0.2 * space
                       and band['x0'] <= bracket['x1'] and bracket['x0'] <= band['x1']
                       for band in words):
                    continue
        # Two voices stand there when at least two heads have a stem on the bracket's side, and one a stem on the other.
        side, other = ('up', 'down') if down else ('down', 'up')
        ways = [stem['direction'] for head in own for stem in head['stems']]
        two = ways.count(side) >= 2 and other in ways
        if two and bracket.get('inclined') and len(own) == 3:
            # A single descending melody can change stem direction at the middle staff line.
            a, b, c = sorted(own, key=lambda h: h['cx'])
            if (b['cx'] - a['cx'] > space and abs(b['cx'] - (a['cx'] + c['cx']) / 2) < 0.5 * space
                    and all(len(n['stems']) == 1 and not n.get('hollow') for n in own)):
                two = False
        for head in own:
            mine = [stem['direction'] for stem in head['stems']] or ['']
            if two:
                mine = [way for way in mine if way in (side, '')]
            if mine:
                head['triplet'] = sorted(set(head.get('triplet', [])) | set(mine))
                bracket['heads'] += 1
        if TOGETHER and bracket['heads'] >= 2:
            _together(layers, heads, bracket, [head for head in own if head.get('triplet')], space)
    found += _beamed_triplets(layers, heads)
    return found


def _is_digit_three(mask: np.ndarray, space: float) -> bool:
    """Checks whether a binary component has the shape and open-left strokes of a triplet numeral 3."""
    high, wide = mask.shape
    if not (0.80 * space <= high <= 2.1 * space and 0.50 * space <= wide <= 1.6 * space):
        return False
    if not (0.95 <= high / max(1, wide) <= 2.3):
        return False
    if not (0.22 <= float(mask.mean()) <= 0.74):
        return False
    # A numeral 3 has no enclosed holes, unlike 0, 6, 8, 9, or closed lyric letters.
    padded = np.pad((~mask).astype(np.uint8), 1, constant_values=1)
    count, _, stats, _ = cv2.connectedComponentsWithStats(padded, connectivity=4)
    hole_area = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)
                    if stats[i, cv2.CC_STAT_LEFT] > 0 and stats[i, cv2.CC_STAT_TOP] > 0
                    and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] < padded.shape[1]
                    and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] < padded.shape[0])
    if hole_area > 0.07 * space * space:
        return False
    # Check vertical and italic-sheared slices for three strokes (top arch, middle waist, bottom arch).
    best_three = 0
    ys = np.arange(high)
    for shear in (0.0, -0.12, -0.22, -0.32):
        three_cols = 0
        for col in range(int(0.25 * wide), int(0.80 * wide)):
            xs = np.clip(np.round(col + shear * (ys - high / 2)).astype(int), 0, wide - 1)
            line = mask[ys, xs]
            edges = np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0]))))
            runs = [b - a for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2]
            if len(runs) == 3:
                three_cols += 1
        if three_cols > best_three:
            best_three = three_cols
    if best_three < max(2, int(0.12 * wide)):
        return False
    left_mid = float(mask[int(0.25 * high):int(0.75 * high), :max(1, int(0.32 * wide))].mean())
    right_mid = float(mask[int(0.20 * high):int(0.80 * high), int(0.55 * wide):].mean())
    return right_mid >= left_mid + 0.12


def _beamed_triplets(layers: dict, heads: list[dict]) -> list[dict]:
    """Finds unbracketed beamed 3-note triplets marked by a numeral 3 outside the beam."""
    if not TRIPLETS:
        return []
    space, bare = layers['space'], layers['bare']
    words = layers.get('words') or []
    by_voice: dict[tuple[int, str], list[tuple[dict, dict]]] = {}
    for head in heads:
        for stem in head['stems']:
            by_voice.setdefault((head['staff'], stem['direction']), []).append((head, stem))
    found: list[dict] = []
    for (staff_idx, direction), items in by_voice.items():
        cols: list[list[tuple[dict, dict]]] = []
        for head, stem in sorted(items, key=lambda pair: pair[1]['x']):
            if cols and abs(stem['x'] - cols[-1][0][1]['x']) <= 0.35 * space:
                cols[-1].append((head, stem))
            else:
                cols.append([(head, stem)])
        up = direction == 'up'
        i = 0
        while i + 2 < len(cols):
            c0, c1, c2 = cols[i], cols[i + 1], cols[i + 2]
            b0_r = any(m.get('beam') and m.get('right') for _, st in c0 for m in (st.get('marks') or []))
            b0_l = any(m.get('beam') and not m.get('right') for _, st in c0 for m in (st.get('marks') or []))
            b2_l = any(m.get('beam') and not m.get('right') for _, st in c2 for m in (st.get('marks') or []))
            b2_r = any(m.get('beam') and m.get('right') for _, st in c2 for m in (st.get('marks') or []))
            if not (b0_r and b2_l and not b0_l and not b2_r):
                i += 1
                continue
            x0, x1, x2 = float(c0[0][1]['x']), float(c1[0][1]['x']), float(c2[0][1]['x'])
            dx1, dx2 = x1 - x0, x2 - x1
            if not (0.8 * space <= dx1 <= 6.0 * space and 0.8 * space <= dx2 <= 6.0 * space and 0.6 <= dx1 / dx2 <= 1.65):
                i += 1
                continue
            # Use beam mark rows so a touching numeral 3 does not shift the beam line estimate.
            def _beam_row(col: list[tuple[dict, dict]]) -> float:
                rows = [m['row'] for _, st in col for m in (st.get('marks') or []) if m.get('beam')]
                if rows:
                    return float(np.median(rows))
                return float(min(st['end'] for _, st in col) if up else max(st['end'] for _, st in col))

            e0, e2 = _beam_row(c0), _beam_row(c2)
            beam_y1 = e0 + (e2 - e0) * (x1 - x0) / max(1.0, x2 - x0)
            # Confirm the middle column reaches the beam line.
            mid_end = float(min(st['end'] for _, st in c1) if up else max(st['end'] for _, st in c1))
            if (up and mid_end > beam_y1 + 0.6 * space) or (not up and mid_end < beam_y1 - 0.6 * space):
                i += 1
                continue
            bx0 = max(0, int(x1 - 1.4 * space))
            bx1 = min(bare.shape[1], int(x1 + 1.4 * space) + 1)
            if up:
                by0, by1 = max(0, int(beam_y1 - 2.6 * space)), max(0, int(beam_y1 - 0.1 * space))
            else:
                by0, by1 = min(bare.shape[0], int(beam_y1 + 0.1 * space)), min(bare.shape[0], int(beam_y1 + 2.6 * space))
            if by1 <= by0 or bx1 <= bx0:
                i += 1
                continue
            win = bare[by0:by1, bx0:bx1].copy()
            for lx in range(bx0, bx1):
                ly = e0 + (e2 - e0) * (lx - x0) / max(1.0, x2 - x0)
                r0, r1 = max(0, int(ly - 0.48 * space) - by0), min(win.shape[0], int(ly + 0.48 * space) + 1 - by0)
                if r1 > r0:
                    win[r0:r1, lx - bx0] = 0
            ncc, labels, stats, _ = cv2.connectedComponentsWithStats(win.astype(np.uint8), connectivity=8)
            digit_box = None
            for lab in range(1, ncc):
                cx, cy, cw, ch, _ = (int(v) for v in stats[lab])
                if not _is_digit_three(labels[cy:cy + ch, cx:cx + cw] == lab, space):
                    continue
                rx, ry = bx0 + cx + cw / 2, by0 + cy + ch / 2
                if any(band['top'] - 0.3 * space <= ry <= band['bottom'] + 0.3 * space
                       and band['x0'] <= rx <= band['x1'] for band in words):
                    continue
                digit_box = (bx0 + cx, by0 + cy, cw, ch)
                break
            if digit_box is None:
                # Fallback for handwritten `- 3 -` under/over a 3-note beamed group: wide/slanted digit `3`
                # flanked on both sides by short horizontal/slanted dash strokes between x0 and x2.
                fx0 = max(0, int(x0 - 0.8 * space))
                fx1 = min(bare.shape[1], int(x2 + 0.8 * space) + 1)
                if fx1 > fx0 and by1 > by0:
                    fwin = bare[by0:by1, fx0:fx1].copy()
                    for lx in range(fx0, fx1):
                        ly = e0 + (e2 - e0) * (lx - x0) / max(1.0, x2 - x0)
                        r0, r1 = max(0, int(ly - 0.35 * space) - by0), min(fwin.shape[0], int(ly + 0.35 * space) + 1 - by0)
                        if r1 > r0:
                            fwin[r0:r1, lx - fx0] = 0
                    fncc, flab, fstat, _ = cv2.connectedComponentsWithStats(fwin.astype(np.uint8), connectivity=8)
                    dashes: list[tuple[float, float, float, float]] = []
                    cands3: list[tuple[int, int, int, int, float, float]] = []
                    for lab in range(1, fncc):
                        cx, cy, cw, ch, ca = (int(v) for v in fstat[lab])
                        if cw >= 1.0 * space and ch <= 0.90 * space and cw >= 1.8 * max(1, ch) and ca >= 0.25 * cw * ch:
                            dashes.append((fx0 + cx, fx0 + cx + cw, by0 + cy + ch / 2.0, float(cw)))
                        elif 0.75 * space <= ch <= 1.85 * space and 0.55 * space <= cw <= 1.95 * space and 0.55 <= ch / max(1, cw) <= 2.3:
                            m3 = (flab[cy:cy + ch, cx:cx + cw] == lab)
                            if 0.25 <= float(m3.mean()) <= 0.68:
                                # No enclosed holes (excludes 0, 6, 8, 9, o, a, e)
                                pad3 = np.pad((~m3).astype(np.uint8), 1, constant_values=1)
                                hcnt, _, hst, _ = cv2.connectedComponentsWithStats(pad3, connectivity=4)
                                h_area = sum(int(hst[j, cv2.CC_STAT_AREA]) for j in range(1, hcnt)
                                             if hst[j, cv2.CC_STAT_LEFT] > 0 and hst[j, cv2.CC_STAT_TOP] > 0
                                             and hst[j, cv2.CC_STAT_LEFT] + hst[j, cv2.CC_STAT_WIDTH] < pad3.shape[1]
                                             and hst[j, cv2.CC_STAT_TOP] + hst[j, cv2.CC_STAT_HEIGHT] < pad3.shape[0])
                                if h_area <= 0.04 * space * space:
                                    mx = fx0 + cx + cw / 2.0
                                    my = by0 + cy + ch / 2.0
                                    if abs(mx - x1) <= 1.4 * space:
                                        cands3.append((fx0 + cx, by0 + cy, cw, ch, mx, my))
                    for d_x, d_y, d_w, d_h, mx, my in cands3:
                        has_l = any(dx1 <= d_x + 0.15 * space and d_x - dx1 <= 1.6 * space
                                    and abs(dy - my) <= 0.90 * space for _, dx1, dy, _ in dashes)
                        has_r = any(dx0 >= d_x + d_w - 0.15 * space and dx0 - (d_x + d_w) <= 1.6 * space
                                    and abs(dy - my) <= 0.90 * space for dx0, _, dy, _ in dashes)
                        if has_l and has_r:
                            digit_box = (d_x, d_y, d_w, d_h)
                            break
            if digit_box is None:
                i += 1
                continue
            group_heads = [head for col in (c0, c1, c2) for head, _ in col]
            for head in group_heads:
                head['triplet'] = sorted(set(head.get('triplet', [])) | {direction})
            # Repair the middle stem tail count when a touching numeral 3 extended the stem past a single beam.
            t0 = max(((h.get('tails') or {}).get(direction, 0) for h, _ in c0), default=0)
            t2 = max(((h.get('tails') or {}).get(direction, 0) for h, _ in c2), default=0)
            protrudes = (up and mid_end < beam_y1 - 0.5 * space) or (not up and mid_end > beam_y1 + 0.5 * space)
            if t0 == 1 and t2 == 1 and protrudes:
                for head, _ in c1:
                    if head.get('tails') is not None:
                        head['tails'][direction] = 1
            bracket = {'x0': float(x0), 'x1': float(x2), 'y': float(digit_box[1] + digit_box[3] / 2),
                       'points': 'down' if up else 'up', 'heads': len(group_heads), 'beamed': True}
            if TOGETHER and bracket['heads'] >= 2:
                _together(layers, heads, bracket, group_heads, space)
            found.append(bracket)
            i += 3
    return found


def _in_words(layers: dict, bracket: dict) -> bool:
    """Whether a bracket is a piece of the words by IN_WORDS."""
    if not IN_WORDS or not layers.get('words'):
        return False
    near, rows, reach, least, row, whole = IN_WORDS
    space, bare = layers['space'], layers['bare']
    if not any(band['top'] - near * space <= bracket['y'] <= band['bottom'] + near * space
               and band['x0'] <= bracket['x0'] and bracket['x1'] <= band['x1'] for band in layers['words']):
        return False
    top, bottom = max(0, int(bracket['y'] - rows * space)), int(bracket['y'] + rows * space)
    left = bare[top:bottom, max(0, int(bracket['x0'] - reach * space)):max(0, int(bracket['x0']) - 2)]
    right = bare[top:bottom, int(bracket['x1']) + 3:int(bracket['x1'] + reach * space)]
    if min(left.sum(), right.sum()) < least * space * space:
        return False
    arms = bare[max(0, int(bracket['y'] - row * space)):int(bracket['y'] + row * space) + 1, int(bracket['x0']):int(bracket['x1']) + 1]
    inked = arms.any(axis=0)
    edges = np.flatnonzero(np.diff(np.concatenate(([1], inked.astype(np.int8), [1]))))
    gaps = sorted(edges[1::2] - edges[::2])
    beside = len(inked) - int(sum(gaps[-2:]))
    return beside > 0 and int(sum(gaps[:-2])) >= whole * beside


def _together(layers: dict, heads: list[dict], bracket: dict, own: list[dict], space: float) -> None:
    """Notes that sound together agree: a choir sings a triplet in all its voices, and the page draws one bracket,
    over the top staff or under the bottom one. A voice of the same system whose notes stand in the columns of the
    bracket's notes, one in each column and no other between the hooks, sings the triplet too."""
    staves = layers['staves']
    system = staves[own[0]['staff']]['system']
    columns = []
    for head in sorted(own, key=lambda head: head['cx']):
        if not columns or head['cx'] - columns[-1] > 0.8 * space:
            columns.append(head['cx'])
    if len(columns) < 2:
        return
    inside = [head for head in heads if staves[head['staff']]['system'] == system
              and bracket['x0'] - REACH * space <= head['cx'] <= bracket['x1'] + REACH * space]
    voices: dict[tuple, list[dict]] = {}
    for head in inside:
        for way in [stem['direction'] for stem in head['stems']] or ['']:
            voices.setdefault((head['staff'], way), []).append(head)
    for (staff, way), group in voices.items():
        at = [min(range(len(columns)), key=lambda number: abs(columns[number] - head['cx'])) for head in group]
        if any(abs(columns[number] - head['cx']) > TOGETHER * space for number, head in zip(at, group)):
            continue
        if set(at) != set(range(len(columns))):
            continue
        for head in group:
            head['triplet'] = sorted(set(head.get('triplet', [])) | {way})
