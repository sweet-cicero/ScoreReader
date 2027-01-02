"""Finds the time signatures of a staff, so that their numbers are not read as notes or as sharps. No model is used.

A time signature is two numbers, one over the other. The upper number fills the staff from the top line to the
middle line, and the lower number fills it from the middle line to the bottom line. No note does that: a head is one
staff space high, and the stem of a note leaves the staff, or it has a head on one half of the staff only.

The shape alone is not sure in the middle of a staff (a rest, or a note with a flag in a poor copy, can fill both
halves): there the music must agree. The staves of a system change the time at one place, and the new time stands
right after a bar line.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

TIME_EDGE = 0.2          # a number begins and ends at most this far from the top, middle or bottom line, in staff spaces
TIME_LOOSE = (0.3, 0.5)  # or at most as far as the first number (a print whose numbers stand a little short of the lines,
#                          or over them), where no numbers are found by TIME_EDGE in the same columns. The signs of a key
#                          fill the two halves of a staff within the wider limit too (two flats of a bass staff, a heavy
#                          sharp): at the start of a staff such numbers stand after the key signature, at most the second
#                          number of staff spaces before its end. After the start of the notes they are numbers as the
#                          others are: there the staves of a system must agree, or a bar line stands before them.
#                          Of the 23 such signs at the starts of LitChoir's staves, each looked at, the 7 that are signs
#                          of a key begin 1.2 staff spaces or more before the key's end, and the 16 time signatures 0.17
#                          or more after it. Where the key signature is not known yet (the first look at a start, which
#                          reaches 13 staff spaces past the clef), such numbers do not count: a note with a flag passed
#                          there (None: off)
TIME_WIDE = (0.6, 2.2)   # each number is this wide, in staff spaces
TIME_WIDER = 1.0         # and one of the two is at least this wide (a quarter rest fills the staff too, but it is slim)
TIME_HIGH = 1.4          # each number is at least this high
TIME_INK = 0.2           # the ink of a number fills at least this share of its box
TIME_OVER = 0.6          # the two numbers stand one over the other: this share of the narrower one
TIME_BAR = 0.97          # no column of the numbers is ink along this share of the staff's height: that is a bar line
TIME_WAIST = (0.3, 0.45) # the ink within this many staff spaces of the middle line is at least this wide, or there is none
TIME_PAIR = 1.5          # the staves of a system change the time at one place: at most this far apart, in staff spaces
TIME_AFTER = 3.0         # in a system of one staff, a bar line stands at most this far before the numbers
TIME_MATE = True         # the staves of a system change the time at one place, after a bar line. Where one staff shows
#                          the numbers by every measure, with a bar line at most TIME_AFTER before them, the ink of
#                          another staff of the system that stands in the same columns after its bar line, and fills
#                          the two halves of the staff as two numbers do, is the same signature: it missed a limit of
#                          the checks for a bar line, a head and a stem by a pixel (two numbers that touch and are a
#                          hair narrower than TIME_STACK asks). Alone such ink is no signature (False: off)
TIME_HEAD = (0.7, 0.05)  # and no ink is as thick as this in every direction, in staff spaces, over more than this
#                          share of a square staff space: that is the head of a note (a bold number has small such spots)
TIME_STACK = (1.25, 1.9, 1.1, 0.85, 0.08, 0.25, 0.85, 0.45)   # two numbers that touch, or bold numbers, fail the checks
#  for a bar line and for a head. They are numbers all the same when the two are this wide together (least, most),
#  each is this wide or more, the columns that are ink along this share of the staff's height or more (the stem of a
#  4 over the stem of a 4, or two numbers that meet) all lie between two shares of the width (from this for numbers
#  that fill the staff from top to bottom, from this for other numbers; to this), and this share or more of the
#  inked columns is ink along a part of the staff only. A bar line and a closing bar are full columns at the edges
#  with little beside them; the stem of a note stands at the edge of its head and is shorter than the staff. One
#  engraving sets the stem of its 4 at 0.83 of the width of two touching numbers. (None: off)
TIME_LINES = True        # numbers are also found in the ink without the staff lines that the ink alone shows, where no
#                          other sign stands. The layer of the lines keeps a line where closed paper touches it (the
#                          inside of a head), and a heavy print that sets its time signature close after the key closes
#                          paper between the last sign of the key, the first number and two staff lines: the lines then
#                          join the numbers to the key, and the numbers were read as whole notes. That ink is a second
#                          look only: numbers that touch each other along the middle line fall apart in it. On LitChoir's
#                          pages it finds 21 signatures on 12 pages, each looked at: 20 true ones, at the start of a staff
#                          and after a bar line, in print and by hand, and the flat of a key that the reader does not read
#                          on its page (it takes no note); none on the fresh set (False: off)
TIME_BLACK = True        # in the middle of a staff, numbers are also found in the ink without the lines kept to the
#                          page's black ink (layers.BLACK), where no other sign stands: a hairline of the scan, grey, that
#                          runs through the numbers from over the staff to far under it joins them into one piece that
#                          ends nowhere near a line, and the numbers were read as heads with the hairline as their stem
#                          (non-liturgical-jesus-prayer pg0647). The numbers so found pass mid_signs as any others: in a
#                          system of two staves or more, beside numbers of another staff. A census at the reader's own
#                          step on every page of LitChoir and of the fresh set, each looked at: 10 signatures that only
#                          this ink finds, all on LitChoir's pages; one is kept, the 4/4 of pg0647, whose mate over it had
#                          been found and refused for want of it. The 9 others are refused there: no other staff of
#                          their system shows numbers in their columns (two heads one over the other with their stem, the
#                          flag of an eighth, stems and slurs of thick copies, and a 4/4 at the start of a staff). The
#                          3/2 of pg0648 is not found: the 3 of the staff over it is worn into specks (False: off)
COMMON = True            # the sign of common time (C) at the start of a staff is found too (False: only numbers)
COMMON_HIGH = (1.5, 2.7) # the C is this high, in staff spaces
COMMON_WIDE = (0.35, 2.3)    # and this wide (a hand copy draws a thin bow, and the staff lines take its two ends)
COMMON_OFF = 0.6         # its middle stands at most this far from the middle line
COMMON_INK = 0.5         # its ink fills at most this share of its box
COMMON_WHOLE = 0.8       # the bow has ink in this share of its rows
COMMON_END = 0.2         # the two ends of the bow: this share of its height each
COMMON_BOW = (-0.05, 0.1)    # each end begins at least this far right of the middle of the bow, and one of them this far
COMMON_BLOT = 0.5        # the thickest spot of the bow is under this, in staff spaces: a thicker one is the head of a note
#                          with its stem down (on the wide test the signs have 0.27 to 0.46, such a note 0.54 and more)
COMMON_THICK = 0.65      # the stroke in the middle of the bow is at most this thick, and nothing stands right of it


def _free(layers: dict) -> np.ndarray:
    """The ink without the staff lines (and without the filling of the holes)."""
    if 'unfilled' not in layers:
        layers['unfilled'] = layers['ink'] & (1 - layers['lines'])
    return layers['unfilled']


def _number_ink(layers: dict) -> np.ndarray:
    """The ink without the staff lines that the ink alone shows (TIME_LINES)."""
    if 'number_ink' not in layers:
        from .layers import staff_lines
        layers['number_ink'] = layers['ink'] & (1 - staff_lines(layers['ink'], layers['staves']))
    return layers['number_ink']


def _black_ink(layers: dict) -> np.ndarray:
    """The ink without the lines of the layers, kept to the page's black ink (TIME_BLACK)."""
    if 'black_free' not in layers:
        layers['black_free'] = _free(layers) & layers['black']
    return layers['black_free']


def _stacked(columns: np.ndarray, wides: list[int], space: float, crosses: bool) -> bool:
    """Whether the ink of two halves is two numbers one over the other by TIME_STACK. `columns` holds the share of ink
    of each column between the top and the bottom line, `wides` the width of each half, and `crosses` says that a
    column is ink along the whole staff."""
    if not TIME_STACK:
        return False
    least, most, each, long, from_cross, from_other, to, part = TIME_STACK
    if not least * space <= len(columns) <= most * space or min(wides) < each * space:
        return False
    full = np.nonzero(columns >= long)[0]
    inked = columns > 0.05
    if not len(full) or ((columns >= 0.15) & (columns <= long)).sum() < part * inked.sum():
        return False
    return (from_cross if crosses else from_other) <= full.min() / len(columns) and full.max() / len(columns) <= to


def time_signs(layers: dict, staff: dict, first: float | None = None, last: float | None = None, weak: bool = False,
               black: bool = False) -> list[dict]:
    """The time signatures of a staff between the columns first and last (the whole staff when they are not given):
    each {'x0', 'x1'}. The numbers that pass only by the wider limit of TIME_LOOSE are marked ('loose': True). With
    `weak`, also the ink that fills the two halves of the staff as two numbers do and fails a check for a bar line,
    a head or a stem ('weak': True): see TIME_MATE. Numbers that are found only in the ink without the lines that the
    ink alone shows (TIME_LINES) come after all others, where no other sign stands, and with `black` after them the
    numbers that are found only in the page's black ink (TIME_BLACK)."""
    found = _signs_in(layers, staff, first, last, weak, False)
    if TIME_LINES:
        found += [sign for sign in _signs_in(layers, staff, first, last, False, True) if _apart(sign, found)]
        found.sort(key=lambda sign: sign['x0'])
    if black and TIME_BLACK and layers.get('black') is not None:
        found += [sign for sign in _signs_in(layers, staff, first, last, False, 'black') if _apart(sign, found)]
        found.sort(key=lambda sign: sign['x0'])
    return found


def _apart(sign: dict, others: list[dict]) -> bool:
    return not any(sign['x0'] <= other['x1'] and other['x0'] <= sign['x1'] for other in others)


def _signs_in(layers: dict, staff: dict, first: float | None, last: float | None, weak: bool, alone: bool | str) -> list[dict]:
    """The time signatures of time_signs() in one ink: the ink without the lines of the layers, or (`alone`) without
    the lines that the ink alone shows, or (`alone` is 'black') the first kept to the page's black ink."""
    found = _time_signs(layers, staff, first, last, weak, TIME_EDGE, alone)
    if TIME_LOOSE:
        wider = [dict(sign, loose=True) for sign in _time_signs(layers, staff, first, last, weak, TIME_LOOSE[0], alone)]
        # Numbers that pass every check come before ink that fails one, and the closer limit before the wider one.
        sure = [sign for sign in found if not sign.get('weak')]
        sure += [sign for sign in wider if not sign.get('weak') and _apart(sign, sure)]
        for sign in [sign for sign in found + wider if sign.get('weak')]:
            if _apart(sign, sure):
                sure.append(sign)
        found = sorted(sure, key=lambda sign: sign['x0'])
    return found


def _time_signs(layers: dict, staff: dict, first: float | None, last: float | None, weak: bool, limit: float,
                alone: bool | str = False) -> list[dict]:
    """The time signatures of time_signs() whose numbers begin and end at most `limit` staff spaces from their lines,
    in the ink without the lines of the layers or (`alone`) without the lines that the ink alone shows (or, where
    `alone` is 'black', the first kept to the page's black ink)."""
    free = _black_ink(layers) if alone == 'black' else _number_ink(layers) if alone else _free(layers)
    height, width = free.shape
    space, rows = staff['space'], staff['rows']
    top, middle, bottom = rows[0], rows[2], rows[4]
    edge = limit * space
    y0, y1 = max(0, int(top - 1.5 * space)), min(height, int(bottom + 1.5 * space) + 1)
    x0 = max(0, int(staff['x0'] if first is None else first))
    x1 = min(width, int(staff['x1'] if last is None else last) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    # The staff lines were taken away: a mark is joined again over the rows of the lines.
    region = cv2.morphologyEx(np.ascontiguousarray(free[y0:y1, x0:x1]), cv2.MORPH_CLOSE,
                              np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    parts = []
    for label in range(1, count):
        x, y, wide, high, _ = stats[label]
        begin, end = y0 + y, y0 + y + high - 1
        if wide > TIME_WIDE[1] * space:
            continue
        if weak:
            upper = abs(begin - top) <= edge and middle - edge <= end <= bottom + edge
            lower = abs(end - bottom) <= edge and top - edge <= begin <= bottom - 0.8 * space
        else:
            upper = abs(begin - top) <= edge and (abs(end - middle) <= edge or abs(end - bottom) <= edge)
            lower = abs(end - bottom) <= edge and abs(begin - middle) <= edge
        if upper or lower:
            parts.append((int(x), int(x + wide - 1), label))
    parts.sort()
    groups = []
    for part in parts:
        if groups and part[0] <= groups[-1][1] + 0.4 * space:
            groups[-1][1] = max(groups[-1][1], part[1])
            groups[-1][2].append(part[2])
        else:
            groups.append([part[0], part[1], [part[2]]])
    found = []
    split = int(round(middle - y0))
    for begin, end, own in groups:
        if not TIME_WIDE[0] * space <= end - begin + 1 <= TIME_WIDE[1] * space:
            continue
        # In mid-staff scans (weak=True, system-verified), include in-staff digit fragments broken by staff lines.
        extra = [label for label in range(1, count)
                 if weak and label not in own
                 and stats[label][3] >= 0.4 * space and stats[label][4] >= 0.08 * space * space
                 and begin <= stats[label][0] and stats[label][0] + stats[label][2] - 1 <= end
                 and top - edge <= y0 + stats[label][1]
                 and y0 + stats[label][1] + stats[label][3] - 1 <= bottom + edge]
        mask = np.isin(labels[:, begin:end + 1], own + extra)
        boxes = []
        for half in (mask[:split], mask[split:]):
            ys, xs = np.nonzero(half)
            if not len(ys):
                break
            wide, high = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if wide < TIME_WIDE[0] * space or high < TIME_HIGH * space or len(ys) < TIME_INK * wide * high:
                break
            boxes.append((int(xs.min()), int(xs.max())))
        if len(boxes) < 2:
            continue
        shared = min(boxes[0][1], boxes[1][1]) - max(boxes[0][0], boxes[1][0]) + 1
        if shared < TIME_OVER * min(boxes[0][1] - boxes[0][0] + 1, boxes[1][1] - boxes[1][0] + 1):
            continue
        if max(box[1] - box[0] + 1 for box in boxes) < TIME_WIDER * space:
            continue
        # A bar line, a double bar or the line that opens a system crosses the whole staff.
        inside = mask[max(0, int(top - y0)):int(bottom - y0) + 1]
        columns = inside.mean(axis=0)
        crosses = bool((columns >= TIME_BAR).any())
        stacked = _stacked(columns, [box[1] - box[0] + 1 for box in boxes], space, crosses)
        refused = crosses and not stacked
        # A note with a flag fills both halves too (its head in one, its flag in the other): a head is a thick blot.
        size = max(3, int(round(TIME_HEAD[0] * space)))
        thick = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        if thick.sum() > TIME_HEAD[1] * space * space and not stacked:
            refused = True
        # The stem of a note crosses the middle line as one thin stroke. Two numbers meet there with more ink, or
        # they do not meet.
        waist = mask[max(0, split - int(TIME_WAIST[0] * space)):split + int(TIME_WAIST[0] * space) + 1].any(axis=0).sum()
        if 0 < waist < TIME_WAIST[1] * space and not (crosses and stacked):
            refused = True
        if refused and not weak:
            continue
        found.append(dict({'x0': float(x0 + begin), 'x1': float(x0 + end)}, **({'weak': True} if refused else {})))
    return found


def common_signs(layers: dict, staff: dict, first: float, last: float) -> list[dict]:
    """The signs of common time (a C) of a staff between the columns first and last: each {'x0', 'x1', 'common'}.

    The C is an open bow about two staff spaces high around the middle line: one thin stroke at its left that an
    end turns to the right, and nothing in its middle or at its right. A note head is one space high, the stroke
    of a flat and of a natural is straight, and a flat has its bowl beside the stroke. (The sign of cut time, a C
    with an upright stroke through it, is not looked for: on the copies of the wide test nearly every find was a
    note.)"""
    free = _free(layers)
    height, width = free.shape
    space, rows = staff['space'], staff['rows']
    middle = rows[2]
    y0, y1 = max(0, int(rows[0] - 1.5 * space)), min(height, int(rows[4] + 1.5 * space) + 1)
    x0, x1 = max(0, int(first)), min(width, int(last) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    region = cv2.morphologyEx(np.ascontiguousarray(free[y0:y1, x0:x1]), cv2.MORPH_CLOSE,
                              np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    found = []
    for label in range(1, count):
        x, y, bw, bh, _ = stats[label]
        if not COMMON_HIGH[0] * space <= bh <= COMMON_HIGH[1] * space or not COMMON_WIDE[0] * space <= bw <= COMMON_WIDE[1] * space:
            continue
        if abs(y0 + y + bh / 2 - middle) > COMMON_OFF * space:
            continue
        # Reject a narrow right-side arc sitting directly right of a taller cut-time slash.
        if bw < 0.65 * space and any(
                other != label
                and 2.6 * space <= stats[other][3] <= 3.4 * space
                and abs(y0 + stats[other][1] + stats[other][3] / 2 - middle) <= COMMON_OFF * space
                and stats[other][0] < x
                and -0.2 * space <= x - (stats[other][0] + stats[other][2]) <= 0.6 * space
                for other in range(1, count)):
            continue
        box = labels[y:y + bh, x:x + bw] == label
        if box.mean() > COMMON_INK:
            continue
        # The bow: its left edge stands furthest left in the middle, and an end turns to the right (the staff lines
        # often take the other end of a thin bow).
        inked = box.any(axis=1)
        if inked.mean() < COMMON_WHOLE:
            continue
        left = np.where(inked, box.argmax(axis=1), bw).astype(float)
        end = max(1, int(round(COMMON_END * bh)))
        heart = left[end:bh - end][inked[end:bh - end]]
        if not len(heart) or not inked[:end].any() or not inked[bh - end:].any():
            continue
        inner = float(np.percentile(heart, 20))
        top, bottom = left[:end][inked[:end]].min() - inner, left[bh - end:][inked[bh - end:]].min() - inner
        if min(top, bottom) < COMMON_BOW[0] * space or max(top, bottom) < COMMON_BOW[1] * space:
            continue
        # The middle rows hold one thin stroke at the left, and nothing right of it.
        quarter = max(1, bh // 4)
        reach = int(inner + COMMON_THICK * space)
        if box[quarter:bh - quarter, reach:].any(axis=1).mean() > 0.15:
            continue
        # A note with its stem down is a stroke with a turn at its top too: its head is a thick blot.
        if 2 * cv2.distanceTransform(np.pad(box.astype(np.uint8), 2), cv2.DIST_L2, 5).max() >= COMMON_BLOT * space:
            continue
        # Reject narrow quarter rests on interior systems mistaken for a common-time C.
        if bw < 0.65 * space:
            if bw < 0.50 * space and staff.get('system', 0) > 0:
                continue
            from . import classify, headnet
            sym_w = classify.load_weights() if headnet.weights() is not None else None
            if sym_w is not None:
                s_idx = next((i for i, st in enumerate(layers['staves']) if st is staff), None)
                if s_idx is not None:
                    pr = classify.classify_points(layers, [(s_idx, float(x0 + x + bw / 2.0), float(y0 + y + bh / 2.0))], sym_w)[0]
                    if float(pr[6]) >= 0.80 and int(np.argmax(pr)) == 6:
                        continue
        found.append({'x0': float(x0 + x), 'x1': float(x0 + x + bw - 1), 'common': True})
    return sorted(found, key=lambda sign: sign['x0'])


COMMON_BOLD = (1.8, 2.6, 0.15, 1.0, 1.9, 0.5, 0.25, 0.75, -0.05)   # the bold C of a print, which is read as a note
#   or two: its ink without the staff lines is one piece or two side by side, each this high (two numbers, in staff
#   spaces) with its middle at most this far from the middle line; together they are this wide (two numbers), at
#   most this far apart, they fill this share of their box (two numbers), they close in one piece of paper at most
#   (the ends of a bold C can touch), and the left edge stands further left in the middle rows than in the upper and
#   the lower quarter, by this at least (the bow; negative: left). A head is one space high and a head with its stem
#   is higher, the numbers of a time signature stand over and under the middle line, and an eighth rest, a double
#   sharp and two whole notes one over the other have a waist at the left where the C has its bow (a census of the
#   clean pages, each of 61 pieces looked at: 39 signs from -0.25 to -0.07, and 20 of the 22 other pieces from 0.0
#   on). The upper limit of the height was 2.45, from the clean pages; the census of every page of LitChoir with 2.8
#   (22 more pieces, each looked at) held 18 true signs from 2.45 to 2.57, then a head with its stem at 2.70, two
#   true signs at 2.76 and 2.78 and a quarter rest by hand at 2.79. None: off
COMMON_ARM = 0.6         # and its two ends turn to the right: in the upper and in the lower fifth of its rows the ink reaches
#   this share of its width (the signs of the clean pages: 0.81 and more; a flat that a hand draws large has its
#   stroke at the left over its bowl: up to 0.52 at one end, 14 such marks on the copies by hand)
# The ends of a bold C that stand apart from its bow begin at most this far past the bow's right edge and lie within
# this much of its rows (staff spaces). A head counts as ink of the sign only this near the middle line (COMMON_ROWS,
# staff spaces): a held note that is printed under the staff in the sign's columns is a note.
COMMON_ENDS = (0.5, 0.25)
COMMON_ROWS = 2.25
COMMON_CUT = (3.6, 0.9, 0.3, 0.75, 0.15)   # the sign of cut time is such a C with an upright stroke through it, and the
#   stroke closes the C in two or three pieces of paper, which were read as whole notes one over the other. The sign is
#   at most the first number of staff spaces high, one column from the third to the fourth share of its width has ink
#   in the second share of its rows (the stroke), and the stroke stands out of the C at both ends: the first and the
#   last row of the sign hold ink only within the last number of staff spaces of the stroke. A sharp and a natural
#   have two strokes, and one stands out at the top and the other at the bottom; the stem of a head stands out at one
#   end. (A census of every piece of the size and the place of a C that closes in more than one piece of paper, 416
#   on LitChoir's pages: two printed signs of cut time, each looked at; a third on a thick copy is one blot.) None: off
COMMON_AT = (4.5, 1.6)   # and it stands where a time signature stands: it begins at most this far after the clef and
#   the key signature, or at most this far after a bar line, in staff spaces (the signs of the census: up to 4.0 and
#   1.3; the two other pieces with a bow, a rest and a flag, stand in the middle of a bar)


def _waist(box: np.ndarray) -> float:
    """How far the left edge of a piece of ink stands in at its middle rows, against its upper and its lower quarter
    (px): the bow of a C stands furthest left in its middle, and two heads one over the other have a waist there."""
    tall = box.shape[0]
    inked = box.any(axis=1)
    left = np.where(inked, box.argmax(axis=1), box.shape[1]).astype(float)
    quarter = max(1, tall // 4)
    middle = left[int(0.4 * tall):int(0.6 * tall) + 1]
    return float(np.median(middle) - max(left[:quarter].min(), left[tall - quarter:].min()))


def _cut_stroke(box: np.ndarray, space: float) -> bool:
    """Whether a piece of ink with the size of a C has the upright stroke of the sign of cut time through it, which
    stands out of the C at its top and at its bottom (COMMON_CUT)."""
    tall, wide = box.shape
    full = box.mean(axis=0)
    first, last = int(COMMON_CUT[2] * wide), int(COMMON_CUT[3] * wide) + 1
    columns = [column for column in range(first, min(last, wide)) if full[column] >= COMMON_CUT[1]]
    if not columns:
        return False
    slack = COMMON_CUT[4] * space
    for row in (box[0], box[-1]):
        inked = np.nonzero(row)[0]
        if not len(inked) or inked[0] < columns[0] - slack or inked[-1] > columns[-1] + slack:
            return False
    return True


def _bold_commons_in(layers: dict, staff: dict, first: float, last: float, every: bool,
                     free: np.ndarray) -> list[dict]:
    """Finds bold C and cut-time signs in one ink layer."""
    low, high, off, narrow, wide, apart, thin, full, bow = COMMON_BOLD
    height, width = free.shape
    space, rows = staff['space'], staff['rows']
    y0, y1 = max(0, int(rows[0] - 2.0 * space)), min(height, int(rows[4] + 2.0 * space) + 1)
    x0, x1 = max(0, int(first)), min(width, int(last) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    region = cv2.morphologyEx(np.ascontiguousarray(free[y0:y1, x0:x1]), cv2.MORPH_CLOSE,
                              np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8))
    # Locate narrow full-staff vertical barlines inside the scan window so barline-adjacent C signs keep after_bar
    # and thin horizontal staff-line bridges trapped between a barline and a bold C are severed cleanly.
    top_rel = max(0, int(round(rows[0] - y0)))
    bot_rel = min(region.shape[0] - 1, int(round(rows[4] - y0)))
    bar_cols: list[float] = []
    half_t = max(2, int(round(staff['thick'])) + 2)
    if bot_rel > top_rel:
        staff_cols = region[top_rel:bot_rel + 1].mean(axis=0)
        full_mask = staff_cols >= 0.90
        col, rw = 0, region.shape[1]
        while col < rw:
            if not full_mask[col]:
                col += 1
                continue
            run_end = col
            while run_end < rw and full_mask[run_end]:
                run_end += 1
            if run_end - col <= max(4, int(round(0.35 * space))):
                left_clear = col == 0 or float(region[top_rel:bot_rel + 1, max(0, col - 2):col].mean()) < 0.15
                if left_clear:
                    bar_cols.append(float(x0 + (col + run_end - 1) / 2.0))
                    # Strip pure thin staff-line bridge columns trapped between this barline and an adjacent C bow.
                    bridge_end = min(rw, run_end + int(round(1.2 * space)))
                    if bridge_end > run_end:
                        for row_y in rows[1:4]:
                            ry = int(round(row_y - y0))
                            r0, r1 = max(0, ry - half_t), min(region.shape[0], ry + half_t + 1)
                            if r0 > 0 and r1 < region.shape[0]:
                                above_clear = region[r0 - 1, run_end:bridge_end] == 0
                                below_clear = region[r1, run_end:bridge_end] == 0
                                thin_cols = np.nonzero(above_clear & below_clear)[0]
                                if len(thin_cols):
                                    region[r0:r1, run_end + thin_cols] = 0
                    right_touch = run_end < rw and float(region[top_rel:bot_rel + 1, run_end:min(rw, run_end + 3)].mean()) >= 0.04
                    if right_touch:
                        region[:, col:run_end] = 0
            col = run_end
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    tall = max(high, COMMON_CUT[0]) if COMMON_CUT else high
    tall_scan = max(tall, 5.8) if COMMON_CUT else high
    _ep_bc = bool(layers.get('_early_photocopy', True))
    extra_sub: list[tuple[int, int, int, int, int, np.ndarray]] = []
    if COMMON_BOLD:
        mid_rel = float(rows[2] - y0)
        for label_s, (sx, sy, sbw, sbh, _) in enumerate(stats):
            if not label_s:
                continue
            if not (narrow * space <= sbw <= 2.95 * space and sbh > high * space and sbh <= 4.5 * space):
                continue
            if not (y0 + sy <= rows[2] - 0.70 * space and y0 + sy + sbh >= rows[2] + 1.35 * space):
                continue
            r_lo = max(int(sy), int(round(mid_rel - 1.25 * space)))
            r_hi = min(int(sy + sbh), int(round(mid_rel + 1.15 * space)))
            if r_hi - r_lo < int(low * space):
                continue
            sub_m = (labels[r_lo:r_hi, sx:sx + sbw] == label_s)
            rs_s, cs_s = np.nonzero(sub_m)
            if not len(rs_s):
                continue
            sr0, sr1 = int(rs_s.min()), int(rs_s.max()) + 1
            sc0, sc1 = int(cs_s.min()), int(cs_s.max()) + 1
            sh_s, sw_s = sr1 - sr0, sc1 - sc0
            if not (low * space <= sh_s <= high * space and narrow * space <= sw_s <= wide * space):
                continue
            if abs(y0 + r_lo + (sr0 + sr1) / 2.0 - rows[2]) > off * space:
                continue
            extra_sub.append((int(sx + sc0), int(r_lo + sr0), sw_s, sh_s, int(label_s), sub_m[sr0:sr1, sc0:sc1]))
    pieces = sorted(
        (int(x), int(y), int(bw), int(bh), label)
        for label, (x, y, bw, bh, _) in enumerate(stats)
        if label and low * space <= bh <= tall_scan * space
        and abs(y0 + y + bh / 2 - rows[2]) <= (0.28 if (_ep_bc and COMMON_CUT and bh >= 2.6 * space) else off) * space
    )
    found, used = [], set()
    for sx_s, sy_s, sw_s, sh_s, s_lbl, sbox in extra_sub:
        if not (thin <= float(sbox.mean()) <= full):
            continue
        if _closed_hole_count(sbox.astype(np.uint8)) > 1:
            continue
        others_s = (labels[:, sx_s:sx_s + sw_s] > 0) & (labels[:, sx_s:sx_s + sw_s] != s_lbl)
        pad_s = int(space / 2)
        if others_s[max(0, sy_s - pad_s):sy_s + sh_s].sum() > 0.15 * space * space:
            continue
        q_s = max(1, sh_s // 4)
        if float(sbox[q_s:sh_s - q_s, max(1, sw_s // 2):].mean()) > 0.15:
            continue
        waist_s = _waist(sbox) / space
        arm_b = max(1, sh_s // 5)
        arms_s = [float(np.nonzero(r_.any(axis=0))[0].max() + 1) / sw_s if r_.any() else 0.0
                  for r_ in (sbox[:arm_b], sbox[-arm_b:])]
        if waist_s <= min(bow, -0.08) and min(arms_s) >= COMMON_ARM:
            after_b = any(0 <= (x0 + sx_s) - bx <= COMMON_AT[1] * space for bx in bar_cols)
            found.append({'x0': float(x0 + sx_s), 'x1': float(x0 + sx_s + sw_s - 1), 'common': True,
                          'bold': True, 'cut': False, 'high': sh_s / space, 'wide': sw_s / space,
                          'ink': float(sbox.mean()), 'waist': waist_s, 'arms': arms_s, 'after_bar': after_b})
    for index, (x, y, bw, bh, label) in enumerate(pieces):
        if index in used:
            continue
        group = [(x, y, bw, bh, label)]
        if index + 1 < len(pieces) and pieces[index + 1][0] - (x + bw) <= apart * space \
                and max(bh, pieces[index + 1][3]) <= tall * space \
                and max(x + bw, pieces[index + 1][0] + pieces[index + 1][2]) - x <= wide * space:
            group.append(pieces[index + 1])
            used.add(index + 1)
        elif COMMON_ENDS and bw < narrow * space:
            # A print parts the two ends of the bow from it: small pieces at its right, in its rows.
            group += [(int(ox), int(oy), int(ow), int(oh), other) for other, (ox, oy, ow, oh, _) in enumerate(stats)
                      if other and other != label and x < ox <= x + bw + COMMON_ENDS[0] * space
                      and y - COMMON_ENDS[1] * space <= oy and oy + oh <= y + bh + COMMON_ENDS[1] * space
                      and ox + ow - x <= wide * space]
        left, right = group[0][0], max(piece[0] + piece[2] for piece in group)
        top, bottom = min(piece[1] for piece in group), max(piece[1] + piece[3] for piece in group)
        oversized = (right - left > wide * space) or (bottom - top > tall * space)
        if oversized:
            if not (narrow * space <= right - left <= 2.85 * space and bottom - top <= tall_scan * space):
                continue
        elif not narrow * space <= right - left <= wide * space:
            continue
        own = np.isin(labels[:, left:right], [piece[4] for piece in group])
        box = own[top:bottom]
        if not thin <= box.mean() <= full:
            continue
        cut = False
        after_bar = any(0 <= (x0 + left) - bx <= COMMON_AT[1] * space for bx in bar_cols)
        has_multi_holes = (_closed_hole_count(box.astype(np.uint8)) > 1 if after_bar
                           else cv2.connectedComponents(layers['holes'][y0 + top:y0 + bottom, x0 + left:x0 + right].astype(np.uint8))[0] > 2)
        if has_multi_holes:
            # More than one piece of closed paper: the sign of cut time, by its stroke and the open side of its C.
            cut = bool(COMMON_CUT) and _cut_stroke(box, space)
            if not cut:
                continue
        elif bottom - top > high * space:
            cut = bool(COMMON_CUT) and _cut_stroke(box, space)
            if not cut and COMMON_CUT and 2.5 * space <= bottom - top <= 4.15 * space and _waist(box) / space <= -0.35:
                tall_s, wide_s = box.shape
                full_s = box.mean(axis=0)
                cols_s = [c for c in range(int(COMMON_CUT[2] * wide_s), min(wide_s, int(COMMON_CUT[3] * wide_s) + 1))
                          if full_s[c] >= 0.80]
                if cols_s:
                    slack_s = 0.25 * space
                    ok_s = True
                    for r_edge in (box[0], box[-1]):
                        inked_e = np.nonzero(r_edge)[0]
                        if not len(inked_e) or inked_e[0] < cols_s[0] - slack_s or inked_e[-1] > cols_s[-1] + slack_s:
                            ok_s = False
                            break
                    if ok_s:
                        cut = True
            if not cut:
                continue
        elif bottom - top >= 2.4 * space and COMMON_CUT and _cut_stroke(box, space):
            cut = True
        # Nothing else stands in its columns just over or under it (a stem, a head a third away).
        others = (labels[:, left:right] > 0) & ~own
        pad_other = int(space / 4) if cut else int(space / 2)
        if others[max(0, top - pad_other):bottom + pad_other].sum() > 0.15 * space * space:
            continue
        waist = _waist(box) / space
        # The two ends of the bow turn to the right: on cut time, the vertical slash extends past the C arms.
        arm_band = max(1, box.shape[0] // (3 if cut else 5))
        arms = [float(np.nonzero(rows_.any(axis=0))[0].max() + 1) / box.shape[1] if rows_.any() else 0.0
                for rows_ in (box[:arm_band], box[-arm_band:])]
        if oversized:
            if not _ep_bc or (not cut and right - left > wide * space) or right - left > 2.45 * space:
                if bottom - top > high * space and (not cut or (right - left) < 2.20 * space):
                    continue
                if not cut and (right - left) > 2.40 * space:
                    continue
                arm_ok = min(arms) >= 0.65
                waist_ok = waist <= -0.22
            else:
                if not cut or bottom - top > 4.30 * space or (right - left) < 1.18 * space:
                    continue
                arm_ok = min(arms) >= 0.48 and max(arms) >= 0.80
                waist_ok = waist <= -0.15
        elif cut:
            arm_ok = min(arms) >= 0.48 and max(arms) >= 0.80
            waist_ok = waist <= -0.15 and (right - left) >= 1.18 * space
        else:
            arm_ok = min(arms) >= COMMON_ARM or (min(arms) >= 0.40 and max(arms) >= 0.85 and waist <= -0.08)
            waist_ok = waist <= bow
        if (not waist_ok or not arm_ok) and not every:
            continue
        found.append({'x0': float(x0 + left), 'x1': float(x0 + right - 1), 'common': True, 'bold': True, 'cut': cut,
                      'high': (bottom - top) / space, 'wide': (right - left) / space, 'ink': float(box.mean()), 'waist': waist,
                      'arms': arms, 'after_bar': after_bar})
    return found


def bold_commons(layers: dict, staff: dict, first: float, last: float, every: bool = False) -> list[dict]:
    """The bold signs of common time of a staff between the columns first and last, by their shape (COMMON_BOLD): each
    {'x0', 'x1', 'common', 'bold'} with the measures 'high', 'wide', 'ink', 'waist' (staff spaces) and 'arms' (how
    far the ink reaches to the right in the upper and in the lower fifth of its rows, as a share of the width). With
    `every`, the pieces with any waist and any arms (for a census)."""
    if not COMMON_BOLD:
        return []
    found = _bold_commons_in(layers, staff, first, last, every, _free(layers))
    if TIME_LINES:
        # Second pass on staff-line-stripped ink frees bold C signs bridged to a preceding barline by staff lines.
        extra = [sign for sign in _bold_commons_in(layers, staff, first, last, every, _number_ink(layers))
                 if _apart(sign, found)]
        if extra:
            found = sorted(found + extra, key=lambda sign: sign['x0'])
    return found


def _oversized_time_signs(layers: dict, staff: dict, first: float | None = None, last: float | None = None) -> list[dict]:
    """Finds oversized handwritten numeric time signatures that protrude symmetrically above and below the staff."""
    free = _free(layers)
    height, width = free.shape
    space, rows = staff['space'], staff['rows']
    top, middle, bottom = rows[0], rows[2], rows[4]
    y0, y1 = max(0, int(top - 2.4 * space)), min(height, int(bottom + 2.4 * space) + 1)
    x0 = max(0, int(staff['x0'] if first is None else first))
    x1 = min(width, int(staff['x1'] if last is None else last) + 1)
    if x1 - x0 < 5 or y1 - y0 < 10:
        return []
    region = cv2.morphologyEx(np.ascontiguousarray(free[y0:y1, x0:x1]), cv2.MORPH_CLOSE,
                              np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    parts = []
    for label in range(1, count):
        x, y, bw, bh, _ = (int(v) for v in stats[label])
        if not (1.10 * space <= bw <= 2.90 * space and 1.80 * space <= bh <= 8.5 * space):
            continue
        begin, end = y0 + y, y0 + y + bh - 1
        # Either an oversized single stacked piece or an upper/lower digit extending outside the staff.
        upper = (top - 2.35 * space <= begin <= top - 0.65 * space) and (end >= middle - 0.55 * space)
        lower = (bottom + 0.65 * space <= end <= bottom + 2.35 * space) and (begin <= middle + 0.55 * space)
        if upper or lower:
            parts.append((x, x + bw - 1, label))
    parts.sort()
    groups = []
    for part in parts:
        if groups and part[0] <= groups[-1][1] + 0.25 * space and max(groups[-1][1], part[1]) - groups[-1][0] + 1 <= 2.90 * space:
            groups[-1][1] = max(groups[-1][1], part[1])
            groups[-1][2].append(part[2])
        else:
            groups.append([part[0], part[1], [part[2]]])
    split = int(round(middle - y0))
    found = []
    for begin, end, own in groups:
        gw = end - begin + 1
        if not (1.35 * space <= gw <= 2.90 * space):
            continue
        mask = np.isin(labels[:, begin:end + 1], own)
        u_ys, u_xs = np.nonzero(mask[:split])
        l_ys, l_xs = np.nonzero(mask[split:])
        if len(u_ys) < 12 or len(l_ys) < 12:
            continue
        u_top, u_bot = y0 + int(u_ys.min()), y0 + int(u_ys.max())
        l_top, l_bot = y0 + split + int(l_ys.min()), y0 + split + int(l_ys.max())
        u_w, u_h = int(u_xs.max() - u_xs.min() + 1), u_bot - u_top + 1
        l_w, l_h = int(l_xs.max() - l_xs.min() + 1), l_bot - l_top + 1
        if not (top - 2.35 * space <= u_top <= top - 0.65 * space and bottom + 0.65 * space <= l_bot <= bottom + 2.35 * space):
            continue
        if u_w < 1.10 * space or l_w < 1.10 * space or u_h < 1.80 * space or l_h < 1.80 * space:
            continue
        # Require wide glyph ink strictly outside the staff on both top and bottom (rejects stems of stacked chords).
        top_rel = max(1, int(round(top - y0)) - 2)
        bot_rel = min(mask.shape[0] - 1, int(round(bottom - y0)) + 2)
        u_out_xs = np.nonzero(mask[:top_rel])[1]
        l_out_xs = np.nonzero(mask[bot_rel:])[1]
        if not len(u_out_xs) or not len(l_out_xs):
            continue
        u_out_w = int(u_out_xs.max() - u_out_xs.min()) + 1
        l_out_w = int(l_out_xs.max() - l_out_xs.min()) + 1
        if u_out_w < 0.90 * space or l_out_w < 0.90 * space:
            continue
        shared = min(int(u_xs.max()), int(l_xs.max())) - max(int(u_xs.min()), int(l_xs.min())) + 1
        if shared < 0.65 * min(u_w, l_w):
            continue
        # Reject full-staff vertical barlines at the left or right edge and thick filled notehead blots.
        inside = mask[max(0, int(top - y0)):int(bottom - y0) + 1]
        cols = inside.mean(axis=0)
        if inside.size and (cols[0] >= 0.95 or cols[-1] >= 0.95):
            continue
        esize = max(3, int(round(0.78 * space)))
        thick = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (esize, esize)))
        if thick.sum() > 0.14 * space * space:
            continue
        cand = {
            'x0': float(x0 + begin), 'x1': float(x0 + end),
            'y_top': float(u_top), 'y_bot': float(l_bot), 'oversized': True,
        }
        parsed, conf = read_meter(layers, staff, cand)
        if parsed is not None and conf >= 0.45:
            found.append(cand)
    return found


def start_sign(layers: dict, staff: dict, first: float, last: float, key_end: float | None = None) -> dict | None:
    """The time signature that begins between the columns first and last, at the start of a staff: {'x0', 'x1'};
    two numbers, or with COMMON the sign of common time ('common': True). `key_end` is the column where the key
    signature of the staff ends, where it is known: numbers that pass only by the wider limit stand after it
    (TIME_LOOSE), and where it is not known they do not count."""
    reach = last + TIME_WIDE[1] * staff['space']
    found = [{name: value for name, value in sign.items() if name != 'loose'} for sign in time_signs(layers, staff, first, reach)
             if sign['x0'] <= last and (not sign.get('loose') or key_end is not None and sign['x0'] >= key_end - TIME_LOOSE[1] * staff['space'])]
    if COMMON:
        found += [sign for sign in common_signs(layers, staff, first, reach) if sign['x0'] <= last]
    if not found:
        # Fallback for printed/degraded/oversized bold C/cut signs before stacked numbers so C never masquerades as a flat key sign.
        if COMMON:
            found += [sign for sign in bold_commons(layers, staff, first, reach + staff['space'])
                      if sign['x0'] <= last and (sign['wide'] > COMMON_BOLD[4]
                                                 or (sign['wide'] >= 1.08 and sign['ink'] >= 0.30
                                                     and min(sign['arms']) >= 0.40))]
        if not found:
            found += [sign for sign in _oversized_time_signs(layers, staff, first, reach + staff['space']) if sign['x0'] <= last]
    return min(found, key=lambda sign: sign['x0']) if found else None


def _ison_cue(layers, staff, sign):
    """A note over an ison cue can resemble a bold common time sign."""
    from .scan_chords import _openings

    if sign.get('cut') or 'bare' not in layers:
        return False
    x = (sign['x0'] + sign['x1']) / 2
    y, space = staff['rows'][2], staff['space']
    if not 0.72 * space < sign['x1'] - sign['x0'] < 1.4 * space:
        return False
    return any(abs(u - x) < 0.52 * space and 2.16 * space < v - y < 2.85 * space
               and 0.9 < w < 1.72 and 0.38 < h < 0.86
               for u, v, w, h, _ in _openings(layers['bare'], dict(cx=x, cy=y + space), space))


def _flagged_note(ink: np.ndarray, staff: dict, sign: dict) -> bool:
    """Distinguish a down stem and its flag from two narrow digits."""
    space = staff['space']
    left, right = round(sign['x0']), round(sign['x1'])
    if space < 8 or right - left > 1.5 * space:
        return False
    top, bottom = round(staff['rows'][0]), round(staff['rows'][4])
    image = ink[max(0, top):bottom + 1, max(0, left):right + 1] != 0
    height, width = image.shape
    if width < 4 or height < 3.5 * space:
        return False
    # A stem crosses the staff on the left. The solid head has more ink than the flag.
    columns = image[round(0.15 * height):round(0.85 * height)].mean(axis=0)
    third = round(width / 3)
    if columns[:third].max() < 0.94 or columns[-third:].max() > 0.7:
        return False
    head = image[round(0.06 * height):round(0.22 * height)].mean()
    flag = image[round(0.78 * height):round(0.94 * height)].mean()
    return head > 0.65 and head - flag > 0.14


def _wide_meter_pair(layers: dict, staff: dict, end: float, bars, signs: list[dict]) -> list[dict]:
    """Check for a short change of time on a single staff with wide handwritten digits."""
    space = staff['space']
    bar = min((x for x in bars if x > end), default=None)
    if bar is None or bar - end < 8 * space:
        return []
    # The second pair must follow the first barline. A stem can also look like a weak time signature.
    after = [s for s in signs if 0 <= s['x0'] - bar <= TIME_AFTER * space
             and 1.55 * space <= s['x1'] - s['x0'] + 1 <= 2.8 * space]
    if len(after) != 1:
        return []
    second, confidence = read_meter(layers, staff, after[0])
    if not second or confidence < 0.90:
        return []
    # Two digits that touch can exceed the width limit for individual digits.
    top, bottom = staff['rows'][0], staff['rows'][4]
    left = max(0, int(end))
    y0 = max(0, int(top - space))
    ink = _free(layers)[y0:int(bottom + space), left:int(end + 7 * space)]
    if not ink.size:
        return []
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    for x, y, w, h, _ in stats[1:]:
        if x > 3 * space or not TIME_WIDE[1] * space < w <= 2.8 * space:
            continue
        if max(abs(y0 + y - top), abs(y0 + y + h - 1 - bottom)) > 0.35 * space:
            continue
        sign = dict(x0=float(left + x), x1=float(left + x + w - 1))
        first, confidence = read_meter(layers, staff, sign)
        if first and confidence >= 0.90 and first[1] == second[1] and first[0] != second[0]:
            return [sign, {k: v for k, v in after[0].items() if k != 'weak'}]
    return []


def mid_signs(layers: dict, ends: list[float], bars: dict) -> dict:
    """The time signatures after the start of each staff: {staff index: [{'x0', 'x1'}]}. `ends` says where the notes
    of each staff begin, and `bars` holds the bar lines of each staff. In a system of two or more staves, the
    numbers stand at one place in two staves or more. In a system of one staff, a bar line stands before them."""
    staves = layers['staves']
    found = {index: [{name: value for name, value in sign.items() if name != 'loose'}
                     for sign in time_signs(layers, staff, ends[index], weak=bool(TIME_MATE), black=True)
                     if sign['x0'] >= ends[index] and not _flagged_note(layers['ink'], staff, sign)]
             for index, staff in enumerate(staves)}
    for index, staff in enumerate(staves):
        extra_ov = _oversized_time_signs(layers, staff, ends[index], staff['x1'])
        for sign in extra_ov:
            if sign['x0'] >= ends[index] and sign['x1'] <= staff['x1'] - 1.5 * staff['space'] and _apart(sign, found[index]):
                found[index].append(sign)
        found[index].sort(key=lambda sign: sign['x0'])
    kept = {index: [] for index in found}

    def after_bar(index: int, sign: dict) -> bool:
        return any(0 <= sign['x0'] - bar <= TIME_AFTER * staves[index]['space'] for bar in bars.get(index, []))

    for index, staff in enumerate(staves):
        space = staff['space']
        mates = [other for other, mate in enumerate(staves) if mate['system'] == staff['system'] and other != index]
        for sign in found[index]:
            middle = (sign['x0'] + sign['x1']) / 2
            if mates:
                there = [(mate, other) for mate in mates for other in found[mate]
                         if abs((other['x0'] + other['x1']) / 2 - middle) <= TIME_PAIR * space]
                if sign.get('oversized'):
                    at_open = staff['system'] == 0 and sign['x0'] - ends[index] <= 5.5 * space
                    sure = (at_open and bool(there)) or (after_bar(index, sign) and any(after_bar(mate, other) for mate, other in there))
                elif sign.get('weak'):
                    # TIME_MATE: beside the numbers that another staff shows by every measure, both after a bar line.
                    sure = after_bar(index, sign) and any(not other.get('weak') and after_bar(mate, other) for mate, other in there)
                else:
                    sure = any(not other.get('weak') for _, other in there) \
                        or after_bar(index, sign) and any(after_bar(mate, other) for mate, other in there)
            else:
                sure = not sign.get('weak') and (
                    after_bar(index, sign)
                    or (sign.get('oversized') and staff['system'] == 0 and sign['x0'] - ends[index] <= 5.5 * space)
                )
            if sure:
                kept[index].append(sign)
        if not mates:
            for sign in _wide_meter_pair(layers, staff, ends[index], bars.get(index, ()), found[index]):
                if _apart(sign, kept[index]):
                    kept[index].append(sign)
            kept[index].sort(key=lambda sign: sign['x0'])
    # The bold C of a print, at the start of the notes or after a bar line (COMMON_BOLD, COMMON_AT).
    bold_by_staff = {index: bold_commons(layers, staff, ends[index] - 2 * staff['space'], staff['x1'])
                     for index, staff in enumerate(staves)}
    for index, staff in enumerate(staves):
        space = staff['space']
        mates = [other for other, mate in enumerate(staves) if mate['system'] == staff['system'] and other != index]
        for sign in bold_by_staff[index]:
            at_start = sign['x0'] - ends[index] <= COMMON_AT[0] * space
            at_bar = any(0 <= sign['x0'] - bar <= COMMON_AT[1] * space for bar in bars.get(index, []))
            if not at_bar and sign.get('after_bar'):
                if not mates:
                    at_bar = True
                else:
                    mid_x = (sign['x0'] + sign['x1']) / 2.0
                    at_bar = any(
                        abs((other['x0'] + other['x1']) / 2.0 - mid_x) <= TIME_PAIR * space
                        for mate in mates for other in bold_by_staff[mate]
                    )
            if at_start and not mates and not bars.get(index) and _ison_cue(layers, staff, sign):
                continue
            if (at_start or at_bar) and _apart(sign, kept[index]):
                kept[index] = sorted(kept[index] + [sign], key=lambda found_: found_['x0'])
    _add_paired_post_bar_time_signs(layers, ends, bars, kept)
    _add_shared_time_signs(layers, ends, bars, kept)
    for index, staff in enumerate(staves):
        kept[index] = _without_stem_meters(kept[index], bars.get(index, ()), staff['space'])
    return kept


def _without_stem_meters(signs: list[dict], bars, space: float) -> list[dict]:
    """Keep aligned stems that resemble a narrow copy of the current time signature."""
    result = []
    for sign in signs:
        # A stem can cross all five lines. Check the barlines before removing the notes on other staves.
        if (result and sign.get('paired_mid') and 'meter_x' in sign and sign.get('parsed_meter')
                and sign.get('parsed_conf', 0) < 0.85 and sign['x1'] - sign['x0'] < 1.25 * space
                and result[-1].get('parsed_meter') == sign['parsed_meter']
                and result[-1].get('parsed_conf', 0) > 0.9
                and not any(abs(x - sign['meter_x']) <= 1.5 * space for x in bars)):
            continue
        result.append(sign)
    return result


def _shared_digit(ink: np.ndarray, bold: np.ndarray) -> tuple[int, float]:
    """Read a single large digit between two staves."""
    scores = _digit_scores(ink, ('2', '3', '4', '5', '6', '7', '8', '9', 'other'))
    digit = max(scores, key=scores.get, default='other')
    if digit == 'other':
        return 0, 0.0
    # A large 5 can look like a 3. Check for a flat top and an open upper right corner.
    if digit == '3' and scores.get('5', 0) >= 0.70:
        h, w = bold.shape
        if bold[:h // 5].mean(axis=1).max() > 0.82 and bold[h // 5:h // 3, 3 * w // 5:].mean() < 0.4:
            return 5, scores[digit]
    return int(digit), scores[digit]


def _add_shared_time_signs(layers: dict, ends: list[float], bars: dict, kept: dict) -> None:
    """Read a large time signature that spans two adjacent staves of one system."""
    staves = layers['staves']
    pairs = [(i, a, b) for i, (a, b) in enumerate(zip(staves, staves[1:]))
             if a['system'] == b['system'] and b['rows'][2] - a['rows'][2] >= 8 * a['space']]
    if not pairs or layers.get('grey') is None:
        return
    # The blot filter can remove the thick parts of a large digit. Use the original scan.
    ink = (layers['grey'] < 128).astype(np.uint8)
    space = layers['space']
    size = int(0.31 * space) | 1
    bold = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    size = int(0.57 * space) | 1
    bold = cv2.morphologyEx(bold, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    contours, _ = cv2.findContours(bold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 7 * space * space]

    def digit(x, y, w, h):
        cut = np.s_[y:y + h, x:x + w]
        return _shared_digit(ink[cut] & (1 - layers['lines'][cut]), bold[cut])

    for i, upper, lower in pairs:
        sp = 0.5 * (upper['space'] + lower['space'])
        middle = 0.5 * (upper['rows'][2] + lower['rows'][2])
        # The digits must share a column in the gap between the two staves.
        large = [(x, y, w, h) for x, y, w, h in boxes
                 if 3.2 * sp < w < 7 * sp and 4.5 * sp < h < 9 * sp
                 and abs(y + h / 2 - middle) < 7 * sp and x >= max(ends[i:i + 2])
                 and x + w <= min(upper['x1'], lower['x1'])]
        for x, y, w, h in large:
            if y + h / 2 >= middle:
                continue
            for u, v, r, s in large:
                if not (0 < v - (y + h) < 2 * sp and abs(h - s) < 0.9 * sp
                        and abs(x + w / 2 - u - r / 2) < 0.65 * sp and abs((y + v + s) / 2 - middle) < 3 * sp):
                    continue
                left, right = min(x, u), max(x + w, u + r) - 1
                if not all(left - ends[k] <= 5.0 * sp or any(0 < left - bar <= TIME_AFTER * sp
                           for bar in bars.get(k, [])) for k in (i, i + 1)):
                    continue
                num, n_score = digit(x, y, w, h)
                den, d_score = digit(u, v, r, s)
                confidence = min(n_score, d_score, 1.0)
                if confidence < 0.85 or (num, den) not in VALID_METERS:
                    continue
                for k in (i, i + 1):
                    sign = dict(x0=left, x1=right, paired_mid=True, parsed_meter=(num, den, None), parsed_conf=confidence)
                    kept[k] = sorted([old for old in kept[k] if _apart(old, [sign])] + [sign], key=lambda sg: sg['x0'])


def remove_digit_barlines(staves: list[dict], times: dict, bars: dict) -> None:
    """Remove a false barline through a time signature that follows a separate barline."""
    for i, signs in times.items():
        space = staves[i]['space']
        for sign in signs:
            if not sign.get('paired_mid') or 'meter_x' not in sign or sign.get('parsed_conf', 0) < 0.85:
                continue
            left, right = sign['x0'], sign['x1']
            if any(0.4 * space < left - x < TIME_AFTER * space and abs(sign['meter_x'] - x) < 0.4 * space
                   for x in bars.get(i, ())):
                bars[i] = [x for x in bars[i] if not left + 0.15 * space <= x <= right - 0.15 * space]


def _has_system_barline(columns, x: int, radius: int, minimum: float) -> bool:
    # Aligned stems can cross a full staff in one section of a choir.
    # Require ink on at least half the staves if the barline detector found no barline.
    left = max(0, x - radius)
    right = x + radius + 1
    count = sum(col[left:right].max(initial=0.0) >= minimum for col in columns)
    return count >= 2 and 2 * count >= len(columns)


def _add_paired_post_bar_time_signs(layers: dict, ends: list[float], bars: dict, kept: dict) -> None:
    """Finds paired handwritten post-barline mid-score time signatures (e.g. Karam 3/4, 4/4) whose digits
    protrude 0.25..1.10*sp outside the staff, verified across >=2 staves of a system via TimeNet."""
    from . import classify, headnet
    if headnet.weights() is None or classify.load_time_weights() is None:
        return
    staves = layers['staves']
    if not staves:
        return
    free = _free(layers)
    h, w = free.shape
    ink_full = layers['ink']
    by_sys: dict[int, list[int]] = {}
    for i, st in enumerate(staves):
        by_sys.setdefault(int(st['system']), []).append(i)

    # Single-staff systems (e.g. Greek chant with frequent 2/4, 3/4, 4/4 mid-score meter changes):
    # require >= 2 high-confidence post-barline meters across the page so stray notes on ordinary
    # 1-staff chant pages can never trigger.
    single_sys_sts = [sts[0] for sts in by_sys.values() if len(sts) == 1]
    if len(single_sys_sts) >= 2:
        single_cands: list[tuple[int, dict]] = []
        for si in single_sys_sts:
            st = staves[si]
            sp = float(st['space'])
            top, mid, bot = float(st['rows'][0]), float(st['rows'][2]), float(st['rows'][4])
            r0_s, r4_s = max(0, int(round(top))), min(h - 1, int(round(bot)))
            if r4_s <= r0_s + 6:
                continue
            sub_i = (ink_full[r0_s:r4_s + 1, :] > 0).astype(np.uint8)
            cov = cv2.dilate(sub_i, np.ones((1, 3), np.uint8)).mean(axis=0)
            xs_b = np.flatnonzero(cov >= 0.94)
            bxs_1: list[float] = []
            for x_b in xs_b:
                fx_b = float(x_b)
                if fx_b < ends[si] + 1.5 * sp or fx_b > float(st['x1']) - 2.0 * sp:
                    continue
                if not bxs_1 or fx_b - bxs_1[-1] > 1.2 * sp:
                    bxs_1.append(fx_b)
            y0, y1 = max(0, int(top - 1.10 * sp)), min(h, int(bot + 1.10 * sp) + 1)
            if y1 - y0 < 10:
                continue
            close_v = np.ones((int(st['thick'] + 3) | 1, 1), np.uint8)
            close_h = np.ones((1, max(1, int(round(0.14 * sp)))), np.uint8)
            esize = max(3, int(round(0.72 * sp)))
            ekern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (esize, esize))
            for bx in bxs_1:
                x_lo = max(int(ends[si]), int(bx + 0.14 * sp))
                x_hi = min(w, int(bx + 2.85 * sp))
                if x_hi <= x_lo + int(0.5 * sp):
                    continue
                if any(s['x0'] <= x_hi and s['x1'] >= x_lo for s in kept.get(si, ())):
                    continue
                raw_slice = np.ascontiguousarray(free[y0:y1, x_lo:x_hi]).copy()
                n_edge = min(raw_slice.shape[1], max(2, int(round(0.28 * sp))))
                sy0, sy1 = max(0, r0_s - y0), min(raw_slice.shape[0], r4_s - y0 + 1)
                if n_edge > 0 and sy1 > sy0:
                    edge_cov = raw_slice[sy0:sy1, :n_edge].mean(axis=0)
                    for ec in range(n_edge):
                        if edge_cov[ec] >= 0.80:
                            raw_slice[:, ec] = 0
                reg = cv2.morphologyEx(raw_slice, cv2.MORPH_CLOSE, close_v)
                nc, labs, stats, _ = cv2.connectedComponentsWithStats(reg, connectivity=8)
                keep = np.zeros_like(reg)
                for k in range(1, nc):
                    lx, ly, lw, lh, area = (int(v) for v in stats[k])
                    cy0, cy1 = y0 + ly, y0 + ly + lh - 1
                    if cy1 < top + 0.20 * sp or cy0 > bot - 0.20 * sp:
                        continue
                    if lw < 0.30 * sp and lh >= 3.2 * sp:
                        continue
                    if area < 0.12 * sp * sp:
                        continue
                    keep[labs == k] = 1
                cols = keep.any(axis=0).astype(np.uint8)
                if close_h.shape[1] > 1:
                    cols = cv2.morphologyEx(cols.reshape(1, -1), cv2.MORPH_CLOSE, close_h).ravel()
                edges = np.flatnonzero(np.diff(np.concatenate(([0], cols.astype(np.int8), [0]))))
                for a, b in zip(edges[::2], edges[1::2]):
                    w_px = int(b - a)
                    if w_px < 0.55 * sp:
                        continue
                    if w_px > 2.75 * sp:
                        break
                    gx0, gx1 = x_lo + int(a), x_lo + int(b)
                    if gx0 - bx > 0.85 * sp:
                        break
                    sub = keep[:, a:b]
                    ys = np.nonzero(sub.any(axis=1))[0]
                    if len(ys) < 6:
                        continue
                    gy0, gy1 = y0 + int(ys[0]), y0 + int(ys[-1]) + 1
                    gh = (gy1 - gy0) / sp
                    if not (3.55 <= gh <= 5.40):
                        break
                    if gy0 > top + 0.55 * sp or gy1 < bot - 0.55 * sp:
                        break
                    thick = cv2.erode(sub.astype(np.uint8), ekern).sum() / (sp * sp)
                    if thick > 0.24:
                        break
                    prof = sub[ys[0]:ys[-1] + 1].sum(axis=1)
                    if len(prof) < 10:
                        break
                    mlo = int(0.35 * len(prof))
                    mhi = max(mlo + 1, int(0.65 * len(prof)))
                    y_val = gy0 + mlo + int(np.argmin(prof[mlo:mhi]))
                    best_m = None
                    for y_sp in (int(round(mid)), y_val):
                        if y_sp <= gy0 + 4 or y_sp >= gy1 - 4:
                            continue
                        up_m = keep[ys[0]:max(ys[0] + 1, y_sp - y0), a:b]
                        dn_m = keep[min(keep.shape[0] - 1, y_sp - y0):ys[-1] + 1, a:b]
                        us = _digit_scores(up_m, ('2', '3', '4', '5', '6', '7', 'other'))
                        ds = _digit_scores(dn_m, ('2', '4', '8', 'other'))
                        if not us or not ds:
                            continue
                        both_clean = us.get('other', 0.0) <= 0.15 and ds.get('other', 0.0) <= 0.15
                        one_clean = (us.get('other', 0.0) <= 0.15 or ds.get('other', 0.0) <= 0.15) and (gx0 - bx <= 0.40 * sp)
                        if not (both_clean or one_clean):
                            continue
                        for num, den in VALID_METERS:
                            ns, ds_ = str(num), str(den)
                            if ns in us and ds_ in ds:
                                cf = 0.5 * (us[ns] + ds[ds_])
                                min_cf = 0.44 if both_clean else 0.58
                                if us[ns] >= 0.45 and ds[ds_] >= 0.35 and cf >= min_cf and (best_m is None or cf > best_m[1]):
                                    best_m = ((num, den), float(cf))
                    if best_m is not None:
                        clamped_x1 = min(float(gx1 - 1), float(gx0) + 1.55 * sp)
                        if clamped_x1 <= float(st['x1']) - 1.5 * sp:
                            single_cands.append((si, {'x0': float(gx0), 'x1': clamped_x1, 'y_top': float(gy0), 'y_bot': float(gy1 - 1), 'oversized': True}))
                    break
        if len(single_cands) >= 2:
            for si, cand in single_cands:
                if _apart(cand, kept[si]):
                    kept[si] = sorted(kept[si] + [cand], key=lambda s: s['x0'])

    for sys_sts in by_sys.values():
        if len(sys_sts) < 2:
            continue
        # Pool barline x positions across the system so a single missed barline on one sibling doesn't block pairing.
        all_bxs: list[float] = []
        for si in sys_sts:
            for bx in bars.get(si, ()):
                if ends[si] - 0.5 * staves[si]['space'] <= bx <= staves[si]['x1'] - 2.0 * staves[si]['space']:
                    if not any(abs(bx - ex) <= 1.2 * staves[si]['space'] for ex in all_bxs):
                        all_bxs.append(float(bx))
        # Also detect unbroken barline columns that bar_lines() skipped because a mid-score time signature
        # touched or stood tightly against the barline on >=2 staves of the system.
        _is_ep_m = bool(layers.get('_early_photocopy', False))
        inferred_bars = []
        st_bar_cols: list[np.ndarray] = []
        for si in sys_sts:
            st = staves[si]
            r0, r4 = max(0, int(round(st['rows'][0]))), min(h - 1, int(round(st['rows'][4])))
            if r4 > r0 + 6:
                sub_i = (ink_full[r0:r4 + 1, :] > 0).astype(np.uint8)
                if _is_ep_m:
                    sub_i = cv2.morphologyEx(sub_i, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
                st_bar_cols.append(cv2.dilate(sub_i, np.ones((1, 3), np.uint8)).mean(axis=0))
            else:
                st_bar_cols.append(np.zeros(w, dtype=np.float32))
        if len(st_bar_cols) >= 2:
            x_start_sys = max(int(ends[si] + 1.5 * staves[si]['space']) for si in sys_sts)
            x_end_sys = min(int(staves[si]['x1'] - 2.2 * staves[si]['space']) for si in sys_sts)
            sp_sys = float(np.median([staves[si]['space'] for si in sys_sts]))
            if x_end_sys > x_start_sys + int(2 * sp_sys):
                rad_s = max(3, int(round(0.65 * sp_sys)))
                if _is_ep_m:
                    pooled_hits = np.zeros(x_end_sys - x_start_sys, dtype=bool)
                    for cov in st_bar_cols:
                        pooled_hits |= (cov[x_start_sys:x_end_sys] >= 0.92)
                    hit_xs = np.flatnonzero(pooled_hits) + x_start_sys
                else:
                    hit_xs = np.flatnonzero(st_bar_cols[0][x_start_sys:x_end_sys] >= 0.94) + x_start_sys
                _min_ag_m = 0.90 if _is_ep_m else 0.92
                if len(hit_xs):
                    _hx_groups: list[list[int]] = [[int(hit_xs[0])]]
                    for hx in hit_xs[1:]:
                        if int(hx) - _hx_groups[-1][-1] <= max(3, int(round(0.45 * sp_sys))):
                            _hx_groups[-1].append(int(hx))
                        else:
                            _hx_groups.append([int(hx)])
                    for _hgrp in _hx_groups:
                        hx_peak = max(_hgrp, key=lambda x_c: sum(float(cov[x_c]) for cov in st_bar_cols))
                        fx = float(hx_peak)
                        if any(abs(fx - ex) <= 1.2 * sp_sys for ex in all_bxs):
                            continue
                        if _has_system_barline(st_bar_cols, hx_peak, rad_s, _min_ag_m):
                            all_bxs.append(fx)
                            inferred_bars.append(fx)
        # Also check right after clef/key (`ends[si]`) for paired handwritten opening/system-start meters
        # (e.g. Karam 3/4, 4/4 on theophany-kontakion--s2 and forerunner-nativity-kontakion) missed by start_sign().
        start_anchor = float(np.median([ends[si] for si in sys_sts]))
        if not any(abs(start_anchor - ex) <= 1.2 * staves[sys_sts[0]]['space'] for ex in all_bxs):
            all_bxs.append(start_anchor)
        if not all_bxs:
            continue
        cands: dict[int, list[tuple[float, float, float, float, tuple[int, int], float, float | None]]] = {si: [] for si in sys_sts}
        for si in sys_sts:
            st = staves[si]
            sp = float(st['space'])
            top, mid, bot = float(st['rows'][0]), float(st['rows'][2]), float(st['rows'][4])
            y0 = max(0, int(top - 1.10 * sp))
            y1 = min(h, int(bot + 1.10 * sp) + 1)
            if y1 - y0 < 10:
                continue
            close_v = np.ones((int(st['thick'] + 3) | 1, 1), np.uint8)
            close_h = np.ones((1, max(1, int(round(0.14 * sp)))), np.uint8)
            esize = max(3, int(round(0.72 * sp)))
            ekern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (esize, esize))
            for bx in all_bxs:
                is_start_anc = abs(bx - start_anchor) <= 1e-3
                if is_start_anc:
                    bx_use = float(ends[si])
                    x_lo = max(int(st['x0']), int(bx_use - 0.15 * sp))
                    x_hi = min(w, int(bx_use + 4.20 * sp))
                else:
                    # Require an actual barline on this staff OR close sibling alignment
                    st_bxs = [b for b in bars.get(si, ()) if abs(b - bx) <= 1.4 * sp]
                    bx_use = st_bxs[0] if st_bxs else bx
                    # Refine bx_use to exact local barline column if present on this staff.
                    r0_s, r4_s = max(0, int(round(top))), min(h - 1, int(round(bot)))
                    bx_lo_r = max(0, int(round(bx_use - 0.65 * sp)))
                    bx_hi_r = min(w, int(round(bx_use + 0.65 * sp)) + 1)
                    if bx_hi_r > bx_lo_r and r4_s > r0_s + 4:
                        b_cov = (ink_full[r0_s:r4_s + 1, bx_lo_r:bx_hi_r] > 0).mean(axis=0)
                        if float(b_cov.max()) >= 0.85:
                            bx_use = float(bx_lo_r + int(np.argmax(b_cov)))
                    x_lo = max(int(ends[si]), int(bx_use + 0.14 * sp))
                    x_hi = min(w, int(bx_use + 2.95 * sp))
                r0_s, r4_s = max(0, int(round(top))), min(h - 1, int(round(bot)))
                if x_hi <= x_lo + int(0.5 * sp):
                    continue
                if any(s['x0'] <= x_hi and s['x1'] >= x_lo for s in kept.get(si, ())):
                    continue
                raw_slice = np.ascontiguousarray(free[y0:y1, x_lo:x_hi]).copy()
                # Detach any leftover vertical barline sliver on the far-left columns of the window.
                n_edge = min(raw_slice.shape[1], max(2, int(round(0.28 * sp))))
                if n_edge > 0 and r4_s > r0_s:
                    sy0, sy1 = max(0, r0_s - y0), min(raw_slice.shape[0], r4_s - y0 + 1)
                    if sy1 > sy0:
                        edge_cov = raw_slice[sy0:sy1, :n_edge].mean(axis=0)
                        for ec in range(n_edge):
                            if edge_cov[ec] >= 0.82:
                                raw_slice[:, ec] = 0
                reg = cv2.morphologyEx(raw_slice, cv2.MORPH_CLOSE, close_v)
                nc, labs, stats, _ = cv2.connectedComponentsWithStats(reg, connectivity=8)
                keep = np.zeros_like(reg)
                for k in range(1, nc):
                    lx, ly, lw, lh, area = (int(v) for v in stats[k])
                    cy0, cy1 = y0 + ly, y0 + ly + lh - 1
                    if cy1 < top + 0.20 * sp or cy0 > bot - 0.20 * sp:
                        continue
                    if lw < 0.30 * sp and lh >= 3.2 * sp:
                        continue
                    if area < 0.12 * sp * sp:
                        continue
                    keep[labs == k] = 1
                cols = keep.any(axis=0).astype(np.uint8)
                if close_h.shape[1] > 1:
                    cols = cv2.morphologyEx(cols.reshape(1, -1), cv2.MORPH_CLOSE, close_h).ravel()
                edges = np.flatnonzero(np.diff(np.concatenate(([0], cols.astype(np.int8), [0]))))
                for a, b in zip(edges[::2], edges[1::2]):
                    w_px = int(b - a)
                    if w_px < 0.50 * sp:
                        continue
                    if w_px > 2.65 * sp:
                        break
                    gx0, gx1 = x_lo + int(a), x_lo + int(b)
                    if gx0 - bx_use > (3.2 if is_start_anc else 2.0) * sp:
                        break
                    sub = keep[:, a:b]
                    ys = np.nonzero(sub.any(axis=1))[0]
                    if len(ys) < 6:
                        continue
                    gy0, gy1 = y0 + int(ys[0]), y0 + int(ys[-1]) + 1
                    gh = (gy1 - gy0) / sp
                    if not (2.80 <= gh <= 6.20):
                        continue
                    if gy0 > top + 0.55 * sp or gy1 < bot - 0.55 * sp:
                        continue
                    thick = cv2.erode(sub.astype(np.uint8), ekern).sum() / (sp * sp)
                    if thick > 1.15:
                        break
                    # Two whole notes an octave apart leave an empty band around the middle line.
                    if not sub[max(0, int(mid - y0 - 0.60 * sp)):int(mid - y0 + 0.60 * sp) + 1].any():
                        continue
                    prof = sub[ys[0]:ys[-1] + 1].sum(axis=1)
                    if len(prof) < 10:
                        break
                    mlo = int(0.35 * len(prof))
                    mhi = max(mlo + 1, int(0.65 * len(prof)))
                    y_val = gy0 + mlo + int(np.argmin(prof[mlo:mhi]))
                    best_m = None
                    for y_sp in (int(round(mid)), y_val):
                        if y_sp <= gy0 + 4 or y_sp >= gy1 - 4:
                            continue
                        up_m = keep[ys[0]:max(ys[0] + 1, y_sp - y0), a:b]
                        dn_m = keep[min(keep.shape[0] - 1, y_sp - y0):ys[-1] + 1, a:b]
                        us = _digit_scores(up_m, ('2', '3', '4', '5', '6', '7', 'other'))
                        ds = _digit_scores(dn_m, ('2', '4', '8', 'other'))
                        if not us or not ds:
                            continue
                        if us.get('other', 0.0) > 0.15 or ds.get('other', 0.0) > 0.15:
                            continue
                        for num, den in VALID_METERS:
                            ns, ds_ = str(num), str(den)
                            if ns in us and ds_ in ds:
                                cf = 0.5 * (us[ns] + ds[ds_])
                                if us[ns] >= 0.42 and ds[ds_] >= 0.36 and (best_m is None or cf > best_m[1]):
                                    best_m = ((num, den), float(cf))
                    min_req = 0.72 if thick > 0.35 else 0.46
                    if best_m is not None and best_m[1] >= min_req and float(gx1 - 1) <= float(st['x1']) - 1.5 * sp:
                        cands[si].append((float(gx0), float(gx1 - 1), float(gy0), float(gy1 - 1),
                                          best_m[0], best_m[1], None if (is_start_anc or not _is_ep_m) else float(bx)))
                    break

        # On 3+ staff systems (e.g. 4-staff open score with stenciled/typed meters placed immediately before,
        # straddling, or after a barline across the system), also test tight pre-barline and barline-straddling
        # digit boxes when >= 2 staves agree on the exact same meter at the same system barline.
        if layers.get('_early_photocopy', False) and len(sys_sts) >= 3:
            num_free = _number_ink(layers)
            for bx in all_bxs:
                if abs(bx - start_anchor) <= 1e-3:
                    continue
                for si in sys_sts:
                    st = staves[si]
                    sp = float(st['space'])
                    _prev_idx_m = next(
                        (ci for ci, c in enumerate(cands[si]) if c[6] is not None and abs(c[6] - bx) <= 1.2 * sp),
                        None,
                    )
                    if _prev_idx_m is not None and cands[si][_prev_idx_m][5] >= 0.85:
                        continue
                    top, mid, bot = float(st['rows'][0]), float(st['rows'][2]), float(st['rows'][4])
                    y0 = max(0, int(top - 0.20 * sp))
                    y1 = min(h, int(bot + 0.20 * sp) + 1)
                    r0_s, r4_s = max(0, int(round(top))), min(h - 1, int(round(bot)))
                    st_bxs_m = [b for b in bars.get(si, ()) if abs(b - bx) <= 2.4 * sp]
                    bx_seed = min(st_bxs_m, key=lambda b: abs(b - bx)) if st_bxs_m else bx
                    bx_lo_r, bx_hi_r = max(0, int(round(bx_seed - 0.65 * sp))), min(w, int(round(bx_seed + 0.65 * sp)) + 1)
                    bx_use = float(bx_seed)
                    if bx_hi_r > bx_lo_r and r4_s > r0_s + 4:
                        b_cov = cv2.morphologyEx((ink_full[r0_s:r4_s + 1, bx_lo_r:bx_hi_r] > 0).astype(np.uint8),
                                                 cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)).mean(axis=0)
                        b_cand_cols = np.flatnonzero(b_cov >= 0.85)
                        if len(b_cand_cols):
                            best_col = min(b_cand_cols, key=lambda c_idx: abs((bx_lo_r + int(c_idx)) - float(bx_seed)))
                            bx_use = float(bx_lo_r + int(best_col))
                        elif float(b_cov.max()) >= 0.82:
                            bx_use = float(bx_lo_r + int(np.argmax(b_cov)))
                    close_v = np.ones((int(st['thick'] + 5) | 1, 1), np.uint8)
                    esize = max(3, int(round(0.68 * sp)))
                    ekern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (esize, esize))
                    best_by_mpair: dict[tuple[int, int], tuple] = {}
                    for mode_w in ('pre', 'post', 'straddle'):
                        if mode_w == 'pre':
                            x_lo = max(int(ends[si]), int(bx_use - 1.75 * sp))
                            x_hi = min(w, int(bx_use - 0.04 * sp))
                        elif mode_w == 'post':
                            x_lo = max(int(ends[si]), int(bx_use + 0.04 * sp))
                            x_hi = min(w, int(bx_use + 1.85 * sp))
                        else:
                            x_lo = max(int(ends[si]), int(bx_use - 1.05 * sp))
                            x_hi = min(w, int(bx_use + 1.15 * sp))
                        if x_hi <= x_lo + int(0.45 * sp):
                            continue
                        if any(s['x0'] <= x_hi and s['x1'] >= x_lo for s in kept.get(si, ())):
                            continue
                        raw_w = _bridge_staff_rows(num_free, ink_full, st, y0, y1, x_lo, x_hi)
                        # Strip narrow vertical barline runs near bx_use (preserving vertical strokes inside an
                        # overlapping straddling digit like '4' when digit ink flanks the barline in that half).
                        bc_rel = int(round(bx_use)) - x_lo
                        max_bw = max(3, int(round(0.36 * sp)))
                        rad_b = max(3, int(round(0.38 * sp))) if mode_w == 'straddle' else max(2, int(round(0.14 * sp)))
                        c_min = max(0, bc_rel - rad_b)
                        c_max = min(raw_w.shape[1] - 1, bc_rel + rad_b)
                        if c_min <= c_max:
                            full_b = cv2.morphologyEx((ink_full[r0_s:r4_s + 1, x_lo + c_min:x_lo + c_max + 1] > 0).astype(np.uint8),
                                                      cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)).mean(axis=0)
                            bar_cols_rel = [c_min + int(k) for k in np.flatnonzero(full_b >= 0.80)]
                            y_mid_r = int(round(mid)) - y0
                            flank_l = max(0, c_min - int(round(0.55 * sp)))
                            flank_r = min(raw_w.shape[1], c_max + 1 + int(round(0.55 * sp)))
                            up_flank = (mode_w == 'straddle') and (
                                raw_w[max(0, int(0.35 * sp)):max(1, y_mid_r - int(0.18 * sp)), flank_l:c_min].sum()
                                + raw_w[max(0, int(0.35 * sp)):max(1, y_mid_r - int(0.18 * sp)), min(raw_w.shape[1], c_max + 1):flank_r].sum()
                            ) >= int(0.18 * sp * sp)
                            dn_flank = (mode_w == 'straddle') and (
                                raw_w[min(raw_w.shape[0] - 1, y_mid_r + int(0.18 * sp)):max(1, raw_w.shape[0] - int(0.35 * sp)), flank_l:c_min].sum()
                                + raw_w[min(raw_w.shape[0] - 1, y_mid_r + int(0.18 * sp)):max(1, raw_w.shape[0] - int(0.35 * sp)), min(raw_w.shape[1], c_max + 1):flank_r].sum()
                            ) >= int(0.18 * sp * sp)
                            for ry in range(raw_w.shape[0]):
                                gy_r = y0 + ry
                                if up_flank and (top + 0.25 * sp <= gy_r <= mid - 0.20 * sp):
                                    continue
                                if dn_flank and (mid + 0.20 * sp <= gy_r <= bot - 0.25 * sp):
                                    continue
                                row_a = raw_w[ry]
                                for bc_try in bar_cols_rel:
                                    if not row_a[bc_try]:
                                        continue
                                    lx_b = bc_try
                                    while lx_b > 0 and row_a[lx_b - 1] and (bc_try - lx_b) <= max_bw:
                                        lx_b -= 1
                                    rx_b = bc_try
                                    while rx_b + 1 < raw_w.shape[1] and row_a[rx_b + 1] and (rx_b - lx_b) <= max_bw:
                                        rx_b += 1
                                    if rx_b - lx_b + 1 <= max_bw:
                                        row_a[lx_b:rx_b + 1] = 0
                        reg = cv2.morphologyEx(raw_w, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
                        nc, labs, stats, _ = cv2.connectedComponentsWithStats(reg, connectivity=8)
                        keep = np.zeros_like(reg)
                        for k in range(1, nc):
                            lx, ly, lw, lh, area = (int(v) for v in stats[k])
                            cy0, cy1 = y0 + ly, y0 + ly + lh - 1
                            if cy1 < top + 0.20 * sp or cy0 > bot - 0.20 * sp or area < 0.08 * sp * sp:
                                continue
                            if lw < 0.30 * sp and lh >= 3.2 * sp:
                                continue
                            keep[labs == k] = 1
                        cols = keep.any(axis=0).astype(np.uint8)
                        k_h = max(1, int(round(0.16 * sp)))
                        if k_h > 1:
                            cols = cv2.morphologyEx(cols.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, k_h), np.uint8)).ravel()
                        edges = np.flatnonzero(np.diff(np.concatenate(([0], cols.astype(np.int8), [0]))))
                        if not len(edges):
                            continue
                        spans_try: list[tuple[int, int]] = []
                        if mode_w == 'pre':
                            a0, b0 = int(edges[-2]), int(edges[-1])
                            spans_try.append((a0, b0))
                            if (b0 - a0) > 1.40 * sp:
                                spans_try.append((max(a0, b0 - int(round(1.12 * sp))), b0))
                        elif mode_w == 'post':
                            a0, b0 = int(edges[0]), int(edges[1])
                            spans_try.append((a0, b0))
                            if (b0 - a0) > 1.40 * sp:
                                spans_try.append((a0, min(b0, a0 + int(round(1.12 * sp)))))
                        else:
                            bc_rel = int(round(bx_use)) - x_lo
                            for a0, b0 in zip(edges[::2], edges[1::2]):
                                if a0 - int(0.35 * sp) <= bc_rel <= b0 + int(0.35 * sp):
                                    spans_try.append((int(a0), int(b0)))
                        for a, b in spans_try:
                            w_px = b - a
                            gx0, gx1 = x_lo + a, x_lo + b
                            if not (0.42 * sp <= w_px <= 1.75 * sp):
                                continue
                            if mode_w == 'pre' and bx_use - gx1 > 0.75 * sp:
                                continue
                            if mode_w == 'post' and gx0 - bx_use > 0.95 * sp:
                                continue
                            sub = keep[:, a:b]
                            ys = np.nonzero(sub.any(axis=1))[0]
                            if len(ys) < 8:
                                continue
                            gy0, gy1 = y0 + int(ys[0]), y0 + int(ys[-1]) + 1
                            _top_lim_g = 1.45 if mode_w == 'pre' else 0.88
                            if not (2.40 <= (gy1 - gy0) / sp <= 4.65) or gy0 > top + _top_lim_g * sp or gy1 < bot - 0.88 * sp:
                                continue
                            if cv2.erode(sub.astype(np.uint8), ekern).sum() / (sp * sp) > 0.14:
                                continue
                            prof_s = sub[ys[0]:ys[-1] + 1].sum(axis=1)
                            y_cands = [int(round(mid))]
                            if len(prof_s) >= 10:
                                mlo_s = int(0.30 * len(prof_s))
                                mhi_s = max(mlo_s + 1, int(0.70 * len(prof_s)))
                                y_val_s = gy0 + mlo_s + int(np.argmin(prof_s[mlo_s:mhi_s]))
                                if abs(y_val_s - int(round(mid))) >= 2:
                                    y_cands.append(y_val_s)
                            for y_sp in y_cands:
                                if y_sp <= gy0 + 4 or y_sp >= gy1 - 4:
                                    continue
                                up_m = keep[ys[0]:max(ys[0] + 1, y_sp - y0), a:b]
                                dn_m = keep[min(keep.shape[0] - 1, y_sp - y0):ys[-1] + 1, a:b]
                                us = _digit_scores(up_m, ('2', '3', '4', '5', '6', '7', 'other'))
                                ds = _digit_scores(dn_m, ('2', '4', '8', 'other'))
                                if not us or not ds or us.get('other', 0.0) > 0.18 or ds.get('other', 0.0) > 0.18:
                                    continue
                                for num, den in VALID_METERS:
                                    ns, ds_ = str(num), str(den)
                                    if ns in us and ds_ in ds and us[ns] >= 0.45 and ds[ds_] >= 0.40:
                                        cf = 0.5 * (us[ns] + ds[ds_])
                                        mp_k = (num, den)
                                        if cf >= 0.65 and (mp_k not in best_by_mpair or cf > best_by_mpair[mp_k][5]):
                                            best_by_mpair[mp_k] = (float(gx0), float(gx1 - 1), float(gy0), float(gy1 - 1),
                                                                   mp_k, float(cf), float(bx))
                    _max_mp_cf = max((b[5] for b in best_by_mpair.values()), default=0.0)
                    for mp_k, box_k in best_by_mpair.items():
                        if box_k[5] < _max_mp_cf - 0.15:
                            continue
                        ex_i = next(
                            (ci for ci, c in enumerate(cands[si])
                             if c[4] == mp_k and c[6] is not None and abs(c[6] - bx) <= 1.2 * sp),
                            None,
                        )
                        if ex_i is not None:
                            if box_k[5] > cands[si][ex_i][5]:
                                cands[si][ex_i] = box_k
                        else:
                            cands[si].append(box_k)

        # Deduplicate per (si, anc_bx) by choosing the meter pair with highest cross-staff agreement
        # (n_staves_agree, sum_cf) before creating kept[] entries.
        for si in sys_sts:
            sp = float(staves[si]['space'])
            mates = [j for j in sys_sts if j != si]
            # Group anchored candidates by anc_bx; non-anchored stay verbatim.
            best_cands_si: list[tuple] = []
            anc_groups: dict[float, list[tuple]] = {}
            for c_item in cands[si]:
                if c_item[6] is None:
                    best_cands_si.append(c_item)
                else:
                    matched_k = next((ak for ak in anc_groups if abs(ak - c_item[6]) <= 1.2 * sp), None)
                    anc_groups.setdefault(matched_k if matched_k is not None else c_item[6], []).append(c_item)
            for grp in anc_groups.values():
                if len(grp) == 1:
                    best_cands_si.append(grp[0])
                else:
                    def _cons_key(c_item: tuple) -> tuple[int, float]:
                        mx_c, gx_c, mp_c, cf_c = float(c_item[6]), 0.5 * (c_item[0] + c_item[1]), c_item[4], float(c_item[5])
                        agree_sts = 1
                        tot_cf = cf_c
                        for j in mates:
                            best_mcf = max(
                                (float(mc[5]) for mc in cands[j]
                                 if mc[4] == mp_c
                                 and abs((mc[6] if mc[6] is not None else 0.5 * (mc[0] + mc[1])) - mx_c) <= 2.3 * sp
                                 and abs(0.5 * (mc[0] + mc[1]) - gx_c) <= 2.3 * sp),
                                default=0.0,
                            )
                            if best_mcf > 0.0 and max(cf_c, best_mcf) >= 0.65:
                                agree_sts += 1
                                tot_cf += best_mcf
                        return (agree_sts, tot_cf)
                    best_cands_si.append(max(grp, key=_cons_key))
            cands[si] = best_cands_si

        for si in sys_sts:
            sp = float(staves[si]['space'])
            mates = [j for j in sys_sts if j != si]
            for gx0, gx1, gy0, gy1, m_pair, cf, anc_bx in cands[si]:
                mx = anc_bx if anc_bx is not None else 0.5 * (gx0 + gx1)
                paired_ok = False
                exact_mate = False
                for j in mates:
                    for mgx0, mgx1, _, _, mm_pair, mcf, manc_bx in cands[j]:
                        mmx = manc_bx if manc_bx is not None else 0.5 * (mgx0 + mgx1)
                        if abs(mmx - mx) <= 2.3 * sp and abs(0.5 * (mgx0 + mgx1) - 0.5 * (gx0 + gx1)) <= 2.3 * sp:
                            if mm_pair == m_pair and max(cf, mcf) >= 0.65:
                                # The meter can hide a barline from the first scan on both staves.
                                if not _is_ep_m and len(sys_sts) == 2 and min(cf, mcf) >= 0.65:
                                    anc_bx = next((x for x in inferred_bars
                                                   if 0 < min(gx0, mgx0) - x and max(gx0, mgx0) - x <= 0.65 * sp), None)
                                paired_ok = True
                                exact_mate = True
                                break
                            if anc_bx is None and (
                                ((mm_pair[0] == m_pair[0]) and max(cf, mcf) >= 0.72)
                                or ((mm_pair[1] == m_pair[1]) and min(cf, mcf) >= 0.84)
                            ):
                                paired_ok = True
                                break
                    if paired_ok and exact_mate:
                        break
                if paired_ok:
                    is_tall = (gy1 - gy0) > 4.45 * sp and anc_bx is None
                    cand = {'x0': gx0, 'x1': gx1, 'y_top': gy0, 'y_bot': gy1,
                            **({'oversized': True} if is_tall else {'paired_mid': True})}
                    if anc_bx is not None and exact_mate:
                        cand['parsed_meter'] = (m_pair[0], m_pair[1], None)
                        cand['parsed_conf'] = float(cf)
                        cand['meter_x'] = float(anc_bx + 0.22 * sp)
                    if _apart(cand, kept[si]):
                        if not _is_ep_m and anc_bx is not None:
                            bars[si] = sorted([*bars.get(si, ()), anc_bx])
                        kept[si] = sorted(kept[si] + [cand], key=lambda s: s['x0'])

        # On 3+ staff systems, when >= 2 staves confirm an exact paired mid-score meter change at a system
        # barline, propagate that mid-score time-signature span to any sibling staff in the system whose digits
        # fused too heavily into the barline/staff lines (suppressing phantom digit noteheads on that staff).
        if layers.get('_early_photocopy', False) and len(sys_sts) >= 3:
            for bx in all_bxs:
                if abs(bx - start_anchor) <= 1e-3:
                    continue
                hit_signs: list[tuple[int, dict, float]] = []
                for si in sys_sts:
                    sp_i = float(staves[si]['space'])
                    st_bxs_i = [b for b in bars.get(si, ()) if abs(b - bx) <= 2.4 * sp_i]
                    bx_i = float(min(st_bxs_i, key=lambda b: abs(b - bx))) if st_bxs_i else float(bx)
                    for sg in kept.get(si, ()):
                        if sg.get('paired_mid') and sg.get('parsed_meter') and abs(float(sg.get('meter_x', -1e9)) - (bx + 0.22 * sp_i)) <= 1.5 * sp_i:
                            hit_signs.append((si, sg, bx_i))
                            break
                if len(hit_signs) >= 2 and len({sg['parsed_meter'][:2] for _, sg, _ in hit_signs}) == 1:
                    dx0_med = float(np.median([float(sg['x0']) - bx_i for _, sg, bx_i in hit_signs]))
                    dx1_med = float(np.median([float(sg['x1']) - bx_i for _, sg, bx_i in hit_signs]))
                    pm_val = hit_signs[0][1]['parsed_meter']
                    pm_cf = max(float(sg.get('parsed_conf', 0.65)) for _, sg, _ in hit_signs)
                    hit_sis = {si for si, _, _ in hit_signs}
                    for si_f in sys_sts:
                        if si_f in hit_sis:
                            continue
                        st_f = staves[si_f]
                        sp_f = float(st_f['space'])
                        st_bxs_f = [b for b in bars.get(si_f, ()) if abs(b - bx) <= 2.4 * sp_f]
                        bx_f = float(min(st_bxs_f, key=lambda b: abs(b - bx))) if st_bxs_f else float(bx)
                        gx0_f = max(float(ends[si_f]), bx_f + dx0_med)
                        gx1_f = min(float(w - 1), bx_f + dx1_med)
                        if gx1_f <= gx0_f + 0.35 * sp_f:
                            continue
                        cand_f = {
                            'x0': gx0_f, 'x1': gx1_f,
                            'y_top': float(st_f['rows'][0]), 'y_bot': float(st_f['rows'][4]),
                            'paired_mid': True,
                            'parsed_meter': pm_val,
                            'parsed_conf': pm_cf,
                            'meter_x': float(bx + 0.22 * sp_f),
                        }
                        if _apart(cand_f, kept[si_f]):
                            kept[si_f] = sorted(kept[si_f] + [cand_f], key=lambda s: s['x0'])


# ----------------------------------------------------------------------------------------------------------------
# Time signature reading: classify numerator, denominator, common time (C), and cut time (C|).

_DIGIT_FONTS = (
    '/usr/share/fonts/noto/NotoSerif-Bold.ttf',
    '/usr/share/fonts/liberation/LiberationSerif-Bold.ttf',
    '/usr/share/fonts/noto/NotoSerif-Regular.ttf',
    '/usr/share/fonts/noto/NotoMusic-Regular.ttf',
)
_SMUFL_DIGITS = {
    '2': '\U0001D100',  # fallback only if font lacks standard digits; serif fonts use ASCII
}
VALID_METERS = {
    (2, 2), (3, 2), (4, 2),
    (1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (7, 4),
    (3, 8), (6, 8), (7, 8), (9, 8), (12, 8),
}
_DIGIT_HOLES = {'2': 0, '3': 0, '4': 1, '5': 0, '6': 1, '8': 2, '9': 1, '12': 0}


def _normalize_glyph(mask: np.ndarray, size: int = 24) -> np.ndarray | None:
    """Tight-crops a binary glyph mask and centers it inside a size x size float32 square."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 6:
        return None
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = crop.shape
    scale = (size - 4) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size), np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return out


def _closed_hole_count(mask: np.ndarray) -> int:
    """Counts interior paper holes in a binary glyph mask."""
    if mask.size == 0:
        return 0
    pad = np.pad((mask == 0).astype(np.uint8), 1, constant_values=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pad, connectivity=4)
    outside = labels[0, 0]
    min_area = max(3, int(0.015 * mask.shape[0] * mask.shape[1]))
    return sum(1 for k in range(1, count) if k != outside and stats[k, cv2.CC_STAT_AREA] >= min_area)


@lru_cache(maxsize=1)
def _digit_templates() -> dict[str, list[np.ndarray]]:
    """Builds multi-font normalized 24x24 templates for time-signature digits."""
    templates: dict[str, list[np.ndarray]] = {d: [] for d in ('2', '3', '4', '5', '6', '8', '9', '12')}
    try:
        from PIL import Image, ImageDraw, ImageFont
        available = [p for p in _DIGIT_FONTS[:3] if Path(p).exists()]
        for font_path in available:
            font = ImageFont.truetype(font_path, 48)
            for digit in templates:
                img = Image.new('L', (96, 96), 255)
                draw = ImageDraw.Draw(img)
                draw.text((48, 48), digit, font=font, fill=0, anchor='mm')
                arr = (np.array(img) < 180).astype(np.uint8)
                norm = _normalize_glyph(arr)
                if norm is not None:
                    templates[digit].append(norm)
                    # Add a slightly bolded variant for heavy prints and scans.
                    bold = cv2.dilate(arr, np.ones((3, 3), np.uint8))
                    nb = _normalize_glyph(bold)
                    if nb is not None:
                        templates[digit].append(nb)
    except Exception:
        pass
    # Always include clean OpenCV Hershey fallback templates so zero external font is required.
    for font_id in (cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX):
        for digit in templates:
            canvas = np.zeros((96, 96), np.uint8)
            cv2.putText(canvas, digit, (14, 72), font_id, 2.0, 1, 4, cv2.LINE_AA)
            norm = _normalize_glyph(canvas)
            if norm is not None:
                templates[digit].append(norm)
    return templates


def _bridge_staff_rows(free: np.ndarray, ink: np.ndarray, staff: dict,
                       y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Bridges vertical staff-line breaks only in a narrow 2-3 px band around each staff line."""
    crop = np.ascontiguousarray(free[y0:y1, x0:x1]).astype(np.uint8)
    out = crop.copy()
    h, w = crop.shape
    half = max(1, min(3, int(round(staff['thick'] / 2.0))))
    for row in staff['rows']:
        ry = int(round(row)) - y0
        r0 = max(0, ry - half)
        r1 = min(h, ry + half + 1)
        if r0 <= 0 or r1 >= h:
            continue
        above = crop[max(0, r0 - 2):r0, :].any(axis=0)
        below = crop[r1:min(h, r1 + 2), :].any(axis=0)
        cols = above & below
        if cols.any():
            out[r0:r1, cols] = np.maximum(out[r0:r1, cols], (ink[y0 + r0:y0 + r1, x0:x1][:, cols] > 0).astype(np.uint8))
    return out


def _flat_top_five(crop: np.ndarray) -> bool:
    """A printed five has a flat top, an open upper right corner, and a round base."""
    h, w = crop.shape
    return (h >= 12 and w >= 8 and crop[:h // 6].mean(axis=1).max() > 0.75
            and crop[:h // 4, :w // 4].mean() > 0.55
            and crop[h // 4:h // 3, w // 2:].mean() < 0.25
            and crop[h // 2:, 4 * w // 5:].mean() > 0.4)


def _one_above_four(upper: np.ndarray, lower: np.ndarray) -> bool:
    """Check for a narrow one centered above a wider four."""
    y, x = np.nonzero(upper)
    ly, lx = np.nonzero(lower)
    if not len(x) or not len(lx):
        return False
    digit = upper[y.min():y.max() + 1, x.min():x.max() + 1]
    height, width = digit.shape
    base = lx.max() - lx.min() + 1
    if (height < 8 or not 0.3 * height <= width <= 0.75 * height or width > 0.8 * base
            or abs(x.mean() - lx.mean()) > 0.2 * base):
        return False
    # The long vertical stroke distinguishes one from seven. A four has a crossbar to the left.
    upright = (digit.mean(axis=0) >= 0.8).mean()
    left = digit[:, :max(1, round(0.2 * width))]
    return bool(upright >= 0.25 and left[:height // 2].any()
                and not left[round(0.55 * height):round(0.8 * height)].any())


def _seven(crop: np.ndarray, *, touches_line: bool = False) -> bool:
    """Check the wide top and the narrow diagonal that ends near the center of a seven."""
    h, w = crop.shape
    if h < 10 or w < 7 or not 0.5 < w / h < 1.1:
        return False
    top = crop[:round(h * 0.28)]
    middle = crop[round(h * 0.40):round(h * 0.60)]
    foot = crop[round(h * 0.77):]
    if top.any(axis=0).mean() < 0.9 or top.mean() < 0.32 or not 0.08 < middle.mean() < 0.4:
        return False
    # A two has a wide base. A nine returns to the left edge.
    xs = np.nonzero(foot)[1]
    # The last row can include ink from the middle staff line. Keep both outside limits on the full foot.
    span = np.nonzero(foot[:-1])[1] if touches_line else xs
    return (len(span) > 0 and xs.min() > 0.1 * w and xs.max() < 0.83 * w
            and np.ptp(span) < 0.55 * w and crop.any(axis=1).mean() > 0.9
            and np.nonzero(middle)[1].mean() - xs.mean() > 0.075 * w)


def _digit_scores(mask: np.ndarray, allowed: tuple[str, ...]) -> dict[str, float]:
    """Scores each allowed time-signature digit using multi-font templates, topology cues, and local TimeNet."""
    norm = _normalize_glyph(mask)
    if norm is None:
        return {}
    ys, xs = np.nonzero(mask)
    aspect = (xs.max() - xs.min() + 1) / max(1.0, ys.max() - ys.min() + 1)
    crop_bin = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    holes = _closed_hole_count(crop_bin.astype(np.uint8))
    vec = norm.ravel()
    vec = vec - vec.mean()
    vnorm = float(np.linalg.norm(vec))
    if vnorm < 1e-6:
        return {}
    vec /= vnorm
    templates = _digit_templates()
    # Measure topological cues: left openness, right continuity, flat bottom bar (2 vs 3), and bottom-left lobe.
    ch, cw = crop_bin.shape
    left_mid = float(crop_bin[int(0.25 * ch):max(int(0.25 * ch) + 1, int(0.75 * ch)), :max(1, int(0.32 * cw))].any(axis=1).mean())
    right_mid = float(crop_bin[int(0.25 * ch):max(int(0.25 * ch) + 1, int(0.75 * ch)), max(0, int(0.68 * cw)):].any(axis=1).mean())
    right_upper = float(crop_bin[int(0.22 * ch):max(int(0.22 * ch) + 1, int(0.48 * ch)), max(0, int(0.65 * cw)):].any(axis=1).mean())
    right_lower = float(crop_bin[int(0.55 * ch):max(int(0.55 * ch) + 1, int(0.85 * ch)), max(0, int(0.65 * cw)):].any(axis=1).mean())
    mid_right_lower = float(crop_bin[int(0.55 * ch):max(int(0.55 * ch) + 1, int(0.78 * ch)), max(0, int(0.68 * cw)):].mean())
    bottom_bar = float(crop_bin[int(0.80 * ch):, :].any(axis=0).mean())
    bottom_left = float(crop_bin[int(0.68 * ch):, :max(1, int(0.42 * cw))].mean())
    flat_two = holes == 0 and bottom_bar >= 0.85 and mid_right_lower < 0.42
    scores: dict[str, float] = {}
    for digit in allowed:
        if digit == '7':
            if _seven(crop_bin, touches_line=bool(mask[-1].any())):
                scores[digit] = 0.95
            continue
        if digit == '12' and aspect < 0.95:
            continue
        if digit != '12' and aspect > 1.45:
            continue
        best_t = -1.0
        for tpl in templates.get(digit, ()):
            tv = tpl.ravel()
            tv = tv - tv.mean()
            tnorm = float(np.linalg.norm(tv))
            if tnorm > 1e-6:
                score = float(np.dot(vec, tv / tnorm))
                if score > best_t:
                    best_t = score
        # Apply shape-structure cues for holes, 3 vs 6 openness, 2 vs 3 bottom bar, and 3 vs 4 bottom-left.
        want_holes = _DIGIT_HOLES.get(digit, 0)
        if holes == want_holes:
            best_t += 0.04
        elif abs(holes - want_holes) >= 2:
            best_t -= 0.08
        if digit == '2':
            if flat_two:
                best_t += 0.05
        elif digit == '3':
            if bottom_left < 0.35:
                best_t -= 0.14
            elif holes == 0 and left_mid < 0.72 and right_mid >= 0.85 and right_lower >= 0.75:
                best_t += 0.12
            elif holes == 0 and not flat_two and left_mid < 0.96 and right_mid >= 0.90 and right_upper >= 0.85 and right_lower >= 0.75:
                best_t += 0.08
            elif left_mid >= 0.98 and holes >= 1:
                best_t -= 0.10
        elif digit == '5' and best_t >= 0.65 and _flat_top_five(crop_bin):
            best_t += 0.15
        elif digit == '6':
            if left_mid >= 0.95 and holes >= 1:
                best_t += 0.08
                if right_upper <= 0.75:
                    best_t += 0.04
            elif holes == 0 and right_mid >= 0.90 and right_upper >= 0.85:
                best_t -= 0.14
            elif left_mid < 0.65:
                best_t -= 0.12
        elif digit == '4':
            if bottom_left <= 0.38 and right_mid >= 0.80:
                best_t += 0.06
            elif bottom_left >= 0.60:
                best_t -= 0.08
        scores[digit] = best_t
    if not scores:
        return {}
    best_digit = max(scores, key=lambda d: scores[d])
    best_score = scores[best_digit]
    # Blend multi-font template matching with local offline TimeNet when neural models are enabled.
    try:
        from . import headnet
        from .classify import classify_time_crop
        tn_label, tn_prob = classify_time_crop(mask) if headnet.weights() is not None else (None, 0.0)
    except Exception:
        tn_label, tn_prob = None, 0.0
    if tn_label in scores and tn_prob >= 0.60:
        block_override = (
            (best_digit == '4' and tn_label == '3' and bottom_left <= 0.40)
            or (best_digit == '3' and tn_label == '6' and holes == 0 and right_mid >= 0.90 and right_upper >= 0.85)
            or (best_digit == '5' and tn_label == '6' and _flat_top_five(crop_bin))
            or (best_digit == '4' and best_score >= 0.75 and tn_label == '3')
        )
        if tn_label == best_digit:
            scores[tn_label] = max(scores[tn_label], tn_prob)
        elif not block_override:
            scores[tn_label] = scores[tn_label] + 0.16 * tn_prob
            if tn_prob >= 0.88 and best_score < 0.78:
                scores[tn_label] = max(scores[tn_label], tn_prob)
    return scores


def _classify_digit(mask: np.ndarray, allowed: tuple[str, ...]) -> tuple[str | None, float]:
    """Classifies a single time-signature number mask against multi-font templates and local TimeNet."""
    scores = _digit_scores(mask, allowed)
    if not scores:
        return None, 0.0
    best_digit = max(scores, key=lambda d: scores[d])
    return best_digit, scores[best_digit]


def read_meter(layers: dict, staff: dict, sign: dict) -> tuple[tuple[int, int, str | None] | None, float]:
    """Reads a detected time-signature box as ((beats, beat_type, symbol), confidence).

    Returns ((4, 4, 'common'), conf) for C, ((2, 2, 'cut'), conf) for cut time,
    or ((num, den, None), conf) for stacked numbers.
    """
    space, rows = staff['space'], staff['rows']
    if sign.get('common'):
        if sign.get('cut'):
            return (2, 2, 'cut'), 0.95
        # Check for a vertical cut-time slash extending over and under the C arc (expanding left for split C|).
        free = _free(layers)
        y0 = max(0, int(rows[0] - 0.8 * space))
        y1 = min(free.shape[0], int(rows[4] + 0.8 * space) + 1)
        close_k = np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8)
        for left_pad in (0.0, 0.8 * space):
            x0 = max(0, int(sign['x0'] - left_pad) - 1)
            x1 = min(free.shape[1], int(sign['x1']) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = cv2.morphologyEx(np.ascontiguousarray(free[y0:y1, x0:x1]), cv2.MORPH_CLOSE, close_k)
            ys_all = np.nonzero(crop.any(axis=1))[0]
            if not len(ys_all):
                continue
            c_high = (ys_all[-1] - ys_all[0] + 1) / space
            c_mid = (y0 + (ys_all[0] + ys_all[-1]) / 2.0 - rows[2]) / space
            mid_x0 = int(0.28 * (x1 - x0))
            mid_x1 = max(mid_x0 + 1, int(0.76 * (x1 - x0)))
            col_span = crop[ys_all[0]:ys_all[-1] + 1, mid_x0:mid_x1].mean(axis=0)
            if 2.55 <= c_high <= 3.65 and abs(c_mid) <= 0.55 and len(col_span) and float(col_span.max()) >= 0.82:
                # Verify the vertical slash stands inside the C rather than an attached lyric below the bottom line.
                if _cut_stroke(crop[ys_all[0]:ys_all[-1] + 1], space):
                    return (2, 2, 'cut'), 0.90
        return (4, 4, 'common'), 0.90

    free = _free(layers)
    if sign.get('parsed_meter') is not None:
        return sign['parsed_meter'], float(sign.get('parsed_conf', 0.75))
    ink = layers['ink']
    h, w = free.shape
    x0 = max(0, int(sign['x0']) - 1)
    x1 = min(w, int(sign['x1']) + 2)
    top, mid, bot = rows[0], rows[2], rows[4]
    y_mid = int(round(mid))
    if sign.get('oversized', sign.get('paired_mid')) and 'y_top' in sign and 'y_bot' in sign:
        y_top = max(0, int(sign['y_top']) - 2)
        y_bot = min(h, int(sign['y_bot']) + 3)
    else:
        y_top = max(0, int(top - 0.35 * space))
        y_bot = min(h, int(bot + 0.35 * space) + 1)
    if x1 - x0 < 3 or y_mid <= y_top + 2 or y_bot <= y_mid + 2:
        return None, 0.0
    # Guard against toner-filled cut-time C| misclassified as stacked digits (e.g. 6/8) by loose time_signs().
    if layers.get('_early_photocopy', True) and not sign.get('oversized') and not sign.get('paired_mid') and 1.15 * space <= (x1 - x0) <= 2.45 * space:
        cy0 = max(0, int(top - 0.85 * space))
        cy1 = min(h, int(bot + 0.85 * space) + 1)
        num_ink = _number_ink(layers)
        c_reg = cv2.morphologyEx(np.ascontiguousarray(num_ink[cy0:cy1, x0:x1]), cv2.MORPH_CLOSE,
                                 np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8))
        c_ys = np.nonzero(c_reg.any(axis=1))[0]
        if len(c_ys) >= 8:
            c_box = c_reg[int(c_ys[0]):int(c_ys[-1]) + 1]
            c_gh = c_box.shape[0] / space
            c_mid = (cy0 + 0.5 * (int(c_ys[0]) + int(c_ys[-1])) - mid) / space
            if 2.45 <= c_gh <= 4.35 and abs(c_mid) <= 0.35 and _cut_stroke(c_box, space) and _waist(c_box) / space <= -0.15:
                sc_cut = _digit_scores(c_box.astype(np.uint8), ('C', 'cut', 'other'))
                if sc_cut.get('cut', 0.0) >= 0.88 and sc_cut.get('other', 0.0) <= 0.15:
                    return (2, 2, 'cut'), float(sc_cut['cut'])
    upper = _bridge_staff_rows(free, ink, staff, y_top, y_mid, x0, x1)
    lower = _bridge_staff_rows(free, ink, staff, y_mid, y_bot, x0, x1)
    u_scores = _digit_scores(upper, ('2', '3', '4', '5', '6', '7', '9', '12'))
    l_scores = _digit_scores(lower, ('2', '4', '8'))
    if not u_scores or not l_scores:
        return None, 0.0
    # TimeNet has no class for a single one. Check its shape only above a recognized four.
    if max(l_scores, key=l_scores.get) == '4' and l_scores['4'] >= 0.5 and _one_above_four(upper, lower):
        u_scores = {'1': 0.95}
    best_pair = None
    best_conf = -1.0
    for num, den in VALID_METERS:
        ns, ds = str(num), str(den)
        if ns in u_scores and ds in l_scores:
            conf = 0.5 * (u_scores[ns] + l_scores[ds])
            if conf > best_conf:
                best_pair, best_conf = (num, den), conf
    if best_pair is None or best_conf < 0.35:
        return None, 0.0
    return (best_pair[0], best_pair[1], None), best_conf


_BAR_LENGTH_METERS: dict[Fraction, tuple[int, int, str | None]] = {
    Fraction(3, 2): (3, 8, None),
    Fraction(2): (2, 4, None),
    Fraction(3): (3, 4, None),
    Fraction(4): (4, 4, None),
    Fraction(5): (5, 4, None),
    Fraction(6): (3, 2, None),
}


def infer_opening_meter(bar_lengths) -> tuple[int, int, str | None] | None:
    """Infers an opening time signature from bar durations on excerpt pages without a printed opening meter.

    Returns (beats, beat_type, None) when a standard meter accounts for at least half of two or more bars,
    or None when bars are empty or irregular.
    """
    vals: list[Fraction] = []
    for raw in (bar_lengths or ()):
        if raw is None:
            continue
        length = Fraction(raw).limit_denominator(16)
        if length > 0:
            vals.append(length)
    if len(vals) < 2:
        return None
    counts = Counter(vals)
    first_pos = {}
    for pos, length in enumerate(vals):
        first_pos.setdefault(length, pos)
    best_len = max(counts, key=lambda length: (counts[length], -first_pos[length]))
    if counts[best_len] < 2 or counts[best_len] / len(vals) < 0.5:
        return None
    return _BAR_LENGTH_METERS.get(best_len)


def _probe_sys0_meter(layers: dict, starts: list[dict], ends: list[float]) -> tuple[int, int, str | None] | None:
    """Offline TimeNet fallback for handwritten/touched opening time signatures on System 0 staves
    when rule-based box finders (start_sign/bold_commons/time_signs) find no opening meter."""
    from . import classify, headnet
    if headnet.weights() is None or classify.load_time_weights() is None:
        return None
    staves = layers['staves']
    sys0 = [idx for idx, staff in enumerate(staves) if staff['system'] == 0]
    if not sys0:
        return None
    free = _free(layers)
    ink = layers['ink']
    h, w = free.shape
    votes: dict[tuple[int, int, str | None], list[float]] = {}
    for idx in sys0:
        staff = staves[idx]
        sp = float(staff['space'])
        rows = staff['rows']
        sr = starts[idx]
        if sr.get('time') is not None:
            x_lo = max(int(staff['x0'] + 1.2 * sp), int(sr['time']['x0'] - 0.3 * sp))
        elif sr.get('clef'):
            x_lo = max(int(staff['x0'] + 1.2 * sp), int(sr.get('end', sr['x1']) - 0.3 * sp))
        else:
            x_lo = max(int(staff['x0'] + 1.2 * sp), int(ends[idx] - 1.2 * sp))
        x_hi = min(w - 1, int(max(ends[idx], x_lo) + 5.5 * sp))
        if x_hi <= x_lo + int(0.5 * sp):
            continue
        y0 = max(0, int(rows[0] - 0.45 * sp))
        y1 = min(h, int(rows[4] + 0.45 * sp) + 1)
        yc0 = max(0, int(rows[0] + 0.15 * sp))
        yc1 = min(h, int(rows[4] - 0.15 * sp) + 1)
        best: tuple[tuple[int, int, str | None], float] | None = None

        def _score_common_box(bx0_c: int, bx1_c: int, min_c: float, max_other: float = 0.18) -> None:
            nonlocal best
            # Test both strict in-staff band (avoids under-staff <o> ison / over-staff title) and full band (for tall cut-time slash).
            for ty0, ty1 in ((yc0, yc1), (y0, y1)):
                sub_c = free[ty0:ty1, bx0_c:bx1_c]
                ysc = np.nonzero(sub_c.any(axis=1))[0]
                if not len(ysc):
                    continue
                ghc = (ysc[-1] - ysc[0] + 1) / sp
                if not (1.35 <= ghc <= 4.85):
                    continue
                gy0 = max(0, ty0 + int(ysc[0]) - 1)
                gy1 = min(h, ty0 + int(ysc[-1]) + 2)
                mc = _bridge_staff_rows(free, ink, staff, gy0, gy1, bx0_c, bx1_c)
                sc_c = _digit_scores(mc, ('C', 'cut', 'other'))
                if sc_c.get('other', 0.0) > max_other:
                    continue
                if sc_c.get('cut', 0.0) >= min_c:
                    cand = ((2, 2, 'cut'), float(sc_c['cut']))
                    if best is None or cand[1] > best[1]:
                        best = cand
                elif sc_c.get('C', 0.0) >= min_c and ghc <= 3.60:
                    cand = ((4, 4, 'common'), float(sc_c['C']))
                    if best is None or cand[1] > best[1]:
                        best = cand

        def _score_stacked_box(bx0_s: int, bx1_s: int, by0_s: int, by1_s: int,
                               min_each: float, min_avg: float, max_other: float = 0.28) -> None:
            nonlocal best
            sub = free[by0_s:by1_s, bx0_s:bx1_s]
            ys = np.nonzero(sub.any(axis=1))[0]
            if not len(ys):
                return
            gh = (ys[-1] - ys[0] + 1) / sp
            if not (2.00 <= gh <= 4.95):
                return
            gy0 = max(0, by0_s + int(ys[0]) - 1)
            gy1 = min(h, by0_s + int(ys[-1]) + 2)
            prof = sub[ys[0]:ys[-1] + 1].sum(axis=1)
            mid_lo = int(0.32 * len(prof))
            mid_hi = max(mid_lo + 1, int(0.68 * len(prof)))
            y_val = gy0 + mid_lo + int(np.argmin(prof[mid_lo:mid_hi]))
            for y_split in (int(round(rows[2])), y_val):
                if y_split <= gy0 + 3 or y_split >= gy1 - 3:
                    continue
                up = _bridge_staff_rows(free, ink, staff, gy0, y_split, bx0_s, bx1_s)
                dn = _bridge_staff_rows(free, ink, staff, y_split, gy1, bx0_s, bx1_s)
                us = _digit_scores(up, ('2', '3', '4', '5', '6', '7', '9', '12', 'other'))
                ds = _digit_scores(dn, ('2', '4', '8', 'other'))
                if us.get('other', 0.0) > max_other or ds.get('other', 0.0) > max_other:
                    continue
                for num, den in VALID_METERS:
                    ns, d_s = str(num), str(den)
                    if ns in us and d_s in ds:
                        cf = 0.5 * (us[ns] + ds[d_s])
                        if us[ns] >= min_each and ds[d_s] >= min_each and cf >= min_avg:
                            cand = ((num, den, None), float(cf))
                            if best is None or cand[1] > best[1]:
                                best = cand

        # Scan both strict in-staff band (immune to over-staff titles / under-staff dynamics & ison) and full band.
        for by0, by1 in ((yc0, yc1), (y0, y1)):
            band = free[by0:by1, x_lo:x_hi]
            cols = (band.sum(axis=0) > 0).astype(np.uint8)
            k_close = max(1, int(round(0.15 * sp)))
            if k_close > 1:
                cols = cv2.morphologyEx(cols.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, k_close), np.uint8)).ravel()
            edges = np.flatnonzero(np.diff(np.concatenate(([0], cols.astype(np.int8), [0]))))
            for a, b in zip(edges[::2], edges[1::2]):
                w_px = int(b - a)
                if w_px < 0.42 * sp:
                    continue
                bx0, bx1 = max(0, x_lo + int(a) - 1), min(w, x_lo + int(b) + 2)
                if w_px <= 2.3 * sp:
                    _score_common_box(bx0, bx1, 0.78)
                    _score_stacked_box(bx0, bx1, by0, by1, 0.55, 0.72)
                else:
                    # Wide touching band (e.g. C touching F# / repeat barline / under-staff ison / title, or 3/2 touching clef):
                    # slide a 1.45*sp window across the opening portion of the band.
                    slide_end = min(bx1, bx0 + int(round(4.5 * sp)))
                    win_w = max(8, int(round(1.45 * sp)))
                    step_w = max(4, int(round(0.20 * sp)))
                    min_c_slid = 0.76 if (len(sys0) == 1 and by0 == yc0) else 0.88
                    for sx0 in range(bx0, max(bx0 + 1, slide_end - win_w + 1), step_w):
                        sx1 = min(slide_end, sx0 + win_w)
                        _score_common_box(sx0, sx1, min_c_slid)
                        _score_stacked_box(sx0, sx1, by0, by1, 0.70, 0.82, max_other=0.22)
        if best is None:
            # Fallback sliding scan for a handwritten time signature merged into the first note stem or clef/key region.
            f_lo = max(int(staff['x0'] + 2.0 * sp), int(sr.get('x1', staff['x0']) - 0.4 * sp)) if sr.get('clef') else int(staff['x0'] + 2.0 * sp)
            f_hi = min(w - 1, int(max(ends[idx], f_lo) + 3.0 * sp))
            win_w = max(8, int(round(1.30 * sp)))
            step_w = max(4, int(round(0.28 * sp)))
            for sx0 in range(f_lo, max(f_lo, f_hi - win_w + 1), step_w):
                _score_stacked_box(sx0, min(w, sx0 + win_w), y0, y1, 0.88, 0.90, max_other=0.12)
        if best is not None:
            votes.setdefault(best[0], []).append(best[1])
    if not votes:
        return None
    best_m = max(votes, key=lambda m: (len(votes[m]), sum(votes[m])))
    if len(sys0) >= 2:
        if len(votes[best_m]) >= 2 or max(votes[best_m]) >= 0.85:
            return best_m
    elif max(votes[best_m]) >= 0.76:
        return best_m
    return None


def _whole_time(layers: dict, staff: dict, clef_end: float) -> dict | None:
    """Find a handwritten 2 above a narrow vertical 1 after the clef."""
    space, rows = staff['space'], staff['rows']
    if space < 8:
        return None
    free = _free(layers)
    left, right = max(0, round(clef_end)), min(free.shape[1], round(clef_end + 5 * space))
    top, mid, bottom = (round(rows[i]) for i in (0, 2, 4))
    if top < 0 or bottom >= free.shape[0] or right <= left:
        return None
    # Ignore the foot of the numerator that can touch the middle line.
    y = round(mid + 0.32 * space)
    mask = free[y:bottom, left:right]
    cols = np.flatnonzero(mask.sum(axis=0) >= 0.1 * space)
    if not cols.size:
        return None
    for run in np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1):
        if not 0.12 * space <= run[-1] - run[0] + 1 <= 0.45 * space:
            continue
        x = left + int(round((run[0] + run[-1]) / 2))
        a, b = round(x - 0.5 * space), round(x + 0.7 * space)
        if a <= left or b > right:
            continue
        lower = mask[:, run]
        if lower.any(axis=1).mean() < 0.7 or lower.mean() < 0.5:
            continue
        if np.count_nonzero(free[y:bottom, a:b]) - np.count_nonzero(lower) > 0.05 * space ** 2:
            continue
        upper = _bridge_staff_rows(free, layers['ink'], staff, top, mid, a, b)
        ys, xs = np.nonzero(upper)
        if not ys.size or np.ptp(ys) < 1.5 * space or np.ptp(xs) < 0.55 * space:
            continue
        scores = _digit_scores(upper, ('2', '3', '4', '5', '6', '7', '9', '12'))
        if scores.get('2', 0) >= 0.65 and max(scores, key=scores.get) == '2':
            return dict(x0=a, x1=b, parsed_meter=(2, 1, None), parsed_conf=min(1.0, scores['2']))
    return None


def paired_whole_time(layers: dict, starts: list[dict], ends: list[float]) -> None:
    """Require two aligned 2/1 signatures because a note stem can look like a 1."""
    staves = layers['staves']
    if (sum(s['system'] == 0 for s in staves) != 2 or any(s.get('time') for s in starts[:2])
            or [s.get('clef') for s in starts[:2]] != ['G', 'F']):
        return
    signs = [_whole_time(layers, s, start['x1']) for s, start in zip(staves[:2], starts)]
    if (not all(signs) or abs(signs[0]['x0'] - signs[1]['x0']) > 0.6 * staves[0]['space']
            or any(sign['x0'] < end - 0.3 * staff['space'] for sign, end, staff in zip(signs, ends, staves))):
        return
    for i, sign in enumerate(signs):
        starts[i]['time'] = sign
        ends[i] = max(ends[i], sign['x1'])


def closing_meter(parts: list[list[dict]], opening: tuple | None) -> tuple | None:
    """Carry a repeated time signature into the next page after a meter change.

    The last change must agree across at least two parts. Require the same evidence at one earlier measure.
    A single uncertain change can otherwise affect all pages that follow it.
    """
    changes = {}
    for part in parts:
        for i, bar in enumerate(part):
            if bar.get('time') is not None:
                changes.setdefault(i, []).append(bar['time'])
    if not changes:
        return opening
    final = changes[max(changes)]
    candidate = final[0]
    if candidate == opening or len(final) < 2 or any(t != candidate for t in final):
        return opening
    if sum(len(row) >= 2 and all(t == candidate for t in row) for row in changes.values()) >= 2:
        return candidate
    return opening


def page_meter(layers: dict, starts: list[dict], times: dict[int, list[dict]],
               ends: list[float]) -> tuple[tuple[int, int, str | None] | None, dict[int, list[tuple[float, tuple[int, int, str | None]]]]]:
    """Determines the opening meter of a page (voted across System 0 staves) and any mid-page meter changes.

    Returns (opening_meter, changes_by_staff) where each change is (x_column, (beats, beat_type, symbol)).
    """
    staves = layers['staves']
    if not staves:
        return None, {}
    sys0 = [idx for idx, staff in enumerate(staves) if staff['system'] == 0]
    saw_key_flats = False
    votes: dict[tuple[int, int, str | None], list[float]] = {}
    for idx in sys0:
        staff = staves[idx]
        space = staff['space']
        cands = []
        if starts[idx].get('time'):
            cands.append(starts[idx]['time'])
        for sign in times.get(idx, []):
            if sign['x0'] <= ends[idx] + 5.0 * space:
                cands.append(sign)
        if not cands:
            # Scan right after the clef/key region on System 0 staves for bold C/cut or stacked numbers.
            key_right = starts[idx].get('end', starts[idx]['x1'])
            scan_left = key_right - 0.5 * space if starts[idx].get('key', 0) != 0 else starts[idx]['x1'] - 0.3 * space
            scan_right = max(ends[idx], key_right) + 5.5 * space
            cands.extend(bold_commons(layers, staff, scan_left - 1.0 * space, scan_right))
            cands.extend(s for s in time_signs(layers, staff, starts[idx]['x1'] - 0.3 * space, scan_right)
                         if s['x0'] <= max(ends[idx], key_right) + 4.5 * space)
            if not cands:
                cands.extend(s for s in _oversized_time_signs(layers, staff, starts[idx]['x1'] - 0.3 * space, scan_right)
                             if s['x0'] <= max(ends[idx], key_right) + 5.5 * space)
        best_here = None
        for sign in cands:
            parsed, conf = read_meter(layers, staff, sign)
            # Two flats on a bass staff can look like a weak 6/4. Compare the ends of the other key signatures.
            if parsed is not None and conf < 0.60 and starts[idx].get('clef') == 'F':
                key = min(0, starts[idx].get('key', 0))
                overlaps = sum(starts[j].get('key', 0) < key and starts[j].get('end', 0) >= sign['x0'] + 0.25 * space
                               for j in sys0)
                if overlaps > len(sys0) / 2:
                    saw_key_flats = True
                    continue
            if parsed is not None and conf >= 0.42:
                if best_here is None or conf > best_here[1]:
                    best_here = (parsed, conf)
        if best_here is not None:
            votes.setdefault(best_here[0], []).append(best_here[1])

    opening = None
    if votes:
        best_m = max(votes, key=lambda m: (len(votes[m]), sum(votes[m])))
        # On a single-staff system require higher confidence; on multi-staff allow 1 strong vote or >=2 votes.
        if len(votes[best_m]) >= 2 or max(votes[best_m]) >= 0.55:
            opening = best_m
    # A second scan of the same flats can produce another false meter.
    if opening is None and not saw_key_flats:
        opening = _probe_sys0_meter(layers, starts, ends)

    raw_changes: dict[int, list[tuple[float, tuple[int, int, str | None], float]]] = {}
    for idx, staff in enumerate(staves):
        space = staff['space']
        for sign in times.get(idx, []):
            if idx in sys0 and sign['x0'] <= ends[idx] + 5.0 * space:
                continue
            parsed, conf = read_meter(layers, staff, sign)
            if parsed is not None and conf >= 0.50:
                raw_changes.setdefault(idx, []).append((float(sign.get('meter_x', sign['x0'])), parsed, conf))

    # A meter after a clef can precede the first column that mid_signs scans.
    # Require matching readings on two staves to exclude notes and key signatures.
    later = {}
    for idx, start in enumerate(starts):
        if idx in sys0 or not start.get('time') or start['time'].get('common'):
            continue
        sign = start['time']
        parsed, conf = read_meter(layers, staves[idx], sign)
        if parsed and conf >= 0.85:
            later[idx] = (sign['x0'], parsed, conf)
    for idx, (cx, parsed, conf) in later.items():
        staff = staves[idx]
        if any(j != idx and staves[j]['system'] == staff['system'] and other == parsed
               and abs(cx - ox) <= TIME_PAIR * staff['space'] for j, (ox, other, _) in later.items()):
            if not any(abs(cx - x) <= TIME_PAIR * staff['space'] for x, _, _ in raw_changes.get(idx, ())):
                raw_changes.setdefault(idx, []).append((cx, parsed, conf))

    # Reconcile mid-page meter changes across staves of the same system at matching x-columns,
    # and propagate high-confidence (>= 0.85) or >=2-mate-confirmed changes to mate staves of the same system.
    changes: dict[int, list[tuple[float, tuple[int, int, str | None]]]] = {}
    for idx, staff in enumerate(staves):
        space = staff['space']
        mates = [other for other, mate in enumerate(staves) if mate['system'] == staff['system']]
        reconciled: list[tuple[float, tuple[int, int, str | None]]] = []
        for cx, parsed, conf in raw_changes.get(idx, ()):
            col_votes: dict[tuple[int, int, str | None], list[float]] = {}
            for mate in mates:
                for ox, oparsed, oconf in raw_changes.get(mate, ()):
                    if abs(ox - cx) <= TIME_PAIR * space:
                        col_votes.setdefault(oparsed, []).append(oconf)
            winner = max(col_votes, key=lambda m: (len(col_votes[m]), sum(col_votes[m]))) if col_votes else parsed
            reconciled.append((cx, winner))
        for mate in mates:
            if mate == idx:
                continue
            for ox, oparsed, oconf in raw_changes.get(mate, ()):
                n_mate_agree = sum(
                    1 for m2 in mates
                    if any(abs(x2 - ox) <= TIME_PAIR * space and p2 == oparsed for x2, p2, _ in raw_changes.get(m2, ()))
                )
                if oconf < 0.85 and not (layers.get('_early_photocopy', False) and len(mates) >= 3 and n_mate_agree >= 2 and oconf >= 0.60):
                    continue
                if any(abs(ex - ox) <= TIME_PAIR * space for ex, _ in reconciled):
                    continue
                reconciled.append((ox, oparsed))
        if reconciled:
            changes[idx] = sorted(reconciled, key=lambda item: item[0])
    return opening, changes


def _printed_quarter(head: dict) -> bool:
    return (len(head.get('stems', ())) == 1 and not head.get('hollow') and not head.get('dot')
            and not any(head.get('tails', {}).values()) and not head.get('flag_ink'))


def _repeat_beside_meter(layers: dict, staff: dict, sign: dict, model: dict, onset: float) -> dict | None:
    """Check a separate upstem and a printed head beside the lower digit."""
    space = staff['space']
    if space < 8 or model['stems'][0]['direction'] != 'up':
        return None
    grey, ink = layers['grey'], layers['ink']
    x, y = round(model['cx']), round(model['cy'])
    stems = [s for s in layers['strokes'] if s.get('slim')
             and 0.55 * space < s['x'] - sign['x1'] < 1.6 * space
             and abs(s['y1'] - y) < 0.6 * space and 1.8 * space < y - s['y0'] < 4 * space]
    if len(stems) != 1:
        return None
    stem = stems[0]
    cx = round(stem['x'] - (model['stems'][0]['x'] - model['cx']))
    if abs(cx - onset) > space or not 1.8 * space < x - cx < 6 * space:
        return None
    # The next head must match the ink at the foot of the stem, including the staff line.
    w, h, pad = round(0.60 * space), round(0.50 * space), round(0.2 * space)
    if (cx - w - pad < 0 or max(cx + w + pad, x + w) >= grey.shape[1]
            or y - h - pad < 0 or y + h + pad >= grey.shape[0]):
        return None
    template = grey[y-h:y+h+1, x-w:x+w+1]
    window = grey[y-h-pad:y+h+pad+1, cx-w-pad:cx+w+pad+1]
    if grey.shape != ink.shape or template.std() < 20:
        return None
    _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED))
    cx, cy = cx + dx - pad, y + dy - pad
    place = 2 * (staff['rows'][2] - cy) / space
    if (not np.isfinite(score) or score < 0.75 or round(place) != round(model['place'])
            or cx <= sign['x1'] or not 0.3 * space < stem['x'] - cx < 0.85 * space
            or (ink[cy-pad:cy+pad+1, cx-pad:cx+pad+1] != 0).mean() < 0.9):
        return None
    up = dict(direction='up', x=round(stem['x']), end=stem['y0'], length=cy-stem['y0'])
    return dict(staff=model['staff'], staff_ref=staff, cx=cx, cy=cy, place=place,
                x0=cx-w, x1=cx+w, y0=cy-h, y1=cy+h, stems=[up], tails={'up': 0},
                hollow=False, hole=0, dot=False, sign=None, flag_ink=[], ledgers=[])


def quarters_after_change(layers: dict, heads: list[dict], times: dict, bars: dict, rests: list[dict]) -> list[dict]:
    """Recover a repeated quarter note that touches a new time signature."""
    added = []
    staves = layers['staves']
    for i, signs in times.items():
        staff = staves[i]
        space = staff['space']
        for sign in signs:
            meter = sign.get('parsed_meter')
            if not sign.get('paired_mid') or not meter or meter[1] != 4 or meter[0] < 3:
                continue
            left = sign['x1']
            right = min((edge for edge in bars.get(i, ()) if edge > left), default=None)
            if right is None or any(r['staff'] == i and left < r['x'] < right for r in rests):
                continue
            row = sorted((h for h in heads if h['staff'] == i and left < h['cx'] < right), key=lambda h: h['cx'])
            if len(row) != meter[0] - 1 or not all(map(_printed_quarter, row)):
                continue
            for j, others in times.items():
                if j == i or staves[j]['system'] != staff['system']:
                    continue
                if not any(t.get('parsed_meter') == meter and abs(t['x1'] - left) < space for t in others):
                    continue
                # Require one quarter per beat on the other staff. All later attacks must align.
                peer = sorted((h for h in heads if h['staff'] == j and left < h['cx'] < right), key=lambda h: h['cx'])
                if (len(peer) != meter[0] or not all(map(_printed_quarter, peer))
                        or any(abs(a['cx'] - b['cx']) > space for a, b in zip(row, peer[1:]))):
                    continue
                note = _repeat_beside_meter(layers, staff, sign, row[0], peer[0]['cx'])
                if note and not any(n['staff'] == i and abs(n['cx'] - note['cx']) < space for n in added):
                    added.append(note)
                    break
    return added
