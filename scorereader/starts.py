"""Reads the beginning of each staff of a clean page: the clef and the key signature. No model is used.

The clef. A treble clef is the highest mark of a staff: it begins far over the top line and ends under the bottom
line. A bass clef stays inside the staff. So the ink over and under the staff, in the first columns of the staff,
tells the two apart, on a printed page and in a copyist's hand.

The key signature. A sharp has two upright strokes side by side; a flat has one upright stroke with a bowl at its
lower right. Music writes the sharps and the flats of a key in one fixed order and at fixed heights (the first sharp
of a treble staff stands on the top line, the first flat on the middle line; on a bass staff both stand one line
lower). So the signs that follow the clef are read as a chain: each next sign must stand where the order puts it.
A time signature, a rest or the first note does not fit the chain, and ends it. The heights also say which clef
the staff has, and that is a second witness for the clef.
"""
from __future__ import annotations

from collections import Counter
from itertools import groupby
import math
import cv2
import numpy as np

from . import classify, headnet
from .layers import DASH_GAP, upright
from .meter import paired_whole_time, start_sign
from .symbols import pitch_place

SHARP_PLACES = {'G': [4, 1, 5, 2, -1, 3, 0], 'F': [2, -1, 3, 0, -3, 1, -2]}     # the pitch places of the sharps, in order
FLAT_PLACES = {'G': [0, 3, -1, 2, -2, 1, -3], 'F': [-2, 1, -3, 0, -4, -1, -5]}  # and of the bowls of the flats
SIGN_STROKE = (1.1, 3.6)     # the height of an upright stroke of a sharp or a flat, in staff spaces
PAIR = (0.28, 0.85)          # the two strokes of a sharp are this far apart, in staff spaces
PAIR_FLAT = (0.4, 0.45, 0.75, 1.4)   # two strokes are a flat with a high bowl, not a sharp: the right one begins this many
#                              staff spaces lower, ends at most this far from the foot of the left one, has at most
#                              this share of its height, and the left one is this high (None: every pair is a sharp)
FIT = 1.3                    # a sign may stand this many pitch places from its place in the order
FLAT_DRIFT = (-0.5, 0.3)     # the left edge of a flat's stroke moves at most this far to the left and to the right, in staff spaces
START_WIDTH = 13.0  # Staff spaces from the clef to the end of the initial search.
STEP = (0.45, 1.85)          # the next sign of a key signature begins this far right of the last, in staff spaces
PRIOR = 1.5                  # the weight of the custom of choir music among the witnesses for a clef (a clef's shape is 1)
FIRST = (1.6, 6.5)           # the first sign begins this far right of the clef's left edge, in staff spaces
USUAL_START = 1.5   # a staff whose notes seem to begin this many staff spaces later than on the page's other staves begins as they do (0: off)
KEY_REACH = 2.4     # the page's key holds on every staff: where a staff shows the first signs of the page's key and its chain
#                     stops short of the page's number of signs, the next sign may stand up to this many staff spaces from
#                     the last (STEP allows 1.7). A hand spaces its key signature wide: 32 staves of LitChoir's copies by
#                     hand and of one pasted slip, steps of 1.71 to 2.28, each looked at, all true signatures; the
#                     fresh set has none (its marks 2.06 to 2.18 staff spaces after a key's last sign stand where the
#                     page's key asks for no more signs). The staff's notes begin after its own signs, and it is no
#                     witness of where the page's other staves begin (USUAL_START), nor moved by them (None: off)
KEY_REACH_LOG = None   # a list: (staff, the signs' columns, the steps) of every staff where KEY_REACH acts (a census)
OPENING = 3.0       # a clef begins at most this many staff spaces after the line that opens its system (0: off)
OPEN_JOINED = 1.5   # (OPENING) also where a clef touches the line that opens its system (joining_lines): the staff lines were
#                     followed past the system's left end into a punch hole or a paperclip, and its ring was read as a
#                     clef there. The other staves of the system say where the clefs stand: the mark lies wholly before
#                     their clefs, and the clef after the line begins at most this many staff spaces from the middle of
#                     theirs (a clef in the first columns of a system is the clef; a mark after a bar line is not) (None: off)
LOST_CLEF = 3.4     # the room of a clef that the copy lost, in staff spaces from the staff's left end
SYSTEM_START = 1.0  # the staves of a system begin in the same columns: a staff that shows no clef and no key of its own
#                     (the scan cut them off, or its "clef" is a note) is given the room that the page's other staves
#                     take from their left ends. Where a staff of its own system (one that begins within this many
#                     staff spaces of the staff's left end) shows its clef or key and its notes begin this many staff
#                     spaces or more before that, the scan cut the left end of the system, and the notes of the staff
#                     begin there too (None: off)
NO_CLEF = 1.0       # a page whose staves show no clef at all is a print that sets the rest of its hymn without clefs
#                     and keys (a slip with the Amen, a system that goes on from the page before): where a staff shows
#                     no key either, and its system has the hymn's staves (as many as the clefs of the page before,
#                     two or more), its notes begin this many staff spaces from the staff's left end, not after the
#                     room of a lost clef and key. The false staves of a page of text stand alone or in other
#                     numbers (None: off)
KEY_LOST = (0.35, 2)    # where most staves show no key, a key that this many staves show this well (miss) is the page's key (None: off)
KEY_STRONG = (0.5, 2)   # a key of two or more signs that this many staves show this well wins over fewer signs of its sort (None: off)
KEY_WEAK = True         # one unclear mark alone (see read_start) is a witness for a lost key only beside a clear one
KEY_OTHER = 0.35        # a staff that shows a key of the other sort this well stops KEY_STRONG (None: off)
KEY_MORE = True         # for KEY_STRONG, a staff that shows more signs is a witness for a key of fewer signs too
KEY_GUESS = True        # staves with signs added by GAPS are witnesses for KEY_STRONG only where they are more than
#                         the staves that show fewer signs clearly
KEY_HYMN = 0.5          # with the key of the whole hymn given: a page keeps another key only where more than this
#                         share of its staves show it clearly (None: off)
KEY_SYSTEM = 0.5        # a system of two or more staves that all show one key this well has that key, also where
#                         the page has another (a page with two pieces) (None: off)
GAPS = (1.0, 0.25, 0.5) # two signs at the places of the second and third sign of a key signature (at most this far
#                         from them, in pitch places) stand for the whole signature when ink of this many square
#                         staff spaces stands where each sign before them must be, and no two signs stand in order
#                         as they are with a miss of at most the third number (None: off)
TIME = (0.25, 2.5)      # the numbers of a time signature are no key signs, and the notes begin after them: the numbers
#                         begin at most this far before the clef's end and this far after the key signature, in
#                         staff spaces (None: off)
CLEF_BEFORE = 1.0       # the weight of the clefs of the page before in the same hymn, among the witnesses for a clef (None: off)
TRIM = True             # a short dash beyond a longer gap at an end of an upright stroke is no part of the stroke
STROKE_BOW = (1.5, 0.5, 1.0, 0.4)   # the end of a bow that an upright stroke was followed into: past a gap that holds a
#                     row of paper (and may hold a staff line), a piece whose ink (looked at this many staff spaces to each
#                     side) goes on sideways at least this many staff spaces beside the stroke's columns, is at least this
#                     many times as wide as high and holds at most this many staff spaces of ink in a column on the mean (a
#                     bow is thin; a head under the stroke is not) is a slur or a tie that ends at a sign, and no part of
#                     the sign's stroke (signs.pair_signs and sign_candidates ask it where the whole stroke makes no sign;
#                     None: off)
EIGHT = (0.7, 1.7, 4.6, 0.008, 0.3, 0.2, 0.9, 1.4, 0.13)    # the small 8 under a treble clef: looked for from this many
#   staff spaces under the bottom line to this many under the clef's lowest ink (at most this many under the line); a
#   hole of it has from this to this many square staff spaces; its two holes stand from this to this many staff
#   spaces one over the other; the figure is at most this many staff spaces wide; and the two holes have at least
#   this share of the ink around them. None: the 8 is not looked for
FLAT_GLUED = (0.25, 0.2, 0.8, 0.25, 1.0, 0.4)   # a flat whose bowl touches a ledger line or its head: the paper inside the
#                     bowl begins at most this far right of the stroke, is from this to this wide and from this to this
#                     high (staff spaces), and begins under this share of the stroke's height (None: off)
GLUED_WIDE = 0.6    # a bold pen draws the stroke of a glued flat wider than 0.45 staff spaces, and the test for a sharp
#                     whose two strokes are joined takes it. Where that test finds no sharp, a stroke no wider than
#                     this that has a flat's sides and whose bowl still closes its paper is that flat
#                     (signs.note_signs). From 0.45 to 0.58 such strokes on LitChoir's pages were 8 flats and 9 sharps,
#                     which the flat's own measures do not part and the joined test does; from 0.65 on, a head's stem,
#                     sharps and one flat. (None: off)
GLUED_SEEN = None
FLAT_HEAVY = 0.4    # a heavy flat whose bowl the ink filled is one wide stroke, and the test for a sharp whose two strokes
#                     are joined takes it: where the top of such a mark is one bare stroke no wider than this (staff
#                     spaces; a sharp's top holds its two strokes, 0.51 or more on LitChoir's pages), with the ink of a
#                     bowl at the right of its lower part, it is a flat (signs.note_signs; None: off)
JOINING = 2.5       # an upright line that crosses a staff and goes on this many staff spaces towards the next staff of its
#                     system is the line that opens the system or a bar line, also where a clef touches it (0: off)
JOINED = (3.1, -0.5)   # the reading without such a line counts where the plain reading shows no clef or a mark that
#                     reaches this far over the top line, and the new one a bass clef that ends this far from the
#                     bottom line (negative: over it)
KEY_WORN = (0.8, 0.55, 1.6, 1.4, 3.5, 0.45, 1.5, 1.0, 2)    # key signs that the copy wore down to marks without a shape
#                     are told by their places alone: the middle of a mark lies within this many pitch places of
#                     its place in the order (a flat's middle lies FLAT_MIDDLE over its bowl); a mark of one sign is
#                     from this to this many staff spaces wide and from this to this many high, and its ink covers
#                     this many square staff spaces or more; the first mark begins at most this far after the clef,
#                     and the next at most this far after the end of the last; marks that ran together count as the
#                     signs that fit in their width. The last number is the least count of signs. On a page whose
#                     staves show no key, a key that half of the staves show so is the page's key (None: off)
KEY_PLACES = (0.2, 0.9, 1.0, 2)   # a bold key signature: the strokes of a heavy sharp ran together, the signs touch
#                     each other and the clef, or pieces of the clef pass as signs, and the notes of the staff would
#                     begin before the end of its key signature: its signs were read as notes. The page's key and the
#                     staff's clef say where each sign must stand. The marks after the clef are the key signature
#                     where each stands at its place and is as large as a sign (the measures of KEY_WORN), and the
#                     notes begin after them where they would begin before the last sign (at most the first number
#                     of its width hidden). A mark before the first sign is of the clef: a speck, the last tip of a
#                     wide clef, and with a bass clef a dot (under the second number of staff spaces wide, at most
#                     the third number of places from the F line); at most the fourth number of such marks. Where a
#                     chain of signs shows the key after the clef, the marks begin with that chain: a quarter rest
#                     after a flat stands as a flat does (None: off)
FLAT_BEAM = (1.2, 0.65)   # a flat between two beamed notes: its stroke runs up into the beam. The stroke is cut where the
#                     ink beside it gets slim (at most the second number wide), at most this many staff spaces under
#                     its top. Only for the signs of notes: a key signature stands under no beam (None: off)
FLAT_FOOT = 1.5       # a flat whose stroke box goes on under its foot (its lowest rows hold no ink of its own): the stroke
#                     is cut at the last row of its own ink, and is a flat's where it is still this many staff spaces
#                     high (a filled head with ink over it is about one). Only for the signs of notes (None: off)
FLAT_MIDDLE = 0.75    # the middle of the ink of a flat lies this many pitch places over the place of its bowl
G_TAIL = (0.9, 4.5, 2.4, 1.8)   # a treble clef that does not rise over the top line hangs this far under the
#                         bottom line, is this high in all, hangs at most this far, and begins at most this far after the
#                         staff's left end, in staff spaces: a bass clef ends over the bottom line (None: off)


def start_strokes(layers: dict, staff: dict, first: int, last: int, without: list[dict] | None = None) -> list[dict]:
    """The short upright strokes in the columns first..last of a staff: each {'x', 'x0', 'x1', 'top', 'bottom' (rows),
    'wide', 'high' (staff spaces), 'place' (the pitch place of its middle)}. The ink in the bands `without` (the rows
    of the words) is left out: a letter under a sign is no part of its stroke."""
    ink, space = layers['ink'], staff['space']
    height, width = ink.shape
    first, last = max(0, first), min(width, last)
    y0, y1 = max(0, int(staff['rows'][0] - 4.5 * space)), min(height, int(staff['rows'][4] + 4.5 * space))
    if last - first < 3 or y1 - y0 < 3:
        return []
    region = np.ascontiguousarray(ink[y0:y1, first:last])
    for band in without or []:
        rows = slice(max(0, int(band['top']) - y0), max(0, int(band['bottom']) + 1 - y0))
        region[rows, max(0, int(band['x0']) - first):max(0, int(band['x1']) + 1 - first)] = 0
    raw = region
    # A weak copy breaks a thin stroke into dashes: thin ink is joined over small gaps in its own column.
    reach = int(max(3, round(0.3 * space)))
    thin = region & (1 - cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((1, reach), np.uint8)))
    gap = int(max(4, round(DASH_GAP * space)))
    region = region | cv2.morphologyEx(thin, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
    up = upright(region, int(round(SIGN_STROKE[0] * space)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(up, connectivity=8)
    strokes = []
    for index in range(1, count):
        x, y, wide, high, _ = stats[index]
        if TRIM:
            # A dash at an end of the stroke that is shorter than the gap before it is no part of the stroke: a
            # rest of a staff line under a flat, for example.
            rows = raw[y:y + high, x:x + wide].any(axis=1)
            for _ in range(2):
                filled = np.nonzero(rows)[0]
                empty = np.nonzero(~rows[filled[0]:filled[-1] + 1])[0] + filled[0] if len(filled) else []
                if not len(empty):
                    break
                dash, gap_rows = filled[-1] - empty[-1], 1
                while empty[-1] - gap_rows in empty:
                    gap_rows += 1
                if dash >= gap_rows:
                    break
                rows[empty[-1] - gap_rows + 1:] = False
            for _ in range(2):
                filled = np.nonzero(rows)[0]
                empty = np.nonzero(~rows[filled[0]:filled[-1] + 1])[0] + filled[0] if len(filled) else []
                if not len(empty):
                    break
                dash, gap_rows = empty[0] - filled[0], 1
                while empty[0] + gap_rows in empty:
                    gap_rows += 1
                if dash >= gap_rows:
                    break
                rows[:empty[0] + gap_rows] = False
            filled = np.nonzero(rows)[0]
            if len(filled):
                y, high = y + int(filled[0]), int(filled[-1] - filled[0] + 1)
        top, bottom = y0 + y, y0 + y + high - 1
        strokes.append({'x': first + x + (wide - 1) / 2, 'x0': first + x, 'x1': first + x + wide - 1, 'top': int(top),
                        'bottom': int(bottom), 'wide': wide / space, 'high': high / space,
                        'place': pitch_place(staff, (top + bottom) / 2)})
    return sorted(strokes, key=lambda stroke: stroke['x'])


def bow_ends(layers: dict, staff: dict, stroke: dict) -> dict:
    """The stroke without an end piece that is the end of a bow (STROKE_BOW): the stroke itself where it has none."""
    reach, out, lie, thin = STROKE_BOW
    space, ink, free = staff['space'], layers['ink'], _free(layers)
    height, width = ink.shape
    first, last = int(stroke['top']), int(stroke['bottom'])
    x0, x1 = int(stroke['x0']), int(stroke['x1'])
    near = staff['thick'] / 2 + 1.5
    rows = ink[first:last + 1, x0:x1 + 1].any(axis=1)
    on_line = np.array([any(abs(first + row - line) <= near for line in staff['rows']) for row in range(len(rows))])
    own = rows & ~on_line
    gaps = np.nonzero(~own)[0]
    if not len(gaps) or not own.any():
        return stroke
    w0, w1 = max(0, int(x0 - reach * space)), min(width, int(x1 + reach * space) + 1)

    def bow(r0: int, r1: int) -> bool:
        # The ink of the end piece in the stroke's columns goes on sideways, and lies on its side.
        y0, y1 = max(0, int(r0 - 0.5 * space)), min(height, int(r1 + 0.5 * space) + 1)
        window = np.ascontiguousarray(free[y0:y1, w0:w1]).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(window, connectivity=8)
        for index in set(np.unique(labels[r0 - y0:r1 - y0 + 1, x0 - w0:x1 - w0 + 1]).tolist()) - {0}:
            x, _, wide, high, area = stats[index]
            if max(x0 - (w0 + x), w0 + x + wide - 1 - x1) >= out * space and wide >= lie * high and area <= thin * space * wide:
                return True
        return False

    top, bottom = first, last
    filled = np.nonzero(own)[0]
    if gaps[-1] > filled[0] and gaps[-1] < len(own) - 1 and own[gaps[-1] + 1:].any():
        # The piece under the last gap: the gap holds a row of paper (a stroke that only crosses a staff line goes on).
        end = int(np.nonzero(own[:gaps[-1]])[0][-1])
        if (~rows[end + 1:gaps[-1] + 1]).any() and bow(first + gaps[-1] + 1, last):
            bottom = first + end
    if gaps[0] < filled[-1] and gaps[0] > 0 and own[:gaps[0]].any():
        start = int(gaps[0] + np.nonzero(own[gaps[0]:])[0][0])
        if (~rows[gaps[0]:start]).any() and bow(first, first + gaps[0] - 1):
            top = first + start
    if (top == first and bottom == last) or bottom - top < 3:
        return stroke
    return dict(stroke, top=int(top), bottom=int(bottom), high=(bottom - top + 1) / space, bow=True)


def _free(layers: dict) -> np.ndarray:
    """The ink without the staff lines (and without the filling of the holes)."""
    if 'unfilled' not in layers:
        layers['unfilled'] = layers['ink'] & (1 - layers['lines'])
    return layers['unfilled']


def _ink(layers: dict, x0: float, x1: float, y0: float, y1: float) -> float:
    """The ink (without the staff lines) in a box, in px."""
    free = _free(layers)
    height, width = free.shape
    x0, x1, y0, y1 = max(0, int(round(x0))), min(width, int(round(x1)) + 1), max(0, int(round(y0))), min(height, int(round(y1)) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(free[y0:y1, x0:x1].sum())


def stroke_sides(layers: dict, stroke: dict, space: float) -> dict | None:
    """How the ink that hangs on an upright stroke lies beside it, from the top of the stroke to its bottom. Returns
    (in staff spaces): 'top' (how wide the ink is beside the top fifth of the stroke: a bare stroke is as wide as
    itself), 'thick' (the stroke's own width there), 'bulge' (how far the ink reaches to the right of the stroke's
    top part, beside the lower two thirds), 'drift' (how far the left edge moves to the right there) and 'foot' (the
    same at the stroke's lowest rows), or None for a stroke with too little ink."""
    free = _free(layers)
    height, width = free.shape
    # The stroke is the left edge of the mark: what stands at its left (a clef that touches it) is not looked at.
    x0, x1 = max(0, int(stroke['x0']) - 2), min(width, int(stroke['x1'] + 1.05 * space) + 1)
    y0, y1 = max(0, int(stroke['top'])), min(height, int(stroke['bottom']) + 1)
    region = free[y0:y1, x0:x1]
    count, labels = cv2.connectedComponents(region, connectivity=8)
    own = np.unique(labels[:, stroke['x0'] - x0:stroke['x1'] - x0 + 1])
    kept = np.isin(labels, own[own > 0])
    spans = []
    for row in kept:
        columns = np.nonzero(row)[0]
        spans.append((int(columns[0]), int(columns[-1])) if len(columns) else None)
    high = len(spans)
    top = [span for span in spans[:max(2, int(round(0.22 * high)))] if span]
    body = [span for span in spans[int(round(0.35 * high)):int(round(0.9 * high))] if span]
    foot = [span for span in spans[int(round(0.88 * high)):] if span]
    if len(top) < 2 or len(body) < 0.3 * space or not foot:
        return None
    edge0, edge1 = float(np.median([span[0] for span in top])), float(np.median([span[1] for span in top]))
    # The bowl: the rows where the ink reaches to the right of the stroke.
    bowl = [row for row, span in enumerate(spans) if span and span[1] - edge1 >= 0.25 * space]
    return {'bowl': y0 + (bowl[0] + bowl[-1]) / 2 if bowl else None,
            'top': float(np.median([span[1] - span[0] + 1 for span in top])) / space,
            'thick': (edge1 - edge0 + 1) / space,
            'bulge': (float(np.percentile([span[1] for span in body], 75)) - edge1) / space,
            'drift': (float(np.median([span[0] for span in body])) - edge0) / space,
            'foot': (float(np.median([span[0] for span in foot])) - edge0) / space}


def _has_left_arc(layers: dict, stroke: dict, space: float) -> bool:
    """Returns True when connected ink extends to the left of both the upper and lower halves of a stroke.

    A cut-time symbol has a curved C arc on both sides of its center slash. A flat stem has no left arc.
    """
    free = _free(layers)
    height, width = free.shape
    x0 = max(0, int(stroke['x0'] - 1.1 * space))
    x1 = min(width, int(stroke['x1'] + 0.5 * space) + 1)
    y0 = max(0, int(stroke['top']))
    y1 = min(height, int(stroke['bottom']) + 1)
    left_cut = int(stroke['x0']) - x0 - 1
    if left_cut < 2 or y1 - y0 < 4 or x1 <= x0:
        return False
    _, labels = cv2.connectedComponents(free[y0:y1, x0:x1], connectivity=8)
    own = np.unique(labels[:, max(0, int(stroke['x0']) - x0):min(x1 - x0, int(stroke['x1']) - x0 + 1)])
    kept = np.isin(labels, own[own > 0])
    left_mask = kept[:, :left_cut]
    mid = left_mask.shape[0] // 2
    upper, lower = left_mask[:mid], left_mask[mid:]
    u_cols = np.flatnonzero(upper.any(axis=0))
    l_cols = np.flatnonzero(lower.any(axis=0))
    if not len(u_cols) or not len(l_cols):
        return False
    u_reach = (int(stroke['x0']) - (x0 + int(u_cols[0]))) / space
    l_reach = (int(stroke['x0']) - (x0 + int(l_cols[0]))) / space
    u_ink = float(upper.sum()) / (space * space)
    l_ink = float(lower.sum()) / (space * space)
    return u_reach >= 0.50 and l_reach >= 0.50 and u_ink >= 0.15 and l_ink >= 0.15 and (u_ink + l_ink) >= 0.45


def _foot_cut(layers: dict, stroke: dict, space: float) -> dict | None:
    """The stroke cut at the last row that holds ink of its own (see FLAT_FOOT), or None where its lowest row holds
    such ink or the cut stroke is lower than FLAT_FOOT."""
    free = _free(layers)
    height, width = free.shape
    x0, x1 = max(0, int(stroke['x0']) - 2), min(width, int(stroke['x1'] + 1.05 * space) + 1)
    y0, y1 = max(0, int(stroke['top'])), min(height, int(stroke['bottom']) + 1)
    count, labels = cv2.connectedComponents(free[y0:y1, x0:x1], connectivity=8)
    own = np.unique(labels[:, stroke['x0'] - x0:stroke['x1'] - x0 + 1])
    rows = np.nonzero(np.isin(labels, own[own > 0]).any(axis=1))[0]
    if len(rows) < 2 or y0 + int(rows[-1]) >= y1 - 1 or int(rows[-1]) < FLAT_FOOT * space:
        return None
    return dict(stroke, bottom=float(y0 + int(rows[-1])))


def _under_beam(layers: dict, stroke: dict, space: float) -> dict | None:
    """The stroke without the wide ink at its top (a beam that it runs into), or None when its top is slim or too
    little of it is left."""
    free = _free(layers)
    x0, x1 = max(0, int(stroke['x0'])), min(free.shape[1] - 1, int(stroke['x1']))
    top, bottom = max(0, int(stroke['top'])), min(free.shape[0] - 1, int(stroke['bottom']))

    def slim(row: int) -> bool:
        line = free[row]
        columns = np.nonzero(line[x0:x1 + 1])[0]
        if not len(columns):
            return True
        left, right = x0 + int(columns[0]), x0 + int(columns[-1])
        while left > 0 and line[left - 1]:
            left -= 1
        while right + 1 < len(line) and line[right + 1]:
            right += 1
        return right - left + 1 <= FLAT_BEAM[1] * space

    for row in range(top, min(bottom - 3, top + int(FLAT_BEAM[0] * space))):
        if slim(row) and slim(row + 1) and slim(row + 2):
            high = (bottom - row) / space
            return dict(stroke, top=float(row), high=high) if row > top and high >= 1.3 else None
    return None


def _bowl_hole(layers: dict, stroke: dict, space: float) -> tuple[int, int, float] | None:
    """The paper that the bowl of a flat closes in, beside the lower part of its stroke: (its first column, its last
    column, its middle row), or None. FLAT_GLUED: how far from the stroke it may begin, its least and greatest width
    and its least and greatest height, in staff spaces, and the share of the stroke's height over which it begins."""
    near, narrow, wide, low, high, down = FLAT_GLUED
    holes = layers['holes']
    y0 = int(stroke['top'] + down * (stroke['bottom'] - stroke['top']))
    y1 = min(holes.shape[0], int(stroke['bottom']) + 1)
    x0, x1 = max(0, int(stroke['x0'])), min(holes.shape[1], int(stroke['x1'] + (near + wide) * space) + 1)
    if y1 - y0 < 3 or x1 - x0 < 3:
        return None
    count, _, stats, _ = cv2.connectedComponentsWithStats(holes[y0:y1, x0:x1].astype(np.uint8), connectivity=4)
    for index in range(1, count):
        x, y, width, height, _ = stats[index]
        if x0 + x <= stroke['x1'] + near * space and narrow * space <= width <= wide * space and low * space <= height <= high * space \
                and y > 0 and x + width < x1 - x0:
            return int(x0 + x), int(x0 + x + width - 1), float(y0 + y + (height - 1) / 2)
    return None


def sign_candidates(layers: dict, staff: dict, strokes: list[dict], beams: bool = False) -> list[dict]:
    """The marks that can be a sharp or a flat, from the upright strokes: each {'kind', 'x0', 'x1', 'place'}."""
    space = staff['space']
    signs = []
    used = set()
    slim = [stroke for stroke in strokes if SIGN_STROKE[0] <= stroke['high'] <= SIGN_STROKE[1]]
    for number, left in enumerate(slim):
        if left['wide'] > 0.45 or id(left) in used:
            continue
        for right in slim[number + 1:]:
            if right['wide'] > 0.45 or not PAIR[0] * space <= right['x'] - left['x'] <= PAIR[1] * space:
                continue
            shared = min(left['bottom'], right['bottom']) - max(left['top'], right['top'])
            if shared < 0.5 * max(left['bottom'] - left['top'], right['bottom'] - right['top']):
                continue
            # The two bars of a sharp cross both strokes: ink joins the strokes.
            top, bottom = max(left['top'], right['top']), min(left['bottom'], right['bottom'])
            bx0, bx1 = left['x1'] + 1, right['x0'] - 1
            if bx0 > bx1:
                # Slightly slanted parallel sharp bars whose x-bboxes touch: check ink between their stroke centers.
                bx0 = int(round(left['x'])) + 1
                bx1 = int(round(right['x'])) - 1
            between = _ink(layers, bx0, bx1, top, bottom)
            gap = max(1.0, bx1 - bx0 + 1)
            if between < 0.25 * gap * 0.5 * space:
                continue
            if PAIR_FLAT and (right['top'] - left['top']) / space >= PAIR_FLAT[0] \
                    and abs(right['bottom'] - left['bottom']) / space <= PAIR_FLAT[1] \
                    and right['high'] <= PAIR_FLAT[2] * left['high'] and left['high'] >= PAIR_FLAT[3]:
                # The right side of a flat's high bowl is a short stroke at the foot of the long one.
                signs.append({'kind': 'flat', 'x0': float(left['x0']), 'x1': float(right['x1']), 'pair': True,
                              'place': pitch_place(staff, left['bottom'] - 0.6 * space),
                              'bowl_place': pitch_place(staff, (right['top'] + right['bottom']) / 2),
                              'top': left['top'], 'bottom': left['bottom']})
            else:
                signs.append({'kind': 'sharp', 'x0': float(left['x0']), 'x1': float(right['x1']),
                              'place': (left['place'] + right['place']) / 2, 'top': min(left['top'], right['top']),
                              'bottom': max(left['bottom'], right['bottom'])})
            used.add(id(left))
            used.add(id(right))
            break
    max_wide = 1.2 if beams else 1.35
    for stroke in slim:
        if id(stroke) in used or stroke['wide'] > max_wide:
            continue
        # A flat: a bare stroke at the top, a bowl at the right of its lower part, and a left edge that stays in place
        # down to the foot.
        sides = stroke_sides(layers, stroke, space) if stroke['high'] >= 1.3 else None
        if FLAT_BEAM and beams and sides and sides['top'] > 0.65 and stroke['wide'] <= 0.45 and (cut := _under_beam(layers, stroke, space)):
            stroke = cut
            sides = stroke_sides(layers, stroke, space)
        if FLAT_FOOT and sides is None and stroke['high'] >= 1.3 and stroke['wide'] <= 0.45 \
                and (cut := _foot_cut(layers, stroke, space)) and (cut_sides := stroke_sides(layers, cut, space)):
            # The foot of a flat that stands on a staff line or touches the stem of its note: the box of the stroke goes
            # on under it, and its lowest rows hold no ink of its own.
            stroke, sides = cut, cut_sides
        stroke['sides'] = sides
        cut_slash = (not beams and stroke['wide'] <= 0.45 and stroke['high'] >= 2.5
                     and abs(stroke['place']) <= 0.6 and _has_left_arc(layers, stroke, space))
        emitted_sharp = False
        if not cut_slash and sides and sides['top'] <= 0.65 and 0.3 <= sides['bulge'] <= 1.0 \
                and FLAT_DRIFT[0] <= sides['drift'] <= FLAT_DRIFT[1] and sides['foot'] <= 0.3:
            signs.append({'kind': 'flat', 'x0': float(stroke['x0']), 'x1': float(stroke['x0'] + (sides['thick'] + sides['bulge']) * space),
                          'place': pitch_place(staff, stroke['bottom'] - 0.6 * space), 'sides': sides,
                          'bowl_place': pitch_place(staff, sides['bowl']) if sides['bowl'] is not None else None,
                          'top': stroke['top'], 'bottom': stroke['bottom']})
        elif not cut_slash and FLAT_GLUED and sides and sides['top'] <= 0.65 and sides['bulge'] > 1.0 and FLAT_DRIFT[0] <= sides['drift'] <= FLAT_DRIFT[1] \
                and sides['foot'] <= 0.3 and stroke['wide'] <= 0.45 and (hole := _bowl_hole(layers, stroke, space)):
            # A flat whose bowl touches the ledger line or the head of its note: the ink goes on to the right, but the
            # bowl still closes in its small piece of paper beside the lower part of the stroke.
            signs.append({'kind': 'flat', 'x0': float(stroke['x0']), 'x1': float(hole[1]), 'glued': True,
                          'place': pitch_place(staff, stroke['bottom'] - 0.6 * space), 'sides': sides,
                          'bowl_place': pitch_place(staff, hole[2]), 'top': stroke['top'], 'bottom': stroke['bottom']})
        elif 0.45 < stroke['wide'] and stroke['high'] <= 3.4:
            # Two strokes that the ink of a small hand joined.
            signs.append({'kind': 'sharp', 'x0': float(stroke['x0']), 'x1': float(stroke['x1']), 'place': stroke['place'],
                          'joined': True, 'top': stroke['top'], 'bottom': stroke['bottom']})
            emitted_sharp = True
            if FLAT_HEAVY and beams and sides and sides['top'] <= FLAT_HEAVY and sides['bulge'] > 1.0 \
                    and FLAT_DRIFT[0] <= sides['drift'] <= FLAT_DRIFT[1] and sides['foot'] <= 0.3:
                # The top of a sharp holds its two strokes; a bare stroke there, with the ink of a bowl at the right of
                # its lower part, is a heavy flat whose bowl the ink filled (see signs.note_signs).
                signs[-1]['heavy'] = {'kind': 'flat', 'x0': float(stroke['x0']), 'x1': float(stroke['x1']), 'heavy': True,
                                      'place': pitch_place(staff, stroke['bottom'] - 0.6 * space), 'sides': sides,
                                      'bowl_place': pitch_place(staff, sides['bowl']) if sides['bowl'] is not None else None,
                                      'top': stroke['top'], 'bottom': stroke['bottom']}
            if GLUED_WIDE and FLAT_GLUED and stroke['wide'] <= GLUED_WIDE and sides and sides['top'] <= 0.65 and sides['bulge'] > 1.0 \
                    and FLAT_DRIFT[0] <= sides['drift'] <= FLAT_DRIFT[1] and sides['foot'] <= 0.3 \
                    and (hole := _bowl_hole(layers, stroke, space)):
                # A glued flat whose stroke a bold pen drew wide (see GLUED_WIDE).
                signs[-1]['glued_flat'] = {'kind': 'flat', 'x0': float(stroke['x0']), 'x1': float(hole[1]), 'glued': True,
                                           'place': pitch_place(staff, stroke['bottom'] - 0.6 * space), 'sides': sides,
                                           'bowl_place': pitch_place(staff, hole[2]), 'top': stroke['top'], 'bottom': stroke['bottom']}
        elif STROKE_BOW and beams and 0.45 < stroke['wide'] and stroke['high'] > 3.4 \
                and (cut := bow_ends(layers, staff, stroke)) is not stroke and cut['high'] <= 3.4:
            # Two joined strokes that were followed into the end of a slur or a tie: the sign is the stroke without it.
            signs.append({'kind': 'sharp', 'x0': float(stroke['x0']), 'x1': float(stroke['x1']),
                          'place': pitch_place(staff, (cut['top'] + cut['bottom']) / 2), 'joined': True, 'bow': True,
                          'top': cut['top'], 'bottom': cut['bottom']})
            emitted_sharp = True
        if not beams and not emitted_sharp and 0.55 < stroke['wide'] <= max_wide and stroke['high'] <= 3.4:
            # A wide handwritten sharp can pass the flat-bowl shape test.
            # Emit a joined sharp candidate for key-signature chains without changing accidental detection.
            signs.append({'kind': 'sharp', 'x0': float(stroke['x0']), 'x1': float(stroke['x1']), 'place': stroke['place'],
                          'joined': True, 'top': stroke['top'], 'bottom': stroke['bottom']})
    return sorted(signs, key=lambda sign: sign['x0'])


def chain(signs: list[dict], kind: str, clef: str, start: float, least: float, space: float, present=None) -> tuple[list[dict], float]:
    """The longest chain of signs of one kind that stand in the order of a key signature under a clef, and how far
    they stand from their places (the mean, in pitch places). `start` is the left edge of the clef and `least` the
    column where the clef ends: no sign begins before it.

    A thick copy runs the first signs of a key signature together, and they are no longer read as signs. With GAPS
    and `present` (a function: is there ink of a sign at this column and pitch place?), two signs that follow each
    other at the places of the second and third sign (or later ones) stand for the whole signature, when ink
    stands where the signs before them must be. Those signs are in the chain with 'gap': True."""
    clef = 'G' if clef == 'G8vb' else clef
    places = (SHARP_PLACES if kind == 'sharp' else FLAT_PLACES)[clef]
    best, best_miss = [], 0.0
    own = [sign for sign in signs if sign['kind'] == kind]
    if GAPS and present:
        for one in own:
            for two in own:
                step = two['x0'] - one['x0']
                if not STEP[0] * space <= step <= STEP[1] * space:
                    continue
                # The two signs stand for the places that fit them best, under either clef: the first two signs of a
                # key signature stand near the places of the third and fourth, and they are no sign of lost ones.
                fits = {name: [abs(one['place'] - order[number]) + abs(two['place'] - order[number + 1])
                               for number in range(len(order) - 1)]
                        for name, order in (SHARP_PLACES if kind == 'sharp' else FLAT_PLACES).items()}
                for index in range(1, len(places) - 1):
                    if abs(one['place'] - places[index]) > GAPS[0] or abs(two['place'] - places[index + 1]) > GAPS[0]:
                        continue
                    if fits[clef][index] >= min(min(row[:index]) for row in fits.values()):
                        continue
                    first = one['x0'] - index * step
                    if first < least - 0.3 * space or not FIRST[0] * space <= first - start <= FIRST[1] * space:
                        continue
                    before = [{'kind': kind, 'x0': float(one['x0'] - (index - number) * step), 'place': float(places[number]), 'gap': True}
                              for number in range(index)]
                    if not all(present(sign['x0'], step, sign['place']) for sign in before):
                        continue
                    for sign in before:
                        sign['x1'] = sign['x0'] + 0.8 * step
                    found, miss = [*before, one, two], abs(one['place'] - places[index]) + abs(two['place'] - places[index + 1])
                    for sign in own:
                        if len(found) == len(places):
                            break
                        if STEP[0] * space <= sign['x0'] - found[-1]['x0'] <= STEP[1] * space \
                                and abs(sign['place'] - places[len(found)]) <= FIT:
                            miss += abs(sign['place'] - places[len(found)])
                            found.append(sign)
                    miss /= len(found) - index
                    if len(found) > len(best) or (len(found) == len(best) and miss < best_miss):
                        best, best_miss = found, miss
    for first in own:
        if not FIRST[0] * space <= first['x0'] - start <= FIRST[1] * space or first['x0'] < least \
                or abs(first['place'] - places[0]) > FIT:
            continue
        found, miss = [first], abs(first['place'] - places[0])
        for sign in own:
            if len(found) == len(places):
                break
            if STEP[0] * space <= sign['x0'] - found[-1]['x0'] <= STEP[1] * space \
                    and abs(sign['place'] - places[len(found)]) <= FIT:
                miss += abs(sign['place'] - places[len(found)])
                found.append(sign)
        miss /= len(found)
        if len(found) > len(best) or (len(found) == len(best) and miss < best_miss):
            best, best_miss = found, miss
    return best, best_miss


def reach_key(start: dict, staff: dict, clef: str, kind: str, count: int) -> list[list[dict]]:
    """The page's key holds on every staff (KEY_REACH): where a staff shows the first signs of the page's key under its
    clef and the chain stops before the page's number of signs, the next signs may stand further from the last
    one than STEP allows. A hand spaces its key signature wide. [the chain] when it then has `count` signs, else []."""
    space = staff['space']
    clef = 'G' if clef == 'G8vb' else clef
    places = (SHARP_PLACES if kind == 'sharp' else FLAT_PLACES)[clef]
    found = list((start['chains'].get((clef, kind)) or ([], 0.0))[0])
    if not found or any(sign.get('gap') for sign in found) or len(found) >= count:
        return []
    for sign in start['signs']:
        if len(found) == count:
            break
        if sign['kind'] == kind and STEP[0] * space <= sign['x0'] - found[-1]['x0'] <= KEY_REACH * space \
                and abs(sign['place'] - places[len(found)]) <= FIT:
            found.append(sign)
    return [found] if len(found) == count else []


def _after_quarter_rest(ink: np.ndarray, staff: dict, x: float) -> bool:
    """Check for a handwritten quarter rest close to a barline on a thick scan."""
    from .rests import _hand_zig_shape

    space = staff['space']
    if space < 10 or not staff['x0'] + 5 * space < x < staff['x1'] - 2 * space:
        return False
    # A thick staff line can connect the rest to the barline. Sample only the spaces.
    spans = [slice(round(y + 0.25 * space), round(y + 0.72 * space)) for y in staff['rows'][:4]]
    left = [ink[span, round(x - 1.5 * space):round(x - 0.35 * space)] for span in spans]
    if not all(s.size for s in left) or left[0].any():
        return False
    # Paper must separate both sides of the line from the rest and the next note.
    if any(ink[span, round(x + 0.35 * space):round(x + 0.7 * space)].any() for span in spans):
        return False
    rest = np.vstack(left[1:])
    return not rest[:, -max(1, round(0.08 * space)):].any() and _hand_zig_shape(rest, space)


def bare_lines(layers: dict, staff: dict, first: float, last: float) -> list[tuple[float, int, int]]:
    """The bare upright lines that cross a staff from its top line to its bottom line, in the columns first..last:
    the line that opens a system, and bar lines. Each: (its middle column, its first column, its last column). The
    long stroke of a treble clef or a stem can cross the staff too, but a clef's body or a head hangs on it; a bare
    line has nothing at its sides."""
    ink, free, space = layers['ink'], _free(layers), staff['space']
    top, bottom = int(staff['rows'][0]), int(staff['rows'][4])
    x0, x1 = max(0, int(first)), min(ink.shape[1], int(last))
    if x1 - x0 < 3:
        return []
    full = ink[top:bottom + 1, x0:x1].mean(axis=0) >= 0.9
    groups = []
    for column in np.nonzero(full)[0]:
        if groups and column - groups[-1][1] <= 2:
            groups[-1][1] = int(column)
        else:
            groups.append([int(column), int(column)])
    work = free[top:bottom + 1, x0:x1].copy()
    for begin, end in groups:
        work[:, max(0, begin - 2):end + 3] = 0
    side = max(3, int(0.35 * space))
    found = []
    for begin, end in groups:
        if end - begin + 1 > 0.7 * space:
            continue
        left = work[:, max(0, begin - 2 - side):max(0, begin - 2)]
        right = work[:, end + 3:end + 3 + side]
        x = (begin + end) / 2 + x0
        if ((left.size == 0 or left.mean() < 0.1) and (right.size == 0 or right.mean() < 0.1)
                or _after_quarter_rest(ink, staff, x)):
            found.append((x, begin + x0, end + x0))
    return found


def joining_lines(layers: dict, staff: dict, first: float, last: float) -> list[tuple[float, int, int]]:
    """The upright lines that cross a staff and go on to the next staff of its system (the line that opens the
    system, a bar line through the gap), in the columns first..last, as bare_lines() gives them. A clef that touches
    the opening line makes it no bare line; but no stroke of a clef and no stem goes on for JOINING staff spaces
    past the staff."""
    ink, space = layers['ink'], staff['space']
    others = [other['number'] for other in layers['staves'] if other['system'] == staff['system']]
    top, bottom = int(staff['rows'][0]), int(staff['rows'][4])
    x0, x1 = max(0, int(first)), min(ink.shape[1], int(last))
    reach = int(JOINING * space)
    spans = []
    if staff['number'] > min(others):
        spans.append((max(0, top - reach), top))
    if staff['number'] < max(others):
        spans.append((bottom + 1, min(ink.shape[0], bottom + 1 + reach)))
    if x1 - x0 < 3 or not spans:
        return []
    full = ink[top:bottom + 1, x0:x1].mean(axis=0) >= 0.9
    groups = []
    for column in np.nonzero(full)[0]:
        if groups and column - groups[-1][1] <= 2:
            groups[-1][1] = int(column)
        else:
            groups.append([int(column), int(column)])
    found = []
    for begin, end in groups:
        if end - begin + 1 > 0.7 * space:
            continue
        columns = ink[:, x0 + begin:x0 + end + 1]
        if any(y1 - y0 >= 0.8 * reach and columns[y0:y1].any(axis=1).mean() >= 0.95 for y0, y1 in spans):
            found.append(((begin + end) / 2 + x0, begin + x0, end + x0))
    return found


def _double_bar_clef(ink, staff, start, width):
    """Find the right edge of a double bar that touches a treble clef."""
    space = staff['space']
    top, bottom = round(staff['rows'][0]), round(staff['rows'][4])
    pad = round(0.75 * space)
    if (space < 10 or not 4.5 * space < width < 6.5 * space or top < pad
            or bottom + pad >= len(ink) or start < 0 or start + width > ink.shape[1]):
        return None
    strip = ink[:, start:start + width]
    full = strip[top:bottom + 1].mean(axis=0) > 0.85
    outside = ((strip[top - pad:top].mean(axis=0) > 0.8)
               & (strip[bottom + 1:bottom + pad + 1].mean(axis=0) > 0.8))
    # Both short strokes stop at the staff. The clef crosses both outer lines.
    opening = np.flatnonzero((full & ~outside)[:round(1.3 * space)])
    long = np.flatnonzero(full & outside)
    if (len(opening) >= 4 and 0.4 * space < opening[-1] - opening[0] < 1.1 * space
            and np.max(np.diff(opening)) > 0.2 * space and len(long) >= 2
            and 3.4 * space < long[0] and long[-1] - long[0] < 0.5 * space
            and 0.7 * space < width - long[-1] < 1.8 * space):
        return start + int(opening[-1])
    return None


def clef_shape(layers: dict, staff: dict, joining: list | None = None) -> dict:
    """The clef of a staff from its shape: {'clef': 'G', 'F' or None, 'x0', 'x1', 'over', 'under', 'wide'}. The clef
    is the first high mark that touches the staff, after the line that opens the system; `over` and `under` say how
    far it reaches past the top line and the bottom line, in staff spaces."""
    space, rows = staff['space'], staff['rows']
    free = _free(layers)
    top, bottom = rows[0], rows[4]
    y0, y1 = max(0, int(top - 3.2 * space)), min(free.shape[0], int(bottom + 2.6 * space))
    x0, x1 = max(0, int(staff['x0'] - 0.3 * space)), min(free.shape[1], int(staff['x0'] + 12 * space))
    region = free[y0:y1, x0:x1].copy()
    opening = bare_lines(layers, staff, x0, x1)
    if JOINING and joining is None:
        # A bass clef that touches the line that opens its system: with the line it is one mark that reaches far over
        # the staff, or no mark at all. The staff is read again with the line taken away, and that reading counts
        # only when it shows a bass clef that ends well over the bottom line: the rest of a treble clef that a hand
        # drew across the line, and the hook of a bracket under a thick copy's staff, are no such shape.
        more = sorted(set(opening) | set(joining_lines(layers, staff, x0, x1)))
        if more != opening:
            plain = clef_shape(layers, staff, opening)
            if plain['clef'] is None or plain['over'] >= JOINED[0]:
                shape = clef_shape(layers, staff, more)
                if shape['clef'] == 'F' and shape['under'] <= JOINED[1]:
                    return shape
            if OPEN_JOINED and OPENING and plain['clef']:
                # A mark before the line that opens the system is no clef where a clef stands right after the line, also
                # where that clef touches the line (OPENING), and where the other staves of the system show theirs.
                shape = clef_shape(layers, staff, more)
                if shape['clef'] and any(plain['x1'] <= begin and 0 <= shape['x0'] - end <= OPENING * space
                                         for _, begin, end in more if (_, begin, end) not in opening):
                    theirs = [_plain_clef(layers, other) for other in layers['staves']
                              if other['system'] == staff['system'] and other is not staff]
                    theirs = [x for x in theirs if x is not None]
                    if theirs and plain['x1'] <= min(theirs) \
                            and abs(shape['x0'] - float(np.median(theirs))) <= OPEN_JOINED * space:
                        return shape
            return plain
    elif joining is not None:
        opening = joining
    for _, begin, end in opening:
        region[:, max(0, begin - x0 - 2):max(0, end - x0 + 3)] = 0
    # The staff lines were taken away: a thin mark is joined again over the rows of the lines.
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((int(staff['thick'] + 3) | 1, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    found = []
    for label in range(1, count):
        x, y, wide, high, area = stats[label]
        if y + high - 1 < top - y0 + 0.5 * space or y > bottom - y0 - 0.5 * space or wide < 1.4 * space or high < 2.0 * space:
            continue
        over, under = (top - (y0 + y)) / space, (y0 + y + high - 1 - bottom) / space
        if over >= 0.7 and under >= 0.3 or over >= 1.2:
            clef = 'G'
        elif -0.8 <= over <= 0.7 and -2.2 <= under <= 0.4:
            clef = 'F'          # a bass clef hangs from the top line and ends over the bottom line
        elif G_TAIL and G_TAIL[0] <= under <= G_TAIL[2] and high >= G_TAIL[1] * space and over >= -0.5 \
                and x0 + x - staff['x0'] <= G_TAIL[3] * space:
            clef = 'G'          # a treble clef of a hand that stays under the top line: its tail hangs under the staff
        else:
            continue
        found.append((x, y, wide, high, clef, over, under))
    found.sort()
    if OPENING and len(found) >= 2:
        # The lines of a staff can go on to the left of the line that opens the system, and the shadow of a binding
        # stands there. A mark before that line is no clef when a clef stands right after the line.
        for _, begin, end in opening:
            before = [mark for mark in found if x0 + mark[0] + mark[2] <= begin]
            after = [mark for mark in found if 0 <= x0 + mark[0] - end <= OPENING * space]
            if before and after:
                found = [mark for mark in found if x0 + mark[0] + mark[2] > begin]
                break
    best = found[0] if found else None
    if best is None:
        return {'clef': None, 'x0': float(staff['x0']), 'x1': float(staff['x0']), 'over': 0.0, 'under': 0.0, 'wide': 0.0,
                'left': float(staff['x0'])}
    x, y, wide, high, clef, over, under = best
    # Where the staff begins: at the line that opens the system, when the clef stands right after one.
    left = [end for _, begin, end in opening if 0 <= x0 + x - end <= OPENING * space] if OPENING else []
    width = min(wide, 3.4 * space)
    if clef == 'G' and min(over, under) > 1.1:
        edge = _double_bar_clef(layers['ink'], staff, x0 + x, wide)
        if edge is not None:
            left.append(edge)
            width = wide
    return {'clef': clef, 'x0': float(x0 + x), 'x1': float(x0 + x + width), 'over': over, 'under': under,
            'wide': wide / space, 'left': float(max(left)) if left else float(staff['x0'])}


def _plain_clef(layers: dict, staff: dict) -> float | None:
    """Where the clef of a staff begins as its shape shows it with the bare lines only (OPEN_JOINED), or None."""
    space = staff['space']
    x0, x1 = max(0, int(staff['x0'] - 0.3 * space)), min(_free(layers).shape[1], int(staff['x0'] + 12 * space))
    shape = clef_shape(layers, staff, bare_lines(layers, staff, x0, x1))
    return shape['x0'] if shape['clef'] else None


def eight_holes(layers: dict, staff: dict, shape: dict) -> float:
    """How much of a small 8 stands under a treble clef: the share of its two holes in the ink around them (0.0
    when no two holes stand one over the other there). An 8 is a thin line around two holes; two specks in the
    thick ink of a bracket or of a binding's shadow are far less of it."""
    if shape.get('clef') != 'G':
        return 0.0
    space, bottom = staff['space'], staff['rows'][4]
    free = _free(layers)
    y0 = int(bottom + EIGHT[0] * space)
    y1 = min(free.shape[0], int(bottom + min(max(shape['under'], 1.0) + EIGHT[1], EIGHT[2]) * space) + 1)
    x0, x1 = max(0, int(shape['x0'] - 0.3 * space)), min(free.shape[1], int(shape['x1'] + 0.3 * space) + 1)
    if y1 - y0 < 0.6 * space or x1 - x0 < space:
        return 0.0
    crop = free[y0:y1, x0:x1].astype(np.uint8)
    count, _, stats, middles = cv2.connectedComponentsWithStats(1 - crop, connectivity=4)
    holes = []
    for label in range(1, count):
        x, y, wide, high, area = (int(value) for value in stats[label])
        if x == 0 or y == 0 or x + wide == crop.shape[1] or y + high == crop.shape[0]:
            continue        # the paper around the figure
        if EIGHT[3] * space * space <= area <= EIGHT[4] * space * space and max(wide, high) <= 0.8 * space:
            holes.append((float(middles[label][0]), float(middles[label][1]), area))
    best = 0.0
    for cx, cy, first in holes:
        for ox, oy, second in holes:
            if not (EIGHT[5] * space <= oy - cy <= EIGHT[6] * space and abs(ox - cx) <= 0.45 * space):
                continue
            # The figure around the two holes is as narrow as a small number.
            around = crop[max(0, int(cy - 0.3 * space)):int(oy + 0.3 * space) + 1,
                          max(0, int(min(cx, ox) - space)):int(max(cx, ox) + space) + 1]
            columns = np.flatnonzero(around.any(axis=0))
            if len(columns) and columns[-1] - columns[0] + 1 <= EIGHT[7] * space:
                best = max(best, (first + second) / max(1.0, float(around.sum())))
    return best


def octave_mark(layers: dict, staff: dict, shape: dict) -> bool:
    """True when a small 8 hangs under a treble clef: the staff sounds an octave lower (the tenors' clef). The 8 is
    two small holes, one over the other, in a figure about one staff space high, under the clef's tail; it often
    touches the tail, so it is looked for by its holes and not as a piece of its own."""
    return bool(EIGHT) and eight_holes(layers, staff, shape) >= EIGHT[8]


def worn_key(layers: dict, staff: dict, first: float, last: float) -> dict:
    """The key that the marks after a clef show by their places alone: {'G': key, 'F': key} for a treble and a bass
    clef (0: none). A mark is a run of columns with ink (without the staff lines) between the columns first and
    last. See KEY_WORN."""
    free, space, rows = _free(layers), staff['space'], staff['rows']
    fit, narrow, wide, low, high, least, begin, step, count = KEY_WORN
    top, bottom = max(0, int(rows[0] - 2.2 * space)), min(free.shape[0], int(rows[4] + 1.2 * space))
    first, last = max(0, int(round(first))), min(free.shape[1], int(round(last)))
    band = free[top:bottom, first:last]
    inked = np.concatenate(([0], (band.sum(axis=0) > 0).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(inked))
    marks = []
    for left, right in zip(edges[::2], edges[1::2]):
        part = band[:, left:right].sum(axis=1).astype(float)
        inside = np.flatnonzero(part)
        mark = {'x0': first + left, 'x1': first + right - 1, 'wide': (right - left) / space, 'mass': part.sum() / space / space,
                'high': (inside[-1] - inside[0] + 1) / space,
                'place': pitch_place(staff, top + float((part * np.arange(len(part))).sum() / part.sum()))}
        # The dots of a bass clef, a speck and a stem are no signs.
        if mark['wide'] >= narrow:
            marks.append(mark)
    out = {}
    for clef in ('G', 'F'):
        best = 0
        for sort, order, lift in ((1, SHARP_PLACES[clef], 0.0), (-1, FLAT_PLACES[clef], FLAT_MIDDLE)):
            found, edge = 0, first
            for mark in marks:
                if mark['x0'] - edge > (step if found else begin) * space:
                    break
                signs = max(1, int(round(mark["wide"] / 1.05)))
                places = order[found:found + signs]
                if len(places) < signs or signs > 3:
                    break
                span = (max(places) - min(places)) / 2
                if not (narrow * signs <= mark['wide'] <= wide * signs and low + span <= mark['high'] <= high + span
                        and mark['mass'] >= least * signs and abs(mark['place'] - (sum(places) / signs + lift)) <= fit):
                    break
                found, edge = found + signs, mark['x1']
            if found >= count and found > abs(best):
                best = sort * found
        out[clef] = best
    return out


def key_end(layers: dict, staff: dict, first: float, last: float, clef: str, key: int) -> tuple | None:
    """Where a key signature ends that the marks after a clef show by their places, for a clef and a key that are
    known: (the first column of its first mark, the last column of its last mark, the first column of its last
    mark), or None where the marks do not stand as the signs of this key do. A mark is a run of columns with ink
    (without the staff lines) between the columns first and last; the measures are those of worn_key(). See
    KEY_PLACES."""
    free, space, rows = _free(layers), staff['space'], staff['rows']
    fit, narrow, wide, low, high, least, begin, step, _ = KEY_WORN
    top, bottom = max(0, int(rows[0] - 2.2 * space)), min(free.shape[0], int(rows[4] + 1.2 * space))
    first, last = max(0, int(round(first))), min(free.shape[1], int(round(last)))
    if not key or last - first < space:
        return None
    band = free[top:bottom, first:last]
    inked = np.concatenate(([0], (band.sum(axis=0) > 0).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(inked))
    marks = []
    for left, right in zip(edges[::2], edges[1::2]):
        part = band[:, left:right].sum(axis=1).astype(float)
        inside = np.flatnonzero(part)
        marks.append((first + left, first + right - 1, (right - left) / space, (inside[-1] - inside[0] + 1) / space,
                      part.sum() / space / space, pitch_place(staff, top + float((part * np.arange(len(part))).sum() / part.sum()))))
    clef = 'G' if clef == 'G8vb' else clef
    order, lift = (SHARP_PLACES[clef], 0.0) if key > 0 else (FLAT_PLACES[clef], FLAT_MIDDLE)
    edge = first
    for skip in range(min(len(marks), KEY_PLACES[3] + 1)):
        found, last_x, start = 0, edge, None
        for x0, x1, width, tall, mass, place in marks[skip:]:
            if x0 - last_x > (step if found else begin) * space:
                break
            # Marks that ran together count as the signs that fit in their width, and no more than the key has.
            signs = min(max(1, int(round(width / 1.05))), abs(key) - found, 3)
            places = order[found:found + signs]
            span = (max(places) - min(places)) / 2
            if not (narrow * signs <= width <= wide * signs and low + span <= tall <= high + span
                    and mass >= least * signs and abs(place - (sum(places) / signs + lift)) <= fit):
                break
            start = x0 if start is None else start
            found, last_x = found + signs, x1
            if found == abs(key):
                return float(start), float(x1), float(x0)
        # A mark before the first sign is of the clef: a speck, the last tip of a wide clef, a dot of a bass clef.
        x0, x1, width, _, _, place = marks[skip]
        if x0 - edge > begin * space or not (width < narrow or clef == 'F' and width < KEY_PLACES[1] and abs(place - 2) <= KEY_PLACES[2]):
            break
        edge = x1
    return None


def read_start(layers: dict, index: int) -> dict:
    """The beginning of a staff: {'clef' (from its shape), 'x0', 'x1' (of the clef), 'key' (sharps (+) or flats (-)),
    'key_clef' (the clef that the heights of the key signature show, or None), 'miss' (how far the signs stand from
    their places, in pitch places), 'end' (the x where the clef and the key signature end), 'chains' (every chain
    that was found: (clef, kind) -> (signs, miss))}."""
    staff = layers['staves'][index]
    space = staff['space']
    shape = clef_shape(layers, staff)
    # A handwritten meter can look like a bass clef when the copy cuts off the real clef.
    left = float(staff['x0'])
    if (TIME and shape['clef'] == 'F' and shape['x0'] - left >= 4.5 * space
            and max(abs(shape['over']), abs(shape['under'])) < 0.4):
        margin = dict(clef=None, x0=left, x1=left, over=0.0, under=0.0, wide=0.0, left=left)
        other = _read_start(layers, index, margin)
        meter = other['time']
        if (meter and not meter.get('common') and other['key'] <= -2 and not other['gaps']
                and other['miss'] <= 0.35 and other['end'] <= meter['x0']
                and all(abs(meter[edge] - shape[edge]) < 0.2 * space for edge in ('x0', 'x1'))):
            return other
    row = _read_start(layers, index, shape)
    # If the next sign could cross the search boundary, look for the rest of this sequence before a meter.
    key = row['key']
    if (not TIME or row['time'] or not 2 <= abs(key) < 7 or row['gaps']
            or not shape['clef'] or row['key_clef'] != shape['clef']
            or row['end'] + STEP[1] * space < shape['x0'] + START_WIDTH * space):
        return row

    # Allow seven signs at the widest spacing, the last sign itself, and room for the meter.
    wider = _read_start(layers, index, shape, FIRST[1] + 7 * STEP[1] + TIME[1])
    if (not wider['time'] or wider['end'] > wider['time']['x0'] or wider['gaps']
            or wider['key_clef'] != row['key_clef'] or key * wider['key'] <= 0 or abs(wider['key']) <= abs(key)):
        return row
    chain_id = (row['key_clef'], 'sharp' if key > 0 else 'flat')
    if wider['chains'][chain_id][0][:abs(key)] != row['chains'][chain_id][0]:
        return row
    return wider


def _joined_key_sharp(layers: dict, staff: dict, sign: dict, time: dict) -> bool:
    """Check for two upright strokes and two thick crossbars before the meter."""
    bare = layers.get('bare')
    space = staff['space']
    x = round((sign['x0'] + sign['x1']) / 2)
    y = round(staff['rows'][2] - sign['place'] * space / 2)
    w, h = round(space), round(1.55 * space)
    if (bare is None or space < 8 or x < w or y < h or x + w > time['x0']
            or y + h > bare.shape[0] or x + w > bare.shape[1]):
        return False
    mask = bare[y-h:y+h, x-w:x+w]
    columns = np.flatnonzero(np.count_nonzero(mask, axis=0) >= 2.1 * space)
    strokes = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if (len(strokes) != 2 or not 0.27 * space <= strokes[1].mean() - strokes[0].mean() <= 0.75 * space
            or not strokes[0][-1] < w < strokes[1][0]):
        return False
    # Level the crossbars. Their ends can extend past the upright strokes into the first note search area.
    rows, cols = np.nonzero(mask)
    levels = rows + np.rint(0.22 * (cols - w)).astype(int)
    peaks = np.flatnonzero(np.bincount(levels + w) >= 1.2 * space) - w - h
    bars = np.split(peaks, np.flatnonzero(np.diff(peaks) > 1) + 1)
    return (len(bars) == 2 and min(map(len, bars)) >= 0.16 * space
            and -0.8 * space <= bars[0].mean() <= -0.25 * space
            and 0.25 * space <= bars[1].mean() <= 0.8 * space)


def _read_start(layers: dict, index: int, shape: dict, width: float = START_WIDTH) -> dict:
    staff = layers['staves'][index]
    space = staff['space']
    start = shape['x0'] if shape['clef'] else float(staff['x0'])
    strokes = start_strokes(layers, staff, int(start + 0.8 * space), int(start + width * space))
    signs = sign_candidates(layers, staff, strokes)
    # A sign stands after the clef. A clef wider than a clef can be has a sign that touches it: then the sign may
    # begin where a narrow clef ends.
    least = shape['x1'] - 0.25 * space if shape['wide'] <= 3.4 else shape['x0'] + 2.0 * space
    time = None
    if TIME:
        # The strokes of the numbers of a time signature are no sharps and no flats.
        time = start_sign(layers, staff, shape['x1'] - TIME[0] * space, start + width * space)
        if time:
            # And a flat after the sign of common time is the flat of the first note, not a key signature.
            last = float('inf') if time.get('common') else time['x1'] + 0.2 * space
            signs = [sign for sign in signs if not time['x0'] - 0.2 * space <= (sign['x0'] + sign['x1']) / 2 <= last]
    # Validate and relabel key-signature candidates with local offline AccNet when neural models are enabled:
    # filters text/digit false sharps (e.g. "TROPARION", 9/8) and corrects thick handwritten flats misread as sharps.
    acc_w = classify.load_acc_weights() if headnet.weights() is not None else None
    if acc_w is not None and signs:
        cand_idx = [
            i for i, sg in enumerate(signs)
            if sg['x0'] <= start + 10.5 * space and -5.0 <= sg['place'] <= 5.5
        ]
        if cand_idx:
            pts_acc = [
                (index, 0.5 * (signs[i]['x0'] + signs[i]['x1']), staff['rows'][2] - 0.5 * space * signs[i]['place'])
                for i in cand_idx
            ]
            ap = classify.classify_accidentals(layers, pts_acc, acc_w)
            drop_acc: set[int] = set()
            for i, pr in zip(cand_idx, ap):
                p_no, p_sh, p_fl, p_na = float(pr[0]), float(pr[1]), float(pr[2]), float(pr[3])
                x0_i = signs[i]['x0']
                if p_no >= 0.96 and max(p_sh, p_fl, p_na) <= 0.03:
                    drop_acc.add(i)
                elif signs[i]['kind'] == 'sharp' and p_fl >= 0.85 and p_sh <= 0.10:
                    has_flat = any(
                        j != i and j not in drop_acc and signs[j]['kind'] == 'flat'
                        and abs(signs[j]['x0'] - x0_i) <= 0.35 * space
                        for j in range(len(signs))
                    )
                    if has_flat:
                        drop_acc.add(i)
                    else:
                        signs[i] = dict(signs[i], kind='flat', acc_relabel=True)
                elif signs[i]['kind'] == 'flat' and p_sh >= 0.85 and p_fl <= 0.10:
                    has_sharp = any(
                        j != i and j not in drop_acc and signs[j]['kind'] == 'sharp'
                        and abs(signs[j]['x0'] - x0_i) <= 0.35 * space
                        for j in range(len(signs))
                    )
                    if has_sharp:
                        drop_acc.add(i)
                    else:
                        signs[i] = dict(signs[i], kind='sharp', acc_relabel=True)
            if drop_acc:
                signs = [sg for i, sg in enumerate(signs) if i not in drop_acc]
            # Deduplicate same-stroke same-kind candidates, preferring native geometry over relabeled ones.
            dedup_s: list[dict] = []
            for sg in signs:
                dup_i = next(
                    (j for j, ex in enumerate(dedup_s)
                     if ex['kind'] == sg['kind'] and abs(ex['x0'] - sg['x0']) <= 0.15 * space),
                    None,
                )
                if dup_i is None:
                    dedup_s.append(sg)
                elif not sg.get('acc_relabel') and dedup_s[dup_i].get('acc_relabel'):
                    dedup_s[dup_i] = sg
            signs = dedup_s
    chains = {}

    def present(x: float, step: float, place: float) -> bool:
        """True when ink of the size of a sign stands at the column x and the pitch place."""
        row = staff['rows'][2] - place * space / 2
        return _ink(layers, x, x + 0.8 * step, row - 1.5 * space, row + 0.8 * space) >= GAPS[1] * space * space

    for kind in ('sharp', 'flat'):
        plain = {clef: chain(signs, kind, clef, start, least, space) for clef in ('G', 'F')}
        # Signs that ran together are looked for only where no two signs of this kind stand well in order as they are.
        if GAPS and not any(len(found) >= 2 and miss <= GAPS[2] for found, miss in plain.values()):
            plain = {clef: chain(signs, kind, clef, start, least, space, present) for clef in ('G', 'F')}
        for clef, (found, miss) in plain.items():
            if found:
                chains[(clef, kind)] = (found, miss)
    out = dict(shape, key=0, key_clef=None, miss=0.0, end=shape['x1'], chains=chains, signs=signs, time=time, weak=False, gaps=0,
               eight=octave_mark(layers, staff, shape), staff_width=float(staff['x1'] - staff['x0']))
    if KEY_WORN and shape['clef']:
        out['worn'] = worn_key(layers, staff, shape['x1'] + 1, min(start + width * space, time['x0'] - 1 if time else float('inf')))
    if not chains:
        return out
    # The best chain: the most signs; then the clef of the shape; then the nearest to its places.
    def rank(item):
        (clef, kind), (found, miss) = item
        return (len(found), miss <= 0.7 or clef == shape['clef'], clef == shape['clef'], -miss)
    (clef, kind), (found, miss) = max(chains.items(), key=rank)
    # A lone flat/sharp sitting far after the clef (>= 1.25*sp) and immediately hugging a notehead body
    # (within <= 0.72*sp on bare ink) is an accidental on the first note, not a key signature.
    confirmed = (len(found) == 1 and kind == 'sharp' and clef == shape['clef'] and miss <= 0.3
                 and found[0].get('joined') and found[0]['x0'] > shape['x1'] and time is not None
                 and _joined_key_sharp(layers, staff, found[0], time))
    if (not confirmed and len(found) == 1 and shape['clef'] is not None
            and found[0]['x0'] - shape['x1'] >= 1.25 * space):
        sg0 = found[0]
        bare = layers.get('bare')
        if bare is not None:
            xa = max(0, int(sg0['x1'] + 0.03 * space))
            xb = min(bare.shape[1], int(sg0['x1'] + 0.72 * space) + 1)
            ys = float(staff['rows'][2]) - 0.5 * space * float(sg0['place'])
            ya = max(0, int(ys - 1.5 * space))
            yb = min(bare.shape[0], int(ys + 1.5 * space) + 1)
            if xb > xa and yb > ya and float(bare[ya:yb, xa:xb].sum()) >= 0.20 * space * space:
                return out
    # One mark alone that is no clear sign (two strokes that ran together), or that stands inside the clef or at a
    # staff whose clef was not found, is a weak witness: a part of the clef looks like that too.
    weak = (len(found) == 1 and not confirmed and (bool(found[0].get('joined')) or shape['clef'] is None
                                                   or found[0]['x0'] < shape['x1'] - 0.25 * space))
    out.update(key=len(found) if kind == 'sharp' else -len(found), key_clef=clef, miss=miss, end=max(shape['x1'], found[-1]['x1']),
               weak=weak, gaps=sum(1 for sign in found if sign.get('gap')))
    return out


def vote_key(rows: list[dict], before: int | None = None) -> int:
    """The key of a page from what its staves show: each row {'clef', 'key', 'miss'} as read_start() gives them.

    The key signature holds for the whole page, so the staves vote. A copy loses signs more easily than it gains
    them: a key that some staves show well wins over the staves that show none (KEY_LOST), and a key of more signs
    wins over a key of fewer signs of its sort (KEY_STRONG). A page that shows no key at all has the key of the
    page before it (`before`): many hand copies write the key signature on the first line only."""
    # Exclude short tail systems (e.g. a 2-bar pasted Amen at page bottom) from overriding the main hymn's key;
    # system_keys() still assigns those tail systems their own distinct key signature.
    vote_rows = rows
    widths = [float(r.get('staff_width', 0.0)) for r in rows]
    max_w = max(widths) if widths else 0.0
    if max_w > 0.0:
        full_rows = [r for r, w in zip(rows, widths) if w >= 0.55 * max_w]
        if len(full_rows) >= 2:
            vote_rows = full_rows
    votes = {}
    for row in vote_rows:
        # A staff whose clef the copy lost, and that shows no sign, says nothing about the key.
        if row['clef'] or row['key']:
            votes[row['key']] = votes.get(row['key'], 0) + 1
    strong = {row['key'] for row in vote_rows if row['key'] and not row.get('weak')
              and row.get('miss', 0.0) <= 0.75
              and (not row['clef'] or row.get('key_clef') == row['clef'])}
    key = max(votes, key=lambda value: (votes[value], value in strong if value != 0 else False, value == 0)) if votes else 0
    _multi_zero_split = False
    if key == 0 and len(vote_rows) >= 6:
        _nz_idx = [i for i, r in enumerate(vote_rows) if r['key'] != 0]
        if _nz_idx:
            # Contiguous tail hymn in a non-zero key after >= 4 clean key=0 staves on a single page (e.g. C major followed by +1/+2).
            if len(vote_rows) <= 12 and _nz_idx[0] >= 4 and _nz_idx == list(range(_nz_idx[0], len(vote_rows))):
                _multi_zero_split = True
            # Contiguous head hymn (>= 2 non-zero staves) followed by >= 5 clean key=0 staves starting with a time sign.
            elif (_nz_idx[0] == 0 and len(_nz_idx) >= 2 and _nz_idx == list(range(len(_nz_idx)))
                  and len(vote_rows) - len(_nz_idx) >= 5 and vote_rows[len(_nz_idx)].get('time') is not None):
                _multi_zero_split = True
    if key == 0 and KEY_LOST and not _multi_zero_split:
        shown = {}
        clear = {row['key'] for row in vote_rows if row['key'] and row['miss'] <= KEY_LOST[0] and not row.get('weak')}
        for row in vote_rows:
            # An unclear mark is a witness only beside a clear one for the same key.
            if row['key'] and row['miss'] <= KEY_LOST[0] and not (KEY_WEAK and row.get('weak') and row['key'] not in clear):
                shown[row['key']] = shown.get(row['key'], 0) + 1
        n_cleffed = sum(1 for row in vote_rows if row['clef'] or row['key'])
        min_lost = max(KEY_LOST[1], math.ceil(0.22 * n_cleffed))
        good = [(count, abs(value), value) for value, count in shown.items() if count >= min_lost]
        if good:
            key = max(good)[2]
        elif len(clear) == 1:
            ck = next(iter(clear))
            n_clear_ck = sum(1 for row in vote_rows if row['key'] == ck and row['miss'] <= KEY_LOST[0] and not row.get('weak'))
            n_any_ck = sum(1 for row in vote_rows if row['key'] == ck and row['miss'] <= 1.15)
            if n_clear_ck >= KEY_LOST[1] and n_any_ck >= max(KEY_LOST[1] + 2, math.ceil(0.30 * n_cleffed)):
                key = ck
        if key == 0 and len(rows) > len(vote_rows):
            # If full-width staves lost signs on a shadowed/faded edge, allow clear same-sign consensus across all staves
            # when zero staves clearly show the opposite accidental sign.
            all_shown: dict[int, int] = {}
            for row in rows:
                if row['key'] and row['miss'] <= KEY_LOST[0] and not row.get('weak'):
                    all_shown[row['key']] = all_shown.get(row['key'], 0) + 1
            all_good = [
                (cnt, abs(val), val) for val, cnt in all_shown.items()
                if cnt >= max(KEY_LOST[1], math.ceil(0.30 * len(rows)))
                and any(r['key'] * val > 0 and r['miss'] <= 0.50 and not r.get('weak') for r in vote_rows)
                and not any(r['key'] * val < 0 and r['miss'] <= 0.50 and not r.get('weak') for r in rows)
            ]
            if all_good:
                key = max(all_good)[2]
    if KEY_STRONG and not _multi_zero_split:
        for sort in (-1, 1):
            shown = {}
            # Signs that were added for run-together ones (GAPS) are a guess. Where more staves show fewer signs of
            # this sort clearly, the copy did not run them together, and the guess is no witness.
            guessed = sum(1 for row in vote_rows if row['key'] * sort >= 2 and row.get('gaps'))
            fewer = sum(1 for row in vote_rows if row['key'] * sort >= 1 and not row.get('gaps') and not row.get('weak')
                        and row['miss'] <= KEY_STRONG[0])
            for row in vote_rows:
                if row['key'] * sort >= 2 and row['miss'] <= KEY_STRONG[0] \
                        and not (KEY_GUESS and row.get('gaps') and guessed <= fewer):
                    shown[row['key']] = shown.get(row['key'], 0) + 1
            if KEY_MORE:
                # A staff that shows more signs is a witness for fewer too: the copy lost the rest elsewhere.
                shown = {value: sum(count for other, count in shown.items() if abs(other) >= abs(value)) for value in shown}
            good = [value for value, count in shown.items() if count >= min(KEY_STRONG[1], max(1, len(vote_rows) // 2))]
            # A page of two pieces: where a staff shows a key of the other sort well, the more signs are no lost signs.
            other = KEY_OTHER and any(row['key'] * sort < 0 and row['miss'] <= KEY_OTHER and not row.get('weak') for row in vote_rows)
            if good and not other and key * sort >= 0 and abs(max(good, key=abs)) > abs(key):
                key = max(good, key=abs)
    if key == 0 and KEY_WORN:
        # Signs worn down to marks without a shape: half of the staves show the key by the places of the marks.
        shown = {}
        for row in vote_rows:
            # Under the clef that the staff's shape shows: the numbers of a time signature that was not found stand
            # where two sharps of the other clef would.
            value = (row.get('worn') or {}).get(row['clef'], 0)
            if value:
                shown[value] = shown.get(value, 0) + 1
        clear = sum(1 for row in vote_rows if row['clef'])
        good = [
            (count, abs(value), value) for value, count in shown.items()
            if count >= max(2, (clear + 1) // 2)
            and not any(r['key'] * value < 0 and r['miss'] <= 0.50 and not r.get('weak') for r in rows)
        ]
        if good:
            key = max(good)[2]
    if key == 0 and before:
        key = before
    return key


def page_key(rows: list[dict], own: int, hymn: int | None) -> int:
    """The key of a page of a hymn: `own` is what its staves voted for, and `hymn` what the staves of all pages of
    the hymn voted for together. The key signature holds for the whole hymn: a page keeps another key only where
    more than KEY_HYMN of its staves show it clearly (a page with another piece)."""
    if hymn is None or KEY_HYMN is None or own == hymn:
        return own
    clear = sum(1 for row in rows if row['key'] == own and row['key'] and row['miss'] <= KEY_LOST[0]
                and not row.get('weak') and not row.get('gaps'))
    return own if clear > KEY_HYMN * len(rows) else hymn


def hymn_key(pages: list[list[dict]]) -> int | None:
    """The key that the staves of all pages of a hymn vote for together: `pages` holds what read_start() gave for
    each staff of each page. None with fewer than two pages: a page alone has only its own vote."""
    rows = [row for page in pages for row in page]
    return vote_key(rows) if len(pages) >= 2 and rows else None


def _repeated_signature(rows: list[dict], own: int, whole: int) -> bool:
    """Check repeated signs when the page vote differs from the book key."""
    shown = [row for row in rows if row['key'] == own and row.get('key_clef')]
    if len(shown) < KEY_LOST[1] or len(shown) < KEY_HYMN * len(rows):
        return False
    # A clear conflicting signature can indicate two movements on this page.
    aligned = [row for row in rows if row['key'] and row['clef'] and row['clef'] == row.get('key_clef')
               and row['miss'] <= KEY_LOST[0]]
    if any(row['key'] != own for row in aligned):
        return False
    if own * whole > 0:
        # Damage can hide one of several sharps or flats. Require a majority and two clear positions.
        clefs = sum(bool(row['clef']) for row in rows)
        return len(aligned) >= KEY_LOST[1] and len(shown) > KEY_HYMN * clefs
    return True


def hymn_page_keys(pages: list[list[dict] | None], *,
                   dividers: set[int] | None = None) -> tuple[int | None, list[int | None]]:
    """Keep repeated signatures on a page even when some signs are faint.

    A page without Western music can separate two movements. A digital Western page can continue the same movement.
    An opening with clear clefs and no signs can have its own key.
    Within a continuous section, require different repeated signatures on each side of a passage without signs.
    """
    whole = hymn_key([page for page in pages if page])
    keys = [whole] * len(pages)
    if whole is None or KEY_LOST is None or KEY_HYMN is None:
        return whole, keys

    votes = [vote_key(page) if page else None for page in pages]
    for i, (page, vote) in enumerate(zip(pages, votes)):
        if vote and vote != whole and page_key(page, vote, whole) == whole and _repeated_signature(page, vote, whole):
            keys[i] = vote
    if not whole:
        return whole, keys

    # An opening without signs can precede a signed movement or follow a page of prose.
    scans = [i for i, page in enumerate(pages) if page]
    if dividers and any(scans[0] < i < scans[-1] for i in dividers):
        opening = True
        for i, page in enumerate(pages):
            if not page:
                opening = i in dividers
            elif votes[i]:
                opening = False
            elif opening:
                clefs = [r for r in page if r['clef']]
                clear = [r for r in clefs if r['miss'] <= KEY_LOST[0] and not r.get('weak') and not r.get('gaps')]
                empty = [r for r in clear if r['key'] == 0]
                # A treble clef wider than the staff height can hide a flat in its ink.
                # Require a separate clef that spans the staff and has a visible tail.
                treble = [r for r in empty if r['clef'] == 'G']
                if treble and not any(r['wide'] <= 4 and r['over'] >= 0 and r['under'] > 0 for r in treble):
                    continue
                if (len(empty) >= KEY_LOST[1] and len(empty) > KEY_HYMN * len(clefs)
                        and len(clear) - len(empty) < KEY_LOST[1]):
                    keys[i] = 0

    sections = []
    for key, indices in groupby(range(len(pages)), key=votes.__getitem__):
        positions = list(indices)
        rows = [row for i in positions for row in pages[i] or ()]
        clear = sum(1 for row in rows if row['clef'] and row['key'] == key and row['miss'] <= KEY_LOST[0]
                    and not row.get('weak') and not row.get('gaps'))
        confirmed = len(positions) >= 2 and clear > KEY_HYMN * len(rows)
        sections.append((key if confirmed else None, positions))

    for (before, _), (key, positions), (after, _) in zip(sections, sections[1:], sections[2:]):
        if key == 0 and before and after and before != after:
            for i in positions:
                keys[i] = 0
    return whole, keys


def system_keys(rows: list[dict], systems: list[int], key: int, staves: list[dict] | None = None,
                key_before: int | None = None) -> list[int]:
    """The key of each staff: the page's key, or with KEY_SYSTEM the key that all the staves of its system show well.
    A system that shows fewer signs of the page's sort has lost signs, and it keeps the page's key."""
    keys = [key] * len(rows)
    if not KEY_SYSTEM:
        return keys
    for system in sorted(set(systems)):
        own = [index for index, value in enumerate(systems) if value == system]
        shown = {rows[index]['key'] for index in own}
        if len(own) < 2 or len(shown) != 1 or shown == {key} or shown == {0}:
            continue
        other = shown.copy().pop()
        if other * key > 0 and abs(other) < abs(key):
            continue
        if all(rows[index]['miss'] <= KEY_SYSTEM and not rows[index].get('weak') for index in own):
            for index in own:
                keys[index] = other
    # Single-staff two-section page (e.g. a hymn in 1 flat followed by a second piece in C major on the same page):
    # if every system has 1 staff (len >= 6) and a contiguous prefix or suffix of >= 3 staves all clearly show
    # the same non-zero key while >= 75% of the remaining staves (>= 3) show the page key and none show the other key,
    # preserve that section's key.
    if len(rows) >= 6 and len(set(systems)) == len(rows):
        def _same_other(row: dict, target: int) -> bool:
            return (row['key'] == target and target != 0 and target != key
                    and not (target * key > 0 and abs(target) < abs(key))
                    and row['miss'] <= 1.15)

        def _clear_anchor(row: dict, target: int) -> bool:
            return _same_other(row, target) and row['miss'] <= KEY_SYSTEM and not row.get('weak')

        k0 = rows[0]['key']
        if _same_other(rows[0], k0):
            pref = 0
            while pref < len(rows) and _same_other(rows[pref], k0):
                pref += 1
            block, rest = rows[:pref], rows[pref:]
            if (pref >= 3 or (pref >= 2 and rest[0].get('time') is not None)) \
                    and len(rest) >= (3 if pref >= 3 else 4) and any(_clear_anchor(r, k0) for r in block) \
                    and (all(r['key'] == 0 for r in rest) if pref == 2 else sum(1 for r in rest if r['key'] == key) >= 0.75 * len(rest)) \
                    and not any(_same_other(r, k0) for r in rest):
                for idx in range(pref):
                    keys[idx] = k0
        kn = rows[-1]['key']
        if _same_other(rows[-1], kn):
            suff = 0
            while suff < len(rows) and _same_other(rows[len(rows) - 1 - suff], kn):
                suff += 1
            block, rest = rows[len(rows) - suff:], rows[:len(rows) - suff]
            if (suff >= 3 or (suff >= 2 and all(_clear_anchor(r, kn) for r in block))) \
                    and len(rest) >= (3 if suff >= 3 else 4) and any(_clear_anchor(r, kn) for r in block) \
                    and (all(r['key'] == 0 for r in rest) if suff == 2 else sum(1 for r in rest if r['key'] == key) >= 0.75 * len(rest)) \
                    and not any(_same_other(r, kn) for r in rest):
                for idx in range(len(rows) - suff, len(rows)):
                    keys[idx] = kn
        if key != 0 and staves is not None and len(staves) == len(rows):
            max_w = max((float(s['x1']) - float(s['x0']) for s in staves), default=0.0)
            pref0 = 0
            while pref0 < len(rows) and rows[pref0]['key'] == 0:
                pref0 += 1
            if pref0 >= 3 and len(rows) - pref0 >= 2 and max_w > 0:
                end_w = float(staves[pref0 - 1]['x1']) - float(staves[pref0 - 1]['x0'])
                rem = rows[pref0:]
                n_anc = sum(1 for r in rem if r['key'] == key and r['miss'] <= KEY_SYSTEM and not r.get('weak'))
                if (end_w <= 0.72 * max_w or key_before == 0) and n_anc >= 2:
                    for idx in range(pref0):
                        keys[idx] = 0
        if key == 0 and staves is not None and len(staves) == len(rows):
            max_w = max((float(s['x1']) - float(s['x0']) for s in staves), default=0.0)
            pref0 = 0
            while pref0 < len(rows) and rows[pref0]['key'] == 0:
                pref0 += 1
            if pref0 >= 2 and len(rows) - pref0 >= 2 and max_w > 0:
                end_w = float(staves[pref0 - 1]['x1']) - float(staves[pref0 - 1]['x0'])
                gaps_p = [float(staves[i + 1]['rows'][0]) - float(staves[i]['rows'][-1]) for i in range(len(staves) - 1)]
                med_gap_p = float(np.median(gaps_p)) if gaps_p else 0.0
                wide_break = med_gap_p > 0 and gaps_p[pref0 - 1] >= 1.65 * med_gap_p
                rem = rows[pref0:]
                anc_keys = [r['key'] for r in rem if r['key'] != 0 and r['miss'] <= KEY_SYSTEM and not r.get('weak')]
                if (end_w <= 0.72 * max_w or wide_break) and len(anc_keys) >= 2 and len(set(anc_keys)) == 1:
                    other_k = anc_keys[0]
                    if not any(r['key'] != 0 and r['key'] != other_k and r['miss'] <= 1.15 for r in rem):
                        for idx in range(pref0, len(rows)):
                            keys[idx] = other_k
    if len(rows) >= 5 and len(set(systems)) == len(rows) and key != 0 and staves is not None and len(staves) == len(rows):
        # Two-hymn single-staff page separated by a wide section gap (e.g. Tone 7 in 1 flat above Tone 8 in C):
        # preserve C major (key == 0) on the lower hymn when all suffix staves show zero accidentals.
        gaps = [float(staves[i + 1]['rows'][0]) - float(staves[i]['rows'][-1]) for i in range(len(staves) - 1)]
        med_gap = float(np.median(gaps)) if gaps else 0.0
        if med_gap > 0:
            split_i = 1 + int(np.argmax(gaps))
            gap = gaps[split_i - 1]
            if gap >= 1.25 * med_gap and split_i >= 2 and len(rows) - split_i >= 2:
                pref_r, suff_r = rows[:split_i], rows[split_i:]
                n_pref = sum(1 for r in pref_r if r['key'] == key and r['miss'] <= 1.15)
                wide_break = gap >= 1.9 * med_gap or (gap >= 1.65 * med_gap and suff_r[0].get('time'))
                # A short final staff can separate two hymns even when the vertical gap is small.
                # An assumed key signature on the next hymn can hide its first note.
                last, first = staves[split_i - 1], staves[split_i]
                short_end = (
                    len(suff_r) >= 3 and all(r.get('clef') and not r.get('signs') for r in suff_r)
                    and all(r['key'] == key and r['miss'] <= KEY_SYSTEM and not r.get('weak') for r in pref_r[-2:])
                    and 0 < last['x1'] - last['x0'] <= 0.72 * (first['x1'] - first['x0'])
                )
                if n_pref >= 2 and all(r['key'] == 0 for r in suff_r) and (wide_break or short_end):
                    for idx in range(split_i, len(rows)):
                        keys[idx] = 0
                # A later hymn can give the page its key. Do not hide an earlier note
                # behind that signature. A chord name above the staff can resemble a flat.
                if (wide_break and all(r['key'] == key and r['miss'] <= KEY_SYSTEM
                                       and not r.get('weak') for r in suff_r)
                        and all(r.get('clef') and r['key'] == 0 and not r.get('chains')
                                and not any(abs(s.get('place', 0)) <= 5 for s in r.get('signs', ()))
                                for r in pref_r)):
                    keys[:split_i] = [0] * split_i
        # Evenly-spaced pre-lined manuscript paper where a new C-major section opens mid-page with an explicit
        # time signature after >= 3 staves in `key`, and >= 80% of the >= 3 suffix staves show zero key accidentals
        # (with zero clear non-weak anchors for `key` anywhere in the suffix).
        if len(rows) >= 6 and all(k == key for k in keys):
            for split_i in range(3, len(rows) - 2):
                if not rows[split_i].get('time') or rows[split_i]['key'] != 0:
                    continue
                pref_r, suff_r = rows[:split_i], rows[split_i:]
                n_pref = sum(1 for r in pref_r if r['key'] == key and r['miss'] <= 1.15)
                n_zero = sum(1 for r in suff_r if r['key'] == 0)
                has_clear_key = any(r['key'] == key and r['miss'] <= KEY_SYSTEM and not r.get('weak') for r in suff_r)
                if n_pref >= max(3, int(0.75 * len(pref_r))) and n_zero >= 0.80 * len(suff_r) and not has_clear_key:
                    for idx in range(split_i, len(rows)):
                        keys[idx] = 0
                    break
    # Separate examples can have different keys. A flat on the middle line sets the key for that example.
    if (key == 0 and staves and len(rows) == len(staves) == len(set(systems)) and len(rows) >= 2
            and not any(keys) and all(s.get('end_bar') for s in staves)
            and all(b['rows'][0] - a['rows'][-1] > 12 * a['space'] for a, b in zip(staves, staves[1:]))):
        for i, (row, staff) in enumerate(zip(rows, staves)):
            if (row['key'] != -1 or row.get('weak') or row.get('miss', 1) > KEY_SYSTEM
                    or row.get('clef') != 'G' or row.get('key_clef') != 'G'):
                continue
            signs, _ = row.get('chains', {}).get(('G', 'flat'), ([], None))
            if (len(signs) == 1 and abs(signs[0].get('bowl_place', 1)) < 0.25
                    and 0 < signs[0]['x0'] - row['x1'] < 2 * staff['space']):
                keys[i] = -1
    return keys


def _distinct_sections(starts: list[dict], staves: list[dict]) -> bool:
    """Check for two printed key signatures separated by a gap between hymns."""
    if not KEY_SYSTEM or len(starts) < 4 or not all(
            s.get('key') and s.get('clef') and s['clef'] == s.get('key_clef')
            and s.get('miss', 1) <= KEY_SYSTEM for s in starts):
        return False
    changes = [i for i in range(1, len(starts)) if starts[i]['key'] != starts[i - 1]['key']]
    if len(changes) != 1:
        return False
    boundary = changes[0]
    before, after = staves[boundary - 1], staves[boundary]
    if before['system'] == after['system'] or 'rows' not in before or 'rows' not in after:
        return False
    if after['rows'][0] - before['rows'][4] < 14 * max(before['space'], after['space']):
        return False
    # A worn copy can lose a sign. If the sign type stays the same, check two systems on each side.
    for group in (staves[:boundary], staves[boundary:]):
        systems = Counter(s['system'] for s in group)
        if min(systems.values()) < 2:
            return False
        if len(systems) < 2 and starts[0]['key'] * starts[-1]['key'] > 0:
            return False
    return True


def _clef_changes(staves: list[dict], starts: list[dict], key: int) -> dict[int, str]:
    """Check changes between a choir, a trio, and a single staff in the same key."""
    if not key or not KEY_SYSTEM:
        return {}
    widths = Counter(staff['system'] for staff in staves)
    changes = {}
    for slot in (0, 1):
        own = [i for i, staff in enumerate(staves) if staff['number'] == slot]
        # A damaged clef can resemble a different sign. Check the heights of the key signs too.
        clear = {i: starts[i]['clef'] for i in own
                 if starts[i]['key'] == key and starts[i]['clef']
                 and starts[i]['clef'] == starts[i]['key_clef']
                 and starts[i].get('miss', 1) <= KEY_SYSTEM}
        if set(clear.values()) != {'F', 'G'}:
            continue
        changes.update(clear)
        # A single bass line can precede pairs of staves. Keep each layout separate.
        if slot == 0 and set(widths.values()) == {1, 2}:
            for i in own:
                width = widths[staves[i]['system']]
                confirmed = {c for j, c in clear.items() if widths[staves[j]['system']] == width}
                if confirmed == {starts[i]['clef']}:
                    changes[i] = starts[i]['clef']
    return changes


def divided_choir(staves: list[dict], starts: list[dict]) -> list[int] | None:
    """Keep the bass in the same part when the treble voices use separate staves."""
    groups = {}
    for i, staff in enumerate(staves):
        groups.setdefault(staff['system'], []).append(i)
    if {len(group) for group in groups.values()} != {2, 3}:
        return None
    # Check both the clefs and the key signatures in each layout.
    verified = set()
    numbers = []
    for group in groups.values():
        pattern = 'GGF' if len(group) == 3 else 'GF'
        if all(starts[i].get('key_clef') == starts[i].get('clef') == clef for i, clef in zip(group, pattern)):
            verified.add(pattern)
        if any(starts[i].get('key_clef') == starts[i].get('clef') != clef
               for i, clef in zip(group, pattern) if starts[i].get('clef')):
            return None
        numbers.extend((0, 1, 2) if len(group) == 3 else (0, 2))
    return numbers if len(verified) == 2 else None


def _section_clefs(starts: list[dict], staves: list[dict], clefs: list[str]) -> None:
    """Keep a printed bass clef above another choir or a piano."""
    width = len(clefs)
    if width < 5:
        return

    def same_size(first, second):
        return all(abs(first[k] - second[k]) < 0.2 for k in ('over', 'under', 'wide'))

    for i, (staff, start) in enumerate(zip(staves, starts)):
        slot = staff['number']
        if not (2 <= slot <= width - 3 and start['clef'] == 'F'
                and -0.4 <= start['over'] <= 0.4 and -1.4 <= start['under'] <= -0.35
                and i and staves[i - 1]['system'] == staff['system'] and staves[i - 1]['number'] == slot - 1):
            continue
        if any(s['number'] == slot and other['clef'] == 'G' and other['over'] < 3.1
               for s, other in zip(staves, starts)):
            continue
        tenor = starts[i - 1]
        if tenor['clef'] != 'G':
            continue
        # A scan can close one hole in the small 8. Check the size against another octave clef.
        if (not tenor['eight'] and 2 <= tenor['under'] <= 2.5
                and any(s['system'] == staff['system'] and other['eight']
                        and same_size(tenor, other)
                        for s, other in zip(staves, starts))):
            tenor['eight'] = True
        if tenor['eight'] or start['key_clef'] == 'F':
            clefs[slot] = 'F'
    # The last two piano staves can both use treble clefs, even in a key without accidentals.
    if clefs[-3:-1] == ['F', 'G'] and clefs[-1] == 'F':
        pairs = [(starts[i - 1], starts[i]) for i, s in enumerate(staves) if s['number'] == width - 1
                 and i and staves[i - 1]['system'] == s['system']]
        if pairs and all(upper['clef'] == lower['clef'] == 'G' and lower['key_clef'] != 'F'
                         and 0.7 <= lower['over'] <= 1.8 and 0.8 <= lower['under'] <= 1.8
                         and same_size(upper, lower)
                         for upper, lower in pairs):
            clefs[-1] = 'G'


def _bass_sharp_end(bare: np.ndarray, staff: dict) -> int | None:
    """Find the two sloping strokes of a handwritten sharp after a bass clef."""
    space = staff['space']
    left = round(staff['x0'] + 2.4 * space)
    right = round(staff['x0'] + 5.1 * space)
    middle = round(staff['rows'][1])
    pad = round(1.7 * space)
    if space < 8 or left < 0 or middle < pad or middle + pad > bare.shape[0] or right > bare.shape[1]:
        return None
    mask = bare[middle-pad:middle+pad, left:right].astype(np.uint8)
    # A thick copy can join the two strokes on the F line.
    mask[pad-1:pad+2] = 0
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    pair = []
    for k, (_, _, w, h, area) in enumerate(stats[1:], 1):
        x, y = centers[k]
        if (not 0.64 * space <= w <= 1.4 * space or not 0.85 * space <= h <= 1.6 * space
                or not 0.3 <= area / (w * h) <= 0.75 or not 0.35 * space <= abs(y - pad) <= 0.8 * space
                or x < 0.75 * space):
            continue
        ys, xs = np.nonzero(labels == k)
        if np.corrcoef(ys, xs)[0, 1] < -0.3:
            pair.append((x, y, left + int(xs.max())))
    if len(pair) != 2:
        return None
    (x1, y1, end1), (x2, y2, end2) = sorted(pair, key=lambda p: p[1])
    if not y1 < pad < y2 or abs(x2 - x1) > 0.32 * space:
        return None
    return max(end1, end2)


def _paired_sharps(layers: dict, starts: list[dict], clefs: list[str]) -> dict[int, int]:
    """Require a treble sharp and the same bass sharp in every system."""
    if (len(clefs) < 6 or clefs != ['G', 'F'] * (len(clefs) // 2)
            or any(s['key'] not in (0, 1) for s in starts) or any(s['key'] for s in starts[1::2])
            or not any(s['key'] == 1 for s in starts[::2]) or layers.get('bare') is None):
        return {}
    result = {}
    for i in range(1, len(clefs), 2):
        staff = layers['staves'][i]
        if staff['number'] != 1 or staff['system'] != layers['staves'][i - 1]['system']:
            return {}
        end = _bass_sharp_end(layers['bare'], staff)
        if end is None:
            return {}
        result[i] = end
        # A treble sharp can extend past the right edge of the clef.
        top = layers['staves'][i-1]
        space = top['space']
        x, y = round(starts[i-1]['end']), round(top['rows'][0])
        band = layers['bare'][max(0, round(y - 1.2 * space)):round(y + 1.1 * space), x:round(x + 2 * space)]
        columns = np.flatnonzero(band.sum(axis=0) >= 0.1 * space)
        if columns.size and columns[0] < 0.4 * space:
            run = np.split(columns, np.flatnonzero(np.diff(columns) > 0.2 * space) + 1)[0]
            if 0.25 * space < len(run) and run[-1] < 1.5 * space:
                result[i-1] = x + int(run[-1])
    return result


def _unsigned_page(layers, rows, book):
    """Check the printed clefs before a book key replaces a page vote of zero."""
    if not book or not KEY_SYSTEM or vote_key(rows) or headnet.weights() is None:
        return False, None

    def visible(row):
        # A wide clef can contain a damaged sign. A single staff needs a clear gap after the clef.
        if row['clef'] != 'G' or row['over'] < 0 or row['under'] < 0.9:
            return False
        height = 4 + row['over'] + row['under']
        limit = LOST_CLEF if len(rows) == 1 else max(4, height / 2)
        return row['wide'] <= limit

    if not any(visible(row) for row in rows):
        return False, None
    from . import signature_net

    params = signature_net.weights()
    if params is None:
        return False, None
    readings = signature_net.predict(layers, params)
    return signature_net.book_context(layers['staves'], rows, readings, book, KEY_SYSTEM)


def _confirm_signature(layers, rows, keys, key, book):
    """Check a printed signature only if the book overrules the page vote."""
    if book is None or key != book or not KEY_SYSTEM or len(rows) < 2:
        return keys
    printed = vote_key(rows)
    if not printed or printed == key or headnet.weights() is None:
        return keys
    from . import signature_net

    params = signature_net.weights()
    if params is None:
        return keys
    readings = signature_net.predict(layers, params)
    return signature_net.confirm(layers['staves'], rows, keys, readings, KEY_SYSTEM)


def read_starts(layers: dict, key_before: int | None = None, clefs_before: list[str] | None = None,
                key_hymn: int | None = None) -> dict:
    """The clefs and the key of a page: {'key', 'clefs' (one for each staff: 'G' or 'F'), 'ends' (for each staff, the
    x where its clef and key signature end), 'starts' (what read_start() gave for each staff), 'keys' (the key of
    each staff: the page's key, or the key of its own system, see KEY_SYSTEM)}.

    The key signature holds for the whole page, so the staves vote for it: see vote_key(); `key_before` is the key
    of the page before, for a page that shows no key signature, and `clefs_before` the clefs of the staves of a
    system on that page (see CLEF_BEFORE). The same staff of every system has the
    same clef, so those staves vote too: each with the shape of its clef, and with the heights of its key signature
    when it shows the page's key. A staff without a witness is a bass staff when it is the lowest of a system of two
    or more, and a treble staff when it is not."""
    staves = layers['staves']
    starts = [read_start(layers, index) for index in range(len(staves))]
    local, sections = _unsigned_page(layers, starts, key_hymn)
    if local:
        # Let the local detectors check for signs that touch the clef.
        key_before = key_hymn = None
    key = page_key(starts, vote_key(starts, key_before), key_hymn)
    # Fallback for handwritten key signatures touching the clef (swallowed inside clef x0..x1):
    # when rule voting returns 0, scan the narrow clef-tail zone with offline AccNet for strong consensus (-1, +1, +2).
    acc_end_override: dict[int, float] = {}
    if key in (0, -1) and (key_hymn is None or key_hymn == key or (key == -1 and key_hymn == -3)):
        acc_w = classify.load_acc_weights() if headnet.weights() is not None else None
        if acc_w is not None and len(staves) >= 2:
            width_pre = max(staff['number'] for staff in staves) + 1
            cand_pts: list[tuple[int, float, float]] = []
            cand_meta: list[tuple[int, str, float]] = []  # (staff_i, tag, x)
            for idx, (st_r, staff) in enumerate(zip(starts, staves)):
                if not st_r['clef']:
                    continue
                clef_c = 'F' if (width_pre >= 2 and staff['number'] == width_pre - 1 and st_r['over'] >= 3.1) else st_r['clef']
                sp = float(staff['space'])
                t_x0 = (st_r['time']['x0'] - 0.3 * sp) if st_r.get('time') else float('inf')
                if key == -1:
                    x_lo_fl = float(st_r['x0']) + 1.7 * sp
                    x_hi_fl = min(float(st_r['x1']) + 3.4 * sp, t_x0)
                    if x_hi_fl > x_lo_fl + 0.6 * sp:
                        for tag, pl in zip(('fl1', 'fl2', 'fl3'), FLAT_PLACES[clef_c][:3]):
                            y_fl = float(staff['rows'][2]) - 0.5 * sp * pl
                            if _ink(layers, x_lo_fl - 0.3 * sp, x_hi_fl + 0.3 * sp, y_fl - 0.8 * sp, y_fl + 0.8 * sp) >= 0.12 * sp * sp:
                                for x in np.linspace(x_lo_fl, x_hi_fl, 7):
                                    if _ink(layers, float(x) - 0.45 * sp, float(x) + 0.45 * sp, y_fl - 0.75 * sp, y_fl + 0.75 * sp) >= 0.10 * sp * sp:
                                        cand_pts.append((idx, float(x), y_fl))
                                        cand_meta.append((idx, tag, float(x)))
                    continue
                x_hi = min(float(st_r['x1']) + 2.5 * sp, t_x0)
                if x_hi <= float(st_r['x0']) + 1.8 * sp:
                    x_hi = float(st_r['x0']) + 3.8 * sp
                # Bb flat sits >= 2.2*sp past clef x0 (away from treble clef's lower loop).
                x_lo_fl = float(st_r['x0']) + 2.2 * sp
                if x_hi > x_lo_fl + 0.3 * sp:
                    y_fl = float(staff['rows'][2]) - 0.5 * sp * FLAT_PLACES[clef_c][0]
                    if _ink(layers, x_lo_fl - 0.3 * sp, x_hi + 0.3 * sp, y_fl - 0.8 * sp, y_fl + 0.8 * sp) >= 0.12 * sp * sp:
                        for x in np.linspace(x_lo_fl, x_hi, 5):
                            if _ink(layers, float(x) - 0.45 * sp, float(x) + 0.45 * sp, y_fl - 0.75 * sp, y_fl + 0.75 * sp) >= 0.10 * sp * sp:
                                cand_pts.append((idx, float(x), y_fl))
                                cand_meta.append((idx, 'fl1', float(x)))
                # F# / C# sharps sit >= 1.7*sp past clef x0 (high on staff, away from treble lower loop).
                x_lo_sh = float(st_r['x0']) + 1.7 * sp
                if x_hi > x_lo_sh + 0.3 * sp:
                    y_sh1 = float(staff['rows'][2]) - 0.5 * sp * SHARP_PLACES[clef_c][0]
                    y_sh2 = float(staff['rows'][2]) - 0.5 * sp * SHARP_PLACES[clef_c][1]
                    if _ink(layers, x_lo_sh - 0.3 * sp, x_hi + 0.3 * sp, y_sh1 - 0.8 * sp, y_sh1 + 0.8 * sp) >= 0.12 * sp * sp:
                        for x in np.linspace(x_lo_sh, x_hi, 5):
                            if _ink(layers, float(x) - 0.45 * sp, float(x) + 0.45 * sp, y_sh1 - 0.75 * sp, y_sh1 + 0.75 * sp) >= 0.10 * sp * sp:
                                cand_pts.append((idx, float(x), y_sh1))
                                cand_meta.append((idx, 'sh1', float(x)))
                    if _ink(layers, x_lo_sh - 0.3 * sp, x_hi + 0.3 * sp, y_sh2 - 0.8 * sp, y_sh2 + 0.8 * sp) >= 0.12 * sp * sp:
                        for x in np.linspace(x_lo_sh, x_hi, 5):
                            if _ink(layers, float(x) - 0.45 * sp, float(x) + 0.45 * sp, y_sh2 - 0.75 * sp, y_sh2 + 0.75 * sp) >= 0.10 * sp * sp:
                                cand_pts.append((idx, float(x), y_sh2))
                                cand_meta.append((idx, 'sh2', float(x)))
            if cand_pts:
                probs_fb = classify.classify_accidentals(layers, cand_pts, acc_w)
                cleffed_n = sum(1 for st_r in starts if st_r['clef'])
                need_n = max(2, math.ceil(0.55 * cleffed_n))
                if key == -1:
                    by_st_fl: dict[int, dict[str, list[tuple[float, float]]]] = {}
                    for (idx, tag, x), pr in zip(cand_meta, probs_fb):
                        by_st_fl.setdefault(idx, {}).setdefault(tag, []).append((float(x), float(pr[2])))
                    fl3_hits = {}
                    for i, tags_d in by_st_fl.items():
                        sp_i = float(staves[i]['space'])
                        l1 = [(x, p) for x, p in tags_d.get('fl1', ()) if p >= 0.90]
                        l2 = [(x, p) for x, p in tags_d.get('fl2', ()) if p >= 0.92]
                        l3 = [(x, p) for x, p in tags_d.get('fl3', ()) if p >= 0.92]
                        best_x3 = None
                        for x1, _ in l1:
                            for x2, _ in l2:
                                if not (0.35 * sp_i <= x2 - x1 <= 1.85 * sp_i):
                                    continue
                                for x3, _ in l3:
                                    if 0.35 * sp_i <= x3 - x2 <= 1.85 * sp_i:
                                        if best_x3 is None or x3 > best_x3:
                                            best_x3 = x3
                        if best_x3 is not None:
                            fl3_hits[i] = best_x3
                    if len(fl3_hits) >= need_n:
                        key = -3
                        for i, x3 in fl3_hits.items():
                            acc_end_override[i] = x3 + 0.55 * float(staves[i]['space'])
                else:
                    best_tag: dict[tuple[int, str], tuple[float, float]] = {}
                    for (idx, tag, x), pr in zip(cand_meta, probs_fb):
                        p_val = float(pr[2]) if tag == 'fl1' else float(pr[1])
                        cur = best_tag.get((idx, tag))
                        if cur is None or p_val > cur[0]:
                            best_tag[(idx, tag)] = (p_val, x)
                    fl_hits = {i: x for (i, tag), (p, x) in best_tag.items() if tag == 'fl1' and p >= 0.90}
                    sh2_hits = {}
                    sh1_hits = {}
                    for i in range(len(staves)):
                        p1, x1 = best_tag.get((i, 'sh1'), (0.0, 0.0))
                        p2, x2 = best_tag.get((i, 'sh2'), (0.0, 0.0))
                        sp_i = float(staves[i]['space'])
                        if p1 >= 0.90 and p2 >= 0.90 and x2 >= x1 + 0.45 * sp_i:
                            sh2_hits[i] = x2
                        elif p1 >= 0.94:
                            sh1_hits[i] = x1
                    if len(sh2_hits) >= need_n and len(sh2_hits) >= len(fl_hits):
                        key = 2
                        for i, x in sh2_hits.items():
                            acc_end_override[i] = x + 0.55 * float(staves[i]['space'])
                    elif len(fl_hits) >= need_n and len(fl_hits) > len(sh1_hits):
                        key = -1
                        for i, x in fl_hits.items():
                            acc_end_override[i] = x + 0.55 * float(staves[i]['space'])
                    elif len(sh1_hits) >= need_n and len(sh1_hits) > len(fl_hits):
                        key = 1
                        for i, x in sh1_hits.items():
                            acc_end_override[i] = x + 0.55 * float(staves[i]['space'])
    width = max(staff['number'] for staff in staves) + 1
    # Choir music is the weak witness: the lowest staff of a system of two or more is a bass staff, the others are
    # treble staves.
    tally = {number: {'G': 0.0 if width >= 2 and number == width - 1 else PRIOR, 'F': PRIOR if width >= 2 and number == width - 1 else 0.0}
             for number in range(width)}
    for start, staff in zip(starts, staves):
        if start['clef'] and start['over'] < 3.1:
            tally[staff['number']][start['clef']] += 1.0
        if key and start['key'] == key and start['key_clef']:
            tally[staff['number']][start['key_clef']] += 2.0 if start['miss'] <= 0.6 else 1.0
    if CLEF_BEFORE and clefs_before and len(clefs_before) == width:
        # The hymn teaches the page: the staves keep their clefs from page to page.
        for number, clef in enumerate(clefs_before):
            base_clef = 'G' if clef == 'G8vb' else clef
            if base_clef in tally[number]:
                tally[number][base_clef] += CLEF_BEFORE
    slot_clefs = ['G' if tally[n]['G'] > tally[n]['F'] else 'F' for n in range(width)]
    # A weak bass clef above a treble clef needs support from the key or the tenor part.
    for n in range(width - 1):
        if slot_clefs[n] == 'F' and any(slot_clefs[m] == 'G' for m in range(n + 1, width)):
            if tally[n]['F'] - tally[n]['G'] < 3.0:
                slot_clefs[n] = 'G'
    _section_clefs(starts, staves, slot_clefs)
    divided = divided_choir(staves, starts) if width == 3 else None
    changes = _clef_changes(staves, starts, key) if width == 2 else {}
    clefs, ends = [], []
    # A clef that the copy lost still takes its room: as much as the clefs that the page shows, from the staff's left end.
    rooms = [(start['x1'] - start['left']) / staff['space'] for start, staff in zip(starts, staves) if start['clef']]
    room = float(np.median(rooms)) if rooms else LOST_CLEF
    kind = 'sharp' if key > 0 else 'flat'
    seen = []          # for each staff: (where its notes begin, what shows it: 'key', 'clef' or None)
    for index, (start, staff) in enumerate(zip(starts, staves)):
        clefs.append('GGF'[divided[index]] if divided else changes.get(index, slot_clefs[staff['number']]))
        # Where the notes of this staff begin: after its own key signature when it shows the page's key; if not,
        # after the room that the page's key signature takes.
        own = [found for (clef, sort), (found, _) in start['chains'].items() if sort == kind and len(found) >= abs(key)] if key else []
        reached = reach_key(start, staff, clefs[-1], kind, abs(key)) if not own and key and KEY_REACH else []
        if reached:
            if KEY_REACH_LOG is not None:
                KEY_REACH_LOG.append((len(seen), [round(sign['x0']) for sign in reached[0]],
                                      [round((two['x0'] - one['x0']) / staff['space'], 2) for one, two in zip(reached[0], reached[0][1:])]))
            # Its notes begin after its own signs, and it is no witness of where the page's other staves begin.
            seen.append((max(start['x1'], reached[0][-1]['x1']), 'reach'))
        elif own:
            found = max(own, key=lambda signs: signs[0]['x0'] >= start['x1'] - 0.25 * staff['space'])
            seen.append((max(start['x1'], found[abs(key) - 1]['x1']), 'key'))
        elif len(seen) in acc_end_override:
            seen.append((max(start['x1'], acc_end_override[len(seen)]), 'key'))
        elif start['clef']:
            seen.append((start['x1'] + (abs(key) * 1.1 + 1.0) * staff['space'] if key else start['x1'], 'clef'))
        else:
            seen.append((None, None))
    # The page teaches where the notes begin: every system has the same clef and key signature, so they end equally
    # far from the left end of each staff. The staves that show the key signature say it best. A staff that shows
    # nothing (the copy cut off its clef), or whose "clef" stands far to the right (it is a note), begins there too.
    best = 'key' if any(shown == 'key' for _, shown in seen) else 'clef'
    usual = [(end - start['left']) / staff['space'] for (end, shown), start, staff in zip(seen, starts, staves) if shown == best]
    usual = float(np.median(usual)) if usual and USUAL_START else None
    # A staff without a clef begins where the other staves of its system begin.
    lefts = {}
    for start, staff in zip(starts, staves):
        if start['clef']:
            lefts.setdefault(staff['system'], []).append(start['left'])
    shows: dict = {}     # for each system: where the staves that show their own clef or key begin
    guessed = []
    sys_key_ends: dict[int, list[float]] = {}
    for (end_k, shown_k), st_k in zip(seen, staves):
        if shown_k == 'key' and end_k is not None:
            sys_key_ends.setdefault(st_k['system'], []).append(float(end_k))
    for (end, shown), start, staff in zip(seen, starts, staves):
        left = start['left'] if start['clef'] or staff['system'] not in lefts else float(np.median(lefts[staff['system']]))
        if usual is not None and (end is None or (end - left) / staff['space'] > usual + USUAL_START) and shown != 'reach':
            end, shown = left + usual * staff['space'], None
        elif (best == 'key' and key and shown == 'clef' and end is not None
              and len(sys_key_ends.get(staff['system'], ())) >= 2):
            # When all sibling staves of this system show the page's key signature well past this staff's
            # clef-only estimate, advance to the system's key-signature end so the missed flat/sharp isn't read as a note.
            sys_med_end = float(np.median(sys_key_ends[staff['system']]))
            if sys_med_end - end >= 1.5 * staff['space']:
                end = sys_med_end
        elif end is None and NO_CLEF is not None and not rooms and clefs_before and len(clefs_before) >= 2 \
                and sum(1 for other in staves if other['system'] == staff['system']) == len(clefs_before):
            end = left + NO_CLEF * staff['space']
        elif end is None:
            end = max(start['x1'], left + min(room, 2 * LOST_CLEF) * staff['space'])
            end += (abs(key) * 1.1 + 1.0) * staff['space'] if key else 0.0
        ends.append(end)
        guessed.append(shown is None)
        if shown is not None and start['left'] - staff['x0'] < 3.0 * staff['space']:
            shows.setdefault(staff['system'], []).append((end, staff['x0']))
    if SYSTEM_START is not None:
        for index, staff in enumerate(staves):
            # The staves of a system have one left end: a staff that begins elsewhere is no witness.
            there = [end for end, left in shows.get(staff['system'], []) if abs(left - staff['x0']) <= SYSTEM_START * staff['space']]
            if not there:
                continue
            med_there = float(np.median(there))
            runaway_clef = (
                starts[index]['left'] - staff['x0'] >= 3.0 * staff['space']
                and ends[index] - med_there >= 2.5 * staff['space']
            )
            if (guessed[index] and ends[index] - med_there >= SYSTEM_START * staff['space']) or runaway_clef:
                ends[index] = med_there
    for index, (start, staff) in enumerate(zip(starts, staves)):
        if start['clef'] is None and start['key'] == 0 and start['time'] is None \
                and not (key != 0 and shows.get(staff['system'])):
            # Keep the opening margin tight on a clef-less continuation staff when the clef zone is empty,
            # so opening half or quarter rests (or clef-less system chords) are not clipped (never pull back
            # before a sibling staff's clef/key start on the same system when a scan clips the left margin).
            sp = staff['space']
            free = _free(layers)
            y0 = max(0, int(staff['rows'][0] - 1.5 * sp))
            y1 = min(free.shape[0], int(staff['rows'][4] + 1.5 * sp))
            cx0 = max(0, int(start['left'] + 0.45 * sp))
            cx1 = min(free.shape[1], int(start['left'] + 1.9 * sp))
            clef_ink = float(free[y0:y1, cx0:cx1].sum()) / (sp * sp) if cx1 > cx0 and y1 > y0 else 0.0
            cx0_b = max(0, int(start['left'] + 1.0 * sp))
            cx1_b = min(free.shape[1], int(start['left'] + 2.6 * sp))
            clef_ink_b = float(free[y0:y1, cx0_b:cx1_b].sum()) / (sp * sp) if cx1_b > cx0_b and y1 > y0 else 0.0
            if clef_ink < 0.18 or clef_ink_b < 0.12:
                ends[index] = min(ends[index], start['end'] + 0.5 * sp)
    keys = system_keys(starts, [staff['system'] for staff in staves], key, staves=staves, key_before=key_before)
    for index, (start, staff) in enumerate(zip(starts, staves)):
        if keys[index] != key and keys[index] != 0 and start['key'] == keys[index]:
            ends[index] = max(ends[index], float(start['end']))
        elif keys[index] == 0 and key != 0 and start['clef']:
            ends[index] = float(start['time']['x1']) if start.get('time') else float(start['x1'])
    if KEY_PLACES and key:
        # A bold key signature that the notes of the staff would begin in: they begin after it.
        for index, (start, staff) in enumerate(zip(starts, staves)):
            if not start['clef'] or keys[index] == 0:
                continue
            time = start.get('time')
            placed = key_end(layers, staff, start['x1'] + 1, min(start['x0'] + 13 * staff['space'], time['x0'] - 1 if time else float('inf')),
                             clefs[index], key)
            if placed is None or ends[index] > placed[2] + KEY_PLACES[0] * (placed[1] - placed[2]):
                continue
            shown = [found for (_, sort), (found, _) in start['chains'].items() if sort == kind and len(found) >= abs(key)
                     and found[0]['x0'] >= start['x1'] - 0.25 * staff['space']]
            if shown and all(placed[0] > found[0]['x1'] for found in shown):
                continue
            ends[index] = placed[1]
            start['placed'] = placed
    if key and best != 'key':
        free_gap = _free(layers)
        fh_g, fw_g = free_gap.shape
        for index, (start, staff) in enumerate(zip(starts, staves)):
            if seen[index][1] in ('key', 'reach') or index in acc_end_override or start.get('placed') or start.get('time'):
                continue
            sp_g = float(staff['space'])
            x_anc = max(float(start['end']), float(start['x1']))
            x_hi_g = float(ends[index])
            if x_hi_g - x_anc < 1.5 * sp_g:
                continue
            gx0 = max(0, int(round(x_anc - 0.1 * sp_g)))
            gx1 = min(fw_g, int(round(x_hi_g)))
            gy0 = max(0, int(round(float(staff['rows'][0]) - 0.8 * sp_g)))
            gy1 = min(fh_g, int(round(float(staff['rows'][4]) + 0.8 * sp_g)))
            if gx1 - gx0 < int(round(1.4 * sp_g)) or gy1 <= gy0 + 4:
                continue
            col_cnt = free_gap[gy0:gy1, gx0:gx1].sum(axis=0)
            is_empty = col_cnt <= max(2, int(round(0.08 * sp_g)))
            best_gap = None
            run_s = None
            for k_c, emp in enumerate(is_empty):
                if emp:
                    if run_s is None:
                        run_s = k_c
                else:
                    if run_s is not None:
                        best_gap = (gx0 + run_s, gx0 + k_c) if best_gap is None or (k_c - run_s) > (best_gap[1] - best_gap[0]) else best_gap
                        run_s = None
            if run_s is not None:
                best_gap = (gx0 + run_s, gx1) if best_gap is None or (gx1 - (gx0 + run_s)) > (best_gap[1] - best_gap[0]) else best_gap
            if best_gap is not None and (best_gap[1] - best_gap[0]) >= 1.25 * sp_g \
                    and best_gap[0] <= x_anc + 0.85 * sp_g and best_gap[1] <= x_hi_g - 0.25 * sp_g:
                nx1 = min(fw_g, int(round(x_hi_g + 0.8 * sp_g)))
                if int(free_gap[gy0:gy1, best_gap[1]:nx1].sum()) >= int(round(0.12 * sp_g * sp_g)):
                    ends[index] = min(ends[index], float(best_gap[1]) - 0.15 * sp_g)
    if TIME:
        # The time signature stands between the key signature and the first note.
        for index, (start, staff) in enumerate(zip(starts, staves)):
            sign = start_sign(layers, staff, start['x1'] - TIME[0] * staff['space'], ends[index] + TIME[1] * staff['space'], key_end=ends[index])
            if sign:
                start['time'] = sign
                ends[index] = max(ends[index], sign['x1'])
    if key in (0, 1) and key_hymn in (None, 0, 1) and all(k in (0, 1) for k in keys):
        sharp_ends = _paired_sharps(layers, starts, clefs)
        if sharp_ends:
            key, keys = 1, [1] * len(staves)
            for index, end in sharp_ends.items():
                ends[index] = max(ends[index], end)
    if key in (-1, -2) and all(-2 <= k <= 0 for k in keys) and key_hymn in (None, 0, -1, -2, -3):
        from .scan_keys import paired_flats

        flat_ends = paired_flats(layers, starts)
        if flat_ends:
            # The heights of the three flats also identify a clipped clef.
            key, keys = -3, [-3] * len(staves)
            for index, end in flat_ends.items():
                clefs[index] = 'F' if staves[index]['number'] else 'G'
                ends[index] = max(end, (starts[index].get('time') or {}).get('x1', 0))
    if key == 0 and key_hymn in (None, 0, -1) and not any(keys):
        from .scan_keys import faded_flats

        flat_ends = faded_flats(layers, clefs)
        if flat_ends:
            key, keys = -1, [-1] * len(staves)
            for index, end in flat_ends.items():
                ends[index] = max(ends[index], end)
    if TIME:
        paired_whole_time(layers, starts, ends)
    if _distinct_sections(starts, staves):
        # The next hymn can also change from bass to treble in the same part.
        for i, start in enumerate(starts):
            keys[i], clefs[i] = start['key'], start['clef']
            ends[i] = max(start['end'], (start.get('time') or {}).get('x1', 0))
    if sections is not None:
        key, keys = sections[0], sections
    # The model can confirm a key. It does not locate the first note.
    confirmed = _confirm_signature(layers, starts, keys, key, key_hymn)
    if confirmed != keys and len(set(confirmed)) == 1:
        key = confirmed[0]
    keys = confirmed
    return {'key': key, 'clefs': clefs, 'ends': ends, 'starts': starts, 'keys': keys, 'divided': divided}
