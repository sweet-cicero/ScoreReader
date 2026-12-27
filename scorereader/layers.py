"""Splits the ink of a clean page into layers: staff lines, upright strokes, thick marks and the rest. No model is used.

A page is hard to read as one picture and easy to read as layers. On a clean page (scorereader.page) every staff line
is level and its row is known, so each layer comes from a plain measure of the ink:

1. Ink: the dark pixels of the page.
2. Holes: paper that ink closes in, when it is as small as the inside of a hollow note head. A cell between two
   staff lines and two upright strokes has straight sides, and it is left out. The holes are filled, so a hollow head
   and a filled head are both a solid mark from here on, and the hole says later which of the two it was.
3. Staff lines: the ink in the rows of each staff line, where nothing stands on the line. The test is the height of
   the ink in that column: a line alone is as high as the line is thick, and a line with a note on it is higher.
4. Upright strokes: ink that stands at least 1.6 staff spaces high in one column, also when it leans a little or a
   weak copy broke it into dashes. Stems and bar lines are upright strokes.
5. Thick marks: what stays after the staff lines and the thin part of each upright stroke are taken away, and a
   round brush as wide as a third of a staff space still fits in. Note heads, beams and the heavy parts of clefs and
   rests are thick marks; words, slurs and ledger lines are thinner.

picture() gives each layer its own colour, so a person can check a page at a glance.
"""
from __future__ import annotations

import cv2
import numpy as np

from .staves import ink_mask

UPRIGHT = 1.3        # the least height of an upright stroke, in staff spaces
LEAN = (0.0, 0.06, -0.06, 0.12, -0.12)   # the leans (dx/dy) an upright stroke may have
DASH_GAP = 0.5       # a gap of this many staff spaces in a thin upright stroke is bridged
SLIM = 0.62          # an upright stroke at most this wide (in staff spaces) is a stem or a bar line
STEM_USUAL = (2.2, 1.8)   # a stroke under this height (staff spaces) is no stem when it is this many times as wide as
                          # the page's long strokes (None: off)
STEM_OWN = 0.25      # a slim stroke that is much wider than the page's stems, but has this share of rows as thin as
#                      they are: its thin rows are the stem, and its wide rows are heads that stand one over the other
#                      on it (two voices a third apart, each with a short stem to its own beam). None: off
STEM_BESIDE = (0.5, 0.25, 0.2, 6.0)   # a slim stroke that is much wider than the page's stems, with too few thin rows
#                      for STEM_OWN, is still a stem with heads at one end where its thin rows are one run at its other
#                      end at least this many staff spaces long, with at most this many staff spaces of thin rows
#                      elsewhere, where the middle of its wide rows stands this many staff spaces or more beside the column
#                      of that run, and where it is at most this many staff spaces high: the prints of three scores
#                      draw the flag of an eighth with its stem down back up to its head, and the head, the closed flag
#                      and the head of the other voice that touches it are one wide piece over a short stem. The wide
#                      rows of a sharp, of a clef or of a time signature stand around their stroke (0.19 at most on
#                      LitChoir's pages, the four true strokes 0.23 to 0.36), and the lines of a brace are as high as a
#                      system. Only the rows of the heads leave the stroke: from its far end up to the closed paper of
#                      the flag. Released whole, the flag went to the marks with its head, and where a staff line
#                      crosses the flag the cut of the piece parted its closed paper into two insides, read as a half
#                      note. The rule acts at four strokes of LitChoir's pages and at none of the fresh set's: a rule
#                      for those prints. None: off
BRUSH = 0.32         # the round brush for thick marks, in staff spaces
HOLE = (1.2, 1.0, 1.7)   # a head's hole: at most this area (spaces squared), height and width (spaces)
HOLE_SIDE = (1.1, 0.7, 2.0, 4.5)   # closed paper this many staff spaces wide or more is a cell of the staff, and no
#                    inside of a head, when one of its ends is straight (the outer tenth of its columns is this share
#                    of its height or more) and lies against an upright stroke this many staff spaces long or more:
#                    the paper between two staff lines, a bar line or a stem, and the round side of a head. Not in
#                    the first staff spaces of a staff (this many): the clef is known with the paper that it closes
#                    in against the line at the left end of the staff. (None: off)
WHOLE_INSIDE = (0.33, 0.3, 0.8, 2.4, 1.5)
#                    The inside of a printed whole note is an upright oval, nearly as high as a cell of the staff in its
#                    middle columns. But paper fills less than this share of its four corners (the whole note of a
#                    heavy print has 5 of 16 corner pixels, 0.31; the flat of a key signature has 0.36 or more); the
#                    sides of the note at its left and at its right are both from this to this many staff spaces
#                    thick, and as upright
#                    ink they are at most this many staff spaces long (two whole notes, one over the other): a stem
#                    or a bar line at the side of a cell is longer. The inside is at most this many times as high as
#                    wide. (None: off)
WHOLE_OVER = (0.25, 0.7)   # two whole notes a third apart touch, and each rim is thinner where the other note presses on
#                    it: a cell whose sides are this many staff spaces thick or more (and a whole note's inside by
#                    the rest of WHOLE_INSIDE) is the inside of a whole note where the inside of a whole note (by
#                    WHOLE_INSIDE itself) stands in the next cell over or under it, across one staff line, in this
#                    share of its columns or more. (Beside any inside that was taken, 9 of the 10 such cells of
#                    LitChoir's pages were loops of a clef by hand, and moved notes all over their pages.) None: off
HOLE_GAP = 0.2       # a break of up to this many staff spaces in the rim of a hollow head is closed for the open holes
ROUND = 0.85         # the inside of a head fills at least this share of its hull: it has no dent
RAGGED = 0.75        # closed paper that fills this share of its hull, and not ROUND of it, is no sure inside of a head:
#                      the bowl of a flat, a natural and the paper between a sign and a head are such paper too, and
#                      so is the small inside of a printed half note whose edge is ragged. It is kept apart (the
#                      layer 'ragged') and is not filled; the symbols ask it where a head is missing (0: off).
HOLE_LINE = 0.5      # two pieces of an inside that a staff line cut stand over each other for this share of the
                     # smaller one's width (0: off)
LINE_ROUND = 0.6     # and with the line between them they fill this share of their hull
LINE_WIDE = 1.2      # such a piece may be this many times as wide and as large as HOLE allows
HOLE_NECK = 0.05     # a staff line that is faint inside a head leaves the two pieces of the inside joined by a neck
                     # (0: off): with the neck filled in the line's rows (this share of the piece or more) the piece
                     # fills LINE_ROUND of its hull; at least this share of it lies over the line and as much under it
HOLE_LEAN = (0.2, 0.5)   # the inside of a printed half note lies on its side and rises to the right. Where a staff line that is
#                      faint inside the head leaves its two parts joined by a neck (as HOLE_NECK), the parts stand
#                      staggered, the upper one at the right of the lower one, and no paper of the one stands over the
#                      other: filled upright, the neck stays a dent. Such a piece is an inside where it is at least as wide
#                      as high, each of the two parts beside its narrowest row in the rows of the line holds the first
#                      number of its paper or more and is an inside by itself (small, or round), and the middle of the
#                      upper part stands to the right of the middle of the lower one by the second number of their
#                      distance in height or more. A census at this step on every scan page of LitChoir (142 dented pieces
#                      as large as an inside that cross the row of a staff line, each with the scorer's verdict for the
#                      note at it): 16 pass, all half notes on a line of four prints, 8 of them read as quarter notes
#                      and 7 made right by their columns; their parts lean by 0.71 to 1.38 and hold 0.24 or more. The
#                      paper in an older quarter rest (two parts, 0.48 and 0.57, a piece that stands upright), the ring
#                      of a head by hand (0.41 at most) and the cell of a sign do not pass. At a ledger line the same holds
#                      where the line is seen at both sides of the head (as HOLE_LEDGER asks): of 19 such pieces 3 pass,
#                      all half notes. Such an inside is whole where the page's other insides of the kind were halves, so
#                      it does not teach the page how large its holes are (the layer `lean`, see symbols.HOLLOW_PAGE).
#                      (None: off)
HOLE_LEDGER = (3, 0.9, 0.2)   # the rows of this many ledger lines over and under each staff count as lines for such a
#                      neck, where the ledger line is seen: at both sides of the paper, within the second number of
#                      staff spaces, a thin level stroke stands in the line's row over the third number of staff
#                      spaces or more. The bowls of a bold letter of the title and the paper between a slur and a
#                      head have a neck in such a row too, and no line that stands out past them (None: off)
CROSS = 0.2          # a mark goes through a staff line when its ink over and under the line is this near, sideways
WEAK = (0.05, 0.2)   # the share of long strokes with gaps: a whole copy has at most the first, a weak copy the second
WHOLE_GAP = 0.3      # on a whole copy, the gaps that are bridged are this share of the gaps bridged on a weak copy
THIN_EXACT = True    # the thin ink that is joined over gaps is the ink that no run of the reach goes through, to the pixel.
#                      OpenCV's opening lies one pixel to the right for a reach of an even number of pixels: the left
#                      column of every head, beam and letter was thin ink then, and was joined to what stands over or
#                      under it (False: as it was)
BLOT = 1.8           # solid ink that a disc of this many staff spaces fits in is a blot, not music


def line_thickness(ink: np.ndarray, rows: list[float], x0: int, x1: int) -> float:
    """The thickness of a staff's lines in px: the median height of the ink in the lines' rows."""
    runs: list[np.ndarray] = []
    height = ink.shape[0]
    xs = np.arange(int(x0) + 20, int(x1) - 20, 7, dtype=np.intp)
    if xs.size == 0:
        return 3.0
    for row in rows:
        r = int(round(row))
        if r - 12 < 0 or r + 13 > height:
            continue
        block = ink[r - 12:r + 13, xs] > 0
        # Match np.argmin(np.abs(near - 2)) priority: offset 2 > 1 > 3 > 0 > 4
        centre = np.full(xs.size, -1, dtype=np.intp)
        for off in (4, 0, 3, 1, 2):
            centre[block[10 + off]] = 10 + off
        valid = centre >= 0
        if not valid.any():
            continue
        sub = block[:, valid]
        cv = centre[valid]
        cols = np.arange(cv.size, dtype=np.intp)
        first = cv.copy()
        active = np.ones(cv.size, dtype=bool)
        while active.any():
            idx = np.flatnonzero(active)
            nxt = first[idx] - 1
            ok = (nxt >= 0) & sub[np.maximum(0, nxt), cols[idx]]
            first[idx[ok]] = nxt[ok]
            active[idx[~ok]] = False
        last = cv.copy()
        active = np.ones(cv.size, dtype=bool)
        while active.any():
            idx = np.flatnonzero(active)
            nxt = last[idx] + 1
            ok = (nxt <= 24) & sub[np.minimum(24, nxt), cols[idx]]
            last[idx[ok]] = nxt[ok]
            active[idx[~ok]] = False
        runs.append(last - first + 1)
    if not runs:
        return 3.0
    samples = np.concatenate(runs)
    thick = float(np.median(samples))
    # On a faded staff, only the whole rests can remain in the line rows.
    # If their height sets the line thickness, staff removal erases the rests.
    if len(rows) > 1 and samples.size <= 0.06 * xs.size * len(rows):
        space = (rows[-1] - rows[0]) / (len(rows) - 1)
        if thick > 0.4 * space:
            return 3.0
    return thick


END_BAR = (0.5, 0.25, 0.9)  # a staff ends with a bar line where a column from this many staff spaces before its end to
#   this many after it is ink in this share of the rows from the top line to the bottom line (the largest share of
#   such a column is kept as the staff's 'end_ink'). It is asked of the ink as it is scanned, before the blots are
#   taken out: a punch hole beside the bar line takes the line with its rim. A mark at or past such a line is no note
#   (symbols.END_MARK).
STRAY = (2.0, 0.3, 0.12)   # a line of the scan (a fold, the edge of a slip that was pasted on, the edge of the page) runs
#                            upright past a system: without a break from this many staff spaces over the top line of
#                            its first staff to as many under the bottom line of its last staff, and it is at most
#                            this many staff spaces wide. A bar line ends at the staff. It is taken out of the ink
#                            where it stands alone in its row, with at most this many staff spaces of ink beside it:
#                            a staff line, a head and a letter that it crosses stay whole (None: off)


def stray_lines(ink: np.ndarray, places: list[dict]) -> np.ndarray:
    """A mask of the upright lines that run past a system at both ends (STRAY), where they stand alone in their row."""
    out = np.zeros_like(ink)
    if not STRAY:
        return out
    height, width = ink.shape
    for place in places:
        lines = place['lines']
        space = (lines[0][4] - lines[0][0]) / 4
        top, bottom = int(lines[0][0] - STRAY[0] * space), int(lines[-1][4] + STRAY[0] * space)
        if top < 0 or bottom >= height:
            continue
        # (A line of the scan leans a little: its ink may lie in the next column.)
        near = ink[top:bottom + 1].copy()
        near[:, 1:] |= ink[top:bottom + 1, :-1]
        near[:, :-1] |= ink[top:bottom + 1, 1:]
        columns = np.nonzero(near.min(axis=0))[0]
        beside = int(STRAY[2] * space)
        start = None
        for index, column in enumerate(columns):
            start = column if start is None else start
            if index + 1 < len(columns) and columns[index + 1] == column + 1:
                continue
            x0, x1, start = int(start), int(column), None
            if x1 - x0 + 1 > STRAY[1] * space:
                continue
            inked = ink[:, x0:x1 + 1].max(axis=1)
            first, last = top, bottom
            while first > 0 and inked[first - 1]:
                first -= 1
            while last + 1 < height and inked[last + 1]:
                last += 1
            for row in range(first, last + 1):
                # The piece of ink that the line is in this row: alone where it is little wider than the line.
                left, right = x0, x1
                while left > 0 and ink[row, left - 1] and x0 - left <= beside:
                    left -= 1
                while right + 1 < width and ink[row, right + 1] and right - x1 <= beside:
                    right += 1
                if (x0 - left) + (right - x1) <= beside:
                    out[row, left:right + 1] = 1
    return out


SCAN_LINE = (0.9, 0.012, 20, 0.5, 1.0, 1.8)   # the line that a speck on a scanner's glass draws down a page is faint and
#   leans, so it is no unbroken column of ink (STRAY). It is looked for in the grey picture, through a system of two
#   staves or more: an upright stroke that is ink, or darker than the paper beside it (by the third number of grey
#   levels, against the paper within the fourth number of staff spaces), in the first number's share of the rows from
#   STRAY's place over the system to its place under it, and in that share of the rows of each end past the staves; along
#   a line that leans by at most the second number of columns in a row; at most as wide as STRAY allows; and the fifth
#   number of staff spaces or more from both ends of the staves (the line that opens a system and its last bar line
#   stand there, and the shadow of the page's edge goes on past them). It is taken out of the ink as a line of STRAY
#   is, where it stands alone in its row, but not where the row's piece is heavier than the line: a stem can stand on
#   the line, and it is black and wider (the darkness of the row's piece, summed, is more than the last number times
#   the median of the line's pieces). The stroke of a clef passes a system of one staff at both ends, so such a
#   system keeps to STRAY. (A census of every scan page of LitChoir: in a system of two staves or more, 9 thin lines
#   pass both ends and are not STRAY's: 5 are one scanner's line on two pages of one clean score, where it ran along a
#   half note as a second stem; 2 are the line that opens a system in the shadow of the page's edge, and 2 stand in a
#   photograph. A rule for one scan.) None: off


def scan_lines(grey: np.ndarray, ink: np.ndarray, places: list[dict]) -> np.ndarray:
    """A mask of the faint upright lines that run past a system of two staves or more at both ends (SCAN_LINE), where
    they stand alone in their row."""
    out = np.zeros_like(ink)
    if not SCAN_LINE or not STRAY:
        return out
    share, lean, darker, beside_paper, from_ends, heavy = SCAN_LINE
    height, width = ink.shape
    full_seen_cache: dict[int, np.ndarray] = {}
    for place in places:
        lines = place['lines']
        if len(lines) < 2:
            continue
        space = (lines[0][4] - lines[0][0]) / 4
        top, bottom = int(lines[0][0] - STRAY[0] * space), int(lines[-1][4] + STRAY[0] * space)
        if top < 0 or bottom >= height:
            continue
        kw = int(round(beside_paper * space)) | 1
        # Horizontal 1xkw blackhat is independent per row; compute only on [top:bottom+1] unless a line is found.
        hat_band = cv2.morphologyEx(grey[top:bottom + 1], cv2.MORPH_BLACKHAT, np.ones((1, kw), np.uint8))
        seen_band = ((hat_band >= darker) | (ink[top:bottom + 1] > 0)).astype(np.uint8)
        near_band = seen_band.copy()
        near_band[:, 1:] |= seen_band[:, :-1]
        near_band[:, :-1] |= seen_band[:, 1:]
        # The rows of the stretch, summed from its first row on: the sum of any run of rows is one difference.
        sums = np.vstack([np.zeros((1, width), np.int32), np.cumsum(near_band, axis=0, dtype=np.int32)])
        rows = bottom - top + 1
        middle = (top + bottom) / 2
        first_x, last_x = min(x0 for x0, _ in place['x']), max(x1 for _, x1 in place['x'])
        found = []
        for slope in np.linspace(-lean, lean, 13):
            # (The line is at column x in the middle row, and `shift` columns from it in each other row.)
            shifts = np.round(slope * (np.arange(top, bottom + 1) - middle)).astype(int)
            count = np.zeros(width, np.int32)
            start = 0
            for index in range(1, rows + 1):
                if index == rows or shifts[index] != shifts[start]:
                    count += np.roll(sums[index] - sums[start], -int(shifts[start]))
                    start = index
            columns = np.nonzero(count >= share * rows)[0]
            begin = None
            for index, column in enumerate(columns):
                begin = column if begin is None else begin
                if index + 1 < len(columns) and columns[index + 1] == column + 1:
                    continue
                x0, x1, begin = int(begin), int(column), None
                if x1 - x0 + 1 > STRAY[1] * space:
                    continue
                x = x0 + int(np.argmax(count[x0:x1 + 1]))
                if not (first_x + from_ends * space <= x <= last_x - from_ends * space):
                    continue
                found.append((int(count[x]), x, float(slope)))
        if not found:
            continue
        seen = full_seen_cache.get(kw)
        if seen is None:
            hat = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, np.ones((1, kw), np.uint8))
            seen = ((hat >= darker) | (ink > 0)).astype(np.uint8)
            full_seen_cache[kw] = seen
        taken = []
        for _, x, slope in sorted(found, reverse=True):
            if any(abs(x - other) <= STRAY[1] * space for other in taken):
                continue      # the same line at another lean

            def at(row: int, x: int = x, slope: float = slope, middle: float = middle) -> int:
                return x + int(round(slope * (row - middle)))

            def is_seen(row: int, seen: np.ndarray = seen) -> bool:
                column = at(row)
                return 1 <= column < width - 1 and bool(seen[row, column - 1:column + 2].any())

            # Both ends past the staves (without the rows at the staff lines, where a bar line ends).
            over = [is_seen(row) for row in range(top, int(lines[0][0] - 0.4 * space) + 1)]
            under = [is_seen(row) for row in range(int(lines[-1][4] + 0.4 * space), bottom + 1)]
            if not over or not under or np.mean(over) < share or np.mean(under) < share:
                continue
            taken.append(x)
            beside = int(STRAY[2] * space)
            # The line goes on past the stretch as far as it is seen, over breaks of half a staff space.
            first, last, gap = top, bottom, int(0.5 * space)
            while first > 0 and any(is_seen(row) for row in range(max(0, first - gap), first)):
                first -= 1
            while last + 1 < height and any(is_seen(row) for row in range(last + 1, min(height, last + 1 + gap))):
                last += 1
            pieces = []
            for row in range(first, last + 1):
                column = at(row)
                if not (1 <= column < width - 1) or not ink[row, column - 1:column + 2].any():
                    continue
                left, right = column - 1, column + 1
                while not ink[row, left] and left < right:
                    left += 1
                while not ink[row, right] and right > left:
                    right -= 1
                x0, x1 = left, right
                while left > 0 and ink[row, left - 1] and x0 - left <= beside:
                    left -= 1
                while right + 1 < width and ink[row, right + 1] and right - x1 <= beside:
                    right += 1
                if (x0 - left) + (right - x1) <= beside:
                    dark = int((255 - grey[row, max(0, left - 1):right + 2].astype(int)).sum())
                    pieces.append((row, left, right, dark))
            if pieces:
                limit = heavy * float(np.median([dark for _, _, _, dark in pieces]))
                for row, left, right, dark in pieces:
                    if dark <= limit:
                        out[row, left:right + 1] = 1
    return out


CLIP = (0.12, 0.7, 2, 1.0, 4.0, 0.45, 1.0, 0.6, 0.6, 8.0, 3.5, 0.15)   # the wire of a paperclip lies on the page as a band
#   of grey where the print is black: 2 px inside the ink its grey stands between the first and the second number of
#   the way from the page's ink to its paper (the third number: how far inside). A piece of such grey of the fourth
#   number of staff spaces squared or more, the fifth number of staff spaces long or more, is a wire where the ink at
#   it that is not black is a band of one width that turns back: between the sixth and the seventh number of staff
#   spaces thick, whole in the ninth share when it is opened with a disc of the eighth number of that thickness, the
#   tenth number of staff spaces long or more (its ink by its thickness), and the eleventh number of thicknesses or
#   more across its narrow side (the two arms of a clip; the shadow at a page's edge and a pale staff line are
#   straight). Its rim is as black as the print: the mask is the piece grown by the last number of staff spaces.
#   The mask tells a later step what the wire closes (symbols.CLIP_CELL). The wire stays in
#   the ink: taken out, the pieces of the print that it cut stood free (a sharp of a key signature under a clip was
#   read as two notes). (A census of every scan page of LitChoir: 151 thick grey pieces on 40 pages; 7 wires on 7
#   pages pass, each looked at; a slur of a pale print is 0.31 staff spaces thick, the rings of a binder are whole in
#   0.44, four more clips are too dark, too pale or two wires side by side and stay. The fresh set holds no such
#   grey.) None: off


def ink_and_paper(grey: np.ndarray, ink: np.ndarray) -> tuple[float, float]:
    """How dark the ink of a page is (the grey of its darkest quarter) and how light its paper. The grey of a mark is
    measured on the way from the one to the other: a pale print is black by its own measure."""
    return float(np.percentile(grey[ink > 0][::7], 25)), float(np.median(grey[::9, ::9]))


def clips(grey: np.ndarray, ink: np.ndarray, space: float) -> np.ndarray:
    """A mask of the wires of paperclips (CLIP)."""
    out = np.zeros_like(ink)
    if not CLIP or not ink.any():
        return out
    low, high, inside, least, side, slim, fat, brush, even, length, bend, rim = CLIP
    dark, paper = ink_and_paper(grey, ink)
    lut_level = (np.arange(256, dtype=np.float32) - np.float32(dark)) / np.float32(max(1.0, paper - dark))
    in_range = (lut_level >= low) & (lut_level <= high)
    ge_low = (lut_level >= low).astype(np.uint8)
    seed = (cv2.erode(ink, np.ones((2 * inside + 1, 2 * inside + 1), np.uint8)) > 0) & in_range[grey]
    seed = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    if count <= 1:
        return out
    reach = inside + 2
    wider = reach + int(round(rim * space))
    s = stats[1:]
    cands = np.flatnonzero((s[:, 4] >= least * space * space) & (np.maximum(s[:, 2], s[:, 3]) >= side * space)) + 1
    for index in cands.tolist():
        x, y, wide, tall, area = (int(value) for value in stats[index])
        x0, y0 = max(0, x - wider), max(0, y - wider)
        x1, y1 = min(ink.shape[1], x + wide + wider), min(ink.shape[0], y + tall + wider)
        piece = (labels[y0:y1, x0:x1] == index).astype(np.uint8)
        # The wire: the ink at the piece that is not as black as the print.
        wire = cv2.dilate(piece, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) & ink[y0:y1, x0:x1] \
            & ge_low[grey[y0:y1, x0:x1]]
        padded = np.pad(wire, 1)
        thick = 2 * float(cv2.distanceTransform(padded, cv2.DIST_L2, 5).max())
        if not slim * space <= thick <= fat * space or float(wire.sum()) / thick < length * space:
            continue
        disc = int(max(3, round(brush * thick))) | 1
        opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (disc, disc)))
        (_, _), across, _ = cv2.minAreaRect(np.column_stack(np.nonzero(wire)[::-1]).astype(np.float32))
        if float(opened.sum()) < even * float(wire.sum()) or min(across) < bend * thick:
            continue
        whole = cv2.dilate(piece, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wider + 1, 2 * wider + 1)))
        out[y0:y1, x0:x1] |= whole & ink[y0:y1, x0:x1]
    return out


CLIP_CROSS = (0.3, 1.2, 4, 0.15, 2.0, 2, 0.5)   # a wire that lies on the print hides it: where a paperclip crosses a
#   staff, each staff line is cut by a gap of ink that is not black (BLACK), between black ink at both sides, from the
#   first to the second number of staff spaces wide, with grey ink in at least the last share of its columns, and the
#   gaps of at least the third number of the five lines stand on one straight line (each within the fourth number of
#   staff spaces of it). Pencil, a marker and a shadow lie under the print or are no darker than it, and leave a black
#   line black. The ink in the band of the gaps, from the fifth number of staff spaces over the staff to as far under
#   it, and the sixth number of pixels wider at each side, is the print across the wire: a run of it that is not black
#   is ink where black ink stands at both of its ends along the row, and paper elsewhere. The wire is kept as a band
#   and not taken out of the picture: with the wire of a darker clip taken out, a sharp that it had cut from its
#   neighbour stood free and was read as two notes (round 84). None: off
WIRE_SHAPE = (0.2, 1.5, 0.15, 0.05, 0.15, 0.9)   # the gaps of a wire are one straight band: it leans by the first to the
#   second number of staff spaces sideways for each staff space down (a stem or a bar line stands upright), its gaps
#   differ in width by the third number of staff spaces at most and stand within the fourth of the fitted line, and
#   the wire itself is seen along that line: grey ink (darker than the paper by the fifth number of the way from the
#   paper to the page's ink) in the band in at least the last share of the rows between the staff lines, and of the
#   rows over the staff or under it, the reach of CLIP_CROSS. A gap that a scan or a worn print leaves in its lines
#   has paper between them (of 2,876 crossings on LitChoir's pages, the three of two paperclips pass, and the fresh
#   set has none; WIRE_SEEN: a census of the crossings that pass)
WIRE_SEEN = None


def _line_gaps(ink: np.ndarray, black: np.ndarray, staff: dict) -> list[tuple[int, float, float]]:
    """The gaps of ink that is not black in the lines of a staff, between black ink: (line, middle, width)."""
    low, high = CLIP_CROSS[0] * staff['space'], CLIP_CROSS[1] * staff['space']
    half = max(1, int(round(staff['thick'] / 2)))
    x0, x1 = max(0, int(staff['x0'])), min(ink.shape[1], int(staff['x1']) + 1)
    out = []
    for line, row in enumerate(staff['rows']):
        r0, r1 = max(0, int(round(row)) - half), int(round(row)) + half + 1
        dark = black[r0:r1, x0:x1].any(axis=0)
        grey = ink[r0:r1, x0:x1].any(axis=0) & ~dark
        columns = np.nonzero(~dark)[0]
        if not len(columns):
            continue
        breaks = np.nonzero(np.diff(columns) > 1)[0]
        for start, end in zip(np.r_[columns[0], columns[breaks + 1]], np.r_[columns[breaks], columns[-1]]):
            if low <= end - start + 1 <= high and start > 0 and end + 1 < len(dark) \
                    and float(grey[start:end + 1].mean()) >= CLIP_CROSS[6]:
                out.append((line, x0 + (start + end) / 2, float(end - start + 1)))
    return out


def _wire_seen(grey: np.ndarray, soft: float, a: float, b: float, half: float, y0: float, y1: float, rows: list,
               space: float) -> float:
    """The share of the rows from y0 to y1, off the staff lines, where the band around x = a + b * y holds grey ink."""
    hit = count = 0
    for y in range(max(0, int(y0)), min(grey.shape[0], int(y1))):
        if min(abs(y - row) for row in rows) < 0.25 * space:
            continue
        left, right = int(round(a + b * y - half)), int(round(a + b * y + half)) + 1
        if left < 0 or right > grey.shape[1]:
            continue
        count += 1
        hit += int(grey[y, left:right].min()) < soft
    return hit / count if count else 0.0


def wires(ink: np.ndarray, black: np.ndarray, staves: list[dict], grey: np.ndarray | None = None) -> np.ndarray:
    """A mask of the bands where a wire crosses a staff (CLIP_CROSS, WIRE_SHAPE)."""
    out = np.zeros_like(ink)
    if not CLIP_CROSS:
        return out
    _, _, need, near, reach, margin, _ = CLIP_CROSS
    soft = None
    if WIRE_SHAPE and grey is not None and ink.any():
        dark, paper = ink_and_paper(grey, ink)
        soft = paper - WIRE_SHAPE[4] * max(1.0, paper - dark)
    for index, staff in enumerate(staves):
        space = staff['space']
        gaps = _line_gaps(ink, black, staff)
        rows = staff['rows']
        taken = set()
        for i, (line, middle, _) in enumerate(gaps):
            for j, (other, there, _) in enumerate(gaps):
                if other <= line or i in taken:
                    continue
                slope = (there - middle) / (rows[other] - rows[line])
                members = [k for k, (n, x, _) in enumerate(gaps)
                           if abs(x - (middle + slope * (rows[n] - rows[line]))) <= near * space]
                if len({gaps[k][0] for k in members}) < need:
                    continue
                ys = np.array([rows[gaps[k][0]] for k in members]); xs = np.array([gaps[k][1] for k in members])
                b, a = np.polyfit(ys, xs, 1)
                wide = max(gaps[k][2] for k in members) / 2 + margin
                if WIRE_SHAPE:
                    widths = [gaps[k][2] / space for k in members]
                    if soft is None or not WIRE_SHAPE[0] <= abs(b) <= WIRE_SHAPE[1] \
                            or max(widths) - min(widths) > WIRE_SHAPE[2] \
                            or float(np.abs(xs - (a + b * ys)).max()) > WIRE_SHAPE[3] * space \
                            or _wire_seen(grey, soft, a, b, wide - margin, rows[0], rows[4], rows, space) < WIRE_SHAPE[5] \
                            or max(_wire_seen(grey, soft, a, b, wide - margin, rows[0] - reach * space, rows[0], rows, space),
                                   _wire_seen(grey, soft, a, b, wide - margin, rows[4], rows[4] + reach * space, rows,
                                              space)) < WIRE_SHAPE[5]:
                        continue
                if WIRE_SEEN is not None:
                    widths = [gaps[k][2] / space for k in members]
                    half = max(1, int(round(staff['thick'] / 2)))
                    share = float(np.mean([black[max(0, int(round(row)) - half):int(round(row)) + half + 1,
                                                 max(0, int(staff['x0'])):int(staff['x1']) + 1].any(axis=0).mean() for row in rows]))
                    WIRE_SEEN.append({'staff': index, 'x': float(a + b * rows[2]), 'y': float(rows[2]), 'slope': float(b),
                                      'lines': len({gaps[k][0] for k in members}), 'gaps': len(members),
                                      'wide': float(2 * wide / space), 'spread': float(max(widths) - min(widths)),
                                      'share': share, 'fit': float(np.abs(xs - (a + b * ys)).max() / space)})
                for y in range(max(0, int(rows[0] - reach * space)), min(ink.shape[0], int(rows[4] + reach * space) + 1)):
                    middle_x = a + b * y
                    out[y, max(0, int(round(middle_x - wide))):max(0, int(round(middle_x + wide)) + 1)] = 1
                taken.update(members)
    return out


def across_wire(ink: np.ndarray, black: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ink and the black ink with the print led across the bands of wires (CLIP_CROSS)."""
    soft = (band > 0) & (ink > 0) & (black == 0)
    if not soft.any():
        return ink, black
    fill = np.zeros(ink.shape, bool)
    dark = black > 0
    for row in np.nonzero(soft.any(axis=1))[0]:
        columns = np.nonzero(soft[row])[0]
        breaks = np.nonzero(np.diff(columns) > 1)[0]
        for start, end in zip(np.r_[columns[0], columns[breaks + 1]], np.r_[columns[breaks], columns[-1]]):
            if start > 0 and end + 1 < ink.shape[1] and dark[row, start - 1] and dark[row, end + 1]:
                fill[row, start:end + 1] = True
    ink = ink.copy()
    ink[soft] = 0
    ink[fill] = 1
    black = black.copy()
    black[fill] = 1
    return ink, black


BLACK = 0.12   # black ink is ink within this share of the way from the page's ink to its paper (ink_and_paper): the
#   print of the page. A line in pencil, a marker, the shadow of a slip and a smear are ink by the page's limit and
#   hold no black; the grey edge of a printed stroke stands beside its black. The mask changes no other layer; later
#   steps ask it (symbols.GREY_MARK, ties.TIE_SOFT).


def black_ink(grey: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """The ink that is as black as the print of its page (BLACK)."""
    if not ink.any():
        return np.zeros_like(ink)
    dark, paper = ink_and_paper(grey, ink)
    return ink & (grey < dark + BLACK * max(1.0, paper - dark)).astype(np.uint8)


def blots(ink: np.ndarray, space: float) -> np.ndarray:
    """1 on the blots of the page: solid ink that a disc of BLOT staff spaces fits in, with the ink at its rim. A
    punch hole, the shadow of a binding or a torn corner is a blot; no mark of music is that solid."""
    size = int(round(BLOT * space)) | 1
    solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    if not solid.any():
        return solid
    rim = int(round(0.5 * space)) | 1
    return cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim, rim)))


def _whole_inside(ink: np.ndarray, part: np.ndarray, x: int, y: int, space: float, slim: float | None = None) -> bool:
    """True when closed paper that is as high as a cell of the staff is the inside of a printed whole note (see
    WHOLE_INSIDE). `part` is the paper in its box, at (x, y) of the page. With `slim`, the sides may be that thin
    (see WHOLE_OVER)."""
    if not WHOLE_INSIDE:
        return False
    corner, thin, thick, long, tall = WHOLE_INSIDE
    if slim is not None:
        thin = slim
    height, width = part.shape
    if height > tall * width:
        return False
    edge = max(2, int(round(0.15 * min(width, height))))
    corners = (part[:edge, :edge].mean() + part[:edge, -edge:].mean()
               + part[-edge:, :edge].mean() + part[-edge:, -edge:].mean()) / 4
    if corners >= corner:
        return False
    middle = y + height // 2
    row = ink[middle]
    columns = np.nonzero(part[height // 2])[0]
    if len(columns) == 0:
        return False
    left, right = x + int(columns[0]) - 1, x + int(columns[-1]) + 1
    first = left
    while first >= 0 and row[first]:
        first -= 1
    last = right
    while last < len(row) and row[last]:
        last += 1
    for side, column in ((left - first, (left + first + 1) // 2), (last - right, (right + last - 1) // 2)):
        if not thin * space <= side <= thick * space:
            return False
        upright = ink[:, column]
        top = bottom = middle
        while top >= 0 and upright[top]:
            top -= 1
        while bottom < len(upright) and upright[bottom]:
            bottom += 1
        if bottom - top - 1 > long * space:
            return False
    return True


def _between_filled_heads(ink: np.ndarray, part: np.ndarray, x: int, y: int, space: float) -> bool:
    """Check for a wide gap with solid ink on both sides between two staff lines."""
    height, width = part.shape
    if height < 0.8 * space or width < space or min(part[0].sum(), part[-1].sum()) < space:
        return False
    # Two slanted heads can leave long edges at the staff lines. A barline beside a clef is much thinner.
    middle = height // 2
    columns = np.flatnonzero(part[middle])
    left, right = x + columns[0], x + columns[-1] + 1
    row = ink[y + middle]
    reach = max(1, round(0.75 * space))
    return (left >= reach and right + reach <= len(row)
            and row[left - reach:left].all() and row[right:right + reach].all())


def head_holes(ink: np.ndarray, space: float, line: float = 0.0, rows: list[float] | None = None,
               clefs: list[tuple[float, float, float, float]] | None = None, least: float | None = None,
               ledgers: list[float] | None = None, lean: list | None = None,
               _cc: tuple[int, np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """1 where paper is closed in by ink and can be the inside of a hollow note head.

    The inside of a head is round: it has no dent. Paper that is closed in between two marks has one. A sharp or a
    natural before a head closes in the paper between them, and so do two heads side by side: that paper is wide at
    the staff lines and narrow at its middle, where the head bulges into it. A cell between two staff lines and two
    upright strokes has no dent, but it has straight sides, and it is left out too.

    A thick staff line through a head that a hand drew cuts its inside into two pieces, and each piece has a dent
    where the line is. With `line` (the thickness of the staff lines in px), two such pieces, one over the other
    with a band of ink as thick as a line between them, are one inside when the two and the band are round together.
    With `rows` (the rows of the page's staff lines), a line that is faint inside a head is seen too: _necked().
    `clefs` are the boxes (first column, last column, first row, last row) where HOLE_SIDE does not hold. `least` is
    the share of its hull that an inside fills (ROUND when None; see RAGGED). `ledgers` are the rows where ledger
    lines can run: a ledger line that is faint inside its head leaves a neck too (HOLE_LEDGER)."""
    lined = np.array(sorted(rows), float) if rows else None
    beside = np.array(sorted(ledgers), float) if ledgers else None
    if _cc is not None:
        count, labels, stats = _cc
    else:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((1 - ink).astype(np.uint8), connectivity=4)
    keep = np.zeros(count, bool)
    dented = []
    leaned = []        # the insides that only HOLE_LEAN keeps (handed back in `lean`)
    pressed = []       # cells that are a whole note's inside but for a side that is a little thin (see WHOLE_OVER)
    more = LINE_WIDE if line and HOLE_LINE else 1.0
    max_area_d = more * HOLE[0] * space * space
    max_h = HOLE[1] * space
    max_w_d = more * HOLE[2] * space
    max_area_h = HOLE[0] * space * space
    max_w_h = HOLE[2] * space
    if count > 1:
        s = stats[1:]
        cand_mask = (s[:, 4] >= 6) & (s[:, 4] <= max_area_d) & (s[:, 3] <= max_h) & (s[:, 2] <= max_w_d)
        cand_indices = (np.flatnonzero(cand_mask) + 1).tolist()
    else:
        cand_indices = []
    for index in cand_indices:
        x, y, width, height, area = stats[index]
        part = (labels[y:y + height, x:x + width] == index).astype(np.uint8)
        if height >= 0.6 * space and (area >= 0.7 * width * height or _between_filled_heads(ink, part, x, y, space)):
            # A cell between two staff lines and two upright strokes: it is as high as the gap between the lines in
            # most of its columns. The inside of a head is round, so few of its columns have the full height.
            if (part.sum(axis=0) >= 0.9 * height).mean() >= 0.5 and not _whole_inside(ink, part, x, y, space):
                if WHOLE_OVER and line and area <= max_area_h and width <= max_w_h \
                        and _whole_inside(ink, part, x, y, space, WHOLE_OVER[0]) and _round(part, area, least):
                    pressed.append(index)
                continue
        if HOLE_SIDE and width >= HOLE_SIDE[0] * space and _straight_side(ink, part, x, y, space) \
                and not any(left <= x + width / 2 <= right and top <= y + height / 2 <= bottom
                            for left, right, top, bottom in clefs or []):
            continue
        dented.append(index)
        if area > max_area_h or width > max_w_h:
            continue
        if area >= 0.06 * space * space and not _round(part, area, least):
            if not (line and HOLE_NECK and lined is not None and _necked(part, area, line, y, lined)):
                if not (line and HOLE_NECK and beside is not None and _necked(part, area, line, y, beside)
                        and _ledger_at(ink, x, y, width, height, beside, line, space)):
                    if not (line and HOLE_LEAN and lined is not None and _leaning(part, area, line, y, lined, space, least)) \
                            and not (line and HOLE_LEAN and beside is not None and _leaning(part, area, line, y, beside, space, least)
                                     and _ledger_at(ink, x, y, width, height, beside, line, space)):
                        continue
                    leaned.append(index)
        keep[index] = True
    for index in pressed:
        x, y, width, height, area = stats[index]
        for other in np.nonzero(keep)[0]:
            ox, oy, ow, oh, oa = stats[other]
            gap = oy - (y + height) if oy > y else y - (oy + oh)
            if 1 <= gap <= line + 3 and min(x + width, ox + ow) - max(x, ox) >= WHOLE_OVER[1] * max(width, ow) \
                    and _whole_inside(ink, (labels[oy:oy + oh, ox:ox + ow] == other).astype(np.uint8), ox, oy, space):
                keep[index] = True
                break
    if line and HOLE_LINE and dented:
        dented_arr = np.asarray(dented, dtype=np.intp)
        d_ys = stats[dented_arr, 1]
        order = np.argsort(d_ys, kind='mergesort')
        dented_sorted = dented_arr[order].tolist()
        ys_sorted = d_ys[order]
        max_gap = line + 3
        for upper in dented:
            ux, uy, uw, uh, ua = stats[upper]
            lo_y = uy + uh + 1
            hi_y = uy + uh + max_gap
            i0 = int(np.searchsorted(ys_sorted, lo_y, side='left'))
            i1 = int(np.searchsorted(ys_sorted, hi_y, side='right'))
            for pos in range(i0, i1):
                lower = dented_sorted[pos]
                if lower == upper or (keep[upper] and keep[lower]):
                    continue
                lx, ly, lw, lh, la = stats[lower]
                gap = ly - (uy + uh)
                if not 1 <= gap <= max_gap:
                    continue
                x0, x1 = max(ux, lx), min(ux + uw, lx + lw)
                if x1 - x0 < HOLE_LINE * min(uw, lw) or ly + lh - uy > max_h \
                        or ua + la > max_area_d:
                    continue
                if ink[uy + uh:ly, x0:x1].mean() < 0.9:
                    continue
                left, right = min(ux, lx), max(ux + uw, lx + lw)
                both = ((labels[uy:ly + lh, left:right] == upper) | (labels[uy:ly + lh, left:right] == lower)).astype(np.uint8)
                both[uh:uh + gap, x0 - left:x1 - left] = 1
                # The band takes the two pieces' own columns only: the staff line goes on at both sides.
                columns = both[:uh].any(axis=0) & both[uh + gap:].any(axis=0)
                both[uh:uh + gap] &= columns.astype(np.uint8)
                if _round(both, int(both.sum()), LINE_ROUND):
                    keep[upper] = keep[lower] = True
    if lean is not None:
        lean.append(np.isin(labels, leaned).astype(np.uint8))
    return keep[labels].astype(np.uint8)


def _straight_side(ink: np.ndarray, part: np.ndarray, x: int, y: int, space: float) -> bool:
    """True when one end of a piece of closed paper is straight and lies against a long upright stroke (see
    HOLE_SIDE). `part` is the paper in its box, at (x, y) of the page."""
    share, long = HOLE_SIDE[1], HOLE_SIDE[2]
    height, width = part.shape
    columns = part.sum(axis=0)
    edge = max(1, int(round(0.1 * width)))
    middle = y + height // 2
    for straight, start, step in ((columns[:edge].mean() >= share * height, x, -1),
                                  (columns[-edge:].mean() >= share * height, x + width - 1, 1)):
        if not straight:
            continue
        column = next((start + step * far for far in range(1, 5)
                       if 0 <= start + step * far < ink.shape[1] and ink[middle, start + step * far]), None)
        if column is None:
            continue
        top = bottom = middle
        while top > 0 and ink[top - 1, column]:
            top -= 1
        while bottom < ink.shape[0] - 1 and ink[bottom + 1, column]:
            bottom += 1
        if bottom - top + 1 >= long * space:
            return True
    return False


def _ledger_at(ink: np.ndarray, x: int, y: int, width: int, height: int, rows: np.ndarray, line: float, space: float) -> bool:
    """True where a ledger line goes through a piece of closed paper (HOLE_LEDGER): in one of the rows where a ledger
    line can run, a thin level stroke stands out at both sides of the piece, past the rim of the head."""
    reach, least = int(round(HOLE_LEDGER[1] * space)), HOLE_LEDGER[2] * space
    thin = line + 3
    for row in rows[(rows > y) & (rows < y + height - 1)]:
        at = int(round(row))
        sides = 0
        for columns in (range(x - 1, max(-1, x - 1 - reach), -1), range(x + width, min(ink.shape[1], x + width + reach))):
            seen = 0
            for column in columns:
                rows_here = [near for near in (at - 1, at, at + 1) if 0 <= near < ink.shape[0] and ink[near, column]]
                if not rows_here:
                    continue
                top = bottom = rows_here[0]
                while top > 0 and ink[top - 1, column]:
                    top -= 1
                while bottom < ink.shape[0] - 1 and ink[bottom + 1, column]:
                    bottom += 1
                seen += bottom - top + 1 <= thin
            sides += seen >= least
        if sides == 2:
            return True
    return False


def _necked(part: np.ndarray, area: int, line: float, top: int, rows: np.ndarray) -> bool:
    """True for the inside of a head that a faint staff line cuts nearly in two. The line's ink comes in from both
    sides and does not meet, so the inside is one piece of paper with a neck, and the neck is a dent. `rows` are
    the staff lines of the page and `top` is the row of the piece's first row. Where a staff line runs, the paper
    between two parts of the piece that stand over each other, at most as far apart as a line is thick, is the
    line: with it the piece is round."""
    high = int(round(line + 3))
    at = np.arange(top, top + part.shape[0])
    padded = np.pad(part, ((high, high), (0, 0)))
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((high + 1, 1), np.uint8))[high:-high]
    for row in rows[(rows > top) & (rows < top + part.shape[0] - 1)]:
        lined = np.abs(at - row) <= line / 2 + 2
        # The line goes through the piece: a good part of the paper lies over it and a good part under it.
        if min(part[at < row][~lined[at < row]].sum(), part[at > row][~lined[at > row]].sum()) < HOLE_NECK * area:
            continue
        filled = part | (closed & lined[:, None].astype(np.uint8))
        whole = int(filled.sum())
        if whole - area >= HOLE_NECK * area and _round(filled, whole, LINE_ROUND):
            return True
    return False


def _leaning(part: np.ndarray, area: int, line: float, top: int, rows: np.ndarray, space: float,
             least: float | None = None) -> bool:
    """True for the inside of a printed half note that a faint staff line cuts nearly in two where its two parts stand
    staggered (HOLE_LEAN): the inside lies on its side and rises to the right, so the part over the line stands at the
    right of the part under it, and _necked(), which fills the line upright, finds nothing between them. The piece is
    cut at its narrowest row in the rows of the line; each part is a good part of it and an inside by itself, and the
    line from the middle of the lower part to the middle of the upper one rises to the right."""
    if part.shape[1] < part.shape[0]:
        return False        # the inside of a head lies on its side
    at = np.arange(top, top + part.shape[0])
    widths = part.sum(axis=1)
    for row in rows[(rows > top) & (rows < top + part.shape[0] - 1)]:
        near = np.nonzero(np.abs(at - row) <= line / 2 + 2)[0]
        neck = int(near[np.argmin(widths[near])])
        over, under = part[:neck], part[neck + 1:]
        if min(int(over.sum()), int(under.sum())) < HOLE_LEAN[0] * area:
            continue
        over_rows, over_columns = np.nonzero(over)
        under_rows, under_columns = np.nonzero(under)
        aside = float(over_columns.mean() - under_columns.mean())
        down = float(under_rows.mean() + neck + 1 - over_rows.mean())
        if aside < HOLE_LEAN[1] * down:
            continue
        if all(int(half.sum()) < 0.06 * space * space or _round(half, int(half.sum()), least) for half in (over, under)):
            return True
    return False


def _round(part: np.ndarray, area: int, least: float | None = None) -> bool:
    """True when a piece of paper fills its hull (ROUND of it, or `least`): it has no dent."""
    contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(np.vstack(contours))
    # The hull runs through the middles of the rim's pixels: half a pixel is added all around it.
    full = cv2.contourArea(hull) + cv2.arcLength(hull, True) / 2 + 1
    return area >= (ROUND if least is None else least) * full


def _opened(image: np.ndarray, kernel: np.ndarray, exact: bool) -> np.ndarray:
    """The opening of an image. OpenCV's own opening is one pixel off for a kernel of an even size (down for a kernel
    that stands, to the right for one that lies); the exact one is not."""
    if not exact:
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    high, wide = kernel.shape
    worn = cv2.erode(image, kernel, anchor=(wide // 2, high // 2))
    return cv2.dilate(worn, kernel, anchor=(wide - 1 - wide // 2, high - 1 - high // 2))


def staff_lines(solid: np.ndarray, staves: list[dict]) -> np.ndarray:
    """1 on the pixels of the staff lines that nothing else stands on."""
    out = np.zeros_like(solid)
    width = solid.shape[1]
    thin_by_limit: dict[int, np.ndarray] = {}
    for staff in staves:
        thick = staff['thick']
        limit = int(round(thick + max(2.0, 0.5 * thick)))
        thin = thin_by_limit.get(limit)
        if thin is None:
            tall = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((limit + 1, 1), np.uint8))
            thin = solid & (1 - tall)
            thin_by_limit[limit] = thin
        half = int(np.ceil(thick / 2 + 2))
        first, last = max(0, int(staff['x0'] - 1.5 * staff['space'])), min(width, int(staff['x1'] + 1.5 * staff['space']))
        if last <= first:
            continue
        for row in staff['rows']:
            row = int(round(row))
            out[max(0, row - half):row + half + 1, first:last] |= thin[max(0, row - half):row + half + 1, first:last]
    return out


def upright(ink: np.ndarray, length: int) -> np.ndarray:
    """1 where the ink stands at least `length` px high along a line that is upright or leans a little."""
    out = np.zeros_like(ink)
    for lean in LEAN:
        width = int(np.ceil(abs(lean) * length)) + 1
        kernel = np.zeros((length, width), np.uint8)
        for y in range(length):
            x = int(round(abs(lean) * y))
            kernel[y, x if lean >= 0 else width - 1 - x] = 1
        out |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    return out


def _highlight_stripes(between: np.ndarray, space: float):
    """Keep intact stripes. Join gray areas that a stem or a lyric divides."""
    def runs(mask: np.ndarray) -> list[tuple[int, int]]:
        covered = mask.mean(axis=0) > 0.78
        edges = np.flatnonzero(np.diff(np.r_[False, covered, False])).reshape(-1, 2)
        return [(int(a), int(b)) for a, b in edges if 0.85 * space <= b - a <= 2.8 * space]

    shade = ((between > 25) & (between < 110)).astype(np.uint8)
    intact = runs(shade)
    for a, b in intact:
        yield a, b, False
    # Close short breaks in the gray mask. Keep the white gaps between narrow lines.
    span = max(3, round(0.55 * space) | 1)
    joined = cv2.morphologyEx(shade, cv2.MORPH_CLOSE, np.ones((1, span), np.uint8))
    for a, b in runs(joined & (between < 200)):
        if not any(a < right and left < b for left, right in intact):
            yield a, b, True


def _clear_highlighter(ink: np.ndarray, grey: np.ndarray, staves: list[dict],
                       space: float) -> list[tuple[int, int, int, int]]:
    """Separate black ink from a wide gray stripe that crosses two staves."""
    repaired_areas = []
    for upper, lower in zip(staves, staves[1:]):
        if upper['system'] != lower['system']:
            continue
        top, bottom = round(upper['rows'][4] + space), round(lower['rows'][0] - space)
        if bottom - top < 4 * space:
            continue
        # A stripe covers most of the gap. A stem or barline has black ink in this gap.
        between = grey[top:bottom:4]
        for a, b, repaired in _highlight_stripes(between, space):
            if b < max(upper['x0'], lower['x0']) or a > min(upper['x1'], lower['x1']):
                continue
            # Leave the gray area above a broken stripe for the fermata check.
            y0 = max(0, round(upper['rows'][0] - (0.4 if repaired else 3) * space))
            y1 = round(lower['rows'][4] + 3 * space)
            # A tilted stripe can leave a narrow edge that looks like a stem.
            margin = round((1.1 if repaired else 0.9) * space)
            x0, x1 = max(0, a - margin), b + margin
            column = grey[y0:y1, x0:x1]
            if (column < 10).mean() < 0.04:
                continue
            ink[y0:y1, x0:x1] = column < 20
            if repaired:
                repaired_areas.append((x0, y0, x1, y1))
    return repaired_areas


def read_layers(grey: np.ndarray, places: list[dict], no_holes: np.ndarray | None = None) -> dict:
    """The layers of a clean page. `places` is what clean_page() returns. The result holds the masks 'ink', 'holes',
    'solid' (ink and holes), 'lines', 'free' (solid without the staff lines), 'joined' (free with the dashes of thin
    strokes joined), 'up', 'stems' (the thin part of the slim upright strokes), 'marks' (free without stems) and
    'thick'; 'bare' (the ink without staff lines and without the filling of the holes); 'strokes' (see _strokes);
    'staves' (each staff: rows, x0, x1, space, thick, system, number, top, bottom, end_bar, end_ink) and 'space' (the page's staff
    space in px); 'ragged' (closed-in paper that is not quite round and is not filled: see RAGGED). `no_holes` is 1
    on closed-in paper that a first reading of the page found to be no inside of a head
    (symbols.big_holes): it is not filled."""
    ink = ink_mask(grey)
    staves = []
    for system, place in enumerate(places):
        for number, (rows, (x0, x1)) in enumerate(zip(place['lines'], place['x'])):
            staves.append({'rows': [float(row) for row in rows], 'x0': int(x0), 'x1': int(x1),
                           'space': (rows[4] - rows[0]) / 4, 'thick': line_thickness(ink, rows, x0, x1),
                           'system': system, 'number': number, 'top': place['top'], 'bottom': place['bottom']})
            if number == 0 and 'system_directions' in place:
                staves[-1]['system_directions'] = place['system_directions']
    if not staves:
        raise ValueError('a page without staves has no layers')
    if 'tempo_heading' in places[0]:
        staves[0]['tempo_heading'] = places[0]['tempo_heading']
    if 'tempo_headings' in places[0]:
        staves[0]['tempo_headings'] = places[0]['tempo_headings']
    space = float(np.median([staff['space'] for staff in staves]))
    repaired = _clear_highlighter(ink, grey, staves, space)
    blot_mask = blots(ink, space)
    if blot_mask.any():
        # Trim any right-margin 3-hole-punch blot that dragged a staff's x1 past its system sibling(s).
        by_sys: dict[int, list[dict]] = {}
        for st in staves:
            by_sys.setdefault(st['system'], []).append(st)
        for sys_st in by_sys.values():
            if len(sys_st) < 2:
                continue
            min_x1 = min(s['x1'] for s in sys_st)
            for st in sys_st:
                if st['x1'] > min_x1 + 0.65 * space:
                    top_b = max(0, int(st['rows'][0]) - int(space))
                    bot_b = min(ink.shape[0], int(st['rows'][4]) + int(space) + 1)
                    c_lo = max(0, min_x1)
                    c_hi = min(ink.shape[1], st['x1'] + 1)
                    if c_hi > c_lo:
                        bcols = np.nonzero(blot_mask[top_b:bot_b, c_lo:c_hi].any(axis=0))[0]
                        if bcols.size:
                            st['x1'] = max(min_x1, c_lo + int(bcols[0]) - 1)
    if any(staff['x1'] - staff['x0'] >= 6.0 * staff['space'] for staff in staves):
        _flat_chk = cv2.erode(ink, np.ones((1, max(12, int(round(1.2 * space)))), np.uint8))
        _fh_chk, _fw_chk = _flat_chk.shape
        for staff in staves:
            _sp_c = float(staff['space'])
            if staff['x1'] - staff['x0'] < 6.0 * _sp_c:
                continue
            _cx0 = max(0, int(staff['x0'] + 2.0 * _sp_c))
            _cx1 = min(_fw_chk, int(staff['x1'] - 2.0 * _sp_c))
            if _cx1 <= _cx0 + 12:
                continue

            def _line_cov(ry_f: float) -> float:
                _ry0 = max(0, int(round(ry_f)) - 2)
                _ry1 = min(_fh_chk, int(round(ry_f)) + 3)
                return float(_flat_chk[_ry0:_ry1, _cx0:_cx1].any(axis=0).mean()) if _ry1 > _ry0 else 0.0

            def _refine_line(ry_f: float) -> float:
                _ry0 = max(0, int(round(ry_f)) - max(3, int(round(0.25 * _sp_c))))
                _ry1 = min(_fh_chk, int(round(ry_f)) + max(3, int(round(0.25 * _sp_c))) + 1)
                if _ry1 <= _ry0:
                    return float(ry_f)
                _w = ink[_ry0:_ry1, _cx0:_cx1].sum(axis=1).astype(float)
                if _w.max() <= 0:
                    return float(ry_f)
                _mask_w = _w * (_w >= 0.6 * _w.max())
                return float(_ry0 + (_mask_w * np.arange(len(_w))).sum() / _mask_w.sum())

            _rs = list(staff['rows'])
            _covs = [_line_cov(r) for r in _rs]
            _c_abv = _line_cov(_rs[0] - _sp_c)
            _c_bel = _line_cov(_rs[4] + _sp_c)
            if _covs[0] <= 0.45 and min(_covs[1:]) >= 0.72 and _c_bel >= 0.70 and _c_abv <= 0.25:
                _r_new = _refine_line(_rs[4] + _sp_c)
                staff['rows'] = [_rs[1], _rs[2], _rs[3], _rs[4], _r_new]
                staff['space'] = (staff['rows'][4] - staff['rows'][0]) / 4.0
                staff['thick'] = line_thickness(ink, staff['rows'], staff['x0'], staff['x1'])
            elif _covs[4] <= 0.45 and min(_covs[:4]) >= 0.72 and _c_abv >= 0.70 and _c_bel <= 0.25:
                _r_new = _refine_line(_rs[0] - _sp_c)
                staff['rows'] = [_r_new, _rs[0], _rs[1], _rs[2], _rs[3]]
                staff['space'] = (staff['rows'][4] - staff['rows'][0]) / 4.0
                staff['thick'] = line_thickness(ink, staff['rows'], staff['x0'], staff['x1'])
    for staff in staves:
        top, bottom = int(staff['rows'][0]), int(staff['rows'][4])
        columns = ink[top:bottom + 1, max(0, int(staff['x1'] - END_BAR[0] * space)):int(staff['x1'] + END_BAR[1] * space) + 1]
        staff['end_ink'] = float(columns.mean(axis=0).max()) if columns.size else 0.0
        staff['end_bar'] = staff['end_ink'] >= END_BAR[2]
    ink = ink & (1 - blot_mask)
    ink = ink & (1 - stray_lines(ink, places))
    ink = ink & (1 - scan_lines(grey, ink, places))
    clip = clips(grey, ink, space)
    black = black_ink(grey, ink)
    if CLIP_CROSS:
        band = wires(ink, black, staves, grey)
        if band.any():
            ink, black = across_wire(ink, black, band)
    clefs = [(staff['x0'] - space, staff['x0'] + HOLE_SIDE[3] * space, staff['rows'][0] - 2 * space, staff['rows'][4] + 2 * space)
             for staff in staves] if HOLE_SIDE else None
    ledgers = [staff['rows'][end] + side * step * staff['space'] for staff in staves for end, side in ((0, -1), (4, 1))
               for step in range(1, HOLE_LEDGER[0] + 1)] if HOLE_LEDGER else None
    lean = []
    max_thick = max(staff['thick'] for staff in staves)
    staff_rows = [row for staff in staves for row in staff['rows']]
    inv_cc = cv2.connectedComponentsWithStats((1 - ink).astype(np.uint8), connectivity=4)[:3]
    holes = head_holes(ink, space, max_thick, staff_rows, clefs,
                       ledgers=ledgers, lean=lean, _cc=inv_cc)
    # The rim of a hollow head can have a small break, in print and in a copy: the paper inside is closed in again
    # when the break is closed. These open holes are kept apart: they are asked only where a head is missing.
    size = int(max(3, round(HOLE_GAP * space))) | 1
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((size, 1), np.uint8)) \
        | cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, size), np.uint8))
    open_holes = head_holes(closed, space, clefs=clefs) & (1 - ink) & (1 - holes)
    ragged = np.zeros_like(holes)
    if RAGGED:
        ragged = head_holes(ink, space, max_thick, staff_rows, clefs, RAGGED, _cc=inv_cc) & (1 - holes)
    if no_holes is not None:
        count, labels = cv2.connectedComponents(holes, connectivity=4)
        gone = np.isin(labels, np.unique(labels[(no_holes > 0) & (holes > 0)])) & (holes > 0)
        holes = holes & (1 - gone.astype(np.uint8))
        open_holes = open_holes & (1 - gone.astype(np.uint8))
    lean = lean[0] & holes
    solid = ink | holes
    lines = staff_lines(solid, staves)
    free = solid & (1 - lines)
    reach = int(max(3, round(0.3 * space)))
    # A head that a hand drew as a slanted stroke across a thick staff line is no higher than the line in any one
    # column, so the line was taken away under it and the head fell into two pieces. Where wide ink touches a staff
    # line from above and, a little to the left, from below, the stroke goes through the line.
    wide_ink = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((1, reach), np.uint8))
    side = int(round(CROSS * space))
    crossing = np.zeros_like(lines)
    height, width = lines.shape
    for staff in staves:
        half = int(np.ceil(staff['thick'] / 2 + 2))
        first, last = max(0, int(staff['x0'] - 1.5 * staff['space'])), min(width, int(staff['x1'] + 1.5 * staff['space']))
        if last <= first:
            continue
        for row in staff['rows']:
            row = int(round(row))
            top, bottom = row - half - 1, row + half + 1
            if top - 1 < 0 or bottom + 2 > height:
                continue
            # The stroke rises to the right: over the line its ink is at the right, under the line at the left.
            over = wide_ink[top - 1:top + 1, first:last].max(axis=0).reshape(1, -1)
            under = wide_ink[bottom:bottom + 2, first:last].max(axis=0).reshape(1, -1)
            kernel = np.ones((1, side + 1), np.uint8)
            both = cv2.dilate(over, kernel, anchor=(0, 0)) & cv2.dilate(under, kernel, anchor=(side, 0))
            crossing[row - half:row + half + 1, first:last] = lines[row - half:row + half + 1, first:last] & both
    lines = lines & (1 - crossing)
    free = free | crossing
    # A weak copy breaks a thin stem into dashes. Thin ink is joined over small gaps in its own column.
    thin_ink = free & (1 - _opened(free, np.ones((1, reach), np.uint8), THIN_EXACT))
    gap = int(max(4, round(DASH_GAP * space)))
    # A thin stroke that crosses a staff line was cut there when the line was taken away, if the copy had weakened
    # it at the line. Where a staff line has thin ink close over it and close under it, the stroke goes through.
    near = int(round(max(staff['thick'] for staff in staves) + 0.3 * space))
    kernel = np.ones((near + 1, 1), np.uint8)
    over = cv2.dilate(thin_ink, kernel, anchor=(0, near))
    under = cv2.dilate(thin_ink, kernel, anchor=(0, 0))
    through = lines & over & under
    joined = free | cv2.morphologyEx(thin_ink | through, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
    up = upright(joined, int(round(UPRIGHT * space)))
    strokes, stems = _strokes(up, joined, free, space, holes)
    # The page shows whether it is a weak copy: its long strokes have gaps. On a page whose strokes are whole, a gap
    # ends a stroke, so the ink is joined over small gaps only.
    long = [stroke for stroke in strokes if stroke['slim'] and stroke['y1'] - stroke['y0'] >= 2.5 * space]
    # The repaired ink has a different threshold. Use the other strokes to measure gaps on this page.
    if repaired:
        long = [s for s in long if not any(x0 <= s['x'] < x1 and s['y1'] >= y0 and s['y0'] < y1
                                           for x0, y0, x1, y1 in repaired)]
    broken = float(np.mean([((stroke['left'] + stroke['right'] - 1) <= 0).mean() > 0.03 for stroke in long])) if long else 0.0
    weak = float(np.clip((broken - WEAK[0]) / (WEAK[1] - WEAK[0]), 0.0, 1.0))
    bridge = WHOLE_GAP + (1.0 - WHOLE_GAP) * weak
    if bridge < 1.0:
        gap = int(max(3, round(DASH_GAP * bridge * space)))
        joined = free | cv2.morphologyEx(thin_ink | through, cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
    marks = free & (1 - stems)
    brush = int(max(5, round(BRUSH * space))) | 1
    thick = cv2.morphologyEx(marks, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (brush, brush)))
    # The ink without the staff lines and without the filling of the holes, with thin strokes going through the lines.
    bare = (ink & (1 - lines)) | through
    return {'grey': grey, 'ink': ink, 'holes': holes, 'open_holes': open_holes, 'ragged': ragged, 'solid': solid,
            'lines': lines, 'free': free, 'joined': joined, 'up': up,
            'stems': stems, 'marks': marks, 'thick': thick, 'strokes': strokes, 'staves': staves, 'space': space,
            'bare': bare, 'weak': weak, 'bridge': bridge, 'clip': clip, 'black': black, 'lean': lean,
            'repaired_stripes': repaired}


def _strokes(up: np.ndarray, joined: np.ndarray, free: np.ndarray, space: float,
             holes: np.ndarray | None = None) -> tuple[list[dict], np.ndarray]:
    """The upright strokes, and the mask of the thin part of each slim stroke.

    Each stroke: 'x' (its column at its middle row), 'y0', 'y1', 'width' (px; the median width of the ink that it
    stands in), 'slim' (True for a stem or a bar line), 'xs' (its column in each row from y0) and 'left', 'right' (how
    far the ink reaches from that column in each row, in px; 0 where the stroke has a gap). Where a head, a beam or a
    flag joins a stroke, the ink is much wider than the stroke; there the stroke's own part stays in the page."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(up, connectivity=8)
    height, width = free.shape
    strokes = []
    stems = np.zeros_like(free)
    # Precompute all contiguous horizontal ink runs in `free` once so per-stroke span lookup is O(log R).
    stride = width + 1
    pad_f = np.zeros((height, stride), dtype=np.uint8)
    pad_f[:, :width] = (free > 0)
    flat_f = pad_f.ravel()
    r_starts = np.flatnonzero((flat_f[1:] == 1) & (flat_f[:-1] == 0)) + 1
    if flat_f.size and flat_f[0]:
        r_starts = np.r_[0, r_starts]
    r_ends = np.flatnonzero((flat_f[1:] == 0) & (flat_f[:-1] == 1))
    for index in range(1, count):
        x, y, wide, high, _ = stats[index]
        part = labels[y:y + high, x:x + wide] == index
        columns = np.arange(wide, dtype=np.int32)
        row_counts = part.sum(axis=1)
        xs = np.rint(x + (part.astype(np.int32) @ columns) / np.maximum(1, row_counts)).astype(int)
        rows_idx = np.arange(y, y + high, dtype=np.intp)
        centres = np.full(high, -1, dtype=np.intp)
        # Priority order: 0 > -1 > +1 > -2 > +2 (reverse overwrite)
        for off in (2, -2, 1, -1, 0):
            cand_c = xs + off
            ok = (cand_c >= 0) & (cand_c < width)
            if ok.any():
                hit = ok.copy()
                hit[ok] = free[rows_idx[ok], cand_c[ok]] > 0
                centres[hit] = cand_c[hit]
        left = np.zeros(high, int)
        right = np.zeros(high, int)
        valid = centres >= 0
        if valid.any() and r_starts.size:
            row_base = rows_idx[valid] * stride
            pos = row_base + centres[valid]
            ri = np.searchsorted(r_starts, pos, side='right') - 1
            firsts = r_starts[ri] - row_base
            lasts = r_ends[ri] - row_base
            left[valid] = xs[valid] - firsts + 1
            right[valid] = lasts - xs[valid] + 1
        runs = left + right - 1
        seen = runs[runs > 0]
        own = float(np.median(seen)) if len(seen) else float(np.median(row_counts))
        slim = own <= SLIM * space
        strokes.append({'x': float(np.median(xs)), 'y0': int(y), 'y1': int(y + high - 1), 'width': own, 'slim': bool(slim),
                        'xs': xs, 'left': left, 'right': right, 'runs': runs})
    if STEM_USUAL:
        # The page shows how wide its stems are: the long strokes. A short stroke that is much wider is no stem; it
        # is the ink of two slanted heads, one over the other.
        long = [stroke['width'] for stroke in strokes if stroke['slim'] and stroke['y1'] - stroke['y0'] + 1 >= 2.5 * space]
        thick_fallback = len(long) < 8
        if thick_fallback:
            long = [stroke['width'] for stroke in strokes
                    if stroke['width'] <= 0.85 * space and stroke['y1'] - stroke['y0'] + 1 >= 2.5 * space]
        if len(long) >= 8:
            usual = float(np.median(long))
            if thick_fallback and usual >= 0.30 * space:
                slim_lim = max(SLIM * space, min(0.85 * space, 2.2 * usual + 1))
                for stroke in strokes:
                    stroke['slim'] = bool(stroke['width'] <= slim_lim)
            limit_usual = max(0.28 * space, STEM_USUAL[1] * usual + 1)
            for stroke in strokes:
                if stroke['slim'] and stroke['y1'] - stroke['y0'] + 1 < STEM_USUAL[0] * space \
                        and stroke['width'] > limit_usual:
                    stroke['slim'] = False
            if STEM_OWN:
                thin = 1.6 * usual + 2
                for stroke in strokes:
                    seen = stroke['runs'][stroke['runs'] > 0]
                    if stroke['slim'] and stroke['width'] > limit_usual and len(seen) \
                            and (seen <= thin).mean() >= STEM_OWN:
                        stroke['width'] = float(np.median(seen[seen <= thin]))
                    elif STEM_BESIDE and stroke['slim'] and stroke['width'] > limit_usual and len(seen):
                        own = stem_beside(stroke, thin, space, holes)
                        if own is not None and own['end'] >= STEM_BESIDE[0] and own['inner'] <= STEM_BESIDE[1] \
                                and own['beside'] >= STEM_BESIDE[2] and stroke['y1'] - stroke['y0'] + 1 <= STEM_BESIDE[3] * space:
                            # The heads are the wide rows at the far end, up to the closed paper of the flag that is
                            # drawn back to them: the flag stays with the stem, as before.
                            stroke['keep'] = (own['heads'], 1.6 * stroke['width'] + 2)
                            stroke['width'] = own['width']
    for stroke in strokes:
        runs, xs, left, right, y = stroke.pop('runs'), stroke['xs'], stroke['left'], stroke['right'], stroke['y0']
        keep = stroke.pop('keep', None)
        if stroke['slim']:
            limit = 1.6 * stroke['width'] + 2
            for step in range(len(runs)):
                if 0 < runs[step] <= (keep[1] if keep is not None and not keep[0][step] else limit):
                    stems[y + step, xs[step] - left[step] + 1:xs[step] + right[step]] = 1
                elif runs[step] == 0:
                    stems[y + step, max(0, xs[step] - 1):xs[step] + 2] |= joined[y + step, max(0, xs[step] - 1):xs[step] + 2]
    return strokes, stems & free


def stem_beside(stroke: dict, thin: float, space: float, holes: np.ndarray | None = None) -> dict | None:
    """The measures of STEM_BESIDE for a stroke whose 'runs' are still in it: the longest run of thin rows at one of
    its ends ('end', in staff spaces; gaps at the very end are left out), the thin rows elsewhere ('inner'), how far the
    middle of its wide rows stands from the column of that run ('beside'), the run's own width ('width') and the rows
    of its heads ('heads', by row of the stroke: from the other end up to the first row whose ink holds closed paper)."""
    runs, xs = stroke['runs'], stroke['xs']
    rows = np.flatnonzero(runs > 0)
    if not len(rows):
        return None
    is_thin = (runs > 0) & (runs <= thin)
    best = None
    for order in (rows, rows[::-1]):
        count = 0
        for row in order:
            if not is_thin[row]:
                break
            count += 1
        if count and (best is None or count > len(best)):
            best = order[:count]
    if best is None:
        return None
    wide = (runs > thin)
    if not wide.any():
        return None
    heads = np.zeros(len(runs), bool)
    order = range(len(runs)) if best[0] > rows[0] else range(len(runs) - 1, -1, -1)
    left, right, y = stroke['left'], stroke['right'], stroke['y0']
    for row in order:
        if row in best:
            break
        if holes is not None and runs[row] > 0 and holes[y + row, xs[row] - left[row] + 1:xs[row] + right[row]].any():
            break
        heads[row] = True
    return {'end': len(best) / space, 'inner': (is_thin.sum() - len(best)) / space,
            'beside': abs(float(np.median(xs[wide])) - float(np.median(xs[best]))) / space,
            'width': float(np.median(runs[best])), 'heads': heads}


COLOURS = {            # BGR
    'lines': (205, 205, 205),
    'rest': (130, 130, 130),
    'stems': (230, 120, 0),
    'thick': (0, 0, 0),
    'holes': (0, 160, 255),
}


def picture(layers: dict) -> np.ndarray:
    """The layers as one colour picture: staff lines light grey, upright strokes blue, thick marks black, the filled
    inside of hollow heads orange, and all other ink dark grey."""
    height, width = layers['ink'].shape
    out = np.full((height, width, 3), 255, np.uint8)
    out[layers['lines'] > 0] = COLOURS['lines']
    out[layers['marks'] > 0] = COLOURS['rest']
    out[layers['stems'] > 0] = COLOURS['stems']
    out[layers['thick'] > 0] = COLOURS['thick']
    out[(layers['holes'] > 0) & (layers['lines'] == 0)] = COLOURS['holes']
    return out
