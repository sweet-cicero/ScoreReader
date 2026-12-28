"""Reads the ison of a chant page of a scan: the drone that a second group holds under the melody. No model is used.

A chant page draws one staff for the melody. The ison is not drawn as a line of notes: a capital letter over the
staff names its note where it begins or moves ("E", "D"), and "Un." stands where the ison sings in unison with the
melody. The letter is read by its shape, with rules for the seven letters A to G only:

- a stem at the left over the whole height: B, D, E, F; no such stem: A, C, G;
- closed-in paper: two pieces for B, one large piece for D, one small piece in the upper half for A;
- the arms of E and F reach to the right at the top (and E at the bottom too), and the right side is open between;
- C and G are round at the left and open at the right; G has a spur at the right in its lower half.

A mark is a letter that stands alone: a letter inside a line of words (a title, the words of the line above) is
none. Anything that fits no letter is left out, so a slur, an accent or a pencil mark makes no ison.
"""
from __future__ import annotations

from fractions import Fraction

import cv2
import numpy as np

from .music import MIDDLE, STEPS, _opposite_stems

DRONE = True
OVER = (7.0, 0.2, 2.2)  # a letter stands at most this many staff spaces over the top line of its staff; its foot at most
                        # this many under the line, and at most this many over it (0: no limit): a section letter
                        # ("B") stands 3 spaces over the staff, a mark at most 1.5
HIGH = (0.9, 2.1)       # a capital letter is from this to this many staff spaces high
WIDE = (0.45, 1.9)      # and from this to this share of its height wide
WORD = 0.5              # pieces at most this many staff spaces apart are one word
ALONE = 2.5             # a mark stands alone: no word that is no mark within this many staff spaces of it
HEAVY = (0.6, 0.75)     # a heavy D: the paper it closes in lies this far to the right, its stem is this share of the height
ROW = (15.0, 2)         # or in a row of words: this many words that are no marks on its line within this many staff spaces
FLAT = 0.4              # a piece under this many staff spaces high is no letter: a line after the mark, a hyphen
BREVE = (3.5, 1.0, 1.0, 0.12, 0.9, 2.4, 1.05, 2.0, 0.4)
#                       a print can set the ison's note under its letter as a breve |o|, a hollow head between two short
#                       bars, and that breve is no note of the melody (the ison is read from the letter): a hollow head at
#                       most the first number of staff spaces before a letter and the second after it, at most the third
#                       number of places from the letter's note, with a bar at each side of its inside. A bar is the
#                       column from the fourth to the fifth number of staff spaces outside the inside whose ink through
#                       the middle row of the inside goes furthest up and down, of the columns whose ink there is at most
#                       the sixth number long: it is from the seventh to the eighth number long and goes on past that
#                       row by the ninth number up and down. A half note has its stem at one side, and the stem goes one
#                       way. (None: off) A print can set the breve close under the staff with the bottom line through
#                       its top, and its bars are then 1.09 staff spaces long and go on 0.42 over the middle of the inside
#                       (pascha-hypakoe pg0536). Of the 28 hollow heads that this test is asked about on LitChoir's chant
#                       pages, the other breves have bars of 1.2 staff spaces and 0.48 or more, and the bar of a head that
#                       fails at one side only is at most 0.82 and 0.34 there: the limits of 1.15 and 0.45 are 1.05 and
#                       0.4, and take that one breve more.


LINE_FOOT = True        # a heavy letter that sits on the staff's top line keeps the line's ink under it (the layer without
#                       the lines leaves a line where other ink touches it), and the letter is taller and joined to that
#                       ink: where no letter is named, the piece is named again without the rows from the line's top edge
#                       on, when it ends in the line's rows (pascha-hypakoe--s2, a heavy print. False: off)
LINE_FOOT_SEEN = None   # census
HEAVY_SLIT = 0.015      # a heavy D whose bowl the ink nearly closed: where the paper it closes in lies far to the right and
#                       an upright stroke stands left of it (HEAVY), a slit of this share of the box is enough for the D test
#                       (a stem at the left or 0.03 of the box otherwise). Of every word over the one-staff pages of
#                       LitChoir and the fresh set, the widened test lets in two pieces with a slit from this share to 0.03:
#                       the D of pascha-hypakoe--s2 pg0537 (0.021) and a slur that is too wide for a letter. (0: off)
ROUND_FOOT = 0.2        # an E of a heavy face whose lower left corner is round: the foot may begin this share of the width
#                       in where the top left corner is square (0.1 or less, as both corners otherwise), the stem and the
#                       three arms as an E has them. A C and a G are round at both corners. The census of those words: one
#                       E, at 0.13 (pascha-hypakoe--s2 pg0537); no other piece passes up to 0.25. (0: off)
FLAT_HEAD = True        # the letter of a word is its first piece that is not flat: a piece of the top line that a fermata
#                       under the line keeps in the layer without the lines stood first in the word of the hymn's last
#                       letter (pascha-hypakoe--s2 pg0537); the census of those words: that one word. (False: off)

BREVE_BARE = (2, 0.3, 0.7, 2.8, 1.4, 0.3)
#                       on a page that names the ison by letters (the first number of letters or more) a breve is the ison
#                       written out once more, also where no letter stands over it (a print restates the ison at the start
#                       of a staff): a hollow head without a stem, with an upright stroke of its own at each side. Outward
#                       from the inside along its middle row there is, after the rim, a column of paper (ink through the
#                       row at most the sixth number of staff spaces long: paper, or the ledger line alone), and then, at
#                       most the fifth number from the inside, a column whose ink through the row goes on past the row by
#                       the second number up and down and is from the third to the fourth number long. A whole note of the
#                       melody has no such strokes (none of 49 on the chant pages; all 62 heads with them are breves). A
#                       hollow head with such strokes whose stem carries a filled head is the breve under the melody's
#                       note: the notes of a chord are of one kind. On a page without letters the breves are the ison's
#                       only notes, and they stay. (None: off)

BREVE_TAIL = 0.5        # the stem of the melody's note over a breve can end in the breve's bar, and the breve's oval at
#                       the one side of that stem was counted as its flag or beam: a stem that ends in the box of a breve
#                       that was taken (this many staff spaces around it) has no flag or beam there. (A census of the
#                       breves that are taken on LitChoir's chant pages: one such stem, the B4 over pascha-hypakoe's
#                       breve on pg0536, a quarter note read as an eighth. None: off) The heavy scan of that hymn
#                       (pg0537) joins the bar to the breve's rim, and the stem stands 0.42 staff spaces past the box of
#                       the head: of the stems with a tail within 1.5 staff spaces of a breve that was taken, on every
#                       page that names the ison by letters, the three true ones stand at 0.14, 0.19 and 0.42, and no
#                       other (0.3 before).
BREVE_FILLED = True     # a heavy scan fills the inside of a breve, and the head is read as a filled one: a head that is no
#                       hollow head is a breve too where the layer of the insides holds paper in its box and the bars (or
#                       the strokes of a breve under no letter) stand at both sides of that paper. On every page that names
#                       the ison by letters (16 of LitChoir, 2 of the fresh set) it takes two heads, both breves of the
#                       heavy scan pascha-hypakoe--s2 (pg0537), each read as a note that is not there. (False: off)
BREVE_SEEN = None       # census
BREVE_START = True      # the breve that restates the ison at the start of a staff, under no letter, is a witness of the
#                       note that the ison holds there. Where the last letter before it names another note, a letter was
#                       missed (a heavy letter whose arms the ink joined), and the ison sings the breve's note from the
#                       start of that staff. A census of every breve that is taken on LitChoir's chant pages (36 on 199
#                       pages) found 9 such breves at the start of a staff with no letter at them: at 8 the ison holds the
#                       breve's note there, and at one (pascha-hypakoe--s2, pg0537) the E over the end of the staff before
#                       is not named. A breve at the start of the page's first staff, before any letter, is left as it
#                       was: the census found none. (False: off)


def _holes(piece: np.ndarray) -> list[tuple[float, float, float]]:
    """The pieces of paper that the ink of a letter closes in: (share of the box, middle row, middle column), both
    middles as shares of the height and the width."""
    high, wide = piece.shape
    paper = np.pad(~piece, 1, constant_values=True).astype(np.uint8)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(paper, connectivity=4)
    outside = labels[0, 0]
    out = []
    for label in range(1, count):
        if label == outside or stats[label][4] < max(3, 0.01 * high * wide):
            continue
        out.append((stats[label][4] / (high * wide), (centres[label][1] - 1) / high, (centres[label][0] - 1) / wide))
    return out


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """The runs of ink in one row: (first column, last column) each."""
    columns = np.flatnonzero(row)
    if len(columns) == 0:
        return []
    cuts = np.flatnonzero(np.diff(columns) > 1)
    firsts = [columns[0]] + [columns[cut + 1] for cut in cuts]
    lasts = [columns[cut] for cut in cuts] + [columns[-1]]
    return list(zip(firsts, lasts))


def name_letter(piece: np.ndarray) -> str | None:
    """The capital letter A to G that a piece of ink is, or 'U' (the first letter of "Un."), or None."""
    got = _name_letter_upright(piece)
    if got is not None:
        return got
    p = piece.astype(bool)
    rows, cols = np.flatnonzero(p.any(axis=1)), np.flatnonzero(p.any(axis=0))
    if len(rows) == 0:
        return None
    p = p[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = p.shape
    if h < 8 or w < 5:
        return None
    # Italic / forward- or backward-slanted capital ison letters (e.g. italic E, D, handwritten F).
    for sh in (0.18, 0.28, -0.18, -0.26):
        pad = int(np.ceil(abs(sh) * h)) + 2
        deskewed = np.zeros((h, w + pad), dtype=bool)
        for y in range(h):
            dx = int(round(sh * y)) if sh > 0 else int(round((-sh) * (h - 1 - y)))
            deskewed[y, dx:dx + w] = p[y]
        got = _name_letter_upright(deskewed)
        if got is not None:
            return got
    return None


def _name_letter_upright(piece: np.ndarray) -> str | None:
    """The upright capital letter A to G that a piece of ink is, or 'U' (the first letter of "Un."), or None."""
    piece = piece.astype(bool)
    rows, columns = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
    if len(rows) == 0:
        return None
    piece = piece[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    high, wide = piece.shape
    if high < 8 or wide < 5:
        return None
    holes = sorted(_holes(piece), reverse=True)
    left = np.array([np.flatnonzero(row)[0] if row.any() else wide for row in piece]) / wide
    right = np.array([(np.flatnonzero(row)[-1] + 1) if row.any() else 0 for row in piece]) / wide
    count = np.array([len(_runs(row)) for row in piece])

    def band(values: np.ndarray, first: float, last: float) -> np.ndarray:
        return values[int(first * high):max(int(first * high) + 1, int(np.ceil(last * high)))]

    def crossings(share: float) -> list[tuple[float, float]]:
        """The runs of ink in the column at this share of the width: (first row, last row) as shares of the height."""
        return [(first / high, (last + 1) / high) for first, last in _runs(piece[:, min(wide - 1, int(share * wide))])]

    arms = [crossings(share) for share in (0.6, 0.7, 0.8)]
    top, bottom = band(right, 0.0, 0.2).max(), band(right, 0.8, 1.0).max()
    # A stem at the left: the left columns are ink from top to bottom, and no row begins far from the left edge.
    stem = piece[:, :max(2, int(0.4 * wide))].sum(axis=0).max() >= 0.8 * high and (left <= 0.3).mean() >= 0.9
    # Corners at the left (the ends of a stem, or its serifs), as against the round left side of C, G and O.
    corners = band(left, 0.0, 0.1).min() <= 0.1 and band(left, 0.9, 1.0).min() <= 0.1
    if len(holes) >= 2 and holes[1][0] >= 0.03 and abs(holes[0][1] - holes[1][1]) >= 0.25:
        return 'B' if stem and corners else None
    def upright() -> bool:
        """An upright stroke left of the closed-in paper (HEAVY)."""
        return max((last - first + 1 for column in range(int(holes[0][2] * wide)) for first, last in _runs(piece[:, column])),
                   default=0) >= HEAVY[1] * high

    mid_lo, mid_hi = int(0.35 * wide), max(int(0.35 * wide) + 1, int(0.65 * wide))
    gap_lo, gap_hi = int(0.38 * wide), max(int(0.38 * wide) + 1, int(0.62 * wide))
    open_bottom = band(count, 0.78, 1.0).max() >= 2 and not band(piece, 0.78, 1.0)[:, gap_lo:gap_hi].any(axis=0).all()
    if not open_bottom and len(holes) == 1 and 0.3 <= holes[0][1] <= 0.7 and holes[0][2] >= 0.35 and band(right, 0.25, 0.75).min() >= 0.8 \
            and (stem or holes[0][0] >= 0.03
                 or (HEAVY_SLIT and holes[0][0] >= HEAVY_SLIT and holes[0][2] >= HEAVY[0] and upright())):
        # D: the bowl closes the right side from top to bottom, and its right corners are round. At the left it has
        # corners; or, in a heavy face with long serifs, the stem stands upright left of the closed-in paper, which
        # the serifs push to the right.
        if (corners or (holes[0][2] >= HEAVY[0] and upright())) \
                and min(band(right, 0.0, 0.06).max(), band(right, 0.94, 1.0).max()) <= 0.92:
            return 'D'
    if len(holes) == 1 and holes[0][0] <= 0.2 and 0.3 <= holes[0][2] <= 0.7 and holes[0][1] <= 0.75:
        # A: a point at the top (or flat handwritten bridge top), two feet at the bottom with open space between them.
        peak = band(right, 0.0, 0.15).max() - band(left, 0.0, 0.15).min()
        if not stem and peak <= 0.6 and band(count, 0.8, 1.0).max() >= 2 and band(left, 0.0, 0.15).min() >= 0.2 \
                and band(piece, 0.80, 1.0)[:, mid_lo:mid_hi].mean() <= 0.25:
            return 'A'
        if 0.015 <= holes[0][0] <= 0.20 and 0.35 <= holes[0][2] <= 0.65 and holes[0][1] <= 0.45 \
                and 0.45 <= wide / high <= 0.90 and band(count, 0.75, 1.0).max() >= 2 \
                and band(piece, 0.75, 1.0)[:, mid_lo:mid_hi].mean() <= 0.15:
            return 'A'
        return None
    if holes:
        return None
    # U: two strokes side by side from the top over more than half of the height, one bowl at the bottom.
    # Require the top edge to stay open (two strokes, not a hairline-cracked D) and avoid ultra-flat G marks.
    upper = band(count, 0.05, 0.6) == 2
    if wide <= 1.55 * high and upper.mean() >= 0.85 and band(count, 0.0, 0.06).min() >= 2 \
            and np.median(band(left, 0.05, 0.6)) <= 0.3 and np.median(band(right, 0.05, 0.6)) >= 0.7 \
            and any(len(runs) == 1 and runs[0][1] - runs[0][0] + 1 >= 0.3 * wide for runs in (_runs(row) for row in band(piece, 0.8, 1.0))):
        return 'U'
    if stem and corners:
        # E: three arms cross a column in the right half, the first at the top and the last at the bottom.
        if top >= 0.8 and bottom >= 0.7 and any(len(runs) == 3 and runs[0][0] <= 0.12 and runs[-1][1] >= 0.88 for runs in arms):
            return 'E'
        # F: two arms, both in the upper part; under them the stem alone, with its foot.
        if top >= 0.8 and band(right, 0.72, 1.0).max() <= 0.75 \
                and any(len(runs) == 2 and runs[0][0] <= 0.12 and runs[-1][1] <= 0.7 for runs in arms):
            return 'F'
        return None
    if ROUND_FOOT and stem and band(left, 0.0, 0.1).min() <= 0.1 and band(left, 0.9, 1.0).min() <= ROUND_FOOT \
            and top >= 0.8 and bottom >= 0.7 and any(len(runs) == 3 and runs[0][0] <= 0.12 and runs[-1][1] >= 0.88 for runs in arms):
        return 'E'      # an E whose foot the heavy face rounds (ROUND_FOOT)
    # C and G: round at the left (the top and bottom rows begin further right than the middle), ink at the top and
    # at the bottom, open at the right over the middle.
    round_left = band(left, 0.3, 0.7).max() <= 0.2 and min(band(left, 0.0, 0.08).min(), band(left, 0.92, 1.0).min()) >= 0.12
    if round_left and top >= 0.75 and bottom >= 0.75 and wide >= 0.6 * high and band(right, 0.25, 0.45).min() <= 0.55:
        lower = band(right, 0.62, 0.8)
        if lower.min() >= 0.8 and band(count, 0.62, 0.8).max() >= 2:
            return 'G'
        if band(right, 0.4, 0.6).max() <= 0.55 and band(count, 0.4, 0.6).max() == 1:
            return 'C'
    # Handwritten capital ison letters (G with protruding mid-crossbar, F with centered stem, C with sweeping base):
    # only checked when strict printed rules above return None.
    ur_min = band(right, 0.18, 0.42).min()
    mr_max = band(right, 0.42, 0.72).max()
    col_means = piece.mean(axis=0)
    col_peak_val = float(col_means.max())
    col_peak_pos = float(np.argmax(col_means)) / wide
    if 0.75 * high <= wide <= 1.65 * high and band(left, 0.25, 0.75).max() <= 0.25:
        if 0.45 <= top <= 0.78 and ur_min <= 0.30 and mr_max >= 0.92 and bottom >= 0.65 \
                and band(count, 0.35, 0.75).max() >= 2:
            return 'G'
    if 0.70 * high <= wide <= 1.45 * high and col_peak_val >= 0.86 and 0.25 <= col_peak_pos <= 0.55:
        if top >= 0.90 and 0.35 <= ur_min <= 0.62 and mr_max >= 0.78 and mr_max - ur_min >= 0.30 and bottom <= 0.72 and mr_max - bottom >= 0.20:
            return 'F'
    if 0.70 * high <= wide <= 1.30 * high and col_peak_val < 0.80 and band(left, 0.25, 0.75).max() <= 0.28:
        if 0.35 <= top <= 0.62 and band(right, 0.20, 0.68).max() <= 0.62 and bottom >= 0.92:
            return 'C'
    return None


def _line_foot(labels: np.ndarray, head: dict, first: int, staff: dict, space: float) -> str | None:
    """The letter that a piece names without the rows of the staff's top line, where the piece ends in those rows: a
    letter that sits on the line (LINE_FOOT)."""
    row, half = staff['rows'][0], staff['thick'] / 2
    edge = int(np.floor(row - half)) - first
    if not edge - 1 <= head['y1'] <= row + half + 1 - first or edge <= head['y0']:
        return None
    piece = labels[head['y0']:edge, head['x0']:head['x1'] + 1] == head['label']
    rows, columns = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
    if len(rows) == 0:
        return None
    high, wide = rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1
    if not (HIGH[0] * space <= high <= HIGH[1] * space and WIDE[0] * high <= wide <= WIDE[1] * high):
        return None
    letter = name_letter(piece)
    if LINE_FOOT_SEEN is not None and letter is not None:
        LINE_FOOT_SEEN.append({'x': head['x0'], 'y': head['y0'] + first, 'letter': letter})
    return letter


def _stem_foot(labels: np.ndarray, label: int, x: int, y: int, wide: int, high: int,
               space: float) -> tuple[int, str] | None:
    """Trims a thin vertical upward note stem joined to the bottom of a handwritten drone letter (e.g. 'A' on A4)."""
    if not (HIGH[0] * space <= high <= 3.6 * space and wide <= WIDE[1] * HIGH[1] * space):
        return None
    piece = labels[y:y + high, x:x + wide] == label
    max_stem_w = min(0.42 * wide, 0.45 * space)
    cut = high
    while cut > 0:
        runs = _runs(piece[cut - 1])
        if len(runs) == 1 and (runs[0][1] - runs[0][0] + 1) <= max_stem_w:
            cut -= 1
        else:
            break
    if high - cut < max(3, int(round(0.35 * space))) or cut < int(round(HIGH[0] * space)):
        return None
    cands = []
    for c_try in (cut, min(high, cut + 1), min(high, cut + 2), min(high, cut + 3)):
        top_piece = piece[:c_try]
        rows = np.flatnonzero(top_piece.any(axis=1))
        cols = np.flatnonzero(top_piece.any(axis=0))
        if len(rows) == 0 or len(cols) == 0:
            continue
        th = int(rows[-1] - rows[0] + 1)
        tw = int(cols[-1] - cols[0] + 1)
        if not (HIGH[0] * space <= th <= HIGH[1] * space and WIDE[0] * th <= tw <= WIDE[1] * th):
            continue
        sub = top_piece[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        got = _name_letter_upright(sub)
        if got is not None and got != 'U':
            return int(rows[-1] + 1), got
        cands.append((int(rows[-1] + 1), sub))
    for end_row, sub in cands:
        got = name_letter(sub)
        if got is not None and got != 'U':
            return end_row, got
    return None


def letter_marks(layers: dict, index: int, clef: str, after: float = 0.0, trace: list | None = None) -> list[dict]:
    """The ison marks over staff `index`: events as music.staff_columns() gives them ({'x', 'place', 'voice', 'head',
    'length', 'stem_x'}, and 'unison' for "Un."), from the left. Only marks right of the column `after` count (the
    clef stands before it). `trace` collects every word that was looked at, for checks."""
    if not DRONE:
        return []
    staff, space = layers['staves'][index], layers['space']
    top = int(round(staff['rows'][0]))
    first = max(0, int(top - OVER[0] * space))
    last = int(top + OVER[1] * space)
    ink = layers['bare'][first:last + 1].astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    pieces = []
    for label in range(1, count):
        x, y, wide, high, _ = (int(value) for value in stats[label])
        if not max(staff['x0'] - space, after) <= x <= staff['x1'] or max(high, wide) < 0.25 * space or y == 0:
            continue      # a piece that the band cuts at its top belongs to the line above
        stem_letter = None
        if y + high >= ink.shape[0] or high > HIGH[1] * space:
            if not layers.get('crisp_page', False):
                sf = _stem_foot(labels, label, x, y, wide, high, space)
                if sf is not None:
                    high, stem_letter = sf
                elif y + high >= ink.shape[0]:
                    continue
            elif y + high >= ink.shape[0]:
                continue
        if high > HIGH[1] * space or wide > WIDE[1] * HIGH[1] * space:
            continue      # a slur, a pencil stroke
        if any(band['top'] <= y + first + high / 2 <= band['bottom'] and band['x0'] <= x <= band['x1']
               for band in layers.get('words') or []):
            continue      # the words of the line above
        pieces.append({'x0': x, 'x1': x + wide - 1, 'y0': y, 'y1': y + high - 1, 'label': label, 'stem_letter': stem_letter})
    pieces.sort(key=lambda piece: piece['x0'])
    words: list[list[dict]] = []
    for piece in pieces:
        def _v_need(w_list: list[dict]) -> float:
            if piece.get('stem_letter') or any(o.get('stem_letter') for o in w_list):
                return 0.35 * space
            return -0.3 * space
        near = [word for word in words if piece['x0'] - max(other['x1'] for other in word) <= WORD * space
                and min(piece['y1'], max(other['y1'] for other in word)) - max(piece['y0'], min(other['y0'] for other in word)) >= _v_need(word)]
        if near:
            near[-1].append(piece)
        else:
            words.append([piece])
    named = []
    for word in words:
        head = next((piece for piece in word if piece['y1'] - piece['y0'] + 1 >= FLAT * space), word[0]) if FLAT_HEAD else word[0]
        high, wide = head['y1'] - head['y0'] + 1, head['x1'] - head['x0'] + 1
        letter = head.get('stem_letter')
        if letter is None and HIGH[0] * space <= high <= HIGH[1] * space and WIDE[0] * high <= wide <= WIDE[1] * high:
            letter = name_letter(labels[head['y0']:head['y1'] + 1, head['x0']:head['x1'] + 1] == head['label'])
        if LINE_FOOT and letter is None:
            letter = _line_foot(labels, head, first, staff, space)
        rest = [piece for piece in word if piece is not head and piece['y1'] - piece['y0'] + 1 >= FLAT * space]
        if letter == 'U':
            # "Un.": the n is lower than the U and stands on its line; after it only the full stop, or a stroke that
            # a pencil joined to it, in the lower half.
            mark = 'Un.' if rest and FLAT * space <= rest[0]['y1'] - rest[0]['y0'] + 1 <= 0.85 * high \
                and abs(rest[0]['y1'] - head['y1']) <= 0.3 * space \
                and all(piece['y0'] >= head['y0'] + 0.4 * high for piece in rest[1:]) and len(rest) <= 2 else None
        else:
            mark = letter if letter and not rest else None
        if mark and OVER[2] and top - (head['y1'] + first) > OVER[2] * space:
            mark = None       # a section letter, far over the staff
        if trace is not None:
            trace.append((head['x0'], head['y0'] + first, wide, high, letter, mark, len(word)))
        named.append({'x0': word[0]['x0'], 'x1': max(piece['x1'] for piece in word), 'y0': min(piece['y0'] for piece in word),
                      'y1': max(piece['y1'] for piece in word), 'mark': mark, 'letter': head})
    out = []
    for word in named:
        if word['mark'] is None:
            continue
        # A mark stands alone: a letter in a row of words is a word (ignore wide flat slurs/ties).
        beside = [max(other['x0'] - word['x1'], word['x0'] - other['x1']) for other in named
                  if other is not word and other['mark'] is None and other['y1'] - other['y0'] + 1 >= 0.6 * space
                  and (other['x1'] - other['x0'] + 1) <= 2.8 * (other['y1'] - other['y0'] + 1)
                  and min(word['y1'], other['y1']) - max(word['y0'], other['y0']) >= 0.3 * space]
        if any(far <= ALONE * space for far in beside) or sum(far <= ROW[0] * space for far in beside) >= ROW[1]:
            continue
        letter = word['letter']
        x = (letter['x0'] + letter['x1']) / 2
        box = {'x0': letter['x0'], 'x1': letter['x1'], 'y0': letter['y0'] + first, 'y1': letter['y1'] + first, 'cx': x,
               'cy': (letter['y0'] + letter['y1']) / 2 + first, 'hollow': True, 'stems': [], 'tails': {}, 'staff': index,
               'letter': word['mark']}
        if word['mark'] == 'Un.':
            out.append({'x': x, 'place': 0, 'voice': 1, 'head': dict(box, place=0), 'length': Fraction(4), 'stem_x': None,
                        'unison': True})
            continue
        octave = 4 if clef == 'G' else 3
        place = 7 * octave + STEPS.index(word['mark']) - MIDDLE[clef]
        out.append({'x': x, 'place': place, 'voice': 1, 'head': dict(box, place=place), 'length': Fraction(4), 'stem_x': None})
    return out


def without_letter_heads(heads, letters):
    """Keep repeated handwritten ison letters out of the notes above the staff."""
    matches = []
    for note in heads:
        if (not note.get('from_handdet') or not note['hollow'] or note['stems'] or note.get('ledgers')
                or note['place'] < 7 or note.get('dot') or note.get('sign') is not None
                or note.get('accidental')):
            continue
        for mark in letters.get(note['staff'], ()):
            glyph = mark.get('head', {})
            if (glyph.get('letter') == 'D' and glyph['x0'] <= note['x0'] < note['x1'] <= glyph['x1']
                    and glyph['y0'] <= note['y0'] < note['y1'] <= glyph['y1']):
                matches.append(note)
                break
    if len({h['staff'] for h in matches}) < 2:
        return heads
    rejected = set(map(id, matches))
    return [h for h in heads if id(h) not in rejected]


def restore_opening_letters(layers, letters, clefs):
    """Check for a repeated ison letter that a text row hides above a staff."""
    space = layers['space']
    staves = layers['staves']

    def glyph(head):
        ink = layers['bare'][head['y0']:head['y1'] + 1, head['x0']:head['x1'] + 1]
        return cv2.resize(ink * 255, (24, 24), interpolation=cv2.INTER_AREA)

    for i, staff in enumerate(staves[:-1]):
        if letters[i] or not letters[i + 1] or clefs[i] != clefs[i + 1]:
            continue
        reference = letters[i + 1][0]['head']
        if (not reference.get('letter') or reference['letter'] not in STEPS
                or reference['cx'] - staves[i + 1]['x0'] > 10 * space):
            continue
        top = staff['rows'][0]
        if not any(0 < top - band['bottom'] < 2 * space for band in layers.get('words') or ()):
            continue
        # Ignore the text mask only for the comparison with the next staff.
        candidates = letter_marks(dict(layers, words=[]), i, clefs[i])
        if not candidates:
            continue
        head = candidates[0]['head']
        if (head['letter'] != reference['letter'] or head['cx'] - staff['x0'] > 10 * space
                or abs(head['cx'] - reference['cx']) > space
                or abs(top - head['cy'] - (staves[i + 1]['rows'][0] - reference['cy'])) > 0.5 * space
                or not any(b['top'] <= head['cy'] <= b['bottom'] for b in layers.get('words') or ())):
            continue
        if cv2.matchTemplate(glyph(reference), glyph(head), cv2.TM_CCORR_NORMED)[0, 0] >= 0.90:
            letters[i].append(candidates[0])


def _bar(layers: dict, edge: int, step: int, row: float) -> bool:
    """Whether an outward-separated bar of a breve stands beside the inside edge through `row` (see BREVE)."""
    space, ink = layers['space'], layers['bare']
    best = None
    near = int(0.25 * space)
    y = int(round(row))
    x_min = int(BREVE[3] * space)
    x_max = int(BREVE[4] * space)
    seen_sep = False
    seen_rim = False
    min_over = float('inf')
    min_h = float('inf')
    for distance in range(1, x_max + 1):
        x = edge + step * distance
        if not 0 <= x < ink.shape[1]:
            break
        column = ink[:, x] > 0
        found = next((yy for d in range(near + 1) for yy in (y - d, y + d) if 0 <= yy < len(column) and column[yy]), None)
        if found is None:
            seen_sep = True
            min_over = min(min_over, 0.0)
            min_h = min(min_h, 0.0)
            continue
        top = bottom = found
        while top - 1 >= 0 and (column[top - 1] or (top - 2 >= 0 and column[top - 2])):
            top -= 1
        while bottom + 1 < len(column) and (column[bottom + 1] or (bottom + 2 < len(column) and column[bottom + 2])):
            bottom += 1
        height = bottom - top + 1
        over = min(row - top, bottom - row)
        if seen_rim and (height <= 0.55 * space or over <= 0.15 * space):
            seen_sep = True
        if height >= 0.55 * space:
            seen_rim = True
        separated = seen_sep or (
            seen_rim and over >= min_over + 0.18 * space and height >= min_h + 0.30 * space
        )
        if seen_rim:
            min_over = min(min_over, over)
            min_h = min(min_h, height)
        if height > BREVE[5] * space:
            continue
        if distance >= x_min and separated:
            if best is None or over > best[0]:
                best = (over, height)
    return best is not None and BREVE[6] * space <= best[1] <= BREVE[7] * space and best[0] >= BREVE[8] * space


def is_breve(layers: dict, head: dict) -> bool:
    """Whether a hollow head is a breve: a bar at each side of its inside (see BREVE)."""
    box = (slice(head['y0'], head['y1'] + 1), slice(head['x0'], head['x1'] + 1))
    inside = (layers['holes'][box] > 0).astype(np.uint8)
    count, _, stats, centres = cv2.connectedComponentsWithStats(inside, connectivity=8)
    if count < 2:
        return False
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    left = head['x0'] + int(stats[big, cv2.CC_STAT_LEFT])
    right = left + int(stats[big, cv2.CC_STAT_WIDTH]) - 1
    row = head['y0'] + float(centres[big][1])
    return _bar(layers, left, -1, row) and _bar(layers, right, 1, row)


def _stroke(layers: dict, edge: int, step: int, row: float,
            over_f: float | None = None, least_f: float | None = None,
            far_f: float | None = None, thin_f: float | None = None) -> bool:
    """Whether an upright stroke of its own stands beside the inside of a hollow head, outward (step -1 or 1) from the
    edge of the inside (see BREVE_BARE)."""
    space, ink = layers['space'], layers['bare']
    _, over, least, most, far, thin = BREVE_BARE
    if over_f is not None:
        over = over_f
    if least_f is not None:
        least = least_f
    if far_f is not None:
        far = far_f
    if thin_f is not None:
        thin = thin_f
    near, y = int(0.25 * space), int(round(row))
    gap, best = False, None
    for distance in range(1, int(far * space) + 1):
        x = edge + step * distance
        if not 0 <= x < ink.shape[1]:
            break
        column = ink[:, x] > 0
        found = next((yy for d in range(near + 1) for yy in (y - d, y + d) if 0 <= yy < len(column) and column[yy]), None)
        top = bottom = found
        if found is not None:
            while top - 1 >= 0 and (column[top - 1] or (top - 2 >= 0 and column[top - 2])):
                top -= 1
            while bottom + 1 < len(column) and (column[bottom + 1] or (bottom + 2 < len(column) and column[bottom + 2])):
                bottom += 1
        if found is None or bottom - top + 1 <= thin * space:
            if best is not None:
                break
            gap = True
            continue
        if gap and (best is None or min(row - top, bottom - row) > best[0]):
            best = (min(row - top, bottom - row), bottom - top + 1)
    return best is not None and best[0] >= over * space and least * space <= best[1] <= most * space


def is_bare_breve(layers: dict, head: dict, mini: bool = False) -> bool:
    """Whether a hollow head has an upright stroke of its own at each side of its inside (see BREVE_BARE)."""
    box = (slice(head['y0'], head['y1'] + 1), slice(head['x0'], head['x1'] + 1))
    inside = (layers['holes'][box] > 0).astype(np.uint8)
    count, _, stats, centres = cv2.connectedComponentsWithStats(inside, connectivity=8)
    if count < 2:
        return False
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    left = head['x0'] + int(stats[big, cv2.CC_STAT_LEFT])
    right = left + int(stats[big, cv2.CC_STAT_WIDTH]) - 1
    row = head['y0'] + float(centres[big][1])
    if mini:
        return (_stroke(layers, left, -1, row, over_f=0.14, least_f=0.32, far_f=1.55, thin_f=0.25)
                and _stroke(layers, right, 1, row, over_f=0.14, least_f=0.32, far_f=1.55, thin_f=0.25))
    return _stroke(layers, left, -1, row) and _stroke(layers, right, 1, row)


def without_breves(layers: dict, heads: list[dict], letters: dict[int, list[dict]]) -> list[dict]:
    """The heads without the breves that a print sets under the ison's letters (see BREVE) and, on a page that names
    the ison by letters, without the breves that stand under no letter (see BREVE_BARE): the letters of each staff as
    letter_marks() gives them."""
    if not BREVE:
        return heads
    space = layers['space']
    named = BREVE_BARE is not None and sum(len(marks) for marks in letters.values()) >= BREVE_BARE[0]

    def filled_mate(head: dict) -> bool:
        # Each stem of the head is a filled head's: that head hangs on the same stem, or the stem ends at it (the
        # melody's note over the breve with its stem down).
        return all(any(other is not head and not other['hollow'] and other['staff'] == head['staff']
                       and (any(way['direction'] == stem['direction'] and abs(way['x'] - stem['x']) <= 0.2 * space
                                for way in other['stems'])
                            or other['x0'] - 0.2 * space <= stem['x'] <= other['x1'] + 0.2 * space
                            and other['y0'] - 0.5 * space <= stem['end'] <= other['y1'] + 0.5 * space)
                       for other in heads) for stem in head['stems'])

    # On a 1-staff Kazan chant page (letters dict present), detect Kazan |o| drone pages directly even when
    # named=True (e.g. a few 'G'/'C' letters above staves were recognized, while many miniature |o| breves
    # below the staff have broken side brackets or sit far from any letter):
    # - kazan_bare_page (>= 1 confirmed bare |o| breve below staff, low opposing-stem harmony): strip only
    #   confirmed bare |o| breves (is_bare_breve=True) — preserves plain unbracketed whole-note ison cues on
    #   pascha-canon-ode-1/6/7/8 while stripping all |o|/<o> drone breves on pascha-stichera & orthros-doxology.
    # - kazan_heavy_page (>= 3 confirmed bare |o| breves below staff, <= 2 low down-stems): also strip
    #   staff-start, post-clef, and under-melody miniature Kazan drone breves whose side brackets broke.
    has_any_letter = bool(letters) and sum(len(marks) for marks in letters.values()) >= 1
    kazan_bare_page = False
    kazan_heavy_page = False
    above_xs_by_st: dict[int, list[float]] = {}
    if letters and BREVE_BARE is not None:
        n_low_bare = sum(
            1 for h in heads
            if (h['hollow'] or BREVE_FILLED) and float(h.get('place', 0.0)) <= -4.5
            and (not h['stems'] or filled_mate(h)) and is_bare_breve(layers, h)
        )
        n_low_mini = sum(
            1 for h in heads
            if (h['hollow'] or BREVE_FILLED) and float(h.get('place', 0.0)) <= -5.0
            and (not h['stems'] or filled_mate(h)) and is_bare_breve(layers, h, mini=True)
        )
        # Detect handwritten Kazan chant pages with small cursive G/C drone cues above the staff aligned
        # directly over low hollow drone cues (e.g. orthros-doxology-t8--s2), cleanly separated from unlettered
        # 2-part ison scores (pascha-canon-ode-1/6/7/8) which print zero drone letters above staves.
        n_above_cues = 0
        bare_u8 = layers['bare'].astype(np.uint8)
        word_bands_d = layers.get('words') or []
        for st_i in letters:
            st_d = layers['staves'][st_i]
            low_cands = [
                h for h in heads
                if h['staff'] == st_i and (h['hollow'] or BREVE_FILLED) and float(h.get('place', 0.0)) <= -5.0
                and not any(s['direction'] == 'down' and not s.get('lost') and float(s.get('length', 0.0)) > 2.2 * space for s in h['stems'])
            ]
            top_d = int(round(st_d['rows'][0]))
            ay0, ay1 = max(0, int(top_d - 3.2 * space)), max(0, int(top_d - 0.15 * space))
            if ay1 <= ay0 + 3:
                continue
            cnt_a, _, st_a, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(bare_u8[ay0:ay1]), connectivity=8)
            for ka in range(1, cnt_a):
                ax, ay, aw, ah = (int(v) for v in st_a[ka][:4])
                if not (st_d['x0'] <= ax <= st_d['x1'] and 0.45 * space <= ah <= 1.85 * space and 0.45 * space <= aw <= 1.90 * space):
                    continue
                above_sp = (top_d - (ay0 + ay + ah)) / space
                if not (0.35 <= above_sp <= 2.35):
                    continue
                acx = ax + 0.5 * aw
                acy = ay0 + ay + 0.5 * ah
                if any(wb['top'] <= acy <= wb['bottom'] and wb['x0'] <= acx <= wb['x1'] for wb in word_bands_d):
                    continue
                # Must be a horizontally isolated single drone letter (e.g. 'G', 'F', 'D', 'c'), NOT a letter inside a
                # multi-letter header word like 'SING THREE TIMES'.
                ry0_iso = max(ay0, ay0 + ay - int(round(0.2 * space)))
                ry1_iso = min(ay1, ay0 + ay + ah + int(round(0.2 * space)))
                lx0 = max(0, ax - int(round(0.75 * space)))
                lx1 = max(lx0, ax - 1)
                rx0 = min(bare_u8.shape[1], ax + aw + 1)
                rx1 = min(bare_u8.shape[1], ax + aw + int(round(0.75 * space)))
                if (lx1 > lx0 and int(bare_u8[ry0_iso:ry1_iso, lx0:lx1].sum()) >= 6) \
                        or (rx1 > rx0 and int(bare_u8[ry0_iso:ry1_iso, rx0:rx1].sum()) >= 6):
                    continue
                above_xs_by_st.setdefault(st_i, []).append(acx)
                if low_cands and any(abs(float(h['cx']) - acx) <= 2.0 * space for h in low_cands):
                    n_above_cues += 1
        if n_above_cues >= 2 or (has_any_letter and n_low_bare >= 1):
            opp_cols = 0
            low_down_stems = 0
            for st_i in letters:
                sh = [h for h in heads if h['staff'] == st_i and h['stems']]
                ups = [h for h in sh if any(s['direction'] == 'up' for s in h['stems'])]
                dns = [h for h in sh if any(s['direction'] == 'down' and not s.get('lost') for s in h['stems'])]
                for d in dns:
                    if (float(d.get('place', 0.0)) <= -4.0 and not filled_mate(d)
                            and any(s['direction'] == 'down' and not s.get('lost') and float(s.get('length', 0.0)) > 2.2 * space for s in d['stems'])):
                        low_down_stems += 1
                for u in ups:
                    if any(d is not u and abs(d['cx'] - u['cx']) <= 0.85 * space for d in dns):
                        opp_cols += 1
            kazan_bare_page = opp_cols < 12 and opp_cols < 0.15 * max(1, len(heads))
            kazan_heavy_page = kazan_bare_page and (n_low_bare >= 1 or n_above_cues >= 2) and low_down_stems <= 2

    # Detect 1-staff chant pages whose staves each open with a single unmeasured low hollow whole-note
    # drone cue (e.g. nativity-forefeast-apolytikion: 8/10 staves start with a stemless D4 'o' below the
    # first melody note, with zero down-stem low notes and <= 1 mid-staff low hollow notes on the page).
    start_drone_ids: set[int] = set()
    if letters and len(layers['staves']) >= 6:
        staves_d = layers['staves']
        has_low_down = any(
            float(h.get('place', 0.0)) <= -4.0 and not filled_mate(h)
            and any(s['direction'] == 'down' and not s.get('lost') and float(s.get('length', 0.0)) > 2.2 * space
                    for s in h.get('stems') or ())
            for h in heads
        )
        if not has_low_down:
            start_cands = [
                h for h in heads
                if h.get('hollow') and not h.get('stems') and float(h.get('place', 0.0)) <= -4.5
                and float(h['cx']) <= float(staves_d[h['staff']]['x0']) + 8.0 * space
                and any(
                    o is not h and o['staff'] == h['staff']
                    and -1.5 * space <= float(o['cx']) - float(h['cx']) <= 4.5 * space
                    and float(o.get('place', 0.0)) >= float(h.get('place', 0.0)) + 1.5
                    for o in heads
                )
            ]
            mid_low_hollow = sum(
                1 for h in heads
                if h.get('hollow') and not h.get('stems') and float(h.get('place', 0.0)) <= -4.5
                and float(h['cx']) > float(staves_d[h['staff']]['x0']) + 8.0 * space
                and float(h['cx']) < float(staves_d[h['staff']]['x1']) - 4.0 * space
            )
            if len({h['staff'] for h in start_cands}) >= max(4, int(0.4 * len(staves_d))) and mid_low_hollow <= 1:
                pls_s = [int(round(float(h['place']))) for h in start_cands]
                mode_s = max(set(pls_s), key=pls_s.count)
                same_mode = [h for h in start_cands if abs(float(h['place']) - mode_s) <= 0.6]
                if len({h['staff'] for h in same_mode}) >= max(4, int(0.4 * len(staves_d))):
                    start_drone_ids = {id(h) for h in same_mode}

    out = []
    for head in heads:
        if id(head) in start_drone_ids:
            if BREVE_SEEN is not None:
                BREVE_SEEN.append({'kind': 'start_drone', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
            continue
        inside = head['hollow'] or BREVE_FILLED
        if inside:
            _matched_marks = [
                mark for mark in letters.get(head['staff'], [])
                if not mark.get('unison') and -BREVE[0] * space <= head['cx'] - mark['x'] <= BREVE[1] * space
                and abs(head['place'] - mark['place']) <= BREVE[2]
            ]
            if _matched_marks and (is_breve(layers, head) or is_bare_breve(layers, head)):
                # Anchor the floating drone letter's horizontal onset to its paired |o| breve center
                # on non-crisp handwritten pages (prevents rightward-drifted letters from snapping 1 beat late).
                if not layers.get('crisp_page', False):
                    _bm = min(_matched_marks, key=lambda m: abs(head['cx'] - m['x']))
                    if abs(float(head['cx']) - float(_bm['x'])) <= 1.8 * space:
                        _bm['x'] = float(head['cx'])
                if BREVE_SEEN is not None:
                    BREVE_SEEN.append({'kind': 'letter', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
                continue
        if has_any_letter and float(head.get('place', 0.0)) <= -2.5 and (not head['stems'] or filled_mate(head)):
            under_iso = any(abs(float(head['cx']) - ax) <= 1.8 * space for ax in above_xs_by_st.get(head['staff'], ()))
            if under_iso:
                has_filled_above = any(
                    other is not head and other['staff'] == head['staff'] and not other['hollow']
                    and abs(float(other['cx']) - float(head['cx'])) <= 0.75 * space
                    and float(other.get('place', 0.0)) >= float(head.get('place', 0.0)) + 1.5
                    for other in heads
                )
                if (is_breve(layers, head) or is_bare_breve(layers, head)) or (head['hollow'] and has_filled_above):
                    if BREVE_SEEN is not None:
                        BREVE_SEEN.append({'kind': 'letter_iso', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
                    continue
        if named and inside and (not head['stems'] or filled_mate(head)) and is_bare_breve(layers, head):
            if BREVE_SEEN is not None:
                BREVE_SEEN.append({'kind': 'bare', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
            continue
        if (
            named and not layers.get('crisp_page', False) and head['hollow'] and not head['stems']
            and float(head.get('place', 0.0)) <= -2.5
            and any(
                other is not head and other['staff'] == head['staff'] and not other['hollow']
                and abs(float(other['cx']) - float(head['cx'])) <= 0.65 * space
                and float(other.get('place', 0.0)) >= float(head.get('place', 0.0)) + 2.0
                for other in heads
            )
        ):
            if BREVE_SEEN is not None:
                BREVE_SEEN.append({'kind': 'named_under_mel', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
            continue
        if kazan_bare_page and inside and (not head['stems'] or filled_mate(head)) and is_bare_breve(layers, head):
            if BREVE_SEEN is not None:
                BREVE_SEEN.append({'kind': 'kazan_bare', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
            continue
        if kazan_heavy_page:
            if inside and (not head['stems'] or filled_mate(head)) and float(head.get('place', 0.0)) <= -5.0 and is_bare_breve(layers, head, mini=True):
                if BREVE_SEEN is not None:
                    BREVE_SEEN.append({'kind': 'kazan_mini', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
                continue
            has_long_down = any(
                s['direction'] == 'down' and not s.get('lost') and float(s.get('length', 0.0)) > 2.3 * space
                for s in head['stems']
            )
            st_h = layers['staves'][head['staff']]
            pl_h = float(head.get('place', 0.0))
            if head['hollow'] and not head['stems'] and pl_h <= -5.5 \
                    and float(head['cx']) <= float(st_h['x0']) + 11.5 * space:
                if BREVE_SEEN is not None:
                    BREVE_SEEN.append({'kind': 'kazan_start', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
                continue
            if not has_long_down and pl_h <= -5.0 and any(
                other is not head and other['staff'] == head['staff']
                and abs(other['cx'] - head['cx']) <= 1.65 * space
                and float(other.get('place', 0.0)) >= pl_h + 2.0
                for other in heads
            ):
                if BREVE_SEEN is not None:
                    BREVE_SEEN.append({'kind': 'kazan_low', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
                continue
            # Also catch miniature low-ledger |o| breves (place <= -6.5, stemless, with a side bar on at least one side
            # or smaller than a normal melody whole note) sitting right below mid-system openings / cadences.
            if not head['stems'] and pl_h <= -6.5 and (
                head['hollow'] or (BREVE_FILLED and (head['x1'] - head['x0']) <= 1.6 * space)
            ):
                if any(
                    other is not head and other['staff'] == head['staff']
                    and abs(other['cx'] - head['cx']) <= 3.2 * space
                    and float(other.get('place', 0.0)) >= pl_h + 1.5
                    for other in heads
                ):
                    if BREVE_SEEN is not None:
                        BREVE_SEEN.append({'kind': 'kazan_sub', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
                    continue
        out.append(head)
    if BREVE_TAIL is not None:
        breves = [head for head in heads if not any(head is kept for kept in out)]
        for head in out:
            for stem in head['stems']:
                if head['tails'].get(stem['direction']) and any(
                        breve['staff'] == head['staff'] and breve['x0'] - BREVE_TAIL * space <= stem['x'] <= breve['x1'] + BREVE_TAIL * space
                        and breve['y0'] - BREVE_TAIL * space <= stem['end'] <= breve['y1'] + BREVE_TAIL * space for breve in breves):
                    head['tails'][stem['direction']] = 0
    return out


def is_diamond_breve(layers: dict, head: dict) -> bool:
    """Whether a hollow head is enclosed by angle/diamond brackets <o> (handwritten Byzantine ison breve)."""
    if not head.get('hollow'):
        return False
    staff = layers['staves'][head['staff']]
    sp = float(staff.get('space') or layers['space'])
    x0, x1 = int(head['x0']), int(head['x1'])
    if x1 >= float(staff['x1']) - 4.2 * sp:
        return False
    bare = layers['bare'] > 0
    bh, bw = bare.shape
    cy = int(round(float(head['cy'])))
    ty0, ty1 = max(0, int(round(cy - 1.8 * sp))), min(bh, int(round(cy + 1.8 * sp)))
    by0, by1 = max(0, int(round(cy - 0.85 * sp))), min(bh, int(round(cy + 0.85 * sp)))
    if by1 <= by0 + 4:
        return False

    def _check_chevron(sx0: int, sx1: int, is_left: bool) -> bool:
        sx0, sx1 = max(0, sx0), min(bw, sx1)
        if sx1 <= sx0 + 3:
            return False
        sub = bare[by0:by1, sx0:sx1].copy()
        tall = bare[ty0:ty1, sx0:sx1]
        min_tall = int(2.0 * sp)
        for col_i in range(sub.shape[1]):
            col = tall[:, col_i]
            if int(col.sum()) >= min_tall:
                runs = np.diff(np.where(np.concatenate(([False], col, [False])))[0])
                if len(runs) and int(runs[::2].max()) >= min_tall:
                    sub[:, col_i] = False
        if int(sub.sum()) < max(8, int(0.12 * sp * sp)):
            return False
        ys, xs = np.nonzero(sub)
        vh = (ys.max() - ys.min() + 1) / sp
        if not (0.55 <= vh <= 1.75):
            return False
        ry = (by0 + ys - cy) / sp
        top_x = xs[(ry >= -0.75) & (ry <= -0.15)]
        mid_x = xs[(ry >= -0.22) & (ry <= 0.22)]
        bot_x = xs[(ry >= 0.15) & (ry <= 0.75)]
        if len(top_x) == 0 or len(mid_x) == 0 or len(bot_x) == 0:
            return False
        if is_left:
            return (float(mid_x.min()) <= float(top_x.max()) - 0.10 * sp
                    and float(mid_x.min()) <= float(bot_x.max()) - 0.10 * sp)
        return (float(mid_x.max()) >= float(top_x.min()) + 0.10 * sp
                and float(mid_x.max()) >= float(bot_x.min()) + 0.10 * sp)

    return (_check_chevron(int(round(x0 - 0.95 * sp)), int(round(x0 - 0.02 * sp)), True)
            and _check_chevron(int(round(x1 + 0.02 * sp)), int(round(x1 + 0.95 * sp)), False))


def copy_navigation(melody: list[dict], drone: list[dict]) -> None:
    """Give the ison the repeat signs and endings of its printed staff."""
    if len(melody) != len(drone):
        return
    for source, target in zip(melody, drone):
        for key in ('repeat_forward', 'repeat_backward', 'ending_start', 'ending_stop', 'ending_num'):
            if key in source:
                target[key] = source[key]


def _ison_unison(head: dict, space: float) -> bool:
    """Check for opposing stems, including short stems between two beams."""
    if _opposite_stems(head, space):
        return True
    stems = head.get('stems', ())
    tails = head.get('tails', {})
    if len(stems) != 2 or not tails.get('up') or tails['up'] != tails.get('down'):
        return False
    left, right = sorted(stems, key=lambda s: s['x'])
    return (left['direction'] == 'down' and right['direction'] == 'up'
            and left['x'] < head['cx'] < right['x']
            and 0.65 * space <= right['x'] - left['x'] <= 1.6 * space
            and all(not s.get('lost') and s.get('slim', 0) >= 0.85 * space
                    and any(m.get('beam') and m.get('witness') for m in s.get('marks', ())) for s in stems))


def _ison_endings(line: list[dict], melody: list[dict], marks: list[dict],
                  bars: list[float], space: float) -> set[int]:
    """Find the upper notes that continue the melody after a unison passage."""
    partners = set()
    # A separate lower quarter can connect a unison to the next held note on the same pitch.
    for first, a, c in zip(melody, melody[1:], melody[2:]):
        if c['cx'] - a['cx'] > 0.3 * space or not _ison_unison(first, space):
            continue
        upper, lower = sorted((a, c), key=lambda h: -h['place'])
        place = round(lower['place'])
        if (any(h['hollow'] or len(h['stems']) != 1 for h in (upper, lower))
                or lower['stems'][0]['direction'] != 'down' or upper['stems'][0]['direction'] != 'up'
                or round(upper['place']) - place != 2):
            continue
        following = min((m for m in marks if m['x'] > lower['cx']), key=lambda m: m['x'], default=None)
        if not following or following['place'] != place or following['x'] - lower['cx'] > 10 * space:
            continue
        partners.add(id(upper))
        marks.append(dict(x=lower['cx'], place=place, voice=1, length=Fraction(1), stem_x=None, head=lower))
    # At a cadence, the melody and ison can end on two adjacent whole notes of the same pitch.
    if len(line) >= 2:
        a, c = line[-2:]
        if (all(h['hollow'] and not h.get('stems') and not h.get('dot') for h in (a, c))
                and round(a['place']) == round(c['place']) and 1.2 * space < c['cx'] - a['cx'] < 2.4 * space
                and not any(a['cx'] < x < c['cx'] for x in bars)
                and not any(m['head'] is a or m['head'] is c for m in marks)):
            marks.append(dict(x=a['cx'], place=round(a['place']), voice=1, length=Fraction(4),
                              stem_x=None, head=a))
    return partners


def _written_harmony(line, marks, edges, space):
    """Find a bar of two written parts before the first held ison."""
    first = min((mark['x'] for mark in marks), default=None)
    if first is None:
        return set()
    left = [x for x in sorted(edges) if x < first]
    if len(left) < 2 or first - left[-1] > 2 * space:
        return set()
    bar = [h for h in line if left[-2] < h['cx'] < left[-1]]
    if len(bar) < 4 or not all(_ison_unison(h, space) for h in (bar[0], bar[-1])):
        return set()
    # A downstem half and an upper note between the two unisons identify the written lower part.
    for a, c in zip(bar[1:-1], bar[2:-1]):
        upper, lower = sorted((a, c), key=lambda h: -h['place'])
        if (c['cx'] - a['cx'] < 0.3 * space and lower['hollow'] and not upper['hollow']
                and round(upper['place']) - round(lower['place']) >= 2
                and [s['direction'] for s in lower['stems']] == ['down']
                and [s['direction'] for s in upper['stems']] == ['up']):
            return {id(h) for h in bar}
    return set()


def _small_natural(strip, pieces, x, y, space):
    """Check for a natural to the left of a small ledger note."""
    for a, b, w, h, _ in pieces:
        if not (0.38 * space < w < 0.68 * space and 1.55 * space < h < 2.25 * space
                and 0.88 * space < x - a - w / 2 < 1.55 * space and abs(b + h / 2 - y) < 0.2 * space):
            continue
        glyph = strip[b:b + h, a:a + w]
        left, right = glyph[:, :w // 2], glyph[:, w // 2:]
        end = h // 5
        if (not left[:end].any(axis=1).all() or right[:end].any()
                or not right[-end:].any(axis=1).all() or left[-end:].any()):
            continue
        # Two crossbars enclose a single opening at the center.
        holes = cv2.connectedComponentsWithStats(1 - glyph)[2][1:]
        if any(0 < u < w - width and 0 < v < h - height and area > 0.04 * w * h
               for u, v, width, height, area in holes):
            return True
    return False


def small_isons(layers: dict, heads: list[dict], bars: dict) -> tuple[list[dict], dict]:
    """Find repeated small whole notes below a melody and a signed cue on the first ledger line."""
    staves = layers['staves']
    cues = {i: [] for i in range(len(staves))}
    repeated = set()
    signed = False
    removed = set()
    for i, staff in enumerate(staves):
        space = staff['space']
        if not np.isfinite(space) or space < 14:
            continue
        base = staff['rows'][4]
        top = max(0, round(base - 0.6 * space))
        strip = layers['bare'][top:round(base + 2.4 * space)]
        if not strip.size:
            continue
        row = [h for h in heads if h['staff'] == i]
        holes = cv2.connectedComponentsWithStats(1 - strip)[2][1:].tolist()
        pieces = cv2.connectedComponentsWithStats(strip)[2][1:].tolist()
        for a, b, w, h, area in holes:
            x = a + (w - 1) / 2
            y = b + (h - 1) / 2
            if not (space < x < strip.shape[1] - space and 0.24 * space < w < 0.56 * space and area > 0.6 * w * h):
                continue
            offset = (top + y - base) / space
            if abs(offset - 0.5) < 0.12 and 0.4 * space < h < 0.64 * space:
                place, sign = -5, None
            elif (0.72 < offset < 0.95 and 0.15 * space < h < 0.35 * space
                  and any(abs(u + width / 2 - x) < 0.2 * space and 0 < v - b - h < 0.24 * space
                          and 0.24 * space < width < 0.56 * space and 0.15 * space < height < 0.35 * space
                          for u, v, width, height, _ in holes)
                  and _small_natural(strip, pieces, x, base + space - top, space)):
                # The ledger line divides the white center into two openings.
                place, sign = -6, 0
            else:
                continue
            # A small whole note has a thick arc on both sides of the opening.
            if not all(strip[b:b + h, round(x + side * 0.4 * space)].mean() > 0.65 for side in (-1, 1)):
                continue
            if not any(n.get('stems') and 2 <= round(n['place']) - place <= 7
                       and -0.25 * space <= n['cx'] - x <= 1.55 * space
                       and not any(min(x, n['cx']) < edge < max(x, n['cx']) for edge in bars.get(i, ()))
                       for n in row):
                continue
            if sign is None:
                repeated.add(i)
            else:
                signed = True
            cy = staff['rows'][2] - place * space / 2
            cue = dict(staff=i, cx=x, cy=cy, x0=x - 0.6 * space, x1=x + 0.6 * space,
                       place=place, hollow=True, stems=[], tails={}, sign=sign, small_ison=True)
            cues[i].append(dict(x=x, place=place, voice=1, length=Fraction(4), stem_x=None, head=cue))
            removed.update(id(n) for n in row if n['hollow'] and not n.get('stems')
                           and round(n['place']) == place and abs(n['cx'] - x) < 0.25 * space)
    if not signed or len(repeated) < 2:
        return heads, {}
    return [h for h in heads if id(h) not in removed], cues


def _single_staff_isons(line, marks, bars, space):
    """Check a single scanned staff for small whole notes next to full-size notes."""
    def small(h):
        return 1.05 * space < h['x1'] - h['x0'] < 1.45 * space

    def whole(h):
        return (h['hollow'] and not h.get('stems') and not h.get('dot')
                and 1.5 * space < h['x1'] - h['x0'] < 2 * space)

    def separated(left, right):
        return any(left['cx'] < x < right['cx'] for x in bars)

    if len(marks) <= 1:
        # Two opposing stems on successive notes lead to a pair of whole notes at the bar end.
        for i in range(3, len(line)):
            first, last, cue, note = line[i - 3:i + 1]
            if (not whole(note) or not cue['hollow'] or cue.get('stems') or cue.get('dot') or not small(cue)
                    or cue['cx'] - last['cx'] <= 0.6 * space
                    or not 1.3 * space < note['cx'] - cue['cx'] < 2.1 * space
                    or round(cue['place']) != round(note['place']) or separated(first, note)
                    or (i + 1 < len(line) and not separated(note, line[i + 1]))
                    or not (_ison_unison(first, space) and _ison_unison(last, space))):
                continue
            if marks:
                return marks[0]['head'] is cue
            marks.append(dict(x=cue['cx'], place=round(cue['place']), voice=1, length=Fraction(4),
                              stem_x=None, head=cue))
            return True
    if len(marks) != 2 or not whole(line[-1]):
        return False
    # A beam can make a small lower note look like a half note on the shared stem.
    ledger, lower = (m['head'] for m in marks)
    return (small(ledger) and small(lower) and not ledger.get('stems') and round(ledger['place']) == -6
            and lower.get('tails', {}).get('up', 0) > 0 and separated(ledger, lower) and separated(lower, line[-1])
            and any(n.get('stems') and not n['hollow'] and abs(n['cx'] - ledger['cx']) < 0.25 * space
                    and round(n['place']) > -5 for n in line))


def stemless_isons(staves: list[dict], heads: list[dict],
                   bars: dict[int, list[float]], rests: list[dict] | None = None) -> tuple[list[dict], dict[int, list[dict]]]:
    """Read ison changes on a chant page with repeated stemless cues."""
    groups = {i: [] for i in range(len(staves))}
    for head in heads:
        groups[head['staff']].append(head)
    marks = {i: [] for i in groups}
    beside = set()
    ordered = []
    replacements = {}
    partners = set()
    written = set()
    for i, staff in enumerate(staves):
        sp = staff['space']
        line = sorted(groups[i], key=lambda h: h['cx'])
        ordered.extend(line)
        melody = [h for h in line if h.get('stems')]
        for h in line:
            if not h['hollow'] or h.get('dot'):
                continue
            place = round(h['place'])
            for note in melody:
                offset = (note['cx'] - h['cx']) / sp
                steps = round(note['place']) - place
                if h.get('stems'):
                    # The lower half note can share the up stem of the melody.
                    if (steps != 2 or abs(offset) > 0.3 or len(h['stems']) != 1 or len(note['stems']) != 1
                            or h['stems'][0]['direction'] != 'up' or note['stems'][0]['direction'] != 'up'
                            or h['stems'][0]['x'] != note['stems'][0]['x']):
                        continue
                    marks[i].append(dict(x=h['cx'], place=place, voice=1, length=Fraction(2), stem_x=None, head=h))
                    break
                unison = steps == 0 and 1.2 < offset < 2.4
                below = 1 <= steps <= 7 and -0.5 < offset < 2.3
                # When the pitches differ by a second, the lower cue can move to the right.
                second = steps == 1 and -1.6 < offset <= -0.5
                # A whole or half note below a rest can precede the first sung quarter note.
                rest_x = None
                if steps == 0 and 2.4 <= offset < 5.5 and not note['hollow']:
                    left = max((x for x in bars.get(i, ()) if x < h['cx']), default=staff['x0'])
                    # The cue and the first melody note must start the measure after the rest.
                    if not any(left < n['cx'] < note['cx'] and n is not h for n in line):
                        rest_x = next((r['x'] for r in rests or () if r['staff'] == i and r.get('length') == 1
                                       and left < r['x'] < note['cx'] and -3 * sp < r['x'] - h['cx'] < 2 * sp), None)
                if not (unison or below or second or rest_x is not None):
                    continue
                if any(min(h['cx'], note['cx']) < x < max(h['cx'], note['cx']) for x in bars.get(i, ())):
                    continue
                if unison:
                    beside.add(i)
                    # A sign before a unison cue also sets the pitch of the following melody note.
                    if h.get('sign') is not None and note.get('sign') is None:
                        replacements[id(note)] = dict(note, sign=h['sign'], unison_cue_x=h['cx'])
                x = note['cx'] if second else h['cx']
                if rest_x is not None:
                    x = rest_x
                marks[i].append(dict(x=x, place=place, voice=1, length=Fraction(4), stem_x=None, head=h))
                break
        partners.update(_ison_endings(line, melody, marks[i], bars.get(i, []), sp))
        if marks[i] and not any(marks[j] for j in range(i)):
            written = _written_harmony(line, marks[i], bars.get(i, []), sp)
        # Several pairs of stacked heads can indicate a written second voice.
        if sum(c['cx'] - a['cx'] < 0.7 * sp and id(a) not in partners and id(c) not in partners
               for a, c in zip(melody, melody[1:])) > 1:
            return heads, {}
    # On a single staff, require a separate size and rhythm check.
    if len(beside) < 2 and (len(staves) != 1 or not _single_staff_isons(
            ordered, marks[0], bars.get(0, ()), staves[0]['space'])):
        return heads, {}
    cues = {id(m['head']) for row in marks.values() for m in row}
    # A pair of stems on each head can tell the ison singers to follow the melody.
    # A new ison cue must end each unison passage, even across a system break.
    in_unison = False
    for h in ordered:
        if id(h) in written and not in_unison:
            continue
        if len(h.get('stems', ())) > 1:
            if not _ison_unison(h, staves[h['staff']]['space']):
                return heads, {}
            if not in_unison:
                i = h['staff']
                marks[i].append(dict(x=h['cx'], unison=True, head=h))
            stem = next(s for s in h['stems'] if s['direction'] == 'up')
            note = dict(replacements.get(id(h), h), stems=[stem])
            # A slur can cross the upper stem. Check the lower stem before adding a flag.
            if (h.get('stemnet_nomark_01') == 'up' and h.get('tails') == {'up': 1, 'down': 0}
                    and not any(s.get('marks') for s in h['stems'])):
                note['tails'] = {'up': 0, 'down': 0}
            replacements[id(h)] = note
            in_unison = True
        elif in_unison:
            if id(h) not in cues and id(h) not in partners:
                return heads, {}
            in_unison = False
    if in_unison:
        return heads, {}
    for row in marks.values():
        row.sort(key=lambda mark: mark['x'])
    return [replacements.get(id(h), h) for h in heads if id(h) not in cues], marks


def _low_isons(staves, heads, bars, letters):
    """Check for low, open ison cues before a handwritten melody and a written unison."""
    cues = []
    stops = []
    starts = set()
    for i, staff in enumerate(staves):
        space = staff['space']
        row = sorted((h for h in heads if h['staff'] == i), key=lambda h: h['cx'])
        if len(row) < 4 or not np.isfinite(space) or space < 10:
            continue
        for cue, note in zip(row, row[1:]):
            if (not cue['hollow'] or cue['stems'] or cue.get('dot') or cue.get('sign') is not None
                    or cue.get('accidental') or not -6.4 < cue['place'] < -4.6 or note['hollow']
                    or not 1.5 * space < note['cx'] - cue['cx'] < 4.5 * space
                    or not 0 <= round(note['place']) - round(cue['place']) <= 5
                    or any(cue['cx'] < edge < note['cx'] for edge in bars.get(i, ()))):
                continue
            stems = {s['direction'] for s in note['stems']}
            if stems == {'up'}:
                if cue is row[0] and cue['cx'] < staff['x0'] + 11 * space:
                    starts.add(i)
            elif stems == {'up', 'down'} and round(note['place']) == round(cue['place']):
                # Both voices now sing the written note.
                stops.append((i, cue, note))
                continue
            else:
                continue
            cues.append((i, cue, note))
    if len(starts) < max(4, len(staves) * 2 / 3) or not any(i in starts for i, _, _ in stops):
        return []
    for i, cue, note in cues:
        mark = dict(x=note['cx'], place=round(cue['place']), length=Fraction(4), voice=1, stem_x=None, head=cue)
        letters.setdefault(i, []).append(mark)
    # Stop the held ison where both singers have their own stems.
    for note in heads:
        if {s['direction'] for s in note['stems']} == {'up', 'down'}:
            letters.setdefault(note['staff'], []).append(dict(x=note['cx'], stop_ison=True))
    for marks in letters.values():
        marks.sort(key=lambda m: m['x'])
    return [cue for _, cue, _ in cues + stops]


def bracketed_isons(layers, heads, bars, letters):
    """Read an ison breve before a quarter note of the same pitch."""
    breves = layers.get('ocr_breves', [])
    if len(breves) < 3:
        return []
    lifted = []
    for i, staff in enumerate(layers['staves']):
        space = staff['space']
        row = sorted((n for n in heads if n['staff'] == i), key=lambda n: n['cx'])
        for cue, note in zip(row, row[1:]):
            if (not cue['hollow'] or cue.get('dot') or cue.get('sign') is not None
                    or note['hollow'] or note.get('sign') != 0 or note.get('tails') != {'up': 0}
                    or not 1.65 * space < note['cx'] - cue['cx'] < 2.25 * space
                    or abs(cue['cy'] - note['cy']) > 0.2 * space
                    or any(cue['cx'] < x < note['cx'] for x in bars.get(i, ()))
                    or any(abs(m['x'] - cue['cx']) < 2.5 * space for m in letters.get(i, ()))):
                continue
            # The right stroke can look like a natural. Require both strokes and a separate example of this ison.
            place = round(cue['place'])
            if not is_bare_breve(layers, cue) or not any(
                    b['staff'] != i and round(b['place']) == place and is_bare_breve(layers, b) for b in breves):
                continue
            note['sign'] = None
            letters.setdefault(i, []).append(dict(x=note['cx'], place=place, length=Fraction(4), voice=1,
                                                   stem_x=None, head=dict(cue, stems=[], tails={})))
            letters[i].sort(key=lambda m: m['x'])
            lifted.append(cue)
    return lifted


def opening_isons(staves, heads, bars, letters):
    """Separate repeated low ison cues from a chant melody."""
    if len(staves) < 4:
        return []
    if not any(letters.values()):
        return _low_isons(staves, heads, bars, letters)
    starts = []
    for i, staff in enumerate(staves):
        if bars.get(i):
            continue
        space = staff['space']
        line = sorted((n for n in heads if n['staff'] == i), key=lambda n: n['cx'])
        if len(line) < 4:
            continue
        cue, note = sorted(line[:2], key=lambda n: n['place'])
        if (not cue['hollow'] or cue.get('dot') or cue.get('sign') is not None or note['hollow']
                or cue['place'] > -4.5 or cue['cx'] > staff['x0'] + 8 * space
                or not -0.6 * space < note['cx'] - cue['cx'] < 2.7 * space
                or not 1.5 < note['place'] - cue['place'] < 6
                or [s['direction'] for s in note['stems']] != ['up']):
            continue
        if cue['stems']:
            # An accidental between the cue and the melody can look like an up stem on the cue.
            if (len(cue['stems']) != 1 or cue['stems'][0]['direction'] != 'up'
                    or note.get('sign') is None
                    or not 0.7 * space < note['cx'] - cue['stems'][0]['x'] < 1.7 * space):
                continue
        starts.append((i, cue, note))
    # Require a repeated open head with no stem on several independent lines.
    places = {round(cue['place']) for _, cue, _ in starts}
    if len(places) != 1 or sum(not cue['stems'] for _, cue, _ in starts) < max(3, len(staves) // 3):
        return []
    removed = []
    for i, cue, note in starts:
        x = note['cx']
        if any(mark['x'] < x + staves[i]['space'] for mark in letters[i]):
            continue
        letters[i].insert(0, dict(x=x, place=round(cue['place']), length=Fraction(4), voice=1,
                                  stem_x=None, head=dict(cue, stems=[], tails={})))
        removed.append(cue)
    return removed


def _diamond_neighbor(head, cue, space):
    """Keep a melody note beside the right point of a diamond when it has its own stem."""
    if len(head['stems']) != 1:
        return False
    stem = head['stems'][0]
    return (stem['direction'] == 'up' and head['cy'] - stem['end'] >= 2 * space
            and stem['x'] - cue['x'] > 1.9 * space
            and 0.3 * space < stem['x'] - head['cx'] < 1.1 * space)


def separate_diamonds(staves, heads, cues):
    """Remove a second reading of a diamond that touches the flat of the next note."""
    for i, marks in cues.items():
        space = staves[i]['space']
        row = sorted((n for n in heads if n['staff'] == i), key=lambda n: n['cx'])
        for part, note in zip(row, row[1:]):
            if (not part['hollow'] or part.get('sign') is not None or part.get('dot')
                    or note.get('sign') != -1 or note['hollow'] or len(part['stems']) != 1
                    or not 1.3 * space < note['cx'] - part['cx'] < 3 * space
                    or abs(note['place'] - part['place']) > 1):
                continue
            stem = part['stems'][0]
            for cue in marks:
                if (not 0 < part['cx'] - cue['x'] < 1.25 * space
                        or abs(cue['place'] - part['place']) > 1.1):
                    continue
                # The stem belongs to the flat or the lower point of the diamond.
                flat = stem['direction'] == 'up' and abs(stem['x'] - part['cx']) < 0.65 * space
                tip = stem['direction'] == 'down' and stem['end'] - part['cy'] < 1.5 * space
                if flat or tip:
                    heads[:] = [n for n in heads if n is not part]
                    break


def _printed_breves(layers, heads):
    """Check the four side strokes of a printed ison below the melody."""
    from .scan_signs import _plain_breve

    cues = {}
    for h in heads:
        if not h.get('hollow') or h.get('dot') or h['place'] > -4.5 or h.get('sign') is not None:
            continue
        i = h['staff']
        space = layers['staves'][i]['space']
        if (space < 10 or not 1.5 * space < h['x1'] - h['x0'] < 2.3 * space
                or not _plain_breve(layers['bare'], h['cx'], h['cy'], space)):
            continue
        # A nearby natural can supply a false stem on the right side of the breve.
        if any(not n['hollow'] and n['staff'] == i and n.get('stems')
               and abs(n['cx'] - h['cx']) < 10 * space and n['place'] > h['place'] for n in heads):
            cues.setdefault(i, []).append(dict(staff=i, x=h['cx'], place=round(h['place']), head=h))
    if len(cues) < 2:
        return {}
    for row in cues.values():
        row.sort(key=lambda c: c['x'])
    return cues


def diamond_breves(layers: dict, heads: list[dict], letters: dict[int, list[dict]],
                   ends: list[float] | None = None,
                   bars: dict[int, list[float]] | None = None) -> tuple[list[dict], dict[int, list[dict]]]:
    """Find printed or handwritten ison breves on chant pages with one staff per system.

    Returns (kept_heads, cues_by_staff) where cues_by_staff[staff_idx] is a sorted list of
    {'staff', 'x', 'place', 'head'} cues to be emitted as sustained Ison drone notes.
    """
    if not letters or sum(len(ms) for ms in letters.values()) >= 4:
        return heads, {}
    space = float(layers['space'])
    # Reject genuine 2-voice printed scores (many explicit opposite-stem columns, e.g. ascension-kontakion,
    # lamentations-troparia) and unbarred parenthesized-(o) pages (e.g. annunciation-troparion).
    if bars is not None:
        n_inner_bars = sum(
            1 for st_i, st in enumerate(layers['staves'])
            for bx in bars.get(st_i, ())
            if float(st['x0']) + 3.0 * space < float(bx) < float(st['x1']) - 2.0 * space
        )
        if n_inner_bars < 2:
            return heads, {}
    opp_cols_d = 0
    by_st_d: dict[int, list[dict]] = {}
    for _hd in heads:
        by_st_d.setdefault(int(_hd['staff']), []).append(_hd)
    for _sh in by_st_d.values():
        _sh_s = sorted(_sh, key=lambda _h: float(_h['cx']))
        _grp: list[dict] = []
        for _h in _sh_s:
            if not _grp or float(_h['cx']) - float(_grp[0]['cx']) <= 0.85 * space:
                _grp.append(_h)
            else:
                _ups = [g for g in _grp if any(s['direction'] == 'up' for s in g.get('stems') or ())]
                _dns = [g for g in _grp if any(s['direction'] == 'down' for s in g.get('stems') or ())]
                if _ups and _dns and any(u is not d for u in _ups for d in _dns):
                    opp_cols_d += 1
                _grp = [_h]
        if _grp:
            _ups = [g for g in _grp if any(s['direction'] == 'up' for s in g.get('stems') or ())]
            _dns = [g for g in _grp if any(s['direction'] == 'down' for s in g.get('stems') or ())]
            if _ups and _dns and any(u is not d for u in _ups for d in _dns):
                opp_cols_d += 1
    if opp_cols_d >= 8:
        return heads, {}

    if (not opp_cols_d and layers.get('crisp_page') and not any(letters.values())
            and (printed := _printed_breves(layers, heads))):
        removed = {id(c['head']) for row in printed.values() for c in row}
        return [n for n in heads if id(n) not in removed], printed

    def _after_clef(st_i: int, cx: float, sp: float) -> bool:
        if ends is not None and st_i < len(ends):
            return cx > float(ends[st_i]) + 0.15 * sp
        return cx > float(layers['staves'][st_i]['x0']) + 3.2 * sp

    def _shared_or_free(head: dict) -> bool:
        st_i = head['staff']
        sp = float(layers['staves'][st_i].get('space') or space)
        if not _after_clef(st_i, float(head['cx']), sp):
            return False
        if not any(other is not head and other['staff'] == st_i and float(other['cx']) > float(head['cx']) + 1.5 * sp for other in heads):
            return False
        stems = head.get('stems') or ()
        if not stems:
            return True
        nn_d = head.get('notenet')
        if nn_d is not None and float(nn_d['kind'][1]) >= 0.95 and float(nn_d['kind'][2]) <= 0.03:
            return False  # confirmed stemmed half note, never a <o> diamond drone breve
        if len(stems) == 1 and stems[0]['direction'] == 'up' and float(stems[0]['x']) < float(head['cx']):
            return True  # barline immediately left of <o> misread as an up-stem
        return any(
            other is not head and other['staff'] == st_i
            and abs(float(other['cx']) - float(head['cx'])) <= 2.6 * sp
            and float(other['place']) >= float(head['place']) - 0.5
            for other in heads
        )

    confirmed = [h for h in heads if _shared_or_free(h) and is_diamond_breve(layers, h)]
    if len(confirmed) < 2:
        return heads, {}
    # Reject straight-bar |o| breve pages (e.g. pascha-canon-ode-1/6/7/8 where |o| breves sit at D4/C4
    # below the staff and represent single printed ison notes, not sustained <o> diamond drones).
    bare_hits = sum(1 for h in confirmed if is_bare_breve(layers, h))
    if bare_hits >= 0.35 * len(confirmed):
        return heads, {}
    # Require diamond breves to span at least 2 staves so a stray local mark cannot trigger.
    if len({h['staff'] for h in confirmed}) < 2:
        return heads, {}
    # Determine modal drone place for recovering clef-adjacent or line-split <o> breves.
    places = [int(round(float(h['place']))) for h in confirmed]
    modal_pl = max(set(places), key=places.count)
    if modal_pl <= -5:
        return heads, {}
    same_pitch_page = all(abs(p - modal_pl) <= 1 for p in places)
    drop_ids = {id(h) for h in confirmed}
    cues_by_staff: dict[int, list[dict]] = {}
    for h in confirmed:
        pl = int(round(float(h['place'])))
        cues_by_staff.setdefault(h['staff'], []).append({
            'staff': h['staff'], 'x': float(h['cx']), 'place': pl, 'head': h,
        })
    # Also strip any stray '<' or '>' chevron ink fragment misread as a filled head immediately
    # beside a confirmed <o> breve at the same pitch.
    for h in heads:
        if id(h) in drop_ids or h.get('hollow'):
            continue
        sp = float(layers['staves'][h['staff']].get('space') or space)
        if any(
            abs(float(h['cx']) - c['x']) <= 1.7 * sp and abs(float(h['place']) - c['place']) <= 0.6
            and not _diamond_neighbor(h, c, sp) for c in cues_by_staff.get(h['staff'], ())
        ):
            drop_ids.add(id(h))
    # On same-pitch <o> pages (e.g. Lamentations Canon Odes with G4 <o> cues), also scan after
    # the clef (strictly past `ends[st_i]`) and right after barlines for a <o> oval whose interior
    # hole was bisected by the staff line or omitted from `heads`.
    if same_pitch_page:
        holes = layers['holes'] > 0
        bh, bw = holes.shape

        def _scan_hole_window(st_i: int, staff: dict, sp: float, target_y: float, rx0: int, rx1: int) -> dict | None:
            rx0 = max(0, rx0)
            rx1 = min(bw, rx1, int(round(float(staff['x1']) - 4.2 * sp)))
            ry0 = max(0, int(round(target_y - 0.8 * sp)))
            ry1 = min(bh, int(round(target_y + 0.8 * sp)))
            if rx1 <= rx0 + 4 or ry1 <= ry0 + 4:
                return None
            sub_h = holes[ry0:ry1, rx0:rx1].astype(np.uint8)
            nc, _, st_h, cen_h = cv2.connectedComponentsWithStats(sub_h, connectivity=8)
            cands = []
            for k in range(1, nc):
                area = int(st_h[k, cv2.CC_STAT_AREA])
                cw = int(st_h[k, cv2.CC_STAT_WIDTH])
                ch = int(st_h[k, cv2.CC_STAT_HEIGHT])
                if not (max(6, int(0.03 * sp * sp)) <= area <= int(0.95 * sp * sp)):
                    continue
                if not (0.35 * sp <= cw <= 1.35 * sp and 0.12 * sp <= ch <= 0.95 * sp):
                    continue
                hcx = rx0 + float(cen_h[k][0])
                hcy = ry0 + float(cen_h[k][1])
                if abs(hcy - target_y) > 0.45 * sp:
                    continue
                if any(abs(hcx - c['x']) <= 3.0 * sp for c in cues_by_staff.get(st_i, ())):
                    continue
                # Must not be the melody's own hollow half/whole note already in kept heads
                if any(id(h) not in drop_ids and h['staff'] == st_i and abs(float(h['cx']) - hcx) <= 0.65 * sp
                       and abs(float(h['cy']) - hcy) <= 0.65 * sp for h in heads):
                    continue
                synth = {
                    'staff': st_i, 'hollow': True, 'place': float(modal_pl), 'stems': [], 'tails': {},
                    'x0': int(round(hcx - 0.65 * sp)), 'x1': int(round(hcx + 0.65 * sp)),
                    'y0': int(round(target_y - 0.45 * sp)), 'y1': int(round(target_y + 0.45 * sp)),
                    'cx': hcx, 'cy': target_y,
                }
                if is_diamond_breve(layers, synth):
                    cands.append((hcx, synth))
            if not cands:
                return None
            hcx, synth = min(cands, key=lambda item: item[0])
            return {'staff': st_i, 'x': hcx, 'place': modal_pl, 'head': synth}

        for st_i, staff in enumerate(layers['staves']):
            sp = float(staff.get('space') or space)
            target_y = float(staff['rows'][2]) - modal_pl * 0.5 * sp
            clef_end = float(ends[st_i]) + 0.15 * sp if (ends is not None and st_i < len(ends)) else float(staff['x0']) + 3.2 * sp
            if st_i > 0 and not any(c['x'] <= float(staff['x0']) + 12.5 * sp for c in cues_by_staff.get(st_i, ())):
                found_start = False
                for h in heads:
                    if id(h) in drop_ids or h['staff'] != st_i or not h.get('hollow'):
                        continue
                    if clef_end <= float(h['cx']) <= float(staff['x0']) + 12.5 * sp \
                            and abs(float(h['place']) - modal_pl) <= 0.55 and _shared_or_free(h):
                        drop_ids.add(id(h))
                        cues_by_staff.setdefault(st_i, []).append({
                            'staff': st_i, 'x': float(h['cx']), 'place': modal_pl, 'head': h,
                        })
                        found_start = True
                        break
                if not found_start:
                    hit = _scan_hole_window(st_i, staff, sp, target_y, int(round(clef_end)), int(round(float(staff['x0']) + 12.5 * sp)))
                    if hit is not None:
                        cues_by_staff.setdefault(st_i, []).append(hit)
            # Also recover bar-start line-bisected <o> cues on mid-staff barlines.
            if bars is not None:
                for bx in sorted(bars.get(st_i, ())):
                    if bx <= clef_end + 1.0 * sp or bx >= float(staff['x1']) - 5.0 * sp:
                        continue
                    hit = _scan_hole_window(st_i, staff, sp, target_y, int(round(bx + 0.10 * sp)), int(round(bx + 2.8 * sp)))
                    if hit is not None:
                        cues_by_staff.setdefault(st_i, []).append(hit)
    for st_i in cues_by_staff:
        cues_by_staff[st_i].sort(key=lambda c: c['x'])
    kept = [h for h in heads if id(h) not in drop_ids]
    return kept, cues_by_staff


def start_breves(layers: dict, heads: list[dict], kept: list[dict], letters: dict[int, list[dict]]) -> dict[int, list[dict]]:
    """The letters of each staff, with an ison mark for each breve at the start of a staff that names another note than
    the last letter before it (see BREVE_START), and on handwritten letter-ison pages also any uncovered mid-staff
    |o| breve whose handwritten letter above it was unread or omitted: `heads` before without_breves(), `kept` after."""
    if not BREVE_START or not letters:
        return letters
    space = layers['space']
    taken = [head for head in heads if not any(head is other for other in kept)]
    has_letters = any(letters.values())
    allow_mid_breve = has_letters and not layers.get('crisp_page', False)
    out, last = {}, None
    for index in sorted(letters):
        marks = list(letters[index])
        for breve in sorted((head for head in taken if head['staff'] == index), key=lambda head: head['cx']):
            if any(-BREVE[0] * space <= breve['cx'] - mark['x'] <= BREVE[1] * space for mark in marks):
                continue      # a breve under its letter
            is_start = (
                not any(other['staff'] == index and other['cx'] < breve['x0'] for other in kept)
                and not any(mark['x'] < breve['cx'] for mark in marks)
            )
            place = int(round(breve['place']))
            if is_start:
                if last is None or last.get('unison') or last['place'] == place:
                    if not (allow_mid_breve and last is None and is_bare_breve(layers, breve)):
                        continue
            elif not (allow_mid_breve and is_bare_breve(layers, breve)):
                continue
            box = {name: breve[name] for name in ('x0', 'x1', 'y0', 'y1', 'cx', 'cy')}
            marks.append({'x': breve['cx'], 'place': place, 'voice': 1, 'length': Fraction(4), 'stem_x': None,
                          'head': dict(box, hollow=True, stems=[], tails={}, staff=index, letter='breve', place=place)})
        marks.sort(key=lambda m: m['x'])
        out[index] = marks
        if marks:
            last = marks[-1]
    return out
