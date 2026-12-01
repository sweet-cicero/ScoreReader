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

from .music import MIDDLE, STEPS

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
    # Italic / forward-slanted capital ison letters (e.g. italic E, D): gently deskew top-left relative to bottom.
    for sh in (0.18, 0.28):
        pad = int(np.ceil(sh * h)) + 2
        deskewed = np.zeros((h, w + pad), dtype=bool)
        for y in range(h):
            dx = int(round(sh * y))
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

    if len(holes) == 1 and 0.3 <= holes[0][1] <= 0.7 and holes[0][2] >= 0.35 and band(right, 0.25, 0.75).min() >= 0.8 \
            and (stem or holes[0][0] >= 0.03
                 or (HEAVY_SLIT and holes[0][0] >= HEAVY_SLIT and holes[0][2] >= HEAVY[0] and upright())):
        # D: the bowl closes the right side from top to bottom, and its right corners are round. At the left it has
        # corners; or, in a heavy face with long serifs, the stem stands upright left of the closed-in paper, which
        # the serifs push to the right.
        if (corners or (holes[0][2] >= HEAVY[0] and upright())) \
                and min(band(right, 0.0, 0.06).max(), band(right, 0.94, 1.0).max()) <= 0.92:
            return 'D'
        return None
    if len(holes) == 1 and holes[0][0] <= 0.2 and 0.3 <= holes[0][2] <= 0.7 and holes[0][1] <= 0.75 and not stem:
        # A: a point at the top, two feet at the bottom, the bar closes the paper between its legs.
        peak = band(right, 0.0, 0.15).max() - band(left, 0.0, 0.15).min()
        if peak <= 0.6 and band(count, 0.8, 1.0).max() >= 2 and band(left, 0.0, 0.15).min() >= 0.2:
            return 'A'
        return None
    if holes:
        return None
    # U: two strokes side by side from the top over more than half of the height, one bowl at the bottom.
    upper = band(count, 0.05, 0.6) == 2
    if upper.mean() >= 0.85 and np.median(band(left, 0.05, 0.6)) <= 0.3 and np.median(band(right, 0.05, 0.6)) >= 0.7 \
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
    if not round_left or top < 0.75 or bottom < 0.75 or wide < 0.6 * high:
        return None
    if band(right, 0.25, 0.45).min() <= 0.55:
        lower = band(right, 0.62, 0.8)
        if lower.min() >= 0.8 and band(count, 0.62, 0.8).max() >= 2:
            return 'G'
        if band(right, 0.4, 0.6).max() <= 0.55 and band(count, 0.4, 0.6).max() == 1:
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
        if not max(staff['x0'] - space, after) <= x <= staff['x1'] or max(high, wide) < 0.25 * space or y == 0 \
                or y + high >= ink.shape[0]:
            continue      # a piece that the band cuts at its top belongs to the line above, at its foot to the staff
        if high > HIGH[1] * space or wide > WIDE[1] * HIGH[1] * space:
            continue      # a slur, a pencil stroke
        if any(band['top'] <= y + first + high / 2 <= band['bottom'] and band['x0'] <= x <= band['x1']
               for band in layers.get('words') or []):
            continue      # the words of the line above
        pieces.append({'x0': x, 'x1': x + wide - 1, 'y0': y, 'y1': y + high - 1, 'label': label})
    pieces.sort(key=lambda piece: piece['x0'])
    words: list[list[dict]] = []
    for piece in pieces:
        near = [word for word in words if piece['x0'] - max(other['x1'] for other in word) <= WORD * space
                and min(piece['y1'], max(other['y1'] for other in word)) - max(piece['y0'], min(other['y0'] for other in word)) >= -0.3 * space]
        if near:
            near[-1].append(piece)
        else:
            words.append([piece])
    named = []
    for word in words:
        head = next((piece for piece in word if piece['y1'] - piece['y0'] + 1 >= FLAT * space), word[0]) if FLAT_HEAD else word[0]
        high, wide = head['y1'] - head['y0'] + 1, head['x1'] - head['x0'] + 1
        letter = None
        if HIGH[0] * space <= high <= HIGH[1] * space and WIDE[0] * high <= wide <= WIDE[1] * high:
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
        # A mark stands alone: a letter in a row of words is a word.
        beside = [max(other['x0'] - word['x1'], word['x0'] - other['x1']) for other in named
                  if other is not word and other['mark'] is None and other['y1'] - other['y0'] + 1 >= 0.6 * space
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


def _bar(layers: dict, x_from: int, x_to: int, row: float) -> bool:
    """Whether a column from x_from to x_to holds a bar of a breve through the row (see BREVE)."""
    space, ink = layers['space'], layers['bare']
    best = None
    near = int(0.25 * space)
    for x in range(max(0, x_from), min(ink.shape[1], x_to + 1)):
        column = ink[:, x] > 0
        y = int(round(row))
        found = next((yy for d in range(near + 1) for yy in (y - d, y + d) if 0 <= yy < len(column) and column[yy]), None)
        if found is None:
            continue
        top = bottom = found
        while top - 1 >= 0 and (column[top - 1] or (top - 2 >= 0 and column[top - 2])):
            top -= 1
        while bottom + 1 < len(column) and (column[bottom + 1] or (bottom + 2 < len(column) and column[bottom + 2])):
            bottom += 1
        if bottom - top + 1 > BREVE[5] * space:
            continue
        over = min(row - top, bottom - row)
        if best is None or over > best[0]:
            best = (over, bottom - top + 1)
    return best is not None and BREVE[6] * space <= best[1] <= BREVE[7] * space and best[0] >= BREVE[8] * space


def is_breve(layers: dict, head: dict) -> bool:
    """Whether a hollow head is a breve: a bar at each side of its inside (see BREVE)."""
    space = layers['space']
    box = (slice(head['y0'], head['y1'] + 1), slice(head['x0'], head['x1'] + 1))
    inside = (layers['holes'][box] > 0).astype(np.uint8)
    count, _, stats, centres = cv2.connectedComponentsWithStats(inside, connectivity=8)
    if count < 2:
        return False
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    left = head['x0'] + int(stats[big, cv2.CC_STAT_LEFT])
    right = left + int(stats[big, cv2.CC_STAT_WIDTH]) - 1
    row = head['y0'] + float(centres[big][1])
    return _bar(layers, left - int(BREVE[4] * space), left - int(BREVE[3] * space), row) \
        and _bar(layers, right + int(BREVE[3] * space), right + int(BREVE[4] * space), row)


def _stroke(layers: dict, edge: int, step: int, row: float) -> bool:
    """Whether an upright stroke of its own stands beside the inside of a hollow head, outward (step -1 or 1) from the
    edge of the inside (see BREVE_BARE)."""
    space, ink = layers['space'], layers['bare']
    _, over, least, most, far, thin = BREVE_BARE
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


def is_bare_breve(layers: dict, head: dict) -> bool:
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

    out = []
    for head in heads:
        inside = head['hollow'] or BREVE_FILLED
        if inside and any(not mark.get('unison') and -BREVE[0] * space <= head['cx'] - mark['x'] <= BREVE[1] * space
                         and abs(head['place'] - mark['place']) <= BREVE[2] for mark in letters.get(head['staff'], [])) \
                and is_breve(layers, head):
            if BREVE_SEEN is not None:
                BREVE_SEEN.append({'kind': 'letter', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
            continue
        if named and inside and (not head['stems'] or filled_mate(head)) and is_bare_breve(layers, head):
            if BREVE_SEEN is not None:
                BREVE_SEEN.append({'kind': 'bare', 'hollow': head['hollow'], 'x': head['cx'], 'y': head['cy'], 'staff': head['staff']})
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


def start_breves(layers: dict, heads: list[dict], kept: list[dict], letters: dict[int, list[dict]]) -> dict[int, list[dict]]:
    """The letters of each staff, with an ison mark for each breve at the start of a staff that names another note than
    the last letter before it (see BREVE_START): `heads` before without_breves(), `kept` after it."""
    if not BREVE_START or not letters:
        return letters
    space = layers['space']
    taken = [head for head in heads if not any(head is other for other in kept)]
    out, last = {}, None
    for index in sorted(letters):
        marks = list(letters[index])
        for breve in sorted((head for head in taken if head['staff'] == index), key=lambda head: head['cx']):
            if any(other['staff'] == index and other['cx'] < breve['x0'] for other in kept):
                continue      # the melody began before it: no start of the staff
            if any(-BREVE[0] * space <= breve['cx'] - mark['x'] <= BREVE[1] * space for mark in marks):
                continue      # a breve under its letter
            if any(mark['x'] < breve['cx'] for mark in marks):
                continue      # a letter before it on its staff
            place = int(round(breve['place']))
            if last is None or last.get('unison') or last['place'] == place:
                continue
            box = {name: breve[name] for name in ('x0', 'x1', 'y0', 'y1', 'cx', 'cy')}
            marks.insert(0, {'x': breve['cx'], 'place': place, 'voice': 1, 'length': Fraction(4), 'stem_x': None,
                             'head': dict(box, hollow=True, stems=[], tails={}, staff=index, letter='breve', place=place)})
        out[index] = marks
        if marks:
            last = marks[-1]
    return out
