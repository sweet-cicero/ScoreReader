"""Reads the ties: an arc from one head to the next head of the same pitch. No model is used.

A tie is a thin bow. It begins close beside its first head and ends close before its second head, at their height,
and between them it leaves the straight way to one side only. It is followed column by column on the ink without
the staff lines; where it lies in a staff line it cannot be seen, and it is taken to go on there.

A slur looks the same. Between two heads of one pitch with no other note of their voice between them, a slur is a
tie. A slur over more notes passes its inner notes at a distance and ends farther on: it is no tie.
"""
from __future__ import annotations

import cv2
import numpy as np

TIE_FAR = 40.0          # the two heads of a tie stand at most this many staff spaces apart (0: ties are not read)
TIE_LEAST = 1.3         # and at least this many, from edge to edge: the bow needs room
TIE_THIN = 0.4          # the bow is at most this thick, in staff spaces
TIE_BOLD = 0            # 0.65: a print with bold bows: where no bow of thin ink is found, a bow up to this thick counts.
#                         Off: alone it gained 12 notes on all of LitChoir and lost 10 (1 and 0 on the clean copies); the
#                         bold bows of the print that it was written for are found without it.
TIE_SWELL = (0.65, 0.6, 4.0)   # a bow that swells in its middle (None: off): where the thin ink of a way shows in the second
#                         share of its columns or more and still leaves too many columns open, the way is followed again
#                         with ink up to the first number of staff spaces thick. An engraved bow is thin at its ends and
#                         fat in its middle; a bow that is bold from end to end is not taken (see TIE_BOLD). The way is
#                         the third number of staff spaces long or more: a short bow of a print is thin, and a short
#                         fat stroke between two heads of a copy by hand is the end of a slur, an accent or the bow
#                         under a syllable (of 15 such ways on LitChoir's pages the 6 false ones were at most 3.3
#                         long, and 7 of the 9 true ones 4.4 or more).
TIE_SIDE = 0.9          # it begins and ends at most this many staff spaces from the heads, sideways
TIE_HIGH = 1.4          # and at most this many staff spaces over or under their middle
TIE_GAP = 0.5           # it may break for this many staff spaces
TIE_EDGE = 0.2          # a bow that runs along another stroke (a tie over a slur that touches it): where the thin ink in its
#                         column is thicker by at least this many staff spaces than the bow was in its last column alone,
#                         and the bow comes in at one edge of it, the bow keeps to that edge, as thick as it was alone (a
#                         bow that swells grows by a pixel at a time). Not where a staff line runs in the rows of the band
#                         within half a staff space: a bow that runs into a line goes on in it. Six ties on LitChoir's pages,
#                         none on the fresh set; one of them ends at a false head that the bow and a bar line make
#                         (blessed-be-bortniansky--s2). None: off: the way follows the middle of the band, and the bow is
#                         flattened
TIE_SEEN = (0.6, 0.9)   # its ink shows in this share of the columns; its ink or a staff line that hides it in this share
TIE_BOW = (0.2, 3.5)    # the bow is at least and at most this many staff spaces high
TIE_FLAT = (0.15, 0.9, 0.6)   # a short tie between two heads that stand close hides its ends under the heads, and what
#                         shows of it is flatter: a way whose ink shows in this share of its columns or more is a bow from
#                         this height on, if it begins and ends this many staff spaces or more over or under the middles
#                         of the heads (two ledger lines that touch run on at the height of the heads) (None: off)
TIE_APART = (1.0, 0.15, 0.7, 0.4, 0.25)   # a short bow that stands free between its two heads (None: off): its ink shows
#                         without a break for this many staff spaces or more, then paper shows for this many or more,
#                         and the way goes on for at most this many in the ink at the second head (the end of its
#                         ledger line). The bow stands in the middle: the paper before it and the paper after it differ
#                         by at most this many staff spaces. The two heads stand at one height on the page, at
#                         most this many staff spaces apart: such a bow between two heads a step apart is a slur,
#                         and one of the heads can be read a step off.
TIE_RIM = 'even'        # thin ink is the ink without its thick blobs. The opening that finds the blobs lies one pixel
#                         low where the limit is an even number of pixels, and the top row of every blob is then left
#                         over as thin ink: a bold bow is followed along its upper edge. 'even': on those pages, as it
#                         always was; 'all': on every page; None: on no page. The flat bow of TIE_FLAT is followed on
#                         the thin ink without any such row: the upper edge of a head is a flat bow too
TIE_EVEN = 1.0          # its highest place lies in the middle part: the two ends differ by at most this many bow heights
TIE_SMOOTH = 0.35       # and it leaves the curve of a bow by at most this share of its height
TIE_PARTNER = (0.5, 1.8)  # a whole note has the voice that the note in its column has not: a note with a stem at most
#                         this many staff spaces from it along the staff, or beside it (at most a second away) at most
#                         this many (None: a whole note has no voice)
TIE_COLUMN = 1.0        # a chord is tied note by note: a head in the column of the second head (their middles at most
#                         this many staff spaces apart) and of its voice is not between the two heads of a tie (0: off)
TIE_SHARED = True       # ... and so does a head there that two voices share (a stem up and a stem down), beside a head of
#                         one of them (False: off)
TIE_BOTH = 0.5          # a head that two voices share (a stem up and a stem down) is tied twice, with a bow over and a
#                         bow under: the second bow ends at the other voice's head of the same place, which stands
#                         beside the first bow's second head, at most this many staff spaces from it (0: off)
TIE_UNDER = True        # a bow that runs into a staff line and comes out at its other side: while no ink shows, the staff
#                         line within the reach of the search hides it, not only the line at the bow's last row
TIE_DIP = (0.3, 0.1, 2.8, 0.15)   # a bow that lies in a staff line for a long part (None: off): its ink shows in this share
#                         of its columns or more, under TIE_SEEN, and over the longest part where it does not show, the
#                         curve through the ink that shows lies at most this many staff spaces from the staff line. A bow
#                         dips into the line and comes out of it; other ink at two heads does not point at the line.
#                         Only a bow of this many staff spaces or longer: between two near heads a number of the time
#                         signature, a flat or a stroke of the hand shows as much ink beside a line. And its ink shows
#                         over this many staff spaces or more at each side of that part: the bow comes out of the line.
TIE_ENDS = (0.5, 0.3, 0.45, 3.0, 0.9)   # a bow that begins and ends inside a staff line (None: off): its ink shows only
#                         in its middle, from the first to the last stretch of ink of the second number of staff spaces
#                         or longer, which begins and ends at least the first number of staff spaces from the heads,
#                         takes the third share of the room between the heads or more and the fourth number of staff
#                         spaces or more, and shows in the last share of its columns. Before and after the middle the
#                         lines hide the bow (the way holds as little paper as TIE_SEEN allows), and after it the line
#                         goes on to the second head. TIE_SEEN wants the ink in 60 % of the columns, and TIE_TO_LINE
#                         lets the line hide 1.5 staff spaces before the second head: in pascha-angel-cried--s2 the
#                         lines hide 39 % of one such tie, and the other runs into the line 2.4 staff spaces before its
#                         head. A census of every pair of heads on LitChoir's scan pages whose way is turned down
#                         although a stretch of its ink shows at least half a staff space from each head (363 pairs): 7
#                         have such a middle, 5 of them bows and all ties (3 tied already by another way) and 2 flat
#                         ties that one print breaks at its bar line, which are no bow; every other pair takes 0.43 of
#                         the room at most (0.35 where its middle is longer than 1.3 staff spaces), or shows its ink in
#                         0.85 of its middle or less (a line in pencil from a head to the next chord).
TIE_FROM_LINE = True    # a bow may begin in a staff line beside its head: it is followed from the line (False: off)
TIE_TO_LINE = (1.5, 3.5)   # a bow may end in a staff line beside its head too: where its ink runs into a line and the line
#                         goes on to the head, the bow's last ink may lie this many staff spaces before the head, and the
#                         way that was followed is this many times as long as the part that the line hides: a short
#                         stroke beside a head that ends in a line is no bow (None: off)
TIE_BAR = (1.6, 1.0, 0.35, 0.95, 0.4, 1.7)   # a tie over a bar line that the print ends at the bar line (None: off): an
#                         upright line that fills the staff from its top line to its bottom line (in the fourth share of
#                         those rows or more), at no stem (the last number of staff spaces from each), stands at most the
#                         first number of staff spaces before the second head and at least the second number after the
#                         first head; the way is cut at the bar line, its ink reaches to within the third number of staff
#                         spaces of it, and the part before the bar line is a bow that ends at most the last number of staff
#                         spaces over or under the second head's middle (TIE_BAR_SEEN: a census)
TIE_BAR_SEEN = None
TIE_BAR_PAST = (0.4, 1.0, 0.35, 0.2, 0.15, 0.25)   # the bow of TIE_BAR goes on past the bar line in no column (None: off):
#                         in the columns from the first to the second number of staff spaces past the bar line's right
#                         edge (and the fifth number before the second head), in the rows the third number around the
#                         row where the bow meets the bar line, without the fourth number around each staff line, ink
#                         stands in less than the last share of the columns. One print ends its ties at the bar line
#                         (communion-lords-prayer: 0.0); the slurs that an engraving draws between two notes of one
#                         pitch over a bar line go on to the second head (1.0), and the hymn sings them as two notes.
#                         A bow that goes on in the rows of a staff line is not seen.
TIE_ROUND = True        # a head between the two heads is of another voice by its place on the staff, not by where its ink lies
TIE_LINE = (0.4, 0.07, 0.2, 2.0, 0.7, 1.6)   # a flat tie that lies in a staff line (None: off): the line is fatter in a
#                         run of columns that is this share of the way between the two heads; fatter by this many
#                         staff spaces; at most this share of the columns is crossed by a stem or a bar line; the
#                         run is this many staff spaces long or more; this share of its columns is fat; the line lies
#                         at most this many staff spaces from the middle of the heads
TIE_BESIDE = 2.0         # (TIE_LINE) and the lens is fatter than the same line beside the two heads (this many staff
#                          spaces at each side, the fatter side) by as much as it must be fatter than the staff's lines:
#                          a scan that prints one line thick all along has no lens. Of the 33 flat ties of LitChoir's
#                          pages, the 8 where no bow is printed are no fatter than the line beside them, and the others 3
#                          to 9 pixels fatter; the fresh set's 5 are 3 or 4 (None: off)
TIE_WORD = (5, 0.5, 6.5, 2.0, 0.3, 0.5, 0.45, 0.4)   # a page whose bows join the syllables of a word (None: off). A tied note
#                         takes no syllable. Where at least [0] ties of a page end over the beginning of a syllable (the
#                         ties of a chord count once), and these are at least this share [1] of its ties that have words,
#                         they are no ties: the print draws a bow from syllable to syllable. The words of a staff are the
#                         nearest band of words under it, at most [2] staff spaces away. A syllable begins from [3] staff spaces left of
#                         the middle of the second head to [4] right of it and is at least [5] wide; its letters stand at
#                         most [6] apart, and a letter's column has ink over [7] staff spaces of rows (a hyphen and a
#                         line under the words are flat). A syllable of one letter is half a staff space wide or more:
#                         0.7 left "a" (0.6) and "li" (0.69) of triodion-meatfare out, whose bows from syllable to syllable
#                         were then read as ties. Of the groups of letters that begin in that room under the ties of
#                         LitChoir's pages and are under 0.7 wide, the others are pieces of a word that a gap of paper
#                         parts (0.26 at most), a stem through the words (0.42) and the 3 of a triplet (0.67, on pages where
#                         the rule does not act); no page acts otherwise from 0.3 to 0.6.
TIE_BREAK = (3.0, 0.45, 1.8, 1.0, 0.4, 0.6, 1.0, 0.9, 0.5)   # a tie over the end of a line (None: off): a bow leaves the last
#                         note of its voice, is this many staff spaces long or more, shows its ink in this share of its
#                         columns, ends at most this far before the end of the staff and moves at most this far up or
#                         down; or a short one (this long, this share of ink, ending this near the end) with a bow
#                         that comes to the first note of the next line (this long, this share of ink). The first note
#                         of that staff in the next system stands at the same place.


TIE_PAGE = (3.0, 0.45, 1.8, 1.0, 0.9, 0.45, 3.0, 2.0)   # a tie over the end of a page (None: off): on the last system of a page one
#                         bow leaves the last note of its voice (this many staff spaces long or more, its ink in this
#                         share of its columns, ending at most this far before the end of the staff, moving at most this
#                         far up or down): the note gets 'tie_start', and the reader hands its staff and place on to
#                         the next page of the hymn. There the first note of that staff at that place gets 'tie_stop'
#                         when a bow comes to it (this long, this share of ink, looked for over this many staff spaces
#                         before the note: the bow begins after the time signature) and the note stands at most this
#                         many staff spaces after the first note of the system. A page that is read alone marks the
#                         leaving half only: the ink before a first note (clef, key, time) looks like a short bow.
TIE_BREAK_BOTH = (0.3, 0.5)   # a head that two voices share (a stem up and a stem down) is tied twice over the end of a line
#                         too (None: off): the next line sets the two voices side by side where their notes differ in
#                         length, and the head of the other voice that begins at most [0] staff spaces inside the first
#                         one's box and [1] after it, at the same place, is tied when a bow comes to it as well
TIE_BREAK_LINE = 0.5     # the long bow over the end of a line may begin in a staff line beside its head: the line hides
#                         its first part (None: off). Such a bow ends at the end of the staff: its way stops this many
#                         staff spaces or more before the column to which it is followed, one staff space past the
#                         staff. Ink that goes on past the lines is no bow that a line hid (a pen lay on one page).


TIE_SOFT = (0.1, 1.0, 0.3, 0.3)   # a bow in pencil between two printed heads is no tie (None: off). Of the columns where the
#                         bow's ink shows and no staff line lies within 3 px, under the first share hold black ink at the
#                         bow (layers.BLACK; 2 px over and under its row), and these columns are the second number of staff
#                         spaces or more. The two heads are print: black in the third share of their ink or more, and so
#                         are the lines of the staff along the bow, in the last share of their ink or more. (Of the 298
#                         bows that LitChoir's scan pages read a tie from, one is such a bow, a phrase mark in pencil
#                         with black in 0.07 of its columns; the others hold black in 0.4 or more, but for the ties of
#                         one grey copy, whose staff lines hold no black either. A rule for one case.)


def _soft_bow(layers: dict, way: dict, x: int, one: dict, two: dict) -> bool:
    """Is the bow `way`, followed from the column x, a line in pencil between two printed heads (TIE_SOFT)?"""
    ink, black, lines = layers['ink'], layers['black'], layers['lines']
    height = ink.shape[0]
    clear = dark = 0
    for number, (row, shown) in enumerate(zip(way['rows'], way['shown'])):
        row, column = int(round(row)), x + number
        if not shown or column >= ink.shape[1] or lines[max(0, row - 3):min(height, row + 4), column].any():
            continue
        clear += 1
        dark += bool(black[max(0, row - 2):min(height, row + 3), column].any())
    staff = layers['staves'][one['staff']]
    if clear < TIE_SOFT[1] * staff['space'] or dark >= TIE_SOFT[0] * clear:
        return False
    for head in (one, two):
        y0, x0, y1, x1 = max(0, int(head['y0'])), max(0, int(head['x0'])), int(head['y1']) + 1, int(head['x1']) + 1
        if float(black[y0:y1, x0:x1].sum()) < TIE_SOFT[2] * float(ink[y0:y1, x0:x1].sum()):
            return False
    top, bottom = max(0, int(staff['rows'][0]) - 3), min(height, int(staff['rows'][4]) + 4)
    line = lines[top:bottom, x:x + len(way['rows'])] > 0
    return float(black[top:bottom, x:x + len(way['rows'])][line].sum()) >= TIE_SOFT[3] * max(1, int(line.sum()))


def _follow(thin: np.ndarray, lines: np.ndarray, x: int, y: float, last: int, space: float,
            thick: float | None = None) -> dict | None:
    """Follows thin ink from (x, y) toward the column `last`, to where it breaks off: {'rows': the bow's row in each
    column, 'shown': whether its ink was seen there, 'seen', 'hidden' (how many columns of each), 'end': the last
    column with ink}, or None when there is no ink to follow."""
    height = thin.shape[0]
    most = int(round((thick or TIE_THIN) * space)) + 1
    rows, kinds, gap, blind = [], [], 0, 0
    own, along, alongs = None, False, 0    # how thick the bow's own ink was in the last column where it ran alone (TIE_EDGE)
    for column in range(x, last + 1):
        reach = int(min(0.8 * space, 3 + 0.5 * blind))
        low, high = max(1, int(round(y)) - reach), min(height - 1, int(round(y)) + reach + 1)
        found = np.nonzero(thin[low:high, column])[0]
        kind = None
        if len(found):
            row = int(found[np.argmin(np.abs(found + low - y))]) + low
            top = bottom = row
            while top > 0 and thin[top - 1, column]:
                top -= 1
            while bottom + 1 < height and thin[bottom + 1, column]:
                bottom += 1
            if bottom - top + 1 <= most:
                size = bottom - top + 1
                side = int(round(0.5 * space))
                if TIE_EDGE and own is not None and (size - own >= TIE_EDGE * space or (along and size > own + 1)) \
                        and not lines[top:bottom + 1, max(0, column - side):column + side + 1].any():
                    # The bow runs along another stroke and is one band of ink with it: the bow keeps to the side of
                    # the band where it came in, as thick as it was alone, until the band is no thicker than the bow.
                    along = True
                    alongs += 1
                    y = top + (own - 1) / 2 if y - top <= bottom - y else bottom - (own - 1) / 2
                else:
                    along = False
                    y = (top + bottom) / 2
                    own = size
                kind = 'seen'
                gap = blind = 0
        if kind is None:
            row = int(round(y))
            blind += 1
            if lines[low:high, column].any() if TIE_UNDER else lines[max(0, row - 1):row + 2, column].any():
                kind = 'hidden'
            else:
                kind = 'gap'
                gap += 1
                if gap > TIE_GAP * space:
                    break
        rows.append(y)
        kinds.append(kind)
    # The way ends where its ink was seen last. After it, a staff line may hide the bow up to the head ('tail': for
    # how many columns, when no paper shows there).
    tail = 0
    while kinds and kinds[-1] != 'seen':
        tail = tail + 1 if kinds[-1] == 'hidden' and tail is not None else None
        kinds.pop()
        rows.pop()
    if kinds.count('seen') < 2:
        return None
    return {'rows': np.array(rows), 'shown': np.array([kind == 'seen' for kind in kinds]), 'seen': kinds.count('seen'),
            'hidden': kinds.count('hidden'), 'end': x + len(kinds) - 1, 'tail': tail or 0, 'along': alongs,
            'hide': np.array([kind == 'hidden' for kind in kinds])}


def _apart(way: dict, x: int, first: int, last: int, space: float) -> bool:
    """Is the way that was followed from the column `x` a short bow that stands free between its heads (TIE_APART)?
    The heads' columns end at `first` and begin again at `last`. The bow is the first part of the way, up to where
    paper shows; what follows the paper is the ink at the second head."""
    shown = way['shown']
    breaks = np.nonzero(~shown)[0]
    if not len(breaks) or way['hidden']:
        return False
    cut = int(breaks[0])
    paper = len(breaks)
    if breaks[-1] - cut + 1 != paper:
        return False            # more than one break
    after = len(shown) - cut - paper
    before_bow, after_bow = x - first, last - (x + cut - 1)
    if cut < TIE_APART[0] * space or paper < TIE_APART[1] * space or after > TIE_APART[2] * space \
            or abs(before_bow - after_bow) > TIE_APART[3] * space:
        return False
    return _is_bow({'rows': way['rows'][:cut], 'shown': shown[:cut], 'seen': cut}, space)


def _thin(bare: np.ndarray, height: int) -> tuple[np.ndarray, np.ndarray]:
    """The thin ink of a page, for the bows: the ink without the blobs that are `height` pixels high or more, column
    by column. Twice: with the top row of the blobs where TIE_RIM asks for it, and without it."""
    kernel = np.ones((height, 1), np.uint8)
    worn = cv2.erode(bare, kernel, anchor=(0, height // 2))
    tall = cv2.dilate(worn, kernel, anchor=(0, height - 1 - height // 2))
    core = bare & (1 - tall)
    if TIE_RIM == 'even':
        # OpenCV's opening, as it always was: with an even height its result lies one pixel low.
        return bare & (1 - cv2.morphologyEx(bare, cv2.MORPH_OPEN, kernel)), core
    if TIE_RIM == 'all':
        rim = tall.copy()
        rim[1:] &= 1 - tall[:-1]
        return core | rim, core
    return core, core


def _is_bow(way: dict, space: float, flat: bool = False, full_count: int | None = None) -> bool:
    """Is the way that was followed one smooth bow? The curve of a bow (a parabola) is laid through the rows where
    ink was seen: it is high enough, its highest place is in the middle part, and the ink stays close to it. A
    straight line with a hook at its end, and a line with a mark on it, are no bow. `flat`: the way begins and ends
    under or over the heads, so that it may be flatter where all of it shows (see TIE_FLAT)."""
    count = len(way['rows'])
    if way['seen'] < 8:
        return False
    total = full_count if full_count and full_count >= count else count
    along = np.linspace(-1.0, 1.0, total)[:count][way['shown']]
    rows = way['rows'][way['shown']]
    bend, lean, level = np.polyfit(along, rows, 2)
    rest = float(np.sqrt(np.mean((rows - (bend * along ** 2 + lean * along + level)) ** 2)))
    high = abs(bend)
    least = TIE_FLAT[0] if TIE_FLAT and flat and way['seen'] >= TIE_FLAT[1] * count else TIE_BOW[0]
    return least * space <= high <= TIE_BOW[1] * space and abs(lean) <= TIE_EVEN * high + 0.2 * space \
        and rest <= TIE_SMOOTH * high + 0.04 * space


def _dips(way: dict, lines: np.ndarray, x: int, space: float) -> bool:
    """Does the way that was followed from the column `x` lie in a staff line where its ink does not show (see
    TIE_DIP)? The curve of a bow is laid through the rows where ink was seen; over the longest part without ink it
    stays at the staff line."""
    shown = way['shown']
    count = len(shown)
    if way['seen'] < 8:
        return False
    best, at = (0, 0), 0
    while at < count:
        if shown[at]:
            at += 1
            continue
        end = at
        while end < count and not shown[end]:
            end += 1
        if end - at > best[1]:
            best = (at, end - at)
        at = end
    if not best[1]:
        return False
    if min(int(np.sum(shown[:best[0]])), int(np.sum(shown[best[0] + best[1]:]))) < TIE_DIP[3] * space:
        return False
    along = np.linspace(-1.0, 1.0, count)
    bend, lean, level = np.polyfit(along[shown], way['rows'][shown], 2)
    away = []
    for number in range(best[0], best[0] + best[1]):
        rows = np.nonzero(lines[:, x + number])[0]
        if not len(rows):
            return False
        away.append(float(np.min(np.abs(rows - (bend * along[number] ** 2 + lean * along[number] + level)))))
    return float(np.mean(away)) <= TIE_DIP[1] * space


def _ends(way: dict, x: int, first: int, last: int, space: float) -> bool:
    """Is the way that was followed from the column `x` a bow that begins and ends inside a staff line (TIE_ENDS)? The
    heads' columns end at `first` and begin again at `last`. Its middle shows as one bow; before it and after it, up to
    the second head, a staff line hides it."""
    shown = way['shown']
    count = len(shown)
    stretches, at = [], 0
    while at < count:
        if not shown[at]:
            at += 1
            continue
        end = at
        while end < count and shown[end]:
            end += 1
        if end - at >= TIE_ENDS[1] * space:
            stretches.append((at, end))
        at = end
    if not stretches or way['end'] + way['tail'] < last - int(round(TIE_SIDE * space)):
        return False
    start, stop = stretches[0][0], stretches[-1][1]
    if min(x - first + start, last - (x + stop) + 1) < TIE_ENDS[0] * space:
        return False
    if stop - start < max(TIE_ENDS[2] * (last - first), TIE_ENDS[3] * space):
        return False
    return float(np.mean(shown[start:stop])) >= TIE_ENDS[4]


def _bar_at(ink: np.ndarray, rows: list[float], low: int, high: int, stems: list[float], space: float) -> int | None:
    """The last column from `low` to `high` where an upright line fills the staff from its top line to its bottom line
    and no stem stands (TIE_BAR): a bar line."""
    top, bottom = int(round(rows[0])), int(round(rows[-1]))
    low, high = max(1, low), min(ink.shape[1] - 2, high)
    if high < low:
        return None
    band = ink[top:bottom + 1, low - 1:high + 2] > 0
    filled = (band[:, :-2] | band[:, 1:-1] | band[:, 2:]).mean(axis=0) >= TIE_BAR[3]
    columns = [low + int(at) for at in np.nonzero(filled)[0]
               if all(abs(low + int(at) - stem) > TIE_BAR[4] * space for stem in stems)]
    return max(columns) if columns else None


def _past_bar(ink: np.ndarray, staff_rows: list[float], bar: int, row: float, end: int, space: float) -> float:
    """The share of the columns past the bar line (TIE_BAR_PAST) that hold ink near the row where the bow meets the bar
    line, outside the rows of the staff lines: a bow that goes on past the bar line to its head. The columns begin the
    first number of staff spaces past the right edge of the bar line and end the second number past it, or the fifth
    number before the second head; the rows are the third number of staff spaces around the bow's row, without the
    fourth number around each staff line."""
    if TIE_BAR_PAST is None:
        return 0.0
    top, bottom = int(round(staff_rows[0])), int(round(staff_rows[-1]))
    edge = bar
    while edge + 1 < ink.shape[1] and (ink[top:bottom + 1, edge + 1] > 0).mean() >= 0.5:
        edge += 1
    left = edge + 1 + int(round(TIE_BAR_PAST[0] * space))
    right = min(edge + 1 + int(round(TIE_BAR_PAST[1] * space)), end - int(round(TIE_BAR_PAST[4] * space)), ink.shape[1])
    if right <= left:
        return 0.0
    near = int(round(TIE_BAR_PAST[3] * space))
    rows = [y for y in range(max(0, int(round(row - TIE_BAR_PAST[2] * space))),
                             min(ink.shape[0], int(round(row + TIE_BAR_PAST[2] * space)) + 1))
            if all(abs(y - line) > near for line in staff_rows)]
    if not rows:
        return 0.0
    return float((ink[rows, left:right] > 0).any(axis=0).mean())


def _to_bar(way: dict, x: int, first: int, last: int, staff_bar: tuple, layers: dict, one: dict, two: dict,
            space: float) -> bool:
    """Is the way that was followed from the column `x` a bow that the print ends at a bar line before the second head
    (TIE_BAR)? The way is cut at the bar line: what it follows past the bar line (the line itself, a staff line, the
    stem of the next note) is no part of the bow."""
    rows_of_staff, stems = staff_bar
    bar = _bar_at(layers['ink'], rows_of_staff, max(first + int(round(TIE_BAR[1] * space)), last - int(round(TIE_BAR[0] * space))),
                  last, stems, space)
    if bar is None:
        return False
    shown, rows, hide = way['shown'], way['rows'], way['hide']
    cut = min(len(shown), bar - x - 1)
    if cut <= 0:
        return False
    seen = np.nonzero(shown[:cut])[0]
    if not len(seen) or bar - (x + int(seen[-1])) > TIE_BAR[2] * space:
        return False
    end = int(seen[-1]) + 1
    part = {'rows': rows[:end], 'shown': shown[:end], 'seen': int(shown[:end].sum()), 'hidden': int(hide[:end].sum())}
    if part['seen'] < TIE_SEEN[0] * end or part['seen'] + part['hidden'] < TIE_SEEN[1] * end:
        return False
    if abs(part['rows'][-1] - two['cy']) > TIE_BAR[5] * space:
        return False
    past = _past_bar(layers['ink'], rows_of_staff, bar, part['rows'][-1], int(two['x0']), space)
    good = _is_bow(part, space) and (TIE_BAR_PAST is None or past < TIE_BAR_PAST[5])
    if TIE_BAR_SEEN is not None:
        TIE_BAR_SEEN.append({'staff': one['staff'], 'one': (round(one['cx']), round(one['cy'])), 'two': (round(two['cx']), round(two['cy'])),
                             'place': round(one['place'], 2), 'bar': bar, 'start': x, 'reach': round((bar - (x + int(seen[-1]))) / space, 2),
                             'long': round(end / space, 2), 'seen': round(part['seen'] / end, 2), 'past': round(past, 2), 'row': round(float(part['rows'][-1])),
                             'bow': bool(good)})
    return good


def _stem_bow(thin: np.ndarray, lines: np.ndarray, one: dict, two: dict, space: float,
              layers: dict | None = None, staff_heads: list[dict] | None = None,
              allow_incoming: bool = False, min_seen: float = 0.88) -> bool:
    """Is there a tie bow on the stem side of two heads that share one stem direction (for example inside a triplet
    or between two polyphonic half notes whose opposing voice forces the tie to the stem tips)?
    Requires an opposing-voice head on the notehead side of both notes (the engraving reason a tie moves to the stem
    side), matching concavity (U-curve below down-stems, arch above up-stems), high visibility, symmetric ends,
    and no thin stroke passing past either head at the bow's height (except an incoming cross-system double-tie
    when `allow_incoming=True` after `_over_break` confirmed a cross-system tie landing on `one`)."""
    ways = {stem['direction'] for head in (one, two) for stem in head['stems']}
    if ways not in ({'down'}, {'up'}) or not one['stems'] or not two['stems']:
        return False
    bar_between = False
    if not allow_incoming and one['hollow'] and layers is not None and 'staves' in layers:
        st_b = layers['staves'][one['staff']]
        r0_b, r4_b = int(round(st_b['rows'][0])), int(round(st_b['rows'][4]))
        bx0_b = max(0, int(round(one['x1'] + 0.35 * space)))
        bx1_b = min(layers['bare'].shape[1], int(round(two['x0'] - 0.35 * space)))
        if r4_b > r0_b + 8 and bx1_b > bx0_b + 2:
            col_fill = (layers['bare'][r0_b:r4_b + 1, bx0_b:bx1_b] > 0).mean(axis=0)
            bar_between = bool(col_fill.max() >= 0.85)
    if not allow_incoming and not bar_between and (one['hollow'] != two['hollow']):
        return False
    if allow_incoming and (not one['hollow'] or not two['hollow']):
        return False
    if staff_heads is None:
        return False
    first, last = int(one['x1']) + 1, int(two['x0']) - 1
    both_hollow = bool(one['hollow'] and two['hollow'])
    max_span = 8.5 * space if (allow_incoming or bar_between or both_hollow) else 4.5 * space
    if not TIE_LEAST * space <= last - first <= max_span:
        return False
    down = ways == {'down'}
    other_dir = 'up' if down else 'down'
    for head in (one, two):
        if not any(other is not head and abs(other['cx'] - head['cx']) <= 0.6 * space
                   and ((down and other['cy'] < head['cy']) or (not down and other['cy'] > head['cy']))
                   and any(stem['direction'] == other_dir for stem in other['stems'])
                   for other in staff_heads):
            return False
    height, width = thin.shape
    near = int(round(TIE_HIGH * space))
    if down:
        stem_far = max(stem['end'] for head in (one, two) for stem in head['stems'])
        top = max(0, int(round(max(one['cy'], two['cy']) + near)))
        bottom = min(height, int(round(stem_far + 1.5 * space)) + 1)
    else:
        stem_far = min(stem['end'] for head in (one, two) for stem in head['stems'])
        top = max(0, int(round(stem_far - 1.5 * space)))
        bottom = min(height, int(round(min(one['cy'], two['cy']) - near)) + 1)
    if bottom <= top + 2:
        return False
    pencil = (lambda way, column: _soft_bow(layers, way, column, one, two)) if TIE_SOFT and layers is not None else (lambda way, column: False)
    start_lo = max(0, int(round(one['cx'])))
    start_hi = min(last, first + int(round(1.1 * space)))
    end_lo = max(first, last - int(round(1.1 * space)))
    end_hi = max(start_lo + 1, int(two['x0']) - 2) if down else min(width - 1, int(round(two['cx'])))
    tried = set()
    for column in range(start_lo, start_hi, 2):
        found = np.nonzero(thin[top:bottom, column])[0]
        starts, before = [], None
        for row in found:
            if before is None or row != before + 1:
                starts.append(row + top)
            before = row
        for row in starts:
            if any(abs(row - other) <= 3 for other in tried):
                continue
            way = _follow(thin, lines, column, float(row), end_hi, space)
            if way is None:
                continue
            tried.add(int(round(way['rows'][min(len(way['rows']) - 1, 2)])))
            count = len(way['rows'])
            if way['end'] < end_lo or count < TIE_LEAST * space:
                continue
            if way['seen'] < min_seen * count or way['seen'] + way['hidden'] < TIE_SEEN[1] * count:
                continue
            band_y = int(round(0.25 * space))
            right_pass = thin[max(0, int(way['rows'][-1]) - band_y):min(height, int(way['rows'][-1]) + band_y + 1),
                              min(width, int(two['x1'] + 0.25 * space)):min(width, int(two['x1'] + 0.9 * space))]
            if right_pass.size and right_pass.any(axis=0).mean() >= 0.5:
                continue
            left_pass = thin[max(0, int(way['rows'][0]) - band_y):min(height, int(way['rows'][0]) + band_y + 1),
                             max(0, int(one['x0'] - 0.9 * space)):max(0, int(one['x0'] - 0.25 * space))]
            has_left = bool(left_pass.size and left_pass.any(axis=0).mean() >= 0.5)
            if allow_incoming:
                if abs(float(way['rows'][0] - way['rows'][-1])) > 2.2 * space:
                    continue
                along = np.linspace(-1.0, 1.0, count)[way['shown']]
                rows_v = way['rows'][way['shown']]
                bend, lean, level = np.polyfit(along, rows_v, 2)
                rest = float(np.sqrt(np.mean((rows_v - (bend * along ** 2 + lean * along + level)) ** 2)))
                if (down and bend >= 0) or (not down and bend <= 0):
                    continue
                if not (0.04 * space <= abs(bend) <= TIE_BOW[1] * space and rest <= 0.20 * space):
                    continue
            else:
                if has_left:
                    continue
                if abs(float(way['rows'][0] - way['rows'][-1])) > (0.45 if bar_between else 0.25) * space:
                    continue
                if not _is_bow(way, space):
                    continue
                along = np.linspace(-1.0, 1.0, count)[way['shown']]
                bend = float(np.polyfit(along, way['rows'][way['shown']], 2)[0])
                if (down and bend >= 0) or (not down and bend <= 0):
                    continue
            if pencil(way, column):
                continue
            return True
    return False


def _bow(thin: np.ndarray, lines: np.ndarray, one: dict, two: dict, space: float,
         core: np.ndarray | None = None, swell: np.ndarray | None = None, layers: dict | None = None,
         staff_bar: tuple | None = None, staff_heads: list[dict] | None = None) -> bool:
    """Is there a bow from the head `one` to the head `two`? `core` is the thin ink for the flat bow (TIE_FLAT).
    With `layers`, a bow in pencil is no bow (TIE_SOFT). `staff_bar`: the staff's rows and the columns of its stems,
    for a bow that ends at a bar line (TIE_BAR)."""
    if _way(thin, lines, one, two, space, False, None, swell, layers):
        return True
    if TIE_BAR and staff_bar is not None and layers is not None \
            and _way(thin, lines, one, two, space, False, None, None, layers, staff_bar):
        return True
    if bool(TIE_FLAT) and core is not None and _way(core, lines, one, two, space, True, None, None, layers):
        return True
    return _stem_bow(thin, lines, one, two, space, layers, staff_heads)


def _way(thin: np.ndarray, lines: np.ndarray, one: dict, two: dict, space: float, low: bool,
         thick: float | None = None, swell: np.ndarray | None = None, layers: dict | None = None,
         staff_bar: tuple | None = None) -> bool:
    """Is there a way of thin ink from the head `one` to the head `two` that is a bow? `low`: a flat bow counts.
    `thick`: how thick the bow may be, in staff spaces (TIE_THIN when None). With `layers`, a way in pencil is
    left out (TIE_SOFT)."""
    pencil = (lambda way, column: _soft_bow(layers, way, column, one, two)) if TIE_SOFT and layers is not None else (lambda way, column: False)
    first, last = int(one['x1']) + 1, int(two['x0']) - 1
    if last - first < TIE_LEAST * space:
        return False
    side, high = int(round(TIE_SIDE * space)), int(round(TIE_HIGH * space))
    # Dotted notes and long stemless/hollow ties can start past TIE_SIDE (after the dot or a crossing mark).
    side_start = side
    if one.get('dot'):
        side_start = max(side_start, int(round((TIE_SIDE + (1.35 if last - first >= 6.0 * space else 0.6)) * space)))
    if not one['stems'] and last - first >= 6.0 * space:
        side_start = max(side_start, int(round(1.25 * space)))
    if one.get('hollow') and two.get('hollow') and last - first >= 12.0 * space:
        side_start = max(side_start, int(round(3.0 * space)))
    top = max(0, int(one['cy']) - int(round((TIE_HIGH + 0.2) * space)))
    bottom = min(thin.shape[0], int(one['cy']) + int(round((TIE_HIGH + 0.2) * space)) + 1)
    tried = set()
    for column in range(first, min(last, first + side_start), 2):
        found = np.nonzero(thin[top:bottom, column])[0]
        starts, before = [], None
        for row in found:
            if before is None or row != before + 1:
                starts.append(row + top)
            before = row
        hidden = []
        if TIE_FROM_LINE and column == first:
            # A bow that begins in a staff line beside its head: the line hides its first part.
            before = None
            for row in np.nonzero(lines[top:bottom, column])[0]:
                if before is None or row != before + 1:
                    hidden.append(row + top)
                before = row
            hidden = [row for row in hidden if not any(abs(row - other) <= 3 for other in starts)]
            starts += hidden
        for row in starts:
            far_start = abs(row - one['cy']) > high
            if far_start and low:
                continue
            # A bow that was followed from an earlier column is not followed again.
            if any(abs(row - other) <= 3 for other in tried):
                continue
            way = _follow(thin, lines, column, float(row), last, space, thick)
            if way is None:
                continue
            if far_start and (way['seen'] < 0.92 * len(way['rows']) or abs(way['rows'][-1] - two['cy']) > high):
                continue
            if row not in hidden:       # a way from a staff line may be another bow's: that bow is still followed from its own start
                tried.add(int(round(way['rows'][min(len(way['rows']) - 1, 2)])))
            count = len(way['rows'])
            if staff_bar is not None:
                # Only the cut at a bar line (TIE_BAR): the other tests were asked without it.
                if _to_bar(way, column, first, last, staff_bar, layers, one, two, space) and not pencil(way, column):
                    return True
                continue
            ends = bool(TIE_ENDS) and not low and _ends(way, column, first, last, space)
            # A long, high-visibility bow on a degraded print may break just past a barline slightly before TIE_SIDE.
            long_degraded = (not low and count >= 5.0 * space and way['end'] >= last - int(round(1.20 * space))
                             and way['seen'] >= 0.80 * count and way['seen'] + way['hidden'] >= 0.95 * count)
            if way['end'] < last - side and not long_degraded and not (
                    TIE_TO_LINE and way['end'] + way['tail'] >= last - side
                    and way['end'] >= last - TIE_TO_LINE[0] * space
                    and count >= TIE_TO_LINE[1] * (last - way['end'])) and not ends:
                # A long thin bow that briefly merges with a staff line (making bare slightly thicker than TIE_THIN
                # while staff_lines() leaves lines empty there) breaks off early; re-trace on swell ink.
                if swell is not None and not low and way['seen'] >= TIE_SWELL[2] * space \
                        and way['seen'] + way['hidden'] >= TIE_SEEN[1] * count:
                    fat = _follow(swell, lines, column, float(row), last, space, TIE_SWELL[0])
                    if fat is not None and fat['end'] >= last - side and abs(fat['rows'][-1] - two['cy']) <= high \
                            and fat['seen'] + fat['hidden'] >= TIE_SEEN[1] * len(fat['rows']) \
                            and (fat['seen'] >= TIE_SEEN[0] * len(fat['rows'])
                                 or (TIE_DIP and fat['seen'] >= TIE_DIP[0] * len(fat['rows'])
                                     and len(fat['rows']) >= TIE_DIP[2] * space
                                     and _dips(fat, lines, column, space))) \
                            and _is_bow(fat, space) and not pencil(fat, column):
                        return True
                continue
            high_end = int(round((TIE_HIGH + 0.14) * space)) if (
                not low and layers is not None and layers.get('_handwritten_page')
                and way['seen'] >= 0.90 * count and abs(way['rows'][0] - one['cy']) <= high
            ) else high
            if abs(way['rows'][-1] - two['cy']) > high_end:
                continue
            if way['seen'] + way['hidden'] < TIE_SEEN[1] * count:
                if TIE_APART and not low and abs(one['cy'] - two['cy']) <= TIE_APART[4] * space \
                        and _apart(way, column, first, last, space) and not pencil(way, column):
                    return True
                if swell is not None and not low and way['seen'] >= TIE_SWELL[1] * count \
                        and (count >= TIE_SWELL[2] * space or (TIE_EDGE and way['along'])):
                    # A bow that swells: the same way in ink that may be fatter. And a bow that runs along another
                    # stroke (TIE_EDGE), where the band of the two is fatter than thin ink.
                    fat = _follow(swell, lines, column, float(row), last, space, TIE_SWELL[0])
                    if fat is not None and (count >= TIE_SWELL[2] * space or fat['along']) \
                            and fat['end'] >= last - side and abs(fat['rows'][-1] - two['cy']) <= high \
                            and fat['seen'] + fat['hidden'] >= TIE_SEEN[1] * len(fat['rows']) \
                            and fat['seen'] >= TIE_SEEN[0] * len(fat['rows']) and _is_bow(fat, space) and not pencil(fat, column):
                        return True
                continue
            if way['seen'] < TIE_SEEN[0] * count and not (TIE_DIP and way['seen'] >= TIE_DIP[0] * count
                                                         and count >= TIE_DIP[2] * space
                                                         and _dips(way, lines, column, space)) and not ends:
                continue
            flat = low and min(abs(way['rows'][0] - one['cy']), abs(way['rows'][-1] - two['cy'])) >= TIE_FLAT[2] * space
            full_count = count + way.get('tail', 0) if ends and way.get('tail', 0) > 0 else None
            if not _is_bow(way, space, flat, full_count=full_count) or pencil(way, column):
                continue
            return True
    return False


def _half(thin: np.ndarray, lines: np.ndarray, words: list[dict], head: dict, last: int, space: float,
          in_line: bool = False, high_mult: float = 1.0) -> dict | None:
    """The longest thin way that begins beside a head and goes right, toward the column `last`: {'long' (staff spaces),
    'seen' (the share of its columns with ink), 'togo' (staff spaces from its end to `last`), 'drift' (how far it
    moves up or down)}. None without one, when the ink goes on at the left of the head too (a slur that passes), or
    when it lies in the rows of the words (the line after a syllable). `in_line`: only the ways that begin inside a
    staff line beside the head (see TIE_BREAK_LINE)."""
    first = int(head['x1']) + 1
    reach = TIE_SIDE + 0.8 if head.get('dot') else TIE_SIDE
    side, high = int(round(reach * space)), int(round(TIE_HIGH * high_mult * space))
    top, bottom = max(0, int(head['cy']) - high), min(thin.shape[0], int(head['cy']) + high + 1)
    best = None
    for column in range(first, min(last, first + side), 2):
        found = np.nonzero(thin[top:bottom, column])[0]
        starts, before = [], None
        for row in found:
            if before is None or row != before + 1:
                starts.append(row + top)
            before = row
        if in_line:
            # A bow that begins in a staff line beside its head: the line hides its first part (as TIE_FROM_LINE).
            before, hidden = None, []
            for row in np.nonzero(lines[top:bottom, column])[0] if column == first else []:
                if before is None or row != before + 1:
                    hidden.append(row + top)
                before = row
            starts = [row for row in hidden if not any(abs(row - other) <= 3 for other in starts)]
        for row in starts:
            way = _follow(thin, lines, column, float(row), last, space)
            if way is None:
                continue
            if not in_line:
                # Trim a long blind stretch inside a staff line (for example an incoming bow followed into a clef).
                shown = way['shown']
                blind_run = 0
                cut = None
                for idx, vis in enumerate(shown):
                    if vis:
                        blind_run = 0
                    else:
                        blind_run += 1
                        if blind_run >= 1.5 * space and idx - blind_run + 1 >= 0.5 * space:
                            cut = idx - blind_run + 1
                            break
                if cut is not None:
                    while cut > 0 and not shown[cut - 1]:
                        cut -= 1
                    if int(shown[:cut].sum()) >= 2:
                        way = {
                            'rows': way['rows'][:cut], 'shown': shown[:cut],
                            'seen': int(shown[:cut].sum()), 'hidden': int(way['hide'][:cut].sum()),
                            'end': column + cut - 1, 'tail': 0, 'along': way['along'],
                            'hide': way['hide'][:cut],
                        }
            if best is not None and len(way['rows']) <= best['count']:
                continue
            passing = thin[max(0, int(row - 0.25 * space)):int(row + 0.25 * space) + 1,
                           max(0, int(head['x0'] - 1.0 * space)):max(0, int(head['x0'] - 0.3 * space))]
            if passing.any() or any(band['top'] <= row <= band['bottom'] and band['x0'] <= column <= band['x1'] for band in words):
                continue
            count = len(way['rows'])
            best = {'count': count, 'long': count / space, 'seen': way['seen'] / count, 'togo': (last - way['end']) / space,
                    'drift': abs(float(way['rows'][-1] - way['rows'][0])) / space, 'way': way}
    return best


def _half_stem(thin: np.ndarray, lines: np.ndarray, words: list[dict], head: dict,
               staff_heads: list[dict], last: int, space: float,
               allow_double: bool = False) -> dict | None:
    """Outgoing cross-system tie leaving from the tip of a single-direction stem when an opposing-voice head
    sits on the notehead side (for example a polyphonic half-note chord at a system break)."""
    stems_list = head.get('stems') or ()
    dirs = {s['direction'] for s in stems_list}
    if dirs in ({'up'}, {'down'}):
        down = dirs == {'down'}
        other_dir = 'up' if down else 'down'
        if not any(other is not head and abs(other['cx'] - head['cx']) <= 0.6 * space
                   and ((down and other['cy'] < head['cy']) or (not down and other['cy'] > head['cy']))
                   and any(s['direction'] == other_dir for s in other.get('stems') or ())
                   for other in staff_heads):
            return None
        cand_stems = [stems_list[0]]
    elif allow_double and dirs == {'up', 'down'}:
        cand_stems = list(stems_list)
    else:
        return None
    best = None
    side = int(round(2.0 * space))
    for stm in cand_stems:
        down = stm['direction'] == 'down'
        first = int(round(stm['x'])) + 2
        if down:
            top = max(0, int(round(stm['end'] - 0.6 * space)))
            bottom = min(thin.shape[0], int(round(stm['end'] + 1.2 * space)) + 1)
        else:
            top = max(0, int(round(stm['end'] - 1.2 * space)))
            bottom = min(thin.shape[0], int(round(stm['end'] + 0.8 * space)) + 1)
        for column in range(first, min(last, first + side), 2):
            found = np.nonzero(thin[top:bottom, column])[0]
            starts, before = [], None
            for row in found:
                if before is None or row != before + 1:
                    starts.append(row + top)
                before = row
            for row in starts:
                way = _follow(thin, lines, column, float(row), last, space)
                if way is None:
                    continue
                shown = way['shown']
                blind_run = 0
                cut = None
                for idx, vis in enumerate(shown):
                    if vis:
                        blind_run = 0
                    else:
                        blind_run += 1
                        if blind_run >= 1.5 * space and idx - blind_run + 1 >= 0.5 * space:
                            cut = idx - blind_run + 1
                            break
                if cut is not None:
                    while cut > 0 and not shown[cut - 1]:
                        cut -= 1
                    if int(shown[:cut].sum()) >= 2:
                        way = {
                            'rows': way['rows'][:cut], 'shown': shown[:cut],
                            'seen': int(shown[:cut].sum()), 'hidden': int(way['hide'][:cut].sum()),
                            'end': column + cut - 1, 'tail': 0, 'along': way['along'],
                            'hide': way['hide'][:cut],
                        }
                count = len(way['rows'])
                if best is not None and count <= best['count']:
                    continue
                if way['seen'] + way['hidden'] < 0.75 * count:
                    continue
                passing = thin[max(0, int(row - 0.25 * space)):int(row + 0.25 * space) + 1,
                               max(0, int(head['x0'] - 1.0 * space)):max(0, int(head['x0'] - 0.3 * space))]
                if passing.any() or any(band['top'] <= row <= band['bottom'] and band['x0'] <= column <= band['x1'] for band in words):
                    continue
                best = {'count': count, 'long': count / space, 'seen': way['seen'] / count, 'togo': (last - way['end']) / space,
                        'drift': abs(float(way['rows'][-1] - way['rows'][0])) / space, 'way': way}
    return best


def _explicit_sign_conflict(one: dict, two: dict) -> bool:
    """Return True when both heads carry explicit differing accidentals (cannot be a tie)."""
    s1, s2 = one.get('sign'), two.get('sign')
    return s1 is not None and s2 is not None and s1 != s2


def _over_break(layers: dict, heads: list[dict], thin: np.ndarray, voices: dict) -> list[tuple[dict, dict]]:
    """The ties over the end of a line: (the last head of its voice on a staff, the first head of that staff in the
    next system, at the same place)."""
    space, lines, words, staves = layers['space'], layers['lines'], layers.get('words') or [], layers['staves']
    width = thin.shape[1]
    flipped, flipped_lines = np.ascontiguousarray(thin[:, ::-1]), np.ascontiguousarray(lines[:, ::-1])
    flipped_words = [dict(band, x0=width - 1 - band['x1'], x1=width - 1 - band['x0']) for band in words]
    found = []
    for index, staff in enumerate(staves):
        target = next((number for number, other in enumerate(staves)
                       if other['system'] == staff['system'] + 1 and other['number'] == staff['number']), None)
        if target is None:
            continue
        mine = sorted((head for head in heads if head['staff'] == index), key=lambda head: head['cx'])
        theirs = sorted((head for head in heads if head['staff'] == target), key=lambda head: head['cx'])
        theirs_mir = [
            dict(h, cx=width - 1 - h['cx'], x0=width - 1 - h['x1'], x1=width - 1 - h['x0'],
                 stems=[dict(s, x=width - 1 - s['x']) for s in h.get('stems') or ()])
            for h in theirs
        ]
        for number, one in enumerate(mine):
            place, ways = round(one['place']), voices[id(one)]
            if one.get('tie_start') or any(round(other['place']) == place or (voices[id(other)] & ways)
                                           for other in mine[number + 1:] if other['x0'] - one['x1'] >= 0.5 * space):
                continue
            two_idx = next((ti for ti, other in enumerate(theirs) if round(other['place']) == place), None)
            two = theirs[two_idx] if two_idx is not None else None
            if two is None or two.get('tie_stop') or any(voices[id(other)] & voices[id(two)] for other in theirs
                                                         if two['x0'] - other['x1'] >= 0.5 * space):
                continue
            go = _half(thin, lines, words, one, min(width - 1, int(staff['x1'] + space)), space)
            tied = False
            inside = _half(thin, lines, words, one, min(width - 1, int(staff['x1'] + space)), space, True) \
                if TIE_BREAK_LINE else None
            if inside is not None and inside['togo'] < TIE_BREAK_LINE:
                inside = None
            for way in (go, inside):
                tied = tied or (way is not None and way['long'] >= TIE_BREAK[0] and way['seen'] >= TIE_BREAK[1]
                                and way['togo'] <= TIE_BREAK[2] and way['drift'] <= TIE_BREAK[3])
            if not tied and not layers.get('crisp_page', False) and one.get('hollow') and two.get('hollow') and go is not None:
                if go['long'] >= 1.80 and go['seen'] >= 0.72 and go['togo'] <= 1.20 and go['drift'] <= 0.65:
                    tied = True
            go_stem = None
            if not tied:
                go_stem = _half_stem(thin, lines, words, one, mine, min(width - 1, int(staff['x1'] + space)), space,
                                     allow_double=not layers.get('crisp_page', False))
                if go_stem is not None and go_stem['long'] >= TIE_BREAK[0] and go_stem['seen'] >= TIE_BREAK[1] \
                        and go_stem['togo'] <= TIE_BREAK[2] and go_stem['drift'] <= max(TIE_BREAK[3], 2.2):
                    tied = True
            if not tied and not layers.get('crisp_page', False) and ((len(ways) == 1 and ways == voices[id(two)]) or (ways == {'up', 'down'} and len(voices[id(two)]) == 1)):
                come_stem = _half_stem(
                    flipped, flipped_lines, flipped_words, theirs_mir[two_idx], theirs_mir,
                    width - 1 - int(staves[target]['x0']), space, allow_double=True,
                )
                has_out_hint = (
                    (go is not None and go['long'] >= 0.80 and go['togo'] <= 1.50)
                    or (go_stem is not None and go_stem['long'] >= 0.80 and go_stem['togo'] <= 2.00)
                )
                if come_stem is not None and come_stem['long'] >= 1.45 and come_stem['seen'] >= 0.80 \
                        and come_stem['drift'] <= 1.20 and has_out_hint:
                    tied = True
            if not tied and go is not None and inside is not None \
                    and go['long'] >= TIE_BREAK[0] and go['seen'] >= TIE_BREAK[1] and go['drift'] <= TIE_BREAK[3] \
                    and inside['togo'] <= TIE_BREAK[2] and inside['long'] >= go['long'] \
                    and min(abs(float(go['way']['rows'][-1]) - r) for r in staff['rows']) <= 0.55 * space:
                # Bow runs visibly for >= TIE_BREAK[0] spaces then merges into a staff line through to the barline.
                end_x = min(width - 1, int(staff['x1']))
                if _in_line(layers, one, {'x0': end_x, 'x1': end_x, 'cy': one['cy'], 'stems': one['stems']}, space):
                    tied = True
            come = None
            if not tied and go is not None and go['long'] >= TIE_BREAK[4] and go['seen'] >= TIE_BREAK[5] and go['togo'] <= TIE_BREAK[6]:
                mirror = dict(two, x0=width - 1 - two['x1'], x1=width - 1 - two['x0'], dot=False)
                come = _half(flipped, flipped_lines, flipped_words, mirror, width - 1 - int(staves[target]['x0']), space)
                tied = come is not None and come['long'] >= TIE_BREAK[7] and come['seen'] >= TIE_BREAK[8]
            if not tied and not layers.get('crisp_page', False):
                has_out_strong = (
                    (go is not None and go['long'] >= 0.85 and go['seen'] >= 0.45 and go['togo'] <= 1.35)
                    or (go_stem is not None and go_stem['long'] >= 1.20 and go_stem['seen'] >= 0.70 and go_stem['togo'] <= 3.00)
                )
                is_wide_whole_tail = (
                    one.get('hollow') and not one.get('stems')
                    and two.get('hollow') and not two.get('stems')
                    and float(staff['x1']) - float(one['x1']) >= 4.0 * space
                )
                if has_out_strong or is_wide_whole_tail:
                    if come is None:
                        mirror = dict(two, x0=width - 1 - two['x1'], x1=width - 1 - two['x0'], dot=False)
                        come = _half(flipped, flipped_lines, flipped_words, mirror, width - 1 - int(staves[target]['x0']), space,
                                     high_mult=1.45 if is_wide_whole_tail else 1.0)
                    if has_out_strong and come is not None and come['long'] >= 1.40 and come['seen'] >= 0.75 and come['drift'] <= 0.75:
                        tied = True
                    elif is_wide_whole_tail and come is not None and come['long'] >= 2.20 and come['seen'] >= 0.70 and come['drift'] <= 1.65:
                        tied = True
            if not tied:
                continue
            if tied and not _explicit_sign_conflict(one, two):
                found.append((one, two))
                if TIE_BREAK_BOTH and ways == {'up', 'down'} and len(voices[id(two)]) < 2:
                    for other in theirs:
                        if other is not two and round(other['place']) == place and voices[id(other)] != voices[id(two)] \
                                and -TIE_BREAK_BOTH[0] * space <= other['x0'] - two['x1'] <= TIE_BREAK_BOTH[1] * space \
                                and not other.get('tie_stop'):
                            mirror = dict(other, x0=width - 1 - other['x1'], x1=width - 1 - other['x0'], dot=False)
                            come = _half(flipped, flipped_lines, flipped_words, mirror, width - 1 - int(staves[target]['x0']), space)
                            if not _explicit_sign_conflict(one, other) and come is not None and come['long'] >= TIE_BREAK[7] and come['seen'] >= TIE_BREAK[8]:
                                found.append((one, other))
                            break
    return found


def outgoing(heads: list[dict], part_numbers: list[int], parts: list[list[dict]]) -> list[list[int]]:
    """Include the voice and pitch when a single note confirms the tie in the last bar."""
    result = []
    for head in heads:
        if not head.get('tie_out'):
            continue
        part = part_numbers[head['staff']]
        place = int(round(head['place']))
        item = [part, place]
        if 'resolved_alter' in head:
            item.append(int(head['resolved_alter']))
            last = parts[part][-1]['notes'] if parts[part] else ()
            matches = [n for n in last if n.get('tie_start') and n.get('place') == place
                       and n.get('x') == head['cx'] and n.get('voice') in (1, 2) and 'midi' in n]
            if len(matches) == 1:
                item.extend([int(matches[0]['voice']), int(matches[0]['midi'])])
        result.append(item)
    return result


def _over_page(layers: dict, heads: list[dict], thin: np.ndarray, voices: dict, before: list | None) -> None:
    """The ties over the end of a page (see TIE_PAGE). The last head of its voice on a staff of the last system that
    one long bow leaves toward the end of the staff gets 'tie_start' and 'tie_out'. `before` holds the heads that
    left such a bow on the page before, as (the number of the staff in its system, the place): the first head of
    that staff at that place on the first system gets 'tie_stop' when a bow comes to it."""
    space, lines, words, staves = layers['space'], layers['lines'], layers.get('words') or [], layers['staves']
    width = thin.shape[1]
    systems = [staff['system'] for staff in staves]
    for index, staff in enumerate(staves):
        own = sorted((head for head in heads if head['staff'] == index), key=lambda head: head['cx'])
        if staff['system'] != max(systems):
            continue
        for number, one in enumerate(own):
            place, ways = round(one['place']), voices[id(one)]
            if one.get('tie_start') or any(round(other['place']) == place or (voices[id(other)] & ways)
                                           for other in own[number + 1:] if other['x0'] - one['x1'] >= 0.5 * space):
                continue
            end = min(width - 1, int(staff['x1'] + space))
            ways = [_half(thin, lines, words, one, end, space)]
            if TIE_BREAK_LINE:
                ways.append(_half(thin, lines, words, one, end, space, True))
                if ways[1] is not None and ways[1]['togo'] < TIE_BREAK_LINE:
                    ways[1] = None
            if any(go is not None and go['long'] >= TIE_PAGE[0] and go['seen'] >= TIE_PAGE[1] and go['togo'] <= TIE_PAGE[2]
                   and go['drift'] <= TIE_PAGE[3] and _is_bow(go['way'], space) for go in ways):
                one['tie_start'] = one['tie_out'] = True
    if not before:
        return
    flipped, flipped_lines = np.ascontiguousarray(thin[:, ::-1]), np.ascontiguousarray(lines[:, ::-1])
    flipped_words = [dict(band, x0=width - 1 - band['x1'], x1=width - 1 - band['x0']) for band in words]
    first = min((head['cx'] for head in heads if staves[head['staff']]['system'] == min(systems)), default=0.0)
    for index, staff in enumerate(staves):
        if staff['system'] != min(systems):
            continue
        own = sorted((head for head in heads if head['staff'] == index), key=lambda head: head['cx'])
        incoming: dict[int, int | None] = {}
        for item in before:
            if int(item[0]) == staff['number']:
                pl = int(item[1])
                alt = int(item[2]) if len(item) >= 3 and item[2] is not None else None
                incoming.setdefault(pl, alt)
        for place in sorted(incoming):
            two = next((head for head in own if round(head['place']) == place), None)
            if two is None or two.get('tie_stop') or two['cx'] > first + TIE_PAGE[7] * space \
                    or any(voices[id(other)] & voices[id(two)] for other in own if two['x0'] - other['x1'] >= 0.5 * space):
                continue
            mirror = dict(two, x0=width - 1 - two['x1'], x1=width - 1 - two['x0'], dot=False)
            begin = max(int(staff['x0']), int(two['x0'] - TIE_PAGE[6] * space))
            come = _half(flipped, flipped_lines, flipped_words, mirror, width - 1 - begin, space)
            if come is not None and come['long'] >= TIE_PAGE[4] and come['seen'] >= TIE_PAGE[5]:
                two['tie_stop'] = True
                if incoming[place] is not None:
                    two['tied_alter'] = incoming[place]


def _in_line(layers: dict, one: dict, two: dict, space: float) -> bool:
    """Is there a flat bow from the head `one` to the head `two` that lies in a staff line? An engraver sets a flat
    tie into the staff line over or under its heads: the line is then fatter between the two heads, like a lens,
    and as thin as ever beside the lens. The ink in a band around the line is counted in each column; a column where
    a stem, a bar line or a head crosses the band does not count. The bow of a note with its stem up lies over the
    head, and the bow of a note with its stem down under it."""
    first, last = int(one['x1']) + 1, int(two['x0']) - 1
    if last - first < max(TIE_LEAST, TIE_LINE[3]) * space:
        return False
    staff = layers['staves'][one['staff']]
    ink, thick = layers['ink'], staff['thick']
    reach = int(round(0.4 * space))
    least = max(2.0, TIE_LINE[1] * space)
    ways = {stem['direction'] for head in (one, two) for stem in head['stems']}
    for line in staff['rows']:
        if not 0.30 * space <= abs(line - one['cy']) <= TIE_LINE[5] * space \
                or not 0.30 * space <= abs(line - two['cy']) <= TIE_LINE[5] * space:
            continue
        if ways == {'up'} and line > one['cy'] or ways == {'down'} and line < one['cy']:
            continue
        row = int(round(line))
        band = (ink[max(0, row - reach):row + reach + 1, first:last + 1] > 0).sum(axis=0)
        free = band < 2 * reach
        if (~free).sum() > TIE_LINE[2] * len(band) or free.sum() < 8:
            continue
        more = (band - thick)[free]
        fat = np.nonzero(more >= least)[0]
        # The lens: the longest run of fat columns, with breaks of a few columns.
        best, begin, before = None, None, None
        for column in list(fat) + [None]:
            if column is None or (before is not None and column - before > 0.25 * space):
                if begin is not None and (best is None or before - begin > best[1] - best[0]):
                    best = (begin, before)
                begin = column
            elif begin is None:
                begin = column
            before = column
        if best is None:
            continue
        inside = more[best[0]:best[1] + 1]
        outside = np.concatenate([more[:best[0]], more[best[1] + 1:]])
        middle = (best[0] + best[1]) / 2 / len(more)
        if best[1] - best[0] + 1 < max(TIE_LINE[0] * len(more), TIE_LINE[3] * space) or not 0.3 <= middle <= 0.7 \
                or (inside >= least).mean() < TIE_LINE[4]:
            continue
        med_in = float(np.median(inside))
        if len(outside) >= 6 and float(np.median(outside)) >= 0.5 * least and med_in - float(np.median(outside)) < least:
            continue      # a line that is fat all the way is no bow
        if TIE_BESIDE and med_in - _beside(ink, row, reach, thick, one, two, TIE_BESIDE * space) < least:
            continue      # nor is a line that is as fat beside the two heads
        return True
    return False


def _beside(ink: np.ndarray, row: int, reach: int, thick: float, one: dict, two: dict, wide: float) -> float:
    """How much fatter than its staff's lines a staff line is beside two heads: the median of the ink in a band around
    the line, in the columns at the left of the first head and at the right of the second, the fatter side."""
    sides = []
    for begin, end in ((int(one['x0']) - int(wide), int(one['x0'])), (int(two['x1']) + 1, int(two['x1']) + 1 + int(wide))):
        begin, end = max(0, begin), min(ink.shape[1], end)
        if end - begin >= 4:
            sides.append(float(np.median((ink[max(0, row - reach):row + reach + 1, begin:end] > 0).sum(axis=0))) - thick)
    return max(sides) if sides else 0.0


def _syllable(layers: dict, head: dict) -> bool | None:
    """True where a syllable of the words begins under the head; None where no words stand under the staff of the
    head (see TIE_WORD). The words over a staff are those of the staff over it: a voice under them can hold its note
    while the others sing on."""
    space, bare = layers['space'], layers['bare']
    rows = layers['staves'][head['staff']]['rows']
    bands = layers.get('words') or []
    band = min((band for band in bands if band['top'] > rows[4] - space), key=lambda band: band['top'], default=None)
    if band is None or band['top'] - rows[4] > TIE_WORD[2] * space:
        return None
    middle = head['cx']
    first = max(0, int(middle - (TIE_WORD[3] + 1.0) * space))
    last = min(bare.shape[1], int(middle + (TIE_WORD[4] + TIE_WORD[5] + 1.0) * space))
    part = bare[band['top']:band['bottom'], first:last]
    if part.size == 0:
        return False
    top, bottom = part.argmax(axis=0), part.shape[0] - 1 - part[::-1].argmax(axis=0)
    letters = np.flatnonzero(part.any(axis=0) & (bottom - top + 1 >= TIE_WORD[7] * space)) + first
    start = None
    for number, column in enumerate(letters):
        if number == 0 or column - letters[number - 1] > TIE_WORD[6] * space:
            start = column
        if (number + 1 == len(letters) or letters[number + 1] - column > TIE_WORD[6] * space) \
                and column - start >= TIE_WORD[5] * space and -TIE_WORD[3] * space <= start - middle <= TIE_WORD[4] * space:
            return True
    return False


def _dashed_tie(layers: dict, thin: np.ndarray, one: dict, two: dict, space: float) -> bool:
    """Detect a handwritten dashed tie (`- - -`) connecting two same-pitch hollow noteheads."""
    x0 = int(round(float(one['x1']) + 0.15 * space))
    x1 = int(round(float(two['x0']) - 0.15 * space))
    span = x1 - x0
    if span < int(round(1.6 * space)) or span > int(round(14.0 * space)):
        return False
    h_img, w_img = thin.shape
    x0 = max(0, min(w_img - 1, x0))
    x1 = max(x0 + 1, min(w_img, x1))
    ym = 0.5 * (float(one['cy']) + float(two['cy']))
    words = layers.get('words') or []
    st_rows = layers['staves'][one['staff']]['rows']
    ways = {s['direction'] for h in (one, two) for s in (h.get('stems') or ())}
    sides = []
    if ways != {'up'}:
        sides.append(1)   # below
    if ways != {'down'}:
        sides.append(-1)  # above
    for sgn in sides:
        if sgn > 0:
            y0 = max(0, int(round(ym - 0.15 * space)))
            y1 = min(h_img, int(round(ym + 1.55 * space)))
        else:
            y0 = max(0, int(round(ym - 1.55 * space)))
            y1 = min(h_img, int(round(ym + 0.15 * space)))
        if y1 <= y0 + 3:
            continue
        roi = (thin[y0:y1, x0:x1] > 0).astype(np.uint8)
        cnt, _, stats, cents = cv2.connectedComponentsWithStats(roi, connectivity=8)
        dashes = []
        for k in range(1, cnt):
            dx, dy, dw, dh, area = (int(v) for v in stats[k])
            if not (0.14 * space <= dw <= 0.85 * space and dh <= 0.48 * space and dw >= 1.30 * max(1, dh)):
                continue
            cx_d = x0 + float(cents[k][0])
            cy_d = y0 + float(cents[k][1])
            if cx_d < float(one['x1']) + 0.35 * space or cx_d > float(two['x0']) - 0.35 * space:
                continue
            if any(abs(cy_d - float(r)) <= 0.20 * space for r in st_rows):
                continue
            if any(wb['top'] <= cy_d <= wb['bottom'] and wb['x0'] <= cx_d <= wb['x1'] for wb in words):
                continue
            dashes.append((x0 + dx, x0 + dx + dw, cx_d, cy_d))
        if len(dashes) < 3:
            continue
        dashes.sort(key=lambda d: d[0])
        # Longest monotonic chain of evenly spaced dashes aligned horizontally.
        best_chain = []
        for si in range(len(dashes)):
            chain = [dashes[si]]
            for sj in range(si + 1, len(dashes)):
                prev = chain[-1]
                cur = dashes[sj]
                gap = (cur[0] - prev[1]) / space
                if gap < 0.10:
                    continue
                if gap > 1.35:
                    break
                if abs(cur[3] - prev[3]) <= 0.40 * space:
                    chain.append(cur)
            if len(chain) > len(best_chain):
                best_chain = chain
        if len(best_chain) >= 3:
            cov = (best_chain[-1][1] - best_chain[0][0]) / float(max(1, span))
            ys_c = [d[3] for d in best_chain]
            if cov >= 0.45 and (max(ys_c) - min(ys_c)) <= 0.55 * space:
                return True
    return False


def _propagate_chord_ties(found: list[tuple[dict, dict]], heads: list[dict], space: float,
                          thin: np.ndarray | None = None, lines: np.ndarray | None = None,
                          layers: dict | None = None) -> None:
    """Propagates a verified tie across homophonic stemless whole-note chords (e.g. single-tie 2-note chords or
    inner voices of divisi whole-note chords), and recovers line-occluded stem-side ties on stemmed hollow chord
    partners when an opposing-voice partner in the same chord is already tied."""
    by_staff: dict[int, list[dict]] = {}
    for h in heads:
        by_staff.setdefault(h['staff'], []).append(h)
    extra: list[tuple[dict, dict]] = []
    for one, two in list(found):
        s1, s2 = one['staff'], two['staff']
        own1 = by_staff.get(s1, [])
        own2 = by_staff.get(s2, [])
        if one.get('hollow') and two.get('hollow') and s1 == s2 and one.get('stems') and thin is not None and lines is not None:
            inter_s = [h for h in own1 if one['x1'] + 0.5 * space <= h['cx'] <= two['x0'] - 0.5 * space]
            if not inter_s:
                col1_s = [h for h in own1 if h is not one and h.get('hollow') and h.get('stems')
                          and abs(h['cx'] - one['cx']) <= 0.6 * space and not h.get('tie_start')]
                col2_s = [h for h in own1 if h is not two and h.get('hollow') and h.get('stems')
                          and abs(h['cx'] - two['cx']) <= 0.6 * space and not h.get('tie_stop')]
                for o1 in col1_s:
                    p1 = round(o1['place'])
                    match = next((o2 for o2 in col2_s if round(o2['place']) == p1 and not _explicit_sign_conflict(o1, o2)), None)
                    if match is not None and _stem_bow(thin, lines, o1, match, space, layers, own1, min_seen=0.35):
                        o1['tie_start'] = True
                        match['tie_stop'] = True
                        col2_s.remove(match)
                        extra.append((o1, match))
        if (s1 != s2 and layers is not None and not layers.get('crisp_page', False)
                and thin is not None and lines is not None
                and not any(h['x0'] - one['x1'] >= 0.5 * space for h in own1)
                and not any(two['x0'] - h['x1'] >= 0.5 * space for h in own2)):
            words_p = layers.get('words') or []
            staves_p = layers.get('staves') or []
            w_p = thin.shape[1]
            col1_x = [h for h in own1 if h is not one and abs(h['cx'] - one['cx']) <= 0.65 * space
                      and not h.get('tie_start') and bool(h.get('hollow')) == bool(one.get('hollow'))]
            col2_x = [h for h in own2 if h is not two and abs(h['cx'] - two['cx']) <= 0.65 * space
                      and not h.get('tie_stop') and bool(h.get('hollow')) == bool(two.get('hollow'))]
            if col1_x and col2_x and s1 < len(staves_p) and s2 < len(staves_p):
                fl_thin = np.ascontiguousarray(thin[:, ::-1])
                fl_lines = np.ascontiguousarray(lines[:, ::-1])
                fl_words = [dict(band, x0=w_p - 1 - band['x1'], x1=w_p - 1 - band['x0']) for band in words_p]
                own2_mir = [
                    dict(h, cx=w_p - 1 - h['cx'], x0=w_p - 1 - h['x1'], x1=w_p - 1 - h['x0'],
                         stems=[dict(s, x=w_p - 1 - s['x']) for s in h.get('stems') or ()])
                    for h in own2
                ]
                for o1 in col1_x:
                    p1 = round(o1['place'])
                    match = next((o2 for o2 in col2_x if round(o2['place']) == p1 and not _explicit_sign_conflict(o1, o2)), None)
                    if match is None:
                        continue
                    go_x = _half(thin, lines, words_p, o1, min(w_p - 1, int(staves_p[s1]['x1'] + space)), space)
                    go_sx = _half_stem(thin, lines, words_p, o1, own1, min(w_p - 1, int(staves_p[s1]['x1'] + space)), space)
                    mir_x = dict(match, cx=w_p - 1 - match['cx'], x0=w_p - 1 - match['x1'], x1=w_p - 1 - match['x0'],
                                 dot=False, stems=[dict(s, x=w_p - 1 - s['x']) for s in match.get('stems') or ()])
                    come_x = _half(fl_thin, fl_lines, fl_words, mir_x, w_p - 1 - int(staves_p[s2]['x0']), space)
                    come_sx = _half_stem(fl_thin, fl_lines, fl_words, mir_x, own2_mir, w_p - 1 - int(staves_p[s2]['x0']), space)
                    if ((go_x is not None and go_x['long'] >= 0.60 and go_x['seen'] >= 0.50 and go_x['togo'] <= 1.80)
                            or (come_x is not None and come_x['long'] >= 0.90 and come_x['seen'] >= 0.55)
                            or (go_sx is not None and go_sx['long'] >= 0.65 and go_sx['seen'] >= 0.55 and go_sx['togo'] <= 2.40)
                            or (come_sx is not None and come_sx['long'] >= 0.90 and come_sx['seen'] >= 0.60)):
                        o1['tie_start'] = True
                        match['tie_stop'] = True
                        col2_x.remove(match)
                        extra.append((o1, match))
        if not (one.get('hollow') and not one.get('stems')):
            continue
        # Homophonic or pedal-voice whole-note chord check: zero intervening stemless/same-voice heads
        # between the two chord columns (allow an opposite-voice moving part strictly above or below the chord).
        inter_up_min = None
        inter_dn_max = None
        if s1 == s2:
            inter = [h for h in own1 if one['x1'] + 0.5 * space <= h['cx'] <= two['x0'] - 0.5 * space]
            if inter:
                def _is_inter_dir(h_i: dict, want_d: str) -> bool:
                    if h_i.get('stems') and all(s['direction'] == want_d for s in h_i['stems']):
                        return True
                    if not h_i.get('stems') or not h_i.get('hollow'):
                        return any(
                            m is not h_i and not m.get('hollow') and m.get('stems')
                            and all(s['direction'] == want_d for s in m['stems'])
                            and abs(m['cx'] - h_i['cx']) <= 0.45 * space
                            for m in own1
                        )
                    return False
                all_up = all(_is_inter_dir(h, 'up') for h in inter)
                all_dn = all(_is_inter_dir(h, 'down') for h in inter)
                if all_up and min(float(h['place']) for h in inter) > max(float(one['place']), float(two['place'])) + 1.0:
                    inter_up_min = min(float(h['place']) for h in inter)
                elif all_dn and max(float(h['place']) for h in inter) < min(float(one['place']), float(two['place'])) - 1.0:
                    inter_dn_max = max(float(h['place']) for h in inter)
                else:
                    continue
        else:
            if any(h['x0'] - one['x1'] >= 0.5 * space for h in own1) \
                    or any(two['x0'] - h['x1'] >= 0.5 * space for h in own2):
                continue
        col1 = [h for h in own1 if h is not one and h.get('hollow') and not h.get('stems')
                and abs(h['cx'] - one['cx']) <= 0.6 * space and not h.get('tie_start')
                and (inter_up_min is None or float(h['place']) < inter_up_min - 1.0)
                and (inter_dn_max is None or float(h['place']) > inter_dn_max + 1.0)]
        col2 = [h for h in own2 if h is not two
                and abs(h['cx'] - two['cx']) <= 0.6 * space and not h.get('tie_stop')
                and not (h.get('stems') and two.get('stems') and bool(h.get('hollow')) != bool(two.get('hollow')))
                and ((inter_up_min is None and inter_dn_max is None) or (h.get('hollow') and not h.get('stems')))]
        for o1 in col1:
            p1 = round(o1['place'])
            match = next((o2 for o2 in col2 if round(o2['place']) == p1 and not _explicit_sign_conflict(o1, o2)), None)
            if match is not None:
                o1['tie_start'] = True
                match['tie_stop'] = True
                col2.remove(match)
                extra.append((o1, match))
    found.extend(extra)


def _barline_dot_arc(layers: dict, one: dict, two: dict, space: float) -> bool:
    """Find a short tie when a staff line breaks its tip into a possible dot."""
    if (not one.get('dot') or one.get('dot_sure') or space < 8 or round(one['place']) % 2 == 0
            or abs(one['cy'] - two['cy']) > 0.2 * space or len(one['stems']) != 1 or len(two['stems']) != 1
            or one['stems'][0]['direction'] != two['stems'][0]['direction']):
        return False
    left, right = int(one['x1']) + 1, int(two['x0'])
    if not 2.5 * space <= right - left <= 5.5 * space:
        return False
    bars = [x for x in (layers.get('tie_bars') or {}).get(one['staff'], ()) if left < x < right]
    if len(bars) != 1:
        return False
    bare = layers['bare']
    y = round(one['cy'])
    pad = round(0.12 * space)
    if y < 1.5 * space or y + 1.5 * space >= bare.shape[0]:
        return False
    # A real dot in the same space as the note has ink at the height of the note center.
    if bare[y-pad:y+pad+1, left+pad:left+round(1.25 * space)].any():
        return False
    side = 1 if one['stems'][0]['direction'] == 'up' else -1
    strip = bare[y+side:y+side*round(1.45 * space):side, left:right]
    # Follow the outer edge where the arc and the staff line meet. Omit the vertical bar.
    rows = np.max((strip != 0) * np.arange(1, len(strip) + 1)[:, None], axis=0)
    shown = (rows > 0.1 * space) & (rows < 1.27 * space) & (abs(np.arange(left, right) - bars[0]) > 0.22 * space)
    if shown.mean() < 0.55 or any(section.mean() < 0.2 for section in np.array_split(shown, 5)):
        return False
    middle = rows[len(rows) // 3:2 * len(rows) // 3]
    if np.median(middle) < 0.65 * space:
        return False
    return _is_bow(dict(rows=rows, shown=shown, seen=int(shown.sum())), space)


def read_ties(layers: dict, heads: list[dict], before: list | None = None,
              graces: list[dict] | None = None) -> list[tuple[dict, dict]]:
    """The ties of a page: (first head, second head). Each first head gets 'tie_start' and each second head
    'tie_stop'. A tie over the end of the page marks its head alone ('tie_out' too, where it leaves); `before` are
    such heads of the page before in the same hymn, as (the number of the staff in its system, the place)."""
    if not TIE_FAR:
        return []
    space = layers['space']
    bare, lines = layers['bare'], layers['lines']
    most = int(round(TIE_THIN * space)) + 1
    thin, core = _thin(bare, most + 1)
    bold = _thin(bare, int(round(TIE_BOLD * space)) + 2)[1] if TIE_BOLD else None
    swell = _thin(bare, int(round(TIE_SWELL[0] * space)) + 2)[1] if TIE_SWELL else None
    found = []
    arc_tips: set[tuple[int, int]] = set()
    cand_pairs: list[tuple[dict, dict, bool]] = []
    blocked_pairs: list[tuple[dict, dict]] = []
    for staff in sorted({head['staff'] for head in heads}):
        own = sorted((head for head in heads if head['staff'] == staff), key=lambda head: head['cx'])
        staff_bar = (layers['staves'][staff]['rows'], [stem['x'] for head in own for stem in head['stems']]) \
            if TIE_BAR and 'staves' in layers else None
        voices = {}
        for one in own:
            voices[id(one)] = {stem['direction'] for stem in one['stems']}
            if TIE_PARTNER and not one['stems']:
                # The whole note of one voice in the column of the other voice's note: its stem would go the other way.
                beside = [(abs(other['cx'] - one['cx']), other) for other in own if len({stem['direction'] for stem in other['stems']}) == 1
                          and (abs(other['cx'] - one['cx']) <= TIE_PARTNER[0] * space
                               or (abs(round(other['place']) - round(one['place'])) <= 1
                                   and abs(other['cx'] - one['cx']) <= (TIE_PARTNER[1] + (0.85 if other.get('dot') else 0.0)) * space))]
                if beside:
                    partner = min(beside, key=lambda item: item[0])[1]
                    voices[id(one)] = {'down' if partner['stems'][0]['direction'] == 'up' else 'up'}
                elif not layers.get('crisp_page', False) and one.get('hollow'):
                    # Two stemless whole notes stacked in the same column belong to opposite voices
                    # (prevents upper whole notes from blocking wide ties on lower whole notes and vice versa).
                    w_mates = [
                        other for other in own
                        if other is not one and not other['stems'] and other.get('hollow')
                        and abs(other['cx'] - one['cx']) <= 0.65 * space
                        and abs(round(other['place']) - round(one['place'])) >= 2
                    ]
                    if w_mates:
                        if all(one['place'] > m['place'] for m in w_mates):
                            voices[id(one)] = {'up'}
                        elif all(one['place'] < m['place'] for m in w_mates):
                            voices[id(one)] = {'down'}
        for number, one in enumerate(own):
            place = round(one['place'])
            ways = voices[id(one)]
            two = None
            blocker_h = None
            for other in own[number + 1:]:
                if other['x0'] - one['x1'] > TIE_FAR * space:
                    break
                if other['x0'] - one['x1'] < 0.5 * space:
                    continue
                if round(other['place']) == place:
                    two = other
                    break
                # The other note of a chord stands beside the second head, not between the two: it is in its column
                # and has its stems (or is stacked at the exact same beat, or a second-interval chord partner).
                if TIE_COLUMN and any(round(head['place']) == place and abs(head['cx'] - other['cx']) <= TIE_COLUMN * space
                                      and (voices[id(head)] == voices[id(other)]
                                           or abs(head['cx'] - other['cx']) <= 0.45 * space
                                           or abs(round(other['place']) - place) <= 1
                                           or (TIE_SHARED and voices[id(other)] and voices[id(other)] < voices[id(head)]))
                                      for head in own[number + 1:] if head is not other):
                    continue
                # Another note of this voice between the two heads: a bow over it is a slur.
                theirs = voices[id(other)]
                # A stemless whole note should not be aborted by an opposite-register chord member
                # sitting in the exact column of a filled stemmed note (e.g. missed or flipped stem on a tenor chord).
                if not one['stems'] and one.get('hollow') and abs(round(other['place']) - place) >= 3:
                    opp_dir = 'up' if round(other['place']) > place else 'down'
                    if (not other['stems'] or (not other.get('hollow') and theirs == ways)) and any(
                        m is not other and not m.get('hollow') and m['stems']
                        and all(s['direction'] == opp_dir for s in m['stems'])
                        and abs(m['cx'] - other['cx']) <= 0.45 * space
                        for m in own
                    ):
                        continue
                if (ways & theirs) or (not ways and not theirs) or ((not ways or not theirs) and abs((round(other['place']) if TIE_ROUND else other['place']) - place) < 2):
                    blocker_h = other
                    break
            if two is None:
                # On non-crisp pages, if a single far-register intervening head (>= 2.5 steps away, e.g. a
                # mis-stemmed opposite voice or barline-tie blob) blocked a hollow same-pitch pair within 8 sp,
                # allow high-confidence TieNet (>= 0.97) to inspect the pair.
                if (blocker_h is not None and not layers.get('crisp_page', False)
                        and one.get('hollow') and abs(round(blocker_h['place']) - place) >= 2.5):
                    two_b = None
                    inter_cnt = 0
                    for cand in own[number + 1:]:
                        if cand['x0'] - one['x1'] > 8.0 * space:
                            break
                        if cand['x0'] - one['x1'] < 0.5 * space:
                            continue
                        if round(cand['place']) == place:
                            two_b = cand
                            break
                        if not (TIE_COLUMN and any(round(head['place']) == place and abs(head['cx'] - cand['cx']) <= 0.45 * space
                                                   for head in own[number + 1:] if head is not cand)):
                            inter_cnt += 1
                    if (two_b is not None and inter_cnt == 1 and two_b.get('hollow')
                            and not _explicit_sign_conflict(one, two_b)
                            and not (graces and any(g['staff'] == staff and one['x1'] < g['cx'] < two_b['x0']
                                                    and round(g['place']) == place for g in graces))):
                        blocked_pairs.append((one, two_b))
                continue
            inter_graces = [g for g in (graces or ()) if g['staff'] == staff and one['x1'] < g['cx'] < two['x0']]
            if any(round(g['place']) == place for g in inter_graces):
                continue
            if inter_graces and not one.get('hollow') and not two.get('hollow') \
                    and not any(s.get('marks') or s.get('beam_only') for s in two.get('stems', ())):
                continue
            tied = _bow(thin, lines, one, two, space, core, swell, layers, staff_bar, own) \
                or (not inter_graces and bool(TIE_LINE and _in_line(layers, one, two, space))) \
                or (not inter_graces and bold is not None and _way(bold, lines, one, two, space, False, TIE_BOLD))
            if not _explicit_sign_conflict(one, two):
                if not inter_graces and _barline_dot_arc(layers, one, two, space):
                    arc_tips.add((id(one), id(two)))
                    tied = True
                cand_pairs.append((one, two, bool(tied)))
            if tied and not _explicit_sign_conflict(one, two):
                one['tie_start'] = True
                two['tie_stop'] = True
                found.append((one, two))
                if TIE_BOTH and ways == {'up', 'down'} and len(voices[id(two)]) < 2:
                    for other in own[number + 1:]:
                        if other is not two and round(other['place']) == place and voices[id(other)] != voices[id(two)] \
                                and 0 <= other['x0'] - two['x1'] <= TIE_BOTH * space and not other.get('tie_stop'):
                            if not _explicit_sign_conflict(one, other) and _bow(thin, lines, one, other, space, core, swell, layers):
                                other['tie_stop'] = True
                                found.append((one, other))
                            break
    if cand_pairs or blocked_pairs:
        from . import tienet as _tienet
        tn_w = _tienet.load_weights()
        is_crisp = bool(layers.get('crisp_page', False))
        if tn_w is not None:
            if not is_crisp:
                tied_pairs = [(one, two) for one, two, c_tied in cand_pairs if c_tied]
                if tied_pairs:
                    tn_tied_probs = _tienet.predict(layers, tied_pairs, thin=thin, weights=tn_w)
                    if tn_tied_probs is not None:
                        vetoed = {
                            (id(one), id(two))
                            for (one, two), p_t in zip(tied_pairs, tn_tied_probs)
                            if float(p_t) <= (0.115 if not one.get('hollow') else 0.075)
                        }
                        if vetoed:
                            removed = [(o, t) for o, t in found if (id(o), id(t)) in vetoed]
                            found = [(o, t) for o, t in found if (id(o), id(t)) not in vetoed]
                            for o, t in removed:
                                o['tie_start'] = any(x is o for x, _ in found)
                                t['tie_stop'] = any(y is t for _, y in found)
            untied_pairs = [
                (one, two) for one, two, c_tied in cand_pairs
                if not c_tied and not one.get('tie_start') and not two.get('tie_stop')
            ]
            tn_add_w = (
                tn_w['_ensemble'][-1]
                if (not is_crisp and isinstance(tn_w, dict) and '_ensemble' in tn_w and len(tn_w['_ensemble']) >= 2)
                else tn_w
            )
            if untied_pairs:
                tn_probs = _tienet.predict(layers, untied_pairs, thin=thin, weights=tn_add_w)
                if tn_probs is not None:
                    tn_min_p = 0.985 if is_crisp else 0.92
                    for (one, two), p_t in zip(untied_pairs, tn_probs):
                        if float(p_t) >= tn_min_p and not one.get('tie_start') and not two.get('tie_stop'):
                            one['tie_start'] = True
                            two['tie_stop'] = True
                            found.append((one, two))
            if blocked_pairs and not is_crisp:
                blk_live = [(one, two) for one, two in blocked_pairs if not one.get('tie_start') and not two.get('tie_stop')]
                if blk_live:
                    blk_probs = _tienet.predict(layers, blk_live, thin=thin, weights=tn_add_w)
                    if blk_probs is not None:
                        for (one, two), p_t in zip(blk_live, blk_probs):
                            if float(p_t) >= 0.97 and not one.get('tie_start') and not two.get('tie_stop'):
                                one['tie_start'] = True
                                two['tie_stop'] = True
                                found.append((one, two))
    if not layers.get('crisp_page', False):
        for one, two, c_tied in cand_pairs:
            if (not c_tied and not one.get('tie_start') and not two.get('tie_stop')
                    and one.get('hollow') and two.get('hollow')
                    and not one.get('stems') and not two.get('stems')
                    and not _explicit_sign_conflict(one, two)
                    and _dashed_tie(layers, thin, one, two, space)):
                one['tie_start'] = True
                two['tie_stop'] = True
                found.append((one, two))
    _rescue_slur_arc_ties(layers, heads, found, space, graces=graces)
    if TIE_WORD:
        # A page whose bows go from syllable to syllable (see TIE_WORD).
        asked = [(one, two, _syllable(layers, two)) for one, two in found]
        word = [(one, two) for one, two, begins in asked if begins]

        def columns(pairs: list) -> int:
            # The ties of a chord are one bow of the page.
            places = sorted((two['staff'], two['cx']) for _, two in pairs)
            return sum(1 for number, (staff, x) in enumerate(places)
                       if number == 0 or staff != places[number - 1][0] or x - places[number - 1][1] > 0.7 * space)

        if columns(word) >= TIE_WORD[0] \
                and columns(word) >= TIE_WORD[1] * columns([(one, two) for one, two, begins in asked if begins is not None]):
            found = [(one, two) for one, two, begins in asked if not begins]
            for one, two in word:
                one['tie_start'] = any(other is one for other, _ in found)
                two['tie_stop'] = any(other is two for _, other in found)
    if TIE_BREAK:
        every = {}
        for head in heads:
            every[id(head)] = {stem['direction'] for stem in head['stems']}
        break_pairs = _over_break(layers, heads, thin, every)
        for one, two in break_pairs:
            one['tie_start'] = True
            two['tie_stop'] = True
            found.append((one, two))
        # Incoming cross-system double-tie: a note confirmed as a system-break tie target (`tie_stop`)
        # may carry one continuous stem-tip arc directly into the next same-pitch hollow note of its voice.
        for _, incoming_h in break_pairs:
            if incoming_h.get('tie_start') or not incoming_h.get('hollow') or not incoming_h.get('stems'):
                continue
            st_own = sorted((h for h in heads if h['staff'] == incoming_h['staff']), key=lambda h: h['cx'])
            place_in = round(incoming_h['place'])
            dirs_in = every[id(incoming_h)]
            nxt = None
            for other in st_own:
                if other['x0'] - incoming_h['x1'] < 0.5 * space:
                    continue
                if other['x0'] - incoming_h['x1'] > 8.5 * space:
                    break
                if round(other['place']) == place_in and every[id(other)] == dirs_in:
                    nxt = other
                    break
                if every[id(other)] & dirs_in:
                    break
            if nxt is not None and not nxt.get('tie_stop') and not _explicit_sign_conflict(incoming_h, nxt) \
                    and _stem_bow(thin, lines, incoming_h, nxt, space, layers, st_own, allow_incoming=True):
                incoming_h['tie_start'] = True
                nxt['tie_stop'] = True
                found.append((incoming_h, nxt))
    _propagate_chord_ties(found, heads, space, thin=thin, lines=lines, layers=layers)
    if TIE_PAGE:
        _over_page(layers, heads, thin, {id(head): {stem['direction'] for stem in head['stems']} for head in heads}, before)
    for one, two in found:
        if (id(one), id(two)) in arc_tips:
            one['dot'] = False
            one['dot_near'] = False
    return found


SLUR_THIN = 0.46             # Maximum vertical stroke height of a slur in staff spaces.
SLUR_MIN_SPAN = 1.35         # Minimum horizontal span of a slur arc in staff spaces.
SLUR_MAX_SPAN = 30.0         # Maximum horizontal span of a slur arc in staff spaces.
SLUR_MIN_BEND = 0.18         # Minimum sagitta for a short slur arc in staff spaces.
SLUR_MIN_BEND_WIDE = 0.14    # Minimum sagitta for a wide slur arc (>= 4 staff spaces).
SLUR_MAX_BEND = 3.5          # Maximum sagitta of a slur arc in staff spaces.
SLUR_SMOOTH = 0.24           # Maximum parabola fit RMS as a share of sagitta.
SLUR_BRIDGE_FREE = 0.45      # Maximum gap without an occluder when bridging fragments, in staff spaces.
SLUR_BRIDGE_OCC = 2.4        # Maximum gap across a staff line, stem, or barline, in staff spaces.
SLUR_EXTEND = 0.9            # Maximum hidden tip extension into an occluder, in staff spaces.


def _slur_staff_index(layers: dict, staff: dict) -> int | None:
    """Return the index of `staff` in `layers['staves']`, or None when not found."""
    staves = layers.get('staves') or []
    for index, item in enumerate(staves):
        if item is staff:
            return index
    rows = staff.get('rows') or []
    if rows:
        for index, item in enumerate(staves):
            other_rows = item.get('rows') or []
            if other_rows and abs(other_rows[0] - rows[0]) <= 2.0 and abs(item.get('x0', 0) - staff.get('x0', 0)) <= 4.0:
                return index
    return None


def _slur_voices(own: list[dict], space: float) -> tuple[dict[int, set[str]], bool]:
    """Return the voice set for each head on a staff and whether the staff has two voices."""
    voices: dict[int, set[str]] = {}
    for one in own:
        voices[id(one)] = {stem['direction'] for stem in one.get('stems') or ()}
        if TIE_PARTNER and not one.get('stems'):
            beside = [
                (abs(other['cx'] - one['cx']), other)
                for other in own
                if len({stem['direction'] for stem in other.get('stems') or ()}) == 1
                and (
                    abs(other['cx'] - one['cx']) <= TIE_PARTNER[0] * space
                    or (
                        abs(round(other['place']) - round(one['place'])) <= 1
                        and abs(other['cx'] - one['cx']) <= (TIE_PARTNER[1] + (0.85 if other.get('dot') else 0.0)) * space
                    )
                )
            ]
            if beside:
                partner = min(beside, key=lambda item: item[0])[1]
                voices[id(one)] = {'down' if partner['stems'][0]['direction'] == 'up' else 'up'}
    dual_cols = 0
    used_x: list[float] = []
    for one in own:
        if voices[id(one)] != {'up'}:
            continue
        if any(
            other is not one and voices[id(other)] == {'down'} and abs(other['cx'] - one['cx']) <= 1.1 * space
            for other in own
        ):
            if not any(abs(one['cx'] - prev) <= 0.8 * space for prev in used_x):
                used_x.append(one['cx'])
                dual_cols += 1
    polyphonic = dual_cols >= 2 or (dual_cols >= 1 and len(own) <= 10)
    return voices, polyphonic


def _slur_mask(
    layers: dict,
    staff: dict,
    own: list[dict],
    bars: list[float],
    space: float,
    keep_wide_arcs: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, int]:
    """Build thin slur ink, occluder mask, and optional beam mask for one staff region."""
    bare = layers['bare']
    lines = layers['lines']
    height, width = bare.shape
    staves = layers.get('staves') or [staff]
    rows = staff['rows']

    prev_bot = max((s['rows'][4] for s in staves if s is not staff and s['rows'][4] < rows[0]), default=None)
    next_top = min((s['rows'][0] for s in staves if s is not staff and s['rows'][0] > rows[4]), default=None)
    top_candidates = [rows[0] - 2.5 * space] + [h['y0'] - 2.2 * space for h in own]
    bot_candidates = [rows[4] + 2.5 * space] + [h['y1'] + 2.2 * space for h in own]
    for head in own:
        for stem in head.get('stems') or ():
            top_candidates.append(stem['end'] - 1.6 * space)
            bot_candidates.append(stem['end'] + 1.6 * space)
    y_top = max(0, int(round(max(rows[0] - 6.0 * space, min(top_candidates)))))
    y_bot = min(height, int(round(min(rows[4] + 6.0 * space, max(bot_candidates)))))
    if prev_bot is not None:
        y_top = max(y_top, int(round(prev_bot + 0.25 * space)))
    if next_top is not None:
        y_bot = min(y_bot, int(round(next_top - 0.25 * space)))
    x_lo = max(0, int(round(min(h['x0'] for h in own) - 1.5 * space)))
    x_hi = min(width, int(round(max(h['x1'] for h in own) + 1.5 * space)))
    if y_bot <= y_top + 4 or x_hi <= x_lo + 4:
        empty = np.zeros((0, 0), np.uint8)
        return empty, empty, None, x_lo, y_top, 1

    bare_roi = (bare[y_top:y_bot, x_lo:x_hi] > 0).astype(np.uint8)
    lines_roi = (lines[y_top:y_bot, x_lo:x_hi] > 0).astype(np.uint8)
    stems_layer = layers.get('stems')
    stems_roi = (stems_layer[y_top:y_bot, x_lo:x_hi] > 0).astype(np.uint8) if stems_layer is not None else np.zeros_like(bare_roi)
    ink_layer = layers.get('ink')
    ink_roi = (ink_layer[y_top:y_bot, x_lo:x_hi] > 0).astype(np.uint8) if ink_layer is not None else (bare_roi | lines_roi)

    clean_roi = bare_roi & (1 - stems_roi)
    beam_layer = layers.get('beam')
    beam_roi = None
    if isinstance(beam_layer, np.ndarray) and beam_layer.shape == bare.shape:
        beam_roi = cv2.dilate((beam_layer[y_top:y_bot, x_lo:x_hi] > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        clean_roi = clean_roi & (1 - beam_roi)

    roi_h, roi_w = clean_roi.shape
    min_arc_w = max(12, int(round(3.2 * space)))
    for word in layers.get('words') or ():
        if word.get('few'):
            continue
        wy0 = max(0, int(word['top']) - 2 - y_top)
        wy1 = min(roi_h, int(word['bottom']) + 2 - y_top)
        wx0 = max(0, int(word['x0']) - 2 - x_lo)
        wx1 = min(roi_w, int(word['x1']) + 2 - x_lo)
        if wy1 > wy0 and wx1 > wx0:
            if keep_wide_arcs:
                w_sub = clean_roi[wy0:wy1, wx0:wx1]
                n_wl, w_lbls, w_st, _ = cv2.connectedComponentsWithStats(w_sub, 8)
                if n_wl > 1:
                    kill_l = np.zeros(n_wl, dtype=bool)
                    for k_l in range(1, n_wl):
                        if int(w_st[k_l, cv2.CC_STAT_WIDTH]) < min_arc_w:
                            kill_l[k_l] = True
                    w_sub[kill_l[w_lbls]] = 0
            else:
                clean_roi[wy0:wy1, wx0:wx1] = 0

    occ_roi = ((lines_roi > 0) | (stems_roi > 0) | (ink_roi > 0)).astype(np.uint8)
    bar_y0 = max(0, int(round(rows[0] - 0.3 * space)) - y_top)
    bar_y1 = min(roi_h, int(round(rows[4] + 0.3 * space)) - y_top)
    for bx in bars:
        col = int(round(bx)) - x_lo
        if 0 <= col < roi_w and bar_y1 > bar_y0:
            c0, c1 = max(0, col - 1), min(roi_w, col + 2)
            clean_roi[bar_y0:bar_y1, c0:c1] = 0
            occ_roi[bar_y0:bar_y1, c0:c1] = 1

    most = max(3, int(round(SLUR_THIN * space)) + 1)
    _, core_roi = _thin(clean_roi, most + 1)
    occ_roi = cv2.dilate(occ_roi, np.ones((3, 1), np.uint8))
    return core_roi, occ_roi, beam_roi, x_lo, y_top, most


def _trace_fragments(core_roi: np.ndarray, space: float, most: int) -> list[dict]:
    """Trace unbranched horizontal curve fragments from thin ink column runs."""
    roi_h, roi_w = core_roi.shape
    max_dy = max(3.0, 0.24 * space)
    min_cols = max(4, int(round(0.22 * space)))
    active: list[dict] = []
    finished: list[dict] = []

    col_has = core_roi.any(axis=0)
    for col in range(roi_w):
        # Retire fragments whose last pixel is more than two columns behind.
        still_active: list[dict] = []
        for frag in active:
            if col - frag['xs'][-1] > 2:
                if len(frag['xs']) >= min_cols:
                    finished.append(frag)
            else:
                still_active.append(frag)
        active = still_active
        if not col_has[col]:
            continue

        ys_on = np.flatnonzero(core_roi[:, col])
        raw_runs: list[tuple[int, int]] = []
        start = int(ys_on[0])
        prev = start
        for val in ys_on[1:]:
            iv = int(val)
            if iv != prev + 1:
                raw_runs.append((start, prev))
                start = iv
            prev = iv
        raw_runs.append((start, prev))

        # Heal small internal toner pinholes inside one thin stroke without merging distinct strokes.
        hole_gap = max(3, int(round(0.18 * space)))
        merged_runs: list[tuple[int, int]] = []
        for r0, r1 in raw_runs:
            if merged_runs and (r0 - merged_runs[-1][1] - 1) <= hole_gap and (r1 - merged_runs[-1][0] + 1) <= most:
                merged_runs[-1] = (merged_runs[-1][0], r1)
            else:
                merged_runs.append((r0, r1))

        runs: list[tuple[float, int]] = []
        for r0, r1 in merged_runs:
            run_h = r1 - r0 + 1
            if run_h <= most:
                runs.append((0.5 * (r0 + r1), run_h))
        if not runs:
            continue

        # Match active fragments greedily to runs in this column.
        pairs: list[tuple[float, int, int]] = []
        for fi, frag in enumerate(active):
            dx = col - frag['xs'][-1]
            pred_y = frag['ys'][-1]
            if len(frag['xs']) >= 3:
                slope = (frag['ys'][-1] - frag['ys'][-3]) / max(1, frag['xs'][-1] - frag['xs'][-3])
                pred_y = frag['ys'][-1] + np.clip(slope, -1.2, 1.2) * dx
            limit = max_dy if dx == 1 else max_dy * 1.35
            for ri, (ry, _) in enumerate(runs):
                dist = abs(ry - pred_y)
                if dist <= limit and abs(ry - frag['ys'][-1]) <= limit * 1.25:
                    pairs.append((dist + 0.35 * (dx - 1), fi, ri))
        pairs.sort(key=lambda item: item[0])
        used_f: set[int] = set()
        used_r: set[int] = set()
        for _, fi, ri in pairs:
            if fi in used_f or ri in used_r:
                continue
            used_f.add(fi)
            used_r.add(ri)
            ry, rh = runs[ri]
            active[fi]['xs'].append(col)
            active[fi]['ys'].append(ry)
            active[fi]['hs'].append(rh)

        for ri, (ry, rh) in enumerate(runs):
            if ri not in used_r:
                active.append({'xs': [col], 'ys': [ry], 'hs': [rh]})

    for frag in active:
        if len(frag['xs']) >= min_cols:
            finished.append(frag)

    out: list[dict] = []
    for frag in finished:
        out.append({
            'xs': np.asarray(frag['xs'], dtype=float),
            'ys': np.asarray(frag['ys'], dtype=float),
            'hs': np.asarray(frag['hs'], dtype=float),
        })
    out.sort(key=lambda item: float(item['xs'][0]))
    return out


def _end_slope(xs: np.ndarray, ys: np.ndarray, at_right: bool, space: float) -> float:
    """Estimate the local slope dy/dx near the left or right end of a curve fragment."""
    n = len(xs)
    if n < 2:
        return 0.0
    win = min(n, max(5, int(round(0.6 * space))))
    sx = xs[-win:] if at_right else xs[:win]
    sy = ys[-win:] if at_right else ys[:win]
    dx = sx[-1] - sx[0]
    if dx < 1.0:
        return 0.0
    return float(np.polyfit(sx - sx[0], sy, 1)[0])


def _bridge_fragments(frags: list[dict], occ_roi: np.ndarray, space: float) -> list[dict]:
    """Merge curve fragments separated by pinholes, stems, barlines, or staff lines."""
    if len(frags) < 2:
        return frags
    roi_h, roi_w = occ_roi.shape
    max_free = SLUR_BRIDGE_FREE * space
    max_occ = SLUR_BRIDGE_OCC * space
    short_gap = 0.35 * space
    band = max(3, int(round(0.24 * space)))
    items = sorted(frags, key=lambda item: float(item['xs'][0]))
    n = len(items)
    left_slopes = [_end_slope(it['xs'], it['ys'], False, space) for it in items]
    consumed = [False] * n
    out: list[dict] = []

    for i in range(n):
        if consumed[i]:
            continue
        cur = items[i]
        consumed[i] = True
        while True:
            xa1, ya1 = float(cur['xs'][-1]), float(cur['ys'][-1])
            sa1 = _end_slope(cur['xs'], cur['ys'], True, space)
            best_merge = None
            for j in range(i + 1, n):
                if consumed[j]:
                    continue
                b = items[j]
                xb0, yb0 = float(b['xs'][0]), float(b['ys'][0])
                gap = xb0 - xa1
                if gap < -3.0:
                    continue
                if gap > max_occ:
                    break
                if abs(yb0 - ya1) > max(6.0, 0.45 * space + 1.15 * max(0.0, gap)):
                    continue
                sb0 = left_slopes[j]
                if gap <= 0.0:
                    # Handle a tiny overlap where a pinhole or speck split one curve across 1-3 columns.
                    if abs(yb0 - ya1) > max(4.5, 0.34 * space) or abs(sa1 - sb0) > 0.75:
                        continue
                    keep_b = b['xs'] > xa1
                    if not keep_b.any():
                        continue
                    c_xs = np.concatenate([cur['xs'], b['xs'][keep_b]])
                    c_ys = np.concatenate([cur['ys'], b['ys'][keep_b]])
                else:
                    pred_b = ya1 + sa1 * gap
                    pred_a = yb0 - sb0 * gap
                    tol = max(4.5, 0.34 * space + 0.14 * gap)
                    if abs(pred_b - yb0) > tol or abs(pred_a - ya1) > tol:
                        continue
                    if gap < short_gap:
                        # Avoid dividing a small vertical pinhole step by a 1-5 px gap.
                        if abs(sa1 - sb0) > 0.75:
                            continue
                    else:
                        chord_slope = (yb0 - ya1) / gap
                        if abs(sa1 - chord_slope) > 0.65 or abs(sb0 - chord_slope) > 0.65:
                            continue
                    if gap > max_free:
                        cols = np.arange(int(round(xa1)) + 1, int(round(xb0)))
                        if len(cols) == 0:
                            continue
                        hits = 0
                        for col in cols:
                            if col < 0 or col >= roi_w:
                                continue
                            t_g = (col - xa1) / gap
                            y_est = int(round(ya1 + t_g * (yb0 - ya1)))
                            y0, y1 = max(0, y_est - band), min(roi_h, y_est + band + 1)
                            if y1 > y0 and occ_roi[y0:y1, col].any():
                                hits += 1
                        if hits < 0.68 * len(cols):
                            continue
                    c_xs = np.concatenate([cur['xs'], b['xs']])
                    c_ys = np.concatenate([cur['ys'], b['ys']])
                span = float(c_xs[-1] - c_xs[0])
                if span < 4.0:
                    continue
                t = (c_xs - 0.5 * (c_xs[0] + c_xs[-1])) / (0.5 * span)
                bend, lean, level = np.polyfit(t, c_ys, 2)
                rms = float(np.sqrt(np.mean((c_ys - (bend * t ** 2 + lean * t + level)) ** 2)))
                if rms > max(0.08 * space, 0.22 * abs(bend) + 0.05 * space) or rms > 0.16 * space:
                    continue
                # Reject joining two long fragments with opposite curvature signs.
                opposite = False
                for part in (cur, b):
                    p_span = float(part['xs'][-1] - part['xs'][0])
                    if p_span >= 1.2 * space and len(part['xs']) >= 10:
                        pt = (part['xs'] - 0.5 * (part['xs'][0] + part['xs'][-1])) / (0.5 * p_span)
                        pb = float(np.polyfit(pt, part['ys'], 2)[0])
                        if abs(pb) >= 0.14 * space and pb * bend < 0:
                            opposite = True
                            break
                if opposite:
                    continue
                score = max(0.0, gap) / space + 4.0 * (rms / space)
                if best_merge is None or score < best_merge[0]:
                    best_merge = (score, j)
            if best_merge is None:
                break
            _, j = best_merge
            b = items[j]
            consumed[j] = True
            keep_b = b['xs'] > float(cur['xs'][-1])
            cur = {
                'xs': np.concatenate([cur['xs'], b['xs'][keep_b]]),
                'ys': np.concatenate([cur['ys'], b['ys'][keep_b]]),
                'hs': np.concatenate([cur['hs'], b['hs'][keep_b]]),
            }
        out.append(cur)
    return out


def _extend_tip(
    x_start: float,
    y_start: float,
    x_mid: float,
    half: float,
    bend: float,
    lean: float,
    level: float,
    occ_roi: np.ndarray,
    space: float,
    step: int,
) -> tuple[float, float]:
    """Follow a slur tip into an occluder (staff line or stem) along its fitted parabola."""
    roi_h, roi_w = occ_roi.shape
    max_steps = int(round(SLUR_EXTEND * space))
    best_x, best_y = x_start, y_start
    misses = 0
    for dist in range(1, max_steps + 1):
        cx = int(round(x_start)) + step * dist
        if cx < 0 or cx >= roi_w:
            break
        t = (cx - x_mid) / half
        cy = float(bend * t * t + lean * t + level)
        iy = int(round(cy))
        y0, y1 = max(0, iy - 2), min(roi_h, iy + 3)
        if y1 > y0 and occ_roi[y0:y1, cx].any():
            best_x, best_y = float(cx), cy
            misses = 0
        else:
            misses += 1
            if misses >= 2:
                break
    return best_x, best_y


def _fit_slur_arc(
    frag: dict,
    occ_roi: np.ndarray,
    beam_roi: np.ndarray | None,
    x_lo: int,
    y_top: int,
    space: float,
) -> dict | None:
    """Validate one candidate curve fragment as a smooth single-sided slur arc."""
    xs, ys, hs = frag['xs'], frag['ys'], frag['hs']
    span = float(xs[-1] - xs[0])
    if not SLUR_MIN_SPAN * space <= span <= SLUR_MAX_SPAN * space or len(xs) < 10:
        return None

    # Require dense ink visibility across the arc span.
    vis_ratio = len(xs) / max(1.0, span + 1.0)
    if vis_ratio < 0.55:
        return None
    if vis_ratio < 0.72:
        # Check that missing interior columns lie on occluders rather than blank paper.
        roi_h, roi_w = occ_roi.shape
        x_mid_r = 0.5 * (xs[0] + xs[-1])
        half_r = 0.5 * span
        t_tmp = (xs - x_mid_r) / half_r
        b_tmp, l_tmp, v_tmp = np.polyfit(t_tmp, ys, 2)
        seen_set = set(int(round(v)) for v in xs)
        occ_cnt = 0
        miss_cnt = 0
        for col in range(int(round(xs[0])), int(round(xs[-1])) + 1):
            if col in seen_set:
                continue
            miss_cnt += 1
            tc = (col - x_mid_r) / half_r
            iy = int(round(b_tmp * tc * tc + l_tmp * tc + v_tmp))
            y0, y1 = max(0, iy - 3), min(roi_h, iy + 4)
            if 0 <= col < roi_w and y1 > y0 and occ_roi[y0:y1, col].any():
                occ_cnt += 1
        if (len(xs) + occ_cnt) < 0.88 * (span + 1.0):
            return None

    x_mid_r = 0.5 * (float(xs[0]) + float(xs[-1]))
    half_r = 0.5 * span
    t = (xs - x_mid_r) / half_r
    bend, lean, level = (float(val) for val in np.polyfit(t, ys, 2))
    pred = bend * t * t + lean * t + level
    resid = ys - pred
    rms = float(np.sqrt(np.mean(resid * resid)))
    max_err = float(np.max(np.abs(resid)))
    high = abs(bend)

    min_bend = SLUR_MIN_BEND_WIDE if span >= 4.0 * space else SLUR_MIN_BEND
    if not min_bend * space <= high <= SLUR_MAX_BEND * space:
        return None
    if high > 0.45 * span + 0.30 * space:
        return None
    if abs(lean) > 3.2 * high + 0.9 * space:
        return None
    if rms > SLUR_SMOOTH * high + 0.04 * space or rms > 0.18 * space:
        return None
    if max_err > 0.65 * high + 0.14 * space:
        return None

    # Verify single-sided concavity relative to the chord across the interior.
    inner = np.abs(t) <= 0.65
    if int(inner.sum()) >= 4:
        chord = lean * t[inner] + level + bend
        signed = (chord - ys[inner]) * (1.0 if bend > 0 else -1.0)
        if float((signed > -0.04 * space).mean()) < 0.88:
            return None

    # Reject thick blobs and club-ended strokes (beams or brackets).
    med_thick = float(np.median(hs))
    max_thick = float(np.max(hs))
    if med_thick > 0.40 * space or max_thick > 0.52 * space:
        return None
    n_pts = len(hs)
    edge_n = max(2, int(round(0.15 * n_pts)))
    tip_thick = max(float(np.median(hs[:edge_n])), float(np.median(hs[-edge_n:])))
    mid_thick = float(np.median(hs[edge_n:-edge_n])) if n_pts > 2 * edge_n else med_thick
    if tip_thick > mid_thick + max(2.5, 0.12 * space) and tip_thick > 0.32 * space:
        return None

    # Reject strokes that lie on top of an existing beam mask.
    if beam_roi is not None:
        roi_h, roi_w = beam_roi.shape
        ix = np.clip(np.rint(xs).astype(int), 0, roi_w - 1)
        iy = np.clip(np.rint(ys).astype(int), 0, roi_h - 1)
        if float((beam_roi[iy, ix] > 0).mean()) >= 0.35:
            return None

    ext_x0_r, ext_y0_r = _extend_tip(float(xs[0]), float(ys[0]), x_mid_r, half_r, bend, lean, level, occ_roi, space, -1)
    ext_x1_r, ext_y1_r = _extend_tip(float(xs[-1]), float(ys[-1]), x_mid_r, half_r, bend, lean, level, occ_roi, space, 1)

    return {
        'px': xs + x_lo,
        'py': ys + y_top,
        'vis_x0': float(xs[0]) + x_lo,
        'vis_y0': float(ys[0]) + y_top,
        'vis_x1': float(xs[-1]) + x_lo,
        'vis_y1': float(ys[-1]) + y_top,
        'ext_x0': ext_x0_r + x_lo,
        'ext_y0': ext_y0_r + y_top,
        'ext_x1': ext_x1_r + x_lo,
        'ext_y1': ext_y1_r + y_top,
        'x_mid': x_mid_r + x_lo,
        'half': half_r,
        'span': span,
        'bend': bend,
        'lean': lean,
        'level': level + y_top,
        'rms': rms,
        'vis_ratio': vis_ratio,
        'side': 'above' if bend > 0 else 'below',
    }


def _slur_y_at(arc: dict, x: float) -> float:
    """Evaluate the fitted slur parabola at page column `x`."""
    t = (x - arc['x_mid']) / arc['half']
    return float(arc['bend'] * t * t + arc['lean'] * t + arc['level'])


def _slur_soft(layers: dict, arc: dict, one: dict, two: dict, staff: dict) -> bool:
    """Return True when a candidate slur is a faint pencil mark on a printed page."""
    if not TIE_SOFT or layers.get('black') is None or layers.get('ink') is None:
        return False
    ink, black, lines = layers['ink'], layers['black'], layers['lines']
    height, width = ink.shape
    clear = dark = 0
    for px, py in zip(arc['px'], arc['py']):
        col, row = int(round(px)), int(round(py))
        if col < 0 or col >= width or lines[max(0, row - 3):min(height, row + 4), col].any():
            continue
        clear += 1
        dark += bool(black[max(0, row - 2):min(height, row + 3), col].any())
    space = float(staff.get('space') or layers['space'])
    if clear < TIE_SOFT[1] * space or dark >= TIE_SOFT[0] * clear:
        return False
    for head in (one, two):
        y0, x0 = max(0, int(head['y0'])), max(0, int(head['x0']))
        y1, x1 = min(height, int(head['y1']) + 1), min(width, int(head['x1']) + 1)
        if float(black[y0:y1, x0:x1].sum()) < TIE_SOFT[2] * float(ink[y0:y1, x0:x1].sum()):
            return False
    top = max(0, int(staff['rows'][0]) - 3)
    bottom = min(height, int(staff['rows'][4]) + 4)
    c0, c1 = max(0, int(arc['vis_x0'])), min(width, int(arc['vis_x1']) + 1)
    line = lines[top:bottom, c0:c1] > 0
    return float(black[top:bottom, c0:c1][line].sum()) >= TIE_SOFT[3] * max(1, int(line.sum()))


def _head_anchor_cost(head: dict, tips: list[tuple[float, float]], side: str, is_start: bool, space: float) -> float | None:
    """Compute attachment cost from a slur tip to a head or its matching stem, or None if invalid."""
    cx, cy = float(head['cx']), float(head['cy'])
    want_dir = 'up' if side == 'above' else 'down'
    stem = next((s for s in head.get('stems') or () if s.get('direction') == want_dir), None)
    best: float | None = None

    for tip_x, tip_y in tips:
        # Style 1: head-side attachment.
        dx = tip_x - cx
        if (is_start and -0.9 * space <= dx <= 1.25 * space) or (not is_start and -1.25 * space <= dx <= 0.9 * space):
            dy = (cy - tip_y) if side == 'above' else (tip_y - cy)
            if -0.25 * space <= dy <= 2.4 * space:
                cost = abs(dx) / space + 0.55 * max(0.0, dy - 1.15 * space) / space + 0.45 * max(0.0, -dy) / space
                if best is None or cost < best:
                    best = cost

        # Style 2: stem-side attachment (at the stem tip or beside the stem shaft).
        if stem is not None:
            sx, se = float(stem['x']), float(stem['end'])
            x_lo = min(cx, sx) - (0.75 if is_start else 1.05) * space
            x_hi = max(cx, sx) + (1.05 if is_start else 0.75) * space
            if x_lo <= tip_x <= x_hi:
                if side == 'above':
                    in_y = (se - 1.3 * space) <= tip_y <= (cy - 0.15 * space)
                    over = max(0.0, se - tip_y)
                else:
                    in_y = (cy + 0.15 * space) <= tip_y <= (se + 1.3 * space)
                    over = max(0.0, tip_y - se)
                if in_y:
                    dist_x = min(abs(tip_x - sx), abs(tip_x - cx))
                    cost = dist_x / space + 0.45 * (over / space) + 0.08
                    if best is None or cost < best:
                        best = cost
    return best


def _is_tie_arc(arc: dict, own: list[dict], space: float) -> bool:
    """Return True when `arc` lies squarely between an already-tied same-pitch head pair."""
    if abs(arc['lean']) > 0.65 * space:
        return False
    for index, one in enumerate(own):
        if not one.get('tie_start'):
            continue
        place = round(one['place'])
        for two in own[index + 1:]:
            if two['x0'] - one['x1'] > TIE_FAR * space:
                break
            if not two.get('tie_stop') or round(two['place']) != place:
                continue
            if (
                one['cx'] - 0.7 * space <= arc['vis_x0'] <= one['x1'] + 1.3 * space
                and two['x0'] - 1.3 * space <= arc['vis_x1'] <= two['cx'] + 0.7 * space
                and abs(arc['vis_y0'] - one['cy']) <= 1.8 * space
                and abs(arc['vis_y1'] - two['cy']) <= 1.8 * space
            ):
                return True
    return False


def _is_fermata_arc(arc: dict, own: list[dict], ink: np.ndarray | None, space: float) -> bool:
    """Return True when a short upper arch sits symmetrically over one note with a fermata dot."""
    if arc['side'] != 'above' or arc['span'] > 2.4 * space:
        return False
    centered = [h for h in own if abs(h['cx'] - arc['x_mid']) <= 0.45 * space and h['cy'] > arc['level'] + 0.3 * space]
    if not centered:
        return False
    if ink is None:
        return False
    height, width = ink.shape
    y0 = max(0, int(round(arc['level'] + 0.15 * space)))
    y1 = min(height, int(round(arc['level'] + 0.95 * space)))
    x0 = max(0, int(round(arc['x_mid'] - 0.30 * space)))
    x1 = min(width, int(round(arc['x_mid'] + 0.30 * space)))
    if y1 <= y0 or x1 <= x0:
        return False
    dot_area = int((ink[y0:y1, x0:x1] > 0).sum())
    return dot_area >= max(4, int(round(0.03 * space * space)))


def _attach_slur(
    arc: dict,
    own: list[dict],
    voices: dict[int, set[str]],
    polyphonic: bool,
    space: float,
    staff_index: int | None,
) -> dict | None:
    """Match a validated slur arc to its start and stop heads on the staff."""
    side = arc['side']
    left_tips = [(arc['vis_x0'], arc['vis_y0']), (arc['ext_x0'], arc['ext_y0'])]
    right_tips = [(arc['vis_x1'], arc['vis_y1']), (arc['ext_x1'], arc['ext_y1'])]

    starts: list[tuple[float, dict]] = []
    stops: list[tuple[float, dict]] = []
    for head in own:
        if arc['vis_x0'] >= head['x0'] - 0.9 * space:
            c0 = _head_anchor_cost(head, left_tips, side, True, space)
            if c0 is not None:
                starts.append((c0, head))
        if arc['vis_x1'] <= head['x1'] + 0.9 * space:
            c1 = _head_anchor_cost(head, right_tips, side, False, space)
            if c1 is not None:
                stops.append((c1, head))
    if not starts or not stops:
        return None

    best_match = None
    for c0, one in starts:
        v1 = voices[id(one)]
        for c1, two in stops:
            if two is one or two['cx'] - one['cx'] < 1.35 * space:
                continue
            head_span = two['cx'] - one['cx']
            if arc['span'] < 0.45 * head_span or arc['span'] > head_span + 1.8 * space:
                continue
            v2 = voices[id(two)]
            if polyphonic:
                shared = v1 & v2
                if not shared and v1 and v2:
                    continue
                pair_voices = shared or v1 or v2
                voice_label = 'up' if 'up' in pair_voices else ('down' if 'down' in pair_voices else 'mono')
            else:
                pair_voices = set()
                voice_label = 'mono'

            # Reject attaching to an inner stacked voice when another voice sits closer to the slur.
            buried = False
            for end_head in (one, two):
                end_v = voices[id(end_head)]
                for other in own:
                    if other is end_head or abs(other['cx'] - end_head['cx']) > 0.7 * space:
                        continue
                    if (side == 'above' and other['cy'] < end_head['cy'] - 0.55 * space) \
                            or (side == 'below' and other['cy'] > end_head['cy'] + 0.55 * space):
                        # Same-stem chord partner is allowed only if we pick the outer head of the chord.
                        buried = True
                        break
                if buried:
                    break
            if buried:
                continue

            # Collect intervening notes of this voice and verify that the slur clears them.
            mid_heads = [
                h for h in own
                if one['cx'] + 0.55 * space < h['cx'] < two['cx'] - 0.55 * space
                and (not polyphonic or not pair_voices or not voices[id(h)] or bool(voices[id(h)] & pair_voices))
            ]
            clears = True
            for mh in mid_heads:
                yc = _slur_y_at(arc, mh['cx'])
                if side == 'above' and (yc > mh['cy'] + 0.35 * space or mh['cy'] - yc > 6.5 * space):
                    clears = False
                    break
                if side == 'below' and (yc < mh['cy'] - 0.35 * space or yc - mh['cy'] > 6.5 * space):
                    clears = False
                    break
            if not clears:
                continue

            # Count distinct intervening onset columns.
            mid_cols: list[float] = []
            for mh in mid_heads:
                if not any(abs(mh['cx'] - prev) <= 0.65 * space for prev in mid_cols):
                    mid_cols.append(mh['cx'])

            # Prefer matching the exact voice that agrees with the slur's side on polyphonic staves.
            voice_pen = 0.0
            if polyphonic:
                want = 'up' if side == 'above' else 'down'
                if want not in pair_voices:
                    voice_pen = 0.65
            gap_pen = 0.25 * max(0.0, head_span - arc['span']) / space
            score = c0 + c1 + voice_pen + gap_pen
            if best_match is None or score < best_match['score']:
                best_match = {
                    'score': score,
                    'start': one,
                    'stop': two,
                    'staff': staff_index,
                    'side': side,
                    'voice': voice_label,
                    'notes': len(mid_cols) + 2,
                    'span': float(head_span / space),
                    'mid_heads': mid_heads,
                }

    if best_match is None:
        return None

    one, two = best_match['start'], best_match['stop']
    mid_heads = best_match.pop('mid_heads')
    same_pitch = round(one['place']) == round(two['place'])
    # Never classify a same-pitch adjacent tie pair as a slur.
    if same_pitch:
        has_diff_mid = any(round(mh['place']) != round(one['place']) for mh in mid_heads)
        if not has_diff_mid or (one.get('tie_start') and two.get('tie_stop') and not mid_heads):
            return None
    # Reject a level tie bow between two adjacent heads whose degraded place drifted by half a step.
    if (
        not mid_heads
        and abs(one['place'] - two['place']) <= 0.55
        and abs(arc['vis_y0'] - arc['vis_y1']) <= 0.18 * space
        and arc['vis_x0'] > one['x1'] + 0.15 * space
        and arc['vis_x1'] < two['x0'] - 0.15 * space
        and abs(arc['vis_y0'] - one['cy']) <= 1.6 * space
    ):
        return None
    return best_match


def read_slurs(layers: dict, staff: dict, heads: list[dict], bars: list[float]) -> list[dict]:
    """Detect cross-pitch phrase and melisma slurs on one staff.

    Sets ``head['slur_start'] = True`` and ``head['slur_stop'] = True`` on matched
    start and stop heads without modifying ``tie_start`` or ``tie_stop``.
    """
    if not layers or layers.get('bare') is None or layers.get('lines') is None or not heads:
        return []
    staff_index = _slur_staff_index(layers, staff)
    own = sorted(
        (head for head in heads if staff_index is None or head.get('staff', staff_index) == staff_index),
        key=lambda head: (head['cx'], head['cy']),
    )
    if len(own) < 2:
        return []

    space = float(staff.get('space') or layers.get('space') or 0.0)
    if space <= 2.0:
        return []
    bar_xs = list(bars) if bars else []
    voices, polyphonic = _slur_voices(own, space)
    core_roi, occ_roi, beam_roi, x_lo, y_top, most = _slur_mask(layers, staff, own, bar_xs, space)
    if core_roi.size == 0:
        return []

    frags = _trace_fragments(core_roi, space, most)
    merged = _bridge_fragments(frags, occ_roi, space)

    candidates: list[dict] = []
    ink = layers.get('ink')
    for frag in merged:
        arc = _fit_slur_arc(frag, occ_roi, beam_roi, x_lo, y_top, space)
        if arc is None:
            continue
        if _is_tie_arc(arc, own, space) or _is_fermata_arc(arc, own, ink, space):
            continue
        match = _attach_slur(arc, own, voices, polyphonic, space, staff_index)
        if match is None:
            continue
        if _slur_soft(layers, arc, match['start'], match['stop'], staff):
            continue
        match['quality'] = match['score'] + 2.0 * (arc['rms'] / space)
        candidates.append(match)

    # Enforce non-overlapping slurs within the same voice (chained slurs share one head).
    candidates.sort(key=lambda item: (item['quality'], -item['notes']))
    chosen: list[dict] = []
    for cand in candidates:
        s0, s1 = cand['start']['cx'], cand['stop']['cx']
        overlaps = False
        for prev in chosen:
            if prev['voice'] != cand['voice'] and prev['voice'] != 'mono' and cand['voice'] != 'mono':
                continue
            p0, p1 = prev['start']['cx'], prev['stop']['cx']
            if s0 < p1 - 0.4 * space and p0 < s1 - 0.4 * space:
                overlaps = True
                break
        if overlaps:
            continue
        cand['start']['slur_start'] = True
        cand['stop']['slur_stop'] = True
        chosen.append({
            'start': cand['start'],
            'stop': cand['stop'],
            'staff': cand['staff'],
            'side': cand['side'],
            'voice': cand['voice'],
            'notes': cand['notes'],
            'span': cand['span'],
        })

    chosen.sort(key=lambda item: (item['start']['cx'], item['stop']['cx']))
    return chosen


def _rescue_slur_arc_ties(
    layers: dict,
    heads: list[dict],
    found: list[tuple[dict, dict]],
    space: float,
    graces: list[dict] | None = None,
) -> None:
    """Rescue stem-tip and overarching multi-bar same-pitch ties traced by the slur arc fitter.

    When a smooth single-sided curve connects two or more consecutive same-voice notes of the exact
    same pitch (with zero different-pitch notes of that voice in between) either across a barline
    or involving at least one hollow note, mark every untied adjacent link along that chain as tied.
    """
    staves = layers.get('staves') or []
    if not staves or layers.get('bare') is None or layers.get('lines') is None or not heads or space <= 2.0:
        return
    tie_bars = layers.get('tie_bars') or {}
    ink = layers.get('ink')
    for s_idx, staff in enumerate(staves):
        own = sorted(
            (h for h in heads if h.get('staff') == s_idx),
            key=lambda h: (h['cx'], h['cy']),
        )
        if len(own) < 2:
            continue
        bar_xs = list(tie_bars.get(s_idx, ()))
        voices, polyphonic = _slur_voices(own, space)
        core_roi, occ_roi, beam_roi, x_lo, y_top, most = _slur_mask(
            layers, staff, own, bar_xs, space, keep_wide_arcs=True,
        )
        if core_roi.size == 0:
            continue
        frags = _trace_fragments(core_roi, space, most)
        merged = _bridge_fragments(frags, occ_roi, space)
        for frag in merged:
            arc = _fit_slur_arc(frag, occ_roi, beam_roi, x_lo, y_top, space)
            if arc is None or _is_tie_arc(arc, own, space) or _is_fermata_arc(arc, own, ink, space):
                continue
            side = arc['side']
            left_tips = [(arc['vis_x0'], arc['vis_y0']), (arc['ext_x0'], arc['ext_y0'])]
            right_tips = [(arc['vis_x1'], arc['vis_y1']), (arc['ext_x1'], arc['ext_y1'])]

            starts = []
            stops = []
            for head in own:
                if arc['vis_x0'] >= head['x0'] - 0.9 * space:
                    c0 = _head_anchor_cost(head, left_tips, side, True, space)
                    if c0 is None and head.get('hollow') and not head.get('stems'):
                        # Wide stemless whole notes often start an overarching tie 1.25..2.75*sp to their right.
                        for tx, ty in left_tips:
                            dx_w = tx - head['cx']
                            dy_w = (head['cy'] - ty) if side == 'above' else (ty - head['cy'])
                            if 1.25 * space < dx_w <= 2.75 * space and -0.25 * space <= dy_w <= 2.5 * space:
                                cw = 0.75 * (dx_w / space) + 0.55 * max(0.0, dy_w - 1.15 * space) / space + 0.45 * max(0.0, -dy_w) / space
                                if c0 is None or cw < c0:
                                    c0 = cw
                    if c0 is not None:
                        starts.append((c0, head))
                if arc['vis_x1'] <= head['x1'] + 0.9 * space:
                    c1 = _head_anchor_cost(head, right_tips, side, False, space)
                    if c1 is None and head.get('hollow'):
                        c1_alt = None
                        for tx, ty in right_tips:
                            dx_e = tx - head['cx']
                            dy_e = (head['cy'] - ty) if side == 'above' else (ty - head['cy'])
                            if -2.35 * space <= dx_e < -1.25 * space and -0.25 * space <= dy_e <= 2.5 * space:
                                ce = 0.75 * (abs(dx_e) / space) + 0.55 * max(0.0, dy_e - 1.15 * space) / space + 0.45 * max(0.0, -dy_e) / space
                                if c1_alt is None or ce < c1_alt:
                                    c1_alt = ce
                        if c1_alt is not None:
                            c1 = (c1_alt, True)  # requires multi-bar sustained_wholes chain
                    if c1 is not None:
                        stops.append((c1, head))
            if not starts or not stops:
                continue

            best_pair = None
            for c0, one in starts:
                v1 = voices[id(one)]
                p1 = round(one['place'])
                for c1_raw, two in stops:
                    if isinstance(c1_raw, tuple):
                        c1, need_chain = c1_raw
                    else:
                        c1, need_chain = c1_raw, False
                    if two is one or two['cx'] - one['cx'] < 2.2 * space or round(two['place']) != p1:
                        continue
                    head_span = two['cx'] - one['cx']
                    if arc['span'] < 0.45 * head_span or arc['span'] > head_span + 1.8 * space:
                        continue
                    v2 = voices[id(two)]
                    if polyphonic:
                        shared = v1 & v2
                        if not shared and v1 and v2:
                            continue
                        pair_voices = shared or v1 or v2
                        want_v = 'up' if side == 'above' else 'down'
                        if pair_voices and want_v not in pair_voices:
                            continue
                    else:
                        pair_voices = set()
                    # Reject buried inner voice.
                    buried = False
                    for end_h in (one, two):
                        for other in own:
                            if other is end_h or abs(other['cx'] - end_h['cx']) > 0.7 * space:
                                continue
                            if (side == 'above' and other['cy'] < end_h['cy'] - 0.55 * space) or (
                                side == 'below' and other['cy'] > end_h['cy'] + 0.55 * space
                            ):
                                buried = True
                                break
                        if buried:
                            break
                    if buried:
                        continue
                    # Allow multi-bar intermediate heads ONLY when every active voice on the staff across
                    # [one .. mid_heads[-1]] is a sustained stemless whole note repeating the exact same chord.
                    mid_heads = [
                        h for h in own
                        if one['cx'] + 0.55 * space < h['cx'] < two['cx'] - 0.55 * space
                        and (
                            round(h['place']) == p1
                            or not polyphonic
                            or not pair_voices
                            or (bool(voices[id(h)]) and bool(voices[id(h)] & pair_voices))
                        )
                    ]
                    if need_chain and not mid_heads:
                        continue
                    if mid_heads:
                        _mid_same_whole = (
                            one.get('hollow') and not one.get('stems')
                            and all(round(mh['place']) == p1 and mh.get('hollow') and not mh.get('stems') for mh in mid_heads)
                        )
                        sustained_wholes = _mid_same_whole and (
                            all(
                                o.get('hollow') and not o.get('stems')
                                for o in own
                                if one['cx'] - 0.6 * space <= o['cx'] <= mid_heads[-1]['cx'] + 0.6 * space
                            )
                            or (
                                not layers.get('crisp_page', False)
                                and two.get('hollow') and not two.get('stems')
                                and all(
                                    (round(o['place']) == p1 and o.get('hollow') and not o.get('stems'))
                                    or (
                                        bool(o.get('stems'))
                                        and (
                                            (side == 'below' and round(o['place']) >= p1 + 2)
                                            or (side == 'above' and round(o['place']) <= p1 - 2)
                                        )
                                    )
                                    for o in own
                                    if one['cx'] - 0.6 * space <= o['cx'] <= two['cx'] + 0.6 * space
                                )
                            )
                        )
                        if not sustained_wholes:
                            continue
                    score = c0 + c1 + 0.20 * max(0.0, head_span - arc['span']) / space
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, one, two, mid_heads)
            if best_pair is None:
                continue
            _, a, b, chain_mids = best_pair
            if _slur_soft(layers, arc, a, b, staff):
                continue
            chain = [a, *chain_mids, b]
            for h_prev, h_next in zip(chain, chain[1:]):
                if h_prev.get('tie_start') or h_next.get('tie_stop') or _explicit_sign_conflict(h_prev, h_next):
                    continue
                _arc_graces = [g for g in (graces or ()) if g['staff'] == s_idx and h_prev['x1'] < g['cx'] < h_next['x0']]
                if any(round(g['place']) == round(h_prev['place']) for g in _arc_graces):
                    continue
                if _arc_graces and not h_prev.get('hollow') and not h_next.get('hollow') \
                        and not any(s.get('marks') or s.get('beam_only') for s in h_next.get('stems', ())):
                    continue
                crosses_bar = any(h_prev['cx'] + 0.2 * space < bx < h_next['cx'] - 0.2 * space for bx in bar_xs)
                if not chain_mids and bool(h_prev.get('stems')) != bool(h_next.get('stems')) and (
                        crosses_bar
                        or (not (h_prev.get('hollow') and h_next.get('hollow'))
                            and abs(arc['vis_y0'] - arc['vis_y1']) > 0.35 * space)):
                    continue
                if not crosses_bar and (not (h_prev.get('hollow') or h_next.get('hollow')) or (h_next['cx'] - h_prev['cx']) < 3.5 * space):
                    continue
                if _syllable(layers, h_next) is True:
                    continue
                h_prev['tie_start'] = True
                h_next['tie_stop'] = True
                found.append((h_prev, h_next))
