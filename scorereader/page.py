"""Builds a clean page from a scan: each system level, one under the other, with white margins. No model is used.

A reader that learned from engraved music expects level staves and a white margin. A scan of a bound copy has staves
that bend near the binding, a tilt, and shadows of the binding in the margin. The clean page takes these away and
keeps every mark of the music itself:

- In each column, every staff line of a system moves to its mean height. Between two lines the move changes evenly,
  and over the top line and under the bottom line it stays the same. So notes, stems and words keep their shapes.
- A system is cut out from the emptiest row over it to the emptiest row under it, so the words under a staff stay
  with their staff.
- Left and right, the cut stops a little outside the staves. The margin's ink does not come along.

clean_page() also returns where each system and each staff stands on the clean page, so a reader's result can be put
back on the scan.
"""
from __future__ import annotations

import cv2
import numpy as np

from .metronome import beat_tops
from .tempo_heading import heading, paired_headings, smooth, speeds
from .scan_counts import keep_margin
from . import pencil_directions, scan_directions, scan_navigation
from .staves import _line_ys, ink_mask, line_y

MARGIN_X = 150       # white at the left and right of the clean page, px
MARGIN_Y = 200       # white over the first and under the last system
BETWEEN = 80         # white between two systems
SIDE = 0.8           # space before the opening line, in staff spaces
RIGHT = 2.25         # a handwritten dynamic can extend past the closing barline
CUT_MARGIN = 3       # each system keeps this many pixels across the cut
OVER = (3.0, 9.0)    # rows kept over the page's first staff: at least and at most, in staff spaces
TEMPO_OVER = 14.0    # A beat and an equals sign can occur above the usual upper margin.
UNDER = (4.0, 14.0)  # rows kept under the page's last staff: at least and at most
EMPTY = 1.8          # a band of paper this many staff spaces high ends the music of the first or the last system


def _right_edge(grey: np.ndarray, staves: list[dict], space: float, over: float, under: float) -> int:
    """Keep hairpins and repeat directions that cross the normal right margin."""
    end = max(staff['right'] for staff in staves)
    right = int(end + RIGHT * space)
    if right >= grey.shape[1]:
        return grey.shape[1]
    top = staves[0]['lines'][0][-1][1]
    bottom = staves[-1]['lines'][-1][-1][1]
    if len(staves) == 1:
        right = max(right, scan_navigation.right_edge(grey, end, top, bottom, space))
    start = max(0, int(top - over))
    left = int(end + 0.2 * space)
    patch = grey[start:int(bottom + under), left:]
    if not patch.size or not np.any(patch[:, :right - left] < 190):
        return right
    stats = cv2.connectedComponentsWithStats((patch < 190).astype(np.uint8))[2]
    arms = [w for x, _, w, h, _ in stats[1:] if x == 0 and left + w > right and h <= 0.25 * space + 0.12 * w]
    if len(arms) >= 2:
        right = int(left + max(arms) + 0.5 * space)
    if len(staves) == 1:
        # The final letters can touch each other. Keep a period on the same baseline as the last letter.
        letters = [(x + w, y + h) for x, y, w, h, _ in stats[1:]
                   if start + y > bottom + 2 * space and 0.6 * space < h < 1.8 * space
                   and 0.3 * space < w < 3 * space and left + x + w <= right]
        for x, y, w, h, area in stats[1:]:
            if (left + x + w > right and 0.12 * space < h < 0.6 * space
                    and 0.65 * h < w < 1.5 * h and area > 0.4 * w * h
                    and any(0 < x - end_x < 0.5 * space and abs(y + h - base) < 0.2 * space
                            for end_x, base in letters)):
                right = int(left + x + w + 0.3 * space)
    if len(staves) > 1 or under >= 6 * space:
        # A repeat direction can stand below the last staff. Keep the punctuation after the last word.
        # Letters that cross the bottom edge can belong to the next system.
        text_start = top if len(staves) > 1 else bottom + 2 * space
        letters = sorted((x, w, y + h, h) for x, y, w, h, area in stats[1:]
                         if text_start < start + y and y + h < patch.shape[0] and 0.12 * space < h < 2.5 * space
                         and w < 2.5 * space and area > 0.02 * space * space)
        edge = padded = right
        baselines = []
        for count, (x, w, baseline, height) in enumerate(letters, 1):
            if left + x > edge + space:
                break
            edge = max(edge, left + x + w)
            if height >= 0.5 * space and w >= 0.15 * space:
                baselines.append(baseline)
            if count >= 4 and edge > padded:
                padded = int(edge + space)
        # Small marks around a binder hole do not form a row of letters.
        baselines.sort()
        if any(c - a <= 0.4 * space for a, c in zip(baselines, baselines[2:])):
            right = padded
    return min(grey.shape[1], right)


def _no_breaths(grey, staff):
    """Find an NB instruction above a pencil arc before cutting adjacent systems apart."""
    line, sp = staff['lines'][0], staff['space']
    if sp < 10:
        return []
    left = max(0, int(staff['left']))
    top = max(0, round(min(y for _, y in line) - 6.5 * sp))
    strip = grey[top:round(max(y for _, y in line)), left:int(staff['right'])]
    if strip.size == 0:
        return []
    close = np.ones((3, 3), np.uint8)
    ink = cv2.morphologyEx((strip < 246).astype(np.uint8), cv2.MORPH_CLOSE, close)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    components = list(enumerate(stats[1:].tolist(), 1))
    letters = [(x, y, w, h, k) for k, (x, y, w, h, area) in components
               if .84 * sp < h < 2 * sp and .43 * h < w < 1.5 * h and .16 * w * h < area < .7 * w * h]
    out = []
    for x, y, w, h, k in letters:
        # A capital B has a long left stroke and at least one closed loop.
        if w > 1.25 * h:
            continue
        rhs = (labels[y:y+h, x:x+w] == k).astype(np.uint8)
        if rhs[:, :w // 3 + 1].sum(axis=0).max() < .68 * h:
            continue
        contours = cv2.findContours(rhs, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not any(cv2.contourArea(edge, oriented=True) > .025 * w * h for edge in contours):
            continue
        for a, b, u, v, j in letters:
            if not (0 <= x - a - u < .55 * sp and .66 * h < v < 1.2 * h and abs(b - y) < .4 * h):
                continue
            # Reject joined letters in lyrics such as "and" above a printed slur.
            if not .65 * u < w < 1.55 * u:
                continue
            if any(abs(oy + oh / 2 - y - h / 2) < .48 * h and oh > .45 * h
                   and a - 1.2 * sp < ox + ow and ox < x + w + 1.2 * sp
                   for n, (ox, oy, ow, oh, _) in components if n not in (j, k)):
                continue
            # The diagonal of N descends between two tall strokes.
            lhs = labels[b:b+v, a:a+u] == j
            if min(lhs[:, :u // 3 + 1].sum(axis=0).max(), lhs[:, -u // 3:].sum(axis=0).max()) < .62 * v:
                continue
            r, c = np.nonzero(lhs)
            if np.median(r[(c > .55 * u) & (c < .8 * u)]) <= np.median(r[(c > .2 * u) & (c < .45 * u)]):
                continue
            cx = (a + x + w) / 2
            start = max(y + h, b + v)
            end = round(line_y(line, left + cx) - top - .3 * sp)
            if not .85 * sp < end - start < 4 * sp:
                continue
            # At a system break, only one half of the arc can be visible.
            edge = max(0, round(cx - 5 * sp))
            band = ink[start:end, edge:round(cx + 5 * sp)]
            if not band.size:
                continue
            arcs = [(p + edge, q) for p, q, width, height, area in
                    cv2.connectedComponentsWithStats(band)[2][1:].tolist()
                    if 2 * sp < width < 6.5 * sp and .42 * sp < height < 2.6 * sp
                    and width > 1.25 * height and area < .37 * width * height and q < .6 * sp
                    and p + edge - .4 * sp < cx < p + edge + width + .4 * sp]
            if len(arcs) == 1:
                out.append(dict(mark='no-breath', text='NB', x=left + cx, y=top + y + h / 2,
                                target_x=left + arcs[0][0], placement='above'))
    return out


def _keep_breath(grey: np.ndarray, staff: dict, page: np.ndarray, place: dict, edge: int) -> None:
    """Keep a curved breath mark beyond the barline without copying other marks in the margin."""
    space = staff['space']
    top = round(staff['lines'][0][-1][1])
    end = int(staff['right'])
    row = round(place['lines'][0][0])
    col = place['x'][0][1]
    left = end + round(space)
    right = end + round(4.8 * space)
    cut = end + edge - col
    if cut >= right:
        return
    start = max(0, top - min(round(5 * space), row - place['top']))
    band = grey[start:top + round(0.8 * space), left:right]
    if not band.size or not np.any(band[:, max(0, cut - left):] < 190):
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((band < 190).astype(np.uint8))
    for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
        dest = col + left + x - end
        if (dest + w <= edge or dest + w > page.shape[1] or not x or not y
                or x + w >= band.shape[1] or y + h >= band.shape[0]
                or not 0.4 * space < top - start - y - h / 2 < 4 * space
                or not max(4, 0.8 * space) < h < 2.6 * space or not 0.35 * h < w < 0.9 * h
                or not 0.15 * w * h < area < 0.6 * w * h):
            continue
        # The stroke bends to the right below the lobe. Its tip turns back to the left.
        piece = labels[y:y + h, x:x + w] == k
        center = (piece @ np.arange(w)) / piece.sum(axis=1) / w
        lobe, neck, bend, tip = [part.mean() for part in np.array_split(center, 4)]
        if lobe < 0.5 and neck > lobe and bend > 0.65 and bend - tip > 0.1:
            line = row + start + y - top
            skip = max(0, edge - dest)
            page[line:line + h, dest + skip:dest + w] = band[y:y + h, x + skip:x + w]


def _pencil_margin(grey: np.ndarray, staff: dict, over: float) -> float:
    """Keep a handwritten direction above a title that reaches the first cut."""
    space = staff['space']
    line = staff['lines'][0]
    left = int(staff['left'])
    right = int(min(staff['right'], left + 24 * space))
    top = max(0, int(min(y for _, y in line) - 16 * space))
    bottom = int(max(y for _, y in line) - 8 * space)
    if bottom <= top or right <= left:
        return over
    # Look for a descending pencil stroke, the bowl of a p, and the strokes of the preceding letter.
    ink = (grey[top:bottom, left:right] < 185).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    for x, y, w, h, area in stats:
        if not (1.8 * space < h < 3.5 * space and 0.2 * h < w < 0.6 * h and area < 0.35 * w * h):
            continue
        if not ink[y:y + h // 4, x + w // 2:x + w].any() or not ink[y + 3 * h // 4:y + h, x:x + w // 2].any():
            continue
        caps = [b for a, b, u, v, _ in stats if abs(a - x - w) < 0.65 * space and y - space < b < y
                and 0.5 * space < u < 1.6 * space and 0.5 * space < v < 1.6 * space]
        letters = [b for a, b, u, v, _ in stats if x - 4 * space < a < x and abs(y - b) < 0.8 * space
                   and 0.1 * space < u < space and 0.65 * space < v < 1.5 * space]
        if caps and len(letters) >= 3:
            distance = line_y(line, left + x) - (top + min(caps + letters))
            over = max(over, round(distance + 0.6 * space))
    return over


def _level(grey: np.ndarray, staves: list[dict], top_keep: float, bottom_keep: float, *,
           opening: bool = False) -> tuple[np.ndarray, list[float], int]:
    """A system as a level strip: (image, the rows of each staff line in the strip, the scan's x of the strip's left
    edge). top_keep and bottom_keep are the px kept over the first line and under the last line."""
    space = float(np.mean([staff['space'] for staff in staves]))
    left = int(max(0, min(staff['left'] for staff in staves) - SIDE * space))
    edge = left
    if opening and top_keep > OVER[1] * staves[0]['space'] + CUT_MARGIN:
        # A tempo word can start before an indented staff. Keep only the margin beside the beat.
        left = min(left, max(0, int(staves[0]['left'] - 9 * space)))
    elif opening and top_keep == int(OVER[1] * staves[0]['space']) + CUT_MARGIN:
        top_keep = _pencil_margin(grey, staves[0], top_keep)
    right = _right_edge(grey, staves, space, top_keep, bottom_keep)
    targets = []       # the mean height of each staff line of the system
    sources = []       # for each line: its height in each column of the strip
    xs = np.arange(left, right)
    for staff in staves:
        inside = np.clip(xs, staff['left'], staff['right'])
        for points in staff['lines']:
            ys = np.array([line_y(points, x) for x in inside])
            own = (xs >= staff['left']) & (xs <= staff['right'])
            targets.append(float(ys[own].mean()))
            sources.append(ys)
    order = np.argsort(targets)
    targets = np.array(targets)[order]
    sources = np.array(sources)[order]
    first_row = targets[0] - top_keep
    rows = int(round(targets[-1] + bottom_keep - first_row))
    out_rows = first_row + np.arange(rows, dtype=np.float32)
    map_x = np.tile(xs.astype(np.float32), (rows, 1))
    map_y = np.zeros((rows, len(xs)), np.float32)
    for column in range(len(xs)):
        moves = sources[:, column] - targets
        map_y[:, column] = out_rows + np.interp(out_rows, targets, moves)
    strip = cv2.remap(grey, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if left < edge:
        strip[round(4 * space):, :edge - left] = 255
    return strip, [float(target - first_row) for target in targets], left


PAPER_GREY = 240        # a page whose paper is darker than this somewhere is a photo: its paper is made white first
PAPER_PIECE = 200       # px at 300 dpi: no mark of ink is this large (the paper's brightness is taken over such pieces)
PAPER_LEAST = 70        # a place darker than this is not paper (the table around the page, a black border)


def flat_paper(grey: np.ndarray) -> np.ndarray:
    """The page with its paper made white. A scanner gives white paper; a photo of a page gives grey paper, darker
    at one side, and every limit between ink and paper then fails. The brightness of the paper is the brightest
    grey around each place, taken over pieces larger than any mark of ink; each place is then set against its paper.
    A page with white paper is given back as it is."""
    step = 8
    if grey.size == 0 or min(grey.shape[:2]) < step * 2:
        return grey
    small = cv2.resize(grey, None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA)
    scale = 1.0 if 2100 <= grey.shape[1] <= 2900 else min(2.5, max(0.4, grey.shape[1] / 2550.0))
    size = max(3, int(round(PAPER_PIECE * scale)) // step) | 1
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    paper = cv2.GaussianBlur(paper, (0, 0), size / 4)
    if np.percentile(paper, 5) >= PAPER_GREY:
        return grey
    paper = cv2.resize(paper, (grey.shape[1], grey.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    flat = grey.astype(np.float32) * (255.0 / np.maximum(paper, PAPER_LEAST))
    return np.clip(flat, 0, 255).astype(np.uint8)


def _reach(ink: np.ndarray, staff: dict, down: bool, limits: tuple[float, float]) -> float:
    """How many px of the page belong to a staff beyond its outer line, over it or under it: up to the first band of
    paper that is EMPTY staff spaces high. Words, notes on ledger lines and a staff whose lines the copy lost stay
    with the system; a page number or a note at the foot of the page does not."""
    space = staff['space']
    least, most = int(limits[0] * space), int(limits[1] * space)
    line = staff['lines'][4 if down else 0]
    counts = np.zeros(most + 1)
    xs = range(int(staff['left']), int(staff['right']), 3)
    for x in xs:
        base = int(round(line_y(line, x)))
        for step in range(most + 1):
            y = base + step if down else base - step
            if 0 <= y < ink.shape[0]:
                counts[step] += ink[y, x]
    paper = counts <= 0.004 * len(xs)
    need = int(EMPTY * space)
    run = 0
    for step in range(least, most + 1):
        run = run + 1 if paper[step] else 0
        if run >= need:
            return float(step - need + int(0.4 * space))
    return float(most)


def _boxed_headings(ink: np.ndarray, space: float) -> int | None:
    """Find two section numbers in square boxes above the left end of a staff."""
    boxes = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2][1:]:
        if (3 * space < w < 5.5 * space and 0.9 * w <= h <= 1.1 * w and 0.04 * w * h < area < 0.3 * w * h
                and all(ink[t, x:x + w].mean() > 0.75 for t in (y, y + h - 1))):
            boxes.append((x, y, w))
    for x, y, w in boxes:
        if any(abs(x - a) < 0.3 * space and abs(w - size) < 0.3 * space and w < b - y < w + 2 * space
               for a, b, size in boxes):
            return int(y)
    return None


def _opening_margin(ink: np.ndarray, staff: dict, grey: np.ndarray | None = None) -> float:
    """Keep a metronome mark above a blank row near the first staff."""
    over = _reach(ink, staff, False, OVER)
    space = staff['space']
    limit = int(TEMPO_OVER * space)
    line = staff['lines'][0]
    left, right = int(staff['left']), int(staff['right'])
    top = max(0, int(min(y for _, y in line)) - limit)
    bottom = int(max(y for _, y in line))
    if top < bottom and left < right:
        if over >= OVER[1] * space - 1:
            header = ink[top:bottom, max(0, left - round(2 * space)):left + round(6 * space)]
            if header.size and (first := _boxed_headings(header, space)) is not None:
                over = max(over, min(limit, round(line[0][1] - (top + first) + 0.4 * space)))
        beats = beat_tops(ink[top:bottom, left:right], space)
        if not beats and grey is not None:
            # The page threshold can remove a faint equals sign between the beat and the digits.
            faint = (grey[top:bottom, left:right] < 170).astype(np.uint8)
            beats = beat_tops(faint, space)
        for x, y in beats:
            distance = line_y(line, left + x) - (top + y)
            over = max(over, min(limit, round(distance + 0.4 * space)))
    return float(over)


def _clear_cut(ink: np.ndarray, line: list, left: int, right: int, cut: int) -> bool:
    """Check for thin stems between the sampled columns before a large change to the cut."""
    for x in range(int(left), int(right)):
        row = round(line_y(line, x)) + cut
        if ink[max(0, row - CUT_MARGIN):row + CUT_MARGIN + 1, x].any():
            return False
    return True


def _faint_cut(grey: np.ndarray, line: list, left: int, right: int, cut: int, space: float) -> int:
    """Keep both strokes of a pencil mark if the ink mask misses the line between them."""
    xs = np.arange(int(left), int(right))
    height = round(1.5 * space)
    ys = np.rint(_line_ys(line, xs)).astype(int) + cut
    rows = ys + np.arange(-height, height + 1)[:, None]
    ink = (grey[rows.clip(0, len(grey) - 1), xs] < 220).astype(np.uint8)
    for _, top, width, h, _ in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if (5 <= top < height - 0.4 * space and top + h > height + 0.3 * space
                and 0.5 * space < width < 3 * space):
            # Keep a clear band between the mark and the stems of the preceding system.
            blank = np.flatnonzero(np.convolve(ink[:top].any(axis=1), np.ones(5), mode='valid') == 0)
            if len(blank):
                return cut - height + int(blank[-1]) + 2
    return cut


def _cuts(grey: np.ndarray, staves: list[dict], systems: list[list[int]]) -> list[tuple[float, float]]:
    """For each system: the px to keep over its first line and under its last line. Between two systems, the cut is
    the emptiest row in the lower part of the gap (the words under a staff belong to the staff over them)."""
    ink = ink_mask(grey)
    keep_under = []
    for number, system in enumerate(systems):
        last = staves[system[-1]]
        if number + 1 == len(systems):
            under = _reach(ink, last, True, UNDER)
            keep_under.append((scan_navigation.lower_margin(grey, last, under), None))
            continue
        following = staves[systems[number + 1][0]]
        x0, x1 = max(last['left'], following['left']), min(last['right'], following['right'])
        if x1 - x0 < 10:
            x0, x1 = last['left'], last['right']
        xs = np.linspace(x0, x1, 9)
        gaps = [line_y(following['lines'][0], x) - line_y(last['lines'][4], x) for x in xs]
        gap = float(np.median(gaps))
        # The ink of each row under the last line, along the staff (so a bent staff gives clean rows).
        profile = np.zeros(max(1, int(gap)))
        for x in range(int(x0), int(x1), 4):
            base = line_y(last['lines'][4], x)
            y0 = int(round(base))
            column = ink[y0:y0 + len(profile), x]
            profile[:len(column)] += column
        smooth = np.convolve(profile, np.ones(7) / 7, mode='same')
        start, end = int(0.5 * gap), max(int(0.5 * gap) + 1, int(0.9 * gap))
        # Two systems that stand side by side have no rows between them.
        cut = start + int(np.argmin(smooth[start:end])) if 0 <= start < min(end, len(smooth)) else max(0, int(gap / 2))
        # A mark above the next staff can cross the cut. A wide gap can contain a separate row of directions.
        wide_gap = gap >= 9 * following['space']
        if gap >= 3 * following['space'] and (smooth[cut] > 0.5 or (wide_gap and cut > 0.65 * gap)):
            # Favor paper near the middle. In a narrow gap keep the lyric row unless there is a clear cut.
            first = int(0.2 * gap)
            cost = smooth[first:start] + 0.1 * np.arange(start - first, 0, -1)
            if len(cost):
                earlier = first + int(np.argmin(cost))
                if smooth[earlier] == 0 or (wide_gap and smooth[earlier] < smooth[cut]):
                    cut = earlier
                elif not wide_gap:
                    # A dot or a thin hairpin can leave very little ink near the middle.
                    lower = max(first, start - round(2 * following['space']))
                    blank = np.flatnonzero(smooth[lower:start] == 0)
                    if blank.size:
                        candidate = lower + int(blank[-1])
                        if start - candidate <= following['space'] or _clear_cut(ink, last['lines'][4], x0, x1, candidate):
                            cut = candidate
        if (not wide_gap and gap >= 5 * following['space'] and cut > start
                and smooth[cut] == 0 and smooth[start] > 0):
            cut = _faint_cut(grey, last['lines'][4], x0, x1, cut, following['space'])
        keep_under.append((float(cut), gap))
    cuts = []
    for number, system in enumerate(systems):
        if number == 0:
            over = _opening_margin(ink, staves[system[0]], grey)
        else:
            under, gap = keep_under[number - 1]
            over = gap - under
        # Two staves that were found side by side at one height lie over each other: no room is kept between them.
        cuts.append((max(0, over) + CUT_MARGIN, max(0, keep_under[number][0]) + CUT_MARGIN))
    return cuts


def _split_at_stems(previous: np.ndarray, strip: np.ndarray, under: float, over: float,
                    space: float) -> tuple[np.ndarray, int]:
    """Move a divided mark to the lower system. Keep the stems with the upper system."""
    extra = round(min(6 * space - over, under - 2.5 * space))
    if over >= 2 * space or extra < 2.5 * space or previous.shape[1] != strip.shape[1]:
        return strip, 0
    # Both strips contain the rows along the cut. Require ink in the same columns on both strips.
    pad = 2 * CUT_MARGIN
    tail = previous[-extra - pad:]
    ink = (tail < 190).astype(np.uint8)
    shared = ink[-pad:].any(axis=0) & (strip[:pad] < 190).any(axis=0)
    if shared.sum() < space or not 0 < ink[0].sum() < 0.4 * space:
        return strip, 0
    # Move the cut only if thin stems are the only strokes that cross the new boundary.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    stems = np.unique(labels[0, ink[0] > 0])
    if any(stats[i, cv2.CC_STAT_WIDTH] > 0.3 * space or stats[i, cv2.CC_STAT_HEIGHT] > 2 * space for i in stems):
        return strip, 0
    keep = cv2.dilate(np.isin(labels, stems).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    moved = np.where(keep[:-pad], 255, tail[:-pad])
    tail[~keep] = 255
    return np.vstack((moved, strip)), extra


def _join_word(previous: np.ndarray, strip: np.ndarray, shift: int, under: float, over: float,
               space: float) -> tuple[np.ndarray, int]:
    """Recover a short word and period when only the letter tips remain above a staff."""
    if not (space < over < 2 * space and under > 4 * space and len(strip) > 2 * CUT_MARGIN):
        return strip, 0
    pad = 2 * CUT_MARGIN
    first = strip[:pad] < 190
    if first[0].sum() < space:
        return strip, 0
    tail = previous[-round(1.8 * space):]
    stats = cv2.connectedComponentsWithStats((tail < 190).astype(np.uint8))[2][1:]
    row = sorted((x, y, x + w, y + h) for x, y, w, h, _ in stats
                 if y > 1 and y + h >= len(tail) - 0.45 * space and 0.24 * space < w < 1.1 * space)
    for i, (x, y, right, base) in enumerate(row):
        if not (0.16 * space < base - y < 0.45 * space and right - x < 0.5 * space):
            continue
        left, top = x, y
        letters = []
        for a, b, c, end in reversed(row[:i]):
            if left - c > 0.3 * space or abs(end - base) > 0.2 * space or not 0.5 * space < end - b < 1.1 * space:
                break
            left, top = a, min(top, b)
            letters.append((a, c))
        if (len(letters) < 4 or not 1 <= left < right < previous.shape[1]
                or not 1 <= left + shift < right + shift < strip.shape[1]):
            continue
        source = slice(left - 1, right + 1)
        dest = slice(left + shift - 1, right + shift + 1)
        # Curved staves can overlap by fewer rows than the normal pad.
        tips = first[:, dest]
        if tips[-1].any() or sum(first[0, a + shift:c + shift].any() for a, c in letters) < 3:
            continue
        if base >= len(tail) or np.any(tail[top - 1, source] < 190) or np.any(tail[base, source] < 190):
            continue
        overlap = int(np.flatnonzero(tips.any(axis=1))[-1]) + 1
        height = int(base - top + 1 - overlap)
        if height <= 0:
            continue
        patch = np.full((height, strip.shape[1]), 255, np.uint8)
        patch[:, dest] = tail[top - 1:base - overlap, source]
        strip[:overlap, dest] = tail[base - overlap:base, source]
        tail[top - 1:base + 1, source] = 255
        return np.vstack((patch, strip)), height
    return strip, 0


def _join_mark(previous: np.ndarray, strip: np.ndarray, shift: int, under: float, over: float,
               space: float) -> tuple[np.ndarray, int]:
    """Move a detached letter across the cut if its lower stroke ends above the next staff."""
    if not (3 * space < over < 5 * space and 4 * space < under):
        return strip, 0
    # The two strips can have different left margins. Compare strokes in the upper strip's coordinates.
    bottom = cv2.connectedComponentsWithStats((strip[:round(2 * space)] < 190).astype(np.uint8))[2]
    ends = [x + w // 2 - shift for x, y, w, h, _ in bottom[1:] if y == 0 and 0.5 * space < h < 1.6 * space
            and w < min(0.7 * h, 0.7 * space)]
    if not ends:
        return strip, 0
    span = min(round(3.5 * space), round(under - 0.8 * space))
    tail = previous[-span:]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((tail < 190).astype(np.uint8))
    for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
        # Exclude notes, stems and slurs that cross the same cut.
        if not (y > 0 and y + h == span and 1.45 * space < h and 0.7 * space < w < min(2.6 * space, h)
                and 0.09 < area / (w * h) < 0.58 and 1 < x + shift and x + w + shift + 1 < strip.shape[1]):
            continue
        if not any(np.any(labels[-1, max(0, q - 3):q + 4] == idx) for q in ends if x <= q < x + w):
            continue
        move = cv2.dilate((labels == idx).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        move &= (labels == idx) | (labels == 0)
        # Both strips already contain the rows within CUT_MARGIN of the cut.
        extra = span - 2 * CUT_MARGIN
        patch = np.full((extra, strip.shape[1]), 255, np.uint8)
        i, j = np.nonzero(move[:extra])
        patch[i, j + shift] = tail[i, j]
        tail[move] = 255
        return np.vstack((patch, strip)), extra
    return strip, 0


def clean_page(grey: np.ndarray, staves: list[dict], systems: list[list[int]]) -> tuple[np.ndarray, list[dict]]:
    """(the clean page, the place of each system on it). Each place: 'top' and 'bottom' (the rows of the system on the
    clean page), 'left' (the scan's x of the clean page's column MARGIN_X), 'staves' (staff indexes), 'lines' (for each
    staff, the rows of its five lines on the clean page) and 'x' (for each staff, its first and last column there)."""
    if not systems:
        return grey.copy(), []
    cuts = _cuts(grey, staves, systems)
    # Read cursive letters before leveling the paper. The warp can divide a faint stroke.
    first_staff = staves[systems[0][0]]
    line = first_staff['lines'][0]
    tempo = heading(grey, first_staff['left'], line[0][1], first_staff['space'])
    if tempo:
        distance = line_y(line, tempo['x']) - tempo['y']
        cuts[0] = max(cuts[0][0], round(distance + 3 * first_staff['space'])), cuts[0][1]
    headings = paired_headings(grey, line[0][1], first_staff['space'])
    headings.extend(speeds(grey, first_staff['left'], line[0][1], first_staff['space']))
    if word := smooth(grey, first_staff['left'], line[0][1], first_staff['space']):
        headings.append(word)
    strips = []
    for system, (over, under) in zip(systems, cuts):
        group = [staves[index] for index in system]
        # A short cue above a full system must not hide marks outside the width of the cue.
        extra = 0
        if strips:
            previous, _, start = strips[-1]
            first = group[0]
            if first['right'] - first['left'] > 1.25 * previous.shape[1]:
                extra = max(0, round(3.5 * first['space'] - over))
        strip, rows, left = _level(grey, group, over + extra, under, opening=not strips)
        if extra:
            # A word can cross the edge of the previous strip.
            # Move the word only if paper separates it from the staff and the rows above.
            stop = previous.shape[1]
            last = max(staves[index]['right'] for index in systems[len(strips) - 1]) - start
            overlap = previous[-extra - 2 * CUT_MARGIN:]
            if (left <= start + last and left + strip.shape[1] >= start + stop
                    and np.any(overlap[:, -1] < 190) and np.all(overlap[:, last:last + 2] >= 190)
                    and np.all(overlap[0, last:] >= 190)):
                stop = last + 1
                overlap[:, stop:] = 255
            strip[:extra, max(0, start - left):max(0, start + stop - left)] = 255
        elif strips:
            previous_under = cuts[len(strips) - 1][1]
            strip, moved = _join_word(previous, strip, start - left, previous_under, over, first['space'])
            if not moved and start == left and over < 2 * first['space']:
                strip, moved = _split_at_stems(previous, strip, previous_under, over, first['space'])
            elif not moved:
                strip, moved = _join_mark(previous, strip, start - left, previous_under, over, first['space'])
            if moved:
                rows = [row + moved for row in rows]
        strips.append((strip, rows, left))
    first_left = min(left for _, _, left in strips)
    # A system that starts further right than the first one needs its own room on the right.
    width = max(left - first_left + strip.shape[1] for strip, _, left in strips) + 2 * MARGIN_X
    height = sum(strip.shape[0] for strip, _, _ in strips) + BETWEEN * (len(strips) - 1) + 2 * MARGIN_Y
    page = np.full((height, width), 255, np.uint8)
    places = []
    y = MARGIN_Y
    for system, (strip, rows, left) in zip(systems, strips):
        x = MARGIN_X + (left - first_left)
        page[y:y + strip.shape[0], x:x + strip.shape[1]] = strip
        places.append({'top': y, 'bottom': y + strip.shape[0], 'left': left - (x - MARGIN_X), 'staves': list(system),
                       'lines': [[round(y + row, 1) for row in rows[5 * k:5 * k + 5]] for k in range(len(system))],
                       'x': [[int(x + staves[index]['left'] - left), int(x + staves[index]['right'] - left)]
                             for index in system]})
        place = places[-1]
        if len(places) == 1 and tempo:
            place['tempo_heading'] = dict(tempo, x=tempo['x'] + x - left, y=y + rows[0] - distance,
                                          opening=True, staff=0, target_x=place['x'][0][0])
        if len(places) == 1 and headings:
            place['tempo_headings'] = [
                dict(mark, x=mark['x'] + x - left, y=y + rows[0] - line_y(line, mark['x']) + mark['y'],
                     opening=True, staff=0, target_x=place['x'][0][0]) for mark in headings]
        staff = staves[system[0]]
        directions = _no_breaths(grey, staff)
        directions.extend(pencil_directions.directions(grey, staff))
        directions.extend(scan_directions.pitch_cues(grey, staff))
        if cue := scan_directions.margin_cue(grey, staff):
            directions.append(cue)
        if len(places) < len(strips) and (arrow := scan_navigation.continue_arrow(grey, staff)):
            directions.append(arrow)
        if caption := scan_navigation.margin_refrain(grey, staff):
            directions.append(caption)
        if repeat := scan_navigation.margin_repeat(grey, staff):
            directions.append(repeat)
        for cue in directions:
            # A cue between staves follows the same vertical shift as the surrounding staff lines.
            source = []
            for index in system:
                owner = staves[index]
                column = min(owner['right'], max(owner['left'], cue['x']))
                source.extend(line_y(line, column) for line in owner['lines'])
            source = np.sort(source)
            shift = float(np.interp(cue['y'], source, np.asarray(rows) - source))
            place.setdefault('system_directions', []).append(
                dict(cue, x=cue['x'] + x - left, y=y + cue['y'] + shift, target_x=cue['target_x'] + x - left))
        _keep_breath(grey, staves[system[0]], page, place, x + strip.shape[1])
        keep_margin(grey, staves[system[0]], page, place['x'][0][0], round(place['lines'][0][0]),
                    places[-2]['bottom'] if len(places) > 1 else 0)
        y += strip.shape[0] + BETWEEN
    return page, places
