"""Finds the rows of the words between the staves, and ends the stems that run into them. No model is used.

The words of a hymn stand in rows over or under a staff. A letter is a small piece of ink that touches nothing else,
and the letters of a row stand side by side, so a row of the page that crosses many small pieces is a row of words,
however few the words are. A stem, a ledger line and a head beside the staff are larger or flatter, or stand alone.

A copyist who has little room draws a stem down to the words, or up to them. The stem then seems to go on into a
letter, and the strokes of that letter hang at its end like a flag. A stem ends where the band of the words begins.
"""
from __future__ import annotations

import cv2
import numpy as np

WORDS = True               # the bands of the words are looked for
LETTERS = (0.35, 1.8, 6.0, 5.0)   # a letter (or a word of joined letters) is a free piece of ink from this to this many
#                                   staff spaces high, at most this wide, and at most this many times as wide as high
LINE = (8, 0.3, 0.6, 2.4)  # a band of words: a row that crosses at least this many letters; the band goes on while its
#                            rows cross this share of them (and two at least); from this to this many staff spaces high
STAGGER = (5, 0.12, 0.6, 0.3, 1.0)   # rows of words that stand staggered (a refrain beside the rows of the verses) give a
#                            stretch that is too high for one row: it is parted by the lines that its letters stand on.
#                            A row: this many letters or more whose feet lie within this many staff spaces of one line;
#                            two rows are this far apart at least; the row reaches this far under its line (the tails of
#                            g and y) and this far past its first and its last letter (None: such a stretch is dropped)
BESIDE = True              # a row of such a stretch that stands beside the first row under the staff, with no letter
#                            over or under a letter of it, goes on that row: the refrain that every verse sings is
#                            printed once, at the middle of the rows of the verses (band['with']: the number of the first row)
HEIGHTS = (0.8, 1.0, 2.0, 0.5)   # one row of words that the page prints at two heights (its left half higher than its
#                            right half, or lower): the first two rows under a staff whose letters stand in columns apart,
#                            no letter of one over or under a letter of the other, and at most this many times the taller
#                            row's height apart, are one row (band['twin']: the number of the first; the words step joins
#                            their readings, see scorereader.ocr.TWIN). The second row is read from this many staff spaces
#                            before its letters on the side of the first row's letters, which it would read cut in half.
#                            A slur over the lower row is no letter of the higher one: a piece this many times as wide as
#                            high or more, that crosses each of its columns once, never longer than this share of its
#                            height. None: off
SPARSE = 4                 # a stretch between two staves, or under the last, with no band: a row that crosses this many
#                            letters or more is a row of few words all the same (a word that is held over a long
#                            melody: 'A - men', 'Al - le - lu - i - a'), for the step that reads the words only
#                            (band['few']: every word of its reading must be a word of the list). None: off
WORDS_FAR = 9.0            # the words stand at most this many staff spaces over the first staff or under the last
STEM_MID = True            # the stem's column is that of its middle when its far end lies in a letter beside it
WORDS_NEAR = 0.3           # a stem's end this many staff spaces before the band lies in the band (a letter's top)
STEM_GAP = (0.25, 1.2)     # a letter in a stem's column, outside the band: the stem ends where the paper begins, when
#                            this many staff spaces of paper lie in its column, at most this far before the band (None: off)


def _gaps(layers: dict) -> list[tuple]:
    """The room for words: over the first staff, between two staves, under the last. (top row, bottom row, the staff
    over it, the staff under it) each."""
    space = layers['space']
    staves = sorted(layers['staves'], key=lambda staff: staff['rows'][0])
    if not staves:
        return []
    height = layers['bare'].shape[0]
    first, last = staves[0], staves[-1]
    gaps = [(max(0, int(first['rows'][0] - WORDS_FAR * space)), int(first['rows'][0] - 0.5 * space), first, first)]
    for upper, lower in zip(staves, staves[1:]):
        gaps.append((int(upper['rows'][4] + 0.5 * space), int(lower['rows'][0] - 0.5 * space), upper, lower))
    gaps.append((int(last['rows'][4] + 0.5 * space), min(height, int(last['rows'][4] + WORDS_FAR * space)), last, last))
    return [gap for gap in gaps if gap[1] - gap[0] >= 1.5 * space]


def _staggered(letters: list[tuple], space: float, left: int, right: int) -> list[dict]:
    """The rows of words in a stretch that is too high for one row (see STAGGER): each row is the line that many of
    the letters stand on. A row is as wide as its own letters, so that it shows nothing of the rows beside it."""
    least, near, apart, under, past = STAGGER
    feet = np.array([y + h for _, y, _, h in letters])
    free = np.ones(len(letters), dtype=bool)
    lines: list[int] = []
    rows = []
    while free.any():
        counts = {int(foot): int((free & (np.abs(feet - foot) <= near * space)).sum()) for foot in set(feet[free].tolist())}
        counts = {foot: count for foot, count in counts.items() if all(abs(foot - line) >= apart * space for line in lines)}
        if not counts:
            break
        line = max(counts, key=lambda foot: (counts[foot], -foot))
        if counts[line] < least:
            break
        lines.append(line)
        members = free & (np.abs(feet - line) <= near * space)
        free &= ~members
        boxes = [letters[index] for index in np.flatnonzero(members)]
        head = min(y for _, y, _, _ in boxes)
        if LINE[2] * space <= line + under * space - head <= LINE[3] * space:
            x0 = max(left, int(min(x for x, _, _, _ in boxes) - past * space))
            x1 = min(right, int(max(x + w for x, _, w, _ in boxes) + past * space))
            if x1 > x0:
                rows.append({'top': int(head), 'bottom': int(line + under * space),
                             'x0': x0, 'x1': x1, 'own': True})
    return rows


def _split_stacked(band: dict, letters: list[tuple], space: float) -> list[dict]:
    """Splits one tall word band into separate stacked verse rows when two or more overlapping baselines exist."""
    height = band['bottom'] - band['top'] + 1
    if not STAGGER or height < 1.65 * space:
        return [band]
    inside = [
        (x, y, w, h) for x, y, w, h in letters
        if y + h / 2 >= band['top'] and y + h / 2 <= band['bottom']
        and x + w / 2 >= band['x0'] and x + w / 2 <= band['x1']
    ]
    if len(inside) < 2 * STAGGER[0]:
        return [band]
    parts = _staggered(inside, space, band['x0'], band['x1'])
    if len(parts) < 2:
        return [band]
    parts.sort(key=lambda row: row['top'])
    # Require vertical separation and horizontal overlap so stacked verses split without breaking refrains.
    for first, second in zip(parts, parts[1:]):
        if second['top'] < first['bottom'] - 0.25 * space or second['bottom'] - first['bottom'] < 1.15 * space:
            return [band]
        overlap = min(first['x1'], second['x1']) - max(first['x0'], second['x0'])
        narrower = min(first['x1'] - first['x0'], second['x1'] - second['x0'])
        if narrower <= 0 or overlap < 0.30 * narrower:
            return [band]
    return [
        {'top': row['top'], 'bottom': row['bottom'], 'x0': band['x0'], 'x1': band['x1'], 'stacked': True}
        for row in parts
    ]


def word_rows(layers: dict) -> list[dict]:
    """The rows of the words of a page for the step that reads the words: the bands of word_bands(), and with them
    the rows of a stretch where the rows stand staggered (STAGGER; 'own': True) and the row that each such row
    goes on ('with', see BESIDE), the row that the second row under a staff is the other half of ('twin', see
    HEIGHTS), and the row of few words of a stretch with no band ('few': True, see SPARSE). The notes are read with
    the bands alone, as they were."""
    return word_bands(layers, True)


def lyric_rows(layers: dict, marks: list[dict], timed: list[dict]) -> list[dict]:
    """Check sparse rows again if a recognized dynamic can account for all the letters."""
    bands = layers['words']
    if not any(band.get('few') for band in bands):
        return bands
    assigned = {(m['mark'], m['x'], m['y']) for m in timed}
    boxes = [m['level_box'] for m in marks if 'level_box' in m and (m['mark'], m['x'], m['y']) in assigned]
    if not any(b.get('few') and top <= b['top'] and b['bottom'] < bottom
               for _, top, _, bottom in boxes for b in bands):
        return bands
    return word_bands(layers, True, level_boxes=boxes)


def word_bands(layers: dict, staggered: bool = False, *, level_boxes=()) -> list[dict]:
    """The bands of the words of a page, from their letters: {'top', 'bottom' (rows), 'x0', 'x1' (columns)} each.

    A letter is a small piece of ink that touches nothing else, and the letters of a row of words stand side by
    side: a row of the page that crosses many of them is a row of words, however few the words are. A stem, a note
    beside the staff and a ledger line are larger, flatter or stand alone."""
    if not WORDS:
        return []
    bare, space = layers['bare'], layers['space']
    bare_u8 = bare if bare.dtype == np.uint8 else bare.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bare_u8, connectivity=8)
    low, high, wide, flat = LETTERS
    if count > 1:
        s = stats[1:count]
        sw, sh = s[:, 2], s[:, 3]
        keep_l = (sh >= low * space) & (sh <= high * space) & (sw <= wide * space) & (sw <= flat * sh)
        l_idx = np.flatnonzero(keep_l) + 1
        letters = [(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])) for i in l_idx.tolist()]
        pieces = {box: int(i) for box, i in zip(letters, l_idx.tolist())}
    else:
        letters = []
        pieces = {}

    def bow(letter: tuple) -> bool:
        # A slur that crosses a row of words (see HEIGHTS): one thin stroke that bends.
        x, y, w, h = letter
        if w < HEIGHTS[2] * h:
            return False
        ink = (labels[y:y + h, x:x + w] == pieces[letter]).astype(np.int8)
        edges = np.diff(np.vstack([np.zeros((1, w), np.int8), ink, np.zeros((1, w), np.int8)]), axis=0)
        if (edges == 1).sum(axis=0).max() > 1:
            return False
        return int(ink.sum(axis=0).max()) <= HEIGHTS[3] * h
    bands = []
    for top, bottom, upper, lower in _gaps(layers):
        cover = np.zeros(bottom - top, dtype=int)
        for x, y, w, h in letters:
            if y >= top and y + h <= bottom:
                cover[y - top:y + h - top] += 1
        high_stretch = False
        whole = cover.copy()
        while True:
            peak = int(cover.argmax())
            if cover[peak] < LINE[0]:
                break
            floor = max(2, LINE[1] * cover[peak])
            first = last = peak
            while first > 0 and cover[first - 1] >= floor:
                first -= 1
            while last + 1 < len(cover) and cover[last + 1] >= floor:
                last += 1
            if LINE[2] * space <= last - first + 1 <= LINE[3] * space:
                band = {'top': top + first, 'bottom': top + last,
                        'x0': int(min(upper['x0'], lower['x0'])), 'x1': int(max(upper['x1'], lower['x1']))}
                if staggered:
                    bands.extend(_split_stacked(band, letters, space))
                else:
                    bands.append(band)
            elif last - first + 1 > LINE[3] * space:
                high_stretch = True
            edge = int(0.3 * space)
            cover[max(0, first - edge):last + edge + 1] = 0
        if (SPARSE and staggered and not high_stretch and top >= upper['rows'][4] and whole.size
                and not any(top <= band['top'] < bottom for band in bands)):
            peak = int(whole.argmax())
            if whole[peak] >= SPARSE:
                floor = max(2, LINE[1] * whole[peak])
                first = last = peak
                while first > 0 and whole[first - 1] >= floor:
                    first -= 1
                while last + 1 < len(whole) and whole[last + 1] >= floor:
                    last += 1
                if LINE[2] * space <= last - first + 1 <= LINE[3] * space:
                    sp_band = {'top': top + first, 'bottom': top + last, 'few': True,
                               'x0': int(min(upper['x0'], lower['x0'])), 'x1': int(max(upper['x1'], lower['x1']))}
                    bands.append(sp_band)
                    # Detect an aligned short Verse-2 sparse row directly under `sp_band` (e.g. 'us.' under 'насъ.').
                    sub_top = top + last + max(1, int(round(0.10 * space)))
                    sub_bot = min(bottom, top + last + int(round(2.40 * space)))
                    if sub_bot - sub_top >= int(round(0.50 * space)):
                        sp_lets = [
                            (x, y, w, h) for x, y, w, h in letters
                            if sp_band['top'] <= y + h / 2 <= sp_band['bottom']
                            and sp_band['x0'] <= x + w / 2 <= sp_band['x1']
                        ]
                        if sp_lets:
                            ax0 = min(x for x, _, _, _ in sp_lets) - 0.8 * space
                            ax1 = max(x + w for x, _, w, _ in sp_lets) + 0.8 * space
                            sub_cov = np.zeros(sub_bot - sub_top, dtype=int)
                            for x, y, w, h in letters:
                                if y >= sub_top and y + h <= sub_bot and ax0 <= x + w / 2 <= ax1:
                                    sub_cov[y - sub_top:y + h - sub_top] += 1
                            p2 = int(sub_cov.argmax()) if sub_cov.size else 0
                            if sub_cov.size and sub_cov[p2] >= 2:
                                fl2 = max(1, int(round(LINE[1] * sub_cov[p2])))
                                f2 = l2 = p2
                                while f2 > 0 and sub_cov[f2 - 1] >= fl2:
                                    f2 -= 1
                                while l2 + 1 < len(sub_cov) and sub_cov[l2 + 1] >= fl2:
                                    l2 += 1
                                if 0.45 * space <= l2 - f2 + 1 <= LINE[3] * space:
                                    bands.append({'top': sub_top + f2, 'bottom': sub_top + l2, 'few': True,
                                                  'x0': sp_band['x0'], 'x1': sp_band['x1']})
        if STAGGER and staggered and high_stretch:
            # The letters between these two staves that stand in no row: with the stretch, the short rows beside it.
            found = [band for band in bands if top <= band['top'] < bottom]
            left, right = int(min(upper['x0'], lower['x0'])), int(max(upper['x1'], lower['x1']))
            rest = [(x, y, w, h) for x, y, w, h in letters if y >= top and y + h <= bottom
                    and x + w > left and x < right
                    and not any(band['top'] <= y + h / 2 <= band['bottom'] for band in found)]
            bands.extend(_staggered(rest, space, left, right))
        elif STAGGER and HEIGHTS and staggered and top >= upper['rows'][4]:
            # Single shifted-height word beside a normal lyric band (e.g. a word raised to clear a bass stem):
            # detect as a sibling row so _beside() links it via HEIGHTS ('twin') and trims the main band's edge.
            found = [band for band in bands if top <= band['top'] < bottom]
            if len(found) == 1 and not found[0].get('own') and not found[0].get('few'):
                main = found[0]
                left, right = int(min(upper['x0'], lower['x0'])), int(max(upper['x1'], lower['x1']))
                main_h = max(1, main['bottom'] - main['top'])
                main_lets = [
                    (x, y, w, h) for x, y, w, h in letters
                    if main['top'] <= y + h / 2 <= main['bottom']
                    and main['x0'] <= x + w / 2 <= main['x1'] and not bow((x, y, w, h))
                ]
                rest = [
                    (x, y, w, h) for x, y, w, h in letters
                    if y >= top and y + h <= bottom and x + w > left and x < right
                    and not (main['top'] <= y + h / 2 <= main['bottom'])
                    and 0.65 * main_h <= h <= 1.45 * main_h and not bow((x, y, w, h))
                ]
                if main_lets and len(rest) >= STAGGER[0]:
                    mx0 = min(x for x, _, _, _ in main_lets)
                    mx1 = max(x + w for x, _, w, _ in main_lets)
                    for sub in _staggered(rest, space, left, right):
                        sub_lets = [
                            (x, y, w, h) for x, y, w, h in rest
                            if sub['top'] <= y + h / 2 <= sub['bottom']
                            and sub['x0'] <= x + w / 2 <= sub['x1']
                        ]
                        if len(sub_lets) < STAGGER[0]:
                            continue
                        sx0 = min(x for x, _, _, _ in sub_lets)
                        sx1 = max(x + w for x, _, w, _ in sub_lets)
                        vgap = max(main['top'] - sub['bottom'], sub['top'] - main['bottom'])
                        sub_h = sub['bottom'] - sub['top']
                        if (sx1 < mx0 - 0.5 * space or sx0 > mx1 + 0.5 * space) \
                                and vgap <= HEIGHTS[0] * max(main_h, sub_h) \
                                and 0.70 * main_h <= sub_h <= 1.50 * main_h:
                            bands.append({
                                'top': sub['top'], 'bottom': sub['bottom'],
                                'x0': max(left, int(sx0 - HEIGHTS[1] * space)),
                                'x1': min(right, int(sx1 + HEIGHTS[1] * space)),
                            })
                            # Trim the main band away from the shifted word so it doesn't slice half-letters.
                            if sx1 < mx0:
                                main['x0'] = max(main['x0'], int(mx0 - HEIGHTS[1] * space))
                            else:
                                main['x1'] = min(main['x1'], int(mx1 + HEIGHTS[1] * space))
                            break
        if staggered and top >= upper['rows'][4] and not any(top <= band['top'] < bottom for band in bands):
            # Fallback for tall handwritten or wide connected/cursive lyric CCs when strict band detection found nothing.
            left, right = int(min(upper['x0'], lower['x0'])), int(max(upper['x1'], lower['x1']))
            relaxed = [
                (int(x), int(y), int(w), int(h)) for x, y, w, h, _ in stats[1:count]
                if y >= top and y + h <= bottom and x + w > left and x < right
                and 0.28 * space <= h <= 2.8 * space and w <= 18.0 * space and w <= 10.0 * h
            ]
            # A printed dynamic can look like a connected word. Keep any other ink that can form a letter.
            if relaxed and any(all(x0 <= x and x + w <= x1 and y0 <= y and y + h <= y1
                                   for x, y, w, h in relaxed) for x0, y0, x1, y1 in level_boxes):
                relaxed = []
            if upper is not lower or len(relaxed) >= 4:
                rcover = np.zeros(bottom - top, dtype=int)
                for _, y, w, h in relaxed:
                    weight = min(6, max(1, int(round(w / (0.9 * space))))) if w > 2.2 * space else 1
                    rcover[y - top:y + h - top] += weight
                edge = int(0.3 * space)
                least = SPARSE or 4
                while True:
                    rpeak = int(rcover.argmax()) if rcover.size else 0
                    if not rcover.size or rcover[rpeak] < least:
                        break
                    rfloor = max(2, LINE[1] * rcover[rpeak])
                    rfirst = rlast = rpeak
                    while rfirst > 0 and rcover[rfirst - 1] >= rfloor:
                        rfirst -= 1
                    while rlast + 1 < len(rcover) and rcover[rlast + 1] >= rfloor:
                        rlast += 1
                    max_rh = (3.8 * space if (upper is not lower and upper.get('system') == lower.get('system'))
                              else 2.8 * space)
                    rh = rlast - rfirst + 1
                    if LINE[2] * space <= rh <= max_rh and rh <= 0.65 * (bottom - top) and right > left:
                        cand_b = {'top': top + rfirst, 'bottom': top + rlast,
                                  'x0': left, 'x1': right, 'few': True}
                        if rh > 2.4 * space:
                            bands.extend(_split_stacked(cand_b, relaxed, space))
                        else:
                            bands.append(cand_b)
                    rcover[max(0, rfirst - edge):rlast + edge + 1] = 0
        if staggered and top >= upper['rows'][4]:
            gap_bands = [band for band in bands if top <= band['top'] < bottom]
            # Promote inter-system cursive handwritten lyric rows mistakenly marked 'few' because joined cursive words
            # count as fewer connected components than LINE[0], even though their ink spans the full lyric line.
            if upper is not lower and upper.get('system') == lower.get('system'):
                left_g, right_g = int(min(upper['x0'], lower['x0'])), int(max(upper['x1'], lower['x1']))
                for gb in gap_bands:
                    if not gb.get('few'):
                        continue
                    r_in = [
                        (int(x), int(y), int(w), int(h)) for x, y, w, h, _ in stats[1:count]
                        if y + h / 2 >= gb['top'] - 0.6 * space and y + h / 2 <= gb['bottom'] + 0.6 * space
                        and x + w > left_g and x < right_g
                        and 0.28 * space <= h <= 2.8 * space and w <= 18.0 * space and w <= 10.0 * h
                    ]
                    if len(r_in) >= 5:
                        tot_rw = sum(w for _, _, w, _ in r_in)
                        span_rw = max(x + w for x, _, w, _ in r_in) - min(x for x, _, _, _ in r_in)
                        if tot_rw >= 12.0 * space and span_rw >= 0.50 * max(1, right_g - left_g):
                            gb.pop('few', None)
            # Drop a thin diacritic/macron band (e.g. Greek/Arabic breves & macrons) sitting right above a lyric band.
            if len(gap_bands) >= 2:
                gap_bands.sort(key=lambda b: b['top'])
                drop_gb: set[int] = set()
                for b_up, b_dn in zip(gap_bands, gap_bands[1:]):
                    if b_up.get('few') or b_dn.get('few'):
                        continue
                    x_ov = min(b_up['x1'], b_dn['x1']) - max(b_up['x0'], b_dn['x0'])
                    if x_ov < 0.35 * max(1, b_up['x1'] - b_up['x0']):
                        continue
                    if (b_up['bottom'] - b_up['top']) > 1.05 * space and b_dn['top'] >= b_up['bottom']:
                        continue
                    if (b_dn['top'] - b_up['bottom']) > 0.50 * space:
                        continue
                    up_hs = [h for x, y, w, h in letters
                             if b_up['top'] <= y + h / 2 <= b_up['bottom'] and b_up['x0'] <= x + w / 2 <= b_up['x1']]
                    dn_hs = [h for x, y, w, h in letters
                             if b_dn['top'] <= y + h / 2 <= b_dn['bottom'] and b_dn['x0'] <= x + w / 2 <= b_dn['x1']]
                    if up_hs and dn_hs:
                        med_up = float(np.median(up_hs))
                        med_dn = float(np.median(dn_hs))
                        is_ov = b_dn['top'] < b_up['bottom']
                        if (med_up <= 0.72 * space and med_up < 0.60 * med_dn) or (
                            is_ov and (med_up < 0.78 * med_dn or (b_up['x1'] - b_up['x0']) < 0.85 * (b_dn['x1'] - b_dn['x0']))
                        ):
                            drop_gb.add(id(b_up))
                if drop_gb:
                    bands = [b for b in bands if id(b) not in drop_gb]
        if BESIDE and staggered:
            _beside([band for band in bands if top <= band['top'] < bottom], letters,
                    bow if HEIGHTS and top >= upper['rows'][4] else None, space)
    bands.sort(key=lambda band: band['top'])
    for band in bands:
        for mark in ('with', 'twin'):
            if mark in band:
                band[mark] = next(number for number, other in enumerate(bands) if other is band[mark])
    return bands


def _beside(bands: list[dict], letters: list[tuple], bow=None, space: float = 0.0) -> None:
    """Marks the rows between two staves that go on the first of them (see BESIDE): band['with'] = that first row.
    With `bow` (it tells a slur from a letter), the rows under a staff are also looked at as one row that the page
    prints at two heights (HEIGHTS): band['twin'] = the first row, and band['reach'] the columns of the letters of the
    first row and of this one."""
    def reach(band: dict, bows=None) -> tuple[int, int]:
        inside = [(x, x + w) for x, y, w, h in letters
                  if band['top'] <= y + h / 2 <= band['bottom'] and band['x0'] <= x + w / 2 <= band['x1']
                  and not (bows and bows((x, y, w, h)))]
        return (min(x for x, _ in inside), max(x for _, x in inside)) if inside else (band['x0'], band['x1'])

    bands = sorted(bands, key=lambda band: band['top'])
    if len(bands) < 2:
        return
    first = bands[0]
    taken = [reach(first)]
    if HEIGHTS and bow and not any(band.get('own') or band.get('few') for band in bands[:2]):
        # Each half of a row at two heights was found as a row of its own, as wide as the staves.
        second = bands[1]
        (start, end), (low, high) = reach(first, bow), reach(second, bow)
        tall = max(first['bottom'] - first['top'], second['bottom'] - second['top'])
        if (high < start or low > end) and second['top'] - first['bottom'] <= HEIGHTS[0] * tall:
            second['twin'], second['reach'] = first, (int(start), int(end), int(low), int(high))
            if low > end:
                x0 = max(second['x0'], int(low - HEIGHTS[1] * space))
                if x0 < second['x1']:
                    second['x0'] = x0
            else:
                x1 = min(second['x1'], int(high + HEIGHTS[1] * space))
                if x1 > second['x0']:
                    second['x1'] = x1
    for band in bands[1:]:
        if not (band.get('own') or first.get('own')):
            continue
        low, high = reach(band)
        if all(high < start or low > end for start, end in taken):
            band['with'] = first
            taken.append((low, high))


def cut_stems(layers: dict, heads: list[dict], bands: list[dict]) -> int:
    """Ends each stem that runs into a band of words where the band begins: its 'end' is the last row of its own ink
    before the band, and stem['words'] holds the band's rows, so that nothing in the band counts as its flag.
    stem['full'] keeps the end that was found first (see scorereader.symbols.WORD_BEAMS), and stem['own'] the row where
    the stem's own ink ends in the band, without a break (see scorereader.symbols.THIN_FULL). Returns how many stems
    were cut."""
    if not bands:
        return 0
    bare, space = layers['bare'], layers['space']
    near = WORDS_NEAR * space
    cut = 0
    for head in heads:
        for stem in head['stems']:
            down = stem['direction'] == 'down'
            for band in bands:
                if not band['x0'] <= stem['x'] <= band['x1']:
                    continue
                # The head stands outside the band, and the stem's end lies in it or at its edge.
                if band['top'] - near <= head['cy'] <= band['bottom'] + near:
                    continue
                if down and not (head['cy'] < band['top'] and band['top'] - near <= stem['end'] <= band['bottom'] + space):
                    continue
                if not down and not (head['cy'] > band['bottom'] and band['top'] - space <= stem['end'] <= band['bottom'] + near):
                    continue
                edge = int(band['top'] - 1) if down else int(band['bottom'] + 1)
                # The stem's own ink ends at the band or before it: the last inked row on the way from the head.
                limit = int(head['cy'])
                row, letter = limit, False
                for column in ([int(round(stem['x'])), int(stem['mid'])] if STEM_MID and 'mid' in stem else [int(round(stem['x']))]):
                    strip = bare[:, max(0, column - 2):column + 3].any(axis=1)
                    reach = edge
                    while (reach > limit if down else reach < limit) and not strip[reach]:
                        reach += -1 if down else 1
                    if STEM_GAP and reach == edge:
                        # Ink at the edge of the band can be a letter that stands outside the band, in the stem's
                        # column: then paper lies between the letter and the stem, and the stem ends at the paper.
                        step, empty, at = (-1 if down else 1), 0, edge
                        while (at > limit if down else at < limit) and abs(at - edge) <= STEM_GAP[1] * space:
                            if strip[at]:
                                if empty >= STEM_GAP[0] * space:
                                    reach, letter = at, True
                                    break
                                empty = 0
                            else:
                                empty += 1
                            at += step
                    # The far end of the way can lie in a letter, beside the stem: the stem's own column reaches the band.
                    if (reach > row) if down else (reach < row) or row == limit:
                        if column != int(round(stem['x'])) and reach != row:
                            stem['x'] = column
                        row = reach
                # A head that stands right over the words has no stem left; its stem still ends there.
                stem['full'] = stem['end']
                # The stem's own end: its ink goes on into the band without a break, as far as it was found before.
                own, away = row, (1 if down else -1)
                if not letter:
                    strip = bare[:, max(0, int(round(stem['x'])) - 2):int(round(stem['x'])) + 3].any(axis=1)
                    while 0 <= own + away < len(strip) and strip[own + away] and (own - stem['full']) * away < 0:
                        own += away
                stem['own'] = own
                stem['end'] = row
                stem['words'] = (band['top'], band['bottom'])
                if letter:
                    # The rows of that letter are rows of words for this stem: its ink is no flag.
                    stem['words'] = (min(band['top'], row + 1), band['bottom']) if down else (band['top'], max(band['bottom'], row - 1))
                cut += 1
                break
    return cut
