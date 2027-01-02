"""Read articulations and pauses from a page with the staff lines removed."""
from __future__ import annotations

import cv2
import numpy as np


def _accent(piece: np.ndarray) -> bool:
    """An accent has two straight arms. Only the right ends meet."""
    h, w = piece.shape
    upper = piece.argmax(axis=0)
    lower = h - 1 - piece[::-1].argmax(axis=0)
    if h < 5 or w < 6:
        return False
    half = w // 2
    if np.mean((lower[:half] - upper[:half]) / h) < 0.57:
        return False
    if np.mean((lower[-w // 5:] - upper[-w // 5:]) / h) > 0.34:
        return False
    gap = piece[round(0.40 * h):round(0.60 * h), :half]
    # A heavy arm can reach the center. Check the entire right edge before accepting a smaller opening.
    fill = gap.mean()
    if fill > 0.10 and (fill > 0.16 or not _written_accent(piece)):
        return False
    t = np.arange(w) / w
    error = (abs(upper / h - t * 0.5) + abs((h - 1 - lower) / h - t * 0.5)) / 2
    return bool(np.mean(error) < 0.105)


def _comma(piece: np.ndarray) -> bool:
    """The top of a breath mark is round. The narrow tail bends to the left."""
    h, w = piece.shape
    if h < 5 or w < 3:
        return False
    upper = piece[:round(h * 0.5)]
    lower = piece[round(h * 0.63):]
    if upper.mean() < 0.65 or not 0.08 < lower.mean() < 0.55:
        return False
    if piece[round(h * 0.55):round(h * 0.75), :w // 3].mean() > 0.12:
        return False
    cols = np.arange(w) / w
    centers = (piece @ cols) / np.maximum(piece.sum(axis=1), 1)
    mid = centers[round(h * 0.6):round(h * 0.8)].mean()
    return bool(mid > 0.56 and mid - centers[-max(1, h // 7):].mean() > 0.15)


def _inside_arc(bare: np.ndarray, x: float, y: float, sp: float, below: bool = False) -> bool:
    """Check both sides of a curved fermata above or below the dot."""
    r = round(2 * sp)
    cx, cy = round(x), round(y)
    if min(cx, cy) < r or cx + r >= bare.shape[1] or cy + r >= bare.shape[0]:
        return False
    patch = bare[cy - r:cy + r + 1, cx - r:cx + r + 1]
    # The ends of a handwritten inverted fermata can stop below its dot.
    for side, wing in ((patch, 0.28), (patch[::-1], 0.42 if below else 0.28)):
        wings = side[r - round(wing * sp):r + round(0.18 * sp)]
        margin = round(0.47 * sp)
        if not wings[:, :r - margin].any() or not wings[:, r + margin:].any():
            continue
        center = max(1, round(0.28 * sp))
        # The two ends and the center of the arc must belong to the same stroke.
        _, groups = cv2.connectedComponents(side[:r + round(0.18 * sp)])
        ends = groups[-len(wings):]
        arc = groups[:r - round(0.32 * sp), r - center:r + center]
        for group in set(np.unique(ends[:, :r - margin])) & set(np.unique(ends[:, r + margin:])):
            if group and (arc == group).any(axis=0).mean() >= 0.85:
                return True
    return False


def _breath_tick(piece: np.ndarray) -> bool:
    """A short vertical breath mark tapers from a broad lobe to a narrow tip."""
    h, w = piece.shape
    end = h // 3
    lobe = piece[:2 * end].mean()
    return (lobe >= 0.72 and piece[end:2 * end].mean() >= 0.62
            and 0.23 < piece[-end:].mean() < lobe - 0.12 and piece[-1].sum() <= 0.72 * w)


def _pencil_strokes(grey: np.ndarray, staff: dict, level: int, *, below=False, inset=0.15, extent=5.7,
                    crossing=False):
    """Measure each stroke in a band above or below the staff."""
    sp, top = staff['space'], staff['rows'][0]
    if below:
        bottom = staff['rows'][4]
        start = max(0, round(bottom + inset * sp))
        band = grey[start:round(bottom + 4 * sp)]
    else:
        start = max(0, round(top - extent * sp))
        band = grey[start:max(0, round(top - inset * sp))]
    if sp < 12 or not band.size:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((band < level).astype(np.uint8))
    left, _, width, height, area = stats.T
    # A line can hide most of a pencil comma. Check the rest of that stroke inside the staff.
    min_height, max_fill = (0.42, 0.76) if crossing else (0.58, 0.65)
    keep = ((width >= 0.35 * sp) & (width <= 1.65 * sp) & (height >= min_height * sp)
            & (height <= 2.55 * sp) & (left > staff['x0'] + 2 * sp) & (left < staff['x1'] + 3 * sp)
            & (area > 0.17 * width * height) & (area < max_fill * width * height))
    for k in np.flatnonzero(keep):
        x, y, w, h, n = map(int, stats[k])
        cx, cy = x + w / 2, y + start + h / 2
        piece = labels[y:y + h, x:x + w] == k
        shade = band[y:y + h, x:x + w][piece].mean()
        if shade < 30:
            continue
        center = piece @ np.arange(w) / piece.sum(axis=1) / w
        profile = tuple(part.mean() for part in np.array_split(center, 4))
        cut = y == 0 if below else y + h == len(band)
        yield cx, cy, w / sp, h / sp, n / (w * h), shade, profile, cut


def _line_breath(bare: np.ndarray, staff: dict, x: float) -> tuple[float, float] | None:
    """Check for a matching comma across the bottom line of the upper staff."""
    sp, bottom = staff['space'], staff['rows'][4]
    left = max(0, round(x - sp))
    start = max(0, round(bottom - 1.3 * sp))
    band = bare[start:round(bottom + 1.6 * sp), left:round(x + sp)]
    if not band.size:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(band)
    for k in range(1, len(stats)):
        u, v, w, h, area = map(int, stats[k])
        cx, cy = left + u + w / 2, start + v + h / 2
        if (abs(cx - x) > 0.45 * sp or not start + v < bottom < start + v + h
                or not 0.85 * sp < h < 1.75 * sp or not 0.2 < w / h < 0.65
                or not 0.2 < area / (h * w) < 0.63):
            continue
        piece = labels[v:v + h, u:u + w] == k
        center = piece @ np.arange(w) / piece.sum(axis=1) / w
        lobe, neck, bend, tip = (part.mean() for part in np.array_split(center, 4))
        if neck > 0.55 and neck - lobe > 0.12 and bend > 0.53 and bend - tip > 0.18 and tip < 0.46:
            return cx, cy
    return None


def _crosses_line(grey: np.ndarray, x: float, line: float, sp: float, direction: int) -> bool:
    """Check for a narrow stroke in the first space inside the staff."""
    top, bottom = sorted(round(line + direction * d * sp) for d in (0.27, 0.68))
    band = grey[top:bottom, max(0, round(x - 0.5 * sp)):round(x + 0.5 * sp)] < 235
    return bool(band.size and 0.08 < band.mean() < 0.55 and band.any(axis=1).mean() >= 0.5)


def _crossing_tail(grey: np.ndarray, staff: dict, x: float, shade: float) -> tuple[float, float] | None:
    """Find the tail of the lower comma across the bottom line."""
    sp, lines = staff['space'], staff['rows']
    # Two flags on a chord can have the same shape. Check for a clear gap between the commas.
    gap = grey[round(lines[1] + 0.22 * sp):round(lines[3] - 0.22 * sp),
               max(0, round(x - 0.55 * sp)):round(x + 0.55 * sp)]
    if not gap.size or (gap < 170).any(axis=1).mean() > 0.45:
        return None
    strokes = _pencil_strokes(grey, staff, 235, below=True, inset=0.25, crossing=True)
    for bx, by, w, h, fill, value, curve, cut in strokes:
        start, mid, turn, end = curve
        if (cut and abs(x - bx) <= 0.72 * sp and abs(shade - value) <= 65 and value > 70
                and 0.42 < h < 1.7 and 0.32 < w / h < 1.4 and 0.21 < fill < 0.68
                and end < 0.4 and max(start, mid, turn) - end > 0.14
                and _crosses_line(grey, bx, lines[4], sp, -1)):
            return bx, by
    return None


def _paired_commas(grey: np.ndarray, staff: dict):
    """Find a comma for each voice on the same staff."""
    sp, top = staff['space'], staff['rows'][0]
    lower = None
    # Leave space for the top line when the staff curves across the page.
    for x, y, w, h, fill, shade, profile, cut in _pencil_strokes(grey, staff, 235, inset=0.24, crossing=True):
        lobe, neck, bend, tip = profile
        if cut and not (0.58 <= h < 2.2 and 0.22 < w / h < 1.4 and 0.17 < fill < 0.47
                        and lobe < 0.46 and neck - lobe > 0.125 and bend > 0.53 and tip > 0.55):
            # The lobe starts to the left of the neck. The lower tail turns back to the left.
            if not (0.42 < h < 1.4 and 0.55 < w / h < 1.3 and 0.34 < fill < 0.76 and shade > 75
                    and lobe < 0.38 and tip - lobe > 0.12 and bend > lobe and tip > neck
                    and _crosses_line(grey, x, top, sp, 1)):
                continue
            if tail := _crossing_tail(grey, staff, x, shade):
                yield x, y, *tail
            continue
        if not cut and not (shade > 145 and 1.1 < h < 2.05 and 0.19 < w / h < 0.65 and 0.21 < fill < 0.54
                            and lobe < 0.65 and neck - lobe > 0.12 and bend > 0.6 and 0.36 < tip < 0.8
                            and 1.1 < (top - y) / sp < 2.4):
            continue
        if lower is None:
            lower = list(_pencil_strokes(grey, staff, 235, below=True))
        for bx, by, bw, bh, density, grey_value, curve, clipped in lower:
            if (abs(x - bx) > 1.1 * sp or abs(shade - grey_value) > 85
                    or not 0.85 < bh < 2.5 or not 0.19 < bw / bh < 0.83 or not 0.15 < density < 0.54):
                continue
            start, mid, turn, end = curve
            # A line can hide the upper tail and the lower lobe.
            if clipped:
                if not (cut and shade > 60 and start > 0.45 and end < 0.53 and max(start, mid) - end > 0.2):
                    continue
            elif not (mid > 0.5 and turn > 0.52 and
                      (mid - start > 0.15 or (not cut and end < 0.55 and mid - end > 0.24))):
                continue
            yield x, y, bx, by
            break


def _opposed_chord(grey: np.ndarray, column: list[dict], sp: float) -> None:
    """Separate two voices if a scan puts both stems on one head or loses a stem."""
    if (len(column) not in (2, 3) or len({id(n['head']) for n in column}) != 2
            or len({n['length'] for n in column}) != 1):
        return
    high, low = max(column, key=lambda n: n['place']), min(column, key=lambda n: n['place'])
    if high['place'] == low['place'] or abs(high['x'] - low['x']) > 0.6 * sp:
        return
    if len(column) == 2 and high['voice'] == 1 and low['voice'] == 2:
        return
    # Check for an upstem on the right and a downstem on the left.
    stems = []
    for n, step in ((high, -1), (low, 1)):
        x, y = round(n['x']), round(n['head']['cy'])
        strip = grey[y + step * round(0.5 * sp):y + step * round(2.1 * sp):step,
                     x - step * round(0.36 * sp):x - step * round(1.3 * sp):-step]
        if not strip.size:
            return
        ink = (strip < 170).astype(np.uint8)
        coverage = cv2.dilate(ink, np.ones((1, max(1, round(0.13 * sp))), np.uint8)).mean(axis=0)
        if coverage.max() < 0.7:
            return
        stems.append(x - step * (round(0.36 * sp) + int(coverage.argmax())))
    column[:] = [high, low]
    for voice, (n, stem) in enumerate(zip(column, stems), 1):
        n.update(voice=voice, stem_x=stem)


def paired_breaths(grey: np.ndarray, staff: dict, index: int, bars: list) -> list[dict]:
    """Use two pencil commas and the stems to identify the voices before timing the notes."""
    sp = staff['space']
    marks = []
    for x, y, bx, by in _paired_commas(grey, staff):
        earlier = [(n['x'], bar, j) for bar in bars for j, col in enumerate(bar) for n in col
                   if not n.get('rest') and 0.25 * sp <= min(x, bx) - n['x'] <= 22 * sp]
        if not earlier:
            continue
        target, bar, j = max(earlier, key=lambda q: q[0])
        if len({n['place'] for n in bar[j] if not n.get('rest')}) == 2:
            # A short stem can also disappear from the adjacent chord in the same passage.
            for col in bar[max(0, j - 1):j + 2]:
                if not any(n.get('rest') for n in col):
                    _opposed_chord(grey, col, sp)
        for cx, cy in ((x, y), (bx, by)):
            marks.append(dict(mark='breath-mark', staff=index, x=cx, y=cy, target_x=target))
    return marks


def _light_commas(grey: np.ndarray, staves: list[dict]):
    """Check faint pencil curves beside the lyrics and in the space above the notes."""
    candidates = []
    for i, staff in enumerate(staves):
        sp, top = staff['space'], staff['rows'][0]
        if sp < 12:
            continue
        prior = i > 0 and staff.get('system') == staves[i - 1].get('system')
        extent = min(14, (top - staves[i - 1]['rows'][4]) / sp - 0.23) if prior else 4.8
        for below in (False, True):
            if below and i + 1 < len(staves) and staff.get('system') == staves[i + 1].get('system'):
                continue
            for x, y, w, h, fill, shade, profile, cut in _pencil_strokes(
                    grey, staff, 235, below=below, extent=extent):
                lobe, neck, bend, tip = profile
                if (cut or not 165 < shade < 221 or not 0.9 < h < 2.5 or not 0.25 < w / h < 1.3
                        or not 0.19 < fill < 0.51 or neck < 0.5 or bend < 0.5 or neck + bend < 1.17
                        or tip > 0.55 or max(neck, bend) - tip < 0.19 or bend - tip < 0.14):
                    continue
                if shade < 190 and not (h > 1.4 and neck > 0.73 and tip < 0.36):
                    continue
                if not below and prior and y - staves[i - 1]['rows'][4] < 3 * sp:
                    continue
                if any(abs(x - px) < sp and abs(y - py) < sp for _, px, py, *_ in candidates):
                    continue
                single = (1.35 < h and w / h < 0.65 and neck > 0.65 and fill < 0.46
                          and (neck - lobe > 0.14 or tip < 0.35))
                candidates.append((i, x, y, shade, single, below, prior))
    for i, x, y, shade, single, below, prior in candidates:
        sp = staves[i]['space']
        # A pencil comma can follow each verse between two staves.
        other = [(px, py) for j, px, py, g, *_ in candidates if j == i and abs(g - shade) < 30
                 and abs(px - x) < 1.4 * sp and 1.7 * sp < abs(py - y) < 5.5 * sp]
        if other and prior and not below:
            yield i - int(y < other[0][1]), x, y
        elif single or any(i != j and abs(shade - g) < 20 for j, _, _, g, *_ in candidates):
            yield i, x, y


def _pencil_breaths(grey: np.ndarray, staves: list[dict], known: int,
                    bare: np.ndarray) -> list[tuple[int, float, float]]:
    """Check faint curves before the ink mask removes the thin pencil strokes."""
    upper, lower, circled, ends = [], [], [], []
    curves, hooks, margin = [], [], []
    for i, staff in enumerate(staves):
        sp, top = staff['space'], staff['rows'][0]
        for cx, cy, w, h, fill, shade, profile, _ in _pencil_strokes(grey, staff, 190):
            rel = (top - cy) / sp
            lobe, neck, bend, tip = profile
            # A singer can add a comma on each staff after the last chord.
            # The upper comma crosses a line. The lower comma can lie beside the lyrics.
            if (i and staff.get('system') == staves[i - 1].get('system')
                    and 0.65 * sp < staff['x1'] - cx < 4 * sp and 1.5 < rel < 5
                    and 0.82 < h < 1.65 and 0.24 < w / h < 0.75 and 0.19 < fill < 0.59
                    and neck > 0.59 and neck - lobe > 0.08 and bend > 0.48 and bend - tip > 0.19 and tip < 0.46):
                prior = _line_breath(bare, staves[i - 1], cx)
                if prior:
                    ends.extend([(i - 1, *prior), (i, cx, cy)])
            # A singer can add a breath mark beyond the final barline.
            if cx > staff['x1']:
                if (0.4 < rel < 1.6 and 1.6 < h < 2.4 and 0.55 < w / h < 0.85
                        and lobe < 0.45 and bend > 0.78 and bend - tip > 0.06 and fill < 0.36):
                    margin.append((i, cx, cy))
                continue
            if 1.8 < rel < 4.8 and 1.35 < h < 2.1:
                if (0.2 < w / h < 0.5 and shade > 34 and 0.25 < fill < 0.56
                        and 0.25 < lobe < 0.68 and neck > 0.58 and bend > 0.6
                        and tip < 0.59 and max(neck, bend) - lobe > 0.14 and bend - tip > 0.14):
                    curves.append((i, cx, cy))
                elif (0.5 < w / h < 0.75 and lobe < 0.48 and neck > 0.56 and bend > 0.75
                      and tip > 0.66 and 0.22 < fill < 0.44):
                    hooks.append((i, cx, cy))
            if (0.4 < rel < 1.5 and 0.7 < w < 1.3 and h < 1.8
                    and 0.45 < w / h < 1.8 and 0.32 < fill < 0.62):
                # The top staff line can cut the tail off the upper mark.
                upper.append((i, cx, cy + max(0, 1.5 - h) * sp / 2))
            if not 0.4 < w / h < 0.85 or h < 0.85 or not 0.55 <= w <= 1.45:
                continue
            # The stroke curves to the right below the lobe. The tip turns back.
            if (shade > 55 and 1.35 < rel < 4.6 and h > 1.2
                    and lobe < 0.54 and neck > 0.48 and bend > 0.68
                    and bend - tip > 0.14 and bend - lobe > 0.2 and tip < 0.65):
                lower.append((i, cx, cy))
            if (shade > 125 and 1.1 < rel < 2.7 and h < 1.65 and max(neck, bend) - tip > 0.16
                    and max(neck, bend) > 0.65 and tip < 0.55 and 0.16 < fill < 0.52):
                # Check both sides of the pencil circle for a light continuous stroke.
                strip = grey[round(cy - 0.33 * sp):round(cy + 0.33 * sp)]
                sides = [strip[:, max(0, round(cx - 3.5 * sp)):round(cx - 0.55 * sp)],
                         strip[:, round(cx + 0.55 * sp):round(cx + 3.5 * sp)]]
                if all(((side > 130) & (side < 230)).any(axis=1).mean() > 0.82 for side in sides):
                    circled.append((i, cx, cy))
    pairs = []
    for i, cx, cy in lower:
        sp = staves[i]['space']
        if not i or staves[i].get('system') != staves[i - 1].get('system'):
            continue
        aligned = [m for m in upper if m[0] == i - 1 and abs(m[1] - cx) < 1.55 * sp]
        if aligned:
            pairs.extend([min(aligned, key=lambda m: abs(m[1] - cx)), (i, cx, cy)])
    if len(circled) > 1:
        pairs.extend(circled)
    # A single arc can be a parenthesis. Require the same pen style on another staff.
    if pairs and len({m[0] for m in curves}) > 1:
        pairs.extend(curves)
        pairs.extend(hooks)
        for i, cx, cy in margin:
            if any(j == i + 1 and x > staves[j]['x1'] - staves[j]['space'] for j, x, _ in curves):
                pairs.append((i, cx, cy))
    if known >= 2:
        faint = []
        for i, staff in enumerate(staves):
            sp, top = staff['space'], staff['rows'][0]
            for cx, cy, w, h, fill, shade, profile, cut in _pencil_strokes(grey, staff, 225):
                lobe, neck, bend, tip = profile
                if (top - cy < 1.55 * sp and cx < staff['x1'] + sp and shade > 145
                        and 0.56 < w < 1.05 and 0.34 < w / h < 1.15 and 0.72 < h < 2.1
                        and 0.25 < fill < 0.56 and 0.25 < lobe < 0.78 and 0.38 < neck < 0.78
                        and (bend > 0.66 or (cut and cx > staff['x1'] and bend > 0.62)) and tip > 0.37
                        and (bend - tip > 0.11 or (cut and bend - neck > 0.18))):
                    faint.append((i, cx, cy))
        if len({m[0] for m in faint}) > 1:
            pairs.extend(faint)
    pairs.extend(_light_commas(grey, staves))
    return pairs + ends


def _comma_profile(bare: np.ndarray, x: float, y: float, sp: float, top: float) -> bool:
    """Check the upper lobe and the start of the tail after staff line removal."""
    patch = bare[max(0, round(y - 0.76 * sp)):round(y + 0.76 * sp),
                 max(0, round(x - 0.45 * sp)):round(x + 0.45 * sp)]
    ink = patch[patch.any(axis=1)]
    h, w = ink.shape
    if h < max(6, 0.6 * sp):
        return False
    mass = ink.sum(axis=1)
    if mass.max() < 0.48 * sp:
        return False
    centers = (ink @ np.arange(w)) / mass
    neck = centers[round(0.55 * h):round(0.8 * h)].mean()
    if neck < 0.5 * w:
        return False
    if h <= sp:
        # The short end of a slur can point to the right across the staff line.
        bend = neck - centers[-max(1, h // 6):].mean()
        if y > top or (y > top - 0.32 * sp and bend < 0.12 * w):
            return False
        # Small dots and wedges have straight sides or a centered tip.
        lobe = ink[mass >= 0.72 * mass.max()]
        mid = np.median(lobe.argmax(axis=1) + w - 1 - lobe[:, ::-1].argmax(axis=1)) / 2
        if neck - mid < 0.035 * w:
            return False
        # A short slur can end at a staff line with a stroke to the right.
        tip = slice(-max(1, h // 5), None)
        if mass.max() > 0.9 * h or (centers[tip].mean() > neck and mass[tip].mean() > 0.36 * mass.max()):
            return False
    return True


def _lyric_comma(bare: np.ndarray, x: float, y: float, sp: float) -> bool:
    """A small handwritten breath mark can sit directly below a comma in the lyric."""
    patch = bare[max(0, round(y - 4.4 * sp)):max(0, round(y - 1.25 * sp)),
                 max(0, round(x - sp)):round(x + sp)]
    if not patch.size:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(patch)
    return any(0.22 * sp <= w <= 0.55 * sp and 0.4 * sp < h < 0.92 * sp
               and 0.35 < w / h < 0.8 and area > 0.62 * w * h
               for _, _, w, h, area in stats[1:])


def _isolated_comma(bare: np.ndarray, x: float, y: float, sp: float, top: float) -> bool:
    """Reject a semicolon, an exclamation point, or the curved end of a letter."""
    def area(x0, x1, y0, y1):
        sample = bare[max(0, round(y + y0 * sp)):max(0, round(y + y1 * sp)),
                      max(0, round(x + x0 * sp)):max(0, round(x + x1 * sp))]
        return sample.sum() / sp ** 2

    # The end of a slur can leave a short stroke below the top line.
    if y > top and not area(-0.4, 0.4, (top - y) / sp - 1, (top - y) / sp - 0.12):
        return False
    if not _comma_profile(bare, x, y, sp, top) or _inside_arc(bare, x, y, sp):
        return False
    # A thin barline can start at the tip. A hairpin can pass above the lobe.
    if area(-0.45, 0.45, -1.1, -0.74) > 0.065 and area(-1.2, 1.2, -1.1, -0.74) < 0.36:
        return False
    if area(-0.45, 0.45, 0.74, 1.1) > 0.1:
        return False
    if area(0.46, 1.05, -0.65, 0.3) > 0.12:
        # A barline beside the mark continues well above and below the lobe.
        side = bare[max(0, round(y - 1.5 * sp)):round(y + 1.5 * sp),
                    round(x + 0.46 * sp):round(x + 1.05 * sp)]
        if not side.size or not side.all(axis=0).any():
            return False
    # The preceding note can overlap the left margin near the top staff line.
    return y >= top - sp or area(-1.05, -0.46, -0.65, 0.3) <= 0.12


def _written_accent(piece: np.ndarray) -> bool:
    """Check the right edge of two strokes that meet at an offset tip."""
    h, w = piece.shape
    if min(w, h) < 7 or piece[round(0.43 * h):round(0.57 * h), :round(0.35 * w)].mean() > 0.15:
        return False
    y, x = np.nonzero(piece)
    tip = y[x >= 0.87 * (w - 1)].mean()
    if not 0.16 * (h - 1) < tip < 0.84 * (h - 1):
        return False
    # A stem or a letter can have a straight right edge through the tip.
    edge = piece[:, ::-1].argmax(axis=1) / (w - 1)
    ends = edge[:2].mean(), edge[-2:].mean()
    if min(ends) < 0.24 or max(ends) < 0.55:
        return False
    fit = np.interp(np.arange(h), (0, tip, h - 1), (ends[0], 0, ends[1]))
    return bool(np.abs(edge - fit).mean() < 0.13)


def _steep_accent(piece: np.ndarray) -> bool:
    """A steep lower arm can make a handwritten accent look like the digit seven."""
    h, w = piece.shape
    if min(h, w) < 10:
        return False
    # The short upper arm has ink across most of the width. The lower arm ends on the left.
    top = piece[:round(0.32 * h)]
    if (top.sum(axis=1).max() < 0.63 * w or top[:, -2:].sum() < 2
            or piece[round(0.42 * h):round(0.58 * h), :w // 6].mean() > 0.14):
        return False
    start = round(0.3 * h)
    edge = piece[start:, ::-1].argmax(axis=1) / (w - 1)
    return (edge[:2].mean() < 0.28 and edge[-2:].mean() > 0.58
            and np.abs(edge - np.linspace(edge[0], edge[-1], len(edge))).mean() < 0.1)


def _compact_accents(labels: np.ndarray, stats: np.ndarray, staves: list[dict],
                     by_staff: list[list[dict]], out: list[dict]) -> None:
    """Check small accents near the tips of upstems."""
    left, row, width, height, area = stats.T
    repeated = []
    for i, (staff, heads) in enumerate(zip(staves, by_staff)):
        sp = staff['space']
        top = staff['rows'][0]
        above = (row >= top - 3 * sp) & (row + height <= top)
        # The cut between systems can put an accent and the tip of its stem on different strips.
        cut = staff.get('top')
        previous = staves[i - 1].get('bottom') if i else None
        if cut is not None and previous is not None and previous < cut and top - cut < 2 * sp:
            above |= (row + height <= previous) & (row + height >= previous - 0.25 * sp)
        small = (above & (width >= 0.75 * sp) & (width < 1.1 * sp) & (height >= 0.6 * sp)
                 & (height <= sp) & (width >= height) & (width < 1.65 * height)
                 & (area >= 0.3 * width * height) & (area <= 0.6 * width * height))
        for k in np.flatnonzero(small):
            x, y, w, h, _ = map(int, stats[k])
            cx, cy = x + w / 2, y + h / 2
            split = cut is not None and cy < cut
            nearby = heads if split else [h for h in heads if any(0.25 * sp < s['end'] - cy < 1.5 * sp
                                                                 for s in h.get('stems', ()))]
            head = _near_head(nearby, cx, cy, sp, 'accent')
            if head is None or abs(head['cx'] - cx) > 0.62 * sp:
                continue
            if split:
                band = labels[cut:cut + round(1.3 * sp), x + w:x + w + round(0.6 * sp)]
                if not band.size or (band > 0).sum(axis=0).max() < 0.9 * sp:
                    continue
            piece = labels[y:y + h, x:x + w] == k
            mark = dict(mark='accent', x=cx, y=cy, staff=i, target_x=float(head['cx']))
            if not split and _written_accent(piece) and w > 1.3 * h:
                out.append(mark)
            elif _steep_accent(piece):
                repeated.append((mark, split))
    # Two complete examples distinguish a repeated accent from an isolated number or letter.
    if sum(not split for _, split in repeated) >= 2:
        out.extend(mark for mark, _ in repeated)


def _accent_rows(labels: np.ndarray, stats: np.ndarray, keep: np.ndarray, staff: dict,
                 heads: list[dict], index: int, out: list[dict]) -> None:
    """Check three consecutive attacks for a row of handwritten accents."""
    sp = staff['space']
    top, bottom = staff['rows'][0], staff['rows'][-1]
    candidates = []
    for k in np.flatnonzero(keep & (stats[:, 2] >= 0.9 * sp) & (stats[:, 3] >= 0.65 * sp)):
        x, y, w, h, area = map(int, stats[k])
        cx, cy = x + w / 2, y + h / 2
        if (not (top - 4 * sp <= cy < top - 0.35 * sp or bottom + 0.35 * sp < cy <= bottom + 4 * sp)
                or w > 2 * sp or h > 1.6 * sp or not 0.8 <= w / h <= 2.1 or not 0.2 <= area / (w * h) <= 0.56):
            continue
        if not _written_accent(labels[y:y + h, x:x + w] == k):
            continue
        head = _near_head(heads, cx, cy, sp, 'accent')
        if head is not None and abs(head['cx'] - cx) < 0.7 * sp:
            candidates.append((cx, cy, float(head['cx'])))
    candidates.sort()
    for a, b, c in zip(candidates, candidates[1:], candidates[2:]):
        if any(not 1.5 * sp < x2 - x1 < 9 * sp or abs(y1 - y2) > 0.55 * sp
               for (x1, y1, _), (x2, y2, _) in ((a, b), (b, c))):
            continue
        if any(a[2] < h['cx'] < c[2] and min(abs(h['cx'] - p[2]) for p in (a, b, c)) > sp for h in heads):
            continue
        for cx, cy, target in (a, b, c):
            if not any(m['mark'] == 'accent' and abs(m['x'] - cx) < 0.6 * sp
                       and abs(m['y'] - cy) < 0.6 * sp for m in out):
                out.append(dict(mark='accent', x=cx, y=cy, staff=index, target_x=target))


def _accents(bare: np.ndarray, staves: list[dict], by_staff: list[list[dict]], out: list[dict]) -> None:
    """A slur or a stem can touch an arm of an accent."""
    sp = float(np.median([s['space'] for s in staves]))
    scale = 11 / sp
    if min(bare.shape) < 3 * sp:
        return
    band = cv2.resize(bare * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for height in (8, 13):
        temp = np.zeros((height + 7, 24), np.uint8)
        points = np.int32([(3, 3), (20, 3 + height // 2), (3, 3 + height)])
        cv2.polylines(temp, [points], False, 255, 1, cv2.LINE_AA)
        scores = cv2.matchTemplate(band, temp, cv2.TM_CCOEFF_NORMED)
        peaks = cv2.dilate(scores, np.ones((7, 7), np.uint8))
        for row, col in zip(*np.where((scores >= 0.65) & (scores == peaks))):
            x = (int(col) + temp.shape[1] / 2) / scale
            y = (int(row) + temp.shape[0] / 2) / scale
            if any(m['mark'] == 'accent' and abs(m['x'] - x) < 0.5 * sp and abs(m['y'] - y) < 0.5 * sp for m in out):
                continue
            patch = band[row:row + len(temp), col:col + temp.shape[1]]
            # A slur can match one arm. A hairpin continues past the left edge.
            arms = (patch[:height // 2 + 2], patch[height // 2 + 5:])
            if min(arm[:, 3:11].max(axis=0).mean() for arm in arms) < 65:
                continue
            middle = height // 2 + 3
            tip = patch[:, 11:19]
            if min(side.max(axis=0).mean() for side in (tip[:middle], tip[middle + 1:])) < 115:
                continue
            if (patch[:, 3:11] > 100).sum(axis=0).mean() > 5.5:
                # A beam can fill the gap between the two arms.
                continue
            if col >= 11:
                left = band[max(0, row - 4):row + len(temp) + 4, col - 11:col + 1]
                lengths = [(side.max(axis=0) > 80).mean() for side in (left[:10], left[-10:])]
                # A shallow tip can match a short diminuendo or a beam that meets a staff line.
                # The two strokes of an accent stop at the left edge of the template.
                limit = 0.25 if height == 8 else 0.75
                if min(lengths) > limit or (height == 8 and max(lengths) == 1 and scores[row, col] < 0.85):
                    continue
            candidates = []
            for i, staff in enumerate(staves):
                target = _near_head(by_staff[i], x, y, staff['space'], 'accent')
                if target is not None:
                    candidates.append((abs(target['cy'] - y) + abs(target['cx'] - x), i, target))
            if candidates:
                _, i, target = min(candidates)
                out.append(dict(mark='accent', x=x, y=y, staff=i, target_x=float(target['cx'])))
    _adjacent_accents(band, scale, staves, by_staff, out)


def _adjacent_accents(band: np.ndarray, scale: float, staves: list[dict], by_staff: list[list[dict]],
                      out: list[dict]) -> None:
    """A slur can touch one arm of an accent in a row of accented notes."""
    known = [m for m in out if m['mark'] == 'accent']
    if not known:
        return
    # A small template follows the two arms and excludes the slur beyond them.
    tip = np.zeros((13, 15), np.uint8)
    cv2.polylines(tip, [np.int32([(1, 1), (13, 6), (1, 11)])], False, 255, 2, cv2.LINE_AA)
    for m in known:
        i = m['staff']
        staff = staves[i]
        sp = staff['space']
        # Search the same row within eleven staff spaces of a confirmed accent.
        cx, cy = round(m['x'] * scale), round(m['y'] * scale)
        x0, y0 = max(0, cx - 128), max(0, cy - 19)
        area = band[y0:cy + 19, x0:cx + 128]
        if min(area.shape) < 15:
            continue
        scores = cv2.matchTemplate(area, tip, cv2.TM_CCOEFF_NORMED)
        peaks = cv2.dilate(scores, np.ones((7, 7), np.uint8))
        for row, col in zip(*np.where((scores >= 0.73) & (scores == peaks))):
            x = (x0 + int(col) + 7.5) / scale
            y = (y0 + int(row) + 6.5) / scale
            if (staff['rows'][0] - 0.3 * sp < y < staff['rows'][-1] + 0.3 * sp
                    or abs(x - m['x']) < 1.5 * sp
                    or any(p['mark'] == 'accent' and abs(p['x'] - x) < sp
                           and abs(p['y'] - y) < sp for p in out)):
                continue
            head = _near_head(by_staff[i], x, y, sp, 'accent')
            if head is not None and abs(head['cx'] - x) < 1.25 * sp:
                out.append(dict(mark='accent', x=x, y=y, staff=i, target_x=float(head['cx'])))


def _bracketed(bare: np.ndarray, x: float, y: float, sp: float) -> bool:
    """Both parentheses must curve away from the comma."""
    patch = bare[max(0, round(y - 0.7 * sp)):round(y + 0.65 * sp)]
    for sign in (-1, 1):
        a, b = sorted(round(x + sign * gap * sp) for gap in (0.4, 1.5))
        side = patch[:, max(0, a):max(0, b)]
        rows = side[side.any(axis=1)]
        if side.any(axis=0).sum() > 0.55 * sp:
            return False
        if len(rows) < max(5, 0.7 * len(patch)) or rows.mean() > 0.4:
            return False
        middle = rows.argmax(axis=1) + rows.shape[1] - 1 - rows[:, ::-1].argmax(axis=1)
        end = len(rows) // 4
        if sign * (np.median(middle[end:-end]) - np.median(np.r_[middle[:end], middle[-end:]])) <= 0:
            return False
    return True


def _written_comma(bare: np.ndarray, piece: np.ndarray, x: int, y: int, sp: float, top: float) -> bool:
    """Follow a thin pen stroke that curves to the right and then back to the left."""
    h, w = piece.shape
    if h < 12 or not (1.12 * sp < h < 2.75 * sp and 0.17 < w / h < 0.76):
        return False
    fill = piece.mean()
    if (h < 1.7 * sp and w < 0.82 * sp and 0.5 < fill < 0.75 and piece[:h // 3].mean() > 0.55
            and piece[-(h // 3):].mean() < fill and _bracketed(bare, x + w / 2, y + h / 2, sp)):
        return True
    if not 0.17 < fill < 0.5:
        return False
    # A nearby letter or the end of a slur can produce the same curve.
    dx, dy = round(1.05 * sp), round(0.36 * sp)
    area = bare[max(0, y - dy):y + h + dy, max(0, x - dx):x + w + dx]
    if area.sum() - piece.sum() > 0.23 * sp ** 2:
        return False
    mass = piece.sum(axis=1)
    centers = (piece @ (np.arange(w) + 0.5)) / np.maximum(1, mass) / w
    start, _, mid, neck, lower, end = [part.mean() for part in np.array_split(centers, 6)]
    if w > 0.86 * sp:
        return 1.2 * sp < h < 1.85 * sp and mid > 0.67 and start > 0.49 and end < 0.24 and neck - end > 0.42
    if h > 1.7 * sp:
        # A handwritten number can follow a heading above the music.
        if y + h < top - 2 * sp:
            letters = bare[y:y + h, max(0, x - round(9 * sp)):x].any(axis=0)
            if letters.sum() > 2 * sp and letters[-round(3 * sp):].any():
                return False
        # A closing parenthesis has a matching stroke on the left.
        left = bare[y:y + h, max(0, x - round(3 * sp)):x]
        if left.shape[1] >= w:
            mirror = np.fliplr(piece).astype(np.uint8)
            if cv2.matchTemplate(left, mirror, cv2.TM_CCORR_NORMED).max() > 0.82:
                return False
            # A short instruction can separate two parentheses.
            phrase = bare[y:y + h, max(0, x - round(6 * sp)):x]
            if (phrase.sum() > sp ** 2
                    and cv2.matchTemplate(phrase, mirror, cv2.TM_CCORR_NORMED).max() > 0.75):
                return False
        # A note stem extends straight upward from a wide notehead.
        return (0.28 < fill and w / h < 0.42 and mass.max() < 0.8 * w and start < 0.75
                and max(mid, neck) > 0.64 and max(mid, neck, lower) - end > 0.14)
    if (fill > 0.3 and w / h < 0.4 and start < 0.45 and neck > 0.65
            and _lyric_comma(bare, x + w / 2, y + h / 2, sp)):
        return True
    # A faint tail can break away at the bottom of the bend.
    if fill < 0.35 and 0.28 < w / h < 0.72 and start < 0.32 and neck > 0.76 and end > 0.66:
        # A beam can sit below the tip of a slur. A detached tail is much narrower.
        below = bare[y + h + 1:y + h + round(0.75 * sp)]
        if below[:, max(0, x - round(sp)):x + w + round(sp)].any(axis=0).sum() > sp:
            return False
        ys, xs = np.nonzero(below[:, x:x + w])
        return len(xs) > 0.02 * sp ** 2 and xs.mean() < 0.73 * w and np.ptp(ys) > 0.15 * sp
    return False


def _bar_breaths(bare: np.ndarray, staff: dict) -> list[tuple[float, float]]:
    """Find the two arms of a V that meet the barline at the top of a staff."""
    sp = staff['space']
    if sp < 8 or not len(staff.get('barlines', ())):
        return []
    # A barline between two staves can also run through the center of the V.
    shape = np.zeros((51, 41), np.uint8)
    cv2.polylines(shape, [np.int32([(6, 5), (20, 40), (34, 5)])], False, 1, 2)
    cv2.line(shape, (20, 40), (20, 50), 1, 2)
    joined = shape.copy()
    cv2.line(joined, (20, 0), (20, 40), 1, 2)
    step, top = sp / 20, staff['rows'][0]
    found = []
    for x in staff['barlines']:
        transform = np.float32([[step, 0, x - 25 * step], [0, step, top - 45 * step]])
        crop = cv2.warpAffine(bare, transform, (51, 61), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        for mask in (shape, joined):
            scores = cv2.matchTemplate(crop, mask, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(scores)
            if best < 0.69:
                continue
            # Require ink along both arms. A vertical stroke alone can match the joined barline.
            arms = crop[v:v + 32, u:u + 41]
            if all(arms[:, a:b][shape[:32, a:b] > 0].mean() > 0.58 for a, b in ((0, 18), (23, 41))):
                found.append((float(x + (u - 5) * step), float(top + (v - 22.5) * step)))
                break
    return found


def _enclosed_v(labels, stats, keep, top, sp):
    """Find a small handwritten V between two curved parentheses above a staff."""
    if sp < 8:
        return
    _, row, width, height, _ = stats.T
    near = keep & (row + height < top) & (row > top - 3.5 * sp) & (height > .8 * sp)
    signs = near & (width > 1.15 * sp) & (height < 1.8 * sp) & (width > 1.1 * height)
    for k in np.flatnonzero(signs):
        x, y, w, h, count = map(int, stats[k])
        if not (.14 * w * h < count < .47 * w * h and w < 2.1 * h):
            continue
        # The left arm is short. The longer arm rises to the right.
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == k)
        low = np.median(xx[yy >= .77 * h]) / w
        if not .15 < low < .53:
            continue
        left = np.median(yy[xx < .15 * w]) / h
        right = np.median(yy[xx >= .82 * w]) / h
        if not .26 < left < .67 or right > .28:
            continue
        cx, cy = x + w / 2, y + h / 2
        sides = []
        for j in np.flatnonzero(near & (width < 1.35 * sp) & (width < .9 * height)):
            a, b, u, v, mass = map(int, stats[j])
            dx = a + u / 2 - cx
            if (not .88 * sp < abs(dx) < 1.85 * sp or abs(b + v / 2 - cy) > .45 * sp
                    or not .9 * h < v < 1.8 * h or not .12 * u * v < mass < .53 * u * v):
                continue
            # Compare both ends with the middle of the stroke. Reject straight lines.
            r, c = np.nonzero(labels[b:b+v, a:a+u] == j)
            middle = np.median(c[(r >= .35 * v) & (r <= .65 * v)])
            ends = (np.median(c[r < .2 * v]) + np.median(c[r >= .8 * v])) / 2
            if np.sign(dx) * (middle - ends) > .11 * u:
                sides.append(np.sign(dx))
        if sorted(sides) == [-1, 1]:
            yield cx, cy


def _v_breaths(bare: np.ndarray, staff: dict) -> list[tuple[float, float]]:
    """Read a large handwritten V above the staff. The arms can have breaks near the tip."""
    top, sp = staff['rows'][0], staff['space']
    x0, y0 = max(0, round(staff['x0'] - sp)), max(0, round(top - 5.2 * sp))
    strip = bare[y0:max(0, round(top - 0.35 * sp)), x0:round(staff['x1'] + sp)]
    if strip.size == 0 or len(strip) < 2 * sp:
        return []
    link = np.ones((round(0.7 * sp) | 1, round(1.2 * sp) | 1), np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(strip, link))
    found = []
    for k, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not (3.5 * sp <= w <= 7 * sp and h > 2.25 * sp):
            continue
        box = np.s_[y:y + h, x:x + w]
        rows, cols = np.nonzero((labels[box] == k) & (strip[box] > 0))
        if not len(rows):
            continue
        w, h = np.ptp(cols) + 1, np.ptp(rows) + 1
        if (not (2.5 * sp < w < 5.7 * sp and 2 * sp < h and 0.72 < w / h < 1.95)
                or y + rows.max() < len(strip) - 1.2 * sp or len(rows) > 0.22 * w * h):
            continue
        # Both arms start far apart and approach the center near the bottom.
        u = (cols - cols.min()) / w
        v = (rows - rows.min()) / h
        upper, lower = u[v < 0.35], u[v >= 0.65]
        if (not len(upper) or not len(lower) or np.mean(abs(upper - 0.5) < 0.22) > 0.08
                or np.mean(abs(lower - 0.5) < 0.17) < 0.28):
            continue
        if any(np.mean(sign * (upper - 0.5) > 0.29) < 0.12 for sign in (-1, 1)):
            continue
        # Separate stems and pencil marks can form the tips without both arms.
        middle = (0.35 < v) & (v < 0.65)
        if any(np.mean(middle & (sign * (u - 0.5) > 0.05)) < 0.06 for sign in (-1, 1)):
            continue
        if np.mean(abs(abs(2 * u - 1) - (1 - v))) < 0.24:
            found.append((float(x0 + x + cols.min() + w / 2), float(y0 + y + rows.min() + h / 2)))
    return found


def _pauses(bare: np.ndarray, staff: dict, *, high: bool = False) -> list[tuple[str, float, float]]:
    """Match the two slashes together. A staff line can divide either slash."""
    sp = staff['space']
    top = staff['rows'][0]
    x0 = max(0, round(staff['x0'] - sp))
    y0 = max(0, round(top - (7 if high else 5) * sp))
    y1 = round(top + (-2 if high else 3) * sp)
    patch = bare[y0:y1, x0:round(staff['x1'] + sp)]
    scale = 12 / sp
    if min(patch.shape) < 3 * sp:
        return []
    band = cv2.resize(patch * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    results = []
    # The comma has a round upper lobe and a taper at the lower left.
    comma = np.zeros((22, 15), np.uint8)
    cv2.circle(comma, (7, 7), 4, 255, -1)
    cv2.polylines(comma, [np.int32([(10, 6), (10, 11), (9, 14), (6, 17)])], False, 255, 1, cv2.LINE_AA)
    cv2.line(comma, (11, 8), (10, 13), 255, 1, cv2.LINE_AA)
    templates = []
    for run, gap, weight in ((11, 7, 1), (6, 5, 1), (18, 9, 2), (14, 6, 1)):
        slashes = np.zeros((30, run + gap + 8), np.uint8)
        for x in (3, 3 + gap):
            cv2.line(slashes, (x, 26), (x + run, 3), 255, weight, cv2.LINE_AA)
        templates.append(('caesura', slashes, 0.55 if run == 11 else 0.68, run, gap))
    templates.extend([('breath-mark', comma, 0.76, 0, 0),
                      ('breath-mark', cv2.resize(comma, (12, 18)), 0.755, 0, 0),
                      ('breath-mark', cv2.resize(comma, (10, 15)), 0.77, 0, 0)])
    for mark, template, threshold, run, gap in templates:
        if high and mark != 'caesura':
            continue
        cutoff = 0.72 if mark == 'breath-mark' else threshold
        # A wide caesura at the last barline can fill the one-space margin.
        # Pad the template search without reading marks from the next staff.
        margin = max(0, (template.shape[1] + 1) // 2 - 12)
        source = cv2.copyMakeBorder(band, 0, 0, 0, margin, cv2.BORDER_CONSTANT) if margin else band
        scores = cv2.matchTemplate(source, template, cv2.TM_CCOEFF_NORMED)
        for row, col in zip(*np.where((scores >= cutoff) & (scores == cv2.dilate(scores, np.ones((7, 7), np.uint8))))):
            x = x0 + (int(col) + template.shape[1] / 2) / scale
            y = y0 + (int(row) + template.shape[0] / 2) / scale
            if mark == 'caesura':
                # A single slash can match either arm of the pair.
                ys = np.arange(4, 26)
                xs = np.rint(3 + (26 - ys) * run / 23).astype(int)
                # A sloped natural has two parallel strokes. Only one reaches each end.
                strokes = [source[row + ys, col + xs + shift] > 70 for shift in (0, gap)]
                if any(s.mean() < 0.61 or s[:6].sum() < 3 or s[-6:].sum() < 3 for s in strokes):
                    continue
            if mark == 'breath-mark':
                # A round dot can match the lobe. Require the descending tail as well.
                if y > top + 0.4 * sp:
                    continue
                h, w = template.shape
                tail = band[row + round(0.53 * h):row + round(0.75 * h),
                            col + round(0.56 * w):col + round(0.88 * w)]
                # The staff line can fill the bend of a comma during line removal.
                crossing = h >= 18 and top - 0.42 * sp < y < top
                if not crossing and (scores[row, col] < threshold or (tail > 96).mean() > 0.8):
                    continue
                if (tail > 96).any(axis=1).mean() < 0.5:
                    continue
            if not any(abs(px - x) < 0.4 * sp and abs(py - y) < 0.4 * sp for _, px, py in results):
                results.append((mark, x, y))
    return results


def _spaced_pause(heads: list[dict], staff: dict, x: float, y: float) -> dict | None:
    """A pause can sit just before the next beat or final barline on a widely spaced staff."""
    sp = staff['space']
    if not staff['rows'][0] - 3 * sp < y < staff['rows'][0]:
        return None
    target = max((h for h in heads if h['cx'] < x), key=lambda h: h['cx'], default=None)
    if target is None or x - target['cx'] <= 22 * sp:
        return None
    start = target['cx']
    end = min((h['cx'] for h in heads if h['cx'] >= x), default=staff['x1'])
    if not sp <= end - x <= 4 * sp:
        return None
    # Use the preceding interval to distinguish regular beats from an empty stretch of staff.
    previous = max((h['cx'] for h in heads if h['cx'] < start - sp), default=None)
    if previous is None or not 0.8 <= (end - start) / (start - previous) <= 1.25:
        return None
    if any(start + sp < p < end - sp for key in ('barlines', 'rest_x') for p in staff.get(key, ())):
        return None
    return target


def _near_head(heads: list[dict], x: float, y: float, sp: float, mark: str) -> dict | None:
    if mark in ('breath-mark', 'staccato') and any(
            abs(h['cx'] - x) < 0.4 * sp and abs(h['cy'] - y) < 0.4 * sp for h in heads):
        return None
    # The right rim of a hollow note can resemble a comma after staff removal.
    if mark == 'breath-mark' and any(h.get('hollow') and abs(h['cx'] - x) < 0.7 * sp
                                    and abs(h['cy'] - y) < 0.4 * sp for h in heads):
        return None
    if mark in ('breath-mark', 'caesura'):
        # A slash can produce a false notehead inside the caesura.
        earlier = [h for h in heads if 0.25 * sp <= x - h['cx'] <= 22 * sp
                   and not (mark == 'caesura' and x - h['cx'] < 0.8 * sp and abs(y - h['cy']) < 1.3 * sp)]
        return max(earlier, key=lambda h: h['cx'], default=None)
    if mark == 'staccato' and any(0.66 * sp < x - h['cx'] < 2.5 * sp
                                  and abs(h['cy'] - y) < 0.76 * sp for h in heads):
        return None
    candidates = []
    max_dx = {'staccato': 0.35, 'accent': 2.1, 'tenuto': 1.15}[mark]
    for h in heads:
        dx = abs(h['cx'] - x) / sp
        if dx > max_dx:
            continue
        dy = abs(h['cy'] - y) / sp
        if dy < 0.65:
            continue
        tip = min((abs(s['end'] - y) / sp for s in h.get('stems', ())), default=999)
        if ((mark == 'accent' and dy <= 9.5) or (mark == 'tenuto' and (dy <= 2.1 or tip < 2.65))
                or (mark == 'staccato' and (dy < 1.65 or tip < 1.2))):
            candidates.append((dx + 0.05 * dy, h))
    return min(candidates, key=lambda c: c[0])[1] if candidates else None


def _clear(bare: np.ndarray, x: int, y: int, w: int, h: int, sp: float) -> bool:
    """Reject a dot inside a fermata or a short stroke in a line of text."""
    height, width = bare.shape
    pad = round(0.15 * sp)
    left, right = max(0, x - pad), min(width, x + w + pad)
    top, bottom = max(0, y - pad), min(height, y + h + pad)
    surround = bare[top:bottom, left:right]
    if w < 0.7 * sp:
        # A fermata surrounds its dot with ink on both sides.
        r = round(1.48 * sp)
        sides = bare[max(0, y - r):y + h + r, max(0, x - r):x + w + r]
        if sides.shape[1] >= 2.5 * sp:
            wings = round(sp * 0.85)
            if (sides[:, :wings].any(axis=1) & sides[:, -wings:].any(axis=1)).sum() >= 0.26 * sp:
                return False
    return int(surround.sum()) - int(bare[y:y + h, x:x + w].sum()) <= 0.035 * sp ** 2


def _joined_stroke(piece: np.ndarray, sp: float) -> tuple[int, int, int, int] | None:
    """Find a horizontal stroke that touches the end of a slur."""
    starts = piece.argmax(axis=1)
    # A slur can cross the same row outside the horizontal stroke.
    columns = np.arange(piece.shape[1])
    ends = np.where((columns > starts[:, None]) & ~piece, columns, piece.shape[1]).min(axis=1)
    lengths = ends - starts
    rows = (lengths >= 0.9 * sp) & (lengths <= 1.25 * sp) & piece.any(axis=1)
    for y in np.flatnonzero(rows):
        if y and rows[y - 1] and abs(starts[y - 1] - starts[y]) <= 2:
            continue
        end = int(y) + 1
        while end < len(rows) and rows[end] and abs(starts[end] - starts[y]) <= 2:
            end += 1
        if not 0.075 * sp <= end - y <= 0.2 * sp:
            continue
        x0, x1 = starts[y:end].max(), ends[y:end].min()
        if x1 - x0 < 0.9 * sp or lengths[y:end].max() - (x1 - x0) > 2:
            continue
        if any(piece[r, x0:x1].sum() > 0.2 * sp for r in (y - 1, end) if 0 <= r < len(rows)):
            continue
        return int(x0), int(y), int(x1 - x0), int(end - y)
    return None


def _dot_fragment(bare: np.ndarray, x: int, y: int, w: int, h: int, sp: float) -> bool:
    """Check the gaps between an isolated dot and adjacent strokes."""
    cx, cy = x + w / 2, y + h / 2
    # A broken slur or a notehead fragment can have a round tip.
    band = bare[max(0, round(cy - 0.25 * sp)):round(cy + 0.25 * sp)]
    left = band[:, max(0, round(cx - sp)):x]
    right = band[:, x + w:round(cx + sp)]
    if left.sum() + right.sum() > 0.015 * sp ** 2:
        return True
    # A broken stem can leave aligned fragments above and below the dot.
    column = bare[:, max(0, round(cx - 0.18 * sp)):round(cx + 0.18 * sp)]
    above = column[max(0, round(cy - 1.45 * sp)):max(0, round(cy - 0.5 * sp))]
    below = column[round(cy + 0.5 * sp):round(cy + 1.45 * sp)]
    if min(above.any(axis=1).sum(), below.any(axis=1).sum()) > 0.5 * sp:
        return True
    return False


def _lyric_dot(bare: np.ndarray, x: float, y: float, sp: float, words: list[dict] | tuple) -> bool:
    """A handwritten i can have a large gap between the dot and its vertical stroke."""
    for row in words:
        if (row.get('few') or not row['x0'] <= x <= row['x1']
                or not y < row['top'] <= y + 1.2 * sp):
            continue
        top = round(row['top'])
        end = min(round(row['bottom']), round(top + 1.3 * sp))
        stroke = bare[top:end, max(0, round(x - 0.36 * sp)):round(x + 0.36 * sp)]
        if (stroke.size and len(stroke) >= 0.8 * sp and stroke.any(axis=1).mean() >= 0.65
                and stroke.mean(axis=0).max() >= 0.5):
            return True
    return False


def _paired_tenutos(stats: np.ndarray, staff: dict, heads: list[dict], words: list[dict] | tuple,
                    index: int, out: list[dict]) -> None:
    """A heavy print can shorten two tenutos above consecutive upstems."""
    sp = staff['space']
    left, row, width, height, area = stats.T
    short = ((width >= 0.72 * sp) & (width <= 1.1 * sp) & (height >= 0.17 * sp)
             & (height <= 0.33 * sp) & (width >= 2.7 * height) & (area >= 0.65 * width * height))
    strokes = []
    for x, y, w, h, _ in stats[short]:
        cx, cy = float(x + w / 2), float(y + h / 2)
        # A lyric hyphen or a fragment of a staff line can lie above an upstem.
        if (any(abs(cy - line) <= 0.2 * sp for line in staff['rows'])
                or any(r['x0'] <= cx <= r['x1'] and r['top'] <= cy <= r['bottom'] for r in words)):
            continue
        for head in heads:
            if abs(head['cx'] - cx) > 0.15 * sp or not 2.5 * sp < head['cy'] - cy < 4.5 * sp:
                continue
            if any(0.4 * sp < s['end'] - cy < 1.05 * sp for s in head.get('stems', ())):
                strokes.append((cx, cy, w, float(head['cx'])))
                break
    for cx, cy, w, target in strokes:
        if any(m['mark'] == 'tenuto' and m['staff'] == index and m['target_x'] == target for m in out):
            continue
        if any(1.5 * sp < abs(nx - cx) < 8 * sp and abs(ny - cy) < 1.8 * sp and abs(nw - w) < 0.16 * sp
               and not any(min(cx, nx) + sp < h['cx'] < max(cx, nx) - sp for h in heads)
               for nx, ny, nw, _ in strokes):
            out.append(dict(mark='tenuto', x=cx, y=cy, staff=index, target_x=target))


def _stem_dots(stats: np.ndarray, heads: list[dict], sp: float) -> dict:
    """Consecutive staccato dots can sit beyond the ends of the stems."""
    dots = []
    _, _, width, height, area = stats.T
    fill = area / (width * height)
    compact = ((width >= 0.29 * sp) & (width <= 0.49 * sp) & (np.abs(width - height) <= 0.07 * sp)
               & (fill >= 0.69) & (fill <= 0.9))
    for x, y, w, h, _ in stats[compact]:
        cx, cy = x + w / 2, y + h / 2
        for head in heads:
            dx = cx - head['cx']
            if abs(dx) > 0.6 * sp:
                continue
            for stem in head.get('stems', ()):
                direction = 1 if stem['end'] < head['cy'] else -1
                if dx * direction < -0.1 * sp or not 0.5 * sp <= (stem['end'] - cy) * direction <= 2 * sp:
                    continue
                dots.append((cx, cy, w, direction, head))
    selected = {}
    for cx, cy, w, direction, head in dots:
        if any(side == direction and 1.5 * sp < abs(nx - cx) <= 7 * sp
               and abs(ny - cy) <= 1.4 * sp and abs(nw - w) < 0.07 * sp
               for nx, ny, nw, side, _ in dots):
            selected[cx, cy] = head
    return selected


def _between_heads(bare: np.ndarray, heads: list[dict], staff: dict) -> list[tuple[float, float, float]]:
    """A tenuto can touch the opposite notehead of a two-voice chord."""
    sp = staff['space']
    out = []
    if sp < 10:
        return out
    ordered = sorted(heads, key=lambda h: h['cx'])
    radius = round(0.8 * sp)
    for i, head in enumerate(ordered):
        for other in ordered[i + 1:]:
            if other['cx'] - head['cx'] > 0.1 * sp:
                break
            if not 1.8 * sp <= abs(other['cy'] - head['cy']) <= 2.3 * sp:
                continue
            for owner, adjacent in ((head, other), (other, head)):
                x = round(adjacent['cx'])
                y = round(adjacent['cy'])
                if x < radius or y < radius or y + radius >= len(bare):
                    continue
                # The lower edge of a wide whole note can project across its inner hole.
                band = round(0.2 * sp)
                center = bare[y - band:y + band, x - radius:x + radius]
                if center.any(axis=0).sum() > 1.45 * sp:
                    continue
                step = 1 if owner['cy'] > y else -1
                rows = bare[y:y + step * radius:step, x - radius:x + radius]
                # The curved edge projects sideways only where the flat stroke begins.
                for offset in range(round(0.3 * sp), round(0.55 * sp)):
                    stroke = rows[offset:offset + 2].all(axis=0)
                    if not 0.9 * sp <= stroke.sum() <= 1.25 * sp:
                        continue
                    left = stroke.argmax()
                    right = len(stroke) - stroke[::-1].argmax()
                    if right - left != stroke.sum() or abs((left + right) / 2 - radius) > 0.15 * sp:
                        continue
                    previous = rows[offset - 1]
                    if previous.sum() < 0.6 * sp or (stroke & ~previous.astype(bool)).sum() < 0.14 * sp:
                        continue
                    if rows[offset + 2:offset + 4].sum() <= 0.55 * sp:
                        # Staff removal can flatten the rim of a hollow notehead.
                        cy = y + step * offset
                        limit = 0.18 * sp if adjacent.get('hollow') else 0.08 * sp
                        if min(abs(line - cy) for line in staff['rows']) > max(1, staff.get('thick', 0) / 2, limit):
                            out.append((x, cy, float(owner['cx'])))
                        break
    return out


def _center_stem(head: dict, space: float) -> bool:
    """Check for a short vertical stroke above the center of a filled note."""
    stems = head.get('stems') or ()
    if len(stems) != 2:
        return False
    down, up = sorted(stems, key=lambda s: s['direction'])
    return (down['direction'] == 'down' and up['direction'] == 'up'
            and (down.get('slim', 0) >= 2 * space
                 or (down.get('length', 0) >= 2.4 * space and down.get('slim', 0) >= 1.8 * space))
            and down['x'] < head['cx'] - 0.4 * space
            and abs(up['x'] - head['cx']) < 0.24 * space and not up.get('marks')
            and 0 < up.get('length', 0) <= 2 * space and 0 < up.get('inked', 0) <= 1.4 * space)


def _thin_stroke(head: dict, row: list[dict], space: float) -> bool:
    """Check for a narrow downstem fragment that the detector read as a head."""
    stems = head.get('stems') or ()
    if (not head.get('from_handdet') or not 0 < head.get('local_ink_w', 0) < 0.35 or len(stems) != 1
            or not stems[0].get('handdet_stem') or stems[0]['direction'] != 'down'
            or abs(head['cx'] - stems[0]['x']) > 0.2 * space):
        return False
    return any(h is not head and not h.get('from_handdet') and len(h['stems']) == 1
               and h['stems'][0]['x'] == stems[0]['x'] and h['stems'][0]['end'] == stems[0]['end']
               and h['cy'] + space < head['cy'] < stems[0]['end'] - space for h in row)


def _staccato_shape(sw: float, sh: float, count: int, fill: float) -> bool:
    return (0.23 <= sw <= 0.55 and 0.23 <= sh <= 0.62 and 0.7 <= sw / sh <= 1.28
            and count >= 6 and 0.58 <= fill <= 0.94)


def _tall_dot(sw: float, sh: float, count: int, fill: float) -> bool:
    """Check the oval at the tip of a false center stem."""
    return (0.36 <= sw <= 0.55 and 0.54 <= sh <= 0.7 and 0.65 <= sw / sh <= 0.88
            and count >= 30 and 0.58 <= fill <= 0.88)


def _touching_dot(bare: np.ndarray, head: dict, sp: float) -> tuple[float, float] | None:
    """Separate a round dot from a high notehead where the ink narrows between them."""
    stems = head.get('stems', ())
    if head.get('hollow') or len(stems) != 1 or stems[0].get('direction') != 'down':
        return None
    x, y = head['cx'], head['cy']
    left, top = max(0, round(x - 0.75 * sp)), max(0, round(y - 1.6 * sp))
    band = bare[top:round(y - 0.25 * sp), left:round(x + 0.75 * sp)]
    widths = band.sum(axis=1)
    rows = np.flatnonzero(widths)
    if not len(rows) or rows[0] == 0 or len(rows) != len(widths) - rows[0]:
        return None
    start = rows[0]
    # The ink gets narrower under the dot. It then widens to the full notehead.
    for end in range(start + 2, len(widths) - 1):
        if not 0.5 * sp < y - top - end < 0.9 * sp:
            continue
        if widths[end] >= widths[end + 1] or widths[end] > 0.8 * widths[start:end].max():
            continue
        if widths[end + 1:].max() < 0.85 * sp:
            continue
        piece = band[start:end + 1]
        cols = np.flatnonzero(piece.any(axis=0))
        w, h = int(cols[-1] - cols[0] + 1), len(piece)
        count = int(piece.sum())
        cx, cy = left + cols[0] + w / 2, top + start + h / 2
        if (abs(cx - x) < 0.25 * sp and _staccato_shape(w / sp, h / sp, count, count / (w * h))
                and not _inside_arc(bare, cx, cy, sp, False)):
            return float(cx), float(cy)
    return None


def _separate_upstem(bare: np.ndarray, heads: list[dict], x: int, y: int, w: int, h: int,
                     sp: float) -> dict | None:
    """Check the gap and the vertical stroke below a dot or tenuto."""
    cx, cy = x + w / 2, y + h / 2
    for head in heads:
        # A ledger note can have an upward stem of only two and a half spaces.
        if not (abs(head['cx'] - cx) < sp and 2.75 * sp < head['cy'] - cy < 5 * sp):
            continue
        stems = head.get('stems', ())
        if len(stems) != 1 or head.get('hollow') or head.get('dot') or any(head.get('tails', {}).values()):
            continue
        stem = stems[0]
        sx, tip = stem.get('x'), stem.get('end')
        if stem.get('direction') != 'up' or sx is None or tip is None:
            continue
        if not (y - 0.2 * sp <= tip <= y + h + sp and 0.3 * sp < sx - head['cx'] < 0.85 * sp):
            continue
        # A dot aligns with the stem. A tenuto spans the notehead.
        center = sx if w < sp else head['cx']
        if abs(cx - center) >= 0.18 * sp:
            continue
        # The stem search can include the detached mark. Locate the actual start of the vertical stroke.
        pad = round(0.27 * sp)
        band = bare[y + h:y + h + round(2 * sp), max(0, round(sx) - pad):round(sx) + pad + 1]
        ink = band.sum(axis=1)
        rows = np.flatnonzero(ink)
        if not len(rows) or not 0 < rows[0] <= sp:
            continue
        run = ink[rows[0]:rows[0] + round(sp)]
        if len(run) == round(sp) and np.all((run > 0) & (run < w * 0.65) & (run <= 0.25 * sp)):
            return head
    return None


def _detached_dot(bare: np.ndarray, head: dict, space: float) -> bool:
    """Check for a separate dot at the tip of a short stroke over the center of a note."""
    tip = next(s for s in head['stems'] if s['direction'] == 'up').get('end')
    if tip is None:
        return False
    left, top = max(0, round(head['cx'] - space)), max(0, round(tip - space))
    crop = bare[top:round(head['cy']), left:round(head['cx'] + space)]
    if not crop.size:
        return False
    for x, y, w, h, area in cv2.connectedComponentsWithStats(crop)[2][1:].tolist():
        if (abs(left + x + w / 2 - head['cx']) < 0.24 * space and abs(top + y - tip) < 0.15 * space
                and y + h < len(crop) and (_staccato_shape(w / space, h / space, area, area / (w * h))
                                          or _tall_dot(w / space, h / space, area, area / (w * h)))):
            return True
    return False


def without_dot_stems(heads: list[dict], staves: list[dict], width: int, bare: np.ndarray | None = None) -> list[dict]:
    """Separate staccato dots from the stems of a single choral melody."""
    if width < 4 and bare is None:
        return heads
    remove = set()
    for index, staff in enumerate(staves):
        if staff['number'] >= 4:
            continue
        space = staff['space']
        row = sorted((h for h in heads if h['staff'] == index), key=lambda h: h['cx'])
        if len(row) < 3 or any(h.get('hollow') or h.get('dot') or any(h['tails'].values()) for h in row):
            continue
        dots = [h for h in row if _center_stem(h, space)]
        if not dots or len(dots) != sum(len(h['stems']) == 2 for h in row):
            continue
        # A single dot needs a visible gap above the head and a consistent row of downward stems.
        # The rounded head can hide part of a short downward stem.
        short = any(s['direction'] == 'down' and s.get('slim', 0) < 2 * space
                    for h in dots for s in h['stems'])
        if width < 4 or len(row) == 3 or len(dots) == 1 or short:
            if (bare is None or any(not any(s['direction'] == 'down' for s in h['stems']) for h in row)
                    or not all(_detached_dot(bare, h, space) for h in dots)):
                continue
        # A separate chord or a second melody can also produce two stems.
        fragments = {id(h) for h in row if _thin_stroke(h, row, space)}
        notes = [h for h in row if id(h) not in fragments]
        if (any(len(h['stems']) not in (1, 2) for h in notes)
                or any(b['cx'] - a['cx'] < 2 * space for a, b in zip(notes, notes[1:]))):
            continue
        remove.update(fragments)
        for head in dots:
            head['stems'] = [s for s in head['stems'] if s['direction'] == 'down']
            head['tails'].pop('up', None)
            head['staccato_stem'] = True
    return [h for h in heads if id(h) not in remove] if remove else heads


def _quarter_dots(stats: np.ndarray, staff: dict, heads: list[dict], out: list[dict], index: int) -> None:
    """Read a row of staccato dots when a staff line touches a dot."""
    if (len(heads) < 4 or any(h.get('hollow') or h.get('dot') or len(h.get('stems', ())) != 1
                              or any(h.get('tails', {}).values()) for h in heads)):
        return
    known = {m['target_x'] for m in out if m['staff'] == index and m['mark'] == 'staccato'}
    if not known or len(known) == len(heads):
        return
    space = staff['space']
    heads = sorted(heads, key=lambda h: h['cx'])
    if any(b['cx'] - a['cx'] < 2 * space for a, b in zip(heads, heads[1:])):
        return
    # Require one visible dot opposite each stem. The tip of a stem cannot confirm a dot.
    added = []
    for head in heads:
        if head['cx'] in known:
            continue
        side = -1 if head['stems'][0].get('direction') == 'down' else 1
        matches = []
        for x, y, w, h, count in stats:
            cx, cy = float(x + w / 2), float(y + h / 2)
            if abs(cx - head['cx']) > 0.45 * space or not 0.8 * space < side * (cy - head['cy']) < 2.05 * space:
                continue
            if not (0.20 * space <= w <= 0.48 * space and 0.18 * space <= h <= 0.8 * space
                    and count >= 0.56 * w * h and count >= 6):
                continue
            # The dot and a short section of the staff line can form one component.
            if not (0.7 <= w / h <= 1.75 or (0.36 <= w / h < 0.7
                    and any(y <= line <= y + h for line in staff['rows']))):
                continue
            matches.append((cx, cy))
        if len(matches) != 1:
            return
        cx, cy = matches[0]
        added.append(dict(mark='staccato', x=cx, y=cy, staff=index, target_x=float(head['cx'])))
    out.extend(added)


def _choir_dots(bare: np.ndarray, stats: np.ndarray, staves: list[dict],
                by_staff: list[list[dict]], out: list[dict]) -> None:
    """Check for staccato dots at the same attacks in three or more parts."""
    known = {(m['staff'], m['target_x']) for m in out if m['mark'] == 'staccato'}
    systems = {staves[i].get('system') for i, _ in known} - {None}
    if not systems:
        return
    left, row, width, height, count = stats.T
    for system in systems:
        candidates = []
        for i, (staff, heads) in enumerate(zip(staves, by_staff)):
            if staff.get('system') != system or not heads:
                continue
            sp = staff['space']
            ordered = sorted(heads, key=lambda h: h['cx'])
            if any(b['cx'] - a['cx'] < 2 * sp for a, b in zip(ordered, ordered[1:])):
                continue
            # A staff line can leave a vertical extension on a dot.
            on_line = np.any([(row <= line) & (row + height >= line) for line in staff['rows']], axis=0)
            dots = ((width >= 0.27 * sp) & (width <= 0.55 * sp) & (height >= 0.24 * sp)
                    & (height <= 0.85 * sp) & (count >= 0.52 * width * height) & (count >= 6)
                    & (width <= 1.35 * height) & ((width >= 0.7 * height) | (on_line & (width >= 0.36 * height))))
            xs = left[dots] + width[dots] / 2
            ys = row[dots] + height[dots] / 2
            for head in ordered:
                if (head.get('hollow') or head.get('dot') or len(head.get('stems', ())) != 1
                        or any(head.get('tails', {}).values())):
                    continue
                x = float(head['cx'])
                side = -1 if head['stems'][0].get('direction') == 'down' else 1
                dy = side * (ys - head['cy'])
                match = np.flatnonzero((abs(xs - x) <= 0.4 * sp) & (dy >= 0.85 * sp) & (dy <= 1.85 * sp))
                if len(match) != 1:
                    continue
                cx, cy = float(xs[match[0]]), float(ys[match[0]])
                if not _inside_arc(bare, cx, cy, sp):
                    candidates.append(dict(mark='staccato', x=cx, y=cy, staff=i, target_x=x))
        # Require two separate columns of dots. At least one must contain a clear staccato.
        columns = []
        for m in sorted(candidates, key=lambda m: m['target_x']):
            sp = staves[m['staff']]['space']
            if not columns or m['target_x'] - columns[-1][0]['target_x'] > 2 * sp:
                columns.append([])
            columns[-1].append(m)
        groups = [c for c in columns if len({m['staff'] for m in c}) >= 3]
        confirmed = [{m['staff'] for m in c} for c in groups
                     if any((m['staff'], m['target_x']) in known for m in c)]
        for c in groups:
            voices = {m['staff'] for m in c}
            if not any(len(voices & other) >= 3 for other in confirmed):
                continue
            if any(g is not c and len(voices & {m['staff'] for m in g}) >= 3 for g in groups):
                out.extend(m for m in c if (m['staff'], m['target_x']) not in known)


def _written_tenutos(bare: np.ndarray, stats: np.ndarray, staff: dict, heads: list[dict],
                     words: list[dict] | tuple, index: int) -> list[dict]:
    """Find short strokes above upstems on a page with a clear tenuto."""
    sp = staff['space']
    top = staff['rows'][0]
    left, row, width, height, area = stats.T
    keep = ((left >= staff['x0']) & (left <= staff['x1']) & (row >= top - 3.5 * sp) & (row <= top - 0.6 * sp)
            & (width >= 0.72 * sp) & (width <= 1.9 * sp) & (height >= 0.17 * sp) & (height <= 0.36 * sp)
            & (width >= 3 * height) & (area >= 0.5 * width * height))
    out = []
    for x, y, w, h, _ in stats[keep]:
        cx, cy = float(x + w / 2), float(y + h / 2)
        if any(r['x0'] <= cx <= r['x1'] and r['top'] <= cy <= r['bottom'] for r in words):
            continue
        target = _near_head(heads, cx, cy, sp, 'tenuto')
        if (target is None or abs(target['cx'] - cx) > 0.7 * sp
                or not 2.5 * sp < target['cy'] - cy < 4.5 * sp):
            continue
        if not any(s.get('direction') == 'up' and -0.2 * sp < s['end'] - cy < 1.15 * sp
                   for s in target.get('stems', ())):
            continue
        if _clear(bare, x, y, w, h, sp):
            out.append(dict(mark='tenuto', x=cx, y=cy, staff=index, target_x=float(target['cx'])))
    return out


def _heavy_tenutos(bare: np.ndarray, stats: np.ndarray, staff: dict, heads: list[dict],
                   words: list[dict] | tuple, index: int, known: set) -> list[dict]:
    """Find thick horizontal strokes above chords with opposite stems."""
    sp = staff['space']
    top = staff['rows'][0]
    _, y0, width, height, area = stats.T
    strong = ((y0 >= top - 3.5 * sp) & (y0 < top - 0.6 * sp)
              & (width >= sp) & (width <= 1.8 * sp) & (height >= 0.28 * sp) & (height <= 0.43 * sp)
              & (width >= 3 * height) & (area >= 0.62 * width * height))
    candidates = []
    for x, y, w, h, count in stats[strong]:
        cx, cy = float(x + w / 2), float(y + h / 2)
        if any(r['x0'] <= cx <= r['x1'] and r['top'] <= cy <= r['bottom'] for r in words):
            continue
        head = _near_head(heads, cx, cy, sp, 'tenuto')
        if (not head or abs(head['cx'] - cx) > 0.75 * sp or not 2.5 * sp < head['cy'] - cy < 4.5 * sp
                or not any(s.get('direction') == 'up' for s in head.get('stems', ()))):
            continue
        if not any(abs(n['cx'] - head['cx']) < sp and n['cy'] > head['cy']
                   and any(s.get('direction') == 'down' for s in n.get('stems', ())) for n in heads):
            continue
        if not _clear(bare, x, y, w, h, sp):
            continue
        near = any(s.get('direction') == 'up' and 0.25 * sp < s['end'] - cy < 1.25 * sp
                   for s in head['stems'])
        single = near and count >= 0.8 * w * h and h >= 0.33 * sp
        candidates.append((cx, cy, float(head['cx']), near, single))
    # A word over the stroke can extend a detected stem past the stroke.
    out = []
    for cx, cy, target, _, single in candidates:
        if (index, target) in known:
            continue
        if not single and not any(close and 1.5 * sp < abs(cx - x) < 15 * sp and abs(cy - y) < 1.5 * sp
                                  for x, y, _, close, _ in candidates):
            continue
        known.add((index, target))
        out.append(dict(mark='tenuto', x=cx, y=cy, staff=index, target_x=target))
    return out


def _top_tenuto(heads: list[dict], cx: float, cy: float, top: float, sp: float) -> dict | None:
    """Match a separate stroke to the highest note in the column."""
    height = (top - cy) / sp
    # A ledger line sits a whole number of spaces above the staff.
    if not 0.4 < height < 1.95 or abs(height - round(height)) < 0.1:
        return None
    column = [h for h in heads if abs(h['cx'] - cx) < 0.6 * sp]
    head = min(column, key=lambda h: h['cy'], default=None)
    if head is None or abs(head['cx'] - cx) >= 0.16 * sp:
        return None
    position = (head['cy'] - top) / sp
    if 0.35 < position < 1.15:
        if height >= 0.6:
            return None
    elif not (-1.15 < position < 0.15 and 0.75 < (head['cy'] - cy) / sp < 0.95):
        return None
    if any(stem.get('direction') == 'down' for stem in head.get('stems', ())):
        return head
    return None


def _inside_tenuto(heads: list[dict], cx: float, cy: float, top: float, sp: float) -> dict | None:
    """Check for a wide stroke in the space above a note with a downward stem."""
    position = (cy - top) / sp
    if not 0 < position < 4 or abs(position % 1 - 0.5) > 0.12:
        return None
    column = [h for h in heads if abs(h['cx'] - cx) < 0.6 * sp]
    if len(column) != 1:
        return None
    head = column[0]
    if abs(head['cx'] - cx) > 0.16 * sp or not 0.85 * sp < head['cy'] - cy < 1.65 * sp:
        return None
    stems = head.get('stems', ())
    if len(stems) == 1 and stems[0].get('direction') == 'down':
        return head
    return None


def _tenuto_fragment(bare: np.ndarray, staff: dict, x: int, y: int, w: int, h: int, fill: float) -> bool:
    """Reject staff lines, page edges, and text strokes that overlap a note column."""
    sp = staff['space']
    cy = y + h / 2
    top, bottom = staff['rows'][0], staff['rows'][4]
    if any(abs(cy - line) < 0.07 * sp for line in staff['rows']):
        return True
    if h < 0.14 * sp and (w < 0.94 * sp or w > 1.3 * sp or fill < 0.9):
        return True
    if h < 0.17 * sp and fill < 0.77 and (cy < top or cy > bottom):
        return True
    # An overline on a lyric vowel sits immediately above the letter.
    if cy > bottom + sp:
        below = bare[y + h + round(0.25 * sp):y + h + round(1.25 * sp), x:x + w]
        if below.size and below.mean() > 0.27 and below.any(axis=0).mean() > 0.65:
            return True
    return False


def detect(layers: dict, staves: list[dict], heads: list[dict]) -> list[dict]:
    """Return the printed symbols and the note positions on the clean page."""
    if not heads or not staves:
        return []
    bare = np.asarray(layers['bare'], dtype=np.uint8)
    if not bare.size:
        return []
    if bare.max() > 1:
        bare = (bare != 0).astype(np.uint8)
    by_staff = [[] for _ in staves]
    for head in heads:
        by_staff[head['staff']].append(head)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bare, connectivity=8)
    left, row, width, height, _ = stats.T
    words = layers.get('words') or ()

    def in_words(cx: float, cy: float, mark: str, fill: float = 1.0, span: float = 1.0) -> bool:
        # A group of tenuto marks can produce a sparse text row without a single letter.
        for row in words:
            if row.get('few') and (mark == 'breath-mark' or
                                   (mark == 'tenuto' and fill >= 0.95 and 0.95 <= span <= 1.3)):
                continue
            if row['x0'] <= cx <= row['x1'] and row['top'] <= cy <= row['bottom']:
                if mark == 'breath-mark':
                    gap = bare[max(0, round(cy - 0.75 * sp)):round(cy + 0.45 * sp),
                               max(0, round(cx - 1.3 * sp)):max(0, round(cx - 0.55 * sp))]
                    # A repeated comma can lie in the lyric row above the lower staff.
                    if gap.size and not gap.any() and any(
                            m['mark'] == 'breath-mark' and m['staff'] == i - 1
                            and abs(m['x'] - cx) < sp for m in out):
                        continue
                return True
        return False

    out = []
    ticks = []
    for i, staff in enumerate(staves):
        own = by_staff[i]
        if not own:
            continue
        sp = float(staff['space'])
        top, bottom = staff['rows'][0], staff['rows'][4]
        keep = ((left >= staff['x0'] - sp) & (left <= staff['x1'] + sp)
                & (row >= top - 5 * sp) & (row <= bottom + 4 * sp)
                & (width >= 0.18 * sp) & (width <= 2.25 * sp)
                & (height >= 0.07 * sp) & (height <= 2.75 * sp))
        pauses = _pauses(bare, staff)
        # A ledger note can lift the slashes beyond the normal search area.
        tips = [(h['cx'], s['end']) for h in own if h['cy'] < top
                for s in h.get('stems', ()) if s.get('direction') == 'up' and s.get('end', top) < top - 2.5 * sp]
        if tips:
            for mark, cx, cy in _pauses(bare, staff, high=True):
                if mark != 'caesura' or cy >= top - 3.75 * sp:
                    continue
                if not any(abs(x - cx) < sp and 0.8 * sp < y - cy < 2 * sp for x, y in tips):
                    continue
                if not any(abs(px - cx) < 0.4 * sp and abs(py - cy) < 0.4 * sp for _, px, py in pauses):
                    pauses.append((mark, cx, cy))
        for mark, cx, cy in pauses:
            target = _near_head(own, cx, cy, sp, mark)
            if target is None:
                target = _spaced_pause(own, staff, cx, cy)
            if (target is None and mark == 'caesura' and cy < top and 'number' in staff
                    and any(s.get('number') == staff['number'] and s.get('system') != staff.get('system')
                            and by_staff[j] for j, s in enumerate(staves[:i]))):
                # The first note locates the system break. The pause follows the preceding system.
                first = min(own, key=lambda h: h['cx'])
                if sp < first['cx'] - cx < 6 * sp:
                    target = first
            if mark == 'breath-mark' and not _isolated_comma(bare, cx, cy, sp, top):
                continue
            if target is not None and not in_words(cx, cy, mark):
                out.append(dict(mark=mark, x=cx, y=cy, staff=i, target_x=float(target['cx'])))
        for cx, cy in _enclosed_v(labels, stats, keep, top, sp):
            target = _near_head(own, cx, cy, sp, 'breath-mark')
            if target is not None and cx - target['cx'] < 5 * sp and not in_words(cx, cy, 'breath-mark'):
                out.append(dict(mark='breath-mark', x=cx, y=cy, staff=i, target_x=float(target['cx']),
                                shape='upbow', placement='above', parentheses=True))
        for cx, cy in _v_breaths(bare, staff) + _bar_breaths(bare, staff):
            target = _near_head(own, cx, cy, sp, 'breath-mark')
            if target is not None and not in_words(cx, cy, 'breath-mark'):
                out.append(dict(mark='breath-mark', x=cx, y=cy, staff=i, target_x=float(target['cx']),
                                shape='upbow', placement='above'))
        for cx, cy, target_x in _between_heads(bare, own, staff):
            out.append(dict(mark='tenuto', x=cx, y=cy, staff=i, target_x=target_x))
        joined = ((left >= staff['x0']) & (left <= staff['x1']) & (row > top - 5 * sp)
                  & (row < bottom + 4 * sp) & (width > 1.45 * sp) & (width < 4.5 * sp)
                  & (height > 0.27 * sp) & (height < 1.5 * sp))
        for k in np.flatnonzero(joined):
            x, y, w, h, _ = map(int, stats[k])
            stroke = _joined_stroke(labels[y:y + h, x:x + w] == k, sp)
            if stroke is None:
                continue
            dx, dy, sw, sh = stroke
            cx, cy = x + dx + sw / 2, y + dy + sh / 2
            target = _near_head(own, cx, cy, sp, 'tenuto')
            if target is None or abs(target['cx'] - cx) > 0.6 * sp or in_words(cx, cy, 'tenuto'):
                continue
            out.append(dict(mark='tenuto', x=cx, y=cy, staff=i, target_x=float(target['cx'])))
        # A cue uses a small head and a short tenuto in a full-size staff.
        cue = ((left >= staff['x0']) & (left <= staff['x1']) & (row >= top - sp)
               & (row <= bottom + sp) & (width >= 0.43 * sp) & (width <= 0.65 * sp)
               & (height >= 0.04 * sp) & (height <= 0.12 * sp))
        for k in np.flatnonzero(cue):
            x, y, w, h, area = map(int, stats[k])
            if area < 0.85 * w * h:
                continue
            cx, cy = x + w / 2, y + h / 2
            head = _near_head(own, cx, cy, sp, 'tenuto')
            if head is None or abs(cx - head['cx']) > 0.16 * sp or abs(cy - head['cy']) > sp:
                continue
            if not 0 <= round(head['cy']) < len(bare):
                continue
            line = bare[round(head['cy']), max(0, round(cx - sp)):round(cx + sp)]
            if 0.35 * sp <= line.sum() <= 0.68 * sp and not in_words(cx, cy, 'tenuto'):
                out.append(dict(mark='tenuto', x=cx, y=cy, staff=i, target_x=float(head['cx'])))
        dots = _stem_dots(stats[keep], own, sp)
        for k in np.flatnonzero(keep):
            x, y, w, h, count = map(int, stats[k])
            cx, cy = x + w / 2, y + h / 2
            rel = (cy - top) / sp
            sw, sh = w / sp, h / sp
            fill = count / (w * h)
            aligned = None
            if (-4 < rel - sh / 2 < -0.3 and 0.22 <= sw < 0.48 and 0.67 < sh < 1.2
                    and 0.22 < w / h < 0.46 and 0.55 < fill < 0.92 and h >= 6
                    and _breath_tick(labels[y:y + h, x:x + w] == k)):
                # A short stem can separate from its notehead in a low-contrast scan.
                # A pair of stems must not supply evidence for a pair of breath marks.
                if not any(abs(head['cx'] - cx) < 0.6 * sp or
                           (0 < cx - head['cx'] < sp and 0 < head['cy'] - cy < 1.8 * sp)
                           for head in own):
                    ticks.append((i, cx, cy, h))
            # Heavy strokes increase the width of a printed accent. A short hairpin has thin arms.
            wide_accent = 2.1 < sw <= 2.25 and fill > 0.42 and w / h <= 2
            if ((1.1 <= sw <= 2.1 or wide_accent) and 0.54 <= sh <= 1.48
                    and 1.05 <= w / h <= 2.8 and 0.12 <= fill <= 0.56):
                if not _accent(labels[y:y + h, x:x + w] == k):
                    continue
                mark = 'accent'
            elif -4.5 < rel < 0.8 and 0.33 <= sw <= 1.15 and sh >= 0.72:
                if any(m['mark'] == 'breath-mark' and abs(m['x'] - cx) < sp * 0.65
                       and abs(m['y'] - cy) < sp * 0.65 for m in out):
                    continue
                piece = labels[y:y + h, x:x + w] == k
                printed = (-4 < rel and 0.39 <= sw <= 1 and sh <= 1.8 and 0.4 <= w / h <= 0.87 and 0.36 <= fill <= 0.77
                           and _comma(piece) and _isolated_comma(bare, cx, cy, sp, top))
                if not printed and not (rel < -0.18 and _written_comma(bare, piece, x, y, sp, top)):
                    continue
                mark = 'breath-mark'
            elif 0.84 <= sw <= 1.9 and 0.07 <= sh <= 0.27 and w >= 4 * h and fill >= 0.45:
                if rel < -0.3 and sw > 1.3 and fill >= 0.75:
                    aligned = _separate_upstem(bare, own, x, y, w, h, sp)
                    if aligned is None:
                        aligned = _top_tenuto(own, cx, cy, top, sp)
                elif sw > 1.3 and fill >= 0.7 and (sw < 1.5 or sh >= 0.17):
                    # A curved slur rarely fills an entire horizontal row.
                    if (labels[y:y + h, x:x + w] == k).mean(axis=1).max() >= 0.95:
                        aligned = _inside_tenuto(own, cx, cy, top, sp)
                if not aligned and _tenuto_fragment(bare, staff, x, y, w, h, fill):
                    continue
                # A ledger line can sit two or more spaces from the staff.
                if (rel < -1.5 or rel > 5.5) and abs(rel - round(rel)) < 0.15:
                    side = -1 if rel < 0 else 1
                    if any(abs(note['cx'] - cx) < 0.6 * sp and (note['cy'] - cy) * side > 0.3 * sp
                           for note in own):
                        continue
                if not aligned and fill < 0.77:
                    # A slur can add a short spur to a horizontal stroke.
                    if sh > 0.2 or sw > 1.25 or (labels[y:y + h, x:x + w] == k).mean(axis=1).max() < 0.95:
                        continue
                mark = 'tenuto'
            else:
                dot = _staccato_shape(sw, sh, count, fill)
                if not dot and not _tall_dot(sw, sh, count, fill):
                    continue
                # A low note can have its stem and dot in the top space.
                if rel < 0.65:
                    aligned = _separate_upstem(bare, own, x, y, w, h, sp)
                if not dot and not aligned and not any(
                        head.get('staccato_stem') and abs(head['cx'] - cx) < 0.24 * sp
                        and 0 < head['cy'] - cy < 2 * sp for head in own):
                    continue
                mark = 'staccato'
            stem_dot = dots.get((cx, cy)) if mark == 'staccato' else None
            target = stem_dot or aligned or _near_head(own, cx, cy, sp, mark)
            if target is None or (not stem_dot and mark != 'accent' and in_words(cx, cy, mark, fill, sw)):
                continue
            if mark in ('staccato', 'tenuto'):
                if mark == 'tenuto' and abs(target['cx'] - cx) > 0.4 * sp and abs(target['cy'] - cy) < 2.1 * sp:
                    continue
                if mark == 'tenuto' and not aligned and sw > 1.45 and (-1.2 < rel < -0.4 or 4.4 < rel < 5.2):
                    continue
                if mark == 'staccato':
                    if cy > bottom and _lyric_dot(bare, cx, cy, sp, words):
                        continue
                    # A single small speck beyond the stem of a half note can resemble a dot.
                    if (not stem_dot and target.get('hollow') and abs(target['cy'] - cy) > 3 * sp
                            and max(sw, sh) < 0.3):
                        continue
                    # A dot on the stem side must lie beyond the end of the stem.
                    stems = target.get('stems', ())
                    if not stem_dot and not aligned and len(stems) == 1:
                        tip = stems[0]['end']
                        length = abs(tip - target['cy'])
                        if (cy - target['cy']) * (tip - target['cy']) > 0:
                            gap = abs(cy - target['cy']) - length
                            # A short handwritten stem can end in a detached ink spot.
                            if gap <= 0 or (length < 2.5 * sp and gap + 0.5 < 0.5 * sp):
                                continue
                            # A staff line can split a short stem from a small tip.
                            if (length < 2 * sp and min(sw, sh) < 0.3
                                    and 'x' in stems[0] and abs(stems[0]['x'] - cx) < 0.35 * sp):
                                continue
                    if not stem_dot and _dot_fragment(bare, x, y, w, h, sp):
                        continue
                    if _inside_arc(bare, cx, cy, sp, cy > bottom):
                        continue
                    # A slur can leave a short fragment along one edge of a staff line.
                    shifted = abs(target['cx'] - cx) > 0.18 * sp or abs(target['cy'] - cy) > 1.8 * sp
                    if shifted and any(abs(line - cy) <= max(0.18 * sp, h / 2) for line in staff['rows']):
                        continue
                    # A letter i has a dot above a vertical stroke in the lyrics.
                    radius = round(0.14 * sp)
                    base = bare[y + h:y + h + round(1.15 * sp), max(0, round(cx) - radius):round(cx) + radius + 1]
                    if cy < top and bare[max(0, y - round(sp)):y + h, max(0, x - round(sp)):x].sum() > 0.22 * sp**2:
                        continue
                    if cy > bottom and len(base) and base.any(axis=1).mean() > 0.55:
                        continue
                if not _clear(bare, x, y, w, h, sp):
                    continue
                if mark == 'tenuto' and abs(target['cy'] - cy) > 2.1 * sp and not -0.42 < rel < 4.42:
                    # A lyric hyphen can line up with the stem of a note.
                    side = round(3.2 * sp)
                    band = bare[max(0, y - round(sp * 0.28)):y + h + round(sp * 0.28)]
                    before = bare[max(0, y - round(sp)):y + h, max(0, x - round(sp)):x]
                    if before.sum() > 0.26 * sp**2 or min(
                            band[:, max(0, x - side):x].sum(), band[:, x + w:x + w + side].sum()) > 0.12 * sp**2:
                        continue
                if (mark == 'staccato' and not aligned and abs(target['cy'] - cy) > 2.1 * sp
                        and (w >= 0.49 * sp or fill < 0.66)):
                    continue
            out.append(dict(mark=mark, x=cx, y=cy, staff=i, target_x=float(target['cx'])))
        _paired_tenutos(stats[keep], staff, own, words, i, out)
        seen = {(i, m['target_x']) for m in out if m['staff'] == i and m['mark'] == 'tenuto'}
        out.extend(_heavy_tenutos(bare, stats[keep], staff, own, words, i, seen))
        _quarter_dots(stats[keep], staff, own, out, i)
        dotted = {m['target_x'] for m in out if m['staff'] == i and m['mark'] == 'staccato'}
        for head in own:
            if head['cx'] in dotted or not top - 1.25 * sp < head['cy'] <= top + 0.15 * sp:
                continue
            point = _touching_dot(bare, head, sp)
            if point and not in_words(*point, 'staccato'):
                out.append(dict(mark='staccato', x=point[0], y=point[1], staff=i, target_x=float(head['cx'])))
                dotted.add(head['cx'])
        if len(own) >= 3:
            _accent_rows(labels, stats, keep, staff, own, i, out)
    known = {(m['staff'], m['target_x']) for m in out if m['mark'] == 'tenuto'}
    if known:
        strokes = [m for i, staff in enumerate(staves)
                   for m in _written_tenutos(bare, stats, staff, by_staff[i], words, i)]
        if any((m['staff'], m['target_x']) in known for m in strokes):
            out.extend(m for m in strokes if (m['staff'], m['target_x']) not in known)
    _choir_dots(bare, stats, staves, by_staff, out)
    # A breath mark can align across parts or at the end of successive phrases.
    # Require a second mark because a single tick can be a stem fragment.
    for i, cx, cy, h in ticks:
        sp = staves[i]['space']
        if not any(j != i and abs(x - cx) < sp and abs(h - height) < 0.2 * sp for j, x, _, height in ticks):
            continue
        target = _near_head(by_staff[i], cx, cy, sp, 'breath-mark')
        if target is None:
            continue
        if any(m['mark'] == 'breath-mark' and m['staff'] == i and abs(m['x'] - cx) < sp for m in out):
            continue
        out.append(dict(mark='breath-mark', x=cx, y=cy, staff=i, target_x=float(target['cx'])))
    if layers.get('grey') is not None:
        count = sum(m['mark'] == 'breath-mark' for m in out)
        for i, cx, cy in _pencil_breaths(layers['grey'], staves, count, bare):
            sp = staves[i]['space']
            target = _near_head(by_staff[i], cx, cy, sp, 'breath-mark')
            if target is None or any(m['mark'] == 'breath-mark' and m['staff'] == i
                                     and abs(m['x'] - cx) < sp for m in out):
                continue
            out.append(dict(mark='breath-mark', x=cx, y=cy, staff=i, target_x=float(target['cx'])))
    _compact_accents(labels, stats, staves, by_staff, out)
    _accents(bare, staves, by_staff, out)
    return out
