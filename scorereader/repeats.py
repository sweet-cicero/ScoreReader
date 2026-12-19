"""Detects repeat barlines (forward, backward, and back-to-back) on a clean page.

A repeat barline combines a thick bar, a thin bar, and two vertically stacked dots in staff
spaces 2 and 3 (between rows[1]-rows[2] and rows[2]-rows[3]). Multi-staff systems confirm and
align repeat barlines across staves to reject stray dots and recover degraded single-staff dots.
"""
from __future__ import annotations

import cv2
import numpy as np

BAR_FILL = 0.72          # Minimum vertical ink share across rows[0]..rows[4] for a bar column.
THICK_FILL = 0.85        # Minimum mean vertical ink share across a thick bar's columns.
GAP_INK_MAX = 0.22       # Maximum non-line ink share inside the white gap between thick and thin bars.
THIN_FILL_3PX = 0.80     # Minimum 3-px vertical ink share for a broken or slanted thin bar.
THIN_PEAK_MIN = 0.42     # Minimum single-column ink share inside a broken thin bar.
THICK_MIN = 0.24         # Minimum width of a thick bar, in staff spaces.
THICK_MAX = 0.85         # Maximum width of a thick bar, in staff spaces.
THIN_MIN = 0.04          # Minimum width of a thin bar, in staff spaces.
THIN_MAX = 0.34          # Maximum width of a thin bar, in staff spaces.
THICK_RATIO = 1.35       # Thick bar must be at least this many times wider than its thin bar.
BAR_GAP = (0.06, 0.80)   # Horizontal gap between the thick bar and thin bar, in staff spaces.

DOT_SPAN = (0.28, 1.25)  # Distance from the thin bar edge to each dot center, in staff spaces.
DOT_CLEAR = 0.08         # Minimum white clearance between the thin bar edge and each dot, in staff spaces.
DOT_WIN = 1.75           # Search window width beside the thin bar, in staff spaces.
DOT_SIZE = (0.13, 0.78)  # Allowed dot width and height, in staff spaces.
DOT_ASPECT = (0.40, 2.25)  # Allowed dot width-to-height ratio.
DOT_FILL = 0.48          # Minimum solid ink ratio inside a dot bounding box.
SPACE2_Y = (1.18, 1.82)  # Allowed upper dot center, in staff spaces below rows[0].
SPACE3_Y = (2.18, 2.82)  # Allowed lower dot center (or upper of shifted pair), in staff spaces below rows[0].
SPACE4_Y = (3.15, 3.82)  # Allowed lower dot center when handwritten repeat dots sit in spaces 3 & 4.
DOT_DY = (0.65, 1.35)    # Allowed vertical distance between the two dots, in staff spaces.
DOT_DX_MAX = 0.30        # Maximum horizontal offset between the two dots, in staff spaces.
DOT_SIZE_RATIO = 2.2     # Maximum width or height ratio between the two dots.

LEFT_GUARD = 2.0         # Repeat barlines must stand past staff['x0'] + LEFT_GUARD * space.
END_MARGIN = 1.5         # Distance from staff['x1'] that counts as the closing end barline.
SYS_ALIGN = 1.25         # Maximum horizontal drift between repeat barlines in one system.
EDGE_SNAP = 1.25         # Maximum distance to snap a repeat barline to a detected bar edge.


def _extract_runs(mask_1d: np.ndarray, x0: int) -> list[tuple[int, int]]:
    """Returns contiguous (start_x, end_x) inclusive intervals where mask_1d is True."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for dx, flag in enumerate(mask_1d):
        if flag and start is None:
            start = x0 + dx
        elif not flag and start is not None:
            runs.append((start, x0 + dx - 1))
            start = None
    if start is not None:
        runs.append((start, x0 + len(mask_1d) - 1))
    return runs


def _double_bar_candidates(ink: np.ndarray, no_lines: np.ndarray, staff: dict, sp: float) -> list[dict]:
    """Finds thick+thin and thin+thick double barlines across one staff."""
    height, width = ink.shape
    r0, _, _, _, r4 = staff['rows']
    top = max(0, int(round(r0)))
    bot = min(height - 1, int(round(r4)))
    if bot - top < 4:
        return []

    x0 = max(0, int(round(staff['x0'] - 0.8 * sp)))
    x1 = min(width, int(round(staff['x1'] + 1.0 * sp)))
    if x1 <= x0:
        return []

    strip = ink[top:bot + 1, x0:x1].astype(np.uint8)
    col_fill = strip.mean(axis=0)
    runs = _extract_runs(col_fill >= BAR_FILL, x0)

    # Recover broken or 1-px slanted thin companion bars near thick bars without bridging narrow gaps.
    wide3 = cv2.dilate(strip, np.ones((1, 3), np.uint8))
    fill3 = wide3.mean(axis=0)
    gap_lo, gap_hi = BAR_GAP[0] * sp, BAR_GAP[1] * sp
    thick_lo, thick_hi = THICK_MIN * sp, THICK_MAX * sp
    thin_lo, thin_hi = max(1.0, THIN_MIN * sp), THIN_MAX * sp

    def _clean_gap(left_end: int, right_start: int) -> bool:
        g0, g1 = left_end + 1, right_start
        if g1 <= g0:
            return False
        return float(no_lines[top:bot + 1, g0:g1].mean()) <= GAP_INK_MAX

    def _solid_thick(t0: int, t1: int) -> bool:
        return float(col_fill[t0 - x0:t1 - x0 + 1].mean()) >= THICK_FILL

    def _find_faint_thin(a0: int, a1: int, side: int) -> tuple[int, int] | None:
        buf = max(2, int(round(gap_lo)))
        if side > 0:
            s0, s1 = a1 + buf, min(x1 - 1, int(round(a1 + gap_hi + thin_hi)))
        else:
            s0, s1 = max(x0, int(round(a0 - gap_hi - thin_hi))), a0 - buf
        if s1 < s0:
            return None
        sub_f3 = fill3[s0 - x0:s1 - x0 + 1]
        sub_raw = col_fill[s0 - x0:s1 - x0 + 1]
        sub_runs = _extract_runs((sub_f3 >= THIN_FILL_3PX) & (sub_raw >= THIN_PEAK_MIN), s0)
        for t0, t1 in sub_runs:
            tw = t1 - t0 + 1
            gap = (t0 - a1 - 1) if side > 0 else (a0 - t1 - 1)
            clean = _clean_gap(a1, t0) if side > 0 else _clean_gap(t1, a0)
            if gap_lo <= gap <= gap_hi and thin_lo <= tw <= thin_hi and clean:
                return (t0, t1)
        return None

    candidates: list[dict] = []
    seen_keys: set[tuple[str, int]] = set()

    def _add(direction: str, left_x: int, right_x: int, thin_edge: int, thick_w: int, thin_w: int,
             thin_pair: bool = False) -> None:
        x_mid = (left_x + right_x) / 2.0
        if x_mid <= staff['x0'] + LEFT_GUARD * sp:
            return
        key = (direction, int(round(x_mid / max(1.0, 0.5 * sp))))
        if key in seen_keys:
            return
        seen_keys.add(key)
        candidates.append({
            'direction': direction,
            'left': left_x,
            'right': right_x,
            'x': x_mid,
            'thin_edge': thin_edge,
            'thick_w': thick_w,
            'thin_w': thin_w,
            'thin_pair': thin_pair,
            'runs': runs,
        })

    # Pair adjacent raw runs first.
    for idx in range(len(runs) - 1):
        a0, a1 = runs[idx]
        b0, b1 = runs[idx + 1]
        aw, bw = a1 - a0 + 1, b1 - b0 + 1
        gap = b0 - a1 - 1
        if not (gap_lo <= gap <= gap_hi) or not _clean_gap(a1, b0):
            continue
        is_std_fwd = thick_lo <= aw <= thick_hi and thin_lo <= bw <= thin_hi and aw >= THICK_RATIO * bw and _solid_thick(a0, a1)
        is_std_bwd = thick_lo <= bw <= thick_hi and thin_lo <= aw <= thin_hi and bw >= THICK_RATIO * aw and _solid_thick(b0, b1)
        if is_std_fwd:
            _add('forward', a0, b1, b1, aw, bw)
        if is_std_bwd:
            _add('backward', a0, b1, a0, bw, aw)
        # Handwritten double repeat barlines (||: and :||) often draw both strokes with the same pen width.
        if not is_std_fwd and not is_std_bwd and thin_lo <= aw <= thick_hi and thin_lo <= bw <= thick_hi:
            _add('forward', a0, b1, b1, aw, bw, thin_pair=True)
            _add('backward', a0, b1, a0, bw, aw, thin_pair=True)

    # Check thick bars that missed a faint or leaning thin bar on either side.
    for a0, a1 in runs:
        aw = a1 - a0 + 1
        if not (thick_lo <= aw <= thick_hi) or not _solid_thick(a0, a1):
            continue
        for side, direction in ((1, 'forward'), (-1, 'backward')):
            comp = _find_faint_thin(a0, a1, side)
            if comp is None:
                continue
            t0, t1 = comp
            tw = t1 - t0 + 1
            if aw < THICK_RATIO * tw:
                continue
            if direction == 'forward':
                _add('forward', a0, t1, t1, aw, tw)
            else:
                _add('backward', t0, a1, t0, aw, tw)

    # Slanted handwritten repeat barlines (e.g. ||: or :|| drawn at a slight slant so 1-px vertical columns drop < 0.72):
    # require strict cross-staff dot confirmation (thin_pair=True -> n_dots >= 2 on multi-staff systems).
    wide5 = cv2.dilate(strip, np.ones((1, 5), np.uint8))
    fill5 = wide5.mean(axis=0)
    runs5 = _extract_runs(fill5 >= 0.72, x0)
    for idx in range(len(runs5) - 1):
        a0, a1 = runs5[idx]
        b0, b1 = runs5[idx + 1]
        gap = b0 - a1 - 1
        aw, bw = a1 - a0 + 1, b1 - b0 + 1
        if 0 <= gap <= gap_hi and aw <= thick_hi + 6 and bw <= thick_hi + 6:
            _add('forward', a0, b1, b1, aw, bw, thin_pair=True)
            _add('backward', a0, b1, a0, bw, aw, thin_pair=True)
    for a0, a1 in runs5:
        aw = a1 - a0 + 1
        if aw <= thick_hi + 8:
            mid_r = 0.5 * (a0 + a1)
            if staff['x0'] + LEFT_GUARD * sp < mid_r <= staff['x0'] + 9.5 * sp:
                _add('forward', a0, a1, a1, aw, aw, thin_pair=True)
            if mid_r >= staff['x1'] - 2.2 * sp:
                _add('backward', a0, a1, a0, aw, aw, thin_pair=True)

    return candidates


def _has_enclosed_hole(comp_mask: np.ndarray) -> bool:
    """Returns True if a dot candidate encloses a visible interior white hole."""
    padded = cv2.copyMakeBorder(comp_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = (padded == 0).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    if n_labels <= 2:
        return False
    # Label 1 is the outside border background; any other background component is an enclosed hole.
    for lbl in range(2, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 3:
            return True
    return False


def _looks_like_augmentation_dots(
    no_lines: np.ndarray,
    top_dot: dict,
    bot_dot: dict,
    sp: float,
) -> bool:
    """Returns True when two backward dots sit directly right of two stacked noteheads."""
    if min(top_dot['dx'], bot_dot['dx']) <= 0.65:
        return False
    height, width = no_lines.shape
    near_heads = 0
    for dot in (top_dot, bot_dot):
        x_hi = max(0, int(round(dot['x0'] - 0.10 * sp)))
        x_lo = max(0, int(round(dot['x0'] - 0.85 * sp)))
        y_lo = max(0, int(round(dot['cy'] - 0.35 * sp)))
        y_hi = min(height, int(round(dot['cy'] + 0.35 * sp)) + 1)
        if x_hi > x_lo and y_hi > y_lo:
            if float(no_lines[y_lo:y_hi, x_lo:x_hi].mean()) >= 0.35:
                near_heads += 1
    return near_heads == 2


def _has_repeat_dots(
    no_lines: np.ndarray,
    staff: dict,
    sp: float,
    cand: dict,
    allow_space34: bool = False,
    *, clear_middle: bool = False,
) -> bool:
    """Checks for two vertically stacked repeat dots in spaces 2 & 3 (or 3 & 4 when allow_space34) beside a thin bar."""
    height, width = no_lines.shape
    r0, _, r2, r3, r4 = staff['rows']
    direction = cand['direction']
    thin_edge = cand['thin_edge']

    y_lo = max(0, int(round(r0 - 0.15 * sp)))
    y_hi = min(height, int(round(r4 + 0.15 * sp)) + 1)
    if y_hi - y_lo < 5:
        return False

    win = int(round(DOT_WIN * sp))
    if direction == 'forward':
        x_lo = min(width, thin_edge + 1)
        x_hi = min(width, thin_edge + 1 + win)
        far_edge = x_hi - x_lo - 1
    else:
        x_lo = max(0, thin_edge - win)
        x_hi = max(0, thin_edge)
        far_edge = 0
    if x_hi - x_lo < 3:
        return False

    band = no_lines[y_lo:y_hi, x_lo:x_hi].copy()
    if clear_middle:
        # A dot can touch the middle line. Test this case only across multiple staves.
        band[int(round(r2)) - y_lo] = 0
    # Mask out any full-height bar columns inside the search window.
    for bar_a, bar_b in cand['runs']:
        ca = max(0, bar_a - x_lo)
        cb = min(x_hi - x_lo, bar_b - x_lo + 1)
        if cb > ca:
            band[:, ca:cb] = 0

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(band, 8)
    size_lo = max(2.0, DOT_SIZE[0] * sp)
    size_hi = DOT_SIZE[1] * sp
    sp2_dots: list[dict] = []
    sp3_dots: list[dict] = []
    sp4_dots: list[dict] = []

    for lbl in range(1, n_labels):
        left = int(stats[lbl, cv2.CC_STAT_LEFT])
        top = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 4 or not (size_lo <= w <= size_hi and size_lo <= h <= size_hi):
            continue
        if not (DOT_ASPECT[0] <= (w / max(1, h)) <= DOT_ASPECT[1]):
            continue
        if area / max(1, w * h) < DOT_FILL:
            continue
        # Reject components clipped by the vertical band edges, the far horizontal edge, or touching the thin bar.
        if top == 0 or top + h >= band.shape[0]:
            continue
        clear_px = 1 if allow_space34 else max(2, int(round(DOT_CLEAR * sp)))
        if direction == 'forward':
            if left < clear_px or left + w - 1 >= far_edge:
                continue
        else:
            if left <= far_edge or left + w > band.shape[1] - clear_px:
                continue

        cx = x_lo + float(centroids[lbl, 0])
        cy = y_lo + float(centroids[lbl, 1])
        dx = (cx - thin_edge) / sp if direction == 'forward' else (thin_edge - cx) / sp
        min_dx = 0.16 if allow_space34 else DOT_SPAN[0]
        if not (min_dx <= dx <= DOT_SPAN[1]):
            continue

        comp_y0 = y_lo + top
        comp_y1 = comp_y0 + h - 1

        comp_mask = (labels[top:top + h, left:left + w] == lbl).astype(np.uint8)
        if _has_enclosed_hole(comp_mask):
            continue

        y_norm = (cy - r0) / sp
        item = {'cx': cx, 'cy': cy, 'dx': dx, 'x0': x_lo + left, 'w': w, 'h': h, 'y_norm': y_norm}
        if SPACE2_Y[0] <= y_norm <= SPACE2_Y[1]:
            if not (comp_y0 < r2 - 1.0 and comp_y1 > r2 + 1.0):
                sp2_dots.append(item)
        elif SPACE3_Y[0] <= y_norm <= SPACE3_Y[1]:
            if not (comp_y0 < r2 - 1.0 and comp_y1 > r2 + 1.0):
                sp3_dots.append(item)
        elif allow_space34 and SPACE4_Y[0] <= y_norm <= SPACE4_Y[1]:
            if not (comp_y0 < r3 - 1.0 and comp_y1 > r3 + 1.0):
                sp4_dots.append(item)

    pair_groups = [(sp2_dots, sp3_dots)]
    if allow_space34:
        pair_groups.append((sp3_dots, sp4_dots))
    for top_dots, bot_dots in pair_groups:
        for td in top_dots:
            for bd in bot_dots:
                dy = bd['cy'] - td['cy']
                if not (DOT_DY[0] * sp <= dy <= DOT_DY[1] * sp):
                    continue
                if abs(td['cx'] - bd['cx']) > DOT_DX_MAX * sp:
                    continue
                if max(td['w'], bd['w']) > DOT_SIZE_RATIO * min(td['w'], bd['w']):
                    continue
                if max(td['h'], bd['h']) > DOT_SIZE_RATIO * min(td['h'], bd['h']):
                    continue
                if direction == 'backward' and _looks_like_augmentation_dots(no_lines, td, bd, sp):
                    continue
                return True
    return False


def _map_bar_index(
    staff: dict,
    staff_edges: list[float],
    sp: float,
    direction: str,
    left_x: float,
    right_x: float,
    x_mid: float,
) -> int:
    """Maps a detected repeat barline position to a raw staff_edges bar slot in 0..len(staff_edges)."""
    if direction == 'backward' and x_mid >= staff['x1'] - END_MARGIN * sp:
        return len(staff_edges)

    # Match edges that fall inside or adjacent to the double barline span.
    span_lo = left_x - 0.6 * sp
    span_hi = right_x + 0.6 * sp
    in_span = [k for k, ex in enumerate(staff_edges) if span_lo <= ex <= span_hi]
    if in_span:
        edge_idx = in_span[-1] if direction == 'forward' else in_span[0]
        return edge_idx + 1 if direction == 'forward' else edge_idx

    if staff_edges:
        nearest = min(range(len(staff_edges)), key=lambda k: abs(staff_edges[k] - x_mid))
        if abs(staff_edges[nearest] - x_mid) <= EDGE_SNAP * sp:
            return nearest + 1 if direction == 'forward' else nearest

    slot = sum(1 for ex in staff_edges if ex < x_mid)
    return max(0, min(len(staff_edges), slot))


def _winged_bar(grey: np.ndarray, staff: dict, opening: bool) -> bool:
    """Read stacked dots beside a thick edge before the blot filter removes the bar."""
    rows = staff['rows']
    space = (rows[4] - rows[0]) / 4
    if space < 4:
        return False
    x = round(staff['x0' if opening else 'x1'])
    # A winged bar extends above and below the staff. A clef after an ordinary double bar
    # can resemble two dots when the horizontal staff lines disappear.
    outer, inner = round(0.65 * space), round(1.8 * space)
    lo = max(0, x - (outer if opening else inner))
    hi = x + (inner if opening else outer)
    for y, side in ((rows[0], -1), (rows[4], 1)):
        a, b = sorted((round(y + side * 0.4 * space), round(y + side * 1.15 * space)))
        wing = grey[max(0, a):max(0, b), lo:hi] < 180
        if not wing.size or wing.mean() < 0.1 or wing.any(axis=1).mean() < 0.75:
            return False
    left = max(0, round(x - 4 * space))
    top = max(0, round(rows[0] - space))
    crop = grey[top:round(rows[4] + space), left:round(x + 4 * space)]
    if not crop.size:
        return False
    local = dict(rows=[row - top for row in rows])
    a, b = round(rows[0] - top), round(rows[4] - top) + 1
    if not 0 <= a < b <= len(crop):
        return False
    # Dark pencil can merge the thin and thick bars. Try a lighter threshold for a faded copy.
    for threshold in (30, 125, 175):
        ink = (crop < threshold).astype(np.uint8)
        runs = _extract_runs(ink[a:b].mean(axis=0) >= BAR_FILL, 0)
        for row in local['rows']:
            ink[round(row - 0.16 * space):round(row + 0.16 * space) + 1] = 0
        for start, end in runs:
            if end - start + 1 < THICK_MIN * space:
                continue
            if abs(left + (start + end) / 2 - x) > (1.3 if opening else 2) * space:
                continue
            candidate = dict(direction='forward' if opening else 'backward',
                             thin_edge=end if opening else start, runs=runs)
            if _has_repeat_dots(ink, local, space, candidate):
                return True
    return False


def _edge_pairs(grey: np.ndarray, staves: list[dict], systems: dict[int, list[int]]):
    """Require both ends when the repeat starts before the clef on a single staff."""
    start = None
    for group in systems.values():
        if len(group) != 1:
            start = None
            continue
        index = group[0]
        staff = staves[index]
        if _winged_bar(grey, staff, True):
            start = index
        if start is not None and _winged_bar(grey, staff, False):
            yield start, index
            start = None


def _paired_dots(no_lines: np.ndarray, staves: list[dict], indices: list[int], per_staff: dict, space: float) -> None:
    """Check both sides when a handwritten bar has uneven strokes on different staves."""
    bars = [(i, c) for i in indices for c in per_staff[i]]
    dotted = [(i, c) for i, c in bars if c['has_dots']]
    extra = []
    for i, cand in bars:
        x = cand['x']
        if cand['right'] - cand['left'] < 0.4 * space or not any(
                j != i and abs(other['x'] - x) <= SYS_ALIGN * space for j, other in bars):
            continue
        for direction, edge in (('forward', 'right'), ('backward', 'left')):
            if any(j == i and c['direction'] == direction and abs(c['x'] - x) < space for j, c in dotted):
                continue
            test = dict(cand, direction=direction, thin_edge=cand[edge], thin_pair=True,
                        is_end=direction == 'backward' and x >= staves[i]['x1'] - END_MARGIN * space)
            if _has_repeat_dots(no_lines, staves[i], space, test, clear_middle=True):
                test['has_dots'] = True
                dotted.append((i, test))
                extra.append((i, test))
    # Require matching dot pairs. An isolated pair can belong to dotted notes.
    for i, cand in extra:
        if any(j != i and c['direction'] == cand['direction'] and abs(c['x'] - cand['x']) <= SYS_ALIGN * space
               for j, c in dotted):
            per_staff[i].append(cand)


def _wide_repeat(grey, staff, notes, edges):
    """Find a solid repeat bar before a long blank part of the staff."""
    rows = staff['rows']
    space = (rows[4] - rows[0]) / 4
    if not notes or space < 8:
        return None
    top, bottom = round(rows[0]), round(rows[4]) + 1
    start = max(0, round(max(staff['x0'] + 7 * space, max(h['cx'] for h in notes) - 3 * space)))
    ink = (grey[top:bottom, start:round(staff['x1'])] < 158).astype('uint8')
    if top < 0 or bottom > grey.shape[0] or ink.shape[1] < 9 * space or not ink.size:
        return None
    for a, b in _extract_runs(ink.mean(axis=0) > 0.68, start):
        if not (0.9 * space < b - a + 1 < 2.1 * space and b + 8 * space < staff['x1']):
            continue
        if a - start < 1.7 * space or any(h['cx'] > b for h in notes):
            continue
        if any(ink[round((y + z) / 2 - top), round(b - start + space):-round(space)].mean() > 0.01
               for y, z in zip(rows, rows[1:])):
            continue
        # Check the two middle spaces for aligned dots and the outer spaces for blank paper.
        dots = []
        for j in range(4):
            lo, hi = round(rows[j] - top + 0.19 * space), round(rows[j + 1] - top - 0.19 * space)
            band = ink[lo:hi, round(a - start - 1.7 * space):round(a - start - 0.19 * space)]
            if not band.size:
                return None
            cols = np.flatnonzero(band.mean(axis=0) > 0.38)
            if j in (0, 3):
                if len(cols) > 0.1 * space:
                    return None
            elif 0.22 * space < len(cols) < 0.9 * space and np.ptp(cols) < space:
                dots.append(cols.mean())
        if len(dots) != 2 or abs(dots[0] - dots[1]) > 0.35 * space:
            continue
        last = max((h for h in notes if h['cx'] < a), key=lambda h: h['cx'], default=None)
        if not last or not 2 * space < a - last['cx'] < 8 * space:
            continue
        # Check for a bar before a whole note. A broken stroke can disappear with the staff lines.
        if last.get('hollow') and not last.get('stems'):
            left, right = round(max(staff['x0'], last['cx'] - 7 * space)), round(last['cx'] - 1.5 * space)
            patch = (grey[top:bottom, left:right] < 158).astype('uint8')
            if patch.size:
                width = 2 * round(0.1 * space) + 1
                full = cv2.dilate(patch, np.ones((1, width), 'uint8')).mean(axis=0) > 0.91
                for p, q in _extract_runs(full, left):
                    x = (p + q) / 2
                    if (q - p < 0.7 * space and any(h['cx'] < x for h in notes)
                            and all(abs(h['cx'] - x) > 1.5 * space for h in notes)
                            and all(abs(edge - x) > space for edge in edges)):
                        edges.append(x)
                        edges.sort()
        return dict(x=(a + b) / 2, left=a, right=b, direction='backward')
    return None


def _closing_whole(grey, staff, notes, edges, space, repeat):
    """Recover the bars of a solo cadence with a whole note on a ledger line."""
    last = max((h for h in notes if h['cx'] < repeat), key=lambda h: h['cx'], default=None)
    if (not last or not last.get('hollow') or last.get('dot') or abs(last.get('place', 0) + 6) > 0.2
            or not 2 * space < repeat - last['cx'] < 5 * space
            or any(abs(s['end'] - last['cy']) > space for s in last['stems'])):
        return
    # Check above the oval for an upright stem. The lyric can touch the oval from below.
    left, right = round(last['cx'] - 1.3 * space), round(last['cx'] + 1.3 * space)
    a, b = round(last['cy'] - 1.65 * space), round(last['cy'] - 0.75 * space)
    crop = grey[max(0, a):b, max(0, left):right]
    if not crop.size or (crop < 150).sum(axis=0).max() > 0.5 * space:
        return
    top, bottom = round(staff['rows'][0]), round(staff['rows'][4]) + 1
    start = round(staff['x0'] + 6 * space)
    mask = (grey[top:bottom, start:left] < 150).astype('uint8')
    if not mask.size:
        return
    width = 2 * round(0.1 * space) + 1
    full = cv2.dilate(mask, np.ones((1, width), 'uint8')).mean(axis=0) > 0.93
    bars = []
    for a, b in _extract_runs(full, start):
        x = (a + b) / 2
        if (b - a <= 0.52 * space and all(abs(x - h['cx']) > 1.3 * space for h in notes)
                and any(h['cx'] < x for h in notes)):
            bars.append(x)
    if len(bars) < 2 or not 2 * space < last['cx'] - bars[-1] < 4 * space:
        return
    # An isolated ledger line through a wide oval can resemble a short stem.
    last['stems'] = []
    last['tails'] = {}
    last.pop('half_stemless', None)
    last.pop('half_stemless_multi', None)
    for x in bars:
        if all(abs(x - edge) > space for edge in edges):
            edges.append(x)
    edges.sort()


def _single_staff_hits(hits, staff, notes, edges, space, grey=None):
    """Separate augmentation dots from repeat dots. Restore a double bar before the next clef."""
    for hit in hits:
        x = hit['x']
        nearby = [h for h in notes if abs(h['cx'] - x) <= 3 * space]
        forward = hit['direction'] == 'forward'
        # A long stem through a chord can look like the bar to the left of two dots.
        # At the closing bar, the same dots can look like a backward repeat.
        left, right = (-0.8, 0.8) if forward else (0.5, 3)
        if sum(left * space <= x - h['cx'] <= right * space
               for h in nearby if h.get('dot')) >= 2:
            continue
        if (staff['x0'] + 6 * space < x < staff['x1'] - 6 * space
                and all(abs(x - edge) > 1.4 * space for edge in edges)
                and all(abs(x - h['cx']) > space for h in nearby)
                and any(h['cx'] < x for h in notes) and any(h['cx'] > x for h in notes)):
            edges.append(x)
            edges.sort()
        if grey is not None and not forward and x < staff['x1'] - 6 * space:
            _closing_whole(grey, staff, notes, edges, space, x)
        yield hit


def read_repeats(
    layers: dict,
    bars_by_staff: dict[int, list[float]],
) -> dict[int, dict[int, dict[str, bool]]]:
    """Detects forward and backward repeat barlines for each staff on a clean page.

    Store the repeat positions in each staff. Add confirmed interior repeats to the barlines.

    Returns `{staff_idx: {bar_idx: {'forward': bool, 'backward': bool}}}` using raw bar slot
    indices `0..len(staff_edges)` where `staff_edges` are interior barlines strictly inside
    `(staff['x0'] + 2 * space, staff['x1'] - space)`.
    """
    staves = layers.get('staves') or []
    if not staves:
        return {}

    ink = layers['ink'].astype(bool)
    lines = layers.get('lines')
    no_lines = (ink & ~lines.astype(bool)).astype(np.uint8) if lines is not None else ink.astype(np.uint8)
    page_space = float(layers.get('space') or 0.0)

    per_staff: dict[int, list[dict]] = {}
    by_system: dict[int, list[int]] = {}
    for s_idx, staff in enumerate(staves):
        sp = float(staff.get('space') or page_space)
        if sp <= 0.0:
            per_staff[s_idx] = []
            continue
        sys_id = int(staff.get('system', s_idx))
        by_system.setdefault(sys_id, []).append(s_idx)
        cands = _double_bar_candidates(ink, no_lines, staff, sp)
        for cand in cands:
            cand['has_dots'] = _has_repeat_dots(no_lines, staff, sp, cand)
            cand['is_end'] = cand['direction'] == 'backward' and cand['x'] >= staff['x1'] - END_MARGIN * sp
        per_staff[s_idx] = cands

    # Reconcile repeat barlines across staves that belong to the same system.
    confirmed: dict[int, list[dict]] = {s_idx: [] for s_idx in range(len(staves))}
    for sys_staves in by_system.values():
        if len(sys_staves) == 1:
            s_idx = sys_staves[0]
            hits = [c for c in per_staff.get(s_idx, []) if c['has_dots']]
            confirmed[s_idx] = hits
            continue

        sys_sp = float(np.median([float(staves[i].get('space') or page_space) for i in sys_staves]))
        _paired_dots(no_lines, staves, sys_staves, per_staff, sys_sp)
        clusters: list[dict] = []
        for s_idx in sys_staves:
            for cand in per_staff.get(s_idx, []):
                matched = None
                for cl in clusters:
                    if cl['direction'] != cand['direction']:
                        continue
                    same_end = cl['is_end'] and cand['is_end']
                    if same_end or abs(cl['x'] - cand['x']) <= SYS_ALIGN * sys_sp:
                        matched = cl
                        break
                if matched is None:
                    clusters.append({
                        'direction': cand['direction'],
                        'x': cand['x'],
                        'is_end': cand['is_end'],
                        'items': {s_idx: cand},
                    })
                else:
                    if matched['items'].get(s_idx, {}).get('has_dots') and not cand['has_dots']:
                        continue
                    matched['items'][s_idx] = cand
                    matched['is_end'] = matched['is_end'] or cand['is_end']
                    matched['x'] = float(np.median([it['x'] for it in matched['items'].values()]))

        has_sys_fwd = any(
            cl['direction'] == 'forward' and sum(1 for it in cl['items'].values() if it['has_dots']) >= 2
            for cl in clusters
        )
        for cl in clusters:
            items = cl['items']
            n_dots = sum(1 for it in items.values() if it['has_dots'])
            n_bars = len(items)
            all_thin = all(it.get('thin_pair') for it in items.values())
            if n_dots >= 2 or ((not all_thin or (cl['is_end'] and has_sys_fwd)) and n_dots >= 1 and n_bars == len(sys_staves)):
                for s_idx in sys_staves:
                    if s_idx in items:
                        confirmed[s_idx].append(items[s_idx])
                    else:
                        staff = staves[s_idx]
                        x_pos = float(staff['x1']) if cl['is_end'] else cl['x']
                        confirmed[s_idx].append({
                            'direction': cl['direction'],
                            'left': x_pos,
                            'right': x_pos,
                            'x': x_pos,
                        })

        # Handwritten idiom: double vertical bar at the left system margin (before the clef) paired
        # with repeat dots directly after the upper (treble) clef, when the system has a closing ':||'.
        has_sys_bwd = any(c['direction'] == 'backward' for s_idx in sys_staves for c in confirmed[s_idx])
        has_conf_fwd = any(c['direction'] == 'forward' for s_idx in sys_staves for c in confirmed[s_idx])
        if has_sys_bwd and not has_conf_fwd:
            left_dbl_ok = True
            left_edges: dict[int, tuple[int, int, list[tuple[int, int]]]] = {}
            for s_idx in sys_staves:
                st = staves[s_idx]
                sp_l = float(st.get('space') or page_space)
                r0_l, _, _, _, r4_l = st['rows']
                t_l, b_l = max(0, int(round(r0_l))), min(ink.shape[0] - 1, int(round(r4_l)))
                lx0 = max(0, int(round(st['x0'] - 0.6 * sp_l)))
                lx1 = min(ink.shape[1], int(round(st['x0'] + 1.6 * sp_l)))
                if b_l <= t_l or lx1 <= lx0:
                    left_dbl_ok = False
                    break
                l_runs = _extract_runs(ink[t_l:b_l + 1, lx0:lx1].mean(axis=0) >= BAR_FILL, lx0)
                if len(l_runs) < 2:
                    left_dbl_ok = False
                    break
                a0, a1 = l_runs[0]
                b0, b1 = l_runs[1]
                lgap = b0 - a1 - 1
                if not (max(2.0, BAR_GAP[0] * sp_l) <= lgap <= BAR_GAP[1] * sp_l):
                    left_dbl_ok = False
                    break
                left_edges[s_idx] = (a0, b1, l_runs)
            if left_dbl_ok:
                # Check upper staff for two stacked round dots in spaces 2 & 3 after the clef
                # (a treble clef never has two isolated stacked dots in spaces 2 & 3).
                top_s = sys_staves[0]
                st0 = staves[top_s]
                sp0 = float(st0.get('space') or page_space)
                r0_t, _, r2_t, _, r4_t = st0['rows']
                yl0 = max(0, int(round(r0_t - 0.15 * sp0)))
                yl1 = min(ink.shape[0], int(round(r4_t + 0.15 * sp0)) + 1)
                xl0 = min(ink.shape[1], int(round(st0['x0'] + 1.2 * sp0)))
                xl1 = min(ink.shape[1], int(round(st0['x0'] + 5.2 * sp0)))
                if yl1 - yl0 >= 5 and xl1 - xl0 >= 5:
                    band_l = no_lines[yl0:yl1, xl0:xl1].copy()
                    n_lbl, lbls, st_cc, cts = cv2.connectedComponentsWithStats(band_l, 8)
                    sz_lo, sz_hi = max(2.0, DOT_SIZE[0] * sp0), DOT_SIZE[1] * sp0
                    td_l, bd_l = [], []
                    for lb in range(1, n_lbl):
                        lf = int(st_cc[lb, cv2.CC_STAT_LEFT])
                        tp = int(st_cc[lb, cv2.CC_STAT_TOP])
                        ww = int(st_cc[lb, cv2.CC_STAT_WIDTH])
                        hh = int(st_cc[lb, cv2.CC_STAT_HEIGHT])
                        ar = int(st_cc[lb, cv2.CC_STAT_AREA])
                        if ar < 4 or not (sz_lo <= ww <= sz_hi and sz_lo <= hh <= sz_hi):
                            continue
                        if not (DOT_ASPECT[0] <= (ww / max(1, hh)) <= DOT_ASPECT[1]):
                            continue
                        if ar / max(1, ww * hh) < DOT_FILL or tp == 0 or tp + hh >= band_l.shape[0]:
                            continue
                        cy_d = yl0 + float(cts[lb, 1])
                        cx_d = xl0 + float(cts[lb, 0])
                        if (yl0 + tp) < r2_t - 1.0 and (yl0 + tp + hh - 1) > r2_t + 1.0:
                            continue
                        cm = (lbls[tp:tp + hh, lf:lf + ww] == lb).astype(np.uint8)
                        if _has_enclosed_hole(cm):
                            continue
                        yn = (cy_d - r0_t) / sp0
                        it_d = {'cx': cx_d, 'cy': cy_d, 'w': ww, 'h': hh}
                        if SPACE2_Y[0] <= yn <= SPACE2_Y[1]:
                            td_l.append(it_d)
                        elif SPACE3_Y[0] <= yn <= SPACE3_Y[1]:
                            bd_l.append(it_d)
                    post_clef_dots = any(
                        DOT_DY[0] * sp0 <= (bd['cy'] - td['cy']) <= DOT_DY[1] * sp0
                        and abs(td['cx'] - bd['cx']) <= DOT_DX_MAX * sp0
                        and max(td['w'], bd['w']) <= DOT_SIZE_RATIO * min(td['w'], bd['w'])
                        and max(td['h'], bd['h']) <= DOT_SIZE_RATIO * min(td['h'], bd['h'])
                        for td in td_l for bd in bd_l
                    )
                    if post_clef_dots:
                        for s_idx in sys_staves:
                            a0_s, b1_s, _ = left_edges[s_idx]
                            confirmed[s_idx].append({
                                'direction': 'forward',
                                'left': a0_s,
                                'right': b1_s,
                                'x': 0.5 * (a0_s + b1_s),
                            })

    # Page-level fallback: when a page has a confirmed backward repeat (:||) and zero forward repeats yet,
    # detect a multi-staff system-spanning vertical barline standing after the clef/key (and before the first
    # interior measure end) with stacked repeat dots (spaces 2&3 or 3&4) immediately to its right.
    has_page_bwd = any(c['direction'] == 'backward' for cl_list in confirmed.values() for c in cl_list)
    has_page_fwd = any(c['direction'] == 'forward' for cl_list in confirmed.values() for c in cl_list)
    if has_page_bwd and not has_page_fwd:
        for sys_staves in by_system.values():
            if len(sys_staves) < 2:
                continue
            top_st = staves[sys_staves[0]]
            bot_st = staves[sys_staves[-1]]
            sp_sys = float(top_st.get('space') or page_space)
            y_sys0 = max(0, int(round(top_st['rows'][0])))
            y_sys1 = min(ink.shape[0] - 1, int(round(bot_st['rows'][4])))
            x_sys0 = max(0, int(round(max(staves[i]['x0'] for i in sys_staves) + 3.0 * sp_sys)))
            first_edges = [
                min(x for x in bars_by_staff.get(i, []) if staves[i]['x0'] + 2.0 * sp_sys < x < staves[i]['x1'] - sp_sys)
                for i in sys_staves
                if any(staves[i]['x0'] + 2.0 * sp_sys < x < staves[i]['x1'] - sp_sys for x in bars_by_staff.get(i, []))
            ]
            x_lim = (min(first_edges) - 1.5 * sp_sys) if first_edges else (x_sys0 + 14.0 * sp_sys)
            x_sys1 = min(ink.shape[1], int(round(x_lim)))
            if y_sys1 <= y_sys0 + 10 or x_sys1 <= x_sys0 + 4:
                continue
            sys_strip = cv2.dilate(ink[y_sys0:y_sys1 + 1, x_sys0:x_sys1].astype(np.uint8), np.ones((1, 5), np.uint8))
            sys_runs = _extract_runs(sys_strip.mean(axis=0) >= 0.78, x_sys0)
            found_sys_bar = None
            for a0, a1 in sys_runs:
                if (a1 - a0 + 1) > THICK_MAX * sp_sys + 12:
                    continue
                hit_dots = False
                for i in sys_staves:
                    st_i = staves[i]
                    sp_i = float(st_i.get('space') or sp_sys)
                    rt0 = max(0, int(round(st_i['rows'][0])))
                    rt4 = min(ink.shape[0] - 1, int(round(st_i['rows'][4])))
                    sx0 = max(0, a0 - 2)
                    sx1 = min(ink.shape[1], a1 + 3)
                    raw_i = _extract_runs(ink[rt0:rt4 + 1, sx0:sx1].mean(axis=0) >= 0.65, sx0) if (rt4 > rt0 and sx1 > sx0) else []
                    te_i = raw_i[-1][1] if raw_i else a1
                    runs_i = raw_i if raw_i else [(a0, a1)]
                    if _has_repeat_dots(
                        no_lines, st_i, sp_i,
                        {'direction': 'forward', 'thin_edge': te_i, 'runs': runs_i},
                        allow_space34=True,
                    ):
                        hit_dots = True
                        break
                if hit_dots:
                    found_sys_bar = (a0, a1)
                    break
            if found_sys_bar is not None:
                a0, a1 = found_sys_bar
                for i in sys_staves:
                    confirmed[i].append({
                        'direction': 'forward',
                        'left': a0,
                        'right': a1,
                        'x': 0.5 * (a0 + a1),
                    })
                break

    if layers.get('grey') is not None:
        for first, last in _edge_pairs(layers['grey'], staves, by_system):
            for index, direction, field in ((first, 'forward', 'x0'), (last, 'backward', 'x1')):
                x = staves[index][field]
                confirmed[index].append(dict(direction=direction, left=x, right=x, x=x))

        from . import scan_barlines, scan_repeat_dots
        scan_repeat_dots.recover(layers['grey'], staves, by_system, bars_by_staff, confirmed)

    if layers.get('heads'):
        for indices in by_system.values():
            if (len(indices) == 2 and layers.get('grey') is not None and all(
                    any(hit['direction'] == 'backward' and staves[i]['x1'] - hit['x'] < 2.3 * page_space
                        for hit in confirmed[i]) for i in indices)):
                scan_barlines.align_repeat_bars(layers['grey'], staves, indices, layers['heads'], bars_by_staff)
            if len(indices) != 1:
                continue
            i = indices[0]
            notes = [h for h in layers['heads'] if h['staff'] == i]
            sp = float(staves[i].get('space') or page_space)
            edges = bars_by_staff.get(i, [])
            if layers.get('grey') is not None:
                hit = _wide_repeat(layers['grey'], staves[i], notes, edges)
                if hit:
                    if not any(abs(h['x'] - hit['x']) < sp for h in confirmed[i]):
                        confirmed[i].append(hit)
                    # The ink in a solid repeat bar can look like a filled notehead.
                    for h in list(notes):
                        if hit['left'] <= h['cx'] <= hit['right'] and not h.get('hollow'):
                            notes.remove(h)
                            layers['heads'].remove(h)
            if not confirmed[i]:
                continue
            bars_by_staff[i] = edges
            confirmed[i] = list(_single_staff_hits(confirmed[i], staves[i], notes, edges, sp, layers.get('grey')))

    out: dict[int, dict[int, dict[str, bool]]] = {}
    for s_idx, staff in enumerate(staves):
        hits = confirmed.get(s_idx)
        staff['repeat_edges'] = sorted((hit['x'], 'repeat_' + hit['direction']) for hit in hits)
        if not hits:
            continue
        sp = float(staff.get('space') or page_space)
        raw_bars = sorted(bars_by_staff.get(s_idx, []))
        staff_edges = [x for x in raw_bars if staff['x0'] + 2.0 * sp < x < staff['x1'] - sp]
        staff_map: dict[int, dict[str, bool]] = {}
        for hit in hits:
            direction = hit['direction']
            bar_idx = _map_bar_index(
                staff, staff_edges, sp, direction, hit['left'], hit['right'], hit['x'],
            )
            entry = staff_map.setdefault(bar_idx, {'forward': False, 'backward': False})
            entry[direction] = True
        if staff_map:
            out[s_idx] = staff_map

    return out
