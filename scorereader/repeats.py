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
SPACE3_Y = (2.18, 2.82)  # Allowed lower dot center, in staff spaces below rows[0].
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

    def _add(direction: str, left_x: int, right_x: int, thin_edge: int, thick_w: int, thin_w: int) -> None:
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
        if thick_lo <= aw <= thick_hi and thin_lo <= bw <= thin_hi and aw >= THICK_RATIO * bw and _solid_thick(a0, a1):
            _add('forward', a0, b1, b1, aw, bw)
        if thick_lo <= bw <= thick_hi and thin_lo <= aw <= thin_hi and bw >= THICK_RATIO * aw and _solid_thick(b0, b1):
            _add('backward', a0, b1, a0, bw, aw)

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
) -> bool:
    """Checks for two vertically stacked repeat dots in spaces 2 and 3 beside a thin bar."""
    height, width = no_lines.shape
    r0, _, r2, _, r4 = staff['rows']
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
    # Mask out any full-height bar columns inside the search window.
    for bar_a, bar_b in cand['runs']:
        ca = max(0, bar_a - x_lo)
        cb = min(x_hi - x_lo, bar_b - x_lo + 1)
        if cb > ca:
            band[:, ca:cb] = 0

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(band, 8)
    size_lo = max(2.0, DOT_SIZE[0] * sp)
    size_hi = DOT_SIZE[1] * sp
    top_dots: list[dict] = []
    bot_dots: list[dict] = []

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
        clear_px = max(2, int(round(DOT_CLEAR * sp)))
        if direction == 'forward':
            if left < clear_px or left + w - 1 >= far_edge:
                continue
        else:
            if left <= far_edge or left + w > band.shape[1] - clear_px:
                continue

        cx = x_lo + float(centroids[lbl, 0])
        cy = y_lo + float(centroids[lbl, 1])
        dx = (cx - thin_edge) / sp if direction == 'forward' else (thin_edge - cx) / sp
        if not (DOT_SPAN[0] <= dx <= DOT_SPAN[1]):
            continue

        comp_y0 = y_lo + top
        comp_y1 = comp_y0 + h - 1
        if comp_y0 < r2 - 1.0 and comp_y1 > r2 + 1.0:
            continue

        comp_mask = (labels[top:top + h, left:left + w] == lbl).astype(np.uint8)
        if _has_enclosed_hole(comp_mask):
            continue

        y_norm = (cy - r0) / sp
        item = {'cx': cx, 'cy': cy, 'dx': dx, 'x0': x_lo + left, 'w': w, 'h': h, 'y_norm': y_norm}
        if SPACE2_Y[0] <= y_norm <= SPACE2_Y[1]:
            top_dots.append(item)
        elif SPACE3_Y[0] <= y_norm <= SPACE3_Y[1]:
            bot_dots.append(item)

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


def read_repeats(
    layers: dict,
    bars_by_staff: dict[int, list[float]],
) -> dict[int, dict[int, dict[str, bool]]]:
    """Detects forward and backward repeat barlines for each staff on a clean page.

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
            confirmed[s_idx] = [c for c in per_staff.get(s_idx, []) if c['has_dots']]
            continue

        sys_sp = float(np.median([float(staves[i].get('space') or page_space) for i in sys_staves]))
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
                    matched['items'][s_idx] = cand
                    matched['is_end'] = matched['is_end'] or cand['is_end']
                    matched['x'] = float(np.median([it['x'] for it in matched['items'].values()]))

        for cl in clusters:
            items = cl['items']
            n_dots = sum(1 for it in items.values() if it['has_dots'])
            n_bars = len(items)
            if n_dots >= 2 or (n_dots >= 1 and n_bars == len(sys_staves)):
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

    out: dict[int, dict[int, dict[str, bool]]] = {}
    for s_idx, staff in enumerate(staves):
        hits = confirmed.get(s_idx)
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
