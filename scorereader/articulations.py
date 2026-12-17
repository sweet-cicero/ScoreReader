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
    if gap.mean() > 0.10:
        return False
    t = np.arange(w) / w
    error = (abs(upper / h - t * 0.5) + abs((h - 1 - lower) / h - t * 0.5)) / 2
    return bool(np.mean(error) < 0.085)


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


def _isolated_comma(bare: np.ndarray, x: float, y: float, sp: float, top: float) -> bool:
    """Reject a semicolon, an exclamation point, or the curved end of a letter."""
    def area(x0, x1, y0, y1):
        sample = bare[max(0, round(y + y0 * sp)):max(0, round(y + y1 * sp)),
                      max(0, round(x + x0 * sp)):max(0, round(x + x1 * sp))]
        return sample.sum() / sp ** 2

    if max(area(-0.45, 0.45, -1.1, -0.74), area(-0.45, 0.45, 0.74, 1.1)) > 0.065:
        return False
    if area(0.46, 1.05, -0.65, 0.3) > 0.12:
        return False
    # The preceding note can overlap the left margin near the top staff line.
    return y >= top - sp or area(-1.05, -0.46, -0.65, 0.3) <= 0.12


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
                if min(lengths) > 0.75 or (height == 8 and max(lengths) == 1 and scores[row, col] < 0.85):
                    continue
            candidates = []
            for i, staff in enumerate(staves):
                target = _near_head(by_staff[i], x, y, staff['space'], 'accent')
                if target is not None:
                    candidates.append((abs(target['cy'] - y) + abs(target['cx'] - x), i, target))
            if candidates:
                _, i, target = min(candidates)
                out.append(dict(mark='accent', x=x, y=y, staff=i, target_x=float(target['cx'])))


def _pauses(bare: np.ndarray, staff: dict) -> list[tuple[str, float, float]]:
    """Match the two slashes together. A staff line can divide either slash."""
    sp = staff['space']
    top = staff['rows'][0]
    x0 = max(0, round(staff['x0'] - sp))
    y0 = max(0, round(top - 5 * sp))
    patch = bare[y0:round(top + 3 * sp), x0:round(staff['x1'] + sp)]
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
    slashes = np.zeros((30, 26), np.uint8)
    for x in (3, 10):
        cv2.line(slashes, (x, 26), (x + 11, 3), 255, 1, cv2.LINE_AA)
    for mark, template, threshold in (('caesura', slashes, 0.55),
                                      ('breath-mark', comma, 0.76),
                                      ('breath-mark', cv2.resize(comma, (12, 18)), 0.755),
                                      ('breath-mark', cv2.resize(comma, (10, 15)), 0.77)):
        scores = cv2.matchTemplate(band, template, cv2.TM_CCOEFF_NORMED)
        for row, col in zip(*np.where((scores >= threshold) & (scores == cv2.dilate(scores, np.ones((7, 7), np.uint8))))):
            x = x0 + (int(col) + template.shape[1] / 2) / scale
            y = y0 + (int(row) + template.shape[0] / 2) / scale
            if mark == 'caesura':
                # A single slash can match either arm of the pair.
                ys = np.arange(4, 26)
                xs = np.rint(3 + (26 - ys) * 11 / 23).astype(int)
                if any((band[row + ys, col + xs + shift] > 70).mean() < 0.61 for shift in (0, 7)):
                    continue
            if mark == 'breath-mark':
                # A round dot can match the lobe. Require the descending tail as well.
                if y > top + 0.4 * sp:
                    continue
                h, w = template.shape
                tail = band[row + round(0.53 * h):row + round(0.75 * h),
                            col + round(0.56 * w):col + round(0.88 * w)]
                if (tail > 96).any(axis=1).mean() < 0.5 or (tail > 96).mean() > 0.8:
                    continue
            if not any(abs(px - x) < 0.4 * sp and abs(py - y) < 0.4 * sp for _, px, py in results):
                results.append((mark, x, y))
    return results


def _near_head(heads: list[dict], x: float, y: float, sp: float, mark: str) -> dict | None:
    if mark in ('breath-mark', 'caesura'):
        earlier = [h for h in heads if 0.25 * sp <= x - h['cx'] <= 22 * sp]
        return max(earlier, key=lambda h: h['cx'], default=None)
    if mark == 'staccato' and any(0.66 * sp < x - h['cx'] < 2.5 * sp
                                  and abs(h['cy'] - y) < 0.76 * sp for h in heads):
        return None
    candidates = []
    max_dx = {'staccato': 0.35, 'accent': 2.1, 'tenuto': 0.92}[mark]
    for h in heads:
        dx = abs(h['cx'] - x) / sp
        if dx > max_dx:
            continue
        dy = abs(h['cy'] - y) / sp
        if dy < 0.65:
            continue
        tip = min((abs(s['end'] - y) / sp for s in h.get('stems', ())), default=999)
        if ((mark == 'accent' and dy <= 9.5) or (mark == 'tenuto' and (dy <= 2.1 or tip < 2.5))
                or (mark == 'staccato' and (dy < 1.65 or tip < 1.2))):
            candidates.append((dx + 0.05 * dy, h))
    return min(candidates, key=lambda c: c[0])[1] if candidates else None


def _clear(bare: np.ndarray, x: int, y: int, w: int, h: int, sp: float) -> bool:
    """Reject a dot inside a fermata or a short stroke in a line of text."""
    height, width = bare.shape
    pad = round(0.30 * sp)
    left, right = max(0, x - pad), min(width, x + w + pad)
    top, bottom = max(0, y - pad), min(height, y + h + pad)
    surround = bare[top:bottom, left:right]
    if w < 0.7 * sp:
        # A fermata surrounds its dot with ink on both sides.
        r = round(1.48 * sp)
        sides = bare[max(0, y - r):y + h + r, max(0, x - r):x + w + r]
        if sides.shape[1] >= 2.5 * sp:
            wings = round(sp * 1.06)
            if (sides[:, :wings].any(axis=1) & sides[:, -wings:].any(axis=1)).sum() >= 0.26 * sp:
                return False
    return int(surround.sum()) - int(bare[y:y + h, x:x + w].sum()) <= 0.03 * sp ** 2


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
    words = layers.get('words', ())

    def in_words(cx: float, cy: float) -> bool:
        return any(row['x0'] <= cx <= row['x1'] and row['top'] <= cy <= row['bottom'] for row in words)

    out = []
    for i, staff in enumerate(staves):
        own = by_staff[i]
        if not own:
            continue
        sp = float(staff['space'])
        top, bottom = staff['rows'][0], staff['rows'][4]
        keep = ((left >= staff['x0'] - sp) & (left <= staff['x1'] + sp)
                & (row >= top - 5 * sp) & (row <= bottom + 4 * sp)
                & (width >= 0.18 * sp) & (width <= 2.1 * sp)
                & (height >= 0.07 * sp) & (height <= 2.75 * sp))
        pauses = _pauses(bare, staff)
        for mark, cx, cy in pauses:
            target = _near_head(own, cx, cy, sp, mark)
            if mark == 'breath-mark' and not _isolated_comma(bare, cx, cy, sp, top):
                continue
            if target is not None and not in_words(cx, cy):
                out.append(dict(mark=mark, x=cx, y=cy, staff=i, target_x=float(target['cx'])))
        for k in np.flatnonzero(keep):
            x, y, w, h, count = map(int, stats[k])
            cx, cy = x + w / 2, y + h / 2
            rel = (cy - top) / sp
            sw, sh = w / sp, h / sp
            fill = count / (w * h)
            if 1.1 <= sw <= 2.1 and 0.54 <= sh <= 1.48 and 1.05 <= w / h <= 2.8 and 0.12 <= fill <= 0.56:
                if not _accent(labels[y:y + h, x:x + w] == k):
                    continue
                mark = 'accent'
            elif (-4 < rel < 0.8 and 0.39 <= sw <= 1 and 0.72 <= sh <= 1.65
                  and 0.4 <= w / h <= 0.87 and 0.36 <= fill <= 0.77):
                if not _comma(labels[y:y + h, x:x + w] == k):
                    continue
                if any(abs(px - cx) < sp * 0.65 and abs(py - cy) < sp * 0.65 for _, px, py in pauses):
                    continue
                if not _isolated_comma(bare, cx, cy, sp, top):
                    continue
                mark = 'breath-mark'
            elif (0.84 <= sw <= 1.54 and 0.07 <= sh <= 0.27 and w >= 4 * h and fill >= 0.77):
                mark = 'tenuto'
            elif (0.23 <= sw <= 0.55 and 0.23 <= sh <= 0.55 and 0.78 <= w / h <= 1.28
                  and count >= 6 and 0.58 <= fill <= 0.94):
                mark = 'staccato'
            else:
                continue
            target = _near_head(own, cx, cy, sp, mark)
            if target is None or (mark != 'accent' and in_words(cx, cy)):
                continue
            if mark in ('staccato', 'tenuto'):
                if mark == 'tenuto' and abs(target['cx'] - cx) > 0.4 * sp and abs(target['cy'] - cy) < 2.1 * sp:
                    continue
                if not _clear(bare, x, y, w, h, sp):
                    continue
                if mark == 'tenuto' and abs(target['cy'] - cy) > 2.1 * sp and not -0.42 < rel < 4.42:
                    # A lyric hyphen can line up with the stem of a note.
                    side = round(3.2 * sp)
                    band = bare[max(0, y - round(sp * 0.28)):y + h + round(sp * 0.28)]
                    if min(band[:, max(0, x - side):x].sum(), band[:, x + w:x + w + side].sum()) > 0.12 * sp**2:
                        continue
                if mark == 'staccato' and abs(target['cy'] - cy) > 2.1 * sp and w >= 0.49 * sp:
                    continue
            out.append(dict(mark=mark, x=cx, y=cy, staff=i, target_x=float(target['cx'])))
    _accents(bare, staves, by_staff, out)
    return out
