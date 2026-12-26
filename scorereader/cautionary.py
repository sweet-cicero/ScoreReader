"""Read printed accidentals inside curved parentheses."""

import cv2
import numpy as np


def _arc(height):
    mask = np.zeros((41, 16), np.uint8)
    path = [(3 + round(8 * t * t), 20 + round(height * t)) for t in np.linspace(-1, 1, 33)]
    cv2.polylines(mask, [np.int32(path)], False, 1, 2)
    return mask


def _symbol(sign):
    """Draw the two parentheses and the enclosed sign at 16 pixels per staff space."""
    mask = np.zeros((43, 49), np.uint8)
    left = _arc(14)
    x = 5 if sign == -1 else 1
    mask[1:-1, x:x + 16] = left
    mask[1:-1, -x - 16:-x] = left[:, ::-1]
    if sign == 0:
        cv2.line(mask, (20, 1), (20, 28), 1, 1)
        cv2.line(mask, (28, 14), (28, 41), 1, 2)
        for y in (15, 28):
            cv2.line(mask, (20, y), (28, y - 1), 1, 3)
    elif sign == 1:
        for side in (-1, 1):
            x = 24 + side * 4
            cv2.line(mask, (x, 2), (x, 40), 1, 2)
            cv2.line(mask, (15, 23 + side * 6), (33, 19 + side * 6), 1, 3)
    else:
        cv2.line(mask, (19, 0), (19, 31), 1, 2)
        bowl = [(19, 17), (23, 14), (28, 15), (29, 18), (27, 24), (19, 30)]
        cv2.polylines(mask, [np.int32(bowl)], False, 1, 3)
    return mask


_ARCS = (_arc(14), _arc(17))
_SYMBOLS = {sign: _symbol(sign) for sign in (0, -1, 1)}


def _enclosed(crop):
    """Find both curved strokes at the height of an accidental that the reader already found."""
    for arc in _ARCS:
        left = cv2.matchTemplate(crop, arc, cv2.TM_CCOEFF_NORMED)
        right = cv2.matchTemplate(crop, arc[:, ::-1], cv2.TM_CCOEFF_NORMED)
        # Allow a small difference in the height and spacing of the two strokes.
        right = cv2.dilate(right, np.ones((4, 5), np.uint8))
        for gap in (19, 23, 27, 31):
            score = np.minimum(left[:, :-gap], right[:, gap:])
            _, best, _, (x, y) = cv2.minMaxLoc(score)
            if best >= 0.53 and abs(y - 6) <= 3 and 28 <= 78 - x - gap / 2 <= 57:
                return True
    return False


def recover(layers: dict, heads: list[dict]) -> None:
    """Use the staff position to separate adjacent notes in a chord."""
    for note in heads:
        if note.get('parentheses') or not (note.get('stems') or note.get('hollow')):
            continue
        staff = layers['staves'][note['staff']]
        space = staff['space']
        x = note['cx']
        if not np.isfinite(space) or space < 10 or x < staff.get('x0', 0) + 4 * space:
            continue
        y = staff['rows'][2] - round(note['place']) * space / 2
        step = space / 16
        transform = np.float32([[step, 0, x - 86 * step], [0, step, y - 26 * step]])
        crop = cv2.warpAffine(layers['bare'], transform, (84, 53),
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        if note.get('sign') is not None:
            if _enclosed(crop):
                note['parentheses'] = True
            continue
        # When the parentheses touch the sign, check the complete shape before adding a new accidental.
        for sign, mask in _SYMBOLS.items():
            result = cv2.matchTemplate(crop, mask, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(result)
            if best < 0.49 or abs(v - 5) > 3 or not 28 <= 62 - u <= 57:
                continue
            # A single flat can match the center. Require ink on both curves and the sign.
            sample = crop[v:v + 43, u:u + 49]
            covered = cv2.bitwise_and(sample, mask)
            if all(cv2.countNonZero(covered[:, a:b]) >= 0.45 * cv2.countNonZero(mask[:, a:b])
                   for a, b in ((0, 17), (17, 32), (32, 49))):
                note.update(sign=sign, parentheses=True)
                break


def _editorial_candidates(ink, staff):
    """Find parenthesized signs in the margins above and below a staff."""
    space = staff['space']
    if not np.isfinite(space) or space < 8:
        return
    x0 = max(0, round(staff.get('x0', 0) - space))
    x1 = min(ink.shape[1], round(staff.get('x1', ink.shape[1]) + space))
    for side, row in ((-1, staff['rows'][0]), (1, staff['rows'][4])):
        y0 = max(0, round(row - (6.8 if side < 0 else 0.85) * space))
        y1 = min(ink.shape[0], round(row + (0.85 if side < 0 else 6.8) * space))
        strip = ink[y0:y1, x0:x1]
        if min(strip.shape) < 3 * space:
            continue
        for size in (13, 16, 19):
            scale = size / space
            norm = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            for sign, mask in _SYMBOLS.items():
                h, w = mask.shape
                if norm.shape[0] < h or norm.shape[1] < w:
                    continue
                scores = cv2.matchTemplate(norm, mask, cv2.TM_CCOEFF_NORMED)
                if scores.max() < 0.55:
                    continue
                peaks = cv2.dilate(scores, np.ones((13, 13), np.uint8))
                for y, x in zip(*np.where((scores >= 0.55) & (scores == peaks))):
                    cy = y0 + (y + h / 2) / scale
                    if not 0.85 <= (cy - row) * side / space <= 5:
                        continue
                    sample = norm[y:y + h, x:x + w]
                    # All three accidentals have an upper shaft. A piano sign has a descender.
                    if np.count_nonzero(sample[:12, 17:23].any(axis=1)) < 9:
                        continue
                    if sign != -1 and np.count_nonzero(sample[-12:, 26:31].any(axis=1)) < 9:
                        continue
                    covered = cv2.bitwise_and(sample, mask)
                    if all(cv2.countNonZero(covered[:, a:b]) >= 0.45 * cv2.countNonZero(mask[:, a:b])
                           for a, b in ((0, 17), (17, 32), (32, 49))):
                        cx = x0 + (x + w / 2) / scale
                        yield float(scores[y, x]), float(cx), float(cy), sign


def editorial(layers: dict, note_pairs: list[tuple[dict, dict]]) -> None:
    """Attach an optional accidental to the nearest chord note. Keep the written pitch."""
    staves = layers['staves']
    candidates = []
    for index in {note['staff'] for _, note in note_pairs if not note.get('ison')}:
        candidates.extend(_editorial_candidates(layers['bare'], staves[index]))
    seen = []
    for _, x, y, sign in sorted(candidates, reverse=True):
        choices = []
        for event, note in note_pairs:
            if note.get('ison'):
                continue
            staff = staves[note['staff']]
            space = staff['space']
            if not np.isfinite(space) or space < 8:
                continue
            dx = abs(note['x'] - x) / space
            offset = (staff['rows'][2] - y) / space
            distance = abs(offset - note['place'] / 2)
            if dx > 0.75 or not 2.85 <= abs(offset) <= 7 or not 1.5 <= distance <= 7.5:
                continue
            side = 'above' if offset > 0 else 'below'
            rank = (abs(offset), round(dx, 2), distance, note['voice'] != (1 if offset > 0 else 2))
            choices.append((rank, event, note, side, space))
        if not choices:
            continue
        _, event, note, side, space = min(choices, key=lambda c: c[0])
        # Two staff margins or template sizes can give the same sign.
        if any(max(abs(x - u), abs(y - v)) <= 0.6 * space for u, v in seen):
            continue
        seen.append((x, y))
        item = dict(mark={-1: 'flat', 0: 'natural', 1: 'sharp'}[sign], placement=side, parentheses=True, x=x, y=y)
        event.setdefault('accidental_marks', []).append(item)
        note['accidental_marks'] = event['accidental_marks']
