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
