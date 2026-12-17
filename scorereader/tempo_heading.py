"""Read handwritten tempo words above the title of a score."""
import cv2
import numpy as np


def _quickly(parts, ink, space):
    # The q and the final y extend below the short cursive letters between them.
    for x, y, w, h in parts:
        if not (1.6 * space < h < 3.5 * space and 0.45 * h < w < 0.95 * h):
            continue
        first = ink[y:y + h, x:x + w]
        if (not first[:h // 3, :w // 4].any() or not first[:h // 3, 3 * w // 4:].any()
                or not first[-h // 3:, w // 3:].any() or first[-h // 3:, :w // 4].any()):
            continue
        for a, b, u, v in parts:
            if not (2.3 * h < a - x < 4.6 * h and 0.75 * v < u < 1.5 * v
                    and 0.5 * h < v < 1.3 * h and 0.25 * h < b - y < 0.7 * h):
                continue
            tail = ink[b:b + v, a:a + u]
            if (not tail[:v // 3, -u // 3:].any() or not tail[-v // 3:, :u // 3].any()
                    or tail[-v // 3:, u // 2:].any()):
                continue
            joined = [(c, d, p, q) for c, d, p, q in parts if x + w <= c < a
                      and 0.18 * h < p < 0.95 * h and 0.18 * h < q < 0.95 * h
                      and abs(d + q - b) < 0.32 * h]
            if (4 <= len(joined) <= 7 and sum(p for _, _, p, _ in joined) > 0.55 * (a - x - w)
                    and any(q < 0.4 * h for _, _, _, q in joined)):
                return x, y, a + u, max(y + h, b + v)
    return None


def _slow(parts, ink, space):
    # Look for two short o shapes after a t and a taller l in the final word.
    for x, y, w, h in parts:
        if not (0.8 * space <= h <= 1.9 * space and 0.34 * h < w < 0.82 * h):
            continue
        # The lower curve of the first o must span both sides of the letter.
        curve = ink[y + h // 2:y + h, x:x + w]
        if not curve[:, :w // 3].any() or not curve[:, -w // 3:].any():
            continue
        second = [(c, d, p, q) for c, d, p, q in parts if 0.65 * h < c - x < 1.45 * h
                  and 0.7 * h < q < 1.3 * h and 0.3 * h < p < 0.8 * h and abs(d - y) < 0.24 * h]
        if len(second) != 1:
            continue
        if not any(0.3 * h < x - a < h and u < 0.45 * h and b < y and 0.5 * h < v < 1.4 * h
                   for a, b, u, v in parts):
            continue
        start = [(a, b, u, v) for a, b, u, v in parts if 3.5 * h < x - a < 7 * h
                 and 1.25 * h < v < 2.25 * h and 0.6 * v < u < 1.4 * v and y - 1.6 * h < b < y]
        stop = [(a, b, u, v) for a, b, u, v in parts if 2.4 * h < a - x < 4.5 * h
                and 1.2 * h < v < 2 * h and 0.6 * v < u < 1.4 * v and abs(y - b) < h]
        if len(start) != 1 or len(stop) != 1:
            continue
        a, b, u, v = start[0]
        c, d, p, q = stop[0]
        letters = [(k, l, r, t) for k, l, r, t in parts if c + p <= k < c + p + 2 * h
                   and abs(l - y) < 0.6 * h and 0.75 * h < t < 1.5 * h]
        if len(letters) != 2:
            continue
        o, last = sorted(letters)
        if o[2] >= o[3] or last[2] < last[3] or last[0] <= o[0] + o[2]:
            continue
        # The final exclamation point can have a very faint vertical stroke.
        end = last[0] + last[2]
        for k, l, r, t in parts:
            if (0.25 * h < k - end < 1.4 * h and r < 0.3 * h and 0.25 * h < t < 0.65 * h
                    and abs(l + t - last[1] - last[3]) < 0.3 * h and
                    any(abs(j - k) < 0.3 * h and z < 0.3 * h and 0.8 * h < l - f < 3 * h
                        for j, f, z, _ in parts)):
                return a, min(b, d), k + r, l + t
    return None


def heading(grey, left, line, space):
    """Check the left side of the heading for pencil strokes outside the usual crop."""
    top = max(0, round(line - 22 * space))
    bottom = round(line - 8 * space)
    if bottom <= top or space < 4:
        return None
    left = max(0, round(left))
    ink = (grey[top:bottom, left:left + round(30 * space)] < 205).astype(np.uint8)
    if not ink.size:
        return None
    # Long vertical shadows can join handwritten letters on a bound score.
    ink &= ~cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((round(3.3 * space), 1), np.uint8))
    parts = [(x, y, w, h) for x, y, w, h, area in cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
             if area > 0.04 * space * space]
    for read, mark, text in [(_quickly, 'quickly', 'Quickly'), (_slow, 'not-too-slow', 'Not too slow!')]:
        box = read(parts, ink, space)
        if box:
            x, y, right, edge = box
            return dict(mark=mark, text=text, x=left + (x + right) / 2, y=top + (y + edge) / 2)
    return None
