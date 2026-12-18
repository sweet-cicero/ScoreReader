"""Read a repeated modifier when each handwritten word has a separate OCR box."""
from __future__ import annotations

import re

from .dynamics import HAIRPINS, WORDS, _staff


def _poco(ink, word: dict) -> bool:
    """Check the descender on the p, the two closed o shapes and the open c."""
    import cv2

    text = word['text'].lower()
    if ink is None or len(text) != 4 or not text.startswith('po'):
        return False
    sample = ink[round(word['top']):round(word['bottom']), max(0, round(word['x0'])):round(word['x1'])]
    if not sample.size:
        return False
    outlines, tree = cv2.findContours(sample, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return False
    height = sample.shape[0]
    letters = sorted((*cv2.boundingRect(shape), node[2] >= 0)
                     for shape, node in zip(outlines, tree[0])
                     if node[3] < 0 and cv2.contourArea(shape) > 0.05 * height ** 2)
    if len(letters) != 4 or [closed for *_, closed in letters[1:]] != [True, False, True]:
        return False
    _, y, _, h, _ = letters[0]
    return all(0.4 * h <= body <= 0.85 * h and top + body < y + 0.85 * h
               for _, top, _, body, _ in letters[1:])


def extend(words: list[dict], changes: list[dict], ink=None) -> None:
    """Keep the position of the dynamic and extend the box over its modifier."""
    for change in changes:
        if change['mark'] not in WORDS or 'box' not in change:
            continue
        left, top, right, bottom = change['box']
        height = bottom - top
        if height <= 0 or ' ' in change.get('text', ''):
            continue
        # A handwriting baseline can slope. Both letters p extend below the other letters.
        previous = sorted((w for w in words if w['x1'] <= left and w['x0'] >= left - 16 * height
                           and abs(w['top'] - top) <= 0.8 * height
                           and 0.5 * height <= w['bottom'] - w['top'] <= 1.7 * height),
                          key=lambda w: w['x0'])[-3:]
        if len(previous) != 3:
            continue
        first, link, last = previous
        if (link['text'].lower() != 'a' or left - last['x1'] > 2.2 * height
                or max(link['x0'] - first['x1'], last['x0'] - link['x1']) > 1.8 * height):
            continue
        # If both copies have OCR errors, require the letter shapes in both boxes.
        pair = [w['text'].lower() for w in (first, last)]
        if not 0.7 <= (first['x1'] - first['x0']) / max(1, last['x1'] - last['x0']) <= 1.4:
            continue
        clear = 'poco' in pair and all(len(text) == 4 and sum(a != b for a, b in zip(text, 'poco')) <= 1
                                       for text in pair)
        if not clear and not (_poco(ink, first) and _poco(ink, last)):
            continue
        prefix = 'Poco' if first['text'][0].isupper() else 'poco'
        change['text'] = prefix + ' a poco ' + change['text']
        change['box'] = [first['x0'], min(top, *(w['top'] for w in previous)), right,
                         max(bottom, *(w['bottom'] for w in previous))]


def _sample(ink, edge, y, space):
    """Use the same scale for words at the right ends of parallel hairpins."""
    import cv2
    import numpy as np

    scale = space / 14
    transform = np.float32([[scale, 0, edge - space], [0, scale, y - 2 * space]])
    return cv2.warpAffine(ink, transform, (119, 58), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def hairpin_words(words: list[dict], marks: list[dict], staves: list[dict], ink=None) -> None:
    """Read an isolated poco beside a hairpin. Check damaged copies against the other voices."""
    candidates = [w for w in words if re.search(r'(?<![a-z])poco$', w['text'], re.I)]
    if not candidates:
        return
    clear, uncertain = [], []
    for mark in marks:
        if mark['mark'] not in HAIRPINS or 'x2' not in mark:
            continue
        owner = _staff(staves, mark)
        if not owner:
            continue
        i, side, space = owner
        x, y = mark['x2'], mark['y']
        # OCR can include both arms in the word box. Use its right edge.
        word = next((w for w in candidates if mark['x'] - space <= w['x0'] < x + 1.6 * space
                     and 2 * space < w['x1'] - x < 8 * space
                     and abs((w['top'] + w['bottom']) / 2 - y) < 1.2 * space), None)
        if word:
            # A nearby change such as "poco rit." has its own modifier.
            if any(0 <= w['x0'] - word['x1'] < 1.8 * space and abs(w['top'] - word['top']) < space
                   and re.search('[a-z]', w['text'], re.I) for w in words):
                continue
            mark['modifier'] = word['text'][-4:]
        if ink is None or staves[i].get('system') is None:
            continue
        group = (staves[i]['system'], side, mark['mark'])
        (clear if word else uncertain).append((group, mark, space, i))

    if len(clear) < 2:
        return
    import cv2

    for group, mark, space, i in uncertain:
        x = mark['x2']
        sample = _sample(ink, x, mark['y'], space)
        matches = set()
        for other, known, gap, j in clear:
            if other != group or i == j or j in matches or abs(known['x2'] - x) > 3 * space:
                continue
            # Compare the letters only. Exclude the wedge arms and the staff lines.
            example = _sample(ink, known['x2'], known['y'], gap)[13:45, 17:82]
            if example.std() and cv2.matchTemplate(sample, example, cv2.TM_CCOEFF_NORMED).max() >= 0.76:
                matches.add(j)
                if len(matches) == 2:
                    mark['modifier'] = known['modifier']
                    break
