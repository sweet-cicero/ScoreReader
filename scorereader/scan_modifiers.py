"""Read a repeated modifier when each handwritten word has a separate OCR box."""
from __future__ import annotations

from .dynamics import WORDS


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
