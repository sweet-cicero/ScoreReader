"""Read a repeated modifier when each handwritten word has a separate OCR box."""
from __future__ import annotations

from .dynamics import WORDS


def extend(words: list[dict], changes: list[dict]) -> None:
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
        # Require both copies of poco. Permit one OCR error in only one copy.
        pair = [w['text'].lower() for w in (first, last)]
        if 'poco' not in pair or any(len(text) != 4 or sum(a != b for a, b in zip(text, 'poco')) > 1 for text in pair):
            continue
        if not 0.7 <= (first['x1'] - first['x0']) / max(1, last['x1'] - last['x0']) <= 1.4:
            continue
        prefix = 'Poco' if first['text'][0].isupper() else 'poco'
        change['text'] = prefix + ' a poco ' + change['text']
        change['box'] = [first['x0'], min(top, *(w['top'] for w in previous)), right,
                         max(bottom, *(w['bottom'] for w in previous))]
