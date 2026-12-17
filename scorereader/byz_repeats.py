"""Read repeat instructions below Byzantine neume rows."""
from __future__ import annotations

from . import expression


def annotations(page) -> list[dict]:
    """Read visible FreeText instructions that the PDF text layer omits."""
    words = []
    for item in page.annots:
        data = item.get('data', {})
        if getattr(data.get('Subtype'), 'name', '') != 'FreeText':
            continue
        # The PDF flags 1, 2 and 32 hide the annotation from the screen.
        if int(data.get('F') or 0) & (1 | 2 | 32):
            continue
        text = item.get('contents')
        if isinstance(text, str) and expression.normalize(text) == 'repeat':
            words.append(dict(text=text, x0=item['x0'], x1=item['x1'], top=item['top'], bottom=item['bottom']))
    return words


def read(words: list[dict], rows: list[dict], events: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove repeat instructions from the lyrics and identify the preceding melody row."""
    repeats = []
    seen = set()
    for word in words:
        if expression._key(word['text']).split(' ')[0] not in expression._REPEAT_STARTS:
            continue
        height = word['bottom'] - word['top']
        line = sorted((w for w in words if abs(w['bottom'] - word['bottom']) <= 0.32 * height),
                      key=lambda w: w['x0'])
        start = line.index(word)
        phrase = expression._phrase(line, start)
        if not phrase or phrase[1] != 'repeat':
            continue
        end, _, text = phrase
        if start and line[start - 1]['text'] == '(' and text.endswith(')'):
            start -= 1
            text = '(' + text
        if expression._in_lyrics(line, start, end, 'repeat', height):
            continue
        x0, x1 = line[start]['x0'], line[end - 1]['x1']
        top = min(w['top'] for w in line[start:end])
        bottom = max(w['bottom'] for w in line[start:end])
        y = (top + bottom) / 2
        # Some instructions follow a block of verses. A mode signature can occupy a row without notes.
        row = max((e['row'] for e in events if rows[e['row']]['y'] <= y), default=None)
        if row is None or (row, text) in seen:
            continue
        seen.add((row, text))
        repeats.append(dict(mark='repeat', text=text, staff=row, placement='below',
                            x=(x0 + x1) / 2, y=y, box=[x0, top, x1, bottom]))
    return expression.without_markings(words, repeats), repeats


def attach(parts: list, notes: list[dict], repeats: list[dict]) -> list[dict]:
    """Place each instruction after the last melody note on its row."""
    if not parts or not repeats:
        return []
    # A measure can contain several rows. Read exact durations from the melody part.
    melody = (n for bar in parts[0] for n in bar['notes'])
    printed = (n for n in notes if not n.get('ison'))
    ends = {note['staff']: (note['bar'], event) for note, event in zip(printed, melody)}
    records = []
    for mark in repeats:
        bar, event = ends[mark['staff']]
        onset = event['onset'] + event['length']
        direction = dict(mark='repeat', text=mark['text'], placement='below', onset=onset, voice=1)
        parts[0][bar].setdefault('markings', []).append(direction)
        records.append(dict(mark, bar=bar, onset=float(onset), voice=1))
    return records
