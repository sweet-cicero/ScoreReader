"""Place score directions and note markings on the events that carry them."""
from __future__ import annotations

from .dynamics import _end, _staff

DIRECTIONS = {
    'allegro': 'Allegro', 'andante': 'Andante', 'moderato': 'Moderato',
    'adagio': 'Adagio', 'allegretto': 'Allegretto', 'andantino': 'Andantino',
    'largo': 'Largo', 'larghetto': 'Larghetto', 'lento': 'Lento', 'presto': 'Presto',
    'vivace': 'Vivace', 'maestoso': 'Maestoso', 'ritardando': 'ritardando',
    'accelerando': 'accelerando', 'a-tempo': 'a tempo', 'rallentando': 'rallentando',
    'ritenuto': 'ritenuto', 'tempo-primo': 'Tempo primo', 'piu-mosso': 'più mosso',
    'meno-mosso': 'meno mosso', 'dolce': 'dolce', 'espressivo': 'espressivo',
    'cantabile': 'cantabile', 'marcato': 'marcato', 'legato': 'legato',
    'tranquillo': 'tranquillo', 'sostenuto': 'sostenuto',
    'segno': 'Segno', 'coda': 'Coda', 'fine': 'Fine', 'da-capo': 'D.C.', 'dal-segno': 'D.S.', 'repeat': 'Repeat',
    'da-capo-al-fine': 'D.C. al Fine', 'dal-segno-al-fine': 'D.S. al Fine',
    'da-capo-al-coda': 'D.C. al Coda', 'dal-segno-al-coda': 'D.S. al Coda', 'to-coda': 'To Coda',
}
ARTICULATIONS = frozenset({'staccato', 'accent', 'tenuto', 'breath-mark', 'caesura'})
ORNAMENTS = frozenset({'trill-mark', 'mordent', 'inverted-mordent', 'turn', 'inverted-turn'})
ACCIDENTALS = {-2: 'flat-flat', -1: 'flat', 0: 'natural', 1: 'sharp', 2: 'double-sharp'}
NOTE_FIELDS = ('articulations', 'ornaments', 'fermata', 'accidental')


def _target(bars: list[dict], symbol: dict, side: str, space: float) -> tuple[int, dict] | None:
    mark = symbol['mark']
    x = symbol.get('target_x', symbol['x'])
    after = mark in ('breath-mark', 'caesura', 'fine', 'to-coda') or mark.startswith(('da-capo', 'dal-segno'))
    allow_rest = mark in DIRECTIONS or mark in ('fermata', 'caesura', 'breath-mark')
    candidates = []
    for bi, bar in enumerate(bars):
        events = list(bar['notes'])
        if allow_rest:
            events.extend(bar.get('rests', ()))
        for event in events:
            if 'x' not in event or event['length'] <= 0 or (event.get('rest') and not allow_rest):
                continue
            dx = (event['x'] - x) / space
            if mark not in DIRECTIONS and not after and abs(dx) > 2.2:
                continue
            # A pause can follow a long note at the end of a system. Its nearest note can be in the next bar.
            follows = after and dx > 0.45
            voice = int(event.get('voice', 1))
            preferred = 1 if side == 'above' else 2
            rank = (follows, round(abs(dx), 2), voice != preferred, voice, -event.get('midi', 0))
            candidates.append((rank, bi, event))
    if candidates:
        _, bi, event = min(candidates, key=lambda c: c[0])
        return bi, event
    return None


def attach(staves: list[dict], staff_bars: dict[int, list[dict]], symbols: list[dict]) -> list[dict]:
    """Keep the printed location for review and the musical time for export."""
    records = []
    seen = set()
    for symbol in symbols:
        mark = symbol['mark']
        if mark not in DIRECTIONS and mark not in ARTICULATIONS and mark not in ORNAMENTS and mark != 'fermata':
            continue
        owner = _staff(staves, symbol)
        if owner is None:
            continue
        i, side, space = owner
        bars = staff_bars.get(i, [])
        if mark == 'repeat':
            # The instruction and its dynamic level apply after the last voice releases the note.
            end = _end(bars)
            if end is None:
                continue
            bi, onset, voice = end.bar, end.onset, end.voice
        else:
            match = _target(bars, symbol, side, space)
            if match is None:
                continue
            bi, event = match
            onset, voice = event['onset'], int(event.get('voice', 1))
        key = (i, bi, onset, voice, mark)
        if key in seen:
            continue
        seen.add(key)
        record = dict(mark=mark, staff=i, bar=bi, onset=float(onset), voice=voice, placement=side,
                      x=float(symbol['x']), y=float(symbol['y']))
        if mark in DIRECTIONS:
            direction = dict(mark=mark, onset=onset, voice=voice, placement=side)
            if 'box' in symbol:
                record['box'] = list(map(float, symbol['box']))
            if symbol.get('text'):
                direction['text'] = record['text'] = symbol['text']
            bars[bi].setdefault('markings', []).append(direction)
        elif mark == 'fermata':
            event['fermata'] = True
        else:
            field = 'articulations' if mark in ARTICULATIONS else 'ornaments'
            event.setdefault(field, []).append(mark)
        records.append(record)
    return sorted(records, key=lambda m: (m['staff'], m['bar'], m['onset']))


def update_notes(note_pairs: list[tuple[dict, dict]]) -> None:
    """Copy late markings to the JSON notes after the reader has built the parts."""
    for event, note in note_pairs:
        for field in NOTE_FIELDS:
            if field in event:
                note[field] = event[field]
