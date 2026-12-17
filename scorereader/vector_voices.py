"""Resolve close attacks and ties in printed voices before timing each column."""


def add_stem(head: dict, direction: str, x: float, end: float, tails: int) -> None:
    """Prefer the correct edge when two stems of the same direction reach the head."""
    old = next((s for s in head['stems'] if s['direction'] == direction), None)
    if old:
        # A sixteenth can touch the preceding stem on one side and its own stem on the other.
        edge = head['x1'] if direction == 'up' else head['x0']
        if (abs(old['x'] - edge) < head['gap'] or abs(x - edge) > 0.2 * head['gap']
                or not tails or head['tails'][direction] != tails):
            return
        head['stems'].remove(old)
    head['stems'].append(dict(direction=direction, x=x, end=end))
    head['tails'][direction] = tails


def _offset_stems(bar: list, gap: float) -> None:
    """Join displaced entries that fill the same time before the next chord."""
    if len(bar) < 4 or len(bar[0]) != 1 or len(bar[1]) != 1:
        return
    lower, upper = bar[0][0], bar[1][0]
    if (lower['voice'] != 2 or upper['voice'] != 1
            or lower.get('stem_x') is None or upper.get('stem_x') is None
            or upper['place'] - lower['place'] not in (0, 1)
            or not 0 < upper['x'] - lower['x'] <= 1.8 * gap):
        return
    beats = {1: upper['length'], 2: lower['length']}
    for column in bar[2:]:
        if any(n.get('rest') for n in column):
            return
        if len(column) > 1:
            if beats[1] == beats[2] and {n['voice'] for n in column} == {1, 2}:
                bar[0].extend(bar.pop(1))
            return
        note = column[0]
        beats[note['voice']] += note['length']


def _attacks(bar: list, gap: float) -> None:
    if len(bar) == 2 and all(len(col) == 1 for col in bar):
        a, b = (col[0] for col in bar)
        # Two singers can have separate whole notes for one syllable.
        if (a['place'] == b['place'] and a['length'] == b['length'] == 4
                and all(e['head'].get('whole') for e in (a, b))
                and b['x'] - a['x'] <= 1.9 * gap and not b['head'].get('lyric')):
            a['voice'], b['voice'] = 1, 2
            bar[0].extend(bar.pop())
    for first, second in zip(bar, bar[1:]):
        if len(first) < 2 or len(second) < 2:
            continue
        # A tied lower note can touch the previous stem during a fast run.
        # Use the matching upper chord at the same horizontal position.
        low = first[-1]
        if (low['voice'] == 2 and low['head'].get('tie_stop') and low['x'] - first[0]['x'] > gap
                and all(e['voice'] == 1 for e in first[:-1])
                and all(e['voice'] == 1 and e['length'] == low['length']
                        and abs(e['x'] - low['x']) < 0.15 * gap for e in second)):
            second.append(first.pop())


def _ties(plan: list) -> None:
    solo = []
    divided = False
    for i, bar in enumerate(plan):
        if not bar:
            continue
        start = bar[0]
        if i and all(e['voice'] == 2 and e['head'].get('tie_stop') for e in start):
            starts = {e['place']: e['voice'] for col in plan[i - 1] for e in col if e['head'].get('tie_start')}
            if (len(start) == 2 and set(starts.values()) == {1, 2}
                    and set(starts) == {e['place'] for e in start}):
                # The two voices can share a stem after a tie across the barline.
                for e in start:
                    e['voice'] = starts[e['place']]
            if (len(start) == 1 and not divided and solo and len(bar) > 1 and len(bar[1]) == 2
                    and solo[-1]['head'].get('tie_start') and solo[-1]['place'] == start[0]['place']
                    and bar[1][0]['head'] is bar[1][1]['head']):
                # The first division of the voices follows the end of the solo phrase.
                for e in solo + start:
                    e['voice'] = 1
        if any(len(col) != 1 or col[0].get('rest') for col in bar):
            divided = True
        if not divided:
            solo.extend(col[0] for col in bar)


def align(plan: list, gap: float) -> None:
    for bar in plan:
        _offset_stems(bar, gap)
        _attacks(bar, gap)
    _ties(plan)
