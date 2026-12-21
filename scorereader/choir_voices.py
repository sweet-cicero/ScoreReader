"""Keep a solo melody or a shared piano chord in one voice in large choir systems."""

from fractions import Fraction
from itertools import groupby, pairwise


def _stems(note: dict) -> tuple:
    return tuple((note.get('head') or {}).get('stems', ()))


def _beamed(note: dict) -> bool:
    return note['length'] == Fraction(1, 2) and any(
        m.get('beam') for s in _stems(note) for m in s.get('marks', ())
    )


def _tied(note: dict) -> bool:
    return any(note.get(key) or (note.get('head') or {}).get(key) for key in ('tie_start', 'tie_stop'))


def _solo(bars: list[list[dict]]) -> None:
    """Check for an isolated downstem group within a single beamed melody."""
    changes = []
    for i, bar in enumerate(bars):
        end = 0
        for note in bar:
            if note['voice'] not in (1, 2) or note['onset'] != end or len(_stems(note)) > 1:
                return
            end += note['length']
        if any(n['voice'] == 2 for n in bar):
            changes.append(i)
    if len(changes) != 1:
        return
    i = changes[0]
    bar = bars[i]
    if i == 0 or any(n['voice'] != 2 or n.get('slur_start') or n.get('slur_stop') for n in bar):
        return
    notes = [n for n in bar if not n.get('rest')]
    if (sum(map(_beamed, notes)) < 3
            or any(len(_stems(n)) != 1 or _stems(n)[0]['direction'] != 'down' for n in notes)):
        return
    for n in notes:
        # A tie can continue onto the next page. Keep the tie and the voice of this solo line.
        outgoing = (i == len(bars) - 1 and n is bar[-1] and n.get('tie_start')
                    and n['head'].get('tie_out') and not n.get('tie_stop'))
        if _tied(n) and not outgoing:
            return
    if not any(sum(_beamed(n) for n in other) >= 3
               and any(s['direction'] == 'up' for n in other for s in _stems(n))
               for other in bars[max(0, i - 1):i + 2] if other is not bar):
        return
    for n in bar:
        n['voice'] = 1


def _one_stem(group: list[dict]) -> bool:
    if any(n.get('rest') or len(_stems(n)) != 1 for n in group):
        return False
    stems = [_stems(n)[0] for n in group]
    return (all(s.get('x') is not None and s.get('end') is not None for s in stems)
            and len({(s['x'], s['end'], s['direction']) for s in stems}) == 1)


def _chord_voice(previous: list[dict], bar: list[dict]) -> None:
    """Check for a single piano line after a rest or the end of a tie."""
    groups = [list(g) for _, g in groupby(bar, key=lambda n: n['onset'])]
    if len(groups) < 2 or groups[0][0]['onset'] != 0:
        return
    if any(len({n['length'] for n in group}) != 1 for group in groups):
        return
    if any(a[0]['onset'] + a[0]['length'] != b[0]['onset'] for a, b in pairwise(groups)):
        return
    first, last = groups[0], groups[-1]
    # A shared stem has one rhythm. Separate rests or overlapping stems can indicate two voices.
    if not all(_one_stem(group) for group in groups[1:]):
        return
    if any(_tied(n) or n.get('slur_start') or n.get('slur_stop') for group in groups[1:] for n in group):
        return
    if any(n.get('tie_start') or (n.get('head') or {}).get('tie_start') or n.get('slur_start') for n in first):
        return
    if any(n.get('tie_stop') for n in first):
        # Keep the opening tie. Check which voice continues after the chord.
        if len(first) < 2 or any(n.get('rest') or len(_stems(n)) != 1 for n in first):
            return
        if not _one_stem(first) and not all(n.get('tie_stop') or n.get('slur_stop') for n in first):
            return
        if any(n['voice'] != 2 for n in last):
            return
        if len(last) == 1 and _stems(last[0])[0]['direction'] != 'up':
            # A single step after a tied chord can continue the upper line on a down stem.
            if (len(groups) != 2 or len(first) != 2 or not _one_stem(first)
                    or not all(n.get('tie_stop') for n in first) or any(n.get('place') is None for n in bar)):
                return
            high, low = sorted(first, key=lambda n: n['place'], reverse=True)
            pitch = last[0]['place']
            if (high['voice'] != 1 or low['voice'] != 2 or abs(pitch - high['place']) != 1
                    or pitch - low['place'] <= 1):
                return
        move = last
    elif len(first) == 1 and first[0].get('rest'):
        if (len(previous) != 1 or not previous[0].get('rest') or previous[0]['voice'] != 1
                or len(groups) != 2 or len(last) < 2 or any(n['voice'] != 2 for n in bar)
                or last[0]['onset'] + last[0]['length'] != previous[0]['length']):
            return
        move = bar
    else:
        # The opening downstem chord leads into upstem chords without a second rhythm.
        if (len(first) < 2 or not _one_stem(first) or len(last) < 2 or _stems(last[0])[0]['direction'] != 'up'
                or any(n['voice'] != 2 or _tied(n) or n.get('slur_stop') for n in first)
                or any(n['voice'] != 1 for group in groups[1:] for n in group)):
            return
        move = first
    for note in move:
        note['voice'] = 1


def _melody_to_chord(bar: list[dict]) -> None:
    """Keep a single rhythm together when the stems change before a shared chord."""
    groups = [list(g) for _, g in groupby(bar, key=lambda n: n['onset'])]
    if len(groups) < 3 or len(groups[-1]) < 2 or not _one_stem(groups[-1]):
        return
    if any(n['voice'] != 1 for n in groups[-1]) or any(len(g) != 1 for g in groups[:-1]):
        return
    end = 0
    for group in groups:
        note = group[0]
        if note['onset'] != end or any(n['length'] != note['length'] for n in group):
            return
        if any(n.get('rest') or _tied(n) or len(_stems(n)) > 1 for n in group):
            return
        end += note['length']
    # An undetected stem can split a sequence of downward stems into two voices.
    if any(a[0]['voice'] == c[0]['voice'] == 2 and b[0]['voice'] == 1 and not _stems(b[0])
           for a, b, c in zip(groups, groups[1:], groups[2:])):
        for note in bar:
            note['voice'] = 1


def normalize(bars: list[list[dict]], index: int, width: int, piano_pairs: list[tuple[int, int]]) -> None:
    """Keep solo lines in voice 1 in large choir systems with a piano reduction."""
    if width >= 3 and not piano_pairs:
        for bar in bars:
            _melody_to_chord(bar)
    if width < 8:
        return
    for upper, lower in piano_pairs:
        if index in (upper, lower):
            for prev, bar in pairwise(bars):
                _chord_voice(prev, bar)
            return
        if lower % width == width - 1 and lower - width < index < upper:
            _solo(bars)
            return
