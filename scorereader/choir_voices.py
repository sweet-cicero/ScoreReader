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


def _solo_ending(bars: list[list[dict]]) -> None:
    """Keep the last bar of one melody in its voice when the line crosses the middle staff line."""
    if len(bars) < 3 or not all(bars) or min(len(bars[-2]), len(bars[-1])) < 2:
        return
    beat_count = None
    for i, bar in enumerate(bars):
        end = 0
        for n in bar:
            if (n.get('rest') or _tied(n) or n.get('slur_start') or n.get('slur_stop')
                    or n['onset'] != end or n['voice'] != (2 if i == len(bars) - 1 else 1)
                    or len(_stems(n)) != 1):
                return
            end += n['length']
        if beat_count is not None and end != beat_count:
            return
        beat_count = end
    # Both bars have downstems. The melody moves by step or by a third across the barline.
    phrase = bars[-2] + bars[-1]
    if any(n.get('place') is None or _stems(n)[0]['direction'] != 'down' for n in phrase):
        return
    if (phrase[0]['place'] <= 0 or phrase[-1]['place'] >= 0
            or any(abs(a['place'] - b['place']) > 2 for a, b in pairwise(phrase))):
        return
    for n in bars[-1]:
        n['voice'] = 1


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


def one_stem(group: list[dict]) -> bool:
    """Check that all noteheads share the same stem and tip."""
    if any(n.get('rest') or len(_stems(n)) != 1 for n in group):
        return False
    stems = [_stems(n)[0] for n in group]
    return (all(s.get('x') is not None and s.get('end') is not None for s in stems)
            and len({(s['x'], s['end'], s['direction']) for s in stems}) == 1)


def _steps_over_tie(previous: list[dict], bar: list[dict]) -> None:
    """Keep two upper steps in the same voice when the lower note is tied."""
    if (len(previous) != 2 or len(bar) != 3 or not one_stem(bar[:2]) or not one_stem(bar[2:])
            or any(n.get('rest') or n.get('place') is None for n in previous + bar)
            or any(n['onset'] != 0 or n['length'] != 4 for n in previous)
            or any(n['length'] != 2 or n['voice'] != 2 for n in bar)
            or [n['onset'] for n in bar] != [0, 0, 2]):
        return
    base, start = sorted(previous, key=lambda n: n['place'])
    bass, middle = sorted(bar[:2], key=lambda n: n['place'])
    last = bar[2]
    if (base['voice'] == 2 and start['voice'] == 1 and base.get('tie_start') and bass.get('tie_stop')
            and base['place'] == bass['place'] and base.get('midi') is not None and base['midi'] == bass.get('midi')
            and not bass.get('tie_start') and not _tied(start) and not _tied(middle) and not _tied(last)
            and middle['place'] - start['place'] == last['place'] - middle['place'] == 1
            and start['place'] - base['place'] > 1):
        middle['voice'] = last['voice'] = 1


def _tied_pair(previous: list[dict], bar: list[dict]) -> None:
    """Keep both ties when two voices share a stem before they separate."""
    if (len(previous) != 2 or {n['voice'] for n in previous} != {1, 2}
            or any(n.get('rest') or _stems(n) or n['onset'] or n['length'] != 4
                   or not (n.get('head') or {}).get('tie_start') for n in previous)):
        return
    chord = [n for n in bar if not n['onset']]
    if (len(chord) != 2 or not one_stem(chord) or len({n['voice'] for n in chord}) != 1
            or len({n['length'] for n in chord}) != 1 or any(n.get('tie_start') or not n['head'].get('tie_stop')
                                                            for n in chord)):
        return
    following = [n for n in bar if n['onset'] == chord[0]['length'] and not n.get('rest')]
    if {n['voice'] for n in following} != {1, 2}:
        return
    starts = {n.get('midi'): n for n in previous}
    if len(starts) != 2 or None in starts or set(starts) != {n.get('midi') for n in chord}:
        return
    for n in chord:
        start = starts[n['midi']]
        start['tie_start'] = True
        n.update(voice=start['voice'], tie_stop=True)


def _pickup_chord(first: list[dict], following: list[dict]) -> None:
    """Keep a single pickup chord in the same voice as the next two chords."""
    if (len(first) < 2 or not one_stem(first) or any(n['voice'] != 2 or n['onset'] or n['length'] != 2
                                                    or _tied(n) for n in first)):
        return
    if (len(following) != 2 * len(first) or any(n['voice'] != 1 or n['length'] != 2 or _tied(n)
                                                for n in following)):
        return
    for onset in (0, 2):
        chord = [n for n in following if n['onset'] == onset]
        if (len(chord) != len(first) or not one_stem(chord)
                or _stems(chord[0])[0]['direction'] != _stems(first[0])[0]['direction']):
            return
    for note in first:
        note['voice'] = 1


def _tied_wholes(previous: list[dict], bar: list[dict]) -> None:
    """Keep a piano chord in one voice if all its ties end on a shared stem."""
    if (len(previous) < 3 or not any(n['voice'] == 2 for n in previous)
            or any(n.get('rest') or _stems(n) or n['onset'] != 0 or n['length'] != 4
                   or not n.get('tie_start') or n.get('tie_stop') or 'midi' not in n for n in previous)):
        return
    target = [n for n in bar if n['onset'] == 0]
    if (len(target) != len(previous) or any(n.get('rest') or len(_stems(n)) != 1
            or not n.get('tie_stop') or n.get('tie_start') or 'midi' not in n for n in target)):
        return
    if (len({n['length'] for n in target}) != 1
            or sorted(n['midi'] for n in previous) != sorted(n['midi'] for n in target)):
        return
    stems = [_stems(n)[0] for n in target]
    if (any(s['direction'] != 'up' or s.get('x') is None or s.get('end') is None for s in stems)
            or any(max(s[k] for s in stems) - min(s[k] for s in stems) > 2 for k in ('x', 'end'))):
        return
    for n in previous + target:
        n['voice'] = 1


def _piano_tie(note: dict, final: bool) -> bool:
    """Protect confirmed ties and ties that continue past the end of the system."""
    head = note.get('head') or {}
    if not final and head.get('tie_out') and not head.get('tie_stop'):
        # The rhythm check can reject an outgoing tie before another measure on this staff.
        return bool(note.get('tie_start') or note.get('tie_stop'))
    return _tied(note)


def _beamed_entry(bar: list[dict]) -> None:
    """Use a second half chord to time an upper line after an opening rest."""
    if not bar or any(n.get('rest') or n.get('x') is None or _tied(n) or len(_stems(n)) != 1 for n in bar):
        return
    lower = [n for n in bar if n['voice'] == 2]
    melody = [n for n in bar if n['voice'] == 1]
    if (not 4 <= len(melody) < 8 or len(lower) + len(melody) != len(bar)
            or any(not _beamed(n) or _stems(n)[0]['direction'] != 'up' for n in melody)
            or any(n['length'] != 2 or _stems(n)[0]['direction'] != 'down' for n in lower)):
        return
    chords = [list(g) for _, g in groupby(lower, key=lambda n: n['onset'])]
    if len(chords) != 2 or any(len(c) < 2 or not one_stem(c) for c in chords):
        return
    first, second = chords[0][0], chords[1][0]
    if (first['onset'] != 0 or melody[0]['onset'] != 2 or second['onset'] <= 2
            or any(a['onset'] + a['length'] != b['onset'] for a, b in pairwise(melody))
            or melody[-1]['onset'] + melody[-1]['length'] != second['onset'] + 2):
        return
    # The fourth note from the end must align with the second chord.
    step = (second['x'] - first['x']) / 4
    anchor = melody[-4]
    if (step <= 0 or anchor['onset'] != second['onset'] or abs(anchor['x'] - second['x']) > 0.35 * step
            or any(abs(n['x'] - first['x'] - i * step) > 0.45 * step
                   for i, n in enumerate(melody[:-4], 8 - len(melody)))):
        return
    shift = second['onset'] - 2
    for note in melody + chords[1]:
        note['onset'] -= shift


def _entry_during_half(bar: list[dict]) -> None:
    """Align a quarter note between the start and the release of a lower half note."""
    if len(bar) < 4 or any(n.get('rest') or n.get('x') is None or _tied(n)
                          or len(_stems(n)) != 1 for n in bar):
        return
    groups = [list(g) for _, g in groupby(bar, key=lambda n: n['onset'])]
    if len(groups) < 3 or len(groups[0]) != 1 or len(groups[1]) != 1:
        return
    low, entry = groups[0][0], groups[1][0]
    if (low['onset'] != 0 or low['length'] != 2 or low['voice'] != 2
            or entry['onset'] != 2 or entry['length'] != 1 or entry['voice'] != 1):
        return
    # Both stems must confirm each subsequent beat. The first two steps have equal printed spacing.
    step = entry['x'] - low['x']
    if step <= 0:
        return
    for i, group in enumerate(groups):
        if any(_stems(n)[0].get('direction') != ('down' if n['voice'] == 2 else 'up') for n in group):
            return
        if i < 2:
            continue
        if (len(group) != 2 or {n['voice'] for n in group} != {1, 2}
                or any(n['length'] != 1 or n['onset'] != i + 1 for n in group)
                or abs(group[0]['x'] - group[1]['x']) > 0.14 * step
                or abs(group[0]['x'] - groups[i - 1][0]['x'] - step) > 0.25 * step):
            return
    for note in bar[1:]:
        note['onset'] -= 1


def _piano_line(bar: list[dict], final: bool) -> None:
    """Keep a single piano rhythm in voice 1 when the stem direction changes."""
    if (not bar or not any(n['voice'] == 2 for n in bar)
            or any(n.get('rest') or n.get('place') is None or n['voice'] not in (1, 2)
                   or _piano_tie(n, final) for n in bar)):
        return
    end = 0
    attacks = 0
    chord = False
    for onset, column in groupby(bar, key=lambda n: n['onset']):
        group = list(column)
        first = group[0]
        if (onset != end or any(n['length'] != first['length'] or n['voice'] != first['voice'] for n in group)
                or any(len(_stems(n)) != 1 for n in group)):
            return
        # Separate heads on a long stem can give slightly different estimates of the tip.
        stems = [_stems(n)[0] for n in group]
        direction = 'down' if first['voice'] == 2 else 'up'
        if (any(s.get('direction') != direction or s.get('x') is None or s.get('end') is None for s in stems)
                or any(max(s[k] for s in stems) - min(s[k] for s in stems) > 2 for k in ('x', 'end'))):
            return
        chord |= len(group) > 1
        attacks += 1
        end += first['length']
    if attacks < 2 or end != 4 or (not chord and any(n['place'] < 0 for n in bar)):
        return
    for n in bar:
        n['voice'] = 1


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
    if not all(one_stem(group) for group in groups[1:]):
        return
    if any(_tied(n) or n.get('slur_start') or n.get('slur_stop') for group in groups[1:] for n in group):
        return
    if any(n.get('tie_start') or (n.get('head') or {}).get('tie_start') or n.get('slur_start') for n in first):
        return
    if any(n.get('tie_stop') for n in first):
        # Keep the opening tie. Check which voice continues after the chord.
        if len(first) < 2 or any(n.get('rest') or len(_stems(n)) != 1 for n in first):
            return
        if not one_stem(first) and not all(n.get('tie_stop') or n.get('slur_stop') for n in first):
            return
        if any(n['voice'] != 2 for n in last):
            return
        if len(last) == 1 and _stems(last[0])[0]['direction'] != 'up':
            # A single step after a tied chord can continue the upper line on a down stem.
            if (len(groups) != 2 or len(first) != 2 or not one_stem(first)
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
        if (len(first) < 2 or not one_stem(first) or len(last) < 2 or _stems(last[0])[0]['direction'] != 'up'
                or any(n['voice'] != 2 or _tied(n) or n.get('slur_stop') for n in first)
                or any(n['voice'] != 1 for group in groups[1:] for n in group)):
            return
        move = first
    for note in move:
        note['voice'] = 1


def ison_melody(bar: list[dict]) -> None:
    """Keep a single melody in voice 1 before an ison joins the final note."""
    if len(bar) < 6 or any(n.get('rest') or _tied(n) for n in bar):
        return
    upper, lower = bar[-2:]
    if (not upper.get('head') or upper['head'] is not lower.get('head')
            or upper['onset'] != lower['onset'] or upper['length'] != lower['length']
            or {upper['voice'], lower['voice']} != {1, 2}):
        return
    line = bar[:-2]
    if line[0]['onset'] or {n['voice'] for n in line} != {1, 2}:
        return
    for note, following in pairwise(bar[:-1]):
        if note['onset'] + note['length'] != following['onset'] or len(_stems(note)) > 1:
            return
    for note in line:
        note['voice'] = 1


def _melody_to_chord(bar: list[dict]) -> None:
    """Keep a single rhythm together when the stems change before a shared chord."""
    groups = [list(g) for _, g in groupby(bar, key=lambda n: n['onset'])]
    if len(groups) < 3 or len(groups[-1]) < 2 or not one_stem(groups[-1]):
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


def _slur_over_held_note(bar):
    """Keep the end of a slur in the moving voice above a held note."""
    if len(bar) < 7 or any(n.get('rest') or _tied(n) or not n.get('head') for n in bar):
        return
    groups = [list(g) for _, g in groupby(bar, key=lambda n: n['onset'])]
    for i, group in enumerate(groups[:-1]):
        if (i < 2 or len(group) != 2 or any(n['voice'] != 2 or n['length'] != 1 for n in group)
                or len(groups[i + 1]) != 2 or {n['voice'] for n in groups[i + 1]} != {1, 2}):
            continue
        low, high = sorted(group, key=lambda n: n['place'])
        if not high.get('slur_stop') or low.get('slur_stop') or high['place'] - low['place'] < 3:
            continue
        for beats in (2, 3):
            if (i < beats or len(groups[i - beats]) != 2
                    or any(len(g) != 1 for g in groups[i - beats + 1:i])):
                continue
            held, first = sorted(groups[i - beats], key=lambda n: n['place'])
            line = [first, *(g[0] for g in groups[i - beats + 1:i])]
            if (held['voice'] != 2 or held['length'] not in (2, beats) or not held['head'].get('hollow')
                    or not first.get('slur_start') or high['onset'] - first['onset'] != beats
                    or any(n['voice'] != 1 or n['length'] != 1 or n['place'] <= held['place'] for n in line)
                    or any(abs(a['place'] - b['place']) > 2 for a, b in pairwise([*line, high]))):
                continue
            if beats == 3 and held['length'] == 2:
                if not held['head'].get('dot_near'):
                    continue
                held['length'] = Fraction(3)
                held['head']['dot'] = True
            high['voice'] = 1
            break


def _held_under_unisons(bar):
    """Time the moving voices over a half note below shared quarter notes."""
    if len(bar) not in (6, 8) or any(n.get('rest') or _tied(n) or not n.get('head') for n in bar):
        return
    upper, lower = ([n for n in bar if n['voice'] == v] for v in (1, 2))
    beats = len(bar) // 2 - 1
    if (len(upper) != beats + 1 or len(lower) != beats + 1 or lower[0]['length'] != beats
            or any(n['length'] != 1 for n in upper + lower[1:])
            or not lower[0]['head'].get('hollow') or bool(lower[0]['head'].get('dot_sure')) != (beats == 3)
            or lower[0].get('midi', 128) >= min(n.get('midi', 0) for n in upper)):
        return
    delayed = [0, *range(beats, 2 * beats)]
    if any([n['onset'] for n in line] != delayed for line in (upper, lower)):
        return
    for i, (a, b) in enumerate(zip(upper, lower)):
        if 0 < i < beats:
            if a['head'] is not b['head'] or a['head'].get('tails') != {'up': 0, 'down': 0}:
                return
        elif a['head'].get('tails') != {'up': 0} or b['head'].get('tails') != {'down': 0}:
            return
    # The downstems between the chords cannot interrupt the held lower voice.
    for i, (a, b) in enumerate(zip(upper, lower)):
        a['onset'] = b['onset'] = Fraction(i)
        if 0 < i < beats:
            b['voice'] = 3


def _divisi(bar):
    """Time each line independently when two half notes on one stem have different lengths."""
    if len(bar) != 5 or any(n.get('rest') or _tied(n) or not (n.get('head') or {}).get('divisi_voice') for n in bar):
        return
    lines = {v: sorted((n for n in bar if n['head']['divisi_voice'] == v), key=lambda n: n['x'])
             for v in (1, 2, 3)}
    if [len(lines[v]) for v in lines] != [1, 2, 2]:
        return
    for voice, line in lines.items():
        onset = Fraction(0)
        for note in line:
            head = note['head']
            length = 4 if voice == 1 else (2 if head['hollow'] else 1)
            if head.get('dot'):
                length *= Fraction(3, 2)
            note.update(voice=voice, onset=onset, length=Fraction(length))
            onset += length
    # Keep a slur on the moving line that contains its end.
    low, middle = lines[2][0], lines[3][0]
    if (low.get('slur_start') and lines[3][1].get('slur_stop')
            and not middle.get('slur_start') and not lines[2][1].get('slur_stop')):
        low['slur_start'] = False
        middle['slur_start'] = True
    bar.sort(key=lambda n: (n['onset'], n['voice']))


def _page_line(bar: list[dict], index: int, incoming: list) -> None:
    """Keep the tied voices when one line moves by step after a page break."""
    if len(bar) < 2 or any(n.get('place') is None or n.get('slur_start') or n.get('slur_stop') for n in bar):
        return
    first, last = bar[:-1], bar[-1]
    if not one_stem(first) or not one_stem([last]) or _tied(last):
        return
    if any(n['onset'] or n['length'] != last['onset'] or not n.get('tie_stop') or n.get('tie_start') for n in first):
        return
    voices = []
    for note in first:
        matches = [t for t in incoming if len(t) == 5 and t[0] == index and t[1] == note['place']
                   and t[3] in (1, 2) and t[4] == note.get('midi')]
        if len(matches) != 1:
            return
        voices.append(matches[0][3])
    steps = [abs(n['place'] - last['place']) for n in first]
    if min(steps) != 1 or steps.count(1) != 1:
        return
    for n, voice in zip(first, voices, strict=True):
        n['voice'] = voice
    last['voice'] = voices[steps.index(1)]


def normalize(bars: list[list[dict]], index: int, width: int, piano_pairs: list[tuple[int, int]],
              incoming: list | None = None) -> None:
    """Separate choral parts and keep solo melodies in voice 1."""
    if width == 1:
        for bar in bars:
            _slur_over_held_note(bar)
    if width == 4 and not piano_pairs:
        _solo_ending(bars)
    if width == 2 and not piano_pairs:
        for bar in bars:
            _divisi(bar)
            _held_under_unisons(bar)
    if width >= 3 and not piano_pairs:
        for bar in bars:
            _melody_to_chord(bar)
    if width < 8:
        return
    for upper, lower in piano_pairs:
        if index in (upper, lower):
            for i, bar in enumerate(bars):
                _beamed_entry(bar)
                _entry_during_half(bar)
                _piano_line(bar, i == len(bars) - 1)
            if incoming and bars:
                _page_line(bars[0], index, incoming)
            if len(bars) >= 2:
                _pickup_chord(bars[0], bars[1])
            for prev, bar in pairwise(bars):
                _tied_pair(prev, bar)
                _tied_wholes(prev, bar)
                _steps_over_tie(prev, bar)
                _chord_voice(prev, bar)
            return
        if lower % width == width - 1 and lower - width < index < upper:
            _solo(bars)
            return
