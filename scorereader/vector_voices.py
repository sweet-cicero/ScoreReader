"""Resolve close attacks and ties in printed voices before timing each column."""

from fractions import Fraction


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


def _offset_wholes(bar: list, gap: float) -> None:
    """Check a displaced whole note against the rhythm of the other voice."""
    if len(bar) < 3:
        return
    if (len(bar[-3]) == 2 and len(bar[-2]) == len(bar[-1]) == 1
            and not any(n.get('rest') for n in bar[-3]) and {n['voice'] for n in bar[-3]} == {1, 2}):
        upper, lower = bar[-2][0], bar[-1][0]
        if (all(not n.get('rest') and n.get('stem_x') is None and n['length'] == 4 and n['head'].get('whole')
                for n in (upper, lower)) and lower['head'].get('sign') is not None
                and not lower['head'].get('lyric') and upper['place'] - lower['place'] == 2
                and .9 * gap < lower['x'] - upper['x'] < 1.35 * gap):
            upper['voice'], lower['voice'] = 1, 2
            bar[-2].extend(bar.pop())
    if len(bar) != 4 or any(len(column) != 1 or column[0].get('rest') for column in bar):
        return
    upper, lower, third, last = (column[0] for column in bar)
    if (upper['length'] == 2 and lower['length'] == 4 and lower['head'].get('whole')
            and not lower['head'].get('lyric') and lower.get('stem_x') is None
            and .9 * gap < lower['x'] - upper['x'] < 1.35 * gap and third['length'] == last['length'] == 1
            and all(n['voice'] == 1 and n.get('stem_x') is not None and n['stem_x'] > n['x']
                    and n['place'] - lower['place'] >= 5 for n in (upper, third, last))):
        lower['voice'] = 2
        bar[0].extend(bar.pop(1))


def _crossing_stems(bar: list, gap: float) -> None:
    """Restore the two upper quarters when their first pitch crosses a lower half note."""
    if len(bar) < 3 or [len(col) for col in bar[:3]] != [2, 1, 2]:
        return
    if any(n.get('rest') for col in bar[:3] for n in col) or {n['voice'] for n in bar[2]} != {1, 2}:
        return
    first, held = bar[0]
    second = bar[1][0]
    if (first['length'] == second['length'] == 1 and held['length'] == 2
            and held['place'] - first['place'] == 1 and second['place'] - held['place'] >= 3
            and all(n.get('stem_x') is not None for n in (first, held, second))
            and first['x'] < first['stem_x'] and held['stem_x'] < held['x'] and second['x'] < second['stem_x']
            and gap < held['x'] - first['x'] < 1.4 * gap and abs(first['stem_x'] - held['stem_x']) < .1 * gap):
        first['voice'], held['voice'], second['voice'] = 1, 2, 1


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


def _dotted_unison(bar: list, gap: float) -> None:
    """Join outward stems when the moving notes confirm a sustained unison."""
    for i in reversed(range(len(bar) - 3)):
        if len(bar[i]) != 1 or len(bar[i + 1]) != 1:
            continue
        low, high = bar[i][0], bar[i + 1][0]
        if (low.get('stem_x') is None or high.get('stem_x') is None or low.get('rest') or high.get('rest')
                or high['voice'] != 1 or low['place'] != high['place'] or low['length'] != 1
                or high['length'] not in (Fraction(3, 2), 3) or not gap < high['x'] - low['x'] < 1.45 * gap
                or not low['stem_x'] < low['x'] < high['x'] < high['stem_x']
                or low['head'].get('lyric') and high['head'].get('lyric')):
            continue
        if i and (len(bar[i - 1]) != 2 or {n['voice'] for n in bar[i - 1]} != {1, 2}
                  or bar[i - 1][0]['length'] != bar[i - 1][1]['length']):
            continue
        ends = {1: high['length'], 2: low['length']}
        for column in bar[i + 2:]:
            if len(column) != 1 or column[0].get('rest') or column[0].get('stem_x') is None:
                break
            n = column[0]
            voice = n['voice']
            if voice not in ends or ends[voice] >= ends[3 - voice]:
                break
            ends[voice] += n['length']
            if ends[1] == ends[2]:
                low['voice'] = 2
                bar[i].extend(bar.pop(i + 1))
                break


def _staggered_entries(bar: list, gap: float) -> None:
    """Join two voices when a sign or dot separates their first notes."""
    for i in reversed(range(len(bar) - 1)):
        if i:
            before = bar[i - 1]
            if (len(before) != 2 or {n['voice'] for n in before} != {1, 2}
                    or before[0]['length'] != before[1]['length']):
                continue
        if len(bar[i]) != 1 or len(bar[i + 1]) != 1:
            continue
        high, low = bar[i][0], bar[i + 1][0]
        if (high['voice'] != 1 or low['voice'] != 2 or high.get('stem_x') is None or low.get('stem_x') is None
                or high['place'] - low['place'] not in (0, 1)
                or not 1.35 * gap < low['x'] - high['x'] < 2.75 * gap
                or not high['x'] < high['stem_x'] < low['stem_x'] < low['x']
                or not (low['head'].get('sign') is not None or high['length'] != low['length'])
                or low['head'].get('lyric') or low['head'].get('lyrics_all')):
            continue
        # Each following note must enter in the voice that finishes first.
        free = {1: high['length'], 2: low['length']}
        end = i + 2
        while end < len(bar) and len(bar[end]) == 1:
            n = bar[end][0]
            voice = n['voice']
            if n.get('rest') or n.get('stem_x') is None or voice not in free or free[voice] >= free[3 - voice]:
                break
            free[voice] += n['length']
            end += 1
        if free[1] != free[2]:
            continue
        if end == len(bar):
            if end - i < 4:
                continue
        elif len(bar[end]) != 2 or {n['voice'] for n in bar[end]} != {1, 2}:
            continue
        bar[i].extend(bar.pop(i + 1))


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


def _paired_beats(bar: list, gap: float) -> None:
    """Align displaced quarters and matching triplets between two shared attacks."""
    def paired(col):
        return (len(col) == 2 and {n['voice'] for n in col} == {1, 2}
                and abs(col[0]['x'] - col[1]['x']) < .15 * gap
                and col[0]['length'] == col[1]['length'] and not any(n.get('rest') for n in col))

    for i in range(len(bar) - 3, 0, -1):
        before, left, right, after = bar[i - 1:i + 3]
        if (len(left) != 1 or len(right) not in (1, 2) or not paired(before) or not paired(after)
                or any(n.get('rest') or n.get('stem_x') is None for n in left + right)):
            continue
        high = left[0]
        low = max(right, key=lambda n: n['voice'])
        if (high['voice'] != 1 or low['voice'] != 2 or low['length'] != 1 or low['head'].get('lyric')
                or high['place'] - low['place'] != 1 or not high['x'] < high['stem_x'] < low['stem_x'] < low['x']
                or not 2.8 * gap < low['x'] - high['x'] < 4 * gap):
            continue
        # The lower quarter of a second can sit closer to the following chord.
        if (len(right) == 1 and high['length'] == after[0]['length'] == 1 and before[0]['length'] == Fraction(1, 2)
                and gap < after[0]['x'] - low['x'] < 2.5 * gap):
            left.extend(bar.pop(i + 1))
        elif len(right) == 2 and before[0]['length'] == 1 and before[0]['place'] == before[1]['place'] == low['place']:
            # The repeated lower pitch lasts through both upper eighths.
            second = min(right, key=lambda n: n['voice'])
            if (second['voice'] == 1 and second['length'] == high['length'] == Fraction(1, 2)
                    and second['place'] == high['place'] + 1 and second['x'] < low['stem_x'] < second['stem_x']
                    and second['stem_x'] < low['x'] and after[0]['length'] >= 2):
                right.remove(low)
                left.append(low)

    # One printed three can apply to two parallel groups of beamed eighths.
    for i in range(1, len(bar) - 3):
        if not any(n['length'] == Fraction(1, 3) for n in bar[i]):
            continue
        group = bar[i:i + 3]
        if (not paired(bar[i - 1]) or not paired(bar[i + 3])
                or any(len(col) != 2 or abs(col[0]['x'] - col[1]['x']) >= .15 * gap
                       or {n['voice'] for n in col} != {1, 2} for col in group)):
            continue
        if any(n.get('rest') or n.get('stem_x') is None for col in group for n in col):
            continue
        pairs = [sorted(col, key=lambda n: n['length']) for col in group]
        if all(a['voice'] == pairs[0][0]['voice'] and a['length'] == Fraction(1, 3)
               and b['length'] == Fraction(1, 2) and a['head'].get('triplet')
               and (a['stem_x'] - a['x']) * (b['stem_x'] - b['x']) < 0 for a, b in pairs):
            for a, b in pairs:
                b['length'] = a['length']


def _after_dotted_quarter(bar: list, gap: float) -> None:
    """Keep the upper eighth after the lower quarter when their stems touch."""
    for i in range(len(bar) - 2, 0, -1):
        before, pair, after = bar[i - 1:i + 2]
        if any(len(col) != 2 or {n['voice'] for n in col} != {1, 2} for col in (before, pair, after)):
            continue
        if any(n.get('rest') for n in before + pair + after):
            continue
        high, low = sorted(pair, key=lambda n: n['voice'])
        if (sorted((n['voice'], n['length']) for n in before) == [(1, Fraction(3, 2)), (2, 1)]
                and high['length'] == Fraction(1, 2) and low['length'] == 1 and high['place'] - low['place'] >= 3
                and high.get('stem_x') is not None and low.get('stem_x') is not None
                and high['x'] < high['stem_x'] and low['stem_x'] < low['x']
                and gap < low['x'] - high['x'] < 1.4 * gap and abs(high['stem_x'] - low['stem_x']) < .3 * gap
                and min(n['x'] for n in after) - low['x'] > 2 * gap):
            bar[i:i + 1] = [[low], [high]]


def _after_held_note(bar: list, gap: float) -> None:
    """Align the lower voice with the first upper note after a held pitch ends."""
    for i in range(1, len(bar) - 1):
        if len(bar[i - 1]) != 2 or len(bar[i]) != 2:
            continue
        upper, lower = sorted(bar[i - 1], key=lambda e: e['voice'])
        if (upper['voice'] != 1 or lower['voice'] != 2 or abs(upper['x'] - lower['x']) > 0.15 * gap
                or lower['length'] != upper['length'] + bar[i][0]['length']):
            continue
        # A sequence of close stems can put several lower notes one column too early.
        j = i
        while j + 1 < len(bar) and len(bar[j]) == 2 and bar[j + 1]:
            moving, low = bar[j]
            next_high = bar[j + 1][0]
            if (moving['voice'] != 1 or low['voice'] != 2 or next_high['voice'] != 1
                    or low['x'] - moving['x'] < 1.4 * gap or abs(low['x'] - next_high['x']) > 0.15 * gap
                    or low['length'] != next_high['length'] or low['place'] >= next_high['place']
                    or any(e.get('rest') for e in (upper, lower, moving, low, next_high))):
                break
            j += 1
        if len(bar[j]) == 1:
            for k in range(j, i, -1):
                bar[k].append(bar[k - 1].pop())


def _cue_line(bar: list, gap: float) -> None:
    """Keep a small upper line in time with a sustained note and a lower part."""
    def cue(n):
        return (n['voice'] == 1 and n.get('stem_x') is not None and n['stem_x'] > n['x']
                and 2.4 * gap < n['head'].get('small', 0) < 3.2 * gap and n['length'] in (1, 2))

    for i in range(len(bar) - 2, -1, -1):
        first = bar[i]
        if len(first) not in (2, 3) or any(n.get('rest') for n in first):
            continue
        full = [n for n in first if n['head'].get('small', 0) > 3.45 * gap]
        if len(full) != 2 or {n['voice'] for n in full} != {1, 2}:
            continue
        held, lower = sorted(full, key=lambda n: n['voice'])
        if held['length'] not in (2, 4) or held['length'] < lower['length']:
            continue
        separate = len(first) == 2
        if separate and len(bar[i + 1]) != 1:
            continue
        cues = [n for n in (bar[i + 1] if separate else first) if not n.get('rest') and cue(n)]
        if len(cues) != 1 or abs(cues[0]['x'] - held['x']) > 1.3 * gap:
            continue
        upper_time, lower_time = cues[0]['length'], lower['length']
        for column in bar[i + 1 + int(separate):]:
            if min(upper_time, lower_time) >= held['length'] or any(n.get('rest') for n in column):
                break
            small = [n for n in column if cue(n)]
            bass = [n for n in column if n['voice'] == 2]
            if (len(column) != len(small) + len(bass) or len(small) > 1 or len(bass) > 1
                    or bool(small) != (upper_time <= lower_time) or bool(bass) != (lower_time <= upper_time)):
                break
            if small:
                upper_time += small[0]['length']
                cues.extend(small)
            if bass:
                lower_time += bass[0]['length']
        if len(cues) > 1 and upper_time == lower_time == held['length']:
            for n in cues:
                n['voice'] = 3
            if separate:
                first.extend(bar.pop(i + 1))


def _repeated_inner_note(bar: list, gap: float) -> None:
    """Follow the middle note through two chords when only the outside notes have stems."""
    for i in range(len(bar) - 3, -1, -1):
        pair, single, last = bar[i:i + 3]
        if len(pair) != 2 or len(single) != 1 or len(last) != 3:
            continue
        if any(n.get('rest') or n['length'] != 1 for n in pair + single + last):
            continue
        low, middle = sorted(pair, key=lambda n: n['place'])
        high = single[0]
        bottom, repeated, top = sorted(last, key=lambda n: n['place'])
        if (not low['place'] < middle['place'] < high['place'] or middle['place'] != repeated['place']
                or top['place'] != repeated['place'] + 1 or repeated['place'] <= bottom['place'] + 1
                or middle.get('stem_x') is not None or repeated.get('stem_x') is not None
                or max(abs(n['x'] - high['x']) for n in pair) > .1 * gap or top['x'] - high['x'] < 3 * gap):
            continue
        if (all(n.get('stem_x') is not None and .35 * gap < (n['stem_x'] - n['x']) * side < .75 * gap
                for n, side in ((high, 1), (low, -1), (top, 1), (bottom, -1)))
                and abs((top['x'] + repeated['x']) / 2 - top['stem_x']) < .1 * gap):
            middle['voice'] = repeated['voice'] = 1
            pair.extend(bar.pop(i + 1))


def _close_chords(bar: list, gap: float) -> None:
    """Separate close eighths from adjacent heads in a chord."""
    for i in range(len(bar) - 3, -1, -1):
        first, second, last = bar[i:i + 3]
        if len(first) != 2 or len(second) != 1 or any(e.get('rest') for e in first + second + last):
            continue
        # A pair on a shared upward stem can surround a displaced note on a downward stem.
        if all(n['voice'] == 1 for n in first) and second[0]['voice'] == 2:
            low, high = sorted(first, key=lambda n: n['place'])
            middle = second[0]
            if (low['place'] < middle['place'] < high['place'] and low['length'] == high['length'] == middle['length']
                    and low.get('stem_x') is not None and low['stem_x'] == high.get('stem_x')
                    and middle.get('stem_x') is not None and high['x'] < high['stem_x'] < middle['stem_x'] < middle['x']
                    and abs(high['x'] - low['x']) < .1 * gap and 1.35 * gap < middle['x'] - high['x'] < 2.1 * gap
                    and not middle['head'].get('lyric') and {n['voice'] for n in last} == {1, 2}
                    and min(n['x'] for n in last) - middle['x'] > 2.5 * gap):
                first.extend(bar.pop(i + 1))
            continue
        # A lower second uses one stem between its two heads. The upper pitch has its own stem.
        if all(n['voice'] == 2 for n in first) and second[0]['voice'] == 1:
            left, right = sorted(first, key=lambda n: n['x'])
            top = second[0]
            if (left.get('stem_x') is not None and left['stem_x'] == right.get('stem_x')
                    and left['x'] < left['stem_x'] < right['x'] and right['place'] - left['place'] == 1
                    and .9 * gap < right['x'] - left['x'] < 1.4 * gap
                    and top.get('stem_x') is not None and top['stem_x'] > top['x']
                    and abs(top['x'] - right['x']) < .12 * gap and top['place'] > right['place']
                    and top['length'] == left['length'] == right['length'] and top['length'] in (1, 2)
                    and {n['voice'] for n in last} == {1, 2}):
                first.extend(bar.pop(i + 1))
            continue
        high, low = sorted(first, key=lambda e: e['voice'])
        other = second[0]
        # A second can displace the inner part that spans both attacks of the lower voice.
        if (high['voice'] == other['voice'] == 1 and low['voice'] == 2
                and high['place'] > other['place'] > low['place']
                and min(high['place'] - other['place'], other['place'] - low['place']) == 1
                and abs(high['x'] - low['x']) < .14 * gap and .95 * gap < other['x'] - high['x'] < 1.35 * gap
                and all(e.get('stem_x') is not None and .35 * gap < (e['stem_x'] - e['x']) * side < .8 * gap
                        for e, side in [(high, 1), (low, -1), (other, 1)])
                and other['length'] in (1, 2) and other['length'] == 2 * low['length']
                and high['length'] in (low['length'], other['length'])
                and sorted(e['voice'] for e in last) == ([2] if high['length'] == other['length'] else [1, 2])
                and all(e['length'] == low['length'] for e in last)):
            if high['length'] != other['length']:
                other['voice'] = 3
            first.extend(bar.pop(i + 1))
            continue
        if (high['voice'] != 1 or low['voice'] != 2 or other['voice'] != 1
                or not 0.9 * gap < low['x'] - high['x'] < 2 * gap
                or abs(other['x'] - low['x']) > 0.15 * gap
                or high['length'] != Fraction(1, 2)):
            continue
        if (other['length'] == low['length'] == high['length']
                and high['place'] == other['place'] + 1 and other['place'] > low['place']
                and {n['voice'] for n in last} == {1, 2}
                and all(n['length'] == high['length'] for n in last)):
            # The two upper notes form a second. They share the first beat of the beam.
            first.extend(bar.pop(i + 1))
        elif (low['length'] == 1 and other['length'] == Fraction(3, 4)
              and len(last) == 1 and last[0]['voice'] == 1 and last[0]['length'] == Fraction(1, 4)):
            # The lower quarter starts with the dotted eighth and spans the sixteenth.
            first.remove(low)
            second.append(low)


def _whole_duration(bar: list, gap: float) -> None:
    """Check the lower voice against a dotted whole before the next shared attack."""
    for i, column in enumerate(bar):
        if len(column) < 2 or any(n.get('rest') for n in column):
            continue
        upper = [n for n in column if n['voice'] == 1]
        lower = [n for n in column if n['voice'] == 2]
        if len(upper) != 1 or not lower or upper[0]['length'] != 6 or not upper[0]['head'].get('whole'):
            continue
        held = upper[0]
        elapsed = min(n['length'] for n in lower)
        for following in bar[i + 1:]:
            if any(n.get('rest') for n in following):
                break
            voices = {n['voice'] for n in following}
            if voices == {1, 2}:
                # A dot between the two staff lines can belong to the lower chord alone.
                high = max(lower, key=lambda n: n['place'])
                if (elapsed == 4 and held['place'] - high['place'] == 2 and held['place'] % 2 == 0
                        and high['head'].get('dot') and abs(held['x'] - high['x']) < 0.2 * gap):
                    held['length'] = Fraction(4)
                    held['head'].pop('dot', None)
                break
            if voices != {2}:
                # A stemless whole under a sustained upper voice completes the lower phrase.
                note = following[0]
                if (len(following) == 1 and elapsed == 2 and note['length'] == 4
                        and note['head'].get('whole') and note['place'] < held['place']):
                    note['voice'] = 2
                break
            elapsed += min(n['length'] for n in following)


def _whole_octaves(bar: list) -> None:
    """Keep two lower whole notes on the same pitches as the neighboring octaves."""
    for left, held, right in zip(bar, bar[1:], bar[2:]):
        if (len(held) != 3 or len(left) != 3 or len(right) != 3 or any(n.get('rest') for n in left + held + right)
                or not all(n['length'] == 4 and n['head'].get('whole') for n in held)):
            continue
        low, middle, high = sorted(held, key=lambda n: n['place'])
        if low['voice'] != 2 or high['voice'] != 1 or middle['place'] - low['place'] != 7:
            continue
        for notes in (left, right):
            pair = sorted((n for n in notes if n['voice'] == 2), key=lambda n: n['place'])
            if ([n['place'] for n in pair] != [low['place'], middle['place']]
                    or pair[0].get('stem_x') is None or pair[0]['stem_x'] != pair[1].get('stem_x')
                    or pair[0]['stem_x'] >= pair[0]['x']):
                break
        else:
            middle['voice'] = 2


def _lower_whole(bar: list) -> None:
    """Keep the whole note in the lower part when an upper half note ends with it."""
    for first, second, third, last in zip(bar, bar[1:], bar[2:], bar[3:]):
        if (len(first) != 2 or len(second) != 1 or len(third) != 1 or len(last) != 2
                or any(e.get('rest') for e in first + second + third + last)
                or {n['voice'] for n in first} != {1, 2} or {n['voice'] for n in last} != {1, 2}):
            continue
        upper, lower = sorted(first, key=lambda n: n['voice'])
        whole, half = second[0], third[0]
        if (upper['length'] - lower['length'] == 2
                and whole['voice'] == 1 and whole['length'] == 4 and whole['head'].get('whole')
                and half['voice'] == 1 and half['length'] == 2
                and half.get('stem_x') is not None and half['stem_x'] > half['x']
                and whole['place'] < min(upper['place'], half['place'])):
            whole['voice'] = 2


def _single_line(bar: list) -> None:
    """Keep a stepwise unison between two shared downstem chords in one voice."""
    start = None
    for i, column in enumerate(bar):
        if len(column) == 1 and not column[0].get('rest'):
            continue
        shared = (len(column) >= 2 and column[0].get('stem_x') is not None
                  and all(n['voice'] == 2 and n.get('stem_x') == column[0]['stem_x'] for n in column))
        if shared and start is not None and i - start >= 4:
            run = [col[0] for col in bar[start:i]]
            if (all(n.get('stem_x') is not None and n['stem_x'] < n['x'] and n['place'] >= 0
                    and not n['head'].get('tie_start') and not n['head'].get('tie_stop') for n in run)
                    and all(a['voice'] != b['voice'] and abs(a['place'] - b['place']) <= 1
                            for a, b in zip(run, run[1:]))):
                for n in run:
                    n['voice'] = 1
        start = i + 1 if shared else None


def opening_melody(plan: list, gap: float) -> None:
    """Keep a solo line in the first voice until the first chord on a staff without rests."""
    solo = []
    for bar in plan:
        previous = None
        for column in bar:
            first = column[0]
            if previous is not None and first['x'] - previous < 2.5 * gap:
                return
            if len(column) > 1:
                if (len(solo) >= 4 and len(column) == 2 and not solo[-1]['head'].get('tie_start')
                        and all(not e.get('rest') and not e['head'].get('tie_stop') for e in column)):
                    for event in solo:
                        event['voice'] = 1
                return
            if first.get('rest') or first['length'] < 1:
                return
            # A stem pointing away from the middle line can indicate a separate part.
            if first['stem_x'] is None:
                if not first['head'].get('whole'):
                    return
            elif (first['stem_x'] - first['x']) * first['place'] > 0:
                return
            solo.append(first)
            previous = first['x']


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


def _inner_half(bar: list) -> None:
    """A middle half note can start one beat after the upper half note."""
    for start, entry, next_pair in zip(bar, bar[1:], bar[2:]):
        if (len(start) != 3 or len(entry) != 2 or len(next_pair) != 2
                or any(e.get('rest') for e in start + entry + next_pair)):
            continue
        top, middle, bass = sorted(start, key=lambda e: -e['place'])
        held, low = sorted(entry, key=lambda e: -e['place'])
        high, end = sorted(next_pair, key=lambda e: -e['place'])
        if (top['length'] == held['length'] == high['length'] == 2
                and middle['length'] == bass['length'] == low['length'] == end['length'] == 1
                and top['voice'] == held['voice'] == high['voice'] == 1
                and middle['voice'] == bass['voice'] == low['voice'] == end['voice'] == 2
                and top['place'] > held['place'] > low['place'] and not held['head'].get('voice_signs')
                and any(s['direction'] == 'down' for s in held['head'].get('stems', ()))):
            held['voice'] = 3


def _divided_unison(bar: list, gap: float) -> None:
    """Keep the sustained pitch when a third singer moves away from a unison."""
    for i in range(len(bar) - 3, -1, -1):
        first, offset, following = bar[i:i + 3]
        if len(first) != 2 or len(offset) != 1 or len(following) != 2:
            continue
        if any(e.get('rest') for e in first + offset + following):
            continue
        moving, held = sorted(first, key=lambda e: e['length'])
        separate = offset[0]
        if (held['length'] != 4 or not held['head'].get('whole') or held['head'].get('breve')
                or held['place'] != separate['place'] or held['voice'] != separate['voice']
                or abs(held['x'] - moving['x']) > 0.6 * gap
                or moving['voice'] == separate['voice'] or moving['place'] == separate['place']):
            continue
        if (not 0.9 * gap < separate['x'] - held['x'] < 2.5 * gap
                or {e['voice'] for e in following} != {1, 2}
                or any(e['length'] != 2 or e.get('stem_x') is None for e in [moving, separate, *following])):
            continue
        # Both halves start together. The whole note continues through the next pair.
        held['voice'] = 3
        first.extend(bar.pop(i + 1))


def align(plan: list, gap: float) -> None:
    for bar in plan:
        _offset_wholes(bar, gap)
        _crossing_stems(bar, gap)
        _offset_stems(bar, gap)
        _dotted_unison(bar, gap)
        _staggered_entries(bar, gap)
        _attacks(bar, gap)
        _after_dotted_quarter(bar, gap)
        _after_held_note(bar, gap)
        _cue_line(bar, gap)
        _repeated_inner_note(bar, gap)
        _close_chords(bar, gap)
        _paired_beats(bar, gap)
        _whole_duration(bar, gap)
        _lower_whole(bar)
        _whole_octaves(bar)
        _single_line(bar)
        _divided_unison(bar, gap)
        _inner_half(bar)
    _ties(plan)
