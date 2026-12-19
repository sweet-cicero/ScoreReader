"""Joins the pages of a hymn into one score.

Each page is read alone (scorereader.reader for an image, scorereader.vector for a software-made PDF)
and gives its parts: one list of bars for each staff of a system, from the top. The same staff of
every system of every page is one part of the hymn. The pages follow each other bar after bar.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction


def _part_clef(bars_list: list[dict]) -> str | None:
    """Returns the first defined clef of a part, or None when empty."""
    return next((bar['clef'] for bar in bars_list if bar.get('clef')), None)


def _clef_family(clef: str | None) -> str | None:
    """Returns the base clef family ('G', 'F', 'C') so G and G8vb match as a fallback."""
    if not clef:
        return None
    return clef[0]


def _align_page_parts(
    page_parts: list[list[dict]],
    page_names: dict[int, str],
    width: int,
    ref_clefs: list[str | None],
    ref_names: list[str | None],
) -> dict[int, int]:
    """Maps each source part index of a shorter page to a strictly increasing full-score part slot."""
    count = len(page_parts)
    if count == width:
        return {i: i for i in range(width)}
    if count == 0:
        return {}

    src_clefs = [_part_clef(part) for part in page_parts]

    def _pair_score(src_idx: int, dst_slot: int) -> float:
        score = 0.01 * dst_slot if (src_idx == count - 1 and count >= 2) else -0.01 * dst_slot
        src_name = page_names.get(src_idx)
        dst_name = ref_names[dst_slot]
        if src_name and dst_name and src_name == dst_name:
            score += 100.0
        sc, dc = src_clefs[src_idx], ref_clefs[dst_slot]
        if sc and dc:
            if sc == dc:
                score += 20.0
            elif _clef_family(sc) == _clef_family(dc):
                score += 10.0
        return score

    # Dynamic programming over strictly increasing slot indices: dp[i][j] = best score placing
    # source parts 0..i-1 inside destination slots 0..j-1.
    neg_inf = -1e18
    dp = [[neg_inf] * (width + 1) for _ in range(count + 1)]
    take = [[False] * (width + 1) for _ in range(count + 1)]
    for j in range(width + 1):
        dp[0][j] = 0.0
    for i in range(1, count + 1):
        for j in range(i, width + 1):
            skip_val = dp[i][j - 1]
            use_val = dp[i - 1][j - 1] + _pair_score(i - 1, j - 1)
            if use_val > skip_val:
                dp[i][j] = use_val
                take[i][j] = True
            else:
                dp[i][j] = skip_val

    mapping: dict[int, int] = {}
    i, j = count, width
    while i > 0 and j > 0:
        if take[i][j]:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        else:
            j -= 1
    return mapping


def _pad_bar_meta(active_parts: list[list[dict]], bar_idx: int, clef: str, key: int,
                  include_dur: bool = True) -> dict:
    """Builds one empty padding bar synchronized with time, duration, and repeat barlines of active parts."""
    entry: dict = {'notes': [], 'clef': clef, 'key': key}
    present = [own[bar_idx] for own in active_parts if bar_idx < len(own)]
    if not present:
        return entry
    bar_time = next((bar['time'] for bar in present if bar.get('time') is not None), None)
    if bar_time is not None:
        entry['time'] = bar_time
    if all(bar.get('repeat_forward') for bar in present):
        entry['repeat_forward'] = True
    if all(bar.get('repeat_backward') for bar in present):
        entry['repeat_backward'] = True
    end_starts = {bar.get('ending_start') for bar in present if bar.get('ending_start')}
    if len(end_starts) == 1:
        entry['ending_start'] = next(iter(end_starts))
    if any(bar.get('ending_stop') for bar in present):
        entry['ending_stop'] = True
    if any(bar.get('ending_num') for bar in present):
        entry['ending_num'] = next(bar['ending_num'] for bar in present if bar.get('ending_num'))
    if include_dur:
        durs: list[Fraction] = []
        for bar in present:
            bar_notes = bar.get('notes') or []
            bar_rests = bar.get('rests') or []
            ends = [
                Fraction(ev['onset']) + Fraction(ev['length'])
                for ev in (*bar_notes, *bar_rests)
                if isinstance(ev, dict) and 'onset' in ev and 'length' in ev
            ]
            if ends:
                mx = max(ends)
                if mx > 0:
                    durs.append(mx)
        if durs:
            durs.sort()
            entry['pad_length'] = durs[(len(durs) - 1) // 2]
    return entry


def align_systems(parts: list[list[dict]], ranges: dict, clefs: dict[int, str]) -> None:
    """Insert silent measures where a scan omits a part for an entire system."""
    if not ranges or all(len(group) == len(parts) for group in ranges.values()):
        return
    # Mismatched bar counts need a check of the printed barlines first.
    if any(len({count for _, _, count in group}) != 1 for group in ranges.values()):
        return
    aligned = [[] for _ in parts]
    for group in ranges.values():
        present = {index: parts[index][first:first + count] for index, first, count in group}
        active = list(present.values())
        count = len(active[0])
        if not count:
            continue
        for i, part in enumerate(aligned):
            if i in present:
                part.extend(present[i])
                continue
            clef = part[-1]['clef'] if part else clefs[i]
            for j in range(count):
                bar = _pad_bar_meta(active, j, clef, active[0][j]['key'])
                # A rest in a silent part must last until all singing voices finish.
                span = max(voice[j].get(key, 0) for voice in active for key in ('pad_to', 'pad_length'))
                if span > bar.get('pad_length', 0):
                    bar['pad_length'] = span
                part.append(bar)
    parts[:] = aligned


def join_pages(pages: list[dict]) -> tuple[list[list[dict]], dict[int, str]]:
    """Joins the pages of a hymn into full-score parts and part names.

    A page begins at the same bar in every part. When a part has fewer bars than another part on a
    page (or the page omits that staff, as in a 1-staff verse before a 2-to-4-staff choir refrain),
    the part receives empty padding bars at the end of the page.

    Cross-page ties stay active only when both adjacent pages mark the matching pitch half. Any
    unmatched tie half is cleared, including at the end of the hymn.
    """
    if not pages:
        return [], {}
    width = max((len(page.get('parts') or []) for page in pages), default=0)
    if width == 0:
        return [], {}

    # Gather reference clefs (majority vote) and names across all full-width pages.
    clef_votes: list[Counter] = [Counter() for _ in range(width)]
    ref_names: list[str | None] = [None] * width
    for page in pages:
        page_parts = page.get('parts') or []
        if len(page_parts) != width:
            continue
        page_names = page.get('names') or {}
        for idx in range(width):
            pc = _part_clef(page_parts[idx])
            if pc is not None:
                clef_votes[idx][pc] += 1
            if ref_names[idx] is None and idx in page_names:
                ref_names[idx] = page_names[idx]
    ref_clefs: list[str | None] = [votes.most_common(1)[0][0] if votes else None for votes in clef_votes]

    parts: list[list[dict]] = [[] for _ in range(width)]
    slot_named_counts: list[Counter] = [Counter() for _ in range(width)]
    slot_unnamed_pages: list[int] = [0] * width
    for page in pages:
        page_parts = page.get('parts') or []
        page_names = page.get('names') or {}
        src_to_dst = _align_page_parts(page_parts, page_names, width, ref_clefs, ref_names)
        for src_idx, dst_slot in src_to_dst.items():
            if src_idx in page_names:
                slot_named_counts[dst_slot][page_names[src_idx]] += 1
            else:
                slot_unnamed_pages[dst_slot] += 1
        mapping = {dst_slot: page_parts[src_idx] for src_idx, dst_slot in src_to_dst.items()}
        bars = max((len(part) for part in page_parts), default=0)
        fallback_key = page.get('key')
        if fallback_key is None:
            fallback_key = next(
                (bar['key'] for own in page_parts for bar in own if 'key' in bar),
                0,
            )
        for number, part in enumerate(parts):
            own = mapping.get(number, [])
            _page_ties(part, own)
            part.extend(own)
            if own and len(own) < bars:
                _page_ties(part, [])
            last = part[-1] if part else {'clef': ref_clefs[number] or 'G', 'key': fallback_key}
            for bar_idx in range(len(own), bars):
                part.append(_pad_bar_meta(page_parts, bar_idx, last['clef'], last['key'], include_dur=(len(own) == 0)))
    for part in parts:
        _page_ties(part, [])
    names: dict[int, str] = {}
    for dst_slot in range(width):
        if slot_named_counts[dst_slot]:
            top_name, _ = slot_named_counts[dst_slot].most_common(1)[0]
            if top_name == 'Ison' and slot_unnamed_pages[dst_slot] > 0:
                continue
            names[dst_slot] = top_name
    return parts, names


def _bar_has_pitched(bar: dict) -> bool:
    return any(not x.get('rest') for x in (bar.get('notes') or ()))


def _page_ties(before: list[dict], after: list[dict]) -> None:
    """Keeps cross-page ties that both pages mark on the same pitch and clears unmatched halves."""
    last_bar = next((bar for bar in reversed(before) if _bar_has_pitched(bar)), None)
    first_bar = next((bar for bar in after if _bar_has_pitched(bar)), None)
    last = [n for n in (last_bar['notes'] if last_bar else ()) if not n.get('rest')]
    first = [n for n in (first_bar['notes'] if first_bar else ()) if not n.get('rest')]
    last_rests = (last_bar.get('rests') or ()) if last_bar else ()
    first_rests = (first_bar.get('rests') or ()) if first_bar else ()
    going = [note for note in last if note.get('tie_start')
             and not any(other['midi'] == note['midi'] and other.get('voice', 1) == note.get('voice', 1)
                         and other['onset'] > note['onset'] for other in last)
             and not any(other['midi'] == note['midi'] and other['onset'] > note['onset']
                         and other.get('tie_stop') for other in last)]
    coming = [note for note in first if note.get('tie_stop')
              and not any(other['midi'] == note['midi'] and other.get('voice', 1) == note.get('voice', 1)
                          and other['onset'] < note['onset'] for other in first)
              and not any(other['midi'] == note['midi'] and other['onset'] < note['onset']
                          and other.get('tie_start') for other in first)]
    if not before:
        for note in coming:
            note['tie_stop'] = False
        return
    # A cross-page tie can only bridge immediately adjacent sounded boundary bars;
    # any intervening all-rest or empty padding bar breaks the tie.
    adjacent_sounded = bool(after) and (last_bar is before[-1]) and (first_bar is after[0])
    if not adjacent_sounded:
        for note in going:
            note['tie_start'] = False
        for note in coming:
            note['tie_stop'] = False
        return
    blocked_going = {
        id(note) for note in going
        if any(r.get('voice', 1) == note.get('voice', 1) and r['onset'] >= note['onset'] + note['length'] for r in last_rests)
        or any(
            o is not note and 'onset' in o and 'onset' in note and 'length' in note
            and o.get('voice', 1) == note.get('voice', 1) and o['onset'] >= note['onset'] + note['length']
            for o in last
        )
    }
    blocked_coming = {
        id(note) for note in coming
        if any(r.get('voice', 1) == note.get('voice', 1) and r['onset'] < note['onset'] for r in first_rests)
        or any(
            o is not note and 'onset' in o and 'length' in o and 'onset' in note
            and o.get('voice', 1) == note.get('voice', 1) and o['onset'] + o['length'] <= note['onset']
            for o in first
        )
    }
    active_going = [note for note in going if id(note) not in blocked_going]
    active_coming = [note for note in coming if id(note) not in blocked_coming]

    def _matches(a: dict, pool: list[dict]) -> bool:
        return any(other['midi'] == a['midi'] and other.get('voice', 1) == a.get('voice', 1) for other in pool)

    for note in going:
        if id(note) in blocked_going or not _matches(note, active_coming):
            note['tie_start'] = False
    for note in coming:
        if id(note) in blocked_coming or not _matches(note, active_going):
            note['tie_stop'] = False
