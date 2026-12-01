"""Reads a clean page with the reader's own symbol step: no model, no network, only rules on the ink.

The steps: the layers of the ink (scorereader.layers), the symbols on them (scorereader.symbols), the clef and the key
signature at the start of each staff (scorereader.starts), the sharps, flats and naturals before a note
(scorereader.signs), the ties (scorereader.ties), and the music rules that turn the symbols into notes (scorereader.music).

The yardstick (bench/yardstick, copisteria's network) gives the same kind of result for the same clean page, so the
two can be measured side by side on the test kit. Nothing of it is loaded here.
"""
from __future__ import annotations

from fractions import Fraction

import cv2
import numpy as np

from .drone import letter_marks, start_breves, without_breves
from .fermatas import fermatas, on_fermata
from .hymn import _page_ties
from .layers import read_layers
from .meter import COMMON_ROWS, mid_signs, page_meter
from . import meter as _meter_mod
from .music import MIDDLE, agree_lengths, bar_sums, build_staff, full_sum, held, key_alters, musicxml, pitch_of, staff_columns
from . import music as _music
from . import classify
from . import grammar as _grammar
from . import headnet
from . import rests as _rests_mod
from .rests import block_rests, eighth_rests, in_rest, quarter_rests, rest_dot
try:
    from . import repeats as _repeats_mod
except ImportError:
    _repeats_mod = None
from .signs import bar_signs, note_signs
from .starts import read_start, read_starts
from . import symbols as _symbols_mod
from .symbols import _f_cross, line_gap_stems, arc_pairs, bar_stems, arc_wholes, open_wholes, bar_lines, bar_marks, faint_bars, big_holes, broken_stems, count_tails, dots, hole_heads, loops_have_flags, lost_stems, gone_stems, chord_stems, pitch_place, read_symbols, \
    ring_heads, slit_page, thin_heads, without_bar_pieces, without_end_marks, without_flag_curls, without_flag_loops, without_flag_strokes, without_flag_trails, without_flat_cells, without_clip_cells, without_grey_marks, without_f_marks, without_line_marks, without_p_bowls, without_row_letters, without_beam_pieces, without_bow_middles, without_stem_end_marks, without_top_loops, without_far_marks, without_stem_meets, without_dot_columns, without_stem_spans, without_joints, without_upright_holes, chord_wholes, dotless_wholes, grace_notes
from . import ties as _ties_mod
from .ties import read_ties
from .triplets import mark_triplets
from .words import cut_stems, word_bands, word_rows

SIGNS = 'strokes'
TIMES = True         # the numbers of a time signature in the middle of a staff are no notes (scorereader.meter)
# The staves of a system show their time signature in the same columns. A head of a staff that shows no time signature
# there, in the columns of the numbers that the nearest staff of its system shows, or of its bold C
# (`meter.COMMON_BOLD`), is a number of its own staff's time signature (or its C) that the reading of the signs missed: a
# hand's 4 that a pen stroke joins, numbers that touch the key, the clef or each other, a C of a heavy print. A census of
# every read note of LitChoir's pages in the columns of another staff's time signature (56 marks on 33 pages, each looked
# at) found numbers and Cs, and true notes in three places: beside a thin C that `meter.common_signs` read from a head
# or a stem (two pages), and a chord of the lowest staff of a slanted page, where the Cs of the staves drift by half a
# staff space from staff to staff and the chord stands in the columns of the Cs three to five staves over it. A thin C
# is not asked, and only the nearest staves that show a time signature are. At the reader's step the rule takes 55
# marks on 31 pages, each looked at: numbers and pieces of Cs. No head of the fresh set stands in such columns.
TIME_COLUMN = True
TIME_SEEN = None     # a list: the heads that TIME_COLUMN takes, for a census
CHECK = True         # the music check: the voices of a system agree on the lengths (scorereader.music.agree_lengths)
REST_HEADS = True    # a head in a printed whole or half rest is no note (scorereader.rests.BLOCK)
REST_QUARTER = 0.75  # ... and a printed quarter rest too, for the voice that its place names: the upper voice's stands at least
#                      this many staff spaces over the middle line, the lower voice's as far under it (one in the middle is
#                      both voices'), where that voice's notes leave a gap of a quarter note or more; the rest is the
#                      quarter note before the voice's next note (None: no quarter rest is written)
REST_VOICE = True    # a printed whole or half rest is written into the music for the voice that is silent there: the voice
#                      of a staff of two parts that has no note in its bar, or the voice whose notes leave a gap where it
#                      stands; it lasts from that voice's last note before it to its next note in the bar, or to the end
#                      of the bar's notes, and never longer than the bar's notes. In a bar of one voice the stems say
#                      nothing of the voice (a part alone is stemmed by its place on the staff): its notes are the part
#                      whose notes in the bars of two voices of the staff are nearer in pitch, and the rest the other's
OCTAVE = 0.4         # a treble staff with a small 8 under its clef sounds an octave lower, when this share of the staves at
                     # its place in the systems show the 8 (scorereader.starts.octave_mark); None: the 8 is not read
TENORS = 2.5         # a number: a treble staff over the bass staff is the tenors' only when its notes do not sound this many
                     # places under the notes of the bass staff (the middle note of each); None: always the tenors'
HEADNET_FLIP = 0.8   # with the weights of the small network (scorereader.headnet; SCOREREADER_HEADNET), a head is read as the
                     # other kind (hollow for filled, filled for hollow) where the network is at least this sure of that
                     # kind. Each page of LitChoir read with the network that never saw its hymn: 152 lengths mended and
                     # 19 broken at 0.8 (42 and 2 at 0.9); on the fresh set 9 heads turn and no note is lost. None, or
                     # SCOREREADER_HEADNET=off: off


def page_starts(grey: np.ndarray, places: list[dict], layers: dict | None = None) -> list[dict]:
    """Read the clef and key signature at the start of each staff for the hymn key vote."""
    if not places:
        return []
    if layers is None:
        layers = read_layers(grey, places)
        layers['words'] = word_bands(layers)
    return [read_start(layers, index) for index in range(len(layers['staves']))]


ALONE_STEP = 1.3     # a half rest in a bar of one voice is the other voice's where the notes beside it stand no further
#                      apart than this many times the bar's middle step from note to note (see voice_rests)
ALONE_NEAR = 8.0     # ... and no rest of a bar of one voice that stands further than this many staff spaces from every
#                      note of its bar (a bar whose bar lines were not read)
REST_APART = 2.0     # a printed rest stands apart from the notes: a block with the stem of a note at each of its ends, within
#                      this many staff spaces and in the rows of the stem, is the bow of a tie that a thick copy prints into a
#                      staff line, between the heads and the beam of a group (None: not asked)


def _between_stems(block: dict, notes: list[dict], space: float) -> bool:
    """Whether a block stands between the stems of two notes (see REST_APART)."""
    middle = (block['top'] + block['bottom']) / 2

    def stem_at(low, high):
        return any(low <= stem['x'] <= high and min(note['head']['cy'], stem['end']) <= middle <= max(note['head']['cy'], stem['end'])
                   for note in notes for stem in note['head']['stems'])
    return stem_at(block['x0'] - REST_APART * space, block['x0']) and stem_at(block['x1'], block['x1'] + REST_APART * space)


def voice_places(staves: list[dict], plans: dict) -> dict:
    """The mean place of each voice of each staff of a system (by its number), over the bars of the page where both
    voices have notes: {number: {voice: place}}."""
    found = {}
    for index, staff in enumerate(staves):
        for bar in plans[index]:
            events = [event for column in bar for event in column]
            if len({event['voice'] for event in events}) == 2:
                for event in events:
                    found.setdefault(staff['number'], {}).setdefault(event['voice'], []).append(event['place'])
    return {number: {voice: sum(places) / len(places) for voice, places in voices.items()}
            for number, voices in found.items() if len(voices) == 2}


def voice_rests(staff: dict, built: list[list[dict]], plan: list, bars: list[float], blocks: list[dict], space: float,
                means: dict | None = None) -> dict:
    """The printed rests of a staff as rests of its voices (see REST_VOICE and REST_QUARTER): {bar number: [{'voice',
    'onset', 'length'}]}.
    `means` holds the mean place of each voice of the staff (voice_places())."""
    if not blocks or len(built) != len(plan):
        return {}
    edges = [x for x in sorted(bars) if staff['x0'] + 2 * space < x < staff['x1'] - space]
    measures = [sum(1 for x in edges if x < bar[0][0]['x']) for bar in plan]
    out, alone, quarters = {}, [], {}
    every = [note for bar in built for note in bar if not note.get('rest')]
    for block in sorted(blocks, key=lambda block: block['x']):
        quarter = block.get('kind') != 'block'
        if not quarter and REST_APART is not None and _between_stems(block, every, space):
            continue
        measure = sum(1 for x in edges if x < block['x'])
        if measure not in measures:
            continue
        number = measures.index(measure)
        notes = [note for note in built[number] if not note.get('rest')]
        if not notes:
            continue
        end = max(note['onset'] + note['length'] for note in notes)
        gaps = {}
        for voice in (1, 2):
            own = [note for note in notes if note['voice'] == voice]
            if not own or any(block['x0'] - 0.5 * space <= note['x'] <= block['x1'] + 0.5 * space for note in own):
                continue
            before = [note['onset'] + note['length'] for note in own if note['x'] < block['x0']]
            after = [note['onset'] for note in own if note['x'] > block['x1']]
            begin, until = max(before, default=Fraction(0)), min(after, default=end)
            if until > begin:
                gaps[voice] = (begin, until)
        if quarter:
            # A quarter or short rest belongs to the voice named by its vertical shift, when that voice leaves room.
            voice = 1 if block['middle'] <= -REST_QUARTER else 2 if block['middle'] >= REST_QUARTER else None
            if voice is None and len(gaps) == 1:
                voice = next(iter(gaps))
            if voice in gaps:
                rest_len = Fraction(block.get('length', 1))
                key = (number, voice) + gaps[voice]
                quarters[key] = quarters.get(key, Fraction(0)) + rest_len
            continue
        if len({note['voice'] for note in notes}) == 1 and not gaps:
            # A bar of one voice that sings on over the rest: the rest is the other voice's, for the whole bar. A whole
            # rest says so itself; a half rest only where a note stands in its columns, or where the notes beside it
            # stand no further apart than the bar's notes do (the onsets do not count the rest: where both voices
            # rest, the notes beside it stand far apart). A rest far from every note of its bar is in a bar whose bar
            # lines were not read.
            xs = sorted(note['x'] for note in notes)
            steps = sorted(b - a for a, b in zip(xs, xs[1:]) if b - a > 0.3 * space)
            left = [x for x in xs if x < block['x0'] - 0.5 * space]
            right = [x for x in xs if x > block['x1'] + 0.5 * space]
            stacked = any(block['x0'] - 0.5 * space <= x <= block['x1'] + 0.5 * space for x in xs)
            even = bool(left and right and steps) and right[0] - left[-1] <= ALONE_STEP * steps[len(steps) // 2]
            near = min(abs(x - block['x']) for x in xs) <= ALONE_NEAR * space
            if near and (block.get('hangs') or stacked or even) and number not in alone:
                alone.append(number)
        elif len(gaps) == 1:
            # The voice whose notes leave a gap where the rest stands (in a bar of one voice: both voices rest there).
            voice, span = next(iter(gaps.items()))
            if not any(rest['voice'] == voice and rest['onset'] < span[1] and span[0] < rest['onset'] + rest['length']
                       for rest in out.get(number, [])):
                out.setdefault(number, []).append({'voice': voice, 'onset': span[0], 'length': span[1] - span[0]})
    # The non-block rests of a gap occupy the tail of the gap when the gap holds their total length.
    for (number, voice, begin, until), total_len in sorted(quarters.items()):
        if until - begin >= total_len and not any(rest['voice'] == voice and rest['onset'] < until and until - total_len < rest['onset'] + rest['length']
                                                  for rest in out.get(number, [])):
            out.setdefault(number, []).append({'voice': voice, 'onset': until - total_len, 'length': Fraction(total_len)})
    # The bars of one voice, in runs of bars that follow each other: the stems of a part alone say nothing of its voice,
    # so the run's notes are the voice whose notes stand nearer on the page, and the rest is the other voice's.
    runs = []
    for number in sorted(alone):
        if runs and runs[-1][-1] == number - 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    for run in runs:
        notes = [note for number in run for note in built[number]]
        singer = notes[0]['voice']
        if means and len(means) == 2:
            place = sum(note['place'] for note in notes) / len(notes)
            singer = 1 if abs(place - means[1]) <= abs(place - means[2]) else 2
        for number in run:
            for note in built[number]:
                note['voice'] = singer
            end = max(note['onset'] + note['length'] for note in built[number])
            out.setdefault(number, []).append({'voice': 3 - singer, 'onset': Fraction(0), 'length': end})
    return out


def other_time(head: dict, staves: list[dict], starts: list[dict], times: dict, space: float) -> bool:
    """Whether the head lies in the columns of a time signature that the nearest staff of its system shows (numbers, or a
    bold C), where its own staff shows none (TIME_COLUMN)."""
    def signs(index):
        return ([starts[index]['time']] if starts[index].get('time') else []) + times.get(index, [])
    own = head['staff']
    near = [(abs(index - own), index) for index, staff in enumerate(staves)
            if index != own and staff['system'] == staves[own]['system'] and signs(index)]
    if not near:
        return False
    closest = min(gap for gap, _ in near)
    for _, index in near:
        if abs(index - own) != closest:
            continue
        for sign in signs(index):
            if sign.get('common') and not sign.get('bold'):
                continue
            if sign.get('oversized') and staves[index]['system'] > 0:
                continue
            if not sign['x0'] - 0.2 * space <= head['cx'] <= sign['x1'] + 0.2 * space:
                continue
            if any(mine['x0'] - space <= sign['x1'] and mine['x1'] + space >= sign['x0'] for mine in signs(own)):
                continue
            if TIME_SEEN is not None:
                TIME_SEEN.append({'x': float(head['cx']), 'y': float(head['cy']), 'staff': own, 'other': index,
                                  'x0': sign['x0'], 'x1': sign['x1'], 'common': bool(sign.get('common'))})
            return True
    return False


def _rest_length(rest: dict, empty_bar: bool, bar_beats: Fraction | None) -> Fraction:
    """Computes the musical duration of a rest, using bar_beats only for hanging whole-bar rests in empty bars."""
    kind = rest.get('kind', 'quarter')
    length = Fraction(rest.get('length', 1))
    if kind == 'block' and rest.get('hangs') and not rest.get('sits'):
        return bar_beats if (bar_beats is not None and empty_bar) else Fraction(4)
    return length


def _voice_free_before(cols: list[list[dict]], target_x: float) -> dict[int, Fraction]:
    """Simulates build_staff() onset progression over columns strictly before target_x."""
    free = {1: Fraction(0), 2: Fraction(0)}
    last_onset, last_shortest = None, None
    for column in sorted(cols, key=lambda c: c[0]['x']):
        if column[0]['x'] >= target_x:
            break
        voices = {ev['voice'] for ev in column}
        onset = max(free[v] for v in voices)
        if last_onset is not None and onset <= last_onset:
            onset = last_onset + last_shortest
        for v in voices:
            free[v] = onset + min(ev['length'] for ev in column if ev['voice'] == v)
        last_onset = onset
        last_shortest = min(ev['length'] for ev in column)
    return free


def _insert_shared_rests(staff: dict, plan: list[list[list[dict]]], bars: list[float],
                         rest_list: list[dict], space: float,
                         bar_beats: Fraction | None = None) -> tuple[list[list[list[dict]]], list[dict]]:
    """Inserts shared-column and non-spanned rests into bar plans before build_staff() so onsets advance cleanly.

    Returns (updated_plan, leftover_single_voice_rests) where leftover rests overlap another voice's notes,
    represent a silent voice's hanging whole-bar rest in a bar with notes, or are spanned by another voice
    (handled by voice_rests()).
    """
    if not rest_list:
        return plan, []
    edges = [x for x in sorted(bars) if staff['x0'] + 2 * space < x < staff['x1'] - space]
    bar_map: dict[int, list[list[dict]]] = {}
    for bar in plan:
        if bar and bar[0]:
            m_idx = sum(1 for x in edges if x < bar[0][0]['x'])
            bar_map[m_idx] = [list(col) for col in bar]

    by_bar: dict[int, list[dict]] = {}
    for rest in sorted(rest_list, key=lambda r: r['x']):
        m_idx = sum(1 for x in edges if x < rest['x'])
        by_bar.setdefault(m_idx, []).append(rest)

    leftover: list[dict] = []
    for m_idx in sorted(by_bar):
        m_rests = by_bar[m_idx]
        cols = bar_map.get(m_idx)
        bar_events = [ev for col in (cols or []) for ev in col if not ev.get('rest')]
        active_voices = sorted({ev['voice'] for ev in bar_events}) or [1]

        free_rests: list[dict] = []
        first_note_x = min((ev['x'] for ev in bar_events), default=float('inf'))
        for rest in m_rests:
            overlaps_note = any(rest['x0'] - 0.55 * space <= ev['x'] <= rest['x1'] + 0.55 * space for ev in bar_events)
            kind = rest.get('kind', 'quarter')
            middle = float(rest.get('middle', 0.0))
            shifted = (kind in ('quarter', 'eighth', '16th') and abs(middle) >= 0.75) or (
                kind == 'block' and abs(middle) >= 1.15)
            # Route hanging whole-bar rests of a silent voice (1-voice solo bar, or standing alongside/after notes)
            # to voice_rests(), while keeping leading whole rests before a 2-voice entry when barlines were missed.
            silent_voice_whole = (
                kind == 'block' and rest.get('hangs') and not rest.get('sits') and bool(bar_events)
                and (len(active_voices) == 1 or rest['x'] >= first_note_x)
            )
            if overlaps_note and not silent_voice_whole and shifted and len(active_voices) == 2 and cols:
                # A shifted single-voice rest aligned directly above/below the OTHER voice's sustained note
                # (e.g. a tenor half rest above a bass pedal whole note at beat 0) belongs in that column so
                # build_staff() starts both voices at the same beat and advances the resting voice's subsequent notes.
                rv = 1 if middle < 0 else 2
                other = 3 - rv
                other_dir = 'up' if other == 1 else 'down'

                def _unison_clone_col(col: list[dict]) -> bool:
                    if len(col) != 2 or any(ev.get('rest') for ev in col):
                        return False
                    if {ev['voice'] for ev in col} != {1, 2} or col[0].get('head') is not col[1].get('head'):
                        return False
                    hd = col[0].get('head') or {}
                    stms = hd.get('stems') or []
                    if len(stms) == 1 and stms[0].get('direction') == other_dir:
                        return True
                    # Also catch a shifted voice rest mistaken for a second stem on a shared head when
                    # replacing the cloned voice note with the rest resolves an overfull voice duration.
                    if bar_beats is not None and float(rest.get('prob', 0.0) or 0.0) >= 0.90:
                        rv_tot = sum(
                            min(ev['length'] for ev in c if ev['voice'] == rv)
                            for c in bar_map[m_idx] if any(ev['voice'] == rv for ev in c)
                        )
                        rv_here = min(ev['length'] for ev in col if ev['voice'] == rv)
                        r_len_here = _rest_length(rest, False, bar_beats)
                        if rv_tot > bar_beats and abs((rv_tot - rv_here + r_len_here) - bar_beats) < abs(rv_tot - bar_beats):
                            return True
                    return False

                overlaps_own = any(
                    ev['voice'] == rv and rest['x0'] - 0.55 * space <= ev['x'] <= rest['x1'] + 0.55 * space
                    and not _unison_clone_col(col)
                    for col in bar_map[m_idx] for ev in col
                )
                if not overlaps_own:
                    ov_cols = [
                        col for col in bar_map[m_idx]
                        if any(not ev.get('rest') and ev['voice'] == other
                               and rest['x0'] - 0.55 * space <= ev['x'] <= rest['x1'] + 0.55 * space for ev in col)
                        and (all(ev['voice'] == other for ev in col) or _unison_clone_col(col))
                    ]
                    if ov_cols:
                        ov_col = min(ov_cols, key=lambda c: abs(c[0]['x'] - float(rest['x'])))
                        r_len = _rest_length(rest, False, bar_beats)
                        other_len = min(ev['length'] for ev in ov_col if not ev.get('rest') and ev['voice'] == other)
                        free_here = _voice_free_before(bar_map[m_idx], float(ov_col[0]['x']))
                        if other_len >= r_len and free_here[rv] <= free_here[other]:
                            if _unison_clone_col(ov_col):
                                ov_col[:] = [ev for ev in ov_col if ev['voice'] != rv]
                            ov_col.append({
                                'x': float(ov_col[0]['x']), 'place': 0, 'voice': rv, 'head': {},
                                'length': r_len, 'stem_x': None, 'rest': True,
                            })
                            continue
            if overlaps_note or silent_voice_whole:
                leftover.append(rest)
                continue
            free_rests.append(rest)

        # Pair vertically stacked rests at the same x-column into one shared rest column.
        paired: set[int] = set()
        candidates: list[tuple[float, int, int]] = []
        for i in range(len(free_rests)):
            mi = float(free_rests[i].get('middle', 0.0))
            for j in range(i + 1, len(free_rests)):
                mj = float(free_rests[j].get('middle', 0.0))
                if abs(mi - mj) >= 1.5 and (abs(mi) >= 0.75 or abs(mj) >= 0.75):
                    dx = abs(float(free_rests[i]['x']) - float(free_rests[j]['x']))
                    if dx <= 0.8 * space:
                        candidates.append((dx, i, j))
        candidates.sort()
        for _, i, j in candidates:
            if i in paired or j in paired:
                continue
            paired.add(i)
            paired.add(j)
            r_up, r_dn = (free_rests[i], free_rests[j]) if float(free_rests[i].get('middle', 0.0)) < float(free_rests[j].get('middle', 0.0)) else (free_rests[j], free_rests[i])
            rx = 0.5 * (float(r_up['x']) + float(r_dn['x']))
            len_up = _rest_length(r_up, not bar_events, bar_beats)
            len_dn = _rest_length(r_dn, not bar_events, bar_beats)
            rest_col = [
                {'x': rx, 'place': 0, 'voice': 1, 'head': {}, 'length': len_up, 'stem_x': None, 'rest': True},
                {'x': rx, 'place': 0, 'voice': 2, 'head': {}, 'length': len_dn, 'stem_x': None, 'rest': True},
            ]
            bar_map.setdefault(m_idx, []).append(rest_col)

        # Insert remaining unpaired non-overlapping rests when centered, in empty bars, or unspanned.
        for idx, rest in enumerate(free_rests):
            if idx in paired:
                continue
            kind = rest.get('kind', 'quarter')
            middle = float(rest.get('middle', 0.0))
            shifted = (kind in ('quarter', 'eighth', '16th') and abs(middle) >= 0.75) or (
                kind == 'block' and abs(middle) >= 1.15)
            length = _rest_length(rest, not bar_events, bar_beats)

            if not bar_events:
                # Keep whole, half, quarter, eighth, and 16th rests in empty or anacrusis bars.
                rv = (1 if middle < 0 else 2) if shifted else 1
                bar_map.setdefault(m_idx, []).append([
                    {'x': float(rest['x']), 'place': 0, 'voice': rv, 'head': {},
                     'length': length, 'stem_x': None, 'rest': True}
                ])
                continue

            if not shifted:
                rest_col = [{'x': float(rest['x']), 'place': 0, 'voice': v, 'head': {},
                             'length': length, 'stem_x': None, 'rest': True} for v in active_voices]
                bar_map[m_idx].append(rest_col)
                continue

            # Single shifted rest with no overlapping note: insert when no other voice spans across it.
            rv = 1 if middle < 0 else 2
            first_x = min(ev['x'] for ev in bar_events)
            last_x = max(ev['x'] for ev in bar_events)
            if rest['x'] < first_x:
                if len(active_voices) == 2:
                    first_col = min((col for col in bar_map[m_idx] if any(not ev.get('rest') for ev in col)),
                                    key=lambda c: c[0]['x'])
                    first_voices = {ev['voice'] for ev in first_col if not ev.get('rest')}
                    if rv not in first_voices:
                        # The other voice enters at the start of the bar while rv rests; keep in voice_rests().
                        leftover.append(rest)
                        continue
                voices_here = active_voices if len(active_voices) == 1 else [rv]
                bar_map[m_idx].append([
                    {'x': float(rest['x']), 'place': 0, 'voice': v, 'head': {},
                     'length': length, 'stem_x': None, 'rest': True} for v in voices_here
                ])
                continue

            if len(active_voices) == 1:
                if kind == 'block' and first_x < rest['x'] < last_x:
                    xs = sorted(ev['x'] for ev in bar_events)
                    steps = sorted(b - a for a, b in zip(xs, xs[1:]) if b - a > 0.3 * space)
                    left = [x for x in xs if x < rest['x0'] - 0.5 * space]
                    right = [x for x in xs if x > rest['x1'] + 0.5 * space]
                    even = bool(left and right and steps) and right[0] - left[-1] <= ALONE_STEP * steps[len(steps) // 2]
                    if even:
                        leftover.append(rest)
                        continue
                bar_map[m_idx].append([
                    {'x': float(rest['x']), 'place': 0, 'voice': v, 'head': {},
                     'length': length, 'stem_x': None, 'rest': True} for v in active_voices
                ])
                continue

            # Two-voice bar after the first note: route to voice_rests() only when inserting rv's rest could push
            # the other voice forward (either the other voice enters next, or rv's rest exceeds the other voice's span).
            free = _voice_free_before(bar_map[m_idx], float(rest['x']))
            other = 3 - rv
            next_note_cols = [col for col in sorted(bar_map[m_idx], key=lambda c: c[0]['x'])
                              if col[0]['x'] > float(rest['x']) and any(not ev.get('rest') for ev in col)]
            next_other_only = bool(next_note_cols) and {ev['voice'] for ev in next_note_cols[0] if not ev.get('rest')} == {other}
            if next_other_only or (free[other] > free[rv] and free[rv] + length > free[other]):
                leftover.append(rest)
            else:
                bar_map[m_idx].append([
                    {'x': float(rest['x']), 'place': 0, 'voice': rv, 'head': {},
                     'length': length, 'stem_x': None, 'rest': True}
                ])

        if m_idx in bar_map:
            bar_map[m_idx].sort(key=lambda col: col[0]['x'])

    updated = [bar_map[k] for k in sorted(bar_map)]
    return updated, leftover


def read_page(grey: np.ndarray, places: list[dict], title: str = '', key_before: int | None = None,
              clefs_before: list[str] | None = None, key_hymn: int | None = None, ties_before: list | None = None,
              layers: dict | None = None, meter_before: tuple | None = None) -> dict:
    """Reads a clean page (a grey image and the places from clean_page()). Returns {'musicxml': text, 'notes': [...],
    'staves': n, 'systems': n, 'key': n, 'clefs': [...], 'layers': the layers}, and what was found on the way
    ('heads', 'bars', 'starts', 'ends', 'signs', 'note_signs', 'keys', 'ties', 'times', 'rests', 'fermatas') for pictures and
    checks.
    `key_before` is the key of the page before in the same hymn: a page that shows no key signature has that key.
    `clefs_before` are the clefs of the staves of a system on that page, and `key_hymn` is the key that the staves
    of all pages of the hymn voted for together (see scorereader.starts). `ties_before` is the 'ties_out' of the page
    before: the notes that a tie leaves over the end of that page, as (the number of the staff in its system, the
    place). A tie comes to the first notes of this page only there (see scorereader.ties.TIE_PAGE).

    'key' is the key of the page, and 'staff_keys' the key of each staff (a page with two pieces has two keys).
    'ties_out' are the notes of the last system that a tie leaves over the end of the page (for the next page).

    Each note: 'staff', 'bar', 'onset' and 'length' (quarter notes, the onset from the bar's start), 'voice', 'step',
    'alter', 'octave', 'midi', 'x', 'place' (0 is the middle line, +1 a step up), 'agreed' (the music check changed
    its length), 'votes' (how the voices voted on its steps), 'tie_start' and 'tie_stop' (a tie begins or ends at
    the note; the tied notes stay two notes, as in MusicXML) and 'mark': what the note was read from (the size and
    place of the head, hollow or filled, its hole, its dot, its sign, its stems and their flags or beams).

    The words are read after the notes, for the whole hymn at once (scorereader.lyrics): 'part_notes' holds, for each
    note of 'notes', the same note in 'parts', so that a syllable can be set under both."""
    if not places:
        # A page of words only, or of another notation (Byzantine neumes): it holds no staff, so no notes.
        return {'musicxml': musicxml([[]], title), 'parts': [[]], 'notes': [], 'part_notes': [], 'title': title, 'staves': 0, 'systems': 0, 'key': 0, 'clefs': [],
                'layers': None, 'heads': [], 'note_signs': [], 'starts': [], 'ends': [], 'bars': {}, 'signs': [],
                'keys': [], 'staff_keys': [], 'ties': [], 'slurs': [], 'repeats': {}, 'words': [], 'triplets': [], 'rests': [], 'fermatas': [], 'times': []}
    if layers is None:
        layers = read_layers(grey, places)
        # The rows of the words: a stem ends where they begin, and a letter under a head is no stem.
        layers['words'] = word_bands(layers)
    words = layers['words']
    symbols = read_symbols(layers)
    heads = symbols['heads']
    space = layers['space']
    staves = layers['staves']
    begin = read_starts(layers, key_before, clefs_before, key_hymn)
    big = big_holes(layers, [head for head in heads if head['cx'] > begin['ends'][head['staff']] + 0.3 * space])
    if big is not None:
        # A second look: paper that a slur closes in is no inside of a head, and the page is read without it.
        layers = read_layers(grey, places, big)
        words = layers['words'] = word_bands(layers)
        symbols = read_symbols(layers)
        heads = symbols['heads']
        staves = layers['staves']
        begin = read_starts(layers, key_before, clefs_before, key_hymn)
    key, clefs, ends, keys = begin['key'], list(begin['clefs']), begin['ends'], begin['keys']
    # Notes begin after the clef and the key signature.
    heads = [head for head in heads if head['cx'] > ends[head['staff']] + 0.3 * space]
    # A printed quarter rest is no note: its thick middle was read as a head and its thin strokes as a stem.
    rests = quarter_rests(layers, ends)
    heads = [head for head in heads if not in_rest(head, rests, space)]
    # A printed whole or half rest is no note either: it is a block that hangs from a line or sits on it.
    blocks = block_rests(layers, ends)
    if REST_HEADS:
        heads = [head for head in heads if not in_rest(head, blocks, space)]
    # The pieces of a thick bar line between the staff lines are no heads, and the thin line beside it is no stem.
    heads = without_bar_pieces(layers, heads)
    bars = bar_lines(layers, heads)
    raw_bars = {index: list(xs) for index, xs in bars.items()}
    # A stem can cross the whole staff as a bar line does, but a head hangs on it.
    for index in bars:
        stems = [stem['x'] for head in heads if head['staff'] == index for stem in head['stems']]
        bars[index] = [x for x in bars[index] if all(abs(x - stem) > 0.4 * space for stem in stems)]
    # A stem from a head at an outer line crosses the staff as a bar line does, and the head's inside stands beside it.
    bar_stems_dropped = bar_stems(layers, bars, ends)
    for index, found in bar_stems_dropped.items():
        bars[index] = [x for x in bars[index] if x not in found]
    # A sign that stands against a bar line was read as a small hollow head with the bar line as its stem.
    at_bars = bar_signs(layers, heads)
    for sign in at_bars:
        bars[sign['staff']] = sorted(bars[sign['staff']] + [sign['bar']])
    heads = [head for head in heads if not any(head is sign['mark'] for sign in at_bars)]
    # The paper that a tie closes in where it crosses a bar line was read as a low hollow head on that line. The
    # line is a bar line unless a true head hangs on it: the loop of a flag closes in paper at its stem too.
    crossed = bar_marks(layers, heads)
    heads = [head for head in heads if not any(head is mark for mark in crossed)]
    for mark in crossed:
        at = mark['stems'][0]['x']
        if all(abs(at - x) > 0.4 * space for x in bars[mark['staff']]) and not any(
                head['staff'] == mark['staff'] and head['x0'] - 0.2 * space <= at <= head['x1'] + 0.2 * space
                for head in heads):
            bars[mark['staff']] = sorted(bars[mark['staff']] + [float(at)])
    # The bar lines of a faint print, broken into dashes: the staves of a system agree on them.
    for index, found in faint_bars(layers, heads, bars).items():
        bars[index] = sorted(bars[index] + found)
    orphans = [head for head in symbols['orphans'] if head['cx'] > ends[head['staff']] + 0.3 * space
               and not in_rest(head, rests, space)]
    lost_stems(layers, heads, bars, ends, orphans)
    heads = without_joints(heads, space)
    heads += thin_heads(layers, heads, bars, ends)
    # A head whose stem the scan lost.
    heads += gone_stems(layers, heads, orphans, symbols['marks'])
    # A head of a chord that stands where the stem of a read head begins and was left without it.
    heads += chord_stems(layers, heads, orphans)
    # A hollow head read from its hole; where the copy broke its rim, it replaces the pieces of the rim.
    from_holes = hole_heads(layers, heads, ends, bars, symbols['signs'])
    from_holes = [head for head in from_holes if not any(head is mark for mark in bar_marks(layers, from_holes))]
    gone = {id(other) for head in from_holes for other in head.get('replaces', [])}
    heads = [head for head in heads if id(head) not in gone] + from_holes
    # A head read from its stem at one arc of an open ring is the whole ring, where no inside was read there.
    heads = ring_heads(heads)
    # A whole note in the space next to the staff that was left as two bold arcs.
    heads += arc_wholes(layers, heads, ends)
    # A whole note in the staff or on a ledger line that was left as two short bold strokes.
    heads += arc_pairs(layers, heads, ends)
    # A whole note whose thin rim broke, read from its open inside.
    broken = open_wholes(layers, heads, ends)
    gone = {id(other) for head in broken for other in head.get('replaces', [])}
    heads = [head for head in heads if id(head) not in gone] + broken
    # The numbers of a new time signature are no notes.
    times = mid_signs(layers, ends, bars) if TIMES else {}
    if TIMES:
        heads = [head for head in heads if not any(sign['x0'] - 0.2 * space <= head['cx'] <= sign['x1'] + 0.2 * space
                                                   and (not sign.get('bold') or abs(head['cy'] - staves[head['staff']]['rows'][2])
                                                        <= COMMON_ROWS * staves[head['staff']]['space'])
                                                   for sign in times[head['staff']])]
    if TIMES and TIME_COLUMN:
        heads = [head for head in heads if not other_time(head, staves, begin['starts'], times, space)]
    # (The other finders of heads can find the sign at the bar line again.)
    heads = [head for head in heads
             if not any(sign['staff'] == head['staff'] and sign['x0'] - 0.2 * space <= head['cx'] <= sign['x1'] + 0.2 * space
                        and sign['top'] - 0.3 * space <= head['cy'] <= sign['bottom'] + 0.3 * space and head is not sign['head']
                        for sign in at_bars)]
    # (The other finders of heads can find a rest again.)
    heads = [head for head in heads if not in_rest(head, rests + (blocks if REST_HEADS else []), space)]
    heads = without_bar_pieces(layers, heads)
    heads = without_end_marks(layers, heads)
    for head in heads:
        head['staff_ref'] = staves[head['staff']]
    # Local offline neural weights (loaded once; None when --headnet off).
    neural_on = headnet.weights() is not None
    sym_w = classify.load_weights() if neural_on else None
    hand_w = classify.load_hand_weights() if neural_on else None
    heads_at_f1 = list(heads)
    # Bare orphan-stem SymNet recovery: recover missed heads (broken-rim half notes, touching 2nd/3rd chords)
    # attached to unowned slim vertical stem strokes before tail/dot/accidental/tie reading.
    if sym_w is not None and staves:
        bare_l = layers['bare'] > 0
        stems_l = layers['stems'] > 0
        holes_l = layers['holes'] > 0
        bh, bw = bare_l.shape
        all_rest_boxes = rests + (blocks if REST_HEADS else [])
        rx, ry = max(3, int(round(0.45 * space))), max(3, int(round(0.35 * space)))
        orphan_probes = []
        for st_i, staff in enumerate(staves):
            st_heads = [h for h in heads if h['staff'] == st_i]
            owned_up = [float(s['x']) for h in st_heads for s in h['stems'] if s['direction'] == 'up']
            owned_dn = [float(s['x']) for h in st_heads for s in h['stems'] if s['direction'] == 'down']
            bar_xs = bars.get(st_i, [])
            mid_y = staff['rows'][2]
            for sk_i, stroke in enumerate(layers['strokes']):
                is_slim = bool(stroke.get('slim'))
                if not is_slim:
                    # Allow short/beamed stems whose max width was inflated by touching notehead/beam,
                    # provided >= 0.75*space rows (>= 33% of stroke) remain thin stem thickness (<= 0.35*space).
                    sl_l, sl_r = stroke.get('left'), stroke.get('right')
                    if sl_l is None or sl_r is None or len(sl_l) == 0:
                        continue
                    thin_mask = (np.asarray(sl_l) + np.asarray(sl_r)) <= max(4, int(round(0.35 * space)))
                    if int(thin_mask.sum()) < max(8, int(round(0.75 * space))) or float(thin_mask.mean()) < 0.33:
                        continue
                sx = float(stroke['x'])
                if sx <= ends[st_i] + 0.3 * space or sx > staff['x1'] + 0.5 * space:
                    continue
                y0, y1 = int(stroke['y0']), int(stroke['y1'])
                slen = y1 - y0 + 1
                if slen < 1.8 * space:
                    continue
                # Skip italic 'f' dynamic strokes (leaning + crossbar) and broken/liquid-paper ghost strokes.
                if _f_cross(stroke, space):
                    continue
                sk_xs = stroke.get('xs')
                sxi = int(round(sx))
                straight_fill = float(bare_l[max(0, y0):min(bh, y1 + 1), max(0, sxi - 1):min(bw, sxi + 2)].any(axis=1).mean())
                if sk_xs is not None and len(sk_xs) == slen:
                    ys_idx = np.arange(max(0, y0), min(bh, y1 + 1))
                    xs_idx = np.clip(np.asarray(sk_xs[ys_idx - y0], dtype=int), 1, bw - 2)
                    stem_fill = float((bare_l[ys_idx, xs_idx - 1] | bare_l[ys_idx, xs_idx] | bare_l[ys_idx, xs_idx + 1]).mean())
                    if not is_slim:
                        stem_fill = max(stem_fill, straight_fill)
                else:
                    stem_fill = straight_fill
                if stem_fill < 0.80:
                    continue
                if y1 < staff['rows'][0] - 2.5 * space or y0 > staff['rows'][4] + 2.5 * space:
                    continue
                if any(abs(sx - bx) <= 0.45 * space for bx in bar_xs):
                    continue
                # Skip system-spanning vertical lines crossing another staff.
                if any(j != st_i and m['system'] == staff['system'] and y0 <= m['rows'][4] and y1 >= m['rows'][0]
                       for j, m in enumerate(staves)):
                    continue
                for direction, owned_dir, sgn in (('up', owned_up, -1.0), ('down', owned_dn, 1.0)):
                    if any(abs(sx - ox) <= 0.45 * space for ox in owned_dir):
                        continue
                    ys = []
                    y_lo_g = (y0 - 0.55 * space) if direction == 'down' else (y0 - 0.15 * space)
                    y_hi_g = (y1 + 0.55 * space) if direction == 'up' else (y1 + 0.15 * space)
                    for pl_i in range(-6, 7):
                        py_g = mid_y - 0.5 * pl_i * space
                        if y_lo_g <= py_g <= y_hi_g:
                            ys.append(py_g)
                    ys.append(float(y1) - 0.45 * space if direction == 'up' else float(y0) + 0.45 * space)
                    uys: list[float] = []
                    for py in ys:
                        if all(abs(py - u) > 0.30 * space for u in uys):
                            uys.append(py)
                    if sk_xs is not None and len(sk_xs) == slen:
                        end_seg = sk_xs[:min(20, slen)] if direction == 'up' else sk_xs[-min(20, slen):]
                        sx_end = float(np.median(end_seg))
                    else:
                        sx_end = sx
                    for py in uys:
                        if direction == 'up' and py - y0 < 1.5 * space:
                            continue
                        if direction == 'down' and y1 - py < 1.5 * space:
                            continue
                        past_tip = (py > y1 + 0.15 * space) if direction == 'up' else (py < y0 - 0.15 * space)
                        if sk_xs is not None and len(sk_xs) == slen:
                            row_off = max(0, min(slen - 1, int(round(py)) - y0))
                            sx_row = float(sk_xs[row_off])
                            sx_local = sx_row if abs(sx_row - sx_end) <= 0.25 * space else sx_end
                        else:
                            sx_local = sx
                        cx = sx_local + sgn * 0.55 * space
                        if cx < 4 or cx >= bw - 4:
                            continue
                        pl = pitch_place(staff, py)
                        if abs(pl) > 6.2:
                            continue
                        # Nearest-staff ownership check (never steal a notehead from an adjacent staff).
                        d_own = abs(py - mid_y)
                        if any(j != st_i and abs(py - m['rows'][2]) < d_own for j, m in enumerate(staves)):
                            continue
                        if any(abs(h['cx'] - cx) <= 0.85 * space and abs(h['cy'] - py) <= 0.70 * space for h in heads):
                            continue
                        if TIMES and any(sign['x0'] - 0.2 * space <= cx <= sign['x1'] + 0.2 * space for sign in times.get(st_i, [])):
                            continue
                        if any(sign['staff'] == st_i and sign['x0'] - 0.2 * space <= cx <= sign['x1'] + 0.2 * space
                               and sign['top'] - 0.3 * space <= py <= sign['bottom'] + 0.3 * space for sign in at_bars):
                            continue
                        iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                        ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                        if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                            continue
                        ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
                        col_cov = float(ns.any(axis=0).mean())
                        if float(ns.mean()) < 0.14 or col_cov < 0.65:
                            continue
                        orphan_probes.append((st_i, sk_i, direction, sx_local, y0, y1, cx, py, col_cov, is_slim and not past_tip))
        if orphan_probes:
            op_probs = classify.classify_points(layers, [(p[0], p[6], p[7]) for p in orphan_probes], sym_w)
            by_stroke: dict[tuple[int, int], list[tuple[float, int, tuple, np.ndarray]]] = {}
            ink_l = layers['ink'] > 0
            crx, cry = max(2, int(round(0.28 * space))), max(2, int(round(0.22 * space)))
            for p, pr in zip(orphan_probes, op_probs):
                top_cls = int(pr.argmax())
                score = float(pr[top_cls])
                is_slim_p = p[9]
                if top_cls not in (0, 1) or score < (0.94 if is_slim_p else 0.985):
                    continue
                # Verify tight central core on raw ink (preserving staff lines so on-line filled heads stay dark)
                # and rank by core contrast so actual noteheads always beat midpoints between 3rd-interval chords.
                cy_c, cx_c = int(round(p[7])), int(round(p[6]))
                cy0, cy1 = max(0, cy_c - cry), min(bh, cy_c + cry + 1)
                cx0, cx1 = max(0, cx_c - crx), min(bw, cx_c + crx + 1)
                if cy1 - cy0 < 3 or cx1 - cx0 < 3:
                    continue
                core_ink = float((ink_l[cy0:cy1, cx0:cx1] & (~stems_l[cy0:cy1, cx0:cx1])).mean())
                col_cov = p[8]
                if not is_slim_p and col_cov < 0.80:
                    continue
                min_core = 0.50 if (is_slim_p and score >= 0.98 and col_cov >= 0.85) else 0.65
                if top_cls == 0 and core_ink < min_core:
                    continue
                if top_cls == 1 and core_ink > (0.48 if is_slim_p else 0.45):
                    continue
                rank = score + (0.08 * core_ink if top_cls == 0 else -0.15 * core_ink)
                by_stroke.setdefault((p[0], p[1]), []).append((rank, top_cls, p, pr))
            hw = max(4, int(round(0.55 * space)))
            hh = max(4, int(round(0.45 * space)))
            added_orphans = []
            for key_sk, items in by_stroke.items():
                items.sort(key=lambda item: item[0], reverse=True)
                kept_sk: list[tuple[str, float, float]] = []
                for score, top_cls, (st_i, sk_i, direction, sx, y0, y1, cx, py, _cc, _sl), pr in items:
                    if any((d == direction and abs(py - ky) < 0.85 * space)
                           or (d != direction and abs(py - ky) < 0.55 * space)
                           for d, kx, ky in kept_sk):
                        continue
                    if any(abs(oh['cx'] - cx) <= 0.85 * space and abs(oh['cy'] - py) <= 0.70 * space
                           for oh in added_orphans if oh['staff'] == st_i):
                        continue
                    is_hollow = top_cls == 1
                    cy_use = py
                    hole_share = 0.0
                    if is_hollow:
                        hy0, hy1 = max(0, int(round(py)) - hh), min(bh, int(round(py)) + hh + 1)
                        hx0, hx1 = max(0, int(round(cx)) - hw), min(bw, int(round(cx)) + hw + 1)
                        hpatch = holes_l[hy0:hy1, hx0:hx1]
                        h_area = int(hpatch.sum())
                        if h_area >= max(4, int(round(0.06 * space * space))):
                            ys_h = np.nonzero(hpatch)[0]
                            cy_h = hy0 + float(ys_h.mean())
                            if abs(cy_h - py) <= 0.35 * space:
                                cy_use = cy_h
                            hole_share = float(h_area) / max(1.0, (hy1 - hy0) * (hx1 - hx0))
                        else:
                            hole_share = 0.16
                    staff = staves[st_i]
                    pl_use = pitch_place(staff, cy_use)
                    if abs(pl_use) > 6.2:
                        continue
                    cand = {
                        'x0': max(0, int(round(cx)) - hw),
                        'x1': min(bw - 1, int(round(cx)) + hw),
                        'y0': max(0, int(round(cy_use)) - hh),
                        'y1': min(bh - 1, int(round(cy_use)) + hh),
                        'cx': float(cx),
                        'cy': float(cy_use),
                        'staff': st_i,
                        'staff_ref': staff,
                        'place': float(pl_use),
                        'hollow': is_hollow,
                        'hole': hole_share,
                        'stems': [{'direction': direction, 'x': int(round(sx)),
                                   'end': int(y0 if direction == 'up' else y1),
                                   'length': float(abs(cy_use - (y0 if direction == 'up' else y1))),
                                   'orphan_symnet': True}],
                        'tails': {},
                        'mark': None,
                        'core': None,
                        'alt': None,
                        'symnet': pr,
                        'from_orphan_stem': True,
                    }
                    if in_rest(cand, all_rest_boxes, space):
                        continue
                    kept_sk.append((direction, cx, cy_use))
                    added_orphans.append(cand)
            if added_orphans:
                heads.extend(added_orphans)
        # Fix G2: High-confidence SymNet orphan-head recovery for broken/faded stems aligned with an active system column.
        ink_l = layers['ink'] > 0
        sys_xs: dict[int, list[float]] = {}
        for h in heads:
            sys_xs.setdefault(staves[h['staff']]['system'], []).append(float(h['cx']))
        g2_cands = []
        for mark in orphans:
            st_i = mark['staff']
            staff = staves[st_i]
            cx, cy = float(mark['cx']), float(mark['cy'])
            if cx <= ends[st_i] + 0.3 * space or cx > staff['x1'] + 0.3 * space:
                continue
            mw, mh = mark['x1'] - mark['x0'] + 1, mark['y1'] - mark['y0'] + 1
            if not (0.55 * space <= mw <= 1.65 * space and 0.55 * space <= mh <= 1.35 * space):
                continue
            if abs(float(mark['place'])) > 5.5:
                continue
            if any(abs(h['cx'] - cx) <= 0.85 * space and abs(h['cy'] - cy) <= 0.70 * space
                   for h in heads if h['staff'] == st_i):
                continue
            if in_rest(mark, all_rest_boxes, space):
                continue
            if TIMES and any(sign['x0'] - 0.2 * space <= cx <= sign['x1'] + 0.2 * space for sign in times.get(st_i, [])):
                continue
            if any(sign['staff'] == st_i and sign['x0'] - 0.2 * space <= cx <= sign['x1'] + 0.2 * space
                   and sign['top'] - 0.3 * space <= cy <= sign['bottom'] + 0.3 * space for sign in at_bars):
                continue
            if not any(abs(cx - ox) <= 0.75 * space for ox in sys_xs.get(staff['system'], ())):
                continue
            g2_cands.append(mark)
        if g2_cands:
            g2_probs = classify.classify_points(layers, [(m['staff'], float(m['cx']), float(m['cy'])) for m in g2_cands], sym_w)
            g2_added = []
            for mark, pr in zip(g2_cands, g2_probs):
                top_cls = int(pr.argmax())
                score = float(pr[top_cls])
                if top_cls not in (0, 1) or score < 0.990:
                    continue
                if any(abs(o['cx'] - mark['cx']) <= 0.85 * space and abs(o['cy'] - mark['cy']) <= 0.70 * space
                       for o in g2_added if o['staff'] == mark['staff']):
                    continue
                cand = dict(mark)
                cand['staff_ref'] = staves[mark['staff']]
                cand['hollow'] = (top_cls == 1)
                if cand['hollow'] and not cand.get('hole'):
                    cand['hole'] = 0.16
                cand['symnet'] = pr
                cand['tails'] = {}
                cand['from_symnet_orphan'] = True
                g2_added.append(cand)
            # Assign stems to recovered orphans by chord relationship or staff position.
            for cand in g2_added:
                st_i = cand['staff']
                cx, cy = float(cand['cx']), float(cand['cy'])
                same_col = [o for o in heads + g2_added
                            if o is not cand and o['staff'] == st_i and abs(float(o['cx']) - cx) <= 0.55 * space]
                if same_col:
                    direction = 'up' if cy < min(float(o['cy']) for o in same_col) else 'down'
                else:
                    direction = 'up' if float(cand['place']) < 0 else 'down'
                sx_s = int(round(cand['x1'] if direction == 'up' else cand['x0']))
                end_s = int(round(cy - 2.5 * space if direction == 'up' else cy + 2.5 * space))
                cand['stems'] = [{'direction': direction, 'x': sx_s, 'end': end_s,
                                  'length': 2.5 * space, 'lost': True}]
            if g2_added:
                heads.extend(g2_added)
        # Milestone H2A-1: Handwritten floating / detached / short / gapped stem notehead recovery.
        # Recovers small/flat handwritten heads (e.g. F. Karam tiny circles with centered floating stems,
        # Kazan broken/gapped photocopy stems) confirmed by SymNet + real slim vertical stem ink.
        bare_l = layers['bare'] > 0
        bh, bw = bare_l.shape
        head_mark_ids = {h.get('mark') for h in heads if h.get('mark') is not None}
        stem_tips_by_st: dict[int, list[tuple[float, float]]] = {}
        owned_stems_by_st: dict[int, list[tuple[float, float, float, float, float]]] = {}
        whole_boxes_by_st: dict[int, list[tuple[float, float, float, float]]] = {}
        for h in heads:
            st_h = h['staff']
            if not h['stems']:
                whole_boxes_by_st.setdefault(st_h, []).append(
                    (float(h['x0']), float(h['y0']), float(h['x1']), float(h['y1']))
                )
            for s in h['stems']:
                sx_h, ey_h = float(s['x']), float(s['end'])
                stem_tips_by_st.setdefault(st_h, []).append((sx_h, ey_h))
                owned_stems_by_st.setdefault(st_h, []).append(
                    (sx_h, min(float(h['cy']), ey_h), max(float(h['cy']), ey_h), float(h['cx']), float(h['cy']))
                )

        def _find_floating_stem(mark: dict, st_i: int) -> dict | None:
            x0_s = max(1, int(round(mark['x0'] - 0.30 * space)))
            x1_s = min(bw - 2, int(round(mark['x1'] + 0.30 * space)))
            if x1_s <= x0_s:
                return None
            bar_xs_s = bars.get(st_i, ())
            owned_s = owned_stems_by_st.get(st_i, ())
            whole_s = whole_boxes_by_st.get(st_i, ())
            max_gap = max(3, int(round(1.00 * space)))
            max_reach = int(round(3.8 * space))
            break_tol = max(2, int(round(0.20 * space)))
            max_slim_w = int(0.45 * space)
            word_list = [wb for wb in (words or ()) if wb['x0'] <= x1_s and wb['x1'] >= x0_s]
            best_s = None
            for direction, sgn in (('up', -1), ('down', 1)):
                y_start = int(mark['y0']) if direction == 'up' else int(mark['y1'])
                for x in range(x0_s, x1_s + 1, 2):
                    if any(abs(x - bx) <= 0.35 * space for bx in bar_xs_s):
                        continue
                    w_spans = [(wb['top'], wb['bottom']) for wb in word_list if wb['x0'] <= x <= wb['x1']]
                    y_hit = None
                    for d in range(1, max_gap + 1):
                        yy = y_start + sgn * d
                        if not (0 <= yy < bh):
                            break
                        if bare_l[yy, x]:
                            y_hit = yy
                            break
                    if y_hit is None:
                        continue
                    if w_spans and any(wt <= y_hit <= wb_ for wt, wb_ in w_spans):
                        continue
                    yy = y_hit
                    gap = 0
                    slim_n = 0
                    tot_n = 0
                    end_y = y_hit
                    while 0 <= yy < bh and abs(yy - y_start) <= max_reach:
                        if w_spans and any(wt <= yy <= wb_ for wt, wb_ in w_spans):
                            break
                        if bare_l[yy, x] or bare_l[yy, x - 1] or bare_l[yy, x + 1]:
                            gap = 0
                            tot_n += 1
                            end_y = yy
                            # Bounded horizontal run width check (avoids scanning full staff width).
                            lx = x
                            while lx > 0 and x - lx <= max_slim_w and bare_l[yy, lx - 1]:
                                lx -= 1
                            rx_r = x
                            while rx_r + 1 < bw and rx_r - lx <= max_slim_w and bare_l[yy, rx_r + 1]:
                                rx_r += 1
                            if rx_r - lx + 1 <= max_slim_w:
                                slim_n += 1
                        else:
                            gap += 1
                            if gap > break_tol:
                                break
                        yy += sgn
                    seg_len = abs(end_y - y_hit) + 1
                    if seg_len < 0.65 * space or slim_n < 0.55 * space or slim_n < 0.55 * max(1, tot_n):
                        continue
                    # Do not steal an already-owned stem unless this mark is a genuine vertical chord partner.
                    seg_top, seg_bot = min(y_hit, end_y), max(y_hit, end_y)
                    stolen = False
                    for ox, oy0, oy1, hcx, hcy in owned_s:
                        if abs(x - ox) <= 0.35 * space and seg_top <= oy1 + 0.3 * space and seg_bot >= oy0 - 0.3 * space:
                            if not (abs(float(mark['cx']) - hcx) <= 0.55 * space and abs(float(mark['cy']) - hcy) >= 0.70 * space):
                                stolen = True
                                break
                    if stolen:
                        continue
                    # Do not treat the curved rim of an existing stemless whole note as a floating stem.
                    if whole_s and any(
                        wx0 - 0.25 * space <= x <= wx1 + 0.25 * space
                        and seg_top <= wy1 + 0.20 * space and seg_bot >= wy0 - 0.20 * space
                        for wx0, wy0, wx1, wy1 in whole_s
                    ):
                        continue
                    gap_d = abs(y_hit - y_start)
                    rank_s = seg_len - 0.8 * gap_d
                    if best_s is None or rank_s > best_s[0]:
                        best_s = (rank_s, direction, x, end_y, seg_len, gap_d)
            if best_s is None:
                return None
            _, direction, sx, ey, _sl, _gd = best_s
            return {'direction': direction, 'x': int(sx), 'end': int(ey),
                    'length': float(abs(float(mark['cy']) - ey)), 'lost': True, 'floating': True}

        h2_cands: list[tuple[int, int, dict, dict]] = []
        for idx_m, mark in enumerate(symbols['marks']):
            if idx_m in head_mark_ids or mark.get('tail_of') is not None:
                continue
            if mark.get('kind') in ('beam', 'loop'):
                continue
            if _symbols_mod._in_words(layers, mark):
                continue
            cx_m, cy_m = float(mark['cx']), float(mark['cy'])
            st_i = _symbols_mod._staff_of(layers, cx_m, cy_m)
            if st_i is None:
                continue
            staff = staves[st_i]
            if cx_m <= ends[st_i] + 0.3 * space or cx_m > staff['x1'] + 0.3 * space:
                continue
            pl_m = pitch_place(staff, cy_m)
            if abs(pl_m) > 6.2:
                continue
            if abs(pl_m) > 5.5 and not _symbols_mod._on_ledger(layers, mark):
                continue
            mw, mh = mark['x1'] - mark['x0'] + 1, mark['y1'] - mark['y0'] + 1
            if not (0.38 * space <= mw <= 1.75 * space and 0.36 * space <= mh <= 1.45 * space):
                continue
            if any(abs(cx_m - bx) <= 0.35 * space for bx in bars.get(st_i, ())):
                continue
            if any(abs(float(h['cx']) - cx_m) <= 0.75 * space and abs(float(h['cy']) - cy_m) <= 0.60 * space
                   for h in heads if h['staff'] == st_i):
                continue
            # Never recover a beam/flag piece sitting at the far tip of an existing head's stem.
            if any(abs(cx_m - tx) <= 0.45 * space and abs(cy_m - ty) <= 0.65 * space
                   for tx, ty in stem_tips_by_st.get(st_i, ())):
                continue
            if in_rest({'x0': mark['x0'], 'x1': mark['x1'], 'y0': mark['y0'], 'y1': mark['y1'],
                        'cx': cx_m, 'cy': cy_m, 'staff': st_i}, all_rest_boxes, space):
                continue
            if TIMES and any(sign['x0'] - 0.2 * space <= cx_m <= sign['x1'] + 0.2 * space for sign in times.get(st_i, [])):
                continue
            if any(sign['staff'] == st_i and sign['x0'] - 0.2 * space <= cx_m <= sign['x1'] + 0.2 * space
                   and sign['top'] - 0.3 * space <= cy_m <= sign['bottom'] + 0.3 * space for sign in at_bars):
                continue
            fstem = _find_floating_stem(mark, st_i)
            if fstem is not None:
                h2_cands.append((idx_m, st_i, mark, fstem))
        if h2_cands:
            h2_probs = classify.classify_points(
                layers, [(st_i, float(m['cx']), float(m['cy'])) for _, st_i, m, _ in h2_cands], hand_w or sym_w
            )
            h2_scored: list[tuple[float, int, int, int, dict, dict, np.ndarray]] = []
            for (idx_m, st_i, mark, fstem), pr in zip(h2_cands, h2_probs):
                top_cls = int(pr.argmax())
                score = float(pr[top_cls])
                p_head = float(pr[0] + pr[1])
                if top_cls not in (0, 1):
                    continue
                if mark.get('kind') in ('sharp', 'flat', 'natural') and (p_head < 0.97 or float(pr[9:12].sum()) > 0.02):
                    continue
                if score < 0.90 and p_head < 0.94:
                    continue
                h2_scored.append((p_head, top_cls, idx_m, st_i, mark, fstem, pr))
            h2_scored.sort(key=lambda item: item[0], reverse=True)
            h2_added: list[dict] = []
            for _ph, top_cls, idx_m, st_i, mark, fstem, pr in h2_scored:
                cx_m, cy_m = float(mark['cx']), float(mark['cy'])
                if any(abs(float(o['cx']) - cx_m) <= 0.70 * space and abs(float(o['cy']) - cy_m) <= 0.60 * space
                       for o in h2_added if o['staff'] == st_i):
                    continue
                is_hollow = top_cls == 1
                cy_use = float(mark['hole_cy']) if (is_hollow and mark.get('hole_cy') is not None) else cy_m
                staff = staves[st_i]
                pl_use = pitch_place(staff, cy_use)
                if abs(pl_use) > 6.2 or abs(pl_use - round(pl_use)) > 0.33:
                    continue
                cand = {
                    'x0': mark['x0'], 'y0': mark['y0'], 'x1': mark['x1'], 'y1': mark['y1'],
                    'cx': cx_m, 'cy': cy_use, 'staff': st_i, 'staff_ref': staff,
                    'place': float(pl_use), 'hollow': is_hollow,
                    'hole': max(float(mark.get('hole', 0.0)), 0.16 if is_hollow else 0.0),
                    'stems': [fstem], 'tails': {}, 'mark': idx_m, 'blob': mark.get('blob'),
                    'core': _symbols_mod.core_light(layers, mark), 'alt': None,
                    'symnet': pr, 'from_floating_stem': True, 'net_flip': True,
                }
                h2_added.append(cand)
            if h2_added:
                heads.extend(h2_added)
                head_mark_ids.update(h['mark'] for h in h2_added if h.get('mark') is not None)

        # Milestone H2A-2: Stemless reciting-tone chant filled-oval recovery (e.g. Russian/Spanish Obikhod chant
        # pages with breves and stemless filled cadence chords, where stemmed heads are nearly absent).
        stemmed_per_st = sum(1 for h in heads if h['stems']) / max(1, len(staves))
        if len(staves) >= 2 and stemmed_per_st < 4.5:
            ch_cands: list[tuple[int, int, dict]] = []
            for idx_m, mark in enumerate(symbols['marks']):
                if idx_m in head_mark_ids or mark.get('tail_of') is not None:
                    continue
                if mark.get('kind') in ('beam', 'loop', 'sharp', 'flat', 'natural'):
                    continue
                if _symbols_mod._in_words(layers, mark):
                    continue
                cx_m, cy_m = float(mark['cx']), float(mark['cy'])
                st_i = _symbols_mod._staff_of(layers, cx_m, cy_m)
                if st_i is None:
                    continue
                staff = staves[st_i]
                if cx_m <= ends[st_i] + 0.3 * space or cx_m > staff['x1'] + 0.3 * space:
                    continue
                pl_m = pitch_place(staff, cy_m)
                if abs(pl_m) > 6.2:
                    continue
                mw, mh = mark['x1'] - mark['x0'] + 1, mark['y1'] - mark['y0'] + 1
                if not (0.65 * space <= mw <= 1.85 * space and 0.45 * space <= mh <= 1.35 * space):
                    continue
                if any(abs(cx_m - bx) <= 0.35 * space for bx in bars.get(st_i, ())):
                    continue
                if any(abs(float(h['cx']) - cx_m) <= 0.75 * space and abs(float(h['cy']) - cy_m) <= 0.60 * space
                       for h in heads if h['staff'] == st_i):
                    continue
                if in_rest({'x0': mark['x0'], 'x1': mark['x1'], 'y0': mark['y0'], 'y1': mark['y1'],
                            'cx': cx_m, 'cy': cy_m, 'staff': st_i}, all_rest_boxes, space):
                    continue
                ch_cands.append((idx_m, st_i, mark))
            min_ch = max(8, int(0.6 * len(heads)))
            if len(ch_cands) >= min_ch:
                ch_probs = classify.classify_points(
                    layers, [(st_i, float(m['cx']), float(m['cy'])) for _, st_i, m in ch_cands], hand_w or sym_w
                )
                ch_hits = [
                    (float(pr[0]), idx_m, st_i, mark, pr)
                    for (idx_m, st_i, mark), pr in zip(ch_cands, ch_probs)
                    if int(pr.argmax()) == 0 and float(pr[0]) >= 0.72
                ]
                if len(ch_hits) >= min_ch:
                    ch_hits.sort(key=lambda item: item[0], reverse=True)
                    ch_added: list[dict] = []
                    for _p0, idx_m, st_i, mark, pr in ch_hits:
                        cx_m, cy_m = float(mark['cx']), float(mark['cy'])
                        if any(abs(float(o['cx']) - cx_m) <= 0.70 * space and abs(float(o['cy']) - cy_m) <= 0.60 * space
                               for o in ch_added if o['staff'] == st_i):
                            continue
                        staff = staves[st_i]
                        ch_added.append({
                            'x0': mark['x0'], 'y0': mark['y0'], 'x1': mark['x1'], 'y1': mark['y1'],
                            'cx': cx_m, 'cy': cy_m, 'staff': st_i, 'staff_ref': staff,
                            'place': float(pitch_place(staff, cy_m)), 'hollow': False, 'hole': 0.0,
                            'stems': [], 'tails': {}, 'mark': idx_m, 'blob': mark.get('blob'),
                            'core': _symbols_mod.core_light(layers, mark), 'alt': None,
                            'symnet': pr, 'chant_stemless': True,
                        })
                    for cand in ch_added:
                        st_i = cand['staff']
                        cx_m, cy_m = cand['cx'], cand['cy']
                        same_col = [o for o in ch_added
                                    if o is not cand and o['staff'] == st_i and abs(o['cx'] - cx_m) <= 0.60 * space]
                        if same_col:
                            direction = 'up' if cy_m < min(o['cy'] for o in same_col) else 'down'
                        else:
                            direction = 'up' if cand['place'] < 0 else 'down'
                        sx_s = int(round(cand['x1'] if direction == 'up' else cand['x0']))
                        ey_s = int(round(cy_m - 2.5 * space if direction == 'up' else cy_m + 2.5 * space))
                        cand['stems'] = [{'direction': direction, 'x': sx_s, 'end': ey_s,
                                          'length': 2.5 * space, 'lost': True, 'chant_stemless': True}]
                    heads.extend(ch_added)
    # A stem ends where the words begin.
    cut_stems(layers, heads, words)
    # Drop orphan-stem candidates whose stem was actually a lyric stroke clipped short by cut_stems().
    heads = [
        head for head in heads
        if not head.get('from_orphan_stem')
        or any(abs(float(head['cy']) - float(s['end'])) >= 1.45 * space for s in head['stems'])
    ]
    # A stem that stops short of a staff line, which a slur along it keeps in the ink, ends before the line.
    line_gap_stems(layers, heads)
    # A stem that breaks off before its beam ends at the beam.
    broken_stems(layers, heads)
    count_tails(layers, heads)
    loops_have_flags(layers, heads)
    # A hollow mark whose inside stands upright is the loop of a flag or the room of a double bar line, no head.
    heads = without_upright_holes(layers, heads)
    heads = without_flag_loops(heads, space)
    heads = without_flat_cells(layers, heads)
    heads = without_clip_cells(layers, heads)
    heads = without_grey_marks(layers, heads)
    heads = without_flag_trails(layers, heads)
    heads = without_flag_curls(heads, space)
    heads = without_flag_strokes(heads, space)
    heads = without_stem_end_marks(layers, heads)
    heads = without_top_loops(layers, heads)
    heads = without_far_marks(layers, heads)
    heads = without_stem_spans(layers, heads)
    heads = without_beam_pieces(layers, heads)
    heads = without_bow_middles(layers, heads)
    # A mark that hangs on a line of the system is a head only by its own shape: no stem goes on through the next staff.
    heads = without_line_marks(layers, heads, bars)
    # The letters of the dynamics: the paper between the two letters of an ff is no head, and the bowl of a p is no
    # whole note.
    heads = without_f_marks(layers, heads)
    heads = without_p_bowls(layers, heads)
    # A letter of a row of words beside the staff (a heading, a short row right over the staff) is no whole note.
    heads = without_row_letters(layers, heads)
    heads = without_stem_meets(layers, heads)
    # A column of printed dots is no head: its top dot was read with the others as its stem.
    heads = without_dot_columns(layers, heads)
    # A grace note is no note of the bar: the marks that were read from it go, and it is written before the next note
    # of its staff (scorereader.symbols.GRACE).
    heads, graces = grace_notes(layers, heads)
    # A fermata is no note: the thick middle of its arc was read as a flat head, with an arm of the arc as its stem.
    holds = fermatas(layers)
    heads = [head for head in heads if not on_fermata(head, holds, space)]
    # A whole note that touches the half note of another voice keeps no stem of that note.
    chord_wholes(layers, heads)
    dots(layers, heads)
    # A whole note without a dot keeps no stem of the dotted half notes that it touches.
    dotless_wholes(layers, heads)
    # The notes under the bracket of a triplet are two thirds as long as they are drawn.
    triplets = mark_triplets(layers, heads)
    # A sharp, a flat or a natural before a head changes that note. Two readers look for it: the strokes of the sign
    # (a thin sign of a hand), and its thick mark (a printed sign).
    found = []
    if 'strokes' in SIGNS:
        for index in range(len(staves)):
            for sign in note_signs(layers, index, heads, ends[index], staff_bars=bars.get(index)):
                if any(time['x0'] - 0.2 * space <= (sign['x0'] + sign['x1']) / 2 <= time['x1'] + 0.2 * space
                       for time in times.get(index, [])):
                    continue
                sign['head']['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
                found.append(sign)
        gone = {id(head) for sign in found for head in sign['drop']} - {id(sign['head']) for sign in found}
        heads = [head for head in heads if id(head) not in gone]
        for sign in at_bars:
            if any(sign['head'] is head for head in heads):
                sign['head']['sign'] = {'flat': -1, 'natural': 0}[sign['kind']]
                found.append(sign)
    if 'marks' in SIGNS:
        for head in heads:
            for sign in symbols['signs']:
                if sign['staff'] == head['staff'] and 0 <= head['x0'] - sign['x1'] <= 1.5 * space \
                        and abs(sign['place'] - head['place']) <= 1.0 and sign['x0'] > ends[head['staff']]:
                    head['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
    slit_page(heads)
    # Local offline neural verification (SymNet) before tie reading and barline restoration so
    # phantom tie-crossing marks do not block barline ties or suppress true barlines.
    if sym_w is not None and heads:
        pts = [(h['staff'], float(h['cx']), float(h['cy'])) for h in heads]
        probs_all = classify.classify_points(layers, pts, sym_w)
        kept_heads = []
        hand_rescue: list[dict] = []
        open_drop_ids: set[int] = set()
        for head, probs in zip(heads, probs_all):
            if (head.get('from_floating_stem') or head.get('chant_stemless')) and head.get('symnet') is not None:
                kept_heads.append(head)
                continue
            head['symnet'] = probs
            p_head = float(probs[0] + probs[1] + probs[2] + probs[3])
            p_filled, p_hollow = float(probs[0]), float(probs[1])
            p_whole, p_breve = float(probs[2]), float(probs[3])
            # Reject high-confidence non-heads (dynamics, rests, fermatas, bar-crossing marks).
            # Protect stemmed hollow heads with normal interior holes (0.15 <= hole <= 0.50;
            # giant >0.50 cells between adjacent heads or stems must defer to SymNet).
            hole = float(head.get('hole', 0.0) or 0.0)
            top_cls = int(probs.argmax())
            p_top = float(probs[top_cls])
            strong_hollow = bool(head['stems'] and head['hollow'] and 0.15 <= hole <= 0.50)
            # Reject phantom hollow heads whose only stem is a missed system-spanning barline reaching another staff's outer line.
            if head['hollow'] and len(head['stems']) == 1:
                stm0 = head['stems'][0]
                if float(stm0.get('length', 0.0)) >= 8.5 * space:
                    s_cur = staves[head['staff']]
                    s_sys = s_cur['system']
                    s_end = float(stm0['end'])
                    is_sys_bar = any(
                        m is not s_cur and m['system'] == s_sys and (
                            (stm0['direction'] == 'up' and abs(s_end - m['rows'][0]) <= 0.65 * space)
                            or (stm0['direction'] == 'down' and abs(s_end - m['rows'][4]) <= 0.65 * space)
                        )
                        for m in staves
                    )
                    if is_sys_bar:
                        continue
            if head.get('lean_stemless') and (p_hollow + p_whole) < 0.90:
                continue
            if head.get('from_hole') and (p_hollow + p_whole) < 0.08:
                continue
            if head.get('open_symnet'):
                if head['stems']:
                    if p_hollow < 0.96 or p_filled > 0.02:
                        continue
                else:
                    if p_whole < 0.96 or p_hollow > 0.03 or p_filled > 0.02:
                        continue
                for rep_o in head.get('open_symnet_replaces') or ():
                    open_drop_ids.add(id(rep_o))
            if head['cx'] > staves[head['staff']]['x1'] and abs(head['place']) > 6.0:
                continue
            if not head['hollow'] and (head['y1'] - head['y0'] + 1) <= 0.62 * space and p_head < 0.78:
                if hand_w is not None and head['stems']:
                    hand_rescue.append(head)
                continue
            if p_head < 0.02 and top_cls >= 4 and p_top >= 0.90:
                continue
            if not strong_hollow and ((top_cls == 18 and p_top >= 0.85 and p_head < 0.15)
                                      or (p_head < 0.12 and top_cls >= 4 and p_top >= 0.85)):
                if hand_w is not None and not head['hollow'] and head['stems']:
                    hand_rescue.append(head)
                continue
            if not head.get('dot'):
                if strong_hollow:
                    if (p_head < 0.015
                            or (top_cls >= 4 and p_top >= 0.85 and p_head < 0.08)
                            or (top_cls in classify.REST_IDS and p_top >= 0.55 and p_head < 0.06)):
                        continue
                elif p_head < 0.05 or (top_cls >= 4 and p_head < 0.36 and p_top > p_head):
                    if hand_w is not None and not head['hollow'] and head['stems']:
                        hand_rescue.append(head)
                    continue
            # Flip filled <-> hollow on stemmed heads only when visual ink cues do not contradict SymNet.
            if head['stems']:
                has_tails = any(head.get('tails', {}).values()) or bool(head.get('flag_ink'))
                if head['hollow']:
                    if (len(head['stems']) == 1 and not has_tails
                            and p_whole >= 0.96 and p_hollow <= 0.03 and p_filled <= 0.02
                            and not any(
                                other is not head and other['staff'] == head['staff']
                                and any(
                                    os['direction'] == head['stems'][0]['direction']
                                    and abs(os['x'] - head['stems'][0]['x']) <= 0.25 * space
                                    for os in other['stems']
                                )
                                for other in heads
                            )):
                        # A whole note that grabbed a passing slur or barline stroke as a phantom stem.
                        head['stems'] = []
                        head['net_flip'] = True
                    elif has_tails and p_filled >= 0.85 and p_hollow <= 0.10:
                        head['hollow'] = False
                        head['net_flip'] = True
                    elif not has_tails and hole < 0.20 and p_filled >= 0.92 and p_hollow <= 0.05:
                        head['hollow'] = False
                        head['net_flip'] = True
                    elif not has_tails and hole < 0.28 and p_filled >= 0.98 and p_hollow <= 0.01:
                        head['hollow'] = False
                        head['net_flip'] = True
                    if not head['hollow']:
                        alt = head.get('alt')
                        if alt is not None and not head.get('ledgers') and abs(float(alt['mass'])) <= 4.6:
                            m_pl = float(alt['mass'])
                            if abs(float(head['place']) - m_pl) >= 0.35 and round(float(alt['box'])) == round(m_pl):
                                st_f = staves[head['staff']]
                                head['place'] = m_pl
                                head['cy'] = float(st_f['rows'][2] - 0.5 * st_f['space'] * m_pl)
                elif not has_tails and ((hole > 0.0 or head.get('slit')) and p_hollow >= 0.90 and p_filled <= 0.08
                                        or p_hollow >= 0.96 and p_filled <= 0.02):
                    head['hollow'] = True
                    head['net_flip'] = True
            elif head['hollow'] and p_hollow >= 0.92 and p_whole <= 0.03 and p_breve <= 0.03:
                # A dotted stemless hollow head classified as a half note had its stem lost;
                # undotted stemless hollow heads convert only in multi-column bars (protecting solo whole notes).
                if head.get('dot'):
                    head['half_stemless'] = True
                else:
                    head['half_stemless_multi'] = True
                head['net_flip'] = True
            kept_heads.append(head)
        if hand_rescue and hand_w is not None and hand_w is not sym_w:
            hr_pts = [(h['staff'], float(h['cx']), float(h['cy'])) for h in hand_rescue]
            hr_probs = classify.classify_points(layers, hr_pts, hand_w)
            for head, pr_h in zip(hand_rescue, hr_probs):
                # Rescue flat/slanted handwritten filled heads (e.g. Kazan flat dashes) rejected by clean-only SymNet.
                if int(pr_h.argmax()) == 0 and float(pr_h[0]) >= 0.94 and float(pr_h[18]) <= 0.03:
                    head['symnet'] = pr_h
                    kept_heads.append(head)
        if open_drop_ids:
            kept_heads = [head for head in kept_heads if id(head) not in open_drop_ids]
        # Reject hollow inter-head background cells (giant hole >= 0.52, low SymNet hollow < 0.85)
        # tightly sandwiched between two high-confidence (>= 0.95) same-pitch hollow neighbors.
        if len(kept_heads) >= 3:
            sand_drop: set[int] = set()
            for head in kept_heads:
                if not head['hollow']:
                    continue
                h_hole = float(head.get('hole', 0.0) or 0.0)
                hpr = head.get('symnet')
                if h_hole >= 0.52 and hpr is not None and float(hpr[1]) < 0.85:
                    has_left = any(
                        o is not head and o['staff'] == head['staff'] and o['hollow']
                        and abs(o['place'] - head['place']) <= 0.6
                        and 0 < head['cx'] - o['cx'] <= 1.35 * space
                        and head['x0'] - o['x1'] <= 0.25 * space
                        and o.get('symnet') is not None and float(o['symnet'][1]) >= 0.95
                        for o in kept_heads
                    )
                    has_right = has_left and any(
                        o is not head and o['staff'] == head['staff'] and o['hollow']
                        and abs(o['place'] - head['place']) <= 0.6
                        and 0 < o['cx'] - head['cx'] <= 1.35 * space
                        and o['x0'] - head['x1'] <= 0.25 * space
                        and o.get('symnet') is not None and float(o['symnet'][1]) >= 0.95
                        for o in kept_heads
                    )
                    if has_right:
                        sand_drop.add(id(head))
                        continue
                # Fix G3: Also drop a middle hollow overlap cell squeezed between two disjoint same-pitch hollow neighbors
                # whose total span is <= 1.50*space (three hollow heads cannot occupy 1.5 spaces horizontally at one pitch).
                left_n = [
                    o for o in kept_heads
                    if o is not head and o['staff'] == head['staff'] and o['hollow']
                    and o['cx'] < head['cx'] and head['x0'] <= o['x1'] + 2
                    and abs(o['place'] - head['place']) <= 0.75
                    and float(o.get('hole', 0.0) or 0.0) > h_hole
                ]
                right_n = [
                    o for o in kept_heads
                    if o is not head and o['staff'] == head['staff'] and o['hollow']
                    and o['cx'] > head['cx'] and head['x1'] >= o['x0'] - 2
                    and abs(o['place'] - head['place']) <= 0.75
                    and float(o.get('hole', 0.0) or 0.0) > h_hole
                ]
                if left_n and right_n and any(r['cx'] - l['cx'] <= 1.50 * space and l['x1'] <= r['x0'] + 2
                                              for l in left_n for r in right_n):
                    sand_drop.add(id(head))
            if sand_drop:
                kept_heads = [head for head in kept_heads if id(head) not in sand_drop]
        kept_ids = {id(h) for h in kept_heads}
        dropped_sym = [head for head in heads_at_f1 if id(head) not in kept_ids]
        heads = kept_heads

        # Dual-stem stacked-3rd mate recovery: when a single notehead carries BOTH up and down stems
        # because a touching 3rd-interval mate 1 staff space above or below was missed, verify dense
        # non-stem bare ink + >=0.96 matching-kind SymNet probability and split the two stems cleanly.
        bare_l = layers['bare'] > 0
        stems_l = layers['stems'] > 0
        bh, bw = bare_l.shape
        rx, ry = max(3, int(round(0.45 * space))), max(3, int(round(0.35 * space)))
        mate_cands = []
        for head in heads:
            up_stms = [s for s in head['stems'] if s['direction'] == 'up']
            dn_stms = [s for s in head['stems'] if s['direction'] == 'down']
            if not up_stms or not dn_stms:
                continue
            st_ref = staves[head['staff']]
            for sign in (-1, 1):
                py = float(head['cy']) + sign * space
                m_place = pitch_place(st_ref, py)
                if abs(m_place) > 5.5:
                    continue
                if any(other is not head and other['staff'] == head['staff']
                       and abs(other['cx'] - head['cx']) <= 0.65 * space
                       and abs(other['cy'] - py) <= 0.65 * space for other in heads):
                    continue
                y0, y1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                x0, x1 = max(0, int(round(head['cx'])) - rx), min(bw, int(round(head['cx'])) + rx + 1)
                if y1 - y0 < 5 or x1 - x0 < 5:
                    continue
                nonstem = bare_l[y0:y1, x0:x1] & (~stems_l[y0:y1, x0:x1])
                col_cov = float(nonstem.any(axis=0).mean())
                ns_fill = float(nonstem.mean())
                if head['hollow']:
                    if col_cov < 0.85 or ns_fill < 0.30:
                        continue
                    faint_filled = False
                elif col_cov >= 0.85 and ns_fill >= 0.55:
                    faint_filled = False
                elif col_cov >= 0.60 and ns_fill >= 0.28:
                    faint_filled = True
                else:
                    continue
                ys_ns = np.nonzero(nonstem)[0]
                if ys_ns.size < 6 or (int(ys_ns.max()) - int(ys_ns.min()) + 1) < 0.40 * space:
                    continue
                mate_cands.append((head, sign, py, m_place, up_stms[0], dn_stms[0], faint_filled))
        if mate_cands:
            m_probs = classify.classify_points(
                layers,
                [(c[0]['staff'], float(c[0]['cx']), c[2]) for c in mate_cands],
                sym_w,
            )
            ink_m = layers['ink'] > 0
            crx_m, cry_m = max(2, int(round(0.28 * space))), max(2, int(round(0.22 * space)))
            recovered_mates = []
            used_parents: set[int] = set()
            for (parent, sign, py, m_place, up_stm, dn_stm, faint_filled), mpr in zip(mate_cands, m_probs):
                if id(parent) in used_parents:
                    continue
                want_cls = 1 if parent['hollow'] else 0
                if float(mpr[want_cls]) < (0.995 if faint_filled else 0.96):
                    continue
                if faint_filled:
                    cy0m, cy1m = max(0, int(round(py)) - cry_m), min(bh, int(round(py)) + cry_m + 1)
                    cx0m, cx1m = max(0, int(round(parent['cx'])) - crx_m), min(bw, int(round(parent['cx'])) + crx_m + 1)
                    if cy1m - cy0m < 3 or cx1m - cx0m < 3:
                        continue
                    core_m = float((ink_m[cy0m:cy1m, cx0m:cx1m] & (~stems_l[cy0m:cy1m, cx0m:cx1m])).mean())
                    if core_m < 0.50:
                        continue
                if any(rm['staff'] == parent['staff'] and abs(rm['cx'] - parent['cx']) <= 0.65 * space
                       and abs(rm['cy'] - py) <= 0.65 * space for rm in recovered_mates):
                    continue
                used_parents.add(id(parent))
                # Upper note takes the up-stem; lower note takes the down-stem.
                if sign < 0:
                    m_dir, p_dir = 'up', 'down'
                    m_stm, p_stm = dict(up_stm), dict(dn_stm)
                else:
                    m_dir, p_dir = 'down', 'up'
                    m_stm, p_stm = dict(dn_stm), dict(up_stm)
                m_stm['length'] = abs(py - float(m_stm['end']))
                p_tails = parent.get('tails') or {}
                m_tails = {m_dir: p_tails.get(m_dir, 0)} if m_dir in p_tails else {}
                parent['stems'] = [p_stm]
                if p_dir in p_tails:
                    parent['tails'] = {p_dir: p_tails[p_dir]}
                elif p_tails:
                    parent['tails'] = {}
                hw = max(4, int(round(0.5 * (parent['x1'] - parent['x0']))))
                hh = max(4, int(round(0.45 * space)))
                recovered_mates.append({
                    'x0': max(0, int(round(parent['cx'])) - hw),
                    'x1': min(bw - 1, int(round(parent['cx'])) + hw),
                    'y0': max(0, int(round(py)) - hh),
                    'y1': min(bh - 1, int(round(py)) + hh),
                    'cx': float(parent['cx']),
                    'cy': py,
                    'staff': parent['staff'],
                    'staff_ref': staves[parent['staff']],
                    'place': m_place,
                    'hollow': bool(parent['hollow']),
                    'hole': float(parent.get('hole', 0.20) or 0.20) if parent['hollow'] else 0.0,
                    'stems': [m_stm],
                    'tails': m_tails,
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': mpr,
                    'from_dual_mate': True,
                })
            if recovered_mates:
                heads.extend(recovered_mates)
        # Polyphonic hollow-steals-filled-up-stem recovery: when a hollow notehead owns an up-stem
        # directly above a matching hollow down-stem chord partner and the up-stem extends >= 3.0 spaces
        # above it, probe 1 space above for a touching filled upper-voice notehead that owns the up-stem.
        hf_cands = []
        for head in heads:
            if not head['hollow'] or len(head['stems']) != 1 or head['stems'][0]['direction'] != 'up':
                continue
            up_stm = head['stems'][0]
            if float(head['cy']) - float(up_stm['end']) < 3.0 * space:
                continue
            lo_mates = [
                lo for lo in heads
                if lo is not head and lo['staff'] == head['staff'] and lo['hollow']
                and 1.4 <= head['place'] - lo['place'] <= 3.5
                and abs(lo['cx'] - head['cx']) <= 0.45 * space
                and any(s['direction'] == 'down' for s in lo['stems'])
            ]
            if not lo_mates:
                continue
            py = float(head['cy']) - space
            px = float(head['cx'])
            if any(o is not head and o['staff'] == head['staff']
                   and abs(o['cx'] - px) <= 0.70 * space and abs(o['cy'] - py) <= 0.65 * space for o in heads):
                continue
            y0, y1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
            x0, x1 = max(0, int(round(px)) - rx), min(bw, int(round(px)) + rx + 1)
            if y1 - y0 < 5 or x1 - x0 < 5:
                continue
            ns = bare_l[y0:y1, x0:x1] & (~stems_l[y0:y1, x0:x1])
            if float(ns.any(axis=0).mean()) < 0.85 or float(ns.mean()) < 0.55:
                continue
            lo_h = min(lo_mates, key=lambda lo: head['place'] - lo['place'])
            hf_cands.append((head, lo_h, up_stm, px, py))
        if hf_cands:
            hf_probs = classify.classify_points(layers, [(c[0]['staff'], c[3], c[4]) for c in hf_cands], sym_w)
            hf_added = []
            for (h_hol, lo_h, up_stm, px, py), hpr in zip(hf_cands, hf_probs):
                if float(hpr[0]) < 0.96:
                    continue
                dn_stm = next(s for s in lo_h['stems'] if s['direction'] == 'down')
                u_tails = (h_hol.get('tails') or {}).get('up', 0)
                d_tails = (lo_h.get('tails') or {}).get('down', 0)
                h_hol['stems'] = [dict(dn_stm)]
                h_hol['tails'] = {'down': d_tails}
                new_stm = dict(up_stm)
                new_stm['length'] = abs(py - float(new_stm['end']))
                hw = max(4, int(round(0.5 * (h_hol['x1'] - h_hol['x0']))))
                hh = max(4, int(round(0.45 * space)))
                st_ref = staves[h_hol['staff']]
                hf_added.append({
                    'x0': max(0, int(round(px)) - hw),
                    'x1': min(bw - 1, int(round(px)) + hw),
                    'y0': max(0, int(round(py)) - hh),
                    'y1': min(bh - 1, int(round(py)) + hh),
                    'cx': px,
                    'cy': py,
                    'staff': h_hol['staff'],
                    'staff_ref': st_ref,
                    'place': float(pitch_place(st_ref, py)),
                    'hollow': False,
                    'hole': 0.0,
                    'stems': [new_stm],
                    'tails': {'up': u_tails},
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': hpr,
                    'from_dual_mate': True,
                })
            if hf_added:
                heads.extend(hf_added)
        # Post-SymNet Fix G1: Stacked touching whole-note chord recovery (runs after SymNet clears phantom stems).
        ink_post = layers['ink'] > 0
        holes_post = layers['holes'] > 0
        new_post_heads: list[dict] = []
        w_probes = []
        for h in heads:
            if not h['hollow'] or h['stems']:
                continue
            st_i = h['staff']
            staff = staves[st_i]
            cx = float(h['cx'])
            for k in (-2, -1, 1, 2):
                py = float(h['cy']) + k * space
                pl = pitch_place(staff, py)
                if abs(pl) > 6.5:
                    continue
                d_own = abs(py - staff['rows'][2])
                if any(j != st_i and abs(py - m['rows'][2]) < d_own for j, m in enumerate(staves)):
                    continue
                if any(abs(o['cx'] - cx) <= 0.80 * space and abs(o['cy'] - py) <= 0.75 * space
                       for o in heads if o['staff'] == st_i):
                    continue
                iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                    continue
                wp = bare_l[iy0:iy1, ix0:ix1]
                ys_wp = np.nonzero(wp)[0]
                if ys_wp.size < 6 or (int(ys_wp.max()) - int(ys_wp.min()) + 1) < 0.55 * space:
                    continue
                if float(wp.mean()) < 0.20 or float(wp.any(axis=0).mean()) < 0.65 or float(wp.any(axis=1).mean()) < 0.80:
                    continue
                w_probes.append((h, st_i, cx, py, pl))
        if w_probes:
            w_probs = classify.classify_points(layers, [(p[1], p[2], p[3]) for p in w_probes], sym_w)
            w_added = []
            hw_w = max(4, int(round(0.65 * space)))
            hh_w = max(4, int(round(0.45 * space)))
            for (parent, st_i, cx, py, pl), wpr in zip(w_probes, w_probs):
                if float(wpr[2]) < 0.95:
                    continue
                if any(abs(o['cx'] - cx) <= 0.80 * space and abs(o['cy'] - py) <= 0.75 * space
                       for o in w_added if o['staff'] == st_i):
                    continue
                cand_w = {
                    'x0': max(0, int(round(cx)) - hw_w),
                    'x1': min(bw - 1, int(round(cx)) + hw_w),
                    'y0': max(0, int(round(py)) - hh_w),
                    'y1': min(bh - 1, int(round(py)) + hh_w),
                    'cx': cx,
                    'cy': py,
                    'staff': st_i,
                    'staff_ref': staves[st_i],
                    'place': float(pl),
                    'hollow': True,
                    'hole': 0.22,
                    'stems': [],
                    'tails': {},
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': wpr,
                    'from_stacked_whole': True,
                }
                if not in_rest(cand_w, all_rest_boxes, space):
                    w_added.append(cand_w)
            if w_added:
                new_post_heads.extend(w_added)
        # Post-SymNet Fix G19: Dense filled lower-voice notehead directly touching the bottom (+1.0*space)
        # of a stemless whole note when a lower-voice down-stem melody continues immediately to the right.
        g19_cands = []
        crx19, cry19 = max(2, int(round(0.28 * space))), max(2, int(round(0.22 * space)))
        for h in heads:
            if not h['hollow'] or h['stems']:
                continue
            st_i = h['staff']
            staff = staves[st_i]
            cx = float(h['cx'])
            py = float(h['cy']) + space
            pl = pitch_place(staff, py)
            if abs(pl) > 5.5:
                continue
            if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.80 * space and abs(o['cy'] - py) <= 0.80 * space
                   for o in heads + new_post_heads):
                continue
            if not any(o['staff'] == st_i and not o['hollow'] and 0.8 * space < float(o['cx']) - cx <= 6.5 * space
                       and any(s['direction'] == 'down' for s in o['stems']) for o in heads):
                continue
            iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
            ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
            if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                continue
            ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
            ys_ns = np.nonzero(ns)[0]
            if ys_ns.size < 6 or (int(ys_ns.max()) - int(ys_ns.min()) + 1) < 0.50 * space:
                continue
            if float(ns.mean()) < 0.65 or float(ns.any(axis=0).mean()) < 0.80:
                continue
            cy0c, cy1c = max(0, int(round(py)) - cry19), min(bh, int(round(py)) + cry19 + 1)
            cx0c, cx1c = max(0, int(round(cx)) - crx19), min(bw, int(round(cx)) + crx19 + 1)
            if cy1c - cy0c < 3 or cx1c - cx0c < 3:
                continue
            core_i = float((ink_post[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
            if core_i < 0.85 or float(holes_post[cy0c:cy1c, cx0c:cx1c].mean()) > 0.03:
                continue
            g19_cands.append((h, st_i, cx, py, pl))
        if g19_cands:
            g19_probs = classify.classify_points(layers, [(c[1], c[2], c[3]) for c in g19_cands], sym_w)
            hw19, hh19 = max(4, int(round(0.55 * space))), max(4, int(round(0.45 * space)))
            g19_added = []
            for (_h_par, st_i, cx, py, pl), pr in zip(g19_cands, g19_probs):
                if int(pr.argmax()) != 0 or float(pr[0]) < 0.65 or float(pr[0]) < float(pr[1]) + float(pr[2]) + 0.35:
                    continue
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.80 * space and abs(o['cy'] - py) <= 0.80 * space
                       for o in g19_added):
                    continue
                sx_d = int(round(cx - 0.45 * space))
                end_d = int(round(py + 2.0 * space))
                cand19 = {
                    'x0': max(0, int(round(cx)) - hw19),
                    'x1': min(bw - 1, int(round(cx)) + hw19),
                    'y0': max(0, int(round(py)) - hh19),
                    'y1': min(bh - 1, int(round(py)) + hh19),
                    'cx': cx,
                    'cy': py,
                    'staff': st_i,
                    'staff_ref': staves[st_i],
                    'place': float(pl),
                    'hollow': False,
                    'hole': 0.0,
                    'stems': [{'direction': 'down', 'x': sx_d, 'end': end_d, 'length': float(end_d - py)}],
                    'tails': {'down': 0},
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr,
                    'from_under_whole': True,
                }
                if not in_rest(cand19, all_rest_boxes, space):
                    g19_added.append(cand19)
            if g19_added:
                new_post_heads.extend(g19_added)
        # Post-SymNet Fix G4: Stacked 3rd-interval (or 4th-interval on >=4.5*sp up-stem) hollow mate above
        # a hollow up-stem head (runs after SymNet hollow flips, with 0.85*space vertical collision guard).
        h3_cands = []
        crx3, cry3 = max(2, int(round(0.28 * space))), max(2, int(round(0.22 * space)))
        for h in heads:
            if not h['hollow'] or len(h['stems']) != 1 or h['stems'][0]['direction'] != 'up':
                continue
            up_stm = h['stems'][0]
            up_ext = float(h['cy']) - float(up_stm['end'])
            if up_ext < 2.95 * space:
                continue
            st_i = h['staff']
            staff = staves[st_i]
            cx = float(h['cx'])
            offsets = (1.0, 1.5) if up_ext >= 3.70 * space else (1.0,)
            for mult in offsets:
                py = float(h['cy']) - mult * space
                pl = pitch_place(staff, py)
                max_pl = 9.0 if mult > 1.0 else 5.5
                if abs(pl) > max_pl:
                    continue
                if any(o is not h and o['staff'] == st_i and abs(o['cx'] - cx) <= 0.75 * space
                       and abs(o['cy'] - py) <= 0.85 * space for o in heads):
                    continue
                # Also skip if an upper chord partner already shares this up-stem within 1.85 spaces.
                if mult == 1.0 and any(
                    o is not h and o['staff'] == st_i and 0 < float(h['cy']) - float(o['cy']) <= 1.85 * space
                    and any(s['direction'] == 'up' and abs(s['x'] - up_stm['x']) <= 0.35 * space for s in o['stems'])
                    for o in heads
                ):
                    continue
                iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                    continue
                ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
                need_mean = 0.22 if mult > 1.0 else 0.06
                need_col = 0.65 if mult > 1.0 else 0.45
                if float(ns.mean()) < need_mean or float(ns.any(axis=0).mean()) < need_col:
                    continue
                cy0c, cy1c = max(0, int(round(py)) - cry3), min(bh, int(round(py)) + cry3 + 1)
                cx0c, cx1c = max(0, int(round(cx)) - crx3), min(bw, int(round(cx)) + crx3 + 1)
                core_i = float((ink_post[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
                if core_i > (0.62 if mult > 1.0 else 0.48):
                    continue
                h3_cands.append((h, st_i, cx, py, up_stm, mult))
        if h3_cands:
            h3_probs = classify.classify_points(layers, [(c[1], c[2], c[3]) for c in h3_cands], sym_w)
            h3_added = []
            hw3, hh3 = max(4, int(round(0.55 * space))), max(4, int(round(0.45 * space)))
            for (h_lo, st_i, cx, py, up_stm, mult), pr in zip(h3_cands, h3_probs):
                if float(pr[1]) < (0.995 if mult > 1.0 else 0.992):
                    continue
                if any(abs(o['cx'] - cx) <= 0.75 * space and abs(o['cy'] - py) <= 0.85 * space
                       for o in h3_added if o['staff'] == st_i):
                    continue
                staff = staves[st_i]
                cy_use = py
                hy0, hy1 = max(0, int(round(py)) - hh3), min(bh, int(round(py)) + hh3 + 1)
                hx0, hx1 = max(0, int(round(cx)) - hw3), min(bw, int(round(cx)) + hw3 + 1)
                hpatch = holes_post[hy0:hy1, hx0:hx1]
                if int(hpatch.sum()) >= max(4, int(round(0.06 * space * space))):
                    cy_h = hy0 + float(np.nonzero(hpatch)[0].mean())
                    if abs(cy_h - py) <= 0.35 * space:
                        cy_use = cy_h
                # If the lower head was a vertically merged blob pulled upward, snap it back 1 space below upper mate.
                if (h_lo['y1'] - h_lo['y0'] + 1) >= 1.35 * space:
                    h_lo['cy'] = cy_use + space
                    h_lo['place'] = float(pitch_place(staff, h_lo['cy']))
                new_stm = dict(up_stm)
                new_stm['length'] = float(abs(cy_use - float(new_stm['end'])))
                h3_added.append({
                    'x0': max(0, int(round(cx)) - hw3),
                    'x1': min(bw - 1, int(round(cx)) + hw3),
                    'y0': max(0, int(round(cy_use)) - hh3),
                    'y1': min(bh - 1, int(round(cy_use)) + hh3),
                    'cx': cx,
                    'cy': cy_use,
                    'staff': st_i,
                    'staff_ref': staff,
                    'place': float(pitch_place(staff, cy_use)),
                    'hollow': True,
                    'hole': 0.18,
                    'stems': [new_stm],
                    'tails': {},
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr,
                    'from_stacked_hollow': True,
                })
            if h3_added:
                new_post_heads.extend(h3_added)
        # Post-SymNet Fix G8: Protruding stem-stub outer chord-head recovery (e.g. high-ledger octaves).
        # A down-stem starts at its highest notehead and an up-stem ends at its lowest notehead; when a stem
        # protrudes >= 2.0 spaces beyond its outermost detected head, probe the stub end with SymNet.
        stub_cands = []
        bar_xs_post = [float(bx) for bs in bars.values() for bx in bs]
        for stroke in layers['strokes']:
            sx = float(stroke['x'])
            y0, y1 = int(stroke['y0']), int(stroke['y1'])
            slen = y1 - y0 + 1
            if slen < 3.0 * space or _f_cross(stroke, space):
                continue
            sk_xs = stroke.get('xs')
            if sk_xs is not None and len(sk_xs) == slen:
                ys_idx = np.arange(max(0, y0), min(bh, y1 + 1))
                xs_idx = np.clip(np.asarray(sk_xs[ys_idx - y0], dtype=int), 1, bw - 2)
                sfill = float((bare_l[ys_idx, xs_idx - 1] | bare_l[ys_idx, xs_idx] | bare_l[ys_idx, xs_idx + 1]).mean())
            else:
                sxi = int(round(sx))
                sfill = float(bare_l[max(0, y0):min(bh, y1 + 1), max(0, sxi - 1):min(bw, sxi + 2)].any(axis=1).mean())
            if sfill < 0.80:
                continue
            if any(abs(sx - bx) <= 0.45 * space for bx in bar_xs_post):
                continue
            for st_i, staff in enumerate(staves):
                if sx <= ends[st_i] + 0.3 * space or sx > staff['x1'] + 0.3 * space:
                    continue
                if any(j != st_i and m['system'] == staff['system'] and y0 <= m['rows'][4] and y1 >= m['rows'][0]
                       for j, m in enumerate(staves)):
                    continue
                for direction, sgn in (('down', 1.0), ('up', -1.0)):
                    owned = [
                        h for h in heads
                        if h['staff'] == st_i
                        and any(s['direction'] == direction and abs(s['x'] - sx) <= 0.35 * space for s in h['stems'])
                    ]
                    if not owned:
                        continue
                    if direction == 'down':
                        protrude = min(float(h['cy']) for h in owned) - float(y0)
                        if protrude < 1.55 * space:
                            continue
                        sx_tip = float(np.median(sk_xs[:min(15, slen)])) if (sk_xs is not None and len(sk_xs) == slen) else sx
                        py = float(y0) + 0.45 * space
                    else:
                        protrude = float(y1) - max(float(h['cy']) for h in owned)
                        if protrude < 1.55 * space:
                            continue
                        sx_tip = float(np.median(sk_xs[-min(15, slen):])) if (sk_xs is not None and len(sk_xs) == slen) else sx
                        py = float(y1) - 0.45 * space
                    cx = sx_tip + sgn * 0.55 * space
                    if cx < 4 or cx >= bw - 4:
                        continue
                    pl = pitch_place(staff, py)
                    if abs(pl) > 8.5:
                        continue
                    d_own = abs(py - staff['rows'][2])
                    if any(j != st_i and abs(py - m['rows'][2]) < d_own for j, m in enumerate(staves)):
                        continue
                    if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.85 * space and abs(o['cy'] - py) <= 0.85 * space
                           for o in heads + new_post_heads):
                        continue
                    iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                    ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                    if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                        continue
                    ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
                    short_stub = protrude < 2.0 * space
                    need_m = 0.45 if short_stub else 0.14
                    need_c = 0.85 if short_stub else 0.65
                    if float(ns.mean()) < need_m or float(ns.any(axis=0).mean()) < need_c:
                        continue
                    stub_cands.append((st_i, direction, sx_tip, y0, y1, cx, py, owned[0], short_stub))
        if stub_cands:
            st_probs = classify.classify_points(layers, [(c[0], c[5], c[6]) for c in stub_cands], sym_w)
            hw_s, hh_s = max(4, int(round(0.55 * space))), max(4, int(round(0.45 * space)))
            stub_added = []
            for (st_i, direction, sx_tip, y0, y1, cx, py, partner, short_stub), pr in zip(stub_cands, st_probs):
                top_cls = int(pr.argmax())
                need_p = 0.985 if short_stub else 0.96
                if top_cls not in (0, 1) or float(pr[top_cls]) < need_p:
                    continue
                if short_stub:
                    cy0c, cy1c = max(0, int(round(py)) - cry3), min(bh, int(round(py)) + cry3 + 1)
                    cx0c, cx1c = max(0, int(round(cx)) - crx3), min(bw, int(round(cx)) + crx3 + 1)
                    if cy1c - cy0c < 3 or cx1c - cx0c < 3:
                        continue
                    core_s = float((ink_post[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
                    if (top_cls == 0 and core_s < 0.60) or (top_cls == 1 and core_s > 0.48):
                        continue
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.85 * space and abs(o['cy'] - py) <= 0.85 * space
                       for o in stub_added):
                    continue
                staff = staves[st_i]
                is_hol = (top_cls == 1)
                cy_use = py
                hole_share = 0.0
                if is_hol:
                    hy0, hy1 = max(0, int(round(py)) - hh_s), min(bh, int(round(py)) + hh_s + 1)
                    hx0, hx1 = max(0, int(round(cx)) - hw_s), min(bw, int(round(cx)) + hw_s + 1)
                    hpatch = holes_post[hy0:hy1, hx0:hx1]
                    h_area = int(hpatch.sum())
                    if h_area >= max(4, int(round(0.06 * space * space))):
                        cy_h = hy0 + float(np.nonzero(hpatch)[0].mean())
                        if abs(cy_h - py) <= 0.35 * space:
                            cy_use = cy_h
                        hole_share = float(h_area) / max(1.0, (hy1 - hy0) * (hx1 - hx0))
                    else:
                        hole_share = 0.18
                end_y = y1 if direction == 'down' else y0
                p_tails = (partner.get('tails') or {}).get(direction, 0)
                cand_s = {
                    'x0': max(0, int(round(cx)) - hw_s),
                    'x1': min(bw - 1, int(round(cx)) + hw_s),
                    'y0': max(0, int(round(cy_use)) - hh_s),
                    'y1': min(bh - 1, int(round(cy_use)) + hh_s),
                    'cx': cx,
                    'cy': cy_use,
                    'staff': st_i,
                    'staff_ref': staff,
                    'place': float(pitch_place(staff, cy_use)),
                    'hollow': is_hol,
                    'hole': hole_share,
                    'stems': [{'direction': direction, 'x': int(round(sx_tip)), 'end': int(end_y),
                               'length': float(abs(cy_use - end_y))}],
                    'tails': {direction: p_tails} if p_tails else {},
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr,
                    'from_stem_stub': True,
                }
                if not in_rest(cand_s, all_rest_boxes, space):
                    stub_added.append(cand_s)
            if stub_added:
                new_post_heads.extend(stub_added)
        # Post-SymNet Fix G15: Split an overly tall (>= 1.55*space) ink-merged filled stacked-3rd blob
        # into its two stacked 3rd heads (cy - 0.5*sp, cy + 0.5*sp) when SymNet confirms >= 0.96 filled at both.
        split_cands = []
        usual_h_g15 = float((layers.get('head') or (space, space))[1] or space)
        for h in heads:
            if h['hollow'] or len(h['stems']) != 1:
                continue
            hh_h = h['y1'] - h['y0'] + 1
            hw_h = h['x1'] - h['x0'] + 1
            if hh_h < max(1.62 * space, 1.58 * usual_h_g15) or hh_h < 1.22 * hw_h:
                continue
            st_i = h['staff']
            cx, cy = float(h['cx']), float(h['cy'])
            py_u, py_d = cy - 0.50 * space, cy + 0.50 * space
            if any(o is not h and o['staff'] == st_i and abs(float(o['cx']) - cx) <= 0.75 * space
                   and (abs(float(o['cy']) - py_u) <= 0.70 * space or abs(float(o['cy']) - py_d) <= 0.70 * space)
                   for o in heads + new_post_heads):
                continue
            mid_r = int(round(cy))
            hx0, hx1 = max(0, int(h['x0'])), min(bw, int(h['x1']) + 1)
            hy0, hy1 = max(0, int(h['y0'])), min(bh, int(h['y1']) + 1)
            if mid_r <= hy0 + 2 or mid_r >= hy1 - 2 or hx1 <= hx0 + 2:
                continue
            top_ns = bare_l[hy0:mid_r, hx0:hx1] & (~stems_l[hy0:mid_r, hx0:hx1])
            bot_ns = bare_l[mid_r:hy1, hx0:hx1] & (~stems_l[mid_r:hy1, hx0:hx1])
            if float(top_ns.mean()) < 0.50 or float(bot_ns.mean()) < 0.50:
                continue
            split_cands.append((h, st_i, cx, py_u, py_d))
        if split_cands:
            sp_pts = []
            for _, st_i, cx, py_u, py_d in split_cands:
                sp_pts.append((st_i, cx, py_u))
                sp_pts.append((st_i, cx, py_d))
            sp_probs = classify.classify_points(layers, sp_pts, sym_w)
            hh_sp = max(4, int(round(0.45 * space)))
            sp_added = []
            for k, (h, st_i, cx, py_u, py_d) in enumerate(split_cands):
                pr_u, pr_d = sp_probs[2 * k], sp_probs[2 * k + 1]
                if float(pr_u[0]) < 0.96 or float(pr_d[0]) < 0.96:
                    continue
                staff = staves[st_i]
                # Move existing head to the upper 3rd and emit a matching lower 3rd head.
                h['y1'] = min(bh - 1, int(round(py_u)) + hh_sp)
                h['cy'] = py_u
                h['place'] = float(pitch_place(staff, py_u))
                h['symnet'] = pr_u
                lo_stm = dict(h['stems'][0])
                lo_stm['length'] = float(abs(py_d - float(lo_stm['end'])))
                sp_added.append({
                    'x0': int(h['x0']),
                    'x1': int(h['x1']),
                    'y0': max(0, int(round(py_d)) - hh_sp),
                    'y1': min(bh - 1, int(round(py_d)) + hh_sp),
                    'cx': cx,
                    'cy': py_d,
                    'staff': st_i,
                    'staff_ref': staff,
                    'place': float(pitch_place(staff, py_d)),
                    'hollow': False,
                    'hole': 0.0,
                    'dot': bool(h.get('dot', False)),
                    'dot_sure': bool(h.get('dot_sure', False)),
                    'dot_near': bool(h.get('dot_near', False)),
                    'stems': [lo_stm],
                    'tails': dict(h.get('tails') or {}),
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr_d,
                    'from_stacked_split': True,
                })
            if sp_added:
                heads.extend(sp_added)
        # Post-SymNet Fix G17: Long-stem chord-mate integer-grid probe.
        # When a single-stemmed head has a long stem extension (>= 3.80*space), probe integer staff-grid
        # places strictly along the stem for a missing same-kind chord notehead confirmed by SymNet >= 0.990.
        g17_cands = []
        for h in heads:
            if len(h['stems']) != 1:
                continue
            stm = h['stems'][0]
            d = stm['direction']
            end_y = float(stm['end'])
            cy_h = float(h['cy'])
            ext = (cy_h - end_y) if d == 'up' else (end_y - cy_h)
            if ext < 3.80 * space:
                continue
            st_i = h['staff']
            staff = staves[st_i]
            mid_y = float(staff['rows'][2])
            cx = float(h['cx'])
            is_hol = bool(h['hollow'])
            for pl_i in range(-7, 8):
                py = mid_y - 0.5 * pl_i * space
                if d == 'up':
                    if py > cy_h - 0.80 * space or py < end_y + 1.15 * space:
                        continue
                else:
                    if py < cy_h + 0.80 * space or py > end_y - 1.15 * space:
                        continue
                d_own = abs(py - mid_y)
                if any(j != st_i and abs(py - m['rows'][2]) < d_own for j, m in enumerate(staves)):
                    continue
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.75 * space and abs(o['cy'] - py) <= 0.80 * space
                       for o in heads + new_post_heads):
                    continue
                iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                    continue
                ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
                ns_m = float(ns.mean())
                cy0c, cy1c = max(0, int(round(py)) - cry3), min(bh, int(round(py)) + cry3 + 1)
                cx0c, cx1c = max(0, int(round(cx)) - crx3), min(bw, int(round(cx)) + crx3 + 1)
                if cy1c - cy0c < 3 or cx1c - cx0c < 3:
                    continue
                if is_hol:
                    core_b = float((bare_l[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
                    if ns_m < 0.25 or float(ns.any(axis=0).mean()) < 0.70 or core_b > 0.50:
                        continue
                    core_i = core_b
                else:
                    core_i = float((ink_post[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
                    if ns_m < 0.45 or float(ns.any(axis=0).mean()) < 0.85 or core_i < 0.60:
                        continue
                g17_cands.append((h, st_i, cx, py, stm, is_hol, core_i, ns_m))
        if g17_cands:
            g17_probs = classify.classify_points(layers, [(c[1], c[2], c[3]) for c in g17_cands], sym_w)
            hw17, hh17 = max(4, int(round(0.55 * space))), max(4, int(round(0.45 * space)))
            g17_scored = []
            for item, pr in zip(g17_cands, g17_probs):
                is_hol, core_i, ns_m = item[5], item[6], item[7]
                prob = float(pr[1] if is_hol else pr[0])
                if prob >= 0.990:
                    rank = prob + (0.15 * ns_m - 0.10 * core_i if is_hol else 0.08 * core_i + 0.05 * ns_m)
                    g17_scored.append((rank, item, pr))
            g17_scored.sort(key=lambda x: x[0], reverse=True)
            g17_added = []
            for _rk, (h_par, st_i, cx, py, stm, is_hol, _ci, _nm), pr in g17_scored:
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.75 * space and abs(o['cy'] - py) <= 0.80 * space
                       for o in g17_added):
                    continue
                staff = staves[st_i]
                cy_use = py
                hole_share = 0.0
                if is_hol:
                    hy0, hy1 = max(0, int(round(py)) - hh17), min(bh, int(round(py)) + hh17 + 1)
                    hx0, hx1 = max(0, int(round(cx)) - hw17), min(bw, int(round(cx)) + hw17 + 1)
                    hpatch = holes_post[hy0:hy1, hx0:hx1]
                    h_area = int(hpatch.sum())
                    if h_area >= max(4, int(round(0.06 * space * space))):
                        cy_h = hy0 + float(np.nonzero(hpatch)[0].mean())
                        if abs(cy_h - py) <= 0.35 * space:
                            cy_use = cy_h
                        hole_share = float(h_area) / max(1.0, (hy1 - hy0) * (hx1 - hx0))
                    else:
                        hole_share = 0.18
                new_stm = dict(stm)
                new_stm['length'] = float(abs(cy_use - float(new_stm['end'])))
                cand17 = {
                    'x0': max(0, int(round(cx)) - hw17),
                    'x1': min(bw - 1, int(round(cx)) + hw17),
                    'y0': max(0, int(round(cy_use)) - hh17),
                    'y1': min(bh - 1, int(round(cy_use)) + hh17),
                    'cx': cx,
                    'cy': cy_use,
                    'staff': st_i,
                    'staff_ref': staff,
                    'place': float(pitch_place(staff, cy_use)),
                    'hollow': is_hol,
                    'hole': hole_share,
                    'stems': [new_stm],
                    'tails': dict(h_par.get('tails') or {}),
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr,
                    'from_long_stem_grid': True,
                }
                if not in_rest(cand17, all_rest_boxes, space):
                    g17_added.append(cand17)
            if g17_added:
                new_post_heads.extend(g17_added)
        # Post-SymNet Fix G17B: Outer-end filled chord mate when a broken stem continues past a filled head
        # (e.g. a 4th/5th below an up-stem filled head with continuous vertical stem ink at sx).
        g17b_cands = []
        for h in heads:
            if h['hollow'] or len(h['stems']) != 1:
                continue
            stm = h['stems'][0]
            d = stm['direction']
            sx = float(stm['x'])
            cy_h = float(h['cy'])
            cx = float(h['cx'])
            st_i = h['staff']
            staff = staves[st_i]
            mid_y = float(staff['rows'][2])
            for mult in (1.5, 2.0):
                py = (cy_h + mult * space) if d == 'up' else (cy_h - mult * space)
                pl = pitch_place(staff, py)
                if abs(pl) > 7.5:
                    continue
                d_own = abs(py - mid_y)
                if any(j != st_i and abs(py - m['rows'][2]) < d_own for j, m in enumerate(staves)):
                    continue
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.80 * space and abs(o['cy'] - py) <= 0.85 * space
                       for o in heads + new_post_heads):
                    continue
                # Verify continuous stem ink from h['cy'] to the near edge of py along sx.
                sy_lo = int(round(cy_h)) if d == 'up' else int(round(py + 0.35 * space))
                sy_hi = int(round(py - 0.35 * space)) if d == 'up' else int(round(cy_h))
                sxi = int(round(sx))
                if sy_lo < 0 or sy_hi >= bh or sxi < 2 or sxi >= bw - 2 or sy_hi <= sy_lo + 2:
                    continue
                if float(bare_l[sy_lo:sy_hi + 1, sxi - 3:sxi + 4].any(axis=1).mean()) < 0.72:
                    continue
                iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                    continue
                ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
                if float(ns.mean()) < 0.70 or float(ns.any(axis=0).mean()) < 0.90:
                    continue
                cy0c, cy1c = max(0, int(round(py)) - cry3), min(bh, int(round(py)) + cry3 + 1)
                cx0c, cx1c = max(0, int(round(cx)) - crx3), min(bw, int(round(cx)) + crx3 + 1)
                if cy1c - cy0c < 3 or cx1c - cx0c < 3:
                    continue
                core_i = float((ink_post[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
                if core_i < 0.85:
                    continue
                g17b_cands.append((h, st_i, cx, py, stm))
        if g17b_cands:
            g17b_probs = classify.classify_points(layers, [(c[1], c[2], c[3]) for c in g17b_cands], sym_w)
            hw17b, hh17b = max(4, int(round(0.55 * space))), max(4, int(round(0.45 * space)))
            g17b_added = []
            for (h_par, st_i, cx, py, stm), pr in zip(g17b_cands, g17b_probs):
                if float(pr[0]) < 0.995:
                    continue
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.80 * space and abs(o['cy'] - py) <= 0.85 * space
                       for o in g17b_added):
                    continue
                staff = staves[st_i]
                new_stm = dict(stm)
                new_stm['length'] = float(abs(py - float(new_stm['end'])))
                cand17b = {
                    'x0': max(0, int(round(cx)) - hw17b),
                    'x1': min(bw - 1, int(round(cx)) + hw17b),
                    'y0': max(0, int(round(py)) - hh17b),
                    'y1': min(bh - 1, int(round(py)) + hh17b),
                    'cx': cx,
                    'cy': py,
                    'staff': st_i,
                    'staff_ref': staff,
                    'place': float(pitch_place(staff, py)),
                    'hollow': False,
                    'hole': 0.0,
                    'stems': [new_stm],
                    'tails': dict(h_par.get('tails') or {}),
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr,
                    'from_outer_chord': True,
                }
                if not in_rest(cand17b, all_rest_boxes, space):
                    g17b_added.append(cand17b)
            if g17b_added:
                new_post_heads.extend(g17b_added)
        # Post-SymNet Fix G18: Hollow accidental box (e.g. natural sign) shifted far left of an up-stem
        # (>= 0.78*space) stealing a real filled notehead sitting directly beside the up-stem.
        g18_cands = []
        for h in heads:
            if not h['hollow'] or len(h['stems']) != 1 or h['stems'][0]['direction'] != 'up':
                continue
            stm = h['stems'][0]
            sx = float(stm['x'])
            if sx - float(h['cx']) < 0.78 * space:
                continue
            st_i = h['staff']
            cx_r = sx - 0.52 * space
            for dy_m in (0.0, 0.5, -0.5):
                py_r = float(h['cy']) + dy_m * space
                if any(o is not h and o['staff'] == st_i and abs(o['cx'] - cx_r) <= 0.70 * space
                       and abs(o['cy'] - py_r) <= 0.70 * space for o in heads + new_post_heads):
                    continue
                iy0, iy1 = max(0, int(round(py_r)) - ry), min(bh, int(round(py_r)) + ry + 1)
                ix0, ix1 = max(0, int(round(cx_r)) - rx), min(bw, int(round(cx_r)) + rx + 1)
                if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                    continue
                ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
                if float(ns.mean()) < 0.45 or float(ns.any(axis=0).mean()) < 0.85:
                    continue
                cy0c, cy1c = max(0, int(round(py_r)) - cry3), min(bh, int(round(py_r)) + cry3 + 1)
                cx0c, cx1c = max(0, int(round(cx_r)) - crx3), min(bw, int(round(cx_r)) + crx3 + 1)
                if cy1c - cy0c < 3 or cx1c - cx0c < 3:
                    continue
                core_i = float((ink_post[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
                if core_i < 0.70:
                    continue
                g18_cands.append((h, st_i, cx_r, py_r, stm))
        if g18_cands:
            g18_probs = classify.classify_points(layers, [(c[1], c[2], c[3]) for c in g18_cands], sym_w)
            hw18, hh18 = max(4, int(round(0.55 * space))), max(4, int(round(0.45 * space)))
            g18_done: set[int] = set()
            for (h_fake, st_i, cx_r, py_r, stm), pr in zip(g18_cands, g18_probs):
                if id(h_fake) in g18_done or float(pr[0]) < 0.995:
                    continue
                g18_done.add(id(h_fake))
                staff = staves[st_i]
                h_fake['x0'] = max(0, int(round(cx_r)) - hw18)
                h_fake['x1'] = min(bw - 1, int(round(cx_r)) + hw18)
                h_fake['y0'] = max(0, int(round(py_r)) - hh18)
                h_fake['y1'] = min(bh - 1, int(round(py_r)) + hh18)
                h_fake['cx'] = cx_r
                h_fake['cy'] = py_r
                h_fake['place'] = float(pitch_place(staff, py_r))
                h_fake['hollow'] = False
                h_fake['hole'] = 0.0
                h_fake['symnet'] = pr
                stm['length'] = float(abs(py_r - float(stm['end'])))
        # Post-SymNet Fix G20: Column-aligned broken whole-note recovery (e.g. a split-rim ledger whole note
        # directly aligned above/below a stemmed partner voice head, confirmed by SymNet pr[2] >= 0.992).
        g20_cands = []
        bar_xs_g20 = [float(bx) for bs in bars.values() for bx in bs]
        for h in heads:
            if not h['stems']:
                continue
            st_i = h['staff']
            staff = staves[st_i]
            cx = float(h['cx'])
            mid_y = float(staff['rows'][2])
            for pl_i in range(-6, 7):
                py = mid_y - 0.5 * pl_i * space
                if abs(py - float(h['cy'])) < 1.35 * space:
                    continue
                d_own = abs(py - mid_y)
                if any(j != st_i and abs(py - m['rows'][2]) < d_own for j, m in enumerate(staves)):
                    continue
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.85 * space and abs(o['cy'] - py) <= 0.85 * space
                       for o in heads + new_post_heads):
                    continue
                # Must be genuinely stemless (no nearby vertical stem overlapping py within +/- 0.85*space).
                if any(abs(float(sk['x']) - cx) <= 0.85 * space and sk['y0'] <= py + 0.5 * space
                       and sk['y1'] >= py - 0.5 * space and (sk['y1'] - sk['y0'] + 1) >= 1.5 * space
                       for sk in layers['strokes']):
                    continue
                if any(abs(cx - bx) <= 0.60 * space for bx in bar_xs_g20):
                    continue
                iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                    continue
                wp = bare_l[iy0:iy1, ix0:ix1]
                ys_wp = np.nonzero(wp)[0]
                if ys_wp.size < 6 or (int(ys_wp.max()) - int(ys_wp.min()) + 1) < 0.55 * space:
                    continue
                if float(wp.mean()) < 0.30 or float(wp.any(axis=0).mean()) < 0.85 or float(wp.any(axis=1).mean()) < 0.65:
                    continue
                g20_cands.append((st_i, cx, py, float(pitch_place(staff, py))))
        if g20_cands:
            g20_probs = classify.classify_points(layers, [(c[0], c[1], c[2]) for c in g20_cands], sym_w)
            hw20, hh20 = max(4, int(round(0.65 * space))), max(4, int(round(0.45 * space)))
            g20_scored = [(float(pr[2]), item, pr) for item, pr in zip(g20_cands, g20_probs) if float(pr[2]) >= 0.992]
            g20_scored.sort(key=lambda x: x[0], reverse=True)
            g20_added = []
            for _p2, (st_i, cx, py, pl), pr in g20_scored:
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.85 * space and abs(o['cy'] - py) <= 0.85 * space
                       for o in g20_added):
                    continue
                cand20 = {
                    'x0': max(0, int(round(cx)) - hw20),
                    'x1': min(bw - 1, int(round(cx)) + hw20),
                    'y0': max(0, int(round(py)) - hh20),
                    'y1': min(bh - 1, int(round(py)) + hh20),
                    'cx': cx,
                    'cy': py,
                    'staff': st_i,
                    'staff_ref': staves[st_i],
                    'place': pl,
                    'hollow': True,
                    'hole': 0.22,
                    'stems': [],
                    'tails': {},
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr,
                    'from_column_whole': True,
                }
                if not in_rest(cand20, all_rest_boxes, space):
                    g20_added.append(cand20)
            if g20_added:
                new_post_heads.extend(g20_added)
        # Post-SymNet Fix G21: Drop phantom lyric-letter up-stem above an undotted high-ledger hollow whole note
        # when >= 3 equal-height vertical letter strokes sit beside it and there is a pure white paper gap
        # (>= 0.20*space empty rows along sx +/- 2) separating the letter strokes from the top of the hollow oval.
        for h in heads:
            if not h['hollow'] or h.get('dot') or len(h['stems']) != 1 or h['stems'][0]['direction'] != 'up':
                continue
            if float(h['place']) < 5.5:
                continue
            stm = h['stems'][0]
            if float(h['cy']) - float(stm['end']) >= 2.15 * space:
                continue
            sx = float(stm['x'])
            sxi = int(round(sx))
            gap_px = max(4, int(round(0.20 * space)))
            y0_h = int(h['y0'])
            if y0_h - gap_px < 0 or sxi < 2 or sxi >= bw - 2:
                continue
            if bare_l[y0_h - gap_px:y0_h, sxi - 2:sxi + 3].any():
                continue
            sibs = [
                sk for sk in layers['strokes']
                if abs(float(sk['x']) - sx) <= 1.25 * space
                and int(sk['y1']) <= y0_h - gap_px
                and int(sk['y0']) <= int(stm['end']) + 0.35 * space
                and (int(sk['y1']) - int(sk['y0']) + 1) >= 1.2 * space
            ]
            if len(sibs) >= 3 and any(
                sum(abs(int(s['y0']) - int(r['y0'])) <= 4 and abs(int(s['y1']) - int(r['y1'])) <= 4 for s in sibs) >= 3
                for r in sibs
            ):
                h['stems'] = []
                h['tails'] = {}
        # Post-SymNet Fix G24: Re-probe orphan strokes that were previously blocked by a false head
        # dropped by SymNet (e.g. a false hollow cell between two touching stems masking a real notehead).
        g24_probes = []
        if dropped_sym:
            for st_i, staff in enumerate(staves):
                st_drop = [dh for dh in dropped_sym if dh['staff'] == st_i]
                if not st_drop:
                    continue
                st_heads = [h for h in heads + new_post_heads if h['staff'] == st_i]
                owned_up = [float(s['x']) for h in st_heads for s in h['stems'] if s['direction'] == 'up']
                owned_dn = [float(s['x']) for h in st_heads for s in h['stems'] if s['direction'] == 'down']
                bar_xs = bars.get(st_i, [])
                mid_y = staff['rows'][2]
                for sk_i, stroke in enumerate(layers['strokes']):
                    sx = float(stroke['x'])
                    if not any(abs(sx - float(dh['cx'])) <= 1.6 * space for dh in st_drop):
                        continue
                    is_slim = bool(stroke.get('slim'))
                    if not is_slim:
                        sl_l, sl_r = stroke.get('left'), stroke.get('right')
                        if sl_l is None or sl_r is None or len(sl_l) == 0:
                            continue
                        tm = (np.asarray(sl_l) + np.asarray(sl_r)) <= max(4, int(round(0.35 * space)))
                        if int(tm.sum()) < max(8, int(round(0.75 * space))) or float(tm.mean()) < 0.33:
                            continue
                    if sx <= ends[st_i] + 0.3 * space or sx > staff['x1'] + 0.5 * space:
                        continue
                    y0, y1 = int(stroke['y0']), int(stroke['y1'])
                    slen = y1 - y0 + 1
                    if slen < 1.8 * space or _f_cross(stroke, space):
                        continue
                    sxi = int(round(sx))
                    sfill = float(bare_l[max(0, y0):min(bh, y1 + 1), max(0, sxi - 1):min(bw, sxi + 2)].any(axis=1).mean())
                    if sfill < 0.80:
                        continue
                    if y1 < staff['rows'][0] - 2.5 * space or y0 > staff['rows'][4] + 2.5 * space:
                        continue
                    if any(abs(sx - bx) <= 0.45 * space for bx in bar_xs):
                        continue
                    if any(j != st_i and m['system'] == staff['system'] and y0 <= m['rows'][4] and y1 >= m['rows'][0]
                           for j, m in enumerate(staves)):
                        continue
                    sk_xs = stroke.get('xs')
                    for direction, owned_dir, sgn in (('up', owned_up, -1.0), ('down', owned_dn, 1.0)):
                        if any(abs(sx - ox) <= 0.45 * space for ox in owned_dir):
                            continue
                        sx_end = float(np.median(sk_xs[:min(20, slen)] if direction == 'up' else sk_xs[-min(20, slen):])) if (sk_xs is not None and len(sk_xs) == slen) else sx
                        for pl_i in range(-6, 7):
                            py = mid_y - 0.5 * pl_i * space
                            if not (y0 - 0.15 * space <= py <= y1 + 0.15 * space):
                                continue
                            if (direction == 'up' and py - y0 < 1.5 * space) or (direction == 'down' and y1 - py < 1.5 * space):
                                continue
                            cx = sx_end + sgn * 0.55 * space
                            if cx < 4 or cx >= bw - 4:
                                continue
                            d_own = abs(py - mid_y)
                            if any(j != st_i and abs(py - m['rows'][2]) < d_own for j, m in enumerate(staves)):
                                continue
                            if any(abs(h['cx'] - cx) <= 0.85 * space and abs(h['cy'] - py) <= 0.70 * space for h in st_heads):
                                continue
                            iy0, iy1 = max(0, int(round(py)) - ry), min(bh, int(round(py)) + ry + 1)
                            ix0, ix1 = max(0, int(round(cx)) - rx), min(bw, int(round(cx)) + rx + 1)
                            if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                                continue
                            ns = bare_l[iy0:iy1, ix0:ix1] & (~stems_l[iy0:iy1, ix0:ix1])
                            if float(ns.mean()) < 0.45 or float(ns.any(axis=0).mean()) < 0.85:
                                continue
                            cy0c, cy1c = max(0, int(round(py)) - cry3), min(bh, int(round(py)) + cry3 + 1)
                            cx0c, cx1c = max(0, int(round(cx)) - crx3), min(bw, int(round(cx)) + crx3 + 1)
                            if cy1c - cy0c < 3 or cx1c - cx0c < 3:
                                continue
                            core_i = float((ink_post[cy0c:cy1c, cx0c:cx1c] & (~stems_l[cy0c:cy1c, cx0c:cx1c])).mean())
                            if core_i < 0.75:
                                continue
                            g24_probes.append((st_i, sk_i, direction, sx_end, y0, y1, cx, py, core_i))
        g24_staves: set[int] = set()
        if g24_probes:
            g24_probs = classify.classify_points(layers, [(p[0], p[6], p[7]) for p in g24_probes], sym_w)
            hw24, hh24 = max(4, int(round(0.55 * space))), max(4, int(round(0.45 * space)))
            g24_scored = [(float(pr[0]) + 0.08 * p[8], p, pr) for p, pr in zip(g24_probes, g24_probs) if float(pr[0]) >= 0.990]
            g24_scored.sort(key=lambda x: x[0], reverse=True)
            g24_added = []
            for _rk, (st_i, _sk, direction, sx_end, y0, y1, cx, py, _ci), pr in g24_scored:
                if any(o['staff'] == st_i and abs(o['cx'] - cx) <= 0.85 * space and abs(o['cy'] - py) <= 0.70 * space
                       for o in g24_added):
                    continue
                end_y = y0 if direction == 'up' else y1
                cand24 = {
                    'x0': max(0, int(round(cx)) - hw24),
                    'x1': min(bw - 1, int(round(cx)) + hw24),
                    'y0': max(0, int(round(py)) - hh24),
                    'y1': min(bh - 1, int(round(py)) + hh24),
                    'cx': cx,
                    'cy': py,
                    'staff': st_i,
                    'staff_ref': staves[st_i],
                    'place': float(pitch_place(staves[st_i], py)),
                    'hollow': False,
                    'hole': 0.0,
                    'stems': [{'direction': direction, 'x': int(round(sx_end)), 'end': int(end_y),
                               'length': float(abs(py - end_y)), 'orphan_symnet': True}],
                    'tails': {},
                    'mark': None,
                    'core': None,
                    'alt': None,
                    'symnet': pr,
                    'from_post_symnet_orphan': True,
                }
                if not in_rest(cand24, all_rest_boxes, space):
                    g24_added.append(cand24)
                    g24_staves.add(st_i)
            if g24_added:
                new_post_heads.extend(g24_added)
        if new_post_heads:
            # Compute augmentation dots for newly recovered post-SymNet heads while preserving existing heads' dots.
            saved_dots = {id(h): (h.get('dot', False), h.get('dot_sure', False), h.get('dot_near', False)) for h in heads}
            heads.extend(new_post_heads)
            if g24_staves:
                # Re-run count_tails on staves with newly recovered G24 beamed/flagged heads so shared beams link cleanly.
                st_sub = [h for h in heads if h['staff'] in g24_staves]
                saved_tails = {id(h): dict(h.get('tails') or {}) for h in st_sub if not h.get('from_post_symnet_orphan')}
                count_tails(layers, st_sub)
                for h in st_sub:
                    if id(h) in saved_tails:
                        for d_k, v_k in saved_tails[id(h)].items():
                            h.setdefault('tails', {})[d_k] = max(v_k, h.get('tails', {}).get(d_k, 0))
            dots(layers, heads)
            for h in heads:
                if id(h) in saved_dots:
                    h['dot'], h['dot_sure'], h['dot_near'] = saved_dots[id(h)]
        # Post-SymNet clipped lower hollow rim recentering: a thin (<= 0.62*sp, hole==0) hollow fragment
        # directly beneath a tall touching hollow head belongs 1 staff space below the upper head;
        # otherwise, if continuous hollow side-wall ink extends below y1 (or above y0) on bare_l (Fix G22),
        # recenter the clipped rim onto the full hollow oval.
        for lo in heads:
            if not lo['hollow'] or float(lo.get('hole', 0.0) or 0.0) > 0.02:
                continue
            if (lo['y1'] - lo['y0'] + 1) > 0.62 * space:
                continue
            hi_mates = [
                hi for hi in heads
                if hi is not lo and hi['staff'] == lo['staff'] and hi['hollow']
                and (hi['y1'] - hi['y0'] + 1) >= 1.40 * space
                and abs(hi['cx'] - lo['cx']) <= 0.45 * space
                and 0.85 * space <= lo['cy'] - hi['cy'] <= 1.65 * space
                and hi['y1'] >= lo['y0'] - 6
            ]
            if hi_mates:
                hi = min(hi_mates, key=lambda h: lo['cy'] - h['cy'])
                lo['cy'] = float(hi['cy']) + space
                lo['place'] = float(pitch_place(staves[lo['staff']], lo['cy']))
            elif lo['stems']:
                x0_l, x1_l = max(0, int(lo['x0'])), min(bw, int(lo['x1']) + 1)
                y0_l, y1_l = int(lo['y0']), int(lo['y1'])
                ext_px = max(6, int(round(0.60 * space)))
                if x1_l - x0_l >= 6 and y0_l - ext_px >= 0 and y1_l + ext_px < bh:
                    dn_rows = (bare_l[y1_l + 1:y1_l + ext_px + 1, x0_l:x1_l] & (~stems_l[y1_l + 1:y1_l + ext_px + 1, x0_l:x1_l])).any(axis=1)
                    up_rows = (bare_l[y0_l - ext_px:y0_l, x0_l:x1_l] & (~stems_l[y0_l - ext_px:y0_l, x0_l:x1_l])).any(axis=1)
                    if float(dn_rows.mean()) >= 0.85 and float(up_rows.mean()) <= 0.15:
                        lo['cy'] = float(y0_l) + 0.52 * space
                        lo['place'] = float(pitch_place(staves[lo['staff']], lo['cy']))
                    elif float(up_rows.mean()) >= 0.85 and float(dn_rows.mean()) <= 0.15:
                        lo['cy'] = float(y1_l) - 0.52 * space
                        lo['place'] = float(pitch_place(staves[lo['staff']], lo['cy']))
        # Fix G27: Thin hollow heads whose top/bottom rim was clipped by a staff line have a biased ink
        # centroid cy; when the bounding box midpoint sits cleanly on a different staff step, recenter on it.
        for h in heads:
            if not (h.get('thin') and h['hollow'] and float(h.get('hole', 0.0) or 0.0) >= 0.35):
                continue
            if h.get('ledgers') or abs(float(h['place'])) > 4.6:
                continue
            st_h = staves[h['staff']]
            sp_h = float(st_h['space'])
            if (h['y1'] - h['y0'] + 1) > 1.15 * sp_h:
                continue
            box_mid = 0.5 * (float(h['y0']) + float(h['y1']))
            if abs(float(h['cy']) - box_mid) >= 0.12 * sp_h:
                b_pl = float(pitch_place(st_h, box_mid))
                if round(b_pl) != round(float(h['place'])) and abs(b_pl - round(b_pl)) <= 0.35:
                    h['cy'] = box_mid
                    h['place'] = b_pl
    elif heads:
        heads = [head for head in heads if not head.get('lean_stemless') and not head.get('open_symnet')]

    # Fix G5: Local curved staff-line pitch correction for curled/warped scans.
    # When the 5 staff lines bend vertically by >= 0.14*space around head['cx'], recompute pitch against local rows.
    if heads:
        ink_u8 = layers['ink']
        img_h, img_w = ink_u8.shape
        by_staff_g5: dict[int, list[dict]] = {}
        for h in heads:
            if abs(float(h['place'])) <= 4.8 and not h.get('ledgers'):
                by_staff_g5.setdefault(h['staff'], []).append(h)
        for st_i, st_heads in by_staff_g5.items():
            st = staves[st_i]
            sp_s = float(st['space'])
            max_shift = max(3, int(round(0.45 * sp_s)))
            py0 = max(0, int(st['rows'][0] - 0.65 * sp_s))
            py1 = min(img_h, int(st['rows'][4] + 0.65 * sp_s))
            if py1 - py0 < 10:
                continue
            limit = int(round(st['thick'] + max(2.0, 0.5 * st['thick'])))
            sub_band = ink_u8[py0:py1, :]
            tall = cv2.morphologyEx(sub_band, cv2.MORPH_OPEN, np.ones((limit + 1, 1), np.uint8))
            thin = (sub_band & (1 - tall)).astype(np.float32)
            for h in st_heads:
                cx = float(h['cx'])
                x0 = max(int(st['x0']), int(round(cx - 2.5 * sp_s)))
                x1 = min(int(st['x1']), int(round(cx + 2.5 * sp_s)))
                if x1 - x0 < int(sp_s):
                    continue
                prof = thin[:, x0:x1].mean(axis=1)
                plen = len(prof)
                best_dy, best_sc, zero_sc = 0.0, -1.0, 0.0
                for dy in range(-max_shift, max_shift + 1):
                    sc = 0.0
                    for r in st['rows']:
                        ri = int(round(r + dy)) - py0
                        if 1 <= ri < plen - 1:
                            sc += float(prof[ri - 1:ri + 2].mean())
                    if dy == 0:
                        zero_sc = sc
                    if sc > best_sc:
                        best_sc, best_dy = sc, float(dy)
                if abs(best_dy) >= max(3.0, 0.14 * sp_s) and best_sc >= 1.50 and best_sc >= zero_sc + 0.35:
                    local_st = {**st, 'rows': [r + best_dy for r in st['rows']]}
                    h['place'] = float(pitch_place(local_st, float(h['cy'])))
        # Fix G6: Same-stem chord dot propagation (notes sharing one single stem must share augmentation dots).
        for a in heads:
            if not a.get('dot') or len(a['stems']) != 1:
                continue
            sa = a['stems'][0]
            da = sa['direction']
            ta = (a.get('tails') or {}).get(da, 0)
            for b in heads:
                if b is a or b['staff'] != a['staff'] or b.get('dot') or b['hollow'] != a['hollow'] or len(b['stems']) != 1:
                    continue
                sb = b['stems'][0]
                if sb['direction'] == da and abs(sb['x'] - sa['x']) <= 0.25 * space and (b.get('tails') or {}).get(da, 0) == ta:
                    b['dot'] = True
        # Fix G7: Side-by-side opposing-stem 2nd-interval pitch snapping (upper-left up-stem + lower-right down-stem).
        for hi in heads:
            if len(hi['stems']) != 1 or hi['stems'][0]['direction'] != 'up':
                continue
            for lo in heads:
                if lo is hi or lo['staff'] != hi['staff'] or len(lo['stems']) != 1 or lo['stems'][0]['direction'] != 'down':
                    continue
                if 0.55 * space <= float(lo['cx']) - float(hi['cx']) <= 1.45 * space \
                        and 0.22 * space <= float(lo['cy']) - float(hi['cy']) <= 0.70 * space:
                    want = float(round(lo['place']) + 1)
                    if -0.60 <= float(hi['place']) - want <= -0.45:
                        hi['place'] = want
                        break
        # Fix G9: Stacked merged hollow lower-head recentering when a tall lower head sits < 0.85*sp under its upper 3rd.
        for lo in heads:
            if not lo['hollow'] or (lo['y1'] - lo['y0'] + 1) < 1.15 * space:
                continue
            for hi in heads:
                if hi is lo or hi['staff'] != lo['staff'] or not hi['hollow']:
                    continue
                if abs(float(hi['cx']) - float(lo['cx'])) <= 0.40 * space \
                        and 0.55 * space <= float(lo['cy']) - float(hi['cy']) <= 0.85 * space:
                    want = float(round(hi['place']) - 2)
                    if 0.45 <= float(lo['place']) - want <= 0.62:
                        lo['place'] = want
                        break
        # Fix G10: Deduplicate physically overlapping same-kind hollow heads sharing a stem within (0.45*sp, 0.45*sp).
        if len(heads) >= 2:
            def _head_rank(h: dict) -> tuple[int, float, float, float]:
                pr = h.get('symnet')
                p_conf = float(pr[1] if h['hollow'] else pr[0]) if pr is not None else 0.0
                hole = float(h.get('hole', 0.0) or 0.0)
                has_hole = int(hole >= 0.08) if h['hollow'] else 1
                return (has_hole, p_conf, hole, float((h['x1'] - h['x0'] + 1) * (h['y1'] - h['y0'] + 1)))
            order = sorted(range(len(heads)), key=lambda i: _head_rank(heads[i]), reverse=True)
            dropped_dup: set[int] = set()
            kept_idx: list[int] = []
            for idx in order:
                h = heads[idx]
                merged_into = None
                if h['hollow']:
                    for k in kept_idx:
                        o = heads[k]
                        if o['staff'] == h['staff'] and o['hollow'] \
                                and abs(float(o['cx']) - float(h['cx'])) <= 0.45 * space \
                                and abs(float(o['cy']) - float(h['cy'])) <= 0.45 * space \
                                and any(
                                    s1['direction'] == s2['direction'] and abs(s1['x'] - s2['x']) <= 0.25 * space
                                    for s1 in h['stems'] for s2 in o['stems']
                                ):
                            merged_into = o
                            break
                if merged_into is not None:
                    if h.get('dot') and not merged_into.get('dot'):
                        merged_into['dot'] = True
                    dropped_dup.add(idx)
                else:
                    kept_idx.append(idx)
            if dropped_dup:
                heads = [h for i, h in enumerate(heads) if i not in dropped_dup]
        # Fix G11: Drop low-confidence phantom hollow cell wedged above a 2nd-interval filled partner next to a crisp hollow head.
        if sym_w is not None and len(heads) >= 3:
            wedge_drop: set[int] = set()
            for h in heads:
                if not h['hollow']:
                    continue
                hpr = h.get('symnet')
                if hpr is None or float(hpr[1]) >= 0.85:
                    continue
                has_left_hol = any(
                    o is not h and o['staff'] == h['staff'] and o['hollow']
                    and 0.40 * space <= float(h['cx']) - float(o['cx']) <= 1.15 * space
                    and 0.25 * space <= float(o['cy']) - float(h['cy']) <= 0.70 * space
                    and o.get('symnet') is not None and float(o['symnet'][1]) >= 0.98
                    for o in heads
                )
                has_below_fil = has_left_hol and any(
                    o is not h and o['staff'] == h['staff'] and not o['hollow']
                    and abs(float(o['cx']) - float(h['cx'])) <= 0.45 * space
                    and 0.55 * space <= float(o['cy']) - float(h['cy']) <= 1.05 * space
                    and o.get('symnet') is not None and float(o['symnet'][0]) >= 0.95
                    for o in heads
                )
                if has_below_fil:
                    wedge_drop.add(id(h))
            if wedge_drop:
                heads = [h for h in heads if id(h) not in wedge_drop]
        # Fix G12: Outer staff-line one-sided snap and bisected on-line hollow recovery.
        solid_g12 = (layers['bare'] > 0) | (layers['holes'] > 0)
        bare_g12 = layers['bare'] > 0
        stems_g12 = layers['stems'] > 0
        bare_ns_g12 = bare_g12 & (~stems_g12)
        holes_g12 = layers['holes'] > 0
        sh_g12, sw_g12 = solid_g12.shape
        for h in heads:
            if h.get('ledgers'):
                continue
            pl = float(h['place'])
            st = staves[h['staff']]
            sp_s, th_s = float(st['space']), float(st['thick'])
            hx0, hx1 = max(0, int(h['x0'])), min(sw_g12, int(h['x1']) + 1)
            if hx1 <= hx0:
                continue
            # Fix G12C: Handwritten space-note line-crossing snap (e.g. diagonal calligraphy dashes sitting
            # heavy near the lower/upper edge of a space): if a borderline filled head (0.36..0.50 from an
            # even staff line) has >=82% of its non-stem bare ink strictly on the space side with <=0.15*sp
            # protrusion past the line and no touching chord partner in that space, snap to the space pitch.
            if not h['hollow'] and abs(pl) <= 4.55:
                ev = int(round(pl / 2.0)) * 2
                if ev in (-4, -2, 0, 2, 4) and 0.36 <= abs(pl - ev) <= 0.50:
                    r_ev = float(st['rows'][(4 - ev) // 2])
                    hy0_c, hy1_c = max(0, int(h['y0'])), min(sh_g12, int(h['y1']) + 1)
                    if hy1_c > hy0_c:
                        ys_c = np.nonzero(bare_ns_g12[hy0_c:hy1_c, hx0:hx1].any(axis=1))[0]
                        if ys_c.size >= 3:
                            y_top_c = hy0_c + int(ys_c[0])
                            y_bot_c = hy0_c + int(ys_c[-1])
                            a_y1_c = max(hy0_c, int(round(r_ev - th_s / 2)))
                            b_y0_c = min(hy1_c, int(round(r_ev + th_s / 2)) + 1)
                            ab_ink = int(bare_ns_g12[hy0_c:a_y1_c, hx0:hx1].sum()) if a_y1_c > hy0_c else 0
                            bl_ink = int(bare_ns_g12[b_y0_c:hy1_c, hx0:hx1].sum()) if hy1_c > b_y0_c else 0
                            tot_c = ab_ink + bl_ink
                            if tot_c >= 6:
                                ext_ab = (r_ev - y_top_c) / sp_s
                                ext_bl = (y_bot_c - r_ev) / sp_s
                                if pl > ev and ab_ink / tot_c >= 0.82 and ext_bl <= 0.15 and ext_ab >= 0.45:
                                    tgt_c = ev + 1
                                    if not any(o is not h and o['staff'] == h['staff']
                                               and abs(float(o['cx']) - float(h['cx'])) <= 0.65 * sp_s
                                               and abs(float(o['place']) - tgt_c) <= 1.35 for o in heads):
                                        h['place'] = float(tgt_c)
                                        continue
                                elif pl < ev and bl_ink / tot_c >= 0.82 and ext_ab <= 0.15 and ext_bl >= 0.45:
                                    tgt_c = ev - 1
                                    if not any(o is not h and o['staff'] == h['staff']
                                               and abs(float(o['cx']) - float(h['cx'])) <= 0.65 * sp_s
                                               and abs(float(o['place']) - tgt_c) <= 1.35 for o in heads):
                                        h['place'] = float(tgt_c)
                                        continue
            # Fix G12A: A from_hole hollow head below line 1 whose white interior was bisected by line 1
            # (with a substantial upper hole & arch ink above line 1) sits ON line 1 (-4.0), not space -5.
            if h['hollow'] and h.get('from_hole') and -4.85 <= pl <= -4.45:
                r4 = float(st['rows'][4])
                if float(h['y0']) >= r4 - 0.15 * sp_s:
                    ay0 = max(0, int(round(r4 - 0.55 * sp_s)))
                    ay1 = max(ay0, int(round(r4 - th_s / 2)))
                    by0 = min(sh_g12, int(round(r4 + th_s / 2)))
                    by1 = min(sh_g12, int(round(r4 + 0.65 * sp_s)))
                    if ay1 > ay0 and by1 > by0:
                        ab_b = float(bare_g12[ay0:ay1, hx0:hx1].mean())
                        ab_h = int(holes_g12[ay0:ay1, hx0:hx1].sum())
                        bl_h = int(holes_g12[by0:by1, hx0:hx1].sum())
                        if ab_b >= 0.50 and ab_h >= 25 and ab_h >= 0.25 * (ab_h + bl_h):
                            h['place'] = -4.0
                            continue
            if 4.30 <= pl < 4.55:
                r0 = float(st['rows'][0])
                if (float(h['y1']) - r0) <= 0.20 * sp_s:
                    by0 = min(sh_g12, int(round(r0 + th_s / 2)) + 1)
                    by1 = min(sh_g12, int(round(r0 + 0.50 * sp_s)) + 1)
                    ay0 = max(0, int(h['y0']))
                    ay1 = max(ay0, int(round(r0 - th_s / 2)))
                    if by1 > by0 and ay1 > ay0:
                        below = float(solid_g12[by0:by1, hx0:hx1].mean())
                        above = float(solid_g12[ay0:ay1, hx0:hx1].mean())
                        if above >= 0.55 and below <= 0.22 * above:
                            h['place'] = 5.0
            elif -4.55 < pl <= -4.30:
                r4 = float(st['rows'][4])
                if (r4 - float(h['y0'])) <= 0.20 * sp_s:
                    ay0 = max(0, int(round(r4 - 0.50 * sp_s)))
                    ay1 = max(ay0, int(round(r4 - th_s / 2)))
                    by0 = min(sh_g12, int(round(r4 + th_s / 2)) + 1)
                    by1 = min(sh_g12, int(h['y1']) + 1)
                    if by1 > by0 and ay1 > ay0:
                        above = float(solid_g12[ay0:ay1, hx0:hx1].mean())
                        below = float(solid_g12[by0:by1, hx0:hx1].mean())
                        if below >= 0.55 and above <= 0.22 * below:
                            h['place'] = -5.0
                            continue
                # Fix G12B: Filled head touching bottom of line 1 whose staff-stripped bare centroid is <= -4.60.
                if not h['hollow'] and -4.55 < pl <= -4.40:
                    alt = h.get('alt')
                    if alt is not None and float(alt['bare']) <= -4.60 and float(alt['bare']) <= pl - 0.14:
                        h['place'] = -5.0
        # Fix G13: Merge an over-sliced top stem-stub fragment with the filled head immediately beneath it
        # when both share the exact same single up-stem, touch at y1+1==y0, have dy < 0.85*sp on the left of
        # the stem, and the upper slice sits abnormally close to the stem (sx - hi.cx < 0.25*sp).
        if len(heads) >= 2:
            stems_g13 = layers['stems'] > 0
            drop_g13: set[int] = set()
            for hi in heads:
                if hi['hollow'] or len(hi['stems']) != 1 or hi['stems'][0]['direction'] != 'up' or id(hi) in drop_g13:
                    continue
                sx = float(hi['stems'][0]['x'])
                if not (0.0 <= sx - float(hi['cx']) < 0.22 * space):
                    continue
                for lo in heads:
                    if lo is hi or lo['staff'] != hi['staff'] or lo['hollow'] or id(lo) in drop_g13:
                        continue
                    if len(lo['stems']) != 1 or lo['stems'][0]['direction'] != 'up':
                        continue
                    if abs(float(lo['stems'][0]['x']) - sx) > 0.25 * space:
                        continue
                    if hi['y1'] + 1 == lo['y0'] and 0.40 * space <= float(lo['cy']) - float(hi['cy']) < 0.85 * space \
                            and float(lo['cx']) <= sx and (sx - float(lo['cx'])) >= 0.30 * space:
                        # Confirm the upper slice is genuinely a stem-stub top over-slice (sparse top third & much lighter than lo).
                        top_h = max(3, int(round(0.35 * space)))
                        top_ns = bare_g12[int(hi['y0']):int(hi['y0']) + top_h, int(hi['x0']):int(hi['x1']) + 1] & (
                            ~stems_g13[int(hi['y0']):int(hi['y0']) + top_h, int(hi['x0']):int(hi['x1']) + 1]
                        )
                        hi_ns = bare_g12[int(hi['y0']):int(hi['y1']) + 1, int(hi['x0']):int(hi['x1']) + 1] & (
                            ~stems_g13[int(hi['y0']):int(hi['y1']) + 1, int(hi['x0']):int(hi['x1']) + 1]
                        )
                        lo_ns = bare_g12[int(lo['y0']):int(lo['y1']) + 1, int(lo['x0']):int(lo['x1']) + 1] & (
                            ~stems_g13[int(lo['y0']):int(lo['y1']) + 1, int(lo['x0']):int(lo['x1']) + 1]
                        )
                        if (top_ns.size and float(top_ns.mean()) >= 0.55) or not (hi_ns.size and lo_ns.size) \
                                or float(hi_ns.mean()) >= 0.72 or float(hi_ns.mean()) > float(lo_ns.mean()) - 0.18:
                            continue
                        ny0, ny1 = int(hi['y0']), int(lo['y1'])
                        nx0, nx1 = min(int(hi['x0']), int(lo['x0'])), max(int(hi['x1']), int(lo['x1']))
                        ns_m = bare_g12[ny0:ny1 + 1, nx0:nx1 + 1] & (~stems_g13[ny0:ny1 + 1, nx0:nx1 + 1])
                        ys_m = np.nonzero(ns_m)[0]
                        if ys_m.size >= 8:
                            new_cy = ny0 + float(ys_m.mean())
                            lo['y0'] = ny0
                            lo['cy'] = new_cy
                            lo['place'] = float(pitch_place(staves[lo['staff']], new_cy))
                            if hi.get('dot'):
                                lo['dot'] = True
                            drop_g13.add(id(hi))
                            break
            if drop_g13:
                heads = [h for h in heads if id(h) not in drop_g13]

    # Filter half-size ossia/cue noteheads sharing the exact same stem with a full-size notehead.
    if heads:
        keep_non_cue = []
        for head in heads:
            hw = head['x1'] - head['x0'] + 1
            hh = head['y1'] - head['y0'] + 1
            is_cue = False
            if head['stems'] and hh <= 0.75 * space and hw <= 0.85 * space:
                for stm in head['stems']:
                    if any(
                        other is not head and other['staff'] == head['staff']
                        and 0.85 * space <= (other['y1'] - other['y0'] + 1) <= 1.22 * space
                        and (head['y0'] > other['y1'] or other['y0'] > head['y1'])
                        and hh <= 0.70 * (other['y1'] - other['y0'] + 1)
                        and hw <= 0.70 * (other['x1'] - other['x0'] + 1)
                        and any(
                            ostm['direction'] == stm['direction'] and abs(ostm['x'] - stm['x']) <= 0.25 * space
                            for ostm in other['stems']
                        )
                        for other in heads
                    ):
                        is_cue = True
                        break
            if not is_cue:
                keep_non_cue.append(head)
        heads = keep_non_cue

    # Restore barlines that were suppressed only by phantom heads later removed by filters or SymNet.
    for index, raw_xs in raw_bars.items():
        if not raw_xs:
            continue
        cur_xs = bars.get(index, [])
        dropped_stems = set(bar_stems_dropped.get(index, ()))
        surv_heads = [h for h in heads if h['staff'] == index]
        surv_stems = [s['x'] for h in surv_heads for s in h['stems']]
        restored = []
        for bx in raw_xs:
            if bx in dropped_stems or bx <= ends[index] + 0.5 * space:
                continue
            if any(abs(bx - cx) <= 0.4 * space for cx in cur_xs):
                continue
            if any(abs(bx - sx) <= 0.4 * space for sx in surv_stems):
                continue
            if any(h['x0'] - 0.2 * space <= bx <= h['x1'] + 0.2 * space for h in surv_heads):
                continue
            restored.append(bx)
        if restored:
            bars[index] = sorted(cur_xs + restored)

    # A tie: a bow from a head to the next head of its pitch.
    ties = read_ties(layers, heads, ties_before, graces=graces)
    # Detect cross-pitch phrase and melisma slurs when scorereader.ties exposes read_slurs().
    slurs = []
    read_slurs_fn = getattr(_ties_mod, 'read_slurs', None)
    if read_slurs_fn is not None:
        for index, staff in enumerate(staves):
            staff_heads = [head for head in heads if head['staff'] == index]
            found_slurs = read_slurs_fn(layers, staff, staff_heads, bars.get(index, []))
            if found_slurs:
                slurs.extend(found_slurs)
    # Detect forward and backward repeat barlines when scorereader.repeats exposes read_repeats().
    read_repeats_fn = getattr(_repeats_mod, 'read_repeats', None) if _repeats_mod is not None else None
    page_repeats = read_repeats_fn(layers, bars) if read_repeats_fn is not None else {}
    # Choir rule: in a system of three or more staves, a treble staff over the bass staff is the tenors'.
    width = max(staff['number'] for staff in staves) + 1
    if width >= 3:
        low = {staff['system']: clefs[index] for index, staff in enumerate(staves) if staff['number'] == width - 1}
        tenors = [index for index, staff in enumerate(staves)
                  if staff['number'] == width - 2 and clefs[index] == 'G' and low.get(staff['system']) == 'F']
        if TENORS is not None and tenors:
            # The staves of a system stand in the order of their voices: a staff whose notes would sound under
            # the notes of the bass staff is no tenors' staff (the altos have it, and the tenors stand on the
            # bass staff with the basses).
            own = [MIDDLE['G8vb'] + head['place'] for head in heads if head['staff'] in tenors]
            under = [MIDDLE['F'] + head['place'] for head in heads
                     if staves[head['staff']]['number'] == width - 1 and clefs[head['staff']] == 'F']
            if own and under and np.median(own) < np.median(under) - TENORS:
                tenors = []
            elif width == 3 and not any(begin['starts'][i].get('eight') for i in tenors):
                # In a 3-staff S / A / T+B layout (bass staff is 2-voice polyphonic while top staff is 1-voice),
                # the middle treble staff belongs to Alto (G), not Tenor (G8vb).
                def _opp_stem_cols(slot_num: int) -> int:
                    cnt = 0
                    for si, st_s in enumerate(staves):
                        if st_s['number'] != slot_num:
                            continue
                        sh = [h for h in heads if h['staff'] == si and h['stems']]
                        up_xs = [float(h['cx']) for h in sh if any(s['direction'] == 'up' for s in h['stems'])]
                        dn_xs = [float(h['cx']) for h in sh if any(s['direction'] == 'down' for s in h['stems'])]
                        for ux in up_xs:
                            if any(abs(ux - dx) <= 0.8 * space for dx in dn_xs):
                                cnt += 1
                    return cnt
                if _opp_stem_cols(width - 1) >= 3 and _opp_stem_cols(0) <= 1:
                    tenors = []
        for index in tenors:
            clefs[index] = 'G8vb'
    # A small 8 under a treble clef says it outright: the staff sounds an octave lower. The same staff of every
    # system has the same clef, so its staves vote (a copy loses the 8 on one system more easily than it gains one).
    if OCTAVE is not None:
        for number in range(width):
            own = [index for index, staff in enumerate(staves) if staff['number'] == number and clefs[index] in ('G', 'G8vb')]
            marked = [index for index in own if begin['starts'][index].get('eight')]
            if marked and len(marked) >= OCTAVE * len(own):
                for index in own:
                    clefs[index] = 'G8vb'
    # When the prior page established G8vb on a staff slot, keep G8vb on continuation pages.
    if clefs_before and len(clefs_before) == width:
        for index, staff in enumerate(staves):
            if clefs[index] == 'G' and clefs_before[staff['number']] == 'G8vb':
                clefs[index] = 'G8vb'
    system_clefs = {staff['number']: clef for staff, clef in zip(staves, clefs)}
    # The ison's letters over the staves of a chant page, and the breve that a print sets under a letter for the
    # ison's note: it is no note of the melody (scorereader.drone.BREVE).
    letters = {index: letter_marks(layers, index, clefs[index]) for index in range(len(staves))} if width == 1 else {}
    if letters:
        tot_letters = sum(len(ms) for ms in letters.values())
        if 0 < tot_letters <= 2 and heads:
            # A 1-staff page that already draws its 2nd voice as simultaneous opposing-stem notes (e.g. melody +
            # drawn ison) does not use a stray letter above one staff to spawn a phantom Ison part.
            opp_cols = 0
            tot_cols = 0
            by_st_d: dict[int, list[dict]] = {}
            for _hd in heads:
                by_st_d.setdefault(_hd['staff'], []).append(_hd)
            for _sh in by_st_d.values():
                _sh_s = sorted(_sh, key=lambda _h: _h['cx'])
                _grp: list[dict] = []
                for _h in _sh_s:
                    if not _grp or _h['cx'] - _grp[0]['cx'] <= 0.85 * space:
                        _grp.append(_h)
                    else:
                        tot_cols += 1
                        _ups = [g for g in _grp if any(s['direction'] == 'up' for s in g.get('stems') or ())]
                        _dns = [g for g in _grp if any(s['direction'] == 'down' for s in g.get('stems') or ())]
                        if _ups and _dns and any(u is not d for u in _ups for d in _dns):
                            opp_cols += 1
                        _grp = [_h]
                if _grp:
                    tot_cols += 1
                    _ups = [g for g in _grp if any(s['direction'] == 'up' for s in g.get('stems') or ())]
                    _dns = [g for g in _grp if any(s['direction'] == 'down' for s in g.get('stems') or ())]
                    if _ups and _dns and any(u is not d for u in _ups for d in _dns):
                        opp_cols += 1
            if opp_cols >= 12 and opp_cols >= 0.25 * max(1, tot_cols):
                letters = {index: [] for index in range(len(staves))}
    kept = without_breves(layers, heads, letters)
    letters = start_breves(layers, heads, kept, letters)
    heads = kept

    # Reassign opposing-voice middle or displaced 2nd-interval heads stolen by the upper voice's up-stem:
    # (1) On a single up-stem chord, a displaced 2nd puts the upper note to the right, never the lower note
    #     (either above a lower down-stem mate, or with its own broken down-stem stroke below).
    # (2) When a filled middle head sits between an upper beamed/flagged up-stem head and a lower plain
    #     down-stem head, check if the up-stem ends above the middle head with paper between them.
    if heads:
        bare_u = layers['bare'] > 0
        bh_u, bw_u = bare_u.shape
        by_st: dict[int, list[dict]] = {}
        for h in heads:
            by_st.setdefault(h['staff'], []).append(h)
        for st_i, st_heads in by_st.items():
            for mid_h in st_heads:
                if mid_h['hollow'] or len(mid_h['stems']) != 1 or mid_h['stems'][0]['direction'] != 'up':
                    continue
                up_stm = mid_h['stems'][0]
                up_t = (mid_h.get('tails') or {}).get('up', 0)
                has_upper_2nd = any(
                    u is not mid_h and not u['hollow']
                    and 0.6 <= u['place'] - mid_h['place'] <= 1.6
                    and mid_h['cx'] >= u['cx'] + 0.15 * space
                    and any(s['direction'] == 'up' and abs(s['x'] - up_stm['x']) <= 0.25 * space for s in u['stems'])
                    for u in st_heads
                )
                if has_upper_2nd:
                    lower_mates = [
                        lo for lo in st_heads
                        if lo is not mid_h and not lo['hollow']
                        and 1.2 <= mid_h['place'] - lo['place'] <= 4.5
                        and abs(lo['cx'] - mid_h['cx']) <= 0.30 * space
                        and any(s['direction'] == 'down' for s in lo['stems'])
                    ]
                    if lower_mates:
                        lo_h = min(lower_mates, key=lambda lo: mid_h['place'] - lo['place'])
                        dn_stm = next(s for s in lo_h['stems'] if s['direction'] == 'down')
                        mid_h['stems'] = [dict(dn_stm)]
                        lo_tails = (lo_h.get('tails') or {}).get('down', 0)
                        mid_h['tails'] = {'down': lo_tails}
                        continue
                    if up_t > 0:
                        # Check for a broken down-stem stroke directly below the displaced lower 2nd head.
                        sx_lo, sx_hi = max(0, int(mid_h['x0'] - 0.25 * space)), min(bw_u, int(mid_h['cx'] + 0.20 * space))
                        broken_dn = [
                            sk for sk in layers['strokes']
                            if sk.get('slim') and sx_lo <= sk['x'] <= sx_hi
                            and mid_h['y1'] <= sk['y0'] <= mid_h['y1'] + 1.3 * space
                            and (sk['y1'] - sk['y0'] + 1) >= 0.9 * space
                            and not any(abs(sk['x'] - bx) <= 0.4 * space for bx in bars.get(st_i, []))
                        ]
                        if broken_dn:
                            sk = min(broken_dn, key=lambda s: s['y0'])
                            mid_h['stems'] = [{'direction': 'down', 'x': int(round(sk['x'])),
                                               'end': int(sk['y1']), 'length': float(sk['y1'] - mid_h['cy']),
                                               'lost': True}]
                            mid_h['tails'] = {'down': 0}
                            continue
                        # Also detect short broken down-stem segments in raw `bare` directly under mid_h
                        # when the scan break leaves a fragment shorter than the stroke tracker minimum.
                        by0 = min(bh_u - 1, int(mid_h['y1'] + 3))
                        by1 = min(bh_u, int(mid_h['y1'] + 2.3 * space))
                        if by1 > by0 + 8 and sx_hi > sx_lo:
                            patch = bare_u[by0:by1, sx_lo:sx_hi]
                            col_runs = patch.sum(axis=0)
                            best_c = int(np.argmax(col_runs))
                            if col_runs[best_c] >= 0.65 * space:
                                ys_col = np.nonzero(patch[:, best_c])[0]
                                span_y = int(ys_col[-1]) - int(ys_col[0]) + 1
                                seg_rows = patch[int(ys_col[0]):int(ys_col[-1]) + 1, :]
                                mean_w = float(seg_rows.sum(axis=1).mean())
                                sx_cand = sx_lo + best_c
                                if (span_y >= 0.65 * space and mean_w <= 0.35 * space
                                        and not any(abs(sx_cand - bx) <= 0.4 * space for bx in bars.get(st_i, []))):
                                    end_y = by0 + int(ys_col[-1])
                                    mid_h['stems'] = [{'direction': 'down', 'x': int(sx_cand),
                                                       'end': int(end_y), 'length': float(end_y - mid_h['cy']),
                                                       'lost': True}]
                                    mid_h['tails'] = {'down': 0}
                                    continue
                # Middle head between an upper up-stem head and lower down-stem head of different durations:
                # reassign to the down-stem when the up-stem stroke terminates above the middle head.
                upper_3rd = [
                    u for u in st_heads
                    if u is not mid_h and not u['hollow']
                    and 1.4 <= u['place'] - mid_h['place'] <= 2.6
                    and abs(u['cx'] - mid_h['cx']) <= 0.45 * space
                    and any(s['direction'] == 'up' and abs(s['x'] - up_stm['x']) <= 0.25 * space for s in u['stems'])
                ]
                lower_3rd = [
                    lo for lo in st_heads
                    if lo is not mid_h and not lo['hollow']
                    and 1.4 <= mid_h['place'] - lo['place'] <= 2.6
                    and abs(lo['cx'] - mid_h['cx']) <= 0.45 * space
                    and any(s['direction'] == 'down' for s in lo['stems'])
                ]
                if upper_3rd and lower_3rd:
                    u_h = min(upper_3rd, key=lambda u: u['place'] - mid_h['place'])
                    lo_h = min(lower_3rd, key=lambda lo: mid_h['place'] - lo['place'])
                    dn_stm = next(s for s in lo_h['stems'] if s['direction'] == 'down')
                    dn_t = (lo_h.get('tails') or {}).get('down', 0)
                    if up_t != dn_t:
                        up_x = int(round(up_stm['x']))
                        gap_y0 = int(round(u_h['cy'] + 0.35 * space))
                        gap_y1 = int(round(mid_h['cy'] - 0.15 * space))
                        if gap_y1 > gap_y0 + 2:
                            up_col = bare_u[max(0, gap_y0):min(bh_u, gap_y1), max(0, up_x - 2):min(bw_u, up_x + 3)].any(axis=1)
                            # Up-stem stops at the upper head (clear paper gap along stem column above mid_h).
                            if float(up_col.mean()) <= 0.35:
                                mid_h['stems'] = [dict(dn_stm)]
                                mid_h['tails'] = {'down': dn_t}

    # Clear false leftward beam marks caused by a diminuendo hairpin '>' vertex grazing a quarter-note stem tip:
    # a '>' wedge has a tight vertex near the stem that diverges into two separate strokes opening to the left
    # (upper arm rising, lower arm descending with white paper between them), unlike any parallel beam.
    if heads:
        bare_h = layers['bare'] > 0
        bh_h, bw_h = bare_h.shape
        by_st_b: dict[int, list[dict]] = {}
        for h in heads:
            by_st_b.setdefault(h['staff'], []).append(h)
        for st_i, st_heads in by_st_b.items():
            st_bars = bars.get(st_i, [])
            for head in st_heads:
                if head['hollow'] or head.get('triplet'):
                    continue
                for stem in head['stems']:
                    direction = stem['direction']
                    if (head.get('tails') or {}).get(direction, 0) != 1:
                        continue
                    marks = stem.get('marks') or []
                    if not marks or not all(m.get('beam') and not m.get('witness') and not m.get('right') for m in marks):
                        continue
                    sx = float(stem['x'])
                    ey = float(stem['end'])
                    # Confirm no same-direction beamed/eighth partner stands to the left in the same bar.
                    has_partner = any(
                        other is not head and not other['hollow']
                        and any(
                            os['direction'] == direction and -6.0 * space <= float(os['x']) - sx <= -0.4 * space
                            and not any(float(os['x']) < bx < sx for bx in st_bars)
                            for os in other['stems']
                        )
                        for other in st_heads
                    )
                    if has_partner:
                        continue
                    # Detect diverging '>' wedge arms to the left of (sx, ey), staying below any lyric band.
                    y_lo = max(0, int(round(ey - 0.75 * space)))
                    y_hi = min(bh_h, int(round(ey + 0.75 * space)) + 1)
                    x_near = int(round(sx - 1.05 * space))
                    x_far = int(round(sx - 1.95 * space))
                    if x_far < 2 or x_near <= x_far or y_hi - y_lo < 8:
                        continue
                    c_near = bare_h[y_lo:y_hi, max(0, x_near - 2):min(bw_h, x_near + 3)].any(axis=1)
                    c_far = bare_h[y_lo:y_hi, max(0, x_far - 2):min(bw_h, x_far + 3)].any(axis=1)
                    ys_n, ys_f = np.nonzero(c_near)[0], np.nonzero(c_far)[0]
                    if ys_n.size >= 2 and ys_f.size >= 4:
                        span_n = int(ys_n[-1]) - int(ys_n[0]) + 1
                        span_f = int(ys_f[-1]) - int(ys_f[0]) + 1
                        # Two separated diverging arms at x_far (upper arm rising, lower arm descending).
                        has_gap = not bool(c_far[int(ys_f[0]):int(ys_f[-1]) + 1].all())
                        if span_n <= 0.75 * space and span_f >= span_n + 0.18 * space and has_gap \
                                and int(ys_f[0]) < int(ys_n[0]) and int(ys_f[-1]) >= int(ys_n[-1]):
                            head.setdefault('tails', {})[direction] = 0

    stem_w = classify.load_stem_weights() if neural_on else None
    if stem_w is not None and heads:
        stem_items = []
        stem_refs = []
        for head in heads:
            if head['hollow'] or not head['stems']:
                continue
            for stem in head['stems']:
                stem_items.append((head['staff'], float(stem['x']), float(stem['end']), stem['direction']))
                stem_refs.append((head, stem))
        if stem_items:
            s_probs = classify.classify_stems(layers, stem_items, stem_w)
            for (head, stem), sp in zip(stem_refs, s_probs):
                stem['stemnet'] = sp
                direction = stem['direction']
                cur_t = head.get('tails', {}).get(direction, 0)
                marks = stem.get('marks', [])
                unw_marks = [m for m in marks if m.get('beam') and not m.get('witness')]
                unwitnessed = bool(unw_marks)
                has_beam_mark = any(m.get('beam') for m in marks)
                beam_sides = {m.get('right') for m in marks if m.get('beam')}
                crossed_unwitnessed = len(beam_sides) == 2 and unwitnessed and float(sp[0]) > float(sp[1])
                right_tip_flag = (
                    unwitnessed and beam_sides == {True}
                    and float(stem.get('length', 0.0)) <= 3.05 * space
                    and all(m.get('far', 9.0) <= 1.85 and m.get('from_end', 9.0) <= 0.30 and m.get('back', -1.0) >= 0.05
                            for m in unw_marks)
                    and float(sp[1]) >= 0.96 and float(sp[0]) <= 0.03
                )
                if cur_t == 0 and (
                    (not unwitnessed and float(sp[1]) >= 0.95 and float(sp[0]) <= 0.04 and (
                        marks or not head.get('dot') or (float(sp[1]) >= 0.995 and float(sp[0]) <= 0.003)
                    ))
                    or right_tip_flag
                ):
                    head.setdefault('tails', {})[direction] = 1
                    head['stemnet_flip'] = True
                    if not marks:
                        head['stemnet_nomark_01'] = direction
                elif cur_t == 1 and (
                    ((stem.get('beam_only') or unwitnessed) and float(sp[0]) >= 0.93 and float(sp[1]) <= 0.05)
                    or (stem.get('beam_only') and crossed_unwitnessed)
                    or (not has_beam_mark and len(head['stems']) == 1 and float(sp[0]) >= 0.985 and float(sp[1]) <= 0.01)
                ) and not head.get('triplet'):
                    # Only hard-downgrade weak or unwitnessed beam marks before grammar; preserve real flags and witnessed beams.
                    head.setdefault('tails', {})[direction] = 0
                    head['stemnet_flip'] = True
                elif cur_t == 1 and float(sp[2]) >= 0.93 and float(sp[1]) <= 0.05:
                    head.setdefault('tails', {})[direction] = 2
                    head['stemnet_flip'] = True
                elif cur_t == 2 and has_beam_mark and float(sp[1]) >= 0.94 and float(sp[2]) <= 0.04:
                    # Only hard-downgrade spurious double-beam marks; preserve printed double flags.
                    head.setdefault('tails', {})[direction] = 1
                    head['stemnet_flip'] = True

    # Fix G14 (post-StemNet): Clear a false downward flag on an upper down-stem chord note when a lower
    # down-stem chord partner in the same column (|dx| <= 0.35*sp) has zero flags and extends at least as far down.
    for hi in heads:
        if hi['hollow'] or len(hi['stems']) != 1 or hi['stems'][0]['direction'] != 'down':
            continue
        if not (hi.get('tails') or {}).get('down'):
            continue
        hi_end = float(hi['stems'][0]['end'])
        if any(
            lo is not hi and lo['staff'] == hi['staff'] and not lo['hollow']
            and len(lo['stems']) == 1 and lo['stems'][0]['direction'] == 'down'
            and abs(float(lo['cx']) - float(hi['cx'])) <= 0.35 * space
            and float(hi['place']) - float(lo['place']) >= 2.0
            and not (lo.get('tails') or {}).get('down')
            and float(lo['stems'][0]['end']) >= hi_end - 0.5 * space
            for lo in heads
        ):
            hi['tails']['down'] = 0

    # Fix G23 (post-StemNet): Restore lost faint beamed stem on a stemless filled notehead sitting strictly
    # between two same-direction stemmed filled heads in the same bar (at least one beamed/flagged) when a
    # continuous horizontal/slanted beam connects their stem tips directly across the stemless notehead.
    if heads:
        bare_g23 = layers['bare'] > 0
        bh23, bw23 = bare_g23.shape
        for h in heads:
            if h['hollow'] or h['stems']:
                continue
            st_i = h['staff']
            hx = float(h['cx'])
            st_bars = bars.get(st_i, [])
            for d, sgn in (('up', 1.0), ('down', -1.0)):
                lefts = [
                    o for o in heads
                    if o is not h and o['staff'] == st_i and not o['hollow']
                    and 0.8 * space < hx - float(o['cx']) <= 4.2 * space
                    and any(s['direction'] == d for s in o['stems'])
                    and not any(float(o['cx']) < bx < hx for bx in st_bars)
                ]
                rights = [
                    o for o in heads
                    if o is not h and o['staff'] == st_i and not o['hollow']
                    and 0.8 * space < float(o['cx']) - hx <= 4.2 * space
                    and any(s['direction'] == d for s in o['stems'])
                    and not any(hx < bx < float(o['cx']) for bx in st_bars)
                ]
                if not lefts or not rights:
                    continue
                lh = min(lefts, key=lambda o: hx - float(o['cx']))
                rh = min(rights, key=lambda o: float(o['cx']) - hx)
                if not ((lh.get('tails') or {}).get(d, 0) >= 1 or (rh.get('tails') or {}).get(d, 0) >= 1):
                    continue
                ls = next(s for s in lh['stems'] if s['direction'] == d)
                rs = next(s for s in rh['stems'] if s['direction'] == d)
                x0_b, x1_b = int(round(ls['x'])), int(round(rs['x']))
                y0_b, y1_b = float(ls['end']), float(rs['end'])
                if x1_b <= x0_b + 8 or abs(y1_b - y0_b) > 1.8 * space:
                    continue
                xs_b = np.arange(max(0, x0_b), min(bw23, x1_b + 1))
                ys_b = np.round(np.linspace(y0_b, y1_b, len(xs_b))).astype(int)
                if len(xs_b) < 10:
                    continue
                bare_cov = float(np.mean([bare_g23[max(0, y - 5):min(bh23, y + 6), x].any() for x, y in zip(xs_b, ys_b)]))
                grey_cov = float(np.mean([grey[max(0, y - 5):min(bh23, y + 6), x].min() < 220 for x, y in zip(xs_b, ys_b)]))
                if bare_cov >= 0.50 and grey_cov >= 0.70:
                    sx_new = int(round(hx + sgn * 0.52 * space))
                    t_frac = (sx_new - x0_b) / max(1.0, x1_b - x0_b)
                    end_new = int(round(y0_b + t_frac * (y1_b - y0_b)))
                    if (d == 'up' and float(h['cy']) - end_new >= 1.2 * space) or (d == 'down' and end_new - float(h['cy']) >= 1.2 * space):
                        h['stems'] = [{'direction': d, 'x': sx_new, 'end': end_new,
                                       'length': float(abs(float(h['cy']) - end_new)), 'from_beam_bridge': True}]
                        h['tails'] = {d: 1}
                        lh.setdefault('tails', {})[d] = max(1, lh.get('tails', {}).get(d, 0))
                        rh.setdefault('tails', {})[d] = max(1, rh.get('tails', {}).get(d, 0))
                        break

        # Fix G25A: Recover beamed stems/flags for filled heads bridged between two same-direction beamed neighbors.
        ink_g25 = layers['ink'] > 0
        stems_g25 = layers['stems'] > 0
        for h in heads:
            if h['hollow'] or len(h['stems']) != 1:
                continue
            st_i = h['staff']
            hx = float(h['cx'])
            st_bars = bars.get(st_i, [])
            cur_s = h['stems'][0]
            cur_d = cur_s['direction']
            # Case 1: Bogus long lost=True stem through empty white air bridged between opposite-direction beamed heads.
            if cur_s.get('lost') and float(cur_s.get('length', 0.0)) >= 3.2 * space:
                y_a = int(min(float(h['cy']), float(cur_s['end'])))
                y_b = int(max(float(h['cy']), float(cur_s['end'])))
                mid_pad = max(4, int(round(0.25 * (y_b - y_a))))
                sx_c = int(round(cur_s['x']))
                mid_ink = float(ink_g25[max(0, y_a + mid_pad):min(bh23, y_b - mid_pad),
                                        max(0, sx_c - 2):min(bw23, sx_c + 3)].any(axis=1).mean()) if (y_b - y_a) > 2 * mid_pad + 4 else 1.0
                if mid_ink < 0.25:
                    d_want = 'down' if cur_d == 'up' else 'up'
                    lefts = [
                        o for o in heads
                        if o is not h and o['staff'] == st_i and not o['hollow']
                        and 0.8 * space < hx - float(o['cx']) <= 5.5 * space
                        and any(s['direction'] == d_want for s in o['stems'])
                        and (o.get('tails') or {}).get(d_want, 0) >= 1
                        and not any(float(o['cx']) < bx < hx for bx in st_bars)
                    ]
                    rights = [
                        o for o in heads
                        if o is not h and o['staff'] == st_i and not o['hollow']
                        and 0.8 * space < float(o['cx']) - hx <= 5.5 * space
                        and any(s['direction'] == d_want for s in o['stems'])
                        and (o.get('tails') or {}).get(d_want, 0) >= 1
                        and not any(hx < bx < float(o['cx']) for bx in st_bars)
                    ]
                    if lefts and rights:
                        lh = min(lefts, key=lambda o: hx - float(o['cx']))
                        rh = min(rights, key=lambda o: float(o['cx']) - hx)
                        ls = next(s for s in lh['stems'] if s['direction'] == d_want)
                        rs = next(s for s in rh['stems'] if s['direction'] == d_want)
                        x0_b, x1_b = int(round(ls['x'])), int(round(rs['x']))
                        y0_b, y1_b = float(ls['end']), float(rs['end'])
                        if x1_b > x0_b + 8 and abs(y1_b - y0_b) <= 1.8 * space:
                            xs_b = np.arange(max(0, x0_b), min(bw23, x1_b + 1))
                            ys_b = np.round(np.linspace(y0_b, y1_b, len(xs_b))).astype(int)
                            bare_cov = float(np.mean([bare_g23[max(0, y - 5):min(bh23, y + 6), x].any() for x, y in zip(xs_b, ys_b)]))
                            if bare_cov >= 0.80:
                                sx_new = int(round(h['x0'])) if d_want == 'down' else int(round(h['x1']))
                                t_frac = (sx_new - x0_b) / max(1.0, x1_b - x0_b)
                                end_new = int(round(y0_b + t_frac * (y1_b - y0_b)))
                                if (d_want == 'up' and float(h['cy']) - end_new >= 1.2 * space) \
                                        or (d_want == 'down' and end_new - float(h['cy']) >= 1.2 * space):
                                    t_val = max(1, min((lh.get('tails') or {}).get(d_want, 1), (rh.get('tails') or {}).get(d_want, 1)))
                                    old_sx, old_end = int(round(cur_s['x'])), int(round(cur_s['end']))
                                    for mate in heads:
                                        if mate is not h and (
                                            mate['staff'] != st_i or mate['hollow'] or len(mate['stems']) != 1
                                            or mate['stems'][0]['direction'] != cur_d
                                            or abs(int(round(mate['stems'][0]['x'])) - old_sx) > 3
                                            or abs(int(round(mate['stems'][0]['end'])) - old_end) > 3
                                            or abs(float(mate['cx']) - hx) > 0.35 * space
                                        ):
                                            continue
                                        if mate is h or ((d_want == 'up' and float(mate['cy']) - end_new >= 1.0 * space)
                                                         or (d_want == 'down' and end_new - float(mate['cy']) >= 1.0 * space)):
                                            mate['stems'] = [{'direction': d_want, 'x': sx_new, 'end': end_new,
                                                              'length': float(abs(float(mate['cy']) - end_new)), 'from_beam_bridge': True}]
                                            mate['tails'] = {d_want: t_val}
                                    continue
            # Case 2: Stemmed head with tails==0 whose stem tip sits directly on a beam bridging two beamed neighbors,
            # or extending a >=2-note beamed run collinearly across a thick staff-line beam.
            if (h.get('tails') or {}).get(cur_d, 0) == 0 and not h.get('dot'):
                lefts = [
                    o for o in heads
                    if o is not h and o['staff'] == st_i and not o['hollow']
                    and 0.8 * space < hx - float(o['cx']) <= 4.5 * space
                    and any(s['direction'] == cur_d for s in o['stems'])
                    and (o.get('tails') or {}).get(cur_d, 0) >= 1
                    and not any(float(o['cx']) < bx < hx for bx in st_bars)
                ]
                rights = [
                    o for o in heads
                    if o is not h and o['staff'] == st_i and not o['hollow']
                    and 0.8 * space < float(o['cx']) - hx <= 4.5 * space
                    and any(s['direction'] == cur_d for s in o['stems'])
                    and (o.get('tails') or {}).get(cur_d, 0) >= 1
                    and not any(hx < bx < float(o['cx']) for bx in st_bars)
                ]
                sx_c, end_c = float(cur_s['x']), float(cur_s['end'])
                promoted_c2 = False
                if lefts and rights:
                    lh = min(lefts, key=lambda o: hx - float(o['cx']))
                    rh = min(rights, key=lambda o: float(o['cx']) - hx)
                    ls = next(s for s in lh['stems'] if s['direction'] == cur_d)
                    rs = next(s for s in rh['stems'] if s['direction'] == cur_d)
                    x0_b, x1_b = int(round(ls['x'])), int(round(rs['x']))
                    y0_b, y1_b = float(ls['end']), float(rs['end'])
                    if x1_b > x0_b + 8 and abs(y1_b - y0_b) <= 1.5 * space:
                        t_frac = (sx_c - x0_b) / max(1.0, x1_b - x0_b)
                        y_interp = y0_b + t_frac * (y1_b - y0_b)
                        if abs(end_c - y_interp) <= 0.35 * space:
                            xs_b = np.arange(max(0, x0_b), min(bw23, x1_b + 1))
                            ys_b = np.round(np.linspace(y0_b, y1_b, len(xs_b))).astype(int)
                            ink_cov = float(np.mean([ink_g25[max(0, y - 4):min(bh23, y + 5), x].any() for x, y in zip(xs_b, ys_b)]))
                            if ink_cov >= 0.85:
                                t_val = min((lh.get('tails') or {}).get(cur_d, 1), (rh.get('tails') or {}).get(cur_d, 1))
                                h.setdefault('tails', {})[cur_d] = max(1, t_val)
                                promoted_c2 = True
                if not promoted_c2 and (lefts or rights):
                    # Case 3: Outer end of a >=2-note beamed run whose final beam segment coincides with a staff line.
                    st_th = float(staves[st_i]['thick'])
                    for side_list, sgn in ((lefts, -1), (rights, 1)):
                        if not side_list:
                            continue
                        p1 = min(side_list, key=lambda o: abs(float(o['cx']) - hx))
                        p1_s = next(s for s in p1['stems'] if s['direction'] == cur_d)
                        p1x, p1y = float(p1_s['x']), float(p1_s['end'])
                        if abs(end_c - p1y) > 0.65 * space or not (0.8 * space <= abs(sx_c - p1x) <= 3.5 * space):
                            continue
                        # Confirm p1 itself has a same-direction beamed neighbor further in direction sgn (run >= 2).
                        p2s = [
                            o for o in heads
                            if o is not p1 and o is not h and o['staff'] == st_i and not o['hollow']
                            and 0.8 * space <= sgn * (float(o['cx']) - float(p1['cx'])) <= 3.5 * space
                            and any(s['direction'] == cur_d for s in o['stems'])
                            and (o.get('tails') or {}).get(cur_d, 0) >= 1
                            and not any(min(float(o['cx']), float(p1['cx'])) < bx < max(float(o['cx']), float(p1['cx'])) for bx in st_bars)
                        ]
                        if not p2s:
                            continue
                        p2 = min(p2s, key=lambda o: abs(float(o['cx']) - float(p1['cx'])))
                        p2_s = next(s for s in p2['stems'] if s['direction'] == cur_d)
                        p2x, p2y = float(p2_s['x']), float(p2_s['end'])
                        y_ext = p1y + (p1y - p2y) * (sx_c - p1x) / max(1.0, abs(p1x - p2x)) * (1.0 if p1x > p2x else -1.0)
                        if abs(end_c - y_ext) > 0.55 * space:
                            continue
                        xa, xb = int(round(min(p1x, sx_c))) + 6, int(round(max(p1x, sx_c))) - 6
                        if xb <= xa + 6:
                            continue
                        xs_seg = np.arange(max(0, xa), min(bw23, xb + 1))
                        ya_s = p1y if p1x < sx_c else end_c
                        yb_s = end_c if p1x < sx_c else p1y
                        ys_seg = np.round(np.linspace(ya_s, yb_s, len(xs_seg))).astype(int)
                        thicks = [int(ink_g25[max(0, y - 7):min(bh23, y + 8), x].sum()) for x, y in zip(xs_seg, ys_seg)]
                        if thicks and min(thicks) >= st_th and float(np.median(thicks)) >= st_th + 1.8 \
                                and float(np.mean(thicks)) >= st_th + 1.2:
                            h.setdefault('tails', {})[cur_d] = max(1, (p1.get('tails') or {}).get(cur_d, 1))
                            break

        # Fix G25B: Orphan beam-endpoint recovery — when a beamed stem has no same-direction beamed mate on
        # one side, directly check aligned outer chord notes across a stem-free vertical gap for a solid bare
        # beam segment terminating cleanly at that notehead's stem-side edge.
        for o in heads:
            if o['hollow'] or len(o['stems']) != 1:
                continue
            os_d = o['stems'][0]['direction']
            os_t = (o.get('tails') or {}).get(os_d, 0)
            if os_t < 1:
                continue
            st_i = o['staff']
            st_bars = bars.get(st_i, [])
            ox, oy = int(round(o['stems'][0]['x'])), int(round(o['stems'][0]['end']))
            opp_d = 'up' if os_d == 'down' else 'down'
            for side in (-1, 1):
                for h in heads:
                    if h is o or h['staff'] != st_i or h['hollow'] or len(h['stems']) != 1:
                        continue
                    hs = h['stems'][0]
                    if hs['direction'] != opp_d:
                        continue
                    edge_h = int(round(h['x0'])) if os_d == 'down' else int(round(h['x1']))
                    dx_s = side * (edge_h - ox)
                    if not (1.2 * space <= dx_s <= 4.0 * space):
                        continue
                    if any(min(ox, edge_h) < bx < max(ox, edge_h) for bx in st_bars):
                        continue
                    if any(
                        m is not o and m['staff'] == st_i and not m['hollow']
                        and any(s['direction'] == os_d and 0.65 * space <= side * (float(s['x']) - ox) <= dx_s + 0.65 * space
                                for s in m['stems'])
                        for m in heads
                    ):
                        continue
                    mates = [
                        m for m in heads
                        if m is not h and m['staff'] == st_i and not m['hollow']
                        and len(m['stems']) == 1 and m['stems'][0]['direction'] == opp_d
                        and abs(float(m['stems'][0]['x']) - float(hs['x'])) <= 0.25 * space
                    ]
                    if len(mates) < 2:
                        continue
                    if os_d == 'down':
                        near_m = min(mates, key=lambda m: float(m['place']))
                        if float(near_m['place']) - float(h['place']) < 1.5:
                            continue
                        g0, g1 = int(near_m['y1']) + 1, int(h['y0'])
                    else:
                        near_m = max(mates, key=lambda m: float(m['place']))
                        if float(h['place']) - float(near_m['place']) < 1.5:
                            continue
                        g0, g1 = int(h['y1']) + 1, int(near_m['y0'])
                    if g1 - g0 < 4:
                        continue
                    opp_sx = int(round(hs['x']))
                    gap_stem = float(stems_g25[max(0, g0):min(bh23, g1),
                                               max(0, opp_sx - 2):min(bw23, opp_sx + 3)].any(axis=1).mean())
                    if gap_stem > 0.15:
                        continue
                    # Test whether a solid bare beam runs from (ox, oy) to edge_h and stops cleanly past edge_h.
                    xa, xb = min(ox, edge_h), max(ox, edge_h)
                    xs_seg = np.arange(max(0, xa), min(bw23, xb + 1))
                    if len(xs_seg) < 12:
                        continue
                    matched_by = None
                    for slope in (0.0, 0.05, -0.05, 0.10, -0.10, 0.15, -0.15, 0.20, -0.20):
                        by_e = int(round(oy + slope * (edge_h - ox)))
                        if (os_d == 'down' and by_e - float(h['cy']) < 1.2 * space) \
                                or (os_d == 'up' and float(h['cy']) - by_e < 1.2 * space):
                            continue
                        ys_seg = np.round(oy + slope * (xs_seg - ox)).astype(int)
                        if ys_seg.min() < 4 or ys_seg.max() >= bh23 - 4:
                            continue
                        cov = float(np.mean([bare_g23[y - 4:y + 5, x].any() for x, y in zip(xs_seg, ys_seg)]))
                        if cov >= 0.90:
                            # Confirm the beam actually ends near edge_h (no continuous ink 0.35*sp..0.80*sp beyond).
                            past_xs = [edge_h + side * step for step in range(max(4, int(round(0.30 * space))), int(round(0.80 * space)) + 1)]
                            past_hits = [bare_g23[max(0, int(round(oy + slope * (px - ox))) - 4):min(bh23, int(round(oy + slope * (px - ox))) + 5), px].any()
                                         for px in past_xs if 0 <= px < bw23]
                            if past_hits and float(np.mean(past_hits)) <= 0.20:
                                matched_by = by_e
                                break
                    if matched_by is not None:
                        h['stems'] = [{'direction': os_d, 'x': edge_h, 'end': matched_by,
                                       'length': float(abs(float(h['cy']) - matched_by)), 'from_beam_bridge': True}]
                        h['tails'] = {os_d: os_t}
                        break

        # Fix G26: Facing slanted-beam pair propagation — when two adjacent same-direction stems have facing
        # marks (right=True on left, right=False on right), solid ink along their tip-to-tip line, and one
        # already has tails>=1 while the other has tails==0, propagate tails=1 to the partner.
        for lh in heads:
            if lh['hollow'] or not lh['stems']:
                continue
            st_i = lh['staff']
            st_bars = bars.get(st_i, [])
            for ls in lh['stems']:
                d = ls['direction']
                if not any(m.get('right') for m in (ls.get('marks') or [])):
                    continue
                lt = (lh.get('tails') or {}).get(d, 0)
                lx, ly = float(ls['x']), float(ls['end'])
                for rh in heads:
                    if rh is lh or rh['staff'] != st_i or rh['hollow'] or not rh['stems']:
                        continue
                    for rs in rh['stems']:
                        if rs['direction'] != d:
                            continue
                        rx, ry = float(rs['x']), float(rs['end'])
                        if not (0.8 * space <= rx - lx <= 3.5 * space and abs(ry - ly) <= 1.5 * space):
                            continue
                        if any(lx < bx < rx for bx in st_bars):
                            continue
                        if not any(not m.get('right') for m in (rs.get('marks') or [])):
                            continue
                        rt = (rh.get('tails') or {}).get(d, 0)
                        if (lt >= 1) == (rt >= 1):
                            continue
                        xs_b = np.arange(max(0, int(round(lx))), min(bw23, int(round(rx)) + 1))
                        if len(xs_b) < 8:
                            continue
                        ys_b = np.round(np.linspace(ly, ry, len(xs_b))).astype(int)
                        ink_cov = float(np.mean([ink_g25[max(0, y - 5):min(bh23, y + 6), x].any() for x, y in zip(xs_b, ys_b)]))
                        if ink_cov >= 0.70:
                            if lt >= 1 and rt == 0:
                                rh.setdefault('tails', {})[d] = 1
                            elif rt >= 1 and lt == 0:
                                lh.setdefault('tails', {})[d] = 1

    # Detect printed eighth and sixteenth rests plus optional neural rest candidates, then apply rest dots.
    short_rests = eighth_rests(layers, ends, heads, bars)
    all_rests = rests + blocks + short_rests
    neural_rests_fn = getattr(_rests_mod, 'neural_rest_candidates', None)
    if neural_rests_fn is not None and neural_on:
        all_rests = all_rests + neural_rests_fn(layers, ends, heads, bars, all_rests, weights=sym_w)
    for rest in all_rests:
        base_len = Fraction(rest.get('length', 1))
        if base_len in (Fraction(2), Fraction(1), Fraction(1, 2)) and rest_dot(layers, rest):
            rest['length'] = base_len * Fraction(3, 2)
            rest['dot'] = True
    opening_meter, meter_changes = page_meter(layers, begin['starts'], times, ends)
    effective_meter = opening_meter or meter_before
    prelim_beats = Fraction(effective_meter[0] * 4, effective_meter[1]) if effective_meter else None
    parts = [[] for _ in range(width)]
    notes, part_notes = [], []
    note_pairs: list[tuple[dict, dict]] = []
    plans = {index: staff_columns(staff, [head for head in heads if head['staff'] == index], bars[index], space,
                                  bar_beats=prelim_beats)
             for index, staff in enumerate(staves)}
    # Guard against marks-free StemNet 0->1 flips caused by slurs/hairpins grazing a quarter-note stem tip:
    # if a metered integer-beat bar's voice total has an impossible 1/2-beat parity and holds a unique
    # marks-free StemNet 0->1 flip with no other fractional-beat notes or rests, revert it back to a quarter note.
    if prelim_beats is not None and prelim_beats > 0 and prelim_beats % 1 == 0:
        for index, staff in enumerate(staves):
            reverted = False
            st_bars = bars.get(index, [])
            st_frac_rests = [0.5 * (r['x0'] + r['x1']) for r in all_rests
                             if r.get('staff') == index and Fraction(r.get('length', 1)) % 1 != 0]
            for bar_i, bar_cols in enumerate(plans[index]):
                if not bar_cols:
                    continue
                bx0 = st_bars[bar_i - 1] if bar_i > 0 and bar_i - 1 < len(st_bars) else 0.0
                bx1 = st_bars[bar_i] if bar_i < len(st_bars) else float('inf')
                if any(bx0 <= rx <= bx1 for rx in st_frac_rests):
                    continue
                for v_id in (1, 2):
                    v_evs = [ev for col in bar_cols for ev in col if ev.get('voice') == v_id]
                    if not v_evs:
                        continue
                    # Sum unique-column voice durations in this bar.
                    col_durs = []
                    nomark_heads = []
                    for col in bar_cols:
                        ce = [ev for ev in col if ev.get('voice') == v_id]
                        if not ce:
                            continue
                        col_durs.append(min(ev['length'] for ev in ce))
                        for ev in ce:
                            h_ev = ev.get('head')
                            want_dir = 'up' if v_id == 1 else 'down'
                            if h_ev is not None and h_ev.get('stemnet_nomark_01') == want_dir and ev['length'] == Fraction(1, 2):
                                nomark_heads.append((h_ev, want_dir))
                    sum_v = sum(col_durs, Fraction(0))
                    frac_cols = sum(1 for d in col_durs if d % 1 != 0)
                    if (len(nomark_heads) == 1 and sum_v >= prelim_beats - Fraction(1, 2)
                            and (sum_v == prelim_beats - Fraction(1, 2)
                                 or (sum_v % 1 == Fraction(1, 2) and frac_cols == 1))):
                        h_rev, d_rev = nomark_heads[0]
                        h_rev.setdefault('tails', {})[d_rev] = 0
                        h_rev.pop('stemnet_nomark_01', None)
                        h_rev.pop('stemnet_flip', None)
                        reverted = True
            if reverted:
                plans[index] = staff_columns(staff, [head for head in heads if head['staff'] == index], bars[index], space,
                                             bar_beats=prelim_beats)
    # Normalize single-stem homophonic part slots across all systems on the page to voice 1.
    for slot in range(width):
        slot_indices = [idx for idx, st in enumerate(staves) if st['number'] == slot]
        slot_cols = [
            [ev for ev in col if not ev.get('rest')]
            for idx in slot_indices for bar in plans[idx] for col in bar
        ]
        slot_cols = [col for col in slot_cols if col]
        if not slot_cols:
            continue
        two_v_cols = sum(1 for col in slot_cols if len({ev['voice'] for ev in col}) == 2)
        v1_st = [ev['place'] for col in slot_cols
                 if len({ev['voice'] for ev in col}) == 1 and col[0]['voice'] == 1
                 for ev in col if ev['stem_x'] is not None]
        v2_st = [ev['place'] for col in slot_cols
                 if len({ev['voice'] for ev in col}) == 1 and col[0]['voice'] == 2
                 for ev in col if ev['stem_x'] is not None]
        is_homophonic = two_v_cols <= 0.12 * len(slot_cols) and (
            (not v1_st and bool(v2_st))
            or (bool(v1_st) and bool(v2_st) and (sum(v1_st) / len(v1_st)) < (sum(v2_st) / len(v2_st)))
        )
        if is_homophonic:
            for idx in slot_indices:
                for bar in plans[idx]:
                    if all(len({ev['voice'] for ev in col if not ev.get('rest')}) <= 1 for col in bar):
                        for col in bar:
                            for ev in col:
                                if not ev.get('rest'):
                                    ev['voice'] = 1
    # Infer an opening meter on excerpt pages that have mid-page meter changes and no printed opening meter.
    infer_fn = getattr(_meter_mod, 'infer_opening_meter', None)
    if opening_meter is None and meter_before is None and meter_changes and infer_fn is not None:
        first_change_sys = min(staves[idx]['system'] for idx in meter_changes)
        pre_sys_ids = sorted({staff['system'] for staff in staves if staff['system'] < first_change_sys})
        if not pre_sys_ids:
            pre_sys_ids = sorted({staff['system'] for staff in staves})
        pre_sums = [
            value
            for sys_id in pre_sys_ids
            for value in bar_sums({idx: plans[idx] for idx, st in enumerate(staves) if st['system'] == sys_id},
                                  bars, space, rests)
        ]
        inferred = infer_fn(pre_sums)
        if inferred is not None:
            opening_meter = inferred
            effective_meter = inferred
    # Bar-beat corroboration for stacked handwritten opening meters whose top digit was misread as '2':
    # (a) 2/2 where System 0 Bar 0 clearly sums to 6 quarter beats (min >= 5, max == 6) -> 3/2;
    # (b) 2/4 with no mid-page meter changes where >=3 full bars (>=50%) share N in {3, 4, 6} beats and <=1 bar is 2 -> N/4.
    if opening_meter is not None and opening_meter[2] is None:
        if opening_meter[:2] == (2, 2):
            sys0_b0 = []
            for idx, st in enumerate(staves):
                if st['system'] != 0 or not plans.get(idx):
                    continue
                b0_cols = plans[idx][0]
                if not b0_cols:
                    continue
                v_tots: dict[int, Fraction] = {}
                for col in b0_cols:
                    for v_id in {ev['voice'] for ev in col}:
                        ce = [ev for ev in col if ev['voice'] == v_id]
                        v_tots[v_id] = v_tots.get(v_id, Fraction(0)) + min(ev['length'] for ev in ce)
                if v_tots:
                    sys0_b0.append(max(v_tots.values()))
            if sys0_b0 and Fraction(6) <= max(sys0_b0) <= Fraction(7) and min(sys0_b0) >= Fraction(5):
                opening_meter = (3, 2, None)
                effective_meter = opening_meter
        elif opening_meter[:2] == (2, 4) and not meter_changes:
            from collections import Counter as _MeterCounter
            sys_ids_m = sorted({st['system'] for st in staves})
            all_b_sums = [
                Fraction(val).limit_denominator(16)
                for sid_m in sys_ids_m
                for val in bar_sums({i: plans[i] for i, s in enumerate(staves) if s['system'] == sid_m}, bars, space, rests)
                if val is not None and val > 0
            ]
            if len(all_b_sums) >= 3:
                mcnt = _MeterCounter(all_b_sums)
                top_len, top_n = max(mcnt.items(), key=lambda kv: (kv[1], kv[0]))
                if top_len in (Fraction(3), Fraction(4), Fraction(6)) and top_n >= 3 \
                        and top_n / len(all_b_sums) >= 0.50 and mcnt.get(Fraction(2), 0) <= 1:
                    opening_meter = (int(top_len), 4, None)
                    effective_meter = opening_meter
    bar_beats = Fraction(effective_meter[0] * 4, effective_meter[1]) if effective_meter else None
    # Attach StemNet probabilities to plan events for the global music-grammar solver.
    for plan in plans.values():
        for bar in plan:
            for col in bar:
                for ev in col:
                    head = ev.get('head') or {}
                    direction = 'up' if ev.get('voice') == 1 else 'down'
                    stems = head.get('stems', [])
                    st_match = next((s for s in stems if s['direction'] == direction),
                                    stems[0] if len(stems) == 1 else None)
                    if st_match is not None and st_match.get('stemnet') is not None:
                        ev['stemnet'] = st_match['stemnet']
    # Music check: the voices of a system agree on the length of each step from column to column.
    agreed = 0
    if CHECK:
        sys_ids = sorted({staff['system'] for staff in staves})
        systems = [{index: plans[index] for index, staff in enumerate(staves) if staff['system'] == system}
                   for system in sys_ids]
        # The sum that most bars of the page have: a bar with one open step is as long (scorereader.music.BAR_FULL).
        # On a page whose bars keep their length, a bar that is too long is looked at too (scorereader.music.BAR_OVER).
        sums = [value for own in systems for value in bar_sums(own, bars, space, rests)]
        full, steady = full_sum(sums), full_sum(sums, _music.BAR_OVER) if _music.BAR_OVER else None
        cur_sys_meter = effective_meter
        for sys_idx, own in zip(sys_ids, systems):
            agreed += agree_lengths(own, bars, space, rests, full, steady)
            sys_changes = {idx: meter_changes[idx] for idx in own if idx in meter_changes}
            agreed += _grammar.solve_system_durations(
                own, bars, space, all_rests, cur_sys_meter,
                is_first_system=(sys_idx == 0), meter_changes=sys_changes or None,
            )
            if sys_changes:
                last_ch = max((item for chs in sys_changes.values() for item in chs), key=lambda item: item[0])
                cur_sys_meter = last_ch[1]
    # The ison of a chant page (one staff for the melody): the letters over the staff name its note (scorereader.drone).
    # It is a part of its own after the melody; its notes are in no list of notes, so no syllable is set under them.
    drone, holding = [], {}
    places = voice_places(staves, plans) if REST_VOICE else {}
    staff_holds: dict[int, list[dict]] = {}
    if holds:
        staff_head_xs: dict[int, list[dict]] = {idx: [] for idx in range(len(staves))}
        for h in heads:
            staff_head_xs.setdefault(h['staff'], []).append(h)
        for hold in holds:
            hx = float(hold['x'])
            dome = bool(hold.get('dome', True))
            best: tuple[float, int] | None = None
            for st_idx, st in enumerate(staves):
                if not (st['x0'] - 2.0 * space <= hx <= st['x1'] + 2.0 * space):
                    continue
                r0, r4 = float(st['rows'][0]), float(st['rows'][4])
                if dome:
                    if not (r0 - 8.0 * space <= hold['bottom'] <= r4 + 1.5 * space):
                        continue
                    v_gap = max(0.0, r0 - float(hold['bottom'])) + (0.1 * (float(hold['bottom']) - r0) if hold['bottom'] > r0 else 0.0)
                else:
                    if not (r0 - 1.5 * space <= hold['top'] <= r4 + 8.0 * space):
                        continue
                    v_gap = max(0.0, float(hold['top']) - r4) + (0.1 * (r4 - float(hold['top'])) if hold['top'] < r4 else 0.0)
                has_head = any(
                    abs(float(h['cx']) - hx) <= 1.2 * space
                    and (h['cy'] > hold['top'] - 0.5 * space if dome else h['cy'] < hold['bottom'] + 0.5 * space)
                    for h in staff_head_xs.get(st_idx, [])
                )
                if not has_head:
                    continue
                if best is None or v_gap < best[0]:
                    best = (v_gap, st_idx)
            if best is not None:
                staff_holds.setdefault(best[1], []).append(hold)
    for index, staff in enumerate(staves):
        staff_rests = [r for r in all_rests if r['staff'] == index]
        # Exclude blocks trapped between stems (ties printed into staff lines).
        if REST_APART is not None:
            note_stub = [{'head': ev['head']} for bar in plans[index] for col in bar for ev in col if ev.get('head')]
            staff_rests = [r for r in staff_rests if r.get('kind') != 'block' or not _between_stems(r, note_stub, space)]
        plan_with_rests, leftover_rests = _insert_shared_rests(staff, plans[index], bars[index], staff_rests, space, bar_beats)
        if parts[staff['number']] and plan_with_rests and plan_with_rests[0]:
            prev_tied_alters = {
                int(round(n['place'])): int(n['alter'])
                for n in parts[staff['number']][-1].get('notes', [])
                if not n.get('rest') and n.get('tie_start') and n.get('place') is not None
            }
            if prev_tied_alters:
                for ev in plan_with_rests[0][0]:
                    if not ev.get('rest') and ev.get('head') and ev['head'].get('tie_stop') and ev['head'].get('sign') is None:
                        pl = int(round(ev['head']['place']))
                        if pl in prev_tied_alters:
                            ev['head']['tied_alter'] = prev_tied_alters[pl]
        built = build_staff(staff, [], bars[index], clefs[index], keys[index], space, plan_with_rests)
        if width == 1 and built:
            marks = [[] for _ in built]
            for mark in letters[index]:
                later = [number for number, bar in enumerate(plan_with_rests) if any(column[0]['x'] >= mark['x'] - 0.6 * space for column in bar)]
                marks[later[0] if later else len(built) - 1].append(mark)

            def pitch(event: dict, staff=staff, index=index) -> dict:
                return build_staff(staff, [], [], clefs[index], keys[index], space, [[[dict(event, voice=1)]]])[0][0]

            for bar in held(built, marks, pitch, space, holding):
                drone.append({'notes': [{name: value for name, value in note.items() if name != 'head'} for note in bar],
                              'clef': clefs[index], 'key': keys[index]})
        quiet = voice_rests(staff, built, plan_with_rests, bars[index], leftover_rests, space,
                            places.get(staff['number'])) if REST_VOICE else {}
        if staff_holds.get(index):
            built_notes = [n for bar in built for n in bar if not n.get('rest')]
            for hold in staff_holds[index]:
                hx = float(hold['x'])
                dome = bool(hold.get('dome', True))
                cands = [
                    n for n in built_notes
                    if abs(float(n['x']) - hx) <= 1.2 * space
                    and (n['head']['cy'] > hold['top'] - 0.5 * space if dome else n['head']['cy'] < hold['bottom'] + 0.5 * space)
                ]
                if not cands:
                    continue
                target_x = min(cands, key=lambda n: abs(float(n['x']) - hx))['x']
                col_notes = [n for n in cands if abs(float(n['x']) - target_x) <= 0.6 * space]
                col_voices = {int(n['voice']) for n in col_notes}
                has_opposite = any(
                    other is not hold and bool(other.get('dome', True)) != dome
                    and abs(float(other['x']) - hx) <= 1.2 * space
                    for other in staff_holds[index]
                )
                if len(col_voices) > 1 and has_opposite:
                    want_voice = 1 if dome else 2
                    for n in col_notes:
                        if int(n['voice']) == want_voice:
                            n['fermata'] = True
                else:
                    for n in col_notes:
                        n['fermata'] = True
        first = len(parts[staff['number']])
        if first > 0 and built:
            _page_ties(parts[staff['number']][:first], [{'notes': b} for b in built])
        staff_edges = [x for x in sorted(bars[index]) if staff['x0'] + 2 * space < x < staff['x1'] - space]
        change_bars = {sum(1 for x in staff_edges if x < cx): m for cx, m in meter_changes.get(index, [])}
        bar_slots = [sum(1 for x in staff_edges if x < bar_plan[0][0]['x']) if (bar_plan and bar_plan[0]) else num
                     for num, bar_plan in enumerate(plan_with_rests)]
        rep_fwd: set[int] = set()
        rep_bwd: set[int] = set()
        for raw_slot, rep_flags in (page_repeats.get(index) or {}).items():
            if not bar_slots or not isinstance(rep_flags, dict):
                continue
            if rep_flags.get('forward'):
                target = next((num for num, slot in enumerate(bar_slots) if slot >= raw_slot), len(bar_slots) - 1)
                rep_fwd.add(target)
            if rep_flags.get('backward'):
                target = next((num for num in range(len(bar_slots) - 1, -1, -1) if bar_slots[num] <= raw_slot), 0)
                rep_bwd.add(target)
        active_bar_meter = effective_meter
        for number, bar in enumerate(built):
            bar_entry = {'notes': bar, 'clef': clefs[index], 'key': keys[index]}
            if number in rep_fwd:
                bar_entry['repeat_forward'] = True
            if number in rep_bwd:
                bar_entry['repeat_backward'] = True
            if opening_meter is not None and not parts[staff['number']] and number == 0:
                bar_entry['time'] = opening_meter
                active_bar_meter = opening_meter
            elif number in change_bars:
                bar_entry['time'] = change_bars[number]
                active_bar_meter = change_bars[number]
            parts[staff['number']].append(bar_entry)
            if quiet.get(number):
                parts[staff['number']][-1]['rests'] = quiet[number]
            bar_target = Fraction(active_bar_meter[0] * 4, active_bar_meter[1]) if active_bar_meter else None
            bar_end = max((item['onset'] + item['length'] for item in bar), default=Fraction(0))
            bar_sum_ok = (bar_end == bar_target) if (bar_target is not None and bar) else None
            for note in bar:
                if note.get('rest'):
                    continue
                head = note.pop('head')
                head['resolved_alter'] = int(note['alter'])
                part_notes.append(note)
                stems = head['stems']
                stem = next((s for s in stems if (s['direction'] == 'up') == (note['voice'] == 1)),
                            stems[0] if len(stems) == 1 else None)
                conf = _grammar.note_confidence(note, head, stem, bar_sum_ok=bar_sum_ok)
                notes.append(dict(note, staff=index, bar=number, onset=float(note['onset']), length=float(note['length']),
                                  agreed=note.get('agreed', False), votes=note.get('votes'), confidence=conf,
                                  mark={'wide': int(head['x1'] - head['x0'] + 1), 'high': int(head['y1'] - head['y0'] + 1),
                                        'y': float(head['cy']), 'at': float(head['place']), 'hollow': bool(head['hollow']),
                                        'hole': float(head.get('hole', 0)), 'core': head.get('core'), 'alt': head.get('alt'), 'thin': bool(head.get('thin')), 'dot': bool(head.get('dot')), 'triplet': bool(head.get('triplet')),
                                        'sign': head.get('sign'), 'stems': [s['direction'] for s in head['stems']],
                                        'stem': {'x': float(stem['x']), 'end': float(stem['end']), 'tails': head['tails'].get(stem['direction'], 0),
                                                 'marks': stem.get('marks', [])} if stem else None}))
                note_pairs.append((note, notes[-1]))
        for grace in (grace for grace in graces if grace['staff'] == index):
            later = [(number, note) for number, bar in enumerate(built) for note in bar
                     if not note.get('rest') and note['x'] > grace['cx']]
            if not later:
                continue
            number, note = min(later, key=lambda item: (item[1]['x'], -item[1]['midi']))
            place = int(round(grace['place']))
            step, alter, octave, midi = pitch_of(place, clefs[index], key_alters(keys[index]).get((MIDDLE[clefs[index]] + place) % 7, 0))
            parts[staff['number']][first + number].setdefault('graces', []).append(
                {'onset': note['onset'], 'voice': note['voice'], 'step': step, 'alter': alter, 'octave': octave, 'midi': midi,
                 'x': float(grace['cx'])})
            grace.update(step=step, alter=alter, octave=octave, bar=number)
    for pn, rn in note_pairs:
        rn['tie_start'] = pn.get('tie_start', False)
        rn['tie_stop'] = pn.get('tie_stop', False)
    names = {}
    if any(bar['notes'] for bar in drone):
        parts.append(drone)
        names[width] = 'Ison'
    # The notes are read: the step of the words gets the rows that stand staggered too.
    words = layers['words'] = word_rows(layers)
    layers['ocr_heads'] = heads
    layers['ocr_bars'] = bars
    return {'musicxml': musicxml(parts, title, names), 'parts': parts, 'names': names, 'notes': notes, 'part_notes': part_notes, 'title': title,
            'staves': len(staves), 'systems': len({staff['system'] for staff in staves}), 'key': key, 'clefs': clefs, 'layers': layers,
            'meter': effective_meter, 'opening_meter': opening_meter,
            'system_clefs': [system_clefs[number] for number in sorted(system_clefs)],
            'ties_out': [
                ([staves[head['staff']]['number'], int(round(head['place'])), int(head['resolved_alter'])]
                 if 'resolved_alter' in head else [staves[head['staff']]['number'], int(round(head['place']))])
                for head in heads if head.get('tie_out')
            ],
            'heads': heads, 'note_signs': found, 'starts': begin['starts'], 'ends': ends, 'bars': bars, 'signs': symbols['signs'],
            'keys': [start['key'] for start in begin['starts']], 'staff_keys': keys, 'ties': ties, 'slurs': slurs, 'repeats': page_repeats, 'words': words, 'triplets': triplets,
            'rests': all_rests, 'fermatas': holds, 'times': [([start['time']] if start.get('time') else []) + times.get(index, [])
                      for index, start in enumerate(begin['starts'])]}
