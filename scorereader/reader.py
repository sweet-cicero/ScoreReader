"""Reads a clean page with the reader's own symbol step: no model, no network, only rules on the ink.

The steps: the layers of the ink (scorereader.layers), the symbols on them (scorereader.symbols), the clef and the key
signature at the start of each staff (scorereader.starts), the sharps, flats and naturals before a note
(scorereader.signs), the ties (scorereader.ties), and the music rules that turn the symbols into notes (scorereader.music).

The yardstick (bench/yardstick, copisteria's network) gives the same kind of result for the same clean page, so the
two can be measured side by side on the test kit. Nothing of it is loaded here.
"""
from __future__ import annotations

import math
from fractions import Fraction

import cv2
import numpy as np

from . import articulations, cautionary, dynamics, expression, hairpins, markings, ornaments, scan_dynamics, scan_fragments
from .drone import diamond_breves, is_bare_breve, is_diamond_breve, letter_marks, start_breves, stemless_isons, without_breves
from .fermatas import fermatas, on_fermata
from .hymn import _page_ties, align_systems
from .layers import read_layers
from .meter import COMMON_ROWS, mid_signs, page_meter
from . import meter as _meter_mod
from . import piano
from .music import MIDDLE, agree_lengths, bar_sums, build_staff, full_sum, held, key_alters, musicxml, pitch_of, staff_columns
from .music import meter_change_bar as _meter_change_bar
from . import ledger as _ledger_mod
from . import music as _music
from . import classify
from . import grammar as _grammar
from . import headnet
from . import handdet as _handdet_mod
from . import notenet as _notenet_mod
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
from .ties import outgoing, read_ties
from .triplets import mark_triplets
from .words import cut_stems, lyric_rows, word_bands, word_rows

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
    if stem_at(block['x0'] - REST_APART * space, block['x0']) and stem_at(block['x1'], block['x1'] + REST_APART * space):
        return True
    # Also reject a narrow beam/slur fragment (<= 1.15*sp) trapped horizontally between two adjacent short notes (<= 1/2 beat).
    if (float(block['x1']) - float(block['x0'])) <= 1.15 * space and abs(float(block.get('middle', 0.0))) <= 1.35:
        bx0_s, bx1_s = float(block['x0']), float(block['x1'])
        left_8 = any(
            note.get('length') is not None and Fraction(note['length']) <= Fraction(1, 2)
            and 0.0 < bx0_s - float(note.get('x', note['head']['cx'])) <= 2.6 * space
            and any((st['direction'] == 'down' and middle > float(note['head']['cy']))
                    or (st['direction'] == 'up' and middle < float(note['head']['cy']))
                    for st in note['head']['stems'])
            for note in notes
        )
        right_8 = left_8 and any(
            note.get('length') is not None and Fraction(note['length']) <= Fraction(1, 2)
            and 0.0 < float(note.get('x', note['head']['cx'])) - bx1_s <= 2.6 * space
            and any((st['direction'] == 'down' and middle > float(note['head']['cy']))
                    or (st['direction'] == 'up' and middle < float(note['head']['cy']))
                    for st in note['head']['stems'])
            for note in notes
        )
        if left_8 and right_8:
            return True
    return False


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


def _highlight_rests(notes: list[dict], blocks: list[dict], repaired: list, space: float) -> list[dict]:
    """Keep two printed quarter rests above a half note in a repaired stripe."""
    if len(notes) != 1 or len(blocks) != 2:
        return []
    note = notes[0]
    if note.get('rest') or not note.get('head') or note['voice'] != 2 or note['onset'] != 0 or note['length'] != 2:
        return []
    x, y = note['x'], note['head']['cy']
    if not any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in repaired):
        return []
    if not all(r.get('kind') == 'quarter' and r['bottom'] < y and abs(x - r['x']) <= 1.5 * space
               for r in blocks):
        return []
    left, right = sorted(blocks, key=lambda r: r['x'])
    if not left['x1'] < x < right['x0']:
        return []
    return [dict(voice=1, onset=Fraction(t), length=Fraction(1), keep_boundary=True) for t in (0, 1)]


def _bar_span(lines: list[float], index: int, right: float = float('inf')) -> tuple[float, float]:
    """Return the measure limits for the rest and dot checks. The first measure has no preceding barline."""
    left = lines[index - 1] if 0 < index <= len(lines) else 0.0
    return left, lines[index] if index < len(lines) else right


def voice_rests(staff: dict, built: list[list[dict]], plan: list, bars: list[float], blocks: list[dict], space: float,
                means: dict | None = None, repaired: list | None = None) -> dict:
    """The printed rests of a staff as rests of its voices (see REST_VOICE and REST_QUARTER): {bar number: [{'voice',
    'onset', 'length'}]}.
    `means` holds the mean place of each voice of the staff (voice_places())."""
    if not blocks or len(built) != len(plan):
        return {}
    edges = [x for x in sorted(bars) if staff['x0'] + 2 * space < x < staff['x1'] - space]
    measures = [sum(1 for x in edges if x < bar[0][0]['x']) if (bar and bar[0]) else num for num, bar in enumerate(plan)]
    out, alone, quarters = {}, [], {}
    if repaired:
        for number, bar in enumerate(built):
            in_bar = [r for r in blocks if sum(x < r['x'] for x in edges) == measures[number]]
            pair = _highlight_rests(bar, in_bar, repaired, space)
            if pair:
                out[number] = pair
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
            begin = _music.rest_gap_start(built[number], block, voice, begin, until)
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
            all_bxs = sorted(bars)
            b_left = max((x for x in all_bxs if x < block['x']), default=float(staff['x0']))
            b_right = min((x for x in all_bxs if x > block['x']), default=float(staff['x1']))
            near = (
                min(abs(x - block['x']) for x in xs) <= ALONE_NEAR * space
                or (bool(block.get('hangs')) and not bool(block.get('sits'))
                    and abs(float(block.get('middle', 0.0))) <= 1.55
                    and bool(edges) and (b_right - b_left) <= 36.0 * space)
            )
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
        notes = [note for number in run for note in built[number] if not note.get('rest')]
        if not notes:
            continue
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


def other_time(head: dict, staves: list[dict], starts: list[dict], times: dict, space: float,
               allow_paired_mid: bool = False) -> bool:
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
        for sign in signs(index):
            if abs(index - own) != closest and not (allow_paired_mid and sign.get('paired_mid')):
                continue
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


def _rest_length(rest: dict, empty_bar: bool, bar_beats: Fraction | None, solo_empty: bool = False) -> Fraction:
    """Computes the musical duration of a rest, using bar_beats for solitary block rests in empty bars."""
    kind = rest.get('kind', 'quarter')
    length = Fraction(rest.get('length', 1))
    if kind == 'block':
        if rest.get('dot'):
            return length
        if empty_bar and bar_beats is not None and bar_beats >= 2 \
                and (rest.get('hangs') or rest.get('whole_bar') or solo_empty):
            return bar_beats
        if rest.get('hangs') and not rest.get('sits'):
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
                         bar_beats: Fraction | None = None,
                         meter_changes: list[tuple[float, tuple[int, int, str | None]]] | None = None,
                         printed_photocopy: bool = False,
                         sibling_bar_beats: dict[int, Fraction] | None = None, *,
                         layers: dict | None = None, detected: list[dict] | None = None,
                         inherited_meter: bool = False) -> tuple[list[list[list[dict]]], list[dict]]:
    """Inserts shared-column and non-spanned rests into bar plans before build_staff() so onsets advance cleanly.

    Returns (updated_plan, leftover_single_voice_rests) where leftover rests overlap another voice's notes,
    represent a silent voice's hanging whole-bar rest in a bar with notes, or are spanned by another voice
    (handled by voice_rests()).
    """
    if not rest_list:
        return plan, []
    edges = [x for x in sorted(bars) if staff['x0'] + 2 * space < x < staff['x1'] - space]
    plan_note_xs = [float(ev['x']) for bar in plan for col in bar for ev in col if not ev.get('rest')]
    change_by_bar: dict[int, Fraction] = {}
    for cx, m_tup in (meter_changes or ()):
        if m_tup and m_tup[1]:
            change_by_bar[_meter_change_bar(float(cx), edges, plan_note_xs, space)] = Fraction(int(m_tup[0]) * 4, int(m_tup[1]))
    bar_map: dict[int, list[list[dict]]] = {}
    for bar in plan:
        if bar and bar[0]:
            m_idx = sum(1 for x in edges if x < bar[0][0]['x'])
            bar_map[m_idx] = [list(col) for col in bar]

    by_bar: dict[int, list[dict]] = {}
    for rest in sorted(rest_list, key=lambda r: r['x']):
        m_idx = sum(1 for x in edges if x < rest['x'])
        by_bar.setdefault(m_idx, []).append(rest)

    max_m = max(list(by_bar) + list(change_by_bar) + [0])
    beats_at: dict[int, Fraction | None] = {}
    cur_beats = bar_beats
    for mi in range(max_m + 1):
        if mi in change_by_bar:
            cur_beats = change_by_bar[mi]
        beats_at[mi] = cur_beats

    leftover: list[dict] = []
    for m_idx in sorted(by_bar):
        bar_beats = beats_at.get(m_idx, bar_beats)
        m_rests = by_bar[m_idx]
        cols = bar_map.get(m_idx)
        if cols and len(m_rests) == 1 and _rests_mod.rest_above_ison(cols, m_rests[0], space, bar_beats):
            continue
        if cols and layers is not None:
            # A meter from the previous page can belong to another movement.
            carried = inherited_meter and not any(slot <= m_idx for slot in change_by_bar)
            opening = _rests_mod.parallel_rests(layers, staff, cols, m_rests, None if carried else bar_beats, detected)
            if opening:
                bar_map[m_idx] = opening + cols
                continue
        bar_events = [ev for col in (cols or []) for ev in col if not ev.get('rest')]
        if not bar_events and sibling_bar_beats and m_idx in sibling_bar_beats:
            sib_b = sibling_bar_beats[m_idx]
            if bar_beats is None or Fraction(0) < sib_b < bar_beats:
                bar_beats = sib_b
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
            _bar_sum_sw = sum(
                (min(ev['length'] for ev in c if not ev.get('rest'))
                 for c in (cols or []) if any(not ev.get('rest') for ev in c)),
                Fraction(0),
            )
            silent_voice_whole = (
                kind == 'block' and rest.get('hangs') and not rest.get('sits') and bool(bar_events)
                and (
                    rest['x'] >= first_note_x
                    or (len(active_voices) == 1 and (bar_beats is None or _bar_sum_sw >= bar_beats))
                )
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
                if overlaps_own and rest.get('sibling_block') and not rest.get('hangs') and rv == 2 \
                        and not any(ev['voice'] == 1 and rest['x0'] - 0.55 * space <= ev['x'] <= rest['x1'] + 0.55 * space
                                    for col in bar_map[m_idx] for ev in col):
                    rv, other = 1, 2
                    other_dir = 'down'
                    overlaps_own = False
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
            if (printed_photocopy or rest.get('sibling_block')) and overlaps_note and not silent_voice_whole and not shifted and kind == 'block' \
                    and not rest.get('hangs') and len(active_voices) in (1, 2) and cols:
                # An unshifted sitting half rest directly beneath a high sustained Voice-1 whole note (place >= 2)
                # or above a low sustained stemless whole note (place <= -2) where the active melody enters later
                # in the same bar belongs to the opposite voice at that onset.
                ov_cands = [
                    col for col in bar_map[m_idx]
                    if any(not ev.get('rest') and rest['x0'] - 0.55 * space <= ev['x'] <= rest['x1'] + 0.55 * space for ev in col)
                ]
                if ov_cands:
                    ov_col_u = min(ov_cands, key=lambda c: abs(c[0]['x'] - float(rest['x'])))
                    ov_vs = {ev['voice'] for ev in ov_col_u if not ev.get('rest')}
                    r_len_u = _rest_length(rest, False, bar_beats)
                    if len(ov_vs) == 1 and r_len_u == Fraction(2):
                        other_u = next(iter(ov_vs))
                        rv_u = 3 - other_u
                        other_evs = [ev for ev in ov_col_u if not ev.get('rest') and ev['voice'] == other_u]
                        other_len_u = min(ev['length'] for ev in other_evs)
                        if (len(active_voices) == 1 and other_u == 1
                                and max(ev['place'] for ev in other_evs) <= -2
                                and all(not (ev.get('head') or {}).get('stems') for ev in other_evs)):
                            later_cols = [
                                col for col in bar_map[m_idx]
                                if col[0]['x'] > ov_col_u[0]['x'] + 0.5 * space
                                and any(not ev.get('rest') and ev['place'] >= 0 for ev in col)
                            ]
                            if other_len_u > r_len_u and later_cols:
                                for ev in other_evs:
                                    ev['voice'] = 2
                                ov_col_u.append({
                                    'x': float(ov_col_u[0]['x']), 'place': 0, 'voice': 1, 'head': {},
                                    'length': r_len_u, 'stem_x': None, 'rest': True,
                                })
                                continue
                        clear_side = (other_u == 1 and min(ev['place'] for ev in other_evs) >= 2) or (
                            other_u == 2 and max(ev['place'] for ev in other_evs) <= (-1 if rest.get('sibling_block') else -2)
                        )
                        rv_enters_later = any(
                            not ev.get('rest') and ev['voice'] == rv_u and col[0]['x'] > ov_col_u[0]['x'] + 0.5 * space
                            for col in bar_map[m_idx] for ev in col
                        )
                        free_u = _voice_free_before(bar_map[m_idx], float(ov_col_u[0]['x']))
                        if len(active_voices) == 2 and clear_side and other_len_u > r_len_u and rv_enters_later and free_u[rv_u] <= free_u[other_u]:
                            ov_col_u.append({
                                'x': float(ov_col_u[0]['x']), 'place': 0, 'voice': rv_u, 'head': {},
                                'length': r_len_u, 'stem_x': None, 'rest': True,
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
            m_left_x = edges[m_idx - 1] if (m_idx > 0 and m_idx - 1 < len(edges)) else float(staff['x0'])
            m_right_x = edges[m_idx] if m_idx < len(edges) else float(staff['x1'])
            narrow_end_half = (
                printed_photocopy and kind == 'block' and bool(rest.get('sits')) and not bool(rest.get('hangs'))
                and m_idx == len(edges) and (m_right_x - m_left_x) <= 3.8 * space
            )
            length = _rest_length(
                rest, not bar_events, bar_beats,
                solo_empty=(not bar_events and len(free_rests) == 1 and not narrow_end_half),
            )

            if not bar_events:
                # Keep whole, half, quarter, eighth, and 16th rests in empty or anacrusis bars.
                rv = (1 if middle < 0 else 2) if shifted else 1
                bar_map.setdefault(m_idx, []).append([
                    {'x': float(rest['x']), 'place': 0, 'voice': rv, 'head': {},
                     'length': length, 'stem_x': None, 'rest': True}
                ])
                continue

            if not shifted:
                voices_here = active_voices
                if not edges and rest.get('hand_zig') and len(active_voices) == 2:
                    # An opening ison can continue through a rest in the melody.
                    lower = [ev for ev in bar_events if ev['voice'] == 2]
                    if (len(lower) == 1 and lower[0]['length'] == 4 and lower[0]['x'] < rest['x']
                            and any(ev['voice'] == 1 and ev['x'] > rest['x'] for ev in bar_events)):
                        free = _voice_free_before(bar_map[m_idx], rest['x'])
                        if free[1] + length <= free[2]:
                            voices_here = [1]
                rest_col = [{'x': float(rest['x']), 'place': 0, 'voice': v, 'head': {},
                             'length': length, 'stem_x': None, 'rest': True} for v in voices_here]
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


def _rejoin_split_large_systems(staves: list[dict], space: float, ink: np.ndarray | None = None) -> None:
    """Normalizes split or falsely joined systems (rejoining split 5+ staff systems, splitting a trailing indented
    1-staff ending paired onto a 1-staff page, or splitting two 2-staff SATB systems bridged at the border)."""
    if not staves:
        return
    by_sys: dict[int, list[dict]] = {}
    for st in staves:
        by_sys.setdefault(int(st['system']), []).append(st)
    sids = sorted(by_sys)
    # Case A: On a predominantly 1-staff chant page (>=4 systems with >=3 single-staff systems), split a lone
    # trailing 2-staff group whose 2nd staff is a shorter or indented ending/coda staff.
    if len(sids) >= 4:
        counts_a = [len(by_sys[s]) for s in sids]
        if counts_a.count(1) >= len(sids) - 1 and counts_a.count(1) >= 3:
            split_groups: list[list[dict]] = []
            changed_a = False
            for s in sids:
                grp = by_sys[s]
                if len(grp) == 2:
                    ga, gb = grp
                    wa = max(1.0, float(ga['x1']) - float(ga['x0']))
                    wb = max(1.0, float(gb['x1']) - float(gb['x0']))
                    if (float(gb['x0']) - float(ga['x0']) >= 2.0 * space
                            or wb <= 0.45 * wa
                            or abs(float(gb['x1']) - float(ga['x1'])) >= 3.0 * space):
                        split_groups.extend([[ga], [gb]])
                        changed_a = True
                        continue
                split_groups.append(grp)
            if changed_a:
                for new_sid, grp in enumerate(split_groups):
                    for num, st in enumerate(grp):
                        st['system'] = new_sid
                        st['number'] = num
                return
    # Case B: A single 4-staff system whose 0<->1 and 2<->3 pairs carry shared right barlines and interior
    # lyric ink while the 1<->2 gap has empty white paper and no shared right barline (2 SATB systems bridged).
    if len(sids) == 1 and len(staves) == 4 and ink is not None:
        ink_b = ink > 0
        bh_b, bw_b = ink_b.shape
        r_bars = []
        dens_g = []
        for a, b in ((0, 1), (1, 2), (2, 3)):
            ya = max(0, int(round(staves[a]['rows'][4])) + 4)
            yb = min(bh_b, int(round(staves[b]['rows'][0])) - 4)
            if yb <= ya + 8:
                r_bars.append(False)
                dens_g.append(1.0)
                continue
            rx_lo = max(0, min(int(staves[a]['x1']), int(staves[b]['x1'])) - int(round(0.6 * space)))
            rx_hi = min(bw_b, max(int(staves[a]['x1']), int(staves[b]['x1'])) + int(round(0.6 * space)) + 1)
            has_rb = False
            if rx_hi > rx_lo:
                col_cov = cv2.dilate(ink_b[ya:yb, rx_lo:rx_hi].astype(np.uint8), np.ones((1, 5), np.uint8)).mean(axis=0)
                has_rb = float(col_cov.max(initial=0.0)) >= 0.85
            r_bars.append(has_rb)
            ym0 = ya + (yb - ya) // 4
            ym1 = yb - (yb - ya) // 4
            gx0 = max(int(staves[a]['x0']), int(staves[b]['x0'])) + int(round(2.0 * space))
            gx1 = min(int(staves[a]['x1']), int(staves[b]['x1'])) - int(round(2.0 * space))
            d_val = float(ink_b[ym0:ym1, gx0:gx1].mean()) if ym1 > ym0 and gx1 > gx0 else 1.0
            dens_g.append(d_val)
        if r_bars[0] and not r_bars[1] and r_bars[2] and dens_g[1] <= 0.005 and min(dens_g[0], dens_g[2]) >= 0.025:
            for new_sid, grp in enumerate((staves[:2], staves[2:])):
                for num, st in enumerate(grp):
                    st['system'] = new_sid
                    st['number'] = num
            return
    if len(staves) < 10:
        return
    if len(sids) < 3:
        return
    counts = [len(by_sys[s]) for s in sids]
    max_n = max(counts)
    if max_n < 5:
        return
    full_gaps = [
        float(by_sys[sids[k + 1]][0]['rows'][0]) - float(by_sys[sids[k]][-1]['rows'][4])
        for k in range(len(sids) - 1)
        if counts[k] == max_n or counts[k + 1] == max_n
    ]
    ref_gap = min(full_gaps) if full_gaps else 12.0 * space
    merged_groups: list[list[dict]] = []
    k = 0
    changed = False
    while k < len(sids):
        if k + 1 < len(sids) and counts[k] + counts[k + 1] == max_n:
            ga, gb = by_sys[sids[k]], by_sys[sids[k + 1]]
            v_gap = float(gb[0]['rows'][0]) - float(ga[-1]['rows'][4])
            dx0 = abs(float(ga[-1]['x0']) - float(gb[0]['x0']))
            dx1 = abs(float(ga[-1]['x1']) - float(gb[0]['x1']))
            if v_gap <= max(8.5 * space, 0.85 * ref_gap) and dx0 <= 3.0 * space and dx1 <= 3.0 * space:
                merged_groups.append(ga + gb)
                changed = True
                k += 2
                continue
        merged_groups.append(by_sys[sids[k]])
        k += 1
    if changed:
        for new_sid, grp in enumerate(merged_groups):
            for num, st in enumerate(grp):
                st['system'] = new_sid
                st['number'] = num


def _restore_unmetered_dotted_wholes(bar: list[dict], crisp_engraved_page: bool) -> None:
    """In un-metered bars, restore agreed dotted stemless whole notes (o., 6 beats) shortened below 6.

    Groups by `(voice, orig_onset)` so chords shift later items (both notes and rests) once by `1 * delta`.
    """
    if not bar:
        return
    orig_onsets = {id(m): m['onset'] for m in bar}
    groups_d6: dict[tuple[int, Fraction], list[dict]] = {}
    for nt in bar:
        if nt.get('rest') or not nt.get('agreed'):
            continue
        nh = nt.get('head')
        if (nh is not None and nh.get('hollow') and not nh.get('stems')
                and nh.get('dot') and (nh.get('dot_sure') or crisp_engraved_page)
                and nt['length'] < Fraction(6)):
            groups_d6.setdefault((nt['voice'], orig_onsets[id(nt)]), []).append(nt)
    for (_, orig_on), grp_nts in sorted(groups_d6.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        delta = max(Fraction(6) - nt['length'] for nt in grp_nts)
        for nt in grp_nts:
            nt['length'] = Fraction(6)
            nt['agreed'] = False
        v_same = grp_nts[0]['voice']
        later_same = [m for m in bar if m['voice'] == v_same and orig_onsets[id(m)] > orig_on]
        if not later_same:
            continue
        first_l = min(later_same, key=lambda m: m['onset'])
        on_l = first_l['onset']
        v2_prev_end = max(
            (m['onset'] + m['length'] for m in bar
             if not m.get('rest') and m['voice'] == 2 and m['onset'] < on_l),
            default=Fraction(-1),
        )
        has_other_at_on = any(
            m is not first_l and not m.get('rest') and m['onset'] == on_l for m in bar
        )
        sh = first_l.get('head')
        if (v_same == 1 and not first_l.get('rest') and not has_other_at_on
                and v2_prev_end == on_l and (sh is None or not sh.get('stems'))):
            for m in later_same:
                if m['voice'] == 1:
                    m['voice'] = 2
        else:
            for m in later_same:
                m['onset'] += delta


def _head_agreement(detections: list[dict], heads: list[dict], space: float, repaired: list | tuple) -> tuple[bool, bool]:
    """Check for strong or weak agreement between the two head detectors."""
    missing = uncertain = 0
    for detection in detections:
        x, y = float(detection['cx']), float(detection['cy'])
        staff = int(detection['staff'])
        # The detectors use different images in a repaired stripe.
        # Require the same result with and without those matches.
        if any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in repaired):
            uncertain += 1
        elif not any(h['staff'] == staff and abs(float(h['cx']) - x) <= 0.85 * space
                     and abs(float(h['cy']) - y) <= 0.85 * space for h in heads):
            missing += 1
    count = max(1, len(heads))
    return (missing + uncertain) / count <= 0.06, missing / count >= 0.35


def _distinct_filled_heads(one: dict, other: dict, space: float) -> bool:
    """Keep two filled heads separate if each has a stem and its own row of ink."""
    if (one.get('hollow') or other.get('hollow') or abs(one['cx'] - other['cx']) > 0.3 * space
            or len(one.get('stems', ())) != 1 or len(other.get('stems', ())) != 1
            or one['stems'][0]['direction'] == other['stems'][0]['direction']):
        return False
    upper, lower = sorted((one, other), key=lambda h: h['cy'])
    return (0.8 * space <= lower['cy'] - upper['cy'] <= 1.3 * space
            and upper['y1'] - lower['y0'] < 0.12 * space
            and all(0.72 * space <= h['y1'] - h['y0'] + 1 <= 1.4 * space for h in (one, other)))


def _carry_octaves(clefs: list[str], previous: list[str] | None, staves: list[dict],
                   starts: list[dict], width: int) -> None:
    """Keep an earlier tenor clef unless the new upper part clearly uses ordinary treble clefs."""
    if not previous or len(previous) != width or 'G8vb' not in previous:
        return
    for number, prior in enumerate(previous):
        if prior != 'G8vb':
            continue
        own = [i for i, staff in enumerate(staves) if staff['number'] == number]
        # A new movement can put the sopranos where the tenors were.
        # A long tail can include a damaged 8. Require intact tails on at least two systems.
        if width == 2 and number == 0 and len(own) >= 2 and all(
            clefs[i] == 'G' and starts[i]['clef'] == 'G' and not starts[i].get('eight')
            and starts[i]['over'] >= 0 and 0.9 <= starts[i]['under'] < 2 for i in own
        ):
            continue
        for i in own:
            if clefs[i] == 'G':
                clefs[i] = 'G8vb'


def read_page(grey: np.ndarray, places: list[dict], title: str = '', key_before: int | None = None,
              clefs_before: list[str] | None = None, key_hymn: int | None = None, ties_before: list | None = None,
              layers: dict | None = None, meter_before: tuple | None = None) -> dict:
    """Reads a clean page (a grey image and the places from clean_page()). Returns {'musicxml': text, 'notes': [...],
    'staves': n, 'systems': n, 'key': n, 'clefs': [...], 'layers': the layers}, and what was found on the way
    ('heads', 'bars', 'starts', 'ends', 'signs', 'note_signs', 'keys', 'ties', 'times', 'rests', 'fermatas') for pictures and
    checks.
    `key_before` is the key of the page before in the same hymn: a page that shows no key signature has that key.
    `clefs_before` are the clefs of the staves of a system on that page, and `key_hymn` is the key that the staves
    of the movement voted for together (see scorereader.starts).
    Each entry in `ties_before` comes from `ties_out` on the previous page.
    It gives the part number and staff position. It can also give the alteration, voice and MIDI pitch.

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
                'keys': [], 'staff_keys': [], 'ties': [], 'slurs': [], 'repeats': {}, 'words': [], 'triplets': [], 'rests': [], 'fermatas': [], 'dynamics': [], 'markings': [], 'times': []}
    if layers is None:
        layers = read_layers(grey, places)
        # The rows of the words: a stem ends where they begin, and a letter under a head is no stem.
        layers['words'] = word_bands(layers)
    words = layers['words']
    symbols = read_symbols(layers)
    heads = symbols['heads']
    space = layers['space']
    staves = layers['staves']
    _rejoin_split_large_systems(staves, space, layers.get('ink'))
    begin = read_starts(layers, key_before, clefs_before, key_hymn)
    big = big_holes(layers, [head for head in heads if head['cx'] > begin['ends'][head['staff']] + 0.3 * space])
    if big is not None:
        # A second look: paper that a slur closes in is no inside of a head, and the page is read without it.
        layers = read_layers(grey, places, big)
        words = layers['words'] = word_bands(layers)
        symbols = read_symbols(layers)
        heads = symbols['heads']
        staves = layers['staves']
        _rejoin_split_large_systems(staves, space, layers.get('ink'))
        begin = read_starts(layers, key_before, clefs_before, key_hymn)
    key, clefs, ends, keys = begin['key'], list(begin['clefs']), list(begin['ends']), begin['keys']
    _page_thick_sp = sum(float(st.get('thick', 0.0)) / float(st.get('space') or space) for st in staves) / max(1, len(staves))
    # Local offline neural weights (loaded once; None when --headnet off).
    neural_on = headnet.weights() is not None
    sym_w = classify.load_weights() if neural_on else None
    hand_w = classify.load_hand_weights() if neural_on else None
    _early_photocopy = False
    if sym_w is not None and staves:
        _h_early = [h for h in heads if h['cx'] > ends[h['staff']] + 0.3 * space]
        if len(_h_early) >= 55:
            _e_prs = classify.classify_points(layers, [(h['staff'], float(h['cx']), float(h['cy'])) for h in _h_early], sym_w)
            _e_sc = sorted(float(max(pr[:3])) for pr in _e_prs)
            _e_n = len(_e_sc)
            _e_p10 = _e_sc[int(_e_n * 0.10)]
            _e_p25 = _e_sc[int(_e_n * 0.25)]
            _e_med = _e_sc[_e_n // 2]
            _early_photocopy = (
                (_page_thick_sp < 0.130 and _e_p25 >= 0.9965 and _e_med >= 0.9978)
                or (0.130 <= _page_thick_sp < 0.225 and _e_p25 >= 0.9974 and _e_med >= 0.9982)
                or (_page_thick_sp >= 0.280 and _e_p10 >= 0.9300 and _e_p25 >= 0.9900 and _e_med >= 0.9970)
                or (
                    0.258 <= _page_thick_sp < 0.280
                    and (
                        (_e_p10 <= 0.8800 and _e_p25 >= 0.9700 and _e_med >= 0.9930)
                        or (_e_p25 >= 0.9870 and _e_med >= 0.9950)
                    )
                )
                or (0.238 <= _page_thick_sp < 0.246 and _e_p10 >= 0.9900 and _e_p25 >= 0.9960 and _e_med >= 0.9975)
                or (0.2475 <= _page_thick_sp < 0.258 and _e_p10 <= 0.7850 and _e_p25 >= 0.9501 and _e_med >= 0.9800)
                or (0.225 <= _page_thick_sp < 0.238 and _e_p10 < 0.30 and _e_p25 >= 0.8500 and _e_med >= 0.9935)
            )
    layers['_early_photocopy'] = bool(_early_photocopy)
    # Propagate opening system-0 time-signature right bound to sibling system-0 staves where starts missed a thick C/C|.
    if _early_photocopy and _page_thick_sp >= 0.225 and meter_before is None and len(staves) >= 2:
        _sys0_times = [
            (i, float(begin['starts'][i]['time']['x1']))
            for i, st_t in enumerate(staves)
            if st_t['system'] == 0 and isinstance(begin['starts'][i].get('time'), dict) and 'x1' in begin['starts'][i]['time']
        ]
        if _sys0_times:
            for _si_t, _st_t in enumerate(staves):
                if _st_t['system'] != 0 or begin['starts'][_si_t].get('time') is not None:
                    continue
                _sp_t0 = float(_st_t.get('space') or space)
                _sib_tx1 = [
                    _tx1 for _sj_t, _tx1 in _sys0_times
                    if abs(float(staves[_sj_t]['x0']) - float(_st_t['x0'])) <= 2.5 * _sp_t0
                ]
                if _sib_tx1:
                    ends[_si_t] = max(float(ends[_si_t]), max(_sib_tx1) + 0.65 * _sp_t0)
    # Suppress phantom hollow noteheads on opening bold C / C| common-time signs without shifting `ends`
    # (so `page_meter` still sees the opening bold common-time sign directly after `ends`).
    _open_bold_c_spans: dict[int, tuple[float, float]] = {}
    if _early_photocopy and _page_thick_sp >= 0.225 and meter_before is None and len(staves) >= 2:
        _sys0_cands: list[tuple[int, dict, float]] = []
        for _si_bc, _st_bc in enumerate(staves):
            if _st_bc['system'] != 0 or begin['starts'][_si_bc].get('time') is not None:
                continue
            _sp_bc = float(_st_bc.get('space') or space)
            for _sg_bc in _meter_mod.bold_commons(layers, _st_bc, float(ends[_si_bc]) - 0.35 * _sp_bc,
                                                  float(ends[_si_bc]) + 4.0 * _sp_bc):
                _sys0_cands.append((_si_bc, _sg_bc, _sp_bc))
        for _si_bc, _sg_bc, _sp_bc in _sys0_cands:
            _cx_bc = 0.5 * (float(_sg_bc['x0']) + float(_sg_bc['x1']))
            if any(_oj != _si_bc and abs(0.5 * (float(_os['x0']) + float(_os['x1'])) - _cx_bc) <= 1.25 * _sp_bc
                   for _oj, _os, _ in _sys0_cands):
                _prev_sp = _open_bold_c_spans.get(_si_bc)
                _cur_sp = (float(_sg_bc['x0']) - 0.25 * _sp_bc, float(_sg_bc['x1']) + 0.25 * _sp_bc)
                _open_bold_c_spans[_si_bc] = (
                    (min(_prev_sp[0], _cur_sp[0]), max(_prev_sp[1], _cur_sp[1])) if _prev_sp else _cur_sp
                )
    # Notes begin after the clef and the key signature.
    heads = [
        head for head in heads
        if head['cx'] > ends[head['staff']] + 0.3 * space
        and not (head['staff'] in _open_bold_c_spans
                 and _open_bold_c_spans[head['staff']][0] <= float(head['cx']) <= _open_bold_c_spans[head['staff']][1])
    ]
    # A printed quarter rest is no note: its thick middle was read as a head and its thin strokes as a stem.
    rests = quarter_rests(layers, ends)
    heads = [head for head in heads if not in_rest(head, rests, space)]
    # SymNet Bass F-clef rescue on multi-staff systems (e.g. 6-staff open choral score + piano where an
    # interior Bass staff lacks G-clef ascender/descender curls and SymNet is >=96% certain of clef_F).
    if sym_w is not None and _early_photocopy and _page_thick_sp >= 0.225 and len(staves) >= 4:
        _w_cf = max(st['number'] for st in staves) + 1
        if _w_cf >= 5:
            for _slot_cf in range(1, _w_cf):
                _own_cf = [i for i, st in enumerate(staves) if st['number'] == _slot_cf]
                if not _own_cf or not all(clefs[i] == 'G' for i in _own_cf):
                    continue
                if not all(float(begin['starts'][i].get('under', 1.0)) < -0.35
                           and float(begin['starts'][i].get('over', 1.0)) < 0.55 for i in _own_cf):
                    continue
                _pts_cf = [
                    (i, 0.5 * (float(begin['starts'][i]['x0']) + float(begin['starts'][i]['x1'])), float(staves[i]['rows'][2]))
                    for i in _own_cf
                ]
                _prs_cf = classify.classify_points(layers, _pts_cf, sym_w)
                if all(float(pr[13]) >= 0.96 and float(pr[12]) <= 0.02 for pr in _prs_cf):
                    for i in _own_cf:
                        clefs[i] = 'F'
    # Narrow-clef & multi-staff 1-flat / 1-sharp key-signature rescue (AccNet): when a flat/sharp
    # sits tucked tightly against a skinny clef (within 0.9..3.2*sp of staff x0) or after wide clefs
    # across >= half of the page's staves (up to clef_x1 + 2.6*sp, strictly unattached to any notehead),
    # verify consensus at the exact Bb / F# key-signature rows.
    if key == 0 and key_before is None and neural_on and len(staves) >= 2 and all(k == 0 for k in keys):
        acc_w_ks = classify.load_acc_weights()
        if acc_w_ks is not None:
            _ks_found = None
            _ks_ends: dict[int, float] = {}
            for _wide_pass in (False, True):
                if _wide_pass and (len(staves) < 4 or not _early_photocopy or _page_thick_sp < 0.18):
                    break
                for cand_k, cls_i, opp_i, pl_map in (
                    (-1, 2, 1, {'G': 0.0, 'G8vb': 0.0, 'F': -2.0}),
                    (1, 1, 2, {'G': 4.0, 'G8vb': 4.0, 'F': 2.0}),
                ):
                    if _wide_pass and not any(begin['starts'][i].get('key') == cand_k for i in range(len(staves))):
                        continue
                    _pts_k: list[tuple[int, float, float]] = []
                    _meta_k: list[tuple[int, float]] = []
                    for si_k, st_k in enumerate(staves):
                        cf_k = clefs[si_k]
                        if cf_k not in pl_map:
                            continue
                        sp_k = float(st_k.get('space') or space)
                        cy_k = float(st_k['rows'][2]) - 0.5 * sp_k * pl_map[cf_k]
                        sr_k = begin['starts'][si_k]
                        t_k = sr_k.get('time')
                        if not _wide_pass:
                            x_hi = float(st_k['x0']) + 3.2 * sp_k
                            x_lo = float(st_k['x0']) + 0.95 * sp_k
                        else:
                            clef_r = float(sr_k.get('x1', st_k['x0'] + 2.5 * sp_k))
                            if clef_r > float(st_k['x0']) + 5.5 * sp_k:
                                clef_r = float(st_k['x0']) + 2.8 * sp_k
                            x_lo = max(float(st_k['x0']) + 1.2 * sp_k, clef_r - 0.35 * sp_k)
                            x_hi = min(float(st_k['x0']) + 6.0 * sp_k, clef_r + 2.85 * sp_k)
                        if t_k is not None:
                            # Ignore an uncorroborated solo TIME_LOOSE false positive on a key-sig flat/sharp when system > 0.
                            _valid_tk = not (
                                _wide_pass and st_k['system'] > 0
                                and not any(
                                    j != si_k and staves[j]['system'] == st_k['system']
                                    and begin['starts'][j].get('time') is not None
                                    and abs(float(begin['starts'][j]['time']['x0']) - float(t_k['x0'])) <= 1.8 * sp_k
                                    for j in range(len(staves))
                                )
                            )
                            if _valid_tk:
                                x_hi = min(x_hi, float(t_k['x0']) - 0.25 * sp_k)
                        st_h_ks = [h for h in heads if h['staff'] == si_k] if _wide_pass else ()
                        x_cur = x_lo
                        while x_cur <= x_hi:
                            if _wide_pass and any(
                                0.35 * sp_k <= float(h['cx']) - x_cur <= 1.75 * sp_k
                                and abs(float(h['cy']) - cy_k) <= 0.45 * sp_k
                                for h in st_h_ks
                            ):
                                x_cur += 0.25 * sp_k
                                continue
                            _pts_k.append((si_k, x_cur, cy_k))
                            _meta_k.append((si_k, x_cur))
                            x_cur += 0.25 * sp_k
                    if not _pts_k:
                        continue
                    _ap_k = classify.classify_accidentals(layers, _pts_k, acc_w_ks)
                    _best_by_st: dict[int, tuple[float, float, float]] = {}
                    for (si_k, x_cur), pr_k in zip(_meta_k, _ap_k):
                        pv = float(pr_k[cls_i])
                        ov = float(pr_k[opp_i])
                        prev = _best_by_st.get(si_k)
                        if prev is None or pv > prev[0]:
                            _best_by_st[si_k] = (pv, ov, x_cur)
                    if not _best_by_st:
                        continue
                    max_p = max(v[0] for v in _best_by_st.values())
                    max_opp = max(v[1] for v in _best_by_st.values())
                    min_good_p = 0.80 if _wide_pass else 0.60
                    n_good = sum(1 for v in _best_by_st.values() if v[0] >= min_good_p)
                    req_good = max(3, (len(staves) + 1) // 2) if _wide_pass else max(2, (len(staves) + 1) // 2)
                    if max_p >= (0.96 if _wide_pass else 0.92) and max_opp < 0.35 and n_good >= req_good:
                        _ks_found = cand_k
                        _ks_ends = {si_k: v[2] for si_k, v in _best_by_st.items() if v[0] >= min_good_p}
                        break
                if _ks_found is not None:
                    break
            if _ks_found is not None:
                key = _ks_found
                keys = [_ks_found] * len(staves)
                for si_k, bx_k in _ks_ends.items():
                    sp_k = float(staves[si_k].get('space') or space)
                    ends[si_k] = max(ends[si_k], bx_k + 0.35 * sp_k)
                heads = [head for head in heads if head['cx'] > ends[head['staff']] + 0.3 * space]
    # A printed whole or half rest is no note either: it is a block that hangs from a line or sits on it.
    blocks = block_rests(layers, ends)
    if blocks and neural_on and sym_w is not None:
        _b_pts = [(b['staff'], float(b['x']), 0.5 * (float(b['top']) + float(b['bottom']))) for b in blocks]
        _b_sym = classify.classify_points(layers, _b_pts, sym_w)
        _b_hand = classify.classify_points(layers, _b_pts, hand_w) if hand_w is not None else _b_sym
        blocks = [
            b for b, ps, ph in zip(blocks, _b_sym, _b_hand)
            if b.get('bar_peeled') or not (
                max(float(ps[4] + ps[5]), float(ph[4] + ph[5])) < 0.18
                and int(np.argmax(ps)) in (0, 1, 2, 3, 18)
                and int(np.argmax(ph)) in (0, 1, 2, 3, 18)
            )
        ]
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
    # Filter out small symmetric filled diamond Ison cues (e.g., Tamburo cue marks on ledger lines below staff)
    # so chord_stems / word-band / leaning stem follow rules never turn stemless Ison cues into melody notes.
    def _is_filled_diamond_cue(mark: dict) -> bool:
        if mark.get('hollow') or float(mark.get('place', 0.0)) > -5.8 or not layers.get('head'):
            return False
        _hw_d, _hh_d = layers['head']
        _mw_d = mark['x1'] - mark['x0'] + 1
        _mh_d = mark['y1'] - mark['y0'] + 1
        if _mw_d > 0.90 * _hw_d or _mh_d > 0.85 * _hh_d or _mw_d < 8 or _mh_d < 8:
            return False
        _bare_d = layers['bare']
        _y0_d, _y1_d = max(0, int(mark['y0'])), min(_bare_d.shape[0], int(mark['y1']) + 1)
        _x0_d, _x1_d = max(0, int(mark['x0'])), min(_bare_d.shape[1], int(mark['x1']) + 1)
        _patch_d = _bare_d[_y0_d:_y1_d, _x0_d:_x1_d] > 0
        _ph_d, _pw_d = _patch_d.shape
        if _ph_d < 8 or _pw_d < 8:
            return False
        _ym_d, _xm_d = _ph_d // 2, _pw_d // 2
        _tl_d = int(_patch_d[:_ym_d, :_xm_d].sum())
        _tr_d = int(_patch_d[:_ym_d, _pw_d - _xm_d:].sum())
        _bl_d = int(_patch_d[_ph_d - _ym_d:, :_xm_d].sum())
        _br_d = int(_patch_d[_ph_d - _ym_d:, _pw_d - _xm_d:].sum())
        _tot_d = _tl_d + _tr_d + _bl_d + _br_d
        if _tot_d < 16:
            return False
        if abs((_tr_d + _bl_d) - (_tl_d + _br_d)) / _tot_d > 0.08:
            return False
        if abs((_tl_d + _bl_d) - (_tr_d + _br_d)) / _tot_d > 0.08:
            return False
        if abs((_tl_d + _tr_d) - (_bl_d + _br_d)) / _tot_d > 0.08:
            return False
        _cy0_d, _cy1_d = _ph_d // 4, _ph_d - _ph_d // 4
        _cx0_d, _cx1_d = _pw_d // 4, _pw_d - _pw_d // 4
        if _cy1_d <= _cy0_d or _cx1_d <= _cx0_d:
            return False
        if float(_patch_d[_cy0_d:_cy1_d, _cx0_d:_cx1_d].mean()) < 0.85:
            return False
        _corners_d = (
            float(_patch_d[:_cy0_d, :_cx0_d].mean())
            + float(_patch_d[:_cy0_d, _cx1_d:].mean())
            + float(_patch_d[_cy1_d:, :_cx0_d].mean())
            + float(_patch_d[_cy1_d:, _cx1_d:].mean())
        ) / 4.0
        return _corners_d <= 0.40

    _diamond_cues = [m for m in heads + orphans if _is_filled_diamond_cue(m)]
    _diamond_cue_pts: list[tuple[int, float, float]] = []
    if len(_diamond_cues) >= 2:
        _diamond_ids = {id(m) for m in _diamond_cues}
        _diamond_cue_pts = [(int(m['staff']), float(m['cx']), float(m['cy'])) for m in _diamond_cues]
        _diamond_mark_idxs = {m.get('mark') for m in _diamond_cues if m.get('mark') is not None}
        for _dm_idx in _diamond_mark_idxs:
            if 0 <= _dm_idx < len(symbols['marks']):
                symbols['marks'][_dm_idx]['_diamond_cue'] = True
        heads = [h for h in heads if id(h) not in _diamond_ids]
        orphans = [o for o in orphans if id(o) not in _diamond_ids]
    lost_stems(layers, heads, bars, ends, orphans)
    heads = without_joints(heads, space)
    heads += thin_heads(layers, heads, bars, ends)
    # A head whose stem the scan lost.
    heads += gone_stems(layers, heads, orphans, symbols['marks'])
    # The loops of a turn can look like a detached notehead above a downward stem.
    ornament_marks, ornament_boxes = ornaments.locate(dict(layers, grey=grey), staves)
    turns = [m for m in ornament_marks if m['mark'] in ('turn', 'inverted-turn')]
    candidates = orphans
    if turns:
        candidates = [h for h in orphans if not any(h['x0'] <= m['x'] <= h['x1'] and h['y0'] <= m['y'] <= h['y1']
                                                    for m in turns)]
    heads += chord_stems(layers, heads, candidates)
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
    if _diamond_cue_pts:
        heads = [
            h for h in heads
            if not any(ds == int(h['staff']) and abs(dx - float(h['cx'])) <= 0.70 * space
                       and abs(dy - float(h['cy'])) <= 0.70 * space for ds, dx, dy in _diamond_cue_pts)
        ]
    # The numbers of a new time signature are no notes.
    times = mid_signs(layers, ends, bars) if TIMES else {}
    if TIMES:
        heads = [head for head in heads if not any(sign['x0'] - 0.2 * space <= head['cx'] <= sign['x1'] + 0.2 * space
                                                   and (not sign.get('bold') or abs(head['cy'] - staves[head['staff']]['rows'][2])
                                                        <= COMMON_ROWS * staves[head['staff']]['space'])
                                                   for sign in times[head['staff']])]
    if TIMES and TIME_COLUMN:
        heads = [head for head in heads if not other_time(head, staves, begin['starts'], times, space, allow_paired_mid=(_early_photocopy and _page_thick_sp >= 0.21))]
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
                        if any((not (_early_photocopy and _page_thick_sp >= 0.225) or h['staff'] == st_i) and abs(h['cx'] - cx) <= 0.85 * space and abs(h['cy'] - py) <= 0.70 * space
                               for h in heads):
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
                if top_cls == 0 and abs(float(p[6]) - round(float(p[6]))) >= 0.0:
                    _pl_op = pitch_place(staves[p[0]], float(p[7]))
                    if abs(_pl_op) <= 4.3 and abs(_pl_op - round(_pl_op)) <= 0.30 and int(round(abs(_pl_op))) % 2 == 0:
                        _bare_core = float((bare_l[cy0:cy1, cx0:cx1] & (~stems_l[cy0:cy1, cx0:cx1])).mean())
                        if _bare_core < 0.22:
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
                            if _early_photocopy and _page_thick_sp >= 0.19 and any(
                                h['staff'] == st_i and abs(float(h['cx']) - cx) <= 0.85 * space for h in heads
                            ):
                                continue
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
            if idx_m in head_mark_ids or mark.get('tail_of') is not None or mark.get('_diamond_cue'):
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
                if idx_m in head_mark_ids or mark.get('tail_of') is not None or mark.get('_diamond_cue'):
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
    # whole note. Track semantic non-notehead rejections so HandDetNet never resurrects dynamics/dot-columns/graces/cues.
    _hd_blocked_pts: list[tuple[int, float, float]] = []
    _hd_grace_pts: list[tuple[int, float, float]] = []
    _hd_cue_pts: list[tuple[int, float, float]] = []
    _hd_blocked_cols: list[tuple[int, float]] = []
    _pre_sem = list(heads)
    # The crossbar of a printed f can resemble a short stem with a slashed grace note.
    dynamic_marks = scan_dynamics.detect(dict(layers, grey=grey), staves)
    heads = scan_dynamics.without_level_letters(heads, dynamic_marks)
    heads = without_f_marks(layers, heads)
    heads = without_p_bowls(layers, heads)
    # A letter of a row of words beside the staff (a heading, a short row right over the staff) is no whole note.
    heads = without_row_letters(layers, heads)
    heads = without_stem_meets(layers, heads)
    # A column of printed dots is no head: its top dot was read with the others as its stem.
    _pre_dotc = list(heads)
    heads = without_dot_columns(layers, heads)
    _kept_dotc = {id(h) for h in heads}
    for _dh in _pre_dotc:
        if id(_dh) not in _kept_dotc:
            _hd_blocked_cols.append((_dh['staff'], float(_dh['cx'])))
    _kept_pre_grace_ids = {id(h) for h in heads}
    for _dh in _pre_sem:
        if id(_dh) not in _kept_pre_grace_ids:
            _hd_blocked_pts.append((_dh['staff'], float(_dh['cx']), float(_dh['cy'])))
    if _diamond_cue_pts:
        _hd_blocked_pts.extend(_diamond_cue_pts)
    # A grace note is no note of the bar: the marks that were read from it go, and it is written before the next note
    # of its staff (scorereader.symbols.GRACE).
    _pre_grace = list(heads)
    heads, graces = grace_notes(layers, heads)
    _kept_grace_ids = {id(h) for h in heads}
    for _dh in _pre_grace:
        if id(_dh) not in _kept_grace_ids:
            _hd_grace_pts.append((_dh['staff'], float(_dh['cx']), float(_dh['cy'])))
    for _gr in graces:
        _hd_grace_pts.append((_gr['staff'], float(_gr['cx']), float(_gr['cy'])))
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
        for _dh in heads:
            if id(_dh) in gone:
                _hd_blocked_pts.append((_dh['staff'], float(_dh['cx']), float(_dh['cy'])))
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
            if (_early_photocopy and _page_thick_sp >= 0.225 and head['hollow'] and not head['stems']
                    and abs(float(head['place'])) >= 5.2 and hole < 0.05 and p_whole < 0.75
                    and any(
                        o is not head and o['staff'] == head['staff']
                        and abs(float(o['cx']) - float(head['cx'])) <= 0.45 * space
                        and any(abs(float(s['end']) - float(head['cy'])) <= 0.90 * space for s in (o.get('stems') or ()))
                        for o in heads
                    )):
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
                                head.setdefault('raw_cy', float(head['cy']))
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
        # Veto lyric-letter false heads (e.g. 'd'/'b'/'o' in a lyric band right below/above a staff)
        # when a far-outside head sits strictly inside a non-'few' word band and SymNet-Hand classifies
        # it as unmistakable noise (p_noise >= 0.92, p_head <= 0.05).
        if hand_w is not None and kept_heads and layers.get('words'):
            _wb_nonfew = [b for b in layers['words'] if not b.get('few')]
            _wb_cands = [
                h for h in kept_heads
                if abs(float(h.get('place', 0.0))) >= 5.5
                and any(b['top'] <= float(h['cy']) <= b['bottom'] and b['x0'] <= float(h['cx']) <= b['x1']
                        for b in _wb_nonfew)
            ]
            if _wb_cands:
                _wb_probs = classify.classify_points(
                    layers, [(h['staff'], float(h['cx']), float(h['cy'])) for h in _wb_cands], hand_w
                )
                _wb_drop = {
                    id(h) for h, pr in zip(_wb_cands, _wb_probs)
                    if float(pr[18]) >= 0.80 and float(pr[0] + pr[1] + pr[2] + pr[3]) <= 0.18
                }
                if _wb_drop:
                    for h in _wb_cands:
                        if id(h) in _wb_drop:
                            _hd_blocked_pts.append((h['staff'], float(h['cx']), float(h['cy'])))
                    kept_heads = [h for h in kept_heads if id(h) not in _wb_drop]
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
                if _early_photocopy and _page_thick_sp >= 0.225 and any(
                    wb['x0'] - 0.15 * space <= cx <= wb['x1'] + 0.15 * space
                    and wb['top'] - 0.15 * space <= py <= wb['bottom'] + 0.15 * space
                    for wb in (words or ())
                ):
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
                if _early_photocopy and _page_thick_sp >= 0.225:
                    if any(
                        wb['x0'] - 0.15 * space <= cx <= wb['x1'] + 0.15 * space
                        and wb['top'] - 0.15 * space <= py <= wb['bottom'] + 0.15 * space
                        for wb in (words or ())
                    ):
                        continue
                    _opp_dir_b = 'down' if d == 'up' else 'up'
                    if any(
                        o['staff'] == st_i and abs(float(o['cx']) - cx) <= 0.75 * space
                        and ((d == 'up' and float(o['cy']) >= cy_h + 0.35 * space)
                             or (d == 'down' and float(o['cy']) <= cy_h - 0.35 * space))
                        and any(s['direction'] == _opp_dir_b for s in o.get('stems', ()))
                        for o in heads
                    ):
                        continue
                # Verify continuous slim stem ink from h['cy'] to the near edge of py along sx.
                if _early_photocopy and _page_thick_sp >= 0.225:
                    sy_lo = int(round(cy_h + 0.30 * space)) if d == 'up' else int(round(py + 0.35 * space))
                    sy_hi = int(round(py - 0.35 * space)) if d == 'up' else int(round(cy_h - 0.30 * space))
                else:
                    sy_lo = int(round(cy_h)) if d == 'up' else int(round(py + 0.35 * space))
                    sy_hi = int(round(py - 0.35 * space)) if d == 'up' else int(round(cy_h))
                sxi = int(round(sx))
                if sy_lo < 0 or sy_hi >= bh or sxi < 2 or sxi >= bw - 2 or sy_hi <= sy_lo + 2:
                    continue
                if float(bare_l[sy_lo:sy_hi + 1, sxi - 3:sxi + 4].any(axis=1).mean()) < 0.72:
                    continue
                if _early_photocopy and _page_thick_sp >= 0.225:
                    _max_sw17b = max(3, int(round(0.45 * space)))
                    _slim_17b = 0
                    for _ry17b in range(sy_lo, sy_hi + 1):
                        _hx17b = next((sxi + _d for _d in (0, -1, 1, -2, 2) if 0 <= sxi + _d < bw and bare_l[_ry17b, sxi + _d]), None)
                        if _hx17b is None:
                            continue
                        _l17b = _hx17b
                        while _l17b > 0 and (_hx17b - _l17b) <= _max_sw17b and bare_l[_ry17b, _l17b - 1]:
                            _l17b -= 1
                        _r17b = _hx17b
                        while _r17b + 1 < bw and (_r17b - _l17b) <= _max_sw17b and bare_l[_ry17b, _r17b + 1]:
                            _r17b += 1
                        if (_r17b - _l17b + 1) <= _max_sw17b:
                            _slim_17b += 1
                    if _slim_17b < 0.65 * (sy_hi - sy_lo + 1):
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
                if _early_photocopy and _page_thick_sp >= 0.21 and TIMES and any(sign['x0'] - 0.25 * space <= cx <= sign['x1'] + 0.25 * space for sign in times.get(st_i, [])):
                    continue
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
            if 'strokes' in SIGNS and new_post_heads:
                _post_sign_set = {id(h) for h in new_post_heads}
                for st_i in sorted({int(h['staff']) for h in new_post_heads}):
                    for sign in note_signs(layers, st_i, new_post_heads, ends[st_i], staff_bars=bars.get(st_i)):
                        if id(sign['head']) not in _post_sign_set:
                            continue
                        if any(time['x0'] - 0.2 * space <= (sign['x0'] + sign['x1']) / 2 <= time['x1'] + 0.2 * space
                               for time in times.get(st_i, [])):
                            continue
                        sign['head']['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
        # Post-SymNet Fix G25: A stemless whole note sandwiched directly between two hollow chord notes
        # two 3rds (4 steps) apart whose top and bottom hairlines fused with a staff line and a ledger line.
        if heads and layers.get('ink') is not None and layers.get('bare') is not None:
            _ink_sw = layers['ink'] > 0
            _bare_sw = layers['bare'] > 0
            _hs_sw, _ws_sw = _ink_sw.shape
            _sw_added: list[dict] = []
            _hol_by_st: dict[int, list[dict]] = {}
            for _hw in heads:
                if _hw.get('hollow') and not _hw.get('stems'):
                    _hol_by_st.setdefault(_hw['staff'], []).append(_hw)
            for _si_sw, _hlist_sw in _hol_by_st.items():
                _st_sw = staves[_si_sw]
                _sp_sw = float(_st_sw.get('space') or space)
                for _i_sw, _h1_sw in enumerate(_hlist_sw):
                    for _h2_sw in _hlist_sw[_i_sw + 1:]:
                        if abs(float(_h1_sw['cx']) - float(_h2_sw['cx'])) > 0.35 * _sp_sw:
                            continue
                        _hi_sw, _lo_sw = (_h1_sw, _h2_sw) if float(_h1_sw['place']) > float(_h2_sw['place']) else (_h2_sw, _h1_sw)
                        _dpl_sw = round(float(_hi_sw['place'])) - round(float(_lo_sw['place']))
                        if _dpl_sw != 4:
                            continue
                        _pl_mid = 0.5 * (round(float(_hi_sw['place'])) + round(float(_lo_sw['place'])))
                        _cx_mid = 0.5 * (float(_hi_sw['cx']) + float(_lo_sw['cx']))
                        _cy_mid = float(_st_sw['rows'][2]) - 0.5 * _sp_sw * _pl_mid
                        if any(
                            o['staff'] == _si_sw and abs(float(o['cx']) - _cx_mid) <= 0.65 * _sp_sw
                            and abs(float(o['cy']) - _cy_mid) <= 0.45 * _sp_sw
                            for o in heads + _sw_added
                        ):
                            continue
                        _cy0_c = max(0, int(round(_cy_mid - 0.16 * _sp_sw)))
                        _cy1_c = min(_hs_sw, int(round(_cy_mid + 0.16 * _sp_sw)) + 1)
                        _cx0_c = max(0, int(round(_cx_mid - 0.15 * _sp_sw)))
                        _cx1_c = min(_ws_sw, int(round(_cx_mid + 0.15 * _sp_sw)) + 1)
                        _ay0 = max(0, int(round(_cy_mid - 0.24 * _sp_sw)))
                        _ay1 = min(_hs_sw, int(round(_cy_mid + 0.24 * _sp_sw)) + 1)
                        _lx0 = max(0, int(round(_cx_mid - 0.72 * _sp_sw)))
                        _lx1 = max(0, int(round(_cx_mid - 0.22 * _sp_sw)))
                        _rx0 = min(_ws_sw, int(round(_cx_mid + 0.22 * _sp_sw)))
                        _rx1 = min(_ws_sw, int(round(_cx_mid + 0.72 * _sp_sw)))
                        if _cy1_c <= _cy0_c or _cx1_c <= _cx0_c or _ay1 <= _ay0 or _lx1 <= _lx0 or _rx1 <= _rx0:
                            continue
                        if (
                            float(_ink_sw[_cy0_c:_cy1_c, _cx0_c:_cx1_c].mean()) <= 0.08
                            and float(_bare_sw[_ay0:_ay1, _lx0:_lx1].mean()) >= 0.45
                            and float(_bare_sw[_ay0:_ay1, _rx0:_rx1].mean()) >= 0.45
                        ):
                            _hw_b = int(round(0.75 * _sp_sw))
                            _hh_b = int(round(0.48 * _sp_sw))
                            _sw_added.append({
                                'x0': max(0, int(round(_cx_mid)) - _hw_b),
                                'x1': min(_ws_sw - 1, int(round(_cx_mid)) + _hw_b),
                                'y0': max(0, int(round(_cy_mid)) - _hh_b),
                                'y1': min(_hs_sw - 1, int(round(_cy_mid)) + _hh_b),
                                'cx': float(_cx_mid),
                                'cy': float(_cy_mid),
                                'staff': _si_sw,
                                'staff_ref': _st_sw,
                                'place': float(_pl_mid),
                                'hollow': True,
                                'hole': 0.20,
                                'stems': [],
                                'tails': {},
                                'mark': None,
                                'from_hole': True,
                                'from_sandwiched_whole': True,
                                'core': None,
                                'alt': None,
                                'ledgers': [],
                                'arcs': True,
                            })
                            if _hi_sw.get('dot') and _lo_sw.get('dot'):
                                _sw_added[-1]['dot'] = True
            if _sw_added:
                heads.extend(_sw_added)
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
                    if hy1_c - hy0_c >= 0.72 * sp_s:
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
                                if pl > ev and ab_ink / tot_c >= 0.82 and ext_bl <= 0.15 and ext_ab >= 0.78:
                                    tgt_c = ev + 1
                                    if not any(o is not h and o['staff'] == h['staff']
                                               and abs(float(o['cx']) - float(h['cx'])) <= 0.65 * sp_s
                                               and abs(float(o['place']) - tgt_c) <= 1.35 for o in heads):
                                        h['place'] = float(tgt_c)
                                        continue
                                elif pl < ev and bl_ink / tot_c >= 0.82 and ext_ab <= 0.15 and ext_bl >= 0.78:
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
            else:
                _hd_cue_pts.append((head['staff'], float(head['cx']), float(head['cy'])))
        heads = keep_non_cue

    # Estimate page engraving crispness from classical SymNet quantiles so HandDetNet v2 & NoteNet v3.2
    # keep full handwritten recall while never adding weak proposals onto crisp engraved pages.
    _sym_scores = sorted(float(max(h['symnet'][:3])) for h in heads if h.get('symnet') is not None)
    _n_sym = len(_sym_scores)
    page_med_sym = _sym_scores[_n_sym // 2] if _n_sym >= 10 else 0.0
    page_p25_sym = _sym_scores[int(_n_sym * 0.25)] if _n_sym >= 10 else 0.0
    page_p10_sym = _sym_scores[int(_n_sym * 0.10)] if _n_sym >= 10 else 0.0
    _n_st_crisp = sum(1 for h in heads if h.get('stems'))
    _n_lo_crisp = sum(1 for h in heads if any(s.get('lost') for s in h.get('stems', ())))
    _lost_r_crisp = _n_lo_crisp / max(1, _n_st_crisp)
    crisp_engraved_page = (
        page_p10_sym >= 0.9950 and page_p25_sym >= 0.9975 and page_med_sym >= 0.9980
        and _lost_r_crisp < 0.039
    )
    layers['crisp_page'] = bool(crisp_engraved_page)

    # Milestone H6: Pure-NumPy dense staff-strip ResNet-FPN detector (HandDetNet).
    # Runs AFTER classical/SymNet filters and RIGHT BEFORE NoteNet v2 so:
    #   (1) real handwritten heads mistakenly dropped by classical without_* / clean-only SymNet are rescued;
    #   (2) every HandDetNet proposal is verified in a two-stage neural ensemble by NoteNet v2!
    hd_w = _handdet_mod.load_weights() if neural_on else None
    hd_rest_dets: list[dict] = []
    hd_acc_dets: list[dict] = []
    _sys_bar_sk: dict[int, list[float]] = {}
    _printed_photocopy_page = False
    layers['_printed_photocopy'] = False
    for _st_pp in staves:
        _st_pp['_printed_photocopy'] = False
    if hd_w is not None and staves:
        hd_dets = _handdet_mod.detect_page(
            layers, weights=hd_w, thresholds=(0.44, 0.44, 0.48, 0.12, 0.25, 0.20, 0.38, 0.38, 0.25)
        )
        hd_rest_dets = [d for d in hd_dets if int(d['ch']) in (3, 4, 5)]
        hd_acc_dets = [d for d in hd_dets if int(d['ch']) in (6, 7, 8)]
        hd_head_dets = [d for d in hd_dets if int(d['ch']) < 3]
        _hd_post_ends = [d for d in hd_head_dets if float(d['cx']) > float(ends[int(d['staff'])]) + 0.5 * space]
        strong_agreement, weak_agreement = _head_agreement(
            _hd_post_ends, heads, space, layers.get('repaired_stripes', ()))
        _printed_photocopy_page = _early_photocopy and (
            (page_p10_sym >= (0.9800 if _page_thick_sp >= 0.15 else 0.9900) and page_p25_sym >= 0.9968 and page_med_sym >= 0.9979)
            or (
                _page_thick_sp >= 0.225
                and (
                    (page_p25_sym >= 0.9880 and page_med_sym >= 0.9956)
                    or (page_p25_sym >= 0.9670 and page_med_sym >= 0.9915 and (strong_agreement or weak_agreement))
                    or (page_p10_sym >= 0.9150 and page_p25_sym >= 0.9580 and strong_agreement)
                )
            )
        )
        layers['_printed_photocopy'] = bool(_printed_photocopy_page)
        for _st_pp in staves:
            _st_pp['_printed_photocopy'] = bool(_printed_photocopy_page)
        if not crisp_engraved_page and hd_head_dets and heads:
            for _h_tag in heads:
                _st_t = int(_h_tag['staff'])
                _sp_t = float(staves[_st_t].get('space') or space)
                _hx_t, _hy_t = float(_h_tag['cx']), float(_h_tag['cy'])
                _max_hp = 0.0
                for _dh_t in hd_head_dets:
                    if int(_dh_t['staff']) == _st_t \
                            and abs(float(_dh_t['cx']) - _hx_t) <= 0.65 * _sp_t \
                            and abs(float(_dh_t['cy']) - _hy_t) <= 0.65 * _sp_t:
                        _p_t = float(_dh_t['prob'])
                        if _p_t > _max_hp:
                            _max_hp = _p_t
                _h_tag['hd_max_head_prob'] = _max_hp
            for _dw in hd_head_dets:
                if int(_dw['ch']) != 2 or float(_dw['prob']) < 0.70:
                    continue
                _st_w = int(_dw['staff'])
                _sp_w = float(staves[_st_w].get('space') or space)
                _wx, _wy, _wp = float(_dw['cx']), float(_dw['cy']), float(_dw['prob'])
                for _hw in heads:
                    if _hw['staff'] == _st_w and _hw.get('hollow') \
                            and abs(float(_hw['cx']) - _wx) <= 0.60 * _sp_w \
                            and abs(float(_hw['cy']) - _wy) <= 1.05 * _sp_w:
                        if _wp > float(_hw.get('hd_whole_prob', 0.0)):
                            _hw['hd_whole_prob'] = _wp
            # Split classical filled chord blobs that merged two touching 3rd-interval notes at their midpoint
            # when HandDetNet resolves BOTH separate filled noteheads symmetrically above & below the blob.
            _bh_sp, _bw_sp = layers['bare'].shape
            _single_staff_hd = (len({int(st['system']) for st in staves}) == len(staves))
            _ch0_by_st: dict[int, list[dict]] = {}
            for _d0 in hd_head_dets:
                if int(_d0['ch']) == 0 and float(_d0['prob']) >= 0.70:
                    _ch0_by_st.setdefault(int(_d0['staff']), []).append(_d0)
            _split_replace: dict[int, list[dict]] = {}
            for _hm in heads:
                if _hm.get('hollow') or _hm.get('from_handdet') or not _hm.get('stems'):
                    continue
                _st_m = int(_hm['staff'])
                _cands_m = _ch0_by_st.get(_st_m)
                if not _cands_m or len(_cands_m) < 2:
                    continue
                _sp_m = float(staves[_st_m].get('space') or space)
                _bh_m = float(_hm['y1'] - _hm['y0'] + 1)
                _need_tight_pair = not (_bh_m >= 1.45 * _sp_m or (not _single_staff_hd and len(_hm['stems']) == 1 and float(_hm['place']) >= 4.5))
                if _need_tight_pair and len(_hm['stems']) != 1:
                    continue
                _hcx, _hcy = float(_hm['cx']), float(_hm['cy'])
                _near_m = [
                    d for d in _cands_m
                    if abs(float(d['cx']) - _hcx) <= 0.65 * _sp_m
                    and abs(float(d['cy']) - _hcy) <= 0.80 * _sp_m
                ]
                if len(_near_m) < 2:
                    continue
                _best_pair = None
                for _ia in range(len(_near_m)):
                    for _ib in range(_ia + 1, len(_near_m)):
                        _da, _db = _near_m[_ia], _near_m[_ib]
                        _d_hi, _d_lo = (_da, _db) if float(_da['cy']) < float(_db['cy']) else (_db, _da)
                        _dy_p = float(_d_lo['cy']) - float(_d_hi['cy'])
                        if not (0.70 * _sp_m <= _dy_p <= 1.35 * _sp_m):
                            continue
                        if abs(float(_d_hi['cx']) - float(_d_lo['cx'])) > (0.15 if _need_tight_pair else 0.30) * _sp_m:
                            continue
                        if _need_tight_pair and (_dy_p < 0.90 * _sp_m or min(float(_d_hi['prob']), float(_d_lo['prob'])) < 0.75):
                            continue
                        if not (float(_d_hi['cy']) + 0.15 * _sp_m <= _hcy <= float(_d_lo['cy']) - 0.15 * _sp_m):
                            continue
                        if abs(_hcx - 0.5 * (float(_d_hi['cx']) + float(_d_lo['cx']))) > 0.55 * _sp_m:
                            continue
                        if any(
                            o is not _hm and o['staff'] == _st_m
                            and (
                                (abs(float(o['cx']) - float(_d_hi['cx'])) <= 0.65 * _sp_m
                                 and abs(float(o['cy']) - float(_d_hi['cy'])) <= 0.45 * _sp_m)
                                or (abs(float(o['cx']) - float(_d_lo['cx'])) <= 0.65 * _sp_m
                                    and abs(float(o['cy']) - float(_d_lo['cy'])) <= 0.45 * _sp_m)
                            )
                            for o in heads
                        ):
                            continue
                        _sc_p = float(_d_hi['prob']) + float(_d_lo['prob'])
                        if _best_pair is None or _sc_p > _best_pair[0]:
                            _best_pair = (_sc_p, _d_hi, _d_lo)
                if _best_pair is not None:
                    _, _d_hi, _d_lo = _best_pair
                    _hw_m = max(4, int(round(0.55 * _sp_m)))
                    _hh_m = max(4, int(round(0.45 * _sp_m)))
                    _pair_hs = []
                    _hm_stems = _hm['stems']
                    _has_both_dirs = ({s['direction'] for s in _hm_stems} >= {'up', 'down'})
                    for _dk_i, _dk in enumerate((_d_hi, _d_lo)):
                        _nx, _ny = float(_dk['cx']), float(_dk['cy'])
                        if _has_both_dirs:
                            _want_d = 'up' if _dk_i == 0 else 'down'
                            _use_stms = [s for s in _hm_stems if s['direction'] == _want_d] or _hm_stems
                        else:
                            _use_stms = _hm_stems
                        _nh = {
                            'x0': max(0, int(round(_nx)) - _hw_m),
                            'x1': min(_bw_sp - 1, int(round(_nx)) + _hw_m),
                            'y0': max(0, int(round(_ny)) - _hh_m),
                            'y1': min(_bh_sp - 1, int(round(_ny)) + _hh_m),
                            'cx': _nx, 'cy': _ny, 'staff': _st_m, 'staff_ref': staves[_st_m],
                            'place': float(pitch_place(staves[_st_m], _ny)),
                            'hollow': False, 'hole': 0.0,
                            'stems': [dict(s, length=float(abs(_ny - float(s['end'])))) for s in _use_stms],
                            'tails': {k: v for k, v in (_hm.get('tails') or {}).items()
                                      if not _has_both_dirs or k == ('up' if _dk_i == 0 else 'down')},
                            'dot': bool(_hm.get('dot', False)),
                            'dot_sure': bool(_hm.get('dot_sure', False)),
                            'dot_near': bool(_hm.get('dot_near', False)),
                            'mark': None, 'core': None, 'alt': None,
                            'sign': None,
                            'from_handdet': True, 'handdet_prob': float(_dk['prob']), 'handdet_ch': 0,
                        }
                        if _hm.get('triplet'):
                            _nh['triplet'] = _hm['triplet']
                        _pair_hs.append(_nh)
                    if _hm.get('sign') is not None:
                        _cl_i = 0 if abs(float(_d_hi['cy']) - _hcy) <= abs(float(_d_lo['cy']) - _hcy) else 1
                        _pair_hs[_cl_i]['sign'] = _hm['sign']
                    _split_replace[id(_hm)] = _pair_hs
            if _split_replace:
                _new_hs: list[dict] = []
                for _hm in heads:
                    if id(_hm) in _split_replace:
                        _new_hs.extend(_split_replace[id(_hm)])
                    else:
                        _new_hs.append(_hm)
                heads = _new_hs
        if hd_head_dets:
            bare_hd = layers['bare'] > 0
            ink_hd = layers['ink'] > 0
            holes_hd = layers['holes'] > 0
            bh_hd, bw_hd = bare_hd.shape
            all_rest_hd = rests + (blocks if REST_HEADS else [])
            hd_owned: dict[int, list[tuple[float, float, float, float, float]]] = {}
            for _h in heads:
                for _s in _h['stems']:
                    hd_owned.setdefault(_h['staff'], []).append(
                        (float(_s['x']), min(float(_h['cy']), float(_s['end'])),
                         max(float(_h['cy']), float(_s['end'])), float(_h['cx']), float(_h['cy']))
                    )
            # Detect missed system-aligned full-staff barline strokes (spanning rows[0]..rows[4] at the
            # exact same x across >= 2 sibling staves) so HandDetNet proposals never grab a barline as a stem.
            _full_st_sk: dict[int, list[float]] = {}
            for _si_b, _st_b in enumerate(staves):
                _sp_b = float(_st_b.get('space') or space)
                _r0_b, _r4_b = float(_st_b['rows'][0]), float(_st_b['rows'][4])
                _xs_b = [
                    float(_sk['x']) for _sk in layers['strokes']
                    if int(_sk['y0']) <= _r0_b + 0.25 * _sp_b and int(_sk['y1']) >= _r4_b - 0.25 * _sp_b
                    and float(_st_b['x0']) + 1.5 * _sp_b < float(_sk['x']) < float(_st_b['x1']) - 0.5 * _sp_b
                ]
                if _xs_b:
                    _full_st_sk[_si_b] = _xs_b
            _sys_bar_sk: dict[int, list[float]] = {}
            for _si_b, _xs_b in _full_st_sk.items():
                _sys_id_b = staves[_si_b]['system']
                _sp_b = float(staves[_si_b].get('space') or space)
                _peers_b = [j for j in _full_st_sk if j != _si_b and staves[j]['system'] == _sys_id_b]
                if _peers_b:
                    _aligned_b = [
                        xb for xb in _xs_b
                        if any(abs(xb - pxb) <= 0.50 * _sp_b for pj in _peers_b for pxb in _full_st_sk[pj])
                    ]
                    if _aligned_b:
                        _sys_bar_sk[_si_b] = _aligned_b

            def _hd_find_bare_stem(cx_f: float, cy_f: float, x0_f: int, y0_f: int, x1_f: int, y1_f: int,
                                   st_idx: int, sp_f: float) -> dict | None:
                sx_lo = max(1, int(round(cx_f - 0.80 * sp_f)))
                sx_hi = min(bw_hd - 2, int(round(cx_f + 0.80 * sp_f)))
                if sx_hi <= sx_lo:
                    return None
                bar_xs_f = bars.get(st_idx, ())
                owned_f = hd_owned.get(st_idx, ())
                max_gap = max(3, int(round(0.85 * sp_f)))
                max_reach = int(round(3.6 * sp_f))
                break_tol = max(2, int(round(0.18 * sp_f)))
                max_slim_w = max(3, int(round(0.45 * sp_f)))
                w_near = [wb for wb in (words or ()) if wb['x0'] <= sx_hi and wb['x1'] >= sx_lo]
                best = None
                for direction, sgn in (('up', -1), ('down', 1)):
                    y_start = int(y0_f) if direction == 'up' else int(y1_f)
                    for x in range(sx_lo, sx_hi + 1, 2):
                        if any(abs(x - bx) <= 0.30 * sp_f for bx in bar_xs_f):
                            continue
                        w_sp = [(wb['top'], wb['bottom']) for wb in w_near if wb['x0'] <= x <= wb['x1']]
                        y_hit = None
                        for d_step in range(0, max_gap + 1):
                            yy = y_start + sgn * d_step
                            if not (0 <= yy < bh_hd):
                                break
                            if bare_hd[yy, x]:
                                y_hit = yy
                                break
                        if y_hit is None or (w_sp and any(wt <= y_hit <= wb_ for wt, wb_ in w_sp)):
                            continue
                        yy = y_hit
                        gap = 0
                        slim_n = 0
                        tot_n = 0
                        end_y = y_hit
                        while 0 <= yy < bh_hd and abs(yy - y_start) <= max_reach:
                            if w_sp and any(wt <= yy <= wb_ for wt, wb_ in w_sp):
                                break
                            if bare_hd[yy, x] or bare_hd[yy, x - 1] or bare_hd[yy, x + 1]:
                                gap = 0
                                tot_n += 1
                                end_y = yy
                                lx = x
                                while lx > 0 and x - lx <= max_slim_w and bare_hd[yy, lx - 1]:
                                    lx -= 1
                                rx_r = x
                                while rx_r + 1 < bw_hd and rx_r - lx <= max_slim_w and bare_hd[yy, rx_r + 1]:
                                    rx_r += 1
                                if rx_r - lx + 1 <= max_slim_w:
                                    slim_n += 1
                            else:
                                gap += 1
                                if gap > break_tol:
                                    break
                            yy += sgn
                        seg_len = abs(end_y - y_hit) + 1
                        if seg_len < 0.65 * sp_f or slim_n < 0.50 * sp_f or slim_n < 0.50 * max(1, tot_n):
                            continue
                        seg_top, seg_bot = min(y_hit, end_y), max(y_hit, end_y)
                        stolen = False
                        for ox, oy0, oy1, hcx, hcy in owned_f:
                            if abs(x - ox) <= (0.35 if _printed_photocopy_page else 0.30) * sp_f and seg_top <= oy1 + 0.3 * sp_f and seg_bot >= oy0 - 0.3 * sp_f:
                                if not (abs(cx_f - hcx) <= 0.60 * sp_f and abs(cy_f - hcy) >= 0.70 * sp_f):
                                    stolen = True
                                    break
                                _past_b2 = _printed_photocopy_page and (
                                    (direction == 'up' and cy_f > hcy + 0.30 * sp_f)
                                    or (direction == 'down' and cy_f < hcy - 0.30 * sp_f)
                                )
                                if _past_b2:
                                    if abs(y_hit - y_start) > max(3, int(round(0.20 * sp_f))):
                                        stolen = True
                                        break
                                    _by0 = max(0, int(round(min(cy_f, hcy) + 0.22 * sp_f)))
                                    _by1 = min(bh_hd, int(round(max(cy_f, hcy) - 0.15 * sp_f)))
                                    if _by1 <= _by0 + 2:
                                        stolen = True
                                        break
                                    _slim_b2 = 0
                                    for _ry2 in range(_by0, _by1):
                                        _hx2 = None
                                        for _dx2 in (0, -1, 1):
                                            if 0 <= x + _dx2 < bw_hd and bare_hd[_ry2, x + _dx2]:
                                                _hx2 = x + _dx2
                                                break
                                        if _hx2 is None:
                                            continue
                                        _l2 = _hx2
                                        while _l2 > 0 and (_hx2 - _l2) <= max_slim_w and bare_hd[_ry2, _l2 - 1]:
                                            _l2 -= 1
                                        _r2 = _hx2
                                        while _r2 + 1 < bw_hd and (_r2 - _l2) <= max_slim_w and bare_hd[_ry2, _r2 + 1]:
                                            _r2 += 1
                                        if (_r2 - _l2 + 1) <= max_slim_w:
                                            _slim_b2 += 1
                                    if _slim_b2 < 0.75 * (_by1 - _by0):
                                        stolen = True
                                        break
                        if stolen:
                            continue
                        side_dx = (x - cx_f) / sp_f
                        if _printed_photocopy_page and ((direction == 'up' and side_dx < -0.25) or (direction == 'down' and side_dx > 0.25)):
                            continue
                        side_bonus = 0.25 * sp_f if (direction == 'up' and side_dx >= -0.15) or (direction == 'down' and side_dx <= 0.15) else 0.0
                        rank = seg_len - 0.75 * abs(y_hit - y_start) + side_bonus
                        if best is None or rank > best[0]:
                            best = (rank, direction, x, end_y)
                if best is None:
                    return None
                _, direction, sx_b, ey_b = best
                return {'direction': direction, 'x': int(sx_b), 'end': int(ey_b),
                        'length': float(abs(cy_f - ey_b)), 'handdet_stem': True}

            # On 2-staff systems where standard full-height bar_lines() found zero interior barlines,
            # promote horizontally-aligned pairs of bare unowned vertical strokes spanning rows[1]..rows[4]
            # (3-space liturgical chant reciting barlines, e.g. '| . |') into `bars` so HandDet never
            # attaches phantom noteheads to those barlines.
            _sys_st_pre: dict[int, list[int]] = {}
            for _si_p, _st_p in (enumerate(staves) if _printed_photocopy_page else ()):
                _sys_st_pre.setdefault(int(_st_p['system']), []).append(_si_p)
            for _sids_p in _sys_st_pre.values():
                if len(_sids_p) != 2 or any(
                    float(ends[_s]) + 1.2 * space < bx < float(staves[_s]['x1']) - 1.2 * space
                    for _s in _sids_p for bx in bars.get(_s, ())
                ):
                    continue
                _sa_p, _sb_p = _sids_p
                _sta_p, _stb_p = staves[_sa_p], staves[_sb_p]
                _spa_p = float(_sta_p.get('space') or space)
                _spb_p = float(_stb_p.get('space') or space)

                def _bare_chant_bars(_si_q: int, _st_q: dict, _sp_q: float) -> list[float]:
                    _sh_q = [h for h in heads if h['staff'] == _si_q]
                    _stms_q = [float(s['x']) for h in _sh_q for s in h.get('stems', ())]
                    _out_q: list[float] = []
                    for _sk_q in layers.get('strokes') or ():
                        _sx_q = float(_sk_q['x'])
                        if not (float(ends[_si_q]) + 1.2 * _sp_q < _sx_q < float(_st_q['x1']) - 1.2 * _sp_q):
                            continue
                        if float(_sk_q['y0']) > float(_st_q['rows'][1]) + 0.45 * _sp_q:
                            continue
                        if float(_sk_q['y1']) < float(_st_q['rows'][4]) - 0.40 * _sp_q:
                            continue
                        if (float(_sk_q['y1']) - float(_sk_q['y0'])) < 2.5 * _sp_q:
                            continue
                        if any(abs(_sx_q - sx) <= 0.45 * _sp_q for sx in _stms_q):
                            continue
                        if any(float(h['x0']) - 0.25 * _sp_q <= _sx_q <= float(h['x1']) + 0.25 * _sp_q for h in _sh_q):
                            continue
                        _out_q.append(_sx_q)
                    return _out_q

                _ca_p = _bare_chant_bars(_sa_p, _sta_p, _spa_p)
                _cb_p = _bare_chant_bars(_sb_p, _stb_p, _spb_p)
                for _xa_p in _ca_p:
                    _matches_b = [_xb_p for _xb_p in _cb_p if abs(_xb_p - _xa_p) <= 1.35 * _spa_p]
                    if _matches_b:
                        _xb_best = min(_matches_b, key=lambda x: abs(x - _xa_p))
                        if not any(abs(_xa_p - bx) <= 0.85 * _spa_p for bx in bars.get(_sa_p, ())):
                            bars[_sa_p] = sorted(bars.get(_sa_p, []) + [_xa_p])
                        if not any(abs(_xb_best - bx) <= 0.85 * _spb_p for bx in bars.get(_sb_p, ())):
                            bars[_sb_p] = sorted(bars.get(_sb_p, []) + [_xb_best])

            hd_added: list[dict] = []
            hd_staves: set[int] = set()
            # Precompute repeat-dot x-spans near double barlines so HandDetNet never turns repeat dots into noteheads.
            _hd_rep_spans: dict[int, list[tuple[float, float]]] = {}
            if _repeats_mod is not None:
                _ink_rp = layers['ink'].astype(bool)
                _lines_rp = layers.get('lines')
                _nol_rp = (_ink_rp & ~_lines_rp.astype(bool)).astype(np.uint8) if _lines_rp is not None else _ink_rp.astype(np.uint8)
                for _si_r, _st_r in enumerate(staves):
                    _sp_r = float(_st_r.get('space') or space)
                    for _rc in _repeats_mod._double_bar_candidates(_ink_rp, _nol_rp, _st_r, _sp_r):
                        if _repeats_mod._has_repeat_dots(_nol_rp, _st_r, _sp_r, _rc):
                            _te = float(_rc['thin_edge'])
                            _span_r = (_te - 1.45 * _sp_r, _te + 0.30 * _sp_r) if _rc['direction'] == 'backward' else (_te - 0.30 * _sp_r, _te + 1.45 * _sp_r)
                            for _sj_r, _st_j in enumerate(staves):
                                if _st_j['system'] == _st_r['system']:
                                    _hd_rep_spans.setdefault(_sj_r, []).append(_span_r)
                    # Also guard staff-end thin double barlines (gap up to 1.65*sp) against handwritten `:||` repeat dots.
                    _st_bars_r = sorted(bars.get(_si_r, ()))
                    if len(_st_bars_r) >= 2 and _st_bars_r[-1] >= float(_st_r['x1']) - 2.0 * _sp_r \
                            and 0.25 * _sp_r <= _st_bars_r[-1] - _st_bars_r[-2] <= 1.65 * _sp_r:
                        _b_in = float(_st_bars_r[-2])
                        _hd_rep_spans.setdefault(_si_r, []).append((_b_in - 1.45 * _sp_r, _b_in - 0.25 * _sp_r))
                    elif not crisp_engraved_page and len(_st_bars_r) >= 1 \
                            and 0.45 * _sp_r <= float(_st_r['x1']) - _st_bars_r[-1] <= 1.85 * _sp_r:
                        _b_in = float(_st_bars_r[-1])
                        _hd_rep_spans.setdefault(_si_r, []).append((_b_in - 1.45 * _sp_r, _b_in - 0.25 * _sp_r))
                if _hd_rep_spans:
                    heads = [
                        h for h in heads
                        if not (
                            (not h.get('stems') or all(s.get('lost') for s in h.get('stems', ())))
                            and abs(float(pitch_place(staves[h['staff']], h['cy']))) <= 3.0
                            and any(rx0 <= float(h['cx']) <= rx1 for rx0, rx1 in _hd_rep_spans.get(h['staff'], ()))
                            and (
                                (not h.get('hollow')
                                 and (float(h['x1']) - float(h['x0'])) <= 0.90 * float(staves[h['staff']].get('space') or space))
                                or (not crisp_engraved_page and h.get('hollow') and not h.get('stems')
                                    and abs(float(pitch_place(staves[h['staff']], h['cy']))) <= 2.5
                                    and (float(h['x1']) - float(h['x0'])) <= 1.10 * float(staves[h['staff']].get('space') or space)
                                    and any(
                                        o is not h and o['staff'] == h['staff']
                                        and not o.get('stems')
                                        and abs(float(o['cx']) - float(h['cx'])) <= 0.45 * float(staves[h['staff']].get('space') or space)
                                        and 1.2 <= abs(float(pitch_place(staves[h['staff']], o['cy'])) - float(pitch_place(staves[h['staff']], h['cy']))) <= 3.0
                                        and abs(float(pitch_place(staves[h['staff']], o['cy']))) <= 2.8
                                        for o in heads
                                    )
                                    and any(
                                        o is not h and o['staff'] == h['staff']
                                        and float(h['cx']) - float(o['cx']) >= 2.5 * float(staves[h['staff']].get('space') or space)
                                        and not any(float(o['cx']) < bx < float(h['cx']) for bx in bars.get(h['staff'], ()))
                                        for o in heads
                                    ))
                            )
                        )
                    ]
            for det in hd_head_dets:
                st_i = int(det['staff'])
                ch = int(det['ch'])
                cx = float(det['cx'])
                cy = float(det['cy'])
                prob = float(det['prob'])
                if crisp_engraved_page and prob < 0.62:
                    continue
                staff = staves[st_i]
                sp = float(staff.get('space') or space)
                if cx <= ends[st_i] + 0.25 * sp or cx >= staff['x1'] - (0.68 if staff.get('end_bar') else 0.50) * sp:
                    continue
                if st_i in _open_bold_c_spans and _open_bold_c_spans[st_i][0] <= cx <= _open_bold_c_spans[st_i][1]:
                    continue
                pl = float(pitch_place(staff, cy))
                if abs(pl) > 11.5:
                    continue
                if prob < 0.55 and abs(pl - round(pl)) > 0.32:
                    continue
                if any(bs == st_i and abs(bx - cx) <= 0.70 * sp and abs(by - cy) <= 0.70 * sp
                       for bs, bx, by in _hd_blocked_pts):
                    continue
                if (crisp_engraved_page or prob < 0.78) and any(
                    bs == st_i and abs(bx - cx) <= 0.70 * sp and abs(by - cy) <= 0.70 * sp
                    for bs, bx, by in _hd_grace_pts
                ):
                    continue
                if (crisp_engraved_page or prob < 0.72) and any(
                    bs == st_i and abs(bx - cx) <= 0.70 * sp and abs(by - cy) <= 0.70 * sp
                    for bs, bx, by in _hd_cue_pts
                ):
                    continue
                if ch == 0 and any(bs == st_i and abs(bx - cx) <= 0.60 * sp for bs, bx in _hd_blocked_cols):
                    continue
                if (ch == 0 or (not crisp_engraved_page and ch == 2 and abs(pl) <= 2.5)) \
                        and any(rx0 <= cx <= rx1 for rx0, rx1 in _hd_rep_spans.get(st_i, ())):
                    if ch == 0 or any(
                        o['staff'] == st_i and cx - float(o['cx']) >= 2.5 * sp
                        and not any(float(o['cx']) < bx < cx for bx in bars.get(st_i, ()))
                        for o in heads
                    ):
                        continue
                if abs(pl) > 4.5:
                    d_own = abs(cy - float(staff['rows'][2]))
                    if any(j != st_i and abs(cy - float(m['rows'][2])) < d_own for j, m in enumerate(staves)):
                        continue
                if any(abs(cx - bx) <= 0.28 * sp for bx in bars.get(st_i, ())):
                    continue
                if ch == 1 and prob < 0.52 and any(abs(cx - sbx) <= 0.65 * sp for sbx in _sys_bar_sk.get(st_i, ())):
                    continue
                if TIMES and (
                    any((crisp_engraved_page or abs(pl) <= (5.6 if (_printed_photocopy_page and sign.get('paired_mid')) else 4.3))
                        and sign['x0'] - 0.2 * sp <= cx <= sign['x1'] + 0.2 * sp
                        for sign in times.get(st_i, []))
                    or (_printed_photocopy_page and abs(pl) <= 5.6 and any(
                        j != st_i and staves[j]['system'] == staff['system']
                        and any(sign.get('paired_mid') and sign['x0'] - 0.2 * sp <= cx <= sign['x1'] + 0.2 * sp
                                for sign in times.get(j, []))
                        for j in range(len(staves))
                    ))
                ):
                    continue
                if any(sign['staff'] == st_i and sign['x0'] - 0.2 * sp <= cx <= sign['x1'] + 0.2 * sp
                       and sign['top'] - 0.3 * sp <= cy <= sign['bottom'] + 0.3 * sp for sign in at_bars):
                    continue
                if any(rd['staff'] == st_i and rd['prob'] >= 0.50
                       and abs(rd['cx'] - cx) <= 0.60 * sp and abs(rd['cy'] - cy) <= 1.10 * sp for rd in hd_rest_dets):
                    continue
                if prob < 0.62 and any(ad['staff'] == st_i and ad['prob'] >= 0.68
                                       and abs(ad['cx'] - cx) <= 0.45 * sp and abs(ad['cy'] - cy) <= 0.55 * sp
                                       for ad in hd_acc_dets):
                    continue
                _is_second_mate = False
                if any(
                    (
                        abs(float(h['cx']) - cx) <= 0.65 * sp and abs(float(h['cy']) - cy) <= 0.58 * sp
                        and not (
                            not crisp_engraved_page and not _printed_photocopy_page
                            and ch in (0, 1) and prob >= 0.78
                            and (not h.get('from_handdet') or float(h.get('handdet_prob', 1.0)) >= 0.85)
                            and 0.38 * sp <= abs(float(h['cy']) - cy) <= 0.62 * sp
                            and abs(round(pl) - round(float(h['place']))) >= 1
                            and abs(float(h['cx']) - cx) >= 0.52 * sp
                        )
                    )
                    or (_printed_photocopy_page and not h.get('from_handdet')
                        and float(h['x0']) - 0.20 * sp <= cx <= float(h['x1']) + 0.20 * sp
                        and abs(float(h['cy']) - cy) <= 0.62 * sp)
                    for h in heads + hd_added if h['staff'] == st_i
                ):
                    continue
                _is_second_mate = (
                    not crisp_engraved_page and not _printed_photocopy_page
                    and any(
                        abs(float(h['cx']) - cx) <= 0.65 * sp
                        and abs(float(h['cy']) - cy) <= 0.62 * sp
                        for h in heads + hd_added if h['staff'] == st_i
                    )
                )
                if ch == 2 and abs(pl) > 3.5 and any(
                    wb['x0'] <= cx <= wb['x1'] and wb['top'] - 0.25 * sp <= cy <= wb['bottom'] + 0.25 * sp
                    for wb in (words or ())
                ):
                    if prob < 0.72:
                        continue
                    # A stemless whole note far below the staff (pl <= -5.5) inside a lyric word band
                    # with no ledger line between the staff bottom and the oval is a lyric letter 'o' (e.g. "on").
                    if pl <= -5.5:
                        ly_t = max(0, int(round(float(staff['rows'][4]) + 0.45 * sp)))
                        ly_b = min(bh_hd, int(round(cy - 0.50 * sp)))
                        lx_l = max(0, int(round(cx - 0.90 * sp)))
                        lx_r = min(bw_hd, int(round(cx + 0.90 * sp)))
                        has_ledg_above = (
                            ly_b > ly_t and lx_r > lx_l
                            and int(bare_hd[ly_t:ly_b, lx_l:lx_r].sum(axis=1).max(initial=0)) >= int(round(1.05 * sp))
                        )
                        if not has_ledg_above:
                            continue
                if ch < 2 and abs(pl) > 5.8 and prob < 0.56 and any(
                    wb['x0'] <= cx <= wb['x1'] and wb['top'] <= cy <= wb['bottom']
                    for wb in (words or ())
                ):
                    continue
                hw = max(4, int(round((0.65 if ch == 2 else 0.55) * sp)))
                hh = max(4, int(round(0.45 * sp)))
                ix0, ix1 = max(0, int(round(cx)) - hw), min(bw_hd, int(round(cx)) + hw + 1)
                iy0, iy1 = max(0, int(round(cy)) - hh), min(bh_hd, int(round(cy)) + hh + 1)
                if ix1 - ix0 < 4 or iy1 - iy0 < 4:
                    continue
                if int(ink_hd[iy0:iy1, ix0:ix1].sum()) < max(4, int(round(0.08 * sp * sp))):
                    continue
                cy_use = cy
                hole_share = 0.0
                _has_real_hole = False
                if ch in (1, 2):
                    hpatch = holes_hd[iy0:iy1, ix0:ix1]
                    h_area = int(hpatch.sum())
                    if h_area >= max(4, int(round(0.05 * sp * sp))):
                        _has_real_hole = True
                        cy_h = iy0 + float(np.nonzero(hpatch)[0].mean())
                        if abs(cy_h - cy) <= 0.30 * sp:
                            cy_use = cy_h
                        hole_share = float(h_area) / max(1.0, (iy1 - iy0) * (ix1 - ix0))
                    else:
                        # A low-confidence stemless whole note well outside the staff must have a real enclosed hole
                        # (rejects open-sided rehearsal digits like '5' or '3' and open-bottomed fermata arches above a real notehead).
                        if ch == 2 and (
                            (abs(pl) >= 5.2 and prob < 0.72)
                            or (
                                _printed_photocopy_page
                                and pl >= 4.4 and max(s['number'] for s in staves) + 1 >= 4
                                and any(
                                    o['staff'] == st_i and abs(float(o['cx']) - cx) <= 0.95 * sp
                                    and pl - float(o['place']) >= 2.8
                                    for o in heads
                                )
                            )
                        ):
                            continue
                        if (_printed_photocopy_page and not crisp_engraved_page and ch == 2 and pl >= 4.2 and cx >= float(staff['x1']) - 5.0 * sp
                                and any(o['staff'] == st_i and abs(float(o['cx']) - cx) <= 0.85 * sp
                                        and pl - float(o['place']) >= 3.0 for o in heads)):
                            continue
                        hole_share = 0.16
                pl_use = float(pitch_place(staff, cy_use))
                if prob < 0.55 and abs(pl_use - round(pl_use)) > 0.32:
                    continue
                x0_b = max(0, int(round(cx)) - hw)
                x1_b = min(bw_hd - 1, int(round(cx)) + hw)
                y0_b = max(0, int(round(cy_use)) - hh)
                y1_b = min(bh_hd - 1, int(round(cy_use)) + hh)
                # Measure actual local ink width of this HandDetNet proposal (important for distinguishing
                # small stencil/burned-out circles ~0.6*sp from wide hollow half/whole ovals ~1.2*sp).
                _lx0 = max(0, int(round(cx - 0.80 * sp)))
                _lx1 = min(bw_hd, int(round(cx + 0.80 * sp)) + 1)
                _ly0 = max(0, int(round(cy_use - 0.50 * sp)))
                _ly1 = min(bh_hd, int(round(cy_use + 0.50 * sp)) + 1)
                _ink_w_sp = (x1_b - x0_b) / sp
                if _lx1 > _lx0 + 2 and _ly1 > _ly0 + 2:
                    _sub_b = bare_hd[_ly0:_ly1, _lx0:_lx1].copy()
                    for _oh in (heads if _printed_photocopy_page else ()):
                        if _oh['staff'] != st_i or _oh.get('from_handdet'):
                            continue
                        _oh_cy = float(_oh['cy'])
                        if abs(_oh_cy - cy_use) < 0.65 * sp:
                            continue
                        _ox0 = max(_lx0, int(_oh['x0']))
                        _ox1 = min(_lx1, int(_oh['x1']) + 1)
                        if _ox1 <= _ox0:
                            continue
                        _ymid = int(round(0.5 * (_oh_cy + cy_use))) - _ly0
                        if _oh_cy < cy_use:
                            _ycut = max(0, min(_sub_b.shape[0], _ymid))
                            if _ycut > 0:
                                _sub_b[:_ycut, _ox0 - _lx0:_ox1 - _lx0] = False
                        else:
                            _ycut = max(0, min(_sub_b.shape[0], _ymid + 1))
                            if _ycut < _sub_b.shape[0]:
                                _sub_b[_ycut:, _ox0 - _lx0:_ox1 - _lx0] = False
                    _col_has = np.nonzero(_sub_b.any(axis=0))[0]
                    if len(_col_has) >= 3:
                        # Measure contiguous ink cluster containing cx (trimming distant neighboring stems/notes).
                        _cx_rel = int(round(cx)) - _lx0
                        _cuts = np.nonzero(np.diff(_col_has) > max(2, int(round(0.18 * sp))))[0]
                        _runs = [(_col_has[a], _col_has[b]) for a, b in zip(np.r_[0, _cuts + 1], np.r_[_cuts, len(_col_has) - 1])]
                        _best_r = min(_runs, key=lambda r: 0 if r[0] <= _cx_rel <= r[1] else min(abs(r[0] - _cx_rel), abs(r[1] - _cx_rel)))
                        if _best_r[0] - 2 <= _cx_rel <= _best_r[1] + 2:
                            _ink_w_sp = float(_best_r[1] - _best_r[0] + 1) / sp
                        elif crisp_engraved_page or (_printed_photocopy_page and prob < 0.58):
                            _ink_w_sp = 0.0
                    elif crisp_engraved_page or (_printed_photocopy_page and prob < 0.58):
                        _ink_w_sp = float(len(_col_has)) / sp
                cand_box = {'x0': x0_b, 'x1': x1_b, 'y0': y0_b, 'y1': y1_b, 'cx': cx, 'cy': cy_use, 'staff': st_i}
                _no_hd_rest = not any(
                    rd['staff'] == st_i and rd['prob'] >= 0.30
                    and abs(rd['cx'] - cx) <= 0.80 * sp and abs(rd['cy'] - cy_use) <= 1.20 * sp
                    for rd in hd_rest_dets
                )
                _rest_skip = (not crisp_engraved_page and prob >= 0.78 and _no_hd_rest)
                _block_skip = (not crisp_engraved_page and prob >= 0.72 and _no_hd_rest and not in_rest(cand_box, rests, sp))
                if (not _rest_skip and in_rest(cand_box, rests if _block_skip else all_rest_hd, sp)) or on_fermata(cand_box, holds, sp):
                    continue
                # Reject eighth-note flag curls, bare stem-wire crossings, and extreme unledgered specks in columns
                # already occupied by an existing classical notehead.
                if _printed_photocopy_page and (ch == 0 or (ch == 1 and not _has_real_hole)):
                    if ch == 0 and abs(pl_use) >= 8.5 and (_ink_w_sp < 1.25 or prob < 0.82):
                        continue
                    _hit_stem_artifact = False
                    for _oc in heads:
                        if _oc['staff'] != st_i or _oc.get('from_handdet') or not _oc.get('stems'):
                            continue
                        for _osc in _oc['stems']:
                            _osx, _oey = float(_osc['x']), float(_osc['end'])
                            _odir = _osc['direction']
                            _otails = (_oc.get('tails') or {}).get(_odir, 0)
                            if ch == 0 and abs(cx - _osx) <= 0.42 * sp and abs(cy_use - _oey) <= 0.75 * sp \
                                    and (_otails >= 1 or _oc.get('flag_ink') or _ink_w_sp < 0.62):
                                _hit_stem_artifact = True
                                break
                            if _ink_w_sp < 0.60 and (
                                abs(cx - _osx) <= 0.24 * sp
                                or (abs(cx - _osx) <= 0.38 * sp and abs(cx - float(_oc['cx'])) >= 0.26 * sp)
                            ) and min(float(_oc['cy']), _oey) - 0.35 * sp <= cy_use <= max(float(_oc['cy']), _oey) + 0.35 * sp:
                                _hit_stem_artifact = True
                                break
                        if _hit_stem_artifact:
                            break
                    if _hit_stem_artifact:
                        continue
                stems_hd: list[dict] = []
                if ch in (0, 1):
                    if _printed_photocopy_page and _ink_w_sp < 0.44:
                        continue
                    is_hol = (ch == 1)
                    # Priority 1: Attach to an independent stroke terminating near cy_use (short stems >= 0.85*sp).
                    bar_xs_s = list(bars.get(st_i, ())) + list(_sys_bar_sk.get(st_i, ()))
                    best_sk = None
                    max_dx_hd = (0.85 if crisp_engraved_page else 0.95) * sp
                    _in_word_band_p1 = any(
                        wb['x0'] <= cx <= wb['x1'] and wb['top'] - 0.15 * sp <= cy_use <= wb['bottom'] + 0.15 * sp
                        for wb in (words or ())
                    )
                    for stroke in layers['strokes']:
                        sx_k = float(stroke['x'])
                        if abs(sx_k - cx) > max_dx_hd:
                            continue
                        if any(abs(sx_k - bx) <= 0.30 * sp for bx in bar_xs_s):
                            continue
                        sy0, sy1 = int(stroke['y0']), int(stroke['y1'])
                        slen = sy1 - sy0 + 1
                        if slen < 0.85 * sp or any(abs(yc - cy_use) > 0.75 * sp for yc in (_f_cross(stroke, sp) or ())):
                            continue
                        if any(j != st_i and m['system'] == staff['system'] and sy0 <= m['rows'][4] and sy1 >= m['rows'][0]
                               for j, m in enumerate(staves)):
                            continue
                        for d_k in ('up', 'down'):
                            if d_k == 'up':
                                if sy0 > cy_use - 0.80 * sp or not (cy_use - 0.85 * sp <= sy1 <= cy_use + 0.90 * sp):
                                    continue
                                side_ok = -0.35 * sp <= (sx_k - cx) <= max_dx_hd
                                ey_k = sy0
                            else:
                                if sy1 < cy_use + 0.80 * sp or not (cy_use - 0.90 * sp <= sy0 <= cy_use + 0.85 * sp):
                                    continue
                                side_ok = -max_dx_hd <= (sx_k - cx) <= 0.35 * sp
                                ey_k = sy1
                            if not side_ok:
                                continue
                            stolen_k = False
                            for ox, oy0, oy1, hcx, hcy in hd_owned.get(st_i, ()):
                                if abs(sx_k - ox) <= (0.35 if _printed_photocopy_page else 0.30) * sp and sy0 <= oy1 + 0.3 * sp and sy1 >= oy0 - 0.3 * sp:
                                    _min_dy_2nd = 0.35 * sp if (not crisp_engraved_page and not _printed_photocopy_page) else 0.65 * sp
                                    if not (abs(cx - hcx) <= 0.65 * sp and abs(cy_use - hcy) >= _min_dy_2nd):
                                        stolen_k = True
                                        break
                                    if _printed_photocopy_page and is_hol and not _has_real_hole:
                                        stolen_k = True
                                        break
                                    _past_p1 = _printed_photocopy_page and (
                                        (d_k == 'up' and cy_use > hcy + 0.30 * sp)
                                        or (d_k == 'down' and cy_use < hcy - 0.30 * sp)
                                    )
                                    if _past_p1:
                                        if _in_word_band_p1:
                                            stolen_k = True
                                            break
                                        if (d_k == 'up' and sy1 < cy_use - 0.25 * sp) or (d_k == 'down' and sy0 > cy_use + 0.25 * sp):
                                            stolen_k = True
                                            break
                            if stolen_k:
                                continue
                            dist_k = abs(sx_k - (cx + (0.45 * sp if d_k == 'up' else -0.45 * sp)))
                            score_k = min(slen, 3.5 * sp) - 1.5 * dist_k
                            if best_sk is None or score_k > best_sk[0]:
                                best_sk = (score_k, d_k, sx_k, ey_k)
                    if best_sk is not None:
                        _, d_k, sx_k, ey_k = best_sk
                        stems_hd = [{'direction': d_k, 'x': int(round(sx_k)), 'end': int(round(ey_k)),
                                     'length': float(abs(cy_use - ey_k)), 'handdet_stem': True}]
                    # Priority 2: Trace a short or floating vertical stem directly on bare ink.
                    if not stems_hd:
                        b_stm = _hd_find_bare_stem(cx, cy_use, x0_b, y0_b, x1_b, y1_b, st_i, sp)
                        if b_stm is not None:
                            stems_hd = [b_stm]
                    # Priority 3: Share an existing same-kind chord stem in the same column
                    # (on non-crisp pages, verify actual vertical ink connects vertically separated heads so a
                    # floating-stem upper voice or under-note staccato/slur never steals a chord stem).
                    if not stems_hd:
                        _bare_p3 = layers['bare']
                        _bh_p3, _bw_p3 = _bare_p3.shape
                        _max_sw3 = max(3, int(round(0.45 * sp)))
                        for o in heads + hd_added:
                            if o['staff'] != st_i or bool(o['hollow']) != is_hol or not o['stems']:
                                continue
                            if abs(float(o['cx']) - cx) > 0.90 * sp or abs(float(o['cy']) - cy_use) < (
                                    0.35 * sp if (not crisp_engraved_page and not _printed_photocopy_page
                                                  and abs(round(pl_use) - round(float(o['place']))) >= 1) else 0.45 * sp):
                                continue
                            for os_s in o['stems']:
                                sx_o = float(os_s['x'])
                                ey_o = float(os_s['end'])
                                d_o = os_s['direction']
                                if abs(sx_o - cx) > 0.85 * sp:
                                    continue
                                if _printed_photocopy_page and ((d_o == 'up' and sx_o - cx < -0.10 * sp) or (d_o == 'down' and cx - sx_o < -0.10 * sp)):
                                    continue
                                past_base = _printed_photocopy_page and (
                                    (d_o == 'up' and cy_use > float(o['cy']) + 0.30 * sp)
                                    or (d_o == 'down' and cy_use < float(o['cy']) - 0.30 * sp)
                                )
                                if past_base:
                                    # Extending past the starting notehead of an existing stem requires continuous slim vertical stem ink.
                                    _sy0 = max(0, int(round(min(cy_use, float(o['cy'])) + 0.22 * sp)))
                                    _sy1 = min(_bh_p3, int(round(max(cy_use, float(o['cy'])) - 0.15 * sp)))
                                    _sxi = int(round(sx_o))
                                    if _sy1 <= _sy0 + 2 or _sxi < 2 or _sxi >= _bw_p3 - 2:
                                        continue
                                    _slim_rows = 0
                                    for _ry3 in range(_sy0, _sy1):
                                        _hit_x = None
                                        for _dx3 in (0, -1, 1):
                                            if _bare_p3[_ry3, _sxi + _dx3] > 0:
                                                _hit_x = _sxi + _dx3
                                                break
                                        if _hit_x is None:
                                            continue
                                        _lx3 = _hit_x
                                        while _lx3 > 0 and (_hit_x - _lx3) <= _max_sw3 and _bare_p3[_ry3, _lx3 - 1] > 0:
                                            _lx3 -= 1
                                        _rx3 = _hit_x
                                        while _rx3 + 1 < _bw_p3 and (_rx3 - _lx3) <= _max_sw3 and _bare_p3[_ry3, _rx3 + 1] > 0:
                                            _rx3 += 1
                                        if (_rx3 - _lx3 + 1) <= _max_sw3:
                                            _slim_rows += 1
                                    if _slim_rows < 0.75 * (_sy1 - _sy0):
                                        continue
                                elif not crisp_engraved_page and abs(cy_use - float(o['cy'])) >= 0.90 * sp:
                                    _iy0 = max(0, int(round(min(cy_use, float(o['cy'])) + 0.35 * sp)))
                                    _iy1 = min(_bh_p3, int(round(max(cy_use, float(o['cy'])) - 0.35 * sp)))
                                    _ix0 = max(0, int(round(sx_o)) - 2)
                                    _ix1 = min(_bw_p3, int(round(sx_o)) + 3)
                                    if _iy1 > _iy0 + 3 and _ix1 > _ix0:
                                        _bridge_cov = float((_bare_p3[_iy0:_iy1, _ix0:_ix1] > 0).any(axis=1).mean())
                                        if _bridge_cov < 0.45:
                                            continue
                                if d_o == 'up' and (ey_o <= cy_use - 0.70 * sp) and (cy_use <= float(o['cy']) + 2.2 * sp):
                                    stems_hd = [{'direction': 'up', 'x': int(round(sx_o)), 'end': int(round(ey_o)),
                                                 'length': float(abs(cy_use - ey_o)), 'handdet_stem': True}]
                                    break
                                if d_o == 'down' and (ey_o >= cy_use + 0.70 * sp) and (cy_use >= float(o['cy']) - 2.2 * sp):
                                    stems_hd = [{'direction': 'down', 'x': int(round(sx_o)), 'end': int(round(ey_o)),
                                                 'length': float(abs(cy_use - ey_o)), 'handdet_stem': True}]
                                    break
                            if stems_hd:
                                break
                    # Priority 4: High-confidence fallback virtual stem when ink stem was badly broken/erased.
                    if not stems_hd:
                        if _printed_photocopy_page:
                            if any(wb['x0'] <= cx <= wb['x1'] and wb['top'] <= cy_use <= wb['bottom'] for wb in (words or ())):
                                continue
                            _cls_in_col = [
                                o for o in heads
                                if not o.get('from_handdet') and o['staff'] == st_i and abs(float(o['cx']) - cx) <= 0.85 * sp
                            ]
                            _has_cls_col = bool(_cls_in_col)
                            if ch == 0 and _has_cls_col:
                                _has_cls_up = any(s['direction'] == 'up' for o in _cls_in_col for s in o.get('stems', ()))
                                _has_cls_dn = any(s['direction'] == 'down' for o in _cls_in_col for s in o.get('stems', ()))
                                _opp_dir_ok = (
                                    (cy_use < min(float(o['cy']) for o in _cls_in_col) - 1.5 * sp
                                     and (not _has_cls_up or (prob >= 0.86 and _ink_w_sp >= 0.85
                                                              and cy_use < min(float(o['cy']) for o in _cls_in_col) - 2.0 * sp)))
                                    or (cy_use > max(float(o['cy']) for o in _cls_in_col) + 1.5 * sp and not _has_cls_dn)
                                )
                                _max_pl_p4 = 7.6 if _opp_dir_ok else 5.6
                                if not (prob >= 0.84 and _ink_w_sp >= 0.78 and abs(pl_use) < _max_pl_p4):
                                    continue
                            if ch == 1 and _has_cls_col:
                                _has_cls_up = any(s['direction'] == 'up' for o in _cls_in_col for s in o.get('stems', ()))
                                _has_cls_dn = any(s['direction'] == 'down' for o in _cls_in_col for s in o.get('stems', ()))
                                _min_dy_p4 = min(abs(cy_use - float(o['cy'])) for o in _cls_in_col)
                                _unholed_opp_ok = (
                                    prob >= 0.82 and _ink_w_sp >= 0.85 and abs(pl_use) <= 5.5
                                    and _min_dy_p4 >= 1.2 * sp
                                )
                                if (_has_cls_up and _has_cls_dn) or (not _has_real_hole and not _unholed_opp_ok):
                                    continue
                        if (ch == 0 and prob >= 0.50) or (
                            ch == 1 and (
                                prob >= 0.56
                                or (not crisp_engraved_page and not _printed_photocopy_page and prob >= 0.50
                                    and not any(o['staff'] == st_i
                                                and abs(float(o['cx']) - cx) <= 0.85 * sp
                                                and abs(float(o['cy']) - cy) <= 1.20 * sp
                                                for o in heads + hd_added))
                            )
                        ):
                            same_col = [o for o in heads + hd_added
                                        if o['staff'] == st_i and abs(float(o['cx']) - cx) <= 0.65 * sp]
                            if not same_col and not crisp_engraved_page:
                                same_col = [o for o in heads + hd_added
                                            if o['staff'] == st_i and abs(float(o['cx']) - cx) <= 1.25 * sp
                                            and abs(float(o['cy']) - cy_use) >= 1.8 * sp]
                            if same_col:
                                d_v = 'up' if cy_use < min(float(o['cy']) for o in same_col) else 'down'
                            else:
                                d_v = 'up' if float(pitch_place(staff, cy_use)) < 0 else 'down'
                            sx_v = int(round(x1_b if d_v == 'up' else x0_b))
                            ey_v = int(round(cy_use - 2.2 * sp if d_v == 'up' else cy_use + 2.2 * sp))
                            stems_hd = [{'direction': d_v, 'x': sx_v, 'end': ey_v,
                                         'length': 2.2 * sp, 'lost': True, 'handdet_stem': True}]
                        else:
                            continue
                    # Reject 1D wire/staff-line intersections for filled HandDet proposals that lack any 2D ball body
                    # once neighboring classical heads and the attached thin stem wire are masked out.
                    if _printed_photocopy_page and ch == 0 and _lx1 > _lx0 + 2 and _ly1 > _ly0 + 2:
                        _sub_ns = _sub_b.copy()
                        _r_st_ns = max(2, int(round(0.18 * sp)))
                        for _s_ns in stems_hd:
                            _sx_rel = int(round(float(_s_ns['x']))) - _lx0
                            _sub_ns[:, max(0, _sx_rel - _r_st_ns):min(_sub_ns.shape[1], _sx_rel + _r_st_ns + 1)] = False
                        _col_h_ns = _sub_ns.sum(axis=0) / sp
                        _w45_ns = float((_col_h_ns >= 0.45).sum()) / sp
                        _area_ns = float(_sub_ns.sum()) / (sp * sp)
                        if _w45_ns < 0.25 and _area_ns < 0.28:
                            continue
                else:
                    # ch == 2 (whole note / breve): do not discard breves '|o|' flanked by side strokes
                    # at +/- 0.5..0.65*sp; only drop low-confidence proposals bisected through their center.
                    if (crisp_engraved_page or prob < 0.65) and any(
                           abs(float(sk['x']) - cx) <= (0.65 if crisp_engraved_page else 0.25) * sp
                           and sk['y0'] <= cy_use + 0.50 * sp and sk['y1'] >= cy_use - 0.50 * sp
                           and (sk['y1'] - sk['y0'] + 1) >= 1.6 * sp
                           for sk in layers['strokes']
                           if not any(abs(float(sk['x']) - bx) <= 0.30 * sp for bx in bars.get(st_i, ()))):
                        continue
                cand_hd = {
                    'x0': x0_b, 'y0': y0_b, 'x1': x1_b, 'y1': y1_b,
                    'cx': cx, 'cy': cy_use, 'staff': st_i, 'staff_ref': staff,
                    'place': float(pitch_place(staff, cy_use)),
                    'hollow': (ch in (1, 2)), 'hole': hole_share,
                    'stems': stems_hd, 'tails': {}, 'mark': None, 'core': None, 'alt': None,
                    'from_handdet': True, 'handdet_prob': prob, 'handdet_ch': ch, 'local_ink_w': _ink_w_sp,
                    '_no_real_hole': (ch in (1, 2) and not _has_real_hole),
                    '_p4_need_sym': (ch in (0, 1)) and bool(not stems_hd or any(s.get('lost') for s in stems_hd)) and _printed_photocopy_page,
                    '_is_second_mate': _is_second_mate,
                }
                hd_added.append(cand_hd)
                hd_staves.add(st_i)
                for _s in stems_hd:
                    hd_owned.setdefault(st_i, []).append(
                        (float(_s['x']), min(cy_use, float(_s['end'])), max(cy_use, float(_s['end'])), cx, cy_use)
                    )
            # Stage-2 SymNet-Hand Non-Head Veto: reject unmistakable rests, accidentals, dots, clefs,
            # dynamics, fermatas, and 100%-noise false positives BEFORE extending heads (prevents Petaluma
            # rests from being swallowed into noteheads while preserving 100% of real handwritten heads).
            if hd_added and (hand_w is not None or sym_w is not None):
                hd_pts = [(int(h['staff']), float(h['cx']), float(h['cy'])) for h in hd_added]
                hd_ph = classify.classify_points(layers, hd_pts, hand_w) if hand_w is not None else None
                hd_ps = classify.classify_points(layers, hd_pts, sym_w) if sym_w is not None else None
                hd_kept = []
                for idx_h, cand_h in enumerate(hd_added):
                    if (_printed_photocopy_page and not crisp_engraved_page
                            and cand_h.get('hollow') and cand_h.get('_no_real_hole') and not cand_h.get('stems')
                            and float(cand_h['place']) >= 4.2
                            and float(cand_h['cx']) >= float(cand_h['staff_ref']['x1']) - 5.0 * space
                            and any(
                                o is not cand_h and o['staff'] == cand_h['staff']
                                and abs(float(o['cx']) - float(cand_h['cx'])) <= 0.85 * space
                                and float(cand_h['place']) - float(o['place']) >= 1.5
                                for o in heads + hd_added
                            )):
                        continue
                    ph = hd_ph[idx_h] if hd_ph is not None else None
                    ps = hd_ps[idx_h] if hd_ps is not None else None
                    if (cand_h.get('handdet_ch') == 1 and cand_h.get('_no_real_hole')
                            and float(cand_h['place']) >= 4.5
                            and (not cand_h.get('stems') or all(s.get('lost') for s in cand_h.get('stems', ())))
                            and (ps is None or float(ps[1]) < 0.90)
                            and any(
                                o['staff'] == cand_h['staff'] and not o.get('from_handdet')
                                and abs(float(o['cx']) - float(cand_h['cx'])) <= 0.65 * space
                                and float(o['place']) < 4.0
                                for o in heads
                            )):
                        continue
                    if ph is not None:
                        p_head_h = float(ph[:4].sum())
                        p_sym_h = float(ph[4:18].sum())
                        p_ns_h = float(ph[18]) if len(ph) > 18 else 0.0
                        if p_sym_h >= 0.65 and p_head_h <= 0.15:
                            _ledg_sharp_fp = (
                                not crisp_engraved_page
                                and abs(float(cand_h['place'])) >= 5.5
                                and float(cand_h.get('handdet_prob', 0.0)) >= 0.68
                                and int(np.argmax(ph)) in (9, 11)
                                and not any(
                                    o['staff'] == cand_h['staff']
                                    and abs(float(o['cx']) - float(cand_h['cx'])) <= 0.85 * space
                                    and abs(float(o['cy']) - float(cand_h['cy'])) <= 1.35 * space
                                    for o in heads
                                )
                                and not any(
                                    ad['staff'] == cand_h['staff'] and int(ad['ch']) in (6, 8)
                                    and float(ad['prob']) >= 0.45
                                    and abs(float(ad['cx']) - float(cand_h['cx'])) <= 0.75 * space
                                    and abs(float(ad['cy']) - float(cand_h['cy'])) <= 0.75 * space
                                    for ad in hd_acc_dets
                                )
                            )
                            if not _ledg_sharp_fp:
                                continue
                        if (_printed_photocopy_page and cand_h.get('handdet_ch') == 0
                                and float(cand_h['cx']) < float(cand_h['staff_ref']['x1']) - 2.5 * space
                                and float(cand_h.get('handdet_prob', 0.0)) < 0.68
                                and float(ph[0]) < 0.60 and float(ph[9:12].sum()) >= 0.15):
                            continue
                        if crisp_engraved_page and p_ns_h >= 0.985 and p_head_h <= 0.01:
                            continue
                    if ps is not None:
                        p_head_s = float(ps[:4].sum())
                        p_sym_s = float(ps[4:18].sum())
                        p_head_h = float(ph[:4].sum()) if ph is not None else p_head_s
                        p_ns_s = float(ps[18]) if len(ps) > 18 else 0.0
                        p_ns_h_cur = float(ph[18]) if (ph is not None and len(ph) > 18) else p_ns_s
                        if _printed_photocopy_page and p_ns_s >= 0.95 and p_ns_h_cur >= 0.95 and p_head_s <= 0.02 and p_head_h <= 0.02:
                            continue
                        if _printed_photocopy_page and p_sym_s >= 0.92 and p_head_s <= 0.05 and p_head_h <= 0.20:
                            continue
                        if _printed_photocopy_page and not crisp_engraved_page and cand_h.get('from_handdet') \
                                and cand_h.get('handdet_ch') == 0 \
                                and float(cand_h.get('handdet_prob', 1.0)) < 0.58 \
                                and p_head_s <= 0.20 and (ph is None or float(ph[0]) < 0.30) and (p_sym_s + p_ns_s) >= 0.80:
                            continue
                        if cand_h.get('_is_second_mate') and (not (p_head_h >= 0.85 or p_head_s >= 0.70) or p_ns_h_cur > 0.05):
                            continue
                        if (not crisp_engraved_page and not _printed_photocopy_page
                                and cand_h.get('handdet_ch') == 1 and float(cand_h.get('handdet_prob', 1.0)) < 0.56
                                and (p_head_h < 0.90 or p_ns_h_cur > 0.05)):
                            continue
                        if not crisp_engraved_page and cand_h.get('from_handdet') \
                                and cand_h.get('handdet_ch') == 2 \
                                and float(cand_h.get('handdet_prob', 0.0)) >= 0.70 \
                                and p_head_s >= 0.97 and p_head_h >= 0.98 \
                                and p_ns_s <= 0.01 and p_ns_h_cur <= 0.01 \
                                and any(
                                    o is not cand_h and o['staff'] == cand_h['staff']
                                    and abs(float(o['cx']) - float(cand_h['cx'])) <= 0.65 * space
                                    for o in heads + hd_added
                                ):
                            cand_h['_unanimous_ch2'] = True
                        if not crisp_engraved_page and cand_h.get('from_handdet') \
                                and float(cand_h['cx']) <= float(ends[int(cand_h['staff'])]) + 1.2 * space \
                                and (cand_h.get('handdet_ch') == 2 or not cand_h.get('stems')) \
                                and p_ns_s >= 0.85 and p_ns_h_cur >= 0.70 and p_head_s <= 0.10 and p_head_h <= 0.25:
                            continue
                        if not crisp_engraved_page and cand_h.get('from_handdet') \
                                and float(cand_h.get('handdet_prob', 1.0)) < 0.58 \
                                and p_ns_s >= 0.95 and p_ns_h_cur >= 0.95 and p_head_s <= 0.03 and p_head_h <= 0.03:
                            continue
                        if _printed_photocopy_page and cand_h.get('from_handdet'):
                            if (cand_h.get('stems') and all(s.get('lost') and s.get('handdet_stem') for s in cand_h['stems'])
                                    and float(ps[0]) <= 0.02
                                    and ((float(ps[1]) >= 0.55 and float(ps[2]) <= 0.15) or float(ps[2]) >= 0.60)):
                                cand_h['hollow'] = True
                                cand_h['_sym_hollow'] = True
                                if float(ps[2]) >= 0.50:
                                    cand_h['stems'] = []
                                    cand_h['_no_detached_stem'] = True
                        if cand_h.get('_p4_need_sym') and cand_h.get('_no_real_hole') and float(ps[1]) < 0.85:
                            continue
                        if cand_h.get('_p4_need_sym') and abs(float(cand_h['place'])) >= 5.6 and float(ps[0]) < 0.85:
                            continue
                    hd_kept.append(cand_h)
                hd_added = hd_kept
                hd_staves = {int(h['staff']) for h in hd_added}
            if hd_added:
                # Non-destructively compute stems/tails/dots/accidentals for newly added HandDetNet heads
                # while keeping every pre-existing head's tails/dots/accidentals 100% untouched.
                cut_stems(layers, hd_added, words)
                broken_stems(layers, hd_added)
                saved_hd_dots = {id(h): (h.get('dot', False), h.get('dot_sure', False), h.get('dot_near', False)) for h in heads}
                saved_hd_tails = {id(h): dict(h.get('tails') or {}) for h in heads if h['staff'] in hd_staves}
                heads.extend(hd_added)
                st_sub_hd = [h for h in heads if h['staff'] in hd_staves]
                count_tails(layers, st_sub_hd)
                loops_have_flags(layers, hd_added)
                for h in st_sub_hd:
                    if id(h) in saved_hd_tails:
                        h['tails'] = saved_hd_tails[id(h)]
                dots(layers, heads)
                for h in heads:
                    if id(h) in saved_hd_dots:
                        h['dot'], h['dot_sure'], h['dot_near'] = saved_hd_dots[id(h)]
                if 'strokes' in SIGNS:
                    for st_i in hd_staves:
                        for sign in note_signs(layers, st_i, hd_added, ends[st_i], staff_bars=bars.get(st_i)):
                            if any(time['x0'] - 0.2 * space <= (sign['x0'] + sign['x1']) / 2 <= time['x1'] + 0.2 * space
                                   for time in times.get(st_i, [])):
                                continue
                            sign['head']['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
                # Re-normalize two-voice stem ownership when HandDet rescued a close vertical chord partner
                # beneath/above a classical head that previously held both ['up', 'down'] stems, or swapped
                # opposing stems on a close 3rd-interval HandDet pair.
                for _st_u in (hd_staves if _printed_photocopy_page else ()):
                    _sp_u = float(staves[_st_u].get('space') or space)
                    _st_hs = [h for h in heads if h['staff'] == _st_u and h.get('stems')]
                    for _hd_n in [h for h in _st_hs if h.get('from_handdet')]:
                        for _hc in _st_hs:
                            if _hc is _hd_n or _hc.get('from_handdet'):
                                continue
                            _dirs_c = {s['direction'] for s in _hc['stems']}
                            if not ({'up', 'down'} <= _dirs_c):
                                continue
                            if abs(float(_hd_n['cx']) - float(_hc['cx'])) > 0.65 * _sp_u:
                                continue
                            _dy_u = float(_hd_n['cy']) - float(_hc['cy'])
                            if 0.45 * _sp_u <= _dy_u <= 2.2 * _sp_u:
                                _dn_stms = [s for s in _hc['stems'] if s['direction'] == 'down']
                                _hc['stems'] = [s for s in _hc['stems'] if s['direction'] == 'up']
                                if isinstance(_hc.get('tails'), dict):
                                    _hc['tails'].pop('down', None)
                                if _dn_stms and not any(s['direction'] == 'down' and not s.get('lost') for s in _hd_n['stems']):
                                    _ds0 = dict(_dn_stms[0])
                                    _ds0['length'] = float(abs(float(_hd_n['cy']) - float(_ds0['end'])))
                                    _hd_n['stems'] = [_ds0]
                            elif -2.2 * _sp_u <= _dy_u <= -0.45 * _sp_u:
                                _up_stms = [s for s in _hc['stems'] if s['direction'] == 'up']
                                _hc['stems'] = [s for s in _hc['stems'] if s['direction'] == 'down']
                                if isinstance(_hc.get('tails'), dict):
                                    _hc['tails'].pop('up', None)
                                if _up_stms and not any(s['direction'] == 'up' and not s.get('lost') for s in _hd_n['stems']):
                                    _us0 = dict(_up_stms[0])
                                    _us0['length'] = float(abs(float(_hd_n['cy']) - float(_us0['end'])))
                                    _hd_n['stems'] = [_us0]
                    _hd_only = [h for h in _st_hs if h.get('from_handdet') and len(h['stems']) == 1]
                    for _i_a, _ha in enumerate(_hd_only):
                        for _hb in _hd_only[_i_a + 1:]:
                            if abs(float(_ha['cx']) - float(_hb['cx'])) > 0.55 * _sp_u:
                                continue
                            _hi_h, _lo_h = (_ha, _hb) if float(_ha['cy']) < float(_hb['cy']) else (_hb, _ha)
                            _dy_h = float(_lo_h['cy']) - float(_hi_h['cy'])
                            if not (0.45 * _sp_u <= _dy_h <= 1.35 * _sp_u):
                                continue
                            _sh_i, _sl_o = _hi_h['stems'][0], _lo_h['stems'][0]
                            if _sh_i['direction'] == 'down' and _sl_o['direction'] == 'up' \
                                    and float(_sl_o['end']) <= float(_hi_h['cy']) - 1.0 * _sp_u \
                                    and float(_sh_i['end']) >= float(_lo_h['cy']) + 1.0 * _sp_u:
                                _new_up = dict(_sl_o, length=float(abs(float(_hi_h['cy']) - float(_sl_o['end']))))
                                _new_dn = dict(_sh_i, length=float(abs(float(_lo_h['cy']) - float(_sh_i['end']))))
                                _hi_h['stems'], _lo_h['stems'] = [_new_up], [_new_dn]
                                _hi_h['tails'], _lo_h['tails'] = dict(_lo_h.get('tails') or {}), dict(_hi_h.get('tails') or {})

    # Polyphonic photocopy-faded upper-2nd partner recovery: when a two-voice staff has a lone
    # down-stem filled notehead with no up-stem partner in its column, probe 1 step (0.5*sp) above
    # for a faded touching upper-voice notehead backed by a broken upward stem trace and dual SymNet
    # agreement (SymNet-Hand >= 0.990 and SymNet-Clean >= 0.85).
    if crisp_engraved_page and neural_on and sym_w is not None and hand_w is not None and heads:
        _bare_p2 = layers['bare'] > 0
        _stems_p2 = layers['stems'] > 0
        _bh_p2, _bw_p2 = _bare_p2.shape
        _by_st_p2: dict[int, list[dict]] = {}
        for _h2 in heads:
            _by_st_p2.setdefault(int(_h2['staff']), []).append(_h2)
        _p2_cands: list[tuple[int, float, float, float, int, int, float]] = []
        for _st_i, _sh2 in _by_st_p2.items():
            _st2 = staves[_st_i]
            _sp2 = float(_st2.get('space') or space)
            _ups2 = [float(o['cx']) for o in _sh2 if any(s['direction'] == 'up' for s in o.get('stems') or ())]
            _dns2 = [float(o['cx']) for o in _sh2 if any(s['direction'] == 'down' for s in o.get('stems') or ())]
            if len(_ups2) < 4 or len(_dns2) < 4:
                continue
            _opp_cols = sum(1 for ux in _ups2 if any(abs(ux - dx) <= 1.2 * _sp2 for dx in _dns2))
            if _opp_cols < 4:
                continue
            _rx2 = max(3, int(round(0.45 * _sp2)))
            _ry2 = max(3, int(round(0.35 * _sp2)))
            _st_bars2 = bars.get(_st_i, ())
            for _h2 in _sh2:
                if _h2.get('hollow') or len(_h2.get('stems') or ()) != 1 or _h2['stems'][0]['direction'] != 'down':
                    continue
                _cx2 = float(_h2['cx'])
                if any(o is not _h2 and abs(float(o['cx']) - _cx2) <= 1.2 * _sp2 for o in _sh2):
                    continue
                _pl_up = round(float(_h2['place'])) + 1
                if abs(_pl_up) > 6:
                    continue
                _gy2 = float(_st2['rows'][2]) - 0.5 * _pl_up * _sp2
                if any(abs(float(o['cx']) - _cx2) <= 0.85 * _sp2 and abs(float(o['cy']) - _gy2) <= 0.42 * _sp2
                       for o in _sh2):
                    continue
                _y0p = max(0, int(round(_gy2)) - _ry2)
                _y1p = min(_bh_p2, int(round(_gy2)) + _ry2 + 1)
                _x0p = max(0, int(round(_cx2)) - _rx2)
                _x1p = min(_bw_p2, int(round(_cx2)) + _rx2 + 1)
                if _y1p - _y0p < 4 or _x1p - _x0p < 4:
                    continue
                _ns2 = _bare_p2[_y0p:_y1p, _x0p:_x1p] & (~_stems_p2[_y0p:_y1p, _x0p:_x1p])
                if float(_ns2.mean()) < 0.25 or float(_ns2.any(axis=0).mean()) < 0.75:
                    continue
                # Require real notehead ink strictly in the upper half above the lower partner
                # (prevents borrowing only the top edge of a lone notehead).
                _uy0 = max(0, int(round(_gy2 - 0.45 * _sp2)))
                _uy1 = min(_bh_p2, int(round(_gy2 - 0.05 * _sp2)))
                _ux0 = max(0, int(round(_cx2 - 0.55 * _sp2)))
                _ux1 = min(_bw_p2, int(round(_cx2 + 0.55 * _sp2)))
                if _uy1 <= _uy0 or _ux1 <= _ux0:
                    continue
                _uns2 = _bare_p2[_uy0:_uy1, _ux0:_ux1] & (~_stems_p2[_uy0:_uy1, _ux0:_ux1])
                if float(_uns2.mean()) < 0.16:
                    continue
                _sy0 = max(0, int(round(_gy2 - 2.6 * _sp2)))
                _sy1 = max(_sy0 + 1, int(round(_gy2 - 0.5 * _sp2)))
                if _sy1 - _sy0 < max(8, int(round(1.0 * _sp2))):
                    continue
                _best_cov = 0.0
                _best_sx = int(round(_cx2))
                for _sx_i in range(max(2, int(round(_cx2 - 0.25 * _sp2))),
                                   min(_bw_p2 - 2, int(round(_cx2 + 0.60 * _sp2))) + 1):
                    if any(abs(_sx_i - bx) <= 0.40 * _sp2 for bx in _st_bars2):
                        continue
                    _strip = _bare_p2[_sy0:_sy1, _sx_i - 1:_sx_i + 2].any(axis=1)
                    _cov = float(_strip.mean())
                    if _cov < 0.24 or _cov <= _best_cov:
                        continue
                    # Verify the upward trace is a slim vertical stem (<= 0.22*sp wide), never a rest or beam.
                    _ws_r = []
                    for _dr in np.nonzero(_strip)[0]:
                        _yr = _sy0 + int(_dr)
                        _lx = _sx_i
                        while _lx > 0 and _bare_p2[_yr, _lx - 1]:
                            _lx -= 1
                        _rx = _sx_i
                        while _rx < _bw_p2 - 1 and _bare_p2[_yr, _rx + 1]:
                            _rx += 1
                        _ws_r.append(_rx - _lx + 1)
                    if not _ws_r or float(np.median(_ws_r)) > 0.22 * _sp2:
                        continue
                    _best_cov = _cov
                    _best_sx = _sx_i
                if _best_cov < 0.24:
                    continue
                _p2_cands.append((_st_i, _cx2, _gy2, float(_pl_up), _best_sx, _sy0, _sp2))
        if _p2_cands:
            _p2_pts = [(c[0], c[1], c[2]) for c in _p2_cands]
            _p2_ph = classify.classify_points(layers, _p2_pts, hand_w)
            _p2_ps = classify.classify_points(layers, _p2_pts, sym_w)
            _p2_added: list[dict] = []
            _p2_staves: set[int] = set()
            for (_st_i, _cx2, _gy2, _pl_up, _sx2, _sy0, _sp2), _prh, _prs in zip(_p2_cands, _p2_ph, _p2_ps):
                if float(_prh[0]) < 0.990 or float(_prh[18]) > 0.01 or float(_prs[0]) < 0.85:
                    continue
                _hw2 = max(4, int(round(0.55 * _sp2)))
                _hh2 = max(4, int(round(0.45 * _sp2)))
                _cand2 = {
                    'x0': max(0, int(round(_cx2)) - _hw2),
                    'x1': min(_bw_p2 - 1, int(round(_cx2)) + _hw2),
                    'y0': max(0, int(round(_gy2)) - _hh2),
                    'y1': min(_bh_p2 - 1, int(round(_gy2)) + _hh2),
                    'cx': _cx2, 'cy': _gy2, 'staff': _st_i, 'staff_ref': staves[_st_i],
                    'place': _pl_up, 'hollow': False, 'hole': 0.0,
                    'stems': [{'direction': 'up', 'x': _sx2, 'end': _sy0, 'length': float(abs(_gy2 - _sy0))}],
                    'tails': {}, 'mark': None, 'core': None, 'alt': None,
                    'symnet': _prs, 'from_poly_2nd': True,
                }
                if not in_rest(_cand2, all_rest_boxes, _sp2):
                    _p2_added.append(_cand2)
                    _p2_staves.add(_st_i)
            if _p2_added:
                _saved_p2_dots = {id(h): (h.get('dot', False), h.get('dot_sure', False), h.get('dot_near', False)) for h in heads}
                _saved_p2_tails = {id(h): dict(h.get('tails') or {}) for h in heads if h['staff'] in _p2_staves}
                heads.extend(_p2_added)
                _sub_p2 = [h for h in heads if h['staff'] in _p2_staves]
                count_tails(layers, _sub_p2)
                for h in _sub_p2:
                    if id(h) in _saved_p2_tails:
                        h['tails'] = _saved_p2_tails[id(h)]
                dots(layers, heads)
                for h in heads:
                    if id(h) in _saved_p2_dots:
                        h['dot'], h['dot_sure'], h['dot_near'] = _saved_p2_dots[id(h)]

    from . import metronome
    heads = metronome.without_beats(layers, heads)
    # Check extra heads that the neural detector supplied after the first check.
    heads = scan_dynamics.without_level_letters(heads, dynamic_marks)

    # Reject metronome tempo cue heads (e.g. '♩ = 120') printed above a staff with no ledger lines and an '=' sign.
    if (crisp_engraved_page or _printed_photocopy_page) and heads and layers.get('bare') is not None:
        _bare_mt = layers['bare'] > 0
        _bh_mt, _bw_mt = _bare_mt.shape
        _mt_drop: set[int] = set()
        for h_mt in heads:
            if float(h_mt.get('place', 0.0)) < 5.5 or h_mt.get('ledgers'):
                continue
            if h_mt.get('hollow') and len(h_mt.get('stems') or ()) != 1:
                continue
            st_mt = int(h_mt['staff'])
            staff_mt = staves[st_mt]
            sp_mt = float(staff_mt.get('space') or space)
            cx_mt, cy_mt = float(h_mt['cx']), float(h_mt['cy'])
            if any(
                o is not h_mt and int(o['staff']) == st_mt
                and abs(float(o['cx']) - cx_mt) <= 0.85 * sp_mt
                for o in heads
            ):
                continue
            # Require zero ledger lines between the notehead and the top staff line.
            lx0_m = max(0, int(round(cx_mt - 0.65 * sp_mt)))
            lx1_m = min(_bw_mt, int(round(cx_mt + 0.65 * sp_mt)))
            ly0_m = max(int(h_mt['y1']) + 2, int(round(cy_mt + 0.62 * sp_mt)))
            ly1_m = min(_bh_mt, int(round(float(staff_mt['rows'][0]) - 0.35 * sp_mt)))
            if lx1_m > lx0_m and ly1_m > ly0_m and float(_bare_mt[ly0_m:ly1_m, lx0_m:lx1_m].mean(axis=1).max()) >= 0.55:
                continue
            eq_x0 = max(0, int(round(max(cx_mt + 0.50 * sp_mt, float(h_mt['x1']) + 0.12 * sp_mt))))
            eq_x1 = min(_bw_mt, int(round(cx_mt + 2.45 * sp_mt)))
            eq_y0 = max(0, int(round(cy_mt - 0.65 * sp_mt)))
            eq_y1 = min(_bh_mt, int(round(cy_mt + 0.65 * sp_mt)))
            if eq_x1 - eq_x0 < max(4, int(round(0.45 * sp_mt))) or eq_y1 - eq_y0 < max(4, int(round(0.45 * sp_mt))):
                continue
            sub_eq = _bare_mt[eq_y0:eq_y1, eq_x0:eq_x1]
            col_any = sub_eq.any(axis=0)
            runs_x: list[tuple[int, int]] = []
            rx_s = None
            for xi, v in enumerate(col_any):
                if v and rx_s is None:
                    rx_s = xi
                elif not v and rx_s is not None:
                    if xi - rx_s >= 0.45 * sp_mt:
                        runs_x.append((rx_s, xi))
                    rx_s = None
            if rx_s is not None and len(col_any) - rx_s >= 0.45 * sp_mt:
                runs_x.append((rx_s, len(col_any)))
            is_eq = False
            for rx0, rx1 in runs_x:
                if (rx1 - rx0) > 1.75 * sp_mt:
                    continue
                rcov = sub_eq[:, rx0:rx1].mean(axis=1)
                hbars: list[tuple[int, int]] = []
                by_s = None
                for yi, c in enumerate(rcov):
                    if c >= 0.65 and by_s is None:
                        by_s = yi
                    elif c < 0.65 and by_s is not None:
                        hbars.append((by_s, yi))
                        by_s = None
                if by_s is not None:
                    hbars.append((by_s, len(rcov)))
                if len(hbars) != 2:
                    continue
                (t0, t1), (b0, b1) = hbars
                if max(t1 - t0, b1 - b0) > max(3, int(round(0.25 * sp_mt))):
                    continue
                if (b0 - t1) < max(2, int(round(0.15 * sp_mt))):
                    continue
                if float(rcov[t1:b0].max()) > 0.08:
                    continue
                if (t0 > 0 and float(rcov[:t0].max()) > 0.12) or (b1 < len(rcov) and float(rcov[b1:].max()) > 0.12):
                    continue
                is_eq = True
                break
            if is_eq:
                _mt_drop.add(id(h_mt))
        if _mt_drop:
            heads = [h for h in heads if id(h) not in _mt_drop]

    # Split vertically fused 2nd-interval filled single-stem chords on printed photocopies (two heads glued vertically
    # into a ~1.42..1.62*hh blob centered half-way between the adjacent line and space). NoteNet verifies both halves.
    if _printed_photocopy_page and heads and layers.get('head') and layers.get('bare') is not None:
        _hw_2nd, _hh_2nd = layers['head']
        _bare_2nd = layers['bare']
        _bh_2nd, _bw_2nd = _bare_2nd.shape[:2]
        _new_heads_2nd: list[dict] = []
        for h_2 in heads:
            stems_2 = h_2.get('stems') or ()
            if h_2.get('hollow') or len(stems_2) != 1 or h_2.get('triplet'):
                _new_heads_2nd.append(h_2)
                continue
            st_2 = int(h_2['staff'])
            sp_2 = float(staves[st_2].get('space') or space)
            ow_2 = float(h_2['x1'] - h_2['x0'] + 1)
            oh_2 = float(h_2['y1'] - h_2['y0'] + 1)
            pl_2 = float(h_2['place'])
            if (ow_2 > 1.28 * _hw_2nd or oh_2 < 1.42 * _hh_2nd or oh_2 >= 1.62 * _hh_2nd
                    or abs(pl_2 - round(pl_2)) < 0.36 or abs(pl_2) > 10.5):
                _new_heads_2nd.append(h_2)
                continue
            hi_pl = float(math.ceil(pl_2))
            lo_pl = float(math.floor(pl_2))
            if hi_pl - lo_pl != 1.0:
                _new_heads_2nd.append(h_2)
                continue
            has_hi = any(
                o is not h_2 and int(o['staff']) == st_2
                and abs(float(o['cx']) - float(h_2['cx'])) <= 0.65 * sp_2
                and abs(float(o['place']) - hi_pl) <= 0.60
                for o in heads
            )
            has_lo = any(
                o is not h_2 and int(o['staff']) == st_2
                and abs(float(o['cx']) - float(h_2['cx'])) <= 0.65 * sp_2
                and abs(float(o['place']) - lo_pl) <= 0.60
                for o in heads
            )
            if has_hi or has_lo:
                _new_heads_2nd.append(h_2)
                continue
            ix0 = max(0, int(round(h_2['x0'])))
            ix1 = min(_bw_2nd, int(round(h_2['x1'])) + 1)
            iy0 = max(0, int(round(h_2['y0'])))
            iy1 = min(_bh_2nd, int(round(h_2['y1'])) + 1)
            iym = (iy0 + iy1) // 2
            sx_2 = int(round(float(stems_2[0]['x'])))
            st_rad = max(2, int(round(0.14 * sp_2)))
            col_mask = [x for x in range(ix0, ix1) if abs(x - sx_2) > st_rad]
            if len(col_mask) < 4 or iym <= iy0 + 2 or iy1 <= iym + 2:
                _new_heads_2nd.append(h_2)
                continue
            top_dens = float(_bare_2nd[iy0:iym, col_mask].mean())
            bot_dens = float(_bare_2nd[iym:iy1, col_mask].mean())
            if top_dens < 0.45 or bot_dens < 0.45:
                _new_heads_2nd.append(h_2)
                continue
            row2_2 = float(staves[st_2]['rows'][2])
            split_pair = []
            for tpl in (hi_pl, lo_pl):
                nh = dict(h_2)
                nh['stems'] = [dict(s) for s in stems_2]
                if h_2.get('tails'):
                    nh['tails'] = dict(h_2['tails'])
                tcy = row2_2 - 0.5 * sp_2 * tpl
                nh['place'] = tpl
                nh['cy'] = tcy
                nh['y0'] = max(iy0, int(round(tcy - 0.52 * _hh_2nd))) if tpl == lo_pl else iy0
                nh['y1'] = min(iy1 - 1, int(round(tcy + 0.52 * _hh_2nd))) if tpl == hi_pl else iy1 - 1
                nh['from_2nd_split'] = True
                nh.pop('symnet', None)
                split_pair.append(nh)
            if sym_w is not None:
                _sp_probs = classify.classify_points(
                    layers, [(st_2, float(sh['cx']), float(sh['cy'])) for sh in split_pair], sym_w
                )
                for sh, spr in zip(split_pair, _sp_probs):
                    sh['symnet'] = spr
            _new_heads_2nd.extend(split_pair)
        heads = _new_heads_2nd

    # Milestone H6: Local pure-NumPy multi-task NoteNet refinement (kind, dpitch, dot, flags, acc).
    # Runs once per page in a single vectorized batch; cleanly disabled when HEADNET=off or NOTENET=off.
    nn_w = _notenet_mod.load_weights() if neural_on else None
    if nn_w is not None and heads:
        nn_probs = _notenet_mod.predict(layers, heads, weights=nn_w)
        if nn_probs is not None:
            # Two-stage accidental verification & false-accidental veto:
            # (1) Confirm NoteNet v3 accidental proposals with SymNet-Hand left of the notehead so synthetic
            #     accidental priors never fire on clean stems/barlines.
            # (2) Veto classical false-positive accidentals (e.g. left vertical bar '|' of a reciting breve
            #     '|•|' mistaken for a sharp '#') when BOTH NoteNet (p_none >= 0.94) and SymNet-Hand agree.
            _acc_ver_map: dict[int, bool] = {}
            _acc_veto_set: set[int] = set()
            _acc_flip_map: dict[int, int] = {}
            _acc_w = hand_w or sym_w
            if _acc_w is not None:
                _acc_cands: list[tuple[int, int, int, float, float, float, float, float]] = []
                _veto_cands: list[tuple[int, int, float, float, float]] = []
                for hi_ac, h_ac in enumerate(heads):
                    pac_i = nn_probs['acc'][hi_ac]
                    st_ac = int(h_ac['staff'])
                    sp_ac = float(staves[st_ac].get('space') or space)
                    if h_ac.get('sign') is None:
                        bac = int(pac_i.argmax())
                        p_bac = float(pac_i[bac])
                        p_non = float(pac_i[0])
                        min_acc_p = 0.95 if crisp_engraved_page else 0.88
                        max_non_p = 0.025 if crisp_engraved_page else 0.10
                        hd_match_cand = (
                            not crisp_engraved_page and bac in (1, 2, 3) and (
                                (p_bac >= 0.65 and p_non <= 0.25
                                 and any(
                                     int(ad['staff']) == st_ac and int(ad['ch']) == bac + 5 and float(ad['prob']) >= 0.42
                                     and 0.40 * sp_ac <= float(h_ac['cx']) - float(ad['cx']) <= 2.85 * sp_ac
                                     and abs(float(ad['cy']) - float(h_ac['cy'])) <= 0.95 * sp_ac
                                     for ad in hd_acc_dets
                                 ))
                                or (p_bac >= 0.84 and p_non <= 0.14
                                    and any(
                                        int(ad['staff']) == st_ac and float(ad['prob']) >= 0.55
                                        and 0.40 * sp_ac <= float(h_ac['cx']) - float(ad['cx']) <= 2.85 * sp_ac
                                        and abs(float(ad['cy']) - float(h_ac['cy'])) <= 1.15 * sp_ac
                                        for ad in hd_acc_dets
                                    ))
                            )
                        )
                        if bac in (1, 2, 3) and (
                            (p_bac >= min_acc_p and p_non <= max_non_p)
                            or (not crisp_engraved_page and p_bac >= 0.94 and p_non <= 0.03)
                            or hd_match_cand
                        ):
                            if float(h_ac['cx']) > ends[st_ac] + 0.55 * sp_ac:
                                _acc_cands.append((hi_ac, bac, st_ac, float(h_ac['cx']), float(h_ac['cy']), sp_ac, p_bac, p_non))
                    elif (
                        (float(pac_i[0]) >= 0.94 and float(pac_i[1:].max()) <= 0.03)
                        or (
                            not crisp_engraved_page
                            and float(pac_i[0]) >= 0.88
                            and float(pac_i[{1: 1, -1: 2, 0: 3}.get(h_ac.get('sign'), 1)]) <= 0.05
                        )
                    ):
                        _want_hd_ch = {1: 6, -1: 7, 0: 8}.get(h_ac.get('sign'))
                        _cur_nn_v = {1: 1, -1: 2, 0: 3}.get(h_ac.get('sign'), 1)
                        _nn_ultra_noacc = (
                            not crisp_engraved_page
                            and float(pac_i[0]) >= 0.985 and float(pac_i[_cur_nn_v]) <= 0.006
                        )
                        if _nn_ultra_noacc or not (_want_hd_ch is not None and any(
                            int(ad['staff']) == st_ac and int(ad['ch']) == _want_hd_ch and float(ad['prob']) >= 0.55
                            and 0.35 * sp_ac <= float(h_ac['cx']) - float(ad['cx']) <= 2.75 * sp_ac
                            and abs(float(ad['cy']) - float(h_ac['cy'])) <= 0.90 * sp_ac
                            for ad in hd_acc_dets
                        )):
                            _veto_cands.append((hi_ac, st_ac, float(h_ac['cx']), float(h_ac['cy']), sp_ac))
                    elif not crisp_engraved_page:
                        _cur_cls = {1: 1, -1: 2, 0: 3}.get(h_ac.get('sign'))
                        _best_cls = int(pac_i.argmax())
                        if _cur_cls is not None and _best_cls in (1, 2, 3) and _best_cls != _cur_cls:
                            _p_best = float(pac_i[_best_cls])
                            _p_cur = float(pac_i[_cur_cls])
                            _p_non = float(pac_i[0])
                            _hd_conf = any(
                                int(ad['staff']) == st_ac and int(ad['ch']) == _best_cls + 5 and float(ad['prob']) >= 0.45
                                and 0.35 * sp_ac <= float(h_ac['cx']) - float(ad['cx']) <= 2.85 * sp_ac
                                and abs(float(ad['cy']) - float(h_ac['cy'])) <= 0.95 * sp_ac
                                for ad in hd_acc_dets
                            )
                            if (_p_best >= 0.92 and _p_cur <= 0.04 and _p_non <= 0.04) or (_hd_conf and _p_best >= 0.70 and _p_cur <= 0.15):
                                _acc_flip_map[hi_ac] = {1: 1, 2: -1, 3: 0}[_best_cls]
                if _acc_cands:
                    _acc_offs = (0.95, 1.45, 1.95, 2.45)
                    _acc_pts: list[tuple[int, float, float]] = []
                    for _, _, st_ac, cx_ac, cy_ac, sp_ac, _, _ in _acc_cands:
                        for off_a in _acc_offs:
                            _acc_pts.append((st_ac, cx_ac - off_a * sp_ac, cy_ac))
                    _acc_prs_h = classify.classify_points(layers, _acc_pts, hand_w) if hand_w is not None else None
                    _acc_prs_s = classify.classify_points(layers, _acc_pts, sym_w) if sym_w is not None else None
                    bare_ac = layers['bare'] > 0
                    bh_ac, bw_ac = bare_ac.shape
                    # Build corroborated barline list per staff on multi-staff systems so a tall flat/sharp stem
                    # temporarily mis-detected as a single-staff barline (later dropped at line 4325) never blocks
                    # verification of its own accidental.
                    _sys_to_staves: dict[int, list[int]] = {}
                    for _si_l, _st_l in enumerate(staves):
                        _sys_to_staves.setdefault(int(_st_l['system']), []).append(_si_l)
                    _ver_bars_ac: dict[int, list[float]] = {}
                    for _si_b, _bxs in bars.items():
                        _peers = [p for p in _sys_to_staves.get(int(staves[_si_b]['system']), [_si_b]) if p != _si_b]
                        if not _peers:
                            _ver_bars_ac[_si_b] = list(_bxs)
                        else:
                            _sp_b = float(staves[_si_b].get('space') or space)
                            _ver_bars_ac[_si_b] = [
                                bx for bx in _bxs
                                if any(abs(bx - pbx) <= 1.0 * _sp_b for p in _peers for pbx in bars.get(p, ()))
                            ]
                    _nn_is_fp = [
                        (float(nn_probs['kind'][_ji][3]) >= 0.50
                         or (bool(heads[_ji].get('from_handdet')) and float(nn_probs['kind'][_ji][3]) >= 0.30))
                        for _ji in range(len(heads))
                    ]
                    for idx_c, (hi_ac, bac, st_ac, cx_ac, cy_ac, sp_ac, p_bac, p_non) in enumerate(_acc_cands):
                        cls_sym = {1: 9, 2: 10, 3: 11}[bac]
                        want_sign = {1: 1, 2: -1, 3: 0}[bac]
                        st_bars_a = bars.get(st_ac, ()) if crisp_engraved_page else _ver_bars_ac.get(st_ac, ())
                        h_cur_a = heads[hi_ac]
                        # Never steal an accidental already owned by a displaced 2nd-interval chord mate to our left,
                        # or (on crisp engraved pages) by a same-column chord partner within 2.5 steps!
                        if any(
                            o_a is not h_cur_a and not _nn_is_fp[oi_a] and o_a['staff'] == st_ac and o_a.get('sign') == want_sign
                            and (
                                (0.35 * sp_ac <= cx_ac - float(o_a['cx']) <= 1.65 * sp_ac
                                 and abs(float(o_a['place']) - float(h_cur_a['place'])) <= 1.55)
                                or (crisp_engraved_page
                                    and abs(cx_ac - float(o_a['cx'])) <= 0.60 * sp_ac
                                    and abs(float(o_a['place']) - float(h_cur_a['place'])) <= 2.5)
                            )
                            for oi_a, o_a in enumerate(heads)
                        ):
                            _acc_ver_map[hi_ac] = False
                            continue
                        if (not crisp_engraved_page and hd_acc_dets
                                and not any(
                                    int(ad['staff']) == st_ac and int(ad['ch']) == bac + 5 and float(ad['prob']) >= 0.45
                                    and 0.35 * sp_ac <= cx_ac - float(ad['cx']) <= 2.85 * sp_ac
                                    and abs(float(ad['cy']) - cy_ac) <= 0.85 * sp_ac
                                    for ad in hd_acc_dets
                                )
                                and any(
                                    int(ad['staff']) == st_ac and int(ad['ch']) == bac + 5 and float(ad['prob']) >= 0.70
                                    and 0.35 * sp_ac <= cx_ac - float(ad['cx']) <= 2.85 * sp_ac
                                    and abs(float(ad['cy']) - cy_ac) >= 0.95 * sp_ac
                                    and any(
                                        o_a is not h_cur_a and not _nn_is_fp[oi_a] and o_a['staff'] == st_ac
                                        and abs(float(o_a['cx']) - cx_ac) <= 0.60 * sp_ac
                                        and abs(float(ad['cy']) - float(o_a['cy'])) <= 0.45 * sp_ac
                                        for oi_a, o_a in enumerate(heads)
                                    )
                                    for ad in hd_acc_dets
                                )):
                            _acc_ver_map[hi_ac] = False
                            continue
                        ok_ac = False
                        need_cls = 0.85 if crisp_engraved_page else (0.30 if p_bac >= 0.94 else 0.55)
                        need_all = 0.90 if crisp_engraved_page else (0.45 if p_bac >= 0.94 else 0.70)
                        prs_pool = (_acc_prs_s,) if crisp_engraved_page else (_acc_prs_h, _acc_prs_s)
                        if not crisp_engraved_page and hd_acc_dets and p_bac >= 0.65 and p_non <= 0.25:
                            for ad in hd_acc_dets:
                                if int(ad['staff']) != st_ac or int(ad['ch']) != bac + 5 or float(ad['prob']) < 0.42:
                                    continue
                                adx, ady = float(ad['cx']), float(ad['cy'])
                                if not (0.40 * sp_ac <= cx_ac - adx <= 2.85 * sp_ac and abs(ady - cy_ac) <= 0.95 * sp_ac):
                                    continue
                                if adx <= ends[st_ac] + 0.15 * sp_ac:
                                    continue
                                if any(adx - 0.10 * sp_ac <= bx <= cx_ac for bx in st_bars_a):
                                    continue
                                if any(
                                    o_a is not h_cur_a and not _nn_is_fp[oi_a] and o_a['staff'] == st_ac
                                    and adx - 0.15 * sp_ac <= float(o_a['cx']) <= cx_ac - 0.45 * sp_ac
                                    and abs(float(o_a['cy']) - cy_ac) <= 1.15 * sp_ac
                                    for oi_a, o_a in enumerate(heads)
                                ):
                                    continue
                                ok_ac = True
                                break
                        for k_off, off_a in enumerate(_acc_offs):
                            px_a = cx_ac - off_a * sp_ac
                            # Do not probe across a barline or across an intervening real notehead!
                            if any(px_a - 0.10 * sp_ac <= bx <= cx_ac for bx in st_bars_a):
                                continue
                            if any(
                                o_a is not h_cur_a and not _nn_is_fp[oi_a] and o_a['staff'] == st_ac
                                and px_a - 0.15 * sp_ac <= float(o_a['cx']) <= cx_ac - 0.45 * sp_ac
                                and abs(float(o_a['cy']) - cy_ac) <= 1.15 * sp_ac
                                for oi_a, o_a in enumerate(heads)
                            ):
                                continue
                            gi = idx_c * len(_acc_offs) + k_off
                            for prs_arr in prs_pool:
                                if prs_arr is None:
                                    continue
                                pr_a = prs_arr[gi]
                                p_hd = float(pr_a[0] + pr_a[1] + pr_a[2] + pr_a[3])
                                p_ac_all = float(pr_a[9] + pr_a[10] + pr_a[11])
                                if p_hd <= 0.25 and (float(pr_a[cls_sym]) >= need_cls or (p_bac >= 0.94 and p_ac_all >= need_all)):
                                    ok_ac = True
                                    break
                            if ok_ac:
                                break
                        # On handwritten pages (or crisp pages when the NoteNet+NoteNet-XL ensemble is >=99.5% unanimous),
                        # trust ultra-confident NoteNet accidentals when genuine non-head, non-barline bare ink sits left
                        # of the notehead (handles ledger-line sharps/flats and squeezed naturals touching a prior stem).
                        if not ok_ac and (
                            (not crisp_engraved_page and p_bac >= 0.965 and p_non <= 0.018)
                            or (crisp_engraved_page and p_bac >= 0.995 and p_non <= 0.003)
                        ):
                            ax0 = max(0, int(round(cx_ac - 2.65 * sp_ac)))
                            ax1 = min(bw_ac, int(round(cx_ac - (0.48 if crisp_engraved_page else 0.55) * sp_ac)))
                            ay0 = max(0, int(round(cy_ac - 1.00 * sp_ac)))
                            ay1 = min(bh_ac, int(round(cy_ac + 1.00 * sp_ac)))
                            if ax1 > ax0 + 3 and ay1 > ay0 + 3:
                                # Exclude barlines and neighboring real notehead boxes from left bare-ink check.
                                left_bar = [bx for bx in st_bars_a if ax0 <= bx <= ax1]
                                if left_bar:
                                    ax0 = max(ax0, int(round(max(left_bar) + 0.22 * sp_ac)))
                                if ax1 > ax0 + 2:
                                    win_a = bare_ac[ay0:ay1, ax0:ax1].copy()
                                    for oi_a, o_a in enumerate(heads):
                                        if o_a['staff'] != st_ac or o_a is heads[hi_ac] or _nn_is_fp[oi_a]:
                                            continue
                                        ox0 = max(0, int(o_a['x0']) - ax0)
                                        ox1 = min(win_a.shape[1], int(o_a['x1']) - ax0 + 1)
                                        oy0 = max(0, int(o_a['y0']) - ay0)
                                        oy1 = min(win_a.shape[0], int(o_a['y1']) - ay0 + 1)
                                        if ox1 > ox0 and oy1 > oy0:
                                            win_a[oy0:oy1, ox0:ox1] = False
                                    min_acc_px = max(6, int(round((0.06 if (not crisp_engraved_page and p_bac >= 0.992 and p_non <= 0.004) else (0.09 if crisp_engraved_page else 0.14)) * sp_ac * sp_ac)))
                                    if int(win_a.sum()) >= min_acc_px:
                                        ok_ac = True
                        _acc_ver_map[hi_ac] = ok_ac
                if _veto_cands:
                    _v_pts: list[tuple[int, float, float]] = []
                    for _, st_ac, cx_ac, cy_ac, sp_ac in _veto_cands:
                        _v_pts.append((st_ac, cx_ac - 1.15 * sp_ac, cy_ac))
                        _v_pts.append((st_ac, cx_ac - 1.75 * sp_ac, cy_ac))
                        _v_pts.append((st_ac, cx_ac - 2.15 * sp_ac, cy_ac))
                    _v_prs = classify.classify_points(layers, _v_pts, _acc_w)
                    for idx_v, (hi_ac, _, _, _, _) in enumerate(_veto_cands):
                        pr1 = _v_prs[3 * idx_v]
                        pr2 = _v_prs[3 * idx_v + 1]
                        pr3 = _v_prs[3 * idx_v + 2]
                        p_ac1 = float(pr1[9] + pr1[10] + pr1[11])
                        p_ac2 = float(pr2[9] + pr2[10] + pr2[11])
                        p_ac3 = float(pr3[9] + pr3[10] + pr3[11])
                        if p_ac1 <= 0.15 and p_ac2 <= 0.15 and p_ac3 <= 0.18:
                            _acc_veto_set.add(hi_ac)
                        elif not crisp_engraved_page:
                            cur_sym = {1: 9, -1: 10, 0: 11}.get(heads[hi_ac].get('sign'))
                            cur_max = max(float(pr1[cur_sym]), float(pr2[cur_sym]), float(pr3[cur_sym])) if cur_sym is not None else 1.0
                            if cur_sym is not None and cur_max <= 0.06:
                                best_alt_s, best_alt_p = None, 0.0
                                for alt_sym, alt_sign in ((9, 1), (10, -1), (11, 0)):
                                    if alt_sym != cur_sym:
                                        ap = max(float(pr1[alt_sym]), float(pr2[alt_sym]), float(pr3[alt_sym]))
                                        if ap > best_alt_p:
                                            best_alt_s, best_alt_p = alt_sign, ap
                                if best_alt_s is not None and best_alt_p >= (0.45 if cur_max <= 0.05 else 0.80):
                                    _acc_flip_map[hi_ac] = best_alt_s
                                else:
                                    _pac_v = nn_probs['acc'][hi_ac]
                                    _cur_nn_c = {1: 1, -1: 2, 0: 3}.get(heads[hi_ac].get('sign'), 1)
                                    if (cur_max <= 0.04 and best_alt_p <= 0.35
                                            and float(_pac_v[0]) >= 0.92 and float(_pac_v[_cur_nn_c]) <= 0.03):
                                        _acc_veto_set.add(hi_ac)
                            elif cur_sym in (9, 10):
                                _pac_v = nn_probs['acc'][hi_ac]
                                _cur_nn_c = 1 if cur_sym == 9 else 2
                                _near_cur = max(float(pr1[cur_sym]), float(pr2[cur_sym]))
                                _near_nat = max(float(pr1[11]), float(pr2[11]))
                                if (float(_pac_v[0]) >= 0.97 and float(_pac_v[_cur_nn_c]) <= 0.015
                                        and _near_cur <= 0.25 and _near_nat >= max(0.30, _near_cur + 0.10)):
                                    _acc_flip_map[hi_ac] = 0
                                elif (float(_pac_v[0]) >= 0.985 and float(_pac_v[_cur_nn_c]) <= 0.006
                                      and cur_max <= 0.35):
                                    if _near_nat >= max(0.45, _near_cur + 0.15):
                                        _acc_flip_map[hi_ac] = 0
                                    else:
                                        _acc_veto_set.add(hi_ac)
                                elif float(_pac_v[0]) >= 0.980 and float(_pac_v[_cur_nn_c]) <= 0.010:
                                    _hv_cur = heads[hi_ac]
                                    _sp_v = float(staves[int(_hv_cur['staff'])].get('space') or space)
                                    _cur_sign_v = {9: 1, 10: -1, 11: 0}[cur_sym]
                                    _want_hd_v = _cur_nn_c + 5
                                    _n_hd_v = sum(
                                        1 for ad in (hd_acc_dets or ())
                                        if int(ad['staff']) == int(_hv_cur['staff'])
                                        and int(ad['ch']) == _want_hd_v and float(ad['prob']) >= 0.45
                                        and 0.35 * _sp_v <= float(_hv_cur['cx']) - float(ad['cx']) <= 2.85 * _sp_v
                                        and abs(float(ad['cy']) - float(_hv_cur['cy'])) <= 2.2 * _sp_v
                                    )
                                    if _n_hd_v < 2 and any(
                                        o_v is not _hv_cur and int(o_v['staff']) == int(_hv_cur['staff'])
                                        and abs(float(o_v['cx']) - float(_hv_cur['cx'])) <= 0.60 * _sp_v
                                        and 1.2 <= abs(float(o_v['place']) - float(_hv_cur['place'])) <= 3.5
                                        and float(nn_probs['acc'][oi_v][_cur_nn_c]) >= 0.95
                                        and (o_v.get('sign') == _cur_sign_v
                                             or (_acc_ver_map.get(oi_v) and int(nn_probs['acc'][oi_v].argmax()) == _cur_nn_c))
                                        for oi_v, o_v in enumerate(heads)
                                    ):
                                        _acc_veto_set.add(hi_ac)

            nn_kept = []
            _nn_rejected: set[int] = set()
            _nn_single_staff = (max((int(st.get('number', 0)) for st in staves), default=0) == 0)
            for hi_nn, head in enumerate(heads):
                pk = nn_probs['kind'][hi_nn]
                pdp = nn_probs['dpitch'][hi_nn]
                pdt = nn_probs['dot'][hi_nn]
                pfl = nn_probs['flags'][hi_nn]
                pac = nn_probs['acc'][hi_nn]
                head['notenet'] = {'kind': pk, 'dpitch': pdp, 'dot': pdt, 'flags': pfl, 'acc': pac}
                head['crisp_page'] = bool(crisp_engraved_page)
                head['printed_photocopy'] = bool(_printed_photocopy_page)
                h_sym = head.get('symnet')
                sym_head_p = float(h_sym[0] + h_sym[1] + h_sym[2] + h_sym[3]) if h_sym is not None else 0.0
                # 1. Reject unmistakable false positives (two-stage ensemble verification for HandDetNet proposals;
                # never drop classical heads already confirmed by SymNet >= 0.85, nor <o> diamond drone cues on
                # 1-staff chant pages which diamond_breves() converts cleanly into the Ison part downstream).
                is_diam_cue = (_nn_single_staff and bool(head.get('hollow')) and is_diamond_breve(layers, head))
                is_bare_br = (_nn_single_staff and bool(head.get('hollow')) and is_bare_breve(layers, head))
                if head.get('from_handdet') and not head.get('_unanimous_ch2'):
                    if (
                        float(pk[3]) >= 0.30
                        or (float(pk[:3].max()) < 0.65 and float(pk[3]) >= 0.12)
                        or (not crisp_engraved_page
                            and float(head.get('handdet_prob', 1.0)) < 0.50
                            and float(pk[3]) >= 0.15 and float(pk[:3].max()) < 0.85)
                    ):
                        if is_diam_cue:
                            head['_nn_fp_diam_defer'] = True
                        else:
                            _nn_rejected.add(hi_nn)
                            continue
                    if crisp_engraved_page:
                        hd_p_c = float(head.get('handdet_prob', 0.0))
                        if not ((hd_p_c >= 0.85 and float(pk[:3].max()) >= 0.90)
                                or _music.aligned_whole(head, heads, staves, bars)
                                or (float(pk[0]) >= 0.90 and _ledger_mod.flat_quarter(layers, head, heads))):
                            _nn_rejected.add(hi_nn)
                            continue
                    if not head['hollow'] and float(pk[2]) >= 0.85 and float(pk[0]) <= 0.08:
                        head['hollow'] = True
                        head['stems'] = []
                        head['tails'] = {}
                        head['net_flip'] = True
                    elif not head['hollow'] and float(pk[1]) >= 0.85 and float(pk[0]) <= 0.10:
                        head['hollow'] = True
                        head['tails'] = {}
                        head['net_flip'] = True
                    elif (head['hollow'] and head['stems'] and float(pk[0]) >= 0.85 and float(pk[1]) <= 0.10 and float(pk[2]) <= 0.08
                          and not (head.get('_sym_hollow') and float(layers['bare'][max(0, int(head['y0'])):int(head['y1']) + 1,
                                                                      max(0, int(head['x0'])):int(head['x1']) + 1].mean()) < 0.82)):
                        head['hollow'] = False
                        head['net_flip'] = True
                    elif (head['hollow'] and not head['stems'] and float(pk[0]) >= 0.88 and float(pk[1]) <= 0.08 and float(pk[2]) <= 0.06
                          and not (head.get('_sym_hollow') and float(layers['bare'][max(0, int(head['y0'])):int(head['y1']) + 1,
                                                                      max(0, int(head['x0'])):int(head['x1']) + 1].mean()) < 0.82)):
                        head['hollow'] = False
                        d_v = 'up' if float(head['place']) < 0 else 'down'
                        sp_v = float(staves[head['staff']].get('space') or space)
                        sx_v = int(round(head['x1'] if d_v == 'up' else head['x0']))
                        ey_v = int(round(float(head['cy']) - 2.2 * sp_v if d_v == 'up' else float(head['cy']) + 2.2 * sp_v))
                        head['stems'] = [{'direction': d_v, 'x': sx_v, 'end': ey_v,
                                          'length': 2.2 * sp_v, 'lost': True, 'handdet_stem': True}]
                        head['net_flip'] = True
                    elif head['hollow'] and head['stems'] and all(s.get('lost') for s in head['stems']) \
                            and float(pk[2]) >= 0.88 and float(pk[1]) <= 0.08:
                        head['stems'] = []
                        head['net_flip'] = True
                elif ((not crisp_engraved_page and (
                        (float(pk[3]) >= 0.95 and float(pk[:3].max()) <= 0.030)
                        or (abs(float(head['place'])) >= 5.5 and float(pk[3]) >= 0.88 and float(pk[:3].max()) <= 0.080)
                        or (head['hollow'] and float(head['place']) >= 5.8 and not head.get('ledgers') and float(pk[3]) >= 0.25
                            and any(o is not head and o['staff'] == head['staff']
                                    and abs(float(o['cx']) - float(head['cx'])) <= 1.50 * space
                                    and abs(float(o['place'])) <= 4.0 for o in heads))
                        or (head['hollow'] and float(head['place']) >= 5.7 and not head.get('ledgers')
                            and len(head.get('stems') or ()) == 1
                            and float(head['stems'][0].get('length', 99.0)) <= 1.85 * space
                            and (head['stems'][0]['direction'] == 'up'
                                 or any(o is not head and o['staff'] == head['staff']
                                        and abs(float(o['cx']) - float(head['cx'])) <= 1.50 * space
                                        and float(o['place']) <= 4.0 for o in heads)))
                        or (float(pk[3]) >= 0.90 and float(pk[:3].max()) <= 0.060 and sym_head_p < 0.97)
                        or (float(pk[3]) >= 0.85 and float(pk[:3].max()) <= 0.100 and sym_head_p < 0.80)
                        or (head['hollow'] and float(pk[3]) >= 0.93 and float(pk[:3].max()) <= 0.060
                            and not (float(head.get('hd_whole_prob', 0.0)) >= 0.70 and sym_head_p >= 0.97)
                            and any(
                                o is not head and o['staff'] == head['staff'] and o.get('hollow')
                                and abs(float(o['cx']) - float(head['cx'])) <= 0.40 * space
                                and abs(float(o['place']) - float(head['place'])) <= 1.25
                                and float(nn_probs['kind'][oi][3]) < 0.15
                                for oi, o in enumerate(heads)
                            ))
                        or (head['hollow'] and float(pk[3]) >= 0.85 and float(pk[:3].max()) <= 0.120
                            and len(head.get('stems') or ()) == 1
                            and (any(abs(float(head['stems'][0]['x']) - sbx) <= 0.35 * space
                                     for sbx in _sys_bar_sk.get(head['staff'], ()))
                                 or any(abs(float(head['stems'][0]['x']) - float(sbx)) <= 0.35 * space
                                        for sbx in bars.get(head['staff'], ()))
                                 or abs(float(head['stems'][0]['x']) - float(staves[head['staff']]['x1'])) <= 0.35 * space))))
                        or (float(pk[3]) >= 0.97 and float(pk[:3].max()) <= 0.020)
                        or (float(pk[3]) >= 0.93 and float(pk[:3].max()) <= 0.040 and sym_head_p < 0.85)):
                    if is_diam_cue:
                        head['_nn_fp_diam_defer'] = True
                    elif not head.get('from_sandwiched_whole') and not head.get('_unanimous_ch2'):
                        _nn_rejected.add(hi_nn)
                        continue
                # Reject tight slur-arc lens hollow false positives sandwiched between two nearby stemmed heads
                # where NoteNet predicts false_positive >= 0.60 with negligible hollow/whole probability <= 0.06.
                if (not crisp_engraved_page and head['hollow'] and not is_diam_cue and not is_bare_br
                        and not head.get('from_sandwiched_whole') and not head.get('_unanimous_ch2')
                        and float(pk[3]) >= 0.60 and float(pk[1] + pk[2]) <= 0.06):
                    _sp_sl = float(staves[head['staff']].get('space') or space)
                    _cx_sl = float(head['cx'])
                    _ls_sl = [
                        float(o['cx']) for oi_s, o in enumerate(heads)
                        if o is not head and oi_s not in _nn_rejected and o['staff'] == head['staff']
                        and o.get('stems') and 0.55 * _sp_sl <= _cx_sl - float(o['cx']) <= 3.20 * _sp_sl
                    ]
                    _rs_sl = [
                        float(o['cx']) for oi_s, o in enumerate(heads)
                        if o is not head and oi_s not in _nn_rejected and o['staff'] == head['staff']
                        and o.get('stems') and 0.55 * _sp_sl <= float(o['cx']) - _cx_sl <= 3.20 * _sp_sl
                    ]
                    if _ls_sl and _rs_sl and (min(_rs_sl) - max(_ls_sl)) <= 5.00 * _sp_sl:
                        _nn_rejected.add(hi_nn)
                        continue
                # Reject barline-clinging hollow FP heads when sibling staves in the same system agree on a tilted
                # or faint barline at the exact linear x-position and vertical ink is >= 92% on this staff; recover barline.
                if (not crisp_engraved_page and head['hollow'] and not is_diam_cue
                        and not head.get('from_sandwiched_whole') and not head.get('_unanimous_ch2')
                        and len(head.get('stems') or ()) == 1
                        and float(pk[3]) >= 0.55 and float(pk[3]) > float(pk[:3].max()) + 0.20):
                    _si_br = int(head['staff'])
                    _st_br = staves[_si_br]
                    _sp_br = float(_st_br.get('space') or space)
                    _sx_br = float(head['stems'][0]['x'])
                    _sib_pts = []
                    for _sj_br, _stj_br in enumerate(staves):
                        if _sj_br == _si_br or _stj_br['system'] != _st_br['system']:
                            continue
                        _cands_j = list(bars.get(_sj_br, ())) + list(_sys_bar_sk.get(_sj_br, ()))
                        _near_j = [float(bx) for bx in _cands_j if abs(float(bx) - _sx_br) <= 1.20 * _sp_br]
                        if _near_j:
                            _sib_pts.append((float(_stj_br['rows'][2]), min(_near_j, key=lambda bx: abs(bx - _sx_br))))
                    _n_sys_br = sum(1 for _stj_br in staves if _stj_br['system'] == _st_br['system'])
                    _do_br = False
                    if len(_sib_pts) >= 2:
                        _ys_br = np.array([pt[0] for pt in _sib_pts], dtype=float)
                        _xs_br = np.array([pt[1] for pt in _sib_pts], dtype=float)
                        if float(_ys_br.max() - _ys_br.min()) > 1.0:
                            _slope_br, _inter_br = np.polyfit(_ys_br, _xs_br, 1)
                            _pred_bx = float(_slope_br * float(_st_br['rows'][2]) + _inter_br)
                        else:
                            _pred_bx = float(np.median(_xs_br))
                        _max_sib_res = max(
                            abs(float(_slope_br * py + _inter_br if _ys_br.max() - _ys_br.min() > 1.0 else _pred_bx) - px)
                            for py, px in _sib_pts
                        )
                        _do_br = (_max_sib_res <= 0.45 * _sp_br and abs(_pred_bx - _sx_br) <= 0.65 * _sp_br)
                    elif len(_sib_pts) == 1 and _n_sys_br <= 2 and float(pk[3]) >= 0.60 and float(pk[:3].max()) <= 0.30:
                        _pred_bx = float(_sib_pts[0][1])
                        _do_br = (abs(_pred_bx - _sx_br) <= 0.90 * _sp_br and abs(_pred_bx - float(head['cx'])) <= 1.20 * _sp_br)
                    if _do_br:
                        _ink_br = layers['ink']
                        _yt_br = max(0, int(round(_st_br['rows'][0])))
                        _yb_br = min(_ink_br.shape[0] - 1, int(round(_st_br['rows'][-1])))
                        _xl_br = max(1, int(round(min(_pred_bx, _sx_br) - 0.30 * _sp_br)))
                        _xr_br = min(_ink_br.shape[1] - 2, int(round(max(_pred_bx, _sx_br) + 0.35 * _sp_br)))
                        _best_bx_v = None
                        _best_cov_v = 0.0
                        for _bx_cand in range(_xl_br, _xr_br + 1):
                            _cov_v = float(_ink_br[_yt_br:_yb_br + 1, _bx_cand - 1:_bx_cand + 2].any(axis=1).mean())
                            if _cov_v > _best_cov_v:
                                _best_cov_v = _cov_v
                                _best_bx_v = _bx_cand
                        _min_cov_br = 0.92 if len(_sib_pts) >= 2 else 0.95
                        if _best_bx_v is not None and _best_cov_v >= _min_cov_br:
                            if all(abs(float(bx) - float(_best_bx_v)) > 0.60 * _sp_br for bx in bars.get(_si_br, ())):
                                bars[_si_br] = sorted(list(bars.get(_si_br, ())) + [float(_best_bx_v)])
                            _nn_rejected.add(hi_nn)
                            continue
                # Reject sandwiched empty ledger-line / outer-line horizontal bars positioned between two hollow chord heads.
                if (not crisp_engraved_page and head['hollow']
                        and float(head.get('hole', 0.0) or 0.0) <= 0.02
                        and abs(float(head['place'])) >= 3.5 and round(abs(float(head['place']))) % 2 == 0
                        and (not head.get('stems')
                             or all(float(s['x']) <= float(head['x0']) + 2.5 or float(s['x']) >= float(head['x1']) - 2.5
                                    for s in head['stems']))):
                    _sp_ld = float(staves[head['staff']].get('space') or space)
                    _bw_ld = float(head['x1'] - head['x0'] + 1)
                    _bh_ld = float(head['y1'] - head['y0'] + 1)
                    if _bh_ld <= 0.42 * _sp_ld and _bw_ld >= 2.25 * _bh_ld:
                        _pl_ld = float(head['place'])
                        _has_up_ld = any(
                            o is not head and oi_l not in _nn_rejected and o['staff'] == head['staff']
                            and o.get('hollow') and (o['y1'] - o['y0'] + 1) >= 0.65 * _sp_ld
                            and abs(float(o['cx']) - float(head['cx'])) <= 0.50 * _sp_ld
                            and 1.30 <= float(o['place']) - _pl_ld <= 2.70
                            for oi_l, o in enumerate(heads)
                        )
                        _has_dn_ld = any(
                            o is not head and oi_l not in _nn_rejected and o['staff'] == head['staff']
                            and o.get('hollow') and (o['y1'] - o['y0'] + 1) >= 0.65 * _sp_ld
                            and abs(float(o['cx']) - float(head['cx'])) <= 0.50 * _sp_ld
                            and 1.30 <= _pl_ld - float(o['place']) <= 2.70
                            for oi_l, o in enumerate(heads)
                        )
                        if _has_up_ld and _has_dn_ld:
                            _nn_rejected.add(hi_nn)
                            continue
                # Reject opening common/cut time signature fragments picked up by orphan_symnet on staves where
                # starts missed the opening time sig (e.g. 'C' touching the first note's stem), when a peer
                # staff detects an opening time sig at the exact horizontal span and SymNet/NoteNet violently clash.
                if (not crisp_engraved_page and head.get('hollow') and not times.get(head['staff'])
                        and len(head.get('stems') or ()) == 1 and head['stems'][0].get('orphan_symnet')
                        and h_sym is not None and float(h_sym[1]) >= 0.90 and float(pk[0]) >= 0.95):
                    _sp_ot = float(staves[head['staff']].get('space') or space)
                    if float(head['cx']) <= float(ends[head['staff']]) + 3.0 * _sp_ot and any(
                        float(t_o['x0']) - 0.35 * _sp_ot <= float(head['cx']) <= float(t_o['x1']) + 0.35 * _sp_ot
                        for j_ot, ts_ot in times.items() if j_ot != head['staff'] for t_o in ts_ot
                    ):
                        _nn_rejected.add(hi_nn)
                        continue
                # Reject wide open slur-cup artifacts flagged hollow with a distant borrowed stem and low SymNet head prob.
                if (_printed_photocopy_page and head['hollow'] and not is_diam_cue and not is_bare_br
                        and sym_head_p < 0.50
                        and float(head['x1'] - head['x0'] + 1) >= 1.45 * float(staves[head['staff']].get('space') or space)
                        and len(head.get('stems') or ()) == 1
                        and abs(float(head['stems'][0]['x']) - float(head['cx'])) > 0.85 * float(staves[head['staff']].get('space') or space)):
                    _nn_rejected.add(hi_nn)
                    continue
                # Reject oversized hollow inter-stem cavities (e.g. white trapezoid enclosed by beamed stems + staff line)
                # that exceed any real whole-note bbox and are rejected as whole notes by both NoteNet and SymNet.
                if (not crisp_engraved_page and head['hollow'] and not head['stems']
                        and (float(head['x1']) - float(head['x0'])) >= 1.95 * space
                        and (float(head['y1']) - float(head['y0'])) >= 1.35 * space
                        and float(pk[2]) <= 0.35 and sym_head_p < 0.85
                        and (h_sym is None or float(h_sym[2]) <= 0.25)
                        and any(other is not head and other['staff'] == head['staff'] and other.get('stems')
                                and abs(float(other['cx']) - float(head['cx'])) <= 1.25 * space
                                for other in heads)):
                    _nn_rejected.add(hi_nn)
                    continue
                # 2. Filled <-> Hollow / Whole kind refinement (never override crisp engraved pages).
                has_t = any(head.get('tails', {}).values()) or bool(head.get('flag_ink'))
                _nn_far_filled_mismatch = False
                if head['hollow']:
                    _nn_far_filled_mismatch = (
                        not crisp_engraved_page
                        and not head.get('stems')
                        and h_sym is not None and float(h_sym[0]) <= 0.05 and float(h_sym[1] + h_sym[2]) >= 0.85
                        and float(pk[0]) >= 0.90
                        and abs(_notenet_mod.DPITCH_VALS[int(pdp.argmax())]) >= 2 and float(pdp.max()) >= 0.80
                        and any(
                            o is not head and o['staff'] == head['staff']
                            and abs(float(o['cx']) - float(head['cx'])) <= 0.65 * space
                            and abs(float(o['place']) - (float(head['place']) + _notenet_mod.DPITCH_VALS[int(pdp.argmax())])) <= 1.50
                            for o in heads
                        )
                    )
                    crisp_hollow = (h_sym is not None and float(h_sym[1]) >= 0.96
                                    and float(head.get('hole', 0.0) or 0.0) >= 0.05)
                    if head['stems']:
                        _unison_hol_keep = (
                            not crisp_engraved_page and not has_t and len(head['stems']) >= 2
                            and float(head.get('hole', 0.0) or 0.0) >= 0.22
                            and h_sym is not None and float(h_sym[1]) >= 0.85
                            and float(pfl[1]) < 0.25
                            and not (float(pk[0]) >= 0.990 and float(pk[1]) <= 0.005)
                            and not any(
                                o is not head and o['staff'] == head['staff']
                                and abs(float(o['cx']) - float(head['cx'])) <= 0.60 * space
                                for o in heads
                            )
                        )
                        if (not is_bare_br and not _unison_hol_keep
                                and not (head.get('_sym_hollow') and float(layers['bare'][max(0, int(head['y0'])):int(head['y1']) + 1,
                                                                            max(0, int(head['x0'])):int(head['x1']) + 1].mean()) < 0.82)
                                and (not _printed_photocopy_page or has_t or float(head.get('hole', 0.0) or 0.0) < 0.28)
                                and ((not crisp_engraved_page and (
                            (not crisp_hollow and float(pk[0]) >= 0.84 and float(pk[1]) <= 0.12 and float(pk[2]) <= 0.06)
                            or (not crisp_hollow and float(pk[0]) >= 0.95 and float(pk[1]) <= 0.03 and float(pk[2]) <= 0.02)
                            or (not crisp_hollow and (h_sym is None or float(h_sym[1]) < 0.80)
                                and float(head.get('hole', 0.0) or 0.0) <= 0.15
                                and head.get('core') is not None
                                and float(head['core'].get('light', 1.0)) == 0.0
                                and float(head['core'].get('pale', 1.0)) <= 0.05
                                and float(pk[0]) >= 0.78 and float(pk[1]) <= 0.04 and float(pk[2]) <= 0.04)
                            or (crisp_hollow and (
                                (float(pk[0]) >= 0.980 and float(pk[1]) <= 0.012 and float(pk[2]) <= 0.015)
                                or (float(pk[0]) >= 0.965 and float(pk[1]) <= 0.020 and float(pfl[1]) >= 0.90)
                            ))
                        )) or (float(pk[0]) >= 0.990 and float(pk[1]) <= 0.005 and float(pk[2]) <= 0.005))):
                            if (
                                not crisp_engraved_page
                                and not head.get('from_handdet')
                                and 'hd_max_head_prob' in head
                                and float(head['hd_max_head_prob']) < 0.15
                                and len(head['stems']) == 1
                                and float(pk[1]) + float(pk[2]) <= 0.12
                                and any(
                                    o is not head and o['staff'] == head['staff'] and not o.get('hollow')
                                    and abs(float(o['cx']) - float(head['cx'])) <= 1.15 * space
                                    and any(abs(float(os['x']) - float(head['stems'][0]['x'])) <= 0.25 * space
                                            for os in (o.get('stems') or ()))
                                    for o in heads
                                )
                            ):
                                continue
                            head['hollow'] = False
                            head['net_flip'] = True
                        elif not crisp_engraved_page and len(head['stems']) == 1:
                            _s0 = head['stems'][0]
                            _s0_down = (_s0['direction'] == 'down')
                            _same_stem_mates = [
                                other for other in heads
                                if other is not head and other['staff'] == head['staff']
                                and any(os['direction'] == _s0['direction']
                                        and abs(os['x'] - _s0['x']) <= 0.35 * space
                                        for os in other['stems'])
                            ]
                            _far_end_of_mates = (
                                bool(_same_stem_mates)
                                and all((float(o['cy']) > float(head['cy'])) if _s0_down
                                        else (float(o['cy']) < float(head['cy']))
                                        for o in _same_stem_mates)
                            )
                            _solid_mate_closer = (
                                _far_end_of_mates
                                and any(not o['hollow'] for o in _same_stem_mates)
                            )
                            _stub_whole = (
                                float(_s0.get('length', 99.0)) < 0.80 * space
                                and float(pk[2]) >= 0.40 and float(pk[0]) <= 0.05
                            )
                            _hd_ledger_whole = False
                            _hdw_p = float(head.get('hd_whole_prob', 0.0) or 0.0)
                            if not has_t and _hdw_p >= 0.72:
                                _shared_hi = (
                                    not _s0_down and (
                                        (float(head['place']) <= -7.5 and _hdw_p >= 0.90 and any(
                                            o is not head and o['staff'] == head['staff']
                                            and float(o['place']) >= float(head['place']) + 3.0
                                            and any(abs(float(os['x']) - float(_s0['x'])) <= 0.45 * space for os in o['stems'])
                                            for o in heads
                                        ))
                                        or (any(
                                            o is not head and o['staff'] == head['staff'] and o.get('hollow')
                                            and float(o['place']) >= float(head['place']) + 1.5
                                            and abs(float(o['cx']) - float(head['cx'])) <= 0.65 * space
                                            and any(os['direction'] == 'up' and abs(float(os['x']) - float(_s0['x'])) <= 0.30 * space for os in o['stems'])
                                            for o in heads
                                        ) and any(
                                            m is not head and m['staff'] == head['staff']
                                            and float(m['cx']) > float(head['cx']) + 0.8 * space
                                            and not any(float(head['cx']) < bx < float(m['cx']) for bx in bars.get(head['staff'], ()))
                                            and any(ms['direction'] == 'up' for ms in (m.get('stems') or ()))
                                            for m in heads
                                        ))
                                    )
                                )
                                _down_in_words = (
                                    _s0_down and float(head['place']) <= -5.5 and _hdw_p >= 0.88
                                    and not (not head.get('dot') and float(pdt[1]) < 0.80 and float(pk[1]) >= 0.95 and float(pk[2]) <= 0.02) and (
                                        abs(float(_s0['x']) - float(head['cx'])) <= 0.22 * space
                                        or (bool(words) and any(
                                            wb['x0'] - 0.3 * space <= float(_s0['x']) <= wb['x1'] + 0.3 * space
                                            and wb['top'] <= float(_s0['end']) + 0.35 * space
                                            and wb['bottom'] >= float(head['y1']) - 0.25 * space
                                            for wb in words
                                        ))
                                    )
                                )
                                _hd_ledger_whole = _shared_hi or _down_in_words
                            if (
                                (not has_t and not head.get('dot')
                                 and float(pk[2]) >= 0.90 and float(pk[1]) <= 0.07 and float(pk[0]) <= 0.04
                                 and not _same_stem_mates)
                                or (float(pk[2]) >= 0.96 and float(pk[1]) <= 0.03 and float(pk[0]) <= 0.02)
                                or (not has_t and _far_end_of_mates
                                    and float(pk[2]) >= 0.76 and float(pk[1]) <= 0.22 and float(pk[0]) <= 0.05)
                                or (not has_t and _solid_mate_closer and float(pk[2]) >= 0.55 and float(pk[2]) > float(pk[1]))
                                or _stub_whole
                                or _hd_ledger_whole
                            ):
                                head['stems'] = []
                                head['tails'] = {}
                                head['net_flip'] = True
                                head['_no_detached_stem'] = True
                                head.pop('half_stemless', None)
                                head.pop('half_stemless_multi', None)
                                if (_stub_whole or _hd_ledger_whole) and any(
                                    o is not head and o['staff'] == head['staff']
                                    and (o.get('dot') or float(nn_probs['dot'][oi][1]) >= 0.90)
                                    and abs(float(o['cx']) - float(head['cx'])) <= (0.45 if _hd_ledger_whole else 0.35) * space
                                    and abs(float(o['place']) - float(head['place'])) <= (4.5 if _hd_ledger_whole else 2.6)
                                    for oi, o in enumerate(heads)
                                ):
                                    head['dot'] = False
                                    head['dot_sure'] = False
                                    head['_no_nn_dot'] = True
                    else:
                        if (not crisp_engraved_page and float(head.get('hole', 0.0) or 0.0) < 0.02
                                and h_sym is not None and float(h_sym[0]) >= 0.70 and float(h_sym[2]) <= 0.10
                                and any(
                                    o is not head and o['staff'] == head['staff'] and o.get('hollow')
                                    and abs(float(o['cx']) - float(head['cx'])) <= 1.25 * space
                                    for o in heads
                                )):
                            _nn_rejected.add(hi_nn)
                            continue
                        _wide_whole_under_half = (
                            not crisp_engraved_page and float(head['place']) <= -5.5
                            and not (float(pk[1]) >= 0.96 and float(pk[2]) <= 0.02)
                            and any(
                                o is not head and o['staff'] == head['staff'] and o.get('hollow')
                                and abs(float(o['cx']) - float(head['cx'])) <= 0.45 * space
                                and float(o['place']) >= float(head['place']) + 1.5
                                and any(os['direction'] == 'up' for os in (o.get('stems') or ()))
                                and (float(head['x1']) - float(head['x0'])) >= 1.15 * max(1.0, float(o['x1']) - float(o['x0']))
                                for o in heads
                            )
                        )
                        _sym_whole_sure = (
                            h_sym is not None and float(h_sym[2]) >= 0.96 and float(h_sym[1]) <= 0.02
                            and float(head.get('hole', 0.0) or 0.0) >= 0.20
                            and int(round(abs(float(head['place'])))) != 6
                        )
                        if (not crisp_engraved_page and not _wide_whole_under_half and not _sym_whole_sure
                                and float(pk[1]) >= 0.84 and float(pk[2]) <= 0.12 and float(pk[0]) <= 0.05):
                            head['half_stemless'] = True
                            head['net_flip'] = True
                        elif (not is_bare_br and not crisp_engraved_page
                                and not _nn_far_filled_mismatch
                                and not (head.get('_sym_hollow') and float(layers['bare'][max(0, int(head['y0'])):int(head['y1']) + 1,
                                                                            max(0, int(head['x0'])):int(head['x1']) + 1].mean()) < 0.82)
                                and (
                                not _printed_photocopy_page
                                or float(head.get('hole', 0.0) or 0.0) < 0.25
                                or (float(pk[0]) >= 0.98 and float(pk[1]) <= 0.01 and float(pk[2]) <= 0.01
                                    and float(layers['bare'][max(0, int(head['y0'])):int(head['y1']) + 1,
                                              max(0, int(head['x0'])):int(head['x1']) + 1].mean()) >= 0.65)
                        ) and float(pk[0]) >= 0.92 and float(pk[1]) <= 0.05 and float(pk[2]) <= 0.03):
                            if (
                                not crisp_engraved_page and not head.get('from_handdet')
                                and float(head.get('hd_max_head_prob') or 0.0) < 0.15
                                and h_sym is not None and float(h_sym[0]) <= 0.05 and hand_w is not None
                            ):
                                _hp_sl = classify.classify_points(
                                    layers, [(int(head['staff']), float(head['cx']), float(head['cy']))], hand_w
                                )[0]
                                if (float(_hp_sl[0]) <= 0.05
                                        and float(_hp_sl[1] + _hp_sl[2]) < 0.85
                                        and len(_hp_sl) > 18 and float(_hp_sl[18]) >= 0.12):
                                    _nn_rejected.add(hi_nn)
                                    continue
                            head['hollow'] = False
                            head['net_flip'] = True
                        elif _printed_photocopy_page and not is_bare_br and not crisp_engraved_page and float(head.get('hole', 0.0) or 0.0) >= 0.25 and float(pk[2]) < 0.50:
                            head['half_stemless_multi'] = True
                else:
                    crisp_filled = (h_sym is not None and float(h_sym[0]) >= 0.96
                                    and float(head.get('hole', 0.0) or 0.0) < 0.08)
                    ultra_crisp_filled = (
                        h_sym is not None and float(h_sym[0]) >= 0.990 and float(h_sym[1]) <= 0.005
                        and float(head.get('hole', 0.0) or 0.0) == 0.0
                    )
                    if not crisp_engraved_page and head['stems'] and (not ultra_crisp_filled or float(pk[1]) >= 0.985) and (
                        (not has_t and (
                            (not crisp_filled and float(pk[1]) >= 0.86 and float(pk[0]) <= 0.10)
                            or (float(pk[1]) >= 0.95 and float(pk[0]) <= 0.03)
                            or (float(pk[1]) >= 0.935 and float(pk[0]) <= 0.015)
                        ))
                        or (float(pk[1]) >= 0.965 and float(pk[0]) <= 0.025 and float(pfl[0]) >= 0.70)
                    ):
                        head['hollow'] = True
                        if has_t:
                            head['tails'] = {}
                        head['net_flip'] = True
                    elif (not crisp_engraved_page and not has_t
                          and not (head.get('stems') and float(head.get('hole', 0.0) or 0.0) < 0.02
                                   and h_sym is not None and float(h_sym[0]) >= 0.96 and float(h_sym[2]) <= 0.01
                                   and (not _printed_photocopy_page or float(head['x1'] - head['x0'] + 1) < 1.35 * space))
                          and float(pk[2]) >= 0.92 and float(pk[0]) <= 0.04 and float(pk[1]) <= 0.06):
                        if (float(head.get('hole', 0.0) or 0.0) < 0.02
                                and h_sym is not None and float(h_sym[0]) >= 0.70 and float(h_sym[2]) <= 0.10
                                and any(
                                    o is not head and o['staff'] == head['staff'] and o.get('hollow')
                                    and abs(float(o['cx']) - float(head['cx'])) <= 1.25 * space
                                    for o in heads
                                )):
                            _nn_rejected.add(hi_nn)
                            continue
                        head['hollow'] = True
                        head['stems'] = []
                        head['tails'] = {}
                        head['net_flip'] = True
                        head['_no_detached_stem'] = True
                        head.pop('half_stemless', None)
                        head.pop('half_stemless_multi', None)
                # 3. Diatonic pitch step correction (+/- 1 or 2 steps for flat slash / ledger / curved-line drift):
                # never override centered classical heads on crisp engraved pages; use calibrated NoteNet v4
                # thresholds on handwritten/non-crisp scans while preventing chord collisions.
                best_dp = int(pdp.argmax())
                if best_dp != 2 and not _nn_far_filled_mismatch:
                    d_step = _notenet_mod.DPITCH_VALS[best_dp]
                    pl_cur = float(head['place'])
                    crisp_head = (not head.get('from_handdet') and sym_head_p >= 0.95)
                    if crisp_engraved_page:
                        dp_ok = (
                            abs(d_step) == 1 and (
                                (float(pdp[best_dp]) >= 0.992 and float(pdp[2]) <= 0.008
                                 and (head.get('from_handdet') or sym_head_p < 0.85 or abs(pl_cur) > 4.2 or abs(pl_cur - round(pl_cur)) > 0.32))
                                or (float(pdp[best_dp]) >= 0.965 and float(pdp[2]) <= 0.025
                                    and abs(pl_cur - round(pl_cur)) >= 0.36)
                            )
                        )
                    else:
                        super_centered = (
                            not head.get('from_handdet') and sym_head_p >= 0.995
                            and abs(pl_cur) <= 3.5 and abs(pl_cur - round(pl_cur)) <= 0.20
                        )
                        dir_mass = float(pdp[3] + pdp[4]) if d_step > 0 else float(pdp[0] + pdp[1])
                        dp_ok = (
                            (abs(d_step) == 1 and (
                                (float(pdp[best_dp]) >= (0.94 if super_centered else 0.84)
                                 and float(pdp[2]) <= (0.03 if super_centered else 0.11))
                                or (not super_centered and dir_mass >= 0.90 and float(pdp[2]) <= 0.04)
                                or (abs(pl_cur - round(pl_cur)) >= 0.36
                                    and (pl_cur - round(pl_cur)) * d_step > 0
                                    and float(pdp[best_dp]) >= 0.62 and float(pdp[2]) <= 0.12)
                            ))
                            or (abs(d_step) == 2 and float(pdp[best_dp]) >= 0.92 and float(pdp[2]) <= 0.05
                                and (not crisp_head
                                     or (abs(pl_cur) >= 4.8 and float(pdp[best_dp]) >= 0.96 and float(pdp[2]) <= 0.015)
                                     or (float(pdp[best_dp]) >= 0.985 and float(pdp[2]) <= 0.005)))
                        )
                    if dp_ok:
                        st_ref = staves[head['staff']]
                        sp_dp = float(st_ref.get('space') or space)
                        new_pl = float(round(pl_cur) + d_step)
                        h_dirs_dp = {s['direction'] for s in (head.get('stems') or ())}
                        collides = any(
                            o is not head and oi_c not in _nn_rejected and o['staff'] == head['staff']
                            and float(nn_probs['kind'][oi_c][3]) < 0.50
                            and abs(float(o['cx']) - float(head['cx'])) <= (0.95 if crisp_engraved_page else 0.45) * sp_dp
                            and not (
                                not crisp_engraved_page
                                and len(head.get('stems') or ()) == 1 and len(o.get('stems') or ()) == 1
                                and head['stems'][0]['direction'] == o['stems'][0]['direction']
                                and abs(float(head['stems'][0]['x']) - float(o['stems'][0]['x'])) <= 0.18 * sp_dp
                                and abs(float(o['cx']) - float(head['cx'])) <= 0.35 * sp_dp
                                and abs(float(o['place']) - pl_cur) <= 1.60
                            )
                            and (
                                abs(float(o['place']) - new_pl) <= 0.65
                                or (
                                    not crisp_engraved_page
                                    and not head.get('hollow') and not o.get('hollow')
                                    and float(nn_probs['kind'][oi_c][3]) < 0.25
                                    and (abs(pl_cur) >= 5.0 or abs(new_pl) >= 5.0)
                                    and abs(float(o['place']) - pl_cur) >= 1.65
                                    and abs(float(o['place']) - new_pl) <= 1.35
                                    and any(
                                        si['direction'] == sj['direction']
                                        and abs(float(si['x']) - float(sj['x'])) <= 0.35 * sp_dp
                                        for si in (head.get('stems') or ()) for sj in (o.get('stems') or ())
                                    )
                                )
                            )
                            and (
                                crisp_engraved_page
                                or not h_dirs_dp
                                or not {s['direction'] for s in (o.get('stems') or ())}
                                or (float(nn_probs['kind'][oi_c][0]) >= 0.85
                                    and float(pk[0]) >= 0.85
                                    and _distinct_filled_heads(head, o, sp_dp))
                                or not h_dirs_dp.isdisjoint({s['direction'] for s in (o.get('stems') or ())})
                                or (
                                    _printed_photocopy_page and head.get('hollow') and o.get('hollow')
                                    and float(head['y1'] - head['y0'] + 1) >= 0.65 * sp_dp
                                    and float(o['y1'] - o['y0'] + 1) >= 0.65 * sp_dp
                                    and abs(float(o['cx']) - float(head['cx'])) <= 0.35 * sp_dp
                                    and abs(float(o['place']) - pl_cur) >= 0.75
                                    and abs(float(o['place']) - new_pl) <= 0.45
                                )
                            )
                            for oi_c, o in enumerate(heads)
                        )
                        _new_cy_dp = float(st_ref['rows'][2] - 0.5 * st_ref['space'] * new_pl)
                        _need_box_dp = (_printed_photocopy_page or crisp_engraved_page) and (
                            (head.get('hollow') and not head.get('stems'))
                            or float(head['y1'] - head['y0'] + 1) >= 0.72 * sp_dp
                        )
                        _box_tol_dp = 0.15 * sp_dp
                        _box_ok_dp = (not _need_box_dp) or (
                            float(head['y0']) - _box_tol_dp <= _new_cy_dp <= float(head['y1']) + _box_tol_dp
                        )
                        if abs(new_pl) <= 11.5 and not collides and _box_ok_dp:
                            head.setdefault('raw_cy', float(head['cy']))
                            head['place'] = new_pl
                            head['cy'] = _new_cy_dp
                # 4. Augmentation dot refinement (isolated right-side dot CC or ultra-confident NoteNet v4 with
                # right-side non-head/non-barline bare ink for dots touching a staff line/stem/slur).
                if not head.get('triplet'):
                    if not crisp_engraved_page and not head.get('dot') and float(pdt[1]) >= 0.88 and float(pdt[0]) <= 0.09:
                        st_dt = staves[head['staff']]
                        sp_dt = float(st_dt.get('space') or space)
                        bare_dt = layers['bare']
                        bh_dt, bw_dt = bare_dt.shape
                        d_x0 = float(head['x1']) + 0.12 * sp_dt
                        d_x1 = float(head['cx']) + 2.35 * sp_dt
                        d_y0 = float(head['cy']) - 0.72 * sp_dt
                        d_y1 = float(head['cy']) + 0.72 * sp_dt
                        px0 = max(0, int(d_x0 - 0.15 * sp_dt))
                        px1 = min(bw_dt, int(d_x1 + 0.20 * sp_dt))
                        py0 = max(0, int(d_y0 - 0.20 * sp_dt))
                        py1 = min(bh_dt, int(d_y1 + 0.20 * sp_dt))
                        st_bar_xs = bars.get(head['staff'], ())
                        has_own_dot = False
                        if px1 - px0 >= 3 and py1 - py0 >= 3:
                            win_h, win_w = py1 - py0, px1 - px0
                            cnt_d, _, st_d, _ = cv2.connectedComponentsWithStats(
                                np.ascontiguousarray(bare_dt[py0:py1, px0:px1].astype(np.uint8)), connectivity=8
                            )
                            for kd in range(1, cnt_d):
                                ddx, ddy, ddw, ddh, dda = (int(v) for v in st_d[kd])
                                if ddx == 0 or ddy == 0 or ddx + ddw >= win_w or ddy + ddh >= win_h:
                                    continue
                                if 0.14 * sp_dt <= ddw <= 0.62 * sp_dt and 0.14 * sp_dt <= ddh <= 0.62 * sp_dt:
                                    if dda >= 0.45 * ddw * ddh and 0.45 <= ddw / ddh <= 2.2:
                                        gx = px0 + ddx + 0.5 * ddw
                                        gy = py0 + ddy + 0.5 * ddh
                                        if d_x0 <= gx <= d_x1 and d_y0 <= gy <= d_y1:
                                            if any(float(head['x1']) - 0.10 * sp_dt <= bx <= gx + 0.25 * sp_dt for bx in st_bar_xs):
                                                continue
                                            if any(o is not head and o['staff'] == head['staff']
                                                   and o['x0'] - 0.15 * sp_dt <= gx <= o['x1'] + 0.15 * sp_dt
                                                   and o['y0'] - 0.15 * sp_dt <= gy <= o['y1'] + 0.15 * sp_dt
                                                   for o in heads):
                                                continue
                                            has_own_dot = True
                                            break
                        if not has_own_dot and float(pdt[1]) >= 0.955 and float(pdt[0]) <= 0.035:
                            # Ultra-confident NoteNet v4 dot touching a staff line/stem: verify non-head, non-bar ink to right.
                            next_b = min((bx for bx in st_bar_xs if bx > float(head['x1']) - 0.10 * sp_dt), default=float(bw_dt))
                            rx0_base = float(head['x1']) + 0.12 * sp_dt
                            if float(pdt[1]) >= 0.985 and float(pdt[0]) <= 0.010 and abs(float(head['place'])) >= 4.5:
                                rx0_base = min(rx0_base, float(head['cx']) + 0.72 * sp_dt)
                            rx0 = max(0, int(round(rx0_base)))
                            rx1 = min(bw_dt, int(round(min(next_b - 0.18 * sp_dt, float(head['cx']) + 2.30 * sp_dt))))
                            ry0 = max(0, int(round(d_y0)))
                            ry1 = min(bh_dt, int(round(d_y1)))
                            if rx1 > rx0 + 2 and ry1 > ry0 + 2:
                                sub_d = (bare_dt[ry0:ry1, rx0:rx1] > 0).copy()
                                for o in heads:
                                    if o is head or o['staff'] != head['staff']:
                                        continue
                                    ox0 = max(0, int(o['x0']) - rx0)
                                    ox1 = min(sub_d.shape[1], int(o['x1']) - rx0 + 1)
                                    oy0 = max(0, int(o['y0']) - ry0)
                                    oy1 = min(sub_d.shape[0], int(o['y1']) - ry0 + 1)
                                    if ox1 > ox0 and oy1 > oy0:
                                        sub_d[oy0:oy1, ox0:ox1] = False
                                if int(sub_d.sum()) >= 4:
                                    has_own_dot = True
                        if not has_own_dot and float(pdt[1]) >= 0.985 and float(pdt[0]) <= 0.010:
                            # Ultra-confident NoteNet dot sitting directly on/touching a staff line (stripped from bare):
                            # strip continuous horizontal staff lines and vertical stems/barlines from layers['ink']
                            # so only genuine dot bulges to the right of the notehead pass.
                            ink_dt = layers['ink']
                            next_b = min((bx for bx in st_bar_xs if bx > float(head['x1']) - 0.10 * sp_dt), default=float(bw_dt))
                            rx0 = max(0, int(round(float(head['x1']) + 0.12 * sp_dt)))
                            rx1 = min(bw_dt, int(round(min(next_b - 0.18 * sp_dt, float(head['cx']) + 2.35 * sp_dt))))
                            ry0 = max(0, int(round(d_y0)))
                            ry1 = min(bh_dt, int(round(d_y1)))
                            if rx1 > rx0 + 2 and ry1 > ry0 + 2:
                                pad_h = max(6, int(round(0.95 * sp_dt)))
                                pad_v = max(6, int(round(0.85 * sp_dt)))
                                ex0 = max(0, rx0 - pad_h)
                                ex1 = min(bw_dt, rx1 + pad_h)
                                ey0 = max(0, ry0 - pad_v)
                                ey1 = min(bh_dt, ry1 + pad_v)
                                sub_ext = (ink_dt[ey0:ey1, ex0:ex1] > 0).astype(np.uint8)
                                h_ker = np.ones((1, max(9, int(round(0.95 * sp_dt)))), np.uint8)
                                v_ker = np.ones((max(9, int(round(1.15 * sp_dt))), 1), np.uint8)
                                h_lines = cv2.morphologyEx(sub_ext, cv2.MORPH_OPEN, h_ker)
                                v_lines = cv2.morphologyEx(sub_ext, cv2.MORPH_OPEN, v_ker)
                                bulge = (sub_ext > 0) & (h_lines == 0) & (v_lines == 0)
                                sub_i = bulge[ry0 - ey0:ry1 - ey0, rx0 - ex0:rx1 - ex0].copy()
                                for o in heads:
                                    if o is head or o['staff'] != head['staff']:
                                        continue
                                    ox0 = max(0, int(o['x0']) - rx0)
                                    ox1 = min(sub_i.shape[1], int(o['x1']) - rx0 + 1)
                                    oy0 = max(0, int(o['y0']) - ry0)
                                    oy1 = min(sub_i.shape[0], int(o['y1']) - ry0 + 1)
                                    if ox1 > ox0 and oy1 > oy0:
                                        sub_i[oy0:oy1, ox0:ox1] = False
                                if int(sub_i.sum()) >= 5:
                                    has_own_dot = True
                        if has_own_dot and not head.get('_no_nn_dot'):
                            head['dot'] = True
                    elif head.get('dot') and (
                        (not crisp_engraved_page and head['stems'] and not head.get('dot_sure')
                         and float(pdt[0]) >= 0.92 and float(pdt[1]) <= 0.06)
                        or (not crisp_engraved_page and not head['stems']
                            and float(pdt[0]) >= 0.96 and float(pdt[1]) <= 0.025)
                        or (not crisp_engraved_page and float(pdt[0]) >= 0.960 and float(pdt[1]) <= 0.040)
                        or (head['stems'] and not head.get('dot_sure') and space >= 15.0
                            and float(pdt[0]) >= 0.992 and float(pdt[1]) <= 0.008)
                    ):
                        head['dot'] = False
                        head['dot_sure'] = False
                # 5. Two-stage accidental recovery & false-accidental veto (NoteNet + SymNet-Hand consensus).
                best_ac = int(pac.argmax())
                if head.get('sign') is None and _acc_ver_map.get(hi_nn, False):
                    head['sign'] = {1: 1, 2: -1, 3: 0}[best_ac]
                elif head.get('sign') is not None and hi_nn in _acc_veto_set:
                    head['sign'] = None
                elif head.get('sign') is not None and hi_nn in _acc_flip_map:
                    head['sign'] = _acc_flip_map[hi_nn]
                nn_kept.append(head)
            if _nn_single_staff and crisp_engraved_page and _printed_photocopy_page and _nn_rejected:
                nn_kept = scan_fragments.restore_phrases(staves, bars, heads, nn_kept)
            heads = nn_kept
            if not crisp_engraved_page and hand_w is not None and heads:
                _fp_hcands = [
                    _hh for _hh in heads
                    if not _hh.get('from_handdet')
                    and not _hh.get('from_sandwiched_whole')
                    and float(_hh.get('hd_max_head_prob') or 0.0) < 0.15
                    and float(_hh.get('hd_whole_prob') or 0.0) < 0.15
                    and _hh.get('notenet') is not None
                    and float(_hh['notenet']['kind'][3]) >= 0.85
                    and float(_hh['notenet']['kind'][:3].max()) <= 0.10
                ]
                if _fp_hcands:
                    _fp_hprobs = classify.classify_points(
                        layers, [(int(h['staff']), float(h['cx']), float(h['cy'])) for h in _fp_hcands], hand_w
                    )
                    _fp_drop_ids = set()
                    for _hh, _hp in zip(_fp_hcands, _fp_hprobs):
                        if float(_hp[:4].sum()) <= 0.12 and (len(_hp) > 18 and float(_hp[18]) >= 0.85):
                            if _nn_single_staff and bool(_hh.get('hollow')) and is_diamond_breve(layers, _hh):
                                continue
                            _fp_drop_ids.add(id(_hh))
                    if _fp_drop_ids:
                        heads = [_hh for _hh in heads if id(_hh) not in _fp_drop_ids]

            # Remove barline-stem phantom heads, shared-stem split hollow duplicates, staff-line-bisected
            # single hollow heads, and ghost whole-note loops sitting beside real stemmed heads.
            if heads:
                _drop_post_nn: set[int] = set()
                _bare_pn = layers['bare'] > 0
                _bh_pn, _bw_pn = _bare_pn.shape
                _bs_cands = []
                _bs_hd_cands = []
                for h_b in heads:
                    st_b = int(h_b['staff'])
                    sp_b = float(staves[st_b].get('space') or space)
                    stms_b = h_b.get('stems') or ()
                    _sb_sym = h_b.get('symnet')
                    _sb_sym_p = float(_sb_sym[0] + _sb_sym[1]) if _sb_sym is not None else 0.0
                    if stms_b and bars.get(st_b) and _sb_sym_p < 0.96:
                        cx_b = float(h_b['cx'])
                        _x1_st = float(staves[st_b]['x1'])
                        if any(
                            bx < _x1_st - 2.0 * sp_b
                            and abs(cx_b - bx) <= 0.40 * sp_b
                            and all(abs(float(s['x']) - bx) <= 0.25 * sp_b for s in stms_b)
                            for bx in bars[st_b]
                        ):
                            _bs_cands.append(h_b)
                        elif (h_b.get('from_handdet') and float(h_b.get('handdet_prob', 1.0)) < 0.60
                              and all(s.get('handdet_stem') for s in stms_b)
                              and any(
                                  bx < _x1_st - 2.0 * sp_b
                                  and abs(cx_b - bx) <= 0.48 * sp_b
                                  and all(abs(float(s['x']) - bx) <= 0.25 * sp_b for s in stms_b)
                                  for bx in bars[st_b]
                              )):
                            _bs_hd_cands.append(h_b)
                if _bs_cands:
                    if hand_w is not None:
                        _bs_prs = classify.classify_points(layers, [(int(h['staff']), float(h['cx']), float(h['cy'])) for h in _bs_cands], hand_w)
                        for h_b, _bp in zip(_bs_cands, _bs_prs):
                            if len(_bp) > 18 and float(_bp[18]) >= 0.25:
                                _drop_post_nn.add(id(h_b))
                    else:
                        for h_b in _bs_cands:
                            _drop_post_nn.add(id(h_b))
                if _bs_hd_cands and sym_w is not None:
                    _bsh_prs = classify.classify_points(layers, [(int(h['staff']), float(h['cx']), float(h['cy'])) for h in _bs_hd_cands], sym_w)
                    for h_b, _bp in zip(_bs_hd_cands, _bsh_prs):
                        if float(_bp[:4].sum()) < 0.50:
                            _drop_post_nn.add(id(h_b))
                # Drop spurious short disconnected secondary stem on a dual-stem hollow notehead (e.g. staccato/accidental dot below head).
                if _printed_photocopy_page:
                    for h_st2 in heads:
                        if id(h_st2) in _drop_post_nn or not h_st2.get('hollow') or len(h_st2.get('stems') or ()) != 2:
                            continue
                        st_2 = int(h_st2['staff'])
                        sp_2 = float(staves[st_2].get('space') or space)
                        s_a, s_b = h_st2['stems'][0], h_st2['stems'][1]
                        if s_a['direction'] == s_b['direction']:
                            continue
                        s_long, s_short = (s_a, s_b) if float(s_a['length']) >= float(s_b['length']) else (s_b, s_a)
                        if float(s_long['length']) < 2.3 * sp_2 or float(s_short['length']) > 1.75 * sp_2:
                            continue
                        if any(m.get('witness') for m in (s_short.get('marks') or ())) or h_st2.get('tails', {}).get(s_short['direction'], 0):
                            continue
                        sx_s = int(round(float(s_short['x'])))
                        sx_lo, sx_hi = max(0, sx_s - 2), min(_bw_pn, sx_s + 3)
                        if s_short['direction'] == 'down':
                            sy_lo = max(0, int(round(float(h_st2['cy']) + 0.50 * sp_2)))
                            sy_hi = min(_bh_pn, int(round(float(s_short['end']))) + 1)
                        else:
                            sy_lo = max(0, int(round(float(s_short['end']))))
                            sy_hi = min(_bh_pn, int(round(float(h_st2['cy']) - 0.50 * sp_2)))
                        if sy_hi > sy_lo + 3:
                            row_on = _bare_pn[sy_lo:sy_hi, sx_lo:sx_hi].any(axis=1)
                            # Require at least a 2px blank horizontal air gap strictly separating head rim from an isolated dot/mark.
                            has_gap = False
                            run_z = 0
                            started = False
                            for v_r in row_on:
                                if v_r:
                                    if started and run_z >= 2:
                                        has_gap = True
                                        break
                                    started = True
                                    run_z = 0
                                elif started:
                                    run_z += 1
                            if has_gap and int(row_on.sum()) < 0.85 * sp_2:
                                h_st2['stems'] = [s_long]
                if not crisp_engraved_page or _printed_photocopy_page:
                    # 1) Same-stem split hollow head duplicate (same ink blob broken by staff line/gap).
                    for i_a, h_a in enumerate(heads):
                        if id(h_a) in _drop_post_nn or not h_a.get('hollow') or not h_a.get('stems'):
                            continue
                        st_a = int(h_a['staff'])
                        sp_a = float(staves[st_a].get('space') or space)
                        for h_b in heads[i_a + 1:]:
                            if id(h_b) in _drop_post_nn or int(h_b['staff']) != st_a or not h_b.get('hollow') or not h_b.get('stems'):
                                continue
                            if abs(float(h_a['place']) - float(h_b['place'])) >= 0.75:
                                continue
                            share_stem = any(
                                sa['direction'] == sb['direction'] and abs(float(sa['x']) - float(sb['x'])) <= 0.25 * sp_a
                                for sa in h_a['stems'] for sb in h_b['stems']
                            )
                            if not share_stem:
                                continue
                            _xov_ab = min(float(h_a['x1']), float(h_b['x1'])) - max(float(h_a['x0']), float(h_b['x0'])) + 1.0
                            _yov_ab = min(float(h_a['y1']), float(h_b['y1'])) - max(float(h_a['y0']), float(h_b['y0'])) + 1.0
                            _mw_ab = max(1.0, min(float(h_a['x1'] - h_a['x0'] + 1), float(h_b['x1'] - h_b['x0'] + 1)))
                            _mh_ab = max(1.0, min(float(h_a['y1'] - h_a['y0'] + 1), float(h_b['y1'] - h_b['y0'] + 1)))
                            _box_ov_ab = (_xov_ab >= 0.45 * _mw_ab and _yov_ab >= 0.45 * _mh_ab
                                          and abs(float(h_a['cx']) - float(h_b['cx'])) <= 1.25 * sp_a)
                            if abs(float(h_a['cx']) - float(h_b['cx'])) > 0.45 * sp_a and not _box_ov_ab:
                                continue
                            if round(float(h_a['place'])) == round(float(h_b['place'])):
                                def _hol_conf(hd_c: dict) -> float:
                                    _sc_c = hd_c.get('symnet')
                                    _sy_c = float(_sc_c[0] + _sc_c[1] + _sc_c[2] + _sc_c[3]) if _sc_c is not None else 0.0
                                    _nn_c = hd_c.get('notenet')
                                    _nk_c = float(_nn_c['kind'][1] + _nn_c['kind'][2]) if _nn_c is not None else 0.0
                                    return _sy_c + _nk_c
                                _ca_ab, _cb_ab = _hol_conf(h_a), _hol_conf(h_b)
                                if abs(_ca_ab - _cb_ab) >= 0.15:
                                    _drop_post_nn.add(id(h_b) if _ca_ab >= _cb_ab else id(h_a))
                                    continue
                            sc_a = abs(float(h_a['place']) - round(float(h_a['place'])))
                            sc_b = abs(float(h_b['place']) - round(float(h_b['place'])))
                            _drop_post_nn.add(id(h_b) if sc_a <= sc_b else id(h_a))
                    # 1b) Merge a horizontally-overlapping from_handdet duplicate on an opposite-stem unison hollow head.
                    for i_a, h_a in enumerate(heads):
                        if id(h_a) in _drop_post_nn or not h_a.get('hollow') or not h_a.get('stems'):
                            continue
                        st_a = int(h_a['staff'])
                        sp_a = float(staves[st_a].get('space') or space)
                        for h_b in heads[i_a + 1:]:
                            if id(h_b) in _drop_post_nn or int(h_b['staff']) != st_a or not h_b.get('hollow') or not h_b.get('stems'):
                                continue
                            if bool(h_a.get('from_handdet')) == bool(h_b.get('from_handdet')):
                                continue
                            if abs(float(h_a['place']) - float(h_b['place'])) > 0.35 or abs(float(h_a['cx']) - float(h_b['cx'])) > 0.95 * sp_a:
                                continue
                            _xov_u = min(float(h_a['x1']), float(h_b['x1'])) - max(float(h_a['x0']), float(h_b['x0'])) + 1.0
                            _mw_u = max(1.0, min(float(h_a['x1'] - h_a['x0'] + 1), float(h_b['x1'] - h_b['x0'] + 1)))
                            if _xov_u < 0.35 * _mw_u:
                                continue
                            h_keep, h_dup = (h_b, h_a) if h_a.get('from_handdet') else (h_a, h_b)
                            _k_sym = h_keep.get('symnet')
                            if _k_sym is None or float(_k_sym[1] + _k_sym[2]) < 0.92 or float(h_keep.get('hole', 0.0) or 0.0) < 0.20:
                                continue
                            _k_dirs = {s['direction'] for s in h_keep['stems']}
                            for s_d in h_dup['stems']:
                                if s_d['direction'] not in _k_dirs:
                                    h_keep['stems'].append(s_d)
                                    _k_dirs.add(s_d['direction'])
                                    for _dk, _dv in (h_dup.get('tails') or {}).items():
                                        if _dk not in (h_keep.get('tails') or {}):
                                            h_keep.setdefault('tails', {})[_dk] = _dv
                            _drop_post_nn.add(id(h_dup))
                    # 2) Staff-line-bisected hollow half-note split into a stemmed + stemless half in one column.
                    if _printed_photocopy_page:
                        for i_a, h_a in enumerate(heads):
                            if id(h_a) in _drop_post_nn or not h_a.get('hollow'):
                                continue
                            st_a = int(h_a['staff'])
                            sp_a = float(staves[st_a].get('space') or space)
                            nn_a = h_a.get('notenet')
                            if nn_a is None or float(nn_a['kind'][2]) > 0.08 or float(nn_a['kind'][1]) < 0.90:
                                continue
                            for h_b in heads[i_a + 1:]:
                                if id(h_b) in _drop_post_nn or int(h_b['staff']) != st_a or not h_b.get('hollow'):
                                    continue
                                if bool(h_a.get('stems')) == bool(h_b.get('stems')):
                                    continue
                                if abs(float(h_a['cx']) - float(h_b['cx'])) > 0.50 * sp_a:
                                    continue
                                dpl_ab = abs(float(h_a['place']) - float(h_b['place']))
                                if not (0.75 <= dpl_ab <= 2.15):
                                    continue
                                _dev_a = abs(float(h_a['place']) - round(float(h_a['place'])))
                                _dev_b = abs(float(h_b['place']) - round(float(h_b['place'])))
                                if min(_dev_a, _dev_b) < 0.25 or max(_dev_a, _dev_b) < 0.35:
                                    continue
                                if any(
                                    o is not h_a and o is not h_b and id(o) not in _drop_post_nn
                                    and int(o['staff']) == st_a and abs(float(o['cx']) - float(h_a['cx'])) <= 0.85 * sp_a
                                    and abs(float(o['cy']) - 0.5 * (float(h_a['cy']) + float(h_b['cy']))) <= 1.25 * sp_a
                                    for o in heads
                                ):
                                    continue
                                nn_b = h_b.get('notenet')
                                if nn_b is None or float(nn_b['kind'][2]) > 0.08 or float(nn_b['kind'][1]) < 0.90:
                                    continue
                                h_st, h_sl = (h_a, h_b) if h_a.get('stems') else (h_b, h_a)
                                if len(h_st['stems']) != 1:
                                    continue
                                ux0 = max(0, int(round(min(float(h_a['cx']), float(h_b['cx'])) - 0.15 * sp_a)))
                                ux1 = min(_bw_pn, int(round(max(float(h_a['cx']), float(h_b['cx'])) + 0.15 * sp_a)) + 1)
                                uy0 = max(0, int(round(min(float(h_a['cy']), float(h_b['cy'])))))
                                uy1 = min(_bh_pn, int(round(max(float(h_a['cy']), float(h_b['cy'])))) + 1)
                                if uy1 > uy0 + 2 and ux1 > ux0 + 2 and bool(_bare_pn[uy0:uy1, ux0:ux1].any(axis=1).all()):
                                    mid_cy = 0.5 * (float(h_st['cy']) + float(h_sl['cy']))
                                    h_st['cy'] = mid_cy
                                    h_st['place'] = float(pitch_place(staves[st_a], mid_cy))
                                    _drop_post_nn.add(id(h_sl))
                if _drop_post_nn:
                    heads = [h for h in heads if id(h) not in _drop_post_nn]

            # On single-staff monophonic chant pages, drop phantom filled heads formed by the thick
            # top-right rim+stem corner of a hollow half note (transferring its up-stem back to the hollow note).
            if not crisp_engraved_page and _nn_single_staff and len(heads) >= 6:
                _poly_cols_m = 0
                for _hm in heads:
                    if any(s['direction'] == 'up' for s in _hm.get('stems') or ()):
                        if any(
                            o is not _hm and o['staff'] == _hm['staff']
                            and any(s['direction'] == 'down' for s in o.get('stems') or ())
                            and abs(float(o['cx']) - float(_hm['cx'])) <= 0.90 * space
                            and abs(float(o['place']) - float(_hm['place'])) >= 1.5
                            for o in heads
                        ):
                            _poly_cols_m += 1
                if _poly_cols_m <= 1:
                    _rim_drop: set[int] = set()
                    for _hf in heads:
                        if _hf.get('hollow') or _hf.get('from_handdet'):
                            continue
                        _sp_m = float(staves[int(_hf['staff'])].get('space') or space)
                        _hol_m = next((
                            o for o in heads
                            if o is not _hf and o['staff'] == _hf['staff'] and o.get('hollow')
                            and 0.0 <= float(_hf['cx']) - float(o['cx']) <= 0.65 * _sp_m
                            and 0.30 <= float(_hf['place']) - float(o['place']) <= 1.25
                        ), None)
                        if _hol_m is not None:
                            _rim_drop.add(id(_hf))
                            _up_f = [s for s in (_hf.get('stems') or ()) if s['direction'] == 'up']
                            if _up_f and not any(s['direction'] == 'up' for s in (_hol_m.get('stems') or ())):
                                _hol_m['stems'] = _up_f
                    if _rim_drop:
                        heads = [h for h in heads if id(h) not in _rim_drop]

    # Drop pancake-flat horizontal ledger-line crossings mistakenly detected as classical filled heads
    # sitting strictly between the staff and a real outer filled notehead on the exact same stem.
    if heads and not crisp_engraved_page:
        _ledg_drop: set[int] = set()
        for h_ld in heads:
            if h_ld.get('hollow') or h_ld.get('from_handdet') or len(h_ld.get('stems') or ()) != 1:
                continue
            pl_ld = float(h_ld['place'])
            if abs(pl_ld) < 5.5:
                continue
            sp_ld = float(staves[int(h_ld['staff'])].get('space') or space)
            bw_ld = float(h_ld['x1'] - h_ld['x0'] + 1)
            bh_ld = float(h_ld['y1'] - h_ld['y0'] + 1)
            if not (bw_ld >= 1.45 * sp_ld and bh_ld <= 0.62 * sp_ld and bw_ld >= 2.4 * max(1.0, bh_ld)):
                continue
            st_ld = h_ld['stems'][0]
            dir_ld, sx_ld = st_ld['direction'], float(st_ld['x'])
            is_flat_ledg = (bw_ld >= 1.45 * sp_ld and bh_ld <= 0.62 * sp_ld and bw_ld >= 2.4 * max(1.0, bh_ld))
            is_even_ledg_under_head = (
                abs(pl_ld) >= 5.8 and abs(pl_ld - round(pl_ld)) <= 0.22 and int(round(abs(pl_ld))) % 2 == 0
                and any(
                    o is not h_ld and o['staff'] == h_ld['staff'] and not o.get('hollow')
                    and abs(float(o['cx']) - float(h_ld['cx'])) <= 0.25 * sp_ld
                    and ((pl_ld > 0 and 0.60 <= float(o['place']) - pl_ld <= 1.25)
                         or (pl_ld < 0 and 0.60 <= pl_ld - float(o['place']) <= 1.25))
                    and any(os_s['direction'] == dir_ld for os_s in (o.get('stems') or ()))
                    for o in heads
                )
            )
            if is_even_ledg_under_head or (is_flat_ledg and any(
                o is not h_ld and o['staff'] == h_ld['staff'] and not o.get('hollow')
                and float(o['y1'] - o['y0'] + 1) >= 0.70 * sp_ld
                and ((pl_ld > 0 and float(o['place']) >= pl_ld + 1.2)
                     or (pl_ld < 0 and float(o['place']) <= pl_ld - 1.2))
                and any(os_s['direction'] == dir_ld and abs(float(os_s['x']) - sx_ld) <= 0.40 * sp_ld
                        for os_s in (o.get('stems') or ()))
                for o in heads
            )):
                _ledg_drop.add(id(h_ld))
        if _ledg_drop:
            heads = [h for h in heads if id(h) not in _ledg_drop]

    # Milestone H6: Standalone high-confidence HandDetNet v3 accidental association (Ch 6=sharp, 7=flat, 8=natural)
    # on non-crisp handwritten pages, corroborated by SymNet-Hand or NoteNet v4 on the single nearest right-hand head.
    if not crisp_engraved_page and hd_acc_dets and heads and (hand_w is not None or sym_w is not None):
        strong_accs = [ad for ad in hd_acc_dets if float(ad['prob']) >= 0.58]
        if strong_accs:
            acc_pts_hd = [(int(ad['staff']), float(ad['cx']), float(ad['cy'])) for ad in strong_accs]
            acc_pr_h = classify.classify_points(layers, acc_pts_hd, hand_w) if hand_w is not None else None
            acc_pr_s = classify.classify_points(layers, acc_pts_hd, sym_w) if sym_w is not None else None
            for idx_ad, ad in enumerate(strong_accs):
                st_a = int(ad['staff'])
                ch_a = int(ad['ch'])
                adx, ady = float(ad['cx']), float(ad['cy'])
                prob_a = float(ad['prob'])
                sp_a = float(staves[st_a].get('space') or space)
                if adx <= ends[st_a] + 0.15 * sp_a:
                    continue
                if TIMES and any(sign['x0'] - 0.2 * sp_a <= adx <= sign['x1'] + 0.2 * sp_a for sign in times.get(st_a, [])):
                    continue
                st_bars_ad = bars.get(st_a, ())
                if any(abs(adx - bx) <= 0.18 * sp_a for bx in st_bars_ad):
                    continue
                # Find the single nearest un-signed notehead strictly to the right on the same staff.
                want_sign_a = {6: 1, 7: -1, 8: 0}[ch_a]
                want_nn_cls = ch_a - 5  # 1=sharp, 2=flat, 3=natural
                want_sym_cls = {6: 9, 7: 10, 8: 11}[ch_a]
                cands_r = []
                for h_r in heads:
                    if h_r['staff'] != st_a:
                        continue
                    dx_r = float(h_r['cx']) - adx
                    dy_r = abs(float(h_r['cy']) - ady)
                    max_dx_ad = 2.90 if prob_a >= 0.78 else 2.75
                    if not (0.40 * sp_a <= dx_r <= max_dx_ad * sp_a and dy_r <= 0.85 * sp_a):
                        continue
                    if any(adx - 0.10 * sp_a <= bx <= float(h_r['cx']) for bx in st_bars_ad):
                        continue
                    cands_r.append((dx_r + 1.4 * dy_r, h_r))
                if not cands_r:
                    continue
                cands_r.sort(key=lambda t: t[0])
                tgt_h = cands_r[0][1]
                if tgt_h.get('sign') is not None:
                    continue
                nn_t = tgt_h.get('notenet')
                p_nn_want = float(nn_t['acc'][want_nn_cls]) if nn_t is not None else 0.0
                p_nn_none = float(nn_t['acc'][0]) if nn_t is not None else 0.5
                pr_ah = acc_pr_h[idx_ad] if acc_pr_h is not None else acc_pr_s[idx_ad]
                pr_as = acc_pr_s[idx_ad] if acc_pr_s is not None else pr_ah
                p_sym_want = max(float(pr_ah[want_sym_cls]), float(pr_as[want_sym_cls]))
                p_sym_head = min(float(pr_ah[:4].sum()), float(pr_as[:4].sum()))
                ok_hd_acc = (
                    (prob_a >= 0.58 and p_nn_want >= 0.45 and p_nn_none <= 0.45)
                    or (prob_a >= 0.68 and p_sym_want >= 0.65 and p_sym_head <= 0.12 and p_nn_none <= 0.82)
                    or (prob_a >= 0.82 and p_sym_want >= 0.40 and p_sym_head <= 0.10 and p_nn_none <= 0.75)
                    or (prob_a >= 0.68 and p_sym_want >= 0.92 and p_sym_head <= 0.03
                        and (float(tgt_h['cx']) - adx) >= 2.05 * sp_a and p_nn_none <= 0.94)
                    or (prob_a >= 0.80 and p_sym_want >= 0.92 and p_sym_head <= 0.03
                        and (float(tgt_h['cx']) - adx) >= 0.95 * sp_a)
                    or (prob_a >= 0.82 and p_sym_want >= 0.62 and p_sym_head <= 0.03
                        and (float(tgt_h['cx']) - adx) >= 1.05 * sp_a)
                )
                if ok_hd_acc:
                    tgt_h['sign'] = want_sign_a

    # Dual-SymNet & same-pitch cancellation natural (♮) recovery on non-crisp handwritten pages:
    # rescues crisp naturals missed by NoteNet/HandDetNet (e.g. staggered double naturals, key-sig
    # cancellations, and same-bar #/b cancellations confirmed by SymNet-Hand + SymNet-Clean).
    if not crisp_engraved_page and heads and hand_w is not None and sym_w is not None:
        _nat_offs = (0.95, 1.35, 1.75, 2.00, 2.25, 2.65)
        _sys_to_st_n: dict[int, list[int]] = {}
        for _si_n, _st_n in enumerate(staves):
            _sys_to_st_n.setdefault(int(_st_n['system']), []).append(_si_n)
        _ver_bars_n: dict[int, list[float]] = {}
        for _si_n, _bxs_n in bars.items():
            _peers_n = [p for p in _sys_to_st_n.get(int(staves[_si_n]['system']), [_si_n]) if p != _si_n]
            if not _peers_n:
                _ver_bars_n[_si_n] = list(_bxs_n)
            else:
                _sp_n = float(staves[_si_n].get('space') or space)
                _ver_bars_n[_si_n] = [
                    bx for bx in _bxs_n
                    if any(abs(bx - pbx) <= 1.0 * _sp_n for p in _peers_n for pbx in bars.get(p, ()))
                ]
        _nat_cands: list[tuple[dict, int, float, float, float, bool, bool, bool, list[float]]] = []
        _bare_n = layers['bare'] > 0
        _bh_n, _bw_n = _bare_n.shape
        for _hn in heads:
            if _hn.get('sign') is not None:
                continue
            _st_n = int(_hn['staff'])
            _sp_n = float(staves[_st_n].get('space') or space)
            _cx_n, _cy_n = float(_hn['cx']), float(_hn['cy'])
            if _cx_n <= ends[_st_n] + 0.55 * _sp_n:
                continue
            _st_bars_n = _ver_bars_n.get(_st_n, ())
            _pl_n = round(float(_hn['place']))
            _recent_acc = any(
                o is not _hn and o['staff'] == _st_n and o.get('sign') in (1, -1)
                and round(float(o['place'])) == _pl_n
                and 0.8 * _sp_n <= _cx_n - float(o['cx']) <= 18.0 * _sp_n
                for o in heads
            )
            _same_bar_acc = _recent_acc and any(
                o is not _hn and o['staff'] == _st_n and o.get('sign') in (1, -1)
                and round(float(o['place'])) == _pl_n
                and 0.8 * _sp_n <= _cx_n - float(o['cx']) <= 18.0 * _sp_n
                and not any(float(o['cx']) < bx < _cx_n for bx in _st_bars_n)
                for o in heads
            )
            _has_hd_nat = any(
                int(ad['staff']) == _st_n and int(ad['ch']) == 8 and float(ad['prob']) >= 0.25
                and 0.40 * _sp_n <= _cx_n - float(ad['cx']) <= 2.95 * _sp_n
                and abs(float(ad['cy']) - _cy_n) <= 0.90 * _sp_n
                for ad in hd_acc_dets
            )
            _valid_offs: list[float] = []
            _ny0 = max(0, int(round(_cy_n - 0.65 * _sp_n)))
            _ny1 = min(_bh_n, int(round(_cy_n + 0.65 * _sp_n)))
            for _off_n in _nat_offs:
                _px_n = _cx_n - _off_n * _sp_n
                if _px_n <= ends[_st_n] + 0.15 * _sp_n:
                    continue
                if any(_px_n - 0.10 * _sp_n <= bx <= _cx_n for bx in _st_bars_n):
                    continue
                if any(
                    o is not _hn and o['staff'] == _st_n
                    and _px_n - 0.15 * _sp_n <= float(o['cx']) <= _cx_n - 0.45 * _sp_n
                    and abs(float(o['cy']) - _cy_n) <= 1.15 * _sp_n
                    for o in heads
                ):
                    continue
                _nx0 = max(0, int(round(_px_n - 0.45 * _sp_n)))
                _nx1 = min(_bw_n, int(round(_px_n + 0.45 * _sp_n)))
                if _ny1 <= _ny0 or _nx1 <= _nx0 or int(_bare_n[_ny0:_ny1, _nx0:_nx1].sum()) < 8:
                    continue
                _valid_offs.append(_off_n)
            if _valid_offs:
                _nat_cands.append((_hn, _st_n, _cx_n, _cy_n, _sp_n, _recent_acc, _same_bar_acc, _has_hd_nat, _valid_offs))
        if _nat_cands:
            _nat_pts: list[tuple[int, float, float]] = []
            for _, _st_n, _cx_n, _cy_n, _sp_n, _, _, _, _voffs in _nat_cands:
                for _off_n in _voffs:
                    _nat_pts.append((_st_n, _cx_n - _off_n * _sp_n, _cy_n))
            _nat_ph = classify.classify_points(layers, _nat_pts, hand_w)
            _nat_ps = classify.classify_points(layers, _nat_pts, sym_w)
            _gi_n = 0
            for _hn, _st_n, _cx_n, _cy_n, _sp_n, _recent_acc, _same_bar_acc, _has_hd_nat, _voffs in _nat_cands:
                _ok_nat = False
                for _ in _voffs:
                    _prh_n = _nat_ph[_gi_n]
                    _prs_n = _nat_ps[_gi_n]
                    _gi_n += 1
                    if _ok_nat:
                        continue
                    _sh_n, _sc_n = float(_prh_n[11]), float(_prs_n[11])
                    _sh_hd = float(_prh_n[:4].sum())
                    _sc_hd = float(_prs_n[:4].sum())
                    if (
                        (_sh_n >= 0.95 and _sc_n >= 0.92 and _sh_hd <= 0.05 and _sc_hd <= 0.05)
                        or (_recent_acc and _sh_n >= 0.80 and _sh_hd <= 0.06
                            and _sh_n > max(float(_prh_n[9]), float(_prh_n[10])) + 0.50)
                        or (_same_bar_acc and _sh_n >= 0.58 and _sh_hd <= 0.09
                            and _sh_n > max(float(_prh_n[9]), float(_prh_n[10])) + 0.50)
                        or (_recent_acc and _has_hd_nat and _sh_n >= 0.60 and _sh_hd <= 0.10)
                    ):
                        _ok_nat = True
                if _ok_nat:
                    _hn['sign'] = 0

    # Clear false duplicate accidentals on displaced 2nd-interval chord mates when NoteNet confirms
    # one mate owns the accidental (>= 0.85) and the other mate has no accidental (p_none >= 0.92).
    if not crisp_engraved_page and heads:
        _sign_to_cls = {1: 1, -1: 2, 0: 3}
        for h_a in heads:
            sg_a = h_a.get('sign')
            nn_a = h_a.get('notenet')
            if sg_a not in _sign_to_cls or nn_a is None:
                continue
            cls_a = _sign_to_cls[sg_a]
            if float(nn_a['acc'][0]) < 0.92 or float(nn_a['acc'][cls_a]) > 0.04:
                continue
            sp_a = float(staves[int(h_a['staff'])].get('space') or space)
            if any(
                h_b is not h_a and h_b['staff'] == h_a['staff'] and h_b.get('sign') == sg_a
                and abs(float(h_b['cx']) - float(h_a['cx'])) <= 1.25 * sp_a
                and 0.50 <= abs(float(h_b['place']) - float(h_a['place'])) <= 1.55
                and h_b.get('notenet') is not None
                and float(h_b['notenet']['acc'][cls_a]) >= 0.85
                for h_b in heads
            ):
                h_a['sign'] = None

    # Burned-out / hollow-stencil quarter-note classifier (e.g. Karam photocopy-hollowed small circles ~0.6*sp
    # with floating detached stems vs genuine wide hollow half/whole ovals ~1.25*sp on the same page).
    if not crisp_engraved_page and len(heads) >= 24:
        def _head_ink_w(h_k: dict) -> float:
            sp_k = float(staves[h_k['staff']].get('space') or space)
            if 'local_ink_w' in h_k:
                return float(h_k['local_ink_w'])
            return float(h_k['x1'] - h_k['x0']) / max(1.0, sp_k)

        n_hol_st = sum(1 for h in heads if h['hollow'] and h['stems'])
        n_fil_st = sum(1 for h in heads if not h['hollow'] and h['stems'])
        small_hol = [h for h in heads if h['hollow'] and h['stems'] and _head_ink_w(h) <= 0.86]
        big_hol = [h for h in heads if h['hollow'] and _head_ink_w(h) >= 1.05]
        hol_with_t = sum(1 for h in heads if h['hollow'] and h['stems'] and any((h.get('tails') or {}).values()))
        if (n_hol_st >= 20 and n_hol_st >= 2.2 * max(1, n_fil_st)
                and len(small_hol) >= 10 and len(big_hol) >= 6):
            med_sm = float(np.median([_head_ink_w(h) for h in small_hol]))
            med_bg = float(np.median([_head_ink_w(h) for h in big_hol]))
            if hol_with_t >= 2 or (med_bg >= 1.42 * med_sm and len(small_hol) >= 0.22 * n_hol_st):
                w_split = float(np.clip(0.5 * (med_sm + med_bg) + 0.08, 0.94, 1.10))
                for h in heads:
                    if not h['hollow']:
                        continue
                    wk = _head_ink_w(h)
                    has_tk = any((h.get('tails') or {}).values())
                    if h['stems']:
                        _nn_st_k = h.get('notenet')
                        _nn_keeps_hol = (
                            _nn_st_k is not None
                            and float(_nn_st_k['kind'][1]) >= 0.90 and float(_nn_st_k['kind'][0]) <= 0.06
                        )
                        if (wk < w_split or has_tk) and not _nn_keeps_hol:
                            h['hollow'] = False
                    else:
                        # Stemless circle/oval on a detached-stem stencil page: look for a floating vertical stem tick above/below.
                        st_k = staves[h['staff']]
                        sp_k = float(st_k.get('space') or space)
                        cx_k, cy_k = float(h['cx']), float(h['cy'])
                        found_d = None
                        for sk in layers['strokes']:
                            sx_k = float(sk['x'])
                            if abs(sx_k - cx_k) > 0.72 * sp_k:
                                continue
                            if any(abs(sx_k - bx) <= 0.25 * sp_k for bx in bars.get(h['staff'], ())):
                                continue
                            sy0, sy1 = int(sk['y0']), int(sk['y1'])
                            if (sy1 - sy0 + 1) < 0.55 * sp_k:
                                continue
                            if sy0 < cy_k - 0.55 * sp_k and sy1 <= cy_k + 0.35 * sp_k and cy_k - sy1 <= 2.3 * sp_k:
                                found_d = ('up', int(round(sx_k)), sy0)
                                break
                            if sy1 > cy_k + 0.55 * sp_k and sy0 >= cy_k - 0.35 * sp_k and sy0 - cy_k <= 2.3 * sp_k:
                                found_d = ('down', int(round(sx_k)), sy1)
                                break
                        _nn_st_k = h.get('notenet')
                        _nn_keeps_hol = (
                            _nn_st_k is not None
                            and float(_nn_st_k['kind'][1]) >= 0.90 and float(_nn_st_k['kind'][0]) <= 0.06
                        )
                        if found_d is not None:
                            dk, sx_f, ey_f = found_d
                            h['stems'] = [{'direction': dk, 'x': sx_f, 'end': ey_f, 'length': float(abs(cy_k - ey_f))}]
                            if wk < w_split and not _nn_keeps_hol:
                                h['hollow'] = False
                        elif wk < w_split - 0.06 and float(h.get('hole', 0.0) or 0.0) < 0.25 and not _nn_keeps_hol:
                            dk = 'up' if float(h['place']) < 0 else 'down'
                            h['stems'] = [{'direction': dk, 'x': int(round(cx_k)), 'end': int(round(cy_k + (-2.0 if dk == 'up' else 2.0) * sp_k)), 'length': 2.0 * sp_k, 'lost': True}]
                            h['hollow'] = False

    # Generalized detached-stem recovery for handwritten pages where floating vertical stems sit 2..8px
    # detached from small filled/hollow noteheads (e.g. Pascha/Karam manuscripts): recover true stem
    # direction, voice assignment, and beamed/flagged 8th-note tails.
    if not crisp_engraved_page and layers.get('strokes'):
        detached_staves: set[int] = set()
        for h in heads:
            if h.get('_no_detached_stem'):
                continue
            has_real_stem = any(not s.get('lost') for s in h.get('stems') or ())
            if has_real_stem:
                continue
            nn_d = h.get('notenet')
            if h['hollow']:
                if not (h.get('half_stemless') or (nn_d is not None and float(nn_d['kind'][1]) >= 0.72 and float(nn_d['kind'][2]) <= 0.18)):
                    continue
            st_i = int(h['staff'])
            st_d = staves[st_i]
            sp_d = float(st_d.get('space') or space)
            cx_d, cy_d = float(h['cx']), float(h['cy'])
            st_bars_d = bars.get(st_i, ())
            best_det = None
            for sk in layers['strokes']:
                sx_d = float(sk['x'])
                dx_d = sx_d - cx_d
                if abs(dx_d) > 0.72 * sp_d:
                    continue
                if any(abs(sx_d - bx) <= 0.25 * sp_d for bx in st_bars_d):
                    continue
                sy0, sy1 = int(sk['y0']), int(sk['y1'])
                slen_d = sy1 - sy0 + 1
                if slen_d < 0.75 * sp_d:
                    continue
                if sy0 < cy_d - 0.85 * sp_d and sy1 <= cy_d + 0.35 * sp_d and (cy_d - sy1) <= 1.65 * sp_d:
                    if dx_d < -0.30 * sp_d:
                        continue
                    dist = abs(dx_d) + max(0.0, cy_d - sy1)
                    if best_det is None or dist < best_det[0]:
                        best_det = (dist, 'up', int(round(sx_d)), sy0)
                elif sy1 > cy_d + 0.85 * sp_d and sy0 >= cy_d - 0.35 * sp_d and (sy0 - cy_d) <= 1.65 * sp_d:
                    if dx_d > 0.30 * sp_d:
                        continue
                    dist = abs(dx_d) + max(0.0, sy0 - cy_d)
                    if best_det is None or dist < best_det[0]:
                        best_det = (dist, 'down', int(round(sx_d)), sy1)
            if best_det is not None:
                _, dk_d, sx_f, ey_f = best_det
                h['stems'] = [{'direction': dk_d, 'x': sx_f, 'end': ey_f, 'length': float(abs(cy_d - ey_f))}]
                h.pop('half_stemless', None)
                if not h['hollow'] and nn_d is not None and float(nn_d['kind'][1]) >= 0.95 and float(nn_d['kind'][0]) <= 0.03:
                    h['hollow'] = True
                    h['tails'] = {}
                    h['net_flip'] = True
                detached_staves.add(st_i)
        if detached_staves:
            st_sub_d = [h for h in heads if h['staff'] in detached_staves]
            saved_t_d = {id(h): dict(h.get('tails') or {}) for h in st_sub_d}
            saved_d_d = {id(h): (h.get('dot', False), h.get('dot_sure', False), h.get('dot_near', False)) for h in st_sub_d}
            count_tails(layers, st_sub_d)
            for h in st_sub_d:
                if id(h) in saved_d_d:
                    h['dot'], h['dot_sure'], h['dot_near'] = saved_d_d[id(h)]
                if id(h) in saved_t_d:
                    for d_k, v_k in saved_t_d[id(h)].items():
                        h.setdefault('tails', {})[d_k] = max(v_k, h.get('tails', {}).get(d_k, 0))

    # Detached opposing slim stem recovery on two-voice staves: when a photocopy break detaches
    # the opposite-direction unison stem (e.g. a flagged downward eighth stem starting ~1*sp below
    # an up-stem unison notehead), attach the slim stroke and re-read its flag/beam cleanly.
    if crisp_engraved_page and heads and layers.get('strokes'):
        _opp_staves: set[int] = set()
        _by_st_opp: dict[int, list[dict]] = {}
        for _ho in heads:
            _by_st_opp.setdefault(int(_ho['staff']), []).append(_ho)
        for _st_i, _sho in _by_st_opp.items():
            _sto = staves[_st_i]
            _spo = float(_sto.get('space') or space)
            _upso = [float(o['cx']) for o in _sho if any(s['direction'] == 'up' for s in o.get('stems') or ())]
            _dnso = [float(o['cx']) for o in _sho if any(s['direction'] == 'down' for s in o.get('stems') or ())]
            if len(_upso) < 4 or len(_dnso) < 4:
                continue
            if sum(1 for ux in _upso if any(abs(ux - dx) <= 1.2 * _spo for dx in _dnso)) < 4:
                continue
            _bxs_o = sorted(float(bx) for bx in bars.get(_st_i, ()))
            _owned_stms = [
                (float(s['x']), min(float(o['cy']), float(s['end'])), max(float(o['cy']), float(s['end'])))
                for o in _sho for s in (o.get('stems') or ())
            ]
            for _ho in _sho:
                if _ho.get('hollow') or len(_ho.get('stems') or ()) != 1:
                    continue
                _cur_dir = _ho['stems'][0]['direction']
                _opp_dir = 'down' if _cur_dir == 'up' else 'up'
                _cxo, _cyo = float(_ho['cx']), float(_ho['cy'])
                if any(o is not _ho and abs(float(o['cx']) - _cxo) <= 0.85 * _spo
                       and any(s['direction'] == _opp_dir for s in o.get('stems') or ()) for o in _sho):
                    continue
                _bl = max((bx for bx in _bxs_o if bx < _cxo), default=float(_sto['x0']))
                _br = min((bx for bx in _bxs_o if bx > _cxo), default=float(_sto['x1']))
                if not any(_bl < float(o['cx']) < _br and any(s['direction'] == _opp_dir for s in o.get('stems') or ())
                           for o in _sho):
                    continue
                _best_sk = None
                for _sk in layers['strokes']:
                    if not _sk.get('slim'):
                        continue
                    _sxo = float(_sk['x'])
                    _dxo = _sxo - _cxo
                    _sy0, _sy1 = int(_sk['y0']), int(_sk['y1'])
                    _sleno = _sy1 - _sy0 + 1
                    if _sleno < 1.35 * _spo:
                        continue
                    if any(abs(_sxo - bx) <= 0.35 * _spo for bx in _bxs_o):
                        continue
                    if any(abs(_sxo - ox) <= 0.35 * _spo and _sy0 <= oy1 + 4 and _sy1 >= oy0 - 4
                           for ox, oy0, oy1 in _owned_stms):
                        continue
                    if any(j != _st_i and m['system'] == _sto['system'] and _sy0 <= m['rows'][4] and _sy1 >= m['rows'][0]
                           for j, m in enumerate(staves)):
                        continue
                    if _opp_dir == 'down':
                        if not (-0.68 * _spo <= _dxo <= -0.22 * _spo):
                            continue
                        if not (_cyo + 0.35 * _spo <= _sy0 <= _cyo + 1.35 * _spo):
                            continue
                        if _sy1 - _cyo < 2.2 * _spo:
                            continue
                        if any(o is not _ho and abs(float(o['cx']) - _sxo) <= 0.85 * _spo
                               and o['y0'] - 0.25 * _spo <= _sy0 <= o['y1'] + 0.25 * _spo for o in _sho):
                            continue
                        _dist_o = abs(_dxo + 0.48 * _spo) + (_sy0 - _cyo)
                        if _best_sk is None or _dist_o < _best_sk[0]:
                            _best_sk = (_dist_o, int(round(_sxo)), _sy1)
                    else:
                        if not (0.22 * _spo <= _dxo <= 0.68 * _spo):
                            continue
                        if not (_cyo - 1.35 * _spo <= _sy1 <= _cyo - 0.35 * _spo):
                            continue
                        if _cyo - _sy0 < 2.2 * _spo:
                            continue
                        if any(o is not _ho and abs(float(o['cx']) - _sxo) <= 0.85 * _spo
                               and o['y0'] - 0.25 * _spo <= _sy1 <= o['y1'] + 0.25 * _spo for o in _sho):
                            continue
                        _dist_o = abs(_dxo - 0.48 * _spo) + (_cyo - _sy1)
                        if _best_sk is None or _dist_o < _best_sk[0]:
                            _best_sk = (_dist_o, int(round(_sxo)), _sy0)
                if _best_sk is not None:
                    _, _sxf, _eyf = _best_sk
                    _ho['stems'].append({'direction': _opp_dir, 'x': _sxf, 'end': _eyf, 'length': float(abs(_cyo - _eyf))})
                    _owned_stms.append((float(_sxf), min(_cyo, float(_eyf)), max(_cyo, float(_eyf))))
                    _opp_staves.add(_st_i)
        if _opp_staves:
            _sub_o = [h for h in heads if h['staff'] in _opp_staves]
            _saved_to = {id(h): dict(h.get('tails') or {}) for h in _sub_o}
            count_tails(layers, _sub_o)
            for h in _sub_o:
                if id(h) in _saved_to:
                    for d_k, v_k in _saved_to[id(h)].items():
                        h.setdefault('tails', {})[d_k] = max(v_k, h.get('tails', {}).get(d_k, 0))

    # Re-run triplet detection on systems with newly added HandDetNet heads (since line 1315 ran before HandDetNet).
    if heads and not crisp_engraved_page and any(h.get('from_handdet') for h in heads):
        _hd_trip_sys = {staves[int(h['staff'])]['system'] for h in heads if h.get('from_handdet')}
        _hd_trip_sub = [h for h in heads if staves[int(h['staff'])]['system'] in _hd_trip_sys]
        _seen_tr = {(round(float(b['x0'])), round(float(b['x1'])), round(float(b['y']))) for b in triplets}
        for _tb in mark_triplets(layers, _hd_trip_sub):
            _tk = (round(float(_tb['x0'])), round(float(_tb['x1'])), round(float(_tb['y'])))
            if _tk not in _seen_tr:
                _seen_tr.add(_tk)
                triplets.append(_tb)

    # Never let staff_columns() silently drop a confirmed filled notehead on handwritten/faint-photocopy scans
    # merely because its thin vertical stem faded or broke into 2-3 dashes (e.g. wedding-come-bless Soprano E4).
    if heads and not crisp_engraved_page:
        grey_fs = layers.get('grey')
        paper_fs = float(np.percentile(grey_fs[::9, ::9], 85)) if (grey_fs is not None and grey_fs.size > 100) else 255.0
        bh_fs, bw_fs = layers['bare'].shape
        for h in heads:
            if h['hollow'] or h.get('stems'):
                continue
            nn_fs = h.get('notenet')
            sym_fs = h.get('symnet')
            p_fil_nn = float(nn_fs['kind'][0]) if nn_fs is not None else 0.0
            p_fp_nn = float(nn_fs['kind'][3]) if nn_fs is not None else 0.0
            p_fil_sym = float(sym_fs[0]) if sym_fs is not None else 0.0
            if not ((p_fil_nn >= 0.80 and p_fp_nn <= 0.08) or (p_fil_sym >= 0.85 and p_fp_nn <= 0.15)):
                continue
            st_i = int(h['staff'])
            sp_fs = float(staves[st_i].get('space') or space)
            cx_fs, cy_fs = float(h['cx']), float(h['cy'])
            same_col = [o for o in heads if o is not h and o['staff'] == st_i and o.get('stems')
                        and abs(float(o['cx']) - cx_fs) <= 0.65 * sp_fs]
            d_v = None
            if same_col:
                if any(float(o['place']) < float(h['place']) - 0.5 and any(s['direction'] == 'down' for s in o['stems'])
                       for o in same_col):
                    d_v = 'up'
                elif any(float(o['place']) > float(h['place']) + 0.5 and any(s['direction'] == 'up' for s in o['stems'])
                         for o in same_col):
                    d_v = 'down'
            if d_v is None and grey_fs is not None:
                rx_u = int(np.clip(round(float(h['x1'])), 2, bw_fs - 3))
                rx_d = int(np.clip(round(float(h['x0'])), 2, bw_fs - 3))
                y_u0 = max(0, int(round(cy_fs - 3.0 * sp_fs)))
                y_u1 = max(y_u0 + 1, int(round(cy_fs - 0.5 * sp_fs)))
                y_d0 = min(bh_fs - 1, int(round(cy_fs + 0.5 * sp_fs)))
                y_d1 = min(bh_fs, int(round(cy_fs + 3.0 * sp_fs)))
                up_dark = float((grey_fs[y_u0:y_u1, rx_u - 2:rx_u + 3].min(axis=1) < paper_fs - 25.0).mean()) if y_u1 > y_u0 + 4 else 0.0
                dn_dark = float((grey_fs[y_d0:y_d1, rx_d - 2:rx_d + 3].min(axis=1) < paper_fs - 25.0).mean()) if y_d1 > y_d0 + 4 else 0.0
                if up_dark >= dn_dark + 0.12:
                    d_v = 'up'
                elif dn_dark >= up_dark + 0.12:
                    d_v = 'down'
            if d_v is None:
                d_v = 'up' if float(h['place']) < 0 else 'down'
            sx_v = int(round(float(h['x1']) if d_v == 'up' else float(h['x0'])))
            ey_v = int(round(cy_fs - 2.3 * sp_fs if d_v == 'up' else cy_fs + 2.3 * sp_fs))
            h['stems'] = [{'direction': d_v, 'x': sx_v, 'end': ey_v, 'length': 2.3 * sp_fs, 'lost': True}]
            if not _printed_photocopy_page and nn_fs is not None and float(nn_fs['flags'][1]) >= 0.85 and float(nn_fs['flags'][0]) <= 0.10:
                h.setdefault('tails', {})[d_v] = 1

    # Suppress same-stem same-side adjacent-step ledger-line duplicates: two real chord noteheads a 2nd
    # apart on one stem must sit on OPPOSITE sides of the stem (|dx| >= 0.70*sp); stacked heads within
    # 0.45*sp horizontally and <= 1.35 steps vertically on the same stem are a ledger-line/stem T-junction ghost.
    if len(heads) >= 2:
        drop_dup: set[int] = set()
        for i in range(len(heads)):
            if i in drop_dup:
                continue
            hi = heads[i]
            if not hi.get('stems'):
                continue
            st_i = hi['staff']
            sp_i = float(staves[st_i].get('space') or space)
            for j in range(i + 1, len(heads)):
                if j in drop_dup:
                    continue
                hj = heads[j]
                if hj['staff'] != st_i or not hj.get('stems'):
                    continue
                in_staff_hd_dup = (
                    not crisp_engraved_page
                    and bool(hi.get('from_handdet')) != bool(hj.get('from_handdet'))
                    and bool(hi.get('hollow')) == bool(hj.get('hollow'))
                    and abs(float(hi['cx']) - float(hj['cx'])) <= 0.35 * sp_i
                    and abs(float(hi['place']) - float(hj['place'])) <= 0.85
                )
                same_side_hol_2nd = (
                    not crisp_engraved_page
                    and bool(hi.get('hollow')) and bool(hj.get('hollow'))
                    and len(hi.get('stems') or ()) == 1 and len(hj.get('stems') or ()) == 1
                    and hi['stems'][0]['direction'] == hj['stems'][0]['direction']
                    and abs(float(hi['stems'][0]['x']) - float(hj['stems'][0]['x'])) <= 0.18 * sp_i
                    and abs(float(hi['stems'][0]['end']) - float(hj['stems'][0]['end'])) <= 0.18 * sp_i
                    and abs(float(hi['cx']) - float(hj['cx'])) <= 0.25 * sp_i
                    and abs(float(hi['place']) - float(hj['place'])) <= 1.60
                )
                same_side_fil_2nd = (
                    not crisp_engraved_page
                    and not hi.get('hollow') and not hj.get('hollow')
                    and len(hi.get('stems') or ()) == 1 and len(hj.get('stems') or ()) == 1
                    and hi['stems'][0]['direction'] == hj['stems'][0]['direction']
                    and abs(float(hi['stems'][0]['x']) - float(hj['stems'][0]['x'])) <= 0.18 * sp_i
                    and abs(float(hi['cx']) - float(hj['cx'])) <= 0.25 * sp_i
                    and abs(float(hi['place']) - float(hj['place'])) <= 1.25
                )
                if abs(float(hi['place'])) < 5.0 and abs(float(hj['place'])) < 5.0 and not in_staff_hd_dup and not same_side_hol_2nd and not same_side_fil_2nd:
                    continue
                if abs(float(hi['cx']) - float(hj['cx'])) > 0.45 * sp_i:
                    continue
                dpl = abs(float(hi['place']) - float(hj['place']))
                if dpl > (1.60 if same_side_hol_2nd else 1.35):
                    continue
                shared_stem = any(
                    si['direction'] == sj['direction'] and abs(float(si['x']) - float(sj['x'])) <= 0.35 * sp_i
                    for si in hi['stems'] for sj in hj['stems']
                )
                if not shared_stem:
                    continue
                if in_staff_hd_dup and abs(float(hi['place'])) < 5.0 and abs(float(hj['place'])) < 5.0:
                    if hj.get('from_handdet'):
                        drop_dup.add(j)
                    else:
                        drop_dup.add(i)
                        break
                    continue
                if same_side_hol_2nd:
                    opp_dir_h = 'down' if hi['stems'][0]['direction'] == 'up' else 'up'

                    def _hol_2nd_rank(h_cand: dict) -> tuple[int, int, float]:
                        opp_clash = any(
                            o is not hi and o is not hj and o['staff'] == st_i
                            and abs(float(o['cx']) - float(h_cand['cx'])) <= 0.30 * sp_i
                            and abs(float(o['place']) - float(h_cand['place'])) <= 1.30
                            and any(os_k['direction'] == opp_dir_h for os_k in (o.get('stems') or ()))
                            for o in heads
                        )
                        pl_c = float(h_cand['place'])
                        other_h = hj if h_cand is hi else hi
                        is_inner_ledg = (
                            abs(pl_c) >= 5.8 and abs(pl_c - round(pl_c)) <= 0.25 and int(round(abs(pl_c))) % 2 == 0
                            and ((pl_c > 0 and float(other_h['place']) >= pl_c + 0.55)
                                 or (pl_c < 0 and float(other_h['place']) <= pl_c - 0.55))
                        )
                        nn_c = h_cand.get('notenet')
                        sym_c = h_cand.get('symnet')
                        nn_sc = (float(nn_c['kind'][1]) - float(nn_c['kind'][3])) if nn_c is not None else 0.5
                        sym_sc = float(sym_c[1]) if sym_c is not None else 0.5
                        return (0 if opp_clash else 1, 0 if is_inner_ledg else 1, nn_sc + 0.35 * sym_sc)

                    if _hol_2nd_rank(hi) >= _hol_2nd_rank(hj):
                        drop_dup.add(j)
                    else:
                        drop_dup.add(i)
                        break
                    continue
                def _dup_score(h_cand: dict) -> float:
                    nn_c = h_cand.get('notenet')
                    sc = float(nn_c['kind'][:3].max()) if nn_c is not None else 0.5
                    pl_c = abs(float(h_cand['place']))
                    # Outside the staff, the ledger-line T-junction always lies closer to the staff than the notehead.
                    if pl_c >= 5.5 and abs(pl_c - round(pl_c)) <= 0.35 and int(round(pl_c)) % 2 == 1:
                        sc += 0.08
                    return sc
                if _dup_score(hi) >= _dup_score(hj):
                    drop_dup.add(j)
                else:
                    drop_dup.add(i)
                    break
        if drop_dup:
            heads = [h for idx_h, h in enumerate(heads) if idx_h not in drop_dup]
        # Drop tiny zero-hole stem-junction hollow crumbs (<0.85*sp wide, <0.72*sp high, area < 0.50)
        # sitting inside an already-complete 2-voice (up + down) full-sized chord column.
        drop_crumb: set[int] = set()
        for idx_c, hc in (enumerate(heads) if (_printed_photocopy_page and _page_thick_sp >= 0.225) else ()):
            if not hc.get('hollow') or hc.get('from_handdet') or float(hc.get('hole', 0.0) or 0.0) > 0.01:
                continue
            st_c = int(hc['staff'])
            sp_c = float(staves[st_c].get('space') or space)
            if (float(hc['x1']) - float(hc['x0'])) >= 0.85 * sp_c or (float(hc['y1']) - float(hc['y0'])) >= 0.72 * sp_c:
                continue
            alt_c = hc.get('alt')
            if alt_c is None or float(alt_c.get('area', 1.0)) >= 0.50:
                continue
            mates_c = [
                o for k_o, o in enumerate(heads)
                if k_o != idx_c and k_o not in drop_crumb and o['staff'] == st_c
                and abs(float(o['cx']) - float(hc['cx'])) <= 0.50 * sp_c
                and (float(o['x1']) - float(o['x0'])) >= 0.98 * sp_c
                and float((o.get('alt') or {}).get('area', 1.0)) >= 0.68
            ]
            if (len(mates_c) >= 2
                    and any(any(s['direction'] == 'up' for s in (o.get('stems') or ())) for o in mates_c)
                    and any(any(s['direction'] == 'down' for s in (o.get('stems') or ())) for o in mates_c)):
                drop_crumb.add(idx_c)
        if drop_crumb:
            heads = [h for idx_h, h in enumerate(heads) if idx_h not in drop_crumb]
        # Suppress phantom noteheads overlapping confirmed paired mid-score time-signature boxes, and
        # top-line fermatas misread as stemless whole notes above a sustained final chord when >= 2 sibling
        # staves in the same system column carry detected fermatas.
        if _printed_photocopy_page and TIMES and any(any(sg.get('paired_mid') for sg in sgs) for sgs in times.values()):
            heads = [
                ht for ht in heads
                if not (
                    abs(float(ht['place'])) <= 5.6
                    and any(
                        sg.get('paired_mid')
                        and float(sg['x0']) - 0.20 * float(staves[int(ht['staff'])].get('space') or space)
                        <= float(ht['cx'])
                        <= float(sg['x1']) + 0.20 * float(staves[int(ht['staff'])].get('space') or space)
                        for sg in times.get(int(ht['staff']), ())
                    )
                )
            ]
        if _printed_photocopy_page and holds:
            drop_ferm_blob: set[int] = set()
            for idx_f, hf in enumerate(heads):
                if not hf.get('hollow') or hf.get('stems') or float(hf['place']) < 3.5:
                    continue
                st_f = int(hf['staff'])
                sys_f = staves[st_f]['system']
                sp_f = float(staves[st_f].get('space') or space)
                if not any(
                    o is not hf and o['staff'] == st_f and o.get('hollow')
                    and abs(float(o['cx']) - float(hf['cx'])) <= 0.60 * sp_f
                    and float(hf['place']) - float(o['place']) >= 6.0
                    for o in heads
                ):
                    continue
                sib_holds: set[int] = set()
                for hd in holds:
                    hx_hd = float(hd.get('x', 0.5 * (float(hd.get('x0', 0.0)) + float(hd.get('x1', 0.0)))))
                    if abs(hx_hd - float(hf['cx'])) > 1.35 * sp_f:
                        continue
                    best_sh: tuple[float, int] | None = None
                    for sj, st_j in enumerate(staves):
                        if st_j['system'] != sys_f:
                            continue
                        r0_j, r4_j = float(st_j['rows'][0]), float(st_j['rows'][4])
                        if bool(hd.get('dome', True)):
                            hb_j = float(hd.get('bottom', r0_j))
                            if not (r0_j - 6.0 * sp_f <= hb_j <= r4_j + 1.5 * sp_f):
                                continue
                            vg_j = abs(r0_j - hb_j)
                        else:
                            ht_j = float(hd.get('top', r4_j))
                            if not (r0_j - 1.5 * sp_f <= ht_j <= r4_j + 6.0 * sp_f):
                                continue
                            vg_j = abs(ht_j - r4_j)
                        if best_sh is None or vg_j < best_sh[0]:
                            best_sh = (vg_j, sj)
                    if best_sh is not None and best_sh[1] != st_f:
                        sib_holds.add(best_sh[1])
                if len(sib_holds) >= 2:
                    drop_ferm_blob.add(idx_f)
            if drop_ferm_blob:
                heads = [h for idx_h, h in enumerate(heads) if idx_h not in drop_ferm_blob]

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

    # Unbroken grand-staff barline strokes: a continuous vertical stroke spanning from the top line of
    # one staff across the inter-staff gap down to the bottom line of the next staff in the same system
    # is always a true system barline (never a note stem).
    by_sys_b: dict[int, list[int]] = {}
    for si_b, st_b in enumerate(staves):
        by_sys_b.setdefault(int(st_b['system']), []).append(si_b)
    for sys_st_ids in by_sys_b.values():
        if len(sys_st_ids) < 2:
            continue
        for si_a, si_b in zip(sys_st_ids, sys_st_ids[1:]):
            st_a, st_b = staves[si_a], staves[si_b]
            sp_ab = 0.5 * (float(st_a.get('space') or space) + float(st_b.get('space') or space))
            y_top_a = float(st_a['rows'][0]) + 0.5 * sp_ab
            y_bot_b = float(st_b['rows'][4]) - 0.5 * sp_ab
            x_min_ab = max(ends[si_a], ends[si_b]) + 0.5 * sp_ab
            x_max_ab = min(float(st_a['x1']), float(st_b['x1'])) - 0.5 * sp_ab
            for sk in layers.get('strokes') or ():
                sx_k = float(sk['x'])
                if not (x_min_ab < sx_k < x_max_ab):
                    continue
                if float(sk['y0']) <= y_top_a and float(sk['y1']) >= y_bot_b:
                    for si_u in (si_a, si_b):
                        if not any(abs(sx_k - bx) <= 0.85 * sp_ab for bx in bars.get(si_u, ())):
                            bars[si_u] = sorted(bars.get(si_u, []) + [sx_k])

    # Cross-staff within-system barline synchronization: in multi-staff systems, barlines span all staves
    # vertically (modulo slight scan tilt). Propagate interior barlines confirmed by sibling staves when
    # vertical ink confirms the barline on a missing staff, and suppress single-staff orphan interior bars
    # on 3+/4-staff systems that have zero ink support on any sibling staff.
    ink_bar = layers['ink']
    bh_b, bw_b = ink_bar.shape
    for sys_st_ids in by_sys_b.values():
        n_sys = len(sys_st_ids)
        if n_sys < 2:
            continue
        # Gather interior barlines from all staves in this system and cluster horizontally within 1.0*space.
        all_pts: list[tuple[float, int]] = []
        for si_b in sys_st_ids:
            st_b = staves[si_b]
            for bx in bars.get(si_b, []):
                if ends[si_b] + 0.5 * space < bx < float(st_b['x1']) - 0.6 * space:
                    all_pts.append((float(bx), si_b))
        all_pts.sort(key=lambda t: t[0])
        clusters: list[list[tuple[float, int]]] = []
        for bx, si_b in all_pts:
            if clusters and bx - clusters[-1][-1][0] <= 1.0 * space and all(s != si_b for _, s in clusters[-1]):
                clusters[-1].append((bx, si_b))
            else:
                clusters.append([(bx, si_b)])

        def _bar_col_cov(si_t: int, x_est: float) -> tuple[float, float]:
            st_t = staves[si_t]
            sp_t = float(st_t.get('space') or space)
            r0 = max(0, int(round(float(st_t['rows'][0]))))
            r4 = min(bh_b - 1, int(round(float(st_t['rows'][4]))))
            if r4 <= r0 + 4:
                return 0.0, x_est
            _rad_bc = 1.00 if _printed_photocopy_page else 0.75
            c0 = max(0, int(round(x_est - _rad_bc * sp_t)))
            c1 = min(bw_b, int(round(x_est + _rad_bc * sp_t)) + 1)
            if c1 <= c0:
                return 0.0, x_est
            sh_t = [h for h in heads if h['staff'] == si_t]
            stems_t = [float(s['x']) for h in sh_t for s in h.get('stems', ())]
            sub = ink_bar[r0:r4 + 1, c0:c1] > 0
            # Allow +/-1 px (or +/-2 px on handwritten/photocopy scans) horizontal jitter for tilted barlines.
            _dk_w = 3 if (crisp_engraved_page or n_sys != 2) else 5
            col_cov = cv2.dilate(sub.astype(np.uint8), np.ones((1, _dk_w), np.uint8)).mean(axis=0)
            best_c = 0.0
            best_x = x_est
            for k_c in range(c1 - c0):
                gx = float(c0 + k_c)
                if _printed_photocopy_page:
                    if any(
                        max(float(h['x0']) - 0.22 * sp_t, float(h['cx']) - 0.90 * sp_t)
                        <= gx
                        <= min(float(h['x1']) + 0.22 * sp_t, float(h['cx']) + 0.90 * sp_t)
                        for h in sh_t
                    ):
                        continue
                elif any(float(h['x0']) - 0.22 * sp_t <= gx <= float(h['x1']) + 0.22 * sp_t for h in sh_t):
                    continue
                if any(abs(gx - sx) <= 0.42 * sp_t for sx in stems_t):
                    continue
                cv_v = float(col_cov[k_c])
                if cv_v > best_c:
                    best_c = cv_v
                    best_x = gx
            return best_c, best_x

        for cl in clusters:
            present_s = {s for _, s in cl}
            if len(cl) == 1 and n_sys >= 3:
                # Rule 2: Suppress single-staff orphan barline on 3+/4-staff systems if zero siblings show vertical ink;
                # otherwise, when missing siblings exhibit solid unobstructed barline ink (>= 0.90), propagate cleanly.
                bx_o, si_o = cl[0]
                sib_covs = [(s_other, *_bar_col_cov(s_other, bx_o)) for s_other in sys_st_ids if s_other != si_o]
                if not any(cov >= 0.72 for _, cov, _ in sib_covs):
                    bars[si_o] = [x for x in bars.get(si_o, []) if abs(x - bx_o) > 1e-3]
                    continue
                strong_sibs = [
                    (s_other, best_x) for s_other, cov, best_x in sib_covs
                    if cov >= 0.90
                    and ends[s_other] + 0.5 * space < best_x < float(staves[s_other]['x1']) - 0.5 * space
                    and not any(abs(best_x - cx) <= 1.2 * space for cx in bars.get(s_other, []))
                ]
                if len(strong_sibs) >= max(1, n_sys - 2):
                    for s_other, best_x in strong_sibs:
                        bars[s_other] = sorted(bars.get(s_other, []) + [best_x])
                continue
            if (n_sys == 2 and len(cl) == 1) or (n_sys >= 3 and len(cl) >= 2):
                # Rule 1: Linear-tilt estimate of barline x on missing sibling staves (strictly clear of stems/heads).
                ys_c = np.array([float(staves[s]['rows'][2]) for _, s in cl], dtype=np.float64)
                xs_c = np.array([bx for bx, _ in cl], dtype=np.float64)
                if len(cl) >= 2 and float(ys_c.max() - ys_c.min()) > 10.0:
                    slope, intercept = np.polyfit(ys_c, xs_c, 1)
                elif (not crisp_engraved_page) and n_sys == 2 and len(cl) == 1:
                    # Estimate system tilt dx from multi-staff barline clusters already matched on this 2-staff system.
                    _p_si = cl[0][1]
                    _o_si = [s for s in sys_st_ids if s != _p_si][0]
                    _dxs_sys = [
                        dict((s, bx) for bx, s in c_k)[_o_si] - dict((s, bx) for bx, s in c_k)[_p_si]
                        for c_k in clusters if len(c_k) == 2
                    ]
                    _dy_sys = float(staves[_o_si]['rows'][2]) - float(staves[_p_si]['rows'][2])
                    if _dxs_sys and abs(_dy_sys) > 10.0:
                        slope = float(np.median(_dxs_sys)) / _dy_sys
                        intercept = float(xs_c[0]) - slope * float(ys_c[0])
                    else:
                        slope, intercept = 0.0, float(xs_c.mean())
                else:
                    slope, intercept = 0.0, float(xs_c.mean())
                for si_m in sys_st_ids:
                    if si_m in present_s:
                        continue
                    x_est = float(slope * float(staves[si_m]['rows'][2]) + intercept)
                    if not (ends[si_m] + 0.5 * space < x_est < float(staves[si_m]['x1']) - 0.5 * space):
                        continue
                    if any(abs(x_est - cx) <= 1.2 * space for cx in bars.get(si_m, [])):
                        continue
                    cov, best_x = _bar_col_cov(si_m, x_est)
                    _has_cross_sk = False
                    if n_sys == 2 and not crisp_engraved_page and len(cl) == 1:
                        _si_p, _bx_p = cl[0][1], float(cl[0][0])
                        _st_p, _st_m = staves[_si_p], staves[si_m]
                        _sp_xm = float(_st_m.get('space') or space)
                        for _sk in layers.get('strokes') or ():
                            if abs(float(_sk['x']) - _bx_p) > 0.65 * _sp_xm:
                                continue
                            if _si_p < si_m and float(_sk['y0']) <= float(_st_p['rows'][4]) and float(_sk['y1']) >= float(_st_m['rows'][1]):
                                _has_cross_sk = True
                                break
                            if _si_p > si_m and float(_sk['y1']) >= float(_st_p['rows'][0]) and float(_sk['y0']) <= float(_st_m['rows'][3]):
                                _has_cross_sk = True
                                break
                    need_cov = (0.78 if _has_cross_sk else 0.90) if n_sys == 2 else (0.72 if len(cl) == 2 else 0.55)
                    unanimous_open = (n_sys >= 3 and len(cl) >= n_sys - 1
                                      and not any(float(h['x0']) <= x_est <= float(h['x1'])
                                                  for h in heads if h['staff'] == si_m))
                    if cov >= need_cov:
                        bars[si_m] = sorted(bars.get(si_m, []) + [best_x])
                    elif unanimous_open:
                        bars[si_m] = sorted(bars.get(si_m, []) + [best_x if cov >= 0.35 else x_est])

    # Drop phantom noteheads sitting directly on a confirmed multi-staff system barline (e.g. time-signature digit
    # or barline smudge whose center and sole stem coincide with the barline itself).
    if len(heads) >= 2:
        _multi_sys_bars: dict[int, list[float]] = {}
        for _sys_st_ids_mb in by_sys_b.values():
            if len(_sys_st_ids_mb) < 2:
                continue
            for _si_mb in _sys_st_ids_mb:
                _sp_mb = float(staves[_si_mb].get('space') or space)
                _shared_bxs = [
                    bx for bx in bars.get(_si_mb, ())
                    if any(
                        _sj_mb != _si_mb
                        and any(abs(bx - obx) <= 0.90 * _sp_mb for obx in bars.get(_sj_mb, ()))
                        for _sj_mb in _sys_st_ids_mb
                    )
                ]
                if _shared_bxs:
                    _multi_sys_bars[_si_mb] = _shared_bxs
        if _multi_sys_bars:
            heads = [
                _h_mb for _h_mb in heads
                if not (
                    int(_h_mb['staff']) in _multi_sys_bars
                    and len(_h_mb.get('stems') or ()) == 1
                    and (
                        _h_mb.get('from_handdet')
                        or abs(float(_h_mb['stems'][0]['end']) - float(_h_mb['cy']))
                        >= 5.5 * float(staves[int(_h_mb['staff'])].get('space') or space)
                    )
                    and any(
                        (
                            abs(float(_h_mb['cx']) - _sbx) <= 0.30 * float(staves[int(_h_mb['staff'])].get('space') or space)
                            and abs(float(_h_mb['stems'][0]['x']) - _sbx) <= 0.35 * float(staves[int(_h_mb['staff'])].get('space') or space)
                        )
                        or (
                            _h_mb.get('from_handdet')
                            and float(_h_mb.get('handdet_prob', 1.0)) < 0.60
                            and _h_mb.get('symnet') is not None
                            and float(_h_mb['symnet'][:4].sum()) < 0.25
                            and abs(float(_h_mb['cx']) - _sbx) <= 0.50 * float(staves[int(_h_mb['staff'])].get('space') or space)
                            and abs(float(_h_mb['stems'][0]['x']) - _sbx) <= 0.25 * float(staves[int(_h_mb['staff'])].get('space') or space)
                        )
                        for _sbx in _multi_sys_bars[int(_h_mb['staff'])]
                    )
                )
            ]

    # Split duplicated opposing stems on stacked 3rd/4th chord pairs: when two vertically stacked heads
    # in the same column both grabbed the exact same up-stem AND the exact same down-stem, the upper head
    # owns the up-stem (Voice 1) and the lower head owns the down-stem (Voice 2).
    if len(heads) >= 2:
        for _i_ds, _h1_ds in enumerate(heads):
            if len(_h1_ds.get('stems') or ()) != 2:
                continue
            _dirs1 = {s['direction'] for s in _h1_ds['stems']}
            if _dirs1 != {'up', 'down'}:
                continue
            _sp_ds = float(staves[_h1_ds['staff']].get('space') or space)
            for _h2_ds in heads[_i_ds + 1:]:
                if _h2_ds['staff'] != _h1_ds['staff'] or bool(_h2_ds.get('hollow')) != bool(_h1_ds.get('hollow')):
                    continue
                if len(_h2_ds.get('stems') or ()) != 2 or {s['direction'] for s in _h2_ds['stems']} != {'up', 'down'}:
                    continue
                if abs(float(_h1_ds['cx']) - float(_h2_ds['cx'])) > 0.55 * _sp_ds:
                    continue
                if abs(float(_h1_ds['place']) - float(_h2_ds['place'])) < 1.35:
                    continue
                _u1 = next(s for s in _h1_ds['stems'] if s['direction'] == 'up')
                _d1 = next(s for s in _h1_ds['stems'] if s['direction'] == 'down')
                _u2 = next(s for s in _h2_ds['stems'] if s['direction'] == 'up')
                _d2 = next(s for s in _h2_ds['stems'] if s['direction'] == 'down')
                if abs(float(_u1['x']) - float(_u2['x'])) <= 0.30 * _sp_ds and abs(float(_d1['x']) - float(_d2['x'])) <= 0.30 * _sp_ds:
                    _hi_ds, _lo_ds = (_h1_ds, _h2_ds) if float(_h1_ds['place']) > float(_h2_ds['place']) else (_h2_ds, _h1_ds)
                    _hi_ds['stems'] = [s for s in _hi_ds['stems'] if s['direction'] == 'up']
                    _lo_ds['stems'] = [s for s in _lo_ds['stems'] if s['direction'] == 'down']
                    if _hi_ds.get('tails'):
                        _hi_ds['tails'] = {k: v for k, v in _hi_ds['tails'].items() if k == 'up'}
                    if _lo_ds.get('tails'):
                        _lo_ds['tails'] = {k: v for k, v in _lo_ds['tails'].items() if k == 'down'}
                    break

    # Recover tie-crossed multi-staff barlines on ruler-aligned pages: when every other system on a 3+ system
    # page shares an aligned interior barline column at x_p AND every staff of the remaining multi-staff system
    # simultaneously shows >= 0.95 unobstructed vertical ink coverage (with >= 65% slim barline rows <= 0.38*sp),
    # restore that tie-crossed barline across the system.
    if len(by_sys_b) >= 3:
        _page_bxs = sorted(
            (float(bx), int(st_pb['system']))
            for si_pb, st_pb in enumerate(staves)
            for bx in bars.get(si_pb, ())
            if ends[si_pb] + 1.5 * space < bx < float(st_pb['x1']) - 1.5 * space
        )
        _page_cols: list[list[tuple[float, int]]] = []
        for _bx_p, _sy_p in _page_bxs:
            if _page_cols and _bx_p - _page_cols[-1][-1][0] <= 0.9 * space:
                _page_cols[-1].append((_bx_p, _sy_p))
            else:
                _page_cols.append([(_bx_p, _sy_p)])
        _need_sys = len(by_sys_b) - 1
        for _pcol in _page_cols:
            if len(_pcol) < 2 * _need_sys or len({sy for _, sy in _pcol}) < _need_sys:
                continue
            _x_ref = float(np.median([bx for bx, _ in _pcol]))
            for _sys_ids in by_sys_b.values():
                if len(_sys_ids) < 2:
                    continue
                if any(abs(bx - _x_ref) <= 2.4 * space for _si in _sys_ids for bx in bars.get(_si, ())):
                    continue
                _hits_tc: list[tuple[int, float]] = []
                for _si in _sys_ids:
                    _st_i = staves[_si]
                    _sp_i = float(_st_i.get('space') or space)
                    if not (ends[_si] + 1.5 * _sp_i < _x_ref < float(_st_i['x1']) - 1.5 * _sp_i):
                        break
                    _sh_i = [h for h in heads if h['staff'] == _si]
                    _stms_i = [float(s['x']) for h in _sh_i for s in (h.get('stems') or ())]
                    _r0_i = max(0, int(round(float(_st_i['rows'][0]))))
                    _r4_i = min(bh_b - 1, int(round(float(_st_i['rows'][4]))))
                    _c0_i = max(0, int(round(_x_ref - 0.85 * _sp_i)))
                    _c1_i = min(bw_b, int(round(_x_ref + 0.85 * _sp_i)) + 1)
                    if _r4_i <= _r0_i + 4 or _c1_i <= _c0_i + 2:
                        break
                    _sub_i = (ink_bar[_r0_i:_r4_i + 1, _c0_i:_c1_i] > 0).astype(np.uint8)
                    _cov_arr = cv2.dilate(_sub_i, np.ones((1, 3), np.uint8)).mean(axis=0)
                    _best_k = None
                    for _kc in range(_c1_i - _c0_i):
                        _gx = float(_c0_i + _kc)
                        if float(_cov_arr[_kc]) < 0.95:
                            continue
                        if any(float(h['x0']) - 0.22 * _sp_i <= _gx <= float(h['x1']) + 0.22 * _sp_i for h in _sh_i):
                            continue
                        if any(abs(_gx - sx) <= 0.42 * _sp_i for sx in _stms_i):
                            continue
                        _xi = int(round(_gx))
                        _max_run = max(5, int(round(0.38 * _sp_i)))
                        _w0 = max(0, _xi - _max_run)
                        _w1 = min(bw_b, _xi + _max_run + 1)
                        _slim_sh = float(((ink_bar[_r0_i:_r4_i + 1, _w0:_w1] > 0).sum(axis=1) <= _max_run).mean())
                        if _slim_sh < 0.65:
                            continue
                        if _best_k is None or float(_cov_arr[_kc]) > _best_k[0]:
                            _best_k = (float(_cov_arr[_kc]), _gx)
                    if _best_k is None:
                        break
                    _hits_tc.append((_si, _best_k[1]))
                if len(_hits_tc) == len(_sys_ids) and (max(x for _, x in _hits_tc) - min(x for _, x in _hits_tc)) <= 0.75 * space:
                    for _si, _gx in _hits_tc:
                        bars[_si] = sorted(bars.get(_si, []) + [_gx])

    # Rescue tie-crossed full-system grand/choral barlines on 2-staff systems where a continuous slim vertical
    # barline spans Treble rows[0]..rows[4], bridges >= 75% of the inter-staff gap, AND spans Bass rows[0]..rows[4]
    # (no note stem or letter ever spans continuously from top of Treble through the lyric band to bottom of Bass).
    for _sys_ids_g in (by_sys_b.values() if (_printed_photocopy_page and _page_thick_sp >= 0.225) else ()):
        if len(_sys_ids_g) != 2:
            continue
        _s0, _s1 = sorted(_sys_ids_g, key=lambda s: float(staves[s]['rows'][0]))
        _st0, _st1 = staves[_s0], staves[_s1]
        _sp_g = 0.5 * (float(_st0.get('space') or space) + float(_st1.get('space') or space))
        _r0_0, _r4_0 = max(0, int(round(float(_st0['rows'][0])))), min(bh_b - 1, int(round(float(_st0['rows'][4]))))
        _r0_1, _r4_1 = max(0, int(round(float(_st1['rows'][0])))), min(bh_b - 1, int(round(float(_st1['rows'][4]))))
        _g0 = min(bh_b - 1, _r4_0 + max(2, int(round(0.35 * _sp_g))))
        _g1 = max(_g0, _r0_1 - max(2, int(round(0.35 * _sp_g))))
        if _r4_0 <= _r0_0 + 4 or _r4_1 <= _r0_1 + 4 or _g1 <= _g0 + int(1.2 * _sp_g):
            continue
        # Estimate linear tilt shift dx (x_on_s1 - x_on_s0) from existing paired barlines on this system.
        _paired_dxs = [
            float(b1 - b0)
            for b0 in bars.get(_s0, ()) for b1 in bars.get(_s1, ())
            if abs(float(b1 - b0)) <= 1.35 * _sp_g
        ]
        _dx_01 = int(round(float(np.median(_paired_dxs)))) if _paired_dxs else 0
        _xa_g = max(int(round(max(ends[_s0], ends[_s1]) + 1.8 * _sp_g)), 4)
        _xb_g = min(int(round(min(float(_st0['x1']), float(_st1['x1'])) - 1.8 * _sp_g)), bw_b - 5)
        if _xb_g <= _xa_g + int(2.0 * _sp_g):
            continue
        _dil3 = np.ones((1, 3), np.uint8)
        _raw0 = (ink_bar[_r0_0:_r4_0 + 1, :] > 0).mean(axis=0)
        _raw1 = (ink_bar[_r0_1:_r4_1 + 1, :] > 0).mean(axis=0)
        _cov0 = cv2.dilate((ink_bar[_r0_0:_r4_0 + 1, :] > 0).astype(np.uint8), _dil3).mean(axis=0)
        _cov1 = cv2.dilate((ink_bar[_r0_1:_r4_1 + 1, :] > 0).astype(np.uint8), _dil3).mean(axis=0)
        _sh0 = [h for h in heads if h['staff'] == _s0]
        _sh1 = [h for h in heads if h['staff'] == _s1]
        _stms0 = [float(s['x']) for h in _sh0 for s in (h.get('stems') or ())]
        _stms1 = [float(s['x']) for h in _sh1 for s in (h.get('stems') or ())]
        _max_run_g = max(5, int(round(0.38 * _sp_g)))
        _db_lo = max(6, int(round(0.35 * _sp_g)))
        _db_hi = max(_db_lo + 1, int(round(0.72 * _sp_g)))
        _c_x = _xa_g
        _drop_db_bridge: set[int] = set()
        while _c_x < _xb_g:
            _c_x1 = int(np.clip(_c_x + _dx_01, 2, bw_b - 3))
            if float(_cov0[_c_x]) >= 0.92 and float(_cov1[_c_x1]) >= 0.92:
                if (not any(abs(_c_x - bx) <= 2.2 * _sp_g for bx in bars.get(_s0, ()))
                        and not any(abs(_c_x1 - bx) <= 2.2 * _sp_g for bx in bars.get(_s1, ()))):
                    _clear_single = (
                        not any(max(float(h['x0']) - 0.20 * _sp_g, float(h['cx']) - 0.88 * _sp_g) <= _c_x <= min(float(h['x1']) + 0.20 * _sp_g, float(h['cx']) + 0.88 * _sp_g) for h in _sh0)
                        and not any(max(float(h['x0']) - 0.20 * _sp_g, float(h['cx']) - 0.88 * _sp_g) <= _c_x1 <= min(float(h['x1']) + 0.20 * _sp_g, float(h['cx']) + 0.88 * _sp_g) for h in _sh1)
                        and not any(abs(_c_x - sx) <= 0.40 * _sp_g for sx in _stms0)
                        and not any(abs(_c_x1 - sx) <= 0.40 * _sp_g for sx in _stms1)
                    )
                    if _clear_single:
                        # Check tilted line continuity & slimness across the inter-staff gap [_g0.._g1].
                        _ys_gap = np.arange(_g0, _g1 + 1, dtype=np.int32)
                        _t_frac = (_ys_gap - float(_r0_0)) / max(1.0, float(_r4_1 - _r0_0))
                        _xs_gap = np.clip(np.round(_c_x + _t_frac * (_c_x1 - _c_x)).astype(np.int32), 2, bw_b - 3)
                        _gap_hit = float(((ink_bar[_ys_gap, _xs_gap - 1] > 0) | (ink_bar[_ys_gap, _xs_gap] > 0) | (ink_bar[_ys_gap, _xs_gap + 1] > 0)).mean())
                        if _gap_hit >= 0.78:
                            _slim_cnt = sum(
                                1 for yr, xr in zip(_ys_gap[::2], _xs_gap[::2])
                                if int((ink_bar[yr, max(0, xr - _max_run_g):min(bw_b, xr + _max_run_g + 1)] > 0).sum()) <= _max_run_g
                            )
                            if _slim_cnt >= 0.72 * max(1, len(_ys_gap[::2])):
                                bars[_s0] = sorted(bars.get(_s0, []) + [float(_c_x)])
                                bars[_s1] = sorted(bars.get(_s1, []) + [float(_c_x1)])
                                _c_x += int(round(2.0 * _sp_g))
                                continue
                    if float(_raw0[_c_x]) >= 0.90:
                        # Paired 2-staff interior double barline (two parallel >=0.92 vertical strokes 0.35..0.72*sp apart
                        # separated by a clear paper valley on BOTH staves simultaneously; ignores any narrow toner speck
                        # bridging the two double-barline strokes and drops that bridge mark once confirmed).
                        _db_hit = None
                        for _j1 in range(max(2, _c_x1 - 5), min(bw_b - _db_hi - 3, _c_x1 + 6)):
                            if float(_raw1[_j1]) < 0.90:
                                continue
                            for _d0 in range(_db_lo, _db_hi + 1):
                                if _c_x + _d0 >= bw_b - 2 or float(_raw0[_c_x + _d0]) < 0.92:
                                    continue
                                if float(_raw0[_c_x + 2:_c_x + _d0 - 1].min()) > 0.76:
                                    continue
                                _br0 = {
                                    id(h) for h in _sh0
                                    if (float(h['x1']) - float(h['x0'])) <= 1.05 * _sp_g
                                    and float(h['x0']) >= _c_x - 0.35 * _sp_g
                                    and float(h['x1']) <= _c_x + _d0 + 0.35 * _sp_g
                                }
                                _real_sh0 = [h for h in _sh0 if id(h) not in _br0]
                                _real_st0 = [float(s['x']) for h in _real_sh0 for s in (h.get('stems') or ())]
                                if any(abs(_c_x - sx) <= 0.38 * _sp_g or abs((_c_x + _d0) - sx) <= 0.38 * _sp_g for sx in _real_st0):
                                    continue
                                if any(abs(_c_x - float(h['cx'])) <= 0.85 * _sp_g or abs((_c_x + _d0) - float(h['cx'])) <= 0.85 * _sp_g for h in _real_sh0):
                                    continue
                                for _d1 in (max(_db_lo, _d0 - 2), _d0 - 1, _d0, _d0 + 1, min(_db_hi, _d0 + 2)):
                                    if _j1 + _d1 >= bw_b - 2 or float(_raw1[_j1 + _d1]) < 0.92:
                                        continue
                                    if float(_raw1[_j1 + 2:_j1 + _d1 - 1].min()) > 0.76:
                                        continue
                                    _br1 = {
                                        id(h) for h in _sh1
                                        if (float(h['x1']) - float(h['x0'])) <= 1.05 * _sp_g
                                        and float(h['x0']) >= _j1 - 0.35 * _sp_g
                                        and float(h['x1']) <= _j1 + _d1 + 0.35 * _sp_g
                                    }
                                    _real_sh1 = [h for h in _sh1 if id(h) not in _br1]
                                    _real_st1 = [float(s['x']) for h in _real_sh1 for s in (h.get('stems') or ())]
                                    if any(abs(_j1 - sx) <= 0.38 * _sp_g or abs((_j1 + _d1) - sx) <= 0.38 * _sp_g for sx in _real_st1):
                                        continue
                                    if any(abs(_j1 - float(h['cx'])) <= 0.85 * _sp_g or abs((_j1 + _d1) - float(h['cx'])) <= 0.85 * _sp_g for h in _real_sh1):
                                        continue
                                    _db_hit = (0.5 * (2 * _c_x + _d0), 0.5 * (2 * _j1 + _d1), _br0 | _br1)
                                    break
                                if _db_hit is not None:
                                    break
                            if _db_hit is not None:
                                break
                        if _db_hit is not None:
                            bars[_s0] = sorted(bars.get(_s0, []) + [_db_hit[0]])
                            bars[_s1] = sorted(bars.get(_s1, []) + [_db_hit[1]])
                            _drop_db_bridge.update(_db_hit[2])
                            _c_x += int(round(2.0 * _sp_g))
                            continue
            _c_x += 1
        if _drop_db_bridge:
            heads = [h for h in heads if id(h) not in _drop_db_bridge]

    _meter_mod.remove_digit_barlines(staves, times, bars)

    # Merge split top/bottom arch crescents of a single broken-rim hollow half note on the exact same stem:
    # when a hollow head's rim breaks on a faded photocopy so its interior is not filled, its top and bottom
    # arcs become two thin horizontal marks (min height <= 0.72*sp) on the exact same side of the exact same
    # stem whose combined outer height (<= 1.48*sp) fits inside one single notehead (two real stacked heads
    # always span >= 1.80*sp vertically, and a 2nd on one stem always sits on opposite sides of the stem).
    if _printed_photocopy_page and _page_thick_sp >= 0.225 and len(heads) >= 2:
        _drop_cres: set[int] = set()
        for _ic, _ha_c in enumerate(heads):
            if id(_ha_c) in _drop_cres or not _ha_c.get('hollow') or len(_ha_c.get('stems') or ()) != 1:
                continue
            _st_c = staves[_ha_c['staff']]
            _sp_cr = float(_st_c.get('space') or space)
            _sa = _ha_c['stems'][0]
            for _hb_c in heads[_ic + 1:]:
                if id(_hb_c) in _drop_cres or _hb_c['staff'] != _ha_c['staff'] or not _hb_c.get('hollow'):
                    continue
                if len(_hb_c.get('stems') or ()) != 1:
                    continue
                _sb = _hb_c['stems'][0]
                if _sa['direction'] != _sb['direction'] or abs(float(_sa['x']) - float(_sb['x'])) > 0.20 * _sp_cr:
                    continue
                if abs(float(_ha_c['cx']) - float(_hb_c['cx'])) > 0.40 * _sp_cr:
                    continue
                if min(float(_ha_c.get('hole', 0.0)), float(_hb_c.get('hole', 0.0))) >= 0.06:
                    continue
                _ha_h = float(_ha_c['y1']) - float(_ha_c['y0'])
                _hb_h = float(_hb_c['y1']) - float(_hb_c['y0'])
                _outer_h = max(float(_ha_c['y1']), float(_hb_c['y1'])) - min(float(_ha_c['y0']), float(_hb_c['y0']))
                _dpl = abs(float(_ha_c['place']) - float(_hb_c['place']))
                if min(_ha_h, _hb_h) <= 0.74 * _sp_cr and _outer_h <= 1.48 * _sp_cr and 0.85 <= _dpl <= 1.72:
                    _ha_c['x0'] = min(int(_ha_c['x0']), int(_hb_c['x0']))
                    _ha_c['x1'] = max(int(_ha_c['x1']), int(_hb_c['x1']))
                    _ha_c['y0'] = min(int(_ha_c['y0']), int(_hb_c['y0']))
                    _ha_c['y1'] = max(int(_ha_c['y1']), int(_hb_c['y1']))
                    _ha_c['cx'] = 0.5 * (float(_ha_c['cx']) + float(_hb_c['cx']))
                    _ha_c['cy'] = 0.5 * (float(_ha_c['y0']) + float(_ha_c['y1']))
                    _ha_c['place'] = pitch_place(_st_c, _ha_c['cy'])
                    _ha_c['hole'] = max(float(_ha_c.get('hole', 0.0)), float(_hb_c.get('hole', 0.0)))
                    _ha_c['dot'] = bool(_ha_c.get('dot') or _hb_c.get('dot'))
                    if float(_sb.get('length', 0.0)) > float(_sa.get('length', 0.0)):
                        _ha_c['stems'] = [_sb]
                    _drop_cres.add(id(_hb_c))
                    break
        if _drop_cres:
            heads = [h for h in heads if id(h) not in _drop_cres]

    # On 4+ staff open choral scores where a choral staff (number < 4) is predominantly single-voice (< 28% multi-head
    # chord columns), deduplicate spurious opposing unison double-stems (['up', 'down'] caused by touching lyric/slur ink)
    # and drop unledgered top-line fermata/hairpin whole-note ghosts sitting >= 2.8 steps above a real notehead.
    _sys_w_open = max((int(st['number']) for st in staves), default=0) + 1
    if ((_printed_photocopy_page and _sys_w_open >= 4)
            or (_early_photocopy and not crisp_engraved_page and _sys_w_open == 1)) and heads:
        _drop_open_ferm: set[int] = set()
        for _si_op, _st_op in enumerate(staves):
            _slot_op = int(_st_op['number'])
            if _slot_op >= 4:
                continue
            _sp_op = float(_st_op.get('space') or space)
            _sh_op = sorted([h for h in heads if h['staff'] == _si_op], key=lambda x: float(x['cx']))
            if len(_sh_op) < 3:
                continue
            # Dominant stem direction on normal-length single-stem notes of this staff
            _n_up = sum(
                1 for h in _sh_op
                if len(h.get('stems') or ()) == 1 and h['stems'][0]['direction'] == 'up'
                and float(h['stems'][0].get('length', 0.0)) >= 1.8 * _sp_op
            )
            _n_dn = sum(
                1 for h in _sh_op
                if len(h.get('stems') or ()) == 1 and h['stems'][0]['direction'] == 'down'
                and float(h['stems'][0].get('length', 0.0)) >= 1.8 * _sp_op
            )
            _dom_dir = 'up' if (_n_up >= 6 and _n_up >= 3 * _n_dn) else ('down' if (_n_dn >= 6 and _n_dn >= 3 * _n_up) else None)
            if _dom_dir is not None and _sys_w_open >= 4:
                for _h_pre in list(_sh_op):
                    if len(_h_pre.get('stems') or ()) == 1:
                        _sp_pre = _h_pre['stems'][0]
                        _is_stub_ghost = float(_sp_pre.get('length', 0.0)) < 1.45 * _sp_op and (
                            _sp_pre['direction'] != _dom_dir or float(_h_pre.get('alt', {}).get('area', 1.0)) < 0.50
                        )
                        _is_low_lyric_ghost = (
                            _dom_dir == 'up' and _sp_pre['direction'] == 'down'
                            and (_h_pre.get('from_handdet') or _h_pre.get('from_notenet'))
                            and float(_h_pre['place']) <= -4.8 and not _h_pre.get('ledgers')
                        )
                        if _is_stub_ghost or _is_low_lyric_ghost:
                            _drop_open_ferm.add(id(_h_pre))
                _sh_op = [h for h in _sh_op if id(h) not in _drop_open_ferm]
            _cols_op: list[list[dict]] = []
            for _ho in _sh_op:
                if _cols_op and abs(float(_ho['cx']) - float(_cols_op[-1][0]['cx'])) <= 0.60 * _sp_op:
                    _cols_op[-1].append(_ho)
                else:
                    _cols_op.append([_ho])
            _multi_frac = sum(1 for c in _cols_op if len(c) >= 2) / max(1, len(_cols_op))
            if _multi_frac >= (0.30 if _sys_w_open >= 4 else 0.25):
                continue
            for _col in _cols_op:
                if len(_col) == 1:
                    _hu = _col[0]
                    if len(_hu.get('stems') or ()) == 2 and {s['direction'] for s in _hu['stems']} == {'up', 'down'}:
                        if _sys_w_open >= 4 and _music.has_unison_stems(_hu, _sp_op, _sh_op):
                            continue
                        _best_s = max(
                            _hu['stems'],
                            key=lambda s: (
                                not s.get('lost', False),
                                round(float(s.get('length', 0.0)), 1),
                                (_n_up >= _n_dn) if s['direction'] == 'up' else (_n_dn > _n_up),
                            ),
                        )
                        _hu['stems'] = [_best_s]
                        if _hu.get('tails'):
                            _hu['tails'] = {k: v for k, v in _hu['tails'].items() if k == _best_s['direction']}
                elif _sys_w_open >= 4 and _slot_op < 3 and len(_col) == 2:
                    _hi_c, _lo_c = sorted(_col, key=lambda x: -float(x['place']))
                    if (_hi_c.get('hollow') and not _hi_c.get('stems') and not _hi_c.get('ledgers')
                            and float(_hi_c['place']) >= 2.8
                            and float(_hi_c['place']) - float(_lo_c['place']) >= 2.8):
                        _drop_open_ferm.add(id(_hi_c))
        if _drop_open_ferm:
            heads = [h for h in heads if id(h) not in _drop_open_ferm]

    reduced = piano.reduced_pairs(staves, clefs, include_treble=True)
    piano_upper = {upper for upper, _ in reduced}
    piano_pairs = [(upper, lower) for upper, lower in reduced if clefs[lower] == 'F']
    piano_heads = piano.whole_notes(layers, heads, piano_pairs)
    if piano_pairs:
        piano_heads.extend(piano.paired_halves(layers, heads + piano_heads, piano_pairs, bars))
    if piano_heads:
        dots(layers, piano_heads)
        if 'strokes' in SIGNS:
            for index in {head['staff'] for head in piano_heads}:
                for sign in note_signs(layers, index, piano_heads, ends[index], staff_bars=bars.get(index)):
                    if not any(t['x0'] <= sign['x0'] <= t['x1'] for t in times.get(index, ())):
                        sign['head']['sign'] = {'sharp': 1, 'flat': -1, 'natural': 0}[sign['kind']]
                        found.append(sign)
        heads.extend(piano_heads)

    # A tie: a bow from a head to the next head of its pitch.
    layers['_handwritten_page'] = not crisp_engraved_page
    layers['tie_bars'] = bars
    ties = read_ties(layers, heads, ties_before, graces=graces)
    # Propagate cross-barline and cross-system ties to untied sustained chord partners in the exact same
    # column pair when one chord voice already has a verified tie and the partner shares the exact same pitch
    # (recovers inner-voice hollow chord ties fused into thick photocopy staff lines).
    if _printed_photocopy_page and _page_thick_sp >= 0.225 and ties and len(heads) >= 4:
        _bare_tp = layers['bare'] > 0
        _stems_tp = layers['stems'] > 0
        _bh_tp, _bw_tp = _bare_tp.shape
        _tie_pairs_id = {(id(a), id(b)) for a, b in ties}
        _extra_ties: list[tuple[dict, dict]] = []
        for _t1, _t2 in list(ties):
            _st1, _st2 = int(_t1['staff']), int(_t2['staff'])
            _sp_t = float(staves[_st1].get('space') or space)
            _same_st_bar = (
                _st1 == _st2
                and any(float(_t1['cx']) < bx < float(_t2['cx']) for bx in bars.get(_st1, ()))
            )
            _cross_sys = (
                _st1 != _st2
                and staves[_st2]['system'] == staves[_st1]['system'] + 1
                and staves[_st2]['number'] == staves[_st1]['number']
            )
            if not (_same_st_bar or _cross_sys):
                continue
            _c1_mates = [
                h for h in heads
                if h is not _t1 and h['staff'] == _st1 and abs(float(h['cx']) - float(_t1['cx'])) <= 0.60 * _sp_t
            ]
            _c2_mates = [
                h for h in heads
                if h is not _t2 and h['staff'] == _st2 and abs(float(h['cx']) - float(_t2['cx'])) <= 0.60 * _sp_t
            ]
            for _p1 in _c1_mates:
                if _p1.get('tie_start'):
                    continue
                _pl1 = round(float(_p1['place']))
                for _p2 in _c2_mates:
                    if _p2.get('tie_stop') or (id(_p1), id(_p2)) in _tie_pairs_id:
                        continue
                    if round(float(_p2['place'])) != _pl1:
                        continue
                    if not (_p1.get('hollow') or _p2.get('hollow')):
                        continue
                    if _p1.get('sign') is not None and _p2.get('sign') is not None and _p1.get('sign') != _p2.get('sign'):
                        continue
                    if _same_st_bar:
                        if any(
                            o is not _p1 and o is not _p2 and o is not _t1 and o is not _t2
                            and o['staff'] == _st1 and abs(float(o['place']) - _pl1) <= 1.5
                            and float(_p1['cx']) + 0.65 * _sp_t < float(o['cx']) < float(_p2['cx']) - 0.65 * _sp_t
                            for o in heads
                        ):
                            continue
                        _bxs_in = [bx for bx in bars.get(_st1, ()) if float(_p1['cx']) < bx < float(_p2['cx'])]
                        if len(_bxs_in) != 1:
                            continue
                        _gx0 = max(0, int(round(float(_p1['x1']) + 2)))
                        _gx1 = min(_bw_tp, int(round(float(_p2['x0']) - 2)))
                        _gy0 = max(0, int(round(0.5 * (float(_p1['cy']) + float(_p2['cy'])) - 0.85 * _sp_t)))
                        _gy1 = min(_bh_tp, int(round(0.5 * (float(_p1['cy']) + float(_p2['cy'])) + 0.85 * _sp_t)) + 1)
                        if _gx1 <= _gx0 + 4 or _gy1 <= _gy0 + 3:
                            continue
                        _gap_ns = (_bare_tp[_gy0:_gy1, _gx0:_gx1] & (~_stems_tp[_gy0:_gy1, _gx0:_gx1])).copy()
                        _bc = int(round(_bxs_in[0])) - _gx0
                        if 0 <= _bc < _gap_ns.shape[1]:
                            _gap_ns[:, max(0, _bc - 2):min(_gap_ns.shape[1], _bc + 3)] = False
                        _w_span = max(3, int(round(0.85 * _sp_t)))
                        _pre_c = _gap_ns[:, max(0, _bc - _w_span):max(0, _bc - 2)]
                        _pst_c = _gap_ns[:, min(_gap_ns.shape[1], _bc + 3):min(_gap_ns.shape[1], _bc + 3 + _w_span)]
                        if (_pre_c.shape[1] < 2 or _pst_c.shape[1] < 2
                                or float(_pre_c.any(axis=0).mean()) < 0.28
                                or float(_pst_c.any(axis=0).mean()) < 0.28
                                or float(_gap_ns.any(axis=0).mean()) < 0.42):
                            continue
                    else:
                        if not (_p1.get('hollow') and _p2.get('hollow')):
                            continue
                    _p1['tie_start'] = True
                    _p2['tie_stop'] = True
                    _tie_pairs_id.add((id(_p1), id(_p2)))
                    _extra_ties.append((_p1, _p2))
                    break
        if _extra_ties:
            ties.extend(_extra_ties)
    # Recover beat-1 sustained whole/half-note cross-system and cross-page open-ended ties when a polyphonic
    # moving voice continues after the sustained note in the final measure of a system/page, backed on BOTH
    # ends by outgoing right-side tie-arc ink and incoming left-margin tie-arc ink.
    if _printed_photocopy_page and _page_thick_sp >= 0.225 and heads and layers.get('bare') is not None and layers.get('stems') is not None:
        _bare_cs = (layers['bare'] > 0) & (~(layers['stems'] > 0))
        _bh_cs, _bw_cs = _bare_cs.shape
        _tie_id_cs = {(id(a), id(b)) for a, b in ties}
        _max_sys_cs = max((int(st['system']) for st in staves), default=0)
        _min_sys_cs = min((int(st['system']) for st in staves), default=0)
        for _si1, _st1_c in enumerate(staves):
            _sys1 = int(_st1_c['system'])
            _num1 = int(_st1_c['number'])
            _sp1 = float(_st1_c.get('space') or space)
            _bxs1 = sorted(float(bx) for bx in bars.get(_si1, ()) if float(bx) < float(_st1_c['x1']) - 1.2 * _sp1)
            _last_bar_x0 = _bxs1[-1] if _bxs1 else float(ends[_si1])
            _sh1_last = [
                h for h in heads
                if h['staff'] == _si1 and h.get('hollow') and not h.get('tie_start') and not h.get('tie_out')
                and float(h['cx']) > _last_bar_x0 + 0.25 * _sp1
            ]
            if not _sh1_last:
                continue
            _si2_list = [j for j, stj in enumerate(staves) if int(stj['system']) == _sys1 + 1 and int(stj['number']) == _num1]
            for _h1 in _sh1_last:
                _pl1 = round(float(_h1['place']))
                _h1_stemless = not _h1.get('stems')
                # No subsequent head of the same voice in the same pitch vicinity in this final bar
                # (a stemless whole note occupies its voice for the full bar while stemmed notes of the other voice move past it).
                if any(
                    o is not _h1 and o['staff'] == _si1 and float(o['cx']) > float(_h1['cx']) + 0.65 * _sp1
                    and abs(float(o['place']) - float(_h1['place'])) <= 1.5
                    and (not _h1_stemless or not o.get('stems'))
                    for o in heads
                ):
                    continue
                _rx0 = min(_bw_cs, max(0, int(round(float(_h1['x1']) + 3))))
                _rx1 = min(_bw_cs, int(round(min(float(_st1_c['x1']) - 3, float(_h1['x1']) + (9.0 if _h1_stemless else 4.5) * _sp1))))
                _ry0 = max(0, int(round(float(_h1['cy']) - 1.55 * _sp1)))
                _ry1 = min(_bh_cs, int(round(float(_h1['cy']) + 1.55 * _sp1)) + 1)
                if _rx1 <= _rx0 + int(0.8 * _sp1) or _ry1 <= _ry0 + 4:
                    continue
                _out_cols = _bare_cs[_ry0:_ry1, _rx0:_rx1].any(axis=0)
                _out_cov = float(_out_cols.mean())
                _out_nz = np.nonzero(_out_cols)[0]
                _out_span = (int(_out_nz[-1]) + 1) if len(_out_nz) else 0
                if _out_cov < (0.28 if _h1_stemless else 0.38) or (_h1_stemless and _out_span < int(2.8 * _sp1)):
                    continue
                if _si2_list:
                    _si2 = _si2_list[0]
                    _st2_c = staves[_si2]
                    _sp2 = float(_st2_c.get('space') or space)
                    _sh2_all = sorted([h for h in heads if h['staff'] == _si2], key=lambda x: float(x['cx']))
                    if not _sh2_all:
                        continue
                    _first_cx2 = float(_sh2_all[0]['cx'])
                    for _h2 in _sh2_all:
                        if float(_h2['cx']) > _first_cx2 + 0.65 * _sp2:
                            break
                        if _h2.get('tie_stop') or (id(_h1), id(_h2)) in _tie_id_cs:
                            continue
                        if round(float(_h2['place'])) != _pl1 or _h2.get('sign') is not None:
                            continue
                        _lx0 = max(0, int(round(float(ends[_si2]) + 0.18 * _sp2)))
                        _lx1 = min(_bw_cs, int(round(float(_h2['x0']) - 2)))
                        _ly0 = max(0, int(round(float(_h2['cy']) - 1.55 * _sp2)))
                        _ly1 = min(_bh_cs, int(round(float(_h2['cy']) + 1.55 * _sp2)) + 1)
                        if _lx1 - _lx0 < max(6, int(round(0.75 * _sp2))) or _ly1 <= _ly0 + 4:
                            continue
                        _in_cov = float(_bare_cs[_ly0:_ly1, _lx0:_lx1].any(axis=0).mean())
                        if _in_cov >= (0.13 if _h1_stemless else 0.35):
                            _h1['tie_start'] = True
                            _h2['tie_stop'] = True
                            _tie_id_cs.add((id(_h1), id(_h2)))
                            ties.append((_h1, _h2))
                            break
                elif _sys1 == _max_sys_cs and _h1_stemless:
                    # End-of-page stemless whole note in a 2-voice polyphonic bar (where _over_page's {1,2} voice mask skipped it).
                    _has_other_v = any(
                        o is not _h1 and o['staff'] == _si1 and o.get('stems')
                        and float(o['cx']) > float(_h1['cx']) + 0.80 * _sp1
                        for o in heads
                    )
                    if _has_other_v and _out_cov >= 0.32 and _out_span >= int(3.5 * _sp1):
                        _h1['tie_start'] = True
                        _h1['tie_out'] = True
        # Incoming top-of-page tie target when `ties_before` explicitly handed `(staff_number, place)` from the previous page
        # and `_over_page` missed a faint/faded left-margin tie arc on a polyphonic chord.
        if ties_before:
            for _si2_p, _st2_p in enumerate(staves):
                if int(_st2_p['system']) != _min_sys_cs:
                    continue
                _sp2_p = float(_st2_p.get('space') or space)
                _sh2_p = sorted([h for h in heads if h['staff'] == _si2_p], key=lambda x: float(x['cx']))
                if not _sh2_p:
                    continue
                _fcx2_p = float(_sh2_p[0]['cx'])
                _inc_map: dict[int, int | None] = {}
                for _it_b in ties_before:
                    if int(_it_b[0]) == int(_st2_p['number']):
                        _inc_map.setdefault(int(_it_b[1]), int(_it_b[2]) if len(_it_b) >= 3 and _it_b[2] is not None else None)
                for _pl_b, _alt_b in _inc_map.items():
                    for _h2_p in _sh2_p:
                        if float(_h2_p['cx']) > _fcx2_p + 0.65 * _sp2_p:
                            break
                        if _h2_p.get('tie_stop') or round(float(_h2_p['place'])) != _pl_b or _h2_p.get('sign') is not None:
                            continue
                        _lx0_p = max(0, int(round(float(ends[_si2_p]) + 0.18 * _sp2_p)))
                        _lx1_p = min(_bw_cs, int(round(float(_h2_p['x0']) - 2)))
                        _ly0_p = max(0, int(round(float(_h2_p['cy']) - 1.55 * _sp2_p)))
                        _ly1_p = min(_bh_cs, int(round(float(_h2_p['cy']) + 1.55 * _sp2_p)) + 1)
                        if _lx1_p - _lx0_p >= max(6, int(round(0.65 * _sp2_p))) and _ly1_p > _ly0_p + 4:
                            if float(_bare_cs[_ly0_p:_ly1_p, _lx0_p:_lx1_p].any(axis=0).mean()) >= 0.12:
                                _h2_p['tie_stop'] = True
                                if _alt_b is not None:
                                    _h2_p['tied_alter'] = _alt_b
                                break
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
    page_repeats = read_repeats_fn(dict(layers, grey=grey, heads=heads), bars) if read_repeats_fn is not None else {}
    # Choir rule: in a system of three or more staves, a treble staff over the bass staff is the tenors'.
    width = max(staff['number'] for staff in staves) + 1
    divided = begin.get('divided')
    part_numbers = divided or [staff['number'] for staff in staves]
    if width >= 3 and (width == 6 or not piano_pairs):
        # In a 6-staff S / A / T / B + Piano RH / LH open choral score ([G, G, G, F, G, F]),
        # the choral bass staff is slot 3 (Tenor G8vb = slot 2), while slot 4 is Piano RH (G).
        is_satb_piano = (
            width == 6
            and all(clefs[i] == 'F' for i, st in enumerate(staves) if st['number'] in (3, 5))
            and all(clefs[i] in ('G', 'G8vb') for i, st in enumerate(staves) if st['number'] in (0, 1, 2, 4))
        )
        bass_slot = 3 if is_satb_piano else (width - 1)
        tenor_slot = 2 if is_satb_piano else (width - 2)
        low = {staff['system']: clefs[index] for index, staff in enumerate(staves) if staff['number'] == bass_slot}
        tenors = [index for index, staff in enumerate(staves)
                  if staff['number'] == tenor_slot and clefs[index] == 'G' and low.get(staff['system']) == 'F']
        if TENORS is not None and tenors:
            # The staves of a system stand in the order of their voices: a staff whose notes would sound under
            # the notes of the bass staff is no tenors' staff (the altos have it, and the tenors stand on the
            # bass staff with the basses).
            own = [MIDDLE['G8vb'] + head['place'] for head in heads if head['staff'] in tenors]
            under = [MIDDLE['F'] + head['place'] for head in heads
                     if staves[head['staff']]['number'] == bass_slot and clefs[head['staff']] == 'F']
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
                if divided or (_opp_stem_cols(width - 1) >= 3 and _opp_stem_cols(0) <= 1):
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
    _carry_octaves(clefs, clefs_before, staves, begin['starts'], width)
    system_clefs = dict(zip(part_numbers, clefs))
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
    if letters and any(letters.values()):
        from .drone import restore_opening_letters, without_letter_heads
        restore_opening_letters(layers, letters, clefs)
        heads = without_letter_heads(heads, letters)
    kept = without_breves(layers, heads, letters)
    _kept_ids = {id(h) for h in kept}
    layers['ocr_breves'] = [dict(h, is_breve=True) for h in heads if id(h) not in _kept_ids]
    letters = start_breves(layers, heads, kept, letters)
    # When a floating ison letter stands directly above a removed staff breve (e.g. 'C' above <o> on middle C4),
    # the breve's staff position fixes the exact pitch even if photocopy blur distorted 'C' into 'G'.
    if _printed_photocopy_page and letters and layers.get('ocr_breves'):
        for _li, _mlist in letters.items():
            _sp_l = float(staves[_li].get('space') or space)
            _st_brs = [b for b in layers['ocr_breves'] if b.get('staff') == _li]
            if not _st_brs or not _mlist:
                continue
            for _mk in _mlist:
                if _mk.get('unison'):
                    continue
                _near_b = [b for b in _st_brs if abs(float(b['cx']) - float(_mk['x'])) <= 1.25 * _sp_l]
                if _near_b:
                    _b_best = min(_near_b, key=lambda b: abs(float(b['cx']) - float(_mk['x'])))
                    _b_pl = int(round(float(_b_best['place'])))
                    _mk['place'] = _b_pl
                    if isinstance(_mk.get('head'), dict):
                        _mk['head']['place'] = _b_pl
    heads, diamond_cues = diamond_breves(layers, kept, letters, ends=ends, bars=bars)
    if diamond_cues:
        # Clear any single stray false letter mark on a diamond-breve page so no phantom Ison part is spawned.
        letters = {idx: [] for idx in letters}
        _diam_kept_ids = {id(h) for h in heads}
        layers['ocr_breves'].extend(dict(h, is_breve=True) for h in kept if id(h) not in _diam_kept_ids)
    # Drop any hollow false-positive heads spared solely for diamond_breves() that were NOT consumed as diamond cues.
    heads = [h for h in heads if not h.get('_nn_fp_diam_defer')]
    if width == 1 and not diamond_cues and not any(letters.values()):
        # On unlettered 1-staff chant pages (e.g. Kazan Pascha Canon), |o| drone breves stay as whole-note
        # ison cues; their short left vertical side-bar '|' touching lyrics below often gets traced as a
        # short (<= 2.15*sp) down-stem, turning a 4-beat breve into a 2-beat half note.
        for _hb in heads:
            if not _hb.get('hollow') or len(_hb.get('stems') or ()) != 1 or float(_hb.get('place', 0.0)) > -4.0:
                continue
            _bs = _hb['stems'][0]
            _st_sp = float(staves[_hb['staff']].get('space') or space)
            if _bs.get('direction') != 'down' or float(_bs.get('length', 0.0)) > 2.15 * _st_sp:
                continue
            if not is_bare_breve(layers, _hb):
                continue
            _nn_hb = _hb.get('notenet')
            if (not crisp_engraved_page and _nn_hb is not None
                    and float(_nn_hb['kind'][1]) >= 0.98 and float(_nn_hb['kind'][2]) <= 0.01):
                continue
            if any(
                _mo is not _hb and _mo['staff'] == _hb['staff']
                and abs(float(_mo['cx']) - float(_hb['cx'])) <= 1.25 * _st_sp
                and float(_mo.get('place', 0.0)) >= float(_hb.get('place', 0.0)) + 2.0
                for _mo in heads
            ):
                _hb['stems'] = []
                _hb['tails'] = {}
                _hb['half_stemless'] = False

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

    # Milestone H6: Post-StemNet NoteNet flag/beam refinement on single-stem filled notes.
    # Never override a confident StemNet tip classification (sp0[cur_t] > 0.65), since StemNet inspects the
    # exact stem tip while NoteNet's wider 64x64 head crop can see neighboring beamed notes.
    for head in heads:
        nn_info = head.get('notenet')
        if nn_info is None or head['hollow'] or head.get('triplet') or not head['stems']:
            continue
        pfl = nn_info['flags']
        if len(head['stems']) != 1:
            # On non-crisp pages, refine flags on dual-stem unison notes when NoteNet is >=96% certain.
            if not crisp_engraved_page and float(pfl[0]) >= 0.96 and float(pfl[1]) <= 0.02 and float(pfl[2]) <= 0.02:
                if any((head.get('tails') or {}).values()):
                    for s_u in head['stems']:
                        head.setdefault('tails', {})[s_u['direction']] = 0
                    head['stemnet_flip'] = True
            elif not crisp_engraved_page and float(pfl[1]) >= 0.97 and float(pfl[0]) <= 0.015 and float(pfl[2]) <= 0.015:
                if not any((head.get('tails') or {}).values()) and (
                    not _printed_photocopy_page
                    or any(
                        s_u.get('marks') or (s_u.get('stemnet') is not None and float(s_u['stemnet'][1]) >= 0.45)
                        for s_u in head['stems']
                    )
                ):
                    for s_u in head['stems']:
                        head.setdefault('tails', {})[s_u['direction']] = 1
                    head['stemnet_flip'] = True
            continue
        stem0 = head['stems'][0]
        sp0 = stem0.get('stemnet')
        direction = stem0['direction']
        cur_t = int((head.get('tails') or {}).get(direction, 0))
        # Cadence Obikhod stemless hollow oval rescued by HandDet with a virtual lost=True stem above/below
        # a confirmed hollow cadence note on the sibling staff of a 2-staff system.
        if (_printed_photocopy_page and not crisp_engraved_page and head.get('from_handdet') and stem0.get('lost')
                and not stem0.get('marks') and (sp0 is None or float(sp0[0]) >= 0.65)):
            _st_cd = staves[head['staff']]
            _sp_cd = float(_st_cd.get('space') or space)
            if float(head['cx']) >= float(_st_cd['x1']) - 3.8 * _sp_cd:
                _sys_peers_cd = [j for j, stj in enumerate(staves) if stj['system'] == _st_cd['system'] and j != head['staff']]
                if len(_sys_peers_cd) == 1:
                    _hol_sibs = [
                        o for o in heads
                        if o['staff'] == _sys_peers_cd[0] and o.get('hollow')
                        and abs(float(o['cx']) - float(head['cx'])) <= 1.35 * _sp_cd
                    ]
                    if _hol_sibs:
                        head['hollow'] = True
                        head['stems'] = []
                        head['tails'] = {}
                        head['half_stemless_multi'] = True
                        for _hs_cd in _hol_sibs:
                            if not _hs_cd.get('stems'):
                                _hs_cd['half_stemless_multi'] = True
                        continue
        h_sym_fl = head.get('symnet')
        sym_fl_p = float(h_sym_fl[0] + h_sym_fl[1] + h_sym_fl[2] + h_sym_fl[3]) if h_sym_fl is not None else 0.0
        sp0_ok_01 = (sp0 is None or (
            float(sp0[0]) <= 0.25 and float(sp0[1]) >= 0.45
            if (not head.get('from_handdet') and sym_fl_p >= 0.98)
            else float(sp0[0]) <= 0.40
        ))
        if cur_t == 0 and (
            (not crisp_engraved_page and float(pfl[1]) >= 0.92 and float(pfl[0]) <= 0.05)
            or (not crisp_engraved_page and float(pfl[1]) >= 0.86 and float(pfl[0]) <= 0.10 and sp0_ok_01)
            or (head.get('from_handdet') and float(pfl[1]) >= 0.72 and float(pfl[0]) <= 0.22)
        ):
            head.setdefault('tails', {})[direction] = 1
            head['stemnet_flip'] = True
            if not stem0.get('marks') and not _printed_photocopy_page:
                head['stemnet_nomark_01'] = direction
        elif cur_t == 1 and (
            (not crisp_engraved_page and float(pfl[0]) >= 0.92 and float(pfl[1]) <= 0.05)
            or (float(pfl[0]) >= 0.988 and float(pfl[1]) <= 0.008)
        ):
            head.setdefault('tails', {})[direction] = 0
            head['stemnet_flip'] = True
        elif cur_t >= 2 and not crisp_engraved_page and float(pfl[0]) >= 0.94 and float(pfl[2]) <= 0.03 and (sp0 is None or float(sp0[2]) < 0.45):
            head.setdefault('tails', {})[direction] = 0
            head['stemnet_flip'] = True
        elif cur_t >= 2 and not crisp_engraved_page and float(pfl[1]) >= 0.94 and float(pfl[2]) <= 0.03 and (sp0 is None or float(sp0[2]) < 0.45):
            head.setdefault('tails', {})[direction] = 1
            head['stemnet_flip'] = True
        elif cur_t < 2 and (
            (not crisp_engraved_page and float(pfl[2]) >= 0.88 and float(pfl[cur_t]) <= 0.08)
            or (float(pfl[2]) >= 0.96 and float(pfl[cur_t]) <= 0.025 and (sp0 is None or float(sp0[cur_t]) <= 0.65))
        ):
            head.setdefault('tails', {})[direction] = 2
            head['stemnet_flip'] = True

    # Fix G14 (post-StemNet): Clear a false downward flag on an upper down-stem chord note when a lower
    # down-stem chord partner in the same column (|dx| <= 0.35*sp) has zero flags and extends at least as far down.
    for hi in heads:
        if hi['hollow'] or len(hi['stems']) != 1 or hi['stems'][0]['direction'] != 'down':
            continue
        if not (hi.get('tails') or {}).get('down'):
            continue
        _nn_g14 = hi.get('notenet')
        if (not crisp_engraved_page and _nn_g14 is not None
                and float(_nn_g14['flags'][1]) >= 0.95 and float(_nn_g14['flags'][0]) <= 0.03):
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
            _nn_g25 = h.get('notenet')
            _nn_forbids_beam = (
                not crisp_engraved_page and _nn_g25 is not None
                and float(_nn_g25['flags'][0]) >= 0.95 and float(_nn_g25['flags'][1]) <= 0.03
            )
            if (h.get('tails') or {}).get(cur_d, 0) == 0 and not h.get('dot') and not _nn_forbids_beam:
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
                                _nn_g26 = rh.get('notenet')
                                if not (not crisp_engraved_page and _nn_g26 is not None
                                        and float(_nn_g26['flags'][0]) >= 0.95 and float(_nn_g26['flags'][1]) <= 0.03):
                                    rh.setdefault('tails', {})[d] = 1
                            elif rt >= 1 and lt == 0:
                                _nn_g26 = lh.get('notenet')
                                if not (not crisp_engraved_page and _nn_g26 is not None
                                        and float(_nn_g26['flags'][0]) >= 0.95 and float(_nn_g26['flags'][1]) <= 0.03):
                                    lh.setdefault('tails', {})[d] = 1

    # Dual-consensus SymNet + SymNet-Hand veto on unmistakable false classical quarter rests
    # (e.g., <o> drone cues or noise blobs where BOTH networks predict <=2% rest and >=90% head/noise).
    if rests and neural_on and sym_w is not None and hand_w is not None:
        qr_pts = [(int(r['staff']), float(r['x']), 0.5 * (float(r['top']) + float(r['bottom']))) for r in rests]
        qr_p1 = classify.classify_points(layers, qr_pts, sym_w)
        qr_p2 = classify.classify_points(layers, qr_pts, hand_w)
        kept_qr: list[dict] = []
        for r_q, p1, p2 in zip(rests, qr_p1, qr_p2):
            pr1 = float(p1[4] + p1[5] + p1[6] + p1[7] + p1[8])
            pr2 = float(p2[4] + p2[5] + p2[6] + p2[7] + p2[8])
            hn1 = float(p1[0] + p1[1] + p1[2] + p1[3] + p1[18])
            hn2 = float(p2[0] + p2[1] + p2[2] + p2[3] + p2[18])
            if pr1 <= 0.02 and pr2 <= 0.02 and hn1 >= 0.90 and hn2 >= 0.90:
                continue
            kept_qr.append(r_q)
        rests = kept_qr

    # Detect printed eighth and sixteenth rests plus optional neural rest candidates, then apply rest dots.
    short_rests = eighth_rests(layers, ends, heads, bars)
    if short_rests and neural_on and sym_w is not None and hand_w is not None:
        sr_pts = [(int(r['staff']), float(r['x']), 0.5 * (float(r['top']) + float(r['bottom']))) for r in short_rests]
        sr_p1 = classify.classify_points(layers, sr_pts, sym_w)
        sr_p2 = classify.classify_points(layers, sr_pts, hand_w)
        kept_sr: list[dict] = []
        for r_s, p1, p2 in zip(short_rests, sr_p1, sr_p2):
            st_rs = int(r_s['staff'])
            sp_s = float(staves[st_rs].get('space') or space)
            hd_ok = any(
                int(d['staff']) == st_rs and int(d['ch']) == 4 and float(d['prob']) >= 0.30
                and abs(float(d['cx']) - float(r_s['x'])) <= 0.85 * sp_s
                for d in hd_rest_dets
            )
            in_clipped_key_zone = (
                key != 0 and begin['starts'][st_rs]['clef'] is None
                and float(r_s['x']) <= float(staves[st_rs]['x0']) + (abs(key) * 1.1 + 2.5) * sp_s
            )
            if (in_clipped_key_zone and float(p1[7] + p1[8]) <= 0.08 and float(p1[18]) >= 0.50) or (
                not hd_ok and (
                    (float(p1[7] + p1[8]) <= 0.08 and float(p2[7] + p2[8]) <= 0.08
                     and float(p1[18]) >= 0.50 and float(p2[18]) >= 0.50)
                    or (not crisp_engraved_page and float(p1[7] + p1[8]) <= 0.06 and float(p1[18]) >= 0.50)
                )
            ):
                continue
            kept_sr.append(r_s)
        short_rests = kept_sr
    all_rests = rests + blocks + short_rests
    neural_rests_fn = getattr(_rests_mod, 'neural_rest_candidates', None)
    if neural_rests_fn is not None and neural_on:
        nr_cands = neural_rests_fn(layers, ends, heads, bars, all_rests, weights=sym_w)
        if nr_cands and not crisp_engraved_page and hd_w is not None:
            kept_nr: list[dict] = []
            for r_n in nr_cands:
                if r_n.get('kind') == 'quarter':
                    st_rn = int(r_n['staff'])
                    sp_rn = float(staves[st_rn].get('space') or space)
                    rx_rn = float(r_n['x'])
                    ry_rn = 0.5 * (float(r_n['top']) + float(r_n['bottom']))
                    hd_q_ok = any(
                        int(d['staff']) == st_rn and int(d['ch']) == 3 and float(d['prob']) >= 0.20
                        and abs(float(d['cx']) - rx_rn) <= 1.20 * sp_rn
                        for d in hd_rest_dets
                    )
                    if not hd_q_ok:
                        if float(r_n.get('prob', 1.0)) < 0.50:
                            continue
                        if any(
                            h['staff'] == st_rn and h.get('hollow')
                            and abs(float(h['cx']) - rx_rn) <= 0.65 * sp_rn
                            and 0.50 * sp_rn <= abs(float(h['cy']) - ry_rn) <= 2.60 * sp_rn
                            for h in heads
                        ):
                            continue
                kept_nr.append(r_n)
            nr_cands = kept_nr
        all_rests = all_rests + nr_cands
    if hd_rest_dets:
        bare_hr = layers['bare'] > 0
        bh_hr, bw_hr = bare_hr.shape
        hr_cands: list[tuple[dict, int, int, int, int, float]] = []
        near_crisp_rest_page = crisp_engraved_page
        named_chant_page = (width == 1 and sum(len(m) for m in letters.values()) >= 2)
        for det in hd_rest_dets:
            st_i = int(det['staff'])
            ch = int(det['ch'])
            cx = float(det['cx'])
            cy = float(det['cy'])
            prob = float(det['prob'])
            min_p = (0.65 if near_crisp_rest_page else (0.55 if (named_chant_page and ch == 3) else (0.12 if ch == 3 else (0.20 if ch == 5 else 0.25))))
            if prob < min_p:
                continue
            staff = staves[st_i]
            sp = float(staff.get('space') or space)
            rows = staff['rows']
            right_margin = -0.35 if (ch == 3 and prob >= 0.70 and not near_crisp_rest_page) else 0.55
            if cx <= ends[st_i] + 0.10 * sp or cx > staff['x1'] - right_margin * sp:
                continue
            mid_off = (cy - float(rows[2])) / sp
            if ch == 3 and width == 1 and mid_off < -0.90:
                continue
            if abs(mid_off) > 1.85 and not (ch == 3 and prob >= 0.65 and not near_crisp_rest_page and -3.80 <= mid_off <= 2.00):
                continue
            if any(abs(cx - bx) <= 0.16 * sp for bx in bars.get(st_i, ())):
                continue
            if TIMES and (
                any(sign['x0'] - 0.2 * sp <= cx <= sign['x1'] + 0.2 * sp for sign in times.get(st_i, []))
                or (TIME_COLUMN and other_time({'staff': st_i, 'cx': cx}, staves, begin['starts'], times, sp))
            ):
                continue
            if any(r['staff'] == st_i and abs(float(r['x']) - cx) <= 0.70 * sp
                   and abs(0.5 * (float(r['top']) + float(r['bottom'])) - cy) <= 1.15 * sp for r in all_rests):
                continue
            v_col = 1.05 * sp if ch == 3 else 0.80 * sp
            ov_heads = [h for h in heads if h['staff'] == st_i and abs(float(h['cx']) - cx) <= 0.55 * sp
                        and abs(float(h['cy']) - cy) <= v_col]
            if ov_heads:
                # Allow ultra-high-prob handwritten quarter rests to challenge bogus heads (e.g. a quarter rest's
                # lower bulge misread as a head) in Stage-2 consensus verification (HandDetNet + SymNet-Hand + SymNet).
                can_evict = (
                    ch == 3 and prob >= 0.75 and not near_crisp_rest_page and len(ov_heads) <= 2
                    and (
                        (prob >= 0.80 and all(abs(float(h['cx']) - cx) <= 0.45 * sp for h in ov_heads))
                        or all(
                            (not h.get('stems')
                             or (h.get('notenet') is not None and float(h['notenet']['kind'][3]) >= 0.25)
                             or (h.get('symnet') is not None and float(h['symnet'][:4].sum()) <= 0.15))
                            for h in ov_heads
                        )
                    )
                )
                if not can_evict:
                    continue
            rx_w = max(4, int(round((0.55 if ch == 3 else 0.60) * sp)))
            ry_h = max(4, int(round((1.35 if ch == 3 else (0.95 if ch == 4 else 0.55)) * sp)))
            wx0, wx1 = max(0, int(round(cx)) - rx_w), min(bw_hr, int(round(cx)) + rx_w + 1)
            wy0, wy1 = max(0, int(round(cy)) - ry_h), min(bh_hr, int(round(cy)) + ry_h + 1)
            if wx1 <= wx0 or wy1 <= wy0:
                continue
            win = bare_hr[wy0:wy1, wx0:wx1]
            if int(win.sum()) < max(5, int(round((0.20 if ch == 3 else 0.14) * sp * sp))):
                continue
            ys_w, xs_w = np.nonzero(win)
            bx0, bx1 = wx0 + int(xs_w.min()), wx0 + int(xs_w.max()) + 1
            by0, by1 = wy0 + int(ys_w.min()), wy0 + int(ys_w.max()) + 1
            if (ch == 3 and ((by1 - by0) < 1.05 * sp or (bx1 - bx0) < 0.38 * sp)) or (ch == 4 and (by1 - by0) < 0.80 * sp):
                continue
            if ch == 3:
                # Never allow a HandDetNet quarter-rest proposal to land directly on a real note's stem
                # (when ov_heads was empty only because the rest box centered higher/lower along the stem).
                ov_stem_h = [
                    h for h in heads if h['staff'] == st_i and not h.get('from_handdet')
                    and any(
                        abs(float(s['x']) - cx) <= 0.42 * sp
                        and min(float(h['cy']), float(s['end'])) - 0.35 * sp <= cy <= max(float(h['cy']), float(s['end'])) + 0.35 * sp
                        for s in (h.get('stems') or ())
                    )
                ]
                if ov_stem_h and not ov_heads:
                    ov_heads = ov_stem_h
                # Reject breath commas / upper-staff marks paired with an unrelated lower speck by requiring
                # a single vertically-bridged ink component of genuine quarter-rest height (>= 0.95 * sp).
                _bh_c = max(3, int(round(float(staff.get('thick') or 2.0) + 3))) | 1
                _win_cl = cv2.morphologyEx(win.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((_bh_c, 1), np.uint8))
                _nc, _, _st_c, _ = cv2.connectedComponentsWithStats(_win_cl, connectivity=8)
                _max_ch = int(_st_c[1:, cv2.CC_STAT_HEIGHT].max()) if _nc > 1 else 0
                if _max_ch < int(round((1.20 if width == 1 and prob < 0.50 else 0.95) * sp)):
                    continue
            hr_cands.append((det, bx0, bx1, by0, by1, sp, ov_heads))
        # Stage-2 verification with dual-specialist symnet_hand + SymNet consensus: catches low-threshold
        # Kazan zigzags and felt-tip block rests while maintaining zero false rests on clean_dev and Verovio.
        hr_w = hand_w or sym_w
        if hr_cands and hr_w is not None:
            n_inner_bars_r = sum(
                1 for st_b, st_d in enumerate(staves)
                for bx_b in bars.get(st_b, ())
                if float(st_d['x0']) + 3.0 * space < float(bx_b) < float(st_d['x1']) - 2.0 * space
            )
            hr_pts = [(int(d['staff']), float(d['cx']), float(d['cy'])) for d, *_ in hr_cands]
            hr_probs_h = classify.classify_points(layers, hr_pts, hand_w) if hand_w is not None else None
            hr_probs_s = classify.classify_points(layers, hr_pts, sym_w) if sym_w is not None else None
            evict_head_ids: set[int] = set()
            for idx_hr, (det, bx0, bx1, by0, by1, sp, ov_heads) in enumerate(hr_cands):
                pr = hr_probs_h[idx_hr] if hr_probs_h is not None else hr_probs_s[idx_hr]
                prs = hr_probs_s[idx_hr] if hr_probs_s is not None else pr
                st_i = int(det['staff'])
                ch = int(det['ch'])
                cx = float(det['cx'])
                cy = float(det['cy'])
                prob = float(det['prob'])
                rows = staves[st_i]['rows']
                p_head = float(pr[0] + pr[1] + pr[2] + pr[3])
                p_head_s = float(prs[0] + prs[1] + prs[2] + prs[3])
                p_ns = float(pr[18]) if len(pr) > 18 else 0.0
                if any(r['staff'] == st_i and abs(float(r['x']) - cx) <= 0.70 * sp
                       and abs(0.5 * (float(r['top']) + float(r['bottom'])) - cy) <= 1.15 * sp for r in all_rests):
                    continue
                if ch == 3:
                    qh, qs = float(pr[6]), float(prs[6])
                    if ov_heads:
                        # Require overwhelming multi-network consensus (HandDetNet + SymNet-Hand + SymNet,
                        # or four-network consensus when NoteNet also classifies every overlapping head as FP)
                        # before evicting an overlapping classical head.
                        nn_all_fp = all(
                            h.get('notenet') is not None and float(h['notenet']['kind'][3]) >= 0.85
                            for h in ov_heads
                        )
                        nn_all_susp = all(
                            h.get('notenet') is not None and float(h['notenet']['kind'][3]) >= 0.30
                            for h in ov_heads
                        )
                        had_strong_stem = any(
                            h.get('stems') and not (h.get('symnet') is not None and float(h['symnet'][:4].sum()) <= 0.15)
                            for h in ov_heads
                        )
                        if nn_all_fp and prob >= 0.70 and qh >= 0.95 and qs >= 0.75 and p_head <= 0.03:
                            pass
                        elif (not near_crisp_rest_page and nn_all_susp and prob >= 0.92
                              and (by1 - by0) >= 2.25 * sp and p_head <= 0.06):
                            pass
                        elif had_strong_stem:
                            if not (prob >= 0.80 and qh >= 0.98 and qs >= 0.98 and p_head <= 0.01 and p_head_s <= 0.01):
                                continue
                        elif not (prob >= 0.75 and qh >= 0.95 and qs >= 0.95 and p_head <= 0.02 and p_head_s <= 0.02):
                            continue
                        for oh in ov_heads:
                            evict_head_ids.add(id(oh))
                    elif near_crisp_rest_page:
                        if not (prob >= 0.65 and qh >= 0.90 and qs >= 0.90 and p_head <= 0.04 and p_head_s <= 0.04 and p_ns <= 0.05):
                            continue
                    else:
                        min_q_p = 0.68 if n_inner_bars_r == 0 else 0.55
                        ok_q = (
                            (prob >= min_q_p and max(qh, qs) >= 0.72 and min(p_head, p_head_s) <= 0.12 and p_ns <= 0.12)
                            or (prob >= 0.84 and max(qh, qs) >= 0.62 and min(p_head, p_head_s) <= 0.18 and p_ns <= 0.05)
                            or (prob >= 0.84 and max(qh, qs) >= 0.70 and min(p_head, p_head_s) <= 0.25 and p_ns <= 0.05)
                            or (prob >= 0.88 and p_head_s <= 0.15)
                            or (prob >= 0.85 and p_head <= 0.05 and p_head_s <= 0.05)
                            or (prob >= 0.90 and (by1 - by0) >= 1.60 * sp)
                            or (prob >= 0.83 and (by1 - by0) >= 2.30 * sp and (p_head_s <= 0.10 or p_head <= 0.04))
                            or (prob >= 0.68 and qh >= 0.58 and qs >= 0.58 and p_head <= 0.12)
                            or (n_inner_bars_r > 0 and prob >= 0.16 and qh >= 0.88 and p_head <= 0.05 and p_ns <= 0.09)
                            or (n_inner_bars_r > 0 and prob >= 0.12 and qh >= 0.90 and qs >= 0.88 and p_head <= 0.05)
                        )
                        if not ok_q:
                            continue
                    all_rests.append({
                        'staff': st_i, 'x': 0.5 * (bx0 + bx1), 'x0': bx0, 'x1': bx1,
                        'top': by0, 'bottom': by1, 'middle': (0.5 * (by0 + by1) - float(rows[2])) / sp,
                        'kind': 'quarter', 'length': Fraction(1), 'neural': True, 'from_handdet': True, 'prob': prob,
                    })
                elif ch == 4:
                    p_ns_s = float(prs[18]) if len(prs) > 18 else 0.0
                    if (
                        near_crisp_rest_page
                        or not (prob >= 0.25 and float(pr[7]) >= 0.90 and p_head <= 0.04 and p_ns <= 0.04)
                        or (prs is not pr and float(prs[7]) < 0.15 and p_ns_s >= 0.35 and prob < 0.72)
                    ):
                        continue
                    all_rests.append({
                        'staff': st_i, 'x': 0.5 * (bx0 + bx1), 'x0': bx0, 'x1': bx1,
                        'top': by0, 'bottom': by1, 'middle': (0.5 * (by0 + by1) - float(rows[2])) / sp,
                        'kind': 'eighth', 'length': Fraction(1, 2), 'neural': True, 'from_handdet': True, 'prob': prob,
                    })
                else:
                    bh_p = float(pr[4] + pr[5])
                    bs_p = float(prs[4] + prs[5])
                    if near_crisp_rest_page:
                        ok_b = prob >= 0.70 and bh_p >= 0.95 and bs_p >= 0.95 and p_head <= 0.02 and p_ns <= 0.02
                    else:
                        ok_b = (
                            (prob >= 0.25 and bh_p >= 0.92 and p_head <= 0.04 and p_ns <= 0.04)
                            or (prob >= 0.45 and max(bh_p, bs_p) >= 0.85 and min(bh_p, bs_p) >= 0.65 and p_head <= 0.08)
                            or (prob >= 0.20 and max(bh_p, bs_p) >= 0.92 and min(bh_p, bs_p) >= 0.65 and p_head <= 0.08)
                        )
                    if not ok_b:
                        continue
                    cy_b = 0.5 * (by0 + by1)
                    d_top = cy_b - float(rows[1])
                    d_bot = float(rows[2]) - cy_b
                    hangs = 0.05 * sp <= d_top <= 0.65 * sp
                    sits = 0.05 * sp <= d_bot <= 0.65 * sp
                    if not (hangs or sits):
                        continue
                    if hangs and not sits:
                        blen = Fraction(4)
                    elif sits and not hangs:
                        blen = Fraction(2)
                    else:
                        # Ambiguous middle of space 2: use SymNet/SymNet-Hand whole vs half rest vote, else geometry.
                        w_vote = float(pr[4]) + float(prs[4])
                        h_vote = float(pr[5]) + float(prs[5])
                        blen = Fraction(4) if (w_vote > h_vote + 0.15 or (abs(w_vote - h_vote) <= 0.15 and d_top < d_bot)) else Fraction(2)
                    all_rests.append({
                        'staff': st_i, 'x': 0.5 * (bx0 + bx1), 'x0': bx0, 'x1': bx1,
                        'top': by0, 'bottom': by1, 'middle': (cy_b - float(rows[2])) / sp,
                        'kind': 'block', 'length': blen, 'hangs': hangs, 'sits': sits,
                        'neural': True, 'from_handdet': True, 'prob': prob,
                    })
            if evict_head_ids:
                heads = [h for h in heads if id(h) not in evict_head_ids]
    # Run system-mate quarter-rest rescue AFTER HandDetNet rests are added so HandDetNet quarter rests
    # on one staff can rescue aligned/barline-touching/out-of-staff quarter rests on sibling staves.
    mate_rests_fn = getattr(_rests_mod, 'system_mate_quarter_rests', None)
    if mate_rests_fn is not None and neural_on:
        all_rests = all_rests + mate_rests_fn(layers, ends, heads, bars, all_rests, weights=sym_w)
    # Recover handwritten outlined/hollow whole- or half-rest blocks aligned with a confirmed sibling staff block rest.
    if not crisp_engraved_page and all_rests and layers.get('bare') is not None:
        _bare_br = layers['bare'] > 0
        _ink_br = layers['ink'] > 0
        _bh_br, _bw_br = _bare_br.shape
        _sys_staves_br: dict[int, list[int]] = {}
        for _si_br, _st_br in enumerate(staves):
            _sys_staves_br.setdefault(int(_st_br['system']), []).append(_si_br)
        _sib_rests_add: list[dict] = []
        _sib_rest_evict: set[int] = set()
        for _r_src in list(all_rests):
            if _r_src.get('kind') != 'block':
                continue
            _st_src = int(_r_src['staff'])
            _rx_src = float(_r_src['x'])
            for _st_dst in _sys_staves_br.get(int(staves[_st_src]['system']), ()):
                if _st_dst == _st_src:
                    continue
                _dst = staves[_st_dst]
                _sp_dst = float(_dst.get('space') or space)
                if any(int(r['staff']) == _st_dst and abs(float(r['x']) - _rx_src) <= 1.5 * _sp_dst
                       for r in all_rests + _sib_rests_add):
                    continue
                _wx0 = max(0, int(round(_rx_src - 1.45 * _sp_dst)))
                _wx1 = min(_bw_br, int(round(_rx_src + 1.45 * _sp_dst)))
                if _wx1 - _wx0 < max(6, int(round(0.75 * _sp_dst))):
                    continue
                _r1, _r2, _r3 = float(_dst['rows'][1]), float(_dst['rows'][2]), float(_dst['rows'][3])
                _hy0 = max(0, int(round(_r1 + 0.14 * _sp_dst)))
                _hy1 = min(_bh_br, int(round(_r2 - 0.14 * _sp_dst)))
                _sy0 = max(0, int(round(_r2 + 0.14 * _sp_dst)))
                _sy1 = min(_bh_br, int(round(_r3 - 0.14 * _sp_dst)))
                if _hy1 <= _hy0 + 2 or _sy1 <= _sy0 + 2:
                    continue
                _hband = _bare_br[_hy0:_hy1, _wx0:_wx1]
                _sband = _bare_br[_sy0:_sy1, _wx0:_wx1]
                _hcol = _hband.any(axis=0)
                _scol = _sband.any(axis=0)
                _hcov, _scov = float(_hcol.mean()), float(_scol.mean())
                _pick = None
                if _hcov < 0.28 and _r_src.get('sits') and not _r_src.get('hangs') \
                        and Fraction(_r_src.get('length', 0)) == Fraction(2):
                    _ihy0 = max(0, int(round(_r1 + 0.28 * _sp_dst)))
                    _ihy1 = min(_bh_br, int(round(_r2 - 0.18 * _sp_dst)))
                    if _ihy1 > _ihy0 + 2:
                        _ihband = _ink_br[_ihy0:_ihy1, _wx0:_wx1]
                        _ihcol = _ihband.any(axis=0)
                        if float(_ihcol.mean()) >= 0.28:
                            _pick = (_ihy0, _ihy1, _ihband, _ihcol, False, Fraction(2))
                if _pick is None and _scov >= 0.28 and _hcov <= 0.10:
                    _pick = (_sy0, _sy1, _sband, _scol, False, Fraction(2))
                elif _pick is None and _hcov >= 0.28 and _scov <= 0.10:
                    _ys_h_chk = np.nonzero(_hband.any(axis=1))[0]
                    _sit_sib_h = (
                        _r_src.get('sits') and not _r_src.get('hangs')
                        and Fraction(_r_src.get('length', 0)) == Fraction(2)
                        and _ys_h_chk.size > 0
                        and abs(_r2 - (_hy0 + int(_ys_h_chk[-1]))) <= abs((_hy0 + int(_ys_h_chk[0])) - _r1) + 0.20 * _sp_dst
                    )
                    if _sit_sib_h:
                        _pick = (_hy0, _hy1, _hband, _hcol, False, Fraction(2))
                    else:
                        _pick = (_hy0, _hy1, _hband, _hcol, True, Fraction(4))
                if _pick is None:
                    continue
                _py0, _py1, _pband, _pcol, _is_hang, _blen = _pick
                _xs_on = np.nonzero(_pcol)[0]
                if _xs_on.size == 0:
                    continue
                _lx0, _lx1 = int(_xs_on[0]), int(_xs_on[-1])
                _w_blk = _lx1 - _lx0 + 1
                if not (0.75 * _sp_dst <= _w_blk <= 2.10 * _sp_dst):
                    continue
                if float(_pcol[_lx0:_lx1 + 1].mean()) < 0.85:
                    continue
                _ys_on = np.nonzero(_pband[:, _lx0:_lx1 + 1].any(axis=1))[0]
                _top_b, _bot_b = _py0 + int(_ys_on[0]), _py0 + int(_ys_on[-1])
                _bx0_b, _bx1_b = _wx0 + _lx0, _wx0 + _lx1
                # Allow replacing a stemless hollow phantom head formed directly by the outlined rest box itself,
                # while refusing if any real stemmed or outside-band head sits near the rest column.
                _near_hs = [
                    h for h in heads
                    if int(h['staff']) == _st_dst and abs(float(h['cx']) - _rx_src) <= 1.35 * _sp_dst
                ]
                _box_cand_hs = [
                    h for h in _near_hs
                    if h.get('hollow') and not h.get('stems')
                    and _top_b - 0.40 * _sp_dst <= float(h['cy']) <= _bot_b + 0.40 * _sp_dst
                    and _bx0_b - 0.50 * _sp_dst <= float(h['cx']) <= _bx1_b + 0.50 * _sp_dst
                ]
                _box_ph_hs = [
                    h for h in _box_cand_hs
                    if not (
                        h.get('notenet') is not None and float(h['notenet']['kind'][2]) >= 0.85
                        and ((h.get('symnet') is not None and float(h['symnet'][2]) >= 0.85) or h.get('handdet_ch') == 2)
                    )
                ]
                _guarded_box_hs = [h for h in _box_cand_hs if h not in _box_ph_hs]
                _other_hs = [
                    h for h in _near_hs
                    if h not in _box_ph_hs
                    and (float(_dst['rows'][0]) - 0.65 * _sp_dst <= float(h['cy']) <= float(_dst['rows'][4]) + 0.65 * _sp_dst
                         or bool(h.get('stems')))
                    and not (
                        not _is_hang
                        and not h.get('stems') and h.get('hollow')
                        and float(h['place']) <= -0.5
                        and float(h['cy']) >= float(_dst['rows'][2])
                    )
                ]
                if _other_hs:
                    continue
                if _printed_photocopy_page and not (_box_ph_hs or _guarded_box_hs):
                    continue
                for _ph in _box_ph_hs:
                    _sib_rest_evict.add(id(_ph))
                _sib_rests_add.append({
                    'staff': _st_dst, 'x': 0.5 * (_bx0_b + _bx1_b), 'x0': _bx0_b, 'x1': _bx1_b,
                    'top': _top_b, 'bottom': _bot_b, 'middle': (0.5 * (_top_b + _bot_b) - _r2) / _sp_dst,
                    'kind': 'block', 'length': _blen, 'hangs': _is_hang, 'sits': not _is_hang,
                    'sibling_block': True,
                })
        if _sib_rests_add:
            all_rests = all_rests + _sib_rests_add
            if _sib_rest_evict:
                heads = [h for h in heads if id(h) not in _sib_rest_evict]
    # Deduplicate overlapping/same-position rests produced by classical, neural, and HandDetNet detectors
    # (e.g. hand_zig quarter rest + SymNet neural quarter rest 7px apart on triodion-prodigal Bar 1).
    if len(all_rests) >= 2:
        dedup_rests: list[dict] = []
        # Prefer classical / high-prob rests first so neural duplicates drop cleanly.
        for r_cand in sorted(all_rests, key=lambda r: (bool(r.get('neural')), -float(r.get('prob', 1.0)))):
            st_r = r_cand['staff']
            sp_r = float(staves[st_r].get('space') or space)
            rx = float(r_cand['x'])
            ry = 0.5 * (float(r_cand['top']) + float(r_cand['bottom']))
            rx0, rx1 = float(r_cand.get('x0', rx)), float(r_cand.get('x1', rx))
            is_dup = False
            for r_ex in dedup_rests:
                if r_ex['staff'] != st_r:
                    continue
                ex_x = float(r_ex['x'])
                ex_y = 0.5 * (float(r_ex['top']) + float(r_ex['bottom']))
                if abs(ry - ex_y) > 1.25 * sp_r:
                    continue
                ex_x0, ex_x1 = float(r_ex.get('x0', ex_x)), float(r_ex.get('x1', ex_x))
                ov = min(rx1, ex_x1) - max(rx0, ex_x0)
                if abs(rx - ex_x) <= 0.72 * sp_r or ov >= 0.25 * sp_r:
                    is_dup = True
                    break
            if not is_dup:
                dedup_rests.append(r_cand)
        all_rests = dedup_rests
    all_rests.extend(_rests_mod.stacked_quarters(layers, all_rests, heads))
    # Trim margin artifacts strictly past a system's closing barline when >= 2 staves end together near x1
    # with zero following stemmed notes (e.g. cropped photocopy right-margin hyphens/ledger stubs).
    _by_sys_end: dict[int, list[int]] = {}
    for _si_e, _st_e in enumerate(staves):
        _by_sys_end.setdefault(int(_st_e['system']), []).append(_si_e)
    for _sids_e in _by_sys_end.values():
        if len(_sids_e) < 2:
            continue
        _end_bars_e = [float(bars[_s][-1]) for _s in _sids_e if bars.get(_s)]
        if len(_end_bars_e) < 2:
            continue
        _bx_end = float(np.median(_end_bars_e))
        if sum(1 for _b in _end_bars_e if abs(_b - _bx_end) <= 0.6 * space) < len(_sids_e):
            continue
        _max_x1_e = max(float(staves[_s]['x1']) for _s in _sids_e)
        if not (0.2 * space <= _max_x1_e - _bx_end <= 3.0 * space):
            continue
        _past_heads = [
            h for h in heads
            if h['staff'] in _sids_e and _bx_end + 0.5 * space < float(h['cx']) < _max_x1_e - 0.15 * space
        ]
        _past_stemmed = [h for h in _past_heads if h.get('stems')]
        if _past_stemmed and not (len(_sids_e) >= 3 and len({h['staff'] for h in _past_heads}) <= 1):
            continue
        _sid_set_e = set(_sids_e)
        heads = [h for h in heads if not (h['staff'] in _sid_set_e and float(h['cx']) > _bx_end + 0.3 * space)]
        all_rests = [r for r in all_rests if not (r['staff'] in _sid_set_e and float(r['x']) > _bx_end + 0.3 * space)]
    opening_meter, meter_changes = page_meter(layers, begin['starts'], times, ends)
    effective_meter = opening_meter or meter_before
    prelim_beats = Fraction(effective_meter[0] * 4, effective_meter[1]) if effective_meter else None
    has_6beat_meter = (
        prelim_beats is None or prelim_beats >= Fraction(6)
        or any(
            m_t and m_t[1] and Fraction(int(m_t[0]) * 4, int(m_t[1])) >= Fraction(6)
            for ch_list in meter_changes.values() for _, m_t in ch_list
        )
    )
    dot_ok_bases = (Fraction(4), Fraction(2), Fraction(1), Fraction(1, 2)) if has_6beat_meter else (
        Fraction(2), Fraction(1), Fraction(1, 2)
    )
    for rest in all_rests:
        base_len = Fraction(rest.get('length', 1))
        if base_len in dot_ok_bases and rest_dot(layers, rest, bars=bars.get(rest['staff'])):
            rest['length'] = base_len * Fraction(3, 2)
            rest['dot'] = True
    # Split a witnessed beamed eighth-note stem stolen by an adjacent-step hollow half note:
    # a hollow half note (hole >= 0.20) never owns a beamed stem; when it carries both a plain stem and an
    # opposing witnessed beamed stem, detach the beamed stem onto its touching 2nd-interval filled notehead.
    if not crisp_engraved_page and heads:
        _ink_bm = layers['ink'] > 0
        _bh_bm, _bw_bm = _ink_bm.shape
        _spawned_bm: list[dict] = []
        for _hh in heads:
            if not _hh.get('hollow') or float(_hh.get('hole', 0.0) or 0.0) < 0.20:
                continue
            _stms_h = _hh.get('stems') or []
            if len(_stms_h) != 2 or {s['direction'] for s in _stms_h} != {'up', 'down'}:
                continue
            _wit_stms = [
                s for s in _stms_h
                if any(m.get('beam') and m.get('witness') for m in (s.get('marks') or ()))
            ]
            _pln_stms = [
                s for s in _stms_h
                if not any(m.get('beam') for m in (s.get('marks') or ()))
            ]
            if len(_wit_stms) != 1 or len(_pln_stms) != 1:
                continue
            _sb_w, _sb_p = _wit_stms[0], _pln_stms[0]
            _dir_w = _sb_w['direction']
            _st_idx_h = int(_hh['staff'])
            _st_ref_h = staves[_st_idx_h]
            _sp_bm = float(_st_ref_h.get('space') or space)
            _new_pl = float(round(float(_hh['place'])) + (1 if _dir_w == 'up' else -1))
            _new_cy = float(_st_ref_h['rows'][2] - 0.5 * _sp_bm * _new_pl)
            _new_cx = float(_sb_w['x']) + (-0.32 * _sp_bm if _dir_w == 'up' else 0.32 * _sp_bm)
            if any(
                o is not _hh and o['staff'] == _st_idx_h
                and abs(float(o['cx']) - _new_cx) <= 0.55 * _sp_bm
                and abs(float(o['place']) - _new_pl) <= 0.75
                for o in heads
            ):
                continue
            _ix0 = max(0, int(round(_new_cx - 0.35 * _sp_bm)))
            _ix1 = min(_bw_bm, int(round(_new_cx + 0.35 * _sp_bm)) + 1)
            _iy0 = max(0, int(round(_new_cy - 0.28 * _sp_bm)))
            _iy1 = min(_bh_bm, int(round(_new_cy + 0.28 * _sp_bm)) + 1)
            if _ix1 <= _ix0 + 2 or _iy1 <= _iy0 + 2 or float(_ink_bm[_iy0:_iy1, _ix0:_ix1].mean()) < 0.30:
                continue
            _t_w = max(1, int((_hh.get('tails') or {}).get(_dir_w, 1)))
            _hh['stems'] = [_sb_p]
            _hh['tails'] = {}
            _spawned_bm.append({
                'staff': _st_idx_h,
                'cx': _new_cx, 'cy': _new_cy,
                'x0': int(round(_new_cx - 0.50 * _sp_bm)), 'x1': int(round(_new_cx + 0.50 * _sp_bm)),
                'y0': int(round(_new_cy - 0.42 * _sp_bm)), 'y1': int(round(_new_cy + 0.42 * _sp_bm)),
                'place': _new_pl, 'hollow': False, 'hole': 0.0, 'dot': False,
                'stems': [_sb_w], 'tails': {_dir_w: _t_w},
            })
        if _spawned_bm:
            heads.extend(_spawned_bm)

    # Final post-stem ledger-crossing suppression: drop classical even-step ledger-line ghost heads
    # sitting directly beneath/above a stemmed outer notehead at the exact same horizontal position.
    if not crisp_engraved_page and len(heads) >= 2:
        _post_ledg_drop: set[int] = set()
        for h_ld in heads:
            if _symbols_mod.ledger_fragment(h_ld, heads, float(staves[int(h_ld['staff'])].get('space') or space)):
                _post_ledg_drop.add(id(h_ld))
                continue
            if h_ld.get('hollow') or h_ld.get('from_handdet') or len(h_ld.get('stems') or ()) != 1:
                continue
            pl_ld = float(h_ld['place'])
            if abs(pl_ld) < 5.8 or abs(pl_ld - round(pl_ld)) > 0.22 or int(round(abs(pl_ld))) % 2 != 0:
                continue
            sp_ld = float(staves[int(h_ld['staff'])].get('space') or space)
            dir_ld = h_ld['stems'][0]['direction']
            if any(
                o is not h_ld and o['staff'] == h_ld['staff'] and not o.get('hollow')
                and abs(float(o['cx']) - float(h_ld['cx'])) <= 0.25 * sp_ld
                and ((pl_ld > 0 and 0.60 <= float(o['place']) - pl_ld <= 1.25)
                     or (pl_ld < 0 and 0.60 <= pl_ld - float(o['place']) <= 1.25))
                and any(os_s['direction'] == dir_ld for os_s in (o.get('stems') or ()))
                for o in heads
            ):
                _post_ledg_drop.add(id(h_ld))
        if _post_ledg_drop:
            heads = [h for h in heads if id(h) not in _post_ledg_drop]

    # Trim barline-touching ledger smudges on hollow stemless heads so x/cx reflects the actual notehead body
    # (prevents a barline-connected ledger line from pulling cx left/right out of its vertical chord column).
    if not crisp_engraved_page and heads and layers.get('bare') is not None:
        _bare_bt = layers['bare'] > 0
        _bh_bt, _bw_bt = _bare_bt.shape
        for _h_bt in heads:
            if not _h_bt.get('hollow') or _h_bt.get('stems'):
                continue
            _si_bt = int(_h_bt['staff'])
            _sp_bt = float(staves[_si_bt].get('space') or space)
            if float(_h_bt['x1'] - _h_bt['x0'] + 1) < 1.85 * _sp_bt:
                continue
            _bxs_bt = [
                float(_bx) for _bx in bars.get(_si_bt, ())
                if float(_h_bt['x0']) - 0.20 * _sp_bt <= float(_bx) <= float(_h_bt['x1']) + 0.20 * _sp_bt
            ]
            if len(_bxs_bt) != 1:
                continue
            _bx_bt = _bxs_bt[0]
            _y0_bt = max(0, int(_h_bt['y0']))
            _y1_bt = min(_bh_bt, int(_h_bt['y1']) + 1)
            _x0_bt = max(0, int(_h_bt['x0']))
            _x1_bt = min(_bw_bt, int(_h_bt['x1']) + 1)
            if _y1_bt <= _y0_bt + 2 or _x1_bt <= _x0_bt + 4:
                continue
            _col_d_bt = _bare_bt[_y0_bt:_y1_bt, _x0_bt:_x1_bt].mean(axis=0)
            if abs(_bx_bt - float(_x0_bt)) <= 0.45 * _sp_bt:
                _active_cols = [xi for xi, d in enumerate(_col_d_bt) if _x0_bt + xi > _bx_bt + 0.35 * _sp_bt and d >= 0.58]
                if len(_active_cols) >= max(4, int(round(0.55 * _sp_bt))):
                    _nx0 = _x0_bt + min(_active_cols)
                    _nx1 = _x0_bt + max(_active_cols)
                    _gap_l = max(0, int(_bx_bt - _x0_bt + 3))
                    _gap_r = min(_nx0 - _x0_bt, len(_col_d_bt))
                    _body_mean = float(_col_d_bt[_nx0 - _x0_bt:_nx1 - _x0_bt + 1].mean())
                    if _nx0 - _bx_bt >= 0.70 * _sp_bt and _gap_r > _gap_l and _body_mean >= 0.70 and float(_col_d_bt[_gap_l:_gap_r].mean()) < 0.48:
                        _h_bt['x0'] = _nx0
                        _h_bt['x1'] = _nx1
                        _h_bt['cx'] = 0.5 * (_nx0 + _nx1)
            elif abs(_bx_bt - float(_h_bt['x1'])) <= 0.45 * _sp_bt:
                _active_cols = [xi for xi, d in enumerate(_col_d_bt) if _x0_bt + xi < _bx_bt - 0.35 * _sp_bt and d >= 0.58]
                if len(_active_cols) >= max(4, int(round(0.55 * _sp_bt))):
                    _nx0 = _x0_bt + min(_active_cols)
                    _nx1 = _x0_bt + max(_active_cols)
                    _gap_l = max(0, _nx1 + 1 - _x0_bt)
                    _gap_r = min(len(_col_d_bt), int(_bx_bt - _x0_bt - 2))
                    _body_mean = float(_col_d_bt[_nx0 - _x0_bt:_nx1 - _x0_bt + 1].mean())
                    if _bx_bt - _nx1 >= 0.70 * _sp_bt and _gap_r > _gap_l and _body_mean >= 0.70 and float(_col_d_bt[_gap_l:_gap_r].mean()) < 0.48:
                        _h_bt['x0'] = _nx0
                        _h_bt['x1'] = _nx1
                        _h_bt['cx'] = 0.5 * (_nx0 + _nx1)

    parts = [[] for _ in range(width)]
    notes, part_notes = [], []
    note_pairs: list[tuple[dict, dict]] = []
    heads.extend(_symbols_mod.partial_whole_notes(layers, heads, holds, clefs, keys, symbols['signs'] + found))
    heads = _symbols_mod.without_split_slashes(layers, heads)
    heads = _symbols_mod.without_annotation_arrows(layers, heads, bars)
    heads = _symbols_mod.without_accidental_heads(layers, heads, bars)
    _symbols_mod.restore_unison_stems(layers, heads, bars)
    _symbols_mod.handwritten_cadence(layers, heads, holds, bars)
    heads = articulations.without_dot_stems(heads, staves, width, layers['bare'])
    heads = ornaments.without_symbol_heads(layers['ink'], staves, heads, ornament_boxes)
    heads.extend(_meter_mod.quarters_after_change(layers, heads, times, bars, all_rests))
    heads.extend(_symbols_mod.wide_whole_chords(layers, heads, bars, all_rests))
    from . import paired_notes, scan_barlines
    scan_barlines.align_before_repeat(grey, staves, heads, bars)
    scan_barlines.restore_single_bars(layers, heads, bars)
    scan_barlines.restore_held_bars(layers, heads, bars, holds)
    if layers.get('_handwritten_page'):
        _rests_mod.restore_last_rests(layers, bars, heads, all_rests)
    heads.extend(paired_notes.recover(layers, heads, bars, all_rests))
    heads.extend(paired_notes.held_notes(layers, heads, bars, holds, all_rests))
    from . import ocr, scan_chords, scan_navigation
    triple = None
    if width == 1 and ocr.program():
        triple = scan_navigation.divide_endings(grey, staves, heads, bars, page_repeats)
    if layers.get('_handwritten_page') and ocr.program():
        ending_rows = [dict(staff, barlines=bars.get(i, ())) for i, staff in enumerate(staves)]
        layers['ending_captions'] = list(scan_navigation.endings(grey, ending_rows))
        heads = scan_navigation.without_numbers(heads, layers['ending_captions'])
    if width == 1 and not prelim_beats:
        heads.extend(scan_chords.example_wholes(layers, heads, bars, ends))
    scan_chords.recover(layers, heads, bars)
    _ledger_mod.restore_quarters(layers, heads, bars, all_rests, nn_w)
    _ledger_mod.restore_upper_halves(layers, heads, bars, all_rests)
    _ledger_mod.restore_sharp_half(layers, heads, bars, all_rests)
    from . import scan_half_stems
    scan_half_stems.recover(layers, heads, bars, holds)
    from . import beams as _beams_mod
    _beams_mod.restore(layers, heads, bars, all_rests, prelim_beats)
    from . import scan_signs
    scan_signs.recover(layers, heads, bars, graces, all_rests)
    bass_changes = piano.bass_changes(layers, reduced, clefs, bars, heads)
    if diamond_cues:
        from .drone import separate_diamonds
        separate_diamonds(staves, heads, diamond_cues)
    if width == 1:
        scan_barlines.restore_thick_bars(layers, heads, bars, prelim_beats)
    scan_barlines.restore_signed_bars(layers, heads, bars)
    _symbols_mod.restore_solo_bars(layers, heads, bars)
    if width == 1 and not diamond_cues and layers.get('_handwritten_page'):
        from .drone import bracketed_isons, opening_isons
        lifted = opening_isons(staves, heads, bars, letters)
        lifted.extend(bracketed_isons(layers, heads, bars, letters))
        if lifted:
            removed = {id(h) for h in lifted}
            heads = [h for h in heads if id(h) not in removed]
            layers['ocr_breves'].extend(dict(h, is_breve=True) for h in lifted)
    # A natural can identify a quarter note that touches a stemless ison cue.
    if width == 1 and not diamond_cues and not any(letters.values()) and layers.get('crisp_page'):
        heads, cues = stemless_isons(staves, heads, bars, all_rests)
        if not cues:
            from .drone import small_isons
            heads, cues = small_isons(layers, heads, bars)
        if cues:
            letters = cues
            layers['ocr_breves'].extend(dict(m['head'], is_breve=True) for row in cues.values()
                                         for m in row if not m.get('unison'))
    def column_plan(index: int) -> list[list[list[dict]]]:
        staff_heads = [head for head in heads if head['staff'] == index]
        return staff_columns(staves[index], staff_heads, bars[index], space, bar_beats=prelim_beats,
                             meter_changes=meter_changes.get(index))

    plans = {index: column_plan(index) for index in range(len(staves))}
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
                bx0, bx1 = _bar_span(st_bars, bar_i)
                if any(bx0 <= rx <= bx1 for rx in st_frac_rests):
                    continue
                for v_id in (1, 2):
                    v_evs = [ev for col in bar_cols for ev in col if ev.get('voice') == v_id]
                    if not v_evs:
                        continue
                    # Sum unique-column voice durations in this bar.
                    col_durs = []
                    nomark_heads = []
                    thick_16th_heads = []
                    zero_hole_half_heads = []
                    weak_dot_cols = []
                    for col in bar_cols:
                        ce = [ev for ev in col if ev.get('voice') == v_id]
                        if not ce:
                            continue
                        col_d = min(ev['length'] for ev in ce)
                        col_durs.append(col_d)
                        col_weak_heads = []
                        col_soft_dot_heads = []
                        for ev in ce:
                            h_ev = ev.get('head')
                            want_dir = 'up' if v_id == 1 else 'down'
                            if h_ev is not None and h_ev.get('stemnet_nomark_01') == want_dir and ev['length'] == Fraction(1, 2):
                                nomark_heads.append((h_ev, want_dir))
                            if (not crisp_engraved_page and h_ev is not None and len(ce) == 1
                                    and ev['length'] == Fraction(1, 4)):
                                st_m = next((s for s in (h_ev.get('stems') or ()) if s['direction'] == want_dir), None)
                                mks = (st_m.get('marks') or []) if st_m is not None else []
                                if not mks or max((float(m.get('thick', 0.0)) for m in mks), default=0.0) >= 0.80 \
                                        or not all(m.get('witness') for m in mks):
                                    thick_16th_heads.append((h_ev, want_dir))
                            if (not crisp_engraved_page and h_ev is not None and len(ce) == 1
                                    and ev['length'] == Fraction(2) and h_ev.get('hollow') and h_ev.get('net_flip')
                                    and float(h_ev.get('hole', 0.0) or 0.0) < 0.02):
                                h_sy = h_ev.get('symnet')
                                if h_sy is not None and float(h_sy[0]) >= 0.95 and float(h_sy[1]) <= 0.03:
                                    zero_hole_half_heads.append(h_ev)
                            if h_ev is not None and h_ev.get('dot'):
                                nn_d = h_ev.get('notenet')
                                if not h_ev.get('dot_sure') and nn_d is not None and float(nn_d['dot'][0]) >= 0.90 and float(nn_d['dot'][1]) <= 0.10:
                                    col_weak_heads.append(h_ev)
                                elif _printed_photocopy_page and not crisp_engraved_page and (nn_d is None or float(nn_d['dot'][1]) < 0.75):
                                    col_soft_dot_heads.append(h_ev)
                        if col_weak_heads and len(col_weak_heads) == len(ce) and col_d in (Fraction(3, 2), Fraction(3)):
                            weak_dot_cols.append((col_weak_heads, col_d // 3, True))
                        elif col_soft_dot_heads and len(col_soft_dot_heads) == len(ce) and col_d in (Fraction(3, 2), Fraction(3)):
                            weak_dot_cols.append((col_soft_dot_heads, col_d // 3, False))
                    sum_v = sum(col_durs, Fraction(0))
                    frac_cols = sum(1 for d in col_durs if d % 1 != 0)
                    st_any_rest = any(
                        bx0 <= 0.5 * (r['x0'] + r['x1']) <= bx1
                        for r in all_rests if r.get('staff') == index
                    )
                    sib_exact = any(
                        sib_i != index and staves[sib_i]['system'] == staff['system']
                        and bar_i < len(plans[sib_i]) and plans[sib_i][bar_i]
                        and sum(
                            (min(e['length'] for e in c_s if not e.get('rest'))
                             for c_s in plans[sib_i][bar_i] if any(not e.get('rest') for e in c_s)),
                            Fraction(0),
                        ) == prelim_beats
                        for sib_i in range(len(staves))
                    )
                    all_bar_frac_cols = sum(1 for c in bar_cols if any(ev['length'] % 1 != 0 for ev in c))
                    if (len(nomark_heads) == 1 and all_bar_frac_cols == 1
                            and (sum_v == prelim_beats - Fraction(1, 2)
                                 or (sum_v == prelim_beats + Fraction(1, 2) and frac_cols == 1
                                     and any(ev['length'] == Fraction(2) for ev in v_evs)))):
                        h_rev, d_rev = nomark_heads[0]
                        h_rev.setdefault('tails', {})[d_rev] = 0
                        h_rev.pop('stemnet_nomark_01', None)
                        h_rev.pop('stemnet_flip', None)
                        reverted = True
                    elif (not st_any_rest and sib_exact and sum_v + 1 == prelim_beats and all_bar_frac_cols == 2
                          and _music.slurred_quarters(bar_cols, v_id, prelim_beats)):
                        reverted = True
                    elif (not crisp_engraved_page and not st_any_rest and len(thick_16th_heads) == 1
                          and frac_cols == 1 and sum_v == prelim_beats - Fraction(3, 4)):
                        h_16, d_16 = thick_16th_heads[0]
                        h_16.setdefault('tails', {})[d_16] = 0
                        reverted = True
                    elif (not crisp_engraved_page and not st_any_rest and len(zero_hole_half_heads) == 1
                          and sum_v == prelim_beats + Fraction(1)):
                        mate_exact_z = sib_exact or any(
                            ov_z != v_id
                            and sum(
                                (min(e['length'] for e in c_z if e.get('voice') == ov_z)
                                 for c_z in bar_cols if any(e.get('voice') == ov_z for e in c_z)),
                                Fraction(0),
                            ) == prelim_beats
                            for ov_z in (1, 2)
                        )
                        if mate_exact_z:
                            zero_hole_half_heads[0]['hollow'] = False
                            reverted = True
                    elif len(weak_dot_cols) == 1 and sum_v - weak_dot_cols[0][1] == prelim_beats \
                            and (weak_dot_cols[0][2] or (not st_any_rest and sib_exact)):
                        for h_wd in weak_dot_cols[0][0]:
                            h_wd['dot'] = False
                        reverted = True
                    elif (_printed_photocopy_page and not crisp_engraved_page and not st_any_rest and sib_exact
                          and prelim_beats == Fraction(4) and sum_v == Fraction(6)
                          and not any(
                              float(ch_x) <= bx1 and m_t and m_t[1]
                              and Fraction(int(m_t[0]) * 4, int(m_t[1])) >= Fraction(6)
                              for ch_x, m_t in meter_changes.get(index, ())
                          )):
                        _wh_dots = [
                            ev.get('head') for col in bar_cols for ev in col
                            if ev.get('voice') == v_id and ev.get('length') == Fraction(6)
                            and ev.get('head') is not None and ev['head'].get('dot')
                            and ev['head'].get('hollow') and not ev['head'].get('stems')
                        ]
                        if _wh_dots and len(col_durs) == 1:
                            for _h_wd6 in _wh_dots:
                                _h_wd6['dot'] = False
                            reverted = True
                    elif (_printed_photocopy_page and not crisp_engraved_page and not st_any_rest and frac_cols == 1
                          and sum_v + Fraction(3, 2) == prelim_beats):
                        # Toner-filled dotted half note misread as dotted quarter (3/2 -> 3) leaving bar 3/2 beats short.
                        sib_or_mate_ok = sib_exact or any(
                            ov_id != v_id
                            and sum(
                                (min(e['length'] for e in c_o if e.get('voice') == ov_id)
                                 for c_o in bar_cols if any(e.get('voice') == ov_id for e in c_o)),
                                Fraction(0),
                            ) == prelim_beats
                            for ov_id in (1, 2)
                        )
                        if sib_or_mate_ok:
                            dq_cols = [
                                [ev.get('head') for ev in col if ev.get('voice') == v_id]
                                for col in bar_cols
                                if any(ev.get('voice') == v_id for ev in col)
                                and min(ev['length'] for ev in col if ev.get('voice') == v_id) == Fraction(3, 2)
                            ]
                            if len(dq_cols) == 1 and all(
                                h_dq is not None and not h_dq.get('hollow') and h_dq.get('dot')
                                and not any((h_dq.get('tails') or {}).values())
                                for h_dq in dq_cols[0]
                            ):
                                for h_dq in dq_cols[0]:
                                    h_dq['hollow'] = True
                                reverted = True
                # Synchronize an unflagged opposing stem on a double-stemmed single unison filled notehead when
                # the flagged voice matches prelim_beats exactly while the unflagged voice overflows by +1/2 beat
                # and is followed by another simultaneous double-stemmed unison note in the same bar.
                if not crisp_engraved_page and not reverted and len(bar_cols) >= 2:
                    v1_tot = sum(
                        (min(e['length'] for e in c if e.get('voice') == 1)
                         for c in bar_cols if any(e.get('voice') == 1 for e in c)),
                        Fraction(0),
                    )
                    v2_tot = sum(
                        (min(e['length'] for e in c if e.get('voice') == 2)
                         for c in bar_cols if any(e.get('voice') == 2 for e in c)),
                        Fraction(0),
                    )
                    all_single_head_cols = all(
                        len(c) == 1 or (len(c) == 2 and c[0].get('head') is not None and c[0].get('head') is c[1].get('head'))
                        for c in bar_cols
                    )
                    good_v = 1 if v1_tot == prelim_beats and v2_tot != prelim_beats else (
                        2 if v2_tot == prelim_beats and v1_tot != prelim_beats else 0
                    )
                    over_tot = v2_tot if good_v == 1 else (v1_tot if good_v == 2 else Fraction(0))
                    if good_v and (over_tot == prelim_beats + Fraction(1, 2)
                                   or (all_single_head_cols and over_tot > 0 and over_tot % 1 == Fraction(1, 2))):
                        over_dir = 'down' if good_v == 1 else 'up'
                        good_dir = 'up' if good_v == 1 else 'down'
                        asym_unisons = []
                        for ci_u, col_u in enumerate(bar_cols):
                            if len(col_u) == 2 and col_u[0].get('head') is not None and col_u[0].get('head') is col_u[1].get('head'):
                                hu = col_u[0]['head']
                                adj_unison = any(
                                    0 <= nb_i < len(bar_cols)
                                    and len(bar_cols[nb_i]) == 2
                                    and bar_cols[nb_i][0].get('head') is not None
                                    and bar_cols[nb_i][0].get('head') is bar_cols[nb_i][1].get('head')
                                    for nb_i in (ci_u - 1, ci_u + 1)
                                )
                                if (not hu.get('hollow') and adj_unison
                                        and int((hu.get('tails') or {}).get(good_dir, 0)) == 1
                                        and int((hu.get('tails') or {}).get(over_dir, 0)) == 0):
                                    asym_unisons.append(hu)
                        if len(asym_unisons) == 1:
                            asym_unisons[0].setdefault('tails', {})[over_dir] = 1
                            reverted = True
            if reverted:
                plans[index] = column_plan(index)
    elif prelim_beats is None and not crisp_engraved_page and not _printed_photocopy_page:
        for index, staff in enumerate(staves):
            reverted_u = False
            st_bars = bars.get(index, [])
            st_rest_xs = [0.5 * (r['x0'] + r['x1']) for r in all_rests if r.get('staff') == index]
            for bar_i, bar_cols in enumerate(plans[index]):
                if len(bar_cols) < 4:
                    continue
                bx0, bx1 = _bar_span(st_bars, bar_i)
                if any(bx0 <= rx <= bx1 for rx in st_rest_xs):
                    continue
                frac_evs = [ev for col in bar_cols for ev in col if ev['length'] % 1 != 0]
                if len(frac_evs) == 1 and frac_evs[0]['length'] == Fraction(1, 2):
                    ev0 = frac_evs[0]
                    h0 = ev0.get('head')
                    d0 = 'up' if ev0.get('voice') == 1 else 'down'
                    sym0 = h0.get('symnet') if h0 is not None else None
                    if (h0 is not None and h0.get('stemnet_nomark_01') == d0
                            and sym0 is not None and float(sym0[0]) >= 0.98):
                        h0.setdefault('tails', {})[d0] = 0
                        h0.pop('stemnet_nomark_01', None)
                        h0.pop('stemnet_flip', None)
                        reverted_u = True
            if reverted_u:
                plans[index] = column_plan(index)
    # In metered 3/4 or 4/4 scores, an interior full bar with zero rests whose voice is 1 beat short of the
    # measure (2 beats in 3/4 or 3 beats in 4/4) with a unique undotted hollow half-note column while a sibling
    # voice or staff in the same system+measure sums to prelim_beats is a missed/faded dot when supported by
    # NoteNet dot probability or a right-side dot speck strictly before the next column.
    if (prelim_beats == Fraction(3) or (_printed_photocopy_page and prelim_beats == Fraction(4))) and len(staves) >= 2:
        bare_dot = layers['bare'] > 0
        bh_d, bw_d = bare_dot.shape
        by_sys_st: dict[int, list[int]] = {}
        for idx_s, st_s in enumerate(staves):
            by_sys_st.setdefault(int(st_s['system']), []).append(idx_s)
        for sys_sts in by_sys_st.values():
            if len(sys_sts) < 2:
                continue
            for idx_s in sys_sts:
                staff_s = staves[idx_s]
                sp_s = float(staff_s.get('space') or space)
                st_bars = bars.get(idx_s, [])
                st_rest_xs = [0.5 * (r['x0'] + r['x1']) for r in all_rests if r.get('staff') == idx_s]
                dotted_any = False
                for bar_i, bar_cols in enumerate(plans[idx_s]):
                    if (bar_i == 0 and (not _printed_photocopy_page or (int(staff_s['system']) == 0 and not ties_before))) or not bar_cols:
                        continue
                    if prelim_beats == Fraction(3) and len(bar_cols) != 1:
                        continue
                    bx0, bx1 = _bar_span(st_bars, bar_i, float(staff_s['x1']))
                    if any(bx0 <= rx <= bx1 for rx in st_rest_xs):
                        continue
                    if prelim_beats == Fraction(3):
                        evs = [ev for ev in bar_cols[0] if not ev.get('rest')]
                        if not evs or any(ev['length'] != Fraction(2) for ev in evs):
                            continue
                        sib_ok = any(
                            sib_i != idx_s and bar_i < len(plans[sib_i]) and plans[sib_i][bar_i]
                            and sum(
                                (min(e['length'] for e in col if not e.get('rest'))
                                 for col in plans[sib_i][bar_i] if any(not e.get('rest') for e in col)),
                                Fraction(0),
                            ) == Fraction(3)
                            for sib_i in sys_sts
                        )
                        if not sib_ok:
                            continue
                        for ev in evs:
                            h_ev = ev.get('head')
                            if h_ev is None or h_ev.get('dot') or not h_ev.get('hollow'):
                                continue
                            nn_ev = h_ev.get('notenet')
                            p_dot = float(nn_ev['dot'][1]) if nn_ev is not None else 0.0
                            dx0 = max(0, int(round(float(h_ev['x1']) + 0.20 * sp_s)))
                            dx1 = min(bw_d, int(round(min(bx1 - 0.25 * sp_s, float(h_ev['cx']) + 2.35 * sp_s))))
                            dy0 = max(0, int(round(float(h_ev['cy']) - 0.85 * sp_s)))
                            dy1 = min(bh_d, int(round(float(h_ev['cy']) + 0.85 * sp_s)))
                            has_speck = False
                            if dx1 > dx0 + 2 and dy1 > dy0 + 2:
                                s_ink = int(bare_dot[dy0:dy1, dx0:dx1].sum())
                                if 3 <= s_ink <= int(round(0.9 * sp_s * sp_s)):
                                    has_speck = True
                            if p_dot >= 0.08 or has_speck:
                                h_ev['dot'] = True
                                dotted_any = True
                    else:
                        # prelim_beats == 4: check each voice for sum == 3 with a unique undotted hollow half-note column.
                        if crisp_engraved_page and float(staff_s.get('thick', 0.0)) < 0.20 * sp_s:
                            continue
                        sib_4_staff = any(
                            sib_i != idx_s and bar_i < len(plans[sib_i]) and plans[sib_i][bar_i]
                            and any(
                                sum(
                                    (min(e['length'] for e in col if e.get('voice') == sv)
                                     for col in plans[sib_i][bar_i] if any(e.get('voice') == sv for e in col)),
                                    Fraction(0),
                                ) == Fraction(4)
                                for sv in (1, 2)
                            )
                            for sib_i in sys_sts
                        )
                        for v_id in (1, 2):
                            v_cols = [
                                (ci, [e for e in col if not e.get('rest') and e.get('voice') == v_id])
                                for ci, col in enumerate(bar_cols)
                            ]
                            v_cols = [(ci, ce) for ci, ce in v_cols if ce]
                            if len(v_cols) < 2:
                                continue
                            v_sum = sum((min(e['length'] for e in ce) for _, ce in v_cols), Fraction(0))
                            if v_sum != Fraction(3):
                                continue
                            half_cands = [
                                (ci, ce) for ci, ce in v_cols
                                if all(e['length'] == Fraction(2) and e.get('head') is not None
                                       and e['head'].get('hollow') and not e['head'].get('dot') for e in ce)
                            ]
                            if len(half_cands) != 1:
                                continue
                            mate_v_ok = sib_4_staff or any(
                                ov != v_id
                                and sum(
                                    (min(e['length'] for e in col if not e.get('rest') and e.get('voice') == ov)
                                     for col in bar_cols if any(not e.get('rest') and e.get('voice') == ov for e in col)),
                                    Fraction(0),
                                ) == Fraction(4)
                                for ov in (1, 2)
                            )
                            if not mate_v_ok:
                                continue
                            ci_h, ce_h = half_cands[0]
                            next_x0 = min(
                                (float(e['head']['x0']) for col_n in bar_cols[ci_h + 1:] for e in col_n if e.get('head') is not None),
                                default=bx1,
                            )
                            ok_h4 = False
                            for ev in ce_h:
                                h_ev = ev['head']
                                nn_ev = h_ev.get('notenet')
                                p_dot = float(nn_ev['dot'][1]) if nn_ev is not None else 0.0
                                dx0 = max(0, int(round(float(h_ev['x1']) + 0.16 * sp_s)))
                                dx1 = min(bw_d, int(round(min(bx1 - 0.25 * sp_s, next_x0 - 0.25 * sp_s, float(h_ev['cx']) + 1.85 * sp_s))))
                                dy0 = max(0, int(round(float(h_ev['cy']) - 0.65 * sp_s)))
                                dy1 = min(bh_d, int(round(float(h_ev['cy']) + 0.65 * sp_s)))
                                has_speck = False
                                if dx1 > dx0 + 2 and dy1 > dy0 + 2:
                                    s_ink = int(bare_dot[dy0:dy1, dx0:dx1].sum())
                                    if 3 <= s_ink <= int(round(0.35 * sp_s * sp_s)):
                                        has_speck = True
                                if p_dot >= 0.06 or has_speck:
                                    ok_h4 = True
                            if ok_h4:
                                for ev in ce_h:
                                    ev['head']['dot'] = True
                                dotted_any = True
                if dotted_any:
                    plans[idx_s] = column_plan(idx_s)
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
    # Infer an opening meter on pages without a printed opening meter:
    # (a) excerpt pages with mid-page meter changes (use bars prior to the first change);
    # (b) strictly regular un-metered pages (>= 4 bars where >= 65% share a standard 3- or 4-beat bar length).
    infer_fn = getattr(_meter_mod, 'infer_opening_meter', None)
    if opening_meter is None and meter_before is None and infer_fn is not None:
        if meter_changes:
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
        else:
            from collections import Counter as _InferCounter
            sys_ids_i = sorted({st['system'] for st in staves})
            all_i_sums = [
                Fraction(val).limit_denominator(16)
                for sid_i in sys_ids_i
                for val in bar_sums({i: plans[i] for i, s in enumerate(staves) if s['system'] == sid_i}, bars, space, rests)
                if val is not None and val > 0
            ]
            if len(all_i_sums) >= 4:
                check_sums = all_i_sums[1:] if (len(all_i_sums) >= 5 and all_i_sums[0] < Fraction(4)) else all_i_sums
                icnt = _InferCounter(check_sums)
                best_l, best_n = max(icnt.items(), key=lambda kv: (kv[1], kv[0]))
                if best_l in (Fraction(3), Fraction(4)) and best_n >= 4 \
                        and best_n / len(check_sums) >= 0.65 and all_i_sums[0] <= best_l:
                    opening_meter = (int(best_l), 4, None)
                    effective_meter = opening_meter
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
                        and top_n / len(all_b_sums) >= 0.50 \
                        and (mcnt.get(Fraction(2), 0) <= 1
                             or (top_len == Fraction(4) and top_n >= 5 and top_n >= 3 * mcnt.get(Fraction(2), 0))):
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
    staff_bars: dict[int, list[dict]] = {}
    sys_bar_ranges: dict[int, list[tuple[int, int, int]]] = {}
    diamond_drone_state: dict | None = None
    # Precompute synchronized measure slots for multi-staff systems where every staff shares the exact same
    # interior barline count so an empty/missed-rest bar on one staff stays padded in place instead of shifting later measures.
    _sys_slot_order: dict[int, list[int]] = {}
    _by_sys_slots: dict[int, list[int]] = {}
    for _si_s, _st_s in enumerate(staves):
        _by_sys_slots.setdefault(int(_st_s['system']), []).append(_si_s)
    for _sys_k, _s_list in _by_sys_slots.items():
        if len(_s_list) < 2:
            continue
        _ed_map = {
            _si: [x for x in sorted(bars[_si]) if staves[_si]['x0'] + 2 * space < x < staves[_si]['x1'] - 1.5 * space]
            for _si in _s_list
        }
        if not _printed_photocopy_page and not _rests_mod.delayed_pickup(_ed_map, plans, all_rests, space):
            continue
        if len({len(ed) for ed in _ed_map.values()}) != 1:
            continue
        _n_ed = len(next(iter(_ed_map.values())))
        if _n_ed < 1:
            continue
        _act_slots: set[int] = set()
        for _si in _s_list:
            _ed = _ed_map[_si]
            for _b_cols in plans.get(_si, ()):
                if _b_cols and _b_cols[0]:
                    _act_slots.add(sum(1 for x in _ed if x < _b_cols[0][0]['x']))
            for _r_s in all_rests:
                if _r_s.get('staff') == _si:
                    _act_slots.add(sum(1 for x in _ed if x < _r_s['x']))
        if len(_act_slots) >= 2:
            _sys_slot_order[_sys_k] = sorted(_act_slots)
    _sys_slot_durs: dict[int, dict[int, Fraction]] = {}
    for _sys_k, _slots_ord in _sys_slot_order.items():
        _s_list = _by_sys_slots[_sys_k]
        _ed_map = {
            _si: [x for x in sorted(bars[_si]) if staves[_si]['x0'] + 2 * space < x < staves[_si]['x1'] - 1.5 * space]
            for _si in _s_list
        }
        if _sys_k == 0 and opening_meter is not None:
            _pickup = _rests_mod.pickup_length(_ed_map, plans, all_rests, bar_beats)
            if _pickup:
                _sys_slot_durs.setdefault(0, {})[0] = _pickup
        for _sl in _slots_ord:
            _sing_durs: list[Fraction] = []
            _any_rest_on_sing = False
            for _si in _s_list:
                _ed = _ed_map[_si]
                _b_match = [
                    _bc for _bc in plans.get(_si, ())
                    if _bc and _bc[0] and sum(1 for x in _ed if x < _bc[0][0]['x']) == _sl
                ]
                if not _b_match:
                    continue
                if any(_r_s.get('staff') == _si and sum(1 for x in _ed if x < _r_s['x']) == _sl for _r_s in all_rests):
                    _any_rest_on_sing = True
                    continue
                _v_sums_sl: list[Fraction] = []
                for _vid in (1, 2):
                    _vs = sum(
                        (min(ev['length'] for ev in col if not ev.get('rest') and ev.get('voice') == _vid)
                         for col in _b_match[0] if any(not ev.get('rest') and ev.get('voice') == _vid for ev in col)),
                        Fraction(0),
                    )
                    if _vs > 0:
                        _v_sums_sl.append(_vs)
                if _v_sums_sl:
                    _sing_durs.append(max(_v_sums_sl))
            if not _any_rest_on_sing and len(_sing_durs) >= 2:
                _max_sd = max(_sing_durs)
                if _sing_durs.count(_max_sd) >= 2:
                    _sys_slot_durs.setdefault(_sys_k, {})[_sl] = _max_sd
    _rests_mod.paired_entry_rests(layers, plans, bars, all_rests, bar_beats)
    _rests_mod.align_delayed_entries(staves, plans, bars, all_rests, bar_beats)
    _rests_mod.piano_entries(layers, plans, piano_pairs, all_rests)
    _rests_mod.triplet_rests(staves, plans, triplets, all_rests)
    paired_breaths = []
    for index, staff in enumerate(staves):
        part_index = part_numbers[index]
        paired_breaths.extend(articulations.paired_breaths(grey, staff, index, plans[index]))
        staff_rests = [r for r in all_rests if r['staff'] == index]
        # Exclude blocks trapped between stems (ties printed into staff lines).
        if REST_APART is not None:
            note_stub = [{'head': ev['head'], 'x': ev['x'], 'length': ev['length']}
                         for bar in plans[index] for col in bar for ev in col if ev.get('head')]
            staff_rests = [r for r in staff_rests if r.get('kind') != 'block' or not _between_stems(r, note_stub, space)]
        plan_with_rests, leftover_rests = _insert_shared_rests(
            staff, plans[index], bars[index], staff_rests, space, bar_beats,
            meter_changes=(meter_changes.get(index) if _printed_photocopy_page else None),
            printed_photocopy=_printed_photocopy_page,
            sibling_bar_beats=_sys_slot_durs.get(int(staff['system'])), layers=layers, detected=all_rests,
            inherited_meter=opening_meter is None and meter_before is not None,
        )
        if width == 1:
            plan_with_rests = scan_barlines.retain_recitation(layers['ink'], staff, bars[index], plan_with_rests)
        if int(staff['system']) in _sys_slot_order:
            _ed_here = [x for x in sorted(bars[index]) if staff['x0'] + 2 * space < x < staff['x1'] - 1.5 * space]
            _slot_map = {
                sum(1 for x in _ed_here if x < bp[0][0]['x']): bp
                for bp in plan_with_rests if bp and bp[0]
            }
            plan_with_rests = [_slot_map.get(sl, []) for sl in _sys_slot_order[int(staff['system'])]]
        if parts[part_index] and plan_with_rests and plan_with_rests[0]:
            prev_tied_alters = {
                int(round(n['place'])): int(n['alter'])
                for n in parts[part_index][-1].get('notes', [])
                if not n.get('rest') and n.get('tie_start') and n.get('place') is not None
            }
            if prev_tied_alters:
                for ev in plan_with_rests[0][0]:
                    if not ev.get('rest') and ev.get('head') and ev['head'].get('tie_stop') and ev['head'].get('sign') is None:
                        pl = int(round(ev['head']['place']))
                        if pl in prev_tied_alters:
                            ev['head']['tied_alter'] = prev_tied_alters[pl]
        st_cancel_bars: list[float] | None = None
        if not crisp_engraved_page:
            from .starts import _free as _cb_free
            _cb_sp = float(staff.get('space') or space)
            _cb_top, _cb_bot = int(staff['rows'][0]), int(staff['rows'][4])
            _cb_x0 = max(0, int(ends[index] + 0.5 * _cb_sp))
            _cb_x1 = min(layers['ink'].shape[1], int(staff['x1'] - 0.8 * _cb_sp))
            if _cb_x1 > _cb_x0 + 4 and _cb_bot > _cb_top + 4:
                _cb_full = layers['ink'][_cb_top:_cb_bot + 1, _cb_x0:_cb_x1].mean(axis=0) >= 0.94
                _cb_gs = []
                for _c in np.nonzero(_cb_full)[0]:
                    if _cb_gs and _c - _cb_gs[-1][1] <= 2:
                        _cb_gs[-1][1] = int(_c)
                    else:
                        _cb_gs.append([int(_c), int(_c)])
                if _cb_gs:
                    _cb_f = _cb_free(layers)[_cb_top:_cb_bot + 1, _cb_x0:_cb_x1].copy()
                    for _a, _b in _cb_gs:
                        _cb_f[:, max(0, _a - 2):_b + 3] = 0
                    _cb_side = max(3, int(0.35 * _cb_sp))
                    _st_h = [h for h in heads if h['staff'] == index]
                    _st_s = [float(s['x']) for h in _st_h for s in (h.get('stems') or ())]
                    _st_r = [r for r in all_rests if r.get('staff') == index]
                    _st_t = times.get(index, ())
                    _cands_cb = []
                    for _a, _b in _cb_gs:
                        if (_b - _a + 1) > 0.35 * _cb_sp:
                            continue
                        _cx = (_a + _b) / 2.0 + _cb_x0
                        if any(abs(_cx - bx) < 0.9 * _cb_sp for bx in bars[index]):
                            continue
                        if any(float(h['x0']) - 0.45 * _cb_sp <= _cx <= float(h['x1']) + 0.45 * _cb_sp for h in _st_h):
                            continue
                        if any(abs(_cx - sx) <= 0.42 * _cb_sp for sx in _st_s):
                            continue
                        if any(float(r['x0']) - 0.45 * _cb_sp <= _cx <= float(r['x1']) + 0.45 * _cb_sp for r in _st_r):
                            continue
                        if any(float(t['x0']) - 0.35 * _cb_sp <= _cx <= float(t['x1']) + 0.35 * _cb_sp for t in _st_t):
                            continue
                        _l = _cb_f[:, max(0, _a - 2 - _cb_side):max(0, _a - 2)]
                        _r = _cb_f[:, _b + 3:_b + 3 + _cb_side]
                        _lm = float(_l.mean()) if _l.size else 0.0
                        _rm = float(_r.mean()) if _r.size else 0.0
                        if _lm < 0.21 and _rm < 0.21 and min(_lm, _rm) < 0.14:
                            _cands_cb.append(_cx)
                    if _cands_cb:
                        st_cancel_bars = _cands_cb
        measure_clefs = None
        if index in bass_changes:
            edge = bass_changes[index]
            first_bass = next((i for i, cols in enumerate(plan_with_rests)
                               if cols and cols[0] and cols[0][0]['x'] > edge), len(plan_with_rests))
            measure_clefs = [clefs[index]] * first_bass + ['F'] * (len(plan_with_rests) - first_bass)
        built = build_staff(staff, [], bars[index], clefs[index], keys[index], space, plan_with_rests,
                            cancel_bars=st_cancel_bars, measure_clefs=measure_clefs)
        if width == 1 and built and diamond_cues:
            st_cues = diamond_cues.get(index, [])
            st_sp = float(staff.get('space') or space)
            st_bar_edges = [x for x in sorted(bars[index]) if staff['x0'] + 2 * space < x < staff['x1'] - space]
            # Assign each diamond <o> cue to its target measure index in `built`.
            cues_by_bar: dict[int, list[dict]] = {}
            for cue in st_cues:
                c_slot = sum(1 for bx in st_bar_edges if bx < cue['x'])
                best_b = None
                for b_i, b_plan in enumerate(plan_with_rests):
                    if b_plan and b_plan[0]:
                        b_slot = sum(1 for bx in st_bar_edges if bx < b_plan[0][0]['x'])
                        if b_slot == c_slot:
                            best_b = b_i
                            break
                if best_b is None:
                    later = [b_i for b_i, b_plan in enumerate(plan_with_rests)
                             if any(col[0]['x'] >= cue['x'] - 1.5 * st_sp for col in b_plan)]
                    best_b = later[0] if later else (len(built) - 1)
                cues_by_bar.setdefault(best_b, []).append(cue)
            base_alt = key_alters(keys[index])
            _all_dpl = [int(c['place']) for cs in diamond_cues.values() for c in cs]
            _modal_dpl = max(set(_all_dpl), key=_all_dpl.count) if _all_dpl else None
            _modal_dmidi = (
                pitch_of(_modal_dpl, clefs[index], base_alt.get((MIDDLE[clefs[index]] + _modal_dpl) % 7, 0))[3]
                if _modal_dpl is not None else None
            )
            for b_i, bar_notes in enumerate(built):
                # Detect genuine simultaneous 2-voice harmony (two distinct pitches at the same onset).
                # Emit pure melody on Staff 1 (Voice 1) and the sustained <o> / unison / explicit harmony
                # ison into Part 2 ('Ison') so eval_f1/MusicXML never confuse drone notes above melody dips.
                non_rest = [n for n in bar_notes if not n.get('rest')]
                by_on: dict[Fraction, list[dict]] = {}
                for n in non_rest:
                    by_on.setdefault(n['onset'], []).append(n)
                harm_onsets = sorted(on for on, grp in by_on.items() if len({g['midi'] for g in grp}) >= 2)
                explicit_v2: list[dict] = []
                if not harm_onsets:
                    seen_mono: set[tuple[Fraction, int]] = set()
                    dedup_bar: list[dict] = []
                    for n in bar_notes:
                        if n.get('rest'):
                            dedup_bar.append(n)
                            continue
                        key_m = (n['onset'], int(n['midi']))
                        if key_m in seen_mono:
                            continue
                        seen_mono.add(key_m)
                        n['voice'] = 1
                        dedup_bar.append(n)
                    bar_notes[:] = dedup_bar
                    non_rest = [n for n in bar_notes if not n.get('rest')]
                else:
                    first_h = harm_onsets[0]
                    seen_pre: set[tuple[Fraction, int]] = set()
                    dedup_bar = []
                    for n in bar_notes:
                        if n.get('rest'):
                            dedup_bar.append(n)
                            continue
                        if n['onset'] < first_h:
                            key_m = (n['onset'], int(n['midi']))
                            if key_m in seen_pre:
                                continue
                            seen_pre.add(key_m)
                            n['voice'] = 1
                            dedup_bar.append(n)
                        elif n['voice'] == 2:
                            explicit_v2.append({k: v for k, v in n.items() if k != 'head'} | {'voice': 1})
                        else:
                            dedup_bar.append(n)
                    bar_notes[:] = dedup_bar
                    non_rest = [n for n in bar_notes if not n.get('rest')]
                    if _modal_dmidi is not None and len(explicit_v2) >= 3:
                        explicit_v2.sort(key=lambda n: n['onset'])
                        merged_v2: list[dict] = []
                        _i2 = 0
                        while _i2 < len(explicit_v2):
                            if explicit_v2[_i2]['midi'] == _modal_dmidi:
                                _j2 = _i2 + 1
                                while (_j2 < len(explicit_v2)
                                       and explicit_v2[_j2]['midi'] == _modal_dmidi
                                       and explicit_v2[_j2 - 1]['onset'] + explicit_v2[_j2 - 1]['length'] == explicit_v2[_j2]['onset']):
                                    _j2 += 1
                                if _j2 - _i2 >= 3:
                                    _m = dict(explicit_v2[_i2])
                                    _m['length'] = sum((explicit_v2[k]['length'] for k in range(_i2, _j2)), Fraction(0))
                                    _m['tie_start'] = bool(explicit_v2[_j2 - 1].get('tie_start'))
                                    merged_v2.append(_m)
                                else:
                                    merged_v2.extend(explicit_v2[_i2:_j2])
                                _i2 = _j2
                            else:
                                merged_v2.append(explicit_v2[_i2])
                                _i2 += 1
                        explicit_v2 = merged_v2
                v1_notes = sorted((n for n in non_rest if n['voice'] == 1), key=lambda n: n['onset'])
                v2_start = harm_onsets[0] if harm_onsets else None
                bar_end = max((n['onset'] + n['length'] for n in bar_notes), default=Fraction(0))
                bar_cues = cues_by_bar.get(b_i, [])
                if bar_cues:
                    cue = bar_cues[0]
                    c_pl = int(cue['place'])
                    c_name = (MIDDLE[clefs[index]] + c_pl) % 7
                    c_alt = base_alt.get(c_name, 0)
                    c_step, c_alt, c_oct, c_midi = pitch_of(c_pl, clefs[index], c_alt)
                    if not v1_notes or cue['x'] <= float(v1_notes[0]['x']) + 1.8 * st_sp:
                        start_on = Fraction(0)
                    else:
                        # A <o> diamond drawn immediately to the right of a melody note on the same drone pitch
                        # belongs to that preceding note (especially dotted-half/half notes or when the following
                        # note is on a different pitch, e.g. Lamentations Canon Ode 1 st3 & Ode 9 st1/st2).
                        prev_cands = [n for n in v1_notes if float(n['x']) < cue['x']]
                        next_cands = [n for n in v1_notes if float(n['x']) >= cue['x']]
                        if (prev_cands and prev_cands[-1]['midi'] == c_midi
                                and (
                                    (prev_cands[-1]['length'] >= 2
                                     and next_cands and next_cands[0]['midi'] != c_midi
                                     and cue['x'] - float(prev_cands[-1]['x']) <= 4.5 * st_sp)
                                    or (prev_cands[-1] is v1_notes[0]
                                        and cue['x'] - float(prev_cands[-1]['x']) <= 2.9 * st_sp)
                                )):
                            start_on = prev_cands[-1]['onset']
                        else:
                            nearest = min(v1_notes, key=lambda n: abs(float(n['x']) - cue['x']))
                            start_on = nearest['onset']
                    if (diamond_drone_state is not None
                            and diamond_drone_state['place'] == c_pl
                            and start_on == Fraction(0)):
                        # Courtesy staff-start <o> restatement: continue existing tied drone seamlessly.
                        pass
                    else:
                        diamond_drone_state = {
                            'place': c_pl, 'step': c_step, 'alter': c_alt, 'octave': c_oct,
                            'midi': c_midi, 'last': None, 'head': cue['head'], 'start_on': start_on,
                        }
                elif diamond_drone_state is not None:
                    # Stop active drone on a new staff without a staff-start <o>, or on explicit 2-voice
                    # harmony at beat 0.
                    if b_i == 0:
                        diamond_drone_state = None
                    elif v2_start == Fraction(0):
                        diamond_drone_state = None
                if diamond_drone_state is not None and v1_notes:
                    cur_start = diamond_drone_state.get('start_on', Fraction(0))
                    next_has_start_cue = bool(
                        index + 1 < len(staves)
                        and any(c['x'] <= float(staves[index + 1]['x0']) + 7.5 * float(staves[index + 1].get('space') or space)
                                for c in diamond_cues.get(index + 1, ()))
                    )
                    is_last_bar = (b_i == len(built) - 1)
                    _dm = diamond_drone_state['midi']
                    cad_idx = next(
                        (ni for ni, n in enumerate(v1_notes)
                         if (n['onset'] > cur_start if bar_cues else n['onset'] >= cur_start)
                         and n['midi'] <= _dm - 3
                         and (
                             n['length'] >= 2
                             or (is_last_bar and not next_has_start_cue and n['length'] >= 1)
                             or (
                                 n['length'] >= 1
                                 and ni >= 1 and v1_notes[ni - 1]['midi'] == _dm - 2
                                 and ni + 1 < len(v1_notes) and v1_notes[ni + 1]['midi'] == _dm - 2
                             )
                         )),
                        None,
                    )
                    # Cross-staff cadence: last bar of a staff with no <o> on the next staff ending on G->F
                    # stepping into the next staff's opening E cadence note, or a 2-note F->G cadence bar.
                    if (cad_idx is None and is_last_bar and not next_has_start_cue
                            and len(v1_notes) >= 2 and v1_notes[-1]['onset'] >= cur_start):
                        if v1_notes[-1]['midi'] == _dm - 2 and v1_notes[-2]['midi'] == _dm:
                            cad_idx = len(v1_notes) - 1
                        elif len(v1_notes) == 2 and v1_notes[0]['midi'] == _dm - 2 and v1_notes[1]['midi'] == _dm:
                            cad_idx = 0
                    if cad_idx is not None:
                        # Stop at the start of the descending cadence (just before dropping below the drone),
                        # including a single upper-neighbor lead-in note (midi == drone + 1, e.g. Ab4->G4->F4->E4),
                        # or at beat 0 if the bar opens with the descending cadence.
                        stop_on = v1_notes[cad_idx]['onset']
                        k_back = cad_idx - 1
                        while k_back >= 0 and v1_notes[k_back]['onset'] >= cur_start and v1_notes[k_back]['midi'] <= _dm:
                            stop_on = v1_notes[k_back]['onset']
                            k_back -= 1
                        # Check for single upper-neighbor (drone + 1, len <= 1) leading directly into a
                        # long (len >= 2) descending cadence (Ab4 -> G4 -> F4 -> E4).
                        is_long_cad = (v1_notes[cad_idx]['midi'] <= _dm - 3 and v1_notes[cad_idx]['length'] >= 2)
                        if (is_long_cad and k_back >= 0 and v1_notes[k_back]['onset'] >= cur_start
                                and v1_notes[k_back]['midi'] == _dm + 1 and v1_notes[k_back]['length'] <= 1):
                            stop_on = v1_notes[k_back]['onset']
                        elif (is_long_cad and stop_on == Fraction(0) and not bar_cues
                              and b_i > 0 and drone and diamond_drone_state['last'] is not None):
                            prev_v1 = sorted(
                                (n for n in built[b_i - 1] if not n.get('rest') and n['voice'] == 1),
                                key=lambda n: n['onset'],
                            )
                            if (prev_v1 and diamond_drone_state['last'] in drone[-1]['notes']):
                                k_p = len(prev_v1) - 1
                                while k_p >= 0 and prev_v1[k_p]['midi'] <= _dm:
                                    k_p -= 1
                                if k_p >= 0 and prev_v1[k_p]['midi'] == _dm + 1 and prev_v1[k_p]['length'] <= 1:
                                    k_p -= 1
                                tail_cad = prev_v1[k_p + 1:]
                                if tail_cad and any(n['midi'] != _dm for n in tail_cad):
                                    tail_len = sum((n['length'] for n in tail_cad), Fraction(0))
                                    if diamond_drone_state['last']['length'] > tail_len:
                                        diamond_drone_state['last']['length'] -= tail_len
                                        diamond_drone_state['last']['tie_start'] = False
                                        for _p_un in tail_cad:
                                            drone[-1]['notes'].append({k: v for k, v in _p_un.items() if k != 'head'})
                        if stop_on <= cur_start and not bar_cues:
                            diamond_drone_state = None
                        elif stop_on > cur_start:
                            diamond_drone_state['cad_stop'] = stop_on
                iso_bar: list[dict] = []
                if diamond_drone_state is not None and bar_end > Fraction(0):
                    d_start = diamond_drone_state.pop('start_on', Fraction(0))
                    cad_stop = diamond_drone_state.pop('cad_stop', None)
                    v2_after = next((on for on in harm_onsets if on >= d_start), None)
                    d_end = bar_end
                    if v2_after is not None:
                        d_end = min(d_end, v2_after)
                    if cad_stop is not None:
                        d_end = min(d_end, cad_stop)
                    # Copy any unison notes/rests strictly before d_start so onset alignment stays exact.
                    for n in bar_notes:
                        if n['onset'] < d_start:
                            iso_bar.append({k: v for k, v in n.items() if k != 'head'})
                    if d_end > d_start:
                        h_src = diamond_drone_state['head']
                        d_note = {
                            'onset': d_start, 'length': d_end - d_start, 'voice': 1,
                            'step': diamond_drone_state['step'], 'alter': diamond_drone_state['alter'],
                            'octave': diamond_drone_state['octave'], 'midi': diamond_drone_state['midi'],
                            'x': float(v1_notes[0]['x']) if v1_notes else float(h_src['cx']),
                            'place': diamond_drone_state['place'],
                            'agreed': False, 'tie_start': False,
                            'tie_stop': diamond_drone_state['last'] is not None,
                            'slur_start': False, 'slur_stop': False, 'votes': None,
                        }
                        if diamond_drone_state['last'] is not None:
                            diamond_drone_state['last']['tie_start'] = True
                        iso_bar.append(d_note)
                        diamond_drone_state['last'] = d_note
                    if cad_stop is not None:
                        for n in bar_notes:
                            if n['onset'] >= cad_stop and (v2_after is None or n['onset'] < v2_after):
                                iso_bar.append({k: v for k, v in n.items() if k != 'head'})
                        diamond_drone_state = None
                    if v2_after is not None:
                        iso_bar.extend(n for n in explicit_v2 if n['onset'] >= v2_after)
                        diamond_drone_state = None
                else:
                    cutoff = v2_start if v2_start is not None else None
                    for n in bar_notes:
                        if cutoff is None or n['onset'] < cutoff:
                            iso_bar.append({k: v for k, v in n.items() if k != 'head'})
                    if explicit_v2:
                        iso_bar.extend(explicit_v2)
                drone.append({'notes': iso_bar, 'clef': clefs[index], 'key': keys[index]})
        if width == 1 and built and not diamond_cues:
            # On 1-staff letter-ison chant pages, simultaneous opposing-stem Voice-2 harmony notes belong
            # to the Ison part (drone) rather than doubling onto the single-voice Melody staff.
            _v2_for_drone: dict[int, tuple[Fraction, list[dict]]] = {}
            if _printed_photocopy_page and _page_thick_sp >= 0.225 and any(letters.values()):
                for _bi_l, _bnotes_l in enumerate(built):
                    _non_r = [n for n in _bnotes_l if not n.get('rest')]
                    _v1_on = {n['onset']: int(n['midi']) for n in _non_r if n.get('voice') == 1}
                    _harm_on = sorted(
                        n['onset'] for n in _non_r
                        if n.get('voice') == 2 and n['onset'] in _v1_on and int(n['midi']) != _v1_on[n['onset']]
                    )
                    if _harm_on:
                        _fh = _harm_on[0]
                        _keep_m: list[dict] = []
                        _move_d: list[dict] = []
                        for _nl in _bnotes_l:
                            if (
                                not _nl.get('rest') and _nl.get('voice') == 2 and _nl['onset'] >= _fh
                                and any(n.get('voice') == 1 and n['onset'] <= _nl['onset'] < n['onset'] + n['length'] for n in _non_r)
                            ):
                                _move_d.append({k: v for k, v in _nl.items() if k not in ('head', 'lyric', 'lyrics', 'syllabic')} | {'voice': 1})
                            else:
                                _keep_m.append(_nl)
                        if _move_d:
                            _bnotes_l[:] = _keep_m
                            _v2_for_drone[_bi_l] = (_fh, _move_d)
            marks = [[] for _ in built]
            for mark in letters[index]:
                mx = float(mark['x'])
                # Pick the bar containing the closest matching column (handles letters drifting 0.6..1.35*sp right).
                later = [number for number, bar in enumerate(plan_with_rests) if any(column[0]['x'] >= mx - 0.6 * space for column in bar)]
                _all_cols = [(number, float(column[0]['x'])) for number, bar in enumerate(plan_with_rests) for column in bar]
                _left_c = [(num, cx) for num, cx in _all_cols if mx - 1.35 * space <= cx < mx - 0.6 * space]
                if _left_c:
                    _nl_num, _nl_x = max(_left_c, key=lambda it: it[1])
                    _dr = min((cx - mx for _, cx in _all_cols if cx >= mx - 0.6 * space), default=float('inf'))
                    if _dr >= 2.2 * (mx - _nl_x):
                        later = [_nl_num]
                marks[later[0] if later else len(built) - 1].append(mark)

            def pitch(event: dict, staff=staff, index=index) -> dict:
                return build_staff(staff, [], [], clefs[index], keys[index], space, [[[dict(event, voice=1)]]])[0][0]

            for _bi_d, bar in enumerate(held(built, marks, pitch, space, holding)):
                if _bi_d in _v2_for_drone:
                    _fh_d, _mv_d = _v2_for_drone[_bi_d]
                    _trimmed_d: list[dict] = []
                    for _dn in bar:
                        if _dn['onset'] < _fh_d:
                            if _dn['onset'] + _dn['length'] > _fh_d:
                                _dn = dict(_dn, length=_fh_d - _dn['onset'], tie_start=False)
                            _trimmed_d.append(_dn)
                    _trimmed_d.extend(_mv_d)
                    bar = _trimmed_d
                    holding['last'] = None
                for note in bar:
                    head = note.pop('head', None)
                    if head and head.get('small_ison') and not note.get('tie_stop'):
                        part_notes.append(note)
                        notes.append(dict(note, staff=index, bar=_bi_d, ison=True,
                                          onset=float(note['onset']), length=float(note['length'])))
                drone.append({'notes': bar, 'clef': clefs[index], 'key': keys[index]})
        quiet = voice_rests(staff, built, plan_with_rests, bars[index], leftover_rests, space,
                            places.get(staff['number']), layers.get('repaired_stripes')) if REST_VOICE else {}
        if not leftover_rests and not quiet:
            _music.normalize_choral_voice(built, staff['number'], width)
            if width == 2 and staff['number'] == 1:
                _music.centered_entry(built, all_rests, index, staff['space'])
            if index in piano_upper:
                piano.normalize_chord_voice(built)
            from . import choir_voices
            incoming = ties_before if staff['system'] == 0 and part_index == index else None
            choir_voices.normalize(built, index, width, piano_pairs, incoming)
            if width == 1 and built and not diamond_cues:
                for number, (bar, cues) in enumerate(zip(built, marks)):
                    if cues and number not in _v2_for_drone:
                        choir_voices.ison_melody(bar)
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
        first = len(parts[part_index])
        if first > 0 and built:
            _page_ties(parts[part_index][:first], [{'notes': b} for b in built])
        staff_edges = [x for x in sorted(bars[index]) if staff['x0'] + 2 * space < x < staff['x1'] - space]
        built_note_xs = [float(n['x']) for b_n in built for n in b_n if not n.get('rest')]
        change_bars = {
            _meter_change_bar(float(cx), staff_edges, built_note_xs, space): m
            for cx, m in meter_changes.get(index, [])
        }
        bar_slots = (
            list(_sys_slot_order[int(staff['system'])])
            if int(staff['system']) in _sys_slot_order
            else [sum(1 for x in staff_edges if x < bar_plan[0][0]['x']) if (bar_plan and bar_plan[0]) else num
                  for num, bar_plan in enumerate(plan_with_rests)]
        )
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
            bar_clef = measure_clefs[number] if measure_clefs else clefs[index]
            if measure_clefs and bar_clef == 'F' and not quiet.get(number):
                above = [n for n in notes if index - width < n['staff'] < index and n['bar'] == number]
                piano.held_bass(bar, above, staff['space'])
            bar_entry = {'notes': bar, 'clef': bar_clef, 'key': keys[index]}
            if number in rep_fwd:
                bar_entry['repeat_forward'] = True
            if number in rep_bwd:
                bar_entry['repeat_backward'] = True
            if opening_meter is not None and not parts[part_index] and number == 0:
                bar_entry['time'] = opening_meter
                active_bar_meter = opening_meter
            elif (bar_slots[number] if (_printed_photocopy_page and number < len(bar_slots)) else number) in change_bars:
                _chg_m = change_bars[bar_slots[number] if (_printed_photocopy_page and number < len(bar_slots)) else number]
                bar_entry['time'] = _chg_m
                active_bar_meter = _chg_m
            parts[part_index].append(bar_entry)
            if quiet.get(number):
                parts[part_index][-1]['rests'] = quiet[number]
            # In un-metered bars (active_bar_meter is None), do not let agree_lengths() shorten a clearly
            # dotted stemless whole note (o., 6 beats) down to an undotted whole/half duration (4 or 2).
            if active_bar_meter is None and bar:
                _restore_unmetered_dotted_wholes(bar, crisp_engraved_page)
            bar_target = Fraction(active_bar_meter[0] * 4, active_bar_meter[1]) if active_bar_meter else None
            # In a bar where one voice has a single bar-spanning stemless whole note offset slightly
            # right to avoid colliding with beat 0's unison notehead in the other voice (which already sums
            # to that whole-note length from beat 0), realign that whole note back to beat 0 and close any
            # gap inserted by staff_columns() after it.
            if bar and (bar_target is None or bar_target >= Fraction(3)):
                for _vw in (1, 2):
                    _vw_ns = [n for n in bar if not n.get('rest') and n.get('voice') == _vw]
                    _vo_ns = [n for n in bar if not n.get('rest') and n.get('voice') == (3 - _vw)]
                    _w_len = _vw_ns[0]['length'] if _vw_ns else Fraction(0)
                    if (len(_vw_ns) == 1 and _vo_ns
                            and _vw_ns[0]['onset'] > Fraction(0)
                            and _w_len >= Fraction(3)
                            and (bar_target is None or _w_len == bar_target)
                            and _vw_ns[0].get('head') is not None
                            and _vw_ns[0]['head'].get('hollow')
                            and not _vw_ns[0]['head'].get('stems')
                            and min(n['onset'] for n in _vo_ns) == Fraction(0)
                            and sum((n['length'] for n in _vo_ns), Fraction(0)) == _w_len):
                        _orig_on_w = _vw_ns[0]['onset']
                        _after_on_w = _orig_on_w + _w_len
                        _vo_after = [n for n in _vo_ns if n['onset'] >= _after_on_w]
                        if (not _vo_after) or min(n['onset'] for n in _vo_after) == _after_on_w:
                            _vw_ns[0]['onset'] = Fraction(0)
                            for _na in _vo_after:
                                _na['onset'] -= _w_len
                            _cur_rests = parts[part_index][-1].get('rests')
                            if _cur_rests:
                                _new_rs = []
                                for _r in _cur_rests:
                                    if _r.get('voice') == _vw and _r.get('onset', Fraction(0)) < _orig_on_w:
                                        continue
                                    if _r.get('voice') == (3 - _vw) and _r.get('onset', Fraction(0)) >= _after_on_w:
                                        _r['onset'] -= _w_len
                                    _new_rs.append(_r)
                                parts[part_index][-1]['rests'] = _new_rs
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
                if head.get('from_fragment'):
                    note['from_fragment'] = True
                    conf = min(conf, 0.5)
                notes.append(dict(note, staff=index, bar=number, onset=float(note['onset']), length=float(note['length']),
                                  agreed=note.get('agreed', False), votes=note.get('votes'), confidence=conf,
                                  mark={'wide': int(head['x1'] - head['x0'] + 1), 'high': int(head['y1'] - head['y0'] + 1),
                                        'y': float(head['cy']), 'at': float(head['place']), 'hollow': bool(head['hollow']),
                                        'hole': float(head.get('hole', 0)), 'core': head.get('core'), 'alt': head.get('alt'), 'thin': bool(head.get('thin')), 'dot': bool(head.get('dot')), 'triplet': bool(head.get('triplet')),
                                        'sign': head.get('sign'), 'stems': [s['direction'] for s in head['stems']],
                                        'stem': {'x': float(stem['x']), 'end': float(stem['end']), 'tails': head['tails'].get(stem['direction'], 0),
                                                 'marks': stem.get('marks', [])} if stem else None}))
                note_pairs.append((note, notes[-1]))
        for grace in sorted((g for g in graces if g['staff'] == index), key=lambda g: g['cx']):
            later = [(number, note) for number, bar in enumerate(built) for note in bar
                     if not note.get('rest') and note['x'] > grace['cx']]
            if not later:
                continue
            number, note = min(later, key=lambda item: (item[1]['x'], -item[1]['midi']))
            place = int(round(grace['place']))
            sign = grace.get('sign')
            entry = parts[part_index][first + number]
            default = key_alters(keys[index]).get((MIDDLE[entry['clef']] + place) % 7, 0)
            alter = _music.grace_alter(entry, place, grace['cx'], default) if sign is None else sign
            step, alter, octave, midi = pitch_of(place, entry['clef'], alter)
            entry.setdefault('graces', []).append(
                {'onset': note['onset'], 'voice': note['voice'], 'step': step, 'alter': alter, 'octave': octave, 'midi': midi,
                 'x': float(grace['cx']), 'staff': index, 'bar': number, 'place': place,
                 **({'slash': False} if grace.get('slash') is False else {}),
                 **({'pitch_cue': True} if grace.get('pitch_cue') else {}),
                 **({'whole_cue': True} if grace.get('whole_cue') else {}),
                 **({'accidental': markings.ACCIDENTALS[sign]} if sign in markings.ACCIDENTALS else {})})
            grace.update(step=step, alter=alter, octave=octave, bar=number)
        staff_bars[index] = parts[part_index][first:]
        _symbols_mod.apply_bar_styles(staff, staff_edges, bar_slots, staff_bars[index])
        sys_bar_ranges.setdefault(int(staff['system']), []).append((part_index, first, len(built)))
    # Keep multi-staff systems rhythmically synchronized across measure boundaries when all staves
    # of a system have the same bar count so a single missed rest or short note never shifts later bars.
    for _sys_ranges in sys_bar_ranges.values():
        if len(_sys_ranges) < 2:
            continue
        _counts = {cnt for _, _, cnt in _sys_ranges}
        if len(_counts) != 1:
            continue
        _nb = next(iter(_counts))
        for _bi in range(_nb):
            _sb = [parts[pnum][f0 + _bi] for pnum, f0, _ in _sys_ranges]
            _ds = [
                max(
                    (Fraction(ev['onset']) + Fraction(ev['length'])
                     for ev in (*b.get('notes', ()), *b.get('rests', ()))),
                    default=Fraction(0),
                )
                for b in _sb
            ]
            _pos = [d for d in _ds if d > 0]
            if not _pos:
                continue
            _max_d = max(_pos)
            if _max_d > min(_ds) and _max_d <= Fraction(24):
                for b, d in zip(_sb, _ds):
                    if d == 0:
                        b['pad_length'] = _max_d
                    elif d < _max_d:
                        _p_notes = [n for n in (b.get('notes') or ()) if not n.get('rest')]
                        if (
                            _printed_photocopy_page
                            and _max_d == Fraction(4) and d == Fraction(2)
                            and not b.get('rests') and _p_notes
                            and all(Fraction(n['onset']) == Fraction(0) for n in _p_notes)
                            and any(n.get('tie_start') and n.get('tie_stop') for n in _p_notes)
                        ):
                            for _n_t in _p_notes:
                                if _n_t.get('tie_start') and _n_t.get('tie_stop') and Fraction(_n_t['length']) == Fraction(2):
                                    _n_t['length'] = _max_d
                        else:
                            b['pad_to'] = _max_d
    # Detect 1st / 2nd ending horizontal volta brackets above the top staff of any system with an interior :|| repeat.
    if layers.get('ink') is not None and layers.get('lines') is not None:
        _no_lines_v = (layers['ink'].astype(bool) & (~layers['lines'].astype(bool))).astype(np.uint8)
        for _sys_id_v, _sys_ranges_v in sys_bar_ranges.items():
            _counts_v = {cnt for _, _, cnt in _sys_ranges_v}
            if len(_counts_v) != 1:
                continue
            _nb_v = next(iter(_counts_v))
            if _nb_v < 2:
                continue
            _top_si_v = min((si for si, st in enumerate(staves) if int(st['system']) == _sys_id_v), default=None)
            if _top_si_v is None:
                continue
            _top_st_v = staves[_top_si_v]
            _sp_v = float(_top_st_v.get('space') or space)
            _r0_v = int(round(_top_st_v['rows'][0]))
            _vy0 = max(0, int(round(_r0_v - 2.25 * _sp_v)))
            _vy1 = max(0, int(round(_r0_v - 0.12 * _sp_v)))
            if _vy1 <= _vy0 + 3:
                continue
            _edges_v = [x for x in sorted(bars.get(_top_si_v, ())) if _top_st_v['x0'] + 2 * _sp_v < x < _top_st_v['x1'] - _sp_v]

            def _bar_xspan_v(bi: int) -> tuple[int, int]:
                xa = _edges_v[bi - 1] if (bi > 0 and bi - 1 < len(_edges_v)) else ends[_top_si_v]
                if bi < len(_edges_v):
                    xb = _edges_v[bi]
                else:
                    all_xs = [
                        float(n['x'])
                        for pnum, f0, _ in _sys_ranges_v
                        for n in parts[pnum][f0 + bi].get('notes', ())
                        if 'x' in n
                    ]
                    xb = (max(all_xs) + 1.8 * _sp_v) if all_xs else float(_top_st_v['x1'])
                return int(round(xa)) + 2, int(round(xb)) - 2

            def _volta_cov(bi: int) -> float:
                xa, xb = _bar_xspan_v(bi)
                if xb - xa < max(12, int(round(1.5 * _sp_v))) or xa < 0 or xb > _no_lines_v.shape[1]:
                    return 0.0
                sub = _no_lines_v[_vy0:_vy1, xa:xb]
                if sub.shape[0] < 4:
                    return 0.0
                return float(cv2.dilate(sub, np.ones((4, 1), np.uint8)).mean(axis=1).max())

            for _bi_v in range(_nb_v - 1):
                if not any(parts[pnum][f0 + _bi_v].get('repeat_backward') for pnum, f0, _ in _sys_ranges_v):
                    continue
                if _volta_cov(_bi_v) >= 0.65 and _volta_cov(_bi_v + 1) >= 0.65:
                    _b_start1 = _bi_v
                    while _b_start1 > 0 and _volta_cov(_b_start1 - 1) >= 0.72:
                        _b_start1 -= 1
                    for pnum, f0, _ in _sys_ranges_v:
                        parts[pnum][f0 + _b_start1]['ending_start'] = '1'
                        parts[pnum][f0 + _bi_v]['ending_stop'] = True
                        parts[pnum][f0 + _bi_v]['ending_num'] = '1'
                        parts[pnum][f0 + _bi_v + 1]['ending_start'] = '2'
                        parts[pnum][f0 + _bi_v + 1]['ending_stop'] = True
                        parts[pnum][f0 + _bi_v + 1]['ending_num'] = '2'

    for pn, rn in note_pairs:
        rn['tie_start'] = pn.get('tie_start', False)
        rn['tie_stop'] = pn.get('tie_stop', False)
    align_systems(parts, sys_bar_ranges, system_clefs)
    names = {}
    if any(bar['notes'] for bar in drone):
        from .drone import copy_navigation
        copy_navigation(parts[0], drone)
        parts.append(drone)
        names[width] = 'Ison'
    # The notes are read: the step of the words gets the rows that stand staggered too.
    words = layers['words'] = word_rows(layers)
    layers['ocr_heads'] = heads
    layers['ocr_bars'] = bars
    for index, staff in enumerate(staves):
        staff['barlines'] = bars.get(index, ())
        staff['rest_x'] = [r['x'] for r in all_rests if r['staff'] == index]
    # The binary layers can omit light pencil strokes.
    scan_layers = dict(layers, grey=grey)
    dynamic_marks.extend(hairpins.detect(scan_layers, staves))
    directions = expression.scan(scan_layers, staves, dynamic_marks)
    markings.unison_voice(staves, staff_bars, directions)
    dynamics.link_repeats(dynamic_marks, directions)
    timed_marks = dynamics.attach(staves, staff_bars, dynamic_marks)
    directions.extend(articulations.detect(layers, staves, heads))
    directions.extend(paired_breaths)
    if triple:
        directions.append(triple)
    directions.extend(ornament_marks)
    printed_marks = markings.attach(staves, staff_bars, directions, ison_letters=letters)
    scan_navigation.apply_endings(parts, staff_bars, triple)
    printed_marks.extend(markings.scan_holds(staves, staff_bars, holds, staff_holds))
    markings.separate_shared_holds(staff_bars, printed_marks)
    cautionary.editorial(layers, note_pairs)
    markings.update_notes(note_pairs)
    words = layers['words'] = lyric_rows(layers, dynamic_marks, timed_marks)
    out_key = keys[-1] if (keys and len(keys) >= 3 and keys[-1] == keys[-2] == keys[-3]) else key
    return {'musicxml': musicxml(parts, title, names), 'parts': parts, 'names': names, 'notes': notes, 'part_notes': part_notes, 'title': title,
            'staves': len(staves), 'systems': len({staff['system'] for staff in staves}), 'key': out_key, 'clefs': clefs, 'layers': layers,
            'meter': _meter_mod.closing_meter(parts, effective_meter), 'opening_meter': opening_meter,
            'system_clefs': [system_clefs[number] for number in sorted(system_clefs)],
            'ties_out': outgoing(heads, part_numbers, parts),
            'heads': heads, 'note_signs': found, 'starts': begin['starts'], 'ends': ends, 'bars': bars, 'signs': symbols['signs'],
            'keys': [start['key'] for start in begin['starts']], 'staff_keys': keys, 'ties': ties, 'slurs': slurs, 'repeats': page_repeats, 'words': words, 'triplets': triplets,
            'dynamics': timed_marks, 'markings': printed_marks, 'rests': all_rests, 'fermatas': holds, 'times': [([start['time']] if start.get('time') else []) + times.get(index, [])
                      for index, start in enumerate(begin['starts'])]}
