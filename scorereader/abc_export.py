"""Exports ScoreReader parts to standalone ABC 2.1 notation.

Produces valid ABC 2.1 text with headers (X, T, M, L, %%score, V, K),
system-aligned measure line breaks, notes, chords, durations, triplets,
ties, slurs, rests, grace notes, repeat barlines, and multi-verse w: lyrics.
"""
from __future__ import annotations

import re
from fractions import Fraction

from .music import STEPS, key_alters

KEY_NAMES: dict[int, str] = {
    -7: 'Cb', -6: 'Gb', -5: 'Db', -4: 'Ab', -3: 'Eb', -2: 'Bb', -1: 'F',
    0: 'C',
    1: 'G', 2: 'D', 3: 'A', 4: 'E', 5: 'B', 6: 'F#', 7: 'C#',
}

CLEF_NAMES: dict[str, str] = {
    'G': 'treble',
    'F': 'bass',
    'G8vb': 'treble-8',
    'C': 'alto',
}

ALTER_PREFIX: dict[int, str] = {
    -2: '__',
    -1: '_',
    0: '=',
    1: '^',
    2: '^^',
}

DEFAULT_BARS_PER_LINE = 4


def _frac(value) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(value).limit_denominator(192)


def _key_str(fifths: int) -> str:
    clamped = max(-7, min(7, int(fifths)))
    return KEY_NAMES[clamped]


def _clef_str(clef: str) -> str:
    return CLEF_NAMES.get(clef, 'treble')


def _meter_str(time_val: tuple | None) -> str:
    if time_val is None:
        return 'none'
    beats, beat_type, sym = time_val
    if sym == 'common':
        return 'C'
    if sym == 'cut':
        return 'C|'
    return f'{int(beats)}/{int(beat_type)}'


def _meter_beats(time_val: tuple | None) -> Fraction:
    if time_val is None:
        return Fraction(4)
    beats, beat_type, _ = time_val
    return Fraction(int(beats) * 4, max(1, int(beat_type)))


def _abc_duration(length: Fraction) -> str:
    """Formats a duration in quarter notes for L:1/4."""
    val = _frac(length)
    if val <= 0:
        return ''
    if val == 1:
        return ''
    if val.denominator == 1:
        return str(val.numerator)
    if val.numerator == 1:
        return f'/{val.denominator}'
    return f'{val.numerator}/{val.denominator}'


def _is_triplet_len(length: Fraction) -> bool:
    """Returns True when a duration represents a 3:2 triplet note."""
    val = _frac(length)
    if val <= 0 or val.denominator % 3 != 0:
        return False
    drawn = val * Fraction(3, 2)
    den = drawn.denominator
    return (den & (den - 1)) == 0 and drawn.numerator in (1, 2, 3, 4, 6, 7, 8)


def _abc_pitch(step: str, octave: int) -> str:
    """Formats a diatonic pitch in ABC 2.1 notation (C4 = C, C5 = c)."""
    letter = step.strip().upper()
    if octave >= 5:
        return letter.lower() + ("'" * (octave - 5))
    return letter + (',' * (4 - octave))


def _escape_lyric(text: str) -> str:
    """Escapes one syllable or reciting phrase for an ABC w: line."""
    clean = re.sub(r'\s+', ' ', text.strip())
    clean = clean.replace('\\', '\\\\')
    clean = clean.replace('~', '\\~')
    clean = clean.replace('_', '\\_')
    clean = clean.replace('*', '\\*')
    clean = clean.replace('-', '\\-')
    clean = clean.replace('|', '\\|')
    return clean.replace(' ', '~')


def _bar_voice_events(bar: dict, voice: int) -> list[dict]:
    """Builds ordered note, chord, and rest events for one voice inside one bar."""
    raw_notes = sorted(
        (n for n in bar.get('notes', []) if int(n.get('voice', 1)) == voice),
        key=lambda n: (_frac(n.get('onset', 0)), 0 if n.get('rest') else -int(n.get('midi', 0))),
    )
    quiet = [
        r for r in bar.get('rests', [])
        if int(r.get('voice', 1)) == voice and _frac(r.get('length', 0)) > 0
        and not any(
            _frac(n.get('onset', 0)) < _frac(r.get('onset', 0)) + _frac(r['length'])
            and _frac(r.get('onset', 0)) < _frac(n.get('onset', 0)) + _frac(n['length'])
            for n in raw_notes
        )
    ]
    combined = sorted(
        list(raw_notes) + [dict(r, rest=True) for r in quiet],
        key=lambda n: (_frac(n.get('onset', 0)), 0 if n.get('rest') else -int(n.get('midi', 0))),
    )
    graces = sorted(
        (g for g in bar.get('graces', []) if int(g.get('voice', 1)) == voice),
        key=lambda g: (_frac(g.get('onset', 0)), float(g.get('x', 0.0))),
    )

    # Group simultaneous pitched notes into chords while keeping rests separate.
    events: list[dict] = []
    idx = 0
    while idx < len(combined):
        item = combined[idx]
        onset = _frac(item.get('onset', 0))
        if item.get('rest'):
            events.append({
                'onset': onset,
                'length': _frac(item['length']),
                'rest': True,
                'notes': [],
                'graces': [],
            })
            idx += 1
            continue
        chord_notes = [item]
        idx += 1
        while idx < len(combined) and not combined[idx].get('rest') and _frac(combined[idx].get('onset', 0)) == onset:
            chord_notes.append(combined[idx])
            idx += 1
        chord_notes.sort(key=lambda n: (int(n.get('midi', 0)), str(n.get('step', 'C'))))
        step_len = min(_frac(n['length']) for n in chord_notes)
        attached_graces = []
        while graces and _frac(graces[0].get('onset', 0)) <= onset:
            attached_graces.append(graces.pop(0))
        events.append({
            'onset': onset,
            'length': step_len,
            'rest': False,
            'notes': chord_notes,
            'graces': attached_graces,
        })
    return events


def _event_lyrics(event: dict) -> dict[int, tuple[str, str]]:
    """Extracts {verse_number: (text, syllabic)} from a note or chord event."""
    out: dict[int, tuple[str, str]] = {}
    # Prefer the highest-pitched note in a chord when multiple notes carry lyrics.
    for note in reversed(event['notes']):
        if note.get('lyrics'):
            for verse, text, syll in note['lyrics']:
                vnum = int(verse)
                if vnum not in out and str(text).strip():
                    out[vnum] = (str(text), str(syll or 'single'))
        elif note.get('lyric') and 1 not in out and str(note['lyric']).strip():
            out[1] = (str(note['lyric']), str(note.get('syllabic') or 'single'))
    return out


def _bar_duration(bar: dict, active_meter: tuple | None) -> Fraction:
    """Computes the reference duration of a bar across all voices."""
    ends = [
        _frac(n.get('onset', 0)) + _frac(n.get('length', 0))
        for n in bar.get('notes', [])
        if _frac(n.get('length', 0)) > 0
    ]
    ends.extend(
        _frac(r.get('onset', 0)) + _frac(r.get('length', 0))
        for r in bar.get('rests', [])
        if _frac(r.get('length', 0)) > 0
    )
    return max(ends) if ends else _meter_beats(bar.get('time') or active_meter)


def _system_slices(parts: list[list[dict]], total_bars: int) -> list[tuple[int, int]]:
    """Splits bar indices into system-aligned line slices."""
    if total_bars <= 0:
        return []
    # Use explicit (page, system) tags on bars when available.
    tags: list[tuple | None] = []
    has_system = False
    for b_idx in range(total_bars):
        tag = None
        for part in parts:
            if b_idx < len(part) and 'system' in part[b_idx]:
                tag = (part[b_idx].get('page', 0), part[b_idx]['system'])
                has_system = True
                break
        tags.append(tag)
    if has_system:
        slices: list[tuple[int, int]] = []
        start = 0
        for b_idx in range(1, total_bars):
            if tags[b_idx] != tags[start]:
                slices.append((start, b_idx))
                start = b_idx
        slices.append((start, total_bars))
        return slices
    return [(i, min(total_bars, i + DEFAULT_BARS_PER_LINE)) for i in range(0, total_bars, DEFAULT_BARS_PER_LINE)]


def _format_note_token(note: dict, bar_alters: dict[tuple[str, int], int], key_map: dict[int, int],
                       tied_in: dict[tuple[str, int], int], dur_override: Fraction | None = None,
                       include_tie: bool = True) -> str:
    """Formats one pitched note with accidental, octave, duration, and optional tie."""
    step = str(note['step']).strip().upper()
    octave = int(note['octave'])
    alter = int(note.get('alter', 0))
    step_idx = STEPS.index(step) if step in STEPS else 0
    pkey = (step, octave)
    cur = bar_alters.get(pkey, key_map.get(step_idx, 0))
    tie_stop = bool(note.get('tie_stop'))
    acc = ''
    if alter != cur:
        if not (tie_stop and tied_in.get(pkey) == alter):
            acc = ALTER_PREFIX.get(max(-2, min(2, alter)), '')
            bar_alters[pkey] = alter
    dur = _abc_duration(dur_override if dur_override is not None else _frac(note['length']))
    tie = '-' if (include_tie and note.get('tie_start')) else ''
    return f'{acc}{_abc_pitch(step, octave)}{dur}{tie}'


def _render_bar_voice(bar: dict, voice: int, fallback_dur: Fraction,
                      state: dict, verse_nums: list[int],
                      verse_state: dict[int, dict]) -> tuple[str, dict[int, list[str]]]:
    """Renders one bar of one voice and returns (abc_music, {verse: [lyric_tokens]})."""
    bar_key = int(bar.get('key', state['key']))
    bar_clef = str(bar.get('clef', state['clef']))
    bar_time = bar.get('time')
    prefix_fields: list[str] = []
    if bar_key != state['key']:
        prefix_fields.append(f'[K:{_key_str(bar_key)}]')
        state['key'] = bar_key
    if bar_clef != state['clef']:
        prefix_fields.append(f'[K:clef={_clef_str(bar_clef)}]')
        state['clef'] = bar_clef
    if bar_time is not None and bar_time != state['time']:
        prefix_fields.append(f'[M:{_meter_str(bar_time)}]')
        state['time'] = bar_time

    events = _bar_voice_events(bar, voice)
    key_map = key_alters(bar_key)
    bar_alters: dict[tuple[str, int], int] = {}
    tied_in: dict[tuple[str, int], int] = dict(state['tied_alters'])
    next_tied: dict[tuple[str, int], int] = {}

    # Fill leading or internal gaps with explicit rests so timelines stay exact.
    timeline: list[dict] = []
    pos = Fraction(0)
    for ev in events:
        if ev['onset'] > pos:
            timeline.append({
                'onset': pos,
                'length': ev['onset'] - pos,
                'rest': True,
                'notes': [],
                'graces': [],
            })
        timeline.append(ev)
        pos = max(pos, ev['onset'] + ev['length'])
    if not timeline:
        timeline.append({
            'onset': Fraction(0),
            'length': fallback_dur if fallback_dur > 0 else Fraction(4),
            'rest': True,
            'notes': [],
            'graces': [],
        })

    tokens: list[str] = list(prefix_fields)
    bar_lyrics: dict[int, list[str]] = {v: [] for v in verse_nums}
    idx = 0
    while idx < len(timeline):
        # Detect consecutive triplet runs and emit (3 with drawn lengths.
        if _is_triplet_len(timeline[idx]['length']):
            run_end = idx
            while run_end < len(timeline) and _is_triplet_len(timeline[run_end]['length']) and run_end - idx < 3:
                run_end += 1
            run = timeline[idx:run_end]
            if len(run) == 3:
                tuplet_prefix = '(3'
                drawn_override = True
            elif len(run) == 2 and (run[0]['length'] + run[1]['length']).denominator % 3 != 0:
                tuplet_prefix = '(3:2:2'
                drawn_override = True
            else:
                tuplet_prefix = '(3:2:1'
                drawn_override = True
            group_parts: list[str] = []
            for pos_in_run, ev in enumerate(run):
                ev_len = ev['length'] * Fraction(3, 2) if drawn_override else ev['length']
                part = _render_single_event(ev, ev_len, bar_alters, key_map, tied_in, next_tied, state, verse_nums, verse_state, bar_lyrics)
                if pos_in_run == 0:
                    part = tuplet_prefix + part
                group_parts.append(part)
            tokens.append(''.join(group_parts))
            idx = run_end
            continue

        ev = timeline[idx]
        part = _render_single_event(ev, ev['length'], bar_alters, key_map, tied_in, next_tied, state, verse_nums, verse_state, bar_lyrics)
        tokens.append(part)
        idx += 1

    state['tied_alters'] = next_tied
    return ' '.join(tokens), bar_lyrics


def _render_single_event(ev: dict, draw_len: Fraction, bar_alters: dict[tuple[str, int], int],
                         key_map: dict[int, int], tied_in: dict[tuple[str, int], int],
                         next_tied: dict[tuple[str, int], int], state: dict,
                         verse_nums: list[int], verse_state: dict[int, dict],
                         bar_lyrics: dict[int, list[str]]) -> str:
    """Renders a single rest, note, or chord and appends aligned lyric tokens."""
    if ev['rest']:
        return f'z{_abc_duration(draw_len)}'

    notes = ev['notes']
    slur_start = any(n.get('slur_start') for n in notes)
    slur_stop = any(n.get('slur_stop') for n in notes)

    grace_str = ''
    if ev['graces']:
        g_tokens = []
        for g in ev['graces']:
            g_step = str(g['step']).strip().upper()
            g_oct = int(g['octave'])
            g_alt = int(g.get('alter', 0))
            g_idx = STEPS.index(g_step) if g_step in STEPS else 0
            g_cur = bar_alters.get((g_step, g_oct), key_map.get(g_idx, 0))
            g_acc = ALTER_PREFIX.get(max(-2, min(2, g_alt)), '') if g_alt != g_cur else ''
            g_tokens.append(f'{g_acc}{_abc_pitch(g_step, g_oct)}')
        grace_str = '{/' + ''.join(g_tokens) + '}'

    open_paren = ''
    if slur_start:
        open_paren = '('
        state['slur_depth'] += 1

    if len(notes) == 1:
        n = notes[0]
        body = _format_note_token(n, bar_alters, key_map, tied_in, dur_override=draw_len, include_tie=False)
        tie_suffix = '-' if n.get('tie_start') else ''
        pkey = (str(n['step']).strip().upper(), int(n['octave']))
        if n.get('tie_start'):
            next_tied[pkey] = int(n.get('alter', 0))
        else:
            next_tied.pop(pkey, None)
    else:
        all_tied = all(n.get('tie_start') for n in notes)
        inner = []
        for n in notes:
            piece = _format_note_token(
                n, bar_alters, key_map, tied_in, dur_override=Fraction(1), include_tie=not all_tied,
            )
            inner.append(piece)
            pkey = (str(n['step']).strip().upper(), int(n['octave']))
            if n.get('tie_start'):
                next_tied[pkey] = int(n.get('alter', 0))
            else:
                next_tied.pop(pkey, None)
        body = '[' + ''.join(inner) + ']' + _abc_duration(draw_len)
        tie_suffix = '-' if all_tied else ''

    close_paren = ''
    if slur_stop and state['slur_depth'] > 0:
        close_paren = ')'
        state['slur_depth'] -= 1

    # Align one lyric slot per sung note or chord across every active verse.
    if verse_nums:
        ev_lyr = _event_lyrics(ev)
        is_tied_cont = all(n.get('tie_stop') for n in notes)
        for vnum in verse_nums:
            vinfo = verse_state[vnum]
            if vnum in ev_lyr:
                text, syll = ev_lyr[vnum]
                tok = _escape_lyric(text)
                if syll in ('begin', 'middle'):
                    tok += '-'
                bar_lyrics[vnum].append(tok)
                vinfo['started'] = True
            elif is_tied_cont or state['slur_depth'] > 0 or slur_stop or vinfo['started']:
                bar_lyrics[vnum].append('_' if vinfo['started'] else '*')
            else:
                bar_lyrics[vnum].append('*')

    return f'{open_paren}{grace_str}{body}{close_paren}{tie_suffix}'


def _bar_end_marker(bar: dict, next_bar: dict | None, is_last: bool) -> str:
    """Returns the ABC 2.1 barline symbol at the end of a bar."""
    back = bool(bar.get('repeat_backward'))
    fwd_next = bool(next_bar.get('repeat_forward')) if next_bar is not None else False
    if back and fwd_next:
        return ':| |:'
    if back:
        return ':|'
    if is_last:
        return '|]'
    if fwd_next:
        return '|:'
    return '|'


def to_abc(parts: list[list[dict]], title: str = '', names: dict[int, str] | None = None) -> str:
    """Converts ScoreReader parts into a standalone ABC 2.1 tune string.

    Args:
      parts: List of staff parts, each a list of bar dicts matching scorereader.music.musicxml().
      title: Optional tune title for the T: header field.
      names: Optional {part_index: part_name} map for V: voice labels.

    Returns:
      Valid standalone ABC 2.1 text ending with a newline.
    """
    clean_title = re.sub(r'\s+', ' ', title.strip()) if title else 'Untitled'
    non_empty_parts = [bars if bars else [{'notes': [], 'clef': 'G', 'key': 0}] for bars in parts]
    if not non_empty_parts:
        return '\n'.join(['X:1', f'T:{clean_title}', 'M:none', 'L:1/4', 'K:C']) + '\n'

    total_bars = max(len(bars) for bars in non_empty_parts)
    # Pad shorter parts with empty bars so every voice aligns across systems.
    padded: list[list[dict]] = []
    for bars in non_empty_parts:
        last = bars[-1] if bars else {'clef': 'G', 'key': 0}
        pad_bars = list(bars) + [
            {'notes': [], 'clef': last.get('clef', 'G'), 'key': last.get('key', 0)}
            for _ in range(total_bars - len(bars))
        ]
        padded.append(pad_bars)

    # Determine initial meter and key from the first bar that sets them.
    init_time = next(
        (bar['time'] for bars in padded for bar in bars if bar.get('time') is not None),
        None,
    )
    init_key = int(padded[0][0].get('key', 0)) if padded and padded[0] else 0

    # Discover active voices per staff part and build voice metadata.
    voice_specs: list[dict] = []
    score_groups: list[str] = []
    for p_idx, bars in enumerate(padded):
        used_voices = sorted({
            int(n.get('voice', 1))
            for bar in bars
            for n in list(bar.get('notes', [])) + list(bar.get('rests', []))
        })
        if not used_voices:
            used_voices = [1]
        part_name = (names or {}).get(p_idx, f'Staff {p_idx + 1}').replace('"', "'")
        init_clef = str(bars[0].get('clef', 'G'))
        if len(used_voices) == 1:
            vid = f'P{p_idx + 1}'
            voice_specs.append({
                'id': vid, 'part': p_idx, 'voice': used_voices[0],
                'clef': init_clef, 'name': part_name, 'stem': None,
            })
            score_groups.append(vid)
        else:
            group_ids = []
            for v in used_voices:
                vid = f'P{p_idx + 1}V{v}'
                voice_specs.append({
                    'id': vid, 'part': p_idx, 'voice': v,
                    'clef': init_clef, 'name': part_name if v == used_voices[0] else '',
                    'stem': 'up' if v == 1 else 'down',
                })
                group_ids.append(vid)
            score_groups.append('(' + ' '.join(group_ids) + ')')

    # Collect which verse numbers appear in each voice so w: lines stay consistent.
    voice_verses: dict[str, list[int]] = {}
    for spec in voice_specs:
        vset: set[int] = set()
        for bar in padded[spec['part']]:
            for n in bar.get('notes', []):
                if n.get('rest') or int(n.get('voice', 1)) != spec['voice']:
                    continue
                if n.get('lyrics'):
                    for vnum, txt, _ in n['lyrics']:
                        if str(txt).strip():
                            vset.add(int(vnum))
                elif n.get('lyric') and str(n['lyric']).strip():
                    vset.add(1)
        voice_verses[spec['id']] = sorted(vset)

    # Precompute reference duration per bar across all parts.
    bar_durs: list[Fraction] = []
    cur_meter = init_time
    for b_idx in range(total_bars):
        for part in padded:
            if part[b_idx].get('time') is not None:
                cur_meter = part[b_idx]['time']
                break
        dur = max(_bar_duration(part[b_idx], cur_meter) for part in padded)
        bar_durs.append(dur)

    # Build ABC 2.1 header.
    lines: list[str] = [
        'X:1',
        f'T:{clean_title}',
        f'M:{_meter_str(init_time)}',
        'L:1/4',
    ]
    if len(voice_specs) > 1 or len(score_groups) > 1:
        lines.append('%%score ' + ' '.join(score_groups))
    for spec in voice_specs:
        attrs = [f'clef={_clef_str(spec["clef"])}']
        if spec['name']:
            attrs.append(f'name="{spec["name"]}"')
        if spec['stem']:
            attrs.append(f'stem={spec["stem"]}')
        lines.append(f'V:{spec["id"]} ' + ' '.join(attrs))
    lines.append(f'K:{_key_str(init_key)}')

    # Maintain per-voice state across systems.
    voice_states = {
        spec['id']: {
            'key': init_key,
            'clef': spec['clef'],
            'time': init_time,
            'tied_alters': {},
            'slur_depth': 0,
        }
        for spec in voice_specs
    }
    verse_states = {
        spec['id']: {v: {'started': False} for v in voice_verses[spec['id']]}
        for spec in voice_specs
    }

    # Emit [V:<id>] voice blocks with exact matching line and bar counts across parts.
    slices = _system_slices(padded, total_bars)
    for spec in voice_specs:
        vid = spec['id']
        bars = padded[spec['part']]
        vnums = voice_verses[vid]
        vstate = voice_states[vid]
        lstate = verse_states[vid]
        lines.append(f'[V:{vid}]')
        for b_start, b_end in slices:
            bar_strs: list[str] = []
            verse_bar_tokens: dict[int, list[str]] = {v: [] for v in vnums}
            for b_idx in range(b_start, b_end):
                bar = bars[b_idx]
                next_bar = bars[b_idx + 1] if b_idx + 1 < total_bars else None
                music_str, b_lyr = _render_bar_voice(bar, spec['voice'], bar_durs[b_idx], vstate, vnums, lstate)
                # Close any open slur cleanly at the end of the final bar of the piece.
                if b_idx + 1 == total_bars and vstate['slur_depth'] > 0:
                    music_str = music_str + (')' * vstate['slur_depth'])
                    vstate['slur_depth'] = 0
                lead = '|: ' if (b_idx == b_start and bar.get('repeat_forward')) else ''
                trail = _bar_end_marker(bar, next_bar, is_last=(b_idx + 1 == total_bars))
                # Move a forward repeat that begins on the next line to that line's leading barline.
                if b_idx + 1 == b_end and next_bar is not None:
                    if trail == '|:':
                        trail = '|'
                    elif trail == ':| |:':
                        trail = ':|'
                bar_strs.append(f'{lead}{music_str} {trail}')
                for v in vnums:
                    verse_bar_tokens[v].append(' '.join(b_lyr[v]) if b_lyr[v] else '*')
            lines.append(' '.join(bar_strs))
            for v in vnums:
                if any(tok not in ('*', '_') for seg in verse_bar_tokens[v] for tok in seg.split()):
                    lines.append('w: ' + ' | '.join(verse_bar_tokens[v]))

    return '\n'.join(lines) + '\n'
