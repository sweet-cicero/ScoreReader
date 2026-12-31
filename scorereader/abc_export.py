"""Exports ScoreReader parts to standalone ABC 2.1 notation.

Produces valid ABC 2.1 text with headers (X, T, M, L, %%score, V, K),
system-aligned measure line breaks, notes, chords, durations, triplets,
ties, slurs, rests, grace notes, repeat barlines, and multi-verse w: lyrics.
"""
from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction

from .dynamics import HAIRPINS, LEVELS, WORDS, word_text
from .markings import ACCIDENTAL_ALTERS, DIRECTIONS
from .music import STEPS, cancelled_key, direction_text, key_alters, key_signs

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
    return (den & (den - 1)) == 0 and drawn <= Fraction(4) and drawn.numerator in (1, 2, 3, 4, 6, 7, 8)


_STD_REST_DURS: tuple[Fraction, ...] = (
    Fraction(4), Fraction(3), Fraction(2), Fraction(3, 2), Fraction(1),
    Fraction(3, 4), Fraction(1, 2), Fraction(3, 8), Fraction(1, 4),
    Fraction(1, 8), Fraction(1, 16), Fraction(1, 32), Fraction(1, 64), Fraction(1, 128),
)


def _is_valid_abc_dur(length: Fraction) -> bool:
    """Returns True when length can be rendered as a single valid ABC 2.1 note/rest token."""
    val = _frac(length)
    if val <= 0:
        return False
    if _is_triplet_len(val):
        return True
    den = val.denominator
    if (den & (den - 1)) != 0:
        return False
    return (val <= Fraction(4) and val.numerator in (1, 2, 3, 4, 6, 7, 8)) or val in {
        Fraction(6), Fraction(8), Fraction(12),
    }


def _split_rest_durations(length: Fraction) -> list[Fraction]:
    """Decomposes any positive rest duration into valid standard and/or triplet ABC rest chunks."""
    rem = _frac(length)
    if rem <= 0:
        return []
    if _is_triplet_len(rem) or (rem in _STD_REST_DURS):
        return [rem]
    out: list[Fraction] = []
    if rem > Fraction(4):
        while rem > Fraction(4):
            out.append(Fraction(4))
            rem -= Fraction(4)
        out.extend(_split_rest_durations(rem))
        return out
    if rem.denominator % 3 == 0:
        d3 = rem.denominator // 3
        if (d3 & (d3 - 1)) == 0:
            q, r = divmod(rem.numerator, 3)
            main_part = Fraction(q, d3)
            trip_part = Fraction(r, rem.denominator)
            if main_part > 0:
                out.extend(_split_rest_durations(main_part))
            if trip_part > 0:
                out.extend(_split_rest_durations(trip_part))
            return out
    for unit in _STD_REST_DURS:
        while rem >= unit:
            out.append(unit)
            rem -= unit
    if rem > 0:
        out.append(rem)
    return out


def _abc_pitch(step: str, octave: int) -> str:
    """Formats a diatonic pitch in ABC 2.1 notation (C4 = C, C5 = c)."""
    letter = step.strip().upper()
    if octave >= 5:
        return letter.lower() + ("'" * (octave - 5))
    return letter + (',' * (4 - octave))


_ABC_STRIP_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]')


def _clean_abc_lyric(val: object) -> str:
    return _ABC_STRIP_RE.sub('', str(val or '')).strip()


def _escape_lyric(text: str) -> str:
    """Escapes one syllable or reciting phrase for an ABC w: line."""
    clean = re.sub(r'\s+', ' ', _clean_abc_lyric(text))
    clean = clean.replace('\\', '\\\\')
    clean = clean.replace('~', '\\~')
    clean = clean.replace('_', '\\_')
    clean = clean.replace('*', '\\*')
    clean = clean.replace('-', '\\-')
    clean = clean.replace('|', '\\|')
    clean = clean.replace('%', '\\%')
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
    # PDF draw order can reverse the two grace notes at a release.
    ordered = sorted(
        (g for g in bar.get('graces', ()) if int(g.get('voice', 1)) == voice),
        key=lambda g: (_frac(g.get('onset', 0)), float(g.get('x', 0.0))),
    )
    graces = [g for g in ordered if not g.get('after')]

    # In a split score a hairpin can end during a sustained note. Tie the note across the mark.
    anchors = sorted({_frac(d['onset']) for d in (*bar.get('dynamics', ()), *bar.get('markings', ()))
                      if int(d.get('voice', 1)) == voice})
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
                'fermata': bool(item.get('fermata')),
                'fermata_inverted': bool(item.get('fermata_inverted')),
                'articulations': item.get('articulations', ()),
                'ornaments': item.get('ornaments', ()),
                'mark_placement': item.get('mark_placement', {}),
                'mark_parentheses': item.get('mark_parentheses', ()),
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
        # In ABC 2.1 an incoming tie on (step, octave) applies to every note of that (step, octave) in the chord,
        # so drop any conflicting different-alter duplicate on a tied-in (step, octave) while keeping untied [D,^D,].
        tied_pkeys: dict[tuple[str, int], int] = {}
        for n in chord_notes:
            if n.get('tie_stop'):
                tied_pkeys[(str(n.get('step', 'C')).strip().upper(), int(n.get('octave', 4)))] = int(n.get('alter', 0))
        if tied_pkeys and any(
            (str(n.get('step', 'C')).strip().upper(), int(n.get('octave', 4))) in tied_pkeys
            and int(n.get('alter', 0)) != tied_pkeys[(str(n.get('step', 'C')).strip().upper(), int(n.get('octave', 4)))]
            for n in chord_notes
        ):
            deduped: list[dict] = []
            dropped_by_pkey: list[tuple[tuple[str, int], dict]] = []
            for n in chord_notes:
                pkey = (str(n.get('step', 'C')).strip().upper(), int(n.get('octave', 4)))
                if pkey in tied_pkeys and int(n.get('alter', 0)) != tied_pkeys[pkey]:
                    dropped_by_pkey.append((pkey, n))
                else:
                    deduped.append(dict(n))
            for pkey, dn in dropped_by_pkey:
                for sn in deduped:
                    if (str(sn.get('step', 'C')).strip().upper(), int(sn.get('octave', 4))) == pkey:
                        if dn.get('lyrics') and not sn.get('lyrics'):
                            sn['lyrics'] = dn['lyrics']
                        if dn.get('lyric') and not sn.get('lyric'):
                            sn['lyric'] = dn['lyric']
                            if 'syllabic' in dn:
                                sn['syllabic'] = dn['syllabic']
                        for flag in ('fermata', 'fermata_inverted', 'slur_start', 'slur_stop'):
                            if dn.get(flag):
                                sn[flag] = True
                        break
            chord_notes = deduped
        step_len = min(_frac(n['length']) for n in chord_notes)
        attached_graces = []
        while graces and _frac(graces[0].get('onset', 0)) <= onset:
            attached_graces.append(graces.pop(0))
        cuts = [at for at in anchors if onset < at < onset + step_len]
        if cuts:
            pieces = []
            start = onset
            for stop in cuts + [onset + step_len]:
                pieces.extend(_split_rest_durations(stop - start))
                start = stop
        elif step_len > 0 and not _is_valid_abc_dur(step_len):
            pieces = _split_rest_durations(step_len)
        else:
            pieces = [step_len]
        if len(pieces) > 1:
            cur_on = onset
            for p_idx, piece_len in enumerate(pieces):
                is_first = p_idx == 0
                is_last = p_idx == len(pieces) - 1
                chunk_notes = []
                for n in chord_notes:
                    cn = {
                        k: v for k, v in n.items()
                        if is_first or k not in ('lyrics', 'lyric', 'syllabic', 'articulations', 'ornaments',
                                                 'accidental', 'parentheses', 'accidental_marks', 'mark_parentheses')
                    }
                    cn['onset'] = cur_on
                    cn['length'] = piece_len
                    cn['tie_stop'] = bool(n.get('tie_stop')) if is_first else True
                    cn['tie_start'] = bool(n.get('tie_start')) if is_last else True
                    cn['fermata'] = bool(n.get('fermata')) if is_first else False
                    cn['slur_start'] = bool(n.get('slur_start')) if is_first else False
                    cn['slur_stop'] = bool(n.get('slur_stop')) if is_last else False
                    chunk_notes.append(cn)
                events.append({
                    'onset': cur_on,
                    'length': piece_len,
                    'rest': False,
                    'notes': chunk_notes,
                    'graces': attached_graces if is_first else [],
                })
                cur_on += piece_len
        else:
            events.append({
                'onset': onset,
                'length': step_len,
                'rest': False,
                'notes': chord_notes,
                'graces': attached_graces,
            })
    for grace in ordered:
        if grace.get('after'):
            event = next((e for e in reversed(events) if not e['rest']
                          and e['onset'] + e['length'] == grace['onset']), None)
            if event:
                event.setdefault('after_graces', []).append(grace)
    return events


def _event_lyrics(event: dict) -> dict[int, tuple[str, str]]:
    """Extracts {verse_number: (text, syllabic)} from a note or chord event."""
    out: dict[int, tuple[str, str]] = {}
    # Prefer the highest-pitched note in a chord when multiple notes carry lyrics.
    for note in reversed(event['notes']):
        if note.get('lyrics'):
            for verse, text, syll in note['lyrics']:
                vnum = int(verse)
                clean_t = _clean_abc_lyric(text)
                if vnum not in out and clean_t:
                    out[vnum] = (clean_t, str(syll or 'single'))
        elif note.get('lyric') and 1 not in out:
            clean_t = _clean_abc_lyric(note['lyric'])
            if clean_t:
                out[1] = (clean_t, str(note.get('syllabic') or 'single'))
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
    if note.get('accidental') and ACCIDENTAL_ALTERS.get(note['accidental']) != alter:
        raise ValueError(f'The accidental {note["accidental"]!r} does not agree with the pitch.')
    carry = tie_stop and tied_in.get(pkey) == alter and pkey not in bar_alters
    if note.get('accidental') or (alter != cur and not carry):
        acc = ALTER_PREFIX.get(max(-2, min(2, alter)), '')
        bar_alters[pkey] = alter
    dur = _abc_duration(dur_override if dur_override is not None else _frac(note['length']))
    tie = '-' if (include_tie and note.get('tie_start')) else ''
    return f'{acc}{_abc_pitch(step, octave)}{dur}{tie}'


_ABC_LEVELS = frozenset({'p', 'pp', 'ppp', 'pppp', 'f', 'ff', 'fff', 'ffff', 'mp', 'mf', 'sfz'})


def _dynamic_abc(item: dict, *, as_text: bool = False) -> str:
    """Use positioned text for marks that have no ABC 2.1 decoration."""
    mark = item['mark']
    if mark in _ABC_LEVELS and not as_text:
        return f'!{mark}!'
    if mark in HAIRPINS:
        return f'!{mark}(!'
    if mark.endswith('-stop') and mark[:-5] in HAIRPINS:
        return f'!{mark[:-5]})!'
    if mark in LEVELS or mark in WORDS:
        side = '^' if item.get('placement') == 'above' else '_'
        text = word_text(item) if mark in WORDS else mark
        if mark in LEVELS and item.get('parentheses'):
            text = f'({mark})'
        return f'"{side}{text}"'
    raise ValueError(f'Unknown dynamic mark {mark!r}.')


_ABC_DIRECTIONS = {'segno': '!segno!', 'coda': '!coda!', 'da-capo': '!D.C.!', 'dal-segno': '!D.S.!', 'fine': '!fine!'}
_ABC_SYMBOLS = {
    'strong-accent': '!marcato!',
    'breath-mark-upbow': '!breath!',
    'staccato': '.', 'accent': '!accent!', 'tenuto': '!tenuto!', 'breath-mark': '!breath!',
    'trill-mark': '!trill!', 'mordent': '!lowermordent!', 'inverted-mordent': '!uppermordent!',
    'turn': '!turn!', 'inverted-turn': '!invertedturn!',
}
_ANNOTATED_SYMBOLS = {'caesura': '//', 'left-angle': '<', 'tremblement': 'Tremblement', 'single-wave': '~'}


def _remark(text: str) -> str:
    # Some ABC readers treat unquoted letters in a remark as chord pitches.
    return f'[r:"{text}"]'


def _marking_abc(item: dict) -> str:
    mark = item['mark']
    if mark == 'metronome':
        from .metronome import beat_name, tempo
        _, _, beat, speed = tempo(item.get('text', ''))
        if speed == 'pulse' or beat_name(speed) or speed.startswith(('c. ', 'ca. ')):
            # Verovio aborts if a quoted Q field has a nonnumeric value after the equals sign.
            side = '_' if item.get('placement') == 'below' else '^'
            return f'"{side}{item["text"]}"'
        if not speed.isdigit():
            # A range gives no single playback speed.
            return f'[Q:"{item["text"]}"]'
        return f'[Q:{beat.numerator}/{beat.denominator}={speed}]'
    if mark not in DIRECTIONS:
        raise ValueError(f'Unknown direction {mark!r}.')
    text = direction_text(item)
    if mark in _ABC_DIRECTIONS and (mark in ('segno', 'coda') or text == DIRECTIONS[mark]):
        return _ABC_DIRECTIONS[mark]
    side = '_' if item.get('placement') == 'below' else '^'
    if re.search(r'[\\|%\r\n]', text):
        text = DIRECTIONS[mark]
    # music21 reads a comma as a chord separator. Use the small comma only in text.
    text = text.replace(',', '\ufe50')
    # abcjs splits annotations at every ASCII semicolon. U+037E has the same Unicode canonical form.
    text = text.replace(';', '\u037e')
    if '"' in text:
        # Some ABC readers end the annotation at an escaped quote. Keep the source positions in a remark.
        positions = [str(i) for i, char in enumerate(text) if char == '"']
        quotes = iter('“”' * len(positions))
        text = ''.join(next(quotes) if char == '"' else char for char in text)
        return _remark('quotes ' + ' '.join(positions)) + f'"{side}{text}"'
    return f'"{side}{text}"'


def _fermata_abc(events: list[dict]) -> str:
    holds = [e for e in events if e.get('fermata')]
    if not holds:
        return ''
    return '!invertedfermata!' if any(e.get('fermata_inverted') for e in holds) else '!fermata!'


_ARROW_SIGNS = {'flat-up': '♭↑', 'sharp-down': '♯↓'}


def _arrow_accidentals(notes: list[dict], graces: list[dict]) -> str:
    """Identify the marked pitch in a chord. ABC uses the ordinary sign for the base pitch."""
    labels = []
    for group, grace in ((graces, True), (notes, False)):
        for note in group:
            name = note.get('accidental')
            if name not in _ARROW_SIGNS:
                continue
            step = note['step'].upper()
            if step not in STEPS or len(step) != 1 or note['alter'] != ACCIDENTAL_ALTERS[name]:
                raise ValueError(f'The accidental {name!r} does not agree with the pitch.')
            pitch = f"{step}{_ARROW_SIGNS[name]}{int(note['octave'])}"
            labels.append(f'"^({pitch})"' if grace else f'"^{pitch}"')
    return ''.join(labels)


def _position_ornaments(timeline: list[dict], changes: dict, fields: list[str]) -> None:
    """Keep the side of each decoration in a voice and bar."""
    for i, event in enumerate(timeline, 1):
        notes = [event] if event['rest'] else event['notes']
        onset = event['onset']
        # A previous instruction can put an upright fermata below the staff.
        if any(n.get('fermata') and not n.get('fermata_inverted')
               for n in (*notes, *event.get('graces', ()), *event.get('after_graces', ()))):
            changes.setdefault(onset, 'above')
        sides = {mark: side for note in notes for mark, side in note.get('mark_placement', {}).items()
                 if mark in _ABC_SYMBOLS and (mark in note.get('articulations', ()) or mark in note.get('ornaments', ()))}
        # ABC gives each note one ornament position. Some readers use the stem for the three close articulations.
        for mark in sorted(sides, key=lambda m: m in ('accent', 'tenuto', 'staccato')):
            side = sides[mark]
            if side not in ('above', 'below'):
                raise ValueError(f'Invalid placement for {mark} {side!r}.')
            if changes.setdefault(onset, side) != side:
                fields.append(_remark(f'side {i} {mark} {side}'))


def _symbols_abc(events: list[dict]) -> str:
    # ABC applies a decoration before a chord to the entire chord.
    marks = Counter()
    for event in events:
        for group in ('articulations', 'ornaments'):
            if event.get(group):
                marks |= Counter(event[group])
    symbols = []
    for mark, count in marks.items():
        if mark in _ANNOTATED_SYMBOLS:
            below = any(e.get('mark_placement', {}).get(mark) == 'below' for e in events)
            side = '_' if below else '^'
            symbol = f'"{side}{_ANNOTATED_SYMBOLS[mark]}"'
        else:
            symbol = _ABC_SYMBOLS[mark]
        symbols.append(symbol * count)
    return ''.join(symbols)


def _editorial_abc(notes: list[dict]) -> str:
    """An annotation preserves the printed sign without changing the pitch."""
    labels = []
    for note in notes:
        for item in note.get('accidental_marks', ()):
            name, placement = item['mark'], item['placement']
            if name not in ('flat', 'sharp', 'natural') or placement not in ('above', 'below'):
                raise ValueError(f'Invalid editorial accidental {item!r}.')
            side = '^' if placement == 'above' else '_'
            sign = {'flat': '♭', 'sharp': '♯', 'natural': '♮'}[name]
            if item.get('parentheses'):
                sign = f'({sign})'
            if len(notes) > 1:
                sign = f"{note['step']}{int(note['octave'])} {sign}"
            labels.append(f'"{side}{sign}"')
    return ''.join(labels)


def _quote_remarks(body: str) -> str:
    """Place quote positions before the first decoration in the measure."""
    if '[r:"quotes ' not in body:
        return body
    # abcjs treats a field between two annotations as a chord. Count visible annotations in print order.
    prefix = []

    def move(match):
        if not match.start():
            return match[0]
        index = 1 + len(re.findall(r'"[_^][^"]+"', body[:match.start()]))
        prefix.append(_remark(f'quotes@{index} {match[1]}'))
        return ''

    music = re.sub(r'\[r:"quotes ([0-9 ]+)"\]', move, body)
    return ''.join(prefix) + music


def _render_bar_voice(bar: dict, voice: int, fallback_dur: Fraction,
                      state: dict, verse_nums: list[int],
                      verse_state: dict[int, dict],
                      synced_time: tuple | None = None) -> tuple[str, dict[int, list[str]]]:
    """Renders one bar of one voice and returns (abc_music, {verse: [lyric_tokens]})."""
    bar_key = int(bar.get('key', state['key']))
    bar_clef = str(bar.get('clef', state['clef']))
    bar_time = synced_time if synced_time is not None else bar.get('time')
    prefix_fields: list[str] = []
    arrows = bar.get('key_accidentals', {})
    # A redundant key before the first note of a second voice can stop ABC readers.
    # Restate the base key when a change removes a previous arrow.
    previous_arrows = state.get('key_accidentals', {})
    key_changed = (bar_key != state['key'] or bar.get('key_repeat', False)
                   or (bool(previous_arrows) and arrows != previous_arrows))
    state['key_accidentals'] = arrows
    clef_changed = bar_clef != state['clef']
    if key_changed and not clef_changed and _clef_str(bar_clef) != 'treble':
        prefix_fields.append(f'[K:{_key_str(bar_key)} clef={_clef_str(bar_clef)}]')
        state['key'] = bar_key
    else:
        if key_changed:
            prefix_fields.append(f'[K:{_key_str(bar_key)}]')
            state['key'] = bar_key
        if clef_changed:
            prefix_fields.append(f'[K:clef={_clef_str(bar_clef)}]')
            state['clef'] = bar_clef
    if bar_time is not None and bar_time != state['time']:
        prefix_fields.append(f'[M:{_meter_str(bar_time)}]')
        state['time'] = bar_time

    events = _bar_voice_events(bar, voice)
    key_map = key_alters(bar_key)
    bar_alters: dict[tuple[str, int], int] = {}
    tied_in: dict[tuple[str, int], int] = dict(state['tied_alters'])

    def _append_rest_span(start: Fraction, span: Fraction, source: dict | None = None) -> None:
        cur = start
        pieces = _split_rest_durations(span)
        if len(pieces) == 2 and _is_triplet_len(pieces[1]) and timeline and _is_triplet_len(timeline[-1]['length']):
            pieces = [pieces[1], pieces[0]]
        for piece in pieces:
            rest = dict(source) if source and cur == start else {}
            rest.update(onset=cur, length=piece, rest=True, notes=[], graces=[])
            timeline.append(rest)
            cur += piece

    # Fill leading/internal gaps, resolve same-voice overlaps, and pad trailing incomplete bars.
    timeline: list[dict] = []
    pos = Fraction(0)
    for ev in events:
        ev_copy = dict(ev)
        ev_on = ev_copy['onset']
        ev_len = ev_copy['length']
        if ev_len <= 0:
            continue
        if ev_on > pos:
            _append_rest_span(pos, ev_on - pos)
            pos = ev_on
        elif ev_on < pos:
            if ev_copy['rest']:
                rem = ev_on + ev_len - pos
                if rem > 0:
                    _append_rest_span(pos, rem)
                    pos += rem
                continue
            while timeline and timeline[-1]['rest'] and timeline[-1]['onset'] >= ev_on:
                timeline.pop()
            pos = timeline[-1]['onset'] + timeline[-1]['length'] if timeline else Fraction(0)
            if ev_on > pos:
                _append_rest_span(pos, ev_on - pos)
                pos = ev_on
            if ev_on < pos:
                prev = timeline[-1] if timeline else None
                if prev is not None and ev_on > prev['onset']:
                    cut = ev_on - prev['onset']
                    if prev['rest']:
                        timeline.pop()
                        _append_rest_span(prev['onset'], cut)
                        pos = ev_on
                    elif _is_valid_abc_dur(cut):
                        prev['length'] = cut
                        pos = ev_on
                    else:
                        rem = ev_on + ev_len - pos
                        if rem > 0 and _is_valid_abc_dur(rem):
                            ev_copy['onset'] = pos
                            ev_copy['length'] = rem
                        else:
                            continue
                else:
                    rem = ev_on + ev_len - pos
                    if rem > 0 and _is_valid_abc_dur(rem):
                        ev_copy['onset'] = pos
                        ev_copy['length'] = rem
                    else:
                        continue
        if ev_copy['rest'] and (ev_copy['length'] > Fraction(4) or not _is_valid_abc_dur(ev_copy['length'])):
            _append_rest_span(ev_copy['onset'], ev_copy['length'], ev_copy)
            pos = ev_copy['onset'] + ev_copy['length']
        else:
            timeline.append(ev_copy)
            pos = ev_copy['onset'] + ev_copy['length']

    target_dur = fallback_dur if fallback_dur > 0 else Fraction(4)
    if pos < target_dur:
        _append_rest_span(pos, target_dur - pos)
        pos = target_dur

    directions: dict[Fraction, str] = {}
    tempo_fields: dict[Fraction, list[str]] = {}
    tempos: dict[tuple[Fraction, Fraction], int] = {}
    if arrows and (key_changed or arrows != previous_arrows):
        labels = ''.join(f'"^Key {step}{_ARROW_SIGNS[sign]}"' for step, sign in key_signs(bar).items()
                         if sign in _ARROW_SIGNS)
        directions[Fraction(0)] = labels
    if bar.get('key_cancel'):
        cancelled_key(bar)
        labels = ''.join(f'"^Key {step}{octave}♮"' for step, octave in bar['key_cancel'])
        directions[Fraction(0)] = labels + directions.get(Fraction(0), '')
    # Keep each numbered instruction beside its level when all passes start on the same note.
    items = [(item, render) for group, render in (('markings', _marking_abc), ('dynamics', _dynamic_abc))
             for item in bar.get(group, ())]
    levels = []
    wedges = []
    positions = {'volume': {}, 'dynamic': {}, 'ornament': {}}
    for item, render in sorted(items, key=lambda pair: pair[0].get('pass_number', 0)):
        if int(item.get('voice', 1)) == voice:
            onset = _frac(item['onset'])
            if item['mark'] in _ABC_LEVELS or item['mark'].removesuffix('-stop') in HAIRPINS:
                side = item.get('placement', 'below')
                if side not in ('above', 'below'):
                    raise ValueError(f'Invalid placement for a dynamic mark {side!r}.')
                if item['mark'] in _ABC_LEVELS:
                    if positions['volume'].setdefault(onset, side) != side:
                        # One position applies to all level decorations on the note. Print the other level as text.
                        directions[onset] = directions.get(onset, '') + _dynamic_abc(item, as_text=True)
                        continue
                    levels.append(item)
                else:
                    positions['dynamic'].setdefault(onset, side)
                    wedges.append(item)
            if item['mark'] == 'metronome':
                # An inline Q field must precede note annotations, slurs, and grace notes.
                directions.setdefault(onset, '')
                row = tempo_fields.setdefault(onset, [])
                from .metronome import beat_name, tempo
                _, _, unit, speed = tempo(item.get('text', ''))
                if row and beat_name(speed):
                    # Keep a parenthesized beat relation with its printed speed.
                    tail = f' ({item["text"]})"'
                    if row[-1].startswith('"'):
                        row[-1] = row[-1][:-1] + tail
                    else:
                        prefix = row[-1][:-2] if row[-1].endswith('"]') else row[-1][:-1] + ' "'
                        row[-1] = prefix + tail + ']'
                    continue
                if speed.isdigit():
                    key = onset, unit * int(speed)
                    # abcjs keeps only the last of two opening Q fields. Use one field for equivalent beats.
                    if key in tempos:
                        i = tempos.pop(key)
                        row[i] = row[i][:-1] + f' " ({item["text"]})"]'
                        continue
                    tempos[key] = len(row)
                row.append(render(item))
            else:
                label = render(item)
                if item['mark'] in _ABC_DIRECTIONS and label.startswith('!'):
                    side = item.get('placement', 'above')
                    if side not in ('above', 'below'):
                        raise ValueError(f'Invalid placement for a navigation mark {side!r}.')
                    positions['ornament'].setdefault(onset, side)
                directions[onset] = directions.get(onset, '') + label
    # A tempo annotation belongs to the main note, after any grace notes.
    for onset, fields in tempo_fields.items():
        labels = ''.join(field for field in fields if field.startswith('"'))
        if labels:
            directions[onset] = labels + directions[onset]
            tempo_fields[onset] = [field for field in fields if not field.startswith('"')]
    if directions:
        # A voice split can merge consecutive rests. Keep each marked rest onset in the ABC timeline.
        original = timeline
        timeline = []
        for ev in original:
            start = ev['onset']
            end = start + ev['length']
            cuts = sorted(t for t in directions if start < t < end) if ev['rest'] else []
            if cuts:
                for stop in cuts + [end]:
                    _append_rest_span(start, stop - start, ev if start == ev['onset'] else None)
                    start = stop
            else:
                timeline.append(ev)
        for ev in timeline:
            ev['directions'] = directions.pop(ev['onset'], '')

    _position_ornaments(timeline, positions['ornament'], prefix_fields)
    # Set each position before the first decoration in the bar. Apply later changes before the note or tuplet.
    for field, changes in positions.items():
        previous = None
        for onset, side in sorted(changes.items()):
            instruction = f'[I:{field} {side}]'
            if previous is None:
                prefix_fields.insert(0, instruction)
            elif previous != side:
                tempo_fields.setdefault(onset, []).insert(0, instruction)
            previous = side

    # Keep the playable level. Index native decorations in print order within this bar and voice.
    for i, item in enumerate(sorted(levels, key=lambda d: _frac(d['onset'])), 1):
        if item.get('parentheses'):
            prefix_fields.append(_remark(f'dyn(){i}'))
    # Native hairpin decorations have no number. Keep the pairing and side when two hairpins share a voice.
    for i, item in enumerate(sorted(wedges, key=lambda d: _frac(d['onset'])), 1):
        number = int(item.get('number', 1))
        side = item.get('placement', 'below')
        override = '' if side == positions['dynamic'][_frac(item['onset'])] else f' {side}'
        if number != 1 or override:
            prefix_fields.append(_remark(f'wedge {i} {number}{override}'))
    # A visible annotation would print the sign twice. Use one inline remark per parenthesized accidental.
    # Number the pitches from one in each voice and bar. Include grace notes in their written order.
    pitches = (note for ev in timeline if not ev['rest'] for group in ('graces', 'notes', 'after_graces')
               for note in ev.get(group, ()))
    prefix_fields.extend(f'[r:(){i}]' for i, note in enumerate(pitches, 1)
                         if note.get('accidental') and note.get('parentheses'))
    # Put the shape before the bar so an inline field cannot split a group of decorations.
    for i, event in enumerate(timeline, 1):
        notes = [event] if event['rest'] else event['notes']
        if any('breath-mark-upbow' in note.get('articulations', ()) for note in notes):
            prefix_fields.append(_remark(f'upbow{i}'))
        for name in sorted({mark for n in notes for mark in n.get('mark_parentheses', ())}):
            if name not in ('breath-mark', 'breath-mark-upbow') or not any(
                    name in n.get('articulations', ()) for n in notes):
                raise ValueError(f'Invalid parenthesized breath mark {name!r}.')
            prefix_fields.append(_remark(f'paren {i} {name}'))
    tokens: list[str] = list(prefix_fields)
    bar_lyrics: dict[int, list[str]] = {v: [] for v in verse_nums}
    idx = 0
    while idx < len(timeline):
        # Detect consecutive triplet runs and emit (3, (3:2:2, or (3:2:1 with drawn lengths.
        if _is_triplet_len(timeline[idx]['length']):
            run_end = idx + 1
            run_sum = timeline[idx]['length']
            while run_end < len(timeline) and _is_triplet_len(timeline[run_end]['length']) and run_end - idx < 3:
                if run_end - idx == 2 and run_sum.denominator % 3 != 0:
                    break
                run_sum += timeline[run_end]['length']
                run_end += 1
            run = timeline[idx:run_end]
            if len(run) == 3:
                tuplet_prefix = '(3'
            elif len(run) == 2:
                tuplet_prefix = '(3:2:2'
            else:
                tuplet_prefix = '(3:2:1'
            group_parts: list[str] = []
            for pos_in_run, ev in enumerate(run):
                ev_len = ev['length'] * Fraction(3, 2)
                part = _render_single_event(ev, ev_len, bar_alters, key_map, tied_in, state, verse_nums, verse_state, bar_lyrics)
                if pos_in_run == 0:
                    ins = 0
                    while ins < len(part) and part[ins] == '(':
                        ins += 1
                    if ins < len(part) and part[ins] == '{':
                        end_g = part.find('}', ins + 1)
                        if end_g != -1:
                            ins = end_g + 1
                    part = part[:ins] + tuplet_prefix + part[ins:]
                group_parts.append(''.join(tempo_fields.pop(ev['onset'], ())) + part)
            tokens.append(''.join(group_parts))
            idx = run_end
            continue

        ev = timeline[idx]
        part = _render_single_event(ev, ev['length'], bar_alters, key_map, tied_in, state, verse_nums, verse_state, bar_lyrics)
        tokens.append(''.join(tempo_fields.pop(ev['onset'], ())) + part)
        idx += 1

    # A closing hairpin or a repeat instruction can follow the last event in the measure.
    if target_dur in directions:
        tokens.append(''.join(tempo_fields.pop(target_dur, ())) + directions.pop(target_dur))
    if preview := bar.get('courtesy_key'):
        # The next system has its own K field. Put the printed preview on this barline.
        if preview.get('key_cancel'):
            cancelled_key(preview)
        symbols = {'flat': '♭', 'sharp': '♯'}
        signs = [f'{step}{octave}♮' for step, octave in preview.get('key_cancel', ())]
        signs.extend(step + symbols[sign] for step, sign in key_signs(preview).items())
        if not signs:
            raise ValueError('A courtesy key must have a printed sign.')
        tokens.append('"^Next key ' + ' '.join(signs) + '"')
    state['tied_alters'] = tied_in
    return _quote_remarks(' '.join(tokens)), bar_lyrics


def _grace_group(graces: list[dict], bar_alters: dict, key_map: dict) -> str:
    """Put each hold before its grace group. Some readers treat a decoration inside braces as pitches."""
    tokens = []
    group_slash = None
    for grace in graces:
        step = str(grace['step']).strip().upper()
        octave = int(grace['octave'])
        alter = int(grace.get('alter', 0))
        current = bar_alters.get((step, octave), key_map.get(STEPS.index(step), 0))
        accidental = ''
        if alter != current or grace.get('accidental'):
            accidental = ALTER_PREFIX.get(max(-2, min(2, alter)), '')
            bar_alters[(step, octave)] = alter
        slash = grace.get('slash', True)
        if not tokens or grace.get('fermata') or slash != group_slash:
            if tokens:
                tokens.append('}')
            tokens.append(_fermata_abc([grace]) + ('{/' if slash else '{'))
            group_slash = slash
        # ABC uses an eighth as the default length inside a grace group.
        length = '8' if grace.get('whole_cue') else '4' if grace.get('pitch_cue') else ''
        tokens.append(accidental + _abc_pitch(step, octave) + length)
    return ''.join(tokens) + '}' if tokens else ''


def _render_single_event(ev: dict, draw_len: Fraction, bar_alters: dict[tuple[str, int], int],
                         key_map: dict[int, int], tied_in: dict[tuple[str, int], int],
                         state: dict,
                         verse_nums: list[int], verse_state: dict[int, dict],
                         bar_lyrics: dict[int, list[str]]) -> str:
    """Renders a single rest, note, or chord and appends aligned lyric tokens."""
    directions = ev.get('directions', '')
    if ev['rest']:
        tied_in.clear()
        ferm = _fermata_abc([ev])
        # Some ABC readers shorten a whole rest to the opening meter, even after a meter change.
        rest = 'z' + _abc_duration(draw_len)
        if draw_len == ev['length'] == 4 and (state['short_opening'] or _meter_beats(state['time']) < 4):
            rest = 'z2 z2'
        return f'{directions}{_symbols_abc([ev])}{ferm}{rest}'

    notes = ev['notes']
    directions += _arrow_accidentals(notes, ev['graces'])
    directions += _editorial_abc(notes)
    slur_start = any(n.get('slur_start') for n in notes)
    slur_stop = any(n.get('slur_stop') for n in notes)
    is_tied_cont = all(
        n.get('tie_stop') and (str(n['step']).strip().upper(), int(n['octave'])) in tied_in
        for n in notes
    )

    grace_str = _grace_group(ev['graces'], bar_alters, key_map)

    had_open_slur = state['slur_depth'] > 0
    open_paren = ''
    if slur_start:
        open_paren = '('
        state['slur_depth'] += 1

    fermata_str = _fermata_abc(notes)

    next_tied: dict[tuple[str, int], int] = {}
    if len(notes) == 1:
        n = notes[0]
        body = _format_note_token(n, bar_alters, key_map, tied_in, dur_override=draw_len, include_tie=False)
        tie_suffix = '-' if n.get('tie_start') else ''
        pkey = (str(n['step']).strip().upper(), int(n['octave']))
        if n.get('tie_start'):
            next_tied[pkey] = int(n.get('alter', 0))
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
        body = '[' + ''.join(inner) + ']' + _abc_duration(draw_len)
        tie_suffix = '-' if all_tied else ''
    tied_in.clear()
    tied_in.update(next_tied)

    close_paren = ''
    closed_slur = False
    if slur_stop and had_open_slur:
        close_paren = ')'
        state['slur_depth'] -= 1
        closed_slur = True

    # Align one lyric slot per sung note or chord across every active verse.
    if verse_nums:
        ev_lyr = _event_lyrics(ev)
        in_slur = state['slur_depth'] > 0 or closed_slur
        for vnum in verse_nums:
            vinfo = verse_state[vnum]
            if vnum in ev_lyr:
                text, syll = ev_lyr[vnum]
                tok = _escape_lyric(text)
                if syll in ('begin', 'middle'):
                    tok += '-'
                bar_lyrics[vnum].append(tok)
                vinfo['started'] = True
                vinfo['hyphen'] = syll in ('begin', 'middle')
            elif vinfo['started'] and (is_tied_cont or in_slur):
                if is_tied_cont and vinfo.get('hyphen') and not in_slur:
                    bar_lyrics[vnum].append('*')
                else:
                    bar_lyrics[vnum].append('_')
                    vinfo['hyphen'] = False
            else:
                bar_lyrics[vnum].append('*')
                vinfo['hyphen'] = False

    after = ev.get('after_graces', [])
    trailing = _arrow_accidentals([], after) + _grace_group(after, bar_alters, key_map) if after else ''
    # Keep the tie beside the note duration so ABC readers can identify both signs.
    return f'{open_paren}{grace_str}{directions}{_symbols_abc(notes)}{fermata_str}{body}{tie_suffix}{close_paren}{trailing}'


def _bar_end_marker(bar: dict, next_bar: dict | None, is_last: bool) -> str:
    """Returns the ABC 2.1 barline symbol at the end of a bar."""
    back = bool(bar.get('repeat_backward'))
    fwd_next = bool(next_bar.get('repeat_forward')) if next_bar is not None else False
    if back and fwd_next:
        return '::'
    if back:
        return ':|'
    if fwd_next:
        return '|:'
    if bar.get('bar_style') == 'light-light':
        return '||'
    return '|]' if is_last or bar.get('ending_stop') else '|'


def _close_trailing_slur_in_bar(text: str, close_str: str) -> str | None:
    """Close the slur after the last pitch and its tie, before any trailing rests."""
    i = 0
    n = len(text)
    insert_at: int | None = None
    while i < n:
        ch = text[i]
        if ch == '{':
            end = text.find('}', i + 1)
            i = n if end == -1 else end + 1
            continue
        if ch in ('!', '"'):
            end = text.find(ch, i + 1)
            i = n if end == -1 else end + 1
            continue
        if ch == '[':
            if i + 1 < n and text[i + 1].isdigit():
                # A numbered ending has no closing bracket.
                i += 1
                while i < n and text[i] in '0123456789,-':
                    i += 1
                continue
            if i + 2 < n and text[i + 2] == ':' and text[i + 1] in 'KMVPr':
                end = text.find(']', i + 1)
                i = n if end == -1 else end + 1
                continue
            end = text.find(']', i + 1)
            if end == -1:
                i += 1
                continue
            i = end + 1
            while i < n and text[i] in '0123456789/':
                i += 1
            while i < n and text[i] in '-)':
                i += 1
            insert_at = i
            continue
        if ch == '(' and i + 1 < n and text[i + 1].isdigit():
            i += 2
            while i < n and text[i] in '0123456789:':
                i += 1
            continue
        if ch in 'zZxX':
            i += 1
            while i < n and text[i] in '0123456789/':
                i += 1
            continue
        acc_start = i
        if ch in '^_=':
            if i + 1 < n and text[i + 1] == ch and ch in '^_':
                i += 2
            else:
                i += 1
        if i < n and text[i] in 'ABCDEFGabcdefg':
            i += 1
            while i < n and text[i] in "',":
                i += 1
            while i < n and text[i] in '0123456789/':
                i += 1
            while i < n and text[i] in '-)':
                i += 1
            insert_at = i
            continue
        i = acc_start + 1
    if insert_at is None:
        return None
    return text[:insert_at] + close_str + text[insert_at:]


def to_abc(parts: list[list[dict]], title: str = '', names: dict[int, str] | None = None) -> str:
    """Converts ScoreReader parts into a standalone ABC 2.1 tune string.

    Args:
      parts: List of staff parts, each a list of bar dicts matching scorereader.music.musicxml().
      title: Optional tune title for the T: header field.
      names: Optional {part_index: part_name} map for V: voice labels.

    Returns:
      Valid standalone ABC 2.1 text ending with a newline.
    """
    clean_title = re.sub(r'\s+', ' ', title.strip()).replace('%', '\\%') if title and title.strip() else 'Untitled'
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

    # Determine initial meter and key from the first bar that sets them across any part.
    init_time = None
    for b_idx in range(total_bars):
        cands0 = [part[b_idx]['time'] for part in padded if part[b_idx].get('time') is not None]
        if cands0:
            ends0 = [
                _frac(item.get('onset', 0)) + _frac(item.get('length', 0))
                for part in padded
                for item in list(part[b_idx].get('notes', [])) + list(part[b_idx].get('rests', []))
                if _frac(item.get('length', 0)) > 0
            ]
            if ends0:
                ref0 = max(ends0)
                init_time = next((t for t in cands0 if _meter_beats(t) == ref0), cands0[0])
            else:
                init_time = cands0[0]
            break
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
        raw_name = (names or {}).get(p_idx)
        part_name = re.sub(
            r'\s+', ' ', str(raw_name if raw_name is not None else f'Staff {p_idx + 1}')
        ).strip().replace('"', "'").replace('%', '\\%')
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

    # Precompute reference duration and synchronized meter per bar across all parts (preserving pickup bars).
    bar_durs: list[Fraction] = []
    bar_meters: list[tuple | None] = []
    cur_meter = init_time
    for b_idx in range(total_bars):
        ends = [
            _frac(item.get('onset', 0)) + _frac(item.get('length', 0))
            for part in padded
            for item in list(part[b_idx].get('notes', [])) + list(part[b_idx].get('rests', []))
            if _frac(item.get('length', 0)) > 0
        ]
        cands = [part[b_idx]['time'] for part in padded if part[b_idx].get('time') is not None]
        if cands:
            if ends:
                ref_dur = max(ends)
                cur_meter = next((t for t in cands if _meter_beats(t) == ref_dur), cands[0])
            else:
                cur_meter = cands[0]
        bar_meters.append(cur_meter)
        bar_durs.append(max(ends) if ends else _meter_beats(cur_meter))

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
            'short_opening': _meter_beats(init_time) < 4,
            'tied_alters': {},
            'slur_depth': 0,
        }
        for spec in voice_specs
    }
    verse_states = {
        spec['id']: {v: {'started': False, 'hyphen': False} for v in voice_verses[spec['id']]}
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
        voice_header_idx = len(lines)
        lines.append(f'[V:{vid}]')
        for b_start, b_end in slices:
            bar_strs: list[str] = []
            verse_bar_tokens: dict[int, list[str]] = {v: [] for v in vnums}
            for b_idx in range(b_start, b_end):
                bar = bars[b_idx]
                next_bar = bars[b_idx + 1] if b_idx + 1 < total_bars else None
                music_str, b_lyr = _render_bar_voice(
                    bar, spec['voice'], bar_durs[b_idx], vstate, vnums, lstate,
                    synced_time=bar_meters[b_idx],
                )
                # Close any open slur cleanly on the last pitched note/chord before trailing rests/tie.
                if b_idx + 1 == total_bars and vstate['slur_depth'] > 0:
                    close_str = ')' * vstate['slur_depth']
                    patched = _close_trailing_slur_in_bar(music_str, close_str)
                    if patched is not None:
                        music_str = patched
                    else:
                        for prev_b in range(len(bar_strs) - 1, -1, -1):
                            patched_prev = _close_trailing_slur_in_bar(bar_strs[prev_b], close_str)
                            if patched_prev is not None:
                                bar_strs[prev_b] = patched_prev
                                patched = patched_prev
                                break
                        if patched is None:
                            for ln_idx in range(len(lines) - 1, voice_header_idx, -1):
                                if lines[ln_idx].startswith('w:'):
                                    continue
                                patched_ln = _close_trailing_slur_in_bar(lines[ln_idx], close_str)
                                if patched_ln is not None:
                                    lines[ln_idx] = patched_ln
                                    break
                    vstate['slur_depth'] = 0
                lead = '|: ' if (b_idx == b_start and bar.get('repeat_forward')) else ''
                if bar.get('ending_start'):
                    numbers = str(bar['ending_start']).replace(' ', '')
                    if not re.fullmatch(r'[1-9][0-9]*(?:[,-][1-9][0-9]*)*', numbers):
                        raise ValueError(f'Invalid ending numbers {numbers!r}.')
                    lead += f'[{numbers} '
                trail = _bar_end_marker(bar, next_bar, is_last=(b_idx + 1 == total_bars))
                # Move a forward repeat that begins on the next line to that line's leading barline.
                if b_idx + 1 == b_end and next_bar is not None:
                    if trail == '|:':
                        trail = '|]' if bar.get('ending_stop') else '|'
                    elif trail == '::':
                        trail = ':|'
                bar_strs.append(f'{lead}{music_str} {trail}')
                for v in vnums:
                    verse_bar_tokens[v].append(' '.join(b_lyr[v]) if b_lyr[v] else '')
            lines.append(' '.join(bar_strs))
            last_active_idx = -1
            for idx_v, v in enumerate(vnums):
                if any(tok not in ('*', '_', '\\*', '\\_', '\\*-', '\\_-') for seg in verse_bar_tokens[v] for tok in seg.split()):
                    last_active_idx = idx_v
            if last_active_idx >= 0:
                for v in vnums[:last_active_idx + 1]:
                    w_body = re.sub(r' +', ' ', ' | '.join(verse_bar_tokens[v])).strip()
                    lines.append('w: ' + w_body)

    return '\n'.join(lines) + '\n'
